"""Google Gemini API integration service using the official google-genai SDK."""

from __future__ import annotations

import asyncio
import logging
import math
import random
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Final

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from app.config import Settings, load_settings
from app.masking import mask_sensitive_data
from app.metrics import ProcessMetrics
from app.exceptions import (
    ConfigurationError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.prompts import SYSTEM_PROMPT, build_user_message
from app.schemas import AIAnalysis

logger = logging.getLogger(__name__)

_DEFAULT_TEMPERATURE: Final[float] = 0.1
_DEFAULT_MAX_OUTPUT_TOKENS: Final[int] = 2048
_DEFAULT_BASE_RETRY_DELAY_SECONDS: Final[float] = 1.0
_DEFAULT_MAX_RETRY_DELAY_SECONDS: Final[float] = 30.0
_DEFAULT_MAX_RETRY_AFTER_SECONDS: Final[float] = 60.0
_DEFAULT_RATE_LIMIT_PERIOD_SECONDS: Final[float] = 60.0

_BLOCKED_FINISH_REASONS: Final[frozenset[str]] = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    }
)

_DAILY_QUOTA_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bper\s*day\b", re.IGNORECASE),
    re.compile(r"perday", re.IGNORECASE),
    re.compile(r"\bdaily\b", re.IGNORECASE),
    re.compile(r"\brpd\b", re.IGNORECASE),
    re.compile(r"quota\s*limit\s*[:=]\s*0\b", re.IGNORECASE),
    re.compile(r"\blimit\s*:\s*0\b", re.IGNORECASE),
)

_INVALID_KEY_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"api[_\s-]*key[_\s-]*(?:not\s+valid|invalid|expired)", re.IGNORECASE),
    re.compile(r"api_key_invalid", re.IGNORECASE),
    re.compile(r"invalid\s+api\s+key", re.IGNORECASE),
    re.compile(r"unauthenticated", re.IGNORECASE),
    re.compile(r"permission_denied", re.IGNORECASE),
)

_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({408, 429, 500, 502, 503, 504})


class _InvalidModelOutputError(LLMResponseError):
    """Internal marker for malformed JSON or schema validation failures."""


class _EmptyModelOutputError(LLMResponseError):
    """Internal marker for empty model responses."""


class _BlockedModelOutputError(LLMResponseError):
    """Internal marker for safety- or policy-blocked model responses."""


class AsyncRateLimiter:
    """Async sliding-window rate limiter with injectable clock and sleep."""

    def __init__(
        self,
        max_requests: int,
        period_seconds: float = _DEFAULT_RATE_LIMIT_PERIOD_SECONDS,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if period_seconds <= 0:
            raise ValueError("period_seconds must be > 0")
        self._max_requests = max_requests
        self._period_seconds = period_seconds
        self._clock = clock
        self._sleep = sleep
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a request slot is available in the current sliding window."""
        while True:
            wait_seconds = 0.0
            async with self._lock:
                now = self._clock()
                cutoff = now - self._period_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()
                if len(self._timestamps) < self._max_requests:
                    self._timestamps.append(now)
                    return
                wait_seconds = self._timestamps[0] + self._period_seconds - now
            if wait_seconds > 0:
                await self._sleep(wait_seconds)


def _supports_temperature(model_name: str) -> bool:
    """Return True if the selected Gemini model supports the temperature parameter."""
    normalized = model_name.strip().lower()
    if not normalized:
        return False
    # Known image/embedding/special-purpose models do not take text temperature;
    # Gemini Flash, Flash-Lite, and Pro text models support low temperature.
    unsupported_prefixes = ("imagen-", "veo-", "embedding-", "text-embedding-")
    return not normalized.startswith(unsupported_prefixes)


def _extract_error_text(exc: BaseException) -> str:
    """Collect provider error text internally for classification only (never return/log)."""
    parts: list[str] = []
    status = getattr(exc, "status", None)
    if isinstance(status, str):
        parts.append(status)
    message = getattr(exc, "message", None)
    if isinstance(message, str):
        parts.append(message)
    details = getattr(exc, "details", None)
    if details is not None:
        parts.append(repr(details))
    return " ".join(parts)


def _is_daily_quota_error(exc: genai_errors.APIError) -> bool:
    """Detect whether a 429 APIError represents daily quota exhaustion."""
    haystack = _extract_error_text(exc)
    if not haystack:
        return False
    return any(pattern.search(haystack) for pattern in _DAILY_QUOTA_PATTERNS)


def _is_invalid_api_key_error(exc: genai_errors.APIError) -> bool:
    """Detect permanent authentication/API-key errors."""
    if exc.code in (401, 403):
        return True
    haystack = _extract_error_text(exc)
    return any(pattern.search(haystack) for pattern in _INVALID_KEY_PATTERNS)


def _parse_retry_after(
    exc: BaseException,
    *,
    max_retry_after_seconds: float,
) -> float | None:
    """Extract and clamp Retry-After delay in seconds from an HTTP response if available."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None:
        headers = getattr(exc, "headers", None)
    if not isinstance(headers, Mapping):
        return None

    raw_value: str | None = None
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() == "retry-after" and value is not None:
            raw_value = str(value).strip()
            break

    if not raw_value:
        return None

    try:
        seconds = float(raw_value)
        if math.isfinite(seconds):
            return max(0.0, min(seconds, max_retry_after_seconds))
    except ValueError:
        pass

    try:
        target_dt = parsedate_to_datetime(raw_value)
    except (TypeError, ValueError):
        return None

    if target_dt.tzinfo is None:
        target_dt = target_dt.replace(tzinfo=timezone.utc)
    delta = (target_dt - datetime.now(timezone.utc)).total_seconds()
    return max(0.0, min(delta, max_retry_after_seconds))


def _normalize_finish_reason(finish_reason: Any) -> str | None:
    """Normalize FinishReason enum or string into uppercase token name."""
    if finish_reason is None:
        return None
    value = getattr(finish_reason, "value", finish_reason)
    if isinstance(value, str):
        return value.strip().upper()
    return str(value).strip().upper()


def _is_timeout_exception(exc: BaseException) -> bool:
    """Return True if exception represents a timeout failure."""
    return isinstance(
        exc,
        (
            httpx.TimeoutException,
            TimeoutError,
            asyncio.TimeoutError,
        ),
    )


def _is_network_exception(exc: BaseException) -> bool:
    """Return True if exception represents a transient network or transport failure."""
    return isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.TransportError,
            ConnectionError,
            TimeoutError,
            asyncio.TimeoutError,
        ),
    )


class AIService:
    """Asynchronous Google Gemini service for structured HelpDesk ticket analysis."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        temperature: float | None = _DEFAULT_TEMPERATURE,
        max_output_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS,
        base_retry_delay: float = _DEFAULT_BASE_RETRY_DELAY_SECONDS,
        max_retry_delay: float = _DEFAULT_MAX_RETRY_DELAY_SECONDS,
        max_retry_after_seconds: float = _DEFAULT_MAX_RETRY_AFTER_SECONDS,
        rate_limit_period_seconds: float = _DEFAULT_RATE_LIMIT_PERIOD_SECONDS,
        sleep_func: Callable[[float], Awaitable[None]] | None = None,
        clock_func: Callable[[], float] | None = None,
        random_func: Callable[[float, float], float] | None = None,
        metrics: ProcessMetrics | None = None,
    ) -> None:
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be >= 1")
        if base_retry_delay < 0 or max_retry_delay < 0 or max_retry_after_seconds < 0:
            raise ValueError("retry delays must be non-negative")

        self._settings = settings or load_settings()
        self._client = client
        self._owns_client = client is None
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._base_retry_delay = base_retry_delay
        self._max_retry_delay = max_retry_delay
        self._max_retry_after_seconds = max_retry_after_seconds
        self._sleep = sleep_func or asyncio.sleep
        self._clock = clock_func or time.monotonic
        self._random = random_func or random.uniform
        self._metrics = metrics

        self._semaphore = asyncio.Semaphore(self._settings.llm_max_concurrency)
        self._rate_limiter = AsyncRateLimiter(
            max_requests=self._settings.llm_requests_per_minute,
            period_seconds=rate_limit_period_seconds,
            clock=self._clock,
            sleep=self._sleep,
        )

    @property
    def model_name(self) -> str:
        """Return the configured Gemini model identifier."""
        return self._settings.gemini_model

    async def aclose(self) -> None:
        """Close the internally managed async Gemini client if initialized."""
        if self._owns_client and self._client is not None:
            aio_client = getattr(self._client, "aio", None)
            aclose_fn = getattr(aio_client, "aclose", None)
            if callable(aclose_fn):
                await aclose_fn()
            self._client = None

    def _get_client(self) -> Any:
        """Return injected client or lazily create a configured google-genai Client."""
        if self._client is not None:
            return self._client

        api_key = self._settings.require_gemini_api_key()
        timeout_ms = max(1, int(round(self._settings.llm_timeout_seconds * 1000)))
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=timeout_ms,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        return self._client

    def _build_generation_config(self) -> types.GenerateContentConfig:
        """Build GenerateContentConfig with separated system prompt and structured schema."""
        config_kwargs: dict[str, Any] = {
            "system_instruction": SYSTEM_PROMPT,
            "response_mime_type": "application/json",
            "response_json_schema": AIAnalysis.model_json_schema(),
            "max_output_tokens": self._max_output_tokens,
        }
        if self._temperature is not None and _supports_temperature(self.model_name):
            config_kwargs["temperature"] = self._temperature
        return types.GenerateContentConfig(**config_kwargs)

    def _compute_retry_delay(
        self,
        retry_index: int,
        retry_after: float | None = None,
    ) -> float:
        """Compute exponential backoff with jitter, honoring Retry-After when provided."""
        exponential = min(
            self._max_retry_delay,
            self._base_retry_delay * (2**retry_index),
        )
        jittered = exponential * self._random(0.5, 1.0)
        if retry_after is not None:
            return max(jittered, retry_after)
        return jittered

    def _parse_and_validate_response(self, response: Any) -> AIAnalysis:
        """Validate response structure, safety state, and Pydantic AIAnalysis invariants."""
        if response is None:
            raise _EmptyModelOutputError("Модель вернула пустой ответ.")

        prompt_feedback = getattr(response, "prompt_feedback", None)
        block_reason = getattr(prompt_feedback, "block_reason", None)
        normalized_block = _normalize_finish_reason(block_reason)
        if normalized_block and normalized_block != "BLOCK_REASON_UNSPECIFIED":
            raise _BlockedModelOutputError(
                "Обращение не удалось обработать из-за ограничений безопасности модели."
            )

        candidates = getattr(response, "candidates", None)
        if candidates is not None:
            if len(candidates) == 0:
                raise _EmptyModelOutputError("Модель вернула пустой ответ.")
            first_candidate = candidates[0]
            finish_reason = _normalize_finish_reason(
                getattr(first_candidate, "finish_reason", None)
            )
            if finish_reason in _BLOCKED_FINISH_REASONS:
                raise _BlockedModelOutputError(
                    "Ответ модели был заблокирован политикой безопасности."
                )

        raw_text = getattr(response, "text", None)
        if isinstance(raw_text, str) and raw_text.strip():
            try:
                return AIAnalysis.model_validate_json(raw_text.strip())
            except ValidationError as exc:
                raise _InvalidModelOutputError(
                    "Модель вернула некорректный структурированный ответ."
                ) from exc

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            try:
                if isinstance(parsed, AIAnalysis):
                    return AIAnalysis.model_validate(parsed.model_dump())
                if isinstance(parsed, str):
                    return AIAnalysis.model_validate_json(parsed.strip())
                return AIAnalysis.model_validate(parsed)
            except ValidationError as exc:
                raise _InvalidModelOutputError(
                    "Модель вернула некорректный структурированный ответ."
                ) from exc

        raise _EmptyModelOutputError("Модель вернула пустой ответ.")

    async def _invoke_once(
        self,
        client: Any,
        user_message: str,
        config: types.GenerateContentConfig,
    ) -> Any:
        """Execute a single rate-limited, concurrency-bounded, timed Gemini API call."""
        await self._rate_limiter.acquire()
        async with self._semaphore:
            coro = client.aio.models.generate_content(
                model=self.model_name,
                contents=user_message,
                config=config,
            )
            return await asyncio.wait_for(
                coro,
                timeout=self._settings.llm_timeout_seconds,
            )

    def _log_success(self, attempts: int, started_at: float) -> None:
        duration_ms = (self._clock() - started_at) * 1000.0
        logger.info(
            "LLM call succeeded model=%s attempts=%d duration_ms=%.2f validation_success=%s",
            self.model_name,
            attempts,
            duration_ms,
            True,
            extra={
                "event": "llm_call_completed",
                "model": self.model_name,
                "attempts": attempts,
                "duration_ms": round(duration_ms, 2),
                "validation_success": True,
            },
        )

    def _log_failure(
        self,
        attempts: int,
        started_at: float,
        error_type: str,
    ) -> None:
        duration_ms = (self._clock() - started_at) * 1000.0
        logger.error(
            "LLM call failed model=%s attempts=%d duration_ms=%.2f error_type=%s validation_success=%s",
            self.model_name,
            attempts,
            duration_ms,
            error_type,
            False,
            extra={
                "event": "llm_call_failed",
                "model": self.model_name,
                "attempts": attempts,
                "duration_ms": round(duration_ms, 2),
                "error_type": error_type,
                "validation_success": False,
            },
        )

    async def analyze(self, description: str) -> AIAnalysis:
        """Analyze a HelpDesk ticket description and return a validated AIAnalysis."""
        masked_description = mask_sensitive_data(description)
        user_message = build_user_message(masked_description)
        client = self._get_client()
        config = self._build_generation_config()

        max_attempts = 1 + self._settings.llm_max_retries
        invalid_json_retries_used = 0
        started_at = self._clock()
        if self._metrics is not None:
            self._metrics.record_llm_call()

        logger.info(
            "LLM call started model=%s",
            self.model_name,
            extra={"event": "llm_call_started", "model": self.model_name},
        )

        for attempt in range(1, max_attempts + 1):
            has_remaining_attempts = attempt < max_attempts
            try:
                response = await self._invoke_once(client, user_message, config)
                analysis = self._parse_and_validate_response(response)
            except _InvalidModelOutputError:
                error_type = "InvalidStructuredOutput"
                if invalid_json_retries_used < 1 and has_remaining_attempts:
                    invalid_json_retries_used += 1
                    if self._metrics is not None:
                        self._metrics.record_llm_retry()
                    delay = self._compute_retry_delay(attempt - 1)
                    logger.warning(
                        "LLM attempt invalid output model=%s attempt=%d/%d error_type=%s retry_in_s=%.2f validation_success=%s",
                        self.model_name,
                        attempt,
                        max_attempts,
                        error_type,
                        delay,
                        False,
                        extra={
                            "event": "llm_attempt_retry",
                            "model": self.model_name,
                            "attempt": attempt,
                            "max_attempts": max_attempts,
                            "error_type": error_type,
                            "validation_success": False,
                        },
                    )
                    if delay > 0:
                        await self._sleep(delay)
                    continue
                self._log_failure(attempt, started_at, error_type)
                raise LLMResponseError(
                    "Модель вернула некорректный структурированный ответ."
                ) from None
            except _BlockedModelOutputError:
                self._log_failure(attempt, started_at, "BlockedResponse")
                raise LLMResponseError(
                    "Ответ модели был заблокирован правилами безопасности."
                ) from None
            except _EmptyModelOutputError:
                self._log_failure(attempt, started_at, "EmptyResponse")
                raise LLMResponseError("Модель вернула пустой ответ.") from None
            except genai_errors.APIError as exc:
                status_code = exc.code
                error_type = f"APIError({status_code})"

                if _is_invalid_api_key_error(exc):
                    self._log_failure(attempt, started_at, error_type)
                    raise ConfigurationError(
                        "Ошибка авторизации Gemini API. Проверьте корректность GEMINI_API_KEY."
                    ) from None

                if status_code == 404:
                    self._log_failure(attempt, started_at, error_type)
                    raise ConfigurationError(
                        "Выбранная модель Gemini не найдена или недоступна."
                    ) from None

                if status_code == 429 and _is_daily_quota_error(exc):
                    self._log_failure(attempt, started_at, "DailyQuotaExceeded")
                    raise LLMRateLimitError(
                        "Дневная квота Gemini API исчерпана. Повторите запрос позже."
                    ) from None

                is_retryable = status_code in _RETRYABLE_STATUS_CODES or (
                    isinstance(status_code, int) and 500 <= status_code < 600
                )
                if is_retryable and has_remaining_attempts:
                    if self._metrics is not None:
                        self._metrics.record_llm_retry()
                    retry_after = _parse_retry_after(
                        exc,
                        max_retry_after_seconds=self._max_retry_after_seconds,
                    )
                    delay = self._compute_retry_delay(attempt - 1, retry_after=retry_after)
                    logger.warning(
                        "LLM attempt failed model=%s attempt=%d/%d error_type=%s retry_in_s=%.2f validation_success=%s",
                        self.model_name,
                        attempt,
                        max_attempts,
                        error_type,
                        delay,
                        False,
                        extra={
                            "event": "llm_attempt_retry",
                            "model": self.model_name,
                            "attempt": attempt,
                            "max_attempts": max_attempts,
                            "error_type": error_type,
                            "validation_success": False,
                        },
                    )
                    if delay > 0:
                        await self._sleep(delay)
                    continue

                self._log_failure(attempt, started_at, error_type)
                if status_code == 429:
                    raise LLMRateLimitError(
                        "Превышен лимит запросов к Gemini API. Повторите попытку позже."
                    ) from None
                if status_code in (408, 504):
                    raise LLMTimeoutError(
                        "Превышено время ожидания ответа от сервиса Gemini. Повторите попытку позже."
                    ) from None
                if isinstance(status_code, int) and 500 <= status_code < 600:
                    raise LLMUnavailableError(
                        "Сервис Gemini временно недоступен. Повторите попытку позже."
                    ) from None
                raise LLMResponseError(
                    "Запрос к Gemini API отклонён из-за некорректных параметров."
                ) from None
            except Exception as exc:
                if _is_network_exception(exc):
                    error_type = type(exc).__name__
                    if has_remaining_attempts:
                        if self._metrics is not None:
                            self._metrics.record_llm_retry()
                        delay = self._compute_retry_delay(attempt - 1)
                        logger.warning(
                            "LLM attempt network/timeout failure model=%s attempt=%d/%d error_type=%s retry_in_s=%.2f validation_success=%s",
                            self.model_name,
                            attempt,
                            max_attempts,
                            error_type,
                            delay,
                            False,
                            extra={
                                "event": "llm_attempt_retry",
                                "model": self.model_name,
                                "attempt": attempt,
                                "max_attempts": max_attempts,
                                "error_type": error_type,
                                "validation_success": False,
                            },
                        )
                        if delay > 0:
                            await self._sleep(delay)
                        continue
                    self._log_failure(attempt, started_at, error_type)
                    if _is_timeout_exception(exc):
                        raise LLMTimeoutError(
                            "Превышено время ожидания ответа от сервиса Gemini."
                        ) from None
                    raise LLMUnavailableError(
                        "Не удалось получить ответ от сервиса Gemini из-за таймаута или сетевой ошибки."
                    ) from None

                error_type = type(exc).__name__
                self._log_failure(attempt, started_at, error_type)
                raise LLMUnavailableError(
                    "Временная ошибка при обращении к сервису Gemini."
                ) from None

            self._log_success(attempt, started_at)
            return analysis

        self._log_failure(max_attempts, started_at, "RetriesExhausted")
        raise LLMUnavailableError(
            "Сервис Gemini временно недоступен после исчерпания попыток."
        )
