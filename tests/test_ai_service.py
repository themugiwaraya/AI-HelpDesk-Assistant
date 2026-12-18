"""Mock unit tests for AIService (Google Gemini integration, reliability, and logging)."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import types

from app.config import Settings
from app.exceptions import (
    ConfigurationError,
    LLMRateLimitError,
    LLMResponseError,
    LLMUnavailableError,
)
from app.masking import EMAIL_PLACEHOLDER, PASSWORD_PLACEHOLDER, PHONE_PLACEHOLDER
from app.prompts import SYSTEM_PROMPT, USER_TICKET_TAG
from app.schemas import AIAnalysis, Category, Priority, TicketType
from app.services.ai_service import AIService


def _valid_payload_dict() -> dict[str, Any]:
    return {
        "category": Category.NETWORK_VPN.value,
        "type": TicketType.INCIDENT.value,
        "priority": Priority.HIGH.value,
        "recommendations": [
            "Проверьте подключение к интернету и повторите вход в корпоративный VPN.",
            "Перезапустите VPN-клиент и зафиксируйте код ошибки для передачи в HelpDesk.",
        ],
        "reasoning": "Пользователь сообщает о невозможности подключения к корпоративному VPN.",
        "priority_reason": "Удалённая работа заблокирована, обходной путь не указан.",
        "needs_clarification": False,
        "clarifying_questions": [],
    }


def _valid_payload_json() -> str:
    return json.dumps(_valid_payload_dict(), ensure_ascii=False)


def _make_settings(**overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "gemini_api_key": "AIzaSyMockTestKeyDoNotLeak12345",
        "gemini_model": "gemini-2.5-flash",
        "llm_timeout_seconds": 1.0,
        "llm_max_retries": 2,
        "llm_max_concurrency": 3,
        "llm_requests_per_minute": 60,
    }
    defaults.update(overrides)
    return Settings(**defaults)


class _FakeAsyncModels:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: Any = None,
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            result = self._handler(len(self.calls), model, contents, config)
            if asyncio.iscoroutine(result):
                return await result
            return result
        finally:
            self.in_flight -= 1


def _make_mock_client(handler: Any) -> SimpleNamespace:
    models = _FakeAsyncModels(handler)
    return SimpleNamespace(aio=SimpleNamespace(models=models)), models


def _make_api_error(
    code: int,
    *,
    status: str = "ERROR",
    message: str = "Provider internal details",
    headers: dict[str, str] | None = None,
    details: dict[str, Any] | None = None,
) -> genai_errors.APIError:
    payload: dict[str, Any] = {
        "error": {
            "code": code,
            "status": status,
            "message": message,
        }
    }
    if details is not None:
        payload["error"]["details"] = [details]
    http_response = httpx.Response(status_code=code, headers=headers or {})
    if 400 <= code < 500:
        return genai_errors.ClientError(code, payload, http_response)
    if 500 <= code < 600:
        return genai_errors.ServerError(code, payload, http_response)
    return genai_errors.APIError(code, payload, http_response)


async def test_analyze_success_structured_output_and_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Successful response validates AIAnalysis, separates prompts, and logs safely."""
    client, models = _make_mock_client(
        lambda attempt, model, contents, config: SimpleNamespace(
            text=_valid_payload_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
            prompt_feedback=None,
        )
    )
    settings = _make_settings()
    service = AIService(settings=settings, client=client, base_retry_delay=0.0)
    secret_ticket = "Срочно: не работает VPN с домашнего роутера, секретный_маркер_текста"

    with caplog.at_level(logging.INFO, logger="app.services.ai_service"):
        result = await service.analyze(secret_ticket)

    assert isinstance(result, AIAnalysis)
    assert result.category == Category.NETWORK_VPN
    assert result.type == TicketType.INCIDENT
    assert result.priority == Priority.HIGH
    assert len(models.calls) == 1

    call = models.calls[0]
    assert call["model"] == "gemini-2.5-flash"
    assert f"<{USER_TICKET_TAG}>" in call["contents"]
    assert SYSTEM_PROMPT not in call["contents"]

    config = call["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert config.system_instruction == SYSTEM_PROMPT
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == AIAnalysis.model_json_schema()
    assert config.temperature is not None and config.temperature <= 0.2
    assert config.max_output_tokens is not None and config.max_output_tokens > 0

    assert "gemini-2.5-flash" in caplog.text
    assert "attempts=1" in caplog.text
    assert "duration_ms=" in caplog.text
    assert "validation_success=True" in caplog.text
    assert "секретный_маркер_текста" not in caplog.text
    assert "AIzaSyMockTestKeyDoNotLeak12345" not in caplog.text
    assert "Удалённая работа заблокирована" not in caplog.text


async def test_analyze_invalid_json_allows_one_extra_attempt_and_recovers() -> None:
    """One invalid JSON response triggers a single regeneration attempt within retry budget."""
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    def handler(attempt: int, *_args: Any) -> SimpleNamespace:
        if attempt == 1:
            return SimpleNamespace(
                text="{not valid json",
                candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
            )
        return SimpleNamespace(
            text=_valid_payload_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    service = AIService(
        settings=_make_settings(llm_max_retries=2),
        client=client,
        base_retry_delay=0.5,
        sleep_func=fake_sleep,
        random_func=lambda low, high: 1.0,
    )

    result = await service.analyze("Не подключается VPN к офису.")
    assert result.category == Category.NETWORK_VPN
    assert len(models.calls) == 2
    assert len(sleep_calls) == 1


async def test_analyze_invalid_response_exhausts_single_json_retry_and_raises() -> None:
    """Repeated invalid JSON or schema-invalid output stops after 1 extra attempt."""
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    # Valid JSON, but violates AIAnalysis invariant (category=None requires needs_clarification=True).
    invalid_schema_json = json.dumps(
        {
            "category": None,
            "type": TicketType.INCIDENT.value,
            "priority": Priority.MEDIUM.value,
            "recommendations": [],
            "reasoning": "Недостаточно данных",
            "priority_reason": "Не указано влияние",
            "needs_clarification": False,
            "clarifying_questions": [],
        },
        ensure_ascii=False,
    )

    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=invalid_schema_json,
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    service = AIService(
        settings=_make_settings(llm_max_retries=3),
        client=client,
        base_retry_delay=0.1,
        sleep_func=fake_sleep,
    )

    with pytest.raises(LLMResponseError) as exc_info:
        await service.analyze("Проблема с доступом")

    # 1 initial attempt + at most 1 invalid-JSON retry = 2 total attempts (not 4).
    assert len(models.calls) == 2
    assert len(sleep_calls) == 1
    assert "category" not in str(exc_info.value)


@pytest.mark.parametrize(
    "response_obj",
    [
        None,
        SimpleNamespace(text="", parsed=None, candidates=[]),
        SimpleNamespace(
            text="   ",
            parsed=None,
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        ),
        SimpleNamespace(
            text=None,
            parsed=None,
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.SAFETY)],
        ),
        SimpleNamespace(
            text=_valid_payload_json(),
            prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
            candidates=[],
        ),
    ],
)
async def test_analyze_empty_and_blocked_responses_raise_response_error(
    response_obj: Any,
) -> None:
    """Empty or safety-blocked responses raise LLMResponseError without retries."""
    client, models = _make_mock_client(lambda *_args: response_obj)
    service = AIService(settings=_make_settings(llm_max_retries=2), client=client)

    with pytest.raises(LLMResponseError):
        await service.analyze("Не работает корпоративная почта")

    assert len(models.calls) == 1


async def test_analyze_timeout_retries_and_raises_unavailable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Timeouts retry up to configured limit and raise LLMUnavailableError cleanly."""
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    async def slow_handler(*_args: Any) -> SimpleNamespace:
        await asyncio.sleep(0.2)
        return SimpleNamespace(text=_valid_payload_json())

    client, models = _make_mock_client(slow_handler)
    service = AIService(
        settings=_make_settings(llm_timeout_seconds=0.02, llm_max_retries=2),
        client=client,
        base_retry_delay=0.1,
        sleep_func=fake_sleep,
        random_func=lambda _a, _b: 1.0,
    )

    with caplog.at_level(logging.WARNING, logger="app.services.ai_service"):
        with pytest.raises(LLMUnavailableError) as exc_info:
            await service.analyze("Зависает Outlook при открытии вложений")

    assert len(models.calls) == 3
    assert sleep_calls == [0.1, 0.2]
    assert "Traceback" not in str(exc_info.value)
    assert "TimeoutError" in caplog.text


async def test_analyze_429_respects_retry_after_and_recovers() -> None:
    """Transient 429 respects Retry-After header and succeeds on retry."""
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    def handler(attempt: int, *_args: Any) -> SimpleNamespace:
        if attempt == 1:
            raise _make_api_error(
                429,
                status="RESOURCE_EXHAUSTED",
                message="Rate limit exceeded per minute",
                headers={"Retry-After": "4"},
            )
        return SimpleNamespace(
            text=_valid_payload_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    service = AIService(
        settings=_make_settings(llm_max_retries=2),
        client=client,
        base_retry_delay=1.0,
        sleep_func=fake_sleep,
        random_func=lambda _a, _b: 0.5,
    )

    result = await service.analyze("Ошибка входа в Teams")
    assert result.category == Category.NETWORK_VPN
    assert len(models.calls) == 2
    assert sleep_calls == [4.0]


async def test_analyze_429_daily_quota_fails_fast_without_retries() -> None:
    """Daily quota exhaustion on 429 must not retry infinitely or exhaust retry budget."""
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    def handler(*_args: Any) -> Any:
        raise _make_api_error(
            429,
            status="RESOURCE_EXHAUSTED",
            message="Quota exceeded for quota metric GenerateRequestsPerDayPerProjectPerModel-FreeTier",
            headers={"Retry-After": "10"},
        )

    client, models = _make_mock_client(handler)
    service = AIService(
        settings=_make_settings(llm_max_retries=3),
        client=client,
        sleep_func=fake_sleep,
    )

    with pytest.raises(LLMRateLimitError) as exc_info:
        await service.analyze("Не работает принтер")

    assert len(models.calls) == 1
    assert sleep_calls == []
    assert "GenerateRequestsPerDay" not in str(exc_info.value)


async def test_analyze_503_retries_with_exponential_backoff_and_recovers() -> None:
    """Transient 503 triggers exponential backoff with jitter and recovers on 3rd attempt."""
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    def handler(attempt: int, *_args: Any) -> SimpleNamespace:
        if attempt < 3:
            raise _make_api_error(
                503,
                status="UNAVAILABLE",
                message="Raw internal backend overload traceback",
            )
        return SimpleNamespace(
            text=_valid_payload_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    service = AIService(
        settings=_make_settings(llm_max_retries=2),
        client=client,
        base_retry_delay=1.0,
        max_retry_delay=10.0,
        sleep_func=fake_sleep,
        random_func=lambda _a, _b: 0.75,
    )

    result = await service.analyze("Не открывается внутренний портал")
    assert result.type == TicketType.INCIDENT
    assert len(models.calls) == 3
    assert sleep_calls == [0.75, 1.5]


@pytest.mark.parametrize(
    ("code", "status", "message"),
    [
        (401, "UNAUTHENTICATED", "Invalid credentials secret=AIzaSyMockTestKey"),
        (403, "PERMISSION_DENIED", "API key lacks permission"),
        (400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."),
    ],
)
async def test_analyze_invalid_api_key_does_not_retry_or_leak(
    code: int,
    status: str,
    message: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Invalid API key errors fail immediately with ConfigurationError and no secret leaks."""
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    def handler(*_args: Any) -> Any:
        raise _make_api_error(code, status=status, message=message)

    client, models = _make_mock_client(handler)
    service = AIService(
        settings=_make_settings(llm_max_retries=3),
        client=client,
        sleep_func=fake_sleep,
    )

    with caplog.at_level(logging.ERROR, logger="app.services.ai_service"):
        with pytest.raises(ConfigurationError) as exc_info:
            await service.analyze("Не могу войти в Windows")

    assert len(models.calls) == 1
    assert sleep_calls == []
    assert "AIzaSyMockTestKey" not in str(exc_info.value)
    assert "AIzaSyMockTestKey" not in caplog.text
    assert f"APIError({code})" in caplog.text


async def test_analyze_missing_api_key_without_mock_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling analyze without an API key or mock client raises ConfigurationError."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    service = AIService(settings=Settings(gemini_api_key=None))

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        await service.analyze("Не работает микрофон в Teams")


async def test_analyze_exhausts_retries_on_persistent_503_and_429() -> None:
    """Exhausting retries raises LLMUnavailableError for 503 and LLMRateLimitError for 429."""
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    client_503, models_503 = _make_mock_client(
        lambda *_args: (_ for _ in ()).throw(
            _make_api_error(503, status="UNAVAILABLE", message="raw-503-details")
        )
    )
    service_503 = AIService(
        settings=_make_settings(llm_max_retries=2),
        client=client_503,
        base_retry_delay=0.5,
        sleep_func=fake_sleep,
        random_func=lambda _a, _b: 1.0,
    )
    with pytest.raises(LLMUnavailableError) as err_503:
        await service_503.analyze("Ошибка 503 при входе")
    assert len(models_503.calls) == 3
    assert sleep_calls == [0.5, 1.0]
    assert "raw-503-details" not in str(err_503.value)

    sleep_calls.clear()
    client_429, models_429 = _make_mock_client(
        lambda *_args: (_ for _ in ()).throw(
            _make_api_error(429, status="RESOURCE_EXHAUSTED", message="RPM limit")
        )
    )
    service_429 = AIService(
        settings=_make_settings(llm_max_retries=2),
        client=client_429,
        base_retry_delay=0.5,
        sleep_func=fake_sleep,
        random_func=lambda _a, _b: 1.0,
    )
    with pytest.raises(LLMRateLimitError) as err_429:
        await service_429.analyze("Ошибка 429 при входе")
    assert len(models_429.calls) == 3
    assert sleep_calls == [0.5, 1.0]
    assert "RPM limit" not in str(err_429.value)


async def test_analyze_enforces_concurrency_limit_and_rate_limiter() -> None:
    """Service caps parallel calls via semaphore and enforces RPM sliding window."""
    fake_now = 100.0
    rate_sleeps: list[float] = []

    def fake_clock() -> float:
        return fake_now

    async def fake_sleep(seconds: float) -> None:
        nonlocal fake_now
        rate_sleeps.append(seconds)
        fake_now += seconds

    async def handler(*_args: Any) -> SimpleNamespace:
        await asyncio.sleep(0.02)
        return SimpleNamespace(
            text=_valid_payload_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    service = AIService(
        settings=_make_settings(llm_max_concurrency=2, llm_requests_per_minute=2),
        client=client,
        rate_limit_period_seconds=60.0,
        clock_func=fake_clock,
        sleep_func=fake_sleep,
    )

    results = await asyncio.gather(
        service.analyze("Заявка 1: не работает VPN"),
        service.analyze("Заявка 2: не работает VPN"),
        service.analyze("Заявка 3: не работает VPN"),
    )

    assert len(results) == 3
    assert models.max_in_flight <= 2
    assert rate_sleeps == [60.0]


async def test_analyze_masks_passwords_emails_and_phones_before_sending_to_gemini() -> None:
    """AIService masks fictional passwords, emails, and phones before calling Gemini API."""
    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_valid_payload_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    service = AIService(settings=_make_settings(), client=client)
    fictional_ticket = (
        "Не работает вход в VPN: логин fake.employee@example.org, "
        "пароль: FakePass!2026, контактный телефон +7 (912) 345-67-89."
    )

    await service.analyze(fictional_ticket)

    assert len(models.calls) == 1
    sent_contents = models.calls[0]["contents"]
    assert "fake.employee@example.org" not in sent_contents
    assert "FakePass!2026" not in sent_contents
    assert "+7 (912) 345-67-89" not in sent_contents
    assert EMAIL_PLACEHOLDER in sent_contents
    assert PASSWORD_PLACEHOLDER in sent_contents
    assert PHONE_PLACEHOLDER in sent_contents


async def test_analyze_teams_unknown_web_version_clarifies_browser_and_marks_preliminary_priority() -> None:
    """Teams ticket with unknown web-version availability instructs browser check and preliminary priority."""
    teams_response_json = json.dumps(
        {
            "category": Category.MICROSOFT_365_TEAMS.value,
            "type": TicketType.INCIDENT.value,
            "priority": Priority.MEDIUM.value,
            "recommendations": [
                "Попробуйте подключиться к собранию через веб-версию Microsoft Teams в браузере.",
                "Перезапустите десктопный клиент Teams и проверьте подключение к интернету.",
            ],
            "reasoning": "Зафиксирован сбой запуска десктопного приложения Microsoft Teams.",
            "priority_reason": (
                "Приоритет предварительный: не указано, возможно ли подключение через браузер "
                "(веб-версию Teams) и затронуты ли другие сотрудники."
            ),
            "needs_clarification": True,
            "clarifying_questions": [
                "Можете ли вы подключиться к собранию через браузер (веб-версию Microsoft Teams)?",
                "Проблема воспроизводится только у вас или также у коллег?",
            ],
        },
        ensure_ascii=False,
    )
    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=teams_response_json,
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    service = AIService(settings=_make_settings(), client=client)

    result = await service.analyze(
        "Не открывается Microsoft Teams, невозможно подключиться к собранию."
    )

    assert len(models.calls) == 1
    sys_instruction = models.calls[0]["config"].system_instruction
    assert "браузер" in sys_instruction.lower()
    assert "предварительный" in sys_instruction.lower()

    assert result.category == Category.MICROSOFT_365_TEAMS
    assert result.type == TicketType.INCIDENT
    assert result.needs_clarification is True
    assert any(
        "браузер" in q.lower() or "веб" in q.lower()
        for q in result.clarifying_questions
    )
    assert "предварительн" in result.priority_reason.lower()
