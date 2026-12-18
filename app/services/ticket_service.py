"""Ticket lifecycle orchestration, single-flight deduplication, load control, and recovery."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Generic, TypeVar
from uuid import UUID, uuid4

from pydantic import ValidationError

from app.config import Settings, load_settings
from app.database import Database, TicketRow
from app.exceptions import (
    ConfigurationError,
    IdempotencyConflictError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    TicketAccessDeniedError,
    TicketNotFoundError,
    TicketStateError,
)
from app.masking import mask_sensitive_data
from app.metrics import MetricsSnapshot, ProcessMetrics
from app.schemas import (
    AIAnalysis,
    AnalyzeRequest,
    Category,
    Priority,
    ProcessingStatus,
    TicketListResponse,
    TicketRecord,
    TicketResult,
    TicketStats,
)
from app.services.ai_service import AIService
from app.services.cache_service import CacheService

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_session_id(session_id: str | None) -> str | None:
    """Validate and normalize an optional session identifier."""
    if session_id is None:
        return None
    if not isinstance(session_id, str):
        raise ValueError("session_id must be a string or None")
    cleaned = session_id.strip()
    if not cleaned:
        raise ValueError("session_id cannot be empty")
    if len(cleaned) > 128:
        raise ValueError("session_id cannot exceed 128 characters")
    return cleaned


def _safe_error_code_and_message(exc: Exception) -> tuple[str, str]:
    """Map service exceptions to safe, non-sensitive error codes and messages."""
    if isinstance(exc, ConfigurationError):
        return (
            "CONFIGURATION_ERROR",
            "Сервис анализа не настроен. Обратитесь к администратору.",
        )
    if isinstance(exc, LLMRateLimitError):
        return (
            "LLM_RATE_LIMIT",
            "Превышен лимит запросов к AI-сервису. Повторите обработку позже.",
        )
    if isinstance(exc, LLMTimeoutError):
        return (
            "LLM_TIMEOUT",
            "Превышено время ожидания ответа от AI-сервиса. Повторите обработку позже.",
        )
    if isinstance(exc, LLMUnavailableError):
        return (
            "LLM_UNAVAILABLE",
            "AI-сервис временно недоступен. Повторите обработку позже.",
        )
    if isinstance(exc, LLMResponseError):
        return (
            "LLM_RESPONSE_ERROR",
            "AI-сервис вернул некорректный или заблокированный ответ.",
        )
    if isinstance(exc, ValidationError):
        return (
            "INVALID_AI_ANALYSIS",
            "Результат AI-анализа не прошёл проверку схемы.",
        )
    return (
        "INTERNAL_ERROR",
        "Внутренняя ошибка при обработке заявки.",
    )


def _row_to_record(
    row: TicketRow,
    *,
    cache_hit: bool = False,
    status_message: str | None = None,
) -> TicketRecord:
    """Convert a SQLite TicketRow into a validated TicketRecord domain model."""
    parsed_result: TicketResult | None = None
    if row.result_json is not None:
        parsed_result = TicketResult.model_validate_json(row.result_json)

    return TicketRecord(
        ticket_id=UUID(row.ticket_id),
        description=row.description,
        processing_status=ProcessingStatus(row.processing_status),
        result=parsed_result,
        idempotency_key=row.idempotency_key,
        error_code=row.error_code,
        created_at=row.created_at,
        updated_at=row.updated_at,
        cache_hit=cache_hit,
        status_message=status_message,
    )


@dataclass(slots=True)
class _InFlightEntry(Generic[_T]):
    task: asyncio.Task[_T]
    waiters: int = 0


class SingleFlight(Generic[_T]):
    """Per-key single-flight coordinator preventing in-process cache stampedes.

    Different keys execute concurrently with zero global serialization.
    Reference-counted shielding ensures cancelling one waiter does not fail
    other waiters, while cancelling all waiters cancels the underlying task
    and cleans up temporary state.
    """

    def __init__(self) -> None:
        self._in_flight: dict[str, _InFlightEntry[_T]] = {}

    @property
    def active_keys_count(self) -> int:
        """Number of distinct keys currently in flight (useful for diagnostics/tests)."""
        return len(self._in_flight)

    @property
    def total_waiters(self) -> int:
        """Total number of callers currently awaiting any in-flight key."""
        return sum(entry.waiters for entry in self._in_flight.values())

    async def execute(self, key: str, fn: Callable[[], Awaitable[_T]]) -> _T:
        """Join an active execution for `key` or start a new single leader task."""
        entry = self._in_flight.get(key)
        if entry is None or entry.task.done():
            task = asyncio.create_task(fn())
            entry = _InFlightEntry(task=task, waiters=0)
            self._in_flight[key] = entry

            def _cleanup(done_task: asyncio.Task[_T], *, target_key: str = key, target_entry: _InFlightEntry[_T] = entry) -> None:
                if self._in_flight.get(target_key) is target_entry:
                    self._in_flight.pop(target_key, None)
                if not done_task.cancelled():
                    # Mark exception as retrieved so cancelled-waiter scenarios never warn.
                    done_task.exception()

            task.add_done_callback(_cleanup)

        entry.waiters += 1
        try:
            return await asyncio.shield(entry.task)
        finally:
            entry.waiters -= 1
            if entry.waiters <= 0:
                if self._in_flight.get(key) is entry:
                    self._in_flight.pop(key, None)
                if not entry.task.done():
                    entry.task.cancel()


class TicketService:
    """Orchestrates validation, SQLite persistence, idempotency, caching, single-flight, and recovery."""

    def __init__(
        self,
        *,
        database: Database,
        ai_service: AIService,
        cache_service: CacheService | None = None,
        settings: Settings | None = None,
        metrics: ProcessMetrics | None = None,
        max_pending_operations: int | None = None,
        stale_processing_seconds: float | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._settings = settings or load_settings()
        self._metrics = metrics or ProcessMetrics()
        self._database = database
        self._ai_service = ai_service
        self._clock = clock or _default_clock
        self._cache_service = cache_service or CacheService(
            database,
            ttl_seconds=self._settings.cache_ttl_seconds,
            clock=self._clock,
            metrics=self._metrics,
        )
        self._max_pending_operations = (
            max_pending_operations
            if max_pending_operations is not None
            else self._settings.max_pending_requests
        )
        if self._max_pending_operations < 1:
            raise ValueError("max_pending_operations must be >= 1")

        self._stale_processing_seconds = (
            stale_processing_seconds
            if stale_processing_seconds is not None
            else self._settings.stale_processing_seconds
        )
        if self._stale_processing_seconds <= 0:
            raise ValueError("stale_processing_seconds must be > 0")

        self._single_flight: SingleFlight[AIAnalysis] = SingleFlight()
        self._active_operations = 0
        self._active_ticket_ids: set[str] = set()

    @property
    def metrics(self) -> ProcessMetrics:
        """Current-process in-memory metrics collector."""
        return self._metrics

    @property
    def active_operations(self) -> int:
        """Number of tickets currently undergoing processing in this process."""
        return self._active_operations

    @property
    def in_flight_cache_keys(self) -> int:
        """Number of cache keys currently active in single-flight."""
        return self._single_flight.active_keys_count

    @property
    def in_flight_waiters(self) -> int:
        """Total number of callers currently awaiting single-flight results."""
        return self._single_flight.total_waiters

    async def process_ticket(
        self,
        payload: AnalyzeRequest | dict[str, Any] | str,
        *,
        session_id: str | None = None,
    ) -> TicketRecord:
        """Validate, persist, deduplicate, and process a HelpDesk ticket request."""
        normalized_session = _normalize_session_id(session_id)

        # Step 1: Validate incoming ticket request.
        if isinstance(payload, AnalyzeRequest):
            request = payload
        elif isinstance(payload, str):
            request = AnalyzeRequest(description=payload)
        else:
            request = AnalyzeRequest.model_validate(payload)

        # Steps 2 & 3: Mask sensitive data, persist Pending ticket with UUID, and check idempotency_key atomically.
        masked_description = mask_sensitive_data(request.description)
        ticket_uuid = uuid4()
        try:
            row, created_new = await self._database.create_or_get_ticket(
                ticket_id=str(ticket_uuid),
                description=masked_description,
                idempotency_key=request.idempotency_key,
                session_id=normalized_session,
                now=self._clock(),
            )
        except IdempotencyConflictError:
            self._metrics.record_idempotency_conflict()
            raise

        if not created_new:
            self._metrics.record_idempotency_replay()
            return _row_to_record(
                row,
                status_message="Повторный запрос по idempotency_key: возвращена существующая заявка.",
            )

        self._metrics.record_ticket_accepted()

        return await self._process_persisted_row(
            row,
            allowed_from=(ProcessingStatus.PENDING.value,),
        )

    def _authorize_row_access(
        self,
        row: TicketRow,
        *,
        session_id: str | None,
    ) -> None:
        """Enforce session ownership at the service layer unless global local demo mode allows it."""
        normalized_session = _normalize_session_id(session_id)
        if normalized_session is not None:
            if row.session_id != normalized_session:
                raise TicketAccessDeniedError(
                    "Доступ к заявке ограничен текущей пользовательской сессией."
                )
            return
        if row.session_id is not None and not self._settings.local_demo_mode:
            raise TicketAccessDeniedError(
                "Доступ к заявке ограничен текущей пользовательской сессией."
            )

    async def reprocess_ticket(
        self,
        ticket_id: UUID | str,
        *,
        session_id: str | None = None,
    ) -> TicketRecord:
        """Reprocess a Failed or Pending ticket while keeping the same ticket_id."""
        ticket_id_str = str(UUID(str(ticket_id)))
        row = await self._database.get_ticket(ticket_id_str)
        if row is None:
            raise TicketNotFoundError(f"Заявка {ticket_id_str} не найдена.")
        self._authorize_row_access(row, session_id=session_id)

        status = ProcessingStatus(row.processing_status)
        if status == ProcessingStatus.COMPLETED:
            return _row_to_record(
                row,
                status_message="Заявка уже обработана.",
            )
        if status == ProcessingStatus.PROCESSING:
            raise TicketStateError(
                f"Заявка {ticket_id_str} уже находится в обработке."
            )

        if status == ProcessingStatus.FAILED:
            self._metrics.record_ticket_reprocess()

        return await self._process_persisted_row(
            row,
            allowed_from=(
                ProcessingStatus.FAILED.value,
                ProcessingStatus.PENDING.value,
            ),
        )

    async def recover_interrupted_tickets(
        self,
        *,
        stale_after_seconds: float | None = None,
        reprocess: bool = True,
    ) -> list[TicketRecord]:
        """Detect orphaned Processing tickets in single-process mode and safely recover them.

        External LLM calls are at-least-once rather than exactly-once: a crash after
        calling the provider but before SQLite commit may trigger another LLM call.
        """
        updated_before: datetime | None = None
        if stale_after_seconds is not None:
            if stale_after_seconds < 0:
                raise ValueError("stale_after_seconds must be >= 0")
            updated_before = self._clock() - timedelta(seconds=stale_after_seconds)

        recovered_rows = await self._database.recover_processing_tickets(
            exclude_ticket_ids=set(self._active_ticket_ids),
            updated_before=updated_before,
            target_status=ProcessingStatus.PENDING.value,
            error_code="INTERRUPTED_RECOVERY",
            now=self._clock(),
        )
        if not recovered_rows:
            return []

        self._metrics.record_recovered_tickets(len(recovered_rows))
        logger.warning(
            "Recovered %d interrupted tickets left in Processing state",
            len(recovered_rows),
            extra={
                "event": "tickets_recovered",
                "count": len(recovered_rows),
                "reprocess": reprocess,
            },
        )

        if not reprocess:
            return [
                _row_to_record(
                    row,
                    status_message="Прерванная обработка переведена в Pending для безопасного восстановления.",
                )
                for row in recovered_rows
            ]

        results: list[TicketRecord] = []
        for row in recovered_rows:
            results.append(
                await self._process_persisted_row(
                    row,
                    allowed_from=(ProcessingStatus.PENDING.value,),
                )
            )
        return results

    async def get_ticket(
        self,
        ticket_id: UUID | str,
        *,
        session_id: str | None = None,
    ) -> TicketRecord | None:
        """Fetch current ticket state from SQLite with session-ownership enforcement."""
        ticket_id_str = str(UUID(str(ticket_id)))
        row = await self._database.get_ticket(ticket_id_str)
        if row is None:
            return None
        self._authorize_row_access(row, session_id=session_id)
        return _row_to_record(row)

    async def list_tickets(
        self,
        *,
        search: str | None = None,
        category: Category | str | None = None,
        priority: Priority | str | None = None,
        processing_status: ProcessingStatus | str | None = None,
        session_id: str | None = None,
        uncategorized_only: bool = False,
        unprioritized_only: bool = False,
        limit: int = 20,
        offset: int = 0,
    ) -> TicketListResponse:
        """Return filtered, paginated ticket history ordered newest-first from SQLite."""
        normalized_session = _normalize_session_id(session_id)
        if normalized_session is None and not self._settings.local_demo_mode:
            raise TicketAccessDeniedError(
                "Полная история обращений доступна только в локальном демонстрационном режиме."
            )

        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        if offset < 0:
            raise ValueError("offset must be >= 0")

        category_val = Category(category).value if category is not None else None
        priority_val = Priority(priority).value if priority is not None else None
        status_val = (
            ProcessingStatus(processing_status).value
            if processing_status is not None
            else None
        )

        rows, total = await self._database.list_tickets(
            search=search,
            category=category_val,
            priority=priority_val,
            processing_status=status_val,
            session_id=normalized_session,
            uncategorized_only=uncategorized_only,
            unprioritized_only=unprioritized_only,
            limit=limit,
            offset=offset,
        )
        return TicketListResponse(
            items=[_row_to_record(row) for row in rows],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def get_ticket_stats(
        self,
        *,
        session_id: str | None = None,
    ) -> TicketStats:
        """Return actual ticket statistics from SQLite scoped to session or local demo mode."""
        normalized_session = _normalize_session_id(session_id)
        if normalized_session is None and not self._settings.local_demo_mode:
            raise TicketAccessDeniedError(
                "Общая статистика обращений доступна только в локальном демонстрационном режиме."
            )
        return await self._database.get_ticket_stats(session_id=normalized_session)

    async def get_metrics(self) -> MetricsSnapshot:
        """Return separate snapshots of current-process counters and SQLite persisted counts."""
        persisted = await self._database.get_persisted_stats(now=self._clock())
        return MetricsSnapshot(
            process=self._metrics.snapshot(),
            persisted=persisted,
        )

    async def _process_persisted_row(
        self,
        row: TicketRow,
        *,
        allowed_from: tuple[str, ...],
    ) -> TicketRecord:
        """Execute steps 4-10 for an already persisted Pending/Failed ticket row."""
        # Bounded load control: do not accumulate unbounded tasks waiting in memory.
        if self._active_operations >= self._max_pending_operations:
            self._metrics.record_load_rejected()
            logger.warning(
                "Load limit reached active=%d limit=%d ticket_id=%s",
                self._active_operations,
                self._max_pending_operations,
                row.ticket_id,
                extra={
                    "event": "ticket_load_shed",
                    "active_operations": self._active_operations,
                    "max_pending_operations": self._max_pending_operations,
                },
            )
            return _row_to_record(
                row,
                status_message=(
                    "Обработка временно невозможна из-за высокой нагрузки. "
                    "Заявка сохранена и ожидает повторного запуска."
                ),
            )

        self._active_operations += 1
        self._active_ticket_ids.add(row.ticket_id)
        try:
            # Step 4: Transition ticket to Processing.
            processing_row = await self._database.transition_ticket_status(
                row.ticket_id,
                from_statuses=allowed_from,
                to_status=ProcessingStatus.PROCESSING.value,
                result_json=None,
                error_code=None,
                now=self._clock(),
            )
            if processing_row is None:
                latest = await self._database.get_ticket(row.ticket_id)
                if latest is None:
                    raise TicketNotFoundError(f"Заявка {row.ticket_id} не найдена.")
                raise TicketStateError(
                    f"Невозможно перевести заявку {row.ticket_id} из статуса {latest.processing_status}."
                )

            # Step 5: Exact-match cache lookup.
            cache_key = self._cache_service.compute_key(
                processing_row.description,
                model_name=self._ai_service.model_name,
            )
            cached_analysis = await self._cache_service.get(cache_key)
            cache_hit = cached_analysis is not None

            if cached_analysis is not None:
                analysis = cached_analysis
            else:
                # Step 6 & 7: Single-flight guarded AI call + schema validation + caching.
                async def _analyze_and_cache() -> AIAnalysis:
                    raw_analysis = await self._ai_service.analyze(processing_row.description)
                    validated = AIAnalysis.model_validate(raw_analysis.model_dump())
                    await self._cache_service.set(cache_key, validated)
                    return validated

                analysis = await self._single_flight.execute(cache_key, _analyze_and_cache)
                analysis = AIAnalysis.model_validate(analysis.model_dump())

            # Step 8: Build separate TicketResult card with this ticket's own UUID and created_at.
            ticket_result = TicketResult.from_analysis(
                analysis,
                ticket_id=UUID(processing_row.ticket_id),
                created_at=processing_row.created_at,
            )

            # Step 9: Persist Completed status and result_json.
            completed_row = await self._database.transition_ticket_status(
                processing_row.ticket_id,
                from_statuses=(ProcessingStatus.PROCESSING.value,),
                to_status=ProcessingStatus.COMPLETED.value,
                result_json=ticket_result.model_dump_json(),
                error_code=None,
                category=(
                    ticket_result.category.value
                    if ticket_result.category is not None
                    else None
                ),
                priority=(
                    ticket_result.priority.value
                    if ticket_result.priority is not None
                    else None
                ),
                ticket_type=(
                    ticket_result.type.value
                    if ticket_result.type is not None
                    else None
                ),
                now=self._clock(),
            )
            if completed_row is None:
                raise TicketStateError(
                    f"Не удалось сохранить завершённую заявку {processing_row.ticket_id}."
                )
            self._metrics.record_ticket_completed()
            return _row_to_record(completed_row, cache_hit=cache_hit)

        except asyncio.CancelledError:
            # Best-effort cleanup so graceful cancellation does not leave a stuck Processing row.
            try:
                await asyncio.shield(
                    self._database.transition_ticket_status(
                        row.ticket_id,
                        from_statuses=(ProcessingStatus.PROCESSING.value,),
                        to_status=ProcessingStatus.FAILED.value,
                        result_json=None,
                        error_code="REQUEST_CANCELLED",
                        now=self._clock(),
                    )
                )
            except BaseException:
                pass
            raise
        except Exception as exc:
            # Step 10: Persist Failed status and safe error_code.
            error_code, safe_message = _safe_error_code_and_message(exc)
            failed_row = await self._database.transition_ticket_status(
                row.ticket_id,
                from_statuses=(ProcessingStatus.PROCESSING.value,),
                to_status=ProcessingStatus.FAILED.value,
                result_json=None,
                error_code=error_code,
                now=self._clock(),
            )
            self._metrics.record_ticket_failed()
            logger.error(
                "Ticket processing failed ticket_id=%s error_code=%s",
                row.ticket_id,
                error_code,
                extra={
                    "event": "ticket_processing_failed",
                    "ticket_id": row.ticket_id,
                    "error_code": error_code,
                },
            )
            if failed_row is not None:
                return _row_to_record(failed_row, status_message=safe_message)
            raise
        finally:
            self._active_ticket_ids.discard(row.ticket_id)
            self._active_operations -= 1
