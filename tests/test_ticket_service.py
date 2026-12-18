"""Comprehensive tests for SQLite persistence, TicketService lifecycle, single-flight, load control, and recovery."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import types

from app.config import Settings
from app.database import Database
from app.exceptions import (
    IdempotencyConflictError,
    TicketAccessDeniedError,
    TicketStateError,
)
from app.masking import EMAIL_PLACEHOLDER, PASSWORD_PLACEHOLDER, PHONE_PLACEHOLDER
from app.metrics import ProcessMetrics
from app.schemas import (
    AIAnalysis,
    AnalyzeRequest,
    Category,
    Priority,
    ProcessingStatus,
    TicketStatus,
    TicketType,
)
from app.services.ai_service import AIService
from app.services.cache_service import CacheService
from app.services.ticket_service import TicketService


def _make_settings(db_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "gemini_api_key": "AIzaSyMockTestKeyDoNotLeak12345",
        "gemini_model": "gemini-2.5-flash",
        "database_path": db_path,
        "llm_timeout_seconds": 2.0,
        "llm_max_retries": 1,
        "llm_max_concurrency": 4,
        "llm_requests_per_minute": 120,
        "cache_ttl_seconds": 3600,
        "max_pending_requests": 20,
        "stale_processing_seconds": 60.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _analysis_json(
    *,
    category: Category | None = Category.NETWORK_VPN,
    ticket_type: TicketType | None = TicketType.INCIDENT,
    priority: Priority | None = Priority.HIGH,
    needs_clarification: bool = False,
    clarifying_questions: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "category": category.value if category else None,
            "type": ticket_type.value if ticket_type else None,
            "priority": priority.value if priority else None,
            "recommendations": (
                []
                if needs_clarification
                else [
                    "Проверьте интернет-соединение и перезапустите корпоративный VPN.",
                    "При сохранении ошибки передайте обращение в HelpDesk.",
                ]
            ),
            "reasoning": "Проблема относится к сетевому подключению / корпоративному сервису.",
            "priority_reason": "Приоритет определён с учётом масштаба и влияния на работу.",
            "needs_clarification": needs_clarification,
            "clarifying_questions": clarifying_questions or [],
        },
        ensure_ascii=False,
    )


class _MockModels:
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
            res = self._handler(len(self.calls), model, contents, config)
            if asyncio.iscoroutine(res):
                return await res
            return res
        finally:
            self.in_flight -= 1


def _make_mock_client(handler: Any) -> tuple[SimpleNamespace, _MockModels]:
    models = _MockModels(handler)
    return SimpleNamespace(aio=SimpleNamespace(models=models)), models


def _make_api_error(code: int, message: str = "Internal provider detail") -> genai_errors.APIError:
    payload = {"error": {"code": code, "status": "ERROR", "message": message}}
    resp = httpx.Response(status_code=code)
    if 400 <= code < 500:
        return genai_errors.ClientError(code, payload, resp)
    return genai_errors.ServerError(code, payload, resp)


async def _instant_sleep(_seconds: float) -> None:
    return None


async def test_database_wal_busy_timeout_and_sql_injection_safety(tmp_path: Path) -> None:
    """SQLite sets WAL + busy_timeout and parameterizes SQL against injection payloads."""
    db_path = tmp_path / "nested" / "helpdesk.db"
    async with Database(db_path, busy_timeout_ms=4500) as db:
        pragmas = await db.get_pragma_settings()
        assert str(pragmas["journal_mode"]).lower() == "wal"
        assert int(pragmas["busy_timeout"]) == 4500

        malicious_desc = "Не работает VPN'; DROP TABLE tickets; --"
        malicious_key = "key'); DELETE FROM tickets; --"
        tid = str(uuid4())
        row, created = await db.create_or_get_ticket(
            ticket_id=tid,
            description=malicious_desc,
            idempotency_key=malicious_key,
        )
        assert created is True
        assert row.description == malicious_desc
        assert row.idempotency_key == malicious_key

        fetched = await db.get_ticket(tid)
        assert fetched is not None
        assert fetched.description == malicious_desc


async def test_ticket_persisted_before_llm_call(tmp_path: Path) -> None:
    """Ticket row is saved in SQLite as Pending->Processing BEFORE AIService calls LLM."""
    db_path = tmp_path / "before_llm.db"
    observed_db_rows: list[Any] = []

    async with Database(db_path) as db:
        async def handler(*_args: Any) -> SimpleNamespace:
            stats = await db.get_persisted_stats()
            observed_db_rows.append(stats)
            return SimpleNamespace(
                text=_analysis_json(),
                candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
            )

        client, _ = _make_mock_client(handler)
        metrics = ProcessMetrics()
        settings = _make_settings(db_path)
        ai_service = AIService(settings=settings, client=client, metrics=metrics)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
        )

        record = await service.process_ticket("Не подключается корпоративный VPN с ноутбука.")
        assert record.processing_status == ProcessingStatus.COMPLETED
        assert len(observed_db_rows) == 1
        assert observed_db_rows[0].total_tickets == 1
        assert observed_db_rows[0].processing_tickets == 1
        assert observed_db_rows[0].completed_tickets == 0


async def test_cache_miss_then_hit_assigns_distinct_ticket_uuids(tmp_path: Path) -> None:
    """Identical descriptions hit cache on second call while each ticket gets a unique UUID."""
    db_path = tmp_path / "cache_hit_miss.db"
    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)

    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_analysis_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )

    async with Database(db_path, clock=lambda: now) as db:
        metrics = ProcessMetrics()
        settings = _make_settings(db_path, cache_ttl_seconds=600)
        ai_service = AIService(settings=settings, client=client, metrics=metrics)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
            clock=lambda: now,
        )

        first = await service.process_ticket("Не работает корпоративный VPN из дома")
        second = await service.process_ticket("  не работает   корпоративный VPN из дома ")

        assert first.processing_status == ProcessingStatus.COMPLETED
        assert second.processing_status == ProcessingStatus.COMPLETED
        assert first.cache_hit is False
        assert second.cache_hit is True
        assert len(models.calls) == 1

        # Distinct UUIDs for each ticket and its TicketResult card.
        assert first.ticket_id != second.ticket_id
        assert first.result is not None and second.result is not None
        assert first.result.ticket_id == first.ticket_id
        assert second.result.ticket_id == second.ticket_id
        assert first.result.status == TicketStatus.NEW
        assert second.result.status == TicketStatus.NEW

        snap = await service.get_metrics()
        assert snap.process.tickets_accepted == 2
        assert snap.process.tickets_completed == 2
        assert snap.process.cache_misses == 1
        assert snap.process.cache_hits == 1
        assert snap.process.llm_calls == 1
        assert snap.persisted.total_tickets == 2
        assert snap.persisted.completed_tickets == 2
        assert snap.persisted.active_cache_entries == 1


async def test_ttl_expiration_triggers_fresh_llm_call(tmp_path: Path) -> None:
    """After cache TTL expires, an identical description misses cache and calls LLM again."""
    db_path = tmp_path / "ttl.db"
    now = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)

    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_analysis_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )

    async with Database(db_path, clock=lambda: now) as db:
        metrics = ProcessMetrics()
        settings = _make_settings(db_path, cache_ttl_seconds=120)
        ai_service = AIService(settings=settings, client=client, metrics=metrics)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
            clock=lambda: now,
        )

        await service.process_ticket("Ошибка синхронизации почты в Outlook")
        now += timedelta(seconds=60)
        hit = await service.process_ticket("Ошибка синхронизации почты в Outlook")
        assert hit.cache_hit is True
        assert len(models.calls) == 1

        now += timedelta(seconds=61)
        after_ttl = await service.process_ticket("Ошибка синхронизации почты в Outlook")
        assert after_ttl.cache_hit is False
        assert len(models.calls) == 2


async def test_uncertain_clarification_result_is_not_cached(tmp_path: Path) -> None:
    """Results with needs_clarification=True must never be stored in analysis_cache."""
    db_path = tmp_path / "no_cache_uncertain.db"
    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_analysis_json(
                category=None,
                ticket_type=None,
                priority=None,
                needs_clarification=True,
                clarifying_questions=["Уточните, какой сервис не работает?"],
            ),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )

    async with Database(db_path) as db:
        metrics = ProcessMetrics()
        settings = _make_settings(db_path)
        ai_service = AIService(settings=settings, client=client, metrics=metrics)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
        )

        r1 = await service.process_ticket("Ничего не работает")
        r2 = await service.process_ticket("Ничего не работает")

        assert r1.ticket_id != r2.ticket_id
        assert len(models.calls) == 2
        snap = await service.get_metrics()
        assert snap.persisted.active_cache_entries == 0
        assert snap.process.cache_hits == 0


async def test_idempotency_key_replay_and_conflict(tmp_path: Path) -> None:
    """Reusing idempotency_key returns existing ticket for same text and raises conflict for different text."""
    db_path = tmp_path / "idempotency.db"
    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_analysis_json(category=Category.ACTIVE_DIRECTORY),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )

    async with Database(db_path) as db:
        metrics = ProcessMetrics()
        settings = _make_settings(db_path)
        ai_service = AIService(settings=settings, client=client, metrics=metrics)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
        )

        req1 = AnalyzeRequest(
            description="Учётная запись в домене заблокирована",
            idempotency_key="demo-req-001",
        )
        first = await service.process_ticket(req1)

        # Same idempotency_key and same normalized content -> returns existing ticket.
        req_replay = AnalyzeRequest(
            description="  Учётная запись в домене заблокирована  ",
            idempotency_key="demo-req-001",
        )
        replayed = await service.process_ticket(req_replay)

        assert replayed.ticket_id == first.ticket_id
        assert replayed.created_at == first.created_at
        assert replayed.result == first.result
        assert len(models.calls) == 1

        # Same idempotency_key with different content -> conflict error, DB untouched.
        req_conflict = AnalyzeRequest(
            description="Не открывается сетевая папка",
            idempotency_key="demo-req-001",
        )
        with pytest.raises(IdempotencyConflictError):
            await service.process_ticket(req_conflict)

        assert len(models.calls) == 1
        snap = await service.get_metrics()
        assert snap.process.tickets_accepted == 1
        assert snap.process.idempotency_replays == 1
        assert snap.process.idempotency_conflicts == 1
        assert snap.persisted.total_tickets == 1


async def test_single_flight_deduplicates_parallel_identical_requests_and_allows_different_concurrently(
    tmp_path: Path,
) -> None:
    """Concurrent identical requests share one LLM call; distinct tickets run in parallel."""
    db_path = tmp_path / "single_flight.db"
    gate = asyncio.Event()
    started_prompts: list[str] = []

    async def handler(_attempt: int, _model: str, contents: str, _config: Any) -> SimpleNamespace:
        started_prompts.append(contents)
        await gate.wait()
        return SimpleNamespace(
            text=_analysis_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    async with Database(db_path) as db:
        metrics = ProcessMetrics()
        settings = _make_settings(db_path, max_pending_requests=20)
        ai_service = AIService(settings=settings, client=client, metrics=metrics)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
        )

        # Launch 5 identical + 2 different concurrent requests.
        tasks = [
            asyncio.create_task(service.process_ticket("Не работает корпоративный VPN при входе"))
            for _ in range(5)
        ]
        diff_task_1 = asyncio.create_task(service.process_ticket("Не печатает сетевой принтер в кабинете 3"))
        diff_task_2 = asyncio.create_task(service.process_ticket("Зависает Microsoft Teams на созвоне"))

        # Let all tasks pass SQLite persistence and reach the mock LLM barrier.
        for _ in range(300):
            if len(started_prompts) == 3 and service.in_flight_waiters == 7:
                break
            await asyncio.sleep(0.01)

        # Only 1 call for the 5 identical tickets + 2 for the distinct tickets = 3 concurrent calls!
        assert len(started_prompts) == 3
        assert service.in_flight_waiters == 7
        assert models.max_in_flight == 3

        gate.set()
        results = await asyncio.gather(*tasks, diff_task_1, diff_task_2)

        assert len(results) == 7
        assert all(item.processing_status == ProcessingStatus.COMPLETED for item in results)
        # Every single ticket received its own unique UUID.
        assert len({item.ticket_id for item in results}) == 7
        assert len(models.calls) == 3
        assert service.in_flight_cache_keys == 0
        assert service.active_operations == 0


async def test_single_flight_leader_error_and_cancellation_cleanup(tmp_path: Path) -> None:
    """Leader error propagates to all waiters; cancelling leader keeps follower alive."""
    db_path = tmp_path / "sf_cancel_error.db"
    entered = asyncio.Event()
    proceed = asyncio.Event()
    should_fail = True

    async def handler(*_args: Any) -> SimpleNamespace:
        entered.set()
        await proceed.wait()
        if should_fail:
            raise _make_api_error(503, "Temporary overload")
        return SimpleNamespace(
            text=_analysis_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    async with Database(db_path) as db:
        metrics = ProcessMetrics()
        settings = _make_settings(db_path, llm_max_retries=0)
        ai_service = AIService(
            settings=settings,
            client=client,
            sleep_func=_instant_sleep,
            metrics=metrics,
        )
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
        )

        # Case 1: Leader failure propagates cleanly to all concurrent callers and cleans up.
        t1 = asyncio.create_task(service.process_ticket("Не открывается внутренний портал"))
        t2 = asyncio.create_task(service.process_ticket("Не открывается внутренний портал"))
        await entered.wait()
        for _ in range(200):
            if service.in_flight_waiters == 2 and service.in_flight_cache_keys == 1:
                break
            await asyncio.sleep(0.01)
        assert service.in_flight_waiters == 2
        proceed.set()

        r1, r2 = await asyncio.gather(t1, t2)
        assert r1.processing_status == ProcessingStatus.FAILED
        assert r2.processing_status == ProcessingStatus.FAILED
        assert r1.error_code == "LLM_UNAVAILABLE"
        assert r2.error_code == "LLM_UNAVAILABLE"
        assert len(models.calls) == 1
        assert service.in_flight_cache_keys == 0

        # Case 2: Cancel the leader task while follower waits -> follower succeeds!
        should_fail = False
        entered.clear()
        proceed.clear()

        leader = asyncio.create_task(service.process_ticket("Сбой подключения к SharePoint"))
        await entered.wait()
        follower = asyncio.create_task(service.process_ticket("Сбой подключения к SharePoint"))
        for _ in range(200):
            if service.in_flight_waiters == 2 and service.in_flight_cache_keys == 1:
                break
            await asyncio.sleep(0.01)
        assert service.in_flight_waiters == 2

        leader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leader

        proceed.set()
        follower_res = await follower
        assert follower_res.processing_status == ProcessingStatus.COMPLETED
        assert service.in_flight_cache_keys == 0
        assert service.active_operations == 0

        # Case 3: Cancelling the only caller cancels underlying task and cleans up state.
        entered.clear()
        proceed.clear()
        sole = asyncio.create_task(service.process_ticket("Проблема со звуком в Teams"))
        await entered.wait()
        sole.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sole
        await asyncio.sleep(0.01)
        assert service.in_flight_cache_keys == 0
        assert service.active_operations == 0


async def test_llm_failure_persists_failed_and_reprocess_reuses_ticket_id(
    tmp_path: Path,
) -> None:
    """Failed LLM call saves Failed + safe error_code; reprocessing reuses the same ticket_id."""
    db_path = tmp_path / "failed_reprocess.db"
    fail_mode = True

    def handler(*_args: Any) -> SimpleNamespace:
        if fail_mode:
            raise _make_api_error(503, "secret-internal-stacktrace-AIzaSyLeak")
        return SimpleNamespace(
            text=_analysis_json(category=Category.WORKSTATION, priority=Priority.MEDIUM),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    async with Database(db_path) as db:
        metrics = ProcessMetrics()
        settings = _make_settings(db_path, llm_max_retries=1)
        ai_service = AIService(
            settings=settings,
            client=client,
            base_retry_delay=0.0,
            sleep_func=_instant_sleep,
            metrics=metrics,
        )
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
        )

        failed = await service.process_ticket("Монитор на рабочем месте не включается")
        assert failed.processing_status == ProcessingStatus.FAILED
        assert failed.result is None
        assert failed.error_code == "LLM_UNAVAILABLE"
        assert "AIzaSyLeak" not in (failed.status_message or "")
        assert len(models.calls) == 2  # 1 initial + 1 retry

        # Recover LLM and reprocess the exact same ticket_id.
        fail_mode = False
        reprocessed = await service.reprocess_ticket(failed.ticket_id)
        assert reprocessed.ticket_id == failed.ticket_id
        assert reprocessed.created_at == failed.created_at
        assert reprocessed.processing_status == ProcessingStatus.COMPLETED
        assert reprocessed.error_code is None
        assert reprocessed.result is not None
        assert reprocessed.result.ticket_id == failed.ticket_id
        assert reprocessed.result.category == Category.WORKSTATION

        snap = await service.get_metrics()
        assert snap.process.tickets_accepted == 1
        assert snap.process.tickets_failed == 1
        assert snap.process.tickets_completed == 1
        assert snap.process.ticket_reprocesses == 1
        assert snap.process.llm_calls == 2
        assert snap.process.llm_retries == 1
        assert snap.persisted.total_tickets == 1
        assert snap.persisted.completed_tickets == 1
        assert snap.persisted.failed_tickets == 0


async def test_recover_interrupted_processing_tickets_and_skip_active_ones(
    tmp_path: Path,
) -> None:
    """Stuck Processing rows from a crashed run are detected and safely recovered in single-process mode."""
    db_path = tmp_path / "recovery.db"
    crashed_id = uuid4()
    active_gate = asyncio.Event()
    active_entered = asyncio.Event()

    async with Database(db_path) as db:
        # Simulate a ticket left in Processing before crash.
        await db.create_or_get_ticket(
            ticket_id=str(crashed_id),
            description="Не загружаются письма в Outlook после обновления",
        )
        await db.transition_ticket_status(
            str(crashed_id),
            from_statuses=(ProcessingStatus.PENDING.value,),
            to_status=ProcessingStatus.PROCESSING.value,
        )

        async def handler(_attempt: int, _model: str, contents: str, _config: Any) -> SimpleNamespace:
            if "Teams" in contents:
                active_entered.set()
                await active_gate.wait()
            return SimpleNamespace(
                text=_analysis_json(category=Category.EMAIL_OUTLOOK),
                candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
            )

        client, _ = _make_mock_client(handler)
        metrics = ProcessMetrics()
        settings = _make_settings(db_path)
        ai_service = AIService(settings=settings, client=client, metrics=metrics)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
        )

        # Start an unrelated active Processing ticket in the current process.
        active_task = asyncio.create_task(
            service.process_ticket("Не работает демонстрация экрана в Teams")
        )
        await active_entered.wait()

        # Run recovery while active_task is in-flight: crashed_id recovers, active_task is untouched!
        recovered = await service.recover_interrupted_tickets(reprocess=True)
        assert len(recovered) == 1
        assert recovered[0].ticket_id == crashed_id
        assert recovered[0].processing_status == ProcessingStatus.COMPLETED
        assert recovered[0].result is not None
        assert recovered[0].result.ticket_id == crashed_id

        # Re-trying to reprocess an actively Processing ticket raises TicketStateError.
        active_row_stats = await db.get_persisted_stats()
        assert active_row_stats.processing_tickets == 1

        active_gate.set()
        active_result = await active_task
        assert active_result.processing_status == ProcessingStatus.COMPLETED

        with pytest.raises(TicketStateError):
            # Force Processing state to verify TicketStateError guard on reprocess_ticket.
            await db.transition_ticket_status(
                str(active_result.ticket_id),
                from_statuses=(ProcessingStatus.COMPLETED.value,),
                to_status=ProcessingStatus.PROCESSING.value,
            )
            await service.reprocess_ticket(active_result.ticket_id)


async def test_similar_tickets_with_different_business_impact_keep_distinct_priorities(
    tmp_path: Path,
) -> None:
    """Semantically similar tickets with different business impact are NOT merged and preserve distinct priorities."""
    db_path = tmp_path / "no_semantic_cache.db"

    def handler(_attempt: int, _model: str, contents: str, _config: Any) -> SimpleNamespace:
        if "40 сотрудников" in contents:
            payload = _analysis_json(priority=Priority.CRITICAL)
        elif "нет обходного пути" in contents:
            payload = _analysis_json(priority=Priority.HIGH)
        else:
            payload = _analysis_json(priority=Priority.MEDIUM)
        return SimpleNamespace(
            text=payload,
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    async with Database(db_path) as db:
        metrics = ProcessMetrics()
        settings = _make_settings(db_path)
        ai_service = AIService(settings=settings, client=client, metrics=metrics)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
        )

        medium_ticket = await service.process_ticket(
            "Не работает VPN у одного сотрудника, но можно работать через терминал в офисе"
        )
        high_ticket = await service.process_ticket(
            "Не работает VPN у одного сотрудника, и у него нет обходного пути для работы"
        )
        critical_ticket = await service.process_ticket(
            "Не работает VPN у 40 сотрудников финансового отдела, платежи остановлены"
        )

        assert len(models.calls) == 3
        assert medium_ticket.result is not None and medium_ticket.result.priority == Priority.MEDIUM
        assert high_ticket.result is not None and high_ticket.result.priority == Priority.HIGH
        assert critical_ticket.result is not None and critical_ticket.result.priority == Priority.CRITICAL


async def test_load_control_limits_pending_operations_and_saves_pending_ticket(
    tmp_path: Path,
) -> None:
    """When pending operations reach max_pending_operations, excess tickets persist as Pending without queuing."""
    db_path = tmp_path / "load_control.db"
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(*_args: Any) -> SimpleNamespace:
        entered.set()
        await release.wait()
        return SimpleNamespace(
            text=_analysis_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    async with Database(db_path) as db:
        metrics = ProcessMetrics()
        settings = _make_settings(db_path, max_pending_requests=1)
        ai_service = AIService(settings=settings, client=client, metrics=metrics)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
            max_pending_operations=1,
        )

        first_task = asyncio.create_task(
            service.process_ticket("Первая заявка: проблема с подключением к VPN")
        )
        await entered.wait()

        # Second request exceeds max_pending_operations=1 -> persisted as Pending, clear status returned.
        overflow = await service.process_ticket("Вторая заявка: не открывается Outlook")
        assert overflow.processing_status == ProcessingStatus.PENDING
        assert overflow.result is None
        assert overflow.status_message is not None
        assert len(models.calls) == 1

        release.set()
        first_res = await first_task
        assert first_res.processing_status == ProcessingStatus.COMPLETED

        # Once load clears, the saved Pending ticket can be processed with its original ticket_id.
        processed_overflow = await service.reprocess_ticket(overflow.ticket_id)
        assert processed_overflow.ticket_id == overflow.ticket_id
        assert processed_overflow.processing_status == ProcessingStatus.COMPLETED

        # Simulate process restart: new ProcessMetrics vs persisted SQLite stats.
        fresh_metrics = ProcessMetrics()
        restarted_service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=fresh_metrics,
        )
        restarted_snap = await restarted_service.get_metrics()
        assert restarted_snap.process.tickets_accepted == 0
        assert restarted_snap.process.tickets_completed == 0
        assert restarted_snap.persisted.total_tickets == 2
        assert restarted_snap.persisted.completed_tickets == 2


async def test_database_migrates_legacy_tickets_table_and_creates_indexes(tmp_path: Path) -> None:
    """Legacy SQLite schema without history columns migrates cleanly and backfills classification."""
    import sqlite3

    db_path = tmp_path / "legacy.db"
    legacy_id = str(uuid4())
    legacy_result = json.dumps(
        {
            "category": Category.EMAIL_OUTLOOK.value,
            "type": TicketType.INCIDENT.value,
            "priority": Priority.MEDIUM.value,
            "recommendations": ["Проверьте веб-почту."],
            "reasoning": "Проблема с Outlook.",
            "priority_reason": "Есть обходной путь через браузер.",
            "needs_clarification": False,
            "clarifying_questions": [],
            "ticket_id": legacy_id,
            "assignment_group": "Поддержка электронной почты",
            "status": "New",
            "created_at": "2026-12-09T10:00:00.000000Z",
        },
        ensure_ascii=False,
    )

    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE tickets (
            ticket_id TEXT PRIMARY KEY,
            description TEXT NOT NULL,
            processing_status TEXT NOT NULL,
            result_json TEXT,
            idempotency_key TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            error_code TEXT
        );
        """
    )
    conn.execute(
        """
        INSERT INTO tickets (
            ticket_id, description, processing_status, result_json,
            idempotency_key, created_at, updated_at, error_code
        ) VALUES (?, ?, ?, ?, NULL, ?, ?, NULL)
        """,
        (
            legacy_id,
            "Не синхронизируется Outlook",
            ProcessingStatus.COMPLETED.value,
            legacy_result,
            "2026-12-09T10:00:00.000000Z",
            "2026-12-09T10:00:05.000000Z",
        ),
    )
    conn.commit()
    conn.close()

    async with Database(db_path) as db:
        rows, total = await db.list_tickets(category=Category.EMAIL_OUTLOOK.value)
        assert total == 1
        assert len(rows) == 1
        assert rows[0].ticket_id == legacy_id
        assert rows[0].category == Category.EMAIL_OUTLOOK.value
        assert rows[0].priority == Priority.MEDIUM.value
        assert rows[0].ticket_type == TicketType.INCIDENT.value

        # Verify expected indexes exist.
        def _inspect_indexes(c: sqlite3.Connection) -> set[str]:
            res = c.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'tickets'"
            ).fetchall()
            return {r["name"] for r in res}

        index_names = await db._run(_inspect_indexes)
        assert "idx_tickets_created_at" in index_names
        assert "idx_tickets_processing_status_created_at" in index_names
        assert "idx_tickets_category_created_at" in index_names
        assert "idx_tickets_priority_created_at" in index_names
        assert "idx_tickets_session_id_created_at" in index_names


async def test_history_empty_search_filters_sorting_pagination_and_stats(
    tmp_path: Path,
) -> None:
    """History queries support empty state, newest-first sorting, search, filters, pagination, and SQLite stats."""
    db_path = tmp_path / "history_service.db"
    now = datetime(2026, 12, 9, 10, 0, 0, tzinfo=timezone.utc)
    fail_next = False

    def handler(_attempt: int, _model: str, contents: str, _config: Any) -> SimpleNamespace:
        if fail_next:
            raise _make_api_error(503, "Provider down")
        if "Outlook" in contents:
            payload = _analysis_json(
                category=Category.EMAIL_OUTLOOK,
                ticket_type=TicketType.INCIDENT,
                priority=Priority.MEDIUM,
            )
        elif "Teams" in contents:
            payload = _analysis_json(
                category=Category.MICROSOFT_365_TEAMS,
                ticket_type=TicketType.SERVICE_REQUEST,
                priority=Priority.LOW,
            )
        else:
            payload = _analysis_json(
                category=Category.NETWORK_VPN,
                ticket_type=TicketType.INCIDENT,
                priority=Priority.HIGH,
            )
        return SimpleNamespace(
            text=payload,
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    async with Database(db_path, clock=lambda: now) as db:
        settings = _make_settings(db_path, local_demo_mode=True, llm_max_retries=0)
        ai_service = AIService(settings=settings, client=client)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            clock=lambda: now,
        )

        # 1. Empty history & zero stats.
        empty_page = await service.list_tickets()
        assert empty_page.total == 0
        assert empty_page.items == []
        empty_stats = await service.get_ticket_stats()
        assert empty_stats.total_tickets == 0
        assert empty_stats.completed_tickets == 0
        assert empty_stats.awaiting_tickets == 0
        assert empty_stats.failed_tickets == 0

        # 2. Create 5 tickets across categories/priorities/statuses with advancing timestamps.
        t1 = await service.process_ticket("Не открывается Почта Outlook на ПК")
        now += timedelta(seconds=10)
        t2 = await service.process_ticket("Как размыть фон в Teams перед созвоном")
        now += timedelta(seconds=10)
        t3 = await service.process_ticket("Не подключается корпоративный VPN дома")
        now += timedelta(seconds=10)
        fail_next = True
        t4 = await service.process_ticket("Сбой VPN при подключении из командировки")
        fail_next = False
        now += timedelta(seconds=10)
        t5 = await service.process_ticket("Ошибка Outlook при отправке вложений")

        assert t4.processing_status == ProcessingStatus.FAILED

        # 3. Default sorting: newest to oldest (t5 -> t4 -> t3 -> t2 -> t1).
        all_page = await service.list_tickets()
        assert all_page.total == 5
        assert [item.ticket_id for item in all_page.items] == [
            t5.ticket_id,
            t4.ticket_id,
            t3.ticket_id,
            t2.ticket_id,
            t1.ticket_id,
        ]

        # 4. Search by Cyrillic text (case-insensitive) and by UUID, plus SQL injection payload.
        search_text = await service.list_tickets(search="почта")
        assert search_text.total == 1
        assert search_text.items[0].ticket_id == t1.ticket_id

        search_uuid = await service.list_tickets(search=str(t3.ticket_id))
        assert search_uuid.total == 1
        assert search_uuid.items[0].ticket_id == t3.ticket_id

        inj_search = await service.list_tickets(search="'; DROP TABLE tickets; --")
        assert inj_search.total == 0

        # 5. Filters by category, priority, processing_status.
        by_cat = await service.list_tickets(category=Category.EMAIL_OUTLOOK)
        assert by_cat.total == 2
        assert [i.ticket_id for i in by_cat.items] == [t5.ticket_id, t1.ticket_id]

        by_prio = await service.list_tickets(priority=Priority.LOW)
        assert by_prio.total == 1
        assert by_prio.items[0].ticket_id == t2.ticket_id

        by_status = await service.list_tickets(processing_status=ProcessingStatus.FAILED)
        assert by_status.total == 1
        assert by_status.items[0].ticket_id == t4.ticket_id

        # 6. Pagination (limit/offset) returns only requested slice.
        page_1 = await service.list_tickets(limit=2, offset=0)
        page_2 = await service.list_tickets(limit=2, offset=2)
        page_3 = await service.list_tickets(limit=2, offset=4)
        assert page_1.total == 5 and len(page_1.items) == 2
        assert [i.ticket_id for i in page_1.items] == [t5.ticket_id, t4.ticket_id]
        assert [i.ticket_id for i in page_2.items] == [t3.ticket_id, t2.ticket_id]
        assert [i.ticket_id for i in page_3.items] == [t1.ticket_id]

        # 7. Reading saved ticket does NOT call LLM.
        calls_before_read = len(models.calls)
        loaded_t1 = await service.get_ticket(t1.ticket_id)
        assert loaded_t1 is not None and loaded_t1.result is not None
        assert len(models.calls) == calls_before_read

        # 8. SQLite stats before and after Failed ticket retry.
        stats_before = await service.get_ticket_stats()
        assert stats_before.total_tickets == 5
        assert stats_before.completed_tickets == 4
        assert stats_before.failed_tickets == 1
        assert stats_before.awaiting_tickets == 0

        retried_t4 = await service.reprocess_ticket(t4.ticket_id)
        assert retried_t4.ticket_id == t4.ticket_id
        assert retried_t4.processing_status == ProcessingStatus.COMPLETED
        stats_after = await service.get_ticket_stats()
        assert stats_after.total_tickets == 5
        assert stats_after.completed_tickets == 5
        assert stats_after.failed_tickets == 0


async def test_session_isolation_enforced_at_service_layer(tmp_path: Path) -> None:
    """Service layer blocks cross-session read/list/stats/retry and blocks global history outside local demo mode."""
    db_path = tmp_path / "isolation.db"
    fail_session_a = False

    def handler(*_args: Any) -> SimpleNamespace:
        if fail_session_a:
            raise _make_api_error(503, "down")
        return SimpleNamespace(
            text=_analysis_json(category=Category.WORKSTATION, priority=Priority.MEDIUM),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    async with Database(db_path) as db:
        # Public mode (local_demo_mode=False).
        settings = _make_settings(db_path, local_demo_mode=False, llm_max_retries=0)
        ai_service = AIService(settings=settings, client=client)
        service = TicketService(database=db, ai_service=ai_service, settings=settings)

        fail_session_a = True
        ticket_a_failed = await service.process_ticket(
            AnalyzeRequest(description="Не работает монитор у пользователя А", idempotency_key="idem-a"),
            session_id="session-A",
        )
        fail_session_a = False
        ticket_b = await service.process_ticket(
            "Не подключается VPN у пользователя B",
            session_id="session-B",
        )

        # Global list/stats without session_id must fail at service layer when local_demo_mode=False.
        with pytest.raises(TicketAccessDeniedError):
            await service.list_tickets()
        with pytest.raises(TicketAccessDeniedError):
            await service.get_ticket_stats()
        with pytest.raises(TicketAccessDeniedError):
            await service.get_ticket(ticket_a_failed.ticket_id)
        with pytest.raises(TicketAccessDeniedError):
            await service.reprocess_ticket(ticket_a_failed.ticket_id)

        # Session A sees only Session A tickets and stats; Session B sees only Session B.
        list_a = await service.list_tickets(session_id="session-A")
        list_b = await service.list_tickets(session_id="session-B")
        assert list_a.total == 1 and list_a.items[0].ticket_id == ticket_a_failed.ticket_id
        assert list_b.total == 1 and list_b.items[0].ticket_id == ticket_b.ticket_id
        assert (await service.get_ticket_stats(session_id="session-A")).total_tickets == 1
        assert (await service.get_ticket_stats(session_id="session-B")).total_tickets == 1

        # Cross-session get_ticket and reprocess_ticket are denied at service layer without calling LLM.
        calls_before = len(models.calls)
        with pytest.raises(TicketAccessDeniedError):
            await service.get_ticket(ticket_a_failed.ticket_id, session_id="session-B")
        with pytest.raises(TicketAccessDeniedError):
            await service.reprocess_ticket(ticket_a_failed.ticket_id, session_id="session-B")
        with pytest.raises(IdempotencyConflictError):
            await service.process_ticket(
                AnalyzeRequest(description="Не работает монитор у пользователя А", idempotency_key="idem-a"),
                session_id="session-B",
            )
        assert len(models.calls) == calls_before

        # Owner session A can inspect and retry its own Failed ticket.
        retried_a = await service.reprocess_ticket(ticket_a_failed.ticket_id, session_id="session-A")
        assert retried_a.processing_status == ProcessingStatus.COMPLETED
        assert retried_a.ticket_id == ticket_a_failed.ticket_id


async def test_process_ticket_masks_sensitive_data_before_sqlite_and_gemini(tmp_path: Path) -> None:
    """Passwords, emails, and phones are masked before SQLite persistence and Gemini calls."""
    import sqlite3

    db_path = tmp_path / "masked.db"
    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_analysis_json(category=Category.EMAIL_OUTLOOK, priority=Priority.MEDIUM),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    fictional_password = "FakeSecret#2026"
    fictional_email = "olga.sokolova@fictional-example.ru"
    fictional_phone = "+7 (999) 888-77-66"
    raw_description = (
        f"Не могу войти в Outlook. Почта: {fictional_email}, "
        f"пароль: {fictional_password}, мой телефон {fictional_phone}."
    )

    async with Database(db_path) as db:
        settings = _make_settings(db_path)
        ai_service = AIService(settings=settings, client=client)
        service = TicketService(database=db, ai_service=ai_service, settings=settings)

        record = await service.process_ticket(
            AnalyzeRequest(description=raw_description, idempotency_key="mask-idem-1")
        )
        assert record.processing_status == ProcessingStatus.COMPLETED
        for secret in (fictional_password, fictional_email, fictional_phone):
            assert secret not in record.description
        assert PASSWORD_PLACEHOLDER in record.description
        assert EMAIL_PLACEHOLDER in record.description
        assert PHONE_PLACEHOLDER in record.description

        # Verify Gemini request received masked description only.
        assert len(models.calls) == 1
        sent_to_llm = models.calls[0]["contents"]
        for secret in (fictional_password, fictional_email, fictional_phone):
            assert secret not in sent_to_llm
        assert PASSWORD_PLACEHOLDER in sent_to_llm
        assert EMAIL_PLACEHOLDER in sent_to_llm
        assert PHONE_PLACEHOLDER in sent_to_llm

        # Idempotent replay with the same raw input still succeeds cleanly.
        replay = await service.process_ticket(
            AnalyzeRequest(description=raw_description, idempotency_key="mask-idem-1")
        )
        assert replay.ticket_id == record.ticket_id
        assert len(models.calls) == 1

    # Inspect raw SQLite file directly to confirm no unmasked secrets were written to disk.
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT description FROM tickets").fetchall()
        assert len(rows) == 1
        persisted_description = rows[0][0]
        for secret in (fictional_password, fictional_email, fictional_phone):
            assert secret not in persisted_description
        assert PASSWORD_PLACEHOLDER in persisted_description
        assert EMAIL_PLACEHOLDER in persisted_description
        assert PHONE_PLACEHOLDER in persisted_description
