"""Load testing, caching verification, and error resilience runner for AI HelpDesk Assistant.

Runs 8 deterministic scenarios directly against the real application service stack
(`TicketService`, `AIService`, `CacheService`, `Database`) using a configurable
mock Gemini client instead of live Gemini API calls.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import math
import os
import platform
import re
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final
from uuid import UUID

import httpx
from google.genai import errors as genai_errors
from google.genai import types

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.config import Settings  # noqa: E402
from app.database import Database  # noqa: E402
from app.exceptions import IdempotencyConflictError  # noqa: E402
from app.metrics import ProcessMetrics  # noqa: E402
from app.prompts import USER_TICKET_TAG  # noqa: E402
from app.schemas import (  # noqa: E402
    AnalyzeRequest,
    Category,
    Priority,
    ProcessingStatus,
    TicketRecord,
    TicketType,
)
from app.services.ai_service import AIService  # noqa: E402
from app.services.cache_service import CacheService  # noqa: E402
from app.services.ticket_service import TicketService  # noqa: E402

DEFAULT_LOAD_RESULTS_PATH: Final[Path] = _REPO_ROOT / "evaluation" / "load_results.json"

_TICKET_TAG_RE: Final[re.Pattern[str]] = re.compile(
    rf"<{USER_TICKET_TAG}>\s*(.*?)\s*</{USER_TICKET_TAG}>",
    re.DOTALL,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _extract_ticket_text(contents: Any) -> str:
    """Extract the inner ticket text from the formatted prompt user message."""
    if not isinstance(contents, str):
        return str(contents)
    match = _TICKET_TAG_RE.search(contents)
    if match:
        return match.group(1).strip()
    return contents.strip()


def _make_api_error(code: int, message: str = "Simulated provider error") -> genai_errors.APIError:
    """Construct a realistic google-genai ClientError or ServerError."""
    status_label = "RESOURCE_EXHAUSTED" if code == 429 else "UNAVAILABLE"
    payload = {"error": {"code": code, "status": status_label, "message": message}}
    response = httpx.Response(status_code=code)
    if 400 <= code < 500:
        return genai_errors.ClientError(code, payload, response)
    return genai_errors.ServerError(code, payload, response)


def _deterministic_analysis_json(ticket_text: str) -> str:
    """Produce a schema-valid AIAnalysis JSON tailored to ticket semantics and impact."""
    lower = ticket_text.lower()

    if "помогите, ничего не работает" in lower or len(lower) < 12:
        payload = {
            "category": None,
            "type": None,
            "priority": None,
            "recommendations": [],
            "reasoning": "Недостаточно данных о затронутом сервисе и симптомах.",
            "priority_reason": "Невозможно определить приоритет без масштаба и влияния.",
            "needs_clarification": True,
            "clarifying_questions": ["Какой именно сервис или устройство не работает?"],
        }
        return json.dumps(payload, ensure_ascii=False)

    if "консультация" in lower or "подскажите" in lower or "как настроить" in lower:
        cat = Category.EMAIL_OUTLOOK.value if "outlook" in lower else Category.IT_SERVICES.value
        payload = {
            "category": cat,
            "type": TicketType.SERVICE_REQUEST.value,
            "priority": Priority.LOW.value,
            "recommendations": ["Откройте раздел параметров приложения и выполните настройку по инструкции."],
            "reasoning": "Консультационный запрос без признаков нарушения работы сервиса.",
            "priority_reason": "Информационный запрос без влияния на бизнес-процессы.",
            "needs_clarification": False,
            "clarifying_questions": [],
        }
        return json.dumps(payload, ensure_ascii=False)

    if "у всей компании" in lower or "у всего финансового отдела" in lower or "остановлены" in lower:
        if "почт" in lower or "exchange" in lower or "outlook" in lower:
            cat = Category.EMAIL_OUTLOOK.value
        else:
            cat = Category.IT_SERVICES.value
        payload = {
            "category": cat,
            "type": TicketType.INCIDENT.value,
            "priority": Priority.CRITICAL.value,
            "recommendations": ["Немедленно эскалируйте массовый сбой дежурной команде сопровождения."],
            "reasoning": "Массовая недоступность критичного корпоративного сервиса у подразделений.",
            "priority_reason": "Полная остановка критичных бизнес-процессов компании.",
            "needs_clarification": False,
            "clarifying_questions": [],
        }
        return json.dumps(payload, ensure_ascii=False)

    if "vpn" in lower:
        has_workaround = "обходн" in lower and "нет" not in lower.split("обходн")[-1][:20]
        if "через веб-портал" in lower or "могу продолжать" in lower:
            has_workaround = True
        priority = Priority.MEDIUM.value if has_workaround else Priority.HIGH.value
        reason = (
            "Есть рабочий обходной путь через веб-портал для одного пользователя."
            if has_workaround
            else "Удалённая работа полностью заблокирована без обходного пути."
        )
        payload = {
            "category": Category.NETWORK_VPN.value,
            "type": TicketType.INCIDENT.value,
            "priority": priority,
            "recommendations": [
                "Проверьте интернет-соединение и перезапустите VPN-клиент.",
                "При сохранении ошибки передайте её код в HelpDesk.",
            ],
            "reasoning": "Проблема относится к подключению через корпоративный VPN.",
            "priority_reason": reason,
            "needs_clarification": False,
            "clarifying_questions": [],
        }
        return json.dumps(payload, ensure_ascii=False)

    if "outlook" in lower or "почт" in lower:
        has_workaround = "веб-почт" in lower or "через браузер" in lower
        payload = {
            "category": Category.EMAIL_OUTLOOK.value,
            "type": TicketType.INCIDENT.value,
            "priority": Priority.MEDIUM.value if has_workaround else Priority.HIGH.value,
            "recommendations": ["Перезапустите Outlook и проверьте подключение к сети."],
            "reasoning": "Инцидент связан с работой почтового клиента Outlook.",
            "priority_reason": (
                "Ограничена работа клиента одного пользователя при наличии веб-почты."
                if has_workaround
                else "Недоступна корпоративная почта без обходного пути."
            ),
            "needs_clarification": False,
            "clarifying_questions": [],
        }
        return json.dumps(payload, ensure_ascii=False)

    if "учётн" in lower or "учетн" in lower or "windows" in lower or "ad" in lower:
        is_request = "доступ к папке" in lower or "запрос доступа" in lower
        payload = {
            "category": Category.ACTIVE_DIRECTORY.value,
            "type": TicketType.SERVICE_REQUEST.value if is_request else TicketType.INCIDENT.value,
            "priority": Priority.LOW.value if is_request else Priority.HIGH.value,
            "recommendations": ["Обратитесь в HelpDesk для проверки прав или разблокировки учётной записи."],
            "reasoning": "Обращение связано с доменной учётной записью Active Directory.",
            "priority_reason": (
                "Плановый запрос предоставления доступа."
                if is_request
                else "Невозможно войти в рабочую систему без обходного пути."
            ),
            "needs_clarification": False,
            "clarifying_questions": [],
        }
        return json.dumps(payload, ensure_ascii=False)

    if "teams" in lower:
        payload = {
            "category": Category.MICROSOFT_365_TEAMS.value,
            "type": TicketType.INCIDENT.value,
            "priority": Priority.MEDIUM.value,
            "recommendations": ["Перезапустите Microsoft Teams или используйте веб-версию."],
            "reasoning": "Сбой клиента Microsoft Teams.",
            "priority_reason": "Ограничена функция видеосвязи у одного пользователя.",
            "needs_clarification": False,
            "clarifying_questions": [],
        }
        return json.dumps(payload, ensure_ascii=False)

    if "монитор" in lower or "ноутбук" in lower or "принтер" in lower:
        payload = {
            "category": Category.WORKSTATION.value,
            "type": TicketType.INCIDENT.value,
            "priority": Priority.MEDIUM.value,
            "recommendations": ["Проверьте кабель питания и обратитесь в поддержку рабочих мест."],
            "reasoning": "Неисправность оборудования рабочего места.",
            "priority_reason": "Затронуто рабочее место одного сотрудника.",
            "needs_clarification": False,
            "clarifying_questions": [],
        }
        return json.dumps(payload, ensure_ascii=False)

    payload = {
        "category": Category.IT_SERVICES.value,
        "type": TicketType.INCIDENT.value,
        "priority": Priority.MEDIUM.value,
        "recommendations": ["Зафиксируйте текст ошибки и передайте обращение в HelpDesk."],
        "reasoning": "Инцидент в работе корпоративного сервиса.",
        "priority_reason": "Ограничение работы отдельного пользователя без признаков массового сбоя.",
        "needs_clarification": False,
        "clarifying_questions": [],
    }
    return json.dumps(payload, ensure_ascii=False)


class MockGeminiModels:
    """Async mock implementation matching `google.genai.Client.aio.models.generate_content`."""

    def __init__(
        self,
        *,
        delay_seconds: float = 0.01,
        scripted_behavior: Callable[[int, str], Any] | None = None,
    ) -> None:
        self.delay_seconds = delay_seconds
        self.scripted_behavior = scripted_behavior
        self.call_count = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self._lock = asyncio.Lock()

    async def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: Any = None,
    ) -> Any:
        _ = (model, config)
        async with self._lock:
            self.call_count += 1
            call_num = self.call_count
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)

        try:
            if self.delay_seconds > 0:
                await asyncio.sleep(self.delay_seconds)

            ticket_text = _extract_ticket_text(contents)
            if self.scripted_behavior is not None:
                outcome = self.scripted_behavior(call_num, ticket_text)
                if isinstance(outcome, BaseException):
                    raise outcome
                if isinstance(outcome, str):
                    raw_text = outcome
                else:
                    return outcome
            else:
                raw_text = _deterministic_analysis_json(ticket_text)

            return SimpleNamespace(
                text=raw_text,
                candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
            )
        finally:
            async with self._lock:
                self.in_flight -= 1


def make_mock_client(
    *,
    delay_seconds: float = 0.01,
    scripted_behavior: Callable[[int, str], Any] | None = None,
) -> tuple[SimpleNamespace, MockGeminiModels]:
    """Create a mock google-genai Client and expose its MockGeminiModels counter."""
    models = MockGeminiModels(
        delay_seconds=delay_seconds,
        scripted_behavior=scripted_behavior,
    )
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    return client, models


def compute_p95(values: list[float]) -> float:
    """Compute nearest-rank P95 latency in milliseconds."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return round(ordered[index], 2)


def get_hardware_metadata() -> dict[str, Any]:
    """Collect available local hardware and Python runtime parameters."""
    ram_gb: float | None = None
    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            ram_gb = round(stat.ullTotalPhys / (1024**3), 2)

    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": ram_gb,
        "python_version": platform.python_version(),
    }


@dataclass(frozen=True, slots=True)
class LoadSimConfig:
    """Configuration for controlled mock load-test simulation."""

    mock_delay_seconds: float = 0.015
    client_concurrency: int = 25
    llm_max_concurrency: int = 10
    llm_requests_per_minute: int = 10000
    llm_timeout_seconds: float = 10.0
    llm_max_retries: int = 2
    max_pending_requests: int = 50
    cache_ttl_seconds: int = 3600
    retry_base_delay_seconds: float = 0.02
    retry_max_delay_seconds: float = 0.05


def _build_settings(db_path: Path, cfg: LoadSimConfig, *, max_retries: int | None = None) -> Settings:
    return Settings(
        gemini_api_key="AIzaSyLoadTestMockKeyNotReal123",
        gemini_model="gemini-mock-load",
        database_path=db_path,
        llm_timeout_seconds=cfg.llm_timeout_seconds,
        llm_max_retries=cfg.llm_max_retries if max_retries is None else max_retries,
        llm_max_concurrency=cfg.llm_max_concurrency,
        llm_requests_per_minute=cfg.llm_requests_per_minute,
        cache_ttl_seconds=cfg.cache_ttl_seconds,
        max_pending_requests=cfg.max_pending_requests,
        stale_processing_seconds=60.0,
        log_level="WARNING",
    )


async def _run_controlled_batch(
    requests: list[AnalyzeRequest | str],
    service: TicketService,
    *,
    concurrency: int,
) -> tuple[list[TicketRecord], list[float], list[str]]:
    """Dispatch requests under a bounded asyncio.Semaphore and measure per-request latency."""
    sem = asyncio.Semaphore(concurrency)
    records: list[TicketRecord] = []
    latencies_ms: list[float] = []
    errors: list[str] = []

    async def _worker(req: AnalyzeRequest | str) -> None:
        async with sem:
            t0 = time.perf_counter()
            try:
                rec = await service.process_ticket(req)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                records.append(rec)
            except Exception as exc:
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                errors.append(type(exc).__name__)

    await asyncio.gather(*(_worker(req) for req in requests))
    return records, latencies_ms, errors


def _summarize_scenario(
    *,
    scenario_id: str,
    title: str,
    incoming_requests: int,
    records: list[TicketRecord],
    latencies_ms: list[float],
    total_duration_seconds: float,
    models: MockGeminiModels,
    metrics: ProcessMetrics,
    persisted_stats: Any,
    passed: bool,
    checks: dict[str, Any],
    notes: str | None = None,
) -> dict[str, Any]:
    snap = metrics.snapshot()
    unique_ids = {str(r.ticket_id) for r in records}
    completed = sum(1 for r in records if r.processing_status == ProcessingStatus.COMPLETED)
    failed = sum(1 for r in records if r.processing_status == ProcessingStatus.FAILED)
    pending = sum(1 for r in records if r.processing_status == ProcessingStatus.PENDING)
    processing = sum(1 for r in records if r.processing_status == ProcessingStatus.PROCESSING)

    cache_hit_rate = round(snap.cache_hits / incoming_requests, 4) if incoming_requests else 0.0
    avg_latency = round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0
    p95_latency = compute_p95(latencies_ms)
    throughput = round(incoming_requests / total_duration_seconds, 2) if total_duration_seconds > 0 else 0.0

    # Verify persisted state matches processed tickets and nothing vanished.
    persistence_verified = (
        persisted_stats.total_tickets == len(unique_ids)
        and persisted_stats.processing_tickets == 0
    )

    return {
        "scenario_id": scenario_id,
        "title": title,
        "passed": bool(passed and persistence_verified),
        "metrics": {
            "incoming_requests": incoming_requests,
            "persisted_tickets": persisted_stats.total_tickets,
            "completed_tickets": persisted_stats.completed_tickets,
            "failed_tickets": persisted_stats.failed_tickets,
            "pending_tickets": persisted_stats.pending_tickets,
            "processing_tickets": persisted_stats.processing_tickets,
            "returned_completed": completed,
            "returned_failed": failed,
            "returned_pending": pending,
            "returned_processing": processing,
            "unique_ticket_ids": len(unique_ids),
            "mock_llm_calls": models.call_count,
            "mock_max_in_flight": models.max_in_flight,
            "cache_hits": snap.cache_hits,
            "cache_misses": snap.cache_misses,
            "cache_hit_rate": cache_hit_rate,
            "llm_retries": snap.llm_retries,
            "ticket_reprocesses": snap.ticket_reprocesses,
            "idempotency_replays": snap.idempotency_replays,
            "idempotency_conflicts": snap.idempotency_conflicts,
            "avg_latency_ms": avg_latency,
            "p95_latency_ms": p95_latency,
            "throughput_rps": throughput,
            "total_duration_seconds": round(total_duration_seconds, 4),
            "persistence_verified": persistence_verified,
        },
        "checks": checks,
        "notes": notes,
    }


async def _setup_stack(
    tmp_dir: Path,
    db_name: str,
    cfg: LoadSimConfig,
    *,
    scripted_behavior: Callable[[int, str], Any] | None = None,
    max_retries: int | None = None,
) -> tuple[Database, AIService, TicketService, MockGeminiModels, ProcessMetrics]:
    db_path = tmp_dir / db_name
    settings = _build_settings(db_path, cfg, max_retries=max_retries)
    metrics = ProcessMetrics()
    database = Database(settings.database_path)
    await database.initialize()

    client, models = make_mock_client(
        delay_seconds=cfg.mock_delay_seconds,
        scripted_behavior=scripted_behavior,
    )
    ai_service = AIService(
        settings=settings,
        client=client,
        metrics=metrics,
        base_retry_delay=cfg.retry_base_delay_seconds,
        max_retry_delay=cfg.retry_max_delay_seconds,
        rate_limit_period_seconds=60.0,
    )
    cache_service = CacheService(
        database,
        ttl_seconds=settings.cache_ttl_seconds,
        metrics=metrics,
    )
    ticket_service = TicketService(
        database=database,
        ai_service=ai_service,
        cache_service=cache_service,
        settings=settings,
        metrics=metrics,
    )
    return database, ai_service, ticket_service, models, metrics


async def _run_scenario_1(tmp_dir: Path, cfg: LoadSimConfig) -> dict[str, Any]:
    db, ai, svc, models, metrics = await _setup_stack(tmp_dir, "s1.db", cfg)
    try:
        requests = [f"Базовое обращение #{i}: не работает корпоративный VPN." for i in range(1, 11)]
        t0 = time.perf_counter()
        records, latencies, errors = await _run_controlled_batch(requests, svc, concurrency=5)
        duration = time.perf_counter() - t0
        stats = await db.get_persisted_stats()
        passed = (
            not errors
            and stats.total_tickets == 10
            and stats.completed_tickets == 10
            and models.call_count == 10
            and len({r.ticket_id for r in records}) == 10
        )
        return _summarize_scenario(
            scenario_id="scenario_1",
            title="10 обращений для базовой проверки",
            incoming_requests=10,
            records=records,
            latencies_ms=latencies,
            total_duration_seconds=duration,
            models=models,
            metrics=metrics,
            persisted_stats=stats,
            passed=passed,
            checks={"errors": errors, "expected_mock_calls": 10},
        )
    finally:
        await ai.aclose()
        await db.close()


async def _run_scenario_2(tmp_dir: Path, cfg: LoadSimConfig) -> dict[str, Any]:
    db, ai, svc, models, metrics = await _setup_stack(tmp_dir, "s2.db", cfg)
    try:
        requests = [
            f"Уникальное обращение #{i}: ошибка синхронизации Outlook на рабочей станции ws-{i}."
            for i in range(1, 101)
        ]
        t0 = time.perf_counter()
        records, latencies, errors = await _run_controlled_batch(
            requests, svc, concurrency=cfg.client_concurrency
        )
        duration = time.perf_counter() - t0
        stats = await db.get_persisted_stats()
        passed = (
            not errors
            and stats.total_tickets == 100
            and stats.completed_tickets == 100
            and models.call_count == 100
            and len({r.ticket_id for r in records}) == 100
            and models.max_in_flight <= cfg.llm_max_concurrency
        )
        return _summarize_scenario(
            scenario_id="scenario_2",
            title="100 различных обращений с ограниченной параллельностью",
            incoming_requests=100,
            records=records,
            latencies_ms=latencies,
            total_duration_seconds=duration,
            models=models,
            metrics=metrics,
            persisted_stats=stats,
            passed=passed,
            checks={
                "errors": errors,
                "max_in_flight_within_limit": models.max_in_flight <= cfg.llm_max_concurrency,
            },
        )
    finally:
        await ai.aclose()
        await db.close()


async def _run_scenario_3(tmp_dir: Path, cfg: LoadSimConfig) -> dict[str, Any]:
    db, ai, svc, models, metrics = await _setup_stack(tmp_dir, "s3.db", cfg)
    try:
        same_text = "В десктопном Outlook перестали загружаться новые письма, но веб-почта работает."
        requests = [same_text for _ in range(500)]
        t0 = time.perf_counter()
        records, latencies, errors = await _run_controlled_batch(
            requests, svc, concurrency=cfg.client_concurrency
        )
        duration = time.perf_counter() - t0
        stats = await db.get_persisted_stats()
        unique_ids = {r.ticket_id for r in records}
        passed = (
            not errors
            and stats.total_tickets == 500
            and stats.completed_tickets == 500
            and len(unique_ids) == 500
            and models.call_count == 1
        )
        return _summarize_scenario(
            scenario_id="scenario_3",
            title="500 полностью одинаковых обращений (кэш + single-flight)",
            incoming_requests=500,
            records=records,
            latencies_ms=latencies,
            total_duration_seconds=duration,
            models=models,
            metrics=metrics,
            persisted_stats=stats,
            passed=passed,
            checks={
                "errors": errors,
                "single_flight_and_cache_exact_one_llm_call": models.call_count == 1,
                "all_500_distinct_uuids": len(unique_ids) == 500,
            },
            notes="Первая волна одновременных запросов объединена через SingleFlight (1 вызов LLM), последующие обслужены из exact-match кэша.",
        )
    finally:
        await ai.aclose()
        await db.close()


async def _run_scenario_4(tmp_dir: Path, cfg: LoadSimConfig) -> dict[str, Any]:
    db, ai, svc, models, metrics = await _setup_stack(tmp_dir, "s4.db", cfg)
    try:
        repeated = "Не работает подключение к корпоративному VPN, при этом почта доступна через браузер."
        unique_list = [
            f"Уникальный инцидент #{i}: сбой приложения рабочий-модуль-{i} на ПК-{i}."
            for i in range(1, 501)
        ]
        # Interleave identical and unique requests deterministically.
        requests: list[str] = []
        for idx in range(500):
            requests.append(repeated)
            requests.append(unique_list[idx])

        t0 = time.perf_counter()
        records, latencies, errors = await _run_controlled_batch(
            requests, svc, concurrency=cfg.client_concurrency
        )
        duration = time.perf_counter() - t0
        stats = await db.get_persisted_stats()
        unique_ids = {r.ticket_id for r in records}
        passed = (
            not errors
            and stats.total_tickets == 1000
            and stats.completed_tickets == 1000
            and len(unique_ids) == 1000
            and models.call_count == 501
        )
        return _summarize_scenario(
            scenario_id="scenario_4",
            title="1000 обращений (500 одинаковых + 500 уникальных)",
            incoming_requests=1000,
            records=records,
            latencies_ms=latencies,
            total_duration_seconds=duration,
            models=models,
            metrics=metrics,
            persisted_stats=stats,
            passed=passed,
            checks={
                "errors": errors,
                "expected_501_mock_calls": models.call_count == 501,
                "all_1000_distinct_uuids": len(unique_ids) == 1000,
            },
        )
    finally:
        await ai.aclose()
        await db.close()


async def _run_scenario_5(tmp_dir: Path, cfg: LoadSimConfig) -> dict[str, Any]:
    db, ai, svc, models, metrics = await _setup_stack(tmp_dir, "s5.db", cfg)
    try:
        pairs = [
            (
                "vpn_with_workaround",
                "Не работает корпоративный VPN, но к почте и задачам захожу через веб-портал и могу продолжать работу.",
                Category.NETWORK_VPN,
                TicketType.INCIDENT,
                Priority.MEDIUM,
            ),
            (
                "vpn_blocked",
                "Не работает корпоративный VPN, удалённая работа полностью остановлена, обходного пути нет.",
                Category.NETWORK_VPN,
                TicketType.INCIDENT,
                Priority.HIGH,
            ),
            (
                "outlook_single_workaround",
                "Не работает синхронизация Outlook на одном ПК, через веб-почту в браузере письма открываются.",
                Category.EMAIL_OUTLOOK,
                TicketType.INCIDENT,
                Priority.MEDIUM,
            ),
            (
                "outlook_company_outage",
                "Корпоративная почта Exchange полностью не работает у всей компании, письма не доходят и отправка остановлена.",
                Category.EMAIL_OUTLOOK,
                TicketType.INCIDENT,
                Priority.CRITICAL,
            ),
            (
                "erp_consultation",
                "Консультация: как настроить выгрузку отчёта в корпоративной ERP?",
                Category.IT_SERVICES,
                TicketType.SERVICE_REQUEST,
                Priority.LOW,
            ),
            (
                "erp_mass_outage",
                "Корпоративная ERP-система недоступна у всего финансового отдела, платежи остановлены.",
                Category.IT_SERVICES,
                TicketType.INCIDENT,
                Priority.CRITICAL,
            ),
        ]

        # Run 2 passes (6 unique semantic variants x 2 = 12 requests) to test both miss and exact cache hit.
        requests = [text for _, text, _, _, _ in pairs] * 2
        t0 = time.perf_counter()
        records, latencies, errors = await _run_controlled_batch(requests, svc, concurrency=6)
        duration = time.perf_counter() - t0
        stats = await db.get_persisted_stats()

        by_desc: dict[str, list[TicketRecord]] = {}
        for rec in records:
            by_desc.setdefault(rec.description, []).append(rec)

        mismatch_details: list[str] = []
        for label, text, exp_cat, exp_type, exp_prio in pairs:
            matched = by_desc.get(text, [])
            if len(matched) != 2:
                mismatch_details.append(f"{label}: expected 2 records, got {len(matched)}")
                continue
            for item in matched:
                assert item.result is not None
                if (
                    item.result.category != exp_cat
                    or item.result.type != exp_type
                    or item.result.priority != exp_prio
                ):
                    mismatch_details.append(
                        f"{label}: got ({item.result.category}, {item.result.type}, {item.result.priority})"
                    )

        passed = (
            not errors
            and not mismatch_details
            and stats.total_tickets == 12
            and stats.completed_tickets == 12
            and models.call_count == 6
        )
        return _summarize_scenario(
            scenario_id="scenario_5",
            title="Семантически похожие обращения с различным влиянием на бизнес",
            incoming_requests=12,
            records=records,
            latencies_ms=latencies,
            total_duration_seconds=duration,
            models=models,
            metrics=metrics,
            persisted_stats=stats,
            passed=passed,
            checks={
                "errors": errors,
                "semantic_separation_ok": not mismatch_details,
                "mismatches": mismatch_details,
                "distinct_cache_keys_calls": models.call_count,
            },
            notes="Проверено отсутствие коллизий кэша между парными формулировками (Medium vs High/Critical, Service Request vs Incident).",
        )
    finally:
        await ai.aclose()
        await db.close()


async def _run_scenario_6(tmp_dir: Path, cfg: LoadSimConfig) -> dict[str, Any]:
    # Simulate transient 429 on 1st attempt and 503 on 2nd attempt per ticket (succeeds on 3rd).
    attempts_by_ticket: dict[str, int] = {}

    def transient_behavior(_call_num: int, ticket_text: str) -> Any:
        count = attempts_by_ticket.get(ticket_text, 0) + 1
        attempts_by_ticket[ticket_text] = count
        if count == 1:
            return _make_api_error(429, "Temporary per-minute rate limit")
        if count == 2:
            return _make_api_error(503, "Temporary service unavailable")
        return _deterministic_analysis_json(ticket_text)

    db, ai, svc, models, metrics = await _setup_stack(
        tmp_dir,
        "s6.db",
        cfg,
        scripted_behavior=transient_behavior,
        max_retries=2,
    )
    try:
        requests = [
            f"Обращение с временными ошибками #{i}: не открывается корпоративный портал."
            for i in range(1, 11)
        ]
        t0 = time.perf_counter()
        records, latencies, errors = await _run_controlled_batch(requests, svc, concurrency=5)
        duration = time.perf_counter() - t0
        stats = await db.get_persisted_stats()
        snap = metrics.snapshot()
        passed = (
            not errors
            and stats.total_tickets == 10
            and stats.completed_tickets == 10
            and stats.failed_tickets == 0
            and models.call_count == 30
            and snap.llm_retries == 20
        )
        return _summarize_scenario(
            scenario_id="scenario_6",
            title="Симуляция временных ошибок 429 и 503 с успешным повтором",
            incoming_requests=10,
            records=records,
            latencies_ms=latencies,
            total_duration_seconds=duration,
            models=models,
            metrics=metrics,
            persisted_stats=stats,
            passed=passed,
            checks={
                "errors": errors,
                "simulated_429_and_503_recovered": stats.completed_tickets == 10,
                "expected_30_attempts_with_20_retries": models.call_count == 30 and snap.llm_retries == 20,
            },
            notes="Каждая заявка получала 429 на 1-й попытке и 503 на 2-й попытке, успешно завершаясь на 3-й попытке.",
        )
    finally:
        await ai.aclose()
        await db.close()


async def _run_scenario_7(tmp_dir: Path, cfg: LoadSimConfig) -> dict[str, Any]:
    outage_active = True

    def outage_behavior(_call_num: int, ticket_text: str) -> Any:
        if outage_active:
            return _make_api_error(503, "Persistent Gemini outage")
        return _deterministic_analysis_json(ticket_text)

    db, ai, svc, models, metrics = await _setup_stack(
        tmp_dir,
        "s7.db",
        cfg,
        scripted_behavior=outage_behavior,
        max_retries=1,
    )
    try:
        requests = [
            f"Обращение при сбое LLM #{i}: заблокирована учётная запись Windows."
            for i in range(1, 11)
        ]
        t0 = time.perf_counter()
        failed_records, latencies_fail, errors_fail = await _run_controlled_batch(
            requests, svc, concurrency=5
        )
        stats_after_outage = await db.get_persisted_stats()

        # Recover provider and reprocess every Failed ticket keeping original ticket_id.
        outage_active = False
        reprocess_latencies: list[float] = []
        reprocessed_records: list[TicketRecord] = []
        sem = asyncio.Semaphore(5)

        async def _reprocess_one(tid: UUID) -> None:
            async with sem:
                rt0 = time.perf_counter()
                rec = await svc.reprocess_ticket(tid)
                reprocess_latencies.append((time.perf_counter() - rt0) * 1000.0)
                reprocessed_records.append(rec)

        await asyncio.gather(*(_reprocess_one(r.ticket_id) for r in failed_records))
        duration = time.perf_counter() - t0
        stats_final = await db.get_persisted_stats()

        original_ids = {r.ticket_id for r in failed_records}
        reprocessed_ids = {r.ticket_id for r in reprocessed_records}

        passed = (
            not errors_fail
            and stats_after_outage.total_tickets == 10
            and stats_after_outage.failed_tickets == 10
            and stats_final.total_tickets == 10
            and stats_final.completed_tickets == 10
            and stats_final.failed_tickets == 0
            and original_ids == reprocessed_ids
        )
        return _summarize_scenario(
            scenario_id="scenario_7",
            title="Постоянная недоступность LLM, Failed-заявки и повторная обработка",
            incoming_requests=10,
            records=reprocessed_records,
            latencies_ms=latencies_fail + reprocess_latencies,
            total_duration_seconds=duration,
            models=models,
            metrics=metrics,
            persisted_stats=stats_final,
            passed=passed,
            checks={
                "outage_persisted_failed_count": stats_after_outage.failed_tickets,
                "reprocessed_completed_count": stats_final.completed_tickets,
                "ticket_ids_preserved": original_ids == reprocessed_ids,
                "no_duplicate_tickets_created": stats_final.total_tickets == 10,
            },
            notes="Фаза 1: зафиксированы 10 Failed-заявок в SQLite; Фаза 2: после восстановления LLM все 10 заявок повторно обработаны с сохранением исходных UUID.",
        )
    finally:
        await ai.aclose()
        await db.close()


async def _run_scenario_8(tmp_dir: Path, cfg: LoadSimConfig) -> dict[str, Any]:
    db, ai, svc, models, metrics = await _setup_stack(tmp_dir, "s8.db", cfg)
    try:
        key = "idem-load-test-key-001"
        same_desc = "Не могу подключиться к Microsoft Teams перед собранием."
        same_payload = AnalyzeRequest(description=same_desc, idempotency_key=key)

        t0 = time.perf_counter()
        # 10 concurrent + 10 sequential replays with identical idempotency_key.
        concurrent_records, lat_c, err_c = await _run_controlled_batch(
            [same_payload for _ in range(10)],
            svc,
            concurrency=10,
        )
        seq_records: list[TicketRecord] = []
        lat_s: list[float] = []
        for _ in range(10):
            rt0 = time.perf_counter()
            seq_records.append(await svc.process_ticket(same_payload))
            lat_s.append((time.perf_counter() - rt0) * 1000.0)

        # Also verify conflicting description with same key raises IdempotencyConflictError.
        conflict_rejected = False
        try:
            await svc.process_ticket(
                AnalyzeRequest(
                    description="Совсем другое обращение с тем же ключом идемпотентности.",
                    idempotency_key=key,
                )
            )
        except IdempotencyConflictError:
            conflict_rejected = True

        duration = time.perf_counter() - t0
        all_records = concurrent_records + seq_records
        unique_ids = {r.ticket_id for r in all_records}
        stats = await db.get_persisted_stats()
        snap = metrics.snapshot()

        passed = (
            not err_c
            and stats.total_tickets == 1
            and stats.completed_tickets == 1
            and len(unique_ids) == 1
            and models.call_count == 1
            and snap.idempotency_replays == 19
            and conflict_rejected
            and snap.idempotency_conflicts == 1
        )
        return _summarize_scenario(
            scenario_id="scenario_8",
            title="Повторная отправка одного idempotency_key",
            incoming_requests=20,
            records=all_records,
            latencies_ms=lat_c + lat_s,
            total_duration_seconds=duration,
            models=models,
            metrics=metrics,
            persisted_stats=stats,
            passed=passed,
            checks={
                "errors": err_c,
                "single_ticket_row_in_sqlite": stats.total_tickets == 1,
                "single_unique_ticket_id": len(unique_ids) == 1,
                "single_mock_llm_call": models.call_count == 1,
                "idempotency_replays": snap.idempotency_replays,
                "conflict_rejected_cleanly": conflict_rejected,
            },
        )
    finally:
        await ai.aclose()
        await db.close()


async def run_all_load_scenarios(
    *,
    config: LoadSimConfig | None = None,
    output_path: Path | None = DEFAULT_LOAD_RESULTS_PATH,
) -> dict[str, Any]:
    """Execute all 8 isolated mock load scenarios and optionally save load_results.json."""
    cfg = config or LoadSimConfig()
    started_at = _utc_now_iso()

    with tempfile.TemporaryDirectory(prefix="helpdesk_load_") as tmp_name:
        tmp_dir = Path(tmp_name)
        scenarios = [
            await _run_scenario_1(tmp_dir, cfg),
            await _run_scenario_2(tmp_dir, cfg),
            await _run_scenario_3(tmp_dir, cfg),
            await _run_scenario_4(tmp_dir, cfg),
            await _run_scenario_5(tmp_dir, cfg),
            await _run_scenario_6(tmp_dir, cfg),
            await _run_scenario_7(tmp_dir, cfg),
            await _run_scenario_8(tmp_dir, cfg),
        ]

    finished_at = _utc_now_iso()
    all_passed = all(s["passed"] for s in scenarios)
    payload: dict[str, Any] = {
        "metadata": {
            "mode": "mock_llm_service_layer",
            "http_layer_tested": False,
            "rate_limiter_accelerated": True,
            "disclaimer": (
                "Результаты получены с использованием mock LLM поверх реального сервисного "
                "слоя (TicketService, AIService, CacheService, SQLite) и не являются "
                "измерением производительности или квот реального Gemini API."
            ),
            "started_at": started_at,
            "finished_at": finished_at,
            "hardware": get_hardware_metadata(),
            "simulation_config": {
                "mock_delay_seconds": cfg.mock_delay_seconds,
                "client_concurrency": cfg.client_concurrency,
                "llm_max_concurrency": cfg.llm_max_concurrency,
                "llm_requests_per_minute": cfg.llm_requests_per_minute,
                "llm_timeout_seconds": cfg.llm_timeout_seconds,
                "llm_max_retries": cfg.llm_max_retries,
                "max_pending_requests": cfg.max_pending_requests,
                "cache_ttl_seconds": cfg.cache_ttl_seconds,
                "retry_base_delay_seconds": cfg.retry_base_delay_seconds,
                "retry_max_delay_seconds": cfg.retry_max_delay_seconds,
            },
        },
        "summary": {
            "total_scenarios": len(scenarios),
            "passed_scenarios": sum(1 for s in scenarios if s["passed"]),
            "failed_scenarios": sum(1 for s in scenarios if not s["passed"]),
            "all_passed": all_passed,
            "total_incoming_requests": sum(s["metrics"]["incoming_requests"] for s in scenarios),
            "total_persisted_tickets": sum(s["metrics"]["persisted_tickets"] for s in scenarios),
            "total_mock_llm_calls": sum(s["metrics"]["mock_llm_calls"] for s in scenarios),
        },
        "scenarios": scenarios,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = output_path.with_suffix(".tmp")
        tmp_file.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp_file.replace(output_path)

    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run 8 mock load-testing scenarios for AI HelpDesk Assistant."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_LOAD_RESULTS_PATH,
        help="Output JSON path (default: evaluation/load_results.json).",
    )
    parser.add_argument(
        "--mock-delay",
        type=float,
        default=0.015,
        help="Simulated mock LLM latency in seconds (default: 0.015).",
    )
    parser.add_argument(
        "--client-concurrency",
        type=int,
        default=25,
        help="Max concurrent client tasks per batch (default: 25).",
    )
    args = parser.parse_args()

    cfg = LoadSimConfig(
        mock_delay_seconds=args.mock_delay,
        client_concurrency=args.client_concurrency,
    )
    payload = asyncio.run(run_all_load_scenarios(config=cfg, output_path=args.output))

    summary = payload["summary"]
    print(
        f"Load test completed | scenarios={summary['passed_scenarios']}/{summary['total_scenarios']} | "
        f"requests={summary['total_incoming_requests']} | persisted={summary['total_persisted_tickets']} | "
        f"mock_llm_calls={summary['total_mock_llm_calls']} | output={args.output}"
    )
    for sc in payload["scenarios"]:
        m = sc["metrics"]
        print(
            f"  - {sc['scenario_id']}: passed={sc['passed']} | in={m['incoming_requests']} | "
            f"persisted={m['persisted_tickets']} | completed={m['completed_tickets']} | "
            f"failed={m['failed_tickets']} | pending={m['pending_tickets']} | "
            f"llm_calls={m['mock_llm_calls']} | cache_hit_rate={m['cache_hit_rate']} | "
            f"avg_ms={m['avg_latency_ms']} | p95_ms={m['p95_latency_ms']} | rps={m['throughput_rps']}"
        )
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
