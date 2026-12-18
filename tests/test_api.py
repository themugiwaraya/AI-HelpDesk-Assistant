"""API tests for FastAPI endpoints using TestClient, HTTPX ASGITransport, mock LLM, and temp SQLite."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from google.genai import types

from app.config import Settings
from app.database import Database
from app.exceptions import DatabaseError
from app.main import create_app, get_database, get_settings, get_ticket_service
from app.masking import EMAIL_PLACEHOLDER, PASSWORD_PLACEHOLDER, PHONE_PLACEHOLDER
from app.metrics import ProcessMetrics
from app.schemas import Category, Priority, ProcessingStatus, TicketStatus, TicketType
from app.services.ai_service import AIService
from app.services.ticket_service import TicketService

_TEST_API_KEY = "AIzaSyMockApiTestKeySecretDoNotExpose999"


def _make_settings(db_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "gemini_api_key": _TEST_API_KEY,
        "gemini_model": "gemini-2.5-flash",
        "database_path": db_path,
        "llm_timeout_seconds": 1.0,
        "llm_max_retries": 0,
        "llm_max_concurrency": 4,
        "llm_requests_per_minute": 120,
        "cache_ttl_seconds": 3600,
        "max_pending_requests": 10,
        "stale_processing_seconds": 60.0,
        "log_level": "WARNING",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _valid_analysis_json(
    *,
    category: Category = Category.NETWORK_VPN,
    ticket_type: TicketType = TicketType.INCIDENT,
    priority: Priority = Priority.HIGH,
) -> str:
    return json.dumps(
        {
            "category": category.value,
            "type": ticket_type.value,
            "priority": priority.value,
            "recommendations": [
                "Проверьте доступ к интернету и перезапустите корпоративный VPN-клиент.",
                "При сохранении ошибки передайте код ошибки специалисту HelpDesk.",
            ],
            "reasoning": "Зафиксирован сбой подключения к корпоративному VPN-сервису.",
            "priority_reason": "Удалённый доступ сотрудника заблокирован, обходной путь не указан.",
            "needs_clarification": False,
            "clarifying_questions": [],
        },
        ensure_ascii=False,
    )


class _MockModels:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: Any = None,
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        result = self._handler(len(self.calls), model, contents, config)
        if asyncio.iscoroutine(result):
            return await result
        return result


def _make_mock_client(handler: Any) -> tuple[SimpleNamespace, _MockModels]:
    models = _MockModels(handler)
    return SimpleNamespace(aio=SimpleNamespace(models=models)), models


def _make_api_error(code: int, message: str = "Secret provider stacktrace") -> genai_errors.APIError:
    payload = {"error": {"code": code, "status": "ERROR", "message": message}}
    resp = httpx.Response(status_code=code)
    if 400 <= code < 500:
        return genai_errors.ClientError(code, payload, resp)
    return genai_errors.ServerError(code, payload, resp)


def test_health_endpoint_checks_storage_and_llm_config_without_calling_llm(
    tmp_path: Path,
) -> None:
    """GET /health checks local SQLite and reports LLM config flag without calling Gemini or leaking secrets."""
    db_path = tmp_path / "health.db"
    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_valid_analysis_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    app = create_app(settings=_make_settings(db_path), ai_client=client)

    with TestClient(app) as test_client:
        response = test_client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body == {
            "status": "ok",
            "storage_available": True,
            "llm_configured": True,
            "llm_model": "gemini-2.5-flash",
        }
        assert _TEST_API_KEY not in response.text
        assert len(models.calls) == 0

    # When GEMINI_API_KEY is absent, /health still succeeds with llm_configured=False.
    app_no_key = create_app(
        settings=_make_settings(tmp_path / "health_nokey.db", gemini_api_key=None),
        ai_client=client,
    )
    with TestClient(app_no_key) as test_client:
        response = test_client.get("/health")
        assert response.status_code == 200
        assert response.json()["llm_configured"] is False
        assert len(models.calls) == 0


def test_health_endpoint_returns_503_when_storage_unavailable(tmp_path: Path) -> None:
    """GET /health returns 503 degraded when SQLite ping fails, using DI override."""
    app = create_app(settings=_make_settings(tmp_path / "unused.db"))

    class _BrokenDatabase:
        async def ping(self) -> None:
            raise DatabaseError("disk I/O error: /secret/internal/path.db")

    app.dependency_overrides[get_settings] = lambda: _make_settings(tmp_path / "unused.db")
    app.dependency_overrides[get_database] = lambda: _BrokenDatabase()

    test_client = TestClient(app)
    response = test_client.get("/health")
    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "storage_available": False,
        "llm_configured": True,
        "llm_model": "gemini-2.5-flash",
    }
    assert "/secret/internal/path.db" not in response.text


def test_analyze_success_cache_idempotency_get_and_metrics(tmp_path: Path) -> None:
    """POST /api/analyze, GET /api/tickets/{id}, and GET /api/metrics work end-to-end."""
    db_path = tmp_path / "api_e2e.db"
    secret_marker = "секретный_текст_обращения_XYZ"
    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_valid_analysis_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    app = create_app(settings=_make_settings(db_path), ai_client=client)

    with TestClient(app) as test_client:
        # 1. Successful analysis.
        resp1 = test_client.post(
            "/api/analyze",
            json={
                "description": f"Не подключается корпоративный VPN из дома ({secret_marker})",
                "idempotency_key": "req-001",
            },
        )
        assert resp1.status_code == 200
        result1 = resp1.json()
        ticket_id_1 = UUID(result1["ticket_id"])
        assert result1["category"] == Category.NETWORK_VPN.value
        assert result1["type"] == TicketType.INCIDENT.value
        assert result1["priority"] == Priority.HIGH.value
        assert result1["assignment_group"] == "Сетевая поддержка"
        assert result1["status"] == TicketStatus.NEW.value
        assert len(models.calls) == 1

        # 2. Idempotency replay returns same ticket_id without another LLM call.
        resp_replay = test_client.post(
            "/api/analyze",
            json={
                "description": f"Не подключается корпоративный VPN из дома ({secret_marker})",
                "idempotency_key": "req-001",
            },
        )
        assert resp_replay.status_code == 200
        assert resp_replay.json()["ticket_id"] == str(ticket_id_1)
        assert len(models.calls) == 1

        # 3. Idempotency conflict with different description -> 409 unified ErrorResponse.
        resp_conflict = test_client.post(
            "/api/analyze",
            json={
                "description": "Не открывается Outlook на рабочем ПК",
                "idempotency_key": "req-001",
            },
        )
        assert resp_conflict.status_code == 409
        conflict_body = resp_conflict.json()
        assert conflict_body["error_code"] == "IDEMPOTENCY_CONFLICT"
        assert conflict_body["ticket_id"] is None

        # 4. Different idempotency_key + equivalent description -> cache hit with NEW ticket_id.
        resp2 = test_client.post(
            "/api/analyze",
            json={
                "description": f"  не   подключается корпоративный VPN из дома ({secret_marker}) ",
                "idempotency_key": "req-002",
            },
        )
        assert resp2.status_code == 200
        result2 = resp2.json()
        assert UUID(result2["ticket_id"]) != ticket_id_1
        assert len(models.calls) == 1

        # 5. GET /api/tickets/{ticket_id}.
        get_resp = test_client.get(f"/api/tickets/{ticket_id_1}")
        assert get_resp.status_code == 200
        ticket_record = get_resp.json()
        assert ticket_record["ticket_id"] == str(ticket_id_1)
        assert ticket_record["processing_status"] == ProcessingStatus.COMPLETED.value
        assert ticket_record["result"]["ticket_id"] == str(ticket_id_1)

        # 6. Unknown UUID -> 404 unified ErrorResponse.
        unknown_resp = test_client.get(f"/api/tickets/{uuid4()}")
        assert unknown_resp.status_code == 404
        assert unknown_resp.json()["error_code"] == "TICKET_NOT_FOUND"

        # 7. GET /api/metrics exposes only technical counts, never ticket descriptions or secrets.
        metrics_resp = test_client.get("/api/metrics")
        assert metrics_resp.status_code == 200
        metrics_body = metrics_resp.json()
        assert metrics_body["process"]["tickets_accepted"] == 2
        assert metrics_body["process"]["tickets_completed"] == 2
        assert metrics_body["process"]["cache_misses"] == 1
        assert metrics_body["process"]["cache_hits"] == 1
        assert metrics_body["process"]["idempotency_replays"] == 1
        assert metrics_body["process"]["idempotency_conflicts"] == 1
        assert metrics_body["persisted"]["total_tickets"] == 2
        assert metrics_body["persisted"]["completed_tickets"] == 2
        assert metrics_body["persisted"]["active_cache_entries"] == 1
        assert secret_marker not in metrics_resp.text
        assert _TEST_API_KEY not in metrics_resp.text


def test_validation_errors_and_malformed_json_use_unified_error_format(tmp_path: Path) -> None:
    """Validation failures (422) and invalid JSON (400) return unified ErrorResponse."""
    db_path = tmp_path / "validation.db"
    client, _ = _make_mock_client(lambda *_args: SimpleNamespace(text=_valid_analysis_json()))
    app = create_app(settings=_make_settings(db_path), ai_client=client)

    with TestClient(app) as test_client:
        # Short description -> 422.
        short_resp = test_client.post("/api/analyze", json={"description": "  ab  "})
        assert short_resp.status_code == 422
        short_body = short_resp.json()
        assert short_body["error_code"] == "VALIDATION_ERROR"
        assert short_body["ticket_id"] is None
        assert isinstance(short_body["details"], list) and len(short_body["details"]) >= 1

        # Extra forbidden field -> 422.
        extra_resp = test_client.post(
            "/api/analyze",
            json={"description": "Не работает почта", "unexpected": "bad"},
        )
        assert extra_resp.status_code == 422
        assert extra_resp.json()["error_code"] == "VALIDATION_ERROR"

        # Malformed JSON -> 400.
        bad_json_resp = test_client.post(
            "/api/analyze",
            content=b"{not-valid-json",
            headers={"Content-Type": "application/json"},
        )
        assert bad_json_resp.status_code == 400
        assert bad_json_resp.json()["error_code"] == "INVALID_JSON"

        # Invalid UUID path -> 422.
        bad_uuid_resp = test_client.get("/api/tickets/not-a-valid-uuid")
        assert bad_uuid_resp.status_code == 422
        assert bad_uuid_resp.json()["error_code"] == "VALIDATION_ERROR"


def test_llm_errors_return_controlled_statuses_with_ticket_id_and_retry_recovers(
    tmp_path: Path,
) -> None:
    """502 invalid response, 503 unavailable/quota, 504 timeout preserve ticket_id and support retry."""
    db_path = tmp_path / "llm_errors.db"
    mode = "503"

    async def handler(*_args: Any) -> SimpleNamespace:
        if mode == "503":
            raise _make_api_error(503, f"leak-{_TEST_API_KEY}")
        if mode == "quota":
            raise _make_api_error(
                429,
                "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel",
            )
        if mode == "502":
            return SimpleNamespace(
                text="{invalid-json-from-llm",
                candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
            )
        if mode == "504":
            await asyncio.sleep(0.2)
        return SimpleNamespace(
            text=_valid_analysis_json(category=Category.WORKSTATION, priority=Priority.MEDIUM),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    app = create_app(
        settings=_make_settings(db_path, llm_timeout_seconds=0.03, llm_max_retries=0),
        ai_client=client,
    )

    with TestClient(app) as test_client:
        # 1. 503 Unavailable -> returns 503 with persisted Failed ticket_id and no secret leak.
        r503 = test_client.post(
            "/api/analyze",
            json={"description": "Не включается монитор на рабочем месте"},
        )
        assert r503.status_code == 503
        b503 = r503.json()
        assert b503["error_code"] == "LLM_UNAVAILABLE"
        assert b503["processing_status"] == ProcessingStatus.FAILED.value
        assert _TEST_API_KEY not in r503.text
        failed_ticket_id = UUID(b503["ticket_id"])

        # 2. Retry the failed ticket after LLM recovers -> 200 Completed with SAME ticket_id.
        mode = "ok"
        retry_resp = test_client.post(f"/api/tickets/{failed_ticket_id}/retry")
        assert retry_resp.status_code == 200
        retry_body = retry_resp.json()
        assert retry_body["ticket_id"] == str(failed_ticket_id)
        assert retry_body["processing_status"] == ProcessingStatus.COMPLETED.value
        assert retry_body["result"]["ticket_id"] == str(failed_ticket_id)
        assert retry_body["result"]["category"] == Category.WORKSTATION.value

        # Calling retry again on already Completed ticket is idempotent (no extra LLM call).
        calls_before = len(models.calls)
        retry_again = test_client.post(f"/api/tickets/{failed_ticket_id}/retry")
        assert retry_again.status_code == 200
        assert retry_again.json()["ticket_id"] == str(failed_ticket_id)
        assert len(models.calls) == calls_before

        # 3. 503 Daily quota exhausted.
        mode = "quota"
        r_quota = test_client.post(
            "/api/analyze",
            json={"description": "Не печатает сетевой принтер"},
        )
        assert r_quota.status_code == 503
        assert r_quota.json()["error_code"] == "LLM_RATE_LIMIT"
        assert UUID(r_quota.json()["ticket_id"])

        # 4. 502 Bad Gateway on invalid LLM output.
        mode = "502"
        r502 = test_client.post(
            "/api/analyze",
            json={"description": "Не запускается клиент Teams"},
        )
        assert r502.status_code == 502
        assert r502.json()["error_code"] == "LLM_RESPONSE_ERROR"
        assert UUID(r502.json()["ticket_id"])

        # 5. 504 Gateway Timeout on LLM timeout.
        mode = "504"
        r504 = test_client.post(
            "/api/analyze",
            json={"description": "Зависает корпоративный портал при входе"},
        )
        assert r504.status_code == 504
        assert r504.json()["error_code"] == "LLM_TIMEOUT"
        assert UUID(r504.json()["ticket_id"])


async def test_startup_recovery_and_retry_without_duplicate_processing(tmp_path: Path) -> None:
    """Startup recovers orphaned Processing tickets to Pending; retry completes them and blocks active Processing."""
    db_path = tmp_path / "recovery_api.db"
    orphaned_id = uuid4()

    # Seed an orphaned Processing ticket before FastAPI lifespan starts.
    async with Database(db_path) as db:
        await db.create_or_get_ticket(
            ticket_id=str(orphaned_id),
            description="Не загружаются письма в Outlook после обновления",
        )
        await db.transition_ticket_status(
            str(orphaned_id),
            from_statuses=(ProcessingStatus.PENDING.value,),
            to_status=ProcessingStatus.PROCESSING.value,
        )

    gate = asyncio.Event()
    entered = asyncio.Event()

    async def handler(_attempt: int, _model: str, contents: str, _config: Any) -> SimpleNamespace:
        if "медленный_запрос" in contents:
            entered.set()
            await gate.wait()
        return SimpleNamespace(
            text=_valid_analysis_json(category=Category.EMAIL_OUTLOOK),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    app = create_app(
        settings=_make_settings(db_path, max_pending_requests=1),
        ai_client=client,
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            # Startup recovery moved orphaned ticket to Pending without calling LLM.
            assert len(models.calls) == 0
            state_resp = await http.get(f"/api/tickets/{orphaned_id}")
            assert state_resp.status_code == 200
            assert state_resp.json()["processing_status"] == ProcessingStatus.PENDING.value
            assert state_resp.json()["error_code"] == "INTERRUPTED_RECOVERY"

            # Retrying the recovered Pending ticket completes it with the same ticket_id.
            retry_resp = await http.post(f"/api/tickets/{orphaned_id}/retry")
            assert retry_resp.status_code == 200
            assert retry_resp.json()["ticket_id"] == str(orphaned_id)
            assert retry_resp.json()["processing_status"] == ProcessingStatus.COMPLETED.value

            # Start an in-flight ticket with max_pending_requests=1.
            in_flight_task = asyncio.create_task(
                http.post(
                    "/api/analyze",
                    json={"description": "Проблема: медленный_запрос в системе"},
                )
            )
            await entered.wait()

            # Find the active Processing ticket via DB and ensure /retry returns 409 without duplicate LLM call.
            db_instance: Database = app.state.database
            stats = await db_instance.get_persisted_stats()
            assert stats.processing_tickets == 1

            # Concurrent request while max_pending_requests=1 -> 429 with saved Pending ticket_id!
            overload_resp = await http.post(
                "/api/analyze",
                json={"description": "Вторая заявка при перегрузке"},
            )
            assert overload_resp.status_code == 429
            overload_body = overload_resp.json()
            assert overload_body["error_code"] == "LOAD_LIMIT_REACHED"
            assert overload_body["processing_status"] == ProcessingStatus.PENDING.value
            pending_ticket_id = UUID(overload_body["ticket_id"])

            # Obtain active Processing ticket_id via service/DB and confirm /retry rejects with 409.
            service: TicketService = app.state.ticket_service
            active_id = next(iter(service._active_ticket_ids))
            dup_retry = await http.post(f"/api/tickets/{active_id}/retry")
            assert dup_retry.status_code == 409
            assert dup_retry.json()["error_code"] == "TICKET_STATE_CONFLICT"
            assert len(models.calls) == 2  # 1 from orphaned_id + 1 from active_id

            gate.set()
            finished_resp = await in_flight_task
            assert finished_resp.status_code == 200

            # Now retry the load-shed Pending ticket -> 200 Completed with same ticket_id.
            recovered_pending = await http.post(f"/api/tickets/{pending_ticket_id}/retry")
            assert recovered_pending.status_code == 200
            assert recovered_pending.json()["ticket_id"] == str(pending_ticket_id)
            assert recovered_pending.json()["processing_status"] == ProcessingStatus.COMPLETED.value


async def test_httpx_asgi_transport_with_di_overrides_openapi_and_no_wildcard_cors(
    tmp_path: Path,
) -> None:
    """Verify HTTPX ASGITransport + FastAPI dependency_overrides, Swagger OpenAPI, safe errors, and CORS."""
    db_path = tmp_path / "di_asgi.db"
    client, _ = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_valid_analysis_json(category=Category.ACTIVE_DIRECTORY),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    settings = _make_settings(db_path)
    metrics = ProcessMetrics()

    async with Database(db_path) as db:
        ai_service = AIService(settings=settings, client=client, metrics=metrics)
        service = TicketService(
            database=db,
            ai_service=ai_service,
            settings=settings,
            metrics=metrics,
        )

        app = create_app()
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_database] = lambda: db
        app.dependency_overrides[get_ticket_service] = lambda: service

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            health = await http.get("/health", headers={"Origin": "https://evil.example.com"})
            assert health.status_code == 200
            assert "access-control-allow-origin" not in {
                k.lower(): v for k, v in health.headers.items()
            }

            analyze = await http.post(
                "/api/analyze",
                json={"description": "Заблокирована доменная учётная запись Windows"},
            )
            assert analyze.status_code == 200
            assert analyze.json()["category"] == Category.ACTIVE_DIRECTORY.value

            openapi = await http.get("/openapi.json")
            assert openapi.status_code == 200
            paths = openapi.json()["paths"]
            assert "/health" in paths
            assert "/api/analyze" in paths
            assert "/api/tickets" in paths
            assert "/api/tickets/{ticket_id}" in paths
            assert "/api/tickets/{ticket_id}/retry" in paths
            assert "/api/metrics" in paths

            # Verify unhandled exception never leaks internal exception details.
            class _CrashingService:
                async def get_metrics(self) -> Any:
                    raise RuntimeError(f"sensitive-crash-trace-{_TEST_API_KEY}")

            crash_app = create_app()
            crash_app.dependency_overrides[get_ticket_service] = lambda: _CrashingService()
            crash_transport = httpx.ASGITransport(app=crash_app, raise_app_exceptions=False)
            async with httpx.AsyncClient(
                transport=crash_transport, base_url="http://test"
            ) as crash_http:
                crash_resp = await crash_http.get("/api/metrics")
                assert crash_resp.status_code == 500
                assert crash_resp.json()["error_code"] == "INTERNAL_ERROR"
                assert "sensitive-crash-trace" not in crash_resp.text
                assert _TEST_API_KEY not in crash_resp.text


def test_get_tickets_denied_outside_local_demo_mode(tmp_path: Path) -> None:
    """GET /api/tickets refuses to expose global ticket history when local_demo_mode=False."""
    db_path = tmp_path / "public_guard.db"
    client, _ = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_valid_analysis_json(),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    app = create_app(settings=_make_settings(db_path, local_demo_mode=False), ai_client=client)

    with TestClient(app) as test_client:
        create_resp = test_client.post(
            "/api/analyze",
            json={"description": "Не подключается корпоративный VPN"},
        )
        assert create_resp.status_code == 200

        history_resp = test_client.get("/api/tickets")
        assert history_resp.status_code == 403
        assert history_resp.json()["error_code"] == "ACCESS_DENIED"


def test_get_tickets_history_search_filters_pagination_sorting_and_validation(
    tmp_path: Path,
) -> None:
    """GET /api/tickets supports empty state, search, filters, pagination, sorting, and parameter validation."""
    db_path = tmp_path / "api_history.db"
    fail_mode = False

    def handler(_attempt: int, _model: str, contents: str, _config: Any) -> SimpleNamespace:
        if fail_mode:
            raise _make_api_error(503, "Temporary outage")
        if "Outlook" in contents:
            payload = _valid_analysis_json(
                category=Category.EMAIL_OUTLOOK,
                ticket_type=TicketType.INCIDENT,
                priority=Priority.MEDIUM,
            )
        elif "Teams" in contents:
            payload = _valid_analysis_json(
                category=Category.MICROSOFT_365_TEAMS,
                ticket_type=TicketType.SERVICE_REQUEST,
                priority=Priority.LOW,
            )
        else:
            payload = _valid_analysis_json(
                category=Category.NETWORK_VPN,
                ticket_type=TicketType.INCIDENT,
                priority=Priority.HIGH,
            )
        return SimpleNamespace(
            text=payload,
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    app = create_app(settings=_make_settings(db_path, local_demo_mode=True), ai_client=client)

    with TestClient(app) as test_client:
        # 1. Empty history.
        empty_resp = test_client.get("/api/tickets")
        assert empty_resp.status_code == 200
        assert empty_resp.json() == {
            "items": [],
            "total": 0,
            "limit": 20,
            "offset": 0,
        }

        # 2. Create 4 tickets (3 Completed, 1 Failed).
        r1 = test_client.post("/api/analyze", json={"description": "Не работает Outlook на ноутбуке"})
        r2 = test_client.post("/api/analyze", json={"description": "Консультация по Teams фону"})
        r3 = test_client.post("/api/analyze", json={"description": "Сбой подключения корпоративного VPN"})
        fail_mode = True
        r4 = test_client.post("/api/analyze", json={"description": "Не удаётся подключить VPN из офиса"})
        fail_mode = False

        assert r1.status_code == 200 and r2.status_code == 200 and r3.status_code == 200
        assert r4.status_code == 503
        id1 = r1.json()["ticket_id"]
        id2 = r2.json()["ticket_id"]
        id3 = r3.json()["ticket_id"]
        id4 = r4.json()["ticket_id"]
        llm_calls_after_create = len(models.calls)

        # 3. Default sorting newest -> oldest without calling LLM.
        list_resp = test_client.get("/api/tickets")
        assert list_resp.status_code == 200
        list_body = list_resp.json()
        assert list_body["total"] == 4
        assert [item["ticket_id"] for item in list_body["items"]] == [id4, id3, id2, id1]
        assert len(models.calls) == llm_calls_after_create

        # 4. Search by text and UUID.
        by_text = test_client.get("/api/tickets", params={"search": "outlook"})
        assert by_text.status_code == 200
        assert by_text.json()["total"] == 1
        assert by_text.json()["items"][0]["ticket_id"] == id1

        by_uuid = test_client.get("/api/tickets", params={"search": id2})
        assert by_uuid.status_code == 200
        assert by_uuid.json()["total"] == 1
        assert by_uuid.json()["items"][0]["ticket_id"] == id2

        # 5. Filters: category, priority, processing_status.
        by_cat = test_client.get("/api/tickets", params={"category": Category.NETWORK_VPN.value})
        assert by_cat.status_code == 200
        assert by_cat.json()["total"] == 1
        assert by_cat.json()["items"][0]["ticket_id"] == id3

        by_prio = test_client.get("/api/tickets", params={"priority": Priority.LOW.value})
        assert by_prio.status_code == 200
        assert by_prio.json()["total"] == 1
        assert by_prio.json()["items"][0]["ticket_id"] == id2

        by_status = test_client.get(
            "/api/tickets",
            params={"processing_status": ProcessingStatus.FAILED.value},
        )
        assert by_status.status_code == 200
        assert by_status.json()["total"] == 1
        assert by_status.json()["items"][0]["ticket_id"] == id4

        # 6. Pagination limit & offset.
        p1 = test_client.get("/api/tickets", params={"limit": 2, "offset": 0})
        p2 = test_client.get("/api/tickets", params={"limit": 2, "offset": 2})
        assert p1.status_code == 200 and p2.status_code == 200
        assert p1.json()["total"] == 4 and len(p1.json()["items"]) == 2
        assert [i["ticket_id"] for i in p1.json()["items"]] == [id4, id3]
        assert [i["ticket_id"] for i in p2.json()["items"]] == [id2, id1]

        # 7. Validation bounds (limit > 100, limit < 1, offset < 0, invalid enum).
        assert test_client.get("/api/tickets", params={"limit": 101}).status_code == 422
        assert test_client.get("/api/tickets", params={"limit": 0}).status_code == 422
        assert test_client.get("/api/tickets", params={"offset": -1}).status_code == 422
        assert test_client.get("/api/tickets", params={"category": "Unknown"}).status_code == 422


def test_analyze_api_masks_sensitive_data_in_storage_and_llm_request(tmp_path: Path) -> None:
    """POST /api/analyze masks fictional passwords, emails, and phones before SQLite and Gemini."""
    db_path = tmp_path / "api_masked.db"
    client, models = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_valid_analysis_json(category=Category.EMAIL_OUTLOOK, priority=Priority.MEDIUM),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    app = create_app(
        settings=_make_settings(db_path, local_demo_mode=True),
        ai_client=client,
    )
    fictional_payload = (
        "Ошибка входа в Outlook: адрес test.client@fictional-domain.com, "
        "пароль: DemoPassword!42, телефон 8-903-111-22-33."
    )

    with TestClient(app) as test_client:
        resp = test_client.post("/api/analyze", json={"description": fictional_payload})
        assert resp.status_code == 200
        ticket_id = resp.json()["ticket_id"]

        stored_resp = test_client.get(f"/api/tickets/{ticket_id}")
        assert stored_resp.status_code == 200
        stored_desc = stored_resp.json()["description"]

        for secret in ("test.client@fictional-domain.com", "DemoPassword!42", "8-903-111-22-33"):
            assert secret not in stored_desc
            assert secret not in models.calls[0]["contents"]
        assert EMAIL_PLACEHOLDER in stored_desc
        assert PASSWORD_PLACEHOLDER in stored_desc
        assert PHONE_PLACEHOLDER in stored_desc
        assert EMAIL_PLACEHOLDER in models.calls[0]["contents"]
        assert PASSWORD_PLACEHOLDER in models.calls[0]["contents"]
        assert PHONE_PLACEHOLDER in models.calls[0]["contents"]
