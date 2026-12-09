"""Tests for Streamlit UI helpers, AsyncRuntime lifecycle, and AppTest interactions."""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import httpx
from google.genai import errors as genai_errors
from google.genai import types
from streamlit.testing.v1 import AppTest

from app.config import Settings
from app.exceptions import (
    ConfigurationError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.schemas import Category, Priority, ProcessingStatus, TicketType
from ui import streamlit_app as ui_mod
from ui.streamlit_app import (
    CLARIFICATION_FALLBACK_LABEL,
    DEMO_SCENARIOS,
    AsyncRuntime,
    map_exception_to_safe_message,
    priority_badge_html,
)

_TEST_KEY = "AIzaSyMockUiTestKeySecret123"


def _make_settings(db_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = {
        "gemini_api_key": _TEST_KEY,
        "gemini_model": "gemini-2.5-flash",
        "database_path": db_path,
        "llm_timeout_seconds": 1.0,
        "llm_max_retries": 0,
        "llm_max_concurrency": 3,
        "llm_requests_per_minute": 60,
        "cache_ttl_seconds": 3600,
        "max_pending_requests": 10,
        "stale_processing_seconds": 60.0,
        "log_level": "WARNING",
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
                    "Проверьте интернет-соединение и перезапустите VPN-клиент.",
                    "При сохранении сбоя обратитесь в службу HelpDesk.",
                ]
            ),
            "reasoning": "Проблема связана с подключением к корпоративному VPN.",
            "priority_reason": "Удалённая работа ограничена без приемлемого обходного пути.",
            "needs_clarification": needs_clarification,
            "clarifying_questions": clarifying_questions or [],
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
        return self._handler(len(self.calls), model, contents, config)


def _make_mock_client(handler: Any) -> tuple[SimpleNamespace, _MockModels]:
    models = _MockModels(handler)
    return SimpleNamespace(aio=SimpleNamespace(models=models)), models


def _make_api_error(code: int, message: str = "Secret stacktrace") -> genai_errors.APIError:
    payload = {"error": {"code": code, "status": "ERROR", "message": message}}
    resp = httpx.Response(status_code=code)
    if 400 <= code < 500:
        return genai_errors.ClientError(code, payload, resp)
    return genai_errors.ServerError(code, payload, resp)


def test_demo_scenarios_and_priority_badges_and_safe_error_mapping() -> None:
    """Verify 5 demo scenarios, priority badge colors, and safe non-leaking error mapping."""
    assert len(DEMO_SCENARIOS) == 5

    assert "#FEE2E2" in priority_badge_html(Priority.CRITICAL)
    assert "#FFEDD5" in priority_badge_html(Priority.HIGH)
    assert "#FEF9C3" in priority_badge_html(Priority.MEDIUM)
    assert "#DCFCE7" in priority_badge_html(Priority.LOW)
    null_badge = priority_badge_html(None)
    assert CLARIFICATION_FALLBACK_LABEL in null_badge

    secret_token = "AIzaSyLeakSecret999"
    for exc in (
        ConfigurationError(secret_token),
        LLMTimeoutError(secret_token),
        TimeoutError(secret_token),
        concurrent.futures.TimeoutError(secret_token),
        LLMRateLimitError(secret_token),
        LLMUnavailableError(secret_token),
        LLMResponseError(secret_token),
    ):
        msg = map_exception_to_safe_message(exc)
        assert msg
        assert secret_token not in msg
        assert "Traceback" not in msg


def test_async_runtime_reuses_single_loop_across_reruns_and_worker_threads(
    tmp_path: Path,
) -> None:
    """AsyncRuntime executes sequential and cross-thread calls on one persistent event loop."""
    db_path = tmp_path / "ui_runtime.db"
    fail_first = True

    def handler(attempt: int, *_args: Any) -> SimpleNamespace:
        if fail_first and attempt == 1:
            raise _make_api_error(503, f"leak-{_TEST_KEY}")
        return SimpleNamespace(
            text=_analysis_json(category=Category.EMAIL_OUTLOOK, priority=Priority.MEDIUM),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    runtime = AsyncRuntime(_make_settings(db_path), ai_client=client)
    try:
        # 1. First run fails and persists Failed ticket.
        failed = runtime.process_ticket("Не синхронизируется Outlook")
        assert failed.processing_status == ProcessingStatus.FAILED
        assert failed.error_code == "LLM_UNAVAILABLE"

        # 2. Retry from a different worker thread (simulating Streamlit ScriptRunner thread).
        fail_first = False
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            retried = pool.submit(runtime.reprocess_ticket, failed.ticket_id).result()
            second = pool.submit(
                runtime.process_ticket,
                "  не синхронизируется Outlook ",
            ).result()

        assert retried.ticket_id == failed.ticket_id
        assert retried.processing_status == ProcessingStatus.COMPLETED
        assert second.processing_status == ProcessingStatus.COMPLETED
        assert second.cache_hit is True
        assert second.ticket_id != failed.ticket_id
        assert len(models.calls) == 2
    finally:
        runtime.close()


def test_streamlit_apptest_flow_demo_analyze_edit_and_failed_retry(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """End-to-end AppTest verifying demo selection, validation, card rendering, edit warning, and retry."""
    db_path = tmp_path / "apptest.db"
    fail_mode = False

    def handler(*_args: Any) -> SimpleNamespace:
        if fail_mode:
            raise _make_api_error(503, f"internal-{_TEST_KEY}")
        return SimpleNamespace(
            text=_analysis_json(
                category=None,
                ticket_type=None,
                priority=None,
                needs_clarification=True,
                clarifying_questions=["Какой именно сервис не работает?"],
            ),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )

    client, models = _make_mock_client(handler)
    settings = _make_settings(db_path)

    monkeypatch.setattr("app.config.load_settings", lambda **_kw: settings)
    monkeypatch.setattr("google.genai.Client", lambda **_kw: client)

    script_path = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"
    at = AppTest.from_file(script_path, default_timeout=10)
    at.run()
    assert not at.exception

    # Empty submit triggers friendly validation error without calling LLM.
    analyze_btn = next(b for b in at.button if b.label == "Анализировать обращение")
    analyze_btn.click().run()
    assert len(models.calls) == 0
    assert any("минимум 3" in err.value for err in at.error)

    # Selecting a demo scenario fills input ONLY without calling LLM.
    demo_key = list(DEMO_SCENARIOS.keys())[4]
    at.selectbox(key="demo_selector").select(demo_key).run()
    assert at.text_area(key="ticket_input").value == DEMO_SCENARIOS[demo_key]
    assert len(models.calls) == 0

    # Submit triggers LLM and renders TicketResult with "Требуется уточнение" + clarifying questions.
    next(b for b in at.button if b.label == "Анализировать обращение").click().run()
    assert not at.exception
    assert len(models.calls) == 1
    record = at.session_state["current_record"]
    assert record is not None
    assert record.processing_status == ProcessingStatus.COMPLETED
    assert any("Какой именно сервис не работает?" in m.value for m in at.markdown)

    # Editing the input marks previous result as stale instead of showing it for the new text.
    at.text_area(key="ticket_input").set_value("Не работает корпоративный VPN, ошибка 809").run()
    assert any("Текст обращения в поле ввода был изменён" in inf.value for inf in at.info)

    # Failed LLM call saves ticket_id and enables retry button.
    fail_mode = True
    next(b for b in at.button if b.label == "Анализировать обращение").click().run()
    assert not at.exception
    last_err = at.session_state["last_error"]
    assert last_err is not None
    failed_id = UUID(last_err["ticket_id"])
    assert last_err["processing_status"] == ProcessingStatus.FAILED.value
    assert _TEST_KEY not in " ".join(e.value for e in at.error)

    # Click "Повторить обработку" after LLM recovers -> completes with same ticket_id.
    fail_mode = False
    retry_btn = next(b for b in at.button if b.label == "Повторить обработку")
    retry_btn.click().run()
    assert not at.exception
    retried_record = at.session_state["current_record"]
    assert retried_record is not None
    assert retried_record.ticket_id == failed_id
    assert retried_record.processing_status == ProcessingStatus.COMPLETED

    # Clear form resets input and current card.
    next(b for b in at.button if b.label == "Очистить форму").click().run()
    assert at.text_area[0].value == ""
    assert at.session_state["current_record"] is None


def test_streamlit_apptest_missing_api_key_does_not_enable_mock_mode(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Missing GEMINI_API_KEY shows explicit error, persists Failed ticket, and never falls back to mocks."""
    db_path = tmp_path / "missing_key.db"
    settings = _make_settings(db_path, gemini_api_key=None)
    monkeypatch.setattr("app.config.load_settings", lambda **_kw: settings)

    script_path = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"
    at = AppTest.from_file(script_path, default_timeout=10)
    at.run()
    assert not at.exception
    assert any("GEMINI_API_KEY не настроен" in err.value for err in at.error)

    at.text_area(key="ticket_input").set_value("Не подключается корпоративный VPN").run()
    next(b for b in at.button if b.label == "Анализировать обращение").click().run()
    assert not at.exception
    assert at.session_state["current_record"] is None
    last_err = at.session_state["last_error"]
    assert last_err is not None
    assert UUID(last_err["ticket_id"])
    assert last_err["processing_status"] == ProcessingStatus.FAILED.value
    assert any("API-ключ" in err.value for err in at.error)


def test_streamlit_history_flow_search_filters_pagination_card_and_failed_retry(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Verify History tab: empty state, stats, new tickets, search, filters, pagination, zero-LLM card view, and retry."""
    db_path = tmp_path / "ui_history.db"
    fail_mode = False

    def handler(_attempt: int, _model: str, contents: str, _config: Any) -> SimpleNamespace:
        if fail_mode:
            raise _make_api_error(503, f"internal-{_TEST_KEY}")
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
    settings = _make_settings(db_path, local_demo_mode=False)

    monkeypatch.setattr("app.config.load_settings", lambda **_kw: settings)
    monkeypatch.setattr("google.genai.Client", lambda **_kw: client)

    script_path = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"
    at = AppTest.from_file(script_path, default_timeout=15)
    at.run()
    assert not at.exception

    # 1. Switch to History tab while empty -> shows empty message and zero SQLite metrics.
    at.radio(key="nav_page").set_value("История обращений").run()
    assert not at.exception
    assert any("История обращений пока пуста" in inf.value for inf in at.info)
    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map == {
        "Всего обращений": "0",
        "Успешно обработано": "0",
        "Ожидают обработки": "0",
        "Ошибки обработки": "0",
    }

    # 2. Create 11 tickets (10 Completed across categories + 1 Failed) in the same session.
    at.radio(key="nav_page").set_value("Новое обращение").run()
    descriptions = [
        "Не работает Outlook при отправке писем",
        "Консультация по Teams: как размыть фон",
        *[f"Сбой подключения к корпоративному VPN #{i}" for i in range(1, 9)],
    ]
    for desc in descriptions:
        at.text_area(key="ticket_input").set_value(desc).run()
        next(b for b in at.button if b.label == "Анализировать обращение").click().run()
        assert not at.exception

    fail_mode = True
    at.text_area(key="ticket_input").set_value("Не запускается VPN клиент после обновления").run()
    next(b for b in at.button if b.label == "Анализировать обращение").click().run()
    failed_id = at.session_state["last_error"]["ticket_id"]
    fail_mode = False

    # 3. Switch back to History -> stats match SQLite (11 total, 10 completed, 0 awaiting, 1 failed).
    at.radio(key="nav_page").set_value("История обращений").run()
    assert not at.exception
    metric_map = {m.label: m.value for m in at.metric}
    assert metric_map == {
        "Всего обращений": "11",
        "Успешно обработано": "10",
        "Ожидают обработки": "0",
        "Ошибки обработки": "1",
    }

    # 4. Pagination with page_size=10 -> page 1 shows 10 items, Next goes to page 2 showing oldest (Outlook).
    at.selectbox(key="history_page_size").select(10).run()
    assert any("Страница 1 из 2" in cap.value for cap in at.caption)
    next(b for b in at.button if b.key == "history_next_page").click().run()
    assert any("Страница 2 из 2" in cap.value for cap in at.caption)
    assert any("Не работает Outlook при отправке писем" in m.value for m in at.markdown)

    # 5. Open full card from history -> must NOT call LLM!
    calls_before_open = len(models.calls)
    open_btns = [b for b in at.button if (b.key or "").startswith("open_ticket_")]
    assert len(open_btns) == 1
    open_btns[0].click().run()
    assert not at.exception
    assert len(models.calls) == calls_before_open
    assert any("Карточка выбранной заявки" in sh.value for sh in at.subheader)
    assert any("Исходный JSON" in tab.label for tab in at.tabs)

    # 6. Search by UUID of the Failed ticket and retry it directly from History.
    at.text_input(key="history_search").set_value(failed_id).run()
    assert not at.exception
    retry_btn = next(b for b in at.button if b.key == f"retry_list_{failed_id}")
    retry_btn.click().run()
    assert not at.exception
    assert len(models.calls) == calls_before_open + 1

    # Clear search and refresh -> stats now show 11 completed, 0 failed.
    at.text_input(key="history_search").set_value("").run()
    next(b for b in at.button if b.key == "history_refresh").click().run()
    metric_map_after = {m.label: m.value for m in at.metric}
    assert metric_map_after["Успешно обработано"] == "11"
    assert metric_map_after["Ошибки обработки"] == "0"

    # Filter by category & priority.
    at.selectbox(key="history_category").select(Category.MICROSOFT_365_TEAMS.value).run()
    assert any("Консультация по Teams" in m.value for m in at.markdown)
    at.selectbox(key="history_category").select("Все").run()
    at.selectbox(key="history_priority").select(Priority.LOW.value).run()
    assert any("Консультация по Teams" in m.value for m in at.markdown)


def test_streamlit_history_session_isolation_public_vs_local_demo_mode(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Public mode isolates history between user sessions; local_demo_mode=True allows full local history."""
    db_path = tmp_path / "ui_isolation.db"
    client, _ = _make_mock_client(
        lambda *_args: SimpleNamespace(
            text=_analysis_json(category=Category.ACTIVE_DIRECTORY, priority=Priority.HIGH),
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )

    public_settings = _make_settings(db_path, local_demo_mode=False)
    monkeypatch.setattr("app.config.load_settings", lambda **_kw: public_settings)
    monkeypatch.setattr("google.genai.Client", lambda **_kw: client)

    script_path = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"

    # Visitor A creates a ticket in public mode.
    visitor_a = AppTest.from_file(script_path, default_timeout=15)
    visitor_a.run()
    visitor_a.text_area(key="ticket_input").set_value("Секретная заявка посетителя А").run()
    next(b for b in visitor_a.button if b.label == "Анализировать обращение").click().run()
    assert visitor_a.session_state["current_record"] is not None

    # Visitor B opens a fresh session in public mode -> sees 0 tickets and NO Visitor A ticket.
    visitor_b = AppTest.from_file(script_path, default_timeout=15)
    visitor_b.run()
    visitor_b.radio(key="nav_page").set_value("История обращений").run()
    assert not visitor_b.exception
    assert any("История обращений пока пуста" in inf.value for inf in visitor_b.info)
    assert not any("Секретная заявка посетителя А" in m.value for m in visitor_b.markdown)
    b_metrics = {m.label: m.value for m in visitor_b.metric}
    assert b_metrics["Всего обращений"] == "0"

    # Local demo mode explicitly enabled -> full local history is visible.
    local_settings = _make_settings(db_path, local_demo_mode=True)
    monkeypatch.setattr("app.config.load_settings", lambda **_kw: local_settings)
    local_admin = AppTest.from_file(script_path, default_timeout=15)
    local_admin.run()
    local_admin.radio(key="nav_page").set_value("История обращений").run()
    assert not local_admin.exception
    assert any("Локальный демонстрационный режим" in inf.value for inf in local_admin.info)
    assert any("Секретная заявка посетителя А" in m.value for m in local_admin.markdown)
    local_metrics = {m.label: m.value for m in local_admin.metric}
    assert local_metrics["Всего обращений"] == "1"
