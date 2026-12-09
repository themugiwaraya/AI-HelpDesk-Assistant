"""Streamlit UI application for AI HelpDesk Assistant.

Integrates directly with the shared async service layer (TicketService, AIService,
CacheService, Database) using a persistent single-loop background thread
(AsyncRuntime) so asyncio locks, semaphores, rate limiters, and HTTP clients stay
bound to one long-lived event loop across Streamlit reruns.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import html
import logging
import math
import sys
import threading
from collections.abc import Coroutine
from pathlib import Path
from typing import Any, Final, TypeVar
from uuid import UUID, uuid4

import streamlit as st

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from pydantic import ValidationError

    from app.config import Settings, load_settings
    from app.database import Database
    from app.exceptions import (
        ConfigurationError,
        DatabaseError,
        HelpDeskError,
        IdempotencyConflictError,
        LLMRateLimitError,
        LLMResponseError,
        LLMTimeoutError,
        LLMUnavailableError,
        TicketAccessDeniedError,
        TicketNotFoundError,
        TicketStateError,
    )
    from app.metrics import ProcessMetrics
    from app.schemas import (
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
    from app.services.ticket_service import TicketService
except ImportError:
    st.set_page_config(
        page_title="AI HelpDesk Assistant",
        page_icon="🎫",
        layout="centered",
    )
    st.title("AI HelpDesk Assistant")
    st.error(
        "Не найдены обязательные зависимости проекта (например, `google-genai`) "
        "в текущем интерпретаторе Python."
    )
    st.info(
        "Запустите приложение из виртуального окружения `.venv` проекта:\n\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\python.exe -m streamlit run ui/streamlit_app.py\n"
        "```\n\n"
        "Либо активируйте `.venv` перед запуском:\n\n"
        "```powershell\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "python -m streamlit run ui/streamlit_app.py\n"
        "```"
    )
    st.stop()

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

MAX_DESCRIPTION_LENGTH: Final[int] = 4000
MIN_DESCRIPTION_LENGTH: Final[int] = 3
CLARIFICATION_FALLBACK_LABEL: Final[str] = "Требуется уточнение"

_DEFAULT_MODEL_CHOICES: Final[tuple[str, ...]] = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
)

DEMO_SCENARIOS: Final[dict[str, str]] = {
    "1. Сбой клиента с обходным путём (Outlook / Medium)": (
        "В десктопном Outlook на рабочем ПК перестали загружаться новые письма "
        "с ошибкой синхронизации, при этом через браузер в веб-почту захожу и письма там вижу."
    ),
    "2. Блокировка учётной записи без обходного пути (AD / High)": (
        "После нескольких попыток входа Windows сообщает, что моя доменная учётная запись "
        "заблокирована. Не могу войти в систему и выполнять рабочие задачи, альтернативного доступа нет."
    ),
    "3. Массовый сбой критичной системы (ERP / Critical)": (
        "Корпоративная ERP-система не открывается ни у кого в финансовом и логистическом отделах, "
        "оформление заказов и проведение платежей полностью остановлены."
    ),
    "4. Консультационный запрос без сбоя (Teams / Low)": (
        "Подскажите, пожалуйста, как в Microsoft Teams размыть фон перед началом видеовстречи? "
        "Сейчас всё работает нормально, хочу заранее подготовиться к созвону."
    ),
    "5. Недостаточно данных — требуется уточнение": "Ничего не работает, всё зависло.",
}

_DEMO_PLACEHOLDER: Final[str] = "— Выберите демонстрационный сценарий —"

_PRIORITY_STYLES: Final[dict[Priority | None, tuple[str, str, str, str]]] = {
    Priority.CRITICAL: ("Critical", "#B91C1C", "#FEE2E2", "#FCA5A5"),
    Priority.HIGH: ("High", "#C2410C", "#FFEDD5", "#FDBA74"),
    Priority.MEDIUM: ("Medium", "#A16207", "#FEF9C3", "#FDE047"),
    Priority.LOW: ("Low", "#15803D", "#DCFCE7", "#86EFAC"),
    None: (CLARIFICATION_FALLBACK_LABEL, "#475569", "#F1F5F9", "#CBD5E1"),
}

_SAFE_UI_ERROR_MESSAGES: Final[dict[str, str]] = {
    "CONFIGURATION_ERROR": (
        "Gemini API-ключ не настроен или недействителен. "
        "Укажите корректный GEMINI_API_KEY в .env или Streamlit Secrets."
    ),
    "LLM_RATE_LIMIT": (
        "Превышен лимит запросов или дневная квота Gemini API. "
        "Подождите немного и повторите обработку."
    ),
    "LLM_TIMEOUT": (
        "Превышено время ожидания ответа от Gemini API. "
        "Вы можете повторить обработку сохранённой заявки."
    ),
    "LLM_UNAVAILABLE": (
        "Сервис Gemini временно недоступен. "
        "Вы можете повторить обработку сохранённой заявки позже."
    ),
    "LLM_RESPONSE_ERROR": (
        "Модель вернула некорректный или заблокированный ответ. "
        "Попробуйте уточнить текст обращения или повторить обработку."
    ),
    "INVALID_AI_ANALYSIS": (
        "Ответ модели не прошёл строгую проверку схемы данных. "
        "Повторите обработку или уточните описание."
    ),
    "LOAD_LIMIT_REACHED": (
        "Сервис временно перегружен. Заявка сохранена в статусе Pending — "
        "повторите обработку через несколько секунд."
    ),
    "INTERNAL_ERROR": "Не удалось завершить обработку заявки из-за внутренней ошибки.",
}


def extract_streamlit_secrets() -> dict[str, Any] | None:
    """Safely read Streamlit secrets without failing when secrets.toml is absent."""
    try:
        raw_secrets = st.secrets
        return dict(raw_secrets)
    except Exception:
        return None


def load_runtime_settings(*, selected_model: str | None = None) -> Settings:
    """Load validated Settings from .env, environment variables, and Streamlit Secrets."""
    local_env = Path(".env")
    env_file = local_env if local_env.is_file() else _REPO_ROOT / ".env"
    overrides = extract_streamlit_secrets()
    if selected_model and selected_model.strip():
        merged_overrides: dict[str, Any] = dict(overrides) if overrides else {}
        merged_overrides["GEMINI_MODEL"] = selected_model.strip()
        return load_settings(overrides=merged_overrides, env_file=env_file)
    return load_settings(overrides=overrides, env_file=env_file)


def map_exception_to_safe_message(exc: BaseException) -> str:
    """Translate internal service exceptions into safe, user-facing Russian messages."""
    if isinstance(exc, ValidationError):
        return "Введите корректное описание проблемы (от 3 до 4000 символов)."
    if isinstance(exc, ConfigurationError):
        return _SAFE_UI_ERROR_MESSAGES["CONFIGURATION_ERROR"]
    if isinstance(exc, (LLMTimeoutError, TimeoutError, concurrent.futures.TimeoutError)):
        return _SAFE_UI_ERROR_MESSAGES["LLM_TIMEOUT"]
    if isinstance(exc, LLMRateLimitError):
        return _SAFE_UI_ERROR_MESSAGES["LLM_RATE_LIMIT"]
    if isinstance(exc, LLMUnavailableError):
        return _SAFE_UI_ERROR_MESSAGES["LLM_UNAVAILABLE"]
    if isinstance(exc, LLMResponseError):
        return _SAFE_UI_ERROR_MESSAGES["LLM_RESPONSE_ERROR"]
    if isinstance(exc, TicketStateError):
        return "Заявка уже находится в обработке. Подождите завершения текущей операции."
    if isinstance(exc, TicketAccessDeniedError):
        return "Доступ к этой заявке ограничен текущей пользовательской сессией."
    if isinstance(exc, TicketNotFoundError):
        return "Сохранённая заявка не найдена в локальном хранилище."
    if isinstance(exc, IdempotencyConflictError):
        return "Конфликт ключа идемпотентности при сохранении заявки."
    if isinstance(exc, DatabaseError):
        return "Локальное хранилище SQLite временно недоступно."
    if isinstance(exc, HelpDeskError):
        return "Ошибка обработки обращения. Повторите попытку позже."
    return "Произошла непредвиденная ошибка при обработке обращения."


def map_record_error_to_safe_message(record: TicketRecord) -> str:
    """Return a safe user-facing message for a Failed or Pending TicketRecord."""
    if record.processing_status == ProcessingStatus.PENDING:
        return record.status_message or _SAFE_UI_ERROR_MESSAGES["LOAD_LIMIT_REACHED"]
    if record.error_code and record.error_code in _SAFE_UI_ERROR_MESSAGES:
        return _SAFE_UI_ERROR_MESSAGES[record.error_code]
    return record.status_message or _SAFE_UI_ERROR_MESSAGES["INTERNAL_ERROR"]


def priority_badge_html(priority: Priority | None) -> str:
    """Render an HTML pill badge for Priority with required semantic colors."""
    label, fg_color, bg_color, border_color = _PRIORITY_STYLES.get(
        priority,
        _PRIORITY_STYLES[None],
    )
    safe_label = html.escape(label)
    return (
        f'<span style="display:inline-block;padding:0.2rem 0.65rem;border-radius:999px;'
        f"font-weight:600;font-size:0.85rem;color:{fg_color};background-color:{bg_color};"
        f'border:1px solid {border_color};">{safe_label}</span>'
    )


class AsyncRuntime:
    """Persistent single-loop background runtime for async HelpDesk services.

    Streamlit reruns scripts across worker threads on every user interaction.
    Calling ``asyncio.run()`` per interaction would create and destroy a new
    event loop each time, breaking long-lived ``asyncio.Lock``,
    ``asyncio.Semaphore``, ``SingleFlight`` tasks, and ``genai.Client.aio``
    HTTP sessions bound to the original loop.

    Instead, ``AsyncRuntime`` runs one daemon thread with one persistent
    event loop for the process lifetime and dispatches coroutines to it via
    ``asyncio.run_coroutine_threadsafe``.
    """

    def __init__(self, settings: Settings, *, ai_client: Any | None = None) -> None:
        self._settings = settings
        self._ai_client = ai_client
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run_loop,
            name="helpdesk-async-runtime",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait()

        self._metrics = ProcessMetrics()
        self._database = Database(self._settings.database_path)
        self._ai_service = AIService(
            settings=self._settings,
            client=self._ai_client,
            metrics=self._metrics,
        )
        self._cache_service = CacheService(
            self._database,
            ttl_seconds=self._settings.cache_ttl_seconds,
            metrics=self._metrics,
        )
        self._ticket_service = TicketService(
            database=self._database,
            ai_service=self._ai_service,
            cache_service=self._cache_service,
            settings=self._settings,
            metrics=self._metrics,
        )

        self.run(self._startup())

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    async def _startup(self) -> None:
        await self._database.initialize()
        await self._ticket_service.recover_interrupted_tickets(reprocess=False)

    async def _shutdown(self) -> None:
        try:
            await self._ai_service.aclose()
        finally:
            await self._database.close()

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def ticket_service(self) -> TicketService:
        return self._ticket_service

    def run(
        self,
        coro: Coroutine[Any, Any, _T],
        *,
        timeout: float | None = None,
    ) -> _T:
        """Execute a coroutine on the persistent event loop and return its result."""
        if self._closed or not self._loop.is_running():
            raise RuntimeError("AsyncRuntime has already been closed.")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout)

    def process_ticket(
        self,
        description: str,
        *,
        session_id: str | None = None,
    ) -> TicketRecord:
        """Synchronously process a ticket via the persistent async TicketService."""
        request = AnalyzeRequest(description=description)
        timeout_budget = (
            self._settings.llm_timeout_seconds * (1 + self._settings.llm_max_retries)
            + 65.0
        )
        return self.run(
            self._ticket_service.process_ticket(request, session_id=session_id),
            timeout=timeout_budget,
        )

    def reprocess_ticket(
        self,
        ticket_id: UUID | str,
        *,
        session_id: str | None = None,
    ) -> TicketRecord:
        """Synchronously reprocess a Failed or Pending ticket keeping its ticket_id."""
        timeout_budget = (
            self._settings.llm_timeout_seconds * (1 + self._settings.llm_max_retries)
            + 65.0
        )
        return self.run(
            self._ticket_service.reprocess_ticket(ticket_id, session_id=session_id),
            timeout=timeout_budget,
        )

    def get_ticket(
        self,
        ticket_id: UUID | str,
        *,
        session_id: str | None = None,
    ) -> TicketRecord | None:
        """Synchronously fetch a saved ticket from SQLite without invoking LLM."""
        return self.run(
            self._ticket_service.get_ticket(ticket_id, session_id=session_id),
            timeout=10.0,
        )

    def list_tickets(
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
        """Synchronously query filtered, paginated ticket history from SQLite."""
        return self.run(
            self._ticket_service.list_tickets(
                search=search,
                category=category,
                priority=priority,
                processing_status=processing_status,
                session_id=session_id,
                uncategorized_only=uncategorized_only,
                unprioritized_only=unprioritized_only,
                limit=limit,
                offset=offset,
            ),
            timeout=10.0,
        )

    def get_ticket_stats(self, *, session_id: str | None = None) -> TicketStats:
        """Synchronously query aggregate ticket counts from SQLite."""
        return self.run(
            self._ticket_service.get_ticket_stats(session_id=session_id),
            timeout=10.0,
        )

    def close(self) -> None:
        """Close async services and stop the background event loop cleanly."""
        if self._closed:
            return
        try:
            if self._loop.is_running():
                future = asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
                future.result(timeout=10.0)
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout=5.0)
        finally:
            self._closed = True
            if not self._loop.is_running() and not self._loop.is_closed():
                self._loop.close()


def _runtime_fingerprint(settings: Settings) -> str:
    """Build a non-reversible fingerprint so cached runtime refreshes on config changes."""
    api_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    raw = "|".join(
        [
            settings.gemini_model,
            str(settings.database_path),
            str(settings.llm_timeout_seconds),
            str(settings.llm_max_retries),
            str(settings.llm_max_concurrency),
            str(settings.llm_requests_per_minute),
            str(settings.cache_ttl_seconds),
            str(settings.max_pending_requests),
            str(settings.local_demo_mode),
            api_key,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@st.cache_resource(show_spinner=False)
def _get_cached_async_runtime(
    fingerprint: str,
    model_name: str,
    database_path: str,
) -> AsyncRuntime:
    """Create one shared technical AsyncRuntime per process/configuration.

    Note: Never stores user tickets, UUIDs, or personal data in Streamlit cache.
    """
    _ = (fingerprint, database_path)
    runtime_settings = load_runtime_settings(selected_model=model_name)
    return AsyncRuntime(runtime_settings)


def get_async_runtime(settings: Settings) -> AsyncRuntime:
    """Return the process-wide persistent AsyncRuntime matching active settings."""
    return _get_cached_async_runtime(
        _runtime_fingerprint(settings),
        settings.gemini_model,
        str(settings.database_path),
    )


def _init_session_state() -> None:
    """Initialize per-session UI state isolated to the current user session."""
    if "user_session_id" not in st.session_state:
        st.session_state["user_session_id"] = str(uuid4())

    defaults: dict[str, Any] = {
        "nav_page": "Новое обращение",
        "ticket_input": "",
        "demo_selector": _DEMO_PLACEHOLDER,
        "current_record": None,
        "last_error": None,
        "validation_error": None,
        "history_search": "",
        "history_category": "Все",
        "history_priority": "Все",
        "history_status": "Все",
        "history_page": 1,
        "history_page_size": 20,
        "history_only_current_session": False,
        "selected_history_ticket_id": None,
        "history_action_error": None,
        "history_action_success": None,
    }
    for key, default_val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_val


def _reset_history_page() -> None:
    """Reset pagination back to page 1 when search/filters change."""
    st.session_state["history_page"] = 1


def _truncate_description(text: str, max_len: int = 130) -> str:
    """Return a single-line truncated preview of ticket description."""
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 1].rstrip() + "…"


def _on_demo_change() -> None:
    """Fill the ticket input when user selects a demo scenario (no precomputed result)."""
    selected = st.session_state.get("demo_selector", _DEMO_PLACEHOLDER)
    if selected in DEMO_SCENARIOS:
        st.session_state["ticket_input"] = DEMO_SCENARIOS[selected]
        st.session_state["last_error"] = None
        st.session_state["validation_error"] = None


def _clear_form() -> None:
    """Reset the input form, demo selection, current session result, and error state."""
    st.session_state["ticket_input"] = ""
    st.session_state["demo_selector"] = _DEMO_PLACEHOLDER
    st.session_state["current_record"] = None
    st.session_state["last_error"] = None
    st.session_state["validation_error"] = None


def _inject_minimal_styles() -> None:
    """Apply subtle corporate light-theme spacing and container styling."""
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 920px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .helpdesk-header {
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.75rem;
            margin-bottom: 1rem;
        }
        .helpdesk-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }
        .helpdesk-subtitle {
            color: #475569;
            font-size: 0.98rem;
            margin-top: 0.35rem;
        }
        .field-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.2rem;
        }
        .field-value {
            font-size: 1rem;
            font-weight: 600;
            color: #0F172A;
            margin-bottom: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(base_settings: Settings) -> Settings:
    """Render minimal technical configuration sidebar without exposing secrets."""
    with st.sidebar:
        st.subheader("Конфигурация")
        model_options = list(_DEFAULT_MODEL_CHOICES)
        if base_settings.gemini_model not in model_options:
            model_options.insert(0, base_settings.gemini_model)

        selected_model = st.selectbox(
            "Модель Gemini",
            options=model_options,
            index=model_options.index(base_settings.gemini_model),
            help="По умолчанию используется значение GEMINI_MODEL из .env или Streamlit Secrets.",
        )

        active_settings = (
            base_settings
            if selected_model == base_settings.gemini_model
            else load_runtime_settings(selected_model=selected_model)
        )

        if active_settings.has_gemini_api_key:
            st.success("API-ключ Gemini: настроен")
        else:
            st.error("API-ключ Gemini: не настроен")

        st.caption(f"Активная модель: `{active_settings.gemini_model}`")
        if active_settings.local_demo_mode:
            st.info("Режим истории: локальный демо-режим (полная история SQLite)")
        else:
            st.info("Режим истории: изолированная сессия (только ваши заявки)")
        st.caption(
            "Архитектура: прямой вызов `TicketService` через единый фоновый "
            "`asyncio`-цикл (`AsyncRuntime`) для стабильной работы блокировок, "
            "rate limiter и SQLite-хранилища."
        )
        return active_settings


def _render_ticket_card(
    record: TicketRecord,
    *,
    is_stale_for_current_input: bool,
    key_prefix: str = "current",
    source_override: str | None = None,
) -> None:
    """Render the structured HelpDesk ticket card and raw JSON tab."""
    result: TicketResult | None = record.result
    if result is None:
        return

    if is_stale_for_current_input:
        st.info(
            "Текст обращения в поле ввода был изменён. Ниже показан результат "
            "предыдущего анализа — нажмите «Анализировать обращение», чтобы "
            "проанализировать обновлённый текст."
        )

    tab_card, tab_json = st.tabs(["Карточка результата", "Исходный JSON"])

    with tab_card:
        with st.container(border=True):
            if is_stale_for_current_input:
                st.caption("Карточка предыдущего обращения (текст в форме изменён)")
            top_left, top_right = st.columns([3, 1])
            with top_left:
                st.markdown('<div class="field-label">ID заявки (Ticket ID)</div>', unsafe_allow_html=True)
                st.code(str(result.ticket_id), language=None)
            with top_right:
                st.markdown('<div class="field-label">Источник</div>', unsafe_allow_html=True)
                if source_override is not None:
                    source_text = source_override
                else:
                    source_text = "Кэш (exact-match)" if record.cache_hit else "Анализ Gemini"
                st.markdown(f"**{source_text}**")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('<div class="field-label">Категория (Category)</div>', unsafe_allow_html=True)
                category_text = (
                    result.category.value
                    if result.category is not None
                    else CLARIFICATION_FALLBACK_LABEL
                )
                st.markdown(
                    f'<div class="field-value">{html.escape(category_text)}</div>',
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown('<div class="field-label">Приоритет (Priority)</div>', unsafe_allow_html=True)
                st.markdown(priority_badge_html(result.priority), unsafe_allow_html=True)
            with c3:
                st.markdown('<div class="field-label">Тип (Type)</div>', unsafe_allow_html=True)
                type_text = (
                    result.type.value
                    if result.type is not None
                    else CLARIFICATION_FALLBACK_LABEL
                )
                st.markdown(
                    f'<div class="field-value">{html.escape(type_text)}</div>',
                    unsafe_allow_html=True,
                )

            c4, c5, c6 = st.columns(3)
            with c4:
                st.markdown('<div class="field-label">Группа назначения (Assignment Group)</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="field-value">{html.escape(result.assignment_group)}</div>',
                    unsafe_allow_html=True,
                )
            with c5:
                st.markdown('<div class="field-label">Статус заявки (Status)</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="field-value">{html.escape(result.status.value)}</div>',
                    unsafe_allow_html=True,
                )
            with c6:
                st.markdown('<div class="field-label">Статус обработки (Processing Status)</div>', unsafe_allow_html=True)
                st.markdown(
                    f'<div class="field-value">{html.escape(record.processing_status.value)}</div>',
                    unsafe_allow_html=True,
                )

            st.divider()

            st.markdown("#### Рекомендации (Recommendations)")
            if result.recommendations:
                for idx, step in enumerate(result.recommendations, start=1):
                    st.markdown(f"{idx}. {step}")
            else:
                st.caption("Конкретные шаги не сформированы — требуется дополнительное уточнение.")

            r1, r2 = st.columns(2)
            with r1:
                st.markdown("#### Обоснование классификации (Reasoning)")
                st.write(result.reasoning)
            with r2:
                st.markdown("#### Обоснование приоритета (Priority Reason)")
                st.write(result.priority_reason)

        # Separate Clarifying Questions block
        if result.needs_clarification or result.clarifying_questions:
            with st.container(border=True):
                st.markdown("#### Уточняющие вопросы (Clarifying Questions)")
                if result.clarifying_questions:
                    for idx, question in enumerate(result.clarifying_questions, start=1):
                        st.markdown(f"{idx}. {question}")
                else:
                    st.write("Для точной классификации требуется дополнительное описание.")
                st.info(
                    "Дополните текст обращения выше ответами на эти вопросы и нажмите "
                    "«Анализировать обращение» для повторного анализа."
                )
        else:
            with st.container(border=True):
                st.markdown("#### Уточняющие вопросы (Clarifying Questions)")
                st.caption("Дополнительные уточнения не требуются.")

    with tab_json:
        json_payload = result.model_dump_json(indent=2)
        st.code(json_payload, language="json")
        st.download_button(
            label="Скачать JSON-карточку",
            data=json_payload,
            file_name=f"ticket-{result.ticket_id}.json",
            mime="application/json",
            key=f"download_json_{key_prefix}_{result.ticket_id}",
            use_container_width=False,
        )


def _render_error_block(runtime: AsyncRuntime, *, session_id: str) -> None:
    """Display safe error details and retry option when a Failed/Pending ticket exists."""
    err_info: dict[str, Any] | None = st.session_state.get("last_error")
    if not err_info:
        return

    st.error(err_info["message"])

    ticket_id_str = err_info.get("ticket_id")
    proc_status = err_info.get("processing_status")
    if ticket_id_str:
        with st.container(border=True):
            col_info, col_btn = st.columns([3, 1])
            with col_info:
                st.markdown(
                    f"**ID сохранённой заявки:** `{ticket_id_str}`  \n"
                    f"**Processing Status:** `{proc_status}`"
                )
            with col_btn:
                if st.button("Повторить обработку", type="secondary", use_container_width=True):
                    with st.spinner("Повторная обработка заявки..."):
                        try:
                            retried = runtime.reprocess_ticket(
                                ticket_id_str,
                                session_id=session_id,
                            )
                            if (
                                retried.processing_status == ProcessingStatus.COMPLETED
                                and retried.result is not None
                            ):
                                st.session_state["current_record"] = retried
                                st.session_state["last_error"] = None
                            else:
                                st.session_state["current_record"] = None
                                st.session_state["last_error"] = {
                                    "message": map_record_error_to_safe_message(retried),
                                    "ticket_id": str(retried.ticket_id),
                                    "processing_status": retried.processing_status.value,
                                }
                        except Exception as exc:
                            logger.exception("Retry failed in Streamlit UI")
                            st.session_state["last_error"] = {
                                "message": map_exception_to_safe_message(exc),
                                "ticket_id": ticket_id_str,
                                "processing_status": proc_status,
                            }
                    st.rerun()


def _render_new_ticket_page(
    runtime: AsyncRuntime,
    active_settings: Settings,
    *,
    session_id: str,
) -> None:
    """Render the ticket submission and analysis page."""
    st.warning(
        "Не вводите пароли, токены доступа, API-ключи, коды MFA и конфиденциальные "
        "персональные данные в текст обращения."
    )
    st.caption(
        "Примечание: онлайн-демонстрация использует бесплатную квоту Gemini API и "
        "временное локальное хранилище SQLite."
    )

    if not active_settings.has_gemini_api_key:
        st.error(
            "GEMINI_API_KEY не настроен. Укажите ключ в локальном `.env` или "
            "Streamlit Secrets перед запуском анализа."
        )

    st.selectbox(
        "Демонстрационное обращение (заполняет поле ввода для проверки через LLM/кэш)",
        options=[_DEMO_PLACEHOLDER, *DEMO_SCENARIOS.keys()],
        key="demo_selector",
        on_change=_on_demo_change,
    )

    st.text_area(
        "Описание проблемы (от 3 до 4000 символов)",
        key="ticket_input",
        height=150,
        max_chars=MAX_DESCRIPTION_LENGTH,
        placeholder="Опишите проблему, затронутый сервис, симптомы, масштаб и наличие обходного пути...",
    )

    raw_text: str = st.session_state.get("ticket_input", "")
    trimmed_text = raw_text.strip()
    char_count = len(trimmed_text)

    counter_col, hint_col = st.columns([1, 2])
    with counter_col:
        st.caption(f"Символов: {char_count} / {MAX_DESCRIPTION_LENGTH}")
    with hint_col:
        if 0 < char_count < MIN_DESCRIPTION_LENGTH:
            st.caption("Минимум 3 символа для отправки обращения.")

    if st.session_state.get("validation_error"):
        st.error(st.session_state["validation_error"])

    btn_analyze_col, btn_clear_col = st.columns([3, 1])
    with btn_analyze_col:
        analyze_clicked = st.button(
            "Анализировать обращение",
            type="primary",
            use_container_width=True,
        )
    with btn_clear_col:
        st.button(
            "Очистить форму",
            type="secondary",
            use_container_width=True,
            on_click=_clear_form,
        )

    if analyze_clicked:
        st.session_state["validation_error"] = None
        if char_count < MIN_DESCRIPTION_LENGTH:
            st.session_state["validation_error"] = (
                "Введите описание проблемы (минимум 3 непробельных символа)."
            )
            st.session_state["last_error"] = None
            st.rerun()
        elif char_count > MAX_DESCRIPTION_LENGTH:
            st.session_state["validation_error"] = (
                "Описание не должно превышать 4000 символов после обрезки пробелов."
            )
            st.session_state["last_error"] = None
            st.rerun()
        else:
            with st.spinner("Анализ обращения с помощью Gemini..."):
                try:
                    record = runtime.process_ticket(
                        trimmed_text,
                        session_id=session_id,
                    )
                    if (
                        record.processing_status == ProcessingStatus.COMPLETED
                        and record.result is not None
                    ):
                        st.session_state["current_record"] = record
                        st.session_state["last_error"] = None
                    else:
                        st.session_state["current_record"] = None
                        st.session_state["last_error"] = {
                            "message": map_record_error_to_safe_message(record),
                            "ticket_id": str(record.ticket_id),
                            "processing_status": record.processing_status.value,
                        }
                except Exception as exc:
                    logger.exception("Ticket analysis failed in Streamlit UI")
                    st.session_state["current_record"] = None
                    st.session_state["last_error"] = {
                        "message": map_exception_to_safe_message(exc),
                        "ticket_id": None,
                        "processing_status": None,
                    }
            st.rerun()

    _render_error_block(runtime, session_id=session_id)

    current_record: TicketRecord | None = st.session_state.get("current_record")
    if current_record is not None and current_record.result is not None:
        is_stale = trimmed_text != current_record.description
        _render_ticket_card(
            current_record,
            is_stale_for_current_input=is_stale,
            key_prefix="current",
        )


def _execute_history_retry(
    runtime: AsyncRuntime,
    ticket_id_str: str,
    *,
    session_id: str | None,
) -> None:
    """Retry a Failed or Pending ticket from history without creating a duplicate."""
    with st.spinner("Повторная обработка заявки..."):
        try:
            retried = runtime.reprocess_ticket(ticket_id_str, session_id=session_id)
            st.session_state["selected_history_ticket_id"] = str(retried.ticket_id)
            if (
                retried.processing_status == ProcessingStatus.COMPLETED
                and retried.result is not None
            ):
                st.session_state["history_action_success"] = (
                    f"Заявка {retried.ticket_id} успешно обработана."
                )
                st.session_state["history_action_error"] = None
            else:
                st.session_state["history_action_success"] = None
                st.session_state["history_action_error"] = map_record_error_to_safe_message(
                    retried
                )
        except Exception as exc:
            logger.exception("History retry failed in Streamlit UI")
            st.session_state["history_action_success"] = None
            st.session_state["history_action_error"] = map_exception_to_safe_message(exc)
    st.rerun()


def _render_history_page(
    runtime: AsyncRuntime,
    active_settings: Settings,
    *,
    session_id: str,
) -> None:
    """Render the ticket history page with SQLite stats, search, filters, pagination, and detail view."""
    if active_settings.local_demo_mode:
        st.info(
            "Локальный демонстрационный режим: доступна полная история обращений "
            "из локальной базы SQLite."
        )
        st.checkbox(
            "Показывать только обращения текущей сессии",
            key="history_only_current_session",
            on_change=_reset_history_page,
        )
        effective_session_id: str | None = (
            session_id
            if st.session_state.get("history_only_current_session")
            else None
        )
    else:
        effective_session_id = session_id
        st.caption(
            "Режим публичной демонстрации: отображаются и доступны для повторной обработки "
            "только обращения вашей текущей сессии."
        )

    # Compact SQLite-backed statistics.
    try:
        stats = runtime.get_ticket_stats(session_id=effective_session_id)
    except Exception as exc:
        logger.exception("Failed to load ticket statistics from SQLite")
        st.error(map_exception_to_safe_message(exc))
        return

    stat_cols = st.columns(4)
    stat_cols[0].metric("Всего обращений", stats.total_tickets)
    stat_cols[1].metric("Успешно обработано", stats.completed_tickets)
    stat_cols[2].metric("Ожидают обработки", stats.awaiting_tickets)
    stat_cols[3].metric("Ошибки обработки", stats.failed_tickets)

    if st.session_state.get("history_action_success"):
        st.success(st.session_state["history_action_success"])
    if st.session_state.get("history_action_error"):
        st.error(st.session_state["history_action_error"])

    # Search, refresh, and filters.
    search_col, refresh_col = st.columns([4, 1])
    with search_col:
        st.text_input(
            "Поиск по тексту или Ticket ID",
            key="history_search",
            placeholder="Введите текст обращения или UUID заявки...",
            on_change=_reset_history_page,
        )
    with refresh_col:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("Обновить", key="history_refresh", use_container_width=True):
            st.session_state["history_action_success"] = None
            st.session_state["history_action_error"] = None
            st.rerun()

    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        st.selectbox(
            "Категория",
            options=["Все", *[c.value for c in Category], CLARIFICATION_FALLBACK_LABEL],
            key="history_category",
            on_change=_reset_history_page,
        )
    with filter_col2:
        st.selectbox(
            "Приоритет",
            options=["Все", *[p.value for p in Priority], CLARIFICATION_FALLBACK_LABEL],
            key="history_priority",
            on_change=_reset_history_page,
        )
    with filter_col3:
        st.selectbox(
            "Статус обработки",
            options=["Все", *[s.value for s in ProcessingStatus]],
            key="history_status",
            on_change=_reset_history_page,
        )

    raw_category = st.session_state.get("history_category", "Все")
    raw_priority = st.session_state.get("history_priority", "Все")
    raw_status = st.session_state.get("history_status", "Все")
    raw_search = str(st.session_state.get("history_search", "")).strip()

    uncategorized_only = raw_category == CLARIFICATION_FALLBACK_LABEL
    category_filter = (
        None
        if raw_category in ("Все", CLARIFICATION_FALLBACK_LABEL)
        else Category(raw_category)
    )

    unprioritized_only = raw_priority == CLARIFICATION_FALLBACK_LABEL
    priority_filter = (
        None
        if raw_priority in ("Все", CLARIFICATION_FALLBACK_LABEL)
        else Priority(raw_priority)
    )

    status_filter = None if raw_status == "Все" else ProcessingStatus(raw_status)

    page_size = int(st.session_state.get("history_page_size", 20))
    current_page = max(1, int(st.session_state.get("history_page", 1)))
    offset = (current_page - 1) * page_size

    try:
        page_data = runtime.list_tickets(
            search=raw_search or None,
            category=category_filter,
            priority=priority_filter,
            processing_status=status_filter,
            session_id=effective_session_id,
            uncategorized_only=uncategorized_only,
            unprioritized_only=unprioritized_only,
            limit=page_size,
            offset=offset,
        )
        if page_data.total > 0 and offset >= page_data.total:
            current_page = max(1, math.ceil(page_data.total / page_size))
            st.session_state["history_page"] = current_page
            offset = (current_page - 1) * page_size
            page_data = runtime.list_tickets(
                search=raw_search or None,
                category=category_filter,
                priority=priority_filter,
                processing_status=status_filter,
                session_id=effective_session_id,
                uncategorized_only=uncategorized_only,
                unprioritized_only=unprioritized_only,
                limit=page_size,
                offset=offset,
            )
    except Exception as exc:
        logger.exception("Failed to list ticket history from SQLite")
        st.error(map_exception_to_safe_message(exc))
        return

    has_active_filters = bool(
        raw_search
        or category_filter is not None
        or priority_filter is not None
        or status_filter is not None
        or uncategorized_only
        or unprioritized_only
    )

    if page_data.total == 0:
        if has_active_filters:
            st.info("По заданным параметрам поиска и фильтрации обращения не найдены.")
        else:
            st.info(
                "История обращений пока пуста. Создайте первое обращение на вкладке "
                "«Новое обращение»."
            )
    else:
        for item in page_data.items:
            with st.container(border=True):
                h_left, h_right = st.columns([3, 1])
                with h_left:
                    st.markdown(f"**Ticket ID:** `{item.ticket_id}`")
                with h_right:
                    st.markdown(
                        f"**Создано:** {item.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}"
                    )

                st.write(_truncate_description(item.description))

                meta1, meta2, meta3, meta4 = st.columns(4)
                with meta1:
                    st.markdown('<div class="field-label">Категория</div>', unsafe_allow_html=True)
                    if item.result is not None:
                        cat_label = (
                            item.result.category.value
                            if item.result.category is not None
                            else CLARIFICATION_FALLBACK_LABEL
                        )
                    else:
                        cat_label = "—"
                    st.write(cat_label)
                with meta2:
                    st.markdown('<div class="field-label">Приоритет</div>', unsafe_allow_html=True)
                    if item.result is not None:
                        st.markdown(priority_badge_html(item.result.priority), unsafe_allow_html=True)
                    else:
                        st.write("—")
                with meta3:
                    st.markdown('<div class="field-label">Тип обращения</div>', unsafe_allow_html=True)
                    if item.result is not None:
                        type_label = (
                            item.result.type.value
                            if item.result.type is not None
                            else CLARIFICATION_FALLBACK_LABEL
                        )
                    else:
                        type_label = "—"
                    st.write(type_label)
                with meta4:
                    st.markdown('<div class="field-label">Статус обработки</div>', unsafe_allow_html=True)
                    st.write(item.processing_status.value)

                act_cols = st.columns([2, 2])
                with act_cols[0]:
                    if st.button(
                        "Открыть карточку",
                        key=f"open_ticket_{item.ticket_id}",
                        use_container_width=True,
                    ):
                        st.session_state["selected_history_ticket_id"] = str(item.ticket_id)
                        st.session_state["history_action_success"] = None
                        st.session_state["history_action_error"] = None
                        st.rerun()
                with act_cols[1]:
                    if item.processing_status in (
                        ProcessingStatus.FAILED,
                        ProcessingStatus.PENDING,
                    ):
                        if st.button(
                            "Повторить обработку",
                            key=f"retry_list_{item.ticket_id}",
                            type="secondary",
                            use_container_width=True,
                        ):
                            _execute_history_retry(
                                runtime,
                                str(item.ticket_id),
                                session_id=effective_session_id,
                            )

        # Pagination bar
        total_pages = max(1, math.ceil(page_data.total / page_size))
        start_idx = offset + 1
        end_idx = min(offset + len(page_data.items), page_data.total)
        p_col1, p_col2, p_col3, p_col4 = st.columns([1, 2, 1, 1])
        with p_col1:
            if st.button(
                "← Назад",
                key="history_prev_page",
                disabled=current_page <= 1,
                use_container_width=True,
            ):
                st.session_state["history_page"] = max(1, current_page - 1)
                st.rerun()
        with p_col2:
            st.caption(
                f"Страница {current_page} из {total_pages} • Показано {start_idx}–{end_idx} из {page_data.total}"
            )
        with p_col3:
            st.selectbox(
                "На странице",
                options=[10, 20, 50],
                key="history_page_size",
                label_visibility="collapsed",
                on_change=_reset_history_page,
            )
        with p_col4:
            if st.button(
                "Вперёд →",
                key="history_next_page",
                disabled=current_page >= total_pages,
                use_container_width=True,
            ):
                st.session_state["history_page"] = min(total_pages, current_page + 1)
                st.rerun()

    # Detail card view for selected ticket (strictly reads SQLite, no LLM call).
    selected_id = st.session_state.get("selected_history_ticket_id")
    if selected_id:
        st.divider()
        header_col, close_col = st.columns([4, 1])
        with header_col:
            st.subheader("Карточка выбранной заявки")
        with close_col:
            if st.button("Закрыть", key="close_history_card", use_container_width=True):
                st.session_state["selected_history_ticket_id"] = None
                st.rerun()

        try:
            selected_record = runtime.get_ticket(
                selected_id,
                session_id=effective_session_id,
            )
        except Exception as exc:
            st.error(map_exception_to_safe_message(exc))
            return

        if selected_record is None:
            st.warning("Выбранная заявка не найдена в хранилище.")
            return

        with st.container(border=True):
            st.markdown('<div class="field-label">Текст обращения</div>', unsafe_allow_html=True)
            st.write(selected_record.description)
            st.caption(
                f"Ticket ID: `{selected_record.ticket_id}` • "
                f"Статус обработки: `{selected_record.processing_status.value}` • "
                f"Создано: `{selected_record.created_at.strftime('%Y-%m-%d %H:%M:%S UTC')}`"
            )

        if (
            selected_record.processing_status == ProcessingStatus.COMPLETED
            and selected_record.result is not None
        ):
            _render_ticket_card(
                selected_record,
                is_stale_for_current_input=False,
                key_prefix="history",
                source_override="Сохранённая карточка (SQLite)",
            )
        else:
            st.error(map_record_error_to_safe_message(selected_record))
            if selected_record.error_code:
                st.caption(f"Код ошибки: `{selected_record.error_code}`")
            raw_record_json = selected_record.model_dump_json(indent=2)
            dl_col, retry_col = st.columns([1, 1])
            with dl_col:
                st.download_button(
                    label="Скачать JSON-карточку",
                    data=raw_record_json,
                    file_name=f"ticket-{selected_record.ticket_id}.json",
                    mime="application/json",
                    key=f"download_json_history_raw_{selected_record.ticket_id}",
                    use_container_width=True,
                )
            with retry_col:
                if selected_record.processing_status in (
                    ProcessingStatus.FAILED,
                    ProcessingStatus.PENDING,
                ):
                    if st.button(
                        "Повторить обработку",
                        key=f"retry_detail_{selected_record.ticket_id}",
                        type="primary",
                        use_container_width=True,
                    ):
                        _execute_history_retry(
                            runtime,
                            str(selected_record.ticket_id),
                            session_id=effective_session_id,
                        )


def main() -> None:
    """Render the Streamlit AI HelpDesk Assistant application."""
    st.set_page_config(
        page_title="AI HelpDesk Assistant",
        page_icon="🎫",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    _init_session_state()
    _inject_minimal_styles()

    try:
        base_settings = load_runtime_settings()
    except Exception as exc:
        logger.exception("Failed to load application settings")
        st.error(map_exception_to_safe_message(exc))
        return

    active_settings = _render_sidebar(base_settings)

    st.markdown(
        """
        <div class="helpdesk-header">
            <h1 class="helpdesk-title">AI HelpDesk Assistant</h1>
            <p class="helpdesk-subtitle">
                Интеллектуальный ассистент первой линии ИТ-поддержки: автоматическая классификация
                обращений, оценка приоритета, маршрутизация и безопасные первичные рекомендации.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        runtime = get_async_runtime(active_settings)
    except Exception as exc:
        logger.exception("Failed to initialize AsyncRuntime in Streamlit UI")
        st.error(map_exception_to_safe_message(exc))
        return

    selected_page = st.radio(
        "Навигация",
        options=["Новое обращение", "История обращений"],
        horizontal=True,
        key="nav_page",
        label_visibility="collapsed",
    )

    user_session_id = str(st.session_state["user_session_id"])
    if selected_page == "История обращений":
        _render_history_page(
            runtime,
            active_settings,
            session_id=user_session_id,
        )
    else:
        _render_new_ticket_page(
            runtime,
            active_settings,
            session_id=user_session_id,
        )


if __name__ == "__main__":
    main()
