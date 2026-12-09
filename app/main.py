"""FastAPI entrypoint, lifespan management, dependency injection, and HTTP API routes.

MVP deployment note: designed for single-process local execution without public
internet exposure or built-in authentication.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Final
from uuid import UUID

from fastapi import Depends, FastAPI, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import Settings, load_settings
from app.database import Database
from app.exceptions import (
    ConfigurationError,
    DatabaseError,
    IdempotencyConflictError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
    TicketAccessDeniedError,
    TicketNotFoundError,
    TicketStateError,
)
from app.metrics import MetricsSnapshot, ProcessMetrics
from app.schemas import (
    AnalyzeRequest,
    Category,
    ErrorResponse,
    HealthResponse,
    Priority,
    ProcessingStatus,
    TicketListResponse,
    TicketRecord,
    TicketResult,
    ValidationErrorItem,
)
from app.services.ai_service import AIService
from app.services.cache_service import CacheService
from app.services.ticket_service import TicketService

logger = logging.getLogger(__name__)

_OPENAPI_TAGS: Final[list[dict[str, str]]] = [
    {
        "name": "System",
        "description": "Проверка готовности сервиса и локального хранилища.",
    },
    {
        "name": "Tickets",
        "description": "Анализ обращений, получение статуса заявок и повторная обработка.",
    },
    {
        "name": "Observability",
        "description": "Технические агрегированные метрики процесса и базы данных без текстов заявок и секретов.",
    },
]

_FAILED_CODE_TO_HTTP_AND_MESSAGE: Final[dict[str, tuple[int, str]]] = {
    "LLM_RESPONSE_ERROR": (
        status.HTTP_502_BAD_GATEWAY,
        "AI-сервис вернул некорректный или заблокированный ответ.",
    ),
    "INVALID_AI_ANALYSIS": (
        status.HTTP_502_BAD_GATEWAY,
        "Результат AI-анализа не прошёл проверку схемы.",
    ),
    "LLM_TIMEOUT": (
        status.HTTP_504_GATEWAY_TIMEOUT,
        "Превышено время ожидания ответа от AI-сервиса. Повторите обработку позже.",
    ),
    "LLM_UNAVAILABLE": (
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "AI-сервис временно недоступен. Повторите обработку позже.",
    ),
    "LLM_RATE_LIMIT": (
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Превышен лимит запросов или квота AI-сервиса. Повторите обработку позже.",
    ),
    "CONFIGURATION_ERROR": (
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Сервис анализа не настроен. Обратитесь к администратору.",
    ),
    "REQUEST_CANCELLED": (
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Обработка заявки была прервана. Повторите обработку позже.",
    ),
    "INTERNAL_ERROR": (
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Внутренняя ошибка при обработке заявки.",
    ),
}


def _configure_logging(log_level: str) -> None:
    """Configure application logger level without overriding existing handlers unexpectedly."""
    app_logger = logging.getLogger("app")
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    app_logger.setLevel(numeric_level)
    if not logging.getLogger().handlers and not app_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )


def _build_error_response(
    status_code: int,
    *,
    error_code: str,
    message: str,
    ticket_id: UUID | None = None,
    processing_status: ProcessingStatus | None = None,
    details: list[ValidationErrorItem] | None = None,
) -> JSONResponse:
    """Build a unified ErrorResponse JSONResponse without exposing internal details."""
    payload = ErrorResponse(
        error_code=error_code,
        message=message,
        ticket_id=ticket_id,
        processing_status=processing_status,
        details=details,
    )
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
    )


def _sanitize_validation_errors(errors: list[Any]) -> list[ValidationErrorItem]:
    """Convert Pydantic/FastAPI error dicts into safe ValidationErrorItem entries."""
    items: list[ValidationErrorItem] = []
    for err in errors:
        if not isinstance(err, dict):
            continue
        loc = err.get("loc", ())
        field = ".".join(str(part) for part in loc) if loc else "body"
        msg = str(err.get("msg", "Invalid input"))
        err_type = str(err.get("type", "validation_error"))
        items.append(ValidationErrorItem(field=field, message=msg, type=err_type))
    return items


def _record_failure_to_response(
    record: TicketRecord,
    *,
    is_replay: bool = False,
) -> JSONResponse:
    """Map a non-completed TicketRecord to a controlled ErrorResponse with ticket_id."""
    if record.processing_status == ProcessingStatus.PROCESSING:
        return _build_error_response(
            status.HTTP_409_CONFLICT,
            error_code="TICKET_STATE_CONFLICT",
            message="Заявка уже находится в обработке.",
            ticket_id=record.ticket_id,
            processing_status=ProcessingStatus.PROCESSING,
        )

    if record.processing_status == ProcessingStatus.PENDING:
        if is_replay:
            return _build_error_response(
                status.HTTP_409_CONFLICT,
                error_code="TICKET_PENDING_RETRY",
                message=(
                    record.status_message
                    or "Заявка сохранена в статусе Pending и ожидает повторного запуска."
                ),
                ticket_id=record.ticket_id,
                processing_status=ProcessingStatus.PENDING,
            )
        return _build_error_response(
            status.HTTP_429_TOO_MANY_REQUESTS,
            error_code="LOAD_LIMIT_REACHED",
            message=(
                record.status_message
                or "Обработка временно невозможна из-за высокой нагрузки. "
                "Заявка сохранена и ожидает повторного запуска."
            ),
            ticket_id=record.ticket_id,
            processing_status=ProcessingStatus.PENDING,
        )

    error_code = record.error_code or "INTERNAL_ERROR"
    http_status, default_message = _FAILED_CODE_TO_HTTP_AND_MESSAGE.get(
        error_code,
        (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Временная ошибка при обработке заявки. Повторите попытку позже.",
        ),
    )
    safe_message = record.status_message or default_message
    return _build_error_response(
        http_status,
        error_code=error_code,
        message=safe_message,
        ticket_id=record.ticket_id,
        processing_status=record.processing_status,
    )


def get_settings(request: Request) -> Settings:
    """FastAPI dependency returning active application Settings."""
    settings = getattr(request.app.state, "settings", None)
    if settings is None:
        raise ConfigurationError("Настройки приложения не инициализированы.")
    return settings


def get_database(request: Request) -> Database:
    """FastAPI dependency returning initialized Database instance."""
    database = getattr(request.app.state, "database", None)
    if database is None:
        raise DatabaseError("Локальное хранилище не инициализировано.")
    return database


def get_ticket_service(request: Request) -> TicketService:
    """FastAPI dependency returning initialized TicketService instance."""
    service = getattr(request.app.state, "ticket_service", None)
    if service is None:
        raise DatabaseError("Сервис обработки заявок не инициализирован.")
    return service


def create_app(
    *,
    settings: Settings | None = None,
    ai_client: Any | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application with lifespan and DI."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        runtime_settings = settings or load_settings()
        _configure_logging(runtime_settings.log_level)

        metrics = ProcessMetrics()
        database = Database(runtime_settings.database_path)
        await database.initialize()

        ai_service = AIService(
            settings=runtime_settings,
            client=ai_client,
            metrics=metrics,
        )
        cache_service = CacheService(
            database,
            ttl_seconds=runtime_settings.cache_ttl_seconds,
            metrics=metrics,
        )
        ticket_service = TicketService(
            database=database,
            ai_service=ai_service,
            cache_service=cache_service,
            settings=runtime_settings,
            metrics=metrics,
        )

        # Single-process MVP startup recovery: move orphaned Processing rows to Pending
        # safely without making external Gemini calls during startup.
        await ticket_service.recover_interrupted_tickets(reprocess=False)

        fastapi_app.state.settings = runtime_settings
        fastapi_app.state.metrics = metrics
        fastapi_app.state.database = database
        fastapi_app.state.ai_service = ai_service
        fastapi_app.state.cache_service = cache_service
        fastapi_app.state.ticket_service = ticket_service

        logger.info(
            "Application started model=%s llm_configured=%s",
            runtime_settings.gemini_model,
            runtime_settings.has_gemini_api_key,
            extra={
                "event": "app_started",
                "model": runtime_settings.gemini_model,
                "llm_configured": runtime_settings.has_gemini_api_key,
            },
        )

        try:
            yield
        finally:
            try:
                await ai_service.aclose()
            finally:
                await database.close()
            logger.info("Application shutdown completed", extra={"event": "app_stopped"})

    fastapi_app = FastAPI(
        title="AI HelpDesk Assistant API",
        version="0.1.0",
        description=(
            "REST API для автоматической классификации, приоритизации и формирования "
            "безопасных первичных рекомендаций по IT-обращениям. "
            "MVP рассчитан на локальное однопроцессное развёртывание без встроенной авторизации."
        ),
        openapi_tags=_OPENAPI_TAGS,
        lifespan=lifespan,
    )

    @fastapi_app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        raw_errors = list(exc.errors())
        is_invalid_json = any(
            isinstance(err, dict) and err.get("type") == "json_invalid"
            for err in raw_errors
        )
        if is_invalid_json:
            return _build_error_response(
                status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_JSON",
                message="Некорректный JSON в теле запроса.",
                details=_sanitize_validation_errors(raw_errors),
            )
        return _build_error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="VALIDATION_ERROR",
            message="Некорректные входные данные.",
            details=_sanitize_validation_errors(raw_errors),
        )

    @fastapi_app.exception_handler(ValidationError)
    async def _pydantic_validation_handler(
        _request: Request,
        exc: ValidationError,
    ) -> JSONResponse:
        return _build_error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="VALIDATION_ERROR",
            message="Некорректные входные данные.",
            details=_sanitize_validation_errors(list(exc.errors())),
        )

    @fastapi_app.exception_handler(IdempotencyConflictError)
    async def _idempotency_conflict_handler(
        _request: Request,
        _exc: IdempotencyConflictError,
    ) -> JSONResponse:
        return _build_error_response(
            status.HTTP_409_CONFLICT,
            error_code="IDEMPOTENCY_CONFLICT",
            message="Ключ идемпотентности уже использован для другого обращения.",
        )

    @fastapi_app.exception_handler(TicketNotFoundError)
    async def _ticket_not_found_handler(
        _request: Request,
        _exc: TicketNotFoundError,
    ) -> JSONResponse:
        return _build_error_response(
            status.HTTP_404_NOT_FOUND,
            error_code="TICKET_NOT_FOUND",
            message="Заявка с указанным идентификатором не найдена.",
        )

    @fastapi_app.exception_handler(TicketStateError)
    async def _ticket_state_handler(
        _request: Request,
        _exc: TicketStateError,
    ) -> JSONResponse:
        return _build_error_response(
            status.HTTP_409_CONFLICT,
            error_code="TICKET_STATE_CONFLICT",
            message="Операция недоступна для текущего состояния заявки.",
        )

    @fastapi_app.exception_handler(TicketAccessDeniedError)
    async def _ticket_access_denied_handler(
        _request: Request,
        exc: TicketAccessDeniedError,
    ) -> JSONResponse:
        return _build_error_response(
            status.HTTP_403_FORBIDDEN,
            error_code="ACCESS_DENIED",
            message=str(exc)
            or "Доступ к истории обращений ограничен в текущем режиме работы.",
        )

    @fastapi_app.exception_handler(ConfigurationError)
    async def _config_error_handler(
        _request: Request,
        _exc: ConfigurationError,
    ) -> JSONResponse:
        return _build_error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="CONFIGURATION_ERROR",
            message="Сервис анализа не настроен. Обратитесь к администратору.",
        )

    @fastapi_app.exception_handler(LLMTimeoutError)
    async def _llm_timeout_handler(
        _request: Request,
        _exc: LLMTimeoutError,
    ) -> JSONResponse:
        return _build_error_response(
            status.HTTP_504_GATEWAY_TIMEOUT,
            error_code="LLM_TIMEOUT",
            message="Превышено время ожидания ответа от AI-сервиса. Повторите обработку позже.",
        )

    @fastapi_app.exception_handler(LLMRateLimitError)
    async def _llm_rate_limit_handler(
        _request: Request,
        _exc: LLMRateLimitError,
    ) -> JSONResponse:
        return _build_error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="LLM_RATE_LIMIT",
            message="Превышен лимит запросов или квота AI-сервиса. Повторите обработку позже.",
        )

    @fastapi_app.exception_handler(LLMUnavailableError)
    async def _llm_unavailable_handler(
        _request: Request,
        _exc: LLMUnavailableError,
    ) -> JSONResponse:
        return _build_error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="LLM_UNAVAILABLE",
            message="AI-сервис временно недоступен. Повторите обработку позже.",
        )

    @fastapi_app.exception_handler(LLMResponseError)
    async def _llm_response_handler(
        _request: Request,
        _exc: LLMResponseError,
    ) -> JSONResponse:
        return _build_error_response(
            status.HTTP_502_BAD_GATEWAY,
            error_code="LLM_RESPONSE_ERROR",
            message="AI-сервис вернул некорректный или заблокированный ответ.",
        )

    @fastapi_app.exception_handler(DatabaseError)
    async def _database_error_handler(
        _request: Request,
        _exc: DatabaseError,
    ) -> JSONResponse:
        logger.error("SQLite storage operation failed", extra={"event": "database_error"})
        return _build_error_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="DATABASE_ERROR",
            message="Локальное хранилище временно недоступно.",
        )

    @fastapi_app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(
        _request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        safe_messages = {
            status.HTTP_404_NOT_FOUND: "Запрошенный ресурс не найден.",
            status.HTTP_405_METHOD_NOT_ALLOWED: "Метод HTTP не поддерживается для этого маршрута.",
            status.HTTP_400_BAD_REQUEST: "Некорректный HTTP-запрос.",
        }
        return _build_error_response(
            exc.status_code,
            error_code=f"HTTP_{exc.status_code}",
            message=safe_messages.get(exc.status_code, "Ошибка обработки HTTP-запроса."),
        )

    @fastapi_app.exception_handler(Exception)
    async def _unhandled_exception_handler(
        _request: Request,
        _exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled exception while serving API request")
        return _build_error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INTERNAL_ERROR",
            message="Внутренняя ошибка сервера.",
        )

    @fastapi_app.get(
        "/health",
        tags=["System"],
        summary="Проверка состояния приложения и локального хранилища",
        description=(
            "Проверяет готовность приложения, доступность SQLite-хранилища и наличие "
            "конфигурации LLM без выполнения запросов к Gemini и без раскрытия секретов."
        ),
        response_model=HealthResponse,
        responses={
            status.HTTP_200_OK: {
                "model": HealthResponse,
                "description": "Приложение и локальное хранилище доступны.",
            },
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": HealthResponse,
                "description": "Локальное хранилище недоступно.",
            },
        },
    )
    async def health_check(
        runtime_settings: Settings = Depends(get_settings),
        database: Database = Depends(get_database),
    ) -> HealthResponse | JSONResponse:
        storage_available = False
        try:
            await database.ping()
            storage_available = True
        except Exception:
            logger.warning("Health check failed: local SQLite storage unavailable")
            storage_available = False

        payload = HealthResponse(
            status="ok" if storage_available else "degraded",
            storage_available=storage_available,
            llm_configured=runtime_settings.has_gemini_api_key,
            llm_model=runtime_settings.gemini_model,
        )
        if not storage_available:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(mode="json"),
            )
        return payload

    @fastapi_app.post(
        "/api/analyze",
        tags=["Tickets"],
        summary="Анализ IT-обращения и создание карточки заявки",
        description=(
            "Валидирует входное обращение, сохраняет заявку в SQLite до вызова LLM, "
            "проверяет idempotency_key и exact-match кэш, выполняет анализ через Gemini "
            "и возвращает готовую карточку TicketResult. При временной ошибке возвращает "
            "контролируемый ответ ErrorResponse с ticket_id сохранённой заявки."
        ),
        response_model=TicketResult,
        responses={
            status.HTTP_200_OK: {
                "model": TicketResult,
                "description": "Обращение успешно проанализировано и сохранено.",
            },
            status.HTTP_400_BAD_REQUEST: {
                "model": ErrorResponse,
                "description": "Некорректный JSON в теле запроса.",
            },
            status.HTTP_409_CONFLICT: {
                "model": ErrorResponse,
                "description": "Конфликт idempotency_key или состояния существующей заявки.",
            },
            status.HTTP_422_UNPROCESSABLE_CONTENT: {
                "model": ErrorResponse,
                "description": "Ошибка валидации входных данных.",
            },
            status.HTTP_429_TOO_MANY_REQUESTS: {
                "model": ErrorResponse,
                "description": "Превышен локальный лимит активных операций; заявка сохранена в Pending.",
            },
            status.HTTP_502_BAD_GATEWAY: {
                "model": ErrorResponse,
                "description": "LLM вернул некорректный или заблокированный ответ.",
            },
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "LLM недоступен, не настроен или исчерпана квота.",
            },
            status.HTTP_504_GATEWAY_TIMEOUT: {
                "model": ErrorResponse,
                "description": "Превышено время ожидания ответа от LLM.",
            },
        },
    )
    async def analyze_ticket(
        payload: AnalyzeRequest,
        service: TicketService = Depends(get_ticket_service),
    ) -> TicketResult | JSONResponse:
        record = await service.process_ticket(payload)
        if record.processing_status == ProcessingStatus.COMPLETED:
            if record.result is None:
                return _build_error_response(
                    status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="INTERNAL_ERROR",
                    message="Внутренняя ошибка при формировании результата заявки.",
                    ticket_id=record.ticket_id,
                    processing_status=record.processing_status,
                )
            return record.result

        is_replay = (
            record.status_message is not None
            and "idempotency_key" in record.status_message
        )
        return _record_failure_to_response(record, is_replay=is_replay)

    @fastapi_app.get(
        "/api/tickets",
        tags=["Tickets"],
        summary="Получение истории обращений с поиском, фильтрацией и пагинацией",
        description=(
            "Возвращает пагинированный список заявок (от новых к старым) и общее количество "
            "записей, соответствующих фильтрам. В целях безопасности полная история через REST API "
            "разрешена только в локальном демонстрационном режиме (`LOCAL_DEMO_MODE=true`)."
        ),
        response_model=TicketListResponse,
        responses={
            status.HTTP_200_OK: {
                "model": TicketListResponse,
                "description": "Список заявок и общее количество записей.",
            },
            status.HTTP_403_FORBIDDEN: {
                "model": ErrorResponse,
                "description": "Доступ к общей истории отключён вне локального демо-режима.",
            },
            status.HTTP_422_UNPROCESSABLE_CONTENT: {
                "model": ErrorResponse,
                "description": "Некорректные параметры запроса.",
            },
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "Локальное хранилище временно недоступно.",
            },
        },
    )
    async def list_tickets(
        search: str | None = Query(
            default=None,
            max_length=200,
            description="Поиск по тексту обращения или ticket_id.",
        ),
        category: Category | None = Query(
            default=None,
            description="Фильтрация по категории.",
        ),
        priority: Priority | None = Query(
            default=None,
            description="Фильтрация по приоритету.",
        ),
        processing_status: ProcessingStatus | None = Query(
            default=None,
            description="Фильтрация по статусу обработки.",
        ),
        limit: int = Query(
            default=20,
            ge=1,
            le=100,
            description="Количество записей на странице (по умолчанию 20, максимум 100).",
        ),
        offset: int = Query(
            default=0,
            ge=0,
            description="Смещение для пагинации.",
        ),
        service: TicketService = Depends(get_ticket_service),
    ) -> TicketListResponse:
        return await service.list_tickets(
            search=search,
            category=category,
            priority=priority,
            processing_status=processing_status,
            limit=limit,
            offset=offset,
        )

    @fastapi_app.get(
        "/api/tickets/{ticket_id}",
        tags=["Tickets"],
        summary="Получение состояния обработки и результата заявки",
        description=(
            "Возвращает текущее состояние обработки (`Pending`, `Processing`, `Completed`, `Failed`), "
            "код ошибки и сохранённый результат `TicketResult` (при наличии) по UUID заявки."
        ),
        response_model=TicketRecord,
        responses={
            status.HTTP_200_OK: {
                "model": TicketRecord,
                "description": "Текущее состояние и данные заявки.",
            },
            status.HTTP_404_NOT_FOUND: {
                "model": ErrorResponse,
                "description": "Заявка с указанным UUID не найдена.",
            },
            status.HTTP_422_UNPROCESSABLE_CONTENT: {
                "model": ErrorResponse,
                "description": "Некорректный формат UUID.",
            },
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "Локальное хранилище временно недоступно.",
            },
        },
    )
    async def get_ticket(
        ticket_id: UUID,
        service: TicketService = Depends(get_ticket_service),
    ) -> TicketRecord:
        record = await service.get_ticket(ticket_id)
        if record is None:
            raise TicketNotFoundError(f"Заявка {ticket_id} не найдена.")
        return record

    @fastapi_app.post(
        "/api/tickets/{ticket_id}/retry",
        tags=["Tickets"],
        summary="Повторная обработка Failed или Pending заявки",
        description=(
            "Повторно запускает анализ для заявки в статусе `Failed` или восстановленной "
            "заявки в статусе `Pending`, сохраняя исходный `ticket_id`. Не запускает "
            "дублирующую обработку заявки, уже находящейся в статусе `Processing`."
        ),
        response_model=TicketRecord,
        responses={
            status.HTTP_200_OK: {
                "model": TicketRecord,
                "description": "Заявка успешно обработана (или уже была завершена ранее).",
            },
            status.HTTP_404_NOT_FOUND: {
                "model": ErrorResponse,
                "description": "Заявка с указанным UUID не найдена.",
            },
            status.HTTP_409_CONFLICT: {
                "model": ErrorResponse,
                "description": "Заявка уже находится в обработке.",
            },
            status.HTTP_422_UNPROCESSABLE_CONTENT: {
                "model": ErrorResponse,
                "description": "Некорректный формат UUID.",
            },
            status.HTTP_429_TOO_MANY_REQUESTS: {
                "model": ErrorResponse,
                "description": "Превышен локальный лимит активных операций.",
            },
            status.HTTP_502_BAD_GATEWAY: {
                "model": ErrorResponse,
                "description": "LLM вернул некорректный или заблокированный ответ.",
            },
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "LLM недоступен, не настроен или исчерпана квота.",
            },
            status.HTTP_504_GATEWAY_TIMEOUT: {
                "model": ErrorResponse,
                "description": "Превышено время ожидания ответа от LLM.",
            },
        },
    )
    async def retry_ticket(
        ticket_id: UUID,
        service: TicketService = Depends(get_ticket_service),
    ) -> TicketRecord | JSONResponse:
        try:
            record = await service.reprocess_ticket(ticket_id)
        except TicketStateError:
            current = await service.get_ticket(ticket_id)
            current_status = (
                current.processing_status
                if current is not None
                else ProcessingStatus.PROCESSING
            )
            return _build_error_response(
                status.HTTP_409_CONFLICT,
                error_code="TICKET_STATE_CONFLICT",
                message="Операция недоступна для текущего состояния заявки.",
                ticket_id=ticket_id,
                processing_status=current_status,
            )

        if record.processing_status == ProcessingStatus.COMPLETED:
            return record

        return _record_failure_to_response(record, is_replay=False)

    @fastapi_app.get(
        "/api/metrics",
        tags=["Observability"],
        summary="Получение агрегированных технических метрик",
        description=(
            "Возвращает агрегированные счётчики текущего процесса и сохранённую "
            "статистику SQLite без текстов обращений и секретов."
        ),
        response_model=MetricsSnapshot,
        responses={
            status.HTTP_200_OK: {
                "model": MetricsSnapshot,
                "description": "Агрегированные метрики процесса и базы данных.",
            },
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "Локальное хранилище временно недоступно.",
            },
        },
    )
    async def get_metrics(
        service: TicketService = Depends(get_ticket_service),
    ) -> MetricsSnapshot:
        return await service.get_metrics()

    return fastapi_app


app = create_app()
