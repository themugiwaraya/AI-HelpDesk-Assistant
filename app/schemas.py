"""Pydantic v2 request, response, and domain schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Final, Literal
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

ANALYSIS_SCHEMA_VERSION: Final[str] = "1.0.0"


class Category(StrEnum):
    """Canonical IT HelpDesk ticket categories."""

    ACTIVE_DIRECTORY = "Active Directory"
    EMAIL_OUTLOOK = "Email / Outlook"
    NETWORK_VPN = "Network / VPN"
    MICROSOFT_365_TEAMS = "Microsoft 365 / Teams"
    IT_SERVICES = "IT Services"
    WORKSTATION = "Workstation"
    OTHER = "Other"


CATEGORY_DESCRIPTIONS_RU: dict[Category, str] = {
    Category.ACTIVE_DIRECTORY: "Учётные записи, пароли, блокировки, права доступа в домене",
    Category.EMAIL_OUTLOOK: "Корпоративная почта, клиент Outlook, отправка и получение писем",
    Category.NETWORK_VPN: "Сетевое подключение, Wi-Fi, VPN и удалённый доступ",
    Category.MICROSOFT_365_TEAMS: "Microsoft Teams, SharePoint, OneDrive и приложения Microsoft 365",
    Category.IT_SERVICES: "Корпоративные информационные системы, внутренние сервисы и порталы",
    Category.WORKSTATION: "Рабочее место, ПК/ноутбук, операционная система, периферия и локальное ПО",
    Category.OTHER: "Прочие ИТ-обращения, не относящиеся к перечисленным категориям",
}


class Priority(StrEnum):
    """Ticket priority levels."""

    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


PRIORITY_RULES_RU: dict[Priority, str] = {
    Priority.CRITICAL: "Массовая недоступность критичного сервиса или серьёзное влияние на работу компании.",
    Priority.HIGH: "Существенное нарушение работы пользователя или подразделения без приемлемого обходного пути.",
    Priority.MEDIUM: "Ограничение отдельной функции или работы одного пользователя при наличии обходного пути.",
    Priority.LOW: "Консультация, информационный запрос или незначительное влияние.",
}

PRIORITY_GUIDANCE_RU: str = (
    "Не считай отсутствие информации подтверждением отсутствия обходного пути."
)


class TicketType(StrEnum):
    """Canonical ITIL ticket types."""

    INCIDENT = "Incident"
    SERVICE_REQUEST = "Service Request"


TICKET_TYPE_DESCRIPTIONS_RU: dict[TicketType, str] = {
    TicketType.INCIDENT: "Нарушение ранее работавшего сервиса.",
    TicketType.SERVICE_REQUEST: "Консультация, запрос доступа, настройки или информации.",
}


class TicketStatus(StrEnum):
    """Business status of a newly created ticket."""

    NEW = "New"


class ProcessingStatus(StrEnum):
    """Technical asynchronous/pipeline processing status."""

    PENDING = "Pending"
    PROCESSING = "Processing"
    COMPLETED = "Completed"
    FAILED = "Failed"


# Demo assignment group mapping (not a real organizational structure).
ASSIGNMENT_GROUP_BY_CATEGORY: dict[Category | None, str] = {
    Category.ACTIVE_DIRECTORY: "Поддержка учётных записей",
    Category.EMAIL_OUTLOOK: "Поддержка электронной почты",
    Category.NETWORK_VPN: "Сетевая поддержка",
    Category.MICROSOFT_365_TEAMS: "Поддержка Microsoft 365",
    Category.IT_SERVICES: "Поддержка корпоративных систем",
    Category.WORKSTATION: "Поддержка рабочих мест",
    Category.OTHER: "Первая линия HelpDesk",
    None: "Первая линия HelpDesk",
}


def resolve_assignment_group(category: Category | None) -> str:
    """Deterministically resolve the demo assignment group for a ticket category."""
    return ASSIGNMENT_GROUP_BY_CATEGORY.get(category, "Первая линия HelpDesk")


def _is_meaningful_question(text: str) -> bool:
    """Return True if text is a meaningful clarifying question, not blank or punctuation."""
    stripped = text.strip()
    return len(stripped) >= 3 and sum(ch.isalnum() for ch in stripped) >= 2


class AnalyzeRequest(BaseModel):
    """Incoming request payload for analyzing a HelpDesk ticket description."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(
        ...,
        description="User issue description (3 to 4000 chars after trimming whitespace).",
    )
    idempotency_key: str | None = Field(
        default=None,
        description="Optional client-provided key for safe request deduplication.",
    )

    @field_validator("description", mode="before")
    @classmethod
    def _validate_description(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("description must be a string")
        stripped = value.strip()
        if len(stripped) < 3:
            raise ValueError(
                "description must contain at least 3 non-whitespace characters"
            )
        if len(stripped) > 4000:
            raise ValueError(
                "description must not exceed 4000 characters after trimming whitespace"
            )
        return stripped

    @field_validator("idempotency_key", mode="before")
    @classmethod
    def _validate_idempotency_key(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("idempotency_key must be a string or null")
        stripped = value.strip()
        if not stripped:
            return None
        if len(stripped) > 256:
            raise ValueError("idempotency_key must not exceed 256 characters")
        return stripped


class AIAnalysis(BaseModel):
    """Structured LLM analysis schema with strict Enum and clarification invariants."""

    model_config = ConfigDict(extra="forbid")

    category: Category | None = Field(
        ...,
        description="Canonical ticket category or null when insufficient information.",
    )
    type: TicketType | None = Field(
        ...,
        description="Ticket type (Incident or Service Request) or null when unclear.",
    )
    priority: Priority | None = Field(
        ...,
        description="Ticket priority level or null when insufficient information.",
    )
    recommendations: list[str] = Field(
        default_factory=list,
        description="Safe first-line troubleshooting or user recommendations.",
    )
    reasoning: str = Field(
        ...,
        description="Brief justification for the chosen category.",
    )
    priority_reason: str = Field(
        ...,
        description="Brief justification for the chosen priority.",
    )
    needs_clarification: bool = Field(
        ...,
        description="Whether additional clarification from the user is needed.",
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="Clarifying questions for the user when needs_clarification is True.",
    )

    @field_validator("reasoning", "priority_reason", mode="before")
    @classmethod
    def _validate_non_empty_reason(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("Reason field must be a string")
        stripped = value.strip()
        if not stripped:
            raise ValueError("Reason field cannot be empty")
        return stripped

    @field_validator("recommendations", "clarifying_questions", mode="after")
    @classmethod
    def _clean_string_items(cls, items: list[str]) -> list[str]:
        return [item.strip() for item in items if item.strip()]

    @model_validator(mode="after")
    def _validate_clarification_invariants(self) -> AIAnalysis:
        if self.category is None or self.type is None or self.priority is None:
            if not self.needs_clarification:
                raise ValueError(
                    "needs_clarification must be True when category, type, or priority is null"
                )

        if self.needs_clarification:
            meaningful_questions = [
                question
                for question in self.clarifying_questions
                if _is_meaningful_question(question)
            ]
            if not meaningful_questions:
                raise ValueError(
                    "At least one meaningful clarifying question is required when needs_clarification is True"
                )

        return self


class TicketResult(AIAnalysis):
    """Final HelpDesk ticket card combining AIAnalysis with backend-owned fields."""

    ticket_id: UUID = Field(
        default_factory=uuid4,
        description="Backend-generated UUID for the ticket.",
    )
    assignment_group: str = Field(
        default="",
        description="Deterministically mapped support group based on category.",
    )
    status: TicketStatus = Field(
        default=TicketStatus.NEW,
        description="Initial business status of the ticket (always New).",
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC creation timestamp.",
    )

    @field_validator("created_at", mode="after")
    @classmethod
    def _ensure_utc_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise ValueError("created_at must be a timezone-aware UTC datetime")
        return value.astimezone(timezone.utc)

    @model_validator(mode="after")
    def _enforce_assignment_group(self) -> TicketResult:
        expected_group = resolve_assignment_group(self.category)
        provided_group = self.assignment_group.strip()
        if not provided_group:
            self.assignment_group = expected_group
        elif provided_group != expected_group:
            raise ValueError(
                f"assignment_group must be '{expected_group}' for category '{self.category}'"
            )
        else:
            self.assignment_group = provided_group
        return self

    @classmethod
    def from_analysis(
        cls,
        analysis: AIAnalysis,
        *,
        ticket_id: UUID | None = None,
        created_at: datetime | None = None,
    ) -> TicketResult:
        """Create a TicketResult from validated AIAnalysis with backend-controlled metadata."""
        return cls(
            **analysis.model_dump(),
            ticket_id=ticket_id or uuid4(),
            assignment_group=resolve_assignment_group(analysis.category),
            status=TicketStatus.NEW,
            created_at=created_at or datetime.now(timezone.utc),
        )


class TicketRecord(BaseModel):
    """Persisted ticket lifecycle record combining storage state with optional TicketResult."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: UUID
    description: str
    processing_status: ProcessingStatus
    result: TicketResult | None = None
    idempotency_key: str | None = None
    error_code: str | None = None
    created_at: datetime
    updated_at: datetime
    cache_hit: bool = False
    status_message: str | None = None

    @field_validator("created_at", "updated_at", mode="after")
    @classmethod
    def _ensure_utc_datetimes(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise ValueError("timestamps must be timezone-aware UTC datetimes")
        return value.astimezone(timezone.utc)


class TicketListResponse(BaseModel):
    """Paginated response model for ticket history queries."""

    model_config = ConfigDict(extra="forbid")

    items: list[TicketRecord] = Field(
        default_factory=list,
        description="Tickets on the current page ordered from newest to oldest.",
    )
    total: int = Field(
        ...,
        ge=0,
        description="Total number of tickets matching the applied filters.",
    )
    limit: int = Field(
        ...,
        ge=1,
        le=100,
        description="Maximum number of items per page.",
    )
    offset: int = Field(
        ...,
        ge=0,
        description="Pagination offset from the start of the matching result set.",
    )


class TicketStats(BaseModel):
    """Compact ticket processing summary computed directly from SQLite."""

    model_config = ConfigDict(extra="forbid")

    total_tickets: int = Field(default=0, ge=0)
    completed_tickets: int = Field(default=0, ge=0)
    pending_tickets: int = Field(default=0, ge=0)
    processing_tickets: int = Field(default=0, ge=0)
    failed_tickets: int = Field(default=0, ge=0)

    @property
    def awaiting_tickets(self) -> int:
        """Tickets currently awaiting or undergoing processing (Pending + Processing)."""
        return self.pending_tickets + self.processing_tickets


class HealthResponse(BaseModel):
    """Sanitized service health status without secrets or paid LLM checks."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"] = Field(
        ...,
        description="Overall application health status.",
    )
    storage_available: bool = Field(
        ...,
        description="Whether local SQLite storage responded to a lightweight check.",
    )
    llm_configured: bool = Field(
        ...,
        description="Whether a Gemini API key is configured (without exposing the key).",
    )
    llm_model: str = Field(
        ...,
        description="Configured Gemini model identifier.",
    )


class ValidationErrorItem(BaseModel):
    """Sanitized validation error entry for 400/422 responses."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(..., description="Location of the invalid input field.")
    message: str = Field(..., description="Human-readable validation message.")
    type: str = Field(..., description="Machine-readable validation error type.")


class ErrorResponse(BaseModel):
    """Unified API error response without internal tracebacks or secrets."""

    model_config = ConfigDict(extra="forbid")

    error_code: str = Field(..., description="Stable machine-readable error code.")
    message: str = Field(..., description="Safe human-readable error message.")
    ticket_id: UUID | None = Field(
        default=None,
        description="UUID of the persisted ticket if one was created before the error.",
    )
    processing_status: ProcessingStatus | None = Field(
        default=None,
        description="Current processing status of the persisted ticket if applicable.",
    )
    details: list[ValidationErrorItem] | None = Field(
        default=None,
        description="Optional sanitized field validation details.",
    )
