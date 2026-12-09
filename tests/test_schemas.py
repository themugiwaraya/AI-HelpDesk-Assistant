"""Tests for Pydantic schemas and HelpDesk business rules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.schemas import (
    AIAnalysis,
    AnalyzeRequest,
    Category,
    Priority,
    ProcessingStatus,
    TicketResult,
    TicketStatus,
    TicketType,
    resolve_assignment_group,
)


def _valid_analysis_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "category": Category.NETWORK_VPN,
        "type": TicketType.INCIDENT,
        "priority": Priority.HIGH,
        "recommendations": [
            "Проверьте подключение к интернету.",
            "Переподключитесь к корпоративному VPN-клиенту.",
        ],
        "reasoning": "Пользователь сообщает об ошибке подключения к корпоративному VPN.",
        "priority_reason": "Удалённая работа заблокирована, обходной путь не указан.",
        "needs_clarification": False,
        "clarifying_questions": [],
    }
    payload.update(overrides)
    return payload


def test_valid_ticket_card() -> None:
    """Valid AIAnalysis produces a valid TicketResult with backend-owned fields."""
    analysis = AIAnalysis(**_valid_analysis_payload())
    ticket = TicketResult.from_analysis(analysis)

    assert isinstance(ticket.ticket_id, UUID)
    assert ticket.category == Category.NETWORK_VPN
    assert ticket.type == TicketType.INCIDENT
    assert ticket.priority == Priority.HIGH
    assert ticket.assignment_group == "Сетевая поддержка"
    assert ticket.status == TicketStatus.NEW
    assert ticket.status == "New"
    assert ticket.created_at.tzinfo == timezone.utc
    assert ticket.needs_clarification is False
    assert ticket.clarifying_questions == []


def test_ticket_result_converts_aware_datetime_to_utc() -> None:
    """Non-UTC timezone-aware datetimes are normalized to UTC."""
    tz_plus_5 = timezone(timedelta(hours=5))
    dt = datetime(2026, 12, 9, 15, 0, tzinfo=tz_plus_5)
    ticket = TicketResult(**_valid_analysis_payload(created_at=dt))

    assert ticket.created_at.tzinfo == timezone.utc
    assert ticket.created_at.hour == 10


def test_ticket_result_rejects_naive_datetime() -> None:
    """Naive datetimes without timezone info are rejected."""
    with pytest.raises(ValidationError):
        TicketResult(**_valid_analysis_payload(created_at=datetime(2026, 12, 9, 12, 0)))


def test_invalid_category_rejected() -> None:
    """Unknown Category enum values must fail validation."""
    with pytest.raises(ValidationError):
        AIAnalysis(**_valid_analysis_payload(category="Hardware"))

    with pytest.raises(ValidationError):
        TicketResult(**_valid_analysis_payload(category="Unknown Category"))


def test_invalid_priority_rejected() -> None:
    """Unknown Priority enum values must fail validation."""
    with pytest.raises(ValidationError):
        AIAnalysis(**_valid_analysis_payload(priority="Urgent"))

    with pytest.raises(ValidationError):
        TicketResult(**_valid_analysis_payload(priority="P0"))


def test_invalid_ticket_type_and_extra_fields_rejected() -> None:
    """Unknown TicketType values and extra fields (including backend fields on AIAnalysis) fail."""
    with pytest.raises(ValidationError):
        AIAnalysis(**_valid_analysis_payload(type="Question"))

    with pytest.raises(ValidationError):
        AIAnalysis(**_valid_analysis_payload(extra_field="unexpected"))

    with pytest.raises(ValidationError):
        AIAnalysis(**_valid_analysis_payload(assignment_group="Сетевая поддержка"))

    with pytest.raises(ValidationError):
        AIAnalysis(**_valid_analysis_payload(status="New"))


@pytest.mark.parametrize(
    "bad_description",
    [
        "",
        "   ",
        "\t\n  ",
        "ab",
        "  a  ",
    ],
)
def test_analyze_request_rejects_empty_or_too_short_text(bad_description: str) -> None:
    """Empty, whitespace-only, and under-3-char descriptions are rejected."""
    with pytest.raises(ValidationError):
        AnalyzeRequest(description=bad_description)


def test_analyze_request_rejects_too_long_text() -> None:
    """Descriptions longer than 4000 chars after stripping are rejected."""
    with pytest.raises(ValidationError):
        AnalyzeRequest(description="x" * 4001)


def test_analyze_request_trims_whitespace_at_bounds() -> None:
    """Descriptions within 3..4000 chars after trimming are accepted and stripped."""
    req_min = AnalyzeRequest(description="  abc  ", idempotency_key="  req-123  ")
    assert req_min.description == "abc"
    assert req_min.idempotency_key == "req-123"

    req_max = AnalyzeRequest(description=f"  {'a' * 4000}  ", idempotency_key="   ")
    assert len(req_max.description) == 4000
    assert req_max.idempotency_key is None


def test_unknown_category_with_clarifying_questions_valid() -> None:
    """Null category/type/priority is allowed when needs_clarification=True with questions."""
    analysis = AIAnalysis(
        **_valid_analysis_payload(
            category=None,
            type=None,
            priority=None,
            reasoning="Недостаточно информации для определения категории сервиса.",
            priority_reason="Недостаточно данных о масштабе влияния и наличии обходного пути.",
            needs_clarification=True,
            clarifying_questions=["Какой именно сервис или программа не работает?"],
        )
    )
    ticket = TicketResult.from_analysis(analysis)

    assert ticket.category is None
    assert ticket.type is None
    assert ticket.priority is None
    assert ticket.needs_clarification is True
    assert ticket.assignment_group == "Первая линия HelpDesk"


@pytest.mark.parametrize(
    "null_override",
    [
        {"category": None},
        {"type": None},
        {"priority": None},
    ],
)
def test_unknown_classification_requires_needs_clarification_true(
    null_override: dict[str, object],
) -> None:
    """If category, type, or priority is null, needs_clarification=False is rejected."""
    with pytest.raises(ValidationError):
        AIAnalysis(
            **_valid_analysis_payload(
                needs_clarification=False,
                clarifying_questions=[],
                **null_override,
            )
        )


@pytest.mark.parametrize(
    "bad_questions",
    [
        [],
        [""],
        ["   ", "\t"],
        ["?"],
        ["..."],
        ["a"],
    ],
)
def test_missing_or_empty_questions_when_needs_clarification_true_rejected(
    bad_questions: list[str],
) -> None:
    """needs_clarification=True requires at least one meaningful clarifying question."""
    with pytest.raises(ValidationError):
        AIAnalysis(
            **_valid_analysis_payload(
                needs_clarification=True,
                clarifying_questions=bad_questions,
            )
        )


@pytest.mark.parametrize(
    ("category", "expected_group"),
    [
        (Category.ACTIVE_DIRECTORY, "Поддержка учётных записей"),
        (Category.EMAIL_OUTLOOK, "Поддержка электронной почты"),
        (Category.NETWORK_VPN, "Сетевая поддержка"),
        (Category.MICROSOFT_365_TEAMS, "Поддержка Microsoft 365"),
        (Category.IT_SERVICES, "Поддержка корпоративных систем"),
        (Category.WORKSTATION, "Поддержка рабочих мест"),
        (Category.OTHER, "Первая линия HelpDesk"),
        (None, "Первая линия HelpDesk"),
    ],
)
def test_deterministic_routing_by_category(
    category: Category | None,
    expected_group: str,
) -> None:
    """Each category deterministically routes to its expected demo assignment group."""
    assert resolve_assignment_group(category) == expected_group

    needs_clarification = category is None
    questions = ["Уточните, с каким сервисом возникла проблема?"] if needs_clarification else []

    analysis = AIAnalysis(
        **_valid_analysis_payload(
            category=category,
            needs_clarification=needs_clarification,
            clarifying_questions=questions,
        )
    )
    ticket = TicketResult.from_analysis(analysis)
    assert ticket.assignment_group == expected_group


def test_ticket_result_rejects_mismatched_assignment_group() -> None:
    """Manually overriding assignment_group with a mismatched group fails validation."""
    with pytest.raises(ValidationError):
        TicketResult(
            **_valid_analysis_payload(
                category=Category.ACTIVE_DIRECTORY,
                assignment_group="Сетевая поддержка",
            )
        )


def test_processing_status_separate_from_ticket_status() -> None:
    """ProcessingStatus and TicketStatus contain their distinct canonical values."""
    assert [status.value for status in ProcessingStatus] == [
        "Pending",
        "Processing",
        "Completed",
        "Failed",
    ]
    assert [status.value for status in TicketStatus] == ["New"]
