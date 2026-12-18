"""Unit tests for evaluation test cases, metric calculation, and incremental saving."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import errors as genai_errors
from google.genai import types

from app.config import Settings
from app.schemas import Category, Priority, TicketType
from app.services.ai_service import AIService
from evaluation.run_evaluation import (
    DEFAULT_TEST_CASES_PATH,
    compute_metrics,
    load_test_cases,
    run_evaluation,
)


def _make_settings() -> Settings:
    return Settings(
        gemini_api_key="AIzaSyEvalUnitTestKey123",
        gemini_model="gemini-2.5-flash",
        llm_timeout_seconds=2.0,
        llm_max_retries=0,
        llm_max_concurrency=2,
        llm_requests_per_minute=120,
    )


def _valid_json(
    *,
    category: str | None = Category.EMAIL_OUTLOOK.value,
    ticket_type: str | None = TicketType.INCIDENT.value,
    priority: str | None = Priority.MEDIUM.value,
    needs_clarification: bool = False,
) -> str:
    return json.dumps(
        {
            "category": category,
            "type": ticket_type,
            "priority": priority,
            "recommendations": [] if needs_clarification else ["Перезапустите клиент."],
            "reasoning": "Обоснование категории по симптомам обращения.",
            "priority_reason": "Обоснование приоритета по масштабу и влиянию.",
            "needs_clarification": needs_clarification,
            "clarifying_questions": ["Уточните детали проблемы."] if needs_clarification else [],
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


def _make_mock_service(handler: Any) -> tuple[AIService, _MockModels]:
    models = _MockModels(handler)
    client = SimpleNamespace(aio=SimpleNamespace(models=models))
    service = AIService(settings=_make_settings(), client=client)
    return service, models


def test_test_cases_json_contains_exact_five_mandatory_and_ten_additional() -> None:
    """Verify mandatory texts and required additional scenarios exist in test_cases.json."""
    mandatory = load_test_cases(DEFAULT_TEST_CASES_PATH, suite="mandatory")
    additional = load_test_cases(DEFAULT_TEST_CASES_PATH, suite="additional")

    assert len(mandatory) == 5
    assert [c["description"] for c in mandatory] == [
        "Не могу войти в корпоративную почту Outlook.",
        "Не работает подключение к VPN.",
        "Не могу войти в Windows: система сообщает, что учётная запись заблокирована.",
        "Не открывается Microsoft Teams, невозможно подключиться к собранию.",
        "У всего отдела отсутствует доступ к корпоративной системе.",
    ]
    assert [c["expected_category"] for c in mandatory] == [
        "Email / Outlook",
        "Network / VPN",
        "Active Directory",
        "Microsoft 365 / Teams",
        "IT Services",
    ]
    assert len(additional) == 10
    assert any(c["description"] == "Помогите, ничего не работает" for c in additional)
    teams_case = next(c for c in additional if c["id"] == "additional_10")
    assert teams_case["expected_category"] == "Microsoft 365 / Teams"
    assert teams_case["expect_needs_clarification"] is True
    assert "браузер" in teams_case["required_clarification_keywords"]
    assert "предварительн" in teams_case["required_priority_reason_keywords"]


def test_compute_metrics_does_not_count_errors_as_success() -> None:
    """Errors must lower success_rate, json_validation_rate, and mandatory accuracy."""
    records = [
        {
            "suite": "mandatory",
            "json_valid": True,
            "category_match": True,
            "latency_ms": 500.0,
            "error_type": None,
        },
        {
            "suite": "mandatory",
            "json_valid": False,
            "category_match": None,
            "latency_ms": 200.0,
            "error_type": "LLM_RATE_LIMIT",
        },
        {
            "suite": "additional",
            "json_valid": True,
            "category_match": False,
            "latency_ms": 700.0,
            "error_type": None,
        },
    ]
    metrics = compute_metrics(records)
    assert metrics["total_cases"] == 3
    assert metrics["successful_cases"] == 2
    assert metrics["error_count"] == 1
    assert metrics["json_validation_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert metrics["success_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert metrics["mandatory_classification_accuracy"] == pytest.approx(0.5, abs=1e-4)
    assert metrics["avg_latency_ms"] == 600.0


async def test_run_evaluation_saves_partial_results_on_quota_error_without_faking_expected(
    tmp_path: Path,
) -> None:
    """Partial API failure preserves real results and leaves actual_category None on error."""
    out_path = tmp_path / "results.json"

    def handler(attempt: int, *_args: Any) -> SimpleNamespace:
        if attempt == 1:
            return SimpleNamespace(
                text=_valid_json(category=Category.WORKSTATION.value),  # deliberate mismatch
                candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
            )
        if attempt == 2:
            payload = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota"}}
            raise genai_errors.ClientError(429, payload, httpx.Response(429))
        raise AssertionError("Should stop on quota error")

    service, models = _make_mock_service(handler)
    payload = await run_evaluation(
        suite="mandatory",
        results_path=out_path,
        delay_seconds=0.0,
        stop_on_quota_error=True,
        settings=_make_settings(),
        ai_service=service,
    )

    assert len(models.calls) == 2
    assert out_path.is_file()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["metadata"]["interrupted"] is True
    assert saved["metadata"]["cache_used"] is False
    assert len(saved["results"]) == 2

    # First case mismatched: actual_category must NOT be replaced with expected_category.
    first = saved["results"][0]
    assert first["expected_category"] == "Email / Outlook"
    assert first["actual_category"] == "Workstation"
    assert first["category_match"] is False
    assert first["status"] == "mismatch"

    # Second case errored: actual_category stays None, error recorded.
    second = saved["results"][1]
    assert second["error_type"] == "LLM_RATE_LIMIT"
    assert second["json_valid"] is False
    assert second["actual_category"] is None
    assert payload["metrics"]["error_count"] == 1
    assert payload["metrics"]["mandatory_classification_accuracy"] == 0.0


async def test_run_evaluation_teams_unknown_web_version_checks_browser_and_preliminary_priority(
    tmp_path: Path,
) -> None:
    """Teams evaluation case with unknown web availability passes only when clarifying browser and noting preliminary priority."""
    teams_case_path = tmp_path / "teams_case.json"
    all_cases = load_test_cases(DEFAULT_TEST_CASES_PATH, suite="all")
    teams_case = [c for c in all_cases if c["id"] == "additional_10"]
    teams_case_path.write_text(json.dumps(teams_case, ensure_ascii=False), encoding="utf-8")

    # 1. Compliant response: asks about browser access and marks priority as preliminary.
    good_json = json.dumps(
        {
            "category": Category.MICROSOFT_365_TEAMS.value,
            "type": TicketType.INCIDENT.value,
            "priority": Priority.MEDIUM.value,
            "recommendations": [
                "Попробуйте открыть веб-версию Microsoft Teams в браузере и подключиться к собранию.",
                "Перезапустите клиент Microsoft Teams.",
            ],
            "reasoning": "Не запускается десктопное приложение Microsoft Teams.",
            "priority_reason": "Приоритет предварительный: доступность веб-версии в браузере не уточнена.",
            "needs_clarification": True,
            "clarifying_questions": [
                "Можете ли вы подключиться к собранию через браузер?"
            ],
        },
        ensure_ascii=False,
    )
    good_service, _ = _make_mock_service(
        lambda *_args: SimpleNamespace(
            text=good_json,
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    good_payload = await run_evaluation(
        test_cases_path=teams_case_path,
        results_path=tmp_path / "good_results.json",
        settings=_make_settings(),
        ai_service=good_service,
    )
    good_rec = good_payload["results"][0]
    assert good_rec["status"] == "passed"
    assert good_rec["clarification_match"] is True
    assert good_rec["clarification_keywords_match"] is True
    assert good_rec["preliminary_priority_match"] is True

    # 2. Non-compliant response: sets High without browser clarification or preliminary note.
    bad_json = json.dumps(
        {
            "category": Category.MICROSOFT_365_TEAMS.value,
            "type": TicketType.INCIDENT.value,
            "priority": Priority.HIGH.value,
            "recommendations": ["Перезапустите Microsoft Teams."],
            "reasoning": "Не открывается Microsoft Teams.",
            "priority_reason": "Пользователь не может подключиться к собранию.",
            "needs_clarification": False,
            "clarifying_questions": [],
        },
        ensure_ascii=False,
    )
    bad_service, _ = _make_mock_service(
        lambda *_args: SimpleNamespace(
            text=bad_json,
            candidates=[SimpleNamespace(finish_reason=types.FinishReason.STOP)],
        )
    )
    bad_payload = await run_evaluation(
        test_cases_path=teams_case_path,
        results_path=tmp_path / "bad_results.json",
        settings=_make_settings(),
        ai_service=bad_service,
    )
    bad_rec = bad_payload["results"][0]
    assert bad_rec["status"] == "mismatch"
    assert bad_rec["clarification_match"] is False
    assert bad_rec["clarification_keywords_match"] is False
    assert bad_rec["preliminary_priority_match"] is False
