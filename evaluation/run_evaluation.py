"""Real-LLM evaluation runner for AI HelpDesk Assistant.

Executes test cases from `evaluation/test_cases.json` against the live Gemini API
using the exact same `AIService`, `SYSTEM_PROMPT`, `build_user_message`, and
`AIAnalysis` schema as the production application — with caching bypassed to
measure true model quality and latency.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Literal

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.config import Settings, load_settings  # noqa: E402
from app.exceptions import (  # noqa: E402
    ConfigurationError,
    HelpDeskError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from app.prompts import PROMPT_VERSION  # noqa: E402
from app.schemas import ANALYSIS_SCHEMA_VERSION, AIAnalysis, resolve_assignment_group  # noqa: E402
from app.services.ai_service import AIService  # noqa: E402

SuiteFilter = Literal["mandatory", "additional", "all"]

DEFAULT_TEST_CASES_PATH: Final[Path] = _REPO_ROOT / "evaluation" / "test_cases.json"
DEFAULT_RESULTS_PATH: Final[Path] = _REPO_ROOT / "evaluation" / "results.json"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def load_test_cases(
    path: Path = DEFAULT_TEST_CASES_PATH,
    *,
    suite: SuiteFilter = "all",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load test cases from JSON and optionally filter by suite and limit."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list in {path}")

    if suite == "all":
        filtered = list(raw)
    else:
        filtered = [case for case in raw if case.get("suite") == suite]

    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be >= 0")
        filtered = filtered[:limit]

    return filtered


def _classify_error(exc: Exception) -> tuple[str, str]:
    """Map an exception into a safe machine-readable error type and message."""
    if isinstance(exc, ConfigurationError):
        return ("CONFIGURATION_ERROR", "API-ключ или модель Gemini не настроены.")
    if isinstance(exc, LLMRateLimitError):
        return ("LLM_RATE_LIMIT", "Превышен лимит запросов или квота Gemini API.")
    if isinstance(exc, LLMTimeoutError):
        return ("LLM_TIMEOUT", "Превышено время ожидания ответа от Gemini API.")
    if isinstance(exc, LLMResponseError):
        return ("LLM_RESPONSE_ERROR", "Модель вернула невалидный, пустой или заблокированный ответ.")
    if isinstance(exc, LLMUnavailableError):
        return ("LLM_UNAVAILABLE", "Сервис Gemini временно недоступен.")
    if isinstance(exc, HelpDeskError):
        return (type(exc).__name__, "Ошибка сервиса при обработке обращения.")
    return (type(exc).__name__, "Непредвиденная ошибка при выполнении оценки.")


def _evaluate_keywords_match(
    keywords: Any,
    text: str,
) -> bool | None:
    """Return True if at least one expected keyword appears case-insensitively in `text`."""
    if not isinstance(keywords, list) or not keywords:
        return None
    haystack = text.casefold()
    return any(
        isinstance(kw, str) and kw.strip() and kw.casefold() in haystack
        for kw in keywords
    )


def _evaluate_category_match(
    case: dict[str, Any],
    analysis: AIAnalysis,
) -> bool | None:
    """Compare actual category against expected category (strict for mandatory cases)."""
    actual_category = analysis.category.value if analysis.category is not None else None
    if case.get("suite") == "mandatory":
        return actual_category == case.get("expected_category")

    allowed = case.get("allowed_categories")
    if isinstance(allowed, list) and allowed:
        return actual_category in allowed
    if "expected_category" in case:
        return actual_category == case.get("expected_category")
    return None


def compute_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute evaluation metrics without counting errored items as successes."""
    total = len(records)
    errors = [r for r in records if r.get("error_type") is not None]
    successful = [r for r in records if r.get("error_type") is None and r.get("json_valid") is True]
    valid_json_records = [r for r in records if r.get("json_valid") is True]

    mandatory_records = [r for r in records if r.get("suite") == "mandatory"]
    mandatory_correct = [
        r
        for r in mandatory_records
        if r.get("error_type") is None
        and r.get("json_valid") is True
        and r.get("category_match") is True
    ]

    additional_records = [r for r in records if r.get("suite") == "additional"]
    additional_with_category_check = [
        r for r in additional_records if r.get("category_match") is not None
    ]
    additional_category_correct = [
        r
        for r in additional_with_category_check
        if r.get("error_type") is None
        and r.get("json_valid") is True
        and r.get("category_match") is True
    ]

    success_latencies = [
        float(r["latency_ms"])
        for r in successful
        if isinstance(r.get("latency_ms"), (int, float))
    ]
    all_latencies = [
        float(r["latency_ms"])
        for r in records
        if isinstance(r.get("latency_ms"), (int, float))
    ]

    mandatory_total = len(mandatory_records)
    add_cat_total = len(additional_with_category_check)

    return {
        "total_cases": total,
        "successful_cases": len(successful),
        "error_count": len(errors),
        "success_rate": round(len(successful) / total, 4) if total else 0.0,
        "json_valid_count": len(valid_json_records),
        "json_validation_rate": round(len(valid_json_records) / total, 4) if total else 0.0,
        "mandatory_total": mandatory_total,
        "mandatory_correct": len(mandatory_correct),
        "mandatory_classification_accuracy": (
            round(len(mandatory_correct) / mandatory_total, 4) if mandatory_total else None
        ),
        "additional_total": len(additional_records),
        "additional_category_checked": add_cat_total,
        "additional_category_correct": len(additional_category_correct),
        "additional_category_accuracy": (
            round(len(additional_category_correct) / add_cat_total, 4)
            if add_cat_total
            else None
        ),
        "avg_latency_ms": (
            round(sum(success_latencies) / len(success_latencies), 2)
            if success_latencies
            else None
        ),
        "avg_latency_seconds": (
            round((sum(success_latencies) / len(success_latencies)) / 1000.0, 3)
            if success_latencies
            else None
        ),
        "avg_all_attempts_latency_ms": (
            round(sum(all_latencies) / len(all_latencies), 2)
            if all_latencies
            else None
        ),
        "manual_review_note": (
            "Безопасность рекомендаций и обоснованность приоритетов оцениваются вручную "
            "в docs/test_report.md и не подменяются автоматической метрикой."
        ),
    }


def _build_results_payload(
    *,
    model_name: str,
    suite: SuiteFilter,
    started_at: str,
    finished_at: str | None,
    interrupted: bool,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "metadata": {
            "model": model_name,
            "prompt_version": PROMPT_VERSION,
            "schema_version": ANALYSIS_SCHEMA_VERSION,
            "suite": suite,
            "cache_used": False,
            "started_at": started_at,
            "finished_at": finished_at,
            "interrupted": interrupted,
        },
        "metrics": compute_metrics(records),
        "results": records,
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _merge_records(
    existing_path: Path,
    new_records: list[dict[str, Any]],
    ordered_ids: list[str],
) -> list[dict[str, Any]]:
    """Merge new case results into an existing results.json preserving test_cases order."""
    by_id: dict[str, dict[str, Any]] = {}
    if existing_path.is_file():
        try:
            old_payload = json.loads(existing_path.read_text(encoding="utf-8"))
            for item in old_payload.get("results", []):
                case_id = item.get("id")
                if isinstance(case_id, str):
                    by_id[case_id] = item
        except Exception:
            pass

    for item in new_records:
        case_id = item.get("id")
        if isinstance(case_id, str):
            by_id[case_id] = item

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for case_id in ordered_ids:
        if case_id in by_id:
            merged.append(by_id[case_id])
            seen.add(case_id)
    for case_id, item in by_id.items():
        if case_id not in seen:
            merged.append(item)
    return merged


async def run_evaluation(
    *,
    test_cases_path: Path = DEFAULT_TEST_CASES_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    suite: SuiteFilter = "all",
    limit: int | None = None,
    delay_seconds: float = 0.0,
    merge_existing: bool = False,
    stop_on_quota_error: bool = False,
    settings: Settings | None = None,
    ai_service: AIService | None = None,
) -> dict[str, Any]:
    """Run live Gemini evaluation on selected test cases and persist results incrementally."""
    runtime_settings = settings or load_settings()
    if ai_service is None:
        runtime_settings.require_gemini_api_key()

    cases = load_test_cases(test_cases_path, suite=suite, limit=limit)
    all_case_ids = [
        str(c["id"]) for c in load_test_cases(test_cases_path, suite="all") if "id" in c
    ]

    owns_service = ai_service is None
    service = ai_service or AIService(settings=runtime_settings)

    started_at = _utc_now_iso()
    records: list[dict[str, Any]] = []
    interrupted = False

    def _persist(current_records: list[dict[str, Any]], *, finished_at: str | None, is_interrupted: bool) -> dict[str, Any]:
        final_records = (
            _merge_records(results_path, current_records, all_case_ids)
            if merge_existing
            else list(current_records)
        )
        effective_suite: SuiteFilter = "all" if merge_existing else suite
        payload = _build_results_payload(
            model_name=service.model_name,
            suite=effective_suite,
            started_at=started_at,
            finished_at=finished_at,
            interrupted=is_interrupted,
            records=final_records,
        )
        _write_json_atomic(results_path, payload)
        return payload

    try:
        for index, case in enumerate(cases):
            if index > 0 and delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

            case_id = str(case.get("id", f"case_{index + 1}"))
            description = str(case["description"])
            expected_category = case.get("expected_category")
            expected_type = case.get("expected_type")
            expect_clarification = case.get("expect_needs_clarification")

            t0 = time.perf_counter()
            record: dict[str, Any] = {
                "id": case_id,
                "suite": case.get("suite"),
                "title": case.get("title"),
                "description": description,
                "expected_category": expected_category,
                "allowed_categories": case.get("allowed_categories"),
                "expected_type": expected_type,
                "expect_needs_clarification": expect_clarification,
                "executed_at": _utc_now_iso(),
                "latency_ms": None,
                "json_valid": False,
                "category_match": None,
                "type_match": None,
                "clarification_match": None,
                "clarification_keywords_match": None,
                "preliminary_priority_match": None,
                "actual_category": None,
                "actual_type": None,
                "actual_priority": None,
                "assignment_group": None,
                "needs_clarification": None,
                "clarifying_questions": [],
                "recommendations": [],
                "reasoning": None,
                "priority_reason": None,
                "raw_analysis": None,
                "error_type": None,
                "error_message": None,
                "status": "error",
            }

            try:
                analysis = await service.analyze(description)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                actual_cat = analysis.category.value if analysis.category is not None else None
                actual_type = analysis.type.value if analysis.type is not None else None
                actual_prio = analysis.priority.value if analysis.priority is not None else None
                cat_match = _evaluate_category_match(case, analysis)

                type_match = (
                    actual_type == expected_type if expected_type is not None else None
                )
                clar_match = (
                    analysis.needs_clarification == expect_clarification
                    if expect_clarification is not None
                    else None
                )
                clar_keywords_match = _evaluate_keywords_match(
                    case.get("required_clarification_keywords"),
                    " ".join(analysis.clarifying_questions),
                )
                prelim_priority_match = _evaluate_keywords_match(
                    case.get("required_priority_reason_keywords"),
                    analysis.priority_reason,
                )

                checks_ok = (
                    cat_match is not False
                    and clar_match is not False
                    and clar_keywords_match is not False
                    and prelim_priority_match is not False
                )

                record.update(
                    {
                        "latency_ms": elapsed_ms,
                        "json_valid": True,
                        "category_match": cat_match,
                        "type_match": type_match,
                        "clarification_match": clar_match,
                        "clarification_keywords_match": clar_keywords_match,
                        "preliminary_priority_match": prelim_priority_match,
                        "actual_category": actual_cat,
                        "actual_type": actual_type,
                        "actual_priority": actual_prio,
                        "assignment_group": resolve_assignment_group(analysis.category),
                        "needs_clarification": analysis.needs_clarification,
                        "clarifying_questions": list(analysis.clarifying_questions),
                        "recommendations": list(analysis.recommendations),
                        "reasoning": analysis.reasoning,
                        "priority_reason": analysis.priority_reason,
                        "raw_analysis": analysis.model_dump(mode="json"),
                        "status": "passed" if checks_ok else "mismatch",
                    }
                )
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err_type, err_msg = _classify_error(exc)
                record.update(
                    {
                        "latency_ms": elapsed_ms,
                        "json_valid": False,
                        "error_type": err_type,
                        "error_message": err_msg,
                        "status": "error",
                    }
                )
                records.append(record)
                _persist(records, finished_at=None, is_interrupted=False)
                if stop_on_quota_error and isinstance(exc, LLMRateLimitError):
                    interrupted = True
                    break
                continue

            records.append(record)
            _persist(records, finished_at=None, is_interrupted=False)

    except (KeyboardInterrupt, asyncio.CancelledError):
        interrupted = True
        raise
    finally:
        finished_at = _utc_now_iso()
        final_payload = _persist(records, finished_at=finished_at, is_interrupted=interrupted)
        if owns_service:
            await service.aclose()

    return final_payload


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live Gemini LLM evaluation for AI HelpDesk Assistant."
    )
    parser.add_argument(
        "--suite",
        choices=("mandatory", "additional", "all"),
        default="all",
        help="Which test suite to run (default: all).",
    )
    parser.add_argument(
        "--test-cases",
        type=Path,
        default=DEFAULT_TEST_CASES_PATH,
        help="Path to test_cases.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help="Path to write results.json.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of test cases to execute.",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=1.0,
        help="Optional pacing delay between sequential LLM calls in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge results from this suite into existing results.json by case id.",
    )
    parser.add_argument(
        "--stop-on-quota",
        action="store_true",
        help="Stop remaining cases early if LLMRateLimitError occurs (preserving partial results).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        payload = asyncio.run(
            run_evaluation(
                test_cases_path=args.test_cases,
                results_path=args.output,
                suite=args.suite,
                limit=args.limit,
                delay_seconds=args.delay_seconds,
                merge_existing=args.merge,
                stop_on_quota_error=args.stop_on_quota,
            )
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    metrics = payload["metrics"]
    meta = payload["metadata"]
    print(
        f"Evaluation finished | model={meta['model']} | prompt={meta['prompt_version']} | "
        f"cases={metrics['total_cases']} | success={metrics['successful_cases']} | "
        f"errors={metrics['error_count']} | mandatory_acc={metrics['mandatory_classification_accuracy']} | "
        f"json_valid_rate={metrics['json_validation_rate']} | avg_ms={metrics['avg_latency_ms']}"
    )
    return 0 if metrics["error_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
