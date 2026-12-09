"""Unit tests for the mock load-testing suite in evaluation/load_test.py."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.load_test import LoadSimConfig, run_all_load_scenarios


async def test_load_test_all_eight_scenarios_pass_with_mock_llm(tmp_path: Path) -> None:
    """Verify all 8 load, cache, single-flight, retry, recovery, and idempotency scenarios pass."""
    out_file = tmp_path / "load_results.json"
    fast_cfg = LoadSimConfig(
        mock_delay_seconds=0.001,
        client_concurrency=25,
        llm_max_concurrency=10,
        llm_requests_per_minute=10000,
        retry_base_delay_seconds=0.002,
        retry_max_delay_seconds=0.005,
    )
    payload = await run_all_load_scenarios(config=fast_cfg, output_path=out_file)

    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["metadata"]["mode"] == "mock_llm_service_layer"
    assert saved["metadata"]["http_layer_tested"] is False
    assert saved["metadata"]["rate_limiter_accelerated"] is True
    assert saved["summary"]["total_scenarios"] == 8
    assert saved["summary"]["all_passed"] is True

    by_id = {sc["scenario_id"]: sc for sc in payload["scenarios"]}
    assert by_id["scenario_1"]["metrics"]["mock_llm_calls"] == 10
    assert by_id["scenario_2"]["metrics"]["mock_llm_calls"] == 100
    assert by_id["scenario_3"]["metrics"]["mock_llm_calls"] == 1
    assert by_id["scenario_3"]["metrics"]["unique_ticket_ids"] == 500
    assert by_id["scenario_4"]["metrics"]["mock_llm_calls"] == 501
    assert by_id["scenario_4"]["metrics"]["unique_ticket_ids"] == 1000
    assert by_id["scenario_5"]["checks"]["semantic_separation_ok"] is True
    assert by_id["scenario_6"]["metrics"]["llm_retries"] == 20
    assert by_id["scenario_7"]["checks"]["ticket_ids_preserved"] is True
    assert by_id["scenario_8"]["metrics"]["persisted_tickets"] == 1
