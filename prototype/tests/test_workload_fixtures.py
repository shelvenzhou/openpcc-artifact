from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.compile_bench import run_fixture
from benchmarks.workload_fixture import load_fixture, resolve_bundles
from openpcc_demo import compile_candidate_plans


FIXTURES = Path(__file__).parents[1] / "benchmarks" / "fixtures"


@pytest.mark.parametrize(
    "filename", ["calendar_structural_v1.json", "messages_empirical_v1.json"]
)
def test_all_policy_scenarios_match_machine_readable_expectations(filename):
    path = FIXTURES / filename
    fixture = load_fixture(path)
    assert len(fixture["scenarios"]) == 10

    for scenario in fixture["scenarios"]:
        result = run_fixture(path, scenario["scenario_id"])
        for key, expected_value in scenario["expected"].items():
            assert result[key] == expected_value, scenario["scenario_id"]
        assert result["formal_result"] is False


@pytest.mark.parametrize(
    "filename", ["calendar_structural_v1.json", "messages_empirical_v1.json"]
)
def test_missing_principal_conflict_names_missing_authority(filename):
    result = run_fixture(FIXTURES / filename, "missing-mandatory-principal")

    assert result["conflict_kind"] == "principal-mismatch"
    assert result["missing_principals"] == ["model_provider"]
    assert result["conflict_ids"] == []


def test_calendar_fixture_compiles_preferred_structural_plan():
    fixture = load_fixture(FIXTURES / "calendar_structural_v1.json")
    bundles, _ = resolve_bundles(fixture, "all-principals-preferred")
    contract = compile_candidate_plans(fixture["candidates"], bundles)

    assert contract["plan"]["candidate_id"] == "calendar-free-busy-cloud"
    assert contract["plan"]["guarantee_class"] == "structural"
    assert contract["admissible_plan_count"] == 4
    protected = set(fixture["workload"]["protected_fields"])
    released = set(fixture["workload"]["released_fields"])
    assert protected.isdisjoint(released)


def test_messages_fixture_precommits_repeated_release_measurements():
    fixture = load_fixture(FIXTURES / "messages_empirical_v1.json")
    workload = fixture["workload"]

    assert workload["disclosure_class"] == "empirical"
    assert workload["repeat_counts"] == [1, 2, 4, 8, 16]
    assert set(workload["leakage_metrics"]) == {
        "sensitive_token_recovery",
        "attribute_inference_accuracy",
    }
    assert "not certified private" in workload["claim_boundary"]
