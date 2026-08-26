from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


REQUIRED_PRINCIPALS = {"user", "developer", "platform", "model_provider"}
REQUIRED_CANDIDATE_FIELDS = {
    "candidate_id",
    "purpose",
    "source_label",
    "output_label",
    "output_schema",
    "declassifier",
    "guarantee_class",
    "device_stage",
    "cloud_stage",
    "stages",
    "destination",
    "cost",
}
REQUIRED_BUNDLE_FIELDS = {
    "principal",
    "constraint_id",
    "destinations",
    "max_releases",
}


class FixtureError(ValueError):
    pass


def load_fixture(path: str | Path) -> dict[str, Any]:
    fixture_path = Path(path)
    with fixture_path.open(encoding="utf-8") as source:
        fixture = json.load(source)
    validate_fixture(fixture)
    return fixture


def validate_fixture(fixture: dict[str, Any]) -> None:
    if fixture.get("schema_version") != 1:
        raise FixtureError("unsupported fixture schema_version")
    workload = fixture.get("workload", {})
    for field in ("workload_id", "disclosure_class", "utility_metrics", "leakage_metrics"):
        if not workload.get(field):
            raise FixtureError(f"workload.{field} is required")

    candidates = fixture.get("candidates", [])
    if not candidates:
        raise FixtureError("at least one candidate is required")
    candidate_ids = []
    for candidate in candidates:
        missing = REQUIRED_CANDIDATE_FIELDS - set(candidate)
        if missing:
            raise FixtureError(
                f"candidate {candidate.get('candidate_id')} missing fields {sorted(missing)}"
            )
        candidate_ids.append(candidate["candidate_id"])
    if len(set(candidate_ids)) != len(candidate_ids):
        raise FixtureError("candidate_id values must be unique")

    bundles = fixture.get("base_bundles", [])
    principals = set()
    constraint_ids = set()
    for bundle in bundles:
        missing = REQUIRED_BUNDLE_FIELDS - set(bundle)
        if missing:
            raise FixtureError(
                f"bundle {bundle.get('principal')} missing fields {sorted(missing)}"
            )
        principals.add(bundle["principal"])
        constraint_ids.add(bundle["constraint_id"])
    if principals != REQUIRED_PRINCIPALS:
        raise FixtureError(f"base bundles must cover exactly {sorted(REQUIRED_PRINCIPALS)}")
    if len(constraint_ids) != len(bundles):
        raise FixtureError("constraint_id values must be unique")

    scenarios = fixture.get("scenarios", [])
    if not scenarios:
        raise FixtureError("at least one policy scenario is required")
    scenario_ids = [scenario.get("scenario_id") for scenario in scenarios]
    if any(not value for value in scenario_ids) or len(set(scenario_ids)) != len(
        scenario_ids
    ):
        raise FixtureError("scenario_id values must be present and unique")
    for scenario in scenarios:
        if scenario.get("expected", {}).get("outcome") not in {"admitted", "conflict"}:
            raise FixtureError(
                f"scenario {scenario['scenario_id']} needs an admitted/conflict expectation"
            )
        referenced = set(scenario.get("bundle_overrides", {})) | set(
            scenario.get("omit_principals", [])
        )
        unknown = referenced - REQUIRED_PRINCIPALS
        if unknown:
            raise FixtureError(
                f"scenario {scenario['scenario_id']} references unknown principals {sorted(unknown)}"
            )


def scenario_by_id(fixture: dict[str, Any], scenario_id: str) -> dict[str, Any]:
    for scenario in fixture["scenarios"]:
        if scenario["scenario_id"] == scenario_id:
            return scenario
    raise FixtureError(f"unknown scenario_id: {scenario_id}")


def resolve_bundles(
    fixture: dict[str, Any], scenario_id: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scenario = scenario_by_id(fixture, scenario_id)
    omitted = set(scenario.get("omit_principals", []))
    overrides = scenario.get("bundle_overrides", {})
    bundles = []
    for base in fixture["base_bundles"]:
        principal = base["principal"]
        if principal in omitted:
            continue
        bundle = copy.deepcopy(base)
        bundle.update(copy.deepcopy(overrides.get(principal, {})))
        bundles.append(bundle)
    return bundles, scenario
