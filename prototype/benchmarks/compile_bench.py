from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from openpcc_demo import PolicyConflict, compile_candidate_plans
from benchmarks.workload_fixture import load_fixture, resolve_bundles


DESTINATIONS = ["dstack:a", "dstack:b"]
PROTOTYPE_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_INPUTS = (
    "openpcc_demo/core.py",
    "benchmarks/compile_bench.py",
    "benchmarks/workload_fixture.py",
    "benchmarks/fixtures/calendar_structural_v1.json",
    "benchmarks/fixtures/messages_empirical_v1.json",
)


def source_manifest() -> dict[str, str]:
    return {
        name: hashlib.sha256((PROTOTYPE_ROOT / name).read_bytes()).hexdigest()
        for name in MANIFEST_INPUTS
    }


def peak_rss_kib() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value / 1024) if sys.platform == "darwin" else int(value)


def candidate(index: int) -> dict:
    destination = DESTINATIONS[index % len(DESTINATIONS)]
    return {
        "candidate_id": f"candidate-{index:05d}",
        "purpose": "benchmark",
        "source_label": "calendar.private",
        "output_label": "calendar.availability",
        "output_schema": "openpcc.availability.v1",
        "declassifier": "free-slot-v1",
        "guarantee_class": "structural",
        "device_stage": "device.free-slot",
        "cloud_stage": "cloud.scheduler",
        "stages": ["device.free-slot", "cloud.scheduler"],
        "destination": destination,
        "cost": index,
    }


def bundles(*, conflict: bool) -> list[dict]:
    values = []
    for principal in ("user", "developer", "platform", "model_provider"):
        values.append(
            {
                "principal": principal,
                "constraint_id": f"{principal}.benchmark.v1",
                "destinations": DESTINATIONS,
                "max_releases": 16,
                "required_stages": ["device.free-slot", "cloud.scheduler"],
                "output_schemas": ["openpcc.availability.v1"],
                "declassifiers": ["free-slot-v1"],
                "purposes": ["benchmark"],
            }
        )
    if conflict:
        values[0]["destinations"] = ["dstack:a"]
        values[2]["destinations"] = ["dstack:b"]
    return values


def run_point(
    count: int, repetitions: int, conflict: bool, *, warmups: int = 0
) -> list[dict]:
    plans = [candidate(index) for index in range(count)]
    constraints = bundles(conflict=conflict)
    for _ in range(warmups):
        try:
            compile_candidate_plans(plans, constraints)
        except PolicyConflict:
            pass
    rows = []
    for repetition in range(repetitions):
        started = time.perf_counter_ns()
        try:
            result = compile_candidate_plans(plans, constraints)
            outcome = "admitted"
            admitted = result["admissible_plan_count"]
            conflict_size = 0
        except PolicyConflict as error:
            outcome = "conflict"
            admitted = 0
            conflict_size = len(error.constraint_ids)
        elapsed = time.perf_counter_ns() - started
        rows.append(
            {
                "candidate_count": count,
                "conflict": conflict,
                "repetition": repetition,
                "duration_ns": elapsed,
                "outcome": outcome,
                "admissible_plan_count": admitted,
                "conflict_core_size": conflict_size,
            }
        )
    return rows


def run_fixture(path: Path, scenario_id: str, *, formal: bool = False) -> dict:
    fixture = load_fixture(path)
    constraints, scenario = resolve_bundles(fixture, scenario_id)
    started = time.perf_counter_ns()
    try:
        result = compile_candidate_plans(
            fixture["candidates"],
            constraints,
            plan_id=f"{fixture['workload']['workload_id']}:{scenario_id}",
        )
        summary = {
            "outcome": "admitted",
            "selected_candidate_id": result["plan"]["candidate_id"],
            "admissible_plan_count": result["admissible_plan_count"],
            "effective_quota": result["plan"]["max_releases"],
            "conflict_ids": [],
            "conflict_kind": None,
            "missing_principals": [],
        }
    except PolicyConflict as error:
        summary = {
            "outcome": "conflict",
            "selected_candidate_id": None,
            "admissible_plan_count": 0,
            "effective_quota": None,
            "conflict_ids": list(error.constraint_ids),
            "conflict_kind": error.kind,
            "missing_principals": list(error.missing_principals),
        }
    summary.update(
        {
            "type": "fixture-dry-run",
            "workload_id": fixture["workload"]["workload_id"],
            "scenario_id": scenario_id,
            "candidate_count": len(fixture["candidates"]),
            "constraint_count": len(constraints),
            "duration_ns": time.perf_counter_ns() - started,
            "expected": scenario["expected"],
            "oracle_match": all(
                summary.get(key) == value
                for key, value in scenario["expected"].items()
            ),
            "formal_result": formal,
        }
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument(
        "--warmups",
        type=int,
        default=5,
        help="discarded compiler invocations before each scaling point",
    )
    parser.add_argument(
        "--counts", type=int, nargs="+", default=[1, 4, 16, 64, 256, 1024]
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--formal",
        action="store_true",
        help="mark a pinned, raw-data-preserving submission run",
    )
    parser.add_argument(
        "--run-label",
        default="author-workstation",
        help="anonymous stable label for the measurement host",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        help="run one feasibility/conflict dry run from a workload fixture",
    )
    parser.add_argument("--scenario", default="all-principals-preferred")
    args = parser.parse_args()

    if args.fixture:
        print(
            json.dumps(
                run_fixture(args.fixture, args.scenario, formal=args.formal),
                sort_keys=True,
            )
        )
        return
    if args.output is None:
        parser.error("--output is required for the scaling benchmark")

    rows = []
    for count in args.counts:
        rows.extend(
            run_point(
                count, args.repetitions, conflict=False, warmups=args.warmups
            )
        )
        rows.extend(
            run_point(count, args.repetitions, conflict=True, warmups=args.warmups)
        )

    metadata = {
        "benchmark": "reference-compiler-scaling-v1",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "run_label": args.run_label,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "clock": "perf_counter_ns",
        "warmups_per_point": args.warmups,
        "rows": len(rows),
        "peak_rss_kib": peak_rss_kib(),
        "source_manifest_sha256": source_manifest(),
        "formal_result": args.formal,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        output.write(json.dumps({"type": "metadata", **metadata}, sort_keys=True) + "\n")
        for row in rows:
            output.write(json.dumps({"type": "sample", **row}, sort_keys=True) + "\n")

    for conflict in (False, True):
        for count in args.counts:
            durations = [
                row["duration_ns"] / 1_000_000
                for row in rows
                if row["candidate_count"] == count and row["conflict"] == conflict
            ]
            p95 = sorted(durations)[max(0, int(len(durations) * 0.95) - 1)]
            print(
                json.dumps(
                    {
                        "candidate_count": count,
                        "conflict": conflict,
                        "median_ms": statistics.median(durations),
                        "p95_ms": p95,
                    },
                    sort_keys=True,
                )
            )


if __name__ == "__main__":
    main()
