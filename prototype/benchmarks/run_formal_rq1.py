from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.compile_bench import run_fixture, run_point, source_manifest


COUNTS = (1, 4, 16, 64, 256, 1024)


def run_metadata() -> dict:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_kib = int(rss / 1024) if sys.platform == "darwin" else int(rss)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "run_label": "author-workstation",
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "process_peak_rss_kib_at_metadata": rss_kib,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--repetitions", type=int, default=1000)
    parser.add_argument("--warmups", type=int, default=10)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    scaling = args.output_dir / "formal-rq1-compiler-scaling.jsonl"
    metadata = {
        "type": "metadata",
        "benchmark": "rq1-compiler-scaling-v1",
        "counts": list(COUNTS),
        "repetitions_per_path_point": args.repetitions,
        "warmups_per_path_point": args.warmups,
        "source_manifest_sha256": source_manifest(),
        "formal_result": True,
        **run_metadata(),
    }
    with scaling.open("w", encoding="utf-8") as output:
        output.write(json.dumps(metadata, sort_keys=True) + "\n")
        for count in COUNTS:
            for conflict in (False, True):
                for row in run_point(
                    count,
                    args.repetitions,
                    conflict,
                    warmups=args.warmups,
                ):
                    output.write(
                        json.dumps(
                            {"type": "sample", "formal_result": True, **row},
                            sort_keys=True,
                        )
                        + "\n"
                    )
        output.write(
            json.dumps(
                {"type": "completion", "formal_result": True, **run_metadata()},
                sort_keys=True,
            )
            + "\n"
        )

    corpus = args.output_dir / "formal-rq1-workload-corpus.jsonl"
    fixtures = sorted(Path("benchmarks/fixtures").glob("*_v1.json"))
    with corpus.open("w", encoding="utf-8") as output:
        output.write(
            json.dumps(
                {
                    "type": "metadata",
                    "benchmark": "rq1-fixed-workload-corpus-v1",
                    "source_manifest_sha256": source_manifest(),
                    "formal_result": True,
                    **run_metadata(),
                },
                sort_keys=True,
            )
            + "\n"
        )
        for fixture_path in fixtures:
            fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
            for scenario in fixture["scenarios"]:
                row = run_fixture(
                    fixture_path, scenario["scenario_id"], formal=True
                )
                if not row["oracle_match"]:
                    raise RuntimeError(
                        f"oracle mismatch: {fixture_path}:{scenario['scenario_id']}"
                    )
                output.write(json.dumps(row, sort_keys=True) + "\n")
        output.write(
            json.dumps(
                {"type": "completion", "formal_result": True, **run_metadata()},
                sort_keys=True,
            )
            + "\n"
        )

    print(scaling)
    print(corpus)


if __name__ == "__main__":
    main()
