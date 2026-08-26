from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("benchmarks/results/formal-rq2-enforcement.jsonl"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("benchmarks/results/formal-rq2-summary.json"),
    )
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line]
    metadata = next(row for row in rows if row["type"] == "metadata")
    samples = [row for row in rows if row["type"] == "sample"]
    by_case: dict[str, Counter[str]] = defaultdict(Counter)
    by_layer: Counter[str] = Counter()
    for row in samples:
        by_case[row["case"]][row["outcome"]] += 1
        by_layer[row["layer"]] += 1
    summary = {
        "formal_result": True,
        "cases": len(metadata["cases"]),
        "repetitions_per_case": metadata["repetitions_per_case"],
        "sample_count": len(samples),
        "outcomes": dict(sorted(Counter(row["outcome"] for row in samples).items())),
        "layers": dict(sorted(by_layer.items())),
        "by_case": {case: dict(sorted(counts.items())) for case, counts in sorted(by_case.items())},
        "source_manifest_sha256": metadata["source_manifest_sha256"],
    }
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(args.summary)


if __name__ == "__main__":
    main()
