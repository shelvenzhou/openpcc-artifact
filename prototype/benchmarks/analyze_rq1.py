from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SCENARIO_LABELS = {
    "all-principals-preferred": "preferred",
    "user-structural-or-local": "user limit",
    "provider-cloud-only": "provider",
    "platform-rejects-primary-root": "platform",
    "empty-destination-intersection": "dest. conflict",
    "incompatible-output-schemas": "schema conflict",
    "quota-minimum-composition": "min quota",
    "named-local-fallback": "fallback",
    "declassifier-version-update": "version",
    "missing-mandatory-principal": "missing princ.",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def percentile(values: list[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(values), quantile, method="linear"))


def median_ci(values: list[float], *, rounds: int = 10_000) -> tuple[float, float]:
    rng = np.random.default_rng(20260826)
    sample = np.asarray(values)
    medians = np.median(
        rng.choice(sample, size=(rounds, len(sample)), replace=True), axis=1
    )
    low, high = np.quantile(medians, [0.025, 0.975])
    return float(low), float(high)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scaling", type=Path, default=Path("benchmarks/results/formal-rq1-compiler-scaling.jsonl")
    )
    parser.add_argument(
        "--corpus", type=Path, default=Path("benchmarks/results/formal-rq1-workload-corpus.jsonl")
    )
    parser.add_argument(
        "--figure", type=Path, default=Path("../figures/generated/rq1-compiler.pdf")
    )
    parser.add_argument(
        "--summary", type=Path, default=Path("benchmarks/results/formal-rq1-summary.json")
    )
    args = parser.parse_args()

    scaling_rows = [r for r in read_jsonl(args.scaling) if r["type"] == "sample"]
    corpus_rows = [r for r in read_jsonl(args.corpus) if r["type"] == "fixture-dry-run"]
    grouped: dict[tuple[int, bool], list[float]] = defaultdict(list)
    for row in scaling_rows:
        grouped[(row["candidate_count"], row["conflict"])].append(
            row["duration_ns"] / 1_000_000
        )

    points = []
    for (count, conflict), values in sorted(grouped.items()):
        low, high = median_ci(values)
        points.append(
            {
                "candidate_count": count,
                "path": "conflict" if conflict else "admitted",
                "n": len(values),
                "median_ms": statistics.median(values),
                "median_ci95_ms": [low, high],
                "p95_ms": percentile(values, 0.95),
            }
        )

    summary = {
        "formal_result": True,
        "scaling": points,
        "corpus_rows": len(corpus_rows),
        "oracle_matches": sum(bool(r["oracle_match"]) for r in corpus_rows),
        "admitted_rows": sum(r["outcome"] == "admitted" for r in corpus_rows),
        "conflict_rows": sum(r["outcome"] == "conflict" for r in corpus_rows),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.15),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [0.92, 1.08]},
    )

    ax = axes[0]
    for conflict, label, marker in (
        (False, "admitted path", "o"),
        (True, "conflict path", "s"),
    ):
        selected = [p for p in points if (p["path"] == "conflict") == conflict]
        x = [p["candidate_count"] for p in selected]
        med = np.asarray([p["median_ms"] for p in selected])
        low = np.asarray([p["median_ci95_ms"][0] for p in selected])
        high = np.asarray([p["median_ci95_ms"][1] for p in selected])
        ax.plot(x, med, marker=marker, color="black", linestyle="--" if conflict else "-", label=label)
        ax.fill_between(x, low, high, color="black", alpha=0.12)
        ax.scatter(x, [p["p95_ms"] for p in selected], marker="+", color="black", s=18)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 16, 64, 256, 1024], ["1", "4", "16", "64", "256", "1024"])
    ax.set_xlabel("candidate plans")
    ax.set_ylabel("compile latency (ms)")
    ax.set_title("(a) Compiler scaling")
    ax.grid(True, which="major", linewidth=0.35, alpha=0.5)
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    scenarios = list(SCENARIO_LABELS)
    height = 0.34
    y = np.arange(len(scenarios))
    for offset, workload, hatch in (
        (-height / 2, "calendar-structural-v1", ""),
        (height / 2, "messages-empirical-v1", "//"),
    ):
        rows = {r["scenario_id"]: r for r in corpus_rows if r["workload_id"] == workload}
        heights = []
        for scenario in scenarios:
            row = rows[scenario]
            heights.append(
                row["admissible_plan_count"]
                if row["outcome"] == "admitted"
                else -max(1, len(row["conflict_ids"]))
            )
        ax.barh(
            y + offset,
            heights,
            height,
            facecolor="white",
            edgecolor="black",
            hatch=hatch,
            label=workload.split("-")[0],
        )
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_yticks(y, [SCENARIO_LABELS[s] for s in scenarios])
    ax.tick_params(axis="y", labelsize=6.5, pad=2)
    ax.invert_yaxis()
    ax.set_xlabel(r"conflict core $\leftarrow$ 0 $\rightarrow$ admitted plans")
    ax.set_title("(b) Fixed policy corpus")
    ax.set_xlim(-2.5, 4.5)
    ax.set_xticks([-2, -1, 0, 1, 2, 3, 4])
    ax.grid(True, axis="x", linewidth=0.35, alpha=0.45)
    ax.legend(frameon=False, loc="lower right")

    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, bbox_inches="tight")
    print(args.summary)
    print(args.figure)


if __name__ == "__main__":
    main()
