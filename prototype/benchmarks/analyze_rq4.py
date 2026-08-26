from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def stats(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20260826)
    medians = np.median(
        rng.choice(values, size=(10_000, len(values)), replace=True), axis=1
    )
    return {
        "n": len(values),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
        "median_ci95": [float(x) for x in np.quantile(medians, [0.025, 0.975])],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reference", type=Path, default=Path("benchmarks/results/formal-rq4-reference-control.jsonl")
    )
    parser.add_argument(
        "--phone", type=Path, default=Path("benchmarks/results/formal-rq4-phone.jsonl")
    )
    parser.add_argument(
        "--summary", type=Path, default=Path("benchmarks/results/formal-rq4-summary.json")
    )
    parser.add_argument(
        "--figure", type=Path, default=Path("../figures/generated/rq4-overhead.pdf")
    )
    args = parser.parse_args()
    reference = read_jsonl(args.reference)
    phone = read_jsonl(args.phone)
    phone_samples = [row for row in phone if row["type"] == "sample"]
    boot = next(row["boot_ms"] for row in phone if row["type"] == "cold-boot")

    phone_stats = {
        metric: stats([row[metric] for row in phone_samples])
        for metric in ("evidence_ms", "pvm_ms", "cloud_ms", "total_ms")
    }
    reference_samples = [row for row in reference if row["type"] == "sample"]
    reference_groups = defaultdict(list)
    for row in reference_samples:
        key = (row["metric"], row.get("trace_events"), row.get("artifact_kib"))
        reference_groups[key].append(row["duration_ns"] / 1_000_000)
    reference_stats = {
        "|".join("" if value is None else str(value) for value in key): stats(values)
        for key, values in reference_groups.items()
    }
    summary = {
        "formal_result": True,
        "phone_cold_boot_ms_single_sample": boot,
        "phone": phone_stats,
        "reference": reference_stats,
    }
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
        3,
        figsize=(7.0, 2.12),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.08, 1.0, 1.08]},
    )

    ax = axes[0]
    phone_labels = ["cold\nboot", "evidence", "pVM\ngate", "cloud", "warm\nE2E"]
    phone_values = [
        boot,
        phone_stats["evidence_ms"]["median"],
        phone_stats["pvm_ms"]["median"],
        phone_stats["cloud_ms"]["median"],
        phone_stats["total_ms"]["median"],
    ]
    phone_p95 = [
        boot,
        phone_stats["evidence_ms"]["p95"],
        phone_stats["pvm_ms"]["p95"],
        phone_stats["cloud_ms"]["p95"],
        phone_stats["total_ms"]["p95"],
    ]
    x = np.arange(len(phone_labels))
    ax.bar(
        x,
        phone_values,
        facecolor=["0.85", "white", "white", "white", "white"],
        edgecolor="black",
        hatch=["//", "", "", "", ""],
    )
    ax.scatter(x, phone_p95, marker="+", color="black", s=20, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(x, phone_labels)
    ax.tick_params(axis="x", labelsize=6.7, pad=2)
    ax.set_ylabel("latency (ms)")
    ax.set_title("(a) Protected AVF")
    ax.set_ylim(top=max(phone_p95) * 1.45)
    ax.grid(True, axis="y", linewidth=0.35, alpha=0.5)

    ax = axes[1]
    keys = ["gate-db-init||", "trace-build|2|", "gate-release||", "cloud-verify||", "reference-e2e||"]
    labels = ["DB\ninit", "trace", "gate", "cloud", "E2E"]
    values = [reference_stats[key]["median"] for key in keys]
    p95 = [reference_stats[key]["p95"] for key in keys]
    x = np.arange(len(keys))
    ax.bar(x, values, facecolor="white", edgecolor="black", hatch="//")
    ax.scatter(x, p95, marker="+", color="black", s=20, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=6.7, pad=2)
    ax.set_title("(b) Reference path")
    ax.set_ylim(top=max(p95) * 1.45)
    ax.grid(True, axis="y", linewidth=0.35, alpha=0.5)

    ax = axes[2]
    scale_keys = [
        "trace-scale|2|",
        "trace-scale|10|",
        "trace-scale|100|",
        "trace-scale|1000|",
        "artifact-scale||1",
        "artifact-scale||16",
        "artifact-scale||256",
    ]
    labels = ["2", "10", "100", "1k", "1", "16", "256"]
    values = [reference_stats[key]["median"] for key in scale_keys]
    p95 = [reference_stats[key]["p95"] for key in scale_keys]
    x = np.arange(len(scale_keys))
    ax.plot(x[:4], values[:4], marker="o", color="black")
    ax.plot(x[4:], values[4:], marker="s", color="black", linestyle="--")
    ax.scatter(x, p95, marker="+", color="black", s=18)
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.tick_params(axis="x", labelsize=7, pad=2)
    ax.axvline(3.5, color="0.65", linewidth=0.6)
    ax.text(
        1.5,
        -0.20,
        "trace events",
        transform=ax.get_xaxis_transform(),
        ha="center",
        fontsize=7,
    )
    ax.text(
        5.0,
        -0.20,
        "artifact KiB",
        transform=ax.get_xaxis_transform(),
        ha="center",
        fontsize=7,
    )
    ax.set_title("(c) Gate scaling")
    ax.grid(True, axis="y", linewidth=0.35, alpha=0.5)
    ax.set_ylim(top=max(p95) * 1.65)

    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, bbox_inches="tight")
    print(args.summary)
    print(args.figure)


if __name__ == "__main__":
    main()
