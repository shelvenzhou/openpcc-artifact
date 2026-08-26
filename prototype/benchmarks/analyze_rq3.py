from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def mean_ci(values, *, rounds=10_000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20260826)
    means = np.mean(rng.choice(values, size=(rounds, len(values)), replace=True), axis=1)
    return float(np.mean(values)), tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=Path("benchmarks/results/formal-rq3-disclosure.jsonl")
    )
    parser.add_argument(
        "--figure", type=Path, default=Path("../figures/generated/rq3-disclosure.pdf")
    )
    parser.add_argument(
        "--summary", type=Path, default=Path("benchmarks/results/formal-rq3-summary.json")
    )
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line]
    messages = [row for row in rows if row["type"] == "message-seed"]
    calendars = [row for row in rows if row["type"] == "calendar-seed"]
    repeats = [1, 2, 4, 8, 16]
    metrics = {
        "intent_accuracy": "intent utility",
        "attribute_inference_accuracy": "attribute attack",
        "sensitive_token_recovery_accuracy": "token recovery",
    }
    message_summary = {}
    for metric in metrics:
        message_summary[metric] = {}
        for count in repeats:
            values = [row[metric] for row in messages if row["releases"] == count]
            mean, ci = mean_ci(values)
            message_summary[metric][str(count)] = {"mean": mean, "ci95": list(ci)}

    calendar_summary = {}
    for metric in (
        "feasible_slot_recall",
        "earliest_choice_match",
        "exact_time_boundary_fraction",
        "protected_field_exact_recovery",
        "raw_bytes_median",
        "release_bytes_median",
    ):
        values = [row[metric] for row in calendars]
        calendar_summary[metric] = float(np.mean(values))
    calendar_summary["relative_release_bytes"] = (
        calendar_summary["release_bytes_median"] / calendar_summary["raw_bytes_median"]
    )
    args.summary.write_text(
        json.dumps(
            {
                "formal_result": True,
                "message": message_summary,
                "calendar": calendar_summary,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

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
        gridspec_kw={"width_ratios": [1.08, 0.92]},
    )
    styles = (("o", "-"), ("s", "--"), ("^", ":"))
    ax = axes[0]
    for (metric, label), (marker, linestyle) in zip(metrics.items(), styles):
        means = np.asarray([message_summary[metric][str(r)]["mean"] for r in repeats])
        low = np.asarray([message_summary[metric][str(r)]["ci95"][0] for r in repeats])
        high = np.asarray([message_summary[metric][str(r)]["ci95"][1] for r in repeats])
        ax.plot(repeats, means, color="black", marker=marker, linestyle=linestyle, label=label)
        ax.fill_between(repeats, low, high, color="black", alpha=0.08)
    ax.axvspan(4.01, 17, color="black", alpha=0.06)
    ax.axvline(4, color="black", linewidth=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(repeats, [str(x) for x in repeats])
    ax.set_ylim(0.2, 1.03)
    ax.set_xlabel("cumulative representations")
    ax.set_ylabel("accuracy")
    ax.set_title("(a) Learned message embedding")
    ax.grid(True, linewidth=0.35, alpha=0.5)
    ax.legend(
        frameon=False,
        loc="lower right",
        ncol=1,
        handlelength=1.6,
        borderaxespad=0.5,
    )

    ax = axes[1]
    labels = ["slot\nrecall", "choice\nmatch", "time\nexact", "byte\nratio", "field\nrecovery"]
    values = [
        calendar_summary["feasible_slot_recall"],
        calendar_summary["earliest_choice_match"],
        calendar_summary["exact_time_boundary_fraction"],
        calendar_summary["relative_release_bytes"],
        calendar_summary["protected_field_exact_recovery"],
    ]
    bars = ax.bar(
        np.arange(len(values)),
        values,
        facecolor="white",
        edgecolor="black",
        hatch=["", "//", "..", "xx", "++"],
    )
    ax.bar_label(
        bars,
        labels=[f"{value:.2f}" for value in values],
        padding=2,
        fontsize=6.5,
    )
    ax.set_xticks(np.arange(len(values)), labels)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("fraction")
    ax.set_title("(b) Structural calendar projection")
    ax.grid(True, axis="y", linewidth=0.35, alpha=0.5)

    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, bbox_inches="tight")
    print(args.summary)
    print(args.figure)


if __name__ == "__main__":
    main()
