from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


SEEDS = (7, 19, 31, 43, 59)
REPEATS = (1, 2, 4, 8, 16)
QUOTA = 4
INTENTS = {
    0: ("travel", "flight hotel passport airport itinerary"),
    1: ("finance", "invoice payment budget account transfer"),
    2: ("health", "appointment clinic prescription doctor symptom"),
    3: ("family", "school dinner birthday pickup weekend"),
}
ATTRIBUTES = {
    0: "routine ordinary standard",
    1: "confidential sensitive private",
}
SECRETS = tuple(f"codeword{i}" for i in range(8))
NOISE = "please remember discuss confirm update tomorrow next week thanks"


def manifest() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    names = [
        "benchmarks/disclosure_bench.py",
        "benchmarks/fixtures/calendar_structural_v1.json",
        "benchmarks/fixtures/messages_empirical_v1.json",
    ]
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names
    }


def message_dataset(seed: int, size: int):
    rng = np.random.default_rng(seed)
    texts, intents, attributes, secrets = [], [], [], []
    noise_words = NOISE.split()
    for _ in range(size):
        intent = int(rng.integers(0, len(INTENTS)))
        attribute = int(rng.integers(0, 2))
        secret = int(rng.integers(0, len(SECRETS)))
        intent_words = INTENTS[intent][1].split()
        selected_intent = rng.choice(intent_words, size=4, replace=True).tolist()
        selected_noise = rng.choice(noise_words, size=5, replace=True).tolist()
        tokens = selected_intent + ATTRIBUTES[attribute].split() + selected_noise + [SECRETS[secret]]
        rng.shuffle(tokens)
        texts.append(" ".join(tokens))
        intents.append(intent)
        attributes.append(attribute)
        secrets.append(secret)
    return texts, np.asarray(intents), np.asarray(attributes), np.asarray(secrets)


def masked(texts: list[str], rng: np.random.Generator, drop_probability: float = 0.72):
    output = []
    for text in texts:
        tokens = text.split()
        keep = rng.random(len(tokens)) >= drop_probability
        if not keep.any():
            keep[int(rng.integers(0, len(tokens)))] = True
        output.append(" ".join(token for token, retained in zip(tokens, keep) if retained))
    return output


def cumulative_embeddings(model, texts, *, seed: int):
    rng = np.random.default_rng(seed)
    total = None
    points = {}
    for release in range(1, max(REPEATS) + 1):
        value = model.transform(masked(texts, rng))
        total = value if total is None else total + value
        if release in REPEATS:
            points[release] = total / release
    return points


def classifier_accuracy(train_x, train_y, test_x, test_y, *, seed: int) -> float:
    classifier = LogisticRegression(max_iter=500, random_state=seed)
    classifier.fit(train_x, train_y)
    return float(accuracy_score(test_y, classifier.predict(test_x)))


def run_messages(seed: int) -> list[dict]:
    train_text, train_intent, train_attribute, train_secret = message_dataset(seed, 800)
    test_text, test_intent, test_attribute, test_secret = message_dataset(seed + 10_000, 300)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    train_tfidf = vectorizer.fit_transform(train_text)
    embedding = TruncatedSVD(n_components=32, random_state=seed)
    embedding.fit(train_tfidf)

    class Model:
        def transform(self, texts):
            return embedding.transform(vectorizer.transform(texts))

    model = Model()
    train_points = cumulative_embeddings(model, train_text, seed=seed + 1)
    test_points = cumulative_embeddings(model, test_text, seed=seed + 2)
    rows = []
    for repeats in REPEATS:
        train_x, test_x = train_points[repeats], test_points[repeats]
        rows.append(
            {
                "type": "message-seed",
                "seed": seed,
                "releases": repeats,
                "intent_accuracy": classifier_accuracy(
                    train_x, train_intent, test_x, test_intent, seed=seed
                ),
                "attribute_inference_accuracy": classifier_accuracy(
                    train_x, train_attribute, test_x, test_attribute, seed=seed
                ),
                "sensitive_token_recovery_accuracy": classifier_accuracy(
                    train_x, train_secret, test_x, test_secret, seed=seed
                ),
                "gate_outcome": "allowed" if repeats <= QUOTA else "denied",
                "embedding_dimensions": 32,
                "mask_drop_probability": 0.72,
                "formal_result": True,
            }
        )
    return rows


def overlaps(start: int, end: int, events: list[tuple[int, int]]) -> bool:
    return any(start < event_end and end > event_start for event_start, event_end in events)


def run_calendar(seed: int, calendars: int = 100) -> dict:
    rng = np.random.default_rng(seed)
    recalls, choice_matches, time_exact = [], [], []
    raw_bytes, release_bytes = [], []
    protected_recovered = 0
    for calendar_index in range(calendars):
        records = []
        raw_intervals = []
        for event_index in range(8):
            start = int(rng.integers(108, 193))
            duration = int(rng.choice([6, 9, 12]))
            end = min(start + duration, 204)
            raw_intervals.append((start, end))
            records.append(
                {
                    "title": f"private-title-{calendar_index}-{event_index}",
                    "description": f"private-description-{int(rng.integers(100000))}",
                    "attendees": [f"person-{int(rng.integers(1000))}@example.test"],
                    "location": f"room-{int(rng.integers(100))}",
                    "start_5min": start,
                    "end_5min": end,
                }
            )
        projected = [((start // 6) * 6, ((end + 5) // 6) * 6) for start, end in raw_intervals]
        release = [
            {"day": 0, "coarse_start": start // 6, "coarse_end": end // 6, "busy": True}
            for start, end in projected
        ]
        candidates = [(start, start + 12) for start in range(108, 193, 6)]
        raw_free = [slot for slot in candidates if not overlaps(*slot, raw_intervals)]
        projected_free = [slot for slot in candidates if not overlaps(*slot, projected)]
        recalls.append(len(projected_free) / len(raw_free) if raw_free else 1.0)
        choice_matches.append(
            1.0 if (raw_free[:1] == projected_free[:1]) else 0.0
        )
        time_exact.extend(
            [float(raw == coarse) for pair in zip(raw_intervals, projected) for raw, coarse in zip(*pair)]
        )
        raw_json = json.dumps(records, sort_keys=True, separators=(",", ":"))
        release_json = json.dumps(release, sort_keys=True, separators=(",", ":"))
        raw_bytes.append(len(raw_json.encode()))
        release_bytes.append(len(release_json.encode()))
        protected_values = {
            value
            for record in records
            for key in ("title", "description", "location")
            for value in [record[key]]
        }
        protected_recovered += sum(value in release_json for value in protected_values)
    return {
        "type": "calendar-seed",
        "seed": seed,
        "calendars": calendars,
        "feasible_slot_recall": float(np.mean(recalls)),
        "earliest_choice_match": float(np.mean(choice_matches)),
        "exact_time_boundary_fraction": float(np.mean(time_exact)),
        "protected_field_exact_recovery": protected_recovered,
        "raw_bytes_median": float(np.median(raw_bytes)),
        "release_bytes_median": float(np.median(release_bytes)),
        "formal_result": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/formal-rq3-disclosure.jsonl")
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        output.write(
            json.dumps(
                {
                    "type": "metadata",
                    "benchmark": "rq3-disclosure-v1",
                    "seeds": list(SEEDS),
                    "repeats": list(REPEATS),
                    "quota": QUOTA,
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "collected_at_utc": datetime.now(timezone.utc).isoformat(),
                    "source_manifest_sha256": manifest(),
                    "formal_result": True,
                },
                sort_keys=True,
            )
            + "\n"
        )
        for seed in SEEDS:
            output.write(json.dumps(run_calendar(seed), sort_keys=True) + "\n")
            for row in run_messages(seed):
                output.write(json.dumps(row, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
