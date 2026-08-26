from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from openpcc_demo import CloudGateway, ReleaseGate, Trace, compile_plan, mock_model


DESTINATION = "dstack:openpcc-cloud-cpu-v1"


def bundles(quota: int = 100_000) -> list[dict]:
    return [
        {
            "principal": principal,
            "constraint_id": f"{principal}.control-bench.v1",
            "destinations": [DESTINATION],
            "max_releases": quota,
            "required_stages": ["device.mock_model", "cloud.mock_model"],
        }
        for principal in ("user", "developer", "platform", "model_provider")
    ]


def build_trace(contract, artifact, *, events: int = 2) -> Trace:
    if events < 2:
        raise ValueError("a conforming trace requires source and release-stage events")
    trace = Trace(contract["certificate"]["plan_hash"])
    value = "private-source"
    trace.append(
        event_type="source",
        stage="device.source",
        inputs=[],
        output=value,
        label_in=[],
        label_out="synthetic.private",
        measurement="synthetic-source-v1",
    )
    for index in range(1, events):
        output = artifact if index == events - 1 else {"intermediate": index}
        trace.append(
            event_type="declassify" if index == events - 1 else "operation",
            stage="device.mock_model",
            inputs=[trace.events[-1]["output_digest"]],
            output=output,
            label_in=["synthetic.private"],
            label_out="synthetic.summary",
            measurement="mock-device-model-v1",
        )
    return trace


def record(output, metric, repetition, duration_ns, **dimensions):
    output.write(
        json.dumps(
            {
                "type": "sample",
                "metric": metric,
                "repetition": repetition,
                "duration_ns": duration_ns,
                "formal_result": True,
                **dimensions,
            },
            sort_keys=True,
        )
        + "\n"
    )


def manifest() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    names = ["openpcc_demo/core.py", "benchmarks/control_path_bench.py"]
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warm-repetitions", type=int, default=1000)
    parser.add_argument("--scaling-repetitions", type=int, default=100)
    parser.add_argument("--cold-repetitions", type=int, default=30)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/formal-rq4-reference-control.jsonl"),
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    contract = compile_plan(bundles())

    with args.output.open("w", encoding="utf-8") as output:
        output.write(
            json.dumps(
                {
                    "type": "metadata",
                    "benchmark": "rq4-reference-control-v1",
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

        for repetition in range(args.cold_repetitions):
            with tempfile.TemporaryDirectory(prefix="openpcc-cold-") as temp:
                started = time.perf_counter_ns()
                gate = ReleaseGate(Path(temp) / "gate.sqlite")
                duration = time.perf_counter_ns() - started
                gate.close()
            record(output, "gate-db-init", repetition, duration)

        artifact = mock_model("private synthetic input", placement="avf-pvm")
        for repetition in range(args.warm_repetitions):
            started = time.perf_counter_ns()
            build_trace(contract, artifact, events=2)
            record(output, "trace-build", repetition, time.perf_counter_ns() - started, trace_events=2)

        with tempfile.TemporaryDirectory(prefix="openpcc-gate-") as temp:
            gate = ReleaseGate(Path(temp) / "gate.sqlite")
            envelopes = []
            for repetition in range(args.warm_repetitions):
                artifact = mock_model(f"private {repetition}", placement="avf-pvm")
                trace = build_trace(contract, artifact)
                started = time.perf_counter_ns()
                envelope = gate.release(
                    contract,
                    trace,
                    artifact,
                    source_id=f"source-gate-{repetition}",
                    destination=DESTINATION,
                    session_id=f"session-{repetition}",
                )
                record(output, "gate-release", repetition, time.perf_counter_ns() - started)
                envelopes.append(envelope)
            gateway = CloudGateway(DESTINATION, plan_hash=contract["certificate"]["plan_hash"])
            for repetition, envelope in enumerate(envelopes):
                started = time.perf_counter_ns()
                gateway.infer(envelope)
                record(output, "cloud-verify", repetition, time.perf_counter_ns() - started)
            gate.close()

        with tempfile.TemporaryDirectory(prefix="openpcc-e2e-") as temp:
            gate = ReleaseGate(Path(temp) / "gate.sqlite")
            gateway = CloudGateway(DESTINATION, plan_hash=contract["certificate"]["plan_hash"])
            for repetition in range(args.warm_repetitions):
                started = time.perf_counter_ns()
                artifact = mock_model(f"private e2e {repetition}", placement="avf-pvm")
                trace = build_trace(contract, artifact)
                envelope = gate.release(
                    contract,
                    trace,
                    artifact,
                    source_id=f"source-e2e-{repetition}",
                    destination=DESTINATION,
                    session_id=f"session-e2e-{repetition}",
                )
                gateway.infer(envelope)
                record(output, "reference-e2e", repetition, time.perf_counter_ns() - started)
            gate.close()

        for events in (2, 10, 100, 1000):
            with tempfile.TemporaryDirectory(prefix="openpcc-trace-scale-") as temp:
                gate = ReleaseGate(Path(temp) / "gate.sqlite")
                for repetition in range(args.scaling_repetitions):
                    artifact = mock_model(f"trace {events} {repetition}", placement="avf-pvm")
                    trace = build_trace(contract, artifact, events=events)
                    started = time.perf_counter_ns()
                    gate.release(
                        contract,
                        trace,
                        artifact,
                        source_id=f"source-trace-{events}-{repetition}",
                        destination=DESTINATION,
                        session_id=f"session-trace-{events}-{repetition}",
                    )
                    record(
                        output,
                        "trace-scale",
                        repetition,
                        time.perf_counter_ns() - started,
                        trace_events=events,
                    )
                gate.close()

        for kib in (1, 16, 256):
            with tempfile.TemporaryDirectory(prefix="openpcc-artifact-scale-") as temp:
                gate = ReleaseGate(Path(temp) / "gate.sqlite")
                for repetition in range(args.scaling_repetitions):
                    artifact = {
                        "schema": "openpcc.summary.v1",
                        "placement": "avf-pvm",
                        "summary": "x" * (kib * 1024),
                    }
                    trace = build_trace(contract, artifact)
                    started = time.perf_counter_ns()
                    gate.release(
                        contract,
                        trace,
                        artifact,
                        source_id=f"source-artifact-{kib}-{repetition}",
                        destination=DESTINATION,
                        session_id=f"session-artifact-{kib}-{repetition}",
                    )
                    record(
                        output,
                        "artifact-scale",
                        repetition,
                        time.perf_counter_ns() - started,
                        artifact_kib=kib,
                    )
                gate.close()
    print(args.output)


if __name__ == "__main__":
    main()
