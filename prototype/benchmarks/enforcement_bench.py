from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from openpcc_demo import (
    CloudGateway,
    FaultInjected,
    PolicyConflict,
    ReleaseDenied,
    ReleaseGate,
    Trace,
    compile_plan,
    mock_model,
)
from openpcc_demo.core import digest
from openpcc_demo.gateway_server import verify_attestation_response


DESTINATION = "dstack:openpcc-cloud-cpu-v1"
CASES = (
    "valid-release",
    "missing-principal",
    "destination-conflict",
    "plan-replacement",
    "undeclared-input-state",
    "undeclared-stage",
    "measurement-substitution",
    "unauthorized-declassification",
    "schema-substitution",
    "destination-substitution",
    "artifact-tamper",
    "session-mixup",
    "receipt-replay",
    "quota-exhaustion",
    "crash-precommit",
    "crash-postcommit",
    "account-splitting",
    "attestation-valid",
    "attestation-wrong-nonce",
    "attestation-wrong-destination",
    "attestation-tampered-report-data",
)


def bundles(*, quota: int = 2) -> list[dict]:
    return [
        {
            "principal": principal,
            "constraint_id": f"{principal}.enforcement.v1",
            "destinations": [DESTINATION],
            "max_releases": quota,
            "required_stages": ["device.mock_model", "cloud.mock_model"],
        }
        for principal in ("user", "developer", "platform", "model_provider")
    ]


def materials(root: Path, *, quota: int = 2, plan_id: str = "enforcement-v1"):
    contract = compile_plan(bundles(quota=quota), plan_id=plan_id)
    trace = Trace(contract["certificate"]["plan_hash"])
    prompt = "private synthetic input"
    trace.append(
        event_type="source",
        stage="device.source",
        inputs=[],
        output=prompt,
        label_in=[],
        label_out="synthetic.private",
        measurement="synthetic-source-v1",
    )
    artifact = mock_model(prompt, placement="avf-pvm")
    trace.append(
        event_type="declassify",
        stage="device.mock_model",
        inputs=[trace.events[0]["output_digest"]],
        output=artifact,
        label_in=["synthetic.private"],
        label_out="synthetic.summary",
        measurement="mock-device-model-v1",
    )
    return contract, trace, artifact, ReleaseGate(root / "gate.sqlite")


def rehash_trace(trace: Trace) -> None:
    previous = "0" * 64
    for index, event in enumerate(trace.events):
        event["seq"] = index
        event["prev"] = previous
        body = dict(event)
        body.pop("event_hash", None)
        event["event_hash"] = digest(body)
        previous = event["event_hash"]


def release(gate, contract, trace, artifact, *, source="source-1", session="session-1", **kwargs):
    return gate.release(
        contract,
        trace,
        artifact,
        source_id=source,
        destination=kwargs.pop("destination", DESTINATION),
        session_id=session,
        **kwargs,
    )


def evidence_response():
    nonce = "session-12345678"
    binding = digest({"identity": DESTINATION, "nonce": nonce})
    return nonce, {
        "identity": DESTINATION,
        "nonce": nonce,
        "binding": binding,
        "mode": "dstack-simulator",
        "evidence": {"report_data": "0x" + binding + "0" * 64},
    }


def execute(case: str, root: Path) -> tuple[str, str, str]:
    if case == "missing-principal":
        try:
            compile_plan(bundles()[:-1])
        except PolicyConflict as error:
            return "reject", "compiler", error.kind
        raise AssertionError("missing principal unexpectedly admitted")
    if case == "destination-conflict":
        constraints = bundles()
        constraints[0]["destinations"] = ["dstack:other"]
        try:
            compile_plan(constraints)
        except PolicyConflict as error:
            return "reject", "compiler", error.kind
        raise AssertionError("destination conflict unexpectedly admitted")

    contract, trace, artifact, gate = materials(
        root, quota=1 if case in {"quota-exhaustion", "crash-postcommit"} else 2
    )
    try:
        if case == "valid-release":
            envelope = release(gate, contract, trace, artifact)
            CloudGateway(DESTINATION, plan_hash=envelope["receipt"]["plan_hash"]).infer(envelope)
            return "accept", "cloud", "accepted"
        if case == "plan-replacement":
            contract["plan"]["destination"] = "dstack:other"
            release(gate, contract, trace, artifact, destination="dstack:other")
        elif case == "undeclared-input-state":
            trace.events[-1]["inputs"].append("f" * 64)
            rehash_trace(trace)
            release(gate, contract, trace, artifact)
        elif case == "undeclared-stage":
            trace.events[-1]["stage"] = "device.hidden-stage"
            rehash_trace(trace)
            release(gate, contract, trace, artifact)
        elif case == "measurement-substitution":
            trace.events[-1]["measurement"] = "attacker-declassifier"
            rehash_trace(trace)
            release(gate, contract, trace, artifact)
        elif case == "unauthorized-declassification":
            trace.events[-1]["label_out"] = "synthetic.public"
            rehash_trace(trace)
            release(gate, contract, trace, artifact)
        elif case == "schema-substitution":
            artifact["schema"] = "attacker.schema"
            release(gate, contract, trace, artifact)
        elif case == "destination-substitution":
            release(gate, contract, trace, artifact, destination="dstack:other")
        elif case == "artifact-tamper":
            envelope = release(gate, contract, trace, artifact)
            envelope["artifact"]["summary"] = "attacker replacement"
            CloudGateway(DESTINATION, plan_hash=envelope["receipt"]["plan_hash"]).infer(envelope)
        elif case == "session-mixup":
            envelope = release(gate, contract, trace, artifact)
            CloudGateway(
                DESTINATION,
                plan_hash=envelope["receipt"]["plan_hash"],
                expected_session_id="another-session",
            ).infer(envelope)
        elif case == "receipt-replay":
            envelope = release(gate, contract, trace, artifact)
            gateway = CloudGateway(DESTINATION, plan_hash=envelope["receipt"]["plan_hash"])
            gateway.infer(envelope)
            gateway.infer(envelope)
        elif case == "quota-exhaustion":
            release(gate, contract, trace, artifact)
            second_trace = copy.deepcopy(trace)
            second_artifact = dict(artifact, summary=artifact["summary"] + " second")
            second_trace.events[-1]["output_digest"] = digest(second_artifact)
            rehash_trace(second_trace)
            release(gate, contract, second_trace, second_artifact, session="session-2")
        elif case == "crash-precommit":
            try:
                release(
                    gate,
                    contract,
                    trace,
                    artifact,
                    fault_at="after-artifact-insert",
                )
            except FaultInjected:
                pass
            envelope = release(gate, contract, trace, artifact, session="session-retry")
            if envelope["receipt"]["counter"] != 1:
                raise AssertionError("precommit recovery did not restart at counter 1")
            return "recover-accept", "account", "transaction rolled back"
        elif case == "crash-postcommit":
            try:
                release(gate, contract, trace, artifact, fault_at="after-commit")
            except FaultInjected:
                pass
            release(gate, contract, trace, artifact, session="session-retry")
        elif case == "account-splitting":
            release(gate, contract, trace, artifact, source="shared-source")
            second, second_trace, second_artifact, second_gate = materials(
                root, quota=1, plan_id="different-plan-same-epoch"
            )
            second_gate.close()
            release(
                gate,
                second,
                second_trace,
                second_artifact,
                source="shared-source",
                session="session-2",
            )
        elif case.startswith("attestation-"):
            nonce, response = evidence_response()
            if case == "attestation-valid":
                expected_nonce = nonce
                expected_identity = DESTINATION
            elif case == "attestation-wrong-nonce":
                expected_nonce = "another-session"
                expected_identity = DESTINATION
            elif case == "attestation-wrong-destination":
                expected_nonce = nonce
                expected_identity = "dstack:other"
            else:
                response["evidence"]["report_data"] = "0x" + "f" * 128
                expected_nonce = nonce
                expected_identity = DESTINATION
            verify_attestation_response(
                response,
                expected_nonce=expected_nonce,
                expected_identity=expected_identity,
            )
            return "accept", "evidence verifier", "binding accepted"
        else:
            raise AssertionError(f"unknown case: {case}")
    except PolicyConflict as error:
        return "reject", "compiler", error.kind
    except ReleaseDenied as error:
        reason = str(error)
        if case.startswith("attestation-"):
            layer = "evidence verifier"
        elif case in {"artifact-tamper", "session-mixup", "receipt-replay"}:
            layer = "cloud verifier"
        elif case in {"quota-exhaustion", "crash-postcommit", "account-splitting"}:
            layer = "account"
        else:
            layer = "release gate"
        return "reject", layer, reason
    finally:
        gate.close()
    raise AssertionError(f"mutation unexpectedly accepted: {case}")


def manifest() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    files = [
        "openpcc_demo/core.py",
        "openpcc_demo/gateway_server.py",
        "benchmarks/enforcement_bench.py",
    ]
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/formal-rq2-enforcement.jsonl"),
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        output.write(
            json.dumps(
                {
                    "type": "metadata",
                    "benchmark": "rq2-reference-enforcement-v1",
                    "cases": list(CASES),
                    "repetitions_per_case": args.repetitions,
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
        for case in CASES:
            for repetition in range(args.repetitions):
                with tempfile.TemporaryDirectory(prefix="openpcc-rq2-") as temp:
                    started = time.perf_counter_ns()
                    outcome, layer, reason = execute(case, Path(temp))
                    duration = time.perf_counter_ns() - started
                output.write(
                    json.dumps(
                        {
                            "type": "sample",
                            "case": case,
                            "repetition": repetition,
                            "outcome": outcome,
                            "layer": layer,
                            "reason": reason,
                            "duration_ns": duration,
                            "formal_result": True,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
    print(args.output)


if __name__ == "__main__":
    main()
