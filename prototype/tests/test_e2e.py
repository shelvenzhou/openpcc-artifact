from __future__ import annotations

import copy

import pytest

from openpcc_demo import (
    CloudGateway,
    FaultInjected,
    PolicyConflict,
    ReleaseDenied,
    ReleaseGate,
    Trace,
    compile_candidate_plans,
    compile_plan,
    mock_model,
)
from openpcc_demo.core import DEMO_PLAN_HASH, digest, mac


DESTINATION = "dstack:openpcc-cloud-cpu-v1"


def candidate(candidate_id, destination, *, cost):
    return {
        "candidate_id": candidate_id,
        "purpose": "private-assistant-demo",
        "source_label": "synthetic.private",
        "output_label": "synthetic.summary",
        "output_schema": "openpcc.summary.v1",
        "declassifier": "mock-device-model-v1",
        "guarantee_class": "mock",
        "device_stage": "device.mock_model",
        "cloud_stage": "cloud.mock_model",
        "stages": ["device.mock_model", "cloud.mock_model"],
        "destination": destination,
        "cost": cost,
    }


def bundles(*, quota: int = 2):
    return [
        {
            "principal": principal,
            "constraint_id": f"{principal}.v1",
            "destinations": [DESTINATION],
            "max_releases": quota,
            "required_stages": ["device.mock_model", "cloud.mock_model"],
        }
        for principal in ("user", "developer", "platform", "model_provider")
    ]


def test_candidate_compiler_selects_lowest_cost_admissible_plan():
    constraints = bundles()
    candidates = [
        candidate("slow", DESTINATION, cost=10),
        candidate("fast", DESTINATION, cost=1),
        candidate("wrong-destination", "dstack:other", cost=0),
    ]
    contract = compile_candidate_plans(candidates, constraints)
    assert contract["plan"]["candidate_id"] == "fast"
    assert contract["admissible_plan_count"] == 2


def test_candidate_compiler_returns_minimum_cross_principal_conflict():
    destinations = ["dstack:a", "dstack:b"]
    constraints = bundles()
    for bundle in constraints:
        bundle["destinations"] = destinations
        bundle["required_stages"] = []
    constraints[0]["destinations"] = ["dstack:a"]
    constraints[2]["destinations"] = ["dstack:b"]
    candidates = [
        candidate("a", "dstack:a", cost=1),
        candidate("b", "dstack:b", cost=1),
    ]
    with pytest.raises(PolicyConflict) as error:
        compile_candidate_plans(candidates, constraints)
    assert set(error.value.constraint_ids) == {
        constraints[0]["constraint_id"],
        constraints[2]["constraint_id"],
    }


def valid_release(tmp_path, *, quota: int = 2):
    contract = compile_plan(bundles(quota=quota))
    plan_hash = contract["certificate"]["plan_hash"]
    trace = Trace(plan_hash)
    prompt = "Summarize a private synthetic calendar without exposing raw events"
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
    gate = ReleaseGate(tmp_path / "gate.sqlite")
    envelope = gate.release(
        contract,
        trace,
        artifact,
        source_id="calendar:test-fixture-1",
        destination=DESTINATION,
        session_id="session-1",
    )
    return gate, contract, trace, artifact, envelope


def rehash_trace(trace):
    previous = "0" * 64
    for index, event in enumerate(trace.events):
        event["seq"] = index
        event["prev"] = previous
        body = dict(event)
        body.pop("event_hash", None)
        event["event_hash"] = digest(body)
        previous = event["event_hash"]


def test_positive_e2e(tmp_path):
    gate, _, _, _, envelope = valid_release(tmp_path)
    gateway = CloudGateway(DESTINATION, plan_hash=envelope["receipt"]["plan_hash"])
    response = gateway.infer(envelope)
    assert response["accepted"] is True
    assert response["result"]["placement"] == "dstack-tdx"
    gate.close()


def test_positive_compact_phone_envelope(tmp_path):
    gate, _, _, _, envelope = valid_release(tmp_path)
    compact = {
        "artifact": envelope["artifact"],
        "receipt": envelope["receipt"],
        "receipt_mac": envelope["receipt_mac"],
    }
    response = CloudGateway(
        DESTINATION, plan_hash=envelope["receipt"]["plan_hash"]
    ).infer_compact(compact)
    assert response["accepted"] is True
    gate.close()


def test_avf_pvm_compact_wire_fixture():
    """Matches the compact JSON emitted by the protected Microdroid payload."""
    prompt = "Summarize why AVF is useful for private on-device model execution."
    artifact = {
        "placement": "avf-pvm",
        "schema": "openpcc.summary.v1",
        "summary": f"mock:{prompt}",
    }
    trace = {
        "artifact_digest": digest(artifact),
        "declassifier": "mock-device-model-v1",
        "label_in": "synthetic.private",
        "label_out": "synthetic.summary",
        "plan_hash": DEMO_PLAN_HASH,
        "prompt_digest": __import__("hashlib").sha256(prompt.encode()).hexdigest(),
        "stage": "device.mock_model",
    }
    account = {
        "plan_hash": DEMO_PLAN_HASH,
        "purpose": "private-assistant-demo",
        "source_id": "synthetic:phone-demo-1",
    }
    receipt = {
        "account_key": digest(account),
        "artifact_digest": digest(artifact),
        "attestation_mode": "avf-testing",
        "counter": 1,
        "destination": DESTINATION,
        "plan_hash": DEMO_PLAN_HASH,
        "session_id": "avf-wire-fixture-session",
        "trace_hash": digest(trace),
        "version": 1,
    }
    envelope = {
        "artifact": artifact,
        "receipt": receipt,
        "receipt_mac": mac(b"openpcc-avf-testing-key-v1", receipt),
    }

    response = CloudGateway(DESTINATION).infer_compact(envelope)
    assert response["accepted"] is True
    assert response["result"]["placement"] == "dstack-tdx"


def test_simulator_evidence_is_not_reported_as_tdx(tmp_path):
    gate, _, _, _, envelope = valid_release(tmp_path)
    response = CloudGateway(
        DESTINATION,
        evidence_mode="dstack-simulator",
        plan_hash=envelope["receipt"]["plan_hash"],
    ).infer(envelope)
    assert response["attestation_mode"] == "dstack-simulator"
    assert response["result"]["placement"] == "cloud-mock"
    gate.close()


def test_policy_conflict_on_empty_destination_intersection():
    constraints = bundles()
    constraints[0]["destinations"] = ["dstack:other"]
    with pytest.raises(PolicyConflict, match="empty destination intersection"):
        compile_plan(constraints)


def test_destination_substitution_is_denied(tmp_path):
    contract = compile_plan(bundles())
    trace = Trace(contract["certificate"]["plan_hash"])
    artifact = mock_model("private", placement="avf-pvm")
    trace.append(
        event_type="declassify",
        stage="device.mock_model",
        inputs=[],
        output=artifact,
        label_in=["synthetic.private"],
        label_out="synthetic.summary",
        measurement="mock-device-model-v1",
    )
    gate = ReleaseGate(tmp_path / "gate.sqlite")
    with pytest.raises(ReleaseDenied, match="destination substitution"):
        gate.release(
            contract,
            trace,
            artifact,
            source_id="source-1",
            destination="dstack:attacker",
            session_id="session-1",
        )
    gate.close()


def test_undeclared_stage_is_denied(tmp_path):
    gate, contract, trace, artifact, _ = valid_release(tmp_path)
    trace.events[-1]["stage"] = "device.hidden_state_reader"
    with pytest.raises(ReleaseDenied, match="tampered trace event|undeclared stage"):
        gate.release(
            contract,
            trace,
            artifact,
            source_id="source-2",
            destination=DESTINATION,
            session_id="session-2",
        )
    gate.close()


def test_artifact_tampering_is_denied_by_cloud(tmp_path):
    gate, _, _, _, envelope = valid_release(tmp_path)
    envelope["artifact"]["summary"] = "attacker replacement"
    with pytest.raises(ReleaseDenied, match="artifact tampering"):
        CloudGateway(
            DESTINATION, plan_hash=envelope["receipt"]["plan_hash"]
        ).infer(envelope)
    gate.close()


def test_receipt_replay_is_denied_by_cloud(tmp_path):
    gate, _, _, _, envelope = valid_release(tmp_path)
    gateway = CloudGateway(DESTINATION, plan_hash=envelope["receipt"]["plan_hash"])
    gateway.infer(envelope)
    with pytest.raises(ReleaseDenied, match="receipt replay"):
        gateway.infer(envelope)
    gate.close()


def test_quota_exhaustion_is_denied(tmp_path):
    gate, contract, trace, artifact, _ = valid_release(tmp_path, quota=1)
    second_trace = copy.deepcopy(trace)
    second_artifact = dict(artifact, summary=artifact["summary"] + " second")
    second_trace.events[-1]["output_digest"] = __import__(
        "openpcc_demo.core", fromlist=["digest"]
    ).digest(second_artifact)
    body = dict(second_trace.events[-1])
    body.pop("event_hash")
    second_trace.events[-1]["event_hash"] = __import__(
        "openpcc_demo.core", fromlist=["digest"]
    ).digest(body)
    with pytest.raises(ReleaseDenied, match="quota exhausted"):
        gate.release(
            contract,
            second_trace,
            second_artifact,
            source_id="calendar:test-fixture-1",
            destination=DESTINATION,
            session_id="session-2",
        )
    gate.close()


def test_plan_replacement_is_denied(tmp_path):
    gate, contract, trace, artifact, _ = valid_release(tmp_path)
    contract["plan"]["destination"] = "dstack:other"
    with pytest.raises(ReleaseDenied, match="plan hash mismatch"):
        gate.release(
            contract,
            trace,
            artifact,
            source_id="source-plan-replacement",
            destination="dstack:other",
            session_id="session-2",
        )
    gate.close()


def test_invalid_plan_certificate_is_denied(tmp_path):
    gate, contract, trace, artifact, _ = valid_release(tmp_path)
    contract["certificate_mac"] = "0" * 64
    with pytest.raises(ReleaseDenied, match="invalid plan certificate"):
        gate.release(
            contract,
            trace,
            artifact,
            source_id="source-invalid-certificate",
            destination=DESTINATION,
            session_id="session-2",
        )
    gate.close()


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("measurement", "attacker-declassifier", "unmeasured declassifier"),
        ("label_out", "synthetic.public", "unauthorized label transition"),
    ],
)
def test_declassifier_mutations_are_denied(tmp_path, field, value, reason):
    gate, contract, trace, artifact, _ = valid_release(tmp_path)
    trace.events[-1][field] = value
    rehash_trace(trace)
    with pytest.raises(ReleaseDenied, match=reason):
        gate.release(
            contract,
            trace,
            artifact,
            source_id=f"source-{field}",
            destination=DESTINATION,
            session_id="session-2",
        )
    gate.close()


def test_undeclared_input_or_state_is_denied(tmp_path):
    gate, contract, trace, artifact, _ = valid_release(tmp_path)
    trace.events[-1]["inputs"].append("f" * 64)
    rehash_trace(trace)
    with pytest.raises(ReleaseDenied, match="undeclared input or state"):
        gate.release(
            contract,
            trace,
            artifact,
            source_id="source-hidden-state",
            destination=DESTINATION,
            session_id="session-2",
        )
    gate.close()


def test_output_schema_substitution_is_denied(tmp_path):
    gate, contract, trace, artifact, _ = valid_release(tmp_path)
    artifact["schema"] = "attacker.schema"
    with pytest.raises(ReleaseDenied, match="output schema mismatch"):
        gate.release(
            contract,
            trace,
            artifact,
            source_id="source-schema",
            destination=DESTINATION,
            session_id="session-2",
        )
    gate.close()


def test_session_mixup_is_denied_by_cloud(tmp_path):
    gate, _, _, _, envelope = valid_release(tmp_path)
    gateway = CloudGateway(
        DESTINATION,
        plan_hash=envelope["receipt"]["plan_hash"],
        expected_session_id="session-expected",
    )
    with pytest.raises(ReleaseDenied, match="receipt session mismatch"):
        gateway.infer(envelope)
    gate.close()


@pytest.mark.parametrize("fault_at", ["after-account-update", "after-artifact-insert"])
def test_precommit_fault_rolls_back_atomically(tmp_path, fault_at):
    gate, contract, trace, artifact, _ = valid_release(tmp_path)
    source_id = f"source-fault-{fault_at}"
    with pytest.raises(FaultInjected, match=fault_at):
        gate.release(
            contract,
            trace,
            artifact,
            source_id=source_id,
            destination=DESTINATION,
            session_id="session-fault",
            fault_at=fault_at,
        )
    envelope = gate.release(
        contract,
        trace,
        artifact,
        source_id=source_id,
        destination=DESTINATION,
        session_id="session-retry",
    )
    assert envelope["receipt"]["counter"] == 1
    gate.close()


def test_postcommit_fault_consumes_release_fail_closed(tmp_path):
    gate, contract, trace, artifact, _ = valid_release(tmp_path, quota=1)
    with pytest.raises(FaultInjected, match="after-commit"):
        gate.release(
            contract,
            trace,
            artifact,
            source_id="source-postcommit",
            destination=DESTINATION,
            session_id="session-fault",
            fault_at="after-commit",
        )
    with pytest.raises(ReleaseDenied, match="quota exhausted"):
        gate.release(
            contract,
            trace,
            artifact,
            source_id="source-postcommit",
            destination=DESTINATION,
            session_id="session-retry",
        )
    gate.close()


def test_equivalent_plan_hashes_share_source_scoped_account(tmp_path):
    first = compile_plan(bundles(quota=1), plan_id="plan-a")
    second = compile_plan(bundles(quota=1), plan_id="plan-b")
    gate = ReleaseGate(tmp_path / "gate.sqlite")

    def trace_for(contract, prompt):
        trace = Trace(contract["certificate"]["plan_hash"])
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
        return trace, artifact

    trace_a, artifact_a = trace_for(first, "first")
    gate.release(
        first,
        trace_a,
        artifact_a,
        source_id="shared-source",
        destination=DESTINATION,
        session_id="session-a",
    )
    trace_b, artifact_b = trace_for(second, "second")
    with pytest.raises(ReleaseDenied, match="quota exhausted"):
        gate.release(
            second,
            trace_b,
            artifact_b,
            source_id="shared-source",
            destination=DESTINATION,
            session_id="session-b",
        )
    gate.close()
