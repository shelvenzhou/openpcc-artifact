from __future__ import annotations

import hashlib
import hmac
import itertools
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DEVICE_TEST_KEY = b"openpcc-avf-testing-key-v1"
COMPILER_TEST_KEY = b"openpcc-compiler-testing-key-v1"
DEMO_PLAN_HASH = "6ea0e4f64bd76ae3e6d066dd7f6315fa65c1e536bed86e348bef4a2f5997a038"


class PolicyConflict(ValueError):
    def __init__(
        self,
        message: str,
        constraint_ids: Iterable[str] = (),
        *,
        kind: str = "constraint-conflict",
        missing_principals: Iterable[str] = (),
        extra_principals: Iterable[str] = (),
    ):
        super().__init__(message)
        self.constraint_ids = tuple(constraint_ids)
        self.kind = kind
        self.missing_principals = tuple(missing_principals)
        self.extra_principals = tuple(extra_principals)


class ReleaseDenied(ValueError):
    pass


class FaultInjected(RuntimeError):
    pass


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def digest(value: Any) -> str:
    payload = value if isinstance(value, bytes) else canonical_json(value)
    return hashlib.sha256(payload).hexdigest()


def mac(key: bytes, value: Any) -> str:
    return hmac.new(key, canonical_json(value), hashlib.sha256).hexdigest()


def verify_mac(key: bytes, value: Any, signature: str) -> bool:
    return hmac.compare_digest(mac(key, value), signature)


def compile_plan(
    bundles: Iterable[dict[str, Any]],
    *,
    plan_id: str = "openpcc-e2e-v1",
) -> dict[str, Any]:
    bundles = list(bundles)
    principals = {bundle["principal"] for bundle in bundles}
    required = {"user", "developer", "platform", "model_provider"}
    if principals != required:
        missing = sorted(required - principals)
        extra = sorted(principals - required)
        raise PolicyConflict(
            f"principal mismatch: missing={missing}, extra={extra}",
            kind="principal-mismatch",
            missing_principals=missing,
            extra_principals=extra,
        )

    destination_sets = [set(bundle["destinations"]) for bundle in bundles]
    destinations = set.intersection(*destination_sets)
    if not destinations:
        conflicts = sorted(bundle["constraint_id"] for bundle in bundles)
        raise PolicyConflict(f"empty destination intersection: {conflicts}")

    quotas = [int(bundle["max_releases"]) for bundle in bundles]
    if any(quota < 1 for quota in quotas):
        raise PolicyConflict("a mandatory principal denied all releases")

    required_stages = sorted(
        set().union(*(set(bundle.get("required_stages", [])) for bundle in bundles))
    )
    plan = {
        "version": 1,
        "plan_id": plan_id,
        "purpose": "private-assistant-demo",
        "source_label": "synthetic.private",
        "output_label": "synthetic.summary",
        "output_schema": "openpcc.summary.v1",
        "declassifier": "mock-device-model-v1",
        "declassifier_class": "mock",
        "device_stage": "device.mock_model",
        "cloud_stage": "cloud.mock_model",
        "destination": sorted(destinations)[0],
        "max_releases": min(quotas),
        "policy_epoch": "policy-epoch-v1",
        "required_stages": required_stages,
        "mock_boundaries": [
            "device_model",
            "cloud_model",
            "avf_testing_attestation",
            "session_key_provisioning",
        ],
    }
    policy_hashes = {
        bundle["principal"]: digest(bundle) for bundle in sorted(bundles, key=lambda x: x["principal"])
    }
    certificate = {
        "plan_hash": digest(plan),
        "policy_hashes": policy_hashes,
        "version": 1,
    }
    return {
        "plan": plan,
        "certificate": certificate,
        "certificate_mac": mac(COMPILER_TEST_KEY, certificate),
    }


def compile_candidate_plans(
    candidates: Iterable[dict[str, Any]],
    bundles: Iterable[dict[str, Any]],
    *,
    plan_id: str = "openpcc-candidate-v1",
) -> dict[str, Any]:
    """Compile a lowest-cost candidate satisfying every principal bundle.

    This is the benchmarkable reference compiler. It deliberately keeps the
    policy vocabulary small and typed; workload fixtures may not add an
    unrecognized candidate field and then assume it was enforced.
    """
    candidates = list(candidates)
    bundles = list(bundles)
    if not candidates:
        raise PolicyConflict("no candidate plans", kind="no-candidates")

    principals = {bundle["principal"] for bundle in bundles}
    required = {"user", "developer", "platform", "model_provider"}
    if principals != required:
        missing = sorted(required - principals)
        extra = sorted(principals - required)
        raise PolicyConflict(
            f"principal mismatch: missing={missing}, extra={extra}",
            kind="principal-mismatch",
            missing_principals=missing,
            extra_principals=extra,
        )

    admissible = [
        candidate
        for candidate in candidates
        if all(_candidate_satisfies(candidate, bundle) for bundle in bundles)
    ]
    if not admissible:
        conflict = _minimum_conflict(candidates, bundles)
        raise PolicyConflict(
            f"no admissible candidate: {[bundle['constraint_id'] for bundle in conflict]}",
            [bundle["constraint_id"] for bundle in conflict],
            kind="no-admissible-plan",
        )

    selected = min(admissible, key=lambda value: (value.get("cost", 0), value["candidate_id"]))
    plan = {
        "version": 1,
        "plan_id": plan_id,
        "candidate_id": selected["candidate_id"],
        "purpose": selected["purpose"],
        "source_label": selected["source_label"],
        "output_label": selected["output_label"],
        "output_schema": selected["output_schema"],
        "declassifier": selected["declassifier"],
        "guarantee_class": selected["guarantee_class"],
        "device_stage": selected["device_stage"],
        "cloud_stage": selected["cloud_stage"],
        "stages": list(selected["stages"]),
        "destination": selected["destination"],
        "max_releases": min(int(bundle["max_releases"]) for bundle in bundles),
        "policy_epoch": "policy-epoch-v1",
    }
    policy_hashes = {
        bundle["principal"]: digest(bundle)
        for bundle in sorted(bundles, key=lambda value: value["principal"])
    }
    certificate = {
        "plan_hash": digest(plan),
        "policy_hashes": policy_hashes,
        "version": 1,
    }
    return {
        "plan": plan,
        "certificate": certificate,
        "certificate_mac": mac(COMPILER_TEST_KEY, certificate),
        "admissible_plan_count": len(admissible),
    }


def _candidate_satisfies(candidate: dict[str, Any], bundle: dict[str, Any]) -> bool:
    if bundle.get("deny", False) or int(bundle["max_releases"]) < 1:
        return False
    if candidate["destination"] not in bundle["destinations"]:
        return False
    if candidate["output_schema"] not in bundle.get(
        "output_schemas", [candidate["output_schema"]]
    ):
        return False
    if candidate["declassifier"] not in bundle.get(
        "declassifiers", [candidate["declassifier"]]
    ):
        return False
    if candidate["purpose"] not in bundle.get("purposes", [candidate["purpose"]]):
        return False
    return set(bundle.get("required_stages", ())).issubset(candidate["stages"])


def _minimum_conflict(
    candidates: list[dict[str, Any]], bundles: list[dict[str, Any]]
) -> tuple[dict[str, Any], ...]:
    ordered = sorted(bundles, key=lambda value: value["constraint_id"])
    for size in range(1, len(ordered) + 1):
        for subset in itertools.combinations(ordered, size):
            if not any(
                all(_candidate_satisfies(candidate, bundle) for bundle in subset)
                for candidate in candidates
            ):
                return subset
    return tuple(ordered)


@dataclass
class Trace:
    plan_hash: str

    def __post_init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def append(
        self,
        *,
        event_type: str,
        stage: str,
        inputs: list[str],
        output: Any,
        label_in: list[str],
        label_out: str,
        measurement: str,
    ) -> dict[str, Any]:
        event = {
            "seq": len(self.events),
            "prev": self.events[-1]["event_hash"] if self.events else "0" * 64,
            "plan_hash": self.plan_hash,
            "event_type": event_type,
            "stage": stage,
            "inputs": inputs,
            "output_digest": digest(output),
            "label_in": label_in,
            "label_out": label_out,
            "measurement": measurement,
        }
        event["event_hash"] = digest(event)
        self.events.append(event)
        return event

    @property
    def trace_hash(self) -> str:
        return digest(self.events)


def mock_model(prompt: str, *, placement: str) -> dict[str, str]:
    words = " ".join(prompt.strip().split()).split(" ")
    summary = " ".join(words[: min(12, len(words))])
    return {
        "schema": "openpcc.summary.v1",
        "placement": placement,
        "summary": f"mock:{summary}",
    }


class ReleaseGate:
    def __init__(self, state_db: str | Path, *, key: bytes = DEVICE_TEST_KEY):
        self.key = key
        self.db = sqlite3.connect(state_db)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS accounts (
                account_key TEXT PRIMARY KEY,
                counter INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS released_artifacts (
                account_key TEXT NOT NULL,
                artifact_digest TEXT NOT NULL,
                PRIMARY KEY (account_key, artifact_digest)
            );
            """
        )

    def close(self) -> None:
        self.db.close()

    def release(
        self,
        contract: dict[str, Any],
        trace: Trace,
        artifact: dict[str, Any],
        *,
        source_id: str,
        destination: str,
        session_id: str,
        user_id: str = "user-test",
        fault_at: str | None = None,
    ) -> dict[str, Any]:
        plan = contract["plan"]
        certificate = contract["certificate"]
        if not verify_mac(
            COMPILER_TEST_KEY, certificate, contract["certificate_mac"]
        ):
            raise ReleaseDenied("invalid plan certificate")
        if certificate["plan_hash"] != digest(plan):
            raise ReleaseDenied("plan hash mismatch")
        if trace.plan_hash != certificate["plan_hash"]:
            raise ReleaseDenied("trace belongs to another plan")
        if destination != plan["destination"]:
            raise ReleaseDenied("destination substitution")
        if artifact.get("schema") != plan["output_schema"]:
            raise ReleaseDenied("output schema mismatch")
        self._verify_trace(plan, trace, artifact)

        artifact_digest = digest(artifact)
        account_key = digest(
            {
                "source_id": source_id,
                "user_id": user_id,
                "purpose": plan["purpose"],
                "policy_epoch": plan["policy_epoch"],
            }
        )
        try:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT counter FROM accounts WHERE account_key = ?", (account_key,)
            ).fetchone()
            counter = 0 if row is None else int(row[0])
            if counter >= int(plan["max_releases"]):
                raise ReleaseDenied("quota exhausted")
            if self.db.execute(
                "SELECT 1 FROM released_artifacts WHERE account_key = ? AND artifact_digest = ?",
                (account_key, artifact_digest),
            ).fetchone():
                raise ReleaseDenied("artifact replay")
            counter += 1
            self.db.execute(
                "INSERT INTO accounts(account_key, counter) VALUES(?, ?) "
                "ON CONFLICT(account_key) DO UPDATE SET counter=excluded.counter",
                (account_key, counter),
            )
            if fault_at == "after-account-update":
                raise FaultInjected(fault_at)
            self.db.execute(
                "INSERT INTO released_artifacts(account_key, artifact_digest) VALUES(?, ?)",
                (account_key, artifact_digest),
            )
            if fault_at == "after-artifact-insert":
                raise FaultInjected(fault_at)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        if fault_at == "after-commit":
            raise FaultInjected(fault_at)

        receipt_body = {
            "version": 1,
            "plan_hash": certificate["plan_hash"],
            "trace_hash": trace.trace_hash,
            "artifact_digest": artifact_digest,
            "destination": destination,
            "session_id": session_id,
            "account_key": account_key,
            "counter": counter,
            "attestation_mode": "avf-testing",
        }
        return {
            "plan": plan,
            "artifact": artifact,
            "trace": trace.events,
            "receipt": receipt_body,
            "receipt_mac": mac(self.key, receipt_body),
        }

    @staticmethod
    def _verify_trace(
        plan: dict[str, Any], trace: Trace, artifact: dict[str, Any]
    ) -> None:
        if not trace.events:
            raise ReleaseDenied("empty trace")
        expected_prev = "0" * 64
        allowed_stages = {"device.source", plan["device_stage"]}
        produced: set[str] = set()
        for index, event in enumerate(trace.events):
            if event["seq"] != index or event["prev"] != expected_prev:
                raise ReleaseDenied("broken trace chain")
            body = dict(event)
            claimed_hash = body.pop("event_hash")
            if claimed_hash != digest(body):
                raise ReleaseDenied("tampered trace event")
            if event["stage"] not in allowed_stages:
                raise ReleaseDenied("undeclared stage")
            if event["plan_hash"] != trace.plan_hash:
                raise ReleaseDenied("mixed-plan trace")
            if event["stage"] == "device.source":
                if event["inputs"]:
                    raise ReleaseDenied("source has undeclared input")
                if event["label_out"] != plan["source_label"]:
                    raise ReleaseDenied("source label mismatch")
            else:
                if not event["inputs"]:
                    raise ReleaseDenied("stage omitted declared input")
                if not set(event["inputs"]).issubset(produced):
                    raise ReleaseDenied("undeclared input or state")
            produced.add(event["output_digest"])
            expected_prev = claimed_hash
        final = trace.events[-1]
        if final["stage"] != plan["device_stage"]:
            raise ReleaseDenied("missing device stage")
        if final["measurement"] != plan["declassifier"]:
            raise ReleaseDenied("unmeasured declassifier")
        if final["label_out"] != plan["output_label"]:
            raise ReleaseDenied("unauthorized label transition")
        if final["output_digest"] != digest(artifact):
            raise ReleaseDenied("artifact is not trace output")


class CloudGateway:
    def __init__(
        self,
        identity: str,
        *,
        key: bytes = DEVICE_TEST_KEY,
        plan_hash: str = DEMO_PLAN_HASH,
        evidence_mode: str = "dstack-tdx",
        expected_session_id: str | None = None,
    ):
        self.identity = identity
        self.key = key
        self.plan_hash = plan_hash
        self.evidence_mode = evidence_mode
        self.expected_session_id = expected_session_id
        self.seen_receipts: set[str] = set()

    def infer(self, envelope: dict[str, Any]) -> dict[str, Any]:
        if digest(envelope["plan"]) != self.plan_hash:
            raise ReleaseDenied("gateway does not recognize plan")
        return self.infer_compact(envelope)

    def infer_compact(self, envelope: dict[str, Any]) -> dict[str, Any]:
        receipt = envelope["receipt"]
        if not verify_mac(self.key, receipt, envelope["receipt_mac"]):
            raise ReleaseDenied("invalid release receipt")
        if receipt["destination"] != self.identity:
            raise ReleaseDenied("receipt targets another destination")
        if receipt["plan_hash"] != self.plan_hash:
            raise ReleaseDenied("receipt plan mismatch")
        if (
            self.expected_session_id is not None
            and receipt["session_id"] != self.expected_session_id
        ):
            raise ReleaseDenied("receipt session mismatch")
        if receipt["artifact_digest"] != digest(envelope["artifact"]):
            raise ReleaseDenied("artifact tampering")
        receipt_id = digest(receipt)
        if receipt_id in self.seen_receipts:
            raise ReleaseDenied("receipt replay")
        self.seen_receipts.add(receipt_id)
        placement = "dstack-tdx" if self.evidence_mode == "dstack-tdx" else "cloud-mock"
        result = mock_model(envelope["artifact"]["summary"], placement=placement)
        return {
            "accepted": True,
            "result": result,
            "destination": self.identity,
            "attestation_mode": self.evidence_mode,
        }
