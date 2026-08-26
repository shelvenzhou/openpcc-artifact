from __future__ import annotations

import copy

import pytest

from openpcc_demo import ReleaseDenied
from openpcc_demo.core import digest
from openpcc_demo.gateway_server import verify_attestation_response


IDENTITY = "dstack:openpcc-cloud-cpu-v1"
NONCE = "session-12345678"


def valid_response():
    binding = digest({"identity": IDENTITY, "nonce": NONCE})
    return {
        "identity": IDENTITY,
        "nonce": NONCE,
        "binding": binding,
        "mode": "dstack-simulator",
        "evidence": {"report_data": "0x" + binding + "0" * 64},
    }


def test_valid_simulator_binding_is_accepted():
    assert (
        verify_attestation_response(
            valid_response(), expected_nonce=NONCE, expected_identity=IDENTITY
        )
        == "dstack-simulator"
    )


def test_wrong_nonce_is_rejected():
    with pytest.raises(ReleaseDenied, match="nonce mismatch"):
        verify_attestation_response(
            valid_response(),
            expected_nonce="different-session",
            expected_identity=IDENTITY,
        )


def test_wrong_destination_is_rejected():
    with pytest.raises(ReleaseDenied, match="destination mismatch"):
        verify_attestation_response(
            valid_response(), expected_nonce=NONCE, expected_identity="dstack:other"
        )


def test_tampered_report_data_is_rejected():
    response = copy.deepcopy(valid_response())
    response["evidence"]["report_data"] = "0x" + "f" * 128
    with pytest.raises(ReleaseDenied, match="report data binding mismatch"):
        verify_attestation_response(
            response, expected_nonce=NONCE, expected_identity=IDENTITY
        )
