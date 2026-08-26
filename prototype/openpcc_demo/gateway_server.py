from __future__ import annotations

import argparse
import json
import os
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

from .core import CloudGateway, ReleaseDenied, canonical_json, digest


DEFAULT_IDENTITY = "dstack:openpcc-cloud-cpu-v1"
DSTACK_SOCKET = "/var/run/dstack.sock"


def verify_attestation_response(
    response: dict,
    *,
    expected_nonce: str,
    expected_identity: str,
) -> str:
    """Verify the protocol binding carried by mock or simulator evidence.

    This checks freshness and endpoint binding only. It deliberately does not
    interpret a simulator response as a hardware TDX verdict.
    """
    if response.get("nonce") != expected_nonce:
        raise ReleaseDenied("attestation nonce mismatch")
    if response.get("identity") != expected_identity:
        raise ReleaseDenied("attestation destination mismatch")
    expected = digest({"identity": expected_identity, "nonce": expected_nonce})
    if response.get("binding") != expected:
        raise ReleaseDenied("attestation binding mismatch")

    evidence = response.get("evidence")
    if not isinstance(evidence, dict):
        raise ReleaseDenied("missing attestation evidence")
    report_data = evidence.get("report_data")
    if report_data is None and isinstance(evidence.get("quote"), dict):
        report_data = evidence["quote"].get("report_data")
    if not isinstance(report_data, str):
        raise ReleaseDenied("missing report data")
    normalized = report_data.removeprefix("0x").lower()
    if not normalized.startswith(expected):
        raise ReleaseDenied("report data binding mismatch")
    suffix = normalized[len(expected) :]
    if suffix and (len(suffix) != 64 or set(suffix) != {"0"}):
        raise ReleaseDenied("unexpected report data suffix")
    return response.get("mode", "unknown")


def _dstack_quote(report_data: bytes) -> dict:
    encoded = "0x" + report_data.hex()
    target = f"/GetQuote?report_data={quote(encoded)}"
    request = (
        f"GET {target} HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Connection: close\r\n\r\n"
    ).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(15)
        client.connect(DSTACK_SOCKET)
        client.sendall(request)
        response = bytearray()
        while True:
            chunk = client.recv(64 * 1024)
            if not chunk:
                break
            response.extend(chunk)
    head, separator, body = bytes(response).partition(b"\r\n\r\n")
    if not separator or b" 200 " not in head.split(b"\r\n", 1)[0]:
        raise RuntimeError("dstack GetQuote returned a non-200 response")
    return json.loads(body)


class GatewayHandler(BaseHTTPRequestHandler):
    gateway: CloudGateway

    def _json(self, status: int, body: dict) -> None:
        payload = canonical_json(body)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/healthz":
            self._json(200, {"ok": True, "identity": self.gateway.identity})
            return
        if parsed.path != "/attestation":
            self._json(404, {"error": "not found"})
            return
        nonce = parse_qs(parsed.query).get("nonce", [""])[0]
        if not 8 <= len(nonce) <= 256:
            self._json(400, {"error": "nonce must be 8..256 characters"})
            return
        binding = digest({"identity": self.gateway.identity, "nonce": nonce})
        if os.path.exists(DSTACK_SOCKET):
            try:
                evidence = _dstack_quote(bytes.fromhex(binding))
                mode = self.gateway.evidence_mode
            except Exception as error:
                self._json(503, {"error": f"GetQuote failed: {error}"})
                return
        else:
            evidence = {"testing_only": True, "report_data": binding}
            mode = "mock-no-dstack-socket"
        self._json(
            200,
            {
                "identity": self.gateway.identity,
                "nonce": nonce,
                "binding": binding,
                "mode": mode,
                "evidence": evidence,
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/infer":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("invalid request size")
            envelope = json.loads(self.rfile.read(length))
            if "plan" in envelope:
                response = self.gateway.infer(envelope)
            else:
                response = self.gateway.infer_compact(envelope)
            self._json(200, response)
        except ReleaseDenied as error:
            self._json(403, {"error": str(error)})
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            self._json(400, {"error": str(error)})

    def log_message(self, format: str, *args) -> None:
        print(f"gateway {self.address_string()} {format % args}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--identity", default=os.getenv("OPENPCC_DESTINATION", DEFAULT_IDENTITY)
    )
    args = parser.parse_args()
    evidence_mode = os.getenv(
        "OPENPCC_EVIDENCE_MODE",
        "dstack-tdx" if os.path.exists(DSTACK_SOCKET) else "mock-no-dstack-socket",
    )
    GatewayHandler.gateway = CloudGateway(args.identity, evidence_mode=evidence_mode)
    server = ThreadingHTTPServer((args.host, args.port), GatewayHandler)
    print(f"OpenPCC gateway listening on {args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
