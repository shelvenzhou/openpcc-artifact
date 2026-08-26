# OpenPCC minimal end-to-end prototype

This directory fixes the protocol and enforcement behavior before the same
wire format is moved into the Android AVF payload and dstack TDX workload.

## Mock boundary

The first vertical slice deliberately mocks both model implementations, AVF
RKP evidence (testing attestation is used), and session-key provisioning. It
does not mock plan compilation, trace chaining, plan--trace conformance,
destination binding, persistent release accounting, receipt integrity, or
cloud-side replay rejection.

The HMAC keys in `core.py` are test fixtures. They demonstrate receipt and
binding mechanics but are not a production trust root.

## Current integration status

The release logic also runs in a protected Microdroid payload built on an
anonymous remote host. The exact benchmark source snapshot is retained under
`android/avf-demo/` and identified by hashes in the formal result.

The Android host sends the compact artifact/receipt envelope over an
ADB-reversed port to this gateway; the formal collection used a local gateway
to avoid WAN noise. The dstack SDK socket path is
integrated and has been exercised with dstack simulator evidence. The artifact
uses this only to validate API and binding compatibility; hardware TDX
isolation remains an inherited deployment assumption. Simulator evidence is
reported as `dstack-simulator`, never as `dstack-tdx`.

## Run

```bash
uv run --group dev pytest -q
```

Run the cloud verifier locally (it reports mock attestation when the dstack
socket is absent):

```bash
uv run python -m openpcc_demo.gateway_server --port 8080
curl 'http://127.0.0.1:8080/attestation?nonce=12345678'
```

`cloud/docker-compose.yaml` mounts `/var/run/dstack.sock`; inside a dstack CVM,
the same endpoint returns a TDX quote whose report data binds the caller nonce
to `dstack:openpcc-cloud-cpu-v1`.

## Evaluation fixtures

The versioned Calendar structural and Messages empirical workload/policy
fixtures live in `benchmarks/fixtures/`. They contain four candidate plans,
four principal bundles, ten predefined policy scenarios, metrics, and expected
compiler outcomes. See `benchmarks/README.md` for validation and dry-run
commands. These are experiment inputs, not benchmark results.
