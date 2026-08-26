# AVF-to-cloud E2E evidence — 2026-08-26

## Scope

This run validates the system wiring with both model computations mocked. It
does not claim a production attestation or key-provisioning path, and the
cloud gateway in this run is a host container rather than a TDX CVM.

## Observed phone run

- Device: OnePlus PLK110, Android 16 / API 36.
- Android Virtualization Framework launched protected VM `local_model_vm`
  with CID 2053.
- Microdroid booted the updated native payload and opened vsock port 5000.
- The Android host fetched cloud evidence through the ADB-reversed local port
  and SSH tunnel. The gateway reported `mock-no-dstack-socket`.
- The pVM executed `mock-device-model`, bound the fixed plan hash, emitted a
  labeled `openpcc.summary.v1` artifact, and advanced its encrypted-storage
  release counter to 1.
- The pVM emitted an HMAC-protected receipt. The first, stale gateway image
  successfully passed receipt-MAC and destination checks, then returned HTTP
  400 because it still required the full `plan` object instead of accepting
  the phone's compact envelope.

## Compatibility fix and replay

The gateway image was rebuilt with compact-envelope support. Replaying the
same AVF wire-format fields (same phone session, counter, artifact, trace
digest, account key, and receipt format) returned HTTP 200:

```json
{
  "accepted": true,
  "attestation_mode": "dstack-tdx-quote-pending",
  "destination": "dstack:openpcc-cloud-cpu-v1",
  "result": {
    "placement": "dstack-tdx",
    "schema": "openpcc.summary.v1",
    "summary": "mock:mock:Summarize why AVF is useful for private on-device model execution."
  }
}
```

This response exposed an inaccurate placeholder mode label: it was produced
before the dstack simulator socket was attached and was not TDX execution.
The label was subsequently made runtime-configurable so simulator runs cannot
be mistaken for TDX execution. The exact compact AVF envelope is now covered by
`test_avf_pvm_compact_wire_fixture`; replay rejection remains covered by the
gateway test suite.

## dstack SDK/simulator integration

The existing dstack 0.5.3 simulator was started under the same remote user and
its `dstack.sock` was mounted into the gateway container. A nonce-bound
attestation request produced:

- mode: `dstack-simulator`
- binding: `ee4b6a64e5c5d24946d553307992a605cc2c35c63e7c6ab1ea4eecb0b0f9db21`
- returned report data: the binding followed by 32 zero bytes
- serialized quote length: 10,012 characters
- serialized event-log length: 6,682 characters

An AVF-format compact envelope then returned HTTP 200 with
`attestation_mode=dstack-simulator` and `placement=cloud-mock`. Sending the
identical receipt again returned HTTP 403 with `receipt replay`.

## Reproducibility identifiers

- Android debug APK SHA-256: `a7b642057a5d49ecf8c1e200c101a3a902d84c957e8fa4590a7a0d9a30561b05`
- pVM payload source SHA-256: `a3921124e49739b2a65b4e8bfcf80c7ae5696a43939720ff96ae05bc87becd98`
- Android host source SHA-256: `8b08909768e212c608f923af5f0e2a354c227ee965216823f9c2ce3b9cedec75`
- gateway image ID: `sha256:9a0c5bc2242de19e28609a5e6d436a9735035e0125179931badfd1179cb6ad9f`
