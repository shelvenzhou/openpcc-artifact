# Formal evaluation evidence — 2026-08-26

This index records the submission measurements used in Section 8 of the paper.
All model stages in the control-path experiments are deterministic mocks. The
message disclosure experiment uses a learned TF-IDF/SVD representation and
attack; it is not an LLM privacy benchmark. AVF testing evidence and dstack
simulator responses are functional evidence only.

## Validation

- Unit suite: 33 tests passed.
- Reference host: anonymous Apple arm64 workstation, macOS 26.6.2, Python
  3.13.2.
- Physical endpoint: OnePlus PLK110, Android 16/API 36, protected Microdroid
  pVM enabled.
- The second phone collection retained one cold boot and 100/100 successful
  warm requests. APK SHA-256:
  `512e2b67685ce86fbaf54938fc2dc69d5439a0e311ec31c4796d08b2946dd215`.

## RQ1 — compiler

- Raw scaling samples: `benchmarks/results/formal-rq1-compiler-scaling.jsonl`.
- Fixed corpus outcomes: `benchmarks/results/formal-rq1-workload-corpus.jsonl`.
- Summary: `benchmarks/results/formal-rq1-summary.json`.
- Result: 20/20 oracle matches (12 admissions, 8 typed conflicts). At 1,024
  candidates, admission was 1.305 ms median / 2.159 ms p95; conflict extraction
  was 0.746 / 0.925 ms. Peak RSS was 29.3 MiB.

## RQ2 — enforcement

- Raw samples: `benchmarks/results/formal-rq2-enforcement.jsonl`.
- Summary: `benchmarks/results/formal-rq2-summary.json`.
- Result: 21 cases × 20 repetitions. The suite accepted 40 valid release or
  evidence-binding runs, rejected 360 adversarial runs, and safely recovered
  from all 20 pre-commit faults. All 20 post-commit retries failed closed.
- Host-snapshot rollback is deliberately not reported as tested.

## RQ3 — repeated disclosure

- Raw samples: `benchmarks/results/formal-rq3-disclosure.jsonl`.
- Summary: `benchmarks/results/formal-rq3-summary.json`.
- Result: the Calendar structural projection preserved all feasible slots and
  released no protected field values. For Messages, sensitive-token recovery
  rose from 36.9% at one release to 60.6% at four and 76.0% in the stateless
  16-release counterfactual; OpenPCC denied samples beyond quota Q=4.

## RQ4 — control path

- Reference raw samples:
  `benchmarks/results/formal-rq4-reference-control.jsonl`.
- Physical AVF raw samples: `benchmarks/results/formal-rq4-phone.jsonl`.
- Summary: `benchmarks/results/formal-rq4-summary.json`.
- Result: the physical path measured 20.669 ms median / 46.271 ms p95 over 100
  warm requests. The retained cold boot was 2.911 s and is not presented as a
  distribution. The reference end-to-end control path measured 0.0975 ms
  median / 0.2221 ms p95.

## Reproduction boundary

Run the host suite with the commands in `benchmarks/README.md`. The physical
JSONL is derived from the retained Android logcat transcript and is not
silently regenerated on a host. Each formal raw file embeds source or artifact
digests. Generated figures are in `../../figures/generated/` relative to this
evidence file.
