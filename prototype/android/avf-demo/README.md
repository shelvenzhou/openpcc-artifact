# Physical AVF benchmark source snapshot

`MainActivity.kt` and `payload.cpp` are the exact source files used for the
physical RQ4 collection. Their SHA-256 digests are embedded in
`prototype/benchmarks/results/formal-rq4-phone.jsonl`. The APK itself is omitted
from the paper artifact because it is a reproducible 27 MiB build product; its
digest remains in the metadata.

The source was built in the existing AVF demo tree on the remote build host,
then the APK was transferred once after a successful build and installed on the
OnePlus PLK110. The benchmark uses protected Microdroid, deterministic mock
device/cloud stages, a local ADB-reversed gateway, one retained cold boot, and
100 retained warm requests.
