from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


SAMPLE = re.compile(
    r"OPENPCC_BENCH sample=(?P<sample>\d+) "
    r"evidence_ms=(?P<evidence>[0-9.]+) pvm_ms=(?P<pvm>[0-9.]+) "
    r"cloud_ms=(?P<cloud>[0-9.]+) total_ms=(?P<total>[0-9.]+) "
    r"request_bytes=(?P<request>\d+) response_bytes=(?P<response>\d+)"
)
BOOT = re.compile(r"OPENPCC_BENCH_BOOT boot_ms=(?P<boot>[0-9.]+)")


def adb(serial: str, *args: str) -> str:
    return subprocess.run(
        ["adb", "-s", serial, *args],
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", required=True)
    parser.add_argument("--apk", type=Path, required=True)
    parser.add_argument("--host-source", type=Path, required=True)
    parser.add_argument("--payload-source", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/formal-rq4-phone.jsonl"),
    )
    args = parser.parse_args()
    log = adb(args.serial, "logcat", "-d", "-v", "epoch", "-s", "AVF_DEMO:D", "*:S")
    boot = [float(match.group("boot")) for match in BOOT.finditer(log)]
    samples = []
    for match in SAMPLE.finditer(log):
        samples.append(
            {
                "type": "sample",
                "sample": int(match.group("sample")),
                "evidence_ms": float(match.group("evidence")),
                "pvm_ms": float(match.group("pvm")),
                "cloud_ms": float(match.group("cloud")),
                "total_ms": float(match.group("total")),
                "request_bytes": int(match.group("request")),
                "response_bytes": int(match.group("response")),
                "formal_result": True,
            }
        )
    if len(boot) != 1:
        raise RuntimeError(f"expected one cold-boot sample, found {len(boot)}")
    if len(samples) != 100 or [row["sample"] for row in samples] != list(range(100)):
        raise RuntimeError("expected exactly ordered samples 0..99")
    if "OPENPCC_BENCH_COMPLETE samples=100" not in log:
        raise RuntimeError("benchmark completion marker missing")
    if "Capabilities: protected=true, non_protected=false" not in log:
        raise RuntimeError("protected-VM capability marker missing")

    metadata = {
        "type": "metadata",
        "benchmark": "rq4-physical-avf-v1",
        "device": {
            "manufacturer": adb(args.serial, "shell", "getprop", "ro.product.manufacturer"),
            "model": adb(args.serial, "shell", "getprop", "ro.product.model"),
            "android_release": adb(args.serial, "shell", "getprop", "ro.build.version.release"),
            "api_level": adb(args.serial, "shell", "getprop", "ro.build.version.sdk"),
            "protected_vm": True,
            "non_protected_vm": False,
        },
        "cold_boot_samples": 1,
        "warm_samples": 100,
        "cloud_mode": "local-host-mock-no-dstack-socket",
        "attestation_verification": "mocked-in-android-slice",
        "mock_stages": ["device-model", "cloud-model"],
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": {
            "apk": sha256(args.apk),
            "android_host_source": sha256(args.host_source),
            "pvm_payload_source": sha256(args.payload_source),
        },
        "formal_result": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        output.write(json.dumps(metadata, sort_keys=True) + "\n")
        output.write(
            json.dumps(
                {
                    "type": "cold-boot",
                    "boot_ms": boot[0],
                    "formal_result": True,
                },
                sort_keys=True,
            )
            + "\n"
        )
        for row in samples:
            output.write(json.dumps(row, sort_keys=True) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
