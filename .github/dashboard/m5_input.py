"""Project the M5 sweep into eight aggregate speedups and an optional test count."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import median
import sys

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import nightly_input as wire
from nightly_input import check
from nightly_input import encode

ALIAS = "m5"
BACKENDS: tuple[str, ...] = ()
DEVICE = "Apple M5 Max"
SOURCE = "m5-nightly-v1"
WORKFLOW = "benchmark_m5_ingest.yml"
# Pin the local Helion kernels and recipes separately from the broader
# measurement protocol. Only the kernel digest appears in the aggregate.
KERNEL_SHA = "12025a5bf1aa029a313d3cb328988c9c646ade87d918560c76a34e0c5dac9fb5"
PROTOCOL = "efc2d38629bc1b6889a402ba83c540545ab627e5e60ee67a61e7f61463e453e8"
# Counts, PyTorch baselines and relative RMS limits for this suite. Test against
# the worker inventory without importing torch on either GitHub runner.
EXPECTED = {
    "attention_bf16_global": (90, "torch_sdpa", 0.02),
    "attention_bf16_swa": (112, "torch_sdpa", 0.02),
    "attention_int4_global": (27, "torch_dequant_sdpa", 0.02),
    "linear_qkv": (12, "torch_matmul", 0.01),
    "linear_o": (12, "torch_matmul", 0.01),
    "linear_down": (12, "torch_matmul", 0.01),
    "linear_gate_up": (12, "torch_matmul", 0.01),
    "linear_lm_head": (13, "torch_matmul", 0.01),
}


def speedups(doc: dict) -> dict:
    """Validate a local report and discard all free text and per-case data."""
    check(doc.get("schema") == 2 and doc.get("device") == DEVICE, "wrong local report")
    check(doc.get("protocol") == PROTOCOL, "wrong measurement protocol")
    check(
        doc.get("errors") == []
        and doc.get("edge_checks") == {"minimum_ring": 12, "centered_int8": 6},
        "failed checks",
    )
    required = {"helion_noise", "reference_noise"}
    if doc.get("status") != "baseline":
        required.add("reference_drift")
    stability = doc.get("stability")
    check(
        isinstance(stability, dict)
        and set(stability) == required
        and all(type(v) in (int, float) and 0 <= v <= 0.10 for v in stability.values()),
        "missing or unstable measurements",
    )
    grouped: dict[str, dict[str, float]] = {name: {} for name in sorted(EXPECTED)}
    rows = doc["rows"]
    check(
        isinstance(rows, list) and len(rows) == sum(v[0] for v in EXPECTED.values()),
        "incomplete run",
    )
    verdicts = set()
    for row in rows:
        kernel, case = row["kernel"], row["case"]
        check(
            kernel in grouped
            and isinstance(case, str)
            and bool(case)
            and case not in grouped[kernel],
            "duplicate or unknown case",
        )
        _, ref, tol = EXPECTED[kernel]
        verdicts.add(row["verdict"])
        if row["verdict"] == "recovered":
            # The first timing is diagnostic. Both sides and their validation
            # must come from the same successful remeasurement.
            repeat = row.get("repeat")
            check(
                isinstance(repeat, dict)
                and repeat.get("kernel") == kernel
                and repeat.get("case") == case,
                "missing or wrong remeasurement",
            )
            row = repeat
        check(row["baseline"] == ref, "wrong reference")
        h, b, err = row["helion_us"], row["base_us"], row["rel_error"]
        check(
            all(type(v) in (float, int) and 0 <= v <= 1e12 for v in (h, b, err)),
            "invalid metric",
        )
        check(err <= tol and h > 0 and 0.0001 <= b / h <= 1e6, "accuracy or latency")
        copies = row.get("copies")
        check(
            type(copies) is int and copies >= 2 and row.get("checks") == min(3, copies),
            "incomplete accuracy checks",
        )
        for name, value in (("samples_us", h), ("base_samples_us", b)):
            samples = row.get(name)
            check(
                isinstance(samples, list)
                and len(samples) == 7
                and all(type(s) in (int, float) and 0 < s <= 1e12 for s in samples)
                and median(samples) == value,
                "invalid timing samples",
            )
        grouped[kernel][case] = b / h
    if verdicts == {"baseline"}:
        status = "baseline"
    else:
        check(
            verdicts <= {"pass", "recovered", "regression"},
            "invalid measurement verdict",
        )
        status = "regression" if "regression" in verdicts else "pass"
    check(doc["status"] == status, "inconsistent status")
    aggregates = {}
    for kernel, values in grouped.items():
        ratios = values.values()
        check(len(ratios) == EXPECTED[kernel][0], "incomplete sweep")
        aggregates[kernel] = {
            "geomean": round(
                math.exp(math.fsum(map(math.log, ratios)) / len(ratios)), 4
            ),
            "best_speedup": round(max(ratios), 4),
            "wins": sum(v > 1 for v in ratios),
        }
    payload = {
        "schema": 3,
        "helion_sha": doc["helion_sha"],
        "source_sha": doc["source_sha"],
        "date": doc["date"],
        "status": status,
        "speedups": aggregates,
    }
    # Standalone benchmarks and older reports have no test receipt. Never
    # infer one from a successful benchmark or the absence of a regression.
    if "unit_tests_passed" in doc:
        payload["schema"] = 4
        payload["unit_tests_passed"] = doc["unit_tests_passed"]
    return receive_speedups(encode(payload), doc["helion_sha"], doc["date"])


def receive_speedups(raw: bytes, head: str, created: str) -> dict:
    doc = wire.validate(
        raw,
        head,
        created,
        digest=KERNEL_SHA,
        expected=EXPECTED,
        schemas={3: set(), 4: {"unit_tests_passed"}},
    )
    if doc["schema"] == 4:
        passed = doc["unit_tests_passed"]
        check(type(passed) is int and 1 <= passed <= 9_999_999, "invalid M5 test count")
    check(doc["status"] in ("baseline", "pass", "regression"), "measurement status")
    return doc


def records(doc: dict) -> list[dict]:
    return wire.records(doc, DEVICE, EXPECTED)


def project(path: Path) -> bytes:
    return encode(speedups(wire.decode(wire.read_file(path, 4_000_000))))


if __name__ == "__main__":
    wire.ingest(receive_speedups, ALIAS)
