"""M5 data contract: local shape sweep in; only eight aggregate speedups out."""

from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
import re
from statistics import median

ALIAS = "m5"
DEVICE = "Apple M5 Max"
MAX_WIRE = 2048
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


def check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def decode(raw: bytes) -> dict:
    def unique(pairs: list) -> dict:
        obj = dict(pairs)
        check(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    def invalid(_: str) -> None:
        raise ValueError("invalid JSON number")

    return json.loads(
        raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid
    )


def encode(obj: object) -> bytes:
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("ascii")


def timestamp(value: str) -> dt.datetime:
    check(
        isinstance(value, str)
        and bool(
            re.fullmatch(
                r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value
            )
        ),
        "expected UTC timestamp",
    )
    return dt.datetime.fromisoformat(value[:-1] + "+00:00")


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
    return receive_speedups(encode(payload), doc["helion_sha"], doc["date"])


def receive_speedups(raw: bytes, head: str, created: str) -> dict:
    check(len(raw) <= MAX_WIRE, "speedup payload too large")
    doc = decode(raw)
    check(
        type(doc) is dict
        and set(doc)
        == {"schema", "helion_sha", "source_sha", "date", "status", "speedups"},
        "speedup fields",
    )
    check(type(doc["schema"]) is int and doc["schema"] == 3, "speedup schema")
    check(doc["source_sha"] == KERNEL_SHA, "wrong kernel digest")
    check(
        isinstance(head, str)
        and bool(re.fullmatch("[a-f0-9]{40}", head))
        and doc["helion_sha"] == head,
        "measurement must match dispatch main SHA",
    )
    check(
        -300 <= (timestamp(created) - timestamp(doc["date"])).total_seconds() <= 86400,
        "measurement age",
    )
    check(doc["status"] in ("baseline", "pass", "regression"), "measurement status")
    stats = doc["speedups"]
    check(type(stats) is dict and set(stats) == set(EXPECTED), "kernel inventory")
    for kernel, values in stats.items():
        check(
            type(values) is dict and set(values) == {"geomean", "best_speedup", "wins"},
            "aggregate fields",
        )
        check(
            type(values["wins"]) is int and 0 <= values["wins"] <= EXPECTED[kernel][0],
            "wins",
        )
        for name in ("geomean", "best_speedup"):
            v = values[name]
            check(
                type(v) in (int, float) and 0.0001 <= v <= 1e6 and v == round(v, 4),
                "speedup",
            )
        check(values["geomean"] <= values["best_speedup"], "impossible speedup")
    return doc


def records(doc: dict) -> list[dict]:
    """Convert verified aggregates to the same format as pretuned_kernels/run.py."""
    result = []
    for kernel, values in sorted(doc["speedups"].items()):
        total, ref, _ = EXPECTED[kernel]
        result.append(
            {
                "kernel": kernel,
                "device": DEVICE,
                "total": total,
                "geomean": values["geomean"],
                "best_speedup": values["best_speedup"],
                "helion_wins": values["wins"],
                "baselines": {ref: {**values, "total": total}},
            }
        )
    return result


if __name__ == "__main__":
    # Never interpolate workflow inputs into shell syntax or checkout paths.
    try:
        now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
        raw = event["inputs"]["report"]
        check(isinstance(raw, str), "expected a JSON string")
        payload = receive_speedups(raw.encode(), os.environ["GITHUB_SHA"], now)
        Path("m5.json").write_bytes(encode(payload))
    except (ValueError, OverflowError, RecursionError, KeyError):
        raise SystemExit("Rejected M5 payload") from None
