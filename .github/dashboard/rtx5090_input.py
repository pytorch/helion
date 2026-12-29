"""Project an offline RTX 5090 run into bounded speedups and SM120 test counts."""

from __future__ import annotations

import datetime as dt
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import nightly_input as wire
from nightly_input import check

ALIAS = "rtx5090"
DEVICE = "NVIDIA GeForce RTX 5090"
WORKFLOW = "benchmark_rtx5090_ingest.yml"
SOURCE = "rtx5090-nightly-v1"
SOURCE_SHA = "86c4bbc25291a08f98fd02b0954ea5b32c8644cda686e1874e4072dd1873d3a3"
# Full suite cardinality, timed BF16 reference, and FP32 relative error bound.
EXPECTED = {
    "et_bf16_global_single": (3, "flash_varlen", 0.005),
    "et_bf16_global_varlen": (1, "flash_varlen", 0.005),
    "et_bf16_sliding_single": (2, "flash_varlen", 0.005),
    "et_bf16_sliding_varlen": (1, "flash_varlen", 0.005),
    "et_nvfp4_global_varlen": (3, "flash_varlen", 0.005),
    "et_q4_zpf16_a8_gate_up_dynamic": (3, "bf16_linear", 0.006),
    "et_q4_zpf16_a8_gate_up_static": (1, "bf16_linear", 0.006),
    "et_q4_zpf16_a8_gemm_dynamic": (8, "bf16_linear", 0.003),
    "et_q4_zpf16_a8_gemm_static": (1, "bf16_linear", 0.003),
}
BACKENDS = ("cute", "triton")


def source_sha(protocol: str, configs: dict) -> str:
    # The suite's baseline checks compare configs separately from protocol().
    # Bind both to the public pin, including BF16 presets imported from main.
    data = json.dumps(
        [protocol, configs], sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(data.encode("ascii")).hexdigest()


def receive_speedups(raw: bytes, head: str, created: str) -> dict:
    doc = wire.validate(
        raw,
        head,
        created,
        digest=SOURCE_SHA,
        expected=EXPECTED,
        schemas={1: {"tests"}},
    )
    check(doc["status"] in ("pass", "regression"), "benchmark status")
    tests = doc["tests"]
    check(type(tests) is dict and set(tests) == set(BACKENDS), "missing GPU lane")
    for lane in tests.values():
        check(
            type(lane) is dict
            and set(lane) == {"passed", "failed", "skipped"}
            and all(type(v) is int and 0 <= v <= 100_000 for v in lane.values())
            and lane["passed"] + lane["failed"] > 0,
            "invalid test counts",
        )
    return doc


def records(doc: dict) -> list[dict]:
    return [
        dict(rec, compute_capability="sm120", cudagraph=True)
        for rec in wire.records(doc, DEVICE, EXPECTED)
    ]


def _counts(path: Path, backend: str, code: int) -> dict[str, int]:
    # Use only the runner's final one-GPU table, not pytest collection skips,
    # per-test identities, or the logs of any subsequent isolation reruns.
    lines = wire.read_file(path, 2_000_000).decode().splitlines()
    rows = [line for line in lines if line.startswith(backend + "-gpu0 ")]
    check(len(rows) == 1, "missing or ambiguous GPU summary")
    match = re.fullmatch(
        rf"{backend}-gpu0\s+0\s+-\s+\S+\s+(\d+) passed"
        r"(?:, (\d+) failed)?(?:, (\d+) errors)?(?:, (\d+) skipped)?",
        rows[0],
    )
    if not match:
        raise ValueError("incomplete GPU job")
    passed, failed, errors, skipped = map(int, match.groups("0"))
    failed += errors
    check(
        (code == 0 and not failed and lines[-1] == "VERDICT: PASS")
        or (code == 1 and failed > 0 and lines[-1].startswith("VERDICT: FAIL ("))
        or (code == 2 and failed > 0 and lines[-1].startswith("VERDICT: FLAKY (")),
        "inconsistent GPU verdict",
    )
    return {"passed": passed, "failed": failed, "skipped": skipped}


def project(folder: Path) -> bytes:
    # Only the offline projector needs the reviewed checkout's workload inventory.
    # The publisher and GitHub intake never import or execute the worker checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        from pretuned_kernels.sm120 import __main__ as suite
    finally:
        sys.path.pop(0)

    run = wire.decode(wire.read_file(folder / "run.json", 4096))
    check(run.get("baseline_supplied") is True, "nightly requires --baseline")
    jobs = run["jobs"]
    check(
        set(jobs) == {"bench", *BACKENDS}
        and jobs["bench"] in (0, 1)
        and all(type(v) is int and v in (0, 1, 2) for v in jobs.values()),
        "expected a complete benchmark and both GPU jobs",
    )
    started = dt.datetime.fromisoformat(run["date"])
    check(started.utcoffset() == dt.timedelta(0), "expected UTC start")
    date = started.strftime("%Y-%m-%dT%H:%M:%SZ")
    report = wire.decode(
        wire.read_file(folder / "bench/results/report.json", 1_000_000)
    )
    env = report["environment"]
    check(
        env["device"] == DEVICE
        and env["capability"] == "12.0"
        and env["protocol"] == suite.protocol(),
        "wrong device or benchmark protocol",
    )
    regressions = report["regressions"]
    check(
        isinstance(regressions, list)
        and bool(regressions) == bool(jobs["bench"])
        and all(isinstance(r, str) for r in regressions),
        "inconsistent benchmark status",
    )
    # A complete run that crossed the gate is still useful. Keep its verdict
    # separate while reusing the suite's exact schema, shape and config checks.
    suite.timings({**report, "regressions": []}, False, env)
    for row in report["results"]:
        family = "et_" + row["name"].rsplit("_", 2)[0]
        _, reference, tolerance = EXPECTED[family]
        ratio = row["reference_us"] / row["helion_us"]
        check(
            row["reference"] == reference
            and row["relative_l2"] <= tolerance
            and 0.0001 <= ratio <= 1e6
            and math.isclose(row["speedup"], ratio),
            "invalid accuracy or reference",
        )
        row["speedup"] = ratio
    aggregates = {}
    for group in suite.dashboard(report):
        name = group["kernel"]
        check(group["total"] == EXPECTED[name][0], "incomplete sweep")
        aggregates[name] = {
            "geomean": round(group["geomean"], 4),
            "best_speedup": round(group["best_speedup"], 4),
            "wins": group["helion_wins"],
        }
    raw = wire.encode(
        {
            "schema": 1,
            "helion_sha": run["sha"],
            "source_sha": source_sha(
                env["protocol"],
                {row["name"]: row["config"] for row in report["results"]},
            ),
            "date": date,
            "status": "regression" if regressions else "pass",
            "speedups": aggregates,
            "tests": {b: _counts(folder / b / "run.log", b, jobs[b]) for b in BACKENDS},
        }
    )
    receive_speedups(raw, run["sha"], date)
    return raw


if __name__ == "__main__":
    wire.ingest(receive_speedups, ALIAS)
