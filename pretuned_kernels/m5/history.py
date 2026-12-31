"""Local baseline gate. Positive changes are slower; never compare speedup ratios."""

from __future__ import annotations

import json
import math
from operator import itemgetter
from statistics import median
from typing import TYPE_CHECKING

from benchmarks.metal import timing

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

LIMIT = 0.10


def write_json(path: Path, value: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


identity = itemgetter("kernel", "case")


def validate(row: dict) -> None:
    for field in ("helion_us", "base_us"):
        if not (0 < row[field] < math.inf):
            raise ValueError(f"Invalid timing: {field}")
    if not 0 <= row["rel_error"] <= row["tol"]:
        raise ValueError("Failed numerical check")
    for name, duration in (("samples_us", "helion_us"), ("base_samples_us", "base_us")):
        samples = row[name]
        if (
            len(samples) != 7
            or not all(0 < s < math.inf for s in samples)
            or median(samples) != row[duration]
        ):
            raise ValueError("Expected complete, finite samples with matching median")


def noise_floor(samples: list[float]) -> float:
    """Metal's spread estimator on the middle five same-workload rotations."""
    center = median(samples)
    ratios = [s / center for s in sorted(samples)[1:-1]]
    return timing.NOISE_MULTIPLIER * timing.ratio_spread(ratios)


def stability(rows: list[dict], previous: dict) -> dict[str, float]:
    """Whole-sweep controls. Report fractions, never rescale Helion latencies."""
    # Use the exact measurement pairs that speedups() projects. The first
    # attempt of a recovered row is retained only for local diagnostics.
    rows = [r["repeat"] if r.get("verdict") == "recovered" else r for r in rows]
    checks = {
        "helion_noise": median(noise_floor(r["samples_us"]) for r in rows),
        "reference_noise": median(noise_floor(r["base_samples_us"]) for r in rows),
    }
    if previous:
        # The same PyTorch controls run on both nights. A machine-wide shift
        # in either direction makes this comparison unreliable.
        ratio = median(r["base_us"] / previous[identity(r)]["base_us"] for r in rows)
        checks["reference_drift"] = timing.ratio_spread([ratio])
    return checks


def load_baseline(path: Path | None, report: dict, cases: list[dict]) -> dict:
    if path is None:
        return {}
    prior = json.loads(path.read_text())
    for field in ("schema", "device", "protocol", "torch", "macos", "cores"):
        if prior[field] != report[field]:
            raise ValueError(f"Baseline mismatch: {field}; use a separate baseline")
    if prior["status"] not in ("baseline", "pass") or prior.get("errors"):
        raise ValueError("Baseline must be a clean complete run")
    rows = {identity(row): row for row in prior["rows"]}
    if len(rows) != len(prior["rows"]) or set(rows) != {identity(c) for c in cases}:
        raise ValueError("Baseline shape inventory changed")
    for row in rows.values():
        # Recovered rows retain the slow first sample for diagnostics. Never
        # promote it to the threshold for future measurements.
        if row.get("verdict") != prior["status"]:
            raise ValueError("Baseline requires clean, unretried rows")
        validate(row)
    if max(stability(prior["rows"], {}).values()) > LIMIT:
        raise ValueError("Unstable calibration cannot serve as a baseline")
    report["baseline_sha"] = prior["helion_sha"]
    report["baseline_date"] = prior["date"]
    return rows


def _slow(row: dict, previous: dict) -> bool:
    return row["helion_us"] > previous["helion_us"] * (1 + LIMIT)


def _clear(row: dict, previous: dict) -> bool:
    # A single outlier (or a jittery reference run) must not fail the night.
    # Noise never suppresses a >10% retest. If both attempts are slow but
    # inside the calibrated floor, the result stays inconclusive, not a pass.
    threshold = max(LIMIT, noise_floor(previous["samples_us"]))
    floor = max(
        previous["helion_us"] * (1 + threshold), sorted(previous["samples_us"])[-2]
    )
    return sum(t > floor for t in row["samples_us"]) >= math.ceil(
        0.7 * len(row["samples_us"])
    )


def gate(row: dict, previous: dict, remeasure: Callable) -> dict:
    validate(row)
    if not previous:
        row["verdict"] = "baseline"
        return row
    old = previous[identity(row)]
    row["prior_us"] = old["helion_us"]
    row["change_pct"] = 100 * (row["helion_us"] / row["prior_us"] - 1)
    row["verdict"] = "pass"
    if _slow(row, old):
        repeat = remeasure()
        validate(repeat)
        if identity(repeat) != identity(row):
            raise ValueError("Wrong case remeasured")
        row["repeat"] = repeat
        if _clear(row, old) and _clear(repeat, old):
            row["verdict"] = "regression"
        elif _slow(repeat, old):
            row["verdict"] = "inconclusive"
        else:
            row["verdict"] = "recovered"
    return row


def status(rows: list, errors: list, expected: int) -> str:
    if errors or len(rows) != expected or not rows:
        return "error"
    outcomes = {r["verdict"] for r in rows}
    if "inconclusive" in outcomes:
        return "error"
    if "regression" in outcomes:
        return "regression"
    return "baseline" if outcomes == {"baseline"} else "pass"
