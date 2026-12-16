"""Training data for a config model: the timed configs of past searches.

A search logged with ``HELION_AUTOTUNE_LOG=<base>`` and
``HELION_AUTOTUNE_LOG_DETAILS=1`` writes ``<base>.csv``, one row per timing
of a config, and ``<base>.meta.jsonl``, one record per search with the
kernel's identity, its ``kernel_features`` and the configs by id; rows join
records on ``run_id``. ``load_searches`` reads such logs into one
``KernelSamples`` per searched kernel: its features and, for each config that
ran, its fastest time. ``feature_rows`` turns those into the model's rows.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

from .features import FEATURES_VERSION
from .features import config_features

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..search_surface import BackendSearchSurface
    from .features import KernelFeatures


@dataclasses.dataclass
class KernelSamples:
    """The timed configs of one searched kernel."""

    run_id: str
    kernel_name: str
    features: KernelFeatures
    # (config dict, fastest time in ms) for each config that ran.
    samples: list[tuple[dict[str, Any], float]]
    # Where the samples came from, for reports (the log's base path).
    source: str = ""

    @property
    def best_ms(self) -> float:
        return min(ms for _, ms in self.samples)


def _csv_rows(path: Path) -> Iterable[dict[str, str]]:
    # Configs repr into long CSV fields.
    csv.field_size_limit(1 << 30)
    with path.open(newline="", encoding="utf-8") as f:
        yield from csv.DictReader(f)


def load_search(base: str | Path) -> list[KernelSamples]:
    """The kernels of one autotune log (``<base>.meta.jsonl`` and
    ``<base>.csv``), each with the fastest successful time of every config
    it timed. A record without ``kernel_features`` of this Helion's
    ``FEATURES_VERSION`` (a log written without them, or by another
    version) is skipped; the ``configs`` maps of the records of one
    ``run_id`` (re-runs of the search) are merged.  A ``run_id`` whose
    records disagree on the kernel's features, or that also has a record
    without current features, is skipped: its CSV rows cannot say which
    search timed what (the id covers neither strides, which the features
    read, nor the Helion version)."""
    base = Path(base)
    records: dict[str, dict[str, Any]] = {}
    conflicting: set[str] = set()
    meta = base.with_suffix(".meta.jsonl")
    if not meta.exists():
        return []
    for line in meta.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        features = record.get("kernel_features")
        if not features or features.get("version") != FEATURES_VERSION:
            conflicting.add(record["run_id"])
            continue
        seen = records.setdefault(record["run_id"], {**record, "configs": {}})
        if seen["kernel_features"] != features:
            conflicting.add(record["run_id"])
        seen["configs"].update(record.get("configs") or {})
    best: dict[tuple[str, str], float] = {}
    for row in _csv_rows(base.with_suffix(".csv")):
        if row["status"] != "ok" or not row["perf_ms"]:
            continue
        perf = float(row["perf_ms"])
        if not math.isfinite(perf) or perf <= 0:
            continue
        key = (row["run_id"], row["config_id"])
        best[key] = min(perf, best.get(key, math.inf))
    kernels: list[KernelSamples] = []
    for run_id, record in records.items():
        if run_id in conflicting:
            continue
        configs = record["configs"]
        samples = [
            (configs[config_id], ms)
            for (rid, config_id), ms in best.items()
            if rid == run_id and config_id in configs
        ]
        if samples:
            kernels.append(
                KernelSamples(
                    run_id=run_id,
                    kernel_name=record.get("kernel_name", ""),
                    features=record["kernel_features"],
                    samples=samples,
                    source=str(base),
                )
            )
    return kernels


def load_searches(bases: Iterable[str | Path]) -> list[KernelSamples]:
    """``load_search`` of each log, with kernels searched twice (the same
    ``run_id`` and features) merged into one, their fastest time per config
    kept."""
    merged: dict[tuple[str, str], KernelSamples] = {}
    for base in bases:
        for kernel in load_search(base):
            key = (kernel.run_id, json.dumps(kernel.features, sort_keys=True))
            seen = merged.get(key)
            if seen is None:
                merged[key] = kernel
                continue
            times = {json.dumps(c, sort_keys=True): (c, ms) for c, ms in seen.samples}
            for config, ms in kernel.samples:
                config_key = json.dumps(config, sort_keys=True)
                if config_key not in times or ms < times[config_key][1]:
                    times[config_key] = (config, ms)
            seen.samples = list(times.values())
    return list(merged.values())


def feature_rows(
    kernel: KernelSamples, surface: BackendSearchSurface | None = None
) -> tuple[list[dict[str, float]], list[float]]:
    """The features of each config of ``kernel`` and its target: how many
    times slower than the kernel's fastest config it ran, in log2 (0 for the
    fastest), which compares kernels whose times differ by orders of
    magnitude."""
    best = kernel.best_ms
    rows = [
        config_features(kernel.features, config, surface)
        for config, _ in kernel.samples
    ]
    targets = [math.log2(ms / best) for _, ms in kernel.samples]
    return rows, targets
