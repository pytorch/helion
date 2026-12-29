# ruff: noqa: ANN401
"""Shared helpers for the better-benchmark Inductor-vs-Helion comparison.

better-benchmark (https://github.com/eellison/better-benchmark) extracts the
fused regions TorchInductor compiles from real models as standalone repros
(``repros/canonical/<repro_id>/repro.py``). Each module under ``kernels/`` is a
hand port of one repro to Helion: it defines the Helion kernel(s) equivalent to
the Triton kernel(s) Inductor generates for that repro and a ``forward(inputs)``
that takes the repro's ``make_inputs()`` list and returns what
``Repro.forward`` returns.

Every run gets freshly generated, seeded inputs (``make_inputs``) rather than
copies, so strides (including expanded stride-0 dims) and the storage shared
by better-benchmark's alias groups are exactly what the repro specifies.

The better-benchmark checkout is found through ``BETTER_BENCHMARK_ROOT``,
defaulting to a ``better-benchmark`` directory next to this repository. The
ports read the repros' inputs by position, so they hold for the commit
``selection.json`` names (``better_benchmark_commit``); ``bb_path`` warns once
when the checkout is elsewhere.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import csv
import functools
import gc
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import pwd
import re
import statistics
import subprocess
import sys
import threading
import time
import tokenize
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
import warnings

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    import types

    from benchmarks.cute.better_benchmark.rng_check import Draws

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE_DIR = Path(__file__).resolve().parent
KERNELS_DIR = PACKAGE_DIR / "kernels"
# helion.inductor's output code for the study's 48 selected points and the
# three extras (not the next 99 or the 100 after them), its Helion kernels
# pinned to tuned configs (inductor_pretuned.py writes them).
INDUCTOR_PRETUNED_DIR = PACKAGE_DIR / "inductor_pretuned"
SELECTION_PATH = PACKAGE_DIR / "selection.json"
# The baselines of the selection's points that are incorrect in the general
# case (``excluded_baselines``; README, Excluded baselines).
EXCLUDED_BASELINES_PATH = PACKAGE_DIR / "excluded_baselines.json"
BB_ROOT = Path(
    os.environ.get("BETTER_BENCHMARK_ROOT", REPO_ROOT.parent / "better-benchmark")
)
_PATTERN_HASH = re.compile(r"_([0-9a-f]{12})$")


def bb_path(pinned: str | None = None) -> Path:
    """The better-benchmark checkout, put on ``sys.path`` for its modules.
    ``pinned`` is the commit of a caller that holds the checkout to one of
    its own (Metal Track 3): its warning is about that commit, not about
    the one ``selection.json`` pins."""
    if not (BB_ROOT / "repro_harness.py").exists():
        raise FileNotFoundError(
            f"better-benchmark checkout not found at {BB_ROOT}; "
            "set BETTER_BENCHMARK_ROOT"
        )
    if str(BB_ROOT) not in sys.path:
        sys.path.insert(0, str(BB_ROOT))
    _check_bb_revision(pinned)
    return BB_ROOT


@functools.cache
def _check_bb_revision(own: str | None) -> None:
    """Warn, once, when the checkout is not at the commit ``selection.json``
    pins (the README names the commits the ports were made against): a
    re-captured repro can reorder or reshape the inputs the ports read by
    position.  Uncommitted changes (``git_revision``'s ``-dirty``) do not
    move it off the commit.  ``own`` is the pin of a caller that has one
    (``bb_path``): the check is then against that commit, once as well."""
    if own:
        pinned, why = own, f"this tool is pinned to {own}"
    else:
        pinned = json.loads(SELECTION_PATH.read_text()).get("better_benchmark_commit")
        why = (
            f"selection.json pins {pinned}, and the ports read its repros' "
            "inputs by position"
        )
    have = git_revision(BB_ROOT)
    if pinned and have and have.removesuffix("-dirty") != pinned:
        warnings.warn(
            f"better-benchmark checkout {BB_ROOT} is at {have}; {why}", stacklevel=3
        )


def family(repro_id: str) -> str:
    """The repro's family: its directory name without the pattern hash."""
    return _PATTERN_HASH.sub("", repro_id)


def pattern_hash(repro_id: str) -> str | None:
    match = _PATTERN_HASH.search(repro_id)
    return None if match is None else match.group(1)


def config_record_path(
    configs_dir: Path, repro_id: str, shape: str, backend: str
) -> Path:
    """Where ``autotune.py`` records one port's tuned decorators."""
    return configs_dir / f"{repro_id}__{shape}__{backend}.json"


def bench_record_path(bench_dir: Path, repro_id: str, shape: str) -> Path:
    """Where ``bench.py`` records one (repro, shape) point."""
    return bench_dir / f"{repro_id}__{shape}.json"


def bench_repeat_path(bench_dir: Path, repro_id: str, shape: str, repeat: int) -> Path:
    """Where ``campaign.py --bench-repeats`` has the ``repeat``-th bench
    process of a point (from 1) record it; ``bench_record_path`` is then the
    point's aggregate record (``aggregate_bench_records``)."""
    return bench_dir / f"{repro_id}__{shape}.r{repeat}.json"


def is_repeat_record(path: Path) -> bool:
    """Whether ``path`` names one process's record of a repeated bench
    (``bench_repeat_path``), which stands for its point only through the
    aggregate record."""
    return re.search(r"\.r\d+\.json$", path.name) is not None


# The timings of a repeated bench that the aggregate record gives as medians
# over the processes (``aggregate_bench_records``).
AGGREGATED_TIMINGS = ("bb_us", "cold_us", "rot_us", "kernel_us", "kernel_span_us")


def spans_overlap(kernel_us: float, kernel_span_us: float) -> bool:
    """Whether the profiler spans of an implementation's kernels overlap
    (dependent launches): their total, ``kernel_span_us``, is more than the
    total of the kernels' steps, ``kernel_us``, by over 1% of itself, which
    is beyond what the profiler's clock gives two kernels in a row. A bench
    record's ``kernel_spans_overlap``."""
    return kernel_span_us - kernel_us > 0.01 * kernel_span_us


# The Inductor compiles of the default listing (``ALL_IMPLS``).
DEFAULT_INDUCTOR_IMPLS = ("inductor", "inductor_cd", "inductor_cdmk", "inductor_max")
# ``inductor_max`` without the bounds checks that Inductor compiles into
# every kernel with indirect indexing (``inductor_options``;
# ``assert_issue`` holds its kernels to having none). A bench times it only
# when its ``--impls`` names it, and then only on a point whose kernels hold
# such a check unless told otherwise (``bench.py --noassert``).
NOASSERT_IMPL = "inductor_noassert"
# The Inductor compiles ``bench.py`` can time (``inductor_options``). A
# comparison takes the fastest of those a record holds, in each process of a
# repeated bench: a record holds ``inductor_noassert`` or not, and one
# without it reads as it did before the compile existed.
INDUCTOR_IMPLS = (*DEFAULT_INDUCTOR_IMPLS, NOASSERT_IMPL)
# A point's baselines: Inductor's compiles and the repro's hand-written
# oracle. ``report.py`` takes the fastest of them in each bench process as
# the point's bar, and equal timings name the first one in this order.
BASELINE_IMPLS = (*INDUCTOR_IMPLS, "oracle")


# A bounds check as Inductor writes it into a Triton kernel, for an indirect
# index it cannot prove in range (``indirect_assert`` in its
# ``codegen/common.py``): the statements that ``assert_indirect_indexing``
# turns off. Inductor's other ``tl.device_assert`` statements, those of
# ``aten._assert_async``, are written whatever that option says and are
# none (with the option off they are compiled out all the same: Triton
# compiles such a kernel without ``debug``).
_BOUNDS_CHECK = re.compile(
    r'^\s*tl\.device_assert\(.*, "index out of bounds: [^"\n]*"\)\s*$', re.MULTILINE
)


def bounds_checks(source: str) -> int:
    """How many bounds checks of indirect indices the source of one of
    Inductor's Triton kernels holds (``_BOUNDS_CHECK``)."""
    return len(_BOUNDS_CHECK.findall(source))


def _merged_activity(records: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """The foreign-activity samples of several jobs as one job's
    (``watch_foreign_gpu_activity``): their counts and seconds added, the
    longest gap, every process under its name with its highest utilization;
    None when one of the jobs was not sampled. ``unknown_allowed`` is the
    failed samples that the jobs allow, each its own
    (``unknown_samples_allowed``), added up: the allowance of one job
    applied to the sums would fail samples that cover every job."""
    activities: list[dict[str, Any]] = []
    for record in records:
        activity = record.get("foreign_gpu_activity")
        if not activity:
            return None
        activities.append(activity)
    processes: dict[str, dict[str, Any]] = {}
    for activity in activities:
        for name, entry in activity["processes"].items():
            seen = processes.setdefault(name, {"max_sm": 0, "active_s": 0.0})
            seen["max_sm"] = max(seen["max_sm"], entry["max_sm"])
            seen["active_s"] = round(seen["active_s"] + entry["active_s"], 1)
            if "busy_s" in entry:
                seen["busy_s"] = round(seen.get("busy_s", 0.0) + entry["busy_s"], 1)
    merged: dict[str, Any] = {
        "interval_s": activities[0]["interval_s"],
        "samples": sum(a["samples"] for a in activities),
        "unknown_samples": sum(a["unknown_samples"] for a in activities),
        "unknown_allowed": sum(unknown_samples_allowed(a) for a in activities),
        "processes": processes,
    }
    for key, combine in (("watched_s", sum), ("max_gap_s", max)):
        if all(key in activity for activity in activities):
            merged[key] = round(combine(a[key] for a in activities), 1)
    return merged


def _all_or_any_false(values: Sequence[Any]) -> bool | None:
    """A verdict over several processes: False when one process says False,
    True when every one says True, None otherwise (some did not judge)."""
    if any(value is False for value in values):
        return False
    return True if all(value is True for value in values) else None


# ``bench.py --cold-timer``'s timers, its default first (README, Timers).
COLD_TIMERS = ("events", "trace")


def cold_timer(record: dict[str, Any]) -> str:
    """The timer of a bench record's ``cold_us`` (``bench.py --cold-timer``):
    the default, ``events``, for a record made before records named it."""
    return record.get("cold_timer", COLD_TIMERS[0])


def aggregate_bench_records(
    processes: dict[str, dict[str, Any]], digests: dict[str, str]
) -> dict[str, Any]:
    """The aggregate record of a point that ``campaign.py --bench-repeats``
    benched in several fresh processes: ``processes`` are their ok records
    by file name, in the order of the repeats, ``digests`` the SHA-256 of
    each file (the campaign aggregates again when they change).

    A process counts unless foreign work contaminated its record or its
    activity samples do not cover it (``left_out`` says why; when none
    counts, all do and the aggregate is flagged ``contaminated``, like the
    cleanest attempt of a job that was contaminated every time). The
    aggregate is a bench record: each implementation's entry is that of its
    representative process, the one whose ``cold_us`` is the median or
    nearest to it, with

    - ``cold_us``, ``bb_us``, ``rot_us``, ``kernel_us`` and
      ``kernel_span_us`` replaced by the median over the counted processes
      (``AGGREGATED_TIMINGS``; the throughputs follow, and
      ``kernel_spans_overlap`` is of the two medians: a timing that one
      process lacks has no median, and the flag goes with either total),
      and the per-round fields left to the processes' own records.
      ``kernels`` stays the representative's (``representative`` names its
      record), so its entries need not add up to ``kernel_us``;
    - ``per_process``: every counted process's status, verdicts and timings
      in order, and for an Inductor compile the configs its kernels ended
      on in each (``inductor_configs``: coordinate descent tunes again in
      every process);
    - ``status`` ok only when the implementation is ok and timed in every
      counted process, ``numerics_pass`` and ``code_matches_autotune`` false
      when any process says so: a result that one of several processes does
      not reproduce is not a result. ``fast_math`` is true when any process
      says so, for the same reason.

    The aggregate also keeps what ran right behind each Helion port in
    each counted process's rounds (``behind_helion_per_process``: each
    process's ``behind_helion``, None for a record made before ``bench.py``
    noted it) and the Inductor compiles that any of them timed there
    (``carryover_risk``), where a process's record has them.

    It holds each counted process's baseline two ways as well
    (``fastest_inductor_per_process``: each ``fastest_inductor`` of that
    process's record, None where it has none): the fastest Inductor
    compile's timing, and the same without what choosing among noisy
    readings takes off.

    ``report.py`` takes the ratio of two implementations from
    ``per_process``: the ratio in each process (the fastest of the
    Inductor compiles of that process over the port's time in the same
    process), then the median of those ratios. The ratio of the medians is
    not that number: the processes' Inductor picks differ, and a ratio is
    only of timings that one process interleaved. The baseline of a process
    is of the compiles that are usable in that process (its ``per_process``
    status and verdict), whatever the aggregate's ``status`` of a compile
    says: one that failed in a single process is missing from that
    process's baseline alone."""
    # A process made without the sampling counts, as a record made without
    # it does where the report admits those.
    left_out = {
        name: issue
        for name, record in processes.items()
        if (issue := activity_issue(record, include_unsampled=True)) is not None
    }
    counted = {name: r for name, r in processes.items() if name not in left_out}
    contaminated = not counted
    if contaminated:
        counted = dict(processes)
    names = list(counted)
    records = list(counted.values())
    first = records[0]
    # A median over processes timed two ways is of neither: the timers read
    # the same call apart (README: compare records within one cold_timer).
    timers = {cold_timer(record) for record in records}
    if len(timers) > 1:
        raise ValueError(
            f"the processes of {first.get('repro')} {first.get('shape')} timed "
            f"cold_us with different cold timers: {sorted(timers)}"
        )
    out: dict[str, Any] = {
        key: first[key]
        for key in (
            "repro",
            "shape",
            "gpu",
            "versions",
            "triton_backend",
            "outputs",
            "total_bytes",
        )
        if key in first
    }
    out["status"] = "ok"
    out["cold_timer"] = timers.pop()
    out["aggregate"] = {
        "processes": len(records),
        "counted": names,
        "left_out": left_out,
        "records": digests,
        "gpus": [record.get("gpu") for record in records],
        "placement_seeds": [
            (record.get("placement") or {}).get("seed") for record in records
        ],
    }
    if contaminated:
        out["contaminated"] = True
    total_bytes = out.get("total_bytes")
    impls: dict[str, Any] = {}
    for impl in dict.fromkeys(impl for record in records for impl in record["impls"]):
        infos = [
            record["impls"].get(impl) or {"status": "not timed"} for record in records
        ]
        per_process: dict[str, list[Any]] = {
            "status": [info.get("status") for info in infos],
            "numerics_pass": [info.get("numerics_pass") for info in infos],
        }
        medians: dict[str, float] = {}
        for metric in AGGREGATED_TIMINGS:
            values = [info.get(metric) for info in infos]
            if all(value is None for value in values):
                continue
            per_process[metric] = values
            timed = [value for value in values if value is not None]
            if len(timed) == len(values):
                medians[metric] = statistics.median(timed)
        if impl in INDUCTOR_IMPLS:
            per_process["inductor_configs"] = [
                info.get("inductor_configs") for info in infos
            ]
        # The representative: the process whose cold_us is nearest the median.
        cold = medians.get("cold_us")
        index = 0
        if cold is not None:
            index = min(
                range(len(infos)), key=lambda i: abs(per_process["cold_us"][i] - cold)
            )
        info = {
            key: value
            for key, value in infos[index].items()
            if not key.endswith(("_runs_us", "_order_medians_us", "_order_mins_us"))
            and key not in AGGREGATED_TIMINGS
            and not key.endswith("_gbps")
        }
        info.update(medians)
        info.pop("kernel_spans_overlap", None)
        if "kernel_us" in medians and "kernel_span_us" in medians:
            info["kernel_spans_overlap"] = spans_overlap(
                medians["kernel_us"], medians["kernel_span_us"]
            )
        if total_bytes:
            for metric, value in medians.items():
                # The throughputs bench.py records.
                if value > 0 and metric != "kernel_span_us":
                    info[metric.replace("_us", "_gbps")] = total_bytes / value / 1e3
        info["representative"] = names[index]
        info["per_process"] = per_process
        # Skipped by the point alone (no pinned helion.inductor code for it),
        # so in every process: not an error of one.
        skipped = all(status == "skipped" for status in per_process["status"])
        failed = [
            f"{name}: {status}"
            for name, status in zip(names, per_process["status"], strict=True)
            if status != "ok" and not skipped
        ]
        if "cold_us" in per_process and "cold_us" not in medians:
            failed.append("cold_us is missing in a process")
        if failed:
            info["status"] = "error"
            info["error"] = f"not ok in every process ({'; '.join(failed)})"
        for verdict in ("numerics_pass", "code_matches_autotune"):
            values = [i.get(verdict) for i in infos]
            if any(value is not None for value in values):
                info[verdict] = _all_or_any_false(values)
        if any(i.get("fast_math") for i in infos):
            # One process that built the port under Helion's fast_math
            # setting makes the point's timing no timing of the default
            # mode, whatever the representative says (``report.summarize``).
            info["fast_math"] = True
        impls[impl] = info
    out["impls"] = impls
    # Each counted process's baseline two ways (fastest_inductor), from the
    # rounds its own record holds.
    out["fastest_inductor_per_process"] = [
        fastest_inductor(record["impls"]) for record in records
    ]
    out["foreign_gpu_activity"] = _merged_activity(records)
    for key in ("foreign_gpu_processes_before", "foreign_gpu_processes_after"):
        # None in a process: nvidia-smi could not tell.
        listed: set[str] | None = set()
        for record in records:
            found_processes = record.get(key)
            if found_processes is None or listed is None:
                listed = None
            else:
                listed.update(found_processes)
        out[key] = None if listed is None else sorted(listed)
    if "rotate_inputs" in first:
        out["rotate_inputs"] = first["rotate_inputs"]
    # Whether the processes left inductor_noassert out, where their listing
    # named it (bench.py's noassert): the point's kernels decide, so every
    # process that says it says the same (one benched with a listing
    # without the compile says nothing).
    notes = [record["noassert"] for record in records if "noassert" in record]
    if notes:
        out["noassert"] = notes[0]
    # What ran right behind a Helion port in each counted process's rounds
    # (bench.py's behind_helion: an implementation that one process could
    # not time is in none of that process's rounds; None for a record made
    # before the field), and every Inductor compile that one of them timed
    # there.
    followers = [record.get("behind_helion") for record in records]
    if any(found is not None for found in followers):
        out["behind_helion_per_process"] = followers
        out["carryover_risk"] = list(
            dict.fromkeys(
                risk
                for record in records
                for risk in record.get("carryover_risk") or []
            )
        )
    out["wall_s"] = round(sum(record.get("wall_s") or 0.0 for record in records), 1)
    return out


# The implementations ``bench.py`` times by default, in the order of a forward
# round (its ``--impls``). ``helion_<backend>`` is the Helion port pinned to
# that backend's autotune record. ``inductor_noassert`` is left to a listing
# that names it, right behind ``inductor_max``: only the points whose
# Inductor kernels hold a bounds check have that compile (README, Inductor's
# bounds checks), and every other point is timed in the listing without it,
# as the study's first records were (README, Timers).
ALL_IMPLS = (
    *DEFAULT_INDUCTOR_IMPLS,
    "oracle",
    "helion_triton",
    "helion_cute",
    "memcopy",
)
# Timed only when ``--impls`` names them: helion.inductor's output code with
# its kernels pinned to a B200's picks (``inductor_pretuned/``), and
# helion.inductor compiled and its kernels autotuned from scratch, on their
# first call. They stay out of the default listing, whose places the
# README's Timers section measured. (``inductor_noassert`` needs naming as
# well, but is an Inductor compile, ``INDUCTOR_IMPLS``, not Helion code.)
OPT_IN_IMPLS = ("inductor_helion_pretuned", "inductor_helion")
# A port's fast-math mode is named with its backend: ``<backend>_fast_math``
# is the port on that Helion backend with every kernel built under Helion's
# ``fast_math`` setting (``HELION_FAST_MATH=1`` while ``load_port`` imports
# and pins them), where ``<backend>`` alone leaves the setting to the
# environment, in which it is off unless the caller turned it on. The name
# stands wherever a backend names a port: ``autotune.py --backend``,
# ``campaign.py --backends``, the autotune record's file and ``backend``,
# and the implementation ``helion_<backend>_fast_math`` of ``bench.py``,
# which is timed only when ``--impls`` names it and has a record, a slot and
# timings of its own beside the default mode's in the same process. What
# the setting changes is the kernels' own business: the lowerings Helion
# gives its approximate forms to, and, in the five BatchNorm-statistics
# ports, the form of the statistics kernels (PORTING.md, "Counts and
# statistics").
FAST_MATH_SUFFIX = "_fast_math"
HELION_BACKENDS = ("triton", "cute")
PORT_BACKENDS = (
    *HELION_BACKENDS,
    *(backend + FAST_MATH_SUFFIX for backend in HELION_BACKENDS),
)
FAST_MATH_IMPLS = tuple(
    f"helion_{backend}{FAST_MATH_SUFFIX}" for backend in HELION_BACKENDS
)
# Judged by the gate against the default Inductor compile ("inductor"),
# which the gate judges too. A finite error of that compile is within its
# own threshold; against itself it fails an output whose error is not finite
# where the reference is, or that differs from an infinity or a NaN of the
# reference (_anchored_leaf). bench.py gates these and report.py shows their
# verdicts.
GATED_IMPLS = (
    *INDUCTOR_IMPLS,
    "oracle",
    "helion_triton",
    "helion_cute",
    *FAST_MATH_IMPLS,
    *OPT_IN_IMPLS,
)


def bench_listing(backends: Sequence[str]) -> tuple[str, ...]:
    """The implementations a campaign's benches time when ``--bench-impls``
    names none: ``ALL_IMPLS``, and the fast-math modes among ``backends``
    (``FAST_MATH_IMPLS``, in that order) behind the ports and before the
    memory copy, so that an Inductor compile still never runs right behind
    Helion code (README, Timers)."""
    extra = [
        impl for impl in FAST_MATH_IMPLS if impl.removeprefix("helion_") in backends
    ]
    at = ALL_IMPLS.index("memcopy")
    return (*ALL_IMPLS[:at], *extra, *ALL_IMPLS[at:])


def helion_backend(backend: str) -> str:
    """The Helion backend of a port's backend name: the name itself, or what
    stands before ``FAST_MATH_SUFFIX`` in the name of a fast-math mode."""
    return backend.removesuffix(FAST_MATH_SUFFIX)


def fast_math_mode(backend: str) -> bool:
    """Whether a port's backend name is that of its fast-math mode."""
    return backend.endswith(FAST_MATH_SUFFIX)


# The backend of the pinned helion.inductor code in inductor_pretuned/, whose
# decorators name it; inductor_pretuned.py writes no other into the directory.
INDUCTOR_PRETUNED_BACKEND = "cute"


def impl_backend(impl: str) -> str | None:
    """The backend name of the Helion code an implementation runs, the ports'
    (a fast-math mode's with its suffix: ``PORT_BACKENDS``) and the pinned
    helion.inductor code's (INDUCTOR_PRETUNED_BACKEND), or None for the
    others."""
    if impl.startswith("helion_"):
        return impl.removeprefix("helion_")
    return INDUCTOR_PRETUNED_BACKEND if impl == "inductor_helion_pretuned" else None


def runs_helion_code(impl: str) -> bool:
    """Whether an implementation runs Helion kernels: a port, or
    helion.inductor's code, pinned or compiled cold. A batch right behind
    one can read high (bench.py's ``behind_helion``)."""
    return impl_backend(impl) is not None or impl in OPT_IN_IMPLS


def repro_dir(repro_id: str) -> Path:
    path = bb_path() / "repros" / "canonical" / repro_id
    if not (path / "repro.py").exists():
        raise FileNotFoundError(f"no repro.py in {path}")
    return path


def load_repro_module(repro_id: str) -> types.ModuleType:
    bb_path()
    import oracle_harness  # pyrefly: ignore [missing-import]

    return oracle_harness.load_repro_module(repro_dir(repro_id))


def shape_configs(repro_id: str) -> dict[str, dict[str, Any]]:
    """``{shape_hash: config}`` for every shape point of a repro."""
    bb_path()
    import repro_harness  # pyrefly: ignore [missing-import]

    configs = repro_harness.load_shape_configs(str(repro_dir(repro_id) / "repro.py"))
    # Labels are ``<model>_<shape_hash>``; the hash alone names the point.
    return {label.rsplit("_", 1)[-1]: cfg for label, cfg in configs.items()}


@functools.cache
def selected_shapes() -> dict[str, str]:
    """``{repro_id: shape_hash}`` of the points the study measures
    (``selection.json``)."""
    shapes: dict[str, str] = {}
    for entry in json.loads(SELECTION_PATH.read_text())["kernels"]:
        shapes.setdefault(entry["repro"], entry["shape"])
    return shapes


def default_shape(repro_id: str) -> str:
    """The shape point a script uses without ``--shape``: the repro's point in
    ``selection.json``, or its first shape point for a repro outside it."""
    return selected_shapes().get(repro_id) or next(iter(shape_configs(repro_id)))


# What an entry of an exclusion record is about, by the harness it names: the
# keys that an entry of that harness has beside ``harness``, ``baseline``,
# ``class`` and ``reason``. This suite's record names its points; the record
# of the other comparison harnesses, ``benchmarks/cute/excluded_baselines.json``,
# names an attention-gym variant or a module of the example catalogue.
EXCLUSION_SCOPES = {
    "better_benchmark": ("repro", "shape"),
    "attngym": ("variant",),
    "example_catalogue": ("module",),
}
# The longest ``reason`` an entry may give: one line of a report.
EXCLUSION_REASON_CHARS = 300


def read_excluded_baselines(path: Path) -> list[dict[str, str]]:
    """The entries of an exclusion record (schema 1; README, Excluded
    baselines): the baselines of a comparison harness that are incorrect in
    the general case, each with what it is a baseline of (``EXCLUSION_SCOPES``),
    its ``class`` (a key of the record's ``classes``) and a ``reason`` of one
    line. A record that does not hold to the format raises ValueError, with
    the file and, where one is at fault, the entry: a file that is no JSON,
    a record that is no object, of another schema (the integer 1 alone is
    schema 1), or without a list ``excluded`` and an object ``classes`` that
    explains each class in a non-empty string; an entry that is no object,
    with a key too many or too few for its harness, with a class the record
    does not explain or with an empty, long or multi-line reason; and two
    entries for one baseline of one point."""
    try:
        record = json.loads(path.read_bytes())
    except ValueError as error:  # the text's decoding, or JSON's
        raise ValueError(f"{path}: not JSON: {error}") from error
    if not isinstance(record, dict):
        raise ValueError(f"{path}: the record must be an object, not {record!r}")
    schema = record.get("schema")
    # True and 1.0 equal 1 and are not the schema's number.
    if type(schema) is not int or schema != 1:
        raise ValueError(f"{path}: schema {schema!r}, not 1")
    classes, excluded = record.get("classes"), record.get("excluded")
    if not isinstance(classes, dict) or not isinstance(excluded, list):
        raise ValueError(
            f'{path}: the record must hold an object "classes" and a list "excluded"'
        )
    if not all(isinstance(text, str) and text for text in classes.values()):
        raise ValueError(f"{path}: {classes} must explain each class in a string")
    seen: set[tuple[str, ...]] = set()
    for entry in excluded:
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: the entry {entry!r} must be an object")
        harness = entry.get("harness")
        scope = EXCLUSION_SCOPES.get(harness) if isinstance(harness, str) else None
        if scope is None:
            raise ValueError(f"{path}: unknown harness in {entry}")
        keys = {"harness", *scope, "baseline", "class", "reason"}
        if set(entry) != keys:
            raise ValueError(f"{path}: {entry} must have the keys {sorted(keys)}")
        if not all(isinstance(value, str) and value for value in entry.values()):
            raise ValueError(f"{path}: {entry} must hold non-empty strings")
        if entry["class"] not in classes:
            raise ValueError(f"{path}: {entry} names a class the record has not")
        reason = entry["reason"]
        if (
            reason != reason.strip()
            or len(reason.splitlines()) != 1
            or len(reason) > EXCLUSION_REASON_CHARS
        ):
            raise ValueError(
                f"{path}: the reason of {entry} must be one line of at most "
                f"{EXCLUSION_REASON_CHARS} characters"
            )
        name = (entry["harness"], *(entry[key] for key in scope), entry["baseline"])
        if name in seen:
            raise ValueError(f"{path}: two entries for {name}")
        seen.add(name)
    return excluded


@functools.cache
def excluded_baselines() -> dict[tuple[str, str], dict[str, dict[str, str]]]:
    """``{(repro, shape): {implementation: {"class", "reason"}}}``: the
    baselines of the selection's points that are incorrect in the general
    case (``EXCLUDED_BASELINES_PATH``; README, Excluded baselines). A bench
    times them like any other, and ``report.py`` marks them and leaves them
    out of the bar that decides a point's standing."""
    excluded: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for entry in read_excluded_baselines(EXCLUDED_BASELINES_PATH):
        if (
            entry["harness"] != "better_benchmark"
            or entry["baseline"] not in BASELINE_IMPLS
        ):
            raise ValueError(
                f"{EXCLUDED_BASELINES_PATH}: {entry} names no baseline of this "
                f"suite ({', '.join(BASELINE_IMPLS)})"
            )
        point = excluded.setdefault((entry["repro"], entry["shape"]), {})
        point[entry["baseline"]] = {"class": entry["class"], "reason": entry["reason"]}
    return excluded


def seed_everything(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_inputs(repro_id: str, shape: str, seed: int = 0) -> list[Any]:
    """The repro's inputs at one shape point, generated deterministically.

    Call it once per run: the same seed regenerates identical values with the
    repro's exact strides and aliasing, which copying a previous set cannot
    guarantee (a clone densifies expanded dims and splits shared storage).
    """
    bb_path()
    import repro_harness  # pyrefly: ignore [missing-import]

    configs = shape_configs(repro_id)
    if shape not in configs:
        raise KeyError(f"{repro_id} has no shape point {shape}; have {list(configs)}")
    seed_everything(seed)
    return repro_harness.make_inputs_from_config(configs[shape])


def input_storages(inputs: Sequence[Any]) -> dict[int, int]:
    """``{address: bytes}`` of the distinct storages behind the tensors of
    one input set, in the order of the inputs (views of one buffer are one
    storage, whatever part of it they show)."""
    import torch

    storages = {}
    for value in inputs:
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
    return storages


def input_bytes(inputs: Sequence[Any]) -> int:
    """The device memory behind one input set: the bytes of the distinct
    storages of its tensors."""
    return sum(input_storages(inputs).values())


# The compile policy every point takes over its own (``bench.py
# --compile-policy``): {"inductor": {"emulate_precision_casts": True}} compiles
# every Inductor implementation of every point, stock and helion.inductor, the
# way the points whose shapes.json carries that policy are compiled.
FORCED_COMPILE_POLICY: dict[str, Any] = {}
# What ``bench.py --compile-policy`` defaults to: run.sh's ``--env`` carries no
# spaces or quotes, so the same ``section.option=value`` form.
COMPILE_POLICY_ENV = "BETTER_BENCHMARK_COMPILE_POLICY"


def parse_compile_policy(spec: str) -> dict[str, Any]:
    """``section.option=value[,section.option=value...]`` as a compile policy,
    each value a JSON literal: ``inductor.emulate_precision_casts=true`` is
    {"inductor": {"emulate_precision_casts": True}}; empty is none."""
    policy: dict[str, Any] = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        key, sep, value = item.partition("=")
        section, dot, option = key.partition(".")
        if not (sep and dot and section and option):
            raise ValueError(f"not section.option=value: {item!r}")
        policy.setdefault(section, {})[option] = json.loads(value)
    return policy


def compile_policy(repro_id: str, shape: str) -> dict[str, Any]:
    """The point's compile policy (its shapes.json entry), with
    ``FORCED_COMPILE_POLICY`` over it, as better-benchmark validates one."""
    bb_path()
    import repro_harness  # pyrefly: ignore [missing-import]

    policy = repro_harness.compile_policy_from_config(shape_configs(repro_id)[shape])
    if not FORCED_COMPILE_POLICY:
        return policy
    merged = {
        section: {**policy.get(section, {}), **options}
        for section, options in FORCED_COMPILE_POLICY.items()
    }
    return repro_harness.normalize_compile_policy(
        {**policy, **merged}, source="forced compile policy"
    )


def inductor_options(impl: str) -> dict[str, Any]:
    """The ``torch.compile`` options an Inductor implementation adds to the
    shape point's compile policy: none for ``inductor``,
    ``coordinate_descent_tuning`` for ``inductor_cd``, that and
    ``triton.multi_kernel`` for ``inductor_cdmk`` (a reduction compiles both
    its persistent and its looped kernel, and the first call, a warm-up
    ahead of the timers' CUDA-graph capture, keeps the faster:
    ``MultiKernelCall``), and for ``inductor_max`` what
    ``torch.compile(mode="max-autotune")`` sets, as
    PyTorch lists them, without the mode's CUDA-graph wrapper
    (``triton.cudagraphs``). The wrapper replays the compiled function as a
    CUDA graph of its own, which cannot run inside the CUDA graphs the timers
    capture every implementation in; the kernels and their tuning are those
    of the mode (the same options as ``mode="max-autotune-no-cudagraphs"``).
    ``torch.compile`` takes a mode or options, not both, and the compile
    policy is options. ``inductor_helion`` takes helion.inductor's
    (``inductor_helion_options``).

    ``inductor_noassert`` is ``inductor_max`` with
    ``assert_indirect_indexing`` off. By default Inductor writes a
    ``tl.device_assert`` bounds check for every indirect index it cannot
    prove in range and compiles every kernel with Triton's ``debug`` option,
    which is what keeps those checks in the binary
    (``torch._inductor.runtime.triton_heuristics``'s
    ``_should_enable_triton_debug_asserts``): the compiled kernel compares
    each index, branches to ``__assertfail`` and has a ``bar.sync`` behind
    the check. ``mode="max-autotune"`` leaves that on. With the option off
    Inductor writes no check and compiles without ``debug``; a kernel
    without indirect indexing is then the same instructions as before
    (``debug`` changes nothing else in Triton), under another name in
    Triton's cache. A Helion port has no such check, and helion.inductor's
    options turn it off as well."""
    if impl == "inductor":
        return {}
    if impl == "inductor_helion":
        return inductor_helion_options()
    if impl == "inductor_cd":
        return {"coordinate_descent_tuning": True}
    if impl == "inductor_cdmk":
        return {"coordinate_descent_tuning": True, "triton.multi_kernel": 1}
    if impl in ("inductor_max", NOASSERT_IMPL):
        import torch._inductor

        options = dict(torch._inductor.list_mode_options("max-autotune"))
        del options["triton.cudagraphs"]
        if impl == NOASSERT_IMPL:
            options["assert_indirect_indexing"] = False
        return options
    raise ValueError(f"not an Inductor implementation: {impl!r}")


def compile_inductor(
    repro_id: str, shape: str, instance: Any, *, impl: str = "inductor"
) -> Callable[..., Any]:
    """``torch.compile`` of the repro as better-benchmark compiles it (the
    shape point's compile policy), with the options of the Inductor
    implementation ``impl`` (``inductor_options``). Compiles with different
    options coexist in one process (each wraps its own backend), so no
    dynamo reset is needed in between."""
    bb_path()
    import repro_harness  # pyrefly: ignore [missing-import]

    options = inductor_options(impl)
    return repro_harness.compile_repro(
        instance,
        compile_policy=compile_policy(repro_id, shape),
        **({"options": options} if options else {}),
    )


@contextlib.contextmanager
def multi_kernel_picks() -> Iterator[list[dict[str, Any]]]:
    """The sub-kernel each Inductor multi-kernel (``triton.multi_kernel``,
    ``inductor_cdmk``) keeps, as the calls in the block run it: its name,
    its sub-kernels' names (a reduction's persistent and looped kernels) and
    the one it picked, in the order of their first runs. A multi-kernel
    benchmarks its sub-kernels at its first call and keeps the faster
    (``MultiKernelCall.run``); bench.py takes the block around the warm-up
    call ahead of the first CUDA-graph capture, where that happens."""
    from torch._inductor.codegen.multi_kernel import MultiKernelCall

    picks: list[dict[str, Any]] = []
    run = MultiKernelCall.run

    def recording(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = run(self, *args, **kwargs)
        if not any(pick["multi_kernel"] == self.multi_kernel_name for pick in picks):
            names = [kernel.inductor_meta.get("kernel_name") for kernel in self.kernels]
            picks.append(
                {
                    "multi_kernel": self.multi_kernel_name,
                    "kernels": names,
                    "picked": names[self.picked_kernel],
                }
            )
        return result

    MultiKernelCall.run = recording  # type: ignore[method-assign]
    try:
        yield picks
    finally:
        MultiKernelCall.run = run  # type: ignore[method-assign]


@contextlib.contextmanager
def inductor_kernels_launched() -> Iterator[list[Any]]:
    """The Triton kernels (Inductor's ``CachingAutotuner`` objects) that the
    Inductor-compiled code called in the block launches, in the order of
    their first launch: ``inductor_kernel_configs`` reads the configs they
    ended on. Taken at the launches, not from the modules Inductor has
    loaded: those hold the kernels of every compile of the process, the
    default one's beside the tuned one's under the same names, and the
    variants that a mix-order reduction's compile benchmarks its split
    sizes with. The compile happens at the first call of the compiled
    code, which launches those variants too (their benchmark runs are left
    out here, their warm-up launches are not): take the block around a
    later call."""
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    launched: list[Any] = []
    run = CachingAutotuner.run

    def recording(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not kwargs.get("benchmark_run") and not any(
            kernel is self for kernel in launched
        ):
            launched.append(self)
        return run(self, *args, **kwargs)

    CachingAutotuner.run = recording  # type: ignore[method-assign]
    try:
        yield launched
    finally:
        CachingAutotuner.run = run  # type: ignore[method-assign]


def inductor_kernel_configs(launched: Sequence[Any]) -> list[dict[str, Any]]:
    """What a bench record says of each Triton kernel that an Inductor
    compile launches (``inductor_kernels_launched``, after a call: a kernel
    settles on one launcher at its first launch, where coordinate descent
    tunes it): its name, the launcher's config (``block_sizes``: the
    config's kwargs, such as ``XBLOCK``, ``R0_BLOCK`` and, for a mix-order
    reduction, ``RSPLIT_SIZE``; ``num_warps``; ``num_stages``), whether
    coordinate descent found it, the split size the kernel was generated
    for (``rsplit_size``, mix-order reductions only) and the registers,
    spills and shared memory of the compiled kernel. A kernel that holds
    another number of launchers than one lists them all (``launchers``).
    ``artifact`` is what Triton's cache holds of the binary that the
    launcher launches (``compiled_artifact``): the backend it was compiled
    for, the Triton that compiled it and the switch it was compiled under.
    ``cache_hash`` is that binary's name in the cache: Triton's hash of
    what it compiled (the kernel's source, signature and constants, the
    compile options, the Triton build), the same in every process for the
    same code (the cubin's bytes are not: they hold the path of the
    kernel's source in the process's Inductor cache). It tells apart two
    binaries that agree in all the rest (``fastest_inductor``).
    ``backend_hash`` is the Triton build and backend that the kernel was
    generated for, as Inductor writes it into every kernel's source
    (``inductor_backend_hash``; None from an Inductor that does not), so a
    kernel that came back from Inductor's FX-graph cache names the build of
    the run that filled it. ``artifact_issue`` holds both against the
    process's Triton build. ``bounds_checks`` counts the bounds checks in
    the kernel's source (``bounds_checks``: the ``tl.device_assert`` that
    Inductor writes for an indirect index it cannot prove in range), which
    are in the binary when its ``artifact`` says ``debug``
    (``inductor_options``; ``assert_issue`` holds ``inductor_noassert`` to
    having none)."""
    kernels = []
    for kernel in launched:
        meta = kernel.inductor_meta
        device = kernel.triton_meta.get("device", 0)
        configs = [
            {
                "block_sizes": dict(launcher.config.kwargs),
                "num_warps": launcher.config.num_warps,
                "num_stages": launcher.config.num_stages,
                "found_by_coordesc": bool(
                    getattr(launcher.config, "found_by_coordesc", False)
                ),
                "n_regs": launcher.n_regs,
                "n_spills": launcher.n_spills,
                "shared": launcher.shared,
                "artifact": compiled_artifact(device, launcher.cache_hash),
                "cache_hash": launcher.cache_hash,
            }
            for launcher in kernel.launchers
        ]
        entry: dict[str, Any] = {
            "name": meta.get("kernel_name", kernel.fn.__name__),
            "grid_type": meta.get("grid_type"),
            "backend_hash": meta.get("backend_hash"),
            "bounds_checks": bounds_checks(kernel.fn.src),
        }
        if meta.get("RSPLIT_SIZE") is not None:
            entry["rsplit_size"] = meta["RSPLIT_SIZE"]
        if len(configs) == 1:
            entry.update(configs[0])
        else:
            entry["launchers"] = configs
        kernels.append(entry)
    return kernels


def inductor_backend_hash() -> str:
    """Inductor's name for the Triton build and backend of this process
    (``torch.utils._triton.triton_hash_with_backend``): a hash of Triton's
    own key, which covers the files of the installed package, and of the
    backend's (its assembler; the Tile IR fork's backend under
    ``ENABLE_TILE=1``). Inductor writes it into the source of every kernel
    it generates (``inductor_meta``; ``inductor_kernel_configs`` records
    it), and it tells builds apart that ``triton.__version__`` does not:
    stock Triton 3.9.0 and the Tile IR fork's main both say 3.9.0, and
    the metadata Triton keeps of a compiled kernel names no other version.
    It asks the active driver for its target, so it needs the device."""
    import torch.utils._triton

    return torch.utils._triton.triton_hash_with_backend()


def compiled_artifact(device: int, cache_hash: str) -> dict[str, Any] | None:
    """What Triton's cache holds of the compiled kernel that one of
    Inductor's launchers launches (its ``cache_hash``, the entry's directory
    in the Triton cache of ``device``): the ``backend`` the kernel was
    compiled for (``cuda``, or ``tileir`` under the Tile IR fork's
    ``ENABLE_TILE=1``), the ``triton_version`` that compiled it, the value
    of ``TRITON_USE_META_WS`` it was compiled under (``meta_ws``; Triton
    writes its cache-invalidating variables into the kernel's metadata, so
    None means the variable was unset), whether it was compiled with
    Triton's ``debug`` option, which is what keeps a kernel's
    ``tl.device_assert`` checks in the binary (None from a Triton that
    does not write its options there), and the ``kinds`` of files beside it
    (a Tile IR kernel has ``tileir`` and no ``ptx``). None when the cache
    holds no such entry.

    Read from the cache and not from the process's own compiles: Inductor
    compiles in worker processes and takes their kernels by cubin path, and
    a hit in its FX-graph cache hands back the files of the run that filled
    it. Either way the entry is what the launcher launches."""
    from torch._inductor.runtime.cache_dir_utils import triton_cache_dir

    directory = Path(triton_cache_dir(device)) / cache_hash
    metadata = [
        path for path in directory.glob("*.json") if not path.name.startswith("__grp__")
    ]
    if len(metadata) != 1:
        return None
    found = json.loads(metadata[0].read_text())
    return {
        "backend": found["target"]["backend"],
        "triton_version": found.get("triton_version"),
        "meta_ws": found.get("TRITON_USE_META_WS"),
        "debug": found.get("debug"),
        "kinds": sorted(
            path.suffix[1:]
            for path in directory.iterdir()
            if path.stem == metadata[0].stem and path.suffix != ".json"
        ),
    }


def assert_issue(impl: str, configs: Sequence[dict[str, Any]]) -> str | None:
    """Why the kernels that the Inductor compile ``impl`` launches
    (``configs``: ``inductor_kernel_configs``) are not what the
    implementation's name says of Inductor's bounds checks, or None when
    they are. Only ``inductor_noassert`` says anything: a kernel of it whose
    source holds a bounds check (``bounds_checks``), or a launched binary
    that Triton compiled with ``debug`` (which compiles such checks in), is
    not a compile without them. It would be one that another compile left
    behind in a cache that does not key on the option, and its timing would
    pass for this one's. A binary whose metadata Triton's cache does not
    hold, or that names no ``debug``, is judged by its kernel's source
    alone."""
    if impl != NOASSERT_IMPL:
        return None
    for kernel in configs:
        if kernel["bounds_checks"]:
            return (
                f"{kernel['name']} holds {kernel['bounds_checks']} "
                "tl.device_assert bounds check(s): it was not generated with "
                "assert_indirect_indexing off"
            )
        for config in kernel.get("launchers", [kernel]):
            artifact = config["artifact"]
            if artifact is not None and artifact["debug"]:
                return (
                    f"{kernel['name']} launches a binary that Triton compiled "
                    "with debug asserts on"
                )
    return None


def inductor_helion_options() -> dict[str, Any]:
    """The ``torch.compile`` options of helion.inductor's implementations:
    the backend's kernels on helion.inductor's backend (its config.backend:
    CuTe unless HELION_BACKEND names another backend, which gives Triton),
    each autotuned on its first call with the effort of HELION_AUTOTUNE_EFFORT
    as helion.inductor's config reads it (stripped, one of its names; full
    when unset), and no device assert of an indirect index, which a Helion
    kernel cannot emit (Inductor's check_bounds)."""
    from helion.inductor import config as inductor_config

    effort = (
        inductor_config.autotune_effort
        if os.environ.get("HELION_AUTOTUNE_EFFORT", "").strip()
        else "full"
    )
    return {
        "cuda_backend": "helion",
        "helion.backend": inductor_config.backend,
        "helion.autotune_effort": effort,
        "assert_indirect_indexing": False,
    }


def inductor_pretuned_path(repro_id: str) -> Path:
    return INDUCTOR_PRETUNED_DIR / f"{repro_id}.py"


def load_inductor_pretuned(
    repro_id: str, shape: str, path: Path | None = None
) -> types.ModuleType:
    """Import helion.inductor's pinned output code for ``repro_id`` (``path``,
    by default ``inductor_pretuned/<repro_id>.py``), which was generated at
    one shape point. Its module-level code loads the Helion kernels, whose
    decorators each pin a config: under HELION_FORCE_AUTOTUNE=0, so that none
    searches again in a process that forces autotuning (campaign.py's)."""
    import helion
    from helion.inductor.kernel_sequence import SequencedKernel

    path = path or inductor_pretuned_path(repro_id)
    if not path.exists():
        raise FileNotFoundError(f"no pinned helion.inductor code at {path}")
    name = f"_bb_inductor_pretuned_{repro_id}"
    with env_override(HELION_FORCE_AUTOTUNE="0"):
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    if shape != module.SHAPE:
        raise ValueError(
            f"{path} was generated at shape {module.SHAPE}, not {shape}: "
            "regenerate it with inductor_pretuned.py --shape"
        )
    for kernel_name, kernel in vars(module).items():
        # (helion.inductor's code wraps each kernel for its first call,
        # helion_in_sequence: the wrapper holds the kernel)
        if isinstance(kernel, SequencedKernel):
            kernel = kernel.kernel
        if isinstance(kernel, helion.Kernel) and (
            len(kernel.configs) != 1 or kernel.settings.force_autotune
        ):
            raise RuntimeError(f"{path}: {kernel_name} is not pinned to one config")
    if inductor_source_hash() != module.SOURCE_HASH:
        warnings.warn(
            f"{path} holds the code of another helion.inductor (source hash "
            f"{module.SOURCE_HASH[:12]}, this tree's {inductor_source_hash()[:12]}): "
            "it may not be the code helion.inductor generates now; regenerate it "
            "with inductor_pretuned.py",
            stacklevel=2,
        )
    return module


def inductor_source_hash() -> str:
    """The hash of helion.inductor's sources (its FX graph cache key's), which
    a pinned file records as SOURCE_HASH."""
    from helion.inductor import config as inductor_config

    return inductor_config._source_hash


def load_oracle(repro_id: str, inputs: list[Any]) -> Callable[[list[Any]], Any]:
    """The repro's hand-written oracle (``oracle.py``), dispatched for the
    shape of ``inputs``."""
    bb_path()
    import oracle_harness  # pyrefly: ignore [missing-import]

    _, forward, _ = oracle_harness._load_oracle_module(repro_dir(repro_id))
    resolved, _ = oracle_harness.resolve_oracle(forward, inputs)
    return resolved


def flatten_outputs(value: Any) -> list[Any]:
    bb_path()
    import oracle_harness  # pyrefly: ignore [missing-import]

    return oracle_harness._normalize_outputs(value)


def port_path(repro_id: str) -> Path:
    return KERNELS_DIR / f"{repro_id}.py"


@contextlib.contextmanager
def env_override(**values: str) -> Iterator[None]:
    """Set environment variables for the duration of the block."""
    previous = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def load_port(
    repro_id: str,
    backend: str,
    pinned: dict[str, str] | None = None,
) -> types.ModuleType:
    """Import the Helion port of ``repro_id`` with its kernels on ``backend``.

    Kernels take their backend from ``HELION_BACKEND`` when they are
    decorated, so each backend gets its own module instance. So does a
    port's fast-math mode (``backend`` with ``FAST_MATH_SUFFIX``:
    ``cute_fast_math``): its kernels are decorated, and pinned, with
    ``HELION_FAST_MATH=1``, since a decorator the autotuner reports does not
    name the setting. A port defines its kernels by the setting where its
    two modes differ in more than Helion's own lowerings (PORTING.md,
    "Counts and statistics"), so the module of each mode holds that mode's
    kernels alone. Without the suffix the setting is the environment's, as
    it was before the modes had names (``builds_with_fast_math`` says which
    a name gives). ``pinned`` maps a
    kernel's global name to the ``@helion.kernel(...)`` decorator the
    autotuner reported for it (config plus the codegen settings it ran with);
    every kernel is then rebuilt from that decorator, which reproduces the
    tuned kernel without searching.

    An unpinned port's kernels run their default configs
    (``HELION_AUTOTUNE_EFFORT=none``) unless the environment asks for a
    search: it names an effort, or ``HELION_FORCE_AUTOTUNE`` is true.
    """
    import torch

    import helion

    path = port_path(repro_id)
    if not path.exists():
        raise FileNotFoundError(f"no Helion port at {path}")
    # Settings read HELION_BACKEND (and HELION_FORCE_AUTOTUNE) when a
    # decorator expression is evaluated: the module's own decorators and the
    # pinned ones below both run under this override. A Triton decorator
    # names no backend, so the override is what makes it a Triton kernel.
    #
    # An unpinned port searches on its first call. The harness's callers say
    # which they mean (check_port.py: HELION_AUTOTUNE_EFFORT=none;
    # autotune.py and the campaign: an effort, with HELION_FORCE_AUTOTUNE=1).
    # Any other script that loads a port (a comparison written beside a
    # port, say) gets the default config, not a full search on a GPU that
    # others are timing on. Both variables are read the way the kernels'
    # settings read them: an empty effort is no effort, and "off" forces
    # nothing (settings made under the override, like the kernels': the
    # caller's HELION_BACKEND does not matter to a port).
    effort: dict[str, str] = {}
    # (any backend Helion knows by that name: the test lanes load the ports
    # on ``tileir`` too; the harness's own choices are ``PORT_BACKENDS``)
    helion_name = helion_backend(backend)
    if pinned is None and not os.environ.get("HELION_AUTOTUNE_EFFORT", "").strip():
        with env_override(HELION_BACKEND=helion_name):
            if not helion.Settings().force_autotune:
                effort["HELION_AUTOTUNE_EFFORT"] = "none"
    mode = {"HELION_FAST_MATH": "1"} if fast_math_mode(backend) else {}
    with env_override(HELION_BACKEND=helion_name, **mode, **effort):
        name = f"_bb_port_{repro_id}_{backend}"
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        kernels = port_kernels(module)
        if not kernels:
            raise ValueError(f"{path} defines no @helion.kernel")
        for kernel_name, kernel in kernels.items():
            if kernel.settings.backend != helion_name:
                raise ValueError(
                    f"{repro_id}.{kernel_name} pins "
                    f"backend={kernel.settings.backend!r}; ports must leave the "
                    "backend to HELION_BACKEND"
                )
            if mode and not kernel.settings.fast_math:
                raise ValueError(
                    f"{repro_id}.{kernel_name} pins fast_math=False; ports "
                    "must leave the setting to HELION_FAST_MATH"
                )
        if pinned is None:
            return module
        missing = set(kernels) - set(pinned)
        if missing:
            raise KeyError(f"no pinned config for {sorted(missing)} of {repro_id}")
        namespace = {"helion": helion, "torch": torch}
        # A pinned kernel must not search again, even in a process that
        # forces autotuning for its other kernels.
        with env_override(HELION_FORCE_AUTOTUNE="0"):
            for kernel_name, kernel in kernels.items():
                decorator = pinned[kernel_name].strip()
                if not decorator.startswith("@helion.kernel("):
                    raise ValueError(
                        f"unexpected decorator for {kernel_name}: {decorator}"
                    )
                rebuilt = eval(decorator[1:], namespace)(kernel.fn)
                if rebuilt.settings.force_autotune:
                    raise RuntimeError(f"pinned {kernel_name} would still autotune")
                if rebuilt.settings.backend != helion_name:
                    raise ValueError(
                        f"pinned decorator of {kernel_name} is for "
                        f"{rebuilt.settings.backend!r}, not {helion_name!r}"
                    )
                if rebuilt.settings.fast_math != kernel.settings.fast_math:
                    # The port chose this kernel's form by the setting.
                    raise ValueError(
                        f"pinned decorator of {kernel_name} sets fast_math="
                        f"{rebuilt.settings.fast_math}, and the port's kernel "
                        f"was built with {kernel.settings.fast_math}"
                    )
                setattr(module, kernel_name, rebuilt)
    return module


def builds_with_fast_math(backend: str) -> bool:
    """Whether ``load_port`` builds a port's kernels on ``backend`` with
    Helion's ``fast_math`` setting in this process: under a fast-math name
    always, under a plain one when the environment turns the setting on
    (``HELION_FAST_MATH``, which a campaign's jobs never inherit). The
    autotune, bench and check records name it as the port's mode
    (``fast_math``)."""
    import helion

    return fast_math_mode(backend) or helion.Settings().fast_math


def record_fast_math(tuned: dict[str, Any], backend: str) -> bool:
    """The mode a port's autotune record on ``backend`` was tuned in
    (Helion's ``fast_math`` setting): what the record names, or, for one
    made before records named the mode, the mode of its file's name, with
    the setting its job's environment recorded (a campaign's jobs clear
    ``HELION_*``; a search started by hand may have set it)."""
    if "fast_math" in tuned:
        return bool(tuned["fast_math"])
    recorded = str((tuned.get("env") or {}).get("HELION_FAST_MATH", "")).strip()
    return fast_math_mode(backend) or recorded.lower() in ("1", "true", "yes", "on")


def autotune_record(
    configs_dir: Path, repro_id: str, shape: str, backend: str
) -> dict[str, Any]:
    """The record of one port's autotune (``autotune.py``'s), which must be
    ok: what a bench pins the port to."""
    path = config_record_path(configs_dir, repro_id, shape, backend)
    record = json.loads(path.read_text())
    if record.get("status") != "ok":
        raise RuntimeError(f"autotune record {path} is not ok")
    return record


# The variable that gives a search its random seed. A campaign gives every
# autotune job one (``campaign.job_env``), and ``autotune.py`` records it with
# the rest of the job's HELION_* environment (the record's ``env``).
SEED_VARIABLE = "HELION_AUTOTUNE_RANDOM_SEED"
# The variable through which ``campaign.py --seeds-from`` tells an autotune
# job the run that its seed was taken from, which ``autotune.py`` records as
# ``seed_from``.
SEED_FROM = "BB_SEED_FROM"
# What ``campaign.py --configs-from`` has copied into a run, in its run
# directory (see the comment at ``campaign.COPIED_CONFIGS``).
COPIED_CONFIGS = "configs_copied.json"


def holds_copy(entry: dict[str, Any] | None, digest: str) -> bool:
    """Whether a record of a run with the SHA-256 ``digest`` is a copy that
    ``campaign.py --configs-from`` made, by the record's entry in the run's
    ``COPIED_CONFIGS`` (None: it has none): the copy the entry names
    (``sha256``), or the one that copy was to replace (``replaces``), which
    the run still holds when the campaign died between writing the entry
    and making the copy."""
    return entry is not None and digest in (entry["sha256"], entry.get("replaces"))


def record_seed(record: dict[str, Any]) -> int | None:
    """The random seed that the search of an autotune record was given
    (``SEED_VARIABLE`` in the record's ``env``); None when the record names
    none, or a blank one, which Helion takes for none: a search that is
    given no seed draws one from the clock."""
    seed = (record.get("env") or {}).get(SEED_VARIABLE)
    return int(seed) if seed is not None and seed.strip() else None


def standing_seed(
    run_dir: Path, repro_id: str, shape: str, backend: str
) -> tuple[int | None, str | None]:
    """The seed of the search whose autotune record stands in the run
    ``run_dir`` for one port; or None, with why the run names none.

    The record that stands is the ok one in the run's ``configs``, whichever
    attempt or run made it: the first clean attempt, the cleanest one kept
    after contaminated attempts (the campaign keeps that attempt's record as
    it is, where the job's last ``job_start`` event names another seed), or
    a record ``plan_run.py`` reused from an earlier run. Each carries the
    seed of its own search in ``env`` (``record_seed``). A provisional
    record stands in for an autotune that has not run, so it is no search of
    this run to repeat, and a record that names no seed is of a search that
    was given none (``autotune.py`` run by hand)."""
    path = config_record_path(run_dir / "configs", repro_id, shape, backend)
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None, "no autotune record"
    if record.get("status") != "ok":
        return None, "its autotune record is not ok"
    if record.get("provisional"):
        return None, "its autotune record is provisional: not a search of that run"
    seed = record_seed(record)
    if seed is None:
        return None, "its autotune record names no seed"
    return seed, None


def load_autotuned_port(
    configs_dir: Path, repro_id: str, shape: str, backend: str
) -> tuple[types.ModuleType, dict[str, Any]]:
    """The port with every kernel pinned to the decorator its autotune
    record (``autotune_record``) holds, and the record."""
    record = autotune_record(configs_dir, repro_id, shape, backend)
    pinned = per_kernel(record["kernels"], "decorator")
    return load_port(repro_id, backend, pinned=pinned), record


def per_kernel(kernels: dict[str, dict[str, Any]], field: str) -> dict[str, Any]:
    """``field`` of each kernel of an autotune record (its ``kernels``), by
    the kernel's name: ``decorator``, what the kernel is pinned to, or a
    digest of the code it then generates (``code_sha256`` and, in the
    records that hold it, ``code_nosrc_sha256``: ``code_digests``)."""
    return {name: kernel[field] for name, kernel in kernels.items()}


def holds_nosrc_digests(kernels: dict[str, dict[str, Any]]) -> bool:
    """Whether every kernel of an autotune record (its ``kernels``) holds
    the digest of its code without source-line comments
    (``code_nosrc_sha256``): none of a record made before
    ``bound_kernel_records`` recorded it does."""
    return all("code_nosrc_sha256" in kernel for kernel in kernels.values())


def timed_record_fields(tuned: dict[str, Any]) -> dict[str, Any]:
    """The fields with which a bench record names the autotune record
    ``tuned`` that a port's timing pinned: its kernels' code digests
    (``autotune_code_sha256``, and ``autotune_code_nosrc_sha256`` where the
    record holds those: ``holds_nosrc_digests``), whether it was provisional
    or reused, and the regime its searches timed their candidates in (the
    record's, and each kernel's where the record says).  An autotune that
    runs after the bench replaces the record, and ``report.py`` counts the
    timing only while the record holds the same kernels
    (``timed_kernels_held``)."""
    kernels = tuned["kernels"]
    digests = {"autotune_code_sha256": per_kernel(kernels, "code_sha256")}
    if holds_nosrc_digests(kernels):
        digests["autotune_code_nosrc_sha256"] = per_kernel(kernels, "code_nosrc_sha256")
    return {
        **digests,
        "autotune_provisional": bool(tuned.get("provisional")),
        "autotune_reused_from": tuned.get("reused_from"),
        # How the record's searches timed their candidates (``REGIMES``),
        # and each kernel's own regime where the record says.
        "autotune_regime": record_regime(tuned),
        "autotune_regimes": {
            name: entry["regime"] for name, entry in tuned.get("regimes", {}).items()
        },
    }


def timed_kernels_held(info: dict[str, Any], tuned: dict[str, Any] | None) -> bool:
    """Whether the autotune record ``tuned`` (None: the point has no ok one)
    holds the kernels that a port's entry in a bench record, ``info``, was
    timed on: by their code digests (``timed_record_fields``), or, for an
    entry made before ``bench.py`` recorded those, by their decorators.
    The digests without source-line comments decide where the entry and the
    record both hold them, so a record that an autotune of the same
    statements replaced still holds the kernels; the digests of the whole
    text, which both then hold, decide otherwise."""
    kernels = (tuned or {}).get("kernels", {})
    if "autotune_code_nosrc_sha256" in info and holds_nosrc_digests(kernels):
        return info["autotune_code_nosrc_sha256"] == per_kernel(
            kernels, "code_nosrc_sha256"
        )
    if "autotune_code_sha256" in info:
        return info["autotune_code_sha256"] == per_kernel(kernels, "code_sha256")
    return info.get("decorators") == per_kernel(kernels, "decorator")


def timed_on_record(info: dict[str, Any], tuned: dict[str, Any] | None) -> bool:
    """Whether a port's entry in a bench record, ``info``, is of the autotune
    record ``tuned`` (None: the point has no ok one), so that a bench of the
    point now would pin what that one pinned: the same kernels
    (``timed_kernels_held``), provisional or not as ``tuned`` is (an entry
    made before ``bench.py`` recorded that is told by its kernels alone).
    ``bench.py`` names the record before it loads the port, so an entry that
    names none found no ok record, and is of ``tuned`` only when there is
    still none."""
    named = "autotune_code_sha256" in info or "decorators" in info
    if tuned is None or not named:
        return tuned is None and not named
    return timed_kernels_held(info, tuned) and (
        "autotune_provisional" not in info
        or info["autotune_provisional"] == bool(tuned.get("provisional"))
    )


def port_kernels(module: types.ModuleType) -> dict[str, Any]:
    """The module-level Helion kernels of a port, by global name."""
    import helion

    return {
        name: value
        for name, value in vars(module).items()
        if isinstance(value, helion.Kernel)
    }


def _bound_kernel(name: str, kernel: Any) -> Any:
    """The single configured bound kernel of ``kernel`` (a port calls each
    kernel with one signature)."""
    bounds = [b for b in kernel._bound_kernels.values() if b._config is not None]
    if not bounds:
        raise RuntimeError(f"kernel {name} was never called by forward()")
    if len({b._config.to_json() for b in bounds}) > 1:
        raise RuntimeError(
            f"kernel {name} was bound with {len(bounds)} signatures and "
            "different configs; give each call site its own kernel"
        )
    return bounds[0]


# How ``autotune.py`` times the candidates of a port's kernels (its
# ``--regime``, the autotune record's ``regime``). ``port``: a kernel that
# runs behind earlier kernel calls of its port is timed behind them, each at
# the config it runs with, on the port's own tensors
# (``kernels_in_sequence``); the port's first kernel is timed alone, but
# for the kernel of a port of one kernel whose search takes a prelude
# without a step (``_only_kernel_refusal``: a CuTe search in the default
# regimes), which is timed as the bench replays the port, from a CUDA
# graph. ``alone``: every kernel is timed alone after an L2 flush, as
# every record made before the regime existed was.
REGIMES = ("port", "alone")


def default_regime(backend: str) -> str:
    """The regime ``autotune.py`` tunes a backend's ports in when none is
    named: ``port`` for the CuTe backend, ``alone`` for the others. The port
    regime was measured on CuTe ports only. A CuTe search reads a short
    kernel's candidates from the CUDA activity trace; a Triton search reads
    every candidate between two CUDA events, which behind earlier kernels
    is a coarse reading of a short kernel (a 6 us max pool read 18 to 19 us
    in 2 us steps, rank correlation -0.12 with the port), and no Triton port
    was measured. ``--regime`` names one regime for both backends."""
    return "port" if helion_backend(backend) == "cute" else "alone"


def polishes(backend: str, regime: str | None, no_polish: bool) -> bool:
    """Whether an autotune ends with the cache-hint polish (``polish.py``):
    on the CuTe backend in the port regime (``regime``; None: the backend's
    default), unless ``--no-polish``. The polish reads the port's kernels in
    sequence, as that regime's searches do, and one of its two moves is a
    CuTe store policy; a Triton autotune, and one whose searches timed every
    kernel alone, ends with its searches. A port's fast-math mode is tuned
    as its backend's default mode is (``helion_backend``: ``default_regime``
    and the launch forms go by it too), so that the two modes of a port,
    which a bench times side by side, end with the same steps.
    ``campaign.py`` asks as well: a job that polishes may run longer
    (``campaign.job_timeout_s``)."""
    regime = regime or default_regime(backend)
    return helion_backend(backend) == "cute" and regime == "port" and not no_polish


def record_regime(record: dict[str, Any]) -> str:
    """The regime an autotune record's searches ran in: its ``regime``, and
    ``alone`` for a record made before ``autotune.py`` named one."""
    return record.get("regime", "alone")


# The kernel call a port's ``forward`` is in, inside ``kernels_in_sequence``:
# the kernel's name in the port, the regime the call is treated in, and how
# many kernel calls ran before it. A search started inside the call is that
# call's (``autotune.run`` notes it with the search's metrics): the port's
# name for a kernel is not the search's (``Kernel.name`` is its function's,
# which several kernels of a port may share), and a kernel may search at
# more than one call.
searching_call: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "better_benchmark_searching_call", default=None
)


def sequence_is_replayed() -> bool:
    """Whether a port's kernels are a sequence that runs from a CUDA graph
    (``KernelSequence(replayed=True)``): ``bench.py`` replays a port's
    ``forward`` from one graph, unless the timers' graphs are turned off
    (``HELION_BENCHMARK_CUDAGRAPH=0``, which the launch forms' timer honours
    too)."""
    from helion.autotuner.benchmarking import _BENCHMARK_CUDAGRAPH_ENV
    from helion.runtime.settings import _env_get_bool

    return _env_get_bool(_BENCHMARK_CUDAGRAPH_ENV, default=True)


def _only_kernel_refusal(kernel: Any, call_args: tuple[Any, ...]) -> str | None:
    """Why the search of a port's only kernel on ``call_args`` takes no
    prelude without a step, None where it does: a search that cannot time
    its candidates behind a benchmark prelude
    (``helion.autotuner.benchmark_provider.benchmark_prelude_unsupported``:
    a job environment that sets ``HELION_BENCHMARK_CUDAGRAPH=1``, an L2
    regime that does not flush before every call, timing in this process,
    a flash search); a backend whose searches read every candidate between
    CUDA events, behind a prelude or not (one that names no bound for a
    short kernel, ``Backend.autotune_short_kernel_below_us``: Triton's on
    an NVIDIA device), for which such a prelude changes no timer; and the
    prelude's ``cycle`` regime (``autotune_prelude_regime``), whose timer
    captures the prelude's work, which here is no call."""
    from helion.autotuner.benchmark_provider import benchmark_prelude_unsupported

    bound = kernel.bind(call_args)
    spec = bound.config_spec
    refused = benchmark_prelude_unsupported(bound.settings, spec, bound)
    if refused is not None:
        return refused
    # (asked of the backend, as ``helion.inductor``'s sequences ask it,
    # without importing that package, which needs a newer torch)
    if spec.backend.autotune_short_kernel_below_us(spec) is None:
        return "its backend's searches read every candidate between CUDA events"
    if bound.settings.autotune_prelude_regime == "cycle":
        return "the cycle regime times no prelude without a step"
    return None


@contextlib.contextmanager
def kernels_in_sequence(
    module: types.ModuleType,
    regime: str,
    regimes: dict[str, dict[str, Any]],
    alone_reason: str = "--regime alone",
    launched: list[str] | None = None,
) -> Iterator[None]:
    """Run a port's ``forward`` with its kernels followed as a sequence, so
    a search that starts inside (a kernel's first call) times its candidates
    the way the port runs the kernel.

    A port launches its kernels one behind the other, and the bench flushes
    L2 once, before the port. Only the first kernel then meets what a search
    of a kernel alone times (flush, then the kernel): every later kernel
    finds its operands as the earlier kernels left them, in L2 where they
    fit and their tail where they do not, and the two states can rank a
    kernel's tiles and layouts in opposite orders. Under the regime ``port``
    every kernel call that follows another is therefore given the calls
    before it as its prelude (``helion.autotuner.benchmark_prelude``, an
    internal entry point of the autotuner): the benchmark worker runs them,
    at the configs they run with and on the port's own tensors, between the
    L2 flush and each timed call, and hands the candidate what they
    produced. The bench replays a port from one CUDA graph, and the
    sequence says so (``KernelSequence(replayed=True)``, unless
    ``HELION_BENCHMARK_CUDAGRAPH=0`` turns the timers' graphs off): a search
    that reads its candidates from the CUDA activity trace where they run
    alone, as CuTe's do, replays the earlier calls and the candidate from
    one graph too, between CUDA events, and reads what the candidate adds
    behind them with the device's launch gap, not the host's. The kernel
    of a port of one kernel is that sequence as well, with no call before
    it: its prelude has no step, and its candidates are read from a graph
    of flushed calls less a graph of the flushes, which is how the bench
    reads the port's ``cold_us`` where ``forward`` does no device work
    ahead of the kernel (where its search can take such a prelude: one
    that cannot, ``_only_kernel_refusal``, times the kernel alone, with
    the reason in the record; a Triton search is one). Searched without a
    prelude it would be read from the
    trace, and a search follows its timer: var_mean_749a69fc18a5, one
    kernel, tuned to 0.975 of its fastest baseline's ``cold_us`` on the
    trace and to 1.024 on the replays (GB300, three bench processes each;
    ``benchmarking.KernelSequenceWork``). The first kernel of a port of
    several is timed alone after a flush, as it is where the sequence is
    not replayed: in such a window the next flush follows the candidate,
    in the port its successor, and what a config does for the successor
    (an output it keeps in L2, a dependent launch) reads there as nothing
    or as a cost. Searched in that window, the first kernels of
    var_mean_42fad1ece813 and var_mean_841c9dfd6146 took picks with which
    the ports ran 0.5 us of 12.0 and 3 to 4 us of 81 slower than with the
    picks of searches that timed them alone, the later kernels' picks the
    same. Every
    earlier call is replayed, whether or not it feeds the kernel: what it
    read and wrote is in L2 too. Only kernel calls are replayed: a tensor
    that host code makes between two kernels (the ``torch.sort`` of
    pointwise_59acdb823e92) is a constant of the prelude, which the later
    kernel reads flushed, as it would tuned alone. Under ``alone`` no call
    gets a prelude and nothing of a call is kept: the kernels run and
    search exactly as outside the block, and only their names are noted,
    with ``alone_reason`` (who chose the regime: the flag, or the backend's
    default) as the reason of every call after the first.

    The module's kernels are replaced by wrappers for the duration of the
    block and are the kernels again after it, so the records and the pin
    check read them as before. ``regimes`` receives, per kernel, how its
    first call (the one that searches) was treated: ``regime`` (``port`` or
    ``alone``), ``reason``, and ``behind``, the kernels launched before it,
    one name per call (none for the kernel of a port of one kernel, whose
    regime is ``port`` where the sequence is replayed and its search takes
    a prelude without a step, ``_only_kernel_refusal``). A call that reads
    an earlier output as another dtype
    has no prelude, and neither has any call after it (``KernelSequence``):
    those kernels are tuned alone, with that reason. During every call
    ``searching_call`` names it, for the search it may start. ``launched``,
    when given, receives the name of every kernel call in launch order.
    """
    from helion.autotuner.benchmark_prelude import KernelSequence
    from helion.autotuner.benchmark_prelude import PreludeUnsupported
    from helion.autotuner.benchmark_prelude import timed_behind

    if regime not in REGIMES:
        raise ValueError(f"regime {regime!r}: one of {REGIMES}")
    kernels = port_kernels(module)
    # (where it is not, the sequence is one launched call by call, and its
    # searches' cache keys say so)
    replayed = sequence_is_replayed()
    sequence = KernelSequence(replayed=replayed)
    if launched is None:
        launched = []

    @contextlib.contextmanager
    def in_call(name: str, entry: dict[str, Any]) -> Iterator[None]:
        token = searching_call.set(
            {"kernel": name, "regime": entry["regime"], "behind": len(launched)}
        )
        try:
            yield
        finally:
            searching_call.reset(token)

    def in_sequence(name: str, kernel: Any) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            entry: dict[str, Any] = {"regime": "alone", "behind": list(launched)}
            prelude = None
            # Only the port regime asks anything of the kernel or keeps
            # anything of a call (what the compiled function takes:
            # positional, defaults filled).
            call_args = (
                kernel.normalize_args(*args, **kwargs) if regime == "port" else ()
            )
            first = "the port's first kernel call: nothing runs before it"
            refused = None
            if regime == "port" and not launched and replayed and len(kernels) == 1:
                # The kernel of a port of one kernel would get a prelude
                # without a step.  A search that takes no prelude
                # (``_only_kernel_refusal``) times it alone, as every search
                # of such a kernel did before that prelude existed; the
                # prelude of a later kernel is the port regime itself, and
                # a search that refuses it fails the autotune.
                refused = _only_kernel_refusal(kernel, call_args)
            if regime == "alone":
                entry["reason"] = alone_reason if launched else first
            elif not launched and not (replayed and len(kernels) == 1):
                entry["reason"] = first
            elif refused is not None:
                entry["reason"] = f"{first}; its search takes no prelude: {refused}"
            else:
                try:
                    prelude = sequence.prelude(call_args)
                except PreludeUnsupported as error:
                    entry["reason"] = f"no prelude: {error}"
                else:
                    entry["regime"] = "port"
                    entry["reason"] = (
                        f"runs behind {len(launched)} earlier kernel call(s) of "
                        "the port"
                        if launched
                        # (a prelude without a step: the search replays the
                        # candidate from a CUDA graph, as the bench does;
                        # device work of ``forward`` ahead of the call, a
                        # ``torch.randint`` for one, is in the bench's graph
                        # and not in the search's)
                        else "the port's only kernel: no Helion kernel runs "
                        "before it, replayed from a CUDA graph as the bench "
                        "replays the port"
                    )
            regimes.setdefault(name, entry)
            # (without a prelude ``timed_behind`` names nothing)
            with in_call(name, entry), timed_behind(prelude):
                output = kernel(*args, **kwargs)
            if regime == "port":
                # the compiled function of the config the call ran with
                compiled = kernel.bind(call_args).compile_config(allow_print=False)
                sequence.record(compiled, call_args, output)
            launched.append(name)
            return output

        return call

    for name, kernel in kernels.items():
        setattr(module, name, in_sequence(name, kernel))
    try:
        yield
    finally:
        for name, kernel in kernels.items():
            setattr(module, name, kernel)


def generated_code(bound: Any) -> str:
    """The code a configured bound kernel compiled and ran: the module it
    loaded, rendered again with ``to_code`` only when none is cached."""
    path = bound.get_cached_path(bound._config)
    return Path(path).read_text() if path else bound.to_code(bound._config)


# How Helion's printer begins a source-line comment, a line that quotes the
# kernel's source above the statements generated from it:
# ``# src[<file>:<line>]: <text>`` (``_LocationAnnotatingOutputLines`` in
# ``helion/_compiler/ast_extension.py``).
SOURCE_COMMENT = "# src["


def without_source_comments(code: str) -> str:
    """Generated module ``code`` without its source-line comments
    (``SOURCE_COMMENT``), every other character as it is.

    The comments name the port's file and line and quote the line, so they
    change with a comment in the port or a line added above a kernel, where
    the statements that run stay the same.

    A line goes only when Python's tokenizer reads a comment on it that
    begins that way and stands between two logical lines: after the end of
    a statement or of a block's header, or at the start of the module,
    which is where the printer writes them. Such a comment has its line to
    itself (code before it would be of a logical line that has not ended),
    and Python ignores a comment line there, so no code goes with it and
    the lines around it read as they did. What stays: a line that reads the
    same inside a string literal, which is part of a string token and no
    comment; a comment behind code, which comes before its logical line's
    end; and a comment inside a logical line that spans lines, between
    brackets, in a replacement field of an f-string (where its line break
    can be part of the value) or behind a line that holds a backslash
    alone, which joins the comment's line to itself (without the comment
    it would join the next line, at its own indentation).

    A text with a carriage return other than in a line's CRLF ending is
    returned whole: Python ends a line at one, the lines read here end at
    the line feed alone, and the line of a comment would take the code
    behind the carriage return with it. The printer writes none."""
    if "\r" in code.replace("\r\n", "\n"):
        return code
    lines = io.StringIO(code).readlines()
    comments: set[int] = set()
    between_logical_lines = True
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.COMMENT:
            row = token.start[0]
            if (
                between_logical_lines
                and token.string.startswith(SOURCE_COMMENT)
                # A backslash alone on the line before is no token, and
                # the logical line it starts takes in this line.
                and (row == 1 or lines[row - 2].strip() != "\\")
            ):
                comments.add(row)
        elif token.type != tokenize.NL:
            # NEWLINE ends a logical line; any other token but NL (the end
            # of a blank line, of a comment's line or of a line inside
            # brackets) is of the next one, or ends the module.
            between_logical_lines = token.type == tokenize.NEWLINE
    return "".join(line for row, line in enumerate(lines, 1) if row not in comments)


def code_digests(module: types.ModuleType) -> dict[str, dict[str, str]]:
    """The digests of the code each kernel of a port generated, by kernel:
    ``code_sha256`` of the module's whole text and ``code_nosrc_sha256`` of
    the text ``without_source_comments``."""
    out = {}
    for name, kernel in port_kernels(module).items():
        code = generated_code(_bound_kernel(name, kernel))
        texts = {
            "code_sha256": code,
            "code_nosrc_sha256": without_source_comments(code),
        }
        out[name] = {
            field: hashlib.sha256(text.encode()).hexdigest()
            for field, text in texts.items()
        }
    return out


def bound_kernel_records(module: types.ModuleType) -> dict[str, dict[str, Any]]:
    """The tuned decorator, config and generated-code digests
    (``code_digests``) of every kernel a port's ``forward`` bound."""
    digests = code_digests(module)
    records: dict[str, dict[str, Any]] = {}
    for name, kernel in port_kernels(module).items():
        bound = _bound_kernel(name, kernel)
        records[name] = {
            "decorator": bound.format_kernel_decorator(bound._config, bound.settings),
            "config": bound._config.to_json(),
            **digests[name],
        }
    return records


def pinning_digest(kernel: dict[str, Any]) -> str:
    """The digest by which a kernel's entry in an autotune record (its
    ``kernels``) pins the kernel's code: ``code_nosrc_sha256``, so that the
    record holds while the port's edits change no generated statement, or,
    for an entry made before ``bound_kernel_records`` recorded that one, the
    only digest it holds: ``code_sha256``, of the whole text, by which such
    an entry was compared when it was made. An entry with both is compared
    by ``code_nosrc_sha256`` alone: its ``code_sha256`` is for the reader
    and for a harness from before this digest, and is not consulted."""
    return "code_nosrc_sha256" if "code_nosrc_sha256" in kernel else "code_sha256"


def pin_roundtrip(
    module: types.ModuleType, records: dict[str, dict[str, Any]]
) -> dict[str, bool]:
    """Whether each kernel of a pinned port generates the recorded code, by
    the digest its record pins it by (``pinning_digest``)."""
    digests = code_digests(module)
    held = {}
    for name, record in records.items():
        field = pinning_digest(record)
        held[name] = name in digests and digests[name][field] == record[field]
    return held


def order_balanced(
    rounds: Sequence[float], statistic: Callable[[list[float]], float]
) -> tuple[float, list[float]]:
    """The mean of ``statistic`` over the rounds a timer ran in each order,
    and the two values, forward order first (one value for a single round).

    ``bench.time_impls`` runs the implementations in forward order in even
    rounds and in reverse order in odd ones. A reading depends on what ran
    right before it, by up to a microsecond for a small kernel, so a
    statistic over all rounds leans to the order with more of them: the
    median of 5 cold rounds (forward, reverse, forward, reverse, forward)
    was a forward-order reading."""
    if not rounds:
        raise ValueError("order_balanced needs at least one round")
    per_order = [
        statistic(list(rounds[start::2])) for start in (0, 1) if rounds[start::2]
    ]
    return sum(per_order) / len(per_order), per_order


def ran_and_passed(info: dict[str, Any]) -> bool:
    """Whether an implementation of a bench record ran and passed the
    numerics gate: what its timing needs first to enter a comparison
    (``report.usable``) or a baseline (``fastest_inductor``)."""
    return info.get("status") == "ok" and info.get("numerics_pass") is not False


def is_timing(value: object) -> bool:
    """Whether ``value`` is a usable timing: a finite, positive number (a
    median of flush-subtracted samples none of which stayed positive is
    infinite)."""
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


# The timers that ``fastest_inductor`` takes a de-biased baseline of: those
# whose value is the median over each order's rounds (``order_balanced``).
# ``bb_us`` is a minimum over every replay of every round by design, and a
# choice on other rounds would make it something else.
DEBIASED_TIMERS = ("cold", "rot")


def debiased_fastest(candidates: Sequence[Sequence[float]]) -> float:
    """The time of the fastest of ``candidates``, each given by its readings
    round by round (forward order in even rounds, reverse order in odd
    ones), without the bias of choosing and timing on the same readings.

    The minimum of several noisy readings reads low: of three compiles of
    one code it is the luckiest reading, 1.5% under their mean for ports
    under 20 us (``fastest_inductor``). Here every pair of rounds (a forward
    and a reverse one) takes its readings from the candidate that the OTHER
    rounds read fastest (by ``order_balanced``'s median: without a pair the
    rounds still alternate), and the result is that same statistic of the
    readings so chosen. With one candidate, or with rounds for a single
    pair, nothing can be chosen on other rounds: the result is the fastest
    candidate's own value.

    That takes off what the rounds' noise adds to a minimum, not a
    candidate's luck that holds through every round of a process (where its
    buffers lie moves a small kernel's reading by 2 to 4%): one compile
    timed in three slots of 15 processes and passed here as three
    candidates read 0.56% under their pooled readings, where the minimum of
    the three read 0.79% under (``fastest_inductor`` pools what it knows to
    be one code)."""

    def value(readings: Sequence[float]) -> float:
        return order_balanced(readings, statistics.median)[0]

    count = len(candidates[0])
    if len(candidates) == 1 or count <= 2:
        return min(value(readings) for readings in candidates)
    chosen: list[float] = []
    for start in range(0, count, 2):
        fastest = min(
            candidates,
            key=lambda readings: value([*readings[:start], *readings[start + 2 :]]),
        )
        chosen += fastest[start : start + 2]
    return value(chosen)


def fastest_inductor(impls: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """The baseline of one bench process two ways, from its implementations'
    entries (``impls``): for each cold timer (``cold_us``, ``rot_us``:
    ``DEBIASED_TIMERS``) the ``headline``, the fastest of the usable
    Inductor compiles (``INDUCTOR_IMPLS``; what ``report.py`` divides by,
    by the rule it uses: those that ran and passed the gate,
    ``ran_and_passed``, with a finite, positive timing, ``is_timing``),
    and ``debiased``, the same without what the choice among noisy readings
    takes off.

    The headline is the minimum of the compiles' readings, and it reads low
    where the compiles are close: over the processes of one campaign whose
    three compiles ended on the same kernel configs, it read 1.5% under the
    mean of the three for ports under 20 us (19 of 48 processes), 0.3% for
    larger ones. The de-biased figure pools the compiles that ended on the
    same code, round by round (``same_code``: the same kernels by name with
    the same block sizes, warps, stages, registers, spills and shared
    memory, whoever found the config, and the same binaries by Triton's
    hash, ``cache_hash``; a record made before its entries named the hash
    is compared by the rest alone), and chooses among the distinct ones
    on other rounds than it times (``debiased_fastest``). Against the same
    compile in a fourth slot of the process (15 processes of three ports of
    7 to 12 us) the minimum of three slots read 0.60% +- 0.33 low and the
    pooled three 0.19% +- 0.34 high: the pooling is what removes the bias,
    and distinct compiles that happen to be equally fast keep most of it
    (``debiased_fastest``). It stands beside the headline; which of the two
    defines a goal is for the reader of the report to say.
    ``inductor_noassert`` is one code with no other compile: Triton hashes
    the ``debug`` option it is compiled without, also for a kernel that
    holds no bounds check and so has the same instructions either way. On
    a point without indirect indexing it would therefore be one more
    reading in the minimum that the figure cannot pool, which is one reason
    why a bench leaves it out of such a point unless told otherwise
    (``bench.py --noassert``).

    None when no compile is usable, and when one of them does not name its
    kernels' configs (``inductor_configs``: missing in a record made before
    ``bench.py`` noted them, empty for a compile that launches no Triton
    kernel): which compiles are one code is then unknown, and without the
    pooling the figure would keep most of the bias under a name that says
    otherwise. A timer has no figure where no compile has it, and
    where its value is not the order-balanced median of its rounds (a
    record made before that rule holds no ``<timer>_order_medians_us``; its
    ``cold_us`` is the median of five rounds, another statistic than this
    figure's, until ``report.py --rebalance`` recomputes it)."""
    usable = {
        impl: info
        for impl in INDUCTOR_IMPLS
        if (info := impls.get(impl)) and ran_and_passed(info)
    }
    if not usable or not all(info.get("inductor_configs") for info in usable.values()):
        return None
    code = {
        impl: json.dumps(
            [
                {k: v for k, v in kernel.items() if k != "found_by_coordesc"}
                for kernel in info["inductor_configs"]
            ],
            sort_keys=True,
        )
        for impl, info in usable.items()
    }

    def same_code(compiles: Sequence[str]) -> list[list[str]]:
        groups: dict[str, list[str]] = {}
        for impl in compiles:
            groups.setdefault(code[impl], []).append(impl)
        return list(groups.values())

    out: dict[str, Any] = {"same_code": same_code(list(usable))}
    for timer in DEBIASED_TIMERS:
        metric, rounds = f"{timer}_us", f"{timer}_runs_us"
        # The compiles that the headline is the fastest of (report.py's
        # impl_time), where the record holds their rounds and took the
        # timing from them as this figure is taken.
        timed = {
            impl: info for impl, info in usable.items() if is_timing(info.get(metric))
        }
        if not timed or not all(
            info.get(rounds) and f"{timer}_order_medians_us" in info
            for info in timed.values()
        ):
            continue
        if len({len(info[rounds]) for info in timed.values()}) != 1:
            continue
        pooled = [
            [
                sum(readings) / len(readings)
                for readings in zip(
                    *(timed[impl][rounds] for impl in members), strict=True
                )
            ]
            for members in same_code(list(timed))
        ]
        debiased = debiased_fastest(pooled)
        if is_timing(debiased):
            out[metric] = {
                "headline": min(info[metric] for info in timed.values()),
                "debiased": debiased,
            }
    return out


def capture_graph(fn: Callable[[], Any]) -> tuple[Any, Any]:
    """A CUDA graph of ``fn()``, captured the way ``bench.py`` times it, and
    what ``fn`` returned during the capture (its outputs, which every replay
    rewrites). Warm ``fn`` up before capturing it.

    The garbage collector is off during the capture: a collection there can
    release CUDA state of earlier captures that dead reference cycles hold,
    which invalidates the capture (``cudaErrorStreamCaptureInvalidated``).
    ``bench.py`` hit that now and then when a dropout oracle's capture-only
    kernel compiled during the capture and its allocations set off a
    collection."""
    import torch

    from helion.runtime import cute_cuda_graph

    stream = torch.cuda.current_stream()
    try:
        with gc_paused(), cute_cuda_graph() as graph:
            result = fn()
    except Exception:
        # A failed capture can leave the capture stream current.
        torch.cuda.set_stream(stream)
        raise
    return graph, result


@contextlib.contextmanager
def gc_paused() -> Iterator[None]:
    """No garbage collection while the block runs (see ``capture_graph``)."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


# What the checks fill free device memory with before a call they judge
# (``poison_free_memory``). ``torch.empty`` hands a call the block an earlier
# call just freed, with what that call wrote there: the outputs of the
# previous implementation of the same repro, which have the same sizes and
# are correct. A kernel that skips part of its output then returns the right
# values in that part, and every check passes it (a ConvBert port variant
# that never wrote a ninth of its output passed the gate with error 0.0).
# Bytes of 0xFF read as a NaN in the float dtypes and as -1 in the signed
# integer ones (the two fp8 "fnuz" formats are the exception: their only NaN
# is 0x80, and 0xFF is a finite value, -240.0 in float8_e4m3fnuz and
# -57344.0 in float8_e5m2fnuz; no output of the ported repros has those
# dtypes). An output that holds such elements after the call is run
# again on memory filled with the second byte: an element that nothing wrote
# holds the first byte, then the second (``check_written``).
POISON_BYTE = 0xFF
POISON_RECHECK_BYTE = 0x00


class UnwrittenOutput(AssertionError):
    """Part of an output is memory the implementation never wrote: never
    acceptable, whatever values that memory happens to hold."""


class UnfilledMemory(RuntimeError):
    """A call took device memory from the driver in every one of its tries
    (:func:`call_on_poisoned_memory`), so its outputs may lie in memory that
    the fill never reached: what the call left unwritten there cannot be
    told from what it wrote, and the call cannot be judged."""


class _DeviceBytes:
    """``size`` bytes of device memory at ``address``, as ``torch.as_tensor``
    takes them (the CUDA array interface): a uint8 tensor over memory that it
    does not own."""

    def __init__(self, address: int, size: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 2,
        }


def _fill_device_bytes(address: int, size: int, byte: int) -> None:
    import torch

    torch.as_tensor(_DeviceBytes(address, size), device="cuda").fill_(byte)


def _allocator_blocks(*states: str) -> dict[int, int]:
    """``{address: bytes}`` of the blocks in one of ``states`` that
    PyTorch's CUDA caching allocator holds on the current device, in every
    memory pool (a CUDA graph capture allocates in a pool of its own); none
    before the process has used CUDA. A block is ``active_allocated`` while
    a tensor holds it, ``inactive`` when it is free, and
    ``active_pending_free`` in between: freed while another stream still
    used it (``Tensor.record_stream``), it stays with the allocator until
    that stream's work is done and the next allocation notices."""
    import torch

    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return {}
    device = torch.cuda.current_device()
    return {
        block["address"]: block["size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device
        for block in segment["blocks"]
        if block["state"] in states
    }


def allocated_blocks() -> set[int]:
    """The addresses of the device memory blocks that live tensors hold now:
    what :func:`poison_new_outputs` takes to tell the memory a call
    allocated from the memory it was given."""
    return set(_allocator_blocks("active_allocated"))


def poison_free_memory(byte: int = POISON_BYTE) -> int:
    """Fill the device memory that PyTorch's allocator holds free with
    ``byte``, so that what the next call allocates there starts from it and
    not from what an earlier call left (``POISON_BYTE``); the bytes filled.

    The blocks are filled where they are, through their addresses, and none
    is allocated: the allocator hands out the same blocks as without the
    fill. That reaches the free blocks of a CUDA graph's private pool too,
    which no allocation outside the capture can take (intermediate buffers
    that the captured call freed; every replay writes them before it reads
    them). Memory that the allocator takes fresh from the driver afterwards
    is not covered: :func:`call_on_poisoned_memory` calls again when that
    happened, and ``bench.py`` fills the outputs of a captured call itself
    (:func:`poison_new_outputs`).

    A block whose free waits for work on another stream is filled as well
    (``active_pending_free``, see :func:`_allocator_blocks`): the next
    allocation can hand it out, and it takes nothing from the driver for
    it. The device is idle by then, so nothing reads or writes the block
    any more."""
    import torch

    if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
        return 0
    # First, so that the work the pending frees wait for is done.
    torch.cuda.synchronize()
    free = _allocator_blocks("inactive", "active_pending_free")
    for address, size in free.items():
        _fill_device_bytes(address, size, byte)
    if free:
        torch.cuda.synchronize()
    return sum(free.values())


def poison_new_outputs(outputs: Any, held: set[int], byte: int = POISON_BYTE) -> None:
    """Fill with ``byte`` the storage of every tensor of ``outputs`` that
    was allocated since ``held`` was taken (:func:`allocated_blocks`). For
    the outputs of a call captured in a CUDA graph, between the capture and
    the first replay: the capture allocated them and wrote nothing, so the
    replay finds them as the driver handed them out. An output in memory
    from before the call (a view of an input, the input that the repro
    writes into, a buffer of the module) is left as it is."""
    import torch

    new = _allocator_blocks("active_allocated")
    filled = set(held)
    for tensor in flatten_outputs(outputs):
        storage = tensor.untyped_storage()
        address = storage.data_ptr()
        if tensor.is_cuda and address in new and address not in filled:
            filled.add(address)
            _fill_device_bytes(address, storage.nbytes(), byte)
    torch.cuda.synchronize()


def _device_allocations() -> int:
    """How many times PyTorch's allocator has taken memory from the driver
    on the current device (0 before the process has used CUDA). The count
    tells a call that took fresh memory where the reserved bytes do not: an
    allocator that finds no room releases its cached blocks to the driver
    and asks again, as does a call that empties the cache itself (a CUDA
    graph capture does), and the bytes it holds afterwards can be those
    from before the call, or fewer."""
    import torch

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return torch.cuda.memory_stats()["num_device_alloc"]
    return 0


def call_on_poisoned_memory(
    call: Callable[[list[Any]], Any],
    fresh_inputs: Callable[[], list[Any]],
    byte: int = POISON_BYTE,
    tries: int = 3,
) -> Any:
    """``call(fresh_inputs())`` on free memory filled with ``byte``
    (:func:`poison_free_memory`; the inputs are made first, so they are not
    part of it). A call during which the allocator took memory from the
    driver may hold outputs or intermediate buffers there, which the fill
    did not reach: its outputs are dropped and it runs again on new inputs,
    now on the blocks that it left free, up to ``tries`` calls in all. A
    call that takes memory from the driver every time (one that keeps what
    it allocates, say, or that empties the allocator's cache) raises
    :class:`UnfilledMemory`: fresh device memory reads as zeros on a B200,
    so an element left unwritten there would pass wherever the right value
    is zero."""
    for _ in range(tries):
        # The earlier call's outputs and inputs go before the fill: this
        # call starts from the allocator state of the one before it, with
        # the blocks that one took from the driver free and filled.
        outputs = inputs = None
        inputs = fresh_inputs()
        poison_free_memory(byte)
        taken = _device_allocations()
        outputs = call(inputs)
        if _device_allocations() == taken:
            return outputs
    raise UnfilledMemory(
        f"the call took fresh device memory in each of {tries} calls: its "
        "outputs may lie in memory that was not filled before it"
    )


def forward_on_poisoned_memory(
    port: Any, repro_id: str, shape: str, byte: int = POISON_BYTE
) -> Any:
    """The port's outputs on fresh inputs of the shape point, from a call
    that found the free device memory filled with ``byte``
    (:func:`call_on_poisoned_memory`): what it returns is what it wrote, not
    what an earlier call, of this config or another, left in the blocks that
    ``torch.empty`` recycles. What ``check_port.py`` and ``autotune.py``
    judge, and what :func:`check_written` has them run again."""
    import torch

    with torch.no_grad():
        outputs = call_on_poisoned_memory(
            port.forward, lambda: make_inputs(repro_id, shape), byte
        )
    torch.cuda.synchronize()
    return outputs


def replay_on_poisoned_memory(
    call: Callable[[list[Any]], Any],
    inputs: list[Any],
    fresh_inputs: Callable[[], list[Any]],
    byte: int = POISON_BYTE,
) -> Any:
    """``call``'s outputs from the replay of a CUDA graph, the way the
    timers run it: warmed up eagerly (on ``fresh_inputs()``: a repro can
    write into its inputs), then captured on ``inputs`` and replayed once.
    An implementation may take another path under capture than in an eager
    call: the oracles of the dropout repros draw their random numbers in
    the kernel from Inductor's seed (``tl.rand``) while capturing and load
    a random tensor matching eager's otherwise, and a CuTe kernel with a
    deferred dependency wait (``cute_pdl_defer_wait``) runs ahead of its
    wait in a captured graph alone.

    The replay runs on poisoned memory. The capture allocates the call's
    outputs and writes nothing, so between the capture and the replay the
    outputs that the call allocated are filled with ``byte``, and so is the
    memory the allocator holds free, the buffers that the captured call
    freed among it: what the replay does not write is then that byte, not
    the zeros of fresh device memory or what an earlier call left.

    The replay draws its random numbers from the generator state the caller
    left (the gate's seed, ``rng_check``): the warm-up and its fresh inputs
    (``make_inputs`` reseeds) move the generator, and a graph that draws its
    seed table from it (``prims.inductor_seeds``) otherwise drew from
    wherever they left it, so even the default Inductor compile's masks
    differed from its own direct call's."""
    # (imported here: rng_check imports this module)
    from benchmarks.cute.better_benchmark import rng_check
    import torch

    state = rng_check.rng_state()
    call(fresh_inputs())
    torch.cuda.synchronize()
    held = allocated_blocks()
    graph, outputs = capture_graph(lambda: call(inputs))
    poison_free_memory(byte)
    poison_new_outputs(outputs, held, byte)
    rng_check.set_rng_state(state)
    graph.replay()
    torch.cuda.synchronize()
    return outputs


def _holds_byte(part: Any, byte: int) -> Any:
    """Which elements of ``part`` (not complex) consist of the byte ``byte``
    alone. Read through an integer view of the elements' own size, which no
    layout needs a copy for: a copy of a bool tensor would make each byte 0
    or 1."""
    import torch

    size = part.element_size()
    integer = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[size]
    pattern = int.from_bytes(bytes([byte]) * size, "little", signed=size > 1)
    return part.view(integer) == pattern


def _stored(tensor: Any) -> Any:
    """``tensor`` without a conjugate bit, over the same memory."""
    return tensor.conj() if tensor.is_conj() else tensor


def _poison_left(tensor: Any, byte: int, also: tuple[Any, int] | None = None) -> int:
    """How many elements of ``tensor`` consist of the byte ``byte`` alone (a
    complex element: both of its parts); with ``also`` (another tensor of
    the same shape and dtype, and a byte), how many of those are that byte
    alone in the other tensor too. Counted slice by slice
    (``CHECK_SLICE_ELEMENTS``)."""
    import torch

    pairs = tensor.is_complex()
    other, other_byte = (None, 0) if also is None else also
    if pairs:
        # The stored parts: of a conjugate view (x.conj()), which view_as_real
        # refuses, its conj(), the same memory without the conjugate bit
        # (resolve_conj() would negate the imaginary parts, sign bits and all).
        tensor = torch.view_as_real(_stored(tensor))
        other = None if other is None else torch.view_as_real(_stored(other))
    count = 0
    for part in _slices(tensor.shape):
        found = _holds_byte(tensor[part], byte)
        if other is not None:
            found &= _holds_byte(other[part], other_byte)
        if pairs:
            found = found.all(dim=-1)
        count += int(found.sum())
    return count


def check_written(outputs: Any, rerun: Callable[[int], Any]) -> None:
    """Raise :class:`UnwrittenOutput` when an implementation left part of
    its outputs unwritten. ``outputs`` are those of a call on memory filled
    with ``POISON_BYTE`` (:func:`call_on_poisoned_memory`, or ``bench.py``'s
    captured replay); ``rerun(byte)`` returns those of the same call on
    memory filled with ``byte``.

    An output without an element of that byte alone was written in full.
    Otherwise the implementation runs once more, on ``POISON_RECHECK_BYTE``:
    an element that nothing writes holds the first byte in the first
    outputs and the second byte in the second, while a value that the
    implementation computes (an integer -1, say) cannot follow the fill.
    The comparison is of the outputs' bytes, so it holds for every dtype,
    for outputs whose values no reference fixes (random numbers) and for
    values within any tolerance of the right ones (a zero).

    Its limit: the fill is of the memory that is free before the call. An
    output allocated in a block that the same call freed earlier (an
    intermediate buffer of its own) starts from what the call wrote there,
    and an element left unwritten in it follows neither fill. It shows only
    as a wrong value, so it passes if the intermediate held the output's
    right values there (in ``bench.py``'s replay too, which writes the
    intermediate again after the fill)."""
    first = flatten_outputs(outputs)
    suspects = [
        index for index, tensor in enumerate(first) if _poison_left(tensor, POISON_BYTE)
    ]
    if not suspects:
        return
    second = flatten_outputs(rerun(POISON_RECHECK_BYTE))
    unwritten = {}
    for index in suspects:
        a = first[index]
        b = second[index] if index < len(second) else None
        if b is None or a.shape != b.shape or a.dtype != b.dtype:
            raise StructureMismatch(
                f"output {index}: its shape or dtype differs between two calls"
            )
        if count := _poison_left(a, POISON_BYTE, (b, POISON_RECHECK_BYTE)):
            unwritten[index] = count
    if unwritten:
        raise UnwrittenOutput(
            "; ".join(
                f"output {index}: {count} of {first[index].numel()} elements were "
                "never written (they hold whatever the memory held before the call)"
                for index, count in unwritten.items()
            )
        )


# Outputs can have billions of elements (sum_b2873b4c9052's has 2**31, 16 GiB
# as float64), so the numerics checks below compare them in slices of at most
# this many elements: their temporaries, float64 conversions included, then
# take a few times 128 MiB whatever the output's size.
CHECK_SLICE_ELEMENTS = 1 << 24


def _slices(
    shape: Sequence[int], limit: int | None = None
) -> Iterator[tuple[int | slice, ...]]:
    """Indices that split a tensor of ``shape`` into views of at most
    ``limit`` (by default ``CHECK_SLICE_ELEMENTS``) elements, in row-major
    order: runs of whole rows of the first dim, and a row longer than that
    split along its own dims."""
    limit = CHECK_SLICE_ELEMENTS if limit is None else limit
    if not shape:
        yield ()
        return
    row = math.prod(shape[1:])
    if row <= limit:
        step = max(limit // max(row, 1), 1)
        for start in range(0, shape[0], step):
            yield (slice(start, start + step),)
        return
    for index in range(shape[0]):
        for rest in _slices(shape[1:], limit):
            yield (index, *rest)


def _pair_slices(shape: Sequence[int], pairs: bool) -> list[tuple[int | slice, ...]]:
    """:func:`_slices` of ``shape``; with ``pairs`` (complex tensors, compared
    by their real and imaginary parts through :func:`_piece`), of half the
    elements, so that the parts stay within ``CHECK_SLICE_ELEMENTS``."""
    return list(_slices(shape, CHECK_SLICE_ELEMENTS // 2 if pairs else None))


def _piece(tensor: Any, part: tuple[int | slice, ...], pairs: bool) -> Any:
    """``tensor[part]``; with ``pairs``, its real and imaginary parts
    (``torch.view_as_real``). A conjugate view (x.conj()), which
    view_as_real refuses, is resolved here, a slice at a time: resolving
    the whole output would copy all of it."""
    import torch

    piece = tensor[part]
    return torch.view_as_real(piece.resolve_conj()) if pairs else piece


def _nan_max(a: float, b: float) -> float:
    """``max`` that keeps a NaN, as ``Tensor.max`` does."""
    return a if math.isnan(a) else b if math.isnan(b) else max(a, b)


def _count_mismatches(a: Any, e: Any) -> int:
    """Elements where ``a != e``, counted slice by slice."""
    return sum(int((a[part] != e[part]).sum()) for part in _slices(e.shape))


def _slice_errors(a: Any, e: Any) -> tuple[float, float, bool, bool, bool]:
    """One slice of :func:`output_errors`: the max abs error and the max of
    ``|e|`` over ``e``'s finite elements, whether there are any, whether the
    NaN patterns differ, and whether an infinite element of ``e`` is not the
    same infinity in ``a``. The float64 temporaries are copies, updated in
    place, so a float64 output itself is left alone."""
    import torch

    ref = e.to(torch.float64, copy=True)
    nan_mismatch = bool((torch.isnan(a) != torch.isnan(ref)).any())
    inf_mismatch = bool((torch.isinf(ref) & (a != ref)).any())
    nonfinite = ~torch.isfinite(ref)
    if bool(nonfinite.all()):
        return 0.0, 0.0, False, nan_mismatch, inf_mismatch
    max_abs = float(
        a.to(torch.float64, copy=True)
        .sub_(ref)
        .abs_()
        .masked_fill_(nonfinite, 0.0)
        .max()
    )
    absmax = float(ref.abs_().masked_fill_(nonfinite, 0.0).max())
    return max_abs, absmax, True, nan_mismatch, inf_mismatch


def _stride_mismatches(a: Any, e: Any) -> list[int]:
    """The dims of ``e`` longer than one along which ``a`` (of ``e``'s shape)
    has another stride; the other dims' strides carry no meaning, as
    ``torch._prims_common.check_significant_strides`` has it, and outputs
    with at most one element have none."""
    if e.numel() <= 1:
        return []
    return [d for d in range(e.dim()) if e.shape[d] > 1 and a.stride(d) != e.stride(d)]


def output_errors(actual: Any, expected: Any) -> list[dict[str, Any]]:
    """Per-output max abs / rel error of ``actual`` against ``expected``,
    computed slice by slice (``CHECK_SLICE_ELEMENTS``); a complex output's
    over its real and imaginary parts.  Raises :class:`StructureMismatch`
    when the output counts differ, as :func:`check_outputs` does."""

    a_list = flatten_outputs(actual)
    e_list = flatten_outputs(expected)
    if len(a_list) != len(e_list):
        raise StructureMismatch(f"{len(a_list)} outputs, expected {len(e_list)}")
    rows = []
    for index, (a, e) in enumerate(zip(a_list, e_list, strict=True)):
        shape_match = list(a.shape) == list(e.shape)
        row: dict[str, Any] = {
            "idx": index,
            "shape": list(e.shape),
            "dtype": str(e.dtype).replace("torch.", ""),
            "shape_match": shape_match,
            "dtype_match": a.dtype == e.dtype,
            "stride_match": shape_match and not _stride_mismatches(a, e),
        }
        if shape_match and e.numel():
            # A float64 copy of a complex tensor drops its imaginary part: two
            # complex outputs compare by their real and imaginary parts.
            pairs = e.is_complex() and a.is_complex()
            if e.is_floating_point() or e.is_complex():
                max_abs = absmax = 0.0
                any_finite = nan_mismatch = inf_mismatch = False
                for part in _pair_slices(e.shape, pairs):
                    part_abs, part_absmax, part_finite, part_nan, part_inf = (
                        _slice_errors(_piece(a, part, pairs), _piece(e, part, pairs))
                    )
                    if part_finite:
                        any_finite = True
                        max_abs = _nan_max(max_abs, part_abs)
                        absmax = max(absmax, part_absmax)
                    nan_mismatch = nan_mismatch or part_nan
                    inf_mismatch = inf_mismatch or part_inf
                if any_finite:
                    row["max_abs"] = max_abs
                    # Relative to the output's magnitude, not elementwise:
                    # near-zero elements make elementwise ratios meaningless.
                    row["ref_absmax"] = absmax
                    row["max_rel"] = max_abs / max(absmax, 1e-30)
                else:
                    row["max_abs"] = row["max_rel"] = 0.0
                row["nan_mismatch"] = nan_mismatch
                row["inf_mismatch"] = inf_mismatch
            else:
                row["mismatches"] = _count_mismatches(a, e)
        rows.append(row)
    return rows


class StructureMismatch(AssertionError):
    """Wrong output count, shape, dtype or strides: never acceptable."""


class ExactMismatch(AssertionError):
    """An integer or boolean output differs: never acceptable."""


class FloatMismatch(AssertionError):
    """A float output is outside the loose eager tolerance; the anchored gate
    decides whether that is drift (Inductor-style fp32 intermediates vs
    eager's per-op rounding) or an error."""


def check_outputs(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 2e-2,
    atol: float = 2e-2,
    stochastic: set[int] | frozenset[int] = frozenset(),
    check_strides: bool = True,
    inductor: Callable[[], Any] | None = None,
    vs_inductor: list[dict[str, Any]] | None = None,
) -> None:
    """Compare against eager; raises one of the mismatch classes above.
    Every output needs eager's shape and dtype, and with ``check_strides``
    its strides along the dims longer than one (the others carry no meaning,
    as ``torch._prims_common.check_significant_strides`` has it; outputs with
    at most one element are free).
    Inductor may pad an output's strides (comprehensive padding), so its
    baseline is compared without them; :func:`output_errors` records the
    mismatch. Outputs in ``stochastic`` (random number dependent: eager draws
    them from its global generator) are not compared by value here;
    :class:`AnchoredGate` judges them (``rng_check`` for the outputs a
    random op reaches; bench.py passes those as well).

    An integer or boolean output that differs from eager's is compared with
    the default Inductor compile's when that compile's own output differs
    from eager's too (:func:`_inductor_reference`): eager leaves such a value
    to its implementation (the order of ``topk``'s tied values, say) and
    Inductor's kernels, which the ports mirror, settle it another way.
    ``inductor`` returns that compile's outputs on the same inputs and is
    called only for such an output; ``vs_inductor`` gets an entry for each
    output that passed this way. Without ``inductor``, and for every output
    Inductor reproduces, eager is the only reference."""
    a_list = flatten_outputs(actual)
    e_list = flatten_outputs(expected)
    if len(a_list) != len(e_list):
        raise StructureMismatch(f"{len(a_list)} outputs, expected {len(e_list)}")
    float_errors = []
    for index, (a, e) in enumerate(zip(a_list, e_list, strict=True)):
        if a.shape != e.shape:
            raise StructureMismatch(
                f"output {index}: shape {list(a.shape)} != {list(e.shape)}"
            )
        if a.dtype != e.dtype:
            raise StructureMismatch(f"output {index}: dtype {a.dtype} != {e.dtype}")
        if check_strides and (dims := _stride_mismatches(a, e)):
            raise StructureMismatch(
                f"output {index}: strides {a.stride()} != {e.stride()} (dims {dims})"
            )
        if index in stochastic:
            continue
        if e.is_floating_point() or e.is_complex():
            if (error := _not_close(a, e, rtol=rtol, atol=atol)) is not None:
                float_errors.append(f"output {index}: {error}")
        elif mismatches := _count_mismatches(a, e):
            message = f"output {index}: {mismatches} of {e.numel()} elements differ"
            if inductor is None:
                raise ExactMismatch(message)
            baseline = flatten_outputs(inductor())
            # Only an output of eager's structure can stand in for eager's.
            if len(baseline) != len(e_list) or baseline[index].shape != e.shape:
                raise ExactMismatch(message)
            inductor_mismatches = _inductor_reference(a, e, baseline[index], message)
            if vs_inductor is not None:
                vs_inductor.append(
                    {
                        "idx": index,
                        "reference": "inductor",
                        "elements": e.numel(),
                        "mismatches_vs_eager": mismatches,
                        "inductor_mismatches_vs_eager": inductor_mismatches,
                    }
                )
    if float_errors:
        raise FloatMismatch("\n".join(float_errors))


def _inductor_reference(a: Any, e: Any, baseline: Any, message: str) -> int:
    """Judge an integer or boolean output ``a`` that differs from eager's
    ``e`` (``message`` says in how many elements) against the default
    Inductor compile's ``baseline``. Inductor's output is the reference only
    when it differs from eager's itself, and then ``a`` must equal it element
    for element: a port that does what Inductor's kernels do reproduces
    their output, so any other difference stays an :class:`ExactMismatch`.
    Returns the number of elements in which Inductor's output differs from
    eager's, which is why it is the reference."""
    inductor_mismatches = _count_mismatches(baseline, e)
    if not inductor_mismatches:
        # Inductor reproduces eager, so every implementation has to.
        raise ExactMismatch(message)
    if differing := _count_mismatches(a, baseline):
        raise ExactMismatch(
            f"{message} from eager's and {differing} from the default Inductor "
            f"compile's, which differs from eager's in {inductor_mismatches}"
        )
    return inductor_mismatches


def _slice_not_close(
    a: Any, e: Any, *, rtol: float, atol: float
) -> tuple[int, float, float] | None:
    """One slice of :func:`_not_close`: how many elements are outside the
    tolerance and their greatest absolute and relative differences, or None
    when every element is within it."""
    import torch

    matches = torch.isclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
    if bool(matches.all()):
        return None
    wide = torch.promote_types(e.dtype, torch.float64)
    abs_diff = (a.to(wide) - e.to(wide)).abs().masked_fill_(matches, 0.0)
    rel_diff = (abs_diff / e.to(wide).abs()).masked_fill_(matches, 0.0)
    return int((~matches).sum()), float(abs_diff.max()), float(rel_diff.max())


def _not_close(a: Any, e: Any, *, rtol: float, atol: float) -> str | None:
    """Why two float tensors of one shape and dtype are not close, or None:
    ``torch.testing.assert_close``'s verdict (``torch.isclose`` with
    ``equal_nan``), taken slice by slice. An output of one slice gets
    ``assert_close``'s message, a larger one the same statistics over the
    whole output, without the elements' indices."""
    import torch

    parts = list(_slices(e.shape))
    if len(parts) <= 1:
        try:
            torch.testing.assert_close(
                a, e, rtol=rtol, atol=atol, equal_nan=True, check_dtype=False
            )
        except AssertionError as error:
            return str(error)
        return None
    mismatches = 0
    greatest_abs = greatest_rel = 0.0
    for part in parts:
        found = _slice_not_close(a[part], e[part], rtol=rtol, atol=atol)
        if found is not None:
            mismatches += found[0]
            greatest_abs = _nan_max(greatest_abs, found[1])
            greatest_rel = _nan_max(greatest_rel, found[2])
    if not mismatches:
        return None
    return (
        "Tensor-likes are not close!\n\n"
        f"Mismatched elements: {mismatches} / {e.numel()} "
        f"({mismatches / e.numel():.1%})\n"
        f"Greatest absolute difference: {greatest_abs} (up to {atol} allowed)\n"
        f"Greatest relative difference: {greatest_rel} (up to {rtol} allowed)"
    )


def stochastic_outputs(repro_id: str, shape: str, instance: Any) -> set[int]:
    """Indices of the repro's outputs that depend on random numbers."""
    bb_path()
    import oracle_harness  # pyrefly: ignore [missing-import]

    return set(
        oracle_harness.detect_stochastic_outputs(
            instance, make_inputs(repro_id, shape, seed=0)
        )
    )


def inductor_outputs(repro_id: str, shape: str, instance: Any) -> Callable[[], Any]:
    """The default Inductor compile's outputs on the repro's inputs, as
    :func:`check_outputs` takes them (``inductor``): compiled and run by the
    first call and kept for the later ones, so a job that compiles no
    Inductor code otherwise (``autotune.py``) compiles it only for a port
    with an integer or boolean output that differs from eager's."""
    import torch

    @functools.cache
    def outputs() -> Any:
        compiled = compile_inductor(repro_id, shape, instance)
        with torch.no_grad():
            return compiled(*make_inputs(repro_id, shape))

    return outputs


def pick_check_notes(
    actual: Any,
    expected: Any,
    *,
    rtol: float,
    atol: float,
    stochastic: set[int] | frozenset[int],
    inductor: Callable[[], Any] | None,
) -> dict[str, Any]:
    """Judge a pick's outputs against eager's as an autotune does, and
    return what its record notes of it.

    Structure and exact outputs must match (:func:`check_outputs` raises
    otherwise; an integer or boolean output that the default Inductor
    compile's does not reproduce either must equal Inductor's instead). A
    float drift beyond the loose tolerance is noted, not raised (``bench.py``
    runs the anchored gate): ``eager_allclose_warning``. The outputs judged
    against Inductor's are noted too: ``exact_vs_inductor``."""
    notes: dict[str, Any] = {}
    vs_inductor: list[dict[str, Any]] = []
    try:
        check_outputs(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            stochastic=stochastic,
            inductor=inductor,
            vs_inductor=vs_inductor,
        )
    except FloatMismatch as error:
        notes["eager_allclose_warning"] = str(error)[:1000]
    if vs_inductor:
        notes["exact_vs_inductor"] = vs_inductor
    return notes


def pinned_round_trip(
    repro_id: str,
    shape: str,
    backend: str,
    kernels: dict[str, dict[str, Any]],
    check: Callable[[Any], object],
) -> dict[str, bool]:
    """Rebuild a port from the decorators of ``kernels`` (the entries of an
    autotune record), as ``bench.py`` will, and check it as a pick is checked
    before a record holds it: run on poisoned memory, every element written
    (:func:`check_written`), its outputs through ``check`` (which raises on
    a mismatch). Returns :func:`pin_roundtrip` of the rebuilt port: whether
    each kernel generates the recorded code."""
    pinned = load_port(
        repro_id,
        backend,
        pinned={name: kernel["decorator"] for name, kernel in kernels.items()},
    )
    again = forward_on_poisoned_memory(pinned, repro_id, shape)
    check_written(
        again, lambda byte: forward_on_poisoned_memory(pinned, repro_id, shape, byte)
    )
    check(again)
    return pin_roundtrip(pinned, kernels)


def ulp_of(dtype: Any, magnitude: Any) -> Any:
    """Spacing of ``dtype``'s representable values at ``magnitude`` (a
    float64 tensor): one unit in the last place, per element. Only a finite
    magnitude has one: what an infinity or a NaN gets is not defined (the
    gate's error is 0 there, :func:`_leaf_second_pass`)."""
    import torch

    info = torch.finfo(dtype)
    # The binade is frexp's exponent, which is exact. floor(log2(x)) is not:
    # CUDA's float64 log2 of 8.0 is 2.9999999999999996 (half the unit, at 24
    # of the powers of two that a bf16 value can be), and the correctly
    # rounded log2 of the float64 just below 8.0 is 3.0 (twice the unit).
    exponent = torch.frexp(magnitude.clamp_min(info.tiny)).exponent
    return exponent.sub_(1).double().exp2_().mul_(info.eps)


def _peak(values: Any) -> float:
    return float(values.max()) if values.numel() else 0.0


def _leaf_first_pass(
    candidate: Any, baseline: Any, reference: Any
) -> tuple[int, bool, float, float]:
    """One slice of :func:`_anchored_leaf`'s first pass: the elements where
    the baseline's error is not finite but the reference is (the baseline is
    not finite there, or its difference from the reference overflows
    float64), whether the candidate's NaN pattern differs from the
    reference's, and the baseline error and ``|ref|`` maxima over the
    reference's finite elements."""
    import torch

    ref = reference.double()
    finite = torch.isfinite(ref)
    err = (baseline.double() - ref).abs_()
    baseline_nonfinite = int((finite & ~torch.isfinite(err)).sum())
    nan_differs = bool((torch.isnan(candidate) != torch.isnan(ref)).any())
    err_base = _peak(err.where(finite, 0.0))
    absmax = _peak(ref.abs().where(finite, 0.0))
    return baseline_nonfinite, nan_differs, err_base, absmax


def _gate_threshold(err_base: float, absmax: float) -> float:
    """better-benchmark's threshold for one output, ``max(3 * baseline_error,
    1e-5 * max(|ref|max, 1))``, capped at the largest float64. Three times a
    baseline error above a third of that is infinite, and an infinite
    threshold would pass an error that is not finite itself: an infinite
    candidate where the reference is finite, a difference that overflows."""
    return min(max(3.0 * err_base, 1e-5 * max(absmax, 1.0)), sys.float_info.max)


def _leaf_second_pass(
    candidate: Any, reference: Any, threshold: float
) -> tuple[float, int, bool]:
    """One slice of :func:`_anchored_leaf`'s second pass: the candidate's
    error maximum, the elements past the threshold but within one unit in the
    last place, and whether every element passes."""
    import torch

    ref = reference.double()
    finite = torch.isfinite(ref)
    err = (candidate.double() - ref).abs_().where(finite, 0.0)
    ok = err <= threshold
    one_ulp_flips = 0
    if candidate.dtype in (torch.bfloat16, torch.float16):
        within_ulp = err <= ulp_of(candidate.dtype, ref.abs())
        one_ulp_flips = int((~ok & within_ulp).sum())
        ok |= within_ulp
    # Infinities must match exactly.
    infinite = ~(finite | torch.isnan(ref))
    inf_ok = bool((candidate[infinite].double() == ref[infinite]).all())
    return _peak(err), one_ulp_flips, bool(ok.all()) and inf_ok


def _anchored_leaf(
    candidate: Any, baseline: Any, reference: Any
) -> tuple[dict[str, Any], bool]:
    """One float output of the gate: better-benchmark's threshold
    ``max(3 * baseline_error, 1e-5 * max(|ref|max, 1))``, loosened so that an
    element may also be off by one unit in the last place of the output's
    dtype at its own magnitude. Without that allowance the gate has no
    headroom whenever Inductor's output rounds exactly like the reference
    (baseline error 0, common since the reference keeps the graph's casts):
    a different but equally valid fp32 summation order flips the bf16
    rounding of elements near a rounding midpoint. A baseline whose error is
    not finite where the reference is (the baseline is not finite there, or
    its difference from a float64 reference overflows) fails the output for
    every candidate: the error would make the threshold infinite (every
    candidate passes) or NaN (none does). A candidate's error that is not
    finite never passes: the threshold is a finite number
    (:func:`_gate_threshold`).

    The outputs are compared slice by slice (``CHECK_SLICE_ELEMENTS``), in
    two passes: the threshold needs the whole output's baseline error. A
    complex output is compared by its real and imaginary parts."""
    pairs = reference.is_complex()
    parts = _pair_slices(reference.shape, pairs)
    baseline_nonfinite = 0
    nan_differs = False
    err_base = absmax = 0.0
    for part in parts:
        part_nonfinite, part_nan, part_err, part_absmax = _leaf_first_pass(
            *(_piece(t, part, pairs) for t in (candidate, baseline, reference))
        )
        baseline_nonfinite += part_nonfinite
        nan_differs = nan_differs or part_nan
        err_base = max(err_base, part_err)
        absmax = max(absmax, part_absmax)
    if baseline_nonfinite:
        return {
            "pass": False,
            "error": "Inductor's output or its error is not finite where the "
            "reference is",
            "baseline_nonfinite": baseline_nonfinite,
        }, False
    if nan_differs:
        return {"pass": False, "error": "NaN pattern differs from the reference"}, False
    threshold = _gate_threshold(err_base, absmax)
    err_candidate = 0.0
    one_ulp_flips = 0
    passed = True
    for part in parts:
        part_err, part_flips, part_passed = _leaf_second_pass(
            _piece(candidate, part, pairs), _piece(reference, part, pairs), threshold
        )
        err_candidate = max(err_candidate, part_err)
        one_ulp_flips += part_flips
        passed = passed and part_passed
    fields = {
        "err_candidate": err_candidate,
        "err_baseline": err_base,
        "threshold": threshold,
        "ref_absmax": absmax,
        "one_ulp_flips": one_ulp_flips,
        "pass": passed,
    }
    return fields, passed


def _stochastic_leaf(candidate: Any, baseline: Any) -> tuple[dict[str, Any], bool]:
    """One random-number dependent output against Inductor's: a mask (or any
    integer output) must match exactly, a float output must pass the gate
    with Inductor's output as its reference (zero baseline error: within
    ``1e-5 * max(|ref|max, 1)`` or one unit in the last place), and so must
    the real and imaginary parts of a complex one, as the gate judges a
    deterministic complex output (``AnchoredGate.check``): an exact match
    failed the complex64 copy of a dropout's float output whose float form
    passed, for stock Inductor's own run as well. A mask's record also
    counts the elements only the candidate or only Inductor keeps."""
    import torch

    fields: dict[str, Any]
    pairs = candidate.is_complex() and baseline.is_complex()
    if candidate.is_floating_point() or pairs:
        fields, passed = _anchored_leaf(candidate, baseline, baseline)
    else:
        mismatches = _count_mismatches(candidate, baseline)
        passed = mismatches == 0
        fields = {"mismatches": mismatches, "pass": passed}
    if candidate.dtype == torch.bool:
        kept = only_candidate = only_inductor = 0
        for part in _slices(candidate.shape):
            mask, inductor_mask = candidate[part], baseline[part]
            kept += int(mask.count_nonzero())
            only_candidate += int((mask & ~inductor_mask).sum())
            only_inductor += int((inductor_mask & ~mask).sum())
        fields["kept"] = kept / candidate.numel() if candidate.numel() else 0.0
        fields["kept_only_by_candidate"] = only_candidate
        fields["kept_only_by_inductor"] = only_inductor
    return {"reference": "inductor", **fields}, passed


class AnchoredGate:
    """A loosened variant of better-benchmark's anchored oracle gate, with
    the references computed once so every candidate (each config of each
    implementation) can be judged: each float output's error against the
    reference must be within ``max(3 * inductor_error, 1e-5 * max(|ref|max,
    1))`` (better-benchmark's threshold), or within one unit in the last
    place of the output dtype at that element (the loosening,
    ``_anchored_leaf``).

    The reference is built the way better-benchmark builds its "fp64"
    reference: the eager module, its parameters and buffers converted to
    float64, run on float64 copies of the float inputs (``ref_precision``
    ``"f64_inputs"``). The graph's own dtype conversions stay, so the
    reference is float64 only up to the graph's first cast to a narrower
    dtype. Most graphs convert to fp32 right after their loads and back to
    the output dtype before their stores, so for them the reference is eager
    fp32 math rounded like the output; ``ref_dtype`` records the dtype each
    float reference output comes out in. When an op has no float64 kernel,
    the reference is the eager module on the original inputs
    (``ref_precision`` ``"eager"``); any other failure of the float64 run
    falls back the same way, except running out of memory, which raises, and
    ``ref_fallback`` in each verdict says why.

    better-benchmark skips the outputs that differ between two eager runs
    (``stochastic``). Those that repeat under the same seed depend on random
    numbers (``random``): eager draws them from its global generator, while
    Inductor draws them from a seed table (the repro's input, or one the
    graph draws itself, ``prims.inductor_seeds``) with one Philox4x32-10
    evaluation per element at its row-major flat index, keeping word 0
    (``tl.rand``). The Triton backend's ``hl.rand`` and the CuTe backend's
    with ``cute_rng_stream="word0"`` draw the same numbers, so a port's
    masks match Inductor's bit for bit. Where a walk of the eager run finds
    the graph's random ops (``rng_check.trace_draws``), every output they
    reach is *drawn* and is judged by ``rng_check.judge``: tier A against
    the default compile's calls from the same generator states (seeds 1 and
    2), tier B on the implementation's own draws, read back from its outputs
    (``rng_check``'s docstring). ``replay`` wraps a call the way the
    candidates are called (``bench.py``'s captured replay), so the default
    compile's calls draw from the states the candidates' do. A graph without
    a random op keeps the comparison with the default compile's one call
    (``_stochastic_leaf``) for its ``random`` outputs. The oracles of the
    dropout repros draw the same numbers when captured in a CUDA graph (how
    ``bench.py`` times and checks them) but, like eager, round each sample
    to bf16 before comparing it with bf16(0.1), where Inductor (without
    ``emulate_precision_casts``) and the ports compare the fp32 sample: their
    masks drop the samples just above the threshold, about 2**-12 of the
    elements, that Inductor keeps. ``check(..., gate_random=False)`` records
    such an implementation's random outputs against Inductor's without
    letting them decide the verdict. The other stochastic outputs have a
    nondeterministic summation order (atomic accumulation) and are judged
    against the reference like the deterministic outputs.

    The baseline's call and every candidate's start from free memory filled
    with ``POISON_BYTE`` (``poison_free_memory``), so a float element that a
    call leaves unwritten is a NaN (a finite value in the fp8 "fnuz"
    formats) and not what the candidate judged before it left in the block.
    The gate judges values; ``check_written`` tells an unwritten element
    whatever its right value is and in every dtype, and the checks run it
    beside the gate."""

    def __init__(
        self,
        repro_id: str,
        shape: str,
        instance: Any,
        compiled: Callable[..., Any],
        replay: Callable[[Callable[[list[Any]], Any]], Callable[[list[Any]], Any]]
        | None = None,
    ) -> None:
        import torch

        bb_path()
        from benchmarks.cute.better_benchmark import rng_check
        import oracle_harness  # pyrefly: ignore [missing-import]

        self._repro_id = repro_id
        self._shape = shape
        self._instance = instance
        # Outputs that differ between two eager runs: those that depend on
        # random numbers, and those with a nondeterministic summation order
        # (atomic accumulation). Only the former repeat under the same seed.
        self.stochastic: set[int] = set(
            oracle_harness.detect_stochastic_outputs(instance, self.inputs())
        )
        self.random: set[int] = set()
        # The graph's random ops and the outputs they reach (rng_check), from
        # a walk of the first of the two runs below; None without a random op.
        self.draws: Draws | None = None
        self.walk_error: str | None = None
        if self.stochastic:
            runs = []
            for attempt in range(2):
                # Inputs first: generating them reseeds (make_inputs).
                inputs = self.inputs()
                seed_everything(1)
                with torch.no_grad():
                    if attempt:
                        outputs = flatten_outputs(instance(*inputs))
                    else:
                        walked = None
                        try:
                            walked = rng_check.trace_draws(
                                lambda inputs=inputs: instance(*inputs)
                            )
                        except NotImplementedError as error:
                            # An op the walk's dispatch mode cannot run (a
                            # higher-order op): today's checks, with the
                            # reason.
                            self.walk_error = f"{type(error).__name__}: {error}"[:300]
                        if walked is None:
                            # From fresh inputs and the generator state the
                            # walk started from, outside the handler: its
                            # traceback would keep the walk's frames alive.
                            inputs = self.inputs()
                            seed_everything(1)
                            outputs = flatten_outputs(instance(*inputs))
                        else:
                            draws, outputs = walked
                            if draws.sites:
                                self.draws = draws
                runs.append({index: outputs[index] for index in self.stochastic})
            self.random = {
                index
                for index in self.stochastic
                if bool(
                    (
                        (runs[0][index] == runs[1][index])
                        | (runs[0][index].isnan() & runs[1][index].isnan())
                    ).all()
                )
            }
        self.ref_precision = "f64_inputs"
        self.ref_fallback: str | None = None
        try:
            self.reference = self._fp64_reference(instance)
        except torch.OutOfMemoryError:
            # Not a missing float64 kernel: a fallback here would make the
            # reference depend on the size of the outputs.
            raise
        except Exception as error:
            # Ops without float64 kernels: better-benchmark falls back to the
            # eager module on the original inputs (its "f32"). Other failures
            # fall back too; the verdicts keep the reason.
            self.ref_fallback = f"{type(error).__name__}: {error}"[:500]
        if self.ref_fallback is not None:
            # Out of the handler, whose traceback holds the float64 run's
            # frames and with them its float64 copies.
            self.ref_precision = "eager"
            inputs = self.inputs()
            seed_everything(1)
            with torch.no_grad():
                self.reference = flatten_outputs(instance(*inputs))
        inputs = self.inputs()
        seed_everything(1)
        # The baseline's outputs must be its own too (``POISON_BYTE``): a
        # NaN that it leaves where the reference is finite fails the output.
        poison_free_memory()
        with torch.no_grad():
            self.baseline = flatten_outputs(compiled(*inputs))
        self._drawn_baseline: Any = None
        if self.draws is not None:

            def call(inputs: list[Any]) -> Any:
                return compiled(*inputs)

            run = call if replay is None else replay(call)
            self._drawn_baseline = rng_check.Baseline(
                [self._seeded(run, seed) for seed in rng_check.SEEDS]
            )

    @property
    def drawn(self) -> set[int]:
        """The outputs that depend on the graph's random draws (``draws``)."""
        return set() if self.draws is None else set(self.draws.drawn)

    def _seeded(self, call: Callable[[list[Any]], Any], seed: int) -> list[Any]:
        """One call on poisoned memory from the generator state of ``seed``."""
        import torch

        inputs = self.inputs()
        seed_everything(seed)
        poison_free_memory()
        with torch.no_grad():
            return flatten_outputs(call(inputs))

    def _fp64_reference(
        self, instance: Any, substitutes: Mapping[int, Any] | None = None
    ) -> list[Any]:
        """The ``f64_inputs`` reference outputs, with ``substitutes`` in
        place of the draws of the random ops they name (``rng_check``'s tier
        B). The float64 module and inputs (a float64 copy of every float
        input) are freed on return, before the baseline runs."""
        from benchmarks.cute.better_benchmark import rng_check
        import torch

        reference = copy.deepcopy(instance).double()
        fp64_inputs = [
            x.double() if isinstance(x, torch.Tensor) and x.is_floating_point() else x
            for x in self.inputs()
        ]
        seed_everything(1)
        drawing = (
            contextlib.nullcontext()
            if substitutes is None
            else rng_check.DrawTrace(substitutes)
        )
        with torch.no_grad(), drawing:
            return flatten_outputs(reference(*fp64_inputs))

    def _drawn_reference(self, substitutes: Mapping[int, Any]) -> list[Any]:
        """The reference outputs for the given draws, in the reference's own
        precision (the eager module on the original inputs where the float64
        run failed)."""
        from benchmarks.cute.better_benchmark import rng_check
        import torch

        if self.ref_fallback is None:
            return self._fp64_reference(self._instance, substitutes)
        inputs = self.inputs()
        seed_everything(1)
        with torch.no_grad(), rng_check.DrawTrace(substitutes):
            return flatten_outputs(self._instance(*inputs))

    def inputs(self) -> list[Any]:
        return make_inputs(self._repro_id, self._shape, seed=0)

    def check(
        self, candidate: Callable[[list[Any]], Any], *, gate_random: bool = True
    ) -> dict[str, Any]:
        from benchmarks.cute.better_benchmark import rng_check
        import torch

        inputs = self.inputs()
        # The first of the two generator states rng_check.judge() compares.
        seed_everything(rng_check.SEEDS[0])
        # The candidate's outputs start from poisoned memory, not from the
        # block an earlier candidate freed with its outputs still in it
        # (``POISON_BYTE``): float elements that the candidate leaves
        # unwritten are NaN, which fails them unless the reference is NaN
        # there too (``check_written`` finds those as well, and the fp8
        # "fnuz" elements, where the fill is a finite value).
        poison_free_memory()
        with torch.no_grad():
            outputs = flatten_outputs(candidate(inputs))
        if len(outputs) != len(self.reference):
            return {"pass": False, "error": "output count differs from the reference"}
        result: dict[str, Any] = {
            "pass": True,
            "per_output": [],
            "ref_precision": self.ref_precision,
        }
        if self.ref_fallback is not None:
            result["ref_fallback"] = self.ref_fallback
        if self.walk_error is not None:
            result["walk_error"] = self.walk_error
        drawn = self.drawn
        for index, (cand, base, ref) in enumerate(
            zip(outputs, self.baseline, self.reference, strict=True)
        ):
            record: dict[str, Any] = {"idx": index}
            if index in drawn:
                # Judged with the other drawn outputs below.
                pass
            elif index in self.random and self.draws is not None:
                # It repeated under one seed and differed in another run, but
                # no random op the walk knows reaches it: an atomic
                # accumulation that repeated by chance, or a random op the
                # walk missed. It keeps the comparison with the default
                # compile's output that every random output had before
                # (below), recorded: the eager reference draws another
                # stream than a missed op of Inductor's, and against it the
                # default compile's own error would widen the budget enough
                # to pass an output that leaves the draws out.
                record["missed_by_walk"] = True
                fields, passed = _stochastic_leaf(cand, base)
                record.update(fields)
                if gate_random:
                    result["pass"] = result["pass"] and passed
                else:
                    record["gated"] = False
            elif index in self.random:
                fields, passed = _stochastic_leaf(cand, base)
                record.update(fields)
                if gate_random:
                    result["pass"] = result["pass"] and passed
                else:
                    record["gated"] = False
            elif not (ref.is_floating_point() or ref.is_complex()):
                record["skip"] = "non_float"
            else:
                record["ref_dtype"] = str(ref.dtype).replace("torch.", "")
                fields, passed = _anchored_leaf(cand, base, ref)
                record.update(fields)
                result["pass"] = result["pass"] and passed
            result["per_output"].append(record)
        if self.draws is not None:
            self._judge_draws(candidate, outputs, result, gate_random=gate_random)
        return result

    def _judge_draws(
        self,
        candidate: Callable[[list[Any]], Any],
        outputs: list[Any],
        result: dict[str, Any],
        *,
        gate_random: bool,
    ) -> None:
        """The drawn outputs' verdict (``rng_check.judge``) from the
        candidate's call from seed 1 (``outputs``) and one more from seed 2,
        into ``result``."""
        from benchmarks.cute.better_benchmark import rng_check

        assert self.draws is not None
        records: dict[int, dict[str, Any]] = {}
        verdict: dict[str, Any] = {"drawn": [], "tier": "A", "pass": True}
        if self.drawn:
            runs = [outputs, self._seeded(candidate, rng_check.SEEDS[1])]
            if len(runs[1]) != len(self.reference):
                result["pass"] = False
                result["error"] = "output count differs between the calls"
                return
            records, verdict = rng_check.judge(
                self.draws, runs, self._drawn_baseline, self._drawn_reference
            )
        if missed := sorted(self.random - self.drawn):
            # Judged against the default compile above (check()).
            verdict["missed_by_walk"] = missed
        for index, record in records.items():
            if not gate_random:
                record["gated"] = False
            result["per_output"][index] = record
        result["draws"] = verdict
        if gate_random:
            result["pass"] = result["pass"] and verdict["pass"]


def _nvidia_smi(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["nvidia-smi", *args],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _float_or_none(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def gpu_info() -> dict[str, Any]:
    """Identity and state of this process's first visible GPU (informational;
    fields nvidia-smi cannot report are None)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    fields = (
        "index",
        "uuid",
        "name",
        "power.limit",
        "driver_version",
        "temperature.gpu",
    )
    out = _nvidia_smi(
        "-i",
        visible,
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader,nounits",
    )
    rows = list(csv.reader((out or "").splitlines(), skipinitialspace=True))
    if not rows or len(rows[0]) != len(fields):
        return {"error": f"nvidia-smi gave {out!r}"}
    index, uuid, name, power, driver, temp = rows[0]
    return {
        "physical_index": index,
        "uuid": uuid,
        "name": name,
        "power_limit_w": _float_or_none(power),
        "driver": driver,
        "temperature_c": _float_or_none(temp),
    }


def gpu_temperature() -> float | None:
    return gpu_info().get("temperature_c")


def _process_owner(pid: int) -> str:
    try:
        return pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
    except (OSError, KeyError):
        return "?"


def proc_stats(uid: int | None = None) -> Iterator[tuple[int, list[str]]]:
    """``(pid, fields)`` of each process under /proc, of the account ``uid``
    only when given: the fields of its ``stat`` after the command name, its
    state first, then its parent pid and its process group.  A process that
    exits meanwhile is left out."""
    for entry in os.scandir("/proc"):
        if not entry.name.isdigit():
            continue
        try:
            if uid is not None and entry.stat().st_uid != uid:
                continue
            stat = Path(entry.path, "stat").read_text()
        except OSError:
            continue
        # The command name, in parentheses, may hold spaces and parentheses.
        yield int(entry.name), stat.rsplit(")", 1)[1].split()


def process_tree(*roots: int) -> set[int]:
    """``roots`` and their descendants, by the parent pids under /proc.  A
    job's process group does not hold all of its processes: the autotuner's
    benchmark worker and its precompile and render children start sessions
    of their own (``os.setsid``)."""
    children: dict[int, list[int]] = {}
    for pid, fields in proc_stats():
        children.setdefault(int(fields[1]), []).append(pid)
    tree = set(roots)
    stack = list(roots)
    while stack:
        for child in children.get(stack.pop(), ()):
            if child not in tree:
                tree.add(child)
                stack.append(child)
    return tree


# The environment variable whose value marks a campaign job's processes
# (``campaign.job_env``): they all inherit it, those whose parents have
# exited included.
JOB_MARKER = "BB_CAMPAIGN_JOB"


def marked_processes(marker: str) -> set[int]:
    """The processes of this account whose environment holds
    ``JOB_MARKER=marker`` (a zombie's environment reads as empty)."""
    wanted = f"{JOB_MARKER}={marker}".encode()
    found = set()
    for pid, _ in proc_stats(os.getuid()):
        try:
            environ = Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            continue
        if wanted in environ.split(b"\0"):
            found.add(pid)
    return found


def own_processes() -> set[int]:
    """This job's processes: its tree (:func:`process_tree`) and, in a
    campaign, the trees of the processes that carry its marker
    (``JOB_MARKER``): a worker whose parent has exited is init's child, out
    of the tree, but still the job's own."""
    marker = os.environ.get(JOB_MARKER)
    return process_tree(os.getpid(), *(marked_processes(marker) if marker else ()))


def foreign_gpu_processes() -> list[str] | None:
    """``user:pid`` of the processes on this job's GPU that are not its own
    (:func:`own_processes`: the autotuner's workers are the job's own); None
    when nvidia-smi cannot tell."""
    uuid = gpu_info().get("uuid")
    out = _nvidia_smi("--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader")
    if uuid is None or out is None:
        return None
    own = own_processes()
    foreign = []
    for gpu, pid in csv.reader(out.splitlines(), skipinitialspace=True):
        if gpu != uuid or not pid.isdigit() or int(pid) in own:
            continue
        if not Path(f"/proc/{pid}").exists():
            # Exited since the query (the job's own short-lived workers do).
            continue
        foreign.append(f"{_process_owner(int(pid))}:{pid}")
    return foreign


# Seconds between the samples of watch_foreign_gpu_activity.
FOREIGN_ACTIVITY_INTERVAL_S = 1.0


def _pmon_sample(uuid: str) -> list[tuple[int, int]] | None:
    """``(pid, SM utilization in percent)`` of each process ``nvidia-smi
    pmon`` reports on the GPU (``-``, no activity, reads as 0), or None when
    nvidia-smi fails or prints something else."""
    out = _nvidia_smi("pmon", "-i", uuid, "-c", "1", "-s", "u")
    if out is None:
        return None
    columns: list[str] = []
    rows = []
    for line in out.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "#":
            # The column names, then their units.
            if not columns:
                columns = fields[1:]
            continue
        if (
            "pid" not in columns
            or "sm" not in columns
            or len(fields) <= max(columns.index("pid"), columns.index("sm"))
        ):
            # Something else, or a row cut short.
            return None
        pid, sm = fields[columns.index("pid")], fields[columns.index("sm")]
        if not pid.isdigit():
            # The row pmon prints for a GPU without processes.
            continue
        rows.append((int(pid), int(sm) if sm.isdigit() else 0))
    return rows


class _ActivityWindow:
    """What one block of ``watch_foreign_gpu_activity`` saw: the samples
    taken while it ran."""

    def __init__(self) -> None:
        self.opened = time.monotonic()
        # When the block last knew its GPU's processes: as it started, then
        # at each sample that read them.
        self.told = self.opened
        self.samples = 0
        self.unknown_samples = 0
        self.max_gap_s = 0.0
        self.processes: dict[int, dict[str, Any]] = {}

    def add(
        self, rows: list[tuple[int, int]] | None, elapsed_s: float, done: float
    ) -> None:
        """A sample that ended at ``done``: the foreign processes' ``(pid, SM
        utilization)``, None when it did not read them, and the seconds of
        the block since the sample before it."""
        self.samples += 1
        if rows is None:
            self.unknown_samples += 1
            return
        self.max_gap_s = max(self.max_gap_s, done - self.told)
        self.told = done
        for pid, sm in rows:
            entry = self.processes.setdefault(
                pid, {"max_sm": 0, "active_s": 0.0, "busy_s": 0.0}
            )
            entry["max_sm"] = max(entry["max_sm"], sm)
            if sm > 0:
                entry["active_s"] += elapsed_s
            if sm >= CONTAMINATION_SM_PCT:
                entry["busy_s"] += elapsed_s


class _ActivitySampler:
    """The thread that samples a job's GPU for ``watch_foreign_gpu_activity``
    and the blocks it samples for: the one that started it and those that
    run inside that one."""

    def __init__(self) -> None:
        self.uuid: str | None = None
        self.own: set[int] = set()
        # the foreign processes seen so far, by pid, and their users
        self.users: dict[int, str] = {}
        self.windows: list[_ActivityWindow] = []
        # A sample is taken by the thread or by a block that ends.
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.last = time.monotonic()
        # (``poll`` names the thread, ``Thread-N (poll)``, as the line of
        # its traceback in a job's log does: ``audit_activity.sampler_died``)
        self.thread = threading.Thread(target=self.poll, daemon=True)

    def _read(self) -> list[tuple[int, int]] | None:
        """``(pid, SM utilization)`` of the processes on the GPU that are
        not the job's own; None when nvidia-smi did not tell them."""
        if self.uuid is None:
            # Asked again until nvidia-smi answers: one failed query must not
            # leave every sample of the job unknown.
            self.uuid = gpu_info().get("uuid")
        rows = _pmon_sample(self.uuid) if self.uuid else None
        if rows is None:
            return None
        if any(pid not in self.own and pid not in self.users for pid, _ in rows):
            self.own.update(own_processes())
        foreign = []
        for pid, sm in rows:
            if pid in self.own:
                continue
            if pid not in self.users:
                if not Path(f"/proc/{pid}").exists():
                    # Exited before the processes above were read: a worker
                    # of the job's own would pass for foreign and contaminate
                    # the record.
                    continue
                # The owner once, not at every sample: the lookup reads
                # /proc and the user database while the autotuner forks.
                self.users[pid] = _process_owner(pid)
            foreign.append((pid, sm))
        return foreign

    def take(self) -> None:
        """Read the GPU's processes once, for every block that is open."""
        with self.lock:
            now = time.monotonic()
            try:
                rows = self._read()
            except Exception:
                # Nothing a sample raises may end the sampling: a thread
                # that died would leave a record that reads clean.
                rows = None
            done = time.monotonic()
            for window in self.windows:
                window.add(rows, now - max(self.last, window.opened), done)
            self.last = now

    def poll(self) -> None:
        while not self.stop.wait(FOREIGN_ACTIVITY_INTERVAL_S):
            self.take()

    def open(self) -> _ActivityWindow:
        with self.lock:
            window = _ActivityWindow()
            self.windows.append(window)
        return window

    def close(self, window: _ActivityWindow) -> dict[str, Any]:
        """What ``window``'s block records as it ends, after one more sample
        for the stretch since the last."""
        self.take()
        with self.lock:
            self.windows.remove(window)
            closed = time.monotonic()
        return {
            "interval_s": FOREIGN_ACTIVITY_INTERVAL_S,
            "samples": window.samples,
            "unknown_samples": window.unknown_samples,
            "watched_s": round(closed - window.opened, 1),
            "max_gap_s": round(max(window.max_gap_s, closed - window.told), 1),
            "processes": {
                f"{self.users[pid]}:{pid}": {
                    "max_sm": entry["max_sm"],
                    "active_s": round(entry["active_s"], 1),
                    "busy_s": round(entry["busy_s"], 1),
                }
                for pid, entry in sorted(window.processes.items())
            },
        }


# The sampler of the block that is running in this process, for the blocks
# inside it.
_activity_sampler: _ActivitySampler | None = None


@contextlib.contextmanager
def watch_foreign_gpu_activity(record: dict[str, Any]) -> Iterator[None]:
    """Record in ``record["foreign_gpu_activity"]`` how much processes other
    than this job's own (:func:`own_processes`) computed on its GPU while the
    block runs, from ``nvidia-smi pmon`` sampled every
    ``FOREIGN_ACTIVITY_INTERVAL_S``: for each ``user:pid``, the highest SM
    utilization (percent), the seconds of the samples that saw it above zero
    (``active_s``) and of those that saw it at ``CONTAMINATION_SM_PCT`` or
    more (``busy_s``). Unlike the processes :func:`foreign_gpu_processes`
    lists, this tells a foreign job that computes from a resident process
    that idles. A pid is classified when it first shows up, against the
    job's processes at that sample; one that has exited by then is left out,
    since nothing can tell whose it was (the job's own short-lived workers
    come and go).
    Samples that nvidia-smi fails to give, or that fail to be read, count in
    ``unknown_samples``; sampling never fails the job and never stops before
    it ends.
    ``watched_s`` is how long the block ran, and ``max_gap_s`` the longest
    stretch of it without a sample that read the GPU's processes (from the
    start to the first such sample, between two, and from the last to the
    end): :func:`activity_coverage_issue` checks that the samples cover the
    job.

    A block inside another (a step of a job that is judged by its own
    stretch of the job: the cache-hint polish at the end of an autotune)
    starts no sampling of its own: its record is what the outer block's
    samples saw while it ran, with one more sample as it ends, so that the
    job still costs one query a second.

    The sampling goes on through the job's timing, where foreign work spoils
    a record and only these samples see it. That costs one nvidia-smi query
    a second, for the job's own GPU; the campaign's scheduler, whose queries
    cover every GPU, queries only when it can start a job.
    ``BB_FOREIGN_ACTIVITY=0`` in the environment turns the sampling off, to
    measure what it costs the timings for instance; the record then holds
    None."""
    global _activity_sampler
    if os.environ.get("BB_FOREIGN_ACTIVITY") == "0":
        record["foreign_gpu_activity"] = None
        yield
        return
    sampler = _activity_sampler
    if sampler is not None:
        window = sampler.open()
        try:
            yield
        finally:
            record["foreign_gpu_activity"] = sampler.close(window)
        return
    sampler = _ActivitySampler()
    window = sampler.open()
    sampler.thread.start()
    _activity_sampler = sampler
    try:
        yield
    finally:
        _activity_sampler = None
        sampler.stop.set()
        sampler.thread.join()
        record["foreign_gpu_activity"] = sampler.close(window)


def write_json(path: Path, record: dict[str, Any]) -> None:
    """Write a record whole: a reader never sees half of it."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=1, default=str) + "\n")
    tmp.replace(path)


# A bench record is contaminated when a process outside its job reached this
# SM utilization (percent) in one of the job's nvidia-smi pmon samples
# (watch_foreign_gpu_activity); idle resident processes read 0.
CONTAMINATION_SM_PCT = 5
# An autotune record only when such processes computed at that utilization
# (their ``busy_s``, summed) for this share of the job and these seconds at
# least: a blip moves a few of a long autotune's timings, and running hours
# of autotuning again over it costs more than it saves.  (Records made before
# ``busy_s`` keep the one-sample rule.)
AUTOTUNE_CONTAMINATION_SHARE = 0.01
AUTOTUNE_CONTAMINATION_MIN_S = 10.0


# A record's activity samples cover its job when at most this many of them
# failed (or one in twenty, if that is more) and no stretch of the job longer
# than ``MAX_ACTIVITY_GAP_S`` went without a sample that read the GPU.
MAX_UNKNOWN_SAMPLES = 2
MAX_ACTIVITY_GAP_S = 30.0
# A record made before the gaps were recorded: a sample every so many seconds
# at least over its ``wall_s`` (the interval plus an ``nvidia-smi pmon`` call,
# which takes up to about 5 s on a loaded machine).
MAX_SAMPLE_PERIOD_S = 6.0


def unknown_samples_allowed(activity: dict[str, Any]) -> int:
    """How many of a job's activity samples may have failed
    (``MAX_UNKNOWN_SAMPLES``, or one in twenty of them). The samples of
    several jobs merged into one, as an aggregate bench record holds them,
    name what their jobs allowed, added up (``unknown_allowed``): each
    process of a repeated bench has the allowance of a job."""
    allowed = activity.get("unknown_allowed")
    if allowed is None:
        allowed = max(MAX_UNKNOWN_SAMPLES, activity["samples"] // 20)
    return allowed


def activity_coverage_issue(record: dict[str, Any]) -> str | None:
    """Why ``record``'s foreign-activity samples do not cover its job (no
    samples, too many that failed, or a stretch of the job without one), or
    None when they do. A job's samples cover all of it only while the
    sampling thread runs: one that died, or nvidia-smi calls that kept
    failing, would otherwise leave a record that reads clean."""
    activity = record.get("foreign_gpu_activity")
    if not activity:
        return "no activity samples"
    samples, unknown = activity["samples"], activity["unknown_samples"]
    if unknown >= samples:
        return f"none of {samples} samples read the GPU"
    if unknown > unknown_samples_allowed(activity):
        return f"{unknown} of {samples} samples failed"
    gap = activity.get("max_gap_s")
    if gap is not None:
        if gap > MAX_ACTIVITY_GAP_S:
            return f"{gap:.0f} s without a sample"
    elif (wall_s := record.get("wall_s")) and wall_s > samples * MAX_SAMPLE_PERIOD_S:
        return f"{samples} samples over {wall_s:.0f} s"
    return None


def _contaminating(record: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    """The processes that contaminate ``record`` (``CONTAMINATION_SM_PCT``,
    and for an autotune record -- one without a bench record's ``impls`` --
    ``AUTOTUNE_CONTAMINATION_SHARE`` and ``AUTOTUNE_CONTAMINATION_MIN_S``),
    or None when its samples do not cover its job."""
    if activity_coverage_issue(record) is not None:
        return None
    activity = record["foreign_gpu_activity"]
    found = {
        name: entry
        for name, entry in activity["processes"].items()
        if entry["max_sm"] >= CONTAMINATION_SM_PCT
    }
    # Records made before busy_s keep the any-sample rule, and with it the
    # verdicts of the campaigns that made them.
    if found and "impls" not in record and all("busy_s" in e for e in found.values()):
        busy_s = sum(entry["busy_s"] for entry in found.values())
        job_s = activity.get("watched_s", record.get("wall_s")) or 0.0
        if busy_s < max(
            AUTOTUNE_CONTAMINATION_MIN_S, AUTOTUNE_CONTAMINATION_SHARE * job_s
        ):
            return {}
    return found


def foreign_activity(record: dict[str, Any]) -> list[str] | None:
    """The processes outside a job that computed on its GPU while it ran, as
    ``user:pid (max SM%, seconds active)``; None when the record cannot tell
    (made before the sampling existed, or its samples do not cover the job:
    :func:`activity_coverage_issue`)."""
    found = _contaminating(record)
    if found is None:
        return None
    return [
        f"{name} ({entry['max_sm']}% SM, {entry['active_s']} s)"
        for name, entry in found.items()
    ]


def activity_issue(
    record: dict[str, Any], include_unsampled: bool = False
) -> str | None:
    """Why ``record``'s timings or configs cannot count: processes outside
    its job contaminated it (:func:`foreign_activity`, or the campaign kept
    it, flagged ``contaminated``, as the cleanest of contaminated attempts),
    or its samples do not cover its job (:func:`activity_coverage_issue`);
    None when they can.  The same holds of the samples of a cache-hint
    polish that moved the record's kernels (``record["polish"]``): they are
    of the polish's own stretch, at the end of its autotune or in a job of
    its own, so the seconds a foreign process needs to contaminate it are
    counted against the polish, not against hours of searches.
    ``include_unsampled`` admits a record made without
    the sampling (no ``foreign_gpu_activity`` at all: before it existed, or
    with ``BB_FOREIGN_ACTIVITY=0``), never one whose samples miss its job."""
    found = foreign_activity(record)
    if found:
        return f"contaminated: {', '.join(found)}"
    if record.get("contaminated"):
        return "contaminated: the cleanest of its attempts"
    if found is None and not (
        include_unsampled and record.get("foreign_gpu_activity") is None
    ):
        issue = activity_coverage_issue(record)
        if issue is not None:
            return issue
    # A polish holds the samples of its own stretch (``polish.polished``):
    # where its readings picked the record's kernels, a few of them at a
    # margin of a percent or two, they count as a record's own do, by the
    # seconds of the polish; an entry without samples is one made without
    # the sampling. (The step itself discards a polish that its samples
    # speak against and keeps the searches' picks,
    # ``polish.sampled_for_foreign_work``: a ``polished`` entry with such
    # samples is not its work, and the kernels it holds do not count.)
    polish = record.get("polish") or {}
    if polish.get("status") == "polished":
        issue = activity_issue(polish, include_unsampled)
        if issue is not None:
            return f"its cache-hint polish: {issue}"
    return None


def contamination_rank(record: dict[str, Any]) -> float:
    """How much foreign processes computed while a job ran, for keeping the
    cleanest of several contaminated attempts: the contaminating processes'
    seconds active, each weighted by its peak SM share."""
    found = _contaminating(record) or {}
    return sum(entry["max_sm"] / 100 * entry["active_s"] for entry in found.values())


def git_revision(path: Path) -> str | None:
    try:
        rev = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{rev}{'-dirty' if dirty else ''}"


def versions(triton: dict[str, Any] | None = None) -> dict[str, Any]:
    """The versions a record names. ``triton``: the process's
    ``triton_backend`` where the caller has asked for it already
    (``bench.py`` asks once for all it records); asked here otherwise."""
    import torch

    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "cuda_runtime": torch.version.cuda,
        "helion_git": git_revision(REPO_ROOT),
        "better_benchmark_git": git_revision(BB_ROOT),
    }
    # The distribution that provides the ``triton`` package is not always
    # named triton (fbtriton, triton-tileir): ``triton_backend`` finds it.
    backend = triton or triton_backend()
    out["triton"] = None if backend is None else backend["distribution_version"]
    try:
        out["nvidia-cutlass-dsl"] = importlib.metadata.version("nvidia-cutlass-dsl")
    except importlib.metadata.PackageNotFoundError:
        out["nvidia-cutlass-dsl"] = None
    return out


# The environment variables that switch a Triton build onto another compiler
# path for the same Inductor kernels: Meta's warp specialization in fbtriton
# (https://github.com/facebookexperimental/triton) and the Tile IR backend
# of the Triton-to-tile-IR fork (https://github.com/triton-lang/Triton-to-tile-IR).
TRITON_SWITCHES = ("TRITON_USE_META_WS", "ENABLE_TILE")
# What a cache directory of a switched run holds beside its entries
# (``claim_caches``): the ``triton_identity`` of the runs that filled it.
CACHE_STAMP = "bb_triton_backend.json"


class TritonSwitchError(RuntimeError):
    """A switch of ``TRITON_SWITCHES`` is set and cannot be in effect, or a
    kernel was not compiled through it: the run would pass for a baseline
    it is not."""


def _switch_requested(name: str) -> bool:
    """Whether the environment asks for the switch ``name``: set to
    anything but a spelling of off."""
    return _is_on(os.environ.get(name))


def _holds_installed_triton(distribution: str) -> bool:
    """Whether the installed ``triton`` package is this distribution's
    files: its record of Triton's compiled library (``libtriton.so``) has
    the size of the file that is there. Several distributions can claim
    the package, each installed over the last (fbtriton, or a fork under a
    name of its own, over the ``triton`` that torch requires); the files
    are those of the one installed last. False where the distribution
    records no size of the library."""
    for path in importlib.metadata.files(distribution) or ():
        if path.name == "libtriton.so" and path.size is not None:
            library = Path(str(path.locate()))
            return library.is_file() and library.stat().st_size == path.size
    return False


def triton_backend() -> dict[str, Any] | None:
    """Which Triton build compiles the Inductor kernels of this process,
    and through which path; None where no Triton is installed.

    - ``distribution`` and ``distribution_version``: the installed
      distribution that provides the ``triton`` package (``triton``,
      ``fbtriton``, the Tile IR fork's ``triton`` or ``triton_tileir``);
      where several claim it (fbtriton or the fork installed over torch's
      ``triton``), the one whose files are installed
      (``_holds_installed_triton``), else the one whose version
      ``triton.__version__`` continues, and ``distributions`` names them
      all. ``version`` is ``triton.__version__`` and ``commit`` the git
      revision either names.
    - ``switches``: the values of ``TRITON_SWITCHES`` in the environment,
      and what the build makes of them: ``meta_ws`` (fbtriton's
      ``knobs.nvidia.use_meta_ws``; False for a build without the knob)
      and ``tile`` (the fork reads ``ENABLE_TILE=1``, and on its main
      ``TRITON_DEFAULT_BACKEND`` first; False for a build without a Tile IR
      backend). ``tileiras`` is the assembler the fork resolved, or
      ``tileiras_error`` why it found none.
    - ``environment``: the other variables the Triton builds and Inductor
      read that are set (``TRITON_*``, ``TILEIR_*``, ``TILE_IR_*``,
      ``TORCHINDUCTOR_*``; not the cache directories), and
      ``static_cuda_launcher``, whether Inductor launches the kernels
      itself: under the fork's ``ENABLE_TILE=1`` (its main as its older
      pin) a current Inductor compiles them only with
      ``TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER=0``.
    - ``name``: ``stock``, ``fbtriton``, ``fbtriton+meta_ws``, ``tileir`` or
      ``tileir-fork-ptx`` (the fork with its switch off).

    ``check_triton_switches`` holds the switches against it."""
    if importlib.util.find_spec("triton") is None:
        return None
    import torch._inductor.config
    import triton

    owners = importlib.metadata.packages_distributions().get("triton") or []
    found = {name: importlib.metadata.version(name) for name in dict.fromkeys(owners)}
    # Of several owners, the one whose files are installed: the versions do
    # not always tell (stock Triton and a fork on the same base both make
    # triton.__version__ the base's, with the commit in the distribution's
    # version only). Where no record tells, the one whose version
    # triton.__version__ continues (fbtriton's, with its commit appended),
    # else the longest version it starts.
    distribution = max(
        found,
        key=lambda name: (
            len(found) > 1 and _holds_installed_triton(name),
            triton.__version__.startswith(found[name]),
            len(os.path.commonprefix([found[name], triton.__version__])),
        ),
        default=None,
    )
    distribution_version = None if distribution is None else found[distribution]
    commit = re.search(
        r"git([0-9a-f]{7,40})", f"{triton.__version__} {distribution_version}"
    )
    fork = importlib.util.find_spec("triton.backends.tileir") is not None
    tile = False
    tileiras = tileiras_error = None
    if fork:
        enabled = getattr(
            sys.modules["triton.runtime.driver"], "_is_tileir_enabled", None
        )
        tile = (
            os.environ.get("ENABLE_TILE", "0") == "1" if enabled is None else enabled()
        )
        # The fork's module: stock Triton has none.
        from triton.backends.tileir.conf import (  # pyrefly: ignore [missing-import]
            TileIREnvConf,
        )

        try:
            tileiras = TileIREnvConf.get_tileiras_path()
        except RuntimeError as error:
            # The fork's "tileiras not found": check_triton_switches says so
            # where Tile IR is in effect.
            tileiras_error = str(error)
    # The knob reads the environment at every access: None without it.
    knob = getattr(triton.knobs.nvidia, "use_meta_ws", None)
    has_meta_ws = knob is not None
    meta_ws = bool(knob)
    if fork:
        name = "tileir" if tile else "tileir-fork-ptx"
    elif has_meta_ws:
        name = "fbtriton+meta_ws" if meta_ws else "fbtriton"
    else:
        name = "stock"
    return {
        "name": name,
        "distribution": distribution,
        "distribution_version": distribution_version,
        "distributions": found,
        "version": triton.__version__,
        "commit": None if commit is None else commit.group(1),
        "backends": sorted(triton.backends.backends),
        "switches": {name: os.environ.get(name) for name in TRITON_SWITCHES},
        "has_meta_ws": has_meta_ws,
        "meta_ws": meta_ws,
        "has_tileir": fork,
        "tile": tile,
        "tileiras": tileiras,
        "tileiras_error": tileiras_error,
        "environment": {
            name: os.environ[name]
            for name in sorted(os.environ)
            if name.startswith(("TRITON_", "TILEIR_", "TILE_IR_", "TORCHINDUCTOR_"))
            and name not in TRITON_SWITCHES
            and not name.endswith("_CACHE_DIR")
        },
        "static_cuda_launcher": bool(torch._inductor.config.use_static_cuda_launcher),
    }


def triton_identity(backend: dict[str, Any] | None) -> dict[str, Any] | None:
    """What of ``triton_backend`` decides the code a kernel compiles to: two
    processes with the same identity may share a cache directory and a run
    directory, two with different ones may not."""
    if backend is None:
        return None
    return {
        key: backend[key]
        for key in (
            "name",
            "distribution",
            "distribution_version",
            "version",
            "switches",
            "meta_ws",
            "tile",
            "environment",
            "static_cuda_launcher",
        )
    }


def triton_label(backend: dict[str, Any]) -> str:
    """A Triton build and its switches (``triton_backend``, or its
    ``triton_identity``) on a line, for the reports and the guards'
    errors; an empty identity is an environment without a Triton."""
    if not backend:
        return "no Triton"
    switches = ", ".join(
        f"{name}={value}"
        for name, value in backend["switches"].items()
        if value is not None
    )
    return (
        f"{backend['name']}: {backend['distribution']} "
        f"{backend['distribution_version']}"
        + (f", {switches}" if switches else "")
        + ("" if backend["static_cuda_launcher"] else ", Inductor's launcher off")
    )


def check_triton_switches(backend: dict[str, Any] | None) -> None:
    """Raise ``TritonSwitchError`` when the environment asks for a switch of
    ``TRITON_SWITCHES`` that the installed Triton (``triton_backend``)
    cannot put in effect, before anything compiles: another build than the
    switch's (stock Triton ignores both variables and would compile as
    always) or a spelling the build does not read as on; so with
    ``TRITON_DEFAULT_BACKEND=tileir`` under a build without that backend,
    which has nothing to select. And where Tile IR
    is in effect, however it was selected (``ENABLE_TILE=1``, or
    ``TRITON_DEFAULT_BACKEND=tileir`` on the fork's main): a Tile IR
    assembler that is missing, or the fork's fallback to its PTX path
    (``TRITON_TILEIR_RUNTIME_FALLBACK=1``), which reruns a kernel whose Tile
    IR launch raised without saying so."""
    asked = [name for name in TRITON_SWITCHES if _switch_requested(name)]
    if backend is None:
        if asked:
            raise TritonSwitchError(
                f"{asked[0]}={os.environ[asked[0]]} is set, and no Triton is installed"
            )
        return
    build = (
        f"the installed Triton ({backend['distribution']} "
        f"{backend['distribution_version']}, triton.__version__ {backend['version']})"
    )
    for name in asked:
        value = os.environ[name]
        if name == "TRITON_USE_META_WS":
            if not backend["has_meta_ws"]:
                raise TritonSwitchError(
                    f"{name}={value} is set, but {build} has no Meta warp "
                    "specialization (no knobs.nvidia.use_meta_ws: not fbtriton); "
                    "it would compile as without the switch"
                )
            if not backend["meta_ws"]:
                raise TritonSwitchError(
                    f"{name}={value} is set, but {build} does not read that value as on"
                )
            continue
        if not backend["has_tileir"]:
            raise TritonSwitchError(
                f"{name}={value} is set, but {build} has no Tile IR backend "
                "(no triton.backends.tileir: not the Triton-to-tile-IR fork); "
                "it would compile through PTX as without the switch"
            )
        if not backend["tile"]:
            raise TritonSwitchError(
                f"{name}={value} is set, but {build} does not select its Tile "
                "IR backend: it reads ENABLE_TILE=1 only, and "
                f"TRITON_DEFAULT_BACKEND "
                f"({os.environ.get('TRITON_DEFAULT_BACKEND')!r}) first where set"
            )
    if (
        os.environ.get("TRITON_DEFAULT_BACKEND") == "tileir"
        and not backend["has_tileir"]
    ):
        raise TritonSwitchError(
            f"TRITON_DEFAULT_BACKEND=tileir is set, but {build} has no Tile IR "
            "backend to select (no triton.backends.tileir: not the "
            "Triton-to-tile-IR fork)"
        )
    if not backend["tile"]:
        return
    selected = ", ".join(
        f"{name}={os.environ[name]}"
        for name in ("ENABLE_TILE", "TRITON_DEFAULT_BACKEND")
        if os.environ.get(name)
    )
    if os.environ.get("TRITON_TILEIR_RUNTIME_FALLBACK", "0") == "1":
        raise TritonSwitchError(
            f"Tile IR is in effect ({selected}) with "
            "TRITON_TILEIR_RUNTIME_FALLBACK=1: a kernel whose Tile IR launch "
            "raises would run through PTX instead, unnoticed"
        )
    tileiras = backend["tileiras"]
    if tileiras is None or not os.access(tileiras, os.X_OK):
        raise TritonSwitchError(
            f"Tile IR is in effect ({selected}), but its assembler is missing "
            f"(tileiras: {tileiras or backend['tileiras_error']}; "
            f"TRITON_TILEIRAS_PATH={os.environ.get('TRITON_TILEIRAS_PATH')!r})"
        )


def cache_directories() -> dict[str, str]:
    """The on-disk caches a compiled Inductor kernel can come back from,
    by the variable that names each: Inductor's (its FX-graph cache hands
    back the cubins of the run that filled it) and, where it is set,
    Triton's (unset, Inductor puts Triton's inside its own)."""
    from torch._inductor.runtime.cache_dir_utils import default_cache_dir

    found = {
        "TORCHINDUCTOR_CACHE_DIR": os.path.abspath(
            os.environ.get("TORCHINDUCTOR_CACHE_DIR") or default_cache_dir()
        )
    }
    if os.environ.get("TRITON_CACHE_DIR"):
        found["TRITON_CACHE_DIR"] = os.path.abspath(os.environ["TRITON_CACHE_DIR"])
    return found


def _holds_kernels(variable: str, path: Path) -> bool:
    """Whether the cache directory ``path`` (``variable`` names which of
    ``cache_directories`` it is) holds compiled kernels. An entry of
    Triton's cache is a kernel's when it holds the kernel's metadata: a
    Triton build also keeps the launcher modules of its drivers there, which
    the fork builds as it is imported (``cuda_utils``, ``tileir_utils``).
    Of Inductor's cache every entry counts, but Triton's inside it, which
    is judged as Triton's, and the stamp, also the file that another
    process of the run is leaving it from (``leave_stamp``)."""
    if not path.is_dir():
        return False
    if variable == "TRITON_CACHE_DIR":
        return any(path.glob("*/*.json"))
    return any(path.glob("triton/*/*/*.json")) or any(
        entry.name != "triton" and not entry.name.startswith(CACHE_STAMP)
        for entry in path.iterdir()
    )


def leave_stamp(stamp: Path, identity: dict[str, Any]) -> None:
    """Leave ``identity`` as the ``stamp`` of a cache directory
    (``claim_caches``) or of a run directory (``campaign.py``) unless one
    is there, whole or not at all: processes started at once on one fresh
    directory (benches by hand, after one ``source`` of an environment's
    script) each write a file of their own and link it as the stamp. The
    first link stands, and each of them is then held against it."""
    own = stamp.with_name(f"{stamp.name}.{os.getpid()}.tmp")
    own.write_text(json.dumps(identity, indent=1) + "\n")
    try:
        with contextlib.suppress(FileExistsError):
            os.link(own, stamp)
    finally:
        own.unlink()


def claim_caches(backend: dict[str, Any] | None) -> dict[str, str]:
    """Hold this process's cache directories (``cache_directories``) to its
    Triton build and switches; the directories.

    Triton keys its kernel cache on ``TRITON_USE_META_WS`` and on the
    backend, but Inductor's FX-graph cache keys on the installed ``triton``
    package alone: a run with a switch on that finds the entries of a run
    with it off compiles nothing and launches that run's cubins (measured
    with fbtriton). So a run with a switch in effect takes only directories
    that hold no kernels (``_holds_kernels``) or that runs of the same
    ``triton_identity`` filled, and leaves that identity there
    (``CACHE_STAMP``, ``leave_stamp``); every run, with a switch or
    without, refuses a directory that carries another identity
    (``TritonSwitchError``), also the one that a process started beside it
    left first. A run without a switch leaves no stamp and takes an
    unstamped directory as it is, as before.

    ``campaign.py`` gives every job empty directories of its own; this is
    for benches started by hand."""
    identity = triton_identity(backend)
    switched = backend is not None and (backend["meta_ws"] or backend["tile"])
    directories = cache_directories()

    def hold(variable: str, directory: str) -> None:
        """Refuse a directory whose stamp is another identity's."""
        stamp = Path(directory) / CACHE_STAMP
        if stamp.exists() and (other := json.loads(stamp.read_text())) != identity:
            raise TritonSwitchError(
                f"{variable} {directory} holds the kernels of another Triton "
                f"build or switch state ({triton_label(other)}), and this "
                f"process is {triton_label(identity or {})} ({identity}): give "
                "every baseline cache directories of its own"
            )

    # Every directory is judged before any is stamped: a bench that one of
    # them refuses leaves no stamp in another that it then never fills.
    for variable, directory in directories.items():
        hold(variable, directory)
        path = Path(directory)
        if (
            switched
            and not (path / CACHE_STAMP).exists()
            and _holds_kernels(variable, path)
        ):
            raise TritonSwitchError(
                f"{variable} {directory} is not empty and names no Triton "
                "build: a kernel that a run without the switch cached there "
                "would be launched as this run's (Inductor's FX-graph cache "
                "does not key on the switch); give the run empty cache "
                "directories of its own"
            )
    if switched:
        assert identity is not None
        for variable, directory in directories.items():
            path = Path(directory)
            if not (path / CACHE_STAMP).exists():
                path.mkdir(parents=True, exist_ok=True)
                leave_stamp(path / CACHE_STAMP, identity)
            # Also the stamp that a process started beside this one left.
            hold(variable, directory)
    return directories


def _is_on(value: str | None) -> bool:
    return (value or "").strip().lower() not in ("", "0", "false", "off", "no")


def artifact_issue(
    backend: dict[str, Any] | None, configs: Sequence[dict[str, Any]]
) -> str | None:
    """Why the kernels an Inductor compile launches (``configs``:
    ``inductor_kernel_configs``) are not this process's Triton build's
    (``backend``: ``triton_backend``) compiled in its switch state, or
    None when they are. In either direction: a run with a switch must not
    time a kernel compiled without it, and a run without one (stock
    Triton, or the control of a baseline: fbtriton or the Tile IR fork
    with the switch off) must not time a kernel compiled under it.

    - A kernel generated for another Triton build or backend than this
      process's (its ``backend_hash`` against ``inductor_backend_hash``,
      which is asked only where a kernel names one: the kernels of an
      Inductor that writes none are not compared).
    - A launched binary that a Triton of another ``triton.__version__``
      compiled.
    - One compiled for another backend than Tile IR under ``ENABLE_TILE=1``,
      or for Tile IR without it.
    - One compiled without ``TRITON_USE_META_WS`` under it, or under it
      without.
    - With a switch in effect, one of which Triton's cache holds no
      metadata to tell.

    Such a compile is a cached kernel of another run, and its timing would
    pass for this one's."""
    if backend is None:
        return None
    switched = backend["meta_ws"] or backend["tile"]
    here = None
    for kernel in configs:
        generated = kernel.get("backend_hash")
        if generated is not None:
            here = here or inductor_backend_hash()
            if generated != here:
                return (
                    f"{kernel['name']} was generated for another Triton build or "
                    f"backend than this process's {backend['distribution']} "
                    f"{backend['distribution_version']} (Inductor's backend_hash "
                    f"{generated[:12]}, here {here[:12]})"
                )
        for config in kernel.get("launchers", [kernel]):
            artifact = config.get("artifact")
            if artifact is None:
                if switched:
                    return (
                        f"{kernel['name']}: Triton's cache holds no metadata of "
                        "the binary it launches, so nothing shows that it was "
                        f"compiled as {backend['name']}"
                    )
                continue
            if artifact["triton_version"] not in (None, backend["version"]):
                return (
                    f"{kernel['name']} launches a binary that Triton "
                    f"{artifact['triton_version']} compiled, not this process's "
                    f"{backend['version']}"
                )
            if backend["tile"] and artifact["backend"] != "tileir":
                return (
                    f"{kernel['name']} launches a binary compiled for the "
                    f"{artifact['backend']} backend, not through Tile IR"
                )
            if not backend["tile"] and artifact["backend"] == "tileir":
                return (
                    f"{kernel['name']} launches a binary compiled through Tile "
                    "IR, and ENABLE_TILE is not in effect in this process"
                )
            if backend["meta_ws"] and not _is_on(artifact["meta_ws"]):
                return (
                    f"{kernel['name']} launches a binary compiled without "
                    "TRITON_USE_META_WS"
                )
            if not backend["meta_ws"] and _is_on(artifact["meta_ws"]):
                return (
                    f"{kernel['name']} launches a binary compiled under "
                    f"TRITON_USE_META_WS={artifact['meta_ws']}, which is not in "
                    "effect in this process"
                )
    return None
