"""Summarize a better-benchmark campaign: aggregates, families and kernels.

Reads ``<run>/bench/*.json`` (and the autotune records under
``<run>/configs``) and writes ``<run>/report.md`` and ``<run>/report.json``.
Speedups are ``baseline_us / helion_cute_us`` (>1 means Helion+CuTe is
faster); ``inductor`` is the fastest of the Inductor compiles a record
holds (``common.INDUCTOR_IMPLS``: default, coordinate descent, coordinate
descent with multi-kernel reductions, the options of
``mode="max-autotune"`` and, in the records of benches that
listed it, the same without Inductor's bounds checks,
``inductor_noassert``), and the report names which one that was
(Fastest Inductor compile). A record of
several bench processes (``campaign.py --bench-repeats``: the aggregate
``<point>.json``; its per-process records ``<point>.r<k>.json`` are no rows
of their own) gives each timing as the median over the processes and each
speedup as the median of the per-process ratios, Inductor being the fastest
of its compiles in each process (``summarize``; the README's Baseline
section has the rule and why the ratio of the medians is not it). An
implementation is left out of every comparison and aggregate when it failed
its run or the anchored numerics gate (``FAIL`` in the numerics column),
or, for a Helion port, when its pinned kernels no longer generate the code
the autotune measured (``stale``: ``code_matches_autotune`` is false, so the
timing is not of the tuned kernels; the source-line comments of the code do
not count, except for an autotune record made before records held the
digest without them: ``common.pin_roundtrip``). The pinned helion.inductor
code (``inductor_helion_pretuned``) written by another helion.inductor than
this tree's (``source_hash_matches`` false) is marked ``stale?``, which only
labels it: its code may still be what helion.inductor generates, so its
timing stays in. One exception, in a record
of several processes: an Inductor compile that failed in some of them
(``FAIL`` in the column as well) still stands in the baseline of the
processes in which it ran and passed (``impl_times``), and the report lists
it.

The aggregates count only records whose foreign GPU activity was sampled
and clean (``common.activity_issue``): a bench record during which a
process outside the job computed on its GPU, or one whose activity samples
do not cover its job, leaves its kernel out of them, and such an autotune
record leaves out its port (``--include-unsampled`` counts the records made
before the sampling existed, which have no samples at all; never one whose
samples miss its job). The report lists these records. A port's timing counts
only while its point's autotune record holds the kernels ``bench.py``
pinned (``autotune_code_nosrc_sha256`` where the entry and the record hold
the digests without source-line comments, else ``autotune_code_sha256``;
records made before name their decorators only): a port timed on a
provisional config (an earlier run's,
standing in until the port's own autotune has run: ``plan_run.py
--provisional-triton``), or on a record that an autotune has replaced since
or removes while it runs, shows its numbers, even when that config now
generates other code, but stays out of the aggregates too. For each timer
it gives

- aggregates over every counted kernel and without the ``--without``
  kernels (by default T5's relative-position-bias backward, the selection's
  longest kernel under Inductor, which dominates any time-weighted total):
  the geomean speedup of Helion+CuTe over Inductor; the time-weighted speedup,
  total Inductor time over total Helion+CuTe time; the model-weighted one,
  each kernel weighted by its ``model_share`` in ``--selection`` (the
  speedup of the selected kernels' time with every model weighing the
  same); the geomean fraction of the speed of light (memcopy time over
  kernel time, ``%SOL``) of Inductor and Helion+CuTe on those kernels;
  Helion-Triton's geomean speedup over Inductor and Helion+CuTe's over
  Helion-Triton and over the oracle, and the pinned helion.inductor code's
  over Inductor and over Helion+CuTe, each on the kernels where both count;
  and, with ``--baseline``, the earlier run's geomean on the same kernels
  (those its own report would count, records without activity samples
  included: early runs have none);
- the same per family;
- a row per kernel, with the pinned helion.inductor code's time and speedup
  over Inductor beside the ports', next to the ``--baseline`` run's
  Helion+CuTe speedup.

With ``--baseline`` it also says how many of the run's own autotunes
searched from the random seed of the baseline's autotune of the same port
(``campaign.py --seeds-from``; ``seed_pairing``) and names the others: a
cold search's pick follows its seed, so a port's before and after compare
the two trees alone only where both searched from one seed (and, since the
seed draws from the tree's search space, only where the two trees build the
same one for the port, which the seeds do not tell).

It also lists the records whose numerics gate fell back from the float64
reference to the eager one (``common.AnchoredGate``'s ``ref_fallback``), the
config each Triton kernel of Inductor's compiles ended on where the
bench records name them (``inductor_configs``; of a repeated bench, each
distinct set of picks with the number of processes that ended on it), the
Inductor compiles that are not usable in some process of a repeated bench
(that process's baseline is of the other compiles alone), the benches whose
listing timed an Inductor compile right behind a Helion port's batch
(``bench.py``'s ``carryover_risk``: that compile's reading, and the ratio
over it, can be high), and the implementations whose kernels' profiler
spans overlap (dependent launches: their ``kernel_us`` is of the kernels'
steps).

When bench records carry ``rot_us`` (``bench.py --rotate-inputs``: the cold
timer on private input sets, one per call, which hinted loads cannot keep in
L2), the ``cold_us`` section gains two aggregate rows, the geomean speedup
of Helion+CuTe over Inductor by ``rot_us`` over the kernels that have it
counted for both (with their number) and the ``cold_us`` geomean of those
same kernels, and a ``cute/ind rot`` column per kernel; a last section says
which records were timed that way, why the others were not, and that the two
speedups bracket the hint-free one only where the CuTe config has no such
hints (``ROTATION_CAVEAT``). Every other number is computed as without them.

A point's bar is the fastest of its baselines, Inductor's compiles and the
repro's oracle, in each bench process (``fastest_baseline``). Every row
holds the port's speedup over it two ways: over every baseline
(``cute_vs_best``, with the baseline that sets it, ``best_baseline``) and
over those that are correct in the general case (``cute_vs_best_general``,
``best_baseline_general``), which is the bar that decides a point's
standing (``deciding_bar``). The baselines that are not are listed in
``excluded_baselines.json`` (``common.excluded_baselines``; README, Excluded
baselines): they are timed and shown like the others, and a row names its
own with their reasons (``excluded_baselines``). The two bars are one where
a point has no such baseline or its bench did not time it. A timer
(``cold_us``, ``bb_us``) by which the run timed one marks an excluded
oracle's time with an asterisk in its table (a compile has no column of its
own), shows both speedups per kernel there (``cute/best``,
``cute/best general``) and their geomeans, the oracle's geomean without the
excluded oracles as well; the run's report lists each such baseline once
with its reason, by ``cold_us`` where that timed it and else by ``bb_us``
(Excluded baselines). The report of any other run is what it was. The
speedups over Inductor, the aggregates over them and the ``--goal`` file do
not change.

Inductor's time is the minimum of its compiles' readings, which reads
low where they are close. Where bench records hold the figure or the rounds
and kernel configs to take it from (``common.fastest_inductor``: the
compiles that ended on the same code pooled, the fastest distinct one
chosen on other rounds than it is timed on), the per-kernel table gains
Helion+CuTe's speedup over that de-biased baseline (``cute/ind de-biased``,
and ``cute/ind rot de-biased`` beside the ``rot_us`` speedup), and under
the ``cold_us`` aggregates a line gives the two geomeans over the kernels
that have both and how many of them lie more than 0.5% apart, for
``cold_us`` and for ``rot_us``. The speedups above, the aggregates and the
``--goal`` file stay over the fastest compile.

``--rebalance`` recomputes every ``cold_us`` and ``bb_us``, the baseline
run's included, from the recorded rounds by ``bench.py``'s current rule, the
mean of the forward-order and reverse-order values (``rebalance``). Records
made before that rule took the median of 5 cold rounds, a forward-order
reading, and the minimum over all bb rounds.

Example::

    python benchmarks/cute/better_benchmark/report.py artifacts/bb-new \\
        --baseline artifacts/bb-old
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import math
import operator
from pathlib import Path
import statistics
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

if TYPE_CHECKING:
    from collections.abc import Callable

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.cute.better_benchmark import common

IMPLS = (
    "inductor",
    "oracle",
    "helion_triton",
    "helion_cute",
    "inductor_helion_pretuned",
    "memcopy",
)
PORTS = {"helion_cute": "cute", "helion_triton": "triton"}
# The bars that a row holds Helion+CuTe's speedup over (``summarize``): the
# fastest baseline of each process, of every baseline and of those that are
# correct in the general case. They are no implementation with a timing of
# its own, and count wherever the port does (``ratio``).
BARS = ("best", "best_general")
# The numerics column names an implementation by its name's last part
# (cd=, max=, cute=, pretuned=, ...), but for helion.inductor compiled cold
# ("helion=" would read as a verdict on the ports) and for the ports'
# fast-math modes, whose names end alike.
NUMERICS_LABELS = {
    "inductor_helion": "cold",
    **{
        impl: impl.removeprefix("helion_").replace(common.FAST_MATH_SUFFIX, "_fm")
        for impl in common.FAST_MATH_IMPLS
    },
}
# T5's relative-position-bias backward, the selection's longest kernel under
# Inductor by far: it dominates any time-weighted total.
OUTLIERS = ["sum_sum_sum_d2c97d17f3dc"]
# How to read the rot_us speedup beside the cold_us one, said in the report
# of a run that has it (the measurements are in the README's Timers section).
ROTATION_CAVEAT = (
    "Loads with an `L2::evict_last` hint, which Inductor emits by policy and a "
    "CuTe search can pick (`l2_last`), bias both timers: `cold_us` reads a "
    "hinted kernel partly warm, `rot_us` reads it slower than the same kernel "
    "without its hints. The two speedups bracket the hint-free one only where "
    "the CuTe config has no such hints; where it has, both can lean the same "
    "way and their agreement settles nothing (README, Timers)."
)


def geomean(values: list[float]) -> float | None:
    values = [v for v in values if v and v > 0 and math.isfinite(v)]
    if not values:
        return None
    return math.exp(sum(math.log(v) for v in values) / len(values))


def fmt(value: float | None, spec: str = ".2f") -> str:
    return "-" if value is None else format(value, spec)


def usable(info: dict[str, Any], stale_ok: bool = False) -> bool:
    """Whether an implementation's timing enters the comparisons (with
    ``stale_ok``, whether it shows: a port timed on a provisional config
    shows whatever code that config generates now)."""
    return common.ran_and_passed(info) and (
        stale_ok or info.get("code_matches_autotune") is not False
    )


def verdict(info: dict[str, Any]) -> str:
    """The numerics column's entry for one implementation."""
    if info.get("numerics_pass") is False:
        return "FAIL"
    if info.get("code_matches_autotune") is False:
        return "stale"
    if info.get("source_hash_matches") is False:
        # Pinned helion.inductor code written by another helion.inductor
        # (bench.py's source_hash): it may not be the code generated now.
        return "stale?"
    return {True: "ok", None: "?"}[info.get("numerics_pass")]


def impl_time(
    record: dict[str, Any], impl: str, metric: str, stale_ok: bool = False
) -> float | None:
    """An implementation's usable timing: finite and positive (a median of
    flush-subtracted samples none of which stayed positive is infinite)."""
    info = record["impls"].get(impl) or {}
    if not usable(info, stale_ok):
        return None
    value = info.get(metric)
    if common.is_timing(value):
        return value
    return None


def tuning_regimes(autotunes: list[dict[str, Any]]) -> dict[str, Any]:
    """How the run's autotune records timed their kernels' candidates
    (``common.kernels_in_sequence``), per backend (the backends differ in
    their default regime, ``common.default_regime``): ``records`` counts a
    backend's records by the regime they name (``common.record_regime``:
    ``alone`` for one made before ``autotune.py`` named any), ``kernels``
    its kernels by how their search was timed (``unrecorded``: the kernels
    of records that say nothing per kernel). ``later_alone`` names
    (``<repro>__<shape>__<backend>.<kernel>``) the kernels of records in
    the port regime that a search timed alone although earlier kernels of
    their port run before them, with the record's reason: the exceptions
    within that regime, not the kernels of a record tuned alone as a
    whole."""
    records: dict[str, dict[str, int]] = {}
    kernels: dict[str, dict[str, int]] = {}
    later_alone: dict[str, str] = {}
    for record in autotunes:
        if record.get("provisional"):
            continue
        backend = record["backend"]
        regime = common.record_regime(record)
        by_regime = records.setdefault(backend, {})
        by_regime[regime] = by_regime.get(regime, 0) + 1
        counts = kernels.setdefault(backend, {"port": 0, "alone": 0, "unrecorded": 0})
        entries = record.get("regimes")
        if entries is None:
            counts["unrecorded"] += len(record.get("kernels", ()))
            continue
        for name, entry in entries.items():
            counts[entry["regime"]] += 1
            if regime == "port" and entry["regime"] == "alone" and entry.get("behind"):
                point = f"{record['repro']}__{record['shape']}__{backend}"
                later_alone[f"{point}.{name}"] = entry.get("reason", "")
    return {"records": records, "kernels": kernels, "later_alone": later_alone}


def tuning_regime_lines(regimes: dict[str, Any]) -> list[str]:
    """The report's section on ``tuning_regimes``; nothing for a run without
    autotune records."""
    if not regimes["records"]:
        return []
    lines = [
        "## Tuning regime",
        "",
        (
            "How the autotunes timed their candidates (`autotune.py --regime`), "
            "per backend:"
        ),
        "",
    ]
    for backend, by_regime in sorted(regimes["records"].items()):
        kernels = regimes["kernels"][backend]
        lines.append(
            f"- {backend}: "
            + ", ".join(
                f"{count} record(s) `{regime}`"
                for regime, count in sorted(by_regime.items())
            )
            + f". Kernels: {kernels['port']} tuned in their port's sequence "
            f"(the earlier kernels of the port, none for a port's only one, run "
            f"between the L2 flush and every timed call), "
            f"{kernels['alone']} tuned alone after a flush"
            + (
                f", {kernels['unrecorded']} in records that name no regime "
                "(tuned alone)"
                if kernels["unrecorded"]
                else ""
            )
            + "."
        )
    lines.append("")
    if regimes["later_alone"]:
        lines += [
            (
                "Kernels of records in the port regime that were tuned alone "
                "although earlier kernels of their port run before them:"
            ),
            "",
        ]
        lines += [
            f"- {name}: {reason}"
            for name, reason in sorted(regimes["later_alone"].items())
        ]
        lines.append("")
    return lines


def polish_status(record: dict[str, Any]) -> str:
    """What the cache-hint polish did to an autotune record (``polish.py``):
    ``polished`` (the record's kernels hold the moves it accepted),
    ``unchanged`` (it ran and accepted none), ``discarded`` (foreign GPU
    work reached it, ``polish.sampled_for_foreign_work``), ``not eligible``,
    ``error``, or ``searched`` for a record without a polish: one made
    before the step existed, with ``--no-polish``, or outside the port
    regime. Every record but a ``polished`` one holds the picks of its
    searches."""
    return record.get("polish", {}).get("status", "searched")


def cache_hint_polishes(autotunes: list[dict[str, Any]]) -> dict[str, Any]:
    """What the cache-hint polish did to the run's autotune records
    (``polish_status``), per backend: ``records`` counts them by status;
    ``polished`` names (``<repro>__<shape>__<backend>``) the ports whose
    kernels hold accepted moves, each with those moves (the move, its gains
    in the two standard readings and the swept one, and the margins they
    cleared); ``errors`` the ports whose polish ended in an error, with the
    last line of what it says; ``discarded`` the ports whose polish foreign
    GPU work reached, with why (their records hold the searches' picks and
    count as their jobs' samples say); ``output_check_failures`` the moves
    whose outputs differed from the searched picks' (a policy that changes
    a value changed more than a hint: the order of a reduction's adds, or a
    compiler defect), by port; ``move_errors`` the moves that did not build
    or could not be read, by port (a polish whose moves all fail that way
    still ends ``unchanged``: a policy of the search space that does not
    build, or a harness path that broke, shows here). Provisional records
    are left out."""
    records: dict[str, dict[str, int]] = {}
    polished: dict[str, list[dict[str, Any]]] = {}
    errors: dict[str, str] = {}
    discarded: dict[str, str] = {}
    failures: dict[str, list[str]] = {}
    move_errors: dict[str, list[str]] = {}
    for record in autotunes:
        if record.get("provisional"):
            continue
        status = polish_status(record)
        by_status = records.setdefault(record["backend"], {})
        by_status[status] = by_status.get(status, 0) + 1
        log = record.get("polish", {})
        point = f"{record['repro']}__{record['shape']}__{record['backend']}"
        if status == "polished":
            polished[point] = [
                {
                    "move": move["move"],
                    "gains": [reading["gain"] for reading in move["readings"]],
                    "margins": move["margins"],
                }
                for move in log["accepted"]
            ]
        if status == "error":
            text = (log.get("error") or log.get("reason") or "").strip()
            errors[point] = text.splitlines()[-1] if text else ""
        if status == "discarded":
            discarded[point] = log.get("reason", "")
        if log.get("output_check_failures"):
            failures[point] = [
                f"{failure['move']}: {failure['error']}"
                for failure in log["output_check_failures"]
            ]
        failed = [
            f"{move['move']}: {move['decision']}: {move.get('error', '')}"
            for stage in log.get("stages", [])
            for move in stage["moves"]
            if move.get("decision", "").startswith("error: ")
        ]
        if failed:
            move_errors[point] = failed
    return {
        "records": records,
        "polished": polished,
        "errors": errors,
        "discarded": discarded,
        "output_check_failures": failures,
        "move_errors": move_errors,
    }


def polish_activity(record: dict[str, Any]) -> tuple[str, list[str]] | None:
    """What the activity samples of a cache-hint polish say against a
    record, for the report's lists of records: ``("contaminated", the
    processes)``, ``("unsampled", [])`` for a polish made without the
    sampling or ``("uncovered", [why])``, as the record's own samples sort
    it into those lists; None when they say nothing. A polish's samples are
    of its own stretch, and they count only where it moved the record's
    kernels (``common.activity_issue``)."""
    polish = record.get("polish") or {}
    if polish.get("status") != "polished":
        return None
    if polish.get("foreign_gpu_activity") is None:
        return "unsampled", []
    processes = common.foreign_activity(polish)
    if processes:
        return "contaminated", [
            f"during its cache-hint polish: {process}" for process in processes
        ]
    if processes is None:
        issue = common.activity_coverage_issue(polish)
        return "uncovered", [f"its cache-hint polish: {issue}"]
    return None


def activity_list(
    record: dict[str, Any], include_unsampled: bool
) -> tuple[str, list[str]] | None:
    """The report's list for a record by its foreign GPU activity:
    ``("contaminated", the processes)``, ``("unsampled", [])`` for one made
    without the sampling, or ``("uncovered", [why])``; None for a record
    that stands. A record is in one list, and the lists say what
    ``common.activity_issue`` counts: the contaminated and the uncovered
    records are left out, the unsampled ones unless ``include_unsampled``.
    A record's own samples sort it; one that they leave standing, or that
    counts without samples, can fall to those of its cache-hint polish
    (``polish_activity``)."""
    found = common.foreign_activity(record)
    if record.get("contaminated") and "aggregate" in record:
        # No process of the repeated bench was clean.
        found = [*(found or []), f"all {processes(record)} bench processes"]
    elif record.get("contaminated"):
        attempts = len(record.get("contaminated_attempts", []))
        found = [*(found or []), f"the cleanest of {attempts} attempts"]
    if found:
        return "contaminated", found
    unsampled = found is None and record.get("foreign_gpu_activity") is None
    if unsampled and not include_unsampled:
        return "unsampled", []
    if found is None and not unsampled:
        return "uncovered", [common.activity_coverage_issue(record) or ""]
    polish = polish_activity(record)
    if polish is None and unsampled:
        return "unsampled", []
    return polish


def cache_hint_polish_lines(polishes: dict[str, Any]) -> list[str]:
    """The report's section on ``cache_hint_polishes``; nothing for a run
    none of whose autotune records was polished or tried."""
    tried = [
        backend
        for backend, by_status in polishes["records"].items()
        if set(by_status) != {"searched"}
    ]
    if not tried:
        return []
    lines = [
        "## Cache-hint polish",
        "",
        (
            "What the polish of cache hints on the port's own replay did to "
            "the autotune records (`polish.py`; README, How a port is tuned): "
            "a `polished` record's kernels hold the moves it accepted, every "
            "other record the picks of its searches (`searched`: no polish "
            "ran on it)."
        ),
        "",
    ]
    for backend, by_status in sorted(polishes["records"].items()):
        lines.append(
            f"- {backend}: "
            + ", ".join(
                f"{count} record(s) `{status}`"
                for status, count in sorted(by_status.items())
            )
            + "."
        )
    lines.append("")
    if polishes["polished"]:
        lines += [
            (
                "Polished ports and the moves they hold (gains over the incumbent "
                "in the two standard readings and behind the pin release):"
            ),
            "",
        ]
        for point, moves in sorted(polishes["polished"].items()):
            for move in moves:
                gains = " / ".join(f"{100 * gain:+.2f}%" for gain in move["gains"])
                lines.append(f"- {point}: {move['move']} ({gains})")
        lines.append("")
    if polishes["errors"]:
        lines += ["Polishes that ended in an error (the searches' picks stand):", ""]
        lines += [
            f"- {point}: {error}" for point, error in sorted(polishes["errors"].items())
        ]
        lines.append("")
    if polishes["discarded"]:
        lines += [
            (
                "Polishes discarded: another process computed on the GPU "
                "during them, or their activity samples do not cover them "
                "(the searches' picks stand and the records count as their "
                "jobs' samples say; `polish.py` polishes such a record again):"
            ),
            "",
        ]
        lines += [
            f"- {point}: {why}" for point, why in sorted(polishes["discarded"].items())
        ]
        lines.append("")
    if polishes["output_check_failures"]:
        lines += [
            (
                "Moves whose outputs differed from the searched picks' (rejected: "
                "the policy changed more than a hint, the order of a "
                "reduction's adds or a compiler defect):"
            ),
            "",
        ]
        for point, moves in sorted(polishes["output_check_failures"].items()):
            lines += [f"- {point}: {move}" for move in moves]
        lines.append("")
    if polishes["move_errors"]:
        lines += [
            (
                "Moves that did not build or could not be read (not tried "
                "further; a polish all of whose moves fail so ends `unchanged`):"
            ),
            "",
        ]
        for point, moves in sorted(polishes["move_errors"].items()):
            lines += [f"- {point}: {move}" for move in moves]
        lines.append("")
    return lines


def processes(record: dict[str, Any]) -> int:
    """How many bench processes a record is of: one, or those an aggregate
    record counts (``common.aggregate_bench_records``)."""
    return record["aggregate"]["processes"] if "aggregate" in record else 1


def impl_times(
    record: dict[str, Any], impl: str, metric: str, stale_ok: bool = False
) -> list[float | None]:
    """An implementation's usable timing in each process of a record
    (``impl_time``'s rule; an aggregate record's are its ``per_process``
    values).

    A port, an oracle, the pinned helion.inductor code or the memory copy
    of an aggregate record is usable in every process or in none: what one
    process does not reproduce is not the point's result, and a reading
    that is no timing in one process (``common.is_timing``) leaves it
    without one in all. An Inductor compile is the baseline, and is taken
    process by process, as that process's own record gives it: usable where
    it ran and passed in that process. One that failed in a single process
    is then missing from that process's baseline alone, and the others
    still take the fastest of them all (``summarize`` names such processes:
    ``inductor_missing``)."""
    if "aggregate" not in record:
        return [impl_time(record, impl, metric, stale_ok)]
    count = processes(record)
    info = record["impls"].get(impl) or {}
    per_process = info.get("per_process") or {}
    values = per_process.get(metric)
    if values is None:
        return [None] * count
    if impl in common.INDUCTOR_IMPLS:
        counts = [
            usable({"status": status, "numerics_pass": passed})
            for status, passed in zip(
                per_process["status"], per_process["numerics_pass"], strict=True
            )
        ]
    else:
        every = usable(info, stale_ok) and all(map(common.is_timing, values))
        counts = [every] * count
    return [
        value if counted and common.is_timing(value) else None
        for value, counted in zip(values, counts, strict=True)
    ]


def ran_in_a_process(record: dict[str, Any], impl: str) -> bool:
    """Whether an Inductor compile of a record ran and passed the gate
    (``usable``) in at least one process: the record's one, or one of an
    aggregate's, whose compiles count process by process (``impl_times``)."""
    info = record["impls"].get(impl) or {}
    if "aggregate" not in record:
        return usable(info)
    per_process = info.get("per_process")
    return per_process is not None and any(
        usable({"status": status, "numerics_pass": passed})
        for status, passed in zip(
            per_process["status"], per_process["numerics_pass"], strict=True
        )
    )


def debiased_baseline(record: dict[str, Any], metric: str) -> list[float | None]:
    """The de-biased fastest Inductor compile's time in each process of a
    record (``common.fastest_inductor``: the baseline without what choosing
    the fastest of several noisy readings takes off), None where a process
    has none. A record of one process made before ``bench.py`` stored the
    figure gets it from its rounds here; an aggregate holds each
    process's (``fastest_inductor_per_process``), and one made before has
    them once ``main`` has read its processes' records
    (``with_fastest_inductor``)."""
    if "aggregate" in record:
        per_process = record.get("fastest_inductor_per_process") or [None] * processes(
            record
        )
    else:
        held = record.get("fastest_inductor")
        per_process = [held or common.fastest_inductor(record["impls"])]
    return [((entry or {}).get(metric) or {}).get("debiased") for entry in per_process]


def with_fastest_inductor(record: dict[str, Any], path: Path) -> dict[str, Any]:
    """``record`` (read from ``path``) with each process's baseline two ways
    (``fastest_inductor_per_process``): an aggregate made before the figure
    takes it from the records of the processes it counted, which lie beside
    it, while every one of them is the record the aggregate was made of
    (the digests it holds, ``aggregate.records``). Otherwise the aggregate
    stays without the figure: a baseline of other readings than the
    headline's is not shown beside it."""
    if "aggregate" in record and "fastest_inductor_per_process" not in record:
        digests = record["aggregate"]["records"]
        per_process = []
        for name in record["aggregate"]["counted"]:
            process = path.with_name(name)
            if not process.exists():
                return record
            held = process.read_bytes()
            if hashlib.sha256(held).hexdigest() != digests.get(name):
                return record
            per_process.append(common.fastest_inductor(json.loads(held)["impls"]))
        record["fastest_inductor_per_process"] = per_process
    return record


def fastest_compiles(
    compiles: dict[str, list[float | None]],
) -> tuple[list[float | None], list[str | None]]:
    """Inductor's baseline in each process of a record, and the compile it
    is the timing of: ``compiles`` are the usable timings of each compile
    by process (``impl_times``), and the baseline is the smallest of them.
    Equal timings name the first compile in the order of ``compiles``; a
    process without a usable compile has neither."""
    names = list(compiles)
    baseline: list[float | None] = []
    fastest: list[str | None] = []
    for process in zip(*compiles.values(), strict=True):
        timed = [
            (time, place) for place, time in enumerate(process) if time is not None
        ]
        time, place = min(timed) if timed else (None, None)
        baseline.append(time)
        fastest.append(None if place is None else names[place])
    return baseline, fastest


def fastest_baseline(
    port: list[float | None], baselines: dict[str, list[float | None]]
) -> tuple[float | None, str | None]:
    """A port's speedup over the bar of ``baselines`` (their usable timings
    by process, ``impl_times``; ``port``: the port's), and the baseline that
    sets it: in each process the smallest of the baselines' timings over
    the port's, then the median of those ratios, the rule of the speedup
    over Inductor's compiles alone (``summarize``). The baseline is the
    fastest one of the median process (of an even number of processes, of
    the lower of the two in the middle), and equal timings name the first
    baseline in the order of ``baselines`` (``fastest_compiles``, which
    takes each process's). Neither unless every process has a timing of the
    port and of a baseline."""
    if not baselines:
        return None, None
    bar, fastest = fastest_compiles(baselines)
    if any(time is None for time in (*port, *bar)):
        return None, None
    ratios = [
        cast("float", b) / cast("float", t) for t, b in zip(port, bar, strict=True)
    ]
    by_ratio = sorted(range(len(ratios)), key=ratios.__getitem__)
    return statistics.median(ratios), fastest[by_ratio[(len(ratios) - 1) // 2]]


def fastest_compile_counts(names: list[str | None]) -> str:
    """The compiles that were the fastest in a record's processes, in a
    cell: the compile's name for one process or where every process agrees,
    else each with the number of processes it was the fastest in."""
    counts = collections.Counter(
        "none usable" if name is None else name for name in names
    )
    if len(counts) == 1:
        return next(iter(counts))
    return ", ".join(
        f"{name} {count}/{len(names)}" for name, count in counts.most_common()
    )


def excluded_baseline_lines(rows: dict[str, list[dict[str, Any]]]) -> list[str]:
    """The report's section on the baselines that are incorrect in the
    general case (``common.excluded_baselines``) and that the run timed by
    ``cold_us`` or by ``bb_us``, the timers whose tables mark them
    (``rows``: each timer's): each once, by ``cold_us`` where that timed it
    and else by ``bb_us``, with its class, that timer, its time, the port's
    speedup over the bar with every baseline and over the bar without the
    excluded ones, the baseline that sets each (no speedup where the port
    or a process's baselines have no timing), and its reason. Nothing for a
    run that timed none."""
    timed: dict[tuple[str, str, str], tuple[str, dict[str, Any]]] = {}
    for metric in ("cold_us", "bb_us"):
        for row in rows[metric]:
            for impl in row["excluded_us"]:
                timed.setdefault((row["repro"], row["shape"], impl), (metric, row))
    if not timed:
        return []

    def bar(row: dict[str, Any], name: str, fastest: str) -> str:
        if row[name] is None:
            return "-"
        return f"{fmt(row[name], '.3f')} ({row[fastest]})"

    lines = [
        "## Excluded baselines",
        "",
        (
            "Baselines that are incorrect in the general case "
            "(`excluded_baselines.json`; README, Excluded baselines). They are "
            "timed and shown like the others, an oracle with an asterisk at its "
            "time in the tables above, and do not set the bar that decides a "
            "point's standing: `cute/best general`, in each bench process the fastest "
            "of the other baselines (Inductor's compiles, the oracle) over the "
            "port, then the median over the processes. `cute/best` is the same "
            "over every baseline. Each line is by the timer it names, `cold_us` "
            "where that timed the baseline and else `bb_us`, each bar with the "
            "baseline that sets it:"
        ),
        "",
        (
            "| repro | shape | excluded | class | timer | its time | cute/best"
            " | cute/best general | reason |"
        ),
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (repro, shape, impl), (metric, row) in sorted(timed.items()):
        entry = row["excluded_baselines"][impl]
        reason = entry["reason"].replace("|", "\\|")
        lines.append(
            f"| {repro} | {shape} | {impl} | {entry['class']} | {metric}"
            f" | {fmt(row['excluded_us'][impl])}"
            f" | {bar(row, 'cute_vs_best', 'best_baseline')}"
            f" | {bar(row, 'cute_vs_best_general', 'best_baseline_general')}"
            f" | {reason} |"
        )
    lines.append("")
    return lines


def fastest_compile_lines(rows: dict[str, list[dict[str, Any]]]) -> list[str]:
    """The report's section on which Inductor compile each kernel's baseline
    is (``fastest_compiles``): how many processes each compile was the
    fastest in by ``cold_us``, then a row per kernel with the compile by
    ``cold_us`` and by ``bb_us`` (each timer's ratio is over its own
    fastest). Nothing for a run without a usable Inductor timing."""
    cold = sorted(rows["cold_us"], key=operator.itemgetter("repro", "shape"))
    by_bb = {(r["repro"], r["shape"]): r["fastest_compile"] for r in rows["bb_us"]}
    totals = collections.Counter(
        name for r in cold for name in r["fastest_compile"] if name is not None
    )
    if not totals:
        return []
    share = ", ".join(
        f"`{impl}` in {totals[impl]}" for impl in common.INDUCTOR_IMPLS if totals[impl]
    )
    intro = (
        "Inductor's time is that of the fastest of its compiles in each "
        "bench process (`common.INDUCTOR_IMPLS`, those the bench timed). "
        f"By `cold_us` that was {share} of the {sum(totals.values())} bench "
        "processes with a usable compile."
    )
    # The kernels that have inductor_noassert among their compiles, where a
    # bench of the run listed it.
    decided = collections.Counter(r["noassert"] for r in cold if "noassert" in r)
    if decided:
        intro += (
            f" `{common.NOASSERT_IMPL}`, the options of `inductor_max` without "
            f"Inductor's bounds checks, is one of the compiles of "
            f"{decided['kept']} kernel(s). {decided['left out']} kernel(s) "
            "whose bench listed it have no bounds check in Inductor's kernels, "
            "so it was left out there (`bench.py --noassert`; README, "
            "Inductor's bounds checks)."
        )
        if decided["failed"]:
            intro += (
                f" On {decided['failed']} kernel(s) it did not run or failed "
                "the numerics gate in every bench process (numerics column): "
                "their baseline is of the other compiles."
            )
    lines = [
        "## Fastest Inductor compile",
        "",
        intro + " Per kernel (of a repeated bench, each compile with the processes "
        "it was the fastest in):",
        "",
        "| repro | shape | fastest by cold_us | fastest by bb_us |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {r['repro']} | {r['shape']}"
        f" | {fastest_compile_counts(r['fastest_compile'])}"
        f" | {fastest_compile_counts(by_bb[r['repro'], r['shape']])} |"
        for r in cold
    ]
    lines.append("")
    return lines


def middle(values: list[float | None]) -> float | None:
    """The median over a record's processes; None unless every process has
    a value."""
    if any(value is None for value in values):
        return None
    return statistics.median(cast("list[float]", values))


def rebalance(record: dict[str, Any]) -> dict[str, Any]:
    """``record`` with each implementation's ``cold_us`` and ``bb_us``
    recomputed from its recorded rounds (``cold_runs_us``, ``bb_runs_us``)
    the way ``bench.py`` computes them now: the median, for bb the minimum,
    over each order's rounds, averaged (``common.order_balanced``; with 5
    rounds the orders are forward, reverse, forward, reverse, forward). The
    per-order values go to ``cold_order_medians_us`` and
    ``bb_order_mins_us``, as ``bench.py`` records them. An aggregate record
    holds no rounds (its processes' records do) and stays as it is."""
    if "aggregate" in record:
        return record
    for info in record["impls"].values():
        for metric, rounds, statistic, per_order in (
            ("cold_us", "cold_runs_us", statistics.median, "cold_order_medians_us"),
            ("bb_us", "bb_runs_us", min, "bb_order_mins_us"),
        ):
            if info.get(rounds):
                info[metric], info[per_order] = common.order_balanced(
                    info[rounds], statistic
                )
    return record


def timed_record_issue(
    info: dict[str, Any], config: dict[str, Any] | None
) -> str | None:
    """Why a port's timing (``info``, its entry in a bench record) is not of
    its point's current autotune record (``config``; None when the point has
    no ok one), or None when it is. ``bench.py`` records the code digests of
    the record it pinned (``common.timed_kernels_held`` says which digests
    decide; records made before name its decorators only); an
    autotune that runs after the bench (phase 2 of a run on provisional
    configs) moves that record aside while it runs and replaces it if it
    succeeds."""
    same = common.timed_kernels_held(info, config)
    if config is not None and same and not config.get("provisional"):
        return None
    if info.get("autotune_provisional"):
        return f"provisional: {info.get('autotune_reused_from')}"
    if config is None:
        return "missing: no ok autotune record"
    if config.get("provisional"):
        return f"provisional: {config.get('reused_from')}"
    return "replaced: autotuned again after the bench"


def summarize(
    record: dict[str, Any],
    metric: str,
    autotunes: dict[str, dict[str, Any]] | None = None,
    include_unsampled: bool = False,
) -> dict[str, Any]:
    """One kernel's row: its timings, speedups and %SOL, and which timings
    the aggregates count given the activity of its bench record and of its
    ports' autotune records (``autotunes``, by backend), none of a port timed
    on another record than its point's current one (``timed_record_issue``)
    and none of a port that a plain implementation name timed in its
    fast-math mode."""
    tuned = autotunes or {}
    issues: dict[str, str] = {}
    if issue := common.activity_issue(record, include_unsampled):
        issues["bench"] = issue
    # A port timed on another record shows whatever code that record's
    # configs generate now.
    elsewhere = set()
    for impl, backend in PORTS.items():
        info = record["impls"].get(impl) or {}
        if info.get("status") != "ok":
            continue
        if info.get("fast_math"):
            # ``bench.py`` built the port under Helion's fast_math setting
            # (HELION_FAST_MATH in a bench run by hand; a campaign's jobs
            # clear it): a timing of the port's fast-math mode under the
            # default mode's name. It shows and does not count: a number of
            # one mode is never a number of the other (PORTING.md, "Counts
            # and statistics").
            issues[f"{backend} mode"] = (
                "fast_math: timed with Helion's fast_math setting on, which "
                "is not the port's default mode"
            )
        config = tuned.get(backend)
        if issue := timed_record_issue(info, config):
            issues[f"{backend} autotune"] = issue
            elsewhere.add(impl)
        elif config is not None and (
            issue := common.activity_issue(config, include_unsampled)
        ):
            issues[f"{backend} autotune"] = issue
    # Each implementation's timing in each process of the record (one, or
    # those of an aggregate); Inductor's is the fastest of its compiles
    # (default, coordinate descent, max-autotune and, where the bench
    # listed it, max-autotune without the bounds checks) in that process,
    # of those that are usable there.
    compiles = {
        impl: impl_times(record, impl, metric) for impl in common.INDUCTOR_IMPLS
    }
    baseline, fastest = fastest_compiles(compiles)
    times: dict[str, list[float | None]] = {
        "inductor": baseline,
        # The same baseline without the bias of choosing the fastest of
        # noisy readings; beside the headline, which stays the minimum.
        "inductor_debiased": debiased_baseline(record, metric),
        "oracle": impl_times(record, "oracle", metric),
        **{impl: impl_times(record, impl, metric, impl in elsewhere) for impl in PORTS},
        # The pinned helion.inductor code (inductor_pretuned/), which pins its
        # own configs: no autotune record of the run's applies to it.
        "inductor_helion_pretuned": impl_times(
            record, "inductor_helion_pretuned", metric
        ),
        "memcopy": impl_times(record, "memcopy", metric),
    }
    row: dict[str, Any] = {
        "repro": record["repro"],
        "shape": record["shape"],
        "family": common.family(record["repro"]),
        "total_bytes": record.get("total_bytes"),
        **{impl: middle(values) for impl, values in times.items()},
        "processes": processes(record),
        # Which compile that baseline is, in each process.
        "fastest_compile": fastest,
    }
    # Where the bench's listing named inductor_noassert: whether the record
    # holds that compile and a baseline can take it ("kept": it ran and
    # passed the gate in at least one process), holds it without that
    # ("failed": an error, as for a kernel that came back with its checks,
    # or a failed gate, in every process), or the bench left it out because
    # no Inductor kernel of the point holds a bounds check (bench.py's
    # noassert). A record whose listing did not name it says nothing.
    if common.NOASSERT_IMPL in record["impls"]:
        ran = ran_in_a_process(record, common.NOASSERT_IMPL)
        row["noassert"] = "kept" if ran else "failed"
    elif record.get("noassert", {}).get("left_out"):
        row["noassert"] = "left out"

    def speedup(impl: str, base: str) -> tuple[float | None, list[float]]:
        """``base`` time over ``impl`` time: the ratio in each process, and
        the median of those (the gate's rule; one process's ratio for a
        plain record). None unless both are timed in every process."""
        if row[impl] is None or row[base] is None:
            return None, []
        ratios = [
            cast("float", b) / cast("float", t)
            for t, b in zip(times[impl], times[base], strict=True)
        ]
        return statistics.median(ratios), ratios

    # ratio() reads these: (implementation, base) -> speedup.
    row["speedups"] = {}
    for key, impl, base in (
        ("cute_vs_inductor", "helion_cute", "inductor"),
        ("cute_vs_inductor_debiased", "helion_cute", "inductor_debiased"),
        ("cute_vs_oracle", "helion_cute", "oracle"),
        ("cute_vs_helion_triton", "helion_cute", "helion_triton"),
        ("triton_vs_inductor", "helion_triton", "inductor"),
        ("helion_inductor_vs_inductor", "inductor_helion_pretuned", "inductor"),
        ("helion_inductor_vs_cute", "inductor_helion_pretuned", "helion_cute"),
    ):
        row[key], per_process = speedup(impl, base)
        row["speedups"].setdefault(impl, {})[base] = row[key]
        if key == "cute_vs_inductor" and len(per_process) > 1:
            row["cute_vs_inductor_per_process"] = per_process
    # The bar: the fastest baseline of each process, one of Inductor's
    # compiles or the repro's oracle, and the port's speedup over it
    # (fastest_baseline). The baselines of the point that are incorrect in
    # the general case (common.excluded_baselines) are timed and shown like
    # the others; the bar that decides the point's standing is the one
    # without them. A point that has none, or whose bench did not time
    # them, has one bar.
    excluded = common.excluded_baselines().get((record["repro"], record["shape"]), {})
    baselines = {
        impl: compiles[impl] if impl in compiles else times[impl]
        for impl in common.BASELINE_IMPLS
    }
    general = {
        impl: values for impl, values in baselines.items() if impl not in excluded
    }
    for bar, sets_it, pool in (
        ("best", "best_baseline", baselines),
        ("best_general", "best_baseline_general", general),
    ):
        row[f"cute_vs_{bar}"], row[sets_it] = fastest_baseline(
            times["helion_cute"], pool
        )
        row["speedups"]["helion_cute"][bar] = row[f"cute_vs_{bar}"]
    row["deciding_bar"] = "cute_vs_best_general"
    row["excluded_baselines"] = dict(excluded)
    # Those of them that the record has a usable timing of, in some process
    # at least: the median over the processes (None unless in every one).
    row["excluded_us"] = {
        impl: middle(baselines[impl])
        for impl in excluded
        if any(value is not None for value in baselines[impl])
    }
    cute = row["helion_cute"]
    if cute and row["total_bytes"]:
        row["cute_gbps"] = row["total_bytes"] / cute / 1e3
    if row["inductor"] and row["total_bytes"]:
        row["inductor_gbps"] = row["total_bytes"] / row["inductor"] / 1e3
    if cute and row["memcopy"]:
        row["cute_of_sol"] = row["memcopy"] / cute
    if row["inductor"] and row["memcopy"]:
        row["inductor_of_sol"] = row["memcopy"] / row["inductor"]
    # The compiles a row names: those of the default listing, timed or not,
    # and inductor_noassert where the record holds it, so that the row of a
    # record without it is what it was before that compile existed.
    listed = [
        impl
        for impl in common.INDUCTOR_IMPLS
        if impl in common.DEFAULT_INDUCTOR_IMPLS or impl in record["impls"]
    ]
    row["numerics"] = {
        impl: verdict(record["impls"].get(impl) or {})
        for impl in common.GATED_IMPLS
        # Of the Inductor compiles those the row names (listed), and
        # helion.inductor's code only where the bench timed it: the cold
        # compile is opt-in, and a point without pinned code skips it. A
        # port's fast-math mode likewise: it is timed only when named.
        if (impl in listed or impl not in common.INDUCTOR_IMPLS)
        and (
            impl not in (*common.OPT_IN_IMPLS, *common.FAST_MATH_IMPLS)
            or (record["impls"].get(impl) or {}).get("status") not in (None, "skipped")
        )
    }
    kernels = {}
    for impl in (*listed, "helion_cute", "helion_triton"):
        info = record["impls"].get(impl) or {}
        kernels[impl] = [k["name"] for k in info.get("kernels", [])]
    row["kernels"] = kernels
    # The configs Inductor's kernels ended on (bench.py's inductor_configs):
    # a list per process.
    row["inductor_configs"] = {
        impl: picks
        for impl in common.INDUCTOR_IMPLS
        if (picks := inductor_picks(record["impls"].get(impl) or {}))
    }
    # The processes of a repeated bench in which an Inductor compile is not
    # usable, by their records: their baseline is of the other compiles alone.
    row["inductor_missing"] = {}
    if "aggregate" in record:
        names = record["aggregate"]["counted"]
        row["inductor_missing"] = {
            impl: missing
            for impl, values in compiles.items()
            if impl in record["impls"]
            and (
                missing := [
                    name
                    for name, value in zip(names, values, strict=True)
                    if value is None
                ]
            )
        }
    # Implementations whose kernels' profiler spans overlap (dependent
    # launches): their kernel_us is of the steps, not of the spans. An
    # aggregate has the two totals only of an implementation that every
    # process profiled.
    row["overlapping_spans"] = {
        impl: {"kernel_us": info["kernel_us"], "kernel_span_us": info["kernel_span_us"]}
        for impl, info in record["impls"].items()
        if info.get("kernel_spans_overlap")
        and "kernel_us" in info
        and "kernel_span_us" in info
    }
    row["foreign_gpu_processes"] = sorted(
        set(record.get("foreign_gpu_processes_before") or [])
        | set(record.get("foreign_gpu_processes_after") or [])
    )
    row["foreign_activity"] = common.foreign_activity(record)
    # The Inductor compiles that the bench timed right behind a Helion port
    # (bench.py's carryover_risk; an aggregate's are of all its processes).
    row["carryover_risk"] = list(record.get("carryover_risk") or [])
    row["issues"] = issues

    def counted(impl: str) -> bool:
        if row[impl] is None or "bench" in issues:
            return False
        return impl not in PORTS or not (
            {f"{PORTS[impl]} autotune", f"{PORTS[impl]} mode"} & set(issues)
        )

    row["counted"] = [impl for impl in IMPLS if counted(impl)]
    return row


def ratio(row: dict[str, Any], impl: str, base: str) -> float | None:
    """``base`` time over ``impl`` time, when the aggregates count both: of
    a record of several processes, the median of the ratios in each
    (``summarize``). ``base`` may be a bar of Helion+CuTe (``BARS``), which
    counts wherever the port does."""
    if impl in row["counted"] and (base in row["counted"] or base in BARS):
        return row["speedups"][impl][base]
    return None


def inductor_picks(info: dict[str, Any]) -> list[list[dict[str, Any]]]:
    """The configs that the kernels of an Inductor compile ended on, a list
    per bench process (``info``: the compile's entry in a bench record or in
    an aggregate; none for a record made before ``bench.py`` named them)."""
    if "per_process" in info:
        return [picks or [] for picks in info["per_process"]["inductor_configs"]]
    return [info["inductor_configs"]] if "inductor_configs" in info else []


def pick_text(kernels: list[dict[str, Any]]) -> str:
    """One compile's picks on a line: each kernel's block sizes, warps and
    stages (a mix-order reduction's split size is among the block sizes).
    A process that names no kernel says so: its compile failed before the
    bench read its picks, or launches no Triton kernel."""
    if not kernels:
        return "no kernel recorded"
    parts = []
    for kernel in kernels:
        launchers = kernel.get("launchers", [kernel])
        configs = " | ".join(
            " ".join(
                [
                    *(
                        f"{name}={value}"
                        for name, value in config["block_sizes"].items()
                    ),
                    f"warps={config['num_warps']}",
                    f"stages={config['num_stages']}",
                ]
            )
            for config in launchers
        )
        parts.append(f"{kernel['name']}: {configs or 'no launcher'}")
    return "; ".join(parts)


def inductor_config_lines(rows: list[dict[str, Any]]) -> list[str]:
    """The report's section on the configs Inductor's kernels ended on: per
    kernel row and compile, each distinct set of picks with the number of
    bench processes that ended on it."""
    lines = []
    for row in sorted(rows, key=operator.itemgetter("repro", "shape")):
        for impl, picks in row["inductor_configs"].items():
            counts = collections.Counter(pick_text(kernels) for kernels in picks)
            for text, count in counts.most_common():
                share = (
                    f" ({count} of {len(picks)} processes)" if len(picks) > 1 else ""
                )
                lines.append(f"- {row['repro']}[{row['shape']}] {impl}{share}: {text}")
    return lines


def aggregate(
    rows: list[dict[str, Any]],
    weights: dict[tuple[str, str], float],
    baseline: dict[tuple[str, str], float],
    rotating: dict[tuple[str, str], float] | None = None,
) -> dict[str, Any]:
    """The aggregates over ``rows`` (see the module docstring); ``weights``
    and ``baseline`` map (repro, shape) to the model share and to the
    baseline run's Helion+CuTe speedup over Inductor, ``rotating`` (None
    when no record has one) to this run's by ``rot_us``."""
    timed = [
        (row, value)
        for row in rows
        if (value := ratio(row, "helion_cute", "inductor")) is not None
    ]
    speedups = [value for _, value in timed]
    out: dict[str, Any] = {
        "kernels": len(timed),
        "at_or_above_parity": sum(1 for value in speedups if value >= 1.0),
        "cute_vs_inductor": geomean(speedups),
        "time_weighted": (
            sum(row["inductor"] for row, _ in timed)
            / sum(row["helion_cute"] for row, _ in timed)
            if timed
            else None
        ),
    }
    shares = [
        (weights[row["repro"], row["shape"]], value)
        for row, value in timed
        if (row["repro"], row["shape"]) in weights
    ]
    out["model_weighted"] = (
        sum(share for share, _ in shares)
        / sum(share / value for share, value in shares)
        if shares
        else None
    )
    out["model_weighted_kernels"] = len(shares)
    sol = [row for row, _ in timed if "memcopy" in row["counted"]]
    out["inductor_of_sol"] = geomean([r["memcopy"] / r["inductor"] for r in sol])
    out["cute_of_sol"] = geomean([r["memcopy"] / r["helion_cute"] for r in sol])
    out["sol_kernels"] = len(sol)
    for key, impl, base in (
        ("triton_vs_inductor", "helion_triton", "inductor"),
        ("cute_vs_triton", "helion_cute", "helion_triton"),
        ("cute_vs_oracle", "helion_cute", "oracle"),
        ("helion_inductor_vs_inductor", "inductor_helion_pretuned", "inductor"),
        ("helion_inductor_vs_cute", "inductor_helion_pretuned", "helion_cute"),
        # Over the fastest baseline of each process, and over the fastest
        # of those that are correct in the general case (summarize).
        ("cute_vs_best", "helion_cute", "best"),
        ("cute_vs_best_general", "helion_cute", "best_general"),
    ):
        values = [v for row in rows if (v := ratio(row, impl, base)) is not None]
        out[key] = geomean(values)
        out[f"{key}_kernels"] = len(values)
    # The oracle's geomean over the oracles that are correct in the general
    # case, and how many kernels timed a baseline that is not.
    values = [
        v
        for row in rows
        if "oracle" not in row["excluded_baselines"]
        and (v := ratio(row, "helion_cute", "oracle")) is not None
    ]
    out["cute_vs_oracle_general"] = geomean(values)
    out["cute_vs_oracle_general_kernels"] = len(values)
    out["excluded_baseline_kernels"] = sum(1 for row in rows if row["excluded_us"])
    same = [
        (baseline[row["repro"], row["shape"]], value)
        for row, value in timed
        if (row["repro"], row["shape"]) in baseline
    ]
    out["baseline"] = {
        "kernels": len(same),
        "baseline": geomean([before for before, _ in same]),
        "this_run": geomean([after for _, after in same]),
    }
    if rotating is not None:
        both = [
            (value, rotating[row["repro"], row["shape"]])
            for row, value in timed
            if (row["repro"], row["shape"]) in rotating
        ]
        out["rot_us"] = {
            "kernels": len(both),
            "cute_vs_inductor": geomean([rotated for _, rotated in both]),
            "same_kernels_by_this_timer": geomean([value for value, _ in both]),
        }
    return out


def ok_records(run_dir: Path, kind: str) -> dict[Path, dict[str, Any]]:
    """The ok records of a run's ``bench`` or ``configs`` directory."""
    found = {}
    for path in sorted((run_dir / kind).glob("*__*.json")):
        if common.is_repeat_record(path):
            # One process of a repeated bench: its point's aggregate record
            # stands for it (campaign.py --bench-repeats).
            continue
        record = json.loads(path.read_text())
        if record.get("status") == "ok":
            found[path] = record
    if (
        kind == "bench"
        and len(timers := set(map(common.cold_timer, found.values()))) > 1
    ):
        # (README: compare records within one cold_timer)
        raise ValueError(
            f"{run_dir}: bench records of different cold timers {sorted(timers)}"
        )
    return found


def by_point(autotunes: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Autotune records by (repro, shape), then by backend."""
    tuned: dict[tuple[str, str], dict[str, Any]] = collections.defaultdict(dict)
    for rec in autotunes:
        tuned[rec["repro"], rec["shape"]][rec["backend"]] = rec
    return tuned


def baseline_speedups(
    run_dir: Path, metric: str, rebalanced: bool = False
) -> dict[tuple[str, str], float]:
    """An earlier run's Helion+CuTe speedups over Inductor by (repro, shape),
    for the kernels its own aggregates would count (``summarize`` with its
    autotune records), except that records without activity samples count:
    early runs have none. ``rebalanced`` recomputes its timings
    (``rebalance``)."""
    tuned = by_point(list(ok_records(run_dir, "configs").values()))
    out = {}
    for record in ok_records(run_dir, "bench").values():
        if rebalanced:
            record = rebalance(record)
        point = tuned[record["repro"], record["shape"]]
        row = summarize(record, metric, point, include_unsampled=True)
        if (speedup := ratio(row, "helion_cute", "inductor")) is not None:
            out[row["repro"], row["shape"]] = speedup
    return out


def seed_pairing(run_dir: Path, baseline: Path) -> dict[str, Any]:
    """Which of the autotunes the run ``run_dir`` made searched from the
    random seed of the ``baseline`` run's autotune of the same port, as
    ``campaign.py --seeds-from`` has them do: ``paired``, by record name,
    and for the others (``unpaired``) where their seed came from (the
    record's ``seed_from``, the run ``--seeds-from`` took it from). The
    run's ok records that are no search of its own stay out: those
    ``plan_run.py`` took from earlier runs, reused or provisional
    (``reused_from``), and the copies ``campaign.py --configs-from`` made
    (``common.holds_copy``, by the run's ``common.COPIED_CONFIGS``). It goes
    by the seeds the records of the two runs name (``common.record_seed``,
    ``common.standing_seed``), so two runs that took their seeds from a
    third are paired as well, and a baseline whose port was autotuned again
    since is not."""
    manifest = run_dir / common.COPIED_CONFIGS
    copied = json.loads(manifest.read_text()) if manifest.exists() else {}
    paired: list[str] = []
    unpaired: dict[str, str] = {}
    for path, rec in ok_records(run_dir, "configs").items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if rec.get("reused_from") or common.holds_copy(copied.get(path.name), digest):
            continue
        name = path.stem
        seed = common.record_seed(rec)
        before, why = common.standing_seed(
            baseline, rec["repro"], rec["shape"], rec["backend"]
        )
        source = rec.get("seed_from")
        if seed is not None and seed == before:
            paired.append(name)
        elif source is None:
            unpaired[name] = "a seed of its own"
        elif Path(source).resolve() != baseline.resolve():
            unpaired[name] = f"a seed taken from {Path(source).name}"
        else:
            now = "another now" if before is not None else f"none now ({why})"
            unpaired[name] = f"a seed taken from {baseline.name}, which names {now}"
    return {"baseline": str(baseline), "paired": paired, "unpaired": unpaired}


def seed_pairing_lines(pairing: dict[str, Any], baseline_name: str) -> list[str]:
    """The report's paragraph on ``seed_pairing``: how many of the run's
    autotunes searched from the baseline's seeds, and where the seeds of the
    others came from (with their names where some are paired: the
    exceptions of a paired run)."""
    paired, unpaired = pairing["paired"], pairing["unpaired"]
    total = len(paired) + len(unpaired)
    if not total:
        return [
            (
                "Autotune seeds: this run made no autotune of its own (its "
                "autotune records are other runs')."
            ),
            "",
        ]
    made = f"the {total} autotune{'' if total == 1 else 's'} this run made"
    how = (
        f"searched from the seed of {baseline_name}'s autotune of the same port "
        "(`campaign.py --seeds-from`)"
    )
    caveat = (
        "against that run also compares two random seeds, which a cold "
        "search's pick follows"
    )
    if paired:
        backends = sorted({name.rsplit("__", 1)[1] for name in (*paired, *unpaired)})
        counts = ", ".join(
            f"{backend} {sum(name.endswith(f'__{backend}') for name in paired)} of "
            f"{sum(name.endswith(f'__{backend}') for name in (*paired, *unpaired))}"
            for backend in backends
        )
        summary = (
            f"Autotune seeds: {len(paired)} of {made} {how}: {counts}. A "
            f"kernel's speedup {caveat}, where its port searched from another:"
        )
    else:
        summary = (
            f"Autotune seeds: none of {made} {how}, so each kernel's speedup "
            f"{caveat}. Their seeds:"
        )
    others: dict[str, list[str]] = collections.defaultdict(list)
    for name, why in sorted(unpaired.items()):
        others[why].append(name)
    lines = [summary, ""]
    lines += [
        f"- {why}: {len(names)}" + (f" ({', '.join(names)})" if paired else "")
        for why, names in sorted(others.items())
    ]
    if not unpaired:
        lines.append("- none")
    if paired:
        lines += [
            "",
            (
                "The same seed draws the same initial population only where both "
                "trees build the same search space for a port; generation 0 of "
                "the two runs' `logs/search/*/search.csv` shows whether they did."
            ),
        ]
    return [*lines, ""]


# From this relative difference on, a kernel's two speedups (over the
# fastest Inductor compile and over the de-biased baseline) count as apart.
DEBIASED_APART = 0.005


def debiased_lines(table: list[dict[str, Any]], rot: bool = False) -> list[str]:
    """What the report says of the de-biased baseline under a timer's
    aggregates: over the kernels that the aggregates count and that have
    both speedups, the two geomeans and how many kernels' speedups lie more
    than ``DEBIASED_APART`` apart (``rot``: of the ``rot_us`` rows, under
    the ``cold_us`` ones). Nothing for a run whose records have no rounds
    to take the figure from, nor for ``bb_us``, which has none."""
    pairs = [
        (headline, r["cute_vs_inductor_debiased"])
        for r in table
        if (headline := ratio(r, "helion_cute", "inductor")) is not None
        and r["cute_vs_inductor_debiased"] is not None
    ]
    if not pairs:
        return []
    apart = sum(abs(other / headline - 1) > DEBIASED_APART for headline, other in pairs)
    what = (
        "The same by `rot_us`"
        if rot
        else (
            "De-biased baseline (`common.fastest_inductor`: the compiles that "
            "ended on the same code pooled, the fastest distinct one chosen on "
            "other rounds than it is timed on; the headline above divides by "
            "the fastest compile's own reading, a minimum of noisy readings)"
        )
    )
    return [
        (
            f"{what}: CuTe/ind geomean "
            f"{fmt(geomean([other for _, other in pairs]), '.3f')} "
            f"over {len(pairs)} kernels, {fmt(geomean([h for h, _ in pairs]), '.3f')} "
            f"by the headline over the same; {apart} of them differ by more "
            f"than {DEBIASED_APART:.1%}."
        ),
        "",
    ]


def aggregate_lines(
    columns: dict[str, dict[str, Any]], baseline_name: str | None
) -> list[str]:
    """The aggregates table, a column per kernel set."""

    def times(value: float | None, n: int | None = None) -> str:
        text = "-" if value is None else f"{value:.3f}x"
        return text if n is None else f"{text} ({n})"

    def percent(value: float | None) -> str:
        return "-" if value is None else f"{100 * value:.0f}%"

    entries: list[tuple[str, Callable[[dict[str, Any]], str]]] = [
        ("kernels (Helion+CuTe and Inductor counted)", lambda a: str(a["kernels"])),
        ("Helion+CuTe vs Inductor, geomean", lambda a: times(a["cute_vs_inductor"])),
        ("at or above parity", lambda a: str(a["at_or_above_parity"])),
        (
            "Helion+CuTe vs Inductor, time-weighted (total Inductor / total CuTe)",
            lambda a: times(a["time_weighted"]),
        ),
        (
            "Helion+CuTe vs Inductor, model-weighted (kernels with a model share)",
            lambda a: times(a["model_weighted"], a["model_weighted_kernels"]),
        ),
        (
            "Inductor %SOL, geomean (kernels with a memcopy)",
            lambda a: f"{percent(a['inductor_of_sol'])} ({a['sol_kernels']})",
        ),
        ("Helion+CuTe %SOL, geomean", lambda a: percent(a["cute_of_sol"])),
        (
            "Helion-Triton vs Inductor, geomean (kernels)",
            lambda a: times(a["triton_vs_inductor"], a["triton_vs_inductor_kernels"]),
        ),
        (
            "Helion+CuTe vs Helion-Triton, geomean (kernels)",
            lambda a: times(a["cute_vs_triton"], a["cute_vs_triton_kernels"]),
        ),
        (
            "Helion+CuTe vs oracle, geomean (kernels)",
            lambda a: times(a["cute_vs_oracle"], a["cute_vs_oracle_kernels"]),
        ),
        (
            "pinned helion.inductor vs Inductor, geomean (kernels)",
            lambda a: times(
                a["helion_inductor_vs_inductor"],
                a["helion_inductor_vs_inductor_kernels"],
            ),
        ),
        (
            "pinned helion.inductor vs Helion+CuTe, geomean (kernels)",
            lambda a: times(
                a["helion_inductor_vs_cute"], a["helion_inductor_vs_cute_kernels"]
            ),
        ),
    ]
    if any(a["excluded_baseline_kernels"] for a in columns.values()):
        # A run that timed a baseline that is incorrect in the general case
        # (excluded_baseline_lines): the bar over Inductor and the oracle
        # both ways.
        entries += [
            (
                "kernels that timed an excluded baseline (Excluded baselines)",
                lambda a: str(a["excluded_baseline_kernels"]),
            ),
            (
                "Helion+CuTe vs the fastest baseline, geomean (kernels)",
                lambda a: times(a["cute_vs_best"], a["cute_vs_best_kernels"]),
            ),
            (
                "the same without the excluded baselines, geomean (kernels)",
                lambda a: times(
                    a["cute_vs_best_general"], a["cute_vs_best_general_kernels"]
                ),
            ),
            (
                "Helion+CuTe vs oracle without the excluded oracles, geomean (kernels)",
                lambda a: times(
                    a["cute_vs_oracle_general"], a["cute_vs_oracle_general_kernels"]
                ),
            ),
        ]
    if any("rot_us" in a for a in columns.values()):
        entries += [
            (
                "Helion+CuTe vs Inductor by rot_us, private inputs, geomean (kernels)",
                lambda a: times(
                    a["rot_us"]["cute_vs_inductor"], a["rot_us"]["kernels"]
                ),
            ),
            (
                "the same kernels by cold_us, geomean",
                lambda a: times(a["rot_us"]["same_kernels_by_this_timer"]),
            ),
        ]
    if baseline_name is not None:
        entries.append(
            (
                f"Helion+CuTe vs Inductor, {baseline_name} -> this run, same kernels",
                lambda a: (
                    f"{times(a['baseline']['baseline'])} -> "
                    f"{times(a['baseline']['this_run'], a['baseline']['kernels'])}"
                ),
            )
        )
    lines = [
        f"| | {' | '.join(columns)} |",
        f"|---|{'---|' * len(columns)}",
    ]
    for label, cell in entries:
        lines.append(f"| {label} | {' | '.join(cell(a) for a in columns.values())} |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--metric", default="cold_us", choices=("cold_us", "bb_us"))
    parser.add_argument(
        "--goal",
        type=Path,
        default=None,
        help="write a cute-hillclimb goal file (ratio = inductor / helion_cute "
        "in --metric, one variant per bench record; no ratio where the "
        "aggregates do not count both)",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        default=common.SELECTION_PATH,
        help="the selection whose model shares weigh the model-weighted speedup",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="an earlier run directory to compare each kernel's speedup with",
    )
    parser.add_argument(
        "--without",
        nargs="*",
        default=OUTLIERS,
        help="repro ids the second aggregates column leaves out",
    )
    parser.add_argument(
        "--include-unsampled",
        action="store_true",
        help="count records without activity samples in the aggregates",
    )
    parser.add_argument(
        "--rebalance",
        action="store_true",
        help="recompute cold_us and bb_us from the recorded rounds by bench.py's "
        "order-balanced rule, for runs recorded before it",
    )
    args = parser.parse_args()
    records = []
    paths = {}
    for path, record in ok_records(args.run_dir, "bench").items():
        record = with_fastest_inductor(record, path)
        records.append(rebalance(record) if args.rebalance else record)
        paths[(record["repro"], record["shape"])] = path
    autotunes = list(ok_records(args.run_dir, "configs").values())
    tuned = by_point(autotunes)
    autotune_s: dict[str, dict[str, float]] = collections.defaultdict(dict)
    for rec in autotunes:
        if not rec.get("provisional"):
            point = f"{rec['repro']}__{rec['shape']}"
            autotune_s[point][rec["backend"]] = rec["autotune_s"]
    rows = {
        metric: [
            summarize(r, metric, tuned[r["repro"], r["shape"]], args.include_unsampled)
            for r in records
        ]
        for metric in ("cold_us", "bb_us")
    }
    # rot_us, where bench.py --rotate-inputs timed it: its rows, and each
    # kernel's Helion+CuTe speedup over Inductor where both count.
    rotated = [
        r for r in records if any("rot_us" in info for info in r["impls"].values())
    ]
    rotating: dict[tuple[str, str], float] | None = None
    if rotated:
        rows["rot_us"] = [
            summarize(
                r, "rot_us", tuned[r["repro"], r["shape"]], args.include_unsampled
            )
            for r in rotated
        ]
        rotating = {
            (row["repro"], row["shape"]): value
            for row in rows["rot_us"]
            if (value := ratio(row, "helion_cute", "inductor")) is not None
        }
    weights = {}
    if args.selection.exists():
        weights = {
            (k["repro"], k["shape"]): k["model_share"]
            for k in json.loads(args.selection.read_text())["kernels"]
            if k.get("model_share")
        }
    contaminated: dict[str, dict[str, list[str]]] = {"bench": {}, "autotune": {}}
    unsampled: dict[str, list[str]] = {"bench": [], "autotune": []}
    uncovered: dict[str, dict[str, str]] = {"bench": {}, "autotune": {}}
    reused: list[str] = []
    provisional: list[str] = []
    for kind, recs in (("bench", records), ("autotune", autotunes)):
        for rec in recs:
            name = f"{rec['repro']}__{rec['shape']}"
            if kind == "autotune":
                name += f"__{rec['backend']}"
            if rec.get("provisional"):
                provisional.append(name)
                continue
            if rec.get("reused_from"):
                reused.append(name)
            listed = activity_list(rec, args.include_unsampled)
            if listed is not None and listed[0] == "contaminated":
                contaminated[kind][name] = listed[1]
            elif listed is not None and listed[0] == "unsampled":
                unsampled[kind].append(name)
            elif listed is not None:
                uncovered[kind][name] = listed[1][0]
    # The gate's reference is the eager module when its float64 run failed
    # (common.AnchoredGate): ops without float64 kernels, or anything else.
    eager_reference = {
        f"{rec['repro']}__{rec['shape']}": anchored.get(
            "ref_fallback", "no reason recorded"
        )
        for rec in records
        for info in rec["impls"].values()
        if (anchored := info.get("anchored") or {}).get("ref_precision") == "eager"
    }

    lines = [f"# better-benchmark campaign {args.run_dir.name}", ""]
    if records:
        gpu = records[0].get("gpu", {})
        ver = records[0].get("versions", {})
        # The Triton build that compiled the Inductor kernels, where the
        # records name it (bench.py's triton_backend): a baseline run's is
        # fbtriton or the Tile IR fork with its switch on.
        build = records[0].get("triton_backend")
        triton = "" if build is None else f" ({common.triton_label(build)})"
        lines += [
            (
                f"GPU: {gpu.get('name')} ({gpu.get('power_limit_w')} W cap); "
                f"torch {ver.get('torch')}, triton {ver.get('triton')}{triton}, "
                f"cutlass-dsl {ver.get('nvidia-cutlass-dsl')}, "
                f"helion {ver.get('helion_git')}"
            ),
            "",
        ]
    counts = sorted({processes(record) for record in records} - {1})
    if counts:
        lines += [
            (
                f"{sum(processes(record) > 1 for record in records)} of the "
                f"{len(records)} bench records are aggregates over "
                f"{', '.join(map(str, counts))} bench processes (`campaign.py "
                "--bench-repeats`): a timing is the median over the processes, "
                "and a speedup the median of the ratios taken in each process, "
                "Inductor being the fastest of its compiles in that process."
            ),
            "",
        ]
    if reused:
        lines += [
            f"Autotune records reused from earlier runs (plan_run.py): {len(reused)}.",
            "",
        ]
    if provisional:
        lines += [
            (
                f"Provisional autotune records: {len(provisional)}. Their ports were "
                "timed on an earlier run's configs ahead of their own autotunes "
                "(campaign.py --backends cute); their numbers show, flagged, and "
                "stay out of the aggregates."
            ),
            "",
        ]
    baseline_name = None
    pairing = None
    if args.baseline is not None:
        # (README: compare records within one cold_timer; ok_records holds
        # each run to one)
        timers = {
            common.cold_timer(record)
            for run in (args.run_dir, args.baseline)
            for record in ok_records(run, "bench").values()
        }
        if len(timers) > 1:
            raise SystemExit(
                f"--baseline {args.baseline} and {args.run_dir} timed cold_us "
                f"with different cold timers {sorted(timers)}"
            )
        baseline_name = args.baseline.name
        pairing = seed_pairing(args.run_dir, args.baseline)
        lines += seed_pairing_lines(pairing, baseline_name)
    aggregates: dict[str, dict[str, Any]] = {}
    families: dict[str, dict[str, dict[str, Any]]] = {}
    for metric in ("cold_us", "bb_us"):
        table = rows[metric]
        baseline = (
            {}
            if args.baseline is None
            else baseline_speedups(args.baseline, metric, args.rebalance)
        )
        without = [r for r in table if r["repro"] not in args.without]
        # rot_us cross-checks the cold timer.
        check = rotating if metric == "cold_us" else None
        columns = {"all kernels": aggregate(table, weights, baseline, check)}
        if len(without) < len(table):
            columns[f"without {', '.join(args.without)}"] = aggregate(
                without, weights, baseline, check
            )
        aggregates[metric] = columns
        members: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in table:
            members[r["family"]].append(r)
        families[metric] = {
            name: aggregate(group, weights, baseline, check)
            for name, group in members.items()
        }
        lines += [f"## {metric}", "", *aggregate_lines(columns, baseline_name), ""]
        lines += debiased_lines(table)
        if check is not None:
            lines += debiased_lines(rows["rot_us"], rot=True)
        lines += [
            (
                "| family | kernels | CuTe/ind geomean | CuTe/ind time-weighted"
                " | ind %SOL | CuTe %SOL | Triton/ind geomean (kernels) |"
            ),
            "|---|---|---|---|---|---|---|",
        ]
        for name, agg in sorted(
            families[metric].items(), key=lambda kv: (-kv[1]["kernels"], kv[0])
        ):
            lines.append(
                f"| {name} | {agg['kernels']} | {fmt(agg['cute_vs_inductor'], '.3f')}"
                f" | {fmt(agg['time_weighted'], '.3f')}"
                f" | {fmt(100 * agg['inductor_of_sol'] if agg['inductor_of_sol'] else None, '.0f')}"
                f" | {fmt(100 * agg['cute_of_sol'] if agg['cute_of_sol'] else None, '.0f')}"
                f" | {fmt(agg['triton_vs_inductor'], '.3f')} ({agg['triton_vs_inductor_kernels']}) |"
            )
        baseline_column = f" | {baseline_name} cute/ind" if baseline_name else ""
        # Each kernel's speedup by rot_us, as timed (the aggregates count it
        # under the conditions of the cold_us one beside it).
        by_rot = (
            {(r["repro"], r["shape"]): r["cute_vs_inductor"] for r in rows["rot_us"]}
            if check is not None
            else None
        )
        rot_column = "" if by_rot is None else " | cute/ind rot"
        # ... and over rot_us's de-biased baseline, where records have it.
        by_rot_debiased = None
        if check is not None and any(
            r["cute_vs_inductor_debiased"] is not None for r in rows["rot_us"]
        ):
            by_rot_debiased = {
                (r["repro"], r["shape"]): r["cute_vs_inductor_debiased"]
                for r in rows["rot_us"]
            }
            rot_column += " | cute/ind rot de-biased"
        # The speedup's range over the processes of a repeated bench.
        repeated = any(r["processes"] > 1 for r in table)
        spread_column = " | cute/ind per process (n)" if repeated else ""
        # The speedup over the de-biased baseline, where records have it.
        debiased = any(r["cute_vs_inductor_debiased"] is not None for r in table)
        debiased_column = " | cute/ind de-biased" if debiased else ""
        # The speedup over the fastest baseline, Inductor or oracle, with
        # and without the baselines that are incorrect in the general case,
        # in a run that timed one (such an oracle's time has an asterisk).
        marked = any(r["excluded_us"] for r in table)
        bar_columns = " | cute/best | cute/best general" if marked else ""
        lines += [
            "",
            (
                "| repro | shape | MB | inductor | helion-cute | cute/ind"
                f"{debiased_column}{spread_column}{rot_column}{baseline_column}"
                " | helion-triton"
                " | triton/ind | helion.inductor | h.ind/ind | oracle"
                f"{bar_columns} | memcopy"
                " | ind %SOL | cute %SOL | numerics"
                " | left out of the aggregates |"
            ),
            f"|{'---|' * (16 + debiased + repeated + rot_column.count('|') + bool(baseline_column) + 2 * marked)}",
        ]
        for r in sorted(table, key=lambda r: r["cute_vs_inductor"] or 0):
            num = ",".join(
                f"{NUMERICS_LABELS.get(k, k.split('_')[-1])}={v}"
                for k, v in r["numerics"].items()
            )
            before = (
                f" | {fmt(baseline.get((r['repro'], r['shape'])), '.3f')}"
                if baseline_name
                else ""
            )
            left_out = "; ".join(
                f"{kind} {issue.split(':')[0]}" for kind, issue in r["issues"].items()
            )
            rot = (
                ""
                if by_rot is None
                else f" | {fmt(by_rot.get((r['repro'], r['shape'])), '.3f')}"
            )
            if by_rot_debiased is not None:
                rot += f" | {fmt(by_rot_debiased.get((r['repro'], r['shape'])), '.3f')}"
            spread = ""
            if repeated:
                ratios = r.get("cute_vs_inductor_per_process")
                spread = " | " + (
                    f"{min(ratios):.3f}..{max(ratios):.3f} ({len(ratios)})"
                    if ratios
                    else "-"
                )
            other = (
                f" | {fmt(r['cute_vs_inductor_debiased'], '.3f')}" if debiased else ""
            )
            bars = (
                f" | {fmt(r['cute_vs_best'], '.3f')}"
                f" | {fmt(r['cute_vs_best_general'], '.3f')}"
                if marked
                else ""
            )
            lines.append(
                f"| {r['repro']} | {r['shape']} | {fmt((r['total_bytes'] or 0) / 1e6, '.1f')}"
                f" | {fmt(r['inductor'])} | {fmt(r['helion_cute'])}"
                f" | {fmt(r['cute_vs_inductor'], '.3f')}{other}{spread}{rot}{before}"
                f" | {fmt(r['helion_triton'])} | {fmt(r['triton_vs_inductor'], '.3f')}"
                f" | {fmt(r['inductor_helion_pretuned'])}"
                f" | {fmt(r['helion_inductor_vs_inductor'], '.3f')}"
                f" | {fmt(r['oracle'])}{'*' if 'oracle' in r['excluded_us'] else ''}"
                f"{bars} | {fmt(r['memcopy'])}"
                f" | {fmt(100 * r['inductor_of_sol'] if r.get('inductor_of_sol') else None, '.0f')}"
                f" | {fmt(100 * r['cute_of_sol'] if r.get('cute_of_sol') else None, '.0f')}"
                f" | {num} | {left_out or '-'} |"
            )
        lines.append("")
    regimes = tuning_regimes(autotunes)
    lines += tuning_regime_lines(regimes)
    polishes = cache_hint_polishes(autotunes)
    lines += cache_hint_polish_lines(polishes)
    counted = "counted" if args.include_unsampled else "left out of the aggregates"
    lines += [
        "## Foreign GPU activity",
        "",
        (
            f"Records during which a process outside the job reached "
            f"{common.CONTAMINATION_SM_PCT}% SM utilization on its GPU, an "
            "autotune record's for at least "
            f"{common.AUTOTUNE_CONTAMINATION_SHARE:.0%} of the job and "
            f"{common.AUTOTUNE_CONTAMINATION_MIN_S:.0f} s (contaminated: left "
            "out of the aggregates; run them again):"
        ),
        "",
    ]
    for kind, found in contaminated.items():
        lines += [
            f"- {kind} {name}: {', '.join(processes)}"
            for name, processes in sorted(found.items())
        ]
    if not any(contaminated.values()):
        lines.append("- none")
    lines += ["", f"Records without activity samples ({counted}):", ""]
    lines += [f"- {kind} {name}" for kind, names in unsampled.items() for name in names]
    if not any(unsampled.values()):
        lines.append("- none")
    lines += [
        "",
        (
            "Records whose activity samples do not cover their jobs (left out "
            "of the aggregates; run them again):"
        ),
        "",
    ]
    lines += [
        f"- {kind} {name}: {why}"
        for kind, found in uncovered.items()
        for name, why in sorted(found.items())
    ]
    if not any(uncovered.values()):
        lines.append("- none")
    lines += [
        "",
        "## Numerics references",
        "",
        (
            "Bench records whose numerics gate compared with the eager module on "
            "the original inputs, its float64 reference having failed:"
        ),
        "",
    ]
    lines += [f"- {name}: {why}" for name, why in sorted(eager_reference.items())]
    if not eager_reference:
        lines.append("- none")
    lines.append("")
    # What bench.py --rotate-inputs decided for each record it ran on.
    rotation = {
        f"{rec['repro']}__{rec['shape']}": rec["rotate_inputs"]
        for rec in records
        if "rotate_inputs" in rec
    }
    if rotation:
        timed = [d for d in rotation.values() if d.get("status") == "ok"]
        sets = sorted({d["sets"] for d in timed})
        lines += [
            "## Rotating inputs (rot_us)",
            "",
            (
                f"`bench.py --rotate-inputs` timed {len(timed)} of {len(rotation)} "
                f"records on private input sets ({', '.join(map(str, sets)) or '-'} "
                "per implementation), one per call of a flushed batch; not timed:"
            ),
            "",
        ]
        # A skipped record gives its reason, a failed pass its exception.
        left = {
            name: d.get("skipped")
            or f"failed: {(d.get('error') or '?').strip().splitlines()[-1]}"
            for name, d in rotation.items()
            if d.get("status") != "ok"
        }
        lines += [f"- {name}: {why}" for name, why in sorted(left.items())]
        if not left:
            lines.append("- none")
        lines += ["", ROTATION_CAVEAT, ""]
    lines += excluded_baseline_lines(rows)
    lines += fastest_compile_lines(rows)
    picks = inductor_config_lines(rows["cold_us"])
    if picks:
        lines += [
            "## Inductor configs",
            "",
            (
                "The config that each Triton kernel of Inductor's compiles "
                "ended on in the bench (block sizes, a mix-order reduction's "
                "`RSPLIT_SIZE` among them, warps, stages). Coordinate descent "
                "tunes `inductor_cd`, `inductor_cdmk` and `inductor_max` again "
                "in every bench process, and its pick moves a reading (README, "
                "Baseline)."
                + (
                    " So it does `inductor_noassert`, the options of "
                    "`inductor_max` without Inductor's bounds checks."
                    if any(
                        common.NOASSERT_IMPL in r["inductor_configs"]
                        for r in rows["cold_us"]
                    )
                    else ""
                )
            ),
            "",
            *picks,
            "",
        ]
    missing = [
        f"- {r['repro']}[{r['shape']}] {impl}: not usable in {len(names)} of "
        f"{r['processes']} bench processes ({', '.join(names)})"
        for r in sorted(rows["cold_us"], key=operator.itemgetter("repro", "shape"))
        for impl, names in r["inductor_missing"].items()
    ]
    if missing:
        lines += [
            "## Inductor compiles missing from a process",
            "",
            (
                "A repeated bench takes Inductor process by process, as the "
                "fastest of the compiles that ran and passed in that process. "
                "Where one of them failed, that process's baseline is of the "
                "other compiles alone (as in a single bench), and its ratio "
                "can be higher than the other processes' for that reason."
            ),
            "",
            *missing,
            "",
        ]
    behind = [
        f"- {r['repro']}[{r['shape']}]: {'; '.join(r['carryover_risk'])}"
        for r in sorted(rows["cold_us"], key=operator.itemgetter("repro", "shape"))
        if r["carryover_risk"]
    ]
    if behind:
        lines += [
            "## Inductor compiles behind a Helion port",
            "",
            (
                "Benches whose listing timed an Inductor compile right behind "
                "a Helion port's batch, or first in an order that the port "
                "ends (`bench.py`'s `carryover_risk`). On some ports that "
                "compile then reads up to a microsecond a call higher, and "
                "the ratio over the fastest Inductor compile with it (README, "
                "Timers): list the oracle between the Inductor compiles and "
                "the Helion ports, and the memcopy last."
            ),
            "",
            *behind,
            "",
        ]
    overlapping = {
        f"{r['repro']}__{r['shape']} {impl}": spans
        for r in rows["cold_us"]
        for impl, spans in r["overlapping_spans"].items()
    }
    if overlapping:
        lines += [
            "## Dependent launches",
            "",
            (
                "Implementations whose kernels' profiler spans overlap (a kernel "
                "launched as a dependent launch starts its span while its "
                "predecessor runs): `kernel_us` and each kernel's `us` are of "
                "the kernels' steps, end minus the later of start and the "
                "latest earlier end; the spans add up to more."
            ),
            "",
        ]
        lines += [
            f"- {name}: steps {spans['kernel_us']:.1f} us, spans "
            f"{spans['kernel_span_us']:.1f} us"
            for name, spans in sorted(overlapping.items())
        ]
        lines.append("")
    if args.goal is not None:
        shapes = []
        for r in rows[args.metric]:
            artifact = paths[(r["repro"], r["shape"])].resolve()
            with contextlib.suppress(ValueError):
                artifact = artifact.relative_to(Path.cwd().resolve())
            shapes.append(
                {
                    "name": f"{r['repro']}[{r['shape']}]",
                    "ratio": ratio(r, "helion_cute", "inductor"),
                    "artifact": str(artifact),
                }
            )
        goal = {
            "task": "better-benchmark: Helion+CuTe vs Inductor Triton "
            f"({args.metric}, {args.run_dir.name})",
            "status": "running",
            "criteria": {"geomean_min": 1.0},
            "shapes": shapes,
        }
        args.goal.write_text(json.dumps(goal, indent=1) + "\n")
    report = {
        "rows": rows,
        "aggregates": aggregates,
        "families": families,
        "autotune_s": autotune_s,
        "reused": reused,
        "provisional": provisional,
        "tuning_regimes": regimes,
        "cache_hint_polishes": polishes,
        "contaminated": contaminated,
        "unsampled": unsampled,
        "uncovered": uncovered,
        "eager_reference": eager_reference,
    }
    if rotation:
        report["rotate_inputs"] = rotation
    if pairing is not None:
        report["seed_pairing"] = pairing
    (args.run_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (args.run_dir / "report.md").write_text("\n".join(lines) + "\n")
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
