"""
Redo the M-range tables of the dynamic-M int4 x int8 entries
(``_m_ranges_<kernel>_cuda_sm120.py``) from sweeps of their configs.

``sweep`` runs on one GPU: for both entries, every weight of their benchmark
sweep (``SHAPES``) and every M of ``MS`` (both sides of each range edge), it
times each of the twelve ``CANDIDATES`` (register-MMA configs) as the entry's
dynamic-M kernel (``dynamic_kernel``), each output checked against the exact
result first (``check_rows``), with ``triton.testing.do_bench`` (L2 flushed,
median) or, with ``--cudagraph``, under CUDA graphs (tritonbench's timer, L2
cleared), the minimum of interleaved passes, and writes the times (us) as
JSON. ``--plan`` times only the candidates it lists at each M (and records,
per weight, only the M it lists as attempted)::

    python pretuned_kernels/int4_int8_gemm_cute/m_range_sweep.py sweep rtx5090.json --cudagraph

``pick`` takes the sweeps of the GPUs that decide, of one timer (those of one
GPU merge: at the M a later file attempted, its times replace the earlier
files'). For each weight and range of M it ranks the candidates by their worst
regret over those GPUs and the range's M (time over the best candidate's at
that M), then by the geometric mean of that regret. A candidate may replace
the previous table's config (the incumbent) only if it is at most
``MAX_REGRESSION`` slower than the incumbent's config at every M; the
incumbent stays unless such a candidate's worst regret is also more than
``MARGIN`` smaller and its geometric mean no larger, and then the best-ranked
one replaces it (``pick_config``). Where the previous ranges split a range into
different configs, or the previous config has no time at one of its M, no
config can stay as it was: the best-ranked candidate within ``MAX_REGRESSION`` of the previous
configs (where they have times) takes the range. A weight takes the finer of
``EDGE_SETS`` where that lowers its worst or its geometric-mean regret at
M >= ``PREFILL_M`` on a deciding GPU by more than ``FINER_GAIN``, and skips a
layout with a range no candidate can take over within ``MAX_REGRESSION``, or
none timed at all its M, taking the other without the comparison
(``choose_ranges``).
``--reference`` sweeps (other GPUs) do not decide; each range's worst regret
on them is printed and written beside the deciding GPUs'. ``--write`` rewrites
both tables, once every GPU has attempted every M of ``MS`` for every
benchmark weight. The checked-in tables are picked on the RTX 5090, with the
RTX 5080's sweep for reference (both in ``m_range_sweeps/``); from the
repository root::

    python pretuned_kernels/int4_int8_gemm_cute/m_range_sweep.py pick \\
        pretuned_kernels/int4_int8_gemm_cute/m_range_sweeps/rtx5090.json \\
        --reference pretuned_kernels/int4_int8_gemm_cute/m_range_sweeps/rtx5080.json \\
        --write
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
from pathlib import Path
import runpy
import textwrap
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import import_path

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from types import ModuleType

# Times of one weight on one GPU: candidate -> M -> us.
Times = dict[str, dict[int, float]]
# A weight of an entry: (entry, N or F, K, group size).
Weight = tuple[str, int, int, int]
# A weight's ranges: (last M of the range or None, candidate), ascending.
Ranges = list[tuple[int | None, str]]

ENTRIES = ("int4_int8_gemm_cute", "int4_int8_gate_up_cute")
# The sweep's M: both sides of every edge of either range layout (EDGE_SETS).
MS = (
    *(5, 16, 32, 64, 65, 96, 128, 129, 192, 256, 257, 300, 301),
    *(512, 513, 768, 1024, 1025, 1536, 2048, 3000, 4096),
)
# The range layouts, by the last M of each range (None: open-ended): four
# ranges, and seven that split three of them at 128, 300 and 512.
EDGE_SETS: tuple[tuple[int | None, ...], ...] = (
    (64, 256, 1024, None),
    (64, 128, 256, 300, 512, 1024, None),
)
# A weight takes the finer layout only where it lowers the worst or the
# geometric-mean regret at M >= PREFILL_M on some deciding GPU by more than
# this factor.
PREFILL_M = 128
FINER_GAIN = 1.05
# An incumbent config stays unless a candidate's worst regret is more than
# MARGIN smaller, its geometric mean is no larger, and it is at most
# MAX_REGRESSION slower at every M.  2%: on the RTX 5090, the time ratio of two
# configs at one M moved by a median 1.5% between CUDA-graph sweeps on two days
# (16 pairs), whose GPU ran under its software power cap in 35-46% of the 1 s
# samples, so a smaller gain is noise.
MARGIN = 1.02
MAX_REGRESSION = 1.05
SWEEPS = Path(__file__).resolve().parent / "m_range_sweeps"


def _dag(
    block_sizes: list[int],
    warps: int,
    stages: int,
    release: str = "barrier",
    unroll: int = 1,
) -> dict[str, object]:
    return {
        "block_sizes": block_sizes,
        "cute_mma_dag": "warp",
        "cute_mma_dag_warps": warps,
        "cute_mma_dag_stages": stages,
        "cute_mma_dag_slot_release": release,
        "cute_mma_dag_unroll": unroll,
    }


# Named <tile>w<warps>s<stages>, "m" for mbarrier slot release, "_u2" for a
# group-loop unroll of two.
CANDIDATES: dict[str, dict[str, object]] = {
    "128x128w8s2m_u2": _dag([128, 128], 8, 2, "mbarrier", 2),
    "128x128w8s2m": _dag([128, 128], 8, 2, "mbarrier"),
    "128x64w8s2m": _dag([128, 64], 8, 2, "mbarrier"),
    "64x128w8s2m": _dag([64, 128], 8, 2, "mbarrier"),
    "64x128w8s2m_u2": _dag([64, 128], 8, 2, "mbarrier", 2),
    "64x128w4s2": _dag([64, 128], 4, 2),
    "64x64w4s2": _dag([64, 64], 4, 2),
    "64x64w4s1": _dag([64, 64], 4, 1),
    "32x128w4s2": _dag([32, 128], 4, 2),
    "32x64w4s3": _dag([32, 64], 4, 3),
    "16x128w4s2": _dag([16, 128], 4, 2),
    "16x64w4s3": _dag([16, 64], 4, 3),
}


def candidate_name(config: dict[str, object]) -> str | None:
    """The name of the candidate whose config is ``config``; None for none."""
    return next((name for name, value in CANDIDATES.items() if value == config), None)


@dataclasses.dataclass
class Measurement:
    """One weight's sweeps on one GPU: the M they attempted, each candidate's
    time (us) at the M where it ran and passed its check, and the M whose
    times come from a sweep that timed only a plan's candidates (``sweep
    --plan``)."""

    ms: set[int] = dataclasses.field(default_factory=set)
    times: Times = dataclasses.field(default_factory=dict)
    planned: set[int] = dataclasses.field(default_factory=set)


class NotPicked(ValueError):
    """A range of M for which the sweeps give no pick: no GPU attempted any
    of its M, or no candidate has a time at all of them."""


def split(
    edges: Sequence[int | None], ms: Sequence[int]
) -> list[tuple[int | None, list[int]]]:
    """The M of ``ms`` by range of ``edges``: (last M or None, those M)."""
    out: list[tuple[int | None, list[int]]] = []
    first = 0
    for last in edges:
        out.append(
            (last, [m for m in sorted(ms) if m > first and (last is None or m <= last)])
        )
        first = last if last is not None else first
    return out


def config_at(ranges: Sequence[tuple[int | None, object]], m: int) -> object:
    """The value of the range holding M among ascending ``(last M, value)``
    ranges, the last one open."""
    return next(value for last, value in ranges if last is None or m <= last)


def regret_at(times: Times, candidate: str, m: int) -> float:
    """The candidate's time at M over the best candidate's; inf where it has
    no time there (it failed, or its config is invalid for the weight)."""
    if m not in times.get(candidate, {}):
        return math.inf
    return times[candidate][m] / min(per[m] for per in times.values() if m in per)


def _votes(
    measurements: Sequence[Measurement], ms: Sequence[int]
) -> list[tuple[Times, list[int]]]:
    """Each measurement's times and the M of ``ms`` it attempted, for those
    that attempted some (a GPU that attempted none does not vote)."""
    return [
        (measurement.times, at)
        for measurement in measurements
        if (at := [m for m in ms if m in measurement.ms])
    ]


def scores(
    measurements: Sequence[Measurement],
    candidate: str | Mapping[int, str],
    ms: Sequence[int],
) -> tuple[float, float]:
    """The worst ``regret_at`` over the GPUs and the M of ``ms`` each
    attempted, and the geometric mean over the GPUs of the geometric mean over
    those M, of a candidate, or of the candidate a mapping dispatches at each
    M.  (inf, inf) where no GPU attempted any of ``ms``."""
    votes = _votes(measurements, ms)
    if not votes:
        return math.inf, math.inf

    def at(m: int) -> str:
        return candidate if isinstance(candidate, str) else candidate[m]

    worst = max(regret_at(times, at(m), m) for times, ms_at in votes for m in ms_at)
    logs = [
        sum(math.log(regret_at(times, at(m), m)) for m in ms_at) / len(ms_at)
        for times, ms_at in votes
    ]
    return worst, math.exp(sum(logs) / len(logs))


def pick_config(
    measurements: Sequence[Measurement],
    ms: Sequence[int],
    incumbent: str | Mapping[int, str] | None = None,
) -> str | None:
    """The candidate for a range measured at ``ms`` on the GPUs of
    ``measurements``: candidates ranked by their worst regret, then their
    geometric mean (``scores``), the first in ``CANDIDATES`` on a tie.

    ``incumbent`` is the config the previous table dispatches over the range,
    one or one per M of ``ms``.  A candidate may replace it only if it is at
    most ``MAX_REGRESSION`` slower than the incumbent's config at every M of
    every GPU where that config has a time.  One config with a time at every
    M stays unless such a candidate's worst regret is also more than
    ``MARGIN`` smaller than its own and its geometric mean no larger; then the
    best-ranked such candidate replaces it.  Otherwise (the previous table
    dispatches different configs inside the range, or its config has no time
    at some M) no config can stay as it was: the best-ranked candidate within
    ``MAX_REGRESSION`` takes the range, or None where none is.

    ``NotPicked`` where no GPU attempted any of ``ms``, or no candidate has a
    time at every M attempted (where every candidate failed at one M, none
    has)."""
    votes = _votes(measurements, ms)
    if not votes:
        raise NotPicked(f"no sweep measured any of M = {list(ms)}")
    score = functools.cache(lambda candidate: scores(measurements, candidate, ms))
    ranked = sorted(CANDIDATES, key=score)
    if math.isinf(score(ranked[0])[0]):
        raise NotPicked(f"no candidate has a time at every measured M of {list(ms)}")
    if incumbent is None:
        return ranked[0]
    held = dict.fromkeys(ms, incumbent) if isinstance(incumbent, str) else incumbent

    def within(candidate: str) -> bool:
        return not math.isinf(score(candidate)[0]) and all(
            times[candidate][m] <= MAX_REGRESSION * times[held[m]][m]
            for times, at in votes
            for m in at
            if m in times.get(held[m], {})
        )

    configs = {held[m] for m in ms}
    incumbent_worst, incumbent_mean = scores(measurements, held, ms)
    if len(configs) > 1 or math.isinf(incumbent_worst):
        return next((candidate for candidate in ranked if within(candidate)), None)

    def replaces(candidate: str) -> bool:
        worst, mean = score(candidate)
        return (
            worst * MARGIN < incumbent_worst
            and mean <= incumbent_mean
            and within(candidate)
        )

    return next(
        (candidate for candidate in ranked if replaces(candidate)), configs.pop()
    )


def pick_ranges(
    measurements: Sequence[Measurement],
    edges: Sequence[int | None],
    incumbent: Sequence[tuple[int | None, str]] | None = None,
) -> Ranges | None:
    """A weight's ranges in layout ``edges``, each range's candidate from
    ``pick_config`` over the M the GPUs attempted in it, with the configs
    ``incumbent`` (the previous ranges) dispatches at those M as its
    incumbent; None where a range has no candidate within ``MAX_REGRESSION``
    of them, and ``pick_config``'s ``NotPicked`` where a range has no
    candidate timed at all of its M."""
    attempted = set().union(*(measurement.ms for measurement in measurements))
    ranges: Ranges = []
    for last, ms in split(edges, sorted(attempted)):
        held = {m: str(config_at(incumbent, m)) for m in ms} if incumbent else None
        candidate = pick_config(measurements, ms, held)
        if candidate is None:
            return None
        ranges.append((last, candidate))
    return ranges


def prefill_scores(
    measurements: Sequence[Measurement], ranges: Sequence[tuple[int | None, str]]
) -> list[tuple[float, float]]:
    """For each GPU, the worst and the geometric mean of ``regret_at`` at
    M >= ``PREFILL_M`` of the configs ``ranges`` assigns."""
    out = []
    for measurement in measurements:
        regrets = [
            regret_at(measurement.times, str(config_at(ranges, m)), m)
            for m in sorted(measurement.ms)
            if m >= PREFILL_M
        ] or [1.0]
        logs = [math.log(r) for r in regrets]
        out.append((max(regrets), math.exp(sum(logs) / len(logs))))
    return out


def choose_ranges(
    measurements: Sequence[Measurement],
    incumbent: Sequence[tuple[int | None, str]] | None = None,
) -> Ranges:
    """A weight's ranges: those of the coarsest of ``EDGE_SETS``
    (``pick_ranges``), or of a finer one where it lowers the worst or the
    geometric-mean regret at M >= ``PREFILL_M`` on some GPU by more than
    ``FINER_GAIN``.  A layout is skipped where one of its ranges has no
    candidate within ``MAX_REGRESSION`` of the incumbent's configs or no
    candidate timed at all of its M (then the next feasible one is taken
    without the comparison); ``NotPicked`` where every layout is."""
    chosen: Ranges | None = None
    coarse: list[tuple[float, float]] = []
    reasons: list[str] = []
    for edges in EDGE_SETS:
        try:
            ranges = pick_ranges(measurements, edges, incumbent)
        except NotPicked as error:
            reasons.append(f"{len(edges)} ranges: {error}")
            continue
        if ranges is None:
            reasons.append(
                f"{len(edges)} ranges: a range has no candidate within the"
                " regression limit of the incumbent table"
            )
            continue
        if chosen is None:
            chosen, coarse = ranges, prefill_scores(measurements, ranges)
        elif any(
            old > FINER_GAIN * new
            for before, after in zip(
                coarse, prefill_scores(measurements, ranges), strict=True
            )
            for old, new in zip(before, after, strict=True)
        ):
            chosen = ranges
    if chosen is None:
        raise NotPicked("; ".join(reasons))
    return chosen


def load_sweeps(
    paths: Sequence[str],
) -> tuple[list[str], str, dict[Weight, dict[str, Measurement]]]:
    """The GPUs of the sweep files, in order, their timer (one for all), and
    each weight's measurement by GPU.  The files of one GPU merge: at the M a
    later file attempted for a weight (its ``ms``, or the weight's own ``ms``
    in a planned sweep), its times replace the earlier files' (a candidate
    that failed there in the later file has no time there)."""
    devices: list[str] = []
    timers: set[str] = set()
    weights: dict[Weight, dict[str, Measurement]] = {}
    for path in paths:
        data = json.loads(Path(path).read_text())
        timers.add(data.get("timer", "do_bench"))
        device = data["device"]
        if device not in devices:
            devices.append(device)
        for record in data["variants"].values():
            entry = ENTRIES[1] if record["gated"] else ENTRIES[0]
            weight = (entry, record["n"], record["k"], record.get("gs", data["gs"]))
            measurement = weights.setdefault(weight, {}).setdefault(
                device, Measurement()
            )
            attempted = record.get("ms", data["ms"])
            measurement.ms.update(attempted)
            measurement.planned -= set(attempted)
            if data.get("planned"):
                measurement.planned |= set(attempted)
            for per in measurement.times.values():
                for m in attempted:
                    per.pop(m, None)
            for candidate, per in record["dynamic"].items():
                measurement.times.setdefault(candidate, {}).update(
                    {int(m): t for m, t in per.items()}
                )
    if len(timers) != 1:
        raise ValueError(f"the sweeps mix timers: {sorted(timers)}")
    return devices, timers.pop(), weights


def _entry(name: str) -> ModuleType:
    return import_path(Path(__file__).resolve().parents[1] / name / f"{name}.py")


def benchmark_weights(name: str) -> list[tuple[int, int, int]]:
    """The weights (N or F, K, group size) of entry ``name``'s benchmark sweep,
    in its order: the weights its table lists."""
    return list(dict.fromkeys(shape[1:] for shape in _entry(name).SHAPES))


def _series(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _gpu(device: str) -> str:
    return device.removeprefix("NVIDIA ").removeprefix("GeForce ")


def render(
    name: str,
    table: dict[tuple[int, int, int], Sequence[tuple[int | None, str]]],
    devices: Sequence[str],
    timer: str,
    reference: Sequence[str] = (),
    regrets: dict[tuple[int, int, int], list[list[float]]] | None = None,
    planned: Mapping[str, bool] | None = None,
) -> str:
    """The source of entry ``name``'s M-range table: each weight's ranges and
    their candidates, picked on ``devices`` from sweeps timed by ``timer``,
    with ``reference`` GPUs' sweeps for reference; ``regrets`` gives each
    range's worst regret on each GPU (``devices`` then ``reference``);
    ``planned`` maps each GPU some of whose times come from a plan to
    whether all of them do."""
    gpus = ["the " + _gpu(device) for device in devices]
    dims = "F" if "gate_up" in name else "N"
    counts = [str(len(edges)) for edges in EDGE_SETS]
    about = (
        f"M-range configs of the dynamic-M ``{name}`` (Helion CuTe backend,"
        f" ``static_shapes=False``) on RTX 50-series (sm120), picked on"
        f" {_series(gpus)}"
        + (
            f", with {_series(['the ' + _gpu(d) for d in reference])}'s sweep"
            " kept for reference."
            if reference
            else "."
        )
    )
    method = (
        "the config of each range of M, ranges in ascending M."
        f" ``m_range_sweep.py`` timed {len(CANDIDATES)} register-MMA candidates"
        " (tile, warps, ring stages, slot release, group-loop unroll; one that"
        " fails to compile or to match the exact result gets no time)"
        f" {'under CUDA graphs' if timer == 'cudagraph' else 'with do_bench'}"
        f" at {len(MS)} values of M on each GPU"
        + "".join(
            f" (the {_gpu(device)}: {'' if every else 'at some M, '}only the"
            " candidates a plan listed, its regrets there against the best of"
            " them)"
            for device, every in (planned or {}).items()
        )
        + f" and picked each range's config"
        f" on {_series(gpus)}: candidates ranked by their worst regret over the"
        " range's M (time over the best candidate's at that M), then by its"
        " geometric mean; the earlier config stays unless a candidate's worst"
        f" regret is more than {round((MARGIN - 1) * 100)}% smaller, its"
        " geometric mean no larger, and it is at most"
        f" {round((MAX_REGRESSION - 1) * 100)}% slower at every M. Where the"
        " earlier ranges split a range into different configs, or the earlier"
        " config has no time at one of its M, the best-ranked candidate at most"
        f" {round((MAX_REGRESSION - 1) * 100)}% slower than the earlier configs"
        " (where they have times) takes it, and a layout where none does is"
        f" skipped. Where both layouts are feasible, a weight takes {counts[-1]}"
        f" ranges instead of {counts[0]} only where that lowers its worst or"
        f" geometric-mean regret over M of {PREFILL_M} and up by more than"
        f" {round((FINER_GAIN - 1) * 100)}%."
        + (
            " Each range's comment gives its worst regret on each GPU."
            if regrets
            else ""
        )
        + " An unlisted weight takes the ranges of the nearest listed one of its"
        " group size; smaller group sizes take Helion's default config"
        " (``select_m_range``)."
    )
    lines = [
        '"""',
        *textwrap.wrap(about, 79, break_on_hyphens=False),
        "",
        f"Maps a weight shape ({dims}, K, gs) to ((last M, config), ..., (None, config)):",
        *textwrap.wrap(method, 79, break_on_hyphens=False),
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "M_RANGES = {",
    ]
    labels = [_gpu(device) for device in (*devices, *reference)]
    for weight, ranges in table.items():
        lines.append(f"    {weight!r}: (")
        previous = 0
        for index, (last, pick) in enumerate(ranges):
            bound = f"M <= {last}" if last is not None else f"M > {previous}"
            previous = last if last is not None else previous
            note = ""
            if regrets:
                note = (
                    " (worst regret "
                    + ", ".join(
                        f"{regret:.2f} {label}"
                        for regret, label in zip(
                            regrets[weight][index], labels, strict=True
                        )
                    )
                    + ")"
                )
            lines += [
                f"        # {bound}: {pick}{note}",
                "        (",
                f"            {last!r},",
                "            {",
                *(
                    f"                {json.dumps(key)}: {json.dumps(value)},"
                    for key, value in CANDIDATES[pick].items()
                ),
                "            },",
                "        ),",
            ]
        lines.append("    ),")
    lines.append("}")
    return "\n".join(lines) + "\n"


def sweep(
    out: str,
    ms: Sequence[int],
    passes: int,
    reps: int,
    weights: set[str] | None,
    cudagraph: bool = False,
    plan: dict[str, dict[str, list[str]]] | None = None,
) -> None:
    """Time every candidate on this GPU at each M of ``ms`` for every weight of
    both entries' benchmark sweeps (those named ``NxK`` in ``weights``, if
    given), with ``triton.testing.do_bench`` or, with ``cudagraph``, under CUDA
    graphs (``_bench.bench_cudagraph``: tritonbench's timer, L2 cleared before
    every replay); write the times to ``out`` after each weight.  With
    ``plan`` (``{"NxK": {"M": [candidate, ...]}}``), only the weights it names
    and, at each M, only the candidates it lists there: the others get no time
    at that M, so no range holding it picks them."""
    import triton

    gemm = _entry(ENTRIES[0])
    graph_bench = (
        import_path(Path(__file__).resolve().parents[1] / "_bench.py").bench_cudagraph
        if cudagraph
        else None
    )

    def time_us(call: Callable[[], object]) -> float:
        if graph_bench is not None:
            return 1000 * graph_bench(call, rep=reps)
        return 1000 * triton.testing.do_bench(
            call, warmup=25, rep=reps, return_mode="median"
        )

    variants: dict[str, object] = {}
    result = {
        "device": torch.cuda.get_device_name(),
        "timer": "cudagraph" if cudagraph else "do_bench",
        "gs": 256,
        "ms": list(ms),
        "planned": plan is not None,
        "variants": variants,
    }
    for name in ENTRIES:
        module = _entry(name)
        fn = getattr(module, name).fn
        for n, k, group_size in benchmark_weights(name):
            if weights and f"{n}x{k}" not in weights:
                continue
            if plan is not None and f"{n}x{k}" not in plan:
                continue
            times: Times = {}
            errors: list[str] = []
            invalid: set[str] = set()
            # A plan attempts only the M where it lists candidates.
            attempted = (
                [m for m in ms if plan[f"{n}x{k}"].get(str(m))]
                if plan is not None
                else list(ms)
            )
            for m in attempted:
                args = module.make_inputs(m, n, k, group_size)
                calls = {}
                planned = (
                    set(plan[f"{n}x{k}"].get(str(m), ())) if plan is not None else None
                )
                for candidate, config in CANDIDATES.items():
                    if candidate in invalid or (
                        planned is not None and candidate not in planned
                    ):
                        continue
                    kernel = gemm.dynamic_kernel(fn, json.dumps(config, sort_keys=True))
                    try:
                        module.check_rows(kernel(*args), args, count=16)
                    except helion.exc.InvalidConfig as error:
                        invalid.add(candidate)
                        errors.append(f"{candidate} M={m}: {error}")
                        continue
                    except Exception as error:
                        # A failed compile or a wrong output: no time at this
                        # M, so no range holding it picks the candidate.
                        errors.append(
                            f"{candidate} M={m}: {type(error).__name__}: {error}"
                        )
                        continue
                    calls[candidate] = functools.partial(kernel, *args)
                # Interleaved passes, the minimum of each call's medians: a
                # clock change during one pass does not pick the config.
                for _ in range(passes):
                    for candidate, call in calls.items():
                        us = time_us(call)
                        per = times.setdefault(candidate, {})
                        per[m] = min(per.get(m, us), us)
                timed = [(per[m], c) for c, per in times.items() if m in per]
                if timed:
                    best_us, best = min(timed)
                    summary = f"{best} {best_us:.1f} us"
                else:
                    summary = "no candidate ran"
                print(f"{name} {n}x{k} M={m}: {summary}", flush=True)
                del args, calls
                torch.cuda.empty_cache()
            variants[f"{name} {n}x{k}"] = {
                "n": n,
                "k": k,
                "gs": group_size,
                "gated": name == ENTRIES[1],
                "dynamic": times,
                "errors": errors,
                **({"ms": attempted} if plan is not None else {}),
            }
            Path(out).write_text(json.dumps(result, indent=1) + "\n")


def _table_path(entry: str) -> Path:
    return (
        Path(__file__).resolve().parents[1] / entry / f"_m_ranges_{entry}_cuda_sm120.py"
    )


def incumbent_tables(paths: Sequence[str] = ()) -> dict[str, dict]:
    """Each entry's incumbent table: from ``paths`` (``_m_ranges_<entry>_*``
    files) where given for it, else the checked-in one."""
    named = {
        entry: Path(path)
        for path in paths
        for entry in ENTRIES
        if Path(path).name.startswith(f"_m_ranges_{entry}_")
    }
    # runpy rather than import_path: tables of one name from several trees.
    return {
        entry: runpy.run_path(str(named.get(entry, _table_path(entry))))["M_RANGES"]
        for entry in ENTRIES
    }


def _planned(
    measured: Sequence[tuple[str, Measurement | None]],
) -> dict[str, bool]:
    """For each GPU some of whose times among ``measured`` (the measurements
    of an entry's weights) come from a plan, whether all of them do."""
    out: dict[str, bool] = {}
    for device, measurement in measured:
        if measurement is not None and measurement.planned:
            out[device] = True
    for device, measurement in measured:
        if device in out and (
            measurement is None or measurement.planned != measurement.ms
        ):
            out[device] = False
    return out


def pick(
    paths: Sequence[str],
    write: bool,
    incumbents: Sequence[str] = (),
    reference: Sequence[str] = (),
) -> dict[str, str] | None:
    """Print each benchmark weight's ranges (``choose_ranges`` on the GPUs of
    ``paths``, the incumbent tables' configs as incumbents), each range's
    candidate and its worst regret and geometric mean, and its worst regret
    on each ``reference`` GPU (their sweeps do not decide).  Return both
    entries' table sources (``render``), or None where a weight was not picked
    from every deciding GPU's measurements at every M of ``MS``; with
    ``write``, rewrite the tables from them, refusing (SystemExit) in that
    case or where a reference GPU did not attempt every M."""
    devices, timer, weights = load_sweeps(paths)
    others: list[str] = []
    seen: dict[Weight, dict[str, Measurement]] = {}
    if reference:
        others, other_timer, seen = load_sweeps(reference)
        if other_timer != timer:
            raise ValueError(f"the reference sweeps mix timers: {timer}, {other_timer}")
    held = incumbent_tables(incumbents)
    tables: dict[str, dict[tuple[int, int, int], Ranges]] = {}
    regrets: dict[str, dict[tuple[int, int, int], list[list[float]]]] = {}
    incomplete = []
    for entry in ENTRIES:
        for n, k, group_size in benchmark_weights(entry):
            label = f"{entry} ({n}, {k}, {group_size})"
            by_device = weights.get((entry, n, k, group_size), {})
            by_other = seen.get((entry, n, k, group_size), {})
            missing = [
                device
                for device in devices
                if device not in by_device or not set(MS) <= by_device[device].ms
            ] + [
                device
                for device in others
                if device not in by_other or not set(MS) <= by_other[device].ms
            ]
            measurements = [
                by_device[device] for device in devices if device in by_device
            ]
            incumbent = [
                (last, candidate_name(config))
                for last, config in held[entry].get((n, k, group_size), ())
            ]
            attempted = sorted(set().union(*(m.ms for m in measurements)))
            try:
                ranges = choose_ranges(measurements, incumbent or None)
            except NotPicked as error:
                # Report what can be picked: each range of the coarsest layout
                # on its own.
                incomplete.append(label)
                print(f"{label}: not picked ({error})")
                for last, ms in split(EDGE_SETS[0], attempted):
                    held_at = (
                        {m: str(config_at(incumbent, m)) for m in ms}
                        if incumbent
                        else None
                    )
                    try:
                        candidate = pick_config(measurements, ms, held_at)
                    except NotPicked as reason:
                        print(f"{label} M <= {last}: not picked ({reason})")
                        continue
                    if candidate is None:
                        print(
                            f"{label} M <= {last}: not picked (no candidate within"
                            " the regression limit of the incumbent table)"
                        )
                    else:
                        worst, mean = scores(measurements, candidate, ms)
                        print(
                            f"{label} M <= {last}: {candidate}; worst regret"
                            f" {worst:.3f}, geometric mean {mean:.3f}"
                        )
                continue
            if missing:
                incomplete.append(label)
                print(f"{label}: not every M attempted on {', '.join(missing)}")
            weight = (n, k, group_size)
            tables.setdefault(entry, {})[weight] = ranges
            spans = split([last for last, _ in ranges], attempted)
            rows = regrets.setdefault(entry, {}).setdefault(weight, [])
            for (last, candidate), (_, ms) in zip(ranges, spans, strict=True):
                was = (
                    sorted({str(config_at(incumbent, m)) for m in ms})
                    if incumbent
                    else []
                )
                worst, mean = scores(measurements, candidate, ms)
                status = (
                    "kept" if was == [candidate] else f"was {'/'.join(was) or None}"
                )
                per_gpu = [scores([m], candidate, ms)[0] for m in measurements] + [
                    scores([by_other[device]], candidate, ms)[0]
                    if device in by_other
                    else math.inf
                    for device in others
                ]
                rows.append(per_gpu)
                elsewhere = "".join(
                    f"; {_gpu(device)} worst regret {regret:.3f}"
                    for device, regret in zip(
                        others, per_gpu[len(measurements) :], strict=True
                    )
                )
                print(
                    f"{label} M <= {last}: {candidate} ({status}); worst regret"
                    f" {worst:.3f}, geometric mean {mean:.3f}{elsewhere}"
                )
    if incomplete:
        if write:
            raise SystemExit(
                f"not writing the tables: {len(incomplete)} weights not picked from"
                " every GPU's measurements"
            )
        return None
    planned = {
        entry: _planned(
            [
                (device, sweeps.get((entry, *weight), {}).get(device))
                for device, sweeps in [(d, weights) for d in devices]
                + [(d, seen) for d in others]
                for weight in benchmark_weights(entry)
            ]
        )
        for entry in tables
    }
    sources = {
        entry: render(
            entry, table, devices, timer, others, regrets[entry], planned[entry]
        )
        for entry, table in tables.items()
    }
    if write:
        for entry, source in sources.items():
            _table_path(entry).write_text(source)
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    timing = commands.add_parser("sweep", help="time the candidates on this GPU")
    timing.add_argument("out")
    timing.add_argument("--ms", default=",".join(map(str, MS)))
    timing.add_argument("--passes", type=int, default=3)
    timing.add_argument("--reps", type=int, default=100)
    timing.add_argument("--weights", help="only these weights, NxK,NxK,...")
    timing.add_argument(
        "--cudagraph", action="store_true", help="time under CUDA graphs (tritonbench)"
    )
    timing.add_argument(
        "--plan",
        help='JSON {"NxK": {"M": [candidate, ...]}}: time only these weights and,'
        " at each M, these candidates",
    )
    picking = commands.add_parser("pick", help="pick each range's config")
    picking.add_argument("sweeps", nargs="+", help="the deciding GPUs' sweeps")
    picking.add_argument("--write", action="store_true")
    picking.add_argument(
        "--reference",
        nargs="*",
        default=(),
        help="other GPUs' sweeps: their regrets are reported, they do not decide",
    )
    picking.add_argument(
        "--incumbents",
        nargs="*",
        default=(),
        help="_m_ranges_<entry>_*.py tables whose configs are the incumbents"
        " (default: the checked-in ones)",
    )
    args = parser.parse_args()
    if args.command == "sweep":
        weights = set(args.weights.split(",")) if args.weights else None
        ms = [int(m) for m in args.ms.split(",")]
        sweep(
            args.out,
            ms,
            args.passes,
            args.reps,
            weights,
            args.cudagraph,
            json.loads(Path(args.plan).read_text()) if args.plan else None,
        )
    else:
        pick(args.sweeps, args.write, args.incumbents, args.reference)


if __name__ == "__main__":
    main()
