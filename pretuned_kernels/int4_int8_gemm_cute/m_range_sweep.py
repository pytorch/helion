"""
Redo the M-range tables of the dynamic-M int4 x int8 entries
(``_m_ranges_<kernel>_cuda_sm120.py``) from sweeps of their configs.

``sweep`` runs on one GPU: for both entries, every weight of their benchmark
sweep (``SHAPES``) and every M of ``MS``, it times each of the twelve
``CANDIDATES`` (register-MMA configs) as the entry's dynamic-M kernel
(``dynamic_kernel``), each output checked against the exact result first
(``check_rows``), with ``triton.testing.do_bench`` (L2 flushed, median), the
minimum of interleaved passes, and writes the times (us) as JSON::

    python pretuned_kernels/int4_int8_gemm_cute/m_range_sweep.py sweep rtx5090.json

``pick`` takes one or more sweeps (those of one GPU merge: at the M a later
file attempted, its times replace the earlier files') and, for each weight and
range of M (``RANGES``), picks the candidate with the smallest geometric mean
over the GPUs of its regret (``pick_config``). ``--write`` rewrites both
tables, once every GPU has attempted every M of every range of every
benchmark weight::

    python pretuned_kernels/int4_int8_gemm_cute/m_range_sweep.py pick \\
        rtx5080.json rtx5080_small_m.json rtx5090.json --write

The checked-in tables are picked from an RTX 5080 sweep (one pass; three
passes re-measured up to M = 300) and an RTX 5090 sweep (three passes).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
from pathlib import Path
import textwrap
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import import_path

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

# Times of one weight on one GPU: candidate -> M -> us.
Times = dict[str, dict[int, float]]
# A weight of an entry: (entry, N or F, K, group size).
Weight = tuple[str, int, int, int]

ENTRIES = ("int4_int8_gemm_cute", "int4_int8_gate_up_cute")
MS = (5, 16, 32, 64, 96, 128, 192, 256, 300, 512, 768, 1024, 1536, 2048, 3000, 4096)
# (last M of the range or None, the M values its pick is measured at).
RANGES: tuple[tuple[int | None, tuple[int, ...]], ...] = (
    (64, (5, 16, 32, 64)),
    (256, (96, 128, 192, 256)),
    (1024, (300, 512, 768, 1024)),
    (None, (1536, 2048, 3000, 4096)),
)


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


def candidate_name(config: dict[str, object]) -> str:
    """The name of the candidate whose config is ``config``."""
    return next(name for name, value in CANDIDATES.items() if value == config)


@dataclasses.dataclass
class Measurement:
    """One weight's sweeps on one GPU: the M they attempted, and each
    candidate's time (us) at the M where it ran and passed its check."""

    ms: set[int] = dataclasses.field(default_factory=set)
    times: Times = dataclasses.field(default_factory=dict)


def regret(times: Times, candidate: str, ms: Sequence[int]) -> float:
    """The geometric mean over ``ms`` of the candidate's time over the best
    candidate's at each M; inf where the candidate has no time at one of them
    (it failed, or its config is invalid for the weight)."""
    logs = []
    for m in ms:
        if m not in times.get(candidate, {}):
            return math.inf
        best = min(per[m] for per in times.values() if m in per)
        logs.append(math.log(times[candidate][m] / best))
    return math.exp(sum(logs) / len(logs))


def pick_config(measurements: Sequence[Measurement], ms: Sequence[int]) -> str:
    """The candidate with the smallest geometric mean over ``measurements``
    (one per GPU) of its regret over the M of ``ms`` each attempted (one that
    attempted none of them does not vote); the first in ``CANDIDATES`` on a
    tie.  A ValueError where none attempted any of them, or no candidate has a
    time at every M attempted (where every candidate failed at one M, none
    has)."""
    votes = [
        (measurement.times, at)
        for measurement in measurements
        if (at := [m for m in ms if m in measurement.ms])
    ]
    if not votes:
        raise ValueError(f"no sweep measured any of M = {list(ms)}")

    def score(candidate: str) -> float:
        regrets = [regret(times, candidate, at) for times, at in votes]
        return math.exp(sum(map(math.log, regrets)) / len(regrets))

    choice = min(CANDIDATES, key=score)
    if math.isinf(score(choice)):
        raise ValueError(f"no candidate has a time at every measured M of {list(ms)}")
    return choice


def load_sweeps(
    paths: Sequence[str],
) -> tuple[list[str], dict[Weight, dict[str, Measurement]]]:
    """The GPUs of the sweep files, in order, and each weight's measurement
    by GPU.  The files of one GPU merge: at the M a later file attempted (its
    ``ms``), its times replace the earlier files' (a candidate that failed
    there in the later file has no time there)."""
    devices: list[str] = []
    weights: dict[Weight, dict[str, Measurement]] = {}
    for path in paths:
        data = json.loads(Path(path).read_text())
        device = data["device"]
        if device not in devices:
            devices.append(device)
        for record in data["variants"].values():
            entry = ENTRIES[1] if record["gated"] else ENTRIES[0]
            weight = (entry, record["n"], record["k"], record.get("gs", data["gs"]))
            measurement = weights.setdefault(weight, {}).setdefault(
                device, Measurement()
            )
            measurement.ms.update(data["ms"])
            for per in measurement.times.values():
                for m in data["ms"]:
                    per.pop(m, None)
            for candidate, per in record["dynamic"].items():
                measurement.times.setdefault(candidate, {}).update(
                    {int(m): t for m, t in per.items()}
                )
    return devices, weights


def _entry(name: str) -> ModuleType:
    return import_path(Path(__file__).resolve().parents[1] / name / f"{name}.py")


def benchmark_weights(name: str) -> list[tuple[int, int, int]]:
    """The weights (N or F, K, group size) of entry ``name``'s benchmark sweep,
    in its order: the weights its table lists."""
    return list(dict.fromkeys(shape[1:] for shape in _entry(name).SHAPES))


def _bound(last: int | None) -> str:
    return f"M <= {last}" if last is not None else f"M > {RANGES[-2][0]}"


def _series(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def render(
    name: str, table: dict[tuple[int, int, int], Sequence[str]], devices: Sequence[str]
) -> str:
    """The source of entry ``name``'s M-range table: for each weight, the
    candidate of each range of ``RANGES``, picked across ``devices``."""
    gpus = [
        "the " + device.removeprefix("NVIDIA ").removeprefix("GeForce ")
        for device in devices
    ]
    first = [str(m) for m in RANGES[0][1]]
    rest = [f"{ms[0]} to {ms[-1]}" for _, ms in RANGES[1:]]
    dims = "F" if "gate_up" in name else "N"
    about = (
        f"M-range configs of the dynamic-M ``{name}`` (Helion CuTe backend,"
        f" ``static_shapes=False``) on RTX 50-series (sm120), picked across"
        f" {_series(gpus)}."
    )
    method = (
        "the config of each range of M, ranges in ascending M. Each config is the"
        " register-MMA program (tile, warps, ring stages, slot release, group-loop"
        f" unroll) of {len(CANDIDATES)} candidates with the smallest geometric mean"
        " over the GPUs of its regret: its time over the best candidate's at each M"
        f" of the range, geometric mean over M = {_series(first)} (the first range),"
        f" {_series(rest)}. ``m_range_sweep.py`` measures and picks them. An"
        " unlisted weight takes the ranges of the nearest listed one of its group"
        " size; smaller group sizes take Helion's default config"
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
    for weight, picks in table.items():
        lines.append(f"    {weight!r}: (")
        for (last, _), pick in zip(RANGES, picks, strict=True):
            lines += [
                f"        # {_bound(last)}: {pick}",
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
    out: str, ms: Sequence[int], passes: int, reps: int, weights: set[str] | None
) -> None:
    """Time every candidate on this GPU at each M of ``ms`` for every weight of
    both entries' benchmark sweeps (those named ``NxK`` in ``weights``, if
    given); write the times to ``out`` after each weight."""
    import triton

    gemm = _entry(ENTRIES[0])
    variants: dict[str, object] = {}
    result = {
        "device": torch.cuda.get_device_name(),
        "gs": 256,
        "ms": list(ms),
        "variants": variants,
    }
    for name in ENTRIES:
        module = _entry(name)
        fn = getattr(module, name).fn
        for n, k, group_size in benchmark_weights(name):
            if weights and f"{n}x{k}" not in weights:
                continue
            times: Times = {}
            errors: list[str] = []
            invalid: set[str] = set()
            for m in ms:
                args = module.make_inputs(m, n, k, group_size)
                calls = {}
                for candidate, config in CANDIDATES.items():
                    if candidate in invalid:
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
                        us = 1000 * triton.testing.do_bench(
                            call, warmup=25, rep=reps, return_mode="median"
                        )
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
            }
            Path(out).write_text(json.dumps(result, indent=1))


def pick(paths: Sequence[str], write: bool) -> None:
    """Print the picks of each benchmark weight's ranges and their regret on
    each GPU that attempted the range.  With ``write``, rewrite both entries'
    tables from them, which needs every GPU to have attempted every M of every
    range of every benchmark weight, and a pick for each range."""
    devices, weights = load_sweeps(paths)
    tables: dict[str, dict[tuple[int, int, int], list[str]]] = {}
    incomplete = []
    for entry in ENTRIES:
        for n, k, group_size in benchmark_weights(entry):
            by_device = weights.get((entry, n, k, group_size), {})
            picks = tables.setdefault(entry, {}).setdefault((n, k, group_size), [])
            for last, ms in RANGES:
                label = f"{entry} ({n}, {k}, {group_size}) {_bound(last)}"
                missing = [
                    device
                    for device in devices
                    if device not in by_device or not set(ms) <= by_device[device].ms
                ]
                try:
                    choice = pick_config(list(by_device.values()), ms)
                except ValueError as error:
                    incomplete.append(label)
                    print(f"{label}: not picked ({error})")
                    continue
                if missing:
                    incomplete.append(label)
                picks.append(choice)
                regrets = " ".join(
                    f"{regret(measurement.times, choice, at):.3f}"
                    for measurement in by_device.values()
                    if (at := [m for m in ms if m in measurement.ms])
                )
                note = (
                    f"; not every M attempted on {', '.join(missing)}"
                    if missing
                    else ""
                )
                print(f"{label}: {choice} ({regrets}){note}")
    if write and incomplete:
        raise SystemExit(
            f"not writing the tables: {len(incomplete)} ranges not picked from"
            " every GPU's measurements"
        )
    if write:
        for entry, table in tables.items():
            path = Path(__file__).resolve().parents[1] / entry
            (path / f"_m_ranges_{entry}_cuda_sm120.py").write_text(
                render(entry, table, devices)
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    timing = commands.add_parser("sweep", help="time the candidates on this GPU")
    timing.add_argument("out")
    timing.add_argument("--ms", default=",".join(map(str, MS)))
    timing.add_argument("--passes", type=int, default=3)
    timing.add_argument("--reps", type=int, default=100)
    timing.add_argument("--weights", help="only these weights, NxK,NxK,...")
    picking = commands.add_parser("pick", help="pick each range's config")
    picking.add_argument("sweeps", nargs="+")
    picking.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.command == "sweep":
        weights = set(args.weights.split(",")) if args.weights else None
        ms = [int(m) for m in args.ms.split(",")]
        sweep(args.out, ms, args.passes, args.reps, weights)
    else:
        pick(args.sweeps, args.write)


if __name__ == "__main__":
    main()
