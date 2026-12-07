"""
Check and redo the T-range table of the runtime-length BF16-KV attention entry
(``_t_ranges_bf16_kv_prefill_attention_cute_cuda_sm120.py``) from sweeps of its
configs.

``sweep`` runs on one GPU: for each layer kind (``POOLS``) it times each of the
twelve ``CANDIDATES`` (the SM120 BF16-KV attention plan's knobs) as the entry's
runtime-length kernel (``dynamic_kernel``) at every T of ``TS`` and every
history of ``HISTORIES``, each output checked against the fp32 reference first
(relative error below the entry's ``TOLERANCE``), with
``triton.testing.do_bench`` (L2 flushed, median), and writes the times (ms) as
JSON; ``--kinds``, ``--candidates`` and ``--ts`` restrict it. From the entry's
directory::

    python t_range_sweep.py sweep rtx5090.json

``pick`` takes the sweeps of one or more GPUs (those of one GPU merge: where a
later file measured a candidate at a point, its result replaces the earlier
files') and, for each layer kind and range of T (``RANGES``), keeps the
checked-in table's config unless another candidate's geometric mean over the
GPUs of its regret is more than ``MARGIN`` smaller and it is no more than
``POINT_LIMIT`` slower than the checked-in config at any point on any GPU
(``pick_config``). ``--write`` rewrites the table once every GPU has measured
every candidate at every point of every range::

    python t_range_sweep.py pick t_range_sweeps/rtx5080.json t_range_sweeps/rtx5090.json --write

``t_range_sweeps/`` holds the sweeps the checked-in table is picked from: an
RTX 5080's and an RTX 5090's, one pass each.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
from pathlib import Path
import textwrap
import time
from typing import TYPE_CHECKING

import torch

from helion._testing import import_path

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

# A point of a sweep: (T, the history before the chunk; kv_end = history + T).
Point = tuple[int, int]
# Times of one layer kind on one GPU: candidate -> point -> ms.
Times = dict[str, dict[Point, float]]

ENTRY = "bf16_kv_prefill_attention_cute"
TABLE = Path(__file__).resolve().parent / f"_t_ranges_{ENTRY}_cuda_sm120.py"
# Layer kind -> (the table's pool (sliding, rows, H_kv), columns, window).
POOLS = {
    "sliding": ((True, 6143, 2), 2, 2048),
    "global": ((False, 131072, 2), 1, 0),
}
TS = (256, 320, 512, 768, 1024, 1536, 2048, 3072, 4096)
# The first chunk, and steady chunks over a partly or fully used history.
HISTORIES = {"sliding": (0, 4096), "global": (0, 8192, 65536, 126976)}
# (last T of the range or None, the T values its pick is measured at).
RANGES: tuple[tuple[int | None, tuple[int, ...]], ...] = (
    (1023, (256, 320, 512, 768)),
    (None, (1024, 1536, 2048, 3072, 4096)),
)
# A candidate replaces the checked-in config only where its geometric mean
# regret over the GPUs is more than this factor smaller, and where it is at
# most POINT_LIMIT slower than the checked-in config at every point.
MARGIN = 1.01
POINT_LIMIT = 1.05
Q_HEADS, HEAD_DIM = 32, 128


def _knobs(bn: int, newest: bool, warps: int, ctas: int, tail: int) -> dict:
    return {"bn": bn, "rev": newest, "warps": warps, "ctas": ctas, "tail": tail}


def _name(knobs: dict) -> str:
    order = "newest" if knobs["rev"] else "oldest"
    return (
        f"bn{knobs['bn']}_{order}_w{knobs['warps']}_c{knobs['ctas']}_t{knobs['tail']}"
    )


# The plan's knobs: keys per block, newest keys first, warps, CTAs per SM,
# tail split. The first candidate is the plan's defaults.
CANDIDATES: dict[str, dict] = {
    _name(knobs): knobs
    for knobs in (
        _knobs(32, True, 4, 3, 16),
        _knobs(32, True, 4, 3, 0),
        _knobs(32, True, 4, 3, 32),
        _knobs(32, True, 4, 3, 64),
        _knobs(16, True, 4, 3, 16),
        _knobs(16, True, 4, 3, 0),
        _knobs(48, True, 4, 2, 16),
        _knobs(32, False, 4, 3, 16),
        _knobs(32, True, 4, 2, 16),
        _knobs(32, True, 4, 1, 16),
        _knobs(32, True, 8, 1, 0),
        _knobs(16, True, 8, 1, 0),
    )
}


def _config(knobs: dict) -> dict[str, object]:
    return {
        "block_sizes": [64, 8],
        **{
            f"cute_bf16_kv_attn_{key}": knobs[key]
            for key in ("bn", "rev", "warps", "ctas", "tail")
        },
    }


def config(candidate: str) -> dict[str, object]:
    """The table's config of ``candidate``: its knobs, plus the block sizes of
    the lowering the plan displaces."""
    return _config(CANDIDATES[candidate])


def candidate_name(table_config: dict[str, object]) -> str | None:
    """The name of the candidate whose config is ``table_config``, or None."""
    return next((name for name in CANDIDATES if config(name) == table_config), None)


def range_points(kind: str, ts: Sequence[int]) -> list[Point]:
    """The points of a range of T of layer ``kind``: each T at each history."""
    return [(t, history) for t in ts for history in HISTORIES[kind]]


@dataclasses.dataclass
class Measurement:
    """One layer kind's sweeps on one GPU: the points where each candidate was
    measured, and its time (ms) at those where it passed its check."""

    attempted: dict[str, set[Point]] = dataclasses.field(default_factory=dict)
    times: Times = dataclasses.field(default_factory=dict)

    @property
    def points(self) -> set[Point]:
        """The points where any candidate was measured."""
        return set().union(*self.attempted.values())

    def complete(self, points: Sequence[Point]) -> bool:
        """Whether every candidate was measured at every point of ``points``."""
        return all(
            set(points) <= self.attempted.get(name, set()) for name in CANDIDATES
        )


def regret(times: Times, candidate: str, points: Sequence[Point]) -> float:
    """The geometric mean over ``points`` of the candidate's time over the best
    candidate's at each point; inf where the candidate has no time at one of
    them (its output failed the check there)."""
    logs = []
    for point in points:
        if point not in times.get(candidate, {}):
            return math.inf
        best = min(per[point] for per in times.values() if point in per)
        logs.append(math.log(times[candidate][point] / best))
    return math.exp(sum(logs) / len(logs))


def pick_config(
    measurements: Sequence[Measurement],
    points: Sequence[Point],
    incumbent: str | None = None,
) -> str:
    """The candidate with the smallest geometric mean over ``measurements``
    (one per GPU) of its regret over the points of ``points`` each measured
    (one that measured none of them does not vote); the first in
    ``CANDIDATES`` on a tie.  Where ``incumbent`` (the checked-in config) has a
    time at every point measured, it stays unless another candidate's score is
    more than ``MARGIN`` smaller than its own and that candidate is at most
    ``POINT_LIMIT`` slower than it at every point where both have a time; then
    the best-scoring such candidate replaces it.  A ValueError where no GPU
    measured any of the points, or no candidate has a time at every point
    measured."""
    votes = [
        (measurement.times, at)
        for measurement in measurements
        if (at := [point for point in points if point in measurement.points])
    ]
    if not votes:
        raise ValueError(f"no sweep measured any of the points {list(points)}")

    def score(candidate: str) -> float:
        regrets = [regret(times, candidate, at) for times, at in votes]
        return math.exp(sum(map(math.log, regrets)) / len(regrets))

    ranked = sorted(CANDIDATES, key=score)
    if math.isinf(score(ranked[0])):
        raise ValueError(
            f"no candidate has a time at every measured point of {list(points)}"
        )
    if incumbent is None or math.isinf(score(incumbent)):
        return ranked[0]

    def replaces(candidate: str) -> bool:
        return score(incumbent) > MARGIN * score(candidate) and all(
            times[candidate][point] <= POINT_LIMIT * times[incumbent][point]
            for times, at in votes
            for point in at
            if point in times[incumbent]
        )

    return next((candidate for candidate in ranked if replaces(candidate)), incumbent)


def load_sweeps(
    paths: Sequence[str],
) -> tuple[list[str], dict[str, dict[str, Measurement]]]:
    """The GPUs of the sweep files, in order, and each layer kind's
    measurement by GPU.  The files of one GPU merge: where a later file
    measured a candidate at a point, its result replaces the earlier files'
    (a candidate whose output failed its check there has no time there)."""
    devices: list[str] = []
    kinds: dict[str, dict[str, Measurement]] = {}
    for path in paths:
        data = json.loads(Path(path).read_text())
        device = data["device"]
        if device not in devices:
            devices.append(device)
        names = []
        for knobs in data["candidates"]:
            name = candidate_name(_config(knobs))
            if name is None:
                raise ValueError(f"{path}: {knobs} is not one of the candidates")
            names.append(name)
        for key, ms in data["times"].items():
            kind, t, history, index = key.split("|")
            name, point = names[int(index)], (int(t), int(history))
            measurement = kinds.setdefault(kind, {}).setdefault(device, Measurement())
            measurement.attempted.setdefault(name, set()).add(point)
            per = measurement.times.setdefault(name, {})
            if ms is None:
                per.pop(point, None)
            else:
                per[point] = ms
    return devices, kinds


def _entry() -> ModuleType:
    return import_path(Path(__file__).resolve().parent / f"{ENTRY}.py")


def _bound(last: int | None) -> str:
    return f"T <= {last}" if last is not None else f"T > {RANGES[-2][0]}"


def _series(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _gpu(device: str) -> str:
    return "the " + device.removeprefix("NVIDIA ").removeprefix("GeForce ")


def render(
    table: dict[str, Sequence[str]],
    devices: Sequence[str],
    regrets: dict[str, Sequence[Sequence[float]]],
) -> str:
    """The source of the T-range table: for each layer kind, the candidate of
    each range of ``RANGES``, with its regret on each of ``devices``."""
    gpus = [_gpu(device) for device in devices]
    first = [str(t) for t in RANGES[0][1]]
    rest = [str(t) for t in RANGES[1][1]]
    sliding, global_ = HISTORIES["sliding"], HISTORIES["global"]
    about = (
        f"T-range configs of the runtime-length ``{ENTRY}`` (Helion CuTe backend,"
        " ``static_shapes=False``: the query length T a runtime size) on RTX"
        f" 50-series (sm120), checked across {_series(gpus)}."
    )
    method = (
        "the config of each range of T, ranges in ascending T. The block sizes are"
        " ignored while the plan is taken: they size the lowering it displaces."
        f" Each config is one of {len(CANDIDATES)} sets of the SM120 BF16-KV attention plan's"
        " knobs (keys per block, newest keys first, warps, CTAs per SM, tail"
        " split). A config's regret on a GPU is its time over the best candidate's"
        " at each point of the range, geometric mean over the points: T ="
        f" {_series(first)} (the first range) and {_series(rest)} (the second),"
        " each at several histories, a sliding layer at kv_end ="
        f" {_series(['T'] + [f'{h} + T' for h in sliding[1:]])} over a"
        f" {POOLS['sliding'][0][1]}-row two-column ring (window"
        f" {POOLS['sliding'][2]}), a global layer at kv_end ="
        f" {_series(['T'] + [f'{h} + T' for h in global_[1:]])} over a"
        f" {POOLS['global'][0][1]}-row one-column flat history (the BF16 scratch a"
        " q4_gs32_zpf16 layer decodes into). A range keeps its config unless"
        " another's geometric mean regret over the GPUs is more than"
        f" {round((MARGIN - 1) * 100)}% smaller and it is at most"
        f" {round((POINT_LIMIT - 1) * 100)}% slower at every point on every GPU."
        f" ``t_range_sweep.py`` measures and picks them from the sweeps in"
        " ``t_range_sweeps/``. An unlisted pool takes the ranges of the nearest"
        " listed one of its layer kind (``nearest_t_ranges``)."
    )
    lines = [
        '"""',
        *textwrap.wrap(about, 79, break_on_hyphens=False),
        "",
        "Maps a pool (sliding, rows, H_kv) to ((last T, config), ..., (None, config)):",
        *textwrap.wrap(method, 79, break_on_hyphens=False),
        "",
        "Regret of each config on "
        + " / ".join(gpu.removeprefix("the ") for gpu in gpus)
        + ":",
    ]
    for kind, picks in table.items():
        for (last, _), pick, per in zip(RANGES, picks, regrets[kind], strict=True):
            values = " / ".join(f"{value:.3f}" for value in per)
            joint = math.exp(sum(map(math.log, per)) / len(per))
            lines.append(
                f"- {kind} {_bound(last)}: {pick}, {values} (geometric mean {joint:.3f})"
            )
    lines += [
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "T_RANGES = {",
    ]
    for kind, picks in table.items():
        lines.append(f"    {POOLS[kind][0]!r}: (")
        for (last, _), pick in zip(RANGES, picks, strict=True):
            lines += [
                f"        # {_bound(last)}: {pick}",
                "        (",
                f"            {last!r},",
                "            {",
                *(
                    f"                {json.dumps(key)}: {value!r},"
                    for key, value in config(pick).items()
                ),
                "            },",
                "        ),",
            ]
        lines.append("    ),")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _regrets(
    measurements: Sequence[Measurement], candidate: str, points: Sequence[Point]
) -> list[float]:
    """The candidate's regret on each GPU that measured some of ``points``."""
    return [
        regret(measurement.times, candidate, at)
        for measurement in measurements
        if (at := [point for point in points if point in measurement.points])
    ]


def _describe(
    measurements: Sequence[Measurement], candidate: str, points: Sequence[Point]
) -> str:
    values = _regrets(measurements, candidate, points)
    joint = math.exp(sum(map(math.log, values)) / len(values))
    per_gpu = " / ".join(f"{value:.3f}" for value in values)
    return f"{candidate} ({per_gpu}; joint {joint:.3f})"


def pick(paths: Sequence[str], write: bool) -> str | None:
    """Print each layer kind's ranges: the pick, its regret on each GPU and
    their geometric mean, and the best candidate where the checked-in config
    stays; return the table's source rendered from them, or None where a range
    was not picked from every GPU's measurements of every candidate.  With
    ``write``, rewrite the table, which needs every GPU to have measured every
    candidate at every point of every range."""
    devices, kinds = load_sweeps(paths)
    current = import_path(TABLE).T_RANGES if TABLE.exists() else {}
    table: dict[str, list[str]] = {}
    regrets: dict[str, list[list[float]]] = {}
    incomplete = []
    for kind, (pool, _, _) in POOLS.items():
        by_device = kinds.get(kind, {})
        for index, (last, ts) in enumerate(RANGES):
            points = range_points(kind, ts)
            label = f"{kind} {_bound(last)}"
            missing = [
                device
                for device in devices
                if device not in by_device or not by_device[device].complete(points)
            ]
            incumbent = (
                candidate_name(current[pool][index][1]) if pool in current else None
            )
            # In the order of devices, which render labels the regrets in.
            measurements = [
                by_device[device] for device in devices if device in by_device
            ]
            try:
                choice = pick_config(measurements, points, incumbent)
                best = pick_config(measurements, points)
            except ValueError as error:
                incomplete.append(label)
                print(f"{label}: not picked ({error})")
                continue
            if missing:
                incomplete.append(label)
            table.setdefault(kind, []).append(choice)
            regrets.setdefault(kind, []).append(_regrets(measurements, choice, points))
            note = ""
            if best != choice:
                note = f"; best {_describe(measurements, best, points)}"
            if incumbent is not None and choice != incumbent:
                note += f"; was {_describe(measurements, incumbent, points)}"
            if missing:
                note += f"; not every candidate measured at every point on {', '.join(missing)}"
            print(f"{label}: {_describe(measurements, choice, points)}{note}")
    if write and incomplete:
        raise SystemExit(
            f"not writing the table: {len(incomplete)} ranges not picked from every GPU's measurements"
        )
    if incomplete:
        return None
    source = render(table, devices, regrets)
    if write:
        TABLE.write_text(source)
    return source


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_end: int,
    window: int,
    scale: float,
) -> torch.Tensor:
    """fp32 attention of the chunk's queries over its keys (positions kv_end -
    T .. kv_end - 1), 128 query rows at a time: the reference the sweeps in
    ``t_range_sweeps/`` were checked against."""
    t = q.shape[1]
    rows, hkv = k.shape[0], k.shape[2]
    q_all = q.float().view(hkv, Q_HEADS // hkv, t, HEAD_DIM)
    out = torch.empty(hkv, Q_HEADS // hkv, t, HEAD_DIM, device=q.device)
    for r0 in range(0, t, 128):
        r1 = min(t, r0 + 128)
        pos = torch.arange(kv_end - t + r0, kv_end - t + r1, device=q.device)
        lo = 0 if window == 0 else max(0, kv_end - t + r0 - window + 1)
        keys = torch.arange(lo, kv_end - t + r1, device=q.device)
        kk = k[keys % rows, 0].float()
        vv = v[keys % rows, 0].float()
        s = torch.einsum("hgtd,nhd->hgtn", q_all[:, :, r0:r1], kk) * scale
        mask = keys[None, :] <= pos[:, None]
        if window:
            mask &= keys[None, :] > pos[:, None] - window
        s = s.masked_fill(~mask, float("-inf"))
        out[:, :, r0:r1] = torch.einsum("hgtn,nhd->hgtd", s.softmax(-1), vv)
    return out.reshape(Q_HEADS, t, HEAD_DIM)


def sweep(
    out: str, kinds: Sequence[str], candidates: Sequence[str], ts: Sequence[int]
) -> None:
    """Time ``candidates`` on this GPU at each T of ``ts`` and each history,
    for each layer kind of ``kinds``; write the times to ``out`` after each
    candidate."""
    import triton

    entry = _entry()
    scale = 1.0 / math.sqrt(HEAD_DIM)
    generator = torch.Generator(device="cuda").manual_seed(0)
    queries = {
        t: torch.randn(
            Q_HEADS, t, HEAD_DIM, device="cuda", generator=generator
        ).bfloat16()
        for t in ts
    }
    result = {
        "device": torch.cuda.get_device_name(),
        "ts": list(ts),
        "history": {kind: list(HISTORIES[kind]) for kind in kinds},
        "candidates": [CANDIDATES[name] for name in candidates],
        "times": {},
    }
    for kind in kinds:
        (_, rows, hkv), columns, window = POOLS[kind]
        k, v = (
            torch.randn(
                rows, columns, hkv, HEAD_DIM, device="cuda", generator=generator
            ).bfloat16()
            for _ in range(2)
        )
        references = {}
        for index, name in enumerate(candidates):
            kernel = entry.dynamic_kernel(json.dumps(config(name), sort_keys=True))
            start = time.time()
            for t in ts:
                for history in HISTORIES[kind]:
                    kv_end = history + t
                    info = torch.zeros(2, 4, device="cuda", dtype=torch.int32)
                    info[0] = torch.tensor([0, t, 0, kv_end])
                    args = (queries[t], k, v, info, window, scale)
                    key = f"{kind}|{t}|{history}|{index}"
                    if (t, history) not in references:
                        references[t, history] = _reference(
                            queries[t], k, v, kv_end, window, scale
                        )
                    reference = references[t, history]
                    error = (
                        (kernel(*args).float() - reference).norm() / reference.norm()
                    ).item()
                    if not error < entry.TOLERANCE:
                        print(
                            f"BAD {key} ({name}): relative error {error:.3e}",
                            flush=True,
                        )
                        result["times"][key] = None
                        continue
                    result["times"][key] = triton.testing.do_bench(
                        functools.partial(kernel, *args),
                        warmup=25,
                        rep=100,
                        return_mode="median",
                    )
            print(f"{kind} {name}: {time.time() - start:.0f} s", flush=True)
            Path(out).write_text(json.dumps(result, indent=0, sort_keys=True) + "\n")
        del k, v, references
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    timing = commands.add_parser("sweep", help="time the candidates on this GPU")
    timing.add_argument("out")
    timing.add_argument("--kinds", default=",".join(POOLS))
    timing.add_argument("--candidates", default=",".join(CANDIDATES))
    timing.add_argument("--ts", default=",".join(map(str, TS)))
    picking = commands.add_parser("pick", help="pick each range's config")
    picking.add_argument("sweeps", nargs="+")
    picking.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.command == "sweep":
        sweep(
            args.out,
            args.kinds.split(","),
            args.candidates.split(","),
            [int(t) for t in args.ts.split(",")],
        )
    else:
        pick(args.sweeps, args.write)


if __name__ == "__main__":
    main()
