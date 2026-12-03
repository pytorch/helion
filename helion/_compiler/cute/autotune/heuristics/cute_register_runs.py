"""Seeds of a tile axis held in registers (``ConfigSpec.cute_register_run_blocks``).

A BatchNorm over the runs of a tile (``x[tile_x, tile_q, :]``: the ``Q``
images of an NCHW tensor on ``tile_q``, a persistent row of ``W`` pixels)
reaches the layout that holds every run of a row element in one thread
(``lane_loops/run_lanes.py``: the runs unrolled into the body, summed before
the row's one cross-thread combine a pass) only through a config whose
``num_threads`` slot of the axis is 1, beside a persistent row; the search
drew it at random.  On GB300 that layout at the configs the search found for
the same kernels with their runs indexed by hand (``in0[tile_x, 0, :]`` ..)
runs as fast as they did: one row per CTA on the fewest threads that give
each a chunk of the row, the chunk the widest packet of at most 16 bytes
that divides ``W`` and keeps a chunk's values of the runs within a
persistent row's lanes (196 bf16 pixels: 4 elements on 64 threads for 4 or
8 runs, 2 on 128 for 16; 49: scalars on 64 threads), the row's values in
registers across its sweeps.

The family seeds that layout, the same at half the width on twice the
threads (the hand-indexed kernels' search took 128 threads at 2 elements
for some of 4 and 8 runs too), and, for a row of scalars that one warp
covers in two lanes or fewer (49 pixels), the row on one warp with four
rows a CTA, as the unrolled masked rows' short-row seed does (their search
took two to four rows of one warp each there; on rows of packets, 196
pixels, that layout ran far slower than one row a CTA); each with the runs
on one thread, ``reduction_loops`` None and ``register`` reloads (a
BatchNorm writes its running statistics back in place between the sweeps,
past which ``auto`` reloads the row from memory), appended after every older
family.

On one thread the runs unroll into the body their hand-indexed form has,
and the tile renders that form's kernel at its configs.  The families keyed
on the hand-indexed form decline the tile, whose runs are no loads side by
side and whose axis is a second reduced block, and the hand-indexed kernels'
searches start from their seeds: the family seeds those layouts too, with
the runs on one thread (``_hand_indexed_layouts``: those of
``cute_rolled_row_loads_first``, where the kernel stores along the row, and
of ``cute_row_runs``), each with its family's reloads.  On GB300 the tile's
searches without them ended 1-6% short of the hand-indexed form's on two
of 24 BatchNorms (var_mean_42fad1ece813_33eef2b0, 16 runs of 49 pixels, and
_0556e565, 4 runs of 196), whose hand-indexed picks keep these seeds'
layouts (16 lanes' loads first over a rolled trip of 64; 64 threads of
4-element packets) and which the tile renders as the same kernel (equal
times at equal configs on H100).

Where the target searches ``cute_pdl`` (``pdl_searched``), every seed also
has a twin launched as a programmatic dependent of the kernel before it, as
the seeds of the CuTe families that seed the knob are
(``_dependent_launch``: released by the grid-aware default, its shared
memory padded to one wave's density).  A BatchNorm of a few
microseconds runs back to back with its neighbours in a graph: the early
launch overlaps the kernel before it, which the kernel's isolated timing
reads as a tie, and the final selection prefers it among ties
(``CuteBackend.finalist_preference``).  No family seeds it for the
hand-indexed form either; the hand-indexed var_mean_42fad1ece813_33eef2b0's
searched pick carries it, reached by its search and kept by that
preference among eight tied finalists, where the tile's search ended
without it (its eight tied finalists had none) and about 5% slower in graph
time, 0.032 of its 0.148 us in the kernel.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import NamedTuple

from ....._utils import next_power_of_2
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...reduction_lanes import MAX_VECTOR_ROW_LANES
from ...reduction_lanes import WARP_THREADS
from .cute import CuteRolledRowLoadsFirstHeuristic
from .cute import _dependent_launch
from .cute import _rolled_row_sweeps
from .cute import _seq_config_list
from .cute_unrolled_masked_rows import SHORT_ROW_WARPS
from .cute_unrolled_masked_rows import _packet_width
from .cute_unrolled_masked_rows import row_seed
from .cute_unrolled_masked_rows import short_row_block
from .cute_unrolled_masked_rows import sole_row

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# The values of the runs a thread holds at most: the runs times the row
# elements of its chunks, twice the lanes a persistent row holds.
RUN_REGISTER_VALUES = 2 * MAX_VECTOR_ROW_LANES
# The most threads a row's seed takes.
MAX_ROW_THREADS = 1024


class CuteRegisterRunsHeuristic(AutotunerHeuristic):
    """``register_run_seed_configs``, appended after every other seed
    (``postprocess_seed_configs``); a seed family of that postprocessor, not
    an entry of the ranked registry."""

    name = "cute_register_runs"
    backend = "cute"


class _Layout(NamedTuple):
    """A seed's row: ``threads`` at ``vec``-element lanes, ``rows`` per CTA,
    ``chunk`` its ``reduction_loops`` entry (None: persistent), ``unroll``
    its ``cute_lane_unroll`` and ``reloads`` its ``cute_reduction_reloads``
    (None: the default), on ``strided`` lanes or blocked ones."""

    threads: int
    vec: int
    rows: int
    chunk: int | None
    unroll: int | None
    reloads: str | None
    strided: bool = False


def _layouts(runs: int, extent: int, packet: int) -> list[_Layout]:
    """The seeds of ``runs`` runs of a row of ``extent`` elements and
    ``packet``-element packets, ``register`` reloads persistent and
    ``register_prefetch`` rolled: one row per CTA, persistent, at the widest
    of the packet and its halves that divides the row and keeps the runs'
    values of a chunk within a persistent row's lanes
    (``MAX_VECTOR_ROW_LANES``), on the fewest whole warps (a power of two)
    that give every thread a chunk of the row; and half that width on twice
    the threads.  For a row of scalars (no packet of two elements divides
    it) that one warp covers in two lanes or fewer, more than half the warp
    in the last, the row on one warp, four rows per CTA, besides:
    persistent, and rolled in one chunk of the next power of two, its lanes'
    loads issued together."""

    def threads_for(vec: int) -> int:
        threads = WARP_THREADS
        while threads * vec < extent and threads < MAX_ROW_THREADS:
            threads *= 2
        return threads

    vec = max(packet, 1)
    while vec > 1 and (extent % vec or runs * vec > MAX_VECTOR_ROW_LANES):
        vec //= 2
    layouts = [_Layout(threads_for(vec), vec, 1, None, None, "register")]
    if vec >= 2 and threads_for(vec // 2) > layouts[0].threads:
        layouts.append(
            _Layout(threads_for(vec // 2), vec // 2, 1, None, None, "register")
        )
    if vec == 1 and WARP_THREADS < 2 * extent <= 4 * WARP_THREADS:
        trip = next_power_of_2(extent)
        layouts.extend(
            [
                _Layout(WARP_THREADS, 1, SHORT_ROW_WARPS, None, None, "register"),
                _Layout(
                    WARP_THREADS,
                    1,
                    SHORT_ROW_WARPS,
                    trip,
                    -(-trip // WARP_THREADS),
                    "register_prefetch",
                ),
            ]
        )
    return layouts


def _hand_indexed_layouts(
    env: CompileEnvironment, device_ir: DeviceIR, row: int, extent: int, packet: int
) -> list[_Layout]:
    """The rows the families keyed on the hand-indexed form seed for it,
    each at one row per CTA: ``cute_rolled_row_loads_first``'s where the
    kernel stores along the row (64 threads at its lane vector, the row's
    power of two as one chunk, or its chunk of 2048 for a longer row, 16
    lanes' loads first), and ``cute_row_runs``'s (the row's power of two as
    one chunk within the loop's range, a thread per packet of 16 bytes and
    narrower down to 2 elements from 32 threads to the reduction's most,
    strided lanes)."""
    spec = env.config_spec
    if len(spec.reduction_loops) != 1 or spec.reduction_loops[0].pinned:
        return []
    trip = next_power_of_2(extent)
    layouts: list[_Layout] = []
    if any("store" in ops for ops in _rolled_row_sweeps(device_ir)):
        loads_first = CuteRolledRowLoadsFirstHeuristic
        chunk = loads_first.CHUNK
        if spec.max_reduction_loop is not None:
            chunk = min(chunk, spec.max_reduction_loop)
        layouts.append(
            _Layout(
                loads_first.THREADS,
                loads_first._lane_vector(env, device_ir, row),
                1,
                trip if extent < chunk else chunk,
                loads_first.UNROLL,
                None,
            )
        )
    fragment = spec.reduction_loops[0]._fragment(spec)
    if fragment.low <= trip <= fragment.high:
        max_threads = spec.max_reduction_threads or MAX_ROW_THREADS
        vec = packet
        while vec >= 2:
            if WARP_THREADS <= trip // vec <= max_threads:
                layouts.append(_Layout(trip // vec, vec, 1, trip, None, None, True))
            vec //= 2
    return layouts


def register_run_seed_configs(
    env: CompileEnvironment, device_ir: DeviceIR, configs: Sequence[Config]
) -> list[Config]:
    """The seeds of the kernel's one register run block over its row, the
    sole reduction row (``sole_row``): ``_layouts``, then
    ``_hand_indexed_layouts``, each kept when a thread holds at most
    ``RUN_REGISTER_VALUES`` values of the runs, its normalized config keeps
    the runs on one thread and the row persistent or at the seed's chunk,
    and no seed of ``configs`` equals it; then, where the target searches
    ``cute_pdl``, each one's twin launched as a programmatic dependent.  The
    other tile blocks take one element each."""
    spec = env.config_spec
    found = sole_row(spec)
    if found is None or len(spec.cute_register_run_blocks) != 1:
        return []
    row, extent = found
    ((run_block, runs),) = spec.cute_register_run_blocks.items()
    packet = _packet_width(env, device_ir, row)
    choices = spec.cute_vector_widths.block_id_lookup(row)._fragment(spec).choices
    looped = row in spec.reduction_loops.valid_block_ids()
    seeds: list[Config] = []
    for layout in [
        *_layouts(runs, extent, packet),
        *_hand_indexed_layouts(env, device_ir, row, extent, packet),
    ]:
        threads, vec, rows, chunk = layout[:4]
        chunks = -(-(chunk or extent) // (threads * vec))
        # Four rows on a CTA share its registers: they take half the budget.
        budget = RUN_REGISTER_VALUES if rows == 1 else RUN_REGISTER_VALUES // 2
        inner = short_row_block(spec, rows) if rows > 1 else None
        if (
            vec not in choices
            or runs * vec * chunks > budget
            or (rows > 1 and inner is None)
            or (chunk is not None and not looped)
        ):
            continue
        knobs: dict[str, object] = {}
        if layout.unroll is not None:
            knobs["cute_lane_unroll"] = layout.unroll
        if layout.strided:
            knobs["cute_lane_layouts"] = _seq_config_list(
                spec.cute_lane_layouts, {row: "strided"}
            )
        found_seed = row_seed(
            spec,
            row,
            threads,
            vec,
            {run_block: 1} if inner is None else {run_block: 1, inner: rows},
            chunk,
            layout.reloads,
            **knobs,
        )
        if found_seed is None:
            continue
        seed, normalized = found_seed
        # The layout needs the row at the seed's chunk and the runs on one
        # thread.  Beside a second root loop normalization rolls a persistent
        # row of 3136 pixels to a loop of 1024 (the roots share the launch):
        # without this check 4 runs of it would take the persistent seeds
        # (512 threads of 8, 1024 of 4) and their twins, and under an argmax
        # every seed would normalize to its loop of 32.
        if (
            (
                looped
                and spec.reduction_loops.config_get(normalized.reduction_loops, row, 0)
                != chunk
            )
            or spec.num_threads.config_get(normalized.num_threads, run_block, 0) != 1
            or seed in configs
            or seed in seeds
        ):
            continue
        seeds.append(seed)
    # Each seed's twin launched as a programmatic dependent (module
    # docstring), where the target searches the knob.  It normalizes as its
    # seed does: only explicit PDL markers turn the knob off, and there
    # pdl_searched (_dependent_launch) is False; no other rule reads it.
    dependent = _dependent_launch(spec)
    if dependent:
        twins = [Config.from_dict({**seed.config, **dependent}) for seed in seeds]
        seeds.extend(twin for twin in twins if twin not in configs)
    return seeds
