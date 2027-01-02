"""Starting configs that hold what a kernel reduces over and over in registers.

A solver, a decoder or a repeated argmax updates a tensor and reduces it again in every
step.  The lanes of the ordinary lowering load or compute the tensor again for each of
these reductions, and a computed fragment, which stages it in shared memory, has one
thread for each result.  ``cute_fragment_register_lanes`` keeps the elements with the
threads that computed them, in the layout that its cost model chooses.  GB300, in us:
the default before, and in blocks of 128 and of 64 threads:

    the 8 best of 512 experts for each of 4096 tokens             168   26.2   20.8
    a delta rule: 64 steps, 64 keys, 1024 values                  112   22.1   24.4
    column and row extrema of 2048 matrices of 64 x 64, 3 times  40.0   12.2   12.7
    the places of these extrema                                  35.2   16.7   16.5
    8 conjugate gradients of 512 systems of 64 equations         11.3    5.0    4.9
    two sums over 1024 memories of 32 slots                      12.4    5.6    5.4
    Viterbi, 512 sequences of 128 steps, 64 states                224    209    194
    Viterbi, 256 sequences of 64 steps, 128 states                232    206

Where every SM runs several blocks, fewer threads have less to exchange, and what the
others of the SM do meanwhile counts for more: 64 threads come first, if their registers
hold the tensor.  (Those of the last row do not.)

A block of one warp reduces with shuffles and exchanges nothing between warps.  It waits at
a barrier only for a value that other lanes read from shared memory: along another axis than
the one that its lanes hold, or at a computed place.  It comes first where an SM has
``_FEW_BLOCKS`` of these blocks or more and a lane holds at most ``_HELD_WORDS`` words of the
largest tensor.  The tile of an axis that every reduction keeps apart is then its smallest
one, and doubles as long as an SM has more than ``_BLOCKS`` blocks and the lanes keep to these
words.  In us, by the threads and the width of the tile, the chosen one marked:

                                        32 threads                      64 threads
                                    1     2     4     8    16       1     2     4     8    16
    8 best of 512, 4096 rows     18.5* 25.6  21.5  53.4    -     19.5  19.5  23.7  21.4  51.3
    8 best of 128, 4096 rows      8.2   8.2   6.4*  9.2  15.4    11.3   8.2   7.2   7.2   8.2
    8 best of 128, 65536 rows    81.0  64.6  48.2* 73.9  64.3     133  76.0  57.4  54.3  58.9
    4 best of 32, 65536 rows     35.9  19.5  11.3   9.2   9.2*    134  30.8  17.4  11.3   9.2
    16 pages in order, 131072    68.8  38.9  37.9  34.9  19.9*   68.7  54.3  49.2  48.2  24.6
    15 best of 320, 32768 rows   58.5  52.9* 80.4    -     -     85.2  60.5  67.8    -     -
    a delta rule, 64 keys        11.3* 11.3  14.4  19.5  46.2    15.4  13.3  14.4  16.4  18.5

Larger tensors stay with 64 threads and narrow tiles: what a tile needs besides the others
is reduced in its own block, and the registers of an SM hold more blocks of it.  (A thread
with few elements does little but exchange with the others: the tile stays wide enough for
four.)

A loop over tiles inside those of the launch takes them as wide as the threads can hold:
in tiles of one, a router that quantizes 320 groups of 16 values for each token as well
takes 591 us, and 5.7 us in one tile.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import cast

from ....._utils import cdiv
from ....._utils import next_power_of_2
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from .cute import _device_num_sm
from .cute_fragment_register_lanes import AUTO
from .cute_fragment_register_lanes import KEY as LANES_KEY
from .cute_fragment_threads import KEY as THREADS_KEY
from .cute_resident_reductions import CuteResidentReductionHeuristic

if TYPE_CHECKING:
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR
    from ...fragment_registers import HeldValues

_THREADS = 128
_FEW_THREADS = 64
_WARP = 32
# One block of one warp, and two, for each of the four schedulers of an SM.
_FEW_BLOCKS = 4
_BLOCKS = 8
# A third of the registers that 32 of these blocks, as many as an SM runs at once, leave a
# lane.
_HELD_WORDS = 21
# The elements of the largest tensor that the tile leaves each thread.
_ELEMENTS = 4


def _tiles_of_one_warp(
    env: CompileEnvironment,
    held: HeldValues,
    apart: frozenset[int],
    sizes: dict[int, int],
) -> dict[int, int] | None:
    """``sizes`` with the tiles of the launch that blocks of one warp start from, or None
    for a launch of few blocks or values that are too large.  ``apart`` are the blocks of
    the launch that every reduction keeps."""
    from ...fragment_registers import words_of_largest

    spec = env.config_spec
    tiled = [item for item in spec.block_sizes if item.block_id in apart]

    def blocks(tiles: dict[int, int]) -> int:
        return math.prod(
            cdiv(env.block_sizes[block].size_hint(), tiles.get(block, 1))
            for block in spec.grid_block_ids
        )

    tiles = {**sizes, **{item.block_id: item.min_size for item in tiled}}
    limit = _HELD_WORDS * _WARP
    sms = _device_num_sm(env) or 1
    if blocks(tiles) < _FEW_BLOCKS * sms or words_of_largest(held, tiles.get) > limit:
        return None
    for item in reversed(tiled):
        block = item.block_id
        while (
            blocks(tiles) > _BLOCKS * sms
            and tiles[block] < item.max_size
            and words_of_largest(
                held, (wider := {**tiles, block: 2 * tiles[block]}).get
            )
            <= limit
        ):
            tiles = wider
    return tiles


def _starting_blocks(
    env: CompileEnvironment, device_ir: DeviceIR
) -> list[tuple[list[int], int]]:
    """The block sizes and the threads of the starting configs, the first ones first: the
    narrowest tiles of the launch that give each thread work, and for each loop inside it
    the widest ones whose values the block holds."""
    from ...fragment_registers import block_threads_for
    from ...fragment_registers import held_values
    from ...fragment_registers import tiles_of_every_reduction
    from ...fragment_registers import words_of_largest
    from ..fragment_knobs import fragment_regions

    spec = env.config_spec
    (region,) = fragment_regions(device_ir)
    default = spec.autotune_reference_config().config["block_sizes"]
    sizes = {
        item.block_id: size
        for item, size in zip(spec.block_sizes, cast("list[int]", default), strict=True)
    }

    def threads() -> int:
        choices = (_FEW_THREADS, _THREADS, 2 * _THREADS)
        return block_threads_for(env, region.graphs, sizes.get, choices)

    inner = [
        item for item in spec.block_sizes if item.block_id not in spec.grid_block_ids
    ]
    for item in inner:
        # (No tile may have a registered size itself, as in ``block_size=2 * half``.)
        sizes[item.block_id] = min(next_power_of_2(item.size_hint), item.max_size)
    while threads() > _THREADS and (
        wide := [item for item in inner if sizes[item.block_id] > item.min_size]
    ):
        sizes[max(wide, key=lambda item: sizes[item.block_id]).block_id] //= 2
    apart = tiles_of_every_reduction(env, region.graphs) & {*spec.grid_block_ids}
    held = held_values(env, region.graphs)
    wider = widest = sizes
    for item in spec.block_sizes:
        block = item.block_id
        values = tuple(value for value in held if block in value[1])
        while block in apart and sizes[block] >= 2 * item.min_size:
            narrow = {**sizes, block: sizes[block] // 2}
            if words_of_largest(values, narrow.get) < _ELEMENTS * _FEW_THREADS:
                break
            wider, sizes = sizes, narrow
    blocks = math.prod(
        cdiv(env.block_sizes[block].size_hint(), sizes.get(block, 1))
        for block in spec.grid_block_ids
    )
    sms = _device_num_sm(env) or blocks
    crowded = blocks >= 2 * sms and threads() == _FEW_THREADS
    first, second = (_FEW_THREADS, _THREADS) if crowded else (_THREADS, _FEW_THREADS)
    blocks_of = [(sizes, first), (sizes, second), (sizes, 2 * _THREADS)]
    if wider is not sizes:
        blocks_of.insert(1, (wider, first))
    if (tiles := _tiles_of_one_warp(env, held, apart, widest)) is not None:
        blocks_of.insert(0, (tiles, _WARP))
    return [
        ([tiles[item.block_id] for item in spec.block_sizes], threads_of_block)
        for tiles, threads_of_block in blocks_of
    ]


class CuteFragmentRegistersHeuristic(AutotunerHeuristic):
    name = "cute_fragment_registers"
    backend = "cute"
    priority = 124
    promote_seed_to_default = True
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
    CACHE_SPECIALIZATION_FACTS = frozenset({"device_num_sm"})

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        # (The option takes the only root of a kernel.  Rows that a kernel reads again
        # after it summed them, as a layer norm's gradient does, have seeds of their own,
        # which are faster on long rows.)
        return (
            bool(env.config_spec.cute_fragment_register_lanes_root_ids)
            and len(device_ir.root_ids) == 1
            and not CuteResidentReductionHeuristic.is_eligible(env, device_ir)
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        return cls.get_seed_configs(env, device_ir)[0]

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        host = device_ir.host_function
        assert host is not None
        with host:
            blocks = _starting_blocks(env, device_ir)
        return [
            Config.from_dict(
                {"block_sizes": sizes, LANES_KEY: AUTO, THREADS_KEY: count}
            )
            for sizes, count in blocks
        ]
