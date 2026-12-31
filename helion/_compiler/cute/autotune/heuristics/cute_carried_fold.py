"""Seeds for a tile loop that CuTe folds as one reduction (a carried fold)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

from .....autotuner.config_spec import _CUTE_LANE_UNROLL_CHOICES
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from .cute import _seq_config_list

if TYPE_CHECKING:
    from .....autotuner.config_spec import ConfigSpec
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class CuteCarriedFoldHeuristic(AutotunerHeuristic):
    """Seed the layouts of a carried fold (``carried_fold_lowering``).

    A tile loop that folds its tiles' ``hl.reduce`` into loop-carried values
    with the reduction's own combine function is one reduction over the
    loop: every thread folds the lanes it holds of each trip in a tree and
    the threads of a cell join behind the loop.  What such a kernel costs is
    the rounds of loads a cell takes (a warp issues the loads of a trip's
    lanes together and waits for them once) and the combines a thread
    executes, so the layouts that pay hold several lanes a thread, unrolled
    (``cute_lane_unroll``: a group whose loads are issued together), and
    spread a long cell over the threads of a CTA.  The default config and a
    search's draws seldom form them: a draw with threads on the grid tiles
    and on the fold's tile is normalized to one thread on the tile
    (``_normalize_carried_folds``).

    Each seed unrolls its lanes, takes one compare per group where a bound
    allows it (``cute_uniform_lane_compares``) and emits the copy of a group
    whose index conditions all hold (``cute_fold_valid_groups``).  Where the
    tile takes a vector width, a seed that names one loads a thread's lanes
    as packets of that many elements (``cute_vector_widths``; the unroll
    then counts packets): a thread's lanes of a trip are neighbours in
    memory wherever the tile's elements are, and one load of a packet
    replaces a load an element, each of which a warp otherwise spreads over
    as many lines as its threads hold lanes.

    ``CELL_SHAPES``, where the tile's threads may join
    (``ConfigSpec.cute_carried_fold_joining_block_ids``): the cell as the
    CTA.  The other tiles hold one element on one thread (where their
    smallest size is one), and the fold's tile takes whole warps, or one
    warp, with a few lanes a thread: threads on the tile, lanes a thread
    and the lanes a packet.  Four warps with two packets of 16 lanes give a
    cell 4,096 elements a trip in eight loads a warp; four warps of 8 scalar
    lanes are the layout for a tile whose lanes do not load as packets, and
    one warp of 16 lanes in two packets a quarter of the threads for a
    short cell.

    ``ROW_SHAPE``, where the tile's threads may join and the kernel has
    another tile: a short cell on a few threads of one warp, beside the
    cells of the other threads.  The other tiles take ``ROW_SHAPE[0]``
    threads of one element between them, each its smallest size and the
    last of them the rest (a tensor's last dim, where it is one, which
    neighbouring threads then load from one line), and the fold's tile
    ``ROW_SHAPE[1]`` threads with ``ROW_SHAPE[2]`` lanes each.

    ``THREAD_LANES``: one thread a cell with that many lanes, the other
    tiles at their defaults.  It needs no join, so it is planted for every
    carried fold, and it is the first seed where the tile's threads may not
    join.

    The seeds are heuristics: which of them is fastest depends on how long a
    cell is and on how its elements lie in memory, which the search
    measures.  The first one is the autotune-off default: the spec's own
    default folds every cell on one thread with rolled lanes, the slowest
    layout of a long cell by a wide margin.
    """

    name = "cute_carried_fold"
    backend = "cute"
    priority = 120
    promote_seed_to_default = True

    CELL_SHAPES = ((128, 32, 16), (128, 8, 1), (32, 16, 8))
    ROW_SHAPE = (16, 2, 8)
    THREAD_LANES = 8

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls._blocks(env.config_spec))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        seeds: list[Config] = []
        for block_id in cls._blocks(spec):
            others = [
                other
                for other in spec.block_sizes.valid_block_ids()
                if other != block_id and other in spec.num_threads.valid_block_ids()
            ]
            candidates = []
            if block_id in spec.cute_carried_fold_joining_block_ids:
                # One cell a thread on the other tiles, at their smallest.
                smallest = {other: cls._block_size(spec, other, 1) for other in others}
                for threads, lanes, packet in cls.CELL_SHAPES:
                    candidates.append(
                        cls._seed(spec, block_id, threads, lanes, smallest, packet)
                    )
                if others:
                    row_threads, threads, lanes = cls.ROW_SHAPE
                    below = 1
                    for other in others[:-1]:
                        below *= smallest[other]
                    row = {
                        **smallest,
                        others[-1]: cls._block_size(
                            spec, others[-1], max(1, row_threads // below)
                        ),
                    }
                    candidates.append(cls._seed(spec, block_id, threads, lanes, row))
            candidates.append(cls._seed(spec, block_id, 1, cls.THREAD_LANES, None))
            for seed in candidates:
                if seed is not None and seed not in seeds:
                    seeds.append(seed)
        return seeds

    @staticmethod
    def _blocks(spec: ConfigSpec) -> list[int]:
        """The carried folds' tiles that a config sizes and threads."""
        return sorted(
            spec.cute_carried_fold_block_ids
            & set(spec.block_sizes.valid_block_ids())
            & set(spec.num_threads.valid_block_ids())
        )

    @staticmethod
    def _block_size(spec: ConfigSpec, block_id: int, want: int) -> int:
        """The power of two nearest below ``want`` clamped to the sizes the
        search gives the block."""
        fragment = spec.block_sizes.block_id_lookup(block_id)._fragment(spec)
        value = max(fragment.low, min(fragment.high, want))
        return 1 << (value.bit_length() - 1)

    @classmethod
    def _seed(
        cls,
        spec: ConfigSpec,
        block_id: int,
        threads: int,
        lanes: int,
        others: dict[int, int] | None,
        packet: int = 1,
    ) -> Config | None:
        """``threads`` threads on the fold's tile with ``lanes`` lanes each,
        loaded as packets of ``packet`` lanes where the tile takes a vector
        width; ``others`` gives the other tiles that many threads of one
        element (None: their defaults).  None where the block's sizes do not
        hold the shape or its threads are no group that the fold joins."""
        size = cls._block_size(spec, block_id, threads * lanes)
        threads = min(threads, size)
        lanes = size // threads
        if lanes < 2 or (threads > 1 and size != threads * lanes):
            return None
        # The tiles the seed does not name keep their defaults.
        sizes: dict[int, int] = {
            other: cast(
                "int", spec.block_sizes.block_id_lookup(other)._fragment(spec).default()
            )
            for other in spec.block_sizes.valid_block_ids()
        }
        sizes[block_id] = size
        counts: dict[int, int] = {block_id: threads}
        below = 1
        for other, count in (others or {}).items():
            sizes[other] = count
            counts[other] = count
            below *= count
        if threads > 1 and not (
            below * threads <= 32 or (below == 1 and threads % 32 == 0)
        ):
            # No thread group that the fold joins (``_normalize_carried_folds``).
            return None
        values: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, sizes),
            "num_threads": _seq_config_list(spec.num_threads, counts),
            "cute_uniform_lane_compares": True,
            "cute_fold_valid_groups": True,
        }
        packet = min(packet, lanes)
        if packet > 1 and block_id in spec.cute_vector_widths.valid_block_ids():
            # The unroll counts the packets a thread holds.
            lanes //= packet
            values["cute_vector_widths"] = _seq_config_list(
                spec.cute_vector_widths, {block_id: packet}
            )
        values["cute_lane_unroll"] = max(
            choice for choice in _CUTE_LANE_UNROLL_CHOICES if choice <= lanes
        )
        return cast("Config", Config.from_dict(values))
