"""Compiler-owned seeds for the exact fp32 SIMT GEMM (``cute_simt_mma``)."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import sympy
import torch
from torch.fx import Node

from .....language.matmul_ops import MATMUL_FACT_ID_META
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....runtime.config import Config
from ....autotuner_heuristics.common import dedupe_configs
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....utils import is_full_slice
from ...cute_fx_walk import build_inner_outputs_index_from_graphs
from ...cute_fx_walk import walk_carrier_to_tcgen05_matmul
from ...matmul_utils import cute_matmul_root_placements
from ...mma_support import cute_fp32_dot_uses_tf32
from ...simt_gemm import MAX_REGISTER_BLOCK
from ...simt_gemm import SIMT_MMA_K_GROUPS
from ...simt_gemm import SIMT_MMA_K_GROUPS_KEY
from ...simt_gemm import SIMT_MMA_KEY
from ...simt_gemm import SIMT_MMA_LAYOUT_KEY
from ...simt_gemm import SIMT_MMA_LAYOUTS
from ...simt_gemm import SIMT_MMA_PACKED
from ...simt_gemm import simt_mma_layouts
from ...simt_gemm_packed import MAX_PACKED_REGISTER_BLOCK
from ...simt_gemm_packed import packed_block
from ...simt_gemm_packed import packets_divide
from .cute import _seq_config_list

if TYPE_CHECKING:
    from ....compile_environment import CompileEnvironment
    from ....compile_environment import ConfigValueExpression
    from ....device_ir import DeviceIR

# (bm, bn, threads_m, threads_n): the cuBLAS SIMT SGEMM shapes first (a
# 128x128 tile over 16x16 threads is an 8x8 register block per thread), then
# smaller tiles for short M/N extents or more CTAs per problem.
_TILE_LADDER: tuple[tuple[int, int, int, int], ...] = (
    (128, 128, 16, 16),
    (64, 64, 16, 16),
    (128, 64, 16, 16),
    (64, 128, 16, 16),
    # Smaller register blocks (8x4): half the accumulators, 2 CTAs per SM.
    (128, 128, 16, 32),
    (64, 64, 8, 16),
    # 16x4 blocks over 128 threads: the s2 cold-autotune winner of
    # split_k_barrier (128x64 tile, 8x16 threads).
    (128, 64, 8, 16),
    (64, 128, 16, 8),
    (64, 64, 8, 8),
    (32, 32, 8, 8),
    (32, 32, 16, 16),
)
_K_STEPS: tuple[int, ...] = (8, 16)
# The packed layout's tiles (sm_100 on), and the most tiles, and splits of a
# tile, that are seeded: ``_packed_tile_cost`` ranks them.
_PACKED_TILES: tuple[int, ...] = (128, 64, 32, 16)
_PACKED_MIN_TILE = 512
_PACKED_SEEDS = 5
# CTAs per SM the grid-scaling tunable (a split-K factor) is sized for: one
# wave with a little slack, and a second seed with enough CTAs for two
# resident CTAs per SM.
_WAVE_TARGETS: tuple[float, ...] = (0.75, 1.5)
# The size the seeds give every tile that is not the GEMM's.
_OTHER_TILE = 16
# The lead's CTA takes the ladder's layout of the fewest threads that are at
# least these four warps.  A tie-break between layouts that read the same as
# seeds, not a property of the device: what it rests on (where one kernel's
# 100-config search ends, and the thread moves a search makes from the lead of
# another) is under "Four warps" in the class docstring.
_LEAD_THREADS = 128


def _packed_shape(
    bm: int, bn: int, bk_low: int, bk_high: int
) -> tuple[int, int, int] | None:
    """``(threads, k groups, k step)`` for a packed tile, or None.

    128 threads, or 64 for a tile whose packets those do not divide.  The
    fewest groups that give a thread a register block of 8x8, or four where
    none does.  And the deeper k step where the two buffers of both operands
    take at most 512 bytes a thread, so that an SM's shared memory holds three
    CTAs of 128 threads.
    """
    for threads in (128, 64):
        groups = next(
            (
                groups
                for groups in SIMT_MMA_K_GROUPS
                if bm * bn * groups >= MAX_REGISTER_BLOCK * threads
            ),
            SIMT_MMA_K_GROUPS[-1],
        )
        if bm * bn * groups > MAX_PACKED_REGISTER_BLOCK * threads:
            continue
        deep = 2 * (bm + bn) * 64 * 4 <= 512 * threads
        for bk in (64, 32, 16, 8) if deep else (32, 16, 8):
            # (the operands' storage orders are the kernel arguments': a seed
            # has a program for each of them)
            if (
                bk_low <= bk <= bk_high
                and bk % (4 * groups) == 0
                and packed_block(bm, bn, threads, groups) is not None
                and all(
                    packets_divide(extent, bk, threads, k_contiguous=k_contiguous)
                    for extent in (bm, bn)
                    for k_contiguous in (False, True)
                )
            ):
                return threads, groups, bk
    return None


def _packed_tile_cost(
    bm: int, bn: int, ctas: int, num_sm: int, register_block: int
) -> float:
    """The relative time of a packed GEMM cut into ``ctas`` tiles of ``bm x
    bn``: 1 for SMs that are busy to the end with multiply-adds alone.

    Three things decide it.  SMs are idle while others finish the last wave:
    1024 CTAs are 6.7 for each of 152 SMs, and the launch takes 7.  A k step
    of a tile copies ``bm + bn`` elements for ``bm * bn`` multiply-adds.  And
    an SM hides less of the latencies with a single CTA, or with register
    blocks so large that its register file holds two.
    """
    waves = -(-ctas // num_sm) * num_sm / ctas
    alone = 1.05 if ctas <= num_sm else 1.0
    large = 1.08 if register_block > MAX_REGISTER_BLOCK else 1.0
    return waves * alone * large * (1 + 7 / bm + 7 / bn)


def _grid_scaling_tunable(
    env: CompileEnvironment, root: tuple[int, ...], m: int, n: int
) -> tuple[str, int, ConfigValueExpression] | None:
    """A user tunable that sets the extent of the GEMM root's extra axis.

    A split-K kernel tiles K with ``block_size=[..., block_k]`` where
    ``block_k`` is a pure function of ``hl.register_tunable(...)`` (recorded in
    ``config_value_expressions``); the axis only bounds the inner K loop, and
    the number of CTAs along it is ``ceil(extent / block_k(tunable))``.
    Returns ``(tunable name, axis extent, block expression)``.
    """
    from ....compile_environment import ConfigValueExpression
    from ....compile_environment import FixedBlockSizeSource

    extra = [block_id for block_id in root if block_id not in (m, n)]
    if len(extra) != 1:
        return None
    info = env.block_sizes[extra[0]]
    extent = info.size
    source = info.block_size_source
    # (an empty axis has no CTAs to size)
    if (
        not isinstance(extent, int)
        or extent < 1
        or not isinstance(source, FixedBlockSizeSource)
    ):
        return None
    value = source.value
    if not isinstance(value, torch.SymInt):
        return None
    symbol = value._sympy_()
    if not isinstance(symbol, sympy.Expr):
        return None
    expression = env.config_value_expressions.get(symbol)
    if not isinstance(expression, ConfigValueExpression):
        return None
    names: set[str] = set()

    def collect(item: int | str | ConfigValueExpression) -> None:
        if isinstance(item, str):
            names.add(item)
        elif isinstance(item, ConfigValueExpression):
            for argument in item.arguments:
                collect(argument)

    collect(expression)
    if len(names) != 1:
        return None
    (name,) = names
    if name not in env.config_spec.user_defined_tunables:
        return None
    return name, extent, expression


def _grid_scaling_values(
    env: CompileEnvironment,
    tunable: tuple[str, int, ConfigValueExpression],
    tiles: int,
) -> list[int]:
    """Tunable values whose CTA count first reaches each wave target."""
    name, extent, expression = tunable
    fragment = env.config_spec.user_defined_tunables[name]
    low = getattr(fragment, "low", None)
    high = getattr(fragment, "high", None)
    if type(low) is not int or type(high) is not int or low < 1:
        return []
    candidates = []
    value = 1
    while value <= high:
        if value >= low:
            candidates.append(value)
        value *= 2
    if not candidates:
        return []
    num_sm = max(env.config_spec.num_sm, 1)
    chosen = []
    for target in _WAVE_TARGETS:
        for candidate in candidates:
            block = expression.evaluate(Config.from_dict({name: candidate}))
            if block <= 0:
                continue
            ctas = tiles * -(-extent // block)
            if ctas >= target * num_sm:
                chosen.append(candidate)
                break
    return chosen


def _wave_tiles(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    gemm_root: tuple[int, ...],
    sizes: dict[int, int],
    lows: dict[int, int],
) -> dict[int, int]:
    """``sizes`` (the tiles that are not the GEMM's) with the tiles of every
    other root grid halved, the widest first, until that grid's CTAs reach
    the first wave target.

    Only grids of static extents whose tiles are all in ``sizes`` are sized:
    their CTA count is then the product of the tiles along each axis.
    """
    sized = dict(sizes)
    wave = _WAVE_TARGETS[0] * max(env.config_spec.num_sm, 1)
    for root in device_ir.grid_block_ids:
        extents = {
            block_id: size
            for block_id in root
            if type(size := env.block_sizes[block_id].size) is int
        }
        if (
            tuple(root) == gemm_root
            or len(extents) != len(root)
            or any(block_id not in sized for block_id in root)
        ):
            continue
        while (
            math.prod(-(-extents[block_id] // sized[block_id]) for block_id in root)
            < wave
        ):
            halvable = [
                block_id
                for block_id in root
                if sized[block_id] // 2 >= max(lows[block_id], 1)
            ]
            if not halvable:
                break
            sized[max(halvable, key=sized.__getitem__)] //= 2
    return sized


def _sized_by(env: CompileEnvironment, size: object, tunable: str) -> bool:
    """Whether ``size`` is an extent that the user tunable ``tunable`` alone
    sets."""
    if not isinstance(size, torch.SymInt):
        return False
    names: set[str] = set()
    for symbol in size._sympy_().free_symbols:
        assert isinstance(symbol, sympy.Symbol)
        expression = env.config_value_expressions.get(symbol)
        if expression is None:
            return False
        names.update(expression.config_keys())
    return names == {tunable}


def _reduces_split_workspace(
    env: CompileEnvironment, device_ir: DeviceIR, tunable: str
) -> bool:
    """Whether the GEMM's partial tiles go to a workspace that a later phase
    reduces over the split: a store of the contraction's accumulator, and,
    in a root grid after that store's, a load that takes a whole axis of the
    stored tensor (a bare ``:``) and feeds a reduction over an extent
    ``tunable`` alone sizes.

    A reading of the kernel's graphs and memory facts, not a proof: it does
    not show that the axis the load takes whole is the one the reduction
    runs over, nor that the store gives each split's tile a place of its
    own."""
    # (not at module level: the heuristics register while helion is still
    # importing, and device_ir imports from it)
    from ....device_ir import MEMORY_OP_FACT_META

    grid = env.config_spec.kernel_grid_fact
    if grid is None:
        return False
    # The root grids in source order, by their graphs: two of them can have
    # one tuple of block ids.
    roots = [fact.root_graph_id for fact in grid.roots]

    def phase(graph_id: int) -> int | None:
        root_id = grid.root_id_for_graph(graph_id)
        return None if root_id is None else roots.index(root_id)

    graphs = device_ir.graphs
    calls = [
        (position, node)
        for info in graphs
        for position in (phase(info.graph_id),)
        for node in info.graph.nodes
        if node.op == "call_function"
    ]
    contractions = {node for _phase, node in calls if MATMUL_FACT_ID_META in node.meta}
    outputs = build_inner_outputs_index_from_graphs(graphs)
    # The first phase that stores the accumulator into each tensor.
    stored: dict[str, int] = {}
    for position, node in calls:
        if (
            position is not None
            and node.target is language_store
            and isinstance(node.args[2], Node)
            and walk_carrier_to_tcgen05_matmul(node.args[2], contractions, outputs)
            is not None
        ):
            for fact in node.meta[MEMORY_OP_FACT_META]:
                if fact.tensor_name is not None:
                    stored[fact.tensor_name] = min(
                        position, stored.get(fact.tensor_name, position)
                    )
    return any(
        position is not None
        and node.target is language_load
        and any(is_full_slice(index) for index in node.args[1])
        and any(
            fact.tensor_name in stored
            and position > stored[fact.tensor_name]
            and any(
                _sized_by(env, env.block_sizes[block_id].size, tunable)
                for block_id, _count in fact.reductions_fed
            )
            for fact in node.meta[MEMORY_OP_FACT_META]
        )
        for position, node in calls
    )


class CuteSimtMmaHeuristic(AutotunerHeuristic):
    """Seed the staged, register-blocked SIMT GEMM for exact fp32 matmuls.

    ``dot_precision="ieee"`` keeps fp32 contractions off the tensor cores, so
    without these seeds the search only ever sees the per-element scalar dot.
    A kernel whose phases are separated by ``hl.barrier()`` is seeded as the
    ordered per-phase launch (``pid_type="flat"``): the single persistent
    launch shares one thread block across phases and cannot host the GEMM's
    thread layout.

    **On a device that has the packed layout** (sm_100 on) every seed is one
    of it, at most ``_PACKED_SEEDS``, in the order of ``_packed_tile_cost``
    (with the split-K tunable at the values that fill a wave or two, and the
    other phases' tiles sized for a wave), and the first is the lead of an
    output of static extents.  The rest of this text, the ladder and its lead,
    is about the other devices and about outputs too narrow for those tiles.

    **The lead seed of a split-K GEMM behind a barrier** (``lead_seed_config``;
    the kernel's own tunable sets the K split, each split's partial tile goes
    to a workspace, and a later phase reduces the workspace).  The list has
    no ranking, and the seed it starts with (the widest tile on the tunable's
    default) leaves half the SMs idle.  The lead is the ladder tile that is
    half the output along M and along N, on the ladder's layout of the fewest
    threads that are at least four warps (on the tile's most threads where
    every layout has fewer), at the deeper K step with blocked reads, with
    the split that fills one wave, and with the other phases' tiles sized for
    a wave too.  A kernel gets it only where its graphs show that structure
    (``_reduces_split_workspace``: the contraction's accumulator is stored,
    and a later root grid loads a whole axis of the tensor it is stored in
    into a reduction over an extent the tunable sizes; partials added into
    one tile get none, whatever the phase behind the barrier reduces),
    where M and N are static, where the ladder has a tile of half the
    output a side, and where the tunable has a split that fills one wave on
    that tile (its smallest split can be past a wave already: it then
    reaches the second wave target).  The readings are of two tiles a side
    on a one-wave split of such a kernel, and of nothing else.

    On B200, fp32 128x16384x128 and 64x8192x64, on two scales that are not
    one.  *As a full search read them*: every seed in that search's own
    trace, as multiples of the trace's fastest config.  *Read again*: the
    lead's geometry, its neighbours and the config the full search chose,
    in one later process a shape, as multiples of that config.  The lead's
    geometry with the other tiles as the seeds have them reads 1.15 and 1.68
    on the first scale and 1.20 and 1.52 on the second.

    * *Two tiles along each output axis* (as a full search read them).  The
      workspace holds ``M x N x split`` partials, each stored alone and read
      again by the reducer, so CTAs that come from output tiles are cheaper
      than CTAs that come from K splits, while a narrower tile reads the
      operands once more per halving.  At the split nearest one wave, the
      deeper K step and blocked reads, the first shape's half tile (64x64,
      4 x 32 CTAs) reads 1.15 to 1.16, the tile halved along one axis 1.18
      to 1.22, the whole tile (128 splits) 1.55 and the quarter tile 1.50;
      the second shape's half tile 1.68 and its whole tile 2.14.
    * *One wave, the deeper K step, blocked reads* (as a full search read
      them).  The lead tile on 16x16 threads reads 3% and 9% slower on the
      tunable's default (two CTAs an SM), 12% and 20% slower at the 8-wide
      K step and 35% and 11% slower with strided reads.
    * *Four warps, or the fewest threads above them.*  A tie-break: as
      seeds, the first shape's lead tile reads the same on 8x16 and on 16x16
      threads (1.15 and 1.16 as a full search read them; 1.17 and 1.17 read
      again, with the reducer sized).  It rests on two things.  The launch
      orders a longer search tries from the two layouts do not read the same
      (below): a 100-config search of the first shape that starts on 8x16
      threads ends at 0.95 of the full search's config, one that starts on
      16x16 at 1.16 (one search each, their choices read again).  And the
      ladder has the second shape's lead tile on 16x16 threads and on 8x8
      only (1.68, and 1.73 to 1.86, as a full search read them); from the
      lead, a search's first moves to 8x16 and to 16x8 threads read 2% to
      5% faster (10.8 to 10.9 us and 10.6 to 10.7 us against 11.1 us, in
      each of three searches).  More threads than the lead's do not read
      faster: on the widest tile, at the one-wave split, 16x32 threads
      against 16x16 read 1.54 against 1.55 on the first shape and 2.35
      against 2.14 on the second (as a full search read them).
    * *The other phases' tiles sized for a wave* (read again).  The seeds
      give every other tile ``_OTHER_TILE`` elements a side, which launches
      the reducer of a 64x64 output as 16 CTAs of 1024 threads and that of
      a 128x128 output as 64.  With the reducer's tiles halved until it
      launches a wave (128 CTAs on both shapes) the lead's geometry reads
      1.17 and 1.38 where it read 1.20 and 1.52 (3% and 9% less time), and
      its neighbours take 3% to 17% less.  Those tiles are sized in the
      lead alone, a seed appended to the list: the other seeds are as they
      were.  The lead is ranked on the seeds as the list has them.  With
      the reducer sized as the lead's, one neighbour a shape reads faster
      than it, and no one structure is both: the first shape's 128x64 tile
      on 16x16 threads and 64 splits (1.12 against 1.17), and the second
      shape's lead tile on 8x8 threads and 64 splits (1.29 to 1.30 against
      1.38).
    * *Unmeasured.*  Three more outputs have a ladder tile of half their
      size and take the rule as it stands: 256x256 (16x16 threads: its tile
      has no layout of four warps), 256x128 and 128x256.  So do SM counts
      other than 148, where the split and the other phases' tiles follow
      the count.

    The lead leaves 1.17 and 1.38 of the full search's config (read again)
    to the search.
    What that config has and no seed does is the launch order ``[2, 1, 0]``
    of the GEMM's root.  It is not seeded: it is two effects, and neither is
    a rule.  The thread axis x along N reads 1% to 7% faster on the eight
    geometries timed, for a reason not found.  The K split decoded ahead of
    the slowest launch axis reads up to 22% faster (9.3 against 11.8 us, a
    16x32 tile of the second shape over 4x16 threads; up to 13% on the
    seeds' own geometries) and, on the first shape's lead tile over 16x16
    threads, 9% to 10% slower: the flat launch decodes its slowest
    coordinate without a modulus, and the device compiler generates other
    code for a K tile whose coordinate has one (with a modulus on the
    slowest coordinate the two orders read the same).
    """

    name = SIMT_MMA_KEY
    backend = "cute"
    priority = 16
    # The splits that fill a wave, and with them whether a kernel has a lead,
    # which split it takes and how the other phases' tiles are sized, follow
    # ``ConfigSpec.num_sm``.
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm"})

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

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
        return cls._seeds(env, device_ir)[0]

    @classmethod
    def lead_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        """The seed a search that times few seeds takes first (class
        docstring), one of ``get_seed_configs``.  None where M or N is not
        static and, for seeds that are not of the packed layout, for a kernel
        that is not a split-K GEMM whose partials a phase behind a barrier
        reduces, whose output is not two ladder tiles a side or whose tunable
        has no split that fills one wave."""
        return cls._seeds(env, device_ir)[1]

    @classmethod
    def _seeds(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> tuple[list[Config], Config | None]:
        """The seeds and, among them, the lead seed."""
        spec = env.config_spec
        if (
            spec.tcgen05.search_enabled
            or spec.cute_flash_search_enabled
            or not spec.cute_simt_mma_enabled
            or cute_fp32_dot_uses_tf32()
        ):
            return [], None
        placements = cute_matmul_root_placements(env, device_ir)
        if len(placements) != 1:
            return [], None
        fact, root = placements[0]
        m, n, k = fact.m_block_id, fact.n_block_id, fact.k_block_id
        if (
            m is None
            or n is None
            or k is None
            or len({m, n, k}) != 3
            or fact.lhs_ndim != 2
            or fact.rhs_ndim != 2
            or fact.lhs_dtype != torch.float32
            or fact.rhs_dtype != torch.float32
            or m not in root
            or n not in root
            or k in root
        ):
            return [], None
        blocks = {
            item.block_id: item for item in spec.block_sizes if len(item.block_ids) == 1
        }
        if any(block_id not in blocks for block_id in (m, n, k)):
            return [], None
        fragments = {item.block_id: item._fragment(spec) for item in spec.block_sizes}
        # Every other tile (another phase's output tile, say) gets a modest
        # fixed size; the search owns it from there.
        other_values = {
            block_id: max(fragment.low, min(fragment.high, _OTHER_TILE))
            for block_id, fragment in fragments.items()
            if block_id not in (m, n, k)
        }
        other_threads = {item.block_id: 0 for item in spec.num_threads}
        # A reduction over a tunable-sized extent (the split-K workspace's
        # last dim) runs as one pass over the tunable's default; its generic
        # size hint would otherwise default to a 4096-wide masked loop.
        reduction_loops: dict[int, object] = {}
        for item in spec.reduction_loops:
            size = env.block_sizes[item.block_id].size
            if not isinstance(size, torch.SymInt):
                continue
            hint = env.tunable_default_hint(size._sympy_())
            fragment = item._flat_fragment(spec)
            if hint is not None and fragment.low <= hint <= fragment.high:
                reduction_loops[item.block_id] = hint
        lane_axes = {m, n, k}
        # A complete seed: a kernel's own tunables (a split-K factor) keep
        # their declared defaults, so the seed also compiles as-is.
        base: dict[str, object] = {
            name: fragment.default()
            for name, fragment in spec.user_defined_tunables.items()
        }
        scaling = _grid_scaling_tunable(env, root, m, n)
        base[SIMT_MMA_KEY] = True
        if env.has_barrier and "flat" in spec.allowed_pid_types:
            base["pid_type"] = "flat"

        def seed(
            values: dict[int, int],
            threads: dict[int, int],
            layout: str,
            override: dict[str, object],
        ) -> Config:
            return Config.from_dict(
                {
                    **base,
                    **override,
                    SIMT_MMA_LAYOUT_KEY: layout,
                    "block_sizes": _seq_config_list(spec.block_sizes, values),
                    "num_threads": _seq_config_list(spec.num_threads, threads),
                    "cute_vector_widths": _seq_config_list(
                        spec.cute_vector_widths, dict.fromkeys(lane_axes, 1)
                    ),
                    "cute_lane_layouts": _seq_config_list(
                        spec.cute_lane_layouts, dict.fromkeys(lane_axes, "blocked")
                    ),
                    **(
                        {
                            "reduction_loops": _seq_config_list(
                                spec.reduction_loops, reduction_loops
                            )
                        }
                        if reduction_loops
                        else {}
                    ),
                }
            )

        def wave_splits(bm: int, bn: int) -> list[dict[str, object]]:
            """The grid-scaling tunable (split_k) at the values whose CTAs
            fill the wave targets with this tile, of an output as the matmul
            fact has it (a dynamic extent at its hint): none for a kernel
            without the tunable."""
            if scaling is None or not fact.static_m or not fact.static_n:
                return []
            tiles = -(-fact.static_m // bm) * -(-fact.static_n // bn)
            return [
                {scaling[0]: value}
                for value in _grid_scaling_values(env, scaling, tiles)
            ]

        if SIMT_MMA_PACKED in simt_mma_layouts(spec.target_device_capability):
            # Two multiply-adds an instruction: every other layout is slower.
            lows = {block_id: fragments[block_id].low for block_id in other_values}
            others = _wave_tiles(env, device_ir, root, other_values, lows)
            num_sm = max(spec.num_sm, 1)
            ranked = []
            for bm, bn in itertools.product(_PACKED_TILES, repeat=2):
                if bm * bn < _PACKED_MIN_TILE or not (
                    fragments[m].low <= bm <= fragments[m].high
                    and fragments[n].low <= bn <= fragments[n].high
                ):
                    continue
                tiles = (
                    -(-fact.static_m // bm) * -(-fact.static_n // bn)
                    if fact.static_m and fact.static_n
                    else num_sm
                )
                for override in wave_splits(bm, bn) or [{}]:
                    ctas, partials, bk_high = tiles, 0.0, fragments[k].high
                    if scaling is not None:
                        _name, extent, expression = scaling
                        split = Config.from_dict({**base, **override})
                        block = expression.evaluate(split)
                        splits = -(-extent // block)
                        # A partial element costs a store, a load and an add.
                        ctas, partials = tiles * splits, 64 * splits / extent
                        bk_high = min(bk_high, block)
                    shape = _packed_shape(bm, bn, fragments[k].low, bk_high)
                    if shape is None:
                        continue
                    threads, groups, bk = shape
                    cost = partials + _packed_tile_cost(
                        bm, bn, ctas, num_sm, bm * bn * groups // threads
                    )
                    ranked.append((cost, bm, bn, shape, override))
            # (of two equal tiles the wider one: turning a row-major left
            # operand around costs more than copying the right one)
            ranked.sort(key=lambda entry: (entry[0], -entry[2]))
            packed = []
            for _cost, bm, bn, (threads, groups, bk), override in ranked:
                # Neighbouring threads store neighbouring elements.
                threads_n = min(bn, threads)
                packed.append(
                    seed(
                        {**others, m: bm, n: bn, k: bk},
                        {
                            **other_threads,
                            m: threads // threads_n,
                            n: threads_n,
                            k: 0,
                        },
                        SIMT_MMA_PACKED,
                        {**override, SIMT_MMA_K_GROUPS_KEY: groups},
                    )
                )
            if packed:
                static = all(type(env.block_sizes[axis].size) is int for axis in (m, n))
                packed = dedupe_configs(packed)[:_PACKED_SEEDS]
                return packed, packed[0] if static else None

        k_steps = [bk for bk in _K_STEPS if fragments[k].low <= bk <= fragments[k].high]
        result = []
        rungs = []
        for bm, bn, threads_m, threads_n in _TILE_LADDER:
            bm = min(bm, fragments[m].high)
            bn = min(bn, fragments[n].high)
            threads_m = min(threads_m, bm)
            threads_n = min(threads_n, bn)
            if (
                bm < fragments[m].low
                or bn < fragments[n].low
                or bm % threads_m
                or bn % threads_n
                or (bm // threads_m) * (bn // threads_n) > MAX_REGISTER_BLOCK
            ):
                continue
            rungs.append((bm, bn, threads_m, threads_n))
            for bk in k_steps:
                values = {**other_values, m: bm, n: bn, k: bk}
                threads = {**other_threads, m: threads_m, n: threads_n, k: 0}
                # Both register-block layouts, strided scalar reads first for
                # unequal thread counts.  The order is the list's identity,
                # not a ranking: on B200 the 128-bit blocked reads are the
                # faster of every such pair of 64x8192x64 and 128x16384x128
                # (strided 2% to 45% slower), as of all but one pair on
                # equal thread counts.
                layouts = (
                    SIMT_MMA_LAYOUTS
                    if threads_m == threads_n
                    else SIMT_MMA_LAYOUTS[::-1]
                )
                # The grid-scaling tunable sized so this tile's CTAs fill
                # the SMs, beside its declared default.
                scaled: list[dict[str, object]] = [{}, *wave_splits(bm, bn)]
                result.extend(
                    seed(values, threads, layout, override)
                    for layout in layouts
                    for override in scaled
                )
        # The lead (class docstring), appended where the other phases' tiles
        # make it a new seed: the list before it is unchanged.
        lead = None
        # The ladder's layouts of the tile that is half the output a side, of
        # an output whose extents are static (the fact also holds the hint
        # of a dynamic one).
        halves = [
            rung
            for rung in rungs
            if type(env.block_sizes[m].size) is int
            and type(env.block_sizes[n].size) is int
            and 2 * rung[0] == fact.static_m
            and 2 * rung[1] == fact.static_n
        ]
        if (
            # (the phases behind a barrier, launched in order)
            base.get("pid_type") == "flat"
            and scaling is not None
            and _reduces_split_workspace(env, device_ir, scaling[0])
            and halves
            and k_steps
        ):

            def four_warps_then_fewest(
                rung: tuple[int, int, int, int],
            ) -> tuple[bool, int]:
                threads = rung[2] * rung[3]
                enough = threads >= _LEAD_THREADS
                return (enough, -threads if enough else threads)

            bm, bn, threads_m, threads_n = max(halves, key=four_warps_then_fewest)
            # One wave: the value for the first wave target (a split that
            # reaches no target leaves the list empty), unless it is the
            # value for the second target too.  The tunable's smallest
            # split is then past a wave on this tile.
            splits = wave_splits(bm, bn)
            if splits and splits[0] not in splits[1:]:
                lows = {block_id: fragments[block_id].low for block_id in other_values}
                lead = seed(
                    {
                        **_wave_tiles(env, device_ir, root, other_values, lows),
                        m: bm,
                        n: bn,
                        k: k_steps[-1],
                    },
                    {**other_threads, m: threads_m, n: threads_n, k: 0},
                    SIMT_MMA_LAYOUTS[0],
                    splits[0],
                )
                result.append(lead)
        return dedupe_configs(result), lead
