"""MetalBackend backend class, moved out of the backend-neutral
helion/_compiler/backend.py."""

from __future__ import annotations

import ast
import dataclasses
import functools
import itertools
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Sequence
from typing import cast
import weakref

import sympy
import torch
from torch.utils._sympy.functions import Max as TorchMax
from torch.utils._sympy.functions import Min as TorchMin
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._sympy.value_ranges import bound_sympy

from ... import exc
from ..._process_state import with_own_settings
from ..ast_extension import convert
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..backend import AutotuneGridPolicy
from ..backend import Backend
from ..backend import BackendState
from ..backend import DeviceIRStage
from ..backend import FloorDivision
from ..backend import _largest_divisor_at_most
from ..loop_nesting import tile_loop_paths
from ._constants import DTYPE_TO_METAL
from ._constants import FAST_MATH_GLOBAL
from ._constants import FLAT_TID
from ._constants import INDEX_32_GLOBAL
from ._constants import MAX_THREAD_AXES
from ._constants import MAX_THREADGROUP_MEMORY_BYTES
from ._constants import MAX_THREADS_PER_THREADGROUP
from ._constants import NO_FP_CONTRACTION_GLOBAL
from ._constants import SIMD_WIDTH
from .lane_fold import BF16_CAST
from .lane_fold import BF16_TRUNC
from .lane_fold import MASKED_LOAD
from .mask_elision import InvariantStagingOverBudget
from .mask_elision import MaskElisionRefuted
from .mask_elision import MppLinesUnavailable
from .mask_elision import RootsOverLaunch
from .msl_expr import MATH_CALLS
from .msl_expr import PHILOX_UNIFORM
from .msl_expr import PURE_CALLS
from .msl_expr import cast_source
from .msl_expr import parse_msl_expression
from .msl_phases import PHASE_NAMESPACE
from .msl_reduction import REDUCTION_NAMESPACE
from .thread_counts import requested_threads
from .thread_counts import serialize_auto_threads
from .thread_counts import shrink_tile_threads

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Mapping

    from torch._inductor.ops_handler import OpsHandler

    from ...autotuner.config_spec import ConfigSpec
    from ...autotuner.search_surface import BackendSearchSurface
    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel
    from ..aten_lowering import Lowering
    from ..aten_lowering import LoweringContext
    from ..autotuner_heuristics.registry import AutotunerHeuristicType
    from ..compile_environment import BlockSizeInfo
    from ..compile_environment import CompileEnvironment
    from ..device_function import Argument
    from ..device_function import DeviceBodyContext
    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..device_ir_analysis import DeviceIRAnalysis
    from ..emitter_protocols import RetryPolicy
    from ..generate_ast import GenerateAST
    from ..host_function import HostFunction
    from ..inductor_lowering import CodegenState
    from ..inductor_lowering import GraphInterpreter
    from ..loop_nesting import TileLoopPath
    from ..reduction_strategy import BlockReductionStrategy
    from ..tile_dispatch import TileStrategyDispatch
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import DeviceLoopState
    from ..tile_strategy import TileStrategy
    from .free_arange import FreeArangePlan
    from .grid_budget import RootWork
    from .mpp_matmul import MppPlan
    from .tile_completion import TileCompletion

    InductorOpOverrides = OpsHandler[Any]


#: Metal's scalar and vector type names, which generated code declares with.
_MSL_TYPE_NAMES = frozenset(
    prefix + scalar + width
    for scalar in (
        "bool",
        "char",
        "uchar",
        "short",
        "ushort",
        "int",
        "uint",
        "long",
        "ulong",
        "half",
        "float",
        "bfloat",
    )
    for prefix, width in (
        *(("", w) for w in ("", "2", "3", "4")),
        # The packed vectors that unaligned vector loads spell.
        *(("packed_", w) for w in ("2", "3", "4")),
    )
)

#: Words the generated MSL spells unqualified, which a parameter or local of
#: that name would hide or break.
_MSL_RESERVED_WORDS = frozenset(
    (
        # C++ keywords (a Python keyword is never a parameter or local name).
        "alignas",
        "alignof",
        "and_eq",
        "asm",
        "auto",
        "bitand",
        "bitor",
        "case",
        "catch",
        "char16_t",
        "char32_t",
        "compl",
        "const",
        "const_cast",
        "constexpr",
        "decltype",
        "default",
        "delete",
        "do",
        "double",
        "dynamic_cast",
        "enum",
        "explicit",
        "export",
        "extern",
        "false",
        "friend",
        "goto",
        "inline",
        "mutable",
        "namespace",
        "new",
        "noexcept",
        "not_eq",
        "nullptr",
        "operator",
        "or_eq",
        "private",
        "protected",
        "public",
        "register",
        "reinterpret_cast",
        "signed",
        "sizeof",
        "static",
        "static_assert",
        "static_cast",
        "struct",
        "switch",
        "template",
        "this",
        "thread_local",
        "throw",
        "true",
        "typedef",
        "typeid",
        "typename",
        "union",
        "unsigned",
        "using",
        "virtual",
        "void",
        "volatile",
        "wchar_t",
        "xor",
        "xor_eq",
        # Metal's address spaces and function qualifiers.
        "device",
        "constant",
        "threadgroup",
        "thread",
        "kernel",
        "vertex",
        "fragment",
        # Fixed-width integer types.
        "int8_t",
        "int16_t",
        "int32_t",
        "int64_t",
        "uint8_t",
        "uint16_t",
        "uint32_t",
        "uint64_t",
        "size_t",
        # Templates the body names: lane vectors, bit casts and MPP's tensors.
        "vec",
        "as_type",
        "tensor",
        "extents",
        "dextents",
        "tensor_inline",
        # Namespaces the body qualifies with.
        "metal",
        "c10",
        "mpp",
    )
)


def _contracted_reduction_blocks(device_ir: DeviceIR) -> set[int]:
    """Blocks contracted by the original facts or the current lowered graph.

    Read both the original occurrence facts and the lowered reductions. A
    synthetic broadcast can acquire a reduction block during rolling, after
    the original fact recorded its registered tile block. Slice-only blocks
    have no reduction lowering and must not gain a fold.
    """
    from ..compile_environment import CompileEnvironment
    from ..inductor_lowering import ReductionLowering

    reductions = CompileEnvironment.current().config_spec.reduction_kernel_fact
    # Built for every kernel before codegen, empty when it has no reductions.
    assert reductions is not None
    return {reduction.block_id for reduction in reductions.reductions} | {
        lowering.block_index
        for graph in device_ir.graphs
        for node in graph.graph.nodes
        if isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
    }


def _reduction_contracted(block_id: int, contracted: set[int]) -> bool:
    from .padded_twin import padded_twins

    # A twin's reductions run on its owner's lanes (``MetalPaddedTwinStrategy``).
    return not contracted.isdisjoint((block_id, *padded_twins(block_id)))


def _lane_walk_rows(device_ir: DeviceIR, config_spec: ConfigSpec) -> frozenset[int]:
    """``MetalKernelFacts.lane_walk_rows``: the ``reduction_loops`` dims a
    persistent strategy can walk in lanes.  ``create_reduction_strategy``
    refuses a dim of runtime extent, and ``fold_lanes`` one a reduction
    contracts, itself or through a padded twin, beside another reduction
    dim.  Read at bind from the lowered graphs' reductions
    (``_contracted_reduction_blocks`` adds the reduction facts, built
    later), and without telling a padded twin from another dim
    (``padded_twin_owner`` reads the device IR, which bind hasn't published
    yet): a dim beside other reduction dims walks only when none of them is
    contracted."""
    from ..compile_environment import CompileEnvironment
    from ..inductor_lowering import ReductionLowering

    env = CompileEnvironment.current()
    contracted = {
        lowering.block_index
        for graph in device_ir.graphs
        for node in graph.graph.nodes
        if isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
    }
    reductions = [info.block_id for info in env.block_sizes if info.reduction]
    rows = set()
    for spec in config_spec.reduction_loops:
        block_id = spec.block_id
        if static_extent(env.block_sizes[block_id].size) is None:
            continue
        others = [b for b in reductions if b != block_id]
        if others and not contracted.isdisjoint((block_id, *others)):
            continue
        rows.add(block_id)
    return frozenset(rows)


def _slice_reductions() -> frozenset[int]:
    """``MetalKernelFacts.slice_reductions``: the kernel's reduction dims,
    which ``create_reduction_strategy`` may keep persistent and walk in
    lanes where a config fixes their extent."""
    from ..compile_environment import CompileEnvironment

    return frozenset(
        info.block_id
        for info in CompileEnvironment.current().block_sizes
        if info.reduction
    )


def _atomic_adds(device_ir: DeviceIR) -> tuple[bool, bool]:
    """``MetalKernelFacts.atomic_adds`` and ``atomic_collisions``: whether
    the kernel has ``hl.atomic_add`` calls that ``metal_atomic_combine`` can
    combine (``atomic_ops.combinable_target``), and whether one of them may
    give many lanes of a SIMD group one address: it does not give each lane
    its own (``atomic_ops.lane_distinct``)."""
    from ...language.atomic_ops import atomic_add
    from .atomic_ops import combinable_target
    from .atomic_ops import lane_distinct

    def value(arg: object) -> object:
        return arg.meta.get("val") if isinstance(arg, torch.fx.Node) else arg

    atomics = [
        (target, [value(k) for k in index])
        for graph in device_ir.graphs
        for node in graph.graph.nodes
        if node.op == "call_function"
        and node.target is atomic_add
        and isinstance(target := value(node.args[0]), torch.Tensor)
        and isinstance(index := node.args[1], (list, tuple))
        and combinable_target(target)
    ]
    return bool(atomics), not all(itertools.starmap(lane_distinct, atomics))


def _widen_k(config: Config, block: int) -> bool:
    """Whether a fragment K loop over ``block`` may run a few-row matmul's
    transposed form (``mpp_matmul._widen``): its tiles are whole, the K
    extent a multiple of the config's block, and loaded in their own
    iteration (``range_num_stages`` below 2), as in the configs that form
    was measured at."""
    from ..compile_environment import CompileEnvironment
    from .search_surface import fragment_stages

    env = CompileEnvironment.current()
    if fragment_stages(env.config_spec, config, block) >= 2:
        return False
    size = env.block_sizes[block].from_config(config)
    extent = static_extent(env.block_sizes[block].size)
    return isinstance(size, int) and extent is not None and extent % size == 0


def _share_rows(plan: MppPlan) -> tuple[int, int | None] | None:
    """Under ``metal_fragment_share``, the block the plan's fragment grid
    rows then lie over, every matmul's M, and its static extent
    (``MetalKernelFacts.fragment_share_rows``); None unless every matmul can
    share its rhs (``fragment_mma.can_share``) over one M block, and each
    one over a ``:`` K takes a K tile no config changes that the 16x16
    atom a shared run takes admits (``fragment_mma.k_tile_refusal``)."""
    from ..compile_environment import CompileEnvironment
    from .fragment_mma import ATOM_NAX
    from .fragment_mma import _whole_k_tile
    from .fragment_mma import can_share
    from .fragment_mma import k_tile_refusal
    from .fragment_mma import whole_k

    groups = list(plan.by_matmul.values())
    blocks = {g.m_block for g in groups}
    if len(blocks) != 1 or not all(can_share(g) for g in groups):
        return None
    env = CompileEnvironment.current()
    for group in groups:
        if whole_k(group):
            k = _whole_k_tile(group.k_block)
            if k is None or k_tile_refusal(k, ATOM_NAX) is not None:
                return None
    (block,) = blocks
    size = env.block_sizes[block].size
    return block, size if isinstance(size, int) else None


#: The most Add-into-Min distributions one :func:`_upper_bound` makes: a sum
#: of k independent minima would distribute into 2**k terms.
_MAX_DISTRIBUTIONS = 8
#: sympy's and torch's (``torch.sym_min``, ``torch.sym_max``) minimum and
#: maximum.
_MINS = (sympy.Min, TorchMin)
_MAXES = (sympy.Max, TorchMax)


def _upper_bound(expr: sympy.Expr, budget: list[int] | None = None) -> int | None:
    """An upper bound of the integer *expr* that codegen can prove, or None:
    a literal; a minimum's least provable argument bound; a maximum's
    greatest, when each argument has one; an Add over a minimum distributed
    into its arguments (``min(begin + span, n) - begin`` is at most
    ``span``), up to :data:`_MAX_DISTRIBUTIONS` times; else the value ranges
    of its symbols."""
    from ..compile_environment import CompileEnvironment

    if budget is None:
        budget = [_MAX_DISTRIBUTIONS]
    if expr.is_Integer:
        return int(expr)
    args = [cast("sympy.Expr", a) for a in expr.args]
    if isinstance(expr, _MINS):
        bounds = [b for a in args if (b := _upper_bound(a, budget)) is not None]
        return min(bounds, default=None)
    if isinstance(expr, _MAXES):
        bounds = [_upper_bound(a, budget) for a in args]
        return None if None in bounds else max(b for b in bounds if b is not None)
    if isinstance(expr, sympy.Add) and budget[0] > 0:
        for term in args:
            if isinstance(term, _MINS):
                budget[0] -= 1
                rest = [a for a in args if a is not term]
                return _upper_bound(
                    sympy.Min(
                        *(sympy.Add(a, *rest) for a in term.args), evaluate=False
                    ),
                    budget,
                )
    ranges = CompileEnvironment.current().shape_env.var_to_range
    symbols = [cast("sympy.Symbol", s) for s in expr.free_symbols]
    try:
        upper = bound_sympy(
            expr, {s: ranges.get(s, ValueRanges.unknown_int()) for s in symbols}
        ).upper
    except (KeyError, AttributeError, NotImplementedError):
        # A function bound_sympy has no rule for proves nothing.
        return None
    return int(upper) if upper.is_Integer else None


def extent_bound(size: object) -> int | None:
    """An upper bound of a loop's extent *size* that codegen can prove
    (:func:`_upper_bound`): a ``hl.tile(begin, end)`` whose end is
    ``min(begin + span, n)`` has at most ``span``; None where none is."""
    if isinstance(size, int):
        return size
    if not isinstance(size, torch.SymInt) or not isinstance(size.node.expr, sympy.Expr):
        return None
    return _upper_bound(size.node.expr)


def _once_k(config: Config, block: int) -> bool:
    """Whether the config's tile of the loop over ``block`` covers the
    loop's whole extent (:func:`extent_bound`), so the loop runs at most one
    trip each time it is entered."""
    from ..compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    size = env.block_sizes[block].from_config(config)
    bound = extent_bound(env.block_sizes[block].size)
    # A positive tile: a descending ``hl.grid``'s step is negative.
    return isinstance(size, int) and size > 0 and bound is not None and bound <= size


def _nibble_k(config: Config, block: int) -> bool:
    """Whether a K loop over ``block`` runs its cooperative ops on 4-bit
    codes (``mpp_matmul._nibble_view``): the config's tile of it is a
    multiple of 32, which ``matmul2d`` requires of sub-byte element types
    (``MPPTensorOpsMatMul2dImpl.h``), and at most one op's K, where the
    Metal compiler has the 4-bit formats (``coop_layout.mpp_4bit_formats``)."""
    from ..compile_environment import CompileEnvironment
    from .coop_layout import mpp_4bit_formats
    from .mpp_matmul import MAX_OP_TILE

    env = CompileEnvironment.current()
    size = env.block_sizes[block].from_config(config)
    return (
        mpp_4bit_formats(env.device.type == "mps")
        and isinstance(size, int)
        and size % 32 == 0
        and size <= MAX_OP_TILE[2]
    )


def _concurrent_threads(
    strategies: Sequence[TileStrategy], threads_of: Callable[[TileStrategy], int]
) -> int:
    """The threads ``strategies`` take in the launch, which holds the widest
    of the device loops on each thread axis, not every loop at once.

    A device loop's axes follow those of the loops it nests in
    (``_compute_thread_axis_offset``), so sibling loops, which run one after
    another, share their nesting level's axes.  Each chain of nested loops
    from a root down gives its axes' sizes in order, and the launch takes the
    widest on each axis across the chains.  A strategy over no device loop
    (a root's grid, a reduction dimension, a rolled reduction's loop) has
    axes of its own beside every chain's.  Where a loop's thread counts aren't
    all static, a loop of the kernel has no strategy here, or the kernel has
    several roots, the threads of every distinct strategy count at once, an
    upper bound.
    """
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import ReductionLoopGraphInfo
    from ..device_ir import control_flow_parent_ids
    from ..host_function import HostFunction

    unique = list(dict.fromkeys(strategies))
    every = math.prod(threads_of(strategy) for strategy in unique)
    device_ir = HostFunction.current().device_ir
    if len(device_ir.grid_block_ids) > 1:
        # Roots lay their loops out after grids of their own.
        return every
    graphs = device_ir.graphs
    parent = control_flow_parent_ids(graphs)
    # The loop graphs of each tiled block tuple; the roller's analysis copies
    # of a reduction's loop run no tile.
    loops: dict[tuple[int, ...], list[int]] = {}
    for info in graphs:
        if isinstance(info, ForLoopGraphInfo) and not isinstance(
            info, ReductionLoopGraphInfo
        ):
            loops.setdefault(tuple(info.block_ids), []).append(info.graph_id)
    held = 1
    axes: dict[int, list[int]] = {}
    for strategy in unique:
        graph_ids = loops.get(tuple(strategy.block_ids))
        if graph_ids is None:
            held *= threads_of(strategy)
            continue
        sizes = strategy.thread_block_sizes()
        if len(sizes) != strategy.thread_axes_used():
            return every
        for graph_id in graph_ids:
            axes[graph_id] = sizes
    if any(g not in axes for ids in loops.values() for g in ids):
        return every

    def chain(graph_id: int) -> list[int]:
        """The loop graphs from the outermost down to ``graph_id``."""
        out = [graph_id]
        while (graph_id := parent.get(graph_id, -1)) != -1:
            if graph_id in axes:
                out.append(graph_id)
        return out[::-1]

    widest: list[int] = []
    nested = {g for loop in axes for g in chain(loop)[:-1]}
    for leaf in axes.keys() - nested:
        sizes = [size for g in chain(leaf) for size in axes[g]]
        for position, size in enumerate(sizes):
            if position < len(widest):
                widest[position] = max(widest[position], size)
            else:
                widest.append(size)
    return held * math.prod(widest)


def threadgroup_budget(config: Config, device_ir: DeviceIR | None = None) -> int:
    """The threads a launch may use: ``num_warps`` SIMD groups, at most
    Metal's 1024, and at least what the reduction dims' lane forms need
    (``_lane_floor``).  Every block that takes a thread axis gets its threads
    within it; lanes walk the rest of its extent.  A fragment config's tiles
    take one SIMD group whatever its ``num_warps``, whose SIMD groups split
    its K loops (``search_surface.tile_warps``)."""
    # Imported here: the backend registry imports this module while
    # compile_environment loads, and search_surface imports
    # autotuner.config_spec, which reaches the registry again.
    from ..compile_environment import CompileEnvironment
    from .search_surface import tile_warps

    warps = tile_warps(CompileEnvironment.current().config_spec, config)
    budget = min(MAX_THREADS_PER_THREADGROUP, SIMD_WIDTH * warps)
    return max(budget, min(MAX_THREADS_PER_THREADGROUP, _lane_floor(config, device_ir)))


def budget_note() -> str:
    """Suffix for a rejection that depends on the launch size: the budget the
    config's num_warps gave the kernel, when it is below Metal's 1024, or
    that a fragment config's tiles take one SIMD group, which no num_warps
    changes."""
    from ..compile_environment import CompileEnvironment

    backend = CompileEnvironment.current().backend
    assert isinstance(backend, MetalBackend)
    budget = backend._thread_budget
    if budget >= MAX_THREADS_PER_THREADGROUP:
        return ""
    if backend._fragment_tiles:
        return (
            f" (threadgroup budget {budget} threads: a fragment config's tiles "
            "take one SIMD group)"
        )
    return f" (threadgroup budget {budget} threads from num_warps={backend._num_warps})"


def indexed_reduction_blocks(device_ir: DeviceIR) -> set[int]:
    """Reduction dims an argmin/argmax contracts; these have no lane form
    (``MetalPersistentReductionStrategy.codegen_reduction``)."""
    from ..compile_environment import CompileEnvironment
    from ..inductor_lowering import ReductionLowering

    backend = CompileEnvironment.current().backend
    return {
        lowering.block_index
        for info in device_ir.graphs
        for node in info.graph.nodes
        if isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
        and backend.is_indexed_reduction(lowering.reduction_type)
    }


def static_extent(size: object, config: Config | None = None) -> int | None:
    """*size* as an int if codegen knows it: a literal, or a SymInt with no
    free symbols left (a dim ``hl.specialize`` pinned under dynamic shapes).
    With a config, also resolve registered block sizes; never use size hints.
    """
    from ..device_function import substitute_configured_block_sizes

    if isinstance(size, int):
        return size
    if isinstance(size, torch.SymInt):
        expr = size.node.expr
        if not expr.free_symbols:
            return int(size)
        if config is not None and isinstance(expr, sympy.Expr):
            expr = substitute_configured_block_sizes(expr, config)
            if isinstance(expr, sympy.Integer):
                return int(expr)
    return None


def _reduction_extent(
    info: BlockSizeInfo, config: Config, rolled: int | None = None
) -> tuple[int, bool]:
    """Selected extent and whether the persistent extent is statically known."""
    fixed = static_extent(info.size, config)
    extent = rolled if rolled is not None else fixed
    if extent is None:
        extent = int(info.size_hint())
    return extent, fixed is not None


def _lane_floor(config: Config, device_ir: DeviceIR | None = None) -> int:
    """The fewest threads at which every persistent reduction dim fits its
    lane form beside the root tiles that walk no lanes: a fold walks at most
    ``MAX_LANE_COPIES`` lanes, while an argmin/argmax and an extent codegen
    doesn't know (``static_extent``) walk none."""
    from torch._inductor.runtime.runtime_utils import next_power_of_2

    from ..compile_environment import CompileEnvironment
    from ..host_function import HostFunction
    from .lane_fold import MAX_LANE_COPIES
    from .padded_twin import padded_twin_owner

    env = CompileEnvironment.current()
    if device_ir is None:
        # Inside create_loop_strategy, which has just set the codegen graphs' set.
        device_ir = HostFunction.current().device_ir
        assert isinstance(env.backend, MetalBackend)
        scalar_dots = env.backend._scalar_contraction_blocks
    else:
        scalar_dots = scalar_contraction_blocks(
            device_ir.graphs, live=False, config=config
        )
    indexed = indexed_reduction_blocks(device_ir)
    contracted: set[int] | None = None
    # A literal-size root tile has no num_threads: it runs one thread per
    # element whatever the budget (_config_with_reduction_thread_budget).
    tunable = set(env.config_spec.num_threads.valid_block_ids())
    floor = 1
    for block_id in {b for ids in device_ir.grid_block_ids for b in ids} - tunable:
        size = env.block_sizes[block_id].from_config(config)
        if isinstance(size, int):
            floor *= size
    for info in env.block_sizes:
        if not info.reduction or padded_twin_owner(info.block_id) is not None:
            continue  # a padded twin walks its owner's lanes
        block_id = info.block_id
        if (
            env.config_spec.reduction_loops.config_get(
                config.reduction_loops, block_id, None
            )
            is not None
        ):
            continue  # a rolled chunk steps by its threads (create_reduction_strategy)
        extent, fixed = _reduction_extent(info, config)
        if not fixed or block_id in indexed:
            floor *= next_power_of_2(max(1, extent))
        else:
            if contracted is None:
                contracted = _contracted_reduction_blocks(device_ir)
            if _reduction_contracted(block_id, contracted) or block_id in scalar_dots:
                floor *= next_power_of_2(max(1, -(-extent // MAX_LANE_COPIES)))
    return floor


def root_loops(device_ir: DeviceIR) -> list[set[tuple[int, ...]]]:
    """Each root's loops: its grid's blocks and those of every for loop nested
    in it.  A kernel's roots are cases of one launch, each laying out its own
    threads (``MetalBackend._launch_dims`` takes their per-axis maximum), so
    no tile of one root runs beside another root's."""
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import control_flow_parent_ids

    roots = {root: i for i, root in enumerate(device_ir.root_ids)}
    loops = [{tuple(grid)} for grid in device_ir.grid_block_ids]
    parent = control_flow_parent_ids(device_ir.graphs)
    for info in device_ir.graphs:
        if isinstance(info, ForLoopGraphInfo):
            graph_id = info.graph_id
            while graph_id not in roots and graph_id in parent:
                graph_id = parent[graph_id]
            if graph_id in roots:
                loops[roots[graph_id]].add(tuple(info.block_ids))
    return loops


def holding_roots(device_ir: DeviceIR, block_ids: Iterable[int]) -> list[set[int]]:
    """The loop blocks of each root (:func:`root_loops`) that runs a loop over
    ``block_ids`` itself."""
    loop = tuple(block_ids)
    return [
        {block for own in loops for block in own}
        for loops in root_loops(device_ir)
        if loop in loops
    ]


def tile_threads(config: Config, block_ids: Iterable[int]) -> int:
    """The threads the tiles of ``block_ids`` ask for under ``config``: each
    tile's count, or its block on auto; reduction blocks count none."""
    from ..compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    total = 1
    for block_id in block_ids:
        info = env.block_sizes[block_id]
        size = info.from_config(config)
        if info.reduction or not isinstance(size, int):
            continue
        threads = int(
            env.config_spec.num_threads.config_get(config.num_threads, block_id, 0)
        )
        total *= threads if threads > 0 else size
    return total


def blocks_reduced_after_loop(device_ir: DeviceIR) -> set[int]:
    """Tile blocks a reduction contracts outside the loop that walks them."""
    from ..device_ir import ForLoopGraphInfo
    from ..inductor_lowering import ReductionLowering

    out: set[int] = set()
    for info in device_ir.graphs:
        loop_blocks = info.block_ids if isinstance(info, ForLoopGraphInfo) else []
        for node in info.graph.nodes:
            lowering = node.meta.get("lowering")
            if (
                isinstance(lowering, ReductionLowering)
                and lowering.block_index not in loop_blocks
            ):
                out.add(lowering.block_index)
    return out


def scalar_contraction_blocks(
    graphs: list[GraphInfo], live: bool = True, config: Config | None = None
) -> set[int]:
    """K blocks of the live hl.dot ops whose K is not held as per-thread
    parts: those the scalar contraction lowers (``matmul_ops``) and the
    whole-K ones ``plan_mpp_matmuls`` takes, whose ``:`` M or N admission
    counts on the lane floor's threads for these blocks; and under a
    ``config`` with ``metal_matmul="scalar"`` the aten matmuls', which lower
    on the scalar contraction too.  ``live=False`` scans every graph (no
    compiling function to tell live ones), which can only add blocks."""
    from ...language.matmul_ops import dot
    from ..compile_environment import CompileEnvironment
    from .factored_dims import factored_size
    from .free_arange import live_graphs
    from .mpp_matmul import ATEN_MATMULS
    from .mpp_matmul import matmul_operands
    from .search_surface import metal_matmul

    env = CompileEnvironment.current()
    out: set[int] = set()
    aten = config is not None and metal_matmul(config) == "scalar"
    for info in live_graphs(graphs) if live else graphs:
        for node in info.graph.nodes:
            if node.target is not dot and not (
                aten and node.op == "call_function" and node.target in ATEN_MATMULS
            ):
                continue
            k = matmul_operands(node)[1].meta["val"].size(-1)
            if factored_size(k) is None:
                block_id = env.resolve_block_id(k)
                if block_id is not None:
                    out.add(block_id)
    return out


def _is_threadgroup_too_large(err: BaseException) -> bool:
    """Recognize Metal's pipeline-state error for an oversized threadgroup."""
    return "exceeds the maximum total threads per threadgroup" in str(err)


#: Wall-clock ceiling for a Metal autotune run, unless the caller sets
#: ``autotune_budget_seconds`` or asks for ``autotune_effort="full"``.  Every
#: candidate pays an MSL compile, so an unbounded search is slow enough to be
#: surprising.
_DEFAULT_AUTOTUNE_BUDGET_SECONDS = 300


def _config_fixed_scalars() -> set[str]:
    """Runtime scalar arguments whose expression has only block sizes as free
    symbols, e.g. a tile count ``cdiv(m, block_m)`` under static shapes: the
    config fixes their value."""
    from ..device_function import DeviceFunction
    from ..device_function import SymbolArgument
    from ..host_function import HostFunction
    from ..variable_origin import BlockSizeOrigin

    origins = HostFunction.current().expr_to_origin

    def is_block_size(sym: sympy.Basic) -> bool:
        info = origins.get(sym)
        return info is not None and isinstance(info.origin, BlockSizeOrigin)

    return {
        arg.name
        for expr, arg in DeviceFunction.current()._expr_args.items()
        if isinstance(arg, SymbolArgument)
        and expr.free_symbols
        and all(is_block_size(sym) for sym in expr.free_symbols)
    }


def _loop_bounds(device_ir: DeviceIR) -> dict[int, tuple[object, object]]:
    """Each device loop block's ``(begin, end)`` as the kernel's ``_for_loop``
    calls pass them: an int, a node or an expression for a value known only
    at runtime.  An end ``hl.specialize`` pins is its value.  A block two calls loop
    over with different bounds has none."""
    # Local imports: language, compile_environment and device_ir import
    # this module (through the backends) as they load.
    from ...language import _tracing_ops
    from ..compile_environment import CompileEnvironment
    from ..device_ir import ForLoopGraphInfo

    env = CompileEnvironment.current()
    loops = {
        info.graph_id: info
        for info in device_ir.graphs
        if isinstance(info, ForLoopGraphInfo)
    }
    bounds: dict[int, tuple[object, object]] = {}
    ambiguous: set[int] = set()
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.op != "call_function" or node.target not in (
                _tracing_ops._for_loop,
                _tracing_ops._for_loop_step,
            ):
                continue
            begins, ends = node.args[1], node.args[2]
            assert isinstance(begins, list) and isinstance(ends, list)
            for block, begin, end in zip(
                loops[node.args[0]].block_ids, begins, ends, strict=True
            ):
                if isinstance(begin, torch.SymInt):
                    begin = begin._sympy_()
                if isinstance(end, torch.SymInt):
                    end = env.specialize_expr(cast("sympy.Expr", end._sympy_()))
                if bounds.setdefault(block, (begin, end)) != (begin, end):
                    ambiguous.add(block)
    return {block: b for block, b in bounds.items() if block not in ambiguous}


def _staged_matmuls(plan: MppPlan) -> tuple[tuple[int, int, int], ...]:
    """``MetalKernelFacts.staged_matmuls``: the MPP plan's K-loop groups
    with one operand staged per K tile beside a device view."""
    from .mpp_matmul import is_tile_product

    found = []
    for group in plan.by_matmul.values():
        per_tile = [
            (op.staged or (op.view is not None and op.view.centered))
            and op.hoist is None
            and op.elements is None
            for op in (group.lhs, group.rhs)
        ]
        # A per-K-tile product's op runs once per K tile as an
        # accumulator's does, staging its operand per tile the same way.
        if not (group.levels or is_tile_product(group)) or per_tile.count(True) != 1:
            continue
        if per_tile[1] and group.lhs.view is not None:
            found.append((group.m_block, group.n_block, group.k_block))
        elif per_tile[0] and group.rhs.view is not None:
            found.append((group.n_block, group.m_block, group.k_block))
    return tuple(found)


class MetalBackend(Backend):
    """Metal Shading Language (MSL) code generation backend for macOS."""

    _pre_inductor_squeeze = True

    @property
    def falls_back_from_refused_default(self) -> bool:
        return True

    @property
    def device_code_in_strings(self) -> bool:
        return True

    def min_dot_search_size(self, floor: tuple[int, int, int]) -> tuple[int, int, int]:
        """M and N down to 8: the scalar path takes any block, the 8x8
        ``simdgroup_matrix`` atom any multiple of 8 (a fragment group that
        isn't a multiple of 16 keeps off the 16x16 atom,
        ``fragment_mma.nax_refusal``), and MPP M and N multiples of 8, one of
        them of 16 (``MetalSearchSurface`` raises a draw with both at 8).  K
        keeps *floor*: MPP takes K in multiples of 16.  On the M5 Max the
        decode partial at 4 query rows over 1024 keys ran 6% faster on an
        8-row MPP tile than on the best 16-row tile."""
        m, n, k = floor
        return min(m, 8), min(n, 8), k

    def autotuner_heuristics(self) -> tuple[AutotunerHeuristicType, ...]:
        from .fragment_matmul_heuristic import MetalFragmentMatmulHeuristic
        from .grid_row_heuristic import MetalGridRowReductionHeuristic
        from .merge_rows_heuristic import MetalMergeRowsHeuristic
        from .mpp_chain_heuristic import MetalMppChainHeuristic
        from .mpp_matmul_heuristic import MetalMppMatmulHeuristic
        from .nax_matmul_heuristic import MetalNaxMatmulHeuristic
        from .nibble_stage_heuristic import MetalNibbleStageHeuristic
        from .output_row_stream_heuristic import MetalOutputRowStreamHeuristic
        from .partial_reduction_heuristic import MetalThreadedPartialReductionHeuristic
        from .pointwise_heuristic import MetalNDPointwiseHeuristic
        from .pointwise_heuristic import MetalPointwiseHeuristic
        from .row_carry_heuristic import MetalRowCarryHeuristic
        from .row_reduction_heuristic import MetalCountedRowScanHeuristic
        from .row_reduction_heuristic import MetalRereadRowHeuristic
        from .row_reduction_heuristic import MetalRowReductionHeuristic
        from .row_reduction_heuristic import MetalStreamingReductionHeuristic
        from .row_reduction_heuristic import MetalStrictRowScanHeuristic
        from .share_matmul_heuristic import MetalShareMatmulHeuristic
        from .slice_epilogue_heuristic import MetalSliceEpilogueHeuristic
        from .split_reduction_heuristic import MetalSplitReductionHeuristic
        from .staged_matmul_heuristic import MetalStagedMatmulHeuristic
        from .strided_reduction_heuristic import MetalStridedReductionHeuristic

        return (
            MetalPointwiseHeuristic,
            MetalNDPointwiseHeuristic,
            MetalStridedReductionHeuristic,
            MetalStrictRowScanHeuristic,
            # Bounded search measures leading compiler seeds first. Try the
            # narrower output-stream layout before the general packed seeds.
            # Its seed is a promoted default too, which the promotions below
            # replace where they match (MetalStreamingReductionHeuristic's).
            MetalOutputRowStreamHeuristic,
            MetalGridRowReductionHeuristic,
            MetalRowReductionHeuristic,
            # Promoted defaults: a later promotion replaces an earlier one.
            MetalRereadRowHeuristic,
            MetalCountedRowScanHeuristic,
            MetalStreamingReductionHeuristic,
            MetalNibbleStageHeuristic,
            MetalStagedMatmulHeuristic,
            MetalFragmentMatmulHeuristic,
            MetalNaxMatmulHeuristic,
            MetalShareMatmulHeuristic,
            MetalMppMatmulHeuristic,
            MetalMppChainHeuristic,
            MetalSplitReductionHeuristic,
            MetalSliceEpilogueHeuristic,
            MetalThreadedPartialReductionHeuristic,
            MetalRowCarryHeuristic,
            MetalMergeRowsHeuristic,
        )

    _ACC_TYPE: ClassVar[dict[torch.dtype, str]] = {
        torch.float16: "float",
        torch.bfloat16: "float",
        torch.float32: "float",
        torch.int8: "int",
        torch.int16: "int",
        torch.int32: "int",
        torch.int64: "long",
        torch.uint8: "uint",
        torch.bool: "int",
    }

    _SUPPORTED_CONFIG_KEYS: frozenset[str] = frozenset(
        {
            "block_sizes",
            "num_threads",
            "num_warps",
            "reduction_loops",
            "reduction_fusion",
            "pid_type",
            "num_sm_multiplier",
            "range_num_stages",
            "loop_orders",
        }
    )

    def __init__(self) -> None:
        super().__init__()
        # These are reset by ``pre_codegen`` and read after the codegen of the
        # same config, by the lowerings and ``launcher_keyword_args``:
        # pre_codegen, codegen and the launcher call run in that order for one
        # config at a time.
        self.free_arange_plan: FreeArangePlan = {}
        self.mpp_plan: MppPlan | None = None
        #: Whether this pass's MPP planner raised (``MatmulFallback``).
        self.mpp_plan_refused = False
        #: Whether this pass's fragment planner may read rounded float32
        #: loads as their views (``FragmentLowering.narrow``), whether its
        #: plan read one so (``reads_narrowed_views``), and whether this pass
        #: plans them computed (``MetalRetry``, set after a refused pass that
        #: read them or whose planner refused with them on, as the search's
        #: facts are planned then).
        self.mpp_plan_narrow = False
        self.mpp_plan_views = False
        self.fragment_views_off = False
        #: Whether this pass reads the loads before their loops that MPP ops
        #: take as device views at the ops (``MetalRetry``, set after a pass
        #: that staged them needed too much threadgroup memory).
        self.invariant_views = False
        #: Whether this pass keeps an MPP plan's row values in the Scalar
        #: layout (``MetalRetry``, set after a pass whose ops' layouts keep
        #: none in registers: ``mpp_lines.publish_lines``).
        self.mpp_lines_off = False
        #: Retry without the local handoff if its lane schedule or scratch fails.
        self.materialized_dots_off = False
        #: Whether this pass disables MPP in-register accumulator carries across
        #: sibling K loops (``MetalRetry``, set after ``MppCarryUnavailable``).
        self.mpp_carry_off = False
        self._tid_axes: set[int] = set()
        # Set by ``pre_codegen`` (see ``allows_elided_tile_mask``), and
        # cleared by ``create_loop_strategy`` because strategies of the next
        # config are built, and may read ``force_tile_mask``, before it runs.
        self._mask_elision = False
        #: The (block, thread axis, thread extent) of each tile mask this
        #: pass elided, which the launch must match (``launcher_keyword_args``).
        self._elided_masks: list[tuple[int, int, int]] = []
        #: Whether this config's pass elides masks only on a uniform launch
        #: (``_uniform_thread_extent``), after a pass whose launch refuted the
        #: per-axis elision (``MaskElisionRefuted``); set by ``MetalRetry``.
        self.uniform_masks = False
        #: Whether this pass counts every root's tiles together when it fits
        #: automatic thread counts, after a pass whose roots, each fitted
        #: alone, launched more threads together than the budget
        #: (``RootsOverLaunch``); set by ``MetalRetry``.
        self.joint_roots = False
        #: The blocks of the loop ``create_loop_strategy`` is planning.
        self._planned_blocks: list[int] = []
        #: Whether this pass's kernel has several roots, and whether fitting
        #: a root's counts alone gave another count than fitting every
        #: root's together would (``MetalRetry``, ``after_device_codegen``).
        self.several_roots = False
        self.roots_apart_differ = False
        self._uniform_extent: int | None = None
        #: Whether this pass may elide masks per axis (``pre_codegen``).
        self._per_axis_masks = False
        # The phase counter argument of a flat ``hl.barrier()`` launch, set by
        # ``pre_codegen`` and read by ``after_device_codegen``.
        self._phase_state: str | None = None
        # A proved per-tile completion of that barrier (``pre_codegen``).
        self._tile_completion: TileCompletion | None = None
        # The thread layout of each root, in root order, set by
        # ``rewrite_lowered_root``.
        self._root_dims: list[tuple[int, int, int]] = []
        # The config's ``threadgroup_budget``, its num_warps and whether its
        # tiles take one SIMD group (``search_surface.fragment_tiles``), set
        # by ``create_loop_strategy`` for the reduction strategies built after
        # the loop strategies.
        self._thread_budget = MAX_THREADS_PER_THREADGROUP
        self._num_warps = MAX_THREADS_PER_THREADGROUP // SIMD_WIDTH
        self._fragment_tiles = False
        self._scalar_contraction_blocks: set[int] = set()
        # Threads left for the current loop's literal-size tiles when the
        # kernel's tiles overflow the budget (_serialize_nested_auto_tiles).
        self._literal_tile_limit: int | None = None
        # The stacks of nested tile loops of ``_loops_fn``, the threads each
        # loop takes, by its blocks, and the strategies of the enclosing loops
        # ``create_loop_strategy`` planned before the dispatcher asked for them.
        self._loops_fn: weakref.ref[DeviceFunction] | None = None
        self._loop_paths: tuple[TileLoopPath, ...] = ()
        self._loop_threads: dict[tuple[int, ...], int] = {}
        self._loops_ahead: dict[tuple[int, ...], TileStrategy] = {}
        # The kernel's root grids and their trips, for screening autotune
        # candidates (``grid_budget``); recorded once the device IR is analysed.
        self._grid_roots: tuple[RootWork, ...] = ()
        # Whether the kernel updates a tensor in place, in any graph; read by
        # the view lowering (``aten_lowering.codegen_view_metal``).
        self.lowers_in_place = False

    def pre_inductor_lowering(self, node: torch.fx.Node) -> Lowering | None:
        if node.meta.get("lowered_from_inplace"):
            self.lowers_in_place = True
        return super().pre_inductor_lowering(node)

    def reserved_device_names(self) -> frozenset[str]:
        # The phase helpers' namespace, the helpers a kernel body calls by
        # name, the kernel's thread-position parameters, Metal's scalar and
        # vector type names and the other words the MSL spells unqualified:
        # an argument or local of such a name reaches the kernel renamed, so
        # it can't hide them.
        from .fragment_mma import LANE
        from .fragment_mma import PACKED_READ
        from .lane_vectors import RUN_LOADS
        from .lane_vectors import RUN_STORE
        from .lane_vectors import VECTOR_ALIGNED
        from .lane_vectors import VECTOR_BF16_BITS
        from .lane_vectors import VECTOR_LOADS
        from .lane_vectors import VECTOR_STORE
        from .mpp_matmul import ROUND
        from .mpp_registers import LANE as REGISTER_LANE
        from .operand_elements import SIMDGROUP
        from .staged_stores import STAGE_HELPERS
        from .staged_stores import STAGE_TILE

        return frozenset(
            {
                PHASE_NAMESPACE,
                "tgid",
                "tid",
                LANE,
                REGISTER_LANE,
                SIMDGROUP,
                FLAT_TID,
                BF16_CAST,
                BF16_TRUNC,
                PACKED_READ,
                MASKED_LOAD,
                PHILOX_UNIFORM,
                ROUND,
                VECTOR_ALIGNED,
                VECTOR_BF16_BITS,
                *VECTOR_LOADS,
                VECTOR_STORE,
                *RUN_LOADS,
                RUN_STORE,
                *STAGE_HELPERS,
                STAGE_TILE,
                REDUCTION_NAMESPACE,
                *_MSL_TYPE_NAMES,
                *_MSL_RESERVED_WORDS,
            }
        )

    @property
    def name(self) -> str:
        return "metal"

    def renders_start_alike(self) -> bool:
        # Every render runs in this process (no render workers off CUDA): a
        # config's MSL is the one it gets rendered first, after any other.
        return True

    @property
    def float_floor_division(self) -> FloorDivision:
        # Eager's kernel on Metal is ``c10::metal::div_floor``.
        return FloorDivision.EAGER

    @property
    def lowers_ldexp_product(self) -> bool:
        return True

    @property
    def masks_dots_after_planning(self) -> bool:
        return True

    @property
    def lowers_mask_select(self) -> bool:
        return True

    @property
    def state(self) -> BackendState:
        return BackendState.EXPERIMENTAL

    @property
    def experimental_warning(self) -> str:
        return (
            f"{super().experimental_warning} PyTorch 2.16 or newer is recommended; "
            "some kernels may not compile on older versions."
        )

    def dtype_str(self, dtype: torch.dtype) -> str:
        if dtype not in DTYPE_TO_METAL:
            raise exc.BackendUnsupported(self.name, f"dtype: {dtype}")
        return DTYPE_TO_METAL[dtype]

    def scalar_tensor_index_expr(self, tensor_name: str) -> str:
        # An earlier store through a view can change the index after shader entry.
        return f"{tensor_name}[0]"

    def root_coordinate_type_str(self, dtype: torch.dtype) -> str:
        # Both physical threadgroup and lane IDs are uint. Even for a small
        # negative origin, int + uint becomes uint; long represents both.
        return self.dtype_str(torch.int64)

    def acc_type(self, dtype: torch.dtype) -> str:
        if dtype not in self._ACC_TYPE:
            raise exc.BackendUnsupported(self.name, f"acc_type for: {dtype}")
        return self._ACC_TYPE[dtype]

    @property
    def function_decorator(self) -> str:
        return "metal_jit"

    def scope_inductor_kernel_globals(
        self,
        fn: ast.FunctionDef,
        original_name: str,
        renamed_globals: Mapping[str, str],
    ) -> None:
        from .lane_reduction import ALIAS_CHECKS_PREFIX
        from .lane_reduction import INDEPENDENT_BUFFERS_PREFIX
        from .loop_counter import COUNTER_STOPS_PREFIX
        from .mpp_matmul import MATERIALIZED_DOTS_PREFIX

        # The MSL translator reads the device body as data. Keep its symbols
        # and the compiler metadata in the same namespace, even when the
        # surrounding Python module contains several generated kernels.
        original = {new: old for old, new in renamed_globals.items()}
        for stmt in fn.body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Name) and node.id in original:
                    node.id = original[node.id]
        remapped = {
            f"{COUNTER_STOPS_PREFIX}{original_name}": f"{COUNTER_STOPS_PREFIX}{fn.name}",
            f"{ALIAS_CHECKS_PREFIX}{original_name}": f"{ALIAS_CHECKS_PREFIX}{fn.name}",
            f"{INDEPENDENT_BUFFERS_PREFIX}{original_name}": f"{INDEPENDENT_BUFFERS_PREFIX}{fn.name}",
            f"{MATERIALIZED_DOTS_PREFIX}{original_name}": f"{MATERIALIZED_DOTS_PREFIX}{fn.name}",
        }
        metadata = {remapped.get(k, k): v for k, v in renamed_globals.items()}
        metadata_dict = ast.Dict(
            keys=[ast.Constant(key) for key in metadata],
            values=[ast.Name(id=name, ctx=ast.Load()) for name in metadata.values()],
        )
        for i, decorator in enumerate(fn.decorator_list):
            if (
                isinstance(decorator, ast.Name)
                and decorator.id == self.function_decorator
            ):
                call = ast.Call(
                    func=ast.Name(id=self.function_decorator, ctx=ast.Load()),
                    args=[],
                    keywords=[ast.keyword(arg="metadata", value=metadata_dict)],
                )
                fn.decorator_list[i] = ast.fix_missing_locations(
                    ast.copy_location(call, decorator)
                )
                return
        raise AssertionError("missing Metal device decorator")

    @property
    def constexpr_type(self) -> str:
        return "int"

    @property
    def supports_eager_prepared_call(self) -> bool:
        """Metal does nothing at call time before its generated wrapper.

        Output allocation and the launch both happen inside the wrapper,
        which the prepared call still enters.
        """
        return True

    @property
    def default_launcher_name(self) -> str:
        return "_default_metal_launcher"

    @property
    def library_imports(self) -> dict[str, str]:
        return {
            "math": "import math",
            "torch": "import torch",
            "helion": "import helion",
            "hl": "import helion.language as hl",
            "_default_metal_launcher": (
                "from helion._compiler.metal.metal_launcher"
                " import default_metal_launcher as _default_metal_launcher"
            ),
            "metal_jit": ("from helion._compiler.metal.metal_jit import metal_jit"),
            "_metal_tile_counters": (
                "from helion._compiler.metal.metal_launcher"
                " import tile_counters as _metal_tile_counters"
            ),
        }

    def flat_pid_count_expr(self, count: str) -> str:
        # A run-time size is a 64-bit scalar, so its tile count would be too,
        # and every thread would split its program id by it in emulated
        # 64-bit division. Under 32-bit indexing the split takes the uint
        # program ids of static and 1-D launches: a launchable grid's
        # threadgroups (metal_launcher.MAX_GRID_X) fit. A 64-bit kernel keeps
        # its long program ids, whose tile origins and addresses can pass 2**32.
        from ..compile_environment import CompileEnvironment

        if torch.iinfo(CompileEnvironment.current().index_dtype).bits > 32:
            return count
        return self.cast_expr(count, "uint")

    def index_type_str(self, index_dtype: torch.dtype) -> str:
        return "uint"

    # Signed overflow is undefined in MSL. The lane mask compares the
    # wrapped coordinate as a long, like the endpoints of the range.
    unsigned_lane_offset_type = "ulong"

    def ast_to_dtype_expr(self, expr_str: str, dtype_str: str) -> str:
        # TileStrategy._to_ast converts device-computed range bounds for
        # both the counter and the tile masks. Widen the original value:
        # going through the unsigned thread index type loses negative
        # bounds and truncates int64 loads.
        return self.cast_expr(expr_str, "long" if dtype_str == "uint" else dtype_str)

    def inline_constexpr(self, name: str, value: str) -> str:
        return f"{name} = {value}"

    def cast_expr(self, expr_str: str, dtype_str: str) -> str:
        if dtype_str == "bfloat":
            # Metal's int -> bfloat conversion is ~3.4x slower than int ->
            # float -> bfloat, and rounds once where torch CPU and CUDA round
            # through float (c10's BFloat16 is built from a float only).
            # From a floating type the float step is exact.
            return cast_source("bfloat", cast_source("float", expr_str))
        return cast_source(dtype_str, expr_str)

    host_tunable_math = True

    def sympy_printer_expr(self, expr: sympy.Expr) -> str:
        from .printer import metal_texpr

        return metal_texpr(expr)

    @property
    def rounds_floats_as_floats(self) -> bool:
        return True

    def float_rounding_expr(self, rounding: str, operand: str) -> str:
        # MSL's function, without the cast to long of ``metal_texpr``'s
        # integer rounding. Use ties to even for an ordered sum. +0.0
        # makes a negative zero the +0.0 of the integer.
        if rounding == "round":
            rounding = "rint"
        return f"(metal.{rounding}({operand}) + 0.0)"

    def thread_index(self, axis: int) -> str:
        """The ``tid`` component for a thread axis, rejecting a fourth one.

        Metal provides three.  A kernel wanting more -- a 3-D tile whose
        innermost dimension is also fully sliced, so that it claims an axis of
        its own -- would otherwise index past the end of the ``uint3``, which
        compiles cleanly and returns garbage.

        Records the axis: it is the only source of ``tid`` in loop index code,
        so a free ``hl.arange`` axis it never handed out is the arange's own.
        """
        self._tid_axes.add(axis)
        if axis >= MAX_THREAD_AXES:
            raise exc.BackendUnsupported(
                self.name,
                f"thread axis {axis}: a Metal threadgroup has "
                f"{MAX_THREAD_AXES} dimensions, this kernel needs {axis + 1}",
            )
        return f"tid[{axis}]"

    def lane_index_expr(
        self, offset_var: str, elements_per_thread: int, *, axis: int
    ) -> str:
        return f"{offset_var} + {self.thread_index(axis)} * {elements_per_thread}"

    def lane_offset_expr(self, lane_var: str) -> str:
        return lane_var

    def program_id_expr(self, dim: int, *, index_dtype: str) -> str:
        return f"tgid[{dim}]"

    def grid_index_expr(
        self, offset_var: str, block_size_var: str, dtype: str, *, axis: int
    ) -> str:
        if block_size_var == "1":
            return offset_var
        return f"{offset_var} + {self.thread_index(axis)}"

    def loop_index_expr(
        self, offset_var: str, block_size_var: str, dtype: str, *, axis: int
    ) -> str:
        if block_size_var == "1":
            return offset_var
        return f"{offset_var} + {self.thread_index(axis)}"

    def arange_expr(
        self,
        offsets_var: str,
        lid: str,
        block_size_var: str,
        dtype: str,
        *,
        axis: int = 0,
    ) -> str:
        return (
            f"{offsets_var} = ({lid}) * ({block_size_var}) + {self.thread_index(axis)}"
        )

    def thread_in_tile_mask_expr(
        self, block_size_var: str, *, axis: int = 0
    ) -> str | None:
        return f"{self.thread_index(axis)} < ({block_size_var})"

    def force_tile_mask(self) -> bool:
        # Before ``pre_codegen`` the pass's plans don't exist yet; free
        # aranges claim threads that no strategy owns.
        if not self._mask_elision:
            return True
        return self._uniform_rule() and self._uniform_extent is None

    def _uniform_rule(self) -> bool:
        return self.uniform_masks or not self._per_axis_masks

    def allows_elided_tile_mask(
        self, block_id: int, thread_axis: int | None, thread_extent: int | None
    ) -> bool:
        """The shared rule judges surplus threads by the dispatch's planned
        thread axes, and Metal launches each axis at the largest extent its
        emitted code gives it.  A tile on a thread axis drops its mask only at
        a literal extent, recorded so that ``launcher_keyword_args`` checks
        the launch runs exactly that many threads on the axis: then no thread
        of the tile indexes past it.  A tile on no thread axis indexes the
        same element on every thread."""
        if thread_axis is None or self._uniform_rule():
            return True
        if thread_extent is None:
            return False
        self._elided_masks.append((block_id, thread_axis, thread_extent))
        return True

    def tile_index_inside(
        self,
        block_id: int,
        thread_axis: int | None,
        threads: int,
        lanes: int,
        tile: int,
    ) -> bool:
        """Whether a thread's index within a ``tile``-wide block, its thread
        on ``thread_axis`` (of ``threads``) times ``lanes`` plus its lane,
        surely lies inside the tile, so MPP's staging writes and
        materialization reads need no bound on it (``mpp_matmul._in_tile``).
        Only a wider sibling's surplus threads on the axis index past it.
        Under the uniform rule a tile has none unless its masks are forced;
        under the per-axis rule, when the block's threads times lanes are
        its tile (a block on no thread axis has one thread), recorded like
        an elided mask so that the launch confirms the axis runs exactly
        those threads (``launcher_keyword_args``)."""
        if self.force_tile_mask():
            return False
        if self._uniform_rule():
            return True
        if threads * lanes != tile:
            return False
        return self.allows_elided_tile_mask(block_id, thread_axis, threads)

    def launches_surplus_tile_threads(self) -> bool:
        # Each launch axis takes the largest extent among the strategies that
        # emit it, so a smaller tile on that axis has surplus threads; see the
        # base docstring.
        return True

    def inductor_op_overrides(self) -> InductorOpOverrides:
        from .metal_overrides import MetalOverrides

        return MetalOverrides()

    @property
    def pure_device_calls(self) -> frozenset[str]:
        return PURE_CALLS | MATH_CALLS

    @property
    def device_range_calls(self) -> frozenset[str]:
        # A device loop's statements reach the lane-loop passes as
        # ``for ... in tl.range(...)`` (the Triton printer's form, which
        # ``msl_ast_walker`` prints as a C for loop).
        return frozenset({"tl.range"})

    def parse_op_expression(self, text: str) -> ast.AST:
        # MetalOverrides writes MSL (``a && b``, ``::metal::precise::atan2``,
        # ``static_cast<T>(x)``), which is not Python.
        return convert(parse_msl_expression(text))

    def full_expr(
        self, shape_dims: list[str], value_expr: str, dtype: torch.dtype
    ) -> str:
        metal_type = self.dtype_str(dtype)
        return f"{metal_type}({value_expr})"

    def reduction_acc_init_expr(
        self, shape_dims: list[str], value_expr: str, dtype: torch.dtype
    ) -> str:
        # Must match the width metal/reduction.py casts the incoming value to,
        # or a rolled int8/bool reduction truncates (or saturates) each
        # iteration.  See _metal_acc_dtype.
        return f"{self.acc_type(dtype)}({value_expr})"

    def reshape_expr(self, expr: str, shape: str) -> str:
        return expr

    def broadcast_to_expr(self, expr: str, shape: str) -> str:
        return expr

    def zeros_expr(self, shape: str, dtype: str) -> str:
        return "0"

    def where_expr(self, mask: str, true_val: str, false_val: str) -> str:
        # Must be valid Python for expr_from_string; walker converts to C++ ternary
        return f"({true_val} if {mask} else {false_val})"

    def minimum_expr(self, a: str, b: str) -> str:
        return f"min({a}, {b})"

    def supports_config_key(self, key: str) -> bool:
        """The shared keys Metal implements, and its search surface's own."""
        return key in self._SUPPORTED_CONFIG_KEYS or (
            self.config_spec_extension().supports_key(key)
        )

    def config_spec_extension(self) -> BackendSearchSurface:
        from .search_surface import METAL_SEARCH_SURFACE

        return METAL_SEARCH_SURFACE

    def lane_repeat_read_proof(
        self, renames: Mapping[str, str]
    ) -> (
        Callable[[ast.AST, frozenset[str], frozenset[str], frozenset[str]], bool] | None
    ):
        from ..device_function import DeviceFunction
        from ..host_function import NoCurrentFunction
        from .repeated_loop import prove_repeated_read_peer

        try:
            fn = DeviceFunction.current()
        except NoCurrentFunction:
            return None
        return functools.partial(prove_repeated_read_peer, fn, renames)

    def register_search_surface(
        self, device_ir: DeviceIR, config_spec: ConfigSpec
    ) -> None:
        """:meth:`_register_search_surface`, and whether the kernel's
        ``hl.barrier()`` separates two roots, one per phase
        (``MetalKernelFacts.tile_barrier``, which exposes ``metal_barrier``
        to the search)."""
        from ..compile_environment import CompileEnvironment
        from .lane_alias import register_lane_argument_overlap
        from .row_reduction_heuristic import sibling_tile_loops
        from .search_surface import kernel_facts

        register_lane_argument_overlap(device_ir)
        self._register_search_surface(device_ir, config_spec)
        if [list(phase.roots) for phase in device_ir.phases] == [[0], [1]]:
            config_spec.backend_facts = dataclasses.replace(
                kernel_facts(config_spec), tile_barrier=True
            )
        lane_walk_rows = _lane_walk_rows(device_ir, config_spec)
        if lane_walk_rows:
            config_spec.backend_facts = dataclasses.replace(
                kernel_facts(config_spec), lane_walk_rows=lane_walk_rows
            )
        if slice_reductions := _slice_reductions():
            config_spec.backend_facts = dataclasses.replace(
                kernel_facts(config_spec), slice_reductions=slice_reductions
            )
        atomic_adds, atomic_collisions = _atomic_adds(device_ir)
        if atomic_adds:
            config_spec.backend_facts = dataclasses.replace(
                kernel_facts(config_spec),
                atomic_adds=True,
                atomic_collisions=atomic_collisions,
            )
        if sibling_tile_loops(CompileEnvironment.current(), device_ir):
            config_spec.backend_facts = dataclasses.replace(
                kernel_facts(config_spec), tile_stash=True
            )

    def _register_search_surface(
        self, device_ir: DeviceIR, config_spec: ConfigSpec
    ) -> None:
        """Record the tiles' device loops when the kernel's matmuls lower on
        MPP or fragments (``MetalKernelFacts.thread_loops``: the search fits
        its configs' threads to whole SIMD groups,
        ``search_surface.fit_threads``), from the planner's trials, and
        whether its matmuls lower on fragments too
        (``search_surface.lowers_on_fragments``, which exposes
        ``metal_matmul`` to the search): the planner's fragment trial on
        copies of the graphs, with no block spread over threads.  Then the
        sizes of the tables its fragment elements would read
        (``metal_tabulate_max_entries``), whether SIMD groups can split its
        fragment K loops (``num_warps``), a ``range_num_stages`` slot per
        K loop, for loading its runs' operands a tile ahead, and the blocks
        of the matmuls that stage an operand per K tile
        (``MetalKernelFacts.staged_matmuls``, which the staged-matmul seeds
        read)."""
        from ..compile_environment import CompileEnvironment
        from ..compile_environment import FixedBlockSizeSource
        from ..device_ir import ForLoopGraphInfo
        from ..host_function import HostFunction
        from .coop_layout import mpp_4bit_formats
        from .fragment_mma import FragmentLowering
        from .fragment_mma import can_share
        from .fragment_mma import can_stage
        from .fragment_mma import column_loops
        from .fragment_mma import loads_ahead
        from .fragment_mma import nax_available
        from .fragment_mma import nax_operands
        from .fragment_mma import row_block
        from .fragment_mma import row_split_refusal
        from .fragment_mma import same_16bit_operands
        from .fragment_mma import whole_k
        from .free_arange import free_arange_blocks
        from .mpp_matmul import Graphs
        from .mpp_matmul import has_matmuls
        from .mpp_matmul import nibble_stageable
        from .mpp_matmul import plan_mpp_matmuls
        from .mpp_matmul import rows_unobserved
        from .mpp_registers import takes_register_runs
        from .operand_elements import is_additive_fold
        from .operand_elements import split_refusal
        from .search_surface import FragmentNumStagesSpec
        from .search_surface import MetalKernelFacts
        from .tabulate import table_sizes

        if len(device_ir.phases) > 1:
            # hl.barrier() phases run as tickets of one flat launch; a static
            # persistent split would need every threadgroup co-resident
            # (hl.barrier() itself rules out the other non-flat pid types).
            if "flat" not in config_spec.allowed_pid_types:
                why = config_spec.disallowed_pid_type_reasons.get("flat")
                raise exc.BackendUnsupported(
                    "metal",
                    "hl.barrier(), whose phases run in one flat launch, with "
                    "pid_type='flat' ruled out" + (f" ({why})" if why else ""),
                )
            config_spec.disallow_pid_type(
                "persistent_blocked",
                reason="Metal orders hl.barrier() phases in a flat launch "
                "(metal/ticketed_phases.py)",
            )
        # Metal reads range_num_stages on fragment K loops only, so it keeps
        # their slots alone (Triton's ``tl.range`` hook adds one per loop when
        # triton imports).
        stages = config_spec.range_num_stages
        stages.clear()
        if not has_matmuls(device_ir.graphs):
            return
        # The planner reads the kernel's roots and grids through its
        # HostFunction, which ``lower_to_device_ir`` gives this DeviceIR when
        # it returns: lend it for the trial only, so a lowering that fails
        # later leaves the HostFunction without a half-built IR.
        with HostFunction.current().lent_device_ir(device_ir):
            mpp_graphs = [i.copy() for i in device_ir.graphs]
            try:
                # 4-bit codes as the views an MPP config's K tiles of 32 to
                # 256 read (``_nibble_k``), not as staged operands.
                formats = mpp_4bit_formats(
                    CompileEnvironment.current().device.type == "mps"
                )
                mpp = plan_mpp_matmuls(
                    mpp_graphs,
                    set(),
                    nibble_k=lambda block: formats,
                    centered_nibbles=True,
                )
            except exc.BackendUnsupported:
                mpp = None
            fragment_graphs = [i.copy() for i in device_ir.graphs]
            try:
                # Hoisting on, to find the operands metal_fragment_hoist takes.
                plan = plan_mpp_matmuls(
                    fragment_graphs, set(), FragmentLowering(hoist=True)
                )
            except exc.BackendUnsupported:
                # Reading rounded float32 loads as views must not cost a
                # kernel the fragment search it had with them computed; its
                # configs' passes plan them computed again (``MetalRetry``).
                fragment_graphs = [i.copy() for i in device_ir.graphs]
                try:
                    plan = plan_mpp_matmuls(
                        fragment_graphs,
                        set(),
                        FragmentLowering(hoist=True, narrow=False),
                    )
                except exc.BackendUnsupported:
                    plan = None
            splits = (
                plan is not None
                and split_refusal(plan, fragment_graphs, allow_folded=True) is None
            )
            # Register runs exist under an MPP config only, whose plan decides
            # whether their K loops split (``mpp_registers.register_split``),
            # even where the fragment lowering refuses the kernel.
            register_splits = (
                mpp is not None
                and bool(mpp.by_matmul)
                and split_refusal(mpp, mpp_graphs) is None
            )
            # Every group's op takes a register run, which an MPP config
            # launching one SIMD group splits (``mpp_registers``).
            register_runs = False
            if register_splits:
                assert mpp is not None
                known = Graphs(mpp_graphs)
                register_runs = all(
                    takes_register_runs(g, mpp, known) for g in mpp.by_matmul.values()
                )
            # The plan with every rounded float32 load computed
            # (``FragmentLowering.narrow``), where this plan reads some as
            # the views they round: a config that splits the grid rows takes
            # it, so the row and share facts come from it, and so do the K
            # loops' stage slots, which count as they did before views were
            # read so.
            row_plan, row_graphs = plan, fragment_graphs
            if plan is not None and any(
                o.view is not None and o.narrowed is not None
                for g in plan.by_matmul.values()
                for o in (g.lhs, g.rhs)
            ):
                row_graphs = [i.copy() for i in device_ir.graphs]
                try:
                    row_plan = plan_mpp_matmuls(
                        row_graphs, set(), FragmentLowering(hoist=True, narrow=False)
                    )
                except exc.BackendUnsupported:
                    row_plan = None
            row_splits = (
                row_plan is not None and row_split_refusal(row_plan, row_graphs) is None
            )
            free = free_arange_blocks()
        # The MPP matmuls that stage an operand per K tile, which the staged
        # matmul heuristic seeds tall tiles for.
        nibble_groups = (
            ()
            if mpp is None
            else tuple(g for g in mpp.by_matmul.values() if nibble_stageable(g))
        )
        env = CompileEnvironment.current()
        launch_facts = MetalKernelFacts(
            scalar_matmuls=True,
            staged_matmuls=() if mpp is None else _staged_matmuls(mpp),
            mpp_unstaged=mpp is not None
            and len(mpp.by_matmul) == len(config_spec.matmul_facts)
            and not any(
                op.staged or (op.view is not None and op.view.centered)
                for g in mpp.by_matmul.values()
                for op in (g.lhs, g.rhs)
            ),
            register_runs=register_runs,
            nibble_matmuls=tuple(
                (g.m_block, g.n_block, g.k_block) for g in nibble_groups
            ),
            nibble_extents=tuple(
                (
                    ms
                    if isinstance(ms := env.block_sizes[g.m_block].size, int)
                    else None,
                    ns
                    if isinstance(ns := env.block_sizes[g.n_block].size, int)
                    else None,
                    rows_unobserved(g),
                )
                for g in nibble_groups
            ),
            nibble_centered=bool(nibble_groups)
            and all(
                g.rhs.view is not None and g.rhs.view.centered for g in nibble_groups
            ),
        )
        reductions = any(
            info.reduction for info in CompileEnvironment.current().block_sizes
        )
        lowered = [p for p in (mpp, plan) if p is not None and p.by_matmul]
        if lowered and not (free or reductions):
            # The launch's SIMD groups run the matmuls: the search fits its
            # configs' threads to them (``search_surface.fit_threads``).  Only
            # where the tiles take their threads by ``thread_counts`` alone:
            # reduction and free hl.arange axes reserve threads first
            # (``_config_with_reduction_thread_budget``).
            tunable = set(config_spec.num_threads.valid_block_ids())

            def literal(block_ids: Sequence[int]) -> int:
                # Literal-size tiles take one thread per element
                # (``_config_with_auto_threads_shrunk``'s ``fixed``).
                env = CompileEnvironment.current()
                sizes = [
                    static_extent(source.value)
                    for b in block_ids
                    if b not in tunable
                    and isinstance(
                        source := env.block_sizes[b].block_size_source,
                        FixedBlockSizeSource,
                    )
                ]
                return math.prod(size for size in sizes if size is not None)

            grid_ids = [b for ids in device_ir.grid_block_ids for b in ids]
            loops = [tuple(b for b in grid_ids if b in tunable)]
            literals = [literal(grid_ids)]
            for info in device_ir.graphs:
                if isinstance(info, ForLoopGraphInfo):
                    loop = tuple(b for b in info.block_ids if b in tunable)
                    if loop and loop not in loops:
                        loops.append(loop)
                        literals.append(literal(info.block_ids))
            # launch_threads multiplies the loops' threads together, as one
            # nest: the grid and one device loop in it.  A kernel's roots are
            # cases of one launch, each with its own tiles, and sibling loops
            # don't nest, so those kernels get no fit (follow-up).
            if any(loops) and len(device_ir.grid_block_ids) == 1 and len(loops) <= 2:
                launch_facts = dataclasses.replace(
                    launch_facts,
                    thread_loops=tuple(loops),
                    literal_threads=tuple(literals),
                    reduced_after_loop=frozenset(
                        blocks_reduced_after_loop(device_ir) & tunable
                    ),
                )
        launch_facts = dataclasses.replace(
            launch_facts,
            register_splits=register_splits and bool(launch_facts.thread_loops),
        )
        config_spec.backend_facts = launch_facts
        if plan is None:
            return
        groups = list(plan.by_matmul.values())
        blocks = tuple(sorted({group.k_block for group in groups}))
        # A K loop loads its runs' operands a tile ahead only for a carried
        # accumulator's run: a run per K tile (a per-K-tile product)
        # declares its fragments in the loop body (``prefetch_loads``).
        carried = {g.k_block for g in groups if g.levels}
        # A slot per carried K loop that can load a tile ahead
        # (``fragment_mma.codegen_fragment_run`` checks each run's loop under it):
        # one between known bounds (``loads_ahead``) does at any config; one
        # between bounds known only at runtime does only through its tile
        # copies (``fragment_mma.pipeline_tile_copies``), under
        # ``metal_fragment_stage``, where each run in it has a side it can
        # stage and no side loading per lane (a view it can't stage, or a
        # hoisted one, which loads per lane where hoisting is off).
        bounds = _loop_bounds(device_ir)

        pipe_groups = groups if row_plan is None else list(row_plan.by_matmul.values())

        def tiles_pipe(block: int) -> bool:
            runs = [g for g in pipe_groups if g.k_block == block]
            return all(
                any(can_stage(g, side) for side in (0, 1))
                and all(
                    can_stage(g, side) or operand.elements is not None
                    for side, operand in enumerate((g.lhs, g.rhs))
                )
                for g in runs
            )

        known = {b for b in carried if b in bounds and loads_ahead(*bounds[b])}
        tile_pipes = {b for b in carried - known if tiles_pipe(b)}
        # The row block and its static extent, which an op over it cuts the
        # block to (``mpp_matmul.op_dims``).
        rows = None
        if row_splits:
            assert row_plan is not None
            rows = row_block(row_plan)
        row_extent = (
            None
            if rows is None
            else CompileEnvironment.current().block_sizes[rows].size
        )
        if blocks:
            # The nodes the matmuls compute from, where fragment elements
            # would read tables.
            inputs: set[torch.fx.Node] = set()
            todo = [group.matmul for group in plan.by_matmul.values()]
            while todo:
                for node in todo.pop().all_input_nodes:
                    if node not in inputs:
                        inputs.add(node)
                        todo.append(node)
            config_spec.backend_facts = dataclasses.replace(
                launch_facts,
                fragment_matmuls=True,
                table_sizes=frozenset(table_sizes(inputs)),
                fragment_splits=splits,
                fragment_blocks=tuple(
                    (g.m_block, g.n_block, g.k_block)
                    for g in plan.by_matmul.values()
                    if g.levels
                    or (
                        g.fold is not None
                        and is_additive_fold(g.fold, allow_float_bits=True)
                    )
                ),
                fragment_k_factor=max(
                    (
                        g.k_factor
                        for g in plan.by_matmul.values()
                        if g.levels
                        or (
                            g.fold is not None
                            and is_additive_fold(g.fold, allow_float_bits=True)
                        )
                    ),
                    default=1,
                ),
                fragment_column_loops=column_loops(plan),
                fragment_row_block=rows,
                fragment_row_extent=row_extent if isinstance(row_extent, int) else None,
                fragment_staging=any(
                    can_stage(g, side)
                    for g in plan.by_matmul.values()
                    for side in (0, 1)
                ),
                # Sharing needs split rows (``metal_fragment_share``).
                fragment_sharing=row_plan is not None
                and any(can_share(g) for g in row_plan.by_matmul.values()),
                fragment_share_rows=None if row_plan is None else _share_rows(row_plan),
                fragment_share_tiles=()
                if row_plan is None
                else tuple(
                    (g.n_block, None if whole_k(g) else g.k_block, g.k_factor)
                    for g in row_plan.by_matmul.values()
                ),
                tile_pipelined_loops=frozenset(tile_pipes),
                fragment_hoists=any(
                    o.hoist is not None
                    for g in plan.by_matmul.values()
                    for o in (g.lhs, g.rhs)
                ),
                fragment_nax=nax_available() and nax_operands(plan.by_matmul.values()),
                fragment_native_dtype=any(
                    same_16bit_operands(g)
                    and not any(o.elements is not None for o in (g.lhs, g.rhs))
                    for g in plan.by_matmul.values()
                ),
            )
            for block in blocks:
                if block in known or block in tile_pipes:
                    stages.append(FragmentNumStagesSpec([block]))

    @property
    def kernels_sync_across_ranks(self) -> bool:
        # An MPS kernel takes no part in a process group: it has no
        # symmetric memory, and its barrier orders one launch's phases.
        return False

    def barrier_allows_pid_type(self, pid_type: str) -> bool:
        # ``hl.barrier()`` phases run in order inside one flat launch: each
        # threadgroup takes an atomic ticket as its program id and waits for
        # the previous phase, or, where each phase-1 tile reads only its own
        # tile's phase-0 output, the task completing a tile runs its phase-1
        # task (``metal/ticketed_phases.py``, ``metal/tile_completion.py``).
        return pid_type == "flat"

    def validate_codegen_config(
        self, env: CompileEnvironment, device_ir: DeviceIR, config: Config
    ) -> None:
        # A config that names another pid type for a barrier kernel is told
        # the one it can have, where the generic check would ask for a
        # persistent one, which Metal can't order phases under.
        if len(device_ir.phases) > 1 and config.pid_type != "flat":
            raise exc.InvalidConfig(
                "hl.barrier() on Metal runs its phases in one flat launch: use "
                f"pid_type='flat' (got '{config.pid_type}')"
            )

    def default_num_sm_multiplier(self) -> int:
        # A threadgroup doesn't fill an Apple GPU core.  On an M4 Pro (16
        # cores), persistent matmul and attention tiles ran about 3x slower at
        # one threadgroup per core than at four, 2 per core left most of the
        # matmul gain on the table, and 8 slowed memory-bound kernels.
        return 4

    # ------------------------------------------------------------------
    # Reductions.  See ``metal/reduction.py`` for the emitters and
    # ``metal/msl_reduction.py`` for the device-side helpers.
    # ------------------------------------------------------------------

    def max_reduction_threads(self) -> int | None:
        return MAX_THREADS_PER_THREADGROUP

    @property
    def walks_wide_persistent_reductions(self) -> bool:
        # A persistent dimension its threads cannot cover walks the rest in
        # a lane loop (``MetalPersistentReductionStrategy.serialize_lanes``),
        # which a reduction folds; a fold it cannot show correct, or a row of
        # runtime extent, is refused with BackendUnsupported
        # (``create_reduction_strategy``), and that config renders with the
        # row rolled as before (``BoundKernel.render_rolled_fallback``).
        return True

    def rolls_topk(self) -> bool:
        # metal/topk.py keeps each thread's selection across a rolled loop's
        # chunks and merges it after the loop. Only a static extent proves
        # each position fits the selection's uint index below its sentinel.
        from ..compile_environment import CompileEnvironment

        return CompileEnvironment.current().settings.static_shapes

    def autotune_grid_policy(self, config_spec: ConfigSpec) -> AutotuneGridPolicy:
        """Leave grid block sizes unfloored: candidates are screened on their
        work per threadgroup instead (``autotune_config_is_viable``, see
        ``metal/grid_budget.py``).

        The shared per-axis floor caps a root grid's program count.  On Apple
        GPUs few-row matmuls and GEMVs win at one or two output columns per
        threadgroup, tens of thousands of threadgroups, where the floor
        allowed no fewer than eight columns.
        """
        return AutotuneGridPolicy(raise_independent_axis_block_size_minimums=False)

    def rewrite_device_ir(
        self,
        stage: DeviceIRStage,
        func: HostFunction | None,
        device_ir: DeviceIR,
        analysis: DeviceIRAnalysis | None = None,
    ) -> None:
        if stage is DeviceIRStage.BEFORE_RANDOM_OPS:
            from .random_ops import rewrite_explicit_rand

            for graph in device_ir.graphs:
                rewrite_explicit_rand(graph.graph)
        elif stage is DeviceIRStage.AFTER_ANALYSIS:
            # Imported here: the backend registry imports this module while
            # compile_environment loads, and grid_budget imports
            # autotuner.config_spec, which reaches the registry again
            # (autotuner -> runtime -> autotuner_heuristics).
            from ..compile_environment import CompileEnvironment
            from .grid_budget import root_trips

            assert analysis is not None
            env = CompileEnvironment.current()
            self._grid_roots = root_trips(device_ir, analysis, env.config_spec, env)

    def autotune_config_is_viable(
        self, config_spec: ConfigSpec, config: Config
    ) -> bool:
        from .grid_budget import config_is_viable  # the cycle above

        return config_is_viable(config_spec, config, self._grid_roots)

    def emit_completed_matmul_sum(
        self, ctx: LoweringContext, node: torch.fx.Node
    ) -> ast.AST | None:
        """A fragment plan's row reduction of a matmul result, which its
        lanes fold in registers (``fragment_lines``); None for any other
        reduction."""
        if self.mpp_plan is None or node not in self.mpp_plan.line_reds:
            return None
        from .fragment_lines import codegen_line_reduce

        return codegen_line_reduce(ctx, node)

    def codegen_node(self, interp: GraphInterpreter, node: torch.fx.Node) -> object:
        """A fragment plan's register values (a row value, its seed, a held
        element value) record their Metal types (``fragment_lines``)."""
        if self.mpp_plan is None:
            return NotImplemented
        from .fragment_lines import codegen_slot

        return codegen_slot(interp, node)

    def retry_policy(self) -> RetryPolicy:
        from .mask_elision import MetalRetry

        return MetalRetry()

    def new_device_state(self, config: Config) -> dict[tuple[str, str], bool]:
        # The storage pairs this shader's launch checks
        # (``lane_reduction.AliasChecks``).
        return {}

    def finalize_kernel_def(
        self,
        fn_def: ast.FunctionDef,
        prefix: list[ast.stmt],
        ctx: DeviceBodyContext,
    ) -> list[ast.stmt]:
        """A pass whose MPP plan stages loads before their loops, which its
        ops could read as device views, asks for another pass that reads them
        so (``InvariantStagingOverBudget``) when its threadgroup buffers
        can't fit the threadgroup memory and would without those tiles: a
        tile kept for the whole loop should not be what keeps larger tiles
        from fitting.  One whose row values in registers take exchanges
        that leave too little asks for a pass without them
        (``MppLinesUnavailable``), as before they were kept so.  A fragment
        pass that read rounded float32 loads as their views, whose buffers
        MSL assembly would not fit, is refused here, so that ``MetalRetry``
        generates it again with them computed, as they staged no tile before
        they were views.  A pass that
        reads loads at the op names their tensors
        (``INVARIANT_VIEWS_GLOBAL``): ``metal_jit`` refuses a call where one
        shares its storage with a tensor the kernel writes.  The operands the
        plan staged for their run-time strides go to ``metal_jit`` too
        (``RUNTIME_STRIDES_GLOBAL``), for the refusals that staging causes."""
        from ..device_function import TensorArg
        from .lane_reduction import record_alias_checks
        from .loop_counter import mark_persistent_range
        from .loop_counter import record_counter_stops
        from .metal_jit import assembled_buffers_fit
        from .metal_jit import check_materialized_dot_body
        from .metal_jit import fragment_tile_bytes
        from .metal_jit import least_threadgroup_bytes
        from .mpp_matmul import INVARIANT_VIEWS_GLOBAL
        from .mpp_matmul import MATERIALIZED_DOTS_PREFIX
        from .mpp_matmul import RUNTIME_STRIDES_GLOBAL
        from .mpp_matmul import metal_unsupported
        from .repeated_loop import register_independent_buffers
        from .repeated_loop import register_repeated_stores

        mark_persistent_range(ctx.device_function.pid, fn_def)
        record_counter_stops(ctx.device_function, fn_def)
        disjoint = ctx.device_function.proven_disjoint_tensor_pairs()
        register_independent_buffers(ctx.device_function, fn_def, disjoint)
        register_repeated_stores(ctx.device_function, fn_def, disjoint)
        record_alias_checks(ctx.device_function, fn_def)
        plan = self.mpp_plan
        if plan is None:
            return []
        statements = ctx.device_function.codegen.module_statements
        if plan.runtime_strides:
            statements.append(
                statement_from_string(
                    f"{RUNTIME_STRIDES_GLOBAL} = {plan.runtime_strides!r}"
                )
            )
        if self.invariant_views:
            names = sorted(
                {
                    ctx.device_function.tensor_arg(view.tensor).name
                    for view in plan.invariant_views()
                }
            )
            if names:
                statements.append(
                    statement_from_string(
                        f"{INVARIANT_VIEWS_GLOBAL} = {tuple(names)!r}"
                    )
                )
        if plan.materialized_dots:
            check_materialized_dot_body(
                fn_def.body,
                statements,
                self._launch_dims(),
                {
                    a.name: a.fake_value.dtype
                    for a in ctx.sorted_arguments
                    if isinstance(a, TensorArg)
                },
            )
            statements.append(
                statement_from_string(f"{MATERIALIZED_DOTS_PREFIX}{fn_def.name} = True")
            )
        tiles = set() if self.invariant_views else plan.invariant_tiles()
        # The line reductions' exchanges, which MSL emission declares, count
        # too (``mpp_lines.publish_lines``).
        exchange = plan.line_exchange_bytes
        # The fragment runs' tiles reach the body only inside the run markers,
        # so they go in as reserved bytes beside the exchanges, and the rest
        # is sized as MSL assembly sizes it at this launch.
        if self.mpp_plan_views and not assembled_buffers_fit(
            fn_def.body,
            statements,
            self._launch_dims(),
            fragment_tile_bytes(fn_def.body, statements) + exchange,
        ):
            raise metal_unsupported(
                "the threadgroup buffers, with rounded float32 loads read as views, "
                f"would not fit the threadgroup memory (max {MAX_THREADGROUP_MEMORY_BYTES})"
            )
        if not tiles and not exchange:
            return []
        staged = least_threadgroup_bytes(fn_def.body, statements) + exchange
        if (
            tiles
            and staged
            > MAX_THREADGROUP_MEMORY_BYTES
            >= least_threadgroup_bytes(fn_def.body, statements, tiles) + exchange
        ):
            raise InvariantStagingOverBudget(
                f"MPP staging with loads staged before their loops needs {staged} "
                f"bytes of threadgroup memory (max {MAX_THREADGROUP_MEMORY_BYTES})"
            )
        # ``metal_jit`` sizes the scratch at MSL assembly, past any retry:
        # beside an exchange, size it as it will, at this launch.
        if exchange and staged > MAX_THREADGROUP_MEMORY_BYTES:
            raise MppLinesUnavailable(
                f"MPP staging and row exchanges need {staged} bytes of threadgroup "
                f"memory (max {MAX_THREADGROUP_MEMORY_BYTES})"
            )
        if exchange and not assembled_buffers_fit(
            fn_def.body, statements, self._launch_dims(), exchange
        ):
            raise MppLinesUnavailable(
                f"the threadgroup buffers MSL assembly sizes, beside {exchange} "
                "bytes of row exchanges, may not fit the threadgroup memory "
                f"(max {MAX_THREADGROUP_MEMORY_BYTES})"
            )
        return []

    def pre_codegen(
        self,
        graphs: list[GraphInfo],
        config: Config,
        tile_strategy: TileStrategyDispatch,
    ) -> None:
        from ..compile_environment import CompileEnvironment
        from ..device_function import DeviceFunction
        from ..host_function import HostFunction
        from ..node_masking import mask_bare_dot_operands
        from .fragment_lines import MPP_LINES
        from .fragment_lines import has_row_reductions
        from .fragment_mma import FragmentLowering
        from .fragment_mma import row_split_refusal
        from .free_arange import check_free_lanes
        from .free_arange import plan_free_aranges
        from .literal_dims import reject_literal_dims
        from .mpp_matmul import MppPlan
        from .mpp_matmul import metal_unsupported
        from .mpp_matmul import nibble_stageable
        from .mpp_matmul import plan_mpp_matmuls
        from .mpp_matmul import planned
        from .mpp_matmul import reads_narrowed_views
        from .mpp_registers import REGISTER_LOWERING
        from .mpp_registers import register_split
        from .mpp_support import mpp_available
        from .operand_elements import split_refusal
        from .positional_rebind import reject_positional_rebinds
        from .reduction import plan_reduced_tile_axes
        from .repeated_blocks import plan_repeated_blocks
        from .search_surface import METAL_BARRIER_CHOICES
        from .search_surface import fragment_split
        from .search_surface import kernel_facts
        from .search_surface import matmul_choices
        from .search_surface import metal_barrier
        from .search_surface import metal_fragment_hoist
        from .search_surface import metal_fragment_native_dtype
        from .search_surface import metal_fragment_row_split
        from .search_surface import metal_fragment_share
        from .search_surface import metal_fragment_stage
        from .search_surface import metal_matmul
        from .search_surface import metal_mpp_stage_buffers
        from .search_surface import metal_mpp_stage_nibbles
        from .search_surface import mpp_one_simdgroup
        from .ticketed_phases import add_phase_state
        from .ticketed_phases import is_phased_launch
        from .tile_completion import plan_tile_completion

        reject_positional_rebinds(graphs)
        reject_literal_dims(graphs, config)
        plan_repeated_blocks(graphs, tile_strategy)
        plan_reduced_tile_axes(graphs, tile_strategy)
        self._tid_axes = set()
        self.free_arange_plan = plan_free_aranges(graphs, config, tile_strategy)
        threaded = {
            block
            for block in range(len(CompileEnvironment.current().block_sizes))
            if (tile_strategy.thread_extent_for_block_id(block) or 1) > 1
        }
        self.mpp_plan_narrow = self.mpp_plan_views = False
        if metal_matmul(config) == "scalar":
            # Every matmul lowers on the scalar contraction (matmul_ops).
            self.mpp_plan = MppPlan()
        else:
            # MatmulFallback reads whether a failed pass's planner raised.
            self.mpp_plan_refused = True
            self.mpp_plan_narrow = (
                metal_matmul(config) == "fragment"
                and metal_fragment_row_split(config) == 1
                and not metal_fragment_share(config)
                and not self.fragment_views_off
            )
            # MPP builds the computed operands of ops one SIMD group runs in
            # registers (``mpp_registers``), which decides per group at codegen.
            self.mpp_plan = plan_mpp_matmuls(
                graphs,
                threaded,
                FragmentLowering(
                    hoist=metal_fragment_hoist(config),
                    share=metal_fragment_share(config),
                    narrow=self.mpp_plan_narrow,
                )
                if metal_matmul(config) == "fragment"
                else None,
                functools.partial(_widen_k, config),
                REGISTER_LOWERING if metal_matmul(config) == "mpp" else None,
                self.invariant_views,
                functools.partial(_nibble_k, config),
                # Row values over MPP ops' rows in registers (``mpp_lines``),
                # unless a pass found their layout keeps none.
                MPP_LINES
                if metal_matmul(config) == "mpp"
                and not self.mpp_lines_off
                and has_row_reductions(graphs)
                else None,
                functools.partial(_once_k, config),
                centered_nibbles=(
                    metal_matmul(config) == "mpp"
                    and metal_mpp_stage_nibbles(config) in (1, 3)
                ),
                allow_materialized_dots=not self.materialized_dots_off,
                allow_mpp_carry=not self.mpp_carry_off,
            )
            self.mpp_plan_refused = False
            self.mpp_plan_views = self.mpp_plan_narrow and reads_narrowed_views(
                self.mpp_plan
            )
            if (
                metal_mpp_stage_nibbles(config)
                and metal_matmul(config) == "mpp"
                and self.mpp_plan.by_matmul
            ):
                if not any(nibble_stageable(g) for g in self.mpp_plan.groups()):
                    raise metal_unsupported(
                        "metal_mpp_stage_nibbles: no MPP matmul reads a 4-bit "
                        "view of signed (two's-complement or centered) codes "
                        "beside an int8 operand"
                    )
                self.mpp_plan.stage_nibbles = metal_mpp_stage_nibbles(config)
                self.mpp_plan.stage_buffers = metal_mpp_stage_buffers(config)
            # The device matters: render_msl generates MSL from CPU tensors
            # without compiling it, where MPP's headers are never needed and
            # the MPS version query is unavailable.
            if (
                metal_matmul(config) == "mpp"
                and self.mpp_plan.by_matmul
                and not mpp_available(CompileEnvironment.current().device)
            ):
                others = [
                    repr(choice)
                    for choice in matmul_choices(
                        CompileEnvironment.current().config_spec
                    )
                    if choice != "mpp"
                ]
                raise metal_unsupported(
                    "MPP matmul lowering is unavailable on this device; use "
                    f"metal_matmul={' or '.join(others)}"
                )
        if metal_matmul(config) == "mpp":
            # A config whose tiles take one SIMD group splits its register
            # runs' K loops over its num_warps SIMD groups where they all
            # take one, else keeps its one SIMD group (``register_split``);
            # only in a kernel whose launch normalization sees as codegen
            # does (``register_splits``), and at counts all explicit
            # (``mpp_one_simdgroup``), where normalization gave a config that
            # leaves num_warps out one SIMD group.
            split = 1
            spec = CompileEnvironment.current().config_spec
            if kernel_facts(spec).register_splits and mpp_one_simdgroup(
                spec, config.config
            ):
                split = register_split(
                    config,
                    self.mpp_plan,
                    graphs,
                    math.prod(tile_strategy.thread_block_dims()),
                )
        else:
            split = fragment_split(CompileEnvironment.current().config_spec, config)
            if split > 1 and self.mpp_plan.by_matmul:
                refusal = split_refusal(self.mpp_plan, graphs, allow_folded=True)
                if refusal is not None:
                    raise metal_unsupported(
                        f"a fragment K loop split over {split} SIMD groups "
                        f"(num_warps={split}): {refusal}; use num_warps=1"
                    )
        if split > 1 and self.mpp_plan.by_matmul:
            self.mpp_plan.split = split
        if metal_fragment_native_dtype(config) and self.mpp_plan.by_matmul:
            self.mpp_plan.native_fragment_dtype = True
        row_split = metal_fragment_row_split(config)
        if row_split > 1 and self.mpp_plan.by_matmul:
            refusal = (
                "SIMD groups split the K loops (num_warps)"
                if split > 1
                else row_split_refusal(self.mpp_plan, graphs)
            )
            if refusal is not None:
                raise metal_unsupported(
                    f"fragment grid rows split over {row_split} SIMD groups "
                    f"(metal_fragment_row_split={row_split}): {refusal}"
                )
            self.mpp_plan.row_split = row_split
        if metal_fragment_share(config) and self.mpp_plan.by_matmul:
            if not any(g.share for g in self.mpp_plan.groups()):
                raise metal_unsupported(
                    "metal_fragment_share: no fragment matmul has a computed rhs "
                    "beside a device-view lhs for the SIMD groups to share"
                )
            if self.mpp_plan.row_split == 1:
                raise metal_unsupported(
                    "metal_fragment_share shares the rhs among the SIMD groups "
                    "that split the rows: it needs metal_fragment_row_split > 1"
                )
        if metal_fragment_stage(config) and self.mpp_plan.by_matmul:
            if split > 1:
                raise metal_unsupported(
                    "fragment operands staged in threadgroup memory "
                    f"(metal_fragment_stage) under a K loop split over {split} "
                    f"SIMD groups (num_warps={split}); use num_warps=1"
                )
            self.mpp_plan.stage = True
        check_free_lanes(
            self.free_arange_plan, self.mpp_plan, graphs, self._fragment_tiles
        )
        # An MPP op reads its K tile up to the live length, and a fragment grid
        # takes 0 past it. Only the scalar contraction needs the masks.
        mask_bare_dot_operands(graphs, reads_live_k=planned)
        self._mask_elision = not self.free_arange_plan
        self._elided_masks = []
        self._uniform_extent = self._uniform_thread_extent(tile_strategy)
        # MPP's staging and materialization bound a block's index within its
        # tile under the per-axis rule too (``tile_index_inside``).  Fragment
        # runs keep the uniform rule: on an M5 Max, held_bfloat's 64 x 64 x 32
        # fragment tile on 4 x 8 threads stores wrong values once its
        # always-true store masks drop, or under any guard the compiler can
        # fold, and right ones under the masks' index bounds alone
        # (TestFragmentNax.test_held).
        self._per_axis_masks = not (
            self.mpp_plan is not None
            and self.mpp_plan.by_matmul
            and self.mpp_plan.fragment is not None
        )
        device_ir = HostFunction.current().device_ir
        self._phase_state = (
            add_phase_state(DeviceFunction.current(), len(device_ir.phases))
            if is_phased_launch(device_ir, config)
            else None
        )
        self._tile_completion = (
            plan_tile_completion(device_ir, config)
            if self._phase_state is not None
            and metal_barrier(config) == METAL_BARRIER_CHOICES[0]
            else None
        )
        self._root_dims = []

    def rewrite_lowered_root(
        self, codegen: GenerateAST, grid_state: DeviceGridState, body: list[ast.AST]
    ) -> bool:
        # Record the root's thread layout and start the next root's from
        # scratch: the launch is built from the roots' layouts
        # (``_launch_dims``), and a root laid out in fewer threads than the
        # launch keeps its surplus threads from writing
        # (``multi_root.guard_surplus_stores``).  Until the last root is
        # done, ``max_thread_block_dims`` holds the current root's layout
        # (``launch_axis_sizes`` adds the earlier roots');
        # ``after_device_codegen`` sets it back to the launch's block.
        codegen._record_thread_axis_sizes(grid_state.thread_axis_sizes)
        codegen._record_thread_axis_sizes(codegen.active_thread_axis_sizes())
        x, y, z = codegen.max_thread_block_dims
        self._root_dims.append((x, y, z))
        codegen.max_thread_block_dims = [1, 1, 1]
        return False

    def launch_axis_sizes(self, codegen: GenerateAST) -> dict[int, int]:
        """The launch's thread count along each axis as far as the kernel
        has claimed it: ``codegen.launch_thread_axis_sizes()``, which sees
        the current root's loops and free ``hl.arange`` dims, with the
        layouts of the roots already lowered, which
        :meth:`rewrite_lowered_root` takes out of ``max_thread_block_dims``."""
        sizes = codegen.launch_thread_axis_sizes()
        for dims in self._root_dims:
            for axis, size in enumerate(dims):
                sizes[axis] = max(sizes.get(axis, 1), size)
        return sizes

    def after_device_codegen(
        self, codegen: GenerateAST, host: HostFunction, config: Config
    ) -> None:
        from ..device_function import TensorArg
        from .atomic_ops import guard_atomic_adds
        from .lane_reduction import add_alias_check
        from .multi_root import guard_root
        from .multi_root import guard_roots
        from .multi_root import record_repeated_reads
        from .multi_root import write_updates_once
        from .reduction_strategy import MetalPersistentReductionStrategy
        from .ticketed_phases import order_phases

        if not self._root_dims:
            return
        launch = self._launch_dims()
        codegen.max_thread_block_dims = list(launch)
        if len(self._root_dims) == 1:
            self._reject_oversized_launch(launch)
            # An in-place update that the root's own threads repeat lands once.
            function = codegen.device_function
            guard_atomic_adds(function, launch)
            prove_store_owners = any(
                isinstance(strategy, MetalPersistentReductionStrategy)
                and strategy.folds_beside_slices
                for strategy in function.tile_strategy.strategies
            )
            guarded = guard_root(
                function, launch, prove_store_owners=prove_store_owners
            )
            write_updates_once([cast("list[ast.stmt]", function.body)], guarded)
            record_repeated_reads(function, guarded)
            if guarded.apart:
                renames = function.variable_renames()
                params = {
                    renames.get(arg.name, arg.name)
                    for arg in function.arguments
                    if isinstance(arg, TensorArg)
                }
                # A pair codegen proves apart (an allocation of the kernel's
                # own) needs no check; a name that is no buffer argument is no
                # memory a caller passes.
                disjoint = {
                    frozenset(renames.get(name, name) for name in pair)
                    for pair in function.proven_disjoint_tensor_pairs()
                }
                checks = cast("dict[tuple[str, str], bool]", function.backend_state)
                for target, other in sorted(guarded.apart):
                    if other in params and frozenset((target, other)) not in disjoint:
                        add_alias_check(checks, target, other, strict=True)
            return
        # Roots whose automatic counts were each fitted alone can launch more
        # threads together, on different axes, than the budget the kernel
        # had when they were counted together: generated again so
        # (``RootsOverLaunch``).
        if (
            self.roots_apart_differ
            and not self.joint_roots
            and math.prod(launch) > self._thread_budget
        ):
            raise RootsOverLaunch(
                f"roots laid out in {self._root_dims} threads share a "
                f"{list(launch)} launch, more than the {self._thread_budget} "
                "threads they were fitted to"
            )
        # Each root fits a threadgroup, but their per-axis maximum need not:
        # refuse here rather than when Metal builds the pipeline.  A phased
        # launch that lays each root out anew fits (``relayout_roots``).
        self._reject_oversized_launch(launch)
        if self._phase_state is not None:
            order_phases(
                codegen,
                self._phase_state,
                self._root_dims,
                self._matmuls_own_axes(),
                launch,
                self._tile_completion,
            )
            return
        # A narrower root with an MPP or fragment matmul, which no store
        # guard reaches, keeps its stores; an in-place update a root's threads
        # repeat lands once.
        bodies, guarded = guard_roots(
            codegen.device_function, self._root_dims, [launch] * len(self._root_dims)
        )
        write_updates_once(bodies, guarded)
        record_repeated_reads(codegen.device_function, guarded)

    def _reject_oversized_launch(self, launch: tuple[int, int, int]) -> None:
        """Refuse a launch over Metal's threadgroup limit.  Sibling loops, like
        roots, can each fit while their per-axis maximum doesn't."""
        if math.prod(launch) <= MAX_THREADS_PER_THREADGROUP:
            return
        roots = (
            f"roots laid out in {self._root_dims} threads share "
            if len(self._root_dims) > 1
            else ""
        )
        raise exc.BackendUnsupported(
            self.name,
            f"{roots}a {list(launch)} launch, more than "
            f"{MAX_THREADS_PER_THREADGROUP} threads per threadgroup; lower "
            f"num_threads or block_sizes{budget_note()}",
        )

    def _per_tile_cases(self, fn: DeviceFunction) -> tuple[Any, Any] | None:
        """The two roots of ``fn`` if it launches per tile
        (``ticketed_phases.order_phases``)."""
        from .ticketed_phases import per_tile_cases

        if self._tile_completion is None:
            return None
        return per_tile_cases(fn.pid, self._tile_completion)

    def transform_launch_grid(self, fn: DeviceFunction, grid_expr: ast.AST) -> ast.AST:
        """A per-tile phased launch runs phase 0's tasks only
        (``ticketed_phases._complete_per_tile``)."""
        cases = self._per_tile_cases(fn)
        if cases is not None:
            first = cases[0].total_pids_expr(is_device=False)
            assert self._tile_completion is not None
            if self._tile_completion.may_be_empty:
                # No phase-0 task: phase 1's tasks run in their own case.
                second = cases[1].total_pids_expr(is_device=False)
                return expr_from_string(f"(({first}) or ({second}),)")
            return expr_from_string(f"({first},)")
        return grid_expr

    def transform_host_arg(
        self, arg: Argument, host_str: str, tensor_host_args: list[str]
    ) -> str:
        """Prepare host values for Metal's scalar and phased launch arguments."""
        from ..device_function import DeviceFunction
        from ..device_function import SymbolArgument
        from ..program_id import _compile_device_str
        from .ticketed_phases import per_tile_state

        if isinstance(arg, SymbolArgument) and any(
            value is arg and expr.is_Relational
            for expr, value in DeviceFunction.current()._expr_args.items()
        ):
            # A comparison lifted with a quotient is a Python bool.
            # Metal binds runtime scalars by value as long or float.
            return f"1 if ({host_str}) else 0"
        if arg.name == self._phase_state:
            cases = self._per_tile_cases(DeviceFunction.current())
            if cases is not None:
                fn = DeviceFunction.current()
                return per_tile_state(
                    fn.name,
                    _compile_device_str(),
                    cases[1].total_pids_expr(is_device=False),
                )
        return host_str

    def _launch_dims(self) -> tuple[int, int, int]:
        """The threadgroup of the launch: a phased one's
        (``ticketed_phases.launch_dims``), else the per-axis maximum of the
        roots' thread layouts (``rewrite_lowered_root``, which every root
        reaches: Metal has no root emitters)."""
        from .multi_root import axis_max
        from .ticketed_phases import launch_dims

        if self._phase_state is not None:
            return launch_dims(self._root_dims, self._matmuls_own_axes())
        return axis_max(self._root_dims)

    def _matmuls_own_axes(self) -> bool:
        """Whether this config's codegen lowers matmuls on MPP or fragments
        (``pre_codegen``'s plan): they run on the launch's own thread axes."""
        return self.mpp_plan is not None and bool(self.mpp_plan.by_matmul)

    def _uniform_thread_extent(self, tile_strategy: TileStrategyDispatch) -> int | None:
        """The one thread extent E of every strategy's thread axes, or
        ``None`` if their extents differ, or the kernel has a free
        ``hl.arange``.

        The launch is the largest extent of each emitted thread axis, so with
        a single E every launch axis is 1 or E (``launcher_keyword_args``
        asserts it), and no tile runs surplus threads on whichever axis the
        emitted code gives it.  Free aranges claim threads that no strategy
        owns.  The MPP planner launches only the strategies' threads, and an
        element of a cooperative result is visited at its row and column,
        which lie inside the op's tile and so inside each block: the shared
        rule's masks hold there too.
        """
        if self.free_arange_plan:
            return None
        extents = {
            extent
            for strategy in tile_strategy.strategies
            for extent in strategy.thread_block_sizes()
        }
        if len(extents) > 1:
            return None
        return max(extents, default=1)

    def reduction_axis_first(self) -> bool:
        # Metal linearizes ``tid`` with ``tid[0]`` fastest-varying and assigns
        # SIMD groups in that order, so putting the reduction on the lowest
        # axis is what makes its threads a contiguous run of SIMD lanes.
        return True

    def matmul_contraction_thread_reserve(
        self, fn: DeviceFunction, tile_block_ids: list[int]
    ) -> int:
        """Not a contraction reserve on Metal: this hook carries the thread
        limit for literal-size tiles into the shared planner.

        The shared planner reserves a matmul's whole contraction extent
        because CuTe's scalar contraction can't walk it in lanes.  On Metal an
        MPP op contracts its own K, a scalar hl.dot folds its K lanes
        (matmul_ops), and the dimensions a reduction combines are reserved by
        ``_config_with_reduction_thread_budget``, so the reserve is 1.

        A literal-size tile has no ``num_threads`` for the Metal passes to
        record.  When the kernel's tiles overflow what the reservations leave,
        ``_serialize_nested_auto_tiles`` sets ``_literal_tile_limit``; this
        returns ``1024 / limit``, and the shared planner's split (OPTION B)
        shrinks the call's auto tiles to ``1024 / reserve``.  The limit is
        rounded down to a power of two so that round trip is exact.  The
        planner only ever takes the smaller of this and its own limit (which
        is 256 on its matmul branch), so the hook can shrink tiles, never
        widen them.
        """
        if self._literal_tile_limit is not None:
            limit = 1 << (self._literal_tile_limit.bit_length() - 1)
            return MAX_THREADS_PER_THREADGROUP // limit
        return 1

    def finish_device_loop_body(
        self,
        state: CodegenState,
        device_loop: DeviceLoopState,
        outputs: list[object],
        initials: dict[int, str],
    ) -> None:
        """Keep the thread axes the loop gave its blocks, now that its body is
        rendered, for a reduction of one of them after the loop
        (``reduction.record_exited_loop``)."""
        from .reduction import record_exited_loop

        record_exited_loop(state.device_function, device_loop)

    def adjust_reduction_thread_count(
        self, requested: int, existing_strategies: list[TileStrategy]
    ) -> int:
        """Shrink the reduction span until the whole threadgroup fits the
        config's budget (``threadgroup_budget``).

        Halving preserves the power-of-two span that the SIMD butterflies and
        the two-stage threadgroup reduction both require.
        """
        from ..reduction_strategy import ReductionStrategy

        budget = self._thread_budget

        if requested <= 1:
            return requested

        def threads_of(strategy: TileStrategy) -> int:
            if isinstance(strategy, ReductionStrategy):
                count = strategy._reduction_thread_count()
                return count if count > 0 else 1
            return math.prod(size for size in strategy.thread_block_sizes() if size > 1)

        other_threads = _concurrent_threads(existing_strategies, threads_of)
        while other_threads * requested > budget and requested > 1:
            requested //= 2
        return requested

    def reduction_index_expr(
        self, block_size_var: str, dtype: str, block_idx: int, *, axis: int
    ) -> str:
        # TileStrategyDispatch.thread_axis_for_strategy gives every threaded
        # reduction dimension its own axis, so their indices never alias.
        return self.thread_index(axis)

    def reduction_index_zero_expr(self, dtype: str) -> str:
        return "0"

    def next_power_of_2_host_expr(self, expr: str) -> str:
        return f"helion.next_power_of_2({expr})"

    def reduction_threads_hint(self, block_size_var: str | None = None) -> int | None:
        from ..device_function import DeviceFunction
        from .reduction import resolve_group

        group = resolve_group(DeviceFunction.current(), block_size_var)
        return group.span if group is not None else None

    def reduction_combine_expr(
        self,
        reduction_type: str,
        acc: str,
        val: str,
        dtype: torch.dtype,
    ) -> str:
        from .reduction import reduction_combine_expr

        return reduction_combine_expr(reduction_type, acc, val, dtype)

    def reduction_expr(
        self,
        input_name: str,
        reduction_type: str,
        dim: int,
        *,
        block_size_var: str | None = None,
        threads_in_group: int | None = None,
        dtype: torch.dtype | None = None,
        operand: torch.Tensor | None = None,
    ) -> str:
        """``operand``, the reduced value's fake tensor, which Metal's
        reduction strategies pass (``reduction_strategy.OperandCollective``),
        lets a value the same along the lower thread axes fold one copy per
        run (``reduction.uniform_below``)."""
        from .reduction import reduction_expr

        # The thread count comes from the strategy that owns block_size_var.
        assert threads_in_group is None
        return reduction_expr(
            input_name,
            reduction_type,
            block_size_var=block_size_var,
            dtype=dtype,
            operand=operand,
        )

    def is_indexed_reduction(self, reduction_type: str) -> bool:
        return reduction_type in {"argmin", "argmax"}

    def argreduce_result_expr(
        self,
        input_name: str,
        index_value: str,
        reduction_type: str,
        dim: int,
        output_dtype: torch.dtype,
        *,
        block_size_var: str | None = None,
        index_dtype: torch.dtype | None = None,
        threads_in_group: int | None = None,
        dtype: torch.dtype | None = None,
    ) -> str:
        from .reduction import argreduce_result_expr

        assert threads_in_group is None
        return argreduce_result_expr(
            input_name,
            index_value,
            reduction_type,
            output_dtype,
            block_size_var=block_size_var,
            index_dtype=index_dtype,
            dtype=dtype,
        )

    def argreduce_loop_update_statements(
        self,
        *,
        reduction_type: str,
        acc: str,
        acc_index: str,
        value: str,
        index: str,
        dtype: torch.dtype | None = None,
    ) -> list[str]:
        from .reduction import argreduce_loop_update_statements

        return argreduce_loop_update_statements(
            reduction_type=reduction_type,
            acc=acc,
            acc_index=acc_index,
            value=value,
            index=index,
            dtype=dtype,
        )

    def admits_fold_beside_slices(self, block_id: int, twins: list[int]) -> bool:
        """Admit the scalar, single-root case with just one folded axis.

        The other persistent blocks need only walk their slice positions;
        none can add a nested fold. Keep the existing admission for matmuls,
        selections and scans, whose ownership is not a scalar reduction's.
        """
        from ...language.atomic_ops import ATOMIC_OPS
        from ...language.reduce_ops import _reduce
        from ...language.scan_ops import _associative_scan
        from ..compile_environment import CompileEnvironment
        from ..host_function import HostFunction
        from .search_surface import kernel_facts

        env = CompileEnvironment.current()
        device_ir = HostFunction.current().device_ir
        return (
            len(device_ir.grid_block_ids) == 1
            and not kernel_facts(env.config_spec).scalar_matmuls
            and not _contracted_reduction_blocks(device_ir).difference(
                (block_id, *twins)
            )
            and not any(
                node.target in ATOMIC_OPS
                or node.target
                in (torch.ops.aten.topk.default, _associative_scan, _reduce)
                for graph in device_ir.graphs
                for node in graph.graph.nodes
            )
        )

    def create_reduction_strategy(
        self, fn: DeviceFunction, block_id: int, reduction_loop: int | None
    ) -> TileStrategy:
        """Build the reduction strategy and reject extents we cannot cover.

        Metal reduces one element per thread, so a reduction is only correct
        when every element it has to cover in one pass is backed by a live
        thread, or by a lane the strategy folds before the cross-thread
        combine.  Short of that it does not fail -- it reduces the first
        ``span`` elements and returns a plausible wrong answer.

        Both strategies can land there, for different reasons, so both are
        checked:

        - Persistent covers the whole dimension in one pass.  Dimensions too
          wide for a threadgroup are normally rolled by the config spec, but
          one the roller rejected (e.g. fused with a matmul) stays persistent,
          and so does one an override's ``reduction_loops`` entry of None
          keeps (``walks_wide_persistent_reductions``), or a config's under
          ``metal_lane_walk`` (``MetalSearchSurface.keeps_wide_persistent_reduction``).
        - Looped covers one rolled chunk per iteration.  The chunk is sized
          from ``reduction_loops``, then ``adjust_reduction_thread_count``
          shrinks the span to fit whatever the tile axes left over -- and can
          shrink it below the chunk.

        A starved persistent dimension is instead walked in a per-thread lane
        loop (``MetalPersistentReductionStrategy.serialize_lanes``).  A
        dimension that is only sliced (rope's ``q[tile_b, :, tile_t, :half]``)
        needs no combine across threads; one a reduction contracts folds each
        thread's lanes first.  A dot's K folds too: the scalar ``hl.dot``
        lowering pairs the operands in a per-lane product and folds the lanes
        when it sums them (``matmul_ops``).  Thread counts, lane counts and
        tail masks are compile-time, set from the first call's extent, so a
        persistent dimension whose extent is only known at run time is
        rejected: a later, longer call would drop its tail.

        The budget passes in ``create_loop_strategy`` should keep the
        product within one threadgroup, making this unreachable; it is
        checked rather than assumed.
        """
        from torch._inductor.runtime.runtime_utils import next_power_of_2

        from ..compile_environment import CompileEnvironment
        from ..host_function import HostFunction
        from ..reduction_strategy import LoopedReductionStrategy
        from ..reduction_strategy import PersistentReductionStrategy
        from ..reduction_strategy import ReductionStrategy
        from .padded_twin import padded_twin_owner
        from .reduction_strategy import MetalLoopedReductionStrategy
        from .reduction_strategy import MetalPaddedTwinStrategy
        from .reduction_strategy import MetalPersistentReductionStrategy

        owner = padded_twin_owner(block_id)
        if owner is not None:
            if reduction_loop is not None:
                raise exc.BackendUnsupported(
                    self.name,
                    f"reduction dim {block_id}, the power-of-two padding of dim "
                    f"{owner}, in a reduction loop; leave it persistent "
                    "(reduction_loops=None)",
                )
            return MetalPaddedTwinStrategy(fn, block_id, owner)
        extent: int | None = None
        if reduction_loop is None:
            size = CompileEnvironment.current().block_sizes[block_id].size
            extent = static_extent(size, fn.config)
            if isinstance(size, torch.SymInt) and extent is None:
                raise exc.BackendUnsupported(
                    self.name,
                    f"a ':' dimension of runtime extent {size}: Metal fixes the "
                    "threads and lanes that cover it at codegen, from the first "
                    "call's extent, so a longer one would drop its tail; compile "
                    "the kernel with static_shapes=True, fix the size with "
                    "hl.specialize, or roll the dimension with reduction_loops "
                    "where the config offers it",
                )
            strategy = MetalPersistentReductionStrategy(fn, block_id)
        else:
            # A rolled chunk wider than the threads the budget leaves it steps
            # by those threads: thread t visits elements t, t + span, ..., the
            # order a lane loop over the chunk would give it.
            span = self.adjust_reduction_thread_count(
                next_power_of_2(min(reduction_loop, MAX_THREADS_PER_THREADGROUP)),
                fn.tile_strategy.strategies,
            )
            if 1 < span < reduction_loop:
                reduction_loop = span
            strategy = MetalLoopedReductionStrategy(fn, block_id, reduction_loop)
        # Narrow for the type checker as CuTe does: only reduction strategies
        # carry a thread count; anything else counts zero and returns below.
        span = (
            strategy._reduction_thread_count()
            if isinstance(strategy, ReductionStrategy)
            else 0
        )
        if span <= 0:
            return strategy

        env = CompileEnvironment.current()
        if isinstance(strategy, PersistentReductionStrategy):
            covered = (
                extent if extent is not None else env.block_sizes[block_id].size_hint()
            )
            what = f"persistent reduction over {covered} elements"
            hint = (
                "the tile axes left too few threads for it; give the reduction "
                "a smaller chunk with reduction_loops, or the tiles a smaller "
                "block_size"
            )
        elif isinstance(strategy, LoopedReductionStrategy):
            covered = strategy.block_size
            what = f"reduction loop over chunks of {covered} elements"
            hint = (
                "either the chunk exceeds a threadgroup or the tile axes left "
                "too few threads for it"
            )
        else:
            return strategy

        needed = self.static_rdim_size(covered)
        if needed > span:
            if (
                isinstance(strategy, MetalPersistentReductionStrategy)
                and extent is not None
            ):
                from .search_surface import metal_blocked_slices

                # Lanes cover the real extent: covering its power-of-two
                # padding would only add fully masked lanes.
                strategy.serialize_lanes(
                    extent, blocked=metal_blocked_slices(fn.config)
                )
                if _reduction_contracted(
                    block_id,
                    _contracted_reduction_blocks(HostFunction.current().device_ir),
                ):
                    strategy.fold_lanes()
                return strategy
            raise exc.BackendUnsupported(
                self.name,
                f"{what} needs {needed} threads but only {span} are available; "
                f"{hint}{budget_note()}",
            )
        return strategy

    def create_block_reduction_strategy(
        self, state: CodegenState, block_id: int
    ) -> BlockReductionStrategy:
        from .reduction_strategy import MetalBlockReductionStrategy

        return MetalBlockReductionStrategy(state, block_id)

    # ------------------------------------------------------------------
    # Autotuning
    # ------------------------------------------------------------------

    def supports_precompile(self) -> bool:
        # There is no Triton-style out-of-process precompile for MSL; the
        # autotuner compiles and benchmarks each config inline.
        return False

    def get_do_bench(self) -> Callable[..., float | tuple[float, ...]]:
        # See metal/autotune.py for why neither shared benchmark works here.
        from .autotune import do_bench_metal

        return do_bench_metal

    def get_interleaved_bench(self) -> Callable[..., list[float]]:
        # Same rationale as get_do_bench, for the interleaved compare path.
        from .autotune import interleaved_bench_metal

        return interleaved_bench_metal

    def classify_autotune_exception(self, err: BaseException) -> str | None:
        # A config the backend cannot express (an unsupported reduction
        # layout, a threadgroup that does not fit) is an ordinary search miss:
        # log it and move on.  A shader that fails to compile is reported by
        # torch.mps as a SyntaxError and is almost always a real codegen bug,
        # so surface that at warn level without aborting the search.
        if isinstance(err, exc.BackendUnsupported):
            return "debug"
        if isinstance(err, RuntimeError) and _is_threadgroup_too_large(err):
            # Same category as BackendUnsupported -- the config simply does not
            # fit -- but Metal only notices when it builds the pipeline state,
            # long after codegen, so it arrives as a RuntimeError from the
            # launcher rather than a compile failure.  It is routine: 19% of a
            # sampled matmul space with explicit thread counts lands here, and
            # logging a fifth of the search at warn level would bury the
            # failures that do deserve attention.
            return "debug"
        if isinstance(err, SyntaxError):
            # torch.mps reports a shader that fails to compile as a
            # SyntaxError.  That is almost always a real codegen bug, so it is
            # surfaced without aborting the search.
            return "warn"
        # Anything else -- an MPS driver error, a pipeline-state failure we do
        # not have a pattern for -- is still just one bad candidate, but it is
        # not one we recognize, so say so.  Without a catch-all the shared
        # fallback is ``classify_triton_exception``, which returns "raise" for
        # any message it does not know; it knows no MPS message and Triton is
        # not even installed here, so an unfamiliar driver error would abort
        # the entire search.  Warn and move on, as the CuTe backend does --
        # and, like CuTe, leave non-``Exception`` BaseExceptions
        # (KeyboardInterrupt, SystemExit) to propagate.
        if isinstance(err, Exception):
            return "warn"
        return None

    @with_own_settings
    def autotune(
        self,
        bound_kernel: BoundKernel[Any],
        args: Sequence[object],
        *,
        force: bool = True,
        **kwargs: object,
    ) -> Config:
        # Every candidate is compiled inline (no precompile) and MSL
        # compilation dominates, so bound the search unless the caller asked
        # for "full" or set an explicit budget.  Mirrors CuteBackend.autotune.
        settings = bound_kernel.settings
        original_budget = settings.autotune_budget_seconds
        if settings.autotune_budget_seconds is None and (
            settings.autotune_effort != "full"
        ):
            settings.autotune_budget_seconds = _DEFAULT_AUTOTUNE_BUDGET_SECONDS
        try:
            return super().autotune(bound_kernel, args, force=force, **kwargs)
        finally:
            settings.autotune_budget_seconds = original_budget

    @property
    def controls_fp_contraction(self) -> bool:
        # ``#pragma clang fp contract(off)`` heads the shader
        # (``_constants.NO_FP_CONTRACTION_GLOBAL``).
        return True

    def launcher_keyword_args(self, config: Config, *, has_barrier: bool) -> list[str]:
        from ..compile_environment import CompileEnvironment
        from ..device_function import DeviceFunction
        from .free_arange import check_free_arange_launch
        from .mpp_matmul import check_mpp_launch
        from .search_surface import metal_flat_threadgroup
        from .search_surface import metal_tile_stash
        from .tile_stash import TILE_STASH_GLOBAL

        if CompileEnvironment.current().settings.fast_math:
            # MSL emission takes the setting's max, min and folds.
            DeviceFunction.current().codegen.ensure_module_statements(
                f"{FAST_MATH_GLOBAL} = True"
            )
        if not CompileEnvironment.current().settings.fp_contraction:
            DeviceFunction.current().codegen.ensure_module_statements(
                f"{NO_FP_CONTRACTION_GLOBAL} = True"
            )
        if metal_tile_stash(config.config):
            # MSL emission stashes a tile loop's loads for the next loop over
            # its tiles (``tile_stash``).
            DeviceFunction.current().codegen.ensure_module_statements(
                f"{TILE_STASH_GLOBAL} = True"
            )
        # Static shapes only: a kernel compiled with dynamic ones runs one
        # shader at many sizes (an export's included), whose spans the
        # shader's render can't bound (``metal_jit._spans_fit``).
        env = CompileEnvironment.current()
        if (
            env.settings.static_shapes
            and torch.iinfo(env.index_dtype).max <= torch.iinfo(torch.int32).max
        ):
            DeviceFunction.current().codegen.ensure_module_statements(
                f"{INDEX_32_GLOBAL} = True"
            )
        dims = self._launch_dims()
        if self._uniform_rule() and self._uniform_extent is not None:
            assert all(dim in (1, self._uniform_extent) for dim in dims), (
                f"tile masks are elided only if every launch axis is 1 or "
                f"{self._uniform_extent}, but the kernel launches {dims}"
            )
        for block_id, axis, extent in self._elided_masks:
            if dims[axis] != extent:
                raise MaskElisionRefuted(
                    f"block {block_id}'s tile mask was elided for {extent} "
                    f"threads on axis {axis}, but the kernel launches {dims}"
                )
        check_free_arange_launch(self.free_arange_plan, self._tid_axes, dims)
        simdgroups = 1
        if self.mpp_plan is not None:
            if (
                self.several_roots
                and self.roots_apart_differ
                and not self.joint_roots
                and any(
                    t != math.prod(dims) for t in self.mpp_plan.register_groups.values()
                )
            ):
                # A register run's threads come from the dispatcher's axes,
                # which lay a root's sibling device loops out one after
                # another where the body puts them on one axis.
                raise RootsOverLaunch(
                    f"register runs planned for {self.mpp_plan.register_groups} "
                    f"threads in a {list(dims)} launch"
                )
            check_mpp_launch(self.mpp_plan, dims)
            simdgroups = self.mpp_plan.split * self.mpp_plan.row_split
            if self.mpp_plan.fragment is None and (
                self.mpp_plan.lines or self.mpp_plan.line_seeds
            ):
                from .mpp_lines import publish_lines

                publish_lines(
                    self.mpp_plan,
                    dims,
                    CompileEnvironment.current().device.type == "mps",
                )
        # The SIMD groups that split fragment or register runs' K loops, or
        # fragment grid rows, each run the tiles' threads: the launch stacks
        # them along z.
        block = (dims[0], dims[1], dims[2] * simdgroups)
        if metal_flat_threadgroup(config.config) and block[1:] != (1, 1):
            # The layout's threads dispatched as one row (search_surface's
            # METAL_FLAT_THREADGROUP), which MSL emission lays out again.
            return [
                f"_block_dims={(math.prod(block), 1, 1)!r}",
                f"_thread_layout={block!r}",
            ]
        return [f"_block_dims={block!r}"]

    def build_launcher_args(
        self,
        args: list[str],
        *,
        tensor_host_args: list[str],
        has_rng_ops: bool,
        config: Config,
        has_barrier: bool,
        sorted_args: list[Argument] | None = None,
    ) -> list[str]:
        from ..device_function import SymbolArgument

        if has_rng_ops:
            raise exc.BackendUnsupported(self.name, "RNG ops")
        keywords = self.launcher_keyword_args(config, has_barrier=has_barrier)
        fixed = _config_fixed_scalars()
        by_value = tuple(
            i
            for i, arg in enumerate(sorted_args or ())
            if isinstance(arg, SymbolArgument) and arg.name not in fixed
        )
        if by_value:
            keywords.append(f"_by_value={by_value!r}")
        return [*args, *keywords]

    def create_loop_strategy(
        self, fn: DeviceFunction, block_ids: list[int], config: Config
    ) -> TileStrategy:
        """Metal loop strategy: reuse CuTe's planner.

        Metal and CuTe share the same scalar-thread execution model (one
        element per thread, cooperative hardware primitives for matmul), so
        they use the same ``PerThreadND``/``PerThreadFlattenedTileStrategy``
        with the same thread budget management, inactive block ID filtering,
        and auto-capping.

        Both paths cap a config that leaves every ``num_threads`` on auto to
        1024 threads and cover the remainder with a lane loop.  Metal also
        shrinks a nested loop's explicit counts to what the loops around it
        leave (``_fit_enclosing_loops``), and refuses a launch still past 1024
        (``_reject_oversized_launch``): lower ``num_threads`` or
        ``block_sizes`` then.

        The dispatcher asks for the loops in graph order, an inner loop before
        the device loop around it, so the enclosing loops are planned first
        and kept until asked for: a strategy claims names when it is built.
        """
        # Imported here for the cycle ``threadgroup_budget`` names.
        from ..compile_environment import CompileEnvironment
        from ..host_function import HostFunction
        from .search_surface import fragment_tiles

        if self._loops_fn is None or self._loops_fn() is not fn:
            self._loops_fn = weakref.ref(fn)
            self._loop_paths = tile_loop_paths(
                HostFunction.current().device_ir, fn.codegen.codegen_graphs
            )
            self._loop_threads = {}
            self._loops_ahead = {}
        loop = tuple(block_ids)
        if (ahead := self._loops_ahead.pop(loop, None)) is not None:
            return ahead
        # Two nests can reuse registered block sizes in opposite orders, each
        # loop around the other: the first asked for counts one thread until
        # it is planned, and is then fitted beside the other.
        self._loop_threads.setdefault(loop, 1)
        for enclosing in self._enclosing_loops(loop):
            for outer in enclosing:
                if outer not in self._loop_threads:
                    self._loops_ahead[outer] = self.create_loop_strategy(
                        fn, list(outer), config
                    )

        self._mask_elision = False
        self._literal_tile_limit = None
        self._scalar_contraction_blocks = scalar_contraction_blocks(
            fn.codegen.codegen_graphs, config=config
        )
        self._thread_budget = threadgroup_budget(config)
        self._num_warps = int(config.num_warps)
        self._planned_blocks = list(block_ids)
        self.several_roots = len(HostFunction.current().device_ir.root_ids) > 1
        self._fragment_tiles = fragment_tiles(
            CompileEnvironment.current().config_spec, config
        )
        config = self._config_with_divisible_thread_counts(config)
        # Cap tile thread counts so the reduction axes and free hl.arange axes
        # still fit alongside them.
        config = self._config_with_reduction_thread_budget(fn, block_ids, config)
        from ..per_thread_planning import plan_per_thread_loop_strategy

        roots_apart_differ = self.roots_apart_differ
        strategy = plan_per_thread_loop_strategy(self, fn, block_ids, config)
        fitted = self._fit_enclosing_loops(strategy, config)
        if fitted is not config:
            self.roots_apart_differ = roots_apart_differ
            strategy = plan_per_thread_loop_strategy(self, fn, block_ids, fitted)
        self._reject_dynamic_thread_extents(strategy)
        self._loop_threads[loop] = math.prod(strategy.thread_block_sizes())
        return strategy

    def _enclosing_loops(self, loop: tuple[int, ...]) -> list[TileLoopPath]:
        """The tile loops around the one over the blocks ``loop``, the grid's
        first, on each stack of nested loops that runs it."""
        return [path[: path.index(loop)] for path in self._loop_paths if loop in path]

    def _fit_enclosing_loops(self, strategy: TileStrategy, config: Config) -> Config:
        """``config`` with the counts of a nested loop shrunk, last block
        first, to the largest divisors of their blocks that fit a threadgroup
        beside the loops around it.  Read from the planned ``strategy``: an axis
        the planner drops or caps launches fewer threads than its count asks
        for, and a loop that fits keeps its counts.  Its auto counts already fit
        (``_serialize_nested_auto_tiles``), so only explicit ones shrink."""
        from ..compile_environment import CompileEnvironment
        from ..host_function import HostFunction
        from ..tile_strategy import PerThreadNDTileStrategy

        loop = tuple(strategy.block_ids)
        around = max(
            (
                math.prod(self._loop_threads[outer] for outer in enclosing)
                for enclosing in self._enclosing_loops(loop)
            ),
            default=1,
        )
        total = around * math.prod(strategy.thread_block_sizes())
        if total <= MAX_THREADS_PER_THREADGROUP:
            return config
        # A kernel with a device loop has no flattened tiles
        # (``tile_loop_keeps_nd_layout``).
        assert isinstance(strategy, PerThreadNDTileStrategy)
        env = CompileEnvironment.current()
        tunable = env.config_spec.num_threads.valid_block_ids()
        blocks: list[int] = []
        sizes: list[int] = []
        threads: list[int] = []
        for block_id, size in reversed([*zip(loop, strategy.block_size, strict=True)]):
            count = strategy._static_thread_extent_for_block(block_id, size)
            if block_id in tunable and isinstance(size, int) and (count or 1) > 1:
                blocks.append(block_id)
                sizes.append(size)
                threads.append(count or 1)
        after_loop = blocks_reduced_after_loop(HostFunction.current().device_ir)
        chosen, _ = serialize_auto_threads(
            sizes,
            threads,
            range(len(blocks)),
            total,
            MAX_THREADS_PER_THREADGROUP,
            to_one={i for i, b in enumerate(blocks) if b in after_loop},
        )
        num_threads = self._mutable_num_threads(config)
        changed = False
        for block_id, was, count in zip(blocks, threads, chosen, strict=True):
            if count != was:
                changed |= self._record_thread_count(env, num_threads, block_id, count)
        return self._finalize_thread_config(config, num_threads, changed)

    def _reject_dynamic_thread_extents(self, strategy: TileStrategy) -> None:
        """Reject a thread axis whose extent Helion cannot resolve statically.

        A dropped extent launches the axis one thread wide while its index stays
        ``offset + tid``, leaving most of the output silently wrong.  Removable
        once ``launcher_keyword_args`` takes the launch shape from the shared
        ``thread_block_dim_exprs`` rather than baking literal ``_block_dims``.
        """
        from ..tile_strategy import PerThreadFlattenedTileStrategy
        from ..tile_strategy import PerThreadNDTileStrategy

        if isinstance(strategy, PerThreadNDTileStrategy):
            dynamic = [
                block_size
                for block_id, block_size in zip(
                    strategy.block_ids, strategy.block_size, strict=True
                )
                if strategy._uses_thread_axis_for_block(block_id, block_size)
                and strategy._static_thread_extent_for_block(block_id, block_size)
                is None
            ]
        elif isinstance(strategy, PerThreadFlattenedTileStrategy):
            dynamic = []
            if strategy._uses_thread_axis() and not isinstance(
                strategy._thread_extent(), int
            ):
                dynamic.append(strategy.block_size)
        else:
            return
        if dynamic:
            raise exc.BackendUnsupported(
                self.name,
                f"thread extent {dynamic[0]} is not known until the kernel "
                "runs, and Helion fixes the Metal threadgroup shape at codegen "
                "time; give the tile a block_size the config can resolve, or "
                "compile the kernel with static_shapes=True",
            )

    def _mutable_num_threads(self, config: Config) -> list[int]:
        """Mutable copy of ``config.num_threads`` for the passes below.

        Extended with auto (``0``) sentinels to the spec length, so a
        config that leaves trailing axes unset can still be indexed by
        ``block_id_to_index``.
        """
        from ..compile_environment import CompileEnvironment

        env = CompileEnvironment.current()
        num_threads = list(config.num_threads)
        if len(num_threads) < len(env.config_spec.num_threads):
            num_threads.extend(
                [0] * (len(env.config_spec.num_threads) - len(num_threads))
            )
        return num_threads

    def _record_thread_count(
        self,
        env: CompileEnvironment,
        num_threads: list[int],
        block_id: int,
        chosen: int,
    ) -> bool:
        """Write an explicit thread count; return True if it changed anything."""
        config_index = env.config_spec.num_threads.block_id_to_index(block_id)
        if num_threads[config_index] != chosen:
            num_threads[config_index] = chosen
            return True
        return False

    def _finalize_thread_config(
        self, config: Config, num_threads: list[int], changed: bool
    ) -> Config:
        """Return the original config when no axis changed, else a copy."""
        if not changed:
            return config
        from ...runtime.config import Config

        return Config.from_dict({**config.config, "num_threads": num_threads})

    def loop_axes_above(
        self, every_root: int, per_root: Callable[[], int | None]
    ) -> int:
        """Each root's branch lays its loops out after its own grid and the
        tile loops around them (``TileStrategyDispatch._root_branches``), so
        the axes of the roots that run the loop count, unless they disagree
        or a pass whose roots, planned apart, failed asks for every root's
        grid axes (``joint_roots``)."""
        if self.joint_roots:
            return every_root
        count = per_root()
        if count is None:
            return every_root
        self.roots_apart_differ |= count != every_root
        return count

    def tile_loop_thread_count(
        self, fn: DeviceFunction, config: Config, inactive_grid_block_ids: set[int]
    ) -> int:
        """The base backend's product of every active loop block's threads,
        taken within each root that runs the loop being planned: a kernel's
        roots lay out their own threads (:func:`root_loop_blocks`), so the
        count is the most that one of those roots' tiles ask for.  Every
        root counts together after a pass whose roots launched too many
        threads together (``joint_roots``)."""
        from ..backend import _active_loop_block_ids
        from ..host_function import HostFunction
        from ..per_thread_planning import MAX_THREADS_PER_BLOCK

        device_ir = HostFunction.current().device_ir
        roots = holding_roots(device_ir, self._planned_blocks)
        joint = super().tile_loop_thread_count(fn, config, inactive_grid_block_ids)
        if len(device_ir.root_ids) <= 1 or self.joint_roots or not roots:
            return joint
        active = _active_loop_block_ids(fn)
        apart = max(tile_threads(config, active & own) for own in roots)
        # The planner reads only which side of its limit the count lies on,
        # and only to send a device loop's automatic counts to one thread:
        # a root's grid keeps them either way.
        grid_ids = {b for ids in device_ir.grid_block_ids for b in ids}
        limit = MAX_THREADS_PER_BLOCK
        if any(b not in grid_ids for b in self._planned_blocks):
            self.roots_apart_differ |= (apart > limit) != (joint > limit)
        return apart

    def _config_with_divisible_thread_counts(self, config: Config) -> Config:
        """Round each explicit ``num_threads`` down to a divisor of its block
        size, which takes a count past the block to the block itself: what
        the tile launches.

        The shared loop strategy requires ``block_size % num_threads == 0`` and
        raises otherwise.  Autotuning draws ``num_threads`` from the tensor
        extent rather than the chosen block size, so a meaningful slice of the
        search space would otherwise be spent on configs that cannot compile --
        and a batch that happens to contain only such configs aborts the whole
        search.  It runs before the thread-budget passes, which write only
        divisors, and over every loop's tiles, so those passes and the shared
        planner count each tile at the threads it gets.
        """
        from ..compile_environment import CompileEnvironment

        env = CompileEnvironment.current()
        spec = env.config_spec.num_threads
        num_threads = self._mutable_num_threads(config)
        changed = False
        for block_id in spec.valid_block_ids():
            size = env.block_sizes[block_id].from_config(config)
            configured = num_threads[spec.block_id_to_index(block_id)]
            if not isinstance(size, int) or configured <= 0:
                continue  # 0 means "use the block size"
            chosen = _largest_divisor_at_most(size, configured)
            changed |= self._record_thread_count(env, num_threads, block_id, chosen)
        return self._finalize_thread_config(config, num_threads, changed)

    def _reserved_reduction_threads(
        self,
        config: Config,
        combined: bool = False,
        device_ir: DeviceIR | None = None,
    ) -> int:
        """Threads the reduction axes will claim from the threadgroup.

        Every element of a persistent reduction should be backed by a live
        thread: only a static dimension can be walked in lanes instead
        (``MetalPersistentReductionStrategy.serialize_lanes``), at the cost
        of serializing it.  Reduction dimensions too wide for one threadgroup
        are rolled by the config spec (``reduction_loops``), so the span
        needed here is the rolled chunk.

        ``combined`` reserves only the dimensions whose values Scalar code
        combines, each its share of a full threadgroup scaled to the budget,
        and the ones that can't walk lanes; without it every reduction
        dimension reserves its whole extent up to the budget.
        """
        from torch._inductor.runtime.runtime_utils import next_power_of_2

        from ..compile_environment import CompileEnvironment
        from ..host_function import HostFunction

        env = CompileEnvironment.current()
        if device_ir is None:
            device_ir = HostFunction.current().device_ir
        budget = threadgroup_budget(config, device_ir)
        indexed = indexed_reduction_blocks(device_ir)
        contracted: set[int] | None = None
        reserved = 1
        for block_size_info in env.block_sizes:
            if not block_size_info.reduction:
                continue
            block_id = block_size_info.block_id
            rolled = env.config_spec.reduction_loops.config_get(
                config.reduction_loops, block_id, None
            )
            extent, fixed = _reduction_extent(block_size_info, config, rolled)
            # A rolled chunk steps by its threads (create_reduction_strategy), a
            # persistent dim walks lanes only over a static extent, and an
            # argmin/argmax has no lane form.
            can_lane = (rolled is not None or fixed) and block_id not in indexed
            full = next_power_of_2(max(1, min(extent, budget)))
            if not combined or not can_lane:
                reserved *= full
                continue
            if contracted is None:
                contracted = _contracted_reduction_blocks(device_ir)
            if (
                not _reduction_contracted(block_id, contracted)
                and block_id not in self._scalar_contraction_blocks
            ):
                # A sliced dimension walks lanes as a tile does and takes what
                # the tiles leave (adjust_reduction_thread_count).
                continue
            # A looped reduction needs two threads (LoopedReductionStrategy).
            least = min(2, next_power_of_2(extent)) if rolled is not None else 1
            share = next_power_of_2(extent) * budget // MAX_THREADS_PER_THREADGROUP
            reserved *= min(full, max(least, share))
        return min(reserved, budget)

    def _reserved_free_arange_threads(self, config: Config) -> int:
        """Threads the free ``hl.arange`` axes will claim
        (``free_arange.free_block_threads``)."""
        from .free_arange import free_block_threads

        return math.prod(threads for threads, _ in free_block_threads(config).values())

    def _config_with_reduction_thread_budget(
        self, fn: DeviceFunction, block_ids: list[int], config: Config
    ) -> Config:
        """Fit the tiles' thread counts to the threadgroup budget
        (``threadgroup_budget``) beside the reduction axes and the free
        ``hl.arange`` axes.

        The reduction axes Scalar code combines reserve their share first
        (``_reserved_reduction_threads``); the tiles then take, in block order,
        the largest divisor of their requested count (explicit or auto) that
        fits what is left; the reductions fill the rest
        (``adjust_reduction_thread_count``).  Tile strategies are built before
        reduction strategies (``TileStrategyDispatch.__init__``), hence the
        reservation.

        An explicit ``hl.tile(n, block_size=<int>)`` or an ``hl.grid``
        allocates no ``NumThreadsSpec``: it runs one thread per element and is
        charged as such.
        """
        from ..compile_environment import CompileEnvironment

        env = CompileEnvironment.current()
        budget = threadgroup_budget(config)
        tunable = set(env.config_spec.num_threads.valid_block_ids())
        reserved = self._reserved_reduction_threads(config, combined=True)
        reserved *= self._reserved_free_arange_threads(config)
        if reserved <= 1:
            return self._config_with_auto_threads_shrunk(fn, block_ids, config, budget)

        num_threads = self._mutable_num_threads(config)

        used = reserved
        changed = False
        for block_id in block_ids:
            axis_size = env.block_sizes[block_id].from_config(config)
            if not isinstance(axis_size, int):
                continue
            if block_id not in tunable:
                used *= axis_size
                continue
            configured = int(
                env.config_spec.num_threads.config_get(config.num_threads, block_id, 0)
            )
            requested = requested_threads(axis_size, configured)
            budget_left = max(1, budget // max(1, used))
            chosen = _largest_divisor_at_most(axis_size, min(requested, budget_left))
            used *= chosen
            if configured == 0 and chosen >= axis_size:
                continue  # leave the auto sentinel alone
            if self._record_thread_count(env, num_threads, block_id, chosen):
                changed = True
        changed |= self._serialize_nested_auto_tiles(
            fn, block_ids, config, num_threads, budget // reserved
        )
        return self._finalize_thread_config(config, num_threads, changed)

    def _serialize_nested_auto_tiles(
        self,
        fn: DeviceFunction,
        block_ids: list[int],
        config: Config,
        num_threads: list[int],
        budget: int,
    ) -> bool:
        """When the loop blocks of a root that runs this device loop together
        pass ``budget``, shrink the loop's auto tiles to the largest divisor
        that fits the root that asks for the most; lanes walk the rest.
        Another root's tiles don't count, as roots lay out their own threads
        (:func:`root_loops`), unless a pass whose roots, planned apart,
        failed asks for it (``joint_roots``).  A tile reduced
        after its loop needs one element per thread or one thread
        (``MetalBlockReductionStrategy``), so it goes to one."""
        from ..backend import _active_loop_block_ids
        from ..compile_environment import CompileEnvironment
        from ..host_function import HostFunction

        env = CompileEnvironment.current()
        spec = env.config_spec.num_threads
        tunable = set(spec.valid_block_ids())
        device_ir = HostFunction.current().device_ir
        active = _active_loop_block_ids(fn)
        roots = holding_roots(device_ir, block_ids)
        if len(device_ir.root_ids) <= 1 or self.joint_roots or not roots:
            roots = [active]
        else:
            roots.append(active)

        def requested(block_id: int) -> int:
            info = env.block_sizes[block_id]
            size = info.from_config(config)
            if info.reduction or not isinstance(size, int):
                return 1
            threads = (
                num_threads[spec.block_id_to_index(block_id)]
                if block_id in tunable
                else 0
            )
            return threads if threads > 0 else size

        totals = [math.prod(map(requested, active & own)) for own in roots]
        # With several entries the last counts every root's tiles together,
        # as a pass fitting them jointly would; the others are the roots
        # that run the loop, each alone, the most of which this pass fits.
        joint = totals.pop() if len(totals) > 1 else None
        total = max(totals)
        if total <= budget and (joint is None or joint <= budget):
            return False
        grid_ids = {b for ids in device_ir.grid_block_ids for b in ids}
        after_loop = blocks_reduced_after_loop(device_ir)
        serial: list[tuple[int, int]] = []
        for block_id in block_ids:
            if block_id not in tunable or block_id in grid_ids:
                continue
            if int(spec.config_get(config.num_threads, block_id, 0)) != 0:
                continue
            size = env.block_sizes[block_id].from_config(config)
            if isinstance(size, int):
                serial.append((block_id, size))
        # The tile pass may already have given a block fewer threads than its
        # size; that count is its share of ``total``.
        current = [num_threads[spec.block_id_to_index(b)] or size for b, size in serial]

        def fit(asked: int) -> tuple[list[int], int]:
            if asked <= budget:
                return current, asked
            return serialize_auto_threads(
                [size for _, size in serial],
                current,
                range(len(serial)),
                asked,
                budget,
                to_one={i for i, (b, _) in enumerate(serial) if b in after_loop},
            )

        literal = math.prod(
            size
            for block_id in block_ids
            if block_id not in tunable
            and block_id not in grid_ids
            and isinstance(size := env.block_sizes[block_id].from_config(config), int)
        )

        def literal_limit(fitted: int) -> int | None:
            if fitted > budget and literal > 1:
                return max(1, budget // max(1, fitted // literal))
            return None

        chosen, total = fit(total)
        limit = literal_limit(total)
        if joint is not None:
            joint_chosen, joint_total = fit(joint)
            self.roots_apart_differ |= (
                joint_chosen != chosen or literal_limit(joint_total) != limit
            )
        changed = False
        for (block_id, _), was, count in zip(serial, current, chosen, strict=True):
            if count != was:
                changed |= self._record_thread_count(env, num_threads, block_id, count)
        if limit is not None:
            self._literal_tile_limit = limit
        return changed

    def _config_with_auto_threads_shrunk(
        self, fn: DeviceFunction, block_ids: list[int], config: Config, budget: int
    ) -> Config:
        """With no reduction or free axis, the shared planner shrinks auto
        tiles to 1024 threads, largest first; shrink them the same way to a
        budget below that, explicit counts included."""
        from ..compile_environment import CompileEnvironment
        from ..host_function import HostFunction

        env = CompileEnvironment.current()
        tunable = set(env.config_spec.num_threads.valid_block_ids())
        num_threads = self._mutable_num_threads(config)
        fixed = 1
        counts: dict[int, tuple[int, int]] = {}
        for block_id in block_ids:
            axis_size = env.block_sizes[block_id].from_config(config)
            if not isinstance(axis_size, int):
                continue
            if block_id not in tunable:
                fixed *= axis_size
                continue
            configured = int(
                env.config_spec.num_threads.config_get(config.num_threads, block_id, 0)
            )
            counts[block_id] = (axis_size, requested_threads(axis_size, configured))
        after_loop = blocks_reduced_after_loop(HostFunction.current().device_ir)
        ids = list(counts)
        shrunk = shrink_tile_threads(
            [counts[b][0] for b in ids],
            [counts[b][1] for b in ids],
            budget,
            fixed=fixed,
            to_one={i for i, b in enumerate(ids) if b in after_loop},
        )
        threads = dict(zip(ids, shrunk, strict=True))
        changed = False
        for block_id, chosen in threads.items():
            if chosen == counts[block_id][1]:
                continue
            if self._record_thread_count(env, num_threads, block_id, chosen):
                changed = True
        changed |= self._serialize_nested_auto_tiles(
            fn, block_ids, config, num_threads, budget
        )
        return self._finalize_thread_config(config, num_threads, changed)
