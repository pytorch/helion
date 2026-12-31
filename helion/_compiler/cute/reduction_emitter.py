"""CuTe reduction emitter: the backend's half of the reduction strategies.

Role: general-purpose emitter (with the planning that sizes it).  The generic
``ReductionStrategy`` classes in ``helion/_compiler/reduction_strategy.py``
reach this module through ``Backend.reduction_emitter(strategy)``
(``CuteBackend`` returns one of the three emitters below); a backend without
an emitter takes the generic path at every hook.

What lives here, per strategy kind:

* ``CuteReductionEmitter`` -- the shared lane-loop reduction machinery: the
  two-pass lane-reduce marker owner / group proofs, the reshape-merged group
  parameters and the fold-site records of ``cute/fold_lane_reductions.py``.
* ``CutePersistentReductionEmitter`` -- thread-count planning (the
  ``num_threads`` knob, indexed-reduction warp cap, sibling-axis partner,
  resident rows, synthetic lanes with one-vector-per-thread rows and register
  tiles), the synthetic lane preamble and the cross-warp / sibling-axis
  combines of a full-extent reduction.
* ``CuteLoopedReductionEmitter`` -- the rolled reduction's lane loop and
  vector lattice, the ``cute_cluster_n`` cluster split, constexpr trip
  counts and the cross-warp / cluster finalize.
* ``CuteBlockReductionEmitter`` -- tile-dim reductions: the strided thread
  reduction (grouped warp / two-stage shared / shared tree), the device
  lane-loop marker and the sequence-reduction hook.

Every emitter holds a reference to its strategy; the ``_cute_*`` planning
facts the rest of the backend reads (``_synthetic_cute_lane_var``,
``_cute_reduction_vec_width``, ...) stay on the strategy object, and the lane
body the memory lowering splices packets into is the strategy's
``lane_context`` (``lane_loop_context.py``).
``thread_budget.shared_memory_budget_bytes`` and ``register_tile_shape`` are
read through that module at call time (tests patch them there).
"""

from __future__ import annotations

import ast
import dataclasses
from functools import partial
from itertools import chain
from itertools import starmap
import logging
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import NoReturn
from typing import TypeGuard
from typing import TypeVar
from typing import cast

import sympy
import torch
from torch._inductor import ir
from torch._inductor.codegen.simd import constant_repr
from torch._inductor.runtime.runtime_utils import next_power_of_2

from ... import exc
from ..._compat import shape_env_size_hint
from ...autotuner.logger import HINT_BUCKET_REFUSAL
from ...language import memory_ops
from ...language._tracing_ops import _host_tensor
from ...language.atomic_ops import ATOMIC_OPS
from ...language.reduce_ops import _reduce
from ...language.scan_ops import _associative_scan
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..compile_environment import _symint_expr
from ..device_function import find_block_size_symbols
from ..device_function import substitute_configured_block_sizes
from ..host_function import HostFunction
from ..indexing_strategy import is_block_size_index
from ..matmul_utils import kernel_has_half_precision_matmul
from ..matmul_utils import matmul_contraction_block_ids
from ..reduction_strategy import BlockReductionEmitter
from ..reduction_strategy import BlockReductionStrategy
from ..reduction_strategy import LoopedReductionEmitter
from ..reduction_strategy import LoopedReductionStrategy
from ..reduction_strategy import PersistentReductionEmitter
from ..reduction_strategy import PersistentReductionStrategy
from ..reduction_strategy import ReductionEmitter
from ..reduction_strategy import ReductionStrategy
from ..reduction_strategy import _dtype_str
from ..reduction_strategy import _int_argument_symbol
from ..reduction_strategy import reduction_acc_dtype
from ..tile_strategy import DeviceGridState
from ..tile_strategy import DeviceLoopState
from ..tile_strategy import LoopDimInfo
from ..tile_strategy import PerThreadFlattenedTileStrategy
from ..tile_strategy import PerThreadNDTileStrategy
from ..tile_strategy import TileStrategy
from ..tile_strategy import VecLaneWrapper
from ..tile_strategy import _cute_lane_coordinates
from ..tile_strategy import _to_sympy
from ..utils import compute_slice_size
from . import thread_budget
from .analysis.broadcast_axis import explicitly_replicated_axis
from .analysis.elementwise_kernel import computes_each_element
from .argreduce import codegen_packed_reduction
from .device_state import CuteVloopWrapperFact
from .execution_plans import VloopSinkLayoutRefused
from .fold_lane_reductions import fold_site_identity
from .fold_lane_reductions import fold_site_key
from .integer_loop_reduction import defer_collective
from .iota_utils import cute_arange_index_source
from .iota_utils import cute_padded_range_length
from .lane_cluster_split import cluster_split_races
from .lane_cluster_split import loop_cluster_n
from .lane_loops.markers import HELION_REDUCTION_VLOOP_ATTR
from .lane_loops.markers import HELION_SNAPSHOT_LANES_ATTR
from .lane_loops.markers import HELION_VECTOR_REDUCTION_OWNER_ATTR
from .lane_loops.markers import _create_lane_loop
from .lane_loops.markers import _grouped_two_stage_reduce_stmts
from .lane_loops.markers import _grouped_warp_reduce_expr
from .lane_loops.markers import _lane_reduce_marker_expr
from .lane_loops.owner_guards import _has_impure_inline_asm
from .lane_memory_order import device_ir_stores_stand_alone
from .lane_memory_order import unversioned_aot_holds_the_code
from .lane_value import names_a_lane
from .math_templates import argreduce_candidate_expr
from .matmul_fallback import _widen_lane_layout_for_barrier_phases
from .packet_scans import PacketScanRow
from .packet_scans import plan_packet_scan
from .reduce_call import ReduceCall
from .reduce_call import ReduceScope
from .reduce_call import fits_a_warp_butterfly
from .reduce_call import runtime_lane_expr
from .reduce_call import shared_two_stage_elements
from .reduction_coordinates import loads_indexed_packets
from .reduction_coordinates import reduced_block_ids
from .reduction_coordinates import rows_loaded_by_index
from .reduction_coordinates import rows_loaded_under_a_mask
from .reduction_coordinates import rows_picked_by_an_index
from .reduction_lanes import WARP_THREADS
from .reduction_lanes import fits_row_packets
from .reduction_lanes import looped_reduction_lanes
from .reduction_lanes import masked_row_lanes
from .reduction_lanes import requested_lane_unroll
from .reduction_lanes import slice_packet_rounds
from .reduction_lanes import takes_slice_packets
from .reduction_lanes import tiled_row_threads
from .reduction_lanes import unrolled_masked_row_lanes
from .reduction_lanes import whole_vector_lanes
from .register_tile_admission import RegisterTileUnsupported
from .resident_reductions import ResidentReductionLayout
from .resident_reductions import feature_index_expression
from .resident_reductions import supports_resident_threads
from .resident_sequence import sequence_reduction_expr
from .state import cute_codegen_state
from .state import cute_env_state
from .synthetic_axes import record_strategy_axis_branch_path
from .thread_budget import CUTE_REGISTER_TILE_MAX_ELEMENTS
from .thread_budget import MAX_THREADS_PER_BLOCK
from .tile_packing import packed_grid_block
from .unpadded_rows import resident_row_layout
from .unpadded_rows import unpadded_row_layout

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ..device_function import DeviceFunction
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState

log = logging.getLogger(__name__)

S = TypeVar("S", bound=ReductionStrategy)


class CutePersistentReductionStrategy(PersistentReductionStrategy):
    """The persistent strategy on CuTe (``CuteBackend.create_reduction_strategy``):
    a synthetic-lane reduction inside the grid sets its index and mask per lane
    (``CutePersistentReductionEmitter.emit_synthetic_lane_preamble``); every
    other reduction uses the generic per-thread form."""

    def __init__(self, fn: DeviceFunction, block_index: int) -> None:
        super().__init__(fn, block_index)
        emitter = self.emitter
        assert isinstance(emitter, CutePersistentReductionEmitter)
        if emitter.runtime_extent and self._synthetic_cute_lane_var is None:
            # Even a row that fits in one warp at bind may need several
            # elements per thread at launch.
            self._synthetic_cute_lane_var = fn.new_var(
                f"synthetic_lane_{block_index}", dce=False
            )
            fn.cute_state.lanes.full_slice_lanes[self._synthetic_cute_lane_var] = (
                block_index
            )

    def _codegen_index(
        self, state: CodegenState, block_size_var: str, numel: sympy.Expr
    ) -> None:
        current_grid = state.codegen.current_grid_state
        emitter = self.emitter
        assert isinstance(emitter, CutePersistentReductionEmitter), type(emitter)
        if emitter.runtime_extent and current_grid is None:
            raise exc.BackendUnsupported(
                "cute", "a computed reduction outside the grid lane nest"
            )
        guard = thread_budget.row_thread_guard(state.codegen, self)
        if guard is not None:
            emitter.ensure_row_mask()
        if self._synthetic_cute_lane_var is None or current_grid is None:
            # With one element per thread, index < numel is already
            # the thread bound. No separate predicate is needed.
            super()._codegen_index(state, block_size_var, numel)
            return
        emitter.emit_synthetic_lane_preamble(
            state, current_grid, numel, block_size_var, f"{guard} and " if guard else ""
        )


def reduction_emitter_for(strategy: ReductionStrategy) -> ReductionEmitter[Any]:
    """The CuTe emitter matching ``strategy``'s kind (``CuteBackend.reduction_emitter``)."""
    if isinstance(strategy, PersistentReductionStrategy):
        return CutePersistentReductionEmitter(strategy)
    if isinstance(strategy, LoopedReductionStrategy):
        return CuteLoopedReductionEmitter(strategy)
    if isinstance(strategy, BlockReductionStrategy):
        return CuteBlockReductionEmitter(strategy)
    return CuteReductionEmitter(strategy)


def _cute_reduction_smem_bytes(num_elements: int, dtype: torch.dtype) -> int:
    return num_elements * torch.empty((), dtype=dtype).element_size()


_CUTE_LOOPED_REDUCTION_MAX_ELEMENTS_PER_THREAD = 256
_CUTE_WARP_REDUCTION_THREADS = WARP_THREADS
# One past the largest value a rolled reduction may form in Int32, the type
# of its range and of the element indexes of its body (``range_str``),
# whatever the kernel's index type.  The roll forms its counter where that
# leaves the loop, at the stop rounded up to whole chunks, and the indexes of
# the chunk after that one, which the load pipeliner prefetches on the last
# trip under a guard that a wrapped index passes (``pipeline_inner_loads``).
# So a roll fits while that stop and one more chunk end here or below.
_CUTE_ROLL_INT32_END = 2**31


def _cute_extent_under_config(numel: sympy.Expr, config: Config) -> sympy.Expr:
    """``numel`` with what ``config`` fixes in the place of its symbols: the
    block sizes, and the config values that no host variable names, as
    ``HostFunction.sympy_expr`` resolves them.  An integer where the binding
    fixes the rest."""
    extent = HostFunction.current().resolve_tunable_expr(
        substitute_configured_block_sizes(numel, config), config
    )
    if not isinstance(extent, sympy.Expr):
        return sympy.Integer(extent)
    return CompileEnvironment.current().config_constants(extent, config)


def cute_looped_reduction_block_size(size_hint: int, max_threads: int) -> int:
    """Pick the default CuTe loop chunk for reductions wider than one warp."""
    return min(size_hint, max_threads * _CUTE_LOOPED_REDUCTION_MAX_ELEMENTS_PER_THREAD)


def cute_live_reduction_threads(max_threads: int) -> int:
    # Persistent reductions on CuTe can recruit threads beyond a single warp
    # (cross-warp combining uses _cute_grouped_reduce_shared_two_stage). The
    # autotuner / config_spec keeps the size_hint <= max_threads case here so
    # no synthetic lane wrap is required.
    return max_threads


def _cute_blocks_share_a_value(
    env: CompileEnvironment, first: int, second: int
) -> bool:
    """Whether some tile value of the kernel, or the region some load, store
    or atomic subscript spans with the operands combined over it (a stored
    value, an atomic's update), carries both blocks as dims.

    Two full-slice axes held by one value (rope's ``q[tile_b, :, tile_t,
    :half]`` holds the head axis and the half-dim axis) need the cross
    product of their coordinates, which only distinct thread axes (or a lane
    loop) provide; axes that never meet in a value (the q heads and the k
    heads) may index one thread axis.  A scalar stored into ``out[tile, :16,
    :8]`` meets both slices only in its subscript, and an atomic adding each
    element of a row at 16 gathered columns (``hl.atomic_add(out, [tile,
    indices[:]], row[:, :, None])``) meets the row and the indices only in
    its subscript and update together.  An argument tensor is no
    tile value: its dims meet only where a subscript spans them.  A literal
    dim is matched to a block by its extent, as the literal-dim holders do;
    an extent several blocks share counts as both (fails closed).
    """

    def blocks_of(size: object) -> set[int]:
        if isinstance(size, torch.SymInt):
            block_id = env.get_block_id(size)
            if block_id is not None:
                return {block_id}
        if not isinstance(size, (int, torch.SymInt)):
            return set()
        return {
            info.block_id
            for info in env.block_sizes
            if info.reduction
            and isinstance(info.size, (int, torch.SymInt))
            and env.known_equal(info.size, size)
        }

    def subscript_blocks(node: torch.fx.Node) -> set[int]:
        if len(node.args) < 2 or not isinstance(node.args[1], (list, tuple)):
            return set()
        # Slice bounds can be nodes too (``:d // 2`` of a dynamic dim).
        tensor, index = torch.fx.map_arg(node.args[:2], lambda arg: arg.meta["val"])
        found: set[int] = set()
        if isinstance(tensor, (list, tuple)):
            # A stack tensor's ``(tensor_like, pointers)``: the access spans
            # the pointers' dims before the subscript's.
            tensor, pointers = tensor
            assert isinstance(pointers, torch.Tensor)
            for size in pointers.shape:
                found |= blocks_of(size)
        assert isinstance(tensor, torch.Tensor) and isinstance(index, (list, tuple))
        consumed = sum(1 for idx in index if idx is not None and idx is not Ellipsis)
        dim = 0
        for idx in index:
            if idx is None:
                continue
            if idx is Ellipsis:
                dim += tensor.ndim - consumed
                continue
            if isinstance(idx, slice):
                if dim < tensor.ndim:
                    found |= blocks_of(compute_slice_size(idx, tensor.shape[dim]))
            elif isinstance(idx, torch.Tensor):
                for size in idx.shape:
                    found |= blocks_of(size)
            elif isinstance(idx, torch.SymInt):
                # A tile's block; a point index (``tile.begin``, a grid
                # index, an int) spans none (``block_scalar_origin``).
                block_id = env.get_block_id(idx)
                if block_id is not None and is_block_size_index(idx):
                    found.add(block_id)
            dim += 1
        return found

    for graph_info in HostFunction.current().device_ir.graphs:
        for node in graph_info.graph.nodes:
            found: set[int] = set()
            value = node.meta.get("val")
            if isinstance(value, torch.Tensor) and node.target is not _host_tensor:
                for size in value.shape:
                    found |= blocks_of(size)
            if node.op == "call_function" and (
                node.target in (memory_ops.load, memory_ops.store)
                or node.target in ATOMIC_OPS
            ):
                found |= subscript_blocks(node)
                # The operands after the subscript (a stored value, an
                # atomic's update, a mask) combine with every element of
                # the region it spans, also along dims it lacks.
                for operand in node.args[2:]:
                    operand_value = (
                        operand.meta.get("val")
                        if isinstance(operand, torch.fx.Node)
                        else None
                    )
                    if isinstance(operand_value, torch.Tensor):
                        for size in operand_value.shape:
                            found |= blocks_of(size)
            if first in found and second in found:
                return True
    return False


# The accumulator dtypes a cluster exchange carries
# (``_cute_grouped_reduce_cluster``): its receive buffer holds the partials
# in the accumulator's own type, four bytes of fp32 or of int32 (a flag, or an
# int32 maximum) or eight of int64 (a count of the valid elements beside an fp32
# sum).  The exchange has a remote store for these types only
# (``store_shared_remote``), so its emitters refuse every other accumulator.
CLUSTER_EXCHANGE_DTYPES = (torch.float32, torch.int32, torch.int64)


def _cluster_receive_slots(group_span: int, cluster_n: int) -> int:
    return (group_span // 32) * cluster_n


def _cute_cluster_reduce_smem_vars(
    fn: DeviceFunction, group_span: int, cluster_n: int, dtype: torch.dtype
) -> tuple[str, str]:
    """Allocate + initialize the SMEM receive buffer (slots of ``dtype``,
    one of ``CLUSTER_EXCHANGE_DTYPES``) and single-phase
    mbarrier for one ``_cute_grouped_reduce_cluster`` site in the kernel
    preamble, and count the site so ``codegen_function_def`` emits ONE
    ``mbarrier_init_fence`` + cluster arrive/wait covering every site (a
    per-site cluster barrier costs ~10% of kernel time at cluster_n=16).
    """
    assert dtype in CLUSTER_EXCHANGE_DTYPES, dtype
    slots = _cluster_receive_slots(group_span, cluster_n)
    buf_var = fn.new_var("_cluster_red_buf", dce=False)
    mbar_var = fn.new_var("_cluster_red_mbar", dce=False)
    fn.preamble.append(
        statement_from_string(
            f"{buf_var} = cute.arch.alloc_smem({_dtype_str(dtype)}, {slots})"
        )
    )
    fn.preamble.append(
        statement_from_string(f"{mbar_var} = cute.arch.alloc_smem(cutlass.Int64, 1)")
    )
    fn.preamble.append(
        statement_from_string(
            "if cutlass.Int32(cute.arch.thread_idx()[0]) == 0:"
            f"\n    cute.arch.mbarrier_init({mbar_var}, 1)"
        )
    )
    fn.cute_state.lanes.simt_cluster_reduce_sites += 1
    return buf_var, mbar_var


def _block_has_indexed_reduction(fn: DeviceFunction, block_index: int) -> bool:
    """Return True when ``block_index`` is the reduction axis of any
    argmin/argmax in the device IR.

    Populated by :meth:`DeviceIR.register_rollable_reductions` so this is
    just a set lookup on ConfigSpec.

    Used to cap CuTe reduction strategies' thread_count at the warp width
    when an indexed reduction is present — CuTe argreduce uses
    cute.arch.warp_reduction which is only correct for threads_in_group<=32.
    """
    env = CompileEnvironment.current()
    return block_index in env.config_spec.cute_indexed_reduction_block_ids


def _cute_is_folded_matmul_contraction(block_index: int) -> bool:
    """Whether ``block_index`` is the contraction of a matmul the scalar
    fallback lowers (no 16-bit operand a warp-MMA plan may take)."""
    env = CompileEnvironment.current()
    return (
        env.canonical_block_id(block_index) in matmul_contraction_block_ids()
        and not kernel_has_half_precision_matmul()
    )


def _configured_block_entry(
    fn: DeviceFunction,
    key: Literal["num_threads", "cute_vector_widths"],
    block_index: int,
    default: int,
) -> int:
    """The entry ``fn``'s config spells in ``key`` for ``block_index``, or
    ``default``."""
    spec = CompileEnvironment.current().config_spec
    sequence = spec.num_threads if key == "num_threads" else spec.cute_vector_widths
    return sequence.config_get(
        cast("list[int]", fn.config.config.get(key, []) or []), block_index, default
    )


def _live_lane_extent(
    lane_extent: int, numel: object, threads: int, *, proven_bounds: bool, unroll: int
) -> int:
    """The scalar lanes of a masked persistent row that hold an element.

    The row walks its padded extent (768 elements pad to 1024) in lanes of
    ``threads`` consecutive elements, so with a static ``numel`` every lane
    from ``ceil(numel / threads)`` on is masked in every thread: it loads
    and stores nothing, and each reduction folds into its accumulator only
    the value ``_mask_to`` substitutes, after every live lane.  For torch's
    reductions that value is the combine's identity (``hl.reduce`` folds its
    ``other`` instead, ``_block_has_user_reduce``).  Those trailing lanes
    are dropped, as far as ``masked_row_lanes`` lets them.
    """
    if isinstance(numel, (int, sympy.Integer)) and int(numel) > 0:
        return masked_row_lanes(
            int(numel),
            threads,
            lane_extent,
            proven_bounds=proven_bounds,
            unroll=unroll,
        )
    return lane_extent


def _kernel_calls(
    fn: DeviceFunction, targets: tuple[object, ...]
) -> list[torch.fx.Node]:
    """The nodes of ``fn``'s device graphs that call one of ``targets``."""
    return [
        node
        for graph in fn.codegen.codegen_graphs
        for node in graph.graph.nodes
        if node.target in targets
    ]


def _reduced_block_id(node: torch.fx.Node) -> int | None:
    """The block an ``hl.reduce`` node reduces, or None when it reduces every
    dim or a dim of no block."""
    dim = node.args[2] if len(node.args) > 2 else None
    if dim is None:
        return None
    inputs = node.args[1]
    first = cast(
        "torch.fx.Node", inputs[0] if isinstance(inputs, (tuple, list)) else inputs
    )
    value = cast("torch.Tensor", first.meta["val"])
    return CompileEnvironment.current().get_block_id(
        value.shape[cast("int", dim) % value.ndim]
    )


def _custom_reduced_block_id(node: torch.fx.Node) -> int | None:
    """``_reduced_block_id`` of an ``hl.reduce`` with a combine function of
    the user's own, for which ``dim=None`` on a vector names its one dim, as
    the lowering resolves it.  (Under a built-in combine ``None`` keeps its
    reading in ``_block_has_user_reduce``: every block.)"""
    dim = node.args[2] if len(node.args) > 2 else None
    inputs = node.args[1]
    first = cast(
        "torch.fx.Node", inputs[0] if isinstance(inputs, (tuple, list)) else inputs
    )
    value = cast("torch.Tensor", first.meta["val"])
    if dim is None:
        if value.ndim != 1:
            return None
        dim = 0
    # As the lowering finds the dim's strategy
    # (``reduce_ops._dim_reduction_strategy``): a dim of no block's symbol
    # (a row gathered by ``hl.arange``) is the reduction block of its extent.
    return CompileEnvironment.current().resolve_block_id(
        value.shape[cast("int", dim) % value.ndim]
    )


def _block_has_user_reduce(fn: DeviceFunction, block_index: int) -> bool:
    """Whether an ``hl.reduce`` may reduce ``block_index`` (``_reduced_block_id``
    is the block or None).  Its masked elements fold the user's ``other`` (0
    by default), which need not be its combine's identity: under a sum,
    ``other=1.0`` counts the padded slots, so their number is part of its
    result."""
    from .reduce_ops import has_custom_combine

    env = CompileEnvironment.current()
    canonical = env.canonical_block_id(block_index)
    return any(
        block_id is None or env.canonical_block_id(block_id) == canonical
        for block_id in (
            _custom_reduced_block_id(node)
            if has_custom_combine(node, fn.codegen.get_graph(cast("int", node.args[0])))
            else _reduced_block_id(node)
            for node in _kernel_calls(fn, (_reduce,))
        )
    )


def _block_has_custom_reduce(fn: DeviceFunction, block_index: int) -> bool:
    """Whether an ``hl.reduce`` with a combine function of the user's own
    that this config's code runs reduces ``block_index``, or may (a dim of
    no block): its threads join their accumulators through warp shuffles
    (``reduce_ops._fold_custom_reduce``).

    Only the graphs the roots reach under this config count
    (``loop_nesting.constexpr_live_graph_ids``): not the side of a branch
    that its block sizes leave out, nor the copies that reduction rolling's
    analysis left unreferenced."""
    from ..device_ir import control_flow_child_graph_ids
    from ..host_function import HostFunction
    from .loop_nesting import constexpr_live_graph_ids
    from .reduce_ops import has_custom_combine

    env = CompileEnvironment.current()
    canonical = env.canonical_block_id(block_index)
    graphs = fn.codegen.codegen_graphs
    device_ir = HostFunction.current().device_ir
    live = constexpr_live_graph_ids(device_ir, graphs, fn.config)
    if live is None:
        # No branch that this config decides: every graph the roots reach,
        # both sides of each branch among them.
        reached: set[int] = set()
        pending = list(device_ir.root_ids)
        while pending:
            graph_id = pending.pop()
            if graph_id not in reached:
                reached.add(graph_id)
                for node in graphs[graph_id].graph.nodes:
                    pending.extend(control_flow_child_graph_ids(node))
        live = frozenset(reached)
    return any(
        has_custom_combine(node, fn.codegen.get_graph(cast("int", node.args[0])))
        and (
            (block_id := _custom_reduced_block_id(node)) is None
            or env.canonical_block_id(block_id) == canonical
        )
        for graph in graphs
        if graph.graph_id in live
        for node in graph.graph.nodes
        if node.target is _reduce
    )


def _scanned_block_id(node: torch.fx.Node) -> int | None:
    """The block a scan node runs along, or None for a dim of no block (the
    scan lowering then matches the dim's extent against the blocks,
    ``_resolve_dim_block_id``).  Read from its first input, which has its
    shape: a scan of a tuple has no value of its own in the graph."""
    inputs = node.args[1]
    first = cast(
        "torch.fx.Node", inputs[0] if isinstance(inputs, (tuple, list)) else inputs
    )
    value = cast("torch.Tensor", first.meta["val"])
    return CompileEnvironment.current().get_block_id(
        value.shape[cast("int", node.args[2]) % value.ndim]
    )


def _block_is_scanned(fn: DeviceFunction, block_index: int) -> bool:
    """Whether a scan may run along ``block_index`` (``_scanned_block_id`` is
    the block or None).  Normalization's lane model reads the same blocks
    from ``cute_scanned_block_ids``."""
    env = CompileEnvironment.current()
    canonical = env.canonical_block_id(block_index)
    return any(
        block_id is None or env.canonical_block_id(block_id) == canonical
        for block_id in map(_scanned_block_id, _kernel_calls(fn, (_associative_scan,)))
    )


def _block_loads_under_a_mask(fn: DeviceFunction, block_index: int) -> bool:
    env = CompileEnvironment.current()
    rows = rows_loaded_under_a_mask(fn.codegen.codegen_graphs)
    return env.canonical_block_id(block_index) in rows


def _register_picked_row(
    fn: DeviceFunction, block_index: int, lane_var: str, index_var: str
) -> None:
    """Name the lanes of the row ``block_index`` as packets of the rows that an index
    picks (``CuteLaneState.picked_row_lanes``), if the kernel loads such rows from a
    tensor that takes them (``picks_rows_in_packets``)."""
    from .memory_ops import picks_rows_in_packets

    row = CompileEnvironment.current().canonical_block_id(block_index)
    if row in rows_picked_by_an_index(
        fn.codegen.codegen_graphs, partial(picks_rows_in_packets, fn.codegen)
    ):
        fn.cute_state.lanes.picked_row_lanes[lane_var] = index_var


def _loads_indexed_packets(fn: DeviceFunction, block_index: int) -> bool:
    """Whether the config loads packets through an index along ``block_index``."""
    from .memory_ops import _cute_only_loaded

    row = CompileEnvironment.current().canonical_block_id(block_index)
    return loads_indexed_packets(
        fn.config, fn.codegen, block_index
    ) and row in rows_loaded_by_index(
        fn.codegen.codegen_graphs, partial(_cute_only_loaded, fn.codegen)
    )


def mark_vec_lanes_of_other_blocks(codegen: GenerateAST, reduced: int) -> None:
    """Record the constexpr V-loops that enclose a reduction over the block
    ``reduced`` but iterate another one (``CuteLaneState.unfoldable_vec_lanes``).

    The V-fold of ``cute/hoist_warp_reduce.py`` combines a V-loop's lanes
    before the cross-thread reduce, which is the reduction itself only when
    the lanes are elements of the reduced block.  A vector width on the tile
    of ``s[tile] = x[tile, :].sum(-1)`` gives each lane its own row, so those
    lanes must each reduce on their own and feed one element of the vector
    store.  So must the lanes of a full-slice dim the reduction keeps,
    ``out[tile, :] = x[tile, :, :].sum(-1)`` with the kept row on fewer
    threads than it has elements: that dim's persistent or looped reduction
    strategy walks it in a V-loop of its own (``synthetic_lane_N``,
    ``reduction_vec_lane_N``).  The sum of a matrix product over the
    contracted dim is such a reduction, and the columns of
    ``out[tile, :] = x[tile, :] @ y[:, :]`` such a dim.

    Every strategy that walks a block in a lane loop registers the loop
    under its block id (``DeviceFunction.lane_contexts``): the per-thread
    tile strategies and those two reduction strategies.
    """
    env = CompileEnvironment.current()
    active_block_ids = {
        block for block, loops in codegen.active_device_loops.items() if loops
    }
    if codegen.current_grid_state is not None:
        active_block_ids.update(codegen.current_grid_state.block_ids)
    canonical = env.canonical_block_id(reduced)
    unfoldable = codegen.device_function.cute_state.lanes.unfoldable_vec_lanes
    for other, context in codegen.device_function.lane_contexts.items():
        if (
            context.vec_lane_var is not None
            and other in active_block_ids
            and env.canonical_block_id(other) != canonical
        ):
            unfoldable.add(context.vec_lane_var)


def _merges_tiles(numel: sympy.Expr) -> bool:
    """Whether a reduced dim of ``numel`` elements is several tiles, merged by a
    reshape: their block sizes multiplied."""
    env = CompileEnvironment.current()
    return (
        len(numel.free_symbols) >= 2
        and numel == sympy.prod(numel.free_symbols)
        and all(env.get_block_id(symbol) is not None for symbol in numel.free_symbols)
    )


def check_merged_tiles_have_their_own_block(
    state: CodegenState, block_index: int, value: torch.Tensor, dim: int
) -> None:
    """Refuse a reduction over tiles that a reshape merges, if the block ``block_index`` that
    was found for ``dim`` is not of these tiles.

    Dims of one size share a reduction block.  Here it is that of the row of ``w``, which
    has 16 threads on axis 0, and the tiles have 2 x 8 threads on axes 1 and 2::

        for a, b in hl.tile([2, 8], block_size=[2, 8]):
            total = total + x[i, a, b].reshape(-1).sum(-1)
        ...
        out[i] = w[i, :].sum(-1)

        cute.arch.warp_reduction_sum(x_i_a_b, threads_in_group=16)

    Under ``block=(16, 2, 8)`` the 16 threads that the first sum adds up hold the same
    element.  ``x[i, a, b].sum(-1).sum(-1)`` takes the threads of the tiles.  If the tiles
    hold one value, as ``hl.zeros([a, b])`` does, any 16 threads have them all."""
    size = value.size(dim)
    numel = _symint_expr(size) if isinstance(size, torch.SymInt) else None
    if numel is None or not _merges_tiles(numel):
        return
    block = CompileEnvironment.current().block_sizes[block_index]
    if block.numel != numel and not _reduces_repeated_value(state, dim, merged=True):
        raise exc.BackendUnsupported(
            "cute",
            "a reduction over tiles that a reshape merges, in a kernel with another dim of "
            f"as many elements ({block.size}), on whose threads the tiles are not. Reduce "
            "the tiles one at a time: x[a, b].sum(-1).sum(-1)",
        )


def _reduces_repeated_value(
    state: CodegenState, dim: int, *, merged: bool = False
) -> bool:
    """Whether the reduced value is proven to be the same along ``dim``, which can be
    ``merged`` from several."""
    # The sum of a mean takes its input in a list:
    #     mean_extra = _inductor_lowering_extra([_mask_to])
    #     mean = torch.ops.aten.mean.dim(None, [-1], _extra_args=[mean_extra])
    inputs = [] if state.fx_node is None else state.fx_node.all_input_nodes
    return len(inputs) == 1 and explicitly_replicated_axis(
        inputs[0], dim, merged=merged
    )


class CuteReductionEmitter(ReductionEmitter[S]):
    """The lane-loop reduction machinery every CuTe reduction strategy shares.

    Constructed for a bare ``ReductionStrategy``; the three strategy-kind
    emitters below extend it.
    """

    def ensure_row_mask(self) -> None:
        """Keep a full slice's mask when a sibling root widens its axis.

        For a 16-column row on 32 threads, even a full trip needs a
        predicate: thread 16 would store column zero of the next row.
        With several trips or lanes, index < numel alone lets thread 16
        write thread zero's next element. Bound the thread before adding
        the offset, for scalar and whole-vector accesses alike.
        """
        strategy = self.strategy
        if strategy._mask_var is None:
            strategy._mask_var = strategy.fn.new_var(
                f"mask_{strategy.block_index}", dce=True
            )

    def claims_thread_axis(self) -> bool:
        # A reduction left with a single live thread claims no axis (see
        # ``ReductionStrategy._claims_thread_axis``).
        return self.strategy._reduction_thread_count() > 1

    def record_axis_branch_path(self, state: CodegenState) -> None:
        # Record the branch path under which this reduction claims its thread
        # axis, so a free ``hl.arange`` in a mutually-exclusive sibling grid
        # branch reuses this axis instead of claiming a fresh one that would
        # widen the launch block and race this single-axis reduction. No-op
        # outside a dynamic ``_if`` branch.
        if self.claims_thread_axis():
            record_strategy_axis_branch_path(
                state.codegen, self.strategy._get_thread_axis()
            )

    def record_reduction(self, state: CodegenState) -> None:
        strategy = self.strategy
        mark_vec_lanes_of_other_blocks(state.codegen, strategy.block_index)
        # The launch keeps the axis of the reduction also if no operand reads it,
        # as of a value that is the same along the reduced dim (a reduction on one
        # thread has an axis of one, or a tile's).  Of
        # ``x[i, j, k].reshape(i, -1).sum(-1)`` the elements lie on the threads of
        # ``j`` and ``k``, and the reduction's own axis has none.
        block = CompileEnvironment.current().block_sizes[strategy.block_index]
        if not (isinstance(block.size, torch.SymInt) and _merges_tiles(block.numel)):
            state.device_function.cute_state.lanes.warp_reduction_axes.add(
                strategy._get_thread_axis()
            )

    def record_warp_reduction(self) -> None:
        strategy = self.strategy
        threads = strategy._reduction_thread_count()
        if isinstance(strategy, BlockReductionStrategy):
            layout = strategy.fn.tile_strategy
            axis = layout.thread_axis_for_block_id(strategy.block_index)
        else:
            axis = strategy._get_thread_axis()
        if threads <= _CUTE_WARP_REDUCTION_THREADS and axis is not None:
            strategy.fn.cute_state.lanes.record_warp_reduction(threads, {axis: 1})

    def _vector_lane_loop_var(self) -> str | None:
        """The lane variable of the VECTORIZED device lane loop that
        distributes this reduction block, or ``None``.

        Such a loop walks several packets per thread per trip, and the
        two-pass lane marker declines it
        (``CuteBlockReductionEmitter.emit_device_lane_loop_marker``), so the
        strided reduce below is emitted once per lane and reduces one lane's
        packet.  ``cute/fold_lane_reductions.py`` folds those per-lane
        partials across the unrolled lanes; it finds the sites through
        ``cute_state.lane_fold_reduce_sites`` (``record_lane_fold_site``).
        """
        strategy = self.strategy
        if not isinstance(strategy, BlockReductionStrategy):
            return None
        for loops in strategy._codegen.active_device_loops.values():
            for loop_state in loops:
                if (
                    isinstance(loop_state, DeviceLoopState)
                    and strategy.block_index in loop_state.lane_loop_blocks
                    and isinstance(loop_state.strategy, PerThreadNDTileStrategy)
                    and loop_state.strategy.lane_context(strategy.block_index).vec_width
                    != 1
                ):
                    return loop_state.strategy._lane_var_by_block.get(
                        strategy.block_index
                    )
        return None

    def record_lane_fold_site(self, call_text: str) -> None:
        """Register a cross-thread reduce emitted inside a vectorized lane
        loop over its own block (see ``_vector_lane_loop_var``): the grouped
        strided helpers and the direct single-warp ``warp_reduction_*``."""
        strategy = self.strategy
        lane_var = self._vector_lane_loop_var()
        if lane_var is None:
            return
        lanes = strategy.fn.cute_state.lanes
        lanes.lane_fold_reduce_sites.setdefault(lane_var, set()).add(
            fold_site_key(call_text)
        )
        lanes.lane_fold_site_identities.setdefault(lane_var, set()).add(
            fold_site_identity(call_text)
        )

    def _lane_reduce_cluster_n(self, state: CodegenState) -> int:
        """Thread-block-cluster width the reduction of ``state``'s node
        combines across: that of the lane-looped lane_strategy that
        distributes this reduction block, or 1.

        Inside the block's loop that is the split of the loop.  After the
        loop has exited, only the sum of a carry that folded the loop's
        lanes reads what a split divided (``lane_merged_carries``, which
        records such sums with their loop's width): the loop left each
        thread the partial of its own CTA's slice, so the sum combines
        across the cluster as a reduction inside that loop does.  Any other
        value with the block's dim there (a broadcast) is computed alike by
        every CTA of the cluster, and its reduction stays within the CTA."""
        strategy = self.strategy
        if not isinstance(strategy, BlockReductionStrategy):
            return 1
        for loops in strategy._codegen.active_device_loops.values():
            for loop_state in loops:
                width = loop_cluster_n(loop_state, strategy.block_index)
                if width is not None:
                    return width
        node = state.fx_node
        if node is None:
            return 1
        widths = strategy.fn.cute_state.lanes.lane_merged_carry_sums.get(node, {})
        block = CompileEnvironment.current().canonical_block_id(strategy.block_index)
        return widths.get(block, 1)

    def _lane_reduce_threads_in_group(self) -> int | None:
        """Return ``threads_in_group`` for a two-pass lane reduction over this
        block, or ``None`` when this reduction is not over a lane-distributed
        block.

        When the block is split across a per-thread lane loop, the per-lane
        partials must first be accumulated across the lane loop and then
        combined across the live thread axis (``threads_in_group``). A value of
        1 means the block has no live thread axis (a pure lane loop), so the
        accumulator alone is the result.
        """
        strategy = self.strategy
        # A synthetic reduction lane (PersistentReductionStrategy) always
        # distributes the reduction axis across a lane loop; the live thread
        # axis is ``_reduction_thread_count`` wide.
        if (
            isinstance(strategy, PersistentReductionStrategy)
            and strategy._synthetic_cute_lane_var is not None
        ):
            return max(1, strategy._reduction_thread_count())
        if not (
            strategy._reduction_block_has_lane_loops()
            or strategy._reduction_block_in_device_lane_loop()
        ):
            return None
        threads = strategy._reduction_thread_count()
        return max(1, threads)

    def _reshape_merged_reduction_group_params(
        self,
    ) -> tuple[int, int, str] | None:
        """Return ``(pre, group_span, lane_expr)`` for a reshape-merged
        reduction, including a contiguous or entirely serial source layout.

        When ``x[tile0, tile1, tile2].reshape(tile0, -1).sum(-1)`` merges
        ``tile1`` (a live thread axis) and ``tile2`` (a lane loop) into a
        single synthetic reduction block, the reduction's live thread axis
        (``tile1``) shares the launch warp with the *unrelated* ``tile0``
        row axis. A plain ``cute.arch.warp_reduction_*(threads_in_group=N)``
        folds together CONSECUTIVE warp lanes, so it would sum across both
        ``tile1`` AND ``tile0`` (cross-contaminating rows). Instead the
        reduction must be grouped/strided so each lane only combines the
        lanes that share its ``tile0`` coordinate.

        This computes the ``pre`` (product of live thread extents on axes
        *below* the reduce axis) and ``group_span`` (``pre`` times the
        reduce axis extent) used by ``_cute_grouped_reduce_warp``. A contiguous
        group still needs an explicit source-lane owner when reshaping removes
        the synthetic coordinate. Unsupported source layouts return ``None``.
        """
        strategy = self.strategy
        env = CompileEnvironment.current()
        backend = env.backend
        numel = env.block_sizes[strategy.block_index].numel
        if not isinstance(numel, sympy.Expr):
            return None
        if numel != sympy.prod(numel.free_symbols):
            return None
        # Source block ids merged into this reduction dim by the reshape.
        source_block_ids: set[int] = set()
        for symbol in numel.free_symbols:
            if not isinstance(symbol, sympy.Symbol):
                return None
            block_id = env.get_block_id(symbol)
            if block_id is None:
                return None
            source_block_ids.add(env.canonical_block_id(block_id))
        if len(source_block_ids) < 2:
            # A single source block needs no de-interleaving.
            return None
        tile_strategy = strategy.fn.tile_strategy
        # The reduce axis is the (single) live thread axis spanned by the
        # source blocks. A lane-looped source block has ``extent is None``.
        reduce_axis: int | None = None
        reduce_extent = 1
        for block_id in source_block_ids:
            axis = tile_strategy.thread_axis_for_block_id(block_id)
            extent = tile_strategy.thread_extent_for_block_id(block_id)
            if axis is None or extent is None or extent <= 1:
                continue
            if reduce_axis is not None and reduce_axis != axis:
                # More than one live thread axis among the source blocks is
                # not expressible as a single grouped warp reduce.
                return None
            reduce_axis = axis
            reduce_extent = max(reduce_extent, extent)
        if reduce_axis is None:
            # No source axis has hardware lanes. A single serial source lane
            # plus active singleton tiles needs no physical thread reduction.
            owners: set[str] = set()
            for block_id in source_block_ids:
                active = {
                    id(loop): loop
                    for loop in strategy.fn.codegen.active_device_loops.get(
                        block_id, []
                    )
                    if isinstance(loop, DeviceLoopState)
                    and isinstance(loop.strategy, PerThreadNDTileStrategy)
                }
                if len(active) != 1:
                    return None
                loop = next(iter(active.values()))
                if block_id in loop.lane_loop_blocks:
                    owner = cast(
                        "PerThreadNDTileStrategy", loop.strategy
                    )._lane_var_by_block.get(block_id)
                    if owner is None:
                        return None
                    owners.add(owner)
                elif strategy.fn.resolved_block_size(block_id) != 1:
                    return None
            if len(owners) != 1:
                return None
            return 1, 1, "0"
        # Live thread extents of ALL blocks (siblings included) so the linear
        # lane index strides are computed correctly. The reduction block's own
        # synthetic thread axis is excluded -- it is fictional (no real warp
        # lanes back it); the source live axis carries the actual data.
        logical_axis_sizes: dict[int, int] = {reduce_axis: reduce_extent}
        for info in env.block_sizes:
            block_id = info.block_id
            if block_id == strategy.block_index or block_id in source_block_ids:
                continue
            axis = tile_strategy.thread_axis_for_block_id(block_id)
            extent = tile_strategy.thread_extent_for_block_id(block_id)
            if axis is None or extent is None or extent <= 1:
                continue
            logical_axis_sizes[axis] = max(logical_axis_sizes.get(axis, 1), extent)
        pre = 1
        for axis in range(reduce_axis):
            pre *= logical_axis_sizes.get(axis, 1)
        group_span = pre * reduce_extent
        if group_span > 32:
            # Cross-warp grouped reduction is not handled by the marker path.
            return None
        lane_expr = backend.thread_linear_index_expr(logical_axis_sizes)
        if lane_expr is None:
            return None
        return pre, group_span, lane_expr

    def _reshape_physical_reduction_group_params(
        self, state: CodegenState
    ) -> tuple[int, int, str] | None:
        """Prove a merged reduction is distributed entirely over hardware lanes.

        Unlike the serial-lane fallback, every source tile must fit its own
        active physical axis. Two adjacent axes may form one warp group; an
        unrelated axis between them, a partial tile, or a serial source cannot.
        This records layout only. The post-wrap pass must also prove uniform
        execution and the absence of the synthetic coordinate and loop.
        """
        strategy = self.strategy
        env = CompileEnvironment.current()
        numel = env.block_sizes[strategy.block_index].numel
        if (
            strategy.fn.cute_state.lanes.simt_cluster_n != 1
            or not isinstance(numel, sympy.Expr)
            or numel != sympy.prod(numel.free_symbols)
        ):
            return None
        sources: set[int] = set()
        for symbol in numel.free_symbols:
            block_id = env.get_block_id(symbol)
            if block_id is None:
                return None
            sources.add(env.canonical_block_id(block_id))
        if len(sources) < 2:
            return None
        dispatch = strategy.fn.tile_strategy
        source_axes: set[int] = set()
        for block_id in sources:
            active = {
                id(loop): loop
                for loop in state.codegen.active_device_loops.get(block_id, [])
                if isinstance(loop, DeviceLoopState)
                and isinstance(loop.strategy, PerThreadNDTileStrategy)
            }
            if len(active) != 1:
                return None
            loop = next(iter(active.values()))
            if block_id in loop.lane_loop_blocks:
                return None
            size = strategy.fn.resolved_block_size(block_id)
            if size is None:
                return None
            axis = loop.block_thread_axes.get(block_id)
            if axis is None:
                if size != 1:
                    return None
                continue
            if (
                axis not in range(3)
                or dispatch.thread_axis_for_block_id(block_id) != axis
                or dispatch.thread_extent_for_block_id(block_id) != size
                or axis in source_axes
            ):
                return None
            if size > 1:
                source_axes.add(axis)

        # Use only actual active source/sibling axes, not the fictional merged
        # strategy. Final launch dimensions are likewise based on live indices.
        sizes: dict[int, int] = {}
        for block_id, loops in state.codegen.active_device_loops.items():
            for loop in loops:
                if not isinstance(loop, (DeviceGridState, DeviceLoopState)):
                    continue
                axis = loop.block_thread_axes.get(block_id)
                if axis is None or block_id == strategy.block_index:
                    continue
                extent = dispatch.thread_extent_for_block_id(block_id)
                if extent is None or axis not in range(3):
                    return None
                if extent > 1:
                    if axis in sizes and sizes[axis] != extent:
                        return None
                    sizes[axis] = extent
                    if axis in source_axes and block_id not in sources:
                        return None
        if not source_axes:
            return 1, 1, "0"
        first, last = min(source_axes), max(source_axes)
        if any(axis not in source_axes for axis in sizes if first <= axis <= last):
            return None
        pre = 1
        span = 1
        for axis in range(last + 1):
            extent = sizes.get(axis, 1)
            if extent <= 0 or extent & (extent - 1):
                return None
            if axis < first:
                pre *= extent
            span *= extent
        if span > 32:
            return None
        lane_expr = env.backend.thread_linear_index_expr(sizes)
        return (pre, span, lane_expr) if lane_expr is not None else None

    def _lane_reduce_marker_unsupported(self, state: CodegenState) -> bool:
        """Return True when the two-pass lane-reduction marker cannot be
        handled by the ``split_lane_loop_reductions`` post-pass, so the caller
        must fall back to the existing single-pass path.

        Two situations are unsupported:

        * An active *serial* device loop (over a different block) wraps this
          reduction inside the lane scope. The post-pass splits the lane loop
          at its top level, but here the reduction needs the lanes reduced
          *per* serial iteration (the lane loop is outside the serial loop).
        * An active ``LoopedReductionStrategy`` already rolls this block: the
          rolled loop carries its own accumulator (and vec-fold) for the lane
          reduction, so emitting a marker would double-handle it.
        """
        strategy = self.strategy
        # Bound at call time: tests patch ``generate_ast.GenerateAST`` with a
        # fake codegen class and expect this ``isinstance`` to see it.
        from ..generate_ast import GenerateAST

        # A serial device loop may enclose the lane that owns this reduction.
        # Its complete lane reduction then remains inside each serial iteration.
        # Use the live statement-list frontier to establish this order; block
        # numbers and insertion order do not describe lexical nesting.
        scope_positions: dict[int, int] = {}
        owner_scope: int | None = None
        if isinstance(state.codegen, GenerateAST):
            scope_positions = {
                id(statements): index
                for index, statements in enumerate(state.codegen.statements_stack)
            }
            owner_scopes = {
                scope_positions[id(loop.inner_statements)]
                for loops in state.codegen.active_device_loops.values()
                for loop in loops
                if isinstance(loop, DeviceLoopState)
                and strategy.block_index in loop.lane_loop_blocks
                and id(loop.inner_statements) in scope_positions
            }
            if len(owner_scopes) == 1:
                owner_scope = next(iter(owner_scopes))

        for block_id, loops in state.codegen.active_device_loops.items():
            for loop_state in loops:
                if not isinstance(loop_state, DeviceLoopState):
                    continue
                if isinstance(loop_state.strategy, LoopedReductionStrategy):
                    # The rolled reduction owns the lane reduction over its
                    # block; defer to its accumulate / vec-fold machinery.
                    if block_id == strategy.block_index:
                        return True
                    continue
                if (
                    block_id != strategy.block_index
                    and block_id not in loop_state.block_thread_axes
                    and block_id not in loop_state.lane_loop_blocks
                ):
                    serial_scope = scope_positions.get(id(loop_state.inner_statements))
                    if (
                        owner_scope is not None
                        and serial_scope is not None
                        and serial_scope < owner_scope
                    ):
                        continue
                    # The reduction's lane loop is OUTSIDE this serial device
                    # loop. A synthetic-lane PersistentReductionStrategy can be
                    # repaired by the ``interchange_lane_outside_serial_reductions``
                    # post-pass (it splits the lane loop into a lane-inside-mb
                    # two-pass nest for the broadcast consumer plus a
                    # lane-outside-mb nest for any per-feature accumulators), so
                    # keep emitting the marker in that case. Other (non-synthetic)
                    # situations remain unsupported.
                    if (
                        isinstance(strategy, PersistentReductionStrategy)
                        and strategy._synthetic_cute_lane_var is not None
                    ):
                        continue
                    return True
        return False

    def _lane_reduce_owner(
        self,
        state: CodegenState,
        *,
        reshape_group: tuple[int, int, str] | None = None,
    ) -> str:
        """Return the actual serial lane that distributes this reduction axis."""
        strategy = self.strategy
        if isinstance(strategy, PersistentReductionStrategy):
            if strategy._synthetic_cute_lane_var is not None:
                # Reshape may merge existing tile axes without redistributing
                # their values. In that case the synthetic index is unused
                # and DeviceGridState drops its loop. Recover the one concrete
                # serial lane from the merged dimension's source-block symbols.
                env = CompileEnvironment.current()
                numel = env.block_sizes[strategy.block_index].numel
                source_blocks: set[int] = set()
                if isinstance(numel, sympy.Expr) and numel == sympy.prod(
                    numel.free_symbols
                ):
                    for symbol in numel.free_symbols:
                        if not isinstance(symbol, sympy.Symbol):
                            source_blocks.clear()
                            break
                        block_id = env.get_block_id(symbol)
                        if block_id is None:
                            source_blocks.clear()
                            break
                        source_blocks.add(env.canonical_block_id(block_id))
                if len(source_blocks) >= 2:
                    owners: set[str] = set()
                    covered: set[int] = set()
                    for block_id in source_blocks:
                        active = {
                            id(loop): loop
                            for loop in state.codegen.active_device_loops.get(
                                block_id, []
                            )
                            if isinstance(loop, DeviceLoopState)
                            and isinstance(loop.strategy, PerThreadNDTileStrategy)
                        }
                        if len(active) != 1:
                            continue
                        loop = next(iter(active.values()))
                        if block_id in loop.lane_loop_blocks:
                            owner = cast(
                                "PerThreadNDTileStrategy", loop.strategy
                            )._lane_var_by_block.get(block_id)
                            if owner is not None:
                                owners.add(owner)
                                covered.add(block_id)
                        elif block_id in loop.block_thread_axes:
                            covered.add(block_id)
                        elif strategy.fn.resolved_block_size(block_id) == 1:
                            # An active singleton tile contributes no lane or
                            # hardware coordinate to the merged reduction.
                            covered.add(block_id)
                    if (
                        covered == source_blocks
                        and len(owners) == 1
                        and strategy.fn.cute_state.lanes.simt_cluster_n == 1
                        and reshape_group is not None
                    ):
                        # Keep the synthetic owner for now: a value can still
                        # use that coordinate despite having a merged shape.
                        # Only the post-wrap body can prove its loop was dead.
                        record = (next(iter(owners)), *reshape_group)
                        previous = strategy.fn.cute_state.lanes.reshape_lane_fallbacks.setdefault(
                            strategy._synthetic_cute_lane_var, record
                        )
                        if previous != record:
                            raise exc.BackendUnsupported(
                                "cute", "reshape reduction has conflicting lane owners"
                            )
                return strategy._synthetic_cute_lane_var
        states = [
            loop
            for loops in state.codegen.active_device_loops.values()
            for loop in loops
        ]
        if state.codegen.current_grid_state is not None:
            states.append(state.codegen.current_grid_state)
        for loop in states:
            if (
                not isinstance(loop, (DeviceGridState, DeviceLoopState))
                or strategy.block_index not in loop.lane_loop_blocks
            ):
                continue
            owner_strategy = loop.strategy
            if isinstance(owner_strategy, PerThreadNDTileStrategy):
                owner = owner_strategy._lane_var_by_block.get(strategy.block_index)
                if owner is not None:
                    vector_loop = owner_strategy.lane_context(
                        strategy.block_index
                    ).vloop
                    if vector_loop is not None:
                        setattr(vector_loop, HELION_VECTOR_REDUCTION_OWNER_ATTR, owner)
                    return owner
            elif isinstance(owner_strategy, PerThreadFlattenedTileStrategy):
                if owner_strategy._lane_var is not None:
                    vector_loop = owner_strategy.lane_context(
                        owner_strategy.block_ids[-1]
                    ).vloop
                    if vector_loop is not None:
                        setattr(
                            vector_loop,
                            HELION_VECTOR_REDUCTION_OWNER_ATTR,
                            owner_strategy._lane_var,
                        )
                    return owner_strategy._lane_var
        raise exc.BackendUnsupported("cute", "reduction lane owner is not proven")


def _reads_padded_range_load(
    cg: GenerateAST, reduction: torch.fx.Node, block_id: int
) -> bool:
    """Whether ``reduction`` reduces, through dtype conversions only, a load
    masked to the padded range on ``block_id``'s lanes (``_cute_combined_mask``
    bounds a load indexed by such a range, or by pointwise ops on it, by the
    range's length)."""
    # A composite lowering (``_inductor_lowering_extra``: ``var_mean`` sums
    # ``(x - mean) ** 2``) reduces values of its own, so only a reduction
    # whose argument is the reduced value counts.
    value = reduction.args[0] if reduction.args else None
    while isinstance(value, torch.fx.Node) and value.target in (
        torch.ops.prims.convert_element_type.default,
        torch.ops.aten._to_copy.default,
    ):
        value = value.args[0]
    if not isinstance(value, torch.fx.Node) or value.target is not memory_ops.load:
        return False
    index = value.args[1]
    bound = cute_codegen_state(cg).padded_range_blocks
    return isinstance(index, (list, tuple)) and any(
        bound.get(source) == block_id
        for source in map(cute_arange_index_source, index)
        if source is not None
    )


def select_past_padded_ranges(
    state: CodegenState,
    input_name: str,
    ranges: Sequence[tuple[str, int | str]],
    fill: float | bool,
    acc_dtype: torch.dtype,
) -> str:
    """A variable holding ``input_name`` with the lanes past padded ranges set
    to ``fill``: each of ``ranges`` is the index of a reduction dim's lanes and
    the length of the range on them (``cute_padded_range_length``).  The
    select is in the dtype the reduction accumulates in: the lowering's values
    of a half precision input are float32 already, and a select in the input's
    dtype would round them (and overflow a squared deviation) before the sum.
    """
    env = CompileEnvironment.current()
    backend = env.backend
    # CuTe cannot select between float8 scalars (``_mask_to``).
    select_dtype = (
        torch.float32
        if acc_dtype.itemsize == 1 and acc_dtype.is_floating_point
        else acc_dtype
    )
    index_dtype = env.index_type()
    in_range = " and ".join(
        f"{index_dtype}({index}) < {length}" for index, length in ranges
    )
    masked = expr_from_string(
        f"({{value}} if {in_range} else {{fill}})",
        value=backend.cast_ast(expr_from_string(input_name), select_dtype),
        fill=backend.cast_ast(expr_from_string(constant_repr(fill)), select_dtype),
    )
    if select_dtype != acc_dtype:
        masked = backend.cast_ast(masked, acc_dtype)
    return state.codegen.lift(masked, prefix="padded_range_masked").id


class CutePersistentReductionEmitter(
    CuteReductionEmitter[PersistentReductionStrategy], PersistentReductionEmitter
):
    """Thread layout, synthetic lanes and cross-warp combines of a
    full-extent (persistent) reduction."""

    # Set while ``reduce_ops._reduce_along`` emits the reductions of an
    # hl.reduce input whose lanes past each padded range hold hl.reduce's
    # ``other`` already (``reduce_ops._fill_padded_range_lanes``): they are
    # elements of the reduction then, as on Triton, and the identity would
    # replace them.
    padded_range_filled: bool = False
    computed_extent: bool = False
    computed_bucket_keyed: bool = False
    runtime_extent: bool = False

    def claims_thread_axis(self) -> bool:
        if self.strategy._cute_axis_partner is not None:
            # Indexes a sibling's axis (``plan_axis_partner``).
            return False
        return super().claims_thread_axis()

    def reject_int_argument_extent(self, numel: object) -> None:
        env = CompileEnvironment.current()
        if (int_argument := _int_argument_symbol(numel)) is not None:
            # The thread layout below is sized from the bound value's hint
            # and fixed at codegen; a register dim ``hl.zeros([tile, bsz])``
            # with ``bsz`` an int argument then holds the hint's elements at
            # every call, dropping or repeating the dim's at another value
            # (an int argument is not part of the specialization key).
            raise exc.BackendUnsupported(
                env.backend.name,
                f"a reduction dim sized by the int argument {int_argument}: the "
                "persistent reduction's thread layout is fixed at codegen from "
                "the bound value and would not follow the argument",
            )

    def plan_hint_bucket(self, extent: object, size_hint: int) -> int | None:
        if isinstance(extent, sympy.Expr) and extent.free_symbols:
            env = CompileEnvironment.current()
            if not extent.free_symbols.isdisjoint(env.host_layout_samples):
                # The host computes this tensor after binding. No input
                # size key can tell which bucket its reduction will need.
                self.computed_extent = True
                return next_power_of_2(size_hint)
            # The same layout follows a dynamic tensor size only within the
            # hint's power-of-2 bucket; the bound kernel keys that bucket.
            cute_env_state(env).hint_sized_reduction_extents.add(extent)
            return next_power_of_2(size_hint)
        return None

    def plan_unpadded_extent(
        self, fn: DeviceFunction, block_index: int, numel: int
    ) -> bool:
        # ``cute_unpadded_rows``: a row whose length is not a power of two
        # runs unpadded when the config gives it a whole number of warps that
        # one vector per thread covers exactly (768 = 96 threads x 8), the
        # multi-warp vector row ``plan_synthetic_lanes`` keeps.  A row an
        # ``hl.reduce`` reduces keeps its padded slots, which fold the user's
        # ``other`` (``cute_user_reduce_block_ids``).
        #
        # A resident row holds ``threads x lanes`` elements in registers and
        # needs no knob: it runs unpadded whenever the requested threads tile
        # it in whole lanes (``resident_row_layout``).  The lowering proves
        # the rest of its layout, and refuses the config where it cannot.
        if (
            block_index
            in CompileEnvironment.current().config_spec.cute_user_reduce_block_ids
        ):
            return False
        if supports_resident_threads(fn, block_index):
            return resident_row_layout(
                _configured_block_entry(fn, "num_threads", block_index, 0), numel
            )
        if fn.config.config.get("cute_unpadded_rows") is not True:
            return False
        return unpadded_row_layout(
            _configured_block_entry(fn, "num_threads", block_index, 0),
            _configured_block_entry(fn, "cute_vector_widths", block_index, 1),
            numel,
        )

    def _key_computed_sample(self) -> None:
        # Rebind if an input bucket that sized a fixed or bounded layout
        # changes (e.g. the columns of x[perm]). The actual width can still
        # differ from the sample, so the capacity guard must stay.
        env = CompileEnvironment.current()
        extent = env.block_sizes[self.strategy.block_index].numel
        assert isinstance(extent, sympy.Expr)
        # A subscript of a computed tensor can sample an earlier field,
        # and slicing can make the width an expression in that field.
        # Unwind in reverse creation order, just for this binding hint.
        # As in the descriptor pass, key only expressions in input sizes.
        # Don't ask the autotuner to rebind a width that has no key.
        for symbol, sample in reversed(env.host_layout_samples.items()):
            if sample is not None and symbol in extent.free_symbols:
                extent = extent.xreplace({symbol: sample})
        from .runtime_hooks import _input_size_of

        if extent.free_symbols and all(
            isinstance(symbol, sympy.Symbol) and _input_size_of(env, symbol) is not None
            for symbol in extent.free_symbols
        ):
            cute_env_state(env).hint_sized_reduction_extents.add(extent)
            self.computed_bucket_keyed = True

    def plan_max_threads(self, max_threads: int) -> int:
        strategy = self.strategy
        max_threads = cute_live_reduction_threads(max_threads)
        if self.computed_extent:
            env = CompileEnvironment.current()
            state = cute_env_state(env)
            # Scans plan their carry and direction from the step count.
            # Matmul has its own fold over K and static fragment layouts.
            # Neither uses the scalar reduction's variable-length walk.
            block = env.canonical_block_id(strategy.block_index)
            if (
                state.runtime_reduction_lanes is not False
                and not _block_is_scanned(strategy.fn, strategy.block_index)
                and not any(
                    axis is not None and env.canonical_block_id(axis) == block
                    for fact in env.config_spec.matmul_facts
                    for axis in (fact.m_block_id, fact.n_block_id, fact.k_block_id)
                )
            ):
                self.runtime_extent = True
                state.runtime_reduction_lanes = True
            else:
                self._key_computed_sample()
        # Indexed reductions (argmin/argmax) on CuTe only have a
        # warp-level reduction primitive that takes
        # ``threads_in_group <= 32``. A variable-length lane walk also
        # combines per-thread partials with this warp primitive, and so
        # does the fold of a custom ``hl.reduce``.
        if (
            self.runtime_extent
            or _block_has_indexed_reduction(strategy.fn, strategy.block_index)
            or _block_has_custom_reduce(strategy.fn, strategy.block_index)
        ):
            max_threads = min(max_threads, _CUTE_WARP_REDUCTION_THREADS)
        return max_threads

    def plan_thread_count(self, size_hint: int, max_threads: int) -> None:
        strategy = self.strategy
        # Persistent reductions use the same per-block thread-count
        # knob as rolled reductions.  A smaller live subgroup keeps
        # unrelated tile axes from inflating the CTA and lets each
        # thread retain a short contiguous reduction fragment.
        requested = _configured_block_entry(
            strategy.fn, "num_threads", strategy.block_index, 0
        )
        if isinstance(requested, int):
            strategy._cute_requested_threads = requested
        if isinstance(requested, int) and 0 < requested < strategy._thread_count:
            strategy._thread_count = requested
        elif isinstance(requested, int) and self._takes_a_wider_slices_count(requested):
            strategy._thread_count = requested
            if strategy._mask_var is None:
                strategy._mask_var = strategy.fn.new_var(
                    f"mask_{strategy.block_index}", dce=True
                )
        elif (
            requested == 0
            and size_hint > max_threads
            and _cute_is_folded_matmul_contraction(strategy.block_index)
        ):
            # A matmul contraction longer than the CTA's threads is
            # split into synthetic lanes, which the scalar fallback
            # folds serially per output element
            # (``emit_cute_synthetic_lane_fold_mm``): more threads on
            # it would only repeat that fold.  The free tile axes take
            # them instead.
            strategy._thread_count = 1

    def _takes_a_wider_slices_count(self, requested: int) -> bool:
        """Whether this full slice, of fewer elements than the ``requested`` threads,
        keeps them: another slice of the row spells the count and has that many
        elements, so the two can share a thread axis (``plan_axis_partner``), if both
        may take packets (``takes_slice_packets``).  The threads past this one are
        masked."""
        strategy = self.strategy
        fn = strategy.fn
        env = CompileEnvironment.current()
        spec = env.config_spec
        block_index = strategy.block_index
        if requested <= strategy._thread_count or not self._takes_packets(block_index):
            return False
        for other in spec.reduction_block_ids:
            numel = env.block_sizes[other].numel
            if (
                other != block_index
                and self._takes_packets(other)
                and _configured_block_entry(fn, "num_threads", other, 0) == requested
                and isinstance(numel, (int, sympy.Integer))
                and int(numel) >= requested
                and fn.tile_strategy.blocks_share_one_root(block_index, other)
                and not _cute_blocks_share_a_value(env, block_index, other)
            ):
                return True
        return False

    def plan_resident_reduction(self) -> bool:
        return supports_resident_threads(self.strategy.fn, self.strategy.block_index)

    def prove_merged_tiled_extent(self, numel: object) -> bool:
        return isinstance(numel, sympy.Expr) and _merges_tiles(numel)

    def prove_lanes_keep_threads(
        self, threads: int, numel: object, size_hint: int
    ) -> bool:
        # Past one warp, a row that walks synthetic lanes (its padded extent
        # is wider than its threads, or it is a merged tiled extent) folds
        # them to a warp.  A vector row, a register tile or a resident row
        # would keep its threads, but they count as folding here.
        return threads <= _CUTE_WARP_REDUCTION_THREADS or (
            next_power_of_2(max(1, size_hint)) <= threads
            and not self.prove_merged_tiled_extent(numel)
        )

    def plan_synthetic_lanes(
        self,
        lane_extent: int | None,
        size_hint: int,
        mask_var: str | None,
        merged_tiled_extent: bool,
        numel: sympy.Expr,
    ) -> None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        block_index = strategy.block_index
        fn = strategy.fn
        # A block indexing its partner's axis keeps the partner's thread
        # count: each thread then walks its own lanes, the surplus masked
        # (``plan_axis_partner``).  Where a reduction reduces this block too,
        # those threads combine their folds as the partner's own do.
        shared_axis = strategy._cute_axis_partner is not None
        if strategy._unpadded_extent:
            # ``plan_unpadded_extent`` admitted the config's layout, one vector
            # per thread; nothing past the row may be addressed, so any other
            # outcome refuses the config.
            lane_extent = self._unpadded_lanes(size_hint, shared_axis)
        if (
            lane_extent is not None
            and mask_var is not None
            and not shared_axis
            and not merged_tiled_extent
            and self._plan_unrolled_masked_row(numel)
        ):
            # The mask covers the padded slots of its chunks, which need not
            # tile a power of two (``tiled_row_threads``).
            return
        if self._plan_slice_packets(numel) or self._plan_packet_scan(numel):
            return
        if (
            lane_extent is not None
            and not shared_axis
            and not strategy._unpadded_extent
        ):
            # Uneven synthetic slices would let an unmasked vector or
            # register row access beyond its padded reduction extent.
            # Keep a power-of-two live count within the thread budget
            # so every slice fits, then plan the layout from that count
            # (``tiled_row_threads`` keeps threads whose slices tile it).
            tiled = tiled_row_threads(strategy._thread_count, size_hint)
            if tiled != strategy._thread_count:
                strategy._thread_count = tiled
                lane_extent = env.backend.create_synthetic_reduction_lanes(
                    tiled, size_hint
                )
        # A merged tiled axis can still contain a serial source lane
        # when its configured total extent fits in one warp. Keep an
        # explicit logical owner for the reduction; after wrapping,
        # resolve_pruned_lane_owners maps unused synthetic coordinates
        # back to the proven source lane and its physical subgroup.
        if lane_extent is None and merged_tiled_extent:
            lane_extent = 1
        # One complete vector per live thread: the requested V exactly
        # covers each thread's synthetic slice, so the lane loop is a
        # constexpr V-fold with no loop-carried lanes.  The memory-op
        # gate independently caps each load/store at 16 bytes for its
        # dtype.
        requested_vec = 1
        if mask_var is None and not strategy._cute_resident_reduction:
            configured_vec = _configured_block_entry(
                fn, "cute_vector_widths", block_index, 1
            )
            if isinstance(configured_vec, int) and configured_vec > 1:
                requested_vec = configured_vec
        # The synthetic lane loop folds each lane into a per-thread
        # accumulator that is then combined across the live threads.
        # A single warp reduction is only correct within one warp, so
        # a lane-looped multi-warp group caps its thread count to the
        # warp size and lets the lane loop grow to cover the rest;
        # otherwise the group silently drops lanes (#2643).  A
        # one-vector-per-thread row keeps its warp-aligned multi-warp
        # thread count instead (``row_len / V`` threads, e.g. 128 for
        # a 1024-wide bf16 row): its finalize combines the per-thread
        # V-folds with the cross-warp two-stage shared reduce (see
        # ``_sibling_axis_group_params``), matching the one-LDG.128
        # -per-thread shape of the Triton kernel instead of a 32-thread
        # CTA looping over scalar lanes.  So does a row on the threads of
        # another one (``_reduction_axis_partner``), however many lanes
        # each of them walks.
        vector_row = (
            lane_extent is not None
            and requested_vec > 1
            and lane_extent == requested_vec
        )
        multiwarp_vector_row = (
            vector_row and strategy._thread_count % _CUTE_WARP_REDUCTION_THREADS == 0
        )
        # A scalar lane over one-vector tile wrappers nests OUTSIDE
        # them as a trace-time register tile (see
        # ``DeviceGridState.nest_reduction_lane_outside_vector_tiles``)
        # whose finalize combines each tile element across the group
        # with the cross-warp column reduce, so it keeps a multi-warp
        # thread count too.  The prediction mirrors the grid-time
        # check; ``codegen_preamble`` rejects the config if the grid
        # turns out not to match.
        strategy._cute_register_tile_predicted = (
            not vector_row
            and mask_var is None
            and lane_extent is not None
            and lane_extent > 1
            and not strategy._cute_resident_reduction
            and thread_budget.register_tile_shape(fn, block_index, lane_extent)
        )
        multiwarp_register_tile = (
            strategy._cute_register_tile_predicted
            and strategy._thread_count % _CUTE_WARP_REDUCTION_THREADS == 0
        )
        # A row of several whole vectors per thread (``whole_vector_lanes``:
        # the chunked rows below, ``threads * V`` elements apart) keeps its
        # whole warps too where one warp would not hold it as whole
        # vectors: its finalize is the vector row's, the per-thread folds
        # of all its chunks combined by the cross-warp two-stage shared
        # reduce.  Capped to one warp, 256 threads of two 16-wide chunks
        # over a bf16 rdim of 8192 became 32 threads of 256 cyclic scalar
        # lanes (46 us where the requested layout runs 4 us).  A row that
        # one warp holds as whole vectors (at most ``32 *
        # MAX_VECTOR_ROW_LANES`` elements) keeps the cap: that warp's
        # chunks fold with shuffles alone, with no shared round trip, and
        # ran a bf16 LayerNorm of 25088 x 512 in 14.3 us where its two
        # warps of chunks ran 17.0.  A padded row's chunks are
        # ``_plan_unrolled_masked_row``'s.
        multiwarp_chunked_row = (
            not vector_row
            and mask_var is None
            and not shared_axis
            and requested_vec > 1
            and strategy._thread_count % _CUTE_WARP_REDUCTION_THREADS == 0
            and not strategy._unpadded_extent
            and not strategy._cute_resident_reduction
            and not strategy._cute_register_tile_predicted
            and whole_vector_lanes(lane_extent, requested_vec)
            and not whole_vector_lanes(
                env.backend.create_synthetic_reduction_lanes(
                    _CUTE_WARP_REDUCTION_THREADS, size_hint
                ),
                requested_vec,
            )
            and fits_row_packets(
                env.config_spec.cute_row_itemsizes.get(
                    env.canonical_block_id(block_index)
                ),
                requested_vec,
                env.config_spec.target_device_capability,
            )
            and not _block_is_scanned(fn, block_index)
        )
        if (
            lane_extent is not None
            and not shared_axis
            and strategy._thread_count > _CUTE_WARP_REDUCTION_THREADS
            and not strategy._cute_resident_reduction
            and not multiwarp_vector_row
            and not multiwarp_register_tile
            and not multiwarp_chunked_row
        ):
            strategy._thread_count = _CUTE_WARP_REDUCTION_THREADS
            lane_extent = env.backend.create_synthetic_reduction_lanes(
                strategy._thread_count, size_hint
            )
        if (
            lane_extent is not None
            and mask_var is not None
            # A resident row's registers span its whole feature extent,
            # threads x lanes (``ResidentReductionLayout``).
            and not strategy._cute_resident_reduction
            and not _block_has_user_reduce(fn, block_index)
        ):
            lane_extent = _live_lane_extent(
                lane_extent,
                numel,
                strategy._thread_count,
                proven_bounds=fn.config.config.get("cute_proven_bounds") is True,
                unroll=requested_lane_unroll(fn.config.config),
            )
        if lane_extent is not None:
            strategy._synthetic_cute_lane_var = fn.new_var(
                f"synthetic_lane_{block_index}",
                dce=False,
            )
            fn.cute_state.lanes.full_slice_lanes[strategy._synthetic_cute_lane_var] = (
                block_index
            )
            strategy._synthetic_cute_lane_extent = lane_extent
            if strategy._cute_resident_reduction:
                width = _configured_block_entry(
                    fn, "cute_vector_widths", block_index, 1
                )
                # A packet of its own for each thread, narrower than asked for where a
                # thread holds fewer features: 1024 over 256 threads, 4.  With 8 the
                # row would be loaded by half of the threads.
                share = -(-size_hint // strategy._thread_count)
                width = min(width, 1 << (share - 1).bit_length())
                fn.cute_state.lanes.resident_reduction_layouts[
                    strategy._synthetic_cute_lane_var
                ] = ResidentReductionLayout(
                    block_id=block_index,
                    feature_extent=size_hint,
                    threads=strategy._thread_count,
                    lane_extent=lane_extent,
                    vector_width=width,
                    index_name=strategy.index_var(block_index),
                )
            # Tested against the lane extent AFTER the cap: a row the
            # cap brings down to exactly V lanes per thread (a 256-wide
            # bf16 row asked for 64 or 128 threads with V=8) keeps its
            # one-warp vector loads exactly as a 32-thread request does.
            if requested_vec > 1 and lane_extent == requested_vec:
                strategy._cute_reduction_vec_width = requested_vec
            elif (
                whole_vector_lanes(lane_extent, requested_vec)
                and fits_row_packets(
                    env.config_spec.cute_row_itemsizes.get(
                        env.canonical_block_id(block_index)
                    ),
                    requested_vec,
                    env.config_spec.target_device_capability,
                )
                # A slice that no reduction reduces walks its elements one at a
                # time on a sibling's axis (its packets of one round apart).
                and not (
                    shared_axis and block_index not in reduced_block_ids(fn.codegen)
                )
                and not strategy._unpadded_extent
                and not strategy._cute_register_tile_predicted
                # The parallel scans walk the cyclic lanes
                # (``PersistentReductionStrategy.cute_lane_axis``).
                and not _block_is_scanned(fn, block_index)
            ):
                # Several V-wide chunks per thread, ``threads * V`` elements
                # apart: each lane step of the constexpr loop reads element
                # ``lane % V`` of chunk ``lane // V``, so consecutive threads
                # hold consecutive vectors and a scalar access of another
                # tensor on the row (an unaligned one) spans ``threads * V``
                # elements per warp instruction instead of the whole row.
                strategy._cute_reduction_vec_width = requested_vec
                strategy._cute_reduction_vec_chunks = lane_extent // requested_vec
            if strategy._cute_reduction_vec_width > 1 and mask_var is None:
                # A row of packets that pads nothing and loads a part of a
                # cat under its channel range: its flat accesses take the
                # packets of an unrolled masked row's chunks, its guarded
                # packets predicated (``memory_ops._masked_vector_row``).
                lanes = fn.cute_state.lanes
                lane_var = strategy._synthetic_cute_lane_var
                if _block_loads_under_a_mask(fn, block_index):
                    lanes.vector_row_lanes[lane_var] = strategy.index_var(block_index)
                elif _loads_indexed_packets(fn, block_index):
                    lanes.indexed_row_lanes[lane_var] = strategy.index_var(block_index)
                _register_picked_row(
                    fn, block_index, lane_var, strategy.index_var(block_index)
                )
        if (
            strategy._unpadded_extent
            # A resident row's lanes are its registers' (``_unpadded_lanes``).
            and not strategy._cute_resident_reduction
            and strategy._cute_reduction_vec_width <= 1
        ):
            raise exc.BackendUnsupported(
                "cute",
                "cute_unpadded_rows: the row did not become one vector per thread",
            )

    def slice_packet_rounds(self, numel: object) -> int | None:
        # Packets of the slice's ``cute_vector_widths`` entry on the threads it has,
        # which are its own or a sibling's (``plan_axis_partner``).
        strategy = self.strategy
        env = CompileEnvironment.current()
        spec = env.config_spec
        block_index = strategy.block_index
        block_id = env.canonical_block_id(block_index)
        if (
            not takes_slice_packets(spec, block_id)
            or not isinstance(numel, (int, sympy.Integer))
            or strategy._unpadded_extent
        ):
            return None
        return slice_packet_rounds(
            int(numel),
            strategy._thread_count,
            _configured_block_entry(strategy.fn, "cute_vector_widths", block_index, 1),
            spec.cute_row_itemsizes.get(block_id),
            spec.target_device_capability,
        )

    def _takes_packets(self, block_index: int) -> bool:
        env = CompileEnvironment.current()
        return takes_slice_packets(env.config_spec, env.canonical_block_id(block_index))

    def _plan_slice_packets(self, numel: sympy.Expr) -> bool:
        """Give a full slice of a pointwise kernel to its threads in packets
        (``slice_packet_rounds``), or return False to leave it to the rules of reduced
        rows.

        No reduction combines the lanes of such a slice, so any number of threads takes
        them.  In each round every thread moves the next packet, ``threads * V``
        elements after its last; where the packets do not fill the last round, a thread
        past the slice skips its packet.  The rules of reduced rows form packets only on
        an axis of the slice's own and only for a power of two of elements, and walk
        every other slice an element at a time."""
        rounds = self.slice_packet_rounds(numel)
        if rounds is None:
            return False
        strategy = self.strategy
        width = _configured_block_entry(
            strategy.fn, "cute_vector_widths", strategy.block_index, 1
        )
        self._give_packets(
            numel, width, rounds, rounds * width * strategy._thread_count
        )
        lane_var = strategy._synthetic_cute_lane_var
        assert lane_var is not None
        block_index = strategy.block_index
        index_var = strategy.index_var(block_index)
        _register_picked_row(strategy.fn, block_index, lane_var, index_var)
        return True

    def _give_packets(
        self, numel: sympy.Expr, width: int, packets: int, elements: int
    ) -> None:
        """Lay the row out as ``packets`` packets of ``width`` elements for each thread,
        ``elements`` for all of them: those past the row are masked."""
        strategy = self.strategy
        fn = strategy.fn
        block_index = strategy.block_index
        lane_var = fn.new_var(f"synthetic_lane_{block_index}", dce=False)
        strategy._synthetic_cute_lane_var = lane_var
        strategy._synthetic_cute_lane_extent = packets * width
        strategy._cute_reduction_vec_width = width
        strategy._cute_reduction_vec_chunks = packets
        lanes = fn.cute_state.lanes
        lanes.full_slice_lanes[lane_var] = block_index
        if elements == int(numel):
            strategy._mask_var = None
            if _block_loads_under_a_mask(fn, block_index):
                lanes.vector_row_lanes[lane_var] = strategy.index_var(block_index)
        else:
            if strategy._mask_var is None:
                strategy._mask_var = fn.new_var(f"mask_{block_index}", dce=True)
            strategy._cute_unrolled_masked_row = True
            lanes.unrolled_masked_row_lanes[lane_var] = strategy.index_var(block_index)

    def _plan_packet_scan(self, numel: sympy.Expr) -> bool:
        """Give a scanned row to its threads in runs of packets (``cute/packet_scans.py``),
        or return False to leave it to the cyclic lanes of the other scans."""
        strategy = self.strategy
        fn = strategy.fn
        env = CompileEnvironment.current()
        block_index = strategy.block_index
        plan = plan_packet_scan(
            env.config_spec,
            env.canonical_block_id(block_index),
            strategy._thread_count,
            _configured_block_entry(fn, "cute_vector_widths", block_index, 1),
            # (Under ``cute_vloop_sink`` too, which sinks no lanes of these rows.)
            cast("int", fn.config.config.get("cute_lane_unroll", 1)),
        )
        if (
            plan is None
            or cute_env_state(env).packet_scans_disabled
            or strategy._unpadded_extent
            or strategy._cute_axis_partner
        ):
            return False
        threads, width, packets, rounds = plan
        strategy._thread_count = threads
        self._give_packets(
            numel, width, rounds * packets, rounds * packets * width * threads
        )
        lane_var = strategy._synthetic_cute_lane_var
        assert lane_var is not None
        fn.cute_state.root_plans.packet_scan = True
        fn.cute_state.lanes.packet_scan_rows[lane_var] = PacketScanRow(
            index_var=strategy.index_var(block_index),
            mask_var=strategy._mask_var,
            size=int(numel),
            threads=threads,
            width=width,
            run=width * packets,
            rounds=rounds,
            round_var=fn.new_var("scan_round"),
            index_type=env.index_type(),
        )
        return True

    def _plan_unrolled_masked_row(self, numel: sympy.Expr) -> bool:
        """Plan vector lanes for a pointwise row or a masked reduction
        (``unrolled_masked_row_lanes``), or return False to leave the row to
        the rules below.

        A padded row of more than a warp's threads used to fold them to a
        warp and walk the rest in a runtime loop of scalar lanes (3136
        elements: 98 lanes on 32 threads, whatever ``num_threads`` said),
        reloading the row in every sweep.  Here the requested threads stay
        whole and each holds its lanes in one constexpr loop: chunks of
        ``cute_vector_widths`` elements ``threads * V`` apart, which the
        memory ops load and store as predicated packets
        (``_persistent_branch_vec_load_marker``), or at V = 1 the cyclic
        scalar lanes.  The values stay in registers across the sweeps
        (``fuse_two_pass_loads``), each thread folds its lanes and the
        threads combine with the cross-warp two-stage shared reduce
        (``_sibling_axis_group_params``), as the one-vector-per-thread row
        does. For an actual reduction, its threads are the
        config's request kept whole (an explicit ``num_threads`` entry that
        neither the thread budget nor ``tiled_row_threads`` lowered) and its
        static extent takes the layout; a resident, unpadded or scanned row,
        an argmin/argmax, a row an ``hl.reduce`` reduces, a row of a kernel
        of several root loops (which share one launch) and a row whose
        config names ``cute_lane_unroll`` (the lane-unrolled row it meant)
        keep theirs, as ``cute_config_forms_unrolled_masked_row`` predicts.

        A pointwise full slice has no combine. In a distinct subwarp
        layout the requested threads cover the padded row, but only
        those owning a live packet are launched.
        """
        strategy = self.strategy
        fn = strategy.fn
        env = CompileEnvironment.current()
        block_index = strategy.block_index
        threads = strategy._thread_count
        if (
            not isinstance(numel, (int, sympy.Integer))
            or threads != strategy._cute_requested_threads
            or strategy._cute_resident_reduction
            or strategy._unpadded_extent
            or len(HostFunction.current().device_ir.grid_block_ids) != 1
            or requested_lane_unroll(fn.config.config) > 1
            or _block_has_user_reduce(fn, block_index)
            or _block_has_indexed_reduction(fn, block_index)
            or _block_is_scanned(fn, block_index)
        ):
            return False
        width = _configured_block_entry(fn, "cute_vector_widths", block_index, 1)
        # A full slice adds a reduction axis even if the kernel has no
        # reduction. One vector per thread can then cover even a row that
        # is narrower than a warp. Keep real reductions on whole warps.
        pointwise = block_index not in reduced_block_ids(fn.codegen)
        if pointwise:
            from .pointwise_row_packets import direct_row_io

            spec = env.config_spec
            if not (
                spec.pointwise_facts
                and len(spec.reduction_block_ids) == 1
                and len(spec.grid_block_ids) == 1
                and 0 < threads < _CUTE_WARP_REDUCTION_THREADS
                and width > 1
                and int(numel) % width == 0
                and threads * width == next_power_of_2(int(numel))
                and direct_row_io(env, HostFunction.current().device_ir) is not None
            ):
                return False
            lanes = width
        else:
            lanes = unrolled_masked_row_lanes(int(numel), threads, width)
        if lanes is None or (
            width > 1
            and not fits_row_packets(
                env.config_spec.cute_row_itemsizes.get(
                    env.canonical_block_id(block_index)
                ),
                width,
                env.config_spec.target_device_capability,
            )
        ):
            return False
        if pointwise:
            # No reduction combines these lanes. A whole number of packets
            # fits each row, so don't launch the threads beyond its last one.
            strategy._thread_count = int(numel) // width
        strategy._synthetic_cute_lane_var = fn.new_var(
            f"synthetic_lane_{block_index}", dce=False
        )
        fn.cute_state.lanes.full_slice_lanes[strategy._synthetic_cute_lane_var] = (
            block_index
        )
        strategy._synthetic_cute_lane_extent = lanes
        strategy._cute_unrolled_masked_row = True
        fn.cute_state.lanes.unrolled_masked_row_lanes[
            strategy._synthetic_cute_lane_var
        ] = strategy.index_var(block_index)
        if width > 1:
            strategy._cute_reduction_vec_width = width
            strategy._cute_reduction_vec_chunks = lanes // width
        else:
            strategy._cute_constexpr_lanes = True
        return True

    def _unpadded_lanes(self, size_hint: int, shared_axis: bool) -> int:
        """The lanes of an unpadded row, when its threads survived the thread
        budget whole: the config's vector width, or the whole lanes of a
        resident row's threads."""
        strategy = self.strategy
        threads = strategy._thread_count
        if shared_axis:
            refusal = f"the {size_hint}-wide row runs on another block's threads"
        elif threads != strategy._cute_requested_threads:
            refusal = f"{threads} threads do not cover the {size_hint}-wide row exactly"
        else:
            return size_hint // threads
        # A resident row is unpadded without the knob (``plan_unpadded_extent``).
        layout = (
            "resident reduction row"
            if strategy._cute_resident_reduction
            else "cute_unpadded_rows"
        )
        raise exc.BackendUnsupported("cute", f"{layout}: {refusal}")

    def check_shared_thread_extent(self, extent: int) -> None:
        strategy = self.strategy
        if strategy._synthetic_cute_lane_var is not None or (
            extent > _CUTE_WARP_REDUCTION_THREADS
            and _block_has_indexed_reduction(strategy.fn, strategy.block_index)
        ):
            # The lane loop strides by the thread count, so the surplus
            # threads would alias the elements of later lanes; argmin/argmax
            # combine within one warp only (see ``__init__``).
            raise strategy._shared_thread_extent_error(extent)

    def plan_axis_partner(
        self,
        concurrent: list[TileStrategy],
        size_hint: int,
    ) -> ReductionStrategy | None:
        """A concurrent sibling block whose thread axis this full-slice block
        shares, or ``None``.

        A full-slice axis beside another (rope's q heads and k heads, the
        half rows of rotate_half, a half row reduced beside its whole row) is
        an independent per-thread lane loop.  When a sibling owns a thread
        axis, every statement of the slice runs once per thread of that axis,
        repeating its loads and stores ``threads`` times; this block indexes
        the sibling's axis instead (``thread_idx()[axis]`` is a head of
        each), each thread walking its own share of both axes, and takes the
        sibling's thread count.  No value may carry this block beside a block
        of that axis (``_meets_axis_in_a_value``).  The sibling is

        * in a kernel without reductions (``pointwise_facts``), another
          full-slice axis, whole or rolled into chunks, when the config spells
          the same explicit thread count for both and both static extents are
          multiples of it, so no thread falls outside either
          (``_pointwise_axis_partner``).  A slice that may take packets
          (``takes_slice_packets``) needs no multiple: a thread outside it is
          masked;
        * otherwise a reduction owning a thread axis (an RMSNorm row beside
          the half rows of rotate_half), unless the config spells another
          thread count for this block (``_reduction_axis_partner``).  The
          threads past this block's extent are masked.
        """
        strategy = self.strategy
        env = CompileEnvironment.current()
        if env.config_spec.pointwise_facts:
            partner = self._pointwise_axis_partner(concurrent, size_hint)
        else:
            partner = self._reduction_axis_partner(concurrent, size_hint)
        if partner is None:
            return None
        threads = partner._reduction_thread_count()
        strategy._thread_count = threads
        lanes = env.backend.create_synthetic_reduction_lanes(threads, size_hint)
        if threads * (lanes or 1) > size_hint and strategy._mask_var is None:
            strategy._mask_var = strategy.fn.new_var(
                f"mask_{strategy.block_index}", dce=True
            )
        return partner

    def _meets_axis_in_a_value(
        self, partner: ReductionStrategy, concurrent: list[TileStrategy]
    ) -> bool:
        """Whether a value or subscript carries this block beside the
        partner's, or beside a block already indexing the partner's axis: it
        needs the cross product of their coordinates
        (``_cute_blocks_share_a_value``)."""
        env = CompileEnvironment.current()
        return any(
            _cute_blocks_share_a_value(
                env, self.strategy.block_index, other.block_index
            )
            for other in concurrent
            if other is partner
            or (
                isinstance(other, PersistentReductionStrategy)
                and other._cute_axis_partner is partner
            )
        )

    def _reduction_axis_partner(
        self, concurrent: list[TileStrategy], size_hint: int
    ) -> ReductionStrategy | None:
        """The first reduction of ``concurrent`` owning a thread axis this
        block may index (``plan_axis_partner``).

        Only torch reductions' combines are modeled: a kernel with a matmul,
        an ``hl.reduce`` or a scan keeps its layout.  The reduction must run
        beside every other reduction, so that none takes the same axis from a
        section that never runs with it: the kernel has one root loop (and so
        one ``hl.barrier()`` phase, as every phase holds root loops of its
        own), and the reduction sits outside every dynamic branch
        (``TileStrategyDispatch._strategy_branches``).  An unreduced block has
        no branch path of its own, so ``concurrent`` keeps the strategies of
        every branch.  A reduced block takes an axis in a kernel without a
        reduction in such a branch: threads that take different branches must
        not meet in a combine there, whether on the axis of the first row or
        on the threads that a second row which shares it leaves to a third.
        A persistent reduction folding its own lanes emits its
        reduction marker inside its lane loop, which must stay the innermost
        one (``validate_lane_reduce_owners``): this block's lanes, nested
        inside it, would take that place.

        A block that a reduction reduces as well (the half row
        ``x[tile, :half]`` beside the whole row, the rows of a second tensor
        of another width) combines the folds of the same threads, those past
        its elements holding the identity.  On an axis of its own it got what
        the first row left it of the CTA's threads, often one, which every
        thread of the first row then repeated.  An argmin or argmax combines
        within a warp only (``plan_max_threads``), so it takes no wider axis.

        The reduction must also have at least the threads this block would
        claim on an axis of its own.  With fewer, the block would run on
        fewer threads in a smaller CTA, while the repeats it saves are cheap:
        the few repeating threads sit side by side in a warp and share each
        load (a 4096-wide slice beside a sum over 4 elements takes 8 threads
        of its own, and runs 1.6x slower on the sum's 4).
        """
        strategy = self.strategy
        env = CompileEnvironment.current()
        host = HostFunction.current()
        if (
            len(host.device_ir.grid_block_ids) != 1
            or env.config_spec.matmul_facts
            or _kernel_calls(strategy.fn, (_reduce, _associative_scan))
        ):
            return None
        reduced = reduced_block_ids(strategy.fn.codegen)
        branch_paths = strategy.fn.tile_strategy.reduction_branch_paths()
        if strategy.block_index in reduced and any(map(any, branch_paths.values())):
            return None
        numel = env.specialize_expr(env.block_sizes[strategy.block_index].numel)
        if find_block_size_symbols(_to_sympy(numel))[0]:
            # An extent of tile blocks (a reshape-merged axis) keeps the lane
            # layout that maps it back to their coordinates.
            return None
        max_threads = MAX_THREADS_PER_BLOCK
        if _block_has_indexed_reduction(strategy.fn, strategy.block_index):
            max_threads = _CUTE_WARP_REDUCTION_THREADS
        requested = strategy._cute_requested_threads
        own_threads = env.backend.adjust_reduction_thread_count(
            strategy._thread_count, concurrent
        )
        for sibling in concurrent:
            if not (
                isinstance(
                    sibling, (PersistentReductionStrategy, LoopedReductionStrategy)
                )
                and sibling.block_index in reduced
                and not any(branch_paths.get(sibling.block_index, ()))
                and sibling._claims_thread_axis()
            ):
                continue
            threads = sibling._reduction_thread_count()
            if (
                requested in (0, threads)
                and own_threads <= threads <= max_threads
                and not (
                    isinstance(sibling, PersistentReductionStrategy)
                    and sibling._synthetic_cute_lane_var is not None
                    and env.backend.create_synthetic_reduction_lanes(threads, size_hint)
                    is not None
                )
                and not self._meets_axis_in_a_value(sibling, concurrent)
            ):
                return sibling
        return None

    def _pointwise_axis_partner(
        self, concurrent: list[TileStrategy], size_hint: int
    ) -> PersistentReductionStrategy | LoopedReductionStrategy | None:
        """The full-slice sibling of a pure pointwise kernel spelling this
        block's explicit thread count (``plan_axis_partner``)."""
        strategy = self.strategy
        env = CompileEnvironment.current()
        requested = strategy._cute_requested_threads
        if (
            requested <= 1
            or strategy._thread_count != requested
            or not (
                size_hint % requested == 0 or self._takes_packets(strategy.block_index)
            )
        ):
            return None
        numel = env.block_sizes[strategy.block_index].numel
        if not isinstance(numel, (int, sympy.Integer)) or int(numel) != size_hint:
            return None
        for sibling in concurrent:
            if (
                sibling is not strategy
                and self._owns_an_axis_of(sibling, requested)
                # Another root's block shares no CTA with this one, whose
                # root's own blocks would take the axis it leaves them.
                and strategy.fn.tile_strategy.blocks_share_one_root(
                    strategy.block_index, sibling.block_index
                )
            ):
                partner_numel = env.block_sizes[sibling.block_index].numel
                if (
                    isinstance(partner_numel, (int, sympy.Integer))
                    and (
                        int(partner_numel) % requested == 0
                        or self._takes_packets(sibling.block_index)
                    )
                    and not self._meets_axis_in_a_value(sibling, concurrent)
                ):
                    return sibling
        return None

    def _owns_an_axis_of(
        self, sibling: TileStrategy, requested: int
    ) -> TypeGuard[PersistentReductionStrategy | LoopedReductionStrategy]:
        """Whether ``sibling`` is a full slice on a thread axis of its own, of the
        ``requested`` threads that the config spells for it.

        A rolled slice gives its axis only in a kernel of one root loop without views
        (``computes_each_element``).  A view can store this slice's elements over the
        rolled one, no value or subscript carrying both blocks as dims, and the
        refusal of that (``view_subtile.shared_lane_conflict``) does not see a store
        outside the rolled slice's loop.  A second root can launch more threads on the
        axis than this slice has, which no mask keeps off its row."""
        if isinstance(sibling, PersistentReductionStrategy):
            return (
                sibling._cute_axis_partner is None
                and sibling._cute_requested_threads == requested
                and sibling._thread_count == requested
            )
        return (
            isinstance(sibling, LoopedReductionStrategy)
            and sibling._thread_count == requested
            and _configured_block_entry(
                self.strategy.fn, "num_threads", sibling.block_index, 0
            )
            == requested
            and computes_each_element(HostFunction.current().device_ir)
        )

    def _cute_runtime_lane_group_params(self, group_span: int) -> tuple[str, int]:
        """Lane expression and group count that key a two-stage shared reduce's
        shared memory on the FULL runtime thread id.

        The thread-axis sizes known at this point only reflect the axes
        discovered so far. A sibling control-flow branch can still introduce a
        *redundant* thread axis later in codegen -- e.g. a free ``hl.arange``
        that another (mutually-exclusive) branch maps onto thread axis 1/2 --
        which enlarges the launch block beyond the threads counted here. Those
        extra threads re-run the reduction; if every redundant row keyed its
        shared memory on the same slots the cross-warp combine would race
        (producing intermittently wrong partial reductions). Keying the
        per-group shared memory on the flattened thread id (from the runtime
        block dims) gives each redundant row its own region; when the reduction
        owns the whole launch block (``blockDim.x == group_span``) the extra
        groups simply go unused. Only valid for a reduce group at the bottom of
        the linear lane index (thread axis 0), where ``group_span`` consecutive
        linear lanes form one group.
        """
        env = CompileEnvironment.current()
        backend = env.backend
        lane_expr = runtime_lane_expr(backend.index_type_str(env.index_dtype))
        group_count = (MAX_THREADS_PER_BLOCK + group_span - 1) // group_span
        return lane_expr, group_count

    def emit_hint_bucket_guard(
        self, state: CodegenState, block_size_var: str, expr_str: str
    ) -> None:
        if self.runtime_extent:
            state.codegen.host_statements.append(
                statement_from_string(
                    f"if {block_size_var} > {2**31 - 1}:\n"
                    "    raise RuntimeError('CuTe computed reduction exceeds the Int32 lane range')"
                )
            )
            return
        if (bucket := self.strategy._cute_hint_bucket) is not None:
            # The bound kernel keys this bucket, but a compiled
            # config called directly at another size bypasses
            # the key.  The layout spans the whole bucket and the
            # dynamic extent is always masked (needs_mask), so a
            # smaller extent runs exactly; a larger one would
            # leave the rest of the dim uncovered.
            message = (
                f"CuTe kernel compiled for {expr_str} in the "
                f"power-of-2 bucket {bucket}: {HINT_BUCKET_REFUSAL}; call the "
                "Kernel itself (not the compiled config) so it "
                "rebinds"
            )
            if self.computed_extent:
                message = (
                    f"CuTe fixed layout for {expr_str} in the power-of-2 "
                    f"bucket {bucket} cannot run this wider row"
                )
                if self.computed_bucket_keyed:
                    message += f": {HINT_BUCKET_REFUSAL}"
            state.codegen.host_statements.append(
                statement_from_string(
                    f"if {block_size_var} > {bucket}:\n"
                    f"    raise RuntimeError({message!r})"
                )
            )

    def _add_runtime_lane_loop(
        self,
        state: CodegenState,
        grid: DeviceGridState,
        lane: str,
        width: str,
    ) -> None:
        """Walk one padded row, including on a call in a new bucket.

        The wrapper passes the padded width as a cutlass.Constexpr. The
        grid uses a conservative upper bound for address proofs while
        placing its loops. Install the actual trip count before the lane
        split, so every sweep uses it and no pass unrolls the example.
        """
        threads = self.strategy._thread_count
        count = f"({width} + {threads - 1}) // {threads}"
        grid.add_lane_loop(self.strategy.block_index, lane, (2**31 - 1) // threads)

        def set_lane_count(body: list[ast.AST]) -> None:
            for stmt in body:
                for loop in ast.walk(stmt):
                    if (
                        isinstance(loop, ast.For)
                        and isinstance(loop.target, ast.Name)
                        and loop.target.id == lane
                    ):
                        loop.iter = cast(
                            "ast.expr", expr_from_string(f"range({count})")
                        )
                        if _has_impure_inline_asm(loop):
                            # The opaque producer split snapshots every lane
                            # in registers. Keep its 256-element limit and
                            # let a wider binding recruit more threads.
                            # Once a whole warp participates, rebinding
                            # in another size bucket cannot raise the cap.
                            if threads < _CUTE_WARP_REDUCTION_THREADS:
                                self._key_computed_sample()
                            setattr(loop, HELION_SNAPSHOT_LANES_ATTR, count)
                            message = "CuTe inline assembly snapshot exceeds 256 lanes per thread"
                            if self.computed_bucket_keyed:
                                # Even the widest layout cannot help past
                                # 256 lanes per thread on all 32 threads.
                                state.codegen.host_statements.append(
                                    statement_from_string(
                                        f"if {width} > {256 * _CUTE_WARP_REDUCTION_THREADS}:\n"
                                        f"    raise RuntimeError({message!r})"
                                    )
                                )
                                message += f": {HINT_BUCKET_REFUSAL}"
                            state.codegen.host_statements.append(
                                statement_from_string(
                                    f"if {count} > 256:\n"
                                    f"    raise RuntimeError({message!r})"
                                )
                            )

        grid.body_finalizers.append(set_lane_count)

    def emit_synthetic_lane_preamble(
        self,
        state: CodegenState,
        current_grid: DeviceGridState,
        numel: sympy.Expr,
        block_size_var: str,
        guard: str,
    ) -> None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        block_idx = strategy.block_index
        index_var = strategy.index_var(block_idx)
        mask_var = strategy._mask_var
        synthetic_lane_var = strategy._synthetic_cute_lane_var
        assert synthetic_lane_var is not None
        axis = strategy._get_thread_axis()
        vec_width = strategy._cute_reduction_vec_width
        chunks = strategy._cute_reduction_vec_chunks
        # The consecutive elements that a chunk of the lanes gives a thread.
        run = vec_width
        if vec_width > 1:
            # With exactly one V-wide chunk per thread, blocked and strided
            # layouts coincide: thread ``t`` owns ``[t*V, (t+1)*V)``.
            # Build the same mutable wrapper used by rolled/tile vec loops
            # so memory lowering can splice one LDG/STG vector around the
            # constexpr per-element loop.  The dummy one-trip outer loop is
            # retained only as a container and elided by ``wrap_body``.
            # Several chunks per thread keep the one constexpr loop over all
            # of the thread's elements; chunk ``c`` starts ``c * threads * V``
            # past the thread's base, and the late branch-local vectorizer
            # places one packet per chunk.
            base_index_var = strategy.fn.new_var(
                f"reduction_lane_base_{block_idx}", dce=False
            )
            context = strategy.lane_context
            context.base_index_var = base_index_var
            packet_scans = strategy.fn.cute_state.lanes.packet_scan_rows
            scanned = packet_scans.get(synthetic_lane_var)
            if scanned is not None:
                run = scanned.run
                packet_scans[synthetic_lane_var] = dataclasses.replace(
                    scanned, base_var=base_index_var
                )
            base_expr = (
                f"({strategy._index_init_expr(block_size_var, env.index_type(), block_idx)})"
                f" * {run}"
            )
            lane_count = vec_width * chunks
            vec_for = _create_lane_loop(synthetic_lane_var, lane_count, [])
            vec_iter = expr_from_string(f"cutlass.range_constexpr({lane_count})")
            assert isinstance(vec_iter, ast.expr)
            vec_for.iter = vec_iter
            lane_body: list[ast.AST] = [
                statement_from_string(f"{base_index_var} = {base_expr}"),
                vec_for,
            ]
            outer_for = _create_lane_loop(synthetic_lane_var, 1, lane_body)
            context.lane_body = lane_body
            context.vloop = vec_for
            context.vec_lane_var = synthetic_lane_var
            current_grid.add_lane_loop(block_idx, synthetic_lane_var, lane_count)
            current_grid.vec_lane_wrappers[synthetic_lane_var] = VecLaneWrapper(
                outer_for=outer_for,
                vloop=vec_for,
                vec_lane_var=synthetic_lane_var,
                base_index_var=base_index_var,
                elide_outer_loop=True,
            )
            # The vector-loop sinking pass (``cute/sink_vector_loops.py``,
            # ``cute_vloop_sink``) interchanges this constexpr V-loop into
            # the lane loops of the other full-slice axes it encloses, so a
            # load addressed by one of their lanes can become one packet
            # (the branch-local persistent vectorizer widens the markers
            # inside each sunk V-loop; this pass widens none itself).  A
            # loop over several chunks is not one V-loop and is not sunk.
            if chunks == 1 and scanned is None:
                strategy.fn.cute_state.lanes.vloop_sink_wrappers[synthetic_lane_var] = (
                    CuteVloopWrapperFact(
                        block_id=block_idx,
                        vec_width=vec_width,
                        lane_var=synthetic_lane_var,
                        vec_lane_var=synthetic_lane_var,
                        base_index_var=base_index_var,
                        index_var=strategy.index_var(block_idx),
                        mask_var=strategy._mask_var,
                        uniform_vector_mask=strategy._mask_var is None,
                    )
                )
                index_expr = f"{base_index_var} + cutlass.Int32({synthetic_lane_var})"
            else:
                strategy.fn.cute_state.lanes.chunked_reduction_lanes[
                    synthetic_lane_var
                ] = vec_width
                index_expr = (
                    f"{base_index_var} + {env.index_type()}({synthetic_lane_var}"
                    f" // {run} * {strategy._thread_count * run}"
                    f" + {synthetic_lane_var} % {run})"
                )
        else:
            # A scalar synthetic lane over a grid of one-vector tile
            # wrappers becomes a trace-time loop OUTSIDE those wrappers
            # (a per-thread register tile: one vector transaction per
            # lane, every lane's loads issued before the first store).
            # Otherwise the lane keeps its rolled innermost position.
            register_tile = (
                strategy._cute_register_tile_predicted
                and current_grid.nest_reduction_lane_outside_vector_tiles(
                    block_idx,
                    synthetic_lane_var,
                    strategy._synthetic_cute_lane_extent,
                    max_unrolled_elements=CUTE_REGISTER_TILE_MAX_ELEMENTS,
                )
            )
            if not register_tile:
                if (
                    strategy._cute_register_tile_predicted
                    and strategy._thread_count > _CUTE_WARP_REDUCTION_THREADS
                ):
                    # The multi-warp thread count was kept for a register
                    # tile that the grid does not provide; a rolled
                    # multi-warp lane loop would drop lanes (#2643), so
                    # ``generate_ast`` regenerates the kernel with the
                    # rolled nesting and its warp-capped thread count.
                    raise RegisterTileUnsupported(
                        "the grid does not provide one-vector tile "
                        "wrappers for the reduction lane"
                    )
                if strategy._cute_constexpr_lanes:
                    # An unrolled masked row unrolls its scalar lanes
                    # (``_plan_unrolled_masked_row``).
                    current_grid.constexpr_lane_vars.add(synthetic_lane_var)
                if self.runtime_extent:
                    self._add_runtime_lane_loop(
                        state, current_grid, synthetic_lane_var, block_size_var
                    )
                else:
                    current_grid.add_lane_loop(
                        block_idx,
                        synthetic_lane_var,
                        strategy._synthetic_cute_lane_extent,
                    )
            index_expr = (
                f"({strategy._index_init_expr(block_size_var, env.index_type(), block_idx)})"
                f" + {env.index_type()}({synthetic_lane_var}) * {strategy._thread_count}"
            )
            if strategy._cute_resident_reduction:
                index_expr = feature_index_expression(
                    strategy.fn.cute_state.lanes.resident_reduction_layouts[
                        synthetic_lane_var
                    ],
                    synthetic_lane_var,
                )
        if self.claims_thread_axis():
            current_grid.thread_axis_sizes[axis] = max(
                current_grid.thread_axis_sizes.get(axis, 1),
                strategy._thread_count,
            )
            current_grid.block_thread_axes[block_idx] = axis
        elif strategy._cute_axis_partner is not None:
            # The partner sized the axis; this block's coordinate is the
            # same thread index.
            current_grid.block_thread_axes[block_idx] = axis
        if strategy._cute_resident_reduction:
            # ``materialize_resident_reductions`` rewrites this loop and
            # its prelude as a unit.
            current_grid.undistributable_lane_vars.add(synthetic_lane_var)
        current_grid.lane_setup_statements.append(
            statement_from_string(f"{index_var} = {index_expr}")
        )
        if mask_var is not None:
            masked_index = index_var
            if strategy._cute_unrolled_masked_row and vec_width > 1:
                # Each chunk lies wholly inside the row or past it
                # (``unrolled_masked_row_lanes``): its first index decides
                # every lane, one compare per chunk.
                masked_index = strategy.lane_context.base_index_var
                # A single chunk needs no term.  The rows of other kernels keep it:
                # passes read this text (``share_row_invariant_operands``).
                if chunks > 1 or not self._takes_packets(block_idx):
                    chunk = f"{synthetic_lane_var} // {run} * {strategy._thread_count * run}"
                    if run > vec_width:
                        chunk += f" + {synthetic_lane_var} % {run} // {vec_width} * {vec_width}"
                    masked_index = f"{masked_index} + cutlass.Int32({chunk})"
            current_grid.lane_setup_statements.append(
                statement_from_string(
                    f"{mask_var} = {guard}{masked_index} < {strategy.fn.sympy_expr(numel)}"
                )
            )

    def _cute_cross_warp_reduction_expr(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        default_value: float | bool,
        dtype: torch.dtype,
    ) -> str | None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        backend = env.backend
        if (
            strategy._thread_count <= 32
            or strategy._synthetic_cute_lane_var is not None
            or backend.is_indexed_reduction(reduction_type)
        ):
            return None

        current_grid = state.codegen.current_grid_state
        axis_sizes: dict[int, int] = {}
        if isinstance(current_grid, DeviceGridState):
            for axis, size in current_grid.thread_axis_sizes.items():
                axis_sizes[axis] = max(axis_sizes.get(axis, 1), size)
        reduction_axis = strategy._get_thread_axis()
        axis_sizes[reduction_axis] = max(
            axis_sizes.get(reduction_axis, 1), strategy._thread_count
        )

        num_threads = 1
        for size in axis_sizes.values():
            num_threads *= size
        group_span = strategy._thread_count
        if num_threads % group_span != 0:
            return None

        identity_expr = backend.cast_expr(
            constant_repr(default_value), _dtype_str(dtype)
        )
        # The two-stage shared reduce takes ``dtype`` (the accumulation dtype,
        # ``reduction_acc_dtype``) from ``type(identity)``.
        # Upcast the (possibly fp16/bf16) masked input to that same dtype so the
        # helper's ``input if mask else identity`` selection unifies cleanly and
        # the reduction still accumulates in the wider accumulation dtype.
        input_expr = backend.cast_expr(input_name, _dtype_str(dtype))

        if reduction_axis == 0:
            # A redundant thread axis can still appear later in codegen, so key
            # the shared memory on the full runtime thread id (see
            # ``_cute_runtime_lane_group_params``).
            lane_expr, group_count = self._cute_runtime_lane_group_params(group_span)
        else:
            # The two-stage shared-memory reduction assumes its ``lane_var`` is
            # the linear thread index across ALL of the launch block's threads.
            # If ``axis_sizes`` only covers a subset of the planned block dims
            # (e.g. an inner reduction strategy contributes another thread axis
            # that hasn't been entered yet), the emitted reduction would race
            # across the missing axis. Bail out and fall back to the warp-level
            # path in that case.
            planned_dims = strategy._planned_thread_dims()
            planned_block_threads = planned_dims[0] * planned_dims[1] * planned_dims[2]
            if num_threads != planned_block_threads:
                if len(HostFunction.current().device_ir.phases) > 1:
                    # The warp-level fallback shuffles at most 32 lanes, so for
                    # a >32-thread reduce it would silently drop lanes.
                    raise exc.BackendUnsupported(
                        "cute",
                        f"persistent reduction over {group_span} lanes cannot "
                        "prove its thread group under the hl.barrier() launch "
                        f"{planned_dims}",
                    )
                return None
            lane_expr = backend.thread_linear_index_expr(axis_sizes)
            if lane_expr is None:
                return None
            group_count = num_threads // group_span

        lane_var = strategy.fn.new_var("persistent_reduce_lane", dce=True)
        lane_in_group_var = strategy.fn.new_var(
            "persistent_reduce_lane_in_group", dce=True
        )
        lane_mod_pre_var = strategy.fn.new_var(
            "persistent_reduce_lane_mod_pre", dce=True
        )
        result_var = strategy.fn.new_var("persistent_reduce_result", dce=True)
        state.add_statement(f"{lane_var} = {lane_expr}")
        state.add_statement(f"{lane_in_group_var} = ({lane_var}) % {group_span}")
        state.add_statement(f"{lane_mod_pre_var} = ({lane_in_group_var}) % 1")
        reduce = ReduceCall(
            scope=ReduceScope.SHARED_TWO_STAGE,
            op=reduction_type,
            input=input_expr,
            identity=identity_expr,
            lane_expr=lane_var,
            lane_in_group=lane_in_group_var,
            lane_mod_pre=lane_mod_pre_var,
            pre=1,
            group_span=group_span,
            group_count=group_count,
        )
        state.add_statement(f"{result_var} = {reduce.render()}")
        return result_var

    def _live_thread_axis_sizes(self, state: CodegenState) -> dict[int, int]:
        """Thread extent per launch axis.

        The active loops and the grid, and the axes every strategy of the
        kernel reserves: a sibling strategy whose loop is not active here
        (``x[t, 1::2].argmax(-1)`` rolled over thread axis 0, then a
        persistent ``x[t, 8:32].argmin(-1)`` on axis 1) still occupies its
        launch axis, so it still interleaves this reduction's lanes.
        """
        return state.codegen._strategy_thread_axis_sizes()

    def _sibling_axis_group_params(
        self, state: CodegenState
    ) -> tuple[int, int, str, int, str] | None:
        """Prove a lane-reduce marker's physical thread group.

        A plain ``warp_reduction_*(threads_in_group=N)`` folds N consecutive
        linear lanes, which is the reduction group only when the reduce axis
        occupies the lowest strides. With a sibling axis below (e.g. a
        128-thread matmul contraction on axis 0 under this 4-thread reduce axis
        on axis 1), the reduce lanes are strided by the sibling extent, so the
        finalize must use the grouped (pre-strided) reduction instead. A
        bottom-axis reduce group wider than one warp (a resident row or a
        one-vector-per-thread multi-warp row) also needs these params: its
        finalize is the cross-warp two-stage shared reduce, since a warp
        shuffle cannot span warps. Returns ``(pre, group_span, lane_expr,
        group_count, shared_lane_expr)`` -- ``lane_expr`` is the static linear
        lane the marker analysis parses, ``shared_lane_expr`` the (possibly
        different) lane keying the two-stage helper's shared memory, or ``""``
        for the same -- or ``None`` when the layout cannot be proved. Even a
        consecutive fold retains its physical coordinates: a broadcast input
        may not read the reduction index, but its owner guard must still keep
        that thread axis in the launch.
        """
        strategy = self.strategy
        env = CompileEnvironment.current()
        backend = env.backend
        reduce_extent = strategy._thread_count
        if reduce_extent <= 1:
            return None
        reduce_axis = strategy._get_thread_axis()
        axis_sizes = self._live_thread_axis_sizes(state)
        if axis_sizes.get(reduce_axis, reduce_extent) != reduce_extent:
            # Another block shares the reduce axis with a different extent;
            # the linear-lane stride math below would not isolate this axis.
            return None
        axis_sizes[reduce_axis] = reduce_extent
        pre = 1
        for axis in range(reduce_axis):
            pre *= axis_sizes.get(axis, 1)
        group_span = pre * reduce_extent
        if group_span > 32 and group_span % 32 != 0:
            return None
        num_threads = 1
        for size in axis_sizes.values():
            num_threads *= size
        if num_threads % group_span != 0:
            return None
        if strategy._cute_resident_reduction and (
            strategy._planned_thread_dims() != (reduce_extent, 1, 1) or reduce_axis != 0
        ):
            raise exc.BackendUnsupported(
                "cute", "resident reduction must own the whole physical CTA"
            )
        lane_expr = backend.thread_linear_index_expr(axis_sizes)
        if lane_expr is None:
            return None
        if (
            pre <= 1
            and group_span > _CUTE_WARP_REDUCTION_THREADS
            and not strategy._cute_resident_reduction
        ):
            # A one-vector-per-thread multi-warp row, a row on the threads of
            # another one (``_reduction_axis_partner``) or a register tile
            # (``_cute_register_tile_predicted``): the only other ways a
            # synthetic-lane reduction keeps more than one warp.  Their
            # finalize is the two-stage shared reduce (per tile element or
            # column for the register tile), which keys its per-group shared
            # memory on the linear thread index across ALL launch-block
            # threads.  Like the non-synthetic cross-warp path, key that shared
            # memory on the full runtime thread id: a redundant thread axis can
            # still appear later in codegen, and the thread axes counted so far
            # would then let the redundant rows race on the same slots (see
            # ``_cute_runtime_lane_group_params``).  The marker's own lane
            # stays the static ``lane_expr``: the post-pass parses it to find
            # the reduce axis and the consume stores that need an owner.
            if reduce_axis == 0:
                shared_lane_expr, group_count = self._cute_runtime_lane_group_params(
                    group_span
                )
                return pre, group_span, lane_expr, group_count, shared_lane_expr
            # Above thread axis 0 the runtime id cannot isolate the group, so
            # the axes counted so far must already cover the planned launch
            # block; otherwise the emitted reduce would race across the
            # missing axis.
            planned_dims = strategy._planned_thread_dims()
            if num_threads != planned_dims[0] * planned_dims[1] * planned_dims[2]:
                return None
        return pre, group_span, lane_expr, num_threads // group_span, ""

    def _cute_sibling_axis_reduction_expr(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        fake_output: torch.Tensor,
        default_value: float | bool,
    ) -> str | None:
        """Thread combine for a reduce axis above live sibling thread axes.

        A plain ``warp_reduction_*`` (or the ``pre=1`` cross-warp reduce)
        folds consecutive linear lanes, which here are the sibling rows below
        the reduce axis -- e.g. ``x[tile, :, :].sum(-1)`` with the middle full
        slice on thread axis 0 -- rather than this axis.  Use the grouped
        reductions that keep the ``pre`` interleaved sibling lanes distinct.
        Returns ``None`` when the reduce axis is at the bottom of the lanes.
        """
        strategy = self.strategy
        env = CompileEnvironment.current()
        backend = env.backend
        if strategy._thread_count <= 1 or strategy._synthetic_cute_lane_var is not None:
            return None
        reduce_axis = strategy._get_thread_axis()
        axis_sizes = self._live_thread_axis_sizes(state)
        pre = 1
        for axis in range(reduce_axis):
            pre *= axis_sizes.get(axis, 1)
        if pre <= 1:
            return None
        params = self._sibling_axis_group_params(state)
        if params is None:
            raise exc.BackendUnsupported(
                "cute",
                f"{reduction_type} over thread axis {reduce_axis} interleaved "
                f"with {pre} sibling lanes below it (thread axes {axis_sizes})",
            )
        pre, group_span, lane_expr, group_count, _ = params
        # The warp combine needs the launch to match the axes up to this one
        # (they order the warp lanes); the two-stage combine keys shared
        # memory on the linear thread index, so it needs every launch axis.
        planned_dims = strategy._planned_thread_dims()
        checked_axes = (
            range(reduce_axis + 1)
            if group_span <= _CUTE_WARP_REDUCTION_THREADS
            else range(len(planned_dims))
        )
        if any(axis_sizes.get(axis, 1) != planned_dims[axis] for axis in checked_axes):
            launch = (
                "hl.barrier() launch"
                if len(HostFunction.current().device_ir.phases) > 1
                else "launch"
            )
            raise exc.BackendUnsupported(
                "cute",
                f"persistent reduction over {strategy._thread_count} lanes cannot "
                f"prove its thread group under the {launch} {planned_dims}",
            )

        def grouped_reduce(value: str, combine: str, identity: str) -> str:
            if group_span <= _CUTE_WARP_REDUCTION_THREADS:
                return _grouped_warp_reduce_expr(
                    combine, value, identity, lane_expr, pre=pre, group_span=group_span
                )
            result_var = strategy.fn.new_var("persistent_reduce_result", dce=True)
            for stmt in _grouped_two_stage_reduce_stmts(
                result_var,
                combine,
                value,
                identity,
                lane_expr,
                pre=pre,
                group_span=group_span,
                group_count=group_count,
            ):
                state.add_statement(stmt)
            return result_var

        indexed = backend.is_indexed_reduction(reduction_type)
        dtype_str = _dtype_str(
            reduction_acc_dtype(reduction_type, fake_input, fake_output)
        )
        identity_expr = backend.cast_expr(constant_repr(default_value), dtype_str)
        input_expr = backend.cast_expr(input_name, dtype_str)
        if not indexed:
            return grouped_reduce(input_expr, reduction_type, identity_expr)
        # argmin/argmax: the winning value, then the lowest index holding it.
        value_var = strategy.fn.new_var("persistent_reduce_value", dce=True)
        state.add_statement(
            f"{value_var} = "
            + grouped_reduce(
                input_expr,
                "min" if reduction_type == "argmin" else "max",
                identity_expr,
            )
        )
        index_dtype = backend.tile_index_dtype(env.index_dtype)
        max_index = backend.cast_expr(
            repr(torch.iinfo(index_dtype).max), backend.index_type_str(index_dtype)
        )
        index = strategy.broadcast_str(
            strategy.argreduce_position_var(), fake_input, dim
        )
        candidate = argreduce_candidate_expr(index, input_expr, value_var, max_index)
        return backend.cast_expr(
            grouped_reduce(candidate, "min", max_index),
            backend.dtype_str(fake_output.dtype),
        )

    def _mask_padded_range_lanes(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        acc_dtype: torch.dtype,
        length: int,
    ) -> str:
        """``input_name`` with the lanes past a padded range's ``length``
        (``cute_padded_range_length``) set to the reduction's identity.

        Triton's counterpart is ``ReductionLowering._mask_padded_range_lanes``
        (``_padded_iota_dims``, ``Backend.mask_padded_range_lanes``), which
        CuTe leaves at None: its ranges run on the reduction's own lanes,
        found by ``cute_padded_range_length``.  Both follow the same values
        (pointwise ops, ``LANE_PRESERVING_OPS``), so keep the two in step."""
        identity = ir.Reduction.default_accumulator(reduction_type, acc_dtype)
        if not isinstance(identity, (float, int, bool)):
            raise exc.BackendUnsupported(
                "cute", f"a {reduction_type} reduction of a padded hl.arange's lanes"
            )
        index = self.strategy.index_var(self.strategy.block_index)
        return select_past_padded_ranges(
            state, input_name, [(index, length)], identity, acc_dtype
        )

    def emit_reduction(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        fake_output: torch.Tensor,
    ) -> ast.AST | None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        backend = env.backend
        assert state.fx_node is not None
        acc_dtype = reduction_acc_dtype(reduction_type, fake_input, fake_output)
        if (
            not self.padded_range_filled
            and (
                length := cute_padded_range_length(
                    state.codegen, state.fx_node, strategy.block_index
                )
            )
            is not None
            and not (
                # The load over the range fills the lanes past it with zero
                # already, the identity of a sum.
                ir.Reduction.default_accumulator(reduction_type, fake_input.dtype) == 0
                and _reads_padded_range_load(
                    state.codegen, state.fx_node, strategy.block_index
                )
            )
        ):
            input_name = self._mask_padded_range_lanes(
                state, input_name, reduction_type, acc_dtype, length
            )
        if backend.is_indexed_reduction(reduction_type):
            packed = codegen_packed_reduction(
                state,
                strategy,
                None,
                input_name,
                reduction_type,
                dim,
                fake_input,
                fake_output,
            )
            if packed is not None:
                return packed
        default = ir.Reduction.default_accumulator(reduction_type, acc_dtype)
        if (
            self.computed_extent
            and self.padded_range_filled
            and isinstance(default, (float, int, bool))
        ):
            # The user's fill counts only up to the current padded length.
            # A narrower bucket can leave entire threads outside that row.
            width = strategy.block_size_var(strategy.block_index)
            assert width is not None
            input_name = select_past_padded_ranges(
                state,
                input_name,
                [(strategy.index_var(strategy.block_index), width)],
                default,
                acc_dtype,
            )
        if (
            strategy._synthetic_cute_lane_var is not None
            and isinstance(default, (float, int, bool))
            and not self._lane_reduce_marker_unsupported(state)
            and (threads := self._lane_reduce_threads_in_group()) is not None
        ):
            # The reduction axis is split across a synthetic per-thread lane
            # loop: the single warp reduction only covers one lane's worth of
            # elements. Emit a marker so the ``split_lane_loop_reductions``
            # post-pass produces the two-pass (accumulate across lanes ->
            # warp-combine across ``threads`` -> consume) structure.
            identity_expr = backend.cast_expr(
                constant_repr(default), _dtype_str(acc_dtype)
            )
            group_params = self._reshape_merged_reduction_group_params()
            physical_group = self._reshape_physical_reduction_group_params(state)
            if physical_group is not None:
                group_params = physical_group
                previous = (
                    strategy.fn.cute_state.lanes.reshape_physical_fallbacks.setdefault(
                        strategy._synthetic_cute_lane_var, physical_group
                    )
                )
                if previous != physical_group:
                    raise exc.BackendUnsupported(
                        "cute", "reshape reduction has conflicting physical groups"
                    )
            if group_params is not None and not fits_a_warp_butterfly(group_params[1]):
                raise exc.BackendUnsupported(
                    "cute",
                    f"reduction over merged tiles in groups of {group_params[1]} threads, "
                    "which a warp's shuffles cannot combine",
                )
            owner_lane = self._lane_reduce_owner(state, reshape_group=group_params)
            broadcast_owner = _reduces_repeated_value(state, dim)
            sibling_params = (
                self._sibling_axis_group_params(state) if group_params is None else None
            )

            def marker(
                value: str, combine: str, identity: str, index_candidates: bool = False
            ) -> str:
                if group_params is not None:
                    # The threads are those of the tiles.  The merged block has none, but
                    # an entry of ``num_threads``, which can say any other number.
                    group_pre, group_span, group_lane_expr = group_params
                    return _lane_reduce_marker_expr(
                        value,
                        combine,
                        identity,
                        group_span // group_pre,
                        group_pre=group_pre,
                        group_span=group_span,
                        group_lane_expr=group_lane_expr,
                        owner_lane=owner_lane,
                        broadcast_owner=broadcast_owner,
                        index_candidates=index_candidates,
                    )
                if sibling_params is None or sibling_params[0] == 1:
                    # (``_finalize_lane_reduce_marker`` drops the lane then.)
                    self.record_warp_reduction()
                if sibling_params is not None:
                    (
                        group_pre,
                        group_span,
                        group_lane_expr,
                        group_count,
                        shared_lane_expr,
                    ) = sibling_params
                    return _lane_reduce_marker_expr(
                        value,
                        combine,
                        identity,
                        threads,
                        group_pre=group_pre,
                        group_span=group_span,
                        group_lane_expr=group_lane_expr,
                        group_count=group_count,
                        owner_lane=owner_lane,
                        broadcast_owner=broadcast_owner,
                        shared_lane_expr=shared_lane_expr,
                        index_candidates=index_candidates,
                    )
                return _lane_reduce_marker_expr(
                    value,
                    combine,
                    identity,
                    threads,
                    owner_lane=owner_lane,
                    broadcast_owner=broadcast_owner,
                    index_candidates=index_candidates,
                )

            if not backend.is_indexed_reduction(reduction_type):
                expr = marker(input_name, reduction_type, identity_expr)
            else:
                # argmin/argmax: the winning value across the lanes, then the
                # lowest index holding it, as two dependent lane reductions.
                # The post-pass slices each marker's input by name, so it
                # stays a plain variable; the accumulator applies the cast.
                value_var = strategy.fn.new_var("lane_reduce_value", dce=True)
                state.add_statement(
                    f"{value_var} = "
                    + marker(
                        input_name,
                        "min" if reduction_type == "argmin" else "max",
                        identity_expr,
                    )
                )
                index_dtype = backend.tile_index_dtype(env.index_dtype)
                max_index = backend.cast_expr(
                    repr(torch.iinfo(index_dtype).max),
                    backend.index_type_str(index_dtype),
                )
                index = strategy.broadcast_str(
                    strategy.index_var(strategy.block_index), fake_input, dim
                )
                input_expr = backend.cast_expr(input_name, _dtype_str(acc_dtype))
                candidate_var = strategy.fn.new_var("lane_reduce_index", dce=True)
                state.add_statement(
                    f"{candidate_var} = "
                    + argreduce_candidate_expr(index, input_expr, value_var, max_index)
                )
                expr = backend.cast_expr(
                    marker(candidate_var, "min", max_index, index_candidates=True),
                    backend.dtype_str(fake_output.dtype),
                )
            return expr_from_string(
                strategy.maybe_reshape(expr, dim, fake_input, fake_output)
            )
        if (
            strategy._synthetic_cute_lane_var is not None
            and backend.is_indexed_reduction(reduction_type)
        ):
            # Without the lane marker each synthetic lane would overwrite the
            # previous lane's result.
            raise exc.BackendUnsupported(
                "cute",
                f"{reduction_type} over a reduction axis split across synthetic "
                "lanes whose lane reduction cannot be split into two passes",
            )
        if isinstance(default, (float, int, bool)):
            cross_warp = self._cute_sibling_axis_reduction_expr(
                state,
                input_name,
                reduction_type,
                dim,
                fake_input,
                fake_output,
                default,
            ) or self._cute_cross_warp_reduction_expr(
                state, input_name, reduction_type, default, acc_dtype
            )
        else:
            cross_warp = None
        if cross_warp is None:
            # The strategy's own reduction, of the masked lanes if any.
            cross_warp = strategy.call_reduction_function(
                input_name, reduction_type, dim, fake_input, fake_output
            )
        return expr_from_string(
            strategy.maybe_reshape(cross_warp, dim, fake_input, fake_output)
        )


def _is_empty_list_binding(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Assign)
        and isinstance(node.value, ast.List)
        and not node.value.elts
    )


class CuteLoopedReductionEmitter(
    CuteReductionEmitter[LoopedReductionStrategy], LoopedReductionEmitter
):
    """Lane loop, vector lattice, cluster split and finalize of a rolled
    reduction."""

    def __init__(self, strategy: LoopedReductionStrategy) -> None:
        super().__init__(strategy)
        # Whether ``_check_block_sized_extent`` has run: the sweeps of a
        # roll share one host check.
        self._block_sized_extent_checked = False

    def plan_max_threads(
        self, fn: DeviceFunction, block_index: int, max_threads: int
    ) -> int:
        # CuTe argreduce uses cute.arch.warp_reduction which is only
        # correct for threads_in_group<=32. Cap to warp size whenever
        # the rolled reduction will fold an indexed reduction over this
        # block.
        if _block_has_indexed_reduction(fn, block_index) or _block_has_custom_reduce(
            fn, block_index
        ):
            max_threads = min(max_threads, _CUTE_WARP_REDUCTION_THREADS)
        return max_threads

    def plan_requested_thread_count(
        self, fn: DeviceFunction, block_index: int, thread_count: int
    ) -> int:
        env = CompileEnvironment.current()
        # Autotunable per-rdim thread count: fewer threads per row
        # (each covering more elements via the lane loop) is often
        # faster for memory-bound row reductions. 0 = auto (keep the
        # chunk-derived count above).
        requested = env.config_spec.num_threads.config_get(
            cast("list[int]", fn.config.config.get("num_threads", []) or []),
            block_index,
            0,
        )
        if isinstance(requested, int) and 0 < requested < thread_count:
            thread_count = requested
        return thread_count

    def plan_lane_loop(
        self, fn: DeviceFunction, block_index: int, block_size: int, thread_count: int
    ) -> None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        if thread_count > 0 and block_size > thread_count:
            strategy._cute_reduction_lane_var = fn.new_var(
                f"reduction_lane_{block_index}",
                dce=False,
            )
            # Read autotuner-selected vector width and partition lane extent
            # into outer × inner = lane_extent/V × V.  When V==1 (default)
            # this preserves the original scalar codegen.
            cute_vector_widths = cast(
                "list[int]",
                fn.config.config.get("cute_vector_widths", []) or [],
            )
            vec_width = env.config_spec.cute_vector_widths.config_get(
                cute_vector_widths,
                block_index,
                1,
            )
            lanes, width = looped_reduction_lanes(
                block_size,
                thread_count,
                vec_width if isinstance(vec_width, int) else 1,
            )
            strategy._cute_reduction_lane_extent = lanes
            strategy._cute_reduction_vec_width = width
            strategy._loop_block_size = thread_count * lanes * width

    def plan_chunk_mask(self, block_index: int, mask_var: str | None) -> None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        if mask_var is not None and strategy._cute_reduction_vec_width > 1:
            # ``memory_ops`` is a registered codegen module ``backend_registry``
            # reloads; bind the helper at call time, not at import.
            from .memory_ops import cute_known_multiple

            strategy._cute_reduction_chunk_uniform_mask = cute_known_multiple(
                env,
                env.block_sizes[block_index].numel,
                strategy._cute_reduction_vec_width,
            )

    def plan_rolled_cluster(self, state: CodegenState, numel: sympy.Expr) -> sympy.Expr:
        self._maybe_apply_cute_rolled_cluster(state)
        if self.strategy._cute_rolled_cluster_n > 1:
            # Only the successfully claimed cluster needs a concrete extent.
            # The coverage proof used this exact metadata-guarded bound value.
            env = CompileEnvironment.current()
            numel = sympy.Integer(shape_env_size_hint(env.shape_env, numel))
        return numel

    def _maybe_apply_cute_rolled_cluster(self, state: CodegenState) -> None:
        """Decide whether ``cute_cluster_n`` applies to this rolled
        reduction (mirrors ``lane_cluster_split.apply_cluster_split`` for the
        tile-loop form).

        When applied, each of the ``cluster_n`` CTAs of a thread-block
        cluster rolls over its own contiguous ``numel/cluster_n`` slice of
        the reduction range, the finalize combines the partials across the
        cluster with one DSM exchange (every CTA receives the full result,
        so downstream row-scalar stores stay redundant-but-identical), and
        the consume sweep re-iterates only the CTA's slice — so loads and
        stores are sliced automatically.  The owning ``DeviceFunction``'s
        ``cute_state.simt_cluster_n`` is set so the host-side call emits the
        extra grid dim + cluster launch shape.
        """
        strategy = self.strategy
        if strategy._cute_rolled_cluster_checked:
            return
        strategy._cute_rolled_cluster_checked = True
        env = CompileEnvironment.current()
        cl = strategy.fn.config.config.get("cute_cluster_n", 1)
        if not isinstance(cl, int) or cl <= 1:
            return
        if strategy.fn.cute_state.lanes.simt_cluster_n > 1:
            # Another device loop's strategy already claimed the cluster
            # rank; splitting a second axis on the same rank would leave
            # only the diagonal rank x rank slices covered.
            return
        # The finalize must go through the cross-warp two-stage path (the
        # warp-shuffle path never crosses CTAs), and argreduce has no
        # cluster combine.
        if (
            strategy._thread_count <= 32
            or strategy._thread_count % 32 != 0
            or _block_has_indexed_reduction(strategy.fn, strategy.block_index)
        ):
            return
        # Sibling thread axes (e.g. a multi-row grid tile with block_m > 1)
        # would make the whole-CTA cluster reduce fold unrelated rows.
        grid_state = state.codegen.current_grid_state
        if grid_state is not None and any(
            size > 1 for size in grid_state.thread_axis_sizes.values()
        ):
            return
        # A thread that walks several tile rows (``num_threads`` 1 for a tile
        # of 8 rows) runs the roll loop and its finalize once per row in the
        # tile's per-thread lane loop, but a cluster exchange's single-phase
        # mbarrier admits one round per kernel
        # (``validate_cluster_reduce_placement``): keep the CTA reduce.
        if grid_state is not None and any(
            extent > 1
            and not grid_state.lane_loop_block_ids.get(
                lane_var, frozenset()
            ).isdisjoint(grid_state.block_ids)
            for lane_var, extent in grid_state.lane_loops
        ):
            return
        numel = env.specialize_expr(env.block_sizes[strategy.block_index].numel)
        # Static tails can be padded to whole chunks per CTA. Each rank owns
        # a disjoint contiguous padded slice, and the original extent still
        # masks the loads and reduction inputs. Dynamic extents retain the
        # exact input-metadata guard used by the unmasked cluster schedule.
        static_numel = isinstance(numel, sympy.Integer)
        if not static_numel and not env.specialized_multiple(
            numel, cl * strategy._loop_block_size
        ):
            return
        numel_int = shape_env_size_hint(env.shape_env, numel)
        if numel_int <= 0:
            return
        slice_len = (
            -(-numel_int // (cl * strategy._loop_block_size))
            * strategy._loop_block_size
            if static_numel
            else numel_int // cl
        )
        # Cluster rank-relative begin/end expressions use cutlass.Int32, and
        # an extent past that range, which a 64-bit index type admits, has
        # no split: a dynamic one is split exactly, so its last rank's stop
        # would be the extent itself, wrapped negative, and that CTA would
        # skip its slice.  Refuse the config instead of keeping the CTA
        # reduce, whose roll range is Int32 as well.
        if numel_int > 2**31 - 1:
            raise exc.BackendUnsupported(
                "cute",
                "cute_cluster_n > 1 cannot split a rolled reduction over "
                f"{numel_int} elements: its slice bounds exceed Int32",
            )
        # A logical extent can fit while the padded final slice overflows.
        if slice_len * cl > 2**31 - 1:
            return
        # Statements outside the roll loop execute once per cluster CTA —
        # benign only for plain stores of a tensor nothing else accesses.
        if cluster_split_races(strategy, strategy.block_index):
            return
        strategy._cute_rolled_cluster_n = cl
        strategy._cute_rolled_cluster_slice_len = slice_len
        strategy.fn.cute_state.lanes.simt_cluster_n = cl
        if slice_len * cl == numel_int:
            strategy._mask_var = None
        elif strategy._mask_var is None:
            strategy._mask_var = strategy.fn.new_var(
                f"mask_{strategy.block_index}", dce=True
            )
            strategy._cute_reduction_chunk_uniform_mask = env.known_multiple(
                numel, strategy._cute_reduction_vec_width
            )

    def _active_thread_axis_sizes(
        self, state: CodegenState, device_loop: DeviceLoopState
    ) -> dict[int, int]:
        strategy = self.strategy
        axis_sizes = strategy.fn.tile_strategy.thread_axis_sizes()
        # Earlier phases may have emitted axes outside this root's strategy
        # plan. Those threads still participate in shared-memory reductions.
        for axis, size in enumerate(state.codegen.max_thread_block_dims):
            axis_sizes[axis] = max(axis_sizes.get(axis, 1), size)
        seen: set[int] = set()
        for loops in state.codegen.active_device_loops.values():
            for loop_state in loops:
                if not isinstance(loop_state, (DeviceLoopState, DeviceGridState)):
                    continue
                key = id(loop_state)
                if key in seen:
                    continue
                seen.add(key)
                for axis, size in loop_state.thread_axis_sizes.items():
                    axis_sizes[axis] = max(axis_sizes.get(axis, 1), size)
        current_grid = state.codegen.current_grid_state
        if isinstance(current_grid, DeviceGridState):
            for axis, size in current_grid.thread_axis_sizes.items():
                axis_sizes[axis] = max(axis_sizes.get(axis, 1), size)
        for axis, size in device_loop.thread_axis_sizes.items():
            axis_sizes[axis] = max(axis_sizes.get(axis, 1), size)
        return axis_sizes

    def _cute_lanes_below_reduce_axis(
        self, state: CodegenState, device_loop: DeviceLoopState
    ) -> tuple[int, dict[int, int]]:
        """``(pre, axis_sizes)``: the live threads on the launch axes below this
        rolled reduction's thread axis, which interleave with its lanes."""
        strategy = self.strategy
        axis_sizes = self._active_thread_axis_sizes(state, device_loop)
        pre = 1
        for axis in range(strategy._get_thread_axis()):
            pre *= axis_sizes.get(axis, 1)
        return pre, axis_sizes

    def _cute_sibling_axis_reduction_expr(
        self,
        state: CodegenState,
        device_loop: DeviceLoopState,
        acc: str,
        reduction_type: str,
        default_value: float | bool,
        dtype: torch.dtype,
    ) -> str | None:
        """Thread combine of a rolled reduction above live sibling thread axes.

        A plain ``warp_reduction_*`` (and the ``pre=1`` cross-warp reduce of
        ``_cute_cross_warp_reduction_expr``) folds consecutive linear lanes,
        which here are the sibling lanes below the reduce axis:
        ``out[tile] = buf[:, :].sum(-1)`` with the row dim on thread axis 0 and
        a rolled column chunk on axis 1 summed rows instead of column lanes.
        Use the grouped reductions that keep the ``pre`` interleaved sibling
        lanes distinct, as ``PersistentReductionStrategy`` does.  Returns
        ``None`` when the reduce axis is at the bottom of the lanes.
        """
        strategy = self.strategy
        env = CompileEnvironment.current()
        backend = env.backend
        if strategy._thread_count <= 1:
            return None
        pre, axis_sizes = self._cute_lanes_below_reduce_axis(state, device_loop)
        if pre <= 1:
            return None
        reduce_axis = strategy._get_thread_axis()

        def refuse(reason: str) -> NoReturn:
            # Under the layout ``cute_vloop_sink`` planned (the reduce axis
            # above the vector tile's lanes), the kernel is generated again
            # with the default one, as for the argreduce
            # (``check_indexed_reduction_lanes``).
            refusal = VloopSinkLayoutRefused.refusal_type(
                cute_env_state(env).vloop_sink_reduction_layout_planned
            )
            raise refusal(
                "cute",
                f"rolled {reduction_type} over thread axis {reduce_axis} "
                f"interleaved with {pre} sibling lanes below it: {reason}",
            )

        if strategy._cute_rolled_cluster_n > 1:
            refuse("the cluster-split reduce combines whole CTAs")
        if (
            axis_sizes.get(reduce_axis, strategy._thread_count)
            != strategy._thread_count
        ):
            refuse("another block shares the reduce axis")
        axis_sizes[reduce_axis] = strategy._thread_count
        group_span = pre * strategy._thread_count
        num_threads = 1
        for size in axis_sizes.values():
            num_threads *= size
        if (
            group_span > _CUTE_WARP_REDUCTION_THREADS
            and group_span % _CUTE_WARP_REDUCTION_THREADS != 0
        ) or num_threads % group_span != 0:
            refuse("the thread axes do not tile the reduce group")
        # The warp combine needs the launch to match the axes up to this one
        # (they order the warp lanes); the two-stage combine keys shared memory
        # on the linear thread index, so it needs every launch axis.
        planned_dims = tuple(
            starmap(
                max,
                zip(
                    strategy._planned_thread_dims(),
                    state.codegen.max_thread_block_dims,
                    strict=True,
                ),
            )
        )
        checked_axes = (
            range(reduce_axis + 1)
            if group_span <= _CUTE_WARP_REDUCTION_THREADS
            else range(len(planned_dims))
        )
        if any(axis_sizes.get(axis, 1) != planned_dims[axis] for axis in checked_axes):
            refuse(f"its thread group is not provable under the launch {planned_dims}")
        lane_expr = backend.thread_linear_index_expr(axis_sizes)
        if lane_expr is None:
            refuse("no linear thread index for the block layout")
        identity_expr = backend.cast_expr(
            constant_repr(default_value), _dtype_str(dtype)
        )
        if group_span <= _CUTE_WARP_REDUCTION_THREADS:
            return _grouped_warp_reduce_expr(
                reduction_type,
                acc,
                identity_expr,
                lane_expr,
                pre=pre,
                group_span=group_span,
            )
        result_var = strategy.fn.new_var("looped_reduce_result", dce=True)
        device_loop.outer_suffix.extend(
            _grouped_two_stage_reduce_stmts(
                result_var,
                reduction_type,
                acc,
                identity_expr,
                lane_expr,
                pre=pre,
                group_span=group_span,
                group_count=num_threads // group_span,
            )
        )
        return result_var

    def _cute_cross_warp_reduction_expr(
        self,
        state: CodegenState,
        device_loop: DeviceLoopState,
        input_name: str,
        reduction_type: str,
        default_value: float | bool,
        dtype: torch.dtype,
    ) -> str | None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        backend = env.backend
        # Once ``_maybe_apply_cute_rolled_cluster`` sliced the roll range,
        # every CTA holds only a partial sum — any fallback to a
        # non-cluster reduction would silently drop the peer CTAs'
        # contributions, so every bail-out below must hard-fail instead.
        cluster_n = strategy._cute_rolled_cluster_n

        def unsupported(reason: str) -> None:
            if cluster_n > 1:
                raise exc.BackendUnsupported(
                    "cute",
                    f"cute_cluster_n > 1 rolled reduction: {reason}",
                )

        if strategy._thread_count <= 32 or backend.is_indexed_reduction(reduction_type):
            unsupported("requires a cross-warp non-indexed reduce")
            return None

        axis_sizes = self._active_thread_axis_sizes(state, device_loop)
        reduction_axis = strategy._get_thread_axis()
        axis_sizes[reduction_axis] = max(
            axis_sizes.get(reduction_axis, 1), strategy._thread_count
        )
        num_threads = 1
        for size in axis_sizes.values():
            num_threads *= size
        group_span = strategy._thread_count
        if num_threads % group_span != 0:
            unsupported("thread axes do not tile the reduce group")
            return None
        if reduction_axis == 0 and cluster_n == 1:
            # An independent output axis can be entered after this reduction,
            # but still enlarge the launch. Each duplicate reduction needs its
            # own shared-memory slots, keyed by the complete physical thread ID.
            lane_expr = runtime_lane_expr(backend.index_type_str(env.index_dtype))
            group_count = (MAX_THREADS_PER_BLOCK + group_span - 1) // group_span
        else:
            # Other layouts require every planned or previously emitted axis
            # to participate in the shared reduction's linear thread index.
            planned_dims = tuple(
                starmap(
                    max,
                    zip(
                        strategy._planned_thread_dims(),
                        state.codegen.max_thread_block_dims,
                        strict=True,
                    ),
                )
            )
            planned_block_threads = planned_dims[0] * planned_dims[1] * planned_dims[2]
            if num_threads != planned_block_threads:
                unsupported("another strategy contributes unentered thread axes")
                return None
            lane_expr = backend.thread_linear_index_expr(axis_sizes)
            if lane_expr is None:
                unsupported("no linear thread index for the block layout")
                return None
            group_count = num_threads // group_span

        identity_expr = backend.cast_expr(
            constant_repr(default_value), _dtype_str(dtype)
        )
        if cluster_n > 1:
            if group_count != 1:
                # The cluster reduce combines across the WHOLE CTA; a
                # multi-group reduce (several rows per CTA) would fold
                # unrelated rows together.
                raise exc.BackendUnsupported(
                    "cute",
                    "cute_cluster_n > 1 requires a whole-CTA reduce group "
                    "for the rolled reduction",
                )
            if dtype not in CLUSTER_EXCHANGE_DTYPES:
                # The cluster exchange has a remote store for these types
                # only (see _cute_grouped_reduce_cluster).
                raise exc.BackendUnsupported(
                    "cute",
                    "cute_cluster_n > 1 requires an fp32, int32 or int64 reduction "
                    f"accumulator, got {dtype}",
                )
            return self._emit_rolled_cluster_reduce(
                device_loop=device_loop,
                input_name=input_name,
                reduction_type=reduction_type,
                identity_expr=identity_expr,
                lane_expr=lane_expr,
                group_span=group_span,
                cluster_n=cluster_n,
                dtype=dtype,
            )
        lane_var = strategy.fn.new_var("looped_reduce_lane", dce=True)
        lane_in_group_var = strategy.fn.new_var("looped_reduce_lane_in_group", dce=True)
        lane_mod_pre_var = strategy.fn.new_var("looped_reduce_lane_mod_pre", dce=True)
        result_var = strategy.fn.new_var("looped_reduce_result", dce=True)
        device_loop.outer_suffix.append(
            statement_from_string(f"{lane_var} = {lane_expr}")
        )
        device_loop.outer_suffix.append(
            statement_from_string(f"{lane_in_group_var} = ({lane_var}) % {group_span}")
        )
        device_loop.outer_suffix.append(
            statement_from_string(f"{lane_mod_pre_var} = ({lane_in_group_var}) % 1")
        )
        reduce = ReduceCall(
            scope=ReduceScope.SHARED_TWO_STAGE,
            op=reduction_type,
            input=input_name,
            identity=identity_expr,
            lane_expr=lane_var,
            lane_in_group=lane_in_group_var,
            lane_mod_pre=lane_mod_pre_var,
            pre=1,
            group_span=group_span,
            group_count=group_count,
        )
        device_loop.outer_suffix.append(
            statement_from_string(f"{result_var} = {reduce.render()}")
        )
        return result_var

    def _emit_rolled_cluster_reduce(
        self,
        *,
        device_loop: DeviceLoopState,
        input_name: str,
        reduction_type: str,
        identity_expr: str,
        lane_expr: str,
        group_span: int,
        cluster_n: int,
        dtype: torch.dtype,
    ) -> str:
        """Finalize a cluster-split rolled reduction: combine the CTA's
        partial across its warps AND the ``cluster_n`` peer CTAs with one
        DSM exchange (every CTA receives the full result).  The SMEM
        receive buffer and mbarrier are allocated + initialized in the
        kernel preamble; ``codegen_function_def`` emits ONE
        ``mbarrier_init_fence`` + cluster arrive/wait covering every site.
        """
        strategy = self.strategy
        buf_var, mbar_var = _cute_cluster_reduce_smem_vars(
            strategy.fn, group_span, cluster_n, dtype
        )
        lane_var = strategy.fn.new_var("looped_reduce_lane", dce=True)
        result_var = strategy.fn.new_var("looped_reduce_result", dce=True)
        device_loop.outer_suffix.append(
            statement_from_string(f"{lane_var} = {lane_expr}")
        )
        reduce = ReduceCall(
            scope=ReduceScope.CLUSTER,
            op=reduction_type,
            input=input_name,
            identity=identity_expr,
            lane_expr=lane_var,
            buffers=(buf_var, mbar_var),
            group_span=group_span,
            cluster_n=cluster_n,
        )
        device_loop.outer_suffix.append(
            statement_from_string(f"{result_var} = {reduce.render()}")
        )
        return result_var

    def register_dynamic_trip_count(
        self,
        state: CodegenState,
        numel: sympy.Expr,
        offset_var: str,
        block_size_var: str,
    ) -> None:
        """Expose a symbolic extent's trip count as a constexpr kernel param.

        A symbolic extent has no static trip count, so the host computes
        ``ceil(extent / block)`` and passes it as ``cutlass.Constexpr``.  The
        roll then iterates ``range(0, TRIPS * block, block)``: the same trips
        as ``range(0, extent, block)`` but with a trace-time constant bound
        the DSL can unroll, and the two-pass load fuser sizes its per-thread
        cache as ``TRIPS * lanes * V`` (exact for every runtime extent) while
        making its profitability decision from the bound size hint.  Each
        distinct trip count is a distinct constexpr value and so traces the
        kernel again: launch schemas that bake tensor shapes already trace
        once per shape, while shape-agnostic schemas (matmul wrapper plans)
        gain one trace per trip count.  The entry is keyed by the roll's
        offset variable, the loop target the later AST passes match on.
        """
        strategy = self.strategy
        trips = state.device_function.cute_state.lanes.dynamic_reduction_trips
        if offset_var in trips or isinstance(numel, (int, sympy.Integer)):
            return
        if strategy._cute_rolled_cluster_n > 1:
            return
        env = CompileEnvironment.current()
        block_mapping, _ = find_block_size_symbols(numel)
        if block_mapping:
            self._check_block_sized_extent(state, numel, block_size_var)
            return
        trips_var = f"_REDUCTION_TRIPS_{strategy.block_index}"
        host_numel = HostFunction.current().sympy_expr(
            numel, state.device_function.config
        )
        state.device_function.constexpr_arg_with_host_def(
            trips_var,
            f"({host_numel} + {block_size_var} - 1) // {block_size_var}",
        )
        self._emit_roll_launch_check(state, host_numel, trips_var, block_size_var)
        size_hint = shape_env_size_hint(env.shape_env, numel)
        hint_trips = max(1, -(-size_hint // strategy._loop_block_size))
        trips[offset_var] = (hint_trips, trips_var)

    def _emit_roll_launch_check(
        self, state: CodegenState, host_numel: str, trips: str, block_size_var: str
    ) -> None:
        """Have the host refuse a launch whose roll does not fit Int32.

        A binding can serve more than one extent, so the bound that
        ``rolled_range`` checks for a fixed extent is the host's to check at
        each launch of a dynamic one, from the trips ``trips`` of the extent
        ``host_numel`` (host expressions): past the bound the stop would
        wrap, and the roll would reduce nothing or a part of the row.
        """
        message = (
            "CuTe rolled reduction over %d elements in chunks of %d: its "
            "loop bounds exceed Int32"
        )
        state.codegen.host_statements.append(
            statement_from_string(
                f"if ({trips} + 1) * {block_size_var} > {_CUTE_ROLL_INT32_END}:\n"
                f"    raise RuntimeError({message!r} % "
                f"({host_numel}, {block_size_var}))"
            )
        )

    def _check_block_sized_extent(
        self, state: CodegenState, numel: sympy.Expr, block_size_var: str
    ) -> None:
        """The host check of a roll whose extent depends on a block size.

        Such a roll has no trip count, and its stop is a device value.  The
        host checks it before the launch, as it checks a trip count, where
        it has the extent: under the host variable that names the whole
        extent, or else under the config (``_cute_extent_under_config``),
        when that leaves only symbols the host can read: those with a host
        origin, and a config value that stays a symbol there (a float one,
        which ``HostFunction.sympy_expr`` prints as its literal).  An extent
        that the config makes an integer is ``rolled_range``'s to refuse.
        Any other extent has a symbol that is no host value, so the host
        cannot check it; no kernel is known to reach the roll with one.
        """
        if self._block_sized_extent_checked:
            return
        self._block_sized_extent_checked = True
        host = HostFunction.current()
        config = state.device_function.config
        extent = _cute_extent_under_config(numel, config)
        if isinstance(extent, sympy.Integer):
            return
        origins = host.expr_to_origin

        def host_reads(symbol: sympy.Basic) -> bool:
            if symbol in origins:
                return origins[symbol].origin.is_host()
            assert isinstance(symbol, sympy.Symbol)
            selected = host.resolve_tunable_expr(symbol, config)
            return isinstance(selected, (int, float, bool))

        named = origins.get(numel)
        if named is not None and named.origin.is_host():
            host_numel = named.origin.host_str()
        elif all(map(host_reads, extent.free_symbols)):
            host_numel = host.sympy_expr(extent, config)
        else:
            return
        self._emit_roll_launch_check(
            state,
            host_numel,
            f"(({host_numel} + {block_size_var} - 1) // {block_size_var})",
            block_size_var,
        )

    def emit_lane_loop_body(
        self,
        state: CodegenState,
        inner_body: list[ast.AST],
        numel: sympy.Expr,
        offset_var: str,
        index_var: str,
        block_size_var: str,
    ) -> list[ast.AST]:
        strategy = self.strategy
        env = CompileEnvironment.current()
        block_index = strategy.block_index
        reduction_lane_var = strategy._cute_reduction_lane_var
        vec = strategy._cute_reduction_vec_width
        # A vec width above one unrolls the lane body via a constexpr
        # V-loop: the hoisted integer-vector load is bitcast per element so
        # both the reduce sweep and the consume sweep stay on the scalar
        # pipeline (the CuTe DSL cannot safely subscript bf16/fp16 vectors).
        consume_unroll = vec > 1
        # The lane body of this sweep (``LaneLoopContext``): the per-(tensor,
        # base pointer, guard, width) cache of hoisted vec loads so the dispatcher
        # reuses one hoist per key instead of emitting a fresh vec load on
        # every call, the lane coordinates named ahead of those hoists,
        # the per-lane-iter base index the ``unroll``-mode hoists
        # compute the vec pointer from, the constexpr V-loop node that
        # positions the hoists and the store flushes, the lane body list the
        # dispatcher splices into (None until the consume-unroll form below
        # builds it) and the store flush sites already spliced in, in source
        # order.  Rebuilt per sweep; the chunk predicate persists.
        context = strategy.lane_context
        context.vec_loads = {}
        context.coordinates = {}
        context.base_index_var = None
        context.vloop = None
        context.lane_body = None
        context.vec_stores = []
        context.vec_lane_var = None
        context.row_shift_var = None
        context.row_shift_stmt = None
        context.row_shift_set = False
        context.row_shift_phase = None
        context.chunk_full_stmt = None
        context.row_phase_terms = []
        # ``cute_realign_reduction_rows``: the row's loop runs on the
        # packets' grid, ``shift`` elements ahead of the row, so a row whose
        # first element is off a packet boundary still moves whole packets;
        # its first and last chunks, which straddle the row's ends, move by
        # element (the whole-chunk predicate and the tail forms of a row
        # that its packets do not divide).  Only a masked roll on one CTA
        # whose trips are the loop's own, and no argmin/argmax: a masked
        # lane ahead of the row has an index below every element's, which
        # wins a tie on the identity (``rolled_reduction_row_blocks``).
        # Not where the config loads packets through an index in the row
        # (``loads_indexed_packets``): what proves those holds a chunk to
        # the multiples of the packet from the row's start.
        # Not in code that an unversioned AOT bundle may hold, the binding's
        # own or that of a kernel whose stage it is
        # (``unversioned_aot_holds_the_code``): such a bundle launches the code
        # for inputs at any base residue, where these rows loaded single
        # elements at any address before the knob.  And only where every
        # tensor the kernel stores through is proven apart from the others
        # it names, for every call of the code, and is reached at one
        # subscript (``device_ir_stores_stand_alone``; the first is what
        # ``cute_realign_packet_loads`` asks of the finished kernel): a
        # chunk on the grid loads its packets ahead of its lanes' stores,
        # which flush behind them, where the loop as written stored a
        # lane's element ahead of a later load or store of it.
        realign = (
            state.config.config.get("cute_realign_reduction_rows") is True
            and not unversioned_aot_holds_the_code(env)
            and vec > 1
            and not _block_has_indexed_reduction(strategy.fn, strategy.block_index)
            and not loads_indexed_packets(state.config, state.codegen, block_index)
            and reduction_lane_var is not None
            and strategy._mask_var is not None
            and strategy._cute_rolled_cluster_n <= 1
            and state.device_function.cute_state.lanes.dynamic_reduction_trips.get(
                offset_var
            )
            is None
            # (An extent over a block size has no trip count either, and
            # its host check does not allow for the trip that the shift
            # can add: ``_check_block_sized_extent``.)
            and isinstance(
                _cute_extent_under_config(
                    env.specialize_expr(env.block_sizes[block_index].numel),
                    state.device_function.config,
                ),
                sympy.Integer,
            )
            and device_ir_stores_stand_alone(state.codegen.codegen_graphs)
        )
        vec_lane_var: str | None = None
        base_expr: str = ""
        if reduction_lane_var is not None:
            if vec > 1:
                # base = offset + thread_idx*V + lane*(THREADS*V)
                base_expr = (
                    f"{offset_var} + "
                    f"{strategy._index_init_expr(f'({block_size_var})', env.index_type(), block_index)} "
                    f"* {vec} + "
                    f"cutlass.Int32({reduction_lane_var}) * {strategy._thread_count * vec}"
                )
                if realign:
                    context.row_shift_var = strategy.fn.new_var(
                        f"reduction_row_shift_{block_index}", dce=False
                    )
                    base_expr = f"({base_expr}) - {context.row_shift_var}"
                    strategy._cute_reduction_chunk_uniform_mask = False
                if consume_unroll:
                    vec_lane_var = strategy.fn.new_var(
                        f"reduction_vec_lane_{block_index}",
                        dce=False,
                    )
                    strategy.fn.cute_state.lanes.full_slice_lanes[vec_lane_var] = (
                        block_index
                    )
                    context.base_index_var = strategy.fn.new_var(
                        f"reduction_lane_base_{block_index}",
                        dce=False,
                    )
                    context.vec_lane_var = vec_lane_var
                    # index_var = base + vi  (used inside the constexpr loop)
                    inner_body[0] = statement_from_string(
                        f"{index_var} = {context.base_index_var} + cutlass.Int32({vec_lane_var})"
                    )
                else:
                    inner_body[0] = statement_from_string(f"{index_var} = {base_expr}")
            else:
                inner_body[0] = statement_from_string(
                    f"{index_var} = {offset_var} + {strategy._index_init_expr(f'({block_size_var})', env.index_type(), block_index)} + cutlass.Int32({reduction_lane_var}) * {strategy._thread_count}"
                )
        guard = ""
        if (
            bound := thread_budget.row_thread_guard(state.codegen, strategy)
        ) is not None:
            self.ensure_row_mask()
            guard = f"{bound} and " if bound else ""
            if consume_unroll:
                self.plan_chunk_mask(block_index, strategy._mask_var)
                if realign:
                    # A shifted row keeps its elements' bounds and the
                    # whole-chunk predicate whatever its extent: a chunk
                    # starts ahead of the row.
                    strategy._cute_reduction_chunk_uniform_mask = False
        chunk_mask_stmts: list[ast.AST] = []
        if (mask_var := strategy._mask_var) is not None:
            numel_expr = state.sympy_expr(numel)
            if consume_unroll and context.base_index_var is not None:
                chunk_in_bounds = guard + strategy.cute_chunk_in_bounds_expr(state)
                if strategy._cute_reduction_chunk_uniform_mask:
                    # ``numel % V == 0``: the chunk base decides every lane of
                    # the chunk, so the mask is defined once above the V-loop
                    # and vector loads/stores can be predicated on it.
                    chunk_mask_stmts.append(
                        statement_from_string(f"{mask_var} = {chunk_in_bounds}")
                    )
                else:
                    # The tail chunk may straddle the extent: keep the
                    # per-element mask and expose the whole-chunk predicate
                    # for the vector fast path; its negation selects the
                    # per-element tail.
                    # (A shifted row's predicate has a name of its own, by
                    # which ``whole_chunk_arms`` knows the loops it splits.)
                    stem = (
                        "reduction_grid_chunk_full"
                        if realign
                        else "reduction_chunk_full"
                    )
                    context.chunk_full_var = strategy.fn.new_var(
                        f"{stem}_{block_index}", dce=True
                    )
                    strategy.fn.cute_state.lanes.whole_chunk_flags.add(
                        context.chunk_full_var
                    )
                    chunk_full_stmt = statement_from_string(
                        f"{context.chunk_full_var} = {chunk_in_bounds}"
                    )
                    chunk_mask_stmts.append(chunk_full_stmt)
                    if context.row_shift_var is not None:
                        assert isinstance(chunk_full_stmt, ast.Assign)
                        context.chunk_full_stmt = chunk_full_stmt
            if not strategy._cute_reduction_chunk_uniform_mask or not chunk_mask_stmts:
                in_row = f"{index_var} < {numel_expr}"
                if context.row_shift_var is not None:
                    in_row = f"{index_var} >= 0 and {in_row}"
                inner_body.append(
                    statement_from_string(f"{mask_var} = {guard}{in_row}")
                )
        body: list[ast.AST] = inner_body
        if reduction_lane_var is not None:
            if consume_unroll and vec_lane_var is not None:
                # for vi in cutlass.range_constexpr(V): ...
                vec_for = cast(
                    "ast.For",
                    ast.parse(
                        f"for {vec_lane_var} in cutlass.range_constexpr({vec}):\n"
                        f"    pass"
                    ).body[0],
                )
                vec_for.body = inner_body  # type: ignore[assignment]
                setattr(vec_for, HELION_REDUCTION_VLOOP_ATTR, True)
                # The lane-loop body holds the per-lane base index, then any
                # dispatcher-requested vec hoists, then the constexpr loop.
                base_stmt = statement_from_string(
                    f"{context.base_index_var} = {base_expr}"
                )
                shift_stmts: list[ast.AST] = []
                if context.row_shift_var is not None:
                    shift_stmt = statement_from_string(
                        f"{context.row_shift_var} = cutlass.Int32(0)"
                    )
                    assert isinstance(shift_stmt, ast.Assign)
                    context.row_shift_stmt = shift_stmt
                    shift_stmts.append(shift_stmt)
                lane_body: list[ast.AST] = [
                    *shift_stmts,
                    base_stmt,
                    *chunk_mask_stmts,
                    vec_for,
                ]
                body = [
                    _create_lane_loop(
                        reduction_lane_var,
                        strategy._cute_reduction_lane_extent,
                        lane_body,
                    )
                ]
                # Record the V-loop node so hoists (inserted before it) and
                # vec-store flushes (appended after it) can locate it even
                # once it is no longer the last lane_body entry.
                context.vloop = vec_for
                # Stash the lane body list so the dispatcher can splice
                # hoists in (BETWEEN base_stmt and vec_for) as it runs.
                context.lane_body = lane_body
            else:
                body = [
                    _create_lane_loop(
                        reduction_lane_var,
                        strategy._cute_reduction_lane_extent,
                        inner_body,
                    )
                ]
        return body

    def finish_lane_loop_body(self) -> None:
        # A packet store of this sweep was collected while the V-loop body
        # was still being built, and flushes after it: one that a later
        # statement of the body observes returns to its scalar store, unless
        # the body accesses what may be its elements ahead of it as well. Where
        # a load of its lane has to see such a store, the roll is refused.
        context = self.strategy.lane_context
        if context.vloop is not None:
            # ``memory_ops`` is reloaded by ``backend_registry``; bind the
            # helper at call time, not at import.
            from .memory_ops import check_reloaded_stores
            from .memory_ops import demote_reordered_tile_vec_stores

            body = context.vloop.body
            restored = demote_reordered_tile_vec_stores(
                context, self.strategy.fn, body, elementwise=True
            )
            check_reloaded_stores(context, self.strategy.fn, body, restored)
        statement, vloop = context.chunk_full_stmt, context.vloop
        if (
            statement is not None
            and vloop is not None
            and context.lane_body is not None
            and vloop in context.lane_body
            and statement in context.lane_body
        ):
            # A shifted row (``cute_realign_reduction_rows``): a chunk moves
            # as packets where it lies inside the row and every access's
            # packet is on its tensor's boundary there, by element
            # otherwise.  The predicate is bound right ahead of the V-loop,
            # behind the copies of the row indices that the phases read.
            context.lane_body.remove(statement)
            statement.value = cast(
                "ast.expr",
                expr_from_string(
                    " and ".join(
                        f"({term})"
                        for term in (
                            ast.unparse(statement.value),
                            *context.row_phase_terms,
                        )
                    )
                ),
            )
            position = context.lane_body.index(vloop)
            # (ahead of the compile-time lists that collect a packet store's
            # lanes: each of the two statement lists that ``whole_chunk_arms``
            # makes of what is behind the predicate fills a list of its own)
            while position and _is_empty_list_binding(context.lane_body[position - 1]):
                position -= 1
            context.lane_body.insert(position, statement)

    def rolled_range(
        self,
        state: CodegenState,
        offset_var: str,
        block_size_var: str,
        range_begin: str,
        range_end: str,
    ) -> tuple[str, str]:
        strategy = self.strategy
        env = CompileEnvironment.current()
        chunk = strategy._loop_block_size
        # The extent under the config: an integer where the binding and
        # the config fix it.
        numel = _cute_extent_under_config(
            env.specialize_expr(env.block_sizes[strategy.block_index].numel),
            state.device_function.config,
        )
        # Where the roll's counter leaves its loop, when that is fixed: the
        # stop of a static extent, rounded up to whole chunks, or the last
        # stop of a cluster split.
        counter_end: int | None = None
        if isinstance(numel, sympy.Integer):
            counter_end = -(-int(numel) // chunk) * chunk
        dynamic_trips = (
            state.device_function.cute_state.lanes.dynamic_reduction_trips.get(
                offset_var
            )
        )
        if dynamic_trips is not None:
            # Same ``ceil(extent / block)`` trips as ``range(0, extent, block)``
            # (the bounds mask still covers the tail), but the bound is a
            # trace-time constant, so the DSL can unroll the short roll and
            # keep the trip-indexed register cache in registers instead of
            # dynamically indexed local memory.
            range_end = f"{dynamic_trips[1]} * {block_size_var}"
        if strategy._cute_rolled_cluster_n > 1:
            # Cluster split: each of the ``cluster_n`` CTAs rolls over its
            # own contiguous slice (the launch adds a grid dim of
            # ``cluster_n`` CTAs per outer index); the finalize combines
            # the partials across the cluster.
            slice_len = strategy._cute_rolled_cluster_slice_len
            rank_expr = env.backend.program_id_expr(1, index_dtype="cutlass.Int32")
            range_begin = f"{rank_expr} * {slice_len}"
            range_end = f"{rank_expr} * {slice_len} + {slice_len}"
            # The last rank's stop.  Every slice is whole chunks, of the
            # extent that the binding of a dynamic split is keyed on.
            counter_end = slice_len * strategy._cute_rolled_cluster_n
        # A stop past Int32 wraps modulo 2**32, without an error below
        # 2**32, and the loop runs the trips of what is left: none, or
        # those of a part of the row.  A stop inside Int32 whose last
        # chunk crosses it is worse: the counter wraps where it should
        # leave the loop, and the loop does not end.  The extent of a
        # dynamic roll on one CTA is not fixed here: the host checks it at
        # each launch (``register_dynamic_trip_count``).
        if strategy.lane_context.row_shift_var is not None:
            # The shifted row ends up to a packet less one past the extent.
            range_end = f"{range_end} + {strategy._cute_reduction_vec_width - 1}"
            if counter_end is not None:
                counter_end += chunk
        if counter_end is not None and counter_end + chunk > _CUTE_ROLL_INT32_END:
            raise exc.BackendUnsupported(
                "cute",
                "a rolled reduction over "
                f"{shape_env_size_hint(env.shape_env, numel)} elements in "
                f"chunks of {chunk}: its loop bounds exceed Int32",
            )
        return range_begin, range_end

    def emit_packed_argreduce(
        self,
        state: CodegenState,
        device_loop: DeviceLoopState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        fake_output: torch.Tensor,
    ) -> ast.AST | None:
        strategy = self.strategy
        backend = CompileEnvironment.current().backend
        if not backend.is_indexed_reduction(reduction_type):
            return None
        return codegen_packed_reduction(
            state,
            strategy,
            device_loop,
            input_name,
            reduction_type,
            dim,
            fake_input,
            fake_output,
        )

    def emit_cross_thread_reduction(
        self,
        state: CodegenState,
        device_loop: DeviceLoopState,
        acc: str,
        reduction_type: str,
        default: float | bool,
        acc_dtype: torch.dtype,
    ) -> str | None:
        return self._cute_sibling_axis_reduction_expr(
            state, device_loop, acc, reduction_type, default, acc_dtype
        ) or self._cute_cross_warp_reduction_expr(
            state, device_loop, acc, reduction_type, default, acc_dtype
        )

    def check_indexed_reduction_lanes(
        self, state: CodegenState, device_loop: DeviceLoopState, reduction_type: str
    ) -> None:
        strategy = self.strategy
        if (
            strategy._thread_count > 1
            and self._cute_lanes_below_reduce_axis(state, device_loop)[0] > 1
        ):
            # The argreduce finalize folds consecutive lanes too.  Under the
            # layout ``cute_vloop_sink`` planned, the kernel is generated
            # again with the default one.
            env_state = cute_env_state(CompileEnvironment.current())
            refusal = VloopSinkLayoutRefused.refusal_type(
                env_state.vloop_sink_reduction_layout_planned
            )
            raise refusal(
                "cute",
                f"rolled {reduction_type} over thread axis "
                f"{strategy._get_thread_axis()} interleaved with sibling "
                "lanes below it",
            )


class CuteBlockReductionEmitter(
    CuteReductionEmitter[BlockReductionStrategy], BlockReductionEmitter
):
    """Cross-thread combines of a reduction over a tile dim."""

    def check_static_thread_extent(self, reduction_type: str) -> None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        if (
            symbolic_extent := strategy.fn.tile_strategy.symbolic_thread_extent_expr(
                strategy.block_index
            )
        ) is not None:
            # The dim lives one element per thread on a launch axis whose
            # extent is a kernel argument (``hl.tile(n, block_size=bsz)``).
            # Every combine across threads is sized at codegen, where the
            # extent is unknown: the strided and direct forms find no thread
            # axis and the fallback below passes each thread's own element
            # through as the total.
            raise exc.BackendUnsupported(
                env.backend.name,
                f"{reduction_type} over tile dim {strategy.block_index}, whose "
                f"{symbolic_extent} threads are sized by a kernel argument: the "
                "combine across them needs a static thread extent",
            )

    def lane_element(self, state: CodegenState, input_name: str) -> str:
        """The value of ``input_name`` in one lane of the reduced block.

        Each lane of the loop that walks the block adds one element.  A value
        that is the same along the block, ``v`` in

            v = x[t].reshape([t, 1]).expand(t, r)
            acc = acc + torch.sum(v, -1)

        reads no lane, so that the lane placement ran it once, outside the
        lanes, and its reduction with it: at ``cute_vector_widths`` 8 the 32
        threads of a tile of 256 added 32 elements, and the sum was an eighth
        of what it should be:

            load = (x.iterator + ...).load()
            for tile_offset_1 in range(0, 4096, 256):
                sum_1 = cute.arch.warp_reduction_sum(load, threads_in_group=32)
                acc = acc + sum_1

        Given the names of the lane, one for each loop that walks the block, the
        value belongs to it, for the placement and for every pass after it:

            for tile_offset_1 in range(0, 4096, 256):
                for lane_1 in range(1):
                    fold = 0
                    for vec_lane_1 in cutlass.range_constexpr(8):
                        lane_value = _cute_lane_value(load, lane_1, vec_lane_1)
                        fold = fold + lane_value
                    sum_1 = cute.arch.warp_reduction_sum(fold, threads_in_group=32)
                    acc = acc + sum_1

        A value whose code reads the lane stays as it is, and so does one that
        no lane loop walks.
        """
        strategy = self.strategy
        codegen = strategy._codegen
        loops = {
            id(loop): loop
            for loop in chain(
                *codegen.active_device_loops.values(), [codegen.current_grid_state]
            )
            if isinstance(loop, (DeviceLoopState, DeviceGridState))
        }
        names: list[str] = []
        lanes: set[str] = set()
        masks: set[str] = set()
        setup: list[ast.AST] = []
        for loop in loops.values():
            for lane_var, blocks in loop.lane_loop_block_ids.items():
                if strategy.block_index in blocks:
                    wrapper = loop.vec_lane_wrappers.get(lane_var)
                    names.append(lane_var)
                    if wrapper is not None:
                        names.append(wrapper.vec_lane_var)
                    lanes |= _cute_lane_coordinates(lane_var, wrapper)
                    masks |= loop.tile_masks
                    setup += loop.lane_setup_statements
        if not names or names_a_lane(
            input_name, [setup, *codegen.statements_stack[1:]], lanes, masks
        ):
            return input_name
        name = strategy.fn.new_var("lane_value", dce=True)
        call = f"_cute_lane_value({', '.join([input_name, *names])})"
        state.add_statement(f"{name} = {call}")
        return name

    def emit_sequence_reduction(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        acc_dtype: torch.dtype,
        default: float | bool,
    ) -> str | None:
        if (
            self.strategy.fn.config.config.get("cute_reduction_sequence", "scalar")
            != "scalar"
        ):
            return sequence_reduction_expr(
                self, state, input_name, reduction_type, acc_dtype, default
            )
        return None

    def emit_carried_lane_loop_reduction(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        acc_dtype: torch.dtype,
        default: float | bool,
    ) -> str | None:
        if (
            not self._lane_reduce_marker_unsupported(state)
            and (threads := self._lane_reduce_threads_in_group()) is not None
        ):
            # The block is split across a per-thread lane loop. The
            # single-pass lane loop can only produce a per-lane partial,
            # but every consumer needs the full reduction. Emit a marker
            # that the ``split_lane_loop_reductions`` post-pass rewrites
            # into a two-pass (accumulate across lanes -> combine across
            # ``threads`` -> consume) lane structure.
            return self._lane_loop_reduction_expr(
                state,
                input_name,
                reduction_type,
                dim,
                fake_input,
                acc_dtype,
                default,
                threads,
            )
        return None

    def _lane_loop_group_params(
        self,
    ) -> tuple[int, int, int, str] | None:
        """Return ``(pre, group_span, group_count, lane_expr)`` for a tile block
        that is reduced over its inner (tiled) dim AND carries a runtime lane
        loop, or ``None`` when no de-interleaving is required.

        When the reduced block is mapped to a thread axis ABOVE a sibling tile
        axis (e.g. ``hl.tile([o, d])`` where ``d`` is reduced, ``d`` on
        ``thread_idx[1]`` and ``o`` on ``thread_idx[0]``), the threads that
        share a row are strided by the sibling axis extent (stride 32 here), so
        the reduce group is spread across warps. A plain
        ``cute.arch.warp_reduction_*`` would fold together CONSECUTIVE lanes
        (different rows). Compute the grouped/strided parameters that the
        cross-warp ``_cute_grouped_reduce_shared_two_stage`` helper needs:

        * ``pre`` — product of live thread extents on axes *below* the reduce
          axis (the sibling rows that must stay distinct);
        * ``group_span`` — ``pre`` times the reduce-axis extent (the lanes that
          form one reduction);
        * ``group_count`` — the number of independent groups in the CTA;
        * ``lane_expr`` — the linear thread index across all live thread axes.

        Returns ``None`` (so the caller keeps the plain warp-reduce / no-op
        finalize) for a block that holds no live thread, whose lane loop
        walks all of it, and for contiguous groups (``pre == 1``) fitting one
        warp.
        Strided groups use a single-warp grouped reduce when
        ``group_span <= 32``. Wider groups, including contiguous ones, use
        the two-stage shared reduce when ``group_span`` is a multiple of 32;
        groups straddling a warp boundary without that alignment are rejected.
        """
        strategy = self.strategy
        env = CompileEnvironment.current()
        backend = env.backend
        if strategy._reduction_thread_count() <= 1:
            # The block holds no live thread: each thread's lane loop walks
            # all of it, so the lane accumulator is the whole reduction.  An
            # axis found for it below belongs to another block (the alias
            # lookup matches any block whose literal block size equals this
            # block's extent), and a combine over that axis would fold the
            # other block's elements or replicas into the result.  The
            # strided path returns early for a block without threads alike.
            return None
        block_axes, axis_sizes = self._active_thread_layout()
        reduce_axis = block_axes.get(strategy.block_index)
        if reduce_axis is None:
            reduce_axis = self._aliased_active_thread_axis(block_axes)
        if reduce_axis is None:
            return None
        # Under an ``hl.barrier()`` launch another phase may run more lanes on
        # the sibling axes than this phase's loops; the finalize must stride
        # by the shared launch, and the launcher checks the assumed layout.
        _widen_lane_layout_for_barrier_phases(
            strategy._codegen,
            axis_sizes,
            subject=f"lane-loop reduction over tile block {strategy.block_index}",
        )
        # Live thread extents per axis (sibling axes included) so the linear
        # lane index strides are computed correctly.
        logical_axis_sizes = {
            axis: size for axis, size in axis_sizes.items() if size > 1
        }
        if reduce_axis not in logical_axis_sizes:
            return None
        # Earlier full-slice reductions can own physical axes absent from
        # the active tile mapping. Their lanes still stride this reduction.
        for axis, size in enumerate(strategy._planned_thread_dims()):
            if size > 1:
                logical_axis_sizes.setdefault(axis, size)
        pre = 1
        for axis in range(reduce_axis):
            pre *= logical_axis_sizes.get(axis, 1)
        reduce_extent = logical_axis_sizes[reduce_axis]
        if pre <= 1 and reduce_extent <= 32:
            # The reduce axis is already at the bottom of the linear lane
            # index and fits one warp: consecutive warp lanes belong to the
            # reduction, so the plain warp reduce is correct.  A wider
            # bottom-axis group (> 32 threads) still needs the cross-warp
            # shared reduce below: a warp shuffle cannot span warps.
            return None
        group_span = pre * reduce_extent
        num_threads = 1
        for size in logical_axis_sizes.values():
            num_threads *= size
        lane_expr = backend.thread_linear_index_expr(logical_axis_sizes)
        if (
            (group_span > 32 and group_span % 32 != 0)
            or num_threads % group_span != 0
            or lane_expr is None
        ):
            # A reduce group that straddles a warp boundary (or an uneven
            # group tiling of the CTA) cannot be de-interleaved by either the
            # single-warp grouped reduce or the two-stage shared reduce.
            raise exc.BackendUnsupported(
                "cute",
                "lane-loop reduction group is interleaved with a sibling thread "
                f"axis but is not warp-aligned (pre={pre}, span={group_span}, "
                f"threads={num_threads})",
            )
        return pre, group_span, num_threads // group_span, lane_expr

    def _active_thread_layout(self) -> tuple[dict[int, int], dict[int, int]]:
        strategy = self.strategy
        axis_sizes: dict[int, int] = {}
        block_axes: dict[int, int] = {}
        seen: set[int] = set()
        for loops in strategy._codegen.active_device_loops.values():
            for loop_state in loops:
                if not isinstance(loop_state, (DeviceLoopState, DeviceGridState)):
                    continue
                key = id(loop_state)
                if key in seen:
                    continue
                seen.add(key)
                for axis, size in loop_state.thread_axis_sizes.items():
                    axis_sizes[axis] = max(axis_sizes.get(axis, 1), size)
                block_axes.update(loop_state.block_thread_axes)
        current_grid = strategy._codegen.current_grid_state
        if current_grid is not None:
            for axis, size in current_grid.thread_axis_sizes.items():
                axis_sizes[axis] = max(axis_sizes.get(axis, 1), size)
            block_axes.update(current_grid.block_thread_axes)
        # Full-slice axes need not be in the active loop nest. Their threads
        # still determine the stride between rows of a tiled reduction.
        for other in strategy.fn.tile_strategy.strategies:
            if isinstance(
                other, (PersistentReductionStrategy, LoopedReductionStrategy)
            ):
                count = other._reduction_thread_count()
                axis = strategy.fn.tile_strategy.thread_axis_for_strategy(other)
                if count > 1 and axis is not None:
                    block_axes[other.block_index] = axis
                    axis_sizes[axis] = max(axis_sizes.get(axis, 1), count)
        return block_axes, axis_sizes

    def _aliased_active_thread_axis(self, block_axes: dict[int, int]) -> int | None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        target_block = strategy.block_index
        for candidate_block_id, axis in block_axes.items():
            if candidate_block_id == target_block:
                return axis
            source = env.block_sizes[candidate_block_id].block_size_source
            value = getattr(source, "value", None)
            if isinstance(value, torch.SymInt):
                if env.get_block_id(value) == target_block:
                    return axis
            elif isinstance(value, int):
                target_size = env.block_sizes[target_block].size
                if isinstance(target_size, (int, torch.SymInt)) and env.known_equal(
                    target_size, value
                ):
                    return axis
        return None

    def _aliased_strategy_block_id(self) -> int | None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        target_block = strategy.block_index
        for other in strategy.fn.tile_strategy.strategies:
            for candidate_block_id in other.block_ids:
                if candidate_block_id == target_block:
                    return candidate_block_id
                source = env.block_sizes[candidate_block_id].block_size_source
                value = getattr(source, "value", None)
                if isinstance(value, torch.SymInt):
                    if env.get_block_id(value) == target_block:
                        return candidate_block_id
                elif isinstance(value, int):
                    target_size = env.block_sizes[target_block].size
                    if isinstance(target_size, (int, torch.SymInt)) and env.known_equal(
                        target_size, value
                    ):
                        return candidate_block_id
        return None

    def _launch_thread_axis_extent(self, axis: int, extent: int) -> int:
        """``extent`` widened to the launch's thread count along ``axis``.

        Sibling loop paths reuse a CUDA axis and the launch takes the widest
        of them, so a narrower sibling (a 16-row ``hl.tile`` beside a
        32-thread K loop) runs with surplus threads: their tile mask fails,
        so they hold the reduction's identity, but they execute every
        collective of the body.  A cross-thread combine over the axis has to
        span them.  A group sized to the strategy's own extent leaves the
        surplus threads reducing among themselves, so a value every thread of
        the row is meant to hold -- a per-column sum multiplied back into the
        row and stored by all of them -- differs between the real and the
        surplus writers of one address, and the shared-memory combines index
        slots past their allocation.  ``_normalize_shared_tile_thread_extents``
        widens SIMT tile strategies to the launch ahead of codegen, but not in
        a kernel with a matmul, whose layouts keep their own thread contracts.
        """
        strategy = self.strategy
        return max(extent, strategy._codegen.launch_thread_axis_sizes().get(axis, 1))

    def emit_strided_thread_reduction(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        default_value: float | bool,
        acc_dtype: torch.dtype,
    ) -> str | None:
        strategy = self.strategy
        env = CompileEnvironment.current()
        backend = env.backend
        current_grid = strategy._codegen.current_grid_state
        allow_lane_axis_fallback = (
            current_grid is not None and current_grid.has_lane_loops()
        )
        normalized_dim = dim if dim >= 0 else fake_input.ndim + dim

        def debug(*parts: object) -> None:
            return None

        def block_thread_extent_hint(block_id: int) -> int | None:
            extent = strategy.fn.tile_strategy.thread_extent_for_block_id(block_id)
            if extent is not None:
                return extent
            configured_threads = env.config_spec.num_threads.config_get(
                strategy.fn.config.num_threads, block_id, 0
            )
            if configured_threads > 0:
                return configured_threads
            configured_block_size = strategy.fn.resolved_block_size(block_id)
            return (
                configured_block_size
                if isinstance(configured_block_size, int)
                else None
            )

        def active_loop_states() -> list[DeviceLoopState | DeviceGridState]:
            loop_states: list[DeviceLoopState | DeviceGridState] = []
            seen: set[int] = set()
            for loops in strategy._codegen.active_device_loops.values():
                for loop_state in loops:
                    if not isinstance(loop_state, (DeviceLoopState, DeviceGridState)):
                        continue
                    key = id(loop_state)
                    if key in seen:
                        continue
                    seen.add(key)
                    loop_states.append(loop_state)
            return loop_states

        loop_states = active_loop_states()
        info_by_block: dict[int, LoopDimInfo] = {}
        if isinstance(current_grid, DeviceGridState):
            info_by_block.update(current_grid.block_id_to_info)
        for loop_state in loop_states:
            for block_id, info in loop_state.block_id_to_info.items():
                info_by_block.setdefault(block_id, info)
        planned_dims = strategy._planned_thread_dims()
        active_thread_blocks: list[tuple[int, int, int, LoopDimInfo]] = []
        seen_thread_blocks: set[int] = set()
        active_block_axes, active_axis_sizes = self._active_thread_layout()
        active_block_ids = set(info_by_block) | set(active_block_axes)
        for block_id in active_block_ids:
            if block_id in seen_thread_blocks:
                continue
            axis = active_block_axes.get(block_id)
            if axis is None:
                continue
            live_extent = active_axis_sizes.get(axis, 1)
            if live_extent <= 1:
                continue
            extent = block_thread_extent_hint(block_id)
            if extent is None:
                extent = live_extent
            else:
                extent = min(extent, live_extent)
            if extent <= 1:
                continue
            if extent > live_extent:
                continue
            info = info_by_block.get(block_id)
            if info is None:
                size = env.block_sizes[block_id].size
                if not isinstance(size, (int, torch.SymInt)):
                    size = extent
                end_expr = _to_sympy(size)
                info = LoopDimInfo(
                    end_var_name=state.sympy_expr(end_expr),
                    end_expr=end_expr,
                )
            active_thread_blocks.append((block_id, axis, extent, info))
            seen_thread_blocks.add(block_id)
        active_thread_blocks.sort(key=operator.itemgetter(1, 0))
        active_block_axes = {
            block_id: axis for block_id, axis, _, _ in active_thread_blocks
        }
        active_axis_sizes: dict[int, int] = {}
        for _, axis, extent, _ in active_thread_blocks:
            active_axis_sizes[axis] = max(active_axis_sizes.get(axis, 1), extent)

        def resolve_tensor_dim_mapping() -> dict[int, tuple[int, int, int]]:
            mapping: dict[int, tuple[int, int, int]] = {}
            used_block_ids: set[int] = set()
            used_axes: set[int] = set()
            # The thread axis of the reduced dim's own block is the axis the
            # combine has to run over, so no other dim takes it: not by an
            # extent match, the lane-axis fallback or the last resort below.
            # A dim that took it pushed the reduced dim onto another axis of
            # its extent, such as an output word axis whose threads are
            # replicas of one another, and the combine summed those.
            reduced_axis: int | None = None
            reduced_block_id: int | None = None
            if 0 <= normalized_dim < fake_input.ndim:
                # The literal 64 of ``t.view(parts, 64, tile_n)`` can also be
                # the length of the loop over the columns.
                reduced_block_id = (
                    strategy.block_index
                    if strategy.block_index in active_block_axes
                    else env.resolve_block_id(fake_input.size(normalized_dim))
                )
                if reduced_block_id is not None:
                    reduced_axis = active_block_axes.get(reduced_block_id)
            for dim_idx in range(fake_input.ndim):
                withheld: set[int] = (
                    set()
                    if dim_idx == normalized_dim or reduced_axis is None
                    else {reduced_axis}
                )
                taken_axes = used_axes | withheld
                dim_size = fake_input.size(dim_idx)
                candidates: dict[tuple[int, int, int], int] = {}
                block_id = (
                    reduced_block_id
                    if dim_idx == normalized_dim
                    else env.resolve_block_id(dim_size)
                )
                if block_id is not None and block_id in active_block_axes:
                    axis = active_block_axes[block_id]
                    extent = block_thread_extent_hint(block_id)
                    if extent is not None:
                        candidates[(block_id, axis, extent)] = 0
                for candidate_block_id, axis, extent, info in active_thread_blocks:
                    matches_end = isinstance(
                        dim_size, (int, torch.SymInt)
                    ) and info.is_end_matching(dim_size)
                    matches_thread_extent = isinstance(
                        dim_size, (int, torch.SymInt)
                    ) and env.known_equal(dim_size, extent)
                    candidate_source = getattr(
                        env.block_sizes[candidate_block_id].block_size_source,
                        "value",
                        None,
                    )
                    matches_source_value = (
                        isinstance(dim_size, torch.SymInt)
                        and isinstance(candidate_source, torch.SymInt)
                        and candidate_source._sympy_() == dim_size._sympy_()
                    )
                    if (
                        not matches_end
                        and not matches_thread_extent
                        and not matches_source_value
                    ):
                        continue
                    priority = 3
                    if matches_source_value:
                        priority = 1
                    elif matches_end:
                        priority = 2
                    candidate = (
                        candidate_block_id,
                        axis,
                        extent,
                    )
                    previous = candidates.get(candidate)
                    if previous is None or priority < previous:
                        candidates[candidate] = priority
                chosen: tuple[int, int, int] | None = None
                ordered_candidates = sorted(
                    candidates.items(),
                    key=lambda item: (item[1], item[0][1], item[0][0]),
                )
                for candidate, _priority in ordered_candidates:
                    block_id, axis, _ = candidate
                    if block_id in used_block_ids or axis in taken_axes:
                        continue
                    chosen = candidate
                    break
                if (
                    chosen is None
                    and allow_lane_axis_fallback
                    and dim_idx != normalized_dim
                ):
                    for candidate_block_id, axis, extent, _info in sorted(
                        active_thread_blocks, key=operator.itemgetter(1, 0)
                    ):
                        if candidate_block_id in used_block_ids or axis in taken_axes:
                            continue
                        chosen = (candidate_block_id, axis, extent)
                        break
                if chosen is None:
                    chosen = next(
                        (
                            candidate
                            for candidate, _priority in ordered_candidates
                            if candidate[1] not in withheld
                        ),
                        None,
                    )
                if chosen is None:
                    continue
                mapping[dim_idx] = chosen
                used_block_ids.add(chosen[0])
                used_axes.add(chosen[1])
            return mapping

        packed = packed_grid_block(env.config_spec, strategy.fn.config)
        packed_block = None if packed is None else packed[0]
        if strategy.block_index == packed_block:
            # The one-element grid axis whose tiles ``cute_tiles_per_block``
            # packs onto threads, one tile each: the block's thread extent is
            # the pack count, but its threads hold other tiles, and each holds
            # its own tile's one element, the whole reduction.  The element
            # passes through here; the direct warp reduction that
            # ``codegen_reduction`` falls back to would combine the tiles too.
            debug("pass a packed tile's element through", strategy.block_index)
            if backend.is_indexed_reduction(reduction_type):
                return backend.cast_expr(
                    strategy.argreduce_position_var(), backend.dtype_str(torch.int64)
                )
            return input_name
        if strategy._reduction_block_is_serial():
            debug("skip serial", strategy.block_index)
            return None
        if state.fx_node is not None:
            for arg in state.fx_node.args:
                if not isinstance(arg, torch.fx.Node):
                    continue
                target_name = getattr(arg.target, "__name__", "")
                if any(
                    name in target_name
                    for name in ("sum", "prod", "mean", "amax", "amin")
                ):
                    debug("skip nested reduction arg", target_name)
                    return None
        if strategy._reduction_block_has_lane_loops():
            # Lane loops serialize part of the logical tile in Python rather
            # than mapping it to actual threads. Thread-reduction fast paths
            # assume every participating axis is backed by a live thread, so
            # they are invalid under active lane loops.
            debug("skip lane loops")
            return None
        if strategy._reduction_thread_count() <= 1 and any(
            strategy.block_index in other.block_ids
            for other in strategy.fn.tile_strategy.strategies
        ):
            # A tile lays the reduced block out with no more than one live
            # thread: a block of one (blocks walked by a lane loop or a serial
            # loop return above).  Each thread holds its one element, and
            # there is nothing to combine.  An axis found for the block
            # belongs to another block: the lookups below match any block
            # whose literal block size equals this block's extent (an active
            # sibling tile, or a block of the strategies), and a combine over
            # that block's axis folds its elements or replicas into the
            # result.
            debug("skip reduced block without threads", strategy.block_index)
            return None

        tensor_dim_mapping = resolve_tensor_dim_mapping()
        mapped_block_ids = {block_id for block_id, _, _ in tensor_dim_mapping.values()}
        logical_axes = {
            axis for _, axis, _ in tensor_dim_mapping.values() if axis is not None
        }
        reduce_axis: int | None = None
        reduce_thread_extent: int | None = None
        if 0 <= normalized_dim < fake_input.ndim:
            mapping = tensor_dim_mapping.get(normalized_dim)
            if mapping is not None:
                _, reduce_axis, reduce_thread_extent = mapping

        block_axes = dict(active_block_axes)
        axis_sizes = dict(active_axis_sizes)
        if reduce_axis is not None and reduce_thread_extent is not None:
            axis_sizes[reduce_axis] = max(
                axis_sizes.get(reduce_axis, 1), reduce_thread_extent
            )
            if 0 <= reduce_axis < len(strategy._codegen.max_thread_block_dims):
                strategy._codegen.max_thread_block_dims[reduce_axis] = max(
                    strategy._codegen.max_thread_block_dims[reduce_axis],
                    reduce_thread_extent,
                )
        if reduce_axis is None:
            reduce_axis = self._aliased_active_thread_axis(block_axes)
        if reduce_axis is None:
            aliased_block_id = self._aliased_strategy_block_id()
            # Only treat the reduce dim as a strided thread reduction when the
            # aliased block is actually backed by a *live* thread axis. A block
            # with ``block_size == 1`` (a grid/serial dim such as a size-1
            # contributor axis) reports no live thread extent; its
            # ``_thread_axis_map`` entry still records a phantom local axis that
            # collides with an unrelated sibling block's real thread axis (e.g.
            # the M tile on CuTe). Using that phantom axis would fold the
            # reduction across the sibling's tile instead of squeezing the
            # size-1 dim, so bail to the loop-carried / passthrough path.
            if (
                aliased_block_id is not None
                and strategy.fn.tile_strategy.thread_extent_for_block_id(
                    aliased_block_id
                )
                is None
            ):
                aliased_block_id = None
            if aliased_block_id is not None:
                reduce_axis = strategy.fn.tile_strategy.thread_axis_for_block_id(
                    aliased_block_id
                )
                reduce_thread_extent = block_thread_extent_hint(aliased_block_id)
                if reduce_axis is not None and reduce_thread_extent is not None:
                    if (
                        reduce_axis >= len(planned_dims)
                        or planned_dims[reduce_axis] <= 1
                        or reduce_thread_extent > planned_dims[reduce_axis]
                    ):
                        reduce_axis = None
                        reduce_thread_extent = None
                    else:
                        axis_sizes[reduce_axis] = max(
                            axis_sizes.get(reduce_axis, 1), reduce_thread_extent
                        )
                        if (
                            0
                            <= reduce_axis
                            < len(strategy._codegen.max_thread_block_dims)
                        ):
                            strategy._codegen.max_thread_block_dims[reduce_axis] = max(
                                strategy._codegen.max_thread_block_dims[reduce_axis],
                                reduce_thread_extent,
                            )
        if reduce_axis is None:
            block_strategy = strategy.fn.tile_strategy.block_id_to_strategy.get(
                (strategy.block_index,)
            )
            # A block_strategy's starting axis belongs to its first block that
            # holds threads.  A block of one holds none (its
            # ``_thread_axis_map`` entry is the next block's axis), so a
            # reduction over it has nothing to combine across: taking the
            # axis would fold the sibling block's tile instead of passing
            # the single element through.  A single-thread reduction block
            # reports an extent of 1 but claims no axis either
            # (``_claims_thread_axis``): the axis the dispatcher parks it on
            # may be a wider tile's, so it must not be reduced across.
            if (
                block_strategy is not None
                and block_strategy.thread_axes_used() > 0
                and strategy.fn.tile_strategy.thread_extent_for_block_id(
                    strategy.block_index
                )
                is not None
            ):
                reduce_axis = strategy.fn.tile_strategy.thread_axis_for_strategy(
                    block_strategy
                )
            if reduce_axis is not None:
                hint = backend.reduction_threads_hint(
                    strategy.block_size_var(strategy.block_index)
                )
                if (
                    hint is not None
                    and reduce_axis < len(planned_dims)
                    and planned_dims[reduce_axis] > 1
                    and hint <= planned_dims[reduce_axis]
                ):
                    axis_sizes[reduce_axis] = max(axis_sizes.get(reduce_axis, 1), hint)
                else:
                    reduce_axis = None
        if reduce_axis is None:
            debug("skip no reduce axis", tuple(fake_input.size()), dim)
            return None
        logical_axes.add(reduce_axis)
        logical_axis_sizes: dict[int, int] = {}
        # A grid axis packed several tiles per CTA (``cute_tiles_per_block``)
        # lives above the reduce axis as independent sub-groups: it must count
        # toward the group count and the linear lane, or the sub-groups would
        # share the helper's shared-memory slots.
        for block_id, axis, extent, _info in active_thread_blocks:
            if (
                block_id in mapped_block_ids
                or block_id >= strategy.block_index
                or axis < reduce_axis
                or block_id == packed_block
            ):
                # Even a broadcast input (for example a rank-one validity
                # count) is executed by the physical row threads below this
                # axis. Omitting their stride makes a consecutive-lane warp
                # reduction combine different rows instead of this axis.
                logical_axis_sizes[axis] = max(
                    logical_axis_sizes.get(axis, 1),
                    extent,
                )
        if reduce_axis not in logical_axis_sizes and 0 <= reduce_axis < len(
            strategy._codegen.max_thread_block_dims
        ):
            reduce_size = axis_sizes.get(reduce_axis, 1)
            if reduce_thread_extent is None:
                reduce_size = max(
                    reduce_size,
                    strategy._codegen.max_thread_block_dims[reduce_axis],
                )
            logical_axis_sizes[reduce_axis] = reduce_size
        if not logical_axis_sizes:
            debug("skip no logical axis sizes", tuple(fake_input.size()), dim)
            return None
        for axis, size in logical_axis_sizes.items():
            if 0 <= axis < len(strategy._codegen.max_thread_block_dims):
                strategy._codegen.max_thread_block_dims[axis] = max(
                    strategy._codegen.max_thread_block_dims[axis], size
                )
        if reduce_thread_extent is None and 0 <= reduce_axis < len(
            strategy._codegen.max_thread_block_dims
        ):
            logical_axis_sizes[reduce_axis] = max(
                logical_axis_sizes.get(reduce_axis, 1),
                strategy._codegen.max_thread_block_dims[reduce_axis],
            )

        # Earlier full-slice reductions can own physical axes absent from
        # the active tile mapping. Their lanes still stride this reduction.
        for axis, size in enumerate(strategy._planned_thread_dims()):
            if size > 1:
                logical_axis_sizes.setdefault(axis, size)

        # So do those of an ``hl.arange`` ahead of here, on an axis below the reduced one.
        # A sum within a warp does not meet those above it.  In shared memory their threads
        # get places of their own if they hold other values, which the finished kernel shows
        # (``size_shared_reductions``).  But without phases the launch must not have more
        # groups than the sum counts here (``_reject_launch_unfit_for_shared_reductions``).
        ranges = cute_codegen_state(strategy._codegen).synthetic_arange_axis_sizes
        in_phases = len(HostFunction.current().device_ir.phases) > 1
        below = {axis: size for axis, size in ranges.items() if axis < reduce_axis}
        span = math.prod(
            size
            for axis, size in {**below, **logical_axis_sizes}.items()
            if axis <= reduce_axis
        )
        only_below = in_phases or fits_a_warp_butterfly(span)
        for axis, size in (below if only_below else ranges).items():
            if size > 1:
                logical_axis_sizes.setdefault(axis, size)

        # Every axis the tile is distributed over spans the launch's threads
        # along it: the surplus threads of a sibling narrower than the launch
        # execute this combine holding the identity, and the lane expression
        # has to follow the physical layout (``_launch_thread_axis_extent``).
        # An axis of extent 1 is not distributed: every thread holds the same
        # element there, so the launch's threads along it are not combined.
        strategy_axis_sizes = dict(logical_axis_sizes)
        for axis, size in strategy_axis_sizes.items():
            if size > 1:
                logical_axis_sizes[axis] = self._launch_thread_axis_extent(axis, size)
        surplus_threads = logical_axis_sizes != strategy_axis_sizes

        pre = 1
        for axis in range(reduce_axis):
            pre *= logical_axis_sizes.get(axis, 1)
        reduce_extent = logical_axis_sizes.get(reduce_axis, 1)
        group_span = pre * reduce_extent
        # Any other group is combined in shared memory, by the tree that takes any span.
        warp_group = fits_a_warp_butterfly(group_span)
        lane_expr = backend.thread_linear_index_expr(logical_axis_sizes)
        if lane_expr is None:
            debug("skip no lane expr", tuple(fake_input.size()), dim)
            return None

        # Inductor's scalar input has already applied reduction promotion (for
        # example Int32 sum -> Int64). Shared selections and storage must use
        # that same type, including when only the broadcast count is reduced.
        dtype = _dtype_str(acc_dtype)
        identity_expr = backend.cast_expr(constant_repr(default_value), dtype)
        input_expr = (
            input_name
            if acc_dtype == fake_input.dtype
            else backend.cast_expr(input_name, dtype)
        )
        num_threads = 1
        for size in logical_axis_sizes.values():
            num_threads *= size
        tensor_thread_axes: set[int] = set()
        tensor_thread_footprint = 1
        for _block_id, axis, extent in tensor_dim_mapping.values():
            if axis is None or extent is None or axis in tensor_thread_axes:
                continue
            tensor_thread_axes.add(axis)
            tensor_thread_footprint *= extent
        if (
            reduce_axis is not None
            and reduce_thread_extent is not None
            and reduce_axis not in tensor_thread_axes
        ):
            tensor_thread_axes.add(reduce_axis)
            tensor_thread_footprint *= reduce_thread_extent
        actual_threads = 1
        planned_dims = strategy.fn.tile_strategy.thread_block_dims()
        for axis, (recorded, planned) in enumerate(
            zip(strategy._codegen.max_thread_block_dims, planned_dims, strict=True)
        ):
            if axis not in logical_axis_sizes:
                continue
            size = max(recorded, planned)
            actual_threads *= max(size, 1)
        if num_threads > actual_threads:
            # Some logical axes are being serialized (for example via lane loops)
            # rather than mapped to actual threads. The strided thread-reduction
            # path assumes every participating lane is backed by a live thread, so
            # using it here would read unwritten SMEM partials.
            debug(
                "skip actual threads",
                tuple(fake_input.size()),
                dim,
                num_threads,
                actual_threads,
                logical_axis_sizes,
            )
            return None
        # Skip to the direct ``cute.arch.warp_reduction_*`` path when the
        # entire CTA is one warp group (num_threads == group_span, a power of
        # two within a warp): the standard ``call_reduction_function`` can
        # emit a one-shot warp_reduction with ``threads_in_group=group_span``.
        #
        # When ``num_threads > group_span`` (e.g. warp-per-row layouts
        # with multiple warps per CTA, each owning one row), keep the
        # ``_cute_grouped_reduce_warp`` path at the bottom — it picks
        # the right per-warp reduce even when other thread axes coexist
        # within the CTA.  The "skip" shortcut would route through
        # ``_needs_loop_carried_accumulator``, which returns True when
        # the reduction block is no longer in ``active_device_loops``
        # (e.g. ``cute_dynamic_row_sum``'s ``acc.sum(-1)`` after the
        # inner ``hl.tile`` exits) and would silently drop the reduce.
        # Under surplus threads the direct path would size its group by the
        # block's own extent, so the strided form is kept.  The same drop
        # happens with one warp per CTA when the block's loop has exited
        # (one row per CTA on 32 column threads: ``acc.mean(dim=1)`` after
        # the loop became each thread's own column), so the shortcut is
        # only taken by a block with a live thread axis.  Nor is it taken
        # under a ``cute_cluster_n`` split of the block's lane loop: the
        # direct warp reduce would combine only the CTA's own slice, so the
        # split goes on to the refusal below (the cluster exchange needs a
        # cross-warp group).
        if (
            pre <= 1
            and warp_group
            and num_threads == group_span
            and not surplus_threads
            and strategy._reduction_block_has_live_thread_axis()
            and self._lane_reduce_cluster_n(state) == 1
        ):
            debug(
                "skip small direct",
                tuple(fake_input.size()),
                dim,
                "block",
                strategy.block_index,
                "reduce_axis",
                reduce_axis,
                "pre",
                pre,
                "group_span",
                group_span,
                "mapping",
                tensor_dim_mapping,
                "active_thread_blocks",
                active_thread_blocks,
                "logical_axis_sizes",
                logical_axis_sizes,
            )
            return None
        debug(
            "use strided",
            tuple(fake_input.size()),
            dim,
            "block",
            strategy.block_index,
            "reduce_axis",
            reduce_axis,
            "pre",
            pre,
            "group_span",
            group_span,
            "mapping",
            tensor_dim_mapping,
            "active_thread_blocks",
            active_thread_blocks,
            "logical_axis_sizes",
            logical_axis_sizes,
        )
        if not warp_group:
            assert num_threads % group_span == 0, (
                f"num_threads ({num_threads}) must be divisible by "
                f"group_span ({group_span})"
            )
            group_count = num_threads // group_span
            lane_var = strategy.fn.new_var("strided_lane", dce=True)
            lane_in_group_var = strategy.fn.new_var("strided_lane_in_group", dce=True)
            lane_mod_pre_var = strategy.fn.new_var("strided_lane_mod_pre", dce=True)
            state.add_statement(f"{lane_var} = {lane_expr}")
            state.add_statement(f"{lane_in_group_var} = ({lane_var}) % {group_span}")
            state.add_statement(f"{lane_mod_pre_var} = ({lane_in_group_var}) % {pre}")
        elif self._lane_reduce_cluster_n(state) > 1:
            raise exc.BackendUnsupported(
                "cute",
                "cute_cluster_n > 1 requires a cross-warp reduce group; "
                "this config reduces within single warps",
            )

        def grouped_reduce(
            value: str, combine: str, identity: str, value_dtype: torch.dtype
        ) -> str:
            if warp_group:
                call = ReduceCall(
                    scope=ReduceScope.WARP,
                    op=combine,
                    input=value,
                    identity=identity,
                    lane_expr=lane_expr,
                    pre=pre,
                    group_span=group_span,
                ).render()
                self.record_lane_fold_site(call)
                return call
            smem_budget_bytes = thread_budget.shared_memory_budget_bytes()
            if group_span % 32 == 0:
                cluster_n = self._lane_reduce_cluster_n(state)
                if cluster_n > 1 and (pre != 1 or group_count != 1):
                    # The cluster split covers the whole CTA; an
                    # interleaved / multi-group reduce cannot combine
                    # across the cluster and would silently drop the
                    # peer CTAs' contributions.
                    raise exc.BackendUnsupported(
                        "cute",
                        "cute_cluster_n > 1 requires a whole-CTA reduce "
                        "group (pre == 1 and group_count == 1)",
                    )
                if cluster_n > 1:
                    # _cute_cluster_reduce_smem_vars allocates one slot
                    # per warp per CTA and an Int64 barrier.
                    required = (
                        _cute_reduction_smem_bytes(
                            _cluster_receive_slots(group_span, cluster_n), value_dtype
                        )
                        + 8
                    )
                else:
                    slots = shared_two_stage_elements(pre, group_span, group_count)
                    required = _cute_reduction_smem_bytes(slots, value_dtype)
                if required > smem_budget_bytes:
                    raise exc.BackendUnsupported(
                        "cute", "strided reduction exceeds the shared-memory budget"
                    )
                return self._strided_thread_reduction_expr_shared_two_stage(
                    state=state,
                    input_name=value,
                    reduction_type=combine,
                    acc_dtype=value_dtype,
                    identity_expr=identity,
                    lane_var=lane_var,
                    lane_in_group_var=lane_in_group_var,
                    lane_mod_pre_var=lane_mod_pre_var,
                    pre=pre,
                    group_span=group_span,
                    group_count=group_count,
                )
            if (
                _cute_reduction_smem_bytes(num_threads + group_count * pre, value_dtype)
                > smem_budget_bytes
            ):
                raise exc.BackendUnsupported(
                    "cute", "strided reduction exceeds the shared-memory budget"
                )
            if self._lane_reduce_cluster_n(state) > 1:
                raise exc.BackendUnsupported(
                    "cute",
                    "cute_cluster_n > 1 is not supported with the "
                    "shared-tree reduction layout",
                )
            return self._strided_thread_reduction_expr_shared_tree(
                state=state,
                input_name=value,
                reduction_type=combine,
                fake_input=fake_input,
                identity_expr=identity,
                lane_var=lane_var,
                lane_in_group_var=lane_in_group_var,
                lane_mod_pre_var=lane_mod_pre_var,
                pre=pre,
                group_span=group_span,
                num_threads=num_threads,
                group_count=group_count,
            )

        if not backend.is_indexed_reduction(reduction_type):
            return grouped_reduce(input_expr, reduction_type, identity_expr, acc_dtype)
        # argmin/argmax: the winning value, then the lowest index holding it,
        # as the persistent block_strategy's grouped combine does.
        value_var = strategy.fn.new_var("strided_reduce_value", dce=True)
        state.add_statement(
            f"{value_var} = "
            + grouped_reduce(
                input_expr,
                "min" if reduction_type == "argmin" else "max",
                identity_expr,
                acc_dtype,
            )
        )
        index_dtype = backend.tile_index_dtype(env.index_dtype)
        index_dtype_str = backend.index_type_str(index_dtype)
        max_index = backend.cast_expr(
            repr(torch.iinfo(index_dtype).max), index_dtype_str
        )
        index = strategy.broadcast_str(
            strategy.argreduce_position_var(), fake_input, dim
        )
        candidate = argreduce_candidate_expr(index, input_expr, value_var, max_index)
        return backend.cast_expr(
            grouped_reduce(candidate, "min", max_index, index_dtype),
            backend.dtype_str(torch.int64),
        )

    def _lane_loop_marker_expr(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        acc_dtype: torch.dtype,
        default: float | bool,
        threads: int,
        *,
        strided_restore: bool = False,
        index_candidates: bool = False,
    ) -> str:
        """Emit the two-pass lane-reduction marker for a lane-looped block.

        The ``split_lane_loop_reductions`` post-pass rewrites the marker into
        accumulate-across-lanes -> combine-across-``threads`` -> consume.  When
        the reduced tile dim sits ABOVE a sibling tile axis on the linear
        thread index, the grouped/strided params are attached so the finalize
        de-interleaves the sibling rows (single-warp grouped reduce or the
        cross-warp two-stage shared reduction) instead of folding consecutive
        lanes that belong to different rows.
        """
        strategy = self.strategy
        env = CompileEnvironment.current()
        identity_expr = env.backend.cast_expr(
            constant_repr(default), _dtype_str(acc_dtype)
        )
        reduce_axis = strategy.fn.tile_strategy.thread_axis_for_block_id(
            strategy.block_index
        )
        if (
            threads > 1
            and reduce_axis is not None
            and self._launch_thread_axis_extent(reduce_axis, threads) != threads
        ):
            # The surplus threads of the launch walk this lane loop too; with
            # a strided lane layout their elements alias the real threads'
            # and a group spanning them would count those twice, while a
            # group of the block's own threads leaves them a partial every
            # owner-guarded consume store would race with.
            raise exc.BackendUnsupported(
                "cute",
                "lane-looped reduction over a tile axis narrower than the "
                f"launch (threads={threads}, launch="
                f"{self._launch_thread_axis_extent(reduce_axis, threads)})",
            )
        group_params = self._lane_loop_group_params()
        # The finalize combines a group of at most 32 lanes with a warp's
        # butterfly, whose shuffles at offsets ``span // 2``, ..., 1 pair the
        # aligned groups of ``span`` lanes only when that is a power of two
        # (a literal block size of 3 gives other counts), and it has no
        # shared-memory form that takes any span.
        span = threads if group_params is None else group_params[1]
        if 1 < span <= 32 and span & (span - 1):
            raise exc.BackendUnsupported(
                "cute",
                f"lane-loop reduction over a group of {span} lanes, which a "
                "warp's butterfly cannot combine",
            )
        owner_lane = self._lane_reduce_owner(state)
        cluster_n = self._lane_reduce_cluster_n(state)
        if cluster_n > 1 and group_params is None:
            raise exc.BackendUnsupported(
                "cute",
                "cute_cluster_n > 1 requires the cross-warp grouped reduce path",
            )
        if group_params is None:
            self.record_warp_reduction()
            return _lane_reduce_marker_expr(
                input_name,
                reduction_type,
                identity_expr,
                threads,
                owner_lane=owner_lane,
                strided_restore=strided_restore,
                index_candidates=index_candidates,
            )
        group_pre, group_span, group_count, group_lane_expr = group_params
        return _lane_reduce_marker_expr(
            input_name,
            reduction_type,
            identity_expr,
            threads,
            group_pre=group_pre,
            group_span=group_span,
            group_lane_expr=group_lane_expr,
            group_count=group_count,
            group_cluster_n=cluster_n,
            owner_lane=owner_lane,
            strided_restore=strided_restore,
            index_candidates=index_candidates,
        )

    def emit_device_lane_loop_marker(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        acc_dtype: torch.dtype,
        default: float | bool,
    ) -> str | None:
        """Two-pass marker for a block distributed by a ``DeviceLoopState``
        lane loop, or ``None`` when this reduction is not lane-looped.

        Without this, a lane-looped tile reduction whose block also owns a
        live thread axis falls through to the per-element strided thread
        reduction: every synthetic lane then pays a full cross-thread (warp
        shuffle or shared-memory two-stage) combine, e.g. 256 CTA-wide
        shared reductions per row tile instead of one after the lane loop.
        """
        strategy = self.strategy
        if (
            not isinstance(default, (float, int, bool))
            or not strategy._reduction_block_in_device_lane_loop()
            or self._lane_reduce_marker_unsupported(state)
        ):
            return None
        for loops in strategy._codegen.active_device_loops.values():
            for loop_state in loops:
                if (
                    isinstance(loop_state, DeviceLoopState)
                    and strategy.block_index in loop_state.lane_loop_blocks
                    and isinstance(loop_state.strategy, PerThreadNDTileStrategy)
                    and loop_state.strategy.lane_context(strategy.block_index).vec_width
                    != 1
                ):
                    # The marker would sit inside the block's constexpr vector
                    # loop, which the two-pass lane splitter does not fold;
                    # the vector-fold (``hoist_warp_reduce``) and resident
                    # sequence lowerings own that shape.
                    return None
        threads = self._lane_reduce_threads_in_group()
        if threads is None:
            return None
        # The loop body keeps its per-element strided form; when the two-pass
        # split is unsafe the marker is finalized per lane, which is complete
        # for lane-carry consumers, and the shares are totalled over the lanes
        # for any other lane-invariant consumer (``_restore_lane_markers``).
        return self._lane_loop_reduction_expr(
            state,
            input_name,
            reduction_type,
            dim,
            fake_input,
            acc_dtype,
            default,
            threads,
            strided_restore=True,
        )

    def _lane_loop_reduction_expr(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        acc_dtype: torch.dtype,
        default: float | bool,
        threads: int,
        *,
        strided_restore: bool = False,
    ) -> str:
        """The lane-loop marker of a value reduction, or for argmin/argmax
        the winning value across the lanes and then the lowest index holding
        it, as two dependent lane reductions (as the persistent strategy's
        synthetic lanes do)."""
        strategy = self.strategy
        backend = CompileEnvironment.current().backend
        if not backend.is_indexed_reduction(reduction_type):
            return self._lane_loop_marker_expr(
                state,
                input_name,
                reduction_type,
                acc_dtype,
                default,
                threads,
                strided_restore=strided_restore,
            )
        env = CompileEnvironment.current()
        index_dtype = env.backend.tile_index_dtype(env.index_dtype)
        value_var = strategy.fn.new_var("lane_reduce_value", dce=True)
        state.add_statement(
            f"{value_var} = "
            + self._lane_loop_marker_expr(
                state,
                input_name,
                "min" if reduction_type == "argmin" else "max",
                acc_dtype,
                default,
                threads,
                strided_restore=strided_restore,
            )
        )
        max_index = torch.iinfo(index_dtype).max
        index = strategy.broadcast_str(
            strategy.argreduce_position_var(), fake_input, dim
        )
        input_expr = backend.cast_expr(input_name, _dtype_str(acc_dtype))
        # The post-pass slices each marker's input by name, so the candidate
        # stays a plain variable.
        candidate_var = strategy.fn.new_var("lane_reduce_index", dce=True)
        max_index_expr = backend.cast_expr(
            repr(max_index), backend.index_type_str(index_dtype)
        )
        state.add_statement(
            f"{candidate_var} = "
            + argreduce_candidate_expr(index, input_expr, value_var, max_index_expr)
        )
        return backend.cast_expr(
            self._lane_loop_marker_expr(
                state,
                candidate_var,
                "min",
                index_dtype,
                max_index,
                threads,
                strided_restore=strided_restore,
                index_candidates=True,
            ),
            backend.dtype_str(torch.int64),
        )

    def _strided_thread_reduction_expr_shared_two_stage(
        self,
        *,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        acc_dtype: torch.dtype,
        identity_expr: str,
        lane_var: str,
        lane_in_group_var: str,
        lane_mod_pre_var: str,
        pre: int,
        group_span: int,
        group_count: int,
    ) -> str:
        strategy = self.strategy
        cluster_n = self._lane_reduce_cluster_n(state)
        if cluster_n == 1 and defer_collective(
            state,
            block=strategy.block_index,
            operation=reduction_type,
            dtype=acc_dtype,
            identity=identity_expr,
            pre=pre,
            span=group_span,
            groups=group_count,
        ):
            return input_name
        result_var = strategy.fn.new_var("strided_reduce_result", dce=True)
        if cluster_n > 1 and pre == 1 and group_count == 1:
            # The reduced axis is additionally split across the CTAs of a
            # thread-block cluster (``cute_cluster_n``): combine within-CTA
            # warps and across the cluster with one DSM exchange.
            if acc_dtype not in CLUSTER_EXCHANGE_DTYPES:
                # The cluster exchange has a remote store for these types
                # only (see _cute_grouped_reduce_cluster).
                raise exc.BackendUnsupported(
                    "cute",
                    "cute_cluster_n > 1 requires an fp32, int32 or int64 reduction "
                    f"accumulator, got {acc_dtype}",
                )
            buf_var, mbar_var = _cute_cluster_reduce_smem_vars(
                strategy.fn, group_span, cluster_n, acc_dtype
            )
            call = ReduceCall(
                scope=ReduceScope.CLUSTER,
                op=reduction_type,
                input=input_name,
                identity=identity_expr,
                lane_expr=lane_var,
                buffers=(buf_var, mbar_var),
                group_span=group_span,
                cluster_n=cluster_n,
            ).render()
            self.record_lane_fold_site(call)
            state.add_statement(f"{result_var} = {call}")
            return result_var
        call = ReduceCall(
            scope=ReduceScope.SHARED_TWO_STAGE,
            op=reduction_type,
            input=input_name,
            identity=identity_expr,
            lane_expr=lane_var,
            lane_in_group=lane_in_group_var,
            lane_mod_pre=lane_mod_pre_var,
            pre=pre,
            group_span=group_span,
            group_count=group_count,
        ).render()
        self.record_lane_fold_site(call)
        state.add_statement(f"{result_var} = {call}")
        return result_var

    def _strided_thread_reduction_expr_shared_tree(
        self,
        *,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        fake_input: torch.Tensor,
        identity_expr: str,
        lane_var: str,
        lane_in_group_var: str,
        lane_mod_pre_var: str,
        pre: int,
        group_span: int,
        num_threads: int,
        group_count: int,
    ) -> str:
        strategy = self.strategy
        result_var = strategy.fn.new_var("strided_reduce_result", dce=True)
        call = ReduceCall(
            scope=ReduceScope.SHARED_TREE,
            op=reduction_type,
            input=input_name,
            identity=identity_expr,
            lane_expr=lane_var,
            lane_in_group=lane_in_group_var,
            lane_mod_pre=lane_mod_pre_var,
            pre=pre,
            group_span=group_span,
            num_threads=num_threads,
            group_count=group_count,
        ).render()
        self.record_lane_fold_site(call)
        state.add_statement(f"{result_var} = {call}")
        return result_var
