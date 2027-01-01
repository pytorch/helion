"""Metal's reduction strategy subclasses.

A persistent reduction dimension can be wider than the threads the tile axes
leave it.  Each thread then walks its share of the dimension in a lane loop
(see ``MetalBackend.create_reduction_strategy``).  A dimension that is only
sliced (``x[tile, :]``) needs nothing more.  A reduction over the dimension
first folds each thread's lanes (``_metal_lane_fold``, unrolled by
:mod:`.lane_fold`), then combines the folds across threads as usual.  A
slice block that one value or access repeats walks each extra position in a
lane loop of its own (see ``repeated_blocks``).

A reduction over a tile block after the block's loop has exited must still
combine across the threads that loop used (``MetalBlockReductionStrategy``).
One over a block that its own loop walks in a lane loop, on one thread or
several, splits that lane loop into passes (``lane_reduction.py``).  A count
it sums there (``_is_count``) folds and combines in int32, not torch's int64.

A rolled reduction (``reduction_loops``) runs the shared looped strategy
(``MetalLoopedReductionStrategy``), whose final combine across threads is a
collective like the others'.

A reduction block that is only the power-of-two padding of a ``:`` slice
block (see ``padded_twin``) owns no threads, lanes or mask: its reductions
run on the slice block's strategy (``MetalPaddedTwinStrategy``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ... import exc
from ...language import _tracing_ops
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..reduction_strategy import BlockReductionStrategy
from ..reduction_strategy import LoopedReductionStrategy
from ..reduction_strategy import PersistentReductionStrategy
from ..reduction_strategy import ReductionStrategy
from ..reduction_strategy import reduction_acc_dtype
from ..tile_strategy import LoopDimInfo
from ..tile_strategy import PersistentReductionState
from .backend import MetalBackend
from .backend import budget_note
from .lane_fold import LANE_FOLD
from .lane_fold import MAX_LANE_COPIES
from .lane_reduction import GridLaneSplit
from .lane_reduction import LaneSplit
from .lane_reduction import grid_lane_split_for
from .lane_reduction import lane_split_for
from .mpp_matmul import Graphs
from .mpp_matmul import check_uniform
from .msl_reduction import SUPPORTED_REDUCTIONS
from .online_softmax import request_online_softmax
from .padded_twin import cone_violation
from .padded_twin import padded_twins
from .reduction import carry_only_operand
from .reduction import exited_block_thread_axis
from .reduction import uses_recorded_axis

if TYPE_CHECKING:
    import ast

    import sympy

    from ..device_function import DeviceFunction
    from ..inductor_lowering import CodegenState


def check_collective_reached(state: CodegenState, block_id: int) -> None:
    """A reduction over ``block_id`` that combines across threads runs a
    threadgroup collective, whose barriers every thread of the threadgroup
    must reach: raise ``BackendUnsupported`` for one under an if or a while
    on a predicate that differs between threads (over a block whose tile
    spreads over threads), where threads would diverge at a barrier.  One
    whose block takes one thread combines in registers."""
    tile_strategy = state.device_function.tile_strategy

    def threaded(block: int) -> bool:
        return (tile_strategy.thread_extent_for_block_id(block) or 1) > 1

    if not threaded(block_id) or state.fx_node is None:
        return
    check_uniform(
        state.fx_node,
        Graphs(state.codegen.codegen_graphs),
        "a reduction across threads (a threadgroup collective)",
        threaded,
    )


class OperandCollective(ReductionStrategy):
    """Hand the collective the reduced value's fake tensor, so that a value
    the same on every thread along the axes below the reduced one
    (``reduction.uniform_below``: the second stage of a reduction over two
    thread axes) folds one copy per run of lanes (``group_uniform_*``)
    instead of one partial per lane.  Argreductions keep the shared call."""

    def call_reduction_function(
        self,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        fake_output: torch.Tensor,
    ) -> str:
        backend = CompileEnvironment.current().backend
        if backend.is_indexed_reduction(reduction_type):
            return super().call_reduction_function(
                input_name, reduction_type, dim, fake_input, fake_output
            )
        assert isinstance(backend, MetalBackend)
        return backend.reduction_expr(
            input_name,
            reduction_type,
            self.fn.tile_strategy.physical_dim([*fake_input.size()], dim),
            block_size_var=self.block_size_var(self.block_index),
            dtype=reduction_acc_dtype(reduction_type, fake_input, fake_output),
            operand=fake_input,
        )


class MetalPersistentReductionStrategy(OperandCollective, PersistentReductionStrategy):
    """A persistent reduction strategy that can serialize across lanes."""

    _lane_var: str | None = None
    _lane_extent = 1
    _lane_span = 0
    _serialized_extent = 0
    _blocked = False
    _folds = False
    folds_beside_slices = False
    _position_lanes: dict[int, str] | None = None
    _position_extent = 1
    _position_hosts: dict[int, tuple[int, int]] | None = None

    @property
    def serializes_lanes(self) -> bool:
        """Whether each thread walks several positions in a lane loop."""
        return self._lane_var is not None

    def serialize_lanes(self, extent: int, blocked: bool = False) -> None:
        """Cover *extent* positions with the threads available, in a lane loop.

        Thread ``t`` covers positions ``t, t + span, t + 2 * span, ...``, so
        neighbouring threads still touch neighbouring elements.  *blocked*
        (``metal_blocked_slices``) deals each thread a block of its ``E``
        lanes instead, positions ``t * E`` to ``t * E + E - 1``, so a thread's
        own elements are consecutive.  With a single thread the strategy
        claims no thread axis at all and that thread walks the whole
        dimension, leaving the axis to a dimension that needs it.
        """
        span = self._thread_count
        self._lane_var = self.fn.new_var(f"slice_lane_{self.block_index}", dce=False)
        self._lane_extent = -(-extent // span)
        self._lane_span = span
        self._serialized_extent = extent
        if extent % span != 0 and self._mask_var is None:
            # A non-dividing extent masks the tail, per lane.
            self._mask_var = self.fn.new_var(f"mask_{self.block_index}", dce=True)
        self._blocked = blocked and span > 1
        if span == 1:
            self._thread_count = 0

    @property
    def blocks_lanes(self) -> bool:
        """Whether each thread holds a block of consecutive positions
        (``serialize_lanes``'s *blocked*) rather than every span-th one."""
        return self._blocked

    @property
    def lane_extent(self) -> int:
        """The lanes each thread walks (``serialize_lanes``), 1 without a
        lane loop."""
        return self._lane_extent

    def lane_loop(self) -> tuple[str, int] | None:
        """The lane loop each thread walks its positions in and its trip
        count (``serialize_lanes``), None without one."""
        return None if self._lane_var is None else (self._lane_var, self._lane_extent)

    def thread_lanes(self) -> tuple[int | None, int, str | None]:
        """``(axis, threads, lane)``: position ``e`` of the dimension is on
        thread ``e % threads`` of ``axis`` and on lane ``e // threads`` of the
        lane loop ``lane`` (None without one), or, where the lanes are blocked
        (:attr:`blocks_lanes`), on thread ``e // E`` and lane ``e % E`` of the
        ``E`` lanes (:attr:`lane_extent`).  One thread walking every position
        has ``threads`` 0 and no axis (``serialize_lanes``)."""
        threads = self._reduction_thread_count()
        axis = self._get_thread_axis() if threads else None
        return axis, threads, self._lane_var

    def fold_lanes(self) -> None:
        """Make reductions over the laned dimension fold each thread's lanes
        before combining across threads (``codegen_reduction``)."""
        assert self._lane_var is not None
        block_id = self.block_index
        twins = padded_twins(block_id)
        env = CompileEnvironment.current()
        backend = env.backend
        assert isinstance(backend, MetalBackend)
        others = [
            info.block_id
            for info in env.block_sizes
            if info.reduction
            and info.block_id != block_id
            and info.block_id not in twins
        ]
        if others and not backend.admits_fold_beside_slices(block_id, twins):
            raise exc.BackendUnsupported(
                "metal",
                f"reduction over persistent dim {block_id} in a lane loop beside "
                f"other reduction dims {others}{budget_note()}",
            )
        if self._lane_extent > MAX_LANE_COPIES:
            span = self._lane_span
            threads = "1 thread" if span == 1 else f"{span} threads"
            raise exc.BackendUnsupported(
                "metal",
                f"persistent reduction over {self._serialized_extent} elements "
                f"would need {self._lane_extent} lanes per thread on {threads} "
                f"(max {MAX_LANE_COPIES}){budget_note()}",
            )
        self._folds = True
        self.folds_beside_slices = bool(others)

    def codegen_reduction(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        fake_output: torch.Tensor,
    ) -> ast.AST:
        check_collective_reached(state, self.block_index)
        if not self._folds:
            return super().codegen_reduction(
                state, input_name, reduction_type, dim, fake_input, fake_output
            )
        backend = CompileEnvironment.current().backend
        if backend.is_indexed_reduction(reduction_type):
            raise exc.BackendUnsupported(
                "metal",
                f"{reduction_type} over a persistent dim walked in a lane loop"
                f"{budget_note()}",
            )
        # Checked here rather than left to the cross-thread combine, which a
        # single-thread dimension never emits.
        if reduction_type not in SUPPORTED_REDUCTIONS:
            raise exc.BackendUnsupported("metal", f"reduction {reduction_type!r}")
        # Resolved now: the fold is unrolled at launch, with no compile
        # environment to map the dtype.
        acc_type = backend.acc_type(
            reduction_acc_dtype(reduction_type, fake_input, fake_output)
        )
        fold = self.fn.new_var("lane_fold", dce=True)
        state.add_statement(
            f"{fold} = {LANE_FOLD}({reduction_type!r}, {input_name}, "
            f"{self._lane_var}, {acc_type!r})"
        )
        if self._thread_count == 0:
            return expr_from_string(
                self.maybe_reshape(fold, dim, fake_input, fake_output)
            )
        return super().codegen_reduction(
            state, fold, reduction_type, dim, fake_input, fake_output
        )

    def add_position_lanes(
        self,
        positions: list[int],
        extent: int,
        hosts: dict[int, tuple[int, int]],
    ) -> None:
        """Walk the block's whole *extent* at each of *positions*, counted
        from the right of a value's shape.  *hosts* maps a position to the
        thread axis it takes and that axis's thread count; a position it
        lacks walks a lane loop.  The lowest position keeps the block's own
        index."""
        self._position_lanes = {
            position: self.fn.new_var(
                f"position_lane_{self.block_index}_{position}", dce=False
            )
            for position in positions
        }
        self._position_extent = extent
        self._position_hosts = hosts

    def position_lane_mask(self, position: int) -> str | None:
        """The mask of a position on a thread axis with more threads than
        the block's extent."""
        assert self._position_hosts is not None
        host = self._position_hosts.get(position)
        if host is None or host[1] == self._position_extent:
            return None
        assert self._position_lanes is not None
        return f"({self._position_lanes[position]} < {self._position_extent})"

    def position_lane(self, position: int) -> str | None:
        if self._position_lanes is None:
            return None
        return self._position_lanes.get(position)

    def _codegen_index(
        self, state: CodegenState, block_size_var: str, numel: sympy.Expr
    ) -> None:
        self._codegen_thread_index(state, block_size_var, numel)
        if not self._position_lanes:
            return
        current_grid = state.codegen.current_grid_state
        if current_grid is None:
            raise exc.BackendUnsupported(
                "metal", "a repeated `:` slice block's lane loops need a grid loop"
            )
        backend = CompileEnvironment.current().backend
        assert isinstance(backend, MetalBackend) and self._position_hosts is not None
        for position, lane in self._position_lanes.items():
            if (host := self._position_hosts.get(position)) is not None:
                state.add_statement(f"{lane} = {backend.thread_index(host[0])}")
            else:
                # Full extent, so a lane needs no mask.
                current_grid.add_lane_loop(
                    self.block_index, lane, self._position_extent
                )

    def _codegen_thread_index(
        self, state: CodegenState, block_size_var: str, numel: sympy.Expr
    ) -> None:
        current_grid = state.codegen.current_grid_state
        lane_var = self._lane_var
        if lane_var is None or current_grid is None:
            super()._codegen_index(state, block_size_var, numel)
            return
        env = CompileEnvironment.current()
        block_idx = self.block_index
        index_var = self.index_var(block_idx)
        # The index and mask are evaluated per lane, inside the loop
        # DeviceGridState.wrap_body emits, like a tile's lane loop.
        current_grid.add_lane_loop(block_idx, lane_var, self._lane_extent)
        if self._thread_count == 0:
            index_expr = lane_var
        else:
            base = self._index_init_expr(block_size_var, env.index_type(), block_idx)
            index_expr = (
                f"({base}) * {self._lane_extent} + {lane_var}"
                if self._blocked
                else f"({base}) + {lane_var} * {self._thread_count}"
            )
            axis = self._get_thread_axis()
            current_grid.thread_axis_sizes[axis] = max(
                current_grid.thread_axis_sizes.get(axis, 1), self._thread_count
            )
            current_grid.block_thread_axes[block_idx] = axis
        current_grid.lane_setup_statements.append(
            statement_from_string(f"{index_var} = {index_expr}")
        )
        if self._mask_var is not None:
            current_grid.lane_setup_statements.append(
                statement_from_string(
                    f"{self._mask_var} = {index_var} < {self.fn.sympy_expr(numel)}"
                )
            )


class MetalPaddedTwinStrategy(MetalPersistentReductionStrategy):
    """A reduction block that is the power-of-two padding of block *owner*.

    It claims no thread axis, emits no index, and reports the owner's mask,
    so ``_mask_to`` drops the owner's padding from every reduction over it.
    Its reductions are the owner's: they fold the owner's lanes and combine
    over the owner's threads.  Its own index is never defined, so a use of it
    fails MSL compilation rather than reading the wrong elements.
    """

    def __init__(self, fn: DeviceFunction, block_index: int, owner: int) -> None:
        super().__init__(fn, block_index)
        self._owner_id = owner
        self._thread_count = 0
        self._mask_var = None

    def owner(self) -> MetalPersistentReductionStrategy:
        # The owner is never rolled: once typing merges its dim with the
        # padded one, every reduction over the dim sees the padded size and
        # is recorded on the twin, and only recorded blocks roll.
        strategy = self.fn.tile_strategy.block_id_to_strategy[(self._owner_id,)]
        assert isinstance(strategy, MetalPersistentReductionStrategy)
        assert not isinstance(strategy, MetalPaddedTwinStrategy)
        return strategy

    def mask_var(self, block_idx: int) -> str | None:
        assert block_idx == self.block_index
        return self.owner().mask_var(self._owner_id)

    def codegen_preamble(self, state: CodegenState) -> None:
        numel = CompileEnvironment.current().block_sizes[self._owner_id].numel
        state.codegen.push_active_loops(
            PersistentReductionState(
                self,
                block_id_to_info={
                    self.block_index: LoopDimInfo(
                        end_var_name=self.fn.sympy_expr(numel), end_expr=numel
                    )
                },
            )
        )

    def codegen_reduction(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        fake_output: torch.Tensor,
    ) -> ast.AST:
        env = CompileEnvironment.current()
        padded = env.block_sizes[self.block_index].size
        real = env.block_sizes[self._owner_id].size
        assert isinstance(padded, int)
        assert isinstance(real, int)
        assert state.fx_node is not None
        reason = cone_violation(
            state.fx_node, padded, real, self.fn.codegen.codegen_graphs
        )
        if reason is not None:
            raise exc.BackendUnsupported(
                "metal",
                f"{reduction_type} over dim {self.block_index}, the power-of-two "
                f"padding of dim {self._owner_id}: {reason}, so its positions "
                f"past {real} may be real elements; reduce only values sliced "
                f"from a {real}-long dim",
            )
        return self.owner().codegen_reduction(
            state, input_name, reduction_type, dim, fake_input, fake_output
        )


def _is_count(node: torch.fx.Node) -> bool:
    """Whether every element of an FX value is 0 or 1: a bool, widened to any
    integer dtype, its masked-off elements filled with 0."""
    if node.target is _tracing_ops._mask_to:
        operand, fill = node.args
        # Helion masks a sum's operand with the sum's identity.
        assert fill == 0, fill
    elif node.target is torch.ops.prims.convert_element_type.default:
        operand, dtype = node.args
        assert isinstance(dtype, torch.dtype)
        if dtype.is_floating_point or dtype.is_complex or dtype == torch.bool:
            return False
    else:
        return node.meta["val"].dtype == torch.bool
    assert isinstance(operand, torch.fx.Node)
    return _is_count(operand)


class MetalBlockReductionStrategy(OperandCollective, BlockReductionStrategy):
    """A tile-block reduction that also combines after the block's loop exits.

    The shared strategy passes each thread's value through whenever the block
    has no live thread axis in the active loop nest.  That is right inside the
    block's loop, where the loop-carried accumulator combines, but after the
    loop the carried value still holds one partial per thread of the loop's
    axis, and nothing would combine them.
    """

    def codegen_reduction(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        fake_output: torch.Tensor,
    ) -> ast.AST:
        check_collective_reached(state, self.block_index)
        self._check_exited_operand(state, reduction_type)
        split: LaneSplit | GridLaneSplit | None = lane_split_for(
            state, self.fn, self.block_index, reduction_type
        )
        if split is None:
            split = grid_lane_split_for(
                state, self.fn, self.block_index, reduction_type
            )
        if split is None:
            return super().codegen_reduction(
                state, input_name, reduction_type, dim, fake_input, fake_output
            )
        threads = self._reduction_thread_count()
        assert (threads > 1) == (self.block_index in split.owner.block_thread_axes)
        if self._sums_count_in_int32(state, reduction_type, fake_output):
            fake_input = fake_input.new_empty(fake_input.shape, dtype=torch.int32)
            fake_output = fake_output.new_empty(fake_output.shape, dtype=torch.int32)
        across_threads = None
        if threads > 1:

            def across_threads(partial: str) -> str:
                return self.call_reduction_function(
                    partial, reduction_type, dim, fake_input, fake_output
                )

        result = split.emit_marker(
            state, input_name, reduction_type, fake_input, fake_output, across_threads
        )
        return expr_from_string(
            self.maybe_reshape(result, dim, fake_input, fake_output)
        )

    def _check_exited_operand(self, state: CodegenState, reduction_type: str) -> None:
        """Refuse what a reduction over a block after its loop cannot combine.

        - An argmax or argmin: its positions count from the loop's index,
          which ends with the loop.
        - On the axis the block's loops recorded, an operand computed from
          anything but those loops' carry, the enclosing tiles' values and
          values a reduction combined away to the enclosing tiles
          (``reduction.carry_only_operand``): a sibling block may share the
          axis, which leaves each thread only the two blocks' diagonal.  A
          node that is not a reduction (a scalar dot reducing its product
          over K) is refused there too, as its product is not its first
          argument.  The parent refused every such combine; this keeps the
          carry's own.
        """
        from ..inductor_lowering import ReductionLowering

        block_id = self.block_index
        if self._codegen.active_device_loops.get(block_id):
            return
        if CompileEnvironment.current().backend.is_indexed_reduction(reduction_type):
            raise exc.BackendUnsupported(
                "metal",
                f"{reduction_type} over tile dim {block_id} after its loop: its "
                "positions count from the loop's index, which ends with the "
                "loop; reduce inside the loop",
            )
        extent = self.fn.tile_strategy.thread_extent_for_block_id(block_id)
        if extent is None or extent <= 1 or not uses_recorded_axis(self.fn, block_id):
            return
        node = state.fx_node
        assert node is not None
        reduction = isinstance(node.meta.get("lowering"), ReductionLowering)
        if not reduction or not carry_only_operand(
            self.fn,
            block_id,
            node.all_input_nodes,
            Graphs(state.codegen.codegen_graphs),
        ):
            raise exc.BackendUnsupported(
                "metal",
                f"reduction over tile dim {block_id} after its loop: its operand "
                "reads blocks besides its loop's carry and the tiles around the "
                "loop, which may share the thread axis its loop recorded; reduce "
                "the carry on its own, or reduce inside the loop",
            )

    def _sums_count_in_int32(
        self, state: CodegenState, reduction_type: str, fake_output: torch.Tensor
    ) -> bool:
        """Whether a sum into torch's int64 may fold and combine in int32.

        An int64 threadgroup collective is markedly slower than an int32 one
        on Apple GPUs.  A count over one block of fewer than 2**31 elements
        never leaves [0, 2**31 - 1] in any partial or combine, so int32 holds
        it exactly; the reduction's lowering widens the result back.
        """
        if reduction_type != "sum" or fake_output.dtype != torch.int64:
            return False
        assert state.fx_node is not None
        operand = state.fx_node.args[0]
        assert isinstance(operand, torch.fx.Node)
        block = self.fn.resolved_block_size(self.block_index)
        assert isinstance(block, int)
        return block < 2**31 and _is_count(operand)

    def _needs_loop_carried_accumulator(self) -> bool:
        """Combine an exited block across its thread axis when the layout is
        proven, raise when it is not.

        The combine is correct only when both hold:

        - the block is one element per thread (its size equals its thread
          extent), so each thread's carried value is its own element.  With
          lanes, a thread's value already folded its lanes with the carry's op;
          with surplus threads, some threads hold no element;
        - the axis the body gave the block is known
          (:func:`exited_block_thread_axis`): a grid execution plan fixes it,
          or the loops over the block, once exited, recorded one axis for it.

        Every other exited block spread over more than one thread raises.  A
        block on at most one thread keeps the passthrough.
        """
        if not super()._needs_loop_carried_accumulator():
            return False
        block_id = self.block_index
        if self._codegen.active_device_loops.get(block_id):
            return True
        extent = self.fn.tile_strategy.thread_extent_for_block_id(block_id)
        if extent is None or extent <= 1:
            return True
        size = self.fn.resolved_block_size(block_id)
        if size != extent:
            raise exc.BackendUnsupported(
                "metal",
                f"reduction over tile dim {block_id} after its loop: its block "
                f"of {size} is spread over {extent} threads, not one element "
                "per thread; set num_threads to equal the block size",
            )
        if exited_block_thread_axis(self.fn, block_id) is None:
            raise exc.BackendUnsupported(
                "metal",
                f"reduction over tile dim {block_id} after its loop: no layout "
                "plan fixes the thread axis its loop used, and its loops did not "
                "record one axis for it; reduce inside the loop",
            )
        return False


class MetalLoopedReductionStrategy(OperandCollective, LoopedReductionStrategy):
    """The shared rolled reduction, refused under an if in its loop's body
    and where threads would diverge at the collective that combines its
    chunks' partials across threads.

    A caller-owned loop finishes the collective after the branch
    reads its result. A branch-owned loop may instead skip part of the
    reduction's lanes or run the collective on divergent threads. Keep
    the persistent form where the predicate permits it."""

    def codegen_reduction(
        self,
        state: CodegenState,
        input_name: str,
        reduction_type: str,
        dim: int,
        fake_input: torch.Tensor,
        fake_output: torch.Tensor,
    ) -> ast.AST:
        assert state.fx_node is not None
        from ..device_ir import ReductionLoopGraphInfo

        graphs = Graphs(state.codegen.codegen_graphs)
        owner = graphs.owner(state.fx_node)
        # A complete reduction can now be inside the branch, with
        # its own sweep between the reduction and the original if.
        while (
            owner is not None
            and _tracing_ops.is_for_loop_target(owner.target)
            and isinstance(graphs.info(owner.args[0]), ReductionLoopGraphInfo)
        ):
            owner = graphs.owner(owner)
        if owner is not None and owner.target is _tracing_ops._if:
            raise exc.BackendUnsupported(
                "metal",
                "a rolled reduction (reduction_loops) under an if: the "
                "branch cannot safely accumulate all chunks and reach the "
                "collective; leave the dimension persistent "
                "(reduction_loops=None)",
            )
        check_collective_reached(state, self.block_index)
        if state.config.reduction_fusion:
            # The config asks to fold a max and its exp-sum (``online_softmax``).
            request_online_softmax(state.device_function)
        return super().codegen_reduction(
            state, input_name, reduction_type, dim, fake_input, fake_output
        )
