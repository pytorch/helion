from __future__ import annotations

from collections import Counter
import functools
import math
from typing import TYPE_CHECKING

import sympy
import torch
from torch.utils._pytree import tree_leaves

from .. import exc
from .._utils import next_power_of_2
from . import active_blocks
from .ast_extension import expr_from_string
from .compile_environment import CompileEnvironment
from .compile_environment import _symint_sympy_expr
from .compile_environment import _to_sympy
from .device_function import DeviceFunction
from .device_function import find_block_size_symbols
from .device_ir import ForLoopGraphInfo
from .device_ir import ReductionLoopGraphInfo
from .device_ir import RootGraphInfo
from .device_ir import codegen_node_order
from .device_ir import control_flow_child_graph_ids
from .host_function import HostFunction
from .inductor_lowering import ReductionLowering
from .per_thread_planning import MAX_THREADS_PER_BLOCK
from .per_thread_planning import extent_size_hint
from .per_thread_planning import fit_reduction_threads
from .reduction_strategy import LoopedReductionStrategy
from .reduction_strategy import PersistentReductionStrategy
from .reduction_strategy import ReductionStrategy
from .tile_strategy import BlockSizeTileStrategy
from .tile_strategy import CompactedShape
from .tile_strategy import DeviceLoopState
from .tile_strategy import FlattenedTileStrategy
from .tile_strategy import PerThreadNDTileStrategy
from .tile_strategy import TileStrategy
from .tile_strategy import compacted_dim_groups
from .tile_strategy import host_grid_axes
from .variable_origin import TensorSizeOrigin

if TYPE_CHECKING:
    import ast
    from collections.abc import Callable
    from collections.abc import ItemsView
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .. import Config
    from .cute.execution_plans import CuTeGridExecutionPlan
    from .inductor_lowering import CodegenState

    SymIntLike = torch.SymInt | int
    ShapeLike = Sequence[SymIntLike]


class BlockIDStrategyMapping:
    def __init__(self) -> None:
        self._block_id_to_strategy: dict[tuple[int, ...], TileStrategy] = {}
        self._block_id_to_any_strategy: dict[int, TileStrategy] = {}

    def __setitem__(self, block_ids: tuple[int, ...], strategy: TileStrategy) -> None:
        replaced = self._block_id_to_strategy.get(block_ids)
        self._block_id_to_strategy[block_ids] = strategy
        for block_id in block_ids:
            # A block keeps the first strategy registered over it, unless
            # that is the strategy this one replaces.
            if self._block_id_to_any_strategy.get(block_id, replaced) is replaced:
                self._block_id_to_any_strategy[block_id] = strategy

    def __getitem__(self, block_ids: tuple[int, ...]) -> TileStrategy:
        return self._block_id_to_strategy[block_ids]

    def get(
        self, block_ids: tuple[int, ...], default: TileStrategy | None = None
    ) -> TileStrategy | None:
        return self._block_id_to_strategy.get(block_ids, default)

    def get_any(self, block_id: int) -> TileStrategy | None:
        strategy = self._block_id_to_strategy.get((block_id,))
        if strategy is None:
            strategy = self._block_id_to_any_strategy.get(block_id)
        return strategy

    def items(self) -> ItemsView[tuple[int, ...], TileStrategy]:
        return self._block_id_to_strategy.items()

    def clear(self) -> None:
        self._block_id_to_strategy.clear()
        self._block_id_to_any_strategy.clear()


def reduction_strategy_block_ids(
    fn: DeviceFunction, live_graph_ids: frozenset[int] | None
) -> list[int]:
    """The reduction blocks that get a reduction strategy.

    Every reduction block codegen still uses, except one used only on the
    untaken side of a branch that is constant for this config (outside
    ``live_graph_ids``, the result of ``Backend.constexpr_live_graph_ids``).
    The per-thread planner reserves a thread axis for them before they exist
    (``plan_per_thread_loop_strategy``).
    """
    env = CompileEnvironment.current()
    backend = env.backend
    active_block_ids = HostFunction.current().device_ir.codegen_active_block_ids
    if live_graph_ids is not None:
        # A reduction dim used only on the untaken side of a constant
        # branch is never emitted; its strategy would only claim an axis.
        live = backend.constexpr_live_block_ids(fn, live_graph_ids)
        active_block_ids = live if active_block_ids is None else active_block_ids & live
    return [
        bs.block_id
        for bs in env.block_sizes
        if bs.reduction
        and (active_block_ids is None or bs.block_id in active_block_ids)
    ]


class TileStrategyDispatch:
    def __init__(
        self,
        fn: DeviceFunction,
        config: Config,
    ) -> None:
        super().__init__()
        self._device_function = fn
        self.strategies: list[TileStrategy] = []
        self.block_id_to_strategy = BlockIDStrategyMapping()
        self._root_loop_ids: list[set[tuple[int, ...]]] | None = None
        self._root_strategy_branches: list[list[TileStrategy]] | None = None
        self._collective_sibling_thread_axes: dict[TileStrategy, int] = {}
        backend = CompileEnvironment.current().backend
        self._tile_loop_paths = backend.tile_loop_paths(fn)
        self._constexpr_live_graph_ids = backend.constexpr_live_graph_ids(fn)
        self._reduction_block_ids = reduction_strategy_block_ids(
            fn, self._constexpr_live_graph_ids
        )
        backend.check_reduction_blocks(
            fn, self._reduction_block_ids, self._constexpr_live_graph_ids
        )
        self._add_loop_strategies(fn, config)
        if backend.shares_sibling_thread_axes():
            if CompileEnvironment.current().config_spec.matmul_facts:
                self._normalize_collective_sibling_threads(config)
            else:
                self._normalize_shared_tile_thread_extents()
        self._add_reduction_strategies(fn, config)
        if backend.shares_sibling_thread_axes():
            self._normalize_shared_reduction_thread_extents()

    def _normalize_shared_reduction_thread_extents(self) -> None:
        """Spread a reduction over a wider sibling's share of its axis.

        Reductions in mutually exclusive pid branches share a thread axis
        (``_branch_by_control_flow``) and the launch takes the widest, so a
        narrower reduction runs surplus threads: they would read past its
        extent, combine among themselves and race its result to the same
        address.  As ``_normalize_shared_tile_thread_extents`` does for
        tiles, the reduction is widened to the launch instead, masking the
        surplus threads to its identity.  Several root loops or
        ``hl.barrier()`` phases refuse the surplus at launch instead
        (``_reject_multi_root_reduction_surplus``, ``_multi_phase_block_dims``),
        and a sibling branch's free ``hl.arange`` may not widen the axis later
        (``cute.synthetic_axes.allocate_arange_axis``).
        """
        device_ir = HostFunction.current().device_ir
        if len(device_ir.grid_block_ids) != 1 or len(device_ir.phases) > 1:
            return
        dims = self.thread_block_dims()
        for strategy in self.strategies:
            if not isinstance(strategy, ReductionStrategy):
                continue
            count = strategy._reduction_thread_count()
            axis = self.thread_axis_for_strategy(strategy)
            if (
                count > 1
                and axis is not None
                and axis < len(dims)
                and dims[axis] > count
            ):
                strategy.use_shared_thread_extent(dims[axis])

    def _normalize_collective_sibling_threads(self, config: Config) -> None:
        """Fit independent SIMT loops to the collective's physical launch."""
        env = CompileEnvironment.current()
        collective = env.backend.collective_sibling_blocks(env, config)
        if collective is None:
            return
        collective_blocks, matmul_roots = collective
        device_ir = HostFunction.current().device_ir
        # Ancestors and other loops in a matmul root own its layout too.
        # Only loops in separate roots may be fitted to the collective launch.
        matmul_blocks = collective_blocks | {
            bid
            for path in self._tile_loop_paths
            if path[0] in matmul_roots
            for block_ids in path
            for bid in block_ids
        }
        # Include owned device loops as well as root grids. This is the same
        # per-axis maximum used at launch; final collective proofs still reject
        # incompatible matrix layouts rather than silently changing them.
        caps = self._thread_block_dims_for_strategies(
            strategy
            for strategy in self.strategies
            if collective_blocks.intersection(strategy.block_ids)
        )
        # Tracing can register inner loops first. Finalize their parents before
        # a child queries its lexical thread-axis offset.
        depths: dict[tuple[int, ...], int] = {}
        for path in self._tile_loop_paths:
            for depth, block_ids in enumerate(path):
                depths[block_ids] = max(depths.get(block_ids, 0), depth)
        for strategy in sorted(
            self.strategies,
            key=lambda item: depths.get(tuple(item.block_ids), 0),
        ):
            if (
                not isinstance(strategy, PerThreadNDTileStrategy)
                or strategy.mma_mode
                or matmul_blocks.intersection(strategy.block_ids)
                or env.config_spec.cute_pointwise_region_block_ids.issuperset(
                    strategy.block_ids
                )
            ):
                continue
            block_ids = tuple(strategy.block_ids)
            # Nested and multi-axis loops keep their lexical coordinate mapping.
            # Only independent single-axis leaf roots can move to the widest axis.
            axis = self.thread_axis_for_strategy(strategy) or 0
            if (
                len(block_ids) == 1
                and list(block_ids) in device_ir.grid_block_ids
                and not any(
                    path[0] == block_ids and len(path) > 1
                    for path in self._tile_loop_paths
                )
            ):
                # Separate root loops execute sequentially and reuse the same
                # launch coordinates, so siblings do not reserve CUDA axes.
                axis = max(range(3), key=caps.__getitem__)
            self._collective_sibling_thread_axes[strategy] = axis
            extents = {}
            # Bind every active block, including scalar tile axes which the
            # ordinary shared-axis normalizer does not widen.
            for index in strategy.loop_order:
                bid = strategy.block_ids[index]
                if bid in strategy.inactive_block_ids:
                    continue
                cap = caps[axis] if axis < 3 else 1
                requested = env.config_spec.num_threads.config_get(
                    config.num_threads, bid, 0
                )
                if requested > cap:
                    raise env.backend.unsupported(
                        f"sibling block {bid} requests {requested} threads on CUDA axis {axis}, "
                        f"but the collective launch allows {cap}",
                    )
                extent = requested or cap
                if not requested:
                    size = strategy._configured_block_size_int(
                        strategy.block_size[index]
                    )
                    if size is not None and size > cap and size % cap:
                        # A divisor fits fixed tiles; surplus physical threads stay masked.
                        extent = math.gcd(size, cap)
                extents[bid] = extent
                if extent > 1:
                    axis += 1
            strategy.use_shared_thread_extents(extents)

    def _normalize_shared_tile_thread_extents(self) -> None:
        """Repartition sibling tile loops over their common physical launch.

        Separate loop paths reuse CUDA axes. Their launch takes each axis's
        maximum extent, so using a narrower sibling's original thread count
        in a lane loop overlaps its neighboring lane iterations. Resolve the
        maximum before creating reductions or emitting any lane coordinates.
        Only existing SIMT tile axes are widened; scalar and MMA axes keep
        their ownership model.  A backend surface's ``block_size_default`` may
        model this widening before any strategy exists: change them together.
        """
        dims = self.thread_block_dims()
        updates: list[tuple[PerThreadNDTileStrategy, dict[int, int]]] = []
        for strategy in self.strategies:
            if not isinstance(strategy, PerThreadNDTileStrategy) or strategy.mma_mode:
                continue
            # A strategy several roots run lies after each root's own grid
            # (``_branches_of``), and widens only as far as every one of
            # those axes reaches.
            axes = [
                self.thread_axis_for_strategy(strategy, branch[0])
                for branch in self._branches_of(strategy, None)
            ]
            if not axes or None in axes:
                continue
            base_axes = {axis for axis in axes if axis is not None}
            extents = {}
            for block_id, local_axis, size, _expr in self._iter_strategy_thread_axes(
                strategy
            ):
                widest = min(
                    dims[axis + local_axis] if axis + local_axis < len(dims) else 0
                    for axis in base_axes
                )
                if size is not None and widest > size:
                    extents[block_id] = widest
            if extents:
                updates.append((strategy, extents))
        for strategy, extents in updates:
            strategy.use_shared_thread_extents(extents)

    def _add_loop_strategies(self, fn: DeviceFunction, config: Config) -> None:
        device_ir = HostFunction.current().device_ir
        for block_ids in device_ir.grid_block_ids:
            self._add_loop_strategy(block_ids, fn, config)
        for graph in fn.codegen.codegen_graphs:
            if (
                isinstance(graph, ForLoopGraphInfo)
                and not isinstance(graph, ReductionLoopGraphInfo)
                and graph.block_ids
                and (
                    self._constexpr_live_graph_ids is None
                    or graph.graph_id in self._constexpr_live_graph_ids
                )
            ):
                block_ids = [*graph.block_ids]
                self._add_loop_strategy(block_ids, fn, config)

    def _add_loop_strategy(
        self, block_ids: list[int], fn: DeviceFunction, config: Config
    ) -> None:
        env = CompileEnvironment.current()
        if len(set(block_ids)) != len(block_ids):
            # ``hl.tile([m, n], block_size=[bs, bs])`` with one registered
            # block size hands both dimensions the same block.  Every
            # strategy keeps a tile's offset, index and mask by block id, so
            # the dimensions would share them and the kernel would walk the
            # diagonal blocks.
            raise env.backend.unsupported(
                "a tile whose dimensions share one block size symbol "
                f"(block ids {block_ids}); register a block size per dimension"
            )
        strategy = env.backend.create_loop_strategy(fn, block_ids, config)
        self._register_strategy(block_ids, strategy)

    def _register_strategy(self, block_ids: list[int], strategy: TileStrategy) -> None:
        replaced = self.block_id_to_strategy.get(tuple(block_ids))
        if replaced is not None:
            # Loops over the same blocks (two ``hl.tile`` loops, device or
            # root, sharing an ``hl.register_block_size``) all run on the
            # last strategy built for them, the one codegen finds by their
            # block ids.  It takes the earlier one's place too: one left in
            # ``self.strategies`` would miss what codegen decides on the
            # shared one (a block demoted past the third thread axis), while
            # the thread-extent queries that walk the list read it.  The list
            # keeps an entry per loop, and its first ``len(grid_block_ids)``
            # entries, registered first, stay the root loops' grids, which
            # the root branches index: a device loop takes no root grid's
            # place, as that root would be laid out on the device loop's
            # thread axes (two root loops share theirs).  The map keeps
            # naming the last strategy, though that root runs on its grid
            # entry (``_root_grid_strategy``): a reader of the map inside the
            # root (``direct_affine_lowering``) then names a variable the root
            # never assigns, and declines its optimization.
            roots = len(HostFunction.current().device_ir.grid_block_ids)
            registering_root = len(self.strategies) < roots
            for index, existing in enumerate(self.strategies):
                if existing is replaced and (registering_root or index >= roots):
                    self.strategies[index] = strategy
        self.strategies.append(strategy)
        self.block_id_to_strategy[tuple(block_ids)] = strategy
        self._root_strategy_branches = None

    def _add_reduction_strategies(self, fn: DeviceFunction, config: Config) -> None:
        # Make the dispatcher (with tile strategies already registered)
        # visible to reduction-strategy __init__ via ``fn.tile_strategy``
        # so reductions can shrink their thread count if total launch
        # threads would otherwise exceed the per-block limit.
        fn.tile_strategy = self
        env = CompileEnvironment.current()
        max_threads = env.backend.max_reduction_threads()
        rdims = self._reduction_block_ids
        # A dim the override keeps persistent stays so past max_threads too
        # (``ReductionLoopSpec.override_persistent``).
        reduction_loop_block_ids = env.config_spec.rollable_reduction_block_ids() - {
            spec.block_id
            for spec in env.config_spec.reduction_loops
            if spec.override_persistent
        }
        for block_id in rdims:
            reduction_loop = env.config_spec.reduction_loops.config_get(
                config.reduction_loops, block_id, None
            )
            # Only rolled reduction dimensions can use LoopedReductionStrategy.
            # Non-rolled dimensions must stay persistent so graph selection and
            # strategy selection remain consistent.
            if max_threads is not None and block_id in reduction_loop_block_ids:
                size_hint = extent_size_hint(block_id)
                if reduction_loop is None:
                    if size_hint > max_threads and not (
                        env.config_spec.search_surface.keeps_wide_persistent_reduction(
                            env.config_spec, config, block_id
                        )
                    ):
                        # Too many elements for a single warp; force a looped
                        # reduction. A thread-level backend may cover a wider
                        # chunk per trip (``Backend.default_reduction_loop``).
                        reduction_loop = env.backend.default_reduction_loop(
                            size_hint, max_threads
                        )
            strategy = env.backend.create_reduction_strategy(
                fn, block_id, reduction_loop
            )
            self._register_strategy([block_id], strategy)

    def _check_host_range_bounds(
        self, begins: Sequence[object], ends: Sequence[object], steps: Sequence[object]
    ) -> None:
        """Check live host endpoints before a root strategy renders its grid."""
        host = HostFunction.current()
        fn = self._device_function
        # Torch sizes already fit signed Int64, even when a local name
        # such as M = x.size(0) replaced the size origin on its symbol.
        input_sizes = {
            _to_sympy(dim)
            for tensor in tree_leaves(host.params.arguments)
            if isinstance(tensor, torch.Tensor)
            for dim in tensor.shape
            if isinstance(dim, torch.SymInt)
        }
        operands = {
            expr: host.sympy_expr(expr, fn.config)
            for value in (*begins, *ends)
            if isinstance(value, (torch.SymInt, sympy.Expr))
            and (expr := _to_sympy(value)).free_symbols
            and host.is_host_scalar_expr(expr)
            and expr not in input_sizes
            and not (
                (info := host.expr_to_origin.get(expr)) is not None
                and isinstance(info.origin, TensorSizeOrigin)
            )
        }
        fn.signed_host_grid_bounds.update(operands)
        # An ordinary Python stride can be a device argument too: a loaded
        # endpoint needs its sign and magnitude to compute the trip count.
        fn.signed_host_grid_bounds.update(
            expr
            for step in steps
            if isinstance(step, (torch.SymInt, sympy.Expr))
            and (expr := _to_sympy(step)).free_symbols
            and host.is_host_scalar_expr(expr)
        )
        fn.host_grid_size_exprs.update(input_sizes)
        if not operands or BlockSizeTileStrategy._literal_empty_axes(
            begins, ends, steps
        ):
            return
        # A known-empty Cartesian grid needs no coordinate. A device-only
        # sibling cannot excuse an unrepresentable host argument.
        live = []
        for begin, end, step in host_grid_axes(begins, ends, steps):
            lo = host.sympy_expr(begin, fn.config)
            hi = host.sympy_expr(end, fn.config)
            if step is None:
                live.append(f"(({lo}) != ({hi}))")
            else:
                st = host.sympy_expr(step, fn.config)
                live.append(f"(({lo}) < ({hi}) if ({st}) > 0 else ({lo}) > ({hi}))")
        for value in operands.values():
            fn.check_host_grid_error(
                " and ".join([f"(not {-(2**63)} <= ({value}) < {2**63})", *live]),
                "runtime root grid bound does not fit signed Int64",
            )

    def codegen_grid(
        self, state: CodegenState, block_ids: list[int], step: object
    ) -> None:
        # Every root strategy must see the host value before it renders its
        # first offset or mask. Some flattened lane loops never ask for an
        # individual axis trip count.
        begin_or_end, end_arg = state.proxy_args[:2]
        begins = (
            tuple(begin_or_end)
            if isinstance(begin_or_end, (tuple, list))
            else (begin_or_end,)
        )
        if end_arg is None:
            ends = begins
            begins = (0,) * len(ends)
        else:
            ends = tuple(end_arg) if isinstance(end_arg, (tuple, list)) else (end_arg,)
        steps = tuple(step) if isinstance(step, (tuple, list)) else (step,) * len(ends)
        self._check_host_range_bounds(begins, ends, steps)
        for begin, end in zip(begins, ends, strict=True):
            bounds = tuple(
                _symint_sympy_expr(v) if isinstance(v, torch.SymInt) else v
                for v in (begin, end)
            )
            compound = False
            for expr in bounds:
                if (
                    isinstance(expr, sympy.Expr)
                    and expr.free_symbols
                    and not isinstance(expr, sympy.Symbol)
                ):
                    state.device_function.root_grid_operand(expr, "grid_bound")
                    compound = True
            # Persistent schedulers also render this axis's extent. Simplifying
            # end - begin can remove both registered endpoints from its expression.
            lo, hi = bounds
            if (
                compound
                and isinstance(lo, (int, sympy.Expr))
                and isinstance(hi, (int, sympy.Expr))
            ):
                state.device_function.root_grid_operand(
                    sympy.Add(hi, sympy.Mul(-1, lo)), "grid_extent"
                )
        strategy = self._root_grid_strategy(state, block_ids)
        state.codegen.active_device_loops.clear()
        grid_state = strategy.codegen_grid(state)
        state.codegen.set_active_loops(grid_state)
        for other_strategy in self.strategies:
            if other_strategy is not strategy:
                other_strategy.codegen_preamble(state)

    def _root_grid_strategy(
        self, state: CodegenState, block_ids: list[int]
    ) -> TileStrategy:
        """The strategy the root loop being generated runs on: its own grid
        entry, which no device loop over the same blocks in another root
        replaces (``_register_strategy``), so the body lays the root out where
        the root ranges do; else the strategy registered for its blocks."""
        strategy = self._current_root_grid()
        if strategy is not None and list(strategy.block_ids) == list(block_ids):
            return strategy
        return self.block_id_to_strategy[tuple(block_ids)]

    def _current_root_grid(self) -> TileStrategy | None:
        """The grid entry of the root loop being generated (the first
        ``len(grid_block_ids)`` entries of ``self.strategies``), or ``None``
        outside one."""
        device_ir = HostFunction.current().device_ir
        root_info = self._device_function.codegen.current_root_graph_info
        if root_info is None or root_info.graph_id not in device_ir.root_ids:
            return None
        return self.strategies[device_ir.root_ids.index(root_info.graph_id)]

    def codegen_device_loop(
        self, state: CodegenState, block_ids: list[int]
    ) -> DeviceLoopState:
        strategy = self.block_id_to_strategy[tuple(block_ids)]
        return strategy.codegen_device_loop(state)

    def compact_shape(self, shapes: ShapeLike) -> list[CompactedShape]:
        """Return physical dimensions with their logical axis and block mappings."""
        compacted_shapes = []
        for idx, shape in enumerate(shapes):
            block_idx = CompileEnvironment.current().resolve_block_id(shape)
            if block_idx is None:
                # Check if this is a symbolic expression with block sizes
                shape_str = self._get_shape_string(shape)
                compacted_shapes.append(CompactedShape(shape_str, [idx], []))
            else:
                strategy = self.block_id_to_strategy.get((block_idx,))
                if strategy is None:
                    strategy = self.block_id_to_strategy.get_any(block_idx)
                if strategy is not None:
                    block_size = strategy.block_size_var(block_idx)
                else:
                    block_size = DeviceFunction.current().block_size_var(block_idx)
                if block_size is None:
                    block_size = "1"
                compacted_shapes.append(CompactedShape(block_size, [idx], [block_idx]))
        # Unlike ``physical_dims``, this groups a flattened tile on every
        # backend.
        # TODO(jansel): we should combine size==1 dimensions of N-D tiles here
        output = []
        for group in self._dim_groups([shape.block_ids for shape in compacted_shapes]):
            shape = compacted_shapes[group[0]]
            for index in group[1:]:
                shape = shape.combine(compacted_shapes[index])
            output.append(shape)
        return output

    def _dim_groups(self, dim_block_ids: Sequence[Sequence[int]]) -> list[list[int]]:
        """``compacted_dim_groups`` over the runs of every strategy."""
        return compacted_dim_groups(
            dim_block_ids,
            [strategy.compacted_block_ids() for strategy in self.strategies],
        )

    def _get_shape_string(self, shape: SymIntLike) -> str:
        """Get string representation of a shape"""
        # Extract sympy expression
        if isinstance(shape, torch.SymInt):
            expr = _symint_sympy_expr(shape)
        elif isinstance(shape, sympy.Expr):
            expr = shape
        else:
            return self.strategies[0].fn.literal_expr(shape)

        env = CompileEnvironment.current()
        if env.codegen_name == "triton" and not isinstance(expr, sympy.Symbol):
            block_symbols, _ = find_block_size_symbols(expr)
            for block_id in block_symbols.values():
                info = env.block_sizes[block_id]
                if not info.reduction:
                    continue
                numel = env.specialize_expr(info.numel)
                # A derived shape scales the physical extent, and nothing masks
                # the lanes it adds past a padded or rolled axis's logical size.
                if (
                    isinstance(
                        self.block_id_to_strategy.get_any(block_id),
                        LoopedReductionStrategy,
                    )
                    or not isinstance(numel, (int, sympy.Integer))
                    or int(numel) != next_power_of_2(int(numel))
                ):
                    raise exc.BackendUnsupported(
                        "triton",
                        "derived tensor shapes involving a padded or rolled "
                        "reduction axis",
                    )

        # Try to map block symbols to their variable names
        mapped_expr = DeviceFunction.current().try_map_block_symbols_to_vars(expr)
        if mapped_expr is not None:
            # Use a dedicated tl.constexpr argument for any mapped shape expression.
            # This avoids emitting helper calls (e.g., triton_helpers.div_floor_integer)
            # in contexts that require compile-time constants such as tl.reshape shapes.
            df = DeviceFunction.current()
            const_name = df.new_var("_SHAPE_DIM")
            # Define on host using the original expression so origins are known.
            df.constexpr_arg_with_host_def(const_name, expr)
            return const_name

        # Fallback: use literal expression if mapping failed
        return self.strategies[0].fn.literal_expr(shape)

    def shape_str(self, shape: ShapeLike) -> str:
        return f"[{', '.join(self.shape_dims(shape))}]"

    def shape_dims(self, shape: ShapeLike) -> list[str]:
        compacted_shapes = self.compact_shape(shape)
        return [s.size_str for s in compacted_shapes]

    def one_element_block(
        self, value: ast.AST, dims: ShapeLike, shape: ShapeLike
    ) -> ast.AST | None:
        """``value``, typed with one element (``dims``: one dim or more, each
        the literal 1), as a block of the dims ``shape``: for a lowering
        that would subscript the value by its typed dims.  None for a value
        typed otherwise, and where the backend's code holds the typed dims
        (``Backend.one_element_block_expr``).
        """
        if not dims or not all(isinstance(size, int) and size == 1 for size in dims):
            return None
        text = CompileEnvironment.current().backend.one_element_block_expr(
            "{value}", self.shape_str(shape)
        )
        return None if text is None else expr_from_string(text, value=value)

    def physical_dims(self, shape: ShapeLike) -> list[list[int]]:
        """The logical dims of ``shape`` that each physical dimension holds.

        Where a flattened tile's dims share one index
        (``Backend.flattened_tile_shares_one_index``) they are one dimension,
        grouped by their blocks as in ``compact_shape``; elsewhere every dim is
        its own.
        """
        env = CompileEnvironment.current()
        if not env.backend.flattened_tile_shares_one_index():
            return [[index] for index in range(len(shape))]
        block_ids = [env.resolve_block_id(size) for size in shape]
        return self._dim_groups(
            [[] if block_id is None else [block_id] for block_id in block_ids]
        )

    def physical_keys(self, shape: ShapeLike, keys: Sequence[str]) -> list[str]:
        """``keys``, one per logical dim of ``shape``, for its physical dims:
        a flattened tile's dims share one dimension and its key.

        Where no dims share one (``Backend.flattened_tile_shares_one_index``)
        the keys are the physical ones as they are, whatever the shape:
        Pallas's pre-broadcast rewrites ``m[:, :, None]`` to ``m[:, :]`` on a
        value that keeps its trailing dim, so it has fewer keys than dims.
        """
        if not CompileEnvironment.current().backend.flattened_tile_shares_one_index():
            return [*keys]
        return [keys[dims[0]] for dims in self.physical_dims(shape)]

    def physical_dim(self, shape: ShapeLike, dim: int) -> int:
        """The physical dimension holding logical dim ``dim`` of ``shape``.

        The dims after a flattened tile move down; a negative ``dim`` gives a
        negative index.  A dim of a flattened tile has no physical dimension
        of its own: an op along it (a reduction or scan over one dim of the
        tile) is refused.
        """
        physical_dims = self.physical_dims(shape)
        user_index = dim + len(shape) if dim < 0 else dim
        for index, user_indices in enumerate(physical_dims):
            if user_index in user_indices:
                if len(user_indices) > 1:
                    raise exc.InvalidConfig(
                        f"An operation along dim {dim} of a flattened tile "
                        "needs that dim on its own physical dimension. Disable "
                        "flatten_loops for the affected tile axes."
                    )
                return index - len(physical_dims) if dim < 0 else index
        raise AssertionError(f"dim {dim} out of range for shape {[*shape]}")

    def supports_index_rank_expansion(self) -> bool:
        return all(
            strategy.supports_index_rank_expansion() for strategy in self.strategies
        )

    def current_cute_grid_execution_plans(self) -> tuple[CuTeGridExecutionPlan, ...]:
        if not self.strategies:
            return ()
        codegen = self.strategies[0].fn.codegen
        graph_info = getattr(codegen, "current_root_graph_info", None)
        if isinstance(graph_info, RootGraphInfo):
            return graph_info.cute_grid_execution_plans
        # Outside root codegen (launch-shape recovery after the body is
        # generated) every root's plans stay visible so the launch block dims
        # follow the same thread-axis order as the generated body.  Lookups
        # are scoped by block id, so the roots of a ForEach kernel never mix.
        return tuple(
            plan
            for graph in codegen.codegen_graphs
            if isinstance(graph, RootGraphInfo)
            for plan in graph.cute_grid_execution_plans
        )

    def current_cute_grid_execution_plan(
        self,
        *,
        block_ids: tuple[int, ...] | list[int] | None = None,
    ) -> CuTeGridExecutionPlan | None:
        plans = self.current_cute_grid_execution_plans()
        if not plans:
            return None
        if block_ids is not None:
            plans = tuple(
                plan for plan in plans if plan.applies_to_any_block(tuple(block_ids))
            )
        if not plans:
            return None
        return plans[0].merged_with(plans[1:])

    def _ordered_strategies_for_branch(
        self, branch: list[TileStrategy]
    ) -> list[TileStrategy]:
        """Order strategies for thread axis assignment.

        For CuTe, reduction strategies must come first (axis 0) so that
        reduction threads are within the same warp for warp-level reductions.
        """
        branch_block_ids = tuple(
            block_id for strategy in branch for block_id in strategy.block_ids
        )
        plan = self.current_cute_grid_execution_plan(block_ids=branch_block_ids)
        priorities = [
            min(
                (
                    priority
                    for block_id in strategy.block_ids
                    if (priority := plan.priority_for_block(block_id)) is not None
                ),
                default=None,
            )
            if plan is not None
            else None
            for strategy in branch
        ]
        if any(isinstance(priority, int) for priority in priorities):
            return sorted(
                branch,
                key=lambda strategy: (
                    min(
                        (
                            priority
                            for block_id in strategy.block_ids
                            if plan is not None
                            and (priority := plan.priority_for_block(block_id))
                            is not None
                        ),
                        default=1 << 30,
                    )
                    if plan is not None
                    else 1 << 30,
                    self.strategies.index(strategy),
                ),
            )
        env = CompileEnvironment.current()
        if not env.backend.reduction_axis_first():
            return branch
        reductions = [s for s in branch if isinstance(s, ReductionStrategy)]
        non_reductions = [s for s in branch if not isinstance(s, ReductionStrategy)]
        return reductions + non_reductions

    def _strategy_branches(self) -> list[list[TileStrategy]]:
        """Return strategy branches that execute mutually exclusively."""
        if len(HostFunction.current().device_ir.grid_block_ids) <= 1:
            branched = self._branch_by_control_flow()
            branches = branched if branched is not None else [self.strategies]
            return self._branch_by_tile_loops(branches)

        # Every root asks for the thread axis of every strategy, so the branches are
        # kept. The graphs and loop paths behind them are fixed, and registering a
        # strategy resets them.
        if self._root_strategy_branches is None:
            self._root_strategy_branches = self._branch_by_tile_loops(
                self._root_branches()
            )
        return self._root_strategy_branches

    def _root_branches(self) -> list[list[TileStrategy]]:
        """Each grid root's strategy and the loop strategies it runs.

        A tile loop's strategy goes to the roots whose graphs hold the loop
        (:meth:`_root_loops`).  Any other strategy (a reduction) goes by block
        id: a loop's block gets its id while its root is traced, between the
        root's grid ids and the next root's.
        """
        device_ir = HostFunction.current().device_ir
        num_grids = len(device_ir.grid_block_ids)
        grid_strategies = self.strategies[:num_grids]
        root_loops = self._root_loops()
        walked = set().union(*root_loops)
        loop_strategies = self.strategies[num_grids:]
        branches: list[list[TileStrategy]] = []
        for i, (grid_strat, (grid_max, next_min)) in enumerate(
            zip(grid_strategies, self._root_block_ranges(), strict=True)
        ):
            branch: list[TileStrategy] = [grid_strat]
            for ls in loop_strategies:
                loop = tuple(ls.block_ids)
                if (
                    loop in root_loops[i]
                    if loop in walked
                    else all(grid_max < bid < next_min for bid in loop)
                ):
                    branch.append(ls)
            branches.append(branch)
        return branches

    def _cross_root_strategies(self) -> set[TileStrategy]:
        """The loop strategies several grid roots run: loops over a block
        registered on the host, which predates every root."""
        if len(HostFunction.current().device_ir.grid_block_ids) <= 1:
            return set()
        counts = Counter(
            s for branch in self._root_branches() for s in dict.fromkeys(branch)
        )
        return {s for s, n in counts.items() if n > 1}

    def _root_loops(self) -> list[set[tuple[int, ...]]]:
        """The block ids of each tile loop in each grid root's graphs (not
        rolled reductions, whose strategies reserve their own axes)."""
        if self._root_loop_ids is None:
            graphs = self._device_function.codegen.codegen_graphs

            def loops(graph_id: int) -> Iterator[tuple[int, ...]]:
                info = graphs[graph_id]
                if isinstance(info, ForLoopGraphInfo) and not isinstance(
                    info, ReductionLoopGraphInfo
                ):
                    yield tuple(info.block_ids)
                for node in info.graph.nodes:
                    for child in control_flow_child_graph_ids(node):
                        yield from loops(child)

            self._root_loop_ids = [
                set(loops(root_id))
                for root_id in HostFunction.current().device_ir.root_ids
            ]
        return self._root_loop_ids

    def _root_block_ranges(self) -> list[tuple[float, float]]:
        """For each root loop, the open range of the block ids of its loops
        and reductions: above its grid's, below the next root's."""
        num_grids = len(HostFunction.current().device_ir.grid_block_ids)
        grid_strategies = self.strategies[:num_grids]
        return [
            (
                max(grid_strat.block_ids),
                min(grid_strategies[i + 1].block_ids)
                if i + 1 < num_grids
                else float("inf"),
            )
            for i, grid_strat in enumerate(grid_strategies)
        ]

    def shared_launch_reduction_threads(
        self,
        block_id: int,
        requested: int,
        keeps_threads: Callable[[int], bool] | None = None,
    ) -> int | None:
        """The threads of a reduction over ``block_id``, which is being added,
        in a kernel whose root loops share one launch: ``requested`` fitted to
        that launch, or ``None`` to leave the count to
        ``Backend.adjust_reduction_thread_count``.  ``keeps_threads`` tells
        whether a persistent reduction keeps a count once it plans its lanes;
        a looped one passes ``None`` and keeps any.

        Root loops and ``hl.barrier()`` phases never run in one CTA at the
        same time, so a reduction does not split the CTA's threads with
        another root's tiles and reductions.  The roots share the launch
        instead, the per-axis maximum of their thread shapes
        (:meth:`thread_block_dims`), and the reduction gets what that launch
        leaves its axis: the first axis its root's earlier reductions leave,
        since reductions come first (:meth:`thread_axis_for_strategy`).  Where
        another root already runs threads on that axis, the reduction takes
        exactly that many: a reduction narrower than its launch axis is
        refused, because the surplus lanes would join its cross-lane combine.
        So the roots' order shapes the launch: an earlier root's reduction can
        widen an axis past what a later one asks for, which then keeps its old
        budget and runs on the wider axis, every surplus thread repeating its
        work (a row sum's root widening x to 64 ahead of a softmax that asks
        for 4).
        That is the count the strategy starts from: past one warp, a
        persistent reduction walking its row in a lane loop folds its threads
        to a warp afterwards (``plan_synthetic_lanes``) and would then be
        refused on another root's wider axis, so it takes that axis only where
        ``keeps_threads`` says the count survives.

        A threaded reduction also reserves one more leading axis kernel-wide
        (:meth:`reserved_reduction_axes`), which moves every tile up one axis,
        so the count must leave the moved layout launchable: no tile may leave
        the launch's three axes (it would run as a lane loop in every thread)
        and every axis must stay within the backend's extent limits.  ``None``
        when it does not, when the reduction is narrower than its axis or
        would fold below it, when a reduction block is shared between roots
        (same-size full slices of several roots get one block id, which the
        root ranges place in one root only) beside other reduction blocks of
        any of them (its axis would then follow the reductions before it in
        each root, and the axes derived here are those of one root only;
        where it is the only one in each, it comes first in all of them, as
        in a mean over each part of a cat emitted as one root per part, whose
        threads a count against every root's tiles together, as the fallback
        makes, would leave a lane loop summing the rdim serially in each
        thread), when roots share a registered
        block size (their grids' block ids, which the ranges cannot tell
        apart), in a kernel of one root, and for layouts this does not model
        (a backend whose sections do not share axes, a collective layout
        ordering the axes, an axis past the launch's three, a second reduction
        of a root already running a threaded one: on the next axis its lane
        loops' stores would vary along the first one's threads, which the CuTe
        lane splitter refuses; full slices no reduction reduces each take an
        axis).

        A root that claims no thread of a launch axis runs its body on every
        thread of that axis: a store writes the same value from each, the
        thread barriers, placed for the whole launch, order a
        read-modify-write, and the backend holds an atomic to the leader
        thread of each launch axis its own loops do not claim, so the threads
        given to a reduction here repeat no root's atomics.

        The execution plans that lay a root out otherwise (a register tile
        puts its root's tiles below the reduction) are chosen later, once the
        strategies exist, so this sizes the reductions-first layout; the
        launch a plan leads to is checked again when the code is generated.
        """
        env = CompileEnvironment.current()
        device_ir = HostFunction.current().device_ir
        if (
            requested <= 1
            or len(device_ir.grid_block_ids) <= 1
            or not env.backend.shares_sibling_thread_axes()
            or not env.backend.reduction_axis_first()
            or self._collective_sibling_thread_axes
        ):
            return None
        ranges = self._root_block_ranges()
        index = next(
            (i for i, (low, high) in enumerate(ranges) if low < block_id < high),
            None,
        )
        # Roots over one registered block size share their grid's block ids,
        # so the ranges cannot tell their loops and reductions apart.
        if index is None or any(low >= high for low, high in ranges):
            return None
        low, high = ranges[index]
        # Same-size full slices of several roots are one block.  Where it is
        # the only reduction block of every root using it, it comes first in
        # each, so it takes the same axis of the shared launch in all of them.
        alone = all(
            self._root_reduction_block_ids[root] == {block_id}
            for root in self._roots_using(block_id)
        )
        if any(
            not low < other < high
            or not (
                self._roots_using(other) <= {index} or (other == block_id and alone)
            )
            for other in {block_id, *self._root_reduction_block_ids[index]}
        ):
            return None
        threaded = [
            strategy
            for strategy in self.strategies
            if isinstance(strategy, ReductionStrategy)
            and low < strategy.block_index < high
            and strategy.thread_axes_used()
        ]
        if threaded and self.reduced_block_ids & {
            block_id,
            *(strategy.block_index for strategy in threaded),
        }:
            return None
        axis = sum(strategy.thread_axes_used() for strategy in threaded)
        dims = self.thread_block_dims()
        if axis >= len(dims) or math.prod(dims) > MAX_THREADS_PER_BLOCK:
            return None
        reserved = self.reserved_reduction_axes()
        if axis < reserved and dims[axis] > 1:
            # Exactly another root's threads on the axis, which its lanes
            # must not fold narrower.
            threads = dims[axis]
            if (
                requested < threads
                or threads & (threads - 1)
                or (keeps_threads is not None and not keeps_threads(threads))
            ):
                return None
        else:
            threads = fit_reduction_threads(requested, math.prod(dims))
        if threads > 1:
            # The tiles sit above the reserved axes; one more reserved axis
            # moves each up by one, and the one on the last axis off the launch.
            tiles = list(dims[reserved:])
            if tiles and tiles[-1] > 1:
                return None
            moved = [*dims[:reserved], 1, *tiles[:-1]][: len(dims)]
            moved[axis] = max(moved[axis], threads)
            limits = env.backend.thread_axis_extent_limits() or ()
            if math.prod(moved) > MAX_THREADS_PER_BLOCK or any(
                extent > limit for extent, limit in zip(moved, limits, strict=False)
            ):
                return None
        return threads

    @functools.cached_property
    def reduced_block_ids(self) -> frozenset[int]:
        """The blocks a lowered reduction of the kernel reduces (a full slice
        no reduction reduces is a reduction block, not one of these)."""
        return frozenset(
            lowering.block_index
            for graph in self._device_function.codegen.codegen_graphs
            for node in graph.graph.nodes
            if isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
        )

    @functools.cached_property
    def _root_reduction_block_ids(self) -> list[frozenset[int]]:
        """For each root loop, the reduction blocks of the graphs it runs."""
        device_ir = HostFunction.current().device_ir
        graphs = self._device_function.codegen.codegen_graphs
        env = CompileEnvironment.current()
        result = []
        for root_id in device_ir.root_ids:
            reached = {
                graph_id
                for graph_id, _node in codegen_node_order(
                    graphs, [root_id], repeat_conditions=False, unreached=False
                )
            }
            result.append(
                frozenset(
                    block_id
                    for block_id in active_blocks.active_block_ids(
                        [graphs[graph_id] for graph_id in reached], (), env
                    )
                    if env.block_sizes[block_id].reduction
                )
            )
        return result

    def _roots_using(self, block_id: int) -> set[int]:
        """The indices of the root loops whose graphs use reduction block
        ``block_id``."""
        return {
            index
            for index, used in enumerate(self._root_reduction_block_ids)
            if block_id in used
        }

    def blocks_share_one_root(self, first: int, second: int) -> bool:
        """Whether reduction blocks ``first`` and ``second`` are used by one
        root loop and by no other (always, in a kernel of one root): only
        then do they run in the same CTAs and nowhere else."""
        if len(HostFunction.current().device_ir.grid_block_ids) <= 1:
            return True
        roots = self._roots_using(first)
        return len(roots) == 1 and roots == self._roots_using(second)

    def _branch_by_tile_loops(
        self, branches: list[list[TileStrategy]]
    ) -> list[list[TileStrategy]]:
        """Let sibling CuTe tile passes reuse their nesting-level axes."""
        paths = self._tile_loop_paths
        if not paths:
            return branches
        result: list[list[TileStrategy]] = []
        num_grids = len(HostFunction.current().device_ir.grid_block_ids)
        for branch in branches:
            shared = [s for s in branch if isinstance(s, ReductionStrategy)]
            for path in paths:
                if num_grids > 1 and tuple(branch[0].block_ids) != path[0]:
                    # Another root's nest (a root branch starts with its grid
                    # strategy): its loops may share strategies with this
                    # root's, but they never run in this branch.
                    continue
                nested = [
                    strategy
                    for block_ids in path
                    for strategy in branch
                    if tuple(strategy.block_ids) == block_ids
                ]
                if not nested:
                    continue
                candidate = [*nested, *shared]
                if candidate not in result:
                    result.append(candidate)
        return result

    def _branch_by_control_flow(self) -> list[list[TileStrategy]] | None:
        """Split strategies into mutually-exclusive control-flow branches.

        Handles the single-grid branch-by-pid pattern: a kernel whose body is
        ``if pid == 0: ... elif pid == 1: ...`` where each branch carries its own
        reduction (and free ``hl.arange``) over a distinct dimension. Such
        reductions never co-execute, so they may share a CUDA thread axis instead
        of each claiming a fresh one and blowing the per-block thread budget.

        Returns ``None`` (caller falls back to the single-branch default) unless
        at least one pair of reductions lives in mutually-exclusive branches.
        """
        from .device_ir import DeviceIR

        if not CompileEnvironment.current().backend.shares_sibling_thread_axes():
            return None
        red_paths = self.reduction_branch_paths()
        if len(red_paths) < 2:
            return None

        def block_path(strategy: TileStrategy) -> list[tuple[int, int]] | None:
            for block_id in strategy.block_ids:
                paths = red_paths.get(block_id)
                if paths:
                    return paths[0]
            return None

        # Collect reduction strategies that carry a branch path.
        branched_strategies = [s for s in self.strategies if block_path(s) is not None]
        if len(branched_strategies) < 2:
            return None
        # Require at least one mutually-exclusive pair, else nothing is shared.
        if not any(
            DeviceIR.branch_paths_mutually_exclusive(block_path(a), block_path(b))
            for i, a in enumerate(branched_strategies)
            for b in branched_strategies[i + 1 :]
        ):
            return None

        shared = [s for s in self.strategies if block_path(s) is None]
        # Group branched strategies so that every pair within a group can
        # co-execute (paths not mutually exclusive); distinct groups are
        # mutually exclusive and become separate branches that share axes.
        groups: list[list[TileStrategy]] = []
        for candidate in branched_strategies:
            placed = False
            for group in groups:
                if all(
                    not DeviceIR.branch_paths_mutually_exclusive(
                        block_path(candidate), block_path(member)
                    )
                    for member in group
                ):
                    group.append(candidate)
                    placed = True
                    break
            if not placed:
                groups.append([candidate])
        return [[*shared, *group] for group in groups]

    def reduction_branch_paths(self) -> dict[int, list[list[tuple[int, int]]]]:
        """``DeviceIR.reduction_block_id_branch_paths`` for this config."""
        return HostFunction.current().device_ir.reduction_block_id_branch_paths(
            self._device_function
        )

    def collective_sibling_thread_axis(self, target: TileStrategy) -> int | None:
        """The axis of a loop beside a collective matmul, above the reductions.

        ``_normalize_collective_sibling_threads`` picks the axis before the
        kernel has reduction strategies. For ``out[row] = amax(x[row, :])`` in
        a loop of its own it picks 0, which the amax takes as well: each
        thread would then compare the elements (0, 0), (1, 1), ... alone.
        """
        axis = self._collective_sibling_thread_axes.get(target)
        return None if axis is None else axis + self.reserved_reduction_axes()

    def thread_axis_for_strategy(
        self, target: TileStrategy, root_grid: TileStrategy | None = None
    ) -> int | None:
        """Return the starting thread-axis index for a strategy in its branch.

        A strategy that several roots run (their device loops over one
        registered block size) sits after each root's own grid axes, so it
        is laid out in the branch of the root whose grid is ``root_grid``,
        else of the root being generated, where it runs (``_branches_of``).

        Strategies that share their entire ``block_ids`` set with an
        earlier strategy in the branch reuse the earlier strategy's thread
        axis — they are mutually exclusive in time, so they map to the same
        hardware lane: the entries of sibling ``hl.tile`` loops over one
        registered block size in a softmax kernel (one strategy listed once
        per loop, ``_register_strategy``), and loops over the same blocks in
        another order.  Without this dedup the warp-per-row layout would
        assign one axis per inner tile loop and bury M on axis 2 or 3.

        This is the launch-side copy of the layout the kernel body emits
        (``BlockSizeTileStrategy._compute_thread_axis_offset``): a reduction
        claims an axis only when it spreads across threads, and tiles start
        above the kernel-wide reduction reservation
        (:meth:`reserved_reduction_axes`).

        A reduction that claims no axis (a single live thread on CuTe,
        ``ReductionStrategy._claims_thread_axis``) is parked on the lowest
        axis no threaded reduction of the branch (or of the kernel-wide
        reservation) holds.  It indexes with the constant 0 and records no
        thread coordinate, so sharing that axis with a tile is harmless,
        whereas sharing a threaded reduction's axis would let a lookup of the
        block's axis extent read the other reduction's threads.

        A threaded loop several grid roots run (over a block registered on the
        host) is laid out in each root's branch where sibling loops share
        thread axes (``Backend.shares_sibling_thread_axes``).  Elsewhere the
        body indexes it with one axis, so roots that would place it on
        different axes raise BackendUnsupported.
        """
        sibling_axis = self.collective_sibling_thread_axis(target)
        if sibling_axis is not None:
            return sibling_axis
        if (
            isinstance(target, PersistentReductionStrategy)
            and target._cute_axis_partner is not None
        ):
            # A sibling full-slice block indexing another's axis
            # (``CutePersistentReductionEmitter.plan_axis_partner``).
            return self.thread_axis_for_strategy(target._cute_axis_partner, root_grid)
        reserved_axes = self.reserved_reduction_axes()
        reduction_axis_first = (
            CompileEnvironment.current().backend.reduction_axis_first()
        )
        branches = self._branches_of(target, root_grid)
        if not branches:
            return None
        if (
            target.thread_axes_used() == 0
            # Where sibling loops share thread axes, each root's body lays
            # the loop out after its own grid (``_branches_of``).
            or CompileEnvironment.current().backend.shares_sibling_thread_axes()
            or target not in self._cross_root_strategies()
        ):
            return self._thread_axis_in_branch(
                target, branches[0], reserved_axes, reduction_axis_first
            )
        # The body indexes a threaded loop several roots run with one axis.
        axes = {
            self._thread_axis_in_branch(target, b, reserved_axes, reduction_axis_first)
            for b in branches
        }
        if len(axes) > 1:
            raise CompileEnvironment.current().backend.unsupported(
                f"a loop over block {target.block_ids} that several roots run "
                f"needs one thread axis, but the roots place it on axes {axes}",
            )
        return axes.pop()

    def _thread_axis_in_branch(
        self,
        target: TileStrategy,
        branch: list[TileStrategy],
        reserved_axes: int,
        reduction_axis_first: bool,
    ) -> int | None:
        """:meth:`thread_axis_for_strategy` in one branch holding *target*."""
        axis = 0
        target_axis: int | None = None
        threaded_reduction_axes: set[int] = set(range(reserved_axes))
        seen_block_id_sets: dict[tuple[int, ...], int] = {}
        plan = (
            self.current_cute_grid_execution_plan(
                block_ids=tuple(b for s in branch for b in s.block_ids)
            )
            if reserved_axes
            else None
        )
        for strategy in self._ordered_strategies_for_branch(branch):
            if (
                reserved_axes
                and not isinstance(strategy, ReductionStrategy)
                and not (
                    plan is not None
                    and any(
                        plan.disables_reduction_axis_reservation(block_id)
                        for block_id in strategy.block_ids
                    )
                )
            ):
                # Mirror ``BlockSizeTileStrategy._compute_thread_axis_offset``:
                # the body keeps the kernel-wide reduction axes reserved in
                # every branch (another root loop, an ``hl.barrier()``
                # phase, a pid branch), so a branch with fewer reductions
                # must place its tiles above them too or the launch block
                # dims would disagree with the body's axes.
                axis = max(axis, reserved_axes)
            key = tuple(sorted(strategy.block_ids))
            cached = seen_block_id_sets.get(key)
            if cached is not None:
                # Same block-id footprint as an earlier sibling —
                # they're mutually exclusive in time so they share
                # the axis.
                if strategy is target:
                    target_axis = cached
                continue
            if strategy is target:
                target_axis = axis
            seen_block_id_sets[key] = axis
            used = strategy.thread_axes_used()
            if isinstance(strategy, ReductionStrategy):
                threaded_reduction_axes.update(range(axis, axis + used))
            axis += used
        if (
            reduction_axis_first
            and isinstance(target, ReductionStrategy)
            and target.thread_axes_used() == 0
        ):
            free_axis = 0
            while free_axis in threaded_reduction_axes:
                free_axis += 1
            return free_axis
        return target_axis

    def reserved_reduction_axes(self) -> int:
        """Leading thread axes the kernel body reserves for reductions.

        One axis per reduction that spreads across threads, at least one when
        any reduction claims an axis, counted over the whole kernel (every root
        loop, ``hl.barrier()`` phase and branch).  Tiles start above them both
        in the body (``BlockSizeTileStrategy._compute_thread_axis_offset``) and
        in the launch layout (:meth:`thread_axis_for_strategy`).  ``0`` when
        the backend does not place reductions first.
        """
        if not CompileEnvironment.current().backend.reduction_axis_first():
            return 0
        reductions = [s for s in self.strategies if isinstance(s, ReductionStrategy)]
        return max(
            sum(
                1
                for s in reductions
                if s._reduction_thread_count() > 1 and s.thread_axes_used() > 0
            ),
            1 if any(s.thread_axes_used() > 0 for s in reductions) else 0,
        )

    def strategies_can_coexecute(
        self, first: TileStrategy, second: TileStrategy
    ) -> bool:
        """Whether two strategies occur in at least one common execution branch."""
        return any(
            first in branch and second in branch for branch in self._strategy_branches()
        )

    def strategies_cover_branches(
        self, target: TileStrategy, candidates: Sequence[TileStrategy]
    ) -> bool:
        """Every branch containing target also contains a candidate strategy."""
        branches = [branch for branch in self._strategy_branches() if target in branch]
        return bool(branches) and all(
            any(candidate in branch for candidate in candidates) for branch in branches
        )

    def _branches_of(
        self, target: TileStrategy, root_grid: TileStrategy | None
    ) -> list[list[TileStrategy]]:
        """The branches holding ``target``, those of the root whose grid is
        ``root_grid`` (else of the root being generated) first: in a kernel of
        several roots each branch leads with its root's grid, and device
        loops of several roots over one registered block size run on one
        strategy, which each root's body lays out after its own grid."""
        branches = [branch for branch in self._strategy_branches() if target in branch]
        device_ir = HostFunction.current().device_ir
        if len(device_ir.grid_block_ids) <= 1:
            return branches
        if root_grid is None:
            root_grid = self._current_root_grid()
            if root_grid is None:
                return branches
        return sorted(branches, key=lambda branch: branch[0] is not root_grid)

    def _block_owners(self, target_block_id: int) -> list[TileStrategy]:
        """The strategies to ask about ``target_block_id``: every strategy
        tiling it, in order, or, where several do, the one codegen runs the
        block's innermost active loop on.

        Loops of several roots can tile one block (a root's grid over a
        registered block size and another root's device loop over it, or a
        device loop over more blocks), and inside such a loop the block is
        laid out as the loop's strategy decides (a lane loop past the third
        thread axis), whatever the first strategy registered for it says.
        """
        owners = [
            strategy
            for strategy in self.strategies
            if target_block_id in strategy.block_ids
        ]
        if len(owners) > 1:
            loops = self._device_function.codegen.active_device_loops.get(
                target_block_id
            )
            if loops:
                return [loops[-1].strategy]
        return owners

    def thread_axis_for_block_id(self, target_block_id: int) -> int | None:
        """Return the launch thread axis assigned to a specific logical block id."""
        for strategy in self._block_owners(target_block_id):
            base_axis = self.thread_axis_for_strategy(strategy)
            if base_axis is None:
                return None
            local_axis_map = getattr(strategy, "_thread_axis_map", None)
            if callable(local_axis_map):
                axis_map = local_axis_map()
                if isinstance(axis_map, dict):
                    local_axis = axis_map.get(target_block_id)
                    if local_axis is not None:
                        return base_axis + local_axis
            if strategy.thread_axes_used() > 0:
                return base_axis
        return None

    def _iter_strategy_thread_axes(
        self, strategy: TileStrategy
    ) -> list[tuple[int, int, int | None, str | None]]:
        ordered_block_ids = getattr(strategy, "loop_order", None)
        if ordered_block_ids is None:
            block_id_order = list(strategy.block_ids)
        else:
            block_id_order = [strategy.block_ids[i] for i in ordered_block_ids]
        axis_map_fn = getattr(strategy, "_thread_axis_map", None)
        axis_map = axis_map_fn() if callable(axis_map_fn) else None
        total_axes = strategy.thread_axes_used()
        size_iter = iter(strategy.thread_block_sizes())
        expr_iter = iter(strategy.thread_block_size_exprs())
        result: list[tuple[int, int, int | None, str | None]] = []
        for idx, block_id in enumerate(block_id_order):
            local_axis = (
                axis_map.get(block_id, idx) if isinstance(axis_map, dict) else idx
            )
            if idx + 1 < len(block_id_order):
                next_axis = (
                    axis_map.get(block_id_order[idx + 1], local_axis + 1)
                    if isinstance(axis_map, dict)
                    else idx + 1
                )
            else:
                next_axis = total_axes
            if local_axis >= next_axis:
                continue
            expr = next(expr_iter, None)
            # ``thread_block_sizes`` lists the static extents only, while
            # ``thread_block_size_exprs`` has an entry for every thread axis
            # (an argument-sized block's is its ``_BLOCK_SIZE_n`` constant),
            # so a static size pairs with the next digit expression and a
            # symbolic expression ahead of it takes none.
            if expr is not None and not expr.isdigit():
                size = None
            else:
                size = next(size_iter, None)
            result.append((block_id, local_axis, size, expr))
        return result

    def thread_extent_for_block_id(self, target_block_id: int) -> int | None:
        """Return the live thread extent for a specific logical block id."""
        for strategy in self._block_owners(target_block_id):
            if isinstance(strategy, ReductionStrategy):
                count = strategy._reduction_thread_count()
                return count if count > 0 else None
            for block_id, _local_axis, size, _expr in self._iter_strategy_thread_axes(
                strategy
            ):
                if block_id == target_block_id:
                    return size
        return None

    def threaded_block_ids(self) -> set[int]:
        """The blocks whose elements several threads share out, in any loop over them."""
        found: set[int] = set()
        for strategy in self.strategies:
            if isinstance(strategy, ReductionStrategy):
                if strategy._reduction_thread_count() > 1:
                    found.update(strategy.block_ids)
                continue
            shared = {
                block_id
                for block_id, _axis, size, _expr in self._iter_strategy_thread_axes(
                    strategy
                )
                if size != 1
            }
            if shared and isinstance(strategy, FlattenedTileStrategy):
                # The threads walk one index, which gives those of all its blocks.
                shared.update(strategy.block_ids)
            found |= shared
        return found

    def has_surplus_threads_for_strategy(self, strategy: TileStrategy) -> bool:
        """Whether the launch may run any of a strategy's thread axes wider
        than the strategy requested.

        Mutually exclusive kernel sections (e.g. two persistent stages around
        an ``hl.barrier()``) share one launch whose block dims are the
        elementwise max across sections, so a section can execute with more
        threads on an axis than its own tile is wide.  Those surplus threads
        index past the tile, so bounds masks for the axis must not be elided.
        """
        base_axis = self.thread_axis_for_strategy(strategy)
        if base_axis is None:
            return False
        dims = self.thread_block_dims()
        for block_id, local_axis, size, _expr in self._iter_strategy_thread_axes(
            strategy
        ):
            if isinstance(strategy, PerThreadNDTileStrategy) and size is not None:
                size = strategy.thread_extent_for_masking(block_id, size)
            axis = base_axis + local_axis
            # ``size is None`` means the extent is dynamic; the static launch
            # dims cannot prove the launch matches, so keep the mask.
            if (
                size is None
                or axis >= len(dims)
                or dims[axis] > size
                or self._may_have_multigrid_surplus(size)
            ):
                return True
        return False

    def _may_have_multigrid_surplus(self, extent: int) -> bool:
        """Bound surplus without assuming branch-local axes agree globally.

        CuTe root execution plans may reserve different synthetic/reduction
        axes. The final launch follows the emitted indices, while dispatch's
        axis map is scoped to the current root. Until all emitted mappings are
        available, a grid mask can be elided only if *every* potential physical
        axis fits its extent. Equal-width roots retain mask elision.
        """
        if (
            not CompileEnvironment.current().backend.roots_may_reserve_distinct_thread_axes()
            or len(HostFunction.current().device_ir.grid_block_ids) <= 1
        ):
            return False
        return any(
            size is None or size > extent
            for strategy in self.strategies
            for _block_id, _axis, size, _expr in self._iter_strategy_thread_axes(
                strategy
            )
        )

    def has_surplus_threads_for_block_id(self, target_block_id: int) -> bool:
        """Per-block variant of :meth:`has_surplus_threads_for_strategy`.

        ``False`` for blocks that do not claim a thread axis: their index is
        uniform across the CTA, so extra launched threads only duplicate the
        owning thread's in-bounds work.
        """
        for strategy in self._block_owners(target_block_id):
            if isinstance(strategy, ReductionStrategy):
                continue
            base_axis = self.thread_axis_for_strategy(strategy)
            if base_axis is None:
                return False
            dims = self.thread_block_dims()
            for (
                block_id,
                local_axis,
                size,
                _expr,
            ) in self._iter_strategy_thread_axes(strategy):
                if block_id != target_block_id:
                    continue
                if isinstance(strategy, PerThreadNDTileStrategy) and size is not None:
                    size = strategy.thread_extent_for_masking(block_id, size)
                axis = base_axis + local_axis
                if size is None or axis >= len(dims):
                    return True
                return dims[axis] > size or self._may_have_multigrid_surplus(size)
            return False
        return False

    def thread_axis_sizes(self) -> dict[int, int]:
        dims = self.thread_block_dims()
        return {axis: size for axis, size in enumerate(dims) if size > 1}

    def _thread_extent_expr_for_block_id(self, target_block_id: int) -> str | None:
        """Return the launch-time thread extent expression for a specific block id."""
        for strategy in self._block_owners(target_block_id):
            for block_id, _local_axis, _size, expr in self._iter_strategy_thread_axes(
                strategy
            ):
                if block_id == target_block_id:
                    return expr
        return None

    def symbolic_thread_extent_expr(self, target_block_id: int) -> str | None:
        """The thread extent of a block that is only known at launch.

        ``hl.tile(n, block_size=bsz)`` with ``bsz`` an int argument of a kernel
        bound with ``static_shapes=False`` holds one element per thread on the
        host constant ``_BLOCK_SIZE_n``, which is the expression returned here;
        the static shape (:meth:`thread_block_dims`) has a one for its axis.
        ``None`` for a static extent and for a block without a thread axis.
        """
        if self.thread_extent_for_block_id(target_block_id) is not None:
            return None
        expr = self._thread_extent_expr_for_block_id(target_block_id)
        if expr is None or expr.isdigit():
            return None
        return expr

    def synthetic_thread_axes(self) -> Mapping[int, int]:
        """The thread extent of each launch axis the body claims outside the
        strategies (``Backend.synthetic_thread_axis_sizes``: on CuTe, the free
        ``hl.arange`` dims' axes)."""
        codegen = self._device_function.codegen
        return codegen.backend.synthetic_thread_axis_sizes(codegen)

    def symbolic_thread_axes(self) -> dict[int, str]:
        """The launch axes whose thread extent is only known at launch, by axis.

        Each value is the extent's expression (see
        :meth:`symbolic_thread_extent_expr`); the first block claiming an axis
        names it.
        """
        axes: dict[int, str] = {}
        for axis, _block_id, expr in self.symbolic_thread_blocks():
            axes.setdefault(axis, expr)
        return axes

    def symbolic_thread_blocks(self) -> list[tuple[int, int, str]]:
        """The blocks whose thread extent is only known at launch, each as its
        launch axis, its id and the extent's expression."""
        blocks: list[tuple[int, int, str]] = []
        for strategy in dict.fromkeys(self.strategies):
            base_axis = self.thread_axis_for_strategy(strategy)
            if base_axis is None:
                continue
            for block_id, local_axis, _size, expr in self._iter_strategy_thread_axes(
                strategy
            ):
                if (
                    expr is None
                    or expr.isdigit()
                    or self.thread_extent_for_block_id(block_id) is not None
                ):
                    continue
                blocks.append((base_axis + local_axis, block_id, expr))
        return blocks

    def _strategy_thread_axis(
        self,
        strategy: TileStrategy,
        target_block_id: int,
        root_grid: TileStrategy | None = None,
    ) -> int | None:
        """The launch thread axis ``strategy`` lays ``target_block_id`` on.

        :meth:`thread_axis_for_block_id` asks the block's first owner; the
        launch asks each strategy, as loops over a shared registered block
        size in different roots lay it out on different axes.
        """
        base_axis = self.thread_axis_for_strategy(strategy, root_grid)
        if base_axis is None:
            return None
        local_axis_map = getattr(strategy, "_thread_axis_map", None)
        if callable(local_axis_map):
            axis_map = local_axis_map()
            if isinstance(axis_map, dict):
                local_axis = axis_map.get(target_block_id)
                if local_axis is not None:
                    return base_axis + local_axis
        return base_axis if strategy.thread_axes_used() > 0 else None

    def _strategy_thread_extent(
        self, strategy: TileStrategy, target_block_id: int
    ) -> tuple[int | None, str | None]:
        """The thread extent of ``target_block_id`` under ``strategy``, and its
        launch-time expression (:meth:`_strategy_thread_axis`); a reduction's
        extent is its thread count, as in :meth:`thread_extent_for_block_id`."""
        size: int | None = None
        expr: str | None = None
        for (
            block_id,
            _local_axis,
            axis_size,
            axis_expr,
        ) in self._iter_strategy_thread_axes(strategy):
            if block_id == target_block_id:
                size, expr = axis_size, axis_expr
                break
        if isinstance(strategy, ReductionStrategy):
            count = strategy._reduction_thread_count()
            size = count if count > 0 else None
        return size, expr

    def _thread_block_dims_for_strategies(
        self,
        strategies: Iterable[TileStrategy],
        root_grid: TileStrategy | None = None,
    ) -> tuple[int, int, int]:
        dims = [1, 1, 1]
        for strategy in strategies:
            for block_id in strategy.block_ids:
                axis = self._strategy_thread_axis(strategy, block_id, root_grid)
                size = self._strategy_thread_extent(strategy, block_id)[0]
                if (
                    axis is not None
                    and size is not None
                    and size > 1
                    and axis < len(dims)
                ):
                    dims[axis] = max(dims[axis], size)
        return dims[0], dims[1], dims[2]

    def thread_block_dims(self) -> tuple[int, int, int]:
        """Compute the CUDA thread block dims from all strategies.

        When there are multiple grid entries (ForEach pattern), each branch
        is mutually exclusive and shares the same thread axes.  We compute
        per-branch dims and take the elementwise max.
        """
        branches = self._strategy_branches()
        dims = [1, 1, 1]
        for branch in branches:
            branch_dims = self._thread_block_dims_for_strategies(
                self._ordered_strategies_for_branch(branch), branch[0]
            )
            for axis, size in enumerate(branch_dims):
                dims[axis] = max(dims[axis], size)
        return dims[0], dims[1], dims[2]

    def thread_block_dim_exprs(self) -> tuple[str, str, str] | None:
        """Compute launch block dims as expressions for single-branch kernels.

        For kernels with dynamic block-size constexprs, this provides symbolic
        launch dims (e.g. ``_BLOCK_SIZE_0``) when static tracking cannot infer
        thread extents.
        """
        branches = self._strategy_branches()
        if len(branches) != 1:
            return None
        dims = ["1", "1", "1"]
        for strategy in self._ordered_strategies_for_branch(branches[0]):
            for block_id in strategy.block_ids:
                axis = self._strategy_thread_axis(strategy, block_id)
                size_expr = self._strategy_thread_extent(strategy, block_id)[1]
                if axis is None or size_expr is None:
                    continue
                if axis >= len(dims):
                    return None
                current = dims[axis]
                if current == "1":
                    dims[axis] = size_expr
                elif current != size_expr:
                    if current.isdigit() and size_expr.isdigit():
                        dims[axis] = str(max(int(current), int(size_expr)))
                    else:
                        return None
        return dims[0], dims[1], dims[2]

    def expand_str(self, shape: ShapeLike, i: int) -> str:
        if not self.supports_index_rank_expansion():
            return ""
        if len(shape) == 0 and i == 0:
            return ""
        assert 0 <= i < len(shape), f"Invalid index {i} for shape {shape}"
        compacted_shapes = self.compact_shape(shape)
        result = []
        for dim in compacted_shapes:
            if i in dim.user_indices:
                result.append(":")
            else:
                result.append("None")
        if result == [":"]:
            return ""
        return f"[{', '.join(result)}]"

    def jagged_tile_expand_str(
        self,
        src_shape: ShapeLike,
        dst_shape: ShapeLike,
        position: int,
    ) -> str:
        """Return suffix to transform src to dst using permute + None indexing.

        Examples:
            (u0, u2) -> (u0, u2, u1), position=1 => "[:, :, None]"
            (u2, u0) -> (u0, u2, u1), position=0 => ".permute(1, 0)[:, :, None]"
            (u0, u2) -> (1, u2), position=1 => ""   (u0 absorbed by dst size-1
                                              via broadcast; no transform needed)
            (u0, u2) -> (u0, u2, u2), position=2 => "[:, None, :]"

        ``src_shape`` is the shape of a jagged tile's mask: a dim for each
        tile it depends on, then the tile's own.  Each finds its place in
        ``dst_shape`` by its size.  A jagged tile can stand at several dims
        of one value, which all have its size, so the first of them would be
        found whichever the mask is wanted for.  ``position`` names the dim
        of ``dst_shape`` that the tile's own dim lies along: the other dims
        of that size are left out of the matching.
        """
        if not self.supports_index_rank_expansion():
            return ""
        if len(src_shape) == 0:
            return ""
        assert len(src_shape) <= len(dst_shape), (src_shape, dst_shape)

        env = CompileEnvironment.current()

        # Map each source dim to a unique destination dim with equal symbolic size.
        src_to_dst: list[int] = []
        used_dst: set[int] = set()
        if env.known_equal(src_shape[-1], dst_shape[position]):
            used_dst = {
                dst_i
                for dst_i, dst_dim in enumerate(dst_shape)
                if dst_i != position and env.known_equal(dst_dim, dst_shape[position])
            }
        for src_dim in src_shape:
            match: int | None = None
            for dst_i, dst_dim in enumerate(dst_shape):
                if dst_i in used_dst:
                    continue
                if env.known_equal(src_dim, dst_dim):
                    match = dst_i
                    break
            if match is None:
                # Fallback: absorb unmatched src dim into a dst size-1 slot
                # (Triton will broadcast the size-1 dim at load time).
                for dst_i, dst_dim in enumerate(dst_shape):
                    if dst_i in used_dst:
                        continue
                    if env.known_equal(dst_dim, 1):
                        match = dst_i
                        break
            assert match is not None, (
                f"Cannot map src dim {src_dim} into dst shape {dst_shape} "
                f"from src shape {src_shape}"
            )
            src_to_dst.append(match)
            used_dst.add(match)

        # Reorder source axes so they match destination axis order.
        perm = sorted(range(len(src_shape)), key=lambda src_i: src_to_dst[src_i])

        parts: list[str] = []
        if perm != list(range(len(src_shape))):
            parts.append(f".permute({', '.join(str(i) for i in perm)})")

        # Add singleton dimensions where destination has extra axes.
        keep = set(src_to_dst)
        index_parts = [":" if i in keep else "None" for i in range(len(dst_shape))]
        if not all(x == ":" for x in index_parts):
            parts.append(f"[{', '.join(index_parts)}]")

        return "".join(parts)

    def broadcast_expand_dims(
        self,
        input_shape: ShapeLike,
        output_shape: ShapeLike,
    ) -> list[str]:
        """Return subscript list to broadcast input_shape into output_shape.

        Examples:
            (bid=0,)    -> (bid=0, bid=1)    => [":", "None"]
            (bid=1,)    -> (bid=0, bid=1)    => ["None", ":"]
            (bid=0, K)  -> (bid=0, bid=1, K) => [":", "None", ":"]
        """
        if not self.supports_index_rank_expansion():
            return []
        if len(input_shape) == 0 or len(input_shape) == len(output_shape):
            return []

        env = CompileEnvironment.current()
        src_compacted = self.compact_shape(input_shape)
        dst_compacted = self.compact_shape(output_shape)

        # Map each source compacted dim to a destination compacted dim.
        src_to_dst: list[int] = []
        used_dst: set[int] = set()
        for src_dim in src_compacted:
            match: int | None = None
            src_bids = [env.canonical_block_id(bid) for bid in src_dim.block_ids]
            if src_bids:
                # Tile dim: match by canonical block_id
                for dst_i, dst_dim in enumerate(dst_compacted):
                    if dst_i in used_dst:
                        continue
                    dst_bids = [
                        env.canonical_block_id(bid) for bid in dst_dim.block_ids
                    ]
                    if src_bids == dst_bids:
                        match = dst_i
                        break
            else:
                # Non-tile dim: match by size using known_equal on the
                # original (non-compacted) shape elements.
                for dst_i, dst_dim in enumerate(dst_compacted):
                    if dst_i in used_dst:
                        continue
                    if dst_dim.block_ids:
                        continue
                    if len(src_dim.user_indices) == len(dst_dim.user_indices):
                        if all(
                            env.known_equal(input_shape[si], output_shape[di])
                            for si, di in zip(
                                src_dim.user_indices,
                                dst_dim.user_indices,
                                strict=True,
                            )
                        ):
                            match = dst_i
                            break
            if match is None:
                # Fallback: right-align unmatched non-tile dims
                for dst_i in range(len(dst_compacted) - 1, -1, -1):
                    if dst_i not in used_dst:
                        match = dst_i
                        break
            assert match is not None, (
                f"Cannot map input dim (block_ids={src_dim.block_ids}, "
                f"size={src_dim.size_str}) into output shape {output_shape} "
                f"from input shape {input_shape}"
            )
            src_to_dst.append(match)
            used_dst.add(match)

        keep = set(src_to_dst)
        result = [":" if i in keep else "None" for i in range(len(dst_compacted))]
        if all(r == ":" for r in result):
            return []
        return result

    def expand_dims_str(self, shape: ShapeLike, start_idx: int, num_dims: int) -> str:
        """Generate expansion string for multi-dimensional tensor indexers.

        For a tensor with `num_dims` dimensions starting at `start_idx` in the output
        shape, generates an indexing string that preserves those dimensions and adds
        None for all other positions.

        For example, with shape=[1, 8, 16], start_idx=0, num_dims=2:
            Returns "[:, :, None]" - preserves positions 0,1 and adds None for position 2
        """
        if not self.supports_index_rank_expansion():
            return ""
        if len(shape) == 0:
            return ""
        end_idx = start_idx + num_dims
        assert 0 <= start_idx < len(shape), (
            f"Invalid start_idx {start_idx} for shape {shape}"
        )
        assert end_idx <= len(shape), f"Invalid end_idx {end_idx} for shape {shape}"

        compacted_shapes = self.compact_shape(shape)
        result = []
        for dim in compacted_shapes:
            # Check if any of this dim's user_indices fall in our range [start_idx, end_idx)
            in_range = any(start_idx <= idx < end_idx for idx in dim.user_indices)
            if in_range:
                result.append(":")
            else:
                result.append("None")
        # If result is all colons, no expansion needed
        if all(r == ":" for r in result):
            return ""
        return f"[{', '.join(result)}]"

    def get_reduction_strategy(self, block_idx: int) -> ReductionStrategy:
        strategy = self.block_id_to_strategy[(block_idx,)]
        assert isinstance(strategy, ReductionStrategy)
        return strategy

    def user_size(self, block_index: int) -> sympy.Expr:
        """The user-visible size of the block index."""
        # This only does something special for reduction loops, only need to check for 1D loop
        strategy = self.block_id_to_strategy.get((block_index,))
        if strategy is None:
            return CompileEnvironment.current().block_sizes[block_index].symbol()
        return strategy.user_size(block_index)
