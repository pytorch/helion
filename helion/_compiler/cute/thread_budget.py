"""Thread budget validation for CuTe layout planning.

Re-exports the per-block thread limit of the shared per-thread planner
(``per_thread_planning.MAX_THREADS_PER_BLOCK`` / ``check_thread_limit``) for
the CuTe layout passes, and hosts the two register-tile admission inputs the
reduction strategies look up at call time: ``shared_memory_budget_bytes`` (the device's per-block shared memory,
opt-in when larger) and ``register_tile_shape`` (whether a scalar synthetic
reduction lane unrolls as a per-thread register tile).  Both are
``mock.patch`` seams -- the SMEM-probe tests and
``helion._testing.patch_target_facts`` patch the budget, the register-tile
tests patch the gate -- so patch them on this module, not on their callers.
"""

from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import TypeGuard

import torch

from ... import exc
from ..per_thread_planning import MAX_THREADS_PER_BLOCK
from ..per_thread_planning import check_thread_limit
from . import target_facts
from .simplify_proven_bounds import _axis_index
from .state import cute_codegen_state
from .state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from ..reduction_strategy import ReductionStrategy
    from ..tile_strategy import DeviceGridState
    from ..tile_strategy import TileStrategy

__all__ = [
    "CUTE_REGISTER_TILE_MAX_ELEMENTS",
    "CUTE_REGISTER_TILE_MAX_LIVE_VALUES",
    "MAX_REGISTERS_PER_THREAD",
    "MAX_THREADS_PER_BLOCK",
    "MAX_THREAD_BLOCK_DIMS",
    "REGISTERS_PER_SM",
    "TileAxis",
    "check_thread_block_dims",
    "check_thread_limit",
    "checked_thread_block_dims",
    "launch_axis_extents",
    "linear_thread_index",
    "record_root_read_axes",
    "refuse_row_of_ranks",
    "register_tile_shape",
    "row_of_ranks_guard",
    "row_thread_guard",
    "shared_memory_budget_bytes",
    "thread_idx_axis",
    "tile_level_axes",
    "tile_loop_thread_count",
]

# A CUDA thread can address up to 255 32-bit registers. The threads of all the CTAs on
# an SM share its register file.
MAX_REGISTERS_PER_THREAD = 255
REGISTERS_PER_SM = 65536
# CUDA's per-axis limits on a thread block: 1024 along x and y, 64 along z.
MAX_THREAD_BLOCK_DIMS = (1024, 1024, 64)
# Largest per-thread register tile (reduction lanes x vector elements) that a
# scalar synthetic reduction lane unrolls at trace time outside the one-vector
# tile wrappers (``DeviceGridState.nest_reduction_lane_outside_vector_tiles``).
# Every unrolled element of every loaded tensor stays live across the register
# tile, so wider products keep the rolled lane loop.
CUTE_REGISTER_TILE_MAX_ELEMENTS = 64
# Largest number of values one register tile keeps live across its unrolled
# element loops: the intermediates stashed for the later nests (one register
# per distinct value of every stashed name, i.e. the product of the extents of
# the loops the value depends on; a per-row value is held once per lane, a
# per-column value once per element, and the compiler merges the unrolled
# duplicates) plus the per-element accumulators of every reduction.  Three
# full tiles already approach the 255-register file; wider tiles reject the
# config instead of spilling.
CUTE_REGISTER_TILE_MAX_LIVE_VALUES = 3 * CUTE_REGISTER_TILE_MAX_ELEMENTS


def launch_axis_extents(cg: GenerateAST) -> tuple[int, ...]:
    """Include both emitted thread axes and later roots' planned axes.

    A later root can place the same reduction block on a different axis.
    The current root's reservations alone do not see that launch width.
    """
    launch = cg.launch_thread_axis_sizes()
    planned = cg.device_function.tile_strategy.thread_block_dims()
    return tuple(max(launch.get(axis, 1), size) for axis, size in enumerate(planned))


def row_thread_guard(cg: GenerateAST, strategy: ReductionStrategy) -> str | None:
    """Which threads own a full slice beside a wider sibling root.

    ``None`` if no root widens the row. The empty string if one does and the
    row's own bound is enough, since it holds the results of a top-k. With

        values, indices = torch.topk(y[s, :], 24)  # 32 columns
        out[s, :] = values

    and 32 threads, thread 9 holds ``values[9]`` and stores ``out[s, 9]``,
    although a row of 24 uses 8 threads. It must pass ``indices_3 < 24`` only.
    """
    bound = _own_threads(cg, strategy)
    if bound is not None and _holds_selected_ranks(cg, strategy.block_index):
        return ""
    return bound


def row_of_ranks_guard(cg: GenerateAST, strategy: TileStrategy) -> str | None:
    """Which threads store anything but the ranks along a row that holds them.

        values, indices = torch.topk(y[s, :], 24)  # 32 columns
        out[s, :] = values
        prefix[s, :] = torch.cumsum(z[s, :], -1)  # 24 columns

    The 8 threads of a row of 24 hold each prefix. Thread 8 adds up elements
    of its own from ``z[s, 8]`` on, and would store that over ``prefix[s, 8]``
    of thread 0.
    """
    from ..reduction_strategy import ReductionStrategy

    if isinstance(strategy, ReductionStrategy) and row_thread_guard(cg, strategy) == "":
        return _own_threads(cg, strategy)
    return None


def _own_threads(cg: GenerateAST, strategy: ReductionStrategy) -> str | None:
    """The bound of a row's own threads, or None if a launch has no others."""
    from ..host_function import HostFunction

    count = strategy._reduction_thread_count()
    if count <= 1 or len(HostFunction.current().device_ir.grid_block_ids) <= 1:
        return None
    axis = strategy._get_thread_axis()
    launch = launch_axis_extents(cg)
    if launch[axis] <= count:
        return None
    return f"cutlass.Int32(cute.arch.thread_idx()[{axis}]) < {count}"


def _holds_selected_ranks(cg: GenerateAST, block_id: int) -> bool:
    """Whether a top-k of the current root puts its ``k`` results along this row.
    A row of the same length in another root keeps its guard."""
    from ..aten_lowering import topk_args
    from ..compile_environment import CompileEnvironment
    from ..host_function import HostFunction
    from ..tile_dependency import owner_roots_by_graph_id

    env = CompileEnvironment.current()
    device_ir = HostFunction.current().device_ir
    size = env.block_sizes[block_id].size
    root = cg.current_root_graph_info
    results = [
        (info.graph_id, topk_args(node)[1])
        for info in device_ir.graphs
        for node in info.graph.find_nodes(
            op="call_function", target=torch.ops.aten.topk.default
        )
    ]
    if root is None or not results:
        return False
    owners = owner_roots_by_graph_id(device_ir)
    return any(
        device_ir.root_ids.index(root.graph_id) in owners[graph_id] and size == k
        for graph_id, k in results
    )


def refuse_row_of_ranks(cg: GenerateAST, strategy: TileStrategy, what: str) -> None:
    """Refuse an operation that needs the thread bound of a row of ranks.

        values, indices = torch.topk(y[s, :], 24)  # 32 columns
        out[s, :] = values
        hl.atomic_add(counts, [s, slice(None)], z[s, :])  # 24 columns

    The atomic would add an element once for each thread that repeats it:
    of a row of 24 on 8 threads, threads 8 to 23 hold ranks. From an exchange
    through shared memory they would read a zero back and store it over the
    element of thread 0.
    Loads and pointwise operations, the view of a computed bool among them,
    give the same value on each of them, and stores of a scan leave them out
    (``row_of_ranks_guard``).
    ``_reject_multi_root_reduction_surplus`` refuses reductions over the row in
    a kernel without an MMA.
    """
    from ..reduction_strategy import ReductionStrategy

    if isinstance(strategy, ReductionStrategy) and row_thread_guard(cg, strategy) == "":
        raise exc.BackendUnsupported(
            "cute",
            f"{what} on a row that also holds the results of a top-k, in a "
            "launch that another loop makes wider than the row",
        )


def thread_idx_axis(node: ast.AST) -> int | None:
    """The axis of a ``cute.arch.thread_idx()[k]`` subscript, else ``None``."""
    return _axis_index(node, "thread_idx")


def is_leader_test(node: ast.AST) -> TypeGuard[ast.Compare]:
    """Whether ``node`` is ``cute.arch.thread_idx()[k] == 0``, which holds for the first
    thread along the axis alone (``atomic_ops._cute_leader_predicate``)."""
    return (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], ast.Eq)
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value == 0
        and thread_idx_axis(node.left) is not None
    )


def referenced_thread_axes(statements: Iterable[ast.AST]) -> list[int]:
    """The axis of every ``cute.arch.thread_idx()[axis]`` in ``statements``.

    A structural walk with ``thread_idx_axis`` (a subscript of the bare call
    by an integer literal in ``range(3)``). An axis may be reported more than
    once; the callers take maxima or sets.
    """
    return [
        axis
        for statement in statements
        for node in ast.walk(statement)
        if (axis := thread_idx_axis(node)) is not None
    ]


def linear_thread_index(
    axis_sizes: dict[int, int],
    cast_index: Callable[[str], str],
    *,
    cast_strides: bool = True,
) -> str:
    """Linearize physical thread axes in CUDA order, preserving the index ABI."""
    terms = []
    stride = 1
    for axis, size in sorted(axis_sizes.items()):
        term = cast_index(f"cute.arch.thread_idx()[{axis}]")
        if stride != 1:
            extent = cast_index(str(stride)) if cast_strides else str(stride)
            term = f"({term}) * {extent}"
        terms.append(term)
        stride *= size
    return " + ".join(terms) if terms else cast_index("0")


class TileAxis(NamedTuple):
    """One axis of a tile loop level, as :func:`tile_level_axes` reads it."""

    block_id: int
    size: int
    # The configured thread count; ``0`` (auto) gives each element a thread.
    threads: int

    @property
    def extent(self) -> int:
        """The threads the axis asks for: its count or, auto, its size."""
        return self.threads if self.threads > 0 else self.size


def tile_level_axes(
    level: Sequence[int],
    order: Iterable[int],
    size_and_threads: Callable[[int], tuple[int, int] | None],
    seen: set[int],
) -> list[TileAxis]:
    """The axes of ``level``, the block ids of one ``hl.tile`` on a tile loop
    path (``loop_nesting.tile_loop_paths``), in its loop ``order`` (positions
    in ``level``), the order in which they take the launch's thread axes.

    ``size_and_threads(block_id)`` gives a block's size and configured thread
    count, or ``None`` for a block that takes neither threads nor lanes (a
    reduction, a boundary-only grid block, a size not known statically).  A
    block in ``seen`` (an enclosing level of the path walked it) is skipped
    and every other one added.  :func:`tile_loop_thread_count` and the
    autotuner's thread repair and elements-per-thread shrink
    (``CuteConfigGenerationExtension``) walk the levels through here and each
    place the axes on the launch by their own rule.
    """
    axes: list[TileAxis] = []
    for position in order:
        block_id = level[position]
        if block_id in seen:
            continue
        seen.add(block_id)
        value = size_and_threads(block_id)
        if value is not None:
            axes.append(TileAxis(block_id, *value))
    return axes


def tile_loop_thread_count(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    graphs: Sequence[GraphInfo],
    config: Config,
    *,
    inactive_block_ids: set[int] | frozenset[int] = frozenset(),
) -> int:
    """Estimate the launch budget for the configured non-reduction tiles.

    Sibling loops reuse a hardware axis; nested loops multiply the budget.
    The launch must accommodate the maximum extent of *each* axis across
    paths, which can exceed the largest individual path's thread count.
    """
    from .loop_nesting import tile_loop_paths

    def size_and_threads(block_id: int) -> tuple[int, int] | None:
        info = env.block_sizes[block_id]
        if block_id in inactive_block_ids or info.reduction:
            return None
        size = info.from_config(config)
        if not isinstance(size, int):
            return None
        threads = env.config_spec.num_threads.config_get(
            config.num_threads, block_id, 0
        )
        return size, int(threads)

    launch_extents: list[int] = []
    for path in tile_loop_paths(device_ir, graphs):
        extents: list[int] = []
        seen: set[int] = set()
        for block_ids in path:
            order = env.config_spec.loop_orders.config_get_for_tile(
                config.loop_orders, block_ids
            ) or range(len(block_ids))
            extents.extend(
                axis.extent
                for axis in tile_level_axes(block_ids, order, size_and_threads, seen)
                if axis.extent > 1
            )
        # A launch has three thread axes; tiles beyond them run as single
        # thread lane loops (``PerThreadNDTileStrategy`` demotes them) and
        # add no threads.
        del extents[3:]
        for axis, extent in enumerate(extents):
            if axis == len(launch_extents):
                launch_extents.append(extent)
            else:
                launch_extents[axis] = max(launch_extents[axis], extent)
    return math.prod(launch_extents)


def check_thread_block_dims(dims: Sequence[int], *, context: str = "") -> None:
    """Raise ``BackendUnsupported`` for a launch shape CUDA cannot start.

    A thread block is limited along each axis (1024, 1024, 64) as well as in
    total (:func:`check_thread_limit`); a config whose thread counts land a
    wide tile axis on z (``num_threads=[2, 128]`` launching ``block=(1, 2,
    128)``) passed the total and failed at launch with
    ``cudaErrorInvalidValue``.  Every ``block=(x, y, z)`` the backend emits
    goes through here, except the symbolic shape a kernel argument sizes,
    which the host wrapper checks at launch through
    :func:`checked_thread_block_dims`.
    """
    from ..compile_environment import CompileEnvironment

    for axis, (size, limit) in enumerate(zip(dims, MAX_THREAD_BLOCK_DIMS, strict=True)):
        if size > limit:
            backend_name = CompileEnvironment.current().backend.name
            raise exc.BackendUnsupported(
                backend_name,
                f"thread block axis {axis} of {context or tuple(dims)} exceeds "
                f"the launch limit of {limit}",
            )
    check_thread_limit(math.prod(dims), context=context or str(tuple(dims)))


def checked_thread_block_dims(dims: Sequence[int]) -> tuple[int, int, int]:
    """Validate a launch shape only known at launch time and hand it back.

    A thread extent that is a kernel argument (``hl.tile(n, block_size=bsz)``
    with ``bsz`` an int argument) renders the launch shape symbolically, so
    :func:`check_thread_block_dims` cannot see it at codegen; the host wrapper
    wraps that ``block=`` tuple in this call instead.  It runs outside any
    compile environment, so the backend is spelled out.
    """
    x, y, z = (int(dim) for dim in dims)
    for axis, (size, limit) in enumerate(
        zip((x, y, z), MAX_THREAD_BLOCK_DIMS, strict=True)
    ):
        if size > limit:
            raise exc.BackendUnsupported(
                "cute",
                f"thread block axis {axis} of {(x, y, z)} exceeds the launch "
                f"limit of {limit}",
            )
    if x * y * z > MAX_THREADS_PER_BLOCK:
        raise exc.BackendUnsupported(
            "cute", f"thread block too large for cute kernel: {(x, y, z)}"
        )
    return x, y, z


def record_root_read_axes(
    codegen: GenerateAST, grid_state: DeviceGridState, body: list[ast.AST]
) -> None:
    """Record the launch axes the root loop ``grid_state`` reads with their
    thread extents (``CuteCodegenState.root_read_axis_sizes``): its index
    setup in the
    statement list that receives the body, the body, the lane setup and
    the prefix and suffix around the lane loops."""
    statements: list[ast.AST] = [
        *(grid_state.hoist_parent_statements or ()),
        *grid_state.outer_prefix,
        *grid_state.lane_setup_statements,
        *body,
        *grid_state.outer_suffix,
    ]
    read_axes = set(referenced_thread_axes(statements))
    cute_codegen_state(codegen).root_read_axis_sizes.append(
        {
            axis: size
            for axis, size in grid_state.root_axis_sizes.items()
            if axis in read_axes
        }
    )


def shared_memory_budget_bytes(device: torch.device | None = None) -> int:
    """The per-block shared memory budget (opt-in when larger) of ``device``:
    by default the device of the kernel being compiled, which is the one its
    blocks run on.  Read through this module at call time: tests patch it
    here.

    A kernel whose tensors are on no CUDA device (a CPU bind) takes the
    nonzero capacity that a device model gives that device: the per-CTA
    capacity of ``target_facts``, read through that module, which only a
    model sets to more than 0 for a device that is not a CUDA one
    (``patch_target_facts``, which ``cute_codegen.cpu_target`` installs).
    Without a model, or under one of capacity 0 (the probe's unpatched
    answer for such a device, which the budget cannot tell from none), it
    takes the current CUDA device's budget, and 0 when the process has no
    CUDA device.  Whether it has one is asked of ``torch.cuda.device_count``,
    as ``torch.cuda.is_available`` is what the CPU-bind fixtures mock false
    (``cute_codegen.mock_cuda_unavailable``), on hosts with a GPU too."""
    if device is None:
        from ..compile_environment import CompileEnvironment

        device = CompileEnvironment.current().device
    if device.type != "cuda":
        modelled = target_facts.per_cta_smem_capacity_bytes(device)
        if modelled or torch.cuda.device_count() == 0:
            return modelled
    props = torch.cuda.get_device_properties(
        device if device.type == "cuda" else torch.cuda.current_device()
    )
    default_shared = int(props.shared_memory_per_block)
    optin_shared = int(getattr(props, "shared_memory_per_block_optin", 0) or 0)
    return max(default_shared, optin_shared)


def register_tile_shape(fn: DeviceFunction, block_index: int, lane_extent: int) -> bool:
    """Whether a scalar synthetic reduction lane of ``lane_extent`` over
    reduction block ``block_index`` can nest outside the tile lane loops of
    ``fn`` as a per-thread register tile.

    Mirrors ``DeviceGridState.nest_reduction_lane_outside_vector_tiles`` from
    the tile strategies' construction-time state: every tile block that has a
    lane loop must be vectorized with one V-wide fragment per thread (elements
    per thread == V), at least one such block must exist, no matmul lowering
    may replace the lane bodies, the unrolled per-thread element count stays
    within ``CUTE_REGISTER_TILE_MAX_ELEMENTS``, the device IR admits the
    reduction block (``ConfigSpec.cute_register_tile_reduction_blocks``) and no
    earlier pass over this kernel rejected the register tile
    (``CuteEnvState.register_tile_disabled``).
    """
    from ..compile_environment import CompileEnvironment
    from ..tile_strategy import PerThreadFlattenedTileStrategy
    from ..tile_strategy import PerThreadNDTileStrategy

    env = CompileEnvironment.current()
    if (
        cute_env_state(env).register_tile_disabled
        or env.config_spec.matmul_facts
        or block_index not in env.config_spec.cute_register_tile_reduction_blocks
    ):
        return False
    unrolled = lane_extent
    found = False
    for strategy in fn.tile_strategy.strategies:
        if isinstance(strategy, PerThreadFlattenedTileStrategy):
            if strategy._lane_var is None:
                continue
            vec_width = strategy.lane_context(strategy.block_ids[-1]).vec_width
            if vec_width <= 1 or strategy._elements_per_thread != vec_width:
                return False
            unrolled *= vec_width
            found = True
            continue
        if not isinstance(strategy, PerThreadNDTileStrategy):
            continue
        for block_id in strategy._lane_var_by_block:
            vec_width = strategy.lane_context(block_id).vec_width
            if (
                vec_width <= 1
                or strategy._elements_per_thread_for_block(block_id) != vec_width
            ):
                return False
            unrolled *= vec_width
            found = True
    return found and unrolled <= CUTE_REGISTER_TILE_MAX_ELEMENTS
