"""Computed fragments held in registers: ``cute_fragment_register_lanes``.

The computed-fragment owner stages every value in shared memory: each phase
walks its elements over the threads of the block, stores them and waits at a
barrier.  A recurrence that updates a matrix and sums it along one of its own
axes in every step (a delta rule, a conjugate-gradient solver) then spends its
time on barriers and on sums that one thread computes alone.

This layout holds the values in registers instead.  Every axis of the root is
spread over the lanes of a warp, the warps of the block and the slots of a lane
(``register_layout.py``).  A pointwise operation visits a lane's own slots; a
reduction adds the slots, shuffles over the lanes of its axis and exchanges
partial results over its warps in shared memory; a value that some reader walks
along another axis, or reads at a computed coordinate, is published there whole.
Barriers separate only the accesses of those that need it
(:func:`place_barriers`).

The root is walked twice.  The first walk emits nothing: it reads every recipe
once and records which coordinates each held value is read at.  The second walk
follows the plan made from that record.  Both walks run the ordinary fragment
lowering, whose recipes already map the coordinates of views, broadcasts and
host windows, so the layout follows from the reads instead of a second analysis.

The value of the knob is the number of lanes that enumerate the axis the root
reduces most; the remaining lanes and the block's warps
(``cute_fragment_threads``) enumerate the axis next to it.  ``AUTO`` compares these
layouts by what they cost.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from dataclasses import replace
import itertools
import math
from typing import TYPE_CHECKING
from typing import TypeAlias
from typing import cast

import torch
from torch._inductor.ir import Reduction
from torch.fx import Node

from ... import exc
from ...language import _tracing_ops
from ...language import matmul_ops
from ...language import memory_ops
from ...language import scan_ops
from ...language import tile_ops
from ...language import view_ops
from ...runtime.config import Config
from ..ast_extension import clone_ast
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..compile_environment import FixedBlockSizeSource
from ..compile_environment import _to_sympy
from ..device_ir import ForLoopGraphInfo
from ..device_ir import RootGraphInfo
from ..device_ir import reachable_graphs
from ..inductor_lowering import PointwiseLowering
from ..inductor_lowering import ReductionLowering
from ..inductor_lowering import SympyExprLowering
from ..matmul_utils import _compute_out_dtype
from . import target_facts
from ._ast_pass_utils import is_constexpr_range
from .autotune.heuristics.cute_fragment_reduction import (
    fragment_index_reduction_supported,
)
from .autotune.heuristics.cute_fragment_reduction import (
    fragment_warp_reduction_supported,
)
from .autotune.heuristics.cute_fragment_register_lanes import AUTO
from .autotune.heuristics.cute_fragment_register_lanes import KEY as LANES_KEY
from .autotune.heuristics.cute_fragment_register_lanes import OFF
from .autotune.heuristics.cute_fragment_threads import KEY as THREADS_KEY
from .computed_fragment import FragmentCompiler
from .computed_fragment import fragment_destinations_are_disjoint
from .computed_fragment import fragment_layouts_supported
from .fragment_context import DirectStoreSink
from .fragment_context import Fragment
from .fragment_context import HostTensor
from .fragment_context import _loop_carry_slots
from .fragment_context import _resolve
from .fragment_domain import render_ownership
from .fragment_dot import _dot_output_domain
from .fragment_epilogue import lane_instruction_operands
from .fragment_memory import masks_whole_rows
from .fragment_storage import aligned_shared_bytes
from .fragment_vector_io import contiguous_packet_lanes
from .matmul_utils import cute_narrowed_product_dtype
from .matmul_utils import cute_scalar_reduction_dtype
from .register_layout import ANYWHERE
from .register_layout import LANE_WORDS
from .register_layout import LANES
from .register_layout import AxisPlan
from .register_layout import AxisReduction
from .register_layout import AxisTrace
from .register_layout import HeldRead
from .register_layout import HeldValue
from .register_layout import RegisterLayoutRefused
from .register_layout import Spread
from .register_layout import choose_axes
from .register_layout import named_plan
from .register_loads import host_load_is_readonly

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from .fragment_domain import OwnershipMask

# A loop whose trip count is only known at launch counts as this many.
_UNKNOWN_TRIPS = 16
# The element statements one lane may unroll into; past it the DSL takes
# minutes to trace a program.
_MAX_UNROLLED = 1 << 14
# What a lane loads ahead of the trips of a loop, and what these trips compute, at most:
# 32 trips of a Viterbi decoder took a program of 27,000 instructions for one of 1,056.
_WORDS_AHEAD = 96
_ELEMENTS_AHEAD = 384
# A product with an axis of at most this many elements needs no tensor cores.
_SMALL_AXIS = 16
# The words of its largest value that a lane of a first configuration holds.
_SEED_WORDS = 64
#: See ``held_values``.
HeldValues: TypeAlias = "tuple[tuple[int, tuple[int, ...]], ...]"

_CASTS = frozenset(
    {
        torch.ops.aten._to_copy.default,
        torch.ops.prims.convert_element_type.default,
    }
)
# A value of so many operations that is read twice is held: in
# ``key = torch.where(key == best, low, key)`` each step reads the last one twice.
_REPEATED_OPERATIONS = 2
# What the fragment lowering evaluates per element without a phase of its own.
_RECIPES = (FragmentCompiler._HOST_MEMORY_FREE_TARGETS | _CASTS) - {
    matmul_ops.dot,
    scan_ops._associative_scan,
    torch.ops.aten.view.dtype,
}
# The recipes that pass on the elements of their first operand.
_VIEWS = frozenset(
    {
        view_ops.subscript,
        torch.ops.aten.alias.default,
        torch.ops.aten.clone.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.view.default,
        torch.ops.aten._unsafe_view.default,
    }
)


def _lanes_exchange_stores(env: CompileEnvironment, graphs: list[GraphInfo]) -> bool:
    """Whether a loop may store to one address from different lanes on two trips.

    A lane stores the elements at its own coordinates.  An index tensor can map
    them to other elements on each trip, and so does the tile of an inner loop
    whose start depends on the outer one.  Two elements can have one address in
    a tensor whose own strides overlap.
    """
    by_id = {info.graph_id: info for info in graphs}

    def visit(info: GraphInfo, in_loop: bool, moving: frozenset[int]) -> bool:
        for node in info.graph.nodes:
            if _tracing_ops.is_for_loop_target(node.target):
                body = by_id[cast("int", node.args[0])]
                assert isinstance(body, ForLoopGraphInfo)
                starts = cast("list[object]", node.args[1])
                moved = moving | {
                    block
                    for block, start in zip(body.block_ids, starts, strict=True)
                    if in_loop and not isinstance(start, int)
                }
                if visit(body, True, moved):
                    return True
            elif node.target is memory_ops.store and in_loop:
                tensor = cast("Node", node.args[0]).meta["val"]
                if not env.layout_is_non_overlapping(tensor):
                    return True
                for index in cast("list[object]", node.args[1]):
                    value = index.meta["val"] if isinstance(index, Node) else index
                    if (
                        value.ndim > 0
                        if isinstance(value, torch.Tensor)
                        else env.resolve_block_id(value) in moving
                    ):
                        return True
        return False

    return any(
        visit(info, False, frozenset())
        for info in graphs
        if isinstance(info, RootGraphInfo)
    )


def _stores_apart(env: CompileEnvironment, first: Node, second: Node) -> bool:
    """Whether two stores to one tensor differ in a constant subscript."""
    tensor = cast("Node", first.args[0]).meta["val"]
    subscripts = [
        [index for index in cast("list[object]", node.args[1]) if index is not None]
        for node in (first, second)
    ]
    return env.layout_is_non_overlapping(tensor) and any(
        type(a) is int and type(b) is int and a != b and min(a, b) >= 0
        for a, b in zip(*subscripts, strict=False)
    )


def _small_product(env: CompileEnvironment, node: Node) -> bool:
    """Whether an ``hl.dot`` takes few multiply-adds for each element of its operands:
    one of its axes is no wider than a tile of the tensor cores, whatever the config."""
    left, right = (
        cast("torch.Tensor", cast("Node", operand).meta["val"])
        for operand in node.args[:2]
    )
    value = cast("torch.Tensor", node.meta["val"])
    if any(
        dtype not in (torch.float32, torch.bfloat16, torch.float16)
        for dtype in (left.dtype, right.dtype, value.dtype)
    ):
        return False
    tiles = {*env.config_spec.block_sizes.valid_block_ids()}
    return any(
        env.resolve_block_id(extent) not in tiles
        and (size := _fixed_width(env, extent)) is not None
        and size <= _SMALL_AXIS
        for extent in (left.shape[-2], left.shape[-1], right.shape[-1])
    )


def _fixed_width(
    env: CompileEnvironment, extent: int | torch.SymInt, *, or_loop: bool = False
) -> int | None:
    """The width of an axis that no option of the config gives one, where it is static: a
    whole axis, or a tile of the ``block_size`` that the user wrote.  A tile of ``2 * size``
    with a tunable ``size`` has none, and with ``or_loop`` that of its whole loop."""
    widths: list[object] = [extent]
    if (block := env.resolve_block_id(extent)) is not None:
        info = env.block_sizes[block]
        source = info.block_size_source
        widths = [info.size]
        if isinstance(source, FixedBlockSizeSource):
            # (A tile can have a fixed width over a length that only the launch knows, and
            # the step of an ``hl.grid`` is no width.)
            widths = [source.value, info.size] if or_loop else [source.value]
            widths = [] if source.grid_step else widths
    for width in widths:
        if isinstance(width, (int, torch.SymInt)):
            expression = env.specialize_expr(_to_sympy(width))
            if expression.is_number:
                return int(expression)
    return None


def register_layout_supported(
    env: CompileEnvironment, graphs: list[GraphInfo], *, allow_unbound: bool = False
) -> bool:
    """Whether every operation of a root can hold its values in registers.

    A lane loads and stores its own elements without waiting for the others, so
    no load may read what the root writes, no two stores may overlap, and a
    store in a loop has to give an element to the same lane on every trip.
    """
    reductions = 0
    stores: dict[str, list[Node]] = {}
    for info in reachable_graphs(graphs):
        # (Jagged tiles have bounds of their own in every row.)
        if isinstance(info, ForLoopGraphInfo) and any(
            map(env.is_jagged_tile, info.block_ids)
        ):
            return False
        for node in info.graph.nodes:
            if node.op == "placeholder":
                continue
            if node.op == "output":
                # A carry of booleans would need a register tensor of them.
                if any(
                    isinstance(value := source.meta.get("val"), torch.Tensor)
                    and value.dtype == torch.bool
                    for source in node.all_input_nodes
                ):
                    return False
                continue
            target = node.target
            lowering = node.meta.get("lowering")
            if isinstance(lowering, ReductionLowering):
                if not (
                    fragment_warp_reduction_supported(node)
                    or fragment_index_reduction_supported(node)
                ):
                    return False
                reductions += 1
            elif target is matmul_ops.dot:
                if not _small_product(env, node):
                    return False
                reductions += 1
            elif target is memory_ops.load:
                source = node.args[0]
                # (A stack of tensors is a pair: an example and a table of pointers.)
                if not isinstance(source, Node):
                    return False
                # (Of a value of the root, as ``r.index[:, None]``, it is a view.)
                if (
                    source.target is _tracing_ops._host_tensor
                    and not host_load_is_readonly(
                        node, env, graphs, allow_unbound=allow_unbound
                    )
                ):
                    return False
            elif target is memory_ops.store:
                source = node.args[0]
                if (
                    not isinstance(source, Node)
                    or source.target is not _tracing_ops._host_tensor
                ):
                    return False
                others = stores.setdefault(cast("str", source.args[0]), [])
                if not all(_stores_apart(env, node, other) for other in others):
                    return False
                others.append(node)
            elif _tracing_ops.is_for_loop_target(target):
                if not all(
                    isinstance(value, torch.Tensor) for value in node.meta["val"]
                ):
                    return False
            elif not (
                target in _RECIPES
                or isinstance(lowering, (PointwiseLowering, SympyExprLowering))
                or lane_instruction_operands(node) is not None
            ):
                return False
    return (
        reductions > 0
        and not _lanes_exchange_stores(env, graphs)
        and fragment_destinations_are_disjoint(env, graphs, allow_unbound=allow_unbound)
    )


def _whole_axes(
    env: CompileEnvironment, value: torch.Tensor
) -> tuple[int, tuple[int, ...]]:
    """The bytes of ``value`` along the axes that no option of the config gives a width,
    and the blocks that are the other axes."""
    tiles = {*env.config_spec.block_sizes.valid_block_ids()}
    size, blocks = value.dtype.itemsize, []
    for extent in value.shape:
        block = env.resolve_block_id(extent)
        if block in tiles:
            blocks.append(block)
        else:
            size *= _fixed_width(env, extent, or_loop=True) or 1
    return size, tuple(blocks)


def _reduced_operands(
    env: CompileEnvironment, graphs: list[GraphInfo]
) -> Iterator[HeldValues]:
    """The operands of each reduction and product of a root, as ``held_values``."""
    for info in graphs:
        for node in info.graph.nodes:
            if (
                not isinstance(node.meta.get("lowering"), ReductionLowering)
                and node.target is not matmul_ops.dot
            ):
                continue
            operands = [
                _whole_axes(env, value)
                for source in node.all_input_nodes
                if isinstance(value := source.meta.get("val"), torch.Tensor)
            ]
            yield tuple(operands)


def held_values(env: CompileEnvironment, graphs: list[GraphInfo]) -> HeldValues:
    """What the lanes of a root keep from one use to the next: the bytes along the axes that
    no option of the config gives a width, and the blocks that are the other axes.

    Those are the values that it loads, that it reduces to and that it computes for several
    readers.  A reduction takes what has one reader as it comes: the pairs of a row's
    elements that a sum compares, say."""
    return tuple(
        dict.fromkeys(
            _whole_axes(env, value)
            for info in graphs
            for node in info.graph.nodes
            if isinstance(value := node.meta.get("val"), torch.Tensor)
            and value.dtype != torch.bool
            and (
                node.target is memory_ops.load
                or isinstance(node.meta.get("lowering"), ReductionLowering)
                or (
                    len(node.users) > 1
                    and isinstance(node.meta.get("lowering"), PointwiseLowering)
                )
            )
        )
    )


def tiles_of_every_reduction(
    env: CompileEnvironment, graphs: list[GraphInfo]
) -> frozenset[int]:
    """The blocks that each reduction and product of a root runs over: two tiles of one
    of them have no such work in common."""
    shared = [
        frozenset(block for _size, blocks in operands for block in blocks)
        for operands in _reduced_operands(env, graphs)
    ]
    return frozenset.intersection(*shared) if shared else frozenset()


def words_of_largest(
    values: HeldValues, block_size: Callable[[int], int | None]
) -> int:
    """The registers of the largest of ``values`` over all lanes."""
    return max(
        (
            -(-size * math.prod(block_size(block) or 1 for block in blocks) // 4)
            for size, blocks in values
        ),
        default=0,
    )


def a_lane_may_hold(
    values: HeldValues, block_size: Callable[[int], int | None], threads: int
) -> bool:
    """Whether the registers of a lane can hold its share of the largest of ``values``,
    where the lanes of a block of ``threads`` share it evenly."""
    return words_of_largest(values, block_size) <= threads * LANE_WORDS


def block_threads_for(
    env: CompileEnvironment,
    graphs: list[GraphInfo],
    block_size: Callable[[int], int | None],
    choices: Sequence[int],
) -> int:
    """The smallest block whose lanes hold the largest value of a root."""
    words = words_of_largest(held_values(env, graphs), block_size)
    return next((n for n in sorted(choices) if n * _SEED_WORDS >= words), max(choices))


def hoist_loads(graph: torch.fx.Graph) -> None:
    """Issue a body's loads before its first operation.

    A recurrence step that loads its operands as it reaches them waits for the
    memory once per operand.  The loads read nothing the root writes, so only
    the subscripts they use have to stay ahead of them.
    """
    header = (
        _tracing_ops._get_symnode,
        _tracing_ops._host_tensor,
        _tracing_ops._new_var,
        tile_ops.tile_begin,
        tile_ops.tile_end,
        tile_ops.tile_id,
        torch.ops.aten.sym_size.int,
    )
    ready: set[Node] = set()
    anchor: Node | None = None
    for node in list(graph.nodes):
        ahead = (
            node.op == "placeholder"
            or node.target in header
            or node.target is memory_ops.load
        ) and all(source in ready for source in node.all_input_nodes)
        if not ahead:
            anchor = anchor or node
            continue
        ready.add(node)
        if anchor is not None:
            anchor.prepend(node)


@dataclass(frozen=True)
class RegisterTile:
    """A held value: its register tensor and the variables of its dimensions."""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    variables: tuple[int | None, ...]


class RegisterFragmentCompiler(FragmentCompiler):
    """The fragment lowering over registers: a trace without ``plan``, code with it."""

    def __init__(
        self,
        cg: GenerateAST,
        graphs: list[GraphInfo],
        trace: RegisterFragmentCompiler | None = None,
        plan: AxisPlan | None = None,
    ) -> None:
        super().__init__(cg, graphs)
        self.trace = AxisTrace()
        self.plan = plan
        # The variables each layout-free value was read at in the first walk.
        self.wanted = trace.trace.copies if trace is not None else []
        self.weight = 1
        self.unrolled = 0
        # The loads of the current loop that read nothing an earlier trip computed,
        # their statements and the registers that they fill.
        self.independent: set[Node] = set()
        self.loading: list[ast.AST] = []
        self.loaded_words = 0
        self.held_words = 0
        self.register_names: set[str] = set()
        # A coordinate's variable (trace), or its axis and slot (code).
        self.at: dict[str, int | tuple[int, str]] = {}
        self.sizes: dict[str, int] = {}
        self.origins: dict[int, str] = {}
        self.tiles: dict[int, RegisterTile] = {}
        self.shared: dict[int, str] = {}
        self.kept = self.kept_nodes()

    # -- which recipes are evaluated once ---------------------------------

    def kept_nodes(self) -> set[Node]:
        """Pointwise values that several readers or a broadcast would repeat."""

        def elements(node: Node) -> int:
            fake = node.meta.get("val")
            return (
                math.prod(self.shape(fake.shape))
                if isinstance(fake, torch.Tensor)
                else 1
            )

        def broadcast(node: Node, size: int) -> bool:
            for user in node.users:
                if user.op == "output" or isinstance(
                    user.meta.get("lowering"), ReductionLowering
                ):
                    continue
                # (An element of an operand meets every row or column of the other.)
                if user.target is matmul_ops.dot:
                    return True
                if elements(user) > size:
                    return True
                if user.target in _VIEWS | _CASTS and broadcast(user, size):
                    return True
            return False

        kept: set[Node] = set()
        # The operations that a read of each value repeats.
        repeated: dict[Node, int] = {}
        for info in self.graphs:
            for node in info.graph.nodes:
                lowering = node.meta.get("lowering")
                fake = node.meta.get("val")
                if not isinstance(fake, torch.Tensor):
                    continue
                pointwise = isinstance(lowering, PointwiseLowering) and not isinstance(
                    lowering, ReductionLowering
                )
                if pointwise or node.target in _RECIPES:
                    repeated[node] = (node.target not in _VIEWS) + sum(
                        repeated.get(source, 0)
                        for source in node.all_input_nodes
                        if source not in kept
                    )
                if fake.dtype == torch.bool:
                    continue
                if (
                    pointwise
                    and node.target not in _RECIPES
                    and (len(node.users) > 1 or broadcast(node, elements(node)))
                ) or (
                    node.target not in _VIEWS
                    and len(node.users) > 1
                    and repeated.get(node, 0) >= _REPEATED_OPERATIONS
                ):
                    kept.add(node)
        return kept

    # -- walks ------------------------------------------------------------

    def origin(self, axis: int) -> str:
        """The first coordinate of ``axis`` that this lane holds."""
        if axis not in self.origins:
            assert self.plan is not None
            spread = self.plan.spreads[axis]
            terms = []
            if spread.warps > 1:
                rank = f"{self.warp} // {spread.warp_stride} % {spread.warps}"
                terms.append(f"({rank}) * {spread.lanes * spread.slots}")
            if spread.lanes > 1:
                rank = f"{self.lane} // {spread.lane_stride} % {spread.lanes}"
                terms.append(f"({rank}) * {spread.slots}")
            name = self.df.new_var("register_origin")
            self.preamble.append(
                statement_from_string(f"{name} = {' + '.join(terms) or '0'}")
            )
            self.origins[axis] = name
        return self.origins[axis]

    def walk(
        self,
        variables: tuple[int | None, ...],
        body: Callable[[tuple[str, ...]], None],
        *,
        every_lane: bool = False,
    ) -> None:
        """Run ``body`` at every coordinate of ``variables`` this lane holds."""
        if self.plan is None:
            names = []
            for variable in variables:
                if variable is None:
                    names.append("0")
                    continue
                name = self.df.new_var("register_at")
                self.at[name] = variable
                self.sizes[name] = self.trace.sizes[variable]
                names.append(name)
            body(tuple(names))
            return
        self.walk_axes(self.plan.axes(variables), body, every_lane=every_lane)

    def walk_axes(
        self,
        axes: tuple[int | None, ...],
        body: Callable[[tuple[str, ...]], None],
        packet: int = 1,
        *,
        every_lane: bool = False,
    ) -> None:
        """``walk`` over planned axes, ``packet`` slots of the last one at a time.

        A lane skips its slots past the end of an axis where ``body`` would read or write
        memory there, unless ``body`` sees to that itself (``every_lane``).  Nothing reads
        what it computes there in registers, which costs less than to branch around it.
        """
        assert self.plan is not None
        names: list[str] = []
        statements: list[ast.AST] = []
        guards: list[tuple[str, list[ast.AST], ast.If]] = []
        outer = statements
        count = 1
        for position, axis in enumerate(axes):
            if axis is None:
                names.append("0")
                continue
            step = packet if position == len(axes) - 1 else 1
            slots = self.plan.spreads[axis].slots // step
            count *= slots * step
            name = self.df.new_var("register_at")
            slot = "0"
            if slots > 1:
                slot = self.df.new_var("register_slot")
                loop = cast(
                    "ast.For",
                    statement_from_string(
                        f"for {slot} in cutlass.range_constexpr({slots}):\n    pass"
                    ),
                )
                loop.body.clear()
                statements.append(loop)
                statements = cast("list[ast.AST]", loop.body)
                if step > 1:
                    slot = f"{slot} * {step}"
            origin = self.origin(axis)
            value = origin if slot == "0" else f"{origin} + {slot}"
            statements.append(statement_from_string(f"{name} = {value}"))
            if self.plan.spreads[axis].has_empty_slots and not every_lane:
                size = self.plan.spreads[axis].size
                held = cast(
                    "ast.If", statement_from_string(f"if {name} < {size}:\n    pass")
                )
                held.body.clear()
                statements.append(held)
                guards.append((name, statements, held))
                statements = cast("list[ast.AST]", held.body)
            self.at[name] = (axis, slot)
            self.sizes[name] = self.plan.spreads[axis].size - step + 1
            names.append(name)
        with self.cg.set_statements(statements):
            body(tuple(names))
        if guards:
            needed = self.addressed(statements, tuple(names))
            for name, parent, held in reversed(guards):
                if name not in needed:
                    last = parent.pop()
                    assert last is held
                    parent.extend(held.body)
        self.unrolled += count
        for statement in outer:
            self.cg.add_statement(statement)

    def inside(self, coords: Iterable[str]) -> str:
        """The test that no one of ``coords`` is an empty slot's, if any can be."""
        assert self.plan is not None
        tests = []
        for coord in coords:
            place = self.at.get(coord)
            if isinstance(place, tuple) and self.plan.spreads[place[0]].has_empty_slots:
                tests.append(f"{coord} < {self.plan.spreads[place[0]].size}")
        return " and ".join(tests)

    def addressed(
        self, statements: list[ast.AST], coords: tuple[str, ...]
    ) -> tuple[str, ...]:
        """The ``coords`` that memory accesses of ``statements`` take their addresses
        from: past the end of an axis they would leave the tensor.  Those are all of
        them where an address is a value from registers, which an empty slot has none of.
        """
        shared = {name for name, _dtype, _count in self.buffers}
        sources: dict[str, set[str]] = {}
        found: set[str] = set()

        def names(node: ast.AST) -> set[str]:
            return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

        for node in itertools.chain.from_iterable(map(ast.walk, statements)):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        sources.setdefault(target.id, set()).update(names(node.value))
            elif isinstance(node, ast.Subscript):
                if isinstance(node.value, ast.Name) and node.value.id in shared:
                    found |= names(node.slice)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("load", "store", "copy")
            ):
                found |= names(node)
        pending = list(found)
        while pending:
            new = sources.get(pending.pop(), set()) - found
            found |= new
            pending += new
        if found & self.register_names:
            return coords
        return tuple(coord for coord in coords if coord in found)

    def spare(self, *spreads: Spread) -> int:
        """The bits of a thread index that no given axis uses.

        Lanes that differ only there hold copies of the same elements.
        """
        used = 0
        for spread in spreads:
            used |= (spread.lanes - 1) * spread.lane_stride
            used |= (spread.warps - 1) * spread.warp_stride * LANES
        return (self.threads - 1) & ~used

    def once(self, spare: int, body: Callable[[], None]) -> None:
        """Run ``body`` in the first of the lanes that differ in ``spare`` only."""
        if not spare:
            body()
            return
        branch = cast(
            "ast.If",
            statement_from_string(f"if {self.thread} & {spare} == 0:\n    pass"),
        )
        branch.body.clear()
        with self.cg.set_statements(cast("list[ast.AST]", branch.body)):
            body()
        self.cg.add_statement(branch)

    def spreads(self, axes: tuple[int | None, ...]) -> list[Spread]:
        assert self.plan is not None
        return [self.plan.spreads[axis] for axis in axes if axis is not None]

    # -- held values ------------------------------------------------------

    def registers(self, axes: tuple[int | None, ...], dtype: torch.dtype) -> str:
        slots = [spread.slots for spread in self.spreads(axes)] or [1]
        words = -(-math.prod(slots) * dtype.itemsize // 4)
        if words > LANE_WORDS:
            raise exc.InvalidConfig(f"a lane would hold a value of {words} registers")
        self.held_words += words
        name = self.df.new_var("register_tile")
        self.register_names.add(name)
        self.emit(
            f"{name} = cute.make_rmem_tensor(cute.make_layout(({', '.join(map(str, slots))},)), {self.dtype(dtype)})"
        )
        if any(spread.has_empty_slots for spread in self.spreads(axes)):
            # (A branch on a value that was never written would be undefined.)
            self.emit(f"{name}.fill({self.cast(self.scalar(0), dtype)})")
        return name

    def hold(
        self, shape: tuple[int, ...], dtype: torch.dtype, *, loaded: bool = False
    ) -> tuple[int, Fragment]:
        """Registers for a value whose elements stay with the lanes computing them."""
        variables = self.trace.variables(shape)
        self.trace.walk(variables)
        index = len(self.trace.values)
        self.trace.values.append(
            HeldValue(variables, self.weight, dtype.itemsize, loaded)
        )
        name = (
            self.df.new_var("register_tile")
            if self.plan is None
            else self.registers(self.plan.axes(variables), dtype)
        )
        self.tiles[index] = RegisterTile(name, shape, dtype, variables)
        return index, Fragment(
            shape, dtype, lambda coords: self.read_tile(index, coords), True, (), name
        )

    def slots(
        self, coords: tuple[str, ...], axes: tuple[int | None, ...]
    ) -> str | None:
        """The register index of ``coords`` in a tile on ``axes``, if they agree."""
        result = []
        for coord, axis in zip(coords, axes, strict=True):
            if axis is None:
                continue
            place = self.at.get(coord)
            if not isinstance(place, tuple) or place[0] != axis:
                return None
            result.append(place[1])
        return ", ".join(result) or "0"

    def read_tile(self, index: int, coords: tuple[str, ...]) -> str:
        tile = self.tiles[index]
        if self.plan is None:
            at = tuple(
                None if size == 1 else cast("int", self.at.get(coord, ANYWHERE))
                for coord, size in zip(coords, tile.shape, strict=True)
            )
            self.trace.reads.append(HeldRead(index, at, self.weight))
            return f"{tile.name}[0]"
        slots = self.slots(coords, self.plan.axes(tile.variables))
        if slots is not None:
            return f"{tile.name}[{slots}]"
        return f"{self.shared[index]}[{self.flatten(coords, tile.shape)}]"

    def share(self, count: int, dtype: torch.dtype) -> str:
        name = self.df.new_var("register_shared")
        self.buffers.append((name, dtype, count))
        self.smem_bytes += aligned_shared_bytes(count, dtype)
        return name

    def publish(self, index: int) -> None:
        """Copy a held value to shared memory for the readers on other axes."""
        if self.plan is None or index not in self.plan.published:
            return
        tile = self.tiles[index]
        if index not in self.shared:
            self.shared[index] = self.share(math.prod(tile.shape), tile.dtype)
        shared = self.shared[index]
        axes = self.plan.axes(tile.variables)

        def write(coords: tuple[str, ...]) -> None:
            self.emit(
                f"{shared}[{self.flatten(coords, tile.shape)}] = {tile.name}[{self.slots(coords, axes)}]"
            )

        self.once(
            self.spare(*self.spreads(axes)), lambda: self.walk(tile.variables, write)
        )

    def index_of(self, fragment: Fragment) -> int:
        return next(
            index for index, tile in self.tiles.items() if tile.name == fragment.storage
        )

    def fill(self, index: int, source: Fragment) -> None:
        tile = self.tiles[index]

        def write(coords: tuple[str, ...]) -> None:
            value = self.cast(source.read(coords), tile.dtype, source.dtype)
            if self.plan is None:
                self.emit(f"{tile.name}[0] = {value}")
                return
            slots = self.slots(coords, self.plan.axes(tile.variables))
            self.emit(f"{tile.name}[{slots}] = {value}")

        axes = self.plan.axes(tile.variables) if self.plan is not None else ()
        if self.plan is not None and self.packet(source, axes) > 1:
            self.load_tile(tile.name, axes, source)
        else:
            self.walk(tile.variables, write)
        self.publish(index)

    def allocate(self, value: Fragment) -> Fragment:
        return self.hold(value.shape, value.dtype)[1]

    def materialize(
        self,
        value: Fragment,
        *,
        copy: bool = False,
        threads_per_element: int = 1,
        batched: bool = False,
    ) -> Fragment:
        if value.resident and not copy:
            return value
        loaded = value.window is not None
        index, result = self.hold(value.shape, value.dtype, loaded=loaded)
        self.fill(index, value)
        return replace(result, logical_domain=value.logical_domain)

    def copy(
        self,
        source: Fragment,
        target: Fragment,
        *,
        threads_per_element: int = 1,
        batched: bool = False,
    ) -> None:
        self.fill(self.index_of(target), source)

    def synchronize(self) -> None:
        """Barriers follow from the shared accesses (``place_barriers``)."""
        self.pending_barrier = False

    def elements(self, *args: object, **kwargs: object) -> None:
        raise exc.InvalidConfig("this phase does not hold its values in registers")

    # -- layout-free values -----------------------------------------------

    def layout_free(self, value: Fragment) -> bool:
        """Whether every lane can evaluate ``value`` at any coordinate."""
        return value.storage is None and all(map(self.layout_free, value.dependencies))

    def replicate(self, value: Fragment) -> Fragment:
        """Hold a layout-free value once for each set of axes that reads it."""
        number = len(self.trace.copies)
        self.trace.copies.append({})
        self.trace.copy_bytes.append(value.dtype.itemsize)
        if value.window is not None:
            self.trace.loaded.add(number)
        if self.plan is None:

            def record(coords: tuple[str, ...]) -> str:
                at = tuple(
                    None if size == 1 else cast("int", self.at.get(coord, ANYWHERE))
                    for coord, size in zip(coords, value.shape, strict=True)
                )
                if ANYWHERE not in at:
                    sites = self.trace.copies[number]
                    sites[at] = sites.get(at, 0) + self.weight
                return value.read(coords)

            return replace(value, element=record, resident=True, dependencies=())

        plan = self.plan
        tiles = {}
        for axes in sorted(
            {plan.axes(at) for at in self.wanted[number]},
            key=lambda axes: tuple(-1 if a is None else a for a in axes),
        ):
            tiles[axes] = self.registers(axes, value.dtype)
            self.load_tile(tiles[axes], axes, value)

        def element(coords: tuple[str, ...]) -> str:
            for axes, name in tiles.items():
                slots = self.slots(coords, axes)
                if slots is not None:
                    return f"{name}[{slots}]"
            return value.read(coords)

        return replace(value, element=element, resident=True, dependencies=())

    def packet(self, value: Fragment, axes: tuple[int | None, ...]) -> int:
        """How many slots of the last axis one aligned transfer moves."""
        window = value.window
        if window is None or not axes or axes[-1] is None:
            return 1
        assert self.plan is not None
        slots = self.plan.spreads[axes[-1]].slots
        count = 16 // value.dtype.itemsize
        while count > 1:
            if slots % count == 0 and contiguous_packet_lanes(
                self,
                window.tensor,
                window.indices,
                self.scopes[-1],
                value.shape,
                value.dtype,
                window.index_coordinates,
                count,
            ):
                return count
            count //= 2
        return 1

    def load_tile(
        self, name: str, axes: tuple[int | None, ...], value: Fragment
    ) -> None:
        count = self.packet(value, axes)
        if count == 1:
            self.walk_axes(
                axes,
                lambda coords: self.emit(
                    f"{name}[{self.slots(coords, axes)}] = {self.cast(value.read(coords), value.dtype)}"
                ),
            )
            return
        window = value.window
        assert window is not None
        scalar = self.dtype(value.dtype)

        def transfer(coords: tuple[str, ...]) -> None:
            packet = self.df.new_var("register_packet")
            self.emit(
                f"{packet} = cute.make_rmem_tensor(cute.make_layout(({count},)), {scalar})"
            )
            self.emit(f"{packet}.fill({scalar}(0))")
            self.copy_host_packet(
                window.tensor,
                window.address,
                coords,
                packet,
                value.dtype,
                count,
                store=False,
            )
            for lane in range(count):
                self.emit(
                    f"{name}[{self.slots(coords, axes)} + {lane}] = {packet}[{lane}]"
                )

        self.walk_axes(axes, transfer, count)

    # -- operations -------------------------------------------------------

    def node(
        self,
        node: Node,
        values: dict[Node, object],
        deferred_updates: list | None = None,
    ) -> object:
        value = super().node(node, values, deferred_updates)
        if node.target is _tracing_ops._mask_to and isinstance(value, Fragment):
            selected = value

            def masked(coords: tuple[str, ...]) -> str:
                choice = expr_from_string(selected.read(coords))
                if isinstance(choice, ast.IfExp) and self.always(choice.test):
                    choice = choice.body
                return ast.unparse(choice)

            value = replace(value, element=masked)
        if node not in self.kept or not isinstance(value, Fragment) or value.resident:
            return value
        return (
            self.replicate(value)
            if self.layout_free(value)
            else self.materialize(value)
        )

    def memory(
        self,
        node: Node,
        values: dict[Node, object],
        store: bool,
        deferred_updates: list | None = None,
        direct: DirectStoreSink | None = None,
        **kwargs: object,
    ) -> object:
        tensor = values[cast("Node", node.args[0])]
        if not isinstance(tensor, HostTensor):
            return super().memory(node, values, store, deferred_updates)
        if store:
            self.store(node, values)
            return None
        statements = self.cg.statements_stack[-1]
        first, words = len(statements), self.held_words
        # The walk drops a subscript after its last user; the recipe outlives it.
        value = super().memory(node, dict(values), False, defer_load=True)
        assert isinstance(value, Fragment)
        if not self.layout_free(value):
            return self.materialize(value)
        result = self.replicate(value)
        if node in self.independent:
            self.loading += statements[first:]
            self.loaded_words += self.held_words - words
        return result

    def store(self, node: Node, values: dict[Node, object]) -> None:
        sink = DirectStoreSink(node, masked=True)
        super().memory(node, values, True, direct=sink)
        window = sink.window
        if window is None or sink.shape is None:
            raise exc.InvalidConfig("a register layout needs a store of its own")
        tensor = window.tensor
        dtype = tensor.value.dtype
        value = _resolve(node.args[2], values)
        source = value.dtype if isinstance(value, Fragment) else None
        variables = self.trace.variables(sink.shape)
        self.trace.walk(variables)

        def stored(coords: tuple[str, ...]) -> str:
            expression = (
                value.broadcast(coords)
                if isinstance(value, Fragment)
                else self.scalar(value)
            )
            return self.convert(expression, source, dtype)

        def write(coords: tuple[str, ...]) -> None:
            pointer, live = window.address(coords)
            transfer = f"{pointer}.store({stored(coords)})"
            self.emit(transfer if live == "True" else f"if {live}:\n    {transfer}")

        if self.plan is None:
            self.walk(variables, write)
            return
        axes = self.plan.axes(variables)
        # A mask may drop single elements of a packet.
        count = (
            self.packet(Fragment(sink.shape, dtype, lambda _: "0", window=window), axes)
            if masks_whole_rows(_resolve(node.args[3], values))
            else 1
        )
        scalar = self.dtype(dtype)

        def transfer(coords: tuple[str, ...]) -> None:
            packet = self.df.new_var("register_packet")
            self.emit(
                f"{packet} = cute.make_rmem_tensor(cute.make_layout(({count},)), {scalar})"
            )
            axis, slot = cast("tuple[int, str]", self.at[coords[-1]])
            for lane in range(count):
                at = self.df.new_var("register_at")
                self.emit(f"{at} = {coords[-1]} + {lane}")
                self.at[at] = (axis, f"{slot} + {lane}")
                self.emit(f"{packet}[{lane}] = {stored((*coords[:-1], at))}")
            self.copy_host_packet(
                tensor, window.address, coords, packet, dtype, count, store=True
            )

        self.once(
            self.spare(*self.spreads(axes)),
            lambda: (
                self.walk_axes(axes, write)
                if count == 1
                else self.walk_axes(axes, transfer, count)
            ),
        )

    def owned_reduction(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        reduction_shape: tuple[int, ...],
        compute_dtype: torch.dtype,
        kind: str,
        element: Callable[[tuple[str, ...], tuple[str, ...]], str],
        combine: Callable[[str, str], str],
    ) -> Fragment:
        index, result = self.hold(shape, dtype)
        outputs = self.tiles[index].variables
        # ``ReductionLowering`` refuses more than one reduced dimension.
        (reduced,) = self.trace.variables(reduction_shape)
        self.trace.walk((reduced, *outputs))
        indexed = kind in ("argmin", "argmax")
        if reduced is not None:
            live = tuple(v for v in outputs if v is not None)
            self.trace.reductions.append(
                AxisReduction(reduced, live, self.weight, indexed)
            )
        if self.plan is None:
            self.walk(
                (reduced, *outputs),
                lambda coords: self.emit(
                    f"{result.storage}[0] = {element(coords[1:], coords[:1])}"
                ),
            )
            return result
        plan = self.plan
        axes = plan.axes(outputs)
        name = cast("str", result.storage)
        # What the lanes add up and exchange: the partial result, or the best
        # element with its position for an argmin or argmax.
        parts: tuple[tuple[str, torch.dtype], ...]
        spread = Spread(1) if reduced is None else plan.spreads[plan.axis[reduced]]
        # What an empty slot of the axis adds: every element beats it.
        extremum = {"argmin": "min", "argmax": "max"}.get(kind, kind)
        identity = self.cast(
            self.scalar(Reduction.default_accumulator(extremum, compute_dtype)),
            compute_dtype,
        )
        if indexed:
            parts = (
                (self.registers(axes, compute_dtype), compute_dtype),
                (self.registers(axes, torch.int32), torch.int32),
            )
        else:
            total = (
                name if dtype == compute_dtype else self.registers(axes, compute_dtype)
            )
            parts = ((total, compute_dtype),)
            self.emit(f"{total}.fill({identity})")

        def places(coords: tuple[str, ...]) -> tuple[str, ...]:
            slots = self.slots(coords, axes)
            return tuple(f"{part}[{slots}]" for part, _dtype in parts)

        def merge(coords: tuple[str, ...], values: tuple[str, ...]) -> None:
            """Take the partial result ``values`` of other elements in."""
            held = places(coords)
            if indexed:
                self.keep_best(kind, compute_dtype, held, values)
                return
            self.emit(
                f"{held[0]} = {self.cast(combine(held[0], values[0]), compute_dtype)}"
            )

        def assign(targets: tuple[str, ...], values: tuple[str, ...]) -> None:
            for target, value in zip(targets, values, strict=True):
                self.emit(f"{target} = {value}")

        reduced_axes = plan.axes([reduced])

        def taken(coords: tuple[str, ...]) -> tuple[str, str]:
            """The element at ``coords`` and its position, or what an empty slot adds."""
            steps: list[ast.AST] = []
            with self.cg.set_statements(steps):
                value = element(coords[1:], coords[:1])
            needed = self.addressed([*steps, _parsed(value)], coords)
            guard = self.inside(c for c in coords if c in needed or c == coords[0])
            within = self.inside(coords[:1])
            name = self.df.new_var("register_element") if guard else ""
            result = self.cast(value, compute_dtype)
            if guard and self.inside(needed):
                self.emit(f"{name} = {identity}")
                branch = cast("ast.If", statement_from_string(f"if {guard}:\n    pass"))
                steps.append(statement_from_string(f"{name} = {result}"))
                branch.body = cast("list[ast.stmt]", steps)
                self.cg.add_statement(branch)
            else:
                for step in steps:
                    self.cg.add_statement(step)
                if not guard:
                    return value, coords[0]
                self.emit(f"{name} = {result} if {guard} else {identity}")
            last = torch.iinfo(torch.int32).max
            position = f"({coords[0]} if {within} else {last})" if within else coords[0]
            return name, position

        def local(coords: tuple[str, ...]) -> None:
            value, position = taken(coords)
            if not indexed:
                merge(coords[1:], (value,))
                return
            values = self.cast(value, compute_dtype), self.cast(position, torch.int32)
            # Every lane starts from its first element of the axis.
            slot = "0" if reduced is None else self.slots(coords[:1], reduced_axes)
            assert slot is not None
            if slot == "0":
                assign(places(coords[1:]), values)
                return
            branch = cast(
                "ast.If",
                statement_from_string(f"if {slot} == 0:\n    pass\nelse:\n    pass"),
            )
            branch.body.clear()
            branch.orelse.clear()
            with self.cg.set_statements(cast("list[ast.AST]", branch.body)):
                assign(places(coords[1:]), values)
            with self.cg.set_statements(cast("list[ast.AST]", branch.orelse)):
                merge(coords[1:], values)
            self.cg.add_statement(branch)

        self.walk((reduced, *outputs), local, every_lane=True)
        distance = spread.lanes // 2
        while distance:

            def shuffle(
                coords: tuple[str, ...], offset: int = distance * spread.lane_stride
            ) -> None:
                peers = []
                for place in places(coords):
                    peers.append(self.df.new_var("register_peer"))
                    self.emit(
                        f"{peers[-1]} = cute.arch.shuffle_sync_bfly({place}, offset={offset}, mask=0xffffffff, mask_and_clamp=31)"
                    )
                merge(coords, tuple(peers))

            # One distance over every result before the next: the results are
            # independent, so their shuffles overlap.
            self.walk(outputs, shuffle, every_lane=True)
            distance //= 2
        if spread.warps > 1:
            results = math.prod(shape)
            shared = tuple(
                self.share(results * spread.warps, part_dtype)
                for _part, part_dtype in parts
            )
            rank = f"{self.warp} // {spread.warp_stride} % {spread.warps}"

            def partials(coords: tuple[str, ...], warp: str) -> tuple[str, ...]:
                # Neighbouring lanes hold neighbouring results: with the warp
                # outermost, no two lanes of an access share a memory bank.
                at = f"({warp}) * {results} + {self.flatten(coords, shape)}"
                return tuple(f"{buffer}[{at}]" for buffer in shared)

            # The lanes of the reduced axis all hold their warp's partial
            # result, and every warp along it has a part of its own.
            self.once(
                self.spare(*self.spreads(axes), replace(spread, lanes=1)),
                lambda: self.walk(
                    outputs,
                    lambda coords: assign(partials(coords, rank), places(coords)),
                ),
            )

            self.walk(
                outputs, lambda coords: assign(places(coords), partials(coords, "0"))
            )
            for warp in range(1, spread.warps):

                def gather(coords: tuple[str, ...], warp: str = str(warp)) -> None:
                    merge(coords, partials(coords, warp))

                self.walk(outputs, gather)
        if parts[-1][0] != name:
            self.walk(
                outputs,
                lambda coords: self.emit(
                    f"{name}[{self.slots(coords, axes)}] = {self.cast(places(coords)[-1], dtype)}"
                ),
            )
        self.publish(index)
        return result

    def dot(self, node: Node, values: dict[Node, object]) -> Fragment:
        """A product as the sums over K of the products of its operands' elements."""
        if node in self.physical_views:
            raise exc.InvalidConfig("the holes of two views need not agree along K")
        left, right = (cast("Node", operand) for operand in node.args[:2])
        lhs = self.without_padding(cast("Fragment", values[left]), left, -1)
        rhs = self.without_padding(cast("Fragment", values[right]), right, -2)
        acc = values[node.args[2]] if isinstance(node.args[2], Node) else None
        assert acc is None or isinstance(acc, Fragment)
        requested = cast("torch.dtype | None", node.args[3])
        dtype = (
            acc.dtype
            if acc is not None
            else requested or _compute_out_dtype(lhs.dtype, rhs.dtype)
        )
        compute_dtype = cute_scalar_reduction_dtype(lhs.dtype, rhs.dtype, dtype)
        assert compute_dtype is not None
        shape = self.shape(cast("torch.Tensor", node.meta["val"]).shape)
        domain = _dot_output_domain(
            lhs,
            rhs,
            acc,
            tuple(self.df.new_var("fragment_dot_axis") for _ in shape),
            self.df.new_var("fragment_dot_contracted"),
            physical_views=self.physical_views,
        )

        def element(coords: tuple[str, ...], contracted: tuple[str, ...]) -> str:
            a = lhs.broadcast((*coords[:-1], *contracted))
            b = rhs.broadcast((*coords[:-2], *contracted, coords[-1]))
            return f"{self.cast(a, compute_dtype, lhs.dtype)} * {self.cast(b, compute_dtype, rhs.dtype)}"

        result = self.owned_reduction(
            shape,
            dtype if acc is None else compute_dtype,
            (lhs.shape[-1],),
            compute_dtype,
            "sum",
            element,
            lambda total, value: f"{total} + {value}",
        )
        if acc is not None:
            product, start = result, acc
            narrowed = cute_narrowed_product_dtype(
                lhs.dtype, rhs.dtype, start.dtype, requested
            )
            sum_dtype = compute_dtype
            if narrowed is not None:
                # A 16-bit float accumulator is rounded once, after the addition.
                sum_dtype = cute_scalar_reduction_dtype(None, None, start.dtype)
                assert sum_dtype is not None

            def accumulated(coords: tuple[str, ...]) -> str:
                value = product.read(coords)
                if narrowed is not None:
                    value = self.cast(value, narrowed, compute_dtype)
                    value = self.cast(value, sum_dtype, narrowed)
                first = self.cast(start.broadcast(coords), sum_dtype, start.dtype)
                return self.cast(f"{first} + {value}", dtype, sum_dtype)

            result = self.materialize(
                Fragment(shape, dtype, accumulated, dependencies=(start, product))
            )
        return replace(result, logical_domain=domain)

    def keep_best(
        self,
        kind: str,
        dtype: torch.dtype,
        held: tuple[str, ...],
        values: tuple[str, ...],
    ) -> None:
        """Hold the better of two elements, each a value and its position.

        A NaN is better than any number, and of two equal elements the first one of
        the axis is.
        """
        value, position = (self.df.new_var("register_other") for _ in values)
        self.emit(f"{value} = {values[0]}")
        self.emit(f"{position} = {values[1]}")
        better = f"{value} {'>' if kind == 'argmax' else '<'} {held[0]}"
        equal = f"{value} == {held[0]}"
        if dtype.is_floating_point:
            better = f"{better} or ({value} != {value} and {held[0]} == {held[0]})"
            equal = f"{equal} or ({value} != {value} and {held[0]} != {held[0]})"
        take = self.df.new_var("register_take")
        self.emit(f"{take} = ({better}) or (({equal}) and {position} < {held[1]})")
        self.emit(f"{held[0]} = {value} if {take} else {held[0]}")
        self.emit(f"{held[1]} = {position} if {take} else {held[1]}")

    def loop(self, node: Node, values: dict[Node, object]) -> list[Fragment]:
        info = self.graphs[cast("int", node.args[0])]
        assert isinstance(info, ForLoopGraphInfo)
        trips = 1
        known = True
        for position, block in enumerate(info.block_ids):
            step = (
                cast("list[object]", node.args[4])[position]
                if node.target is _tracing_ops._for_loop_step
                else self.df.resolved_block_size(block)
            )
            bounds = [
                self.static_extent(value)
                if isinstance(value, (int, torch.SymInt))
                else None
                for value in (
                    cast("list[object]", node.args[1])[position],
                    cast("list[object]", node.args[2])[position],
                    step,
                )
            ]
            begin, end, stride = bounds
            known = known and begin is not None and end is not None and bool(stride)
            trips *= (
                _UNKNOWN_TRIPS
                if begin is None or end is None or not stride
                else max(1, -(-(end - begin) // stride))
            )
        outer = self.weight, self.independent, self.loading, self.loaded_words
        self.weight *= trips
        self.independent = independent_loads(node, info)
        self.loading, self.loaded_words = [], 0
        statements = self.cg.statements_stack[-1]
        unrolled = self.unrolled
        try:
            carries = super().loop(node, values)
            if (
                self.plan is not None
                and known
                and len(info.block_ids) == 1
                and isinstance(loop := statements[-1], ast.For)
                and not is_constexpr_range(loop)
            ):
                depth = self.trips_loaded_ahead(loop, trips, self.unrolled - unrolled)
                if depth > 1:
                    statements[-1:] = self.load_ahead(loop, trips, depth)
                    self.unrolled += (depth - 1) * (self.unrolled - unrolled)
            return carries
        finally:
            self.weight, self.independent, self.loading, self.loaded_words = outer

    def trips_loaded_ahead(self, loop: ast.For, trips: int, elements: int) -> int:
        """How many trips of a loop, each of ``elements`` element statements, have their
        loads issued together.

        A lane waits once for the loads of all these trips, where little else of the SM
        would fill the wait: trips of much work fill it with that of other blocks.
        """
        loading = {id(statement) for statement in self.loading}
        used = {
            name.id
            for statement in self.loading
            for name in ast.walk(statement)
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Load)
        }
        computed = {
            name.id
            for statement in loop.body
            if id(statement) not in loading
            for name in ast.walk(statement)
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
        }
        if not self.loaded_words or used & computed:
            return 1
        most = min(
            trips,
            _WORDS_AHEAD // self.loaded_words,
            _ELEMENTS_AHEAD // max(elements, 1),
        )
        return next((depth for depth in range(most, 1, -1) if trips % depth == 0), 1)

    def load_ahead(self, loop: ast.For, trips: int, depth: int) -> list[ast.AST]:
        """``loop`` with the loads of ``depth`` trips ahead of what these compute."""
        assert isinstance(loop.target, ast.Name) and isinstance(loop.iter, ast.Call)
        start, stop, step = loop.iter.args
        loading = {id(statement) for statement in self.loading}
        filled = {
            name.id
            for statement in self.loading
            for name in ast.walk(statement)
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
        }
        index = loop.target.id
        base = self.df.new_var("register_trip")
        loads: list[ast.AST] = []
        rest: list[ast.AST] = []
        for trip in range(depth):
            names = {name: self.df.new_var(name) for name in sorted(filled)}
            here = f"{index} = {base} + {trip} * ({ast.unparse(step)})"
            for target, chosen in ((loads, True), (rest, False)):
                target.append(statement_from_string(here))
                target += [
                    _renamed(statement, names)
                    for statement in loop.body
                    if (id(statement) in loading) == chosen
                ]
        body = [*loads, *rest]
        if depth == trips:
            return [statement_from_string(f"{base} = {ast.unparse(start)}"), *body]
        chunks = cast(
            "ast.For",
            statement_from_string(
                f"for {base} in range({ast.unparse(start)}, {ast.unparse(stop)}, {depth} * ({ast.unparse(step)})):\n    pass"
            ),
        )
        chunks.body = cast("list[ast.stmt]", body)
        return [chunks]

    # -- coordinates and predicates ---------------------------------------

    def coordinate_locals(self, coordinates: tuple[str, ...]) -> tuple[str, ...]:
        """Keep the name of a coordinate that a view passes through unchanged."""
        return super().coordinate_locals(
            tuple(ast.unparse(_folded(_parsed(c))) for c in coordinates)
        )

    def interval(self, expression: ast.expr) -> tuple[int, int] | None:
        """The least and greatest value of an index expression, where known."""
        match expression:
            case ast.Constant(value=int(value)):
                return int(value), int(value)
            case ast.Name(id=name) if name in self.sizes:
                return 0, self.sizes[name] - 1
            case ast.Name(id=name) if name in self.tile_intervals:
                begin, end = self.tile_intervals[name]
                # An inner loop may have taken over the block of this offset.
                width = next(
                    (
                        self.df.resolved_block_size(block)
                        for block, offset in self.offsets.items()
                        if offset == name
                    ),
                    1,
                )
                if not isinstance(width, int) or end <= begin:
                    return None
                return begin, begin + (end - begin - 1) // width * width
            case ast.Call(func=ast.Attribute(attr="Int32" | "Int64"), args=[value]):
                return self.interval(value)
            case ast.Call(func=ast.Name(id="min" | "max" as name), args=[a, b]):
                bounds = self.interval(a), self.interval(b)
                if bounds[0] is None or bounds[1] is None:
                    return None
                choose = min if name == "min" else max
                return (
                    choose(bounds[0][0], bounds[1][0]),
                    choose(bounds[0][1], bounds[1][1]),
                )
            case ast.BinOp(left=a, op=op, right=b):
                left, right = self.interval(a), self.interval(b)
                if left is None or right is None:
                    return None
                if isinstance(op, ast.Add):
                    return left[0] + right[0], left[1] + right[1]
                if isinstance(op, ast.Sub):
                    return left[0] - right[1], left[1] - right[0]
                if isinstance(op, ast.Mult):
                    corners = [x * y for x in left for y in right]
                    return min(corners), max(corners)
                if isinstance(op, ast.FloorDiv) and right[0] == right[1] > 0:
                    return left[0] // right[0], left[1] // right[0]
        return None

    def always(self, test: ast.expr) -> bool:
        """Whether a coordinate test holds for every coordinate this root walks."""
        match test:
            case ast.Constant(value=True):
                return True
            case ast.BoolOp(op=ast.And(), values=values):
                return all(map(self.always, values))
            case ast.Compare(left=left, ops=ops, comparators=comparators):
                bounds = [self.interval(value) for value in (left, *comparators)]
                for op, a, b in zip(ops, bounds, bounds[1:], strict=False):
                    if a is None or b is None:
                        return False
                    if not (
                        (isinstance(op, ast.Lt) and a[1] < b[0])
                        or (isinstance(op, ast.LtE) and a[1] <= b[0])
                        or (isinstance(op, ast.Gt) and a[0] > b[1])
                        or (isinstance(op, ast.GtE) and a[0] >= b[1])
                    ):
                        return False
                return True
        return False

    def predicate(self, masks: Sequence[OwnershipMask]) -> str:
        """The masks that the known ranges of the coordinates leave open."""
        terms: list[ast.expr] = []
        pending = [_parsed(render_ownership(mask)) for mask in masks]
        while pending:
            term = pending.pop(0)
            if isinstance(term, ast.BoolOp) and isinstance(term.op, ast.And):
                pending[:0] = term.values
            elif not self.always(term):
                terms.append(term)
        return super().predicate([ast.unparse(term) for term in terms])

    def normalize_signed_index(self, expression: str, extent: str) -> str:
        bounds = self.interval(_parsed(expression))
        if bounds is not None and bounds[0] >= 0:
            return expression
        return super().normalize_signed_index(expression, extent)

    # -- the root ---------------------------------------------------------

    def root(self, graph: torch.fx.Graph) -> list[ast.AST]:
        grid = self.cg.current_grid_state
        assert grid is not None
        self.begin()
        self.lane = self.df.new_var("register_lane")
        self.warp = self.df.new_var("register_warp")
        for block, info in grid.block_id_to_info.items():
            self.offsets[block] = grid.strategy.grid_origin_var(block)
            self.bounds[block] = cast("str", info.end_var_name)
            self.record_tile_interval(block, info.begin_expr, info.end_expr)
        self.preamble: list[ast.AST] = [
            statement_from_string(source)
            for source in (
                f"{self.thread} = cutlass.Int32(cute.arch.thread_idx()[0])",
                f"{self.lane} = {self.thread} % {LANES}",
                f"{self.warp} = {self.thread} // {LANES}",
            )
        ]
        body: list[ast.AST] = []
        with self.cg.set_statements(body):
            self.graph(graph, {})
        return [*self.preamble, *body]


def independent_loads(node: Node, info: ForLoopGraphInfo) -> set[Node]:
    """The loads of a loop's body whose subscripts no trip computes."""
    placeholders = list(info.graph.find_nodes(op="placeholder"))
    changing = {placeholders[slot] for slot in _loop_carry_slots(node).values()}
    loads = set()
    for inner in info.graph.nodes:
        if inner.target is torch.ops.aten.sym_size.int:
            continue  # The size of a value is the same on every trip.
        if any(source in changing for source in inner.all_input_nodes):
            changing.add(inner)
        elif inner.target is memory_ops.load:
            loads.add(inner)
    return loads


def _renamed(statement: ast.AST, names: dict[str, str]) -> ast.AST:
    """A copy of ``statement`` that uses other variables."""
    result = cast("ast.AST", clone_ast(statement))
    for name in ast.walk(result):
        if isinstance(name, ast.Name):
            name.id = names.get(name.id, name.id)
    return result


def _parsed(expression: str) -> ast.expr:
    return cast("ast.expr", expr_from_string(expression))


def _folded(expression: ast.expr) -> ast.expr:
    """``expression`` without additions of zero and products with one."""
    if not isinstance(expression, ast.BinOp):
        return expression
    left, right = _folded(expression.left), _folded(expression.right)

    def is_constant(value: ast.expr, number: int) -> bool:
        return isinstance(value, ast.Constant) and value.value == number

    if isinstance(expression.op, ast.Add):
        if is_constant(left, 0):
            return right
        if is_constant(right, 0):
            return left
    elif isinstance(expression.op, ast.Mult):
        if is_constant(left, 1):
            return right
        if is_constant(right, 1):
            return left
    return ast.BinOp(left, expression.op, right)


def place_barriers(body: list[ast.AST], shared: set[str]) -> None:
    """Put a block barrier before each access that must see others finish.

    A read of a shared buffer waits for the lanes that wrote it since the last
    barrier, and a write waits for the lanes that read or wrote it.  The root
    may run again in the same block, so its end precedes its start.
    """

    def touched(statement: ast.AST) -> tuple[set[str], set[str]]:
        reads: set[str] = set()
        writes: set[str] = set()
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in shared
            ):
                target = writes if isinstance(node.ctx, ast.Store) else reads
                target.add(node.value.id)
        return reads, writes

    State = tuple[frozenset[str], frozenset[str]]

    def join(a: State, b: State) -> State:
        return a[0] | b[0], a[1] | b[1]

    def visit(statements: list[ast.AST], state: State, commit: bool) -> State:
        result: list[ast.AST] = []
        for statement in statements:
            if isinstance(statement, (ast.For, ast.While)) and not is_constexpr_range(
                statement
            ):
                inner = cast("list[ast.AST]", statement.body)
                entry = state
                while True:
                    end = visit(inner, entry, False)
                    if join(entry, end) == entry:
                        break
                    entry = join(entry, end)
                end = visit(inner, entry, commit)
                state = join(state, end)
                result.append(statement)
                continue
            reads, writes = touched(statement)
            if reads & state[1] or writes & (state[0] | state[1]):
                result.append(statement_from_string("cute.arch.sync_threads()"))
                state = frozenset(), frozenset()
            state = join(state, (frozenset(reads), frozenset(writes)))
            result.append(statement)
        if commit:
            statements[:] = result
        return state

    if not shared:
        return
    state: State = (frozenset(), frozenset())
    while True:
        end = visit(body, state, False)
        if join(state, end) == state:
            break
        state = join(state, end)
    visit(body, state, True)


def codegen_register_fragment_root(cg: GenerateAST) -> bool:
    """Emit the current root with its values in registers, or refuse the config.

    A config that leaves the layout to the compiler is not refused: the kernel is
    generated again without the option then (``RegisterLayoutRefused``).
    """
    root = cg.current_root_graph_info
    assert isinstance(root, RootGraphInfo)
    if cg.device_function.config[LANES_KEY] != AUTO:
        return _emit_root(cg, root)
    try:
        return _emit_root(cg, root)
    except (exc.InvalidConfig, exc.BackendUnsupported) as refusal:
        raise RegisterLayoutRefused from refusal


def register_layout_off_config(config: Config) -> Config:
    """``config`` with the values staged in shared memory, in the block of this form."""
    return Config.from_dict({**config.config, LANES_KEY: OFF, THREADS_KEY: 128})


def _emit_root(cg: GenerateAST, root: RootGraphInfo) -> bool:
    env = CompileEnvironment.current()
    config = cg.device_function.config
    graphs = cg.host_function.device_ir.build_codegen_graphs(
        config, roll_reductions=False
    )
    if (
        len(cg.host_function.device_ir.root_ids) != 1
        or config.get("cute_tiles_per_block", 1) != 1
        or not register_layout_supported(env, graphs)
    ):
        raise exc.InvalidConfig("this root cannot hold its values in registers")
    for info in graphs:
        hoist_loads(info.graph)
    trace = RegisterFragmentCompiler(cg, graphs)
    if not fragment_layouts_supported(trace, graphs):
        raise exc.InvalidConfig("this root's tiles have no static index layout")
    if trace.threads % LANES:
        raise exc.InvalidConfig("a register layout needs whole warps")
    graph = graphs[root.graph_id].graph
    trace.root(graph)
    lanes = config[LANES_KEY]
    warps = trace.threads // LANES
    if lanes == AUTO:
        plan = choose_axes(trace.trace, warps)
    else:
        sums = bool(config.get("cute_fragment_register_warp_sums", False))
        plan = named_plan(trace.trace, cast("int", lanes), warps, sums)
    compiler = RegisterFragmentCompiler(cg, graphs, trace, plan)
    body = compiler.root(graph)
    if compiler.trace.sizes != trace.trace.sizes:
        raise exc.InternalError(
            RuntimeError("the two walks of a register root named different axes")
        )
    if compiler.unrolled > _MAX_UNROLLED:
        raise exc.InvalidConfig(
            f"a lane would hold its values in {compiler.unrolled} unrolled elements"
        )
    capacity = target_facts.per_cta_smem_capacity_bytes(env.device)
    if capacity and compiler.smem_bytes > capacity:
        raise exc.InvalidConfig(
            f"published values need {compiler.smem_bytes} shared bytes, exceeding {capacity}"
        )
    place_barriers(body, {name for name, _dtype, _count in compiler.buffers})
    cg.host_statements.extend(compiler.host_step_statements)
    compiler.df.arguments.extend(compiler.host_step_arguments)
    compiler.df.cute_state.lanes.owned_root_block_dims = (compiler.threads, 1, 1)
    for statement in (*(compiler.allocations() if compiler.buffers else ()), *body):
        cg.add_statement(statement)
    return True
