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
(``cute_fragment_threads``) enumerate the axis next to it.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from dataclasses import replace
import math
from typing import TYPE_CHECKING
from typing import TypeAlias
from typing import cast

import sympy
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
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..compile_environment import FixedBlockSizeSource
from ..device_ir import ForLoopGraphInfo
from ..device_ir import RootGraphInfo
from ..device_ir import reachable_graphs
from ..inductor_lowering import PointwiseLowering
from ..inductor_lowering import ReductionLowering
from . import target_facts
from ._ast_pass_utils import is_constexpr_range
from .autotune.heuristics.cute_fragment_reduction import (
    fragment_warp_reduction_supported,
)
from .computed_fragment import FragmentCompiler
from .computed_fragment import fragment_destinations_are_disjoint
from .computed_fragment import fragment_layouts_supported
from .fragment_context import DirectStoreSink
from .fragment_context import Fragment
from .fragment_context import HostTensor
from .fragment_context import _resolve
from .fragment_domain import render_ownership
from .fragment_storage import aligned_shared_bytes
from .fragment_vector_io import contiguous_packet_lanes
from .register_layout import ANYWHERE
from .register_layout import LANES
from .register_layout import AxisPlan
from .register_layout import AxisReduction
from .register_layout import AxisTrace
from .register_layout import HeldRead
from .register_layout import HeldValue
from .register_layout import Spread
from .register_layout import plan_axes
from .register_loads import host_load_is_readonly

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from .fragment_domain import OwnershipMask

# A loop whose trip count is only known at launch counts as this many.
_UNKNOWN_TRIPS = 16
# A lane has 255 registers of 32 bits: a wider tile only spills.
_LANE_WORDS = 255
# The element statements one lane may unroll into; past it the DSL takes
# minutes to trace a program.
_MAX_UNROLLED = 1 << 14
# The words of its largest value that a lane of a first configuration holds.
_SEED_WORDS = 64
#: See ``reduced_values``.
ReducedValues: TypeAlias = "tuple[tuple[int, tuple[int, ...]], ...]"

_CASTS = frozenset(
    {
        torch.ops.aten._to_copy.default,
        torch.ops.prims.convert_element_type.default,
    }
)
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


def register_layout_supported(
    env: CompileEnvironment, graphs: list[GraphInfo], *, allow_unbound: bool = False
) -> bool:
    """Whether every operation of a root can hold its values in registers.

    A lane loads and stores its own elements without waiting for the others, so
    no load may read what the root writes, no two stores may overlap, and a
    store in a loop has to give an element to the same lane on every trip.
    """
    reductions = 0
    stored: set[str] = set()
    for info in reachable_graphs(graphs):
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
                if not fragment_warp_reduction_supported(node):
                    return False
                reductions += 1
            elif target is memory_ops.load:
                if not host_load_is_readonly(
                    node, env, graphs, allow_unbound=allow_unbound
                ):
                    return False
            elif target is memory_ops.store:
                source = node.args[0]
                if (
                    not isinstance(source, Node)
                    or source.target is not _tracing_ops._host_tensor
                    or source.args[0] in stored
                ):
                    return False
                stored.add(cast("str", source.args[0]))
            elif not (
                target in _RECIPES
                or _tracing_ops.is_for_loop_target(target)
                or isinstance(lowering, PointwiseLowering)
            ):
                return False
    return (
        reductions > 0
        and not _lanes_exchange_stores(env, graphs)
        and fragment_destinations_are_disjoint(env, graphs, allow_unbound=allow_unbound)
    )


def _elements(env: CompileEnvironment, block: int) -> object:
    """How many elements a block has that no option of the config gives a width: a whole
    axis all of them, where that is static, and a tile of ``hl.tile(n, block_size=2)``
    two.  One of ``hl.tile(n, block_size=2 * size)`` with a tunable ``size`` counts as the
    ``n`` of its loop, an estimate."""
    info = env.block_sizes[block]
    source = info.block_size_source
    if isinstance(source, FixedBlockSizeSource):
        width = env.specialize_expr(sympy.sympify(source.value))
        if width.is_number or info.size is None:
            return width
    return info.numel


def reduced_values(env: CompileEnvironment, graphs: list[GraphInfo]) -> ReducedValues:
    """The values that a root reduces: the bytes along the axes that no option of the
    config gives a width, and the blocks that are the other axes."""
    tiles = {*env.config_spec.block_sizes.valid_block_ids()}
    values = {}
    for info in graphs:
        for node in info.graph.nodes:
            if not isinstance(node.meta.get("lowering"), ReductionLowering):
                continue
            for source in node.all_input_nodes:
                value = source.meta.get("val")
                if not isinstance(value, torch.Tensor):
                    continue
                size, blocks = value.dtype.itemsize, []
                for extent in value.shape:
                    block = env.resolve_block_id(extent)
                    if block in tiles:
                        blocks.append(block)
                        continue
                    size_of_axis = extent if block is None else _elements(env, block)
                    expression = env.specialize_expr(sympy.sympify(size_of_axis))
                    size *= int(expression) if expression.is_number else 1
                values[size, tuple(blocks)] = None
    return tuple(values)


def words_of_largest(
    values: ReducedValues, block_size: Callable[[int], int | None]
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
    values: ReducedValues, block_size: Callable[[int], int | None], threads: int
) -> bool:
    """Whether the registers of a lane can hold its share of the largest of ``values``,
    where the lanes of a block of ``threads`` share it evenly."""
    return words_of_largest(values, block_size) <= threads * _LANE_WORDS


def block_threads_for(
    env: CompileEnvironment,
    graphs: list[GraphInfo],
    block_size: Callable[[int], int | None],
    choices: Sequence[int],
) -> int:
    """The smallest block whose lanes hold the largest reduced value of a root."""
    words = words_of_largest(reduced_values(env, graphs), block_size)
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
                if elements(user) > size:
                    return True
                if user.target in _VIEWS | _CASTS and broadcast(user, size):
                    return True
            return False

        kept = set()
        for info in self.graphs:
            for node in info.graph.nodes:
                lowering = node.meta.get("lowering")
                fake = node.meta.get("val")
                if (
                    isinstance(lowering, PointwiseLowering)
                    and not isinstance(lowering, ReductionLowering)
                    and node.target not in _RECIPES
                    and isinstance(fake, torch.Tensor)
                    and fake.dtype != torch.bool
                    and (len(node.users) > 1 or broadcast(node, elements(node)))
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
        self.walk_axes(self.plan.axes(variables), body)

    def walk_axes(
        self,
        axes: tuple[int | None, ...],
        body: Callable[[tuple[str, ...]], None],
        packet: int = 1,
    ) -> None:
        """``walk`` over planned axes, ``packet`` slots of the last one at a time."""
        assert self.plan is not None
        names: list[str] = []
        statements: list[ast.AST] = []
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
            self.at[name] = (axis, slot)
            self.sizes[name] = self.plan.spreads[axis].size - step + 1
            names.append(name)
        with self.cg.set_statements(statements):
            body(tuple(names))
        self.unrolled += count
        for statement in outer:
            self.cg.add_statement(statement)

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
        if words > _LANE_WORDS:
            raise exc.InvalidConfig(f"a lane would hold a value of {words} registers")
        name = self.df.new_var("register_tile")
        self.emit(
            f"{name} = cute.make_rmem_tensor(cute.make_layout(({', '.join(map(str, slots))},)), {self.dtype(dtype)})"
        )
        return name

    def hold(self, shape: tuple[int, ...], dtype: torch.dtype) -> tuple[int, Fragment]:
        """Registers for a value whose elements stay with the lanes computing them."""
        variables = self.trace.variables(shape)
        self.trace.walk(variables)
        index = len(self.trace.values)
        self.trace.values.append(HeldValue(variables, self.weight))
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
        index, result = self.hold(value.shape, value.dtype)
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
        # The walk drops a subscript after its last user; the recipe outlives it.
        value = super().memory(node, dict(values), False, defer_load=True)
        assert isinstance(value, Fragment)
        return (
            self.replicate(value)
            if self.layout_free(value)
            else self.materialize(value)
        )

    def store(self, node: Node, values: dict[Node, object]) -> None:
        sink = DirectStoreSink(node)
        super().memory(node, values, True, direct=sink)
        window = sink.window
        if window is None or sink.shape is None:
            raise exc.InvalidConfig("a register layout needs an unmasked store")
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
        count = self.packet(
            Fragment(sink.shape, dtype, lambda _: "0", window=window), axes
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
        if reduced is not None:
            live = tuple(v for v in outputs if v is not None)
            self.trace.reductions.append(AxisReduction(reduced, live, self.weight))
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
        total = name if dtype == compute_dtype else self.registers(axes, compute_dtype)
        identity = self.cast(
            self.scalar(Reduction.default_accumulator(kind, compute_dtype)),
            compute_dtype,
        )

        def add(place: str, value: str) -> None:
            self.emit(f"{place} = {self.cast(combine(place, value), compute_dtype)}")

        def place(coords: tuple[str, ...]) -> str:
            return f"{total}[{self.slots(coords, axes)}]"

        self.emit(f"{total}.fill({identity})")
        self.walk(
            (reduced, *outputs),
            lambda coords: add(place(coords[1:]), element(coords[1:], coords[:1])),
        )
        spread = Spread(1) if reduced is None else plan.spreads[plan.axis[reduced]]
        distance = spread.lanes // 2
        while distance:

            def shuffle(
                coords: tuple[str, ...], offset: int = distance * spread.lane_stride
            ) -> None:
                peer = self.df.new_var("register_peer")
                self.emit(
                    f"{peer} = cute.arch.shuffle_sync_bfly({place(coords)}, offset={offset}, mask=0xffffffff, mask_and_clamp=31)"
                )
                add(place(coords), peer)

            # One distance over every result before the next: the results are
            # independent, so their shuffles overlap.
            self.walk(outputs, shuffle)
            distance //= 2
        if spread.warps > 1:
            results = math.prod(shape)
            shared = self.share(results * spread.warps, compute_dtype)
            rank = f"{self.warp} // {spread.warp_stride} % {spread.warps}"

            def partial(coords: tuple[str, ...], warp: str) -> str:
                # Neighbouring lanes hold neighbouring results: with the warp
                # outermost, no two lanes of an access share a memory bank.
                return f"{shared}[({warp}) * {results} + {self.flatten(coords, shape)}]"

            # The lanes of the reduced axis all hold their warp's partial
            # result, and every warp along it has a part of its own.
            self.once(
                self.spare(*self.spreads(axes), replace(spread, lanes=1)),
                lambda: self.walk(
                    outputs,
                    lambda coords: self.emit(
                        f"{partial(coords, rank)} = {place(coords)}"
                    ),
                ),
            )

            self.walk(
                outputs,
                lambda coords: self.emit(f"{place(coords)} = {partial(coords, '0')}"),
            )
            for warp in range(1, spread.warps):

                def gather(coords: tuple[str, ...], warp: str = str(warp)) -> None:
                    add(place(coords), partial(coords, warp))

                self.walk(outputs, gather)
        if total != name:
            self.walk(
                outputs,
                lambda coords: self.emit(
                    f"{name}[{self.slots(coords, axes)}] = {self.cast(place(coords), dtype)}"
                ),
            )
        self.publish(index)
        return result

    def loop(self, node: Node, values: dict[Node, object]) -> list[Fragment]:
        info = self.graphs[cast("int", node.args[0])]
        assert isinstance(info, ForLoopGraphInfo)
        trips = 1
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
            trips *= (
                _UNKNOWN_TRIPS
                if begin is None or end is None or not stride
                else max(1, -(-(end - begin) // stride))
            )
        outer = self.weight
        self.weight *= trips
        try:
            return super().loop(node, values)
        finally:
            self.weight = outer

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
    """Emit the current root with its values in registers, or refuse the config."""
    env = CompileEnvironment.current()
    root = cg.current_root_graph_info
    assert root is not None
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
    plan = plan_axes(
        trace.trace,
        cast("int", config["cute_fragment_register_lanes"]),
        trace.threads // LANES,
        reduce_over_warps=bool(config.get("cute_fragment_register_warp_sums", False)),
    )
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
