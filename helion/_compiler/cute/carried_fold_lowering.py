"""The lowering of a carried fold: a tile loop as one reduction (CuTe).

Role: lowering (``plan``, ``lower_reduction``, ``finish``) and device-body
pass (``complete_carried_folds``).

``carried_fold.prove`` proves that a tile loop folds each tile's
``hl.reduce`` into loop-carried values with the reduction's own combine
function.  Such a loop is lowered as one reduction over its whole extent:
every thread folds the elements of its lanes into partials of its own, in a
tree, and the threads join once, behind the loop.  The carried value is the
first operand of the whole fold (its leftmost leaf; its rightmost one where
the statement passes the carried value as the right operand): the cell's
lowest thread starts its own fold from it.

The graph is generated as it is, in three steps:

- ``plan`` (``loop_carries.prepare_device_loop``) hangs a ``CarriedFoldPlan``
  on the device loop.  The update's nodes are not lowered
  (``CuteBackend.deferred_node_codegen``): nothing of the statement that
  folds the trips in sequence is emitted.
- ``lower_reduction`` (the ``hl.reduce`` node's lowering) renders the
  combine function once, as a template of statements, and leaves one marker
  statement where a lane's element is complete.  ``finish``
  (``loop_carries.finish_device_loop_body``) puts result names in the loop
  outputs' places and leaves markers ahead of the loop and behind it.  The
  markers are assignments that carry the fold's state the way the fold
  does (set ahead of the loop, updated once per lane, read behind the
  loop), so the lane passes place and keep them as they would the fold.
- ``complete_carried_folds`` runs behind the lane passes and replaces the
  markers.  Each execution of a lane marker is one element of the thread
  that runs it, whatever loops the lane passes left around it, so:

  - the lanes of a *group*, the trace-time copies of a lane loop, are
    folded in a balanced tree of the combine, neighbours first, with no
    accumulator: the copies that ``cute_lane_unroll`` made (their loads
    are issued together), or a rolled lane loop of at most 16 lanes, which
    the pass makes a trace-time loop; a lane of any other loop is a group
    of its own.  Where the tile takes a vector width
    (``cute_vector_widths``), a thread's lanes load as packets and a
    packet's vector lanes are a trace-time loop inside the lane loop: the
    nested trace-time loops are one group while they hold at most 32
    lanes.  A packet changes how a thread's elements are loaded and not
    which elements it holds or how it groups them.  A lane, grouped or
    rolled, enters a combine as a value of the device
    (``fold_valid_groups.device_value``), and so does the carried value:
    the DSL computes an operation of constants itself, in Python's
    arithmetic, and each of them may be one;
  - a group's partial enters the thread's *binary counter*: slot ``l``
    holds the partial of ``2**l`` groups; a new partial takes slot 0 when
    it is free, else it is combined with the slot's partial (the older one
    as the left operand) and the result moves on to the next slot.  That is
    one combine a group on average, and every partial is combined with one
    of its own size: an fp32 mean that takes its elements in sequence keeps
    each step's rounding, a tree halves what it inherits at every level.
    The counter is keyed by the thread's own count of partials, so a thread
    without an element in a trip skips the step.  The last slot folds in
    sequence what passes it, so any number of slots is correct;
  - behind the loop a thread folds its occupied slots, oldest first, the
    cell's lowest thread starting from the carried value, which is thus the
    first operand of the whole fold: it meets that thread's oldest partial,
    not the fold of all elements.  The threads of a
    cell then join: within a warp through shuffles, one butterfly stage a
    doubling with the lower lane as the left operand; the warps of a CTA
    through shared memory, each warp's partial stored by its first lane and
    folded by every thread in a tree after one barrier.

  A lane past the tile's extent is no element and is left out, as
  ``hl.reduce`` leaves padded elements out of a custom combine on CuTe.

What the fold assumes of the combine is what ``hl.reduce`` asks of it:
associativity (a thread's elements are regrouped) and, where a tile has
several threads, commutativity (the threads' partials interleave).  With
one thread on the tile and the carried values as the left operands, the
operands keep the reference's order: the carried value, then the elements
in theirs.  Where the statement passes the carried values as the right
operands, every combine here swaps its operands, which is the order of the
statement at one element a trip: the last element first and the carried
value last.  The reference, which runs the loop as one tile, takes the
elements in their order there and then the carried value; the two agree
for a commutative combine.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import numpy as np
import sympy

from ... import exc
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_ir import RootGraphInfo
from ..tile_strategy import DeviceGridState
from . import carried_fold
from ._ast_pass_utils import is_constexpr_range
from .dtypes import cute_unsigned_buffer_read
from .hoist_loop_invariant_recip import _REDO_LOAD_HELPER_PREFIXES
from .lane_cluster_split import loop_cluster_n
from .lane_loops.markers import _literal_range_trips
from .reduce_ops import _inline_combine
from .state import cute_codegen_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    import torch

    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import HelperFunctionGraphInfo
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState
    from ..reduction_strategy import BlockReductionStrategy
    from ..tile_strategy import DeviceLoopState
    from .carried_fold import CarriedFold


# The stand-in result of a node of a carried update, which the fold computes
# behind the loop (``Backend.deferred_node_codegen``).
DEFERRED_CARRIED_FOLD = object()

# The slots of a counter whose number of partials is not static: the last
# one folds in sequence what passes it.
_DYNAMIC_SLOTS = 16

# The most lanes of a rolled lane loop that are folded as one group.
_GROUP_LANES = 16

# The most lanes of nested trace-time loops that are folded as one group:
# the unrolled lanes of a thread, each a packet of vector lanes.
_NESTED_GROUP_LANES = 32


def _unsupported(reason: str) -> exc.BackendUnsupported:
    return exc.BackendUnsupported(
        "cute", f"hl.reduce custom combine function folded over a tile loop: {reason}"
    )


@dataclasses.dataclass
class CombineTemplate:
    """The combine function as the source of its statements: ``outs`` are
    the names they leave the combine of the operands named ``left`` and
    ``right`` in."""

    source: list[str]
    left: list[str]
    right: list[str]
    outs: list[str]

    def instantiate(
        self,
        new_var: Callable[[str], str],
        left: Sequence[str],
        right: Sequence[str],
    ) -> tuple[list[ast.stmt], list[str]]:
        """The statements for the operand expressions ``left`` and
        ``right``, every name they define renamed, and the names of the
        results."""
        parsed = [ast.parse(text).body[0] for text in self.source]
        renames: dict[str, str] = {}
        for statement in parsed:
            for node in ast.walk(statement):
                if (
                    isinstance(node, ast.Name)
                    and isinstance(node.ctx, ast.Store)
                    and node.id not in renames
                ):
                    renames[node.id] = new_var(node.id)
        operands = dict(zip((*self.left, *self.right), (*left, *right), strict=True))

        class Rename(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id in renames:
                    node.id = renames[node.id]
                elif node.id in operands:
                    return ast.parse(f"({operands[node.id]})", mode="eval").body
                return node

        statements = [
            statement_from_string(ast.unparse(Rename().visit(statement)))
            for statement in parsed
        ]
        return statements, [renames[name] for name in self.outs]


@dataclasses.dataclass
class CarriedFoldPlan:
    proof: CarriedFold
    loop: DeviceLoopState
    # The name the markers carry the fold's state in.
    state_var: str
    # The device loop's induction variable.
    offset_var: str
    # The loop's trips when its extent and block size are static.
    static_trips: int | None
    # Whether the loop is a direct statement of a root, outside every branch
    # and lane loop: only then may the threads of a tile join behind it.
    collective: bool
    # The DSL type of each position's values.
    dtypes: list[str] = dataclasses.field(default_factory=list)
    template: CombineTemplate | None = None
    # The tile's threads, the lanes below them in a warp and the index of a
    # thread among them.
    threads: int = 1
    pre: int = 1
    thread_index: str = "0"
    results: list[str] = dataclasses.field(default_factory=list)


def plan(
    info: ForLoopGraphInfo, state: CodegenState, loop: DeviceLoopState
) -> CarriedFoldPlan | None:
    """The plan of the device loop ``loop`` that lowers the loop graph
    ``info``, when that is a proven carried fold."""
    cg = state.codegen
    proof = carried_fold.proven(info, cg.codegen_graphs)
    if proof is None or state.fx_node is None:
        return None
    carried = carried_fold.carried_arguments_of(state.fx_node, len(proof.inputs))
    if carried != [*proof.captured] or len(loop.block_id_to_info) != 1:
        return None
    codegen_state = cute_codegen_state(cg)
    collective = (
        any(
            isinstance(graph, RootGraphInfo) and graph.graph is state.fx_node.graph
            for graph in cg.codegen_graphs
        )
        and not codegen_state.branch_path
        and not codegen_state.synthetic_arange_axes
        and not codegen_state.synthetic_arange_lane_exprs
        and all(
            isinstance(active, DeviceGridState) and not active.has_lane_loops()
            for loops in cg.active_device_loops.values()
            for active in loops
        )
    )
    block_id = info.block_ids[0]
    dim = loop.block_id_to_info[block_id]
    static_trips = None
    block_size = state.device_function.resolved_block_size(block_id)
    if (
        isinstance(dim.begin_expr, sympy.Integer)
        and isinstance(dim.end_expr, sympy.Integer)
        and isinstance(block_size, int)
        and block_size > 0
    ):
        extent = max(0, int(dim.end_expr) - int(dim.begin_expr))
        static_trips = -(-extent // block_size)
    fold = CarriedFoldPlan(
        proof=proof,
        loop=loop,
        state_var=state.device_function.new_var("carried_fold", dce=False),
        offset_var=loop.strategy.offset_var(block_id),
        static_trips=static_trips,
        collective=collective,
    )
    codegen_state.carried_folds[fold.state_var] = fold
    codegen_state.carried_fold_loops[loop.region_instance] = fold
    for node in proof.deferred_nodes():
        codegen_state.carried_fold_nodes[node] = fold
    codegen_state.carried_fold_nodes[proof.reduction] = fold
    return fold


def loop_plan(cg: GenerateAST, loop: DeviceLoopState) -> CarriedFoldPlan | None:
    """The plan of the device loop ``loop``."""
    return cute_codegen_state(cg).carried_fold_loops.get(loop.region_instance)


def active_plan(state: CodegenState) -> CarriedFoldPlan | None:
    """The plan whose reduction is the ``hl.reduce`` node being lowered."""
    assert state.fx_node is not None
    fold = cute_codegen_state(state.codegen).carried_fold_nodes.get(state.fx_node)
    if fold is None or fold.proof.reduction is not state.fx_node:
        return None
    return fold


def is_deferred(cg: GenerateAST, node: torch.fx.Node) -> bool:
    """Whether ``node`` belongs to the update of a planned carried fold."""
    fold = cute_codegen_state(cg).carried_fold_nodes.get(node)
    return fold is not None and fold.proof.reduction is not node


def lower_reduction(
    fold: CarriedFoldPlan,
    state: CodegenState,
    helper_graph_info: HelperFunctionGraphInfo,
    value_names: list[str],
    fake_inputs: list[torch.Tensor],
    strategy: BlockReductionStrategy,
    mask: str | None,
) -> list[ast.AST]:
    """Leave the marker of one lane's element: the tile's index (which keeps
    the marker in the tile's lane loops), whether the lane is an element,
    and the element's values."""
    backend = CompileEnvironment.current().backend
    fn = state.device_function
    block_id = strategy.block_index
    loop = fold.loop
    if loop.lane_loop_blocks - {block_id}:
        raise _unsupported(
            "the loop's body runs in the lanes of another block or in vector lanes"
        )
    if loop_cluster_n(loop, block_id) not in (None, 1):
        raise _unsupported("the tile is cut across the CTAs of a cluster")
    active = state.codegen.active_device_loops.get(block_id, ())
    if strategy._reduction_block_has_lane_loops() or not (
        active and active[-1] is loop
    ):
        raise _unsupported("the reduction is not a statement of the loop's own body")
    threads = strategy._reduction_thread_count()
    if threads > 1:
        axis = loop.block_thread_axes.get(block_id)
        sizes = state.codegen._strategy_thread_axis_sizes()
        planned = strategy._planned_thread_dims()
        if (
            not fold.collective
            or axis is None
            or loop.thread_axis_sizes.get(axis) != threads
            or sizes.get(axis, 1) != threads
            or any(sizes.get(below, 1) != planned[below] for below in range(axis + 1))
        ):
            raise _unsupported(
                f"{threads} threads on a tile whose loop is no direct statement "
                "of a root, or whose thread group the launch does not prove"
            )
        pre = 1
        for below in range(axis):
            pre *= sizes.get(below, 1)
        whole_warps = (
            pre == 1
            and threads % 32 == 0
            and all(size == 1 for other, size in sizes.items() if other != axis)
            and all(size == 1 for other, size in enumerate(planned) if other != axis)
        )
        one_warp = (
            pre * threads <= 32 and not threads & (threads - 1) and not pre & (pre - 1)
        )
        if not (one_warp or whole_warps):
            raise _unsupported(
                f"{threads} threads, {pre} lanes apart, are neither a thread "
                "group of one warp nor the whole warps of a CTA"
            )
        fold.threads = threads
        fold.pre = pre
        fold.thread_index = backend.thread_index_expr(axis=axis)
    fold.dtypes = [backend.dtype_str(fake.dtype) for fake in fake_inputs]
    left = [fn.new_var("fold_left", dce=True) for _ in fake_inputs]
    right = [fn.new_var("fold_right", dce=True) for _ in fake_inputs]
    statements: list[ast.AST] = []
    with state.codegen.set_statements(statements):
        outs = _inline_combine(state, helper_graph_info, left, right, fake_inputs)
    fold.template = CombineTemplate(
        [ast.unparse(statement) for statement in statements], left, right, outs
    )
    index = strategy.index_var(block_id)
    present = "True" if mask is None else mask
    state.add_statement(
        f"{fold.state_var} = ({fold.state_var}, {index}, {present}, "
        f"{', '.join(value_names)})"
    )
    return [expr_from_string(name) for name in value_names]


def finish(
    fold: CarriedFoldPlan,
    state: CodegenState,
    outputs: list[object],
    initials: dict[int, str],
) -> None:
    """Name the loop's outputs and leave the markers around the loop."""
    if fold.template is None:
        raise _unsupported("the loop's reduction was not lowered")
    fn = state.device_function
    loop = fold.loop
    loop.outer_prefix.append(statement_from_string(f"{fold.state_var} = 0"))
    for position in range(len(fold.proof.inputs)):
        if position not in initials:
            raise _unsupported("a carried value has no initial value")
        result = fn.new_var("folded", dce=False)
        fold.results.append(result)
        loop.outer_suffix.append(
            statement_from_string(
                f"{result} = ({fold.state_var}, {position}, {initials[position]})"
            )
        )
        outputs[position] = expr_from_string(result)


# --------------------------------------------------------------------------
# The device-body pass.


@dataclasses.dataclass
class _Site:
    """A statement and where it stands: the list that holds it and the
    compound statements around it, outermost first, each with the list that
    holds it."""

    holder: list[ast.stmt]
    statement: ast.stmt
    parents: list[tuple[ast.stmt, list[ast.stmt]]]


def _statement_lists(statement: ast.stmt) -> list[list[ast.stmt]]:
    lists = []
    for name in ("body", "orelse", "finalbody"):
        value = getattr(statement, name, None)
        if isinstance(value, list):
            lists.append(value)
    return lists


def _find_sites(
    body: list[ast.stmt], matches: Callable[[ast.stmt], bool]
) -> list[_Site]:
    sites: list[_Site] = []

    def walk(
        statements: list[ast.stmt], parents: list[tuple[ast.stmt, list[ast.stmt]]]
    ) -> None:
        for statement in statements:
            if matches(statement):
                sites.append(_Site(statements, statement, parents))
            else:
                for nested in _statement_lists(statement):
                    walk(nested, [*parents, (statement, statements)])

    walk(body, [])
    return sites


def _marker_kind(statement: ast.stmt, state_var: str) -> str | None:
    """Which marker of the fold whose state is ``state_var`` ``statement``
    is: ``begin``, ``lane`` or ``end``."""
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
        return None
    target = statement.targets[0]
    value = statement.value
    if not isinstance(target, ast.Name):
        return None
    if target.id == state_var:
        if isinstance(value, ast.Constant):
            return "begin"
        if (
            isinstance(value, ast.Tuple)
            and value.elts
            and isinstance(value.elts[0], ast.Name)
            and value.elts[0].id == state_var
        ):
            return "lane"
        return None
    if (
        isinstance(value, ast.Tuple)
        and len(value.elts) == 3
        and isinstance(value.elts[0], ast.Name)
        and value.elts[0].id == state_var
    ):
        return "end"
    return None


def _is_marker(state_var: str, statement: ast.stmt, *, kind: str | None = None) -> bool:
    found = _marker_kind(statement, state_var)
    return found is not None and kind in (None, found)


def _constexpr_trips(loop: ast.stmt) -> int | None:
    """The trips of a trace-time loop ``for _ in cutlass.range_constexpr(n)``."""
    if not isinstance(loop, ast.For) or not is_constexpr_range(loop):
        return None
    return _literal_range_trips(loop)


def _group_chain(site: _Site) -> list[tuple[ast.For, list[ast.stmt]]]:
    """The trace-time loops whose copies of the lane marker at ``site`` are
    one group, outermost first, each with the list that holds it: the loop
    around the marker and the trace-time loops directly around that one (the
    unrolled lanes of a thread around a packet's vector lanes) while the
    group stays within ``_NESTED_GROUP_LANES`` lanes.  Empty where the
    marker stands in no trace-time loop."""
    chain: list[tuple[ast.For, list[ast.stmt]]] = []
    lanes = 1
    for loop, holder in reversed(site.parents):
        trips = _constexpr_trips(loop)
        if trips is None or (chain and lanes * trips > _NESTED_GROUP_LANES):
            break
        assert isinstance(loop, ast.For)
        if loop.orelse:
            break
        chain.append((loop, holder))
        lanes *= trips
    chain.reverse()
    return chain


def _chain_lanes(chain: list[tuple[ast.For, list[ast.stmt]]]) -> int:
    """The lanes of the group that the loops of ``_group_chain`` run."""
    lanes = 1
    for loop, _holder in chain:
        trips = _constexpr_trips(loop)
        assert trips is not None
        lanes *= trips
    return lanes


_FLOATS: dict[str, Callable[[Any], Any]] = {
    "Float32": np.float32,
    "Float64": np.float64,
}
_COMPARES: dict[str, Callable[[Any, Any], Any]] = {
    "eq": operator.eq,
    "ne": operator.ne,
    "lt": operator.lt,
    "le": operator.le,
    "gt": operator.gt,
    "ge": operator.ge,
}
_AST_COMPARES: dict[type, Callable[[Any, Any], Any]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_ARITHMETIC: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
}


def _exact_in(kind: str, value: object) -> object | None:
    """The number ``value`` as the DSL float type ``kind`` holds it, or None
    where the type would round it (or it is a NaN).

    The DSL keeps a literal at full Python precision until it emits it and
    computes with literals in Python arithmetic, so ``cutlass.Float32(0.1)``
    is 0.1 in a trace-time operation and fp32's nearest number at run time.
    A literal that its type holds exactly is the same number in both, and in
    the folder."""
    if isinstance(value, np.floating):
        value = float(value)
    if type(value) is int and abs(value) > 2**53:
        return None
    with np.errstate(all="ignore"):
        narrowed = _FLOATS[kind](value)
    return narrowed if float(narrowed) == value else None


def _literal(node: ast.AST) -> tuple[str, object] | None:
    """The literal ``node`` spells: ``("py", value)`` for a Python scalar,
    ``("Float32", value)`` or ``("Float64", value)`` for a DSL float built
    from one that the type holds exactly (``_exact_in``), ``("Boolean",
    value)`` for a DSL Boolean.  A literal that stands for a value of the
    device (``_DEVICE``) is one where that value is the literal's own
    number (``_handed_on_unchanged``): the folder may compute with it."""
    if _marked(node):
        literal = _literal(cast("ast.Call", node).args[0])
        if literal is None or not _handed_on_unchanged(literal):
            return None
        return literal
    if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
        return "py", node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        return "py", -cast("float", node.operand.value)
    if (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "cutlass"
        and node.func.attr in (*_FLOATS, "Boolean")
    ):
        inner = _literal(node.args[0])
        if node.func.attr == "Boolean":
            if inner is not None and type(inner[1]) is bool:
                return "Boolean", inner[1]
        elif inner is not None and type(inner[1]) is not bool:
            value = _exact_in(node.func.attr, inner[1])
            if value is not None:
                return node.func.attr, value
    return None


def _is_negative_zero(value: object) -> bool:
    return (
        isinstance(value, (float, np.floating))
        and value == 0
        and math.copysign(1.0, float(value)) < 0
    )


def _literal_expr(kind: str, value: object) -> ast.expr | None:
    """The canonical spelling of a literal, or None for a value that has
    none: a NaN, an infinity, or a negative zero (the DSL caches a float
    constant by Python equality, which gives a ``-0.0`` the ``0.0`` of its
    insertion context; ``CuteBackend.scalar_literal_expr``)."""
    if kind == "py":
        if type(value) is float and (
            not math.isfinite(value) or _is_negative_zero(value)
        ):
            return None
        return ast.parse(repr(value), mode="eval").body
    if kind == "Boolean":
        return ast.parse(f"cutlass.Boolean({bool(value)!r})", mode="eval").body
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number) or _is_negative_zero(number):
        return None
    return ast.parse(f"cutlass.{kind}({number!r})", mode="eval").body


def _flushed(value: object) -> bool:
    """Whether ``value`` is a subnormal float: an operation that flushes
    subnormals to zero (``ftz``) does not compute with it what IEEE
    arithmetic does."""
    if not isinstance(value, np.floating):
        return False
    return value != 0 and bool(abs(value) < np.finfo(type(value)).tiny)


def _same_kind(
    left: tuple[str, object], right: tuple[str, object]
) -> tuple[str, object, object] | None:
    """Two literals as operands of one DSL operation: a Python scalar takes
    the DSL type of the other operand, where that type holds it exactly;
    two DSL types have to agree.  A Python integer outside Int32 is an
    Int64 to the DSL, which makes its operation with a Float32 an fp64 one:
    no operation of that type."""
    (left_kind, left_value), (right_kind, right_value) = left, right
    if type(left_value) is bool or type(right_value) is bool:
        return None
    if left_kind == right_kind:
        return left_kind, left_value, right_value
    if right_kind == "py":
        swapped = _same_kind(right, left)
        return None if swapped is None else (swapped[0], swapped[2], swapped[1])
    if left_kind == "py":
        if (
            right_kind == "Float32"
            and type(left_value) is int
            and not -(2**31) <= left_value < 2**31
        ):
            return None
        converted = _exact_in(right_kind, left_value)
        return None if converted is None else (right_kind, converted, right_value)
    return None


def _float_operands(
    left: tuple[str, object], right: tuple[str, object]
) -> tuple[str, object, object] | None:
    """Two literals as the operands of an operation that every way of
    computing it agrees on: ``("int", a, b)`` for two Python integers (which
    Python computes with, when the kernel is traced), else the float type
    the operation has and the operands as that type holds them, exactly and
    as normal numbers or zeros.  A Python float is an fp32 number to the
    DSL where it meets no wider type, and a Python integer that meets a
    float an Int32 (a wider one is an Int64, whose operation with an fp32
    number is an fp64 one)."""
    operands = _same_kind(left, right)
    if operands is None:
        return None
    kind, left_value, right_value = operands
    if kind == "py":
        if type(left_value) is int and type(right_value) is int:
            return "int", left_value, right_value
        if not all(
            type(value) is float or _in_int32(value)
            for value in (left_value, right_value)
        ):
            return None
        kind = "Float32"
    left_value = _exact_in(kind, left_value)
    right_value = _exact_in(kind, right_value)
    if (
        left_value is None
        or right_value is None
        or _flushed(left_value)
        or _flushed(right_value)
    ):
        return None
    return kind, left_value, right_value


def _in_int32(value: object) -> bool:
    return type(value) is int and -(2**31) <= value < 2**31


# The copy for a group whose index conditions all hold (``cute_fold_valid_groups``)
# resolves the selects on those conditions.  The DSL runs such a select on
# the device and hands on the selected operand as a value of the device of
# the operand's type (it refuses a select whose operands differ in type); a
# constant among the operands is rounded to that type there.  A constant
# that stood in the select's place as it is written would be a number the
# DSL computes with itself when it traces the kernel, in Python's
# arithmetic: floats at full precision (narrowed when a result is emitted),
# integers without a width, a division by zero an error.  So the copy never
# holds one there.  The operand that a resolved select keeps is wrapped in a
# call of ``device_value`` (``fold_valid_groups.py``), which makes a constant
# the value of the device that the select hands on and leaves any other
# value alone, and so is every literal that the folder computes from such
# an operand.  What the DSL is handed in the copy is then what it is handed
# in the general copy: a value of the device wherever a select's result
# stood.  Nothing has to be known about the statements around it.
#
# This stands for selects that the DSL runs on the device.  Where Python
# decides a select of the general copy (its condition is a bare Python
# value when the kernel is traced, or a constant of a DSL type, which CuTe
# DSL 4.9.0 decides as Python's) the operand goes on as it is and the
# other operand is not evaluated, so there the group runs its general copy
# alone (``fold_valid_groups.all_hold``) and the copy is not traced
# (``guard_valid_copies``).
_DEVICE = carried_fold.DEVICE_VALUE
_ALL_HOLD = carried_fold.ALL_HOLD


def _marked(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == _DEVICE
        and len(node.args) == 1
    )


def _is_load(node: ast.AST) -> bool:
    """Whether the expression ``node`` is a load from memory as it stands
    (a pointer's ``load()``, or one of the backend's load helpers): a value
    of the device."""
    if not isinstance(node, ast.Call):
        return False
    path = ast.unparse(node.func)
    return path.endswith(".load") or path.startswith(_REDO_LOAD_HELPER_PREFIXES)


def _mark(node: ast.expr) -> ast.expr:
    """``node`` as a value of the device (``_DEVICE``).  A load is one as
    it stands, and stays the statement that the passes behind this one
    read."""
    if _marked(node) or _is_load(node):
        return node
    return ast.Call(func=ast.Name(id=_DEVICE, ctx=ast.Load()), args=[node], keywords=[])


def _selected_value(kept: ast.expr) -> ast.expr:
    """The operand ``kept`` as a select that the DSL runs on the device
    hands it on: a value of the device (``_DEVICE``), in a call of its own
    for every select, because the DSL's select decides what it hands on of
    a tuple or a list (it unwraps a list of one element), each select for
    itself.  A load, and a scalar literal that is a value of the device
    already, need no second."""
    if _is_load(kept) or (_marked(kept) and _literal(kept) is not None):
        return kept
    return ast.Call(func=ast.Name(id=_DEVICE, ctx=ast.Load()), args=[kept], keywords=[])


def _exposes(node: ast.AST) -> bool:
    """Whether ``node`` holds a value that only this copy holds as a
    constant: the general copy computes it on the device."""
    return any(_marked(child) for child in ast.walk(node))


def _handed_on_unchanged(literal: tuple[str, object]) -> bool:
    """Whether a literal is the number that a select on the device hands on,
    where the DSL gives a bare scalar a type (Float32 for a float, Int32
    for an integer) and narrows it: a float that fp32 (or the float type it
    is written in) holds exactly as a normal number or a positive zero, an
    integer of Int32, a Boolean."""
    kind, value = literal
    if type(value) is bool:
        return True
    if type(value) is int:
        return _in_int32(value)
    held = _exact_in("Float32" if kind == "py" else kind, value)
    return held is not None and not _flushed(held) and not _is_negative_zero(held)


class _Literals(ast.NodeTransformer):
    """Fold the operations whose operands are all literals, where every way
    of computing them gives one value: the DSL's trace-time arithmetic on
    literals (Python's, at full precision), the device's arithmetic on the
    same values (which the general copy of a group runs where a select kept
    them from being literals) and this folder.  That is an add, a
    subtraction, a product, a negation and a comparison of fp32 or fp64
    literals that their type holds exactly (``_exact_in``) and whose result
    it holds exactly too, of Python integers within Int32, a division by a
    power of two (the exact quotient, which an approximate division returns
    too), and a select with a literal condition, which is the operand it
    selects.  Nothing is folded from or into a subnormal number (an
    operation that flushes them to zero computes something else) or into a
    negative zero (``_literal_expr``).  Any other operation stays as it is.

    A literal computed from one that stands for a value of the device
    (``_DEVICE``) stands for one too.  A select with a literal condition is
    Python's where the condition is a bare Python value in the general copy
    as well: it hands on the operand as it is.  A condition that is a value
    of the device in the general copy is a select that the DSL runs on the
    device: its operand is one of the device (``_selected_value``).  A
    select on a bare constant of a DSL type stays as it is written, as the
    general copy has it: the DSL runs it on the device up to its release
    4.8.1 and decides it when it traces from 4.9.0 on
    (``fold_valid_groups``), in both copies alike.
    So a comparison of literals folds to a bare Boolean where
    both are bare Python scalars, which Python compares, and to a DSL
    Boolean otherwise, as the DSL's comparison gives.  ``env`` maps the
    names that hold a literal to it."""

    def __init__(self, env: dict[str, ast.expr]) -> None:
        self.env = env

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if isinstance(node.ctx, ast.Load) and node.id in self.env:
            return ast.parse(ast.unparse(self.env[node.id]), mode="eval").body
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        node.test = self.visit(node.test)
        test = _literal(node.test)
        exposed = _exposes(node.test)
        if test is not None and type(test[1]) is bool and (exposed or test[0] == "py"):
            kept = cast("ast.expr", self.visit(node.body if test[1] else node.orelse))
            return _selected_value(kept) if exposed else kept
        node.body = self.visit(node.body)
        node.orelse = self.visit(node.orelse)
        return node

    def _folded(self, node: ast.expr, kind: str, value: object) -> ast.expr:
        """The literal that ``node`` folds to, marked where ``node`` holds a
        marked one; ``node`` where the value has no spelling."""
        literal = _literal_expr(kind, value)
        if literal is None:
            return node
        return _mark(literal) if _exposes(node) else literal

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        literal = _literal(node.operand)
        if not isinstance(node.op, ast.USub) or literal is None:
            return node
        kind, value = literal
        if type(value) is bool or (type(value) is int and not _in_int32(-value)):
            return node
        if type(value) is not int and (value == 0 or _flushed(value)):
            # The negative zero has no spelling here.
            return node
        return self._folded(node, kind, -value)  # type: ignore[operator]

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        left, right = _literal(node.left), _literal(node.right)
        if left is None or right is None:
            return node
        operands = _float_operands(left, right)
        if operands is None:
            return node
        kind, left_value, right_value = operands
        if kind == "int":
            if type(node.op) not in _ARITHMETIC:
                return node
            value = _ARITHMETIC[type(node.op)](left_value, right_value)
            # Python's integers have no width: beyond Int32 an operand is
            # an Int64 to the DSL and a run-time result would have wrapped.
            if not all(map(_in_int32, (left_value, right_value, value))):
                return node
            return self._folded(node, "py", value)
        if type(node.op) in _ARITHMETIC:
            # In Python's arithmetic, as the DSL computes it; folded where
            # the type holds the result, which the device then computes too.
            value = _exact_in(
                kind,
                _ARITHMETIC[type(node.op)](float(left_value), float(right_value)),  # type: ignore[arg-type]
            )
        elif isinstance(node.op, ast.Div):
            value = _exact_quotient(left_value, right_value)
        else:
            return node
        if value is None or _flushed(value):
            return node
        if left[0] == right[0] == "py":
            return self._folded(node, "py", float(value))  # type: ignore[arg-type]
        return self._folded(node, kind, value)

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if len(node.ops) != 1 or type(node.ops[0]) not in _AST_COMPARES:
            return node
        return self._compare(
            node, _AST_COMPARES[type(node.ops[0])], node.left, node.comparators[0]
        )

    def _compare(
        self,
        node: ast.expr,
        compare: Callable[[Any, Any], Any],
        left_node: ast.expr,
        right_node: ast.expr,
    ) -> ast.expr:
        left, right = _literal(left_node), _literal(right_node)
        if left is None or right is None:
            return node
        operands = _float_operands(left, right)
        if operands is None:
            return node
        _kind, left_value, right_value = operands
        kind = "py" if left[0] == right[0] == "py" else "Boolean"
        return self._folded(node, kind, bool(compare(left_value, right_value)))

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if _marked(node):
            node.args[0] = self.visit(node.args[0])
            return node
        self.generic_visit(node)
        path = ast.unparse(node.func)
        if (
            path.startswith("operator.")
            and path[9:] in _COMPARES
            and len(node.args) == 2
        ):
            return self._compare(node, _COMPARES[path[9:]], *node.args)
        if path == "cute.math.div" and len(node.args) == 2:
            left, right = _literal(node.args[0]), _literal(node.args[1])
            if left is None or right is None:
                return node
            operands = _float_operands(left, right)
            if operands is None or operands[0] == "int":
                return node
            value = _exact_quotient(operands[1], operands[2])
            if value is None:
                return node
            # The DSL emits this division for the device whatever its
            # operands: its quotient is a value of the device.
            kind = "py" if left[0] == right[0] == "py" else operands[0]
            quotient = _literal_expr(kind, float(value) if kind == "py" else value)  # type: ignore[arg-type]
            return node if quotient is None else _mark(quotient)
        literal = _literal(node)
        if literal is not None:
            return self._folded(node, *literal)
        return node


# The divisors for which an approximate fp32 division is a product with
# the reciprocal: ``div.approx.f32`` returns zero for a larger one, and a
# smaller one is subnormal.
_APPROX_DIVISOR_MIN = 2.0**-126
_APPROX_DIVISOR_MAX = 2.0**126


def _exact_quotient(left: object, right: object) -> object | None:
    """``left / right`` where the divisor is a power of two within the range
    of an approximate division, both operands are zero or normal numbers
    and so is the quotient: the exact value, whatever the division (an
    approximate one, and one that flushes subnormal operands to zero,
    return it too)."""
    divisor = float(right)  # type: ignore[arg-type]
    if (
        not math.isfinite(divisor)
        or not _APPROX_DIVISOR_MIN <= abs(divisor) <= _APPROX_DIVISOR_MAX
        or math.frexp(abs(divisor))[0] != 0.5
        or _flushed(left)
        or _flushed(right)
    ):
        return None
    with np.errstate(all="ignore"):
        value = left / right  # type: ignore[operator]
    if not np.isfinite(value) or (
        abs(value) < np.finfo(type(value)).tiny and (value != 0 or left != 0)
    ):
        # A subnormal quotient, or one that underflowed to zero.
        return None
    return value


def _fold_statement_literals(
    statements: list[ast.stmt], env: dict[str, ast.expr]
) -> None:
    """Fold the literals of ``statements`` in place.  A name that a list of
    statements assigns once, to a literal, is that literal for the
    statements behind it; the body of a trace-time loop is a list of its
    own, whose copies all assign the same literals.  A name that a loop
    assigns is none of that: its value changes with the trip, in the loop
    and behind it."""
    assigned: dict[str, int] = {}
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                assigned[node.id] = assigned.get(node.id, 0) + 1
    for statement in statements:
        if isinstance(statement, ast.For):
            carried = {
                node.id
                for node in ast.walk(statement)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            }
            for name in carried:
                env.pop(name, None)
            _fold_statement_literals(statement.body, dict(env))
            continue
        if isinstance(statement, ast.Assign):
            statement.value = _Literals(env).visit(statement.value)
            target = statement.targets[0]
            if (
                len(statement.targets) == 1
                and isinstance(target, ast.Name)
                and assigned.get(target.id) == 1
                and _literal(statement.value) is not None
            ):
                env[target.id] = statement.value
        elif isinstance(statement, ast.Expr):
            statement.value = _Literals(env).visit(statement.value)


def _reads_memory(node: ast.AST) -> bool:
    """Whether the expression ``node`` holds a load or reads a trace-time
    list (the loads the lane unroll issued ahead)."""
    for child in ast.walk(node):
        if isinstance(child, ast.Subscript) and isinstance(child.value, ast.Name):
            return True
        if isinstance(child, ast.Call):
            path = ast.unparse(child.func)
            if path.endswith(".load") or path.startswith("cute.arch.load"):
                return True
    return False


def _is_index(
    expr: ast.AST, pure: set[str], everywhere: dict[str, int], state_var: str
) -> bool:
    """Whether ``expr`` reads no load: its names are in ``pure`` (assigned by
    the lane's own statements from values that read none) or assigned
    nowhere in the group (``everywhere`` counts the group's assignments)."""
    if _reads_memory(expr):
        return False
    return all(
        node.id in pure or (node.id not in everywhere and node.id != state_var)
        for node in ast.walk(expr)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    )


def _conjuncts(test: ast.expr) -> list[ast.expr]:
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return [part for value in test.values for part in _conjuncts(value)]
    return [test]


def _resolvable(
    node: ast.AST,
    is_predicate: Callable[[ast.expr], bool],
    selects: set[int] | None = None,
) -> Iterator[ast.expr]:
    """The conditions, conjunct by conjunct and in the order Python
    evaluates them, of the selects in ``node`` that the copy for valid
    lanes may resolve: those whose condition is predicates alone, where
    Python evaluates them whenever it evaluates ``node``.  ``selects``
    takes the ``id`` of each such select.

    The group's condition evaluates each of these when the kernel is
    traced, the next one only where the one before is a value of the
    device (``guard_valid_copies``).  That is no more than the general copy
    evaluates: behind a value of the device an ``and`` evaluates its next
    operand and a select both of its operands.  A condition with anything
    else in it gives no predicate, and nothing inside such a select does
    (``False and 7 // lane > 0`` never divides; the select's operands are
    evaluated only as its condition decides).  Nor does what Python may
    skip: an operand of ``and`` or ``or`` behind the first, a comparison
    behind the first of a chain, the body of a lambda or a comprehension."""
    if isinstance(node, ast.IfExp):
        parts = _conjuncts(node.test)
        if all(is_predicate(part) for part in parts):
            if selects is not None:
                selects.add(id(node))
            # (Its other operand is dropped with the select.)
            yield from parts
            yield from _resolvable(node.body, is_predicate, selects)
        return
    children: Sequence[ast.AST]
    if isinstance(node, ast.BoolOp):
        children = node.values[:1]
    elif isinstance(node, ast.Compare):
        children = [node.left, *node.comparators[:1]]
    elif isinstance(
        node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    ):
        children = []
    else:
        children = [*ast.iter_child_nodes(node)]
    for child in children:
        yield from _resolvable(child, is_predicate, selects)


def _is_simple(statement: ast.stmt) -> bool:
    return isinstance(statement, (ast.Assign, ast.Expr))


@dataclasses.dataclass
class _PredicateLoop:
    """The index conditions that the lanes of one trace-time loop of a group
    test: the statements of a lane that the conditions (and the loops
    nested in the lane) read, in order, the conditions, each once for the
    group, and the same for the trace-time loops nested in a lane."""

    loop: ast.For
    kept: list[ast.stmt]
    tests: list[str]
    nested: list[_PredicateLoop]


@dataclasses.dataclass
class _GroupPredicates:
    """The index conditions the lanes of a group test."""

    loops: list[_PredicateLoop]
    # The source of every condition, which the copy for a group in which
    # they all hold resolves.  (By its spelling: ``_group_predicates``
    # gives a group no predicates where a spelling is that of a condition
    # that is no predicate where it stands.)
    sources: frozenset[str]


def _group_predicates(
    holder: list[ast.stmt], state_var: str
) -> _GroupPredicates | None:
    """The predicates of the group that the statements ``holder`` run, or
    None where the group has no form to copy: statements other than
    assignments, calls and trace-time loops of them (nested: a packet's
    vector lanes in a thread's unrolled lanes), or no index condition.

    A predicate is a condition that reads no load: the names it reads are
    assigned outside the group, or once in the statements of the lane, or
    of a loop around it, from values that read no load either.  The
    predicates are the lane's own presence and the conjuncts of the
    conditions of the selects that the copy may resolve (``_resolvable``),
    in the order the lane evaluates them."""
    everywhere: dict[str, int] = {}
    for statement in holder:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                everywhere[node.id] = everywhere.get(node.id, 0) + 1
    sources: set[str] = set()
    # The selects and the lane markers whose conditions are predicates
    # where they stand.
    selects: set[int] = set()
    present: set[int] = set()
    computed: set[tuple[object, ...]] = set()

    class NoForm(Exception):
        pass

    def scan(
        loop: ast.stmt, outer_pure: set[str], context: tuple[object, ...]
    ) -> _PredicateLoop | None:
        if (
            not isinstance(loop, ast.For)
            or _constexpr_trips(loop) is None
            or loop.orelse
        ):
            raise NoForm
        local: dict[str, int] = {}
        for node in ast.walk(loop):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                local[node.id] = local.get(node.id, 0) + 1
        pure = outer_pure | {
            node.id for node in ast.walk(loop.target) if isinstance(node, ast.Name)
        }
        kept: list[ast.stmt] = []
        tests: list[str] = []
        # A nested loop, with the names that hold an index value where it
        # stands: a name that this loop assigns behind it is another value
        # to its lanes.
        inner_loops: list[tuple[ast.stmt, set[str]]] = []
        for inner in loop.body:
            if not _is_simple(inner):
                inner_loops.append((inner, set(pure)))
                continue

            def is_predicate(candidate: ast.expr, pure: set[str] = pure) -> bool:
                return _literal(candidate) is None and _is_index(
                    candidate, pure, everywhere, state_var
                )

            candidates: list[ast.expr] = []
            if _marker_kind(inner, state_var) == "lane":
                assert isinstance(inner, ast.Assign)
                assert isinstance(inner.value, ast.Tuple)
                if is_predicate(inner.value.elts[2]):
                    candidates.append(inner.value.elts[2])
                    present.add(id(inner))
            candidates.extend(_resolvable(inner, is_predicate, selects))
            for candidate in candidates:
                source = ast.unparse(candidate)
                if source not in tests:
                    tests.append(source)
            if (
                isinstance(inner, ast.Assign)
                and len(inner.targets) == 1
                and isinstance(inner.targets[0], ast.Name)
                and local.get(inner.targets[0].id) == 1
                and _is_index(inner.value, pure, everywhere, state_var)
            ):
                # Assigned once by this loop's lanes (the other loop of an
                # unrolled lane loop derives its own): the statements behind
                # it read this value.
                pure.add(inner.targets[0].id)
                kept.append(inner)
        sources.update(tests)
        # A condition is computed once for the group: the loops of an
        # unrolled lane loop derive the same conditions from the same
        # statements.
        header = (*context, ast.unparse(loop.target), ast.unparse(loop.iter))
        needed: list[ast.stmt] = []
        fresh: list[str] = []
        for test in tests:
            sliced = _slice(kept, test)
            key = (*header, tuple(ast.unparse(inner) for inner in sliced), test)
            if key in computed:
                continue
            computed.add(key)
            fresh.append(test)
            needed.extend(inner for inner in sliced if inner not in needed)
        # The lanes of a nested loop read this lane's index statements.
        below = (*header, tuple(ast.unparse(inner) for inner in kept))
        nested = [
            found
            for inner, pure_there in inner_loops
            if (found := scan(inner, pure_there, below)) is not None
        ]
        for found in nested:
            needed.extend(
                inner
                for inner in _slice_names(kept, _names_read(found))
                if inner not in needed
            )
        if not fresh and not nested:
            return None
        return _PredicateLoop(
            loop, [inner for inner in kept if inner in needed], fresh, nested
        )

    loops: list[_PredicateLoop] = []
    try:
        for statement in holder:
            if _is_simple(statement):
                continue
            found = scan(statement, set(), ())
            if found is not None:
                loops.append(found)
    except NoForm:
        return None
    if not sources:
        return None
    # The copy resolves a select, and a lane's presence, by the spelling of
    # its condition.  Every condition so spelled has to be one that was
    # read as a predicate where it stands: the same name may hold a loaded
    # value in another loop of the group, and a select behind an ``and``
    # is not evaluated where its predicates are.

    def unread(node: ast.AST) -> bool:
        """Whether the copy would resolve something in ``node`` that was
        not read as a predicate where it stands (``_ResolvePredicates``:
        a select by its spelling, then the operand it keeps; nothing
        inside a select that stays)."""
        if isinstance(node, ast.IfExp):
            if not all(ast.unparse(part) in sources for part in _conjuncts(node.test)):
                return False
            return id(node) not in selects or unread(node.body)
        if isinstance(node, ast.stmt) and _marker_kind(node, state_var) == "lane":
            assert isinstance(node, ast.Assign)
            assert isinstance(node.value, ast.Tuple)
            if ast.unparse(node.value.elts[2]) in sources and id(node) not in present:
                return True
        return any(unread(child) for child in ast.iter_child_nodes(node))

    if any(unread(statement) for statement in holder):
        return None

    # The group's condition runs its loops ahead of the two copies, with
    # the lanes' own names (``versioned_group``): their index statements,
    # and the loops' indices.  A name that the group reads before it
    # assigns it would hold what the condition left in it.
    def written(found: _PredicateLoop) -> set[str]:
        names = {
            node.id
            for node in ast.walk(found.loop.target)
            if isinstance(node, ast.Name)
        }
        for statement in found.kept:
            assert isinstance(statement, ast.Assign)
            names.update(
                node.id
                for target in statement.targets
                for node in ast.walk(target)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
            )
        return names.union(*(written(inner) for inner in found.nested))

    if _reads_before_assigning(holder, set().union(*map(written, loops))):
        return None
    return _GroupPredicates(loops, frozenset(sources))


def _reads_before_assigning(statements: Sequence[ast.stmt], names: set[str]) -> bool:
    """Whether ``statements``, run from their start, may read one of
    ``names`` before they assign it (the value it had before them).

    Only what is sure to assign counts as an assignment: the name (or the
    names of a tuple) that a plain assignment is made to, and the index
    of a trace-time loop of at least one trip (``cutlass.range_constexpr``
    of one bare integer: a bound in a DSL integer type may wrap to none),
    whose body is read as its first trip runs it.  Anything else that
    binds one of the names (an
    augmented assignment of a name not yet assigned, the target of a
    comprehension or of ``:=``, a loop that may have no trip) is taken for
    a read of it."""
    assigned: set[str] = set()

    def reads(node: ast.AST) -> bool:
        return any(
            isinstance(child, ast.Name)
            and child.id in names
            and (isinstance(child.ctx, ast.Store) or child.id not in assigned)
            for child in ast.walk(node)
        )

    def run(statement: ast.stmt) -> bool:
        if isinstance(statement, ast.For):
            loop = statement.iter
            sure = (
                isinstance(loop, ast.Call)
                and ast.unparse(loop.func) == "cutlass.range_constexpr"
                and len(loop.args) == 1
                and not loop.keywords
                and isinstance(loop.args[0], ast.Constant)
                and type(loop.args[0].value) is int
                and loop.args[0].value >= 1
                and not statement.orelse
                and isinstance(statement.target, ast.Name)
            )
            if not sure:
                return reads(statement)
            assert isinstance(statement.target, ast.Name)
            if reads(statement.iter):
                return True
            assigned.add(statement.target.id)
            return any(map(run, statement.body))
        if isinstance(statement, ast.Assign):
            if reads(statement.value):
                return True
            plain: list[ast.Name] = []
            for target in statement.targets:
                elements = (
                    target.elts
                    if isinstance(target, (ast.Tuple, ast.List))
                    else [target]
                )
                if all(isinstance(element, ast.Name) for element in elements):
                    plain.extend(cast("list[ast.Name]", elements))
                elif reads(target):
                    # (An element's store reads the names of its target.)
                    return True
            assigned.update(name.id for name in plain)
            return False
        if isinstance(statement, ast.AugAssign) and isinstance(
            statement.target, ast.Name
        ):
            target = statement.target.id
            if target in names and target not in assigned:
                return True
            return reads(statement.value)
        return reads(statement)

    return any(map(run, statements))


def _names_read(found: _PredicateLoop) -> set[str]:
    """The names that the conditions of ``found`` and of the loops nested in
    it read, with the statements they are computed from."""
    names: set[str] = set()
    for node in (
        found.loop.iter,
        *found.kept,
        *(ast.parse(test, mode="eval") for test in found.tests),
    ):
        names.update(
            inner.id
            for inner in ast.walk(node)
            if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Load)
        )
    for inner in found.nested:
        names.update(_names_read(inner))
    return names


def _slice(statements: list[ast.stmt], test: str) -> list[ast.stmt]:
    """The assignments among ``statements`` that the expression ``test``
    reads, directly or through one another, in order."""
    return _slice_names(
        statements,
        {
            node.id
            for node in ast.walk(ast.parse(test, mode="eval"))
            if isinstance(node, ast.Name)
        },
    )


def _slice_names(statements: list[ast.stmt], names: set[str]) -> list[ast.stmt]:
    """The assignments among ``statements`` that compute ``names``, directly
    or through one another, in order."""
    names = set(names)
    sliced: list[ast.stmt] = []
    for statement in reversed(statements):
        assert isinstance(statement, ast.Assign)
        target = statement.targets[0]
        assert isinstance(target, ast.Name)
        if target.id in names:
            sliced.append(statement)
            names.update(
                node.id
                for node in ast.walk(statement.value)
                if isinstance(node, ast.Name)
            )
    sliced.reverse()
    return sliced


class _ResolvePredicates(ast.NodeTransformer):
    """The statements of a group in which every predicate holds.  A select
    whose condition is predicates alone is the operand it keeps, as the
    value of the device that the select hands on (``_selected_value``).
    The copy runs only where every predicate is a value of the device when
    the kernel is traced (``_ALL_HOLD``), and an ``and`` of such values is
    one, so the DSL runs such a select on the device in the general copy.
    A select with anything else in its condition (a literal: ``False and
    valid`` is Python's False; a value that is loaded) stays as it is, with
    all that is inside it: how the DSL runs it, and what of it Python
    evaluates, is its whole condition's to decide (``_resolvable``).

    ``device_value`` gives a constant the type it has as it stands.  The
    select gives it the same: the DSL refuses a select that it runs on the
    device whose operands differ in type."""

    def __init__(self, sources: frozenset[str]) -> None:
        self.sources = sources

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        if not all(ast.unparse(part) in self.sources for part in _conjuncts(node.test)):
            return node
        return _selected_value(cast("ast.expr", self.visit(node.body)))


def _valid_statements(
    holder: Sequence[ast.stmt], sources: frozenset[str], state_var: str
) -> tuple[list[ast.stmt], bool]:
    """The statements that the group ``holder`` runs where every index
    condition of its lanes (``sources``) holds: the selects on them
    resolved, their operands values of the device (``_DEVICE``), and the
    literals that leaves folded.  With whether the lanes' presence was such
    a condition: the general copy's tree then selects on it at every node."""
    copies = [ast.parse(ast.unparse(statement)).body[0] for statement in holder]
    resolve = _ResolvePredicates(sources)
    presence = False
    for statement in copies:
        resolve.visit(statement)
        for node in ast.walk(statement):
            if isinstance(node, ast.stmt) and _marker_kind(node, state_var) == "lane":
                assert isinstance(node, ast.Assign)
                assert isinstance(node.value, ast.Tuple)
                if ast.unparse(node.value.elts[2]) in sources:
                    node.value.elts[2] = ast.Constant(value=True)
                    presence = True
    _fold_statement_literals(copies, {})
    return copies, presence


class _Emitter:
    """The statements of one fold."""

    def __init__(self, fold: CarriedFoldPlan, new_var: Callable[[str], str]) -> None:
        assert fold.template is not None
        self.fold = fold
        self.template = fold.template
        self.new_var = new_var
        self.count = len(fold.dtypes)
        self.name = fold.state_var
        # Names of the allocator, like every other name of the fold: a
        # variable of the kernel may be called what a concatenation gives.
        self.counter = new_var(f"{self.name}_count")
        self.slot_names: dict[int, list[str]] = {}
        self.slots = 1
        # Whether the combines being emitted fold the literals among their
        # operands (the copy of a group whose index conditions all hold),
        # and whether that copy stands for a general copy whose tree
        # selects on the lanes' presence (``_valid_statements``).
        self.literals = False
        self.resolved_presence = False

    def slot(self, level: int) -> list[str]:
        if level not in self.slot_names:
            self.slot_names[level] = [
                self.new_var(f"{self.name}_slot{level}_{position}")
                for position in range(self.count)
            ]
        return self.slot_names[level]

    def cast(self, position: int, value: str) -> str:
        return f"{self.fold.dtypes[position]}({value})"

    def combine(
        self, out: list[ast.stmt], older: Sequence[str], newer: Sequence[str]
    ) -> list[str]:
        """The names of the combine of two partials, the one whose elements
        the statement folds first as the operand the carried value is."""
        left, right = (older, newer) if self.fold.proof.carried_left else (newer, older)
        statements, names = self.template.instantiate(self.new_var, left, right)
        if not self.literals:
            out.extend(statements)
            return names
        # Fold what the operands' literals decide: a statement that leaves
        # a literal is not emitted, and its readers take the literal.
        env: dict[str, ast.expr] = {}
        for statement in statements:
            plain = ast.parse(ast.unparse(statement)).body[0]
            if not (
                isinstance(plain, ast.Assign)
                and len(plain.targets) == 1
                and isinstance(plain.targets[0], ast.Name)
            ):
                out.append(statement)
                continue
            plain.value = _Literals(env).visit(plain.value)
            if _literal(plain.value) is not None:
                env[plain.targets[0].id] = plain.value
                continue
            out.append(statement_from_string(ast.unparse(plain)))
        return [ast.unparse(env[name]) if name in env else name for name in names]

    def selected(self, out: list[ast.stmt], position: int, value: str) -> str:
        """A node of the tree in the copy for valid lanes, where the general
        copy selects the node on its lanes' presence: the value that select
        hands on, of the position's type and of the device (``_DEVICE``).
        A literal that is that value stays one, for the node above."""
        node = _Literals({}).visit(
            _mark(cast("ast.expr", expr_from_string(self.cast(position, value))))
        )
        literal = _literal(node)
        spelled = None if literal is None else _literal_expr(*literal)
        if spelled is not None:
            return ast.unparse(_mark(spelled))
        name = self.new_var(f"{self.name}_node")
        out.append(statement_from_string(f"{name} = {ast.unparse(node)}"))
        return name

    def combine_present(
        self,
        out: list[ast.stmt],
        older: Sequence[str],
        older_present: str | None,
        newer: Sequence[str],
        newer_present: str | None,
    ) -> tuple[list[str], str | None]:
        """``combine`` of two partials of which either may hold no element
        (``None``: it holds one): the names of the result and of whether it
        holds an element."""
        combined = self.combine(out, older, newer)
        if older_present is None and newer_present is None:
            if self.literals and self.resolved_presence:
                combined = [
                    self.selected(out, position, value)
                    for position, value in enumerate(combined)
                ]
            return combined, None
        names = [self.new_var(f"{self.name}_node") for _ in combined]
        for position, (name, both, old, new) in enumerate(
            zip(names, combined, older, newer, strict=True)
        ):
            if older_present is None:
                expr = f"({both}) if {newer_present} else ({old})"
            elif newer_present is None:
                expr = f"({both}) if {older_present} else ({new})"
            else:
                expr = (
                    f"({both}) if ({older_present} & {newer_present}) "
                    f"else (({old}) if {older_present} else ({new}))"
                )
            out.append(statement_from_string(f"{name} = {self.cast(position, expr)}"))
        if older_present is None or newer_present is None:
            return names, None
        present = self.new_var(f"{self.name}_node_present")
        out.append(
            statement_from_string(f"{present} = {older_present} | {newer_present}")
        )
        return names, present

    def tree(
        self,
        out: list[ast.stmt],
        leaves: list[tuple[list[str], str | None]],
    ) -> tuple[list[str], str | None]:
        """A balanced tree of the combine over ``leaves``, neighbours first."""
        level = leaves
        while len(level) > 1:
            above = []
            for index in range(0, len(level) - 1, 2):
                (older, older_present), (newer, newer_present) = level[
                    index : index + 2
                ]
                above.append(
                    self.combine_present(
                        out, older, older_present, newer, newer_present
                    )
                )
            if len(level) % 2:
                above.append(level[-1])
            level = above
        return level[0]

    def occupied(self, level: int) -> str:
        if level == self.slots - 1:
            return f"({self.counter} >> {level}) != 0"
        return f"({self.counter} & {1 << level}) != 0"

    def push(self, values: Sequence[str], present: str | None) -> list[ast.stmt]:
        """Enter a group's partial into the thread's binary counter."""

        def store(level: int, names: Sequence[str]) -> list[ast.stmt]:
            return [
                statement_from_string(f"{slot} = {self.cast(position, name)}")
                for position, (slot, name) in enumerate(
                    zip(self.slot(level), names, strict=True)
                )
            ]

        def enter(level: int, names: Sequence[str]) -> list[ast.stmt]:
            taken: list[ast.stmt] = []
            combined = self.combine(taken, self.slot(level), names)
            if level == self.slots - 1:
                taken.extend(store(level, combined))
            else:
                taken.extend(enter(level + 1, combined))
            branch = statement_from_string(f"if {self.occupied(level)}:\n    pass")
            assert isinstance(branch, ast.If)
            branch.body = taken
            branch.orelse = store(level, names)
            return [branch]

        statements = enter(0, values)
        statements.append(statement_from_string(f"{self.counter} = {self.counter} + 1"))
        if present is None:
            return statements
        guard = statement_from_string(f"if {present}:\n    pass")
        assert isinstance(guard, ast.If)
        guard.body = statements
        return [guard]

    def begin(self) -> list[ast.stmt]:
        statements = [statement_from_string(f"{self.counter} = cutlass.Int32(0)")]
        for level in range(self.slots):
            statements.extend(
                statement_from_string(f"{slot} = {self.cast(position, '0')}")
                for position, slot in enumerate(self.slot(level))
            )
        return statements

    @staticmethod
    def unroll_short_lane_loop(site: _Site) -> None:
        """Make the rolled loop that holds a lane marker a trace-time loop
        where it is a thread's few lanes of a trip (``range(n)``, ``n`` at
        most ``_GROUP_LANES``): its lanes are then one group, folded in a
        tree and entered into the counter once.  As groups of one, each
        lane would carry the counter's whole chain of slots, which the DSL
        compiler repeats per lane when it unrolls the loop.  The tree over
        aligned groups of present lanes is the tree the counter builds over
        their elements, so for a group whose lanes are all elements this
        changes the code and not the grouping; in a group that holds lanes
        past the extent (the last trip of a partial tile) the present lanes
        pair as the tree's neighbours and not as the counter would pair
        them, which is another grouping of the same elements in the same
        order."""
        chain = _group_chain(site)
        lanes = _chain_lanes(chain)
        around = site.parents[: len(site.parents) - len(chain)]
        if not around:
            return
        loop, _holder = around[-1]
        if (
            isinstance(loop, ast.For)
            and not loop.orelse
            and isinstance(loop.iter, ast.Call)
            and ast.unparse(loop.iter.func) == "range"
            and len(loop.iter.args) == 1
            and not loop.iter.keywords
            and isinstance(loop.iter.args[0], ast.Constant)
            and type(loop.iter.args[0].value) is int
            and loop.iter.args[0].value >= 2
            and loop.iter.args[0].value * lanes <= _GROUP_LANES
        ):
            loop.iter = cast(
                "ast.expr",
                expr_from_string(f"cutlass.range_constexpr({loop.iter.args[0].value})"),
            )

    def lane_group(self, site: _Site, *, valid_groups: bool) -> None:
        """Replace a lane marker: the trace-time copies of its loop are one
        group, a rolled lane a group of its own."""
        marker = site.statement
        assert isinstance(marker, ast.Assign) and isinstance(marker.value, ast.Tuple)
        chain = _group_chain(site)
        if not chain:
            # A rolled lane: its element is the group's partial, a value of
            # the device like every operand of a combine (``fold_group``).
            present_expr, *value_exprs = marker.value.elts[2:]
            always = _literal(present_expr) == ("py", True)
            position = site.holder.index(marker)
            site.holder[position : position + 1] = self.push(
                [ast.unparse(_mark(value)) for value in value_exprs],
                None if always else ast.unparse(present_expr),
            )
            return
        holder = chain[0][1]
        predicates = _group_predicates(holder, self.name) if valid_groups else None
        if predicates is not None:
            self.versioned_group(holder, predicates)
            return
        partial, present, behind = self.fold_group(holder, site)
        holder[behind:behind] = self.push(partial, present)

    def fold_group(
        self, statements: list[ast.stmt], site: _Site | None = None
    ) -> tuple[list[str], str | None, int]:
        """Fold the lanes of the one group that ``statements`` run, in
        place: the lanes' values go to trace-time lists (a value that is a
        literal in every lane needs none) and a tree of the combine follows
        their loop.  Returns the partial, whether it holds an element (None:
        it does) and the index in ``statements`` behind the tree."""
        if site is None:
            (site,) = _find_sites(
                statements, functools.partial(_is_marker, self.name, kind="lane")
            )
        marker = site.statement
        assert isinstance(marker, ast.Assign) and isinstance(marker.value, ast.Tuple)
        # The group's loops: the lanes are their copies, the outer loop's
        # first.
        chain = _group_chain(site)
        loop, holder = chain[0]
        assert holder is statements
        trips = _chain_lanes(chain)
        present_expr, *raw_values = marker.value.elts[2:]
        always = _literal(present_expr) == ("py", True)
        # A lane enters a combine as a value of the device (``_DEVICE``),
        # and so does the carried value (``end``), so that every operation
        # of every combine is the device's.  The DSL holds a lane that is a
        # constant (``torch.zeros_like(values)``, a ``torch.full_like``) and
        # a constant carried value as numbers, and computes an operation of
        # numbers itself when it traces the kernel, in Python's doubles:
        # ``8388608.0 + 8388608.0 + 1.0`` is 16777217 there and 16777216 in
        # fp32, and what a combine computes of one operand before it meets
        # the other is such an operation too.  In the copy for valid lanes a
        # marked literal is still one to the folder, which computes with it
        # only what the device computes too (``_Literals``).
        value_exprs = [_mark(value) for value in raw_values]
        lists: list[str | None] = [
            None if _literal(value) is not None else self.new_var(f"{self.name}_lanes")
            for value in value_exprs
        ]
        present_list = None if always else self.new_var(f"{self.name}_lanes_present")
        appends = [
            statement_from_string(f"{name}.append({ast.unparse(value)})")
            for name, value in zip(lists, value_exprs, strict=True)
            if name is not None
        ]
        if present_list is not None:
            appends.append(
                statement_from_string(
                    f"{present_list}.append({ast.unparse(present_expr)})"
                )
            )
        position = site.holder.index(marker)
        site.holder[position : position + 1] = appends
        leaves = [
            (
                [
                    ast.unparse(value) if name is None else f"{name}[{lane}]"
                    for name, value in zip(lists, value_exprs, strict=True)
                ],
                None if present_list is None else f"{present_list}[{lane}]",
            )
            for lane in range(trips)
        ]
        folded: list[ast.stmt] = []
        partial, partial_present = self.tree(folded, leaves)
        at = statements.index(loop)
        statements[at + 1 : at + 1] = folded
        statements[at:at] = [
            statement_from_string(f"{name} = []")
            for name in (*lists, present_list)
            if name is not None
        ]
        behind = statements.index(loop) + 1 + len(folded)
        return partial, partial_present, behind

    def versioned_group(
        self, holder: list[ast.stmt], predicates: _GroupPredicates
    ) -> None:
        """Emit the group that ``holder`` runs twice (``cute_fold_valid_groups``):
        for a group in which every predicate holds, with the selects on them
        resolved and the literals that leaves folded through the lanes'
        statements and the combine, and as it is for any other group.

        The copy for a valid group computes what the general copy computes:
        wherever a select of the general copy hands on a value of the
        device, the copy holds a value of the device (``_valid_statements``,
        ``selected``), and it runs only where the selects it resolved run on
        the device (``_ALL_HOLD``)."""
        name = self.name
        # The copy in which every predicate holds.
        copies, self.resolved_presence = _valid_statements(
            holder, predicates.sources, name
        )
        valid = [statement_from_string(ast.unparse(statement)) for statement in copies]
        self.literals = True
        try:
            valid_partial, valid_present, _ = self.fold_group(valid)
        finally:
            self.literals = False
        general = [*holder]
        general_partial, general_present, _ = self.fold_group(general)

        partial = [self.new_var(f"{name}_partial") for _ in range(self.count)]
        flagged = valid_present is not None or general_present is not None
        present = self.new_var(f"{name}_partial_present") if flagged else None
        for statements, values, flag in (
            (valid, valid_partial, valid_present),
            (general, general_partial, general_present),
        ):
            for position, (target, value) in enumerate(
                zip(partial, values, strict=True)
            ):
                statements.append(
                    statement_from_string(f"{target} = {self.cast(position, value)}")
                )
            if present is not None:
                statements.append(
                    statement_from_string(
                        f"{present} = {'cutlass.Boolean(True)' if flag is None else flag}"
                    )
                )
        all_hold = self.new_var(f"{name}_group_valid")
        out: list[ast.stmt] = [
            statement_from_string(f"{all_hold} = cutlass.Boolean(True)")
        ]

        def conditions(found: _PredicateLoop) -> ast.stmt:
            loop = found.loop
            header = statement_from_string(
                f"for {ast.unparse(loop.target)} in {ast.unparse(loop.iter)}:\n    pass"
            )
            assert isinstance(header, ast.For)
            header.body = [
                *(
                    statement_from_string(ast.unparse(statement))
                    for statement in found.kept
                ),
                *(
                    statement_from_string(
                        f"{all_hold} = {_ALL_HOLD}({all_hold}, {test})"
                    )
                    for test in found.tests
                ),
                *(conditions(inner) for inner in found.nested),
            ]
            return header

        out.extend(conditions(found) for found in predicates.loops)
        for position, target in enumerate(partial):
            out.append(statement_from_string(f"{target} = {self.cast(position, '0')}"))
        if present is not None:
            out.append(statement_from_string(f"{present} = cutlass.Boolean(False)"))
        # (``guard_valid_copies`` keeps the DSL from tracing the first
        # branch where Python decides a predicate.)
        branch = statement_from_string(f"if {all_hold}:\n    pass")
        assert isinstance(branch, ast.If)
        branch.body = valid
        branch.orelse = general
        out.append(branch)
        out.extend(self.push(partial, present))
        holder[:] = out

    def end(self, sites: list[_Site]) -> None:
        """Replace the markers behind the loop: the drain of the counter,
        the join of the cell's threads and the carried names."""
        fold = self.fold
        first = sites[0]
        at = first.holder.index(first.statement)
        markers = first.holder[at : at + self.count]
        if len(sites) != self.count or any(
            site.statement is not marker
            for site, marker in zip(sites, markers, strict=False)
        ):
            raise _unsupported("the statements behind the loop were moved apart")
        targets = []
        initials = []
        for marker in markers:
            assert isinstance(marker, ast.Assign) and isinstance(
                marker.value, ast.Tuple
            )
            targets.append(ast.unparse(marker.targets[0]))
            # (a value of the device, like the lanes: ``fold_group``)
            initials.append(ast.unparse(_mark(marker.value.elts[2])))
        out: list[ast.stmt] = []
        accs = [self.new_var(f"{self.name}_acc") for _ in targets]
        for position, (acc, initial) in enumerate(zip(accs, initials, strict=True)):
            out.append(statement_from_string(f"{acc} = {self.cast(position, initial)}"))
        present = None
        if fold.threads > 1:
            # Only the cell's lowest thread holds the carried value.
            present = self.new_var(f"{self.name}_present")
            out.append(statement_from_string(f"{present} = {fold.thread_index} == 0"))
        for level in reversed(range(self.slots)):
            drained: list[ast.stmt] = []
            combined = self.combine(drained, accs, self.slot(level))
            for position, (acc, value, slot) in enumerate(
                zip(accs, combined, self.slot(level), strict=True)
            ):
                expr = (
                    value
                    if present is None
                    else f"({value}) if {present} else ({slot})"
                )
                drained.append(
                    statement_from_string(f"{acc} = {self.cast(position, expr)}")
                )
            if present is not None:
                drained.append(
                    statement_from_string(f"{present} = cutlass.Boolean(True)")
                )
            branch = statement_from_string(f"if {self.occupied(level)}:\n    pass")
            assert isinstance(branch, ast.If)
            branch.body = drained
            out.append(branch)
        if fold.threads > 1:
            assert present is not None
            self.join(out, accs, present)
        for position, (target, acc) in enumerate(zip(targets, accs, strict=True)):
            out.append(statement_from_string(f"{target} = {self.cast(position, acc)}"))
        first.holder[at : at + self.count] = out

    def join(self, out: list[ast.stmt], accs: list[str], present: str) -> None:
        """Join the partials named ``accs`` of the cell's threads: afterwards
        every thread holds the fold of the threads whose ``present`` held."""
        fold = self.fold
        name = self.name

        def emit(text: str) -> None:
            out.append(statement_from_string(text))

        lane = self.new_var(f"{name}_lane")
        emit(f"{lane} = cutlass.Int32(cute.arch.lane_idx())")
        flag = self.new_var(f"{name}_present_lanes")
        emit(f"{flag} = cutlass.Int32(1) if {present} else cutlass.Int32(0)")
        in_warp = min(fold.threads, 32 // fold.pre)
        stride = fold.pre
        while stride < fold.pre * in_warp:
            others = [self.new_var(f"{name}_other") for _ in accs]
            for other, acc in zip(others, accs, strict=True):
                emit(f"{other} = cute.arch.shuffle_sync_bfly({acc}, {stride})")
            other_flag = self.new_var(f"{name}_other_present")
            emit(f"{other_flag} = cute.arch.shuffle_sync_bfly({flag}, {stride})")
            is_lower = self.new_var(f"{name}_is_lower")
            emit(f"{is_lower} = ({lane} // {stride}) % 2 == 0")
            lower = [self.new_var(f"{name}_lower") for _ in accs]
            upper = [self.new_var(f"{name}_upper") for _ in accs]
            for low, high, acc, other in zip(lower, upper, accs, others, strict=True):
                emit(f"{low} = {acc} if {is_lower} else {other}")
                emit(f"{high} = {other} if {is_lower} else {acc}")
            joined = self.combine(out, lower, upper)
            for position, (acc, other, value) in enumerate(
                zip(accs, others, joined, strict=True)
            ):
                expr = (
                    f"({value}) if ({flag} != 0 and {other_flag} != 0) "
                    f"else (({acc}) if {flag} != 0 else ({other}))"
                )
                emit(f"{acc} = {self.cast(position, expr)}")
            emit(f"{flag} = {flag} | {other_flag}")
            stride *= 2
        warps = fold.threads // 32
        if warps <= 1:
            return
        # The warps of the CTA: each warp's first lane stores the warp's
        # partial, and every thread folds the warps' partials in a tree.
        warp = self.new_var(f"{name}_warp")
        emit(f"{warp} = ({fold.thread_index}) // 32")
        shared = [self.new_var(f"{name}_shared") for _ in accs]
        # Shared memory has no Boolean element (its one bit gives the
        # allocation no alignment): a Boolean partial is staged as an Int32
        # 0 or 1, as the built-in ``any`` stages its mask.
        staged = [dtype == "cutlass.Boolean" for dtype in fold.dtypes]
        for position, memory in enumerate(shared):
            element = "cutlass.Int32" if staged[position] else fold.dtypes[position]
            emit(
                f"{memory} = cute.make_tensor(cute.arch.alloc_smem("
                f"{element}, {warps}), ({warps},))"
            )
        shared_flag = self.new_var(f"{name}_shared_present")
        emit(
            f"{shared_flag} = cute.make_tensor(cute.arch.alloc_smem("
            f"cutlass.Int32, {warps}), ({warps},))"
        )
        store = statement_from_string(f"if {lane} == 0:\n    pass")
        assert isinstance(store, ast.If)
        store.body = [
            statement_from_string(
                f"{memory}[{warp}] = "
                + (
                    f"cutlass.Int32(1) if {acc} else cutlass.Int32(0)"
                    if as_int
                    else acc
                )
            )
            for memory, acc, as_int in zip(shared, accs, staged, strict=True)
        ]
        store.body.append(statement_from_string(f"{shared_flag}[{warp}] = {flag}"))
        out.append(store)
        emit("cute.arch.sync_threads()")
        leaves: list[tuple[list[str], str | None]] = []
        for index in range(warps):
            names = [self.new_var(f"{name}_warp_partial") for _ in accs]
            for position, (partial, memory, as_int) in enumerate(
                zip(names, shared, staged, strict=True)
            ):
                # (a buffer of an unsigned type reads as the signed one)
                read = cute_unsigned_buffer_read(
                    f"{memory}[{index}]", fold.dtypes[position]
                )
                emit(f"{partial} = {read}" + (" != 0" if as_int else ""))
            partial_present = self.new_var(f"{name}_warp_present")
            emit(f"{partial_present} = {shared_flag}[{index}] != 0")
            leaves.append((names, partial_present))
        folded, _ = self.tree(out, leaves)
        for position, (acc, value) in enumerate(zip(accs, folded, strict=True)):
            emit(f"{acc} = {self.cast(position, value)}")
        # A CTA that runs the loop again must not store into the partials
        # that a thread of this round still reads.
        emit("cute.arch.sync_threads()")


def _groups_a_trip(site: _Site, offset_var: str) -> int | None:
    """How many groups the lane marker at ``site`` enters in one trip of the
    device loop whose induction variable is ``offset_var``, when static."""
    loops = [loop for loop, _holder in site.parents]
    names = [
        loop.target.id
        if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name)
        else None
        for loop in loops
    ]
    if offset_var not in names:
        return None
    inner = loops[names.index(offset_var) + 1 :]
    # The marker's own trace-time loops are the group.
    inner = inner[: len(inner) - len(_group_chain(site))]
    groups = 1
    for loop in inner:
        trips = _literal_range_trips(loop) if isinstance(loop, ast.For) else None
        if trips is None:
            return None
        groups *= trips
    return groups


class _GuardValidCopies(ast.NodeTransformer):
    def __init__(self) -> None:
        # The conditions' names, with whether their group's ``if`` was met.
        self.conditions: dict[str, bool] = {}
        self.guarded = 0

    @staticmethod
    def guard(name: str, body: list[ast.stmt]) -> ast.stmt:
        test = statement_from_string(
            f"if cutlass.const_expr({name} is not False):\n    pass"
        )
        assert isinstance(test, ast.If)
        test.body = body
        return test

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        target, value = node.targets[0], node.value
        if (
            len(node.targets) == 1
            and isinstance(target, ast.Name)
            and isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == _ALL_HOLD
            and len(value.args) == 2
            and isinstance(value.args[0], ast.Name)
            and value.args[0].id == target.id
        ):
            self.conditions.setdefault(target.id, False)
            self.guarded += 1
            return self.guard(target.id, [node])
        return node

    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.test, ast.Name) and node.test.id in self.conditions:
            self.conditions[node.test.id] = True
            node.body = [self.guard(node.test.id, node.body)]
        return node


def guard_valid_copies(body: list[ast.stmt]) -> list[ast.stmt]:
    """Keep the DSL from tracing what the general copy never evaluates
    (``cute_fold_valid_groups``).

    Where Python decides a select of the general copy, it evaluates neither
    the operand it does not select nor, behind a False, the rest of an
    ``and``.  A group's condition evaluates every predicate, and the copy
    for valid lanes every operand that a resolved select keeps; and the DSL
    traces both branches of an ``if``, whatever its condition is.  So each
    statement of the condition, and the copy, goes behind a test that the
    DSL runs as Python when it traces the kernel: that the condition is not
    yet the bare False that ``fold_valid_groups.all_hold`` returns once
    Python decides a predicate.  Behind that False nothing of the copy is
    traced, and the group's ``if`` runs the general copy.

    The last pass that rewrites the device body: the passes behind
    ``complete_carried_folds`` read the condition's statements and the two
    copies as the plain statements they are.  A kernel in which one of
    them left a condition in another form is refused."""
    conditions = sum(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == _ALL_HOLD
        for statement in body
        for node in ast.walk(statement)
    )
    guard = _GuardValidCopies()
    guarded = [cast("ast.stmt", guard.visit(statement)) for statement in body]
    if guard.guarded != conditions or not all(guard.conditions.values()):
        raise _unsupported(
            "a pass rewrote the condition of a fold's copy for valid lanes"
        )
    return guarded


def complete_carried_folds(
    body: list[ast.stmt],
    folds: Sequence[CarriedFoldPlan],
    new_var: Callable[[str], str],
    *,
    fold_valid_groups: bool = False,
) -> list[ast.stmt]:
    """Replace the markers of ``folds`` in the kernel body ``body``."""
    for fold in folds:
        kinds: dict[str, list[_Site]] = {"begin": [], "lane": [], "end": []}
        for site in _find_sites(body, functools.partial(_is_marker, fold.state_var)):
            kind = _marker_kind(site.statement, fold.state_var)
            assert kind is not None
            kinds[kind].append(site)
        if not any(kinds.values()):
            # The loop is on a side that this config's code leaves out.
            continue
        if len(kinds["begin"]) != 1 or not kinds["end"]:
            raise _unsupported("the statements around the loop were moved or copied")
        if not kinds["lane"]:
            # Without a lane the fold would return the carried value.
            raise _unsupported("the loop's reduction left no lane to fold")
        emitter = _Emitter(fold, new_var)
        for site in kinds["lane"]:
            emitter.unroll_short_lane_loop(site)
        trips = fold.static_trips
        groups = [_groups_a_trip(site, fold.offset_var) for site in kinds["lane"]]
        if trips is None or any(count is None for count in groups):
            emitter.slots = _DYNAMIC_SLOTS
        else:
            total = trips * sum(count for count in groups if count is not None)
            emitter.slots = min(_DYNAMIC_SLOTS, max(1, total.bit_length()))
        for site in kinds["lane"]:
            # Two copies of a group only where the group is the fold's one
            # site in its statements.
            emitter.lane_group(
                site, valid_groups=fold_valid_groups and len(kinds["lane"]) == 1
            )
        (begin,) = kinds["begin"]
        at = begin.holder.index(begin.statement)
        begin.holder[at : at + 1] = emitter.begin()
        # The lane groups may have changed the lists that hold the markers
        # behind the loop: find them again.
        emitter.end(
            _find_sites(body, functools.partial(_is_marker, fold.state_var, kind="end"))
        )
    return body
