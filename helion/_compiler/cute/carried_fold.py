"""The proof that a tile loop is one reduction over its whole extent (CuTe).

Role: analysis (a pure function of the device IR; nothing is rewritten).

A loop that folds each tile's ``hl.reduce`` into loop-carried values with
the reduction's own combine function::

    for tile in hl.tile(n):
        chunk = hl.reduce(combine, inputs, dim=<tile's dim>)
        carry = combine(carry, chunk)        # or combine(chunk, carry)

computes ``combine(carry, reduce(all elements))`` in ``hl.reduce``'s
reference order.  ``hl.reduce`` requires its combine function to be
associative and commutative, so the tiles need not be reduced one after the
other: the lowering (``carried_fold_lowering``) folds each thread's elements
in a tree of its own and joins the threads behind the loop, with the
carried value as the fold's first operand, on the statement's side.
``prove`` is the proof that a loop graph is such a loop; it holds when

1. the graph is a ``ForLoopGraphInfo`` over one tile block that does nothing
   but the fold: one ``hl.reduce`` with a combine function of the user's own
   over the tile's dim (``keep_dims`` false), the pure values its inputs are
   computed from, and the update of the carried values.  A nested branch or
   loop, a store, a second reduction or a scan refuses the loop;
2. the loop's outputs are the carried values, one per input of the
   reduction: the values that the ``_phi`` behind the loop merges with a
   captured argument, each a different one (read from the loop's call
   sites, since a loop may capture other values ahead of its carries);
3. reads are of one of these kinds: a carried placeholder is read by its
   ``_new_var`` copy and by ``sym_size.int`` only; the copies and the
   reduction's results by the update only; the update's values by each
   other and, the final ones, by the loop's output at their own position;
4. the update is the combine: every node of it is a pointwise,
   deterministic, non-mutating ATen call or an ``aten.scalar_tensor``
   constant (so that what holds for one cell holds for every cell of the
   carried values), and, traced again the way the combine's helper graph
   was traced (``make_fx`` with ``combine_decomp_table()`` on ``[1]``-shaped
   fake tensors of the inputs' dtypes and device), it is the helper graph as
   an expression DAG: targets, constants and wiring, with the carried values
   as the left operands or as the right ones.  That proves the update to be
   the combine function, not its lowering in the loop's body: the fold
   computes every combine, the update's included, from the helper graph, as
   ``hl.reduce`` computes its own;
5. the update as the loop's body holds it is that DAG too, or the kernel
   sets ``fast_math``.  The two differ where the backend keeps an operation
   in a kernel's statements that the helper's table decomposes
   (``CuteBackend.decomp_table_overrides``): ``torch.fmax`` and
   ``torch.fmin``, whose decomposition returns the right operand on a tie
   between ``+0.0`` and ``-0.0`` (what Triton computes for the statement)
   where the native operation on float32 values, like eager PyTorch,
   returns ``+0.0`` for the maximum and ``-0.0`` for the minimum
   (docs/backends.md).  A fold of such a loop can return another zero than
   its statement does, which only ``fast_math``, the user's opt-in to
   results that differ from eager's, allows: without it the loop is
   refused, whatever its dtype (the proof compares graphs), and its
   statement keeps the native operation;
6. per position the carried value, the reduction's result and its input
   have one dtype, and the carried value and the result one shape: ATen
   targets carry no dtype, so an fp64 carry of fp32 chunks would pass step
   4 while the statement computes in fp64;
7. the kernel is not itself named as one of the two helpers that the
   fold's generated code calls (``HELPERS``): the generated module defines
   the host function, by the user's name for it, behind its imports, so the
   fold's calls would reach the kernel.

A loop that is refused keeps one element a trip
(``search_surface.pin_custom_reduce_tiles``), with the reason logged.
"""

from __future__ import annotations

import dataclasses
from itertools import starmap
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx.experimental import proxy_tensor

from ...language import _tracing_ops
from ...language import creation_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ...language.reduce_ops import _reduce
from ..compile_environment import CompileEnvironment
from ..device_ir import ForLoopGraphInfo
from ..device_ir import combine_decomp_table
from ..host_function import HostFunction
from .reduce_ops import has_custom_combine
from .reduction_emitter import _custom_reduced_block_id

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_ir import GraphInfo
    from ..device_ir import HelperFunctionGraphInfo


@dataclasses.dataclass(frozen=True, eq=False)
class CarriedFold:
    """A proven loop: its reduction and, per input of the reduction (a
    position), the nodes of the carried update."""

    reduction: torch.fx.Node
    helper_graph_id: int
    block_id: int
    inputs: tuple[torch.fx.Node, ...]
    # The reduction's values: the node itself, or its ``getitem``s.
    results: tuple[torch.fx.Node, ...]
    # The ``_new_var`` copies of the carried placeholders.
    carries: tuple[torch.fx.Node, ...]
    # The index of each carried value among the loop's captured arguments.
    captured: tuple[int, ...]
    # The update's nodes, in graph order.
    update: tuple[torch.fx.Node, ...]
    # Whether the statement passes the carried values as the combine's left
    # operands (``combine(carry, chunk)``).
    carried_left: bool

    def deferred_nodes(self) -> frozenset[torch.fx.Node]:
        """The nodes the fold computes behind the loop in the update's
        place: they are not lowered in the loop's body."""
        deferred = {*self.carries, *self.update}
        deferred.update(
            result for result in self.results if result is not self.reduction
        )
        return frozenset(deferred)


class _RetraceFailed(Exception):
    """``make_fx`` could not trace a carried update on the combine's fake
    operands."""


@dataclasses.dataclass(frozen=True)
class Refusal:
    """Why a loop that reduces its tile with a combine function of the
    user's own is not folded as one reduction."""

    reason: str


# The names a generated module imports the fold's two trace-time helpers
# under (``fold_valid_groups.py``, ``CuteBackend``'s import table):
# ``device_value``, which makes every lane and the carried value a value of
# the device before a combine reads it, and ``all_hold``, the condition of a
# group's copy for valid lanes (``carried_fold_lowering``).
DEVICE_VALUE = "_cute_fold_device_value"
ALL_HOLD = "_cute_fold_all_hold"
HELPERS = frozenset({DEVICE_VALUE, ALL_HOLD})

# The operations whose decomposition in a combine function is a select that
# does not order the two zeros, by the names ``_dag_key`` gives them.
_SELECTED_EXTREMA = frozenset(
    {str(torch.ops.aten.fmax.default), str(torch.ops.aten.fmin.default)}
)

# An expression DAG as ``_dag_key`` tabulates it.
_DagKey = tuple[tuple[object, ...], tuple[int, ...]]

# The expression DAG of an update traced again as a combine function is, by
# the update's own DAG, its operands' dtypes and their device: code
# generation proves a loop once per config it renders, and the trace is the
# proof's one costly step.
_RETRACED: dict[object, _DagKey | None] = {}
_RETRACED_LIMIT = 256

# What the reduction's inputs may be computed from besides pointwise ATen
# calls: tile indices, loads, shapes and constants, none of which writes,
# reduces or scans.
_PURE_TARGETS = frozenset(
    {
        _tracing_ops._new_var,
        _tracing_ops._host_tensor,
        _tracing_ops._get_symnode,
        _tracing_ops._mask_to,
        creation_ops.full,
        memory_ops.load,
        tile_ops.tile_index,
        view_ops.subscript,
        operator.getitem,
        torch.ops.aten.sym_size.int,
        torch.ops.aten.scalar_tensor.default,
        torch.ops.aten.full.default,
        torch.ops.aten.view.dtype,
        torch.ops.aten.alias.default,
    }
)


def _is_pointwise(target: object) -> bool:
    return (
        isinstance(target, torch._ops.OpOverload)
        and torch.Tag.pointwise in target.tags
        and torch.Tag.nondeterministic_seeded not in target.tags
        and not target._schema.is_mutable
    )


def _custom_reductions(
    info: GraphInfo, graphs: Sequence[GraphInfo]
) -> list[torch.fx.Node]:
    return [
        node
        for node in info.graph.nodes
        if node.target is _reduce
        and isinstance(node.args[0], int)
        and has_custom_combine(node, graphs[cast("int", node.args[0])])
    ]


def prove(info: GraphInfo, graphs: Sequence[GraphInfo]) -> CarriedFold | Refusal | None:
    """The carried fold of the loop graph ``info`` among ``graphs`` (the
    device IR's, or the copies code generation lowers), why it is none, or
    None for a graph that reduces no tile of its own with a combine function
    of the user's own."""
    return _prove(info, graphs)


def proven(info: GraphInfo, graphs: Sequence[GraphInfo]) -> CarriedFold | None:
    result = prove(info, graphs)
    return result if isinstance(result, CarriedFold) else None


def _prove(
    info: GraphInfo, graphs: Sequence[GraphInfo]
) -> CarriedFold | Refusal | None:
    if type(info) is not ForLoopGraphInfo:
        # Not a tile loop (a reduction's rolled loop folds on its own).
        return None
    env = CompileEnvironment.current()
    loop_blocks = {env.canonical_block_id(block_id) for block_id in info.block_ids}
    reductions = [
        node
        for node in _custom_reductions(info, graphs)
        if (block_id := _custom_reduced_block_id(node)) is not None
        and env.canonical_block_id(block_id) in loop_blocks
    ]
    if not reductions:
        return None
    if HostFunction.current().name in HELPERS:
        return Refusal("the kernel is named as a helper of the fold's generated code")
    if len(info.block_ids) != 1:
        return Refusal("the loop is over several tile blocks")
    if len(reductions) != 1:
        return Refusal("the loop holds several hl.reduce calls over its tile")
    (reduction,) = reductions
    if reduction.args[3]:
        return Refusal("the hl.reduce keeps its reduced dim (keep_dims=True)")
    helper_graph_id = cast("int", reduction.args[0])
    # ``has_custom_combine`` holds for a helper function graph only.
    helper = cast("HelperFunctionGraphInfo", graphs[helper_graph_id])
    if helper.layouts_differ:
        return Refusal(
            "the combine function takes its operands in another layout in "
            "the reference mode"
        )
    is_tuple = bool(reduction.args[4])
    operands = reduction.args[1]
    raw_inputs = [*operands] if isinstance(operands, (tuple, list)) else [operands]
    if not all(isinstance(node, torch.fx.Node) for node in raw_inputs):
        return Refusal("an input of the hl.reduce is no tensor")
    inputs = cast("list[torch.fx.Node]", raw_inputs)
    if is_tuple:
        by_index: dict[object, torch.fx.Node] = {}
        for user in reduction.users:
            if user.target is not operator.getitem or user.args[1] in by_index:
                return Refusal("a result of the hl.reduce is read twice")
            by_index[user.args[1]] = user
        if set(by_index) != set(range(len(inputs))):
            return Refusal("a result of the hl.reduce is not folded")
        results = [by_index[index] for index in range(len(inputs))]
    else:
        results = [reduction]
    (output,) = info.graph.find_nodes(op="output")
    outs = output.args[0]
    if not isinstance(outs, (tuple, list)) or len(outs) != len(inputs):
        return Refusal(
            "the loop's outputs are not one carried value per input of the hl.reduce"
        )
    if not all(isinstance(out, torch.fx.Node) for out in outs):
        return Refusal("a loop output is a constant")
    outs = cast("list[torch.fx.Node]", [*outs])
    captured = _carried_arguments(info, graphs, len(outs))
    if isinstance(captured, Refusal):
        return captured
    placeholders = [*info.graph.find_nodes(op="placeholder")]
    carries: list[torch.fx.Node] = []
    for position, index in enumerate(captured):
        placeholder = placeholders[index]
        copies = [
            user for user in placeholder.users if user.target is _tracing_ops._new_var
        ]
        if len(copies) != 1 or any(
            user is not copies[0] and user.target is not torch.ops.aten.sym_size.int
            for user in placeholder.users
        ):
            return Refusal(
                f"carried value {position} is read by more than its own update"
            )
        carries.append(copies[0])

    # The update: the nodes between the outputs and the carried values and
    # the reduction's results.
    leaves = {*carries, *results}
    update: set[torch.fx.Node] = set()

    def walk(node: object) -> str | None:
        if isinstance(node, (tuple, list)):
            for item in node:
                if (reason := walk(item)) is not None:
                    return reason
            return None
        if not isinstance(node, torch.fx.Node) or node in leaves or node in update:
            return None
        if node.op != "call_function" or not (
            _is_pointwise(node.target)
            or node.target is torch.ops.aten.scalar_tensor.default
        ):
            return (
                f"{node.name} of the carried update is neither a pointwise "
                "operation of the carried values and the reduction's results "
                "nor a constant"
            )
        update.add(node)
        return walk((*node.args, *node.kwargs.values()))

    if (reason := walk(outs)) is not None:
        return Refusal(reason)
    if any(out not in update for out in outs) or len(set(outs)) != len(outs):
        return Refusal(
            "a loop output is a carried value as it was, a result of the "
            "hl.reduce, or the same value twice"
        )
    for node in leaves:
        if any(user not in update for user in node.users):
            return Refusal(f"{node.name} is read by more than the carried update")
    for node in update:
        if any(user not in update and user is not output for user in node.users):
            return Refusal(f"{node.name} of the carried update is read elsewhere")

    # The loop does nothing else.
    held = {reduction, *leaves, *update}
    for node in info.graph.nodes:
        if node.op in ("placeholder", "output") or node in held:
            continue
        if node.op != "call_function" or not (
            node.target in _PURE_TARGETS or _is_pointwise(node.target)
        ):
            return Refusal(
                f"the loop holds {node.name}, which is neither the fold nor a "
                "pointwise value of its inputs"
            )

    for position, (carry, result, value, out) in enumerate(
        zip(carries, results, inputs, outs, strict=True)
    ):
        fakes = [node.meta.get("val") for node in (carry, result, value, out)]
        if not all(isinstance(fake, torch.Tensor) for fake in fakes):
            return Refusal(f"position {position} holds a value that is no tensor")
        carry_fake, result_fake, value_fake, out_fake = cast(
            "list[torch.Tensor]", fakes
        )
        if not (
            carry_fake.dtype == result_fake.dtype == value_fake.dtype == out_fake.dtype
        ):
            return Refusal(
                f"position {position}: the carried value is {carry_fake.dtype}, "
                f"the reduction's input {value_fake.dtype} and its result "
                f"{result_fake.dtype}"
            )
        if carry_fake.ndim != result_fake.ndim or not all(
            starmap(
                env.known_equal, zip(carry_fake.shape, result_fake.shape, strict=True)
            )
        ):
            return Refusal(
                f"position {position}: the carried value and the reduction's "
                "result differ in shape"
            )

    ordered = [node for node in info.graph.nodes if node in update]
    helper_keys = _graph_keys(
        helper.graph,
        {
            node: index
            for index, node in enumerate(helper.graph.find_nodes(op="placeholder"))
        },
    )
    if helper_keys is None or len(helper_keys[1]) != len(outs):
        return Refusal("the combine function returns another arity than its inputs")
    for carried_left in (True, False):
        operands = [*carries, *results] if carried_left else [*results, *carries]
        stated = _dag_key(
            outs, {operand: index for index, operand in enumerate(operands)}
        )
        try:
            keys = _cached_retraced_keys(stated, ordered, operands, [*outs], inputs)
        except _RetraceFailed as e:
            return Refusal(
                "the carried update could not be traced the way a combine "
                f"function is ({e})"
            )
        if keys == helper_keys:
            if stated != helper_keys and not env.settings.fast_math:
                return Refusal(_not_as_stated(stated, helper_keys))
            block_id = _custom_reduced_block_id(reduction)
            assert block_id is not None
            return CarriedFold(
                reduction=reduction,
                helper_graph_id=helper_graph_id,
                block_id=env.canonical_block_id(block_id),
                inputs=tuple(inputs),
                results=tuple(results),
                carries=tuple(carries),
                captured=tuple(captured),
                update=tuple(ordered),
                carried_left=carried_left,
            )
    return Refusal(
        "the carried update is not the hl.reduce's combine function of the "
        "carried values and the reduction's results"
    )


def loop_call_sites(
    info: GraphInfo, graphs: Sequence[GraphInfo]
) -> list[torch.fx.Node]:
    """The ``_for_loop`` nodes of ``graphs`` that run the loop graph ``info``."""
    return [
        node
        for graph_info in graphs
        for node in graph_info.graph.nodes
        if node.op == "call_function"
        and _tracing_ops.is_for_loop_target(node.target)
        and node.args[0] == info.graph_id
    ]


def carried_arguments_of(call: torch.fx.Node, outputs: int) -> list[int] | Refusal:
    """Per loop output of the call site ``call``, the index of the captured
    argument that the ``_phi`` behind the loop merges it with."""
    if call.target is not _tracing_ops._for_loop:
        return Refusal("the loop has an explicit step")
    arguments = call.args[3]
    assert isinstance(arguments, (tuple, list))
    carried: dict[int, int] = {}
    for user in call.users:
        if user.target is not operator.getitem:
            return Refusal("the loop's outputs are read as a whole")
        index = user.args[1]
        phis = [*user.users]
        if (
            not isinstance(index, int)
            or index in carried
            or len(phis) != 1
            or phis[0].target is not _tracing_ops._phi
            or phis[0].args[1] is not user
        ):
            return Refusal(
                f"loop output {index} is read behind the loop without being "
                "a carried value"
            )
        initial = phis[0].args[0]
        positions = [
            position
            for position, argument in enumerate(arguments)
            if argument is initial
        ]
        if len(positions) != 1:
            return Refusal(f"loop output {index} carries no captured argument")
        carried[index] = positions[0]
    if set(carried) != set(range(outputs)) or len(set(carried.values())) != outputs:
        return Refusal("a loop output is not a carried value of its own")
    return [carried[index] for index in range(outputs)]


def _carried_arguments(
    info: ForLoopGraphInfo, graphs: Sequence[GraphInfo], outputs: int
) -> list[int] | Refusal:
    sites = loop_call_sites(info, graphs)
    if not sites:
        return Refusal("the loop has no call site")
    found: list[int] | None = None
    for call in sites:
        carried = carried_arguments_of(call, outputs)
        if isinstance(carried, Refusal):
            return carried
        if found is not None and carried != found:
            return Refusal("the loop's call sites carry different arguments")
        found = carried
    assert found is not None
    return found


def _dag_key(outs: Sequence[object], leaves: dict[torch.fx.Node, int]) -> _DagKey:
    """The expression DAG below ``outs`` as a table: one row per distinct
    subexpression (targets, constants and wiring, with the operands
    ``leaves`` as their slots), which names its operands by their rows, in
    the order a walk from the outputs completes them, and the outputs' rows.

    Equal subexpressions share a row, so two DAGs that are one expression
    give one table whatever values each of them shares, and the table grows
    with the graph.  (A nested key is compared and hashed once per
    occurrence of a value: ``2**n`` times for a combine that reuses a value
    ``n`` levels deep.)"""
    rows: dict[object, int] = {}
    memo: dict[torch.fx.Node, int] = {}

    def row(entry: object) -> int:
        return rows.setdefault(entry, len(rows))

    def key(node: object) -> int:
        if not isinstance(node, torch.fx.Node):
            if isinstance(node, (tuple, list)):
                return row(("sequence", *map(key, node)))
            return row(("const", type(node).__name__, repr(node)))
        if node in leaves:
            return row(("operand", leaves[node]))
        if node not in memo:
            if node.op != "call_function":
                raise ValueError(f"{node.op} node {node.name} below the outputs")
            memo[node] = row(
                (
                    "call",
                    str(node.target),
                    tuple(map(key, node.args)),
                    tuple(
                        (name, key(value))
                        for name, value in sorted(node.kwargs.items())
                    ),
                )
            )
        return memo[node]

    out_rows = tuple(map(key, outs))
    return tuple(rows), out_rows


def _graph_keys(
    graph: torch.fx.Graph, leaves: dict[torch.fx.Node, int]
) -> _DagKey | None:
    (output,) = graph.find_nodes(op="output")
    outs = output.args[0]
    if not isinstance(outs, (tuple, list)):
        outs = [outs]
    try:
        return _dag_key(outs, leaves)
    except ValueError:
        return None


def _not_as_stated(stated: _DagKey, combine: _DagKey) -> str:
    """Why a loop whose update is the combine function is refused without
    ``fast_math``: the update's DAG as the loop's body holds it, ``stated``,
    is not the helper graph's, ``combine``."""

    def targets(key: _DagKey) -> set[str]:
        return {
            str(row[1]) for row in key[0] if isinstance(row, tuple) and row[0] == "call"
        }

    native = sorted(targets(stated) - targets(combine))
    if not native:
        reason = (
            "the loop's body holds the carried update in another form than "
            "the combine function's graph"
        )
    else:
        reason = (
            f"the loop's body computes {', '.join(native)} of the carried "
            "update natively and the combine function from a decomposition"
        )
        if _SELECTED_EXTREMA.intersection(native):
            reason += (
                ", which returns its right operand on a tie between +0.0 and "
                "-0.0 and can so return another zero than the native operation"
            )
    return f"{reason}: the loop is folded only under the fast_math setting"


def _cached_retraced_keys(
    stated: _DagKey,
    update: Sequence[torch.fx.Node],
    operands: Sequence[torch.fx.Node],
    outs: Sequence[torch.fx.Node],
    inputs: Sequence[torch.fx.Node],
) -> _DagKey | None:
    """The DAG key of the update whose own DAG key is ``stated``, traced
    again as a combine function (``_retraced_keys``)."""
    key = (
        stated,
        tuple(
            (str(node.meta["val"].dtype), str(node.meta["val"].device))
            for node in inputs
        ),
    )
    if key not in _RETRACED:
        if len(_RETRACED) >= _RETRACED_LIMIT:
            _RETRACED.clear()
        _RETRACED[key] = _retraced_keys(update, operands, outs, inputs)
    return _RETRACED[key]


def _retraced_keys(
    update: Sequence[torch.fx.Node],
    operands: Sequence[torch.fx.Node],
    outs: Sequence[torch.fx.Node],
    inputs: Sequence[torch.fx.Node],
) -> _DagKey | None:
    """The DAG key of the update, traced again as the combine's helper
    graph was (``hl.reduce``'s ``register_to_device_ir``): the helper under
    ``combine_decomp_table()``, the loop's body under the kernel's table
    with the backend's overrides, so one function gives two node lists."""
    graph = torch.fx.Graph()
    copies: dict[torch.fx.Node, torch.fx.Node] = {
        operand: graph.placeholder(f"operand_{index}")
        for index, operand in enumerate(operands)
    }
    for node in update:
        copies[node] = graph.node_copy(node, lambda arg: copies[arg])
    graph.output(tuple(copies[out] for out in outs))
    module = torch.fx.GraphModule({}, graph)
    with CompileEnvironment.current().fake_mode:
        fakes = [
            torch.empty(
                [1],
                dtype=inputs[index % len(inputs)].meta["val"].dtype,
                device=inputs[index % len(inputs)].meta["val"].device,
            )
            for index in range(len(operands))
        ]
        try:
            traced = proxy_tensor.make_fx(
                module, decomposition_table=combine_decomp_table()
            )(*fakes).graph
        except Exception as e:
            # Only the trace may fail for a reason of the update's own (an
            # operation that the combine's table rejects or that has no
            # value on ``[1]``-shaped operands): the loop is then refused.
            raise _RetraceFailed(f"{type(e).__name__}: {str(e)[:200]}") from e
    return _graph_keys(
        traced,
        {node: index for index, node in enumerate(traced.find_nodes(op="placeholder"))},
    )
