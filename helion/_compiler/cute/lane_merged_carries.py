"""Loop carries whose dim is the loop's own lane-looped block.

The SIMT lowering holds a tile value at one element per thread and lane
iteration, but a value carried across the iterations of a device loop is one
scalar per thread.  When the loop's own block has more elements than
threads (a lane loop, or vector lanes), a carry with a dim on that block,
``acc = hl.zeros([tile_m, bn])`` updated in ``for tile_n in hl.tile(n,
block_size=bn)``, folds every lane of a thread into that one scalar.

Only an additive fold is still exact: from zero, ``acc = acc + x`` per lane
(or ``- x``, also in the branches of a runtime ``if``, or kept out of a
partial tile's padded lanes by ``mask_loop_carries``'s ``_mask_select``)
leaves the sum of the thread's lanes, and a sum over the block's dim after
the loop (``acc.sum(-1)``, the manual looped reduction) adds those partial
sums across the threads, if it adds them in the carry's dtype: a sum that
widens it (an ``int32`` carry's ``int64`` sum, a half-precision one's
``float32`` accumulation) would leave the fold's additions narrower, and one
that narrows it would cast the folded totals.  Any other update
(``torch.maximum``, a rescale), nonzero initial value, read of the carry
inside the loop, or consumer after the loop other than such a sum
(``amax``, ``acc * acc``, a store) would see the folded lanes, so
``check_lane_merged_carries`` refuses it.  The sum may read the carry
through the ``_mask_to`` the compiler puts before it when the padded lanes
of a partial tile would not add zero (``acc + torch.exp(x)``), if the
carry's update reads the tile's lanes along every block it folds, in all of
it or in a branch of a runtime ``if`` (``CARRIES_READING_TILE_LANES_META``):
``mask_loop_carries`` keeps the padded lanes out of such an update with a
``_mask_select``, so after the loop that mask is a copy, and the loads the
update reads make the lane loop over each such block run every update of
the loop body per lane, the other branch's too.  An update that reads none
of the tile's lanes along a folded block (``acc + 1.0``, or
``torch.exp(x[tile_m, tile_n])[:, :, None]`` in a loop over ``tile_n`` and
``tile_k`` that folds ``bk``) gets no lane loop over it, so a thread would
add it once for all its lanes there; its mask after the loop refuses it.  So
does an update ``mask_loop_carries`` leaves unmasked
(``CARRIES_LEFT_UNMASKED_META``: a branch of a runtime ``if`` that reads none
of the tile's lanes, then another change of the carry after the ``if``),
whose padded lanes keep their loads' fill values.

A carry with ``tile.block_size // k`` elements of the loop's own tile, which a
half of ``hl.split`` has too, is one scalar per thread as well, and the check
refuses it where a pass reads what the pass before gave, or anything behind the
loop reads it.

The check records each sum it admits with the blocks its carry folds and
the thread-block-cluster width its loop divides each by
(``CuteLaneState.lane_merged_carry_sums``).  What the loop left in a thread
is the sum of the lanes it ran, which under a cluster split of the loop
(``cute_cluster_n``) are those of its own CTA's slice, so such a sum has to
add across the cluster (``CuteReductionEmitter._lane_reduce_cluster_n``).
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx.node import Node

from ... import exc
from ...language._tracing_ops import _if
from ...language._tracing_ops import _mask_select
from ...language._tracing_ops import _mask_to
from ...language._tracing_ops import _new_var
from ...language._tracing_ops import _phi
from ...language._tracing_ops import _while_loop
from ...language.creation_ops import full
from ..compile_environment import CompileEnvironment
from ..device_ir import IfGraphInfo
from ..device_ir import RootGraphInfo
from ..device_ir import control_flow_calls
from ..device_ir import control_flow_child_graph_ids
from ..node_masking import CARRIES_LEFT_UNMASKED_META
from ..node_masking import CARRIES_READING_TILE_LANES_META
from ..node_masking import METADATA_TARGETS
from ..node_masking import _dim_blocks
from ..node_masking import loop_carries
from ..node_masking import skip_copies
from ..reduction_strategy import reduction_acc_dtype
from .lane_cluster_split import loop_cluster_n
from .view_subtile import graphs_run
from .view_subtile import graphs_with_arguments
from .view_subtile import merged_values
from .view_subtile import part_dims
from .view_subtile import passes
from .view_subtile import tests_of

if TYPE_CHECKING:
    from torch.fx import Graph

    from ..device_ir import ForLoopGraphInfo
    from ..inductor_lowering import CodegenState
    from ..node_masking import LoopCarry
    from ..tile_strategy import DeviceLoopState

_ADDITIVE_TARGETS = (torch.ops.aten.add.Tensor, torch.ops.aten.sub.Tensor)
_SUM_TARGETS = (torch.ops.aten.sum.dim_IntList,)


def check_lane_merged_carries(
    state: CodegenState, info: ForLoopGraphInfo, device_loop: DeviceLoopState
) -> None:
    """Refuse a carry of ``info``'s loop, emitted as ``device_loop``, that
    folds the lanes of the loop's own block, unless it is a zero-initialized
    additive update consumed only by sums over that block's dim in the
    carry's dtype (see the module docstring), and record those sums."""
    loop = state.fx_node
    if loop is None:
        return
    env = CompileEnvironment.current()
    device_function = state.device_function
    tile_strategy = device_function.tile_strategy
    # Each lane-looped block of the loop, with the cluster width the loop
    # divides it by.
    lane_looped: dict[int, int] = {}
    for block_id in info.block_ids:
        size = device_function.resolved_block_size(block_id)
        extent = tile_strategy.thread_extent_for_block_id(block_id)
        if isinstance(size, int) and size > 1 and (extent is None or extent < size):
            lane_looped[env.canonical_block_id(block_id)] = (
                loop_cluster_n(device_loop, block_id) or 1
            )
    if not lane_looped:
        return
    carry_sums = device_function.cute_state.lanes.lane_merged_carry_sums
    for carry in loop_carries(loop, info.graph):
        value = carry.placeholder.meta.get("val")
        if (parts := part_dims(carry.placeholder, lane_looped)) and _is_read(
            state, carry
        ):
            # for tile_offset in range(...):
            #     for lane in range(2):
            #         out[tile_offset // 2 + (thread * 2 + lane) // 2] = v
            #         v = x[...]      # the next lane stores it
            raise exc.BackendUnsupported(
                "cute",
                f"loop carry {carry.phi.name} has dim {parts[0]} with a part of its own "
                "loop's block (tile.block_size // k elements, or a half of hl.split), "
                "whose threads each run the loop's body once for each of several lanes: "
                "a later lane would read what an earlier one of the same pass gave",
            )
        dim_blocks = _dim_blocks(value, lane_looped)
        if not dim_blocks:
            continue
        assert isinstance(value, torch.Tensor)
        dims = list(dim_blocks)
        folded = set(dim_blocks.values())
        sums: list[Node] = []
        reason = _unfolded_use(state, loop, carry, dims, folded, sums)
        if reason is not None:
            raise exc.BackendUnsupported(
                "cute",
                f"loop carry {carry.phi.name} (shape {list(value.shape)}) has dim "
                f"{dims[0]} on its own loop's block, whose threads each "
                "hold several of its elements in one carried scalar; only "
                "a zero-initialized sum (acc = acc + x, then acc.sum over "
                f"that dim in the carry's dtype) survives that, but {reason}",
            )
        for node in sums:
            carry_sums.setdefault(node, {}).update(
                (block, lane_looped[block]) for block in folded
            )


def _unfolded_use(
    state: CodegenState,
    loop: Node,
    carry: LoopCarry,
    dims: list[int],
    folded: set[int],
    sums: list[Node],
) -> str | None:
    """Why the folded lanes of ``carry``, a carry of ``loop`` whose dims
    ``dims`` are on the lane-looped blocks ``folded``, would be observed, or
    None.  The sums after the loop that read it are added to ``sums``."""
    placeholder, update = carry.placeholder, carry.update
    if not _is_zero(skip_copies(carry.init)):
        return "its initial value is not zero"
    if not isinstance(update, Node) or any(
        user.op != "output" for user in _element_users(update)
    ):
        return "the loop reads it other than to add to it"
    reason = _additive(state, update, placeholder)
    if reason is not None:
        return reason
    masked = False
    for phi in carry.result.users:
        if phi.target is not _phi:
            return f"{phi.name} reads the loop's result"
        users = _element_users(phi)
        while users:
            user = users.pop()
            if user.target is _mask_to:
                masked = True
                users.extend(_element_users(user))
            elif user.target not in _SUM_TARGETS:
                return f"{user.name} reads it after the loop"
            elif change := _sum_dtype_change(user):
                return change
            elif not _sums_dims(user, dims):
                return f"{user.name} reads it after the loop"
            else:
                sums.append(user)
    if masked and carry.index in loop.meta.get(CARRIES_LEFT_UNMASKED_META, ()):
        return (
            "the sum after the loop reads it through a mask, and its update "
            "changes it after a runtime if one of whose branches reads none of "
            "the tile's lanes, so the padded lanes of a partial tile are not "
            "masked out of it"
        )
    lane_reads = loop.meta.get(CARRIES_READING_TILE_LANES_META, {})
    if masked and not folded <= lane_reads.get(carry.index, frozenset()):
        return (
            "the sum after the loop reads it through a mask, and the loop adds "
            "a value that is the same in every lane of a block it folds, which "
            "a thread would add once for all its lanes there"
        )
    return None


def _additive(state: CodegenState, update: Node, carry: Node) -> str | None:
    """Why ``update`` is not ``carry`` plus values that do not read it, with
    the carry read nowhere else in its graph, or None.

    The update adds or subtracts other values along a chain down to the
    carry, through copies, through runtime ``if``s whose branches each
    update it that way (or leave it) and through the ``_mask_select`` that
    leaves it in a partial tile's padded lanes.
    """
    chain: set[Node] = set()
    pending: list[Node] = [update]
    while pending:
        node = pending.pop()
        if node is carry or node in chain:
            continue
        chain.add(node)
        if node.target in (_new_var, _phi, _mask_select):
            operands = [arg for arg in node.args[:2] if isinstance(arg, Node)]
            if node.target is _new_var:
                operands = operands[:1]
        elif node.target in _ADDITIVE_TARGETS:
            positions = [
                position
                for position, arg in enumerate(node.args[:2])
                if _reads(arg, carry)
            ]
            if (
                len(positions) != 1
                or (positions[0] == 1 and node.target is not torch.ops.aten.add.Tensor)
                or (positions[0] == 1 and node.kwargs.get("alpha", 1) != 1)
            ):
                return f"the loop updates it with {node.name}"
            operands = [cast("Node", node.args[positions[0]])]
        elif node.target is operator.getitem and _is_if(node.args[0]):
            branch_input = _branch_input(state, node, carry)
            if isinstance(branch_input, str):
                return branch_input
            if_node = cast("Node", node.args[0])
            chain.add(if_node)
            operands = [branch_input]
        else:
            return f"the loop updates it with {node.name}"
        if not operands or not all(_reads(arg, carry) for arg in operands):
            return "the loop does not update it by adding"
        pending.extend(operands)
    for node in (*chain, carry):
        if node is update or _is_if(node):
            # The output reads the update; a branch's reads are checked in
            # its own graph.
            continue
        if any(user not in chain for user in _element_users(node)):
            return "the loop reads it other than to add to it"
    return None


def _branch_input(state: CodegenState, item: Node, carry: Node) -> Node | str:
    """The ``if`` argument, a value of ``carry``, whose additive update the
    branch output ``item`` is, or why it is none."""
    if_node = cast("Node", item.args[0])
    if_info = state.get_graph(if_node.args[1])
    assert isinstance(if_info, IfGraphInfo)
    source = if_info.result_source(if_node, cast("int", item.args[1]))
    if not isinstance(source, tuple):
        return "an if passes it through unexpectedly"
    graph_id, output_index = source
    branch = 0 if graph_id == if_node.args[1] else 1
    graph = state.get_graph(graph_id).graph
    (output,) = graph.find_nodes(op="output")
    outputs = output.args[0]
    assert isinstance(outputs, (list, tuple))
    branch_update = outputs[output_index]
    args = if_node.args[3 + branch]
    assert isinstance(args, (list, tuple))
    inputs = [
        (placeholder, arg)
        for placeholder, arg in zip(
            graph.find_nodes(op="placeholder"), args, strict=True
        )
        if isinstance(arg, Node)
        and _reads(arg, carry)
        and _reads(branch_update, placeholder)
    ]
    if len(inputs) != 1 or not isinstance(branch_update, Node):
        return "an if replaces it"
    placeholder, arg = inputs[0]
    if not all(user.op == "output" for user in _element_users(branch_update)):
        return "an if reads it other than to add to it"
    reason = _additive(state, branch_update, placeholder)
    return arg if reason is None else f"in an if, {reason}"


def _is_if(node: object) -> bool:
    return isinstance(node, Node) and node.target is _if


def _is_zero(node: object) -> bool:
    """Whether ``node`` is a factory filled with zero."""
    if not isinstance(node, Node):
        return False
    if node.target in (full, torch.ops.aten.full.default):
        value = node.args[1]
        return isinstance(value, (int, float)) and value == 0
    return node.target in (
        torch.ops.aten.zeros.default,
        torch.ops.aten.new_zeros.default,
    )


def _element_users(node: Node) -> list[Node]:
    return [user for user in node.users if user.target not in METADATA_TARGETS]


def _is_read(state: CodegenState, carry: LoopCarry) -> bool:
    """Whether an operation reads what a pass finds in ``carry``, in the loop or behind
    it.  A copy, a merge and a loop or a branch that only gives the variable a new value,
    or none, are no reads, and neither is one in an arm that the config rules out:

        for tile in hl.tile(n):
            if flag > 0:
                part = x[tile_m, places]
                out[tile_m, places] = part"""
    config = state.device_function.config
    callers: dict[Graph, list[Node]] = {}
    for info in state.codegen.codegen_graphs:
        for statement in control_flow_calls(info.graph):
            for graph_id in graphs_run(statement, config):
                graph = state.get_graph(graph_id).graph
                callers.setdefault(graph, []).append(statement)

    def runs(graph: Graph) -> bool:
        return any(runs(caller.graph) for caller in callers.get(graph, ())) or any(
            info.graph is graph and isinstance(info, RootGraphInfo)
            for info in state.codegen.codegen_graphs
        )

    if not runs(carry.placeholder.graph):
        return False
    pending, seen = [carry.placeholder, carry.result], {carry.placeholder, carry.result}
    while pending:
        value = pending.pop()
        # The graph of a ``while`` loop's test may give back a value that it takes.
        if any(
            value in tests_of(statement, state.get_graph)
            for statement in (*value.users, *callers.get(value.graph, ()))
            if control_flow_child_graph_ids(statement)
        ):
            return True
        for user in _element_users(value):
            if user.target is _phi and value not in merged_values(user, config):
                continue
            if user.target in (_new_var, _phi):
                shown = [user]
            elif user.op == "output":
                shown = [
                    node
                    for caller in callers.get(value.graph, ())
                    for node in _shown_by(state, caller, value)
                ]
            elif control_flow_child_graph_ids(user):
                shown = _shown_by(state, user, value)
            else:
                return True
            pending += [node for node in shown if node not in seen]
            seen.update(shown)
    return False


def _shown_by(state: CodegenState, statement: Node, value: Node) -> list[Node]:
    """What holds ``value``, which the loop or the branch ``statement`` takes or one of
    its graphs gives back: the inputs of its graphs, also of a loop's next pass, and its
    results."""
    live = graphs_run(statement, state.device_function.config)
    given = [value]
    if _is_if(statement):
        info = state.get_graph(statement.args[1])
        assert isinstance(info, IfGraphInfo)
        sources = info.result_nodes(statement, state.get_graph)
        half = len(sources) // 2
        sources = [
            source if statement.args[1 + index // half] in live else None
            for index, source in enumerate(sources)
        ]
    else:
        body = state.get_graph(statement.args[statement.target is _while_loop]).graph
        (output,) = body.find_nodes(op="output")
        sources = cast("list[object]", output.args[0])
        if passes(statement, state.device_function.config) not in (0, 1):
            given += [
                other.init
                for other in loop_carries(statement, body)
                if other.update is value
            ]
    return [
        placeholder
        for graph_id, values in graphs_with_arguments(statement)
        if graph_id in live
        for placeholder, argument in zip(
            state.get_graph(graph_id).graph.find_nodes(op="placeholder"),
            values,
            strict=True,
        )
        if argument in given
    ] + [
        result
        for result in statement.users
        if result.target is operator.getitem
        and sources[cast("int", result.args[1])] is value
    ]


def _reads(arg: object, placeholder: Node) -> bool:
    """Whether ``arg`` depends on the elements of ``placeholder`` (its size,
    which a load of the same tile reads, is not its elements)."""
    if not isinstance(arg, Node):
        return False
    pending = [arg]
    seen: set[Node] = set()
    while pending:
        node = pending.pop()
        if node is placeholder:
            return True
        if node in seen or node.target in METADATA_TARGETS:
            continue
        seen.add(node)
        pending.extend(node.all_input_nodes)
    return False


def _sums_dims(node: Node, dims: list[int]) -> bool:
    """Whether the sum ``node`` reduces every dim in ``dims`` of its input."""
    source = node.args[0]
    reduced = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if not isinstance(reduced, (list, tuple)):
        return False
    assert isinstance(source, Node)
    value = source.meta.get("val")
    assert isinstance(value, torch.Tensor)
    normalized = {cast("int", dim) % value.ndim for dim in reduced}
    return all(dim in normalized for dim in dims)


def _sum_dtype_change(node: Node) -> str | None:
    """How the sum ``node`` changes the dtype its input's elements are added
    in, or None.  The fold adds a thread's lanes in the carry's dtype, so a
    wider sum (an ``int32`` carry summed as ``int64``, a half-precision one
    accumulated in ``float32``) would have them overflow or round there
    first, and a narrower one (``acc.sum(-1, dtype=torch.float16)`` of a
    ``float32`` carry) casts each thread's folded total instead of each
    lane."""
    source = node.args[0]
    assert isinstance(source, Node)
    value = source.meta.get("val")
    result = node.meta.get("val")
    assert isinstance(value, torch.Tensor) and isinstance(result, torch.Tensor)
    accumulated = reduction_acc_dtype("sum", value, result)
    if accumulated != value.dtype:
        return f"{node.name} adds it in {accumulated}, not in the carry's {value.dtype}"
    if result.dtype != value.dtype:
        return f"{node.name} casts it to {result.dtype} before adding it"
    return None
