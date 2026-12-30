"""Keep a matmul epilogue from reading an input that it has overwritten.

Every store of a tcgen05 epilogue has a loop of its own over the subtiles and
loads its auxiliary tensors there, not where the program loads them. Take a
momentum step on the product::

    m_old, p_old = m[tile], p[tile]
    m_new = 0.9 * m_old + acc
    m[tile] = m_new
    p[tile] = p_old - 0.01 * m_new

The loop of the second store loads m[tile] again to compute m_new, and would
use the values that the first loop stored. Storing p first gives both loops
the old m. ``order_overwriting_stores`` finds such an order. No order serves
two updates that read each other's old value, as with weight decay::

    m_new = 0.9 * m_old + acc + 0.01 * p_old
    m[tile] = m_new
    p[tile] = p_old - 0.1 * m_new

``one_store_loop`` finds them, and ``merge_store_loops`` gives the stores one loop,
which loads and computes a subtile of every output before it stores any.
"""

from __future__ import annotations

import ast
import itertools
from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from ... import exc
from ...language.memory_ops import load
from ...language.memory_ops import store
from ..compile_environment import CompileEnvironment
from ..fx_side_effects import is_impure_node
from .register_loads import _host_memory_effects

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..device_ir import GraphInfo


def _tensor_of(access: Node) -> torch.Tensor | None:
    """The host tensor of a load or store, None for a stack of tensors."""
    source = access.args[0]
    value = source.meta.get("val") if isinstance(source, Node) else None
    return value if isinstance(value, torch.Tensor) else None


def _overlaps(written: torch.Tensor | None, item: Node) -> bool:
    """Whether a write and a load touch one storage, as far as is known.

    A Python function that the host code calls could point any tensor at
    another storage. The epilogue keeps the kernel all the same, as long as
    neither the trace nor the bound arguments show an overlap.
    """
    from ..host_function import HostFunction
    from ..runtime_tensor_guards import runtime_arguments_overlap

    read = _tensor_of(item)
    if written is None or read is None:
        # A stack of tensors can hold any storage.
        return True
    if not CompileEnvironment.has_current():
        # An analysis outside the compiler, before any argument is known.
        return written.untyped_storage() == read.untyped_storage()
    env = CompileEnvironment.current()
    return bool(
        {*env.tensor_storage_alternatives(written)}
        & {*env.tensor_storage_alternatives(read)}
    ) or (
        # The facts recorded for the search know no argument. Codegen asks
        # again with the bound ones.
        HostFunction.has_current() and runtime_arguments_overlap(env, written, read)
    )


def _may_alias(left: Node, right: Node) -> bool:
    """Whether two accesses may touch one storage, which a Python function that
    the host code calls can always bring about."""
    from ..host_function import HostFunction
    from ..runtime_tensor_guards import tensors_have_proven_disjoint_storage

    first, second = _tensor_of(left), _tensor_of(right)
    if (
        first is None
        or second is None
        or first.untyped_storage() == second.untyped_storage()
    ):
        return True
    if not HostFunction.has_current():
        # The facts recorded for the search know no argument.
        return False
    env = CompileEnvironment.current()

    def are_two_arguments(left: torch.Tensor, right: torch.Tensor) -> bool:
        return env.runtime_value_for_tensor(left) is not env.runtime_value_for_tensor(
            right
        )

    return not tensors_have_proven_disjoint_storage(
        env,
        first,
        second,
        allow_unbound=True,
        # torch.compile traces a kernel with FakeTensors, which have no memory to
        # compare. Dynamo guards that an argument which the kernel writes overlaps no
        # other (storage_guards.guarded_spans_separate). Inductor binds the kernel
        # again and refuses it if its trace is not the same:
        #   Helion kernel trace or compile environment differed between ...
        runtime_proof=are_two_arguments if env._binds_outer_trace_inputs else None,
    )


def _writes_beside(
    store_node: Node, graphs: Sequence[GraphInfo]
) -> Iterator[tuple[Node, torch.Tensor | None]]:
    """Each store and atomic of the root loop of ``store_node``."""
    from ..device_ir import RootGraphInfo
    from ..device_ir import reachable_graphs

    reachable = [
        info
        for info in reachable_graphs(graphs)
        # Another root loop runs in other blocks.
        if info.graph is store_node.graph or not isinstance(info, RootGraphInfo)
    ]
    return _host_memory_effects(reachable, loads=False)


def rereads_overwritten_input(
    store_node: Node, loads: Iterable[Node], graphs: Sequence[GraphInfo]
) -> bool:
    """Whether a write that runs before the epilogue loop of ``store_node``
    changes what that loop reads again for ``loads``."""
    loads = list(loads)
    if not loads:
        return False
    nodes = {node: index for index, node in enumerate(store_node.graph.nodes)}
    end = nodes[store_node]
    for write, target in _writes_beside(store_node, graphs):
        for item in loads:
            # A row reduction can share the loop of an earlier store. A load
            # of what that store wrote must not move ahead of it.
            position = nodes.get(write, -1)
            if position < max(end, nodes.get(item, -1)) or (
                # out[tile] = acc + out[:1, tile_n] reads row 0 again after
                # the first subtile stored it.
                write is store_node and item.args[1] != store_node.args[1]
            ):
                if _overlaps(target, item):
                    return True
    return False


def one_store_loop(
    stores: Sequence[tuple[Node, Sequence[Node]]], graphs: Sequence[GraphInfo]
) -> bool | None:
    """Whether the epilogue has to load all that its stores need before it stores
    anything, None if the program does not allow that. Each store comes with the
    loads of its value.

    All stores walk one tile in the same subtiles. So a loop has the old values if
    the program loads whatever it overwrites before that, at the same elements.
    TMA could finish two stores of one element in either order."""
    if not any(rereads_overwritten_input(*store, graphs) for store in stores):
        return False
    written = [store for store, _ in stores]
    head = written[0]
    if any(itertools.starmap(_may_alias, itertools.combinations(written, 2))):
        return None
    order = {node: index for index, node in enumerate(head.graph.nodes)}
    for write, target in _writes_beside(head, graphs):
        for item in {item for _, loads in stores for item in loads}:
            if _overlaps(target, item) and not (
                write in written
                and order.get(item, len(order)) < order[write]
                and _tensor_of(item) is target
                and item.args[1] == write.args[1]
            ):
                return None
    return True


def writes_between(stores: Sequence[Node], graphs: Sequence[GraphInfo]) -> bool:
    """Whether anything else may be stored between the first and the last of
    ``stores``. A store in a branch or a loop counts wherever that stands."""
    order = {node: index for index, node in enumerate(stores[0].graph.nodes)}
    first, *_, last = sorted(order[store] for store in stores)
    return any(
        write not in stores and first < order.get(write, first + 1) < last
        for write, _ in _writes_beside(stores[0], graphs)
    )


# Ends a step of the epilogue of a subtile: loads and arithmetic, the copy to
# SMEM, the TMA store.
STORE_STEP = "_tcgen05_store_step"


def merge_store_loops(
    first: list[ast.stmt], later: list[ast.stmt], *, last: bool
) -> None:
    """Fold the epilogue of a later store into that of the ones before it, so
    that every store has taken a step before any takes the next::

        for _tcgen05_subtile in cutlass.range(tcgen05_subtile_count, ...):
            ...  # load m and p, compute m_new
            ...  # load m and p, compute p_new
            cute.copy(tcgen05_tiled_copy_r2s, tcgen05_tRS_rD, ...)
            cute.copy(tcgen05_tiled_copy_r2s_1, tcgen05_tRS_rD_1, ...)
            cute.copy(tcgen05_tma_store_atom, ...)
            cute.copy(tcgen05_tma_store_atom_1, ...)

    What comes before and after the loops stays there. The marks go with the
    last store."""
    at, to = (
        [
            index
            for index, stmt in enumerate(body)
            if any(
                isinstance(node, ast.Name) and node.id == STORE_STEP
                for node in ast.walk(stmt)
            )
        ]
        for body in (first, later)
    )
    if not at or len(at) != len(to):
        raise exc.BackendUnsupported(
            "cute", "stores that need one epilogue loop on a schedule without one"
        )
    merged: list[ast.stmt] = []
    i = j = 0
    for p, q in zip(at, to, strict=True):
        merged += [*first[i:p], *later[j:q]]
        step, other = first[p], later[q]
        if isinstance(step, (ast.If, ast.For)) and isinstance(other, (ast.If, ast.For)):
            merge_store_loops(step.body, other.body, last=last)
            if step.orelse:
                merge_store_loops(step.orelse, other.orelse, last=last)
            merged.append(step)
        elif not last:
            merged.append(step)
        i, j = p + 1, q + 1
    first[:] = [*merged, *first[i:], *later[j:]]


def loads_of(value: object) -> tuple[Node, ...]:
    """The loads of this graph that ``value`` is computed from."""
    found: set[Node] = set()
    seen: set[Node] = set()
    pending = [value]
    while pending:
        node = pending.pop()
        if not isinstance(node, Node) or node in seen:
            continue
        seen.add(node)
        if node.target is load:
            found.add(node)
        else:
            pending.extend(node.all_input_nodes)
    return tuple(found)


def stores_beside_loads(graph: torch.fx.Graph) -> bool:
    """Whether the order of the epilogue loops of ``graph`` can matter."""
    stores = graph.find_nodes(op="call_function", target=store)
    return len(stores) > 1 and any(loads_of(node.args[2]) for node in stores)


def order_overwriting_stores(graph: torch.fx.Graph) -> None:
    """Run every store before the stores that overwrite what its value loads.

    Two stores keep the order of the program if they may write one element,
    or if the second one loads what the first one has written. All stores
    stay as written if no order serves them, or if one would have to move
    past anything else that it can change.
    """
    from ..device_ir import control_flow_child_graph_ids

    position = {node: index for index, node in enumerate(graph.nodes)}
    stores = list(graph.find_nodes(op="call_function", target=store))
    loads = {node: loads_of(node.args[2]) for node in stores}

    def precedes(first: Node, second: Node) -> bool:
        written_first = position[first] < position[second]
        return (
            any(
                position[item] < position[second] and _may_alias(second, item)
                for item in loads[first]
            )
            or (written_first and _may_alias(first, second))
            or any(
                position[first] < position[item] and _may_alias(first, item)
                for item in loads[second]
            )
        )

    ordered: list[Node] = []
    pending = list(stores)
    while pending:
        ready = next(
            (
                node
                for node in pending
                if not any(precedes(other, node) for other in pending if other != node)
            ),
            None,
        )
        if ready is None:
            return
        pending.remove(ready)
        ordered.append(ready)
    moved = [index for index, node in enumerate(stores) if node != ordered[index]]
    if not moved:
        return
    # The stores from the first to the last one that moves go to the place of
    # the last one.
    chosen = ordered[moved[0] : moved[-1] + 1]
    last = stores[moved[-1]]
    nodes = list(graph.nodes)
    for node in chosen:
        for passed in nodes[position[node] + 1 : position[last]]:
            if passed.target is load:
                if _may_alias(node, passed):
                    return
            elif passed not in loads and (
                # A loop or a branch can load or store in its own graph.
                is_impure_node(passed) or control_flow_child_graph_ids(passed)
            ):
                return
    anchor = last
    for node in chosen:
        if node is not anchor:
            anchor.append(node)
        anchor = node
