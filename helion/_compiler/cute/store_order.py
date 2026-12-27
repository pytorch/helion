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
the old m. ``order_overwriting_stores`` moves such a store down, and
``rereads_overwritten_input`` finds the ones that no order serves::

    h_new, c_new = acc + c[tile], acc - h[tile]
    h[tile] = h_new
    c[tile] = c_new

An exchange takes the generic lowering, whose registers hold both old values.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from ...language.memory_ops import load
from ...language.memory_ops import store
from ..compile_environment import CompileEnvironment
from .register_loads import _host_memory_effects
from .register_loads import host_storages_may_alias

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from ..device_ir import GraphInfo


def _may_alias(left: Node | torch.Tensor | None, right: Node) -> bool:
    """Whether two memory operations may touch the same storage.

    An output that the kernel allocates is a storage of its own, also after a
    host call that the compiler cannot see into. Two inputs may overlap
    unless the bound arguments show otherwise.
    """
    from ..host_function import HostFunction

    tensors = []
    for item in (left, right):
        if isinstance(item, Node):
            source = item.args[0]
            item = source.meta.get("val") if isinstance(source, Node) else None
        if not isinstance(item, torch.Tensor):
            # A stack of tensors can hold any storage.
            return True
        tensors.append(item)
    if not CompileEnvironment.has_current():
        # An analysis outside the compiler, before any argument is known.
        # Codegen asks again.
        return tensors[0].untyped_storage() == tensors[1].untyped_storage()
    env = CompileEnvironment.current()
    first, second = (set(env.tensor_storage_origins(tensor)) for tensor in tensors)
    if first & second:
        return True
    inputs = {tensor.untyped_storage() for tensor in env.input_sources}
    return (
        bool(first & inputs and second & inputs)
        # The facts recorded for the search know no argument. Codegen asks
        # again with the bound ones.
        and HostFunction.has_current()
        and host_storages_may_alias(env, *tensors, allow_unbound=True)
    )


def rereads_overwritten_input(
    store_node: Node, loads: Iterable[Node], graphs: Sequence[GraphInfo]
) -> bool:
    """Whether a write that runs before the epilogue loop of ``store_node``
    may change what that loop reads again for ``loads``."""
    from ..device_ir import RootGraphInfo
    from .local_atomic import _reachable_graphs

    loads = list(loads)
    if not loads:
        return False
    nodes = {node: index for index, node in enumerate(store_node.graph.nodes)}
    end = nodes[store_node]
    reachable = [
        info
        for info in _reachable_graphs(list(graphs))
        # Another root loop runs in other blocks.
        if info.graph is store_node.graph or not isinstance(info, RootGraphInfo)
    ]
    for write, target in _host_memory_effects(reachable, loads=False):
        for item in loads:
            # A row reduction can share the loop of an earlier store. A load
            # of what that store wrote must not move ahead of it.
            position = nodes.get(write, -1)
            if position < max(end, nodes.get(item, -1)) or (
                # out[tile] = acc + out[:1, tile_n] reads row 0 again after
                # the first subtile stored it.
                write is store_node and item.args[1] != store_node.args[1]
            ):
                if _may_alias(target, item):
                    return True
    return False


def _loads_of(value: object) -> set[Node]:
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
    return found


def _may_follow(node: Node, write: Node) -> bool:
    """Whether ``node`` gives the same result when ``write`` runs after it."""
    from ..device_ir import control_flow_child_graph_ids

    if node.target in (load, store):
        return not _may_alias(write, node)
    # A loop or a branch can load or store in its own graph.
    return not node.is_impure() and not control_flow_child_graph_ids(node)


def order_overwriting_stores(graph: torch.fx.Graph) -> None:
    """Move a store below the stores whose values read its destination first.

    A store moves only past stores to other storages, loads that it cannot
    change and operations without effects. Every other order stays as written.
    """
    stores = list(graph.find_nodes(op="call_function", target=store))
    loads = {node: _loads_of(node.args[2]) for node in stores}
    for first in reversed(stores):
        position = {node: index for index, node in enumerate(graph.nodes)}
        readers = [
            node
            for node in stores
            if position[node] > position[first]
            and any(
                position[item] < position[first] and _may_alias(first, item)
                for item in loads[node]
            )
        ]
        if not readers:
            continue
        last = max(readers, key=position.__getitem__)
        passed = list(graph.nodes)[position[first] + 1 : position[last] + 1]
        if all(_may_follow(node, first) for node in passed) and not any(
            # The moved store must not read what it now follows.
            node.target is store
            and any(_may_alias(node, item) for item in loads[first])
            for node in passed
        ):
            last.append(first)
