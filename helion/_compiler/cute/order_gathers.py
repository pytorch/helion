"""A gather runs ahead of the stores that change what its operand has loaded.

CuTe lowers ``torch.gather`` to code that reads the tile from memory again
(``aten_lowering.codegen_gather_cute``). In

    saved = x[row, :]
    x[row, :] = 0.0
    out[row, :] = torch.gather(saved, 1, index[row, :])

the gather read the zeros. Its result depends on nothing but its operands, so it can
run ahead of the store, and so can the load of ``index``, which the store does not
write:

    saved = x[row, :]
    columns = index[row, :]
    tmp = torch.gather(saved, 1, columns)
    x[row, :] = 0.0
    out[row, :] = tmp

``torch.gather(saved, 1, x[row, :])`` behind that store has no such place: it needs the
row from before the store and an index from behind it. It stays where it is
(KNOWN_GAPS.md, cute-gather-rereads-loaded-tiles).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ...language._tracing_ops import _phi
from ...language.atomic_ops import ATOMIC_OPS
from ...language.memory_ops import load
from ...language.memory_ops import store
from ..compile_environment import CompileEnvironment
from ..device_ir import control_flow_child_graph_ids
from ..fx_side_effects import is_impure_node
from ..runtime_tensor_guards import _tensor_alias_sources
from ..runtime_tensor_guards import runtime_tensors_have_disjoint_storage
from .fold_noop_stores import _is_read_only
from .view_ops import _may_write_loaded_tensor

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..device_ir import DeviceIR


def order_gathers(device_ir: DeviceIR) -> None:
    env = CompileEnvironment.current()

    def disjoint(left: torch.Tensor, right: torch.Tensor) -> bool:
        # Arguments that share memory get a kernel of their own wherever a kernel
        # stores into one (``search_surface.register_grid_tile_slots`` and
        # ``register_reduction_specializations``).
        return runtime_tensors_have_disjoint_storage(
            env, left, right, _tensor_alias_sources(env)
        )

    def may_write(node: torch.fx.Node, loaded: torch.fx.Node) -> bool:
        if graph_ids := control_flow_child_graph_ids(node):
            return any(
                may_write(inner, loaded)
                for graph_id in graph_ids
                for inner in device_ir.graphs[graph_id].graph.nodes
            )
        # Of the operations with an effect, only a store and an atomic say which
        # tensor they write.
        if node.target is store or node.target in ATOMIC_OPS:
            return _may_write_loaded_tensor(node, loaded, disjoint)
        # (``_phi`` names the value of a branch or a loop.)
        return node.target is not _phi and _has_an_effect(node)

    for info in device_ir.graphs:
        for node in info.graph.find_nodes(
            op="call_function", target=torch.ops.aten.gather.default
        ):
            place, moved = _where_loads_hold(node, may_write)
            for other in moved:
                place.prepend(other)


def _has_an_effect(node: torch.fx.Node) -> bool:
    # (FX calls the inputs and the output of a graph impure, too.)
    return node.op == "call_function" and is_impure_node(node)


def _where_loads_hold(
    gather: torch.fx.Node, may_write: Callable[[torch.fx.Node, torch.fx.Node], bool]
) -> tuple[torch.fx.Node, list[torch.fx.Node]]:
    """The last place where memory holds everything that ``gather`` loads there, and
    what has to move ahead of it: ``gather``, and what it is computed from. Its own place
    and nothing if there is no other one."""
    source = gather.args[0]
    assert isinstance(source, torch.fx.Node)
    order = {node: index for index, node in enumerate(gather.graph.nodes)}
    computed = {gather}
    fixed = set()
    pending = [gather]
    while pending:
        for operand in pending.pop().all_input_nodes:
            if not _is_read_only(operand):
                fixed.add(operand)
            elif operand not in computed:
                computed.add(operand)
                pending.append(operand)
    effects = [
        node for node in order if order[node] < order[gather] and _has_an_effect(node)
    ]

    def holds(loaded: torch.fx.Node, place: torch.fx.Node) -> bool:
        first, last = sorted((order[loaded], order[place]))
        return not any(
            may_write(effect, loaded)
            for effect in effects
            if first <= order[effect] < last
        )

    for place in (gather, *reversed(effects)):
        moved = [
            node for node in order if node in computed and order[node] >= order[place]
        ]
        # The gather reads again what its source has loaded.
        loads = {node for node in (*moved, source) if node.target is load}
        if all(order[node] < order[place] for node in fixed) and all(
            holds(loaded, place) for loaded in loads
        ):
            return place, moved if place is not gather else []
    return gather, []
