"""Analysis: whether a kernel is one loop that loads, computes elementwise and stores.

Role: analysis.  Reads the FX graphs of a device IR and returns a bool.  The dims
of such a kernel's values are the blocks of its accesses, so a pass that asks
which blocks meet can ask the dims: a view (a reshape, an ``hl.split``) reads its
source's block through dims that are not that block.  All its blocks run in one
launch, whose axes no other loop widens.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch

from ....language._tracing_ops import _get_symnode
from ....language._tracing_ops import _host_tensor
from ....language.memory_ops import load
from ....language.memory_ops import store
from ....language.view_ops import subscript

if TYPE_CHECKING:
    from ...device_ir import DeviceIR


def computes_each_element(device_ir: DeviceIR) -> bool:
    """Whether a kernel is one root loop that does nothing but load, store and compute
    elementwise: a top-k, a scan or a reshape reads more of a row than the element it
    computes."""

    def plain(node: torch.fx.Node) -> bool:
        if node.target is subscript:
            # A view that adds dims of one element, no part of the value.
            index = cast("list[object]", node.args[1])
            return all(item is None or item == slice(None) for item in index)
        return node.target in (load, store, _host_tensor, _get_symnode) or (
            isinstance(node.target, torch._ops.OpOverload)
            and torch.Tag.pointwise in node.target.tags
        )

    return len(device_ir.grid_block_ids) == 1 and all(
        node.op in ("placeholder", "output")
        or (node.op == "call_function" and plain(node))
        for info in device_ir.graphs
        for node in info.graph.nodes
    )
