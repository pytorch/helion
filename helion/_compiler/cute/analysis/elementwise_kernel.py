"""Analysis: whether a kernel is one loop that loads, computes elementwise and stores.

Role: analysis.  Reads the FX graphs of a device IR and returns facts.  The dims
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
from ...utils import compute_slice_size
from .match_common import node_tensor

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...compile_environment import CompileEnvironment
    from ...device_ir import DeviceIR


def computes_each_element(
    device_ir: DeviceIR,
    besides: Callable[[torch.fx.Node], bool] = lambda node: False,
) -> bool:
    """Whether a kernel is one root loop that does nothing but load, store and compute
    elementwise, the nodes that ``besides`` takes aside: a top-k, a scan or a reshape
    reads more of a row than the element it computes."""

    def plain(node: torch.fx.Node) -> bool:
        if node.target is subscript:
            # A view that adds dims of one element, no part of the value.
            index = cast("list[object]", node.args[1])
            return all(item is None or item == slice(None) for item in index)
        return (
            node.target in (load, store, _host_tensor, _get_symnode)
            or (
                isinstance(node.target, torch._ops.OpOverload)
                and torch.Tag.pointwise in node.target.tags
            )
            or besides(node)
        )

    return len(device_ir.grid_block_ids) == 1 and all(
        node.op in ("placeholder", "output")
        or (node.op == "call_function" and plain(node))
        for info in device_ir.graphs
        for node in info.graph.nodes
    )


def slices_in_packets(env: CompileEnvironment, device_ir: DeviceIR) -> frozenset[int]:
    """The reduction blocks of the slices that a kernel can move in packets: a load or a
    store takes the slice along a dim whose elements are consecutive.

    None in a kernel that accesses a tensor which a call can have at another residue
    than the trace (``traced_base_test``), where the proof of a packet's base reads it.
    The proof is wrong for some of these tensors (KNOWN_GAPS.md,
    cute-packet-base-proof-places-views-on-the-stand-in and
    cute-packet-base-proof-reads-a-wrapper-offset-at-the-trace)."""
    from ..promote_output_axis import traced_base_test

    stays = traced_base_test(env)
    found: set[int] = set()
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.target not in (load, store):
                continue
            tensor = node_tensor(node.args[0])
            if tensor is None or not stays(tensor):
                return frozenset()
            subscripts = torch.fx.map_arg(node.args[1], lambda arg: arg.meta["val"])
            dims = [index for index in subscripts if index is not None]
            for dim, index in enumerate(dims):
                if (
                    isinstance(index, slice)
                    and index.step in (None, 1)
                    and env.known_equal(tensor.stride(dim), 1)
                ):
                    size = compute_slice_size(index, tensor.shape[dim])
                    found |= {
                        env.canonical_block_id(block.block_id)
                        for block in env.block_sizes
                        if block.reduction
                        and isinstance(block.size, (int, torch.SymInt))
                        and env.known_equal(block.size, size)
                    }
    return frozenset(found)
