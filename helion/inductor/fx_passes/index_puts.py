"""An index_put that adds to the only row there is, as the add that it is, for
HelionPostGradPrePass:

    y = x.index_put((i,), v, accumulate=True)  # x: [1, 4096, 4096], i: [1]
    return y, y[0].float().sum(0)

As a scatter it takes a copy of x and hl.atomic_add, and the sum reads y back in a
kernel of its own. y = x + v needs neither, and it fuses as any other add does.

x.index_put_((i,), v, accumulate=True) on an input of the graph, or on a view of one,
stays a scatter: it has no copy to save, and the add was slower in some of the programs
measured."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._inductor.fx_utils import get_mutated_input_nodes
from torch._inductor.fx_utils import get_node_storage
from torch._inductor.utils import needs_fallback_due_to_atomic_add_limitations
from torch._prims_common import check_significant_strides
from torch._prims_common import is_expandable_to

if TYPE_CHECKING:
    from collections.abc import Container

aten = torch.ops.aten


def index_puts_to_adds(
    graph: torch.fx.Graph, devices: Container[str] = ("cuda",)
) -> bool:
    """Replaces each index_put on `devices` that adds, where each index has one
    element and its dim of x size 1; returns whether there was one. It leaves those
    of an x that the graph updates in place, those that Inductor hands to ATen, and
    those where the add would have another size, type or memory layout."""
    changed = False
    updated = {
        get_node_storage(x)
        for copy in graph.find_nodes(op="call_function", target=aten.copy_.default)
        for x in get_mutated_input_nodes(copy)
    }
    for node in graph.find_nodes(op="call_function", target=aten.index_put.default):
        if node.kwargs or node.args[3:] != (True,):
            continue
        x, indices, values, _ = node.args
        if get_node_storage(x) in updated:
            continue
        picked = [dim for dim, index in enumerate(indices) if index is not None]
        operands = [node, x, values, *(indices[dim] for dim in picked)]
        tensors = [operand.meta.get("val") for operand in operands]
        put, target, added, *rows = tensors
        if not (
            all(isinstance(t, torch.Tensor) for t in tensors)
            and target.device.type in devices
            and all(t.device == target.device for t in tensors)
            and all(isinstance(size, int) for t in tensors for size in t.shape)
            and added.dtype == target.dtype
            and rows
            and all(target.shape[dim] == 1 for dim in picked)
            and all(row.numel() == 1 for row in rows)
            # A mask may pick no row.
            and all(row.dtype in (torch.int32, torch.int64) for row in rows)
            # Inductor leaves these to aten.index_put_, which checks the index.
            and not needs_fallback_due_to_atomic_add_limitations(target.dtype)
            and not target.is_complex()
            and not torch.are_deterministic_algorithms_enabled()
        ):
            continue
        # The dim of x behind each dim of x[indices]: the dims of the indices come in
        # place of the indexed ones where those are neighbors, and in front otherwise.
        dims: list[int | None] = [d for d in range(target.ndim) if d not in picked]
        at = picked[0] if picked[-1] - picked[0] < len(picked) else 0
        dims[at:at] = [None] * max(row.ndim for row in rows)
        sizes = [1 if dim is None else target.shape[dim] for dim in dims]
        if not is_expandable_to(added.shape, sizes):
            continue
        of_dim = dict(zip(reversed(dims), reversed(added.shape), strict=False))
        shape = [of_dim.get(dim, 1) for dim in range(target.ndim)]
        # The strides of an add are those of v where x is expanded.
        total = target + added.view(shape)
        if not check_significant_strides(total, put, only_cuda=False)[0]:
            continue
        with graph.inserting_before(node):
            if shape != [1] * (target.ndim - added.ndim) + [*added.shape]:
                values = graph.call_function(aten.view.default, (values, shape))
                values.meta["val"] = added.view(shape)
            result = graph.call_function(aten.add.Tensor, (x, values))
        result.meta.update(node.meta)
        node.replace_all_uses_with(result)
        graph.erase_node(node)
        changed = True
    return changed
