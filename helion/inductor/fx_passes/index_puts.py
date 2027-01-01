"""An index_put that adds to the only row there is, as the add that it is, for
HelionPostGradPrePass:

    y = x.index_put((i,), v, accumulate=True)  # x: [1, 4096, 4096], i: [1]
    return y, y[0].float().sum(0)

As a scatter it takes a copy of x and hl.atomic_add, and the sum reads y back in a
kernel of its own. y = x + v needs neither, and it fuses as any other add does.

x.index_put_((i,), v, accumulate=True) on an input of the graph, or on a view of one,
stays a scatter: it has no copy to save, and the add was slower in some of the programs
measured. With CuTe it is an add, too, where only one sum over the outermost dims reads the
result, whose kernel then updates x (whole_sum_updates() in choices.py). That sum has read
x back so far, rounded to its type, so the add is rounded for it as well:

    tmp2 = in0[:, tile_x].to(torch.float32) + in1[:, tile_x].to(torch.float32)
    tmp4 = tmp2.to(torch.bfloat16).to(torch.float32)
    tmp5 = torch.sum(tmp4, -2)
    in0[:, tile_x] = tmp4.to(torch.bfloat16)"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._inductor import config as inductor_config
from torch._inductor.fx_utils import get_mutated_input_nodes
from torch._inductor.fx_utils import get_node_storage
from torch._inductor.utils import needs_fallback_due_to_atomic_add_limitations
from torch._inductor.utils import tensor_is_aligned
from torch._prims_common import check_significant_strides
from torch._prims_common import is_expandable_to

from ..._compiler.backend_registry import get_backend
from .. import config
from ..choices import sum_reduced_dims
from ..choices import updates_fast
from .explicit_casts import CONVERT
from .explicit_casts import TO_COPY

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Container

aten = torch.ops.aten


def _contiguous(node: torch.fx.Node) -> torch.Tensor | None:
    """The value of `node`, where it has static sizes and its elements lie side by side
    in the order of its dims."""
    value = node.meta.get("val")
    if (
        isinstance(value, torch.Tensor)
        and all(isinstance(size, int) for size in value.shape)
        and value.is_contiguous()
    ):
        return value
    return None


def _views(node: torch.fx.Node) -> bool:
    """Whether `node` is a view of all the elements of its input in one order: y[0] of a
    y of [1, 4096, 16384], but not y[0, 1:] or y.mT."""
    if not isinstance(node.target, torch._ops.OpOverload) or not (
        node.target.is_view or node.target is aten.reshape.default
    ):
        return False
    before, after = _contiguous(node.all_input_nodes[0]), _contiguous(node)
    return (
        before is not None
        and after is not None
        and before.dtype == after.dtype
        and before.numel() == after.numel()
    )


def only_a_whole_sum_reads(put: torch.fx.Node) -> bool:
    """Whether `put` adds one input of the graph to another in place, and all that reads
    the two or the result is one sum over the outermost dims, in one kernel:

        x.index_put_((i,), v, accumulate=True)
        return x.view(4096, -1).float().sum(0)

    That kernel then takes the add (whole_sum_updates() in choices.py), if it loads
    slices of the two and stores one as fast as flat tiles (loads_rows_fast(),
    updates_fast()). Inductor writes a sum of fewer elements along r than
    unroll_reductions_threshold as adds."""
    x, _, values, _ = cast("tuple[torch.fx.Node, ...]", put.args)
    while _views(values) and len(values.users) == 1:
        values = values.all_input_nodes[0]
    target, added = _contiguous(x), _contiguous(values)
    copies = [user for user in put.users if user.target is aten.copy_.default]
    readers = [user for user in put.users if user not in copies]
    if (
        {x.op, values.op} != {"placeholder"}
        or target is None
        or added is None
        or target.numel() != added.numel()
        or [copy.args[0] for copy in copies] != [x]
        or len(x.users) != 2
        or len(values.users) != 1
        or len(readers) != 1
    ):
        return False
    (node,) = readers
    while len(node.users) == 1 and (_views(node) or node.target is CONVERT):
        (node,) = node.users
    if node.target is not aten.sum.dim_IntList:
        return False
    summed, total = _contiguous(node.all_input_nodes[0]), _contiguous(node)
    reduced = sum_reduced_dims(node)
    if summed is None or total is None or reduced is None or not summed.numel():
        return False
    order = [dim in reduced for dim, size in enumerate(summed.shape) if size != 1]
    rdim, numel = summed.numel() // total.numel(), total.numel()
    backend = get_backend(config.backend)
    return (
        True in order
        and order == sorted(order, reverse=True)
        and rdim >= inductor_config.unroll_reductions_threshold
        and all(
            backend.loads_slices_fast(tensor.dtype, numel) and tensor_is_aligned(tensor)
            for tensor in (target, added)
        )
        and updates_fast(rdim, numel, target.device)
    )


def index_puts_to_adds(
    graph: torch.fx.Graph,
    devices: Container[str] = ("cuda",),
    in_place: Callable[[torch.fx.Node], bool] = lambda put: False,
) -> bool:
    """Replaces each index_put on `devices` that adds, where each index has one
    element and its dim of x size 1; returns whether there was one. It leaves those
    of an x that the graph updates in place (but for those that `in_place` takes, which
    it rounds to the type of x), those that Inductor hands to ATen, and those where the
    add would have another size, type or memory layout."""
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
        rounded = get_node_storage(x) in updated
        if rounded and not in_place(node):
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
            rounded = rounded and target.dtype in (torch.float16, torch.bfloat16)
            terms = [x, values]
            if rounded:
                for index, term in enumerate(terms):
                    wide = graph.call_function(CONVERT, (term, torch.float32))
                    wide.meta["val"] = term.meta["val"].float()
                    terms[index] = wide
            result = graph.call_function(aten.add.Tensor, (*terms,))
            if rounded:
                result.meta["val"] = total.float()
                # A cast of the program: it rounds for every reader (explicit_casts.py).
                result = graph.call_function(
                    TO_COPY, (result,), {"dtype": target.dtype}
                )
        result.meta.update(node.meta)
        node.replace_all_uses_with(result)
        graph.erase_node(node)
        changed = True
    return changed
