"""Prove replication along a reduction axis without assigning data ownership."""

from __future__ import annotations

import torch
from torch.fx import Node
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.fx.experimental.symbolic_shapes import sym_eq

from ....language._tracing_ops import _mask_to
from ....language.creation_ops import full
from ....language.view_ops import subscript
from ...utils import is_full_slice


def explicitly_replicated_axis(node: Node, dim: int, *, merged: bool = False) -> bool:
    """Whether every position of ``dim`` computes the same element.

    Follow pointwise operations, permutations and singleton-only views.
    A reshape that redistributes elements across axes cannot prove
    replication, nor can an unrelated reduction with the same size.  With
    ``merged``, a reshape that merges dims into ``dim`` does if each of them
    is replicated: ``value.expand(a, b).reshape(-1)``.
    """

    # Postorder over the FX DAG keeps both work and Python stack depth bounded.
    # Shared predecessors are proved once per axis.
    root = (node, dim)
    proofs: dict[tuple[Node, int], bool] = {}
    dependencies: dict[tuple[Node, int], tuple[tuple[Node, int], ...]] = {}
    worklist = [(root, False)]
    while worklist:
        key, finish = worklist.pop()
        if key in proofs:
            continue
        if finish:
            proofs[key] = all(proofs[source] for source in dependencies.pop(key))
            continue
        result = _replicated_axis(*key, merged)
        if isinstance(result, bool):
            proofs[key] = result
            continue
        dependencies[key] = result
        worklist.append((key, True))
        worklist.extend((source, False) for source in result if source not in proofs)
    return proofs[root]


def _replicated_axis(
    node: Node, dim: int, merged: bool
) -> bool | tuple[tuple[Node, int], ...]:
    """A terminal proof result or the predecessor proofs it requires."""
    value = node.meta.get("val")
    if (
        not isinstance(value, torch.Tensor)
        or value.ndim == 0
        or node.op != "call_function"
    ):
        return False
    dim %= value.ndim
    if node.target in (
        full,
        torch.ops.aten.full.default,
        torch.ops.aten.zeros.default,
        torch.ops.aten.ones.default,
    ):
        return True
    if (
        isinstance(node.target, torch._ops.OpOverload)
        and torch.Tag.pointwise in node.target.tags
    ):
        # A singleton or missing leading axis broadcasts implicitly. Every
        # other input must itself replicate along this result dimension.
        deps = []
        tensor_input = False
        for arg in node.all_input_nodes:
            operand = arg.meta.get("val")
            if not isinstance(operand, torch.Tensor):
                continue
            tensor_input = True
            axis = dim + operand.ndim - value.ndim
            if axis < 0 or statically_known_true(operand.size(axis) == 1):
                continue
            if not statically_known_true(operand.size(axis) == value.size(dim)):
                return False
            deps.append((arg, axis))
        return tuple(deps) if tensor_input else False
    if not node.args or not isinstance(node.args[0], Node):
        return False
    source = node.args[0]
    source_value = source.meta.get("val")
    if not isinstance(source_value, torch.Tensor):
        return False
    if node.target is _mask_to:
        return ((source, dim),)
    if node.target is torch.ops.aten.permute.default:
        # A permute relabels the thread's element. Follow the axis back
        # even when several source dimensions happen to have equal sizes.
        order = node.args[1]
        if not isinstance(order, (list, tuple)):
            return False
        axis = order[dim]
        return ((source, axis),) if type(axis) is int else False
    if node.target is subscript:
        indices = node.args[1]
        if not isinstance(indices, (list, tuple)) or not all(
            index is None or is_full_slice(index) for index in indices
        ):
            return False
        source_dim = 0
        for output_dim, index in enumerate(indices):
            if output_dim == dim:
                return ((source, source_dim),) if index is not None else False
            source_dim += index is not None
        return False
    # The checks below must not guard on a tile's tracing hint. Comparing
    # [64] to [tile, 64] with Python shape equality can specialize tile to
    # 64. The next render can then emit a 64-row fragment for a 128-row
    # launch stride.
    if node.target is torch.ops.aten.expand.default:
        source_dim = dim - (value.ndim - source_value.ndim)
        if source_dim < 0 or statically_known_true(source_value.shape[source_dim] == 1):
            return True
        if not statically_known_true(
            source_value.shape[source_dim] == value.shape[dim]
        ):
            return False
        return ((source, source_dim),)
    if node.target in (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.dim,
    ):
        source_axes = [
            i
            for i, size in enumerate(source_value.shape)
            if not statically_known_true(size == 1)
        ]
        output_axes = [
            i
            for i, size in enumerate(value.shape)
            if not statically_known_true(size == 1)
        ]
        if dim not in output_axes:
            return False
        first = output_axes.index(dim)
        taken = source_axes[first : first + 1 + len(source_axes) - len(output_axes)]
        if merged and len(taken) > 1:
            # Then the dims on either side stay as they are.
            source_axes = [axis for axis in source_axes if axis not in taken]
            output_axes.remove(dim)
        if not statically_known_true(
            sym_eq(
                [source_value.shape[i] for i in source_axes],
                [value.shape[i] for i in output_axes],
            )
        ):
            return False
        return tuple((source, axis) for axis in taken)
    return False
