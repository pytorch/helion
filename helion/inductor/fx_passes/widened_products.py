"""Multiply 16-bit matrices that a program widens to FP32 only for the product.

For BF16 x and w, x.float() @ w.float() sums products of BF16 values in FP32.
FP32 holds each of them exactly: BF16 has 8 significant bits and FP32's
exponents, FP16 has 11 and its products lie between 2**-48 and 2**32. So the
product is torch.mm(x, w, out_dtype=torch.float32), which keeps the 16-bit MMA:

    for tile_r in hl.tile(1024):
        tmp0 = in0[tile_y, tile_r]
        tmp1 = in1[tile_r, tile_x]
        acc = torch.addmm(acc, tmp0, tmp1)
    out0[tile_y, tile_x] = acc

The two casts could instead become kernels of their own, which write twice the
bytes they read for an FP32 dot that runs on scalar FMAs."""

from __future__ import annotations

import torch
from torch._inductor.fx_utils import FakeTensorUpdater
from torch._inductor.pattern_matcher import compute_mutation_region_ids
from torch._inductor.pattern_matcher import same_mutation_regions

from ..support import HALF_DTYPES

aten = torch.ops.aten
CONVERT = torch.ops.prims.convert_element_type.default

# The product that each matmul adds its bias to, if it has one.
_PRODUCTS = {
    aten.mm.default: aten.mm.dtype,
    aten.bmm.default: aten.bmm.dtype,
    aten.addmm.default: aten.mm.dtype,
    aten.baddbmm.default: aten.bmm.dtype,
}

# Views that index the tensor they get, which x can take in place of its cast.
# as_strided() names elements of a storage, and the cast has one of its own:
#     x = base[:, ::2]
#     x.float().as_strided((64, 64), (64, 1))
# is all of x, but x.as_strided((64, 64), (64, 1)) is half of base.
_VIEWS = frozenset(
    {
        aten.alias.default,
        aten.detach.default,
        aten.expand.default,
        aten.permute.default,
        aten.reshape.default,
        aten.select.int,
        aten.slice.Tensor,
        aten.squeeze.default,
        aten.squeeze.dim,
        aten.squeeze.dims,
        aten.t.default,
        aten.transpose.int,
        aten.unsqueeze.default,
        aten.view.default,
    }
)


def _copy_custom(new: torch.fx.Node, old: torch.fx.Node) -> None:
    """Keep the stream and the memory pool of a node for the one replacing it."""
    if "custom" in old.meta:
        new.meta["custom"] = old.meta["custom"].copy()


def _widened(
    operand: object, product: torch.fx.Node
) -> tuple[torch.fx.Node, list[torch.fx.Node]] | None:
    """The 16-bit tensor behind an FP32 operand, and the views that follow the
    cast, outermost first. For x.float().T that is x and the transpose."""
    views = []
    while isinstance(operand, torch.fx.Node) and operand.target in _VIEWS:
        views.append(operand)
        operand = operand.args[0]
    if not (
        isinstance(operand, torch.fx.Node)
        and operand.target is CONVERT
        and isinstance(source := operand.args[0], torch.fx.Node)
        and isinstance(value := source.meta.get("val"), torch.Tensor)
        and value.dtype in HALF_DTYPES
        and all(
            isinstance(d, int)
            for d in (*value.shape, *value.stride(), value.storage_offset())
        )
        # x may be written between the cast and the product. The cast
        # captured the old value.
        and same_mutation_regions(operand, product)
    ):
        return None
    return source, views


def multiply_before_widening(graph: torch.fx.Graph) -> bool:
    """Take the casts out of FP32 products of two widened 16-bit matrices."""
    products = [
        node
        for target in _PRODUCTS
        for node in graph.find_nodes(op="call_function", target=target)
        if isinstance(value := node.meta.get("val"), torch.Tensor)
        and value.dtype == torch.float32
        and value.device.type == "cuda"
        and all(isinstance(d, int) for d in value.shape)
    ]
    if not products:
        return False
    compute_mutation_region_ids(graph)
    updater = None
    for product in products:
        *bias, a, b = product.args
        alpha, beta = (product.kwargs.get(key, 1) for key in ("alpha", "beta"))
        left, right = _widened(a, product), _widened(b, product)
        if (
            not isinstance(alpha, (int, float))
            or not isinstance(beta, (int, float))
            # alpha=0 ignores the product, including its NaNs. inf * 0 is one.
            or alpha == 0
            or left is None
            or right is None
            or left[0].meta["val"].dtype != right[0].meta["val"].dtype
        ):
            continue
        if updater is None:
            assert isinstance(graph.owning_module, torch.fx.GraphModule)
            updater = FakeTensorUpdater(graph.owning_module)
        changed = []
        with graph.inserting_before(product):
            operands = []
            for source, views in (left, right):
                value = source
                for view in reversed(views):
                    # The cast of a sliced x is dense, x itself is not.
                    target = view.target
                    if target is aten.view.default:
                        target = aten.reshape.default
                    assert not isinstance(target, str)
                    value = graph.call_function(
                        target, (value, *view.args[1:]), view.kwargs
                    )
                    _copy_custom(value, view)
                    changed.append(value)
                operands.append(value)
            result = graph.call_function(
                _PRODUCTS[product.target], (*operands, torch.float32)
            )
            _copy_custom(result, product)
            changed.append(result)
            if bias:
                terms = []
                for term, factor in ((bias[0], beta), (result, alpha)):
                    if factor != 1:
                        term = graph.call_function(aten.mul.Tensor, (term, factor))
                        _copy_custom(term, product)
                        changed.append(term)
                    terms.append(term)
                # beta=0 ignores the bias, including its NaNs.
                if beta != 0:
                    result = graph.call_function(aten.add.Tensor, tuple(terms))
                    changed.append(result)
                else:
                    result = terms[1]
        result.meta.update({k: v for k, v in product.meta.items() if k != "val"})
        product.replace_all_uses_with(result)
        graph.erase_node(product)
        updater.incremental_update_from_nodes(changed)
    if updater is None:
        return False
    graph.eliminate_dead_code()
    return True
