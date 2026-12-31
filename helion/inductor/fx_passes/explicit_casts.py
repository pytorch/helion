"""The downcasts that a program asks for round, as in eager.

Inductor computes bf16 and fp16 values in fp32 and rounds them where they are
stored. For x.bfloat16().float() * 256.0 a kernel would multiply x itself,

    tmp0 = in0[tile_x]
    tmp1 = 256.0
    tmp2 = tmp0 * tmp1

and give 256.256 for x = 1.001, where eager gives 256. The conversions that
decompositions and autocast add stay so. One that the program spells out
rounds before the next use:

    tmp0 = in0[tile_x]
    tmp1 = tmp0.to(torch.bfloat16)
    tmp2 = tmp1.to(torch.float32)
    tmp3 = 256.0
    tmp4 = tmp2 * tmp3
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch._inductor import config as inductor_config
from torch._inductor import decomposition
from torch._inductor import lowering as inductor_lowering
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops
from torch.fx import traceback as fx_traceback
from torch.fx.experimental.proxy_tensor import get_proxy_mode

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._inductor.ir import Subgraph
    from torch._inductor.ir import TensorBox
    from torch.fx.experimental.proxy_tensor import ProxyTorchDispatchMode

CONVERT = torch.ops.prims.convert_element_type.default
TO_COPY = torch.ops.aten._to_copy.default
# (typed as the ops of Inductor's tables, whose keys it is one of)
FOREACH_MAP = cast("torch._ops.OpOverload", torch._higher_order_ops._foreach_map)
# How Dynamo's graph spells a cast: a method, a function or an op of a traced
# graph. x.new_tensor() is torch.tensor() there.
_CASTS = {"to", "half", "bfloat16", "type", "type_as"}
_CASTS |= {"as_tensor", "asarray", "tensor"}
_CASTS |= {"_to_copy", "convert_element_type"}
EXPLICIT = "helion_explicit_cast"


def _is_downcast(
    dtype: torch.dtype, device: torch.device | None, kwargs: dict[str, Any]
) -> bool:
    """Whether aten._to_copy(x, **kwargs) for an x of `dtype` on `device` is a
    downcast in a CUDA kernel of helion.inductor. Another copy goes to a device
    or a memory format, is in a compile of another backend, or is exact, from
    bool, an 8-bit integer or fp8. (trace_conversion() decodes float8_e8m0fnu,
    whose powers of two go beyond fp16.)"""
    return (
        inductor_config.cuda_backend == "helion"
        and device is not None
        and device.type == "cuda"
        and dtype.itemsize > 1
        and not dtype.is_complex
        and kwargs.keys() == {"dtype"}
        and kwargs["dtype"] in (torch.bfloat16, torch.float16)
    )


def trace_conversion(a: torch.Tensor, dtype: torch.dtype) -> object:
    """The decomposition of prims.convert_element_type. A downcast of the
    program becomes aten._to_copy, which Inductor decomposes everywhere else.

    Only the source of an op tells the casts apart, and only another op keeps
    them apart. As prims, (a / (torch.exp(-a) + 1)).bfloat16() + 2 with a =
    b.float() is the graph of F.silu(b) + 2 for a bf16 b, and the partitioner's
    CSE and the FX cache, which ignore the source, would give both one kernel.
    Inductor also drops the first of two adjacent conversions
    (pointless_convert) and shares equal ones (reuse_dtype_conversions). The
    partitioner recomputes aten._to_copy in the backward as it does the prim,
    where it would save the result of an op it does not know."""
    meta = fx_traceback.current_meta
    source: object = ""
    if meta.get("source_fn_stack"):
        source = meta["source_fn_stack"][-1][1]
    elif meta.get("from_node"):
        # A graph that Dynamo did not trace, such as make_fx's, is the program
        # itself: "aten._to_copy.default" is a cast. (A backward has neither.)
        target = meta["from_node"][-1].target
        source = target.removeprefix("aten.").removeprefix("prims.")
    if source in (FOREACH_MAP, "foreach_map"):
        # The source of each op in its body. ATen's op tells the cast of
        # t.half() ("_to_copy") from the one that ends F.silu(t) ("silu").
        source = meta.get("original_aten")
    # "to" is a string, torch.as_tensor is named "as_tensor", aten.to.dtype
    # "to.dtype".
    name = str(getattr(source, "__name__", source)).partition(".")[0]
    scale = a.dtype is torch.float8_e8m0fnu and dtype is torch.float16
    wide = torch.float32 if scale else a.dtype
    if name not in _CASTS or not _is_downcast(wide, a.device, {"dtype": dtype}):
        return NotImplemented
    if scale:
        a = CONVERT(a, wide)
    mode = cast("ProxyTorchDispatchMode", get_proxy_mode())
    with mode.enable_decompositions({}):
        return TO_COPY(a, dtype=dtype)


def restore_conversions(graph: torch.fx.Graph) -> None:
    """Back to the prim, after the passes that merge conversions. Inductor
    fuses a pad or a cat only into ops tagged pointwise, which aten._to_copy
    is not: F.pad(x.sum(0), (0, 3)).bfloat16() would take three kernels, one
    for the pad's zeros, instead of two."""
    for node in graph.find_nodes(op="call_function", target=TO_COPY):
        # (without arguments for aten._to_copy(self=x, ...))
        x = node.args[0].meta["val"] if node.args else None
        if x is not None and _is_downcast(x.dtype, x.device, node.kwargs):
            node.target = CONVERT
            node.args = (node.args[0], node.kwargs["dtype"])
            node.kwargs = {}
            node.meta[EXPLICIT] = True


def is_explicit(node: torch.fx.Node | None) -> bool:
    """Whether the prim `node` is a downcast of the program."""
    return node is not None and node.meta.get(EXPLICIT, False)


def round_to(x: TensorBox, dtype: torch.dtype) -> TensorBox:
    """As Inductor lowers a downcast under emulate_precision_casts. It would only
    copy an x of `dtype`, which a kernel may compute in fp32."""
    if x.get_dtype() == dtype:
        return inductor_lowering.make_pointwise(
            lambda y: ops.to_dtype(
                ops.to_dtype(y, dtype, use_compute_types=False), dtype
            )
        )(x)
    return inductor_lowering.to_dtype(x, dtype, copy=True, use_compute_types=False)


def lowering_of_explicit_cast(replaced: Callable[..., Any]) -> Callable[..., Any]:
    """The user lowering of prims.convert_element_type: round_to() for a
    downcast of the program, else the replaced entry."""

    def lowering(x: TensorBox, dtype: torch.dtype) -> object:
        if is_explicit(V.graph.current_node):
            return round_to(x, dtype)
        return replaced(x, dtype)

    return lowering


def lowering_of_foreach_map(
    replaced: Callable[..., Any] | None,
) -> Callable[..., Any]:
    """The user lowering of foreach_map: the casts of its body are aten._to_copy
    again when the replaced entry lowers it. Inductor lowers a body with its own
    lowering of the prim, not with the user lowering that reads the mark, and
    foreach_map(lambda t: t.bfloat16().float() * 256, [x]) would multiply x
    itself."""

    def lowering(body: Subgraph, *args: object, **kwargs: object) -> object:
        graph = body.graph_module.graph
        for node in graph.find_nodes(op="call_function", target=CONVERT):
            if is_explicit(node):
                node.target = TO_COPY
                node.kwargs = {"dtype": node.args[1]}
                node.args = node.args[:1]
        return None if replaced is None else replaced(body, *args, **kwargs)

    return lowering


def lower_to_copy(*args: TensorBox, **kwargs: Any) -> object:  # noqa: ANN401
    """The lowering of aten._to_copy: round_to() for a downcast in the body of a
    foreach_map (lowering_of_foreach_map()) or in a graph whose inputs and
    outputs are all on the CPU, such as (x.cuda().half() * 2).cpu(), on which
    HelionPostGradPass does not run. Any other copy calls ATen, as Inductor does
    for an op without a lowering."""
    if args and _is_downcast(args[0].get_dtype(), args[0].get_device(), kwargs):
        return round_to(args[0], kwargs["dtype"])
    return inductor_lowering.fallback_handler(TO_COPY, add_to_fallback_set=False)(
        *args, **kwargs
    )


def register_explicit_casts() -> None:
    """Install trace_conversion() and lower_to_copy()."""
    decomposition.decompositions.setdefault(CONVERT, trace_conversion)
    # A copy of the table that an earlier compile made.
    decomposition.fast_random_decomps.cache_clear()
    inductor_lowering.register_lowering(TO_COPY, type_promotion_kind=None)(
        lower_to_copy
    )
