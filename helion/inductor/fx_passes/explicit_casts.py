"""Preserve explicit downcasts before joint graph rewrites and FX caching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch._inductor import config
from torch._inductor import decomposition
from torch._inductor import ir
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch._inductor.custom_graph_pass import get_custom_graph_passes
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.virtualized import V
from torch.fx.experimental.proxy_tensor import fetch_object_proxy
from torch.fx.experimental.proxy_tensor import get_proxy_mode

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

_CONVERT = torch.ops.prims.convert_element_type.default
_COPY = torch.ops.aten._to_copy.default
ROUNDING = "low_precision_pointwise_barrier"
EXPLICIT_COPY = "helion_explicit_copy"


def falls_back(node: torch.fx.Node) -> bool:
    """GraphLowering.call_function runs this op in eager."""
    return "should_fallback" in node.meta or bool(
        node.meta.get("custom", {}).get("fallback_to_eager")
    )


def explicit_downcast(node: torch.fx.Node) -> bool:
    """A conversion requested in the program, before or after decomposition."""
    if not (
        node.target is _CONVERT
        and len(node.args) == 2
        and node.args[1] in (torch.bfloat16, torch.float16)
        and isinstance(arg := node.args[0], torch.fx.Node)
        and isinstance(value := arg.meta.get("val"), torch.Tensor)
        and value.device.type == "cuda"
        and value.dtype in (torch.float32, torch.float64, torch.bfloat16, torch.float16)
    ):
        return False
    # A widening immediately followed by a cast back to the input dtype
    # can still disappear, as in b.float().bfloat16() for a BF16 input.
    # A computed BF16 value may still be unrounded in registers.
    if (
        arg.target is _CONVERT
        and value.dtype in (torch.float32, torch.float64)
        and isinstance(src := arg.args[0], torch.fx.Node)
        and src.op in ("placeholder", "get_attr")
        and isinstance(original := src.meta.get("val"), torch.Tensor)
        and original.dtype == node.args[1]
    ):
        return False
    # An autocast matmul also has original_aten == aten._to_copy. Its
    # Dynamo source is matmul, while x.to(dtype) comes from "to".
    if not (sources := node.meta.get("source_fn_stack")):
        return False
    source = sources[-1][1]
    if isinstance(source, str):
        return source in ("to", "bfloat16", "half", "type", "type_as")
    if isinstance(source, torch._ops.OpOverload):
        source = source.overloadpacket
    return source in (
        torch.ops.aten.to,
        torch.ops.aten._to_copy,
        torch.ops.aten.type_as,
        torch.ops.prims.convert_element_type,
    )


# When the CUDA post-grad pass won't run, keep the conversion distinct
# until GraphLowering. In particular, with post-grad passes off,
#
#     softmax(x.half(), -1, dtype=torch.bfloat16)
#
# must still call prims.convert_element_type(x, torch.float16) for an
# eager fallback. A positional prim can disappear in pointless_convert
# (giving [1, 0] for [65536, 0] instead of NaNs). A keyword prim can
# hit the compiled cast's cache entry and lose the fallback.
def lower_conversion(x: torch.Tensor | ir.TensorBox, dtype: torch.dtype) -> object:
    if isinstance(x, torch.Tensor):
        return _CONVERT(x, dtype)
    return V.graph.call_function(_CONVERT, (x, dtype), {})


# Inductor's passthrough lowering protocol. FakeTensorUpdater also
# needs the metadata function when a post-grad pass changes the target.
lower_conversion._inductor_lowering_function = True  # type: ignore[attr-defined]
lower_conversion._inductor_lowering_output_metadata_fn = _CONVERT  # type: ignore[attr-defined]


class ExplicitCasts(CustomGraphPass):
    """Distinguish conversions before Inductor removes adjacent casts.

    Looking at the source only during lowering is too late. F.silu(x) + 2
    and (a / (torch.exp(-a) + 1)).bfloat16() + 2 with a = x.float() have
    identical graphs for BF16 x. The FX cache key ignores source metadata.

    Keep an explicit conversion as its ATen op through the partitioner's
    CSE and post_grad.reuse_dtype_conversions. Both conversions in

        F.softmax(x, -1, dtype=torch.bfloat16), x.bfloat16().float() * 256

    would otherwise share the softmax's unrounded input. With x = 1.001
    the second result needs these instructions to give 256 instead of
    256.256:

        tmp9 = tmp0.to(torch.bfloat16)
        tmp10 = tmp9.to(torch.float32)

    Mark the cast before Inductor matches attention. Replacing
    softmax(scores.float(), -1).half() @ v with SDPA can skip the
    requested rounding. For eleven zero scores and v filled with 1.75,
    cuDNN SDPA gives 1.75. Rounding 1/11 to half before the product
    gives 1.7490234375. This can cost an SDPA fusion. An implicit
    conversion in softmax(scores, -1) stays eligible for fusion.

    The partitioner can still recompute _to_copy, e.g. in the backward
    of w * normalized.to(dtype). A Python function in its place made the
    forward save an extra tensor of the size of normalized.
    """

    def __call__(self, graph: torch.fx.Graph) -> None:
        if config.cuda_backend != "helion":
            return
        self.mark(list(graph.find_nodes(op="call_function", target=_CONVERT)))

    @staticmethod
    def mark(nodes: Sequence[torch.fx.Node]) -> None:
        # A user can replace the post-grad pre-pass independently of
        # this pass. Only emit _to_copy if its restore is installed.
        from .post_grad import HelionPostGradPrePass

        use_copy = config.use_post_grad_passes and any(
            isinstance(p, HelionPostGradPrePass)
            for p in get_custom_graph_passes(config.post_grad_custom_pre_pass)
        )
        for node in nodes:
            if not explicit_downcast(node):
                continue
            x, dtype = node.args
            # Inductor's own lowering reads this if a later user
            # registration replaces Helion's and declines the cast.
            node.meta[ROUNDING] = True
            # Without post-grad passes, a keyword protects the compiled
            # cast. A fallback needs its own target (lower_conversion).
            if not use_copy:
                if falls_back(node):
                    node.target = lower_conversion
                    continue
                if config.use_post_grad_passes:
                    # Still protect against reuse_dtype_conversions.
                    # A keyword keeps the fallback's cache key distinct.
                    node.target = lower_conversion
            node.args = (x,)
            node.kwargs = {"dtype": dtype}
            if not use_copy:
                continue
            node.target = _COPY
            # In emulation proxy_tensor marks low-precision operators,
            # including unrelated copies, with ROUNDING as well.
            node.meta[EXPLICIT_COPY] = True
            # The eager fallback must stay a separate call even
            # beside a compiled cast. Neither CSE nor the cache
            # key sees its annotation. Spell out the default
            # memory format for the materialized copy.
            if falls_back(node):
                node.update_kwarg("memory_format", torch.preserve_format)

    def uuid(self) -> bytes:
        return get_hash_for_files((__file__,))


@dataclass(frozen=True)
class _TraceConversion:
    """Mark while tracing if the joint pass is disabled or replaced.

    Post-grad runs after FX cache lookup. For FP32 x = [2049, 2048],
    softmax(x, -1, dtype=torch.float16) and softmax(x.half(), -1) would
    share a key. Reusing the first kernel skips tmp0.to(torch.float16)
    in the second, giving [0.73, 0.27] instead of [0.5, 0.5].
    """

    inner: Callable[[torch.Tensor, torch.dtype], object] | None

    def __call__(self, a: torch.Tensor, dtype: torch.dtype) -> object:
        if self.inner is not None:
            result = self.inner(a, dtype)
            if result is not NotImplemented:
                return result
        if (
            config.cuda_backend != "helion"
            or a.device.type != "cuda"
            or not a.dtype.is_floating_point
            or dtype not in (torch.bfloat16, torch.float16)
            or (
                config.use_joint_graph_passes
                and any(
                    isinstance(p, ExplicitCasts)
                    for p in get_custom_graph_passes(config.joint_custom_pre_pass)
                )
            )
            or (mode := get_proxy_mode()) is None
        ):
            return NotImplemented
        # Trace the original prim without re-entering this decomposition.
        with mode.enable_decompositions({}):
            result = _CONVERT(a, dtype)
        proxy = fetch_object_proxy(mode.tracer, result)
        if not isinstance(proxy, torch.Tensor):
            ExplicitCasts.mark([proxy.proxy.node])
        return result


def is_explicit_copy(node: torch.fx.Node) -> bool:
    """A downcast using _to_copy while Inductor rewrites the graph."""
    return (
        node.target is _COPY
        and node.meta.get(EXPLICIT_COPY, False)
        and "dtype" in node.kwargs
        and node.kwargs.keys() <= {"dtype", "memory_format"}
    )


def restore_conversions(graph: torch.fx.Graph, *, direct: bool = False) -> None:
    """Restore the prim before lowering. Inductor sees a pointwise op,
    dispatches user lowerings and honors eager fallback annotations."""
    if config.cuda_backend != "helion":
        return
    for node in list(graph.find_nodes(op="call_function", target=_COPY)):
        if is_explicit_copy(node):
            node.target = lower_conversion if direct else _CONVERT
            node.args = (node.args[0], node.kwargs["dtype"])
            node.kwargs = {}


def register_explicit_casts() -> None:
    """Register the joint pass and its tracing fallback for Helion CUDA."""
    # A stock compile before import may already have cached a copy.
    # Don't take the snapshot early: other decompositions can still register.
    tables = [decomposition.decompositions]
    if decomposition.fast_random_decomps.cache_info().currsize:
        tables.append(decomposition.fast_random_decomps())
    for table in tables:
        current = table.get(_CONVERT)
        if not isinstance(current, _TraceConversion):
            table[_CONVERT] = _TraceConversion(current)
    passes = get_custom_graph_passes(config.joint_custom_pre_pass)
    if not any(isinstance(p, ExplicitCasts) for p in passes):
        config.joint_custom_pre_pass = [*passes, ExplicitCasts()]
