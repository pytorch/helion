"""Lower supported FlexAttention calls to Helion template buffers."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch
from torch._inductor.ir import FixedLayout
from torch._inductor.lowering import empty_strided
from torch._inductor.lowering import lowerings
from torch._inductor.lowering import to_dtype
from torch._inductor.virtualized import V

from ._kernels import get_kernel
from helion._compiler._dynamo.higher_order_ops import helion_kernel_side_table
from helion._compiler._dynamo.variables import infer_output_spec
from helion._compiler._inductor.template_buffer import lower_helion_kernel
from helion._compiler.cute.cutedsl_compat import _cute_backend_requirement_error
from helion.exc import BackendUnsupported

if TYPE_CHECKING:
    from torch._inductor.ir import TensorBox

    from ._arguments import FlexCall

aten = torch.ops.aten


def _is_pointwise(graph: torch.fx.GraphModule) -> bool:
    # FlexAttention maps a scalar function over all (query, key) pairs.
    # A reduction or view on scalars cannot be applied to a whole tile.
    return all(
        node.op in ("placeholder", "output")
        or (
            node.op == "call_function"
            and isinstance(node.target, torch._ops.OpOverload)
            and torch.Tag.pointwise in node.target.tags
        )
        for node in graph.graph.nodes
    )


def _uses_score(graph: torch.fx.GraphModule) -> bool:
    # A modifier may return just a query index. That broadcasts in the HOP,
    # but the full-block loop needs a complete [Q, KV] tile for its second dot.
    score = next(iter(graph.graph.find_nodes(op="placeholder")))
    dependent = {score}
    for node in graph.graph.nodes:
        if any(arg in dependent for arg in node.all_input_nodes):
            if node.op == "output":
                return True
            dependent.add(node)
    return False


def _score_backward(
    joint: torch.fx.GraphModule, dtype: torch.dtype
) -> torch.fx.GraphModule | None:
    """Adapt the joint graph to (grad, score, b, h, q, kv) -> grad_score."""
    gm = torch.fx.GraphModule(joint, copy.deepcopy(joint.graph))
    params = list(gm.graph.find_nodes(op="placeholder"))
    params[0].prepend(params[5])
    (node,) = gm.graph.find_nodes(op="output")
    grad = node.args[0][0]
    # Additive bias has the identity derivative. The kernel already converts
    # dS to the query dtype. Omitting the no-op preserves CuTe flash fusion.
    if grad is params[5] or (
        isinstance(grad, torch.fx.Node)
        and grad.target is torch.ops.prims.convert_element_type.default
        and grad.args == (params[5], dtype)
    ):
        return None
    node.args = (grad,)
    gm.graph.eliminate_dead_code()
    gm.recompile()
    return gm


def _row_terms(call: FlexCall) -> tuple[TensorBox, TensorBox]:
    """Prepare base-2 LSE and the softmax backward row correction."""
    assert call.out is not None and call.do is not None and call.lse is not None
    mul = lowerings[aten.mul.Tensor]
    delta = lowerings[aten.sum.dim_IntList](
        mul(to_dtype(call.out, torch.float32), to_dtype(call.do, torch.float32)), [-1]
    )
    if call.dlse is not None:
        delta = lowerings[aten.sub.Tensor](delta, mul(call.dlse, 1.4426950408889634))
    lse = lowerings[aten.where.self](
        lowerings[aten.eq.Scalar](call.lse, float("-inf")), 0.0, call.lse
    )
    return lse, delta


def _supported_shapes(q: list[int], k: list[int], v: list[int]) -> bool:
    # K and V share every index except the innermost dimension. In particular,
    # the kernel does not broadcast a single value batch across query batches.
    return (
        len(q) == len(k) == len(v) == 4
        and q[0] == k[0]
        and k[:3] == v[:3]
        and q[3] == k[3] == v[3] == 64
        and k[1] > 0
        and q[1] % k[1] == 0
        and q[2] % 128 == k[2] % 128 == 0
        and all(dim > 0 for dim in (*q, *k))
    )


def _fake_input(t: TensorBox) -> torch.Tensor | None:
    # Never freeze an intermediate's layout while deciding whether to decline.
    if not isinstance(t.maybe_get_layout(), FixedLayout):
        return None
    size = t.get_size()
    strides = t.maybe_get_stride()
    if strides is None or any(
        not isinstance(x, int) and not x.is_number for x in (*size, *strides)
    ):
        return None
    fake = torch.empty_strided(
        tuple(map(int, size)),
        tuple(map(int, strides)),
        device=t.get_device_or_error(),
        dtype=t.get_dtype(),
    )
    return fake if fake.is_contiguous() else None


def lower_flex_attention(call: FlexCall) -> tuple | None:
    """Return the full HOP result or decline before adding any Inductor IR."""
    device = call.q.get_device_or_error()
    backend = {"cuda": "cute", "mps": "metal"}.get(device.type)
    if backend is None or V.graph.cpp_wrapper or V.graph.aot_mode:
        return None
    if backend == "cute" and (
        torch.version.hip is not None
        or torch.cuda.get_device_capability(device)[0] != 10
        or _cute_backend_requirement_error() is not None
    ):
        return None
    if call.block_m != 128 or call.block_n != 128 or call.scale <= 0:
        return None
    if call.dtype not in (torch.float16, torch.bfloat16) or any(
        t.get_dtype() != call.dtype for t in (call.q, call.k, call.v)
    ):
        return None
    if not (
        _is_pointwise(call.score)
        and _is_pointwise(call.mask)
        and _uses_score(call.score)
    ):
        return None
    if call.joint is not None and not _is_pointwise(call.joint):
        return None
    tensors = {"query": call.q, "key": call.k, "value": call.v}
    side = "q" if call.backward else "kv"
    names = (
        f"{side}_num_blocks",
        f"{side}_indices",
        f"full_{side}_num_blocks",
        f"full_{side}_indices",
    )
    # A sliced BlockMask may omit batch or head axes. Our list walks index
    # counts as [B, H, row] and indices as [B, H, row, block].
    for name, table, rank in zip(names, call.tables, (3, 4, 3, 4), strict=True):
        if table is None or len(table.get_size()) != rank:
            return None
        tensors["block_mask_" + name] = table
    if call.backward:
        if (
            backend == "metal"
            or call.do is None
            or call.do.get_dtype() != call.dtype
            or torch.are_deterministic_algorithms_enabled()
        ):
            return None
        tensors["grad_out"] = call.do
    with V.fake_mode:
        fake = {}
        for name, t in tensors.items():
            if t.get_device() != device or (arg := _fake_input(t)) is None:
                return None
            fake[name] = arg
        if not _supported_shapes(
            list(fake["query"].shape),
            list(fake["key"].shape),
            list(fake["value"].shape),
        ):
            return None
        if call.backward:
            for name in ("lse2", "delta"):
                fake[name] = torch.empty(
                    fake["query"].shape[:3], device=device, dtype=torch.float32
                )
    constants: dict[str, object] = {
        "score_mod": call.score,
        "block_mask_mask_mod": call.mask,
        "scale": float(call.scale),
        "block_mask_m": int(call.block_m),
        "block_mask_n": int(call.block_n),
        "score_mod_buffers": (),
        "mask_mod_buffers": (),
    }
    if call.backward:
        assert call.joint is not None
        constants["score_mod_bwd"] = _score_backward(call.joint, call.dtype)
    else:
        constants["output_max"] = bool(call.kernel_options.get("OUTPUT_MAX"))
    kernel = get_kernel(backend, backward=call.backward)
    inputs = {**fake, **constants}
    args = tuple(inputs[n] for n in kernel.signature.parameters)
    try:
        if backend == "cute":
            spec = kernel._bind_isolated(args).config_spec
            if not (
                spec.cute_flash_bwd_search_enabled
                if call.backward
                else spec.cute_flash_search_enabled
            ):
                return None
        output_spec = infer_output_spec(kernel, args)
    except BackendUnsupported:
        return None

    if call.backward:
        tensors["lse2"], tensors["delta"] = _row_terms(call)
    results = lower_helion_kernel(
        kernel_idx=helion_kernel_side_table.add_kernel(kernel),
        constant_args=constants,
        tensor_args=tensors,
        output_spec=output_spec,
    )
    if call.backward:
        dq, dk, dv = results
        return to_dtype(dq, call.dtype), dk, dv, ()
    out, lse, maximum = results
    if not constants["output_max"]:
        # The HOP has three outputs even when the last one is dead.
        maximum = empty_strided(
            call.q.get_size()[:3], None, dtype=torch.float32, device=device
        )
    return out, lse, maximum
