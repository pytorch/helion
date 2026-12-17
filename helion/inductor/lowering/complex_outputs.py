"""A real value converted to complex, stored by the kernel that computes it.

GoogleFnet's layers return a LayerNorm's output as it is and converted to
complex64 for the next FFT:

    y = F.layer_norm(x + res, (768,), w, b, 1e-12)
    return y, y.to(torch.complex64)

Inductor lowers prims.convert_element_type to a complex dtype as a copy
fallback, since Triton has no complex pointer: the LayerNorm's kernel stores
y, and a pass of its own reads y again to write the complex output:

    helion_fused_add_native_layer_norm_0(arg0_1, arg1_1, arg2_1, arg3_1, buf3)
    buf4 = empty_strided_cuda((64, 768), (768, 1), torch.complex64)
    buf4.copy_(buf3, False)

Lowered here, the conversion is a pointwise node of the complex dtype over
y's ranges, its value y's in the real dtype, which fuses into y's kernel; the
kernel writes the complex buffer through its real view (`torch.view_as_real`,
HelionKernel.store()), the value into the last dim's real part and a zero
into its imaginary part:

    def kernel(in0, in1, in2, in3, out0, out1):
        for tile_x in hl.tile(64):
            ...
            out0[tile_x, :] = tmp20
            out1[tile_x, :, 0] = tmp20
            out1[tile_x, :, 1] = torch.zeros_like(tmp20)

    helion_fused__to_copy_add_native_layer_norm_0(arg0_1, arg1_1, arg2_1,
        arg3_1, buf3, torch.view_as_real(buf4))

The values are the conversion's: the real part is the value converted to
the real dtype of the complex one, the imaginary part +0.0.  The node is
stored and laid out as the conversion's result: a complex buffer whose
layout a consumer or the graph's output still constrains gets the copy
fallback again (ExternKernel.require_strides()).  Declines (Inductor's copy, as
before): a value that is not a real floating point one (integers, bools, a
complex value), symbolic sizes, a device other than CUDA, and every compile
whose cuda_backend is not "helion"."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Any

import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops

from ..codegen.kernel import REAL_OF_COMPLEX

if TYPE_CHECKING:
    from collections.abc import Callable

CONVERT = torch.ops.prims.convert_element_type.default


def real_to_complex(x: object, dtype: torch.dtype) -> object:
    """The stored pointwise node of `x` converted to the complex `dtype`, with
    cuda_backend "helion" on a CUDA device, for a real floating point `x` of
    static size and more than one element; None otherwise. An `x` of one
    element (0-d, or every dim of size 1: x.sum().reshape(1)) keeps
    Inductor's copy: its store has no tile to index beside the part, and
    store() would write out0[(), 0] = tmp1. An empty `x` keeps it too."""
    sizes = x.get_size() if isinstance(x, ir.TensorBox) else ()
    if not (
        inductor_config.cuda_backend == "helion"
        and dtype in REAL_OF_COMPLEX
        and isinstance(x, ir.TensorBox)
        and (device := x.get_device()) is not None
        and device.type == "cuda"
        and x.get_dtype().is_floating_point
        and all(isinstance(size, int) or size.is_Integer for size in sizes)
        and math.prod(int(size) for size in sizes) > 1
    ):
        return None
    real = REAL_OF_COMPLEX[dtype]
    src = x.get_dtype()
    loader = x.make_loader()

    def inner_fn(index: list[Any]) -> Any:  # noqa: ANN401
        value = loader(index)
        if src != real:
            # x's values in its own dtype, as the conversion reads them: a
            # bf16 LayerNorm's output is computed in float32 and rounded only
            # where it is stored, out0[tile_x, :] = tmp20.to(torch.bfloat16);
            # without this rounding the real part would be tmp20 itself.
            value = ops.to_dtype(value, src, use_compute_types=False)
        return ops.to_dtype(value, real)

    out = ir.Pointwise.create(
        device=device, dtype=dtype, inner_fn=inner_fn, ranges=list(x.get_size())
    )
    out.realize()
    # Laid out as the conversion's result (its FX node's value), a permuted
    # value's strides too: the graph's output would otherwise copy the complex
    # buffer into those strides (ExternKernel.require_strides()).
    node = V.graph.current_node
    value = None if node is None else node.meta.get("val")
    if isinstance(value, torch.Tensor) and all(
        isinstance(stride, int) for stride in value.stride()
    ):
        return ir.ExternKernel.require_exact_strides(out, list(value.stride()))
    return ir.ExternKernel.require_contiguous(out)


def lowering_of_complex_conversion(
    replaced: Callable[..., Any] | None,
) -> Callable[..., Any]:
    """The user lowering of prims.convert_element_type: real_to_complex(),
    else the replaced entry (a user's lowering, or None for Inductor's)."""

    def lowering(
        x: object, dtype: torch.dtype, *args: object, **kwargs: object
    ) -> object:
        out = real_to_complex(x, dtype)
        if out is None and replaced is not None:
            out = replaced(x, dtype, *args, **kwargs)
        return out

    return lowering
