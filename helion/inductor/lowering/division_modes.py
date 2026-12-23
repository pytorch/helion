"""Preserve the rounding points of floating floor and truncating division.

Stock Inductor emits floor(div_rn(a, b)). For float32 1.0 // 0.1 the
divisor is just above a tenth but the quotient rounds up to 10 before
the floor. Helion, like eager PyTorch, subtracts the remainder first:

    tmp2 = torch.fmod(tmp0, tmp1)
    ...
    tmp5 = tmp0 - tmp2
    tmp6 = torch.where(tmp4, tmp5, tmp0)   # keep x for a zero divisor
    tmp7 = hl._div_rn(tmp6, tmp1)

The result is 9. Inductor's ops.floordiv is for integers only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor.ir import TensorBox
from torch._inductor.lowering import broadcast_tensors
from torch._inductor.lowering import div_mode
from torch._inductor.lowering import make_pointwise
from torch._inductor.lowering import to_dtype
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops

from ..._compiler.backend import FloorDivision
from ..._compiler.backend_registry import get_backend
from ..._compiler.inductor_lowering_extra import _floor_divide_float
from ..._compiler.inductor_lowering_extra import _truncating_operands_as_eager_reads
from ..._compiler.inductor_lowering_extra import host_number_read_in
from .. import config as helion_config

if TYPE_CHECKING:
    from collections.abc import Callable


DIV_MODES = (torch.ops.aten.div.Tensor_mode, torch.ops.aten.div.Scalar_mode)


def _truncate_quotient(a: object, b: TensorBox) -> TensorBox:
    """With a tensor divisor CUDA rounds before truncation.

    torch.trunc(tmp0 / tmp1) truncates an approximate 33 / 33 to 0.
    For fp16, even torch.trunc(hl._div_rn(tmp0, tmp1)) truncates
    2144 / 65 to 32. Rounding to half first gives eager's 33.
    """
    dtype = b.get_dtype()
    operands = (
        broadcast_tensors(a, b)
        if isinstance(a, TensorBox)
        else (host_number_read_in(a, dtype), b)
    )

    def inner(x: object, y: object) -> object:
        value = ops.div_rn(x, y)
        if dtype in (torch.float16, torch.bfloat16):
            value = ops.to_dtype(
                ops.to_dtype(value, dtype, use_compute_types=False), torch.float32
            )
        return ops.trunc(value)

    return make_pointwise(inner)(*operands)


def lowering_of_division_modes(
    replaced: Callable[..., Any] | None,
) -> Callable[..., Any]:
    """Lower floating div modes on CUDA and pass the rest through."""

    def lowering(a: object, b: object, *args: object, **kwargs: object) -> object:
        if (
            not args
            and (mode := kwargs.get("rounding_mode")) in ("floor", "trunc")
            and inductor_config.cuda_backend == "helion"
            # Keep x // x.size(1) symbolic until scheduling declines the
            # dynamic shape. host_number_read_in cannot read a symbol.
            and not isinstance(a, sympy.Basic)
            and not isinstance(b, sympy.Basic)
            and (backend := get_backend(helion_config.backend)).float_floor_division
            is FloorDivision.EAGER_CUDA
            and (node := V.graph.current_node) is not None
            and isinstance(result := node.meta.get("val"), torch.Tensor)
            and result.device.type == "cuda"
            and result.is_floating_point()
        ):
            # Read each tensor in the promoted dtype. Without the cast
            # to half, int(2049) / half(3) truncates to 683 instead
            # of 682, and half(65) // float32(65.01) gives 0 instead
            # of 1 for a 0-d divisor. Keep use_compute_types here:
            # torch 2.9-2.11 lack it on the lowering used by the core.
            if isinstance(a, TensorBox):
                a = to_dtype(a, result.dtype, use_compute_types=False)
            if isinstance(b, TensorBox):
                b = to_dtype(b, result.dtype, use_compute_types=False)
            if mode == "floor":
                return _floor_divide_float(a, b, backend)
            if isinstance(b, TensorBox):
                return _truncate_quotient(a, b)
            a, b = _truncating_operands_as_eager_reads(a, b)
            # Keep the reciprocal product for a Python divisor. 41 / 41.0
            # truncates to 0 where division by a tensor gives 1. Read the
            # number as eager does first: multiplying by 1 / 3.0000001
            # truncates 3 to 0, but 1 / float32(3.0000001) gives 1.
            # Keep the reciprocal and product in fp32 even with compute
            # upcasting off. x * bf16(1 / 41) truncates bf16(41) to 1.
            if isinstance(a, TensorBox) and result.dtype in (
                torch.float16,
                torch.bfloat16,
            ):
                a = to_dtype(a, torch.float32)
            return to_dtype(div_mode(a, b, rounding_mode="trunc"), result.dtype)
        return replaced(a, b, *args, **kwargs) if replaced is not None else None

    return lowering
