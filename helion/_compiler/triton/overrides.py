"""HelionTritonOverrides -- subclass of Inductor's TritonOverrides."""

from __future__ import annotations

import torch
from torch._inductor import config as inductor_config
from torch._inductor.codegen.triton import TritonOverrides
from torch._inductor.codegen.triton import triton_compute_type
from torch._inductor.virtualized import V
from torch._prims_common import is_integer_dtype

from ..device_function import DeviceFunction
from ..inductor_lowering_extra import keeps_negative_nan_literal

# The bit pattern of -nan in each float compute type.
_NEGATIVE_NAN_BITS = {
    "tl.float32": ("tl.uint32", 0xFFC00000),
    "tl.float64": ("tl.uint64", 0xFFF8000000000000),
}


class HelionTritonOverrides(TritonOverrides):
    """Helion Triton op overrides.

    Inherits all expression generation from Inductor's TritonOverrides.
    """

    @staticmethod
    def _shaped_constant(
        value: bool | float, dtype: torch.dtype, shape: list[int]
    ) -> str:
        # Like -0.0 (handled by Inductor), a negative NaN reaches Triton
        # unsigned, and copysign(x, -nan) reads the sign.
        triton_type = triton_compute_type(dtype)
        if keeps_negative_nan_literal(value) and triton_type in _NEGATIVE_NAN_BITS:
            bits_type, bits = _NEGATIVE_NAN_BITS[triton_type]
            return (
                f"tl.full({shape}, {bits:#x}, {bits_type})"
                f".to({triton_type}, bitcast=True)"
            )
        return TritonOverrides._shaped_constant(value, dtype, shape)

    @staticmethod
    def maximum(a: str, b: str) -> str:
        if inductor_config.use_fast_math:
            return f"tl.maximum({a}, {b})"
        return TritonOverrides.maximum(a, b)

    @staticmethod
    def minimum(a: str, b: str) -> str:
        if inductor_config.use_fast_math:
            return f"tl.minimum({a}, {b})"
        return TritonOverrides.minimum(a, b)

    @staticmethod
    def _can_simplify_div() -> bool:
        """Whether the current floordiv/remainder can use plain ``//``/``%``:
        under the config, every dividend is nonnegative and the divisor is one
        positive integer of the result's dtype (``DeviceFunction.index_range``),
        where Triton's truncating ``//`` and ``%`` equal Python's."""
        from ..tile_dependency import _nonnegative

        node = V.current_node
        if node is None or len(node.args) < 2:
            return False
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or not is_integer_dtype(val.dtype):
            return False
        device_function = DeviceFunction.current()
        dividend = device_function.index_range(node.args[0])
        divisor = device_function.index_range(node.args[1])
        return (
            dividend is not None
            and divisor is not None
            and divisor.point
            and _nonnegative(dividend.lo)
            # pyrefly: ignore [unsupported-operation]
            and _nonnegative(divisor.lo - 1)
            # pyrefly: ignore [unsupported-operation]
            and _nonnegative(torch.iinfo(val.dtype).max - divisor.lo)
        )

    @staticmethod
    def floordiv(a: str, b: str) -> str:
        """Simplified floor division for non-negative integer operands.

        Triton's ``//`` is truncation division, which equals floor division
        when both operands are non-negative.  Emits ``a // b`` directly
        instead of Inductor's defensive sequence that handles negative
        operands and division-by-zero.
        """
        if HelionTritonOverrides._can_simplify_div():
            return f"{a} // {b}"
        return TritonOverrides.floordiv(a, b)

    @staticmethod
    def mod(x: str, y: str) -> str:
        """C remainder; IEEE ``fmod`` for floats.

        Triton's float ``%`` rounds an exact multiple to +0 where ``fmod``
        (and eager) keep the dividend's sign, e.g. ``-1.5 % 0.5``.
        """
        node = V.current_node
        val = node.meta.get("val") if node is not None else None
        if isinstance(val, torch.Tensor) and val.dtype.is_floating_point:
            return f"libdevice.fmod({x}, {y})"
        return TritonOverrides.mod(x, y)

    @staticmethod
    def remainder(a: str, b: str) -> str:
        """Simplified remainder for non-negative integer operands.

        For non-negative operands, Triton's ``%`` matches Python's ``%``.
        Emits ``a % b`` directly instead of Inductor's defensive sequence
        that handles negative operands.
        """
        if HelionTritonOverrides._can_simplify_div():
            return f"{a} % {b}"
        return TritonOverrides.remainder(a, b)
