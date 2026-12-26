from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._inductor import config
from torch._inductor.codegen.common import CSEVariable
from torch._inductor.codegen.common import OpOverrides
from torch._inductor.codegen.common import PythonPrinter
from torch._inductor.codegen.simd import constant_repr
from torch._inductor.utils import TRITON_FLOAT8_DTYPES
from torch._inductor.utils import upcast_compute_type as inductor_upcast_compute_type
from torch._inductor.virtualized import V

from .. import config as helion_config
from ..support import UPCAST_TO_FP32
from ..support import emulate_half_erf

if TYPE_CHECKING:
    from collections.abc import Callable

    import sympy

    from .kernel import HelionKernel


def upcast_compute_type(dtype: torch.dtype) -> torch.dtype:
    """float16 and bfloat16 values compute in float32, as in Triton kernels,
    unless config.triton.codegen_upcast_to_fp32 is off: Inductor's
    upcast_compute_type(), which from PyTorch 2.17 on upcasts for
    cuda_backend "helion" too, by the feature UPCAST_TO_FP32 that
    HelionScheduling declares. Before 2.17 it upcasts only for cuda_backend
    "triton"; with that, a Helion kernel computes relu(a @ b + bias) with
        tmp2 = in2[tile_x]
    and adds the bf16 bias to the fp32 accumulator in bf16, rather than with
        tmp2 = in2[tile_x].to(torch.float32)"""
    if UPCAST_TO_FP32 is not None:
        return inductor_upcast_compute_type(dtype)
    if (
        dtype in (torch.float16, torch.bfloat16)
        and config.triton.codegen_upcast_to_fp32
    ):
        return torch.float32
    return dtype


def number_constant(value: object, dtype: torch.dtype) -> bool:
    """Whether HelionOverrides.constant() writes ops.constant(value, dtype) as a
    Python number: a float32 one (bf16 and fp16 compute in float32)."""
    return upcast_compute_type(dtype) == torch.float32 and not isinstance(value, bool)


class HelionPrinter(PythonPrinter):
    """Prints Min/Max over tile index tensors as torch.minimum/maximum."""

    def _print_min_max(self, expr: sympy.Expr, name: str) -> str:
        values = []
        for arg in cast("tuple[sympy.Expr, ...]", expr.args):
            value = self.doprint(arg, simplify=False)
            if not arg.free_symbols:
                # pyrefly: ignore [missing-attribute]
                dtype = torch.int64 if arg.is_integer else torch.float64
                value = f"hl.full([], {value}, dtype={dtype})"
            values.append(value)
        result = values[0]
        for value in values[1:]:
            result = f"torch.{name}({result}, {value})"
        return result

    def _print_Min(self, expr: sympy.Expr) -> str:
        return self._print_min_max(expr, "minimum")

    def _print_Max(self, expr: sympy.Expr) -> str:
        return self._print_min_max(expr, "maximum")


def rounds_narrow_casts() -> bool:
    """Round compute casts before widening BF16 and FP16 back to FP32.

    Metal always rounds. Under precision emulation a lowering can end
    with a compute cast alone (e.g. per-channel dequantization), without
    an explicit round trip in the IR to protect its fused consumers.
    """
    return helion_config.backend == "metal" or config.emulate_precision_casts


class HelionOverrides(OpOverrides):
    """Inductor ops as Helion device code, i.e. torch ops on tiles. The ops that
    are a single torch function are added from TORCH_FUNCTIONS below."""

    @staticmethod
    # pyrefly: ignore [bad-override]
    def erf(x: CSEVariable) -> str:
        # CuTe's libdevice rounds erf(±0.0014820098876953125) to an
        # FP32 midpoint between adjacent FP16 values. The next cast goes
        # one ULP past CUDA 13.0 eager. For that FP16 operation compute in
        # FP64 and round directly to half, then restore the compute type.
        # A user of the unrounded value must still see the FP32 operation.
        if (
            emulate_half_erf()
            and x.dtype == torch.float32
            and cast("HelionKernel", V.kernel).rounded_values.get(x.name)
            == torch.float16
            and (node := V.interpreter.current_node) is not None
            and node.target == "erf"
            and node.users
            and all(
                user.target == "to_dtype"
                and user.args[2] == torch.float16
                and user.kwargs.get("use_compute_types") is False
                for user in node.users
            )
        ):
            return (
                f"torch.erf({x}.to(torch.float64)).to(torch.float16).to(torch.float32)"
            )
        return f"torch.erf({x})"

    @staticmethod
    def constant(value: bool | float, dtype: torch.dtype) -> str:
        """A float32 constant is a Python float, as in a Helion kernel written
        by hand, which the Helion compiler's rewrites take for one: of the
        threshold of a dropout mask, rand > 0.1 compares the random words
        against one integer cutoff, where with a 0-d tensor each element
        converts its word to fp32 and compares.  A Python float and a 0-d
        tensor promote alike against a tensor of the same dtype category (a
        bf16 x + 1.0 stays bf16), which is all Inductor's ops mix (it casts
        their operands to one dtype first).  An op that takes no Python
        scalar (torch.maximum(x, 0.0), a store, a cast) gets it as a 0-d
        tensor (HelionKernel.as_tensor()).  Other constants stay 0-d tensors
        of their dtype: hl.full([], 4, dtype=torch.int64), and a float64 one,
        whose printed number would share the CSE entry of the same float32
        constant."""
        if number_constant(value, dtype):
            return constant_repr(float(value))
        dtype = upcast_compute_type(dtype)
        return f"hl.full([], {constant_repr(value)}, dtype={dtype})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def to_dtype(
        x: CSEVariable,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> CSEVariable | str:
        if use_compute_types:
            compute_dtype = upcast_compute_type(dtype)
            if rounds_narrow_casts() and compute_dtype != dtype and x.dtype != dtype:
                # Rounded to dtype, as eager's cast rounds, then computed in
                # compute_dtype.
                return f"{x}.to({dtype}).to({compute_dtype})"
            dtype = compute_dtype
        if x.dtype == dtype:
            return x
        is_float = x.dtype is not None and x.dtype.is_floating_point
        # The casts TritonOverrides.to_dtype also splits. A direct cast turns a
        # negative float into 0 in uint8, where eager wraps it: (-5.3).to(uint8)
        # is 251. Triton cannot cast an integer or bool to fp8.
        if dtype == torch.uint8 and is_float:
            return f"{x}.to(torch.int16).to(torch.uint8)"
        if dtype in TRITON_FLOAT8_DTYPES and not is_float:
            return f"{x}.to(torch.float32).to({dtype})"
        return f"{x}.to({dtype})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def to_dtype_bitcast(
        x: CSEVariable, dtype: torch.dtype, src_dtype: torch.dtype
    ) -> str:
        # A bf16 value is computed in FP32 (see to_dtype): cast it back before
        # reinterpreting its 16 bits.
        value = f"{x}" if x.dtype == src_dtype else f"{x}.to({src_dtype})"
        result = f"{value}.view({dtype})"
        compute_dtype = upcast_compute_type(dtype)
        return result if compute_dtype == dtype else f"{result}.to({compute_dtype})"

    @staticmethod
    def index_expr(expr: sympy.Expr, dtype: torch.dtype) -> CSEVariable:
        return cast("HelionKernel", V.kernel).index_expr(expr, dtype)

    @staticmethod
    def value_expr(expr: sympy.Expr, dtype: torch.dtype) -> CSEVariable:
        return cast("HelionKernel", V.kernel).index_expr(expr, dtype)

    @staticmethod
    # pyrefly: ignore [bad-override]
    def masked(
        mask: CSEVariable, body: Callable[[], CSEVariable], other: bool | float
    ) -> CSEVariable:
        kernel = cast("HelionKernel", V.kernel)
        node = cast("torch.fx.Node", V.interpreter.current_node)
        kernel.masked_calls.append(node)
        try:
            return kernel.masked(mask, body, other)
        finally:
            kernel.masked_calls.pop()

    @staticmethod
    # pyrefly: ignore [bad-override]
    def rand(seed: CSEVariable, offset: CSEVariable) -> str:
        return cast("HelionKernel", V.kernel).rand(seed, offset)

    @staticmethod
    # pyrefly: ignore [bad-override]
    def randn(seed: CSEVariable, offset: CSEVariable) -> str:
        return cast("HelionKernel", V.kernel).randn(seed, offset)

    @staticmethod
    # pyrefly: ignore [bad-override]
    def randint64(
        seed: CSEVariable, offset: CSEVariable, low: CSEVariable, high: CSEVariable
    ) -> str:
        return cast("HelionKernel", V.kernel).randint64(seed, offset, low, high)

    @staticmethod
    # pyrefly: ignore [bad-override]
    def identity(x: CSEVariable) -> CSEVariable:
        return x

    @staticmethod
    # pyrefly: ignore [bad-override]
    def fma(x: str, y: str, z: str) -> str:
        return f"torch.addcmul({z}, {x}, {y})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def div_rn(x: CSEVariable, y: CSEVariable) -> str:
        # TritonOverrides.div_rn uses ordinary division outside fp32.
        if x.dtype != torch.float32 or y.dtype != torch.float32:
            return f"{x} / {y}"
        return f"hl._div_rn({x}, {y})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def mul_rn(x: str, y: str) -> str:
        return f"hl._mul_rn({x}, {y})"

    @staticmethod
    # pyrefly: ignore [bad-override]
    def truncdiv(a: str, b: str) -> str:
        return f'torch.div({a}, {b}, rounding_mode="trunc")'

    @staticmethod
    # pyrefly: ignore [bad-override]
    def floordiv(a: str, b: str) -> str:
        return f'torch.div({a}, {b}, rounding_mode="floor")'

    @staticmethod
    # pyrefly: ignore [bad-override]
    def where(condition: object, a: object, b: object) -> object:
        """torch.where(condition, a, b), or the value it picks where the tiles'
        ranges prove `condition` (HelionKernel.proven()), as for the
        tile_x.index < 100 of
        (torch.cat([x, y], -1) * 2)[:, :50] over tiles of x < 50 only:
            tmp13 = torch.where(tmp4, tmp7, tmp12)
            tmp15 = tmp13 * tmp14
        becomes tmp12 = tmp5 * tmp11, and the other branch, y's masked load
        (HelionKernel.masked()), is dead code Helion drops. A Python number
        picked, as the 0.0 of ops.where(mask, 0.0, x) of a mask proven true,
        keeps the torch.where: the kernel's CSE takes no number."""
        if isinstance(condition, CSEVariable):
            truth = cast("HelionKernel", V.kernel).proven(condition)
            if truth is not None:
                picked = a if truth else b
                if isinstance(picked, (CSEVariable, str)):
                    return picked
        return f"torch.where({condition}, {a}, {b})"


# Inductor ops that are one torch function of the same arguments, e.g.
# ops.sinh(x) -> torch.sinh(x) and ops.atan2(y, x) -> torch.atan2(y, x).
# fmt: off
TORCH_FUNCTIONS = {
    **{name: f"torch.{name}" for name in [
        "minimum", "maximum", "logical_and", "logical_or", "logical_not",
        "logical_xor", "relu", "abs", "sign", "signbit", "isinf", "isnan", "reciprocal",
        "sqrt", "rsqrt", "square", "pow", "exp", "exp2", "expm1", "log", "log1p", "log2",
        "log10", "sigmoid", "erfc", "erfinv", "lgamma", "i0", "sin", "cos", "tan", "sinh",
        "cosh", "tanh", "asin", "acos", "atan", "asinh", "acosh", "atanh", "atan2",
        "floor", "ceil", "trunc", "round", "copysign", "hypot", "nextafter", "fmod",
        "remainder", "bitwise_left_shift", "bitwise_right_shift",
    ]},
    **{name: f"torch.special.{name}" for name in [
        "bessel_j0", "bessel_j1", "bessel_y0", "bessel_y1", "erfcx", "i1",
        "modified_bessel_i0", "modified_bessel_i1",
    ]},
    # C-style, with the sign of a; a % b on torch tensors takes the sign of b.
    "mod": "torch.fmod",
}
# fmt: on


def _torch_call(function: str) -> Callable[..., str]:
    return lambda *args: f"{function}({', '.join(map(str, args))})"


for _name, _function in TORCH_FUNCTIONS.items():
    setattr(HelionOverrides, _name, staticmethod(_torch_call(_function)))
