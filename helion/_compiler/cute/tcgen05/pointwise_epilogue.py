"""General Inductor ``PointwiseLowering`` -> ``cute.TensorSSA`` lowering for
tcgen05 epilogue DAGs.

``cute_epilogue.py`` runs fast-path peephole matchers first (preserving packed
``f32x2`` templates, promoted rowvec staging, and fanout prefix sharing).  Any
other pure-pointwise FX node whose ``meta["lowering"]`` is an Inductor
:class:`PointwiseLowering` falls through to :func:`lower_pointwise_to_tensorssa`
here, which:

1. Runs ``PointwiseLowering._check_position_preserving_load`` on every load
   inside ``buffer.data.inner_fn(indices)`` so index-remapping ops (``flip``,
   ``rot90``, ``roll``, ``gather``, ``transpose``, ``pad``) are refused.
2. Evaluates ``inner_fn(indices)`` through :class:`_TensorSSAOpsHandler`, a
   pure-functional ``OpsHandler`` that records a frozen mini-SSA program of
   verified ``cute.TensorSSA`` expressions (zero ``CodegenState`` /
   ``DeviceFunction`` mutation, safe at bind/preflight time).
3. Refuses coordinate-dependent ``index_expr`` (``mi.index``, ``ni.index``),
   RNG ops, side effects, ``div_rn`` (scalar-only on CuTeDSL), and unsupported
   dtypes (``float64``, ``int64``, complex) cleanly so those graphs continue to
   route to ``fragment_epilogue`` or the scalar fallback.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import sympy
import torch
from torch._inductor.ops_handler import DefaultHandler
from torch._inductor.virtualized import OpsValue
from torch._inductor.virtualized import V

from .... import exc
from ....language import _gelu_tanh_approx as _gelu_ops
from ....language import _tracing_ops
from ....language import creation_ops
from ....language import memory_ops
from ....language import view_ops
from ....language._gelu_tanh_approx import _gelu_erf
from ....language._gelu_tanh_approx import _gelu_tanh_approx
from ...compile_environment import CompileEnvironment
from ...compile_environment import _symint_expr
from ...host_function import HostFunction
from ...inductor_lowering import FakeGraphLowering
from ...inductor_lowering import PointwiseLowering
from ...inductor_lowering import rounds_its_quotient
from ...rebound_dims import node_may_rebind_block_ids
from ..gelu_tanh_approx import gelu_erf_cute_template
from ..gelu_tanh_approx import gelu_tanh_cute_template
from ..math_templates import SIGMOID_TEMPLATE
from ..math_templates import float_literal

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

# Dtypes supported natively as ``cute.TensorSSA`` register fragments in tcgen05
# epilogues.  ``float64`` / ``int64`` / unsigned wide ints are declined so we
# never silently narrow precision or emit unsupported vector types.
_TENSORSSA_DTYPE_STR: dict[torch.dtype, str] = {
    torch.float32: "cutlass.Float32",
    torch.float16: "cutlass.Float16",
    torch.bfloat16: "cutlass.BFloat16",
    torch.float8_e4m3fn: "cutlass.Float8E4M3FN",
    torch.float8_e5m2: "cutlass.Float8E5M2",
    torch.bool: "cutlass.Boolean",
    torch.int32: "cutlass.Int32",
    torch.int16: "cutlass.Int16",
    torch.int8: "cutlass.Int8",
    torch.uint8: "cutlass.Uint8",
}

# An operand may also be int64, as the padding mask of
# ``(x @ w) * mask[:, None]`` is. It converts to a floating type or to bool, or
# compares with a constant (``mask == 0``); no result is int64.
_OPERAND_DTYPES = frozenset({*_TENSORSSA_DTYPE_STR, torch.int64})

_FLOAT_COMPUTE_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32})
_LOW_PRECISION_FLOAT_DTYPES = frozenset({torch.float16, torch.bfloat16})
_FP8_DTYPES = frozenset({torch.float8_e4m3fn, torch.float8_e5m2})
_SIGNED_INT_DTYPES = frozenset({torch.int8, torch.int16, torch.int32})
_UNSIGNED_INT_DTYPES = frozenset({torch.uint8})
_INT_DTYPES = _SIGNED_INT_DTYPES | _UNSIGNED_INT_DTYPES

# Unary ``cute.math.<name>(x[, fastmath=True])`` ops verified to accept
# ``cute.TensorSSA`` (a subclass of ``Vector``).
_UNARY_TRANSCENDENTAL_MATH_OPS: dict[str, str] = {
    "exp": "exp",
    "exp2": "exp2",
    "expm1": "expm1",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "log1p": "log1p",
    "sqrt": "sqrt",
    "rsqrt": "rsqrt",
    "cbrt": "cbrt",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "sinh": "sinh",
    "cosh": "cosh",
    "asinh": "asinh",
    "acosh": "acosh",
    "atanh": "atanh",
    "tanh": "tanh",
    "erf": "erf",
    "erfc": "erfc",
}

# Exact rounding ops on ``cute.TensorSSA`` (never pass ``fastmath=True``).
_UNARY_ROUNDING_MATH_OPS: dict[str, str] = {
    "floor": "floor",
    "ceil": "ceil",
    "trunc": "trunc",
    "round": "roundeven",
}


class _UnsupportedPointwiseOp(Exception):
    """Raised internally when a ``PointwiseLowering`` invokes an op or dtype
    not supported on ``cute.TensorSSA``."""


@dataclasses.dataclass(frozen=True)
class PointwiseInputSpec:
    """Representation of one classified child operand passed into
    :func:`lower_pointwise_to_tensorssa`."""

    name: str
    fx_dtype: torch.dtype
    actual_dtype: torch.dtype
    is_tensor: bool
    operand_index: int | None = None
    constant_value: float | int | bool | None = None


@dataclasses.dataclass(frozen=True)
class LoweredPointwiseProgram:
    """Frozen mini-SSA program rendered over ``{arg0}``, ``{arg1}``, ..."""

    op_name: str
    program: tuple[tuple[str, str], ...]
    result_expr: str
    result_dtype: torch.dtype
    actual_dtype: torch.dtype
    is_tensor_ssa: bool
    transcendental_count: int
    uses_tensor_only_ops: bool


@dataclasses.dataclass(frozen=True)
class _Val:
    expr: str
    dtype: torch.dtype
    is_tensor: bool
    const: float | int | bool | None = None
    rounded_dtype: torch.dtype | None = None


def supports_tensorssa_op(name: str) -> bool:
    """Operations implemented by the register handler, including its unary tables."""
    return (
        name in _UNARY_TRANSCENDENTAL_MATH_OPS
        or name in _UNARY_ROUNDING_MATH_OPS
        or (not name.startswith("_") and name in vars(_TensorSSAOpsHandler))
    )


def supports_tensorssa_integer_op(
    name: str, dtype: torch.dtype, constant: float | None
) -> bool:
    """Whether the register handler takes an op on integers of ``dtype``.
    ``constant`` is the value of a literal last operand, as 3 in ``x << 3``."""
    # lower_pointwise_to_tensorssa() takes no division that rounds its quotient
    # (rounds_its_quotient()), as x // 7 does. torch.fmod(x, 7) is no division.
    if name in ("floordiv", "truncdiv", "remainder", "where"):
        return False
    if name == "mod":
        return bool(constant)
    if name == "bitwise_left_shift":
        bits = dtype.itemsize * 8 - (2 if dtype in _SIGNED_INT_DTYPES else 1)
        return constant is not None and 0 <= constant <= bits
    # KNOWN_GAPS.md, ptxas-signed-extrema-chains
    if name in ("maximum", "minimum"):
        return dtype in (torch.bool, torch.int8, torch.uint8)
    if name == "relu":
        return dtype == torch.int8
    return name != "sign" or dtype in _SIGNED_INT_DTYPES


def is_tensorssa_dtype(dtype: torch.dtype) -> bool:
    """Whether ``dtype`` is supported as a ``cute.TensorSSA`` fragment element type."""
    return dtype in _TENSORSSA_DTYPE_STR


def _is_negative_zero(value: object) -> bool:
    return isinstance(value, float) and value == 0.0 and math.copysign(1.0, value) < 0.0


def narrow_integer_cast(expr: str, dtype: torch.dtype, *, tensor: bool) -> str:
    # Float -> i8 is out of range for 128.0. Truncate the integer word
    # instead so the result wraps to -128, including in an intermediate
    # acc.to(int8).float(). PyTorch converts floats to bytes through Int64
    # (e.g. 2**32 + 512 is in range), and to signed narrow ints through Int32.
    word = "cutlass.Int32" if dtype.is_signed else "cutlass.Int64"
    target = _TENSORSSA_DTYPE_STR[dtype]
    if tensor:
        return f"({expr}).to({word}).to({target})"
    return f"{target}({word}({expr}))"


def _wrap_int(value: int, dtype: torch.dtype) -> int:
    if dtype == torch.uint8:
        return value & 0xFF
    if dtype == torch.int8:
        v = value & 0xFF
        return v - 0x100 if v >= 0x80 else v
    if dtype == torch.int16:
        v = value & 0xFFFF
        return v - 0x10000 if v >= 0x8000 else v
    if dtype == torch.int32:
        v = value & 0xFFFFFFFF
        return v - 0x100000000 if v >= 0x80000000 else v
    raise _UnsupportedPointwiseOp(f"unsupported integer wrap dtype {dtype}")


def _format_const(value: float | bool, dtype: torch.dtype) -> str:
    if dtype == torch.bool:
        return "True" if bool(value) else "False"
    if dtype in _INT_DTYPES:
        return f"{_TENSORSSA_DTYPE_STR[dtype]}({_wrap_int(int(value), dtype)})"
    if dtype == torch.int64:
        return f"cutlass.Int64({int(value)})"
    if dtype in _FLOAT_COMPUTE_DTYPES or dtype in _FP8_DTYPES:
        fval = float(value)
        if _is_negative_zero(fval):
            # SDK arith.const caches by Python equality, aliasing +/-0; emit the
            # sign bit as an integer so no -0.0 float enters that cache.
            return "cutlass.Int32(-2147483648).bitcast(cutlass.Float32)"
        return float_literal(fval)
    raise _UnsupportedPointwiseOp(f"unsupported constant dtype {dtype}")


def _unwrap_val(x: object) -> _Val:
    unwrapped = x
    while isinstance(unwrapped, OpsValue):
        unwrapped = unwrapped.value
    if isinstance(unwrapped, _Val):
        return unwrapped
    if isinstance(unwrapped, bool):
        return _Val(_format_const(unwrapped, torch.bool), torch.bool, False, unwrapped)
    if isinstance(unwrapped, int):
        return _Val(
            _format_const(unwrapped, torch.int32), torch.int32, False, unwrapped
        )
    if isinstance(unwrapped, float):
        return _Val(
            _format_const(unwrapped, torch.float32), torch.float32, False, unwrapped
        )
    raise _UnsupportedPointwiseOp(f"unexpected operand {type(unwrapped).__name__}")


def _short_op_name(target: object) -> str:
    text = str(target)
    parts = text.split(".")
    return parts[-2] if len(parts) >= 2 else parts[-1]


class _TensorSSAOpsHandler(DefaultHandler):
    """Pure-functional ``OpsHandler`` translating Inductor pointwise ops into
    verified ``cute.TensorSSA`` mini-SSA statements."""

    def __init__(
        self,
        *,
        lowering: PointwiseLowering,
        node: torch.fx.Node,
        indices: list[sympy.Symbol],
        input_map: dict[str, tuple[str | None, PointwiseInputSpec]],
        fast_math: bool,
        narrow_bounded_int64: bool = False,
    ) -> None:
        super().__init__()
        self._lowering = lowering
        self._node = node
        self._indices = indices
        self._index_symbols = frozenset(indices)
        self._input_map = input_map
        self._fast_math = fast_math
        self._narrow_bounded_int64 = narrow_bounded_int64
        self.stmts: list[tuple[str, str]] = []
        self.transcendental_count = 0
        self.uses_tensor_only_ops = False
        self._ref_tensor: str | None = next(
            (
                placeholder
                for placeholder, spec in input_map.values()
                if placeholder is not None and spec.is_tensor
            ),
            None,
        )

    def _bind(
        self,
        expr: str,
        dtype: torch.dtype,
        is_tensor: bool,
        const: float | bool | None = None,
        rounded_dtype: torch.dtype | None = None,
    ) -> _Val:
        var = f"_t{len(self.stmts)}"
        self.stmts.append((var, expr))
        return _Val(f"{{{var}}}", dtype, is_tensor, const, rounded_dtype)

    def _ensure_ref_tensor(self) -> str:
        if self._ref_tensor is None:
            raise _UnsupportedPointwiseOp(
                "TensorSSA-only op has no TensorSSA reference operand"
            )
        return self._ref_tensor

    def _as_tensor(self, val: _Val, target_dtype: torch.dtype | None = None) -> _Val:
        dt = target_dtype or val.dtype
        if dt not in _TENSORSSA_DTYPE_STR:
            raise _UnsupportedPointwiseOp(f"unsupported dtype {dt}")
        if val.is_tensor:
            return val if val.dtype == dt else self._cast_tensor(val, dt)
        ref = self._ensure_ref_tensor()
        scalar = self._cast_scalar(val, dt)
        self.uses_tensor_only_ops = True
        return self._bind(
            f"cute.full({ref}.shape, {scalar.expr}, {_TENSORSSA_DTYPE_STR[dt]})",
            dt,
            True,
        )

    def _cast_scalar(self, val: _Val, dtype: torch.dtype) -> _Val:
        if dtype not in _TENSORSSA_DTYPE_STR:
            raise _UnsupportedPointwiseOp(f"unsupported scalar cast dtype {dtype}")
        if val.const is not None:
            if dtype == torch.bool:
                c = bool(val.const)
                return _Val(_format_const(c, dtype), dtype, False, c)
            if dtype in _INT_DTYPES:
                c_int = int(val.const)
                return _Val(_format_const(c_int, dtype), dtype, False, c_int)
            if dtype in _FLOAT_COMPUTE_DTYPES:
                c_f = float(val.const)
                if dtype in _LOW_PRECISION_FLOAT_DTYPES:
                    c_f = float(torch.tensor(c_f, dtype=dtype, device="cpu").item())
                return _Val(_format_const(c_f, dtype), dtype, False, c_f)
        if val.dtype == dtype:
            return val
        if dtype == torch.bool:
            if val.dtype.is_floating_point:
                return _Val(f"(({val.expr}) != 0.0)", torch.bool, False)
            if val.dtype in _INT_DTYPES:
                return _Val(
                    f"(({val.expr}) != {_format_const(0, val.dtype)})",
                    torch.bool,
                    False,
                )
            raise _UnsupportedPointwiseOp(
                f"unsupported scalar bool cast from {val.dtype}"
            )
        if dtype in (torch.uint8, torch.int8, torch.int16) and (
            val.dtype.is_floating_point
        ):
            return _Val(
                narrow_integer_cast(val.expr, dtype, tensor=False), dtype, False
            )
        return _Val(f"{_TENSORSSA_DTYPE_STR[dtype]}({val.expr})", dtype, False)

    def _cast_tensor(self, val: _Val, dtype: torch.dtype) -> _Val:
        if dtype not in _TENSORSSA_DTYPE_STR:
            raise _UnsupportedPointwiseOp(f"unsupported tensor cast dtype {dtype}")
        if val.dtype == dtype:
            return val
        if dtype == torch.bool:
            # ``TensorSSA.to(cutlass.Boolean)`` lowers to ``fptosi``/``trunci``
            # to i1 (mapping 0.5 -> False and 2 -> False).  Torch tests nonzero
            # (keeping NaN truthy since ``NaN != 0.0`` is True).
            if val.dtype.is_floating_point:
                vf = self._ensure_float32(val)
                return self._bind(f"(({vf.expr}) != 0.0)", torch.bool, True)
            if val.dtype in (*_INT_DTYPES, torch.int64):
                return self._bind(
                    f"(({val.expr}) != {_format_const(0, val.dtype)})",
                    torch.bool,
                    True,
                )
            raise _UnsupportedPointwiseOp(
                f"unsupported tensor bool cast from {val.dtype}"
            )
        self.uses_tensor_only_ops = True
        src = val.expr
        if val.dtype.is_floating_point and dtype in (
            torch.int8,
            torch.uint8,
            torch.int16,
        ):
            return self._bind(narrow_integer_cast(src, dtype, tensor=True), dtype, True)
        if val.dtype in (torch.bool, *_INT_DTYPES, torch.int64) and dtype in (
            _LOW_PRECISION_FLOAT_DTYPES | _FP8_DTYPES
        ):
            # Route bool/int -> 16-bit/FP8 through Float32 to avoid unsupported
            # direct narrow-int/bool -> half/FP8 vector conversions in MLIR.
            wide = f"({src}).to(cutlass.Float32)"
            if dtype in _FP8_DTYPES:
                # As in dtypes._integer_as_float32_text: MLIR folds i8 -> f32
                # -> fp8 into a reinterpretation of the bits.
                wide = f"({wide} + cutlass.Float32(0.0))"
            src = self._bind(wide, torch.float32, True).expr
        return self._bind(f"({src}).to({_TENSORSSA_DTYPE_STR[dtype]})", dtype, True)

    def _to_dtype_val(self, val: _Val, dtype: torch.dtype) -> _Val:
        return (
            self._cast_tensor(val, dtype)
            if val.is_tensor
            else self._cast_scalar(val, dtype)
        )

    def _ensure_float32(self, val: _Val) -> _Val:
        return self._to_dtype_val(val, torch.float32)

    def _coerce_arithmetic_pair(
        self, a: _Val, b: _Val
    ) -> tuple[_Val, _Val, torch.dtype]:
        if a.dtype.is_floating_point or b.dtype.is_floating_point:
            return self._ensure_float32(a), self._ensure_float32(b), torch.float32
        if a.dtype == torch.bool and b.dtype == torch.bool:
            return a, b, torch.bool
        if a.dtype in _INT_DTYPES or b.dtype in _INT_DTYPES:
            common = torch.promote_types(a.dtype, b.dtype)
            if common not in _INT_DTYPES:
                raise _UnsupportedPointwiseOp(f"unsupported int promotion {common}")
            return self._to_dtype_val(a, common), self._to_dtype_val(b, common), common
        raise _UnsupportedPointwiseOp(
            f"unsupported operand pair ({a.dtype}, {b.dtype})"
        )

    def _default(
        self, name: str, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> _Val:
        if name in _UNARY_TRANSCENDENTAL_MATH_OPS and len(args) == 1 and not kwargs:
            return self._unary_math(
                _unwrap_val(args[0]),
                _UNARY_TRANSCENDENTAL_MATH_OPS[name],
                transcendental=True,
            )
        if name in _UNARY_ROUNDING_MATH_OPS and len(args) == 1 and not kwargs:
            return self._unary_math(
                _unwrap_val(args[0]),
                _UNARY_ROUNDING_MATH_OPS[name],
                transcendental=False,
            )
        raise _UnsupportedPointwiseOp(f"unsupported pointwise op {name!r}")

    def _scalar_f32_expr(self, val: _Val) -> str:
        """Ensure a scalar float expression is typed ``cutlass.Float32`` when
        passed to CuTeDSL intrinsics (``cute.arch.fmax``, ``cute.math.*``)."""
        if val.const is not None or val.dtype != torch.float32:
            return f"cutlass.Float32({val.expr})"
        return val.expr

    def _unary_math(self, x: _Val, cute_name: str, *, transcendental: bool) -> _Val:
        x_f32 = self._ensure_float32(x)
        if transcendental:
            self.transcendental_count += 1
        suffix = ", fastmath=True" if (transcendental and self._fast_math) else ""
        arg_expr = x_f32.expr if x_f32.is_tensor else self._scalar_f32_expr(x_f32)
        return self._bind(
            f"cute.math.{cute_name}({arg_expr}{suffix})",
            torch.float32,
            x_f32.is_tensor,
        )

    def load(self, name: str, index: sympy.Expr) -> _Val:  # type: ignore[override]
        self._lowering._check_position_preserving_load(
            self._node, self._indices, name, index
        )
        entry = self._input_map.get(name)
        if entry is None:
            raise _UnsupportedPointwiseOp(f"unknown pointwise load buffer {name!r}")
        placeholder, spec = entry
        if spec.constant_value is not None:
            return self.constant(spec.constant_value, spec.fx_dtype)
        assert placeholder is not None
        return _Val(placeholder, spec.actual_dtype, spec.is_tensor)

    def constant(self, value: bool | float, dtype: torch.dtype) -> _Val:  # type: ignore[override]
        if (
            dtype is torch.int64
            and self._narrow_bounded_int64
            and isinstance(value, int)
            and not isinstance(value, bool)
            and abs(value) <= 32767
        ):
            dtype = torch.int32
        if dtype not in _OPERAND_DTYPES:
            raise _UnsupportedPointwiseOp(f"unsupported constant dtype {dtype}")
        return _Val(_format_const(value, dtype), dtype, False, value)

    def index_expr(self, expr: sympy.Expr, dtype: torch.dtype) -> _Val:  # type: ignore[override]
        if expr.free_symbols & self._index_symbols:
            raise _UnsupportedPointwiseOp(
                f"coordinate-dependent index_expr {expr} belongs to fragment_epilogue"
            )
        if expr.is_number:
            if dtype in _INT_DTYPES:
                return self.constant(int(expr), dtype)
            if dtype in _FLOAT_COMPUTE_DTYPES:
                return self.constant(float(expr), dtype)
            if dtype == torch.bool:
                return self.constant(bool(expr), dtype)
        raise _UnsupportedPointwiseOp(f"symbolic index_expr {expr} not supported")

    def value_expr(self, expr: sympy.Expr, dtype: torch.dtype) -> _Val:  # type: ignore[override]
        return self.index_expr(expr, dtype)

    def identity(self, x: object) -> _Val:  # type: ignore[override]
        return _unwrap_val(x)

    def _round_tensor_to(self, val: _Val, dtype: torch.dtype) -> _Val:
        """Round a TensorSSA value through a low-precision float dtype and back
        to Float32, using packed ``_cute_bf16_roundtrip_f32x2`` for FP32->BF16."""
        if dtype == torch.bfloat16 and val.dtype == torch.float32:
            self.uses_tensor_only_ops = True
            return self._bind(
                f"_cute_bf16_roundtrip_f32x2({val.expr})",
                torch.float32,
                True,
                rounded_dtype=dtype,
            )
        rounded = self._cast_tensor(val, dtype)
        widened = self._cast_tensor(rounded, torch.float32)
        return dataclasses.replace(widened, rounded_dtype=dtype)

    def to_dtype(  # type: ignore[override]
        self,
        x: object,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> _Val:
        val = _unwrap_val(x)
        if (
            dtype is torch.int64
            and self._narrow_bounded_int64
            and not val.dtype.is_floating_point
        ):
            dtype = torch.int32
        if dtype == torch.int64 and val.dtype in _OPERAND_DTYPES:
            if val.dtype == torch.bool or val.dtype in _INT_DTYPES:
                return self._to_dtype_val(val, torch.int32)
            if val.dtype == torch.int64:
                return val
        if dtype not in _TENSORSSA_DTYPE_STR:
            raise _UnsupportedPointwiseOp(f"unsupported cast target {dtype}")
        if dtype in _LOW_PRECISION_FLOAT_DTYPES and val.is_tensor:
            # Preserve exact 16-bit rounding while keeping compute values in
            # Float32 so downstream arithmetic matches cute_epilogue's contract.
            return self._round_tensor_to(val, dtype)
        return self._to_dtype_val(val, dtype)

    def add(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va, vb, dt = self._coerce_arithmetic_pair(_unwrap_val(a), _unwrap_val(b))
        return self._bind(
            f"(({va.expr}) + ({vb.expr}))", dt, va.is_tensor or vb.is_tensor
        )

    def sub(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va, vb, dt = self._coerce_arithmetic_pair(_unwrap_val(a), _unwrap_val(b))
        return self._bind(
            f"(({va.expr}) - ({vb.expr}))", dt, va.is_tensor or vb.is_tensor
        )

    def mul(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va, vb, dt = self._coerce_arithmetic_pair(_unwrap_val(a), _unwrap_val(b))
        return self._bind(
            f"(({va.expr}) * ({vb.expr}))", dt, va.is_tensor or vb.is_tensor
        )

    def truediv(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va = self._ensure_float32(_unwrap_val(a))
        vb = self._ensure_float32(_unwrap_val(b))
        if self._fast_math and vb.is_tensor:
            return self._bind(
                f"(({va.expr}) * cute.math.rcp(({vb.expr}), approx=True, ftz=True))",
                torch.float32,
                True,
            )
        return self._bind(
            f"(({va.expr}) / ({vb.expr}))", torch.float32, va.is_tensor or vb.is_tensor
        )

    def floordiv(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va, vb, dt = self._coerce_arithmetic_pair(_unwrap_val(a), _unwrap_val(b))
        if dt in _INT_DTYPES and (vb.const is None or vb.const == 0):
            raise _UnsupportedPointwiseOp(
                "integer floordiv requires nonzero constant divisor"
            )
        return self._bind(
            f"(({va.expr}) // ({vb.expr}))", dt, va.is_tensor or vb.is_tensor
        )

    def truncdiv(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self.floordiv(self.sub(a, self.mod(a, b)), b)

    def mod(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va, vb, dt = self._coerce_arithmetic_pair(_unwrap_val(a), _unwrap_val(b))
        if dt in _INT_DTYPES and (vb.const is None or vb.const == 0):
            raise _UnsupportedPointwiseOp(
                "integer mod requires nonzero constant divisor"
            )
        return self._bind(
            f"(({va.expr}) % ({vb.expr}))", dt, va.is_tensor or vb.is_tensor
        )

    def fmod(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self.mod(a, b)

    def remainder(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va, vb, dt = self._coerce_arithmetic_pair(_unwrap_val(a), _unwrap_val(b))
        if not dt.is_floating_point:
            raise _UnsupportedPointwiseOp(
                "non-float remainder not supported on TensorSSA"
            )
        rem = self._bind(
            f"(({va.expr}) % ({vb.expr}))", dt, va.is_tensor or vb.is_tensor
        )
        zero = _format_const(0.0, dt)
        wrong_sign = self._bind(
            f"((({rem.expr}) != {zero}) & ((({rem.expr}) < {zero}) != (({vb.expr}) < {zero})))",
            torch.bool,
            rem.is_tensor,
        )
        adjusted = self._bind(f"(({rem.expr}) + ({vb.expr}))", dt, rem.is_tensor)
        return self.where(wrong_sign, adjusted, rem)

    def neg(self, x: object) -> _Val:  # type: ignore[override]
        vx = _unwrap_val(x)
        return self._bind(f"(-({vx.expr}))", vx.dtype, vx.is_tensor)

    def abs(self, x: object) -> _Val:  # type: ignore[override]
        vx = _unwrap_val(x)
        if vx.dtype.is_floating_point:
            vf = self._ensure_float32(vx)
            return self._bind(f"cute.math.absf({vf.expr})", torch.float32, vf.is_tensor)
        if vx.dtype in _SIGNED_INT_DTYPES:
            return self._bind(f"cute.math.absi({vx.expr})", vx.dtype, vx.is_tensor)
        if vx.dtype in _UNSIGNED_INT_DTYPES:
            return vx
        raise _UnsupportedPointwiseOp(f"unsupported abs dtype {vx.dtype}")

    def square(self, x: object) -> _Val:  # type: ignore[override]
        vx = _unwrap_val(x)
        return self.mul(vx, vx)

    def reciprocal(self, x: object) -> _Val:  # type: ignore[override]
        vx = self._ensure_float32(_unwrap_val(x))
        return self._bind(f"(1.0 / ({vx.expr}))", torch.float32, vx.is_tensor)

    def sigmoid(self, x: object) -> _Val:  # type: ignore[override]
        vx = self._ensure_float32(_unwrap_val(x))
        self.transcendental_count += 1
        return self._bind(
            SIGMOID_TEMPLATE.format(x=vx.expr), torch.float32, vx.is_tensor
        )

    def relu(self, x: object) -> _Val:  # type: ignore[override]
        vx = _unwrap_val(x)
        if vx.dtype.is_floating_point:
            vf = self._ensure_float32(vx)
            if not vf.is_tensor:
                return self._bind(
                    f"cute.arch.fmax({self._scalar_f32_expr(vf)}, 0.0, nan=True)",
                    torch.float32,
                    False,
                )
            return self._bind(
                f"cute.where(({vf.expr}) != ({vf.expr}), ({vf.expr}), "
                f"cute.where(({vf.expr}) > 0.0, ({vf.expr}), 0.0))",
                torch.float32,
                True,
            )
        if vx.dtype in _SIGNED_INT_DTYPES:
            if vx.dtype in (torch.int16, torch.int32):
                # ``handler_ops._in_extremum_chain`` treats ``relu`` as a max
                # link subject to ``ptxas-signed-extrema-chains`` (KNOWN_GAPS.md).
                raise _UnsupportedPointwiseOp(
                    f"signed {vx.dtype} relu declined (ptxas-signed-extrema-chains)"
                )
            if not vx.is_tensor:
                raise _UnsupportedPointwiseOp("scalar-only int relu not supported")
            zero = _format_const(0, vx.dtype)
            return self._bind(
                f"cute.where(({vx.expr}) > {zero}, ({vx.expr}), {zero})",
                vx.dtype,
                True,
            )
        raise _UnsupportedPointwiseOp(f"unsupported relu dtype {vx.dtype}")

    def isnan(self, x: object) -> _Val:  # type: ignore[override]
        # CuTeDSL ``cute.math.isnan`` crashes on ``TensorSSA``; ``x != x`` is
        # IEEE-exact for every floating type.
        vx = self._ensure_float32(_unwrap_val(x))
        return self._bind(f"(({vx.expr}) != ({vx.expr}))", torch.bool, vx.is_tensor)

    def isinf(self, x: object) -> _Val:  # type: ignore[override]
        # CuTeDSL ``cute.math.isinf`` crashes on ``TensorSSA``;
        # ``absf(x) == inf`` is IEEE-exact (False on NaN, True on +-inf).
        vx = self._ensure_float32(_unwrap_val(x))
        return self._bind(
            f"(cute.math.absf({vx.expr}) == float('inf'))", torch.bool, vx.is_tensor
        )

    def sign(self, x: object) -> _Val:  # type: ignore[override]
        vx = _unwrap_val(x)
        if vx.dtype == torch.bool:
            return vx
        if vx.dtype.is_floating_point:
            vf = self._ensure_float32(vx)
            if not vf.is_tensor:
                raise _UnsupportedPointwiseOp("scalar-only sign not supported")
            self.uses_tensor_only_ops = True
            return self._bind(
                f"((({vf.expr}) > 0.0).to(cutlass.Float32) - "
                f"(({vf.expr}) < 0.0).to(cutlass.Float32))",
                torch.float32,
                True,
            )
        if vx.dtype in _SIGNED_INT_DTYPES:
            if not vx.is_tensor:
                raise _UnsupportedPointwiseOp("scalar-only int sign not supported")
            self.uses_tensor_only_ops = True
            z = _format_const(0, vx.dtype)
            t = _TENSORSSA_DTYPE_STR[vx.dtype]
            return self._bind(
                f"((({vx.expr}) > {z}).to({t}) - (({vx.expr}) < {z}).to({t}))",
                vx.dtype,
                True,
            )
        raise _UnsupportedPointwiseOp(f"unsupported sign dtype {vx.dtype}")

    def pow(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va = self._as_tensor(self._ensure_float32(_unwrap_val(a)), torch.float32)
        vb = self._as_tensor(self._ensure_float32(_unwrap_val(b)), torch.float32)
        self.transcendental_count += 1
        suffix = ", fastmath=True" if self._fast_math else ""
        return self._bind(
            f"cute.math.pow({va.expr}, {vb.expr}{suffix})", torch.float32, True
        )

    def atan2(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va = self._as_tensor(self._ensure_float32(_unwrap_val(a)), torch.float32)
        vb = self._as_tensor(self._ensure_float32(_unwrap_val(b)), torch.float32)
        self.transcendental_count += 1
        suffix = ", fastmath=True" if self._fast_math else ""
        return self._bind(
            f"cute.math.atan2({va.expr}, {vb.expr}{suffix})", torch.float32, True
        )

    def copysign(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va = self._as_tensor(self._ensure_float32(_unwrap_val(a)), torch.float32)
        vb = self._as_tensor(self._ensure_float32(_unwrap_val(b)), torch.float32)
        result_val = self._node.meta.get("val")
        result_dt = result_val.dtype if isinstance(result_val, torch.Tensor) else None
        if result_dt in _LOW_PRECISION_FLOAT_DTYPES:
            return self._bind(
                f"cute.math.copysign({va.expr}, {vb.expr})", torch.float32, True
            )
        # Match ``helion._compiler.cute.copysign`` on FP32 NaN sign bits.
        # ``TensorSSA.bitcast`` flattens nested shapes (e.g. ``(1, 32) -> (32,)``),
        # so re-wrap with ``va.shape`` to preserve the fragment's CuTe profile.
        self.uses_tensor_only_ops = True
        mag_bits = self._bind(
            f"({va.expr}.bitcast(cutlass.Int32) & cutlass.Int32(0x7FFFFFFF))",
            torch.int32,
            True,
        )
        sign_bits = self._bind(
            f"({vb.expr}.bitcast(cutlass.Int32) & cutlass.Int32(-2147483648))",
            torch.int32,
            True,
        )
        return self._bind(
            f"cute.TensorSSA(({mag_bits.expr} | {sign_bits.expr}).bitcast(cutlass.Float32), {va.expr}.shape, cutlass.Float32)",
            torch.float32,
            True,
        )

    def fma(self, a: object, b: object, c: object) -> _Val:  # type: ignore[override]
        va = self._ensure_float32(_unwrap_val(a))
        vb = self._ensure_float32(_unwrap_val(b))
        vc = self._ensure_float32(_unwrap_val(c))
        if not (va.is_tensor or vb.is_tensor or vc.is_tensor):
            return self._bind(
                f"cute.math.fma({self._scalar_f32_expr(va)}, "
                f"{self._scalar_f32_expr(vb)}, {self._scalar_f32_expr(vc)})",
                torch.float32,
                False,
            )
        ta = self._as_tensor(va, torch.float32)
        tb = self._as_tensor(vb, torch.float32)
        tc = self._as_tensor(vc, torch.float32)
        return self._bind(
            f"cute.math.fma({ta.expr}, {tb.expr}, {tc.expr})", torch.float32, True
        )

    def _extremum(self, a: object, b: object, *, is_max: bool) -> _Val:
        va, vb, dt = self._coerce_arithmetic_pair(_unwrap_val(a), _unwrap_val(b))
        cmp_op = ">" if is_max else "<"
        if not (va.is_tensor or vb.is_tensor):
            if dt.is_floating_point:
                op = "fmax" if is_max else "fmin"
                return self._bind(
                    f"cute.arch.{op}({self._scalar_f32_expr(va)}, "
                    f"{self._scalar_f32_expr(vb)}, nan=True)",
                    torch.float32,
                    False,
                )
            if dt == torch.bool:
                op = "|" if is_max else "&"
                return self._bind(f"(({va.expr}) {op} ({vb.expr}))", torch.bool, False)
            if dt in (torch.int16, torch.int32):
                raise _UnsupportedPointwiseOp(
                    f"signed {dt} extrema declined (ptxas-signed-extrema-chains)"
                )
            dt_str = _TENSORSSA_DTYPE_STR[dt]
            return self._bind(
                f"{dt_str}(cutlass.select_(({va.expr}) {cmp_op} ({vb.expr}), "
                f"{va.expr}, {vb.expr}))",
                dt,
                False,
            )
        if not dt.is_floating_point:
            if dt == torch.bool:
                # CuTe ``Boolean`` is signed 1-bit (True == -1), so ordered
                # ``cmpi`` inverts ``True > False``; use logical OR / AND.
                op = "|" if is_max else "&"
                return self._bind(f"(({va.expr}) {op} ({vb.expr}))", torch.bool, True)
            if dt in (torch.int16, torch.int32):
                # CUDA 13.3 ptxas loses an operand's negation when fusing signed
                # Int16/Int32 compare-and-select extrema chains (KNOWN_GAPS.md:
                # ptxas-signed-extrema-chains); decline so those graphs keep the
                # ordinary CuTe lowering's unsigned-keyed chain workaround.
                raise _UnsupportedPointwiseOp(
                    f"signed {dt} extrema declined (ptxas-signed-extrema-chains)"
                )
            va_t = self._as_tensor(va, dt)
            vb_t = self._as_tensor(vb, dt)
            return self._bind(
                f"cute.where(({va_t.expr}) {cmp_op} ({vb_t.expr}), {va_t.expr}, {vb_t.expr})",
                dt,
                True,
            )
        # Single-where fast path when one side is a finite non-NaN constant
        # without signed-zero tie ambiguity (e.g. ``clamp_min`` / ``clamp_max``).
        for tensor_side, const_side in ((va, vb), (vb, va)):
            if (
                tensor_side.is_tensor
                and const_side.const is not None
                and not isinstance(const_side.const, bool)
            ):
                cval = float(const_side.const)
                if math.isfinite(cval):
                    # ``tensor < c`` (for max) or ``tensor > c`` (for min) is
                    # False for NaN so NaN propagates in one select.  Keep the
                    # double-where when signed zero ties matter (+0.0 for max,
                    # -0.0 for min).
                    if is_max and not (cval == 0.0 and not _is_negative_zero(cval)):
                        return self._bind(
                            f"cute.where(({tensor_side.expr}) < {const_side.expr}, "
                            f"{const_side.expr}, {tensor_side.expr})",
                            torch.float32,
                            True,
                        )
                    if not is_max and not _is_negative_zero(cval):
                        return self._bind(
                            f"cute.where(({tensor_side.expr}) > {const_side.expr}, "
                            f"{const_side.expr}, {tensor_side.expr})",
                            torch.float32,
                            True,
                        )
                    return self._bind(
                        f"cute.where(({tensor_side.expr}) != ({tensor_side.expr}), "
                        f"{tensor_side.expr}, cute.where(({tensor_side.expr}) {cmp_op} "
                        f"{const_side.expr}, {tensor_side.expr}, {const_side.expr}))",
                        torch.float32,
                        True,
                    )
        # General two-operand NaN-propagating extremum.  Promote any non-constant
        # scalar operand (e.g. rank-0 ``s[()]``) to TensorSSA so every
        # ``cute.where`` condition has a ``.shape``.
        va_t = self._as_tensor(va, torch.float32)
        vb_t = self._as_tensor(vb, torch.float32)
        inner = self._bind(
            f"cute.where(({va_t.expr}) {cmp_op} ({vb_t.expr}), {va_t.expr}, {vb_t.expr})",
            torch.float32,
            True,
        )
        check_b = self._bind(
            f"cute.where(({vb_t.expr}) != ({vb_t.expr}), {vb_t.expr}, {inner.expr})",
            torch.float32,
            True,
        )
        return self._bind(
            f"cute.where(({va_t.expr}) != ({va_t.expr}), {va_t.expr}, {check_b.expr})",
            torch.float32,
            True,
        )

    def maximum(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._extremum(a, b, is_max=True)

    def minimum(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._extremum(a, b, is_max=False)

    def where(self, condition: object, a: object, b: object) -> _Val:  # type: ignore[override]
        vc = _unwrap_val(condition)
        va, vb, dt = self._coerce_arithmetic_pair(_unwrap_val(a), _unwrap_val(b))
        if not (vc.is_tensor or va.is_tensor or vb.is_tensor):
            vc_s = self._to_dtype_val(vc, torch.bool)
            dt_str = _TENSORSSA_DTYPE_STR[dt]
            return self._bind(
                f"{dt_str}(cutlass.select_({vc_s.expr}, {va.expr}, {vb.expr}))",
                dt,
                False,
            )
        vc_t = self._as_tensor(vc, torch.bool)
        if not va.is_tensor and not vb.is_tensor:
            va = self._as_tensor(va, dt)
        return self._bind(f"cute.where({vc_t.expr}, {va.expr}, {vb.expr})", dt, True)

    def _compare(self, a: object, b: object, op: str) -> _Val:
        operands = _unwrap_val(a), _unwrap_val(b)
        if any(v.dtype == torch.int64 and v.const is None for v in operands):
            exprs = []
            for v in operands:
                if v.dtype == torch.int64:
                    exprs.append(v.expr)
                elif isinstance(v.const, int):
                    exprs.append(_format_const(v.const, torch.int64))
                else:
                    raise _UnsupportedPointwiseOp(f"unsupported int64 {op} {v.dtype}")
            return self._bind(
                f"(({exprs[0]}) {op} ({exprs[1]}))",
                torch.bool,
                any(v.is_tensor for v in operands),
            )
        va, vb, dt = self._coerce_arithmetic_pair(
            *(
                _Val(_format_const(v.const, torch.int32), torch.int32, False, v.const)
                if v.dtype == torch.int64
                and isinstance(v.const, int)
                and _wrap_int(v.const, torch.int32) == v.const
                else v
                for v in operands
            )
        )
        is_tensor = va.is_tensor or vb.is_tensor
        if dt == torch.bool and op in ("<", "<=", ">", ">="):
            # CuTe ``Boolean`` is signed 1-bit (True == -1), so ``cmpi``
            # inverts ordered comparisons; use unsigned boolean algebra.
            if op == ">":
                expr = f"(({va.expr}) & (({vb.expr}) == False))"
            elif op == "<":
                expr = f"((({va.expr}) == False) & ({vb.expr}))"
            elif op == ">=":
                expr = f"(({va.expr}) | (({vb.expr}) == False))"
            else:
                expr = f"((({va.expr}) == False) | ({vb.expr}))"
            return self._bind(expr, torch.bool, is_tensor)
        return self._bind(f"(({va.expr}) {op} ({vb.expr}))", torch.bool, is_tensor)

    def eq(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._compare(a, b, "==")

    def ne(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._compare(a, b, "!=")

    def lt(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._compare(a, b, "<")

    def le(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._compare(a, b, "<=")

    def gt(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._compare(a, b, ">")

    def ge(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._compare(a, b, ">=")

    def _logical_bin(self, a: object, b: object, op: str) -> _Val:
        va = self._to_dtype_val(_unwrap_val(a), torch.bool)
        vb = self._to_dtype_val(_unwrap_val(b), torch.bool)
        return self._bind(
            f"(({va.expr}) {op} ({vb.expr}))", torch.bool, va.is_tensor or vb.is_tensor
        )

    def logical_and(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._logical_bin(a, b, "&")

    def logical_or(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._logical_bin(a, b, "|")

    def logical_xor(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._logical_bin(a, b, "^")

    def logical_not(self, a: object) -> _Val:  # type: ignore[override]
        # CuTeDSL ``~bool_tensor_ssa`` hits an internal compiler error;
        # ``cond == False`` is verified on Boolean ``TensorSSA``.
        va = self._to_dtype_val(_unwrap_val(a), torch.bool)
        return self._bind(f"(({va.expr}) == False)", torch.bool, va.is_tensor)

    def _bitwise_bin(self, a: object, b: object, op: str) -> _Val:
        va = _unwrap_val(a)
        vb = _unwrap_val(b)
        if va.dtype == torch.bool and vb.dtype == torch.bool:
            return self._logical_bin(va, vb, op)
        if va.dtype in _INT_DTYPES and vb.dtype in _INT_DTYPES:
            common = torch.promote_types(va.dtype, vb.dtype)
            if common not in _INT_DTYPES:
                raise _UnsupportedPointwiseOp(f"unsupported bitwise dtype {common}")
            va_c = self._to_dtype_val(va, common)
            vb_c = self._to_dtype_val(vb, common)
            return self._bind(
                f"(({va_c.expr}) {op} ({vb_c.expr}))",
                common,
                va_c.is_tensor or vb_c.is_tensor,
            )
        raise _UnsupportedPointwiseOp(
            f"unsupported bitwise pair ({va.dtype}, {vb.dtype})"
        )

    def bitwise_and(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._bitwise_bin(a, b, "&")

    def bitwise_or(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._bitwise_bin(a, b, "|")

    def bitwise_left_shift(self, a: object, b: object) -> _Val:  # type: ignore[override]
        va = _unwrap_val(a)
        vb = _unwrap_val(b)
        if va.dtype not in _INT_DTYPES:
            raise _UnsupportedPointwiseOp(f"unsupported lshift dtype {va.dtype}")
        bitwidth = va.dtype.itemsize * 8
        max_shift = bitwidth - 2 if va.dtype in _SIGNED_INT_DTYPES else bitwidth - 1
        if (
            vb.const is None
            or not isinstance(vb.const, int)
            or isinstance(vb.const, bool)
            or not (0 <= vb.const <= max_shift)
        ):
            raise _UnsupportedPointwiseOp("lshift requires in-range constant shift")
        if va.is_tensor:
            # CuTeDSL ``TensorSSA`` does not implement ``__lshift__``; multiplying
            # by ``1 << k`` is bit-exact mod 2^W for ``0 <= k <= max_shift`` and
            # strength-reduces to ``SHL`` in PTX/SASS.
            scale = _format_const(1 << vb.const, va.dtype)
            return self._bind(f"(({va.expr}) * {scale})", va.dtype, True)
        vb_c = self._to_dtype_val(vb, va.dtype)
        return self._bind(f"(({va.expr}) << ({vb_c.expr}))", va.dtype, False)

    def bitwise_xor(self, a: object, b: object) -> _Val:  # type: ignore[override]
        return self._bitwise_bin(a, b, "^")

    def bitwise_not(self, a: object) -> _Val:  # type: ignore[override]
        va = _unwrap_val(a)
        if va.dtype == torch.bool:
            return self.logical_not(va)
        if va.dtype in _INT_DTYPES:
            # ``TensorSSA`` does not implement ``__invert__`` (falling through to
            # ``ArithValue.__invert__`` returns a raw MLIR value); XOR with
            # all-ones stays a ``TensorSSA`` across every integer width.
            all_ones = _format_const(-1, va.dtype)
            return self._bind(f"(({va.expr}) ^ {all_ones})", va.dtype, va.is_tensor)
        raise _UnsupportedPointwiseOp(f"unsupported bitwise_not dtype {va.dtype}")


def lower_pointwise_to_tensorssa(
    node: torch.fx.Node,
    input_specs: Sequence[PointwiseInputSpec],
    *,
    narrow_bounded_int64: bool = False,
    keep_output_dtype: bool = False,
) -> LoweredPointwiseProgram | None:
    """Attempt to lower an FX node's :class:`PointwiseLowering` to a frozen
    ``cute.TensorSSA`` mini-SSA program, returning ``None`` on any unsupported
    op, dtype, coordinate dependency, or index remapping."""
    if rounds_its_quotient(node):
        return None
    lowering = node.meta.get("lowering")
    if not isinstance(lowering, PointwiseLowering):
        return None
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return None
    result_dtype = val.dtype
    if result_dtype is torch.int64 and (
        narrow_bounded_int64
        # mask == 0 of a boolean mask compares mask.to(torch.int64). Every
        # value of a narrower type fits 32 bits.
        or (
            node.target is torch.ops.prims.convert_element_type.default
            and all(
                spec.actual_dtype == torch.bool or spec.actual_dtype in _INT_DTYPES
                for spec in input_specs
            )
        )
    ):
        result_dtype = torch.int32
    if result_dtype not in _TENSORSSA_DTYPE_STR:
        return None
    if len(input_specs) != len(lowering.input_names):
        return None
    if any(
        spec.fx_dtype not in _OPERAND_DTYPES or spec.actual_dtype not in _OPERAND_DTYPES
        for spec in input_specs
    ):
        return None
    indices = [sympy.Symbol(f"i{n}") for n in range(len(lowering.buffer.data.ranges))]
    input_map: dict[str, tuple[str | None, PointwiseInputSpec]] = {
        spec.name: (
            f"{{arg{spec.operand_index}}}" if spec.operand_index is not None else None,
            spec,
        )
        for spec in input_specs
    }
    fast_math = CompileEnvironment.current().settings.fast_math
    handler = _TensorSSAOpsHandler(
        lowering=lowering,
        node=node,
        indices=indices,
        input_map=input_map,
        fast_math=fast_math,
        narrow_bounded_int64=narrow_bounded_int64,
    )
    try:
        with V.set_graph_handler(FakeGraphLowering()), V.set_ops_handler(handler):
            out = _unwrap_val(lowering.buffer.data.inner_fn(indices))
            if result_dtype in _LOW_PRECISION_FLOAT_DTYPES:
                if out.is_tensor:
                    # Keep 16-bit rounding explicit while returning Float32 for
                    # interoperability with downstream epilogue steps unless the
                    # caller requests the narrowed dtype directly.
                    if out.rounded_dtype != result_dtype:
                        out = (
                            handler._cast_tensor(out, result_dtype)
                            if keep_output_dtype
                            else handler._round_tensor_to(out, result_dtype)
                        )
                    elif keep_output_dtype and out.dtype != result_dtype:
                        out = handler._cast_tensor(out, result_dtype)
                else:
                    rounded = handler._cast_scalar(out, result_dtype)
                    out = (
                        rounded
                        if keep_output_dtype
                        else handler._cast_scalar(rounded, torch.float32)
                    )
            elif result_dtype == torch.float32:
                out = handler._ensure_float32(out)
            else:
                out = handler._to_dtype_val(out, result_dtype)
    except (exc.UnsupportedIndexRemapping, _UnsupportedPointwiseOp):
        return None
    return LoweredPointwiseProgram(
        op_name=_short_op_name(node.target),
        program=tuple(handler.stmts),
        result_expr=out.expr,
        result_dtype=result_dtype,
        actual_dtype=out.dtype,
        is_tensor_ssa=out.is_tensor,
        transcendental_count=handler.transcendental_count,
        uses_tensor_only_ops=handler.uses_tensor_only_ops,
    )


def lower_where_to_tensorssa(
    node: torch.fx.Node,
    input_specs: Sequence[PointwiseInputSpec],
    *,
    narrow_bounded_int64: bool = False,
    skip_narrow_roundtrip: bool = False,
) -> LoweredPointwiseProgram | None:
    """Lower a scalar or ``cute.TensorSSA`` ``aten.where.self`` FX node (which
    Helion registers as an ``AtenLowering`` rather than an Inductor
    ``PointwiseLowering``) onto the same :class:`LoweredPointwiseProgram`
    contract via ``cutlass.select_`` (all-scalar) or ``cute.where`` (when any
    operand is a ``TensorSSA`` fragment)."""
    if (
        node.op != "call_function"
        or node.target is not torch.ops.aten.where.self
        or len(node.args) != 3
        or node.kwargs
        or len(input_specs) != 3
    ):
        return None
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return None
    res_dt = val.dtype
    if res_dt is torch.int64 and narrow_bounded_int64:
        res_dt = torch.int32
    if res_dt not in _TENSORSSA_DTYPE_STR:
        return None
    c_spec, t_spec, f_spec = input_specs
    if c_spec.actual_dtype != torch.bool or res_dt in _FP8_DTYPES:
        return None
    if (
        t_spec.actual_dtype not in _TENSORSSA_DTYPE_STR
        or f_spec.actual_dtype not in _TENSORSSA_DTYPE_STR
        or t_spec.actual_dtype in _FP8_DTYPES
        or f_spec.actual_dtype in _FP8_DTYPES
    ):
        return None
    act_dt = torch.float32 if res_dt in _LOW_PRECISION_FLOAT_DTYPES else res_dt
    dt_name = _TENSORSSA_DTYPE_STR[act_dt]
    any_tensor = c_spec.is_tensor or t_spec.is_tensor or f_spec.is_tensor
    stmts: list[tuple[str, str]] = []

    def _arg_expr(spec: PointwiseInputSpec, target_dt: torch.dtype) -> str:
        t_name = _TENSORSSA_DTYPE_STR[target_dt]
        if spec.constant_value is not None:
            return f"{t_name}({_format_const(spec.constant_value, target_dt)})"
        assert spec.operand_index is not None
        raw = f"{{arg{spec.operand_index}}}"
        if spec.actual_dtype == target_dt:
            return raw
        if target_dt in (torch.uint8, torch.int8, torch.int16) and (
            spec.actual_dtype.is_floating_point
        ):
            return narrow_integer_cast(raw, target_dt, tensor=spec.is_tensor)
        if spec.is_tensor:
            return f"({raw}).to({t_name})"
        return f"{t_name}({raw})"

    c_expr = _arg_expr(c_spec, torch.bool)
    t_expr = _arg_expr(t_spec, act_dt)
    f_expr = _arg_expr(f_spec, act_dt)
    both_already_res_dt = (
        res_dt in _LOW_PRECISION_FLOAT_DTYPES
        and t_spec.fx_dtype == res_dt
        and f_spec.fx_dtype == res_dt
    )
    need_narrow_roundtrip = (
        res_dt in _LOW_PRECISION_FLOAT_DTYPES
        and not skip_narrow_roundtrip
        and not both_already_res_dt
    )
    if not any_tensor:
        stmts.append(
            ("_t0", f"{dt_name}(cutlass.select_({c_expr}, {t_expr}, {f_expr}))")
        )
        if need_narrow_roundtrip:
            res_name = _TENSORSSA_DTYPE_STR[res_dt]
            stmts.append(("_t1", f"cutlass.Float32({res_name}({{_t0}}))"))
            res_expr = "{_t1}"
        else:
            res_expr = "{_t0}"
        return LoweredPointwiseProgram(
            op_name="where",
            program=tuple(stmts),
            result_expr=res_expr,
            result_dtype=res_dt,
            actual_dtype=act_dt,
            is_tensor_ssa=False,
            transcendental_count=0,
            uses_tensor_only_ops=False,
        )

    ref_spec = c_spec if c_spec.is_tensor else (t_spec if t_spec.is_tensor else f_spec)
    assert ref_spec.operand_index is not None
    ref = f"{{arg{ref_spec.operand_index}}}"
    if not c_spec.is_tensor:
        stmts.append(("_tc", f"cute.full({ref}.shape, {c_expr}, cutlass.Boolean)"))
        c_expr = "{_tc}"
    if not t_spec.is_tensor and not f_spec.is_tensor:
        stmts.append(("_tt", f"cute.full({ref}.shape, {t_expr}, {dt_name})"))
        t_expr = "{_tt}"
    stmts.append(("_t0", f"cute.where({c_expr}, {t_expr}, {f_expr})"))
    if need_narrow_roundtrip:
        res_name = _TENSORSSA_DTYPE_STR[res_dt]
        stmts.append(("_t1", f"({{_t0}}).to({res_name}).to(cutlass.Float32)"))
        res_expr = "{_t1}"
    else:
        res_expr = "{_t0}"
    return LoweredPointwiseProgram(
        op_name="where",
        program=tuple(stmts),
        result_expr=res_expr,
        result_dtype=res_dt,
        actual_dtype=act_dt,
        is_tensor_ssa=True,
        transcendental_count=0,
        uses_tensor_only_ops=True,
    )


def emit_pointwise_program(
    prog: LoweredPointwiseProgram,
    arg_vars: Sequence[str],
    new_var: Callable[[str], str],
    lines: list[str],
    *,
    indent: str = "",
    prefix: str = "tcgen05_pw",
) -> str:
    """Render a frozen :class:`LoweredPointwiseProgram` into ``lines`` and
    return the bound SSA variable holding its result."""
    env: dict[str, str] = {f"arg{i}": v for i, v in enumerate(arg_vars)}
    for tmp_name, tmpl in prog.program:
        v = new_var(prefix)
        lines.append(f"{indent}{v} = {tmpl.format(**env)}")
        env[tmp_name] = v
    res = prog.result_expr.format(**env)
    if res in env.values():
        return res
    out_v = new_var(prefix)
    lines.append(f"{indent}{out_v} = {res}")
    return out_v


# Transparent shape/broadcast view ops whose FX output shares the exact element
# values of ``node.args[0]`` inside register-level epilogue lowering.
_TRANSPARENT_VIEW_TARGETS = frozenset(
    {
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.expand.default,
    }
)


def transparent_source(node: torch.fx.Node) -> torch.fx.Node | None:
    """The value ``node`` hands on unchanged, for a view, a mask or a copy.

    ``scale.reshape([tile_y, 1])`` names the tile's extent in its shape. Only
    ``scale`` is an operand.
    """
    if (
        node.op == "call_function"
        and (
            node.target in _TRANSPARENT_VIEW_TARGETS
            or node.target is _tracing_ops._mask_to
            or node.target is _tracing_ops._new_var
            or _is_transparent_broadcast_subscript(node)
        )
        and node.args
        and isinstance(node.args[0], torch.fx.Node)
    ):
        return node.args[0]
    return None


def is_constant_fill(node: torch.fx.Node) -> bool:
    """A tensor filled with one Python number, e.g. ``hl.full([], -1.0)``."""
    if node.target is torch.ops.aten.scalar_tensor.default:
        return len(node.args) == 1 and isinstance(node.args[0], (int, float, bool))
    return (
        node.target
        in (
            torch.ops.aten.full.default,
            torch.ops.aten.full_like.default,
            creation_ops.full,
        )
        and len(node.args) >= 2
        and isinstance(node.args[1], (int, float, bool))
        and (node.target is not creation_ops.full or bool(node.args[0] == []))
    )


def _round_materialized_const(value: float | bool, dtype: torch.dtype) -> float | bool:
    """Round a scalar constant materialized into a low-precision tensor
    (``scalar_tensor`` / ``full`` / ``full_like``) to its exact storage dtype."""
    if dtype == torch.bool:
        return bool(value)
    if dtype in _LOW_PRECISION_FLOAT_DTYPES or dtype in _FP8_DTYPES:
        return float(torch.tensor(float(value), dtype=dtype, device="cpu").item())
    return value


@dataclasses.dataclass(frozen=True)
class FxDagStep:
    """One lowered node in a :class:`LoweredFxDag`."""

    node: torch.fx.Node
    input_nodes: tuple[torch.fx.Node, ...]
    program: LoweredPointwiseProgram | None
    const_literal: str | None = None
    const_dtype: torch.dtype | None = None


@dataclasses.dataclass(frozen=True)
class LoweredFxDag:
    """Unified, FX-node-deduplicated pointwise DAG lowered directly onto
    :class:`LoweredPointwiseProgram` with zero parallel expression AST."""

    steps: tuple[FxDagStep, ...]
    aliases: dict[torch.fx.Node, torch.fx.Node]
    output_specs: dict[torch.fx.Node, PointwiseInputSpec]
    transcendental_count: int
    input_specs: dict[torch.fx.Node, PointwiseInputSpec]


_SILU_EXACT_TEMPLATE = "_cute_silu_exact_f32x2({x})"
_SILU_EXACT_DIV_TEMPLATE = "_cute_silu_exact_f32x2({x}, exact_div=True)"
_SILU_FAST_TEMPLATE = "_cute_silu_exact_f32x2({x}, fastmath=True)"
_SILU_NO_FMA_TEMPLATE = "(({x}) / (1.0 + cute.math.exp(-({x}))))"


def silu_div_step_template(
    *,
    fast_math: bool,
    exact_division: bool,
    fp_contraction: bool = True,
) -> str:
    """Return the CuTe template for explicit-division SiLU ``x / (1 + exp(-x))``.

    Shared by ``cute_epilogue._silu_step`` and ``lower_fx_dag_to_tensorssa``.
    - Without ``fast_math`` and with ``fp_contraction=True``: packed
      ``_exp_f32x2_parts_ptx`` plus conditional ``d > 2**126`` scaling and
      ``rcp.approx.ftz`` matching ``div.full.f32`` bit for bit (or ``x / d``
      under ``exact_div=True`` for ``Settings.cute_exact_division`` /
      ``div.rn.f32``).
    - Without ``fast_math`` and with ``fp_contraction=False``: emit plain
      separate ops so ``-fma=0`` is honored (non-fast ``_cute_silu_exact_f32x2``
      contains an explicit ``fma_packed_f32x2``).
    - Under ``fast_math=True``: ``div.approx.ftz``, the product with
      ``rcp.approx.ftz`` of the ``ex2.approx.ftz`` denominator.
    """
    if fast_math:
        return _SILU_FAST_TEMPLATE
    if not fp_contraction:
        return _SILU_NO_FMA_TEMPLATE
    if exact_division:
        return _SILU_EXACT_DIV_TEMPLATE
    return _SILU_EXACT_TEMPLATE


def _is_literal_one(arg: object) -> bool:
    if isinstance(arg, (int, float)) and not isinstance(arg, bool):
        return float(arg) == 1.0
    if (
        isinstance(arg, torch.fx.Node)
        and arg.op == "call_function"
        and arg.target is torch.ops.aten.scalar_tensor.default
        and not arg.kwargs
        and arg.args
        and isinstance(arg.args[0], (int, float))
        and not isinstance(arg.args[0], bool)
    ):
        return float(arg.args[0]) == 1.0
    return False


def match_silu_div_node(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, frozenset[torch.fx.Node]] | None:
    """Match an fp32 explicit-division SiLU FX subgraph ``x / (1 + exp(-x))``."""
    if (
        node.op != "call_function"
        or node.target is not torch.ops.aten.div.Tensor
        or len(node.args) != 2
        or node.kwargs
    ):
        return None
    out_val = node.meta.get("val")
    a0, a1 = node.args
    if not (
        isinstance(out_val, torch.Tensor)
        and out_val.dtype is torch.float32
        and isinstance(a0, torch.fx.Node)
        and isinstance(a1, torch.fx.Node)
        and a1.op == "call_function"
        and a1.target is torch.ops.aten.add.Tensor
        and len(a1.args) == 2
        and not a1.kwargs
    ):
        return None
    exp_node: torch.fx.Node | None = None
    one_node: torch.fx.Node | None = None
    for cand_one, cand_exp in ((a1.args[1], a1.args[0]), (a1.args[0], a1.args[1])):
        if _is_literal_one(cand_one) and isinstance(cand_exp, torch.fx.Node):
            exp_node = cand_exp
            one_node = cand_one if isinstance(cand_one, torch.fx.Node) else None
            break
    if (
        exp_node is None
        or exp_node.op != "call_function"
        or exp_node.target is not torch.ops.aten.exp.default
        or len(exp_node.args) != 1
        or exp_node.kwargs
        or not isinstance(exp_node.args[0], torch.fx.Node)
    ):
        return None
    neg_node = exp_node.args[0]
    if (
        neg_node.op != "call_function"
        or neg_node.target is not torch.ops.aten.neg.default
        or len(neg_node.args) != 1
        or neg_node.kwargs
        or neg_node.args[0] is not a0
    ):
        return None
    x_val = a0.meta.get("val")
    if not isinstance(x_val, torch.Tensor) or x_val.dtype is not torch.float32:
        return None
    internal = {a1, exp_node, neg_node}
    if one_node is not None:
        internal.add(one_node)
    return a0, frozenset(internal)


def _lower_unary_fp32_template(
    op_name: str,
    template: str,
    src_spec: PointwiseInputSpec,
    *,
    out_dtype: torch.dtype = torch.float32,
) -> LoweredPointwiseProgram:
    x_expr = (
        "{arg0}"
        if src_spec.actual_dtype == torch.float32
        else "{arg0}.to(cutlass.Float32)"
    )
    res_expr = template.format(x=x_expr, inner=x_expr)
    if out_dtype in (torch.float16, torch.bfloat16):
        cutlass_dt = (
            "cutlass.Float16" if out_dtype is torch.float16 else "cutlass.BFloat16"
        )
        # Preserve eager 16-bit rounding (``to_dtype`` widens back to fp32 for
        # downstream TensorSSA math, matching ``lower_pointwise_to_tensorssa``).
        res_expr = f"(({res_expr}).to({cutlass_dt})).to(cutlass.Float32)"
    return LoweredPointwiseProgram(
        op_name=op_name,
        program=(),
        result_expr=res_expr,
        result_dtype=out_dtype,
        actual_dtype=torch.float32,
        is_tensor_ssa=True,
        transcendental_count=1,
        uses_tensor_only_ops=True,
    )


def _is_transparent_broadcast_subscript(node: torch.fx.Node) -> bool:
    """True for ``view_ops.subscript`` (or ``memory_ops.load`` on a non-host
    register tensor, such as ``tile_n.index[None, :]``) that only inserts
    broadcast unit axes (``None`` / ``slice(None)``)."""
    if node.target is view_ops.subscript:
        if len(node.args) < 2:
            return False
    elif node.target is memory_ops.load:
        if (
            len(node.args) < 2
            or (len(node.args) >= 3 and node.args[2] is not None)
            or node.kwargs.get("extra_mask") is not None
            or not isinstance(node.args[0], torch.fx.Node)
            or node.args[0].target is _tracing_ops._host_tensor
        ):
            return False
    else:
        return False
    idx = node.args[1]
    if not isinstance(idx, (list, tuple)):
        return False
    return all(
        e is None
        or (
            isinstance(e, slice)
            and e.start is None
            and e.stop is None
            and e.step is None
        )
        for e in idx
    )


def _make_unary_f32_helper_program(
    node: torch.fx.Node,
    arg_spec: PointwiseInputSpec,
    call_template: str,
    *,
    transcendental_count: int = 1,
) -> LoweredPointwiseProgram | None:
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or val.dtype not in _FLOAT_COMPUTE_DTYPES:
        return None
    src_expr = "{arg0}"
    if arg_spec.actual_dtype != torch.float32:
        src_expr = (
            f"{src_expr}.to(cutlass.Float32)"
            if arg_spec.is_tensor
            else f"cutlass.Float32({src_expr})"
        )
    expr = call_template.format(x=src_expr)
    if val.dtype in _LOW_PRECISION_FLOAT_DTYPES:
        round_dt = _TENSORSSA_DTYPE_STR[val.dtype]
        round_expr = (
            f"{{v0}}.to({round_dt}).to(cutlass.Float32)"
            if arg_spec.is_tensor
            else f"cutlass.Float32({round_dt}({{v0}}))"
        )
        program: tuple[tuple[str, str], ...] = (("v0", expr), ("v1", round_expr))
        result_expr = "{v1}"
    else:
        program = (("v0", expr),)
        result_expr = "{v0}"
    return LoweredPointwiseProgram(
        op_name=node.name,
        program=program,
        result_expr=result_expr,
        result_dtype=val.dtype,
        actual_dtype=torch.float32,
        is_tensor_ssa=arg_spec.is_tensor,
        transcendental_count=transcendental_count,
        uses_tensor_only_ops=arg_spec.is_tensor,
    )


def lower_fx_dag_to_tensorssa(
    roots: Sequence[torch.fx.Node],
    leaf_specs: dict[torch.fx.Node, PointwiseInputSpec],
    *,
    narrow_bounded_int64: bool = False,
    narrow_int64_nodes: frozenset[torch.fx.Node] = frozenset(),
    node_aliases: Mapping[torch.fx.Node, torch.fx.Node] | None = None,
    keep_root_output_dtype: bool = False,
    packed_math: bool = False,
    elide_root_narrow_roundtrip: bool = False,
) -> LoweredFxDag | None:
    """Lower a multi-root FX pointwise subgraph directly onto
    :class:`LoweredPointwiseProgram` steps using topological FX-node CSE.

    ``leaf_specs`` supplies the pre-bound inputs (accumulator or operand
    fragment, auxiliary tensor loads, reduction scalars, runtime scalars,
    tile indices). Every reachable non-leaf FX node must be a transparent
    view/broadcast wrapper, a 0-D constant (``scalar_tensor`` / ``full`` /
    ``full_like``), ``aten.where.self``, a Helion GELU API helper
    (``_gelu_erf`` / ``_gelu_tanh_approx``), or a ``PointwiseLowering`` node.
    When ``packed_math=True``, ``TensorSSA`` ``erf``/``exp``/``tanh`` and
    Inductor's ``F.silu`` decomposition lower onto packed ``f32x2`` helpers.
    """
    env = CompileEnvironment.current()
    fast_math = env.settings.fast_math
    specs: dict[torch.fx.Node, PointwiseInputSpec] = dict(leaf_specs)
    aliases: dict[torch.fx.Node, torch.fx.Node] = {}
    root_set = set(roots)
    steps: list[FxDagStep] = []
    transcendentals = 0
    visiting: set[torch.fx.Node] = set()

    def _visit(node: torch.fx.Node) -> PointwiseInputSpec | None:
        nonlocal transcendentals
        if node in specs:
            return specs[node]
        if node_aliases is not None and node in node_aliases:
            aliased = node_aliases[node]
            aliased_spec = _visit(aliased)
            if aliased_spec is None:
                return None
            aliases[node] = aliases.get(aliased, aliased)
            specs[node] = aliased_spec
            return aliased_spec
        if node in visiting or node.op != "call_function":
            return None
        # Views below pass their input through and keep one value per row or
        # per column. With 128 x 128 tiles,
        #   acc - torch.sum(acc, 1)[None, :]
        # subtracts the sum of row c from column c. This would subtract row
        # r's own sum from every column, as for [:, None]. Facts recorded
        # at bind come from outside the host function; codegen asks again.
        if HostFunction.has_current() and node_may_rebind_block_ids(env, node):
            return None
        visiting.add(node)
        try:
            tgt = node.target
            node_narrow = narrow_bounded_int64 or (node in narrow_int64_nodes)
            if (src := transparent_source(node)) is not None:
                src_spec = _visit(src)
                if src_spec is None:
                    return None
                aliases[node] = aliases.get(src, src)
                specs[node] = src_spec
                return src_spec

            # Compile-time constant SymInt/SymFloat from ``_get_symnode``.
            if tgt is _tracing_ops._get_symnode:
                sval = node.meta.get("val")
                if isinstance(sval, (int, torch.SymInt)) and not isinstance(sval, bool):
                    sexpr = (
                        _symint_expr(sval) if isinstance(sval, torch.SymInt) else None
                    )
                    ival: int | None = None
                    if isinstance(sval, int):
                        ival = sval
                    elif sexpr is not None and sexpr.is_Integer:
                        ival = int(sexpr)
                    if ival is not None and -(1 << 31) <= ival < (1 << 31):
                        lit = _format_const(ival, torch.int32)
                        steps.append(FxDagStep(node, (), None, lit, torch.int32))
                        out_spec = PointwiseInputSpec(
                            name=node.name,
                            fx_dtype=torch.int32,
                            actual_dtype=torch.int32,
                            is_tensor=False,
                            operand_index=None,
                            constant_value=ival,
                        )
                        specs[node] = out_spec
                        return out_spec
                if isinstance(sval, (float, torch.SymFloat)):
                    fval: float | None = None
                    if isinstance(sval, float):
                        fval = sval
                    else:
                        fexpr = sval.node.expr
                        if isinstance(fexpr, sympy.Number):
                            fval = float(fexpr)
                    if fval is not None:
                        lit = _format_const(fval, torch.float32)
                        steps.append(FxDagStep(node, (), None, lit, torch.float32))
                        out_spec = PointwiseInputSpec(
                            name=node.name,
                            fx_dtype=torch.float32,
                            actual_dtype=torch.float32,
                            is_tensor=False,
                            operand_index=None,
                            constant_value=fval,
                        )
                        specs[node] = out_spec
                        return out_spec
                return None

            # Materialized scalar constants (0-D ``scalar_tensor`` or ``full`` /
            # ``full_like`` of any shape with a Python scalar fill value):
            # Round to the declared dtype before widening. For example,
            # torch.maximum(x, hl.full([], 1.00390625, dtype=torch.bfloat16))
            # must compare x with 1.0 even if x is FP32.
            if is_constant_fill(node):
                val = node.meta.get("val")
                if not isinstance(val, torch.Tensor):
                    return None
                c_dt = (
                    torch.int32
                    if (val.dtype is torch.int64 and node_narrow)
                    else val.dtype
                )
                if not is_tensorssa_dtype(c_dt):
                    return None
                if tgt is torch.ops.aten.scalar_tensor.default:
                    raw_c = node.args[0]
                elif len(node.args) >= 2:
                    raw_c = node.args[1]
                else:
                    return None
                assert isinstance(raw_c, (int, float, bool))
                if (
                    val.dtype is torch.int64
                    and node_narrow
                    and (not isinstance(raw_c, int) or abs(raw_c) > 32767)
                ):
                    return None
                cval = _round_materialized_const(raw_c, c_dt)
                act_dt = torch.float32 if c_dt in _LOW_PRECISION_FLOAT_DTYPES else c_dt
                lit = _format_const(cval, act_dt)
                steps.append(FxDagStep(node, (), None, lit, act_dt))
                out_spec = PointwiseInputSpec(
                    name=node.name,
                    fx_dtype=c_dt,
                    actual_dtype=act_dt,
                    is_tensor=False,
                    operand_index=None,
                    constant_value=cval,
                )
                specs[node] = out_spec
                return out_spec

            # Lower ``_gelu_erf`` / ``_gelu_tanh_approx`` APIFuncLowering ops:
            # packed_math uses packed f32x2 prologue helpers; epilogues keep
            # cute_epilogue's exact / fast-math templates.
            if (
                not packed_math
                and tgt in (_gelu_erf, _gelu_tanh_approx)
                and len(node.args) >= 1
                and not node.kwargs
                and isinstance(node.args[0], torch.fx.Node)
            ):
                arg0 = node.args[0]
                arg_spec = _visit(arg0)
                if arg_spec is None or not arg_spec.fx_dtype.is_floating_point:
                    return None
                node_val = node.meta.get("val")
                res_dt = (
                    node_val.dtype
                    if isinstance(node_val, torch.Tensor)
                    and node_val.dtype.is_floating_point
                    else torch.float32
                )
                if not is_tensorssa_dtype(res_dt):
                    return None
                tmpl = (
                    gelu_erf_cute_template()
                    if tgt is _gelu_erf
                    else gelu_tanh_cute_template()
                )
                expr_s = tmpl.format(inner="{arg0}")
                if res_dt in _LOW_PRECISION_FLOAT_DTYPES:
                    dt_s = _TENSORSSA_DTYPE_STR[res_dt]
                    expr_s = (
                        f"(({expr_s}).to({dt_s})).to(cutlass.Float32)"
                        if arg_spec.is_tensor
                        else f"cutlass.Float32({dt_s}({expr_s}))"
                    )
                g_prog = LoweredPointwiseProgram(
                    op_name="gelu_erf" if tgt is _gelu_erf else "gelu_tanh_approx",
                    program=(),
                    result_expr=expr_s,
                    result_dtype=res_dt,
                    actual_dtype=torch.float32,
                    is_tensor_ssa=arg_spec.is_tensor,
                    transcendental_count=1,
                    uses_tensor_only_ops=arg_spec.is_tensor,
                )
                steps.append(FxDagStep(node, (arg0,), g_prog, None, torch.float32))
                transcendentals += 1
                out_spec = PointwiseInputSpec(
                    name=node.name,
                    fx_dtype=res_dt,
                    actual_dtype=torch.float32,
                    is_tensor=arg_spec.is_tensor,
                    operand_index=0,
                )
                specs[node] = out_spec
                return out_spec
            # Lower ``aten.where.self`` directly (scalar or TensorSSA).
            if (
                tgt is torch.ops.aten.where.self
                and len(node.args) == 3
                and not node.kwargs
            ):
                w_val = node.meta.get("val")
                w_res_dt = w_val.dtype if isinstance(w_val, torch.Tensor) else None
                elide_narrow = (
                    elide_root_narrow_roundtrip
                    and node in roots
                    and w_res_dt in _LOW_PRECISION_FLOAT_DTYPES
                )
                in_nodes: list[torch.fx.Node] = []
                w_specs: list[PointwiseInputSpec] = []
                for idx, a in enumerate(node.args):
                    if isinstance(a, torch.fx.Node):
                        # When a root ``where`` outputs ``bf16``/``fp16`` and the
                        # caller rounds the root once to ``w_res_dt``, an input
                        # ``convert_element_type(x_f32, w_res_dt)`` would round
                        # ``f32 -> bf16 -> f32 -> bf16``; bypassing it keeps
                        # bitwise-identical rounding (``bf16(bf16(x)) == bf16(x)``).
                        if (
                            elide_narrow
                            and idx in (1, 2)
                            and a.op == "call_function"
                            and a.target is torch.ops.prims.convert_element_type.default
                            and len(a.args) == 2
                            and a.args[1] is w_res_dt
                            and isinstance(a.args[0], torch.fx.Node)
                            and isinstance(a.args[0].meta.get("val"), torch.Tensor)
                            and a.args[0].meta["val"].dtype is torch.float32
                        ):
                            a = a.args[0]
                        cs = _visit(a)
                        if cs is None:
                            return None
                        if cs.constant_value is not None and not cs.is_tensor:
                            w_specs.append(
                                PointwiseInputSpec(
                                    name=f"a{idx}",
                                    fx_dtype=cs.fx_dtype,
                                    actual_dtype=cs.actual_dtype,
                                    is_tensor=False,
                                    operand_index=None,
                                    constant_value=cs.constant_value,
                                )
                            )
                        else:
                            w_specs.append(
                                PointwiseInputSpec(
                                    name=f"a{idx}",
                                    fx_dtype=cs.fx_dtype,
                                    actual_dtype=cs.actual_dtype,
                                    is_tensor=cs.is_tensor,
                                    operand_index=len(in_nodes),
                                )
                            )
                            in_nodes.append(aliases.get(a, a))
                    elif isinstance(a, (int, float, bool)):
                        cdt = (
                            torch.bool
                            if isinstance(a, bool)
                            else (torch.int32 if type(a) is int else torch.float32)
                        )
                        w_specs.append(
                            PointwiseInputSpec(
                                name=f"a{idx}",
                                fx_dtype=cdt,
                                actual_dtype=cdt,
                                is_tensor=False,
                                operand_index=None,
                                constant_value=a,
                            )
                        )
                    else:
                        return None
                prog = lower_where_to_tensorssa(
                    node,
                    w_specs,
                    narrow_bounded_int64=node_narrow,
                    skip_narrow_roundtrip=elide_narrow,
                )
                if prog is None:
                    return None
                transcendentals += prog.transcendental_count
                steps.append(FxDagStep(node, tuple(in_nodes), prog))
                out_spec = PointwiseInputSpec(
                    name=node.name,
                    fx_dtype=prog.result_dtype,
                    actual_dtype=prog.actual_dtype,
                    is_tensor=prog.is_tensor_ssa,
                    operand_index=None,
                )
                specs[node] = out_spec
                return out_spec

            # Packed SiLU ``x / (1 + exp(-x))``: lower directly via the shared
            # op-major packed PTX/TensorSSA template. Scalar inputs fall
            # through to the generic ``PointwiseLowering`` path below.
            silu_match = match_silu_div_node(node)
            if silu_match is not None:
                x_node, _internal = silu_match
                x_spec = _visit(x_node)
                if x_spec is not None and x_spec.is_tensor:
                    settings = CompileEnvironment.current().settings
                    tmpl = silu_div_step_template(
                        fast_math=settings.fast_math,
                        exact_division=settings.cute_exact_division,
                        fp_contraction=settings.fp_contraction,
                    )
                    prog = _lower_unary_fp32_template("silu", tmpl, x_spec)
                    transcendentals += 1
                    steps.append(FxDagStep(node, (aliases.get(x_node, x_node),), prog))
                    out_spec = PointwiseInputSpec(
                        name=node.name,
                        fx_dtype=torch.float32,
                        actual_dtype=torch.float32,
                        is_tensor=True,
                        operand_index=None,
                    )
                    specs[node] = out_spec
                    return out_spec

            # Helion GELU API helpers (``_gelu_erf`` / ``_gelu_tanh_approx``)
            # and optional packed ``f32x2`` math helpers for ``TensorSSA``
            # ``erf`` / ``exp`` / ``tanh`` and Inductor's ``F.silu`` pattern.
            if (
                tgt in (_gelu_ops._gelu_erf, _gelu_ops._gelu_tanh_approx)
                and len(node.args) == 1
                and isinstance(node.args[0], torch.fx.Node)
            ):
                src = node.args[0]
                cs = _visit(src)
                if cs is None or not cs.is_tensor:
                    return None
                helper = (
                    "_cute_gelu_erf_exact_f32x2"
                    if tgt is _gelu_ops._gelu_erf
                    else "_cute_gelu_tanh_exact_f32x2"
                )
                fm_arg = ", fastmath=True" if fast_math else ""
                prog = _make_unary_f32_helper_program(
                    node, cs, f"{helper}({{x}}{fm_arg})"
                )
                if prog is None:
                    return None
                transcendentals += prog.transcendental_count
                steps.append(FxDagStep(node, (aliases.get(src, src),), prog))
                out_spec = PointwiseInputSpec(
                    name=node.name,
                    fx_dtype=prog.result_dtype,
                    actual_dtype=prog.actual_dtype,
                    is_tensor=prog.is_tensor_ssa,
                    operand_index=None,
                )
                specs[node] = out_spec
                return out_spec

            if packed_math:
                if (
                    not fast_math
                    and tgt
                    in (
                        torch.ops.aten.erf.default,
                        torch.ops.aten.exp.default,
                        torch.ops.aten.tanh.default,
                    )
                    and len(node.args) == 1
                    and isinstance(node.args[0], torch.fx.Node)
                ):
                    src = node.args[0]
                    cs = _visit(src)
                    if cs is not None and cs.is_tensor:
                        helper = (
                            "_cute_erf_exact_f32x2"
                            if tgt is torch.ops.aten.erf.default
                            else (
                                "_cute_exp_exact_f32x2"
                                if tgt is torch.ops.aten.exp.default
                                else "_cute_tanh_exact_f32x2"
                            )
                        )
                        prog = _make_unary_f32_helper_program(
                            node, cs, f"{helper}({{x}})"
                        )
                        if prog is not None:
                            transcendentals += prog.transcendental_count
                            steps.append(
                                FxDagStep(node, (aliases.get(src, src),), prog)
                            )
                            out_spec = PointwiseInputSpec(
                                name=node.name,
                                fx_dtype=prog.result_dtype,
                                actual_dtype=prog.actual_dtype,
                                is_tensor=prog.is_tensor_ssa,
                                operand_index=None,
                            )
                            specs[node] = out_spec
                            return out_spec
            # General Inductor PointwiseLowering node.
            lowering = node.meta.get("lowering")
            if not isinstance(lowering, PointwiseLowering):
                return None
            # Build input_specs in lowering.input_names order from node FX args.
            fx_arg_nodes: list[torch.fx.Node] = []

            def _collect_args(obj: object) -> None:
                if isinstance(obj, torch.fx.Node):
                    if obj not in fx_arg_nodes:
                        fx_arg_nodes.append(obj)
                elif isinstance(obj, (list, tuple)):
                    for item in obj:
                        _collect_args(item)

            _collect_args(node.args)
            for v in node.kwargs.values():
                _collect_args(v)
            if len(fx_arg_nodes) != len(lowering.input_names):
                return None
            in_nodes = []
            pw_specs: list[PointwiseInputSpec] = []
            for in_name, arg_node in zip(
                lowering.input_names, fx_arg_nodes, strict=True
            ):
                cs = _visit(arg_node)
                if cs is None:
                    return None
                if cs.constant_value is not None and not cs.is_tensor:
                    pw_specs.append(
                        PointwiseInputSpec(
                            name=in_name,
                            fx_dtype=cs.fx_dtype,
                            actual_dtype=cs.actual_dtype,
                            is_tensor=False,
                            operand_index=None,
                            constant_value=cs.constant_value,
                        )
                    )
                else:
                    pw_specs.append(
                        PointwiseInputSpec(
                            name=in_name,
                            fx_dtype=cs.fx_dtype,
                            actual_dtype=cs.actual_dtype,
                            is_tensor=cs.is_tensor,
                            operand_index=len(in_nodes),
                        )
                    )
                    in_nodes.append(aliases.get(arg_node, arg_node))
            prog = lower_pointwise_to_tensorssa(
                node,
                pw_specs,
                narrow_bounded_int64=node_narrow,
                keep_output_dtype=keep_root_output_dtype and node in root_set,
            )
            if prog is None:
                return None
            transcendentals += prog.transcendental_count
            steps.append(FxDagStep(node, tuple(in_nodes), prog))
            out_spec = PointwiseInputSpec(
                name=node.name,
                fx_dtype=prog.result_dtype,
                actual_dtype=prog.actual_dtype,
                is_tensor=prog.is_tensor_ssa,
                operand_index=None,
            )
            specs[node] = out_spec
            return out_spec
        finally:
            visiting.discard(node)

    for root in roots:
        if _visit(root) is None:
            return None
    return LoweredFxDag(
        steps=tuple(steps),
        aliases=aliases,
        output_specs={r: specs[r] for r in roots},
        transcendental_count=transcendentals,
        input_specs=dict(leaf_specs),
    )


def emit_fx_dag(
    dag: LoweredFxDag,
    leaf_vars: dict[torch.fx.Node, str],
    new_var: Callable[[str], str],
    lines: list[str],
    *,
    indent: str = "",
    prefix: str = "tcgen05_pw",
    skip_nodes: frozenset[torch.fx.Node] = frozenset(),
    rcp_div_nodes: frozenset[torch.fx.Node] = frozenset(),
) -> dict[torch.fx.Node, str]:
    """Emit a :class:`LoweredFxDag` in topological order with FX-node CSE and
    return a mapping from every leaf/intermediate/root FX node to its SSA var."""
    bound: dict[torch.fx.Node, str] = dict(leaf_vars)
    for step in dag.steps:
        if step.node in bound or step.node in skip_nodes:
            continue
        if step.program is None:
            assert step.const_literal is not None
            v = new_var(prefix)
            lines.append(f"{indent}{v} = {step.const_literal}")
            bound[step.node] = v
        else:
            arg_vars = [bound[dag.aliases.get(n, n)] for n in step.input_nodes]
            if step.node in rcp_div_nodes and len(arg_vars) == 2:
                v = new_var(prefix)
                lines.append(f"{indent}{v} = ({arg_vars[0]}) * ({arg_vars[1]})")
                bound[step.node] = v
            else:
                bound[step.node] = emit_pointwise_program(
                    step.program,
                    arg_vars,
                    new_var,
                    lines,
                    indent=indent,
                    prefix=prefix,
                )
    for alias_node, target_node in dag.aliases.items():
        if target_node in bound:
            bound[alias_node] = bound[target_node]
    return bound
