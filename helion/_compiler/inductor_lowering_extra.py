from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import math
import operator
import os
import sys
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Generator
from typing import NamedTuple
from typing import Sequence
from unittest import mock

import sympy
import torch
from torch._inductor import inductor_prims
from torch._inductor import ir
from torch._inductor.ir import FlexibleLayout
from torch._inductor.ir import Pointwise
from torch._inductor.ir import StorageBox
from torch._inductor.ir import TensorBox
from torch._inductor.lowering import add
from torch._inductor.lowering import broadcast_tensors
from torch._inductor.lowering import div_mode as inductor_div_mode
from torch._inductor.lowering import get_promoted_dtype
from torch._inductor.lowering import is_integer_type
from torch._inductor.lowering import lowerings
from torch._inductor.lowering import make_pointwise
from torch._inductor.lowering import mul as inductor_mul
from torch._inductor.lowering import neg
from torch._inductor.lowering import pow as inductor_pow
from torch._inductor.lowering import pow_native
from torch._inductor.lowering import sub as inductor_sub
from torch._inductor.lowering import to_dtype
from torch._inductor.lowering import where
from torch._inductor.ops_handler import OpCounterCSE
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND
from torch._prims_common import is_integer_dtype
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.utils._python_dispatch import _disable_current_modes
from torch.utils._sympy.functions import Where
from torch.utils._sympy.symbol import SymT
from torch.utils._sympy.symbol import symbol_is_type

from .. import _compat
from .. import exc
from .backend import FloorDivision
from .dtype_utils import wrapped_integer
from .host_function import HostFunction
from .host_function import NoCurrentFunction
from .host_function import SymbolOrigin
from .variable_origin import ScalarArithmeticOrigin

if TYPE_CHECKING:
    from ..runtime.config import Config
    from .backend import Backend
    from .device_function import DeviceFunction
    from .device_ir import GraphInfo
    from .device_ir import NodeArgsGraphInfo

inductor_lowering_dispatch: dict[Callable[..., Any] | str, Callable[..., Any]] = {}

_MISSING_LOWERING = object()
_patch_lock = threading.Lock()
_patch_users = 0
_patch_table: dict[Any, Any] | None = None
_patch_entries: dict[Any, tuple[object, object]] = {}

if sys.platform != "win32":
    # A child forked while another thread holds the lock would inherit it
    # held for good; the autotuner's render workers take it during code
    # generation (``patch_inductor_lowerings``).
    os.register_at_fork(after_in_child=_patch_lock._at_fork_reinit)  # pyrefly: ignore[missing-attribute]


def keeps_negative_nan_literal(value: object) -> bool:
    """Whether a constant ``value`` is a -nan literal whose sign eager reads.

    Eager reads the sign of a NaN scalar only as copysign's sign operand;
    arithmetic and clamp on a -nan scalar give a positive NaN, as a NaN
    constant without its sign does.
    """
    node = V.current_node
    return (
        isinstance(value, float)
        and math.isnan(value)
        and math.copysign(1.0, value) < 0
        and isinstance(node, torch.fx.Node)
        and node.target is torch.ops.aten.copysign.Scalar
    )


def in_place_overload(op: torch._ops.OpOverload) -> torch._ops.OpOverload | None:
    """The in-place overload of the aten overload ``op`` (``aten.abs_`` of
    ``aten.abs``): the overload of that name whose arguments are ``op``'s,
    if there is one.  ``aten.pow_.Scalar`` (a tensor to a number) is not that
    of ``aten.pow.Scalar`` (a number to a tensor), nor ``aten.polygamma_`` that
    of ``aten.polygamma``, which takes its arguments in the other order."""
    namespace, _, name = op._schema.name.partition("::")
    packet = getattr(torch.ops.aten, name + "_", None) if namespace == "aten" else None
    in_place = getattr(packet, op._overloadname, None)
    if in_place is None or _arguments(in_place) != _arguments(op):
        return None
    return in_place


def _arguments(op: torch._ops.OpOverload) -> list[tuple[str, str]]:
    """The names and types of the overload's arguments, in order."""
    return [(argument.name, str(argument.type)) for argument in op._schema.arguments]


def tensor_to_fp32(tensor: TensorBox, result_dtype: torch.dtype) -> TensorBox:
    """``tensor``, an operand of an operation whose result is the 16-bit
    ``result_dtype``, converted to fp32: through ``result_dtype`` when it has
    another dtype, as the lowering's own promotion converts it and as eager
    converts a tensor operand to the common dtype (a 0-dim fp32 tensor next
    to fp16 tensors is rounded to fp16, an integer tensor converted to it)."""
    if tensor.get_dtype() != result_dtype:
        tensor = to_dtype(tensor, result_dtype)
    return to_dtype(tensor, torch.float32)


def number_in_dtype(value: float, dtype: torch.dtype) -> float:
    """``value`` as a tensor of ``dtype`` holds it: what an eager kernel reads
    for a Python number operand.  Evaluated outside the compile's fake tensor
    mode, in which the conversion gives a symbol where the mode keeps no
    constants."""
    with _disable_current_modes():
        return torch.tensor(value, dtype=dtype, device="cpu").item()


def create_fp16_to_fp32_fallback_lowering(
    original_op: Callable[..., object],
    *,
    include_pallas: bool = False,
) -> Callable[..., object]:
    """Create a lowering that computes an fp16/bfloat16 result in fp32.

    The operands are converted to the result dtype and then to fp32 before
    calling the operation, and the result is converted back, so the operation
    never sees a 16-bit input.  Converting to the result dtype first rounds a
    Python number or symbolic float operand the way eager kernels do
    (remainder(x, 0.7) of an fp16 x divides by fp16(0.7) = 0.7002; a -nan
    keeps its sign in fp16 but rounds to +NaN in bf16, which copysign reads).
    A Python int is the integer scalar eager reads (``host_number_read_in``):
    rounded once to fp32 and from there to the dtype, not from its double
    (2**30 + 2**22 + 1 is 2**30 in bf16, and 2**30 + 2**23 from its double).
    """

    def to_fp32(arg: object, result_dtype: torch.dtype) -> object:
        if isinstance(arg, TensorBox):
            return tensor_to_fp32(arg, result_dtype)
        if isinstance(arg, (int, float)) and not isinstance(arg, bool):
            return host_number_read_in(arg, result_dtype)
        return arg

    @functools.wraps(original_op)
    def fp32_fallback_lowering(*args: object) -> object:
        from .compile_environment import CompileEnvironment

        # Pallas normally keeps the narrower lanes to save VMEM. A power
        # needs the wider intermediate even there: rounding log2(2e19) in
        # bf16 before multiplying by 0.5 costs almost 4% in the result.
        if not CompileEnvironment.has_current() or (
            not include_pallas and CompileEnvironment.current().backend_name == "pallas"
        ):
            return original_op(*args)
        # Eager promotion: a 0-d operand (a symbolic float) or a Python
        # number does not widen the dimensioned operands' dtype.
        if not any(isinstance(arg, TensorBox) for arg in args) or (
            result_dtype := get_promoted_dtype(
                *args, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
            )
        ) not in (torch.float16, torch.bfloat16):
            return original_op(*args)
        result_fp32 = original_op(*(to_fp32(arg, result_dtype) for arg in args))
        assert isinstance(result_fp32, TensorBox)
        return to_dtype(result_fp32, result_dtype)

    return fp32_fallback_lowering


def _compile_environment_lowering(
    op: Callable[..., Any] | str,
    patched: Callable[..., Any],
    previous: object,
) -> Callable[..., Any]:
    """Use a Helion override only in the thread compiling a Helion kernel."""

    @functools.wraps(patched)
    def scoped(*args: object, **kwargs: object) -> object:
        from .compile_environment import CompileEnvironment

        if CompileEnvironment.has_current():
            return patched(*args, **kwargs)
        if previous is _MISSING_LOWERING:
            raise KeyError(f"no Inductor lowering registered for {op!r}")
        return previous(*args, **kwargs)  # pyrefly: ignore [not-callable]

    return scoped


def _restore_inductor_lowerings() -> None:
    """Restore Helion-owned entries without disturbing concurrent registrations."""
    global _patch_table

    assert _patch_table is not None
    for op, (previous, installed) in _patch_entries.items():
        if _patch_table.get(op, _MISSING_LOWERING) is not installed:
            continue
        if previous is _MISSING_LOWERING:
            _patch_table.pop(op, None)
        else:
            _patch_table[op] = previous
    _patch_entries.clear()
    _patch_table = None


# Operations that need fp32 fallbacks due to libdevice/tl_math limitations:
# their Triton lowerings only accept fp32/fp64 operands (Inductor upcasts at
# load time instead, see ``OpDtypeSupport``), so a 16-bit operand fails to
# compile.  Only ops whose 16-bit result is the fp32 result rounded belong
# here: ``nextafter`` steps one ulp of its operand's format, and an fp32 ulp
# step rounds back to the 16-bit operand.
FP32_FALLBACK_OPS_UNARY = [
    torch.ops.aten.acos.default,
    torch.ops.aten.acosh.default,
    torch.ops.aten.asin.default,
    torch.ops.aten.asinh.default,
    torch.ops.aten.atan.default,
    torch.ops.aten.atanh.default,
    torch.ops.aten.ceil.default,
    torch.ops.aten.cos.default,
    torch.ops.aten.cosh.default,
    torch.ops.aten.erf.default,
    torch.ops.aten.erfc.default,
    torch.ops.aten.erfinv.default,
    torch.ops.aten.exp.default,
    torch.ops.aten.exp2.default,
    torch.ops.aten.expm1.default,
    torch.ops.aten.floor.default,
    torch.ops.aten.i0.default,
    torch.ops.aten.lgamma.default,
    torch.ops.aten.log.default,
    torch.ops.aten.log10.default,
    torch.ops.aten.log1p.default,
    torch.ops.aten.log2.default,
    torch.ops.aten.round.default,
    torch.ops.aten.rsqrt.default,
    torch.ops.aten.sin.default,
    torch.ops.aten.sinh.default,
    torch.ops.aten.sqrt.default,
    torch.ops.aten.tan.default,
    torch.ops.aten.tanh.default,
    torch.ops.aten.trunc.default,
]
_TENSOR_EXPONENT_POWERS = [torch.ops.aten.pow.Scalar, torch.ops.aten.pow.Tensor_Tensor]
FP32_FALLBACK_OPS_BINARY = [
    torch.ops.aten.atan2.default,
    torch.ops.aten.copysign.Scalar,
    torch.ops.aten.copysign.Tensor,
    torch.ops.aten.fmod.Scalar,
    torch.ops.aten.fmod.Tensor,
    torch.ops.aten.hypot.default,
    *_TENSOR_EXPONENT_POWERS,
    torch.ops.aten.remainder.Scalar,
    torch.ops.aten.remainder.Scalar_Tensor,
    torch.ops.aten.remainder.Tensor,
]


_SIXTEEN_BIT_FLOATS = (torch.float16, torch.bfloat16)

# Steps of an Inductor inner function that never round a float: they select,
# compare, negate, convert or produce a value, and an integral rounding of a
# float is a value of its dtype.  Every other step (a sum, a product, a
# quotient, a math function) rounds its result to the dtype it computes in.
_EXACT_STEPS = frozenset(
    {
        "abs",
        "and_",
        "bitwise_and",
        "bitwise_left_shift",
        "bitwise_not",
        "bitwise_or",
        "bitwise_right_shift",
        "bitwise_xor",
        "ceil",
        "ceil_to_int",
        "constant",
        "copysign",
        "eq",
        "floor",
        "floor_to_int",
        "fmaximum",
        "ge",
        "gt",
        "identity",
        "index_expr",
        "indirect_indexing",
        "isinf",
        "isnan",
        "le",
        "load",
        "load_seed",
        "logical_and",
        "logical_not",
        "logical_or",
        "logical_xor",
        "lshift",
        "lt",
        "masked",
        "maximum",
        "minimum",
        "ne",
        "neg",
        "or_",
        "rand",
        "randint64",
        "randn",
        "relu",
        "round",
        "round_to_int",
        "rshift",
        "sign",
        "signbit",
        "to_dtype",
        "to_dtype_bitcast",
        "trunc",
        "trunc_to_int",
        "value_expr",
        "where",
        "xor",
    }
)


class _RoundingStepCounter(OpCounterCSE):
    """Counts the rounding steps of an inner function: its distinct values
    (as Inductor's op counter tells them apart) that no exact step computes.

    An fma is one step, a 16-bit fma, when its operands are tensors.  Scaled
    by a number (``torch.add(x, y, alpha=0.3)``) it is two: the number is an
    fp32 value, so the product is no 16-bit operation, and written in the
    dtype it is an fp32 product and an fp32 sum that the device compiler
    fuses or not.
    """

    def __init__(self) -> None:
        super().__init__(V.MockHandler())
        self.rounding_steps = 0
        self.numbers: set[object] = set()

    def _default(
        self, name: str, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> object:
        values = self.op_count
        result = super()._default(name, args, kwargs)
        if self.op_count > values:
            if name in ("constant", "index_expr"):
                self.numbers.add(result)
            elif name not in _EXACT_STEPS:
                scaled = name == "fma" and any(arg in self.numbers for arg in args)
                self.rounding_steps += 2 if scaled else 1
        return result


def _on_cuda(*operands: object) -> bool:
    """Whether the first tensor among ``operands`` is on a CUDA device."""
    for operand in operands:
        if isinstance(operand, TensorBox):
            device = operand.get_device()
            return device is not None and device.type == "cuda"
    return False


def _on_tpu(*operands: object) -> bool:
    """Whether the first tensor among ``operands`` is on a TPU device."""
    for operand in operands:
        if isinstance(operand, TensorBox):
            device = operand.get_device()
            return device is not None and device.type == "tpu"
    return False


def compound_sixteen_bit_dtype(
    result: object, truncated: torch.dtype | None = None
) -> torch.dtype | None:
    """The fp16 or bf16 dtype of ``result``, the pointwise value an Inductor
    lowering returned and has not realized, when its inner function takes
    more than one rounding step; else None.

    Eager computes an operation of 16-bit floats in fp32, from operands it
    widens first, and rounds the result once.  One step in the 16-bit dtype
    gives the same value: an fp32 sum, product or quotient of 16-bit values
    rounded to the dtype is the correctly rounded one.  A second step does
    not: its operand is a value the first step has rounded, where eager's
    is the unrounded fp32 one (``torch.addcmul(x, y, z, value=0.5)`` of fp16
    tensors holding 300 has the product 90000, an inf in fp16, and the
    result 45000, 44992 in fp16).  Such an operation is compound;
    ``fp32_operands`` gives the operands its lowering is asked for again.

    ``truncated`` is the dtype of a truncating division by a host scalar (a
    Python number, a scalar kernel argument or a tunable), of which eager
    truncates the one step's fp32 value before it rounds it: that step is
    compound too, since a product of 2.9998 is 3 once it is in the dtype.
    The dtype is the node's and not the value's: Inductor promotes a 0-dim
    16-bit dividend (an ``hl.grid`` element) with a scalar kernel argument,
    a 0-dim fp32 operand to it, and returns an fp32 value.

    The rule is that of eager's CUDA kernels and applies to a CUDA device.
    The lowerings of the other devices (Pallas, which keeps 16-bit math on a
    TPU, Metal, an XPU, a kernel traced on the CPU) keep their arithmetic.
    """
    if not isinstance(result, TensorBox) or not isinstance(result.data, StorageBox):
        return None
    value = result.data.data
    dtype = truncated or result.get_dtype()
    if not isinstance(value, Pointwise) or dtype not in _SIXTEEN_BIT_FLOATS:
        return None
    if not _on_cuda(result):
        return None
    counter = _RoundingStepCounter()
    with (
        V.set_ops_handler(counter),
        mock.patch.object(FlexibleLayout, "allow_indexing", True),
    ):
        value.inner_fn(*value.inner_fn_args())
    return dtype if counter.rounding_steps > (0 if truncated else 1) else None


def _fp32_operand(
    argument: object, dtype: torch.dtype, host_scalars: Sequence[object]
) -> object:
    if isinstance(argument, TensorBox):
        if any(argument is scalar for scalar in host_scalars):
            return argument
        return tensor_to_fp32(argument, dtype)
    if isinstance(argument, (tuple, list)):
        return type(argument)(
            _fp32_operand(item, dtype, host_scalars) for item in argument
        )
    if isinstance(argument, dict):
        return {
            key: _fp32_operand(item, dtype, host_scalars)
            for key, item in argument.items()
        }
    if int_past_a_double(argument):
        return host_number_read_in(argument, torch.float32)
    return argument


def fp32_operands(
    arguments: tuple[object, ...], dtype: torch.dtype, host_scalars: Sequence[object]
) -> tuple[object, ...]:
    """``arguments`` of a lowering whose result is the 16-bit ``dtype`` (its
    positional and keyword arguments, nests of tuples, lists and dicts) with
    each tensor converted to fp32.

    A tensor of another dtype is converted to ``dtype`` first
    (``tensor_to_fp32``).  The conversions are part of the value the
    lowering returns, as those of the listed operations
    (``create_fp16_to_fp32_fallback_lowering``).  A Python number
    and the ``host_scalars`` (the 0-dim inputs that stand for scalar kernel
    arguments) stay as they are, which is how eager's opmath kernels
    (``sub`` with ``alpha``, ``addcmul``, ``addcdiv``) read a scalar; an int
    that a double does not hold is handed on as the float32 those kernels
    read it as (``host_number_read_in``), since a lowering would build its
    constant from the int's double.
    """
    return tuple(_fp32_operand(argument, dtype, host_scalars) for argument in arguments)


@contextlib.contextmanager
def patch_inductor_lowerings() -> Generator[None, Any, Any]:
    """Temporarily install lowering overrides needed by Helion compilation.

    Inductor's lowering table is process-global, so the installed wrappers
    apply Helion behavior only with an active compile environment and delegate
    to the prior lowerings in all other threads.
    """
    global _patch_table, _patch_users

    with _patch_lock:
        if _patch_users == 0:
            # Mutate the existing table: register_lowering() captures this dict
            # object, and replacing it disconnects later registrations.
            # pyrefly: ignore [implicit-import]
            _patch_table = torch._inductor.lowering.lowerings
            try:
                for op, patched in inductor_lowering_dispatch.items():
                    previous = _patch_table.get(op, _MISSING_LOWERING)
                    installed = _compile_environment_lowering(op, patched, previous)
                    _patch_entries[op] = (previous, installed)
                    _patch_table[op] = installed
                for op in [*FP32_FALLBACK_OPS_UNARY, *FP32_FALLBACK_OPS_BINARY]:
                    current = _patch_table.get(op, _MISSING_LOWERING)
                    if current is _MISSING_LOWERING or not callable(current):
                        raise KeyError(f"no Inductor lowering registered for {op!r}")
                    existing = _patch_entries.get(op)
                    previous = current if existing is None else existing[0]
                    installed = create_fp16_to_fp32_fallback_lowering(
                        current, include_pallas=op in _TENSOR_EXPONENT_POWERS
                    )
                    _patch_entries[op] = (previous, installed)
                    _patch_table[op] = installed
            except Exception:
                _restore_inductor_lowerings()
                raise
        _patch_users += 1
    try:
        yield
    finally:
        with _patch_lock:
            _patch_users -= 1
            if _patch_users == 0:
                _restore_inductor_lowerings()


# pyrefly: ignore [implicit-import]
register_inductor_lowering = torch._inductor.lowering.register_lowering


def var_mean_helper_(
    # pyrefly: ignore [implicit-import]
    x: torch._inductor.ir.TensorBox,
    *,
    axis: list[int] | None,
    correction: float | None,
    keepdim: bool,
    return_mean: bool,
    # pyrefly: ignore [implicit-import]
) -> torch._inductor.ir.TensorBox:
    from torch._prims_common import get_computation_dtype

    out_dtype = x.get_dtype()
    compute_dtype = get_computation_dtype(out_dtype)

    x = to_dtype(x, compute_dtype, copy=False)

    kwargs = {
        "x": x,
        "axis": axis,
        "correction": correction,
        "keepdim": keepdim,
        "return_mean": return_mean,
    }
    # TODO(yf225): support Welford reduction in Helion, then switch back to use Inductor `var_mean_helper_()`.
    output = _var_mean_sum(**kwargs)
    output = tuple(to_dtype(o, out_dtype, copy=False) for o in output)
    # pyrefly: ignore [bad-return]
    return output[0] if not return_mean else output


def _var_mean_sum(
    x: TensorBox,
    axis: list[int] | None,
    correction: float | None,
    keepdim: bool,
    return_mean: bool,
) -> tuple[TensorBox, ...]:
    """Inductor's ``var_mean_sum_``, counting the elements of each reduced
    dim as the mean lowering does (``_reduced_dim_extent``): a padded
    ``hl.arange``'s lanes by the range's length (``_padded_range_lengths``),
    a tile dim by the tile's extent, and a jagged tile dim refused."""
    from torch._inductor.lowering import _validate_reduction_axis
    from torch._inductor.lowering import square
    from torch._inductor.lowering import sub
    from torch._inductor.lowering import sum_
    from torch._inductor.utils import sympy_product
    from torch.utils._sympy.functions import Max

    if correction is None:
        correction = 1
    size = x.get_size()
    axis = _validate_reduction_axis(x, axis)
    lengths = _padded_range_lengths(len(size))
    try:
        count = sympy_product(_reduced_dim_extent(size[i], lengths[i]) for i in axis)
    except exc.InvalidJaggedTileUsage:
        raise exc.InvalidJaggedTileUsage(
            "a variance over the jagged tile dim (torch.var, torch.std, "
            "torch.var_mean) is not supported: each row of the parent tile "
            "holds its own number of elements, so there is no one count to "
            "divide by"
        ) from None

    def divide(total: TensorBox, divisor: sympy.Basic) -> TensorBox:
        device = x.get_device()
        assert device is not None
        constant = ir.IndexingConstant(
            index=divisor, dtype=x.get_dtype(), device=device
        )
        denom = ir.ExpandView.create(constant, list(total.get_size()))
        if correction and divisor.free_symbols:
            # A dimension traced above zero may be empty at runtime.
            # SymPy can drop Max(n - 1, 0) using the trace's positivity
            # assumption. Keep the clamp as a device operation.
            dtype = x.get_dtype()
            denom = make_pointwise(
                lambda value: ops.maximum(value, ops.constant(0, dtype))
            )(denom)
        return _divided_by_count(total, denom)

    # ``mean``'s lowering, as x is in the computation dtype already.
    x_mean = mean(x, axis, keepdim=True)
    if return_mean:
        x_mean.realize()
    # The squared deviations get a buffer of their own, so the sum masks them
    # as its input: fused into the sum, a lane past a partial tile or past
    # the row's length would add (0 - mean) ** 2 to it.
    deviations = square(sub(x, x_mean))
    deviations.realize()
    sum_result = sum_(deviations, axis, keepdim)
    if correction:
        count = sympy.Add(count, -correction)
        if not count.free_symbols:
            count = Max(count, sympy.Integer(0))
    x_var = divide(sum_result, count)
    if not return_mean:
        return (x_var,)
    # Without keepdim the mean returned is a reduction of its own: the
    # realized mean squeezed is a view, no buffer as the lowering of a node's
    # result needs, and a copy of it would read the value with its kept dim.
    return x_var, x_mean if keepdim else mean(x, axis, keepdim=False)


_REDUCES_FIRST_ARGUMENT = (
    torch.ops.aten.mean.dim,
    torch.ops.aten.mean.default,
    torch.ops.aten.var.correction,
    torch.ops.aten.var_mean.correction,
)


def padded_range_lengths(value: object, ndim: int) -> tuple[int | None, ...]:
    """For each of the ``ndim`` dims of ``value``, the length of the padded
    ``hl.arange`` whose lanes it holds, or None.

    ``hl.arange(200)`` runs over 256 lanes, and a load over it,
    ``hl.load(x, [i, hl.arange(200)])``, has the padded size 256
    (``_padded_iota_dims``); the lanes past 200 hold no elements.  A
    reduction's masked input (``_mask_to``) holds the lanes of what it masks.
    """
    from ..language import _tracing_ops
    from .indexing_strategy import _padded_iota_dims

    none = (None,) * ndim
    while isinstance(value, torch.fx.Node) and value.target is _tracing_ops._mask_to:
        value = value.args[0]
    val = value.meta.get("val") if isinstance(value, torch.fx.Node) else None
    if not isinstance(val, torch.Tensor) or val.ndim != ndim:
        return none
    dims = _padded_iota_dims(value, through_loads=True)
    if dims is None or len(dims) != ndim:
        return none
    return tuple(d if isinstance(d, int) else None for d in dims)


def _padded_range_lengths(ndim: int) -> tuple[int | sympy.Expr | None, ...]:
    """``padded_range_lengths`` of the reduced value, the first argument of
    the ``mean``, ``var`` or ``var_mean`` being lowered, whose lowering reads
    it here once."""
    node = V.graph.current_node
    if node is None or node.target not in _REDUCES_FIRST_ARGUMENT:
        return (None,) * ndim
    from .compile_environment import CompileEnvironment
    from .indexing_strategy import LiveLength
    from .indexing_strategy import padding_lengths
    from .indexing_strategy import reduction_uses_tile
    from .tensor_utils import reduction_axes

    env = CompileEnvironment.current()
    source = node.args[0]
    if env.codegen_name != "triton" or not isinstance(source, torch.fx.Node):
        return padded_range_lengths(source, ndim)
    lengths = padding_lengths(source) or (None,) * ndim
    tensor = source.meta.get("val")
    if (
        not isinstance(tensor, torch.Tensor)
        or len(lengths) != ndim
        or tensor.ndim != ndim
    ):
        return (None,) * ndim
    # The final pointwise division reads an extra buffer. Inductor
    # drops the original tensor edge in strip_unused_inputs, so preserve
    # its surviving logical axes before that happens.
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    reduced = reduction_axes(node.target, dim, ndim)
    if any(lengths) and reduced and len(reduced) < ndim:
        result = node.meta["val"]
        if isinstance(result, tuple):
            result = result[0]
        node.meta["live_axes"] = tuple(
            None if i in reduced else n
            for i, n in enumerate(lengths)
            if result.ndim == ndim or i not in reduced
        )
    counts = []
    for axis, length in enumerate(lengths):
        count = length.expr if isinstance(length, LiveLength) else length
        size = tensor.size(axis)
        if (
            isinstance(size, torch.SymInt)
            and (reduced is None or axis in reduced)
            and (block := env.lane_block_id(size)) is not None
            and not env.block_sizes[block].reduction
        ):
            use = reduction_uses_tile(source, axis, length)
            if use is False and count is None:
                count = size._sympy_()
            elif not isinstance(use, bool):
                # Select the adjustment to BLOCK. Keeping the constexpr
                # outside tl.where also works in the interpreter.
                width = env.block_sizes[block].symbol()
                if count is None:
                    count = width
                assert isinstance(width, sympy.Expr) and isinstance(count, sympy.Expr)
                delta = sympy.Mul(-1, width)
                count = sympy.Add(
                    width,
                    Where(
                        use,
                        sympy.Add(_reduced_dim_extent(width, None), delta),
                        sympy.Add(count, delta),
                    ),
                )
        assert count is None or isinstance(count, (int, sympy.Expr))
        counts.append(count)
    return tuple(counts)


_JAGGED_MEAN_UNSUPPORTED = (
    "a mean over the jagged tile dim is not supported: each row of the "
    "parent tile holds its own number of elements, so there is no one "
    "count to divide by; divide the sum by the row's length instead"
)


def _reduced_dim_extent(
    size: sympy.Expr, padded_length: int | sympy.Expr | None
) -> sympy.Expr:
    """The elements a mean over a dim of ``size`` divides by.

    A dim sized by the block of an ``hl.tile`` loop may hold fewer elements
    than the block: a block wider than the dim, or the last tile of a dim
    the block does not divide.  The masked elements are already out of the
    sum, so the mean divides by the tile's extent (``tile.end -
    tile.begin``, rendered as the block size where no mask is needed; see
    :class:`~helion._compiler.variable_origin.TileExtentOrigin`) instead of
    the block.  A reduction dim is its full size, except the padded size of
    an ``hl.arange``'s lanes, which hold the range's ``padded_length``
    (``_padded_range_lengths``).
    A jagged tile dim has a per-row extent (each row of the parent tile
    holds its own number of elements) that no scalar divisor expresses, so
    a mean over it is rejected rather than divided by the block, whether the
    size is the block itself or derived from it (``torch.cat([v, v], dim=1)``
    along the jagged dim sizes its dim ``2 * block``).  The tile cannot be
    flattened into a sibling loop afterwards, as for ``tile.end``.
    """
    from ..language.tile_ops import _disable_flatten_get_tile
    from .compile_environment import CompileEnvironment
    from .variable_origin import TileExtentOrigin

    if isinstance(padded_length, sympy.Expr):
        return padded_length
    if padded_length is not None:
        return sympy.Integer(padded_length)
    env = CompileEnvironment.current()
    if not isinstance(size, sympy.Symbol):
        if any(
            (block_id := env.get_block_id(symbol)) is not None
            and env.is_jagged_tile(block_id)
            for symbol in size.free_symbols
        ):
            raise exc.InvalidJaggedTileUsage(_JAGGED_MEAN_UNSUPPORTED)
        return size
    block_id = env.get_block_id(size)
    if block_id is None:
        return size
    info = env.block_sizes[block_id]
    if info.reduction or info.var._sympy_() != size:  # pyrefly: ignore [missing-attribute]
        return size
    if env.is_jagged_tile(block_id):
        raise exc.InvalidJaggedTileUsage(_JAGGED_MEAN_UNSUPPORTED)
    extent = env.cached_create_unbacked_symint(("tile_extent", info.var))._sympy_()
    assert isinstance(extent, sympy.Symbol)
    HostFunction.current().expr_to_origin[extent] = SymbolOrigin(
        TileExtentOrigin(block_id)
    )
    _disable_flatten_get_tile(info.var)
    return extent


def _divided_by_count(total: TensorBox, count: ir.IRNode) -> TensorBox:
    """A statistic's sum over its count (``torch.mean``, the mean and the
    variance of ``torch.var``, ``torch.std`` and ``torch.var_mean``): the
    correctly rounded quotient (``ops.div_rn``), which for a row of one
    value whose sum is exact is that value at every count, as eager's
    ``var_mean`` is.

    The backends' fp32 ``/`` is ``div.full.f32``, which ptxas computes as a
    product with the divisor's rounded reciprocal and contracts into an add
    or a subtract that reads it: ``x - torch.mean(x)`` was then
    ``fma(sum, -RN(1 / n), x)``, ``-c * 2**-25`` for a row of the constant
    ``c`` over 768 elements where the statement gives 0, and a LayerNorm of
    such a row was off by its weight times 0.03 ``c``.  The rounded
    reciprocal product itself misses ``c`` at 30% of the counts up to
    65536 (7 and 1000 among them), so rounding the product would not do.
    ``fast_math`` keeps ``/`` (``GenerateASTFromInductor.div_rn``), and so
    does a float64 statistic, whose ``/`` is correctly rounded already.
    A mean the kernel writes itself, ``torch.sum(x, -1) / n``, does not
    come through here and keeps ``/``, and neither does a ``torch.mean``
    that the CuTe backend fuses into a GEMM's staged epilogue, which
    divides with ``/`` where it guards its columns and multiplies by the
    count's reciprocal where it does not (``KNOWN_GAPS.md``,
    ``fp32-quotient-within-2-ulp-or-contracted``)."""
    return make_pointwise(lambda total, count: ops.div_rn(total, count))(total, count)


@register_inductor_lowering(
    # The overloads Helion traces, spelled out: a packet registers only
    # itself when inductor's own table already lists its overloads.
    [torch.ops.aten.mean.dim, torch.ops.aten.mean.default],
    lowering_dict=inductor_lowering_dispatch,
)
def mean(
    x: TensorBox,
    axis: list[int] | int | None = None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> TensorBox:
    """Inductor's ``mean`` with the divisor of a tile dim being the tile's
    extent, and the correctly rounded quotient (``_divided_by_count``)."""
    from torch._inductor.lowering import _validate_reduction_axis
    from torch._inductor.lowering import sum_

    if dtype is not None:
        x = to_dtype(x, dtype)
    size = x.get_size()
    axis = _validate_reduction_axis(x, axis)
    # Computed in higher precision until the end of the lowering, as inductor does.
    output_dtype = x.get_dtype()
    if output_dtype in (torch.float16, torch.bfloat16):
        x = to_dtype(x, torch.float)
    sum_result = sum_(x, axis, keepdim)
    lengths = _padded_range_lengths(len(size))
    denom = sympy.Mul(*[_reduced_dim_extent(size[i], lengths[i]) for i in axis])
    device = x.get_device()
    assert device is not None
    denom_box = ir.IndexingConstant(index=denom, dtype=x.get_dtype(), device=device)
    expanded = ir.ExpandView.create(denom_box, list(sum_result.get_size()))
    return to_dtype(_divided_by_count(sum_result, expanded), output_dtype)


def _is_host_scalar(operand: int) -> bool:
    """Whether that operand of the division being lowered is a host scalar:
    a Python number, or a symbolic one (a kernel's scalar argument, a size),
    which reaches the lowering as a 0-d tensor like a tensor's element."""
    argument = V.graph.current_node.args[operand]
    return not (
        isinstance(argument, torch.fx.Node)
        and isinstance(argument.meta["val"], torch.Tensor)
    )


def _integer_scalar_dtype(value: object) -> torch.dtype | None:
    """The type of the integer scalar eager makes of a Python int: int64, or
    uint64 past it.  None for anything else: a float, a bool, and an int
    that neither type holds, which eager refuses."""
    if type(value) is not int or not -(2**63) <= value < 2**64:
        return None
    return torch.int64 if value < 2**63 else torch.uint64


def host_number_read_in(value: object, dtype: torch.dtype) -> float:
    """The Python number ``value`` as eager's kernels read it in the float
    ``dtype``.

    An int is an integer scalar to eager (``_integer_scalar_dtype``): it is
    rounded once to float32 (to float64 for a float64 operand) and from there
    to a 16-bit ``dtype``.  ``torch.tensor(value, dtype=dtype)`` rounds the
    int's double instead, which is another number where that double lies in
    the middle of two values: 2**62 + 2**38 + 1 is 2**62 + 2**39 in float32
    and 2**62 from its double, and 2**30 + 2**22 + 1 is 2**30 in bfloat16
    (its float32 is 2**30 + 2**22) and 2**30 + 2**23 from its double.  Any
    other number is converted as ``torch.tensor`` converts it.

    The tensors are real CPU ones also while a kernel is traced, in
    fake-tensor mode.
    """
    integers = _integer_scalar_dtype(value)
    with unset_fake_temporarily():
        if integers is None:
            return torch.tensor(value, dtype=dtype, device="cpu").item()
        wide = torch.float64 if dtype == torch.float64 else torch.float32
        scalar = torch.tensor(value, dtype=integers, device="cpu").to(wide)
        return scalar.to(dtype).item()


@register_inductor_lowering(
    torch.ops.aten.round.decimals,
    type_promotion_kind=None,
    lowering_dict=inductor_lowering_dispatch,
)
def round_decimals(x: TensorBox, *, decimals: int = 0) -> TensorBox:
    """Scale in the operand dtype, round to even, undo the scale.

    CUDA and XPU eager convert the positive power of ten to the input dtype.
    A multiply by the reciprocal can round differently from division,
    in particular for a scale that overflows the input dtype.
    """
    dtype = x.get_dtype()
    narrow = dtype in _SIXTEEN_BIT_FLOATS
    work = torch.float32 if narrow else dtype
    power = abs(decimals)
    # The CPU and MPS kernels keep the scale and all intermediates
    # in the computation dtype. CUDA and XPU's RoundDecimalsFunctor
    # use scalar_t for the scale and the input to the rounding step.
    device = x.get_device()
    narrow_scale = narrow and device is not None and device.type in ("cuda", "xpu")
    scale = host_number_read_in(
        10.0**power if power <= 308 else math.inf, dtype if narrow_scale else work
    )

    def inner(value: object) -> object:
        factor = ops.constant(scale, work)
        scaled = ops.div_rn(value, factor) if decimals < 0 else ops.mul(value, factor)
        if narrow_scale:
            scaled = ops.to_dtype(
                ops.to_dtype(scaled, dtype, src_dtype=work, use_compute_types=False),
                work,
                src_dtype=dtype,
            )
        rounded = ops.round(scaled)
        return ops.mul(rounded, factor) if decimals < 0 else ops.div_rn(rounded, factor)

    return to_dtype(make_pointwise(inner)(to_dtype(x, work)), dtype)


def int_past_a_double(value: object) -> bool:
    """Whether ``value`` is an integer scalar that a double does not hold:
    the one a constant built from ``float(value)`` can read differently
    from eager."""
    return (
        isinstance(value, int)
        and _integer_scalar_dtype(value) is not None
        and float(value) != value
    )


def scaled_add(
    target: object,
    args: tuple[object, ...],
    scale: TensorBox,
    dtype: torch.dtype,
) -> TensorBox:
    """Lower add, addcmul or addcdiv with a scalar input for alpha/value.

    Inductor builds a constant from the keyword. Here it is a load, cast
    directly to the computation dtype, independent of tensor promotion.
    As in CUDA's DeviceAddCmulCdiv.cuh a unit scale fuses the product
    itself. Otherwise round it first, then fuse the scaling with the sum.
    """
    work = torch.float32 if dtype in _SIXTEEN_BIT_FLOATS else dtype
    cuda = _on_cuda(*args)
    device = scale.get_device()
    integer_accumulator = cuda or device is not None and device.type == "xpu"
    operands = [
        to_dtype(to_dtype(arg, dtype), work)
        for arg in args
        if isinstance(arg, TensorBox)
    ]

    def inner(*values: object) -> object:
        a, *factors, scalar = values
        src = scale.get_dtype()
        if integer_accumulator and is_integer_dtype(work) and src.is_floating_point:
            # CUDA and XPU addcmul truncates a floating value to int64 before the
            # integer arithmetic wraps in the output dtype.
            scalar = ops.to_dtype(scalar, torch.int64, src_dtype=src)
            src = torch.int64
        factor = ops.to_dtype(scalar, work, src_dtype=src)
        if not factors:
            other = args[1]
            assert isinstance(other, (int, float))
            b = ops.constant(other, work)
        else:
            b = factors[0]
        if work is torch.bool:
            if len(factors) == 2:
                b = ops.logical_and(b, factors[1])
            return ops.logical_or(a, ops.logical_and(factor, b))
        if not work.is_floating_point:
            if len(factors) == 2:
                b = ops.mul(b, factors[1])
            return ops.add(a, ops.mul(factor, b))
        if target is torch.ops.aten.add.Tensor:
            return ops.fma(b, factor, a)
        c = factors[1]
        if target is torch.ops.aten.addcdiv.default:
            return ops.fma(factor, ops.div_rn(b, c), a)
        product = ops.mul_rn(b, c) if cuda else ops.mul(b, c)
        return ops.where(
            ops.eq(factor, ops.constant(1, work)),
            ops.fma(b, c, a),
            ops.fma(factor, product, a),
        )

    result = make_pointwise(inner)(*broadcast_tensors(*operands, scale))
    return to_dtype(result, dtype)


def wrapped_by_eagers_sub(alpha: object) -> bool:
    """Whether ``alpha`` is an int past 2**63: a uint64 that eager's
    ``torch.sub`` wraps to an int64 for every dtype but float32 (2**64 - 1
    subtracts as -1).  2**63 itself is not one: wrapped and negated, it is
    2**63 again."""
    return type(alpha) is int and 2**63 < alpha < 2**64


def _floor_divide_float(a: object, b: object, backend: Backend) -> TensorBox:
    """Eager's floor division of floats: ``c10::div_floor_floating``.

    ``floor(a / b)`` on the rounded quotient, Inductor's lowering, is one too
    high wherever the exact quotient lies just below an integer and rounds up
    to it: ``1.0 // 0.1`` is 9, since 0.1 as a float is above a tenth, and
    the rounded quotient is 10.  Eager takes the remainder out first, as
    Python does: ``(a - fmod(a, b)) / b`` is an integer up to the rounding of
    the subtraction and the division.  It is one less when the remainder's
    sign differs from the divisor's, and is then rounded to the nearest
    integer.  A zero takes the sign of ``a / b``, and a zero divisor gives
    ``a / b`` itself.

    Eager's kernels differ in where they round, and this is the one of the
    backend's devices (``FloorDivision``).  All compute a 16-bit dtype in
    float32, and read a host scalar for a divisor as a float32, not in a
    16-bit tensor's dtype (a Python number: ``host_number_read_in``).

    - ``cuda``, eager's CUDA kernel: the quotient by a host scalar is a
      product with its reciprocal, where two tensors divide; a 16-bit dtype
      is rounded to twice, the floored quotient and its step to the nearest
      integer; and a scalar dividend is read in the tensor's dtype.
    - Otherwise ``c10::div_floor_floating`` as it stands, eager's kernel on
      Metal (and on the CPU for float32 and float64): every quotient is a
      division, a 16-bit result is rounded to once, and a scalar dividend
      stays a float32.
    """
    dtype = get_promoted_dtype(
        a, b, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    )
    cuda = backend.float_floor_division is FloorDivision.EAGER_CUDA
    narrow = dtype in (torch.float16, torch.bfloat16)
    work = torch.float32 if narrow else dtype
    by_host_scalar = _is_host_scalar(1)
    # The dtype each operand is read in.
    dividend_dtype = dtype if cuda or not _is_host_scalar(0) else work
    divisor_dtype = work if by_host_scalar else dtype

    def may_be_tiny(operand: object, read: torch.dtype) -> bool:
        """Whether an operand read in ``read`` can lie below 2**-102 and not
        be zero: no fp16 value does, a literal says so itself, and any other
        float32 can."""
        if isinstance(operand, TensorBox):
            return read != torch.float16
        return 0 < abs(host_number_read_in(operand, read)) < 2.0**-102

    # With Triton's default ``enable_reflect_ftz`` (still possible with
    # an explicit config or a build without the option),
    # ``libdevice.fmod`` reads a subnormal float32 operand as zero and
    # returns zero for a subnormal remainder.
    flushes_subnormals = (
        backend.uses_triton_compiler
        and work == torch.float32
        and (may_be_tiny(a, dividend_dtype) or may_be_tiny(b, divisor_dtype))
    )

    def rounded(value: object) -> object:
        """``value`` rounded to a 16-bit ``dtype``, where CUDA's kernel
        rounds."""
        if not (narrow and cuda):
            return value
        # In helion.inductor the inner cast would otherwise stay in
        # fp32. Eager rounds the floor before the correction below:
        # bf16(-2592) // 0.1 gives -25984, not -25856.
        return ops.to_dtype(
            ops.to_dtype(value, dtype, src_dtype=work, use_compute_types=False),
            work,
            src_dtype=dtype,
        )

    def remainder(dividend: object, divisor: object) -> object:
        """``fmod`` of the operands, also where it flushes subnormals: both
        are scaled by 2**64, exactly, when either is below 2**-102, which
        leaves no subnormal operand, and no subnormal remainder to scale
        back (a remainder of larger operands is a multiple of 2**-125).  A
        dividend that would overflow is left as it is: the remainder is
        then not ``fmod``'s, but as negligible beside it, and the quotient
        overflows."""
        if not flushes_subnormals:
            return ops.fmod(dividend, divisor)
        up = ops.constant(2.0**64, work)
        magnitude = ops.abs(dividend)
        tiny = ops.lt(
            ops.minimum(magnitude, ops.abs(divisor)), ops.constant(2.0**-102, work)
        )
        if isinstance(a, TensorBox):
            scaled = ops.logical_and(tiny, ops.lt(magnitude, up))
            dividend = ops.where(scaled, ops.mul(dividend, up), dividend)
        elif abs(host_number_read_in(a, dividend_dtype)) < 2.0**64:
            dividend = ops.where(tiny, ops.mul(dividend, up), dividend)
        mod = ops.fmod(dividend, ops.where(tiny, ops.mul(divisor, up), divisor))
        return ops.where(tiny, ops.mul(mod, ops.constant(2.0**-64, work)), mod)

    def inner(*loaded: object) -> object:
        values = iter(loaded)
        dividend, divisor = (
            next(values)
            if isinstance(value, TensorBox)
            else ops.constant(host_number_read_in(value, read), work)
            for value, read in ((a, dividend_dtype), (b, divisor_dtype))
        )
        if not isinstance(a, TensorBox):
            # A select below takes the dividend: a typed value, where a
            # backend's select refuses a bare number beside a float64.
            dividend = ops.to_dtype(dividend, work)
        zero = ops.constant(0.0, work)
        one = ops.constant(1.0, work)
        mod = remainder(dividend, divisor)
        # A zero divisor divides the dividend itself: the steps below pass
        # that infinity or NaN, eager's result, through.
        multiple = ops.where(ops.ne(divisor, zero), ops.sub(dividend, mod), dividend)
        # The product with the reciprocal is rounded, as eager's kernel
        # rounds it (``mul_rn``): a plain product is contracted with the
        # step below into one fma by the Triton of PyTorch 2.17's nightlies,
        # which was one off for 166 fp32 ``x // 0.1`` of the test's operands.
        if not (cuda and by_host_scalar):
            quotient = ops.div_rn(multiple, divisor)
        elif isinstance(b, TensorBox):
            quotient = ops.mul_rn(multiple, ops.div_rn(one, divisor))
        else:
            number = host_number_read_in(b, divisor_dtype)
            reciprocal = (1 / torch.tensor(number, dtype=work, device="cpu")).item()
            quotient = ops.mul_rn(multiple, ops.constant(reciprocal, work))
        negative_divisor = ops.lt(divisor, zero)
        quotient = ops.where(
            ops.logical_and(
                ops.ne(mod, zero), ops.ne(negative_divisor, ops.lt(mod, zero))
            ),
            ops.sub(quotient, one),
            quotient,
        )
        floor = rounded(ops.floor(quotient))
        floor = ops.where(
            ops.gt(ops.sub(quotient, floor), ops.constant(0.5, work)),
            rounded(ops.add(floor, one)),
            floor,
        )
        # The sign of ``a / b``: the dividend's, reversed by a negative
        # divisor (neither is a NaN, and the divisor is not zero, here).
        signed_zero = ops.copysign(zero, dividend)
        signed_zero = ops.where(negative_divisor, ops.neg(signed_zero), signed_zero)
        return ops.where(ops.ne(quotient, zero), floor, signed_zero)

    result = make_pointwise(inner)(
        *broadcast_tensors(
            *(
                to_dtype(to_dtype(value, read), work)
                for value, read in ((a, dividend_dtype), (b, divisor_dtype))
                if isinstance(value, TensorBox)
            )
        )
    )
    return to_dtype(result, dtype)


def _truncating_operands_as_eager_reads(a: object, b: object) -> tuple[object, object]:
    """The operands of a float32 or 16-bit truncating division with a Python
    number among them as eager reads it (``host_number_read_in``).

    * A divisor is the number as float32 holds it: eager's CUDA kernel
      multiplies by ``1.0f / float32(b)``, where Inductor multiplies by the
      reciprocal of the number as it stands, which is another float32 for a
      number float32 does not hold (16777217, 3.0000001, an int past a
      double).
    * An int dividend is the int read in the tensor's dtype.

    A number that the reading leaves as it is is handed on as the object it
    is; a float64 quotient reads a number as the double it is.
    """
    dtype = get_promoted_dtype(
        a, b, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    )
    if dtype not in (*_SIXTEEN_BIT_FLOATS, torch.float32):
        return a, b
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        held = host_number_read_in(b, torch.float32)
        return a, b if held == b else held
    if type(a) is int:
        held = host_number_read_in(a, dtype)
        return a if held == a else held, b
    return a, b


@register_inductor_lowering(
    [torch.ops.aten.div.Tensor_mode, torch.ops.aten.div.Scalar_mode],
    # The floor division promotes and broadcasts its operands itself (a host
    # scalar divisor is not read in the tensor's dtype), as Inductor's
    # lowering does with the operands it is handed.
    type_promotion_kind=None,
    lowering_dict=inductor_lowering_dispatch,
)
def div_mode(a: object, b: object, rounding_mode: str | None = None) -> TensorBox:
    """Inductor's ``div_mode``, except for the floor division of floats on a
    backend that computes eager's (``Backend.float_floor_division``).

    A truncating division reads a Python number as eager does first
    (``_truncating_operands_as_eager_reads``).  The true division is left
    alone: there eager's CUDA kernel multiplies by the reciprocal of the
    unrounded number, as Inductor does.
    """
    from .compile_environment import CompileEnvironment

    backend = CompileEnvironment.current().backend
    if rounding_mode == "trunc":
        a, b = _truncating_operands_as_eager_reads(a, b)
        if (
            backend.uses_triton_compiler
            and isinstance(a, TensorBox)
            and isinstance(b, (int, float))
            and a.get_dtype() in _SIXTEEN_BIT_FLOATS
            and not _on_cuda(a)
        ):
            # Keep the intermediate in fp32 through libdevice.trunc,
            # which has no 16-bit overload. XPU used a reciprocal until
            # torch-xpu-ops#5940 (PyTorch 2.16), then switched to CPU's
            # direct division. The reciprocal loses a unit for 41 / 41.
            divisor = float(b)

            def truncate(value: object) -> object:
                if (
                    CompileEnvironment.current().device.type == "xpu"
                    and not _compat.requires_torch_version("2.16")
                ):
                    reciprocal = (
                        1.0 / divisor if divisor else math.copysign(math.inf, divisor)
                    )
                    return ops.trunc(
                        ops.mul_rn(value, ops.constant(reciprocal, torch.float32))
                    )
                return ops.trunc(
                    ops.div_rn(value, ops.constant(divisor, torch.float32))
                )

            quotient = make_pointwise(truncate)(to_dtype(a, torch.float32))
            return to_dtype(quotient, a.get_dtype())
    if (
        rounding_mode != "floor"
        or (is_integer_type(a) and is_integer_type(b))
        or backend.float_floor_division is FloorDivision.INDUCTOR
    ):
        return inductor_div_mode(a, b, rounding_mode=rounding_mode)
    return _floor_divide_float(a, b, backend)


@register_inductor_lowering(
    [torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar],
    type_promotion_kind=None,
    lowering_dict=inductor_lowering_dispatch,
)
def sub(a: object, b: object, alpha: object = 1) -> TensorBox:
    """``a - alpha * b`` of floats on a CUDA device as the fma
    ``(-alpha) * b + a``.

    Eager computes ``torch.sub`` with ``alpha`` through its ``add`` kernel
    with the negated scalar, whose product the compiler fuses into the sum.
    Inductor lowers its ``add`` to that fma and its ``sub`` to a product and
    a difference, which rounds the product (``torch.rsub`` decomposes to
    ``sub``).  In fp32 and fp64:

    * a Python number ``alpha`` takes Inductor's ``add`` with the negated
      number;
    * a scalar kernel argument, which that lowering does not take, is the
      fma itself.

    For 16-bit tensors Inductor's lowering stays: it is compound, so it is
    asked again for fp32 operands (``compound_sixteen_bit_dtype``) and is
    the fp32 fma then, with the scalar unrounded.  Lowered directly, the
    16-bit ``add`` with ``alpha`` is a product and a sum that the device
    compiler may or may not fuse.

    Inductor's lowering promotes a scalar kernel argument with the operands,
    as a 0-dim fp32 tensor: the product and the difference of 0-dim 16-bit
    operands (an ``hl.grid`` element) are fp32.  They are rounded to the
    dtype, the node's.  On a CUDA device that is a compound 16-bit value,
    asked again as above; on another device it is the result.

    Integers keep Inductor's lowering, and so do the other devices apart
    from that rounding.

    On a CUDA device an int ``alpha`` that a double does not hold is the
    number eager reads (``host_number_read_in``) before any of that: its
    negation is then that number's.  Except, in a dtype other than fp32, an
    alpha past 2**63: eager wraps that one to an int64 there
    (``wrapped_by_eagers_sub``), which is not mirrored.  It keeps Inductor's
    lowering as it stands, a 16-bit one without the fp32 steps.
    """
    dtype = get_promoted_dtype(
        a, b, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    )
    if dtype in _SIXTEEN_BIT_FLOATS and isinstance(alpha, TensorBox):
        return to_dtype(inductor_sub(a, b, alpha=alpha), dtype)
    if type(alpha) is int and dtype.is_floating_point and _on_cuda(a, b):
        if dtype != torch.float32 and wrapped_by_eagers_sub(alpha):
            return inductor_sub(a, b, alpha=alpha)
        if int_past_a_double(alpha):
            alpha = host_number_read_in(
                alpha, torch.float64 if dtype == torch.float64 else torch.float32
            )
    if dtype.is_floating_point and dtype not in _SIXTEEN_BIT_FLOATS and _on_cuda(a, b):
        if isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
            if alpha != 1:
                return add(a, b, alpha=-alpha)
        elif isinstance(alpha, TensorBox):
            # Negated in the dtype of the computation: the negation of an
            # integer argument wraps at its minimum.
            return lowerings[inductor_prims.fma](b, neg(to_dtype(alpha, dtype)), a)
    return inductor_sub(a, b, alpha=alpha)


@register_inductor_lowering(
    [torch.ops.aten.var.correction],
    lowering_dict=inductor_lowering_dispatch,
)
def var_(
    # pyrefly: ignore [implicit-import]
    x: torch._inductor.ir.TensorBox,
    axis: list[int] | None = None,
    *,
    correction: float | None = None,
    keepdim: bool = False,
    # pyrefly: ignore [implicit-import]
) -> torch._inductor.ir.TensorBox:
    return var_mean_helper_(
        x,
        axis=axis,
        correction=correction,
        keepdim=keepdim,
        return_mean=False,
    )


@register_inductor_lowering(
    torch.ops.aten.var_mean.correction,
    lowering_dict=inductor_lowering_dispatch,
)
def var_mean(
    # pyrefly: ignore [implicit-import]
    x: torch._inductor.ir.TensorBox,
    axis: list[int] | None = None,
    *,
    correction: float | None = None,
    keepdim: bool = False,
    # pyrefly: ignore [implicit-import]
) -> torch._inductor.ir.TensorBox:
    return var_mean_helper_(
        x,
        axis=axis,
        correction=correction,
        keepdim=keepdim,
        return_mean=True,
    )


def _op_lowering(op: torch._ops.OpOverload) -> Callable[..., Any]:
    """The lowering of ``op`` as Helion compiles the op standing alone: the
    entry of Inductor's table, which holds Helion's overrides during a
    compile (``patch_inductor_lowerings``), with a 16-bit operand computed
    in fp32 and the result rounded once."""
    lowering = lowerings[op]
    if op in FP32_FALLBACK_OPS_UNARY:
        return lowering
    return create_fp16_to_fp32_fallback_lowering(lowering)


def _inductor_pow(a: object, b: object) -> TensorBox:
    """Inductor's own lowering of ``a ** b``."""
    result = inductor_pow(a, b)
    assert isinstance(result, TensorBox)
    return result


def _fp32_power(lowering: Callable[..., object], a: object, b: object) -> TensorBox:
    """``lowering(a, b)``, a ``pow``.  A 16-bit one is computed in fp32 from
    its operands in the dtype (a number or a host scalar rounded to it, as
    eager's kernels read a scalar) and rounded once."""
    result = create_fp16_to_fp32_fallback_lowering(lowering, include_pallas=True)(a, b)
    assert isinstance(result, TensorBox)
    return result


# The names eager's error gives the types a scalar is converted to.
_CONVERTED_TYPE_NAMES = {
    torch.float16: "c10::Half",
    torch.bfloat16: "c10::BFloat16",
    torch.float32: "float",
    torch.int8: "int8_t",
    torch.uint8: "uint8_t",
    torch.int16: "int16_t",
    torch.int32: "int",
    torch.int64: "int64_t",
}


# The integer dtypes that eager has no power for, by the name its error gives
# ("pow" not implemented for 'UInt16').
_NO_POWER_KERNEL = {
    torch.uint16: "UInt16",
    torch.uint32: "UInt32",
    torch.uint64: "UInt64",
}


def _exponent_in_dtype(
    exponent: float, dtype: torch.dtype, cuda: bool, tpu: bool = False
) -> float:
    """``exponent`` converted to ``dtype`` as eager's kernel converts a
    scalar exponent, which raises for one the dtype cannot hold
    (``x_fp16 ** 1e6``, ``x_int8 ** 300``).  Tracing does not: the op runs
    on fake tensors.  An integer tensor's exponent is converted to int64
    first: one that int64 cannot hold is refused by that name, whatever the
    tensor's dtype.  Eager has no kernel for a uint16, uint32 or uint64
    power, and nothing converts its exponent further: a literal power of
    one compiles as it did, to the product wrapped in the dtype.

    An fp32 power's exponent is converted by eager's CUDA kernel alone
    (``cuda``: whether the power is on a CUDA device).  On the CPU eager
    reads it as a double, and one beyond the largest fp32 value is an
    infinity to the kernel's fp32 ``pow``, as it is to the kernel here.
    Eager's pow on a TPU (``tpu``) converts no float exponent: a bf16 power
    by 1e39 does not raise there."""
    if dtype.is_floating_point:
        limit = torch.finfo(dtype).max
        held = (
            not math.isfinite(exponent)
            or -limit <= exponent <= limit
            or (dtype == torch.float32 and not cuda)
            or tpu
        )
    else:
        if exponent > torch.iinfo(torch.int64).max or dtype in _NO_POWER_KERNEL:
            dtype = torch.int64
        info = torch.iinfo(dtype)
        held = info.min <= exponent <= info.max
    if not held:
        name = _CONVERTED_TYPE_NAMES.get(dtype, str(dtype))
        raise RuntimeError(f"value cannot be converted to type {name} without overflow")
    return number_in_dtype(exponent, dtype)


def _only_pow(a: TensorBox, dtype: torch.dtype) -> bool:
    """Whether eager has one kernel, ``pow``, for every scalar exponent but
    0 and 1 of the power of ``a`` in ``dtype``: an fp16 power on a device
    other than CUDA.

    Eager's CUDA kernel has the table for every float dtype.  Its CPU kernel
    (``aten/src/ATen/native/cpu/PowKernel.cpp``) has it for float, double
    and bfloat16, and ``std::pow`` alone for a Half: fp16 ``x ** 0.5`` is
    +0.0 at -0.0 and +inf at -inf on the CPU, where the root, and eager on
    CUDA, give -0.0 and NaN.  The devices whose eager was not measured (a
    TPU, MPS, an XPU) take the CPU's kernels, with the kernels traced on the
    CPU."""
    return dtype == torch.float16 and not _on_cuda(a)


def carried_by_its_loop(info: NodeArgsGraphInfo, outer: torch.fx.Node) -> bool:
    """Whether the loop that runs ``info``'s graph carries the value that
    the graph reads as ``outer``, the node of the enclosing graph that is
    passed in: the loop's body assigns the name again, and the ``_phi``
    behind the loop merges ``outer`` with the loop's output.  Inside that
    loop the name holds another value in each iteration.

    The question is asked of one graph and one name.  A branch carries
    nothing: its graph runs once, and what it reads of a name is the value
    ahead of the branch, also where the branch assigns the name further
    down.  Nor does a loop that only reads the name, whatever a later loop
    or branch makes of it, and a copy that is saved ahead of a loop
    (``saved = e``) is another name, which that loop leaves alone."""
    # Imported here: both modules import this one.
    from ..language import _tracing_ops
    from .device_ir import control_flow_child_graph_ids

    for phi in outer.users:
        if phi.target is not _tracing_ops._phi or phi.args[0] is not outer:
            continue
        call = phi.args[1]
        if isinstance(call, torch.fx.Node) and call.target is operator.getitem:
            call = call.args[0]
        if (
            isinstance(call, torch.fx.Node)
            and (
                _tracing_ops.is_for_loop_target(call.target)
                or call.target is _tracing_ops._while_loop
            )
            and info.graph_id in control_flow_child_graph_ids(call)
        ):
            return True
    return False


def value_before_copies(
    node: torch.fx.Node, device_function: DeviceFunction | None = None
) -> torch.fx.Node | None:
    """The node whose value ``node`` reads: itself, or, for an argument of a
    loop's or a branch's graph (a placeholder, and the copy that
    ``_new_var`` makes of one), the node of the enclosing graph that is
    passed in.  None where the loop that runs the graph assigns the name
    again: inside that loop it is the value that the loop carries
    (``carried_by_its_loop``).  A branch's graph, and a loop that only
    reads the name, read the value ahead of them, whatever a later
    statement assigns.  None also for an argument of a graph that is none
    of ``device_function``'s or of a combine function: the helper receives
    many elements and does not name a single input. During
    lowering use the traced graphs, before there is a device function."""
    from ..language import _tracing_ops
    from .device_ir import DeviceIR
    from .device_ir import HelperFunctionGraphInfo
    from .device_ir import NodeArgsGraphInfo

    while True:
        if node.target is _tracing_ops._new_var:
            (copied,) = node.args
            assert isinstance(copied, torch.fx.Node)
            node = copied
        elif node.op == "placeholder":
            graphs = (
                DeviceIR.current().graphs
                if device_function is None
                else device_function.graph_infos()
            )
            info = next(
                (info for info in graphs if info.graph is node.graph),
                None,
            )
            if not isinstance(info, NodeArgsGraphInfo) or isinstance(
                info, HelperFunctionGraphInfo
            ):
                return None
            node = info.placeholder_to_outer_arg(node)
            if carried_by_its_loop(info, node):
                return None
        else:
            return node


def reads_a_carried_value(node: object, graph_infos: Sequence[GraphInfo]) -> bool:
    """Whether the scalar ``node`` of device code is, or is computed from, a
    value that has no one number where the statement reads it: one that a
    loop carries (``carried_by_its_loop``), through the copies that the
    loop's graph and the graphs nested in it make of the name, or the value
    of a name behind a loop or a branch that assigns it (a ``_phi``, an
    output of either).

    The graphs of ``graph_infos`` tell a carried copy from the others.  The
    symbols do not: every copy of a name has that name's symbol behind it
    (``CompilerState.float_source``), the one saved ahead of the loop, the
    one that a loop that only reads makes and the one inside the loop that
    assigns the name, and a ``while`` loop reads the name's own symbol."""
    # Imported here: both modules import this one.
    from ..language import _tracing_ops
    from .device_ir import NodeArgsGraphInfo
    from .device_ir import control_flow_child_graph_ids

    if not isinstance(node, torch.fx.Node):
        return False
    if node.op == "placeholder":
        graph = node.graph
        info = next((info for info in graph_infos if info.graph is graph), None)
        if not isinstance(info, NodeArgsGraphInfo):
            return False
        outer = info.placeholder_to_outer_arg(node)
        return carried_by_its_loop(info, outer) or reads_a_carried_value(
            outer, graph_infos
        )
    if node.op != "call_function":
        return False
    if node.target is _tracing_ops._phi:
        return True
    if node.target is operator.getitem:
        (call, _index) = node.args
        if isinstance(call, torch.fx.Node) and control_flow_child_graph_ids(call):
            return True
    return any(reads_a_carried_value(arg, graph_infos) for arg in node.args)


def names_a_carried_value(expr: sympy.Basic, graph_infos: Sequence[GraphInfo]) -> bool:
    """Whether a loop may carry a value that a symbol of ``expr`` stands for.

    A nested loop has an integer from outside as an expression only, whose symbols do not
    say which copy of a name they are.  So this asks every copy that has one of them::

        t = g
        for column in hl.grid(n):
            whole = math.ceil(t)  # another integer in each iteration
            for _ in hl.grid(2):
                out[row, column] = x[row, column] * (whole + 0.5)
            t = t + 1.0
    """
    return any(
        isinstance(value := node.meta.get("val"), (torch.SymInt, torch.SymFloat))
        and value._sympy_() in expr.free_symbols
        and reads_a_carried_value(node, graph_infos)
        for info in graph_infos
        for node in info.graph.nodes
    )


def assigned_by_both_arms(node: object, graph_infos: Sequence[GraphInfo]) -> bool:
    """Whether the scalar ``node`` of device code is, or is computed from,
    the value of a name behind a branch whose two arms assign it: the
    ``_phi`` of two outputs of one ``_if``, read where it is or through the
    copies that nested graphs make."""
    # Imported here: both modules import this one.
    from ..language import _tracing_ops
    from .device_ir import NodeArgsGraphInfo

    if not isinstance(node, torch.fx.Node):
        return False
    if node.op == "placeholder":
        graph = node.graph
        info = next((info for info in graph_infos if info.graph is graph), None)
        return isinstance(info, NodeArgsGraphInfo) and assigned_by_both_arms(
            info.placeholder_to_outer_arg(node), graph_infos
        )
    if node.op != "call_function":
        return False
    if node.target is _tracing_ops._phi:
        calls = [
            arg.args[0]
            for arg in node.args
            if isinstance(arg, torch.fx.Node) and arg.target is operator.getitem
        ]
        if (
            len(calls) == 2
            and calls[0] is calls[1]
            and isinstance(calls[0], torch.fx.Node)
            and calls[0].target is _tracing_ops._if
        ):
            return True
    return any(assigned_by_both_arms(arg, graph_infos) for arg in node.args)


def float_power_by_a_scalar_of_both_arms(node: torch.fx.Node) -> bool:
    """Whether ``node`` is a float power of a tensor by a float scalar that
    both arms of a branch of the device loop assign (``if c: e = a`` /
    ``else: e = b``, then ``x ** e``).

    Eager's kernel for a float power is another one for an exponent of 0.5
    or -0.5 (``pow_tensor_scalar``), and which value the name has is the
    branch's to say when the kernel runs: the lowering computes ``pow`` for
    both.  A backend that compiled no read of such a name before it compiled
    this one refuses the power (``Backend.pre_inductor_lowering``); one that
    compiled the form keeps its ``pow``."""
    from .device_ir import DeviceIR

    if node.target is not torch.ops.aten.pow.Tensor_Scalar:
        return False
    result = node.meta["val"]
    scalar = node.args[1]
    return (
        isinstance(result, torch.Tensor)
        and result.dtype.is_floating_point
        and isinstance(scalar, torch.fx.Node)
        and isinstance(scalar.meta["val"], torch.SymFloat)
        and assigned_by_both_arms(scalar, DeviceIR.current().graphs)
    )


def settled_by_the_config(scalar: torch.fx.Node) -> bool:
    """Whether the node ``scalar`` is a float of the config in device code:
    a tunable that the device loop declares, a copy of one, or a number that
    the loop computes from such values alone.  The host function has no
    variable for one, and the kernel that is generated for a config holds
    its number.

    A value that a loop carries is none, whatever it was ahead of the loop,
    and neither is the value of a name behind a loop or a branch that
    assigns it (``reads_a_carried_value``).  A copy that is made anywhere
    else is the config's number: ahead of the statement that assigns the
    name again, in a loop or a branch that only reads the name, and in a
    branch ahead of its own assignment.

    The answer is for a node of the device IR that is being built, whose
    graphs tell a carried copy from the others.  A scalar that is retyped
    for one config afterwards, on that config's copy of the graphs
    (``specialize_selected_tunable_types`` prepares its lowering again), is
    no such node, and keeps the lowering it had: False."""
    from .compile_environment import CompileEnvironment
    from .device_ir import DeviceIR
    from .device_ir import tls

    if not getattr(tls, "device_irs", None):
        return False
    value = scalar.meta["val"]
    if not isinstance(value, torch.SymFloat) or reads_a_carried_value(
        scalar, DeviceIR.current().graphs
    ):
        return False
    host = HostFunction.current()
    expr = host.compiler_state.float_source_expr(value._sympy_())
    origins = host.expr_to_origin
    declared: set[sympy.Basic] = set()
    for tunable in CompileEnvironment.current().tunable_values.values():
        symbol = tunable._sympy_()
        if symbol not in origins:
            declared |= symbol.free_symbols
    return bool(expr.free_symbols) and expr.free_symbols <= declared


def _config_difference(
    scalar: torch.fx.Node,
    value: torch.SymFloat,
    constant: float,
    converted_to: torch.dtype | None,
    config: Config,
) -> float:
    """``p - constant`` under ``config`` for ``p``, the float of the config
    that the node ``scalar`` holds (``settled_by_the_config``), converted to
    ``converted_to`` first when that is a dtype.

    ``p`` is the number that the kernel's statements compute, by Python's
    arithmetic in their order (``config_scalar_value``), and the difference
    is made here, of two doubles.  The expression of ``p`` minus the
    constant would not do: sympy combines the constants of a sum, so
    ``h + 0.4 - 0.5`` is ``h - 0.09999999999999998`` to it, which is no zero
    where ``h + 0.4`` is 0.5 (``h = 0.1``), and is zero for an ``h`` whose
    sum is the double below 0.5.  Where the graph does not give the number
    (an operation that ``config_scalar_value`` does not know), ``p`` is the
    value of its expression, the number that the kernel's code holds."""
    # Imported here: both modules import this one.
    from .device_function import DeviceFunction
    from .inductor_lowering import config_scalar_value

    host = HostFunction.current()
    try:
        graph_infos = DeviceFunction.current().graph_infos()
    except NoCurrentFunction:
        graph_infos = host.device_ir.graphs
    number = config_scalar_value(scalar, config, graph_infos)
    if not isinstance(number, (int, float)):
        expr = host.compiler_state.float_source_expr(value._sympy_())
        assert isinstance(expr, sympy.Expr)
        number = host.resolve_tunable_expr(expr, config)
        if not isinstance(number, (int, float)):
            # No number under this config: no row of the table.
            return math.nan
    number = float(number)
    if converted_to is not None:
        number = number_in_dtype(number, converted_to)
    return number - constant


def _exponent_minus(
    constant: float, converted_to: torch.dtype | None = None
) -> sympy.Expr | None:
    """``p - constant`` for the scalar exponent ``p`` of the power being
    lowered, where the double of ``p`` is known outside the device code, or
    None where it is not (an integer, a value that the device loop computes
    from a tile's bounds or from an argument, a value that a loop carries or
    that a loop or a branch has assigned: ``reads_a_carried_value``).  A
    copy that the device loop makes anywhere else (``q = p``) is the scalar
    it copies.  With ``converted_to``, the difference of ``p``
    converted to that dtype, as eager converts a scalar exponent for the
    rows of 2, 3 and -2.

    - A value of the config that device code reads
      (``settled_by_the_config``; ``p = hl.register_tunable(...)`` in the
      loop, ``p + 0.4`` there): the difference is a number of the kernel's
      code for a config, computed when that code is generated from the
      value that the statements compute (``_config_difference``).
    - A host float (an argument of the kernel, host arithmetic on one, a
      tunable declared before the loop): the difference is a scalar that the
      host computes.  One difference serves every power of the kernel that
      asks for it.  Of the double only: converted to a dtype below fp64,
      the device's value is the one to compare.

    A float argument reaches the device code rounded to fp32, and eager
    compares the double: 0.5000000001 is no 0.5 to it.  The difference of
    two doubles is zero only when they are equal, and a nonzero one stays
    nonzero in fp32."""
    # Imported here: this module is imported while ``type_info`` loads, and
    # ``device_ir`` imports it.
    from .device_ir import DeviceIR
    from .type_info import host_float_operation

    node = V.graph.current_node
    if node is None or node.target is not torch.ops.aten.pow.Tensor_Scalar:
        return None
    scalar = node.args[1]
    if not isinstance(scalar, torch.fx.Node):
        return None
    value = scalar.meta["val"]
    if not isinstance(value, torch.SymFloat):
        return None
    host = HostFunction.current()
    if settled_by_the_config(scalar):
        return host.config_number(
            functools.partial(
                _config_difference, scalar, value, float(constant), converted_to
            )
        )
    if converted_to not in (None, torch.float64):
        return None
    if reads_a_carried_value(scalar, DeviceIR.current().graphs):
        return None
    value = host.compiler_state.float_source(value)
    expr = value._sympy_()
    info = host.expr_to_origin.get(expr)
    if info is None or not info.origin.is_host():
        return None
    wanted = ScalarArithmeticOrigin(ast.Sub, (info.origin, float(constant)))
    for symbol, known in host.expr_to_origin.items():
        if isinstance(symbol, sympy.Symbol) and known.origin == wanted:
            return symbol
    difference = host_float_operation(ast.Sub, (value, float(constant)))
    if difference is None:
        return None
    symbol = difference._sympy_()
    assert isinstance(symbol, sympy.Symbol)
    return symbol


def _host_exponent_power(a: TensorBox, b: TensorBox, dtype: torch.dtype) -> TensorBox:
    """``a ** b`` for a scalar ``b`` that has its value when the kernel
    runs, such as an argument of the kernel: the kernel computes the kernels
    of eager's table beside ``pow`` and selects by the scalar, in eager's
    order.  0 needs no row: ``pow(x, 0)`` is one for every ``x``.  Where
    eager's only kernel is ``pow`` (``_only_pow``), so is the kernel's.

    The roots of 0.5 and -0.5 differ from ``pow`` at -0.0 and at -inf, so
    selecting one takes the scalar's double, which the host has for a host
    scalar and the kernel's code for a value of the config
    (``_exponent_minus``).  The device has a scalar in fp32, where a
    double beside 0.5 is 0.5: a scalar that the device loop computes from a
    tile's bounds or from an argument keeps ``pow`` there, as it had.  Its
    other rows agree with ``pow`` at every special value."""
    if _only_pow(a, dtype):
        return _fp32_power(_inductor_pow, a, b)
    eq = lowerings[torch.ops.aten.eq.Scalar]
    reciprocal = _op_lowering(torch.ops.aten.reciprocal.default)
    base = to_dtype(a, dtype)
    square = inductor_mul(base, base)
    device = base.get_device()
    assert device is not None
    half = _exponent_minus(0.5)

    def equals(constant: float, converted: bool) -> TensorBox:
        """Whether the exponent is ``constant``: the scalar as it is, or
        converted to the dtype, which is what eager tests for 2, 3 and -2."""
        # The double, or its conversion, compared outside the device code.
        difference = (
            half
            if constant == 0.5
            else _exponent_minus(constant, dtype if converted else None)
        )
        if difference is not None:
            zero = ir.IndexingConstant(
                index=difference, dtype=torch.float32, device=device
            )
            return eq(ir.ExpandView.create(zero, list(base.get_size())), 0)
        if not converted or dtype == torch.float64:
            return eq(b, constant)
        # A 16-bit exponent is compared in fp32, which holds its value:
        # Inductor rounds the number of a 16-bit comparison with a tensor of
        # its own, which has no value in a bind without the device.
        exponent = to_dtype(b, dtype)
        if dtype in _SIXTEEN_BIT_FLOATS:
            exponent = to_dtype(exponent, torch.float32)
        return eq(exponent, constant)

    rows: list[tuple[float, bool, object]] = [(1, False, base)]
    if half is not None:
        rows += [
            (0.5, False, _op_lowering(torch.ops.aten.sqrt.default)(base)),
            (-0.5, False, _op_lowering(torch.ops.aten.rsqrt.default)(base)),
        ]
    rows += [
        (-1, False, reciprocal(base)),
        (2, True, square),
        (3, True, inductor_mul(square, base)),
        (-2, True, reciprocal(square)),
    ]
    result = _fp32_power(_inductor_pow, a, b)
    for constant, converted, value in reversed(rows):
        result = where(equals(constant, converted), value, result)
        assert isinstance(result, TensorBox)
    return result


def power_keeps_eagers_steps(node: torch.fx.Node) -> bool:
    """Whether ``node`` is a power of a 16-bit tensor whose lowering
    (``pow_tensor_scalar``) is eager's kernel step for step, several steps in
    the tensor's dtype, which the rule for compound operations of 16-bit
    floats (``compound_sixteen_bit_dtype``) leaves as they are:

    - ``x ** 3`` and ``x ** -2``, by the exponent converted to the dtype, as
      eager reads it: its kernel multiplies ``base * base * base`` and
      divides ``1 / (base * base)`` in the dtype, two roundings each;
    - a power by a scalar value of the kernel, which computes those kernels
      beside ``pow`` and selects by the value (``_host_exponent_power``).

    Any other power by a literal is eager's ``pow``, which the power's own
    lowering computes in fp32 and rounds once (``_fp32_power``)."""
    result = node.meta.get("val")
    if (
        node.target is not torch.ops.aten.pow.Tensor_Scalar
        or len(node.args) < 2
        or not isinstance(result, torch.Tensor)
        or result.dtype not in _SIXTEEN_BIT_FLOATS
    ):
        return False
    exponent = node.args[1]
    if isinstance(exponent, torch.fx.Node):
        return True
    return isinstance(exponent, (int, float)) and number_in_dtype(
        exponent, result.dtype
    ) in (3, -2)


def power_multiplies_as_eager(node: torch.fx.Node) -> bool:
    """Whether ``node`` is a float power by a literal on a row of eager's
    table that multiplies (``pow_tensor_scalar``): ``x ** 2``, ``x ** 3``
    and ``x ** -2``, by the exponent converted to the dtype.  Eager's kernel
    rounds each product there to the tensor's dtype (``base * base * base``,
    ``1.0 / (base * base)``), where its ``pow``, the kernel of every other
    exponent, rounds once.

    An fp16 power on a device other than CUDA has no table: it is ``pow``
    (``_only_pow``)."""
    from .inductor_lowering import functional_target

    result = node.meta.get("val")
    if (
        functional_target(node) is not torch.ops.aten.pow.Tensor_Scalar
        or len(node.args) < 2
        or not isinstance(result, torch.Tensor)
        or not result.dtype.is_floating_point
        or (result.dtype == torch.float16 and result.device.type != "cuda")
    ):
        return False
    exponent = node.args[1]
    return (
        isinstance(exponent, (int, float))
        and not isinstance(exponent, bool)
        and -4 < exponent < 4
        and number_in_dtype(exponent, result.dtype) in (2, 3, -2)
    )


def _integer_power_dtype(promoted: torch.dtype) -> torch.dtype:
    """The dtype of the integer power being lowered: the node's.

    ``promoted`` is what Inductor makes of the operands, and it is the
    node's dtype but for a scalar of the kernel (an argument, a size) beside
    an operand without dims (an ``hl.grid`` element).  The scalar reaches
    the lowering as a 0-dim tensor, an int64 one for an int, and Inductor
    promotes two 0-dim operands as it promotes two tensors: an int8 element
    and an int argument to int64.  Eager takes a Python number beside a
    tensor for the tensor's dtype, whatever the tensor's dims, and that is
    the dtype the node is typed with.  The power is computed in it: its
    products wrap as that dtype does, also for an operation that reads the
    power before it is stored (``(x[i] ** n) // 2``)."""
    node = V.graph.current_node
    typed = None if node is None else node.meta.get("val")
    if (
        is_integer_dtype(promoted)
        and isinstance(typed, torch.Tensor)
        and is_integer_dtype(typed.dtype)
    ):
        return typed.dtype
    return promoted


@register_inductor_lowering(
    [torch.ops.aten.pow.Tensor_Scalar],
    type_promotion_kind=None,
    lowering_dict=inductor_lowering_dispatch,
)
def pow_tensor_scalar(a: TensorBox, b: object) -> TensorBox:
    """``a ** b`` for a scalar exponent, computed by the kernel eager picks.

    Eager has no one function for a power with a scalar exponent
    (``aten/src/ATen/native/Pow.cpp`` and ``cuda/PowKernel.cu``).  It picks
    by the exponent: 0 fills with ones and 1 copies; 0.5, -0.5 and -1 run
    the sqrt, rsqrt and reciprocal kernels; then, on the exponent converted
    to the tensor's dtype, 2 is ``x * x``, 3 is ``x * x * x``, -2 is
    ``1 / (x * x)``, and anything else is ``pow``.  The kernels are not the
    same function as ``pow`` of that exponent: ``rsqrt`` gives -inf for -0.0
    and NaN for -inf where ``pow(x, -0.5)`` gives +inf and +0.0, and they
    round differently.  An integer tensor takes a non-negative integer
    exponent only, and multiplies.

    The table is that of eager's CUDA kernel, and of its CPU kernel for
    fp32, fp64 and bf16.  On a device other than CUDA an fp16 power has no
    kernel but ``pow`` (``_only_pow``), and an fp32 power takes an exponent
    beyond the largest fp32 value (``_exponent_in_dtype``).

    Inductor's lowering has a table of its own: 0.5 is ``sqrt``, an integer
    below 32 in magnitude multiplies out (of the reciprocal when negative),
    and the rest is ``ops.pow``.  This lowering follows eager's table.  A
    row that is another op's kernel goes through the lowering of that op, so
    it is computed as the op is (a 16-bit one in fp32, rounded once), and so
    is a 16-bit ``pow``, from its operands in the dtype.  The rows on which
    the two tables agree are left to Inductor's lowering (0, 1, 2, 3 and
    the literal exponents of integer tensors).  The other integer literals
    below 32 in magnitude, which Inductor multiplies out, are eager's
    ``pow``, as every exponent outside its table is: a product chain rounds
    at each product, up to 45 ulps off the one rounding of ``pow``
    (``x ** -31``).  Inductor has no integer power by a scalar that is no
    literal: an integer tensor by one is eager's kernel
    (``_integer_power``), in the node's dtype (``_integer_power_dtype``),
    and a bool tensor by a bool one is the tensor or ones.
    """
    dtype = _integer_power_dtype(
        get_promoted_dtype(
            a, b, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
        )
    )
    if dtype.is_complex:
        return _inductor_pow(a, b)
    if not dtype.is_floating_point:
        if isinstance(b, int):
            # Eager's checks.  Tracing does not make them: the op runs on
            # fake tensors, whose power takes any exponent.
            if b < 0:
                raise RuntimeError(_NEGATIVE_INTEGER_POWER)
            if b not in (0, 1):
                _exponent_in_dtype(b, dtype, _on_cuda(a), _on_tpu(a))
            return _inductor_pow(a, b)
        if is_integer_dtype(dtype):
            # A scalar that has its value when the kernel runs: eager's
            # checks of it are the host function's (``check_scalar_operand``,
            # which refuses one for a dtype that has no power; a bool comes
            # here for such a dtype too, an exponent of 0 or 1, which eager
            # copies or fills).
            assert isinstance(b, TensorBox)
            return _integer_power(a, b, dtype)
        if dtype == torch.bool and isinstance(b, TensorBox):
            # A bool tensor by a bool that is no literal (an argument of the
            # kernel, or one that the device loop computes on a backend that
            # takes it): eager's rows for 1 and for 0, the tensor and ones.
            result = where(b, a, True)
            assert isinstance(result, TensorBox)
            return result
        return _inductor_pow(a, b)
    if isinstance(b, TensorBox):
        return _host_exponent_power(a, b, dtype)
    if not isinstance(b, (int, float)) or b in (0, 1):
        return _inductor_pow(a, b)
    a = to_dtype(a, dtype)
    # Without the table (an fp16 power on a device other than CUDA) the
    # literals -2, -1, 2 and 3 are Inductor's products, as they were, and
    # every other literal is ``pow``.  That includes -0.5, as it was, and
    # 0.5, which Inductor's lowering makes a root: eager's ``pow`` there is
    # +0.0 at -0.0 and +inf at -inf (``_only_pow``).
    table = not _only_pow(a, dtype)
    reciprocal = _op_lowering(torch.ops.aten.reciprocal.default)
    if table:
        if b == 0.5:
            return _op_lowering(torch.ops.aten.sqrt.default)(a)
        if b == -0.5:
            return _op_lowering(torch.ops.aten.rsqrt.default)(a)
        if b == -1:
            return reciprocal(a)
    # The other rows read the exponent converted to the dtype.
    exponent = _exponent_in_dtype(b, dtype, _on_cuda(a), _on_tpu(a))
    if table and exponent == -2:
        return reciprocal(inductor_mul(a, a))
    # Inductor's products where eager's table multiplies too (1 is exact):
    # 2 and 3, by the converted exponent.  Without the table the literals
    # -2, -1, 2 and 3 are Inductor's products, as they were.  Every other
    # literal is eager's ``pow``, which rounds once: an integer of 4 to 31
    # or -3 to -31, which Inductor would multiply out, by squares, each
    # product rounded (fp32 ``x ** 8`` of 0.7 was 0.05764799937605858 for
    # eager's 0.05764800310134888, and ``x ** -31`` up to 45 ulps off); a
    # literal that only the conversion makes an integer (fp16
    # ``x ** 4.001``), which without the table holds for 1, 2 and 3 as well
    # (fp16 ``x ** 3.0005`` off CUDA); and one that the conversion makes
    # zero (``x ** 1e-50``): Inductor's power by 0 is a fill with ones that
    # reads no tensor, where the ``pow`` has the shape of its base on every
    # backend.
    if (table and exponent in (1, 2, 3)) or (
        not table and float(b).is_integer() and -3 < b < 4
    ):
        return _inductor_pow(a, int(exponent))
    if isinstance(b, int) and not -(2**63) <= b < 2**63:
        # A backend may hold an integer constant in 64 bits, where this
        # literal wraps (``x ** 2**63`` was ``x ** -2**63``).  Eager converts
        # the exponent to the tensor's dtype: pass the float it converts to.
        b = float(b)
    return _fp32_power(pow_native, a, b)


_NEGATIVE_INTEGER_POWER = "Integers to negative integer powers are not allowed."
# Eager's error for a bool tensor with an int that int64 cannot hold: such an
# int is a uint64 scalar, and a bool tensor takes the scalar's dtype.
_BOOL_WITH_UINT64 = (
    "Promotion for uint16, uint32, uint64 types is not supported, attempted to "
    "promote Bool and UInt64"
)

# ``node.meta`` key: the checks of host scalars that the node asks the host
# function to make before the launch (``HostScalarCheck``).
HOST_SCALAR_CHECKS = "host_scalar_checks"
# A scale whose overflow must be reported at the use, because only the
# device knows whether the operation executes.
DEVICE_SCALE_CHECK = "device_scale_check"
# A scale whose value itself depends on the running program.
DEVICE_SCALE = "device_scale"
# A device alpha that only the original Inductor lowering can take.
INDUCTOR_ALPHA = "inductor_alpha"
# ``node.meta`` key: the scalar of an integer power that is a host value
# and has no check, a base (``n ** x``, a bool's too) or a bool exponent: a
# ``HostScalarCheck`` of it without a condition, which gets the sizes of the
# known loops around the power (``reached``), through branches as well,
# for ``refuse_replaced_power_scalars``.
INTEGER_POWER_SCALAR = "integer_power_scalar"


def _refuse_power_without_a_kernel(dtype: torch.dtype) -> None:
    """Eager's error for a power in ``dtype`` when it has no kernel for it
    (``x_uint16 ** y_uint16``: "pow" not implemented for 'UInt16'), for the
    powers that this lowering lets compile: a tensor exponent and a number
    base.  A literal exponent compiled before, to the product wrapped in
    the dtype, and keeps doing so."""
    if dtype in _NO_POWER_KERNEL:
        raise NotImplementedError(
            f"\"pow\" not implemented for '{_NO_POWER_KERNEL[dtype]}'"
        )


_SCALE_OPERATIONS: dict[object, str] = {
    operator.add: "({} + {})",
    operator.sub: "({} - {})",
    operator.mul: "({} * {})",
    operator.truediv: "({} / {})",
    operator.floordiv: "({} // {})",
    operator.mod: "({} % {})",
    operator.pow: "({} ** {})",
    operator.and_: "({} & {})",
    operator.or_: "({} | {})",
    operator.xor: "({} ^ {})",
    operator.lshift: "({} << {})",
    operator.rshift: "({} >> {})",
    operator.neg: "(-{})",
    operator.pos: "(+{})",
    operator.abs: "abs",
    math.floor: "floor",
    math.ceil: "ceil",
    math.trunc: "trunc",
    round: "round",
    torch.sym_float: "({} * 1.0)",
}


@dataclasses.dataclass(frozen=True, eq=False)
class ScaleExpression:
    """A scale computed on scalar operands, in FX order. SymPy may have
    combined the constants and cancelled a rounding step."""

    target: object
    operands: tuple[ScaleExpression | sympy.Expr | int | float, ...]
    floating: bool

    @property
    def operation(self) -> str:
        return _SCALE_OPERATIONS[self.target]

    @property
    def rounding(self) -> bool:
        return self.target in (math.ceil, math.floor, math.trunc) or (
            self.target is round and len(self.operands) == 1
        )

    @functools.cached_property
    def free_symbols(self) -> set[sympy.Basic]:
        return {
            symbol
            for arg in self.operands
            if isinstance(arg, (sympy.Expr, ScaleExpression))
            for symbol in arg.free_symbols
        }


def scalar_operation_args(node: torch.fx.Node) -> tuple[object, ...]:
    # SymFloat traces round(x) as round(x, None). Keep round(x, n)
    # distinct: it returns a float, even when n is zero.
    if node.target is round and node.args[1:] == (None,):
        return node.args[:1]
    return node.args


def scale_expression(
    source: torch.fx.Node, *, tunable_floats: set[sympy.Basic] | None = None
) -> ScaleExpression | sympy.Expr | None:
    """Follow copies inside the arithmetic as well as copies of the result.

    During tracing the parent graph is incomplete. Only replay integer
    arithmetic on direct roundings of tunables or their invariant copies.
    """
    from ..language import _tracing_ops
    from ..language.tunable_ops import _get_tunable
    from .device_ir import _traced_expr

    @functools.cache
    def read(node: torch.fx.Node) -> ScaleExpression | sympy.Expr | None:
        if tunable_floats is not None:
            value = node.meta.get("val")
            if node.target in (_get_tunable, _tracing_ops._new_var) and isinstance(
                value, torch.SymFloat
            ):
                if value._sympy_() in tunable_floats:
                    state = HostFunction.current().compiler_state
                    return _traced_expr(state.float_source(value))
                return None
            if not isinstance(value, torch.SymInt) or node.target not in (
                math.ceil,
                math.floor,
                math.trunc,
                round,
                operator.add,
                operator.sub,
                operator.mul,
                operator.neg,
            ):
                return None
            original = node
        else:
            original = value_before_copies(node)
            if original is None or original.target is _tracing_ops._phi:
                return None
        # Keep the printer's proof of a dynamic power. Preserve both
        # operands of decimal rounding for host replay and range checks.
        operands = scalar_operation_args(original)
        if original.target in _SCALE_OPERATIONS and (
            original.target is not operator.pow
            or (isinstance(original.args[1], int) and original.args[1] >= 0)
        ):
            args = []
            for value in operands:
                if isinstance(value, torch.fx.Node):
                    value = read(value)
                    if value is None:
                        return None
                elif not isinstance(value, (int, float)):
                    return None
                args.append(value)
            return ScaleExpression(
                original.target,
                tuple(args),
                isinstance(original.meta["val"], (float, torch.SymFloat)),
            )
        expr = _traced_expr(original)
        if expr is None:
            return None
        host = HostFunction.current()
        if original.target is _tracing_ops._get_symnode and not isinstance(
            expr, (sympy.Symbol, sympy.Number)
        ):
            # Nested graphs capture integers by expression. We have lost
            # the FX steps, including which copy of a carry they read.
            info = host.expr_to_origin.get(expr)
            if info is None or not info.origin.is_host():
                return original.meta.get(_tracing_ops.TUNABLE_INTEGER)
        resolved = host.compiler_state.float_source_expr(expr)
        assert isinstance(resolved, sympy.Expr)
        return resolved

    return read(source)


def _check_device_scale_arithmetic(root: ScaleExpression, dtype: torch.dtype) -> None:
    """Bound integer steps in FX order, before SymPy can cancel them.

    Only the final conversion can report eager's overflow. A wider
    intermediate can feed a perfectly valid quotient, so trapping on it
    would also be wrong. Never use a runtime argument's hint.
    """
    from .compile_environment import CompileEnvironment
    from .device_ir import DeviceIR
    from .variable_origin import TensorSizeOrigin
    from .variable_origin import TileBeginOrigin

    env = CompileEnvironment.current()
    origins = HostFunction.current().expr_to_origin
    noncanonical = DeviceIR.current().noncanonical_task_origin_block_ids
    checked = (operator.add, operator.sub, operator.mul, operator.neg, operator.abs)

    @functools.cache
    def bound(arg: ScaleExpression | sympy.Expr | float) -> int | None:
        # An upper bound on the magnitude of an integer, or None for floats.
        if isinstance(arg, float):
            return None
        if isinstance(arg, (int, sympy.Integer)):
            if not -(2**63) <= int(arg) < 2**63:
                raise env.backend.unsupported("an integer scale operand outside int64")
            return abs(int(arg))
        if isinstance(arg, sympy.Symbol):
            if symbol_is_type(arg, (SymT.FLOAT, SymT.UNBACKED_FLOAT)):
                return None
            info = origins.get(arg)
            if (
                info is not None
                and isinstance(info.origin, TileBeginOrigin)
                and info.origin.block_id not in noncanonical
            ):
                extent = env.block_sizes[info.origin.block_id].size
                if isinstance(extent, int):
                    return abs(extent)
                if isinstance(extent, torch.SymInt):
                    info = origins.get(extent._sympy_())
            # _resolve_index_widths bounds input sizes by the index dtype.
            if (
                info is not None
                and isinstance(info.origin, TensorSizeOrigin)
                and info.fake_value in env.input_sources
                and not env.wide_empty_grid
            ):
                return torch.iinfo(env.index_dtype).max
            return 2**63
        if not isinstance(arg, ScaleExpression):
            raise env.backend.unsupported("an unproved expression in a device scale")

        a = bound(arg.operands[0])
        b = bound(arg.operands[1]) if len(arg.operands) == 2 else None
        op = arg.target
        if op is round and len(arg.operands) > 1:
            # A unary device round cannot reproduce Python round(x, n).
            # Arguments have already been checked, including wide division.
            raise env.backend.unsupported("decimal rounding in a device scale")
        if arg.floating:
            # Python rounds an integer quotient once. Widening each
            # operand first is exact only up to 2**53.
            if (
                op is operator.truediv
                and a is not None
                and b is not None
                and max(a, b) > 2**53
            ):
                raise env.backend.unsupported("a device scale dividing wide integers")
            return None
        if arg is root and (arg.rounding or is_integer_dtype(dtype) and op in checked):
            # These operations already have exact checks at the point of use.
            return None

        if a is not None:
            if op in (operator.add, operator.sub, operator.mul):
                assert b is not None
                a = a * b if op is operator.mul else a + b
            elif op in (operator.pow, operator.lshift, operator.rshift):
                n = arg.operands[1]
                if not isinstance(n, int) or not 0 <= n < 64:
                    raise env.backend.unsupported(
                        "an unbounded power or shift in a device scale"
                    )
                if op is operator.pow:
                    a = a**n
                elif op is operator.lshift:
                    a <<= n
            elif op in (operator.and_, operator.or_, operator.xor):
                return 2**63
            elif op is operator.mod and a < 2**63:
                return b
            # A right shift, //, abs or a change of sign cannot increase
            # the magnitude. Exclude INT64_MIN, including MIN // -1.
            if a < 2**63:
                return a
        raise env.backend.unsupported(
            "a device scale whose arithmetic may overflow int64"
        )

    bound(root)


class DeviceScale(NamedTuple):
    dtype: torch.dtype
    message: str
    expression: ScaleExpression | None


class HostScalarCheck(NamedTuple):
    """A check that eager makes on a scalar operand when an op is called.
    Device code cannot raise, so the host function does, before the launch:
    a RuntimeError of ``message`` when ``failure`` holds, a Python condition
    on ``{scalar}``, which stands for ``scalar`` (an expression over host
    symbols) as the host function names it.

    Eager raises when it reaches the op, so the check is made for an op
    that the host function knows the launch to reach
    (``device_ir.settle_host_scalar_checks``): one in loops whose sizes the
    host function has, when each of them (``reached``) is positive.  Under a
    branch of the device loop, or in a loop whose range the device loop
    computes, the host function cannot tell: the check is dropped there, or,
    with a ``refusal``, the kernel is refused with it as what the backend
    does not support. A scale can instead signal overflow on the device,
    at the operation itself (``DEVICE_SCALE_CHECK``)."""

    scalar: sympy.Expr | ScaleExpression
    failure: str
    message: str
    refusal: str = ""
    reached: tuple[sympy.Expr, ...] = ()
    scale_dtype: torch.dtype | None = None


def check_scale(node: torch.fx.Node, scalar: object, dtype: torch.dtype) -> None:
    """Check alpha or value in the dtype that eager converts it to.

    Only record checks on the original graph. The host raises when it
    knows the operation will be reached, otherwise the device checks it.
    """
    from .compile_environment import CompileEnvironment
    from .device_ir import DeviceIR
    from .device_ir import tls
    from .variable_origin import BlockSizeOrigin

    if dtype is torch.bool or not getattr(tls, "device_irs", None):
        return
    # Both CUDA and XPU convert alpha to opmath_t and value to
    # acc_type_device. CPU add checks alpha in the tensor dtype.
    accelerator = node.meta["val"].device.type in ("cuda", "xpu")
    if dtype in _SIXTEEN_BIT_FLOATS and (
        accelerator or node.target is not torch.ops.aten.add.Tensor
    ):
        dtype = torch.float32
    elif (
        accelerator
        and node.target is not torch.ops.aten.add.Tensor
        and is_integer_dtype(dtype)
    ):
        dtype = torch.int64

    value = scalar
    expr = None

    name = _CONVERTED_TYPE_NAMES.get(dtype, str(dtype))
    message = f"value cannot be converted to type {name} without overflow"

    if isinstance(scalar, torch.fx.Node):
        value = scalar.meta.get("val")
        if isinstance(
            value, (torch.SymInt, torch.SymFloat)
        ) and not reads_a_carried_value(scalar, DeviceIR.current().graphs):
            expr = scale_expression(scalar)
        if dtype is torch.float64 and isinstance(expr, sympy.Expr):
            return
        host = HostFunction.current()
        env = CompileEnvironment.current()
        if expr is None or not all(
            symbol in env.tunable_symbols
            or host.is_host_scalar_expr(symbol)
            or (
                (info := host.expr_to_origin.get(symbol)) is not None
                and isinstance(info.origin, BlockSizeOrigin)
            )
            for symbol in expr.free_symbols
        ):
            try:
                if expr is None:
                    # A carry can already be infinite or wrapped before
                    # the operation first sees it.
                    raise env.backend.unsupported(
                        "a loop-carried or unreplayable scale"
                    )
                if isinstance(expr, ScaleExpression):
                    _check_device_scale_arithmetic(expr, dtype)
            except exc.BackendUnsupported:
                # Inductor accepts some symbolic alpha operands, including
                # integer add. Keep those kernels on their original path.
                # Its addcmul and addcdiv require a constant value.
                if node.target is not torch.ops.aten.add.Tensor:
                    raise
                # Checking a wrapped intermediate's result can trap on a
                # valid alpha. Recording a DeviceScale would also bypass
                # the backend's fp64 replay of rounded tunables.
                node.meta[INDUCTOR_ALPHA] = True
                return
            node.meta[DEVICE_SCALE] = DeviceScale(
                dtype, message, expr if isinstance(expr, ScaleExpression) else None
            )
            return
    elif dtype is torch.float64 or type(value) not in (int, float):
        return

    if is_integer_dtype(dtype):
        bounds = torch.iinfo(dtype)
        low, upper = bounds.min, bounds.max + 1
        # c10 permits negative integers of the same magnitude to wrap
        # into an unsigned destination, including -255 for uint8.
        if not dtype.is_signed and isinstance(value, (int, torch.SymInt)):
            low = -bounds.max
        if isinstance(value, (int, float)) and low <= value < upper:
            return
        # The exclusive bound remains exact even for a float beside int64.
        failure = f"not ({low} <= ({{scalar}}) < {upper})"
    elif dtype is torch.float64:
        # The double itself fits. The expression can still fail, e.g.
        # floor(NaN) in a branch that only the device can evaluate.
        failure = "False"
    elif dtype.is_floating_point:
        limit = torch.finfo(dtype).max
        if (
            isinstance(value, torch.SymInt)
            and limit >= 2**64
            and not isinstance(expr, ScaleExpression)
        ):
            return
        if isinstance(value, (int, float)) and (
            not math.isfinite(value) or abs(value) <= limit
        ):
            return
        # A float infinity or NaN converts without overflow.
        failure = (
            f"{limit!r} < ({{scalar}}) < 1e309 or -1e309 < ({{scalar}}) < {-limit!r}"
        )
    else:
        return
    if expr is None:
        # Even a bad literal is harmless inside an empty loop.
        expr, failure = sympy.Integer(0), "True"
    node.meta[HOST_SCALAR_CHECKS] = [
        HostScalarCheck(expr, failure, message, scale_dtype=dtype)
    ]


def check_scalar_operand(node: torch.fx.Node) -> None:
    """Eager's checks of the scalar operand of a power that is no literal,
    for ``node``, an ``aten.pow.Tensor_Scalar`` (``x ** n``) or an
    ``aten.pow.Scalar`` (``n ** x``).

    Eager converts a scalar exponent to the dtype of the power and raises
    for one that the dtype cannot hold ("value cannot be converted to type
    c10::Half without overflow"); of an integer tensor's exponent it
    refuses, before that, a negative one ("Integers to negative integer
    powers are not allowed.") and one that int64 cannot hold.  A tensor
    exponent has none of the checks, and a scalar base wraps or converts as
    a tensor operand does, except under a bool tensor, where eager refuses
    a base that int64 cannot hold (``_BOOL_WITH_UINT64``).  A literal is
    checked when the kernel is compiled (``pow_tensor_scalar``,
    ``pow_tensor_exponent``).  A scalar that the host function has when the
    kernel is called (an argument, a value computed before the device
    loops, a size) is checked there: the node records the checks
    (``HOST_SCALAR_CHECKS``).

    A scalar that the device loop computes is no such value, also when it
    computes it from arguments (``x ** (n + 1)``): the kernel does that
    arithmetic in the device types of its operands, where it can wrap
    (Triton passes an int argument that fits as int32), and the host
    function would check another value than the kernel has.  An integer
    power with such an operand is refused, exponent or base, a bool that the
    loop computes too (``x ** (n + n > 0)``); a float power by one is
    computed without the check, as it was.  The same holds for a
    power by an argument where the host function cannot tell whether the
    power is reached (under a branch of the device loop, in a loop whose
    range the device loop computes).  A bool tensor by a bool that the loop
    computes has none of the checks: its power is the tensor or ones by
    that bool, refused on a backend on which the form never compiled
    (``Backend.refuses_bool_power_by_loop_bool``) and lowered so on the
    others, where it compiled.  A tunable that the device loop
    declares is not computed there: it is a value of the config, and the
    host function checks a float power by one for the config it launches.
    An integer power of a dtype that
    eager has no kernel for (``_NO_POWER_KERNEL``) is refused with a scalar
    value: eager's answer depends on the value."""
    from .compile_environment import CompileEnvironment
    from .device_ir import DeviceIR
    from .device_ir import _traced_expr

    result = node.meta["val"]
    is_exponent = node.target is torch.ops.aten.pow.Tensor_Scalar
    scalar = node.args[1 if is_exponent else 0]
    if not (isinstance(result, torch.Tensor) and isinstance(scalar, torch.fx.Node)):
        return
    dtype = result.dtype
    value = scalar.meta["val"]
    graphs = DeviceIR.current().graphs
    if isinstance(value, torch.SymFloat) and not reads_a_carried_value(scalar, graphs):
        # A copy of a host float that the device loop makes (``q = p``) is
        # the host float; one that a loop carries, or the name behind a loop
        # or a branch that assigns it, is a scalar that the device loop
        # computes.
        value = HostFunction.current().compiler_state.float_source(value)
    integer = is_integer_dtype(dtype)
    # A bool tensor to a bool is the tensor or ones (``pow_tensor_scalar``),
    # selected by the bool, and eager has no check of it: one that the
    # device loop computes is refused where the form never compiled, by the
    # backend's word.
    selected = dtype == torch.bool and is_exponent
    # An fp64 power holds every float.
    if not (integer or selected or dtype in (*_SIXTEEN_BIT_FLOATS, torch.float32)):
        return
    # A bool is an exponent or a base of 0 or 1.  Eager has none of the
    # checks below for it, and fills or copies for such an exponent at the
    # dtypes without a power too (a bool base of one of them raises eager's
    # error in the lowering, ``pow_tensor_exponent``).
    flag = isinstance(value, (bool, torch.SymBool))
    if dtype in _NO_POWER_KERNEL and not flag:
        # Eager has no power for the dtype, and its answer for a scalar that
        # has its value when the kernel runs depends on that value: it
        # returns for an exponent of 0 or 1 and for a base of 1, and checks
        # a negative exponent before it looks for a kernel.
        raise CompileEnvironment.current().backend.unsupported(
            "a power of a uint16, uint32 or uint64 tensor with a scalar value "
            "of the kernel, such as an argument, as its exponent or base. "
            "PyTorch has no power for these dtypes: it raises for every "
            "exponent but 0 and 1 and every base but 1. Convert the tensor "
            "(`x.to(torch.int64) ** n`)"
        )
    # The scalar as the trace has it (a comparison of a step argument with
    # 1 replaces the argument by its value in the shape environment).
    traced = _traced_expr(value)
    expr = traced if traced is not None else sympy.sympify(value)
    info = HostFunction.current().expr_to_origin.get(expr)
    if expr.free_symbols and (info is None or not info.origin.is_host()):
        # A tunable that the device loop declares is no value that the loop
        # computes: it is a value of the config, which the host function
        # has for the config it launches (``HostFunction.sympy_expr``), so a
        # float power by one is checked as a host scalar's is.
        tunable = any(
            expr == declared._sympy_()
            for declared in CompileEnvironment.current().tunable_values.values()
        )
        if selected:
            backend = CompileEnvironment.current().backend
            if tunable or not backend.refuses_bool_power_by_loop_bool:
                return
            raise backend.unsupported(
                "a power of a bool tensor by a bool that is computed in the "
                "device loop (`x ** (n + n > 4)`). The power is the tensor or "
                "ones by that bool, which this backend lowers for a bool "
                "that the kernel has before the loop. Compute the bool "
                "before the loop (`flag = n + n > 4`)"
            )
        if not integer:
            if not tunable:
                return
        elif is_exponent:
            raise CompileEnvironment.current().backend.unsupported(
                "a power of an integer tensor by a scalar that is computed in "
                "the device loop (`x ** tile.begin`, `x ** (n + 1)`). PyTorch "
                "raises for a negative scalar exponent and for one that the "
                "tensor's dtype cannot hold, which device code cannot do, and "
                "the device loop computes the scalar in the device types of "
                "its operands, where it can wrap. Compute the scalar before "
                "the loop (`m = n + 1`), or write the exponent as a tensor "
                "(`x ** torch.full_like(x, n)`): a tensor exponent has no "
                "such errors, a negative one gives 1, -1 or 0"
            )
        else:
            raise CompileEnvironment.current().backend.unsupported(
                "an integer power of a scalar that is computed in the device "
                "loop (`(n + 1) ** x`). The device loop computes the scalar in "
                "the device types of its operands, where it can wrap before "
                "the power converts it. Compute the scalar before the loop "
                "(`m = n + 1`)"
            )
    if selected:
        return
    exponent = node.args[1]
    if (
        integer
        and not (flag or is_exponent)
        and isinstance(exponent, torch.fx.Node)
        and isinstance(by := exponent.meta["val"], torch.Tensor)
        and by.dtype == torch.bool
    ):
        # ``n ** x_bool`` of an int ``n``: every other tensor wraps the
        # base.  A float base is a float power, which eager computes with
        # the base converted (``1e19 ** x_bool`` is 1e19 or 1).
        node.meta[HOST_SCALAR_CHECKS] = [
            HostScalarCheck(
                expr,
                f"{{scalar}} > {torch.iinfo(torch.int64).max}",
                _BOOL_WITH_UINT64,
                "an integer power of a scalar argument by a bool tensor under "
                "a branch of the device loop (`if`, `while`) or in a loop "
                "whose range is computed there or whose step is no number. "
                "PyTorch raises for a base that int64 cannot hold when the "
                "power is reached, which the host function cannot tell "
                "before the launch. Convert the tensor "
                "(`n ** x.to(torch.int64)`), whose power wraps any base",
            )
        ]
        return
    if integer and (flag or not is_exponent):
        # Eager has no check of a base or of a bool exponent, but the
        # device code computes with it: one that the shape environment
        # replaced by its value at the first call, or a loop extent around
        # it, is refused as an exponent's is.
        node.meta[INTEGER_POWER_SCALAR] = HostScalarCheck(expr, "", "")
    if flag or not is_exponent:
        return
    name = _CONVERTED_TYPE_NAMES.get(dtype, str(dtype))
    overflow = f"value cannot be converted to type {name} without overflow"
    if integer:
        # Under a branch, or in a loop whose range the device loop computes, the
        # host function cannot tell whether the power is reached, and the kernel
        # has no value for an exponent that eager refuses there.
        refusal = (
            "a power of an integer tensor by a scalar argument under a branch of "
            "the device loop (`if`, `while`) or in a loop whose range is "
            "computed there or whose step is no number. PyTorch raises for a "
            "negative scalar exponent and for one that the tensor's dtype cannot "
            "hold when the power is reached, which the host function cannot tell "
            "before the launch. Write the exponent as a tensor "
            "(`x ** torch.full_like(x, n)`): a tensor exponent has no such "
            "errors, a negative one gives 1, -1 or 0"
        )
        # Eager's order: a negative exponent, then one that int64 cannot hold
        # (the scalar is converted to it first, and named by it), then one that
        # the tensor's dtype cannot hold.
        wide = torch.iinfo(torch.int64).max
        checks = [
            HostScalarCheck(expr, "{scalar} < 0", _NEGATIVE_INTEGER_POWER, refusal),
            HostScalarCheck(
                expr,
                f"{{scalar}} > {wide}",
                "value cannot be converted to type int64_t without overflow",
                refusal,
            ),
        ]
        limit = torch.iinfo(dtype).max
        if limit < wide:
            too_large = f"{{scalar}} > {limit}"
            checks.append(HostScalarCheck(expr, too_large, overflow, refusal))
    else:
        device = result.device.type
        if device == "tpu" or (dtype == torch.float32 and device != "cuda"):
            # Eager's CUDA kernel alone converts an fp32 power's exponent
            # (``_exponent_in_dtype``): on the CPU it takes any double.  Eager's
            # pow on a TPU converts no float exponent.
            return
        # No refusal: where the host function cannot tell whether the power
        # is reached, the check is dropped, and the power is computed as it
        # was before it had one.
        limit = torch.finfo(dtype).max
        if isinstance(value, (int, torch.SymInt)):
            if limit > torch.iinfo(torch.int64).max:
                # No integer argument is beyond a bf16 or an fp32 power.
                return
            failure = f"{{scalar}} > {int(limit)} or {{scalar}} < {-int(limit)}"
        else:
            # An infinity converts, and so does a NaN.  The condition names
            # no builtin (``abs``, ``float``): an argument of the kernel may
            # have its name.  1e309 is how Python writes an infinity.
            failure = (
                f"{limit!r} < {{scalar}} < 1e309 or -1e309 < {{scalar}} < {-limit!r}"
            )
        checks = [HostScalarCheck(expr, failure, overflow)]
    node.meta[HOST_SCALAR_CHECKS] = checks


def _integer_power(a: object, b: TensorBox, dtype: torch.dtype) -> TensorBox:
    """``a ** b`` in the integer ``dtype`` as eager's kernel computes it
    (``powi``, ``aten/src/ATen/native/Pow.h``), from operations that every
    backend renders.

    Both operands are in ``dtype``: a tensor is converted, and a number
    base is given as the dtype holds it.  A non-negative exponent squares
    and multiplies over its bits, and the products wrap as the dtype does.
    A negative exponent gives 1 for a base of 1, 1 or -1 by the exponent's
    parity for a base of -1, and 0 for every other base.

    The squares of a number base are computed here and are constants of the
    kernel.  Each constant is converted to ``dtype`` in the kernel: a
    backend may hold an integer constant as a Python number, which neither
    wraps nor has the width of an int64 element.  So is an operand without
    dimensions, which may be an argument of the kernel: the launch passes it
    in a type of its own (Triton an int that fits as int32), whatever the
    int64 that it has here.
    """

    def loader(
        box: TensorBox, scalar: bool
    ) -> Callable[[Sequence[sympy.Expr]], object]:
        load = box.make_loader()
        return (lambda index: ops.to_dtype(load(index), dtype)) if scalar else load

    def in_dtype(box: TensorBox) -> tuple[TensorBox, bool]:
        scalar = not box.get_size()
        return (box if scalar else to_dtype(box, dtype)), scalar

    # A bool exponent is 0 or 1: one bit, and never negative.
    signed = dtype.is_signed and b.get_dtype() != torch.bool
    exponent_box, exponent_is_scalar = in_dtype(b)
    # The bits of a non-negative exponent.
    bits = torch.iinfo(dtype).bits - (1 if dtype.is_signed else 0)
    if b.get_dtype() == torch.bool:
        bits = 1
    squares: list[int] = []
    load_base = None
    if isinstance(a, TensorBox):
        base_box, base_is_scalar = in_dtype(a)
        # pyrefly: ignore [bad-unpacking]
        base_box, exponent_box = broadcast_tensors(base_box, exponent_box)
        load_base = loader(base_box, base_is_scalar)
    else:
        assert isinstance(a, int)
        squares.append(a)
        while len(squares) < bits:
            squares.append(wrapped_integer(squares[-1] ** 2, dtype))
    load_exponent = loader(exponent_box, exponent_is_scalar)
    device = exponent_box.get_device()
    assert device is not None

    def power(index: Sequence[sympy.Expr]) -> object:
        def constant(value: int) -> object:
            return ops.to_dtype(ops.constant(value, dtype), dtype)

        exponent = remaining = load_exponent(index)
        zero, one = constant(0), constant(1)
        base = square = None if load_base is None else load_base(index)
        result = parity = None
        for bit in range(bits):
            if base is None and squares[bit] == 1:
                # Every later square is one too.
                break
            if bit:
                remaining = ops.bitwise_right_shift(remaining, one)
            if base is None and squares[bit] == 0:
                # Every later square is zero too: one more bit of the
                # exponent makes the power zero.
                result = ops.where(
                    ops.ne(remaining, zero), zero, one if result is None else result
                )
                break
            if base is None:
                factor = constant(squares[bit])
            else:
                if bit:
                    square = ops.mul(square, square)
                factor = square
            bit_is_set = ops.ne(ops.bitwise_and(remaining, one), zero)
            if result is None:
                parity = bit_is_set
                result = ops.where(bit_is_set, factor, one)
            else:
                result = ops.where(bit_is_set, ops.mul(result, factor), result)
        if result is None:
            # A base that the dtype holds as 1 (257 to an int8 tensor) has
            # no bit to select by: ones, written over the exponent, so that
            # the value has the exponent's shape on every backend.
            result = ops.bitwise_or(ops.bitwise_and(exponent, zero), one)
        if not signed:
            return result
        # A negative exponent, by the base.
        if base is None:
            if squares[0] in (-1, 0, 1):
                # The products are eager's results: 1 or -1 by the lowest
                # bit, 0 for an exponent that is not zero, and 1.
                return result
            inverse = zero
        else:
            minus_one = constant(-1)
            inverse = ops.where(
                ops.eq(base, one),
                one,
                ops.where(
                    ops.eq(base, minus_one), ops.where(parity, minus_one, one), zero
                ),
            )
        return ops.where(ops.lt(exponent, zero), inverse, result)

    return ir.Pointwise.create(
        device=device,
        dtype=dtype,
        inner_fn=power,
        ranges=list(exponent_box.get_size()),
    )


@register_inductor_lowering(
    _TENSOR_EXPONENT_POWERS,
    type_promotion_kind=None,
    lowering_dict=inductor_lowering_dispatch,
)
def pow_tensor_exponent(a: object, b: TensorBox) -> TensorBox:
    """``a ** b`` for a tensor exponent.  An integer power is eager's kernel
    (``_integer_power``): Inductor has none and falls back to ATen, which a
    kernel cannot call.  Eager has no power of two bool operands.  Every
    other power keeps Inductor's lowering, and so does a literal base of 1,
    which Inductor fills with ones.  ``True`` is a base of 1 as well: it is
    lowered here, to ones written over the exponent.  The dtype of an
    integer power is the node's (``_integer_power_dtype``)."""
    dtype = _integer_power_dtype(
        get_promoted_dtype(
            a, b, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
        )
    )
    if dtype == torch.bool:
        raise NotImplementedError("\"pow\" not implemented for 'Bool'")
    if (
        type(a) is int
        and a > torch.iinfo(torch.int64).max
        and b.get_dtype() == torch.bool
    ):
        # Every other tensor wraps such a base.
        raise RuntimeError(_BOOL_WITH_UINT64)
    if not (isinstance(a, int) and a == 1):
        # Eager fills for a base that is the number 1, also at the dtypes
        # that have no power.  It refuses ``True`` there, which compiled
        # before this lowering (Inductor's fill with ones) and keeps
        # compiling.
        _refuse_power_without_a_kernel(dtype)
    if is_integer_dtype(dtype) and not (type(a) is int and a == 1):
        if isinstance(a, int):
            # The base as the dtype holds it: 300 is 44 to an int8 tensor,
            # and ``True`` is 1.
            a = wrapped_integer(a, dtype)
        return _integer_power(a, b, dtype)
    return _inductor_pow(a, b)
