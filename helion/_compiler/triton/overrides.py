"""HelionTritonOverrides -- subclass of Inductor's TritonOverrides."""

from __future__ import annotations

import torch
from torch._inductor import config as inductor_config
from torch._inductor.codegen.triton import TritonOverrides
from torch._inductor.codegen.triton import triton_compute_type
from torch._inductor.utils import device_supports_fp64
from torch._inductor.utils import triton_type
from torch._inductor.virtualized import V
from torch._prims_common import Number
from torch._prims_common import is_integer_dtype

from ..._utils import next_power_of_2
from ...language._decorators import is_api_func
from ...language._tracing_ops import _get_symnode
from ...language._tracing_ops import symnode_value
from ..compile_environment import CompileEnvironment
from ..compile_environment import _symint_sympy_expr
from ..device_function import DeviceFunction
from ..device_function import find_block_size_symbols
from ..host_function import HostFunction
from ..inductor_lowering_extra import in_place_overload
from ..inductor_lowering_extra import keeps_negative_nan_literal
from .backend import _FP8

# Tile coordinates and metadata of a canonical, zero-origin traversal.
_NON_NEGATIVE_TILE_FUNCS = frozenset(
    {
        "tile_index",
        "tile_begin",
        "tile_end",
        "tile_id",
        "tile_count",
        "tile_block_size",
    }
)


def _static_integer(value: object) -> int | None:
    """The integer the code computes for ``value`` under the config: a
    constant, or a symbolic value that ``config_value`` evaluates, such as
    ``tile.block_size * 64``. None when it stays dynamic."""
    if isinstance(value, torch.fx.Node):
        if value.target is _get_symnode:
            value = symnode_value(value)
        else:
            value = value.meta.get("val")
            # Another scalar prints a reduction dim's symbol as the dim's
            # extent (``user_sympy_expr``), not its chunk or padded size.
            if isinstance(value, torch.SymInt):
                block_ids = find_block_size_symbols(_symint_sympy_expr(value))[0]
                if any(
                    CompileEnvironment.current().block_sizes[block_id].reduction
                    for block_id in block_ids.values()
                ):
                    return None
    if isinstance(value, int):
        return value
    if isinstance(value, torch.SymInt):
        return CompileEnvironment.current().config_value(
            value, DeviceFunction.current().config
        )
    return None


# The integer dtypes that Triton promotes to int32 beside an int32 value.
_NARROWER_THAN_INT32 = frozenset({torch.int8, torch.uint8, torch.int16, torch.uint16})
# The float dtypes whose ``ldexp`` is scaled in float64.
_NARROWER_THAN_FLOAT64 = frozenset({torch.float16, torch.bfloat16, torch.float32})


def _is_provably_non_negative(
    node: torch.fx.Node,
    _visited: frozenset[torch.fx.Node] = frozenset(),
) -> bool:
    """Check if an FX node produces a provably non-negative integer value.

    Recognized non-negative sources:
    - Tile API calls on a canonical traversal from zero
    - ``prims.iota`` whose emitted lanes are nonnegative in its output dtype
    - ``aten.div.Tensor_mode`` (floordiv) with non-negative dividend AND
      positive divisor: result >= 0
    - ``aten.remainder`` with non-negative dividend AND positive divisor:
      result >= 0

    Uses a visited set to guard against cycles in the FX graph.
    """
    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return False
    if node in _visited:
        return False
    visited = _visited | {node}

    target = node.target
    name = getattr(target, "__name__", "")

    # An index in a tile starting at a negative offset can itself be negative.
    if is_api_func(target) and name in _NON_NEGATIVE_TILE_FUNCS:
        tile = node.args[0]
        size = tile.meta.get("val") if isinstance(tile, torch.fx.Node) else tile
        if not isinstance(size, (int, torch.SymInt)):
            return False
        block_id = CompileEnvironment.current().get_block_id(size)
        return (
            block_id is not None
            and block_id
            not in HostFunction.current().device_ir.noncanonical_task_origin_block_ids
        )

    # Iota also supports signed offsets and increments.
    if target is torch.ops.prims.iota.default:
        length_arg = node.args[0]
        logical_length = (
            length_arg.meta.get("val")
            if isinstance(length_arg, torch.fx.Node)
            else length_arg
        )
        if isinstance(logical_length, torch.SymInt):
            env = CompileEnvironment.current()
            block_id = env.resolve_block_id(logical_length)
            if block_id is not None and env.block_sizes[block_id].reduction:
                # A rolled iota reuses the absolute reduction index. The
                # configured chunk does not bound later iterations.
                return False
        length = _static_integer(length_arg)
        start = _static_integer(node.kwargs.get("start", 0))
        step = _static_integer(node.kwargs.get("step", 1))
        result = node.meta.get("val")
        if (
            length is None
            or length < 1
            or start is None
            or step is None
            or not isinstance(result, torch.Tensor)
            or not is_integer_dtype(result.dtype)
        ):
            return False
        last = start + step * (next_power_of_2(length) - 1)
        return (
            min(start, last) >= 0 and max(start, last) <= torch.iinfo(result.dtype).max
        )

    # floordiv / remainder: non-negative when dividend >= 0 AND divisor > 0
    if target in (torch.ops.aten.div.Tensor_mode, torch.ops.aten.remainder.Scalar):
        if len(node.args) >= 2:
            dividend, divisor = node.args[0], node.args[1]
            result = node.meta.get("val")
            if (
                isinstance(dividend, torch.fx.Node)
                and isinstance(result, torch.Tensor)
                and _is_provably_non_negative(dividend, visited)
                and _is_provably_positive_divisor(divisor, result.dtype)
            ):
                return True

    return False


def _is_provably_positive_divisor(node: object, dtype: torch.dtype) -> bool:
    """Prove the sign of the integer that the division actually consumes."""
    value = _static_integer(node)
    return (
        value is not None
        and is_integer_dtype(dtype)
        and 0 < value <= torch.iinfo(dtype).max
    )


# The bit pattern of -nan in each float compute type.
_NEGATIVE_NAN_BITS = {
    "tl.float32": ("tl.uint32", 0xFFC00000),
    "tl.float64": ("tl.uint64", 0xFFF8000000000000),
}


_COMPARES_WITH_A_NUMBER = frozenset(
    getattr(torch.ops.aten, name).Scalar
    for name in ("eq", "ne", "lt", "le", "gt", "ge")
)


def _is_the_operation(written: object, operation: object) -> bool:
    """Whether ``written``, the operation that the tracer recorded for a node
    (its ``original_aten``), is ``operation``.  By their schemas: the tracer
    records a copy of the operation, and under some PyTorch builds a copy of
    an operation is another object."""
    return (
        isinstance(written, torch._ops.OpOverload)
        and isinstance(operation, torch._ops.OpOverload)
        and written._schema == operation._schema
    )


def compared_fp8_number(value: bool | float, dtype: torch.dtype) -> float | None:
    """The value to write, as an fp32 constant, for the number ``value`` that
    the node being lowered compares a tensor of the fp8 ``dtype`` with, or
    None when the constant is another one.

    Eager converts the number to the tensor's dtype and compares that value:
    0.3 is 0.3125, and the conversion saturates (1e9, and for
    ``float8_e4m3fn``, which has no infinity, an infinity too, are 448.0).
    The value is that conversion's, made by torch; fp32 holds it exactly.
    Triton compiles a constant of an fp8 dtype only for a value that the
    dtype holds, so the number itself could not be written.

    Only for a compare that the kernel's author wrote, as the operation or
    as its in-place method (``v.eq_(0.3)``, which the trace decomposes into
    the compare: the node's ``original_aten`` is the method).  A compare that
    a decomposition wrote for another operation means the number as it is
    (``torch.isposinf`` is ``x == inf``, and no ``float8_e4m3fn`` value is
    an infinity): its node's ``original_aten`` is that operation, and it
    keeps Inductor's constant.
    """
    node = V.current_node
    if dtype not in _FP8 or not isinstance(node, torch.fx.Node):
        return None
    compare = node.target
    if (
        not isinstance(compare, torch._ops.OpOverload)
        or compare not in _COMPARES_WITH_A_NUMBER
    ):
        return None
    written = node.meta.get("original_aten")
    if not _is_the_operation(written, compare) and not _is_the_operation(
        written, in_place_overload(compare)
    ):
        return None
    tensor = node.args[0]
    compared = tensor.meta.get("val") if isinstance(tensor, torch.fx.Node) else None
    if not isinstance(compared, torch.Tensor) or compared.dtype is not dtype:
        return None
    # On the CPU, whatever the default device is: the conversion is the
    # host's, and a device that holds no values could not make it.
    number = torch.tensor(value, dtype=torch.float64, device="cpu")
    return number.to(dtype).to(torch.float32).item()


def stored_fp8_number(value: object, dtype: torch.dtype) -> float | None:
    """The float to write for the number ``value`` that the kernel stores
    into a tensor of the fp8 ``dtype``, or None to write the value as it is.

    Triton stores a float into an fp8 tensor and no integer (``cannot
    cast``), and it converts the float through fp32: a number beside a tie
    of two values of the dtype, nearer to the tie than fp32 tells, is
    rounded twice.  Eager stores a number within the dtype's finite values
    as the value of the dtype that the number converts to, rounded once,
    which is the float written here; fp32 holds it exactly, and Triton
    compiles a constant that the dtype holds.  The conversion is the
    installed PyTorch's: 2.13 and 2.14 convert a float64 through fp32
    themselves, and the float written under them is their value.

    A number past the largest finite value stays as it is written: eager
    refuses to store it (``value cannot be converted to type
    c10::Float8_e4m3fn without overflow``).  PyTorch 2.13 and 2.14 store
    what a tensor's conversion gives instead, which is what the kernel
    stores for a float that stays written; an integer that stays written
    does not compile.  An infinity and a NaN stay as they are written too,
    and so does a number that is not written in the kernel (an argument),
    whose value is not known here."""
    if dtype not in _FP8 or type(value) not in (int, bool, float):
        return None
    assert isinstance(value, (int, float))
    # False for a NaN as well.
    if not abs(value) <= torch.finfo(dtype).max:
        return None
    # On the CPU, whatever the default device is (``compared_fp8_number``).
    number = torch.tensor(value, dtype=torch.float64, device="cpu")
    return number.to(dtype).to(torch.float32).item()


class HelionTritonOverrides(TritonOverrides):
    """Helion Triton op overrides.

    Inherits all expression generation from Inductor's TritonOverrides.
    """

    @staticmethod
    def _shaped_constant(
        value: bool | float, dtype: torch.dtype, shape: list[int]
    ) -> str:
        number = compared_fp8_number(value, dtype)
        if number is not None:
            return TritonOverrides._shaped_constant(number, torch.float32, shape)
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
    def _node_dtype() -> torch.dtype | None:
        """The dtype of the tensor that the node being lowered computes."""
        node = V.current_node
        val = node.meta.get("val") if node is not None else None
        return val.dtype if isinstance(val, torch.Tensor) else None

    @staticmethod
    def _can_simplify_div() -> bool:
        """Check if the current floordiv/remainder can use simple ``//``/``%``.

        Returns True when the dividend is provably non-negative (derived from
        tile indices or prior non-negative arithmetic) AND the divisor is
        positive in the selected integer dtype.

        When both conditions hold, Triton's truncation ``//`` equals Python's
        floor ``//``, and Triton's ``%`` equals Python's ``%``.
        """
        node = V.current_node
        if node is None or len(node.args) < 2:
            return False
        dtype = HelionTritonOverrides._node_dtype()
        if dtype is None or dtype.is_floating_point:
            return False
        dividend, divisor = node.args[0], node.args[1]
        return (
            isinstance(dividend, torch.fx.Node)
            and _is_provably_non_negative(dividend)
            and _is_provably_positive_divisor(divisor, dtype)
        )

    @staticmethod
    def _narrow_quotient_dtype() -> torch.dtype | None:
        """The dtype of the floor division being lowered where Inductor's
        sequence for it computes an int32 and the quotient is narrower: an
        int8, uint8, int16 or uint16 one of operands that Inductor divides
        in that dtype.  Otherwise None.

        The sequence writes its constants 0 and 1 as int32, and its selects,
        differences and sum with them promote a narrower operand.  An int32
        or wider operand keeps its dtype.

        An element (a value without a dim) beside a symbolic integer, a
        loop's index or an int argument, is not such a quotient: Inductor
        promotes the two to int64 before the sequence divides them, which is
        the listed gap of every such operation (``KNOWN_GAPS.md``,
        ``integer-element-with-a-symbolic-int-computed-in-int64``).  A
        symbolic bool beside an element is declared a bool, which leaves the
        pair the element's dtype: that quotient is one.
        """
        node = V.current_node
        dtype = HelionTritonOverrides._node_dtype()
        if node is None or dtype not in _NARROWER_THAN_INT32:
            return None
        operands = [
            arg.meta["val"] for arg in node.args[:2] if isinstance(arg, torch.fx.Node)
        ]
        by_a_symbolic_integer = any(
            isinstance(value, (int, torch.SymInt)) and not isinstance(value, bool)
            for value in operands
        )
        of_an_element = all(
            value.ndim == 0 for value in operands if isinstance(value, torch.Tensor)
        )
        if by_a_symbolic_integer and of_an_element:
            return None
        return dtype

    @staticmethod
    def floordiv(a: str, b: str) -> str:
        """Floor division of integers.

        Triton's ``//`` is truncation division, which equals floor division
        when both operands are non-negative.  Emits ``a // b`` directly
        then, instead of Inductor's defensive sequence that handles negative
        operands and division-by-zero.

        That sequence computes the quotient of operands narrower than int32
        as an int32 (``_narrow_quotient_dtype``).  A store wraps it to the
        buffer's dtype, but an operation that reads it first, a shift, a
        comparison or another division, computed with a number that did not
        wrap: ``((x // 1) + 100) >> 1`` was 100 for an int8 100, where eager
        has -28.  The quotient is converted to its dtype, which wraps it as
        eager's division in that dtype does.
        """
        if HelionTritonOverrides._can_simplify_div():
            return f"{a} // {b}"
        quotient = TritonOverrides.floordiv(a, b)
        dtype = HelionTritonOverrides._narrow_quotient_dtype()
        if dtype is not None:
            return f"tl.cast({quotient}, {triton_type(dtype)})"
        return quotient

    @staticmethod
    def ldexp(x: str, n: str) -> str:
        """``x * 2**n`` for a float ``x`` and an integer ``n``.

        libdevice has ``ldexp`` for a float32 and for a float64 operand, and
        Inductor hands it the operand as it is.  Triton refused a kernel
        with a float16 or a bfloat16 one, and the float32 function does not
        scale a subnormal operand: on a B200 it returns twice the operand
        whatever the exponent is (2.8e-45 for 1.4e-45, where eager has
        1.4e-45 * 2**n, a zero or an infinity only for an exponent past the
        dtype's).  The float64 function scales every operand.

        An operand narrower than float64 is scaled in float64 and the result
        rounded once to its dtype, which is what eager's scaling of the
        value gives: float64 holds the operand and every scaled value that
        the dtype rounds to something other than a zero or an infinity.

        The bfloat16 result is rounded through float32, which holds every
        scaled value that is not below bfloat16's numbers: that is one
        rounding as well, and Triton's CPU interpreter has no other
        conversion to bfloat16.

        A device without float64 keeps Inductor's text, which is what it
        had.
        """
        dtype = HelionTritonOverrides._node_dtype()
        if (
            dtype is None  # for the type checker: no member of the set
            or dtype not in _NARROWER_THAN_FLOAT64
            or not device_supports_fp64(CompileEnvironment.current().device)
        ):
            return TritonOverrides.ldexp(x, n)
        scaled = f"libdevice.ldexp(tl.cast({x}, tl.float64), {n}.to(tl.int32))"
        if dtype == torch.bfloat16:
            scaled = f"tl.cast({scaled}, tl.float32)"
        return f"tl.cast({scaled}, {triton_type(dtype)})"

    @staticmethod
    def mod(x: str, y: str) -> str:
        """C remainder; IEEE ``fmod`` for floats.

        Triton's float ``%`` rounds an exact multiple to +0 where ``fmod``
        (and eager) keep the dividend's sign, e.g. ``-1.5 % 0.5``.
        """
        dtype = HelionTritonOverrides._node_dtype()
        if dtype is not None and dtype.is_floating_point:
            return f"libdevice.fmod({x}, {y})"
        return TritonOverrides.mod(x, y)

    @staticmethod
    def sqrt(x: str) -> str:
        """The correctly rounded root.

        Inductor renders it as ``tl.sqrt_rn``, which takes fp32 only: Triton
        refused a kernel with an fp64 root ("Expected dtype ['fp32'] but got
        fp64").  ``tl.sqrt`` takes fp64, and is ``sqrt.rn.f64`` there (for
        fp32 it is the approximate ``sqrt.approx.ftz.f32``).
        """
        if HelionTritonOverrides._node_dtype() == torch.float64:
            return f"tl.sqrt({x})"
        return TritonOverrides.sqrt(x)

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

    @classmethod
    def pow(cls, a: str, b: str) -> str:  # type: ignore[override]
        """Power lowering for Helion's string AST operands.

        Inductor's ``TritonOverrides.pow`` queries ``get_dtype_handler().pow(a, b)``,
        which expects ``CSEVariable`` operands and raises ``AssertionError:
        expected non-str arg`` on the string expressions Helion's
        ``GenerateASTFromInductor`` passes.  Resolve the output dtype from
        ``V.current_node`` instead, emit ``libdevice.pow`` in float32/float64
        (casting operands with ``tl.cast`` so both tensors and scalar literals
        work), and cast back to narrower floating dtypes when needed.
        """
        node = V.current_node
        assert node is not None, "HelionTritonOverrides.pow requires V.current_node"
        val = node.meta.get("val")
        assert isinstance(val, torch.Tensor), (
            f"HelionTritonOverrides.pow expected Tensor val, got {type(val)}"
        )
        result_dtype = val.dtype
        assert not is_integer_dtype(result_dtype), (
            f"ops.pow does not support integer result dtype {result_dtype}"
        )
        pow_dtype = torch.float64 if result_dtype == torch.float64 else torch.float32
        if pow_dtype == torch.float64 and not device_supports_fp64(
            CompileEnvironment.current().device
        ):
            pow_dtype = torch.float32
            result_dtype = torch.float32
        pow_triton_type = triton_type(pow_dtype)

        def _cast(arg: object) -> str:
            if isinstance(arg, Number):
                return cls.constant(arg, pow_dtype)
            return f"tl.cast({arg}, {pow_triton_type})"

        result = f"libdevice.pow({_cast(a)}, {_cast(b)})"
        if result_dtype != pow_dtype:
            result = f"tl.cast({result}, {triton_type(result_dtype)})"
        return result
