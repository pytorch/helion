"""HelionTritonOverrides -- subclass of Inductor's TritonOverrides."""

from __future__ import annotations

import ast
import functools
import math
import operator
from typing import TYPE_CHECKING
from typing import NamedTuple

import sympy
import torch
from torch._inductor.codegen.simd import constant_repr
from torch._inductor.codegen.triton import TritonOverrides
from torch._inductor.codegen.triton import maybe_upcast_float32
from torch._inductor.codegen.triton import triton_compute_type
from torch._inductor.utils import device_supports_fp64
from torch._inductor.utils import triton_type
from torch._inductor.virtualized import V
from torch._prims_common import Number
from torch._prims_common import is_integer_dtype

from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_function import ConstExprArg
from ..device_function import DeviceFunction
from ..inductor_lowering_extra import in_place_overload
from ..inductor_lowering_extra import int_past_a_double
from ..inductor_lowering_extra import keeps_negative_nan_literal
from ..inductor_lowering_extra import scalar_operation_args
from ..inductor_lowering_extra import value_before_copies
from ..scalar_expressions import OrderedFloat
from ..scalar_expressions import mixed_tunable_float
from .backend import _FP8

if TYPE_CHECKING:
    from collections.abc import Callable

# The integer dtypes that Triton promotes to int32 beside an int32 value.
_NARROWER_THAN_INT32 = frozenset({torch.int8, torch.uint8, torch.int16, torch.uint16})
# These dtypes read integer constants through fp32 and scale ldexp in fp64.
_NARROWER_THAN_FLOAT64 = frozenset({torch.float16, torch.bfloat16, torch.float32})


# The dtypes whose exp is computed in fp32 (fp16 and bf16 are upcast for it).
_FAST_EXP_DTYPES = frozenset({torch.float32, torch.float16, torch.bfloat16})

_ROUNDINGS: dict[object, str] = {
    math.ceil: "ceil",
    math.floor: "floor",
    math.trunc: "trunc",
    round: "nearbyint",
}


_CONSTEXPR_BINARY: dict[object, str] = {
    operator.add: "+",
    operator.sub: "-",
    operator.mul: "*",
    operator.truediv: "/",
    operator.floordiv: "//",
    operator.mod: "%",
    operator.pow: "**",
    operator.and_: "&",
    operator.or_: "|",
    operator.xor: "^",
    operator.lshift: "<<",
    operator.rshift: ">>",
}


def _negative_zero_test(fn: DeviceFunction) -> str:
    """Test the sign of a constexpr result before Triton converts it."""
    from .inline_triton_ops import inline_module_names

    name = fn.reserve_module_helper_name(
        "_helion_negative_zero",
        "_helion_negative_zero_",
        _negative_zero_test,
        source_names=inline_module_names(fn),
    )
    fn.codegen.ensure_module_statements(
        f"@triton.constexpr_function\ndef {name}(x):\n"
        "    from math import copysign\n"
        "    return x == 0.0 and copysign(1.0, x) < 0.0",
        generated_helpers=True,
    )
    return name


class _ScalarExpression(NamedTuple):
    """A constexpr or a device expression built from kernel arguments.

    A computed constexpr can be negative zero even when every operand
    is nonzero (underflow, or the remainder of an exact multiple).
    """

    value: ast.AST
    constexpr: bool = True
    may_be_zero: bool = True

    def float_literal(self) -> float | None:
        value = self.value
        if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
            value = value.operand
            if isinstance(value, ast.Constant) and type(value.value) is float:
                return -value.value
        elif isinstance(value, ast.Constant) and type(value.value) is float:
            return value.value
        return None

    def materialize(
        self, fn: DeviceFunction, dtype: torch.dtype, *, fill: bool = False
    ) -> ast.AST:
        if not self.constexpr:
            return self.value
        # A fill already supplies the dtype in its enclosing tl.full.
        result = (
            self.value
            if fill
            else expr_from_string(
                f"tl.full([], {{x}}, {triton_type(dtype)})", x=self.value
            )
        )
        if not self.may_be_zero or isinstance(self.value, ast.Constant):
            return result
        # Older Triton versions replace either zero sign with a null value
        # in tl.full. For e * -0.0 the sign depends on the constexpr e.
        bits = expr_from_string(HelionTritonOverrides.constant(-0.0, dtype))
        if self.float_literal() == 0.0:
            return bits
        return expr_from_string(
            "{bits} if {test}({x}) else {result}",
            bits=bits,
            test=ast.Name(_negative_zero_test(fn), ast.Load()),
            x=self.value,
            result=result,
        )


def _config_expression(
    source: torch.fx.Node,
    fn: DeviceFunction,
    dtype: torch.dtype,
    has_rounding: Callable[[torch.fx.Node], bool],
    *,
    integer_result: bool,
) -> _ScalarExpression | None:
    """Recover the scalar before a device assignment gave it a dtype.

    A host expression has its own constexpr argument, including the host
    arithmetic lifted from a device loop. Device-local tunables are literals.
    Follow copies through nested graphs only when the loop does not update
    the value. Replay arithmetic in FX order, since SymPy may reassociate it.
    For a double consumer, an expression mixing a tunable with a runtime
    argument must also read its constexpr terms in double.
    """
    from ...language._tracing_ops import _get_symnode
    from ...language.tunable_ops import _get_tunable
    from ..host_function import HostFunction
    from ..inductor_lowering import SympyExprLowering
    from ..inductor_lowering import config_scalar_value
    from ..variable_origin import TensorSizeOrigin
    from ..variable_origin import TensorStrideOrigin

    bindings: list[ast.stmt] = []
    reads_config = False
    tunables = CompileEnvironment.current().tunable_symbols

    def remainder(left: ast.AST, right: ast.AST) -> ast.AST:
        # Python gives even an exact multiple's zero the divisor's sign.
        # Take fmod before correcting it. TileIR has no libdevice.
        rem = fn.new_var("config_remainder")
        operation = (
            "libdevice.fmod({a}, {b})"
            if CompileEnvironment.current().backend.uses_triton_compiler
            else "{a} % {b}"
        )
        bindings.append(statement_from_string(f"{rem} = {operation}", a=left, b=right))
        negative = HelionTritonOverrides.constant(-0.0, dtype)
        return expr_from_string(
            f"tl.where({rem} == 0, tl.where({{b}} < 0, {negative}, 0.0), "
            f"tl.where(({rem} < 0) != ({{b}} < 0), {rem} + {{b}}, {rem}))",
            b=right,
        )

    def expression(node: object) -> _ScalarExpression | None:
        if isinstance(node, (float, int)):
            # scalar_literal_expr(-0.0) is a tensor. Keep the sign in the
            # Python number while it participates in constexpr arithmetic.
            return _ScalarExpression(
                expr_from_string(constant_repr(node)),
                may_be_zero=isinstance(node, float) and node == 0.0,
            )
        if not isinstance(node, torch.fx.Node):
            return None
        # Reuse a runtime integer already computed in scope. In
        # particular, // and % already have Python's sign corrections,
        # and an integer power is an exact product or a proved shift.
        value = node.meta.get("val")
        if (
            dtype is torch.float64
            and isinstance(value, torch.SymInt)
            and not has_rounding(node)
            and isinstance(expr := value.node.expr, sympy.Expr)
            and expr.free_symbols - tunables
            and (integer := fn.expr_to_var_info.get(expr)) is not None
            and integer.fx_node is node
        ):
            return _ScalarExpression(expr_from_string(integer.name), False)
        node = value_before_copies(node, fn)
        return None if node is None else read(node)

    @functools.cache
    def read(node: torch.fx.Node) -> _ScalarExpression | None:
        nonlocal reads_config
        if node.target is _get_symnode:
            value = node.meta["val"]
            if not isinstance(value, (torch.SymInt, torch.SymFloat)):
                return None
            expr = value._sympy_()
            if not isinstance(expr, sympy.Expr):
                return None
            arg = fn._expr_args.get(expr)
            if isinstance(arg, ConstExprArg):
                reads_config = True
                # A host expression like h = -e has a symbol of its own.
                # Only a known nonzero literal can skip the sign test.
                return _ScalarExpression(
                    expr_from_string(arg.name),
                    may_be_zero=fn.constexpr_literals().get(arg.name) in (0, None),
                )
            # Nested graphs can capture a tunable of the outer device
            # loop as a symbol with no host argument.
            host = HostFunction.current()
            if expr not in host.expr_to_origin:
                reads_config = True
                return expression(host.resolve_tunable_expr(expr, fn.config))
            if dtype is torch.float64:
                # Sizes and strides have their own argument tables. Use the
                # argument itself, never a local assigned inside a loop.
                if arg is not None:
                    arg_value = expr_from_string(arg.name)
                elif isinstance(
                    host.expr_to_origin[expr].origin,
                    (TensorSizeOrigin, TensorStrideOrigin),
                ):
                    arg_value = expr_from_string(fn._lift_sympy_arg(expr))
                else:
                    return None
                if isinstance(value, torch.SymFloat):
                    # A runtime float can cross the same rounding boundary
                    # as the config value. Read its original bits too.
                    if arg is not None and (
                        expr in fn.quotient_arguments
                        or has_rounding(source)
                        or (
                            isinstance(number := source.meta.get("val"), torch.SymFloat)
                            and mixed_tunable_float(number.node.expr)
                        )
                    ):
                        arg_value = expr_from_string(fn.scalar_double(arg.host_str()))
                    else:
                        arg_value = expr_from_string(
                            "tl.cast({x}, tl.float64)", x=arg_value
                        )
                return _ScalarExpression(arg_value, False)
            return None
        lowering = node.meta.get("lowering")
        if node.target is _get_tunable or (
            isinstance(lowering, SympyExprLowering) and lowering.of_the_config
        ):
            reads_config = True
            return expression(config_scalar_value(node, fn.config, fn.graph_infos()))
        if (rounding := _ROUNDINGS.get(node.target)) is not None:
            if (
                dtype is not torch.float64
                or len(scalar_operation_args(node)) != 1
                or not CompileEnvironment.current().backend.uses_triton_compiler
            ):
                return None
            rounded = expression(node.args[0])
            if rounded is None:
                return None
            # A config-only sum is already a Python double. Use the same
            # integer as the loop bound or index instead of rounding again
            # inside the kernel.
            if (literal := rounded.float_literal()) is not None and math.isfinite(
                literal
            ):
                assert callable(node.target)
                number = node.target(literal)
                if node is source and not integer_result:
                    return expression(float(number))
                if -(2**63) <= number < 2**63:
                    return _ScalarExpression(
                        expr_from_string(f"tl.full([], {number}, tl.int64)"), False
                    )
            result = expr_from_string(
                f"(libdevice.{rounding}(tl.cast({{x}}, tl.float64)) + 0.0)",
                x=rounded.materialize(fn, dtype),
            )
            # An immediate float consumer can take the whole double,
            # including one outside int64. Integer arithmetic needs the
            # integer itself, e.g. for // and % with negative operands.
            if integer_result or node is not value_before_copies(source, fn):
                result = expr_from_string("tl.cast({x}, tl.int64)", x=result)
            constexpr = False
        elif node.target is operator.pos:
            return expression(node.args[0])
        elif node.target in (operator.neg, operator.abs, torch.sym_float):
            operand = expression(node.args[0])
            if operand is None:
                return None
            constexpr = operand.constexpr
            if node.target is operator.neg:
                result = expr_from_string("-{x}", x=operand.value)
            elif node.target is torch.sym_float:
                if not constexpr:
                    return _ScalarExpression(
                        expr_from_string("tl.cast({x}, tl.float64)", x=operand.value),
                        False,
                    )
                result = expr_from_string("{x} * 1.0", x=operand.value)
            elif constexpr:
                # abs() on a Triton value would materialize fp32.
                result = expr_from_string(
                    "0.0 if {x} == 0 else (-{x} if {x} < 0 else {x})", x=operand.value
                )
            else:
                result = expr_from_string("tl.abs({x})", x=operand.value)
        elif (op := _CONSTEXPR_BINARY.get(node.target)) is not None:
            a, b = map(expression, node.args)
            if a is None or b is None:
                return None
            constexpr = a.constexpr and b.constexpr
            integer = isinstance(node.meta["val"], torch.SymInt)
            if constexpr or (
                integer and op in ("+", "-", "*", "&", "|", "^", "<<", ">>")
            ):
                result = expr_from_string(f"{{a}} {op} {{b}}", a=a.value, b=b.value)
            elif integer and op in ("//", "%"):
                helper = "div_floor_integer" if op == "//" else "remainder_integer"
                result = expr_from_string(
                    f"triton_helpers.{helper}({{a}}, {{b}})", a=a.value, b=b.value
                )
            elif (
                integer
                and op == "**"
                and isinstance(power := node.args[1], int)
                and power >= 0
            ):
                # The integer printer expands a fixed power into products.
                base = sympy.Symbol(ast.unparse(a.value), integer=True)
                text = CompileEnvironment.current().backend.sympy_printer_expr(
                    sympy.Pow(base, power)
                )
                result = expr_from_string(text)
            elif op in ("+", "-", "*", "/", "%") and isinstance(
                node.meta["val"], torch.SymFloat
            ):
                left, right = a.materialize(fn, dtype), b.materialize(fn, dtype)
                result = (
                    remainder(left, right)
                    if op == "%"
                    else expr_from_string(f"{{a}} {op} {{b}}", a=left, b=right)
                )
            else:
                return None
        else:
            return None
        if node is source:
            return _ScalarExpression(result, constexpr)
        # Keep shared subexpressions linear in the graph size (repeated
        # q + q). A constexpr binding must be outside static_range loops,
        # whose second iteration cannot reassign a constexpr.
        name = fn.new_var("config_value")
        annotation = ": tl.constexpr" if constexpr else ""
        bindings.append(
            statement_from_string(f"{name}{annotation} = {{value}}", value=result)
        )
        return _ScalarExpression(expr_from_string(name), constexpr)

    result = expression(source)
    if result is None or not reads_config:
        return None
    # A runtime binding can depend on a local integer (including a loop
    # coordinate). Only the constexpr bindings belong in the preamble.
    for binding in bindings:
        if isinstance(binding, ast.AnnAssign):
            fn.preamble.append(binding)
        else:
            fn.codegen.add_statement(binding)
    return result


def config_float_operands(
    node: torch.fx.Node, fn: DeviceFunction
) -> dict[torch.fx.Node, ast.AST]:
    """Read each config float in the precision of this use. Triton infers
    fp32 for normal Python floats and fp64 for subnormals and large values,
    including before tl.cast. tl.full builds the constant in the given dtype.
    """
    from ...language import _MEMORY_OPS
    from ...language.atomic_ops import atomic_cas
    from ...language.creation_ops import full
    from ...language.memory_ops import load
    from ..inductor_lowering import InductorLowering
    from ..inductor_lowering import division_dtype
    from ..inductor_lowering import opmath_scalar_dtype
    from ..inductor_lowering import scale_check

    @functools.cache
    def has_rounding(source: torch.fx.Node) -> bool:
        original = value_before_copies(source, fn)
        return (
            original is not None
            and isinstance(original.meta.get("val"), (torch.SymInt, torch.SymFloat))
            and (
                original.target in _ROUNDINGS
                or any(map(has_rounding, original.all_input_nodes))
            )
        )

    replacements: dict[torch.fx.Node, ast.AST] = {}
    for source in node.all_input_nodes:
        val = source.meta.get("val")
        if not isinstance(val, (torch.SymFloat, torch.SymInt)):
            continue
        lowering = node.meta.get("lowering")
        if isinstance(lowering, InductorLowering):
            if scale_check(node, source) is not None:
                continue
            dtype = (
                torch.float32
                if lowering.computes_in_fp32 or opmath_scalar_dtype(node) is not None
                else division_dtype(node)
            )
        elif (
            node.target in _MEMORY_OPS
            and node.target is not load
            and (
                node.args[2] is source
                or node.target is atomic_cas
                and node.args[3] is source
            )
        ):
            dest = node.args[0]
            if isinstance(dest, tuple):
                # A stack store addresses the members, whose dtype comes
                # from the template tensor, before the pointer table.
                dest = dest[0]
            assert isinstance(dest, torch.fx.Node)
            dtype = dest.meta["val"].dtype
        elif node.target in (
            full,
            torch.ops.aten.full.default,
            torch.ops.aten.scalar_tensor.default,
        ):
            dtype = node.meta["val"].dtype
        else:
            continue
        if dtype is None:
            continue
        if (
            fn.quotient_arguments
            and isinstance(val, torch.SymFloat)
            and (
                dtype is torch.float64
                or (
                    is_integer_dtype(dtype)
                    and device_supports_fp64(CompileEnvironment.current().device)
                )
            )
        ):
            # A Python float argument normally arrives as fp32. Ship the
            # original double to fp64 consumers and integer conversions.
            # Narrow math and loop carries keep their usual scalar type.
            original = value_before_copies(source, fn)
            if original is not None and isinstance(
                number := original.meta.get("val"), torch.SymFloat
            ):
                argument = fn.quotient_arguments.get(number._sympy_())
                if argument is not None:
                    replacements[source] = expr_from_string(fn.scalar_double(argument))
                    continue
        if not CompileEnvironment.current().tunable_values:
            continue
        rounded = has_rounding(source)
        if not rounded and (
            isinstance(val, torch.SymInt) or dtype not in (torch.float32, torch.float64)
        ):
            continue
        # The rounding selects an integer before the tensor's dtype
        # matters. Even an int8 or fp32 consumer needs the fp64 product.
        work = torch.float64 if rounded else dtype
        if (
            work is torch.float64
            and val.node.expr.has(OrderedFloat)
            and CompileEnvironment.current().backend.host_tunable_math
        ):
            # Replaying the wrapper's rounding in fp64 would require
            # instructions that this target does not have.
            continue
        scalar = _config_expression(
            source, fn, work, has_rounding, integer_result=not dtype.is_floating_point
        )
        if scalar is not None:
            # A normal float literal already materializes in fp32. Keep
            # constexpr names explicit since their values can vary.
            if (
                dtype is torch.float32
                and not rounded
                and (literal := scalar.float_literal()) is not None
                and 2.0**-126 <= abs(literal) <= torch.finfo(torch.float32).max
            ):
                continue
            value = scalar.materialize(
                fn,
                work,
                fill=not isinstance(lowering, InductorLowering)
                and node.target not in _MEMORY_OPS,
            )
            if rounded:
                if isinstance(val, torch.SymFloat) and dtype is torch.float32:
                    value = expr_from_string("tl.cast({x}, tl.float32)", x=value)
                fn.replayed_roundings.add(value)
            replacements[source] = value
    return replacements


def _fast_expf_function() -> str:
    """The function a ``fast_math`` fp32 exp calls: libdevice's ``fast_expf``,
    under that name unless the kernel's host or device function or its
    inline Triton code can take it.

    On the Triton backend it is a module-level ``@triton.jit`` wrapper whose
    constexpr branch runs ``tl.exp`` (Inductor's ``tl_math.exp``) under
    Triton's interpreter, where libdevice's functions are stubs that return
    None, so that a module rendered for the GPU also runs interpreted (the
    bf16 combine helpers of ``TritonHandlerOpOverrides`` test for an
    interpreter tensor the same way); compiled, the branch folds away and
    the call inlines to libdevice's ``fast_expf``.  Gluon imports the
    function itself (``libdevice_import``).
    """
    from ..inductor_lowering import libdevice_import
    from .inline_triton_ops import inline_module_names
    from .reduce_ops import interpreter_hasattr

    if CompileEnvironment.current().backend_name != "triton":
        return libdevice_import("fast_expf", "_helion_libdevice_fast_expf")
    fn = DeviceFunction.current()
    fn.codegen.device_function.reads_fast_libdevice = True
    # Keep generated aliases clear of inline sources and raw locals,
    # including any that a later snippet introduces.
    names = inline_module_names(fn)
    name = "fast_expf"
    if (
        name in names
        or fn.codegen.device_function._has_raw_inline
        or fn.module_helper_name(name, "_helion_fast_expf") != name
    ):
        name = fn.reserve_module_helper_name(
            "_helion_fast_expf",
            "_helion_fast_expf_",
            _fast_expf_function,
            source_names=names,
            libdevice="fast_expf",
        )
    # The wrapper reads no module that a kernel could be named after but
    # ``tl``: libdevice's function under a name of its own (the one
    # ``libdevice_import`` gives it), and ``tl.exp``, which is Inductor's
    # ``tl_math.exp``.
    native = fn.reserve_module_helper_name(
        "_helion_libdevice_fast_expf",
        "_helion_libdevice_fast_expf_",
        libdevice_import,
        source_names=names,
        libdevice="fast_expf",
    )
    check = interpreter_hasattr(fn)
    fn.codegen.ensure_module_statements(
        f"from triton.language.extra.libdevice import fast_expf as {native}\n"
        f"@triton.jit\ndef {name}(x):\n"
        f"    if tl.constexpr({check}(x, 'handle') and {check}(x.handle, 'data')):\n"
        "        return tl.exp(x)\n"
        f"    return {native}(x)",
        generated_helpers=True,
    )
    return name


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
        if dtype in _NARROWER_THAN_FLOAT64 and int_past_a_double(value):
            # Inductor otherwise prints float(value), losing low bits
            # before Triton can round the integer to fp32.
            return f"tl.full({shape}, tl.cast({value}, tl.float32), {triton_compute_type(dtype)})"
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
    def exp(x: str) -> str:
        """Inductor's exp, except that under ``fast_math`` fp32 math on the
        Triton compiler takes ``fast_expf``: the hardware exponential of
        ``x * log2(e)`` (``ex2.approx.ftz`` on NVIDIA GPUs, ``v_exp_f32`` on
        AMD GPUs), whose results below the normal range are 0 there (Intel
        XPU's ``fast_expf`` can keep the subnormal).

        Inductor's ``tl_math.exp`` is that exponential on NVIDIA GPUs
        (``ex2.approx.f32``, without the flush), but on AMD GPUs LLVM expands
        it with an extended-precision range reduction and a denormal rescale:
        seven vector instructions per element on gfx950, against two.  fp16
        and bf16 values reach the exp as fp32; fp64 keeps Inductor's.
        """
        # The kernel's own setting, as Inductor's use_fast_math is while
        # Helion lowers (``_patched_inductor_config``).
        env = CompileEnvironment.current()
        if (
            env.settings.fast_math
            and HelionTritonOverrides._node_dtype() in _FAST_EXP_DTYPES
            and env.backend.uses_triton_compiler
        ):
            return f"{_fast_expf_function()}({x})"
        return TritonOverrides.exp(x)

    @staticmethod
    @maybe_upcast_float32()
    def exp2(x: str) -> str:
        """``libdevice.exp2``; under ``fast_math``, the hardware ``tl.exp2``.

        Inductor's ``exp2`` keeps libdevice under ``use_fast_math`` (its
        ``exp`` switches to ``tl_math.exp``).  On fp32, ``tl.exp2`` (which
        Gluon's namespace has too) is a bare ``v_exp_f32`` on AMD GPUs and
        ``ex2.approx`` on NVIDIA GPUs.  On AMD GPUs libdevice wraps the
        instruction in a rescaling that keeps results below the normal range
        (``x < -126``), which the hardware form flushes to zero; on MI350 it
        matches libdevice bit for bit on every other fp32 input. On NVIDIA
        GPUs the exact launch disables libdevice's flush-to-zero as well.
        fp64 calls libdevice either way.
        """
        # The kernel's own setting, as for exp.
        if CompileEnvironment.current().settings.fast_math:
            return f"tl.exp2({x})"
        return f"libdevice.exp2({x})"

    @staticmethod
    def maximum(a: str, b: str) -> str:
        """``tl.maximum`` without NaN propagation under the kernel's
        ``fast_math``, as the max/min reductions (``reduction_expr``);
        Inductor's NaN-propagating form otherwise."""
        if CompileEnvironment.current().settings.fast_math:
            return f"tl.maximum({a}, {b})"
        return TritonOverrides.maximum(a, b)

    @staticmethod
    def minimum(a: str, b: str) -> str:
        """``tl.minimum`` under the kernel's ``fast_math``, as ``maximum``."""
        if CompileEnvironment.current().settings.fast_math:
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
        """Whether the current floordiv/remainder can use plain ``//``/``%``:
        under the config, every dividend is nonnegative and the divisor is one
        positive integer of the result's dtype (``DeviceFunction.index_range``),
        where Triton's truncating ``//`` and ``%`` equal Python's."""
        from ..tile_dependency import _nonnegative

        node = V.current_node
        if node is None or len(node.args) < 2:
            return False
        dtype = HelionTritonOverrides._node_dtype()
        if dtype is None or not is_integer_dtype(dtype):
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
            and _nonnegative(torch.iinfo(dtype).max - divisor.lo)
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
