"""General-purpose emitter: CuTe forms for the shared Inductor op handler.

``GenerateASTFromInductor`` asks the backend's :class:`HandlerOpOverrides`
before its shared lowering for the few ops whose CuTe form needs the handler's
lifting facilities: the fp8 and exact-fp32 widening casts, the conversions of
integers and bools to floats (``integer_to_float_expr``), ``rsqrt`` under the
fast-math flag, nan-propagating ``max``/``min``, ``neg``/``abs`` without the
DSL's signedness quirks, and narrow-integer shifts truncated like torch.
"""

from __future__ import annotations

import ast
import math
import operator
import struct
from typing import TYPE_CHECKING

import torch
from torch._inductor.virtualized import V
from torch._prims_common import is_integer_dtype
from torch.utils import _pytree as pytree

from ...language import _tracing_ops
from ...language.creation_ops import full as hl_full
from ...language.view_ops import split
from ...language.view_ops import subscript
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..backend import HandlerOpOverrides
from ..compile_environment import CompileEnvironment
from ..device_function import ConstExprArg
from ..device_function import DeviceFunction
from ..device_function import NoCurrentFunction
from ..dtype_utils import WIDE_INTEGERS
from ..host_function import HostFunction
from ..inductor_lowering import GenerateASTFromInductor
from ..inductor_lowering import PointwiseLowering
from ..inductor_lowering import _rounded_result_dtype
from ..inductor_lowering import _unpack_opsvalue
from ..inductor_lowering import division_dtype
from ..inductor_lowering import functional_target
from ..inductor_lowering import integer_rounds_before_bf16
from ..inductor_lowering import rounds_its_quotient
from ..inductor_lowering_extra import power_multiplies_as_eager
from ..inductor_lowering_extra import value_before_copies
from ._ast_pass_utils import rounded_division
from .dtypes import FP8_DTYPES
from .dtypes import cast_operand_text
from .dtypes import cute_cast_text
from .dtypes import e5m2_with_infinity_text
from .dtypes import past_a_double
from .dtypes import round_scalar
from .dtypes import sum_in
from .math_templates import bool_extremum_expr
from .math_templates import nan_extremum_expr
from .state import cute_codegen_state
from .state import cute_env_state
from .uniform_comparison import match_sign_fold

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.fx import Node

    from ..device_ir import DeviceIR


# The pointwise ops that lower to an extremum of two computed values (a
# ``relu`` or a ``clamp`` against constants is one instruction either way).
_TRACED_EXTREMA = frozenset(
    {torch.ops.aten.maximum.default, torch.ops.aten.minimum.default}
)
# The pointwise ops that take one extremum per element, and which: the links
# a chain of extrema is made of (``_in_extremum_chain``).  ``torch.clamp``
# traces as a ``clamp_min`` under a ``clamp_max``.
_EXTREMUM_KINDS: dict[object, str] = {
    torch.ops.aten.maximum.default: "max",
    torch.ops.aten.clamp_min.default: "max",
    torch.ops.aten.clamp_min.Tensor: "max",
    torch.ops.aten.relu.default: "max",
    torch.ops.aten.minimum.default: "min",
    torch.ops.aten.clamp_max.default: "min",
    torch.ops.aten.clamp_max.Tensor: "min",
}
# The ops that give their operand's elements by their kind: a plain copy of
# a variable (``kept = inner`` is a ``_new_var``); a subscript (this backend
# admits one of a computed value for ``None`` and full slices only); the
# ATen views that ``aten_lowering`` registers (the three ``squeeze``
# overloads share one lowering; ``view.dtype``, which reads its operand's
# bits as another dtype, is none); and the two ATen copies.  Their lowering
# computes nothing: the plain copy emits ``kept = v``, the others no
# statement at all.
_SAME_ELEMENTS = frozenset(
    {
        _tracing_ops._new_var,
        subscript,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.alias.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.clone.default,
        torch.ops.aten.lift_fresh_copy.default,
    }
)
# The ops that give an integer operand's elements when their other operand is
# this literal: value identities.  Their lowering emits a statement, which the
# optimizer removes (``x ** 1`` emits none), so ptxas sees a chain through
# them.  ``div.Tensor_mode`` is the floor or the truncating division: the
# true one gives a float.
_IDENTITY_LITERALS: dict[object, int] = {
    torch.ops.aten.add.Tensor: 0,
    torch.ops.aten.sub.Tensor: 0,
    torch.ops.aten.mul.Tensor: 1,
    torch.ops.aten.div.Tensor_mode: 1,
    torch.ops.aten.pow.Tensor_Scalar: 1,
    torch.ops.aten.bitwise_or.Scalar: 0,
    torch.ops.aten.bitwise_xor.Scalar: 0,
    torch.ops.aten.bitwise_and.Scalar: -1,
    torch.ops.aten.__lshift__.Scalar: 0,
    torch.ops.aten.__rshift__.Scalar: 0,
}
# The two ops that copy their operand for one literal argument: a ``repeat``
# of one along every dim of its operand, and a ``flip`` of no dim (which
# reaches the device graph as ``prims.rev``).  No statement is emitted.
_REPEAT = torch.ops.aten.repeat.default
_FLIP = torch.ops.prims.rev.default
# The roundings, each the identity of an integer (no statement is emitted).
_ROUNDINGS = frozenset(
    {
        torch.ops.aten.round.default,
        torch.ops.aten.floor.default,
        torch.ops.aten.trunc.default,
        torch.ops.aten.ceil.default,
    }
)
# The two ops of which two in a row give their operand's elements: a negation
# of a negation, and a conversion to an integer dtype at least as wide and
# back.
_NEGATION = torch.ops.aten.neg.default
_CONVERSION = torch.ops.prims.convert_element_type.default
_UNSIGNED_MEMBER_CAST = "cute_unsigned_member_cast"
_INTEGER_STACK_UNBIND = "cute_widened_integer_unbind"


class CuteHandlerOpOverrides(HandlerOpOverrides):
    def to_dtype(
        self,
        handler: GenerateASTFromInductor,
        x: object,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None,
    ) -> str | None:
        x_ast = handler._to_ast(x)
        device_function = handler.cg.device_function
        emitted = number_to_fp8_expr(x_ast, dtype, src_dtype, device_function)
        if emitted is not None:
            return handler._lift(emitted)
        carrier = (
            unsigned_word_numeric_type(
                src_dtype, device_function, member_cast=V.current_node
            )
            if src_dtype != dtype
            else None
        )
        value = (
            expr_from_string(f"{carrier}({{x}})", x=x_ast)
            if carrier is not None
            else x_ast
        )
        # A ``float8_e4m3fn`` value of this lowering can be the byte of a
        # loaded element, whose fp32 value is the decode's, for fp32 and for
        # every other dtype.
        by_source = conversion_by_source_expr(value, dtype, src_dtype, byte=True)
        if by_source is not None:
            return handler._lift(by_source)
        converted = converted_scalar(
            value, scalar_read_dtype(dtype), src_dtype, device_function
        )
        if converted is not None:
            return handler._lift(converted)
        if carrier is not None:
            return handler._lift(
                CompileEnvironment.current().backend.cast_ast(value, dtype)
            )
        if dtype is torch.float32:
            # A 16-bit value the mma_dag emitters hold exactly in fp32 (an
            # unpacked tile element, a widening side load) widens to that
            # value, not through a cast pair.  The record lives on the
            # device function's cute state; a lowering driven by a stand-in
            # device function (the flex score-mod lowering's tests) has none.
            if isinstance(device_function, DeviceFunction) and isinstance(
                x_ast, ast.Name
            ):
                exact = device_function.cute_state.root_plans.mma_dag_exact_f32.get(
                    x_ast.id
                )
                if exact is not None:
                    return handler._lift(expr_from_string(exact))
        return None

    def pow(self, handler: GenerateASTFromInductor, a: object, b: object) -> str | None:
        # The DSL's ``**`` is a method of its values: a Python number for the
        # base has none that takes one of them (``1.5 ** x``, ``3 ** x``).
        # The base is a name here, of a number as of a value, so it is
        # converted in either case, to the dtype the node computes its power
        # in: fp64 for an fp64 node and fp32 otherwise, the type a value has,
        # since the lowering asks with operands in that dtype, fp32 for a
        # 16-bit one (``FP32_FALLBACK_OPS_BINARY``).
        #
        # The DSL's compiler replaces a power by an exponent it knows to be
        # 0.5, -0.5, 0.75, 1, 2, 3 or -1 with roots, products and a quotient
        # (``x ** 0.75`` compiles to ``sqrt(sqrt(x)) * sqrt(x)``).  Those are
        # not ``pow``: a root is -0.0 and NaN at -0.0 and -inf, where the pow
        # is +0.0 and +inf, and they round differently.  Eager computes
        # ``pow`` for every exponent that reaches ``ops.pow``, so the exponent
        # is written as a value that compiler does not know: plus zero times
        # whether the block index differs from itself, which is the exponent
        # again.  The block index is a value of the device in every kernel,
        # and no launch or thread analysis reads it as a use: the thread
        # index would be one (a read of a thread axis launches an
        # argument-sized axis wide, ``_symbolic_launch_block_arg``, and
        # makes the exponent a value that varies by thread).
        # A term of the base is not: with a base and an exponent that are
        # both constants of the kernel (``1.7 ** torch.full_like(v, 2.3)``)
        # the DSL computed the power when it traced the kernel, in Python's
        # double.
        dtype = handler._expected_tensor_dtype()
        if dtype is None or not dtype.is_floating_point:
            return None
        compute = torch.float64 if dtype == torch.float64 else torch.float32
        never = expr_from_string(
            "operator.ne(cutlass.Float32(cute.arch.block_idx()[0]), "
            "cutlass.Float32(cute.arch.block_idx()[0]))"
        )
        return handler._lift(
            expr_from_string(
                "({a} ** ({b} + {never} * 0.0))",
                a=handler._create_cast_expr(a, compute),
                b=handler._create_cast_expr(b, compute),
                never=handler._cast_ast(never, compute),
            )
        )

    def div_rn(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        # ``/`` compiles to ``div.full.f32`` (the launcher's ``-prec-div=0``)
        # unless ``Settings.cute_exact_division`` asks for the IEEE division.
        # ``div.rn.f32`` as an NVVM intrinsic keeps its rounding under either
        # option, and no pass rewrites it: under the setting too, where
        # ``fast_math`` turns a ``/`` by a loop-invariant divisor into a
        # multiply by its reciprocal (41 * RN(1 / 41) truncates to 0).  It
        # takes fp32 scalars, so 16-bit and integer operands are widened
        # first; the quotient stays fp32, as the Triton backend's does, for
        # the lowering to round where eager does and for the store to cast.
        return handler._lift(
            expr_from_string(
                rounded_division("{a}", "{b}"),
                a=handler._create_cast_expr(a, torch.float32),
                b=handler._create_cast_expr(b, torch.float32),
            )
        )

    def rsqrt(self, handler: GenerateASTFromInductor, x: object) -> str | None:
        operand = handler._to_ast(x)
        node = V.current_node
        if isinstance(node, torch.fx.Node):
            # In a power's row of -0.5 the root of a number is Python's
            # power: the compiler would compute that constant itself.
            root = reciprocal_root_of_a_number(
                node, operand, handler.cg.device_function, handler._lift
            )
            if root is not None:
                return handler._lift(root)
        suffix = (
            ", fastmath=True" if CompileEnvironment.current().settings.fast_math else ""
        )
        return handler._lift(
            expr_from_string(f"cute.math.rsqrt({{x}}{suffix})", x=operand)
        )

    def _unsigned_binary(
        self, handler: GenerateASTFromInductor, name: str, x: object, y: object
    ) -> str | None:
        dtype = handler._expected_tensor_dtype()
        if dtype is None or dtype not in (torch.uint8, torch.uint32):
            return None
        if name == "remainder" and dtype is torch.uint8:
            # The narrow Python-remainder lowering already types both operands.
            return None
        fx = V.current_node
        if fx is None or len(fx.args) < 2:
            return None
        carrier = unsigned_word_numeric_type(dtype, handler.cg.device_function)
        modulus = 1 << torch.iinfo(dtype).bits
        if carrier is None:
            return None
        if division_dtype(fx) != dtype:
            # An in-place update may compute in a signed or wider type and
            # only cast back when it assigns the result.
            return None

        def numeric(value: object, source: object) -> object:
            if type(source) is int:
                wrapped = source % modulus
                if source != wrapped:
                    return handler._lift(expr_from_string(f"{carrier}({wrapped})"))
            if isinstance(source, torch.fx.Node):
                val = source.meta.get("val")
                if isinstance(val, torch.Tensor) and val.dtype == dtype:
                    return handler._lift(
                        expr_from_string(
                            f"{carrier}({{value}})", value=handler._to_ast(value)
                        )
                    )
            return value

        function = getattr(handler.parent_handler, name)
        if name == "truncdiv":
            # Unsigned truncating and floor division agree. The general
            # truncating form decomposes into several other operations.
            function = handler.parent_handler.floordiv
        fixed = handler._parse_op(
            function(numeric(x, fx.args[0]), numeric(y, fx.args[1]))
        )
        if name == "bitwise_right_shift" and dtype is torch.uint8:
            # The narrow-shift lowerer already gives the result its FX dtype.
            return handler._lift(handler._create_cast_expr(fixed, dtype))
        # A raw join or loop carry after this operation still needs the
        # physical type the DSL originally inferred. The old pure expression
        # supplies that type at trace time and emits no live device work.
        prior = handler._parse_op(function(x, y))
        return handler._lift(
            expr_from_string(
                "_cute_join_cast({value}, {like})", value=fixed, like=prior
            )
        )

    def integer_binary(
        self, handler: GenerateASTFromInductor, name: str, x: object, y: object
    ) -> str | None:
        # A shift takes ``integer_shift``.
        return self._unsigned_binary(handler, name, x, y)

    def integer_shift(
        self,
        handler: GenerateASTFromInductor,
        name: str,
        x: object,
        y: object,
        dtype: torch.dtype | None,
        *,
        selected: bool,
    ) -> str | None:
        if name == "bitwise_right_shift":
            # Shift the member in its declared width.
            converted = self._unsigned_binary(handler, name, x, y)
            if converted is not None:
                return converted
        if dtype is None:
            return None
        if selected and dtype in (torch.int64, torch.uint64):
            # PTX's shift takes a 32-bit count.  NVVM hands it the low word
            # of a 64-bit count and drops a select on that count around the
            # shift (the instruction gives zero from 64 on), so a count of
            # 2**32 shifted by zero.  The masked count is the count wherever
            # the select takes the shift, and keeps the select.
            last_bit = handler._default("constant", (63, dtype), {})
            y = handler._default("bitwise_and", (y, last_bit), {})
            return handler._default(name, (x, y), {})
        if dtype not in (torch.int8, torch.uint8, torch.int16, torch.uint16):
            return None
        # CuTe promotes a narrow integer combined with a Python shift count
        # to Int32. Torch truncates each tensor operation to its result dtype,
        # before any subsequent shift or conversion.
        result = handler._parse_op(getattr(handler.parent_handler, name)(x, y))
        return handler._lift(handler._create_cast_expr(result, dtype))

    def select_arm(
        self, handler: GenerateASTFromInductor, value: object, dtype: torch.dtype
    ) -> str | None:
        # The DSL types a bare literal Int32 (a block size is one), and the
        # two arms of a conditional expression have to be of one type.  A
        # count that has the dtype is cast to it again, which costs nothing.
        arm = repr(value) if isinstance(value, int) else value
        return handler._lift(handler._create_cast_expr(arm, dtype))

    def join_arm(
        self,
        handler: GenerateASTFromInductor,
        arm: object,
        other: object,
        dtype: torch.dtype,
    ) -> str | None:
        # An operation on an unsigned member can still have a promoted
        # carrier (for example a shift by a literal). Match its other arm.
        env = CompileEnvironment.current()
        if dtype.is_signed or not cute_env_state(env).uses_unsigned_member_values:
            return None
        return handler._lift(
            expr_from_string(
                "_cute_join_cast({arm}, {other})",
                arm=handler._to_ast(arm),
                other=handler._to_ast(other),
            )
        )

    def neg(self, handler: GenerateASTFromInductor, x: object) -> str | None:
        return handler._lift(expr_from_string("-({x})", x=handler._to_ast(x)))

    def abs(self, handler: GenerateASTFromInductor, x: object) -> str | None:
        dtype = handler._expected_tensor_dtype()
        if dtype is not None and not dtype.is_signed:
            # The DSL's abs reads an unsigned value as signed.
            return _unpack_opsvalue(x)
        return handler._lift(expr_from_string("abs({x})", x=handler._to_ast(x)))

    def maximum(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        return _nan_extremum(handler, "max", a, b)

    def minimum(
        self, handler: GenerateASTFromInductor, a: object, b: object
    ) -> str | None:
        return _nan_extremum(handler, "min", a, b)


def extremum_result_kind(device_function: DeviceFunction, name: str) -> str | None:
    """``max`` / ``min`` when the variable ``name`` holds the result of such
    an elementwise extremum and of nothing else, else None.

    ``_nan_extremum`` records the variable of each extremum it emits
    (``CuteDeviceFunctionState.extremum_results``), and the codegen of a
    plain copy (``tracing_ops``) the copy of such a variable.  A loop or a
    branch that assigns a variable merges its names
    (``DeviceFunction.variable_aliases``), so every name merged with this
    one has to hold a result of the same kind."""
    results = device_function.cute_state.extremum_results
    kind = results.get(name)
    if kind is None:
        return None
    aliases = device_function.variable_aliases(name)
    return kind if all(results.get(alias) == kind for alias in aliases) else None


def _reads_extremum(
    handler: GenerateASTFromInductor, operand: ast.AST, kind: str
) -> bool:
    """Whether ``operand`` is a variable that holds the result of a ``kind``
    extremum (``extremum_result_kind``)."""
    return (
        isinstance(operand, ast.Name)
        and extremum_result_kind(handler.cg.device_function, operand.id) == kind
    )


def _integer_dtype(value: object) -> torch.dtype | None:
    """The dtype of the integer tensor that the FX node ``value`` computes,
    else None."""
    if not isinstance(value, torch.fx.Node):
        return None
    traced = value.meta.get("val")
    if not isinstance(traced, torch.Tensor):
        return None
    dtype = traced.dtype
    if dtype.is_floating_point or dtype.is_complex or dtype is torch.bool:
        return None
    return dtype


def _same_elements_operand(value: torch.fx.Node) -> torch.fx.Node | None:
    """The operand whose elements the node ``value`` holds unchanged, else
    None.

    ``value`` is a copy or a view of that operand (``_SAME_ELEMENTS``; a
    ``repeat`` of one along every dim of the operand; a ``flip`` of no dim),
    or a value identity of an integer of its dtype: an operation with the
    literal that leaves its other operand as it is (``_IDENTITY_LITERALS``:
    ``x + 0``, ``x * 1``, ``x // 1``, ``x | 0``, ``x << 0``, ...), a rounding,
    ``torch.where`` with one value for both branches, the negation of a
    negation, or the conversion back from one to an integer dtype at least
    as wide; copies, views and other identities may lie between the two
    negations or conversions.  The identities are named by their operation
    and a literal alone.  A computation that leaves the value as it is by
    the values or the range of its operands is none of them:
    ``x + (y - y)``, a ``where`` whose condition always holds, a clamp at
    the dtype's bound, a conversion to float64 and back.
    """
    if value.op != "call_function":
        return None
    target, args = value.target, value.args
    if target in _SAME_ELEMENTS:
        return args[0] if isinstance(args[0], torch.fx.Node) else None
    if target in (_REPEAT, _FLIP):
        source, literal = args[0], args[1] if len(args) > 1 else None
        if not isinstance(source, torch.fx.Node) or not isinstance(literal, list):
            return None
        if target is _FLIP:
            return source if not literal else None
        traced = source.meta.get("val")
        once_per_dim = (
            isinstance(traced, torch.Tensor)
            and len(literal) == traced.ndim
            and all(type(count) is int and count == 1 for count in literal)
        )
        return source if once_per_dim else None
    dtype = _integer_dtype(value)
    if dtype is None:
        return None
    operand: object = None
    if target in _IDENTITY_LITERALS:
        literal = args[1] if len(args) > 1 else None
        if type(literal) is int and literal == _IDENTITY_LITERALS[target]:
            operand = args[0]
    elif target in _ROUNDINGS:
        operand = args[0]
    elif target is torch.ops.aten.where.self:
        if args[1] is args[2]:
            operand = args[1]
    elif target in (_NEGATION, _CONVERSION):
        # The first of the two, through the nodes that hold its result
        # unchanged.
        first = args[0]
        while isinstance(first, torch.fx.Node) and first.target is not target:
            first = _same_elements_operand(first)
        if isinstance(first, torch.fx.Node) and first.target is target:
            between = _integer_dtype(first)
            if between is not None and between.itemsize >= dtype.itemsize:
                operand = first.args[0]
    if isinstance(operand, torch.fx.Node) and _integer_dtype(operand) == dtype:
        return operand
    return None


def _in_extremum_chain(kind: str) -> bool:
    """Whether the ``max`` / ``min`` (``kind``) the current FX node lowers to
    is a link of a chain of extrema of that kind in the FX graph.

    ptxas (CUDA 13.3) fuses two signed Int32 or Int16 maxima (or minima) of
    three values into one three-operand instruction and loses the negation
    of one operand, so the links of such a chain compare unsigned keys
    (``math_templates.nan_extremum_expr``).  A link is the node of a maximum
    (``torch.maximum``, a lower ``clamp`` bound, a ``relu``) that takes the
    result of another maximum as an operand, or whose result another maximum
    takes; the same for minima (``torch.minimum``, an upper ``clamp``
    bound).  That is every node of the chain, however long, whether or not
    the source names the value between two of them, and also when only
    nodes that hold that value's elements unchanged lie between them
    (``_same_elements_operand``): copies and views (``kept = inner``,
    ``[:, None]``, ``expand``, ``permute``, ``clone``, ...) and value
    identities (``inner + 0``, ``-(-inner)``, ...).

    A node that accumulates into a value its loop body takes in and hands
    back (``acc = torch.maximum(acc, x)`` per trip) is a link too: its trips
    chain.  The loop hands the value back in a statement after its body,
    which ``_nan_extremum`` cannot see, so this is read off the graph: an
    operand that is a plain copy (the body's graph takes a value in as one),
    and a result that the graph hands back, each through nodes that hold
    the same elements.  A copy of a value computed in the body counts as
    well: counting only the values the body takes in would take the keys
    from ``moved = inner + (y - y); kept = moved; last =
    torch.maximum(kept, c)``, which needs them and is no chain by the rule
    above.

    ``_nan_extremum`` adds the links that only the generated code shows: an
    extremum that reads the variable another one of its kind assigned.

    Every other extremum keeps the plain form, which the matmul lowerings
    read back from the index statements of their kernels: a single extremum,
    a maximum of a minimum (``torch.clamp`` with both bounds is one) and a
    minimum of a maximum were right at every layout measured.
    """
    node = V.current_node
    if node is None or _EXTREMUM_KINDS.get(node.target) != kind:
        return False

    def link(other: object) -> bool:
        return (
            isinstance(other, torch.fx.Node)
            and _EXTREMUM_KINDS.get(other.target) == kind
        )

    # The value whose elements each operand holds, and whether a plain copy
    # lies on the way to it.
    takes_copy = False
    operand_links = False
    for value in node.args:
        while isinstance(value, torch.fx.Node):
            takes_copy |= value.target is _tracing_ops._new_var
            operand = _same_elements_operand(value)
            if operand is None:
                break
            value = operand
        operand_links |= link(value)
    # The users of the result and of the nodes that hold its elements.
    users = []
    pending = [node]
    while pending:
        holder = pending.pop()
        for user in holder.users:
            if _same_elements_operand(user) is holder:
                pending.append(user)
                continue
            users.append(user)
            # A negation or a conversion may be the first of two that give
            # the elements back: the second is a user of the first, or of
            # a node that holds the first one's result unchanged.
            firsts = [user]
            while firsts:
                first = firsts.pop()
                for second in first.users:
                    held = _same_elements_operand(second)
                    if held is holder:
                        pending.append(second)
                    elif held is first:
                        firsts.append(second)
    if operand_links or any(link(user) for user in users):
        return True
    return takes_copy and any(user.op == "output" for user in users)


# A clamp of a tensor by a Python number (``torch.clamp_min(x, low)``,
# ``torch.clamp_max(x, high)``; ``torch.clamp`` with both is the two): the
# extremum that its node is lowered to.
_NUMBER_CLAMPS: dict[object, str] = {
    torch.ops.aten.clamp_min.default: "max",
    torch.ops.aten.clamp_max.default: "min",
}

# What ``_uint64_clamp_number`` returns for any other extremum.
_NO_NUMBER = object()


def _uint64_clamp_number(kind: str, dtype: torch.dtype) -> object:
    """The number of the clamp of uint64 elements by a number whose extremum
    ``kind`` is being lowered: a Python number of the trace, or the node of
    one that only the run knows.  ``_NO_NUMBER`` for any other extremum; a
    bound that is a tensor is another node, which eager converts and which
    is compared unsigned."""
    node = V.current_node
    if (
        dtype is torch.uint64
        and isinstance(node, torch.fx.Node)
        and _NUMBER_CLAMPS.get(node.target) == kind
    ):
        return node.args[1]
    return _NO_NUMBER


def _uint64_number_clamp_expr(
    handler: GenerateASTFromInductor, kind: str, a: object, b: object, number: object
) -> ast.AST:
    """The extremum ``kind`` of the uint64 elements ``a`` and the number
    ``b`` of a clamp, ``number`` being what ``_uint64_clamp_number`` gave.

    Eager compares the number as the number it is.  One that is not below
    zero is a uint64 value, and the unsigned extremum with it is eager's
    result for every element.

    One below zero leaves every element under ``clamp_min``, and eager
    refuses it under ``clamp_max``.  The kernel cannot tell such a number
    from the 64 bits of a bound of 2**63 or more that the trace took at a
    hint or that device code computed (-5 for ``2**64 - 5``).  For it the
    comparison stays the Int64 one that a uint64 clamp had while its
    elements were signed registers: an element below 2**63 is left, as
    eager leaves it, and one from 2**63 up that is below the number's 64
    bits is replaced by them (``KNOWN_GAPS.md``,
    ``clamp-bound-not-a-python-integer``).  That comparison returns no
    value from 2**63 up that is below those bits, so it is wrong only where
    the element it is given is such a value, whatever computed the element.

    A number of the trace picks its comparison here; one that only the run
    knows selects between the two in the kernel, by its sign."""

    def extremum(compared: torch.dtype) -> ast.AST:
        return expr_from_string(
            nan_extremum_expr(kind, "{a}", "{b}", float32=False),
            a=handler._cast_ast(handler._to_ast(a), compared),
            b=handler._cast_ast(handler._to_ast(b), compared),
        )

    if isinstance(number, int) and number >= 0:
        return extremum(torch.uint64)
    signed = handler._create_cast_expr(extremum(torch.int64), torch.uint64)
    if isinstance(number, int):
        return signed
    return expr_from_string(
        "({signed}) if ({number}) < 0 else ({unsigned})",
        signed=signed,
        number=handler._cast_ast(handler._to_ast(b), torch.int64),
        unsigned=extremum(torch.uint64),
    )


def _nan_extremum(
    handler: GenerateASTFromInductor, kind: str, a: object, b: object
) -> str | None:
    """``torch.maximum`` / ``torch.minimum`` of two values of the op's dtype.

    Under ``cute_fmnmx_extrema`` an fp32 extremum is the one-instruction
    NaN-propagating form (``math_templates.nan_extremum_expr``, as the
    reductions use): besides saving two compares and a select per element,
    it is the form ptxas folds into packed half-precision extrema when both
    operands are widened bf16 / fp16 lanes.  It orders ``-0.0`` below
    ``+0.0`` (IEEE 754-2019 maximum / minimum), where the compare-and-select
    form returns one of its operands by position.

    The extrema of one expression (``torch.maximum(torch.maximum(a, b), c)``)
    form a chain as a reduction's do: a link of one gets the op's CuTe dtype,
    with which the helper takes an Int32 or Int16 extremum over unsigned
    keys.  A link is a node that chains in the FX graph
    (``_in_extremum_chain``), or an extremum one of whose operands is a
    variable that holds the result of an extremum of its kind
    (``_reads_extremum``): whatever lies between the two in the graph
    emitted no statement (a select on a dim of size one, a narrow over the
    whole extent, any op whose lowering returns its operand) or a plain copy
    (``kept = inner``), so the generated code is a chain, of which this
    later link is keyed; keys on one of two extrema keep them apart.  A
    value identity that emits a statement (``inner + 0``) is a link in the
    graph.  Any other statement between two extrema ends the chain here.
    Where the optimizer removes it all the same (``inner + (y - y)``) ptxas
    fuses the two: not covered.
    """
    operands = (handler._to_ast(a), handler._to_ast(b))
    dtype = handler._expected_tensor_dtype()
    if dtype is torch.bool:
        # No ``cute.math`` extremum: it orders one-bit values as signed ones.
        return handler._lift(
            expr_from_string(
                bool_extremum_expr(kind, "{a}", "{b}"),
                a=handler._cast_ast(operands[0], dtype),
                b=handler._cast_ast(operands[1], dtype),
            )
        )
    number = _NO_NUMBER if dtype is None else _uint64_clamp_number(kind, dtype)
    if number is not _NO_NUMBER:
        result = handler._lift(_uint64_number_clamp_expr(handler, kind, a, b, number))
        handler.cg.device_function.cute_state.extremum_results[result] = kind
        return result
    chain_dtype = None
    if dtype is not None:
        if _in_extremum_chain(kind) or any(
            _reads_extremum(handler, operand, kind) for operand in operands
        ):
            chain_dtype = CompileEnvironment.current().backend.dtype_str(dtype)
        operands = tuple(handler._cast_ast(operand, dtype) for operand in operands)
    float32 = (
        dtype is torch.float32
        and handler.cg.device_function.config.config.get("cute_fmnmx_extrema") is True
    )
    result = handler._lift(
        expr_from_string(
            nan_extremum_expr(
                kind, "{a}", "{b}", float32=float32, chain_dtype=chain_dtype
            ),
            a=operands[0],
            b=operands[1],
        )
    )
    handler.cg.device_function.cute_state.extremum_results[result] = kind
    return result


# Integer ``torch.fmax`` / ``torch.fmin``, extrema that
# ``aten_lowering.NumericExtremumLowering`` emits in their signed form.
_NUMERIC_EXTREMA = frozenset({torch.ops.aten.fmax.default, torch.ops.aten.fmin.default})


def may_be_signed_integer_extremum(node: Node) -> bool:
    """Whether the generated code may take an extremum of signed integers
    for ``node``: a pointwise extremum (``_EXTREMUM_KINDS``, ``torch.fmax``,
    ``torch.fmin``) or a select.  The toolchain makes an extremum of a select
    whose condition orders its two values (``torch.where(a > b, a, b)``),
    whatever copies and conversions lie between the three, so every
    ``torch.where`` counts but the int64 one that ``hl.rand`` takes of its words
    (``match_sign_fold``).  Its result is not negative, so one of these over
    another selects nothing: two of them are no chain of extrema."""
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor) or value.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        return False
    if node.target is torch.ops.aten.where.self:
        return match_sign_fold(node) is None
    return node.target in _EXTREMUM_KINDS or node.target in _NUMERIC_EXTREMA


def kernel_has_signed_integer_extrema(node: Node) -> bool:
    """Whether a graph of the kernel ``node`` belongs to may take an extremum
    of signed integers (``may_be_signed_integer_extremum``).  Yes while the
    kernel is being lowered: its graphs may still grow one."""
    from ..device_ir import tls

    if getattr(tls, "device_irs", None):
        return True
    graphs = HostFunction.current().device_ir.graphs
    return any(
        may_be_signed_integer_extremum(other)
        for graph in (node.graph, *(info.graph for info in graphs))
        for other in graph.nodes
    )


def is_fp32_extremum(node: Node) -> bool:
    """Whether ``node`` is a traced fp32 ``torch.maximum`` / ``minimum``."""
    return (
        node.op == "call_function"
        and node.target in _TRACED_EXTREMA
        and isinstance(value := node.meta.get("val"), torch.Tensor)
        and value.dtype is torch.float32
    )


def has_fp32_extrema(device_ir: DeviceIR) -> bool:
    """Whether the kernel traces an fp32 ``torch.maximum`` / ``minimum``:
    what offers ``cute_fmnmx_extrema`` to the autotuner.  Structure only, no
    extents."""
    return any(
        is_fp32_extremum(node) for info in device_ir.graphs for node in info.graph.nodes
    )


def _has_promoted_integer_half(node: torch.fx.Node) -> bool:
    """An unbind whose integer input takes the promoted stack element type."""
    if node.target is not split or not isinstance(
        source := node.args[0], torch.fx.Node
    ):
        return False
    from .view_subtile import unbound_stack

    stack = unbound_stack(source)
    if stack is None:
        return False
    result = stack.meta.get("val")
    inputs = stack.args[0]
    if not isinstance(result, torch.Tensor):
        return False
    assert isinstance(inputs, (tuple, list))
    return any(
        isinstance(arg, torch.fx.Node)
        and isinstance(value := arg.meta.get("val"), torch.Tensor)
        and (is_integer_dtype(value.dtype) or value.dtype is torch.bool)
        and value.dtype != result.dtype
        for arg in inputs
    )


def prepare_integer_promotions(device_ir: DeviceIR, env: CompileEnvironment) -> None:
    """Identify numeric word conversions and the computations they may change."""
    from ...language.memory_ops import load
    from ...language.memory_ops import store
    from ..loop_dependency_checker import graph_accesses
    from ..loop_dependency_checker import implicit_index_reads

    nodes = [op for graph in device_ir.graphs for op in graph.graph.nodes]
    reads = [op for op in nodes if op.target is load]

    def private_output_is_unread(
        output: torch.Tensor, member_read: torch.fx.Node
    ) -> bool:
        origins = env.tensor_storage_provenance(output)
        if not origins or not all(fresh for _, fresh in origins):
            # Separate caller inputs can overlap on a later invocation.
            return False
        storages = {storage for storage, _ in origins}

        def may_read_output(tensor: torch.Tensor) -> bool:
            sources = env.tensor_storage_provenance(tensor)
            return sources is None or any(storage in storages for storage, _ in sources)

        host = HostFunction.current()
        tensors: dict[int, torch.Tensor] = {}
        for root in device_ir.root_ids:
            accesses = graph_accesses(device_ir.graphs, root, tensors=tensors)
            for access in accesses.accesses:
                if any(
                    may_read_output(index)
                    for index in implicit_index_reads(access.node, host)
                ):
                    return False
                if access.node is member_read or access.kind == "write":
                    continue
                # Atomics read their destination. A second indirect target
                # or an opaque pointer effect has no particular tensor here.
                tensor = tensors.get(access.storage)
                if tensor is None or may_read_output(tensor):
                    return False
        return True

    protect_masks = False
    for read in reads:
        member = read.meta.get("val")
        if (
            not isinstance(read.args[0], tuple)
            or not isinstance(member, torch.Tensor)
            or member.dtype not in (torch.uint8, torch.uint32)
        ):
            continue
        # Same-width raw copies need no numeric conversion. A cast followed
        # only by a store to a provably private, unread output changes that
        # store's word, but cannot change the other computation in a kernel.
        pending = [(read, False)]
        seen: set[tuple[torch.fx.Node, bool]] = set()
        while pending and not protect_masks:
            source, converted = pending.pop()
            if (source, converted) in seen:
                continue
            seen.add((source, converted))
            for user in source.users:
                if user.target in (_tracing_ops._new_var, torch.ops.aten.alias.default):
                    pending.append((user, converted))
                elif user.target is _CONVERSION:
                    changes = converted or user.args[1] != member.dtype
                    # Stores add their own conversion when their destination has
                    # a different dtype. If only a private output observes it,
                    # restore the word here, leaving other casts and factories alone.
                    user.meta[_UNSIGNED_MEMBER_CAST] = True
                    pending.append((user, changes))
                elif (
                    user.target is store
                    and user.args[2] is source
                    and all(
                        value is not source
                        for value in pytree.tree_leaves(
                            (user.args[0], user.args[1], user.args[3:])
                        )
                    )
                    and isinstance(target := user.args[0], torch.fx.Node)
                    and isinstance(output := target.meta.get("val"), torch.Tensor)
                ):
                    if not converted and output.dtype == member.dtype:
                        continue
                    if not converted or not private_output_is_unread(output, read):
                        protect_masks = True
                        break
                else:
                    # Arithmetic, a numerical address, atomics, control flow,
                    # raw joins with unknown use, and stores to indirect targets
                    # can carry a changed word into another calculation.
                    protect_masks = True
                    break
        if protect_masks:
            break
    cute_env_state(env).uses_unsigned_member_values = protect_masks
    # A virtual integer stack may independently change a branch or a stored
    # checkpoint, even if this kernel never accesses a pointer-table member.
    # Enable numerical promotion at that unbind, separately from member rules.
    for node in nodes:
        if _has_promoted_integer_half(node):
            node.meta[_INTEGER_STACK_UNBIND] = True
            protect_masks = True
    cute_env_state(env).protect_numeric_coordinates = protect_masks
    from .table_column_masks import prepare_column_mask

    for read in reads:
        prepare_column_mask(read, protected=protect_masks)
    if protect_masks:
        for node in nodes:
            value = node.meta.get("val")
            if (
                node.op in ("call_function", "placeholder")
                and node.target is not load
                and isinstance(value, torch.Tensor)
                and (
                    value.dtype.is_floating_point
                    or value.dtype in (torch.int16, torch.int32, torch.int64)
                )
            ):
                # A runtime loop can receive its computed K operand in a
                # placeholder instead of in the node that produced it.
                node.meta["preserve_computed_numeric_padding"] = True


def unsigned_word_numeric_type(
    dtype: torch.dtype | None,
    device_function: DeviceFunction,
    *,
    member_cast: Node | None = None,
) -> str | None:
    """The declared word type when CuTe can hold a numeric input signed or widened."""
    if (
        dtype is None
        or dtype not in (torch.uint8, torch.uint32)
        or not isinstance(device_function, DeviceFunction)
    ):
        return None
    env = CompileEnvironment.current()
    return (
        env.backend.dtype_str(dtype)
        if cute_env_state(env).uses_unsigned_member_values
        or (member_cast is not None and member_cast.meta.get(_UNSIGNED_MEMBER_CAST))
        else None
    )


_UNSIGNED_ORDERED_OPS = frozenset(
    {
        torch.ops.aten.gt.Tensor,
        torch.ops.aten.gt.Scalar,
        torch.ops.aten.ge.Tensor,
        torch.ops.aten.ge.Scalar,
        torch.ops.aten.lt.Tensor,
        torch.ops.aten.lt.Scalar,
        torch.ops.aten.le.Tensor,
        torch.ops.aten.le.Scalar,
        torch.ops.aten.eq.Tensor,
        torch.ops.aten.eq.Scalar,
        torch.ops.aten.ne.Tensor,
        torch.ops.aten.ne.Scalar,
        torch.ops.aten.sign.default,
        torch.ops.prims.gt.default,
        torch.ops.prims.ge.default,
        torch.ops.prims.lt.default,
        torch.ops.prims.le.default,
        torch.ops.prims.eq.default,
        torch.ops.prims.ne.default,
        torch.ops.prims.sign.default,
    }
)


def unsigned_member_ordered_operand(
    value: ast.AST, dtype: torch.dtype, op: object, device_function: DeviceFunction
) -> ast.AST:
    if op not in _UNSIGNED_ORDERED_OPS:
        return value
    return unsigned_word_numeric_expr(value, dtype, device_function)


def unsigned_word_numeric_expr(
    expr: ast.AST, dtype: torch.dtype | None, device_function: DeviceFunction
) -> ast.AST:
    carrier = unsigned_word_numeric_type(dtype, device_function)
    if carrier is None:
        return expr
    return expr_from_string(f"{carrier}({{value}})", value=expr)


def promoted_stack_operands(
    values: list[ast.AST],
    dtypes: list[torch.dtype],
    result_dtype: torch.dtype,
    device_function: DeviceFunction,
    *,
    has_type_witness: bool = False,
    unbind: Node | None = None,
) -> list[ast.AST] | None:
    """Numerical inputs to a stack that promotes integers, or its user."""
    widened = any(dtype != result_dtype for dtype in dtypes)
    # A bf16 stack can mix integers with bf16. Give both sides of the
    # device selection its declared type, even for a bf16 operand held
    # in a wider register.
    promote_all = widened and result_dtype is torch.bfloat16
    member_promotion = widened and (
        unbind is not None
        or any(dtype in (torch.uint8, torch.uint32) for dtype in dtypes)
    )
    if not (has_type_witness or member_promotion or promote_all):
        return None
    env = CompileEnvironment.current()
    backend = env.backend
    member_values = cute_env_state(env).uses_unsigned_member_values
    integer_unbind = unbind is not None and unbind.meta.get(_INTEGER_STACK_UNBIND)
    if not (
        has_type_witness
        or integer_unbind
        or promote_all
        or (member_values and member_promotion)
    ):
        return None
    promoted: list[ast.AST] = []
    for value, dtype in zip(values, dtypes, strict=True):
        if not member_values and dtype == result_dtype:
            promoted.append(backend.cast_ast(value, dtype) if promote_all else value)
            continue
        operand = unsigned_word_numeric_expr(value, dtype, device_function)
        if dtype is torch.uint64 and result_dtype.is_floating_point:
            # Global uint64 tensors travel in signed Int64 registers. Give a
            # numerical conversion the unsigned word before converting to float.
            operand = expr_from_string("cutlass.Uint64({value})", value=value)
        elif not member_values or (
            dtype in (torch.float16, torch.bfloat16) and dtype != result_dtype
        ):
            # Materialize the input's declared width before extending a narrow
            # integer or a 16-bit float held in a wider pointwise register.
            operand = backend.cast_ast(operand, dtype)
        conversion = integer_to_float_expr(
            operand, result_dtype, dtype, device_function
        )
        promoted.append(
            conversion
            if conversion is not None
            else backend.cast_ast(operand, result_dtype)
        )
    return promoted


# The float dtypes a number is rounded to where the backend converts it, by
# the suffix of the rounded constant's name.  A 16-bit conversion is read
# back in fp32 by the operations that the backend computes there.  A fill is
# a tensor of its dtype: the DSL folds arithmetic on its value in Python
# doubles (``1.0 - cutlass.Float32(1.7)`` is ``Float32(-0.7)``, where
# ``1 - fp32(1.7)`` is -0.70000005) and a wider operation reads the double,
# so an fp32 fill is rounded as well.  An fp64 value is the Python number.
_ROUNDED_SUFFIX = {
    torch.float16: "fp16",
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
}


# The dtypes of an integer scalar source: a SymInt's, and a traced integer's.
_INTEGER_SOURCES = frozenset(
    {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}
)


def _is_rounded(dtype: torch.dtype, fill: bool) -> bool:
    return dtype in _ROUNDED_SUFFIX and (fill or dtype != torch.float32)


def _divides_a_truncated_quotient(dtype: torch.dtype) -> bool:
    """Whether a scalar that the node being lowered converts to ``dtype``,
    a 16-bit float, is the divisor of its truncating or floor division: a
    tensor divided by a scalar is the one such node that converts a
    scalar."""
    node = V.current_node
    if (
        dtype not in (torch.float16, torch.bfloat16)
        or node is None
        or not rounds_its_quotient(node)
    ):
        return False
    divisor = node.args[1]
    return not (
        isinstance(divisor, torch.fx.Node)
        and isinstance(divisor.meta["val"], torch.Tensor)
    )


def scalar_read_dtype(dtype: torch.dtype) -> torch.dtype:
    """The dtype in which the node being lowered reads a scalar that it
    converts to ``dtype``: fp32 for the divisor of a truncating or floor
    division of a 16-bit tensor, ``dtype`` itself otherwise.

    Eager multiplies such a quotient by the reciprocal of the scalar's fp32
    number (``inductor_lowering._rounds_before_truncating``), so the number
    is not rounded to the 16-bit dtype there.  Every ``to_dtype`` of the
    backend that converts a scalar asks: the pointwise handler's and the
    computed fragment's."""
    return torch.float32 if _divides_a_truncated_quotient(dtype) else dtype


def config_constant_in_dtype(
    x: ast.AST,
    dtype: torch.dtype,
    device_function: DeviceFunction,
    fill: bool = False,
    integer: bool = False,
) -> ast.AST | None:
    """``x`` converted to ``dtype`` when ``x`` is a constant of the config
    and ``dtype`` a 16-bit float, or fp32 for a ``fill`` and for an
    ``integer`` constant, as a tensor of the dtype holds the constant; None
    for any other conversion.

    A constant of the config (a tunable, or a value that the host computes
    from one) is a ``cutlass.Constexpr`` parameter of the kernel: a Python
    number when the kernel is traced.  The DSL converts a number by giving
    it the type, and keeps its double.  As an operand of 16-bit arithmetic
    the number is rounded when the DSL emits it, but a 16-bit operation that
    is computed in fp32 converts it once more and reads the double:
    ``torch.fmod(x_fp16, e)`` for a tunable ``e`` of 0.7 would divide by
    0.7, where eager, and the kernel with ``e`` as an argument, divide by
    fp16's 0.7001953125.

    The kernel's first statements convert the constant, once, while the
    kernel is traced: ``e_fp16 = cutlass.Int32(_cute_constant_bits(e,
    'float16')).bitcast(cutlass.Float32)``.  ``_cute_constant_bits`` is a
    Python function (``dtypes.constant_bits``) that the trace calls with
    the number: it rounds as ``round_scalar`` rounds a literal at codegen,
    which is eager's conversion, and returns the bits of the result's fp32
    number.  The bit-cast, which is how the backend writes a negative zero,
    makes the constant a value of the kernel's IR, and no Python number:
    the DSL folds no arithmetic on it in doubles, and a negative zero keeps
    its sign beside a positive one (the DSL's float constants do not tell
    the two apart).  Each use converts that name, ``cutlass.Float16(e_fp16)``:
    the spelling of a conversion of a name, which every pass that reads the
    kernel's text knows to be pure; a bit-cast inside a loop would be a
    call that none of them knows.  The host function, the kernel's
    parameters and its launch are unchanged: no call of the kernel computes
    anything for the conversion, and the kernel is compiled for the
    constant's own value as before.  The name is new to the kernel and to
    the user's function, whose arguments the kernel takes by their names.

    An int constant is rounded for an fp32 operand as well: the DSL's cast
    of a Python int rounds the int's double, where eager reads the int as
    an integer scalar and rounds it once."""
    if not (
        isinstance(x, ast.Name)
        and dtype in _ROUNDED_SUFFIX
        and (integer or _is_rounded(dtype, fill))
    ):
        return None
    constants = [
        argument
        for argument in device_function.arguments
        if isinstance(argument, ConstExprArg)
    ]
    constant = next((c for c in constants if c.name == x.id), None)
    if constant is None:
        return None
    # A constant that the host code writes as a number (a block size) is
    # known here: it is rounded as a literal is, and keeps the DSL's
    # conversion of its name where the dtype holds it.
    written = _number(ast.parse(constant.host_str(), mode="eval").body)
    if written is not None:
        return fill_literal_in_dtype(written, dtype)
    # Any other constant is a number only once the kernel is traced.  One
    # statement per constant and dtype binds it.
    key = f"{x.id}_{_ROUNDED_SUFFIX[dtype]}"
    bound = device_function.cute_state.rounded_constants
    if key not in bound:
        code = HostFunction.current().fn.__code__
        taken = (*code.co_varnames, *code.co_names)
        rounded = device_function.new_var(key, dce=True)
        while rounded in taken:
            rounded = device_function.new_var(key, dce=True)
        bits = f"_cute_constant_bits({x.id}, {str(dtype).removeprefix('torch.')!r})"
        device_function.preamble.append(
            statement_from_string(
                f"{rounded} = cutlass.Int32({bits}).bitcast(cutlass.Float32)"
            )
        )
        bound[key] = rounded
    backend = CompileEnvironment.current().backend
    return backend.cast_ast(expr_from_string(bound[key]), dtype)


def _number(x: ast.AST) -> int | float | None:
    """The number that the expression ``x`` writes, if it writes one."""
    negative = False
    if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
        negative, x = True, x.operand
    value = x.value if isinstance(x, ast.Constant) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return -value if negative else value


def literal_number(x: ast.AST, device_function: DeviceFunction) -> int | float | None:
    """The number that ``x`` is where the kernel's text says so: a literal,
    or a name that one statement of the open device blocks binds to one.

    A value of the config that device code reads (a tunable registered in
    the device loop, or a number computed from one there) is written as a
    literal, and a pointwise operation loads its operand into a name:
    ``v_1 = 0.7``."""
    if isinstance(x, ast.Name):
        bound = _bound_once(x.id, device_function)
        return None if bound is None else _number(bound)
    return _number(x)


def _bound_once(name: str, device_function: DeviceFunction) -> ast.AST | None:
    """What the one statement of the open device blocks that binds ``name``
    binds it to, or None when none or several do."""
    bound = [
        statement.value
        for block in device_function.codegen.statements_stack[1:]
        for statement in block
        if isinstance(statement, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == name
            for target in statement.targets
        )
    ]
    return bound[0] if len(bound) == 1 else None


def _bound_nowhere_else(name: str, device_function: DeviceFunction) -> bool:
    """Whether no statement inside a statement of the open device blocks (a
    loop's or a branch's body) binds ``name``: ``_bound_once`` reads the
    blocks' own statements, and a loop that is closed rebinds what it
    carries in its body."""
    return not any(
        isinstance(node, ast.Name)
        and node.id == name
        and isinstance(node.ctx, ast.Store)
        for block in device_function.codegen.statements_stack[1:]
        for statement in block
        if not isinstance(statement, ast.Assign)
        for node in ast.walk(statement)
    )


# The DSL's float types.  A constant of one holds the Python double that it
# is made of, whatever the type's width, and an operation of two computes
# with those doubles: the fold has one kind for them.
_DSL_FLOAT_TYPES = frozenset(
    {"cutlass.Float16", "cutlass.BFloat16", "cutlass.Float32", "cutlass.Float64"}
)
_DSL_FLOAT = "float"
# Its integer types, by their width and whether they are signed.  A constant
# of one holds a Python int that the type holds: the DSL wraps the int that a
# constant is made of, and the result of every operation, to the width.
_DSL_INTEGER_TYPES: dict[str, tuple[int, bool]] = {
    f"cutlass.{'Int' if signed else 'Uint'}{bits}": (bits, signed)
    for bits in (8, 16, 32, 64)
    for signed in (True, False)
}
# Its bool, an integer type of one bit whose constant is 0 or 1, and the
# types that it gives a Python int beside one of its constants.
_DSL_BOOLEAN = (1, True)
_DSL_INT32 = (32, True)
_DSL_INT64 = (64, True)
# The Python operators that the DSL applies to two constants: the
# arithmetic, for which two bools are Int32s, ...
_PYTHON_ARITHMETIC: dict[type[ast.operator], Callable[..., object]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
# ... the operations of integers and bools alone ...
_PYTHON_INTEGER_OPERATIONS: dict[type[ast.operator], Callable[..., object]] = {
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}
# ... and the comparisons, also where the kernel's text calls one by name.
_PYTHON_COMPARISONS: dict[type[ast.cmpop], Callable[..., object]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_OPERATOR_COMPARISONS: dict[str, Callable[..., object]] = {
    f"operator.{fn.__name__}": fn for fn in _PYTHON_COMPARISONS.values()
}

if TYPE_CHECKING:
    # A number of the kernel's text as the DSL has it when it traces the
    # kernel: the kind (None for a Python number, ``_DSL_FLOAT``, or the
    # width and signedness of an integer type) and the Python number.
    _Kind = tuple[int, bool] | str | None
    _Constant = tuple[_Kind, int | float | bool]


def _dsl_constant(kind: _Kind, value: float) -> _Constant | None:
    """The DSL's constant of the type ``kind`` made of the Python number
    ``value``, as the type's constructor makes one (``Integer.__init__``,
    ``Float.__init__``, ``Boolean.__init__``), or None where the constructor
    raises or its result is the host's to say.

    A float type keeps the double.  The bool is the number's truth.  An
    integer type truncates a float that it holds (a NaN and an infinity
    raise, and one beyond its range converts as the host's C cast does), and
    wraps an int to its width, of the ints that a C integer holds."""
    assert kind is not None
    if kind == _DSL_FLOAT:
        return kind, float(value)
    assert isinstance(kind, tuple)
    bits, signed = kind
    if bits == 1:
        return kind, int(bool(value))
    low = -(1 << (bits - 1)) if signed else 0
    if isinstance(value, float):
        if not (math.isfinite(value) and low <= value <= low + (1 << bits) - 1):
            return None
        return kind, int(value)
    if not -(1 << 63) <= value < (1 << 64):
        return None
    return kind, (int(value) - low) % (1 << bits) + low


def _as_dsl_constant(number: _Constant) -> _Constant | None:
    """``number`` as the DSL types it where an operation has it beside one
    of its constants (``as_numeric``): a Python bool is its bool, an int an
    Int32 or, beyond that range, an Int64, and a float a float."""
    kind, value = number
    if kind is not None:
        return number
    if isinstance(value, bool):
        return _dsl_constant(_DSL_BOOLEAN, value)
    if isinstance(value, int):
        fits = -(1 << 31) <= value < (1 << 31)
        return _dsl_constant(_DSL_INT32 if fits else _DSL_INT64, value)
    return _DSL_FLOAT, value


def _promoted_kind(a: _Kind, b: _Kind, arithmetic: bool) -> _Kind:
    """The type that the DSL converts two constants to ahead of an operation
    (``_binary_op_type_promote``): a float where one is a float, an Int32
    for two bools of an arithmetic operation, and for two integer types the
    wider one, or of a signed and an unsigned one the unsigned one unless
    the signed one is wider."""
    if a == b and not (arithmetic and a == _DSL_BOOLEAN):
        return a
    if _DSL_FLOAT in (a, b):
        return _DSL_FLOAT
    if a == b:
        return _DSL_INT32
    assert isinstance(a, tuple)
    assert isinstance(b, tuple)
    if a[1] != b[1]:
        unsigned, signed = (a, b) if b[1] else (b, a)
        return unsigned if unsigned[0] >= signed[0] else signed
    return a if a[0] >= b[0] else b


def _folded(
    compute: Callable[..., object],
    left: _Constant,
    right: _Constant,
    *,
    arithmetic: bool = False,
    comparison: bool = False,
) -> _Constant | None:
    """What ``compute``, a Python operator, of two numbers of the kernel's
    text is when the DSL traces the kernel, or None where that is no number
    (Python raises, or the DSL does).

    Two Python numbers are Python's to compute.  With one of the DSL's
    constants among them the DSL computes (``_binary_op``): it types a
    Python number (``_as_dsl_constant``), converts both to one type
    (``_promoted_kind``), applies the Python operator to the two Python
    numbers and makes a constant of the result: a bool of a comparison, a
    float of a ``/`` of integers (Python's quotient of the two ints), a bool
    of the arithmetic of two of its bools, and else one of the common type,
    which wraps an integer result to the type's width.

    So an integer stays an integer: ``Int64(2**53 + 1) % 2`` is 1.  An
    Int32 product wraps (``Int32(2**30) * 6`` is ``-2**31``).  An integer
    beside a float is converted first, also for a comparison, where Python
    compares the int itself (``Int64(2**53 + 1) == Float64(2.0**53)`` is
    true to the DSL).  A ``%`` is Python's, with the divisor's sign."""
    if compute is operator.lshift and not right[1] <= 128:
        # Python computes such an int, of a size that the count gives.
        return None
    operands = _converted_operands(left, right, arithmetic)
    if operands is None:
        return None
    kind, a, b = operands
    value = compute(a, b)
    if kind is not None:
        if comparison:
            kind = _DSL_BOOLEAN
        elif compute is operator.truediv and kind != _DSL_FLOAT:
            kind = _DSL_FLOAT
        elif arithmetic and left[0] == right[0] == _DSL_BOOLEAN:
            kind = _DSL_BOOLEAN
    assert isinstance(value, (bool, int, float))
    return (kind, value) if kind is None else _dsl_constant(kind, value)


def _converted_operands(
    left: _Constant, right: _Constant, arithmetic: bool
) -> tuple[_Kind, float, float] | None:
    """The kind and the two Python numbers that an operation of ``left`` and
    ``right`` computes with: the numbers as they are for two Python numbers,
    and else both converted to the DSL's common type (``_promoted_kind``).
    None where a conversion is none."""
    if left[0] is None and right[0] is None:
        return None, left[1], right[1]
    typed_left, typed_right = _as_dsl_constant(left), _as_dsl_constant(right)
    if typed_left is None or typed_right is None:
        return None
    kind = _promoted_kind(typed_left[0], typed_right[0], arithmetic)
    typed_left = _dsl_constant(kind, typed_left[1])
    typed_right = _dsl_constant(kind, typed_right[1])
    if typed_left is None or typed_right is None:
        return None
    return kind, typed_left[1], typed_right[1]


# How the backend writes an infinity that the kernel writes
# (``scalar_literal_expr``): a call, and no literal of Python's.
_WRITTEN_INFINITIES = {"float('inf')": math.inf, "float('-inf')": -math.inf}


def _traced_constant(
    x: ast.AST,
    device_function: DeviceFunction,
    names: dict[str, _Constant | None] | None = None,
    infinities: bool = False,
) -> _Constant | None:
    """The number that ``x`` is when the DSL traces the kernel, with its
    kind (``traced_number``).  ``names`` holds the names that this
    evaluation has read: a name that the sums above it share
    (``fill = fill + fill``, thirty times) is evaluated once.
    ``infinities``: an infinity that the kernel writes, ``float('inf')``,
    is a number too (``traced_number``)."""
    if names is None:
        names = {}
    if isinstance(x, ast.Name):
        if x.id not in names:
            # A grid coordinate can be rebound in terms of its previous
            # value. Such a cycle cannot denote a constant.
            names[x.id] = None
            bound = _bound_once(x.id, device_function)
            names[x.id] = (
                None
                if bound is None or not _bound_nowhere_else(x.id, device_function)
                else _traced_constant(bound, device_function, names, infinities)
            )
        return names[x.id]
    if isinstance(x, ast.Constant):
        value = x.value
        return (None, value) if isinstance(value, (bool, int, float)) else None
    if isinstance(x, ast.UnaryOp):
        operand = _traced_constant(x.operand, device_function, names, infinities)
        if operand is None:
            return None
        kind, value = operand
        if isinstance(x.op, ast.USub):
            if kind is None:
                return None, -value
            # The DSL refuses the negation of its bool.
            return None if kind == _DSL_BOOLEAN else _dsl_constant(kind, -value)
        if isinstance(x.op, ast.Invert) and kind is None and type(value) is int:
            # Python's.  Of one of its constants the DSL builds the kernel's
            # code: a value, as the device computes it.
            return None, ~value
        return None
    if isinstance(x, ast.Compare) and len(x.ops) == 1:
        # The kernel's statements are nodes of subclasses of ``ast``'s.
        compare = next(
            (fn for op, fn in _PYTHON_COMPARISONS.items() if isinstance(x.ops[0], op)),
            None,
        )
        left = _traced_constant(x.left, device_function, names, infinities)
        right = _traced_constant(x.comparators[0], device_function, names, infinities)
        if compare is None or left is None or right is None:
            return None
        return _folded(compare, left, right, comparison=True)
    if isinstance(x, ast.BinOp):
        left = _traced_constant(x.left, device_function, names, infinities)
        right = _traced_constant(x.right, device_function, names, infinities)
        if left is None or right is None:
            return None
        for operations, arithmetic in (
            (_PYTHON_ARITHMETIC, True),
            (_PYTHON_INTEGER_OPERATIONS, False),
        ):
            for op, compute in operations.items():
                if isinstance(x.op, op):
                    return _folded(compute, left, right, arithmetic=arithmetic)
        return None
    if not isinstance(x, ast.Call) or x.keywords:
        return None
    function = ast.unparse(x.func)
    if infinities and ast.unparse(x) in _WRITTEN_INFINITIES:
        return None, _WRITTEN_INFINITIES[ast.unparse(x)]
    arguments = [
        _traced_constant(argument, device_function, names, infinities)
        for argument in x.args
    ]
    if any(argument is None for argument in arguments):
        return None
    if len(arguments) == 2:
        left, right = arguments
        assert left is not None
        assert right is not None
        if function in _OPERATOR_COMPARISONS:
            compare = _OPERATOR_COMPARISONS[function]
            return _folded(compare, left, right, comparison=True)
        if function != "_cute_python_mod":
            return None
        # The helper's remainder (``integer_helpers.python_mod``): Python's
        # of two Python ints.  Of the DSL's constants it computes in the
        # type of their sum, the DSL's own ``%`` for an unsigned one, and
        # builds the kernel's code for a signed one: a value.
        if left[0] is None and right[0] is None:
            if isinstance(left[1], float) or isinstance(right[1], float):
                return None
            return None, left[1] % right[1]
        total = _folded(operator.add, left, right, arithmetic=True)
        if total is None or not isinstance(total[0], tuple) or total[0][1]:
            return None
        left, right = (
            _dsl_constant(total[0], left[1]),
            _dsl_constant(total[0], right[1]),
        )
        if left is None or right is None:
            return None
        return _folded(operator.mod, left, right, arithmetic=True)
    if len(arguments) != 1:
        return None
    (argument,) = arguments
    assert argument is not None
    kind, value = argument
    if function in _DSL_FLOAT_TYPES:
        return _dsl_constant(_DSL_FLOAT, value)
    if function == "cutlass.Boolean":
        return _dsl_constant(_DSL_BOOLEAN, value)
    if function in _DSL_INTEGER_TYPES:
        return _dsl_constant(_DSL_INTEGER_TYPES[function], value)
    if function == "abs":
        # Python's, and of one of its constants the DSL's, of the type.
        return (None, abs(value)) if kind is None else _dsl_constant(kind, abs(value))
    return None


def traced_number(
    x: ast.AST,
    device_function: DeviceFunction,
    infinities: bool = False,
    *,
    names: dict[str, _Constant | None] | None = None,
) -> int | float | bool | None:
    """The number that ``x`` is to the DSL when it traces the kernel, where
    the kernel's text says so, else None: a literal, the DSL's conversion of
    a number to one of its types (a fill: ``full = cutlass.Float32(0.0)``; a
    conversion of one: ``cutlass.Float64(full)``), a name that one statement
    of the open device blocks binds to either and none inside them binds
    again, and the negation, the ``abs``, the sum, difference, product,
    quotient, floor quotient or remainder and the comparison of such
    numbers, and the ``&``, ``|``, ``^``, ``<<`` or ``>>`` of integers,
    which the DSL computes itself, in Python.

    The number is the one that the DSL computes, with the types that it
    gives its constants (``_folded``): an integer type wraps what a
    conversion and an operation give it, a float type keeps the Python
    double, and two constants of different types are converted to one type
    ahead of the operation.  Python's arithmetic on the numbers alone is
    another one for an Int32 product that wraps, and the double of an
    integer is another one past 2**53.

    A value of the kernel (a load, an argument, a constant written by its
    bits, the result of a ``cute.math`` function, of a select or of the
    ``~`` of one of the DSL's constants) is none, and neither is an
    operation for which Python or the DSL raises (a division by zero, a
    conversion of a NaN to an integer).

    The text says which number a name is, not whether it still is one where
    a statement reads it (``zero_divisor_of_numbers``).

    ``infinities``: an infinity that the kernel writes (``float('inf')``,
    which the DSL holds as a Python number as well) counts.  The rounding of
    the numbers of an operation does not ask for it: an infinity is the
    same in every float dtype.  A conversion to an 8-bit float does
    (``number_to_fp8_expr``): ``float8_e4m3fn`` has none. The optional
    ``names`` starts with known constants and records the bindings visited,
    including unresolved parameters."""
    try:
        constant = _traced_constant(x, device_function, names, infinities)
    except (ArithmeticError, TypeError, ValueError):
        return None
    return None if constant is None else constant[1]


# The operands that the divisions of a node's lowering read, where those are
# not all of its operands: a power by a scalar divides in the rows of its
# table that are reciprocals (``pow_tensor_scalar``), of its base alone, and
# ``torch.addcdiv(x, a, b)`` divides ``a`` by ``b``.
_DIVIDED_OPERANDS: dict[object, tuple[int, ...]] = {
    torch.ops.aten.pow.Tensor_Scalar: (0,),
    torch.ops.aten.addcdiv.default: (1, 2),
}


def _pointwise(node: torch.fx.Node) -> bool:
    """Whether ``node``'s lowering is pointwise: straight-line code of its
    operands, and no loop of its own carries a value in a name (a
    reduction's does)."""
    return isinstance(node.meta.get("lowering"), PointwiseLowering)


def _fill_value(node: torch.fx.Node) -> object:
    """What the fill ``node`` fills with, or ``node`` itself when it is no
    fill (``torch.full``, ``torch.full_like``, ``torch.zeros_like`` and the
    like, ``torch.scalar_tensor``, ``hl.full``, ``hl.zeros``)."""
    if node.target is torch.ops.aten.scalar_tensor.default:
        return node.args[0]
    if node.target is torch.ops.aten.full.default or node.target is hl_full:
        return node.args[1]
    return node


def _a_number_when_traced(value: object, device_function: DeviceFunction) -> bool:
    """Whether ``value``, an argument of a node of the device graph, is a
    number to the DSL when it traces the kernel, by what the graph says: a
    Python number, a value of the config (a tunable that the device loop
    declares, a number computed from such tunables), a fill of either, a
    copy or a view of such a value (``_SAME_ELEMENTS``), or a pointwise
    operation of such values alone (``reads_numbers_alone``): their
    arithmetic, a conversion, a power.  Whether the DSL computes that
    operation itself is the text's to say (``traced_number``): it does not
    compute a ``cute.math`` function or a select.

    A value that a loop carries is none, whatever it was before the loop:
    ``l_i = hl.zeros(...)`` ahead of a loop that adds to it is the fill in
    the kernel's text up to the loop, and the loop's result after it
    (``acc / l_i``).  The graph tells the two apart, where the text has one
    name: the fill is the node itself, the carried value a node of the
    loop's."""
    if not isinstance(value, torch.fx.Node):
        return isinstance(value, (int, float))
    fake = value.meta.get("val")
    if isinstance(fake, torch.Tensor):
        value = value_before_copies(value, device_function)
        if value is None:
            return False
        filled = _fill_value(value)
        if filled is not value:
            return _a_number_when_traced(filled, device_function)
        if value.target in _SAME_ELEMENTS:
            # A copy or a view of a number is that number.
            return _a_number_when_traced(value.args[0], device_function)
        return _pointwise(value) and reads_numbers_alone(value, device_function)
    if isinstance(fake, (torch.SymInt, torch.SymFloat, torch.SymBool)):
        resolved = HostFunction.current().resolve_tunable_expr(
            # pyrefly: ignore [bad-argument-type]
            fake._sympy_(),
            device_function.config,
        )
        return isinstance(resolved, (int, float))
    return isinstance(fake, (int, float))


def reads_numbers_alone(node: torch.fx.Node, device_function: DeviceFunction) -> bool:
    """Whether every tensor and scalar that ``node`` reads is a number to the
    DSL when it traces the kernel (``_a_number_when_traced``): the DSL then
    computes ``node``'s arithmetic itself, in Python.

    Every node among its arguments is asked, also one inside a list: the
    reduction that a mean's node divides stands in a keyword's list
    (``_extra_args``), and the mean of a tile is no number
    (``torch.rsqrt(mean + 1e-6)``).

    Each node is asked once a device function: the result of every
    pointwise node asks, and a walk of the paths to a value that the sums
    above it share (``fill = fill + fill``, thirty times) does not end."""
    known = device_function.cute_state.numbers_alone
    if node not in known:
        nodes = node.all_input_nodes
        numbers = [
            arg
            for arg in (*node.args, *node.kwargs.values())
            if isinstance(arg, (int, float))
        ]
        known[node] = bool(nodes or numbers) and all(
            _a_number_when_traced(arg, device_function) for arg in nodes
        )
    return known[node]


def _root_in_a_power_of_a_number(
    node: torch.fx.Node, device_function: DeviceFunction
) -> bool:
    """Whether ``node`` is ``x ** -0.5`` in fp32 or fp64 of a number: the
    row of a power by a scalar that is eager's reciprocal square root
    (``pow_tensor_scalar``), which ``reciprocal_root_of_a_number`` writes.
    The exponent is the literal, or a value of the config that is -0.5 in
    the config that the code is generated for."""
    fake = node.meta.get("val")
    if not (
        functional_target(node) is torch.ops.aten.pow.Tensor_Scalar
        and len(node.args) > 1
        and isinstance(fake, torch.Tensor)
        and fake.dtype in (torch.float32, torch.float64)
        and reads_numbers_alone(node, device_function)
    ):
        return False
    exponent = node.args[1]
    if isinstance(exponent, torch.fx.Node):
        symbol = exponent.meta.get("val")
        if not isinstance(symbol, torch.SymFloat):
            return False
        exponent = HostFunction.current().resolve_tunable_expr(
            # pyrefly: ignore [bad-argument-type]
            symbol._sympy_(),
            device_function.config,
        )
    return isinstance(exponent, float) and exponent == -0.5


def _holds_a_root(value: torch.fx.Node, device_function: DeviceFunction) -> bool:
    """Whether such a root is among the numbers that ``value``, a tensor of
    the device graph, is computed from, itself included, by the walk of
    ``_a_number_when_traced``: through a copy or a view, the argument of a
    loop's or a branch's graph, and the operands of a pointwise operation
    of numbers alone.  A fill holds none.  Each node is asked once."""
    known = device_function.cute_state.holds_a_root
    if value not in known:
        read = value_before_copies(value, device_function)
        held = False
        if read is not None and _fill_value(read) is read:
            if read.target in _SAME_ELEMENTS:
                source = read.args[0]
                held = isinstance(source, torch.fx.Node) and _holds_a_root(
                    source, device_function
                )
            elif _pointwise(read) and reads_numbers_alone(read, device_function):
                held = _root_in_a_power_of_a_number(read, device_function) or any(
                    _holds_a_root(arg, device_function)
                    for arg in read.all_input_nodes
                    if isinstance(arg.meta.get("val"), torch.Tensor)
                )
        known[value] = held
    return known[value]


def _expressions_with_a_root(
    device_function: DeviceFunction,
) -> frozenset[torch.fx.Node]:
    """The numbers of ``device_function``'s graphs that stand in one
    expression of numbers with a reciprocal root of a number in a power:
    the nodes that hold such a root (``_holds_a_root``), and every number
    that an operation of numbers joins with one of them, the fills among
    them.

    An expression does not end at a graph: the argument of a loop's or a
    branch's graph is the number that the enclosing graph passes in
    (``value_before_copies``), so a root inside a branch keeps the fill ahead of
    the branch, two graphs out as one, and a fill that a root reads keeps
    what a loop or a branch computes from it.  The function of a scan or
    a reduction is no part of one: its parameters are values, and no node
    of the enclosing graph is passed for them.  The graphs are walked once
    a device function."""
    from ..device_ir import NodeArgsGraphInfo

    state = device_function.cute_state
    if state.root_expressions is None:
        numbers = {
            node
            for info in device_function.graph_infos()
            # A graph with parameters of its own (``HelperFunctionGraphInfo``)
            # has more placeholders than arguments passed in.
            if not isinstance(info, NodeArgsGraphInfo)
            or len(info.graph.find_nodes(op="placeholder")) == len(info.node_args)
            for node in info.graph.nodes
            if isinstance(node.meta.get("val"), torch.Tensor)
            and _a_number_when_traced(node, device_function)
        }
        joined: dict[torch.fx.Node, list[torch.fx.Node]] = {n: [] for n in numbers}

        def join(one: torch.fx.Node, other: torch.fx.Node) -> None:
            if other is not one and other in numbers:
                joined[one].append(other)
                joined[other].append(one)

        for node in numbers:
            for arg in node.all_input_nodes:
                join(node, arg)
            if node.op == "placeholder":
                # The argument of a loop's or a branch's graph.
                passed = value_before_copies(node, device_function)
                if passed is not None:
                    join(node, passed)
        kept = {node for node in numbers if _holds_a_root(node, device_function)}
        pending = list(kept)
        while pending:
            for other in joined[pending.pop()]:
                if other not in kept:
                    kept.add(other)
                    pending.append(other)
        state.root_expressions = frozenset(kept)
    return state.root_expressions


def keeps_the_dsls_doubles(node: object, device_function: DeviceFunction) -> bool:
    """Whether ``node`` is a number of an expression of numbers alone that
    holds the reciprocal root of a number in a power (``x ** -0.5`` in fp32
    or fp64, ``_expressions_with_a_root``).  Such an expression is left as
    the DSL computes it, as it was before the numbers of an operation were
    rounded: its fills keep their doubles, no operand and no result of it
    is rounded, and the root is Python's power, so the whole expression is
    computed in doubles and rounded where a store or a conversion of a
    value reads it.

    The root is the one row for which no statement gives eager's number.
    Eager's is the device's ``rsqrtf``, which is not the nearest fp32 for
    474 of the 2,000 numbers 0.01 to 20.00; the compiler computes
    ``cute.math.rsqrt`` of a constant itself, as ``1 / sqrt(x)``, also of a
    constant that is written by its bits; and Python's power, rounded, is
    the nearest fp32.  With the nearest fp32 as the root, a product that
    reads it was an ulp off where the doubles' product, rounded once, is
    eager's: ``(torch.full_like(x, 5.3) ** -0.5) * 3.0`` was
    1.303116798400879 for eager's 1.3031166791915894.  So nothing of such
    an expression is another number than it was.

    The expression is the root's across the graphs of the device function:
    the fill ahead of a loop or a branch whose graph holds the root is
    kept, and so is another operation of numbers that reads a fill of the
    expression (``base * 0.3`` beside ``base ** -0.5``), in the same graph
    or in another."""
    try:
        DeviceFunction.current()
    except NoCurrentFunction:
        return False
    return isinstance(node, torch.fx.Node) and node in _expressions_with_a_root(
        device_function
    )


def zero_divisor_of_numbers(
    node: torch.fx.Node,
    dividend: ast.AST,
    divisor: ast.AST,
    device_function: DeviceFunction,
    dtype: torch.dtype,
) -> ast.AST | None:
    """A zero for the float division or remainder ``dividend`` by
    ``divisor`` of ``node``'s lowering to divide by, where the DSL would
    compute the operation itself, else None.  ``dtype`` is the dtype that
    ``node`` computes in.

    A fill of a number that its dtype holds is the DSL's constant, and the
    DSL computes an operation of two numbers when it traces the kernel, in
    Python, which raises for a zero divisor (ZeroDivisionError) where the
    device has an infinity or a NaN: ``1.0 / torch.full_like(x, 0.0)`` did
    not compile.  The zero is written by its bits, as the backend writes a
    negative zero: a value of the kernel, which the device divides by.

    That takes a pointwise node that reads numbers alone
    (``reads_numbers_alone``, by the graph); the kernel's text then says
    which numbers (``traced_number``).  The text alone does not: it has one
    name for a fill and for what a loop makes of it.  Of a node whose
    divisions read some of its operands (``_DIVIDED_OPERANDS``) those are
    asked, whatever the others are.  A division of a tensor's elements, or by a value that
    a loop carries, is the device's as it was, and its text is unchanged; so
    is one inside the lowering of an operation that is not pointwise (a
    reduction's mean), which may carry a value of its own."""
    if not _divides_numbers(node, device_function):
        return None
    number = traced_number(divisor, device_function)
    if number is None or number != 0:
        return None
    if traced_number(dividend, device_function) is None:
        return None
    (bits,) = struct.unpack("<i", struct.pack("<f", float(number)))
    zero = f"cutlass.Int32({bits}).bitcast(cutlass.Float32)"
    if dtype == torch.float64:
        # An fp64 quotient is an fp64 value to what reads it (the select of
        # a power's table takes two values of one type).
        zero = f"cutlass.Float64({zero})"
    return expr_from_string(zero)


def _divides_numbers(node: torch.fx.Node, device_function: DeviceFunction) -> bool:
    """Whether the operands of the divisions and remainders of ``node``'s
    lowering are numbers to the DSL when it traces the kernel, by the graph:
    ``node`` is pointwise and reads numbers alone, or its divisions read
    operands that are numbers (``_DIVIDED_OPERANDS``)."""
    if not _pointwise(node):
        return False
    operands = _DIVIDED_OPERANDS.get(functional_target(node))
    if operands is None:
        return reads_numbers_alone(node, device_function)
    return all(
        _a_number_when_traced(node.args[index], device_function) for index in operands
    )


def remainder_of_numbers(
    node: torch.fx.Node,
    dividend: ast.AST,
    divisor: ast.AST,
    device_function: DeviceFunction,
    floored: bool = False,
) -> str | None:
    """The text of the remainder of ``dividend`` by ``divisor`` of ``node``'s
    lowering where the DSL would compute it itself, else None: the device's
    remainder (C's ``fmod``), or, ``floored``, ``torch.remainder``'s.  For
    two integers it is a text of ``{a}`` and ``{b}``, for two floats the
    number.

    ``%`` is the device's remainder for values of the kernel: C's, which
    has the dividend's sign, and is what ``torch.fmod``, the truncating and
    the floor division and the first step of ``torch.remainder`` are written
    with.  Of two numbers the DSL computes Python's, which has the
    divisor's sign, on the doubles that its constants hold:
    ``torch.fmod(torch.full_like(x, -7.0), 3.0)`` was 2.0 for eager's -1.0,
    and a zero remainder had the divisor's sign.

    Of two floats the remainder is computed here: ``math.fmod`` of the two
    numbers as the device holds them (fp32 numbers, unless the node computes
    in fp64), which is exact, as the device's is.  No text of Python's ``%``
    gives that number: Python adds the divisor to a remainder of the other
    sign, and the sum is rounded (``-1e-30 % 1.0`` is 1.0, and 1.0 less the
    divisor 0.0).  ``torch.remainder`` adds the divisor to a nonzero
    remainder of the other sign once, in the dtype that it computes in, and
    that sum is made here as well (``sum_in``).  A negative zero is written
    by its bits, as the backend writes one.

    Of two integers Python's remainder less the divisor is C's where the
    two signs differ: both are the dividend less a multiple of the divisor,
    and integers do not round.

    The numbers are the kernel's text's (``traced_number``) of a node that
    divides numbers alone (``_divides_numbers``), finite ones, and no zero
    divisor: the device has a NaN there (``zero_divisor_of_numbers``)."""
    if not _divides_numbers(node, device_function):
        return None
    try:
        left = _traced_constant(dividend, device_function)
        right = _traced_constant(divisor, device_function)
        if left is None or right is None:
            return None
        operands = _converted_operands(left, right, True)
    except (ArithmeticError, TypeError, ValueError):
        return None
    if operands is None:
        return None
    kind, a, b = operands
    if kind == _DSL_FLOAT or isinstance(a, float) or isinstance(b, float):
        return _float_remainder(node, float(a), float(b), floored)
    if floored or b == 0:
        return None
    value = a % b
    return "(({a}) % ({b}) - ({b}))" if value != 0 and (value < 0) != (a < 0) else None


def _float_remainder(
    node: torch.fx.Node, a: float, b: float, floored: bool
) -> str | None:
    """The number that the device's remainder of the floats ``a`` and ``b``
    is in ``node``'s lowering (``remainder_of_numbers``), as the text of a
    constant of the type that the lowering computes in, or None for
    operands that have none.

    That type is fp64 where the node computes in fp64 (``division_dtype``:
    the dtype that its tensor operands promote to, by their ranks too, and
    for ``x.fmod_(y)`` the wider one of the two), and fp32 for every other
    float dtype.  A 0-dim fp64 tensor beside an fp32 one of more dims does
    not promote it: eager rounds the 0-dim operand to fp32, where the DSL's
    conversion of that number keeps the double."""
    work = torch.float64 if division_dtype(node) == torch.float64 else torch.float32
    a, b = round_scalar(a, work), round_scalar(b, work)
    if not (math.isfinite(a) and math.isfinite(b)) or b == 0.0:
        return None
    value = math.fmod(a, b)
    if floored and value != 0.0 and (value < 0.0) != (b < 0.0):
        value = sum_in(value, b, work)
    backend = CompileEnvironment.current().backend
    literal = expr_from_string(backend.scalar_literal_expr(value))
    return ast.unparse(backend.cast_ast(literal, work))


def fill_literal_in_dtype(
    value: object, dtype: torch.dtype, computed: bool = False
) -> ast.AST | None:
    """The literal ``value`` as a tensor of ``dtype`` (fp16, bf16 or fp32)
    holds it, when that is another number (0.7 is 0.7001953125 in fp16),
    else None.  For a ``float8_e4m3fn`` or ``float8_e5m2`` tensor:
    ``_literal_in_fp8``.

    ``computed``: ``value`` is the result of a 16-bit operation and no
    number that is converted.  Eager's CUDA kernels compute a 16-bit
    operation in fp32 and convert the fp32 result to the dtype, two
    roundings: the product of fp16's 1.0009765625 and the scalar
    1.0004878044128418 is 1.0014648432843387 in doubles, which fp16 rounds
    to 1.0009765625, and 1.00146484375 in fp32, the midpoint of two fp16
    numbers, which fp16 rounds to the even one, 1.001953125.  Such a float
    is rounded to fp32 first.

    ``cutlass.Float16(0.7)`` keeps the double, as the conversion of a
    constant of the config does (``config_constant_in_dtype``): a 16-bit
    operation that is computed in fp32 would read 0.7 from the fill
    (``torch.fmod(x, torch.full_like(x, 0.7))``), where eager's fill holds
    the rounded value.  The literal is rounded here, when the kernel is
    compiled, as eager rounds it, by eager (``round_scalar``, on a CPU
    tensor outside the compiler's fake tensor mode): a float as the
    installed torch converts one (through fp32 in older versions, the
    double once since), to an infinity beyond the dtype's range, and an
    int as an integer scalar, converted in fp32.  A literal that the dtype
    holds exactly is left as it is, but for a negative zero.

    One that rounds to a zero or to an infinity, and the literal -0.0, is
    written by its bits, as the backend writes a negative zero
    (``scalar_literal_expr``): a value of the kernel, and no Python number.
    The DSL's constants do not tell a negative zero from the positive one
    (``torch.sign(torch.full_like(x, -0.0))`` computed a 0.0 that was that
    -0.0), and the DSL folds an operation of two numbers in Python, which
    raises where the device computes an infinity or a NaN:
    ``1.0 / torch.full_like(x, 1e-46)`` would divide by the zero that 1e-46
    is in fp32.  An fp64 tensor holds every float as it is: its literal
    -0.0 alone is written by its bits, an fp32's, widened (the zero of
    ``torch.floor_divide(torch.full_like(x, -0.0), 1.0)`` was +0.0)."""
    if (
        dtype == torch.float64
        and isinstance(value, float)
        and value == 0.0
        and math.copysign(1.0, value) < 0.0
    ):
        negative = "cutlass.Int32(-2147483648).bitcast(cutlass.Float32)"
        backend = CompileEnvironment.current().backend
        return backend.cast_ast(expr_from_string(negative), dtype)
    if dtype in FP8_DTYPES:
        return _literal_in_fp8(value, dtype)
    if (
        dtype not in _ROUNDED_SUFFIX
        or isinstance(value, bool)
        or not isinstance(value, (int, float))
    ):
        return None
    if computed and isinstance(value, float) and dtype != torch.float32:
        held = round_scalar(round_scalar(value, torch.float32), dtype)
    else:
        held = round_scalar(value, dtype)
    negative_zero = held == 0.0 and math.copysign(1.0, held) < 0.0
    if held == value and not negative_zero:
        return None
    backend = CompileEnvironment.current().backend
    if held == 0.0 or math.isinf(held):
        (bits,) = struct.unpack("<i", struct.pack("<f", held))
        text = f"cutlass.Int32({bits}).bitcast(cutlass.Float32)"
    else:
        text = backend.scalar_literal_expr(held)
    return backend.cast_ast(expr_from_string(text), dtype)


def _literal_in_fp8(value: object, dtype: torch.dtype) -> ast.AST | None:
    """The literal ``value`` as a ``float8_e4m3fn`` or ``float8_e5m2``
    tensor holds it, when that is another number, else None.

    The DSL keeps a number that the kernel writes as a Python double until
    it emits IR, and a conversion of it passes that double on:
    ``hl.full([tile], 1.9, dtype=torch.float8_e5m2).to(torch.int32)`` was
    the double's 1, where the tensor holds 2.0.  And ``float8_e4m3fn`` has
    no infinity: past its largest value, 448.0, eager's conversion has that
    value with the number's sign, where the DSL's constant is a NaN (the
    fill held 0x7F).  The literal is rounded here, when the kernel is
    compiled, as eager rounds it (``round_scalar``), once.

    An infinity of ``float8_e5m2`` stays a Python number: the DSL's
    constant of it is the infinity, where the instruction that converts a
    value of the kernel has the largest finite value.  A zero is written by
    its bits, as ``fill_literal_in_dtype`` writes one, and is a value of the
    kernel, which the instruction converts with its sign."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    held = round_scalar(value, dtype)
    negative_zero = held == 0.0 and math.copysign(1.0, held) < 0.0
    if math.isnan(held) or (held == value and not negative_zero):
        return None
    backend = CompileEnvironment.current().backend
    if held == 0.0:
        (bits,) = struct.unpack("<i", struct.pack("<f", held))
        text = f"cutlass.Int32({bits}).bitcast(cutlass.Float32)"
    elif math.isinf(held):
        text = "float('inf')" if held > 0.0 else "float('-inf')"
    else:
        text = backend.scalar_literal_expr(held)
    return backend.cast_ast(expr_from_string(text), dtype)


def converted_scalar(
    x: ast.AST,
    dtype: torch.dtype,
    src_dtype: torch.dtype | None,
    device_function: DeviceFunction,
    fill: bool = False,
    node: object = None,
) -> ast.AST | None:
    """``x``, a scalar of dtype ``src_dtype``, converted to ``dtype`` where
    that is not the DSL's own conversion of it, else None: an integer or a
    bool to a float (``integer_to_float_expr``), and a number that the DSL
    would convert through its double (``rounded_number``).  Every lowering
    that converts a scalar to a tensor's dtype asks here: the pointwise
    one, the fills, the store of a scalar, and the computed fragment's
    two.  ``node`` is the node that converts, where it is not the node
    being lowered: a fill."""
    # Round constants from the integer itself before considering the fp8
    # workaround. A rounded float has no integer conversion for MLIR to fold.
    converted = rounded_number(x, dtype, src_dtype, device_function, fill, node)
    if converted is None:
        converted = integer_to_float_expr(x, dtype, src_dtype, device_function, node)
    return converted


def bf16_integer_operand(
    value: ast.AST,
    traced: int | torch.SymInt | torch.Tensor,
    device_function: DeviceFunction,
) -> ast.AST:
    """A store or atomic operand with no conversion node in the graph."""
    dtype = scalar_value_dtype(traced)
    value = unsigned_word_numeric_expr(value, dtype, device_function)
    converted = converted_scalar(value, torch.bfloat16, dtype, device_function)
    if converted is not None:
        return converted
    return CompileEnvironment.current().backend.cast_ast(value, torch.bfloat16)


def rounded_number(
    x: ast.AST,
    dtype: torch.dtype,
    src_dtype: torch.dtype | None,
    device_function: DeviceFunction,
    fill: bool = False,
    node: object = None,
) -> ast.AST | None:
    """``x``, a scalar of dtype ``src_dtype``, as a tensor of ``dtype`` holds
    it, where ``x`` is a number when the kernel is traced and the DSL's
    conversion of that number is another one, else None: a constant of the
    config or a number of the kernel's text converted to a 16-bit float, or
    to the fp32 of a ``fill`` (``config_constant_in_dtype``,
    ``literal_number``).  An int is converted for an fp32 operand or store
    as well, a constant of the config always and one of the kernel's text
    where a double does not hold it: the DSL's cast of a Python int rounds
    the int's double.  A float in an fp32 operand or store is the DSL's to
    convert.  A number of the kernel's text that is stored into a
    ``float8_e4m3fn`` or ``float8_e5m2`` tensor is written as the tensor
    holds it (``fill_literal_in_dtype``).

    A float that a pointwise operation of numbers alone converts to fp16,
    bf16 or fp32 is such a number too, whatever statement made it
    (``_float_of_numbers_alone``): ``torch.full_like(x, 0.7).half()`` is the
    DSL's constant of the fill, which its ``Float16`` would keep as the
    double, and ``1.0 / `` it divided by 0.7 where eager divides by fp16's
    0.7001953125.  An fp32 conversion is the DSL's to make beside a value
    of the kernel; beside numbers alone nothing makes it.

    No number of an expression with a reciprocal root of a number in a
    power is rounded (``keeps_the_dsls_doubles``), by ``node``, which
    converts: the node being lowered, or the fill that is given."""
    converting = V.current_node if node is None else node
    if keeps_the_dsls_doubles(converting, device_function):
        return None
    # A symbolic addcmul scale is compared with one in the computation
    # dtype. Without rounding, the DSL can fold this test on the Python
    # double (e.g. 1 + 2**-30), selecting the wrong product to fuse.
    compare_in_fp32 = (
        dtype is torch.float32
        and src_dtype is torch.float32
        and isinstance(converting, torch.fx.Node)
        and converting.target is torch.ops.aten.addcmul.default
        and isinstance(converting.kwargs.get("value"), torch.fx.Node)
    )
    rounded = _is_rounded(dtype, fill or compare_in_fp32)
    integer = src_dtype in _INTEGER_SOURCES
    # A float of an operation of numbers alone is rounded for fp32 as well:
    # no value of the kernel is beside it for the DSL to convert it to.
    alone = dtype in _ROUNDED_SUFFIX and lowers_numbers_alone(device_function)
    if not (rounded or integer or src_dtype is None or alone):
        return None
    converted = config_constant_in_dtype(
        x, dtype, device_function, fill or compare_in_fp32, integer
    )
    if converted is None:
        number = literal_number(x, device_function)
        if (
            number is None
            and fill
            and integer
            and rounded
            and isinstance(node, torch.fx.Node)
        ):
            # An expression computed in the loop, e.g. masked_fill(mask,
            # e + 1), has neither a constexpr parameter nor a literal.
            # Only use its config value when the graph proves it is fixed.
            arg = _fill_value(node)
            if (
                isinstance(arg, torch.fx.Node)
                and (source := value_before_copies(arg, device_function)) is not None
            ):
                number = CompileEnvironment.current().config_value(
                    source.meta.get("val"), device_function.config
                )
        if number is None and alone:
            number = _float_of_numbers_alone(x, device_function)
        if (
            rounded
            or past_a_double(number)
            or (alone and isinstance(number, float))
            # A number that an 8-bit float tensor holds as another one.
            or dtype in FP8_DTYPES
        ):
            converted = fill_literal_in_dtype(number, dtype)
    return converted


def _float_of_numbers_alone(
    x: ast.AST, device_function: DeviceFunction, node: object = None
) -> float | None:
    """The float that ``x`` is to the DSL when it traces the kernel
    (``traced_number``), where ``node``, by default the node being lowered,
    is a pointwise operation that reads numbers alone, else None.

    The graph says that the node's operands are numbers where it reads them
    (``reads_numbers_alone``: a fill, a value of the config, an operation of
    such, and no value that a loop carries); the kernel's text then says
    which number ``x`` is.  The text alone does not: it has one name for a
    fill and for what a loop makes of it."""
    if not lowers_numbers_alone(device_function, node):
        return None
    number = traced_number(x, device_function)
    return number if isinstance(number, float) else None


def lowers_numbers_alone(
    device_function: DeviceFunction, node: object = None, infinities: bool = False
) -> bool:
    """Whether ``node``, by default the node being lowered, is a pointwise
    operation that reads numbers alone (``reads_numbers_alone``): the DSL
    then computes it itself, in Python, on the doubles of its constants.

    For the node being lowered the kernel's text has to say so as well:
    every value that its lowering reads is a number there
    (``traced_number`` of the inputs of the installed handler).  The graph
    alone calls a value a number that the DSL does not compute: the result
    of a ``cute.math`` function of numbers, or of a pointwise node whose
    elements depend on their index (``torch.arange``).  Beside such a value
    the DSL converts a number itself, and the number keeps its text.
    ``infinities`` is ``traced_number``'s: an infinity that the kernel
    writes is a number of the text too.

    A printer that is called for no device function (the score-mod
    emulation of the flex attention kernels prints a graph of its own) has
    no graphs to ask: its numbers are left as they are."""
    try:
        DeviceFunction.current()
    except NoCurrentFunction:
        return False
    lowered = node is None
    if lowered:
        node = V.current_node
    if not (
        isinstance(node, torch.fx.Node)
        and _pointwise(node)
        and reads_numbers_alone(node, device_function)
    ):
        return False
    if keeps_the_dsls_doubles(node, device_function):
        # An expression with a reciprocal root of a number in a power: none
        # of its numbers is rounded.
        return False
    if not lowered:
        return True
    handler = V.get_ops_handler()
    if not isinstance(handler, GenerateASTFromInductor):
        # No lowering whose inputs' text could be asked: nothing is proved.
        return False
    return all(
        traced_number(x, device_function, infinities) is not None
        for x in handler.input_name_lookup.values()
    )


def reads_constant_in_fp32(dtype: torch.dtype) -> bool:
    """Inductor can label an fp32 operand with the 16-bit result dtype."""
    if dtype is torch.float32:
        return True
    node = V.current_node
    return (
        dtype in (torch.float16, torch.bfloat16)
        and isinstance(node, torch.fx.Node)
        and _rounded_result_dtype(node) == dtype
    )


def number_operand_in_fp32(
    value: float, device_function: DeviceFunction, dtype: torch.dtype = torch.float32
) -> float:
    """``value``, a Python float that the node being lowered reads as an
    fp32 operand, as fp32 holds it where the node reads numbers alone, else
    ``value``.  ``dtype`` is the dtype that the lowering gives the constant.

    Beside a value of the kernel the DSL converts the number to that value's
    type, which rounds it.  Beside another number it computes in Python with
    the double: ``torch.full_like(x, 0.7) * 0.3`` multiplied fp32's 0.7 by
    the double 0.3, an ulp off eager's product of the two fp32 numbers.

    A constant of a 16-bit dtype is such an operand where the node is one
    operation that eager computes in fp32 with its scalar in fp32, and
    rounds when it is complete (``_rounded_result_dtype``: a sum, a
    difference, a product or a quotient with a number, whose constant is
    the number or, for a quotient, its reciprocal).  With the double, fp16's
    0.08062744140625 times 7500.54765625 was 604.5, where the fp32 product
    with fp32's 7500.5478515625 is a midpoint that fp16 rounds to 605.0.
    Any other 16-bit constant is left: eager converts the scalar of a
    select or a comparison to the dtype, once."""
    if not (math.isfinite(value) and lowers_numbers_alone(device_function)):
        return value
    return (
        round_scalar(value, torch.float32) if reads_constant_in_fp32(dtype) else value
    )


def number_result_in_dtype(
    node: torch.fx.Node, result: ast.AST, device_function: DeviceFunction
) -> ast.AST | None:
    """``result``, what the lowering of the pointwise ``node`` computed, as
    a tensor of the node's dtype holds it, where the node reads numbers
    alone and the DSL computed the result itself, else None.

    The DSL computes an operation of numbers in Python, in doubles, and its
    constant of a float type keeps the double: an fp16, bf16 or fp32 result
    was rounded where a store read it and nowhere else.  An operation, a
    conversion or a wider dtype that read it saw the double
    (``(torch.full_like(x, 0.7, dtype=torch.float16) * 3.0).float()`` was
    2.1005859375 for eager's 2.1015625).  Eager rounds every operation's
    result to its dtype; so does this, from the double: once for an fp32
    result and for a conversion, which eager makes of the number it reads,
    and through fp32 for what a 16-bit operation computes, as eager's
    kernels compute it in fp32 and convert the fp32 result
    (``fill_literal_in_dtype``)."""
    fake = node.meta.get("val")
    if not (isinstance(fake, torch.Tensor) and fake.dtype in _ROUNDED_SUFFIX):
        return None
    number = _float_of_numbers_alone(result, device_function, node)
    if number is None:
        return None
    converted = (
        functional_target(node) in (_CONVERSION, torch.ops.aten._to_copy.default)
        or _fill_value(node) is not node
    )
    return fill_literal_in_dtype(number, fake.dtype, computed=not converted)


def product_in_a_power_of_a_number(
    node: torch.fx.Node, a: str, b: str, device_function: DeviceFunction
) -> ast.AST | None:
    """The product of ``a`` and ``b``, two operands' texts in the lowering
    of ``node``, as the node's dtype holds it, where ``node`` is a power
    that eager multiplies out (``power_multiplies_as_eager``: ``x ** 2``,
    ``x ** 3``, ``x ** -2``) in fp16, bf16 or fp32, its base is a number of
    a node that reads numbers alone, and the product is another number in
    that dtype; else None.

    Such a power is several of eager's operations in one node, and eager
    rounds each product to the dtype: ``base * base * base``, and
    ``1.0 / (base * base)``.  The DSL multiplies its constants in doubles,
    and the node's result is rounded once (``number_result_in_dtype``):
    fp16's 5.30078125 cubed was 149.0 from the double and is 148.875 by its
    two products, and bf16's 3.703125 to the power -2 was the reciprocal of
    its double square, 0.07275390625 for eager's 0.0732421875.  The result
    hook does not reach a product inside the node: a conversion between the
    steps writes the number it has (``rounded_number``).  So each product
    of the row is written here, as the dtype holds it.

    Any other integer power is eager's ``pow``, which the device computes
    (``pow_tensor_scalar``): no product of numbers."""
    fake = node.meta.get("val")
    if not (
        isinstance(fake, torch.Tensor)
        and fake.dtype in _ROUNDED_SUFFIX
        and power_multiplies_as_eager(node)
    ):
        return None
    operands = [ast.parse(text, mode="eval").body for text in (a, b)]
    left = _float_of_numbers_alone(operands[0], device_function, node)
    right = _float_of_numbers_alone(operands[1], device_function, node)
    if left is None or right is None:
        return None
    return fill_literal_in_dtype(left * right, fake.dtype, computed=True)


def reciprocal_root_of_a_number(
    node: torch.fx.Node,
    x: ast.AST,
    device_function: DeviceFunction,
    lift: Callable[[ast.AST], str],
) -> ast.AST | None:
    """``x ** -0.5`` for the row of a power by a scalar that is eager's
    reciprocal square root (``pow_tensor_scalar``), where ``node`` is that
    power, in fp32 or fp64, and ``x``, its base, is a positive number of a
    node that reads numbers alone; else None.  ``lift`` binds an expression
    to a name of the kernel's text.

    The row is ``cute.math.rsqrt``, which the device computes for a value
    of the kernel, as eager does.  Of a constant the compiler computes it,
    on the host, as ``1 / sqrt(x)`` in the type, two roundings, also of a
    constant that is written by its bits:
    ``torch.full_like(x, 5.3, dtype=torch.float64) ** -0.5`` was
    0.4343722427630694 for eager's 0.43437224276306935.  The row is
    Python's power of the base, ``x ** -0.5``, which is what the DSL
    computed for it before the row was the root's, in doubles, of the base
    as the kernel writes it: no number of an expression with such a root is
    rounded (``keeps_the_dsls_doubles``).  A 16-bit root is not computed by
    the compiler: the device's stays.

    ``torch.rsqrt`` of a number is not this row: it is the compiler's, as it
    was."""
    if not _root_in_a_power_of_a_number(node, device_function):
        return None
    number = traced_number(x, device_function)
    if not (isinstance(number, (int, float)) and 0.0 < number < math.inf):
        # Python has no such power, or an infinity for it: the compiler's.
        return None
    # The statements that the power had: its exponent, and the power.
    exponent = expr_from_string(lift(expr_from_string("-0.5")))
    return expr_from_string("{x} ** {exponent}", x=x, exponent=exponent)


def conversion_by_source_expr(
    x: ast.AST,
    dtype: torch.dtype,
    src_dtype: torch.dtype | None,
    *,
    byte: bool = False,
) -> ast.AST | None:
    """``x``, a value of dtype ``src_dtype``, converted to ``dtype`` where
    the conversion depends on what it converts; None for any other
    conversion, which the caller writes as it did.

    ``dtypes.cute_cast_text`` says which ones do: a float converts to
    uint64 directly (one of 2**63 or more is a uint64 value, which the
    Int64 that other conversions to uint64 go through does not hold) and
    to uint8 as through Int64, an int8 or int16 converts to uint32 through
    Int32 (the DSL would zero-extend it), a ``float8_e4m3fn`` or
    ``float8_e5m2`` value converts through its fp32 value, and a float64
    value converts to one of those two dtypes as eager rounds it; ``byte`` is
    that function's: the pointwise lowering, whose ``float8_e4m3fn`` value
    can be the byte of a loaded element, sets it.  The lowerings that know
    the source's dtype ask here: ``.to(dtype)`` and the value of a store
    into a tensor of another dtype (the pointwise handler and the computed
    fragment's), ``hl.full``'s element, and the re-read of ``hl.split`` and
    of a reshaped store; a tile's atomics, a register program, a row
    fragment and a scan ask ``cute_cast_text`` itself."""
    if src_dtype is None:
        return None
    if not src_dtype.is_floating_point and (
        dtype in FP8_DTYPES or dtype in (torch.bfloat16, torch.float32, torch.float64)
    ):
        # ``converted_scalar`` handles both the rounding of integer constants
        # and the fp32 step of an integer conversion (``integer_to_float_expr``).
        return None
    type_name = CompileEnvironment.current().backend.dtype_str(dtype)
    value = cast_operand_text(x)
    text = cute_cast_text(value, type_name, src_dtype, byte=byte)
    if text == cute_cast_text(value, type_name):
        return None
    return expr_from_string(text, value=x)


# The sources of a number that the kernel converts to an 8-bit float, and
# the float type the number has before the conversion: a 16-bit float or an
# fp32 its own, and an integer or a value of the other 8-bit float fp32,
# which holds every value of both exactly and every integer inside their
# range.  (A float64 number is rounded from its emitted bits by
# ``cute_cast_text``; a bool is 0.0 or 1.0.)
_NUMBER_BEFORE_FP8 = {
    **{dtype: dtype for dtype in (torch.float16, torch.bfloat16, torch.float32)},
    **dict.fromkeys(
        (*_INTEGER_SOURCES, torch.uint16, torch.uint32, torch.uint64, *FP8_DTYPES),
        torch.float32,
    ),
}


def _converts_a_number(src_dtype: torch.dtype, device_function: DeviceFunction) -> bool:
    """Whether the node being lowered converts a number, which the DSL
    converts itself when it traces the kernel: a node that reads numbers
    alone (``lowers_numbers_alone``; an infinity that the kernel writes is
    such a number here: the DSL's ``float8_e4m3fn`` constant of it is a
    NaN), one of an expression with a
    reciprocal root, whose numbers are the DSL's doubles up to a conversion
    (``keeps_the_dsls_doubles``), and, for a ``src_dtype`` that is an 8-bit
    float, a pointwise node that the graph says reads numbers alone
    (``reads_numbers_alone``): a fill of such a dtype is no number to the
    kernel's text (``traced_number`` knows the wider float types)."""
    if lowers_numbers_alone(device_function, infinities=True):
        return True
    node = V.current_node
    if keeps_the_dsls_doubles(node, device_function):
        return True
    if src_dtype not in FP8_DTYPES or not isinstance(node, torch.fx.Node):
        return False
    try:
        DeviceFunction.current()
    except NoCurrentFunction:
        return False
    return _pointwise(node) and reads_numbers_alone(node, device_function)


def number_to_fp8_expr(
    x: ast.AST,
    dtype: torch.dtype,
    src_dtype: torch.dtype | None,
    device_function: DeviceFunction,
) -> ast.AST | None:
    """``x``, a number of dtype ``src_dtype`` that the node being lowered
    converts to ``float8_e4m3fn`` or ``float8_e5m2``, as a value of the
    kernel that holds what a tensor of the dtype holds; None for a value
    that the kernel loads or computes, whose conversion keeps its text
    (the packed fp8 stores read it: ``vec_utils``).

    The DSL converts a number itself, keeps the result as the Python
    double, and passes that double on to the next conversion:
    ``hl.full([tile], 1.9, dtype=torch.float32).to(torch.float8_e5m2)
    .to(torch.int32)`` was 1, where the ``float8_e5m2`` value is 2.0.  And
    its constant of a number past the largest value of ``float8_e4m3fn``,
    448.0, is a NaN (that dtype has no infinity), where eager has the
    largest value, as the instruction has that converts a value of the
    kernel.  So the number is emitted (``ir_value()``: a constant of the
    kernel) in its own float type (``_NUMBER_BEFORE_FP8``), which rounds it
    as a tensor of that dtype holds it, and the instruction converts that
    value: eager rounds twice too, and a number that an expression with a
    reciprocal root kept as its double (1.12500001, which fp32 holds as
    1.125, a tie of two ``float8_e5m2`` values) would be rounded once.  To
    ``float8_e5m2`` the conversion has the select of the infinity that
    eager has from 61440 on, where the instruction has the largest finite
    value (``dtypes.e5m2_with_infinity_text``), on the emitted value.  A
    literal that the kernel writes for the dtype is no conversion:
    ``fill_literal_in_dtype``."""
    if dtype not in FP8_DTYPES or src_dtype is None or src_dtype == dtype:
        return None
    if src_dtype not in _NUMBER_BEFORE_FP8:
        return None
    if not _converts_a_number(src_dtype, device_function):
        return None
    backend = CompileEnvironment.current().backend
    via = _NUMBER_BEFORE_FP8[src_dtype]
    emitted = expr_from_string("{number}.ir_value()", number=backend.cast_ast(x, via))
    if dtype == torch.float8_e4m3fn:
        return backend.cast_ast(emitted, dtype)
    # The emitted constant as a value of its type, which the select compares.
    value = backend.cast_ast(emitted, via)
    converted = e5m2_with_infinity_text("{value}", "cutlass.Float8E5M2({value})")
    return expr_from_string(converted, value=value)


def _integer_needs_ir(x: ast.AST, device_function: DeviceFunction) -> bool:
    """Whether a cast could read a Python double instead of the integer.

    A fill of a tunable (or a host expression computed from it) reads a
    Constexpr argument. Its value is known to the DSL only when it traces
    the kernel. Follow the fill and any arithmetic back to that parameter
    without assuming its value or specializing the generated source.
    """
    names: dict[str, _Constant | None] = {}
    parameters = set()
    for arg in device_function.arguments:
        if not isinstance(arg, ConstExprArg):
            continue
        # A literal block size is known, even through a copy or a fill.
        literal = device_function.resolved_int_constexpr(arg.name)
        if literal is None:
            parameters.add(arg.name)
        else:
            names[arg.name] = (None, literal)
    number = traced_number(x, device_function, names=names)
    if type(number) is int:
        # Even below 2**24, a subsequent widening can read the DSL's
        # double unless the integer fits in bf16's eight significant bits.
        shift = number.bit_length() - 8
        return abs(number) > 2**24 or (shift > 0 and number % (1 << shift) != 0)
    return not parameters.isdisjoint(names)


def integer_to_float_expr(
    x: ast.AST,
    dtype: torch.dtype,
    src_dtype: torch.dtype | None,
    device_function: object,
    node: object = None,
) -> ast.AST | None:
    """``x``, an integer or a bool, converted to the float ``dtype`` with 0.0
    added where it becomes a float, or None for another conversion, or where
    the kernel (``device_function``) needs no such add.

    The DSL converts an integer or a bool to a float with one
    ``arith.sitofp`` / ``uitofp``, and MLIR folds into it what follows: float
    casts, and identities such as ``x * 1.0`` or ``x - 0.0``.  A conversion so
    folded into an 8-bit float fails in the NVVM backend (a bool, an Int32)
    or, for an 8-bit integer, lowers as a reinterpretation of its bits.
    Adding 0.0 where the integer becomes a float stops the fold, whatever
    copies, casts or identities follow it (exact: an integer's float is never
    -0.0).  An 8-bit float target and a wide integer on its way to bf16
    take the add in a Float32, or in a Float64 for an explicit conversion
    to double (``integer_rounds_before_bf16``). Another float target
    takes it only in a kernel that holds 8-bit floats
    (``_holds_8bit_floats``), leaving every other kernel's code as it was.
    The lowerings that convert an integer to a float go through it: the
    pointwise one and the computed fragment's (``computed_fragment``: its
    ``to_dtype``, fills and iota), the re-reads of ``hl.split`` and of a
    reshaped store's chain (``view_ops.shape_chain_rereader``),
    ``hl.full`` (``creation_ops``),
    ``torch.full`` and ``torch.scalar_tensor`` (``aten_lowering``) of an
    integer value, and a store of an integer scalar to a float tensor."""
    if (
        src_dtype is None
        or src_dtype.is_floating_point
        or src_dtype.is_complex
        or not dtype.is_floating_point
    ):
        return None
    if dtype.itemsize == 1 or integer_rounds_before_bf16(src_dtype, dtype, node):
        # A small integer constant such as a block size is already
        # exact in fp32. Leave the DSL's direct conversion intact.
        if (
            dtype is torch.bfloat16
            and isinstance(x, ast.Name)
            and isinstance(device_function, DeviceFunction)
            and isinstance(
                number := device_function.constexpr_literals().get(x.id), int
            )
            and abs(number) <= 2**24
        ):
            return None
        via = torch.float64 if dtype is torch.float64 else torch.float32
        if (
            dtype.itemsize > 1
            and src_dtype in WIDE_INTEGERS
            and isinstance(device_function, DeviceFunction)
            and _integer_needs_ir(x, device_function)
        ):
            # Even cutlass.Float32(16842753) + cutlass.Float32(0) is the
            # Python double 16842753 to the DSL. Materialize the integer
            # in IR before converting, so even a value past 2**53 rounds
            # from the integer itself. Restore signedness after ir_value().
            name = CompileEnvironment.current().backend.dtype_str(src_dtype)
            x = expr_from_string(f"{name}({name}({{x}}).ir_value())", x=x)
    else:
        if not (
            isinstance(device_function, DeviceFunction)
            and _holds_8bit_floats(device_function)
        ):
            return None
        via = dtype
    backend = CompileEnvironment.current().backend
    value = expr_from_string(
        "{x} + {zero}",
        x=backend.cast_ast(x, via),
        zero=backend.cast_ast(expr_from_string("0.0"), via),
    )
    return value if via is dtype else backend.cast_ast(value, dtype)


def scalar_value_dtype(value: object) -> torch.dtype | None:
    """The dtype of ``value``, a traced fill or store value (a tensor's own,
    ``bool`` for a SymBool, ``int64`` for a SymInt), or None for a constant,
    which the DSL converts when it traces the kernel."""
    if isinstance(value, torch.Tensor):
        return value.dtype
    if isinstance(value, torch.SymBool):
        return torch.bool
    if isinstance(value, torch.SymInt):
        return torch.int64
    return None


def _holds_8bit_floats(device_function: DeviceFunction) -> bool:
    """Whether a value of the kernel's device code, or a tensor it touches, is
    a float of one byte: only then can an integer's float reach an 8-bit float
    conversion (a store into an fp8 tensor converts its value first).  The
    packed ``float4_e2m1fn_x2`` and the ``float8_e8m0fnu`` scales count too,
    so the conversions of a kernel holding them take the (exact) add as
    well."""
    state = cute_codegen_state(device_function.codegen)
    if state.holds_8bit_floats is None:
        state.holds_8bit_floats = any(
            isinstance(val := node.meta.get("val"), torch.Tensor)
            and val.dtype.is_floating_point
            and val.dtype.itemsize == 1
            for info in HostFunction.current().device_ir.graphs
            for node in info.graph.nodes
        )
    return state.holds_8bit_floats
