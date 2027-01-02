"""Scalar operations for which SymPy's real arithmetic is not valid."""

from __future__ import annotations

from collections import defaultdict
import contextlib
import math
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import sympy
from sympy.logic.boolalg import BooleanFunction
import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.fx.experimental.sym_node import SymNode
from torch.utils._sympy.functions import ToFloat

from .compile_environment import CompileEnvironment
from .host_function import FLOAT_ROUNDINGS
from .host_function import FloatSymbol
from .host_function import HostFunction

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from sympy.printing.str import StrPrinter

    from ..runtime.config import Config


class OrderedFloat(sympy.Function):
    """One binary64 operation, opaque to reassociation and cancellation."""

    nargs = (2,)
    sign: str

    # SymPy calls eval when substituting numbers, including ShapeEnv's size
    # hints for hl.tile(math.ceil(h + ...)). Its base hook only returns None.
    @classmethod
    # pyrefly: ignore [bad-override]
    def eval(cls, left: sympy.Expr, right: sympy.Expr) -> sympy.Expr | None:
        if (isinstance(left, sympy.Number) or left == _NEGATIVE_ZERO) and (
            isinstance(right, sympy.Number) or right == _NEGATIVE_ZERO
        ):
            a = -0.0 if left == _NEGATIVE_ZERO else float(left)
            b = -0.0 if right == _NEGATIVE_ZERO else float(right)
            value = a + b if cls is FloatAdd else a * b
            # Partial substitution of an integer tunable can produce
            # -0.0 even where neither operand was a negative zero.
            if value == 0.0 and math.copysign(1, value) < 0:
                return _NEGATIVE_ZERO
            return sympy.Float(value)
        return None

    def _torch_sympystr(self, printer: StrPrinter) -> str:
        # str(sympy.Float) only writes 15 digits of a double.
        def render(arg: sympy.Basic) -> str:
            if isinstance(arg, sympy.Float):
                return repr(float(arg))
            return printer.doprint(arg)

        left, right = map(render, self.args)
        return f"(({left}) {self.sign} ({right}))"


class FloatAdd(OrderedFloat):
    _torch_handler_name = "add"
    sign = "+"


class FloatMul(OrderedFloat):
    _torch_handler_name = "mul"
    sign = "*"


class OrderedFloatValue(FloatSymbol):
    """An ordered expression already rendered for a target without fp64."""


def simplified_float_expr(expr: sympy.Basic) -> sympy.Basic:
    """The arithmetic SymPy would print without the ordering markers."""
    return cast(
        "sympy.Basic",
        expr.replace(
            lambda arg: isinstance(arg, OrderedFloat),
            lambda arg: (sympy.Add if isinstance(arg, FloatAdd) else sympy.Mul)(
                *arg.args
            ),
        ),
    )


# SymPy has one zero. The unevaluated product gives Python scalar replay
# the sign, and device code can substitute its exact negative-zero literal.
_NEGATIVE_ZERO = cast("sympy.Expr", FloatMul(-1, sympy.Float(0.0), evaluate=False))


class FloatSelfEqual(BooleanFunction):
    """An IEEE equality that stays a predicate when its operands coincide.

    Even an unevaluated Eq(a, a) becomes True when codegen replaces a with
    its device name. Keep both operands for PyTorch's equality handler.
    """

    _torch_handler_name = "eq"

    def _torch_sympystr(self, printer: StrPrinter) -> str:
        value = printer.doprint(self.args[0])
        return f"(({value}) == ({value}))"


def _float_operand(node: SymNode, *, negate: bool = False) -> sympy.Basic:
    if isinstance(node.constant, float) and node.constant == 0.0:
        negative = math.copysign(1, node.constant) < 0
        return _NEGATIVE_ZERO if negative != negate else node.expr
    # Value range analysis has handlers for add and mul but not sub.
    if negate:
        return cast("sympy.Expr", FloatMul(-1, node.expr))
    return node.expr


def _ordered_float_op(name: str, left: SymNode, right: SymNode) -> sympy.Expr:
    lhs = _float_operand(left)
    rhs = _float_operand(right, negate=name == "sub")
    op = FloatMul if name == "mul" else FloatAdd
    return cast("sympy.Expr", op(lhs, rhs))


def _has_tunable_operand(expr: sympy.Basic, env: CompileEnvironment) -> bool:
    state = HostFunction.current().compiler_state
    source = state.float_source_expr(expr, stop_at_join=True)
    return not source.free_symbols.isdisjoint(
        env.tunable_symbols
    ) or not source.free_symbols.isdisjoint(state.double_joins)


def record_float_join(
    left: torch.SymFloat, right: torch.SymFloat, result: torch.SymFloat
) -> None:
    """Keep the common type wide through a branch or loop.

    At a join the scalar gets a fresh symbol. Remember its provenance for
    later arithmetic and tensor consumers, never its initial value.
    """
    env = CompileEnvironment.current()
    if not env.tunable_symbols or not env.backend.double_tunable_math:
        return
    state = HostFunction.current().compiler_state
    join = (left.node.expr, right.node.expr, result.node.expr)
    state.float_joins.append(join)
    if mixed_tunable_float(join[0]) or mixed_tunable_float(join[1]):
        # Later operations can already use this information during tracing.
        state.double_joins.update(join)


def propagate_float_joins(host: HostFunction) -> None:
    """Finish width propagation once the enclosing loops have been traced.

    All three values of a phi share a type. A copy or arithmetic use of a
    wide value also needs that precision, but widening a copy does not
    change its source (which could be a kernel argument). Include the
    entire source of a copy, e.g. a loop initialized with s + grid_index.
    """
    state = host.compiler_state
    wide = state.double_joins
    if wide:
        uses: dict[sympy.Basic, list[sympy.Basic]] = defaultdict(list)
        for join in state.float_joins:
            for expr in join:
                uses[expr].extend(join)
                for symbol in expr.free_symbols:
                    uses[symbol].append(expr)
        for copy, source in state.float_copies.items():
            expr = source.node.expr
            uses[expr].append(copy)
            for symbol in expr.free_symbols:
                uses[symbol].append(copy)
        pending = list(wide)
        while pending:
            for use in uses.get(pending.pop(), ()):
                if use not in wide:
                    wide.add(use)
                    pending.append(use)
    state.float_joins.clear()


def mixed_tunable_float(expr: sympy.Basic) -> bool:
    """Whether a scalar, possibly a nested loop's copy, mixes a tunable
    with a runtime operand. This only determines precision.
    It never substitutes a copied value, which could be a loop carry."""
    env = CompileEnvironment.current()
    if not env.tunable_symbols:
        return False
    state = HostFunction.current().compiler_state
    joins = state.double_joins
    source = state.float_source_expr(expr, stop_at_join=True)
    if joins and (
        expr in joins or source in joins or not source.free_symbols.isdisjoint(joins)
    ):
        return True
    return source.has(OrderedFloat) and not source.free_symbols <= env.tunable_symbols


def host_tunable_operands(expr: sympy.Basic) -> bool:
    """Only non-raising arithmetic on host scalars and selected values
    can be lifted out of a potentially untaken device branch."""
    host = HostFunction.current()
    env = CompileEnvironment.current()
    return all(
        type(node) in FLOAT_ROUNDINGS
        or isinstance(node, (sympy.Add, sympy.Mul))
        or (
            isinstance(node, sympy.Pow)
            and isinstance(node.exp, sympy.Integer)
            and node.exp >= 0
        )
        or isinstance(node, (OrderedFloat, sympy.Number, ToFloat))
        or isinstance(node, sympy.Symbol)
        and (node in env.tunable_symbols or host.is_host_scalar_expr(node))
        for node in sympy.preorder_traversal(expr)
    )


def device_float_expr(
    expr: OrderedFloat, names: dict[sympy.Symbol, sympy.Symbol], config: Config
) -> str:
    """Preserve selected subexpressions when device data prevents lifting
    an entire expression on a target without double precision.

    For i + ((h + 2**53) - (2**53 - 4)), the selected difference is
    computed in Python even when i is a grid index. Keep unary signs
    outside so (i + h) - h still cancels for the fp32 device computation.
    """
    host = HostFunction.current()
    env = CompileEnvironment.current()
    selected = {}
    terms = sympy.preorder_traversal(expr)
    for term in terms:
        if term == _NEGATIVE_ZERO:
            selected[term] = FloatSymbol(f"({env.backend.scalar_literal_expr(-0.0)})")
            terms.skip()
        elif (
            isinstance(term, OrderedFloat)
            and not (isinstance(term, FloatMul) and term.args[0] == -1)
            and env.is_tunable_expr(term)
            and isinstance(number := host.resolve_tunable_expr(term, config), float)
        ):
            selected[term] = FloatSymbol(f"({env.backend.scalar_literal_expr(number)})")
            terms.skip()
    simplified = simplified_float_expr(expr.xreplace(selected))
    return env.backend.sympy_printer_expr(
        cast("sympy.Expr", simplified.xreplace(names))
    )


def double_tunable_expr(expr: sympy.Expr) -> str:
    """Read every operand of an ordered sum in double precision.

    The backends can otherwise form the first intermediate in float32,
    even the conversion of an integer via ``m + 0.0``. A later cast cannot
    recover those bits. Use full so a literal also starts in double.
    """
    backend = CompileEnvironment.current().backend
    if expr.has(_NEGATIVE_ZERO):
        # Folding -1 * 0.0 in the DSL would intern the result with
        # +0.0. Use the backend's sign-bit construction instead.
        expr = expr.xreplace(
            {_NEGATIVE_ZERO: FloatSymbol(backend.scalar_literal_expr(-0.0))}
        )

    def widen(operand: sympy.Basic) -> FloatSymbol:
        if isinstance(operand, ToFloat):
            integer = operand.args[0]
            assert isinstance(integer, sympy.Expr)
            value = backend.sympy_printer_expr(integer)
        elif isinstance(operand, FloatSymbol):
            value = operand.name
        else:
            assert isinstance(operand, sympy.Float)
            value = repr(float(operand))
        return FloatSymbol(backend.full_expr([], value, torch.float64))

    # replace walks bottom up. For float(ceil(h + m)) the sum must
    # already be wide when the conversion of the integer is printed.
    widened = expr.replace(
        lambda part: isinstance(part, (ToFloat, FloatSymbol, sympy.Float)), widen
    )
    return backend.sympy_printer_expr(cast("sympy.Expr", widened))


def _possible_float_selections(env: CompileEnvironment) -> set[sympy.Basic]:
    """Integer defaults that may be selected as floats during codegen."""
    from ..autotuner.config_fragment import BaseIntegerFragment
    from ..autotuner.config_fragment import NumThreadsFragment

    # Enum choices constrain search, but a fixed config can supply
    # another type. Never inspect or enumerate a custom domain here.
    return {
        value.node.expr
        for (name, _), value in env.tunable_values.items()
        if isinstance(value, torch.SymInt)
        and not isinstance(
            env.config_spec.user_defined_tunables[name],
            (BaseIntegerFragment, NumThreadsFragment),
        )
    }


@contextlib.contextmanager
def preserve_float_operations(
    env: CompileEnvironment, *, device_trace: bool = False
) -> Iterator[None]:
    """Keep ordered float operations through type propagation and make_fx.

    Intercept the symbolic operation after PyTorch's numeric promotion.
    Let proxy tracing dispatch it first, so the node has the same target
    and operands as before, including inside Python helpers. Callers hold
    the compile lock while the SymNode methods are patched.
    """
    retyped = (
        _possible_float_selections(env)
        if device_trace and env.tunable_symbols
        else set()
    )

    def wrap(
        name: str,
        original: Callable[[SymNode, SymNode], SymNode],
    ) -> Callable[[SymNode, SymNode], SymNode]:
        keep_integers = bool(retyped) and name in ("add", "sub", "mul")

        def binary(left: SymNode, right: SymNode) -> SymNode:
            if left.shape_env is not env.shape_env:
                return original(left, right)
            integer = keep_integers and left.is_int()
            if (
                not (left.is_float() or integer or (name == "xor" and left.is_bool()))
                or get_proxy_mode() is not None
            ):
                return original(left, right)
            result = original(left, right)
            if integer:
                if all(
                    arg.expr.free_symbols.isdisjoint(retyped) for arg in (left, right)
                ):
                    return result
                # Integer simplification can erase a step before either
                # FX deduplication or a nested graph capturing the result.
                # Keep normal integer nodes, but defer their evaluation
                # until the config chooses the actual arithmetic type.
                rhs = right.expr
                if name == "sub":
                    rhs = sympy.Mul(-1, rhs, evaluate=False)
                op = sympy.Mul if name == "mul" else sympy.Add
                expr = op(left.expr, rhs, evaluate=False)
            elif name == "xor":
                if not isinstance(result.expr, sympy.Xor) or not (
                    result.expr.has(FloatSelfEqual)
                    or any(
                        predicate.rhs is sympy.true
                        and isinstance(
                            predicate.lhs, (sympy.Lt, sympy.Le, sympy.Gt, sympy.Ge)
                        )
                        for predicate in result.expr.atoms(sympy.Eq, sympy.Ne)
                    )
                ):
                    return result
                # Boolean XOR is inequality. The scalar interpreter has
                # no Xor handler, and Python gives ^ higher precedence
                # than comparisons.
                expr = sympy.Ne(left.expr, right.expr)
            elif name in ("add", "sub", "mul"):
                if not env.tunable_symbols:
                    return result
                # A product may meet a tunable only after several
                # multiplications. SymPy would already have collected
                # (u * u) * (u * u) as u**4, losing the grouping.
                if not any(
                    _has_tunable_operand(arg.expr, env) for arg in (left, right)
                ):
                    if name != "mul":
                        return result
                    state = HostFunction.current().compiler_state
                    factors = tuple(
                        state.float_source_expr(arg.expr, stop_at_join=True)
                        for arg in (left, right)
                    )
                    if not all(map(host_tunable_operands, factors)):
                        return result
                expr = _ordered_float_op(name, left, right)
            elif name in ("eq", "ne", "le", "ge") and left.expr == right.expr:
                # All four ask whether the operand is ordered, with the
                # opposite answer for !=. Infinities are ordered too.
                ordered = FloatSelfEqual(left.expr, right.expr)
                expr = sympy.Ne(ordered, sympy.true) if name == "ne" else ordered
            elif name in ("eq", "ne"):
                return result
            else:
                # Not(a <= b) must not become a > b. Treat each comparison
                # as a boolean value before SymPy sees its consumers.
                expr = sympy.Eq(result.expr, sympy.true)
            preserved = SymNode(
                expr,
                env.shape_env,
                result.pytype,
                hint=result.hint,
                fx_node=result.fx_node,
            )
            if integer:
                HostFunction.current().compiler_state.retypable_integers[preserved] = (
                    name,
                    left,
                    right,
                )
            return preserved

        return binary

    def wrap_unary(
        name: str, original: Callable[[SymNode], SymNode]
    ) -> Callable[[SymNode], SymNode]:
        def unary(operand: SymNode) -> SymNode:
            result = original(operand)
            if operand.shape_env is not env.shape_env or get_proxy_mode() is not None:
                return result
            if (
                operand.is_int()
                and retyped
                and not operand.expr.free_symbols.isdisjoint(retyped)
            ):
                # Negating a sum can distribute the sign and cancel terms
                # while the default still has integer semantics.
                if name == "neg":
                    result = SymNode(
                        sympy.Mul(-1, operand.expr, evaluate=False),
                        env.shape_env,
                        result.pytype,
                        hint=result.hint,
                        fx_node=result.fx_node,
                    )
                HostFunction.current().compiler_state.retypable_integers[result] = (
                    name,
                    operand,
                    None,
                )
            elif (
                name == "neg"
                and operand.is_float()
                and env.tunable_symbols
                and _has_tunable_operand(operand.expr, env)
            ):
                # Keep the sign inside the ordered arithmetic, including
                # when a backend rounds the negated result.
                return SymNode(
                    _float_operand(operand, negate=True),
                    env.shape_env,
                    result.pytype,
                    hint=result.hint,
                    fx_node=result.fx_node,
                )
            return result

        return unary

    with contextlib.ExitStack() as stack:
        for name in ("neg", "pos"):
            stack.enter_context(
                patch.object(SymNode, name, wrap_unary(name, getattr(SymNode, name)))
            )
        for name in ("add", "sub", "mul", "lt", "le", "gt", "ge", "eq", "ne", "xor"):
            stack.enter_context(
                patch.object(SymNode, name, wrap(name, getattr(SymNode, name)))
            )
        yield
