"""Fold integer division and remainder out of index arithmetic whose
operands codegen knows: constants, names it knows to be multiples of some
integer, and names it bounds.

An element of a fragment run (``fragment_mma``) re-runs the Scalar
statements that compute it with its position bound to constants and to the
lane's row and column (``_fm``, ``_fn``).  Their index arithmetic divides
and takes remainders (``k // 8`` picks the word of a packed code, ``k % 8``
its nibble), which the Metal compiler can't simplify without knowing that
the K tile's offset is a multiple of 8 and that ``_fn`` is even.  With
those facts, element ``e`` of step ``s`` at K ``offset + 8 * (_fn + e) + s``
reads word ``offset / 8 + _fn + e`` and nibble ``s``: the same word
expression at every step, whose loads the compiler then shares.  A lane
loop's positions fold the same way (``lane_index_fold``).

An integer is affine, ``c + sum(a_i * x_i)``, over names ``x_i`` with a
:class:`Fact` each.  ``(D + R) // d`` is ``D / d + q`` when every term of
``D`` is a multiple of ``d`` and ``R``'s range lies within one multiple of
``d``, ``[q * d, q * d + d)``; ``(D + R) % d`` is then ``R - q * d``.
"""

from __future__ import annotations

import ast
import dataclasses
from fractions import Fraction
import math
from typing import TYPE_CHECKING

from .mpp_matmul import BIND
from .mpp_matmul import assigned_names

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping


@dataclasses.dataclass(frozen=True)
class Fact:
    """What codegen knows of an integer name: a multiple of ``multiple``,
    at least ``lo`` and at most ``hi`` (None: unbounded).  A floor term's
    ``depends`` holds the names it is computed from, its own floor terms'
    included, and ``dividend`` the value it divides."""

    multiple: int = 1
    lo: int | None = None
    hi: int | None = None
    depends: frozenset[str] = frozenset()
    dividend: Affine | None = None


@dataclasses.dataclass(frozen=True)
class Affine:
    """``const + sum(coeff * name)``, each ``coeff * multiple`` an integer."""

    const: Fraction
    terms: tuple[tuple[str, Fraction], ...] = ()

    @staticmethod
    def of(value: int) -> Affine:
        return Affine(Fraction(value))

    @staticmethod
    def term(name: str, coeff: int = 1) -> Affine:
        return Affine(Fraction(0), ((name, Fraction(coeff)),))

    def __add__(self, other: Affine) -> Affine:
        terms = dict(self.terms)
        for name, coeff in other.terms:
            terms[name] = terms.get(name, Fraction(0)) + coeff
        return Affine(
            self.const + other.const,
            tuple(sorted((n, c) for n, c in terms.items() if c)),
        )

    def scale(self, factor: Fraction) -> Affine:
        if not factor:
            return Affine(Fraction(0))
        return Affine(
            self.const * factor, tuple((n, c * factor) for n, c in self.terms)
        )

    @property
    def constant(self) -> int | None:
        if self.terms or self.const.denominator != 1:
            return None
        return int(self.const)


def value_range(
    value: Affine, facts: Mapping[str, Fact]
) -> tuple[Fraction | None, Fraction | None]:
    """The least and greatest ``value`` takes, exactly (None: unbounded)."""
    lo: Fraction | None = value.const
    hi: Fraction | None = value.const
    for name, coeff in value.terms:
        fact = facts[name]
        least, most = (fact.lo, fact.hi) if coeff > 0 else (fact.hi, fact.lo)
        lo = None if lo is None or least is None else lo + coeff * least
        hi = None if hi is None or most is None else hi + coeff * most
    return lo, hi


def floor_divide(
    value: Affine, divisor: int, facts: dict[str, Fact], coarse: bool = False
) -> Affine | None:
    """``value // divisor`` as an affine value, or None.  ``value`` is ``D +
    T + c``: ``D`` the terms that are multiples of ``divisor``, ``T`` the
    others, ``c`` the constant.  When ``T + c`` stays within one multiple of
    ``divisor``, the quotient is ``D / divisor`` plus that multiple's index.
    Otherwise, with *coarse*, when some of ``T``'s terms are multiples of an
    ``m`` dividing ``divisor`` and the others with ``c`` stay within one
    multiple of ``m``, the quotient leaves the others out
    (:func:`_coarse_quotient`): only for a caller that checks every value
    it writes (:func:`fold` with a check), as values built on it may
    compute past ``int`` where nothing built on the dividend did.
    Otherwise, if ``T``'s terms are multiples of some ``g`` dividing
    ``divisor``, ``c``'s remainder mod ``g`` can't carry ``T + c`` across a
    multiple of ``divisor``: the quotient is ``D / divisor + q + F``, ``F =
    (T + c') / divisor`` with ``c = q * divisor + c' + c mod g``, a new name
    (added to ``facts``) that two values differing in ``c mod g`` share."""
    return _floor_divide(value, divisor, facts, coarse)[0]


def _floor_divide(
    value: Affine, divisor: int, facts: dict[str, Fact], coarse: bool
) -> tuple[Affine | None, bool]:
    """:func:`floor_divide`, and whether its quotient is the coarse split's."""
    whole: list[tuple[str, Fraction]] = []
    rest: list[tuple[str, Fraction]] = []
    for name, coeff in value.terms:
        step = coeff * facts[name].multiple
        (whole if step.denominator == 1 and step % divisor == 0 else rest).append(
            (name, coeff)
        )
    base = Affine(Fraction(0), tuple(whole)).scale(Fraction(1, divisor))
    lo, hi = value_range(Affine(value.const, tuple(rest)), facts)
    if lo is not None and hi is not None:
        quotient = math.floor(lo / divisor)
        if math.floor(hi / divisor) == quotient:
            return base + Affine.of(quotient), False
    steps = [coeff * facts[name].multiple for name, coeff in rest]
    if value.const.denominator != 1 or any(st.denominator != 1 for st in steps):
        return None, False
    split = _coarse_quotient(value.const, rest, divisor, facts) if coarse else None
    if split is not None and renders_within_int(base + split, facts):
        return base + split, True
    g = math.gcd(*(int(st) for st in steps))
    const = int(value.const)
    quotient, kept = divmod(const - const % g, divisor)
    if divisor % g:
        return None, False
    term = _floor_term(Affine(Fraction(kept), tuple(rest)), divisor, facts)
    if term is None:
        return None, False
    return base + Affine.of(quotient) + term, False


def _floor_term(inner: Affine, divisor: int, facts: dict[str, Fact]) -> Affine | None:
    """``inner // divisor`` as a new name, its fact added to ``facts``; None
    when ``inner`` may be negative (C's ``/`` truncates)."""
    lo, hi = value_range(inner, facts)
    if lo is None or lo < 0:
        return None
    quotient_of = ast.BinOp(render(inner), ast.Div(), ast.Constant(divisor))
    name = f"({ast.unparse(quotient_of)})"
    facts[name] = Fact(
        1,
        math.floor(lo / divisor),
        None if hi is None else math.floor(hi / divisor),
        frozenset().union(*({n} | facts[n].depends for n, _ in inner.terms)),
        inner,
    )
    return Affine.term(name)


def _coarse_quotient(
    const: Fraction,
    rest: list[tuple[str, Fraction]],
    divisor: int,
    facts: dict[str, Fact],
) -> Affine | None:
    """``(C + F) // divisor`` for ``rest`` and ``const`` split into a coarse
    part ``C``, the terms whose steps are multiples of some ``m`` dividing
    ``divisor``, and a fine part ``F``, the other terms and the constant,
    whose range lies within one window ``[q * m, q * m + m)``.  ``C + q * m``
    is a multiple of ``m``, so its remainder mod ``divisor`` is at most
    ``divisor - m``, and ``F - q * m``, in ``[0, m)``, can't carry the sum
    past the next multiple of ``divisor``: the quotient is ``(C + q * m) //
    divisor``, a name that every fine part in the window shares (a K tile
    offset that is a multiple of 128, plus a lane's position within the
    tile, below 128: one super-block index for all of a lane's elements).
    The largest such ``m`` is taken; None when there is none, or when the
    floor term's dividend may not compute within ``int``
    (:func:`renders_within_int`): it leaves out terms of the dividend it was
    split from, which bounded it."""
    steps = {name: int(coeff * facts[name].multiple) for name, coeff in rest}
    for m in sorted({math.gcd(st, divisor) for st in steps.values()}, reverse=True):
        if m == 1:
            break
        coarse = tuple((n, c) for n, c in rest if steps[n] % m == 0)
        fine = tuple((n, c) for n, c in rest if steps[n] % m)
        if not fine:
            continue
        lo, hi = value_range(Affine(const, fine), facts)
        if lo is None or hi is None or math.floor(hi / m) != math.floor(lo / m):
            continue
        whole, kept = divmod(math.floor(lo / m) * m, divisor)
        inner = Affine(Fraction(kept), coarse)
        if not renders_within_int(inner, facts):
            continue
        term = _floor_term(inner, divisor, facts)
        if term is not None:
            return Affine.of(whole) + term
    return None


def remainder(
    value: Affine, divisor: int, facts: dict[str, Fact], coarse: bool = False
) -> Affine | None:
    """``value % divisor``: ``value - divisor * (value // divisor)``.  From
    the coarse split's quotient, which *coarse* allows as in
    :func:`floor_divide`, only where it computes within ``int``
    (:func:`renders_within_int`)."""
    quotient, split = _floor_divide(value, divisor, facts, coarse)
    if quotient is None:
        return None
    folded = value + quotient.scale(Fraction(-divisor))
    if split and not renders_within_int(folded, facts):
        return None
    return folded


#: The range of Metal's ``int``, in which index arithmetic runs.
_INT_MIN, _INT_MAX = -(2**31), 2**31 - 1


def renders_within_int(value: Affine, facts: dict[str, Fact]) -> bool:
    """Whether every value ``render(value)`` computes lies within ``int``
    for all values of its names, each bounded by its fact: every literal,
    every product, every partial sum (the positive terms first, then the
    negative terms, then the constant) and the dividend of every floor term
    in it.  A name unbounded either way makes it False."""
    if abs(value.const) > _INT_MAX:
        return False
    low = high = Fraction(0)
    for name, coeff in sorted(value.terms, key=lambda t: t[1] < 0):
        fact = facts[name]
        if fact.lo is None or fact.hi is None:
            return False
        if fact.dividend is not None and not renders_within_int(fact.dividend, facts):
            return False
        times, over = abs(coeff.numerator), coeff.denominator
        if times > _INT_MAX or over > _INT_MAX:
            return False
        # ``name / over`` truncates; then the product by ``times``.
        lo, hi = (int(Fraction(b, over)) * times for b in (fact.lo, fact.hi))
        if min(lo, hi) < _INT_MIN or max(lo, hi) > _INT_MAX:
            return False
        lo, hi = min(lo, hi), max(lo, hi)
        if coeff < 0:
            lo, hi = -hi, -lo
        low, high = low + lo, high + hi
        if low < _INT_MIN or high > _INT_MAX:
            return False
    low, high = low + value.const, high + value.const
    return low >= _INT_MIN and high <= _INT_MAX


#: Calls the walker prints as floor division and remainder.
FLOOR_DIVIDE = "c10.metal.floor_divide"
REMAINDER = "c10.metal.remainder"


def _callee(node: ast.AST) -> str | None:
    """A call's callee as written (``c10.metal.floor_divide``)."""
    if isinstance(node, ast.Call):
        return ast.unparse(node.func)
    return None


class _Evaluator:
    def __init__(
        self, facts: dict[str, Fact], env: dict[str, object], coarse: bool = False
    ) -> None:
        self.facts = facts
        self.env = env
        #: Whether quotients may take the coarse split (``floor_divide``).
        self.coarse = coarse
        #: Whether the value evaluated last read a signed ``int``: a
        #: ``static_cast<int>`` or a name assigned from one.
        self.signed = False
        #: The names assigned a signed value.
        self.signed_names: set[str] = set()

    def nonnegative(self, value: Affine) -> bool:
        lo = value_range(value, self.facts)[0]
        return lo is not None and lo >= 0

    def __call__(self, node: ast.AST) -> Affine | None:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Affine.of(node.value)
        if isinstance(node, ast.Name):
            if node.id in self.signed_names:
                self.signed = True
            value = self.env.get(node.id)
            if isinstance(value, Affine):
                return value
            if value is None and node.id in self.facts:
                return Affine.term(node.id)
            return None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            vector = self.env.get(node.value.id)
            index = self(node.slice)
            if isinstance(vector, tuple) and index is not None:
                at = index.constant
                if at is not None and 0 <= at < len(vector):
                    return vector[at]
            return None
        if isinstance(node, ast.BinOp):
            return self._binop(node)
        name = _callee(node)
        if (
            name == "static_cast"
            and isinstance(node, ast.Call)
            and len(node.args) == 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "int"
        ):
            # A tile index read as the signed index type: the names the fold
            # models (lane coordinates, element positions, tile offsets) are
            # int index values, which the cast leaves as they are.  Like every
            # + and * the fold rewrites, this assumes the index arithmetic
            # doesn't overflow 32 bits (a view that may reach 2**31 computes
            # its offsets in long, which the fold leaves alone).  The value
            # stays signed: :func:`fold` renders it as an int.
            self.signed = True
            return self(node.args[1])
        if name in (FLOOR_DIVIDE, REMAINDER):
            assert isinstance(node, ast.Call)
            value, divisor = (self(a) for a in node.args)
            d = None if divisor is None else divisor.constant
            if value is None or d is None or d <= 0:
                return None
            fold = floor_divide if name == FLOOR_DIVIDE else remainder
            return fold(value, d, self.facts, self.coarse)
        return None

    def _binop(self, node: ast.BinOp) -> Affine | None:
        left, right = self(node.left), self(node.right)
        if left is None or right is None:
            return None
        op = node.op
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left + right.scale(Fraction(-1))
        if isinstance(op, ast.Mult):
            if left.constant is not None:
                return right.scale(Fraction(left.constant))
            if right.constant is not None:
                return left.scale(Fraction(right.constant))
            return None
        d = right.constant
        if d is None or d <= 0:
            return None
        # C's integer / and % are floor division and remainder at a
        # dividend that can't be negative.
        if isinstance(op, (ast.Div, ast.FloorDiv)) and (
            isinstance(op, ast.FloorDiv) or self.nonnegative(left)
        ):
            return floor_divide(left, d, self.facts, self.coarse)
        if isinstance(op, ast.Mod) and self.nonnegative(left):
            return remainder(left, d, self.facts, self.coarse)
        if isinstance(op, ast.BitAnd) and left.constant is not None:
            return Affine.of(left.constant & d)
        if isinstance(op, ast.RShift) and left.constant is not None:
            return Affine.of(left.constant >> d)
        return None


def _divides(node: ast.AST) -> bool:
    """Whether ``node`` divides or takes a remainder."""
    return any(
        isinstance(n, ast.BinOp)
        and isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod))
        or _callee(n) in (FLOOR_DIVIDE, REMAINDER)
        for n in ast.walk(node)
    )


def render(value: Affine) -> ast.expr:
    """``value`` as an expression: each term ``name * a`` or, with ``a =
    p / q``, ``name / q * p`` (an exact division: ``q`` divides the name's
    multiple), then the constant."""
    parts: list[str] = []
    # Positive terms first, so a leading term needs no sign.
    for name, coeff in sorted(value.terms, key=lambda t: t[1] < 0):
        term = name if coeff.denominator == 1 else f"({name} / {coeff.denominator})"
        if abs(coeff.numerator) != 1:
            term = f"{term} * {abs(coeff.numerator)}"
        parts.append(("- " if coeff < 0 else "+ ") + term)
    const = int(value.const)
    if const or not parts:
        parts.append(("- " if const < 0 else "+ ") + str(abs(const)))
    text = " ".join(parts)
    text = text[2:] if text.startswith("+ ") else f"0 {text}"
    return ast.parse(f"({text})", mode="eval").body


def evaluate(
    node: ast.AST, env: Mapping[str, object], facts: dict[str, Fact]
) -> Affine | None:
    """``node``'s affine value over ``env`` and ``facts``, or None;
    ``facts`` gains the facts of the floor terms in it."""
    return _Evaluator(facts, dict(env))(node)


def fold(
    stmts: list[ast.stmt],
    env: dict[str, object],
    facts: dict[str, Fact],
    check: Callable[[Affine, dict[str, Fact]], bool] | None = None,
) -> list[ast.stmt]:
    """``stmts`` with each assignment or element binding whose value divides
    or takes a remainder, and is affine over ``env`` (names' affine values,
    or tuples of them for a ``uint3``) and ``facts``, rewritten to its
    folded form.  ``env`` gains the statements' affine values, and ``facts``
    the facts of the floor terms in them (``floor_divide``).  Any other
    statement (a nested loop or branch, an in-place or tuple assignment)
    leaves the names it binds without a value in ``env``.  The names that
    ``facts`` describe, and the names their terms read (``tid`` of
    ``tid[0]``), must not be rebound in ``stmts``: a value folded over a
    fact would read the new binding.  With *check*, a statement is rewritten
    only where *check* accepts its folded value (``lane_index_fold`` passes
    :func:`renders_within_int`), and quotients may take the coarse split
    (:func:`floor_divide`)."""
    evaluate = _Evaluator(facts, env, coarse=check is not None)
    out: list[ast.stmt] = []
    for stmt in stmts:
        if isinstance(stmt, ast.Expr) and _callee(stmt.value) == BIND:
            call = stmt.value
            assert isinstance(call, ast.Call)
            name = ast.literal_eval(call.args[0])
            value = call.args[1]
            if _callee(value) == "uint3":
                assert isinstance(value, ast.Call)
                parts = tuple(evaluate(a) for a in value.args)
                env[name] = parts
                evaluate.signed_names.discard(name)
                if not any(_divides(a) for a in value.args):
                    out.append(stmt)
                    continue
                args = [
                    render(v)
                    if v is not None
                    and _divides(a)
                    and (check is None or check(v, facts))
                    else a
                    for a, v in zip(value.args, parts, strict=True)
                ]
                out.append(_rebind(stmt, name, ast.Call(value.func, args, [])))
                continue
            folded = _value(evaluate, name, value)
            env[name] = folded
            if (
                folded is not None
                and _divides(value)
                and (check is None or check(folded, facts))
            ):
                out.append(_rebind(stmt, name, _render(folded, evaluate.signed)))
                continue
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            name = stmt.targets[0].id
            folded = _value(evaluate, name, stmt.value)
            env[name] = folded
            if (
                folded is not None
                and _divides(stmt.value)
                and (check is None or check(folded, facts))
            ):
                value = _render(folded, evaluate.signed)
                new = ast.Assign([ast.Name(name, ast.Store())], value)
                out.append(ast.fix_missing_locations(ast.copy_location(new, stmt)))
                continue
        else:
            # Any other statement (a nested loop or branch, an in-place or
            # tuple assignment) may rebind names: their values are unknown
            # from here on.
            for node in ast.walk(stmt):
                for name in assigned_names(node):
                    env.pop(name, None)
                    evaluate.signed_names.discard(name)
        out.append(stmt)
    return out


def _value(evaluate: _Evaluator, name: str, node: ast.expr) -> Affine | None:
    """``node``'s affine value, assigned to ``name``; ``name`` is signed
    when the value is."""
    evaluate.signed = False
    value = evaluate(node)
    if evaluate.signed:
        evaluate.signed_names.add(name)
    else:
        evaluate.signed_names.discard(name)
    return value


def _render(value: Affine, signed: bool) -> ast.expr:
    """``value`` rendered, as an ``int`` when it was signed: its terms may be
    unsigned (a tile offset is a ``uint``), over which a negative value, an
    index before the tile's start, would wrap."""
    rendered = render(value)
    if not signed or value.constant is not None:
        return rendered
    return ast.Call(
        ast.Name("static_cast", ast.Load()), [ast.Name("int", ast.Load()), rendered], []
    )


def _rebind(stmt: ast.stmt, name: str, value: ast.expr) -> ast.stmt:
    call = ast.Call(ast.Name(BIND, ast.Load()), [ast.Constant(name), value], [])
    return ast.fix_missing_locations(ast.copy_location(ast.Expr(call), stmt))
