"""The thread-to-element mapping of the addresses an emitted body computes.

``lane_loops.barriers.add_thread_barriers`` separates with barriers the
accesses of one tensor that the threads of a CTA could race on.  Whether two
accesses can touch one element from different threads is a question about
their address mappings, not about the names they read: ``x[t + 1]`` beside
``x[t]`` reads the thread's coordinate and yet names the neighbour's
element, and so do ``x[n - 1 - t]`` and ``x[(t + 1) % n]``.  This module
translates an address term into a symbolic expression over the thread
coordinates (``cute.arch.thread_idx()[axis]``), the loop variables of the
lane loops, V-loops and the loops inside a statement, and uniform values
(everything else: a tile offset, a kernel argument, a shape query), by
inlining the definitions reaching the body in program order, and proves for
a pair of accesses which coordinates the equations "a term of the first
equals the same term of the second" force to be equal: along those thread
axes the two accesses can only meet on one thread, whose accesses stay in
program order.  A lane variable forced equal confines the pair to its lane;
the iteration of the device loop around the body forced equal (its
variable modelled as ``start + step * iteration`` from the loop's header)
confines it to one iteration.

The proof is a mixed-radix argument over the difference of the two sides,
a sum of terms ``c_i * y_i`` over bounded integer quantities: a variable's
difference between the accesses (``|y| <= r - 1`` for a range ``r``), a
variable or a ``p % m`` of one access alone (``0 <= y <= r - 1``), the
constant.  Sorted by coefficient, the terms fall into groups summing to
zero: a group closes when the interval of its sum lies strictly between
the negated and the positive gcd of the later coefficients (and of the
modulus, for an equation ``p % m == q % m`` taken modulo ``m``), and inside
a closed group a term is zero when the sum of the terms before it is
smaller than its coefficient.  This proves the tile's per-thread index
``offset + tid + lane * threads`` with ``tid < threads`` one thread's, a
contiguous ``offset + tid * lanes + lane`` with ``lane < lanes``, a
flattened ``tid_x + tid_y * 32`` with ``tid_x < 32``, and a swizzled
shared-memory address whose dimensions ``a % m`` and ``a // m`` together
determine ``a`` (and ``(x % m) // d`` alongside ``x % d`` when ``d | m``
determines ``x % m``, and ``x // d % m`` alongside ``x // (d * m)`` determines
``x // d``).  The ranges come from the launch thread counts (refined
by a conjunct ``thread_idx()[axis] < c`` or a termwise non-negative sum mask
``... + c * thread_idx()[axis] < bound`` of the branches enclosing both
accesses), the lane loops' trip counts and the literal bounds of the loops
(a block-size constant included).  A conjunct bounding an index by a
literal (a tile mask's ``indices < end`` with the end a literal) bounds
that index as one quantity for an access under it (``bounds``,
``_BOUNDED``): the padded elements past the tile's end, which the program
never touches, do not count, so a flattened ``n * row + column`` with
``column = 64 * iteration + thread < n`` is one row's whatever the column
tile's padding; the quantity is one of the argument's terms when both
accesses run under the bound (``pair_ranges``), its value's parts
otherwise, and two quantities forced equal force their values' parts
equal in turn.  An index in which only the variable of a loop or a
remainder may be negative stays one quantity as well, but has no range.
Beside another term a bound tells little (``base + lane`` of a vector whose
first element alone is under the mask is one value for two bases), while
the radices of the parts may tell the threads apart, so terms that are plain
sums are compared as such too (``_plain_sum``), and so are two indices whose
quotients and remainders by one number are equal (``e = base + lane`` in the
address ``288 * (e // 286) + e % 286``), where the kernel has the same numbers
as the model (``_is_exact``).  A conjunct bounding the
index by a uniform value instead (the end a kernel argument: a dynamic
shape's size, a segment's end every thread loads alike) makes that value a
radix of the argument: the terms
it multiplies and the bounded index's difference between the two
accesses are zero separately (``K * row + column`` with ``column < K``
equal on both sides forces the rows equal and the columns equal, whatever
value ``K`` has, since it exceeds a nonnegative column), while the index
stays the sum of its parts in the terms for the rest of the argument.  A
conjunct is read where its branch stands: one around a compound statement
over the definitions reaching the body, so it bounds none of the names the
statement defines for itself (a device loop's own index), one inside it
over the statement's own definitions.  A packet (a
vector load, a store flush) covers one element per iteration of its
wrapper's V-loop along the dimension its per-thread base indexes: its term
there is the base's plus the V-loop's variable (``packet``), so the
packet's later elements meet the other access as much as its first, and
two accesses whose terms can never be equal never meet.  A value the
translation does not know (a loaded index, a name a call defines) is an
unknown integer of either sign, differing between the two accesses like any
variable: the part of a term it stands for proves nothing, while the rest
still does (``base + tid`` with a loaded ``base`` times the block size
confines the pair to the thread).  A name a definition around the body
loads from a kernel argument nothing in view writes (a tensor made in
view, a thread's register array, is no such source), at an address over
uniform values alone, is a uniform value itself (``uniform_load``): every
thread and lane reads the same element before the body runs (a segment's
start loaded by the block's index), so the rows it offsets are one lane's
or one thread's when the rest of the term says so.
Whatever the argument cannot prove counts as another thread's element: a
gathered index, a modular wrap, a reversal, an offset differing between the
two accesses, a loop variable of unknown range before a larger coefficient.

The variable of a loop around the body is one value on every thread within
an iteration and ``start + step * iteration`` between two of them
(``iteration_symbol``); it is bound by the loop's own header, whatever
earlier statement (a finished sibling loop over the same block, reusing the
variable) defined the name before the body.  Without a literal start and an
ascending literal step it is itself the unknown.
"""

from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import enum
import itertools
import math
import re
from typing import TYPE_CHECKING
from typing import cast

import sympy

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

_FLOOR_DIVIDE = sympy.Function("_helion_floor_divide")
_MODULO = sympy.Function("_helion_modulo")
# The DSL's ``%``, which has the sign of its dividend, where that or the divisor may
# be negative: a quantity without a range.
_REMAINDER = sympy.Function("_helion_remainder")
# An index a tile mask's conjunct bounds, kept as one quantity of the proof
# (``AddressMaps.bounds``); its argument is the index's value.
_BOUNDED = sympy.Function("_helion_bounded")
# A quantity under the bounds that hold for the kernel's own numbers (``bounds``).
_EXACTLY = sympy.Function("_helion_exactly")
_Equation = tuple[sympy.Expr, sympy.Expr, int]
# A bound on a quantity of the proof (``AddressMaps.bounds``): a literal, a
# uniform value the argument takes as a radix (``AddressMaps._forced_equal``), or
# ``math.inf`` for a quantity that may be negative, of which it tells nothing.
Bound = int | float | sympy.Symbol
_UNIFORM_PREFIX = "_helion_uniform_"
_INTEGER_CAST = re.compile(r"^(?:cutlass\.)?(?:Int|Uint)(8|16|32|64)$")
_THREAD_INDEX = "cute.arch.thread_idx"
# Calls whose value is the same on every thread of the CTA and in every
# iteration: a shape query of a tensor, the CTA's own coordinates.
_UNIFORM_CALLS = (
    "cute.size",
    "cute.arch.block_idx",
    "cute.arch.block_dim",
    "cute.arch.grid_dim",
    "cute.arch.cluster_idx",
    "cute.arch.cluster_dim",
    "cute.arch.block_in_cluster_idx",
)
_OPERATORS: dict[str, type[ast.operator | ast.unaryop]] = {
    "operator.add": ast.Add,
    "operator.sub": ast.Sub,
    "operator.mul": ast.Mult,
    "operator.floordiv": ast.FloorDiv,
    "operator.mod": ast.Mod,
    "operator.neg": ast.USub,
    "_cute_python_mod": ast.Mod,
}
_LOOP_CALLS = ("range", "cutlass.range", "cutlass.range_constexpr")


def _fits(reach: tuple[int, int] | None) -> bool:
    """Whether the numbers from ``reach[0]`` to ``reach[1]`` are 32-bit ones."""
    return reach is not None and reach[0] >= -(2**31) and reach[1] < 2**31


def thread_symbol(axis: int) -> sympy.Symbol:
    """The coordinate of a thread along launch axis ``axis``."""
    return sympy.Symbol(f"_helion_thread_{axis}", integer=True, nonnegative=True)


def loop_symbol(name: str) -> sympy.Symbol:
    """The iteration of the loop with variable ``name`` (its trip index)."""
    return sympy.Symbol(f"_helion_loop_{name}", integer=True, nonnegative=True)


def uniform_symbol(name: str) -> sympy.Symbol:
    """The value of a name the body does not define (uniform on every thread)."""
    return sympy.Symbol(f"{_UNIFORM_PREFIX}{name}", integer=True)


def iteration_symbol(name: str) -> sympy.Symbol:
    """The iteration of the device loop with variable ``name`` around the body."""
    return sympy.Symbol(f"_helion_iteration_{name}", integer=True, nonnegative=True)


def _other_side(symbol: sympy.Symbol) -> sympy.Symbol:
    """``symbol`` as evaluated by the second access of a pair."""
    return sympy.Symbol(f"{symbol.name}__other", **symbol.assumptions0)


def _is_known_nonnegative(expr: sympy.Expr) -> bool:
    """Whether ``expr`` is provably >= 0 for all valid grid/thread/loop values."""
    if expr.is_nonnegative is True:  # pyrefly: ignore[missing-attribute]
        return True
    if isinstance(expr, sympy.Symbol):
        return expr.name.startswith(
            (
                "_helion_thread_",
                "_helion_loop_",
                "_helion_iteration_",
                "_helion_uniform_cute.arch.block_idx()",
            )
        )
    if isinstance(expr, (sympy.Add, sympy.Mul)) or expr.func is _BOUNDED:
        return all(_is_known_nonnegative(cast("sympy.Expr", a)) for a in expr.args)
    if expr.func in (_FLOOR_DIVIDE, _MODULO) and len(expr.args) == 2:
        divisor = cast("sympy.Expr", expr.args[1])
        return (
            bool(divisor.is_Integer)
            and int(divisor) > 0  # pyrefly: ignore [bad-argument-type]
            and _is_known_nonnegative(cast("sympy.Expr", expr.args[0]))
        )
    return False


def _simplify_divmod_op(
    op: type[ast.FloorDiv | ast.Mod], left: sympy.Expr, right: sympy.Expr
) -> sympy.Expr:
    """Pull exact integer multiples of a positive literal divisor ``d`` out of
    ``left // d`` or ``left % d``."""
    expanded_left = sympy.expand(left)
    expanded_right = sympy.expand(right)
    if (
        expanded_left.is_Integer
        and expanded_right.is_Integer
        and int(expanded_right) != 0
    ):
        return sympy.Integer(
            int(expanded_left) // int(expanded_right)
            if op is ast.FloorDiv
            else int(expanded_left) % int(expanded_right)
        )
    if expanded_right.is_Integer and int(expanded_right) > 0:
        divisor = int(expanded_right)
        quot_terms: list[sympy.Expr] = []
        rem_terms: list[sympy.Expr] = []
        for term in sympy.Add.make_args(expanded_left):
            coeff, rest = cast("sympy.Expr", term).as_coeff_Mul()
            if coeff.is_Integer and int(coeff) % divisor == 0:
                quot_terms.append(sympy.Mul(sympy.Integer(int(coeff) // divisor), rest))
            else:
                rem_terms.append(cast("sympy.Expr", term))
        if quot_terms:
            rem_expr = sympy.Add(*rem_terms) if rem_terms else sympy.Integer(0)
            if op is ast.Mod:
                if rem_expr.is_Integer:
                    return sympy.Integer(int(rem_expr) % divisor)
                return cast("sympy.Expr", _MODULO(rem_expr, expanded_right))
            quot_expr = sympy.Add(*quot_terms)
            if rem_expr.is_Integer:
                return sympy.Add(quot_expr, sympy.Integer(int(rem_expr) // divisor))
            return sympy.Add(
                quot_expr,
                cast("sympy.Expr", _FLOOR_DIVIDE(rem_expr, expanded_right)),
            )
    function = _FLOOR_DIVIDE if op is ast.FloorDiv else _MODULO
    return cast("sympy.Expr", function(expanded_left, expanded_right))


def _is_digit_of(
    first: sympy.Expr, second: sympy.Expr, whole: sympy.Expr, other: sympy.Expr
) -> bool:
    """Whether ``first`` and ``second`` are ``p // d % m`` and ``q // d % m`` for the
    ``p // (d * m)`` and ``q // (d * m)`` of ``whole`` and ``other``, with literals
    above zero for ``d`` and ``m``."""
    if not (
        whole.func is other.func is _FLOOR_DIVIDE
        and first.func is second.func is _MODULO
        and first.args[0].func is second.args[0].func is _FLOOR_DIVIDE
    ):
        return False
    divisor = cast("sympy.Expr", first.args[0].args[1])
    modulus = cast("sympy.Expr", first.args[1])
    return (
        (divisor, modulus) == (second.args[0].args[1], second.args[1])
        and isinstance(divisor, sympy.Integer)
        and isinstance(modulus, sympy.Integer)
        and min(int(divisor), int(modulus)) > 0
        and (first.args[0].args[0], second.args[0].args[0])
        == (whole.args[0], other.args[0])
        and sympy.Mul(divisor, modulus) == whole.args[1] == other.args[1]
    )


def _simplify_divmod(expr: sympy.Expr) -> sympy.Expr:
    """Re-apply ``_simplify_divmod_op`` bottom-up after unwrapping ``_BOUNDED``
    atoms so both sides of a pair share the same canonical div/mod form."""
    if not expr.args:
        return expr
    new_args = tuple(_simplify_divmod(cast("sympy.Expr", a)) for a in expr.args)
    if expr.func is _FLOOR_DIVIDE and len(new_args) == 2:
        return _simplify_divmod_op(ast.FloorDiv, new_args[0], new_args[1])
    if expr.func is _MODULO and len(new_args) == 2:
        return _simplify_divmod_op(ast.Mod, new_args[0], new_args[1])
    if new_args == expr.args:
        return expr
    return cast("sympy.Expr", expr.func(*new_args))


def _divided(
    op: type[ast.FloorDiv | ast.Mod], left: sympy.Expr, right: sympy.Expr
) -> sympy.Expr:
    """Python's ``left // right`` or ``left % right``, in a form that ``_as_modulo`` keeps.

    Which multiples of the divisor are taken out depends on the terms, and those of
    ``(4 * n + 2) % 4 * t`` are others once the remainder is Python's.  Where the result
    would have another form then than the division of the operands' forms, nothing is
    taken out.
    """
    result = _simplify_divmod_op(op, left, right)
    forms = (_as_modulo(left), _as_modulo(right))
    if forms != (left, right) and _as_modulo(result) != _simplify_divmod_op(op, *forms):
        function = _FLOOR_DIVIDE if op is ast.FloorDiv else _MODULO
        return cast("sympy.Expr", function(sympy.expand(left), sympy.expand(right)))
    return result


def _as_modulo(expr: sympy.Expr) -> sympy.Expr:
    """``expr`` with every ``_REMAINDER`` in it as the ``_MODULO`` of its operands."""
    if not expr.has(_REMAINDER):
        return expr
    return _simplify_divmod(
        cast(
            "sympy.Expr",
            expr.replace(
                lambda node: node.func is _REMAINDER, lambda node: _MODULO(*node.args)
            ),
        )
    )


def _bounded(value: sympy.Expr) -> sympy.Expr:
    """``value`` as one bounded quantity of the proof (``AddressMaps.bounds``)."""
    return cast("sympy.Expr", _BOUNDED(sympy.expand(value)))


def _bounded_form(value: sympy.Expr) -> sympy.Expr:
    """``_bounded(value)`` as ``AddressMaps.bounds`` names it: with Python's ``%``.

    So two indices that differ in a remainder of open sign alone are one quantity.
    """
    return _bounded(_as_modulo(value))


def _tighter(first: Bound, second: Bound) -> Bound:
    """The tighter of two bounds on one quantity: the smaller number, a number over a uniform value.

    Of two uniform values it is the one whose name comes first: the conjuncts have no order.
    """
    if isinstance(first, sympy.Symbol) and isinstance(second, sympy.Symbol):
        return min(first, second, key=str)
    if isinstance(first, sympy.Symbol):
        return second
    return first if isinstance(second, sympy.Symbol) else min(first, second)


def _sum_of_parts(term: sympy.Expr) -> sympy.Expr:
    """``term`` with every bounded index in it as the sum of its parts."""
    return cast(
        "sympy.Expr",
        term.replace(lambda node: node.func is _BOUNDED, lambda node: node.args[0]),
    )


def whole_quantities(bounds: Mapping[sympy.Expr, Bound]) -> frozenset[sympy.Expr]:
    """The quantities among ``bounds`` a term keeps whole (``AddressMaps.translate``).

    An index bounded by a literal, which the mixed-radix argument ranges
    as one term (or not at all, where it may be negative); one bounded by a
    uniform value stays the sum of its parts, which the argument's symbolic
    radix step matches (``AddressMaps._forced_equal``).
    """
    return frozenset(
        quantity
        for quantity, bound in bounds.items()
        if not isinstance(bound, sympy.Symbol) and quantity.func is not _EXACTLY
    )


class _Approximation(enum.Flag):
    """What a term takes for what it is on most addresses only."""

    NONE = 0
    # A quotient or a remainder, of a number that may have wrapped.
    DIVISION = enum.auto()
    # One that the model has in another form, as ``4 * n`` for ``(n * 2**26) // 2**24``:
    # another number where the dividend wrapped.
    FOLDED = enum.auto()
    # A number that may leave 32 bits: the kernel may have another one, which depends on
    # the types.  So may one below zero of an unsigned type, or beside an operand of one.
    WIDE = enum.auto()
    # A quotient or a remainder of such a number.
    WRAPS = enum.auto()
    # A number of an unsigned type.
    UNSIGNED = enum.auto()
    # A value that the translation does not know, which may be a float.
    UNKNOWN = enum.auto()
    # A part that may have another value: a cast to 8 or 16 bits, a name that may be a
    # float, the variable of a loop that another statement assigns too.
    VALUE = enum.auto()
    # A name that gets more than one value: the translation has the same one for each
    # statement that reads it, wherever it stands.
    SEVERAL = enum.auto()


_INEXACT = _Approximation.WRAPS | _Approximation.UNKNOWN | _Approximation.VALUE


@dataclasses.dataclass(frozen=True)
class Load:
    """A load among the definitions around a body, defining one name.

    ``tensor`` is the tensor loaded, ``terms`` the index term of each of its
    dimensions, ``guards`` the mask and the fill of a masked load (``...
    if mask else fill``; empty for a plain one), ``value`` the defining
    statement's value node and ``statement`` the statement
    (``AddressMaps.uniform_load``).
    """

    tensor: str
    terms: tuple[ast.AST, ...]
    guards: tuple[ast.AST, ...]
    value: ast.expr
    statement: ast.AST


def _flatten(node: ast.AST) -> list[ast.AST]:
    if isinstance(node, ast.Tuple):
        return [term for element in node.elts for term in _flatten(element)]
    return [node]


def flat_terms(terms: Iterable[ast.AST]) -> list[ast.AST]:
    """The per-dimension terms of an address, a nested coordinate tuple flattened."""
    return [term for node in terms for term in _flatten(node)]


class _Local:
    """The names one statement defines and the loops it runs, in source order."""

    def __init__(self, node: ast.AST, renames: Mapping[str, str]) -> None:
        self.renames = renames
        self.definitions: dict[str, ast.expr | None] = {}
        self.loops: list[ast.For] = []
        # The names that a statement other than the header of a loop defines.
        self.assigned: set[str] = set()
        self._read: set[str] = set()
        self._visit(node)

    def _canonical(self, name: str) -> str:
        return self.renames.get(name, name)

    def _define(
        self, target: ast.expr, value: ast.expr | None, *, loop: bool = False
    ) -> None:
        if isinstance(target, ast.Name):
            name = self._canonical(target.id)
            if not loop:
                self.assigned.add(name)
            # A second definition, or one after a read (a loop-carried
            # value), leaves the name's value unknown.
            self.definitions[name] = (
                None if name in self.definitions or name in self._read else value
            )
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self._define(element, None)
        elif isinstance(target, ast.Starred):
            self._define(target.value, None)
        else:
            # A subscript or attribute target stores into the object; the
            # name keeps its value, and the index expressions are reads.
            self._visit(target)

    def _visit(self, node: ast.AST) -> None:
        if isinstance(node, ast.Assign):
            self._visit(node.value)
            for target in node.targets:
                self._define(target, node.value)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self._visit(node.value)
            self._define(node.target, node.value)
        elif isinstance(node, ast.AugAssign):
            self._visit(node.value)
            self._define(node.target, None)
        elif isinstance(node, ast.For):
            self._visit(node.iter)
            self.loops.append(node)
            self._define(node.target, None, loop=True)
            for child in [*node.body, *node.orelse]:
                self._visit(child)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            name = self._canonical(node.id)
            if name not in self.definitions:
                self._read.add(name)
        else:
            for child in ast.iter_child_nodes(node):
                self._visit(child)


# A loop over a name, by that name, with the definitions its header reads.
_Loop = tuple[str, ast.For, _Local]


@dataclasses.dataclass(frozen=True)
class _Variable:
    """What is known of the variable of a loop, or of those of all loops over a name.

    ``value`` is ``start + step * iteration``, or the symbol of the iteration alone for
    a variable that is an unknown itself.  ``count`` is the number of iterations, None
    where it is unknown.  ``signed`` tells whether the variable may be negative,
    ``grows`` whether it is larger in each iteration than in the one before, and
    ``plain`` whether the loop's header has literals alone (``_is_literal``).
    """

    value: sympy.Expr
    count: int | None
    signed: bool
    grows: bool = True
    plain: bool = True

    def either(self, other: _Variable, symbol: sympy.Symbol) -> _Variable:
        """What holds for both variables, ``symbol`` being their iteration."""
        value, count = symbol, None
        if self.value == other.value:
            value = self.value
            if self.count is not None and other.count is not None:
                count = max(self.count, other.count)
        return _Variable(
            value,
            count,
            self.signed or other.signed,
            self.grows and other.grows,
            self.plain and other.plain,
        )


class AddressMaps:
    """The symbolic address terms of a body's statements and the pair proofs over them.

    ``leaves`` are the statements the barrier pass pairs (a compound
    statement defines names and runs loops of its own), ``definitions`` the
    per-thread index definitions around the body, ``loop_counts`` the trip
    counts of the lane loops and V-loops by variable, ``loaded`` the names a
    load, an atomic or a call handed a tensor defines (their values are
    unknown integers, ``_unknown``, unless every thread loads the same
    element, ``uniform_load``; a name defined from one is translated
    through its definition), ``loads`` the loads among the definitions by
    the name each defines, ``written`` the tensors any statement in view
    writes or may write, ``constants`` the values of the block-size
    constants, ``axis_sizes`` the launch thread count along each axis,
    ``grid`` the launch's CTA count along each axis where it is known and
    ``carried`` the names whose value a loop around the body carries, which
    their definition ahead of the loop does not give.  A loop around the body
    (``outer_loops``) counts as beginning at one place for all threads, unless
    ``starts_differ``.
    """

    def __init__(
        self,
        *,
        axis_sizes: Mapping[int, int],
        loop_counts: Mapping[str, int],
        leaves: Sequence[ast.AST],
        definitions: Sequence[ast.AST],
        renames: Mapping[str, str],
        loaded: Iterable[str],
        constants: Mapping[str, int],
        outer_loops: Sequence[ast.For] = (),
        starts_differ: bool = False,
        loads: Mapping[str, Load] | None = None,
        written: Iterable[str] = (),
        carried: Iterable[str] = (),
        grid: Mapping[int, int] | None = None,
    ) -> None:
        self.axis_sizes = dict(axis_sizes)
        # The number of CTAs along each launch axis by the symbol of the CTA's index.
        self.grid = {
            uniform_symbol(f"cute.arch.block_idx()[{axis}]"): count
            for axis, count in (grid or {}).items()
        }
        self.carried = frozenset(carried)
        self.renames = renames
        self.loaded = frozenset(loaded)
        self.loads = dict(loads or {})
        self.written = frozenset(written)
        # Whether a loaded name is one value on every thread and lane
        # (``uniform_load``), by name.
        self._uniform: dict[str, bool] = {}
        # The names the body's own statements define (``_collect``).
        self.body_defined: set[str] = set()
        # The variables of loops that another statement assigns too.
        self._reassigned: frozenset[str] = frozenset()
        # The names that get more than one value (``_collect``).
        self._several: frozenset[str] = frozenset()
        self.constants = {
            name: sympy.Integer(value) for name, value in constants.items()
        }
        # The variables: the thread coordinates and the loop iterations, with
        # the range of each (None when unknown).
        self.ranges: dict[sympy.Symbol, int | None] = {}
        # The variable of each loop by the symbol of its iteration.  A loop
        # variable inside a statement stands for ``start + step *
        # iteration``; the variable of a loop around the body (``outer_loops``,
        # the device loop whose body this is) for the same between two of
        # its iterations, and for itself within one.
        self._variables: dict[sympy.Symbol, _Variable] = {}
        self.iteration_values: dict[sympy.Symbol, sympy.Expr] = {}
        # With ``starts_differ``: where a loop around the body begins, if that can be
        # another place on each thread.  Its variable is that plus the steps since then,
        # and ``uniform_symbol`` stands for these.
        self._starts: dict[str, tuple[ast.expr, _Local]] = {}
        # The variables of the loops inside the body's own statements.
        self.body_loops: set[str] = set()
        # The values the translation does not know, one variable each
        # (``_unknown``), by the node standing for them.
        self.unknowns: set[sympy.Symbol] = set()
        self._unknowns_by_node: dict[int, sympy.Symbol] = {}
        # The terms with a part that the model may take for another value than it
        # has (``_plain_sum``), and what the translation at hand has met of them.
        self._approximate: dict[sympy.Expr, _Approximation] = {}
        self._approximates = _Approximation.NONE
        self.locals: dict[int, _Local] = {}
        # A statement's surroundings: no definitions of its own, every name
        # as the definitions reaching the body left it (``nest``); the
        # conjuncts of the branches around a statement read there (``bounds``).
        self.outside = _Local(ast.Pass(), renames)
        self.nest: dict[str, ast.expr | None] = {}
        self._translations: dict[
            tuple[int, int, frozenset[sympy.Expr]], sympy.Expr | None
        ] = {}
        # The values of names by their definitions, each with what the model has of it
        # approximately. A definition has another value where a loop's variable that
        # another statement assigns is any number (``_loop_arguments``), and where a name
        # that reads it is itself unknown: ``_cycles`` counts how often a translation met
        # such a name. They hold as long as the variables of the loops and where the loops
        # start do.
        self._named: dict[
            tuple[ast.expr, _Local, frozenset[sympy.Expr], frozenset[str]],
            tuple[sympy.Expr | None, _Approximation],
        ] = {}
        self._cycles = 0
        self._proofs: dict[object, frozenset[sympy.Symbol]] = {}
        # The starts of the tensors with a flat address (``_flat_address``), and the names
        # of which another one may mean the same memory.
        self._flat_starts: set[sympy.Symbol] = set()
        self._shared_names = {
            name for pair in renames.items() if pair[0] != pair[1] for name in pair
        }
        finished, inside = self._collect(leaves, definitions)
        self.body_loops.update(name for name, _, _ in inside)
        around: list[_Loop] = [
            (
                renames.get(loop.target.id, loop.target.id),
                loop,
                _Local(loop.iter, renames),
            )
            for loop in outer_loops
            if isinstance(loop.target, ast.Name)
        ]
        lanes = {
            loop_symbol(name): _Variable(loop_symbol(name), count, signed=False)
            for name, count in loop_counts.items()
        }
        self._reassigned = frozenset(
            name
            for name, _, _ in (*finished, *around, *inside)
            if any(name in local.assigned for local in self.locals.values())
        )
        # The header of a loop reads the variables of others.  A finished loop may
        # stand inside the loops around the body, so any loop over a name may be the
        # last one that ran before its header.
        self._settle([*finished, *around, *inside], lanes)
        # A loop around the body binds its variable for every statement of
        # the body, over any loop among the definitions (a finished sibling
        # over the same block) that defined the name before it.  A loop of
        # the body binding the variable again leaves it, for both, the plain
        # iteration of unknown range.  (A definition that stands before such a
        # loop and reads the name is read with the loop's variable too.)
        known = self._read_headers(finished, lanes)
        for name, loop, local in around:
            symbol = iteration_symbol(name)
            variable = self._model_loop(loop, local, symbol)
            if starts_differ and name not in self.body_loops:
                variable = self._from_its_start(name, loop, local, symbol) or variable
            if name in self.body_loops:
                known[loop_symbol(name)] = dataclasses.replace(
                    variable, value=loop_symbol(name), count=None
                )
                continue
            known.pop(loop_symbol(name), None)
            known[symbol] = variable
            self.iteration_values[uniform_symbol(name)] = variable.value
            self._named.clear()
        self._settle(inside, known)

    # -- definitions -------------------------------------------------------

    def _collect(
        self, leaves: Sequence[ast.AST], definitions: Sequence[ast.AST]
    ) -> tuple[list[_Loop], list[_Loop]]:
        """The loops among the definitions and those of the body's own statements."""
        loops: list[_Loop] = []
        # The definitions in program order: a later definition of a name
        # reaches the body over an earlier one, and a name assigned inside a
        # compound statement (an earlier loop's index) is unknown from there
        # on unless defined again.
        blocked: set[str] = set()
        for node in definitions:
            local = self._local(node, loops)
            simple = self._simple_definition(node, local)
            if simple is not None:
                self.nest[simple[0]] = simple[1]
                blocked.discard(simple[0])
            else:
                for name in local.definitions:
                    self.nest[name] = None
                    blocked.add(name)
        # The body's own statements: a name defined by one of them is the
        # same for every statement reading it, unless the body defines it
        # twice or a definition reaching the body defined it already (which
        # definition a given access reads is not tracked); a compound
        # statement's definitions reach its own accesses only.  A vec
        # wrapper's attached statement is among the definitions already.
        defined: set[str] = set()
        preceding = len(loops)
        for node in leaves:
            if id(node) in self.locals:
                continue
            local = self._local(node, loops)
            simple = self._simple_definition(node, local)
            if simple is not None:
                name, value = simple
                live = name in self.nest and name not in blocked
                self.nest[name] = None if live or name in defined else value
                defined.add(name)
            else:
                for name in local.definitions:
                    self.nest[name] = None
                    defined.add(name)
        self.body_defined = defined
        # One value is the same expression each time, over names that get one value too.
        values: dict[str, set[str | None]] = collections.defaultdict(set)
        for local in self.locals.values():
            for name in local.assigned:
                value = local.definitions[name]
                values[name].add(None if value is None else ast.dump(value))
        self._several = frozenset(
            name for name, each in values.items() if len(each) > 1
        )
        return loops[:preceding], loops[preceding:]

    def _settle(
        self, loops: Sequence[_Loop], known: Mapping[sympy.Symbol, _Variable]
    ) -> None:
        """Take ``known`` and what the headers of ``loops`` tell for the loops' variables.

        A header may read the variable of any of the loops.  Nothing is known of them at
        first.  Each round reads the headers with what the last one told, so what it
        tells holds too, and the rounds end when one tells nothing new.  Each round
        but the last tells more of some variable, at most its number and its sign: more
        rounds than that could only tell more, so stopping there is safe too.
        """
        told = {
            **known,
            **{
                loop_symbol(name): _Variable(
                    loop_symbol(name), None, signed=True, grows=False
                )
                for name, _, _ in loops
            },
        }
        for _round in range(2 * len(loops) + 1):
            for symbol in (*self._variables, *self.unknowns):
                del self.ranges[symbol]
            self._variables = told
            self.ranges.update({symbol: told[symbol].count for symbol in told})
            # A term that was translated before may have another value now.
            self.unknowns.clear()
            self._unknowns_by_node.clear()
            self._uniform.clear()
            self._named.clear()
            told = self._read_headers(loops, known)
            if told == self._variables:
                break

    def _read_headers(
        self, loops: Sequence[_Loop], known: Mapping[sympy.Symbol, _Variable]
    ) -> dict[sympy.Symbol, _Variable]:
        """``known`` and what the headers of ``loops`` tell, for all loops over a name together."""
        variables = dict(known)
        for name, loop, local in loops:
            symbol = loop_symbol(name)
            variable = self._model_loop(loop, local, symbol)
            if symbol in variables:
                # Two loops that share the variable with different bounds leave
                # the variable itself as the unknown.
                variable = variables[symbol].either(variable, symbol)
            variables[symbol] = variable
        return variables

    def _local(self, node: ast.AST, loops: list[_Loop]) -> _Local:
        local = _Local(node, self.renames)
        self.locals[id(node)] = local
        loops.extend(
            (self.renames.get(loop.target.id, loop.target.id), loop, local)
            for loop in local.loops
            if isinstance(loop.target, ast.Name)
        )
        return local

    def _simple_definition(
        self, node: ast.AST, local: _Local
    ) -> tuple[str, ast.expr] | None:
        """``(name, value)`` of a statement defining one name from an expression."""
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or local.loops:
            return None
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if len(targets) != 1 or not isinstance(targets[0], ast.Name):
            return None
        if node.value is None:
            return None
        return self.renames.get(targets[0].id, targets[0].id), node.value

    def _model_loop(
        self, loop: ast.For, local: _Local, symbol: sympy.Symbol
    ) -> _Variable:
        """The variable of ``loop`` as ``start + step * iteration``.

        ``symbol`` is the iteration; the count is None unless the bounds are
        literal (a block-size constant included).  A symbolic start or step, or a
        step below zero, leaves the variable itself as the unknown.  It may be
        negative unless the ends of its range tell otherwise.
        """
        start: sympy.Expr = sympy.Integer(0)
        step: sympy.Expr = sympy.Integer(1)
        count: int | None = None
        stop: sympy.Expr | None = None
        arguments = self._loop_arguments(loop, local)
        if arguments is not None:
            if len(arguments) == 1:
                (stop,) = arguments
            elif len(arguments) == 2:
                first, stop = arguments
                start = start if first is None else first
            else:
                first, stop, third = arguments
                start = start if first is None else first
                step = step if third is None else third
        grows = bool(arguments is not None and step.is_Integer and int(step) > 0)
        if not (grows and start.is_Integer):
            # The variable itself is the unknown.  One that may descend ends before the
            # stop, so the stop bounds it as well as the start.
            nonnegative = self._nonnegative(start) and (
                grows
                or stop is not None
                and self._nonnegative(cast("sympy.Expr", sympy.Add(stop, 1)))
            )
            return _Variable(symbol, None, not nonnegative, grows)
        if stop is not None and stop.is_Integer:
            count = max(-((int(start) - int(stop)) // int(step)), 0)
        value = sympy.Add(start, sympy.Mul(step, symbol))
        plain = isinstance(loop.iter, ast.Call) and all(
            map(self._is_literal, loop.iter.args)
        )
        return _Variable(value, count, int(start) < 0, plain=plain)

    def _from_its_start(
        self, name: str, loop: ast.For, local: _Local, symbol: sympy.Symbol
    ) -> _Variable | None:
        """The steps that ``loop``, around the body, has made, if its threads can begin at
        different places (``_starts``)."""
        arguments = self._loop_arguments(loop, local)
        if arguments is None or len(arguments) == 1:
            return None
        start = arguments[0]
        if start is None or start.free_symbols.isdisjoint(
            {*self.unknowns, *map(thread_symbol, self.axis_sizes)}
        ):
            return None
        self._starts[name] = cast("ast.Call", loop.iter).args[0], local
        self._named.clear()
        step = arguments[2] if len(arguments) > 2 else sympy.Integer(1)
        if step is None or not step.is_Integer or int(step) <= 0:
            return _Variable(
                symbol, self.trip_count(loop), signed=True, grows=False, plain=False
            )
        steps = sympy.Mul(step, symbol)
        return _Variable(steps, self.trip_count(loop), signed=False, plain=False)

    def _is_literal(self, node: ast.expr) -> bool:
        """Whether ``node`` is a number in [0, 2**31) as it stands: a literal or a
        block-size constant, in casts to 32 or 64 bits or not.  What arithmetic makes
        of such numbers may have wrapped."""
        while (
            isinstance(node, ast.Call)
            and len(node.args) == 1
            and (cast_to := _INTEGER_CAST.match(ast.unparse(node.func)))
            and int(cast_to[1]) >= 32
        ):
            (node,) = node.args
        number: object = None
        if isinstance(node, ast.Name):
            number = self.constants.get(self.renames.get(node.id, node.id))
        elif isinstance(node, ast.Constant):
            number = node.value
        return isinstance(number, (int, sympy.Integer)) and 0 <= int(number) < 2**31

    def _loop_arguments(
        self, loop: ast.For, local: _Local
    ) -> list[sympy.Expr | None] | None:
        """The translated arguments of ``loop``'s ``range`` call (one to
        three, a None for each the translation does not know), or None when
        it iterates over anything else.  A loop's variable that another
        statement assigns too may be any number in them."""
        iterator = loop.iter
        if not (
            isinstance(iterator, ast.Call)
            and ast.unparse(iterator.func) in _LOOP_CALLS
            and not iterator.keywords
            and 1 <= len(iterator.args) <= 3
        ):
            return None
        return [
            self._translate(argument, local, self._reassigned, frozenset())
            for argument in iterator.args
        ]

    def trip_count(self, loop: ast.For) -> int | None:
        """The number of iterations of ``loop``, when its bounds' span and its
        step are integers whatever its start (a cluster split's chunk walk
        starts at its CTA's slice, one chunk long); None otherwise."""
        arguments = self._loop_arguments(loop, _Local(loop.iter, self.renames))
        if arguments is None:
            return None
        if len(arguments) == 1:
            arguments = [sympy.Integer(0), *arguments]
        start, stop, *rest = arguments
        step = rest[0] if rest else sympy.Integer(1)
        if start is None or stop is None or step is None:
            return None
        span = sympy.simplify(sympy.Add(stop, sympy.Mul(-1, start)))
        if not (span.is_Integer and step.is_Integer and int(step) > 0):
            return None
        return max(-(-int(span) // int(step)), 0)

    # -- translation ---------------------------------------------------------

    def translate(
        self,
        node: ast.AST,
        statement: ast.AST | _Local,
        bounded: frozenset[sympy.Expr] = frozenset(),
    ) -> sympy.Expr | None:
        """``node``, an address term of ``statement``, over the coordinates, loop variables, uniform and unknown values.

        A part of the term whose value the translation does not know (a
        loaded value, a name defined more than once or by a call it does
        not know, an operation it does not model) is an unknown integer of
        its own (``_unknown``, among ``unknowns``).  A part whose value is
        one of the quantities ``bounded`` (the indices the conjuncts around
        the access bound, as ``bounds`` names them) stays that quantity
        rather than the sum of its parts.
        """
        local = (
            statement if isinstance(statement, _Local) else self.locals[id(statement)]
        )
        key = (id(local), id(node), bounded)
        if key not in self._translations:
            self._approximates = _Approximation.NONE
            value = self._flat_address(node, local, bounded)
            if value is None:
                self._approximates = _Approximation.NONE
                value = self._translate(node, local, frozenset(), bounded)
            if value is not None:
                self._approximates_too(value, self._approximates)
            self._translations[key] = value
        return self._translations[key]

    def _approximates_too(self, term: sympy.Expr, how: _Approximation) -> None:
        """Note that ``term`` stands for an address of which the model has ``how`` approximately."""
        if how:
            self._approximate[term] = how | self._approximate.get(
                term, _Approximation.NONE
            )

    def _translate(
        self,
        node: ast.AST,
        local: _Local,
        active: frozenset[str],
        bounded: frozenset[sympy.Expr],
    ) -> sympy.Expr | None:
        others, self._approximates = self._approximates, _Approximation.NONE
        value = self._value(node, local, active, bounded)
        if value is None:
            # It may be a float, of which a cast truncates a sum once and not each term.
            self._approximates |= _Approximation.UNKNOWN
            value = self._unknown(node)
        else:
            if not _fits(self._reach(value)):
                self._approximates |= _Approximation.WIDE
            self._promoted(value)
        self._approximates |= others
        if bounded and _bounded_form(value) in bounded:
            return _bounded(value)
        return value

    def _unknown(self, node: ast.AST, *, nonnegative: bool = False) -> sympy.Symbol:
        """The value of ``node``, which the translation does not know: an integer of its own.

        A loaded value, a name defined more than once or by a call the
        translation does not know, an operation it does not model.  The
        variable ranges over every integer (from zero on when
        ``nonnegative``) and, like any other, differs between the two
        accesses of a pair, so the part of a term it stands for proves
        nothing by itself; the rest of the term still does (the lane's
        columns beside a gathered row, a per-thread offset added to a
        loaded base times the block size).
        """
        key = id(node)
        if key not in self._unknowns_by_node:
            symbol = sympy.Symbol(
                f"_helion_unknown_{len(self.unknowns)}",
                integer=True,
                nonnegative=nonnegative or None,
            )
            self._unknowns_by_node[key] = symbol
            self.unknowns.add(symbol)
            self.ranges[symbol] = None
        return self._unknowns_by_node[key]

    def _nonnegative(self, value: sympy.Expr) -> bool:
        """Whether ``value`` is provably >= 0, whatever the variables of the loops are."""
        value = value.xreplace(self.iteration_values)
        return not self._has_signed(value) and _is_known_nonnegative(value)

    def _has_signed(self, value: sympy.Expr) -> bool:
        """Whether ``value`` reads a loop's variable that is an unknown itself and may be negative."""
        return any(
            symbol in self._variables
            and self._variables[symbol].signed
            and self._variables[symbol].value == symbol
            for symbol in value.free_symbols
        )

    def _value(
        self,
        node: ast.AST,
        local: _Local,
        active: frozenset[str],
        bounded: frozenset[sympy.Expr],
    ) -> sympy.Expr | None:
        """``node`` over the coordinates, loop variables, uniform and unknown values; None when its value is unknown."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                return None
            return sympy.Integer(node.value)
        if isinstance(node, ast.Name):
            return self._name(node.id, local, active, bounded)
        if isinstance(node, ast.IfExp) and self._starts:
            # An index that may count from the end, ``... if k < 0 else k``.  (The rounds
            # without ``starts_differ`` keep the barriers that they have for it.)
            match node.test:
                case ast.Compare(
                    left=index, ops=[ast.Lt()], comparators=[ast.Constant(value=0)]
                ):
                    value = self._translate(index, local, active, bounded)
                    if value is not None and self._nonnegative(value):
                        return self._translate(node.orelse, local, active, bounded)
            return None
        if isinstance(node, ast.UnaryOp):
            operand = self._translate(node.operand, local, active, bounded)
            if operand is None:
                return None
            if isinstance(node.op, ast.USub):
                return sympy.Mul(-1, operand)
            return operand if isinstance(node.op, ast.UAdd) else None
        if isinstance(node, ast.BinOp):
            left = self._translate(node.left, local, active, bounded)
            right = self._translate(node.right, local, active, bounded)
            if left is None or right is None:
                return None
            self._promoted(left, right)
            if isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.RShift)):
                # An unknown whose sign bit is that of its operands.
                signs = [self._nonnegative(left), self._nonnegative(right)]
                either = isinstance(node.op, ast.BitAnd)
                return self._unknown(
                    node, nonnegative=any(signs) if either else all(signs)
                )
            return self._arithmetic(node.op, left, right)
        if isinstance(node, ast.Call):
            return self._call(node, local, active, bounded)
        if isinstance(node, ast.Subscript):
            if (
                isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == _THREAD_INDEX
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, int)
            ):
                axis = node.slice.value
                symbol = thread_symbol(axis)
                self.ranges.setdefault(symbol, self.axis_sizes.get(axis))
                return symbol
            if (
                isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) in _UNIFORM_CALLS
                and isinstance(node.slice, ast.Constant)
            ):
                return uniform_symbol(ast.unparse(node))
            return None
        return None

    def _flat_address(
        self, node: ast.AST, local: _Local, bounded: frozenset[sympy.Expr]
    ) -> sympy.Expr | None:
        """An address at a flat offset from the start of a kernel argument,

            t.iterator + cutlass.Int32(lane_base_0_1)

        with one uniform value for that start.  None for any other address, where the
        kernel's own code sets ``t``, and where the model has a part of the offset
        approximately only (``_Approximation``), which includes every offset that is
        computed from a name with more than one value.  None as well where another name may
        mean the same memory (``renames``): it can start at another element, and of two
        names in one statement the barrier pass keeps the address of one."""
        offsets: list[ast.expr] = []
        while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            offsets.append(node.right)
            node = node.left
        if not (
            offsets
            and isinstance(node, ast.Attribute)
            and node.attr == "iterator"
            and isinstance(node.value, ast.Name)
        ):
            return None
        name = node.value.id
        if (
            name in self._shared_names
            or name in local.definitions
            or name in self.nest
            or name in self.carried
        ):
            return None
        values = cast(
            "list[sympy.Expr]",
            [self._translate(part, local, frozenset(), bounded) for part in offsets],
        )
        if self._approximates:
            return None
        start = uniform_symbol(f"{name}.iterator")
        self._flat_starts.add(start)
        return sympy.Add(start, *values)

    def _arithmetic(
        self, op: ast.AST, left: sympy.Expr, right: sympy.Expr
    ) -> sympy.Expr | None:
        if isinstance(op, ast.Add):
            return sympy.Add(left, right)
        if isinstance(op, ast.Sub):
            return sympy.Add(left, sympy.Mul(-1, right))
        if isinstance(op, ast.Mult):
            return sympy.Mul(left, right)
        if isinstance(op, ast.FloorDiv):
            return self._division(left, right, _divided(ast.FloorDiv, left, right))
        if isinstance(op, ast.Mod):
            modulo = _simplify_divmod_op(ast.Mod, left, right)
            # A multiple of the divisor leaves 0 whatever the signs are.
            if modulo == 0 or (
                right.is_Integer and int(right) > 0 and self._nonnegative(left)
            ):
                return self._division(left, right, modulo)
            remainder = _REMAINDER(sympy.expand(left), sympy.expand(right))
            return self._division(left, right, cast("sympy.Expr", remainder))
        # (``/`` or a shift)
        self._approximates |= _Approximation.VALUE
        return None

    def _division(
        self, left: sympy.Expr, right: sympy.Expr, result: sympy.Expr
    ) -> sympy.Expr:
        """``result``, the model's quotient or remainder of ``left`` by ``right``, the parts
        translated last.  Of a number that wrapped it is another one, also where the model
        has a plain sum for it."""
        self._approximates |= _Approximation.DIVISION
        if _Approximation.WIDE in self._approximates:
            self._approximates |= _Approximation.WRAPS
        if result.func not in (_FLOOR_DIVIDE, _MODULO, _REMAINDER) or result.args != (
            sympy.expand(left),
            sympy.expand(right),
        ):
            self._approximates |= _Approximation.FOLDED
        return result

    def _promoted(self, *operands: sympy.Expr) -> None:
        """Note an operation on ``operands``, the parts translated last: where one is
        unsigned the kernel may take all of them so, and a number below zero for another.
        (A signed type that is wider keeps it, but the translation knows no widths.)"""
        if _Approximation.UNSIGNED in self._approximates and not all(
            (reach := self._reach(operand)) is not None and reach[0] >= 0
            for operand in operands
        ):
            self._approximates |= _Approximation.WIDE

    def _reach(self, term: sympy.Expr) -> tuple[int, int] | None:
        """The least and the largest number that ``term`` can be in any CTA of the launch,
        None where a part of it has no known range.  The guards around an access count for
        nothing."""
        if isinstance(term, sympy.Integer):
            return int(term), int(term)
        if isinstance(term, sympy.Symbol):
            if term in self.iteration_values:
                return self._reach(self.iteration_values[term])
            count = self.grid.get(term, self.ranges.get(term))
            loop = self._variables.get(term)
            if count is None or not (loop is None or loop.plain):
                return None
            return 0, max(count - 1, 0)
        parts = [self._reach(cast("sympy.Expr", part)) for part in term.args]
        if not parts or None in parts:
            return None
        (low, high), *others = cast("list[tuple[int, int]]", parts)
        if term.func in (_FLOOR_DIVIDE, _MODULO, _REMAINDER):
            ((divisor, largest),) = others
            if not 0 < divisor == largest:
                return None
            if term.func is _FLOOR_DIVIDE:
                return low // divisor, high // divisor
            if low >= 0:
                return 0, min(high, divisor - 1)
            return (0 if term.func is _MODULO else 1 - divisor), divisor - 1
        if not (isinstance(term, (sympy.Add, sympy.Mul)) or term.func is _BOUNDED):
            return None
        for least, most in others:
            if isinstance(term, sympy.Add):
                low, high = low + least, high + most
            else:
                ends = (low * least, low * most, high * least, high * most)
                low, high = min(ends), max(ends)
        return low, high

    def _is_exact(self, term: sympy.Expr, differing: frozenset[sympy.Symbol]) -> bool:
        """Whether two such terms are equal in the kernel only where the model has them so.

        No number that a quotient or a remainder is taken of leaves 32 bits, so those are
        the kernel's whatever the types are.  Sums and products of them may wrap, by
        multiples of 2**32: the term stays in 32 bits too, but for the uniform values that
        both accesses add to it."""
        if self._approximate.get(term, _Approximation.NONE) & _INEXACT:
            return False
        own = []
        for part in sympy.Add.make_args(sympy.expand(_sum_of_parts(term))):
            coefficient, rest = cast("sympy.Expr", part).as_coeff_Mul()
            if not (
                coefficient.is_Integer
                and isinstance(rest, sympy.Symbol)
                and rest.name.startswith(_UNIFORM_PREFIX)
                and rest not in self.iteration_values
                and rest not in differing
            ):
                own.append(part)
        return _fits(self._reach(sympy.Add(*own)))

    def _call(
        self,
        node: ast.Call,
        local: _Local,
        active: frozenset[str],
        bounded: frozenset[sympy.Expr],
    ) -> sympy.Expr | None:
        function = ast.unparse(node.func)
        if node.keywords:
            return None
        cast_to = _INTEGER_CAST.match(function)
        if (cast_to or function == "int") and len(node.args) == 1:
            if cast_to and int(cast_to[1]) < 32:
                self._approximates |= _Approximation.VALUE
            value = self._translate(node.args[0], local, active, bounded)
            if function.rpartition(".")[2].startswith("Uint"):
                self._approximates |= _Approximation.UNSIGNED
            else:
                self._approximates &= ~_Approximation.UNSIGNED
            return value
        if function in _OPERATORS:
            op = _OPERATORS[function]()
            operands = [
                self._translate(argument, local, active, bounded)
                for argument in node.args
            ]
            if any(operand is None for operand in operands):
                return None
            if isinstance(op, ast.unaryop) and len(operands) == 1:
                return self._translate(
                    ast.UnaryOp(op=op, operand=node.args[0]), local, active, bounded
                )
            if isinstance(op, ast.operator) and len(operands) == 2:
                left, right = operands
                assert left is not None and right is not None
                self._promoted(left, right)
                if function == "_cute_python_mod":
                    return self._division(left, right, _divided(ast.Mod, left, right))
                return self._arithmetic(op, left, right)
            return None
        if function in _UNIFORM_CALLS:
            return uniform_symbol(ast.unparse(node))
        return None

    def _name(
        self,
        name: str,
        local: _Local,
        active: frozenset[str],
        bounded: frozenset[sympy.Expr],
    ) -> sympy.Expr | None:
        name = self.renames.get(name, name)
        if name in active:
            self._cycles += 1
            return None
        # An address has a loop's variable as the loop leaves it, whatever other
        # statement assigns it (none does in a kernel).  As any number it could lose a
        # barrier to the approximations of the proof (KNOWN_GAPS.md,
        # cute-barrier-proof-takes-operations-approximately), of which this is one.
        if name in self._reassigned:
            self._approximates |= _Approximation.VALUE
        if name in self._several:
            self._approximates |= _Approximation.SEVERAL
        variable = self._variables.get(loop_symbol(name))
        if variable is not None and name not in self._starts:
            return variable.value
        uniform = uniform_symbol(name)
        if uniform in self.iteration_values:
            # The variable of a loop around the body: one value within an
            # iteration, whatever defined the name before the loop.
            if name not in self._starts:
                return uniform
            begin = self._translate(
                *self._starts[name], active | self._reassigned | {name}, frozenset()
            )
            return None if begin is None else sympy.Add(begin, uniform)
        if name in self.carried:
            return None
        if name in self.loaded:
            # A loaded value: an unknown, unless every thread and lane loads
            # the same element before the body runs.
            return self._argument(name) if self.uniform_load(name) else None
        if name in local.definitions:
            definition, scope = local.definitions[name], local
        elif name in self.nest:
            # Read as the definitions reaching the body left it, over their
            # own scope: a name the statement defines again is another
            # value inside it, of which the outer definition knows nothing.
            definition, scope = self.nest[name], self.outside
        elif name in self.constants:
            return self.constants[name]
        else:
            return self._argument(name)
        if definition is None:
            return None
        # Each definition is translated once.  Names that read others twice, which read
        # others twice, would take twice as long with each step.
        key = definition, scope, bounded, active & self._reassigned
        if key not in self._named:
            others, self._approximates = self._approximates, _Approximation.NONE
            cycles = self._cycles
            value = self._translate(definition, scope, active | {name}, bounded)
            how, self._approximates = self._approximates, others
            if cycles != self._cycles:
                # (Where names read each other, a value depends on where one begins.)
                self._approximates |= how
                return value
            self._named[key] = value, how
        value, how = self._named[key]
        self._approximates |= how
        return value

    def _argument(self, name: str) -> sympy.Symbol:
        """The uniform value of ``name``.  No name carries a type here: it may be a
        float, of which a cast truncates a sum once and not each term."""
        self._approximates |= _Approximation.VALUE
        return uniform_symbol(name)

    def uniform_load(self, name: str) -> bool:
        """Whether ``name`` is defined around the body by a load every thread and lane reads alike.

        The definition is one of the definitions around the body, not one
        of the body's own nor one the body redefines: a plain load, masked
        or not (``loads``), of a kernel argument (a name nothing in view
        defines: not a tensor made in view, whose elements some thread
        fills, nor a thread's register array, each thread's own) that no
        statement in view writes (``written``), whose index terms, mask and
        fill are over uniform values and constants alone (no thread
        coordinate, no lane variable, no loaded value but another such
        load's).  Every thread then loads the same element before the body
        runs (a segment's start by the block's index), and the value is one
        uniform integer for the body: ``uniform_symbol(name)`` in the
        terms, rather than an unknown differing between the two accesses of
        a pair.
        """
        if name not in self._uniform:
            # Fail closed while deciding: a load indexed by itself is none.
            self._uniform[name] = False
            load = self.loads.get(name)
            local = None if load is None else self.locals.get(id(load.statement))
            if (
                load is not None
                and local is not None
                and self.nest.get(name) is load.value
                and name not in self.body_defined
                and load.tensor not in self.nest
                and load.tensor not in self.written
            ):
                # (What is approximate in the index is not so in the element: that is an
                # unknown, or the one of ``_argument``.)
                approximates = self._approximates
                self._uniform[name] = all(
                    self._uniform_value(node, local, frozenset({name}))
                    for node in (*load.terms, *load.guards)
                )
                self._approximates = approximates
        return self._uniform[name]

    def _uniform_value(
        self, node: ast.AST, local: _Local, active: frozenset[str]
    ) -> bool:
        """Whether ``node``, a term or a condition, is over uniform values and constants alone."""
        if isinstance(node, ast.BoolOp):
            return all(
                self._uniform_value(value, local, active) for value in node.values
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return self._uniform_value(node.operand, local, active)
        if isinstance(node, ast.Compare):
            return all(
                self._uniform_value(operand, local, active)
                for operand in (node.left, *node.comparators)
            )
        value = self._value(node, local, active, frozenset())
        return value is not None and all(
            isinstance(symbol, sympy.Symbol) and symbol.name.startswith(_UNIFORM_PREFIX)
            for symbol in value.free_symbols
        )

    def packet(self, term: sympy.Expr | None, variable: str) -> sympy.Expr | None:
        """``term``, the address of a packet's first element along its dimension, moved along its elements.

        The packet holds one element per iteration of the V-loop
        ``variable``, so the term of any of them is the first's plus the
        loop's variable: the variable of a loop of the body, or of a loop
        around it (a looped reduction's V-loop, whose lane hoists and
        flushes the packets), one value per instance of the access.  None
        when ``term`` is unknown or the V-loop is no variable of the proof
        (a packet of unknown extent).
        """
        if term is None:
            return None
        symbol = loop_symbol(variable)
        if symbol not in self.ranges:
            symbol = uniform_symbol(self.renames.get(variable, variable))
            if symbol not in self.iteration_values:
                return None
        return self.moved(term, symbol)

    def moved(self, term: sympy.Expr, by: sympy.Symbol) -> sympy.Expr:
        """``term + by``, as approximate as ``term`` (``_plain_sum``)."""
        result = sympy.Add(term, by)
        self._approximates_too(result, self._approximate.get(term, _Approximation.NONE))
        return result

    # -- bounds ----------------------------------------------------------------

    def bounds(
        self,
        statement: ast.AST,
        around: Iterable[str],
        inside: Iterable[str] = (),
    ) -> dict[sympy.Expr, Bound]:
        """The quantities the branch conditions ``around`` ``statement`` and ``inside`` it bound, with their bounds.

        A thread coordinate compared with a literal (``tid < c``, the
        leader's ``tid == 0``), by its symbol; an index compared with a
        literal (a tile mask's ``indices < end``, with the end a literal)
        whose value is a sum the proof knows to be nonnegative, by the
        quantity ``_BOUNDED(value)`` that ``translate`` keeps whole for an
        access under the conjunct: the padded elements past the tile's end
        do not count for the access (``n * row + column`` with ``column =
        64 * iteration + thread < n`` is one row's), while the parts of a
        quantity forced equal are forced equal in turn (``_prove``).  An
        index compared with a uniform value (the end a kernel argument: a
        dynamic shape's size), by the same quantity with that value for
        its bound: the terms keep the index as the sum of its parts
        (``whole_quantities``), and the argument takes the value as a
        radix (``_forced_equal``).

        Where the variable of a loop or a remainder in such an index, or a
        remainder in its end, may be negative, the conjunct does not hold it in a
        range: the quantity has the bound ``math.inf`` where the end is a literal
        with Python's ``%``, and a uniform value bounds none.  A quantity is
        named by the form it has with Python's ``%`` (``_bounded_form``).

        A conjunct ``around`` the statement (of a branch enclosing it) is
        read before the statement runs, over the definitions reaching the
        body: a name the statement defines for itself (a device loop's
        per-iteration index) is another value there, of which the conjunct
        says nothing.  A conjunct ``inside`` it (of a branch around one of
        its own statements) reads the statement's own definitions, and a
        name among them the statement does not define as the definitions
        reaching the body left it, over their own scope: a mask the nest
        defines over an index the statement redefines bounds the outer
        index, not the statement's.

        The kernel may compare other numbers than the model has (``Uint8(e) < 4``).  Where
        it cannot, the quantity ``_EXACTLY(q)`` has the bound of ``q`` as well.
        """
        local = self.locals[id(statement)]
        result: dict[sympy.Expr, Bound] = {}
        for conjuncts, scope in ((around, self.outside), (inside, local)):
            for conjunct in conjuncts:
                expression = ast.parse(conjunct, mode="eval").body
                for symbol, bound in self._bounds(
                    expression, scope, frozenset()
                ).items():
                    result[symbol] = _tighter(result.get(symbol, bound), bound)
        return result

    def _bounds(
        self, node: ast.expr, local: _Local, active: frozenset[str]
    ) -> dict[sympy.Expr, Bound]:
        if isinstance(node, ast.Name):
            name = self.renames.get(node.id, node.id)
            if name in active:
                return {}
            # A name the statement does not define is read as the
            # definitions reaching the body left it, over their own scope:
            # a mask ``indices < n`` defined around a loop that redefines
            # ``indices`` bounds the outer value, not the loop's.
            if name in local.definitions:
                definition, scope = local.definitions[name], local
            else:
                definition, scope = self.nest.get(name), self.outside
            if definition is None:
                return {}
            found = self._bounds(definition, scope, active | {name})
            if name in self._several:
                # The statement may read another test than this one.
                found = {q: b for q, b in found.items() if q.func is not _EXACTLY}
            return found
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            result: dict[sympy.Expr, Bound] = {}
            for value in node.values:
                for symbol, bound in self._bounds(value, local, active).items():
                    result[symbol] = _tighter(result.get(symbol, bound), bound)
            return result
        if not (isinstance(node, ast.Compare) and len(node.ops) == 1):
            return {}
        self._approximates = _Approximation.NONE
        left = self._translate(node.left, local, active, frozenset())
        right = self._translate(node.comparators[0], local, active, frozenset())
        if left is None or right is None:
            return {}
        bounds = self._compared(node.ops[0], left, right)
        self._promoted(left, right)
        if not self._approximates & (
            _INEXACT | _Approximation.WIDE | _Approximation.SEVERAL
        ):
            bounds |= {
                cast("sympy.Expr", _EXACTLY(quantity)): bound
                for quantity, bound in bounds.items()
            }
        return bounds

    def _compared(
        self, op: ast.cmpop, left: sympy.Expr, right: sympy.Expr
    ) -> dict[sympy.Expr, Bound]:
        """The quantities that ``left op right`` bounds (``bounds``)."""
        end = _as_modulo(right)
        if _as_modulo(left).is_Integer and not end.is_Integer:
            # ``c > t`` is ``t < c``.
            left, right, end = right, left, _as_modulo(left)
            if isinstance(op, ast.Gt):
                op = ast.Lt()
            elif isinstance(op, ast.GtE):
                op = ast.LtE()
            elif isinstance(op, (ast.Lt, ast.LtE)):
                return {}
        radix: sympy.Symbol | None = None
        if not end.is_Integer:
            # A uniform value for the end (a kernel argument: a dynamic
            # shape's size, a segment's end every thread loads alike)
            # bounds an index below it; a coordinate is left to its axis.
            if (
                not isinstance(right, sympy.Symbol)
                or not right.name.startswith(_UNIFORM_PREFIX)
                or not isinstance(op, ast.Lt)
            ):
                return {}
            radix = right
        elif (
            isinstance(left, sympy.Symbol)
            and left in self.ranges
            and left.name.startswith("_helion_thread_")
        ):
            if end != right:
                return {}
            if isinstance(op, ast.Lt):
                bound = int(right)
            elif isinstance(op, ast.LtE):
                bound = int(right) + 1
            elif isinstance(op, ast.Eq) and int(right) == 0:
                # The leader's coordinate: one value, the range's first.  A
                # coordinate equal to another value is not the range
                # ``[0, 1)`` (two accesses under ``tid == 3`` and ``tid ==
                # 0`` would pass as one thread's), so it is left to the
                # launch axis.
                bound = 1
            else:
                return {}
            return {left: bound} if bound >= 1 else {}
        # The bound holds the index if neither an iteration that stands for a loop's
        # variable nor a remainder in it is negative.
        modulo = _as_modulo(left)
        replaced = modulo.xreplace(self.iteration_values)
        expanded = sympy.expand(replaced)
        termwise = _is_known_nonnegative(expanded)
        nonnegative = (
            replaced.is_nonnegative is True  # pyrefly: ignore[missing-attribute]
            or termwise
        )
        if (
            isinstance(modulo, sympy.Symbol)
            or modulo.is_Integer
            or modulo.free_symbols & self.unknowns
            or not nonnegative
        ):
            # A lone variable is bounded by its range; a value the proof
            # does not know, or one it cannot tell from a negative (a
            # uniform offset among its parts), is left to the parts.
            return {}
        # A remainder of open sign in the end says as little.
        signed = end != right or modulo != left or self._has_signed(replaced)
        if radix is not None:
            return {} if signed else {_bounded(left): radix}
        if isinstance(op, ast.Lt):
            bound = int(end)
        elif isinstance(op, ast.LtE):
            bound = int(end) + 1
        else:
            return {}
        if bound < 1:
            return {}
        if signed:
            # Its parts count where they are a plain sum alone (``_plain_sum``): the
            # model takes others for what they are on most addresses only
            # (KNOWN_GAPS.md, cute-barrier-proof-takes-operations-approximately).
            return {_bounded(modulo): math.inf}
        out: dict[sympy.Expr, Bound] = {_bounded(left): bound}
        # Only tighten individual thread bounds when EVERY expanded term is
        # provably non-negative (e.g. ``32 * (bid // 512) + tid < 8``), never
        # when non-negativity came only from an even square such as
        # ``(ty - tx + 1)**2 < 1`` whose expansion contains negative terms.
        if termwise:
            for term in sympy.Add.make_args(expanded):
                coeff, rest = cast("sympy.Expr", term).as_coeff_Mul()
                if (
                    coeff.is_Integer
                    and int(coeff) > 0
                    and isinstance(rest, sympy.Symbol)
                    and rest in self.ranges
                    and rest.name.startswith("_helion_thread_")
                ):
                    t_bound = (bound - 1) // int(coeff) + 1
                    out[rest] = _tighter(out.get(rest, t_bound), t_bound)
        return out

    def pair_ranges(
        self, first: Mapping[sympy.Expr, Bound], second: Mapping[sympy.Expr, Bound]
    ) -> dict[sympy.Expr, Bound | None]:
        """The variables' ranges for a pair of accesses bounded by ``first`` and ``second``.

        A coordinate both accesses bound (a branch condition enclosing each)
        ranges over the wider of the two bounds; one bound on one side only
        ranges over the launch axis.  A bounded index both accesses run
        under ranges over the wider bound too, which is none (``math.inf``) if
        the index may be negative on either side; one bounded on one side only
        is left out, and the proof takes it as the sum of its parts.  An
        index both accesses bound by one uniform value keeps that value
        for its bound (the argument's radix); bounded by a literal on one
        side and a uniform value on the other, or by two uniform values,
        it is left out.
        """
        ranges = cast("dict[sympy.Expr, Bound | None]", dict(self.ranges))
        for symbol, bound in first.items():
            if symbol not in second:
                continue
            other = second[symbol]
            if isinstance(bound, int) and isinstance(other, int):
                size = ranges.get(symbol)
                widest = max(bound, other)
                ranges[symbol] = min(size, widest) if isinstance(size, int) else widest
            elif bound == other:
                ranges[symbol] = bound
            elif math.inf in (bound, other):
                ranges[symbol] = math.inf
        return ranges

    # -- proofs ----------------------------------------------------------------

    def with_one_thread(self, axes: Collection[int]) -> AddressMaps:
        """These maps, in a launch with one thread along each of ``axes``."""
        if not axes:
            return self
        result = copy.copy(self)
        result._proofs = {}
        result._named = {}
        result.axis_sizes = {**self.axis_sizes, **dict.fromkeys(axes, 1)}
        result.ranges = {**self.ranges, **{thread_symbol(axis): 1 for axis in axes}}
        return result

    def same_thread(
        self,
        first: Sequence[sympy.Expr | None],
        second: Sequence[sympy.Expr | None],
        *,
        ranges: Mapping[sympy.Expr, Bound | None],
        varying: Iterable[str] = (),
        exact: bool = True,
    ) -> frozenset[sympy.Symbol]:
        """The variables the equations ``first[d] == second[d]`` force equal for the two accesses.

        ``first`` and ``second`` are the terms of one access each, per
        dimension (None for a term left out); ``varying`` names the
        uniform values that differ between the two accesses (a device loop's
        variable between two of its iterations: ``start + step * iteration``
        when the loop is among the outer loops, else an unknown other
        value).  A coordinate among the result can only be the same thread's
        in both accesses; a loop variable among it the same iteration's.  Two
        accesses whose elements the terms model exactly (``exact``: one
        element each, or a packet's along its V-loop's variable) never meet
        when their terms can never be equal, and every variable is returned;
        an access standing in for more elements than its terms name decides
        nothing when the equations are unsolvable.
        """
        return self.same_threads(
            [first], [second], ranges=ranges, varying=varying, exact=exact
        )

    def same_threads(
        self,
        firsts: Sequence[Sequence[sympy.Expr | None]],
        seconds: Sequence[Sequence[sympy.Expr | None]],
        *,
        ranges: Mapping[sympy.Expr, Bound | None],
        varying: Iterable[str] = (),
        exact: bool = True,
    ) -> frozenset[sympy.Symbol]:
        """The variables that every pair of accesses, one of ``firsts`` and one of
        ``seconds``, forces equal (``same_thread``).

        The digits of an index (``_prove``) count where they prove all that the other
        steps do, for all of the pairs, and then alone.  Those take some numbers for
        others (KNOWN_GAPS.md, cute-barrier-proof-takes-operations-approximately), and
        the digits must not complete what they conclude: the threads of another axis, or
        another pair whose barrier was the one that the digits make needless.  Nor must
        an index without its bound, where that is not exact: what the digits prove has to
        hold with all bounds and with the exact ones alone.  Two flat addresses
        (``_flat_address``) are compared with the exact bounds alone.  (Of a flat address and
        another one nothing is proven: the start of the first has no other side.)"""
        differing = frozenset(uniform_symbol(name) for name in varying)
        exactly = self._exact_ranges(ranges)
        if any(map(self._is_flat, firsts)):
            ranges = exactly
        else:
            ranges = {q: b for q, b in ranges.items() if q.func is not _EXACTLY}

        def forced(digits: bool) -> frozenset[sympy.Symbol]:
            result: frozenset[sympy.Symbol] | None = None
            for first, second in itertools.product(firsts, seconds):
                equal = self._proof(first, second, ranges, differing, exact, digits)
                if digits and equal and exactly != ranges:
                    equal &= self._proof(
                        first, second, exactly, differing, exact, digits
                    )
                result = equal if result is None else result & equal
                if not result:
                    break
            return result or frozenset()

        proven = forced(digits=False)
        if any(
            term is not None and term.has(_FLOOR_DIVIDE, _MODULO, _REMAINDER)
            for first in firsts
            for term in first
        ):
            by_digits = forced(digits=True)
            if proven - self.unknowns <= by_digits:
                return by_digits
        return proven

    def _is_flat(self, access: Sequence[sympy.Expr | None]) -> bool:
        """Whether ``access`` has a flat address (``_flat_address``)."""
        return any(
            term is not None and not self._flat_starts.isdisjoint(term.free_symbols)
            for term in access
        )

    def _exact_ranges(
        self, ranges: Mapping[sympy.Expr, Bound | None]
    ) -> dict[sympy.Expr, Bound | None]:
        """The bounds among ``ranges`` that hold on every address, as the model has
        others for a part of them only: ``tid < 4`` for a guard ``Uint8(tid) < 4``, which
        thread 256 passes as well."""
        exactly = self.pair_ranges({}, {})
        for quantity, bound in ranges.items():
            if quantity.func is _EXACTLY:
                (of,) = cast("tuple[sympy.Expr]", quantity.args)
                size = exactly.get(of)
                if isinstance(size, int) and isinstance(bound, int):
                    bound = min(size, bound)
                exactly[of] = bound
        return exactly

    def _proof(
        self,
        first: Sequence[sympy.Expr | None],
        second: Sequence[sympy.Expr | None],
        ranges: Mapping[sympy.Expr, Bound | None],
        differing: frozenset[sympy.Symbol],
        exact: bool,
        digits: bool,
    ) -> frozenset[sympy.Symbol]:
        """``_prove``, once for the same terms."""
        key = (
            tuple(first),
            tuple(second),
            tuple(sorted(ranges.items(), key=str)),
            differing,
            exact,
            digits,
            # The translation of another access may find the same term approximate.
            tuple(
                self._approximate.get(term)
                for term in (*first, *second)
                if term is not None
            ),
        )
        if key not in self._proofs:
            self._proofs[key] = self._prove(
                first, second, ranges, differing, exact, digits
            )
        return self._proofs[key]

    def apart_in_later_iterations(
        self,
        first: Sequence[sympy.Expr | None],
        second: Sequence[sympy.Expr | None],
        *,
        loops: Iterable[str],
        ranges: Mapping[sympy.Expr, Bound | None],
        varying: Iterable[str] = (),
    ) -> bool:
        """Whether the access ``second``, run at least one iteration of the
        loops ``loops`` after ``first``, never reaches an element of it.

        Each access has its own variables (thread coordinates, iterations,
        unknowns) and its own values of ``varying``, as in ``same_thread``;
        the iterations of ``loops`` are the first access's plus the number
        of steps between the two, at least one.  Along some dimension the
        second term minus the first must be affine with integer
        coefficients in the steps and in variables of known ranges, and the
        steps' coefficient must keep it on one side of zero: the store of
        ``x[t, :n]`` and the load of ``x[t, 64:]`` in a later chunk of a
        looped reduction, which reads past every element the earlier chunk
        stored.  A bounded index counts as the sum of its parts.  False
        whenever this cannot be shown.
        """
        moved = {iteration_symbol(name) for name in loops}
        if len(first) != len(second) or not all(
            symbol in self._variables and self._variables[symbol].grows
            for symbol in moved
        ):
            return False
        if self._is_flat(first):
            ranges = self._exact_ranges(ranges)
        later = sympy.Symbol("_helion_later_iterations", integer=True, positive=True)
        # The second access's values: the loops' variables as their
        # iterations, a varying value they do not model as another value.
        values = {
            **{
                symbol: _other_side(symbol)
                for symbol in map(uniform_symbol, varying)
                if symbol not in self.iteration_values
            },
            **self.iteration_values,
        }
        substitution: dict[sympy.Expr, sympy.Expr] = {
            symbol: cast("sympy.Expr", sympy.Add(symbol, later))
            if symbol in moved
            else _other_side(symbol)
            for symbol in {*self.ranges, *ranges}
            if isinstance(symbol, sympy.Symbol)
        }
        extents: dict[sympy.Expr, int] = {
            symbol: bound
            for symbol, bound in ranges.items()
            if isinstance(symbol, sympy.Symbol) and isinstance(bound, int)
        }
        extents.update(
            {
                substitution[symbol]: bound
                for symbol, bound in list(extents.items())
                if symbol not in moved
            }
        )

        def apart(a: sympy.Expr, b: sympy.Expr) -> bool:
            mine = _sum_of_parts(a).xreplace(self.iteration_values)
            theirs = _sum_of_parts(b).xreplace(values).xreplace(substitution)
            difference = sympy.expand(sympy.Add(theirs, sympy.Mul(-1, mine)))
            terms = difference.as_coefficients_dict()
            if not all(
                coefficient.is_Integer
                and (term == 1 or term == later or term in extents)
                for term, coefficient in terms.items()
            ):
                return False
            step = int(terms.get(later, 0))
            low = high = int(terms.get(sympy.Integer(1), 0))
            for term, coefficient in terms.items():
                if term in extents:
                    reach = int(coefficient) * (extents[term] - 1)
                    low, high = low + min(reach, 0), high + max(reach, 0)
            # ``step`` once per later iteration, of which there is at least one.
            if step > 0:
                return step + low >= 1
            if step < 0:
                return step + high <= -1
            return low >= 1 or high <= -1

        return any(
            a is not None and b is not None and apart(a, b)
            for a, b in zip(first, second, strict=True)
        )

    def _plain_sum(
        self,
        term: sympy.Expr,
        modelled: Mapping[sympy.Symbol, sympy.Expr],
        differing: frozenset[sympy.Symbol],
    ) -> sympy.Expr | None:
        """``term`` as a sum of thread coordinates and iterations of known ranges, of
        uniform values that both accesses share and of a constant, with every bounded
        index as the sum of its parts.

        None for any other term.  The model takes some parts for what they are on most
        addresses only (``_approximate``): a cast to 8 or 16 bits, a quotient, a
        remainder, a sum with a name that may be a float (KNOWN_GAPS.md,
        cute-barrier-proof-takes-operations-approximately).  Where a bound holds an
        index that has little effect, but the parts have no bound.  A cast of an integer
        to 32 or 64 bits moves it by multiples of 2**32.  So it does not matter to two
        sums whose parts, without the uniform values, stay in 32 bits."""
        if self._approximate.get(term, _Approximation.NONE) & (
            _Approximation.DIVISION | _Approximation.VALUE
        ):
            return None
        parts = sympy.expand(_sum_of_parts(term).xreplace(modelled))
        low = high = 0
        for part, coefficient in parts.as_coefficients_dict().items():
            if not coefficient.is_Integer:
                return None
            if part == 1:
                low, high = low + int(coefficient), high + int(coefficient)
                continue
            extent, loop = self.ranges.get(part), self._variables.get(part)
            if extent is not None and (loop is None or loop.plain):
                reach = int(coefficient) * (extent - 1)
                low, high = low + min(reach, 0), high + max(reach, 0)
            elif not (
                isinstance(part, sympy.Symbol)
                and part.name.startswith(_UNIFORM_PREFIX)
                and part not in differing
            ):
                return None
        return parts if low >= -(2**31) and high < 2**31 else None

    def _prove(
        self,
        first: Sequence[sympy.Expr | None],
        second: Sequence[sympy.Expr | None],
        ranges: Mapping[sympy.Expr, Bound | None],
        differing: frozenset[sympy.Symbol],
        exact: bool,
        digits: bool,
    ) -> frozenset[sympy.Symbol]:
        """The proof of ``same_thread``.

        With ``digits`` the quotients and remainders of a number give the number, and its
        parts tell the threads apart: ``e // 286`` and ``e % 286`` name one ``e``.  That
        takes exact numbers: the terms are left out that are not (``_is_exact``).  Nothing
        is proven where the model has any term of the two accesses in another form, or with
        a part of another value."""
        variables = set(self.ranges)
        modelled = {
            symbol: self.iteration_values[symbol]
            for symbol in differing
            if symbol in self.iteration_values
        }
        substitution = {
            symbol: _other_side(symbol)
            for symbol in variables | (differing - set(modelled))
        }
        # A bounded index (``bounds``) is one quantity of the argument when
        # both accesses run under its bound (``pair_ranges``) and both
        # terms name it (a packet's term is its base's plus the V-loop's
        # variable: the index's parts), else the sum of its parts.
        # An index is under the bound of its form (``_bounded_form``), and has no
        # range where that is another expression: a remainder in it may be negative.
        sides = [
            {
                atom: _bounded_form(atom.args[0])
                for term in side
                if term is not None
                for atom in term.atoms(_BOUNDED)
            }
            for side in (first, second)
        ]
        quantities = sides[0] | sides[1]
        shared = set(sides[0].values()) & set(sides[1].values())
        unwrap = {
            atom: atom.args[0]
            for atom, form in quantities.items()
            if ranges.get(form) is None or form not in shared
        }
        # An index bounded by a uniform value is never among the terms'
        # quantities: the symbolic radix step matches its value against
        # the terms as modelled (``_forced_equal``).
        ranges = {
            **{
                (
                    quantity.xreplace(modelled)
                    if isinstance(bound, sympy.Symbol)
                    else quantity
                ): bound
                for quantity, bound in ranges.items()
            },
            **{
                atom.xreplace(modelled): ranges[form] if atom == form else math.inf
                for atom, form in quantities.items()
                if atom not in unwrap
            },
        }
        pairs = [
            (a, b)
            for a, b in zip(first, second, strict=True)
            if a is not None and b is not None
        ]
        unwrapped = [
            (
                a.xreplace(unwrap).xreplace(modelled),
                b.xreplace(unwrap).xreplace(modelled),
            )
            for a, b in pairs
        ]
        # (a term of the first access, the same term of the second, the
        # modulus the equation holds under; zero for equality).
        equations: list[_Equation] = [
            (_simplify_divmod(a), _simplify_divmod(b), 0) for a, b in unwrapped
        ]
        if digits:
            # (an index that is no quantity here may fold as well)
            if any(
                self._approximate.get(term, _Approximation.NONE)
                & (_Approximation.FOLDED | _Approximation.VALUE)
                for term in (*first, *second)
                if term is not None
            ) or any(
                (a, b) != equation[:2]
                for (a, b), equation in zip(unwrapped, equations, strict=True)
            ):
                return frozenset()
            exact_terms = [
                self._is_exact(a, differing) and self._is_exact(b, differing)
                for a, b in pairs
            ]
            equations = list(itertools.compress(equations, exact_terms))
            pairs = list(itertools.compress(pairs, exact_terms))
        known = set(equations)
        proven: set[sympy.Symbol] = set()
        unbounded = self.pair_ranges({}, {})

        def equal_by_parts(a: sympy.Expr, b: sympy.Expr) -> bool:
            """Whether ``a == b`` has a solution with each bounded index as its parts, in
            which their radices (a vector's lane, the threads, the lanes, the chunk)
            count.  What it forces equal is proven."""
            if not (a.has(_BOUNDED) or b.has(_BOUNDED)):
                return True
            mine = self._plain_sum(a, modelled, differing)
            theirs = self._plain_sum(b, modelled, differing)
            if mine is None or theirs is None:
                return True
            outcome = self._forced_equal(
                mine, theirs, substitution, unbounded, variables, 0
            )
            if outcome is None:
                return False
            proven.update(outcome[0])
            return True

        for a, b in pairs:
            if not equal_by_parts(a, b) and exact:
                return frozenset(variables)
        while equations:
            a, b, modulus = equations.pop()
            derived: list[_Equation] = []
            if a.func is _BOUNDED and b.func is _BOUNDED:
                # Two bounded indices equal: their values are.
                derived.append(
                    (
                        cast("sympy.Expr", a.args[0]),
                        cast("sympy.Expr", b.args[0]),
                        modulus,
                    )
                )
            if (
                a.func in (_FLOOR_DIVIDE, _MODULO, _REMAINDER)
                and b.func is a.func
                and a.args[1] == b.args[1]
                and not a.args[1].free_symbols & set(substitution)
            ):
                dividend = cast("sympy.Expr", a.args[0])
                other_dividend = cast("sympy.Expr", b.args[0])
                divisor = cast("sympy.Expr", a.args[1])
                # ``p % m == q % m`` and ``p // m == q // m`` together give
                # ``p == q``.
                partner = _MODULO if a.func is _FLOOR_DIVIDE else _FLOOR_DIVIDE
                if (
                    modulus == 0
                    and (
                        partner(dividend, divisor),
                        partner(other_dividend, divisor),
                        0,
                    )
                    in known
                ):
                    derived.append((dividend, other_dividend, 0))
                    # The next round takes a bounded index in it as one quantity.
                    if (
                        digits
                        and not equal_by_parts(dividend, other_dividend)
                        and exact
                    ):
                        return frozenset(variables)
                # ``(x % m) // d == (y % m) // d`` and ``x % d == y % d``
                # (when ``d | m``) together give ``x % m == y % m``.
                if (
                    modulus == 0 and divisor.is_Integer and int(divisor) > 0  # pyrefly: ignore[bad-argument-type]
                ):
                    if (
                        a.func is _FLOOR_DIVIDE
                        and dividend.func is _MODULO
                        and other_dividend.func is _MODULO
                        and dividend.args[1] == other_dividend.args[1]
                        and dividend.args[1].is_Integer
                        and int(dividend.args[1]) % int(divisor) == 0  # pyrefly: ignore[bad-argument-type]
                        and (
                            _MODULO(dividend.args[0], divisor),
                            _MODULO(other_dividend.args[0], divisor),
                            0,
                        )
                        in known
                    ):
                        derived.append((dividend, other_dividend, 0))
                    elif a.func is _MODULO:
                        for ka, kb, kmod in known:
                            if (
                                kmod == 0
                                and ka.func is _FLOOR_DIVIDE
                                and kb.func is _FLOOR_DIVIDE
                                and ka.args[1] == divisor
                                and kb.args[1] == divisor
                                and ka.args[0].func is _MODULO
                                and kb.args[0].func is _MODULO
                                and ka.args[0].args[0] == dividend
                                and kb.args[0].args[0] == other_dividend
                                and ka.args[0].args[1] == kb.args[0].args[1]
                                and ka.args[0].args[1].is_Integer
                                and int(ka.args[0].args[1]) % int(divisor) == 0  # pyrefly: ignore[bad-argument-type]
                            ):
                                derived.append(
                                    (
                                        cast("sympy.Expr", ka.args[0]),
                                        cast("sympy.Expr", kb.args[0]),
                                        0,
                                    )
                                )
                # ``p // d % m == q // d % m`` and ``p // (d * m) == q // (d * m)``
                # together give ``p // d == q // d``: the middle one of three indices
                # that a flat offset gives, ``p // 35``, ``p // 7 % 5``, ``p % 7``.
                if modulus == 0 and digits:
                    for ka, kb, kmod in known:
                        whole, digit = (
                            ((a, b), (ka, kb))
                            if a.func is _FLOOR_DIVIDE
                            else ((ka, kb), (a, b))
                        )
                        if (
                            kmod == 0
                            and _is_digit_of(*digit, *whole)
                            and all(
                                self._plain_sum(
                                    cast("sympy.Expr", term.args[0]),
                                    modelled,
                                    differing,
                                )
                                is not None
                                for term in whole
                            )
                        ):
                            derived.append(
                                (
                                    cast("sympy.Expr", digit[0].args[0]),
                                    cast("sympy.Expr", digit[1].args[0]),
                                    0,
                                )
                            )
                # ``p % m == q % m`` alone gives ``p == q (mod m)``.
                if (
                    modulus == 0
                    and a.func in (_MODULO, _REMAINDER)
                    and divisor.is_Integer
                    and int(divisor) > 0
                ):
                    derived.append((dividend, other_dividend, int(divisor)))
            outcome = self._forced_equal(a, b, substitution, ranges, variables, modulus)
            if outcome is None:
                # The two terms are never equal: the accesses never meet,
                # when the terms model all of their elements.
                if exact:
                    return frozenset(variables)
                continue
            equal, atoms = outcome
            proven |= equal
            derived.extend((atom, atom, 0) for atom in atoms)
            for equation in derived:
                if equation not in known:
                    known.add(equation)
                    equations.append(equation)
        return frozenset(proven)

    @staticmethod
    def _floor_divide_bound(
        dividend: sympy.Expr,
        divisor: int,
        ranges: Mapping[sympy.Expr, Bound | None],
    ) -> int | None:
        """Upper bound ``max(dividend) // divisor + 1`` when ``dividend`` is a
        non-negative integer linear combination of bounded quantities; None
        otherwise."""
        max_val = 0
        for term in sympy.Add.make_args(sympy.expand(dividend)):
            coeff, rest = cast("sympy.Expr", term).as_coeff_Mul()
            if not coeff.is_Integer:
                return None
            c = int(coeff)
            if rest == 1:
                if c < 0:
                    return None
                max_val += c
                continue
            if c < 0:
                return None
            sub_bound = (
                ranges.get(rest)
                if isinstance(rest, sympy.Symbol) or rest.func is _BOUNDED
                else None
            )
            if not isinstance(sub_bound, int):
                sub_bound = None
            if (
                sub_bound is None
                and rest.func is _MODULO
                and rest.args[1].is_Integer
                and int(rest.args[1]) > 0  # pyrefly: ignore [bad-argument-type]
            ):
                sub_bound = int(rest.args[1])  # pyrefly: ignore [bad-argument-type]
            if sub_bound is None or sub_bound <= 0:
                return None
            max_val += c * (sub_bound - 1)
        return max_val // divisor + 1

    def _forced_equal(
        self,
        first: sympy.Expr,
        second: sympy.Expr,
        substitution: Mapping[sympy.Symbol, sympy.Symbol],
        ranges: Mapping[sympy.Expr, Bound | None],
        variables: set[sympy.Symbol],
        modulus: int,
    ) -> tuple[set[sympy.Symbol], list[sympy.Expr]] | None:
        """What ``first == second`` (modulo ``modulus`` when nonzero) forces equal between the two accesses.

        The variables forced equal, and the other quantities of both sides
        (a ``p % m`` of a swizzled address, a bounded index) forced equal,
        for the caller to take further; None when the equation has no
        solution (the two accesses never meet).  The mixed-radix argument:
        the difference of the two sides is a sum of terms ``c_i * y_i``
        over bounded integer quantities (a variable's difference between
        the accesses, a variable, a ``p % m`` or a bounded index of one
        access, the constant), which in the order of their coefficients
        fall into groups summing to zero: a group closes when its sum lies
        strictly between the negated and the positive gcd of the later
        coefficients and the modulus, and inside a closed group a term is
        zero when the sum of the terms before it is smaller than its
        coefficient.

        A uniform value among the factors of some terms (a dynamic shape's
        size multiplying the row) is a radix of its own when the rest of
        the difference is the difference of one index the conjuncts
        around both accesses bound by that value (``bounds``,
        ``_symbolic_radix``): ``R * quotient == q' - q`` with ``0 <= q,
        q' < R`` forces the quotient to zero and the indices equal,
        whatever value ``R`` has, and the quotient is an equation of its
        own.
        """
        difference = sympy.expand(
            sympy.Add(first, sympy.Mul(-1, second.xreplace(substitution)))
        )
        if not modulus:
            split = self._symbolic_radix(difference, substitution, ranges)
            if split is not None:
                quotient, quantity = split
                outcome = self._forced_equal(
                    quotient, sympy.Integer(0), substitution, ranges, variables, 0
                )
                if outcome is None:
                    return None
                equal, atoms = outcome
                if quantity is not None:
                    atoms.append(quantity)
                return equal, atoms
        coefficients: dict[sympy.Expr, int] = {}
        constant = 0
        for term in sympy.Add.make_args(difference):
            coefficient, rest = cast("sympy.Expr", term).as_coeff_Mul()
            if not coefficient.is_Integer:
                # A symbolic coefficient (a block size times a variable).
                return set(), []
            if rest == 1:
                constant += int(coefficient)
                continue
            coefficients[rest] = coefficients.get(rest, 0) + int(coefficient)
        if modulus:
            constant %= modulus
        marked = set(substitution) | set(substitution.values())
        unmarked = {other: symbol for symbol, other in substitution.items()}
        # (signed coefficient, the quantity's low and high, the quantity as
        # the first access has it; None for the constant)
        terms: list[tuple[int, float, float, sympy.Expr | None]] = []
        both_sides: set[sympy.Expr] = set()
        seen: set[sympy.Expr] = set()
        for atom, coefficient in coefficients.items():
            if coefficient == 0 or atom in seen:
                continue
            modulo = _as_modulo(atom)
            if not (modulo.is_Integer or modulo.free_symbols & marked):
                # A uniform value left over: the two accesses read
                # different ones.
                return set(), []
            plain = atom.xreplace(unmarked)
            other = plain.xreplace(substitution)
            seen |= {plain, other}
            here = coefficients.get(plain, 0)
            there = coefficients.get(other, 0)
            bound = (
                ranges.get(plain)
                if isinstance(plain, sympy.Symbol) or plain.func is _BOUNDED
                else None
            )
            if not isinstance(bound, int):
                # A bound by a uniform value is no range for the integer
                # argument (the symbolic radix step's business).
                bound = None
            if (
                bound is None
                and plain.func is _MODULO
                and plain.args[1].is_Integer
                and int(plain.args[1]) > 0  # pyrefly: ignore [bad-argument-type]
            ):
                bound = int(plain.args[1])  # pyrefly: ignore [bad-argument-type]
            if (
                bound is None
                and plain.func is _FLOOR_DIVIDE
                and plain.args[1].is_Integer
                and int(plain.args[1]) > 0  # pyrefly: ignore [bad-argument-type]
            ):
                bound = AddressMaps._floor_divide_bound(
                    cast("sympy.Expr", plain.args[0]),
                    int(plain.args[1]),  # pyrefly: ignore [bad-argument-type]
                    ranges,
                )
            if here and there:
                both_sides.add(plain)
            if bound == 1:
                # The same value in both accesses.
                continue
            high = math.inf if bound is None else bound - 1
            if here and here == -there:
                # The difference of the two accesses' values.
                terms.append((abs(here), -high, high, plain))
            else:
                # One access alone reads the value, which counts with its sign.
                known = bound is not None or self._nonnegative(plain)
                least = 0 if known else -math.inf
                terms.extend((c, least, high, plain) for c in (here, there) if c)
        if constant:
            terms.append((constant, 1, 1, None))
        terms.sort(key=lambda term: (abs(term[0]), term[2]))
        zero: set[sympy.Expr] = set()
        unresolved: set[sympy.Expr] = set()
        group: list[tuple[int, float, float, sympy.Expr | None]] = []
        # Integers until a term is unbounded: a float rounds a sum past 2**53.
        low: float = 0
        high: float = 0
        for index, (coefficient, y_low, y_high, quantity) in enumerate(terms):
            a, b = coefficient * y_low, coefficient * y_high
            group.append((coefficient, min(a, b), max(a, b), quantity))
            low += min(a, b)
            high += max(a, b)
            later = [abs(term[0]) for term in terms[index + 1 :]]
            divisor = math.gcd(*later, modulus) if later or modulus else 0
            if divisor and not (low > -divisor and high < divisor):
                continue
            # The group's sum is a multiple of ``divisor`` strictly inside
            # (-divisor, divisor): zero.
            if low > 0 or high < 0:
                return None
            before_low: float = 0
            before_high: float = 0
            prefixes: list[tuple[float, float]] = []
            for _c, term_low, term_high, _q in group:
                prefixes.append((before_low, before_high))
                before_low += term_low
                before_high += term_high
            for position in reversed(range(len(group))):
                c, _low, _high, member = group[position]
                before_low, before_high = prefixes[position]
                if not (before_low > -abs(c) and before_high < abs(c)):
                    unresolved.update(
                        item[3] for item in group[: position + 1] if item[3] is not None
                    )
                    break
                # ``c * y`` equals the negated sum before it, smaller than
                # ``c``: the term is zero (the constant cannot be).
                if member is None:
                    return None
                zero.add(member)
            group = []
            low = high = 0
        unresolved.update(item[3] for item in group if item[3] is not None)
        forced = {
            quantity
            for quantity in both_sides
            if quantity not in unresolved
            and (quantity in zero or all(term[3] != quantity for term in terms))
        }
        equal = {q for q in forced if isinstance(q, sympy.Symbol)}
        atoms = [q for q in forced if not isinstance(q, sympy.Symbol)]
        return equal, atoms

    @staticmethod
    def _symbolic_radix(
        difference: sympy.Expr,
        substitution: Mapping[sympy.Symbol, sympy.Symbol],
        ranges: Mapping[sympy.Expr, Bound | None],
    ) -> tuple[sympy.Expr, sympy.Expr | None] | None:
        """``difference`` as ``R * quotient + q - q'`` for a uniform value ``R`` and an index ``q`` bounded by it: ``(quotient, the index)``.

        The terms with the uniform value among their factors make up ``R *
        quotient``; the rest must be the difference of one index the
        conjuncts around both accesses bound by ``R`` (``bounds``: ``0 <=
        q < R`` for each access), or that index alone when one access
        reads it (forced zero, so the index returned is None).  None when
        the difference has another form: no such terms, two uniform
        values among the factors, a uniform value differing between the
        accesses, a constant or a part of the rest the bound does not
        cover.
        """
        unmarked = {other: symbol for symbol, other in substitution.items()}
        quotients: dict[sympy.Symbol, list[sympy.Expr]] = {}
        remainder: list[sympy.Expr] = []
        for term in sympy.Add.make_args(difference):
            coefficient, rest = cast("sympy.Expr", term).as_coeff_Mul()
            if not coefficient.is_Integer:
                return None
            factors = sympy.Mul.make_args(rest)
            uniform = [
                factor
                for factor in factors
                if isinstance(factor, sympy.Symbol)
                and factor.name.startswith(_UNIFORM_PREFIX)
            ]
            if not uniform:
                remainder.append(cast("sympy.Expr", term))
            elif len(uniform) == 1:
                (radix,) = uniform
                quotients.setdefault(radix, []).append(
                    sympy.Mul(coefficient, *[f for f in factors if f != radix])
                )
            else:
                return None
        if len(quotients) != 1 or not remainder:
            return None
        ((radix, parts),) = quotients.items()
        if radix in substitution or radix in unmarked:
            return None
        rest = sympy.Add(*remainder)
        for quantity, bound in ranges.items():
            if bound != radix or quantity.func is not _BOUNDED:
                continue
            value = cast("sympy.Expr", quantity.args[0])
            other = value.xreplace(substitution)
            negated = sympy.expand(sympy.Mul(-1, value))
            negated_other = sympy.expand(sympy.Mul(-1, other))
            if rest in (
                sympy.expand(sympy.Add(value, negated_other)),
                sympy.expand(sympy.Add(other, negated)),
            ):
                return sympy.Add(*parts), quantity
            if rest in (value, negated, other, negated_other):
                return sympy.Add(*parts), None
        return None
