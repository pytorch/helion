"""Divide a vector's base index instead of each of its lanes.

A per-channel parameter of an NCHW tensor read through a flat tile,
``w[(tile.index // (H * W)) % C]``, lowers inside the unrolled vector loop
to one ``(lane_base + vec_lane) // (H * W)`` per lane, so each of the V
lanes repeats the index math and every gather.  When ``lane_base`` is a
multiple of V and the divisor is too, all V lanes have the same quotient:
``lane_base`` sits ``0 mod V`` below a multiple of the divisor, so adding a
lane offset below V never crosses one (floor division, any sign).  The pass
rewrites such a quotient to ``lane_base // divisor``; the V unrolled copies
then compute one value and load one parameter, which LLVM's CSE merges.  A
Python remainder by such a divisor (``_cute_python_mod``, the ``e % d`` of
a de-linearized ``x[e // d, e % d]``) becomes the base's remainder plus the
lane: the base's is a multiple of V below the divisor.

Under ``cute_uniform_lane_compares`` (``compare_bases``), a comparison of a
lane offset with an integer bound that is a multiple of V (``offset <
bound`` or ``offset >= bound``, either way round) compares the base
instead: no lane offset reaches the next multiple of V.  A chunk's tile
mask ``index < extent`` and the bounds of its de-linearized coordinates
then cost one compare per vector instead of one per lane: a Python
remainder by a positive constant also has a known factor there (the gcd
of its dividend's and the divisor), so the in-row bound ``r % d < d``
compares the base's remainder.  The remainder's factor carries through
integer casts, names bound to it, and sums and products of integers
(``row * 192 + (r % 192)`` has the gcd of 192 times ``row``'s factor and
the remainder's), so a flat index rebuilt from a quotient and a remainder
(an NCHW tensor's bound check ``c * HW + C * HW * (r // HW) + r % HW <
numel``) compares its base too.  Without the knob a remainder alone keeps
factor 1 and every comparison stays per lane, but a sum or product holding
one is an integer expression all the same: ``k * (a % d)`` has the factor
``k`` with or without it, so a quotient of a lane offset plus such a term
divides its base either way (an integer identity, like every rewrite here).

Facts are proved syntactically on the generated kernel body.  A name's known
factor follows integer constants, constexpr values, negations, sums (gcd),
products and integer casts of integer expressions (``scalar_integer``), and a
staged ``range`` loop's counter has the gcd of its start and step; anything
else has factor 1.  V is a power of two, so a factor of V survives wrapping
arithmetic and narrowing casts, and ``lane_base + vec_lane`` cannot wrap.
Only literal ``range_constexpr`` vector loops that leave their lane alone
are recognized, with lane offsets spelled ``base + lane`` or ``base +
cutlass.Int32(lane)`` (the cast form only for a traced base, whose type the
sum keeps), and sums of a lane offset and an integer multiple of V
(``row * d + offset``, whose base is ``row * d + base``).  The offset's
name is replaced by its base under its casts, so the quotient, remainder or
comparison keeps its type.  Facts follow straight-line code: a loop forgets
the names it assigns before its body, except the integers it carries in and
preserves (the next iteration's lane base of a software-pipelined loop),
whose facts are weakened over passes over the body (a vector loop's on a
copy) until they hold at every iteration; an ``if`` forgets the names
either branch assigns, and a body with statements
``simplify_proven_bounds`` cannot model is left alone.

The rewrites are integer identities: every integer and boolean keeps its
value.  The comparisons' only numeric effect is FMA contraction where
per-lane selects kept products unfused: once a whole mask is one value per
vector, LLVM may merge the lanes' masked branches and contract a product
the mask guarded into the add that reads it, where per-lane masks keep the
two in separate basic blocks.  Those elements can differ by about one ulp,
as under ``cute_lane_unroll``, so the comparison rewrite is a knob, off by
default.

``uniform_load_predicates`` is the same proof run for the V-loop sink
(``sink_vector_loops.py``), which widens a masked load only under a mask
that is one value per vector and runs before this pass.  It rewrites a copy
of the body, and less of it: the quotients, and the comparisons in the
predicate of a load the sink may widen (``t = load if predicate else 0``),
whose select guards the load and no arithmetic.  For the sink the proof also
follows the loops a vector loop encloses (the lane loops the sink interchanges
the vector loop into): a lane offset recorded before such a loop holds inside
it unless the loop assigns its name or a name its base reads.  With
``named_masks`` a predicate may read a mask by its name (``inside = i < 5120``
for one part of a ``torch.cat``, ``middle = behind & ahead`` for the second of
three): it takes the mask of the bases, and the name keeps the mask of each lane.

For the affine vectorizer under ``cute_merged_flat_packets``, that copy also
joins the coordinates a flat tile decodes from a lane offset whose divisor
is no multiple of V (``flat_coordinates``): ``offset // 3025 % 128`` and
``offset % 3025``, each two values in a packet that crosses a row, address
a tensor that is contiguous across its rows by ``offset % 387200``, the
base's remainder plus the lane.
"""

from __future__ import annotations

import ast
import dataclasses
from functools import partial
import math
from typing import TYPE_CHECKING

from ._ast_pass_utils import COMPARISON_CALLS
from ._ast_pass_utils import call_path
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import is_staged_loop
from ._ast_pass_utils import loop_extent
from ._ast_pass_utils import merged_names
from ._ast_pass_utils import names_read
from ._ast_pass_utils import names_stored_or_deleted
from ._ast_pass_utils import reparse_expr
from ._ast_pass_utils import with_merged_names
from .flat_coordinates import FlatCoordinates
from .flat_coordinates import FlatOffset
from .scalar_integer import _INTEGER_CASTS
from .scalar_integer import _integer_expression
from .simplify_proven_bounds import _python_mod_operands
from .simplify_proven_bounds import _supported_body

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

# A constant this size reads the same through every integer cast.
_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)
# The unsigned integer casts: a remainder of two such values is the floor
# remainder of their bit patterns.
_UNSIGNED_CASTS = frozenset(("cutlass.Uint32", "cutlass.Uint64"))


@dataclasses.dataclass(frozen=True)
class LaunchExtents:
    """The launch's thread block and block grid where they are proven:
    ``cute.arch.thread_idx()[i]`` lies in ``[0, threads[i])`` and
    ``cute.arch.block_idx()[i]`` in ``[0, blocks[i])``; None where unknown."""

    threads: tuple[int, int, int] | None = None
    blocks: tuple[int, int, int] | None = None

    def coordinate(self, call: str, axis: int) -> tuple[int, int] | None:
        """The interval of the launch coordinate ``call()[axis]``."""
        dims = {
            "cute.arch.thread_idx": self.threads,
            "cute.arch.block_idx": self.blocks,
            "cute.arch.block_dim": self.threads,
            "cute.arch.grid_dim": self.blocks,
        }.get(call)
        if dims is None or not 0 <= axis < 3 or dims[axis] < 1:
            return None
        if call in ("cute.arch.block_dim", "cute.arch.grid_dim"):
            return dims[axis], dims[axis]
        return 0, dims[axis] - 1


# The most syntax nodes of a mask that a name stands for (16 comparisons of a
# cast index, 36 of a plain one).  A mask that reads the one before it twice
# doubles with every step, and a load reads it in full.
_MAX_MASK_NODES = 256

# The operand of a comparison, operator or call, that a lane offset may hold
# for the comparison to keep its answer once the offset becomes its base:
# the first in ``offset < bound`` and ``offset >= bound``, the second in
# ``bound > offset`` and ``bound <= offset``.
_OFFSET_OPERAND: tuple[tuple[type[ast.cmpop], int], ...] = (
    (ast.Lt, 0),
    (ast.GtE, 0),
    (ast.Gt, 1),
    (ast.LtE, 1),
)
_COMPARISON_CALL_OPERAND: dict[str, int] = {
    "operator.lt": 0,
    "operator.ge": 0,
    "operator.gt": 1,
    "operator.le": 1,
}


def _cast_argument(node: ast.expr) -> ast.expr | None:
    """``argument`` of an integer cast ``cutlass.Int32(argument)`` (or Int64,
    Uint32, Uint64), else None."""
    if (
        isinstance(node, ast.Call)
        and call_path_str(node.func) in _INTEGER_CASTS
        and len(node.args) == 1
        and not node.keywords
    ):
        return node.args[0]
    return None


def _strip_casts(node: ast.expr) -> ast.expr:
    while (argument := _cast_argument(node)) is not None:
        node = argument
    return node


def _is_python_mod(node: ast.expr) -> bool:
    return _python_mod_operands(node) is not None


def _unsigned_remainder(node: ast.BinOp) -> bool:
    """Whether ``node`` is ``cutlass.Uint32(a) % cutlass.Uint32(d)`` (or
    Uint64): a remainder of unsigned operands, the floor remainder of the
    dividend's bit pattern."""
    return all(
        isinstance(operand, ast.Call)
        and call_path_str(operand.func) in _UNSIGNED_CASTS
        and _cast_argument(operand) is not None
        for operand in (node.left, node.right)
    )


@dataclasses.dataclass
class _Facts:
    """What the straight-line code so far proves about names: which hold
    integers, which of those are traced DSL values, their known factors and
    their trace-time constant values."""

    integer: set[str]
    traced: set[str]
    factor: dict[str, int]
    constant: dict[str, int]
    # Each name ``ast_rename`` merges with others (a loop-carried value and
    # its aliases), with all of them: once renamed they are one variable, so
    # a write to any is a write to all.
    merged: Mapping[str, frozenset[str]]
    # ``cute_uniform_lane_compares`` (``compare_bases``): a Python remainder
    # by a positive constant is an integer with a known factor, and a
    # comparison of a lane offset with a multiple of the width compares the
    # offset's base.
    uniform_compares: bool
    # The launch's proven extents, which bound its coordinates.
    launch: LaunchExtents = LaunchExtents()
    # An interval holding every value of an integer name, proved with every
    # step inside Int32, so no wrapping arithmetic is in it
    # (``bound_of``).  A remainder by a positive divisor spelled ``%``
    # (CuTe's truncating ``arith.remsi``, a flat tile's de-linearized index)
    # agrees with the floor remainder on a nonnegative one.
    bounds: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
    # The names whose value holds an unsigned operand (an unsigned cast, or a
    # name already in this set): CuTe promotes the arithmetic around them to
    # unsigned, so they and every expression reading them take no bound.
    unsigned: set[str] = dataclasses.field(default_factory=set)
    # Whether a negated number has the factor of the number, as the start of the
    # second part in ``-5120 + i``.  Off in ``uniform_load_predicates`` without
    # ``named_masks``, where it would open packets.
    negated: bool = True

    def copy(self) -> _Facts:
        return _Facts(
            set(self.integer),
            set(self.traced),
            dict(self.factor),
            dict(self.constant),
            self.merged,
            self.uniform_compares,
            self.launch,
            dict(self.bounds),
            set(self.unsigned),
            self.negated,
        )

    def empty_like(self) -> _Facts:
        """No facts about any name, under this one's merged names, comparison
        mode and launch extents."""
        return _Facts(
            set(),
            set(),
            {},
            {},
            self.merged,
            self.uniform_compares,
            self.launch,
            negated=self.negated,
        )

    def with_merged(self, names: Iterable[str]) -> set[str]:
        return with_merged_names(names, self.merged)

    def is_integer(self, node: ast.expr) -> bool:
        remainder = _strip_casts(node)
        if self.uniform_compares and _is_python_mod(remainder):
            assert isinstance(remainder, ast.Call)
            return all(self.is_integer(argument) for argument in remainder.args)
        return _integer_expression(node, "", self.integer)

    def is_traced(self, node: ast.expr) -> bool:
        """Whether the integer expression ``node`` is a traced DSL value: it
        reads a launch coordinate, an integer cast or a traced name."""
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id in self.traced:
                return True
            if isinstance(sub, ast.Call) and (
                _cast_argument(sub) is not None
                or (call_path(sub.func) or ())[:2] == ("cute", "arch")
            ):
                return True
        return False

    def constant_of(self, node: ast.expr) -> int | None:
        stripped = _strip_casts(node)
        if isinstance(stripped, ast.Constant) and type(stripped.value) is int:
            value = stripped.value
        elif isinstance(stripped, ast.Name):
            value = self.constant.get(stripped.id)
        else:
            return None
        if value is None or (stripped is not node and not 0 <= value <= _INT32_MAX):
            # A cast may wrap a value outside the range all casts share.
            return None
        return value

    def is_nonneg(self, node: ast.expr) -> bool:
        """Whether the integer expression ``node`` is never negative, with no
        step of it wrapping (``bound_of``)."""
        bound = self.bound_of(node)
        return bound is not None and bound[0] >= 0

    def bound_of(self, node: ast.expr) -> tuple[int, int] | None:
        """An interval holding every value of the integer expression
        ``node``, or None: from constants, constexprs, the launch's proven
        extents and the bounds of names, through casts, sums, differences,
        products, and quotients and remainders of nonnegative values by
        positive constants, with every intermediate interval inside Int32,
        so that none of the arithmetic can have wrapped."""
        if not self.is_integer(node) or self.holds_unsigned(node):
            # An unsigned operand makes CuTe promote the arithmetic around it
            # to unsigned, zero-extending its signed operands, which these
            # intervals do not model (an unsigned remainder needs no bound,
            # ``_unsigned_remainder``).
            return None
        bound = self._bound(node)
        if bound is None or bound[0] < _INT32_MIN or bound[1] > _INT32_MAX:
            return None
        return bound

    def holds_unsigned(self, node: ast.AST) -> bool:
        """Whether ``node`` holds an unsigned cast or reads a name whose value
        holds one (``unsigned``)."""
        return any(
            (isinstance(sub, ast.Call) and call_path_str(sub.func) in _UNSIGNED_CASTS)
            or (isinstance(sub, ast.Name) and sub.id in self.unsigned)
            for sub in ast.walk(node)
        )

    def _bound(self, node: ast.expr) -> tuple[int, int] | None:
        value = self.constant_of(node)
        if value is not None:
            return value, value
        if isinstance(node, ast.Call) and (argument := _cast_argument(node)):
            # A signed cast keeps an Int32 value (``bound_of`` refuses the
            # unsigned ones).
            return self.bound_of(argument)
        if isinstance(node, ast.Name):
            return self.bounds.get(node.id)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Call)
            and not node.value.args
            and not node.value.keywords
            and isinstance(node.slice, ast.Constant)
            and type(node.slice.value) is int
        ):
            call = call_path_str(node.value.func)
            return self.launch.coordinate(call or "", node.slice.value)
        if not isinstance(node, ast.BinOp):
            return None
        left = self.bound_of(node.left)
        if left is None:
            return None
        if isinstance(node.op, (ast.FloorDiv, ast.Mod)):
            divisor = self.constant_of(node.right)
            if divisor is None or divisor <= 0 or left[0] < 0:
                return None
            if isinstance(node.op, ast.FloorDiv):
                return left[0] // divisor, left[1] // divisor
            return (0, min(left[1], divisor - 1)) if left[1] >= divisor else left
        right = self.bound_of(node.right)
        if right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left[0] + right[0], left[1] + right[1]
        if isinstance(node.op, ast.Sub):
            return left[0] - right[1], left[1] - right[0]
        if isinstance(node.op, ast.Mult):
            products = [a * b for a in left for b in right]
            return min(products), max(products)
        return None

    def factor_of(self, node: ast.expr) -> int:
        """A positive integer dividing every value ``node`` takes (1 when
        nothing is known or ``node`` may not be an integer; 0 is the factor
        of the constant 0)."""
        if not self.is_integer(node):
            return 1
        return self._factor(node)

    def _factor(self, node: ast.expr) -> int:
        value = self.constant_of(node)
        if value is not None:
            return abs(value)
        node = _strip_casts(node)
        if isinstance(node, ast.Name):
            return self.factor.get(node.id, 1)
        if (
            self.negated
            and isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
        ):
            return self._factor(node.operand)
        if self.uniform_compares and _is_python_mod(node):
            assert isinstance(node, ast.Call)
            # ``a - d * floor(a / d)`` for a positive divisor ``d``.
            divisor = self.constant_of(node.args[1])
            if divisor is None or divisor <= 0:
                return 1
            return math.gcd(self._factor(node.args[0]), divisor)
        if isinstance(node, ast.BinOp):
            left = self._factor(node.left)
            right = self._factor(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return math.gcd(left, right)
            if isinstance(node.op, ast.Mult):
                return left * right
        return 1

    def bind(self, name: str, value: ast.expr) -> None:
        integer = self.is_integer(value)
        traced = integer and self.is_traced(value)
        constant = self.constant_of(value) if integer else None
        factor = self.factor_of(value)
        bound = self.bound_of(value) if integer else None
        unsigned = self.holds_unsigned(value)
        self.forget((name,))
        if unsigned:
            self.unsigned.add(name)
        if bound is not None:
            self.bounds[name] = bound
        if integer:
            self.integer.add(name)
        if traced:
            self.traced.add(name)
        if constant is not None:
            self.constant[name] = constant
        if factor != 1:
            self.factor[name] = factor

    def forget(self, names: Iterable[str]) -> None:
        for name in self.with_merged(names):
            self.integer.discard(name)
            self.bounds.pop(name, None)
            self.unsigned.discard(name)
            self.traced.discard(name)
            self.factor.pop(name, None)
            self.constant.pop(name, None)

    def restricted(self, names: AbstractSet[str]) -> _Facts:
        return _Facts(
            self.integer & names,
            self.traced & names,
            {name: factor for name, factor in self.factor.items() if name in names},
            {name: value for name, value in self.constant.items() if name in names},
            self.merged,
            self.uniform_compares,
            self.launch,
            {name: bound for name, bound in self.bounds.items() if name in names},
            self.unsigned & names,
            self.negated,
        )

    def meet(self, other: _Facts) -> _Facts:
        """What both hold: common integers with the gcd of their factors."""
        integer = self.integer & other.integer
        factor = {
            name: math.gcd(self.factor.get(name, 1), other.factor.get(name, 1))
            for name in integer
        }
        return _Facts(
            integer,
            self.traced & other.traced & integer,
            {name: value for name, value in factor.items() if value != 1},
            {
                name: value
                for name, value in self.constant.items()
                if name in integer and other.constant.get(name) == value
            },
            self.merged,
            self.uniform_compares,
            self.launch,
            # A bound both sides agree on: a loop's carried integer that moves
            # loses its bound at once instead of widening round after round,
            # and its integer and factor facts converge as before.
            {
                name: bound
                for name, bound in self.bounds.items()
                if name in integer and other.bounds.get(name) == bound
            },
            # Unsigned on either side is unsigned after the join.
            self.unsigned | other.unsigned,
            self.negated,
        )

    def update(self, other: _Facts) -> None:
        self.integer |= other.integer
        self.bounds.update(other.bounds)
        self.unsigned |= other.unsigned
        self.traced |= other.traced
        self.factor.update(other.factor)
        self.constant.update(other.constant)

    def key(self) -> tuple[frozenset[object], ...]:
        """The facts as a hashable value (within one pass, whose merged
        names and ``uniform_compares`` are fixed)."""
        return (
            frozenset(self.integer),
            frozenset(self.traced),
            frozenset(self.factor.items()),
            frozenset(self.constant.items()),
            frozenset(self.bounds.items()),
            frozenset(self.unsigned),
        )


# Passes over a loop body before giving up on the facts it carries.
_CARRY_ROUNDS = 4


@dataclasses.dataclass(frozen=True)
class _LaneOffset:
    """A lane offset ``base + lane``: ``base`` a multiple of ``width`` and
    ``lane`` below it.  In a vector loop ``lane`` is the loop's lane and
    ``width`` its extent; in a loop of chunked lanes (``divide_vector_bases``
    with ``chunks``), ``base + (lane // W) * S + lane % W``, the chunk's
    first element is the base and ``lane % W`` the lane, ``W`` the width."""

    base: ast.expr
    width: int
    lane: ast.expr


def _chunk_terms(node: ast.expr, lane: str) -> tuple[int, int] | None:
    """``(W, S)`` of ``lane // W * S + lane % W`` (either order of the sum
    and of the product), with ``W`` and ``S`` integer constants; else None."""
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Add):
        return None
    for chunk, within in ((node.left, node.right), (node.right, node.left)):
        if not (
            isinstance(within, ast.BinOp)
            and isinstance(within.op, ast.Mod)
            and isinstance(within.left, ast.Name)
            and within.left.id == lane
            and isinstance(within.right, ast.Constant)
            and type(within.right.value) is int
        ):
            continue
        width = within.right.value
        if not isinstance(chunk, ast.BinOp) or not isinstance(chunk.op, ast.Mult):
            continue
        for quotient, stride in ((chunk.left, chunk.right), (chunk.right, chunk.left)):
            if (
                isinstance(quotient, ast.BinOp)
                and isinstance(quotient.op, ast.FloorDiv)
                and isinstance(quotient.left, ast.Name)
                and quotient.left.id == lane
                and isinstance(quotient.right, ast.Constant)
                and quotient.right.value == width
                and isinstance(stride, ast.Constant)
                and type(stride.value) is int
            ):
                return width, stride.value
    return None


class _Rewriter:
    def __init__(
        self,
        facts: _Facts,
        *,
        in_trial: bool = False,
        carried_cache: dict[tuple[object, ...], _Facts] | None = None,
        load_predicate: Callable[[ast.IfExp], bool] | None = None,
        named_masks: bool = False,
        chunks: bool = False,
        strides: Mapping[tuple[str, int], int] | None = None,
        inspect: Callable[[ast.For, _Facts], None] | None = None,
    ) -> None:
        self.facts = facts
        # ``cute_merged_flat_packets`` (``uniform_load_predicates`` for the
        # affine vectorizer): the tensors' static strides, by tensor and
        # dim.  Set, a vector loop's pointers and masks take the remainders
        # of its lane offsets where its coordinates join (``flat_coordinates``).
        self.strides = strides
        # ``lane_run_facts``: called behind each vector loop's body with the
        # facts that hold there (the loop, its statements rewritten).
        self.inspect = inspect
        # ``divide_vector_bases``: whether a vector loop's lane offsets may
        # be chunked (``_LaneOffset``).
        self.chunks = chunks
        # ``uniform_load_predicates``: which conditional expressions are the
        # predicate of a load the V-loop sink may widen.  Set, the rewriter
        # compares bases in those tests only, leaves remainders alone and
        # follows the loops nested in a vector loop.
        self.load_predicate = load_predicate
        # With ``named_masks``: the names that hold a mask of lane offsets, each
        # with the mask of the offsets' bases, which a predicate that reads the
        # name takes in its place, and the names that this one reads.  They hold
        # to the end of the loop body that binds them.
        self.named_masks = named_masks
        self.masks: dict[str, tuple[ast.expr, frozenset[str]]] = {}
        # The vector loops (``id``) with a statement this rewriter changed.
        self.rewritten_loops: set[int] = set()
        # The vector loops among them whose coordinates ``flat_coordinates``
        # joined (``strides``), by ``id``.
        self.joined_loops: set[int] = set()
        self._rewrites = 0
        # Set on the rewriters of ``carried_facts``'s passes over a copy of a
        # loop body, which need only the facts it leaves: a loop nested there
        # takes the facts it carries without a pass over its own body.
        self.in_trial = in_trial
        # The facts ``carried_facts`` found, by loop and facts at its entry,
        # shared by every rewriter of one pass: the passes over an outer
        # loop's body meet each nested loop again, which would otherwise
        # repeat its own passes at every level, exponential in the nesting
        # depth.  A loop is rewritten only after its last lookup.
        self.carried_cache: dict[tuple[object, ...], _Facts] = (
            {} if carried_cache is None else carried_cache
        )

    def body(self, statements: list[ast.stmt]) -> None:
        for statement in statements:
            self.statement(statement)

    def statement(self, statement: ast.stmt) -> None:
        # ``_supported_body`` leaves single-target assignments, ``if``,
        # ``for`` over a name, expression statements and ``pass``.
        if isinstance(statement, ast.Assign):
            target = statement.targets[0]
            if isinstance(target, ast.Name):
                self.facts.bind(target.id, statement.value)
        elif isinstance(statement, ast.For):
            self.loop(statement)
        elif isinstance(statement, ast.If):
            entry = self.facts
            for branch in (statement.body, statement.orelse):
                self.facts = entry.copy()
                self.body(branch)
            self.facts = entry
            self.facts.forget(names_stored_or_deleted(statement))

    def loop(
        self,
        loop: ast.For,
        iteration: Callable[[ast.For, _Facts], None] | None = None,
    ) -> None:
        # The body may run again with the values it leaves, so it starts
        # without facts about the names it assigns, as does the code after,
        # except those of the integers it carries and preserves (a
        # software-pipelined lane base).  ``iteration`` rewrites the body
        # under the counter's facts (``self.iteration`` unless given).
        assigned = names_stored_or_deleted(loop)
        counter = self.counter_facts(loop)
        carried = self.carried_facts(loop, assigned, counter)
        self.facts.forget(assigned)
        self.facts.update(carried)
        if self.in_trial:
            if loop.orelse:
                self.facts.forget(assigned)
            return
        (iteration or self.iteration)(loop, counter)
        self.facts.forget(assigned)
        self.facts.update(carried)
        if loop.orelse:
            self.body(loop.orelse)
            self.facts.forget(assigned)

    def counter_facts(self, loop: ast.For) -> _Facts:
        """Facts of ``loop``'s counter, from its bounds at loop entry."""
        assert isinstance(loop.target, ast.Name)
        target = loop.target.id
        facts = self.facts.empty_like()
        if is_staged_loop(loop):
            facts.integer.add(target)
            facts.traced.add(target)
            factor = self.range_factor(loop.iter)
            if factor != 1:
                facts.factor[target] = factor
            if (bound := self.range_bound(loop.iter)) is not None:
                facts.bounds[target] = bound
        elif isinstance(loop.iter, ast.Call) and (
            call_path_str(loop.iter.func) == "cutlass.range_constexpr"
        ):
            facts.integer.add(target)
            if (bound := self.range_bound(loop.iter)) is not None:
                facts.bounds[target] = bound
        return facts

    def carried_facts(
        self, loop: ast.For, assigned: AbstractSet[str], counter: _Facts
    ) -> _Facts:
        """``find_carried_facts``, once per loop and facts at entry."""
        assert isinstance(loop.target, ast.Name)
        if not (self.facts.integer & assigned) - self.facts.with_merged(
            (loop.target.id,)
        ):
            # Nothing carried: ``find_carried_facts`` returns at once.
            return self.find_carried_facts(loop, assigned, counter)
        key = (loop, self.facts.key())
        if key not in self.carried_cache:
            self.carried_cache[key] = self.find_carried_facts(loop, assigned, counter)
        return self.carried_cache[key]

    def find_carried_facts(
        self, loop: ast.For, assigned: AbstractSet[str], counter: _Facts
    ) -> _Facts:
        """Facts of the integers ``loop`` assigns that hold at the start of
        every iteration: their facts at entry, weakened until a pass over the
        body leaves them holding (rewriting a copy of a vector loop's
        statements, the only ones such a pass rewrites)."""
        assert isinstance(loop.target, ast.Name)
        # The counter, and a name a rename merges with it, starts every
        # iteration with the counter's value, not with what it carried.
        names = (self.facts.integer & assigned) - self.facts.with_merged(
            (loop.target.id,)
        )
        carried = self.facts.restricted(names)
        if not names:
            return carried
        # A carried integer's value moves between iterations: its bound at
        # entry seldom holds on the next one, and dropping it up front saves
        # the round that would drop it (and nested loops' passes, whose
        # entry facts would differ between those rounds).
        carried.bounds.clear()
        # Likewise the unsigned marks: where the body can make a carried name
        # unsigned (it holds an unsigned cast or reads a marked name), every
        # carried name starts marked, so the marks never spread one name per
        # round and use up the rounds the integer and factor facts converge in.
        if any(self.facts.holds_unsigned(statement) for statement in loop.body):
            carried.unsigned |= names
        for _ in range(_CARRY_ROUNDS):
            trial = _Rewriter(
                self.facts.copy(),
                in_trial=True,
                carried_cache=self.carried_cache,
                load_predicate=self.load_predicate,
                chunks=self.chunks,
                strides=self.strides,
            )
            trial.facts.forget(assigned)
            trial.facts.update(carried)
            vector = loop_extent(loop, kinds=("constexpr",), minimum=2) is not None
            trial.iteration(deep_clone(loop) if vector else loop, counter)
            weakened = carried.meet(trial.facts.restricted(names))
            if weakened == carried:
                return carried
            carried = weakened
        return self.facts.empty_like()

    def iteration(self, loop: ast.For, counter: _Facts) -> None:
        """Rewrite ``loop``'s body under the current facts."""
        assert isinstance(loop.target, ast.Name)
        target = loop.target.id
        self.facts.update(counter)
        body_assigned = names_stored_or_deleted(
            ast.Module(body=loop.body, type_ignores=[])
        )
        width = _vector_width(loop)
        if width is not None and target not in self.facts.with_merged(body_assigned):
            rewrites = self._rewrites
            flat = (
                None
                if self.strides is None
                else FlatCoordinates(
                    self.strides,
                    target,
                    width,
                    # (the facts of the statement being rewritten)
                    lambda node: self.facts.constant_of(node),
                    lambda node: self.facts.holds_unsigned(node),
                )
            )
            masks = dict(self.masks)
            self.vector_body(loop.body, target, width, {}, flat)
            self.masks = masks
            if self._rewrites != rewrites:
                self.rewritten_loops.add(id(loop))
            if flat is not None and flat.rewrites:
                self.joined_loops.add(id(loop))
            if self.inspect is not None:
                self.inspect(loop, self.facts)
        else:
            self.body(loop.body)

    def range_factor(self, iterator: ast.expr) -> int:
        """A factor of every counter value of ``range(start, stop, step)``:
        the gcd of the start's and the step's (1 when unknown)."""
        if (
            not isinstance(iterator, ast.Call)
            or iterator.keywords
            or len(iterator.args) not in (2, 3)
        ):
            return 1
        start = iterator.args[0]
        step = iterator.args[2] if len(iterator.args) == 3 else ast.Constant(1)
        if not (self.facts.is_integer(start) and self.facts.is_integer(step)):
            return 1
        return math.gcd(self.facts.factor_of(start), self.facts.factor_of(step))

    def range_bound(self, iterator: ast.expr) -> tuple[int, int] | None:
        """An interval holding every counter value of ``range([start, ]stop[,
        step])``: from start's and stop's bounds and a constant step."""
        if (
            not isinstance(iterator, ast.Call)
            or iterator.keywords
            or len(iterator.args) not in (1, 2, 3)
        ):
            return None
        args = iterator.args
        start = self.facts.bound_of(args[0]) if len(args) > 1 else (0, 0)
        stop = self.facts.bound_of(args[1] if len(args) > 1 else args[0])
        step = self.facts.constant_of(args[2]) if len(args) == 3 else 1
        if start is None or stop is None or step is None or step == 0:
            return None
        if step > 0:
            return (start[0], max(start[0], stop[1] - 1))
        return (min(start[1], stop[0] + 1), start[1])

    def lane_offset_base(
        self, value: ast.expr, lane: str, width: int
    ) -> _LaneOffset | None:
        """The offset ``base + lane`` or ``base + cutlass.Int32(lane)`` (either
        order) of a vector loop of ``width`` lanes, where ``value`` has the
        type of ``base``: a Python int lane takes the base's type, an Int32
        one that of a traced base (every traced integer here is 32 or 64
        bits wide).  Under ``chunks``, also a chunked lane ``base +
        cutlass.Int32(lane // W * S + lane % W)`` with ``W`` a power of two
        dividing ``width`` and ``S``: the offset of the chunk's first
        element, ``base + cutlass.Int32(lane // W * S)``, plus ``lane % W``."""
        if not isinstance(value, ast.BinOp) or not isinstance(value.op, ast.Add):
            return None
        whole = ast.Name(id=lane, ctx=ast.Load())
        for base, offset in ((value.left, value.right), (value.right, value.left)):
            if isinstance(offset, ast.Name) and offset.id == lane:
                return _LaneOffset(base, width, whole)
            argument = _cast_argument(offset)
            if (
                isinstance(offset, ast.Call)
                and call_path_str(offset.func) == "cutlass.Int32"
                and argument is not None
                and self.facts.is_traced(base)
            ):
                if isinstance(argument, ast.Name) and argument.id == lane:
                    return _LaneOffset(base, width, whole)
                terms = _chunk_terms(argument, lane) if self.chunks else None
                if terms is None:
                    continue
                chunk, stride = terms
                if chunk < 2 or chunk & (chunk - 1) or width % chunk or stride % chunk:
                    continue
                first = ast.BinOp(
                    left=reparse_expr(base),
                    op=ast.Add(),
                    right=ast.Call(
                        func=reparse_expr(offset.func),
                        args=[
                            ast.BinOp(
                                left=ast.BinOp(
                                    left=ast.Name(id=lane, ctx=ast.Load()),
                                    op=ast.FloorDiv(),
                                    right=ast.Constant(chunk),
                                ),
                                op=ast.Mult(),
                                right=ast.Constant(stride),
                            )
                        ],
                        keywords=[],
                    ),
                )
                within = ast.BinOp(
                    left=ast.Name(id=lane, ctx=ast.Load()),
                    op=ast.Mod(),
                    right=ast.Constant(chunk),
                )
                return _LaneOffset(first, chunk, within)
        return None

    def flat_offsets(
        self, bases: dict[str, _LaneOffset], lane: str, width: int
    ) -> dict[str, FlatOffset]:
        """The lane offsets of ``bases`` whose coordinates ``FlatCoordinates``
        may join: the whole lane on a base that is proven nonnegative, the
        offset inside Int32 (``bound_of``: with no step wrapping), so that
        the quotients and remainders of the offset are those of a
        nonnegative integer, truncating or floor alike."""
        offsets = {}
        for name, offset in bases.items():
            if (
                offset.width != width
                or not isinstance(offset.lane, ast.Name)
                or offset.lane.id != lane
            ):
                continue
            bound = self.facts.bound_of(offset.base)
            if bound is None or bound[0] < 0 or bound[1] + width - 1 > _INT32_MAX:
                continue
            offsets[name] = FlatOffset(offset.base, bound[1] + width - 1)
        return offsets

    def vector_body(
        self,
        statements: list[ast.stmt],
        lane: str,
        width: int,
        bases: dict[str, _LaneOffset],
        flat: FlatCoordinates | None = None,
    ) -> None:
        # Lane-offset names (``bases``): ``name = base + lane`` with ``base``
        # a multiple of the offset's width, and the names ``offset_base``
        # resolves (aliases and casts of them, and their shifts by integer
        # multiples of the width).  ``flat``: the coordinates the body
        # decodes from them (``cute_merged_flat_packets``).
        for statement in statements:
            if isinstance(statement, ast.Assign) and isinstance(
                statement.targets[0], ast.Name
            ):
                target = statement.targets[0].id
                mask = self.uniform_mask(statement.value, lane, bases, width)
                coordinate = None
                if flat is not None:
                    offsets = self.flat_offsets(bases, lane, width)
                    # (of the value as written: what the name holds)
                    coordinate = flat.coordinate(statement.value, offsets)
                    rewrites = flat.rewrites
                    statement.value = flat.rewrite(statement.value, offsets)
                    self._rewrites += flat.rewrites - rewrites
                statement.value = self.divide_bases(statement.value, lane, bases, width)
                # A recorded base reading the rebound name no longer holds.
                rebound = self.facts.with_merged((target,))
                self.forget_masks(rebound)
                if mask is not None and not rebound & (reads := names_read(mask)):
                    self.masks[target] = mask, frozenset(reads)
                if flat is not None:
                    flat.forget(rebound)
                    if coordinate is not None and not rebound & coordinate.reads:
                        flat.bind(target, coordinate)
                for name, offset in list(bases.items()):
                    if rebound & names_read(offset.base) or (
                        name != target and name in rebound
                    ):
                        del bases[name]
                value = statement.value
                offset = self.lane_offset_base(value, lane, width)
                if offset is None:
                    offset = self.offset_base(value, lane, bases, width)
                if (
                    offset is not None
                    and self.facts.factor_of(offset.base) % offset.width == 0
                    and not rebound & names_read(offset.base)
                ):
                    bases[target] = offset
                else:
                    bases.pop(target, None)
                self.facts.bind(target, value)
                continue
            # Any other statement may rebind names: forget the lane offsets
            # it touches and recurse with the facts it leaves.
            stored = self.facts.with_merged(names_stored_or_deleted(statement))
            for name, offset in list(bases.items()):
                if name in stored or stored & names_read(offset.base):
                    del bases[name]
            self.forget_masks(stored)
            if flat is not None:
                flat.forget(stored)
            nested = self.nested_lane_loop(statement)
            if nested is not None:
                self.loop(
                    nested,
                    partial(self.lane_iteration, lane=lane, width=width, bases=bases),
                )
            else:
                self.statement(statement)

    def nested_lane_loop(self, statement: ast.stmt) -> ast.For | None:
        """``statement`` when ``uniform_load_predicates`` follows it, a loop
        in a vector loop's body, with that loop's lane offsets: any loop but
        a vector loop of its own, which keeps its own lane's."""
        if self.load_predicate is None or not isinstance(statement, ast.For):
            return None
        if statement.orelse or _vector_width(statement) is not None:
            return None
        return statement

    def lane_iteration(
        self,
        loop: ast.For,
        counter: _Facts,
        *,
        lane: str,
        width: int,
        bases: dict[str, _LaneOffset],
    ) -> None:
        """``iteration`` for ``loop`` inside a vector loop, each of whose
        iterations runs for one lane: ``bases`` holds the lane offsets the
        loop leaves alone, which hold at every statement of its body, and
        the offsets the body binds hold to its end.  So do the ``masks``."""
        self.facts.update(counter)
        masks = dict(self.masks)
        self.vector_body(loop.body, lane, width, dict(bases))
        self.masks = masks

    def forget_masks(self, names: AbstractSet[str]) -> None:
        """Drop the ``masks`` of ``names`` and those that read them."""
        for name, (_mask, reads) in list(self.masks.items()):
            if name in names or names & reads:
                del self.masks[name]

    def is_mask(self, node: ast.expr) -> bool:
        """Whether ``node`` is a name or a comparison, or made of such by ``&``,
        ``|`` and the boolean operators, so that a copy of it further on in
        the body has the same value.  A comparison is one of names, constants
        and integers: another one may read an element that changes, or round
        a float in another way there (FMA contraction)."""
        match node:
            case ast.Name():
                return True
            case ast.Compare():
                operands = [node.left, *node.comparators]
            case ast.Call() if call_path_str(node.func) in COMPARISON_CALLS:
                operands = node.args
            case ast.BinOp(op=ast.BitAnd() | ast.BitOr()):
                return self.is_mask(node.left) and self.is_mask(node.right)
            case ast.BoolOp():
                return all(map(self.is_mask, node.values))
            case _:
                return False
        return all(
            isinstance(operand, (ast.Name, ast.Constant))
            or self.facts.is_integer(operand)
            for operand in operands
        )

    def uniform_mask(
        self, value: ast.expr, lane: str, bases: dict[str, _LaneOffset], width: int
    ) -> ast.expr | None:
        """The mask ``value`` with the base of each lane offset it compares in
        the offset's place, where ``uniform_load_predicates`` asks and that
        keeps the answer (``divide_bases``); None for any other value."""
        if not self.named_masks or not self.is_mask(value):
            return None
        rewrites = self._rewrites
        uniform = self.divide_bases(
            reparse_expr(value), lane, bases, width, predicate=True
        )
        changed = self._rewrites != rewrites
        self._rewrites = rewrites
        if (
            not changed
            or names_read(uniform) & {lane, *bases}
            or sum(1 for _ in ast.walk(uniform)) > _MAX_MASK_NODES
        ):
            return None
        return uniform

    def offset_base(
        self, node: ast.expr, lane: str, bases: dict[str, _LaneOffset], width: int
    ) -> _LaneOffset | None:
        """The lane offset of an expression, or None: a lane-offset name,
        under integer casts (which the base keeps: ``base + lane`` does not
        wrap), or shifted by an integer multiple of its width that reads
        neither the lane nor a lane offset (``row * d + tile.index``, whose
        base is ``row * d + base``: the offset has its base's type)."""
        if isinstance(node, ast.Name):
            offset = bases.get(node.id)
            if offset is None:
                return None
            return _LaneOffset(reparse_expr(offset.base), offset.width, offset.lane)
        argument = _cast_argument(node)
        if argument is not None:
            offset = self.offset_base(argument, lane, bases, width)
            if offset is None:
                return None
            assert isinstance(node, ast.Call)
            return _LaneOffset(
                ast.Call(func=reparse_expr(node.func), args=[offset.base], keywords=[]),
                offset.width,
                offset.lane,
            )
        if not isinstance(node, ast.BinOp) or not isinstance(
            node.op, (ast.Add, ast.Sub)
        ):
            return None
        add = isinstance(node.op, ast.Add)
        pairs = [(node.left, node.right, False)]
        if add:
            pairs.append((node.right, node.left, True))
        for operand, shift, shift_first in pairs:
            if (
                names_read(shift) & {lane, *bases}
                or not self.facts.is_integer(shift)
                or (offset := self.offset_base(operand, lane, bases, width)) is None
                or self.facts.factor_of(shift) % offset.width
            ):
                continue
            left, right = (
                (reparse_expr(shift), offset.base)
                if shift_first
                else (offset.base, reparse_expr(shift))
            )
            return _LaneOffset(
                ast.BinOp(left=left, op=ast.Add() if add else ast.Sub(), right=right),
                offset.width,
                offset.lane,
            )
        return None

    def divide_bases(
        self,
        value: ast.expr,
        lane: str,
        bases: dict[str, _LaneOffset],
        width: int,
        *,
        predicate: bool = False,
    ) -> ast.expr:
        """``value`` with each ``offset // d`` (``offset`` a lane-offset
        expression, ``d`` a positive multiple of the width) dividing the
        offset's base instead, each ``_cute_python_mod(offset, d)`` taking
        the base's remainder plus the lane, and, with ``compare_bases``, each
        comparison of an offset with an integer multiple of the width
        comparing the base."""
        facts = self.facts
        rewriter = self
        load_predicate = self.load_predicate
        # Inside the predicate of a load the sink may widen, or in all of a
        # ``predicate``.
        predicate_depth = int(predicate)

        def base_of(node: ast.expr) -> _LaneOffset | None:
            return self.offset_base(node, lane, bases, width)

        def compared_base(offset: ast.expr, bound: ast.expr) -> ast.expr | None:
            # ``base + lane < bound`` iff ``base < bound`` when both are
            # multiples of the width: the lane stays below the next one.
            # (``factor_of`` is 1 for a bound that may not be an integer.)
            if not (facts.uniform_compares or predicate_depth):
                return None
            found = base_of(offset)
            if found is None:
                # An offset spelled in place, ``base + lane`` (a remainder
                # this rewrite turned into the base's remainder plus the lane).
                found = self.lane_offset_base(offset, lane, width)
                if found is None or facts.factor_of(found.base) % found.width:
                    return None
            if facts.factor_of(bound) % found.width:
                return None
            return reparse_expr(found.base)

        def compare_offset(operands: list[ast.expr], side: int | None) -> None:
            """Replace ``operands[side]``, a lane offset compared with the
            other operand, with its base where that keeps the answer."""
            if side is not None:
                base = compared_base(operands[side], operands[1 - side])
                if base is not None:
                    operands[side] = base
                    rewriter._rewrites += 1

        class BaseTerms(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                held = rewriter.masks.get(node.id) if predicate_depth else None
                if held is None:
                    return node
                rewriter._rewrites += 1
                return reparse_expr(held[0])

            def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
                nonlocal predicate_depth
                if load_predicate is None or not load_predicate(node):
                    return self.generic_visit(node)
                predicate_depth += 1
                node.test = self.visit(node.test)
                predicate_depth -= 1
                node.body = self.visit(node.body)
                node.orelse = self.visit(node.orelse)
                return node

            def visit_Compare(self, node: ast.Compare) -> ast.AST:
                visited = self.generic_visit(node)
                assert isinstance(visited, ast.Compare)
                if len(visited.ops) != 1:
                    return visited
                operands = [visited.left, *visited.comparators]
                side = next(
                    (
                        side
                        for op, side in _OFFSET_OPERAND
                        if isinstance(visited.ops[0], op)
                    ),
                    None,
                )
                compare_offset(operands, side)
                visited.left, visited.comparators = operands[0], operands[1:]
                return visited

            def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
                visited = self.generic_visit(node)
                assert isinstance(visited, ast.BinOp)
                divisor = facts.constant_of(visited.right)
                if (
                    isinstance(visited.op, ast.FloorDiv)
                    and divisor is not None
                    and divisor > 0
                    and (dividend := base_of(visited.left)) is not None
                    and divisor % dividend.width == 0
                ):
                    visited.left = dividend.base
                    rewriter._rewrites += 1
                elif (
                    isinstance(visited.op, ast.Mod)
                    and load_predicate is None
                    and divisor is not None
                    and divisor > 0
                    and (dividend := base_of(visited.left)) is not None
                    and divisor % dividend.width == 0
                    and (_unsigned_remainder(visited) or facts.is_nonneg(dividend.base))
                ):
                    # ``(base + lane) % d`` by CuTe's ``%``: the floor
                    # remainder for unsigned operands (the bits of a base
                    # that is a multiple of V take no carry from the lane,
                    # wrapped or not), the truncating one (``arith.remsi``, a
                    # flat tile's de-linearized index) for signed ones, equal
                    # to it on a base proved nonnegative without wrapping.
                    # Either way the base's remainder plus the lane, as for
                    # ``_cute_python_mod`` below.
                    visited.left = dividend.base
                    rewriter._rewrites += 1
                    return ast.BinOp(
                        left=visited,
                        op=ast.Add(),
                        right=reparse_expr(dividend.lane),
                    )
                return visited

            def visit_Call(self, node: ast.Call) -> ast.AST:
                visited = self.generic_visit(node)
                assert isinstance(visited, ast.Call)
                side = _COMPARISON_CALL_OPERAND.get(call_path_str(visited.func) or "")
                if side is not None:
                    if len(visited.args) == 2 and not visited.keywords:
                        compare_offset(visited.args, side)
                    return visited
                if load_predicate is not None or not _is_python_mod(visited):
                    return visited
                divisor = facts.constant_of(visited.args[1])
                if (
                    divisor is None
                    or divisor <= 0
                    or (dividend := base_of(visited.args[0])) is None
                    or divisor % dividend.width
                ):
                    return visited
                # The lane is a trace-time int, which keeps the remainder's type.
                visited.args[0] = dividend.base
                rewriter._rewrites += 1
                return ast.BinOp(
                    left=visited, op=ast.Add(), right=reparse_expr(dividend.lane)
                )

        result = BaseTerms().visit(value)
        assert isinstance(result, ast.expr)
        return result


def divide_vector_bases(
    body: list[ast.stmt],
    *,
    constexpr_values: Mapping[str, int],
    rename_groups: Mapping[str, str] | None = None,
    compare_bases: bool = False,
    launch: LaunchExtents | None = None,
) -> list[ast.stmt]:
    """Rewrite each lane quotient of a vector loop to its base's quotient,
    each lane remainder to its base's remainder plus the lane, and, with
    ``compare_bases``, each comparison of a lane offset with a multiple of
    the width to compare its base, where the identity is proved (see the
    module docstring).

    ``rename_groups`` maps the names ``ast_rename`` will merge to their
    shared name.  The body still spells a loop-carried value and its aliases
    apart, so a name counts as assigned wherever a name merged with it is.
    """
    if _supported_body(body):
        facts = _starting_facts(constexpr_values, rename_groups, compare_bases, launch)
        _Rewriter(facts, chunks=True).body(body)
    return body


def lane_run_facts(
    body: list[ast.stmt],
    *,
    constexpr_values: Mapping[str, int],
    rename_groups: Mapping[str, str] | None = None,
    launch: LaunchExtents | None = None,
    inspect: Callable[
        [
            ast.For,
            ast.For,
            Callable[[ast.expr], int],
            Callable[[ast.expr], bool],
            frozenset[str],
        ],
        None,
    ],
) -> None:
    """Hand ``inspect`` each vector loop of ``body`` with its proved form.

    The proof of ``divide_vector_bases`` runs over a copy of ``body`` with
    every comparison of a lane offset compared at its base (``compare_bases``,
    whatever ``cute_uniform_lane_compares`` says: the copy is read, not
    emitted).  Behind the body of each vector loop of the copy, ``inspect``
    gets the loop of ``body`` it is the copy of, the copy with its statements
    rewritten (each an integer identity, so every name holds the value it
    holds in ``body``), ``factor_of``: a positive integer dividing every
    value an integer expression takes there (1 when nothing is known),
    ``is_integer``: whether an expression is integer arithmetic of the names
    known to hold integers there (``factor_of`` is 1 for any other, of
    which a factor says nothing: an integer conversion of a float product
    is no multiple of the product's constant), and those names.  All three
    are of the facts at the end of the loop's body, read before ``inspect``
    returns; the facts move on with the walk.

    ``body`` is left as it was, and no loop is handed over when the proof
    cannot model it (``_supported_body``).
    """
    if not _supported_body(body):
        return
    copies = [deep_clone(statement) for statement in body]
    originals = {id(copy): loop for loop, copy in _paired_loops(body, copies)}

    def visit(copy: ast.For, facts: _Facts) -> None:
        loop = originals.get(id(copy))
        if loop is not None:
            inspect(
                loop, copy, facts.factor_of, facts.is_integer, frozenset(facts.integer)
            )

    facts = _starting_facts(constexpr_values, rename_groups, True, launch)
    _Rewriter(facts, chunks=True, inspect=visit).body(copies)


def _starting_facts(
    constexpr_values: Mapping[str, int],
    rename_groups: Mapping[str, str] | None,
    uniform_compares: bool,
    launch: LaunchExtents | None = None,
) -> _Facts:
    """The facts a pass starts a kernel body with: its static constexpr
    values, the names ``ast_rename`` will merge and the launch's proven
    extents."""
    return _Facts(
        set(constexpr_values),
        set(),
        {},
        dict(constexpr_values),
        merged_names(rename_groups or {}),
        uniform_compares,
        launch or LaunchExtents(),
        {
            name: (value, value)
            for name, value in constexpr_values.items()
            if _INT32_MIN <= value <= _INT32_MAX
        },
    )


def _vector_width(loop: ast.For) -> int | None:
    """``V`` when ``loop`` is a vector loop, one that counts its lane through
    0..V-1 with ``V`` a power of two; None for any other loop."""
    width = loop_extent(loop, kinds=("constexpr",), minimum=2)
    return width if width is not None and width & (width - 1) == 0 else None


def _paired_loops(
    statements: list[ast.stmt], copies: list[ast.stmt]
) -> Iterator[tuple[ast.For, ast.For]]:
    """Each ``for`` of ``statements`` with its twin in ``copies``, a copy
    whose statement lists were left as they were."""
    for statement, copy in zip(statements, copies, strict=True):
        if isinstance(statement, ast.For):
            assert isinstance(copy, ast.For)
            yield statement, copy
        for field in ("body", "orelse"):
            inner = getattr(statement, field, None)
            if isinstance(inner, list):
                yield from _paired_loops(inner, getattr(copy, field))


def uniform_load_predicates(
    body: list[ast.stmt],
    *,
    constexpr_values: Mapping[str, int],
    rename_groups: Mapping[str, str] | None = None,
    load_predicate: Callable[[ast.IfExp], bool] | None = None,
    named_masks: bool = False,
    launch: LaunchExtents | None = None,
    merged_flat_strides: Mapping[tuple[str, int], int] | None = None,
    joined: dict[int, ast.For | None] | None = None,
) -> dict[int, ast.For]:
    """Copies of ``body``'s vector loops in which the proof rewrote a
    statement (a lane quotient or remainder anywhere, a recorded load's
    predicate), by the ``id`` of the loop each replaces.

    For the V-loop sink, which runs before ``divide_vector_bases`` and
    declines a load under a mask that differs between the lanes: in a copy
    of ``body``, each lane quotient divides its base, and each comparison
    of a lane offset with a multiple of the width in the test of a
    conditional expression ``load_predicate`` accepts compares the base (a
    window or padding mask ``(i // d) % s + k`` of a gather at ``i + d * k``
    and the gather's own bound are then one value per aligned chunk of
    ``i``).  With ``named_masks`` such a test may read a mask by its name, and
    a negated number has the factor of the number (``-5120 + i``).

    For the affine vectorizer (``affine_vector_io``, no ``load_predicate``),
    which runs before ``divide_vector_bases`` too and needs each pointer's
    lane coefficient: an NCHW tensor read through a flat tile over (n, h, w),
    at ``c * HW + (i // HW) * C * HW + i % HW``, has its lane under the
    ``//`` and the ``%`` of every lane's pointer, which the copy's ``base //
    HW`` and ``(base % HW) + lane`` leave with coefficient one (``HW`` a
    multiple of the width).

    ``merged_flat_strides`` (``cute_merged_flat_packets``, for the affine
    vectorizer): the tensors' static strides.  Given, the copy also joins
    the coordinates a flat tile decodes from a lane offset where a tensor is
    contiguous across them (``flat_coordinates``): a part of a concatenation
    whose rows are no multiple of the width apart is then addressed by the
    base's remainder plus the lane, and masked by a comparison of the base's.
    ``joined``, where given, takes the ``id`` of each returned copy whose
    coordinates were joined: the vectorizer asks more of such a copy than of
    one that only divides (``_Vectorizer.joined``).  Each comes with the copy
    of its loop that only divides, the one returned without the strides (None
    where the proof rewrote nothing without them), for the loop the
    vectorizer may not give the joined copy.

    ``body`` is left as it was; only the loops with a statement the proof
    changed are returned.
    """
    if not _supported_body(body):
        return {}
    copies = [deep_clone(statement) for statement in body]
    pairs = list(_paired_loops(body, copies))
    facts = _starting_facts(constexpr_values, rename_groups, False, launch)
    facts.negated = named_masks
    rewriter = _Rewriter(
        facts,
        load_predicate=load_predicate,
        named_masks=named_masks,
        strides=merged_flat_strides,
    )
    rewriter.body(copies)
    if joined is not None and rewriter.joined_loops:
        divided = uniform_load_predicates(
            body,
            constexpr_values=constexpr_values,
            rename_groups=rename_groups,
            load_predicate=load_predicate,
            named_masks=named_masks,
            launch=launch,
        )
        joined.update(
            (id(copy), divided.get(id(loop)))
            for loop, copy in pairs
            if id(copy) in rewriter.joined_loops
        )
    return {
        id(loop): copy for loop, copy in pairs if id(copy) in rewriter.rewritten_loops
    }
