"""Integer index forms over the lanes of one V-aligned chunk.

A vector lane loop walks chunks of V consecutive indices, each from a
multiple of V: a tile's V-loop, a rolled reduction's, the packets of a
persistent row.  A load is one packet where its index steps by one over the
lanes from a multiple of V::

    64 * (r // 32) + r % 32 + 1024 * idx[y]  # V = 8

``r // 32`` is one value for a chunk and ``r % 32`` steps by one (no chunk of
8 crosses a multiple of 32), ``1024 * idx[y]`` is a multiple of 8 whatever
the integer ``idx[y]`` is, so the first lane's index is the packet's.  A
comparison of such an index with a multiple of V holds for every lane exactly
when it holds for the first.

``lane_form`` proves this for tile lanes, rolled rows and persistent rows
alike.  A value is ``u + step * e`` over the lanes ``e``, with ``u`` one
value for the chunk and ``u % modulus == residue``.  The modulus divides V: V
where the residue is known, 1 for an integer of which nothing is known, and
0 for a value that may be no integer: ``8 * s`` is no multiple of 8 for ``s =
0.5``, nor is the integer ``cutlass.Int32(8 * s)``.

A form holds modulo ``2**32``, as an address does.  Where a value itself
counts, in a comparison, a quotient or a remainder, no 32-bit wrap may fall
between two lanes of the chunk (``wraps_between_lanes``).
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import TypeVar
from typing import cast

from ._ast_pass_utils import COMPARISON_CALLS
from ._ast_pass_utils import call_path_str
from .dtypes import CUTLASS_INTEGER_TYPE_NAMES

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

    _Question = TypeVar("_Question", bound=Callable[..., Any])

# Deeper definition chains are not followed.
_MAX_DEPTH = 64
_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)
INTEGER_CASTS = frozenset({"cutlass.Int32", "cutlass.Int64"})
# A narrower type keeps the low bits.  It wraps between two chunks, not in one
# that starts at a multiple of V, but its value is that of no index.
NARROW_CASTS = CUTLASS_INTEGER_TYPE_NAMES - INTEGER_CASTS - {"cutlass.Boolean"}
BINARY_CALLS: dict[str, type[ast.operator]] = {
    "operator.add": ast.Add,
    "operator.sub": ast.Sub,
    "operator.mul": ast.Mult,
    "operator.floordiv": ast.FloorDiv,
    "operator.mod": ast.Mod,
    "operator.lshift": ast.LShift,
    "operator.rshift": ast.RShift,
    "operator.and_": ast.BitAnd,
    "operator.or_": ast.BitOr,
    "operator.xor": ast.BitXor,
}
# Integer functions of integers.
_INTEGER_CALLS = frozenset({"abs", "min", "max", "cute.math.min", "cute.math.max"})
_PYTHON_MOD = "_cute_python_mod"
_POLICY_LOADS = frozenset({"_cute_scalar_policy_load", "_cute_element_policy_load"})
# The calls that combine conditions.
_TRUTH_CALLS = frozenset(
    {
        "cutlass.Boolean",
        "operator.and_",
        "operator.or_",
        "operator.xor",
        "operator.not_",
        "operator.invert",
    }
)
# Calls that compute their value from their operands alone.
_PURE_CALLS = (
    INTEGER_CASTS
    | BINARY_CALLS.keys()
    | COMPARISON_CALLS.keys()
    | _TRUTH_CALLS
    | {_PYTHON_MOD, "operator.neg"}
)
# Where a comparison of ``x`` with 0 turns as ``x`` steps by one.
_TURNS_AT: dict[type[ast.cmpop], int] = {ast.Lt: 0, ast.GtE: 0, ast.LtE: 1, ast.Gt: 1}
_MIRRORED: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Lt: ast.Gt,
    ast.Gt: ast.Lt,
    ast.LtE: ast.GtE,
    ast.GtE: ast.LtE,
}


@dataclasses.dataclass(frozen=True)
class LaneChunk:
    """A chunk of ``width`` lanes from a multiple of ``width``.

    ``index`` names a lane's index, ``b + e``.  Other names are read through
    ``definitions``; one without a definition is one value for the chunk, a
    multiple of the width if in ``aligned``, an integer if in ``integers``.
    ``integer_tensors`` names the tensors whose elements are integers.  The
    index lies in ``[low, high]``, by default anywhere in 64 bits, and is
    ``unsigned`` where the kernel's ``index_dtype`` is.  ``nonnegative`` is a
    claim about the loop, not the range: its coordinates come from one flat
    index, so CuTe's ``%`` of them is the floor remainder.

    ``plain`` is for the accesses of a tensor that the kernel writes
    (``memory_ops._cute_only_loaded``), or that a launch may have at another address
    than the trace (``memory_ops._cute_address_is_traced``), where a packet faults and
    an element does not.  Those keep the packets and the elements they had, by the
    rules there were for a ``"tile"``, for a ``"line"``, a row whose index is a sum
    with the lane's, and for the masked ``"row"`` of any other index.  Only plain
    arithmetic (``_plain_arithmetic``) has a form then, that of a tile or a line only
    where no lane changes the value or each steps by one, from a multiple of what
    divides every term: ``i + 3 + 5`` steps from anywhere there.  The mask of a row
    is ``i < 8 * n`` or ``i >= 8 * n``, however either side is computed, and any
    ``n`` of a row or a line counts as an integer, as what an index reads."""

    index: str
    width: int
    definitions: Mapping[str, ast.expr] = dataclasses.field(default_factory=dict)
    aligned: frozenset[str] = frozenset()
    integers: frozenset[str] = frozenset()
    integer_tensors: frozenset[str] = frozenset()
    nonnegative: bool = False
    low: int = -(1 << 63)
    high: int = (1 << 63) - 1
    unsigned: bool = False
    plain: Literal["", "tile", "line", "row"] = ""
    # The answers found so far (``_once``), each with what it was asked of: a
    # node stays alive, so that no other one gets its ``id``.
    found: dict[tuple[str, str | int], tuple[ast.AST, object]] = dataclasses.field(
        init=False, repr=False, compare=False, default_factory=dict
    )


class LaneForm(NamedTuple):
    step: int
    residue: int
    modulus: int


def _once(unknown: object) -> Callable[[_Question], _Question]:
    """Ask a question ``(node, chunk, ...)`` of a name, and of a node, once.
    Every reader of a name asks it of the definition too: 2**27 times of ``a0``
    for the last of ``a1 = a0 + a0``, ``a2 = a1 + a1``, ..., ``a27``.  In a
    cycle of definitions (``a = b + i``, ``b = a``) the answer is
    ``unknown``."""

    def decorate(question: _Question) -> _Question:
        @functools.wraps(question)
        def ask(node: ast.AST, chunk: LaneChunk, *rest: object) -> object:
            asked_of = node.id if isinstance(node, ast.Name) else id(node)
            key = question.__name__, asked_of
            if key not in chunk.found:
                chunk.found[key] = node, unknown
                chunk.found[key] = node, question(node, chunk, *rest)
            return chunk.found[key][1]

        return cast("_Question", ask)

    return decorate


@_once(unknown=None)
def lane_form(node: ast.AST, chunk: LaneChunk, depth: int = 0) -> LaneForm | None:
    """The form of ``node`` over ``chunk``'s lanes; None when it has none."""
    if depth > _MAX_DEPTH:
        return None
    form = _form(node, chunk, depth)
    if form is not None and chunk.plain == "row":
        if form.modulus not in (0, chunk.width):
            form = LaneForm(form.step, 0, 1)
    elif form is not None and chunk.plain:
        if form.step not in (-1, 0, 1):
            return None
        form = LaneForm(form.step, 0, math.gcd(form.residue, form.modulus))
    if (
        form is None
        and not _reads_index(node, chunk, depth)
        and (chunk.plain != "row" or isinstance(node, ast.Name))
    ):
        # Beyond these rules, but one value for the chunk.
        return LaneForm(0, 0, 0)
    return form


def _form(node: ast.AST, chunk: LaneChunk, depth: int) -> LaneForm | None:
    width = chunk.width
    if isinstance(node, ast.Name):
        if node.id == chunk.index:
            return LaneForm(1, 0, width)
        if node.id in chunk.aligned:
            return LaneForm(0, 0, width)
        definition = chunk.definitions.get(node.id)
        known = int(node.id in chunk.integers)
        if definition is None:
            return LaneForm(0, 0, known)
        form = lane_form(definition, chunk, depth + 1)
        return LaneForm(0, 0, known) if form == (0, 0, 0) else form
    if isinstance(node, ast.Constant):
        if type(node.value) is not int:
            return None
        return LaneForm(0, node.value % width, width)
    if chunk.plain and not _plain_arithmetic(node, narrow=chunk.plain == "line"):
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        form = lane_form(node.operand, chunk, depth + 1)
        return form if isinstance(node.op, ast.UAdd) else _scaled(form, -1, width)
    if isinstance(node, ast.IfExp):
        # ``n + 19 if n < 0 else n``: one arm for the whole chunk.
        body = lane_form(node.body, chunk, depth + 1)
        orelse = lane_form(node.orelse, chunk, depth + 1)
        if (
            body is None
            or orelse is None
            or body.step != orelse.step
            or _reads_index(node.test, chunk, depth + 1)
        ):
            return None
        # The arms agree modulo what divides both moduli and their residues'
        # difference.
        modulus = (
            math.gcd(body.modulus, orelse.modulus, body.residue - orelse.residue)
            if body.modulus and orelse.modulus
            else 0
        )
        return LaneForm(body.step, body.residue % modulus if modulus else 0, modulus)
    if isinstance(node, ast.Call):
        if _integer_call(node, chunk, depth):
            return LaneForm(0, 0, 1)
        return None if node.keywords else _call_form(node, chunk, depth)
    if isinstance(node, ast.BinOp):
        return _binary_form(node.op, node.left, node.right, chunk, depth)
    return None


def _operator(node: ast.AST) -> type[Any]:
    """The class of an operator in ``ast``.  A node of generated code has a class of
    its own (``ast_extension.ExtendedAST``)."""
    return next(c for c in type(node).__mro__ if getattr(ast, c.__name__, None) is c)


def _plain_arithmetic(node: ast.AST, *, narrow: bool) -> bool:
    """Whether ``node`` is a sum, product, quotient, remainder, negation or a cast to
    32 bits or more, with ``narrow`` to fewer too."""
    op: type[Any] | None = None
    if isinstance(node, ast.Call):
        name = call_path_str(node.func)
        if name in INTEGER_CASTS or name in (_PYTHON_MOD, "operator.neg"):
            return True
        if name in NARROW_CASTS:
            return narrow
        op = BINARY_CALLS.get(name or "")
    elif isinstance(node, (ast.BinOp, ast.UnaryOp)):
        op = _operator(node.op)
    return op in (
        *(ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod),
        *(ast.UAdd, ast.USub),
    )


def _call_form(node: ast.Call, chunk: LaneChunk, depth: int) -> LaneForm | None:
    name = call_path_str(node.func)
    if name in INTEGER_CASTS | NARROW_CASTS and len(node.args) == 1:
        form = lane_form(node.args[0], chunk, depth + 1)
        if form is None:
            return None
        if form.step == 0:
            # A cast of a float is some integer.
            return form if form.modulus else LaneForm(0, 0, 1)
        # A cast wraps modulo a power of two, a multiple of V: an ascending
        # chunk from a multiple of V never straddles it.  One from another
        # residue may (``cutlass.Int32(i + 2147483641)`` after 7 lanes), and a
        # descending one after its first lane, unless the value fits 32 bits.
        fits = name in INTEGER_CASTS and _values(node.args[0], chunk, depth + 1)
        return form if fits or form == (1, 0, chunk.width) else None
    if name == _PYTHON_MOD and len(node.args) == 2:
        return _remainder_form(node.args[0], node.args[1], chunk, depth)
    if name == "operator.neg" and len(node.args) == 1:
        return _scaled(lane_form(node.args[0], chunk, depth + 1), -1, chunk.width)
    if name in BINARY_CALLS and len(node.args) == 2:
        left, right = node.args
        return _binary_form(BINARY_CALLS[name](), left, right, chunk, depth)
    # Any other call (``min(i, 9)``) is no form.
    return None


def _integer_call(node: ast.expr, chunk: LaneChunk, depth: int) -> bool:
    """Whether ``node`` is a call that gives the chunk one integer: an element
    of an integer tensor (``idx[y]``), or an integer function of such integers
    (``_INTEGER_CALLS``)."""
    if not isinstance(node, ast.Call):
        return False
    if call_path_str(node.func) in _INTEGER_CALLS:
        return all(_one_integer(arg, chunk, depth) for arg in node.args)
    return not _reads_index(node, chunk, depth + 1) and loads_integer(
        node, chunk.integer_tensors
    )


def loads_integer(node: ast.expr, integer_tensors: AbstractSet[str]) -> bool:
    """Whether ``node`` is the load of an element of one of ``integer_tensors``, with
    a cache policy (``_cute_scalar_policy_load(idx.iterator + ..., cutlass.Int32,
    "streaming")``) or without."""
    if not isinstance(node, ast.Call):
        return False
    pointer = None
    if isinstance(node.func, ast.Attribute):
        if node.func.attr == "load" and not node.args and not node.keywords:
            pointer = node.func.value
    elif call_path_str(node.func) in _POLICY_LOADS and node.args:
        pointer = node.args[0]
    return pointer is not None and any(
        isinstance(child, ast.Attribute)
        and child.attr == "iterator"
        and isinstance(child.value, ast.Name)
        and child.value.id in integer_tensors
        for child in _address_terms(pointer)
    )


def _one_integer(node: ast.expr, chunk: LaneChunk, depth: int) -> bool:
    """Whether ``node`` is one integer for the chunk.  ``(i + 2147483641) -
    cutlass.Int64(i)`` is not: the sum of the last lane wraps, and its
    difference is ``2**32`` smaller."""
    form = lane_form(node, chunk, depth + 1)
    return (
        form is not None
        and form.step == 0
        and form.modulus > 0
        and not wraps_between_lanes(node, chunk, depth + 1, form)
    )


def _address_terms(node: ast.expr) -> list[ast.expr]:
    """The terms of the sum ``node``."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [*_address_terms(node.left), *_address_terms(node.right)]
    return [node]


def _binary_form(
    op: ast.operator, left: ast.expr, right: ast.expr, chunk: LaneChunk, depth: int
) -> LaneForm | None:
    width = chunk.width
    if isinstance(op, (ast.LShift, ast.RShift, ast.BitAnd)):
        # ``x << 3`` is ``x * 8``, ``x >> 5`` the floor quotient ``x // 32`` and
        # ``x & 31`` the floor remainder by 32, of either sign.
        bits = chunk_constant(right, chunk.definitions, depth)
        if bits is not None and isinstance(op, ast.BitAnd):
            if 0 <= bits < _INT32_MAX and not bits & (bits + 1):
                return _remainder_form(left, ast.Constant(bits + 1), chunk, depth)
        elif bits is not None and 0 <= bits <= 30:
            op = ast.Mult() if isinstance(op, ast.LShift) else ast.FloorDiv()
            return _binary_form(op, left, ast.Constant(1 << bits), chunk, depth)
    if isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
        one = _one_integer(left, chunk, depth) and _one_integer(right, chunk, depth)
        return LaneForm(0, 0, 1) if one else None
    if isinstance(op, ast.Mod):
        # CuTe's ``%`` takes the dividend's sign: the floor remainder only
        # where the dividend is never negative.
        values = _values(left, chunk, depth) if chunk.nonnegative else None
        if values is None or values[0] < 0:
            form = lane_form(left, chunk, depth + 1)
            if form is None or form.step:
                return None
        return _remainder_form(left, right, chunk, depth)
    a = lane_form(left, chunk, depth + 1)
    b = lane_form(right, chunk, depth + 1)
    if a is None or b is None:
        return None
    if isinstance(op, (ast.Add, ast.Sub)):
        sign = 1 if isinstance(op, ast.Add) else -1
        modulus = math.gcd(a.modulus, b.modulus) if a.modulus and b.modulus else 0
        return LaneForm(
            a.step + sign * b.step,
            (a.residue + sign * b.residue) % modulus if modulus else 0,
            modulus,
        )
    if isinstance(op, ast.Mult):
        if chunk.plain in ("tile", "line") and not all(
            one_value(side, chunk, depth + 1) for side in (left, right)
        ):
            return None
        if a.step or b.step:
            # The other factor must be a constant (``i * 8``): of two
            # lane-dependent factors (``i * i``) or an unknown one (``i *
            # n``) the product is no form.
            scale = chunk_constant(right if a.step else left, chunk.definitions, depth)
            if scale is None:
                return None
            return _scaled(a if a.step else b, scale, width)
        if not (a.modulus and b.modulus):
            multiple = chunk.plain in ("line", "row") and (0, 0, width) in (a, b)
            return LaneForm(0, 0, width if multiple else 0)
        # ``4 * n * 2`` is a multiple of 8 for an integer ``n``.
        modulus = math.gcd(
            a.modulus * b.modulus, a.modulus * b.residue, a.residue * b.modulus, width
        )
        return LaneForm(0, a.residue * b.residue % modulus, modulus)
    if isinstance(op, ast.FloorDiv):
        divisor = _divisor(right, chunk, depth)
        # ``i // 16`` is one value per chunk of 8 lanes; ``i // 12`` and
        # ``(2 * i) // 16`` vary within one.  A quotient takes its operands'
        # values: ``n // (i + 2147483641 + q - i)`` has the divisor ``q -
        # 2147483655`` in the lanes whose first sum wraps.
        if wraps_between_lanes(left, chunk, depth + 1, a) or wraps_between_lanes(
            right, chunk, depth + 1, b
        ):
            return None
        if a.step == 0 and b.step == 0:
            # An integer, of floats too.
            known = chunk.plain != "tile" or a.modulus and b.modulus
            return LaneForm(0, 0, 1 if known else 0)
        if divisor is not None and divisor % width == 0 and a == (1, 0, width):
            return LaneForm(0, 0, 1)
    return None


def _scaled(form: LaneForm | None, scale: int, width: int) -> LaneForm | None:
    if form is None:
        return None
    if not form.modulus:
        return LaneForm(form.step * scale, 0, 0)
    modulus = math.gcd(form.modulus * scale, width)
    return LaneForm(form.step * scale, form.residue * scale % modulus, modulus)


def _divisor(node: ast.expr, chunk: LaneChunk, depth: int) -> int | None:
    """A literal positive divisor.  One above ``2**31 - 1`` is refused: a
    32-bit cast wraps it (``cutlass.Int32(4294967280)`` divides by -16)."""
    divisor = chunk_constant(node, chunk.definitions, depth)
    return divisor if divisor is not None and 0 < divisor <= _INT32_MAX else None


def _remainder_form(
    dividend: ast.expr, divisor_node: ast.expr, chunk: LaneChunk, depth: int
) -> LaneForm | None:
    """The form of the floor remainder ``dividend % divisor``."""
    divisor = _divisor(divisor_node, chunk, depth)
    form = lane_form(dividend, chunk, depth + 1)
    if form is None or divisor is None:
        return None
    if wraps_between_lanes(dividend, chunk, depth + 1, form):
        return None
    if form.step == 0:
        # It keeps the residue modulo what divides the divisor too.
        if not form.modulus:
            return form
        modulus = math.gcd(form.modulus, divisor)
        if chunk.plain in ("tile", "line"):
            modulus = 1
        return LaneForm(0, form.residue % modulus, modulus)
    if form == (1, 0, chunk.width) and divisor % chunk.width == 0:
        return form
    return None


@_once(unknown=None)
def _values(node: ast.expr, chunk: LaneChunk, depth: int) -> tuple[int, int] | None:
    """The least and greatest value of ``node``, a sum or product of the index
    and literals, where neither it nor a part of it leaves 32 bits, or falls
    below 0 with an unsigned index: ``index - 3`` is ``2**32 - 3`` there."""
    if depth > _MAX_DEPTH:
        return None
    if isinstance(node, ast.Name):
        if node.id == chunk.index:
            return chunk.low, chunk.high
        definition = chunk.definitions.get(node.id)
        return None if definition is None else _values(definition, chunk, depth + 1)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        ends = [node.value]
    elif (parts := _arithmetic(node, chunk)) is None:
        return None
    else:
        op, operands = parts
        ranges = [_values(operand, chunk, depth + 1) for operand in operands]
        if None in ranges:
            return None
        first, *rest = cast("list[tuple[int, int]]", ranges)
        if not rest:
            ends = [-end for end in first] if op is ast.USub else list(first)
        elif op is ast.Mult:
            ends = [a * b for a in first for b in rest[0]]
        else:
            sign = -1 if op is ast.Sub else 1
            ends = [a + sign * b for a in first for b in rest[0]]
    low, high = min(ends), max(ends)
    least = 0 if chunk.unsigned else _INT32_MIN
    return (low, high) if low >= least and high <= _INT32_MAX else None


def _arithmetic(
    node: ast.AST, chunk: LaneChunk
) -> tuple[type[ast.AST], list[ast.expr]] | None:
    """The operator and operands of a sum, difference, product (``x << 3``:
    ``x * 8``), negation or integer cast (``ast.UAdd``: the value as it is),
    however it is spelled."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _operator(node.op), [node.operand]
    op: type[ast.operator] | None = None
    operands: list[ast.expr] = []
    if isinstance(node, ast.BinOp):
        op, operands = _operator(node.op), [node.left, node.right]
    elif isinstance(node, ast.Call) and not node.keywords:
        name = call_path_str(node.func)
        if len(node.args) == 1 and name in INTEGER_CASTS:
            return ast.UAdd, node.args
        if len(node.args) == 1 and name == "operator.neg":
            return ast.USub, node.args
        if len(node.args) == 2 and name in BINARY_CALLS:
            op, operands = BINARY_CALLS[name], node.args
    if op is ast.LShift:
        bits = chunk_constant(operands[1], chunk.definitions)
        if bits is not None and 0 <= bits <= 30:
            op, operands = ast.Mult, [operands[0], ast.Constant(1 << bits)]
    return (op, operands) if op in (ast.Add, ast.Sub, ast.Mult) else None


@_once(unknown=True)
def wraps_between_lanes(
    node: ast.expr, chunk: LaneChunk, depth: int = 0, form: LaneForm | None = None
) -> bool:
    """Whether a 32-bit wrap may fall between two lanes of a chunk, in
    ``node``, whose lane form is ``form``, or in a value that it is computed
    from.

    A tile's index is a 32-bit integer by default, and so is its sum with a
    literal, in PyTorch as in CuTe::

        keep = tile.index + 2147483645 < tile.index  # V = 4

    is false in the first three lanes and true in the fourth, whose sum is
    ``-2**31``.  The wrap falls at a multiple of V, so a value that steps by
    one from a multiple of V wraps for a whole chunk or not at all.  Any other
    one must stay in 32 bits, which ``chunk``'s range of the index decides:
    ``tile.index + 3 < 67`` is one value for a chunk of a short tile."""
    if depth > _MAX_DEPTH:
        return True
    if not _reads_index(node, chunk, depth):
        return False
    if _values(node, chunk, depth) is not None:
        return False
    if isinstance(node, ast.Name):
        definition = chunk.definitions.get(node.id)
        return definition is not None and wraps_between_lanes(
            definition, chunk, depth + 1
        )
    if form is None:
        form = lane_form(node, chunk, depth)
    if form is None:
        return True
    whole = form == (1, 0, chunk.width)
    if whole and isinstance(node, ast.Call):
        # A 32-bit cast wraps the whole chunk again, whatever its argument did.
        if call_path_str(node.func) == "cutlass.Int32":
            return False
    if (parts := _arithmetic(node, chunk)) is not None:
        op, operands = parts
        # ``i - i`` is one value, ``i + n`` steps from anywhere.
        return not (whole or form.step == 0 or op is ast.UAdd) or any(
            wraps_between_lanes(operand, chunk, depth + 1) for operand in operands
        )
    if isinstance(node, ast.IfExp):
        return any(
            wraps_between_lanes(arm, chunk, depth + 1)
            for arm in (node.body, node.orelse)
        )
    if isinstance(node, ast.Call) and call_path_str(node.func) == "cutlass.Uint64":
        # It keeps a wrap of its argument, and has no ``_values``: a difference
        # behind it, ``cutlass.Uint64(i) - 3``, wraps below 0.
        return wraps_between_lanes(node.args[0], chunk, depth + 1)
    # A quotient or a remainder: it has a form where its operands do not.
    return False


def compared_values_wrap(sides: tuple[ast.expr, ast.expr], chunk: LaneChunk) -> bool:
    """Whether a wrap may fall between two lanes of a chunk in one of the
    ``sides`` of a comparison (``wraps_between_lanes``).  An unsigned side may
    make the other one unsigned too: in the first lane, ``index - 3 < bound``
    compares ``2**32 - 3`` where ``bound`` is a ``cutlass.Uint32`` and the index
    has 32 bits.  Every value may be unsigned but the index, whose type is known,
    and literals."""
    if not all(_is_sum_of_index(side, chunk) for side in sides):
        chunk = dataclasses.replace(chunk, unsigned=True)
    return any(wraps_between_lanes(side, chunk) for side in sides)


@_once(unknown=False)
def _is_sum_of_index(node: ast.expr, chunk: LaneChunk, depth: int = 0) -> bool:
    """Whether ``node`` is a sum or product of the index and literals."""
    if depth > _MAX_DEPTH:
        return False
    if isinstance(node, ast.Name):
        definition = chunk.definitions.get(node.id)
        return node.id == chunk.index or (
            definition is not None and _is_sum_of_index(definition, chunk, depth + 1)
        )
    if isinstance(node, ast.Constant):
        return True
    parts = _arithmetic(node, chunk)
    return parts is not None and all(
        _is_sum_of_index(operand, chunk, depth + 1) for operand in parts[1]
    )


def contiguous_lanes(node: ast.AST, chunk: LaneChunk) -> bool:
    """Whether the lanes take consecutive values from a multiple of V."""
    return lane_form(node, chunk) == (1, 0, chunk.width)


@_once(unknown=False)
def one_value(node: ast.AST, chunk: LaneChunk, depth: int = 0) -> bool:
    """Whether ``node`` holds one value for the chunk, and reads the index only
    in quotients ``(index + k) // d`` of multiples of V, as the row of a
    de-linearized ``[e // d, e % d]`` subscript does.  A pure operation of such
    values is one.  ``(i - i) * 16`` is one value too, but not of this kind."""
    if depth > _MAX_DEPTH:
        return False
    if not _reads_index(node, chunk, depth):
        return True
    quotient = False
    operands: list[ast.expr]
    if isinstance(node, ast.Name):
        definition = chunk.definitions.get(node.id)
        return definition is not None and one_value(definition, chunk, depth + 1)
    if isinstance(node, ast.BinOp):
        operands = [node.left, node.right]
        quotient = isinstance(node.op, ast.FloorDiv)
    elif isinstance(node, ast.Call) and not node.keywords:
        name = call_path_str(node.func)
        if name not in _PURE_CALLS:
            return False
        operands = node.args
        quotient = name == "operator.floordiv" and len(operands) == 2
    elif isinstance(node, ast.UnaryOp):
        operands = [node.operand]
    elif isinstance(node, ast.BoolOp):
        operands = node.values
    elif isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
    elif isinstance(node, ast.IfExp):
        operands = [node.test, node.body, node.orelse]
    else:
        return False
    if quotient and lane_form(operands[0], chunk, depth + 1) == (1, 0, chunk.width):
        # A chunk never crosses a multiple of ``d``, of either sign.
        if lane_form(node, chunk, depth) is not None:
            return True
    return all(one_value(operand, chunk, depth + 1) for operand in operands)


def chunk_constant(
    node: ast.AST, definitions: Mapping[str, ast.expr], depth: int = 0
) -> int | None:
    """The integer constant ``node`` spells, through integer casts and
    ``definitions``."""
    while depth <= _MAX_DEPTH:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name) and node.id in definitions:
            node = definitions[node.id]
        elif (
            isinstance(node, ast.Call)
            and not node.keywords
            and len(node.args) == 1
            and call_path_str(node.func) in INTEGER_CASTS
        ):
            node = node.args[0]
        else:
            return None
        depth += 1
    return None


def reads_name(node: ast.AST, name: str, definitions: Mapping[str, ast.expr]) -> bool:
    """Whether ``node`` reads ``name``, through ``definitions``."""
    return _reads_index(node, LaneChunk(name, 1, definitions))


@_once(unknown=True)
def _reads_index(node: ast.AST, chunk: LaneChunk, depth: int = 0) -> bool:
    """Whether ``node`` reads a lane's index.  A name in a cycle may: ``a = a +
    1`` says nothing of the value that ``a`` had before."""
    if depth > _MAX_DEPTH:
        return True
    if isinstance(node, ast.Name):
        if node.id == chunk.index:
            return True
        definition = chunk.definitions.get(node.id)
        return definition is not None and _reads_index(definition, chunk, depth + 1)
    return any(
        _reads_index(child, chunk, depth)
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    )


def one_truth(node: ast.AST, chunk: LaneChunk, depth: int = 0) -> bool:
    """Whether the condition ``node`` has one value for the chunk: a comparison that
    has (``one_comparison``), or any combination of such with ``and``, ``or``,
    ``xor`` and ``not``.  Not followed: ``(r >= 512) == 0``, as ``~`` is lowered."""
    if depth > _MAX_DEPTH:
        return False
    if not _reads_index(node, chunk, depth):
        return True
    parts: list[ast.expr] = []
    if isinstance(node, ast.Name):
        definition = chunk.definitions.get(node.id)
        parts = [] if definition is None else [definition]
    elif isinstance(node, ast.Compare) and len(node.ops) == 1:
        # A chained compare (``i < 16 < 32``) is no one bound.
        op = _operator(node.ops[0])
        return one_comparison(node.left, op, node.comparators[0], chunk)
    elif isinstance(node, ast.Call) and not node.keywords:
        name = call_path_str(node.func)
        if name in COMPARISON_CALLS and len(node.args) == 2:
            left, right = node.args
            return one_comparison(left, COMPARISON_CALLS[name], right, chunk)
        parts = node.args if name in _TRUTH_CALLS else []
    elif isinstance(node, ast.BoolOp):
        parts = node.values
    elif isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)
    ):
        parts = [node.left, node.right]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.Invert)):
        parts = [node.operand]
    return bool(parts) and all(one_truth(part, chunk, depth + 1) for part in parts)


def one_comparison(
    left: ast.expr, op: type[ast.cmpop], right: ast.expr, chunk: LaneChunk
) -> bool:
    """Whether ``left op right`` holds for every lane of a chunk exactly when it
    holds at its first lane: of two sides that no lane changes (``i // 256 <
    16``) or that move alike (``i + 3 < i + 5``), or where the difference of
    the sides steps by one over the chunk and no lane but the first reaches the
    value at which the comparison turns: 0 for ``<`` and ``>=`` (``r < 512``),
    1 for ``<=`` and ``>`` (``r <= 511``).  Neither side may wrap between two
    lanes (``compared_values_wrap``)."""
    if chunk.plain == "row":
        if op in (ast.Gt, ast.LtE):
            left, op, right = right, _MIRRORED[op], left
        width = chunk.width
        return (
            op in (ast.Lt, ast.GtE)
            and lane_form(left, chunk) == (1, 0, width)
            and lane_form(right, chunk) == (0, 0, width)
            and not compared_values_wrap((left, right), chunk)
        )
    if one_value(left, chunk) and one_value(right, chunk):
        return True
    if compared_values_wrap((left, right), chunk):
        return False
    difference = ast.BinOp(left=left, op=ast.Sub(), right=right)
    form = lane_form(difference, chunk)
    if form is not None and chunk.plain:
        if form.step >= 0 and form.modulus and _is_sum_of_index(difference, chunk):
            # ``i + 3 < 67``: such a mask had its packets at any address.
            form = lane_form(difference, dataclasses.replace(chunk, plain=""))
        elif form.step == 0:
            return False
    if form is not None and form.step == -1:
        form, op = _scaled(form, -1, chunk.width), _MIRRORED.get(op, op)
    if form is None or form.step == 0:
        return form is not None
    # ``i == 16`` holds in one lane of the chunk at most.
    return op in _TURNS_AT and form == (1, _TURNS_AT[op], chunk.width)
