"""Convert to bfloat, without rounding, the floats that are bfloat values.

A lane copy converts a float to bfloat through ``helion_bf16_cast``
(``lane_fold._round_bf16_cast``): an integer round to nearest even, since
Metal miscompiles its own conversion in lane copies and flushes subnormals.
A kernel that emulates bf16 precision (Inductor's ``emulate_precision_casts``)
converts many values that are bfloat values already: a bfloat load widened
to float, a select of two such floats, a test's 0 or 1::

    v_0 = static_cast(float, load)  # load: a bfloat element
    v_1 = helion_bf16_cast(static_cast(float, v_0))  # rounds load to itself
    v_2 = static_cast(float, v_1)
    t = v_2 if c else v_4  # v_4 widens a bfloat v_3
    v_5 = helion_bf16_cast(static_cast(float, t))  # rounds t to itself

The Metal compiler does not see that the rounding returns such a value, and
its ten or so integer operations add up: a softmax over bf16 rows of 512 with
a dropout mask spent about a fifth of its time on them, where eight of its
twelve conversions an element round values that are bfloat values.  Each
such conversion takes the bfloat value instead (:meth:`_Bfloats.of`), built
from the bfloat operands the float came from: ``v_1 = load``; a select, a
negation or a bool as bits, ``as_type<bfloat>(c ? as_type<ushort>(v_1) :
as_type<ushort>(v_3))``.  Metal selects and negates bfloat values in float,
which flushes subnormals, and folds a narrowing of a float's bits
(``helion_bf16_trunc``) into the widening before it, which flushes them
too; copies and bits keep them, as the rounding does (a masked load selects
its element's bits, ``msl_ast_walker.BF16_MASKED_LOAD_PREAMBLE``).  A
signaling NaN keeps its bits too, where the rounding set its quiet bit.
"""

from __future__ import annotations

import ast
import collections
import copy
import math
import struct
from typing import TYPE_CHECKING
from typing import TypeGuard

from .lane_fold import BF16_CAST
from .lane_fold import BF16_TRUNC
from .lane_fold import MASKED_LOAD
from .lane_fold import load_mask_other
from .lane_fold import pointer_base
from .lane_fold import tl_load
from .mpp_matmul import assigned_names

if TYPE_CHECKING:
    from collections.abc import Mapping

#: How many nested expressions, definitions followed included, a conversion
#: is followed through; past them it rounds as before, and the walk stays
#: well inside Python's recursion limit.
_FOLLOWED_DEPTH = 200

#: The most AST nodes a conversion's replacement may hold: each name's bits
#: are copied where the name is used, so a chain of selects that each use a
#: name twice would grow exponentially.  Past it the conversion rounds.
_MAX_NODES = 64

#: The masked-off values a masked load of a bool element may take for its
#: value to stay a 0 or 1; a bfloat element's may be any integer.
_BOOL_OTHERS = frozenset({0, 1})


def convert_exact_bf16_casts(
    stmts: list[ast.stmt],
    bfloat_buffers: frozenset[str],
    bool_buffers: frozenset[str],
) -> list[ast.stmt]:
    """``stmts`` with each ``helion_bf16_cast`` of a float that is a bfloat
    value replaced by that value (the module docstring).  ``bfloat_buffers``
    and ``bool_buffers`` are the tensors whose elements are bfloat and
    bool."""
    root = ast.Module(body=list(stmts), type_ignores=[])
    stores = collections.Counter(
        name for node in ast.walk(root) for name in assigned_names(node)
    )
    # The value of each name assigned once: a name assigned again (a loop's
    # carry, a name an element loop binds again) or not at all (a parameter
    # of the launch) is followed no further.
    defs = {
        s.targets[0].id: s.value
        for s in ast.walk(root)
        if isinstance(s, ast.Assign)
        and len(s.targets) == 1
        and isinstance(s.targets[0], ast.Name)
        and stores[s.targets[0].id] == 1
    }
    bfloats = _Bfloats(defs, bfloat_buffers, bool_buffers)
    # Built from the kernel as it is, before any replacement.
    values = {
        id(node): value
        for node in ast.walk(root)
        if _is_bf16_cast(node) and (value := bfloats.of(node.args[0])) is not None
    }
    if not values:
        return stmts
    return [_Replace(values).visit(stmt) for stmt in root.body]


def _is_bf16_cast(node: ast.AST) -> TypeGuard[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == BF16_CAST
        and len(node.args) == 1
        and not node.keywords
    )


class _Replace(ast.NodeTransformer):
    def __init__(self, values: Mapping[int, ast.expr]) -> None:
        self.values = values

    def visit_Call(self, node: ast.Call) -> ast.AST:
        value = self.values.get(id(node))
        if value is not None:
            return ast.copy_location(value, node)
        return self.generic_visit(node)


class _Bfloats:
    """The bfloat values of float expressions, built from their bfloat
    operands as bits; each name's built once."""

    def __init__(
        self,
        defs: Mapping[str, ast.expr],
        bfloat_buffers: frozenset[str],
        bool_buffers: frozenset[str],
    ) -> None:
        self.defs = defs
        self.bfloat_buffers = bfloat_buffers
        self.bool_buffers = bool_buffers
        self.names: dict[str, ast.expr | None] = {}

    def of(self, node: ast.expr) -> ast.expr | None:
        """A bfloat expression with ``node``'s value, None where there is
        none: a bfloat name itself, else its bits (:meth:`bits`) as
        bfloat."""
        bits = self.bits(node, 0, followed=False)
        if bits is None:
            return None
        if (name := _bits_name(bits)) is not None:
            return name
        return _call("as_type", _name("bfloat"), bits)

    def bits(self, node: ast.expr, depth: int, *, followed: bool) -> ast.expr | None:
        """A ushort expression of the bits of ``node``'s bfloat value, None
        where there is none: of a bfloat name, the name's bits; a float cast
        of a bfloat value, the value's; a select of two, the select of their
        bits; a float's negation, the bits with the sign flipped; a bool, the
        bits of 1 or 0; a constant bfloat holds, its bits.

        ``followed``: ``node`` is a name's definition, which the bits
        evaluate where the conversion is: a test they copy may read only
        names assigned once, whose values are the same there."""
        if depth >= _FOLLOWED_DEPTH:
            return None
        depth += 1
        if isinstance(node, ast.Name):
            return self._name_bits(node.id, depth)
        if _is_test(node):
            return self._bool_bits(node, followed)
        if isinstance(node, ast.Constant):
            held = _bf16_value(node.value)
            return None if held is None else _literal_bits(held)
        if isinstance(node, ast.IfExp):
            if followed and not self._stable(node.test):
                return None
            body = self.bits(node.body, depth, followed=followed)
            orelse = self.bits(node.orelse, depth, followed=followed)
            if body is None or orelse is None:
                return None
            return _bounded(
                ast.IfExp(test=copy.deepcopy(node.test), body=body, orelse=orelse)
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self._negated_bits(node.operand, depth, followed)
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and not node.keywords
        ):
            return None
        if node.func.id == "float" and len(node.args) == 1:
            (arg,) = node.args
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                # ``float('-inf')``: an infinity or NaN, which bfloat holds.
                held = float(arg.value)
                return _literal_bits(held) if not math.isfinite(held) else None
            return self.bits(arg, depth, followed=followed)
        if (
            node.func.id == "static_cast"
            and len(node.args) == 2
            and self._is_float_type(node.args[0])
        ):
            return self.bits(node.args[1], depth, followed=followed)
        return None

    def _negated_bits(
        self, operand: ast.expr, depth: int, followed: bool
    ) -> ast.expr | None:
        """The bits of ``-operand`` for a float or bfloat operand, its sign
        flipped; None for any other, which may negate as an integer (``-0``
        and ``-false`` are 0).  A literal folds."""
        if isinstance(operand, ast.Constant):
            value = operand.value
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return None
            held = _bf16_value(-value)
            return None if held is None else _literal_bits(held)
        if not self._is_float(operand, depth):
            return None
        bits = self.bits(operand, depth, followed=followed)
        if bits is None:
            return None
        flipped = ast.BinOp(left=bits, op=ast.BitXor(), right=ast.Constant(0x8000))
        return _bounded(_call("static_cast", _name("ushort"), flipped))

    def _is_float(self, node: ast.expr, depth: int) -> bool:
        """Whether ``node`` is a float or a bfloat: a float cast, or a name
        assigned one or a bfloat value, followed no deeper than
        :data:`_FOLLOWED_DEPTH`."""
        if depth >= _FOLLOWED_DEPTH:
            return False
        if isinstance(node, ast.Name):
            value = self.defs.get(node.id)
            return value is not None and (
                self._is_bfloat(value) or self._is_float(value, depth + 1)
            )
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            return False
        if node.func.id == "float" and len(node.args) == 1:
            return True
        return (
            node.func.id == "static_cast"
            and len(node.args) == 2
            and self._is_float_type(node.args[0])
        )

    def _bool_bits(self, test: ast.expr, followed: bool) -> ast.expr | None:
        """The bits of bfloat 1 or 0 by a bool ``test``."""
        if followed and not self._stable(test):
            return None
        one = ast.IfExp(
            test=copy.deepcopy(test),
            body=ast.Constant(value=0x3F80),
            orelse=ast.Constant(value=0),
        )
        return _bounded(_call("static_cast", _name("ushort"), one))

    def _stable(self, node: ast.expr) -> bool:
        """Whether every name ``node`` reads is assigned once: its value is
        the same wherever the bits evaluate it."""
        return all(n.id in self.defs for n in ast.walk(node) if isinstance(n, ast.Name))

    def _is_float_type(self, node: ast.expr) -> bool:
        """Whether ``node`` names float: ``float``, or the ``decltype`` of a
        name assigned a float cast (``static_cast(decltype(v_2), -v_2)``)."""
        if isinstance(node, ast.Name):
            return node.id == "float"
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "decltype"
            and len(node.args) == 1
            and isinstance(name := node.args[0], ast.Name)
        ):
            return False
        value = self.defs.get(name.id)
        return (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "static_cast"
            and len(value.args) == 2
            and isinstance(value.args[0], ast.Name)
            and value.args[0].id == "float"
        )

    def _name_bits(self, name: str, depth: int) -> ast.expr | None:
        if name not in self.defs:
            return None
        if name not in self.names:
            self.names[name] = None  # a cycle has no bfloat value
            value = self.defs[name]
            if self._is_bfloat(value):
                built = _call("as_type", _name("ushort"), _name(name))
            elif self._is_bool(value):
                built = self._bool_bits(_name(name), followed=False)
            else:
                built = self.bits(value, depth, followed=True)
            self.names[name] = built
        built = self.names[name]
        return None if built is None else copy.deepcopy(built)

    def _is_bfloat(self, node: ast.expr) -> bool:
        """Whether ``node``'s value is a bfloat: a bfloat element
        (:meth:`_loads`), a conversion to bfloat or a bfloat constant."""
        if self._loads(node, self.bfloat_buffers, None):
            return True
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            return False
        if node.func.id in (BF16_CAST, BF16_TRUNC, "bfloat"):
            return True
        return (
            node.func.id == "static_cast"
            and len(node.args) == 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "bfloat"
        )

    def _is_bool(self, node: ast.expr) -> bool:
        """Whether ``node``'s value is a bool: a test or a bool element, a
        masked one's other value 0 or 1."""
        return _is_test(node) or self._loads(node, self.bool_buffers, _BOOL_OTHERS)

    @staticmethod
    def _loads(
        node: ast.expr, buffers: frozenset[str], others: frozenset[int] | None
    ) -> bool:
        """Whether ``node`` reads an element of one of ``buffers`` as it is:
        a scalar tensor's element, ``idx[0]``; an unmasked ``tl.load``; or a
        masked one, under its mask or through ``_helion_masked``, with an
        integer masked-off value (one of ``others`` unless None), whose
        select keeps a bfloat element's type and bits
        (``msl_ast_walker.BF16_MASKED_LOAD_PREAMBLE``).  A float masked-off
        value makes the select float."""
        if isinstance(node, ast.Subscript):
            value = node.value
            return isinstance(value, ast.Name) and value.id in buffers
        other: ast.expr | None = None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == MASKED_LOAD
            and len(node.args) == 3
            and not node.keywords
        ):
            node, other = node.args[0], node.args[2]
            load = tl_load(node)
            if load is None or load_mask_other(load) is not None:
                return False
        else:
            load = tl_load(node)
            if load is None:
                return False
            if (masked := load_mask_other(load)) is not None:
                other = masked[1]
                if other is None:
                    return False
        if other is not None and not (
            isinstance(other, ast.Constant)
            and type(other.value) in (bool, int)
            and (others is None or other.value in others)
        ):
            return False
        return pointer_base(load.args[0]) in buffers


def _is_test(node: ast.expr) -> bool:
    """Whether ``node`` is a bool: a comparison, a logical operation or a
    conversion to bool."""
    if isinstance(node, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "static_cast"
        and len(node.args) == 2
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "bool"
    )


def _bounded(bits: ast.expr) -> ast.expr | None:
    """``bits``, or None past :data:`_MAX_NODES` nodes."""
    return bits if sum(1 for _ in ast.walk(bits)) <= _MAX_NODES else None


def _bits_name(bits: ast.expr) -> ast.Name | None:
    """The bfloat name whose bits ``bits`` reads, ``as_type(ushort, n)``."""
    if (
        isinstance(bits, ast.Call)
        and isinstance(bits.func, ast.Name)
        and bits.func.id == "as_type"
        and len(bits.args) == 2
        and isinstance(bits.args[1], ast.Name)
    ):
        return bits.args[1]
    return None


def _literal_bits(value: float) -> ast.expr:
    """The bits of the bfloat that holds ``value``."""
    (single,) = struct.unpack("<I", struct.pack("<f", value))
    return _call("static_cast", _name("ushort"), ast.Constant(value=single >> 16))


def _name(name: str) -> ast.Name:
    return ast.Name(id=name, ctx=ast.Load())


def _call(func: str, *args: ast.expr) -> ast.Call:
    return ast.Call(func=_name(func), args=list(args), keywords=[])


def _bf16_value(value: object) -> float | None:
    """The literal ``value`` as a float, where bfloat holds it exactly as a
    normal value or a zero: FP32 holds it, with the low 16 bits of its bits
    zero; else None.  An infinity or NaN is no literal here
    (``float('inf')`` is a call)."""
    if not isinstance(value, (bool, int, float)):
        return None
    try:
        (single,) = struct.unpack("<f", struct.pack("<f", value))
    except OverflowError:
        return None
    if single != value:
        return None  # not FP32, or NaN
    if single != 0.0 and abs(single) < 2.0**-126:
        return None  # subnormal
    if struct.unpack("<I", struct.pack("<f", single))[0] & 0xFFFF:
        return None
    return single
