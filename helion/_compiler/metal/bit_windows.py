"""Read a lane's run of packed codes from one window of words.

A kernel that packs codes of ``b`` bits little-endian into a tensor of
``W``-bit words (``W`` = 8 or 16) reads the code at bit ``X`` of a row from
the word that holds its first bit and the next one, which the code straddles
where ``X % W + b > W`` (a 5-bit code 4 times in 16, a 6-bit code 2 in 8)::

    lo = t[row + X // W]
    hi = t[row + min(X // W + 1, C)]  # or t[row + X // W + 1]
    q = ((zext(lo) | (zext(hi) << W)) >> (X % W)) & (2**b - 1)

``(zext(lo) | (zext(hi) << W)) >> (X % W)`` holds the row's bits from ``X`` on,
so ``q`` is the row's bits ``[X, X + b)``.  The elements a lane holds of a
register operand (``mpp_registers``) or of a computed operand on the 16x16
fragment atom (``fragment_mma``) read codes at adjacent K positions, at
bits ``X_0 + c_j`` for constants ``c_j``.  Where the fold can't reduce ``X_0 //
W`` and ``X_0 % W`` (an M5 lane's 4 adjacent K positions start at a multiple
of 4, 20 or 24 bits apart for 5- or 6-bit codes), every element pays a
division, a remainder, two loads and a variable shift.  The run's codes lie
within the row's bits ``[X_0, X_0 + c_max + b)``, which the ``n = ceil((s +
c_max + b) / W)`` words from word ``X_0 // W`` hold, ``s`` the most ``X_0 % W``
takes over the facts: the run loads them once into a window shifted right by
``X_0 % W`` (:func:`window_lines`), and each element's code is ``(window >>
c_j) & (2**b - 1)`` (:func:`window_code`).

The window loads no word before the first code's ``lo`` or past the last
code's ``hi``, and those two as the codes load them: its first is the first
code's ``lo``; a word past the last code's ``lo`` (one at most, or the run
keeps its loads) is that code's ``hi``, clamped as it is.  A run too wide
for a ``ulong`` whose first bit's offset in a 32-bit word the facts fix (a
lane's run in a 16x16 fragment run's lane order) loads instead the 32-bit
words that hold its bits, once each, which its codes read at constant
words and shifts (:func:`_array_window`).  A word between
codes that aren't adjacent, which no code reads, lies between words they
read, inside the row.  Where
the codes clamp ``hi``, a word may be one code's ``hi`` and another lane's
code's ``lo``, read clamped and unclamped: the facts prove that no code's
``lo`` lies past ``C``, so both read the same word.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
from fractions import Fraction
import itertools
import math
from typing import TYPE_CHECKING
from typing import cast

from .affine_fold import FLOOR_DIVIDE
from .affine_fold import REMAINDER
from .affine_fold import Affine
from .affine_fold import evaluate
from .affine_fold import render
from .affine_fold import value_range
from .lane_fold import MASKED_LOAD
from .lane_fold import load_mask_other
from .lane_fold import tl_load
from .mpp_matmul import BIND
from .mpp_matmul import call_name
from .mpp_matmul import names_read

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

    from .affine_fold import Fact
    from .msl_ast_walker import EmitState
    from .operand_elements import ElementBody

#: A word type's bits, whether its integer conversion is signed, and its
#: unsigned type, by the MSL type of the tensor's elements.
_WORDS = {
    "short": (16, True, "ushort"),
    "ushort": (16, False, "ushort"),
    "char": (8, True, "uchar"),
    "uchar": (8, False, "uchar"),
}
#: The widest window: a ``ulong``.
_WINDOW_BITS = 64


@dataclasses.dataclass(frozen=True)
class _Floor:
    """The index ``base + bit // width``."""

    base: Affine
    bit: Affine
    width: int


@dataclasses.dataclass(frozen=True)
class _Next:
    """The index ``base + min(bit // width + 1, clamp)``, or ``base + bit //
    width + 1`` without a clamp."""

    base: Affine
    bit: Affine
    width: int
    clamp: Affine | None


@dataclasses.dataclass(frozen=True)
class _Rem:
    """``bit % width``."""

    bit: Affine
    width: int


@dataclasses.dataclass(frozen=True)
class _Load:
    """A word of ``tensor`` read at ``index``, as the tensor's type."""

    tensor: str
    index: _Floor | _Next


@dataclasses.dataclass(frozen=True)
class _Word:
    """A loaded word converted to an integer: zero-extended, or
    sign-extended from a signed type."""

    load: _Load
    zext: bool


@dataclasses.dataclass(frozen=True)
class _High:
    """A zero-extended word shifted left by its width."""

    load: _Load


@dataclasses.dataclass(frozen=True)
class _Pair:
    """``zext(lo) | (zext(hi) << W)`` of a word and the next."""

    lo: _Load
    hi: _Load


@dataclasses.dataclass(frozen=True)
class _Stream:
    """A pair shifted right by its first word's bit: the row's bits from
    ``bit`` on; or, folded, by the constant ``shift`` from a word that
    starts at ``bit``."""

    pair: _Pair
    shift: int | None = None


@dataclasses.dataclass(frozen=True)
class _Single:
    """A single word shifted right by its bit's offset (or constant ``shift``
    when folded), for non-straddling packed codes such as 4-bit nibbles."""

    load: _Load
    shift: int | None = None


@dataclasses.dataclass(frozen=True)
class _Clamped:
    """A folded next word's index ``base + min(value, clamp)``: the word
    after the one at ``base + value - 1``."""

    value: Affine
    clamp: Affine
    base: Affine


@dataclasses.dataclass(frozen=True)
class Code:
    """A packed code an element's statement ``name = ...`` computes: bits
    ``[bit, bit + bits)`` of the row of ``tensor`` (words of ``width`` bits,
    ``word`` their unsigned type) whose first word is ``row``, read from the
    word holding its first bit and the next, that one's index clamped to
    ``clamp`` (row-relative; None: unclamped)."""

    name: str
    tensor: str
    word: str
    width: int
    row: Affine
    bit: Affine
    bits: int
    clamp: Affine | None
    single_word: bool = False


def _uncast(node: ast.expr) -> ast.expr:
    """``x`` of ``static_cast(T, x)`` where ``T`` is ``int`` or the type of
    ``c10.metal.min``'s operands' sum (``decltype(a + b)``), which it takes
    them through."""
    while (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "static_cast"
        and len(node.args) == 2
        and (
            ast.unparse(node.args[0]) == "int"
            or ast.unparse(node.args[0]).startswith("decltype(")
        )
    ):
        node = node.args[1]
    return node


def _broadcast(node: ast.Subscript) -> bool:
    """Whether a subscript only reshapes (``v[None, :]``)."""
    index = node.slice
    elts = index.elts if isinstance(index, ast.Tuple) else [index]
    return bool(elts) and all(
        (isinstance(e, ast.Slice) and e.lower is None and e.upper is None)
        or (isinstance(e, ast.Constant) and e.value is None)
        for e in elts
    )


class _Finder:
    """The symbolic values of an element's statements (:func:`find_codes`)."""

    def __init__(
        self,
        env: Mapping[str, object],
        facts: dict[str, Fact],
        types: Mapping[str, str],
        folded: bool = False,
    ) -> None:
        self.folded = folded
        # The fold's affine values, and those of the names the fold leaves
        # but the finder resolves (a select on a mask that always holds).
        self.env = dict(env)
        # Gains the facts of the floor terms its values hold.
        self.facts = facts
        self.types = types
        self.values: dict[str, object] = {}

    def affine(self, node: ast.expr) -> Affine | None:
        return evaluate(node, self.env, self.facts)

    def __call__(self, node: ast.expr) -> object:
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            # A mask that holds at every element (``fragment_mma.whole_masks``).
            return node.value
        value = self.affine(node)
        if value is not None:
            return value
        if (resolved := self._resolved(node)) is not node:
            return self(resolved)
        if isinstance(node, ast.Name):
            return self.values.get(node.id)
        if isinstance(node, ast.Subscript) and _broadcast(node):
            return self(node.value)
        if isinstance(node, ast.IfExp):
            test = self.truth(node.test)
            return None if test is None else self(node.body if test else node.orelse)
        if isinstance(node, ast.Call):
            return self._call(node)
        if isinstance(node, ast.BinOp):
            return self._binop(node)
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return self.truth(node)
        return None

    def _resolved(self, node: ast.expr) -> ast.expr:
        """*node* with each condition nested in it that holds everywhere, or
        nowhere (:meth:`truth`), replaced by its branch: a masked load's
        address moves only its masked positions
        (``msl_ast_walker.select_masked_loads``), ``(m ? n : 0) * w + k``;
        *node* itself where none is known or nested."""
        if isinstance(node, ast.IfExp) or not any(
            isinstance(n, ast.IfExp) for n in ast.walk(node)
        ):
            return node
        known = False
        truth = self.truth

        class Resolve(ast.NodeTransformer):
            def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
                nonlocal known
                self.generic_visit(node)
                test = truth(node.test)
                if test is None:
                    return node
                known = True
                return node.body if test else node.orelse

        resolved = Resolve().visit(copy.deepcopy(node))
        return resolved if known else node

    def truth(self, node: ast.expr) -> bool | None:
        """Whether a condition holds at every position the facts allow
        (True), at none (False), or None where that isn't known; a tile
        mask over whole tiles holds at every element (True)."""
        if isinstance(node, ast.Constant) and isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name):
            value = self.values.get(node.id)
            return value if isinstance(value, bool) else None
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            parts = [self.truth(v) for v in node.values]
            return False if False in parts else None if None in parts else True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
            parts = [self.truth(node.left), self.truth(node.right)]
            return False if False in parts else None if None in parts else True
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            a, b = self.affine(node.left), self.affine(node.comparators[0])
            if a is None or b is None:
                return None
            op = node.ops[0]
            # b - a against 0: a < b is 0 < b - a.
            lo, hi = value_range(b + a.scale(Fraction(-1)), self.facts)
            if isinstance(op, (ast.Gt, ast.GtE)):
                lo, hi = (None if hi is None else -hi), (None if lo is None else -lo)
            strict = isinstance(op, (ast.Lt, ast.Gt))
            if not isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                return None
            if lo is not None and (lo > 0 if strict else lo >= 0):
                return True
            if hi is not None and (hi <= 0 if strict else hi < 0):
                return False
        return None

    def _call(self, node: ast.Call) -> object:
        callee = ast.unparse(node.func)
        if callee in (FLOOR_DIVIDE, REMAINDER):
            bit = self.affine(node.args[0])
            width = self.affine(node.args[1])
            if bit is None or width is None or width.constant not in (8, 16):
                return None
            if callee == REMAINDER:
                return _Rem(bit, width.constant)
            return _Floor(Affine.of(0), bit, width.constant)
        if callee == "c10.metal.min" and len(node.args) == 2:
            a, b = (self(_uncast(arg)) for arg in node.args)
            for index, clamp in ((a, b), (b, a)):
                if (
                    isinstance(index, _Floor)
                    and index.base == Affine.of(1)
                    and isinstance(clamp, Affine)
                ):
                    return _Next(Affine.of(0), index.bit, index.width, clamp)
            if self.folded and isinstance(a, Affine) and isinstance(b, Affine):
                if b.constant is not None:
                    return _Clamped(a, b, Affine.of(0))
                if a.constant is not None:
                    return _Clamped(b, a, Affine.of(0))
            return None
        if callee == MASKED_LOAD and len(node.args) == 3:
            # A load made unconditional, then selected: its own value where
            # its mask holds everywhere.
            return self(node.args[0]) if self.truth(node.args[1]) else None
        if callee == "static_cast" and len(node.args) == 2:
            target = ast.unparse(node.args[0])
            value = self(node.args[1])
            if isinstance(value, _Load) and target == "int":
                return _Word(value, not _WORDS[self.types[value.tensor]][1])
            if isinstance(value, (_Floor, _Next, _Rem, _Clamped)) and target == "int":
                return value
            return None
        if (load := tl_load(node)) is not None and (
            (masked := load_mask_other(load)) is None or self.truth(masked[0])
        ):
            ptr = load.args[0]
            if not (
                isinstance(ptr, ast.BinOp)
                and isinstance(ptr.op, ast.Add)
                and isinstance(ptr.left, ast.Name)
                and self.types.get(ptr.left.id) in _WORDS
            ):
                return None
            index = self(ptr.right)
            tensor = ptr.left.id
            width = _WORDS[self.types[tensor]][0]
            if isinstance(index, (_Floor, _Next)):
                if index.width != width:
                    return None
                return _Load(tensor, index)
            if self.folded and isinstance(index, Affine):
                # A word at a folded index, from the tensor's start.
                return _Load(
                    tensor, _Floor(Affine.of(0), index.scale(Fraction(width)), width)
                )
            if self.folded and isinstance(index, _Clamped):
                bit = (index.value + Affine.of(-1)).scale(Fraction(width))
                return _Load(tensor, _Next(index.base, bit, width, index.clamp))
        return None

    def _binop(self, node: ast.BinOp) -> object:
        left, right = self(node.left), self(node.right)
        op = node.op
        if isinstance(op, ast.Add):
            for index, offset in ((left, right), (right, left)):
                if isinstance(offset, Affine) and isinstance(
                    index, (_Floor, _Next, _Clamped)
                ):
                    return dataclasses.replace(index, base=index.base + offset)
            return None
        if isinstance(op, ast.Mult):
            for index, factor in ((left, right), (right, left)):
                if isinstance(factor, Affine) and factor.constant == 1:
                    if isinstance(index, (_Floor, _Next, _Clamped)):
                        return index
                    return None
            return None
        if isinstance(op, ast.BitAnd):
            for value, mask in ((left, right), (right, left)):
                bits = _mask_bits(mask)
                if bits is None:
                    continue
                if isinstance(value, _Word):
                    width = _WORDS[self.types[value.load.tensor]][0]
                    if bits == width:
                        return _Word(value.load, True)
                    if (
                        self.folded
                        and bits < width
                        and isinstance(value.load.index, _Floor)
                        and _residues(
                            value.load.index.bit, value.load.index.width, self.facts
                        )
                        == [0]
                    ):
                        return self._single_code(_Single(value.load, 0), bits)
                    return None
                if isinstance(value, _Single):
                    return self._single_code(value, bits)
                if isinstance(value, _Stream):
                    return self._code(value, bits)
            return None
        if isinstance(op, ast.LShift):
            if (
                isinstance(left, _Word)
                and left.zext
                and isinstance(right, Affine)
                and right.constant == _WORDS[self.types[left.load.tensor]][0]
            ):
                return _High(left.load)
            return None
        if isinstance(op, ast.BitOr):
            for lo, hi in ((left, right), (right, left)):
                if isinstance(lo, _Word) and lo.zext and isinstance(hi, _High):
                    pair = _pair(lo.load, hi.load)
                    if pair is not None:
                        return pair
            return None
        if isinstance(op, ast.RShift):
            if (
                isinstance(left, _Pair)
                and isinstance(right, _Rem)
                and isinstance(left.lo.index, _Floor)
                and right.bit == left.lo.index.bit
                and right.width == left.lo.index.width
            ):
                return _Stream(left)
            if (
                self.folded
                and isinstance(left, _Pair)
                and isinstance(right, Affine)
                and right.constant is not None
                and isinstance(left.lo.index, _Floor)
                and 0 <= right.constant < left.lo.index.width
                and _residues(left.lo.index.bit, left.lo.index.width, self.facts) == [0]
            ):
                return _Stream(left, right.constant)
            if (
                isinstance(left, _Word)
                and isinstance(right, _Rem)
                and isinstance(left.load.index, _Floor)
                and right.bit == left.load.index.bit
                and right.width == left.load.index.width
            ):
                return _Single(left.load)
            if (
                self.folded
                and isinstance(left, _Word)
                and isinstance(right, Affine)
                and right.constant is not None
                and isinstance(left.load.index, _Floor)
                and 0 <= right.constant < left.load.index.width
                and _residues(left.load.index.bit, left.load.index.width, self.facts)
                == [0]
            ):
                return _Single(left.load, right.constant)
            return None
        return None

    def _code(self, stream: _Stream, bits: int) -> Code | None:
        lo, hi = stream.pair.lo, stream.pair.hi
        assert isinstance(lo.index, _Floor) and isinstance(hi.index, _Next)
        width, _, word = _WORDS[self.types[lo.tensor]]
        # The pair holds at least W + 1 bits from the code's first bit on.
        if bits > width + 1:
            return None
        bit = lo.index.bit
        if stream.shift is not None:
            bit = bit + Affine.of(stream.shift)
        return Code(
            "",
            lo.tensor,
            word,
            width,
            _normal(lo.index.base),
            _normal(bit),
            bits,
            None if hi.index.clamp is None else _normal(hi.index.clamp),
        )

    def _single_code(self, single: _Single, bits: int) -> Code | None:
        lo = single.load
        assert isinstance(lo.index, _Floor)
        width, _, word = _WORDS[self.types[lo.tensor]]
        if bits >= width:
            return None
        if single.shift is None:
            residues = _residues(lo.index.bit, width, self.facts)
            if not residues or max(residues) + bits > width:
                return None
            bit = lo.index.bit
        else:
            if single.shift + bits > width:
                return None
            bit = lo.index.bit + Affine.of(single.shift)
        return Code(
            "",
            lo.tensor,
            word,
            width,
            _normal(lo.index.base),
            _normal(bit),
            bits,
            None,
            single_word=True,
        )


def _normal(value: Affine) -> Affine:
    """``value`` with its terms in order, so equal values compare equal."""
    return Affine.of(0) + value


def _mask_bits(value: object) -> int | None:
    """``b`` of a constant mask ``2**b - 1``, ``b`` at least 1."""
    if not isinstance(value, Affine) or value.constant is None:
        return None
    mask = value.constant
    if mask <= 0 or mask & (mask + 1):
        return None
    return mask.bit_length()


def _pair(lo: _Load, hi: _Load) -> _Pair | None:
    """The pair of words ``lo`` and ``hi`` when ``hi`` is the word after
    ``lo``'s, clamped or not, in the same row of the same tensor."""
    if lo.tensor != hi.tensor or not isinstance(lo.index, _Floor):
        return None
    index = hi.index
    if isinstance(index, _Floor):
        # Unclamped: base + bit // W + 1.
        index = _Next(index.base + Affine.of(-1), index.bit, index.width, None)
    if (
        isinstance(hi.index, _Next)
        and hi.index.clamp is not None
        and lo.index.base == Affine.of(0)
        and index.base != Affine.of(0)
        and _normal(lo.index.bit)
        == _normal(index.bit + index.base.scale(Fraction(index.width)))
    ):
        # A folded word from the tensor's start: the one the next word's
        # row and bit name.
        lo = dataclasses.replace(lo, index=_Floor(index.base, index.bit, index.width))
    if (
        index.base != lo.index.base
        or index.bit != lo.index.bit
        or index.width != lo.index.width
    ):
        return None
    return _Pair(lo, dataclasses.replace(hi, index=index))


def find_codes(
    body: list[ast.stmt],
    env: Mapping[str, object],
    facts: dict[str, Fact],
    types: Mapping[str, str],
    folded: bool = False,
) -> list[Code]:
    """The packed codes an element's folded statements ``body`` compute:
    ``env`` holds their names' affine values and ``facts`` the facts those
    fold over (``operand_elements.element_body``), which gains the facts of
    the floor terms in the codes; ``types`` holds the tensors' MSL element
    types.  A code whose bit position the fold reduced to a constant shift
    (including single-word non-straddling codes such as 4-bit nibbles) is
    matched when ``folded`` is set: a lane's run in lane order
    (``fragment_mma._lane_order``), which an array window reads
    (:func:`_array_window`); its words' indices are then affine, its next
    word's clamped (``base + min(word + 1, clamp)``), and its shift a
    constant."""
    finder = _Finder(env, facts, types, folded)
    codes: list[Code] = []
    for stmt in body:
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            continue
        name = stmt.targets[0].id
        value = finder(stmt.value)
        if isinstance(value, Code):
            codes.append(dataclasses.replace(value, name=name))
            value = None
        if isinstance(value, Affine):
            finder.env[name] = value
        finder.values[name] = value
    return codes


@dataclasses.dataclass(frozen=True)
class Window:
    """The words a run of codes reads (:func:`plan_windows`): ``count``
    words from the word holding bit ``first.bit`` of ``first``'s row, each
    clamped as the codes' next word is (``clamped``), held in ``name`` shifted
    right by that bit's offset in its word; each member, ``(element, code
    name, offset)``, is its code's bits ``[offset, offset + bits)`` of it.
    An array window (``words``, :func:`_array_window`) holds instead the
    ``words`` 32-bit words from the one holding ``first.bit``, in ``name_0``
    on, that bit at ``residue`` of the first."""

    name: str
    first: Code
    count: int
    clamped: tuple[bool, ...]
    members: tuple[tuple[int, str, int], ...]
    words: int = 0
    residue: int = 0


def _residues(bit: Affine, width: int, facts: Mapping[str, Fact]) -> list[int] | None:
    """The values ``bit % width`` may take: each term's step (its
    coefficient times its name's multiple) moves it by a multiple of the
    steps' gcd with ``width``."""
    steps: list[int] = []
    for name, coeff in bit.terms:
        step = coeff * facts[name].multiple
        if step.denominator != 1:
            return None
        steps.append(int(step))
    if bit.const.denominator != 1:
        return None
    g = math.gcd(width, *steps)
    return list(range(int(bit.const) % g, width, g))


def plan_windows(
    codes: list[list[Code]], facts: Mapping[str, Fact], name: Callable[[], str]
) -> list[Window]:
    """The windows of a step's elements, ``codes[e]`` element ``e``'s codes
    (:func:`find_codes`), over ``facts``: one for each run of codes in one
    row of one tensor whose bits differ by constants, ``name()`` naming
    each, or where that one would be too wide, one for each chunk of it
    (:func:`_chunks`).  A run or chunk is left to its elements where its
    window wouldn't load fewer words than they do (two a code) or fit a
    ``ulong`` (or, as an array window of 32-bit words, have a fixed offset
    in its first, :func:`_array_window`), or would load a word past the
    last code's ``hi``, or clamp a word a code reads unclamped."""
    runs: dict[tuple[object, ...], list[tuple[int, Code]]] = {}
    for e, element in enumerate(codes):
        for code in element:
            key = (
                code.tensor,
                code.width,
                code.bits,
                code.row,
                code.clamp,
                code.single_word,
                code.bit.terms,
            )
            runs.setdefault(key, []).append((e, code))
    windows: list[Window] = []
    for whole in runs.values():
        if any(c.bit.const.denominator != 1 for _, c in whole):
            continue
        window = _window(whole, facts, name)
        if window is not None:
            windows.append(window)
            continue
        # Too wide for one window: a window per chunk of adjacent codes.
        for run in _chunks(whole):
            if len(run) < len(whole) and (window := _window(run, facts, name)):
                windows.append(window)
    return windows


def _chunks(run: list[tuple[int, Code]]) -> list[list[tuple[int, Code]]]:
    """A run's codes split, in bit order, where two codes' first bits lie
    more than a word apart: a lane's codes of the two 16-wide halves of a
    16x16 fragment row's K step, 80 or 96 bits apart, which one window
    would hold in more than a ``ulong``.  Two chunks may share a word that
    a code of each reads; each window reads only its own codes' words."""
    ordered = sorted(run, key=lambda ec: ec[1].bit.const)
    chunks = [[ordered[0]]]
    for prev, cur in itertools.pairwise(ordered):
        if cur[1].bit.const - prev[1].bit.const > prev[1].width:
            chunks.append([])
        chunks[-1].append(cur)
    return chunks


def _window(
    run: list[tuple[int, Code]], facts: Mapping[str, Fact], name: Callable[[], str]
) -> Window | None:
    """The window of one run of codes (:func:`plan_windows`), or None where
    it would not pay or not be safe."""
    first = min((c for _, c in run), key=lambda c: c.bit.const)
    offsets = [int(c.bit.const - first.bit.const) for _, c in run]
    width, last = first.width, max(offsets)
    lo, hi = value_range(first.bit, facts)
    residues = _residues(first.bit, width, facts)
    if lo is None or lo < 0 or not residues:
        return None
    count = math.ceil((max(residues) + last + first.bits) / width)
    if count * width > _WINDOW_BITS:
        return _array_window(run, facts, name, first, offsets, hi)
    if first.single_word:
        # Single-word non-straddling codes (e.g. 4-bit) read one word each;
        # packing <= 64 bits into a ulong adds shifts without reducing loads
        # beyond hoisting, whereas > 64-bit runs benefit from _array_window.
        return None
    # Fewer loads than the codes' own two each, in a ulong at most.
    if count >= 2 * len(run):
        return None
    # Each residue's last code's lo is word (s + last) // W of the window;
    # its hi the next.  Words past every lane's last lo are some lane's
    # last hi, which the window reads as that code does.
    if any(count - 1 > (s + last) // width + 1 for s in residues):
        return None
    within = min((s + last) // width for s in residues)
    clamped = tuple(first.clamp is not None and i > within for i in range(count))
    if first.clamp is not None and count > 1:
        # A word the window reads unclamped may be some code's next word,
        # and one it clamps another lane's code's first word, which the
        # codes read clamped and unclamped: both read the same word where
        # no code's first word lies past the clamp.
        least = value_range(first.clamp, facts)[0]
        if hi is None or least is None or (hi + last) // width > least:
            return None
    return Window(
        name(),
        first,
        count,
        clamped,
        tuple((e, c.name, off) for (e, c), off in zip(run, offsets, strict=True)),
    )


def _array_window(
    run: list[tuple[int, Code]],
    facts: Mapping[str, Fact],
    name: Callable[[], str],
    first: Code,
    offsets: list[int],
    hi: Fraction | None,
) -> Window | None:
    """The array window of a run too wide for a ``ulong``: the 32-bit words
    that hold its bits, read once each, where the facts fix the run's first
    bit's offset in a 32-bit word, so that each code's word and shift are
    constants (a lane's run of 32 adjacent K positions of a 16x16 fragment
    run in lane order, ``fragment_mma``, as MLX's ``affine_qmv_nax`` reads a
    thread's 32 codes); ``hi`` bounds the run's first bit, which
    :func:`_window` proved at least 0.  The window reads the row's narrow
    words from the one that starts the 32-bit word (of the row's) holding
    the first code's first bit to the one that ends the 32-bit word
    holding the last code's last bit, all inside the row: the facts prove
    that last bit inside it, and the row holds whole 32-bit words (the
    codes' clamp, the row's last word, ends one).  None where the offset
    isn't fixed, straddling codes read their next word unclamped or may pass
    the row's end, single-word codes do not cover exact whole 32-bit words from
    offset 0, or the window wouldn't load fewer words than the codes do."""
    per = 32 // first.width
    residues = _residues(first.bit, 32, facts)
    if residues is None or len(residues) != 1:
        return None
    (residue,) = residues
    last = max(offsets)
    if first.single_word:
        if residue != 0 or (last + first.bits) % 32 != 0:
            return None
        covered = {off // first.width for off in offsets}
        if len(covered) < (last + first.bits) // first.width:
            return None
        words = (last + first.bits) // 32
        if words >= len(run):
            return None
    else:
        if first.clamp is None:
            return None
        clamp = first.clamp.constant
        if clamp is None or (clamp + 1) % per:
            return None
        if hi is None or (hi + last + first.bits - 1) // first.width > clamp:
            return None
        words = math.ceil((residue + last + first.bits) / 32)
        if words >= 2 * len(run):
            return None
    return Window(
        name(),
        first,
        0,
        (),
        tuple((e, c.name, off) for (e, c), off in zip(run, offsets, strict=True)),
        words,
        residue,
    )


def window_lines(window: Window, to_msl: Callable[[ast.expr], str]) -> list[str]:
    """The MSL that loads ``window``'s words into its name, shifted right by
    its first code's bit offset in its first word, or an array window's
    32-bit words into ``name_0`` on."""
    first, name = window.first, window.name
    if window.words:
        # Each 32-bit word from its narrow words, which any view's base is
        # aligned for: on an M5 Max as fast as 32-bit loads (the 5-bit 202048
        # x 6656 projection at 8 rows: 1572 against 1584 us).
        x, r, w = f"{name}_x", f"{name}_r", f"{name}_w"
        per = 32 // first.width
        row = to_msl(render(first.row))
        pointer = f"const device {first.word}*"

        # 64-bit bit/word arithmetic prevents int32 overflow on >= 256 MiB
        # packed weights (where bit_index = word_index * width exceeds 2**31).
        # Every variable name goes through to_msl(render(...)) so walker subs
        # apply, and fractional coefficients keep exact division as render does.
        def _render_long(aff: Affine) -> str:
            parts_l: list[str] = []
            for nm, c in aff.terms:
                var = f"static_cast<long>({to_msl(render(Affine.term(nm)))})"
                p, q = c.numerator, c.denominator
                if q != 1:
                    var = f"({var} / {q}L)"
                if p == 1:
                    parts_l.append(var)
                elif p == -1:
                    parts_l.append(f"(-{var})")
                else:
                    parts_l.append(f"({var} * {p}L)")
            if aff.const:
                assert aff.const.denominator == 1
                parts_l.append(f"{int(aff.const)}L")
            return " + ".join(parts_l) if parts_l else "0L"

        lines = [
            f"const long {x} = {_render_long(first.bit)};",
            f"{pointer} {r} = ({pointer})({first.tensor}) + ({row});",
            f"const long {w} = ({x} >> 5) * {per};",
        ]
        for i in range(window.words):
            parts = [
                f"(uint({r}[{w} + {per * i + j}]) << {j * first.width})"
                for j in range(per)
            ]
            lines.append(f"const uint {name}_{i} = {' | '.join(parts)};")
        return lines
    width = first.width
    utype = "uint" if window.count * width <= 32 else "ulong"
    x, w, p = f"{name}_x", f"{name}_w", f"{name}_p"
    words = []
    for i, clamped in enumerate(window.clamped):
        index = w if i == 0 else f"{w} + {i}"
        if clamped:
            assert first.clamp is not None
            index = f"metal::min({index}, {to_msl(render(first.clamp))})"
        word = f"{utype}({p}[{index}])"
        words.append(word if i == 0 else f"({word} << {i * width})")
    shift = width.bit_length() - 1
    pointer = f"const device {first.word}*"
    row = to_msl(render(first.row))
    return [
        f"const int {x} = {to_msl(render(first.bit))};",
        f"const int {w} = {x} >> {shift};",
        f"{pointer} {p} = ({pointer})({first.tensor}) + ({row});",
        f"const {utype} {name} = ({' | '.join(words)}) >> ({x} & {width - 1});",
    ]


def window_code(window: Window, offset: int) -> ast.expr:
    """A member's code at ``offset`` bits of its window, as an ``int``: of
    an array window, from the word or two its bits lie in, at constant
    shifts."""
    bits = window.first.bits
    mask = (1 << bits) - 1
    if window.words:
        word, shift = divmod(window.residue + offset, 32)
        value = f"({window.name}_{word} >> {shift})"
        if shift + bits > 32:
            value = f"({value} | ({window.name}_{word + 1} << {32 - shift}))"
        return ast.parse(f"static_cast(int, {value} & {mask})", mode="eval").body
    return ast.parse(
        f"static_cast(int, ({window.name} >> {offset}) & {mask})", mode="eval"
    ).body


def rewrite(body: list[ast.stmt], codes: Mapping[str, ast.expr]) -> list[ast.stmt]:
    """An element's statements ``body`` with each assignment to a name in
    ``codes`` assigning its window's code instead, and the assignments and
    bindings nothing after reads dropped: the codes' loads, their indices
    and words.  An element's statements recompute an operand's value
    (``operand_elements.OperandRecomputable``): every assignment is pure."""
    out: list[ast.stmt] = []
    for stmt in body:
        name = _target(stmt)
        if isinstance(stmt, ast.Assign) and name in codes:
            new = ast.Assign([ast.Name(name, ast.Store())], codes[name])
            stmt = ast.fix_missing_locations(ast.copy_location(new, stmt))
        out.append(stmt)
    live: set[str] = set()
    kept: list[ast.stmt] = []
    for stmt in reversed(out):
        name = _target(stmt)
        if name is not None and name not in live:
            continue
        kept.append(stmt)
        live |= names_read(stmt)
    return kept[::-1]


def _target(stmt: ast.stmt) -> str | None:
    """The name a single-name assignment or an element binding assigns."""
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return stmt.targets[0].id
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and call_name(stmt.value) == BIND
    ):
        return cast("str", ast.literal_eval(stmt.value.args[0]))
    return None


def code_windows(
    elements: list[ElementBody],
    state: EmitState,
    to_msl: Callable[[ast.expr], str],
    folded: bool = False,
) -> tuple[list[list[ast.stmt]], list[str]]:
    """Each of the elements' statements with the packed codes it reads
    from a window of words instead, and the MSL that loads the windows,
    which goes before the elements: a lane's elements of a step of an MPP
    register run (``mpp_registers``) or of a 16x16-atom fragment run
    (``fragment_mma``), whose layouts on an M5 give a lane adjacent K
    positions, or of every step of a fragment run in lane order
    (``folded``, :func:`find_codes`).  On an M5 Max the 6-bit 6656 x 19968
    projection (half dequant) took 281 us so at 32 rows on MPP registers
    ([32, 32, 128] over 8 SIMD groups), 465 us with each element's two
    loads, division and remainder; 220 us so at 8 rows on fragments ([16,
    16, 128] over 8), 369 us without."""
    codes = [
        find_codes(body, env, facts, state.tensor_types, folded)
        for body, env, facts in elements
    ]
    bodies = [body for body, _, _ in elements]
    if not any(codes):
        return bodies, []
    facts: dict[str, Fact] = {}
    for _, _, element_facts in elements:
        facts.update(element_facts)

    def name() -> str:
        state.window_count += 1
        return f"_mbw{state.window_count - 1}"

    lines: list[str] = []
    replaced: list[dict[str, ast.expr]] = [{} for _ in elements]
    for window in plan_windows(codes, facts, name):
        state.device_views.add(window.first.tensor)
        lines += window_lines(window, to_msl)
        for e, code, offset in window.members:
            replaced[e][code] = window_code(window, offset)
    return [
        rewrite(body, codes) if codes else body
        for body, codes in zip(bodies, replaced, strict=True)
    ], lines
