"""Combine a loop's cross-thread partials once, after the loop: a sum, or a
max whose result feeds only precise ``exp``.

A contraction whose K tile spreads over a threadgroup's threads (a GEMV on
the scalar contraction) sums each tile across the threads, then adds the sum
to a loop-carried accumulator::

    for offset_k in range(0, K, BLOCK_K):
        acc_copy = acc
        part = float(0)
        for lane in range(L):
            part = part + x * w
        tile_sum = helion_red.group_sum(
            site, scratch, static_cast(float, part), tid, ...
        )
        acc = static_cast(float, acc_copy + tile_sum)

Every iteration pays the cross-thread sum (shuffles, and for a threadgroup
span two barriers) for one add.  When the loop reads the accumulator only in
that add (and in the copies that feed it), each thread can keep its partial
across the loop and the threads sum once after it::

    tile_sum_carry = float(0)
    for offset_k in range(0, K, BLOCK_K):
        acc_copy = acc
        part = float(0)
        for lane in range(L):
            part = part + x * w
        tile_sum_carry = tile_sum_carry + static_cast(float, part)
    tile_sum = helion_red.group_sum(
        site, scratch, static_cast(float, tile_sum_carry), tid, ...
    )
    acc = static_cast(float, acc + tile_sum)

Several sums may add into one accumulator in turn, as two dots into one
carry do (a packed weight's low and high codes)::

    acc_1 = static_cast(float, acc_copy + sum_lo)
    acc = static_cast(float, acc_1 + sum_hi)

A K tile of one element per thread sums inside its add,
``acc = static_cast(float, acc_copy + helion_red.group_sum(...))``; the
rewrite first gives such a sum its own statement, as above.

The accumulator is then a chain of plain copies and these adds, in the
loop body's order, from a read of the name the loop carries to the
statement that assigns it, each link reading the name the link before it
assigned; each add becomes a copy and each sum is added to the carried name
after the loop.  A sum may reach its add through a copy or a float cast of
its result (a ``.sum()``'s ``sum_1 = static_cast(float, lane_sum)``), which
the rewrite drops.

With the plain carry shown, the sum is the same up to float reassociation,
the order a split K changes anyway.  A strict sum whose result is cast back
to float (a ``.sum()``'s form), or that folds raw FP32 loads for the
kernel's final store, also keeps the rounding error of each addition: its
carry is a Neumaier (high, low) pair, which ``group_sum_compensated``
merges as a pair across the threads after the loop, and the fold of raw
loads compensates inside each tile as well.  The independently proved
nonnegative exp-sum of a strict row scan takes a Kahan carry and one
ordinary collective instead.  A sum whose result is not cast back, such as
the GEMV's above, and fast-math sums keep the plain carry shown.  A loop
whose bounds don't show that it runs adds its sums only when it ran
(``if (begin < end)``), so a loop of no iterations leaves the accumulator
as it was, a ``-0.0`` too; the condition is the threadgroup's own, as the
loop's trip count is.  The rewrite needs each sum a float one,
unconditional in the loop body (every thread reaches it each iteration, as
its barriers already require), its other arguments unassigned in the loop,
and its result read only by its add; and the chain's names read and
assigned only by its links, and, but for the carried name, nowhere outside
the loop: a name off the chain, or one read after the loop, would see each
tile's sum where the rewrite adds them all to the carried name at the end.

A single strict FP32 maximum can use the same proof with ``-inf`` and
``c10.metal.max`` in place of ``0`` and addition. Changing the order of
maxima may change the sign of tied zero, so the rewrite also requires all
post-loop uses of the max to flow into precise exp (possibly through one
subtraction), or, for a max used otherwise, a launch proof
(``can_replay_visible_max``) that lets the original loop run again after
the moved one whenever the max is a zero or a NaN, which restores the
original result. Fast-math max uses different NaN semantics and is not
moved.
"""

from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import enum
import struct
from typing import Callable
from typing import Iterable
from typing import Iterator
from typing import Mapping
from typing import TypeGuard
from typing import cast

from .lane_fold import BF16_CAST
from .lane_fold import is_lane_loop
from .lane_fold import lane_extent
from .lane_fold import load_mask_other
from .lane_fold import pointer_base
from .lane_fold import tl_load
from .lane_fold import tl_store
from .msl_reduction import COMPENSATED_SUM


class _Kind(enum.Enum):
    SUM = ("group_sum", "float(0)")
    MAX = ("group_max", "float(float('-inf'))")

    @property
    def helper(self) -> str:
        return self.value[0]

    @property
    def identity(self) -> str:
        return self.value[1]


def defer_group_reductions(
    stmts: list[ast.stmt],
    params: Iterable[str],
    *,
    fast_math: bool,
    can_replay_visible_max: Callable[[ast.For, ast.Call, str, list[ast.stmt]], bool]
    | None = None,
    compensate_positive_sum: Callable[[ast.For, ast.Call], bool] | None = None,
    compensated_loops: set[ast.For] | None = None,
    float_buffers: frozenset[str] = frozenset(),
    compensate_sums: bool = True,
) -> list[ast.stmt]:
    """Move proven reductions after their loops, processing inner loops first.

    ``params`` are the kernel's parameter names, which a new carry must not
    take.

    Strict cast-result sums and terminal FP32 lane folds can carry a pair.
    The independently proved nonnegative exp scan keeps its lighter Kahan
    carry and one ordinary collective, even on a pair-scratch retry.
    Other sums (a GEMV's dot, whose result is not cast back to float) and
    fast-math sums keep plain addition.

    A visible max must either discard zero signs or have a launch proof that
    lets the original loop replay uniformly on the zero and NaN classes.
    Fast-math max has a different NaN contract and is left alone.
    """
    root = ast.Module(body=list(stmts), type_ignores=[])
    taken = {*params, *(n.id for n in ast.walk(root) if isinstance(n, ast.Name))}
    for block, loop in list(_loops(root.body)):
        at = next(i for i, s in enumerate(block) if s is loop)
        before, after = _defer(
            loop,
            root,
            taken,
            block[:at],
            fast_math=fast_math,
            can_replay_visible_max=can_replay_visible_max
            if block is root.body
            else None,
            compensate_positive_sum=compensate_positive_sum,
            compensated_loops=compensated_loops,
            float_buffers=float_buffers,
            compensate_sums=compensate_sums,
        )
        block[at : at + 1] = [*before, loop, *after]
    return root.body


def compensate_private_sums(
    stmts: list[ast.stmt],
    params: Iterable[str],
    narrow_buffers: frozenset[str] = frozenset(),
) -> list[ast.stmt]:
    """Carry the rounding error of FP32 sums that one thread keeps alone.

    A ``.sum()`` whose reduced lanes are all one thread's (threads across
    the kept axis, the reduced one in a lane loop) has no collective, so
    :func:`defer_group_reductions` leaves it as it is::

        acc = float(0.0)
        for offset in tl.range(begin, end, BLOCK):
            acc_copy = acc
            part = float(0)
            for lane in range(L):
                part = part + term
            tile_sum = static_cast(float, part)
            acc = acc_copy + tile_sum

    Its ``end - begin`` adds are uncompensated, where a group sum's carry
    compensates its per-thread partials (Neumaier).  This keeps every high
    part, in the same order and with the same rounding, and carries add
    errors beside them: the tile's add into the accumulator's error, which
    joins the accumulator once, after the loop, and each lane's add into
    the tile's error unless the lane's term has at most bf16's or half's
    precision (``_wide_term``).  Such terms keep their lanes' plain adds
    (``test_narrow_private_terms_keep_plain_lane_adds``): compensating
    every element of a bf16 mean cost a third of its time, and their FP32
    partial stays exact while each sum fits 24 significant bits.  A tile
    whose terms lie further apart rounds there (``2**24 + 1`` is
    ``2**24``), and what rounds away reaches neither error nor result, as
    in a plain sum.  A sum whose tile carry this cannot prove (no tile
    loop, or an accumulator that something besides its add chain reads)
    gets only its lanes' error, when it is cast
    (``tile_sum = static_cast(float, part + part_err)``).  A stage's sums
    share one lane loop, each its own update.  The float cast of the partial
    marks a strict sum, as it does for a group sum's compensated carry;
    fast-math sums, and the plain render's (``compensate_sums`` false), keep
    plain addition and are not passed here.
    """
    root = ast.Module(body=list(stmts), type_ignores=[])
    taken = {*params, *(n.id for n in ast.walk(root) if isinstance(n, ast.Name))}
    stores = collections.Counter(
        n.id
        for n in ast.walk(root)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )
    # Each name's one definition, as the kernel had it: the terms are judged
    # before any rewrite.
    defs = {
        name: cast("ast.Assign", s).value
        for s in ast.walk(root)
        if isinstance(s, ast.stmt)
        and (name := _target(s)) is not None
        and stores[name] == 1
    }
    for block in list(_blocks(root.body)):
        for fold in [s for s in block if is_lane_loop(s)]:
            if fold.orelse:
                continue
            for update in list(fold.body):
                _compensate_lane_sum(
                    block,
                    fold,
                    update,
                    root,
                    taken,
                    stores,
                    lambda term: _wide_term(term, defs, narrow_buffers),
                )
    return root.body


def _blocks(block: list[ast.stmt]) -> Iterator[list[ast.stmt]]:
    """``block`` and every statement list under it, inner lists first."""
    for stmt in block:
        for field in ("body", "orelse"):
            inner = getattr(stmt, field, None)
            if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                yield from _blocks(inner)
    yield block


def _compensate_lane_sum(
    block: list[ast.stmt],
    fold: ast.For,
    update: ast.stmt,
    root: ast.Module,
    taken: set[str],
    stores: collections.Counter[str],
    wide: Callable[[ast.expr], bool],
) -> None:
    """Compensate, in place, the private sum that ``update``, a statement
    of ``fold``'s body, adds to: ``part = float(0)`` before ``fold`` in
    ``block``, ``update`` its ``part = part + term``, nothing else assigns
    ``part``, and ``tile_sum = static_cast(float, part)`` after ``fold``."""
    part = _target(update)
    if part is None or stores[part] != 2:
        return
    assert isinstance(update, ast.Assign)
    add = _uncast(update.value)
    if not isinstance(add, ast.BinOp) or not isinstance(add.op, ast.Add):
        return
    left, right = _uncast(add.left), _uncast(add.right)
    if isinstance(left, ast.Name) and left.id == part:
        term = add.right
    elif isinstance(right, ast.Name) and right.id == part:
        term = add.left
    else:
        return
    if part in _reads(term):
        return
    at = next(i for i, s in enumerate(block) if s is fold)
    seeds = [s for s in block[:at] if part in _assigned([s])]
    if not seeds or not _zero_init(seeds[-1], part):
        return
    casts = [
        i
        for i, s in enumerate(block[at + 1 :], at + 1)
        if _passed(s, part) is not None and _is_float_cast(cast("ast.Assign", s).value)
    ]
    if len(casts) != 1:
        return
    (cast_at,) = casts
    result = _passed(block[cast_at], part)
    assert result is not None
    owner = _tile_carry(block, cast_at, result, root, stores)
    lanes = wide(term)
    if not lanes and owner is None:
        return
    init: ast.stmt | None = None
    error: ast.Name | None = None
    if lanes:
        init, steps, lane_error = _compensated_step(part, term, taken)
        assert isinstance(lane_error, ast.Name)
        error = lane_error
        k = next(i for i, s in enumerate(fold.body) if s is update)
        fold.body[k : k + 1] = steps
    if owner is None:
        # No tile carry to hold the error: the sum takes its lanes' now.
        assert init is not None and error is not None
        block[cast_at] = _assign(
            result, _parse_expr("static_cast(float, p + e)", p=_name(part), e=error)
        )
        block[at:at] = [init]
        return
    loop, add_at, acc = owner
    carry_init, carry_steps, carry_error = _compensated_step(
        acc, _name(result), taken, term_error=error
    )
    block[add_at : add_at + 1] = carry_steps
    if init is not None:
        block[at:at] = [init]
    outer = _holder(root.body, loop)
    where = next(i for i, s in enumerate(outer) if s is loop)
    fold_error = _assign(acc, _parse_expr("a + e", a=_name(acc), e=carry_error))
    outer[where : where + 1] = [carry_init, loop, fold_error]


#: The MSL scalar types narrower than FP32 that a value can be rounded to.
_NARROW_FLOATS = frozenset({"bfloat", "half"})


def _wide_term(
    expr: ast.expr, defs: Mapping[str, ast.expr], narrow_buffers: frozenset[str]
) -> bool:
    """Whether ``expr`` may carry more than bf16's or half's precision.

    Narrow: a load of a bf16 or half buffer, a value rounded to either, a
    constant either holds exactly, a test, and copies, float casts, signs
    (``-``, ``+``, ``not``) and selects (their arms' ``decltype`` casts
    included) of those.  Any other arithmetic or
    cast may round in FP32 and is wide, as is a name ``defs`` does not give
    (a parameter, a name assigned more than once) and anything more than
    ``_JUDGED_DEPTH`` nested expressions down.  Each name is judged once."""
    judged: dict[str, bool] = {}

    def wide(node: ast.expr, depth: int) -> bool:
        if depth >= _JUDGED_DEPTH:
            return True
        depth += 1
        if isinstance(node, ast.Call):
            if (load := tl_load(node)) is not None:
                return pointer_base(load.args[0]) not in narrow_buffers
            if isinstance(node.func, ast.Name) and node.func.id == BF16_CAST:
                return False
            if _named_call(node, "static_cast", 2):
                dtype = node.args[0]
                if isinstance(dtype, ast.Name) and dtype.id in _NARROW_FLOATS:
                    return False
                # A select's arms are cast to ``decltype(b + c)`` (Inductor's
                # ``where``), which adds nothing to its operand either.
                if _is_float_cast(node) or _is_promoting_cast(node):
                    return wide(node.args[1], depth)
            return True
        if isinstance(node, ast.Name):
            if node.id not in defs:
                return True
            if node.id not in judged:
                judged[node.id] = True  # a cycle reads as wide
                judged[node.id] = wide(defs[node.id], depth)
            return judged[node.id]
        if isinstance(node, ast.Subscript):
            # A scalar tensor's element, ``idx[0]``.
            value = node.value
            return not (isinstance(value, ast.Name) and value.id in narrow_buffers)
        if isinstance(node, ast.Constant):
            return not _narrow_constant(node.value)
        if isinstance(node, (ast.Compare, ast.BoolOp)):
            return False
        if isinstance(node, ast.IfExp):
            return wide(node.body, depth) or wide(node.orelse, depth)
        if isinstance(node, ast.UnaryOp) and isinstance(
            node.op, (ast.USub, ast.UAdd, ast.Not)
        ):
            return wide(node.operand, depth)
        return True

    return wide(expr, 0)


#: How many nested expressions, definitions followed included, ``_wide_term``
#: walks; past them the term is wide (compensated), and the walk stays well
#: inside Python's recursion limit.
_JUDGED_DEPTH = 200


def _narrow_constant(value: object) -> bool:
    """Whether bf16 or half holds the literal ``value`` exactly."""
    if isinstance(value, bool):
        return True
    if not isinstance(value, (int, float)):
        return False
    try:
        single = struct.pack("<f", value)
    except OverflowError:
        return False
    if struct.unpack("<f", single)[0] != value and value == value:
        return False  # not even FP32
    if struct.unpack("<I", single)[0] & 0xFFFF == 0:
        return True  # bf16: FP32 with its low 16 bits zero
    try:
        return struct.unpack("<e", struct.pack("<e", value))[0] == value
    except OverflowError:
        return False


def _tile_carry(
    block: list[ast.stmt],
    cast_at: int,
    result: str,
    root: ast.Module,
    stores: collections.Counter[str],
) -> tuple[ast.For, int, str] | None:
    """The tile loop, the statement and the accumulator of ``acc =
    acc_copy + result`` in ``block``, the body of an ascending loop that
    carries ``acc``: assigned once in the loop, by this add, from a copy of
    its value at the iteration's start, read in the loop only by that chain
    of copies and the add, and a float zero before the loop."""
    loop = next(
        (
            s
            for s in ast.walk(root)
            if isinstance(s, ast.For) and s.body is block and _ascending_range(s)
        ),
        None,
    )
    if loop is None or loop.orelse:
        return None
    adds = [
        (i, s)
        for i, s in enumerate(block[cast_at + 1 :], cast_at + 1)
        if result in _reads(s)
    ]
    if len(adds) != 1:
        return None
    add_at, stmt = adds[0]
    acc = _target(stmt)
    if acc is None or stores[acc] != 2:
        return None
    assert isinstance(stmt, ast.Assign)
    add = _uncast(stmt.value)
    if not isinstance(add, ast.BinOp) or not isinstance(add.op, ast.Add):
        return None
    operands = [_uncast(add.left), _uncast(add.right)]
    names = [o.id for o in operands if isinstance(o, ast.Name)]
    if len(names) != 2 or names.count(result) != 1:
        return None
    (copied,) = [n for n in names if n != result]
    # Follow the copies back to the carried name; nothing else assigns
    # them in the loop, nor ``acc`` before the add.
    chain, carried = {add_at}, {copied}
    while copied != acc:
        links = [
            (i, alias[1])
            for i, s in enumerate(block[:add_at])
            if (alias := _alias(s)) is not None and alias[0] == copied
        ]
        if len(links) != 1 or stores[copied] != 1:
            return None
        ((link, copied),) = links
        chain.add(link)
        carried.add(copied)
    # A term that read the accumulator would see each tile's high part where
    # the rewrite holds the error back to the end of the loop.
    if any(carried & {*_reads(s)} for i, s in enumerate(block) if i not in chain):
        return None
    outer = _holder(root.body, loop)
    where = next(i for i, s in enumerate(outer) if s is loop)
    seeds = [s for s in outer[:where] if acc in _assigned([s])]
    if not seeds or not _zero_init(seeds[-1], acc):
        return None
    return loop, add_at, acc


def _holder(block: list[ast.stmt], target: ast.stmt) -> list[ast.stmt]:
    """The statement list of ``block``'s tree that holds ``target``."""
    found = next((b for b in _blocks(block) if any(s is target for s in b)), None)
    assert found is not None
    return found


def _name(name: str) -> ast.Name:
    return ast.Name(name, ast.Load())


def _loops(block: list[ast.stmt]) -> Iterator[tuple[list[ast.stmt], ast.For]]:
    """Each loop under ``block`` with the statement list holding it, every
    loop after the loops inside it."""
    for stmt in block:
        for field in ("body", "orelse"):
            inner = getattr(stmt, field, None)
            if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                yield from _loops(inner)
        if isinstance(stmt, ast.For):
            yield block, stmt


def _uncast(node: ast.expr) -> ast.expr:
    """``node`` without ``static_cast(float, ...)`` wrappers."""
    while _is_float_cast(node):
        assert isinstance(node, ast.Call)
        node = node.args[1]
    return node


def _is_float_cast(node: ast.AST) -> TypeGuard[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "static_cast"
        and len(node.args) == 2
        and not node.keywords
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "float"
    )


def _group_call(node: ast.expr, kind: _Kind) -> TypeGuard[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == kind.helper
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "helion_red"
        and len(node.args) >= 3
        and not node.keywords
    )


def _group_reduction(stmt: ast.stmt) -> tuple[str, ast.Call, _Kind] | None:
    """A supported group reduction, optionally cast back to float."""
    target = _target(stmt)
    if target is None:
        return None
    assert isinstance(stmt, ast.Assign)
    call = _uncast(stmt.value)
    for kind in _Kind:
        if _group_call(call, kind):
            return target, call, kind
    return None


def _name_inline_sums(body: list[ast.stmt], taken: set[str]) -> None:
    """Give a sum that is an operand of an add, ``target = [cast] (other +
    [cast] sum)`` or the reverse, its own statement before the add,
    ``target_sum = sum``, which the add then reads: the form
    :func:`_group_reduction` matches.  An add of two sums names the first, which
    the rewrite then leaves in the loop, as an add of no name it does.  The
    statement runs where the add did, so the kernel computes the same
    whether or not the sum moves."""
    at = 0
    while at < len(body):
        stmt = body[at]
        target = _target(stmt)
        add = None if target is None else _uncast(cast("ast.Assign", stmt).value)
        if isinstance(add, ast.BinOp) and isinstance(add.op, ast.Add):
            for side in ("left", "right"):
                # The innermost float cast around the operand, or the add.
                holder: ast.expr = add
                operand = getattr(add, side)
                while _is_float_cast(operand):
                    holder = operand
                    operand = operand.args[1]
                if not _group_call(operand, _Kind.SUM):
                    continue
                name = f"{target}_sum"
                while name in taken:
                    name += "_"
                taken.add(name)
                ref = ast.Name(name, ast.Load())
                if holder is add:
                    setattr(add, side, ref)
                else:
                    cast("ast.Call", holder).args[1] = ref
                body.insert(at, _assign(name, operand))
                at += 1
                break
        at += 1


def _target(stmt: ast.stmt) -> str | None:
    """The name ``stmt`` assigns, when it is ``name = value``."""
    if (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return stmt.targets[0].id
    return None


def _assigned(stmts: list[ast.stmt]) -> set[str]:
    return {
        n.id
        for s in stmts
        for n in ast.walk(s)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


def _reads(node: ast.AST) -> list[str]:
    return [
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    ]


def _alias(stmt: ast.stmt) -> tuple[str, str] | None:
    """(target, source) of a plain copy ``target = source``."""
    target = _target(stmt)
    if target is not None:
        assert isinstance(stmt, ast.Assign)
        if isinstance(stmt.value, ast.Name):
            return target, stmt.value.id
    return None


@dataclasses.dataclass
class _Reduction:
    """A deferrable collective and its same-kind update to a carry."""

    at: int
    result: str
    call: ast.Call
    kind: _Kind
    passes: list[int]
    add: int
    target: str
    other: str
    compensate: bool


def _compensated_step(
    part: str,
    value: ast.expr,
    taken: set[str],
    *,
    term_error: ast.Name | None = None,
) -> tuple[ast.stmt, list[ast.stmt], ast.expr]:
    """Reduce the private sum's rounding error, including across cancellation."""

    def local(suffix: str) -> str:
        name = f"{part}_{suffix}"
        while name in taken:
            name += "_"
        taken.add(name)
        return name

    err, term, candidate, residual = (
        local(suffix) for suffix in ("err", "term", "next", "residual")
    )
    error_add = f"{err} + {residual}"
    if term_error is not None:
        error_add = f"{err} + ({residual} + {term_error.id})"
    steps = [
        _assign(term, value),
        _parse(f"{candidate} = {part} + {term}"),
        # FastTwoSum with the larger operand first (Neumaier summation).
        # When the ordinary add is nonfinite, discard its residual rather
        # than turn an infinity into a NaN through subtraction.
        _parse(
            f"{residual} = ({part} - {candidate}) + {term} "
            f"if metal.abs({part}) >= metal.abs({term}) "
            f"else ({term} - {candidate}) + {part}"
        ),
        _parse(f"{err} = {error_add} if metal.isfinite({candidate}) else 0.0"),
        _parse(f"{part} = {candidate}"),
    ]
    # The correction lives across iterations; the other temporaries do not.
    return _parse(f"{err} = float(0)"), steps, ast.Name(err, ast.Load())


def _direct_fp32_final_fold(
    entry: _Reduction,
    acc: str,
    chain: list[tuple[int, str]],
    loop: ast.For,
    root: ast.Module,
    preceding: list[ast.stmt],
    float_buffers: frozenset[str],
) -> tuple[ast.For, ast.Name] | None:
    """A terminal zero-based sum of raw masked or unmasked FP32 loads."""
    if (
        not float_buffers
        or entry.at < 2
        or loop.orelse
        or len(root.body) < 2
        or root.body[-2] is not loop
    ):
        return None
    final = root.body[-1]
    if not isinstance(final, ast.Expr) or (store := tl_store(final.value)) is None:
        return None
    if (
        len(store.args) != 3
        or store.keywords
        or pointer_base(store.args[0]) not in float_buffers
    ):
        return None
    if not isinstance(store.args[1], ast.Name) or store.args[1].id != acc:
        return None
    if sum(name == acc for name in _reads(final)) != 1:
        return None
    seeds = [stmt for stmt in preceding if _target(stmt) == acc]
    if len(seeds) != 1 or not _zero_init(seeds[0], acc):
        return None
    # Nothing except the carry's sole definition may change it before entry.
    if any(acc in _assigned([stmt]) for stmt in preceding if stmt is not seeds[0]):
        return None
    body = loop.body
    defined, fold = body[entry.at - 2 : entry.at]
    partial = _uncast(entry.call.args[2])
    if not isinstance(partial, ast.Name) or not _zero_init(defined, partial.id):
        return None
    if (
        not is_lane_loop(fold)
        or not isinstance(fold.target, ast.Name)
        or fold.orelse
        or not fold.body
        or not lane_extent(fold)
    ):
        return None
    last = fold.body[-1]
    if not isinstance(last, ast.Assign) or _target(last) != partial.id:
        return None
    update = _uncast(last.value)
    if not isinstance(update, ast.BinOp) or not isinstance(update.op, ast.Add):
        return None
    left, right = map(_uncast, (update.left, update.right))
    if (
        not isinstance(left, ast.Name)
        or left.id != partial.id
        or not isinstance(right, ast.Name)
    ):
        return None
    # The load is directly before the add, with only its original mask and
    # index arithmetic preceding it. There is no rounded tile result to keep.
    if len(fold.body) < 2:
        return None
    load_stmt = fold.body[-2]
    if not isinstance(load_stmt, ast.Assign) or _target(load_stmt) != right.id:
        return None
    load = tl_load(load_stmt.value)
    if load is None or not load.args or any(kw.arg != "other" for kw in load.keywords):
        return None
    source = pointer_base(load.args[0])
    if source not in float_buffers or source == pointer_base(store.args[0]):
        return None
    if (mask := load_mask_other(load)) is not None and not (
        isinstance(mask[1], ast.Constant)
        and type(mask[1].value) in (int, float)
        and mask[1].value == 0
    ):
        return None
    locals_ = [_target(stmt) for stmt in fold.body[:-1]]
    if (
        None in locals_
        or len(set(locals_)) != len(locals_)
        or partial.id in locals_
        or fold.target.id in locals_
    ):
        return None
    # Straight-line, pure integer/mask assignments and a single load whose
    # address has no other calls. No hidden carry or off-loop observations.
    seen = {fold.target.id}
    for stmt, name in zip(fold.body[:-1], locals_, strict=True):
        assert name is not None
        if set(_reads(stmt)) & ((set(locals_) - seen) | {partial.id, acc}):
            return None
        if any(
            isinstance(node, ast.Call) and node is not load for node in ast.walk(stmt)
        ):
            return None
        seen.add(name)
    if set(range(len(body))) != {j for j, _ in chain} | {
        entry.at - 2,
        entry.at - 1,
        entry.at,
        *entry.passes,
    }:
        return None
    observed = collections.Counter(_reads(root))
    inner = collections.Counter(_reads(fold))
    if any(observed[name] != inner[name] for name in seen) or observed[partial.id] != 2:
        return None
    return fold, right


def _zero_init(stmt: ast.stmt, name: str) -> bool:
    if not isinstance(stmt, ast.Assign) or _target(stmt) != name:
        return False
    return ast.unparse(stmt.value) in ("float(0)", "float(0.0)")


def _positive_exp_kahan_step(
    part: str, value: ast.expr, taken: set[str]
) -> tuple[ast.stmt, list[ast.stmt]]:
    """Compensate a bounded exp(x - true_max) sum, not a mixed-sign sum.

    The nominated complete scan has fewer than 2**31 terms, each in [0, 1]
    or NaN. No finite carry can overflow; a NaN poisons the ordinary sum
    and this recurrence alike. Keep the correction local and reduce only
    the high part across threads.
    """

    def local(suffix: str) -> str:
        name = f"{part}_{suffix}"
        while name in taken:
            name += "_"
        taken.add(name)
        return name

    err, corrected, candidate = (local(s) for s in ("err", "corrected", "next"))
    return _parse(f"{err} = float(0)"), [
        _assign(corrected, _parse_expr(f"v - {err}", v=value)),
        _parse(f"{candidate} = {part} + {corrected}"),
        _parse(f"{err} = ({candidate} - {part}) - {corrected}"),
        _parse(f"{part} = {candidate}"),
    ]


def _defer(
    loop: ast.For,
    root: ast.Module,
    taken: set[str],
    preceding: list[ast.stmt],
    *,
    fast_math: bool,
    float_buffers: frozenset[str],
    compensate_sums: bool,
    can_replay_visible_max: Callable[[ast.For, ast.Call, str, list[ast.stmt]], bool]
    | None = None,
    compensate_positive_sum: Callable[[ast.For, ast.Call], bool] | None = None,
    compensated_loops: set[ast.For] | None = None,
) -> tuple[list[ast.stmt], list[ast.stmt]]:
    """Rewrite ``loop`` in place; return the statements to put before and
    after it.  ``root`` holds the kernel, whose reads outside the loop a
    name the rewrite changes must not have; ``taken`` the names in use,
    which each carry's name joins."""
    if not _ascending_range(loop):
        return [], []
    body = loop.body
    _name_inline_sums(body, taken)
    assigned = _assigned(body) | {
        n.id for n in ast.walk(loop.target) if isinstance(n, ast.Name)
    }
    inside = collections.Counter(n for s in body for n in _reads(s))
    everywhere = collections.Counter(_reads(root))

    def local(name: str) -> bool:
        """Whether every read of ``name`` lies in the loop body."""
        return everywhere[name] == inside[name]

    def only_use(name: str, at: int) -> int | None:
        """The one statement of the body that reads ``name``, if it comes
        after ``at``, the one that assigns it, and nothing else assigns it."""
        if any(name in _assigned([s]) for j, s in enumerate(body) if j != at):
            return None
        uses = [j for j, s in enumerate(body) if name in _reads(s)]
        if len(uses) != 1 or uses[0] <= at or not local(name):
            return None
        return uses[0]

    reductions: list[_Reduction] = []
    for i in range(len(body)):
        found = _group_reduction(body[i])
        if found is None:
            continue
        result, call, kind = found
        if kind is _Kind.MAX and fast_math:
            continue
        site, scratch, value, *rest = call.args
        if not _is_float_cast(value):
            # The carry is a float.
            continue
        if any(name in assigned for a in (site, scratch, *rest) for name in _reads(a)):
            continue
        # The update must combine the carried value and the collective using
        # the very same operation. Follow only copies and same-type casts.
        operand, at, passes = result, i, []
        use = only_use(operand, at)
        while use is not None:
            combine = _add if kind is _Kind.SUM else _maximum
            update = combine(body[use], operand)
            if update is not None:
                reductions.append(
                    _Reduction(
                        i,
                        result,
                        call,
                        kind,
                        passes,
                        use,
                        *update,
                        compensate=(
                            kind is _Kind.SUM
                            and compensate_sums
                            and not fast_math
                            and _is_float_cast(cast("ast.Assign", body[i]).value)
                        ),
                    )
                )
                break
            passed = _passed(body[use], operand)
            if passed is None:
                break
            passes.append(use)
            operand, at = passed, use
            use = only_use(operand, at)
    # The accumulators: from each name the loop carries (read before it is
    # assigned), the chain of copies and adds that reads it, then each
    # link's target in turn, until a link assigns it again.
    links: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)
    for j, s in enumerate(body):
        alias = _alias(s)
        if alias is not None:
            links[alias[1]].append((j, alias[0]))
    by_add = {entry.add: entry for entry in reductions}
    for entry in reductions:
        links[entry.other].append((entry.add, entry.target))
    before: list[ast.stmt] = []
    after: list[ast.stmt] = []
    dropped: set[int] = set()
    expanded: dict[int, list[ast.stmt]] = {}
    for acc in sorted(_exposed(body) & assigned):
        chain = _chain(acc, links)
        if chain is None:
            continue
        mine = [by_add[j] for j, _ in chain if j in by_add]
        names = {acc, *(target for _, target in chain)}
        users = {
            j for j, s in enumerate(body) if names & ({*_reads(s)} | _assigned([s]))
        }
        kinds = {entry.kind for entry in mine}
        if (
            len(kinds) != 1
            or users != {j for j, _ in chain}
            or not all(map(local, names - {acc}))
        ):
            continue
        (kind,) = kinds
        replay: ast.If | None = None
        if kind is _Kind.MAX:
            if len(mine) != 1 or not _has_max_identity(acc, preceding, root, loop):
                continue
            if not _zero_sign_unobserved(root, loop, acc):
                if can_replay_visible_max is None or not can_replay_visible_max(
                    loop, mine[0].call, acc, root.body
                ):
                    continue
                # Capture the original collective order before changing its
                # loop. This restores the visible zero sign and NaN result.
                val = ast.Name(acc, ast.Load())
                replay = ast.If(
                    test=_parse_expr("v == 0.0 or metal.isnan(v)", v=val),
                    body=[
                        _assign(acc, _parse_expr(kind.identity)),
                        copy.deepcopy(loop),
                    ],
                    orelse=[],
                )
        direct_fold = (
            _direct_fp32_final_fold(
                mine[0], acc, chain, loop, root, preceding, float_buffers
            )
            if compensate_sums
            and not fast_math
            and kind is _Kind.SUM
            and len(mine) == 1
            else None
        )
        for entry in mine:
            part = f"{entry.result}_carry"
            while part in taken:
                part += "_"
            taken.add(part)
            carry = ast.Name(part, ast.Load())
            hoisted = copy.deepcopy(entry.call)
            value = hoisted.args[2]
            hoisted.args[2] = _parse_expr("static_cast(float, p)", p=carry)
            before.append(_parse(f"{part} = {kind.identity}"))
            partial = _parse_expr("static_cast(float, v)", v=value)
            after.append(_assign(entry.result, hoisted))
            if (
                kind is _Kind.SUM
                and not fast_math
                and compensate_positive_sum is not None
                and _is_float_cast(cast("ast.Assign", body[entry.at]).value)
                and compensate_positive_sum(loop, entry.call)
            ):
                correction, expanded[entry.at] = _positive_exp_kahan_step(
                    part, partial, taken
                )
                before.append(correction)
                if compensated_loops is not None:
                    # Counted row transposition requires the positive path's
                    # actual emission. A generic pair does not nominate it.
                    compensated_loops.add(loop)
            elif entry.compensate or direct_fold is not None:
                tile_error = None
                if direct_fold is not None:
                    # Retain the old high-part order: reduce each lane's
                    # tile before adding it to the running high. Flattening
                    # these additions can introduce finite overflow when
                    # opposite-sign terms cancel inside a later tile.
                    fold, term = direct_fold
                    tile = _uncast(entry.call.args[2])
                    assert isinstance(tile, ast.Name)
                    init, local_steps, tile_error = _compensated_step(
                        tile.id, term, taken
                    )
                    assert isinstance(tile_error, ast.Name)
                    expanded[entry.at - 2] = [body[entry.at - 2], init]
                    fold.body = [*fold.body[:-1], *local_steps]
                correction, steps, residual = _compensated_step(
                    part, partial, taken, term_error=tile_error
                )
                expanded[entry.at] = steps
                before.append(correction)
                # Preserve each high addition's rounding residual during
                # both SIMD and shared-memory merges, not only in the lane.
                assert isinstance(hoisted.func, ast.Attribute)
                hoisted.func.attr = COMPENSATED_SUM
                hoisted.args[2] = _parse_expr("float2(p, e)", p=carry, e=residual)
            else:
                body[entry.at] = _assign(part, _combine(kind, carry, partial))
            body[entry.add] = _assign(entry.target, ast.Name(entry.other, ast.Load()))
            dropped.update(entry.passes)
            previous = _parse_expr(f"static_cast(float, {acc})")
            combined = _combine(kind, previous, ast.Name(entry.result, ast.Load()))
            after.append(_assign(acc, _parse_expr("static_cast(float, v)", v=combined)))
        if replay is not None:
            after.append(replay)
    loop.body = [
        replacement
        for j, stmt in enumerate(body)
        if j not in dropped
        for replacement in expanded.get(j, [stmt])
    ]
    if after and (ran := _ran(loop)) is not None:
        after = [ast.If(test=ran, body=after, orelse=[])]
    return before, after


def _ascending_range(loop: ast.For) -> bool:
    """Whether ``loop`` runs over ``range`` or ``tl.range`` with a step not a
    negative literal: the ascending loops whose trip test is ``begin < end``
    (``_ran``), as the walker emits them.  A fragment or register run loop
    has other arguments, and a descending ``hl.grid`` another test."""
    call = loop.iter
    if not isinstance(call, ast.Call) or ast.unparse(call.func) not in (
        "range",
        "tl.range",
    ):
        return False
    step = call.args[2] if len(call.args) > 2 else None
    return not (
        isinstance(step, ast.UnaryOp)
        and isinstance(step.op, ast.USub)
        and isinstance(step.operand, ast.Constant)
    )


def _ran(loop: ast.For) -> ast.expr | None:
    """``begin < end`` of a loop over ``range(begin, end, ...)`` or
    ``range(end)`` (``tl.range`` too), None when its bounds are constants it
    runs between."""
    assert isinstance(loop.iter, ast.Call)
    args = loop.iter.args
    begin, end = (ast.Constant(0), args[0]) if len(args) == 1 else args[:2]
    if (
        isinstance(begin, ast.Constant)
        and isinstance(end, ast.Constant)
        and isinstance(begin.value, int)
        and isinstance(end.value, int)
        and begin.value < end.value
    ):
        return None
    return ast.Compare(
        left=copy.deepcopy(begin), ops=[ast.Lt()], comparators=[copy.deepcopy(end)]
    )


def _passed(stmt: ast.stmt, name: str) -> str | None:
    """The target of ``target = name`` or ``target = static_cast(float,
    name)``."""
    target = _target(stmt)
    if target is None:
        return None
    assert isinstance(stmt, ast.Assign)
    value = _uncast(stmt.value)
    return target if isinstance(value, ast.Name) and value.id == name else None


def _chain(
    acc: str, links: dict[str, list[tuple[int, str]]]
) -> list[tuple[int, str]] | None:
    """The links (statement, target) from a read of ``acc`` to the link that
    assigns it, in the body's order, each the one link that reads the name
    the link before it assigned; None when they don't form one."""
    chain: list[tuple[int, str]] = []
    seen = {acc}
    name, last = acc, -1
    while True:
        nxt = links.get(name, [])
        if len(nxt) != 1:
            return None
        ((at, target),) = nxt
        if at <= last:
            return None
        chain.append((at, target))
        if target == acc:
            return chain
        if target in seen:
            return None
        seen.add(target)
        name, last = target, at


def _add(stmt: ast.stmt, result: str) -> tuple[str, str] | None:
    """(target, other) of ``target = [cast] (other + result)`` or of
    ``target = [cast] (result + other)``, ``other`` a name."""
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return None
    add = _uncast(stmt.value)
    if not (isinstance(add, ast.BinOp) and isinstance(add.op, ast.Add)):
        return None
    left, right = _uncast(add.left), _uncast(add.right)
    if isinstance(left, ast.Name) and left.id == result:
        other = right
    elif isinstance(right, ast.Name) and right.id == result:
        other = left
    else:
        return None
    if not isinstance(other, ast.Name):
        return None
    return stmt.targets[0].id, other.id


def _combine(kind: _Kind, left: ast.expr, right: ast.expr) -> ast.expr:
    if kind is _Kind.SUM:
        return ast.BinOp(left=left, op=ast.Add(), right=right)
    return _parse_expr("c10.metal.max(a, b)", a=left, b=right)


def _maximum(stmt: ast.stmt, result: str) -> tuple[str, str] | None:
    target = _target(stmt)
    if target is None:
        return None
    assert isinstance(stmt, ast.Assign)
    call = _uncast(stmt.value)
    if not _named_call(call, "c10.metal.max", 2):
        return None
    left, right = map(_uncast, call.args)
    # torch.maximum's emitter harmonizes the two operands with an identical
    # decltype(a + b). Strip this form only for those same two operands; the
    # resulting types are both proved FP32 (collective and carried identity).
    if all(_is_promoting_cast(arg) for arg in (left, right)):
        assert isinstance(left, ast.Call) and isinstance(right, ast.Call)
        a, b = left.args[1], right.args[1]
        if not isinstance(a, ast.Name) or not isinstance(b, ast.Name):
            return None
        dtype = f"decltype({a.id} + {b.id})"
        if any(ast.unparse(arg.args[0]) != dtype for arg in (left, right)):
            return None
        left, right = a, b
    # Match the carry's form, ``max(carry, result)`` with ``result`` the
    # collective's; which operand wins a tie does not matter, since
    # ``_zero_sign_unobserved`` proves that no consumer sees the sign of a
    # tied zero.
    if (
        isinstance(left, ast.Name)
        and isinstance(right, ast.Name)
        and right.id == result
    ):
        return target, left.id
    return None


def _named_call(node: ast.AST, name: str, arity: int) -> TypeGuard[ast.Call]:
    return (
        isinstance(node, ast.Call)
        and not node.keywords
        and len(node.args) == arity
        and ast.unparse(node.func) == name
    )


def _is_promoting_cast(node: ast.expr) -> bool:
    return _named_call(node, "static_cast", 2) and _named_call(
        node.args[0], "decltype", 1
    )


def _has_max_identity(
    acc: str, preceding: list[ast.stmt], root: ast.Module, loop: ast.For
) -> bool:
    defs = [stmt for stmt in preceding if _target(stmt) == acc]
    if len(defs) != 1:
        return False
    (stmt,) = defs
    assert isinstance(stmt, ast.Assign)
    if ast.unparse(stmt.value) != _Kind.MAX.identity:
        return False
    # Reject an intervening write (including conditional writes), and names
    # reused in a different scope, rather than assuming the initial type.
    excluded = set(ast.walk(loop)) | set(ast.walk(stmt))
    return not any(
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Store)
        and node.id == acc
        and node not in excluded
        for node in ast.walk(root)
    )


def _zero_sign_unobserved(root: ast.Module, loop: ast.For, acc: str) -> bool:
    """Prove all post-loop reads discard the sign of a tied zero.

    c10's strict max propagates NaNs; which of two equal operands it returns
    is unspecified, so moving the collective can change which of -0 and +0
    wins. For now prove only the softmax-shaped consumers: precise exp,
    optionally after one subtraction and any simple aliases. A store,
    reciprocal, or an unknown op can observe the sign and so keeps the
    original reduction order.
    """
    parents = {
        child: node for node in ast.walk(root) for child in ast.iter_child_nodes(node)
    }
    inside = set(ast.walk(loop))
    loads: dict[str, list[ast.Name]] = collections.defaultdict(list)
    defs: collections.Counter[str] = collections.Counter()
    for node in parents:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load):
                loads[node.id].append(node)
            elif isinstance(node.ctx, ast.Store):
                defs[node.id] += 1

    pending: list[tuple[ast.expr, bool]] = [
        (read, True) for read in loads[acc] if read not in inside
    ]
    if not pending:
        return False
    seen: set[tuple[ast.expr, bool]] = set()
    while pending:
        use, may_subtract = pending.pop()
        if (use, may_subtract) in seen:
            continue
        seen.add((use, may_subtract))
        parent = parents.get(use)
        if parent is None:
            return False
        if _named_call(parent, "metal.precise.exp", 1) and parent.args[0] is use:
            continue
        if _is_float_cast(parent) and parent.args[1] is use:
            pending.append((parent, may_subtract))
        elif (
            may_subtract
            and isinstance(parent, ast.BinOp)
            and isinstance(parent.op, ast.Sub)
        ):
            pending.append((parent, False))
        elif isinstance(parent, ast.Assign) and parent.value is use:
            name = _target(parent)
            if name is None or defs[name] != 1:
                return False
            pending.extend((read, may_subtract) for read in loads[name])
        else:
            return False
    return True


def _exposed(stmts: list[ast.stmt]) -> set[str]:
    """Names some statement of ``stmts`` reads before ``stmts`` assigns them."""
    seen: set[str] = set()
    exposed: set[str] = set()
    for s in stmts:
        exposed |= {*_reads(s)} - seen
        seen |= _assigned([s])
    return exposed


def _assign(name: str, value: ast.expr) -> ast.stmt:
    return ast.Assign(targets=[ast.Name(name, ast.Store())], value=value, lineno=0)


def _parse(src: str) -> ast.stmt:
    return ast.parse(src).body[0]


def _parse_expr(src: str, **subs: ast.expr) -> ast.expr:
    tree = ast.parse(src, mode="eval").body

    class Sub(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            return copy.deepcopy(subs[node.id]) if node.id in subs else node

    return Sub().visit(tree)
