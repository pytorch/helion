"""Fold a rolled max and the exp-sum that subtracts it into one loop.

A rolled softmax, log-softmax or cross-entropy row (``reduction_loops``)
reduces the row twice, each reduction in a loop of its own, so the second
loop reads the row again::

    m_acc = tl.full([_BLOCK_SIZE_0, _REDUCTION_BLOCK_1], float("-inf"), tl.float32)
    for roffset_1 in tl.range(0, 131072, _REDUCTION_BLOCK_1):
        rindex_1 = roffset_1 + tl.arange(0, _REDUCTION_BLOCK_1).to(tl.int32)
        x = tl.load(logits + (indices_0[:, None] * 131072 + rindex_1[None, :]), None)
        v_0 = tl.maximum(m_acc, x)
        m_acc = v_0
    m = tl.cast(tl.reshape(tl.max(m_acc, 1), [_BLOCK_SIZE_0, 1]), tl.float32)
    s_acc = tl.full([_BLOCK_SIZE_0, _REDUCTION_BLOCK_1], 0, tl.float32)
    for roffset_1 in tl.range(0, 131072, _REDUCTION_BLOCK_1):
        rindex_1 = roffset_1 + tl.arange(0, _REDUCTION_BLOCK_1).to(tl.int32)
        m_copy = m
        x_1 = tl.load(logits + (indices_0[:, None] * 131072 + rindex_1[None, :]), None)
        v_1 = fast_expf(x_1 - m_copy)
        v_2 = s_acc + v_1
        s_acc = v_2
    s = tl.cast(
        tl.reshape(tl.sum(s_acc.to(tl.float32), 1), [_BLOCK_SIZE_0, 1]), tl.float32
    )

Each lane of the accumulators can instead keep its running max and its sum
relative to that max (the online softmax of Milakov and Gimelshein), and the
lanes' sums are rescaled to the row's max before the sum across them, so the
row is read once::

    m_acc = tl.full([_BLOCK_SIZE_0, _REDUCTION_BLOCK_1], float("-inf"), tl.float32)
    s_acc = tl.full([_BLOCK_SIZE_0, _REDUCTION_BLOCK_1], 0, tl.float32)
    for roffset_1 in tl.range(0, 131072, _REDUCTION_BLOCK_1):
        rindex_1 = roffset_1 + tl.arange(0, _REDUCTION_BLOCK_1).to(tl.int32)
        x = tl.load(logits + (indices_0[:, None] * 131072 + rindex_1[None, :]), None)
        v_0 = tl.maximum(m_acc, x)
        m_acc_scale = fast_expf(-tl.abs(m_acc - x))
        s_acc = tl.fma(
            s_acc,
            tl.where(m_acc == v_0, 1.0, m_acc_scale),
            tl.where(x == v_0, 1.0, m_acc_scale),
        )
        m_acc = v_0
    m_acc_row = tl.max(m_acc, 1)
    m = tl.cast(tl.reshape(m_acc_row, [_BLOCK_SIZE_0, 1]), tl.float32)
    s_acc = tl.where(
        m_acc == tl.expand_dims(m_acc_row, 1),
        s_acc,
        s_acc * fast_expf(m_acc - tl.expand_dims(m_acc_row, 1)),
    )
    s_acc_row = tl.sum(s_acc.to(tl.float32), 1)
    s_acc_row = tl.where(
        (m_acc_row == float("inf")) | (m_acc_row == float("-inf")) & (s_acc_row != 0),
        float("nan"),
        s_acc_row,
    )
    s = tl.cast(tl.reshape(s_acc_row, [_BLOCK_SIZE_0, 1]), tl.float32)

The update is Inductor's one-exp combine (``online_softmax_combine`` of
``torch._inductor.runtime.triton_helpers``): of the factor ``exp(m - m')``
that rescales the sum and the term ``exp(x - m')`` it adds, one is 1 and the
other ``exp(-|m - x|)``, so each element takes one exp, as in the second
loop, with the exp the second loop's terms use.  The max's statements are
kept, so the row's max is the same value as before.  When the max's operand
is masked (``t if c else -inf``), so is the term the update adds: a masked
element adds 0, as its term in the second loop does, and its -inf leaves the
lane's max and sum as they were.  The sum keeps the special values of the
two loops: a lane whose max is -inf counts its unmasked elements (each
-inf, under a factor of 1), and its count drops to 0 when its max grows or
the row's max is larger, as each such term of the second loop is
``exp(-inf - m) = 0``; a row whose max is -inf sums ``exp(-inf - -inf)``,
NaN, over its unmasked elements in the second loop, and the fix after the
sum makes its nonzero count NaN (a row without an unmasked element leaves
both sums 0); a row whose max is +inf sums ``exp(inf - inf)``, NaN, too, as
the fix makes it; and a NaN element makes the sum NaN through its factor,
which stays NaN through every rescale (``NaN * 0``), although
``fast_math``'s ``tl.maximum`` drops the NaN from the max.

For finite values the fold moves the sum's rounding, not its order of
magnitude: each term is ``exp`` of an argument at most 0, against the lane's
running max instead of the row's, times one rescale per growth of the lane's
max and a last one to the row's.  Both forms sum each lane in sequence, so
their worst-case error grows with the trip count.  On random rows they agree
within an ulp or two; where every trip grows a lane's max by the same small
step (a smooth ascending row), the rounding of the rescales adds up instead
of averaging out (in an fp32 emulation of rows ``linspace(-a, 0, V)``, up to
124 ulp over 512 trips, where the two loops stay within 1.1 ulp).  That is
less accurate than the two loops, and so than eager, so the fold is an
approximation the kernel opts in to with ``fast_math``.

The fold needs the second loop to be a copy of the first: the same target
and ``tl.range``, on names neither loop nor the statements between them
assign; bodies and statements between the loops of plain
assignments of loads, casts and pointwise math; the max update ``v =
tl.maximum(acc, t [if c else -inf])`` and the sum update ``s = s + exp(t -
m) [if c else 0]``, with the same ``t`` and ``c`` once each body's
assignments are inlined (cache hints on loads aside), on names neither loop
nor the statements between them assign; ``m`` the row max the first loop's
reduction gives, broadcast back over the reduced axis; each accumulator a
``tl.full`` of the same shape and float dtype starting at -inf or 0, read
only by its update and its reduction; and the second loop's names read
nowhere after it.  The second loop then adds nothing the first does not
compute, and is dropped.  Codegen writes such a pair for ``torch.amax`` and a
``torch.sum`` of ``torch.exp(x - amax)`` (``torch.softmax``,
``torch.log_softmax``, a cross-entropy) over a rolled reduction dim.  The
Triton backend folds it when the config asks for ``reduction_fusion`` and
the kernel sets ``fast_math`` (``TritonBackend.finalize_kernel_def``);
without the setting the two loops stay as codegen wrote them.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import dataclasses
from typing import TYPE_CHECKING
from typing import cast

from ..ast_extension import ExtendedAST
from ..ast_extension import clone_ast
from ..ast_extension import create
from ..ast_extension import statement_from_string

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator
    from collections.abc import Iterator

#: Largest tree the match inlines a value into, in AST nodes.
MAX_INLINED_NODES = 1024
#: The reductions a rolled ``torch.amax`` ends in (``reduction_expr``).
_MAX_REDUCTIONS = frozenset({"tl.max", "helion_triton_helpers.max_propagate_nan"})
#: Inductor's exps, which a term may take besides the compiler's
#: ``fast_expf`` (``_is_exp``); the rescales use the term's own.
_EXPS = frozenset({"tl_math.exp", "libdevice.exp", "tl.exp"})
_FLOAT_DTYPES = frozenset({"tl.float32", "tl.float64"})
#: The calls a loop body or a statement between the loops may make: reads,
#: casts, shapes, pointwise math and reductions, none of which writes memory.
_PURE_CALLS = frozenset(
    {
        "float",
        "tl.abs",
        "tl.arange",
        "tl.broadcast_to",
        "tl.cast",
        "tl.cos",
        "tl.exp",
        "tl.exp2",
        "tl.expand_dims",
        "tl.fma",
        "tl.full",
        "tl.load",
        "tl.log",
        "tl.log2",
        "tl.make_block_ptr",
        "tl.max",
        "tl.maximum",
        "tl.min",
        "tl.minimum",
        "tl.reshape",
        "tl.sin",
        "tl.sqrt",
        "tl.sum",
        "tl.where",
        "tl.zeros",
        "helion_triton_helpers.integer_full",
        "helion_triton_helpers.max_propagate_nan",
        # Inductor's pointwise helpers; its others store, assert or take
        # inline assembly.
        "triton_helpers.div_floor_integer",
        "triton_helpers.fp8e4m3fn_to_float32",
        "triton_helpers.maximum",
        "triton_helpers.minimum",
        "triton_helpers.nextafter",
        "triton_helpers.pow_integer",
        "triton_helpers.promote_to_tensor",
        "triton_helpers.remainder_integer",
        "triton_helpers.rounding_to_int",
        "triton_helpers.trunc_to_float",
    }
)
_PURE_PREFIXES = ("tl_math.", "libdevice.")
#: Methods a pure statement may call: a cast, and a tensor descriptor's read.
_PURE_METHODS = frozenset({"to", "load"})
#: The modules whose functions the generated code calls by attribute.
_MODULES = frozenset(
    {"tl", "tl_math", "libdevice", "triton_helpers", "helion_triton_helpers"}
)
#: Keywords of ``tl.load`` that change where it reads from, not what it reads.
_LOAD_HINTS = frozenset({"cache_modifier", "eviction_policy"})


def fold_online_softmax(fn_def: ast.FunctionDef) -> int:
    """Fold every rolled max and exp-sum pair of the kernel ``fn_def`` into
    one loop, in place; return how many were folded."""
    taken = {a.arg for a in fn_def.args.args} | {
        n.id for n in ast.walk(fn_def) if isinstance(n, ast.Name)
    }
    folded = 0
    for block in list(_blocks(fn_def.body)):
        i = 0
        while i < len(block):
            if _fold_at(block, i, fn_def, taken):
                folded += 1
            i += 1
    return folded


def _blocks(block: list[ast.stmt]) -> Iterator[list[ast.stmt]]:
    """``block`` and every statement list under it."""
    yield block
    for stmt in block:
        for field in ("body", "orelse"):
            inner = getattr(stmt, field, None)
            if isinstance(inner, list) and inner and isinstance(inner[0], ast.stmt):
                yield from _blocks(inner)


@dataclasses.dataclass
class _Update:
    """An accumulator's update in a loop body: ``nxt = combine(acc, value)``
    at ``at`` then ``acc = nxt`` at ``store``, or ``acc = combine(acc,
    value)`` at both (``nxt`` None)."""

    at: int
    store: int
    acc: str
    nxt: str | None
    value: ast.expr


def _fold_at(
    block: list[ast.stmt], i: int, root: ast.FunctionDef, taken: set[str]
) -> bool:
    """Fold the pair whose max loop is ``block[i]``, if it is one; return
    whether it was."""
    loop1 = block[i]
    if not _is_range_loop(loop1):
        return False
    assert isinstance(loop1, ast.For)
    j = next(
        (k for k in range(i + 1, len(block)) if isinstance(block[k], ast.For)), None
    )
    if j is None or j + 1 >= len(block) or not _is_range_loop(block[j]):
        return False
    loop2 = block[j]
    assert isinstance(loop2, ast.For)
    if ast.dump(loop2.target) != ast.dump(loop1.target) or ast.dump(
        loop2.iter
    ) != ast.dump(loop1.iter):
        return False
    between = block[i + 1 : j]
    if not all(map(_pure_assign, (*loop1.body, *loop2.body, *between))):
        return False
    assert isinstance(loop1.iter, ast.Call)
    if not all(map(_pure, (*loop1.iter.args, *loop1.iter.keywords))):
        return False
    for update in _updates(loop1.body, _is_max):
        if _fold_pair(block, i, j, update, root, taken):
            return True
    return False


def _fold_pair(
    block: list[ast.stmt],
    i: int,
    j: int,
    max_update: _Update,
    root: ast.FunctionDef,
    taken: set[str],
) -> bool:
    loop1, loop2 = block[i], block[j]
    assert isinstance(loop1, ast.For) and isinstance(loop2, ast.For)
    body1, body2 = loop1.body, loop2.body
    between = block[i + 1 : j]
    acc_max = max_update.acc
    sums = list(_updates(body2, _is_add))
    if len(sums) != 1:
        return False
    (sum_update,) = sums
    acc_sum = sum_update.acc
    # The second loop carries only its sum.
    if _upward_exposed(body2) & _assigned(body2) != {acc_sum}:
        return False
    reads = collections.Counter(_reads(root))
    stores = collections.Counter(
        n.id
        for n in ast.walk(root)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )
    # Each accumulator: assigned by its init and its update, read by its
    # update and its reduction.
    if (
        any(reads[acc] != 2 or stores[acc] != 2 for acc in (acc_max, acc_sum))
        or acc_max == acc_sum
    ):
        return False
    init_max = _init(block, i, acc_max, float("-inf"))
    init_sum = _init(block, j, acc_sum, 0.0)
    if init_max is None or init_sum is None:
        return False
    k_max, shape, dtype = init_max
    k_sum, sum_shape, sum_dtype = init_sum
    if (
        ast.dump(shape) != ast.dump(sum_shape)
        or dtype != sum_dtype
        or dtype not in _FLOAT_DTYPES
        or not (k_sum < i or i < k_sum < j)
    ):
        return False
    # The max's reduction, between the loops; the sum's, right after them.
    k_red = next((k for k in range(i + 1, j) if acc_max in _reads(block[k])), None)
    if k_red is None:
        return False
    max_red = _reduction(block[k_red], acc_max, _MAX_REDUCTIONS, dtype)
    sum_red = _reduction(block[j + 1], acc_sum, frozenset({"tl.sum"}), dtype)
    if max_red is None or sum_red is None:
        return False
    max_call, axis = max_red
    sum_call, sum_axis = sum_red
    reduced_max = _target(block[k_red])
    assert reduced_max is not None
    if sum_axis != axis or stores[reduced_max] != 1:
        return False
    keepdim = _reduced_shape(block[k_red], max_call, dtype, shape, axis)
    if keepdim is None:
        return False

    # The max's operand t [if c else -inf] and the sum's term exp(t - m) [if c
    # else 0], each inlined through its body.
    value = _inline(body1[: max_update.at], max_update.value)
    term = _inline(body2[: sum_update.at], sum_update.value)
    if value is None or term is None:
        return False
    cond1, value1 = _select(value, _is_neg_inf)
    cond2, exp_call = _select(term, _is_zero)
    if not (
        isinstance(exp_call, ast.Call)
        and _is_exp(exp_call.func)
        and len(exp_call.args) == 1
        and not exp_call.keywords
        and isinstance(diff := exp_call.args[0], ast.BinOp)
        and isinstance(diff.op, ast.Sub)
    ):
        return False
    value2 = diff.left
    if _key(value1) != _key(value2) or (_key(cond1) if cond1 is not None else None) != (
        _key(cond2) if cond2 is not None else None
    ):
        return False
    # m: the row max, read through the statements between its reduction and
    # the second loop.
    row_max = _inline(block[k_red + 1 : j], diff.right)
    if row_max is None or not _is_row_max(row_max, reduced_max, keepdim, shape, axis):
        return False
    # t and c are on names neither loop, nor the statements between them,
    # assign (the loops' target aside, which each trip assigns): then the
    # first loop's value is the second's, trip by trip.  The range reads none
    # of them, nor the target, which holds the first loop's last trip after
    # it: then the second loop runs the first's trips.
    free = {*_reads(value2), *(_reads(cond2) if cond2 is not None else ())}
    assert isinstance(loop1.target, ast.Name)
    target = loop1.target.id
    moved = (
        _assigned(body1)
        | _assigned(body2)
        | _assigned(between)
        | {acc_max, acc_sum, reduced_max}
    ) - {target}
    if free & moved or {*_reads(loop1.iter)} & (moved | {target}):
        return False
    # No code reads a value the second loop leaves in its names.
    if (_assigned(body2) - {acc_sum}) & _read_after(block, j, root, reads):
        return False
    # The select that masks the max's operand, whose condition masks the
    # sum's terms too.
    mask_where = None
    if cond1 is not None:
        mask_where = _masking_where(body1[: max_update.at], max_update.value)
        if mask_where is None:
            return False

    _rewrite(
        block,
        i,
        j,
        k_red,
        k_sum,
        max_update,
        sum_update,
        max_call,
        sum_call,
        axis,
        exp_call.func,
        mask_where,
        root,
        taken,
    )
    return True


def _masking_where(body: list[ast.stmt], node: ast.expr) -> ast.Call | None:
    """The ``tl.where(c, t, -inf)`` of ``body`` that ``node`` is, or names
    through copies (each name assigned once in ``body``); None when it is
    another value."""
    values = {}
    counts = collections.Counter(_target(stmt) for stmt in body)
    for stmt in body:
        target = _target(stmt)
        if target is not None and counts[target] == 1:
            assert isinstance(stmt, ast.Assign)
            values[target] = stmt.value
    while isinstance(node, ast.Name) and node.id in values:
        node = values.pop(node.id)
    if isinstance(node, ast.Call) and _select(node, _is_neg_inf)[0] is not None:
        return node
    return None


def _rewrite(
    block: list[ast.stmt],
    i: int,
    j: int,
    k_red: int,
    k_sum: int,
    max_update: _Update,
    sum_update: _Update,
    max_call: ast.Call,
    sum_call: ast.Call,
    axis: int,
    exp_fn: ast.expr,
    mask_where: ast.Call | None,
    root: ast.FunctionDef,
    taken: set[str],
) -> None:
    loop1, loop2 = block[i], block[j]
    assert isinstance(loop1, ast.For) and isinstance(loop2, ast.For)
    body1 = loop1.body
    acc_max, acc_sum = max_update.acc, sum_update.acc
    sum_stmt = loop2.body[sum_update.at]
    max_red, sum_red, sum_init = block[k_red], block[j + 1], block[k_sum]
    between = block[k_red + 1 : j]
    row_max = _fresh(f"{acc_max}_row", taken)
    row_sum = _fresh(f"{acc_sum}_row", taken)

    # The sum's work, where the second loop was: rescale each lane to the
    # row's max, sum the lanes, give the special rows their sum.
    lane_max = f"tl.expand_dims({row_max}, {axis})"
    with _location(sum_stmt):
        after_sum = [
            statement_from_string(
                f"{acc_sum} = tl.where({acc_max} == {lane_max}, {acc_sum}, "
                f"{acc_sum} * {{exp}}({acc_max} - {lane_max}))",
                exp=cast("ast.expr", clone_ast(exp_fn)),
            ),
            statement_from_string(f"{row_sum} = {{call}}", call=sum_call),
            statement_from_string(
                f"{row_sum} = tl.where(({row_max} == float('inf')) | "
                f"(({row_max} == float('-inf')) & ({row_sum} != 0)), "
                f"float('nan'), {row_sum})"
            ),
        ]
    _replace_node(sum_red, sum_call, _name(row_sum))
    block[j : j + 1] = after_sum
    # The row's max under a name of its own, which the rescale reads.
    with _location(max_red):
        max_row = statement_from_string(f"{row_max} = {{call}}", call=max_call)
    _replace_node(max_red, max_call, _name(row_max))
    block.insert(k_red, max_row)
    # The sum's accumulator starts with the max's.
    if k_sum > i:
        block.remove(sum_init)
        block.insert(block.index(loop1), sum_init)

    # The online update, between the max and its store.
    max_stmt = body1[max_update.at]
    assert isinstance(max_stmt, ast.Assign)
    call = max_stmt.value
    assert isinstance(call, ast.Call)
    with _location(max_stmt):
        before: list[ast.stmt] = []
        after: list[ast.stmt] = []
        nxt = max_update.nxt
        if nxt is None:
            # acc = tl.maximum(acc, t): the update reads the old max and the
            # new one, so the new one takes a name of its own.
            nxt = _fresh(f"{acc_max}_next", taken)
            max_stmt.targets = [_name(nxt, ast.Store())]
            after.append(statement_from_string(f"{acc_max} = {nxt}"))
        operand = call.args[1]
        if isinstance(operand, ast.Name):
            operand_name = operand.id
        else:
            operand_name = _fresh(f"{acc_max}_operand", taken)
            before.append(statement_from_string(f"{operand_name} = {{v}}", v=operand))
            call.args[1] = _name(operand_name)
        scale = _fresh(f"{acc_max}_scale", taken)
        term = f"tl.where({operand_name} == {nxt}, 1.0, {scale})"
        mask = None
        if mask_where is not None:
            # A masked element adds 0, as its term in the second loop does;
            # its operand, -inf, leaves the lane's max and so its sum alone.
            mask = _fresh(f"{acc_max}_mask", taken)
            term = f"tl.where({mask}, {term}, 0.0)"
        online = [
            statement_from_string(
                f"{scale} = {{exp}}(-tl.abs({acc_max} - {operand_name}))",
                exp=cast("ast.expr", clone_ast(exp_fn)),
            ),
            statement_from_string(
                f"{acc_sum} = tl.fma({acc_sum}, "
                f"tl.where({acc_max} == {nxt}, 1.0, {scale}), {term})"
            ),
        ]
    at = max_update.at
    body1[at : at + 1] = [*before, max_stmt, *online, *after]
    if mask_where is not None:
        # The mask under a name of its own, where the select computes it.
        assert mask is not None
        k = next(
            k
            for k, stmt in enumerate(body1)
            if any(node is mask_where for node in ast.walk(stmt))
        )
        with _location(body1[k]):
            body1.insert(
                k,
                statement_from_string(f"{mask} = {{c}}", c=mask_where.args[0]),
            )
        mask_where.args[0] = _name(mask)
    _drop_dead(block, between, root)


def _drop_dead(
    block: list[ast.stmt], candidates: list[ast.stmt], root: ast.FunctionDef
) -> None:
    """Drop the ``candidates`` of ``block`` that only reshape or copy a name
    into one nothing reads any more: what the second loop's copies of the
    row max read."""
    while True:
        read = set(_reads(root))
        dead = [
            stmt
            for stmt in candidates
            if stmt in block
            and (target := _target(stmt)) is not None
            and target not in read
            and isinstance(stmt, ast.Assign)
            and _is_view(stmt.value)
        ]
        if not dead:
            return
        for stmt in dead:
            block.remove(stmt)


def _is_view(node: ast.expr) -> bool:
    """Whether ``node`` only reshapes or copies a name (a subscript with
    ``None``, ``tl.reshape``, ``tl.expand_dims``, ``tl.broadcast_to``)."""
    return isinstance(node, (ast.Name, ast.Subscript)) or (
        isinstance(node, ast.Call)
        and ast.unparse(node.func)
        in ("tl.reshape", "tl.expand_dims", "tl.broadcast_to")
    )


def _name(name: str, ctx: ast.expr_context | None = None) -> ast.Name:
    return create(ast.Name, id=name, ctx=ctx or ast.Load())


@contextlib.contextmanager
def _location(node: ast.AST) -> Generator[None, None, None]:
    """New statements take ``node``'s source location, for their comments."""
    if isinstance(node, ExtendedAST):
        with node._location:
            yield
    else:
        yield


def _replace_node(stmt: ast.stmt, old: ast.AST, new: ast.expr) -> None:
    """Replace the node ``old`` (by identity) under ``stmt`` with ``new``."""

    class Replace(ast.NodeTransformer):
        def visit(self, node: ast.AST) -> ast.AST:
            if node is old:
                return new
            return super().visit(node)

    Replace().visit(stmt)


def _is_range_loop(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.For)
        and not stmt.orelse
        and bool(stmt.body)
        and isinstance(stmt.target, ast.Name)
        and isinstance(stmt.iter, ast.Call)
        and ast.unparse(stmt.iter.func) == "tl.range"
    )


def _is_max(call: ast.expr, acc: str) -> ast.expr | None:
    """``value`` of ``tl.maximum(acc, value)`` (``tl.PropagateNan.ALL`` or
    not)."""
    if (
        isinstance(call, ast.Call)
        and ast.unparse(call.func) == "tl.maximum"
        and not call.keywords
        and (
            len(call.args) == 2
            or (
                len(call.args) == 3
                and ast.unparse(call.args[2]) == "tl.PropagateNan.ALL"
            )
        )
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == acc
    ):
        return call.args[1]
    return None


def _is_add(add: ast.expr, acc: str) -> ast.expr | None:
    """``value`` of ``acc + value`` or ``value + acc``."""
    if not (isinstance(add, ast.BinOp) and isinstance(add.op, ast.Add)):
        return None
    if isinstance(add.left, ast.Name) and add.left.id == acc:
        return add.right
    if isinstance(add.right, ast.Name) and add.right.id == acc:
        return add.left
    return None


def _updates(
    body: list[ast.stmt], combine: Callable[[ast.expr, str], ast.expr | None]
) -> Iterator[_Update]:
    """The accumulator updates of ``body`` of the form ``combine`` matches:
    ``acc = combine(acc, value)``, or ``nxt = combine(acc, value)`` and later
    ``acc = nxt``, each name assigned once in ``body``."""
    targets = [_target(stmt) for stmt in body]
    counts = collections.Counter(targets)
    for at, stmt in enumerate(body):
        target = targets[at]
        if target is None or counts[target] != 1:
            continue
        assert isinstance(stmt, ast.Assign)
        value = stmt.value
        if (found := combine(value, target)) is not None:
            yield _Update(at, at, target, None, found)
            continue
        if not isinstance(value, (ast.Call, ast.BinOp)):
            continue
        for store in range(at + 1, len(body)):
            later = body[store]
            acc = targets[store]
            if (
                acc is not None
                and counts[acc] == 1
                and isinstance(later, ast.Assign)
                and isinstance(later.value, ast.Name)
                and later.value.id == target
                and (found := combine(value, acc)) is not None
            ):
                yield _Update(at, store, acc, target, found)
                break


def _init(
    block: list[ast.stmt], before: int, name: str, value: float
) -> tuple[int, ast.expr, str] | None:
    """(index, shape, dtype) of the last statement of ``block`` before
    ``before`` that assigns ``name``, when it is ``name = tl.full(shape,
    value, dtype)``."""
    for k in range(before - 1, -1, -1):
        stmt = block[k]
        if name not in _assigned([stmt]):
            continue
        if _target(stmt) != name:
            return None
        assert isinstance(stmt, ast.Assign)
        call = stmt.value
        if (
            isinstance(call, ast.Call)
            and ast.unparse(call.func) == "tl.full"
            and len(call.args) == 3
            and not call.keywords
            and isinstance(call.args[0], ast.List)
            and _literal(call.args[1]) == value
        ):
            return k, call.args[0], ast.unparse(call.args[2])
        return None
    return None


def _reduction(
    stmt: ast.stmt, acc: str, functions: frozenset[str], dtype: str
) -> tuple[ast.Call, int] | None:
    """(call, axis) of the one ``f(acc[.to(dtype)], axis)`` of ``stmt``, a
    ``name = ...`` assignment that reads ``acc`` there only, ``f`` one of
    ``functions`` and ``dtype`` the accumulator's."""
    if _target(stmt) is None or _reads(stmt).count(acc) != 1:
        return None
    for node in ast.walk(stmt):
        if (
            isinstance(node, ast.Call)
            and ast.unparse(node.func) in functions
            and len(node.args) == 2
            and not node.keywords
            and isinstance(node.args[1], ast.Constant)
            and type(node.args[1].value) is int
            and acc in _reads(node.args[0])
        ):
            operand = node.args[0]
            if isinstance(operand, ast.Call) and _is_method(operand, "to"):
                if not (
                    len(operand.args) == 1
                    and not operand.keywords
                    and ast.unparse(operand.args[0]) == dtype
                ):
                    return None
                operand = cast("ast.Attribute", operand.func).value
            if isinstance(operand, ast.Name) and operand.id == acc:
                return node, node.args[1].value
            return None
    return None


def _reduced_shape(
    stmt: ast.stmt, call: ast.Call, dtype: str, shape: ast.expr, axis: int
) -> bool | None:
    """Whether the max's reduction ``stmt`` keeps the reduced axis (its
    ``call`` reshaped to ``shape`` with a 1 there), with only casts to
    ``dtype`` around it; None for any other form."""
    assert isinstance(stmt, ast.Assign)
    node = stmt.value
    keepdim = False
    while node is not call:
        if not isinstance(node, ast.Call) or node.keywords:
            return None
        func = ast.unparse(node.func)
        if func == "tl.cast" and len(node.args) == 2:
            if ast.unparse(node.args[1]) != dtype:
                return None
        elif func == "tl.reshape" and len(node.args) == 2 and not keepdim:
            if ast.dump(node.args[1]) != ast.dump(_keepdim_shape(shape, axis)):
                return None
            keepdim = True
        else:
            return None
        node = node.args[0]
    return keepdim


def _keepdim_shape(shape: ast.expr, axis: int) -> ast.expr:
    assert isinstance(shape, ast.List)
    elts = [ast.Constant(1) if k == axis else elt for k, elt in enumerate(shape.elts)]
    return ast.List(elts=elts, ctx=ast.Load())


def _is_row_max(
    node: ast.expr, reduced: str, keepdim: bool, shape: ast.expr, axis: int
) -> bool:
    """Whether ``node`` is the row max ``reduced`` with the reduced axis of
    the accumulators' ``shape`` (1 long) back in place: ``reduced`` itself
    when its reduction keeps the axis, else ``reduced[:, None]`` (``None``
    at ``axis``), ``tl.reshape`` to that shape or ``tl.expand_dims`` at
    ``axis``; any of them broadcast to ``shape``."""
    assert isinstance(shape, ast.List)
    ndim = len(shape.elts)
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "tl.broadcast_to"
        and len(node.args) == 2
        and ast.dump(node.args[1]) == ast.dump(shape)
    ):
        node = node.args[0]
    if isinstance(node, ast.Name):
        return keepdim and node.id == reduced
    if keepdim:
        return False
    if isinstance(node, ast.Subscript):
        index = node.slice
        elts = index.elts if isinstance(index, ast.Tuple) else [index]
        return (
            isinstance(node.value, ast.Name)
            and node.value.id == reduced
            and len(elts) == ndim
            and all(
                (_is_none(elt) if k == axis else _is_full_slice(elt))
                for k, elt in enumerate(elts)
            )
        )
    if isinstance(node, ast.Call) and len(node.args) == 2 and not node.keywords:
        func = ast.unparse(node.func)
        arg = node.args[0]
        if not (isinstance(arg, ast.Name) and arg.id == reduced):
            return False
        if func == "tl.reshape":
            return ast.dump(node.args[1]) == ast.dump(_keepdim_shape(shape, axis))
        if func == "tl.expand_dims":
            return _literal(node.args[1]) == axis
    return False


def _is_none(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _is_full_slice(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Slice)
        and node.lower is None
        and node.upper is None
        and node.step is None
    )


def _is_method(call: ast.Call, method: str) -> bool:
    return isinstance(call.func, ast.Attribute) and call.func.attr == method


def _select(
    node: ast.expr, is_other: Callable[[ast.expr], bool]
) -> tuple[ast.expr | None, ast.expr]:
    """(c, v) of ``tl.where(c, v, other)`` (``is_other(other)``), else (None,
    node)."""
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "tl.where"
        and len(node.args) == 3
        and not node.keywords
        and is_other(node.args[2])
    ):
        return node.args[0], node.args[1]
    return None, node


def _key(node: ast.expr) -> str:
    """``node``'s dump without the cache hints of its loads, which read the
    same values."""

    class Strip(ast.NodeTransformer):
        def visit_Call(self, node: ast.Call) -> ast.AST:
            self.generic_visit(node)
            if ast.unparse(node.func) == "tl.load":
                node.keywords = [k for k in node.keywords if k.arg not in _LOAD_HINTS]
            return node

    return ast.dump(Strip().visit(cast("ast.expr", clone_ast(node))))


def _is_exp(func: ast.expr) -> bool:
    """Whether a call of ``func`` is an exp: Inductor's (``_EXPS``), or the
    compiler's own ``fast_expf`` (its fast_math exp), under whichever name
    the kernel calls it (``compiler_libdevice_function``: ``fast_expf`` or a
    reserved name, which is a marker in a kernel with raw ``hl.inline_triton``
    code, where a bare ``fast_expf`` can be the raw code's own local)."""
    # Imported here: the device function's module imports the Triton backend,
    # which imports this module.
    from ..device_function import compiler_libdevice_function

    if isinstance(func, ast.Name):
        return compiler_libdevice_function(func.id) == "fast_expf"
    return ast.unparse(func) in _EXPS


def _pure_assign(stmt: ast.stmt) -> bool:
    """Whether ``stmt`` is ``name = value`` whose calls only read memory,
    cast, reshape or do pointwise math."""
    return _target(stmt) is not None and _pure(stmt)


def _pure(tree: ast.AST) -> bool:
    """Whether the calls of ``tree`` only read memory, cast, reshape or do
    pointwise math."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            if (
                func in _PURE_CALLS
                or func.startswith(_PURE_PREFIXES)
                or _is_exp(node.func)
            ):
                if func == "tl.load" and any(
                    k.arg == "volatile" for k in node.keywords
                ):
                    return False
                continue
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in _PURE_METHODS
                and not (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in _MODULES
                )
            ):
                continue
            return False
        if isinstance(node, (ast.Lambda, ast.NamedExpr, ast.Await, ast.Yield)):
            return False
    return True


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


def _inline(body: list[ast.stmt], node: ast.expr) -> ast.expr | None:
    """``node`` with each name ``body`` assigns replaced by its value,
    recursively; None when a statement of ``body`` is not ``name = value``,
    or when the inlined tree would pass :data:`MAX_INLINED_NODES` (a body
    that reuses an intermediate doubles its tree at each reuse)."""
    env: dict[str, ast.expr] = {}
    sizes: dict[str, int] = {}

    def size(value: ast.expr) -> int:
        return sum(
            sizes.get(n.id, 1)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            else 1
            for n in ast.walk(value)
        )

    for stmt in body:
        target = _target(stmt)
        if target is None:
            return None
        assert isinstance(stmt, ast.Assign)
        sizes[target] = size(stmt.value)
        if sizes[target] > MAX_INLINED_NODES:
            return None
        env[target] = _substitute(stmt.value, env)
    if size(node) > MAX_INLINED_NODES:
        return None
    return _substitute(node, env)


def _substitute(node: ast.expr, env: dict[str, ast.expr]) -> ast.expr:
    class Sub(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            if isinstance(node.ctx, ast.Load) and node.id in env:
                return cast("ast.expr", clone_ast(env[node.id]))
            return node

    return Sub().visit(cast("ast.expr", clone_ast(node)))


def _literal(node: ast.expr) -> float | None:
    """The number ``node`` spells: a numeric constant, ``float('-inf')`` or
    ``float('inf')``, negated or not, or ``tl.full([], value, dtype)``."""
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "tl.full"
        and len(node.args) == 3
        and isinstance(node.args[0], ast.List)
        and not node.args[0].elts
    ):
        return _literal(node.args[1])
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "float"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value in ("-inf", "inf")
    ):
        return float(node.args[0].value)
    sign = 1.0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node, sign = node.operand, -1.0
        if (found := _literal(node)) is not None:
            return sign * found
        return None
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return sign * node.value
    return None


def _is_neg_inf(node: ast.expr) -> bool:
    return _literal(node) == float("-inf")


def _is_zero(node: ast.expr) -> bool:
    return _literal(node) == 0.0


def _read_after(
    block: list[ast.stmt],
    k: int,
    root: ast.FunctionDef,
    reads: collections.Counter[str],
) -> set[str]:
    """Names some code may read after ``block[k]`` before assigning them.
    In an outer loop, the next trip runs the statements before ``block[k]``
    too, and the code after the outer loop reads what the last trip left;
    ``reads`` counts the names ``root`` reads."""
    after = _upward_exposed(block[k + 1 :])
    if block is not root.body:
        after |= _upward_exposed([*block[:k], *block[k + 1 :]])
        inside = collections.Counter(_reads(ast.Module(body=block, type_ignores=[])))
        after |= {n for n in reads if reads[n] != inside[n]}
    return after


def _upward_exposed(stmts: list[ast.stmt]) -> set[str]:
    """Names ``stmts`` may read before assigning them.  A loop's or an if's
    body reads what it reads before assigning it, and its assignments count
    for nothing after it, as it may not run."""
    seen: set[str] = set()
    exposed: set[str] = set()
    for s in stmts:
        if isinstance(s, (ast.For, ast.While, ast.If)):
            head = s.iter if isinstance(s, ast.For) else s.test
            exposed |= {*_reads(head)} - seen
            exposed |= (_upward_exposed(s.body) | _upward_exposed(s.orelse)) - seen
        else:
            exposed |= {*_reads(s)} - seen
            seen |= _assigned([s])
    return exposed


def _fresh(base: str, taken: set[str]) -> str:
    name = base
    while name in taken:
        name += "_"
    taken.add(name)
    return name
