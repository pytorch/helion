"""Fold the index arithmetic of lane loops over what their positions are
known to be (``affine_fold``).

A block wider than its threads is walked in a lane loop ``for L in
range(E)`` (``lane_fold.is_lane_loop``), each thread's position affine in
``L`` and its ``tid`` (``offset + 8 * tid[0] + L``), inside the tile loops
that step ``offset`` by the block.  A kernel that decodes a packed format
from that position divides it and takes remainders (llama.cpp's Q6_K: the
super-block ``k // 256``, then ``k % 256 // 128``, ``k % 128 // 32`` and
``k % 32``), which Metal computes per lane as written: a signed floor
division for each term, ``c10::metal::floor_divide``, and loads whose
addresses it can't tell are the same from one lane to the next.  Over the
facts that each enclosing tile loop's offset is a multiple of its step from
0, that ``L`` lies in ``[0, E)`` and each ``tid`` component in ``[0, launch
extent)``, :func:`fold_lane_loops` rewrites each such term to a sum of names
and of exact or floor quotients of them (``offset / 256``,
``(8 * tid[0]) / 128``): every term that doesn't depend on ``L`` is the same
expression in every lane, which Metal then computes once, with the loads it
addresses (a super-block's scale and ``d``, read once per K tile instead of
once per lane).  On an M5 Max, a Q6_K matmul decoding every position (the
benchmark's q6k_matmul kernel before its one-row mat-vec form, now
``helion._testing.metal_q6k.q6k_dequant_mm``) on its scalar lowering at one
row (1 x 4096 x 14336) ran 1.7-1.8x as fast (312 to 182 us at 32 K threads,
222 to 125 us at 64).

Only a lane loop's straight-line assignments fold (``affine_fold.fold``),
each to the value it had: every fact holds wherever the loop runs.  A
folded value is written only where everything it computes stays within
``int`` for every value of its names (``affine_fold.renders_within_int``):
its terms add up coefficients from several statements, which can multiply
or add past what any one statement did.  A loop
whose body assigns its own target, and a ``tid`` the kernel rebinds (an MPP
element loop's), take no fact.
"""

from __future__ import annotations

import ast
import copy
from typing import TYPE_CHECKING

from .affine_fold import Affine
from .affine_fold import Fact
from .affine_fold import fold
from .affine_fold import renders_within_int
from .lane_fold import is_lane_loop
from .lane_fold import lane_extent
from .mpp_matmul import assigned_names

if TYPE_CHECKING:
    from collections.abc import Mapping

#: The calls a tile loop's ``for`` walks its offsets with.
_RANGES = frozenset({"range", "tl.range", "tl.static_range"})

#: The thread position the kernel's code reads.
_TID = "tid"


def fold_lane_loops(
    body: list[ast.stmt],
    constants: Mapping[str, int],
    launch: tuple[int, int, int] | None,
) -> list[ast.stmt]:
    """*body* with each lane loop's index arithmetic folded over its facts:
    its lane in ``[0, E)``, each enclosing tile loop's offset a multiple of
    its step from 0, and each ``tid`` component within *launch* (the
    threadgroup's layout; None, or a body that rebinds ``tid``, bounds
    none).  *constants* gives the kernel's integer constants: names it
    assigns once to a literal, and its block sizes; never a baked size,
    which an export may set at run time (``MetalLaunch.to_mlx``)."""
    env: dict[str, object] = {name: Affine.of(v) for name, v in constants.items()}
    facts: dict[str, Fact] = {}
    rebound = any(
        _TID in assigned_names(node) for stmt in body for node in ast.walk(stmt)
    )
    if launch is not None and not rebound:
        env[_TID] = tuple(Affine.term(f"{_TID}[{i}]") for i in range(3))
        facts |= {f"{_TID}[{i}]": Fact(1, 0, n - 1) for i, n in enumerate(launch)}
    return _visit(body, env, facts)


def _visit(
    stmts: list[ast.stmt], env: dict[str, object], facts: dict[str, Fact]
) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for stmt in stmts:
        if (
            is_lane_loop(stmt)
            and (extent := lane_extent(stmt)) is not None
            and extent > 0
            and not _assigns(stmt)
        ):
            assert isinstance(stmt.target, ast.Name)
            inner = {**facts, stmt.target.id: Fact(1, 0, extent - 1)}
            loop = copy.copy(stmt)
            # ``fold`` adds its floor terms' facts and its names' values.
            loop.body = fold(
                _visit(stmt.body, env, inner), dict(env), inner, renders_within_int
            )
            out.append(loop)
        elif isinstance(stmt, ast.For):
            inner = facts
            step = _tile_step(stmt, env)
            if step is not None and not _assigns(stmt):
                assert isinstance(stmt.target, ast.Name)
                inner = {**facts, stmt.target.id: step}
            loop = copy.copy(stmt)
            loop.body = _visit(stmt.body, env, inner)
            loop.orelse = _visit(stmt.orelse, env, facts)
            out.append(loop)
        elif isinstance(stmt, (ast.If, ast.While)):
            node = copy.copy(stmt)
            node.body = _visit(stmt.body, env, facts)
            node.orelse = _visit(stmt.orelse, env, facts)
            out.append(node)
        else:
            out.append(stmt)
    return out


def _assigns(loop: ast.For) -> bool:
    """Whether *loop*'s target isn't a name, or its body assigns it: then
    no fact describes it."""
    target = loop.target
    if not isinstance(target, ast.Name):
        return True
    return any(
        target.id in assigned_names(node)
        for stmt in loop.body
        for node in ast.walk(stmt)
    )


def _tile_step(loop: ast.For, env: Mapping[str, object]) -> Fact | None:
    """The fact a tile loop ``for o in range(0, end, step)`` over constants
    gives its offset: a multiple of ``step`` from 0, below ``end`` (an
    ``end`` known only at run time leaves it unbounded above).  None for
    any other loop."""
    call = loop.iter
    if not (
        isinstance(call, ast.Call)
        and ast.unparse(call.func) in _RANGES
        and len(call.args) == 3
        and not call.keywords
    ):
        return None
    begin, end, step = (_constant(a, env) for a in call.args)
    if begin != 0 or step is None or step <= 0:
        return None
    return Fact(step, 0, None if end is None else end - 1)


def _constant(node: ast.expr, env: Mapping[str, object]) -> int | None:
    """*node*'s value, an integer literal or a constant's name; else None."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        value = env.get(node.id)
        if isinstance(value, Affine):
            return value.constant
    return None
