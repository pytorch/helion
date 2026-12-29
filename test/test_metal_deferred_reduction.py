"""A K loop's cross-thread sum moves after the loop, rendered on CPU without a
Metal device."""

from __future__ import annotations

import ast
import math
import re
import textwrap
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal import metal_jit
from helion._compiler.metal._constants import MAX_THREADGROUP_MEMORY_BYTES
from helion._compiler.metal.deferred_reduction import compensate_private_sums
from helion._compiler.metal.deferred_reduction import defer_group_reductions
from helion._compiler.metal.export import record_launches
from helion._compiler.metal.metal_jit import _MetalKernel
from helion._compiler.metal.metal_jit import _threadgroup_buffers
from helion._compiler.metal.reduction import TG_BUFFER_GLOBAL_PREFIX
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import with_index_type
from helion._testing.metal import _load
from helion._testing.metal import explicit_row_max
from helion._testing.metal import render_msl
from helion._testing.metal import row_sums_of_float2
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: A GEMV on the scalar contraction: K's tile spread over 32 threads.
GEMV_CONFIG = helion.Config(
    block_sizes=[1, 8, 256], metal_matmul="scalar", num_threads=[1, 8, 32]
)


@helion.kernel(backend="metal", static_shapes=True)
def gemv(x: torch.Tensor, w: torch.Tensor, decay: hl.constexpr) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            if decay:
                acc = acc * 0.5
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def gemv_two_halves(
    x: torch.Tensor, w: torch.Tensor, x2: torch.Tensor, w2: torch.Tensor
) -> torch.Tensor:
    """Two dots into one accumulator per K tile, as a packed-weight GEMV's
    low and high codes."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], w[tile_n, tile_k].T, acc=acc)
            acc = hl.dot(x2[tile_m, tile_k], w2[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def gemv_side_value(
    x: torch.Tensor, w: torch.Tensor, w2: torch.Tensor, snapshot: hl.constexpr
) -> torch.Tensor:
    """A K loop whose accumulator chain has a side value read after the
    loop: with ``snapshot``, a copy of the accumulator before each tile's
    dot; without, a second dot's sum into a value off the chain."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        side = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            if snapshot:
                side = acc
            else:
                side = hl.dot(x[tile_m, tile_k], w2[tile_n, tile_k].T, acc=acc)
            acc = hl.dot(x[tile_m, tile_k], w[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = (acc + side).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def row_sums(x: torch.Tensor) -> torch.Tensor:
    """Each row's sum over a K loop: a ``.sum()``, whose result reaches the
    add through a cast."""
    m, k = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + x[tile_m, tile_k].to(torch.float32).sum(-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def row_sums_named(x: torch.Tensor, lane_sum_carry: torch.Tensor) -> torch.Tensor:
    """:func:`row_sums` plus a parameter and a kernel variable named as the
    pass would name its carries (``<sum>_carry``)."""
    m, k = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = lane_sum_carry[tile_m]
        lane_sum_1_carry = hl.full([tile_m], 1.0, dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + x[tile_m, tile_k].to(torch.float32).sum(-1)
        out[tile_m] = acc + lane_sum_1_carry
    return out


def _sums_in_k_loop(msl: str, counter: str = "int") -> tuple[int, int]:
    """(group sums inside the K loop, group sums after it)."""
    lines = msl.splitlines()
    start = next(i for i, line in enumerate(lines) if f"for ({counter} offset_" in line)
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = next(
        i
        for i in range(start + 1, len(lines))
        if lines[i].startswith(" " * indent + "}")
        and len(lines[i]) - len(lines[i].lstrip()) == indent
    )
    inside = sum(
        "group_sum(" in line or "group_sum_compensated" in line
        for line in lines[start:end]
    )
    after = sum(
        "group_sum(" in line or "group_sum_compensated" in line for line in lines[end:]
    )
    return inside, after


def _args(decay: bool) -> tuple[torch.Tensor, torch.Tensor, bool]:
    return (
        torch.zeros(1, 1024, dtype=torch.float16),
        torch.zeros(64, 1024, dtype=torch.float16),
        decay,
    )


def test_gemv_sums_threads_once_after_k_loop():
    msl = render_msl(gemv, _args(False), GEMV_CONFIG)
    inside, after = _sums_in_k_loop(msl)
    assert inside == 0 and after > 0


#: The GEMV with one element of K's tile per thread, whose contraction sums
#: inside its add.
ONE_PER_THREAD_CONFIG = helion.Config(
    block_sizes=[1, 8, 32], metal_matmul="scalar", num_threads=[1, 8, 32]
)


@pytest.mark.parametrize("decay", [False, True])
def test_inline_sum_moves_after_k_loop(decay: bool):
    """A sum inside its add gets its own statement and leaves the loop like
    any other, unless the loop reads the accumulator (``decay``)."""
    msl = render_msl(gemv, _args(decay), ONE_PER_THREAD_CONFIG)
    inside, after = _sums_in_k_loop(msl)
    assert (inside > 0, after > 0) == (decay, not decay)


@pytest.mark.parametrize("cast_sum", [False, True])
def test_inline_sum_takes_a_free_name(cast_sum: bool):
    """The statement a sum inside its add gets, bare or under a float cast,
    is named after the add's target, past the names the kernel uses, and
    leaves the loop."""
    gsum = "helion_red.group_sum(site, scratch, static_cast(float, part), tid)"
    operand = f"static_cast(float, {gsum})" if cast_sum else gsum
    source = textwrap.dedent(
        f"""\
        acc_sum = scale
        for offset_1 in range(0, 1024, 32):
            acc_copy = acc
            acc = static_cast(float, static_cast(float, acc_copy) + {operand})
        """
    )
    stmts = defer_group_reductions(ast.parse(source).body, (), fast_math=False)
    text = "\n".join(ast.unparse(s) for s in stmts)
    loop = next(s for s in stmts if isinstance(s, ast.For))
    assert not any("group_sum" in ast.unparse(s) for s in loop.body), text
    assert "acc_sum_ = helion_red.group_sum(" in text, text
    assert "acc_sum = scale" in text, text


def test_accumulator_read_in_loop_keeps_its_sum():
    """``acc * 0.5`` reads the accumulator every iteration, so each tile's
    sum must land in it before the next."""
    msl = render_msl(gemv, _args(True), GEMV_CONFIG)
    inside, after = _sums_in_k_loop(msl)
    assert inside > 0
    assert after == 0


def test_chained_dots_sum_threads_once_after_k_loop():
    """Both dots' tile sums leave the loop: the first add's result is only an
    operand of the second, which assigns the accumulator."""
    args = (*_args(False)[:2], *_args(False)[:2])
    msl = render_msl(gemv_two_halves, args, GEMV_CONFIG)
    inside, after = _sums_in_k_loop(msl)
    _, one_dot = _sums_in_k_loop(render_msl(gemv, _args(False), GEMV_CONFIG))
    assert (inside, after) == (0, 2 * one_dot)


@pytest.mark.parametrize("snapshot", [True, False])
def test_side_value_off_the_chain_keeps_its_sums(snapshot: bool):
    """A value read after the loop that copies the accumulator, or takes a
    tile's sum off the chain back to it, holds a per-tile value, which
    sums moved after the loop would not give it."""
    x, w, _ = _args(False)
    msl = render_msl(gemv_side_value, (x, w, w, snapshot), GEMV_CONFIG)
    inside, after = _sums_in_k_loop(msl)
    assert inside > 0
    assert after == 0


def test_cast_sum_threads_once_after_k_loop():
    """A ``.sum()`` reaches its add through a cast of its result, which the
    rewrite drops with the add."""
    x = torch.zeros(4, 1024, dtype=torch.float16)
    config = helion.Config(block_sizes=[1, 256], num_threads=[1, 32])
    inside, after = _sums_in_k_loop(render_msl(row_sums, (x,), config))
    assert inside == 0 and after > 0


def test_one_element_per_thread_cast_sum_moves_after_loop():
    x = torch.empty(4, 4096, dtype=torch.bfloat16)
    config = helion.Config(block_sizes=[1, 1024], num_threads=[1, 1024], num_warps=32)
    assert _sums_in_k_loop(render_msl(row_sums, (x,), config)) == (0, 1)


@helion.kernel(backend="metal", static_shapes=True)
def sum_partials(x: torch.Tensor, multiply: hl.constexpr) -> torch.Tensor:
    r, columns = x.shape
    out = torch.empty(columns, dtype=torch.float32, device=x.device)
    for col in hl.tile(columns):
        acc = hl.zeros([col], dtype=torch.float32)
        for row in hl.tile(r):
            value = x[row, col]
            if multiply:
                value = value * 2.0
            acc = acc + value.sum(0)
        out[col] = acc
    return out


_PRIVATE_SUM = textwrap.dedent("""\
    part = float(0)
    for lane_0 in range(64):
        v = static_cast(float, tl.load(x + lane_0, None))
        part = part + static_cast(float, v)
    s = static_cast(float, part)
    tl.store(out + tid[0], s, None)
    """)


def test_private_sum_without_a_tile_loop_gets_its_lanes_error() -> None:
    after = "\n".join(
        ast.unparse(s)
        for s in compensate_private_sums(ast.parse(_PRIVATE_SUM).body, ["x", "out"])
    )
    assert after.index("part_err = float(0)") < after.index("for lane_0")
    assert "part_err = part_err + part_residual if metal.isfinite(part_next)" in after
    assert "s = static_cast(float, part + part_err)" in after


_PRIVATE_CARRY = textwrap.dedent("""\
    acc = float(0.0)
    for offset_0 in tl.range(0, 128, 64):
        acc_copy = acc
        part = float(0)
        for lane_0 in range(64):
            v = static_cast(float, tl.load(x + (offset_0 + lane_0), None))
            part = part + static_cast(float, v)
        s = static_cast(float, part)
        acc = acc_copy + s
    tl.store(out + tid[0], acc, None)
    """)


@pytest.mark.parametrize("feedback", [False, True])
def test_private_tile_carry_needs_an_accumulator_only_its_chain_reads(
    feedback: bool,
) -> None:
    # A term that reads the running accumulator would see each tile's high
    # part where the carry holds the error back: then only the tile's lanes
    # are compensated, and the carry adds as before.
    source = _PRIVATE_CARRY
    if feedback:
        source = source.replace("lane_0), None))", "lane_0), None)) - acc_copy")
    after = "\n".join(
        ast.unparse(s)
        for s in compensate_private_sums(ast.parse(source).body, ["x", "out"])
    )
    assert "part_err = part_err + part_residual" in after
    assert ("acc_err" in after) is not feedback
    if feedback:
        assert "s = static_cast(float, part + part_err)" in after
        assert "acc = acc_copy + s" in after
    else:
        assert after.index("acc = acc + acc_err") > after.index("acc = acc_next")


def test_narrow_private_terms_keep_plain_lane_adds() -> None:
    # Terms loaded from a bf16 buffer: only the tile carry is compensated;
    # without a tile loop nothing is.
    narrow = frozenset({"x"})
    carry = "\n".join(
        ast.unparse(s)
        for s in compensate_private_sums(
            ast.parse(_PRIVATE_CARRY).body, ["x", "out"], narrow
        )
    )
    assert "part_err" not in carry
    assert "acc_err = acc_err + acc_residual if metal.isfinite(acc_next)" in carry
    stmts = ast.parse(_PRIVATE_SUM).body
    before = [ast.unparse(s) for s in stmts]
    after = compensate_private_sums(stmts, ["x", "out"], narrow)
    assert [ast.unparse(s) for s in after] == before


def test_arithmetic_on_narrow_terms_is_compensated() -> None:
    # A product of two bf16 values can carry 16 significant bits: wide.
    source = _PRIVATE_SUM.replace(
        "part = part + static_cast(float, v)", "part = part + static_cast(float, v * v)"
    )
    after = "\n".join(
        ast.unparse(s)
        for s in compensate_private_sums(
            ast.parse(source).body, ["x", "out"], frozenset({"x"})
        )
    )
    assert "s = static_cast(float, part + part_err)" in after


@pytest.mark.parametrize("links", [40, 2000])
def test_a_long_select_chain_is_judged_once_per_name(links: int) -> None:
    # Selects of a narrow value and its negation: each name is judged once
    # (40 links would otherwise walk the chain 2**40 times).  Past 200
    # nested expressions the term counts as wide and the walk stops, well
    # inside the recursion limit.
    chain = "".join(
        f"    v_{i} = v_{i - 1} if m else -v_{i - 1}\n" for i in range(1, links + 1)
    )
    source = _PRIVATE_SUM.replace(
        "    v = static_cast(float, tl.load(x + lane_0, None))\n",
        "    v_0 = static_cast(float, tl.load(x + lane_0, None))\n" + chain,
    ).replace("static_cast(float, v)", f"static_cast(float, v_{links})")
    stmts = ast.parse(source).body
    before = [ast.unparse(s) for s in stmts]
    after = compensate_private_sums(stmts, ["x", "out"], frozenset({"x"}))
    assert ([ast.unparse(s) for s in after] == before) is (links == 40)


def test_deeply_nested_terms_count_as_wide() -> None:
    # 60 definitions of 20 nested signs each: deeper than the walk goes.
    chain = "".join(f"    v_{i} = {'-' * 20}v_{i - 1}\n" for i in range(1, 61))
    source = _PRIVATE_SUM.replace(
        "    v = static_cast(float, tl.load(x + lane_0, None))\n",
        "    v_0 = static_cast(float, tl.load(x + lane_0, None))\n" + chain,
    ).replace("static_cast(float, v)", "static_cast(float, v_60)")
    narrow = frozenset({"x"})
    after = compensate_private_sums(ast.parse(source).body, ["x", "out"], narrow)
    assert "part_err" in "\n".join(ast.unparse(s) for s in after)


@pytest.mark.parametrize("term", ["~static_cast(int, v)", "static_cast(int, v) * 3"])
def test_integer_work_on_a_narrow_term_is_wide(term: str) -> None:
    source = _PRIVATE_SUM.replace(
        "part = part + static_cast(float, v)",
        f"part = part + static_cast(float, {term})",
    )
    narrow = frozenset({"x"})
    after = compensate_private_sums(ast.parse(source).body, ["x", "out"], narrow)
    assert "part_err" in "\n".join(ast.unparse(s) for s in after)


@pytest.mark.parametrize(
    "literal,narrow", [("0.5", True), ("1.0000152587890625", False)]
)
def test_a_constant_term_is_narrow_only_if_bf16_or_half_holds_it(
    literal: str, narrow: bool
) -> None:
    # 1 + 2**-16 needs FP32; 0.5 does not.
    source = _PRIVATE_SUM.replace(
        "part = part + static_cast(float, v)",
        f"part = part + static_cast(float, {literal} if lane_0 == 1 else v)",
    )
    stmts = ast.parse(source).body
    before = [ast.unparse(s) for s in stmts]
    after = compensate_private_sums(stmts, ["x", "out"], frozenset({"x"}))
    assert ([ast.unparse(s) for s in after] == before) is narrow


@pytest.mark.parametrize(
    "old,new",
    [
        # A partial with no float cast: not a strict sum.
        ("s = static_cast(float, part)", "s = part"),
        # Another assignment of the partial.
        ("tl.store(out + tid[0], s, None)", "part = s"),
        # A term that reads the partial.
        ("part = part + static_cast(float, v)", "part = part + part * v"),
    ],
)
def test_private_sum_proofs_leave_other_folds(old: str, new: str) -> None:
    source = _PRIVATE_SUM.replace(old, new)
    assert source != _PRIVATE_SUM
    stmts = ast.parse(source).body
    before = [ast.unparse(s) for s in stmts]
    after = compensate_private_sums(stmts, ["x", "out"])
    assert [ast.unparse(s) for s in after] == before


@pytest.mark.parametrize(
    "dtype,multiply,expected",
    [
        (torch.float32, False, True),
        (torch.float16, False, False),
        (torch.float32, True, False),
    ],
)
def test_only_direct_fp32_lane_folds_compensate_every_element(
    dtype: torch.dtype, multiply: bool, expected: bool
) -> None:
    config = helion.Config(block_sizes=[8, 64], num_threads=[8, 16], num_warps=4)
    msl = render_msl(sum_partials, (torch.empty(131, 8, dtype=dtype), multiply), config)
    body = msl[msl.index("kernel void") :]
    assert ("helion_red::group_sum_compensated(" in body) == expected
    if expected:
        lane_body = body[body.index("for (int lane_") :]
        assert "lane_sum_part_next = (lane_sum_part + lane_sum_part_term)" in lane_body
        assert (
            lane_body.index("lane_sum_part_next =")
            < lane_body.index("lane_sum_carry_next =")
            < lane_body.index("group_sum_compensated(")
        )
        assert "lane_sum_carry_residual + lane_sum_part_err" in lane_body


@pytest.mark.parametrize("width", [32, 128])
def test_single_scope_pair_omits_logical_cold_collectives(width: int) -> None:
    config = helion.Config(
        block_sizes=[1, width], num_threads=[1, width], num_warps=width // 32
    )
    msl = render_msl(row_sums, (torch.empty(6, 64 * width + 1),), config)
    assert "helion_red::group_sum_compensated_single_scope(" in msl
    assert "if (risk) { return group_sum(path, scalar, v.x," in msl
    assert "bool group_risk" not in msl


def test_pair_guard_selects_by_logical_group_after_collectives() -> None:
    config = helion.Config(block_sizes=[2, 128], num_threads=[2, 64], num_warps=4)
    msl = render_msl(sum_partials, (torch.empty(259, 2), False), config)
    assert "required_threads_per_threadgroup(64, 2, 1)" in msl
    start = msl.index("inline float group_sum_compensated(")
    end = msl.index("\n}", start)
    helper = msl[start:end]
    assert "simd_any(lane_risk)" in helper
    assert "group_max(path, scalar, lane_risk ? 1.0f : 0.0f," in helper
    assert "group_sum_pair(path, scratch, group_risk ? float2(0) : v," in helper
    assert (
        helper.index("if (risk)")
        < helper.index("group_max(path, scalar,")
        < helper.index("group_sum(path, scalar,")
        < helper.index("return group_risk ? legacy : pair.x + pair.y;")
    )


def _f32(value: float) -> float:
    return torch.tensor(value, dtype=torch.float32).item()


def _rounding_error(a: float, b: float, total: float) -> float:
    if abs(a) < abs(b):
        a, b = b, a
    return _f32(_f32(a - total) + b)


def test_tile_boundary_avoids_finite_overflow_and_keeps_small_terms() -> None:
    def accrue(
        high: float, low: float, term: float, error: float = 0.0
    ) -> tuple[float, float]:
        total = _f32(high + term)
        if not math.isfinite(total):
            return total, 0.0
        residual = _rounding_error(high, term, total)
        return total, _f32(low + _f32(residual + error))

    def tiled(tiles: list[list[float]]) -> tuple[float, float]:
        hi = lo = 0.0
        for values in tiles:
            tile_hi = tile_lo = 0.0
            for term in values:
                tile_hi, tile_lo = accrue(tile_hi, tile_lo, term)
            hi, lo = accrue(hi, lo, tile_hi, tile_lo)
        return hi, lo

    max_float = float.fromhex("0x1.fffffep127")
    assert math.isinf(_f32(_f32(max_float + max_float) - max_float))
    assert tiled([[max_float], [max_float, -max_float]]) == (max_float, 0.0)
    assert tiled([[2.0**25, 1.0, 1.0, -(2.0**25)]]) == (0.0, 2.0)
    assert tiled([[math.inf], [1.0]]) == (math.inf, 0.0)
    hi, lo = tiled([[math.inf], [-math.inf]])
    assert math.isnan(hi) and lo == 0.0


def _merge_pair(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    total = _f32(a[0] + b[0])
    if not math.isfinite(total):
        return total, 0.0
    low = _f32(_f32(a[1] + b[1]) + _rounding_error(a[0], b[0], total))
    hi = _f32(total + low)
    return hi, _rounding_error(total, low, hi) if math.isfinite(hi) else 0.0


def test_pair_merge_keeps_high_rounding_across_simd_groups() -> None:
    # Nonzeros in SIMD groups 0, 1 and 2, one per group. Lane 0's
    # private carry had already lost two terms of -1 from its high part.
    groups = [(float(2**25), -2.0), (2.0, 0.0), (-float(2**25), 0.0), (0.0, 0.0)]
    split_hi = split_lo = 0.0
    pair = (0.0, 0.0)
    for hi, lo in groups:
        split_hi, split_lo = _f32(split_hi + hi), _f32(split_lo + lo)
        assert _merge_pair(pair, (hi, lo)) == _merge_pair((hi, lo), pair)
        pair = _merge_pair(pair, (hi, lo))
    assert _f32(split_hi + split_lo) == -2.0
    assert (
        _f32(sum(pair)) == math.fsum(part for group in groups for part in group) == 0.0
    )
    assert _merge_pair((math.inf, 1.0), (1.0, 0.0)) == (math.inf, 0.0)
    hi, lo = _merge_pair((math.inf, 0.0), (-math.inf, 0.0))
    assert math.isnan(hi) and lo == 0.0


def test_pair_sum_has_separately_budgeted_typed_scratch() -> None:
    body = ast.parse("""\
scalar = helion_red.group_sum(site, scratch, x, tid, 0, 128, 128, 1, 1)
comp = helion_red.group_sum_compensated(site, scratch, float2(x, lo), tid, 0, 128, 128, 1, 1)
""").body
    globals_: dict[str, object] = {
        f"{TG_BUFFER_GLOBAL_PREFIX}scratch": ("scratch", "float", "site")
    }
    dims = (128, 1, 1)
    args = (globals_, {"site", "scratch"}, {"site": ("contiguous", 0)}, dims, {})
    rewritten, buffers = _threadgroup_buffers(
        body, *args, names_reserved=("scratch_pair",)
    )
    assert buffers == [
        ("scratch_pair_", "float2", 4),
        ("_red_compensated_votes", "uint", 4),
        ("scratch", "float", 4),
    ]
    assert "group_sum(site, scratch," in ast.unparse(rewritten[0])
    assert (
        "group_sum_compensated_single_scope(site, scratch_pair_, scratch, _red_compensated_votes,"
        in ast.unparse(rewritten[1])
    )

    # The same expressions cost scalar 16 + pair 32 + vote 16 bytes.
    before = ast.parse("""\
scalar = helion_red.group_sum(site, scratch, x, tid, 0, 128, 128, 1, 1)
comp = helion_red.group_sum_compensated(site, scratch, float2(x, lo), tid, 0, 128, 128, 1, 1)
""").body
    with pytest.raises(exc.BackendUnsupported, match="need .* bytes"):
        _threadgroup_buffers(before, *args, reserved=MAX_THREADGROUP_MEMORY_BYTES - 47)


@pytest.mark.parametrize(
    "cap,expected", [(63, "masked"), (64, "masked"), (700, "strided"), (784, "strided")]
)
def test_pair_budget_preserves_scalar_chosen_path(cap: int, expected: str) -> None:
    body = ast.parse(
        "y = helion_red.group_sum_compensated(site, scratch, float2(x, lo), tid, 1, 8, 16, 8, 1)"
    ).body
    fn_globals: dict[str, object] = {
        f"{TG_BUFFER_GLOBAL_PREFIX}scratch": ("scratch", "float", "site")
    }
    sites = {"site": ("strided", 1)}
    with patch.object(metal_jit, "MAX_THREADGROUP_MEMORY_BYTES", cap):
        if cap < 64 or 255 < cap < 784:
            with pytest.raises(
                metal_jit._PairOptimizationUnavailable, match="threadgroup memory"
            ):
                _threadgroup_buffers(
                    body, fn_globals, {"site", "scratch"}, sites, (16, 8, 1), {}
                )
        else:
            _, buffers = _threadgroup_buffers(
                body, fn_globals, {"site", "scratch"}, sites, (16, 8, 1), {}
            )
            assert ("scratch", "float", 4 if expected == "masked" else 64) in buffers
    assert sites == {"site": (expected, 1)}


def test_large_pair_vote_declines_partial_physical_simd_group() -> None:
    body = ast.parse(
        "y = helion_red.group_sum_compensated(site, scratch, float2(x, lo), tid, 1, 5, 3, 5, 1)"
    ).body
    fn_globals: dict[str, object] = {
        f"{TG_BUFFER_GLOBAL_PREFIX}scratch": ("scratch", "float", "site")
    }
    with pytest.raises(
        metal_jit._PairOptimizationUnavailable, match="vote participation"
    ):
        _threadgroup_buffers(
            body,
            fn_globals,
            {"site", "scratch"},
            {"site": ("shared_tree", 1)},
            (3, 5, 1),
            {},
        )


@pytest.mark.parametrize("late_exchange", [False, True])
def test_pair_scratch_pressure_rerenders_same_config_as_scalar(
    late_exchange: bool,
) -> None:
    x = torch.empty(4, 4096, dtype=torch.bfloat16)
    config = helion.Config(block_sizes=[1, 128], num_threads=[1, 128], num_warps=4)
    emit = metal_jit._emit_stmts

    def with_exchange(*args, **kwargs):
        emit(*args, **kwargs)
        if late_exchange:
            kwargs["state"].line_exchange = 4

    # Scalar, pair, and vote arrays together cost 64 B. A late row
    # exchange charges another 16 B after the initial scratch plan.
    with patch.object(metal_jit, "_emit_stmts", side_effect=with_exchange):
        with patch.object(
            metal_jit, "_generate_msl_kernel", wraps=metal_jit._generate_msl_kernel
        ) as generate:
            normal = render_msl(row_sums, (x,), config)
            assert [c.kwargs["compensate_sums"] for c in generate.call_args_list] == [
                True
            ]
            generate.reset_mock()
            with patch.object(
                metal_jit, "MAX_THREADGROUP_MEMORY_BYTES", 79 if late_exchange else 63
            ):
                retried = render_msl(row_sums, (x,), config)
            assert [c.kwargs["compensate_sums"] for c in generate.call_args_list] == [
                True,
                False,
            ]
        with patch.object(
            metal_jit,
            "defer_group_reductions",
            side_effect=lambda *a, **kw: defer_group_reductions(
                *a, **(kw | {"compensate_sums": False})
            ),
        ):
            scalar = render_msl(row_sums, (x,), config)
    assert "threadgroup float2 _red_scratch_pair[4]" in normal
    assert "threadgroup float _red_scratch[4]" in retried
    assert retried == scalar


class _Library:
    """A compiled shader library whose pipeline build can fail, as Apple's
    shader compiler failed on an M4 Pro for some compensated combines."""

    def __init__(self, source: str, fails: bool) -> None:
        self.source = source
        self.fails = fails

    def __getattr__(self, name: str) -> object:
        if self.fails:
            raise RuntimeError("XPC_ERROR_CONNECTION_INTERRUPTED")
        return lambda *args, **kwargs: None


def _shaders(
    fails: Callable[[str], bool],
) -> tuple[list[str], AbstractContextManager[object]]:
    """The sources ``torch.mps.compile_shader`` gets under the returned
    patch, whose libraries' pipelines fail for the sources ``fails`` names."""
    sources: list[str] = []

    def compile_shader(source: str) -> _Library:
        sources.append(source)
        return _Library(source, fails(source))

    shaders = patch.object(
        torch.mps, "compile_shader", side_effect=compile_shader, create=True
    )
    return sources, shaders


def _metal_kernel(
    kernel: helion.Kernel, args: tuple[object, ...], config: helion.Config, key: str
) -> _MetalKernel:
    module, _, _ = _load(kernel, args, config, module_key=key)
    return next(v for v in vars(module).values() if isinstance(v, _MetalKernel))


def test_failed_pipeline_retries_only_a_render_with_a_pair() -> None:
    pair = "helion_red::group_sum_compensated"
    x, out = torch.empty(4, 4096, dtype=torch.bfloat16), torch.empty(4)
    config = helion.Config(block_sizes=[1, 128], num_threads=[1, 128], num_warps=4)
    kernel = _metal_kernel(row_sums, (x,), config, "pair_pipeline_retry")
    sources, shaders = _shaders(lambda source: pair in source)
    with shaders:
        _, _, source = kernel._plan((128, 1, 1), (x, out), ())
    scalar = kernel._msl((x, out), (), (128, 1, 1), compensate_sums=False).render()
    assert len(sources) == 2
    assert pair in sources[0]
    # The plan keeps the render it was built from: the retry's.
    assert sources[1] == source == scalar
    # A library that does not build is an error in the MSL: it is not retried.
    build = patch.object(
        torch.mps, "compile_shader", side_effect=RuntimeError("bad MSL"), create=True
    )
    with build as compile_shader, pytest.raises(RuntimeError, match="bad MSL"):
        kernel._plan((128, 1, 1), (x, out), ())
    assert compile_shader.call_count == 1
    # Without a pair, a pipeline failure has no other render to try.
    rows, peak = torch.empty(2, 256), torch.empty(2)
    max_kernel = _metal_kernel(explicit_row_max, (rows, peak), config, "max_pipeline")
    sources, shaders = _shaders(lambda source: True)
    with shaders, pytest.raises(RuntimeError, match="XPC"):
        max_kernel._plan((128, 1, 1), (rows, peak), ())
    assert len(sources) == 1
    assert pair not in sources[0]


def test_argument_named_like_the_pair_type_reaches_the_kernel_renamed() -> None:
    config = helion.Config(block_sizes=[1, 32], num_threads=[1, 32], num_warps=1)
    msl = render_msl(row_sums_of_float2, (torch.empty(6, 64 * 32 + 1),), config)
    body = msl[msl.index("kernel void") :]
    (param,) = re.findall(r"device float\* (\w+) \[\[buffer\(0\)\]\]", body)
    assert param != "float2"
    assert "threadgroup float2 " in body
    assert "helion_red::group_sum_compensated_single_scope(" in body
    assert re.search(r"\bfloat2\(sum_\w+_carry, ", body)


@pytest.mark.parametrize("cast", ["float", "bfloat", "half", "int"])
@pytest.mark.parametrize("fast_math", [False, True])
def test_named_group_sum_only_defers_through_float_cast(cast: str, fast_math: bool):
    source = textwrap.dedent(
        f"""\
        for offset in range(0, 1024, 32):
            copy = acc
            partial = static_cast({cast}, helion_red.group_sum(
                site, scratch, static_cast(float, part), tid))
            acc = copy + partial
        """
    )
    stmts = defer_group_reductions(ast.parse(source).body, (), fast_math=fast_math)
    loop = next(s for s in stmts if isinstance(s, ast.For))
    emitted = ast.unparse(loop)
    assert ("group_sum" in emitted) == (cast != "float")
    assert (
        "group_sum" in "\n".join(ast.unparse(s) for s in stmts if s is not loop)
    ) == (cast == "float")
    compensated = cast == "float" and not fast_math
    assert ("partial_carry_err" in emitted) == compensated
    if compensated:
        assert "metal.isfinite(partial_carry_next) else 0.0" in emitted
        assert "metal.abs(partial_carry) >= metal.abs(partial_carry_term)" in emitted
        epilogue = "\n".join(ast.unparse(s) for s in stmts if s is not loop)
        assert epilogue.count("helion_red.group_sum_compensated(") == 1
        assert "float2(partial_carry, partial_carry_err)" in epilogue
        assert "helion_red.group_sum(" not in epilogue


def test_carry_names_avoid_kernel_names():
    """A carry takes a name no parameter or statement of the kernel has."""
    args = (torch.zeros(4, 1024, dtype=torch.float16), torch.zeros(4))
    config = helion.Config(block_sizes=[1, 256], num_threads=[1, 32])
    msl = render_msl(row_sums_named, args, config)
    inside, after = _sums_in_k_loop(msl)
    assert inside == 0 and after > 0
    carries = set(re.findall(r"auto (\w+) = float\(0\);", msl)) - {"acc"}
    assert carries
    assert not {"lane_sum_carry", "lane_sum_1_carry"} & carries


gemv_dynamic = helion.kernel(gemv.fn, backend="metal", static_shapes=False)


def test_sums_after_a_loop_that_may_not_run_are_guarded():
    """With K not a constant, the loop may run no iteration: the sums after
    it are added only when it ran, so a ``-0.0`` accumulator stays."""
    module, _, args = _load(with_index_type(gemv_dynamic), _args(False), GEMV_CONFIG)
    # A capture must keep the by-value stop wide. The native launch
    # guards K and can use an int even through the stop's long cast.
    (launch,) = record_launches(module.gemv, args)
    msl = launch.source
    sources, shaders = _shaders(lambda source: False)
    with shaders:
        module.gemv(*args)
    (native,) = sources
    assert "for (int offset_2 = 0; offset_2 < static_cast<long>(k);" in native
    assert "auto indices_2 = ((offset_2 + (tid[1] * 8)) + lane_2);" in native
    assert _sums_in_k_loop(native)[0] == 0
    inside, after = _sums_in_k_loop(msl, "long")
    assert inside == 0 and after > 0
    lines = msl.splitlines()
    first = next(
        i
        for i, line in enumerate(lines)
        if "group_sum(" in line
        and i > msl[: msl.index("for (long offset_")].count("\n")
    )
    assert lines[first - 1].strip().startswith("if ((0 < "), lines[first - 1]
    static = render_msl(gemv, _args(False), GEMV_CONFIG)
    assert "if ((0 < " not in static


def _deferred(loop_head: str) -> str:
    """The GEMV-shaped loop under ``loop_head`` after the pass, as source."""
    source = textwrap.dedent(
        f"""\
        {loop_head}
            acc_copy = acc
            part = float(0)
            tile_sum = helion_red.group_sum(site, scratch, static_cast(float, part), tid)
            acc = static_cast(float, acc_copy + tile_sum)
        """
    )
    stmts = defer_group_reductions(ast.parse(source).body, (), fast_math=False)
    return "\n".join(ast.unparse(s) for s in stmts)


def test_only_ascending_range_loops_defer():
    """An ascending range defers its sum; a descending one (a negative literal
    step, whose loop tests ``offset > end``, not the guard's ``begin < end``)
    and a loop that is no range (a fragment run's) keep theirs."""
    ascending = _deferred("for offset_1 in tl.range(0, k, _BLOCK_SIZE_1):")
    assert ascending.index("group_sum") > ascending.index("tile_sum_carry + ")
    for head in (
        "for offset_1 in range(3, -1, -1):",
        "for _fs in _helion_mpp_fragments(acc, 4, [], 0, None, None):",
    ):
        kept = _deferred(head)
        assert "_carry" not in kept, kept


@helion.kernel(backend="metal", static_shapes=True)
def shifted_exps(x: torch.Tensor, observe_peak: hl.constexpr) -> torch.Tensor:
    m, k = x.size()
    out = torch.empty_like(x)
    for row in hl.tile(m):
        peak = hl.full([row], float("-inf"), dtype=torch.float32)
        for col in hl.tile(k):
            chunk_peak = x[row, col].to(torch.float32).amax(-1)
            peak = torch.maximum(peak, chunk_peak)
        for col in hl.tile(k):
            expanded = peak.reshape([-1, 1])
            value = (x[row, col].to(torch.float32) - expanded).exp()
            if observe_peak:
                value = value + expanded.reciprocal()
            out[row, col] = value.to(x.dtype)
    return out


@pytest.mark.parametrize("observe_peak", [False, True])
def test_wide_max_only_defers_if_tied_zero_sign_is_unobserved(observe_peak: bool):
    args = (torch.empty(4, 4096, dtype=torch.bfloat16), observe_peak)
    config = helion.Config(
        block_sizes=[1, 1024, 1024], num_threads=[1, 1024, 1024], num_warps=32
    )
    msl = render_msl(shifted_exps, args, config)
    kernel = msl[msl.index("kernel void _helion_shifted_exps(") :]
    calls = [line for line in kernel.splitlines() if "helion_red::group_max(" in line]
    assert len(calls) == 1
    assert calls[0].startswith("        ") == observe_peak
    assert ("_carry = c10::metal::max(" in kernel) == (not observe_peak)
    assert "::metal::isunordered(a, b) ? NAN" in msl
    assert "static_cast<bfloat>" in kernel


@pytest.mark.parametrize(
    "variant", ["ok", "live", "mixed", "wrong_combine", "narrow", "wrong_init", "fast"]
)
def test_max_deferral_requires_proven_kind_carry_and_consumers(variant: str):
    initial = "float(0)" if variant == "wrong_init" else "float(float('-inf'))"
    body = ["copy = acc"]
    if variant == "live":
        body.append("tl.store(other_output, copy)")
    carry = "copy"
    if variant == "mixed":
        body.extend(
            (
                "part_sum = helion_red.group_sum(site, scratch, static_cast(float, value), tid)",
                "sum_copy = copy + part_sum",
            )
        )
        carry = "sum_copy"
    cast = "half" if variant == "narrow" else "float"
    body.extend(
        (
            f"part = static_cast({cast}, helion_red.group_max(site, scratch, static_cast(float, value), tid))",
            "acc = copy + part"
            if variant == "wrong_combine"
            else f"acc = c10.metal.max({carry}, part)",
        )
    )
    source = (
        f"acc = {initial}\nfor offset in range(0, k, 32):\n"
        + textwrap.indent("\n".join(body), "    ")
        + "\nafter = acc\nshift = value - after\nout = metal.precise.exp(shift)\n"
    )
    stmts = defer_group_reductions(
        ast.parse(source).body, (), fast_math=variant == "fast"
    )
    loop = next(s for s in stmts if isinstance(s, ast.For))
    if variant == "ok":
        assert "group_max" not in ast.unparse(loop)
        guard = stmts[stmts.index(loop) + 1]
        assert isinstance(guard, ast.If) and ast.unparse(guard.test) == "0 < k"
        assert "group_max" in ast.unparse(guard)
        assert "part_carry = c10.metal.max(" in ast.unparse(loop)
    else:
        assert "group_max" in ast.unparse(loop)
        assert "_carry" not in ast.unparse(loop)
