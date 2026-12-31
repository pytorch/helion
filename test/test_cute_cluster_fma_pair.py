"""Admission of explicit FP32 FMA in the existing packed cluster exchange."""

from __future__ import annotations

import ast
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import helion
from helion._compiler.cute.cluster_online_pair import fuse_cluster_online_pair
from helion._compiler.cute.rolled_cluster_online_pair import (
    fuse_rolled_cluster_online_pair,
)
from helion._testing import import_example
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_cluster_pair_kernels import softmax_two_pass_kernel
from helion.autotuner.benchmarking import _make_cudagraph_replay

pytestmark = pytest.mark.cpu_only

_SOURCE = """
cache = cute.make_rmem_tensor(8, cutlass.Float32)
max_buffer = cute.arch.alloc_smem(cutlass.Float32, 2)
max_barrier = cute.arch.alloc_smem(cutlass.Int64, 1)
sum_buffer = cute.arch.alloc_smem(cutlass.Float32, 2)
sum_barrier = cute.arch.alloc_smem(cutlass.Int64, 1)
mi = cutlass.Float32(float('-inf'))
for tile in range(0, 8, 8):
    max_acc = cutlass.Float32(float('-inf'))
    cache[0] = x[0]
    cache[1] = x[1]
    cache[2] = x[2]
    cache[3] = x[3]
    cache[4] = x[4]
    cache[5] = x[5]
    cache[6] = x[6]
    cache[7] = x[7]
    for lane in cutlass.range_constexpr(8):
        max_acc = cute.arch.fmax(max_acc, ELEMENT_A, nan=True)
    local_max = _cute_grouped_reduce_cluster(max_acc, 'max', cutlass.Float32(float('-inf')), lane_id, max_buffer, max_barrier, group_span=32, cluster_n=2)
    mi = cutlass.Float32(local_max)
scaled0 = mi * 1.0
for tile in range(0, 8, 8):
    sum_acc = cutlass.Float32(0)
    for lane in cutlass.range_constexpr(8):
        value = VALUE
        exponential = EXPRESSION_B
        sum_acc = sum_acc + cutlass.Float32(EXPRESSION_B)
    total = _cute_grouped_reduce_cluster(sum_acc, 'sum', cutlass.Float32(0), lane_id, sum_buffer, sum_barrier, group_span=32, cluster_n=2)
scaled1 = mi * 1.0
inverse = 1.0 / total
for tile in range(0, 8, 8):
    for lane in cutlass.range_constexpr(8):
        value = VALUE
        exponential = EXPRESSION_C
        result = exponential * inverse
        out[lane] = result
"""

# Distributed products and FMAs are safe for an arbitrary FP32 row
# with the identity scale. The centered form can use a nontrivial scale.
_FUSED = "cute.math.exp2(cute.math.fma(value, 1.0, -SCALED))"
_UNFUSED = "cute.math.exp2(value * 1.0 - SCALED)"
_CENTERED = "cute.math.exp2(cutlass.Float32(value - SCALED) * 1.25)"


def _body(
    sum_expression: str,
    output_expression: str | None = None,
    value: str = "cutlass.Float32(ROW[lane])",
    reduced: str | None = None,
) -> list[ast.stmt]:
    """``value``: the element of the row (``ROW``) that the later sweeps read
    back from the cache; ``reduced``: the one the max sweep reduces off the
    loaded row (the same by default)."""
    output_expression = (
        sum_expression if output_expression is None else output_expression
    )
    reduced = value if reduced is None else reduced
    return ast.parse(
        _SOURCE.replace("EXPRESSION_B", sum_expression.replace("SCALED", "scaled0"))
        .replace("EXPRESSION_C", output_expression.replace("SCALED", "scaled1"))
        .replace("ELEMENT_A", reduced.replace("ROW", "x"))
        .replace("VALUE", value.replace("ROW", "cache"))
    ).body


def _source(body: list[ast.stmt]) -> str:
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _centered_source() -> str:
    # Keep the output sweep's exponential distinct so a declined cache
    # rewrite also exercises the exact pair's checks.
    return (
        _source(_body(_CENTERED))
        .replace("mi * 1.0", "mi")
        .replace("exponential = ", "sum_exp = ", 1)
    )


@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize("alias", [False, True])
def test_pair_needs_the_reaching_exponential(fast_math: bool, alias: bool) -> None:
    source = _centered_source()
    if not fast_math:
        # The exact pair moves an existing named term into the local frame.
        # The cache rewrite introduces a read in place of the duplicate exp2.
        call = _CENTERED.replace("SCALED", "scaled0")
        source = source.replace(f"cutlass.Float32({call})", "cutlass.Float32(sum_exp)")
    matched = _source(
        fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=fast_math)
    )
    assert "_cute_grouped_reduce_cluster_online_pair(" in matched
    assert ("_pair_exp_cache_0" in matched) == fast_math
    name = "sum_exp_1" if alias else "sum_exp"
    changed = source.replace(
        "        sum_acc = sum_acc +",
        f"        {name} = cutlass.Float32(0)\n        sum_acc = sum_acc +",
    )
    assert changed != source
    body = fuse_cluster_online_pair(
        ast.parse(changed).body,
        {},
        rename_groups={name: "sum_exp"},
        fast_math=fast_math,
    )
    assert _source(body) == changed


def test_exact_pair_cannot_rescale_an_earlier_exponential() -> None:
    # A single binding in sweep B does not reach a read that precedes it.
    # The first term here comes from before either sweep.
    call = _CENTERED.replace("SCALED", "scaled0")
    source = "sum_exp = cutlass.Float32(1)\n" + _centered_source().replace(
        f"        sum_exp = {call}\n        sum_acc = sum_acc + cutlass.Float32({call})",
        f"        sum_acc = sum_acc + cutlass.Float32(sum_exp)\n        sum_exp = {call}",
    )
    assert "cutlass.Float32(sum_exp)" in source
    body = fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=False)
    assert _source(body) == source


def test_loop_target_cannot_restart_the_paired_sum() -> None:
    source = (
        _centered_source()
        .replace("range(0, 8, 8)", "range(1, 2)")
        .replace(
            "for tile in range(1, 2):\n    sum_acc = cutlass.Float32(0)",
            "sum_acc = cutlass.Float32(0)\nfor sum_acc in range(1, 2):",
        )
    )
    call = _CENTERED.replace("SCALED", "scaled0")
    source = source.replace(f"cutlass.Float32({call})", "cutlass.Float32(sum_exp)")
    assert "for sum_acc in" in source
    control = source.replace("for sum_acc in", "for tile in")
    assert "_cute_grouped_reduce_cluster_online_pair(" in _source(
        fuse_cluster_online_pair(ast.parse(control).body, {}, fast_math=False)
    )
    body = fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=False)
    assert _source(body) == source


@pytest.mark.parametrize(
    "name", ["_pair_gmax_0", "_pair_rescale_0", "_pair_exp_cache_0"]
)
def test_cluster_pair_preserves_existing_temporary_names(name: str) -> None:
    source = _centered_source().replace("inverse", name)
    body = fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=True)
    code = _source(body)
    assert "_cute_grouped_reduce_cluster_online_pair(" in code
    assert f"{name}_" in code
    assert f"result = exponential * {name}" in code

    # A name absent from the body can become the existing reciprocal
    # after the final rename.
    renamed = fuse_cluster_online_pair(
        ast.parse(_centered_source()).body,
        {},
        rename_groups={name: "inverse"},
        fast_math=True,
    )
    assert f"{name}_" in _source(renamed)


def test_cached_pair_cannot_reuse_an_exponential_of_an_earlier_value() -> None:
    # The standalone exp2 reads x from the cache. The identical text in
    # the sum reads y, the element that the maximum actually reduced.
    source = (
        _centered_source()
        .replace("x[lane]", "y[lane]")
        .replace(
            "        sum_acc = sum_acc +",
            "        value = cutlass.Float32(y[lane])\n        sum_acc = sum_acc +",
        )
    )
    assert source.count("y[lane]") == 2
    body = fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=True)
    assert _source(body) == source


@pytest.mark.parametrize("fast_math", [False, True])
def test_pair_needs_the_frame_copy_before_its_use(fast_math: bool) -> None:
    # With a row of ones the original sum adds exp2(1.25) per lane.
    # A copy of mi made after the loop cannot justify adding one instead.
    source = "scaled0 = cutlass.Float32(0)\n" + _centered_source().replace(
        "scaled0 = mi\n", ""
    ).replace("    total = ", "    scaled0 = mi\n    total = ")
    assert source.index("sum_acc = sum_acc +") < source.index("scaled0 = mi")
    body = fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=fast_math)
    assert _source(body) == source


@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize("target", ["mi", "mi_1"])
def test_sum_loop_target_cannot_overwrite_the_maximum(
    fast_math: bool, target: str
) -> None:
    # The snapshot still holds the maximum, but the packed exchange
    # would receive the loop index as its local maximum.
    source = _centered_source().replace(
        "scaled0 = mi\nfor tile in", f"scaled0 = mi\nfor {target} in"
    )
    assert f"for {target} in" in source
    body = fuse_cluster_online_pair(
        ast.parse(source).body, {}, rename_groups={"mi_1": "mi"}, fast_math=fast_math
    )
    assert _source(body) == source


@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize("alias", [False, True])
def test_pair_cannot_restore_the_maximum_over_the_sum(
    fast_math: bool, alias: bool
) -> None:
    source = _centered_source().replace("total", "mi_1" if alias else "mi")
    body = fuse_cluster_online_pair(
        ast.parse(source).body, {}, rename_groups={"mi_1": "mi"}, fast_math=fast_math
    )
    assert _source(body) == source


@pytest.mark.parametrize("fast_math", [False, True])
def test_pair_needs_unchanged_max_and_sum_ranges(fast_math: bool) -> None:
    source = "count = 1\n" + _centered_source()
    if not fast_math:
        # The second packet can be much larger than the first packet's max.
        source = source.replace("x[lane]", "x[p * 8 + lane]").replace(
            "cache[lane]", "x[p * 8 + lane]"
        )
    module = ast.parse(source)
    for tile in module.body:
        if not isinstance(tile, ast.For):
            continue
        for index, child in enumerate(tile.body):
            if isinstance(child, ast.For):
                outer = ast.parse("for p in range(count): pass").body[0]
                assert isinstance(outer, ast.For)
                outer.body = [child]
                tile.body[index] = outer
    source = ast.unparse(module).replace("scaled0 = mi", "count_1 = 2\nscaled0 = mi")
    matched = _source(
        fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=fast_math)
    )
    assert "_cute_grouped_reduce_cluster_online_pair(" in matched
    assert ("_pair_exp_cache_0" in matched) == fast_math
    body = fuse_cluster_online_pair(
        ast.parse(source).body,
        {},
        rename_groups={"count_1": "count"},
        fast_math=fast_math,
    )
    assert _source(body) == source
    # A bound stored in a list can change without rebinding its name.
    # The maximum sees one packet and the sum sees two.
    changed = (
        ast.unparse(module)
        .replace("count = 1", "count = [1]")
        .replace("range(count)", "range(count[0])")
        .replace("    local_max = ", "    count[0] = 2\n    local_max = ")
    )
    assert changed.count("range(count[0])") == 3 and "count[0] = 2" in changed
    body = fuse_cluster_online_pair(ast.parse(changed).body, {}, fast_math=fast_math)
    assert _source(body) == changed


def test_rolled_pair_needs_unchanged_ranges_and_distinct_results() -> None:
    # The rolled warp exchange shares the range proof and restores mi,
    # but reaches the rewrite through its own matcher.
    source = """
count = 1
max_acc = cutlass.Float32(float('-inf'))
for p in range(count):
    for v in cutlass.range_constexpr(4):
        max_acc = cute.arch.fmax(max_acc, cutlass.Float32(x[p, v]), nan=True)
local = _cute_grouped_reduce_cluster(max_acc, 'max', cutlass.Float32(float('-inf')), lane, buf_a, bar_a, group_span=64, cluster_n=2)
mi = cutlass.Float32(local)
count_1 = 2
acc = cutlass.Float32(0)
for p in range(count):
    for v in cutlass.range_constexpr(4):
        acc = acc + cute.math.exp(cutlass.Float32(x[p, v]) - mi)
total = _cute_grouped_reduce_cluster(acc, 'sum', cutlass.Float32(0), lane, buf_b, bar_b, group_span=64, cluster_n=2)
result = cutlass.Float32(total)
"""
    matched = _source(fuse_rolled_cluster_online_pair(ast.parse(source).body))
    assert "_cute_grouped_reduce_cluster_warp_online_pair(" in matched
    for renames in ({"count_1": "count"}, {"total": "mi"}):
        body = ast.parse(source).body
        before = _source(body)
        assert (
            _source(fuse_rolled_cluster_online_pair(body, rename_groups=renames))
            == before
        )


@pytest.mark.parametrize("expression", [_UNFUSED, _FUSED])
@pytest.mark.parametrize("scale", [1.25, 0.75])
def test_distributed_scale_keeps_the_global_frame(
    expression: str, scale: float
) -> None:
    # On a CTA of -3e38 next to one of zeros, scaling the local maximum
    # by 1.25 gives -inf. Even a smaller scale can lose the difference:
    # 3221225984 and 3221226240 times 0.75 round to the same FP32 value,
    # while the packed exchange would scale a difference of -256.
    expression = expression.replace("1.0", str(scale))
    before = _source(_body(expression)).replace("mi * 1.0", f"mi * {scale}")
    assert before.count(f"mi * {scale}") == 2
    body = ast.parse(before).body
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


@pytest.mark.parametrize(
    "value",
    [
        "cutlass.Float32(ROW[lane])",
        "cutlass.Uint32(ROW[lane]).bitcast(cutlass.Float32)",
    ],
)
def test_centered_pair_caches_only_matching_exponentials(value: str) -> None:
    source = _source(_body(_CENTERED, value=value)).replace("mi * 1.0", "mi")
    after = _source(
        fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=True)
    )
    assert "_pair_exp_cache_0" in after
    assert (
        "cute.math.exp2(((cutlass.Float32(float('-inf')) if _pair_negative_inf_0 "
        "else scaled0) - scaled1) * 1.25)" in after
    )
    for mismatch in (
        # The maximum would see only the first four elements.
        source.replace(
            "        max_acc = cute.arch.fmax",
            "        lane = lane % 4\n        max_acc = cute.arch.fmax",
        ),
        source.replace("value - scaled1) * 1.25", "value - scaled1) * 1.5"),
        source.replace("cache[3] = x[3]", "cache[3] = x[2]"),
        source.replace("scaled1 = mi", "scaled1 = mi * 1.0"),
        # The output sweep reads eight slots, but the other sweeps
        # only visit the first four.
        source.replace("range_constexpr(8)", "range_constexpr(4)", 2),
        # The same vector loop under a different outer range.
        source.replace(
            "for tile in range(0, 8, 8):\n    for lane",
            "for tile in range(0, 16, 8):\n    for lane",
        ),
        source.replace(
            "        value = ",
            "        if lane == 3:\n            continue\n        value = ",
            1,
        ),
    ):
        assert mismatch != source
        changed = _source(
            fuse_cluster_online_pair(ast.parse(mismatch).body, {}, fast_math=True)
        )
        assert "_pair_exp_cache" not in changed


@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize(
    "carrier",
    [
        "cutlass.Float32(local_max + local_max)",
        "cutlass.Float32(0)",
        "cutlass.Float32(cutlass.Float16(local_max))",
    ],
)
def test_cluster_frame_must_carry_the_reduced_maximum(
    fast_math: bool, carrier: str
) -> None:
    # A negative local maximum doubled, or rounded down, can make the
    # local exponential overflow before the packed exchange rescales it.
    source = _centered_source()
    matched = _source(
        fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=fast_math)
    )
    assert matched.count("_cute_grouped_reduce_cluster_online_pair(") == 1
    source = source.replace("mi = cutlass.Float32(local_max)", f"mi = {carrier}")
    body = ast.parse(source).body
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=fast_math)) == source


def test_cluster_frame_needs_the_identity_and_the_reaching_maximum() -> None:
    source = _source(_body(_FUSED)).replace(
        "mi = cutlass.Float32(local_max)",
        "mi = cute.arch.fmax(mi, local_max, nan=True)",
    )
    positive = _source(
        fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=True)
    )
    assert "_pair_exp_cache_0" in positive
    for changed in (
        # Contains the text '-inf' but starts from +inf.
        source.replace("float('-inf')", "-float('-inf')", 1),
        source.replace(
            "    local_max =",
            "    max_acc = cutlass.Float32(float('-inf'))\n    local_max =",
        ),
        source.replace("scaled0 = ", "mi = cutlass.Float32(0)\nscaled0 = "),
        source.replace("scaled1 = ", "mi = cutlass.Float32(0)\nscaled1 = "),
        source.replace("scaled0 = mi * 1.0\n", "").replace(
            "    total = ", "    scaled0 = mi * 1.0\n    total = "
        ),
    ):
        assert changed != source
        body = ast.parse(changed).body
        assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == changed


def test_cached_output_cannot_rebind_the_slot_index() -> None:
    # The input cache holds eight elements, but the sum visits only
    # slots 0..3. The output sweep reads slots 4..7 with the same range.
    source = _source(_body(_UNFUSED)).replace(
        "range_constexpr(8)", "range_constexpr(4)"
    )
    before, header, output = source.rpartition(
        "for lane in cutlass.range_constexpr(4):"
    )
    assert header
    changed = before + header + "\n        lane = lane + 4" + output
    matched = _source(
        fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=True)
    )
    assert "_pair_exp_cache_0[lane]" in matched
    assert (
        _source(fuse_cluster_online_pair(ast.parse(changed).body, {}, fast_math=True))
        == changed
    )


@pytest.mark.parametrize("expression", [_CENTERED, _UNFUSED])
def test_cached_exponential_preserves_an_all_negative_infinity_row(
    expression: str,
) -> None:
    # Read the numerator as well as the quotient. A NaN denominator
    # cannot hide a zero numerator here.
    source = _source(_body(expression)).replace(
        "out[lane] = result", "out[lane] = result\n        aux[lane] = exponential"
    )
    if expression == _CENTERED:
        source = source.replace("mi * 1.0", "mi")
    body = fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=True)
    assert "_pair_exp_cache_0[lane] * _pair_rescale_0" in _source(body)
    code = compile(
        ast.fix_missing_locations(ast.Module(body, [])), "<cached pair>", "exec"
    )
    for global_max in (-np.inf, -1000.0, 0.0):
        aux = np.full(8, 42, dtype=np.float32)
        namespace = {
            "cutlass": SimpleNamespace(
                Float32=np.float32, Int64=np.int64, range_constexpr=range
            ),
            "cute": SimpleNamespace(
                make_rmem_tensor=np.empty,
                arch=SimpleNamespace(
                    alloc_smem=lambda *args: None,
                    fmax=lambda x, y, **kw: np.maximum(x, y),
                ),
                math=SimpleNamespace(exp2=np.exp2),
            ),
            "lane_id": 0,
            "x": np.full(8, -np.inf, dtype=np.float32),
            "out": np.empty_like(aux),
            "aux": aux,
            "_cute_grouped_reduce_block": lambda value, *args, **kw: value,
            "_cute_grouped_reduce_cluster_online_pair": lambda *args, top=global_max, **kw: (
                np.float32(top),
                1.0,
            ),
        }
        with np.errstate(invalid="ignore"):
            exec(code, namespace)
        if global_max == -np.inf:
            assert np.isnan(aux).all()
        else:
            np.testing.assert_array_equal(aux, np.zeros_like(aux))


@pytest.mark.parametrize("expression", [_FUSED, _UNFUSED], ids=["fma", "subtraction"])
def test_cached_pair_needs_fast_math(expression: str) -> None:
    """Rescaling cached exponentials rounds each output differently, so it
    needs fast_math; the exact pair does not match a distributed scale."""
    body = _body(expression)
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=False)) == before


@pytest.mark.parametrize("expression", [_FUSED, _UNFUSED], ids=["fma", "subtraction"])
def test_pair_preserves_the_matched_arithmetic_and_frame(expression: str) -> None:
    body = _body(expression)
    before = _source(body)
    after = _source(fuse_cluster_online_pair(body, {}, fast_math=True))
    assert after.count("_cute_grouped_reduce_cluster_online_pair(") == 1
    assert "_cute_grouped_reduce_cluster(" not in after
    assert "_cute_grouped_reduce_block(" in after
    assert "mi = _pair_gmax_0" in after
    assert "_pair_negative_inf_0" in after
    assert "_pair_rescale_0" in after
    assert "fastmath=True" in after
    expected_exp = expression.replace("SCALED", "scaled0")
    assert before.count(expected_exp) == 2
    assert after.count(expected_exp) == 1
    assert expression.replace("SCALED", "scaled1") not in after
    assert after.count("cute.math.fma(") == (1 if expression == _FUSED else 0)


@pytest.mark.parametrize("dtype", ["Float16", "BFloat16"])
def test_raw_half_cache_keeps_fp32_fma_after_bitcast(dtype: str) -> None:
    body = _body(
        _FUSED,
        value=f"cutlass.Float32(cutlass.Uint16(ROW[lane]).bitcast(cutlass.{dtype}))",
    )
    after = _source(fuse_cluster_online_pair(body, {}, fast_math=True))
    assert after.count("_cute_grouped_reduce_cluster_online_pair(") == 1
    assert _FUSED.replace("SCALED", "scaled0") in after


@pytest.mark.parametrize("reverse", [False, True])
def test_different_rounding_between_sweeps_keeps_two_exchanges(reverse: bool) -> None:
    pair = (_UNFUSED, _FUSED) if reverse else (_FUSED, _UNFUSED)
    body = _body(*pair)
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


# Each form violates a different part of the FMA contract, including
# argument position, scale, type, call signature and namespace.
@pytest.mark.parametrize(
    "fma",
    [
        "cute.math.fma(value, 1.0, SCALED)",
        "cute.math.fma(value, 1.0, -cutlass.Float32(SCALED))",
        "cute.math.fma(value, 1.0, -(SCALED + 1.0))",
        "cute.math.fma(value, 1.5, -SCALED)",
        "cute.math.fma(value, 1, -SCALED)",
        "cute.math.fma(value, factor, -SCALED)",
        "cute.math.fma(value, -1.25, -SCALED)",
        "cute.math.fma(value, 0.0, -SCALED)",
        "cute.math.fma(value, 1e999, -SCALED)",
        "cute.math.fma(value, 1.0, -SCALED, fastmath=True)",
        "cute.math.fma(value, 1.0, -SCALED, rounding=mode)",
        "cute.math.fma(value, 1.0, -SCALED, True)",
        "other.math.fma(value, 1.0, -SCALED)",
    ],
)
def test_unmodelled_fma_keeps_original_exchanges(fma: str) -> None:
    body = _body(f"cute.math.exp2({fma})")
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


@pytest.mark.parametrize(
    "value",
    [
        "cache[lane]",
        "cutlass.Float16(cache[lane])",
        "cutlass.Float32(opaque(cache[lane]))",
        "cutlass.Float32(cache[opaque(lane)])",
        "cutlass.Float32(cache[(lane := lane + 1)])",
        "cutlass.Float32(cache[lane + SCALED])",
        "cutlass.Float32(cache[lane] + SCALED)",
        "cutlass.Float32(cache[lane] + cache[lane + 1])",
    ],
)
def test_new_fma_path_requires_one_fp32_cache_read(value: str) -> None:
    body = ast.parse(
        _source(_body(_FUSED))
        .replace("value = cutlass.Float32(cache[lane])", f"value = {value}", 1)
        .replace("SCALED", "scaled0")
    ).body
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


def test_scaled_max_hidden_by_a_local_index_alias_keeps_original_exchanges() -> None:
    body = ast.parse(
        _source(_body(_FUSED)).replace(
            "value = cutlass.Float32(cache[lane])",
            "index = lane + scaled0\n        value = cutlass.Float32(cache[index])",
            1,
        )
    ).body
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


def test_a_cache_slot_every_lane_shares_keeps_two_exchanges() -> None:
    # The exponent reads a single slot (a scale every lane loads alike,
    # fuse_two_pass_loads' lane-invariant cache) beside an uncached value:
    # the pair would cache each lane's exponential at that one slot and give
    # every output the last lane's.
    body = ast.parse(
        _source(_body("cute.math.exp2(value * cache[0] - SCALED)"))
        .replace(
            "cache = cute.make_rmem_tensor(8, cutlass.Float32)",
            "cache = cute.make_rmem_tensor(1, cutlass.Float32)",
        )
        .replace("cutlass.Float32(cache[lane])", "cutlass.Float32(x[lane])")
    ).body
    before = _source(body)
    assert "cache[0]" in before
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


# The sum moves into the frame of a CTA's own maximum, which bounds its
# exponents only if each term is the exponential of the very element the max
# sweep reduced, less the scaled maximum.


# Both spellings of the exponent for every element: the pass reads the minuend
# off each of them in its own way (the first operand of the FMA, the product's
# factor), and either reading has to be compared with what the max reduced.
@pytest.mark.parametrize("expression", [_FUSED, _UNFUSED], ids=["fma", "subtraction"])
@pytest.mark.parametrize(
    "reduced",
    [
        # The max of another value than the one the sum exponentiates.
        "cutlass.Float32(ROW[lane]) * -1.0",
        "cutlass.Float32(ROW[lane]) * 2.0",
        "cutlass.Float32(ROW[lane + 1])",
        "cutlass.Float32(other[lane])",
        "cute.math.min(cutlass.Float32(ROW[lane]), 0.0)",
    ],
)
def test_cached_pair_needs_the_sum_to_exponentiate_the_reduced_element(
    expression: str, reduced: str
) -> None:
    body = _body(expression, reduced=reduced)
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


@pytest.mark.parametrize(
    "old,new",
    [
        # A term that is no exponential, and one that does not scale with
        # the frame.
        (
            "sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL)",
            "sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL + 1.0)",
        ),
        (
            "sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL)",
            "sum_acc = sum_acc * 2.0 + cutlass.Float32(EXPONENTIAL)",
        ),
        # A NaN-dropping max: the packed exchange folds NaN-propagating maxima.
        ("cutlass.Float32(x[lane]), nan=True)", "cutlass.Float32(x[lane]))"),
        # The cache holds another row than the max sweep reduced.
        ("cache[3] = x[3]", "cache[3] = y[3]"),
    ],
)
def test_cached_pair_declines_sums_the_frame_does_not_bound(old: str, new: str) -> None:
    exponential = _FUSED.replace("SCALED", "scaled0")
    old, new = (text.replace("EXPONENTIAL", exponential) for text in (old, new))
    source = _source(_body(_FUSED))
    assert source.count(old) == 1
    body = ast.parse(source.replace(old, new)).body
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


@pytest.mark.parametrize("mask", ["keep", "other"])
def test_cached_pair_declines_masked_sums(mask: str) -> None:
    """The frame bounds the terms under the max's mask; the write sweep gets
    the cached exponentials for every element, and nothing puts it under
    that mask.  A slice the mask empties would store zeros."""
    exponential = _FUSED.replace("SCALED", "scaled0")
    source = (
        _source(_body(_FUSED))
        .replace(
            "cutlass.Float32(x[lane]), nan=True)",
            "cutlass.Float32(x[lane]) if keep else cutlass.Float32(float('-inf')), nan=True)",
        )
        .replace(
            f"sum_acc = sum_acc + cutlass.Float32({exponential})",
            f"sum_acc = sum_acc + (cutlass.Float32({exponential}) if {mask} else cutlass.Float32(0))",
        )
    )
    assert " if keep else " in source
    assert f" if {mask} else cutlass.Float32(0)" in source
    body = ast.parse(source).body
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


@pytest.mark.parametrize(
    "old,new",
    [
        # Something else added to the sum, which the fold would rescale too:
        # a start that is not zero, another update.
        ("    sum_acc = cutlass.Float32(0)", "    sum_acc = cutlass.Float32(5.0)"),
        ("    total = ", "    sum_acc = sum_acc + cutlass.Float32(1.0)\n    total = "),
        (
            "        sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL)",
            (
                "        sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL)\n"
                "        sum_acc = sum_acc + cutlass.Float32(y[lane])"
            ),
        ),
        # Other readers of values that are in the CTA's frame now: the
        # exponential, the CTA's sum, the scaled maximum.
        (
            "        sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL)",
            (
                "        sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL)\n"
                "        aux[lane] = exponential"
            ),
        ),
        ("    total = ", "    aux[0] = sum_acc\n    total = "),
        ("\n    EOF", "\naux[0] = scaled0\n    EOF"),
        # A second copy of the exponential, stored as it is or under a name
        # of its own.
        (
            "        sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL)",
            (
                "        sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL)\n"
                "        aux[lane] = EXPONENTIAL"
            ),
        ),
        (
            "        sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL)",
            (
                "        again = EXPONENTIAL\n"
                "        sum_acc = sum_acc + cutlass.Float32(EXPONENTIAL)\n"
                "        aux[lane] = again"
            ),
        ),
    ],
)
def test_cached_pair_declines_other_uses_of_the_frame(old: str, new: str) -> None:
    exponential = _FUSED.replace("SCALED", "scaled0")
    old, new = (text.replace("EXPONENTIAL", exponential) for text in (old, new))
    source = _source(_body(_FUSED)) + "\n    EOF"
    assert source.count(old) == 1
    body = ast.parse(source.replace(old, new).replace("\n    EOF", "")).body
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


def test_cached_pair_declines_a_sum_started_ahead_of_the_sweeps() -> None:
    """A start the fold would rescale, where the sum sweep does not show it."""
    source = (
        _source(_body(_FUSED))
        .replace("    sum_acc = cutlass.Float32(0)\n", "")
        .replace(
            "mi = cutlass.Float32(float('-inf'))\n",
            "sum_acc = cutlass.Float32(5.0)\nmi = cutlass.Float32(float('-inf'))\n",
        )
    )
    assert source.count("sum_acc = cutlass.Float32(") == 1
    body = ast.parse(source).body
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


def test_scaled_maximum_bound_in_the_sum_sweep_pairs() -> None:
    """``scaled = mi * C`` at the head of the sum sweep is the frame as well
    as one between the sweeps."""
    source = _source(_body(_FUSED)).replace(
        "scaled0 = mi * 1.0\nfor tile in range(0, 8, 8):\n    sum_acc = cutlass.Float32(0)\n",
        "for tile in range(0, 8, 8):\n    sum_acc = cutlass.Float32(0)\n    scaled0 = mi * 1.0\n",
    )
    assert "    scaled0 = mi * 1.0" in source
    after = _source(
        fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=True)
    )
    assert after.count("_cute_grouped_reduce_cluster_online_pair(") == 1


def test_another_scale_in_the_exponent_is_not_the_frame() -> None:
    body = _body("cute.math.exp2(value * 2.0 - SCALED)")
    before = _source(body)
    assert _source(fuse_cluster_online_pair(body, {}, fast_math=True)) == before


# Ahead of ``ast_rename`` a value that a loop carries or a branch joins has
# several names (the rename groups); the pass asks its questions of variables.


def _insert(
    body: list[ast.stmt], anchor: str, statement: str, *, behind: bool = False
) -> None:
    """Put ``statement`` in front of (or ``behind``) the top-level statement
    ``anchor``."""
    (position,) = [
        index for index, top in enumerate(body) if ast.unparse(top) == anchor
    ]
    position += behind
    body[position:position] = ast.parse(statement).body


def test_cleanup_keeps_a_binding_read_under_another_name_of_its_variable() -> None:
    """Sweep C's loop binds ``twice_1``, a name of the carried ``twice`` that
    the statement behind the loop reads."""
    source = (
        _source(_body(_FUSED)).replace(
            "        out[lane] = result",
            "        out[lane] = result\n        twice_1 = total * 2.0",
        )
        + "\nsums[0] = twice"
    )
    after = _source(
        fuse_cluster_online_pair(
            ast.parse(source).body,
            {},
            rename_groups={"twice_1": "twice"},
            fast_math=True,
        )
    )
    assert after.count("_cute_grouped_reduce_cluster_online_pair(") == 1
    assert "twice_1 = total * 2.0" in after
    # A name of its own that nothing reads goes, like the exponent's operand.
    after = _source(
        fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=True)
    )
    assert after.count("_cute_grouped_reduce_cluster_online_pair(") == 1
    assert "twice_1 = total * 2.0" not in after
    assert after.count("value = cutlass.Float32(cache[lane])") == 1


_WEIGHTED = "cutlass.Float32(ROW[lane]) * weight"


@pytest.mark.parametrize(
    "ahead_of,statement,rename_groups,paired",
    [
        # The exponents of sweep B and sweep C have the same text; they are
        # the same value only if nothing binds ``weight`` from B to C.
        (
            "scaled1 = mi * 1.0",
            "weight_1 = weight * 2.0",
            {"weight_1": "weight"},
            False,
        ),
        ("scaled1 = mi * 1.0", "weight = weight * 2.0", None, False),
        (
            "scaled1 = mi * 1.0",
            "if flag:\n    weight_1 = weight * 2.0",
            {"weight_1": "weight"},
            False,
        ),
        (
            "scaled1 = mi * 1.0",
            "for step in range(3):\n    weight_1 = weight * 2.0",
            {"weight_1": "weight"},
            False,
        ),
        # Bound between the max sweep and the sum sweep, the sum's minuend is
        # not the element the max reduced.
        (
            "scaled0 = mi * 1.0",
            "weight_1 = weight * 2.0",
            {"weight_1": "weight"},
            False,
        ),
        (
            "scaled0 = mi * 1.0",
            "while flag:\n    weight_1 = weight * 2.0",
            {"weight_1": "weight"},
            False,
        ),
        # Ahead of the max sweep all three read the new value; another
        # variable is none of the exponent's.
        (
            "mi = cutlass.Float32(float('-inf'))",
            "weight_1 = weight * 2.0",
            {"weight_1": "weight"},
            True,
        ),
        ("scaled1 = mi * 1.0", "weight_1 = weight * 2.0", {"weight_1": "other"}, True),
    ],
)
def test_cached_exponential_needs_its_names_unbound_between_the_sweeps(
    ahead_of: str,
    statement: str,
    rename_groups: dict[str, str] | None,
    paired: bool,
) -> None:
    body = _body(_UNFUSED, value=_WEIGHTED)
    _insert(body, ahead_of, statement)
    after = _source(
        fuse_cluster_online_pair(body, {}, rename_groups=rename_groups, fast_math=True)
    )
    assert ("_cute_grouped_reduce_cluster_online_pair(" in after) == paired
    assert after.count("_cute_grouped_reduce_cluster(") == (0 if paired else 2)


@pytest.mark.parametrize(
    "scaled,anchor,behind",
    [
        # Bound again ahead of sweep B's exponent, which reads it.
        ("scaled0", "scaled0 = mi * 1.0", True),
        # Bound again behind sweep B, ahead of the rescale, which reads it.
        ("scaled0", "scaled1 = mi * 1.0", False),
        # Bound again ahead of sweep C's exponent.
        ("scaled1", "scaled1 = mi * 1.0", True),
    ],
)
def test_scaled_maximum_is_its_variable_s_one_binding(
    scaled: str, anchor: str, behind: bool
) -> None:
    """``mi * C`` under a name whose variable is bound a second time is not
    the frame that every read of the name sees."""
    statement = f"{scaled}_1 = other + 1.0"
    body = _body(_FUSED)
    _insert(body, anchor, statement, behind=behind)
    before = _source(body)
    after = _source(
        fuse_cluster_online_pair(
            body, {}, rename_groups={f"{scaled}_1": scaled}, fast_math=True
        )
    )
    assert after == before
    # As a variable of its own the second name leaves the scaled maximum alone.
    body = _body(_FUSED)
    _insert(body, anchor, statement, behind=behind)
    after = _source(fuse_cluster_online_pair(body, {}, fast_math=True))
    assert after.count("_cute_grouped_reduce_cluster_online_pair(") == 1


def test_exponent_operand_bound_again_is_not_the_cache_read() -> None:
    """Sweep B binds the exponent's operand a second time ahead of the
    exponent, under another name of the variable: the exponent does not read
    the cache slot the first binding names."""
    source = _source(_body(_FUSED)).replace(
        "        exponential = cute.math.exp2(cute.math.fma(value, 1.0, -scaled0))",
        "        value_1 = cutlass.Float32(other[lane])\n"
        "        exponential = cute.math.exp2(cute.math.fma(value, 1.0, -scaled0))",
        1,
    )
    assert "value_1" in source
    before = _source(ast.parse(source).body)
    after = _source(
        fuse_cluster_online_pair(
            ast.parse(source).body,
            {},
            rename_groups={"value_1": "value"},
            fast_math=True,
        )
    )
    assert after == before
    # A variable of its own leaves the operand alone.
    after = _source(
        fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=True)
    )
    assert after.count("_cute_grouped_reduce_cluster_online_pair(") == 1


@pytest.mark.parametrize(
    "old,new,rename_groups",
    [
        # Read behind the write sweep, under another name of the variable.
        ("\n    EOF", "\nsums[0] = inverse_1\n    EOF", {"inverse_1": "inverse"}),
        # Read a second time in the write sweep.
        (
            "        out[lane] = result",
            "        out[lane] = result\n        aux[lane] = value * inverse",
            None,
        ),
    ],
)
def test_rescale_is_folded_only_into_a_scalar_with_one_read(
    old: str, new: str, rename_groups: dict[str, str] | None
) -> None:
    """The rescale may be folded into the scalar the cached exponential is
    multiplied by only if nothing else reads that variable: another reader
    would see it rescaled."""
    source = _source(_body(_FUSED)).replace(
        "scaled1 = mi * 1.0\ninverse = 1.0 / total",
        "inverse = 1.0 / total\nscaled1 = mi * 1.0",
    )
    folded = _source(
        fuse_cluster_online_pair(ast.parse(source).body, {}, fast_math=True)
    )
    assert "inverse = inverse * _pair_rescale_0" in folded
    assert "exponential = _pair_exp_cache_0[lane]\n" in folded
    read_elsewhere = (source + "\n    EOF").replace(old, new).replace("\n    EOF", "")
    assert read_elsewhere != source
    after = _source(
        fuse_cluster_online_pair(
            ast.parse(read_elsewhere).body,
            {},
            rename_groups=rename_groups,
            fast_math=True,
        )
    )
    assert after.count("_cute_grouped_reduce_cluster_online_pair(") == 1
    assert "inverse = inverse * _pair_rescale_0" not in after
    assert "exponential = _pair_exp_cache_0[lane] * _pair_rescale_0" in after


# Centered FP32 exponentials and the packed cluster exchange.


CUDA_DEVICE = "cuda"


def _fill_cluster_rows(x: torch.Tensor, cluster: int, generation: int) -> None:
    columns = x.shape[1]
    segment = columns // cluster
    x.normal_()
    x[1:5].fill_(-torch.inf)
    finite_segment = generation % cluster
    x[1, finite_segment * segment : (finite_segment + 1) * segment] = -1000.0
    x[2, :segment] = -1.0
    x[4, -1] = torch.inf
    x[5, generation % columns] = torch.nan
    x[6, columns - 1 - generation % columns] = torch.nan
    x[7].zero_()
    x[7, ::2] = -0.0
    if generation:
        x[7, :segment] = torch.finfo(x.dtype).min
        if generation % 2 == 0:
            x[7].fill_(torch.finfo(x.dtype).min)


def _check_cluster_rows(actual: torch.Tensor, x: torch.Tensor) -> None:
    expected = x.float().softmax(dim=1).to(x.dtype)
    assert torch.equal(torch.isnan(actual), torch.isnan(expected))
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3, equal_nan=True)
    # Empty CTA slices of otherwise finite rows must contribute exact zeros.
    empty = torch.isneginf(x[1:3])
    assert torch.equal(actual[1:3][empty], torch.zeros_like(actual[1:3][empty]))


@pytest.mark.cuda
@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fast_softmax_does_not_scale_the_extreme_maximum_first() -> None:
    x = torch.full((8, 64), torch.finfo(torch.float32).min, device=CUDA_DEVICE)
    x[1].fill_(torch.finfo(x.dtype).max)
    x[2].fill_(-1e10)
    kernel = helion.kernel(
        softmax_two_pass_kernel.fn,
        backend="cute",
        fast_math=True,
        config=helion.Config(block_sizes=[4, 32]),
    )
    torch.testing.assert_close(kernel(x), x.softmax(dim=1), rtol=1e-6, atol=0)


@pytest.mark.cuda
@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_guarded_softmax_centers_on_the_global_maximum() -> None:
    columns = 32768
    x = torch.zeros(8, columns, dtype=torch.bfloat16, device=CUDA_DEVICE)
    x[:, : columns // 2] = torch.finfo(x.dtype).min
    # A scaled CTA-local maximum would overflow in the first CTA.
    kernel = helion.kernel(
        import_example("softmax").softmax_two_pass.fn,
        backend="cute",
        static_shapes=True,
        fast_math=True,
        config=helion.Config(
            block_sizes=[1, columns],
            num_threads=[0, 256],
            cute_vector_widths=[1, 8],
            cute_lane_layouts=["blocked", "strided"],
            cute_cluster_n=2,
        ),
    )
    torch.testing.assert_close(kernel(x), x.softmax(dim=1), atol=0, rtol=0)


@pytest.mark.cuda
@skipIfRefEager("checks the compiled cluster exchange and graph replay")
@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fast_math", [False, True])
@pytest.mark.parametrize(
    "dtype,columns,cluster", [(torch.bfloat16, 32768, 2), (torch.float16, 65536, 4)]
)
def test_cluster_fma_frames_fresh_pointers_and_mutated_graphs(
    dtype: torch.dtype, columns: int, cluster: int, fast_math: bool
) -> None:
    torch.manual_seed(20260913)
    kernel = helion.kernel(
        softmax_two_pass_kernel.fn,
        backend="cute",
        static_shapes=True,
        fast_math=fast_math,
        autotune_effort="none",
    )
    config = helion.Config(
        block_sizes=[1, columns],
        num_threads=[0, 256],
        cute_vector_widths=[1, 8],
        cute_lane_layouts=["blocked", "strided"],
        cute_cluster_n=cluster,
    )
    retained: list[torch.Tensor] = []
    for replacement in range(2):
        x = torch.empty((8, columns), dtype=dtype, device=CUDA_DEVICE)
        if retained:
            assert x.data_ptr() != retained[0].data_ptr()
        retained.append(x)
        _fill_cluster_rows(x, cluster, replacement)
        bound = kernel.bind((x,))
        source = bound.to_code(config)
        assert source.count("_cute_grouped_reduce_cluster_online_pair(") == 1
        assert "_cute_grouped_reduce_cluster(" not in source
        assert f"fastmath={fast_math}" in source
        assert source.index("operator.eq(mi,") > source.index("mi = _pair_gmax_0")
        if fast_math:
            assert " - _helion_frame_0) * 1.4426950408889634" in source
            assert (
                "((cutlass.Float32(float('-inf')) if _pair_negative_inf_0 "
                "else _helion_frame_0) - _helion_frame_1) * 1.4426950408889634"
                in source
            )
            assert "_helion_scaled_" not in source
            assert "_pair_negative_inf_0" in source and "_pair_rescale_0" in source
        else:
            # Exact exponentials: no distributed scale, no cached and
            # rescaled values, sweep B in the zero-guarded CTA frame.
            assert "_pair_frame_0" in source
            for absent in ("_helion_scaled_", "_pair_exp_cache_", "_pair_rescale_"):
                assert absent not in source
        bound.set_config(config)

        invoke = partial(bound, x)
        _check_cluster_rows(invoke(), x)
        replay = _make_cudagraph_replay(invoke)
        output = replay()
        for mutation in range(4):
            _fill_cluster_rows(x, cluster, replacement * 4 + mutation)
            snapshot = x.view(torch.uint8).clone()
            _check_cluster_rows(invoke(), x)
            output.fill_(torch.nan)
            actual = replay()
            _check_cluster_rows(actual, x)
            assert torch.equal(x.view(torch.uint8), snapshot)
