from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING
from typing import cast

import numpy as np
import pytest

from helion._compiler.cute.resident_reductions import ResidentReductionLayout
from helion._compiler.cute.resident_reductions import feature_index_expression
from helion._testing import skipUnlessBackends
from helion._testing.cute_resident_reductions import _FEATURES
from helion._testing.cute_resident_reductions import _TENSORS
from helion._testing.cute_resident_reductions import _namespace
from helion._testing.cute_resident_reductions import _rewrite
from helion._testing.cute_resident_reductions import _run_pipeline
from helion._testing.cute_resident_reductions import _source
from helion._testing.cute_resident_reductions import _Tensor

if TYPE_CHECKING:
    from types import SimpleNamespace

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@pytest.mark.parametrize(
    "rows,group_rows",
    [
        (0, 1),
        (1, 1),
        (3, 1),
        (0, 2),
        (1, 2),
        (3, 2),
        (4, 2),
        (0, 4),
        (1, 4),
        (3, 4),
        (4, 4),
    ],
)
@pytest.mark.parametrize("width", [1, 2, 4, 8])
@pytest.mark.parametrize("initial", [0.0, -0.0, 0.75])
@pytest.mark.parametrize("pipelined", [False, True])
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("reciprocal", [False, True])
def test_resident_keeps_carries_and_masked_output_semantics(
    rows: int,
    group_rows: int,
    width: int,
    initial: float,
    pipelined: bool,
    bounded: bool,
    reciprocal: bool,
) -> None:
    original = _source(rows=rows, width=width, bounded=bounded)
    if reciprocal:
        original = original.replace(
            "coefficient = reduced_product / 16",
            "reciprocal_product = 0.0625\n        coefficient = reduced_product * reciprocal_product",
        ).replace(
            "average = reduced_gradient / 16",
            "reciprocal_gradient = 0.0625\n        average = reduced_gradient * reciprocal_gradient",
        )
    source = _rewrite(
        original,
        width=width,
        group_rows=group_rows,
        pipelined=pipelined,
    )
    assert "resident_state" in source
    assert "_helion_lane_reduce" not in source
    if width > 1:
        if not pipelined:
            assert "_cute_resident_load_vector(x," in source
            assert "_cute_resident_load_vector(dy," in source
        assert "_cute_resident_store_vector(partial," in source
        assert "_cute_resident_store_vector(out," not in source
    rng = np.random.default_rng(2813)
    for _iteration in range(3):
        # Every invocation changes all inputs, including the row statistics.
        x = rng.normal(size=(rows, _FEATURES)).astype(np.float32)
        dy = rng.normal(size=x.shape).astype(np.float32)
        weight = rng.normal(size=_FEATURES).astype(np.float32)
        mean = rng.normal(size=rows).astype(np.float32)
        scale = rng.uniform(0.5, 2, size=rows).astype(np.float32)
        out = np.full(x.shape, np.float32(17))
        partial = np.full(_FEATURES, np.float32(19))
        tensors = {
            name: _Tensor(value)
            for name, value in zip(
                _TENSORS, (x, dy, weight, mean, scale, out, partial), strict=True
            )
        }
        namespace = (
            _namespace()
            | tensors
            | {"initial": initial, "limit": 11, "row_limit": rows}
        )
        exec(compile(source, "<resident reduction>", "exec"), namespace)
        normalized = (x - mean[:, None]) * scale[:, None]
        weighted = dy * weight
        expected = (
            weighted
            - (
                normalized * (normalized * weighted).sum(-1, keepdims=True) / _FEATURES
                + weighted.sum(-1, keepdims=True) / _FEATURES
            )
        ) * scale[:, None]
        expected[:, 11:] = np.float32(17)
        expected_partial = np.full(_FEATURES, np.float32(initial))
        for row in range(rows):
            expected_partial = expected_partial + dy[row] * normalized[row]
        np.testing.assert_allclose(out, expected, rtol=2e-6, atol=2e-6)
        np.testing.assert_array_equal(partial, expected_partial)
        if rows == 0:
            np.testing.assert_array_equal(
                np.signbit(partial), np.signbit(expected_partial)
            )
        assert tensors["x"].reads == rows * _FEATURES
        assert tensors["dy"].reads == rows * _FEATURES
        assert tensors["weight"].reads == _FEATURES
        assert tensors["mean"].reads == rows
        assert tensors["scale"].reads == rows
        assert not namespace["pending_copies"]
        assert not namespace["uncommitted_copies"]


def test_clipped_rows_require_the_same_size_and_signed_start() -> None:
    # A uniform integer may be negative; it does not grant the tensor-size
    # proof. A different row start or a reordered comparison is unsafe too.
    begin = "cutlass.Int32(100)"
    span = "(row_limit if row_limit < 4 else 4)"
    last = f"(row_limit - {span})"
    cap = f"({begin} if {begin} < {last} else {last})"
    original = (
        _source(width=4)
        .replace(
            "range(cutlass.Int32(0), cutlass.Int32(3))",
            f"range({begin}, cutlass.Int32({cap} + {span}))",
        )
        .replace("cutlass.Int32(row)", f"(cutlass.Int32(row) - {begin})")
    )
    sizes = frozenset({"row_limit"})
    rewritten = _rewrite(
        original, width=4, group_rows=2, pipelined=True, tensor_size_names=sizes
    )
    assert "resident_state" in rewritten
    for size, rows in ((75, 0), (102, 2), (110, 4)):
        _assert_grouped_rows_match(original, rewritten, rows, 2, row_limit=size)
    assert "resident_state" not in _rewrite(original, width=4)
    assert "resident_state" not in _rewrite(
        original.replace(f"range({begin},", "range(cutlass.Int32(0),"),
        width=4,
        tensor_size_names=sizes,
    )
    assert "resident_state" not in _rewrite(
        original.replace(f"{begin} < {last}", f"{begin} > {last}"),
        width=4,
        tensor_size_names=sizes,
    )


@pytest.mark.parametrize(
    "begin,end",
    [
        (2**31 - 2, 2**31 - 1),
        (2**31 - 5, 2**31 - 1),
        (2**31 - 6, 2**31 - 1),
        (-(2**31), -(2**31) + 1),
        (-(2**31), -(2**31) + 5),
        (2**31 - 1, 2**31 - 1),
    ],
)
@pytest.mark.parametrize("group_rows", [1, 2, 4])
@pytest.mark.parametrize("pipelined", [False, True])
def test_grouped_rows_keep_int32_endpoint_semantics(
    begin: int, end: int, group_rows: int, pipelined: bool
) -> None:
    original = _source(width=4).replace(
        "range(cutlass.Int32(0), cutlass.Int32(3))",
        f"range(cutlass.Int32({begin}), cutlass.Int32({end}))",
    )
    # Rebase valid original accesses into small buffers while retaining the
    # exact Int32 row domain that grouped scheduling must preserve.
    original = original.replace(
        "cutlass.Int32(row)", f"(cutlass.Int32(row) - cutlass.Int32({begin}))"
    )
    rewritten = _rewrite(original, width=4, group_rows=group_rows, pipelined=pipelined)
    assert "resident_state" in rewritten
    _assert_grouped_rows_match(original, rewritten, end - begin, group_rows)


def _lane_sum(value: np.float32, *args: object, **kwargs: object) -> np.float32:
    """The lane reduction of a value that every feature holds, as the inputs
    of ``_assert_grouped_rows_match`` give each name of a row: the reference
    then executes the original serial schedule exactly."""
    total = np.float32(0)
    for _ in range(_FEATURES):
        total = total + value
    return total


def _assert_grouped_rows_match(
    original: str, rewritten: str, rows: int, group_rows: int, *, row_limit: int = 0
) -> None:
    results = []
    for source in (original, rewritten):
        shape = (rows + group_rows, _FEATURES)
        tensors = dict(
            zip(
                _TENSORS,
                (
                    _Tensor(np.ones(shape, dtype=np.float32)),
                    _Tensor(np.ones(shape, dtype=np.float32)),
                    _Tensor(np.zeros(_FEATURES, dtype=np.float32)),
                    _Tensor(np.zeros(shape[0], dtype=np.float32)),
                    _Tensor(np.ones(shape[0], dtype=np.float32)),
                    _Tensor(np.full(shape, 17, dtype=np.float32)),
                    _Tensor(np.full(_FEATURES, 19, dtype=np.float32)),
                ),
                strict=True,
            )
        )
        namespace = (
            _namespace()
            | tensors
            | {
                "initial": -0.0,
                "limit": _FEATURES,
                "row_limit": np.int32(row_limit),
                "_helion_lane_reduce": _lane_sum,
            }
        )
        with np.errstate(over="raise", invalid="raise"):
            exec(compile(source, "<resident Int32 endpoints>", "exec"), namespace)
        assert not namespace["pending_copies"]
        assert not namespace["uncommitted_copies"]
        results.append(tensors)
    for name in _TENSORS:
        before, after = (result[name] for result in results)
        np.testing.assert_array_equal(after.values, before.values)
        np.testing.assert_array_equal(
            np.signbit(after.values), np.signbit(before.values)
        )
        if name in {"mean", "scale"}:
            assert before.reads == rows * _FEATURES
            assert after.reads == rows
        else:
            assert after.reads == before.reads


@pytest.mark.parametrize(
    "before,after",
    [
        ("old_carry = carry", "old_carry = carry\n        opaque(x)"),
        ("old_carry = carry", "old_carry = carry\n        cute.arch.sync_threads()"),
        ("w = (weight.iterator + cutlass.Int32(column)).load()", "w = weight[column]"),
        ("carry = cutlass.Float32(initial)", "carry = cutlass.Float64(initial)"),
        ("carry = old_carry + increment", "carry = old_carry + reduced_product"),
        # An update that reads nothing of its feature: hoisted out of the
        # feature loop, it would leave the carry its old value.
        ("carry = old_carry + increment", "carry = cutlass.Float32(row)"),
        (
            "result = centered_gradient * scale_value",
            "result = centered_gradient * carry",
        ),
        (
            "(partial.iterator + cutlass.Int32(column)).store(carry)",
            "(partial.iterator + cutlass.Int32(column)).store(result)",
        ),
        (
            "for row in range(cutlass.Int32(0), cutlass.Int32(3)):",
            "for row in range(cutlass.Int32(0), cutlass.Int32(3), 2):",
        ),
        (
            "for row in range(cutlass.Int32(0), cutlass.Int32(3)):",
            "for row in range(cutlass.Int32(column), cutlass.Int32(column + 3)):",
        ),
        (
            "for row in range(cutlass.Int32(0), cutlass.Int32(3)):",
            "for row in range(cutlass.Int32(cute.arch.thread_idx()[0]), cutlass.Int32(cute.arch.thread_idx()[0] + 3)):",
        ),
        (
            "for row in range(cutlass.Int32(0), cutlass.Int32(3)):",
            "for row in range(cutlass.Int32(mean[0]), cutlass.Int32(mean[0] + 3)):",
        ),
        (
            "for row in range(cutlass.Int32(0), cutlass.Int32(3)):",
            "for row in range(2147483648, 2147483651):",
        ),
        (
            "for row in range(cutlass.Int32(0), cutlass.Int32(3)):",
            "for row in range(cutlass.Int64(row_limit), cutlass.Int64(row_limit) + 3):",
        ),
        (
            "for row in range(cutlass.Int32(0), cutlass.Int32(3)):",
            "for row in range(cutlass.Int32(row_limit) + 2147483648, cutlass.Int32(row_limit) + 2147483651):",
        ),
        ("old_carry = carry", "old_carry = stale\n        stale = carry"),
        ("old_carry = carry", "old_carry = carry\n        old_carry = old_carry + 1"),
        (
            "cutlass.Int32(row) * 16 + cutlass.Int32(column)).store",
            "cutlass.Int32(row) * 8 + cutlass.Int32(column)).store",
        ),
        (
            "cutlass.Int32(row) * 16 + cutlass.Int32(column)).store",
            "cutlass.Int32(row) * 2147483648 + cutlass.Int32(column)).store",
        ),
        (
            "cutlass.Int32(row) * 16 + cutlass.Int32(column)).store",
            "cutlass.Int64(row) * 16 + cutlass.Int32(column)).store",
        ),
        (
            "cutlass.Int32(row) * 16 + cutlass.Int32(column)).store",
            "cutlass.Int32(row) * 16 + cutlass.Int32(column) + cutlass.Int32(cute.arch.thread_idx()[0])).store",
        ),
        (
            "normalized = centered * scale_value",
            "normalized = centered * scale_value\n        flag = column < limit",
        ),
    ],
)
def test_unknown_effects_aliases_and_loop_carried_values_decline(
    before: str, after: str
) -> None:
    source = _source()
    assert before in source
    source = source.replace(before, after)
    if "flag =" in source:
        source = source.replace("if column < limit:", "if flag:")
    rewritten = _rewrite(source)
    assert "resident_state" not in rewritten
    assert ast.dump(ast.parse(rewritten)) == ast.dump(ast.parse(source))


def test_a_marker_sums_the_carry_that_its_position_reads() -> None:
    """The rewrite sums a marker's input when the row's other statements have
    run for the feature.  Below the carry's update that is the carry the
    marker reads; above it the loop sums the carry the row started with, and
    keeps its form."""
    marker = (
        "        reduced_gradient = cutlass.Float32(_helion_lane_reduce("
        "weighted, 'sum', cutlass.Float32(0), threads_in_group=1))\n"
    )
    update = "        carry = old_carry + increment\n"
    source = _source(rows=2)
    assert marker in source and update in source
    carried = marker.replace("(weighted,", "(carry,")
    source = source.replace(marker, "")
    above = source.replace(update, carried + update)
    assert ast.dump(ast.parse(_rewrite(above))) == ast.dump(ast.parse(above))
    below = source.replace(update, update + carried)
    for group_rows, pipelined in ((1, False), (2, False), (2, True)):
        rewritten = _rewrite(below, group_rows=group_rows, pipelined=pipelined)
        assert "resident_state" in rewritten
        _assert_grouped_rows_match(below, rewritten, 2, group_rows)


@pytest.mark.parametrize(
    ("features", "stride", "resident"),
    [
        (24, 24, True),
        # 2**32 + 8 wraps to 8 as an Int32 offset: rows 0 and 1 would share
        # 16 of their 24 elements.  Its period is 2**29 rows, which three
        # rows are within.
        (24, 2**32 + 8, False),
        # 16 features divide 2**32: the stride wraps to a whole span.
        (16, 2**32 + 16, True),
        # A period of two rows, fewer than the loop runs.
        (16, 2**31, False),
    ],
)
def test_row_stores_stay_apart_modulo_the_int32_offset(
    features: int, stride: int, resident: bool
) -> None:
    literal = f"cutlass.Int32(row) * {features} + cutlass.Int32(column)).store"
    source = _source(features=features)
    assert literal in source
    source = source.replace(
        literal,
        "cutlass.Int32(row) * cutlass.Int32(out.layout.stride[0])"
        " + cutlass.Int32(column)).store",
    )
    rewritten = _rewrite(source, features=features, tensor_strides={("out", 0): stride})
    assert ("resident_state" in rewritten) is resident


@pytest.mark.parametrize(
    ("features", "staged"),
    [
        # Whole 16-byte copies of fp32 rows, and rows shorter than one copy,
        # which move whole.
        (24, True),
        (16, True),
        (2, True),
        (3, True),
        # A last copy that would run past the row's end.
        (6, False),
    ],
)
def test_a_staged_row_is_whole_copies(features: int, staged: bool) -> None:
    source = _source(features=features)
    assert "resident_state" in _rewrite(source, features=features)
    rewritten = _rewrite(source, features=features, pipelined=True)
    assert ("_cute_resident_copy_async" in rewritten) is staged
    assert ("resident_state" in rewritten) is staged


@pytest.mark.parametrize("pipelined", [False, True])
@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("group_rows", [1, 2])
def test_a_reloading_second_pass_computes_the_row_again(
    pipelined: bool, width: int, group_rows: int
) -> None:
    original = _source(rows=7, width=width)
    held, reloading = (
        _rewrite(
            original,
            width=width,
            group_rows=group_rows,
            pipelined=pipelined,
            reload=reload,
        )
        for reload in (False, True)
    )
    # The sums' second pass reads two values of each feature that the first
    # pass computed. A reloading pass keeps none of them in registers: it
    # computes them from the row again, which it loads a second time, or
    # reads in the stage, whose slot holds the row until the pass is done.
    values = r"resident_value_\d+ = cute\.make_rmem_tensor\("
    assert len(re.findall(values, held)) == 2
    assert not re.findall(values, reloading)
    depth = 2 if pipelined else 0
    _run_pipeline(held, 7, depth, group_rows)
    _run_pipeline(reloading, 7, depth, group_rows, row_loads=1 if pipelined else 2)


def test_a_value_computed_from_a_carry_stays_in_registers() -> None:
    # The second pass reads the carry of before the row. The carry holds the
    # next row's value by then, so the value cannot be computed again.
    source = _source().replace(
        "first = normalized * coefficient",
        "first = (normalized + old_carry) * coefficient",
    )
    assert "resident_state" in _rewrite(source)
    assert _rewrite(source, reload=True) == _rewrite(source)


@pytest.mark.parametrize("pipelined", [False, True])
def test_a_reloading_pass_computes_a_value_that_no_register_holds(
    pipelined: bool,
) -> None:
    # The holding pass keeps FP32 values: a boolean of the feature that the
    # second pass reads refuses the row. A reloading pass computes the
    # boolean again, so the row is rewritten, and computes what the loop does.
    source = (
        _source(rows=7)
        .replace(
            "normalized = centered * scale_value",
            "normalized = centered * scale_value\n        flag = column < limit",
        )
        .replace("if column < limit:", "if flag:")
    )
    assert "resident_state" not in _rewrite(source, pipelined=pipelined)
    reloading = _rewrite(source, pipelined=pipelined, reload=True)
    assert "resident_state" in reloading
    _run_pipeline(
        reloading, 7, 2 if pipelined else 0, 1, row_loads=1 if pipelined else 2
    )


def test_a_row_group_that_cannot_replay_a_value_keeps_its_registers() -> None:
    # Computing the centered row again reads the row's mean in the second
    # pass. A row group runs a row's own statements again for each of its
    # rows, which it proves for integers only: with an FP16 mean the reload
    # fails that proof, and the pass that holds its values stays.
    source = (
        _source()
        .replace(
            "mean_value = (mean.iterator + cutlass.Int32(row)).load()",
            "mean_value = cutlass.Float16(row)",
        )
        .replace(
            "centered = x_value - mean_value",
            "centered = x_value - cutlass.Float32(mean_value)",
        )
    )
    held = _rewrite(source, group_rows=2)
    assert "resident_state" in held
    assert _rewrite(source, group_rows=2, reload=True) == held
    # A group of one row runs the row's FP16 value again as well, which only
    # a larger group is limited from: there the pass reloads.
    assert "resident_value" in _rewrite(source)
    reloading = _rewrite(source, reload=True)
    assert "resident_state" in reloading
    assert "resident_value" not in reloading


def test_resident_requires_nonaliasing_outputs() -> None:
    assert "resident_state" not in _rewrite(_source(), disjoint=False)


def test_resident_declines_alias_rebinding() -> None:
    source = _source().replace("    carry =", "    out = x\n    carry =", 1)
    assert "resident_state" not in _rewrite(source)


def test_resident_declines_a_descending_lane_loop() -> None:
    # The schedule re-emits the feature lanes ascending, inside the row loop:
    # a reverse scan's descending lane loop would lose its order.
    ascending = f"for lane in range({_FEATURES}):"
    source = _source()
    assert ascending in source
    descending = f"for lane in range({_FEATURES - 1}, -1, -1):"
    assert "resident_state" in _rewrite(source)
    assert "resident_state" not in _rewrite(source.replace(ascending, descending))


def test_resident_handles_partial_row_groups() -> None:
    assert "resident_state" in _rewrite(_source(rows=3), group_rows=2)


def test_resident_pipeline_declines_when_shared_memory_exceeds_budget() -> None:
    assert "resident_state" not in _rewrite(
        _source(), pipelined=True, shared_memory_budget=1
    )


@pytest.mark.parametrize("threads", [32, 64, 128, 256])
@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_partial_vector_feature_layout_covers_every_element_once(
    threads: int, width: int
) -> None:
    layout = ResidentReductionLayout(0, 4096, threads, 4096 // threads, width, "column")
    expression = compile(feature_index_expression(layout, "lane"), "<layout>", "eval")
    elements = []
    for thread in range(threads):
        namespace = _namespace()
        cast("SimpleNamespace", namespace["cute"]).arch.thread_idx = (
            lambda thread=thread: (
                thread,
                0,
                0,
            )
        )
        for lane in range(layout.lane_extent):
            elements.append(int(eval(expression, namespace | {"lane": lane})))
    assert sorted(elements) == list(range(layout.feature_extent))


def test_resident_vector_copy_requires_base_alignment() -> None:
    result = _rewrite(_source(width=4), width=4, alignment=4)
    assert "resident_state" in result
    assert "_cute_resident_load_vector" not in result
    assert "_cute_resident_store_vector" not in result


def test_resident_vector_copy_does_not_hoist_conditional_load() -> None:
    source = _source(width=4).replace(
        "x_value = (x.iterator + cutlass.Int32(row) * 16 + cutlass.Int32(column)).load()",
        "x_value = (x.iterator + cutlass.Int32(row) * 16 + cutlass.Int32(column)).load() if column < limit else cutlass.Float32(0)",
    )
    result = _rewrite(source, width=4)
    assert "resident_state" in result
    assert "_cute_resident_load_vector(x," not in result
    assert "_cute_resident_load_vector(dy," in result
