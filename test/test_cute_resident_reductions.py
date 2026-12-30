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
    """Both programs' tensors and loads, on rows that differ in value and
    sign and whose features do not (``_lane_sum``)."""
    results = []
    for source in (original, rewritten):
        shape = (rows + group_rows, _FEATURES)
        row = np.arange(1, shape[0] + 1, dtype=np.float32)[:, None]
        tensors = dict(
            zip(
                _TENSORS,
                (
                    _Tensor(np.broadcast_to(row, shape).copy()),
                    _Tensor(np.broadcast_to((-1) ** row, shape).copy()),
                    _Tensor(np.full(_FEATURES, 2, dtype=np.float32)),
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
        # A load from what is no argument of the kernel.
        ("(weight.iterator", "(scratch.iterator"),
        ("w = (weight.iterator + cutlass.Int32(column)).load()", "w = weight[column]"),
        ("carry = cutlass.Float32(initial)", "carry = cutlass.Float64(initial)"),
        ("carry = old_carry + increment", "carry = old_carry + reduced_product"),
        # An update that reads nothing of its feature: hoisted out of the
        # feature loop, it would leave the carry its old value.
        ("carry = old_carry + increment", "carry = cutlass.Float32(row)"),
        # A carry that each row loads: loaded once ahead of the lanes, it
        # would be 0 for every row.
        (
            "    for row in range(cutlass.Int32(0), cutlass.Int32(3)):\n        old_carry = carry",
            "    prior = cutlass.Float32(0)\n    for row in range(cutlass.Int32(0), cutlass.Int32(3)):\n        old_carry = carry + prior\n        prior = (mean.iterator + cutlass.Int32(0)).load()",
        ),
        # A value that the rows of one lane leave for the next lane's prefix.
        (
            "    carry = cutlass.Float32(initial)\n",
            "    carry = cutlass.Float32(scale_value)\n",
        ),
        # A name that the row assigns twice, the second time from a load that
        # every row repeats: ahead of the lanes, the first one overwrites it.
        (
            "centered = x_value - mean_value",
            "centered = x_value - mean_value\n        mean_value = (mean.iterator + cutlass.Int32(0)).load()\n        centered_twice = centered * mean_value",
        ),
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
    ],
)
def test_unknown_effects_aliases_and_loop_carried_values_decline(
    before: str, after: str
) -> None:
    source = _source()
    assert before in source
    source = source.replace(before, after)
    rewritten = _rewrite(source)
    assert "resident_state" not in rewritten
    assert ast.dump(ast.parse(rewritten)) == ast.dump(ast.parse(source))


def _masked_source(features: int, lanes: int, rows: int, width: int) -> str:
    """Rows of ``features`` in ``lanes`` lanes: each stores its sum, and the
    lanes keep the sums over the rows."""
    layout = ResidentReductionLayout(0, features, 1, lanes, width, "column")
    offset = f"cutlass.Int32(row) * {features} + cutlass.Int32(column)"
    return f"""
for lane in range({lanes}):
    column = {feature_index_expression(layout, "lane")}
    mask = column < {features}
    carry = cutlass.Float32(0)
    for row in range(cutlass.Int32(0), cutlass.Int32({rows})):
        old_carry = carry
        value = (x.iterator + {offset}).load() if mask else cutlass.Float32(0)
        term = -value
        total = cutlass.Float32(_helion_lane_reduce(term, 'sum', cutlass.Float32(0), threads_in_group=1))
        carry = old_carry + term
        if mask:
            (out.iterator + {offset}).store(total)
    if mask:
        (partial.iterator + cutlass.Int32(column)).store(carry)
"""


@pytest.mark.parametrize(
    ("width", "mask"),
    [
        (1, "column < 13"),
        (4, "column < 13"),
        (8, "column < 13"),
        # The same condition, as another front end may write it.
        (4, "13 > column"),
        (4, "column + 3 <= 15"),
    ],
)
def test_the_lanes_past_a_row_are_left_out(width: int, mask: str) -> None:
    """13 features in 16 lanes. Helion masks what the last three add to a sum
    and what they store, so the rewrite needs no proof of the zeros: that a
    masked ``-value`` is one, or ``abs(value)``."""
    features, lanes, rows = 13, 16, 3
    source = _masked_source(features, lanes, rows, width)
    assert source.count("mask = column < 13\n") == 1
    source = source.replace("mask = column < 13\n", f"mask = {mask}\n")
    rewritten = _rewrite(source, width=width, features=features, lanes=lanes)
    assert "resident_state" in rewritten and "mask" not in rewritten
    x = np.arange(rows * features, dtype=np.float32).reshape(rows, features)
    tensors = {
        "x": _Tensor(x),
        "out": _Tensor(np.empty_like(x)),
        "partial": _Tensor(np.empty(features, dtype=np.float32)),
    }
    exec(compile(rewritten, "<masked lanes>", "exec"), _namespace() | tensors)
    np.testing.assert_array_equal(
        tensors["out"].values, np.broadcast_to(-x.sum(-1, keepdims=True), x.shape)
    )
    np.testing.assert_array_equal(tensors["partial"].values, -x.sum(0))
    assert tensors["x"].reads == x.size


@pytest.mark.parametrize(("width", "pitch"), [(4, 20), (8, 24)])
def test_a_row_of_the_stage_starts_where_a_vector_can(width: int, pitch: int) -> None:
    """A vector load at an offset that is no multiple of its width falls back to
    single elements: with vectors of 8, every second row of 20 would."""
    rewritten = _rewrite(
        _masked_source(20, 24, 3, width),
        width=width,
        features=20,
        lanes=24,
        pipelined=True,
    )
    load = f"_cute_resident_load_vector\\(resident_shared.*\\* {pitch}\\) \\+ .*, {width}\\)"
    assert re.search(load, rewritten)


@pytest.mark.parametrize(
    ("row", "packets", "copies"),
    [
        ("cutlass.Int32(row)", 0, 1),
        # No multiple of the row: the sweep's own packets, as without a stage.
        ("cutlass.Int32(row * row)", 1, 0),
        ("cutlass.Int32(row // 2)", 1, 0),
    ],
)
def test_a_row_that_the_stage_leaves_out_is_loaded_in_packets(
    row: str, packets: int, copies: int
) -> None:
    source = _source(rows=8, width=4)
    load = "(x.iterator + cutlass.Int32(row) * 16"
    assert source.count(load) == 1
    rewritten = _rewrite(
        source.replace(load, f"(x.iterator + {row} * 16"),
        width=4,
        pipelined=True,
        tensor_extents=dict.fromkeys(_TENSORS, 64 * 16),
    )
    assert "_cute_resident_copy_async(dy," in rewritten
    assert (rewritten.count("_cute_resident_load_vector(x,") > 0) is (packets > 0)
    assert (len(re.findall(r"_cute_resident_copy_\w+\(x,", rewritten)) > 0) is (
        copies > 0
    )


def test_a_mask_keeps_its_value_outside_of_tests() -> None:
    """``~keep`` flips a Boolean of the DSL.  ``~True`` is Python's -2."""
    source = _masked_source(13, 16, 3, 4)
    source = source.replace("    mask = ", "    keep = column >= 0\n    mask = ")
    term = "term = -value + cutlass.Float32(cutlass.Int32(~keep))"
    source = source.replace("term = -value", term)
    for value, kept in (
        ("keep", "~keep"),
        ("(keep and True)", "~keep"),
        ("(True and True)", "~True"),
        ("(keep and False)", "~(keep and False)"),
    ):
        rewritten = _rewrite(
            source.replace("~keep", f"~{value}"), width=4, features=13, lanes=16
        )
        assert "resident_state" in rewritten
        assert rewritten.count("~") == rewritten.count(kept) > 0


@pytest.mark.parametrize(
    ("bound", "folds"), [("(1 << 63) - 1", True), ("(1 << 64) - 1", False)]
)
def test_a_mask_with_a_bound_past_int64_stays(bound: str, folds: bool) -> None:
    """The DSL has the bound in an Int64, where ``2**64 - 1`` is -1: no column is
    below it, though Python says that each one is."""
    source = _masked_source(13, 16, 3, 4)
    source = source.replace("        if mask:\n", "        if mask and keep:\n", 1)
    source = source.replace("    mask = ", f"    keep = column < {bound}\n    mask = ")
    rewritten = _rewrite(source, width=4, features=13, lanes=16)
    assert "resident_state" in rewritten
    assert ("if keep:" in rewritten) is not folds


def test_two_stores_behind_a_loop_without_a_row_are_proven_apart() -> None:
    """They run where the loop does not."""
    source = _source(rows=0, width=4)
    store = "    (partial.iterator + cutlass.Int32(column)).store(carry)\n"
    assert source.count(store) == 1 and "resident_state" in _rewrite(source, width=4)
    other = store.replace("column)", "column) + 1").replace("carry", "initial")
    rewritten = _rewrite(source + other, width=4)
    assert ast.dump(ast.parse(rewritten)) == ast.dump(ast.parse(source + other))


def test_a_masked_row_keeps_its_order_and_its_other_masks() -> None:
    """The lanes past the row are left out of a loop that counts them up, and a
    mask is true for the others unless the row gives it another value: here
    only the first row stores."""
    source = _masked_source(13, 16, 3, 4)
    kept = source.replace("        if mask:\n", "        if mask and keep:\n", 1)
    changed = kept.replace("    mask = ", "    keep = column < 13\n    mask = ")
    changed = changed.replace(".store(total)", ".store(total)\n        keep = row < 0")
    for other in (
        changed,
        # The mask that the lane before this one left.
        f"keep = False\n{kept}    keep = column < 13\n",
        # Not a mask in the rows, which count with this name.
        source.replace("    mask = ", "    row = column < 13\n    mask = "),
        source.replace("in range(16)", "in range(15, -1, -1)"),
        source.replace("in range(16)", "in range(32)"),
        # Code behind the loop reads the mask of its last lane.
        f"{source}after = mask\n",
    ):
        assert other != source
        rewritten = _rewrite(other, width=4, features=13, lanes=16)
        assert ast.dump(ast.parse(rewritten)) == ast.dump(ast.parse(other))


@pytest.mark.parametrize(
    "call",
    [
        "_cute_numeric_extremum({0}, {0}, minimum=False)",
        "_cute_gelu_erf_exact_f32x2({0})",
    ],
)
def test_a_row_computes_with_the_pure_helpers_and_stores_their_values(
    call: str,
) -> None:
    source = _source()
    named = source.replace("result = ", "plain = ").replace(
        "        if column < limit:",
        f"        result = {call.format('plain')}\n        if column < limit:",
    )
    assert "resident_state" in _rewrite(named)
    for value in ("result", "carry"):
        store = f".store({call.format(value)})"
        direct = source.replace(f".store({value})", store)
        assert direct != source
        rewritten = _rewrite(direct)
        assert "resident_state" in rewritten and rewritten.count(store) == 1


@pytest.mark.parametrize("reader", ["cutlass.Float32(initial)", "gradient * w"])
def test_a_value_of_the_lane_before_declines(reader: str) -> None:
    """The schedule runs what is ahead of the rows for all lanes, then the rows
    and then the rest: ``last`` would have its first value for every lane."""
    source = _source().replace(reader, "cutlass.Float32(last)")
    source = f"last = cutlass.Float32(initial)\n{source}    last = carry\n"
    rewritten = _rewrite(source)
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
    # A row group stores its rows with no barrier between them.
    literal = f"cutlass.Int32(row) * {features} + cutlass.Int32(column)).store"
    source = _source(features=features)
    assert literal in source
    source = source.replace(
        literal,
        "cutlass.Int32(row) * cutlass.Int32(out.layout.stride[0])"
        " + cutlass.Int32(column)).store",
    )
    strides = {("out", 0): stride}
    rewritten = _rewrite(
        source, features=features, group_rows=2, tensor_strides=strides
    )
    assert ("resident_state" in rewritten) is resident
    # The threads pass the row's sums between two groups of one row, whose
    # stores may overlap.
    assert "resident_state" in _rewrite(
        source, features=features, tensor_strides=strides
    )


def _dependent_source(*, rows: int = 3) -> str:
    """``_source`` with a third sum, of what the second one centers."""
    third = """
        shifted = weighted - average
        reduced_shifted = cutlass.Float32(_helion_lane_reduce(shifted + normalized, 'sum', cutlass.Float32(0), threads_in_group=1))
"""
    return (
        _source(rows=rows)
        .replace(
            "        first = normalized * coefficient\n",
            third.replace("shifted + normalized", "moved").replace(
                "        reduced_shifted",
                "        moved = shifted + normalized\n        reduced_shifted",
            )
            + "        first = normalized * coefficient\n",
        )
        .replace(
            "both = first + average",
            "both = first + average\n        last = both + reduced_shifted",
        )
        .replace("weighted - both", "weighted - last")
    )


# The condition reads the sum itself, or a value computed from it, which a
# register holds.
@pytest.mark.parametrize("operand", ["reduced_gradient", "average"])
@pytest.mark.parametrize(
    ("group_rows", "pipelined"), [(1, False), (2, True), (4, True)]
)
def test_a_later_sweep_reads_its_own_row(
    group_rows: int, pipelined: bool, operand: str
) -> None:
    """A condition on a row's first sum, which the sweep behind the second
    one reads: no register holds a boolean, so that sweep computes it again,
    from the sum of its own row (whose signs alternate) and not of the row
    that the sweep before it ended with."""
    source = _dependent_source(rows=5).replace(
        "        first = normalized * coefficient\n",
        f"        positive = {operand} > 0.0\n        first = normalized * coefficient\n",
    )
    source = source.replace(
        "result = centered_gradient * scale_value",
        "result = centered_gradient * scale_value if positive else reduced_shifted",
    )
    rewritten = _rewrite(source, group_rows=group_rows, pipelined=pipelined)
    assert "resident_state" in rewritten
    assert rewritten.count("_cute_resident_sums_disjoint") == 2
    _assert_grouped_rows_match(source, rewritten, 5, group_rows)


def test_a_block_load_stays_behind_the_names_it_reads() -> None:
    """A load that every row repeats runs once, ahead of the rows: not one
    whose offset the lane loop assigns."""
    load = "mean_value = (mean.iterator + cutlass.Int32(row)).load()"
    source = _source().replace(load, "mean_value = (mean.iterator + first_row).load()")
    source = source.replace(
        "    carry = cutlass.Float32(initial)\n",
        "    carry = cutlass.Float32(initial)\n    first_row = cutlass.Int32(0)\n",
    )
    rewritten = _rewrite(source)
    assert "resident_state" in rewritten
    assert rewritten.index("first_row =") < rewritten.index("mean.iterator + first_row")
    fixed = _source().replace(load, "mean_value = (mean.iterator + 0).load()")
    rewritten = _rewrite(fixed)
    assert rewritten.index("mean.iterator") < rewritten.index("for resident_row_group")


@pytest.mark.parametrize("pipelined", [False, True])
def test_a_loop_without_rows_loads_nothing(pipelined: bool) -> None:
    """The weight, loaded in the row loop: a loop of no rows reads no element of
    an empty tensor."""
    load = "    w = (weight.iterator + cutlass.Int32(column)).load()\n"
    rows = "range(cutlass.Int32(0), cutlass.Int32(3))"
    source = _source().replace(load, "")
    source = source.replace(
        "        old_carry = carry\n", f"        old_carry = carry\n    {load}"
    )
    hoisted = _rewrite(source, pipelined=pipelined)
    assert (
        hoisted.index("weight.iterator")
        < re.search(r"for resident_row_group\w* in", hoisted).start()
    )
    for bounds, row_limit, counted in (
        ("cutlass.Int32(0), cutlass.Int32(row_limit)", 0, False),
        ("cutlass.Int32(0), cutlass.Int32(0)", 0, True),
        # One row, unless its end wraps: here it does, to -2**31.
        (
            "cutlass.Int32(row_limit), cutlass.Int32(cutlass.Int32(row_limit) + cutlass.Int32(1))",
            2**31 - 1,
            True,
        ),
        # The start wraps to 2**31 - 1.
        (
            "cutlass.Int32(cutlass.Int32(-2147483648) - cutlass.Int32(1)), cutlass.Int32(-2147483648)",
            0,
            True,
        ),
    ):
        rewritten = _rewrite(
            source.replace(rows, f"range({bounds})"), pipelined=pipelined
        )
        assert ("resident_state" in rewritten) is counted
        namespace = _namespace() | {
            name: _Tensor(np.empty(0, dtype=np.float32)) for name in _TENSORS
        }
        namespace |= {"initial": 0.0, "limit": 0, "row_limit": np.int32(row_limit)}
        namespace["partial"] = _Tensor(np.empty(_FEATURES, dtype=np.float32))
        with np.errstate(over="ignore"):
            exec(compile(rewritten, "<no rows>", "exec"), namespace)


@pytest.mark.parametrize("group_rows", [1, 2])
def test_rows_between_casts_of_a_float_are_not_counted(group_rows: int) -> None:
    """A cast cuts the fraction off: for -0.5 the loop has one row less than
    the bounds seem to say, a row that the last group would read and store, or
    it takes every other row."""
    start, half = "cutlass.Int32(0)", "cutlass.Int32(half)"
    for rows in (
        f"{start}, cutlass.Int32(cutlass.Int32(half + {group_rows}) - {half})",
        f"{start}, cutlass.Int32(3), cutlass.Int32(2) + {half} - cutlass.Int32(half + 1)",
    ):
        source = _source().replace(f"{start}, cutlass.Int32(3)", rows)
        assert "resident_state" not in _rewrite(source, group_rows=group_rows)
    # The type of the step is that of the row too.
    for step, counted in (
        ("1", True),
        ("cutlass.Int32(1)", True),
        ("cutlass.Int64(1)", False),
    ):
        source = _source().replace("cutlass.Int32(3))", f"cutlass.Int32(3), {step})")
        rewritten = _rewrite(source, group_rows=group_rows)
        assert ("resident_state" in rewritten) is counted


@pytest.mark.parametrize("group_rows", [1, 2])
@pytest.mark.parametrize("value", ["2147483647", "2147483648", "0x9E3779B9"])
def test_a_later_sweep_computes_an_integer_again(value: str, group_rows: int) -> None:
    """The sweep behind the row's sums computes ``coefficient`` from ``divisor``
    again: with two rows in a group no register holds a row's integer, whatever
    type the DSL gives it."""
    source = _source().replace(
        "        old_carry = carry\n",
        f"        divisor = {value}\n        old_carry = carry\n",
    )
    source = source.replace(
        "coefficient = reduced_product / 16",
        "coefficient = reduced_product / cutlass.Float32(divisor)",
    )
    assert source.count("divisor") == 2
    assert "resident_state" in _rewrite(source, group_rows=group_rows)


@pytest.mark.parametrize("pipelined", [False, True])
@pytest.mark.parametrize("group_rows", [1, 2])
@pytest.mark.parametrize("rows", [0, 1, 3])
def test_a_tile_loads_what_its_rows_share_only_if_it_has_a_row(
    rows: int, group_rows: int, pipelined: bool
) -> None:
    """The last tile of a grid may have fewer rows than the others, or none. Its
    weight and the mean that its rows share are loaded once, and not without a
    row: ``weight[group[tile], :]`` may have no element to load then.  No row, one
    and three are a loop that never runs, a group that is not full, and whole
    groups. Two rows a group add the guard of a group's rows, and a stage the
    copies ahead of the first row: each has a test of its own for a missing row."""
    load = "    w = (weight.iterator + cutlass.Int32(column)).load()\n"
    source = _source(bounded=True).replace(load, "")
    source = source.replace(
        "        old_carry = carry\n", f"        old_carry = carry\n    {load}"
    )
    source = source.replace(
        "(mean.iterator + cutlass.Int32(row)).load()", "(mean.iterator + 0).load()"
    )
    rewritten = _rewrite(source, group_rows=group_rows, pipelined=pipelined)
    ahead, loop = rewritten.split("for resident_row_group", 1)
    for tensor in ("weight", "mean"):
        assert f"{tensor}.iterator" in ahead and f"{tensor}.iterator" not in loop
    results = []
    for program in (source, rewritten):
        tensors = {
            name: _Tensor(np.full((rows, _FEATURES), value, dtype=np.float32))
            for name, value in zip(_TENSORS, (3, -2, 5, 1, 1, 17, 19), strict=True)
        }
        tensors["weight"] = _Tensor(np.full(_FEATURES, 5, dtype=np.float32))
        tensors["partial"] = _Tensor(np.full(_FEATURES, 19, dtype=np.float32))
        namespace = _namespace() | tensors | {"_helion_lane_reduce": _lane_sum}
        namespace |= {"initial": -0.0, "limit": _FEATURES, "row_limit": rows}
        exec(compile(program, "<clipped tile>", "exec"), namespace)
        results.append(tensors)
    for name in ("out", "partial"):
        np.testing.assert_array_equal(*(result[name].values for result in results))
    assert results[1]["weight"].reads == (_FEATURES if rows else 0)
    assert results[1]["mean"].reads == (1 if rows else 0)


def test_a_carry_is_not_packed_as_the_product_that_updates_it() -> None:
    """The last sweep multiplies ``carry`` by the row's sum and stores it. It
    also reads the carry back, so its body assigns that name twice."""
    source = _source(width=4)
    head, tail = source.split("        if column < limit:\n")
    stored = tail.replace(".store(result)", ".store(carry)", 1)
    source = (
        head.replace("        carry = old_carry + increment\n", "")
        + "        carry = old_carry * reduced_gradient\n"
        + stored.replace("            (out", "        (out", 1)
    )
    assert "resident_state" in _rewrite(source, width=4)
    assert "resident_state" not in _rewrite(source, width=4, pack_output=True)


def test_a_fragment_holds_what_the_dsl_promotes_to() -> None:
    """A Python number is an Int32 or a Float32 for the DSL, and its sum with a
    Float16 is a Float32, which a Float16 fragment refuses to hold. An integer
    that is no Int32 is an Int64, and that sum a Float64: the sweep that reads
    it computes it again."""
    source = _source().replace(
        "first = normalized * coefficient",
        "first = cutlass.Float32(half) * coefficient",
    )
    for half, dtype in (
        ("cutlass.Float16(x_value)", "Float16"),
        ("cutlass.Float16(x_value) + 1.0", "Float32"),
        ("cutlass.Float16(x_value) + -2147483648", "Float32"),
        ("(2147483646 + 1) * cutlass.Float16(x_value)", "Float32"),
        ("cutlass.Float16(x_value) + (2147483647 + 1)", None),
        ("cutlass.Float16(x_value) + abs(-2147483648)", None),
        ("cutlass.Float16(x_value) + (7 // 2)", "Float32"),
        ("cutlass.Float16(x_value) + abs(-2147483648 if True else 0)", None),
        ("cutlass.Float16(x_value) + -(-2147483648 if True else 0)", None),
        ("(column + 1) / 2", "Float32"),
    ):
        rewritten = _rewrite(
            source.replace(
                "        centered =", f"        half = {half}\n        centered ="
            )
        )
        assert "resident_state" in rewritten
        held = re.search(r"(resident_value\w*)\[.*\] = half\n", rewritten)
        assert (held is None) is (dtype is None)
        if held is not None:
            fragment = f"{held[1]} = cute.make_rmem_tensor(16, cutlass.{dtype})"
            assert fragment in rewritten


def test_a_sum_adds_an_integer_that_python_computes() -> None:
    """The DSL adds 4 to a Float32 as an Int32, and 2**40 as an Int64, which
    makes the sum a Float64."""
    for integer, staged in (
        ("(8 // 2)", True),
        ("(1 << 2)", True),
        ("(8 >> 64)", True),
        ("(2 ** -1)", True),
        ("((1 << 40) ** -1)", True),
        ("(1 << 40) * 0.5", True),
        ("step * 2", True),
        ("(1 << 40)", False),
        ("step * 2**39", False),
        ("2**2**20", False),
    ):
        source = _source().replace("weighted * normalized", f"weighted + {integer}")
        source = source.replace(
            "        weighted =", "        step = 2\n        weighted ="
        )
        assert ("resident_state" in _rewrite(source)) is staged


def test_a_copy_of_a_carry_reads_it_ahead_of_its_update() -> None:
    """The row's second sweep reads the partials of before the row, which the
    first one updates: the copy stays in the first sweep and its register."""
    source = (
        _source()
        .replace("carry = old_carry + increment", "carry = carry + increment")
        .replace(
            "first = normalized * coefficient",
            "first = (normalized + old_carry) * coefficient",
        )
    )
    for pipelined in (False, True):
        rewritten = _rewrite(source, pipelined=pipelined, group_rows=2)
        assert "resident_state" in rewritten
        _assert_grouped_rows_match(source, rewritten, 3, 2)


def test_a_later_row_overwrites_an_earlier_one() -> None:
    """Rows at a stride of half a row: each stores over the second half of
    the row before it."""
    apart = _source()
    overlapping = apart.replace(
        "cutlass.Int32(row) * 16 + cutlass.Int32(column)).store",
        "cutlass.Int32(row) * 8 + cutlass.Int32(column)).store",
    )
    assert "resident_state" not in _rewrite(overlapping, group_rows=2)
    rng = np.random.default_rng(17)
    inputs = [
        rng.normal(size=shape).astype(np.float32)
        for shape in ((3, 16), (3, 16), 16, 3, 3)
    ]
    for pipelined in (False, True):
        stored = []
        for source in (apart, overlapping):
            rewritten = _rewrite(source, pipelined=pipelined)
            assert "resident_state" in rewritten
            out = np.zeros((3, 16), dtype=np.float32)
            values = [*inputs, out, np.zeros(16, dtype=np.float32)]
            namespace = _namespace() | dict(
                zip(_TENSORS, map(_Tensor, values), strict=True)
            )
            exec(rewritten, namespace | {"initial": 0.0, "limit": 16, "row_limit": 3})
            stored.append(out.ravel())
        rows, overlapped = stored[0].reshape(3, 16), np.zeros(48, dtype=np.float32)
        for row in range(3):
            overlapped[8 * row : 8 * row + 16] = rows[row]
        np.testing.assert_array_equal(stored[1], overlapped)


@pytest.mark.parametrize(
    ("features", "width"),
    [
        # Whole 16-byte copies of fp32 rows.
        (24, 4),
        (16, 4),
        # The widest copies that divide a row that 16-byte ones do not.
        (2, 2),
        (6, 2),
        # A row shorter than one copy moves whole.
        (3, 3),
    ],
)
def test_a_staged_row_is_whole_copies(features: int, width: int) -> None:
    source = _source(features=features)
    assert "resident_state" in _rewrite(source, features=features)
    rewritten = _rewrite(
        source, features=features, pipelined=True, row_values="register"
    )
    assert set(re.findall(r"_cute_resident_copy_async\(.*, (\d+)\)", rewritten)) == {
        str(width)
    }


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
    # Registers hold floating-point values. A boolean of the feature that
    # the second pass reads is computed again there, whether or not the pass
    # reloads the values that registers hold.
    source = (
        _source(rows=7)
        .replace(
            "normalized = centered * scale_value",
            "normalized = centered * scale_value\n        flag = column < limit",
        )
        .replace("if column < limit:", "if flag:")
    )
    for reload in (False, True):
        rewritten = _rewrite(source, pipelined=pipelined, reload=reload)
        assert "resident_state" in rewritten
        assert rewritten.count("flag = ") == 2
        _run_pipeline(
            rewritten,
            7,
            2 if pipelined else 0,
            1,
            row_loads=2 if reload and not pipelined else 1,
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
