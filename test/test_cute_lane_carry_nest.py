"""A trace-time vector lane loop that carries values through a serial loop.

A mix-order reduction (a LayerNorm backward) reduces every row of a split
over its columns and accumulates per-column partials over the split's rows.
With one vector per thread the column lanes are a trace-time loop around the
serial row loop, which the lane/serial interchange lowers as two nests when
it can: one for the partials, one for the row reductions, each walking the
rows.  Where it declines (a vector row's packets), the lanes carry their
partials through the serial loop in one nest instead
(``_lane_carry_nest``): each row's packets are loaded once, its partials
are updated beside the loads, its reductions combine across the threads and
its consumers follow.

A tile of the row loop on one thread is a lane loop of rows inside the
serial loop, which holds the vector row's reductions: it runs as a serial
loop of rows (``lane_loops/tile_trips.py``), the lanes carrying their
partials through the trips and the tile's sums through its rows, and
``cute_lane_unroll`` issues the loads of a trip's rows first.

The first half runs hand-built lane programs through the interchange and the
split and executes them on CPU buffers; the second renders mix-order kernels
on CPU; the ``cuda`` tests run them against eager.
"""

from __future__ import annotations

import ast
from contextlib import ExitStack
from contextlib import contextmanager
import functools
import inspect
from itertools import combinations
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import as_strided as place

import helion
from helion import exc
from helion._compiler import tile_strategy
from helion._compiler.cute import target_facts
from helion._compiler.cute.autotune import search_surface
from helion._compiler.cute.autotune.heuristics import cute as cute_seeds
from helion._compiler.cute.autotune.heuristics import cute_lane_carry_rows
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteDelinearizedRowReductionHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import CuteResidentMultiRowHeuristic
from helion._compiler.cute.autotune.heuristics.cute import CuteResidentRowHeuristic
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteResidentRowWideClusterHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import CuteTileVecHeuristic
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTileVecWarpPerRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTileVecWarpReduceHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute import _row_lanes_hold_tile
from helion._compiler.cute.autotune.heuristics.cute_bounded_loop_cache import (
    CuteBoundedLoopCacheHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_lane_carry_rows import (
    CuteLaneCarryOneWaveHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_lane_carry_rows import (
    CuteLaneCarryRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_resident_sequence import (
    CuteResidentSequenceHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_row_folds import (
    same_rows_in_any_tile,
)
from helion._compiler.cute.autotune.search_surface import cute_lane_carry_row
from helion._compiler.cute.interchanged_store_dce import _reordered_instances_never_meet
from helion._compiler.cute.interchanged_store_dce import _serial_mixed_radix_never_meets
from helion._compiler.cute.interchanged_store_dce import (
    serial_loop_outside_lanes_keeps_memory,
)
from helion._compiler.cute.interchanged_store_dce import update_proven_int32_names
from helion._compiler.cute.lane_loops import split
from helion._compiler.cute.lane_loops import tile_trips
from helion._compiler.cute.lane_loops.markers import HELION_LANE_CARRY_ATTR
from helion._compiler.cute.reduction_coordinates import captured_reduction_coordinates
from helion._compiler.cute.reduction_lanes import sequence_tile_holds_warp_lanes
from helion._compiler.cute.target_facts import widest_packet_bytes
from helion._compiler.cute.tile_bounds import SerialRangeFacts
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_lane_programs import run_lane_program
from helion._testing.new_axis_kernels import mask_row_counts_new_axis
from helion._testing.placed_rows import placed_rows
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion._compiler.autotuner_heuristics.registry import AutotunerHeuristic
    from helion._testing.cute_lane_programs import Buffer
    from helion._testing.cute_lane_programs import Pointer
    from helion.autotuner.block_id_sequence import BlockIdSequence
    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["cute"]),
    pytest.mark.usefixtures("seeds_by_structure"),
]

_TENSORS = ("source", "weight", "scales", "output", "column", "dots", "marks")
_PAIRS = {frozenset(pair) for pair in combinations(_TENSORS, 2)}
_ROWS = 3
_VEC = 4
_LOAD = "_helion_persistent_branch_vec_load"
_STORE = "_helion_persistent_branch_vec_store"

# One thread's vector row of ``_VEC`` columns around the serial row loop:
# each row is centered on its sum over the columns and scaled, and the
# columns accumulate the loaded values (``total``, updated under the name
# its pending rename merges into it, as a device loop's carry is) and the
# weighted ones (``dot``).
_PROGRAM = f"""
for lane in cutlass.range_constexpr({_VEC}):
    col = base + lane
    total = 0.0
    dot = 0.0
    for row in range({_ROWS}):
        index = row * {_VEC} + col
        total_copy = total
        value = {_LOAD}(1, {_VEC}, 'cutlass.Float32', '', source.iterator + index, (source.iterator + index).load())
        w = {_LOAD}(1, {_VEC}, 'cutlass.Float32', '', weight.iterator + col, (weight.iterator + col).load())
        product = value * w
        reduced = _helion_lane_reduce(product, 'sum', 0.0, threads_in_group=1)
        scale = (scales.iterator + row).load()
        result = scale * (product - reduced)
        {_STORE}(1, {_VEC}, 'cutlass.Float32', output.iterator + index, result, None)
        v_1 = total_copy + value
        dot = dot + product
    {_STORE}(1, {_VEC}, 'cutlass.Float32', column.iterator + col, total, None)
    {_STORE}(1, {_VEC}, 'cutlass.Float32', dots.iterator + col, dot, None)
"""
_RENAMES = {"v_1": "total"}
_SUFFIX = "its lanes cannot carry their values through the serial loop"


def _lane_loop(source: str) -> ast.For:
    loop = ast.parse(source).body[0]
    assert isinstance(loop, ast.For)
    setattr(loop, tile_strategy.HELION_LANE_LOOP_VAR_ATTR, "lane")
    return loop


def _namer() -> Callable[[str], str]:
    taken: list[str] = []

    def new_var(name: str) -> str:
        taken.append(name)
        return f"{name}_{len(taken)}"

    return new_var


def _interchange(
    source: str = _PROGRAM, pairs: set[frozenset[str]] | None = None
) -> list[ast.AST]:
    return split.interchange_lane_outside_serial_reductions(
        [_lane_loop(source)],
        proven_disjoint_tensor_pairs=_PAIRS if pairs is None else pairs,
        protected_names={"total", "v_1"},
        rename_groups=_RENAMES,
        new_var=_namer(),
    )


def _lane_loops(node: ast.AST) -> list[ast.For]:
    return [
        child
        for child in ast.walk(node)
        if isinstance(child, ast.For)
        and getattr(child, tile_strategy.HELION_LANE_LOOP_VAR_ATTR, None) == "lane"
    ]


def _serial_loop(body: list[ast.AST]) -> ast.For:
    (serial,) = (
        statement
        for statement in body
        if isinstance(statement, ast.For) and ast.unparse(statement.target) == "row"
    )
    return serial


def _arrays(rows: int = _ROWS) -> dict[str, np.ndarray]:
    # Dyadic values: every sum below is exact in any order.
    return {
        "source": np.arange(rows * _VEC, dtype=np.float64) + 0.5,
        "weight": 2.0 ** np.arange(_VEC),
        "scales": np.arange(rows, dtype=np.float64) + 1.0,
        "output": np.full(rows * _VEC, -99.0),
        "column": np.full(_VEC, -99.0),
        "dots": np.full(_VEC, -99.0),
        "marks": np.full(rows, -99.0),
    }


def _execute(
    body: list[ast.AST],
    renames: dict[str, str] = _RENAMES,
    rows: int = _ROWS,
    **constants: int,
) -> dict[str, Buffer]:
    """Lower ``body``'s lane reductions, apply the pending renames and run
    it as one thread on CPU buffers of ``rows`` rows, ``constants`` bound."""

    def store(
        block: int, width: int, dtype: str, pointer: Pointer, value: float, mask: Any
    ) -> None:
        if mask is None or mask:
            pointer.store(value)

    return run_lane_program(
        body,
        _arrays(rows),
        {
            **constants,
            "base": 0,
            "cutlass": SimpleNamespace(Float32=float, Int32=int, range_constexpr=range),
            _LOAD: lambda block, width, dtype, eviction, pointer, value: value,
            _STORE: store,
        },
        uniform_names={*_TENSORS, "base"},
        proven_disjoint_tensor_pairs=_PAIRS,
        renames=renames,
        filename="<lane carry nest>",
    )


def test_the_lanes_carry_their_partials_through_one_nest() -> None:
    loop = _lane_loop(_PROGRAM)
    statements = [*loop.body[:3], *cast("ast.For", loop.body[3]).body, *loop.body[4:]]
    body = split.interchange_lane_outside_serial_reductions(
        [loop],
        proven_disjoint_tensor_pairs=_PAIRS,
        protected_names={"total", "v_1"},
        rename_groups=_RENAMES,
        new_var=_namer(),
    )
    serial = _serial_loop(body)
    # The partials' initial values, the rows, the partials' stores.
    assert [len(_lane_loops(statement)) for statement in body if _lane_loops(statement)]
    assert len(_lane_loops(ast.Module(body=body, type_ignores=[]))) == 3
    (inner,) = _lane_loops(serial)
    # The serial body's statements are the nest's own, once each: the scale,
    # which no lane has a value of its own of, ahead of the lanes.
    placed = [
        position
        for statement in statements
        for position, holder in enumerate((serial.body, inner.body))
        if any(statement is other for other in holder)
    ]
    assert placed == [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1], ast.unparse(serial)
    handbacks = [
        ast.unparse(statement)
        for statement in inner.body
        if getattr(statement, HELION_LANE_CARRY_ATTR, False)
    ]
    # ``total`` is handed back under the name its update assigns.
    assert handbacks == [
        "dot_lane_next_11.append(dot)",
        "total_lane_next_12.append(v_1)",
    ]
    assert inner.body[-2:] == [
        statement
        for statement in inner.body
        if getattr(statement, HELION_LANE_CARRY_ATTR, False)
    ]


def test_the_split_updates_the_partials_beside_the_loads() -> None:
    """The hand-backs and the partials' updates run in the accumulate pass,
    ahead of the reduction they do not read; the consume pass keeps the
    store and what it reads."""
    body = split.split_lane_loop_reductions(
        _interchange(),
        uniform_names={*_TENSORS, "base"},
        proven_disjoint_tensor_pairs=_PAIRS,
        rename_groups=_RENAMES,
    )
    accumulate, consume = _lane_loops(_serial_loop(body))
    first, second = ast.unparse(accumulate), ast.unparse(consume)
    assert "dot_lane_next_11.append(dot)" in first, first
    assert "total_lane_next_12.append(v_1)" in first, first
    assert "v_1 = total_copy + value" in first, first
    assert "reduced_lane_acc = reduced_lane_acc + product" in first, first
    assert "append" not in second and "total" not in second, second
    assert f"{_STORE}(1, {_VEC}, 'cutlass.Float32', output.iterator" in second, second


def test_a_producer_both_passes_need_is_copied_for_the_consume_pass() -> None:
    """``scaled`` feeds the partial, so it runs in the accumulate pass, and
    the row's store, so the consume pass runs it as well, but not the
    reduction's input: each pass holds a statement of its own, as it does
    for the producers of the reduction's input (later passes key facts by
    the statement and rewrite it in place)."""
    source = (
        _mutated(
            "        product = value * w\n",
            "        product = value * w\n"
            f"        scaled = {_LOAD}(1, {_VEC}, 'cutlass.Float32', '', "
            "weight.iterator + col, (weight.iterator + col).load())\n",
        )
        .replace("scale * (product - reduced)", "scale * (product - reduced) * scaled")
        .replace("dot = dot + product", "dot = dot + product * scaled")
    )
    body = split.split_lane_loop_reductions(
        _interchange(source),
        uniform_names={*_TENSORS, "base"},
        proven_disjoint_tensor_pairs=_PAIRS,
        rename_groups=_RENAMES,
    )
    accumulate, consume = _lane_loops(_serial_loop(body))
    for loop in (accumulate, consume):
        assert f"scaled = {_LOAD}(" in ast.unparse(loop), ast.unparse(loop)
    shared = [
        ast.unparse(statement)
        for statement in accumulate.body
        if any(statement is other for other in consume.body)
    ]
    assert not shared, shared


def test_a_hand_back_that_reads_the_reduction_runs_in_the_consume_pass() -> None:
    """A hand-back whose value is computed from the reduction cannot run in the
    accumulate pass ahead of finalization, so it stays in the consume pass as a
    per-lane append to the thread-private carry list without an owner guard."""
    body = _interchange()
    (inner,) = _lane_loops(_serial_loop(body))
    (update,) = (
        statement
        for statement in inner.body
        if ast.unparse(statement) == "dot = dot + product"
    )
    cast("ast.Assign", update).value = ast.parse("dot + reduced", mode="eval").body
    lowered = split.split_lane_loop_reductions(
        body,
        uniform_names={*_TENSORS, "base"},
        proven_disjoint_tensor_pairs=_PAIRS,
        rename_groups=_RENAMES,
    )
    accumulate, consume = _lane_loops(_serial_loop(lowered))
    assert not any(".append(dot)" in ast.unparse(s) for s in accumulate.body)
    assert any(".append(dot)" in ast.unparse(s) for s in consume.body)
    # Also execute the lowered single nest on CPU buffers and verify values.
    buffers = _execute(lowered)
    arrays = _arrays()
    source = arrays["source"].reshape(_ROWS, _VEC)
    product = source * arrays["weight"]
    reduced = product.sum(-1, keepdims=True)
    expected_out = arrays["scales"][:, None] * (product - reduced)
    np.testing.assert_allclose(
        buffers["output"].values.reshape(_ROWS, _VEC), expected_out
    )
    np.testing.assert_allclose(
        buffers["dots"].values,
        np.broadcast_to(reduced, (_ROWS, _VEC)).sum(0),
    )


@pytest.mark.parametrize(
    ("anchor", "rebinding"),
    [
        # The reduction's input, doubled for the partial behind the marker.
        ("dot = dot + product", "product = product * 2.0"),
        # The partial itself is what the row reduces, ahead of its update.
        ("dot = dot + product", None),
    ],
    ids=["rebound-input", "reduced-carry"],
)
def test_a_carry_that_rebinds_a_reductions_input_is_no_accumulate_statement(
    anchor: str, rebinding: str | None
) -> None:
    """The accumulate pass adds each lane's input to its reduction behind
    its other statements.  A producer of a carried value that binds the
    input again behind the marker would change what is reduced (the row
    came out centered on the doubled products' sum), so the hand-backs stay
    among the consumers, where a statement that is no store is refused.
    (``_lane_carry_nest`` declines such a nest; here its nest is given one
    after the fact.)"""
    body = _interchange()
    (inner,) = _lane_loops(_serial_loop(body))
    if rebinding is None:
        (marker,) = (
            statement
            for statement in inner.body
            if ast.unparse(statement).startswith("reduced = _helion_lane_reduce(")
        )
        call = cast("ast.Call", cast("ast.Assign", marker).value)
        call.args[0] = ast.Name(id="dot", ctx=ast.Load())
    else:
        (position,) = (
            index
            for index, statement in enumerate(inner.body)
            if ast.unparse(statement) == anchor
        )
        inner.body.insert(position, ast.parse(rebinding).body[0])
    with pytest.raises(exc.BackendUnsupported, match="standalone call has side"):
        split.split_lane_loop_reductions(
            body,
            uniform_names={*_TENSORS, "base"},
            proven_disjoint_tensor_pairs=_PAIRS,
            rename_groups=_RENAMES,
        )


@pytest.mark.parametrize("change", [None, "rebound", "shared"])
def test_dependent_sums_require_a_proven_hand_back(
    change: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # These statements belong to no kernel, so the guard, which looks at a kernel's
    # accesses, is set aside.
    monkeypatch.setattr(split, "_indexes_by_a_static_size", lambda: False)
    body = _interchange(
        _mutated(
            "result = scale * (product - reduced)",
            "centered = product - reduced\n"
            "        total2 = _helion_lane_reduce(centered, 'sum', 0.0, threads_in_group=1)\n"
            "        result = scale * (product - total2)",
        )
    )
    (inner,) = _lane_loops(_serial_loop(body))
    if change == "shared":
        # The spelling of the call alone is not evidence of a private list: the
        # thread has to have made it, empty, ahead of its lanes.
        for stmt in _serial_loop(body).body:
            if isinstance(stmt, ast.Assign) and ast.unparse(stmt.value) == "[]":
                stmt.value = ast.Name(id="lists", ctx=ast.Load())
    elif change == "rebound":
        # As above, introduce the rebind after the nest has been proven.
        index = next(
            i
            for i, stmt in enumerate(inner.body)
            if ast.unparse(stmt) == "dot = dot + product"
        )
        inner.body.insert(index, ast.parse("product = product * 2.0").body[0])

    def lowered() -> list[ast.AST]:
        return split.split_lane_loop_reductions(
            body,
            uniform_names={*_TENSORS, "base"},
            proven_disjoint_tensor_pairs=_PAIRS,
            rename_groups=_RENAMES,
        )

    if change is None:
        # A pass for each sum, and the last one, which hands the carries on.
        *sums, last = map(ast.unparse, _lane_loops(_serial_loop(lowered())))
        assert len(sums) == 2 and not any(".append(" in code for code in sums), sums
        assert "dot_lane_next_11.append(dot)" in last, last
        assert "total_lane_next_12.append(v_1)" in last, last
        return
    with pytest.raises(exc.BackendUnsupported, match="standalone call has side"):
        lowered()


def test_a_store_in_the_lane_prefix_fails_the_memory_proof() -> None:
    """The proof of the new order checks the prefix by itself (the nest
    declines a prefix it cannot rerun before asking): a lane's prefix store
    would run once per row there."""
    loop = _lane_loop(
        _mutated(
            "    dot = 0.0\n", "    dot = 0.0\n    (marks.iterator + col).store(0.0)\n"
        )
    )
    (serial,) = (statement for statement in loop.body if isinstance(statement, ast.For))
    assert (
        serial_loop_outside_lanes_keeps_memory(loop, serial, _PAIRS, set(), {})
        == "the lane loop's prefix writes memory"
    )
    plain = _lane_loop(_PROGRAM)
    (serial,) = (
        statement for statement in plain.body if isinstance(statement, ast.For)
    )
    assert (
        serial_loop_outside_lanes_keeps_memory(plain, serial, _PAIRS, set(), {}) is None
    )


def test_a_store_of_a_span_fails_the_memory_proof() -> None:
    """The proof compares the stores' start addresses, so it takes stores of
    one element only: a scalar store or the vectorizer's store marker.  A
    packet of ``_VEC`` elements at ``row * _VEC + lane`` starts at a
    different element in every instance, yet lane 1 of one row and lane 0 of
    the next both write element ``_VEC``, in the order the interchange
    swaps."""
    marker = (
        f"{_STORE}(1, {_VEC}, 'cutlass.Float32', output.iterator + index, result, None)"
    )
    for store, reason in (
        (marker, None),
        ("(output.iterator + index).store(result)", None),
        (
            "_cute_store_u32_vec(output.iterator + index, result)",
            "a store of the serial loop may write more than one element",
        ),
        (
            "cute.arch.store(output.iterator + index, result)",
            "a store of the serial loop may write more than one element",
        ),
    ):
        loop = _lane_loop(_mutated(marker, store))
        (serial,) = (
            statement for statement in loop.body if isinstance(statement, ast.For)
        )
        assert (
            serial_loop_outside_lanes_keeps_memory(loop, serial, _PAIRS, set(), {})
            == reason
        ), store


def test_one_nest_computes_what_the_rows_and_columns_say() -> None:
    buffers = _execute(_interchange())
    arrays = _arrays()
    source = arrays["source"].reshape(_ROWS, _VEC)
    product = source * arrays["weight"]
    expected = arrays["scales"][:, None] * (product - product.sum(-1, keepdims=True))
    np.testing.assert_array_equal(
        buffers["output"].values.reshape(_ROWS, _VEC), expected
    )
    np.testing.assert_array_equal(buffers["column"].values, source.sum(0))
    np.testing.assert_array_equal(buffers["dots"].values, product.sum(0))
    # Each element is stored once; the accumulate pass and the consume pass
    # each load a row's elements (one packet for both, once vectorized).
    assert buffers["output"].stores == _ROWS * _VEC
    assert buffers["source"].loads == 2 * _ROWS * _VEC
    assert buffers["scales"].loads == _ROWS
    assert buffers["column"].stores == buffers["dots"].stores == _VEC


def test_masked_accesses_keep_their_masks() -> None:
    """A masked tail rides along: the load reads zero and the store is
    skipped past the valid rows, in every lane and in both lane passes."""
    source = _mutated(
        "(source.iterator + index).load())",
        f"(source.iterator + index).load() if row < {_ROWS - 1} else 0.0)",
    ).replace("index, result, None)", f"index, result, row < {_ROWS - 1})")
    buffers = _execute(_interchange(source))
    arrays = _arrays()
    values = arrays["source"].reshape(_ROWS, _VEC).copy()
    values[-1] = 0.0
    product = values * arrays["weight"]
    expected = arrays["scales"][:, None] * (product - product.sum(-1, keepdims=True))
    expected[-1] = -99.0
    np.testing.assert_array_equal(
        buffers["output"].values.reshape(_ROWS, _VEC), expected
    )
    np.testing.assert_array_equal(buffers["column"].values, values.sum(0))
    assert buffers["output"].stores == (_ROWS - 1) * _VEC
    assert buffers["source"].loads == 2 * (_ROWS - 1) * _VEC


def test_a_store_no_lane_reads_stays_among_the_lanes() -> None:
    """Only relocatable assignments move ahead of the lanes: a store that
    reads no lane's value keeps its place in the serial body."""
    source = _mutated(
        "dot = dot + product",
        "dot = dot + product\n        (marks.iterator + row).store(scale)",
    )
    body = _interchange(source)
    serial = _serial_loop(body)
    (inner,) = _lane_loops(serial)
    assert "marks.iterator" in ast.unparse(inner), ast.unparse(serial)
    assert "marks.iterator" not in ast.unparse(
        ast.Module(body=serial.body[: serial.body.index(inner)], type_ignores=[])
    )
    buffers = _execute(body)
    np.testing.assert_array_equal(buffers["marks"].values, _arrays()["scales"])
    np.testing.assert_array_equal(
        buffers["column"].values, _arrays()["source"].reshape(_ROWS, _VEC).sum(0)
    )


def test_a_nest_the_two_nests_lower_keeps_them() -> None:
    """The single nest takes only what the two nests decline: scalar accesses
    they resolve keep their two nests."""
    source = f"""
for lane in cutlass.range_constexpr({_VEC}):
    col = base + lane
    total = 0.0
    for row in range({_ROWS}):
        index = row * {_VEC} + col
        value = (source.iterator + index).load()
        reduced = _helion_lane_reduce(value, 'sum', 0.0, threads_in_group=1)
        (output.iterator + index).store(value - reduced)
        total = total + value
    (column.iterator + col).store(total)
"""
    with patch.object(split, "_lane_carry_nest", side_effect=AssertionError):
        first, *final = split.interchange_lane_outside_serial_reductions(
            [_lane_loop(source)], proven_disjoint_tensor_pairs=_PAIRS, new_var=_namer()
        )
    assert isinstance(first, ast.For) and ast.unparse(first.target) == "lane"
    assert ast.unparse(_serial_loop(final).target) == "row"


def _mutated(old: str, new: str) -> str:
    assert old in _PROGRAM
    return _PROGRAM.replace(old, new)


# One row per condition of ``_lane_carry_nest``: each mutation of the program
# breaks that condition only.
@pytest.mark.parametrize(
    ("source", "reason"),
    [
        pytest.param(
            _mutated(
                "dot = dot + product",
                "product = product * 2.0\n        dot = dot + product",
            ),
            "a reduction's input is bound again behind the reduction",
            id="rebound-input",
        ),
        pytest.param(
            _mutated("_helion_lane_reduce(product,", "_helion_lane_reduce(dot,"),
            "a reduction's input is bound again behind the reduction",
            id="reduced-carry",
        ),
        pytest.param(
            _mutated(
                "dot = dot + product",
                "if value > 0.0:\n            dot = dot + product",
            ),
            "a carried value is not updated by plain assignments",
            id="branch",
        ),
        pytest.param(
            _mutated("    dot = 0.0\n", "    dot = 0.0\n    dot = dot + 1.0\n"),
            "dot has no single initializer in the lane loop's prefix",
            id="two-initializers",
        ),
        pytest.param(
            _mutated("    dot = 0.0\n", "    dot = 0.0\n    seed = dot + 1.0\n"),
            "the lane loop's prefix reads a carried value",
            id="prefix-read",
        ),
        pytest.param(
            _mutated("    dot = 0.0\n", "    dot = previous\n")
            + "    previous = dot\n",
            "a value is carried from one lane to the next",
            id="lane-carry",
        ),
        # ``lane_scale`` is rerun among the lanes of every row, behind the
        # rows' ``factor = 3.0``: it would scale by 3 where the prefix
        # scaled by 2.
        pytest.param(
            _mutated(
                "    dot = 0.0\n",
                "    dot = 0.0\n"
                "    factor = 2.0\n"
                "    lane_scale = factor * (lane + 1)\n",
            ).replace(
                "dot = dot + product",
                "factor = 3.0\n        dot = dot + product * lane_scale",
            ),
            "the lane loop's prefix reads a name the serial loop binds",
            id="prefix-rebound",
        ),
        # ``s`` is rerun among the lanes behind the whole of the prefix that
        # holds no lane value, which runs once ahead of the rows: it would
        # scale by the 3 where the prefix scaled by the 2.
        pytest.param(
            _mutated(
                "    col = base + lane\n",
                "    f = 2.0\n    col = base + lane\n    s = f * col\n    f = 3.0\n",
            ).replace("(product - reduced)", "(product - reduced) + s"),
            "the lane loop's prefix binds a name behind a per-lane statement "
            "that reads it",
            id="prefix-rebound-behind",
        ),
        # No lane runs ``f = 2.0`` again: the suffix of every lane after the
        # first would read the 3 that the lane before it bound.
        pytest.param(
            _mutated(
                "    col = base + lane\n", "    f = 2.0\n    col = base + lane\n"
            ).replace("col, total, None)", "col, total * f, None)")
            + "    f = 3.0\n",
            "the suffix binds a name of the lane loop's prefix that it reads first",
            id="suffix-rebound",
        ),
        pytest.param(
            _mutated(
                "    dot = 0.0\n",
                "    dot = 0.0\n    (dots.iterator + col).store(0.0)\n",
            ),
            "the lane loop's prefix cannot be rerun",
            id="prefix-store",
        ),
        pytest.param(
            _mutated(f"range({_ROWS})", "range(col)"),
            "the serial loop's range varies with the lane or the loop",
            id="lane-range",
        ),
        pytest.param(
            _mutated(
                "dot = dot + product",
                "dot = dot + product\n        scratch[lane] = product",
            ),
            "it writes thread-local storage",
            id="local-storage",
        ),
        pytest.param(
            _mutated(
                "dot = dot + product",
                "dot = dot + product\n"
                "        cute.arch.atomic_add(dots.iterator + col, product)",
            ),
            "it holds an atomic, a collective or impure inline assembly",
            id="atomic",
        ),
        pytest.param(
            _mutated(
                "dot = dot + product",
                "dot = dot + product\n        while dot > 9.0:\n            pass",
            ),
            "its lanes are not straight-line code",
            id="while",
        ),
        pytest.param(
            _mutated(
                "output.iterator + index, result", "source.iterator + index, result"
            ),
            "a load may read a tensor the nest writes",
            id="in-place",
        ),
        pytest.param(
            _mutated(
                "output.iterator + index, result", "dots.iterator + index, result"
            ),
            "two stores may reach one tensor in another order",
            id="body-and-suffix-store",
        ),
        pytest.param(
            _mutated(
                "output.iterator + index, result",
                "output.iterator + row + col, result",
            ),
            "a store of the serial loop may write one element twice",
            id="colliding-store",
        ),
        pytest.param(
            _mutated(
                "output.iterator + index, result",
                "output.iterator + int(scale) + col, result",
            ),
            "a store of the serial loop has no known address",
            id="loaded-address",
        ),
        # A packet flush writes a span from its address: the proof compares
        # start addresses, which says nothing about the spans.
        pytest.param(
            _mutated(
                f"{_STORE}(1, {_VEC}, 'cutlass.Float32', output.iterator + index, "
                "result, None)",
                "_cute_store_u32_vec(output.iterator + index, result)",
            ),
            "a store of the serial loop may write more than one element",
            id="packet-store",
        ),
        pytest.param(
            _mutated(f"range({_ROWS})", "range(rows)"),
            "the serial loop's stores have no known addresses",
            id="dynamic-rows",
        ),
    ],
)
def test_a_nest_one_condition_short_is_declined(source: str, reason: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match=_SUFFIX) as declined:
        _interchange(source)
    assert str(declined.value).endswith(f"in one nest either: {reason}")
    # The two nests' refusal leads the message.
    assert "interchanged lane reduction" in str(declined.value)


def test_a_prefix_name_bound_ahead_of_its_readers_keeps_the_nest() -> None:
    """The declines for a prefix name that is bound again go by the order of
    the statements: ``f``, bound once ahead of the per-lane statement that
    reads it, runs once ahead of the rows, and ``g``, which the suffix binds
    before it reads it, starts over in every lane."""
    column = f"    {_STORE}(1, {_VEC}, 'cutlass.Float32', column.iterator + col, total"
    source = (
        _mutated(
            "    col = base + lane\n",
            "    f = 2.0\n    g = 5.0\n    col = base + lane\n    s = f * col\n",
        )
        .replace("(product - reduced)", "(product - reduced) + s + g")
        .replace(f"{column}, None)", f"    g = 3.0\n{column} * g, None)")
    )
    body = _interchange(source)
    ahead = [ast.unparse(statement) for statement in body]
    assert ahead.count("f = 2.0") == ahead.count("g = 5.0") == 1, ahead
    buffers = _execute(body)
    arrays = _arrays()
    values = arrays["source"].reshape(_ROWS, _VEC)
    product = values * arrays["weight"]
    centered = arrays["scales"][:, None] * (product - product.sum(-1, keepdims=True))
    np.testing.assert_array_equal(
        buffers["output"].values.reshape(_ROWS, _VEC),
        centered + 2.0 * np.arange(_VEC) + 5.0,
    )
    np.testing.assert_array_equal(buffers["column"].values, 3.0 * values.sum(0))


def test_tensors_without_an_alias_proof_decline_the_nest() -> None:
    with pytest.raises(
        exc.BackendUnsupported, match="a load may read a tensor the nest writes"
    ):
        _interchange(pairs=set())


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            _mutated(f"cutlass.range_constexpr({_VEC})", f"range({_VEC})"),
            id="rolled-lanes",
        ),
        pytest.param(
            _PROGRAM.replace("v_1 = total_copy + value", "pass")
            .replace("dot = dot + product", "pass")
            .replace("total, None", "0.0, None")
            .replace("dot, None", "0.0, None"),
            id="nothing-carried",
        ),
    ],
)
def test_any_other_shape_keeps_the_two_nests_refusal(source: str) -> None:
    with pytest.raises(exc.BackendUnsupported) as declined:
        _interchange(source)
    assert _SUFFIX not in str(declined.value)


@pytest.mark.parametrize(
    ("serial", "lane", "kept"),
    [
        # A row-major layout: a row's lanes stay below the next row.
        pytest.param((768, 7), (1, 7), True, id="row-major"),
        # A transposed layout: the lane stride outweighs every row.
        pytest.param((1, 7), (8, 7), True, id="transposed"),
        # (row + 1, lane) and (row, lane + 1) share an element.
        pytest.param((1, 7), (1, 7), False, id="diagonal"),
        # A lane-uniform store (a row's sum): two instances on one element
        # are two lanes of one row, which keep their order.
        pytest.param((1, 7), (0, 7), True, id="lane-uniform"),
        pytest.param((0, 7), (4, 7), True, id="row-uniform"),
        # Every instance writes one element.
        pytest.param((0, 7), (0, 7), False, id="one-element"),
        pytest.param((0, 0), (0, 7), True, id="one-row"),
        # Offsets that meet modulo 2**32.
        pytest.param((2**31, 2), (1, 7), False, id="wrapped"),
        # A row step of nothing modulo 2**32: as row-uniform.
        pytest.param((2**32, 7), (1, 7), True, id="row-step-wraps-to-nothing"),
        pytest.param((2**32, 7), (2**32, 7), False, id="both-steps-wrap"),
    ],
)
def test_reordered_store_instances_meet_only_as_the_offsets_say(
    serial: tuple[int, int], lane: tuple[int, int], kept: bool
) -> None:
    assert _reordered_instances_never_meet(*serial, *lane) is kept


_TRIP = 2
_TRIP_ROWS = 4
_FOLD = "threads_in_group=1, owner_lane='row_lane', strided_restore=True"
# The program's rows two to a tile on one thread: the serial loop walks the
# tiles and a lane loop the rows of each.  The row reduction is the vector
# row's (owned by ``lane``); the columns add each tile's sums, one-thread
# folds of the tile, to the partials they carry.
_TRIP_PROGRAM = f"""
for lane in cutlass.range_constexpr({_VEC}):
    col = base + lane
    total = 0.0
    dot = 0.0
    for tile in range(cutlass.Int32(0), cutlass.Int32({_TRIP_ROWS}), cutlass.Int32(_BLOCK_SIZE_1)):
        for row_lane in range({_TRIP}):
            row = tile + cutlass.Int32(row_lane)
            index = row * {_VEC} + col
            total_copy = total
            dot_copy = dot
            value = {_LOAD}(1, {_VEC}, 'cutlass.Float32', '', source.iterator + index, (source.iterator + index).load())
            w = {_LOAD}(1, {_VEC}, 'cutlass.Float32', '', weight.iterator + col, (weight.iterator + col).load())
            product = value * w
            reduced = _helion_lane_reduce(product, 'sum', 0.0, threads_in_group=1, owner_lane='lane')
            scale = (scales.iterator + row).load()
            result = scale * (product - reduced)
            {_STORE}(1, {_VEC}, 'cutlass.Float32', output.iterator + index, result, None)
            fold = _helion_lane_reduce(value, 'sum', 0.0, {_FOLD})
            v_1 = total_copy + fold
            fold_1 = _helion_lane_reduce(product, 'sum', 0.0, {_FOLD})
            v_2 = dot_copy + fold_1
    {_STORE}(1, {_VEC}, 'cutlass.Float32', column.iterator + col, total, None)
    {_STORE}(1, {_VEC}, 'cutlass.Float32', dots.iterator + col, dot, None)
"""
_TRIP_RENAMES = {"v_1": "total", "v_2": "dot"}
_TRIP_REFUSAL = "reduction marker is nested in a different lane owner; "


def _trip_loop(source: str = _TRIP_PROGRAM) -> ast.For:
    """The program with its tile's rows a lane loop, as the tile strategy
    of one thread leaves them."""
    loop = _lane_loop(source)
    (serial,) = (stmt for stmt in loop.body if isinstance(stmt, ast.For))
    setattr(serial.body[0], tile_strategy.HELION_LANE_LOOP_VAR_ATTR, "row_lane")
    return loop


def _serialize(loop: ast.For) -> None:
    tile_trips.serialize_tile_lane_trips(
        [loop],
        constexpr_value={"_BLOCK_SIZE_1": _TRIP}.get,
        rename_groups=_TRIP_RENAMES,
        new_var=_namer(),
    )


def _trips(
    source: str = _TRIP_PROGRAM, pairs: set[frozenset[str]] | None = None
) -> list[ast.AST]:
    loop = _trip_loop(source)
    _serialize(loop)
    return split.interchange_lane_outside_serial_reductions(
        [loop],
        proven_disjoint_tensor_pairs=_PAIRS if pairs is None else pairs,
        protected_names={"total", "v_1", "dot", "v_2"},
        range_facts=SerialRangeFacts({"_BLOCK_SIZE_1": _TRIP}.get),
        rename_groups=_TRIP_RENAMES,
        new_var=_namer(),
    )


def _named_loop(body: list[ast.stmt] | list[ast.AST], name: str) -> ast.For:
    (loop,) = (
        stmt
        for stmt in body
        if isinstance(stmt, ast.For) and ast.unparse(stmt.target) == name
    )
    return loop


def test_a_tile_of_rows_becomes_a_serial_loop() -> None:
    loop = _trip_loop()
    _serialize(loop)
    serial = _named_loop(loop.body, "tile")
    rows = _named_loop(serial.body, "row_lane")
    assert getattr(rows, tile_strategy.HELION_LANE_LOOP_VAR_ATTR, None) is None
    assert getattr(rows, tile_trips.HELION_TILE_TRIP_ATTR) == "row_lane"
    # What the consumers read moves ahead of the rows, each fold starts at
    # its identity, and the consumers follow the last row, in their order.
    assert [ast.unparse(stmt) for stmt in serial.body if stmt is not rows] == [
        "total_copy = total",
        "dot_copy = dot",
        "fold_tile_acc_1 = 0.0",
        "fold_1_tile_acc_2 = 0.0",
        "fold = fold_tile_acc_1",
        "v_1 = total_copy + fold",
        "fold_1 = fold_1_tile_acc_2",
        "v_2 = dot_copy + fold_1",
    ]
    body = [ast.unparse(stmt) for stmt in rows.body]
    assert "fold_tile_acc_1 = fold_tile_acc_1 + value" in body
    assert "fold_1_tile_acc_2 = fold_1_tile_acc_2 + product" in body
    # The vector row's reduction stays among the rows; no fold's marker does.
    assert sum("_helion_lane_reduce" in stmt for stmt in body) == 1
    assert "owner_lane='row_lane'" not in ast.unparse(rows)
    # The flat nest walks the same rows one per iteration, each fold its
    # row's value.
    flat = getattr(loop, tile_trips.HELION_TILE_TRIP_NEST_ATTR).flat
    text = ast.unparse(_named_loop(flat.body, "tile"))
    assert text.startswith(
        f"for tile in range(cutlass.Int32(0), cutlass.Int32({_TRIP_ROWS})):"
    ), text
    assert "row = tile + cutlass.Int32(0)" in text, text
    assert "fold = value" in text and "v_1 = total_copy + fold" in text, text
    assert "row_lane" not in text, text


def test_the_lanes_carry_through_the_trips_and_the_rows() -> None:
    body = _trips()
    serial = _named_loop(body, "tile")
    rows = _named_loop(serial.body, "row_lane")
    # The partials' initial values, per trip the folds' and the consumers',
    # per row the row's own lanes, and the partials' stores.
    assert len(_lane_loops(ast.Module(body=body, type_ignores=[]))) == 5
    assert [len(_lane_loops(stmt)) for stmt in serial.body if _lane_loops(stmt)] == [
        1,
        1,
        1,
    ]
    (inner,) = _lane_loops(rows)
    head = ast.unparse(
        ast.Module(body=rows.body[: rows.body.index(inner)], type_ignores=[])
    )
    # No lane has a value of its own of the row index or the row's scale.
    assert "row = tile + cutlass.Int32(row_lane)" in head, head
    assert "scale = (scales.iterator + row).load()" in head, head
    # The lanes hand the tile's folds from row to row ...
    assert [
        ast.unparse(stmt)
        for stmt in inner.body
        if getattr(stmt, HELION_LANE_CARRY_ATTR, False)
    ] == [
        "fold_1_tile_acc_2_lane_next_23.append(fold_1_tile_acc_2)",
        "fold_tile_acc_1_lane_next_24.append(fold_tile_acc_1)",
    ]
    # ... and the partials from trip to trip, updated once after its rows.
    consumers = ast.unparse(serial.body[serial.body.index(rows) + 1])
    assert "v_1 = total_copy + fold" in consumers, consumers
    assert "total_lane_next_12.append(v_1)" in consumers, consumers
    assert "v_1" not in ast.unparse(rows), ast.unparse(rows)


def test_rows_per_trip_compute_what_the_rows_and_columns_say() -> None:
    buffers = _execute(_trips(), _TRIP_RENAMES, _TRIP_ROWS, _BLOCK_SIZE_1=_TRIP)
    arrays = _arrays(_TRIP_ROWS)
    source = arrays["source"].reshape(_TRIP_ROWS, _VEC)
    product = source * arrays["weight"]
    expected = arrays["scales"][:, None] * (product - product.sum(-1, keepdims=True))
    np.testing.assert_array_equal(
        buffers["output"].values.reshape(_TRIP_ROWS, _VEC), expected
    )
    np.testing.assert_array_equal(buffers["column"].values, source.sum(0))
    np.testing.assert_array_equal(buffers["dots"].values, product.sum(0))
    # As at one row per trip: each element stored once, each row's elements
    # loaded by its two lane passes, its scale once.
    assert buffers["output"].stores == _TRIP_ROWS * _VEC
    assert buffers["source"].loads == 2 * _TRIP_ROWS * _VEC
    assert buffers["scales"].loads == _TRIP_ROWS
    assert buffers["column"].stores == buffers["dots"].stores == _VEC


def _trip_mutated(old: str, new: str) -> str:
    assert old in _TRIP_PROGRAM
    return _TRIP_PROGRAM.replace(old, new, 1)


# One row per condition of ``serialize_tile_lane_trips``: each mutation of
# the program breaks that condition only.
@pytest.mark.parametrize(
    ("source", "reason"),
    [
        pytest.param(
            _trip_mutated(f"cutlass.Int32({_TRIP_ROWS})", "cutlass.Int32(5)"),
            "its serial loop does not walk whole tiles of static bounds",
            id="partial-tile",
        ),
        pytest.param(
            _trip_mutated(f"cutlass.Int32({_TRIP_ROWS})", "cutlass.Int32(rows)"),
            "its serial loop does not walk whole tiles of static bounds",
            id="dynamic-rows",
        ),
        pytest.param(
            _trip_mutated(f"range({_TRIP})", "range(count)"),
            "the tile's lanes are no loop of a literal count",
            id="dynamic-lanes",
        ),
        pytest.param(
            _trip_mutated(
                "            dot_copy = dot\n",
                "            if tile < 2:\n                dot_copy = dot\n",
            ),
            "the tile's lanes are not straight-line statements",
            id="branch",
        ),
        pytest.param(
            _trip_mutated("total_copy = total", "total_copy = total + row_lane"),
            "the tile's lanes read their offsets beside the row index",
            id="offset-read",
        ),
        pytest.param(
            _trip_mutated(
                f"value, 'sum', 0.0, {_FOLD}",
                "value, 'sum', 0.0, threads_in_group=2, owner_lane='row_lane'",
            ),
            "a reduction of the tile combines threads or another lane",
            id="threaded-fold",
        ),
        pytest.param(
            _trip_mutated(
                "            v_1 = total_copy + fold\n",
                "            v_1 = total_copy + fold\n"
                "            (marks.iterator + 0).store(_helion_lane_reduce("
                f"value, 'sum', 0.0, {_FOLD}))\n",
            ),
            "a reduction of the tile is no plain assignment",
            id="stored-fold",
        ),
        pytest.param(
            _trip_mutated(
                "            v_1 = total_copy + fold\n",
                "            v_1 = total_copy + fold\n"
                "            (marks.iterator + 0).store(fold)\n",
            ),
            "a consumer of the tile's reduction is no plain assignment",
            id="consumer-store",
        ),
        pytest.param(
            _trip_mutated("v_1 = total_copy + fold", "v_1 = total_copy + fold * scale"),
            "a consumer of the tile's reduction reads a value of one row",
            id="row-value",
        ),
        pytest.param(
            _trip_mutated(
                "            dot_copy = dot\n",
                "            dot_copy = dot\n            dot_copy = dot_copy + 0.0\n",
            ),
            "a consumer of the tile's reduction reads a value bound twice",
            id="bound-twice",
        ),
        # ``scaled`` is zero when the partial reads it; run behind the rows,
        # the fold's consumer would bind it last.
        pytest.param(
            _trip_mutated(
                "            v_1 = total_copy + fold\n",
                "            scaled = fold\n"
                "            scaled = 0.0\n"
                "            v_1 = total_copy + scaled\n",
            ),
            "a statement of the rows binds a name the tile's reduction binds",
            id="rebound-consumer",
        ),
    ],
)
def test_a_tile_one_condition_short_keeps_its_lane_loop(
    source: str, reason: str
) -> None:
    loop = _trip_loop(source)
    with pytest.raises(exc.BackendUnsupported) as declined:
        _serialize(loop)
    message = str(declined.value)
    assert _TRIP_REFUSAL in message, message
    assert message.endswith(f"as a serial loop of the lanes either: {reason}"), message
    # Nothing was rewritten.
    assert ast.unparse(loop) == ast.unparse(_trip_loop(source))


# The single nest's own conditions hold for the rows of a tile as for the
# rows of a serial loop: the memory proof reads the flat nest.
@pytest.mark.parametrize(
    ("source", "reason"),
    [
        pytest.param(
            _trip_mutated(
                "source.iterator + index, (source.iterator + index).load())",
                "output.iterator + index, (output.iterator + index).load())",
            ),
            "a load may read a tensor the nest writes",
            id="in-place",
        ),
        pytest.param(
            _trip_mutated(
                "    col = base + lane\n",
                "    f = 2.0\n    col = base + lane\n    s = f * col\n    f = 3.0\n",
            ).replace("(product - reduced)", "(product - reduced) + s"),
            "the lane loop's prefix binds a name behind a per-lane statement "
            "that reads it",
            id="prefix-rebound-behind",
        ),
    ],
)
def test_rows_per_trip_keep_the_single_nests_conditions(
    source: str, reason: str
) -> None:
    with pytest.raises(exc.BackendUnsupported) as declined:
        _trips(source)
    message = str(declined.value)
    assert _TRIP_REFUSAL in message, message
    assert message.endswith(f"of the tile in one nest either: {reason}"), message


def test_a_tiles_candidate_index_minimum_folds_in_the_plain_form() -> None:
    """The minimum over an argmin's candidate indices (``index_candidates``
    on its marker) is a one-thread fold of the tile like any other, and its
    accumulate keeps the plain minimum: the unsigned keys of an Int32 chain
    are for a kernel's values, which a candidate never is."""
    candidates = (
        "fold = _helion_lane_reduce(index, 'min', "
        f"cutlass.Int32(2147483647), {_FOLD}, index_candidates=True)"
    )
    source = _TRIP_PROGRAM.replace(
        f"fold = _helion_lane_reduce(value, 'sum', 0.0, {_FOLD})", candidates
    )
    assert candidates in source
    loop = _trip_loop(source)
    _serialize(loop)
    rows = _named_loop(_named_loop(loop.body, "tile").body, "row_lane")
    assert getattr(rows, tile_trips.HELION_TILE_TRIP_ATTR) == "row_lane"
    body = [ast.unparse(stmt) for stmt in rows.body]
    assert (
        "fold_tile_acc_1 = cute.math.min(fold_tile_acc_1, cutlass.Int32(index), "
        "propagate_nan=True)"
    ) in body, body
    # The same fold of a kernel's Int32 values compares unsigned keys.
    values = _trip_loop(source.replace(", index_candidates=True", ""))
    _serialize(values)
    rows = _named_loop(_named_loop(values.body, "tile").body, "row_lane")
    assert any(
        stmt.startswith("fold_tile_acc_1 = cutlass.Int32(cute.math.min(cutlass.Uint32(")
        for stmt in (ast.unparse(stmt) for stmt in rows.body)
    )


def test_a_tile_on_several_threads_keeps_the_refusal() -> None:
    """Only a tile's lane loop under a vector row is rewritten: without the
    vector row's reduction among its rows there is nothing to serialize."""
    source = _TRIP_PROGRAM.replace("owner_lane='lane'", "owner_lane='row_lane'")
    loop = _trip_loop(source)
    _serialize(loop)
    assert ast.unparse(loop) == ast.unparse(_trip_loop(source))
    assert getattr(loop, tile_trips.HELION_TILE_TRIP_NEST_ATTR, None) is None


def _mix_order(
    grad: torch.Tensor,
    weight: torch.Tensor,
    x_hat: torch.Tensor,
    scale: torch.Tensor,
    residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    splits, rows, hidden = grad.shape
    out = torch.empty([splits, rows, hidden], dtype=torch.float32, device=grad.device)
    out_lowp = torch.empty([splits, rows, hidden], dtype=grad.dtype, device=grad.device)
    partials = torch.empty([2, splits, hidden], dtype=torch.float32, device=grad.device)
    for tile_s in hl.tile(splits):
        dot = hl.zeros([tile_s, hidden], dtype=torch.float32)
        total = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            g = grad[tile_s, tile_r, :].to(torch.float32)
            gw = g * weight[None, None, :]
            xh = x_hat[tile_s, tile_r, :]
            row_sum = torch.sum(gw, dim=-1, keepdim=True)
            row_dot = torch.sum(gw * xh, dim=-1, keepdim=True)
            y = residual[tile_s, tile_r, :] + scale[tile_s, tile_r][:, :, None] * (
                (gw - row_sum) - xh * row_dot
            )
            out[tile_s, tile_r, :] = y
            out_lowp[tile_s, tile_r, :] = y.to(out_lowp.dtype)
            dot = dot + torch.sum(g * xh, dim=1)
            total = total + torch.sum(g, dim=1)
        partials[0, tile_s, :] = dot
        partials[1, tile_s, :] = total
    return out, out_lowp, partials


def _mix_order_into(
    grad: torch.Tensor,
    weight: torch.Tensor,
    x_hat: torch.Tensor,
    out: torch.Tensor,
    partial: torch.Tensor,
) -> None:
    """A mix-order reduction whose tensors are all its arguments."""
    for tile_s in hl.tile(grad.size(0)):
        acc = hl.zeros([tile_s, grad.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(grad.size(1)):
            gw = grad[tile_s, tile_r, :].to(torch.float32) * weight[None, None, :]
            xh = x_hat[tile_s, tile_r, :]
            out[tile_s, tile_r, :] = gw - xh * torch.sum(gw * xh, -1, keepdim=True)
            acc = acc + torch.sum(gw, dim=1)
        partial[tile_s, :] = acc


def _row_sums(
    grad_weighted: torch.Tensor, x_hat: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The row reductions are only stored; the partials read another tensor."""
    splits, rows, hidden = grad.shape
    row_sum = torch.empty([splits, rows], dtype=torch.float32, device=grad.device)
    row_dot = torch.empty([splits, rows], dtype=torch.float32, device=grad.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=grad.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            gw = grad_weighted[tile_s, tile_r, :]
            xh = x_hat[tile_s, tile_r, :]
            row_sum[tile_s, tile_r] = torch.sum(gw, dim=-1)
            row_dot[tile_s, tile_r] = torch.sum(gw * xh, dim=-1)
            g = grad[tile_s, tile_r, :].to(torch.float32)
            acc = acc + torch.sum(g * xh, dim=1)
        partial[tile_s, :] = acc
    return row_sum, row_dot, partial


def _in_place(x: torch.Tensor, partial: torch.Tensor) -> torch.Tensor:
    """The rows are centered where they are loaded from."""
    splits, rows, hidden = x.shape
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            x[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return partial


def _reduction_fed_partials(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The column partials accumulate the centered rows."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            centered = row - torch.sum(row, dim=-1, keepdim=True)
            out[tile_s, tile_r, :] = centered
            acc = acc + torch.sum(centered, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _dropout_rows(
    grad: torch.Tensor, x_hat: torch.Tensor, scale: torch.Tensor, keep: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A bool mask scales the rows the reductions center."""
    splits, rows, hidden = grad.shape
    out = torch.empty([splits, rows, hidden], dtype=grad.dtype, device=grad.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=grad.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            g = grad[tile_s, tile_r, :].to(torch.float32)
            xh = x_hat[tile_s, tile_r, :]
            row_dot = torch.sum(g * xh, dim=-1, keepdim=True)
            total = scale[tile_s, tile_r][:, :, None] * (g - xh * row_dot)
            kept = keep[tile_s, tile_r, :].to(torch.float32) * 1.25
            out[tile_s, tile_r, :] = (total * kept).to(out.dtype)
            acc = acc + torch.sum(g * xh, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _into_argument(x: torch.Tensor, out: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The centered rows go to a tensor the caller passes."""
    splits, rows, hidden = x.shape
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _stored_tile_sums(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Each tile's column sums are stored as well as carried."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    last = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
            sums = torch.sum(row, dim=1)
            last[tile_s, :] = sums
            acc = acc + sums
        partial[tile_s, :] = acc
    return out, last, partial


def _scaled_rows(
    grad: torch.Tensor, x_hat: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """One row store, the row's scale times what its two reductions center."""
    splits, rows, hidden = grad.shape
    out = torch.empty_like(grad)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=grad.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            g = grad[tile_s, tile_r, :]
            xh = x_hat[tile_s, tile_r, :]
            row_sum = torch.sum(g, dim=-1, keepdim=True)
            row_dot = torch.sum(g * xh, dim=-1, keepdim=True)
            out[tile_s, tile_r, :] = scale[tile_s, tile_r][:, :, None] * (
                (g - row_sum) - xh * row_dot
            )
            acc = acc + torch.sum(g * xh, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _dependent_sums(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], device=x.device, dtype=x.dtype)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            v = x[tile_s, tile_r, :]
            z = v - v.sum(-1, keepdim=True)
            t = z * z
            out[tile_s, tile_r, :] = z + t.sum(-1, keepdim=True)
            acc = acc + t.sum(1)
        partial[tile_s, :] = acc
    return out, partial


def _sums_of_rows_at_a_range(x: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
    splits, rows, hidden = x.shape
    partial = torch.empty([splits, hidden], device=x.device, dtype=x.dtype)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = tile_r.index[None, :, None] + rows * tile_s.index[:, None, None]
            v = flat[hl.arange(hidden) + 128 * row]
            z = v - v.sum(-1, keepdim=True)
            x[tile_s, tile_r, :] = z - z.sum(-1, keepdim=True)
            acc = acc + z.sum(1)
        partial[tile_s, :] = acc
    return partial


def _sums_of_rows_of_one_element(x: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
    splits, rows, hidden = x.shape
    partial = torch.empty([splits, hidden], device=x.device, dtype=x.dtype)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = tile_r.index[None, :, None] + rows * tile_s.index[:, None, None]
            size = (tile_s.block_size, tile_r.block_size, hidden)
            v = flat[(128 * row).expand(size)]
            z = v - v.sum(-1, keepdim=True)
            x[tile_s, tile_r, :] = z - z.sum(-1, keepdim=True)
            acc = acc + z.sum(1)
        partial[tile_s, :] = acc
    return partial


def _sums_of_rows_stored_at_a_range(
    x: torch.Tensor, flat: torch.Tensor
) -> torch.Tensor:
    """The columns of ``flat`` lie apart by all rows of all splits."""
    splits, rows, hidden = x.shape
    partial = torch.empty([splits, hidden], device=x.device, dtype=x.dtype)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = tile_r.index[None, None, :] + rows * tile_s.index[None, :, None]
            v = x[tile_s, tile_r, :]
            z = v - v.sum(-1, keepdim=True)
            t = z - z.sum(-1, keepdim=True)
            column = hl.arange(hidden).unsqueeze(1).unsqueeze(2)
            flat[splits * rows * column + row] = t.permute(2, 0, 1)
            acc = acc + z.sum(1)
        partial[tile_s, :] = acc
    return partial


def _sums_of_rows_added_at_a_range(x: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
    splits, rows, hidden = x.shape
    partial = torch.empty([splits, hidden], device=x.device, dtype=x.dtype)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = tile_r.index[None, :, None] + rows * tile_s.index[:, None, None]
            v = x[tile_s, tile_r, :]
            z = v - v.sum(-1, keepdim=True)
            t = z - z.sum(-1, keepdim=True)
            hl.atomic_add(flat, [hl.arange(hidden) + 128 * row], t)
            acc = acc + z.sum(1)
        partial[tile_s, :] = acc
    return partial


def _sums_of_rows_that_no_slice_has(
    x: torch.Tensor, flat: torch.Tensor
) -> torch.Tensor:
    splits, rows, hidden = x.shape
    partial = torch.empty([splits, hidden], device=x.device, dtype=x.dtype)
    for s in hl.grid(splits):
        acc = hl.zeros([hidden], dtype=torch.float32)
        for r in hl.grid(rows):
            v = flat[hl.full([hidden], 1, dtype=torch.int64) + 128 * (r + rows * s)]
            z = v - v.sum(-1, keepdim=True)
            z = z - z.sum(-1, keepdim=True)
            x[s, r, hl.arange(hidden)] = z
            acc = acc + z
        partial[s, hl.arange(hidden)] = acc
    return partial


def _two_folds(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A tile's column sums and maxima feed two partials, stored into the
    halves of one tensor."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partials = torch.empty([2, splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        weighted = hl.zeros([tile_s, hidden], dtype=torch.float32)
        largest = hl.full([tile_s, hidden], -1.0e30, dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
            sums = torch.sum(row, dim=1)
            weighted = weighted + sums * torch.amax(row, dim=1)
            largest = torch.maximum(largest, sums)
        partials[0, tile_s, :] = weighted
        partials[1, tile_s, :] = largest
    return out, partials


def _row_norms(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The one row store writes a row's reduction: no element of the row."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _picked_norms(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` stored in an order that the kernel loads."""
    splits, rows, hidden = x.shape
    order = torch.randperm(rows, device=x.device)
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, order[tile_r]] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _picked_splits(
    x: torch.Tensor, order: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` with splits in an order that is loaded ahead of the row loop."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        slot = order[tile_s]
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[slot, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _scaled_splits(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` of rows with one factor a split, which is loaded ahead of the row
    loop."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        factor = scale[tile_s]
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :] * factor[:, None, None]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _started_splits(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``_row_norms`` with a store ahead of the row loop."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    started = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        started[tile_s, :] = 1.0
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial, started


def _scattered_partials(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` whose partials say where the last store goes."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    marks = torch.zeros([splits * hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        marks[acc.to(torch.int32)] = 1.0
    return norm, marks


def _running_marks(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``_scattered_partials`` with a mark for each row, where its partials say."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    marks = torch.zeros([splits * hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            marks[acc.to(torch.int32)] = 1.0
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial, marks


def _flat_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The rows of all splits one behind the other, at the tiles' own coordinates."""
    splits, rows, hidden = x.shape
    out = torch.empty([splits * rows, hidden], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            at = tile_s.index[:, None] * rows + tile_r.index[None, :]
            out[at, :] = row - torch.sum(row, dim=-1, keepdim=True)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _flat_norms(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` of the rows of ``_flat_rows``."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits * rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            at = tile_s.index[:, None] * rows + tile_r.index[None, :]
            norm[at] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _kept_norms(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` whose store has a slice, of a dim of one element."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows, 1], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r, :] = torch.sum(row * row, dim=-1, keepdim=True)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _masked_norms(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` with a mask of its own at the store."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            total = torch.sum(row * row, dim=-1)
            hl.store(norm, [tile_s, tile_r], total, extra_mask=total > 0)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _counted_splits(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``_row_norms`` that also carries one number, without a value for each column."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    total = torch.empty([splits], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        count = hl.zeros([tile_s], dtype=torch.float32)
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            count = count + torch.sum(torch.sum(row, dim=-1), dim=-1)
            acc = acc + torch.sum(row, dim=1)
        total[tile_s] = count
        partial[tile_s, :] = acc
    return norm, total, partial


def _marked_splits(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``_row_norms`` with a store of one element of the split behind the loop, through a
    slice whose bounds the tile gives."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    done = torch.empty([2 * splits], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        done[2 * tile_s.begin : 2 * tile_s.begin + 2 : 2] = 1.0
        partial[tile_s, :] = acc
    return norm, done, partial


def _absolute_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` of rows that start at an element of the storage of ``x``, not of
    ``x``, which can be a view itself."""
    splits, rows, hidden = x.shape
    placed = place(x, (splits, rows, hidden), x.stride(), 5)
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = placed[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _row_maxima(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` with the maximum of the row in place of a sum."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.amax(row - row.mean(-1, keepdim=True), dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _wide_partials(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` with partials of fp64."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float64, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float64)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row.to(torch.float64), dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _doubled_factor(x: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` whose row loop carries a Python float as well."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        factor = scale + 1.0
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
            factor = factor * 2.0
        partial[tile_s, :] = acc * factor
    return norm, partial


def _centered_alone(x: torch.Tensor) -> torch.Tensor:
    """A row loop that carries nothing."""
    out = torch.empty_like(x)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            out[tile_s, tile_r, :] = row - row.mean(-1, keepdim=True)
    return out


def _counted_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` with an atomic update in the row loop."""
    splits, rows, hidden = x.shape
    total = torch.zeros([splits], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            hl.atomic_add(total, [tile_s], torch.sum(row * row, dim=-1).sum(-1))
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return total, partial


def _counted_norms(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` with an atomic update of the element of each row."""
    splits, rows, hidden = x.shape
    norm = torch.zeros([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            hl.atomic_add(norm, [tile_s, tile_r], torch.sum(row * row, dim=-1))
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _viewed_output(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row that leaves nothing for the host code to place: its output is a view of a
    fresh tensor, at an offset that every call has."""
    splits, rows, hidden = x.shape
    out = torch.empty([2, splits, rows, hidden], device=x.device)[1]
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _random_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` of rows that add random numbers: inline asm in the device graph."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            row = row + torch.rand_like(row)
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _centered_partials(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_norms`` whose partials are centered behind the loop, by a sum over them."""
    splits, rows, hidden = x.shape
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc - acc.mean(-1, keepdim=True)
    return norm, partial


def _running_rows(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """A second row store reads the partials ahead of their update."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    run = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
            run[tile_s, tile_r, :] = row + acc[:, None, :]
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, run, partial


def _decaying_partials(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The partials halve once per tile, ahead of the tile's sums."""
    splits, rows, hidden = x.shape
    out = torch.empty_like(x)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
            acc = acc * 0.5
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _reduced_behind(x: torch.Tensor) -> torch.Tensor:
    """The values carried over the row loop are reduced behind it."""
    splits, rows, hidden = x.shape
    out = torch.empty([splits], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            acc = acc + torch.sum(x[tile_s, tile_r, :], dim=1)
        out[tile_s] = torch.sum(acc, dim=-1)
    return out


def _odd_streams(
    planes: torch.Tensor,
    masked: torch.Tensor,
    column: torch.Tensor,
    shifted: torch.Tensor,
    gathered: torch.Tensor,
    order: torch.Tensor,
    later: torch.Tensor,
    grad: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row operands read other than as one whole row a load: two planes of
    one tensor, rows behind an ``extra_mask``, one column of each row, rows
    from their fifth element on, rows gathered in another order, the rows of
    the split after the tile's, and rows that two loads read."""
    splits, rows, hidden = grad.shape
    row_sum = torch.empty([splits, rows], dtype=torch.float32, device=grad.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=grad.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            a = planes[0, tile_s, tile_r, :] * planes[1, tile_s, tile_r, :]
            b = hl.load(
                masked,
                [tile_s, tile_r, slice(None)],
                extra_mask=(tile_r.index % 2 == 0)[None, :, None],
            )
            c = column[tile_s, tile_r, 0:1]
            d = shifted[tile_s, tile_r, 4 : hidden + 4]
            e = gathered[tile_s, tile_r, order]
            f = later[tile_s.index + 1, tile_r, :]
            row_sum[tile_s, tile_r] = torch.sum(
                a + b * c + d + e + f + grad[tile_s, tile_r, :], dim=-1
            )
            acc = acc + torch.sum(grad[tile_s, tile_r, :] * a, dim=1)
        partial[tile_s, :] = acc
    return row_sum, partial


def _stored_row_sums(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """A device loop that only stores the sum of each row."""
    splits, rows, _hidden = x.shape
    out = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        for tile_r in hl.tile(rows):
            row_sum = torch.sum(x[tile_s, tile_r, :], dim=-1)
            out[tile_s, tile_r] = row_sum * scale[tile_s, tile_r]
    return out


def _summed_rows(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_stored_row_sums`` that sums the rows of a split as well."""
    splits, rows, hidden = x.shape
    out = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            out[tile_s, tile_r] = torch.sum(row, dim=-1) * scale[tile_s, tile_r]
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return out, partial


def _branched_sums(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``_stored_row_sums`` that sums a row on both sides of a branch, and the
    rows of a tile on the side for tiles of one row."""
    splits, rows, _hidden = x.shape
    out = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            if tile_r.block_size > 1:
                out[tile_s, tile_r] = torch.sum(row, dim=-1) * scale[tile_s, tile_r]
            else:
                both = torch.sum(torch.sum(row, dim=-1), dim=1)
                out[tile_s, tile_r] = both[:, None] * scale[tile_s, tile_r]
    return out


def _lone_rows_summed(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The sum of each row where a tile holds one, and ``scale`` elsewhere."""
    splits, rows, _hidden = x.shape
    out = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        for tile_r in hl.tile(rows):
            if tile_r.block_size == 1:
                out[tile_s, tile_r] = torch.sum(x[tile_s, tile_r, :], dim=-1)
            else:
                out[tile_s, tile_r] = scale[tile_s, tile_r]
    return out


def _wide_rows_summed(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_stored_row_sums`` that adds up the rows as well if they are wide."""
    splits, rows, _hidden = x.shape
    out = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    total = torch.empty([splits], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            row_sum = torch.sum(row, dim=-1) * scale[tile_s, tile_r]
            out[tile_s, tile_r] = row_sum
            if row.size(-1) > 32:
                acc = acc + torch.sum(row_sum, dim=1)
        total[tile_s] = acc
    return out, total


def _large_grid_tiles(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``_stored_row_sums`` with eight splits or more in a tile of the grid."""
    splits, rows, _hidden = x.shape
    out = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits, block_size=hl.register_block_size(8, 16)):
        for tile_r in hl.tile(rows):
            row_sum = torch.sum(x[tile_s, tile_r, :], dim=-1)
            out[tile_s, tile_r] = row_sum * scale[tile_s, tile_r]
    return out


def _large_tiles_summed(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_stored_row_sums`` that sums the rows of a tile of 256 as well, the
    fewest that a tile holds here."""
    splits, rows, _hidden = x.shape
    out = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    total = torch.empty([splits], dtype=torch.float32, device=x.device)
    size = hl.register_block_size(256, 512)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s], dtype=torch.float32)
        for tile_r in hl.tile(rows, block_size=size):
            row = torch.sum(x[tile_s, tile_r, :], dim=-1) * scale[tile_s, tile_r]
            out[tile_s, tile_r] = row
            if tile_r.block_size >= 256:
                acc = acc + torch.sum(row, dim=1)
        total[tile_s] = acc
    return out, total


def _first_row_summed(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_stored_row_sums`` that also adds the first row, if it is alone."""
    splits, rows, _hidden = x.shape
    out = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    total = torch.empty([splits], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = torch.sum(x[tile_s, tile_r, :], dim=-1) * scale[tile_s, tile_r]
            out[tile_s, tile_r] = row
            if tile_r.block_size == 1 and tile_r.begin == 0:
                acc = acc + torch.sum(row, dim=1)
        total[tile_s] = acc
    return out, total


def _periodic_rows(
    x: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The sums of rows weighted in a cycle, each stored and all added up."""
    splits, rows, _hidden = x.shape
    period = weight.size(0)
    out = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    total = torch.empty([splits], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row_sum = torch.sum(x[tile_s, tile_r, :], dim=-1)
            weighted = row_sum * weight[tile_r.index % period]
            out[tile_s, tile_r] = weighted
            acc = acc + torch.sum(weighted, dim=1)
        total[tile_s] = acc
    return out, total


def _kernel(fn: Callable[..., Any]) -> Any:
    return helion.kernel(fn, backend="cute", static_shapes=True, autotune_effort="none")


_KERNELS = {
    fn.__name__: _kernel(fn)
    for fn in (
        _mix_order,
        _mix_order_into,
        _row_sums,
        _in_place,
        _reduction_fed_partials,
        _dropout_rows,
        _into_argument,
        _stored_tile_sums,
        _scaled_rows,
        _dependent_sums,
        _sums_of_rows_at_a_range,
        _sums_of_rows_of_one_element,
        _sums_of_rows_stored_at_a_range,
        _sums_of_rows_added_at_a_range,
        _sums_of_rows_that_no_slice_has,
        _two_folds,
        _row_norms,
        _picked_norms,
        _picked_splits,
        _scaled_splits,
        _started_splits,
        _scattered_partials,
        _flat_rows,
        _flat_norms,
        _running_marks,
        _kept_norms,
        _masked_norms,
        _counted_splits,
        _marked_splits,
        _absolute_rows,
        _row_maxima,
        _wide_partials,
        _doubled_factor,
        _centered_alone,
        _counted_rows,
        _counted_norms,
        placed_rows,
        _viewed_output,
        _random_rows,
        _centered_partials,
        _running_rows,
        _decaying_partials,
        _reduced_behind,
        _odd_streams,
        _stored_row_sums,
        _summed_rows,
        _branched_sums,
        _lone_rows_summed,
        _wide_rows_summed,
        _large_grid_tiles,
        _large_tiles_summed,
        _first_row_summed,
        _periodic_rows,
    )
}
_SPLITS, _SERIAL_ROWS = 5, 3
# Rows a tile of two or four divides.
_TILED_ROWS = 4
# The shared memory the reductions of the modelled B200 may take.
_SMEM = 232448


def _args(
    name: str,
    hidden: int,
    device: torch.device | str = "cpu",
    rows: int = _SERIAL_ROWS,
    splits: int = _SPLITS,
) -> tuple[Any, ...]:
    generator = torch.Generator().manual_seed(hidden)

    def rand(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.randn(shape, generator=generator).to(dtype).to(device)

    shape = (splits, rows, hidden)
    if name == "_mix_order":
        return (
            rand(*shape, dtype=torch.bfloat16),
            rand(hidden),
            rand(*shape),
            rand(splits, rows),
            rand(*shape),
        )
    if name == "_mix_order_into":
        return (
            rand(*shape, dtype=torch.bfloat16),
            rand(hidden),
            rand(*shape),
            torch.empty(shape, device=device),
            torch.empty(splits, hidden, device=device),
        )
    if name == "_doubled_factor":
        return rand(*shape), 1.5
    if name == "_row_sums":
        return rand(*shape), rand(*shape), rand(*shape, dtype=torch.bfloat16)
    if name == "_in_place":
        return rand(*shape), torch.empty(splits, hidden, device=device)
    if name == "_picked_splits":
        return rand(*shape), torch.randperm(splits, device=device)
    if name == "_scaled_splits":
        return rand(*shape), rand(splits)
    if name == "_absolute_rows":
        # The rows start 12 bytes into their storage, and those of the kernel 20.
        storage = torch.empty(splits * rows * hidden + 5, device=device)
        return (storage[3:-2].view(shape),)
    if name == "_dropout_rows":
        return (
            rand(*shape, dtype=torch.bfloat16),
            rand(*shape),
            rand(splits, rows),
            (rand(*shape) > 0.0),
        )
    if name == "_into_argument":
        return rand(*shape), torch.empty(shape, device=device)
    if name == "_scaled_rows":
        return rand(*shape), rand(*shape), rand(splits, rows)
    if name in (
        "_stored_row_sums",
        "_summed_rows",
        "_branched_sums",
        "_lone_rows_summed",
        "_wide_rows_summed",
        "_large_tiles_summed",
        "_first_row_summed",
    ):
        return rand(*shape), rand(splits, rows)
    if name == "_odd_streams":
        return (
            rand(2, *shape),
            rand(*shape),
            rand(*shape),
            rand(splits, rows, hidden + 8),
            rand(*shape),
            torch.arange(hidden - 1, -1, -1, device=device),
            rand(splits + 1, rows, hidden),
            rand(*shape),
        )
    return (rand(*shape),)


@functools.cache
def _bind(
    name: str, hidden: int, rows: int = _SERIAL_ROWS, splits: int = _SPLITS
) -> BoundKernel:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        return _KERNELS[name].bind(_args(name, hidden, rows=rows, splits=splits))


def _per_block(
    sequence: BlockIdSequence[Any], values: dict[int, object], default: object
) -> list[object]:
    """A config list of ``sequence`` in its own slot order."""
    return [values.get(item.block_ids[0], default) for item in sequence]


def _vector_row(
    bound: BoundKernel,
    threads: int,
    vec: int,
    trip: int = 1,
    *,
    grid: int = 1,
    tile_vec: int = 1,
    **knobs: object,
) -> helion.Config:
    """``trip`` rows per trip of the row loop, on one thread and in vectors
    of ``tile_vec`` rows, each row on ``threads`` threads of ``vec`` columns
    each, ``grid`` splits per CTA on one thread, with ``knobs``."""
    spec = bound.config_spec
    (reduction,) = spec.reduction_block_ids
    _grid_tile, row_tile = (item.block_ids[0] for item in spec.block_sizes)
    hidden = threads * vec
    config: dict[str, object] = {
        "block_sizes": [grid, trip],
        "num_threads": _per_block(spec.num_threads, {reduction: threads}, 1),
        "cute_vector_widths": _per_block(
            spec.cute_vector_widths, {reduction: vec, row_tile: tile_vec}, 1
        ),
        "cute_reduction_sequence": "scalar",
        **knobs,
    }
    if hidden & (hidden - 1):
        config["cute_unpadded_rows"] = True
    if spec.cute_resident_reduction_blocks:
        config["cute_reduction_schedule"] = "scalar"
    return spec.normalized_config(helion.Config(**config))  # type: ignore[arg-type]


def _render(
    name: str,
    threads: int,
    vec: int,
    rows: int = _SERIAL_ROWS,
    trip: int = 1,
    **knobs: object,
) -> str:
    bound = _bind(name, threads * vec, rows)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        return bound.to_code(_vector_row(bound, threads, vec, trip, **knobs))


def _device_function(code: str) -> ast.FunctionDef:
    return next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )


def _row_loops(code: str) -> list[ast.For]:
    """The device loops over the rows of a split in rendered ``code``."""
    return [
        node
        for node in ast.walk(_device_function(code))
        if isinstance(node, ast.For)
        and ast.unparse(node.iter).startswith("range(cutlass.Int32(0)")
    ]


# The thread counts that tile a 768-wide row in whole warps, powers of two or
# not, at every vector width, a 256-wide row on one warp and on two, and a
# 2048-wide one.
@pytest.mark.parametrize(
    ("threads", "vec"),
    [(96, 8), (192, 4), (384, 2), (32, 8), (64, 4), (256, 8), (512, 4)],
)
def test_a_vector_row_runs_the_rows_once(threads: int, vec: int) -> None:
    code = _render("_mix_order", threads, vec)
    assert f"block=({threads}, 1, 1)" in code, code
    (rows,) = _row_loops(code)
    text = ast.unparse(rows)
    # One packet per operand and row, shared by the two lane passes; the
    # residual's follows the reductions with its consumer.
    for tensor in ("grad", "weight", "x_hat", "residual"):
        assert text.count(f"cute.arch.load({tensor}.iterator") == 1, code
    assert ".load()" not in text.replace("scale.layout.stride[1])).load()", ""), code
    # The partials are updated beside the loads, ahead of the reductions.
    update = text.index("total_lane_next.append(")
    reduce = text.index("_lane_acc_reduced = " if threads > 32 else "warp_reduction")
    assert text.index("cute.arch.load(x_hat.iterator") < update < reduce, code
    assert reduce < text.index("cute.arch.load(residual.iterator"), code
    # They are stored once per split, after the rows.
    assert "workspace" not in text and "partials.iterator" not in text, code
    assert code.count("partials.iterator") == 2, code


def test_row_reductions_that_are_only_stored_keep_one_nest() -> None:
    code = _render("_row_sums", 96, 8)
    (rows,) = _row_loops(code)
    text = ast.unparse(rows)
    for tensor in ("grad_weighted", "x_hat", "grad"):
        assert text.count(f"cute.arch.load({tensor}.iterator") == 1, code
    # Every packet is loaded before the reductions; one thread stores them.
    reduce = text.index("_lane_acc_reduced = ")
    assert text.rindex("cute.arch.load(") < reduce, code
    assert text.count("if cutlass.Int32(cute.arch.thread_idx()[0]) % 96 < 1:") == 2
    assert text.count(".store(") == 2, code


def test_configs_the_two_nests_lower_never_reach_the_single_nest() -> None:
    """The default config and a row on one warp of scalar lanes compile as
    before, to the two nests: the single nest is tried only where they
    decline."""
    bound = _bind("_mix_order", 256)
    spec = bound.config_spec
    (reduction,) = spec.reduction_block_ids
    one_warp = spec.normalized_config(
        helion.Config(
            block_sizes=[1, 1],
            num_threads=[
                32 if item.block_ids[0] == reduction else 1 for item in spec.num_threads
            ],
            cute_reduction_sequence="scalar",
        )
    )
    with (
        cpu_render_target(reduction_smem_budget_bytes=_SMEM),
        patch.object(split, "_lane_carry_nest", side_effect=AssertionError),
    ):
        for config in (spec.default_config(), one_warp):
            code = bound.to_code(config)
            assert "for synthetic_lane_2 in range(8):" in code, code
            assert len(_row_loops(code)) == 2, code


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("_in_place", "a load may read a tensor the nest writes"),
    ],
)
def test_a_kernel_outside_the_proofs_keeps_its_refusal(name: str, reason: str) -> None:
    with pytest.raises(exc.BackendUnsupported, match=reason):
        _render(name, 32, 8)


def test_reduction_fed_partials_lowers_to_single_nest_with_consume_carry() -> None:
    """A carried partial that reads a finalized row reduction (e.g. centered
    rows or RMSNorm backward) lowers to one nest at trip=1 and trip=2, keeping
    its hand-back in the consume pass."""
    for trip in (1, 2):
        rows = _SERIAL_ROWS if trip == 1 else _TILED_ROWS
        code = _render("_reduction_fed_partials", 32, 8, rows=rows, trip=trip)
        assert len(_row_loops(code)) == 1, code
        assert "_lane0" in code, code


def test_a_row_the_vectors_do_not_tile_never_forms_the_nest() -> None:
    """A row that is no whole number of vectors keeps its masked scalar
    lanes, which are no trace-time loop: nothing reaches the single nest."""
    bound = _bind("_mix_order", 100)
    spec = bound.config_spec
    (reduction,) = spec.reduction_block_ids
    config = spec.normalized_config(
        helion.Config(
            block_sizes=[1, 1],
            cute_vector_widths=[
                8 if item.block_ids[0] == reduction else 1
                for item in spec.cute_vector_widths
            ],
            cute_reduction_sequence="scalar",
        )
    )
    with (
        cpu_render_target(reduction_smem_budget_bytes=_SMEM),
        patch.object(split, "_lane_carry_nest", side_effect=AssertionError),
    ):
        code = bound.to_code(config)
    assert "range_constexpr" not in code, code
    assert "< 100" in code, code


# One packed integer per thread: 8, 4 and 2 bytes.
@pytest.mark.parametrize(
    ("threads", "vec", "packet"),
    [(96, 8, "cutlass.Uint64"), (192, 4, "cutlass.Uint32"), (384, 2, "cutlass.Uint16")],
)
def test_a_bool_row_loads_as_byte_packets_under_its_knob(
    threads: int, vec: int, packet: str
) -> None:
    code = _render("_dropout_rows", threads, vec, cute_bool_byte_packets=True)
    (rows,) = _row_loops(code)
    text = ast.unparse(rows)
    assert text.count("cute.arch.load(keep.iterator") == 1, code
    assert f"{packet})" in text, code
    # Each lane keeps the scalar load's compare of its byte against zero.
    assert "& 255) != cutlass.Uint8(0)" in text, code
    assert "keep.layout.stride[2])).load()" not in text, code
    # Off by default: one byte load per element.
    plain = ast.unparse(_row_loops(_render("_dropout_rows", threads, vec))[0])
    assert "cute.arch.load(keep.iterator" not in plain, plain
    assert "keep.layout.stride[2])).load() != cutlass.Uint8(0)" in plain, plain


def test_the_byte_packet_knob_follows_the_vector_row() -> None:
    """A persistent row without a ``reduction_loops`` slot opens the knob on
    its structure; a config whose row runs in scalar lanes turns it off."""
    for hidden in (256, 768):
        bound = _bind("_dropout_rows", hidden)
        spec = bound.config_spec
        assert not spec.reduction_loops.valid_block_ids()
        assert spec.cute_bool_byte_packet_blocks == set(spec.reduction_block_ids)
        assert "cute_bool_byte_packets" in spec._flat_fields()
        on = _vector_row(bound, hidden // 8, 8, cute_bool_byte_packets=True)
        assert on.config["cute_bool_byte_packets"] is True
        assert spec.normalized_config(on) == on
        scalar = spec.normalized_config(
            helion.Config(
                **{**spec.default_config().config, "cute_bool_byte_packets": True}
            )
        )
        assert scalar.config["cute_bool_byte_packets"] is False
    # Without a bool row there is no knob.
    spec = _bind("_mix_order", 256).config_spec
    assert not spec.cute_bool_byte_packet_blocks
    with pytest.raises(exc.InvalidConfig, match="cute_bool_byte_packets requires"):
        spec.normalized_config(
            helion.Config(
                **{**spec.default_config().config, "cute_bool_byte_packets": True}
            )
        )


def _lane_loop_of_rows(
    rows: ast.For, trip: int, constexpr: bool = False
) -> list[ast.For]:
    """The loops over the ``trip`` rows of a tile in the row loop ``rows``."""
    spelled = "cutlass.range_constexpr" if constexpr else "range"
    return [
        node
        for node in ast.walk(rows)
        if isinstance(node, ast.For)
        and ast.unparse(node.target).startswith("lane_")
        and ast.unparse(node.iter) == f"{spelled}({trip})"
    ]


# Two and four rows per trip, on three warps of a row that is no power of
# two, on six and on one.
@pytest.mark.parametrize(
    ("threads", "vec", "trip"), [(96, 8, 2), (192, 4, 4), (32, 8, 2)]
)
def test_a_tile_of_rows_runs_in_the_one_nest(threads: int, vec: int, trip: int) -> None:
    code = _render("_mix_order", threads, vec, rows=_TILED_ROWS, trip=trip)
    assert f"block=({threads}, 1, 1)" in code, code
    (rows,) = _row_loops(code)
    (tile,) = _lane_loop_of_rows(rows, trip)
    text, row = ast.unparse(rows), ast.unparse(tile)
    # One packet per operand and row, as at one row per trip.
    for tensor in ("grad", "weight", "x_hat", "residual"):
        assert row.count(f"cute.arch.load({tensor}.iterator") == 1, code
        assert text.count(f"cute.arch.load({tensor}.iterator") == 1, code
    # The tile's column sums accumulate in each row's load pass ...
    reduce = row.index("_lane_acc_reduced = " if threads > 32 else "warp_reduction")
    assert row.index("_tile_acc_lane_next.append(") < reduce, code
    # ... and reach the partials once per trip, after its rows.
    after = ast.unparse(
        ast.Module(body=rows.body[rows.body.index(tile) + 1 :], type_ignores=[])
    )
    assert "total_lane_next.append(" in after and "_tile_acc" in after, code
    assert "total_lane_next.append(" not in row, code
    assert code.count("partials.iterator") == 2, code


def test_the_lane_unroll_issues_the_loads_of_a_trips_rows_first() -> None:
    code = _render(
        "_mix_order", 96, 8, rows=_TILED_ROWS, trip=_TILED_ROWS, cute_lane_unroll=4
    )
    (rows,) = _row_loops(code)
    loads, compute = (
        ast.unparse(loop)
        for loop in _lane_loop_of_rows(rows, _TILED_ROWS, constexpr=True)
    )
    # The packets the load pass reads, and each row's scale, for all four
    # rows; then the rows, one after another.
    for tensor in ("grad", "weight", "x_hat"):
        assert loads.count(f"cute.arch.load({tensor}.iterator") == 1, code
        assert f"cute.arch.load({tensor}.iterator" not in compute, code
    assert "scale.layout.stride[1])).load()" in loads, code
    assert "_lane_acc" not in loads and ".append(_persistent_branch" in loads, code
    assert "_lane_acc_reduced = " in compute, code
    # The residual's packet follows its row's reductions, with its consumer.
    assert "cute.arch.load(residual.iterator" in compute, code
    # Without the knob the rows stay a rolled loop.
    plain = _render("_mix_order", 96, 8, rows=_TILED_ROWS, trip=_TILED_ROWS)
    assert len(_lane_loop_of_rows(_row_loops(plain)[0], _TILED_ROWS)) == 1, plain
    assert "_lane_unroll_loads" not in plain, plain


def test_row_sums_that_are_only_stored_run_several_rows_per_trip() -> None:
    code = _render("_row_sums", 384, 2, rows=_TILED_ROWS, trip=2, cute_lane_unroll=2)
    (rows,) = _row_loops(code)
    loads, compute = (
        ast.unparse(loop) for loop in _lane_loop_of_rows(rows, 2, constexpr=True)
    )
    assert loads.count("cute.arch.load(") == 3 and "cute.arch.load(" not in compute
    assert compute.count(".store(") == 2, code


@pytest.mark.parametrize(
    ("name", "rows", "reason"),
    [
        # A partial last tile masks its lanes.
        (
            "_mix_order",
            _SERIAL_ROWS,
            "its serial loop does not walk whole tiles of static bounds",
        ),
        ("_stored_tile_sums", _TILED_ROWS, "is no plain assignment"),
        ("_in_place", _TILED_ROWS, "a load may read a tensor the nest writes"),
    ],
)
def test_a_tile_outside_the_proofs_keeps_its_refusal(
    name: str, rows: int, reason: str
) -> None:
    with pytest.raises(exc.BackendUnsupported, match=reason) as declined:
        _render(name, 32, 8, rows=rows, trip=2)
    assert "reduction marker is nested in a different lane owner" in str(declined.value)


def test_dependent_sums_keep_both_lane_carries() -> None:
    # With a tile of four rows the second reduction consumes the first
    # alongside both a per-tile and a running list of column partials.
    code = _render("_dependent_sums", 32, 2, rows=32, trip=4, cute_lane_unroll=4)
    assert "_tile_acc_lane_next.append(" in code
    assert "acc_lane_next.append(acc)" in code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_dependent_sums_match_eager() -> None:
    x = torch.randint(-2, 3, (_SPLITS, 32, 64), device=DEVICE).float()
    bound = _KERNELS["_dependent_sums"].bind((x,))
    z = x - x.sum(-1, keepdim=True)
    t = z * z
    expected = z + t.sum(-1, keepdim=True), t.sum(1)
    for trip in (1, 4):
        config = _vector_row(bound, 32, 2, trip, cute_lane_unroll=trip)
        torch.testing.assert_close(
            bound.compile_config(config)(x), expected, rtol=0, atol=0
        )


@pytest.mark.parametrize(
    ("name", "shape", "vec", "grid"),
    [
        # 96 columns on 256 lanes: the loads take what lies behind a row, and its sums
        # add it.
        ("_sums_of_rows_at_a_range", (5, 3, 96), 8, 1),
        ("_sums_of_rows_of_one_element", (5, 3, 96), 8, 1),
        # 34 columns on 64 lanes, as many as splits, whose last tile is not full: the
        # other lanes store behind ``flat``.
        ("_sums_of_rows_stored_at_a_range", (34, 3, 34), 2, 4),
        # An atomic update, which finds the row's mask here, as a store in this order.
        ("_sums_of_rows_added_at_a_range", (5, 3, 96), 8, 1),
        # The 96 columns are 128 for the sum as well, and its lanes look full.
        ("_sums_of_rows_that_no_slice_has", (5, 3, 96), 4, None),
        # These do fill their lanes, which the code does not tell from the last ones.
        ("_sums_of_rows_at_a_range", (5, 3, 64), 2, 1),
    ],
)
def test_dependent_sums_decline_an_index_of_static_size(
    name: str, shape: tuple[int, int, int], vec: int, grid: int | None
) -> None:
    args = torch.empty(shape), torch.empty(128 * 5 * 3 + 34**3)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS[name]._bind_isolated(args)
        if grid is None:
            config = helion.Config(num_threads=[32], cute_vector_widths=[vec, 1, 1])
        else:
            config = _vector_row(bound, 32, vec, grid=grid)
        with pytest.raises(exc.BackendUnsupported, match="standalone call has side"):
            bound.to_code(config)


def _seeds(bound: BoundKernel) -> list[helion.Config]:
    """The seeds that lay a row on threads of its own: of whole warps, or of a part of one."""
    with bound.env:
        facts = bound.env, bound.host_function.device_ir
        return [
            *(CuteLaneCarryRowHeuristic.get_seed_configs(*facts) or ()),
            *CuteLaneCarryRowHeuristic.short_row_seed_configs(*facts),
        ]


def _layout(bound: BoundKernel, seed: helion.Config) -> tuple[int, int, int, int]:
    """``(threads, vec, rows per trip, lane unroll)`` of a seed."""
    spec = bound.config_spec
    (reduction,) = spec.reduction_block_ids
    return (
        spec.num_threads.config_get(seed.config["num_threads"], reduction),
        spec.cute_vector_widths.config_get(
            seed.config["cute_vector_widths"], reduction
        ),
        seed.config["block_sizes"][1],
        seed.config.get("cute_lane_unroll", 1),
    )


# Rows whole warps of vectors tile, a power of two or not, at every vector
# width one packet holds (2048 columns stop at 16 warps), at one row per trip
# and at each trip the loop's rows divide by.
@pytest.mark.parametrize(
    ("hidden", "rows", "layouts", "trips"),
    [
        (768, _TILED_ROWS, [(96, 8), (192, 4), (384, 2)], [1, 4, 2]),
        (768, _SERIAL_ROWS, [(96, 8), (192, 4), (384, 2)], [1]),
        (256, 2, [(32, 8), (64, 4), (128, 2)], [1, 2]),
        (2048, 8, [(256, 8), (512, 4)], [1, 4, 2]),
    ],
)
def test_the_seeds_plant_the_vector_rows(
    hidden: int, rows: int, layouts: list[tuple[int, int]], trips: list[int]
) -> None:
    bound = _bind("_mix_order", hidden, rows)
    spec = bound.config_spec
    seeds = _seeds(bound)
    assert seeds is not None
    assert [_layout(bound, seed) for seed in seeds] == [
        (threads, vec, trip, trip) for trip in trips for threads, vec in layouts
    ]
    planted = [dict(seed.config) for seed in spec.compiler_seed_configs]
    for seed in seeds:
        assert seed.config["block_sizes"][0] == 1
        assert seed.config.get("cute_unpadded_rows", False) is (hidden == 768)
        assert seed.config["cute_reduction_sequence"] == "scalar"
        assert dict(seed.config) in planted
        # No seed loses a knob to normalization.
        normalized = spec.normalized_config(seed).config
        assert all(normalized[key] == value for key, value in seed.config.items())
    # One seed of each kind renders the single nest: the primary one and the
    # last, a trip of rows where the loop has one.
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        for seed in (seeds[0], seeds[-1]):
            code = bound.to_code(spec.normalized_config(seed))
            threads, _vec, trip, _unroll = _layout(bound, seed)
            assert len(_row_loops(code)) == 1, code
            assert f"block=({threads}, 1, 1)" in code, code
            assert ("_lane_unroll_loads" in code) is (trip > 1), code


@pytest.mark.parametrize(
    ("name", "hidden", "seeded"),
    [
        # Non-warp-multiple rows fall back to warp-rounded trip=1 layouts (32x4, 64x2).
        ("_mix_order", 100, 2),
        # Odd rows no vector width divides get no seed.
        ("_mix_order", 101, 0),
        # The lowering declines in-place nests at every config.
        ("_in_place", 768, 0),
        # Carried partials reading row reductions lower to the single nest.
        ("_reduction_fed_partials", 768, 9),
        # The tile's sums are stored: one row per trip only.
        ("_stored_tile_sums", 768, 3),
        # The rows go to an argument, proven apart from the input.
        ("_into_argument", 768, 9),
        # The lowering does not know where a store with a loaded index goes.  A value that
        # is loaded ahead of the row loop is no index.
        ("_picked_norms", 16, 0),
        ("_picked_splits", 16, 0),
        ("_running_marks", 16, 0),
        ("_scaled_splits", 768, 9),
        # It knows the tiles' own coordinates.
        ("_flat_rows", 768, 9),
        # Packets of a short row need to know where a view of an argument starts.
        ("_absolute_rows", 16, 0),
    ],
)
def test_the_seeds_follow_what_the_lowering_proves(
    name: str, hidden: int, seeded: int
) -> None:
    bound = _bind(name, hidden, _TILED_ROWS)
    seeds = _seeds(bound)
    assert len(seeds) == seeded
    assert {seed.config["block_sizes"][1] for seed in seeds} == (
        {1, 2, 4} if seeded == 9 else {1} if seeded else set()
    )
    if name not in ("_mix_order", "_reduction_fed_partials"):
        with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
            for seed in seeds:
                bound.to_code(bound.config_spec.normalized_config(seed))


def _known_columns(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    splits, rows, hidden = x.shape
    hidden = hl.specialize(hidden)
    norm = torch.empty([splits, rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def test_short_rows_of_a_loop_of_unknown_length_get_no_seed() -> None:
    """No store of it has an address that the lowering knows."""
    x = torch.empty(_SPLITS, _TILED_ROWS, 16)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        for static in (True, False):
            kernel = helion.kernel(
                _known_columns,
                backend="cute",
                static_shapes=static,
                autotune_effort="none",
            )
            assert bool(_seeds(kernel.bind((x,)))) is static


def _summed_splits(
    grad: torch.Tensor, x_hat: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_scaled_rows`` with the partials of all splits summed."""
    splits, rows, hidden = grad.shape
    out = torch.empty_like(grad)
    partial = torch.empty([splits, hidden], dtype=torch.float32, device=grad.device)
    for tile_s in hl.tile(splits):
        acc = hl.zeros([tile_s, hidden], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            g = grad[tile_s, tile_r, :]
            xh = x_hat[tile_s, tile_r, :]
            row_sum = torch.sum(g, dim=-1, keepdim=True)
            row_dot = torch.sum(g * xh, dim=-1, keepdim=True)
            out[tile_s, tile_r, :] = scale[tile_s, tile_r][:, :, None] * (
                (g - row_sum) - xh * row_dot
            )
            acc = acc + torch.sum(g * xh, dim=1)
        partial[tile_s, :] = acc
    return out, partial.sum(0)


def _with_sum(config: dict[str, object], choice: str) -> helion.Config:
    return helion.Config.from_dict(config | {"cute_host_paired_sum": choice})


@pytest.mark.parametrize(("split", "vectors"), [(4, 1), (7, 0)])
def test_short_rows_go_behind_the_seeds_of_other_families(
    split: int, vectors: int
) -> None:
    """One thread that holds the four rows of a split (whose factors are one packet), or
    the default config, both also with the splits summed in the kernel, can be faster."""
    rows = torch.empty(200, split, 2)
    kernel = helion.kernel(
        _summed_splits, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = kernel.bind((rows, rows, torch.empty(200, split)))
    spec, own = bound.config_spec, _seeds(bound)
    vector = _family_seeds(bound, CuteTileVecHeuristic)
    assert len(vector) == vectors
    first = [*vector, spec.default_config()][0].config
    assert spec.compiler_seed_configs == [*vector, _with_sum(first, "epilogue"), *own]
    # Rows of their own have both sums too.
    assert own[:2] == [_with_sum(own[0].config, sum_) for sum_ in ("off", "epilogue")]
    assert not any("cute_host_paired_sum" in seed.config for seed in own[2:])
    for seed in (*vector, _with_sum(first, "epilogue"), *own[:2]):
        _assert_renders(bound, seed)


def test_an_output_that_may_alias_an_input_gets_no_seed() -> None:
    x = torch.randn(_SPLITS, _TILED_ROWS, 768)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS["_into_argument"].bind((x, x))
    assert not _seeds(bound)


@pytest.mark.parametrize(
    "name",
    [
        "_mix_order",
        # That ``out`` is none of the inputs is known from the arguments of the call alone.
        "_mix_order_into",
        # The maximum along a row, and its mean, are the same in any tile of the rows.
        "_row_maxima",
    ],
)
def test_without_a_search_a_loop_over_rows_runs_its_first_seed(name: str) -> None:
    bound = _bind(name, 768, 32, 32)
    spec = bound.config_spec
    seed = spec.compiler_seed_configs[0]
    assert seed.config["block_sizes"] == [1, 1]
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        config = bound._unsearched_default_config()
    assert config == spec.promoted_config(seed)
    # A search starts from the same configs as before.
    assert spec.default_config() == spec.autotune_reference_config() != config


def test_a_block_has_one_row_where_the_first_seed_has_no_code() -> None:
    bound = _bind("_centered_partials", 96, 32, 32)
    spec = bound.config_spec
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        with pytest.raises(exc.BackendUnsupported, match="a partial store"):
            bound.to_code(spec.promoted_config(spec.compiler_seed_configs[0]))
        config = bound._unsearched_default_config()
    assert config == spec.promoted_config(helion.Config(block_sizes=[1, 1]))


def _sums_halved_by_alpha(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The same as ``torch.sum(row, 1) + acc * 0.5``."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    partial = torch.empty([x.size(0), x.size(2)], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row.to(torch.float32), dim=-1)
            acc = torch.add(torch.sum(row, dim=1), acc, alpha=0.5)
        partial[tile_s, :] = acc
    return norm, partial


def _sums_of_a_first_row(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Each tile of a split adds the first row's sum."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    partial = torch.empty([x.size(0), x.size(2)], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row.to(torch.float32), dim=-1)
            acc = acc + torch.sum(x[tile_s, 0, :], dim=-1, keepdim=True)
        partial[tile_s, :] = acc
    return norm, partial


def _sums_of_one_row(x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The sum of a dim of one element, which is no reduction, once for each tile."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    partial = torch.empty_like(state)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            norm[tile_s, tile_r] = torch.sum(x[tile_s, tile_r, :], dim=-1)
            acc = acc + torch.sum(state[tile_s, None, :], dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _sums_read_by_rows(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """A row stores less the partials behind its update."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    partial = torch.empty([x.size(0), x.size(2)], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row.to(torch.float32), dim=-1)
            acc = acc + torch.sum(row, dim=1)
            norm[tile_s, tile_r] = torch.sum(row - acc[:, None, :], dim=-1)
        partial[tile_s, :] = acc
    return norm, partial


def _sums_in_bf16(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """A thousand rows of ones, added one by one, end at 256."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    partial = torch.empty([x.size(0), x.size(2)], dtype=torch.bfloat16, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s, x.size(2)], dtype=torch.bfloat16)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row.to(torch.float32), dim=-1)
            acc = acc + torch.sum(row, dim=1)
        partial[tile_s, :] = acc
    return norm, partial


def _sums_that_wrap(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The int32 sum of four rows of ``2**30`` is 0, and those of each row ``2**32``."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    partial = torch.empty([x.size(0), x.size(2)], dtype=torch.int64, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s, x.size(2)], dtype=torch.int64)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row.to(torch.float32), dim=-1)
            acc = acc + torch.sum(row, dim=1, dtype=torch.int32)
        partial[tile_s, :] = acc
    return norm, partial


def _rows_less_their_sums(x: torch.Tensor) -> torch.Tensor:
    """A tile's sums are carried and read by its rows."""
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            sums = torch.sum(row, dim=1)
            acc = acc + sums
            out[tile_s, tile_r, :] = row - row.sum(-1, True) - sums[:, None, :]
    return out


def _added_maxima(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One maximum for each tile."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    total = torch.empty([x.size(0), x.size(2)], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            acc = acc + torch.amax(row, dim=1)
        total[tile_s, :] = acc
    return norm, total


def _rows_less_their_maxima(x: torch.Tensor) -> torch.Tensor:
    """The maxima of a tile's rows."""
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            most = torch.amax(row, dim=1, keepdim=True)
            out[tile_s, tile_r, :] = row - row.sum(-1, True) - most
    return out


def _rows_times_their_number(x: torch.Tensor) -> torch.Tensor:
    """The size of the tile as a value."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1) * tile_r.block_size
    return norm


def _rows_beside_turned_ones(x: torch.Tensor) -> torch.Tensor:
    """``x[i, j]`` and ``x[j, i]`` in tiles of one element, ``x[i, j]`` twice in one of all."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row * x[tile_r, tile_s, :], dim=-1)
    return norm


def _rows_stored_turned(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Tiles of one element store ``x[i, j]`` at ``[j, i]``, and one of all at ``[i, j]``."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    turned = torch.empty([x.size(1), x.size(0), x.size(2)], device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            turned[tile_r, tile_s, :] = row
    return norm, turned


def _sums_added_turned(x: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    """The same for a sum and an atomic add."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            sums = torch.sum(x[tile_s, tile_r, :], dim=-1)
            norm[tile_s, tile_r] = sums
            hl.atomic_add(total, [tile_r, tile_s], sums)
    return norm


def _rows_at_turned_indices(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """The same for the two indices of a load."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            other = x[index[tile_s, tile_r], index[tile_r, tile_s], 0]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1) + other
    return norm


def _rows_at_a_known_size(x: torch.Tensor) -> torch.Tensor:
    """The trace makes a number of the comparison, for the size that it assumes."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, -1) + ((tile_r.block_size > 2) + 1)
    return norm


def _adds_at_pairs(
    x: torch.Tensor, index: torch.Tensor, state: torch.Tensor
) -> torch.Tensor:
    """Two index tensors pair the splits with the rows of a tile."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            norm[tile_s, tile_r] = torch.sum(x[tile_s, tile_r, :], dim=-1)
            split, row = index[0, tile_s], index[0, tile_r]
            hl.atomic_add(state, [split[None, :], row[None, :]], 1.0)
    return norm


def _adds_beside_their_rows(
    x: torch.Tensor, index: torch.Tensor, state: torch.Tensor
) -> torch.Tensor:
    """Each row adds at the indices of all rows of its tile."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            norm[tile_s, tile_r] = torch.sum(x[tile_s, tile_r, :], dim=-1)
            hl.atomic_add(state, [tile_r, index[tile_s, tile_r]], 1.0)
    return norm


def _adds_at_all_sums(
    x: torch.Tensor, index: torch.Tensor, state: torch.Tensor
) -> torch.Tensor:
    """One index tensor pairs all rows of a tile."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            norm[tile_s, tile_r] = torch.sum(x[tile_s, tile_r, :], dim=-1)
            rows = index[0, tile_r]
            hl.atomic_add(state, [tile_s, 4 * rows[:, None] + rows[None, :]], 1.0)
    return norm


def _maxima_that_wrap(x: torch.Tensor, index: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The int64 maximum of 7 and ``2**32`` is 0 in int32, that of 7 alone is 7."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    most = torch.empty([x.size(0), 96], dtype=torch.int32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s, 96], dtype=torch.int32)
        for tile_r in hl.tile(x.size(1)):
            norm[tile_s, tile_r] = torch.sum(x[tile_s, tile_r, :], dim=-1)
            acc = torch.maximum(acc, torch.amax(index[0, tile_r], dim=0))
        most[tile_s, :] = acc
    return norm, most


def _counted_tiles(x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """The atomic add counts the tiles of a split."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            hl.atomic_add(state, [tile_s, 0], 1.0)
    return norm


def _halved_states(x: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """Each tile of a split halves its state."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            state[tile_s, :] = state[tile_s, :] * 0.5
    return norm


def _adds_of_two_types(
    x: torch.Tensor, index: torch.Tensor, words: torch.Tensor, floats: torch.Tensor
) -> torch.Tensor:
    """A tile adds to the integers for all its rows first, then to the same bytes as floats."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            hl.atomic_add(words, [index[tile_s, tile_r]], 0x3F800000)
            hl.atomic_add(floats, [index[tile_s, tile_r]], 1.0)
    return norm


@pytest.mark.parametrize(
    "fn",
    [
        # What the loop carries changes once for each tile, or a row reads it.
        _decaying_partials,
        _sums_halved_by_alpha,
        _added_maxima,
        _doubled_factor,
        _sums_of_a_first_row,
        _sums_of_one_row,
        _running_rows,
        _sums_read_by_rows,
        # What belongs to a tile goes into its rows, or into the last one's store.
        _two_folds,
        _stored_tile_sums,
        _rows_less_their_sums,
        _rows_less_their_maxima,
        _rows_times_their_number,
        _rows_at_a_known_size,
        # Smaller tiles round more often, or wrap later.
        _sums_in_bf16,
        _sums_that_wrap,
        _maxima_that_wrap,
        # Two tiles cross.
        _rows_beside_turned_ones,
        _rows_stored_turned,
        _sums_added_turned,
        _rows_at_turned_indices,
        _adds_at_pairs,
        _adds_beside_their_rows,
        _adds_at_all_sums,
        # Two tiles, or two rows, may write to one element.
        _counted_tiles,
        _halved_states,
        _adds_of_two_types,
        _picked_norms,
    ],
)
def test_a_loop_whose_values_depend_on_the_tile_keeps_it(
    fn: Callable[..., Any],
) -> None:
    """In the default tile, all 32 rows of a split, ``run[0, :, 0]`` of ``_running_rows``
    is ``[1, 1, 1, ...]`` for ones. Blocks of one row would give ``[1, 2, 3, ...]``."""
    words = torch.empty(64, dtype=torch.int32)
    types = {_sums_in_bf16: torch.bfloat16, _sums_that_wrap: torch.int32}
    values = {
        "x": torch.empty(32, 32, 96, dtype=types.get(fn)),
        "index": torch.empty(32, 32, dtype=torch.int64),
        "state": torch.empty(32, 96),
        "total": torch.empty(32, 32),
        "words": words,
        "floats": words.view(torch.float32),
    }
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        if fn.__name__ in _KERNELS:
            bound = _bind(fn.__name__, 96, 32, 32)
        else:
            names = inspect.signature(fn).parameters
            bound = _kernel(fn).bind([values[name] for name in names])
        device_ir = bound.host_function.device_ir
        host = device_ir.host_function
        assert host is not None
        # (A limit on the sizes, or a loop that keeps no row, would keep it, too.)
        assert not same_rows_in_any_tile(bound.env, device_ir, host)
        assert not cute_lane_carry_rows.unsearched_row_defaults(bound.env, device_ir)
    assert cute_lane_carry_row(bound.config_spec) is not None


def test_a_seed_with_one_thread_for_a_row_is_passed_over() -> None:
    """Beside an atomic add a seed has blocks of 64 splits with 32 rows. They took 1.9 ms
    for a loop that the default config runs in 142 us (GB300)."""

    def counted_norms(
        x: torch.Tensor, index: torch.Tensor, count: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
        partial = torch.empty([x.size(0), x.size(2)], device=x.device)
        for tile_s in hl.tile(x.size(0)):
            acc = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
            for tile_r in hl.tile(x.size(1)):
                row = x[tile_s, tile_r, :]
                norm[tile_s, tile_r] = torch.sum(row, dim=-1)
                acc = acc + torch.sum(row, dim=1)
            partial[tile_s, :] = acc
            hl.atomic_add(count, [index[tile_s]], 1.0)
        return norm, partial

    index = torch.zeros(64, dtype=torch.int64)
    args = torch.empty(64, 32, 128), index, torch.empty(7)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _kernel(counted_norms).bind(args)
        config = bound._unsearched_default_config()
    spec = bound.config_spec
    lane_carry = cute_lane_carry_row(spec)
    assert lane_carry is not None
    seeds = map(spec.promoted_config, spec.compiler_seed_configs)
    # A count of 0 is left to the compiler: the default with its adds in shared memory. The
    # last seed has a thread add up the adds of its 64 splits (``cute_atomic_add_slots``).
    assert [
        spec.num_threads.config_get(seed.num_threads, lane_carry[1], 0)
        for seed in seeds
    ] == [0, 1, 1]
    assert config == spec.promoted_config(helion.Config(block_sizes=[1, 1]))


def test_a_histogram_of_the_columns_keeps_the_default() -> None:
    """Each column adds at an index of its own, and the adds wait for each other."""

    def histogram(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
        for tile_s in hl.tile(x.size(0)):
            for tile_r in hl.tile(x.size(1)):
                row = x[tile_s, tile_r, :]
                norm[tile_s, tile_r] = torch.sum(row, dim=-1)
                hl.atomic_add(count, [row.to(torch.int64)], 1.0)
        return norm

    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _kernel(histogram).bind((torch.empty(32, 32, 96), torch.empty(7)))
        configs = cute_lane_carry_rows.unsearched_row_defaults(
            bound.env, bound.host_function.device_ir
        )
    assert cute_lane_carry_row(bound.config_spec) is not None
    assert not configs


def _only_norms(x: torch.Tensor) -> torch.Tensor:
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            norm[tile_s, tile_r] = torch.sum(x[tile_s, tile_r, :], dim=-1)
    return norm


def _norms_and_their_sums(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A carried value without a column."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    total = torch.empty(x.shape[:1], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            sums = torch.sum(x[tile_s, tile_r, :], dim=-1)
            norm[tile_s, tile_r] = sums
            acc = acc + torch.sum(sums, dim=1)
        total[tile_s] = acc
    return norm, total


def _norms_behind_a_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The loop has nothing to do with the row that is stored ahead of it."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    first = torch.empty([x.size(0), x.size(2)], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        first[tile_s, :] = x[tile_s, 0, :] * 2
        for tile_r in hl.tile(x.size(1)):
            norm[tile_s, tile_r] = torch.sum(x[tile_s, tile_r, :], dim=-1)
    return norm, first


def _norms_beside_their_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            out[tile_s, tile_r, :] = row * 2
    return norm, out


def _norms_in_registered_tiles(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_norms_beside_their_rows`` with eight splits or more in a tile of the grid."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)
    for tile_s in hl.tile(x.size(0), block_size=hl.register_block_size(8, 16)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            out[tile_s, tile_r, :] = row * 2
    return norm, out


def _norms_of_stacked_rows(
    x: torch.Tensor, pointers: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = hl.stacktensor_like(x, pointers[0])[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            out[tile_s, tile_r, :] = row * 2
    return norm, out


def _norms_beside_stacked_rows(x: torch.Tensor, pointers: torch.Tensor) -> torch.Tensor:
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            out = hl.stacktensor_like(x, pointers[0])
            out[tile_s, tile_r, :] = row * 2
    return norm


@pytest.mark.parametrize("fn", [_norms_of_stacked_rows, _norms_beside_stacked_rows])
def test_rows_of_stacked_tensors_keep_the_default(fn: Callable[..., object]) -> None:
    """What lies behind a pointer may be any storage."""
    args = torch.empty(32, 32, 96), torch.empty(1, dtype=torch.uint64)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _kernel(fn).bind(args)
        config = bound._unsearched_default_config()
    assert cute_lane_carry_row(bound.config_spec) is not None
    assert config == bound.config_spec.default_config()


def _norms_beside_a_carried_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Of the row behind the loop only its sum is stored."""
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    total = torch.empty(x.shape[:1], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        acc = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            acc = acc + torch.sum(row, dim=1)
        total[tile_s] = torch.sum(acc * acc, dim=-1)
    return norm, total


@pytest.mark.parametrize(
    ("fn", "keeps"),
    [
        (_only_norms, True),
        (_norms_and_their_sums, True),
        (_norms_behind_a_row, True),
        (_norms_beside_their_rows, False),
        (_norms_beside_a_carried_row, False),
    ],
)
def test_loops_without_a_value_for_each_column_keep_the_default(
    fn: Callable[..., object], keeps: bool
) -> None:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _kernel(fn).bind([torch.empty(32, 32, 96)])
        configs = cute_lane_carry_rows.unsearched_row_defaults(
            bound.env, bound.host_function.device_ir
        )
    assert cute_lane_carry_row(bound.config_spec) is not None
    assert (not configs) is keeps


def _rows_less_their_sums(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
    return out


def _rows_and_their_places(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    place = torch.empty(x.shape[:2], dtype=torch.int64, device=x.device)
    out = torch.empty_like(x)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            place[tile_s, tile_r] = torch.argmax(row, dim=-1)
            out[tile_s, tile_r, :] = row * 2
    return place, out


def _rows_scaled_in_fp64(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            out[tile_s, tile_r, :] = (row.to(torch.float64) * 1.1).to(x.dtype)
    return norm, out


@pytest.mark.parametrize(
    ("fn", "dtype", "slow", "keeps"),
    [
        (_rows_less_their_sums, torch.float64, True, True),
        (_wide_partials, torch.float32, True, True),
        (_rows_and_their_places, torch.float64, True, True),
        (_rows_scaled_in_fp64, torch.float32, True, True),
        (_rows_less_their_sums, torch.float64, False, False),
        (_rows_less_their_sums, torch.int64, True, False),
        (_rows_less_their_sums, torch.float32, True, False),
    ],
)
def test_rows_in_fp64_keep_the_default_where_it_is_slow(
    fn: Callable[..., object], dtype: torch.dtype, slow: bool, keeps: bool
) -> None:
    with (
        patch.object(target_facts, "fp64_is_slow", return_value=slow),
        cpu_render_target(reduction_smem_budget_bytes=_SMEM),
    ):
        bound = _kernel(fn).bind([torch.empty(32, 32, 96, dtype=dtype)])
        configs = cute_lane_carry_rows.unsearched_row_defaults(
            bound.env, bound.host_function.device_ir
        )
    assert (not configs) is keeps


def _rows_less_their_sums_into(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            out[tile_s, tile_r, :] = row - torch.sum(row, dim=-1, keepdim=True)
    return out


_OUT = torch.empty(32, 32, 96)


@pytest.mark.parametrize(
    ("x", "out", "apart"),
    [
        (torch.empty(32, 32, 96), _OUT, False),
        # The splits lie inside of the rows, with a gap behind each.
        (torch.empty(32, 32, 128).transpose(0, 1)[:, :, :96], _OUT, False),
        (torch.empty(32, 32, 192)[:, :, ::2], _OUT, True),
        (torch.empty(96, 32, 32).permute(1, 2, 0), _OUT, True),
        (torch.empty(32, 32, 96), torch.empty(96, 32, 32).permute(1, 2, 0), True),
    ],
)
def test_rows_that_lie_apart_keep_the_default(
    x: torch.Tensor, out: torch.Tensor, apart: bool
) -> None:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _kernel(_rows_less_their_sums_into).bind((x, out))
        configs = cute_lane_carry_rows.unsearched_row_defaults(
            bound.env, bound.host_function.device_ir
        )
    assert (not configs) is apart


def _every_second_column(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    out = torch.empty([*x.shape[:2], x.size(2) // 2], device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, ::2]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            out[tile_s, tile_r, :] = row * 2
    return norm, out


def _columns_by_an_index(
    x: torch.Tensor, columns: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    out = torch.empty([*x.shape[:2], 96], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, columns[:]]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            out[tile_s, tile_r, :] = row * 2
    return norm, out


def _norms_and_added_rows(
    x: torch.Tensor, index: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    norm = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            norm[tile_s, tile_r] = torch.sum(row, dim=-1)
            hl.atomic_add(table, [index[tile_s, tile_r], slice(None)], row)
    return norm


def test_only_slices_without_gaps_leave_the_default() -> None:
    x, index = torch.empty(32, 32, 96), torch.empty(32, 32, dtype=torch.int64)
    columns = torch.empty(96, dtype=torch.int64)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        for fn, args, apart in (
            (_every_second_column, (torch.empty(32, 32, 192),), True),
            (_columns_by_an_index, (torch.empty(32, 32, 192), columns), True),
            (_norms_and_added_rows, (x, index, torch.empty(50, 96)), False),
            (_norms_and_added_rows, (x, index, torch.empty(96, 50).T), True),
        ):
            bound = _kernel(fn).bind(args)
            configs = cute_lane_carry_rows.unsearched_row_defaults(
                bound.env, bound.host_function.device_ir
            )
            assert cute_lane_carry_row(bound.config_spec) is not None
            assert (not configs) is apart


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rows_of_one_warp_summed_in_16_bits_keep_the_default(
    dtype: torch.dtype,
) -> None:
    """32 threads with one value each add the 16-bit values themselves. Those of a longer
    row add in fp32, and a maximum is exact in any type."""

    def less_maximum(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile_s in hl.tile(x.size(0)):
            for tile_r in hl.tile(x.size(1)):
                row = x[tile_s, tile_r, :]
                out[tile_s, tile_r, :] = row - torch.amax(row, dim=-1, keepdim=True)
        return out

    for fn, hidden, keeps in (
        (_rows_less_their_sums, 32, True),
        (_rows_less_their_sums, 33, False),
        (less_maximum, 32, False),
    ):
        with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
            bound = _kernel(fn).bind([torch.empty(32, 32, hidden, dtype=dtype)])
            config = bound._unsearched_default_config()
        assert (config == bound.config_spec.default_config()) is keeps


def test_maxima_over_the_rows_may_have_16_bits() -> None:
    def maxima(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        top = torch.empty(x.shape[:2], dtype=torch.float32, device=x.device)
        most = torch.empty([x.size(0), x.size(2)], dtype=x.dtype, device=x.device)
        for tile_s in hl.tile(x.size(0)):
            acc = hl.full([tile_s, x.size(2)], -1e30, dtype=x.dtype)
            for tile_r in hl.tile(x.size(1)):
                row = x[tile_s, tile_r, :]
                top[tile_s, tile_r] = torch.amax(row.to(torch.float32), dim=-1)
                acc = torch.maximum(acc, torch.amax(row, dim=1))
            most[tile_s, :] = acc
        return top, most

    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _kernel(maxima).bind([torch.empty(32, 32, 96, dtype=torch.bfloat16)])
        config = bound._unsearched_default_config()
    assert config.block_sizes != bound.config_spec.default_config().block_sizes


@pytest.mark.parametrize(
    ("splits", "rows", "hidden", "keeps"),
    [
        # A block of the default has 256 to 480 rows, with 2 threads or more for each.
        (16, 16, 768, True),
        (15, 128, 768, True),
        (1024, 15, 768, True),
        # Rows that do not fill a warp.
        (1024, 128, 31, True),
        # One row of each split has fewer than 1024 columns.
        (16, 128, 63, True),
        (32, 16, 32, False),
        (16, 32, 64, False),
        # Two or three warps with a thread for each column. Where a quarter of them or more
        # is idle, the default stays.
        (32, 16, 33, True),
        (32, 16, 48, True),
        (32, 16, 49, False),
        (16, 32, 72, True),
        (16, 32, 73, False),
        # A thread for each row of 17 in a split.
        (32, 17, 33, False),
        # The default tile of such long rows has but 256 of them.
        (32, 16, 4096, False),
    ],
)
def test_small_loops_keep_the_default(
    splits: int, rows: int, hidden: int, keeps: bool
) -> None:
    bound = _bind("_row_norms", hidden, rows, splits)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        config = bound._unsearched_default_config()
    assert (config == bound.config_spec.default_config()) is keeps


@pytest.mark.parametrize(
    ("fn", "settings"),
    [
        (_norms_beside_their_rows, {}),
        (_known_columns, {}),
        (_known_columns, {"static_shapes": False}),
        (_known_columns, {"disable_autotuner_heuristics": True}),
        (_known_columns, {"autotune_config_overrides": {"cute_lane_unroll": 1}}),
        # The code of the host may read the size of these tiles.
        (_norms_in_registered_tiles, {}),
    ],
)
def test_other_kernels_keep_their_default(
    fn: Callable[..., Any], settings: dict[str, Any]
) -> None:
    """(The first two leave it.)"""
    args = (torch.empty(32, 32, 768),)
    options = {"static_shapes": True, "autotune_effort": "none", **settings}
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = helion.kernel(fn, backend="cute", **options).bind(args)
        config = bound._unsearched_default_config()
    leaves = fn is not _norms_in_registered_tiles and not settings
    assert (config != bound.config_spec.default_config()) is leaves


def test_a_binding_leaves_the_choice_to_the_call() -> None:
    """Its cache key asks for a config, too, to drop guards of tensor descriptors. Which
    arguments share storage is not known yet then, and the first seed would be refused."""
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        args = _args("_mix_order_into", 768, rows=32, splits=32)
        bound = _kernel(_mix_order_into).bind(args)
        spec = bound.config_spec
        facts = bound.env.bound_runtime_input_specialization_results
        with patch.object(bound.env, "bound_runtime_input_specialization_results", {}):
            assert bound._fixed_config_for_td_layout_guards() == spec.default_config()
        assert facts
        config = bound._unsearched_default_config()
    assert config == spec.promoted_config(spec.compiler_seed_configs[0])


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(("name", "hidden"), [("_mix_order", 768), ("_mix_order", 101)])
def test_without_a_search_the_rows_match_eager(name: str, hidden: int) -> None:
    args = _args(name, hidden, DEVICE, rows=32, splits=32)
    _check(_KERNELS[name](*args), _expected(name, args))


def test_an_output_that_is_the_input_is_refused() -> None:
    """Storage the kernel both loads and stores has no proof: the vector-row
    config is refused instead of reordering the accesses, at one row per
    trip and at several."""
    y = torch.randn(_SPLITS, _TILED_ROWS, 256)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS["_into_argument"].bind((y, y))
        for trip in (1, 2):
            with pytest.raises(
                exc.BackendUnsupported, match="a load may read a tensor the nest writes"
            ):
                bound.to_code(_vector_row(bound, 32, 8, trip))


@contextmanager
def _device(
    bound: BoundKernel, num_sm: int | None = None, l2_bytes: int | None = None
) -> Iterator[None]:
    """The compile environment of ``bound`` as on a device of ``num_sm`` SMs
    and ``l2_bytes`` of L2, where given."""
    spec = bound.config_spec
    with ExitStack() as stack:
        stack.enter_context(bound.env)
        if num_sm is not None:
            stack.enter_context(patch.object(spec, "num_sm", num_sm))
        if l2_bytes is not None:
            stack.enter_context(
                patch.object(
                    cute_lane_carry_rows, "_device_l2_bytes", return_value=l2_bytes
                )
            )
        yield


def _one_wave(
    bound: BoundKernel, num_sm: int | None = None, l2_bytes: int | None = None
) -> list[helion.Config]:
    """The one-wave seed of ``bound`` on that device (``_device``)."""
    with _device(bound, num_sm, l2_bytes):
        return CuteLaneCarryOneWaveHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )


def _leads(
    bound: BoundKernel, num_sm: int | None = None, l2_bytes: int | None = None
) -> list[helion.Config]:
    """The one-wave seed of ``bound`` where it is the compiler's pick."""
    with _device(bound, num_sm, l2_bytes):
        return CuteLaneCarryOneWaveHeuristic.lead_seed_configs(
            bound.env, bound.host_function.device_ir
        )


def _stream_policies(bound: BoundKernel, *streams: str) -> list[str]:
    """``load_eviction_policies`` with the read-only load on the slots of the
    named tensors."""
    loads = [fact for fact in bound.config_spec.memory_op_facts if fact.kind == "load"]
    policies = [""] * len(loads)
    for fact in loads:
        if fact.tensor_name in streams:
            policies[cast("int", fact.eviction_index)] = "nc_l2_first"
    return policies


@pytest.mark.parametrize(
    ("hidden", "rows", "num_sm", "minimum"),
    [
        # The five splits, a CTA each, at one CTA per SM, two and three.
        (768, _TILED_ROWS, 148, 1),
        (768, _TILED_ROWS, 3, 2),
        (768, _TILED_ROWS, 2, 3),
        # Five per SM, a searched count, at which the row's 96 threads
        # launch with 136 registers each.
        (768, _TILED_ROWS, 1, 5),
        # 256 threads keep 128 registers at two CTAs per SM, not at three.
        (2048, 8, 3, 2),
        (2048, 8, 2, None),
        # One warp keeps them at five.
        (256, 2, 1, 5),
        # A loop of three rows runs none of its trips at two rows.
        (768, _SERIAL_ROWS, 148, None),
    ],
)
def test_a_grid_of_one_wave_declares_its_ctas_per_sm(
    hidden: int, rows: int, num_sm: int, minimum: int | None
) -> None:
    seeds = _one_wave(_bind("_mix_order", hidden, rows), num_sm)
    assert [seed.config["cute_min_blocks_per_mp"] for seed in seeds] == (
        [] if minimum is None else [minimum]
    )


def test_the_one_wave_seed_is_the_widest_row_at_two_rows_per_trip() -> None:
    bound = _bind("_mix_order", 768, _TILED_ROWS)
    spec = bound.config_spec
    carrier = next(
        seed for seed in _seeds(bound) if _layout(bound, seed) == (96, 8, 2, 2)
    )
    counted = {**carrier.config, "cute_min_blocks_per_mp": 1}
    # The operands a row reduction reads once, bf16 and fp32.  The weight is
    # read again for every row; the residual and the scale feed no reduction.
    policies = _stream_policies(bound, "grad", "x_hat")
    stream_bytes = _SPLITS * _TILED_ROWS * 768 * (2 + 4)
    with patch("torch.version.cuda", "13.0"):
        # Streams an L2 holds stay in it for the kernel that reads them next.
        (resident,) = _one_wave(bound, l2_bytes=stream_bytes)
        (seed,) = _one_wave(bound, l2_bytes=stream_bytes - 1)
    assert dict(resident.config) == counted
    assert dict(seed.config) == {**counted, "load_eviction_policies": policies}
    # No knob is lost to normalization, and the seed renders the one nest
    # with the declared count and the read-only packets.
    normalized = spec.normalized_config(seed)
    assert all(normalized.config[key] == value for key, value in seed.config.items())
    with (
        cpu_render_target(reduction_smem_budget_bytes=_SMEM),
        patch("torch.version.cuda", "13.0"),
    ):
        code = bound.to_code(normalized)
    assert len(_row_loops(code)) == 1, code
    assert "block=(96, 1, 1)" in code, code
    assert "_lane_unroll_loads" in code, code
    assert "._helion_cute_min_blocks_per_mp = 1\n" in code, code
    assert "_cute_load_nc_l2_evict_first_16b(grad.iterator" in code, code
    assert "_cute_load_nc_l2_evict_first_32b(x_hat.iterator" in code, code
    assert "_cute_load_nc_l2_evict_first_32b(residual.iterator" not in code, code
    # A target without the read-only packet load takes the count alone.
    with patch("torch.version.cuda", "12.8"):
        (plain,) = _one_wave(bound, l2_bytes=0)
    assert dict(plain.config) == counted


def test_the_policy_goes_on_the_packets_the_read_only_load_takes() -> None:
    """384 columns tile whole warps at four columns per thread at most: the
    fp32 stream loads 16-byte packets and takes the policy, the bf16 one
    8-byte packets, which the read-only load does not take."""
    bound = _bind("_mix_order", 384, _TILED_ROWS)
    spec = bound.config_spec
    with patch("torch.version.cuda", "13.0"):
        (seed,) = _one_wave(bound, num_sm=3, l2_bytes=0)
    assert _layout(bound, seed) == (96, 4, 2, 2)
    assert seed.config["load_eviction_policies"] == _stream_policies(bound, "x_hat")
    with (
        cpu_render_target(reduction_smem_budget_bytes=_SMEM),
        patch("torch.version.cuda", "13.0"),
    ):
        code = bound.to_code(spec.normalized_config(seed))
    assert "_cute_load_nc_l2_evict_first_16b(x_hat.iterator" in code, code
    assert code.count("_cute_load_nc_l2_evict_first") == 2, code
    # At two columns per thread no stream's packet takes it.
    narrow = _bind("_mix_order", 64, _TILED_ROWS)
    with patch("torch.version.cuda", "13.0"):
        (seed,) = _one_wave(narrow, num_sm=3, l2_bytes=0)
    assert _layout(narrow, seed) == (32, 2, 2, 2)
    assert "load_eviction_policies" not in seed.config


def _bind_with(name: str, *replaced: tuple[int, torch.Tensor]) -> BoundKernel:
    """The kernel of ``_bind(name, 768, _TILED_ROWS)``, with each ``(position,
    tensor)`` of ``replaced`` as its argument there, as a device of five SMs
    binds it: a CTA per SM of the five splits, where the seed leads once its
    streams load packets."""
    args = list(_args(name, 768, rows=_TILED_ROWS))
    for position, tensor in replaced:
        args[position] = tensor
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM, num_sm=_SPLITS):
        return _KERNELS[name]._bind_isolated(tuple(args))


# The bytes of one fp32 operand of the grid's rows of 768 columns.
_STREAM_BYTES = _SPLITS * _TILED_ROWS * 768 * 4


@pytest.mark.parametrize("case", ["splits", "element", "loads"])
def test_the_l2_bound_counts_what_the_kernel_reads_of_a_stream(case: str) -> None:
    """The streams exceed L2 where what the kernel reads of them does,
    whatever the operands hold beyond that."""
    if case == "splits":
        # Four times the grid's splits: the kernel reads the first five.
        bound = _bind_with(
            "_mix_order", (2, torch.zeros(4 * _SPLITS, _TILED_ROWS, 768))
        )
        read = _STREAM_BYTES // 2 + _STREAM_BYTES
        packets: tuple[str, ...] = ("grad", "x_hat")
    elif case == "element":
        # One element per row, which every column reads, of as many splits:
        # one element for each row of the grid, and no packet.
        bound = _bind_with("_mix_order", (2, torch.zeros(4 * _SPLITS, _TILED_ROWS, 1)))
        read = _STREAM_BYTES // 2 + _SPLITS * _TILED_ROWS * 4
        packets = ("grad",)
    else:
        # Both planes of the one operand, one element per row of the
        # column, rows of 768 of the 776 the shifted operand holds, five of
        # the six splits of the later one, and the rows of the operand that
        # two loads read once: no more than it holds.
        bound = _bind_with("_odd_streams")
        read = 7 * _STREAM_BYTES + _SPLITS * _TILED_ROWS * 4
        packets = ("planes", "grad")
    with patch("torch.version.cuda", "13.0"):
        (resident,) = _one_wave(bound, l2_bytes=read)
        (seed,) = _one_wave(bound, l2_bytes=read - 1)
    assert "load_eviction_policies" not in resident.config
    assert seed.config["load_eviction_policies"] == _stream_policies(bound, *packets)


@pytest.mark.parametrize("case", ["row stride", "base", "dtype", "element", "odd"])
def test_a_stream_loaded_element_by_element_takes_no_policy_and_no_lead(
    case: str,
) -> None:
    """Streams whose 16 or 32 bytes per thread the nest does not load as one
    packet: the seed keeps its count, names the policy on the other streams
    and is no lead, at bind as afterwards."""
    shape = (_SPLITS, _TILED_ROWS, 768)
    name, packets = "_mix_order", ("grad",)
    elements: tuple[str, ...] = ("x_hat",)
    if case == "row stride":
        # Rows 769 elements apart start off a packet of eight.
        replaced = (2, torch.zeros(_SPLITS, _TILED_ROWS, 769)[..., :768])
    elif case == "base":
        # A view one element into its storage starts off a packet too.
        replaced = (2, torch.zeros(_SPLITS * _TILED_ROWS * 768 + 1)[1:].view(shape))
    elif case == "dtype":
        # An int16 row is 16 bytes per thread that the nest's vectorizer
        # has no packet for.
        name, packets, elements = "_row_sums", ("grad_weighted", "x_hat"), ("grad",)
        replaced = (2, torch.zeros(shape, dtype=torch.int16))
    elif case == "element":
        # One element per row, rows eight elements apart: a layout of
        # packets that holds none.
        replaced = (2, torch.zeros(_SPLITS, _TILED_ROWS, 8)[..., :1])
    else:
        # A masked load, one column of a row, a row from its fifth element
        # on, a gathered row and the row of a computed split, beside two
        # loads of whole rows of one operand.
        name, packets = "_odd_streams", ("planes", "grad")
        elements = ("masked", "column", "shifted", "gathered", "later")
        replaced = None
    bound = _bind_with(name, *([] if replaced is None else [replaced]))
    spec = bound.config_spec
    with patch("torch.version.cuda", "13.0"):
        (seed,) = _one_wave(bound, l2_bytes=0)
        assert _leads(bound, l2_bytes=0) == []
    assert _layout(bound, seed) == (96, 8, 2, 2)
    assert seed.config["cute_min_blocks_per_mp"] == 1
    assert seed.config["load_eviction_policies"] == _stream_policies(bound, *packets)
    # The bind planted it without the mark (and, on the CPU's modelled L2,
    # without the policy).
    assert spec.autotuner_heuristics[-1] == "cute_lane_carry_one_wave"
    assert dict(spec.compiler_seed_configs[-1].config) == {
        key: value
        for key, value in seed.config.items()
        if key != "load_eviction_policies"
    }
    assert spec.autotuner_lead_seeds == []
    # What the gate reads is what the lowering does: the other streams load
    # read-only packets and these their elements.
    with (
        cpu_render_target(reduction_smem_budget_bytes=_SMEM),
        patch("torch.version.cuda", "13.0"),
    ):
        code = bound.to_code(spec.normalized_config(seed))
    for stream in packets:
        assert f"b({stream}.iterator" in code, code
    for operand in elements:
        assert f"({operand}.iterator" in code, code
        assert f"b({operand}.iterator" not in code, code
        assert f"cute.arch.load({operand}.iterator" not in code, code


def test_a_seed_the_space_does_not_hold_is_not_planted() -> None:
    bound = _bind("_mix_order", 768, _TILED_ROWS)
    assert len(_one_wave(bound)) == 1
    with patch.object(
        bound.config_spec,
        "normalized_config",
        side_effect=exc.InvalidConfig("pinned"),
    ):
        assert _one_wave(bound) == []
        assert _leads(bound) == []


def test_the_one_wave_seed_is_appended_behind_the_seeds_the_kernel_had() -> None:
    bound = _bind("_mix_order", 768, _TILED_ROWS)
    spec = bound.config_spec
    (seed,) = _one_wave(bound)
    rows = _seeds(bound)
    assert rows is not None
    # Appended: the seeds ahead of it are the ones the kernel had (beside those
    # of the resident families), and the config it runs with untuned declares no
    # count.
    planted = [dict(seed.config) for seed in spec.compiler_seed_configs]
    assert planted[-1] == dict(seed.config)
    assert [
        config for config in planted if config["cute_reduction_schedule"] == "scalar"
    ] == [*(dict(row.config) for row in rows), dict(seed.config)]
    assert spec.autotuner_heuristics == [
        "cute_resident_reduction",
        "cute_lane_carry_row",
        "cute_lane_carry_one_wave",
    ]
    assert spec.default_config().config["cute_min_blocks_per_mp"] == 0
    assert not any(spec.default_config().config["load_eviction_policies"])
    # Five CTAs on the modelled 148 SMs: no search times it ahead of the rest.
    assert spec.autotuner_lead_seeds == []


@pytest.mark.parametrize(
    ("hidden", "num_sm", "leads"),
    [
        # A CTA per SM or more, in 16-byte bf16 and 32-byte fp32 packets.
        (768, 5, True),
        (768, 2, True),
        # Fewer CTAs than SMs.
        (768, 6, False),
        # 8-byte bf16 packets, and 4- and 8-byte ones.
        (384, 3, False),
        (64, 3, False),
    ],
)
def test_the_one_wave_seed_leads_where_it_was_timed(
    hidden: int, num_sm: int, leads: bool
) -> None:
    bound = _bind("_mix_order", hidden, _TILED_ROWS)
    (seed,) = _one_wave(bound, num_sm)
    assert _leads(bound, num_sm) == ([seed] if leads else [])


def test_a_bind_on_fewer_sms_marks_the_one_wave_seed_as_the_lead() -> None:
    """The kernel of five splits as a device of three SMs binds it: the seed
    declares two CTAs per SM and is the seed a search times first."""
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM, num_sm=3):
        bound = _KERNELS["_mix_order"]._bind_isolated(
            _args("_mix_order", 768, rows=_TILED_ROWS)
        )
    spec = bound.config_spec
    (seed,) = _one_wave(bound)
    assert seed.config["cute_min_blocks_per_mp"] == 2
    assert dict(spec.compiler_seed_configs[-1].config) == dict(seed.config)
    assert spec.autotuner_lead_seeds == [seed]


@pytest.mark.parametrize(
    "name",
    [
        # The tile's sums are stored: one row per trip only.
        "_stored_tile_sums",
        # The lowering declines the kernel at every config.
        "_in_place",
        # No row is reduced inside the loop.
        "_reduced_behind",
    ],
)
def test_a_kernel_without_two_rows_per_trip_gets_no_one_wave_seed(name: str) -> None:
    bound = _bind(name, 768, _TILED_ROWS)
    spec = bound.config_spec
    assert _one_wave(bound) == []
    assert _leads(bound) == []
    assert "cute_lane_carry_one_wave" not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == []


def test_an_empty_grid_binds_without_a_one_wave_seed() -> None:
    """A grid of no splits has no CTAs per SM to declare: the kernel binds
    with the rows' seeds alone."""
    args = tuple(arg[:0] for arg in _args("_row_sums", 768, rows=_TILED_ROWS))
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS["_row_sums"].bind(args)
    spec = bound.config_spec
    assert spec.autotuner_heuristics == [
        "cute_resident_reduction",
        "cute_lane_carry_row",
    ]
    assert len(_seeds(bound)) == 9
    assert _one_wave(bound) == []
    assert "config_num_sm" not in bound.env.compiler_fact_specialization_facts


@pytest.mark.parametrize(
    ("name", "rows", "keyed"),
    [
        ("_mix_order", _TILED_ROWS, True),
        # None of the loop's trips runs two rows: no seed on any device.
        ("_mix_order", _SERIAL_ROWS, False),
        # The rows' structure, which the lowering declines.
        ("_in_place", _TILED_ROWS, False),
        # No row is reduced inside the loop.
        ("_reduced_behind", _TILED_ROWS, False),
    ],
)
def test_the_binding_is_keyed_on_the_sm_count_where_the_seed_follows_it(
    name: str, rows: int, keyed: bool
) -> None:
    """The declared count follows the SM count, so a kernel that takes the
    seed on some device binds again on a device with another count (at one
    SM this one gets none), and no other kernel does."""
    bound = _bind(name, 768, rows)
    if name == "_in_place":
        assert search_surface.cute_lane_carry_row(bound.config_spec) is not None
    assert ("config_num_sm" in bound.env.compiler_fact_specialization_facts) is keyed


def test_disabled_heuristics_leave_the_sm_count_out_of_the_key() -> None:
    """With the heuristics disabled nothing is seeded, so the binding of a
    kernel that takes the one-wave seed otherwise does not follow the SM
    count."""
    assert "config_num_sm" in (
        _bind("_mix_order", 768, _TILED_ROWS).env.compiler_fact_specialization_facts
    )
    kernel = helion.kernel(
        _mix_order,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        disable_autotuner_heuristics=True,
    )
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = kernel.bind(_args("_mix_order", 768, rows=_TILED_ROWS))
    assert bound.config_spec.compiler_seed_configs == []
    assert "config_num_sm" not in bound.env.compiler_fact_specialization_facts


def test_the_rows_knobs_open_on_the_structure() -> None:
    """``cute_unpadded_rows`` and ``cute_lane_unroll`` are searched on the
    row's structure, whatever its length and the loop's: the search space is
    the same at every extent."""
    fingerprints = set()
    for hidden, rows in ((768, _SERIAL_ROWS), (768, _TILED_ROWS), (100, 6), (1536, 2)):
        spec = _bind("_mix_order", hidden, rows).config_spec
        fields = spec._flat_fields()
        assert fields["cute_unpadded_rows"].search_choices == (False, True)
        assert len(fields["cute_lane_unroll"].search_choices) > 1
        fingerprints.add(spec.structural_fingerprint())
    assert len(fingerprints) == 1
    # A power-of-two row has no unpadded layout: the knob is searched there
    # too, and normalizes off.
    bound = _bind("_mix_order", 256, _TILED_ROWS)
    spec = bound.config_spec
    assert spec._flat_fields()["cute_unpadded_rows"].search_choices == (False, True)
    config = _vector_row(bound, 32, 8, cute_unpadded_rows=True)
    assert config.config["cute_unpadded_rows"] is False


def test_a_row_reduced_behind_the_loop_is_no_carry_row() -> None:
    """The structure is a row reduced inside the device loop.  A kernel of
    the same blocks whose loop only carries values, reduced behind it, is
    none: no knob opens on it, no seed is planted and its loop tile keeps a
    vector width under a vector row (a power-of-two row has no
    ``reduction_loops`` slot there either, so only the loop that holds the
    reduction tells the two apart)."""
    for hidden in (256, 768):
        inside = _bind("_mix_order", hidden, _TILED_ROWS).config_spec
        (reduction,) = inside.reduction_block_ids
        assert reduction in inside.cute_innermost_loop_reduction_blocks
        assert search_surface.cute_lane_carry_row(inside) is not None
        behind = _bind("_reduced_behind", hidden, _TILED_ROWS).config_spec
        (reduction,) = behind.reduction_block_ids
        assert reduction not in behind.cute_innermost_loop_reduction_blocks
        assert search_surface.cute_lane_carry_row(behind) is None
        fields = behind._flat_fields()
        assert fields["cute_unpadded_rows"].search_choices == (False,)
        assert fields["cute_lane_unroll"].search_choices == (1,)
        assert "cute_lane_carry_row" not in behind.autotuner_heuristics
    spec = _bind("_reduced_behind", 256, _TILED_ROWS).config_spec
    (reduction,) = spec.reduction_block_ids
    _grid_tile, row_tile = (item.block_ids[0] for item in spec.block_sizes)
    widths = _per_block(spec.cute_vector_widths, {reduction: 8, row_tile: 4}, 1)
    config = spec.normalized_config(
        helion.Config(
            block_sizes=[1, 4],
            num_threads=_per_block(spec.num_threads, {reduction: 32}, 1),
            cute_vector_widths=widths,
        )
    )
    assert config.config["cute_vector_widths"] == widths


def test_a_threaded_sequence_runs_scalar_where_no_tile_holds_its_lanes() -> None:
    """``reload`` and ``resident`` need a tile of two warps' elements: on a
    loop of a few rows no config compiles them, and they normalize to
    ``scalar`` (in a config, and in a flat row after a shrink)."""
    spec = _bind("_mix_order", 768, _TILED_ROWS).config_spec
    for sequence in ("reload", "resident"):
        config = spec.normalized_config(
            helion.Config(
                **{**spec.default_config().config, "cute_reduction_sequence": sequence}
            )
        )
        assert config.config["cute_reduction_sequence"] == "scalar"
    bounded = spec.normalized_config(
        helion.Config(
            **{**spec.default_config().config, "cute_reduction_sequence": "bounded"}
        )
    )
    assert bounded.config["cute_reduction_sequence"] == "bounded"
    assert sequence_tile_holds_warp_lanes([4, 64])
    assert sequence_tile_holds_warp_lanes([None])
    assert not sequence_tile_holds_warp_lanes([4, 32])
    assert not sequence_tile_holds_warp_lanes([])
    with _bind("_mix_order", 768, _TILED_ROWS).env:
        generation = ConfigGeneration(spec)
        flat = generation.default_flat()
        (index,), _ = generation._key_to_flat_indices["cute_reduction_sequence"]
        flat[index] = "resident"
        generation.extension.repair_flat_config(flat)
        assert flat[index] == "scalar"


def test_seeds_that_never_compile_on_the_nest_are_not_planted() -> None:
    """A vector of the row loop's tile on several threads puts the row's
    lanes around the tile's: that family seeds no nest where it cannot
    compile, and every seed of the others does."""
    bound = _bind("_mix_order", 2048, 8)
    spec = bound.config_spec
    assert spec.cute_resident_reduction_blocks == set(spec.reduction_block_ids)
    assert "cute_reduction_schedule" in spec._flat_fields()
    assert spec.autotuner_heuristics == [
        "cute_resident_reduction",
        "cute_lane_carry_row",
        "cute_lane_carry_one_wave",
    ]
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        for seed in spec.compiler_seed_configs:
            bound.to_code(spec.normalized_config(seed))
    # A row longer than a CTA's threads always walks lanes; a shorter one
    # only beside enough threads of the tile.
    assert _row_lanes_hold_tile(spec, 1)
    wide = _bind("_mix_order", 768, _TILED_ROWS).config_spec
    assert _row_lanes_hold_tile(wide, 2) and not _row_lanes_hold_tile(wide, 1)
    assert not _row_lanes_hold_tile(_bind("_mix_order", 256, 2).config_spec, 4)


def _packet_rows(
    device: torch.device | str = "cpu", rows: int = _TILED_ROWS
) -> tuple[torch.Tensor, ...]:
    """Arguments of ``_mix_order_into``: rows of 4 columns, and one split more than a
    warp holds of them."""
    generator = torch.Generator().manual_seed(0)
    splits, hidden = 33, 4
    grad, x_hat = torch.randn(2, splits, rows, hidden, generator=generator).to(device)
    return (
        grad.to(torch.bfloat16),
        torch.randn(hidden, generator=generator).to(device),
        x_hat,
        torch.empty(splits, rows, hidden, device=device),
        torch.empty(splits, hidden, device=device),
    )


def test_one_thread_holds_a_row_of_one_packet() -> None:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS["_mix_order_into"].bind(_packet_rows())
    seeds = _seeds(bound)
    assert {_layout(bound, seed)[:2] for seed in seeds} == {(1, 4), (2, 2)}
    seed = next(seed for seed in seeds if _layout(bound, seed) == (1, 4, 4, 4))
    assert seed.config["num_threads"] == [32, 1, 1]
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        code = bound.to_code(bound.config_spec.normalized_config(seed))
    assert "block=(32, 1, 1)" in code, code
    # No other thread has a part of the row.
    assert "warp_reduction_sum" not in code, code


def _long_split_seeds(bound: BoundKernel) -> list[helion.Config]:
    """The seeds that give the threads to the rows of one split."""
    return [seed for seed in _seeds(bound) if seed.config["num_threads"][1] != 1]


@pytest.mark.parametrize(
    ("rows", "layouts"),
    [
        # Fewer than the threads that a warp has for the rows.
        (4, []),
        (8, [([1, 8], 8)]),
        # Four rows a thread and trip on one warp, two on four of them; sixteen
        # have more threads than there are rows.
        (100, [([1, 32], 8), ([1, 64], 32)]),
        (300, [([1, 32], 8), ([1, 128], 32), ([1, 256], 128)]),
    ],
)
def test_the_rows_of_a_long_split_share_its_threads(
    rows: int, layouts: list[tuple[list[int], int]]
) -> None:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS["_mix_order_into"].bind(_packet_rows(rows=rows))
        seeds = _long_split_seeds(bound)
        assert [
            (seed.config["block_sizes"], seed.config["num_threads"]) for seed in seeds
        ] == [(blocks, [1, threads, 4]) for blocks, threads in layouts]
        for seed, (_, threads) in zip(seeds, layouts, strict=True):
            code = bound.to_code(bound.config_spec.normalized_config(seed))
            assert f"block=(4, {threads}, 1)" in code, code
    # A row that whole warps hold has no such seed.
    assert _long_split_seeds(_bind("_mix_order_into", 128, _TILED_ROWS)) == []


# ``_row_norms`` stores one element of each row, ``_scaled_rows`` a slice.  A warp takes
# 16, 8 or 4 splits of 2, 4 or 8 threads, where there are as many, and the last tile of 5 or
# 12 splits is partly empty.
@pytest.mark.parametrize(
    ("name", "splits", "trips"),
    [
        ("_scaled_rows", 5, {(4, 1), (4, 4), (8, 1), (8, 4)}),
        ("_row_norms", 5, {(4, 1), (8, 1)}),
        ("_kept_norms", 5, {(4, 1), (8, 1)}),
        ("_row_norms", 12, {(2, 1), (4, 1), (8, 1), (8, 4)}),
        ("_row_norms", 8, {(4, 1), (4, 4), (8, 1), (8, 4)}),
        # The check of an index tensor and a mask are branches, and one of a row's threads
        # makes an update of one element.
        ("_flat_norms", 8, {(4, 1), (8, 1)}),
        ("_masked_norms", 8, {(4, 1), (8, 1)}),
        ("_counted_norms", 8, {(4, 1), (8, 1)}),
    ],
)
def test_several_rows_a_trip_need_a_store_without_a_branch(
    name: str, splits: int, trips: set[tuple[int, int]]
) -> None:
    rows = torch.empty(splits, 4, 16)
    args = (rows, rows, torch.empty(splits, 4)) if name == "_scaled_rows" else (rows,)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS[name].bind(args)
        spec = bound.config_spec
        seeds = _seeds(bound)
        layouts = {
            _layout(bound, seed)[::2]
            for seed in seeds
            if seed.config["num_threads"][1] == 1
        }
        assert {(threads, trip) for threads, trip in layouts if trip != 2} == trips
        for seed in seeds:
            bound.to_code(spec.normalized_config(seed))


@pytest.mark.parametrize("name", ["_row_norms", "_kept_norms", "_flat_norms"])
def test_a_thread_has_one_row_at_a_time_beside_a_store_of_its_sum(name: str) -> None:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS[name].bind((torch.empty(40, 100, 4),))
        seeds = _long_split_seeds(bound)
        assert [
            (seed.config["block_sizes"], seed.config["num_threads"]) for seed in seeds
        ] == [([1, 8], [1, 8, 4]), ([1, 32], [1, 32, 4])]
        for seed in seeds:
            bound.to_code(bound.config_spec.normalized_config(seed))


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(("splits", "rows"), [(5, 12), (8, 12), (40, 100)])
def test_a_short_row_and_the_store_of_its_sum_match_eager(
    splits: int, rows: int
) -> None:
    generator = torch.Generator().manual_seed(splits)
    x = torch.randn(splits, rows, 16, generator=generator).to(DEVICE)
    bound = _KERNELS["_row_norms"].bind((x,))
    seeds = _seeds(bound)
    assert len(seeds) >= 4
    for seed in seeds:
        _check(
            bound.compile_config(bound.config_spec.normalized_config(seed))(x),
            ((x * x).sum(-1), x.sum(1)),
        )


@pytest.mark.cuda
@skipIfNotCUDA()
def test_the_rows_of_a_long_split_match_eager() -> None:
    # 100 rows, 32 or 64 a trip: the last trip is not full.
    args = _packet_rows(DEVICE, rows=100)
    bound = _KERNELS["_mix_order_into"].bind(args)
    seeds = _long_split_seeds(bound)
    assert len(seeds) == 2
    grad, weight, x_hat, out, partial = args
    gw = grad.float() * weight
    for seed in seeds:
        out.fill_(7.0)
        partial.fill_(7.0)
        bound.compile_config(bound.config_spec.normalized_config(seed))(*args)
        _check(
            (out, partial),
            (gw - x_hat * (gw * x_hat).sum(-1, keepdim=True), gw.sum(1)),
        )


@pytest.mark.parametrize(("hidden", "vec"), [(16, 2), (32, 4)])
def test_one_warp_holds_several_independent_carries(hidden: int, vec: int) -> None:
    bound = _bind("_mix_order_into", hidden, _TILED_ROWS)
    spec = bound.config_spec
    others = _long_split_seeds(bound)
    seeds = [seed for seed in _seeds(bound) if seed not in others]
    assert seeds
    assert _one_wave(bound) == []
    for seed in seeds:
        threads, width, trip, unroll = _layout(bound, seed)
        assert trip == unroll
        splits = seed.config["block_sizes"][0]
        assert threads * width == hidden
        assert 1 < threads < 32 and splits * threads == 32
        assert seed.config["num_threads"] == [splits, 1, threads]
    seed = next(s for s in seeds if _layout(bound, s) == (8, vec, 4, 4))
    assert seed.config in [s.config for s in spec.compiler_seed_configs]
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        code = bound.to_code(spec.normalized_config(seed))
    assert "block=(8, 4, 1)" in code
    assert "threads_in_group=8" in code
    assert len(_row_loops(code)) == 1
    # What the host code allocates is as good as an argument, unless it reads where the
    # argument starts.
    assert _seeds(_bind("_mix_order", hidden, _TILED_ROWS))
    assert not _seeds(_bind("placed_rows", hidden, _TILED_ROWS))
    # A sum over the partials behind the loop has no layout here.
    assert not _seeds(_bind("_centered_partials", hidden, _TILED_ROWS))


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("threads", [8, 1])
def test_subwarp_carries_do_not_mix_the_last_partial_grid_tile(threads: int) -> None:
    # The last grid tile holds one split: five of 8 threads each, or 33 of one.
    if threads == 8:
        args = list(_args("_mix_order_into", 32, DEVICE, rows=8))
    else:
        args = list(_packet_rows(DEVICE))
    args[2] = args[2].transpose(0, 1).contiguous().transpose(0, 1)
    bound = _KERNELS["_mix_order_into"].bind(tuple(args))
    layout = (threads, 4, 4, 4)
    seed = next(s for s in _seeds(bound) if _layout(bound, s) == layout)
    config = bound.config_spec.normalized_config(seed)
    bound.compile_config(config)(*args)
    grad, weight, x_hat, out, partial = args
    gw = grad.float() * weight
    _check(
        (out, partial),
        (gw - x_hat * (gw * x_hat).sum(-1, keepdim=True), gw.sum(1)),
    )


def _family_seeds(
    bound: BoundKernel, family: type[AutotunerHeuristic]
) -> list[helion.Config]:
    """The seeds that ``family`` has for the kernel."""
    assert bound.host_function is not None
    with bound.env:
        device_ir = bound.host_function.device_ir
        assert family.is_eligible(bound.env, device_ir)
        seeds = family.get_seed_configs(bound.env, device_ir)
        if seeds is None:
            seeds = [family.get_seed_config(bound.env, device_ir)]
    return [seed for seed in seeds if seed is not None]


def _assert_renders(bound: BoundKernel, seed: helion.Config) -> None:
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound.to_code(bound.config_spec.normalized_config(seed))


@pytest.mark.parametrize(
    ("rows", "families"),
    [
        (
            128,
            (
                CuteTileVecHeuristic,
                CuteTileVecWarpReduceHeuristic,
                CuteTileVecWarpPerRowHeuristic,
                CuteResidentMultiRowHeuristic,
                CuteResidentSequenceHeuristic,
                CuteBoundedLoopCacheHeuristic,
            ),
        ),
        (1024, (CuteResidentRowHeuristic, CuteResidentRowWideClusterHeuristic)),
    ],
)
def test_no_family_spreads_the_rows_that_their_loop_sums(
    rows: int, families: tuple[type[AutotunerHeuristic], ...]
) -> None:
    """These families give each of several threads several rows of a device
    loop's tile. The backend refuses that where the loop reduces its tile
    beside each row, however short the row. Where it only stores the sums of
    the rows, the threads of a row have to fit beside them."""
    stored = _bind("_stored_row_sums", 4, rows)
    wide = _bind("_stored_row_sums", 64, rows)
    summed = _bind("_summed_rows", 4, rows)
    seeds = []
    for family in families:
        assert not _family_seeds(wide, family), family.name
        assert not _family_seeds(summed, family), family.name
        seed = _family_seeds(stored, family)[0]
        # Two families may seed one config.
        if seed not in seeds:
            seeds.append(seed)
    for seed in seeds:
        _assert_renders(stored, seed)


_TILE_SUM_REFUSED = "vector lane loop's own block left in the loop"
_ROW_SUM_REFUSED = "nested in a different lane owner"


@pytest.mark.parametrize(
    ("name", "hidden", "family", "refusal"),
    [
        # The tile is summed on the side for tiles of one row.
        ("_branched_sums", 4, CuteTileVecHeuristic, None),
        # Each row is summed on both sides, and its threads do not fit.
        ("_branched_sums", 64, CuteTileVecHeuristic, _ROW_SUM_REFUSED),
        # As before, but no row is summed on the side of the seed.
        ("_lone_rows_summed", 64, CuteTileVecHeuristic, None),
        # The rows are summed if they have more than 32 values.
        ("_wide_rows_summed", 4, CuteTileVecHeuristic, None),
        # The program makes this test, so CuTe emits the sum.
        ("_first_row_summed", 4, CuteTileVecHeuristic, _TILE_SUM_REFUSED),
        # The seed asks for 128 rows, and the tile holds 256 or more.
        (
            "_large_tiles_summed",
            4,
            CuteTileVecWarpReduceHeuristic,
            _TILE_SUM_REFUSED,
        ),
    ],
)
def test_the_sums_that_a_seed_runs_decide(
    name: str,
    hidden: int,
    family: type[AutotunerHeuristic],
    refusal: str | None,
) -> None:
    """A config runs one side of a branch on a tile's or a row's size, and CuTe
    emits no other."""
    bound = _bind(name, hidden, 512)
    with patch.object(cute_seeds, "_row_refuses_tile_threads", return_value=False):
        seeds = _family_seeds(bound, family)
    if refusal is None:
        assert _family_seeds(bound, family) == seeds
        _assert_renders(bound, seeds[0])
    else:
        assert not _family_seeds(bound, family)
        with pytest.raises(exc.BackendUnsupported, match=refusal):
            _assert_renders(bound, seeds[0])


def test_the_threads_that_a_seed_asks_for_count() -> None:
    """A tile of the grid has eight splits here. Four threads take them two by
    two, and a row of eight values still gets eight threads beside them and
    the 32 of the loop: 4 * 32 * 8 = 1024. A thread per split leaves four."""
    args = torch.empty(16, 128, 8), torch.empty(16, 128)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS["_large_grid_tiles"].bind(args)
    (seed,) = _family_seeds(bound, CuteResidentMultiRowHeuristic)
    _assert_renders(bound, seed)
    assert not _family_seeds(bound, CuteTileVecHeuristic)


@pytest.mark.parametrize("period", [3, 4])
def test_rows_behind_a_remainder_index_are_spread_one_by_one(period: int) -> None:
    """``weight[r % 4]`` would load packets of four rows, which a loop that
    sums them does not take. ``weight[r % 3]`` has no packet: the threads
    take two rows each, one at a time, and that compiles."""
    args = torch.empty(_SPLITS, 128, 4), torch.empty(period)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _KERNELS["_periodic_rows"].bind(args)
    seeds = _family_seeds(bound, CuteDelinearizedRowReductionHeuristic)
    assert len(seeds) == (period == 3)
    for seed in seeds:
        _assert_renders(bound, seed)


# The rows that the resident families seed (``_admits_rows``) are those of a kernel
# that stores no tensor it also loads, sums its rows and carries fp32: the forms that
# the lowering takes, at a row the resident plans tile (a power of two).  One seed of
# each of their schedules and layouts renders.
@pytest.mark.parametrize(
    ("name", "seeded"),
    [
        ("_scaled_rows", True),
        # Two row stores.
        ("_running_rows", True),
        # The one row store writes a reduction, no element of the row.
        ("_row_norms", True),
        # Two partials stored into the halves of one tensor.
        ("_two_folds", True),
        # The partials add what the row's reduction centers.
        ("_reduction_fed_partials", True),
        # The rows are stored into a view that starts where every call has it.
        ("_viewed_output", True),
        # The rows are stored where they are loaded from.
        ("_in_place", False),
        # A row's maximum, partials of fp64, a Python float beside the partials: no
        # resident form.
        ("_row_maxima", False),
        ("_wide_partials", False),
        ("_doubled_factor", False),
        # A partial, and a store behind the loop, without a value for each column.
        ("_counted_splits", False),
        ("_marked_splits", False),
        # A store with a loaded index, but not one at the tiles' own coordinates.
        ("_picked_norms", False),
        ("_picked_splits", False),
        ("_flat_rows", True),
        # Nor one that goes where the partials say, unlike a factor that is loaded.
        ("_scattered_partials", False),
        ("_running_marks", False),
        # Nor a store ahead of the row loop, unlike a factor that is loaded there.
        ("_started_splits", False),
        ("_scaled_splits", True),
        # A loop that carries nothing, one whose partials are summed behind it, and an
        # atomic update.
        ("_centered_alone", False),
        ("_reduced_behind", False),
        ("_centered_partials", False),
        ("_counted_rows", False),
        ("_random_rows", False),
        # Rows that a call can place off the boundary that the trace proves.
        ("placed_rows", False),
    ],
)
def test_the_resident_families_seed_what_their_lowering_proves(
    name: str, seeded: bool
) -> None:
    bound = _bind(name, 1024, _TILED_ROWS)
    spec = bound.config_spec
    # The knobs follow the structure, seeded or not: a config tuned before
    # still loads.
    assert spec.cute_resident_reduction_blocks == set(spec.reduction_block_ids)
    assert "cute_reduction_schedule" in spec._flat_fields()
    assert ("cute_resident_reduction" in spec.autotuner_heuristics) is seeded
    resident = {
        (
            seed.config["cute_reduction_schedule"],
            str(seed.config["num_threads"]),
            str(seed.config["cute_vector_widths"]),
            seed.config.get("cute_reduction_pack_output", False),
        ): seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_reduction_schedule") in ("resident", "pipelined")
    }
    # Only a row whose last store is a product has the packed output.
    assert len(resident) == ((6 if name == "_scaled_rows" else 5) if seeded else 0)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        for seed in resident.values():
            assert "_cute_resident" in bound.to_code(spec.normalized_config(seed))


def test_no_seed_stages_more_rows_than_the_shared_memory_holds() -> None:
    """16384 fp32 columns: it holds three rows, so there is no seed of four slots
    (two rows, or a deeper prefetch of one) nor of the six of a serial row group."""
    bound = _bind("_row_norms", 16384, _TILED_ROWS)
    staged = [
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config["cute_reduction_schedule"] == "pipelined"
    ]
    assert staged
    assert all(seed.config["cute_reduction_group_rows"] == 1 for seed in staged)
    assert not any(seed.config.get("cute_reduction_pipeline_depth") for seed in staged)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        for seed in staged:
            bound.to_code(bound.config_spec.normalized_config(seed))


def test_a_split_of_as_many_rows_as_columns_keeps_its_seeds() -> None:
    """A tensor's static shape may repeat the row's length (256 rows of 256
    columns): its loads are no reductions along the row, and the seed gates
    read the carries as they are."""
    bound = _bind("_scaled_rows", 256, 256)
    assert {"cute_resident_reduction", "cute_lane_carry_row"} <= set(
        bound.config_spec.autotuner_heuristics
    )
    seeds = _seeds(bound)
    assert len(seeds) == 9


def test_the_tile_vector_gives_way_to_rows_per_trip() -> None:
    """At four rows per split the tile-vector family would put a vector of
    the four rows on one thread, which the interchange proves for some row
    bodies only: where the lane-carry family seeds the nest, rows per trip
    included, it plants nothing."""
    bound = _bind("_row_sums", 768, _TILED_ROWS)
    spec = bound.config_spec
    assert spec.autotuner_heuristics == [
        "cute_resident_reduction",
        "cute_lane_carry_row",
        "cute_lane_carry_one_wave",
    ]
    _grid_tile, row_tile = (item.block_ids[0] for item in spec.block_sizes)
    assert all(
        spec.cute_vector_widths.config_get(seed.config["cute_vector_widths"], row_tile)
        == 1
        for seed in spec.compiler_seed_configs
    )
    assert {seed.config["block_sizes"][1] for seed in spec.compiler_seed_configs} == {
        1,
        2,
        4,
    }


def test_knob_values_the_rows_per_trip_do_not_take_normalize_away() -> None:
    """``cute_lane_unroll`` past the rows of a trip compiles the code of the
    largest factor that divides them, and a vector width on the one-thread
    tile either makes its rows a trace-time loop no pass runs under the
    vector row or changes nothing: both normalize to the value that
    compiles the same code."""
    bound = _bind("_mix_order", 768, _TILED_ROWS)
    spec = bound.config_spec
    (reduction,) = spec.reduction_block_ids
    _grid_tile, row_tile = (item.block_ids[0] for item in spec.block_sizes)
    for trip, asked, kept in ((2, 16, 2), (4, 8, 4), (4, 2, 2), (1, 4, 1)):
        config = _vector_row(bound, 96, 8, trip, cute_lane_unroll=asked)
        assert config.config["cute_lane_unroll"] == kept, (trip, asked)
    # Scalar lanes of the row are a lane loop the knob may take as it is.
    scalar = spec.normalized_config(
        helion.Config(
            block_sizes=[1, 2],
            num_threads=_per_block(spec.num_threads, {reduction: 32}, 1),
            cute_reduction_sequence="scalar",
            cute_lane_unroll=16,
        )
    )
    assert scalar.config["cute_lane_unroll"] == 16
    plain = _vector_row(bound, 96, 8, 4, cute_lane_unroll=4)
    for width in (2, 4, 16):
        assert _vector_row(bound, 96, 8, 4, tile_vec=width, cute_lane_unroll=4) == plain
    # A tile on threads of its own keeps its width, and so does one under a
    # row that is no vector row.
    threaded = spec.normalized_config(
        helion.Config(
            **{
                **plain.config,
                "num_threads": _per_block(
                    spec.num_threads, {reduction: 96, row_tile: 2}, 1
                ),
                "cute_vector_widths": _per_block(
                    spec.cute_vector_widths, {reduction: 8, row_tile: 2}, 1
                ),
            }
        )
    )
    assert (
        spec.cute_vector_widths.config_get(
            threaded.config["cute_vector_widths"], row_tile
        )
        == 2
    )
    lone = spec.normalized_config(
        helion.Config(
            block_sizes=[1, 4],
            num_threads=_per_block(spec.num_threads, {row_tile: 1}, 0),
            cute_vector_widths=_per_block(spec.cute_vector_widths, {row_tile: 4}, 1),
            cute_reduction_sequence="scalar",
        )
    )
    assert (
        spec.cute_vector_widths.config_get(lone.config["cute_vector_widths"], row_tile)
        == 4
    )
    # What the width used to do under the vector row.
    with (
        cpu_render_target(reduction_smem_budget_bytes=_SMEM),
        patch.object(search_surface, "_normalize_cute_carry_row_tile_vector"),
        pytest.raises(exc.BackendUnsupported, match="a different lane owner"),
    ):
        bound.to_code(_vector_row(bound, 96, 8, 4, tile_vec=4))


def _expected(
    name: str, args: tuple[Any, ...], trip: int = 1
) -> tuple[torch.Tensor, ...]:
    """What eager computes at ``trip`` rows per tile of the row loop (a
    statement runs for the whole tile before the next one)."""
    if name in ("_running_rows", "_decaying_partials", "_two_folds"):
        (x,) = args
        centered = x - x.sum(-1, keepdim=True)
        tiles = x.view(x.shape[0], -1, trip, x.shape[-1])
        sums = tiles.sum(2)
        if name == "_running_rows":
            before = (sums.cumsum(1) - sums).repeat_interleave(trip, dim=1)
            return centered, x + before, x.sum(1)
        if name == "_two_folds":
            weighted = (sums * tiles.amax(2)).sum(1)
            return centered, torch.stack([weighted, sums.amax(1)])
        acc = torch.zeros_like(sums[:, 0])
        for tile in sums.unbind(1):
            acc = acc * 0.5 + tile
        return centered, acc
    if name == "_into_argument":
        (x, _out) = args
        return x - x.sum(-1, keepdim=True), x.sum(1)
    if name == "_mix_order":
        grad, weight, x_hat, scale, residual = args
        g = grad.float()
        gw = g * weight
        y = residual + scale[:, :, None] * (
            (gw - gw.sum(-1, keepdim=True)) - x_hat * (gw * x_hat).sum(-1, keepdim=True)
        )
        return y, y.to(grad.dtype), torch.stack([(g * x_hat).sum(1), g.sum(1)])
    if name == "_dropout_rows":
        grad, x_hat, scale, keep = args
        g = grad.float()
        total = scale[:, :, None] * (g - x_hat * (g * x_hat).sum(-1, keepdim=True))
        return (total * (keep.float() * 1.25)).to(grad.dtype), (g * x_hat).sum(1)
    grad_weighted, x_hat, grad = args
    return (
        grad_weighted.sum(-1),
        (grad_weighted * x_hat).sum(-1),
        (grad.float() * x_hat).sum(1),
    )


@functools.cache
def _compiled(
    name: str, threads: int, vec: int, rows: int = _SERIAL_ROWS
) -> tuple[Any, tuple[Any, ...]]:
    args = _args(name, threads * vec, DEVICE, rows)
    bound = _KERNELS[name].bind(args)
    return bound, args


def _check(
    outputs: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    equal_nan: bool = False,
) -> None:
    for out, ref in zip(outputs, expected, strict=True):
        assert out.dtype == ref.dtype and out.shape == ref.shape
        # A bf16 output may round the other way where the sums' order moves
        # the fp32 value across a tie.
        lowp = out.dtype == torch.bfloat16
        torch.testing.assert_close(
            out.float(),
            ref.float(),
            rtol=2e-2 if lowp else 2e-4,
            atol=2e-2 if lowp else 2e-3,
            equal_nan=equal_nan,
        )


# The kernels of the GPU tests with eight-lane packets of fp32 values alone.
_FP32_ROWS = {"_into_argument", "_running_rows", "_two_folds"}


def _device_row(name: str, threads: int, vec: int) -> tuple[int, int]:
    """The threads and the packet width of a row on this device.  Eight fp32
    lanes are a packet of 32 bytes, which sm_90 does not load: a row without a
    narrower operand would run there without packets, in another loop form."""
    packet = widest_packet_bytes(torch.cuda.get_device_capability())
    if name in _FP32_ROWS and 4 * vec > packet:
        return threads * 2, vec // 2
    return threads, vec


# The geometries of ``test_a_vector_row_runs_the_rows_once`` that differ in
# how the row's sums combine (one warp, two, three whole warps of a row that
# is no power of two) and in the packets (2, 4 and 8 lanes); the row sums
# that are only stored; a second row store that reads the partials ahead of
# their update; and partials of the columns' sums and maxima.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("name", "threads", "vec"),
    [
        ("_mix_order", 96, 8),
        ("_mix_order", 192, 4),
        ("_mix_order", 384, 2),
        ("_mix_order", 32, 8),
        ("_mix_order", 64, 4),
        ("_row_sums", 96, 8),
        ("_row_sums", 64, 4),
        ("_running_rows", 96, 8),
        ("_two_folds", 32, 8),
    ],
)
def test_one_nest_matches_eager(name: str, threads: int, vec: int) -> None:
    threads, vec = _device_row(name, threads, vec)
    bound, args = _compiled(name, threads, vec)
    config = _vector_row(bound, threads, vec)
    assert len(_row_loops(bound.to_code(config))) == 1
    _check(bound.compile_config(config)(*args), _expected(name, args))


# Several rows per trip at the geometries above: two and four rows, rolled
# and with a trip's loads issued first (all four rows', and pairs of them),
# the row sums that are only stored, and the bool row's byte packets; then
# the kernels whose result depends on the tile: a row store that reads the
# partials of the tiles before its own, sums and maxima of a tile's rows
# that feed two partials, and partials that decay once per tile.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("name", "threads", "vec", "trip", "knobs"),
    [
        ("_mix_order", 96, 8, 2, {}),
        ("_mix_order", 96, 8, 4, {"cute_lane_unroll": 4}),
        ("_mix_order", 192, 4, 4, {"cute_lane_unroll": 2}),
        ("_mix_order", 384, 2, 2, {"cute_lane_unroll": 2}),
        ("_mix_order", 32, 8, 4, {"cute_lane_unroll": 4}),
        ("_row_sums", 384, 2, 2, {"cute_lane_unroll": 2}),
        (
            "_dropout_rows",
            96,
            8,
            4,
            {"cute_lane_unroll": 4, "cute_bool_byte_packets": True},
        ),
        ("_running_rows", 96, 8, 2, {"cute_lane_unroll": 2}),
        ("_two_folds", 32, 8, 2, {}),
        ("_decaying_partials", 64, 4, 4, {"cute_lane_unroll": 4}),
    ],
)
def test_rows_per_trip_match_eager(
    name: str, threads: int, vec: int, trip: int, knobs: dict[str, object]
) -> None:
    threads, vec = _device_row(name, threads, vec)
    bound, args = _compiled(name, threads, vec, _TILED_ROWS)
    config = _vector_row(bound, threads, vec, trip, **knobs)
    code = bound.to_code(config)
    (rows,) = _row_loops(code)
    unroll = knobs.get("cute_lane_unroll", 1)
    assert len(_lane_loop_of_rows(rows, unroll, constexpr=True)) == (
        2 if unroll > 1 else 0
    ), code
    _check(bound.compile_config(config)(*args), _expected(name, args, trip))


# The one-wave seed as a kernel whose streams exceed L2 plants it (these few
# rows as on a device without one, so the target's read-only loads run): the
# count is launch metadata and the policies are cache hints, so the results
# are the two-row trip's.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("name", ["_mix_order", "_row_sums"])
def test_the_one_wave_seed_matches_eager(name: str) -> None:
    bound, args = _compiled(name, 96, 8, _TILED_ROWS)
    (seed,) = _one_wave(bound, l2_bytes=0)
    config = bound.config_spec.normalized_config(seed)
    assert config.config["cute_min_blocks_per_mp"] >= 1
    _check(bound.compile_config(config)(*args), _expected(name, args, 2))


def _sums_of_each_tile(
    x: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A loop of its own walks the four rows of a tile, and the last tile's rest."""
    rows, hidden = x.shape
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    partial = torch.empty([(rows + 3) // 4, hidden], device=x.device)
    for tile_s in hl.tile(rows, block_size=4):
        acc = hl.zeros([hidden], dtype=torch.float32)
        for tile_r in hl.tile(tile_s.begin, tile_s.end):
            xs = x[tile_r, :]
            row_sum[tile_r] = torch.sum(xs * scale[tile_r][:, None], dim=-1)
            acc = acc + torch.sum(xs, dim=0)
        partial[tile_s.id, :] = acc
    return row_sum, partial


def _rows_of_a_tile(bound: BoundKernel, threads: int, vec: int) -> helion.Config:
    spec = bound.config_spec
    (reduction,) = spec.reduction_block_ids
    return spec.normalized_config(
        helion.Config(
            block_sizes=[1] * len(spec.block_sizes),
            num_threads=_per_block(spec.num_threads, {reduction: threads}, 1),
            cute_vector_widths=_per_block(spec.cute_vector_widths, {reduction: vec}, 1),
            cute_unpadded_rows=True,
        )
    )


def test_the_rows_of_a_tile_run_in_one_nest() -> None:
    """Their loop ends at ``min(offset + 4, 13)``, and the 13 is an Int32 as the
    other end is.  So the loop is known to be four rows long at most."""
    args = (torch.empty(13, 768), torch.empty(13))
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _kernel(_sums_of_each_tile).bind(args)
        code = bound.to_code(_rows_of_a_tile(bound, 96, 8))
    rows = [
        node
        for node in ast.walk(_device_function(code))
        if isinstance(node, ast.For) and ast.unparse(node.iter).startswith("range(")
    ]
    assert len(rows) == 1, code
    assert ast.unparse(rows[0]).count("cute.arch.load(x.iterator") == 1, code


# The last tile has four rows, three, and one.
@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("rows", [16, 15, 13])
@pytest.mark.parametrize(("threads", "vec"), [(96, 8), (64, 4)])
def test_the_rows_of_a_tile_match_their_sums(rows: int, threads: int, vec: int) -> None:
    generator = torch.Generator().manual_seed(rows)
    x = torch.randint(-8, 9, (rows, threads * vec), generator=generator).float().cuda()
    scale = torch.randint(-3, 4, (rows,), generator=generator).float().cuda()
    bound = _kernel(_sums_of_each_tile).bind((x, scale))
    row_sum, partial = bound.compile_config(_rows_of_a_tile(bound, threads, vec))(
        x, scale
    )
    assert torch.equal(row_sum, x.sum(-1) * scale)
    assert torch.equal(partial, torch.stack([part.sum(0) for part in x.split(4)]))


@pytest.mark.cuda
@skipIfNotCUDA()
def test_one_nest_matches_eager_at_its_edges() -> None:
    """Two splits per CTA, walked by its threads one after the other, with
    a partial last pair; rows of NaN and of infinities; an output the caller
    passes as a permuted view; and a bool row that starts eight and three
    bytes into its storage under byte packets."""
    bound, args = _compiled("_mix_order", 96, 8)
    config = _vector_row(bound, 96, 8, grid=2)
    assert "for lane_0 in range(2):" in (code := bound.to_code(config)), code
    assert len(_row_loops(code)) == 1, code
    _check(bound.compile_config(config)(*args), _expected("_mix_order", args))
    grad, weight, x_hat, scale, residual = args
    x_hat, residual = x_hat.clone(), residual.clone()
    x_hat[1, 0, 5] = float("nan")
    x_hat[2, 1, 700] = float("inf")
    residual[3, 2] = float("-inf")
    odd = (grad, weight, x_hat, scale, residual)
    _check(
        bound.compile_config(_vector_row(bound, 96, 8))(*odd),
        _expected("_mix_order", odd),
        equal_nan=True,
    )
    hidden = 768
    x = torch.randn(_SPLITS, _SERIAL_ROWS, hidden, device=DEVICE)
    turned = torch.full((hidden, _SERIAL_ROWS, _SPLITS), -7.0, device=DEVICE)
    out_args = (x, turned.permute(2, 1, 0))
    bound = _KERNELS["_into_argument"].bind(out_args)
    config = _vector_row(bound, *_device_row("_into_argument", 96, 8))
    assert len(_row_loops(bound.to_code(config))) == 1
    _check(
        bound.compile_config(config)(*out_args), _expected("_into_argument", out_args)
    )
    grad, x_hat, scale, keep = _args("_dropout_rows", hidden, DEVICE)
    # A packet's width into the storage the rows load as packets; three
    # bytes in no packet is aligned, and the bytes load one by one.
    for offset, packets in ((8, True), (3, False)):
        shifted = torch.zeros(keep.numel() + offset, dtype=torch.bool, device=DEVICE)
        shifted[offset:] = keep.flatten()
        mask_args = (grad, x_hat, scale, shifted[offset:].view(keep.shape))
        bound = _KERNELS["_dropout_rows"].bind(mask_args)
        config = _vector_row(bound, 96, 8, cute_bool_byte_packets=True)
        assert ("cutlass.Uint64)" in bound.to_code(config)) is packets
        _check(
            bound.compile_config(config)(*mask_args),
            _expected("_dropout_rows", (grad, x_hat, scale, keep)),
        )


@pytest.mark.cuda
@skipIfNotCUDA()
def test_byte_packets_change_no_bit() -> None:
    bound, args = _compiled("_dropout_rows", 96, 8)
    plain = bound.compile_config(_vector_row(bound, 96, 8))(*args)
    config = _vector_row(bound, 96, 8, cute_bool_byte_packets=True)
    assert "cutlass.Uint64)" in bound.to_code(config)
    packed = bound.compile_config(config)(*args)
    for out, ref in zip(packed, plain, strict=True):
        assert torch.equal(out, ref)
    _check(packed, _expected("_dropout_rows", args))


@pytest.mark.cuda
@skipIfNotCUDA()
def test_byte_packets_behind_a_trailing_new_axis_match_eager() -> None:
    """``mask[tile, :, None]`` reads the mask's last dim along the row the
    reduction rolls: the knob is offered there, the row loads as byte
    packets, and the counts are eager's."""
    mask = torch.rand(64, 4096, device=DEVICE) > 0.4
    bound = _kernel(mask_row_counts_new_axis).bind((mask,))
    spec = bound.config_spec
    (row,) = spec.reduction_loops.valid_block_ids()
    config = helion.Config(
        block_sizes=[1],
        reduction_loops=[1024],
        num_threads=[
            64 if block_id == row else 1
            for block_id in spec.num_threads.valid_block_ids()
        ],
        cute_vector_widths=[
            8 if block_id == row else 1
            for block_id in spec.cute_vector_widths.valid_block_ids()
        ],
        cute_bool_byte_packets=True,
    )
    assert "cutlass.Uint64)" in bound.to_code(config)
    out = bound.compile_config(config)(mask)
    assert torch.equal(out, mask.to(torch.float32).sum(1, keepdim=True))


@pytest.mark.cuda
@skipIfNotCUDA()
def test_one_nest_matches_eager_on_views() -> None:
    """Offset, strided and permuted views of larger buffers: the operands
    whose rows are not contiguous packets fall back to their scalar loads,
    and a split that starts past the buffer's base keeps its rows."""
    hidden = 768
    grad, weight, x_hat, scale, residual = _args("_mix_order", hidden, DEVICE)
    padded = torch.zeros(_SPLITS + 2, _SERIAL_ROWS, hidden, device=DEVICE)
    padded[2:] = x_hat
    wide = torch.zeros(_SPLITS, 2 * _SERIAL_ROWS, hidden, device=DEVICE)
    wide[:, ::2] = residual
    turned = grad.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    # Rows that start one element into rows of 769: no packet is aligned.
    skewed = torch.zeros(_SPLITS, _SERIAL_ROWS, hidden + 1, device=DEVICE)
    skewed[..., 1:] = x_hat
    expected = _expected("_mix_order", (grad, weight, x_hat, scale, residual))
    for args in (
        (turned, weight, padded[2:], scale, wide[:, ::2]),
        (grad, weight, skewed[..., 1:], scale, residual),
    ):
        bound = _KERNELS["_mix_order"].bind(args)
        config = _vector_row(bound, 96, 8)
        assert len(_row_loops(bound.to_code(config))) == 1
        _check(bound.compile_config(config)(*args), expected)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_rows_per_trip_match_eager_on_views() -> None:
    """The views of ``test_one_nest_matches_eager_on_views`` at two rows per
    trip with the trip's loads first, and an output the caller passes as a
    strided view of a larger buffer."""
    hidden, rows = 768, _TILED_ROWS
    grad, weight, x_hat, scale, residual = _args("_mix_order", hidden, DEVICE, rows)
    padded = torch.zeros(_SPLITS + 2, rows, hidden, device=DEVICE)
    padded[2:] = x_hat
    wide = torch.zeros(_SPLITS, 2 * rows, hidden, device=DEVICE)
    wide[:, ::2] = residual
    turned = grad.permute(0, 2, 1).contiguous().permute(0, 2, 1)
    skewed = torch.zeros(_SPLITS, rows, hidden + 1, device=DEVICE)
    skewed[..., 1:] = x_hat
    expected = _expected("_mix_order", (grad, weight, x_hat, scale, residual))
    for args in (
        (turned, weight, padded[2:], scale, wide[:, ::2]),
        (grad, weight, skewed[..., 1:], scale, residual),
    ):
        bound = _KERNELS["_mix_order"].bind(args)
        config = _vector_row(bound, 96, 8, 2, cute_lane_unroll=2)
        (loop,) = _row_loops(bound.to_code(config))
        assert len(_lane_loop_of_rows(loop, 2, constexpr=True)) == 2
        _check(bound.compile_config(config)(*args), expected)
    x = torch.randn(_SPLITS, rows, hidden, device=DEVICE)
    buffer = torch.full((_SPLITS, 2 * rows, hidden), -7.0, device=DEVICE)
    bound = _KERNELS["_into_argument"].bind((x, buffer[:, 1::2]))
    config = _vector_row(bound, 96, 8, 2, cute_lane_unroll=2)
    out, partial = bound.compile_config(config)(x, buffer[:, 1::2])
    torch.testing.assert_close(out, x - x.sum(-1, keepdim=True), rtol=2e-4, atol=2e-3)
    torch.testing.assert_close(partial, x.sum(1), rtol=2e-4, atol=2e-3)
    # The rows between the output's are untouched.
    assert torch.all(buffer[:, 0::2] == -7.0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _non_pow2_reshape_mix_order(
    x: torch.Tensor, scale: torch.Tensor, out: torch.Tensor, ws: torch.Tensor
) -> None:
    for tile_y in hl.tile(x.size(0)):
        rdim = hl.zeros([tile_y, 768]).size(1)
        part0 = hl.zeros([tile_y, rdim], dtype=torch.float32)
        for tile_x in hl.tile(x.size(1)):
            row = x[tile_y, tile_x, :]
            s = torch.sum(row * scale[:], -1)
            centered = row - s.reshape([tile_y, tile_x, 1])
            out[tile_y, tile_x, :] = centered
            part0 = part0 + torch.sum(row, 1)
        ws[0, tile_y, :] = part0


def test_shape_metadata_reshape_and_dead_zeros_prefix_keep_single_nest() -> None:
    """``reshape([tile_y, tile_x, 1])`` traces ``aten.sym_size.int(part0, 0)``,
    and ``hl.zeros([tile_y, 768]).size(1)`` leaves a dead pure ``cutlass.Float32(0.0)``
    expression in the lane prefix. Neither triggers computed-fragment fallback
    or blocks ``_lane_carry_nest``."""
    args = (
        torch.empty(4, 8, 768, dtype=torch.float32),
        torch.empty(768, dtype=torch.float32),
        torch.empty(4, 8, 768, dtype=torch.float32),
        torch.empty(1, 4, 768, dtype=torch.float32),
    )
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _non_pow2_reshape_mix_order.bind(args)
        with bound.env, bound.host_function:
            assert not captured_reduction_coordinates(
                bound.env,
                bound.host_function.device_ir.graphs,
                physical_axes=frozenset(),
            )
            seeds = CuteLaneCarryRowHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        assert len(seeds) == 9
        code = bound.to_code(bound.config_spec.normalized_config(seeds[0]))
    assert len(_row_loops(code)) == 1, code
    assert "fragment_smem" not in code, code
    assert "_lane0" in code, code


def test_dead_pure_prefix_expr_allowed_but_impure_prefix_expr_declined() -> None:
    """A dead pure ``cutlass.Float32(0.0)`` in the lane prefix is ignored by
    ``_lane_carry_nest``, while an unknown standalone call still fails."""
    body = _interchange(
        _mutated("    dot = 0.0\n", "    cutlass.Float32(0.0)\n    dot = 0.0\n")
    )
    assert len(_lane_loops(_serial_loop(body))) == 1

    with pytest.raises(
        exc.BackendUnsupported, match="the lane loop's prefix cannot be rerun"
    ):
        _interchange(
            _mutated("    dot = 0.0\n", "    unknown_effect()\n    dot = 0.0\n")
        )


@pytest.mark.parametrize(
    ("expr", "span", "expected"),
    [
        # Strided 2-D view ``S = 1376 >= R * D = 1370``: strictly injective.
        (
            (
                "out0.iterator + cutlass.Int32((mb + indices_0 * 128) // 1370 * 1376"
                " + _cute_python_mod(cutlass.Int32(mb + indices_0 * 128), cutlass.Int32(1370)))"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            127,
            True,
        ),
        # Non-injective ``S = 1360 < D = 1370``: distinct rows collide.
        (
            (
                "out0.iterator + cutlass.Int32((mb + indices_0 * 128) // 1370 * 1360"
                " + _cute_python_mod(cutlass.Int32(mb + indices_0 * 128), cutlass.Int32(1370)))"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            127,
            False,
        ),
        # Opposite signs on quotient and remainder: not monotone.
        (
            (
                "out0.iterator + cutlass.Int32((mb + indices_0 * 128) // 1370 * 1376"
                " - _cute_python_mod(cutlass.Int32(mb + indices_0 * 128), cutlass.Int32(1370)))"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            127,
            False,
        ),
        # Raw C-truncating ``%`` is not paired with floored ``//`` for arbitrary integers.
        (
            (
                "out0.iterator + cutlass.Int32((mb + indices_0 * 128) // 1370 * 1376"
                " + (mb + indices_0 * 128) % 1370)"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            127,
            False,
        ),
        # Genuine 32-bit wrap collision: ``D = 4``, ``S = 2**30`` -> ``u = 2**31 - 4``
        # and ``u + 16 = -2**31 + 12`` both map to ``3221225472 (mod 2**32)``.
        (
            (
                "out0.iterator + cutlass.Int32(mb // 4 * 1073741824"
                " + _cute_python_mod(cutlass.Int32(mb), cutlass.Int32(4)))"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            16,
            False,
        ),
        # Narrowing cast mismatch: wide Int64 quotient dividend vs Int32-narrowed
        # remainder dividend collide at mb=0 (2**31 - 1) and mb=1 (2**31).
        (
            (
                "out0.iterator + cutlass.Int32("
                "(cutlass.Int64(mb) + 2147483647) // 3 * 3"
                " + _cute_python_mod(cutlass.Int32(cutlass.Int64(mb) + 2147483647), cutlass.Int32(3))"
                " - 2147483647)"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            1,
            False,
        ),
        # Unproven free name ``n`` may hold an Int64 value, so stripping the
        # remainder's ``cutlass.Int32`` wrapper is refused.
        (
            (
                "out0.iterator + cutlass.Int32("
                "(n + mb) // 3 * 3"
                " + _cute_python_mod(cutlass.Int32(n + mb), cutlass.Int32(3))"
                " - n)"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            1,
            False,
        ),
        # Constant subexpression folding outside signed Int32 (65536*32768 + 1
        # = 2**31 + 1 promotes to Int64 in CuTe DSL) must also refuse stripping.
        (
            (
                "out0.iterator + cutlass.Int32("
                "(mb - (65536 * 32768 + 1)) // 3 * 3"
                " + _cute_python_mod(cutlass.Int32(mb - (65536 * 32768 + 1)), cutlass.Int32(3))"
                " + 65536 * 32768)"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            1,
            False,
        ),
        # Plain Python int names ``k = 3`` / ``a = 65536, b = 32768`` are NOT
        # proven DSL Int32 scalars so constant folding through them cannot widen
        # silently across the remainder's ``cutlass.Int32`` cast.
        (
            (
                "out0.iterator + cutlass.Int32("
                "(mb - k * 715827883) // 3 * 3"
                " + _cute_python_mod(cutlass.Int32(mb - k * 715827883), cutlass.Int32(3))"
                " + 65536 * 32768)"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            1,
            False,
        ),
        (
            (
                "out0.iterator + cutlass.Int32("
                "(mb - (a * b + 1)) // 3 * 3"
                " + _cute_python_mod(cutlass.Int32(mb - (a * b + 1)), cutlass.Int32(3))"
                " + a * b)"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            1,
            False,
        ),
        # Mixed-width dividend: an inner Int32 wrap inside a wider Int64
        # dividend ``u = cutlass.Int64(cutlass.Int32(mb + 2147483647)) * 8``
        # jumps by -8 * 2**32 and collides at mb=0 and mb=1.
        (
            (
                "out0.iterator + cutlass.Int32("
                "(cutlass.Int64(cutlass.Int32(mb + 2147483647)) * 8) // 5 * 536870912"
                " + _cute_python_mod(cutlass.Int64(cutlass.Int32(mb + 2147483647)) * 8, cutlass.Int32(5))"
                " - 1610612737)"
                " * cutlass.Int32(out0.layout.stride[0])"
            ),
            1,
            False,
        ),
    ],
)
def test_serial_mixed_radix_injectivity_proof(
    expr: str, span: int, expected: bool
) -> None:
    tracked: set[str] = {"mb", "indices_0"}
    for stmt in ast.parse("k = 3\na = 65536\nb = 32768\n").body:
        update_proven_int32_names(stmt, tracked)
    assert tracked == {"mb", "indices_0"}
    address = ast.parse(expr, mode="eval").body
    assert (
        _serial_mixed_radix_never_meets(
            address,
            "mb",
            span,
            {("out0", 0): 1},
            proven_int32_names=frozenset(tracked),
        )
        is expected
    )


def test_mixed_radix_transposed_store_and_loop_width_invalidation() -> None:
    """3-D transposed mixed-radix stores with lane offset (e.g. ``56*(u%56) +
    3136*(u//3136) + (u//56)%56`` scaled by row stride 80 + lane) prove
    injective when ``lane_extent <= row_stride`` and decline when lanes could
    overlap across rows or a pre-loop ``Int32`` name is rebound to ``Int64``
    inside an enclosing loop."""
    addr_3d = ast.parse(
        (
            "out0.iterator + cutlass.Int32("
            "_cute_python_mod(cutlass.Int32(mb + indices_0 * 128), cutlass.Int32(56)) * 56"
            " + (mb + indices_0 * 128) // 3136 * 3136"
            " + _cute_python_mod(cutlass.Int32((mb + indices_0 * 128) // 56), cutlass.Int32(56))"
            ") * cutlass.Int32(out0.layout.stride[0])"
            " + cutlass.Int32(lane) * cutlass.Int32(out0.layout.stride[1])"
        ),
        mode="eval",
    ).body
    strides_80 = {("out0", 0): 80, ("out0", 1): 1}
    assert _serial_mixed_radix_never_meets(
        addr_3d,
        "mb",
        127,
        strides_80,
        lane_var="lane",
        lane_coeff=1,
        lane_extent=8,
        proven_int32_names=frozenset({"mb", "indices_0"}),
    )
    # If lanes span >= row stride (81 > 80), adjacent rows can overlap.
    assert not _serial_mixed_radix_never_meets(
        addr_3d,
        "mb",
        127,
        strides_80,
        lane_var="lane",
        lane_coeff=1,
        lane_extent=81,
        proven_int32_names=frozenset({"mb", "indices_0"}),
    )

    # An enclosing ``range_constexpr`` loop that rebinds a pre-loop Int32 name
    # ``n`` to ``Int64`` on a later iteration must invalidate ``n`` before
    # analyzing the nested lane loop.
    marker = (
        f"{_STORE}(1, {_VEC}, 'cutlass.Float32', output.iterator + index, result, None)"
    )
    inner_loop = _lane_loop(
        _mutated(
            marker,
            "(output.iterator + cutlass.Int32("
            "((n + row) // 3) * 3"
            " + _cute_python_mod(cutlass.Int32(n + row), cutlass.Int32(3)) - n"
            ")).store(reduced)",
        )
    )
    outer = ast.parse(
        "n = cutlass.Int32(2147483647)\n"
        "for outer_i in cutlass.range_constexpr(2):\n"
        "    pass\n"
    ).body
    outer_for = cast("ast.For", outer[1])
    outer_for.body = [inner_loop, ast.parse("n = cutlass.Int64(2147483647)").body[0]]
    with pytest.raises(exc.BackendUnsupported, match="no affine address"):
        split.interchange_lane_outside_serial_reductions(
            outer,
            proven_disjoint_tensor_pairs=_PAIRS,
            rename_groups=_RENAMES,
            new_var=lambda name: f"_{name}",
        )

    # The same rebinding inside a loop body must also invalidate ``n`` before
    # entering the loop's ``else`` clause.
    outer_else = ast.parse(
        "n = cutlass.Int32(2147483647)\n"
        "for outer_i in cutlass.range_constexpr(1):\n"
        "    n = cutlass.Int64(2147483647)\n"
        "else:\n"
        "    pass\n"
    ).body
    outer_else_for = cast("ast.For", outer_else[1])
    outer_else_for.orelse = [
        _lane_loop(
            _mutated(
                marker,
                "(output.iterator + cutlass.Int32("
                "((n + row) // 3) * 3"
                " + _cute_python_mod(cutlass.Int32(n + row), cutlass.Int32(3)) - n"
                ")).store(reduced)",
            )
        )
    ]
    with pytest.raises(exc.BackendUnsupported, match="no affine address"):
        split.interchange_lane_outside_serial_reductions(
            outer_else,
            proven_disjoint_tensor_pairs=_PAIRS,
            rename_groups=_RENAMES,
            new_var=lambda name: f"_{name}",
        )

    # A ``range_constexpr`` loop whose own target rebinds a pre-loop Int32
    # name ``n`` must also invalidate ``n`` before entering ``else``.
    target_else = ast.parse(
        "n = cutlass.Int32(2147483647)\n"
        "for n in cutlass.range_constexpr(2147483648, 2147483649):\n"
        "    pass\n"
        "else:\n"
        "    pass\n"
    ).body
    target_else_for = cast("ast.For", target_else[1])
    target_else_for.orelse = [
        _lane_loop(
            _mutated(
                marker,
                "(output.iterator + cutlass.Int32("
                "((n + row - 1) // 3) * 3"
                " + _cute_python_mod(cutlass.Int32(n + row - 1), cutlass.Int32(3)) - (n - 1)"
                ")).store(reduced)",
            )
        )
    ]
    with pytest.raises(exc.BackendUnsupported, match="no affine address"):
        split.interchange_lane_outside_serial_reductions(
            target_else,
            proven_disjoint_tensor_pairs=_PAIRS,
            rename_groups=_RENAMES,
            new_var=lambda name: f"_{name}",
        )


def test_serial_loop_outside_lanes_keeps_memory_lane_invariant_divmod_store() -> None:
    """End-to-end check of ``serial_loop_outside_lanes_keeps_memory`` on a
    lane-invariant strided 2-D divmod store: ``S >= D`` passes when ``row`` is
    proven Int32 (static range), refuses when ``S < D``, and refuses when
    ``row``'s width is unproven and the remainder carries an extra Int32 cast."""
    marker = (
        f"{_STORE}(1, {_VEC}, 'cutlass.Float32', output.iterator + index, result, None)"
    )
    for stride, expected_reason in (
        (5, None),
        (2, "a store of the serial loop has no affine address"),
    ):
        divmod_store = (
            "(output.iterator + cutlass.Int32("
            f"(row // 3) * {stride} + _cute_python_mod(cutlass.Int32(row), cutlass.Int32(3))"
            ")).store(reduced)"
        )
        loop = _lane_loop(_mutated(marker, divmod_store))
        (serial,) = (
            statement for statement in loop.body if isinstance(statement, ast.For)
        )
        assert (
            serial_loop_outside_lanes_keeps_memory(loop, serial, _PAIRS, set(), {})
            == expected_reason
        ), f"stride={stride}"

    # An unproven outer name ``n`` is outside ``proven_int32_names``, so an
    # unmatched ``cutlass.Int32(row + n)`` on the remainder is declined until
    # ``n`` is proven Int32.
    unproven_loop = _lane_loop(
        _mutated(
            marker,
            "(output.iterator + cutlass.Int32("
            "((row + n) // 3) * 5"
            " + _cute_python_mod(cutlass.Int32(row + n), cutlass.Int32(3))"
            ")).store(reduced)",
        )
    )
    (unproven_serial,) = (
        statement for statement in unproven_loop.body if isinstance(statement, ast.For)
    )
    assert (
        serial_loop_outside_lanes_keeps_memory(
            unproven_loop, unproven_serial, _PAIRS, set(), {}
        )
        == "a store of the serial loop has no affine address"
    )
    assert (
        serial_loop_outside_lanes_keeps_memory(
            unproven_loop,
            unproven_serial,
            _PAIRS,
            set(),
            {},
            proven_int32_names=frozenset({"n"}),
        )
        is None
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _divmod_2d_mix_order(
    x: torch.Tensor, scale: torch.Tensor, out: torch.Tensor, ws: torch.Tensor
) -> None:
    for tile_y in hl.tile(x.size(0)):
        rdim = hl.zeros([tile_y, x.size(2)]).size(1)
        part0 = hl.zeros([tile_y, rdim], dtype=torch.float32)
        for tile_x in hl.tile(x.size(1)):
            row = x[tile_y, tile_x, :]
            s = torch.sum(row * scale[:], -1)
            idx = tile_x.index + x.size(1) * tile_y.index.reshape([tile_y, 1])
            out[1376 * (idx // 1370) + (idx % 1370)] = s
            part0 = part0 + torch.sum(row, 1)
        ws[0, tile_y, :] = part0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_3d_mix_order(
    x: torch.Tensor, scale: torch.Tensor, out: torch.Tensor, ws: torch.Tensor
) -> None:
    for tile_y in hl.tile(x.size(0)):
        rdim = hl.zeros([tile_y, x.size(2)]).size(1)
        part0 = hl.zeros([tile_y, rdim], dtype=torch.float32)
        for tile_x in hl.tile(x.size(1)):
            row = x[tile_y, tile_x, :]
            s = torch.sum(row * scale[:], -1)
            centered = row - s.reshape([tile_y, tile_x, 1])
            idx = tile_x.index + x.size(1) * tile_y.index.reshape([tile_y, 1])
            out[4 * (idx % 4) + 16 * (idx // 16) + ((idx // 4) % 4), :] = centered
            part0 = part0 + torch.sum(row, 1)
        ws[0, tile_y, :] = part0


def test_rendered_divmod_and_3d_transposed_mix_order_use_single_nest() -> None:
    """End-to-end CPU render confirming both 2-D strided divmod stores and
    3-D transposed mixed-radix stores with non-warp-multiple ``r = 80`` pass
    the memory proof and lower into a single ``_lane_carry_nest``."""
    args_2d = (
        torch.empty(16, 128, 768, dtype=torch.float32),
        torch.empty(768, dtype=torch.float32),
        torch.empty(2 * 1376, dtype=torch.float32),
        torch.empty(1, 16, 768, dtype=torch.float32),
    )
    args_3d = (
        torch.empty(16, 16, 80, dtype=torch.float32),
        torch.empty(80, dtype=torch.float32),
        torch.empty(256, 80, dtype=torch.float32),
        torch.empty(1, 16, 80, dtype=torch.float32),
    )
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        for kern, args in (
            (_divmod_2d_mix_order, args_2d),
            (_transposed_3d_mix_order, args_3d),
        ):
            bound = kern.bind(args)
            seeds = _seeds(bound)
            assert seeds is not None and len(seeds) >= 3
            code = bound.to_code(bound.config_spec.normalized_config(seeds[0]))
            assert len(_row_loops(code)) == 1, code
            assert "_lane0" in code, code
            assert "_cute_python_mod" in code, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reduction_fed_carry_without_reduction_store(
    x: torch.Tensor,
) -> torch.Tensor:
    out = x.new_empty(x.size(0), x.size(2))
    for tile_s in hl.tile(x.size(0)):
        part = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            part = part + torch.sum(row - row.sum(-1, keepdim=True), 1)
        out[tile_s, :] = part
    return out


def test_warp_rounded_non_multiple_rows_seed_and_render() -> None:
    """``r = 144`` is not a multiple of ``32 * V`` but falls back to
    warp-rounded ``trip=1`` masked layouts (32x8, 64x4, 96x2) without setting
    ``cute_unpadded_rows``, and renders cleanly to a single nest with masks.
    Nests without a reduction-fed store get no seeds."""
    bound = _bind("_mix_order", 144, _TILED_ROWS)
    seeds = _seeds(bound)
    assert seeds is not None
    assert [_layout(bound, seed) for seed in seeds] == [
        (32, 8, 1, 1),
        (64, 4, 1, 1),
        (96, 2, 1, 1),
    ]
    assert all("cute_unpadded_rows" not in seed.config for seed in seeds)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        code = bound.to_code(bound.config_spec.normalized_config(seeds[0]))
    assert len(_row_loops(code)) == 1, code
    assert "< 144" in code, code
    assert "_lane0" in code, code

    # A carried value reading a row reduction without any store reading one is
    # still declined by ``_lane_carry_nest``, so the heuristic emits no seeds.
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        no_store_bound = _reduction_fed_carry_without_reduction_store.bind(
            (torch.empty(_SPLITS, _TILED_ROWS, 768),)
        )
    assert search_surface.cute_lane_carry_row(no_store_bound.config_spec) is not None
    assert not _seeds(no_store_bound)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_reduction_fed_partials_and_warp_rounded_row_match_eager() -> None:
    """Reduction-fed carried partials (``_reduction_fed_partials``, trip=1 and
    trip=2), warp-rounded non-warp-multiple rows (``hidden=144``), and 3-D
    transposed mixed-radix stores (``_transposed_3d_mix_order``) match eager
    PyTorch on GPU."""
    torch.manual_seed(0)
    x = torch.randn(_SPLITS, _TILED_ROWS, 768, device=DEVICE)
    bound = _KERNELS["_reduction_fed_partials"].bind((x,))
    expected_out = x - x.sum(-1, keepdim=True)
    expected_partial = expected_out.sum(1)
    for trip in (1, 2):
        config = _vector_row(bound, 192, 4, trip, cute_lane_unroll=trip)
        assert len(_row_loops(bound.to_code(config))) == 1
        out, partial = bound.compile_config(config)(x)
        torch.testing.assert_close(out, expected_out, rtol=2e-4, atol=2e-3)
        torch.testing.assert_close(partial, expected_partial, rtol=2e-4, atol=2e-3)

    args_144 = _args("_mix_order", 144, DEVICE, _TILED_ROWS)
    bound_144 = _KERNELS["_mix_order"].bind(args_144)
    config_144 = _vector_row(bound_144, 64, 4)
    assert len(_row_loops(bound_144.to_code(config_144))) == 1
    _check(
        bound_144.compile_config(config_144)(*args_144),
        _expected("_mix_order", args_144),
    )

    x_3d = torch.randn(16, 16, 80, device=DEVICE, dtype=torch.float32)
    scale_3d = torch.randn(80, device=DEVICE, dtype=torch.float32)
    out_3d = torch.empty(256, 80, device=DEVICE, dtype=torch.float32)
    ws_3d = torch.empty(1, 16, 80, device=DEVICE, dtype=torch.float32)
    bound_3d = _transposed_3d_mix_order.bind((x_3d, scale_3d, out_3d, ws_3d))
    config_3d = _vector_row(bound_3d, 32, 4)
    assert len(_row_loops(bound_3d.to_code(config_3d))) == 1
    bound_3d.compile_config(config_3d)(x_3d, scale_3d, out_3d, ws_3d)
    u = torch.arange(256, device=DEVICE).reshape(16, 16)
    perm = 4 * (u % 4) + 16 * (u // 16) + ((u // 4) % 4)
    expected_centered = x_3d - (x_3d * scale_3d).sum(-1, keepdim=True)
    expected_out_3d = torch.empty_like(out_3d)
    expected_out_3d[perm.reshape(-1)] = expected_centered.reshape(-1, 80)
    torch.testing.assert_close(out_3d, expected_out_3d, rtol=2e-4, atol=2e-3)
    torch.testing.assert_close(ws_3d[0], x_3d.sum(1), rtol=2e-4, atol=2e-3)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mix_order_relaxed_atomic_add(
    x: torch.Tensor,
    idx: torch.Tensor,
    out: torch.Tensor,
    table: torch.Tensor,
    ws: torch.Tensor,
) -> None:
    """MixOrderReduction nest with a relaxed void ``hl.atomic_add`` to a
    disjoint scatter table alongside a normal store and carried partial."""
    for tile_s in hl.tile(x.size(0)):
        part = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :].to(torch.float32)
            row_sum = row.sum(-1, keepdim=True)
            centered = row - row_sum * (1.0 / x.size(2))
            part = part + centered.sum(1)
            out[tile_s, tile_r, :] = centered.to(out.dtype)
            row_idx = idx[tile_s, tile_r]
            hl.atomic_add(
                table,
                [row_idx.reshape([tile_s, tile_r, 1]), hl.arange(0, x.size(2))],
                centered,
            )
        ws[tile_s, :] = part


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mix_order_acq_rel_atomic_add(
    x: torch.Tensor,
    idx: torch.Tensor,
    out: torch.Tensor,
    table: torch.Tensor,
    ws: torch.Tensor,
) -> None:
    for tile_s in hl.tile(x.size(0)):
        part = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :].to(torch.float32)
            centered = row - row.sum(-1, keepdim=True) * (1.0 / x.size(2))
            part = part + centered.sum(1)
            out[tile_s, tile_r, :] = centered.to(out.dtype)
            row_idx = idx[tile_s, tile_r]
            hl.atomic_add(
                table,
                [row_idx.reshape([tile_s, tile_r, 1]), hl.arange(0, x.size(2))],
                centered,
                sem="acq_rel",
            )
        ws[tile_s, :] = part


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mix_order_returning_atomic_add(
    x: torch.Tensor,
    idx: torch.Tensor,
    out: torch.Tensor,
    table: torch.Tensor,
    ws: torch.Tensor,
) -> None:
    for tile_s in hl.tile(x.size(0)):
        part = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :].to(torch.float32)
            centered = row - row.sum(-1, keepdim=True) * (1.0 / x.size(2))
            part = part + centered.sum(1)
            row_idx = idx[tile_s, tile_r]
            prev = hl.atomic_add(
                table,
                [row_idx.reshape([tile_s, tile_r, 1]), hl.arange(0, x.size(2))],
                centered,
            )
            out[tile_s, tile_r, :] = (centered + prev).to(out.dtype)
        ws[tile_s, :] = part


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _added_rows(
    x: torch.Tensor, idx: torch.Tensor, table: torch.Tensor, ws: torch.Tensor
) -> None:
    """The loop of ``x.sum(0)`` and ``table.index_put((idx,), x - x.sum(-1, True), ...)``."""
    for tile_s in hl.tile(x.size(0)):
        part = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            centered = row - row.sum(-1, keepdim=True)
            hl.atomic_add(
                table, [idx[tile_s, tile_r], slice(None)], centered.to(table.dtype)
            )
            part = part + row.sum(1)
        ws[tile_s, :] = part


def _centered_rows_into_a_table(
    x: torch.Tensor, idx: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    ws = torch.empty([x.size(0), x.size(2)], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        part = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            centered = row - row.sum(-1, keepdim=True)
            hl.atomic_add(table, [idx[tile_s, tile_r], slice(None)], centered)
            part = part + row.sum(1)
        ws[tile_s, :] = part
    return ws.sum(0)


def test_the_default_tile_with_another_sum_is_no_first_seed() -> None:
    """Where the splits are summed behind the loop, each config has a sibling that does it
    in the kernel. That of the default is the first seed of these rows, and is passed over
    for one with more threads for a row. In that one a thread also adds up the atomic adds of
    64 rows, whose sum may be out of range where the element of ``table`` is not: that is
    left to a search."""
    index = torch.zeros(200, 32, dtype=torch.int64)
    args = torch.empty(200, 32, 101), index, torch.empty(64, 101)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _kernel(_centered_rows_into_a_table).bind(args)
        config = bound._unsearched_default_config()
    spec = bound.config_spec
    sibling, slots = spec.compiler_seed_configs
    assert sibling == _with_sum(spec.default_config().config, "epilogue")
    assert slots.cute_atomic_add_slots > 0
    one_by_one = {**spec.promoted_config(slots).config, "cute_atomic_add_slots": 0}
    assert config == spec.normalized_config(one_by_one)


def _centered_sums_beside_a_table(
    x: torch.Tensor, idx: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    ws = torch.empty([x.size(0), x.size(2)], dtype=torch.float32, device=x.device)
    for tile_s in hl.tile(x.size(0)):
        part = hl.zeros([tile_s, x.size(2)], dtype=torch.float32)
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_s, tile_r, :]
            centered = row - row.sum(-1, keepdim=True)
            added = centered.to(table.dtype)
            hl.atomic_add(table, [idx[tile_s, tile_r], slice(None)], added)
            part = part + centered.sum(1)
        ws[tile_s, :] = part
    return ws.sum(0)


def test_adds_in_bf16_take_the_tile_of_the_slots() -> None:
    """They get no block of one row, and the default has no code for a carried sum of what
    the row sum goes into."""
    index = torch.zeros(200, 32, dtype=torch.int64)
    args = torch.empty(200, 32, 101), index, torch.empty(64, 101, dtype=torch.bfloat16)
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _kernel(_centered_sums_beside_a_table).bind(args)
        spec = bound.config_spec
        with pytest.raises(exc.BackendUnsupported, match="partial reduction"):
            bound.to_code(spec.default_config())
        config = bound._unsearched_default_config()
        assert "atomic_add" in bound.to_code(config)
    (slots,) = (
        seed for seed in spec.compiler_seed_configs if seed.cute_atomic_add_slots
    )
    assert not config.cute_atomic_add_slots
    assert config.block_sizes == slots.block_sizes
    assert config.num_threads == spec.promoted_config(slots).num_threads


@pytest.mark.cuda
@skipIfNotCUDA()
def test_without_a_search_atomic_adds_keep_the_range_of_the_table() -> None:
    """Two rows add 2e38 each to elements that hold -3e38."""
    x = torch.zeros(200, 32, 101, device=DEVICE)
    x[0, 0, 1] = x[0, 4, 2] = -2e38
    index = torch.zeros(200, 32, dtype=torch.int64, device=DEVICE)
    table = torch.full((64, 101), -3e38, device=DEVICE)
    expected = table.clone()
    expected[0] = 1e38
    expected[0, 1:3] = -1e38
    _kernel(_centered_rows_into_a_table)(x, index, table)
    torch.testing.assert_close(table, expected)


@pytest.mark.parametrize(
    ("dtype", "one_row"), [(torch.float32, True), (torch.bfloat16, False)]
)
def test_rows_of_single_adds_without_a_search(
    dtype: torch.dtype, one_row: bool
) -> None:
    """Rows of an odd number of columns have no seed beside an add. All threads of a block
    would add a row of 16-bit elements at once, two to every 32 bits."""
    args = (
        torch.empty(32, 32, 101),
        torch.zeros(32, 32, dtype=torch.int64),
        torch.empty(64, 101, dtype=dtype),
        torch.empty(32, 101),
    )
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _added_rows.bind(args)
        config = bound._unsearched_default_config()
    spec = bound.config_spec
    assert not spec.compiler_seed_configs
    ones = spec.promoted_config(helion.Config(block_sizes=[1, 1]))
    assert config == (ones if one_row else spec.default_config())


def test_mix_order_relaxed_void_atomic_add_seeds_and_rejects_unsafe_forms() -> None:
    """Relaxed void ``hl.atomic_add`` to a disjoint tensor inside a
    MixOrderReduction nest admits ``CuteLaneCarryRowHeuristic`` seeds (trips
    1, 2, 4), renders to a single row loop with ``cute.crd2idx`` treated as
    write-free, and rejects non-relaxed, value-returning, or aliased atomics."""
    args = (
        torch.empty(_SPLITS, _TILED_ROWS, 768, dtype=torch.bfloat16),
        torch.zeros(_SPLITS, _TILED_ROWS, dtype=torch.int64),
        torch.empty(_SPLITS, _TILED_ROWS, 768, dtype=torch.bfloat16),
        torch.empty(64, 768, dtype=torch.float32),
        torch.empty(_SPLITS, 768, dtype=torch.float32),
    )
    with cpu_render_target(reduction_smem_budget_bytes=_SMEM):
        bound = _mix_order_relaxed_atomic_add.bind(args)
        seeds = _seeds(bound)
        # The update writes the whole row, by an index of its own: several rows a trip.
        assert {_layout(bound, seed)[2] for seed in seeds} == {1, 2, 4}
        code, *_ = [
            bound.to_code(bound.config_spec.normalized_config(seed)) for seed in seeds
        ]
        assert len(_row_loops(code)) == 1, code
        assert code.count("cute.arch.load(x.iterator") == 1, code
        assert "_cute_store_" in code, code

        # Non-relaxed sem="acq_rel" is declined.
        bound_acq = _mix_order_acq_rel_atomic_add.bind(args)
        assert not _seeds(bound_acq)

        # Value-returning atomic_add is declined.
        bound_ret = _mix_order_returning_atomic_add.bind(args)
        assert not _seeds(bound_ret)

        # Aliased atomic target (table aliases ws) is declined.
        ws_big = torch.empty(64, 768, dtype=torch.float32)
        aliased_args = (args[0], args[1], args[2], ws_big, ws_big[:_SPLITS])
        bound_alias = _mix_order_relaxed_atomic_add.bind(aliased_args)
        assert not _seeds(bound_alias)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_mix_order_relaxed_atomic_add_matches_eager() -> None:
    """GPU numerics check for relaxed void ``hl.atomic_add`` inside
    ``_lane_carry_nest`` (trips 1 and 2)."""
    torch.manual_seed(0)
    x = torch.randn(_SPLITS, _TILED_ROWS, 768, device=DEVICE, dtype=torch.bfloat16)
    idx = torch.randint(0, 32, (_SPLITS, _TILED_ROWS), device=DEVICE, dtype=torch.int64)
    out = torch.empty_like(x)
    table = torch.zeros(32, 768, device=DEVICE, dtype=torch.float32)
    ws = torch.empty(_SPLITS, 768, device=DEVICE, dtype=torch.float32)
    bound = _mix_order_relaxed_atomic_add.bind((x, idx, out, table, ws))
    xf = x.float()
    expected_centered = xf - xf.sum(-1, keepdim=True) * (1.0 / 768)
    expected_table = torch.zeros_like(table)
    expected_table.index_add_(0, idx.reshape(-1), expected_centered.reshape(-1, 768))
    for trip in (1, 2):
        table.zero_()
        cfg = _vector_row(bound, 192, 4, trip, cute_lane_unroll=trip)
        assert len(_row_loops(bound.to_code(cfg))) == 1
        bound.compile_config(cfg)(x, idx, out, table, ws)
        torch.testing.assert_close(
            out.float(),
            expected_centered.to(torch.bfloat16).float(),
            rtol=2e-2,
            atol=2e-2,
        )
        torch.testing.assert_close(ws, expected_centered.sum(1), rtol=2e-3, atol=5e-3)
        torch.testing.assert_close(table, expected_table, rtol=2e-3, atol=5e-3)
