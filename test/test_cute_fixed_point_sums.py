"""fp64 sums of bf16, fp16 and fp32 elements' deviations, taken in integers
(``cute_fixed_point_sums``).

``helion/_compiler/cute/fixed_point_sums.py`` (the pass and the argument) and
``fixed_point_sums_runtime.py`` (the device helpers).

CPU: the pass on AST snippets (which accumulators it takes, what it leaves),
the knob on the search surface and renders of two statistics kernels.  GPU
(``cuda``): those kernels with the knob on against the sums' exact values
(rational arithmetic, rounded once) and against the knob off, on data inside
one window, across many windows, with zeros, infinities and NaNs, on masked
tails and on runs past the 255 elements the integer sums hold.
"""

from __future__ import annotations

import ast
from fractions import Fraction
import importlib.util
import itertools
import math
import textwrap
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import fixed_point_fold
from helion._compiler.cute import fixed_point_sums
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.select_loop_kernels import ROW_CONFIG
from helion.autotuner.aot_compile import generate_standalone_file
from helion.autotuner.compiler_coverage import append_compiler_coverage
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_BF16 = {"x": "cutlass.BFloat16"}


def _run(source: str, tensor_dtypes: dict[str, str] | None = None) -> str:
    body = ast.parse(textwrap.dedent(source)).body
    body = fixed_point_sums.fixed_point_sums(
        body, tensor_dtypes=_BF16 if tensor_dtypes is None else tensor_dtypes
    )
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _same(source: str) -> str:
    return ast.unparse(ast.parse(textwrap.dedent(source)))


# --------------------------------------------------------------------------
# The pass on AST snippets
# --------------------------------------------------------------------------

_PAIR = """\
pivot_load = (x.iterator + base).load()
pivot = cutlass.Float64(pivot_load)
acc1 = cutlass.Float64(0)
acc2 = cutlass.Float64(0)
for offset in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(8)):
    loads = []
    for lane in cutlass.range_constexpr(4):
        load = (x.iterator + offset + lane).load()
        loads.append(load)
    for lane in cutlass.range_constexpr(4):
        load = loads[lane]
        v_1 = cutlass.Float64(load)
        v_2 = v_1 - pivot
        acc1 = acc1 + cutlass.Float64(v_2)
        v_3 = v_2 * v_2
        acc2 = acc2 + cutlass.Float64(v_3)
total1 = cutlass.Float64(cute.arch.warp_reduction_sum(acc1, threads_in_group=2))
total2 = cutlass.Float64(cute.arch.warp_reduction_sum(acc2, threads_in_group=2))
"""


def test_a_pair_of_deviation_sums_moves_to_the_integer_sums() -> None:
    expected = """\
        pivot_load = (x.iterator + base).load()
        pivot = cutlass.Float64(pivot_load)
        _fxs0_k, _fxs0_forced = _cute_fx_begin(pivot_load)
        acc1 = cutlass.Float64(0)
        acc2 = cutlass.Float64(0)
        _fxs0_sx = cutlass.Int64(0)
        _fxs0_sxx = cutlass.Int64(0)
        _fxs0_n = cutlass.Int32(0)
        _fxs0_used = cutlass.Boolean(False)
        for offset in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(8)):
            loads = []
            for lane in cutlass.range_constexpr(4):
                load = (x.iterator + offset + lane).load()
                loads.append(load)
            _fxs0_lanes = []
            _fxs0_valids = []
            for lane in cutlass.range_constexpr(4):
                load = loads[lane]
                _fxs0_lanes.append(load)
                _fxs0_valids.append(None)
            acc1, acc2, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k = _cute_fx_group(acc1, acc2, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k, _fxs0_forced, pivot_load, _fxs0_lanes, _fxs0_valids, False)
        acc1, acc2 = _cute_fx_finish(acc1, acc2, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k, pivot_load)
        total1 = cutlass.Float64(cute.arch.warp_reduction_sum(acc1, threads_in_group=2))
        total2 = cutlass.Float64(cute.arch.warp_reduction_sum(acc2, threads_in_group=2))
        """
    assert _run(_PAIR) == _same(expected)


_LANE = """\
        load = (x.iterator + offset + lane).load() if valid else cutlass.BFloat16(0)
        v_1 = cutlass.Float64(load)
        v_2 = v_1 - pivot
"""

# The spellings of a masked lane: the deviation selected before it is
# squared, each sum's addend selected, and both.
_MASKED = {
    "deviation": (
        """\
        zero = cutlass.Float64(0.0)
        shifted = cutlass.Float64(v_2) if valid else cutlass.Float64(zero)
        v_3 = shifted * shifted
        acc1 = acc1 + cutlass.Float64(shifted)
        acc2 = acc2 + cutlass.Float64(v_3)
""",
        "valid",
    ),
    "addends": (
        """\
        to_1 = cutlass.Float64(v_2) if valid else cutlass.Float64(0)
        acc1 = acc1 + cutlass.Float64(to_1)
        v_3 = v_2 * v_2
        to_2 = cutlass.Float64(v_3) if valid else cutlass.Float64(0)
        acc2 = acc2 + cutlass.Float64(to_2)
""",
        "valid",
    ),
    "both": (
        """\
        shifted = cutlass.Float64(v_2) if valid else cutlass.Float64(0.0)
        to_1 = cutlass.Float64(shifted) if tile_mask else cutlass.Float64(0)
        v_3 = shifted * shifted
        to_2 = cutlass.Float64(v_3) if tile_mask else cutlass.Float64(0)
        acc1 = acc1 + cutlass.Float64(to_1)
        acc2 = acc2 + cutlass.Float64(to_2)
""",
        "tile_mask & valid",
    ),
}


@pytest.mark.parametrize("name", list(_MASKED))
def test_a_masked_lane_hands_its_mask_to_the_group(name: str) -> None:
    sums, mask = _MASKED[name]
    source = (
        "pivot_load = (x.iterator + base).load()\n"
        "pivot = cutlass.Float64(pivot_load)\n"
        "acc1 = cutlass.Float64(0)\n"
        "acc2 = cutlass.Float64(0)\n"
        "for offset in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(4)):\n"
        "    for lane in cutlass.range_constexpr(4):\n" + _LANE + sums
    ) + "total = acc1 + acc2\n"
    code = _run(source)
    # The pivot has the element's type: a masked lane enters as the pivot,
    # and the group counts every lane (its last argument).
    assert f"_fxs0_lanes.append(load if {mask} else pivot_load)" in code
    assert (
        f"_fxs0_valids.append(cutlass.Int32(1) if {mask} else cutlass.Int32(0))" in code
    )
    assert code.count("_cute_fx_group(") == 1
    assert "pivot_load, _fxs0_lanes, _fxs0_valids, True)" in code
    # Neither sum nor an fp64 value only they read is left in the lane.
    assert "acc1 = acc1 +" not in code and "acc2 = acc2 +" not in code
    assert "v_3" not in code and "to_1" not in code and "shifted" not in code


def test_a_masked_lane_without_a_pivot_of_its_type_enters_as_a_zero() -> None:
    sums, mask = _MASKED["deviation"]
    loop = (
        "acc1 = cutlass.Float64(0)\n"
        "acc2 = cutlass.Float64(0)\n"
        "for offset in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(4)):\n"
        "    for lane in cutlass.range_constexpr(4):\n"
    )
    zero = f"_fxs0_lanes.append(load if {mask} else cutlass.BFloat16(0))"
    # An fp16 pivot beside bf16 elements.
    other = (
        "pivot_load = (y.iterator + base).load()\n"
        "pivot = cutlass.Float64(pivot_load)\n"
        + loop
        + _LANE
        + sums
        + "total = acc1 + acc2\n"
    )
    code = _run(other, {"x": "cutlass.BFloat16", "y": "cutlass.Float16"})
    assert zero in code
    assert "pivot_load, _fxs0_lanes, _fxs0_valids, False)" in code
    # No pivot: the sums about zero.
    about_zero = (
        loop
        + _LANE.replace("v_2 = v_1 - pivot", "v_2 = cutlass.Float64(v_1)")
        + sums
        + "total = acc1 + acc2\n"
    )
    code = _run(about_zero)
    assert zero in code
    assert "None, _fxs0_lanes, _fxs0_valids, False)" in code


def test_one_sum_alone_takes_a_spare_for_the_other() -> None:
    source = """\
    acc = cutlass.Float64(0)
    for offset in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(1)):
        load = (x.iterator + offset).load()
        v_1 = cutlass.Float64(load)
        v_2 = v_1 * v_1
        acc = acc + cutlass.Float64(v_2)
    total = cutlass.Float64(acc)
    """
    expected = """\
    acc = cutlass.Float64(0)
    _fxs0_sx = cutlass.Int64(0)
    _fxs0_sxx = cutlass.Int64(0)
    _fxs0_n = cutlass.Int32(0)
    _fxs0_used = cutlass.Boolean(False)
    _fxs0_spare1 = cutlass.Float64(0)
    _fxs0_k, _fxs0_forced = _cute_fx_begin(None)
    for offset in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(1)):
        _fxs0_lanes = []
        _fxs0_valids = []
        load = (x.iterator + offset).load()
        _fxs0_lanes.append(load)
        _fxs0_valids.append(None)
        _fxs0_spare1, acc, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k = _cute_fx_group(_fxs0_spare1, acc, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k, _fxs0_forced, None, _fxs0_lanes, _fxs0_valids, False)
    _fxs0_spare1, acc = _cute_fx_finish(_fxs0_spare1, acc, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k, None)
    total = cutlass.Float64(acc)
    """
    assert _run(source) == _same(expected)


def test_sums_a_device_loop_restarts_each_trip_keep_their_order() -> None:
    # Accumulators a tile loop restarts and reads each trip: the statement
    # that holds the lane block is the group itself, a counted loop of
    # lanes that joins it.
    source = """\
    pivot_load = (x.iterator + base).load()
    pivot = cutlass.Float64(pivot_load)
    for tile in range(cutlass.Int32(0), cutlass.Int32(4096), cutlass.Int32(512)):
        acc = cutlass.Float64(0)
        for blk in range(4):
            for lane in cutlass.range_constexpr(2):
                load = (x.iterator + tile + blk * 2 + lane).load()
                v_1 = cutlass.Float64(load)
                v_2 = v_1 - pivot
                acc = acc + cutlass.Float64(v_2)
        total = total + cutlass.Float64(cute.arch.warp_reduction_sum(acc, threads_in_group=32))
    """
    lines = [line.strip() for line in _run(source).splitlines()]

    def at(text: str) -> int:
        (index,) = [i for i, line in enumerate(lines) if text in line]
        return index

    # The counted loop is unrolled into the group (eight lanes, one call).
    assert at("for blk in cutlass.range_constexpr(4):") > at("_fxs0_lanes = []")
    # The window is placed once, at the pivot, and outlives the trips; the
    # sums start again with the accumulator.
    assert at("_cute_fx_begin(pivot_load)") < at("for tile in range(")
    order = [
        at("acc = cutlass.Float64(0)"),
        at("_fxs0_sx = cutlass.Int64(0)"),
        at("_fxs0_lanes = []"),
        at("for blk in cutlass.range_constexpr(4):"),
        at("_fxs0_lanes.append(load)"),
        at("_cute_fx_group("),
        at("_cute_fx_finish("),
        at("total = total +"),
    ]
    assert order == sorted(order), order


def test_a_counted_loop_past_the_group_cap_keeps_its_trips() -> None:
    source = """\
    acc = cutlass.Float64(0)
    for blk in range(64):
        for lane in cutlass.range_constexpr(2):
            load = (x.iterator + blk * 2 + lane).load()
            v_1 = cutlass.Float64(load)
            acc = acc + cutlass.Float64(v_1)
    total = cutlass.Float64(acc)
    """
    code = _run(source)
    assert "for blk in range(64):" in code
    assert code.count("_cute_fx_group(") == 1


def test_a_trace_time_loop_around_the_sums_keeps_each_cells_group_inside() -> None:
    # A thread with two cells: the trace walks them, and each cell starts,
    # sums and reads its own accumulators.  The group is the cell's lanes,
    # ahead of the cell's conversion (not the loop over the cells).
    source = """\
for cell in cutlass.range_constexpr(2):
    pivot_load = (x.iterator + cell).load()
    pivot = cutlass.Float64(pivot_load)
    acc1 = cutlass.Float64(0)
    acc2 = cutlass.Float64(0)
    for lane in cutlass.range_constexpr(4):
        load = (x.iterator + cell + lane).load()
        v_1 = cutlass.Float64(load)
        v_2 = v_1 - pivot
        acc1 = acc1 + cutlass.Float64(v_2)
        v_3 = v_2 * v_2
        acc2 = acc2 + cutlass.Float64(v_3)
    total1 = cutlass.Float64(cute.arch.warp_reduction_sum(acc1, threads_in_group=2))
    total2 = cutlass.Float64(cute.arch.warp_reduction_sum(acc2, threads_in_group=2))
"""
    expected = """\
        for cell in cutlass.range_constexpr(2):
            pivot_load = (x.iterator + cell).load()
            pivot = cutlass.Float64(pivot_load)
            _fxs0_k, _fxs0_forced = _cute_fx_begin(pivot_load)
            acc1 = cutlass.Float64(0)
            acc2 = cutlass.Float64(0)
            _fxs0_sx = cutlass.Int64(0)
            _fxs0_sxx = cutlass.Int64(0)
            _fxs0_n = cutlass.Int32(0)
            _fxs0_used = cutlass.Boolean(False)
            _fxs0_lanes = []
            _fxs0_valids = []
            for lane in cutlass.range_constexpr(4):
                load = (x.iterator + cell + lane).load()
                _fxs0_lanes.append(load)
                _fxs0_valids.append(None)
            acc1, acc2, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k = _cute_fx_group(acc1, acc2, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k, _fxs0_forced, pivot_load, _fxs0_lanes, _fxs0_valids, False)
            acc1, acc2 = _cute_fx_finish(acc1, acc2, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k, pivot_load)
            total1 = cutlass.Float64(cute.arch.warp_reduction_sum(acc1, threads_in_group=2))
            total2 = cutlass.Float64(cute.arch.warp_reduction_sum(acc2, threads_in_group=2))
        """
    assert _run(source) == _same(expected)


def test_two_loops_are_two_sites() -> None:
    source = _PAIR.replace(
        "        v_3 = v_2 * v_2\n        acc2 = acc2 + cutlass.Float64(v_3)\n", ""
    ).replace(
        "total1 =",
        "for offset in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(1)):\n"
        "    load_b = (x.iterator + offset).load()\n"
        "    w_1 = cutlass.Float64(load_b)\n"
        "    w_2 = w_1 - pivot\n"
        "    w_3 = w_2 * w_2\n"
        "    acc2 = acc2 + cutlass.Float64(w_3)\n"
        "total1 =",
    )
    lines = _run(source).splitlines()
    begins = [i for i, line in enumerate(lines) if "_cute_fx_begin(" in line]
    zeros = [i for i, line in enumerate(lines) if "_sx = cutlass.Int64(0)" in line]
    finishes = [i for i, line in enumerate(lines) if "_cute_fx_finish(" in line]
    loops = [i for i, line in enumerate(lines) if line.startswith("for offset")]
    # Both windows sit at the pivot; each site's sums start ahead of its own
    # loop and convert behind it, and neither accumulator is read in between.
    assert len(begins) == len(zeros) == len(finishes) == len(loops) == 2
    assert max(begins) < min(zeros)
    assert zeros[0] < loops[0] < finishes[0] < zeros[1] < loops[1] < finishes[1]


def test_a_pivot_read_back_from_a_loads_first_list_keeps_its_site() -> None:
    # The cells a thread walks one after the other: the pivot's element is
    # bound in the loads loop and again in the cell's own statements.
    source = """\
    pivots = []
    for cell in cutlass.range_constexpr(2):
        pivot_load = (x.iterator + cell).load()
        pivots.append(pivot_load)
    for cell in cutlass.range_constexpr(2):
        pivot_load = pivots[cell]
        pivot = cutlass.Float64(pivot_load)
        acc = cutlass.Float64(0)
        for offset in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(1)):
            load = (x.iterator + offset).load()
            v_1 = cutlass.Float64(load)
            v_2 = v_1 - pivot
            acc = acc + cutlass.Float64(v_2)
        total = cutlass.Float64(acc)
    """
    code = _run(source)
    assert code.count("_cute_fx_begin(pivot_load)") == 1
    assert "_cute_fx_finish(acc, _fxs0_spare2," in code
    # Rebound between the pivot and the end of the loop, it is another value
    # by the time the helpers read it.
    rebound = source.replace(
        "        acc = cutlass.Float64(0)\n",
        "        acc = cutlass.Float64(0)\n        pivot_load = pivots[0]\n",
    )
    assert _run(rebound) == _same(rebound)


# ``_PAIR`` with the sum of deviations alone.
_ONE_SUM = (
    _PAIR.replace("acc2 = cutlass.Float64(0)\n", "")
    .replace("        v_3 = v_2 * v_2\n", "")
    .replace("        acc2 = acc2 + cutlass.Float64(v_3)\n", "")
    .replace(
        "total2 = cutlass.Float64(cute.arch.warp_reduction_sum(acc2, threads_in_group=2))\n",
        "",
    )
)


def _masked_pair(mask: str = "keep") -> str:
    """``_PAIR`` with both sums' addends selected against zero by ``mask``."""
    return _PAIR.replace(
        "        acc1 = acc1 + cutlass.Float64(v_2)\n",
        f"        v_4 = v_2 if {mask} else cutlass.Float64(0)\n"
        "        acc1 = acc1 + cutlass.Float64(v_4)\n",
    ).replace(
        "        acc2 = acc2 + cutlass.Float64(v_3)\n",
        f"        v_5 = v_3 if {mask} else cutlass.Float64(0)\n"
        "        acc2 = acc2 + cutlass.Float64(v_5)\n",
    )


def test_an_element_or_a_mask_bound_again_before_its_sum_keeps_the_statements() -> None:
    # The lane's entry in the group's lists stands at the block's first
    # accumulation and reads the element and its mask there, once for both
    # sums: one that a statement in between stores again, before or behind
    # that entry, would be another value than a term read.
    lane = "        v_2 = v_1 - pivot\n"
    first = "        acc1 = acc1 + cutlass.Float64(v_4)\n"
    masked = _masked_pair()
    assert _run(masked).count("_cute_fx_group(") == 1
    # (an intermediate bound again to the same value: the sums still move)
    again = _PAIR.replace(lane, lane + "        v_1 = cutlass.Float64(load)\n")
    assert _run(again).count("_cute_fx_group(") == 1
    changed = {
        # the element, between its widening and the first sum
        "element": _PAIR.replace(lane, lane + "        load = loads[0]\n"),
        # the mask, between the first sum's read of it and that sum
        "mask_ahead": masked.replace(first, "        keep = keep & other\n" + first),
        # ... and between the first sum and the second sum's read of it
        "mask_behind": masked.replace(first, first + "        keep = keep & other\n"),
        # an intermediate that a branch may store again ahead of its reader
        "branch": _PAIR.replace(
            lane,
            "        if reset:\n            v_1 = cutlass.Float64(0)\n" + lane,
        ),
        # a mask read through a subscript, stored through it in between
        "subscript": _masked_pair("flags[lane]").replace(
            first, "        flags[lane] = other\n" + first
        ),
        # a mask that reads the accumulator, which is no sum while the
        # group's sums are in integers (one sum, so that nothing else of
        # the lane block stands between the mask and the lane's entry)
        "accumulator": _ONE_SUM.replace(
            "acc1 = acc1 + cutlass.Float64(v_2)",
            "acc1 = acc1 + cutlass.Float64(v_2 if acc1 == 0 else cutlass.Float64(0))",
        ),
    }
    assert _run(_ONE_SUM).count("_cute_fx_group(") == 1
    assert _run(_masked_pair("flags[lane]")).count("_cute_fx_group(") == 1
    for name, source in changed.items():
        assert source not in (_PAIR, masked, _ONE_SUM), name
        assert _run(source) == _same(source), name


# What the pass leaves as it is, each a change to ``_PAIR``.
_LEFT = {
    # fp64 elements are what the sums already are.
    "fp64_elements": (_PAIR, {"x": "cutlass.Float64"}),
    "untyped_tensor": (_PAIR, {}),
    # A sum read while it runs is a running value, not a thread's total.
    "read_in_the_loop": (
        _PAIR.replace(
            "    loads = []\n", "    loads = []\n    seen = cutlass.Float64(acc1)\n"
        ),
        None,
    ),
    "second_accumulation": (
        _PAIR.replace("total1 =", "acc1 = acc1 + cutlass.Float64(extra)\ntotal1 =", 1),
        None,
    ),
    "pivot_rebound": (
        _PAIR.replace(
            "acc1 = cutlass.Float64(0)\n",
            "acc1 = cutlass.Float64(0)\npivot_load = (x.iterator + other).load()\n",
        ),
        None,
    ),
    "fp64_pivot": (
        _PAIR.replace("pivot = cutlass.Float64(pivot_load)", "pivot = scale * 2.0"),
        None,
    ),
    "products": (_PAIR.replace("v_3 = v_2 * v_2", "v_3 = v_2 * v_1"), None),
    # A pair goes together or not at all.
    "nonzero_start": (
        _PAIR.replace("acc1 = cutlass.Float64(0)", "acc1 = cutlass.Float64(1)"),
        None,
    ),
    "register_fragments": (
        _PAIR.replace("acc1 = acc1 +", "frag[lane] = frag[lane] +").replace(
            "acc2 = acc2 +", "frag2[lane] = frag2[lane] +"
        ),
        None,
    ),
}


@pytest.mark.parametrize("name", list(_LEFT))
def test_other_sums_stay_as_they_are(name: str) -> None:
    source, tensor_dtypes = _LEFT[name]
    code = _run(source, tensor_dtypes)
    if name == "products":
        # The sum of deviations still qualifies, alone.
        assert code.count("_cute_fx_group(") == 1
        assert "acc2 = acc2 +" in code and "_fxs0_spare2" in code
    else:
        assert code == _same(source)


# fp32 elements: the sum of a bf16 load and an fp32 load, as a residual add
# ahead of a normalization forms it, and its first element as the pivot.
_WIDE_PAIR = """\
load_1 = (x.iterator + base).load()
v_1 = cutlass.Float32(load_1)
load_2 = (r.iterator + base).load()
first = v_1 + load_2
pivot = cutlass.Float64(first)
acc1 = cutlass.Float64(0)
acc2 = cutlass.Float64(0)
for offset in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(8)):
    for lane in cutlass.range_constexpr(4):
        load_3 = cutlass.Uint16(cache[lane]).bitcast(cutlass.BFloat16)
        v_3 = cutlass.Float32(load_3)
        load_4 = (r.iterator + offset + lane).load()
        summed = v_3 + load_4
        v_5 = cutlass.Float64(summed)
        v_6 = v_5 - pivot
        acc1 = acc1 + cutlass.Float64(v_6)
        v_7 = v_6 * v_6
        acc2 = acc2 + cutlass.Float64(v_7)
total1 = cutlass.Float64(cute.arch.warp_reduction_sum(acc1, threads_in_group=2))
total2 = cutlass.Float64(cute.arch.warp_reduction_sum(acc2, threads_in_group=2))
"""
_MIXED = {"x": "cutlass.BFloat16", "r": "cutlass.Float32"}


def test_a_pair_of_fp32_deviation_sums_moves_to_the_limb_sums() -> None:
    state = "_fxs0_xh, _fxs0_xl, _fxs0_hh, _fxs0_hl, _fxs0_ll, _fxs0_n, _fxs0_base"
    expected = f"""\
        load_1 = (x.iterator + base).load()
        v_1 = cutlass.Float32(load_1)
        load_2 = (r.iterator + base).load()
        first = v_1 + load_2
        pivot = cutlass.Float64(first)
        _fxs0_base, _fxs0_forced = _cute_fxw_begin(first)
        acc1 = cutlass.Float64(0)
        acc2 = cutlass.Float64(0)
        _fxs0_xh = cutlass.Int64(0)
        _fxs0_xl = cutlass.Int64(0)
        _fxs0_hh = cutlass.Uint64(0)
        _fxs0_hl = cutlass.Uint64(0)
        _fxs0_ll = cutlass.Uint64(0)
        _fxs0_n = cutlass.Int32(0)
        _fxs0_used = cutlass.Boolean(False)
        for offset in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(8)):
            _fxs0_lanes = []
            _fxs0_valids = []
            for lane in cutlass.range_constexpr(4):
                load_3 = cutlass.Uint16(cache[lane]).bitcast(cutlass.BFloat16)
                v_3 = cutlass.Float32(load_3)
                load_4 = (r.iterator + offset + lane).load()
                summed = v_3 + load_4
                _fxs0_lanes.append(summed)
                _fxs0_valids.append(None)
            acc1, acc2, _fxs0_used, {state} = _cute_fxw_group(acc1, acc2, _fxs0_used, {state}, _fxs0_forced, first, _fxs0_lanes, _fxs0_valids)
        acc1, acc2 = _cute_fxw_finish(acc1, acc2, _fxs0_used, {state}, first)
        total1 = cutlass.Float64(cute.arch.warp_reduction_sum(acc1, threads_in_group=2))
        total2 = cutlass.Float64(cute.arch.warp_reduction_sum(acc2, threads_in_group=2))
        """
    assert _run(_WIDE_PAIR, _MIXED) == _same(expected)


def test_an_fp32_pivot_or_element_alone_takes_the_limb_sums() -> None:
    # A 16-bit element beside an fp32 pivot, and an fp32 element beside a
    # 16-bit pivot: either needs the 24 bits of the limbs.  Two 16-bit ones
    # keep the 64-bit sums.
    narrow_element = _WIDE_PAIR.replace(
        "v_5 = cutlass.Float64(summed)", "v_5 = cutlass.Float64(load_3)"
    )
    code = _run(narrow_element, _MIXED)
    assert "_cute_fxw_begin(first)" in code
    assert "_fxs0_lanes.append(load_3)" in code and "_cute_fxw_group(" in code
    narrow_pivot = _WIDE_PAIR.replace(
        "pivot = cutlass.Float64(first)", "pivot = cutlass.Float64(load_1)"
    )
    code = _run(narrow_pivot, _MIXED)
    assert "_cute_fxw_begin(load_1)" in code
    assert "_fxs0_lanes.append(summed)" in code and "_cute_fxw_group(" in code
    both = narrow_element.replace(
        "pivot = cutlass.Float64(first)", "pivot = cutlass.Float64(load_1)"
    )
    code = _run(both, _MIXED)
    assert "_cute_fx_begin(load_1)" in code and "_cute_fxw" not in code


def test_fp32_lanes_are_summed_sixteen_at_a_time() -> None:
    # A counted loop of eight trips around eight lanes joins the group,
    # unrolled at trace time (64 lanes, as for 16-bit elements); the sums
    # follow every second trip, which starts the lists again.
    source = _WIDE_PAIR.replace(
        "    for lane in cutlass.range_constexpr(4):\n",
        "    for trip in range(8):\n      for lane in cutlass.range_constexpr(8):\n",
    ).replace("\n        ", "\n          ")
    code = _run(source, _MIXED)
    loop = next(
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For) and ast.unparse(node.target) == "trip"
    )
    assert ast.unparse(loop.iter) == "cutlass.range_constexpr(8)"
    flush = loop.body[-1]
    assert isinstance(flush, ast.If)
    assert ast.unparse(flush.test) == "cutlass.const_expr(trip % 2 == 1)"
    lines = [ast.unparse(statement) for statement in flush.body]
    assert lines[0].startswith("acc1, acc2, _fxs0_used, _fxs0_xh") and (
        "= _cute_fxw_group(" in lines[0]
    )
    assert lines[1:] == ["_fxs0_lanes = []", "_fxs0_valids = []"]
    # Nothing is left behind the loop: its trips divide into the groups.
    assert code.count("_cute_fxw_group(") == 1
    # Three trips of eight lanes: groups of two trips, and one trip left
    # for the sums behind the loop.
    odd = _run(source.replace("range(8)", "range(3)"), _MIXED)
    assert odd.count("_cute_fxw_group(") == 2
    assert "cutlass.const_expr(trip % 2 == 1)" in odd
    # Two trips are sixteen lanes: one group, as before.
    whole = _run(source.replace("range(8)", "range(2)"), _MIXED)
    assert whole.count("_cute_fxw_group(") == 1 and "const_expr(trip" not in whole
    # 16-bit elements keep one group of 64 lanes.
    narrow = _run(
        _PAIR.replace(
            "    for lane in cutlass.range_constexpr(4):\n        load = loads[lane]\n",
            "    for trip in range(8):\n      for lane in cutlass.range_constexpr(8):\n        load = (x.iterator + offset + trip + lane).load()\n",
        )
        .replace("\n        v_", "\n          v_")
        .replace("\n        acc", "\n          acc")
        .replace(
            "\n        load = (x.iterator + offset + trip",
            "\n          load = (x.iterator + offset + trip",
        )
    )
    assert narrow.count("_cute_fx_group(") == 1 and "const_expr(trip" not in narrow
    assert "for trip in cutlass.range_constexpr(8)" in narrow


def test_an_fp32_value_of_unknown_arithmetic_keeps_the_statements() -> None:
    # The element must be an fp32 value by its bindings: loads, conversions
    # to fp32 and sums, differences, products and fused multiply-adds of
    # such and of Python numbers.  A quotient, a name of no known type or
    # another call is not read as one.
    for binding in (
        "summed = v_3 / load_4",
        "summed = cute.math.absf(v_3)",
        "summed = v_3 + scale",
        "summed = cute.math.fma(v_3, scale, load_4)",
        "summed = v_3 if keep else 1.5",
        # An integer past 32 bits is an Int64 to the CuTe DSL, and the fp32
        # value it meets becomes an fp64 one: no fp32 element.  By the
        # number's value at trace time, not by its literals.
        "summed = v_3 + 2147483648",
        "summed = v_3 - 2147483648",
        "summed = v_3 - -2147483649",
        "summed = v_3 * (65536 * 65536)",
        "summed = v_3 + wide",
        "summed = v_3 * (wide - 1) + load_4",
        "summed = cute.math.fma(v_3, 4294967296, load_4)",
    ):
        source = "wide = 1 << 31\nbig = 46341 * 46341\n" + _WIDE_PAIR.replace(
            "summed = v_3 + load_4", binding
        )
        assert _run(source, _MIXED) == _same(source), binding
    # (a product of two 32-bit integers that leaves 32 bits)
    source = "big = 46341 * 46341\n" + _WIDE_PAIR.replace(
        "summed = v_3 + load_4", "summed = v_3 + big"
    )
    assert _run(source, _MIXED) == _same(source)


@pytest.mark.parametrize(
    "binding",
    [
        # A Python number takes the type of the fp32 value it meets.
        "summed = v_3 + 1.5",
        "summed = 2 * v_3 - load_4",
        "summed = load_4 + v_3 * alpha",
        "summed = -v_3 + load_4",
        # The integers of 32 bits, at both ends, and a float past them.
        "summed = v_3 + 2147483647",
        "summed = v_3 + -2147483648",
        "summed = v_3 * (46340 * 46340) + load_4 * 4294967296.0",
        "summed = v_3 * (alpha * 3) - (2 - 5) * load_4",
        # A conversion to fp32 is an fp32 value whatever it converts: a
        # dropout mask times the element, as a residual add forms it.
        "summed = load_4 + cutlass.Float32(keep) * v_3 * alpha",
        "summed = cute.math.fma(cutlass.Float32(keep) * v_3, alpha, load_4)",
    ],
)
def test_an_fp32_value_the_lanes_compute_takes_the_limb_sums(binding: str) -> None:
    source = "alpha = 1.1111111111111112\n" + _WIDE_PAIR.replace(
        "summed = v_3 + load_4", binding
    )
    code = _run(source, _MIXED)
    assert "_cute_fxw_begin(first)" in code
    assert "_fxs0_lanes.append(summed)" in code and "_cute_fxw_group(" in code
    assert "cutlass.Float64(summed)" not in code


def test_an_element_load_with_a_cache_hint_keeps_its_type() -> None:
    # A hinted element load is its tensor's element, in the pivot and in the
    # lanes; a helper that names another type than its tensor's is not read.
    plain = "load_2 = (r.iterator + base).load()"
    lane = "load_4 = (r.iterator + offset + lane).load()"
    for helper, policy in (
        ("_cute_scalar_policy_load", "streaming"),
        ("_cute_element_policy_load", "l1_l2_last"),
    ):
        hinted = _WIDE_PAIR.replace(
            plain, f"load_2 = {helper}(r.iterator + base, cutlass.Float32, '{policy}')"
        ).replace(
            lane,
            f"load_4 = {helper}(r.iterator + offset + lane, cutlass.Float32, '{policy}')",
        )
        code = _run(hinted, _MIXED)
        assert "_cute_fxw_begin(first)" in code and "_cute_fxw_group(" in code
        other = _WIDE_PAIR.replace(
            plain, f"load_2 = {helper}(r.iterator + base, cutlass.Int32, '{policy}')"
        )
        assert _run(other, _MIXED) == _same(other)


# --------------------------------------------------------------------------
# The knob and the renders
# --------------------------------------------------------------------------


@helion.kernel(static_shapes=True)
def _moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per (split, channel): the fp64 sums of the rows' deviations from the
    first row and of their squares (the split BatchNorm statistics of the
    better-benchmark ports)."""
    splits, rows, channels = x.shape
    first = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    second = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    for tile_s, tile_c in hl.tile([splits, channels]):
        pivot = x[tile_s, 0, tile_c].to(torch.float64)
        shifted = x[tile_s, :, tile_c].to(torch.float64) - pivot[:, None, :]
        shifted_sum = torch.sum(shifted, dim=1)
        shifted_sq = torch.sum(shifted * shifted, dim=1)
        first[tile_s, tile_c] = shifted_sum
        second[tile_s, tile_c] = shifted_sq
    return first, second


@helion.kernel(static_shapes=True)
def _moments_about(
    x: torch.Tensor, center: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The sums of ``_moments`` about an element of another tensor: a pivot
    that is none of the summed elements."""
    splits, rows, channels = x.shape
    first = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    second = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    for tile_s, tile_c in hl.tile([splits, channels]):
        pivot = center[tile_s, tile_c].to(torch.float64)
        shifted = x[tile_s, :, tile_c].to(torch.float64) - pivot[:, None, :]
        first[tile_s, tile_c] = torch.sum(shifted, dim=1)
        second[tile_s, tile_c] = torch.sum(shifted * shifted, dim=1)
    return first, second


@helion.kernel(static_shapes=True)
def _dropped_moments(
    x: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The sums of ``_moments`` over the fp32 sum of a residual add behind a
    dropout: an fp32 element plus a masked, scaled 16-bit one, about its
    first row formed again from the inputs.  (The scale's product is exact
    in fp32, so the sum is the same value with and without a contraction.)"""
    splits, rows, channels = x.shape
    first = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    second = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    for tile_s, tile_c in hl.tile([splits, channels]):
        wide = x[tile_s, :, tile_c].to(torch.float32)
        summed = torch.add(
            residual[tile_s, :, tile_c],
            (wide > 0.25).to(torch.float32) * wide,
            alpha=1.5,
        )
        head = x[tile_s, 0, tile_c].to(torch.float32)
        pivot = torch.add(
            residual[tile_s, 0, tile_c],
            (head > 0.25).to(torch.float32) * head,
            alpha=1.5,
        ).to(torch.float64)
        shifted = summed.to(torch.float64) - pivot[:, None, :]
        shifted_sum = torch.sum(shifted, dim=1)
        shifted_sq = torch.sum(shifted * shifted, dim=1)
        first[tile_s, tile_c] = shifted_sum
        second[tile_s, tile_c] = shifted_sq
    return first, second


@helion.kernel(static_shapes=True)
def _raw_moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The same sums about zero, each stored as it is taken (two loops)."""
    splits, rows, channels = x.shape
    first = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    second = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    for tile_s, tile_c in hl.tile([splits, channels]):
        values = x[tile_s, :, tile_c].to(torch.float64)
        first[tile_s, tile_c] = torch.sum(values, dim=1)
        second[tile_s, tile_c] = torch.sum(values * values, dim=1)
    return first, second


@helion.kernel(static_shapes=True)
def _tiled_moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # The rows in a tile loop of their own, inside the grid's tile.
    splits, rows, channels = x.shape
    first = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    second = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    for tile_s, tile_c in hl.tile([splits, channels]):
        acc1 = hl.zeros([tile_s, tile_c], dtype=torch.float64)
        acc2 = hl.zeros([tile_s, tile_c], dtype=torch.float64)
        for tile_r in hl.tile(rows):
            values = x[tile_s, tile_r, tile_c].to(torch.float64)
            acc1 = acc1 + torch.sum(values, dim=1)
            acc2 = acc2 + torch.sum(values * values, dim=1)
        first[tile_s, tile_c] = acc1
        second[tile_s, tile_c] = acc2
    return first, second


@helion.kernel(static_shapes=True)
def _fp32_moments(x: torch.Tensor) -> torch.Tensor:
    splits, rows, channels = x.shape
    out = torch.empty([splits, channels], dtype=torch.float32, device=x.device)
    for tile_s, tile_c in hl.tile([splits, channels]):
        out[tile_s, tile_c] = torch.sum(x[tile_s, :, tile_c].to(torch.float32), dim=1)
    return out


# Layouts of the statistics kernels: a thread's lanes unrolled loads first
# (one group of eight), one lane at a time, a row count the lanes do not
# divide (masked lanes), one thread a cell (runs past 255 elements), and a
# thread with two cells, walked by a trace-time loop around the sums.
_LAYOUTS = {
    "unroll8": {
        "block_sizes": [1, 16],
        "num_threads": [0, 16, 2],
        "reduction_loops": [16],
        "cute_lane_unroll": 8,
    },
    "lanes": {
        "block_sizes": [1, 16],
        "num_threads": [0, 16, 2],
        "reduction_loops": [4],
    },
    "one_thread": {
        "block_sizes": [1, 32],
        "num_threads": [0, 32, 1],
        "reduction_loops": [8],
        "cute_lane_unroll": 8,
    },
    "two_cells": {
        "block_sizes": [2, 8],
        "num_threads": [1, 8, 4],
        "reduction_loops": [None],
        "cute_lane_unroll": 8,
        "cute_reduction_reloads": ["register_prefetch"],
    },
}


# Layouts whose cells are whole warps, for the fold of a cell's limb sums in
# integers (``cute_fixed_point_fold``): one cell a CTA on one warp, on two,
# on four with the statistics behind the fold on its owner lane, and two
# cells a CTA of two warps each.
_FOLD_LAYOUTS = {
    "one_warp": {
        "block_sizes": [1, 1],
        "num_threads": [0, 1, 32],
        "reduction_loops": [512],
        "cute_lane_unroll": 8,
    },
    "two_warps": {
        "block_sizes": [1, 1],
        "num_threads": [0, 1, 64],
        "reduction_loops": [512],
        "cute_lane_unroll": 8,
    },
    "four_warps_owner": {
        "block_sizes": [1, 1],
        "num_threads": [0, 1, 128],
        "reduction_loops": [512],
        "cute_lane_unroll": 4,
        "cute_owner_epilogue": True,
    },
    "two_groups": {
        "block_sizes": [1, 2],
        "num_threads": [0, 2, 64],
        "reduction_loops": [512],
        "cute_lane_unroll": 8,
    },
}


def _config(layout: str, on: bool = True, fold: bool = False) -> helion.Config:
    knobs = {**_LAYOUTS, **_FOLD_LAYOUTS}[layout]
    if fold:
        return helion.Config(
            **knobs, cute_fixed_point_sums=on, cute_fixed_point_fold=True
        )
    return helion.Config(**knobs, cute_fixed_point_sums=on)


def _shape(layout: str) -> tuple[int, int, int]:
    # 100 rows leave the eight-lane groups a masked tail; 600 rows on one
    # thread pass the 255 elements the integer sums hold three times, and on
    # 64 or 128 threads leave the last lanes of a cell masked.
    return {
        "unroll8": (8, 100, 48),
        "lanes": (8, 96, 48),
        "one_thread": (4, 600, 64),
        "two_cells": (8, 100, 48),
        "one_warp": (4, 600, 16),
        "two_warps": (4, 600, 16),
        "four_warps_owner": (4, 600, 16),
        "two_groups": (4, 600, 16),
    }[layout]


def _render(
    kernel: helion.Kernel,
    layout: str,
    on: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    fold: bool = False,
) -> str:
    args = (torch.empty(*_shape(layout), dtype=dtype),)
    with mock_cuda_unavailable(), forbid_native_compile():
        return cpu_bind(kernel, args).to_code(_config(layout, on, fold))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_an_unversioned_aot_bundle_keeps_the_fp64_statements(
    dtype: torch.dtype, tmp_path: Path
) -> None:
    # The integer sums are calls of ``fixed_point_sums_runtime``, an import
    # that a standalone export of an unversioned AOT bundle does not take:
    # a binding whose code such a bundle may hold renders the knob-off code
    # for a config that names the knob, and the export takes it.  A stage
    # of such a kernel, which is rendered in an environment of its own
    # while the kernel's waits (``CompileEnvironment.owners``: a companion
    # root's code is the kernel's), generates what the kernel generates.
    # No exported stage carries the knob today (a bundle refuses the
    # companion pipeline, and the stages of a split-K and a ragged-K GEMM
    # are rendered at configs that do not name it): the stage here is a
    # second binding, rendered while the held one's environment waits.
    args = (torch.empty(*_shape("unroll8"), dtype=dtype),)
    wide = (torch.empty(*_shape("one_warp"), dtype=dtype),)
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_moments, args)
        on = bound.to_code(_config("unroll8"))
        assert "_cute_fx" in on
        held = cpu_bind(_moments, args)
        held.config_spec.unversioned_aot_owner = True
        assert held.config_spec.unversioned_aot_code
        stage = cpu_bind(_moments, args)
        with held.env, held.env.suspend():
            assert CompileEnvironment.owners() == (held.env,)
            staged = stage.to_code(_config("unroll8"))
            assert staged == stage.to_code(_config("unroll8", on=False))
        assert "_cute_fx" not in staged and stage.to_code(_config("unroll8")) == on
        code = held.to_code(_config("unroll8"))
        assert "_cute_fx" not in code and "fixed_point_sums_runtime" not in code
        assert code == held.to_code(_config("unroll8", on=False))
        if dtype == torch.float32:
            # ... and so for the fold of the limb sums (offered for fp32
            # elements alone).
            assert "_cute_fxw_warp_fold(" in cpu_bind(_moments, wide).to_code(
                _config("one_warp", fold=True)
            )
            held = cpu_bind(_moments, wide)
            held.config_spec.unversioned_aot_owner = True
            code = held.to_code(_config("one_warp", fold=True))
            assert "_cute_fx" not in code and "fixed_point_sums_runtime" not in code
    generate_standalone_file("_moments", [code], "", tmp_path)
    with pytest.raises(ValueError, match="unsupported Helion import"):
        generate_standalone_file("_moments", [on], "", tmp_path)


def test_a_tensor_named_like_a_helper_keeps_its_kernel_exportable(
    tmp_path: Path,
) -> None:
    # The helpers of the integer sums and of the lane quotients are imported
    # under the names their calls have.  A kernel that gives its tensors
    # those names calls none of them, and its module imports none: the host
    # function reads its own parameters, and the export takes the module.
    def add(
        _cute_fx_begin: torch.Tensor,
        _cute_fx_group: torch.Tensor,
        _cute_fx_finish: torch.Tensor,
        _cute_lane_quotients: torch.Tensor,
    ) -> torch.Tensor:
        out = torch.empty_like(_cute_fx_begin)
        for tile in hl.tile(out.size(0)):
            out[tile] = (
                _cute_fx_begin[tile]
                + _cute_fx_group[tile]
                + _cute_fx_finish[tile]
                + _cute_lane_quotients[tile]
            )
        return out

    kernel = helion.kernel(
        add, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with mock_cuda_unavailable(), forbid_native_compile():
        held = cpu_bind(kernel, tuple(torch.empty(1 << 10) for _ in range(4)))
        held.config_spec.unversioned_aot_owner = True
        code = held.to_code(held.config_spec.default_config())
    assert "def add(_cute_fx_begin: torch.Tensor, _cute_fx_group: " in code
    assert "from helion._compiler" not in code, code
    generate_standalone_file("add", [code], "", tmp_path)


def test_the_knob_is_offered_where_an_fp64_sum_reads_narrower_floats() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        spec = cpu_bind(
            _moments, (torch.empty(8, 96, 48, dtype=torch.bfloat16),)
        ).config_spec
        assert spec.cute_fixed_point_sum_sites
        assert "cute_fixed_point_sums" in spec._flat_fields()
        assert spec.default_config().config["cute_fixed_point_sums"] is False
        groups = [
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ]
        assert len(groups) == 1 and groups[0].witnesses
        # Each carrier is a compiler seed with one cell of the grid a thread
        # and no vector lanes, and its witness sums that cell in integers.
        bound = cpu_bind(_moments, (torch.empty(8, 96, 48, dtype=torch.bfloat16),))
        for witness in groups[0].witnesses:
            carrier = witness.carrier.config
            assert set(carrier["cute_vector_widths"]) == {1}
            assert carrier["block_sizes"] == carrier["num_threads"][:2]
            on = helion.Config.from_dict(carrier | {"cute_fixed_point_sums": True})
            assert "_cute_fx_group(" in bound.to_code(on)
        # fp32 elements are offered as well.
        wide = cpu_bind(
            _moments, (torch.empty(8, 96, 48, dtype=torch.float32),)
        ).config_spec
        assert wide.cute_fixed_point_sum_sites
        assert "cute_fixed_point_sums" in wide._flat_fields()
        # fp64 elements, or no fp64 sum: not offered, and rejected.
        for kernel, dtype in (
            (_moments, torch.float64),
            (_fp32_moments, torch.bfloat16),
        ):
            other = cpu_bind(kernel, (torch.empty(8, 96, 48, dtype=dtype),)).config_spec
            assert not other.cute_fixed_point_sum_sites
            assert "cute_fixed_point_sums" not in other._flat_fields()
            with pytest.raises(helion.exc.InvalidConfig, match="requires an fp64 sum"):
                other.normalize(_config("lanes").config)


def test_a_carrier_with_reduction_threads_has_a_twin_of_one_thread_a_cell() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_moments, (torch.empty(8, 96, 48, dtype=torch.bfloat16),))
        (group,) = [
            group
            for group in bound.config_spec.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ]
        carriers = [witness.carrier.config for witness in group.witnesses]
        # The reduction is the last block; a single twin moves its threads
        # onto the grid's innermost dim (the same CTA, one thread a cell)
        # and is otherwise its carrier.
        twins = [
            (carrier, twin)
            for carrier, twin in itertools.pairwise(carriers)
            if carrier["num_threads"][-1] > 1
            and twin["num_threads"][-1] == 1
            and twin["num_threads"][-2]
            == carrier["num_threads"][-2] * carrier["num_threads"][-1]
            and twin["block_sizes"][-1] == twin["num_threads"][-2]
            and twin["reduction_loops"] == carrier["reduction_loops"]
        ]
        assert twins, carriers
        carrier, twin = twins[0]
        code = bound.to_code(
            helion.Config.from_dict(twin | {"cute_fixed_point_sums": True})
        )
        # One conversion a cell and no fold across threads.
        assert code.count("_cute_fx_group(") == 1
        assert "threads_in_group=1)" in code
        folded = bound.to_code(
            helion.Config.from_dict(carrier | {"cute_fixed_point_sums": True})
        )
        assert "threads_in_group=1)" not in folded


def test_a_carrier_with_an_inner_tile_loop_has_a_twin_of_one_unrolled_block() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            _tiled_moments, (torch.empty(4, 4096, 64, dtype=torch.bfloat16),)
        )
        spec = bound.config_spec
        (group,) = [
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ]
        carriers = [witness.carrier.config for witness in group.witnesses]
        # The inner tile is the last block; a twin gives each of its threads
        # eight lanes, all unrolled, and is otherwise its carrier.
        twins = [
            (carrier, twin)
            for carrier, twin in itertools.pairwise(carriers)
            if twin["cute_lane_unroll"] == 8
            and twin["block_sizes"][-1] == 8 * twin["num_threads"][-1]
            and twin["block_sizes"][-1] != carrier["block_sizes"][-1]
            and twin["block_sizes"][:-1] == carrier["block_sizes"][:-1]
            and twin["num_threads"] == carrier["num_threads"]
        ]
        assert twins, carriers
        _carrier, twin = twins[0]
        on = helion.Config.from_dict(twin | {"cute_fixed_point_sums": True})
        code = bound.to_code(on)
        # The twin's eight lanes are one group.
        assert code.count("_cute_fx_group(") == 1
        assert "cutlass.range_constexpr(8)" in code
        # A kernel whose rows are a full slice has no inner tile: no twin.
        plain = cpu_bind(
            _moments, (torch.empty(8, 96, 48, dtype=torch.bfloat16),)
        ).config_spec
        (plain_group,) = [
            group
            for group in plain.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ]
        for witness in plain_group.witnesses:
            carrier = witness.carrier.config
            assert carrier["block_sizes"] == carrier["num_threads"][:2]


def test_a_seed_that_loads_a_grid_dim_in_packets_has_a_packet_twin() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            _tiled_moments, (torch.empty(4, 4096, 64, dtype=torch.bfloat16),)
        )
        spec = bound.config_spec
        (group,) = [
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ]
        carriers = [witness.carrier.config for witness in group.witnesses]
        # The first seed's two column threads load eight columns each, beside
        # sixteen row threads; its carrier keeps the threads, a column each.
        seed = spec.compiler_seed_configs[0].config
        assert (seed["block_sizes"], seed["num_threads"]) == ([1, 16, 128], [1, 2, 16])
        assert seed["cute_vector_widths"] == [1, 8, 1]
        first, twin = carriers[:2]
        assert (first["block_sizes"], first["num_threads"]) == ([1, 2, 128], [1, 2, 16])
        # The twin's warp is one packet's columns side by side, a thread
        # each, on the four row threads the CTA has left: sixteen lanes each
        # a trip, in two unrolled blocks.
        assert (twin["block_sizes"], twin["num_threads"]) == ([1, 8, 64], [1, 8, 4])
        assert twin["cute_lane_unroll"] == 8
        assert twin["cute_vector_widths"] == [1, 1, 1]
        assert twin["cute_defer_tile_reduce"] is True
        # One twin a kernel: the later seeds load packets too.
        assert [carrier["num_threads"][1] for carrier in carriers].count(8) == 1
        code = bound.to_code(
            helion.Config.from_dict(twin | {"cute_fixed_point_sums": True})
        )
        assert "block=(8, 4, 1)" in code
        assert code.count("_cute_fx_group(") == 1
        assert "lane_2_blk in cutlass.range_constexpr(2)" in code
        assert code.count("lane_2_u in cutlass.range_constexpr(8)") == 2
        # A kernel whose seeds load no grid dim in packets (its rows are a
        # full slice, loaded in packets along the reduction) has no such
        # twin: each carrier is a seed's threads, or all of them on the grid.
        plain = cpu_bind(
            _moments, (torch.empty(8, 96, 48, dtype=torch.bfloat16),)
        ).config_spec
        (plain_group,) = [
            group
            for group in plain.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ]
        assert [
            witness.carrier.config["num_threads"] for witness in plain_group.witnesses
        ] == [[1, 8, 8], [1, 64, 1], [1, 8, 8], [1, 64, 1]]


@helion.kernel(static_shapes=True)
def _stored_moments(
    x: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A row's fp64 moments of a residual add that is stored first: the sums
    follow a sweep that stores (the residual add and LayerNorm of a
    better-benchmark port)."""
    rows, hidden = x.shape
    add_out = torch.empty([rows, hidden], dtype=torch.float32, device=x.device)
    first = torch.empty([rows], dtype=torch.float64, device=x.device)
    second = torch.empty([rows], dtype=torch.float64, device=x.device)
    for tile_r in hl.tile(rows):
        summed = x[tile_r, :].to(torch.float32) + residual[tile_r, :]
        add_out[tile_r, :] = summed
        pivot = (x[tile_r, 0].to(torch.float32) + residual[tile_r, 0]).to(torch.float64)
        shifted = summed.to(torch.float64) - pivot[:, None]
        first[tile_r] = torch.sum(shifted, dim=-1)
        second[tile_r] = torch.sum(shifted * shifted, dim=-1)
    return add_out, first, second


def test_sums_behind_a_stored_sweep_have_a_twin_with_the_seeds_packets() -> None:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            _stored_moments,
            (
                torch.empty(4096, 2048, dtype=torch.bfloat16),
                torch.empty(4096, 2048, dtype=torch.float32),
            ),
        )
        spec = bound.config_spec
        device_ir = bound.host_function.device_ir
        # The first sweep stores the sum and takes no moment; the second
        # takes the moments of the elements the first kept.
        assert fixed_point_sums.fixed_point_sums_follow_a_store(device_ir)
        (group,) = [
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ]
        carriers = [witness.carrier.config for witness in group.witnesses]
        seeds = [seed.config for seed in spec.compiler_seed_configs]
        # One carrier is no scalar one: the seed's packets back, the lanes of
        # the reduction unrolled sixteen a block, a row a warp. It is the
        # last of the carriers that take a witness.
        twins = [
            carrier
            for carrier in carriers
            if any(width != 1 for width in carrier["cute_vector_widths"])
        ]
        assert len(twins) == 1 and twins[0] is carriers[-1], carriers
        (twin,) = twins
        assert twin["cute_lane_unroll"] == 16
        # (every thread count on the grid is the seed's, a cell a thread)
        assert twin["block_sizes"] == twin["num_threads"][:1]
        seed = next(
            seed
            for seed in seeds
            if seed["num_threads"] == twin["num_threads"]
            and seed["reduction_loops"] == twin["reduction_loops"]
        )
        assert twin["cute_vector_widths"] == seed["cute_vector_widths"]
        scalar = [carrier for carrier in carriers if carrier is not twin]
        assert all(
            carrier["cute_vector_widths"] == [1] * len(carrier["cute_vector_widths"])
            for carrier in scalar
        )
        # The twin's witness loads the first sweep's packets and takes the
        # moments of the kept elements in integer limbs.
        code = bound.to_code(
            helion.Config.from_dict(twin | {"cute_fixed_point_sums": True})
        )
        assert "_cute_fxw_group(" in code
        assert "ir.VectorType.get(" in code
        # A kernel whose first sweep takes the sums has no such twin: its
        # seeds' packets would put the sums on vector lanes.
        plain = cpu_bind(_moments, (torch.empty(8, 96, 48, dtype=torch.bfloat16),))
        assert not fixed_point_sums.fixed_point_sums_follow_a_store(
            plain.host_function.device_ir
        )
        (plain_group,) = [
            group
            for group in plain.config_spec.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ]
        assert all(
            witness.carrier.config["cute_vector_widths"] == [1, 1, 1]
            for witness in plain_group.witnesses
        )


def test_the_witnesses_of_a_kernel_that_defers_a_tile_sum_reach_its_search() -> None:
    # The carriers of a kernel with a tile loop inside its grid set
    # ``cute_defer_tile_reduce``, a knob with a coverage group of its own.
    # The sums' group names that mode as its dependency (and so do the groups
    # on its carriers); a carrier that held it undeclared was dropped as one
    # of another group's modes, and such a kernel's search started without a
    # config that sums in integers.
    with mock_cuda_unavailable(), forbid_native_compile():
        spec = cpu_bind(
            _tiled_moments, (torch.empty(4, 4096, 64, dtype=torch.bfloat16),)
        ).config_spec
        keys = [group.key for group in spec.compiler_coverage_groups]
        assert keys.index("cute_defer_tile_reduce") < keys.index(
            "cute_fixed_point_sums"
        )
        (sums,) = [
            group
            for group in spec.compiler_coverage_groups
            if group.key == "cute_fixed_point_sums"
        ]
        assert [entry.key for entry in sums.dependencies] == ["cute_defer_tile_reduce"]
        assert all(
            witness.carrier.config["cute_defer_tile_reduce"] is True
            for witness in sums.witnesses
        )
        generation = spec.create_config_generation().initial_population_view()
        _population, outcomes = append_compiler_coverage(
            [], generation, cached_configs=list, pin=lambda config: None
        )
    mine = [
        entry.outcome
        for entry in outcomes
        if entry.mechanism == "cute.fixed_point_sums"
    ]
    assert mine and set(mine) == {"added"}, mine
    # (16-bit elements alone: no limb sums, and no fold to cover)
    assert "cute_fixed_point_fold" not in keys
    # A kernel without a tile loop has no such knob, and no dependency.
    with mock_cuda_unavailable(), forbid_native_compile():
        plain = cpu_bind(
            _moments, (torch.empty(8, 96, 48, dtype=torch.bfloat16),)
        ).config_spec
    (plain_sums,) = [
        group
        for group in plain.compiler_coverage_groups
        if group.key == "cute_fixed_point_sums"
    ]
    assert plain_sums.dependencies == ()


@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_the_statistics_kernel_sums_in_integers(layout: str) -> None:
    code = _render(_moments, layout)
    # One site holds both sums; no fp64 accumulation is left in the lanes.
    assert code.count("_cute_fx_begin(load)") == 1
    assert code.count("_cute_fx_group(") == 1
    assert code.count("_cute_fx_finish(") == 1
    assert "_acc = sum_1_acc +" not in code and "_acc + cutlass.Float64(" not in code
    masked = layout in ("unroll8", "two_cells")
    assert ("_fxs0_valids.append(None)" not in code) is masked
    plain = _render(_moments, layout, on=False)
    assert "_cute_fx" not in plain and "_acc + cutlass.Float64(" in plain
    if layout == "two_cells":
        # The trace walks the thread's two cells; each cell's sums start,
        # take their group and convert inside that loop, in this order.
        kernel = next(
            node
            for node in ast.parse(code).body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
        )
        (cells,) = [
            statement
            for statement in kernel.body
            if isinstance(statement, ast.For)
            and "_cute_fx_finish(" in ast.unparse(statement)
        ]
        assert ast.unparse(cells.iter) == "cutlass.range_constexpr(2)"
        lines = [ast.unparse(statement).split("(")[0] for statement in cells.body]
        steps = [
            next(i for i, line in enumerate(lines) if marker in line)
            for marker in (
                "_fxs0_sx = cutlass.Int64",
                "_fxs0_lanes = []",
                "= _cute_fx_group",
                "= _cute_fx_finish",
            )
        ]
        assert steps == sorted(steps), lines


@helion.kernel(static_shapes=True)
def _cute_fx_group(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_raw_moments`` under the name of one of the pass's helpers."""
    splits, rows, channels = x.shape
    first = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    second = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    for tile_s, tile_c in hl.tile([splits, channels]):
        values = x[tile_s, :, tile_c].to(torch.float64)
        first[tile_s, tile_c] = torch.sum(values, dim=1)
        second[tile_s, tile_c] = torch.sum(values * values, dim=1)
    return first, second


def test_a_kernel_named_as_a_helper_keeps_its_fp64_statements() -> None:
    # The generated module defines the host function, by the kernel's name,
    # after it imported the helper of that name: the device calls the pass
    # writes would reach the host function.  The pass stays out, and the
    # knob changes nothing.
    assert _cute_fx_group.name in fixed_point_sums.HELPER_IMPORTS
    code = _render(_cute_fx_group, "lanes")
    assert "_cute_fx_begin(" not in code and "_cute_fx_finish(" not in code
    assert "_acc + cutlass.Float64(" in code
    kernel = code[code.index("@cute.kernel") : code.index("\ndef _cute_fx_group(")]
    assert "_cute_fx_group" not in kernel.replace("_helion__cute_fx_group", "")
    assert code == _render(_cute_fx_group, "lanes", on=False)


def test_sums_stored_apart_are_two_sites_without_a_pivot() -> None:
    code = _render(_raw_moments, "lanes")
    assert code.count("_cute_fx_begin(None)") == 2
    assert code.count("_cute_fx_finish(") == 2
    assert "_fxs0_spare2 = cutlass.Float64(0)" in code
    assert "_fxs1_spare1 = cutlass.Float64(0)" in code


@pytest.mark.parametrize("layout", ["unroll8", "lanes"])
def test_the_statistics_kernel_sums_fp32_elements_in_limbs(layout: str) -> None:
    code = _render(_moments, layout, dtype=torch.float32)
    # One site holds both sums, in the five limb sums.
    assert code.count("_cute_fxw_begin(load)") == 1
    assert code.count("_cute_fxw_group(") == 1
    assert code.count("_cute_fxw_finish(") == 1
    assert "_fxs0_hl = cutlass.Uint64(0)" in code
    assert "_cute_fx_" not in code and "_acc + cutlass.Float64(" not in code
    plain = _render(_moments, layout, on=False, dtype=torch.float32)
    assert "_cute_fx" not in plain and "_acc + cutlass.Float64(" in plain


@helion.kernel(backend="cute", static_shapes=True)
def _halves_row_sums(
    x: torch.Tensor, g: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row of the first half of the channels stores a product, a row of
    the others a sum (each side's loads masked to its half, a ``where`` on
    the channel joining them); the rows' fp64 sums are returned beside
    them."""
    batch, half, length = g.shape
    channels = 2 * half
    out = torch.empty([batch, channels, length], dtype=x.dtype, device=x.device)
    row_sums = torch.empty([batch, channels], dtype=torch.float64, device=x.device)
    for tile_n, tile_c in hl.tile([batch, channels]):
        c = tile_c.index
        first = (c < half)[None, :, None]
        second = (c >= half)[None, :, None]
        a = hl.load(x, [tile_n, c + half, slice(None)], extra_mask=first) * hl.load(
            g, [tile_n, tile_c, slice(None)], extra_mask=first
        )
        b = hl.load(x, [tile_n, c - half, slice(None)], extra_mask=second) + hl.load(
            g, [tile_n, c - half, slice(None)], extra_mask=second
        )
        value = torch.where(first, a, b)
        out[tile_n, tile_c, :] = value
        row_sums[tile_n, tile_c] = torch.sum(value.to(torch.float64), dim=-1)
    return out, row_sums


def test_a_loop_of_limb_sums_stays_one_loop_under_cute_unswitch_selects() -> None:
    # ``cute_unswitch_selects`` copies a loop under a condition it does not
    # change where every call of the loop is a value, a load or a store it
    # knows.  The limb sums put a call of their helper into the row's loop,
    # ahead of that pass: with both options the kernel has the sums' code
    # and its one loop, and with the other option alone the loop is copied
    # under the half's comparison.
    args = (torch.zeros(2, 8, 4000), torch.zeros(2, 4, 4000))
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_halves_row_sums, args)
        spec = bound.config_spec
        assert {"cute_unswitch_selects", "cute_fixed_point_sums"} <= set(
            spec._flat_fields()
        )

        def code(**knobs: object) -> str:
            return bound.to_code(
                spec.normalized_config(helion.Config(**{**ROW_CONFIG, **knobs}))
            )

        plain = code()
        switched = code(cute_unswitch_selects=True)
        sums = code(cute_fixed_point_sums=True)
        both = code(cute_unswitch_selects=True, cute_fixed_point_sums=True)
    assert "if v_1:" not in plain and "_cute_fxw_group(" not in plain
    assert "if v_1:" in switched and "_cute_fxw_group(" not in switched
    assert switched.count("for roffset") == 2 * plain.count("for roffset")
    assert sums.count("_cute_fxw_group(") == 1 and "if v_1:" not in sums
    assert both == sums


def test_the_sum_of_a_dropped_residual_add_is_summed_in_limbs() -> None:
    # The element is a value the lanes compute from a mask, a scale and two
    # loads (a Python number among its factors, a Boolean converted to
    # fp32), and so is the pivot.
    shape = _shape("unroll8")
    args = (
        torch.empty(*shape, dtype=torch.bfloat16),
        torch.empty(*shape, dtype=torch.float32),
    )
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_dropped_moments, args)
        code = bound.to_code(_config("unroll8"))
        plain = bound.to_code(_config("unroll8", on=False))
    assert code.count("_cute_fxw_begin(") == 1
    assert code.count("_cute_fxw_group(") == 1
    assert code.count("_cute_fxw_finish(") == 1
    assert "_cute_fx_" not in code and "_acc + cutlass.Float64(" not in code
    assert "_cute_fx" not in plain and "_acc + cutlass.Float64(" in plain


# One limb site as ``fixed_point_sums`` leaves it over cells of one warp:
# the window, the loop that sums, the conversion and the kernel's two folds
# (``{n}``: the site; ``{pivot}``: its pivot's name).
_FOLD_SITE = """\
_fxs{n}_base, _fxs{n}_forced = _cute_fxw_begin({pivot})
acc{n}a = cutlass.Float64(0)
acc{n}b = cutlass.Float64(0)
for offset{n} in range(cutlass.Int32(0), cutlass.Int32(128), cutlass.Int32(8)):
    acc{n}a, acc{n}b, _fxs{n}_used, {state} = _cute_fxw_group(acc{n}a, acc{n}b, _fxs{n}_used, {state}, _fxs{n}_forced, {pivot}, lanes{n}, valids{n})
acc{n}a, acc{n}b = _cute_fxw_finish(acc{n}a, acc{n}b, _fxs{n}_used, {state}, {pivot})
total{n}a = cutlass.Float64(cute.arch.warp_reduction_sum(acc{n}a, threads_in_group=32))
total{n}b = cutlass.Float64(cute.arch.warp_reduction_sum(acc{n}b, threads_in_group=32))
"""


def _fold_site(n: int, pivot: str = "first") -> list[str]:
    state = ", ".join(
        f"_fxs{n}_{name}" for name in ("xh", "xl", "hh", "hl", "ll", "n", "base")
    )
    return _FOLD_SITE.format(n=n, pivot=pivot, state=state).splitlines()


def _fold(lines: list[str]) -> str:
    body = fixed_point_fold.fold_fixed_point_sums(ast.parse("\n".join(lines)).body)
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def test_every_limb_site_of_a_statement_list_is_folded() -> None:
    # Two sites one behind the other.  The first site's rewrite takes two
    # statements out ahead of the second: the second's loop, which reads
    # its sums ahead of its conversion, must not pass for a reader behind
    # it by the place it had before.
    one, two, three = _fold_site(0), _fold_site(1), _fold_site(2)
    code = _fold(one + two + three)
    assert code.count("= _cute_fxw_warp_fold(") == 3
    assert "_cute_fxw_finish(" not in code and "warp_reduction_sum(" not in code
    assert code.count("= _cute_fxw_fold_begin(first)") == 3
    for n in range(3):
        assert f"total{n}a, total{n}b = _cute_fxw_warp_fold(acc{n}a, acc{n}b, " in code
    # Two sites whose conversions stand side by side and whose folds
    # stand behind both (as the sites of one loop's sums do).  Each
    # conversion's folds are found past the other's statements, which bind
    # other names.
    side_by_side = one[:5] + two[:5] + one[5:] + two[5:]
    code = _fold(side_by_side)
    assert code.count("= _cute_fxw_warp_fold(") == 2
    assert "_cute_fxw_finish(" not in code and "warp_reduction_sum(" not in code
    lines = code.splitlines()
    assert lines.index(
        next(line for line in lines if line.startswith("total0a, total0b ="))
    ) < lines.index(
        next(line for line in lines if line.startswith("total1a, total1b ="))
    )
    # A reader of a sum behind its conversion that is no fold of it keeps
    # that site as it is, and the other is taken.
    reader = one + two + ["kept = acc1a"]
    code = _fold(reader)
    assert code.count("= _cute_fxw_warp_fold(") == 1
    assert code.count("_cute_fxw_finish(acc1a, acc1b, ") == 1
    assert "total0a, total0b = _cute_fxw_warp_fold(" in code
    # ... and so does a statement between a conversion and its folds that
    # binds one of the site's names.
    between = [*one[:6], "_fxs0_base = other", *one[6:]]
    assert _fold(between) == ast.unparse(ast.parse("\n".join(between)))


def test_the_fold_takes_a_cell_of_one_warp() -> None:
    code = _render(_moments, "one_warp", dtype=torch.float32, fold=True)
    plain = _render(_moments, "one_warp", dtype=torch.float32)
    # One call for the conversion and both folds, and the window that the
    # cell's threads share.
    assert code.count("= _cute_fxw_warp_fold(") == 1
    assert code.count("= _cute_fxw_fold_begin(") == 1
    assert code.count("_cute_fxw_group(") == 1
    assert "_cute_fxw_finish(" not in code and "_cute_fxw_begin(" not in code
    assert "warp_reduction_sum(" not in code
    # Without the knob: the conversion and the kernel's two folds.
    assert plain.count("_cute_fxw_finish(") == 1
    assert plain.count("_cute_fxw_begin(") == 1
    assert plain.count("warp_reduction_sum(") == 2 and "_fold(" not in plain
    # A cell on part of a warp keeps its conversion and its folds, and one
    # thread a cell has nothing to fold.
    for layout in ("unroll8", "two_cells", "one_thread"):
        part = _render(_moments, layout, dtype=torch.float32, fold=True)
        assert part == _render(_moments, layout, dtype=torch.float32), layout
        assert "_fold(" not in part and "_cute_fxw_finish(" in part


@helion.kernel(static_shapes=True)
def _cute_fxw_warp_fold(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``_moments`` under the name of one of the fold's helpers."""
    splits, rows, channels = x.shape
    first = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    second = torch.empty([splits, channels], dtype=torch.float64, device=x.device)
    for tile_s, tile_c in hl.tile([splits, channels]):
        pivot = x[tile_s, 0, tile_c].to(torch.float64)
        shifted = x[tile_s, :, tile_c].to(torch.float64) - pivot[:, None, :]
        shifted_sum = torch.sum(shifted, dim=1)
        shifted_sq = torch.sum(shifted * shifted, dim=1)
        first[tile_s, tile_c] = shifted_sum
        second[tile_s, tile_c] = shifted_sq
    return first, second


def test_a_kernel_named_as_a_fold_helper_keeps_its_folds() -> None:
    # As for the sums' helpers: the module defines the host function, by the
    # kernel's name, after it imported the fold's helper of that name.  The
    # fold stays out, and the kernel keeps the conversion and its two folds.
    assert _cute_fxw_warp_fold.name in fixed_point_fold.HELPER_IMPORTS
    code = _render(_cute_fxw_warp_fold, "one_warp", dtype=torch.float32, fold=True)
    assert "_cute_fxw_fold_begin(" not in code
    assert code.count("_cute_fxw_finish(") == 1
    assert code.count("warp_reduction_sum(") == 2
    assert code == _render(_cute_fxw_warp_fold, "one_warp", dtype=torch.float32)


@pytest.mark.parametrize(
    ("layout", "span", "cells", "owner"),
    [
        ("two_warps", 64, 1, False),
        ("four_warps_owner", 128, 1, True),
        ("two_groups", 64, 2, False),
    ],
)
def test_the_fold_takes_a_cell_across_warps(
    layout: str, span: int, cells: int, owner: bool
) -> None:
    code = _render(_moments, layout, dtype=torch.float32, fold=True)
    # Seven words a warp (its total, its window, its fp64 sums) and two
    # results a cell.
    words = cells * ((span // 32) * 7 + 2)
    assert (
        f"_fxfold0_words = cute.make_tensor(cute.arch.alloc_smem("
        f"cutlass.Int64, {words}), ({words},))"
    ) in code
    call = f"_fxfold0_words, looped_reduce_lane, {span}, {owner})"
    assert code.count("= _cute_fxw_shared_fold(") == 1 and call in code
    assert code.count("= _cute_fxw_fold_begin(") == 1
    assert code.count("_cute_fxw_group(") == 1
    assert "_cute_fxw_finish(" not in code and "_cute_fxw_begin(" not in code
    assert "_cute_grouped_reduce_shared_two_stage(" not in code
    plain = _render(_moments, layout, dtype=torch.float32)
    assert plain.count("_cute_grouped_reduce_shared_two_stage(") == 2
    assert "_fold(" not in plain


def test_the_fold_is_covered_on_the_sums_carriers() -> None:
    # The fold's witnesses are the sums' carriers with the sums on (its
    # dependency), behind that group and with its dependencies.
    with mock_cuda_unavailable(), forbid_native_compile():
        spec = cpu_bind(
            _tiled_moments, (torch.empty(4, 4096, 64, dtype=torch.float32),)
        ).config_spec
        groups = {group.key: group for group in spec.compiler_coverage_groups}
        keys = list(groups)
        assert keys.index("cute_fixed_point_sums") < keys.index("cute_fixed_point_fold")
        fold = groups["cute_fixed_point_fold"]
        assert [entry.key for entry in fold.dependencies] == [
            "cute_fixed_point_sums",
            "cute_defer_tile_reduce",
        ]
        assert fold.witnesses and all(
            witness.carrier.config["cute_fixed_point_sums"] is True
            for witness in fold.witnesses
        )
        generation = spec.create_config_generation().initial_population_view()
        _population, outcomes = append_compiler_coverage(
            [], generation, cached_configs=list, pin=lambda config: None
        )
    mine = [
        entry.outcome
        for entry in outcomes
        if entry.mechanism == "cute.fixed_point_fold"
    ]
    assert mine and set(mine) == {"added"}, mine


def test_the_fold_needs_limb_sums_about_a_pivot() -> None:
    shape = _shape("two_warps")
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_moments, (torch.empty(*shape, dtype=torch.float32),))
    with pytest.raises(helion.exc.InvalidConfig, match="cute_fixed_point_sums"):
        bound.to_code(
            helion.Config(**_FOLD_LAYOUTS["two_warps"], cute_fixed_point_fold=True)
        )
    # A kernel of 16-bit elements alone is not offered the knob: their
    # sums keep their conversions and their folds (their windows follow
    # each thread's elements).
    with mock_cuda_unavailable(), forbid_native_compile():
        narrow = cpu_bind(_moments, (torch.empty(*shape, dtype=torch.bfloat16),))
        assert "cute_fixed_point_fold" not in narrow.config_spec._flat_fields()
        assert "cute_fixed_point_fold" in bound.config_spec._flat_fields()
        assert bound.config_spec.default_config().config.get(
            "cute_fixed_point_fold"
        ) in (None, False)
    # So does a site without a pivot: its threads have no window before
    # their first elements.
    raw = _render(_raw_moments, "two_warps", dtype=torch.float32, fold=True)
    assert "_fold(" not in raw and "_cute_fxw_finish(" in raw


# --------------------------------------------------------------------------
# GPU: against the exact sums and against the knob off
# --------------------------------------------------------------------------


def _families(
    shape: tuple[int, int, int], dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    base = torch.randn(shape, generator=generator)
    span = 4 if dtype is torch.float16 else 30
    wide = base * torch.pow(
        2.0, torch.randint(-span, span + 1, shape, generator=generator).float()
    )
    sparse = torch.where(
        torch.rand(shape, generator=generator) < 0.9, torch.zeros(()), base.abs()
    )
    tiny_pivot = base.clone()
    # A pivot below the grid of the elements' window (fp32: 31 binades).
    tiny_pivot[:, 0, :] *= {torch.float16: 2.0**-12, torch.float32: 2.0**-40}.get(
        dtype, 2.0**-25
    )
    growing = base.clone()
    growing[:, shape[1] // 2 :, :] *= 64.0
    nonfinite = base.clone()
    nonfinite[::3, 5, ::7] = float("inf")
    nonfinite[1::3, 9, 3::7] = float("nan")
    nonfinite[2::3, 0, 5::7] = float("-inf")
    families = {
        "randn": base,
        "relu": torch.relu(base),
        "sparse": sparse,
        "offset": 100.0 + 0.01 * base,
        "zeros": torch.zeros(shape),
        "wide": wide,
        "tiny_pivot": tiny_pivot,
        "growing": growing,
        "nonfinite": nonfinite,
    }
    if dtype is not torch.float16:
        # bf16 subnormals are on every grid; fp32 ones (and the smallest
        # normal numbers beside them) take the fp64 statements.
        families["subnormal"] = base * 2.0**-127
        # bf16: past every window (2**43 and up), the fp64 statements alone.
        families["huge"] = base * 2.0**60
    if dtype is torch.float32:
        # Elements of all 24 bits a binade apart, about a pivot of 24 bits.
        families["dense"] = base * (1.0 + torch.rand(shape, generator=generator))
        # The largest finite magnitudes: the window's top field.
        families["top"] = torch.sign(base) * (2.0**127) * (1.0 + base.abs() / 16.0)
        # Elements 24 binades below their pivot's among elements of its
        # binade: on the grid of the sums' window (27 binades below the
        # pivot's) and below the window the fold starts in (19 below).
        near = 1.0 + base.abs() / 8.0
        small = torch.rand(shape, generator=generator) < 0.1
        small[:, 0, :] = False
        families["below_fold"] = torch.where(small, near * 2.0**-24, near)
    return {name: value.to(dtype) for name, value in families.items()}


def _exact(x: torch.Tensor, pivot: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The sums of the deviations and of their squares over dim 1, exact and
    rounded once to fp64 (the elements are finite)."""
    values = x.to(torch.float64)
    splits, rows, channels = values.shape
    first = torch.empty(splits, channels, dtype=torch.float64)
    second = torch.empty(splits, channels, dtype=torch.float64)
    for s in range(splits):
        for c in range(channels):
            column = [Fraction(v) for v in values[s, :, c].tolist()]
            base = column[0] if pivot else Fraction(0)
            deviations = [v - base for v in column]
            first[s, c] = float(sum(deviations))
            second[s, c] = float(sum(d * d for d in deviations))
    return first, second


def _ulps(
    result: torch.Tensor, exact: torch.Tensor, scale: torch.Tensor | None = None
) -> torch.Tensor:
    """The distance of ``result`` from ``exact`` in units of the spacing of
    fp64 at ``exact``, or at ``scale`` where that is larger: the sum of the
    terms' magnitudes, which bounds every partial sum where the terms
    cancel, as the exact sum does not."""
    at = exact.abs() if scale is None else torch.maximum(exact.abs(), scale.abs())
    spacing = torch.nextafter(at, torch.full_like(at, float("inf"))) - at
    return (result - exact).abs() / spacing


def _scales(
    deviations: torch.Tensor, exact: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """The sums of the terms' magnitudes for the two sums of ``_exact``:
    of the deviations' (fp64, over dim 1), and of their squares, which is
    the second sum itself."""
    return deviations.abs().sum(dim=1), exact[1]


# What an fp64 sum that rounds at every term is from the exact one at most,
# in spacings at the sum of the terms' magnitudes (``_ulps`` with a scale),
# a term: a deviation rounds once (half a spacing) and its square three
# times that (the deviation's error twice, and the product's rounding), and
# an add rounds once, at a partial sum that may lie a binade above the
# terms' sum (a whole spacing).  No kernel here is further off, whatever
# its windows and the order of its adds; which of two such sums is the
# closer one depends on the elements.
_ANY_ORDER = 2.5


# Families whose cells hold their elements in one window whatever the
# random elements are: every element within a binade of its pivot.
_ALWAYS_ONE_WINDOW = ("offset", "zeros")
# The share of the cells of the other one-window families that must meet
# the bound of one window.  Not every cell of random elements stays in one:
# a cell with an element off the grid of its window (for fp16, a normal
# deviate below about ``2**-12`` of the largest one beside it) or with a
# window that rises past a small pivot adds part of its sum in fp64, as any
# sum may, and so does an fp32 thread that starts on a group of zeros
# (``_ZERO_STARTS``).
_ONE_WINDOW_CELLS = 0.95
# fp32 families that are no one-window families at a layout: half the
# elements of ``relu`` are zeros, and a thread of ``lanes``, whose groups
# are two lanes, starts on zeros one time in four.  Behind a zero pivot it
# then stays at the lowest window and takes its next nonzero element
# through the fp64 statements.  (Groups of eight seldom are all zeros.)
_ZERO_STARTS = {"lanes": ("relu",)}
# The elements a thread's integer sums hold between two conversions to fp64
# (``fixed_point_sums_runtime._MAX_COUNT`` and, for fp32, ``_WIDE_COUNT``).
_HELD = {False: 255, True: 240}


def _assert_one_window(
    held: torch.Tensor, name: str, cells: float = _ONE_WINDOW_CELLS
) -> None:
    """``held``: the cells within the bound of one window; all of them for
    a family of ``_ALWAYS_ONE_WINDOW``, and ``cells`` of them otherwise."""
    if name in _ALWAYS_ONE_WINDOW:
        assert bool(held.all()), name
    else:
        share = float(held.float().mean())
        assert share >= cells, (name, share)


def _partials(elements: int, wide: bool) -> int:
    """The integer sums that a thread converts of ``elements`` elements in
    groups of eight lanes: one ahead of each group that its sums have no
    room for, and the last."""
    return math.ceil(elements / (_HELD[wide] // 8 * 8))


def _one_window_bound(partials: int) -> float:
    """The largest distance from the exact sum, in spacings at the sum of
    the terms' magnitudes (``_ulps`` with a scale), of a cell that holds its
    elements in one window and converts ``partials`` integer sums: each
    conversion rounds once (a sum of squares can hold more bits than fp64
    keeps; half a spacing), and each of the adds that join the converted
    sums rounds once, at a partial sum that may lie a binade above the
    terms' sum (a whole spacing)."""
    return 0.5 * partials + (partials - 1)


# Families whose elements a thread holds in one window.
_ONE_WINDOW = ("randn", "relu", "sparse", "offset", "zeros", "subnormal")
# The same for fp32 elements: its subnormals are below every window, and
# ``sparse`` is no such family there (nine of its pivots in ten are zeros,
# where a thread starts at the lowest window: one whose first group is all
# zeros takes its first nonzero element through the fp64 statements).
_ONE_WIDE_WINDOW = (
    "randn",
    "relu",
    "offset",
    "zeros",
    "dense",
    "huge",
    "below_fold",
)


# Families whose cells fold in integers in every cell: the threads of a cell
# keep the window of its pivot, which holds every element.
_FOLDED_EVERYWHERE = ("offset", "zeros")
# Families whose cells do in most cells: where a pivot is small beside its
# cell's elements, the threads raise their windows.
_FOLDED_MOSTLY = ("randn", "dense", "huge")
# Families none of whose warps folds and whose elements the fold's window
# and the sums' treat alike: a pivot below its threads' grid, a pivot no
# window holds, and elements below every window on every thread (which the
# threads sum in fp64).  Such a cell has the bits of the limb sums without
# the fold.
_NEVER_FOLDED = ("tiny_pivot", "top", "subnormal")
# (``below_fold`` is a family whose elements the two windows treat
# differently: the fold's window ends eight binades above the sums' at its
# low end, so such an element takes the kernel's fp64 statements with the
# fold where the limb sums take every element exactly without it.)


def _check(
    kernel: helion.Kernel,
    layout: str,
    dtype: torch.dtype,
    pivot: bool,
    fold: bool = False,
) -> None:
    shape = _shape(layout)
    probe = torch.empty(shape, dtype=dtype, device=DEVICE)
    bound = kernel._bind_isolated((probe,))
    wide = dtype is torch.float32
    helper = "_cute_fxw_group(" if wide else "_cute_fx_group("
    code = bound.to_code(_config(layout, fold=fold))
    assert helper in code
    assert ("_fold(" in code) == fold
    fixed = bound.compile_config(_config(layout, fold=fold))
    plain = bound.compile_config(_config(layout, on=False))
    # (the limb sums without the fold, at the fold's layout)
    unfolded = bound.compile_config(_config(layout)) if fold else fixed
    rows = shape[1]
    # The integer sums a one-window cell converts: its threads', each as
    # often as its share of the rows passes what the sums hold.
    threads = {**_LAYOUTS, **_FOLD_LAYOUTS}[layout]["num_threads"][-1]
    partials = threads * _partials(math.ceil(rows / threads), wide)
    for name, x in _families(shape, dtype).items():
        got = [value.cpu() for value in fixed(x.to(DEVICE))]
        reference = [value.cpu() for value in plain(x.to(DEVICE))]
        without = [value.cpu() for value in unfolded(x.to(DEVICE))] if fold else got
        finite = torch.isfinite(x.float()).all(dim=1)
        # A cell with an infinity or a NaN: the kernel's statements alone.
        for value, ref in zip(got, reference, strict=True):
            same = (value == ref) | (value.isnan() & ref.isnan())
            assert bool(same[~finite].all()), name
        cleaned = torch.where(torch.isfinite(x.float()), x.float(), torch.zeros(())).to(
            dtype
        )
        exact = _exact(cleaned, pivot)
        values = cleaned.to(torch.float64)
        base = values[:, :1, :] if pivot else torch.zeros((), dtype=torch.float64)
        for moment, (value, exact_sum, scale, other) in enumerate(
            zip(got, exact, _scales(values - base, exact), without, strict=True)
        ):
            error = float(_ulps(value, exact_sum)[finite].max())
            scaled = float(_ulps(value, exact_sum, scale)[finite].max())
            # Every element once, in its place: within what the fp64
            # statements may be off, whatever the order of the adds (which
            # of two orders is the closer one depends on the elements).
            assert scaled <= _ANY_ORDER * rows, (name, scaled)
            if fold:
                # (and so are the limb sums without the fold, at its layout)
                unfolded_error = float(_ulps(other, exact_sum, scale)[finite].max())
                assert unfolded_error <= _ANY_ORDER * rows, (name, unfolded_error)
                # A cell whose threads hold their sums in one window: the
                # sums add exactly and the cell's total rounds once, however
                # many threads the cell has.
                errors = _ulps(value, exact_sum)[finite]
                once = (errors <= 0.5).float().mean()
                if name in _FOLDED_EVERYWHERE:
                    assert error <= 0.5, (name, error)
                elif name in _FOLDED_MOSTLY:
                    assert float(once) >= 0.9, (name, float(once))
                # A cell none of whose warps folds has the bits of the limb
                # sums without the fold.
                if name in _NEVER_FOLDED:
                    assert torch.equal(value[finite], other[finite]), name
                continue
            if name not in (_ONE_WIDE_WINDOW if wide else _ONE_WINDOW) or (
                wide and name in _ZERO_STARTS.get(layout, ())
            ):
                continue
            if moment == 0 and not wide and partials == 2:
                # Two sums of 16-bit deviations, integers that fp64 holds,
                # and their one add: the exact sum, rounded once.
                held = _ulps(value, exact_sum)[finite] <= 0.5
            else:
                limit = _one_window_bound(partials)
                held = _ulps(value, exact_sum, scale)[finite] <= limit
            _assert_one_window(held, name)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_cuda_deviation_sums_match_the_exact_sums(layout: str) -> None:
    _check(_moments, layout, torch.bfloat16, pivot=True)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_fp16_deviation_sums_match_the_exact_sums() -> None:
    _check(_moments, "unroll8", torch.float16, pivot=True)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_sums_without_a_pivot_match_the_exact_sums() -> None:
    _check(_raw_moments, "lanes", torch.bfloat16, pivot=False)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_cuda_fp32_deviation_sums_match_the_exact_sums(layout: str) -> None:
    _check(_moments, layout, torch.float32, pivot=True)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_fp32_sums_without_a_pivot_match_the_exact_sums() -> None:
    _check(_raw_moments, "lanes", torch.float32, pivot=False)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("layout", list(_FOLD_LAYOUTS))
def test_cuda_folded_fp32_deviation_sums_match_the_exact_sums(layout: str) -> None:
    _check(_moments, layout, torch.float32, pivot=True, fold=True)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_the_sums_of_a_dropped_residual_add_match_the_exact_sums() -> None:
    shape = _shape("unroll8")
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(shape, generator=generator).to(torch.bfloat16)
    residual = torch.randn(shape, generator=generator)
    kept = torch.where(x.float() > 0.25, x.float(), torch.zeros(()))
    # (the fp64 sum of the two fp32 values is exact, so it rounds once)
    summed = (residual.double() + 1.5 * kept.double()).float()
    args = (x.to(DEVICE), residual.to(DEVICE))
    bound = _dropped_moments._bind_isolated(args)
    assert "_cute_fxw_group(" in bound.to_code(_config("unroll8"))
    fixed = bound.compile_config(_config("unroll8"))
    got = [value.cpu() for value in fixed(*args)]
    exact = _exact(summed, pivot=True)
    deviations = summed.double() - summed.double()[:, :1, :]
    for value, exact_sum, scale in zip(
        got, exact, _scales(deviations, exact), strict=True
    ):
        # Two threads a cell: each rounds its exact sums once and their one
        # add rounds again.
        errors = _ulps(value, exact_sum, scale)
        _assert_one_window(errors <= _one_window_bound(2), "randn")
        assert float(errors.max()) <= _ANY_ORDER * shape[1]


# Pivots of ``_moments_about``: inside the elements' window, zero, below
# its grid, past every window, and the ones no element has a deviation from.
_CENTERS = {
    "randn": 1.0,
    "zero": 0.0,
    "tiny": 2.0**-25,
    "huge": 2.0**60,
    "inf": float("inf"),
    "-inf": float("-inf"),
    "nan": float("nan"),
}


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("layout", ["unroll8", "two_cells"])
def test_cuda_masked_lanes_enter_as_the_pivot(layout: str) -> None:
    # 100 rows in groups of eight lanes: the last group's masked lanes hold
    # the pivot and are counted.  They add nothing to either sum whatever the
    # pivot is; behind an infinite or a NaN pivot, whose deviation from
    # itself is a NaN, they stay out as the kernel's statements keep them.
    shape = _shape(layout)
    splits, rows, channels = shape
    x = torch.empty(shape, dtype=torch.bfloat16, device=DEVICE)
    center = torch.empty(splits, channels, dtype=torch.bfloat16, device=DEVICE)
    bound = _moments_about._bind_isolated((x, center))
    code = bound.to_code(_config(layout))
    assert "_fxs0_valids, True)" in code and "else cutlass.BFloat16(0))" not in code
    fixed = bound.compile_config(_config(layout))
    plain = bound.compile_config(_config(layout, on=False))
    generator = torch.Generator().manual_seed(1)
    families = _families(shape, torch.bfloat16)
    for name, scale in _CENTERS.items():
        if name == "randn":
            pivots = torch.randn(splits, channels, generator=generator)
        else:
            pivots = torch.full((splits, channels), scale)
            if name == "tiny":
                pivots = pivots * torch.randn(splits, channels, generator=generator)
        pivots = pivots.to(torch.bfloat16)
        for family in ("randn", "relu", "wide", "nonfinite"):
            values = families[family]
            got = [v.cpu() for v in fixed(values.to(DEVICE), pivots.to(DEVICE))]
            ref = [v.cpu() for v in plain(values.to(DEVICE), pivots.to(DEVICE))]
            finite = torch.isfinite(values.float()).all(dim=1) & torch.isfinite(
                pivots.float()
            )
            for value, reference in zip(got, ref, strict=True):
                same = (value == reference) | (value.isnan() & reference.isnan())
                assert bool(same[~finite].all()), (name, family)
            if not bool(finite.any()):
                continue
            cleaned = torch.where(
                torch.isfinite(values.float()), values.float(), torch.zeros(())
            ).double()
            exact_first = torch.empty(splits, channels, dtype=torch.float64)
            exact_second = torch.empty(splits, channels, dtype=torch.float64)
            magnitude = torch.zeros(splits, channels, dtype=torch.float64)
            for s, c in itertools.product(range(splits), range(channels)):
                if not bool(finite[s, c]):
                    exact_first[s, c] = exact_second[s, c] = 0.0
                    continue
                base = Fraction(float(pivots[s, c]))
                deviations = [Fraction(v) - base for v in cleaned[s, :, c].tolist()]
                exact_first[s, c] = float(sum(deviations))
                exact_second[s, c] = float(sum(d * d for d in deviations))
                magnitude[s, c] = float(sum(abs(d) for d in deviations))
            for value, exact, scale in zip(
                got,
                (exact_first, exact_second),
                (magnitude, exact_second),
                strict=True,
            ):
                # Every element once and the masked lanes not at all:
                # within what the fp64 statements may be off.
                error = float(_ulps(value, exact, scale)[finite].max())
                assert error <= _ANY_ORDER * rows, (name, family, error)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_drain_adds_in_another_order() -> None:
    # What the knob promises past one conversion: the kernel's sum with the
    # adds in another order.  One thread a cell meets 1, zeros past the 255
    # elements its integer sums hold, then -1 and 2**-60.  The kernel's own
    # order takes the sum exactly, 2**-60.  With the knob the 1 drains into
    # the fp64 accumulator, which takes the 2**-60 (below the grid) before
    # the integers' -1 arrives: one of the two orders' results, and the
    # squares, which do not cancel, agree.
    shape = _shape("one_thread")
    x = torch.zeros(shape)
    x[:, 0, :] = 1.0
    x[:, 300, :] = -1.0
    x[:, 301, :] = 2.0**-60
    x = x.to(DEVICE, torch.bfloat16)
    bound = _raw_moments._bind_isolated((x,))
    assert "_cute_fx_group(" in bound.to_code(_config("one_thread"))
    first, second = bound.compile_config(_config("one_thread"))(x)
    plain_first, plain_second = bound.compile_config(_config("one_thread", on=False))(x)
    assert bool((plain_first == 2.0**-60).all())
    assert bool(((first == 0.0) | (first == 2.0**-60)).all())
    assert bool((second == 2.0).all()) and bool((plain_second == 2.0).all())


# A kernel that calls the device helpers the way the pass spells them, one
# thread a row, for groups of more lanes than any layout above unrolls: past
# one mask word of escaped lanes (32) and past what the integer sums hold
# (255).
_RUNTIME_KERNEL = """
import torch
import cutlass
import cutlass.cute as cute
from helion.runtime import default_cute_launcher as _launcher
from helion._compiler.cute import fixed_point_sums_runtime as fx

LANES = {lanes}
TRIPS = {trips}


@cute.kernel
def _sums(x, first, second):
    row = cutlass.Int32(cute.arch.block_idx()[0])
    base = x.iterator + row * cutlass.Int32(x.layout.stride[0])
    pivot = base.load()
    acc1 = cutlass.Float64(0)
    acc2 = cutlass.Float64(0)
    k, forced = fx.fx_begin(pivot)
    sx = cutlass.Int64(0)
    sxx = cutlass.Int64(0)
    n = cutlass.Int32(0)
    used = cutlass.Boolean(False)
    for offset in range(cutlass.Int32(0), cutlass.Int32(LANES * TRIPS), cutlass.Int32(LANES)):
        lanes = []
        valids = []
        for lane in cutlass.range_constexpr(LANES):
            load = (base + (offset + cutlass.Int32(lane)) * cutlass.Int32(x.layout.stride[1])).load()
            lanes.append(load)
            valids.append(None)
        acc1, acc2, used, sx, sxx, n, k = fx.fx_group(acc1, acc2, used, sx, sxx, n, k, forced, pivot, lanes, valids, False)
    acc1, acc2 = fx.fx_finish(acc1, acc2, used, sx, sxx, n, k, pivot)
    (first.iterator + row * cutlass.Int32(first.layout.stride[0])).store(cutlass.Float64(acc1))
    (second.iterator + row * cutlass.Int32(second.layout.stride[0])).store(cutlass.Float64(acc2))


def sums(x):
    first = torch.empty(x.size(0), dtype=torch.float64, device=x.device)
    second = torch.empty(x.size(0), dtype=torch.float64, device=x.device)
    _launcher(_sums, (x.size(0),), x, first, second, block=(1, 1, 1))
    return first, second
"""


# The same kernel over the limb sums of fp32 elements.
_WIDE_STATE = "xh, xl, hh, hl, ll, n, window"
_WIDE_RUNTIME_KERNEL = (
    _RUNTIME_KERNEL.replace("fx.fx_", "fx.fxw_")
    .replace("lanes, valids, False)", "lanes, valids)")
    .replace("sx, sxx, n, k", _WIDE_STATE)
    .replace("k, forced = ", "window, forced = ")
    .replace(
        "    sx = cutlass.Int64(0)\n    sxx = cutlass.Int64(0)\n",
        "    xh = cutlass.Int64(0)\n    xl = cutlass.Int64(0)\n"
        "    hh = cutlass.Uint64(0)\n    hl = cutlass.Uint64(0)\n    ll = cutlass.Uint64(0)\n",
    )
)


@pytest.mark.cuda
@skipIfNotCUDA()
# Two group sizes for each element width: past one mask word of escaped
# lanes (80) and past what the integer sums hold (300).
@pytest.mark.parametrize(
    ("lanes", "dtype"),
    [
        (80, torch.bfloat16),
        (300, torch.bfloat16),
        (80, torch.float32),
        (300, torch.float32),
    ],
)
def test_cuda_runtime_sums_groups_past_a_mask_word_and_past_the_count(
    lanes: int, dtype: torch.dtype, tmp_path: Path
) -> None:
    wide = dtype is torch.float32
    template = _WIDE_RUNTIME_KERNEL if wide else _RUNTIME_KERNEL
    assert ("fxw_group" in template) is wide and "sxx" not in _WIDE_RUNTIME_KERNEL
    # The DSL reads a kernel's source from its file.
    path = tmp_path / f"fixed_point_runtime_{lanes}_{int(wide)}.py"
    path.write_text(template.format(lanes=lanes, trips=2))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    namespace = vars(module)
    shape = (12, 2 * lanes, 1)
    one_window = _ONE_WIDE_WINDOW if wide else _ONE_WINDOW
    for name, x in _families(shape, dtype).items():
        rows = x.reshape(12, 2 * lanes)
        got = [value.cpu() for value in namespace["sums"](rows.to(DEVICE))]  # type: ignore[operator]
        finite = torch.isfinite(rows.float()).all(dim=1)
        cleaned = torch.where(
            torch.isfinite(rows.float()), rows.float(), torch.zeros(())
        ).to(dtype)
        exact = _exact(cleaned.reshape(12, 2 * lanes, 1), pivot=True)
        deviations = cleaned.double() - cleaned.double()[:, :1]
        scales = _scales(deviations.reshape(12, 2 * lanes, 1), exact)
        # One thread a row: fp64 adds of the integer sums it converts.  At
        # most one for each of the two groups, and one more a group that
        # passes what the sums hold (two groups that fit them together
        # make one).
        partials = 2 * math.ceil(lanes / _HELD[wide])
        for value, reference, scale in zip(got, exact, scales, strict=True):
            # Infinities and NaNs reach the sums through the fp64 statements.
            assert not bool(torch.isfinite(value[~finite]).any()), name
            errors = _ulps(value, reference[:, 0], scale[:, 0])[finite]
            if not finite.any():
                continue
            assert float(errors.max()) <= _ANY_ORDER * 2 * lanes, (name, lanes)
            if name in one_window:
                # (twelve rows: nine of them, at least)
                held = errors <= _one_window_bound(partials)
                _assert_one_window(held, name, cells=0.75)


# The limb sums of one group outside every loop, without a pivot: the trace
# knows the thread's window (the smallest), and the DSL folds its arithmetic
# in Python.
_STRAIGHT_WIDE_RUNTIME_KERNEL = (
    _WIDE_RUNTIME_KERNEL.replace(
        "    for offset in range(cutlass.Int32(0), cutlass.Int32(LANES * TRIPS), cutlass.Int32(LANES)):\n",
        "    offset = cutlass.Int32(0)\n    if cutlass.const_expr(TRIPS == 1):\n",
    )
    .replace("fx.fxw_begin(pivot)", "fx.fxw_begin(None)")
    .replace("forced, pivot, lanes, valids)", "forced, None, lanes, valids)")
    .replace("window, pivot)\n", "window, None)\n")
)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_runtime_limb_sums_convert_at_a_window_the_trace_knows(
    tmp_path: Path,
) -> None:
    template = _STRAIGHT_WIDE_RUNTIME_KERNEL
    assert "for offset" not in template and template.count("None") >= 3
    path = tmp_path / "fixed_point_runtime_straight.py"
    path.write_text(template.format(lanes=16, trips=1))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    namespace = vars(module)
    shape = (12, 16, 1)
    families = _families(shape, torch.float32)
    for name in ("randn", "offset", "zeros", "dense"):
        rows = families[name].reshape(12, 16)
        got = [value.cpu() for value in namespace["sums"](rows.to(DEVICE))]  # type: ignore[operator]
        exact = _exact(rows.reshape(12, 16, 1), pivot=False)
        for value, reference in zip(got, exact, strict=True):
            # One thread, one window, no drain: exact, rounded once.
            assert float(_ulps(value, reference[:, 0]).max()) <= 0.5, name


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_runtime_limb_sums_take_the_edge_fields_of_the_window(
    tmp_path: Path,
) -> None:
    # A thread splits an element into its limbs by fp32 arithmetic, and
    # tells the elements of its window by two fp32 compares of the scaled
    # value.  Behind a pivot of 1.0 (and nothing larger among the lanes the
    # window is placed by: lanes 0, 5, 10 and 15 of the first group) the
    # window is the 32 exponent fields from 27 below the pivot's.  The
    # elements of its lowest field with their last bit set, and of its
    # highest with every bit set, are on the grid and below its top: the
    # sums are exact.  One field further out an element takes the kernel's
    # statements, and the one above raises the window for the lanes behind.
    path = tmp_path / "fixed_point_runtime_edges.py"
    path.write_text(_WIDE_RUNTIME_KERNEL.format(lanes=16, trips=2))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    low = (1.0 + 2.0**-23) * 2.0**-27
    high = (2.0 - 2.0**-23) * 2.0**4
    below = (2.0 - 2.0**-23) * 2.0**-28
    above = 2.0**5
    group = [1.0, 0.75, low, -low, high, 0.75, -high, 0.0]
    group += [-0.0, low, -0.5, high, -high, low, -low, 1.0]
    inside = torch.tensor(group + [high, -low, low, -high] * 4, dtype=torch.float64)
    outside = inside.clone()
    outside[2] = below
    outside[6] = -above
    outside[20] = above
    outside[25] = -below
    rows = torch.stack([inside, outside]).to(torch.float32)
    assert torch.equal(rows.double(), torch.stack([inside, outside]))
    got = [value.cpu() for value in vars(module)["sums"](rows.to(DEVICE))]  # type: ignore[operator]
    exact = _exact(rows.reshape(2, 32, 1), pivot=True)
    for value, reference in zip(got, exact, strict=True):
        errors = _ulps(value, reference[:, 0])
        # One thread, one window, no drain: exact, rounded once.
        assert float(errors[0]) <= 0.5, errors
        # Four elements through the kernel's statements and a drain: a few
        # fp64 adds.
        assert float(errors[1]) <= 4.0, errors
