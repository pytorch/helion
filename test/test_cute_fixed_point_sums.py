"""fp64 sums of 16-bit floats' deviations, taken in integers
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
import textwrap
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import fixed_point_sums
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion.autotuner.aot_compile import generate_standalone_file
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
            acc1, acc2, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k = _cute_fx_group(acc1, acc2, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k, _fxs0_forced, pivot_load, _fxs0_lanes, _fxs0_valids)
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
    assert f"_fxs0_lanes.append(load if {mask} else cutlass.BFloat16(0))" in code
    assert (
        f"_fxs0_valids.append(cutlass.Int32(1) if {mask} else cutlass.Int32(0))" in code
    )
    assert code.count("_cute_fx_group(") == 1
    # Neither sum nor an fp64 value only they read is left in the lane.
    assert "acc1 = acc1 +" not in code and "acc2 = acc2 +" not in code
    assert "v_3" not in code and "to_1" not in code and "shifted" not in code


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
        _fxs0_spare1, acc, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k = _cute_fx_group(_fxs0_spare1, acc, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k, _fxs0_forced, None, _fxs0_lanes, _fxs0_valids)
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
            acc1, acc2, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k = _cute_fx_group(acc1, acc2, _fxs0_used, _fxs0_sx, _fxs0_sxx, _fxs0_n, _fxs0_k, _fxs0_forced, pivot_load, _fxs0_lanes, _fxs0_valids)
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
    # fp32 elements have 24-bit significands: no window to speak of.
    "fp32_elements": (_PAIR, {"x": "cutlass.Float32"}),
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


def _config(layout: str, on: bool = True) -> helion.Config:
    return helion.Config(**_LAYOUTS[layout], cute_fixed_point_sums=on)


def _shape(layout: str) -> tuple[int, int, int]:
    # 100 rows leave the eight-lane groups a masked tail; 600 rows on one
    # thread pass the 255 elements the integer sums hold three times.
    return {
        "unroll8": (8, 100, 48),
        "lanes": (8, 96, 48),
        "one_thread": (4, 600, 64),
        "two_cells": (8, 100, 48),
    }[layout]


def _render(kernel: helion.Kernel, layout: str, on: bool = True) -> str:
    args = (torch.empty(*_shape(layout), dtype=torch.bfloat16),)
    with mock_cuda_unavailable(), forbid_native_compile():
        return cpu_bind(kernel, args).to_code(_config(layout, on))


def test_an_unversioned_aot_bundle_keeps_the_fp64_statements(tmp_path: Path) -> None:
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
    args = (torch.empty(*_shape("unroll8"), dtype=torch.bfloat16),)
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


def test_the_knob_is_offered_where_an_fp64_sum_reads_16_bit_floats() -> None:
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
        # fp32 elements, or no fp64 sum: not offered, and rejected.
        for kernel, dtype in (
            (_moments, torch.float32),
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
    tiny_pivot[:, 0, :] *= 2.0**-12 if dtype is torch.float16 else 2.0**-25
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
    if dtype is torch.bfloat16:
        families["subnormal"] = base * 2.0**-127
        # Past every window (2**43 and up): the fp64 statements alone.
        families["huge"] = base * 2.0**60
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


def _ulps(result: torch.Tensor, exact: torch.Tensor) -> torch.Tensor:
    spacing = (
        torch.nextafter(exact.abs(), torch.full_like(exact, float("inf"))) - exact.abs()
    )
    return (result - exact).abs() / spacing


# Families whose elements a thread holds in one window.
_ONE_WINDOW = ("randn", "relu", "sparse", "offset", "zeros", "subnormal")


def _check(kernel: helion.Kernel, layout: str, dtype: torch.dtype, pivot: bool) -> None:
    shape = _shape(layout)
    probe = torch.empty(shape, dtype=dtype, device=DEVICE)
    bound = kernel._bind_isolated((probe,))
    assert "_cute_fx_group(" in bound.to_code(_config(layout))
    fixed = bound.compile_config(_config(layout))
    plain = bound.compile_config(_config(layout, on=False))
    for name, x in _families(shape, dtype).items():
        got = [value.cpu() for value in fixed(x.to(DEVICE))]
        reference = [value.cpu() for value in plain(x.to(DEVICE))]
        finite = torch.isfinite(x.float()).all(dim=1)
        # A cell with an infinity or a NaN: the kernel's statements alone.
        for value, ref in zip(got, reference, strict=True):
            same = (value == ref) | (value.isnan() & ref.isnan())
            assert bool(same[~finite].all()), name
        cleaned = torch.where(torch.isfinite(x.float()), x.float(), torch.zeros(())).to(
            dtype
        )
        for value, ref, exact in zip(
            got, reference, _exact(cleaned, pivot), strict=True
        ):
            error = float(_ulps(value, exact)[finite].max())
            worst = float(_ulps(ref, exact)[finite].max())
            if name in _ONE_WINDOW and layout != "one_thread":
                # One window, no drain, two threads a cell: each thread's
                # sums are exact and their one add rounds once.
                assert error <= 0.5, (name, error)
            # Elsewhere part of the sum goes through the fp64 statements or
            # is drained: no further from the exact sum than their worst
            # cell, give or take the last bit.
            assert error <= max(worst, 1.0), (name, error, worst)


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
        acc1, acc2, used, sx, sxx, n, k = fx.fx_group(acc1, acc2, used, sx, sxx, n, k, forced, pivot, lanes, valids)
    acc1, acc2 = fx.fx_finish(acc1, acc2, used, sx, sxx, n, k, pivot)
    (first.iterator + row * cutlass.Int32(first.layout.stride[0])).store(cutlass.Float64(acc1))
    (second.iterator + row * cutlass.Int32(second.layout.stride[0])).store(cutlass.Float64(acc2))


def sums(x):
    first = torch.empty(x.size(0), dtype=torch.float64, device=x.device)
    second = torch.empty(x.size(0), dtype=torch.float64, device=x.device)
    _launcher(_sums, (x.size(0),), x, first, second, block=(1, 1, 1))
    return first, second
"""


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("lanes", [80, 300])
def test_cuda_runtime_sums_groups_past_a_mask_word_and_past_the_count(
    lanes: int, tmp_path: Path
) -> None:
    # The DSL reads a kernel's source from its file.
    path = tmp_path / f"fixed_point_runtime_{lanes}.py"
    path.write_text(_RUNTIME_KERNEL.format(lanes=lanes, trips=2))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    namespace = vars(module)
    shape = (12, 2 * lanes, 1)
    for name, x in _families(shape, torch.bfloat16).items():
        rows = x.reshape(12, 2 * lanes)
        got = [value.cpu() for value in namespace["sums"](rows.to(DEVICE))]  # type: ignore[operator]
        finite = torch.isfinite(rows.float()).all(dim=1)
        cleaned = torch.where(
            torch.isfinite(rows.float()), rows.float(), torch.zeros(())
        ).to(torch.bfloat16)
        exact = _exact(cleaned.reshape(12, 2 * lanes, 1), pivot=True)
        for value, reference in zip(got, exact, strict=True):
            # Infinities and NaNs reach the sums through the fp64 statements.
            assert not bool(torch.isfinite(value[~finite]).any()), name
            error = (
                float(_ulps(value, reference[:, 0])[finite].max())
                if finite.any()
                else 0.0
            )
            # One thread a row: a few fp64 adds of exact partial sums.
            bound = 2.0 if name in _ONE_WINDOW else 2.0**20
            assert error <= bound, (name, lanes, error)
