"""Masked loads of Metal kernels, rendered on CPU: a masked-off element keeps
the index of each full ``:`` slice that no mask bounds in its address and
moves the rest to 0 (``msl_ast_walker.select_masked_loads``), so a thread's
consecutive elements along the slice keep consecutive addresses.
``test_metal.py``'s ``TestMetalMaskedLoads`` runs them on MPS."""

from __future__ import annotations

import ast
import re
from unittest.mock import Mock

import pytest
import torch

import helion
from helion._compiler.metal import metal_jit
from helion._compiler.metal.export import record_launches
from helion._compiler.metal.lane_fold import INSIDE_SLICE_GLOBAL
from helion._compiler.metal.msl_ast_walker import _masked_positions_moved
from helion._testing import skipUnlessBackends
from helion._testing.metal import _load
from helion._testing.metal import copy_intervals
from helion._testing.metal import elementwise_add
from helion._testing.metal import previous_rows
from helion._testing.metal import render_code_and_msl
from helion._testing.metal import render_msl
from helion._testing.metal import slice_row_sums
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def test_row_tail_keeps_the_slice_positions() -> None:
    # 100 rows in tiles of 16: the rows are masked, the 128-wide slice
    # isn't, so a masked-off row loads row 0 at its own column.
    msl = render_msl(
        slice_row_sums, (torch.randn(100, 128),), helion.Config(block_sizes=[16])
    )
    load = (
        "_helion_masked(x[((mask_0 ? (indices_0 * 128) : 0) + "
        "(0 + indices_1__lane{}))], mask_0, 0)"
    )
    for lane in range(8):
        assert load.format(lane) in msl, msl
    assert "x[(mask_0 ?" not in msl, msl


@helion.kernel(backend="metal", static_shapes=True)
def slice_row_sums_into(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """slice_row_sums into a caller's ``out``."""
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].sum(-1)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def _METAL_INSIDE_SLICE_row_sums(x: torch.Tensor) -> torch.Tensor:
    """slice_row_sums under a name that starts like a recorded slice."""
    out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].sum(-1)
    return out


def test_a_buffer_that_may_overlap_a_written_one_loads_under_its_mask() -> None:
    # The 8-wide slice fits its threads (no lane loop). x apart from out
    # keeps its slice positions; x on another storage over out's bytes reads
    # nothing where its mask fails, since a masked-off row would read row 0
    # along the slice while out's thread writes those bytes.
    config = helion.Config(block_sizes=[16])
    memory = bytearray(100 * 8 * 4)
    x = torch.frombuffer(memory, dtype=torch.float32, count=800).view(100, 8)
    out = torch.frombuffer(memory, dtype=torch.float32, count=100, offset=4)
    args = (torch.randn(100, 8), torch.empty(100))
    apart = render_msl(slice_row_sums_into, args, config)
    kept = "_helion_masked(x[((mask_0 ? (indices_0 * 8) : 0) + (0 + indices_1))]"
    assert kept in apart, apart
    overlapping = render_msl(slice_row_sums_into, args, config, run_args=(x, out))
    assert "(mask_0 ? x[((indices_0 * 8) + (0 + indices_1))] : (0))" in overlapping
    assert kept not in overlapping, overlapping


def test_bfloat_lane_loads_with_unclassified_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate MPS without the allocator ownership check. All three lanes
    # can select a bfloat's bits when the wrapper allocates the sums. A
    # caller's sums could alias x, so even a masked-off read of x[0] is unsafe.
    x = torch.empty(37, 300, dtype=torch.bfloat16)
    sums = torch.empty(37, dtype=x.dtype)
    config = helion.Config(block_sizes=[1], num_warps=4)
    monkeypatch.setattr(metal_jit, "lane_arg_relations", lambda args: ((0, 1, False),))
    fresh = render_msl(slice_row_sums, (x,), config)
    assert "inline bfloat _helion_masked(const device bfloat&" in fresh
    assert fresh.count("_helion_masked(x[") == 3
    caller = render_msl(slice_row_sums_into, (x, sums), config)
    assert "_helion_masked(x[" not in caller
    assert caller.count("? x[") == 3


@helion.kernel(backend="metal", static_shapes=True)
def shifted_copy(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for t in hl.tile(x.size(0)):
        out[t] = hl.load(x, [t], extra_mask=t.index > 0)
    return out


def test_scalar_selection_rechecks_a_warm_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    # No slices or lane loops. Distinct storage handles, with x[0] at
    # out[6]: the only conflicting read is the one a select would add.
    memory = bytearray(13 * 4)
    x = torch.frombuffer(memory, dtype=torch.float32, count=7, offset=24)
    out = torch.frombuffer(memory, dtype=torch.float32, count=7)
    apart = (torch.empty(7), torch.empty(7))
    config = helion.Config(block_sizes=[8], num_threads=[8])
    mod, _, _ = _load(shifted_copy, apart, config, module_key="scalar_selection")
    compiler = Mock()
    monkeypatch.setattr(torch.mps, "compile_shader", compiler)
    mod.shifted_copy(*apart)
    mod.shifted_copy(x, out)
    mod.shifted_copy(*apart)
    assert compiler.call_count == 2
    fast, guarded = [call.args[0] for call in compiler.call_args_list]
    assert "_helion_masked(x[" in fast
    assert "_helion_masked(x[" not in guarded and "? x[indices_0] :" in guarded
    monkeypatch.setattr(metal_jit, "lane_arg_relations", lambda args: ((0, 1, False),))
    mod.shifted_copy(*apart)
    assert compiler.call_count == 3
    assert compiler.call_args.args[0] == guarded


def test_wide_lanes_narrow_only_the_live_load_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = torch.empty(2, 7)
    bounds = torch.tensor([[0, 7], [1, 6]])
    config = helion.Config(block_sizes=[4], num_threads=[4])
    mod, _, _ = _load(copy_intervals, (x, bounds), config, module_key="wide_loads")
    narrow_lib, wide_lib = Mock(), Mock()
    compiler = Mock(side_effect=[narrow_lib, wide_lib])
    monkeypatch.setattr(torch.mps, "compile_shader", compiler)
    # The same argument shape can bind a different backing storage. Model
    # the uint boundary without allocating a multi-gigabyte buffer.
    extent = metal_jit._extent
    size = 2**32
    monkeypatch.setattr(metal_jit, "_extent", lambda t: size if t is x else extent(t))
    mod.copy_intervals(x, bounds)
    size += 1
    mod.copy_intervals(x, bounds)
    mod.copy_intervals(torch.empty(15)[1:].view_as(x), bounds)
    size -= 1
    mod.copy_intervals(x, bounds)
    assert compiler.call_count == 2
    assert len(narrow_lib.method_calls) == len(wide_lib.method_calls) == 2
    fast, wide = [call.args[0] for call in compiler.call_args_list]
    assert "_helion_masked(x[(mask_1 ? static_cast<uint>(" in fast, fast
    assert "static_cast<ulong>(offset_1)" in fast
    assert "(indices_1 >= offset_1)" in fast and "(indices_1 < stop)" in fast
    assert "_helion_masked(x[(mask_1 ? static_cast<uint>(" not in wide
    # Captures do not have the native launch guard, even for a small example.
    (launch,) = record_launches(mod.copy_intervals, (x, bounds), num_sm=16)
    assert launch.source == wide


def test_fresh_output_keeps_selection_without_launch_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = torch.empty(7), torch.empty(7)
    config = helion.Config(block_sizes=[8], num_threads=[8])
    mod, _, _ = _load(elementwise_add, args, config, module_key="fresh_selection")
    monkeypatch.setattr(
        metal_jit, "lane_arg_relations", lambda args: ((0, 2, False), (1, 2, False))
    )
    compiler = Mock()
    monkeypatch.setattr(torch.mps, "compile_shader", compiler)
    mod.elementwise_add(*args)
    assert "_helion_masked(x[" in compiler.call_args.args[0]
    monkeypatch.setattr(
        metal_jit, "lane_arg_relations", Mock(side_effect=AssertionError)
    )
    mod.elementwise_add(*args)
    compiler.assert_called_once()


def test_a_kernel_named_like_a_recorded_slice() -> None:
    msl = render_msl(
        _METAL_INSIDE_SLICE_row_sums,
        (torch.randn(100, 128),),
        helion.Config(block_sizes=[16]),
    )
    assert "x[((mask_0 ? (indices_0 * 128) : 0) + (0 + indices_1__lane0))]" in msl


@helion.kernel(backend="metal", static_shapes=True)
def grid_row_sums(x: torch.Tensor) -> torch.Tensor:
    """Each row's sum over its ``:`` slice, a row per program: no mask."""
    out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
    for r in hl.grid(x.size(0)):
        out[r] = x[r, :].sum(-1)
    return out


def test_only_a_masked_load_records_its_slices() -> None:
    # A record keys the launch plans on the buffers' relations, which only
    # a masked load that keeps its slice positions needs.
    x = torch.randn(100, 8)
    masked, _ = render_code_and_msl(
        slice_row_sums, (x,), helion.Config(block_sizes=[16])
    )
    assert INSIDE_SLICE_GLOBAL in masked, masked
    unmasked, _ = render_code_and_msl(grid_row_sums, (x,), helion.Config())
    assert "tl.load(x + (offsets_0 * 8 + (0 + indices_1) * 1), None)" in unmasked
    assert INSIDE_SLICE_GLOBAL not in unmasked, unmasked


def test_every_position_masked_selects_the_offset() -> None:
    msl = render_msl(
        elementwise_add,
        (torch.randn(1000), torch.randn(1000)),
        helion.Config(block_sizes=[256]),
    )
    assert "_helion_masked(x[(mask_0 ? indices_0 : 0)], mask_0, 0)" in msl, msl


def test_a_users_condition_selects_the_offset() -> None:
    # The columns are a tile, not a full ':' slice: under the user's
    # condition on the row the kernel may read a tile past a smaller
    # tensor, so the load selects its whole offset.
    msl = render_msl(
        previous_rows, (torch.randn(3, 128),), helion.Config(block_sizes=[128])
    )
    load = r"x\[\(v_\d+ \? \(\((sub|index_\d+) \* 128\) \+ indices_0\) : 0\)\]"
    assert re.search(load, msl), msl
    # A row below zero counts from the end of x's 3 rows: the load's row is
    # ``sub`` itself or ``sub`` wrapped by the row count.
    row = re.search(load, msl).group(1)
    if row != "sub":
        wrapped = f"auto {row} = ((sub < 0) ? (((sub + 3) < 0) ? sub : (sub + 3))"
        assert f"{wrapped} : sub);" in msl, msl


@helion.kernel(backend="metal", static_shapes=True)
def padded_row(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r, c in hl.tile([3, 16]):
        if r.index >= 3:
            out[r, c] = x[r, c]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def padded_row_loop(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r, c in hl.tile([3, 16]):
        for _ in hl.grid((r.index >= 3).to(torch.int32)):
            out[r, c] = x[r, c]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def padded_row_gate(
    x: torch.Tensor, out: torch.Tensor, a: float, b: float
) -> torch.Tensor:
    for r, c in hl.tile([3, 16]):
        if r.index >= 3:
            gate = a
        else:
            gate = b
        if gate > 0.0:
            out[r, c] = x[r, c]
    return out


@pytest.mark.parametrize(
    ("kernel", "extra"),
    [(padded_row, ()), (padded_row_loop, ()), (padded_row_gate, (1.0, 0.0))],
)
def test_a_users_branch_selects_the_offset(
    kernel: helion.Kernel, extra: tuple[float, ...]
) -> None:
    # Only the padded row 3, which mask_0 = r < 3 masks off, enters the
    # branch, the loop or the gate set under the branch: a 16-wide column
    # tile there may lie past a 2-wide x, so it moves with the row.
    msl = render_msl(
        kernel,
        (torch.randn(4, 2), torch.zeros(3, 16), *extra),
        helion.Config(block_sizes=[4, 16], num_threads=[4, 16], pid_type="xyz"),
    )
    load = "_helion_masked(x[(mask_0 ? ((indices_0 * 2) + indices_1) : 0)], mask_0, 0)"
    assert load in msl, msl


#: The parameters the expressions read, the same in every thread.
_UNIFORM = frozenset({"stride", "end", "indices_4__lane9"})

#: The names the lane passes made.
_LANE_COPIES = frozenset({"indices_4__lane1"})

#: The full ':' slices of the buffer that no mask bounds.
_INSIDE = frozenset({"indices_4"})


def _moved(offset: str) -> str | None:
    """:func:`_masked_positions_moved` of *offset* under ``mask_0``."""
    moved = _masked_positions_moved(
        ast.parse(offset, mode="eval").body,
        ast.parse("mask_0", mode="eval").body,
        _INSIDE,
        _UNIFORM,
        _LANE_COPIES,
    )
    return None if moved is None else ast.unparse(moved)


@pytest.mark.parametrize(
    ("offset", "moved"),
    [
        (
            "indices_2 * stride + indices_0 * 128 + indices_4__lane1",
            (
                "(indices_2 * stride + indices_0 * 128 if mask_0 else 0)"
                " + indices_4__lane1"
            ),
        ),
        # A parameter or a local of codegen's is no lane copy, whatever its
        # name.
        (
            "indices_0 * 64 + indices_4__lane9 * 32 + indices_4",
            "(indices_0 * 64 + indices_4__lane9 * 32 if mask_0 else 0) + indices_4",
        ),
        (
            "indices_0 * 64 + indices_4__lane7 * 32 + indices_4",
            "(indices_0 * 64 + indices_4__lane7 * 32 if mask_0 else 0) + indices_4",
        ),
        (
            "(end - 1) * 128 + row[0] * stride + (0 + indices_4__lane1) * stride",
            (
                "((end - 1) * 128 + row[0] * stride if mask_0 else 0)"
                " + (0 + indices_4__lane1) * stride"
            ),
        ),
    ],
)
def test_moves_all_but_the_inside_slices(offset: str, moved: str) -> None:
    # Every term moves, a uniform one or a read of memory too, but the
    # slice's index times its stride.
    assert _moved(offset) == moved


@pytest.mark.parametrize(
    ("offset", "why"),
    [
        ("indices_0 * 128 + indices_1", "no slice kept"),
        ("indices_4__lane1 * stride", "nothing moved"),
        ("indices_4__lane1 * indices_0 + indices_0 * 128", "a stride that varies"),
        ("(indices_4__lane1 + 1) * stride + indices_0 * 128", "a shifted index"),
    ],
)
def test_selects_the_offset(offset: str, why: str) -> None:
    assert _moved(offset) is None, why
