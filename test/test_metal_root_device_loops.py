"""Metal thread axes of the device loops of a kernel with several roots,
rendered on CPU without a Metal device."""

from __future__ import annotations

import ast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.metal.export import record_launches
from helion._compiler.metal.loop_counter import counter_type
from helion._compiler.metal.metal_jit import _generate_msl_kernel
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import with_index_type
from helion._testing.metal import _load
from helion._testing.metal import lane_copy
from helion._testing.metal import render_msl
from helion._testing.metal import slice_row_sums
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def _loaded_bounds(bounds: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.grid(bounds.size(0)):
        start = bounds[row, 0]
        stop = bounds[row, 1]
        for i in hl.grid(start, 1):
            out[row, i + 1] = i
        for j in hl.grid(1, stop, -1):
            out[row, j + 2] = j


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@forbid_cuda_work()
def test_signed_device_bounds(dtype: torch.dtype) -> None:
    # The ascending loop visits -1 and 0, the descending one 1, 0 and -1.
    # A uint cast before widening makes both ranges empty.
    bounds = torch.tensor([[-1, -2]], dtype=dtype)
    out = torch.empty(1, 4, dtype=dtype)
    msl = render_msl(_loaded_bounds, (bounds, out), helion.Config(block_sizes=[]))
    assert "auto start = bounds[0];" in msl and "auto stop = bounds[1];" in msl
    assert (
        "for (long offset_1 = static_cast<long>(start); offset_1 < 1; offset_1 += 1)"
        in msl
    )
    assert (
        "for (long offset_2 = 1; offset_2 > static_cast<long>(stop); offset_2 += (-1))"
        in msl
    )


@pytest.mark.parametrize("loaded_stop, threads", [(False, 1), (True, 1), (True, 4)])
@forbid_cuda_work()
def test_wide_device_lane_bounds(loaded_stop: bool, threads: int) -> None:
    @helion.kernel(backend="metal", static_shapes=True, index_dtype=torch.int64)
    def copy_indices(
        bounds: torch.Tensor, out: torch.Tensor, loaded_stop: hl.constexpr
    ) -> None:
        for row in hl.grid(bounds.size(0)):
            start = bounds[row, 0]
            stop = bounds[row, 1] if loaded_stop else 2**32 + 3
            for tile in hl.tile(start, stop):
                out[row, tile.index & 3] = tile.index

    # Narrowing to uint before adding each lane's index drops every
    # live lane from the lower-bound check. Use unsigned arithmetic for
    # padding past LONG_MAX and a signed result for negative origins.
    intervals = [[2**32, 2**32 + 3]]
    if loaded_stop:
        intervals.extend([[2**63 - 2, 2**63 - 1], [-2, 1]])
    args = (
        torch.tensor(intervals),
        torch.empty(len(intervals), 4, dtype=torch.int64),
        loaded_stop,
    )
    config = helion.Config(block_sizes=[4], num_threads=[threads])
    msl = render_msl(copy_indices, args, config)
    assert "for (long offset_1 = static_cast<long>(start);" in msl
    if loaded_stop:
        position = "lane_1" if threads == 1 else "tid[0]"
        assert (
            "auto indices_1 = static_cast<long>((static_cast<ulong>(offset_1) "
            f"+ {position}));" in msl
        )
        assert "((indices_1 >= offset_1) & (indices_1 < stop))" in msl
    else:
        assert "auto indices_1 = (static_cast<long>(offset_1) + lane_1);" in msl
        assert "indices_1 < 4294967299" in msl


@pytest.mark.parametrize("threads", [2, 4])
@forbid_cuda_work()
def test_negative_device_tile_with_thread_axis(threads: int) -> None:
    @helion.kernel(backend="metal", static_shapes=True, index_dtype=torch.int64)
    def copy_indices(out: torch.Tensor) -> None:
        for row in hl.grid(out.size(0)):
            for tile in hl.tile(-2, 1):
                out[row, tile.index + 2] = tile.index

    config = helion.Config(block_sizes=[4], num_threads=[threads])
    msl = render_msl(copy_indices, (torch.empty(2, 3, dtype=torch.int64),), config)
    # The counter fits in int, but adding uint tid directly would turn
    # -2 and -1 into large positive indices that fail the tail mask.
    assert "for (int offset_1 = (-2); offset_1 < 1;" in msl
    base = "static_cast<long>(offset_1)"
    index = (
        f"(({base} + (tid[0] * 2)) + lane_1)" if threads == 2 else f"({base} + tid[0])"
    )
    assert f"auto indices_1 = {index};" in msl
    assert "(indices_1 < 1)" in msl


@pytest.mark.parametrize("loaded_stop", [False, True])
@forbid_cuda_work()
def test_surplus_threads_cannot_overflow_an_aligned_tile(loaded_stop: bool) -> None:
    @helion.kernel(backend="metal", static_shapes=True, index_dtype=torch.int64)
    def copy_indices(
        stops: torch.Tensor,
        out: torch.Tensor,
        other: torch.Tensor,
        loaded_stop: hl.constexpr,
    ) -> None:
        for row in hl.grid(out.size(0)):
            stop = stops[row] if loaded_stop else 2**63 - 1
            for tile in hl.tile(2**63 - 4, stop):
                out[row, tile.index & 3] = tile.index
            for cols in hl.tile(other.size(1)):
                other[row, cols] = cols.index

    args = (
        torch.full((2,), 2**63 - 1, dtype=torch.int64),
        torch.empty(2, 4, dtype=torch.int64),
        torch.empty(2, 8, dtype=torch.int64),
        loaded_stop,
    )
    config = helion.Config(block_sizes=[4, 8], num_threads=[4, 8])
    msl = render_msl(copy_indices, args, config)
    # The tile ends exactly at LONG_MAX. The second loop also launches
    # threads 4 through 7, which form an index before checking tid.
    assert "constexpr uint _TG_SIZE_X = 8;" in msl
    assert "static_cast<long>((static_cast<ulong>(offset_1) + tid[0]))" in msl
    assert "(tid[0] < _BLOCK_SIZE_1)" in msl
    assert "auto indices_2 = (offset_2 + tid[0]);" in msl
    # Using an unsigned offset must not force a retry that restores a
    # redundant mask on the wider, exactly divisible sibling.
    assert "indices_2 < 8" not in msl


@forbid_cuda_work()
def test_static_persistent_counters() -> None:
    args = (torch.empty(513),)
    kernel = with_index_type(lane_copy)
    blocked = helion.Config(block_sizes=[16], pid_type="persistent_blocked")
    msl = render_msl(kernel, args, blocked, num_sm=8)
    assert (
        "for (int virtual_pid = start_pid; virtual_pid < end_pid; virtual_pid += 1)"
        in msl
    )

    # 33 tiles. With an export's core count the final step from ID 32
    # can reach INT_MAX or one beyond, even for the same binding.
    for cores, multiplier, width in (
        (8, 1, "int"),
        (8, 3, "int"),
        (2**31 - 33, 1, "int"),
        (2**31 - 32, 1, "long"),
    ):
        config = helion.Config(
            block_sizes=[16],
            pid_type="persistent_interleaved",
            num_sm_multiplier=multiplier,
        )
        msl = render_msl(kernel, args, config, num_sm=cores)
        step = "_NUM_SM" if multiplier == 1 else "(_NUM_SM * 3)"
        assert f"constexpr int _NUM_SM = {cores};" in msl
        assert "auto total_pids = 33;" in msl
        assert (
            f"for ({width} virtual_pid = tgid[0]; virtual_pid < total_pids; "
            f"virtual_pid += {step})" in msl
        )


@forbid_cuda_work()
def test_small_persistent_grid_with_wide_tensor_indices() -> None:
    config = helion.Config(
        block_sizes=[16], pid_type="persistent_interleaved", num_sm_multiplier=3
    )
    kernel = with_index_type(lane_copy, torch.int64)
    msl = render_msl(kernel, (torch.empty(513),), config, num_sm=8)
    assert "auto total_pids = static_cast<uint>(33);" in msl
    assert (
        "for (int virtual_pid = tgid[0]; virtual_pid < total_pids; "
        "virtual_pid += (_NUM_SM * 3))" in msl
    )


@forbid_cuda_work()
def test_rolled_counter_includes_the_last_increment() -> None:
    config = helion.Config(block_sizes=[1], reduction_loops=[128])
    scalar = torch.empty(1, 1)
    for end, width in ((2**31 - 128, "int"), (2**31 - 1, "long")):
        msl = render_msl(slice_row_sums, (scalar.expand(1, end),), config)
        assert (
            f"for ({width} roffset_1 = 0; roffset_1 < {end}; "
            "roffset_1 += _REDUCTION_BLOCK_1)" in msl
        )


@forbid_cuda_work()
def test_native_loop_plan_rechecks_scalar_stop() -> None:
    @helion.kernel(backend="metal", static_shapes=False, index_dtype=torch.int32)
    def row_mean(x: torch.Tensor) -> torch.Tensor:
        m, n = x.size()
        out = torch.empty(m, device=x.device, dtype=x.dtype)
        for rows in hl.tile(m):
            out[rows] = x[rows, :].sum(-1) / n
        return out

    config = helion.Config(block_sizes=[1], reduction_loops=[128])
    scalar = torch.empty(1, 1)
    args = (scalar.expand(1, 1024),)
    module, _, args = _load(row_mean, args, config, module_key="scalar_stop")
    with patch.object(torch.mps, "compile_shader", create=True) as compiler:
        for n in (1024, 1025, 2**31 - 1, 2**31 - 2, 1024):
            module.row_mean(scalar.expand(1, n))
    # Ordinary sizes share a simple 32-bit loop. The final step of
    # the longer rows would overflow, so they share a second plan.
    narrow, wide = [call.args[0] for call in compiler.call_args_list]
    assert "for (int roffset_1 = 0;" in narrow
    assert "roffset_1 += _REDUCTION_BLOCK_1" in narrow
    assert "for (long roffset_1 = 0;" in wide
    # A capture can be exported and used with a different row length.
    (launch,) = record_launches(module.row_mean, args)
    assert "for (long roffset_1 = 0;" in launch.source


def test_signed_range_counters() -> None:
    source = """
for i in range(6, -1, -2):
    pass
for j in tl.range(-2147483647, -2147483648, -2):
    pass
for k in range(2147483648, 2147483650):
    pass
for r in tl.range(0, end, 128):
    pass
for s in range(0, end, -4):
    pass
for t in range(0, size, 8):
    pass
for u in range(1, lower, -128):
    pass
"""
    msl = _generate_msl_kernel(
        "ranges",
        ast.parse(source).body,
        ["end", "size", "lower"],
        (42, 2**31 - 1, -(2**31)),
        {},
        by_value={"end": "long"},
    ).render()
    assert "for (int i = 6; i > (-1); i += (-2))" in msl
    assert "for (long j = (-2147483647); j > (-2147483648); j += (-2))" in msl
    assert "for (long k = 2147483648; k < 2147483650;" in msl
    assert "for (long r = 0; r < end;" in msl
    assert "ulong(end) - ulong(r) <= ulong(128) ? long(end) : r + (128)" in msl
    assert "ulong(s) - ulong(end) <= (0ul - ulong((-4)))" in msl
    # Both final increments would overflow a signed int.
    assert "for (int t = 0; t < size; t = metal::addsat(t, int(8)))" in msl
    assert "for (int u = 1; u > lower; u = metal::addsat(u, int((-128))))" in msl


def test_split_groups_each_take_their_final_step() -> None:
    # The first group exits at 2**31, the second at 2**31 - 128.
    args = [ast.Constant(0), ast.Constant(2**31 - 128), ast.Name("BLOCK")]
    assert counter_type(args, {"BLOCK": 128}, 1) == ("int", False)
    assert counter_type(args, {"BLOCK": 128}, 2) == ("long", False)


@helion.kernel(backend="metal", static_shapes=True)
def _nested_loops_beside_a_root(
    x: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    out_z = torch.empty_like(z)
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)], block_size=[2, 2]):
        for tile_k in hl.tile(x.size(2), block_size=2):
            for tile_l in hl.tile(x.size(3), block_size=2):
                out[tile_m, tile_n, tile_k, tile_l] = x[tile_m, tile_n, tile_k, tile_l]
    for tile_p in hl.tile(z.size(0), block_size=2):
        out_z[tile_p] = z[tile_p]
    return out, out_z


@helion.kernel(backend="metal", static_shapes=True)
def _nested_loops(x: torch.Tensor) -> torch.Tensor:
    """``_nested_loops_beside_a_root``'s first root alone."""
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)], block_size=[2, 2]):
        for tile_k in hl.tile(x.size(2), block_size=2):
            for tile_l in hl.tile(x.size(3), block_size=2):
                out[tile_m, tile_n, tile_k, tile_l] = x[tile_m, tile_n, tile_k, tile_l]
    return out


@forbid_cuda_work()
def test_nested_device_loops_beside_another_root_stay_within_three_axes() -> None:
    """Metal has no tile-loop paths, so a device loop's budget counts the
    axes of the grid and the loops above it in its own root: beside the
    1-D root, whose grid lays out its own threads, the 2-D root's tile_k
    takes the third thread axis and tile_l, below it, runs as a lane loop
    of two instead of taking a fourth, which Metal's thread_index refuses.
    The first root alone lays out the same threads, where it took a
    fourth axis and was refused."""
    x = torch.randn(4, 4, 4, 4)
    z = torch.randn(4)
    for kernel, args in (
        (_nested_loops_beside_a_root, (x, z)),
        (_nested_loops, (x,)),
    ):
        code = kernel.bind(args).to_code(helion.Config(num_warps=1))
        assert "_block_dims=(2, 2, 2)" in code
        assert "tid[3]" not in code
        assert code.count(" in range(2):") == 1
