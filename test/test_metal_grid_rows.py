"""CPU tests for the seeds of multi-axis row grids whose passes re-read the
row; ``test/test_metal.py`` runs the seeded layouts on MPS."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.metal.grid_row_heuristic import MetalGridRowReductionHeuristic
from helion._testing import skipUnlessBackends
from helion._testing.metal import grid_softmax
from helion._testing.metal import heuristic_seeds
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def grid_softmax_y_centered(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    # The output pass also reduces over the kept axis ys.
    zs, ys, xs, rs = x.shape
    for tile_z, tile_y, tile_x in hl.tile([zs, ys, xs]):
        top = hl.full([tile_z, tile_y, tile_x], float("-inf"), dtype=torch.float32)
        for tile_r in hl.tile(rs):
            v = (
                x[tile_z, tile_y, tile_x, tile_r].float()
                + y[tile_z, tile_y, tile_x, tile_r].float()
            )
            top = torch.maximum(top, torch.amax(v, -1))
        for tile_r in hl.tile(rs):
            v = (
                x[tile_z, tile_y, tile_x, tile_r].float()
                + y[tile_z, tile_y, tile_x, tile_r].float()
            )
            p = v - top[:, :, :, None]
            out[tile_z, tile_y, tile_x, tile_r] = (p - p.amax(1, keepdim=True)).to(
                out.dtype
            )


@helion.kernel(backend="metal", static_shapes=True)
def grid_copies(x: torch.Tensor, out: torch.Tensor, out2: torch.Tensor) -> None:
    # Two passes over each row, no reduction.
    zs, ys, xs, rs = x.shape
    for tile_z, tile_y, tile_x in hl.tile([zs, ys, xs]):
        for tile_r in hl.tile(rs):
            out[tile_z, tile_y, tile_x, tile_r] = x[tile_z, tile_y, tile_x, tile_r]
        for tile_r in hl.tile(rs):
            out2[tile_z, tile_y, tile_x, tile_r] = x[tile_z, tile_y, tile_x, tile_r]


@helion.kernel(backend="metal", static_shapes=True)
def grid_row_sum(x: torch.Tensor, out: torch.Tensor) -> None:
    # One pass: nothing is re-read.
    zs, ys, xs, rs = x.shape
    for tile_z, tile_y, tile_x in hl.tile([zs, ys, xs]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(rs):
            acc = acc + torch.sum(x[tile_z, tile_y, tile_x, tile_r].float(), -1)
        out[tile_z, tile_y, tile_x] = acc


@helion.kernel(backend="metal", static_shapes=True)
def row_softmax(x: torch.Tensor, out: torch.Tensor) -> None:
    # A one-axis row grid: the row heuristic's.
    rows, rs = x.shape
    for tile_m in hl.tile(rows):
        top = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        for tile_r in hl.tile(rs):
            top = torch.maximum(top, torch.amax(x[tile_m, tile_r].float(), -1))
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_r in hl.tile(rs):
            total = total + torch.sum(
                torch.exp(x[tile_m, tile_r].float() - top[:, None]), -1
            )
        for tile_r in hl.tile(rs):
            p = torch.exp(x[tile_m, tile_r].float() - top[:, None]) / total[:, None]
            out[tile_m, tile_r] = p.to(out.dtype)


def _args(
    zs: int = 2, ys: int = 8, xs: int = 64, rs: int = 1024, transposed: bool = True
) -> tuple[torch.Tensor, ...]:
    # Uninitialized CPU allocations: seeding reads only tensor metadata.
    x = torch.empty(zs, ys, xs, rs, dtype=torch.bfloat16)
    if transposed:
        # Contiguous along ys, the row strided: as Inductor passes a
        # transposed operand.
        y = torch.empty(zs, xs, rs, ys, dtype=torch.bfloat16).permute(0, 3, 1, 2)
    else:
        y = torch.empty(zs, ys, xs, rs, dtype=torch.bfloat16)
    return x, y, torch.empty(zs, ys, xs, rs, dtype=torch.bfloat16)


def _seeds(kernel: helion.Kernel, args: tuple[torch.Tensor, ...]) -> list:
    return [
        (s.block_sizes, s.num_threads, s.num_warps)
        for s in heuristic_seeds(MetalGridRowReductionHeuristic, kernel.bind(args))
    ]


def test_transposed_operand_gets_private_lanes() -> None:
    # Grid blocks (z, y, x), then the three passes; ys = 8 goes whole to each
    # program, every pass takes the whole 1024-wide row.
    assert _seeds(grid_softmax, _args()) == [
        ([1, 8, 1, 1024, 1024, 1024], [1, 1, 1, 256, 256, 256], 8),
        ([1, 8, 1, 1024, 1024, 1024], [1, 1, 1, 512, 512, 512], 16),
    ]
    bound = grid_softmax.bind(_args())
    (seed, *_rest) = heuristic_seeds(MetalGridRowReductionHeuristic, bound)
    assert bound.config_spec.default_config().block_sizes != seed.block_sizes
    msl = render_msl(grid_softmax, _args(), seed)
    body = msl[msl.index("kernel void") :]
    # The row's threads combine their lanes with threadgroup collectives.
    assert "helion_red::group_max" in body
    assert "helion_red::group_sum" in body


def test_a_kept_axis_pads_to_a_power_of_two() -> None:
    # 12 heads at unit stride: a 16-wide private block, masked.
    (first, _second) = _seeds(grid_softmax, _args(ys=12))
    assert first == ([1, 16, 1, 1024, 1024, 1024], [1, 1, 1, 256, 256, 256], 8)
    bound = grid_softmax.bind(_args(ys=12))
    seed = heuristic_seeds(MetalGridRowReductionHeuristic, bound)[0]
    body = render_msl(grid_softmax, _args(ys=12), seed)
    assert "helion_red::group_max" in body[body.index("kernel void") :]


def test_row_contiguous_operands_get_one_row_per_program() -> None:
    assert _seeds(grid_softmax, _args(transposed=False)) == [
        ([1, 1, 1, 1024, 1024, 1024], [1, 1, 1, 256, 256, 256], 8),
        ([1, 1, 1, 1024, 1024, 1024], [1, 1, 1, 512, 512, 512], 16),
    ]


def test_a_reduced_kept_axis_stays_across_programs() -> None:
    # A reduction over ys would see one program's part of it: no private
    # lanes, one row per program.
    assert [seed[0] for seed in _seeds(grid_softmax_y_centered, _args())] == [
        [1, 1, 1, 1024, 1024],
        [1, 1, 1, 1024, 1024],
    ]


def test_other_grids_decline() -> None:
    # One pass re-reads nothing; copies reduce nothing; 2 x 4 programs cannot
    # occupy the GPU; a one-axis row grid is the row heuristic's.
    x = torch.empty(2, 8, 64, 1024, dtype=torch.bfloat16)
    assert not _seeds(grid_row_sum, (x, torch.empty(2, 8, 64)))
    assert not _seeds(grid_copies, (x, torch.empty_like(x), torch.empty_like(x)))
    assert not _seeds(grid_softmax, _args(zs=2, xs=4))
    x2 = torch.empty(1024, 1024, dtype=torch.bfloat16)
    assert not _seeds(row_softmax, (x2, torch.empty_like(x2)))
