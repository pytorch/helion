"""Native accuracy and exceptional-value checks for deferred Metal sums."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["metal"]),
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS"),
]


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _sum_over_tiles(x: torch.Tensor) -> torch.Tensor:
    m, rdim = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_x in hl.tile(m):
        acc = hl.zeros([tile_x], dtype=torch.float32)
        for tile_r in hl.tile(rdim):
            acc = acc + x[tile_x, tile_r].float().sum(-1)
        out[tile_x] = acc
    return out


@pytest.mark.parametrize(
    "dtype, transposed, width",
    [
        (torch.float32, False, 32),
        (torch.bfloat16, True, 32),
        (torch.float16, False, 32),
        (torch.float32, False, 128),  # Cross-SIMD pair scratch.
    ],
)
def test_deferred_float_sum_keeps_small_terms_and_nonfinite_values(
    dtype: torch.dtype, transposed: bool, width: int
) -> None:
    # The first and last tiles cancel along r. Between them, each small
    # term would round away in one lane's uncompensated FP32 carry.
    rdim = 64 * width + 1
    x = torch.zeros((6, rdim), dtype=dtype)
    x[0, 0], x[0, 1] = 32768, -32768
    x[0, width:-1:width] = 2**-10
    x[0, -width - 1], x[0, -width] = -32768, 32768
    x[0, -1] = 2**-10
    x[1, 0], x[1, -1] = float("inf"), 1
    x[2, 0], x[2, -width - 1] = float("inf"), -float("inf")
    x[3, 0], x[3, -1] = -float("inf"), -1
    x[4, 1], x[4, -1] = -0.0, -0.0  # Zero identity sanity check.
    # The high carries cancel across threads. Rounding each thread's low
    # carry into its high carry before the collective returns four units.
    x[5, 0], x[5, 1] = 32768, -32768
    x[5, width : 3 * width + 1 : width] = 2**-10
    x[5, width + 1 : 2 * width + 2 : width] = -(2**-10)
    expected = x.double().sum(-1).float()
    assert expected[0].item() == 63 * 2**-10
    assert expected[5].item() == 2**-10
    if transposed:
        x = x.T.contiguous().T
    mps = x.to("mps")
    assert mps.is_contiguous() is not transposed
    config = helion.Config(
        block_sizes=[1, width], num_threads=[1, width], num_warps=width // 32
    )
    got = _sum_over_tiles.bind((mps,)).compile_config(config)(mps).cpu()
    torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)
    assert got[4].signbit().item() == expected[4].signbit().item()


def test_deferred_sum_keeps_rounding_error_between_simd_groups() -> None:
    width = 128
    x = torch.zeros((1, 3 * width), dtype=torch.float32)
    x[0, 0] = 2**25
    x[0, width] = x[0, 2 * width] = -1
    x[0, 32] = 2
    x[0, 64] = -(2**25)
    # A high-only group sum can lose the +2 between the large opposed terms.
    assert x.double().sum().item() == 0
    mps = x.to("mps")
    config = helion.Config(block_sizes=[1, width], num_threads=[1, width], num_warps=4)
    got = _sum_over_tiles.bind((mps,)).compile_config(config)(mps).cpu()
    torch.testing.assert_close(got, x.double().sum(-1).float(), atol=0, rtol=0)


def test_pair_guard_reuses_scalar_for_cross_simd_finite_overflow() -> None:
    width = 128
    x = torch.zeros((1, 2 * width), dtype=torch.float32)
    largest = torch.finfo(torch.float32).max
    x[0, 0], x[0, width] = largest, 2.0**102
    x[0, 32], x[0, 64] = 2.0**102, -largest
    # Match the legacy high-only fold's finite result, not the FP64 sum:
    # group 0 + group 1 falls below the scalar overflow threshold, whereas
    # including group 0's residual pushes the unguarded pair over it.
    assert x.double().sum().item() == 2**103
    mps = x.to("mps")
    config = helion.Config(block_sizes=[1, width], num_threads=[1, width], num_warps=4)
    got = _sum_over_tiles.bind((mps,)).compile_config(config)(mps).cpu()
    torch.testing.assert_close(got, torch.zeros(1), atol=0, rtol=0)


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _sum_partial_columns(x: torch.Tensor) -> torch.Tensor:
    r, columns = x.shape
    out = torch.empty((columns,), dtype=torch.float32, device=x.device)
    for col in hl.tile(columns):
        acc = hl.zeros([col], dtype=torch.float32)
        for row in hl.tile(r):
            acc = acc + x[row, col].sum(0)
        out[col] = acc
    return out


def test_deferred_fp32_final_fold_compensates_inside_each_tile() -> None:
    x = torch.zeros((131, 8), dtype=torch.float32)
    x[0, 0], x[1, 0], x[2, 0], x[3, 0] = 2**25, 1, 1, -(2**25)
    x[0, 1], x[130, 1] = float("inf"), 1
    x[0, 2], x[130, 2] = float("inf"), -float("inf")
    x[0, 3], x[130, 3] = -float("inf"), -1
    x[130, 4] = float("nan")
    # A later tile may cancel before adding to the existing high. Flattening
    # the lane's private fold would instead add max + max, producing +Inf.
    max_float = torch.finfo(torch.float32).max
    x[0, 5], x[64, 5], x[65, 5] = max_float, max_float, -max_float
    expected = x.double().sum(0).float()
    assert expected[0].item() == 2
    assert expected[5].item() == max_float
    mps = x.to("mps")
    config = helion.Config(block_sizes=[8, 64], num_threads=[8, 16], num_warps=4)
    got = _sum_partial_columns.bind((mps,)).compile_config(config)(mps).cpu()
    torch.testing.assert_close(got, expected, atol=0, rtol=0, equal_nan=True)


def test_pair_risk_in_another_simd_group_preserves_finite_correction() -> None:
    # One 64-thread logical reduction per column, both in a single workgroup.
    x = torch.zeros((259, 2), dtype=torch.float32)
    x[0, 0], x[1, 0], x[128, 0], x[129, 0] = 2**25, 1, 1, -(2**25)
    x[0, 1], x[258, 1] = float("inf"), -float("inf")
    expected = x.double().sum(0).float()
    assert expected[0].item() == 2
    mps = x.to("mps")
    config = helion.Config(block_sizes=[2, 128], num_threads=[2, 64], num_warps=4)
    got = _sum_partial_columns.bind((mps,)).compile_config(config)(mps).cpu()
    torch.testing.assert_close(got, expected, atol=0, rtol=0, equal_nan=True)
