"""GPU checks of a rank-1 column-vector bias in the tcgen05 epilogue: the
swap-AB linear ``w[tile_n, tile_k] @ x[tile_m, tile_k].T + b[tile_n][:, None]``
(and with the vector converted to fp32 before the broadcast) against torch,
on a CTA pair, one CTA and output edges. And the bias ``b[0, tile_n]`` that is the
only row of a matrix, or the first of three, which runs without tcgen05."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
import helion.language as hl

pytestmark = [pytest.mark.cuda, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def linear_t(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    yt = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w[tile_n, tile_k], x[tile_m, tile_k].T)
        yt[tile_n, tile_m] = (acc + b[tile_n][:, None]).to(x.dtype)
    return yt


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def linear_t_cast_first(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    yt = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w[tile_n, tile_k], x[tile_m, tile_k].T)
        yt[tile_n, tile_m] = (acc + b[tile_n].to(torch.float32)[:, None]).to(x.dtype)
    return yt


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize("cast_first", [False, True])
@pytest.mark.parametrize(
    "rows,tokens,bm,cluster_m",
    [
        (512, 256, 256, 2),  # the pair
        (512, 256, 128, 1),
        (488, 1000, 256, 2),  # output edges along both axes, on the pair
    ],
)
def test_column_vector_bias_matches_torch(rows, tokens, bm, cluster_m, cast_first):
    g = torch.Generator(device=DEVICE).manual_seed(0)
    x = torch.randn(tokens, 512, device=DEVICE, dtype=torch.bfloat16, generator=g)
    w = torch.randn(rows, 512, device=DEVICE, dtype=torch.bfloat16, generator=g)
    w /= 512**0.5
    b = torch.randn(rows, device=DEVICE, dtype=torch.bfloat16, generator=g)
    config = helion.Config(
        block_sizes=[bm, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=cluster_m,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=1,
        tcgen05_c_stages=2,
        l2_groupings=[1],
    )
    expected = w.float() @ x.float().t() + b.float()[:, None]
    bound = (linear_t_cast_first if cast_first else linear_t).bind((x, w, b))
    assert "stride=(1, 0)" in bound.to_code(config)
    yt = bound.compile_config(config)(x, w, b)
    torch.testing.assert_close(yt.float(), expected, atol=3e-2, rtol=3e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def first_row(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), w.size(1)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile(out.size()):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = torch.relu(acc + b[0, tile_n][None, :]).to(x.dtype)
    return out


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize("columns", [512, 1000])
@pytest.mark.parametrize("rows", [1, 3])
def test_the_first_row_of_a_matrix_matches_torch(rows: int, columns: int) -> None:
    g = torch.Generator(device=DEVICE).manual_seed(0)
    x, w, b = (
        torch.randint(-2, 3, size, device=DEVICE, generator=g).to(torch.bfloat16)
        for size in ((300, 256), (256, columns), (rows, columns))
    )
    bound = first_row.bind((x, w, b))
    code = bound.to_code(bound.config_spec.default_config())
    # (the epilogue has no offset for a row of more than one)
    assert ("cute.nvgpu.tcgen05" in code) == (rows == 1)
    out = first_row(x, w, b)
    expected = torch.relu(x.float() @ w.float() + b[0].float()).to(x.dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
