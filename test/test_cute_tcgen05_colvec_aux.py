"""CPU checks of a rank-1 column-vector auxiliary operand in the tcgen05
epilogue: ``bias[tile_m][:, None]`` (or ``.unsqueeze(-1)``, or the vector
converted to fp32 first) over a rank-1 tensor, the bias of the swap-AB
linear ``w[tile_n, tile_k] @ x[tile_m, tile_k].T`` whose output rows are
the weight's rows."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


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
def linear_t_unsqueezed(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    yt = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w[tile_n, tile_k], x[tile_m, tile_k].T)
        yt[tile_n, tile_m] = (acc + b[tile_n].unsqueeze(-1)).to(x.dtype)
    return yt


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def linear_t_bias_first(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    yt = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w[tile_n, tile_k], x[tile_m, tile_k].T)
        # the bias on the left, as an addmm epilogue adds it
        yt[tile_n, tile_m] = (b[tile_n][:, None] + acc).to(x.dtype)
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
        # the vector converted to fp32 before the broadcast, as
        # helion.inductor's transposed segments spell their bias
        yt[tile_n, tile_m] = (acc + b[tile_n].to(torch.float32)[:, None]).to(x.dtype)
    return yt


def _config(bm: int, cluster_m: int) -> helion.Config:
    return helion.Config(
        block_sizes=[bm, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=cluster_m,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=1,
        tcgen05_c_stages=2,
        l2_groupings=[1],
    )


def _args(bias: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(256, 512, dtype=torch.bfloat16),
        torch.empty(512, 512, dtype=torch.bfloat16),
        bias,
    )


@pytest.mark.parametrize(
    "kernel",
    [linear_t, linear_t_unsqueezed, linear_t_bias_first, linear_t_cast_first],
)
@pytest.mark.parametrize("bm,cluster_m", [(256, 2), (128, 1)])
def test_rank1_column_vector_takes_the_colvec_epilogue(kernel, bm, cluster_m):
    # The vector's element m serves row m of every column: a stride-(1, 0)
    # view over the rank-1 tensor, read as one scalar per row as the
    # host-expanded bias.unsqueeze(1).expand(m, n) is.
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(_args(torch.empty(512, dtype=torch.bfloat16)))
        code = bound.to_code(_config(bm, cluster_m))
    assert "tcgen05_acc_pipeline" in code
    assert (
        "tcgen05_aux_view2d_0 = cute.make_tensor(b.iterator, "
        "cute.make_layout((512, 256), stride=(1, 0)))"
    ) in code
    if kernel is linear_t_cast_first:
        # the conversion is the leaf's template, applied to the loaded scalar
        assert re.search(r"= \(?tcgen05_aux_loaded_0\)?\.to\(cutlass\.Float32\)", code)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def linear_t_cast_bias_first(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    yt = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w[tile_n, tile_k], x[tile_m, tile_k].T)
        yt[tile_n, tile_m] = (b[tile_n].to(torch.float32)[:, None] + acc).to(x.dtype)
    return yt


def test_converted_column_vector_reads_its_conversion_with_the_bias_first():
    # The fp32 conversion under the broadcast is the leaf's template: the
    # loaded bf16 scalar is converted in the epilogue, the vector's own
    # stride-(1, 0) view unchanged, with the bias on the left of the add
    # (the carrier walk skips the converted column).
    with gb300_target(), forbid_cuda_work():
        bound = linear_t_cast_bias_first._bind_isolated(
            _args(torch.empty(512, dtype=torch.bfloat16))
        )
        code = bound.to_code(_config(256, 2))
    assert (
        "tcgen05_aux_view2d_0 = cute.make_tensor(b.iterator, "
        "cute.make_layout((512, 256), stride=(1, 0)))"
    ) in code
    assert re.search(r"= \(?tcgen05_aux_loaded_0\)?\.to\(cutlass\.Float32\)", code)


@pytest.mark.usefixtures("products_stay")
def test_column_vectors_that_do_not_cover_the_rows_are_not_admitted():
    # A vector shorter than the rows (the tile check alone would read past
    # its end) and a strided one keep the refusal they had before.
    with gb300_target(), forbid_cuda_work():
        for bias in (
            torch.empty(256, dtype=torch.bfloat16),
            torch.empty(1024, dtype=torch.bfloat16)[::2],
        ):
            bound = linear_t._bind_isolated(_args(bias))
            with pytest.raises(
                helion.exc.BackendUnsupported, match="non-whitelisted fused epilogues"
            ):
                bound.to_code(_config(256, 2))
