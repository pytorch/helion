"""CPU checks of a rank-1 column-vector auxiliary operand in the tcgen05
epilogue: ``bias[tile_m][:, None]`` (or ``.unsqueeze(-1)``, or the vector
converted to fp32 first) over a rank-1 tensor, the bias of the swap-AB
linear ``w[tile_n, tile_k] @ x[tile_m, tile_k].T`` whose output rows are
the weight's rows. And of the row of a (1, N) tensor, ``bias[0, tile_n]``."""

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


def test_column_vectors_that_do_not_cover_the_rows_are_not_admitted():
    # A vector shorter than the rows (the tile check alone would read past
    # its end) and a strided one keep the refusal they had before.
    with gb300_target(), forbid_cuda_work():
        for bias in (
            torch.empty(256, dtype=torch.bfloat16),
            torch.empty(1024, dtype=torch.bfloat16)[::2],
        ):
            bound = linear_t._bind_isolated(_args(bias))
            assert not bound.config_spec.tcgen05.search_enabled
            with pytest.raises(helion.exc.InvalidConfig, match="tcgen05-enabled"):
                bound.to_code(_config(256, 2))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def first_row(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, spelling: hl.constexpr
) -> torch.Tensor:
    out = torch.empty([x.size(0), w.size(1)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile(out.size()):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        if spelling == "index":
            acc = acc + b[0, tile_n][None, :]
        elif spelling == "unsqueeze":
            acc = acc + b[0, tile_n].unsqueeze(0)
        elif spelling == "reshape":
            acc = acc + b[0, tile_n].reshape([1, tile_n])
        elif spelling == "last":
            acc = acc + b[-1, tile_n]
        elif spelling == "column":
            acc = acc + 0.5 * b[0, tile_n][:, None]
        else:
            acc = acc + b[0, tile_n]
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@pytest.mark.parametrize("spelling", ["row", "index", "unsqueeze", "reshape", "last"])
def test_the_only_row_of_a_matrix_is_a_row_vector(spelling: str) -> None:
    # As b[:, tile_n] of the same (1, N) tensor. The epilogue knew only that way to
    # read it, and the kernel ran a scalar loop: dot_acc = dot_acc + dot_product_0
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = first_row._bind_isolated((x, x, x[:1], spelling))
        code = bound.to_code(bound.config_spec.default_config())
    assert "cute.nvgpu.tcgen05" in code
    assert re.search(r"tcgen05_aux_view2d_0 = .*\(1024, 1024\), stride=\(0, 1\)", code)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def whole_tiles(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    column: hl.constexpr,
) -> None:
    for tile_m, tile_n in hl.tile(out.size()):
        if tile_m.begin + 256 <= x.size(0):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(x.size(1)):
                acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
            if column:
                out[tile_m, tile_n] = (acc + b[0, tile_m][:, None]).to(x.dtype)
            else:
                out[tile_m, tile_n] = (acc + b[0, tile_n]).to(x.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def other_tiles(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    for tile_m, tile_n in hl.tile(out.size()):
        if tile_m.begin + 256 > x.size(0):
            pass
        else:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(x.size(1)):
                acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
            out[tile_m, tile_n] = (acc + b[0, tile_n]).to(x.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def beside_whole_tiles(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    whole: torch.Tensor,
) -> None:
    m, n = out.size()
    bm, bn = hl.register_block_size(m), hl.register_block_size(n)
    bk = hl.register_block_size(x.size(1))
    for tile_m, tile_n in hl.tile([m, n], block_size=[bm, bn]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1), block_size=bk):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
        if tile_m.begin + 256 <= m:
            other = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_r in hl.tile(x.size(1), block_size=bk):
                other = torch.addmm(other, x[tile_m, tile_r], w[tile_r, tile_n])
            whole[tile_m, tile_n] = (other + b[0, tile_n]).to(x.dtype)


def test_a_product_under_an_if_keeps_its_scalar_loop() -> None:
    # A persistent CTA enters no ``if``, and its tile is the default of a product with a
    # row vector (KNOWN_GAPS.md, cute-persistent-tcgen05-contraction-under-an-if):
    #     BackendUnsupported: a persistent tcgen05 kernel runs a product whose K loop
    #     is a statement of its tile loop
    # Kernels that read b[0, tile_n] on either side of an ``if`` have to go on compiling.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        for bound in (
            whole_tiles._bind_isolated((x, x, x[:1], x.clone(), False)),
            other_tiles._bind_isolated((x, x, x[:1], x.clone())),
            # Nor does a product beside it, in the same launch.
            beside_whole_tiles._bind_isolated((x, x, x[:1], x.clone(), x.clone())),
        ):
            code = bound.to_code(bound.config_spec.default_config())
            assert not bound.config_spec.tcgen05.search_enabled
            assert "cute.nvgpu.tcgen05" not in code
        # b[0, tile_m][:, None] was a vector before, with one value for each row. The
        # flat tiles of its product compile there.
        bound = whole_tiles._bind_isolated((x, x, x[:1], x.clone(), True))
        code = bound.to_code(helion.Config(block_sizes=[128, 128, 64], pid_type="flat"))
        assert "cute.nvgpu.tcgen05" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def tall_tiles(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    rows = hl.register_block_size(out.size(0))
    for tile_m, tile_n in hl.tile(out.size(), block_size=[rows, None]):
        if rows >= 8:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(x.size(1)):
                acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
            out[tile_m, tile_n] = (acc + b[0, tile_n]).to(x.dtype)


def test_a_product_under_an_if_of_the_config_runs_on_the_tensor_cores() -> None:
    # The block size decides this ``if``, so each config has only one of its sides:
    #     ge = _BLOCK_SIZE_0 >= 8
    # The product under it is a statement of the tile loop.
    x = torch.empty(1000, 256, dtype=torch.bfloat16)
    w = torch.empty(256, 300, dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = tall_tiles._bind_isolated((x, w, w[:1], x.new_empty(1000, 300)))
        code = bound.to_code(bound.config_spec.default_config())
    assert "cute.nvgpu.tcgen05" in code


def test_the_only_row_of_a_matrix_can_be_a_column() -> None:
    # Of a square output b[0, tile_n][:, None] is a column for each of its rows, and the
    # tiles of one size for M and N add it. Read as a row it would add up other elements.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = first_row._bind_isolated((x, x, x[:1], "column"))
        code = bound.to_code(bound.config_spec.default_config())
    assert "tcgen05_aux_view2d_0" not in code


def test_a_row_of_more_rows_is_no_row_vector() -> None:
    # The view of the bias has a stride of 0 along M, which only a tensor of one row
    # has in every spelling. The product runs without tensor cores.
    x = torch.empty(1024, 1024, dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = first_row._bind_isolated((x, x, x[:2], "row"))
        code = bound.to_code(bound.config_spec.default_config())
    assert not bound.config_spec.tcgen05.search_enabled
    assert "cute.nvgpu.tcgen05" not in code
