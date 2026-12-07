"""A rank-1 column-vector bias (``b[tile_n][:, None]``, the swap-AB linear's
bias) in the GEMM launches of independent roots: the region admission takes
its broadcast view as the epilogue chain's colvec leaf
(``materialized_mma._plain_gemm_region_loops``), and the per-root pipeline
facts price it as the read in place it is (``analyze_pipeline_smem_facts``),
so the transposed sibling projections of decode (``y_i^T = W_i x^T + b_i``)
run the persistent region and merged launches instead of the SIMT fallback."""

from __future__ import annotations

import functools

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import stage_sources
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def qkv_t(
    x: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y0 = torch.empty([w0.size(0), m], dtype=x.dtype, device=x.device)
    y1 = torch.empty([w1.size(0), m], dtype=x.dtype, device=x.device)
    y2 = torch.empty([w2.size(0), m], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([w0.size(0), m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            # [BN, BK] @ [BK, BM] -> [BN, BM]
            acc = torch.addmm(acc, w0[tile_n, tile_k], x[tile_m, tile_k].T)
        y0[tile_n, tile_m] = (acc + b0[tile_n][:, None]).to(x.dtype)
    for tile_n, tile_m in hl.tile([w1.size(0), m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w1[tile_n, tile_k], x[tile_m, tile_k].T)
        y1[tile_n, tile_m] = (acc + b1[tile_n][:, None]).to(x.dtype)
    for tile_n, tile_m in hl.tile([w2.size(0), m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w2[tile_n, tile_k], x[tile_m, tile_k].T)
        y2[tile_n, tile_m] = (acc + b2[tile_n][:, None]).to(x.dtype)
    return y0, y1, y2


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def qkv_t_cast(
    x: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # ``qkv_t`` with each bias converted to fp32 before its broadcast
    m, k = x.size()
    y0 = torch.empty([w0.size(0), m], dtype=x.dtype, device=x.device)
    y1 = torch.empty([w1.size(0), m], dtype=x.dtype, device=x.device)
    y2 = torch.empty([w2.size(0), m], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([w0.size(0), m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w0[tile_n, tile_k], x[tile_m, tile_k].T)
        y0[tile_n, tile_m] = (acc + b0[tile_n].to(torch.float32)[:, None]).to(x.dtype)
    for tile_n, tile_m in hl.tile([w1.size(0), m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w1[tile_n, tile_k], x[tile_m, tile_k].T)
        y1[tile_n, tile_m] = (acc + b1[tile_n].to(torch.float32)[:, None]).to(x.dtype)
    for tile_n, tile_m in hl.tile([w2.size(0), m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w2[tile_n, tile_k], x[tile_m, tile_k].T)
        y2[tile_n, tile_m] = (acc + b2[tile_n].to(torch.float32)[:, None]).to(x.dtype)
    return y0, y1, y2


_KERNELS = {"plain": qkv_t, "cast": qkv_t_cast}


def _args(
    m: int, k: int, ns: tuple[int, ...], *, device: str | None = None
) -> tuple[torch.Tensor, ...]:
    """x [m, k] and nn.Linear weights [n, k] with their bias rows: random on
    a device, empty (enough to bind) on the CPU."""
    if device is None:
        args = [torch.empty(m, k, dtype=torch.bfloat16)]
        for n in ns:
            args += [
                torch.empty(n, k, dtype=torch.bfloat16),
                torch.empty(n, dtype=torch.bfloat16),
            ]
        return tuple(args)
    args = [torch.randn(m, k, dtype=torch.bfloat16, device=device)]
    for n in ns:
        args += [
            (torch.randn(n, k, device=device) / k**0.5).to(torch.bfloat16),
            (0.5 * torch.randn(n, device=device)).to(torch.bfloat16),
        ]
    return tuple(args)


# Qwen2.5-7B's q/k/v at decode (64 tokens), computed transposed: the
# weights' rows on the MMA's M side, the tokens on N.
_DECODE = (64, 3584, (3584, 512, 512))


@functools.cache
def _bind(
    m: int, k: int, ns: tuple[int, ...], spelling: str = "plain"
) -> helion.runtime.kernel.BoundKernel:
    with gb300_target(), forbid_cuda_work():
        return _KERNELS[spelling]._bind_isolated(_args(m, k, ns))


@pytest.mark.parametrize("spelling", sorted(_KERNELS))
def test_the_roots_with_a_column_bias_are_region_launches(spelling: str) -> None:
    bound = _bind(*_DECODE, spelling)
    state = bound.config_spec._cute_tcgen05_config
    assert state.search_enabled
    assert len(state.materialized_matmul_block_ids) == 3
    assert state.region_merge_search_enabled
    # read in place: no bias row staged through shared memory
    for facts in state.materialized_pipeline_facts:
        assert facts is not None
        assert facts.has_auxiliary_loads
        assert facts.rows == ()


@pytest.mark.parametrize("spelling", sorted(_KERNELS))
def test_the_merged_launch_reads_each_roots_column_bias(spelling: str) -> None:
    bound = _bind(*_DECODE, spelling)
    merged = [
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_merge_roots")
    ]
    assert merged
    with gb300_target(), forbid_cuda_work():
        code = bound.to_code(merged[0])
    # the merged device module
    (source,) = stage_sources(code)
    # each root reads its bias through the colvec epilogue's per-row view:
    # one scalar per output row, broadcast over the tokens
    for name, rows in (("b0", 3584), ("b1", 512), ("b2", 512)):
        assert (
            f"cute.make_tensor({name}.iterator, "
            f"cute.make_layout(({rows}, 64), stride=(1, 0)))"
        ) in source


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("m", "k", "ns", "spelling"),
    [
        # whole tiles
        (64, 512, (512, 256, 128), "plain"),
        # a CNN head's widths and 200 tokens: partial tiles along both
        # axes, and a 16-row root padded to the tile; the bias converted
        # before its broadcast
        (200, 512, (1000, 128, 16), "cast"),
    ],
)
def test_the_region_launches_with_a_column_bias_match_torch(
    m: int, k: int, ns: tuple[int, ...], spelling: str
) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("tcgen05 needs an SM100-family GPU")
    args = _args(m, k, ns, device=DEVICE)
    bound = _KERNELS[spelling].bind(args)
    merged = next(
        dict(seed.config)
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_merge_roots")
    )
    # the merged launch, and every root on its own persistent launch of the
    # same tile
    separate = merged | {"tcgen05_merge_roots": False}
    bound.config_spec.normalize(separate)
    assert "inherit" not in separate["tcgen05_region_pid_types"]
    for config in (merged, separate):
        outs = bound.compile_config(helion.Config(**config))(*args)
        for i, out in enumerate(outs):
            expected = (
                args[1 + 2 * i].float() @ args[0].float().T
                + args[2 + 2 * i].float()[:, None]
            )
            torch.testing.assert_close(
                out, expected.to(torch.bfloat16), atol=2e-2, rtol=2e-2
            )
