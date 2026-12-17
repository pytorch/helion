"""SM10x GPU numerical tests for LdMatrix epi_tma, batched rowvec SMEM staging, and batched aux CLC."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
        reason="tcgen05 requires an sm_100 GPU",
    ),
]


@helion.kernel(backend="cute", static_shapes=True)
def _scores_mask(
    q: torch.Tensor, kt: torch.Tensor, mask: torch.Tensor, sc: float
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        out[tile_l, tile_m, tile_n] = (
            acc * sc + mask[tile_m, tile_n].to(torch.float32)[None, :, :]
        ).to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bmm_res(a: torch.Tensor, b: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    batch, m, k = a.size()
    n = b.size(2)
    out = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_l, tile_m, tile_k], b[tile_l, tile_k, tile_n]
            )
        out[tile_l, tile_m, tile_n] = (
            acc + r[tile_l, tile_m, tile_n].to(torch.float32)
        ).to(a.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _batched_rowvec_r3(
    q: torch.Tensor, kt: torch.Tensor, alibi: torch.Tensor
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        bias = alibi[tile_l, 0, tile_n].to(torch.float32)[:, None, :]
        out[tile_l, tile_m, tile_n] = (acc + bias).to(q.dtype)
    return out


def test_batched_epi_tma_clc_ldmatrix_numerics() -> None:
    torch.manual_seed(0)
    # Multi-wave batched grid (33 x 2 x 2 = 132 pairs) so CLC seeds emit.
    q = torch.randn((33, 512, 64), device=DEVICE, dtype=torch.bfloat16) * 0.25
    kt = (
        torch.randn((33, 512, 64), device=DEVICE, dtype=torch.bfloat16).transpose(1, 2)
        * 0.25
    )
    mask = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * 0.5
    bound = _scores_mask._bind_isolated((q, kt, mask, 0.125))
    clc_seed = next(
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_persistence_model") == "clc_persistent"
        and s.config.get("tcgen05_aux_load_mode") == "epi_tma"
    )
    fn = bound.compile_config(clc_seed, allow_print=False)
    got = fn(q, kt, mask, 0.125)
    ref = (torch.bmm(q, kt).float() * 0.125 + mask.float()[None, :, :]).to(q.dtype)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=2e-2)
    # CUDA-graph repeatability check verifying the epi_tma fence/release order
    # leaves no inter-subtile SMEM race across back-to-back launches.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = fn(q, kt, mask, 0.125)
    for _ in range(10):
        captured.fill_(float("nan"))
        graph.replay()
        assert torch.equal(captured, got)

    r3 = torch.randn((33, 512, 512), device=DEVICE, dtype=torch.bfloat16) * 0.5
    bound_r = _bmm_res._bind_isolated((q, kt, r3))
    clc_r = next(
        s
        for s in bound_r.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_persistence_model") == "clc_persistent"
        and s.config.get("tcgen05_aux_load_mode") == "epi_tma"
    )
    got_r = bound_r.compile_config(clc_r, allow_print=False)(q, kt, r3)
    ref_r = (torch.bmm(q, kt).float() + r3.float()).to(q.dtype)
    torch.testing.assert_close(got_r, ref_r, rtol=1e-2, atol=2e-2)

    # Short-K batched CLC producer-warp tma (c_input_warps=1, aux_stages=4) + LdMatrix.
    tma4_seed = next(
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_persistence_model") == "clc_persistent"
        and s.config.get("tcgen05_aux_load_mode") == "tma"
        and s.config.get("tcgen05_aux_stages") == 4
    )
    got_tma4 = bound.compile_config(tma4_seed, allow_print=False)(q, kt, mask, 0.125)
    torch.testing.assert_close(got_tma4, ref, rtol=1e-2, atol=2e-2)


def test_batched_rowvec_smem_stage_clc_numerics() -> None:
    torch.manual_seed(1)
    q = torch.randn((33, 512, 128), device=DEVICE, dtype=torch.bfloat16) * 0.2
    kt = (
        torch.randn((33, 512, 128), device=DEVICE, dtype=torch.bfloat16).transpose(1, 2)
        * 0.2
    )
    alibi = torch.randn((33, 1, 512), device=DEVICE, dtype=torch.bfloat16) * 0.5
    bound3 = _batched_rowvec_r3._bind_isolated((q, kt, alibi))
    clc3 = next(
        s
        for s in bound3.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_persistence_model") == "clc_persistent"
    )
    got3 = bound3.compile_config(clc3, allow_print=False)(q, kt, alibi)
    ref3 = (torch.bmm(q, kt).float() + alibi.float()).to(q.dtype)
    torch.testing.assert_close(got3, ref3, rtol=1e-2, atol=2e-2)

    alibi_f32 = torch.randn((33, 1, 512), device=DEVICE, dtype=torch.float32) * 0.5
    bound2 = _batched_rowvec_r3._bind_isolated((q, kt, alibi_f32))
    clc2 = next(
        s
        for s in bound2.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_persistence_model") == "clc_persistent"
    )
    got2 = bound2.compile_config(clc2, allow_print=False)(q, kt, alibi_f32)
    ref2 = (torch.bmm(q, kt).float() + alibi_f32).to(q.dtype)
    torch.testing.assert_close(got2, ref2, rtol=1e-2, atol=2e-2)
