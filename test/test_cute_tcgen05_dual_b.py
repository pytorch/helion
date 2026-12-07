"""Dual-accumulator stacked-B tcgen05 tests (``tcgen05/dual_b.py``).

Covers CPU codegen (2x1/2x2 static, CLC, bk=128, 1-CTA decode, split-K),
rejection/decline invariants (shifted stores, oversized destinations, aux
loads, interleaved-only stores, direct store mode, epi_warp_groups > 1,
1-CTA bk=128 layout), and SM10x hardware execution across all five GLU
activations, both weight layouts (``chunk`` and ``inter``), interleaved
pre-activations, and 1-CTA decode + split-K.
"""

from __future__ import annotations

import ast

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(static_shapes=True, autotune_effort="none", fast_math=True)
def _glu_silu(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    out = torch.empty([m, i], dtype=x.dtype, device=x.device)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        a = F.silu(g.to(torch.float32)).to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none", fast_math=True)
def _glu_gelu(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    out = torch.empty([m, i], dtype=x.dtype, device=x.device)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        a = F.gelu(g.to(torch.float32)).to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none", fast_math=True)
def _glu_gelu_tanh(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    out = torch.empty([m, i], dtype=x.dtype, device=x.device)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        a = F.gelu(g.to(torch.float32), approximate="tanh").to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none", fast_math=True)
def _glu_relu(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    out = torch.empty([m, i], dtype=x.dtype, device=x.device)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        a = torch.relu(g).to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none", fast_math=True)
def _glu_sigmoid(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    out = torch.empty([m, i], dtype=x.dtype, device=x.device)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        a = torch.sigmoid(g.to(torch.float32)).to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none", fast_math=True)
def _glu_silu_pre(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    y3: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        y3[tile_m, tile_i, 0] = g
        y3[tile_m, tile_i, 1] = u
        a = F.silu(g.to(torch.float32)).to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _dual_dot_with_reduction(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_i in hl.tile(i):
            acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
            acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
            for tile_k in hl.tile(k):
                xa = x[tile_m, tile_k]
                acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
                acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
            total = total + (acc_g * acc_u).sum(-1)
        out[tile_m] = total
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_shifted_store(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        out[tile_m.index + 64, tile_i] = (acc_g * acc_u).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_with_aux_load(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    out = torch.empty([m, i], dtype=x.dtype, device=x.device)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        res = residual[tile_m, tile_i].to(torch.float32)
        out[tile_m, tile_i] = (acc_g * acc_u + res).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_preact_only(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, y3: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        y3[tile_m, tile_i, 0] = acc_g.to(x.dtype)
        y3[tile_m, tile_i, 1] = acc_u.to(x.dtype)
    return y3


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_oversized_out(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        out[tile_m, tile_i] = (acc_g * acc_u).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_silu_pre_chunk(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    y_chunk: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        y_chunk[tile_m, 0, tile_i] = g
        y_chunk[tile_m, 1, tile_i] = u
        a = F.silu(g.to(torch.float32)).to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_silu_pre_chunk_fp32(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    y_chunk: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        y_chunk[tile_m, 0, tile_i] = acc_g
        y_chunk[tile_m, 1, tile_i] = acc_u
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        a = F.silu(g.to(torch.float32)).to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_silu_reg_m64(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    bm = hl.register_block_size(64, 64)
    out = torch.empty([m, i], dtype=x.dtype, device=x.device)
    for tile_m, tile_i in hl.tile([m, i], block_size=[bm, None]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        a = F.silu(g.to(torch.float32)).to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_silu_reg_k32(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    bk = hl.register_block_size(32, 32)
    out = torch.empty([m, i], dtype=x.dtype, device=x.device)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=bk):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        a = F.silu(g.to(torch.float32)).to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_silu_reg_k256(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    i = wg.size(0)
    bk = hl.register_block_size(256, 256)
    out = torch.empty([m, i], dtype=x.dtype, device=x.device)
    for tile_m, tile_i in hl.tile([m, i]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=bk):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        g = acc_g.to(x.dtype)
        u = acc_u.to(x.dtype)
        a = F.silu(g.to(torch.float32)).to(x.dtype)
        out[tile_m, tile_i] = (a.to(torch.float32) * u.to(torch.float32)).to(x.dtype)
    return out


def _ref_glu(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, act: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = F.linear(x, wg)
    u = F.linear(x, wu)
    if act == "silu":
        a = F.silu(g.float()).to(x.dtype)
    elif act == "gelu":
        a = F.gelu(g.float()).to(x.dtype)
    elif act == "gelu_tanh":
        a = F.gelu(g.float(), approximate="tanh").to(x.dtype)
    elif act == "relu":
        a = torch.relu(g).to(x.dtype)
    elif act == "sigmoid":
        a = torch.sigmoid(g.float()).to(x.dtype)
    else:
        raise ValueError(act)
    return (a.float() * u.float()).to(x.dtype), g, u


@pytest.mark.parametrize("layout", ["chunk", "inter"])
def test_dual_b_2cta_codegen_and_seeds(layout: str) -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        x = torch.empty(4096, 4096, dtype=torch.bfloat16)
        w = torch.empty(2 * 14336, 4096, dtype=torch.bfloat16)
        wg, wu = (w[:14336], w[14336:]) if layout == "chunk" else (w[0::2], w[1::2])
        bound = _glu_silu._bind_isolated((x, wg, wu))
        tcgen05 = bound.config_spec._cute_tcgen05_config
        assert tcgen05.search_enabled
        assert tcgen05.dual_b_count == 2
        assert not tcgen05.dual_b_has_preact
        seeds = bound.config_spec.compiler_seed_configs
        assert seeds
        s0 = seeds[0].config
        assert s0["block_sizes"] == [256, 128, 64]
        assert s0["tcgen05_cluster_m"] == 2
        assert s0["tcgen05_ab_stages"] == 6
        src = bound.to_triton_code(seeds[0])
        assert "CtaGroup.TWO" in src
        assert "tma_atom_b2" in src
        assert "'dual_b': True" in src
        assert "tcgen05_dual_t2r" in src


def test_dual_b_seeded_variants_clc_bk128_and_split_k() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        # Prefill: verify CLC-persistent and bk=128 seeds render cleanly.
        x = torch.empty(4096, 4096, dtype=torch.bfloat16)
        w = torch.empty(2 * 14336, 4096, dtype=torch.bfloat16)
        bound = _glu_silu._bind_isolated((x, w[:14336], w[14336:]))
        seeds = bound.config_spec.compiler_seed_configs
        clc_seed = next(
            s
            for s in seeds
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
        )
        bk128_seed = next(s for s in seeds if s.config["block_sizes"][2] == 128)
        src_clc = bound.to_triton_code(clc_seed)
        assert "clc_response" in src_clc and "tcgen05_dual_t2r" in src_clc
        src_bk128 = bound.to_triton_code(bk128_seed)
        assert "CtaGroup.TWO" in src_bk128 and "tcgen05_dual_t2r" in src_bk128

        # Decode: verify 1-CTA split-K seed renders with source_bn tile count (224).
        xd = torch.empty(16, 4096, dtype=torch.bfloat16)
        bd = _glu_silu._bind_isolated((xd, w[0::2], w[1::2]))
        sk_seed = next(
            s
            for s in bd.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_split_k", 1) > 1
        )
        src_sk = bd.to_triton_code(sk_seed)
        assert "'helion_tcgen05_split_k'" in src_sk
        assert "'tiles': 224" in src_sk
        assert "tcgen05_split_k_last" in src_sk
        assert "tcgen05_dual_t2r" in src_sk
        # 1-CTA dual-B reuses the shared members stacked-B SMEM/TMA plumbing
        # instead of emitting a separate 2-CTA dual_b B-atom block.
        assert "'rhs_member_idxs':" in src_sk
        assert "'dual_b': True" not in src_sk
        assert "tcgen05_member_sB_m0" in src_sk
        assert "tcgen05_member_sB_m1" in src_sk
        # No 1-CTA seed may emit bk=128 (exceeds one 128B swizzle atom).
        for s in bd.config_spec.compiler_seed_configs:
            if s.config.get("tcgen05_cluster_m", 1) == 1:
                assert s.config["block_sizes"][2] <= 64


def test_dual_b_preact_codegen_and_smem_cap() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        x = torch.empty(8192, 1024, dtype=torch.bfloat16)
        w = torch.empty(2 * 2048, 1024, dtype=torch.bfloat16)
        y3 = torch.empty(8192, 2048, 2, dtype=torch.bfloat16)
        out = torch.empty(8192, 2048, dtype=torch.bfloat16)
        bound = _glu_silu_pre._bind_isolated((x, w[0::2], w[1::2], y3, out))
        tcgen05 = bound.config_spec._cute_tcgen05_config
        assert tcgen05.search_enabled
        assert tcgen05.dual_b_count == 2
        assert tcgen05.dual_b_has_preact
        s0 = bound.config_spec.compiler_seed_configs[0]
        assert s0.config["tcgen05_ab_stages"] == 5
        src = bound.to_triton_code(s0)
        assert "tcgen05_tma_pre_atom" in src
        assert "'d_interleaved_pair': True" in src


def test_dual_b_rejects_unsupported_patterns_and_declines_invalid_knobs() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        x = torch.empty(512, 512, dtype=torch.bfloat16)
        w = torch.empty(2 * 512, 512, dtype=torch.bfloat16)
        # Reduction epilogue, shifted store, aux load, preact-only, oversized dest:
        # none may match dual-B.
        assert (
            _dual_dot_with_reduction._bind_isolated(
                (x, w[:512], w[512:])
            ).config_spec._cute_tcgen05_config.dual_b_count
            == 1
        )
        assert (
            _glu_shifted_store._bind_isolated(
                (x, w[:512], w[512:], torch.empty(512, 512, dtype=torch.bfloat16))
            ).config_spec._cute_tcgen05_config.dual_b_count
            == 1
        )
        assert (
            _glu_with_aux_load._bind_isolated(
                (x, w[:512], w[512:], torch.empty(512, 512, dtype=torch.bfloat16))
            ).config_spec._cute_tcgen05_config.dual_b_count
            == 1
        )
        assert (
            _glu_preact_only._bind_isolated(
                (x, w[0::2], w[1::2], torch.empty(512, 512, 2, dtype=torch.bfloat16))
            ).config_spec._cute_tcgen05_config.dual_b_count
            == 1
        )
        assert (
            _glu_oversized_out._bind_isolated(
                (
                    torch.empty(16, 512, dtype=torch.bfloat16),
                    w[:512],
                    w[512:],
                    torch.empty(64, 512, dtype=torch.bfloat16),
                )
            ).config_spec._cute_tcgen05_config.dual_b_count
            == 1
        )

        # Direct store mode, epi_warp_groups > 1, and 1-CTA bk=128 must decline
        # cleanly (falling back or raising InvalidConfig/BackendUnsupported,
        # never an AssertionError).
        bound = _glu_silu._bind_isolated((x, w[:512], w[512:]))
        s0 = bound.config_spec.compiler_seed_configs[0]
        for cfg_decline, b_target in (
            (
                helion.Config(**{**s0.config, "tcgen05_c_store_mode": "direct"}),
                bound,
            ),
            (
                helion.Config(
                    block_sizes=[64, 64, 128],
                    pid_type="flat",
                    tcgen05_cluster_m=1,
                    tcgen05_ab_stages=2,
                    tcgen05_c_stages=2,
                    tcgen05_acc_stages=2,
                ),
                bound,
            ),
            (
                helion.Config(
                    block_sizes=[64, 32, 64],
                    pid_type="flat",
                    tcgen05_cluster_m=1,
                    tcgen05_ab_stages=4,
                    tcgen05_c_stages=2,
                    tcgen05_acc_stages=2,
                ),
                _glu_silu._bind_isolated(
                    (
                        torch.empty(16, 512, dtype=torch.bfloat16),
                        (wt := torch.empty(512, 1024, dtype=torch.bfloat16))[:, :512].T,
                        wt[:, 512:].T,
                    )
                ),
            ),
            (
                helion.Config(
                    block_sizes=[128, 64, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=2,
                    tcgen05_ab_stages=4,
                    tcgen05_c_stages=2,
                    tcgen05_acc_stages=2,
                ),
                bound,
            ),
        ):
            try:
                src_fallback = b_target.to_triton_code(cfg_decline)
                assert "tcgen05_dual_t2r" not in src_fallback
                assert "wg[" in src_fallback and "wu[" in src_fallback
            except (helion.exc.InvalidConfig, helion.exc.BackendUnsupported):
                pass
        with pytest.raises(helion.exc.InvalidConfig):
            bound.to_triton_code(
                helion.Config(
                    **{
                        **s0.config,
                        "tcgen05_ab_stages": 3,
                        "tcgen05_epi_warp_groups": 2,
                    }
                )
            )


@helion.kernel(static_shapes=True)
def _glu_silu_pre_chunk_alias(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    y_chunk: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    i_dim = wg.size(0)
    out = y_chunk.select(1, 0)
    for tile_m, tile_i in hl.tile([m, i_dim]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        y_chunk[tile_m, 0, tile_i] = acc_g.to(y_chunk.dtype)
        y_chunk[tile_m, 1, tile_i] = acc_u.to(y_chunk.dtype)
        out[tile_m, tile_i] = (torch.nn.functional.silu(acc_g) * acc_u).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def _glu_silu_pre_chunk_read_between(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    y_chunk: torch.Tensor,
    snapshot: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    i_dim = wg.size(0)
    for tile_m, tile_i in hl.tile([m, i_dim]):
        acc_g = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_i], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
        y_chunk[tile_m, 0, tile_i] = acc_g.to(y_chunk.dtype)
        y_chunk[tile_m, 1, tile_i] = acc_u.to(y_chunk.dtype)
        snapshot[tile_m, tile_i] = y_chunk[tile_m, 0, tile_i]
        out[tile_m, tile_i] = (torch.nn.functional.silu(acc_g) * acc_u).to(out.dtype)
    return out


def test_dual_b_pair128_and_swizzle_codegen() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        w = torch.empty(2 * 14336, 4096, dtype=torch.bfloat16)
        # Decode M=16: bm=128 CtaGroup.TWO 4-warp sXchg + partial-M OOB skip +
        # 2-CTA/SM ab=4 1-CTA seed.
        b16 = _glu_silu._bind_isolated(
            (torch.empty(16, 4096, dtype=torch.bfloat16), w[:14336], w[14336:])
        )
        seeds16 = b16.config_spec.compiler_seed_configs
        assert seeds16[0].config["block_sizes"] == [128, 64, 128]
        assert seeds16[0].config["tcgen05_cluster_m"] == 2
        assert seeds16[0].config["tcgen05_cta_group"] == "two"
        src16 = b16.to_triton_code(seeds16[0])
        assert "'use_2cta_instrs': True" in src16
        assert "tcgen05_dual_sXchg1" in src16
        assert "cutlass.Int32(16)" in src16
        # Render pair128 CLC and 2x2 seeds as well as ab=12.
        pair128_clc = next(
            s
            for s in seeds16
            if s.config["block_sizes"] == [128, 64, 64]
            and s.config.get("tcgen05_ab_stages") == 12
            and s.config.get("tcgen05_cta_group") == "two"
            and s.config.get("tcgen05_persistence_model") == "clc_persistent"
        )
        src16_clc = b16.to_triton_code(pair128_clc)
        assert "clc_response" in src16_clc and "tcgen05_dual_sXchg1" in src16_clc
        pair128_c2 = next(
            s
            for s in seeds16
            if s.config["block_sizes"] == [128, 64, 128]
            and s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_cta_group") == "two"
        )
        assert "'use_2cta_instrs': True" in b16.to_triton_code(pair128_c2)
        # Pair128 seeds must survive search normalization (seed_flat_config_pairs).
        norm16 = [
            cfg
            for _flat, cfg in ConfigGeneration(b16.config_spec).seed_flat_config_pairs()
        ]
        assert any(
            c.config["block_sizes"] == [128, 64, 128]
            and c.config.get("tcgen05_cluster_m") == 2
            and c.config.get("tcgen05_cta_group") == "two"
            for c in norm16
        )
        assert any(
            s.config["block_sizes"] == [64, 64, 64]
            and s.config.get("tcgen05_cluster_m", 1) == 1
            and s.config.get("tcgen05_ab_stages") == 4
            for s in seeds16
        )
        # Invalid tcgen05_cta_group="two" on cluster_m=1 must be rejected.
        with pytest.raises(helion.exc.InvalidConfig):
            b16.config_spec.normalize(
                helion.Config(
                    block_sizes=[64, 64, 64],
                    pid_type="flat",
                    tcgen05_cluster_m=1,
                    tcgen05_cta_group="two",
                    tcgen05_ab_stages=4,
                    tcgen05_c_stages=2,
                    tcgen05_acc_stages=2,
                )
            )

        # Decode M=1: prefers wide N tiles ([128, 128, 128] / [64, 128, 64])
        # and must not set tma_clipped_edges (baking a size-1 M extent collapses
        # its stride to 0 in CuTe, faulting 2-D TMA on SM100).
        b1 = _glu_silu._bind_isolated(
            (torch.empty(1, 4096, dtype=torch.bfloat16), w[:14336], w[14336:])
        )
        s1_0 = b1.config_spec.compiler_seed_configs[0]
        assert s1_0.config["block_sizes"] == [128, 128, 128]
        assert "'tma_clipped_edges'" not in b1.to_triton_code(s1_0)

        # Large-M prefill (M=16384): seeds and renders CLC with
        # l2_swizzle_size=8 and 2x2 static with resident_clusters cap.
        b16k = _glu_silu._bind_isolated(
            (torch.empty(16384, 4096, dtype=torch.bfloat16), w[:14336], w[14336:])
        )
        seeds16k = b16k.config_spec.compiler_seed_configs
        clc_swz8 = next(
            s
            for s in seeds16k
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
            and s.config.get("tcgen05_l2_swizzle_size") == 8
        )
        assert "clc_response" in b16k.to_triton_code(clc_swz8)
        static_rc = next(
            s
            for s in seeds16k
            if s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_persistent_grid_cap") == "resident_clusters"
        )
        assert "tcgen05_dual_t2r" in b16k.to_triton_code(static_rc)


def test_dual_b_chunk_preact_and_bounds_codegen() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        w = torch.empty(2 * 14336, 4096, dtype=torch.bfloat16)
        # M=192 (128 < M < 256) must not emit pair128 seeds that normalization
        # would rewrite to auto.
        b192 = _glu_silu._bind_isolated(
            (torch.empty(192, 4096, dtype=torch.bfloat16), w[:14336], w[14336:])
        )
        assert not any(
            s.config.get("tcgen05_cta_group") == "two"
            for s in b192.config_spec.compiler_seed_configs
        )
        # Registered M block range [64, 64] must not be widened to 128 at M=64
        # or forced to 128 by search repair at M=128.
        b_reg64 = _glu_silu_reg_m64._bind_isolated(
            (
                torch.empty(64, 512, dtype=torch.bfloat16),
                torch.empty(256, 512, dtype=torch.bfloat16),
                torch.empty(256, 512, dtype=torch.bfloat16),
            )
        )
        assert b_reg64.config_spec._cute_tcgen05_config.dual_b_count == 2
        assert all(
            s.config["block_sizes"][0] <= 64
            for s in b_reg64.config_spec.compiler_seed_configs
        )
        b_reg128 = _glu_silu_reg_m64._bind_isolated(
            (
                torch.empty(128, 512, dtype=torch.bfloat16),
                torch.empty(8192, 512, dtype=torch.bfloat16),
                torch.empty(8192, 512, dtype=torch.bfloat16),
            )
        )
        assert b_reg128.config_spec._cute_tcgen05_config.dual_b_count == 2
        cfg_m64 = helion.Config(
            block_sizes=[64, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
        )
        b_reg128.config_spec.normalize(cfg_m64, _fix_invalid=True)
        assert cfg_m64.config["block_sizes"][0] == 64
        assert cfg_m64.config.get("tcgen05_cluster_m", 1) == 1

        # Registered K block ranges ([32, 32] below 64 and [256, 256] above 128)
        # must not be overwritten by pair128 search repair; bk is registered
        # before hl.tile([m, i]), so block_sizes order is [K, M, N].
        b_reg_k32 = _glu_silu_reg_k32._bind_isolated(
            (torch.empty(16, 4096, dtype=torch.bfloat16), w[:14336], w[14336:])
        )
        assert b_reg_k32.config_spec._cute_tcgen05_config.dual_b_count == 2
        cfg_k32 = helion.Config(
            block_sizes=[32, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
        )
        b_reg_k32.config_spec.normalize(cfg_k32, _fix_invalid=True)
        assert cfg_k32.config["block_sizes"][0] == 32
        assert cfg_k32.config.get("tcgen05_cluster_m", 1) == 1

        b_reg_k256 = _glu_silu_reg_k256._bind_isolated(
            (torch.empty(16, 4096, dtype=torch.bfloat16), w[:14336], w[14336:])
        )
        assert b_reg_k256.config_spec._cute_tcgen05_config.dual_b_count == 2
        cfg_k256 = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
        )
        b_reg_k256.config_spec.normalize(cfg_k256, _fix_invalid=True)
        assert cfg_k256.config["block_sizes"][0] == 256
        assert cfg_k256.config.get("tcgen05_cluster_m", 1) == 1

        # Chunk pre-activation [M, 2, I] store on both bm=256 and bm=128 2-CTA.
        x_ch = torch.empty(512, 512, dtype=torch.bfloat16)
        w_ch = torch.empty(2 * 256, 512, dtype=torch.bfloat16)
        y_ch = torch.empty(512, 512, dtype=torch.bfloat16).view(512, 2, 256)
        o_ch = torch.empty(512, 256, dtype=torch.bfloat16)
        b_ch = _glu_silu_pre_chunk._bind_isolated(
            (x_ch, w_ch[:256], w_ch[256:], y_ch, o_ch)
        )
        assert b_ch.config_spec._cute_tcgen05_config.dual_b_count == 2
        assert b_ch.config_spec._cute_tcgen05_config.dual_b_has_preact
        src_ch = b_ch.to_triton_code(b_ch.config_spec.compiler_seed_configs[0])
        assert "'d_chunk_slot': 0" in src_ch and "'d_chunk_slot': 1" in src_ch
        assert "tcgen05_dual_sPre1" in src_ch

        b_ch16 = _glu_silu_pre_chunk._bind_isolated(
            (
                torch.empty(16, 512, dtype=torch.bfloat16),
                w_ch[:256],
                w_ch[256:],
                torch.empty(16, 512, dtype=torch.bfloat16).view(16, 2, 256),
                torch.empty(16, 256, dtype=torch.bfloat16),
            )
        )
        ch16_s0 = b_ch16.config_spec.compiler_seed_configs[0]
        assert ch16_s0.config["block_sizes"][0] == 128
        assert ch16_s0.config["tcgen05_cta_group"] == "two"
        src_ch16 = b_ch16.to_triton_code(ch16_s0)
        assert "'d_chunk_slot': 0" in src_ch16 and "'d_chunk_slot': 1" in src_ch16
        assert "tcgen05_dual_sXchg1" in src_ch16 and "tcgen05_dual_sPre1" in src_ch16

        # Wider pre-activation dtype (fp32 chunk preact with bf16 output) must
        # size SMEM from the pre-activation dtype, capping ab_stages <= 4.
        y_ch_fp32 = torch.empty(512, 512, dtype=torch.float32).view(512, 2, 256)
        b_ch_fp32 = _glu_silu_pre_chunk_fp32._bind_isolated(
            (x_ch, w_ch[:256], w_ch[256:], y_ch_fp32, o_ch)
        )
        assert b_ch_fp32.config_spec._cute_tcgen05_config.dual_b_preact_dtype_bytes == 4
        assert (
            b_ch_fp32.config_spec.compiler_seed_configs[0].config["tcgen05_ab_stages"]
            <= 4
        )

        # Misaligned chunk slot stride (I=66 -> 132B not 16B-aligned) must decline.
        w_mis = torch.empty(2 * 66, 512, dtype=torch.bfloat16)
        y_mis = torch.empty(256, 132, dtype=torch.bfloat16).view(256, 2, 66)
        o_mis = torch.empty(256, 66, dtype=torch.bfloat16)
        b_mis = _glu_silu_pre_chunk._bind_isolated(
            (
                torch.empty(256, 512, dtype=torch.bfloat16),
                w_mis[:66],
                w_mis[66:],
                y_mis,
                o_mis,
            )
        )
        assert b_mis.config_spec._cute_tcgen05_config.dual_b_count == 1

        # Overlapping destination view (out = y_chunk.select(1, 0)) must decline
        # at compile time; disjoint argument destinations emit
        # helion_mma_dag_alias. A read of y_chunk between the pre-activation and
        # combined stores must also decline so fusion never reorders past it.
        b_ov = _glu_silu_pre_chunk_alias._bind_isolated(
            (x_ch, w_ch[:256], w_ch[256:], y_ch)
        )
        assert b_ov.config_spec._cute_tcgen05_config.dual_b_count == 1
        assert "helion_mma_dag_alias" in src_ch
        b_rb = _glu_silu_pre_chunk_read_between._bind_isolated(
            (
                x_ch,
                w_ch[:256],
                w_ch[256:],
                y_ch,
                torch.empty(512, 256, dtype=torch.bfloat16),
                o_ch,
            )
        )
        assert b_rb.config_spec._cute_tcgen05_config.dual_b_count == 1

        # Unsupported destination dtypes (float64, bool) decline dual-B fusion
        # instead of crashing get_tmem_load_op.
        x_dt = torch.empty(128, 512, dtype=torch.bfloat16)
        w_dt = torch.empty(2 * 128, 512, dtype=torch.bfloat16)
        for dt in (torch.float64, torch.bool):
            b_dt = _glu_oversized_out._bind_isolated(
                (x_dt, w_dt[:128], w_dt[128:], torch.empty(128, 128, dtype=dt))
            )
            assert b_dt.config_spec._cute_tcgen05_config.dual_b_count == 1
            ast.parse(
                b_dt.to_triton_code(
                    helion.Config(block_sizes=[128, 64, 64], pid_type="flat")
                )
            )

        # Persistent and cluster split-K are refused on dual-B (flat 1-CTA only).
        for cn in (1, 2):
            with pytest.raises(helion.exc.InvalidConfig):
                b_ch.to_triton_code(
                    helion.Config(
                        block_sizes=[256, 128, 64],
                        pid_type="persistent_interleaved",
                        tcgen05_cluster_m=2,
                        tcgen05_cluster_n=cn,
                        tcgen05_split_k=2,
                    )
                )

        # Fallback cluster on 2x2 bm=256 dual-B defines both b2 fallback twins.
        b_fb = _glu_silu._bind_isolated(
            (torch.empty(4096, 4096, dtype=torch.bfloat16), w[:14336], w[14336:])
        )
        static_rc = next(
            s
            for s in b_fb.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_persistent_grid_cap") == "resident_clusters"
        )
        src_fb = b_fb.to_triton_code(
            helion.Config(**{**static_rc.config, "tcgen05_fallback_cluster": True})
        )
        ast.parse(src_fb)
        assert "tma_atom_b2_fb" in src_fb and "tma_tensor_b2_fb" in src_fb

        # Configs declined by _tcgen05_dual_b_planned (1-CTA bk=128, stacked
        # bn=512, direct store) keep the lane-based scalar path cleanly.
        b_dec = _glu_silu._bind_isolated(
            (torch.empty(16, 512, dtype=torch.bfloat16), w_ch[:256], w_ch[256:])
        )
        for bad_cfg in (
            helion.Config(
                block_sizes=[64, 64, 128],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_ab_stages=2,
                tcgen05_c_stages=2,
                tcgen05_acc_stages=2,
            ),
            helion.Config(
                block_sizes=[128, 256, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_ab_stages=2,
                tcgen05_c_stages=2,
                tcgen05_acc_stages=2,
            ),
            helion.Config(
                block_sizes=[128, 64, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_ab_stages=2,
                tcgen05_c_stages=2,
                tcgen05_acc_stages=2,
                tcgen05_c_store_mode="direct",
            ),
        ):
            src_bad = b_dec.to_triton_code(bad_cfg)
            ast.parse(src_bad)
            assert "tcgen05_dual_r0" not in src_bad
            assert "MmaF16BF16Op" not in src_bad


@pytest.mark.cuda
def test_dual_b_pair128_and_chunk_preact_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    torch.manual_seed(3)
    w = torch.randn(2 * 256, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    # Exercise bm=128 CtaGroup.TWO 4-warp sXchg + partial-M OOB skip (M=1, 16,
    # 64) and full-M (M=128) across bk=64 and bk=128.
    for m, bk in ((1, 64), (16, 128), (64, 64), (128, 64)):
        x = torch.randn(m, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
        cfg = helion.Config(
            block_sizes=[128, 64, bk],
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_cta_group="two",
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
        k = helion.kernel(_glu_silu.fn, config=cfg, static_shapes=True)
        out = k(x, w[:256], w[256:])
        ref, _, _ = _ref_glu(x, w[:256], w[256:], "silu")
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)

    # Chunk pre-activation [M, 2, I] on both bm=256 and bm=128 CtaGroup.TWO,
    # plus interleaved pre-activation on bm=128 CtaGroup.TWO (4-warp sXchg).
    for m, bm, cta_group in ((512, 256, "auto"), (16, 128, "two")):
        x = torch.randn(m, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
        cfg = helion.Config(
            block_sizes=[bm, 128 if bm == 256 else 64, 64],
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_cta_group=cta_group,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
        y_ch = torch.empty(m, 512, dtype=torch.bfloat16, device=DEVICE)
        out_ch = torch.empty(m, 256, dtype=torch.bfloat16, device=DEVICE)
        kc = helion.kernel(_glu_silu_pre_chunk.fn, config=cfg, static_shapes=True)
        kc(x, w[:256], w[256:], y_ch.view(m, 2, 256), out_ch)
        ref_c, gc, uc = _ref_glu(x, w[:256], w[256:], "silu")
        torch.testing.assert_close(out_ch, ref_c, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(y_ch[:, :256], gc, atol=0.0, rtol=0.0)
        torch.testing.assert_close(y_ch[:, 256:], uc, atol=0.0, rtol=0.0)

    x16 = torch.randn(16, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    cfg128 = helion.Config(
        block_sizes=[128, 64, 64],
        l2_groupings=[1],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_cta_group="two",
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
    )
    y_i = torch.empty(16, 256, 2, dtype=torch.bfloat16, device=DEVICE)
    out_i = torch.empty(16, 256, dtype=torch.bfloat16, device=DEVICE)
    ki = helion.kernel(_glu_silu_pre.fn, config=cfg128, static_shapes=True)
    ki(x16, w[0::2], w[1::2], y_i, out_i)
    ref_i, gi, ui = _ref_glu(x16, w[0::2], w[1::2], "silu")
    torch.testing.assert_close(out_i, ref_i, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(y_i[..., 0], gi, atol=0.0, rtol=0.0)
    torch.testing.assert_close(y_i[..., 1], ui, atol=0.0, rtol=0.0)


@pytest.mark.cuda
def test_dual_b_2cta_activations_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    torch.manual_seed(0)
    x = torch.randn(256, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w = torch.randn(2 * 256, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    cfg_2x1 = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
    )
    for fn, act in (
        (_glu_silu, "silu"),
        (_glu_gelu, "gelu"),
        (_glu_gelu_tanh, "gelu_tanh"),
        (_glu_relu, "relu"),
        (_glu_sigmoid, "sigmoid"),
    ):
        k = helion.kernel(fn.fn, config=cfg_2x1, static_shapes=True, fast_math=True)
        out = k(x, w[:256], w[256:])
        ref, _, _ = _ref_glu(x, w[:256], w[256:], act)
        torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.cuda
def test_dual_b_2cta_inter_2x2_and_preact_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    torch.manual_seed(1)
    x = torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w = torch.randn(2 * 512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    cfg_2x2 = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
    )
    y3 = torch.empty(512, 512, 2, dtype=torch.bfloat16, device=DEVICE)
    out = torch.empty(512, 512, dtype=torch.bfloat16, device=DEVICE)
    kp = helion.kernel(
        _glu_silu_pre.fn, config=cfg_2x2, static_shapes=True, fast_math=True
    )
    kp(x, w[0::2], w[1::2], y3, out)
    ref, g, u = _ref_glu(x, w[0::2], w[1::2], "silu")
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(y3[..., 0], g, atol=0.0, rtol=0.0)
    torch.testing.assert_close(y3[..., 1], u, atol=0.0, rtol=0.0)


@pytest.mark.cuda
def test_dual_b_1cta_decode_and_split_k_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    torch.manual_seed(2)
    w = torch.randn(2 * 256, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    cfg_1cta = helion.Config(
        block_sizes=[64, 64, 64],
        pid_type="flat",
        tcgen05_cluster_m=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
    )
    cfg_split_k = helion.Config(
        block_sizes=[64, 64, 64],
        pid_type="flat",
        tcgen05_cluster_m=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_split_k=2,
    )
    xd16 = torch.randn(16, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref16, _, _ = _ref_glu(xd16, w[0::2], w[1::2], "silu")
    for cfg in (cfg_1cta, cfg_split_k):
        k1 = helion.kernel(_glu_silu.fn, config=cfg, static_shapes=True, fast_math=True)
        out16 = k1(xd16, w[0::2], w[1::2])
        torch.testing.assert_close(out16, ref16, atol=1e-2, rtol=1e-2)

    xd64 = torch.randn(64, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    y3_64 = torch.empty(64, 256, 2, dtype=torch.bfloat16, device=DEVICE)
    out64 = torch.empty(64, 256, dtype=torch.bfloat16, device=DEVICE)
    k1p = helion.kernel(
        _glu_silu_pre.fn, config=cfg_1cta, static_shapes=True, fast_math=True
    )
    k1p(xd64, w[0::2], w[1::2], y3_64, out64)
    ref64, g64, u64 = _ref_glu(xd64, w[0::2], w[1::2], "silu")
    torch.testing.assert_close(out64, ref64, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(y3_64[..., 0], g64, atol=0.0, rtol=0.0)
    torch.testing.assert_close(y3_64[..., 1], u64, atol=0.0, rtol=0.0)

    # Declined 1-CTA bk=128 and N-major bn=32 configs must stay on the
    # lane-based fallback and compute exact results (not lane-free
    # 1-K-element-per-step).
    cfg_declined = helion.Config(
        block_sizes=[64, 64, 128],
        pid_type="flat",
        tcgen05_cluster_m=1,
        tcgen05_ab_stages=2,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
    )
    kd = helion.kernel(_glu_silu.fn, config=cfg_declined, static_shapes=True)
    out_declined = kd(xd16, w[0::2], w[1::2])
    torch.testing.assert_close(out_declined, ref16, atol=1e-2, rtol=1e-2)

    wg_nm = (torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2).T
    wu_nm = (torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2).T
    cfg_nm_bn32 = helion.Config(
        block_sizes=[64, 32, 64],
        pid_type="flat",
        tcgen05_cluster_m=1,
        tcgen05_ab_stages=2,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
    )
    kd_nm = helion.kernel(_glu_silu.fn, config=cfg_nm_bn32, static_shapes=True)
    out_nm = kd_nm(xd64, wg_nm, wu_nm)
    ref_nm, _, _ = _ref_glu(xd64, wg_nm, wu_nm, "silu")
    torch.testing.assert_close(out_nm, ref_nm, atol=1e-2, rtol=1e-2)

    # Runtime aliasing between pre-activation and combined output is refused by
    # helion_mma_dag_alias rather than racing unordered TMA stores.
    with pytest.raises(helion.exc.BackendUnsupported):
        k1p(
            xd64,
            w[0::2],
            w[1::2],
            y3_64,
            y3_64.view(-1)[: 64 * 256].view(64, 256),
        )


@pytest.mark.cpu_only
def test_dual_b_declines_bf16_carry_c4_and_overlapping_chunk_slots() -> None:
    """Dual-B declines low-precision accumulator carries, repairs/refuses
    tcgen05_c_stages=4, and rejects overlapping chunk pre-activation slots
    at both bind time and launch."""
    from helion.runtime.cute.arg_signature import launch_layout_facts
    from helion.runtime.cute.plan_facts import Tcgen05StaticTensorMap

    @helion.kernel(backend="cute", static_shapes=True)
    def _glu_bf16_carry(
        x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        i_dim = wg.size(0)
        out = torch.empty([m, i_dim], dtype=x.dtype, device=x.device)
        for tile_m, tile_i in hl.tile([m, i_dim]):
            acc_g = hl.zeros([tile_m, tile_i], dtype=torch.bfloat16)
            acc_u = hl.zeros([tile_m, tile_i], dtype=torch.bfloat16)
            for tile_k in hl.tile(k):
                xa = x[tile_m, tile_k]
                acc_g = torch.addmm(acc_g, xa, wg[tile_i, tile_k].T)
                acc_u = torch.addmm(acc_u, xa, wu[tile_i, tile_k].T)
            out[tile_m, tile_i] = (
                torch.nn.functional.silu(acc_g.to(torch.float32))
                * acc_u.to(torch.float32)
            ).to(x.dtype)
        return out

    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 512), dtype=torch.bfloat16)
        wg = torch.empty((256, 512), dtype=torch.bfloat16)
        wu = torch.empty((256, 512), dtype=torch.bfloat16)
        # 1. Low-precision bf16 carries must NOT fuse into FP32 TMEM dual-B.
        bound_bf16 = _glu_bf16_carry._bind_isolated((x, wg, wu))
        assert bound_bf16.config_spec.tcgen05.dual_b_count == 1

        # 2. tcgen05_c_stages=4 on dual-B is repaired to 2 and refused strictly.
        y_chunk = torch.empty((512, 2, 256), dtype=torch.float32)
        out = torch.empty((512, 256), dtype=torch.bfloat16)
        bound_pre = _glu_silu_pre_chunk._bind_isolated((x, wg, wu, y_chunk, out))
        assert bound_pre.config_spec.tcgen05.dual_b_count == 2
        cfg_c4 = dict(bound_pre.config_spec.default_config().config) | {
            "block_sizes": [256, 128, 64],
            "tcgen05_cluster_m": 2,
            "tcgen05_ab_stages": 4,
            "tcgen05_c_stages": 4,
        }
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_c_stages > 2"):
            bound_pre.config_spec.normalize(dict(cfg_c4), _fix_invalid=False)
        repaired = dict(cfg_c4)
        bound_pre.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["tcgen05_c_stages"] == 2

        # 3. Overlapping chunk pre-activation slots (slot stride 0) are declined
        # at bind time and refused by Tcgen05StaticTensorMap at launch.
        overlap_chunk = torch.empty((512, 1, 256), dtype=torch.float32).expand(
            512, 2, 256
        )
        bound_ov = _glu_silu_pre_chunk._bind_isolated((x, wg, wu, overlap_chunk, out))
        assert bound_ov.config_spec.tcgen05.dual_b_count == 1
        tmap = Tcgen05StaticTensorMap("D", 3, 2, 3, chunk_pair=True)
        with pytest.raises(helion.exc.BackendUnsupported):
            tmap.refuse_unless_described(
                16, launch_layout_facts((512, 2, 256), (256, 0, 1), 4), baked=False
            )
        # Valid non-overlapping [512, 2, 256] contiguous chunk passes.
        tmap.refuse_unless_described(
            16, launch_layout_facts((512, 2, 256), (512, 256, 1), 4), baked=False
        )
