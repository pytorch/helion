"""Dual-accumulator stacked-B tcgen05 tests (``tcgen05/dual_b.py``).

Covers CPU codegen (2x1/2x2 static, CLC, bk=128, 1-CTA decode, split-K, FP8,
hl.dot, broadcast aux, PointwiseLowering clamp, swapped 1-CTA decode),
rejection/decline invariants (shifted stores, oversized destinations, chunk
pre-act + combined aux, secondary non-FP32 acc, partial-N swapped decline,
direct store mode, epi_warp_groups > 1, 1-CTA bk=128 layout), and SM10x
hardware execution across GLU activations, FP8 rowwise/tensorwise, swapped
decode, both weight layouts (``chunk`` and ``inter``), interleaved
pre-activations, and 1-CTA decode + split-K.
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import require_blackwell_tcgen05_runtime
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_offline import compile_offline
from helion._testing.cute_sass import skip_unless_nvdisasm_runs
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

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
def _sum_in_place(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, y: torch.Tensor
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
        old = y[tile_m, tile_i].to(torch.float32)
        y[tile_m, tile_i] = (old + acc_g + acc_u).to(x.dtype)
    return y


@helion.kernel(static_shapes=True, autotune_effort="none")
def _sum_over_first_row(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, y: torch.Tensor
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
        first = y[:1, tile_i].to(torch.float32)
        y[tile_m, tile_i] = (first + acc_g + acc_u).to(x.dtype)
    return y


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


def test_dual_b_shared_left_respects_loop_order() -> None:
    x = torch.empty(128, 512, dtype=torch.bfloat16)
    wg = torch.empty(1536, 512, dtype=x.dtype)
    with gb300_target():
        bound = _glu_silu._bind_isolated((x, wg, torch.empty_like(wg)))
        config = helion.Config(
            block_sizes=[128, 64, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
            loop_orders=[[1, 0]],
        )
        src = bound.to_triton_code(config)
        assert "PersistentTileSchedulerParams(((1536 + _BLOCK_SIZE_1" in src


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

        # Decode M=64 (above TCGEN05_SWAP_AB_MAX_M=48): verify 1-CTA split-K
        # seed renders with source_bn tile count (224).
        xd = torch.empty(64, 4096, dtype=torch.bfloat16)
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
        # No 1-CTA seed may emit bk=128 on 16-bit (exceeds one 128B swizzle atom).
        for s in bd.config_spec.compiler_seed_configs:
            if s.config.get("tcgen05_cluster_m", 1) == 1:
                assert s.config["block_sizes"][2] <= 64


def test_dual_b_repaired_seeds_keep_the_stacked_b_layout() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        x = torch.empty(278, 2048, dtype=torch.bfloat16)
        g, u = torch.empty(2, 512, 2048, dtype=x.dtype).unbind()
        bound = _glu_silu._bind_isolated((x, g, u))
        seeds = ConfigGeneration(bound.config_spec).seed_flat_config_pairs()
        assert seeds
        for _, config in seeds:
            src = bound.to_code(config)
            assert "cute.gemm(" in src, config
            assert "dot_acc" not in src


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
        # Read-only 2-D aux load on combined store is now admitted by dual-B.
        b_aux = _glu_with_aux_load._bind_isolated(
            (x, w[:512], w[512:], torch.empty(512, 512, dtype=torch.bfloat16))
        )
        assert b_aux.config_spec._cute_tcgen05_config.dual_b_count == 2
        assert "tcgen05_dual_gAux" in b_aux.to_triton_code(
            b_aux.config_spec.compiler_seed_configs[0]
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


def test_dual_b_adds_to_its_own_output() -> None:
    """y[tile] = y[tile] + acc_g + acc_u reads each element once, before the
    epilogue stores it. Without tcgen05 this kernel took 603 us instead of 22.6
    for 4784 x 352 outputs and K = 1568. A read of row 0 in every tile could
    see what the first tile stored."""
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        for dtype in (torch.bfloat16, torch.float16):
            x = torch.empty(4784, 1568, dtype=dtype)
            wg, wu = (torch.empty(352, 1568, dtype=dtype) for _ in range(2))
            y = torch.empty(4784, 352, dtype=dtype)
            bound = _sum_in_place._bind_isolated((x, wg, wu, y))
            assert bound.config_spec._cute_tcgen05_config.dual_b_count == 2
            seed = bound.config_spec.compiler_seed_configs[0]
            source = bound.to_triton_code(seed)
            assert "tcgen05_dual_t2r" in source and "tcgen05_dual_rAux" in source
            bound = _sum_over_first_row._bind_isolated((x, wg, wu, y))
            assert bound.config_spec._cute_tcgen05_config.dual_b_count == 1


def test_dual_b_pair128_and_swizzle_codegen() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        w = torch.empty(2 * 14336, 4096, dtype=torch.bfloat16)
        # Decode M=64 (above TCGEN05_SWAP_AB_MAX_M=48): bm=128 CtaGroup.TWO
        # 4-warp sXchg + partial-M OOB skip + 2-CTA/SM ab=4 1-CTA seed.
        b64 = _glu_silu._bind_isolated(
            (torch.empty(64, 4096, dtype=torch.bfloat16), w[:14336], w[14336:])
        )
        seeds64 = b64.config_spec.compiler_seed_configs
        assert seeds64[0].config["block_sizes"] == [128, 64, 128]
        assert seeds64[0].config["tcgen05_cluster_m"] == 2
        assert seeds64[0].config["tcgen05_cta_group"] == "two"
        src64 = b64.to_triton_code(seeds64[0])
        assert "'use_2cta_instrs': True" in src64
        assert "tcgen05_dual_sXchg1" in src64
        assert "cutlass.Int32(64)" in src64
        # Render pair128 CLC and 2x2 seeds as well as ab=12.
        pair128_clc = next(
            s
            for s in seeds64
            if s.config["block_sizes"] == [128, 64, 64]
            and s.config.get("tcgen05_ab_stages") == 12
            and s.config.get("tcgen05_cta_group") == "two"
            and s.config.get("tcgen05_persistence_model") == "clc_persistent"
        )
        src64_clc = b64.to_triton_code(pair128_clc)
        assert "clc_response" in src64_clc and "tcgen05_dual_sXchg1" in src64_clc
        pair128_c2 = next(
            s
            for s in seeds64
            if s.config["block_sizes"] == [128, 64, 128]
            and s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_cta_group") == "two"
        )
        assert "'use_2cta_instrs': True" in b64.to_triton_code(pair128_c2)
        # Pair128 seeds must survive search normalization (seed_flat_config_pairs).
        norm64 = [
            cfg
            for _flat, cfg in ConfigGeneration(b64.config_spec).seed_flat_config_pairs()
        ]
        assert any(
            c.config["block_sizes"] == [128, 64, 128]
            and c.config.get("tcgen05_cluster_m") == 2
            and c.config.get("tcgen05_cta_group") == "two"
            for c in norm64
        )
        assert any(
            s.config["block_sizes"] == [64, 64, 64]
            and s.config.get("tcgen05_cluster_m", 1) == 1
            and s.config.get("tcgen05_ab_stages") == 4
            for s in seeds64
        )
        # Invalid tcgen05_cta_group="two" on cluster_m=1 must be rejected.
        with pytest.raises(helion.exc.InvalidConfig):
            b64.config_spec.normalize(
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
    # Exercise bm=128 CtaGroup.TWO 4-warp sXchg + partial-M OOB skip (M=1,
    # 64) and full-M (M=128) across bk=64 and bk=128.
    for m, bk in ((1, 64), (64, 128), (64, 64), (128, 64)):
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
def test_dual_b_adds_to_its_own_output_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    torch.manual_seed(0)
    # The last tiles are partial for 333 rows and 138 columns.
    for dtype, m, n in (
        (torch.bfloat16, 512, 256),
        (torch.bfloat16, 333, 138),
        (torch.float16, 333, 256),
        (torch.bfloat16, 48, 256),
    ):
        x = torch.randn(m, 320, dtype=dtype, device=DEVICE) * 0.2
        wg, wu = (torch.randn(n, 320, dtype=dtype, device=DEVICE) for _ in range(2))
        rows = torch.randn(m, 256, dtype=dtype, device=DEVICE)
        old = rows[:, :n].float()
        expected = (old + x.float() @ wg.float().T + x.float() @ wu.float().T).to(dtype)
        spec = _sum_in_place._bind_isolated((x, wg, wu, rows[:, :n])).config_spec
        assert spec._cute_tcgen05_config.dual_b_count == 2
        for config in (spec.default_config(), spec.compiler_seed_configs[0]):
            kernel = helion.kernel(_sum_in_place.fn, config=config, static_shapes=True)
            y = rows.clone()
            kernel(x, wg, wu, y[:, :n])
            torch.testing.assert_close(y[:, :n], expected, atol=3e-2, rtol=2e-2)
            assert torch.equal(y[:, n:], rows[:, n:])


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
    xd64_sk = torch.randn(64, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref64_sk, _, _ = _ref_glu(xd64_sk, w[0::2], w[1::2], "silu")
    for cfg in (cfg_1cta, cfg_split_k):
        k1 = helion.kernel(_glu_silu.fn, config=cfg, static_shapes=True, fast_math=True)
        out64_sk = k1(xd64_sk, w[0::2], w[1::2])
        torch.testing.assert_close(out64_sk, ref64_sk, atol=1e-2, rtol=1e-2)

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
    out_declined = kd(xd64_sk, w[0::2], w[1::2])
    torch.testing.assert_close(out_declined, ref64_sk, atol=1e-2, rtol=1e-2)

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


@helion.kernel(static_shapes=True)
def _dual_fp8_tensorwise(
    x8: torch.Tensor,
    wg8: torch.Tensor,
    wu8: torch.Tensor,
    scale_g: torch.Tensor,
    scale_u: torch.Tensor,
) -> torch.Tensor:
    m, k = x8.size()
    n = wg8.size(0)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x8.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc_g = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x8[tile_m, tile_k]
            acc_g = hl.dot(xa, wg8[tile_n, tile_k].T, acc=acc_g)
            acc_u = hl.dot(xa, wu8[tile_n, tile_k].T, acc=acc_u)
        g = (acc_g * scale_g[()]).to(torch.bfloat16).to(torch.float32)
        u = (acc_u * scale_u[()]).to(torch.bfloat16).to(torch.float32)
        out[tile_m, tile_n] = (F.silu(g) * u).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True)
def _dual_fp8_rowwise_slices(
    x8: torch.Tensor,
    wg8: torch.Tensor,
    wu8: torch.Tensor,
    sx: torch.Tensor,
    sg: torch.Tensor,
    su: torch.Tensor,
) -> torch.Tensor:
    m, k = x8.size()
    n = wg8.size(0)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x8.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc_g = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x8[tile_m, tile_k]
            acc_g = hl.dot(xa, wg8[tile_n, tile_k].T, acc=acc_g)
            acc_u = hl.dot(xa, wu8[tile_n, tile_k].T, acc=acc_u)
        sa = sx[tile_m, :]
        g = (acc_g * sa * sg[:, tile_n]).to(torch.bfloat16).to(torch.float32)
        u = (acc_u * sa * su[:, tile_n]).to(torch.bfloat16).to(torch.float32)
        out[tile_m, tile_n] = (F.silu(g) * u).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True)
def _dual_bf16_swiglu_oai(
    x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = wg.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc_g = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xa, wg[tile_n, tile_k].T)
            acc_u = torch.addmm(acc_u, xa, wu[tile_n, tile_k].T)
        g = acc_g.to(x.dtype).to(torch.float32)
        u = acc_u.to(x.dtype).to(torch.float32)
        cg = torch.clamp(g, max=7.0)
        cu = torch.clamp(u, min=-7.0, max=7.0) + 1.0
        out[tile_m, tile_n] = (cg * torch.sigmoid(1.702 * cg) * cu).to(x.dtype)
    return out


@helion.kernel(static_shapes=True)
def _single_fp8_slice_rowwise(
    x8: torch.Tensor, w8: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor
) -> torch.Tensor:
    m, k = x8.size()
    n = w8.size(0)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x8.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x8[tile_m, tile_k], w8[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = (acc * sx[tile_m, :] * sw[:, tile_n]).to(torch.bfloat16)
    return out


def test_dual_b_fp8_broadcast_clamp_and_swap_ab_codegen() -> None:
    """Verify CPU codegen and seeds for FP8 hl.dot dual-B (2-CTA prefill +
    1-CTA swapped decode), slice-indexed rowvec/colvec & 0-D scalar aux loads,
    clamp/swiglu_oai, and single-GEMM slice-indexed broadcast aux."""
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        w8 = torch.empty(14336, 4096, dtype=torch.float8_e4m3fn)
        s0 = torch.empty((), dtype=torch.float32)
        # 1. FP8 tensorwise (0-D device scalars) prefill M=256 (seeds [256, 64, 128])
        #    and M=4096 (seeds [256, 128, 128] with ab=6).
        b_tw256 = _dual_fp8_tensorwise._bind_isolated(
            (torch.empty(256, 4096, dtype=torch.float8_e4m3fn), w8, w8, s0, s0)
        )
        assert b_tw256.config_spec._cute_tcgen05_config.dual_b_count == 2
        assert not b_tw256.config_spec._cute_tcgen05_config.swap_ab
        seeds256 = b_tw256.config_spec.compiler_seed_configs
        assert any(s.config["block_sizes"] == [256, 64, 128] for s in seeds256)
        src_tw = b_tw256.to_triton_code(seeds256[0])
        assert "Float8E4M3FN" in src_tw and "tcgen05_dual_t2r" in src_tw

        # 2. FP8 rowwise with slice-indexed sx[tile_m, :] and sg[:, tile_n]
        #    at partial-M=1000 and M=64 (2-warp bm=128 CtaGroup.TWO).
        sg = torch.empty(1, 14336, dtype=torch.float32)
        b_rw1000 = _dual_fp8_rowwise_slices._bind_isolated(
            (
                torch.empty(1000, 4096, dtype=torch.float8_e4m3fn),
                w8,
                w8,
                torch.empty(1000, 1, dtype=torch.float32),
                sg,
                sg,
            )
        )
        assert b_rw1000.config_spec._cute_tcgen05_config.dual_b_count == 2
        src_rw = b_rw1000.to_triton_code(b_rw1000.config_spec.compiler_seed_configs[0])
        assert "tcgen05_dual_col_" in src_rw and "tcgen05_dual_gAux_" in src_rw

        b_rw64 = _dual_fp8_rowwise_slices._bind_isolated(
            (
                torch.empty(64, 4096, dtype=torch.float8_e4m3fn),
                w8,
                w8,
                torch.empty(64, 1, dtype=torch.float32),
                sg,
                sg,
            )
        )
        assert not b_rw64.config_spec._cute_tcgen05_config.swap_ab
        src_rw64 = b_rw64.to_triton_code(b_rw64.config_spec.compiler_seed_configs[0])
        assert "tcgen05_dual_rOut_flat" in src_rw64 and "tcgen05_dual_col_" in src_rw64

        # 3. FP8 N-major weights must be declined by dual-B.
        w8_nm = torch.empty(4096, 512, dtype=torch.float8_e4m3fn).T
        b_fp8_nm = _dual_fp8_tensorwise._bind_isolated(
            (torch.empty(256, 4096, dtype=torch.float8_e4m3fn), w8_nm, w8_nm, s0, s0)
        )
        assert b_fp8_nm.config_spec._cute_tcgen05_config.dual_b_count == 1

        # 4. Swapped 1-CTA dual-B decode for M=16 (FP8 tw, FP8 rw, BF16) and
        #    non-multiple M=13 (BF16).
        b_sw_fp8 = _dual_fp8_rowwise_slices._bind_isolated(
            (
                torch.empty(16, 4096, dtype=torch.float8_e4m3fn),
                w8,
                w8,
                torch.empty(16, 1, dtype=torch.float32),
                sg,
                sg,
            )
        )
        assert b_sw_fp8.config_spec._cute_tcgen05_config.dual_b_count == 2
        assert b_sw_fp8.config_spec._cute_tcgen05_config.swap_ab
        src_sw_fp8 = b_sw_fp8.to_triton_code(
            b_sw_fp8.config_spec.compiler_seed_configs[0]
        )
        assert "tcgen05_dual_sw_t2r" in src_sw_fp8
        assert "tma_atom_a_m1" in src_sw_fp8
        assert "'lhs_member_idxs':" in src_sw_fp8

        w_bf = torch.empty(14336, 4096, dtype=torch.bfloat16)
        b_sw_bf13 = _glu_silu._bind_isolated(
            (torch.empty(13, 4096, dtype=torch.bfloat16), w_bf, w_bf)
        )
        assert b_sw_bf13.config_spec._cute_tcgen05_config.swap_ab
        src_sw13 = b_sw_bf13.to_triton_code(
            b_sw_bf13.config_spec.compiler_seed_configs[0]
        )
        assert "tcgen05_dual_sw_t2r" in src_sw13 and "cutlass.Int32(13)" in src_sw13

        # 5. swiglu_oai (clamp_min + clamp_max) matches dual-B and renders cute.where.
        b_oai = _dual_bf16_swiglu_oai._bind_isolated(
            (torch.empty(512, 4096, dtype=torch.bfloat16), w_bf, w_bf)
        )
        assert b_oai.config_spec._cute_tcgen05_config.dual_b_count == 2
        src_oai = b_oai.to_triton_code(b_oai.config_spec.compiler_seed_configs[0])
        assert "cute.where" in src_oai and "tcgen05_dual_t2r" in src_oai

        # 6. Single-GEMM slice-indexed broadcast aux (sx[tile_m, :], sw[:, tile_n]).
        b_s1 = _single_fp8_slice_rowwise._bind_isolated(
            (
                torch.empty(256, 512, dtype=torch.float8_e4m3fn),
                torch.empty(256, 512, dtype=torch.float8_e4m3fn),
                torch.empty(256, 1, dtype=torch.float32),
                torch.empty(1, 256, dtype=torch.float32),
            )
        )
        assert b_s1.config_spec._cute_tcgen05_config.search_enabled
        src_s1 = b_s1.to_triton_code(b_s1.config_spec.compiler_seed_configs[0])
        assert "stride=(1, 0)" in src_s1


@pytest.mark.cuda
def test_dual_b_fp8_clamp_and_swap_ab_sm100() -> None:
    """SM10x GPU numerical verification for FP8 hl.dot dual-B (prefill tw/rw,
    partial-M, M=64 2-warp aux, M=16 swapped decode), BF16 swapped decode
    (M=16 bk=64/128, M=13 edge), clamp/swiglu_oai, and single-GEMM slice aux."""
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    torch.manual_seed(7)
    n, k = 256, 512
    wg8 = (torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16) * 0.25).to(
        torch.float8_e4m3fn
    )
    wu8 = (torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16) * 0.25).to(
        torch.float8_e4m3fn
    )
    sg = torch.rand(1, n, device=DEVICE, dtype=torch.float32) * 0.5 + 0.25
    su = torch.rand(1, n, device=DEVICE, dtype=torch.float32) * 0.5 + 0.25
    sc_g = torch.tensor(0.4, device=DEVICE, dtype=torch.float32)
    sc_u = torch.tensor(0.3, device=DEVICE, dtype=torch.float32)

    def _ref_fp8_rw(x8: torch.Tensor, sx: torch.Tensor) -> torch.Tensor:
        g = ((x8.float() @ wg8.float().T) * sx * sg).to(torch.bfloat16).float()
        u = ((x8.float() @ wu8.float().T) * sx * su).to(torch.bfloat16).float()
        return (F.silu(g) * u).to(torch.bfloat16)

    def _ref_fp8_tw(x8: torch.Tensor) -> torch.Tensor:
        g = ((x8.float() @ wg8.float().T) * sc_g).to(torch.bfloat16).float()
        u = ((x8.float() @ wu8.float().T) * sc_u).to(torch.bfloat16).float()
        return (F.silu(g) * u).to(torch.bfloat16)

    # 1. FP8 prefill full-M=256 (tw & rw), partial-M=300 (rw), M=64 2-warp (rw),
    #    and M=16 swapped 1-CTA (tw & rw).
    for m in (256, 300, 64, 16):
        x8 = (torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16) * 0.25).to(
            torch.float8_e4m3fn
        )
        sx = torch.rand(m, 1, device=DEVICE, dtype=torch.float32) * 0.5 + 0.25
        b_rw = _dual_fp8_rowwise_slices._bind_isolated((x8, wg8, wu8, sx, sg, su))
        k_rw = helion.kernel(
            _dual_fp8_rowwise_slices.fn,
            config=b_rw.config_spec.compiler_seed_configs[0],
            static_shapes=True,
        )
        torch.testing.assert_close(
            k_rw(x8, wg8, wu8, sx, sg, su), _ref_fp8_rw(x8, sx), atol=6.5e-2, rtol=2e-2
        )
        if m in (256, 16):
            b_tw = _dual_fp8_tensorwise._bind_isolated((x8, wg8, wu8, sc_g, sc_u))
            k_tw = helion.kernel(
                _dual_fp8_tensorwise.fn,
                config=b_tw.config_spec.compiler_seed_configs[0],
                static_shapes=True,
            )
            torch.testing.assert_close(
                k_tw(x8, wg8, wu8, sc_g, sc_u), _ref_fp8_tw(x8), atol=6.5e-2, rtol=2e-2
            )

    # 2. Single-GEMM FP8 with slice-indexed sx[tile_m, :] and sw[:, tile_n].
    x8_s = (torch.randn(256, k, device=DEVICE, dtype=torch.bfloat16) * 0.25).to(
        torch.float8_e4m3fn
    )
    sx_s = torch.rand(256, 1, device=DEVICE, dtype=torch.float32) * 0.5 + 0.25
    b_s = _single_fp8_slice_rowwise._bind_isolated((x8_s, wg8, sx_s, sg))
    k_s = helion.kernel(
        _single_fp8_slice_rowwise.fn,
        config=b_s.config_spec.compiler_seed_configs[0],
        static_shapes=True,
    )
    ref_s = ((x8_s.float() @ wg8.float().T) * sx_s * sg).to(torch.bfloat16)
    torch.testing.assert_close(k_s(x8_s, wg8, sx_s, sg), ref_s, atol=6.5e-2, rtol=2e-2)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _shared_right_subtract(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        x = hl.zeros([i, j], dtype=torch.float32)
        y = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(a.size(1)):
            right = b[r, j]
            x = torch.addmm(x, a[i, r], right)
            y = torch.addmm(y, c[i, r], right)
        out[i, j] = (x - y).to(out.dtype)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _shared_left_subtract(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for i, j in hl.tile([a.size(0), b.size(1)]):
        x = hl.zeros([i, j], dtype=torch.float32)
        y = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(a.size(1)):
            left = a[i, r]
            x = torch.addmm(x, left, b[r, j])
            y = torch.addmm(y, left, c[r, j])
        out[i, j] = (x - y).to(out.dtype)


def _padded_dual_b(
    shared_rhs: bool,
    x: torch.Tensor,
    w: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
) -> tuple[helion.Kernel, tuple[torch.Tensor, ...]]:
    if shared_rhs:
        return _shared_right_subtract, (w, x.T, v, out.T)
    return _shared_left_subtract, (x, w.T, v.T, out)


@pytest.mark.parametrize("shared_rhs, n", [(False, 133), (True, 138)])
def test_dual_b_padded_store_codegen(shared_rhs: bool, n: int) -> None:
    # The row stride is aligned but the last row ends inside a store packet.
    x = torch.empty(128, 144, dtype=torch.bfloat16)
    w = torch.empty(n, 144, dtype=x.dtype)
    out = torch.empty_strided((128, n), (192, 1), dtype=x.dtype)
    kernel, args = _padded_dual_b(shared_rhs, x, w, torch.empty_like(w), out)
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(args)
        assert bound.config_spec.tcgen05.dual_b_count == 2
        src = bound.to_code()
    assert "cute.gemm(" in src
    assert "cute.copy(tcgen05_tma_store_atom," in src
    whole = n - n % 8
    (plan,) = [p for p in wrapper_plans(src) if p["kind"] == "tcgen05_d_tma"]
    assert plan["d_flat_view"]["shape"] == [128, whole]
    assert f"_dual_start < cutlass.Int32({whole})" in src
    assert f"_dual_col = cutlass.Int32({whole}) + _dual_c" in src


@pytest.mark.cuda
@pytest.mark.parametrize("shared_rhs, n", [(False, 133), (True, 138)])
def test_dual_b_padded_store_sm100(shared_rhs: bool, n: int) -> None:
    require_blackwell_tcgen05_runtime()
    x = torch.randint(-1, 2, (128, 144), device=DEVICE).bfloat16()
    w = torch.randint(-1, 2, (n, 144), device=DEVICE).bfloat16()
    v = torch.randint(-1, 2, w.shape, device=DEVICE).bfloat16()
    # Check every row's padding, including the bytes past the last element
    # that an empty_strided allocation would leave outside storage.
    storage = torch.full((128, 192), -1024, dtype=x.dtype, device=DEVICE)
    expected = storage.clone()
    expected[:, :n] = (x.float() @ (w.float() - v.float()).T).to(x.dtype)
    kernel, args = _padded_dual_b(shared_rhs, x, w, v, storage[:, :n])
    assert "_dual_col" in kernel.bind(args).to_code()
    kernel(*args)
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)


@pytest.mark.parametrize("chunk", [False, True])
def test_dual_b_padded_pair_codegen(chunk: bool) -> None:
    from helion.runtime.cute.arg_signature import launch_layout_facts
    from helion.runtime.cute.plan_facts import tcgen05_static_tensor_maps

    x = torch.empty(128, 144, dtype=torch.bfloat16)
    w = torch.empty(133, 144, dtype=x.dtype)
    out = x.new_empty((128, 192))[:, :133]
    if chunk:
        pre = torch.empty(128, 2, 192, dtype=torch.float32)[:, :, :133]
        kernel = _glu_silu_pre_chunk_fp32
    else:
        pre = x.new_empty((128, 192, 2))[:, :133]
        kernel = _glu_silu_pre
    with gb300_target(), forbid_cuda_work():
        src = kernel._bind_isolated((x, w, torch.empty_like(w), pre, out)).to_code()
    plans = [p for p in wrapper_plans(src) if "d_extents" in p]
    assert [p["d_extents"] for p in plans] == (
        [[128, 132], [128, 132]] if chunk else [[128, 264]]
    )

    # The prefix fits 132 columns, but the direct stores reach column 132.
    narrow = pre.new_empty((128, 2, 132) if chunk else (128, 132, 2))
    for plan in plans:
        (tensor_map,) = tcgen05_static_tensor_maps(plan)
        layout = launch_layout_facts(pre.shape, pre.stride(), pre.element_size())
        tensor_map.refuse_unless_described(16, layout, baked=False)
        for small in (narrow, pre[:-1]):
            layout = launch_layout_facts(
                small.shape, small.stride(), small.element_size()
            )
            with pytest.raises(helion.exc.BackendUnsupported):
                tensor_map.refuse_unless_described(16, layout, baked=False)


@pytest.mark.cuda
@pytest.mark.parametrize("chunk", [False, True])
def test_dual_b_padded_pair_store_sm100(chunk: bool) -> None:
    require_blackwell_tcgen05_runtime()
    m, k, n = 128, 144, 133
    x = torch.randint(-1, 2, (m, k), device=DEVICE).bfloat16()
    w = torch.randint(-1, 2, (n, k), device=DEVICE).bfloat16()
    v = torch.randint(-1, 2, w.shape, device=DEVICE).bfloat16()
    out = x.new_full((m, 192), -1024)
    dtype = torch.float32 if chunk else x.dtype
    storage = torch.full((m, 384), -1024, dtype=dtype, device=DEVICE)
    expected = storage.clone()
    if chunk:
        pre = storage.view(m, 2, -1)[:, :, :n]
        ref = expected.view(m, 2, -1)[:, :, :n].transpose(1, 2)
        kernel = _glu_silu_pre_chunk_fp32
    else:
        pre = storage.view(m, -1, 2)[:, :n]
        ref = expected.view(m, -1, 2)[:, :n]
        kernel = _glu_silu_pre
    args = (x, w, v, pre, out[:, :n])
    assert kernel.bind(args).to_code().count("_dual_start <") == 2
    kernel(*args)
    ref[:, :, 0] = x.float() @ w.float().T
    ref[:, :, 1] = x.float() @ v.float().T
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)
    gate = F.silu(ref[:, :, 0].float()).to(x.dtype)
    torch.testing.assert_close(out[:, :n], gate * ref[:, :, 1].to(x.dtype))
    assert (out[:, n:] == -1024).all()


@pytest.mark.cuda
@pytest.mark.parametrize("n", [13, 16])
def test_dual_b_shared_right_decode_sm100(n: int) -> None:
    require_blackwell_tcgen05_runtime()
    # Small integers give exact FP32 dot products. The rows around the
    # destination must retain their sentinel even for a clipped final tile.
    a = torch.randint(-1, 2, (512, 256), device=DEVICE).bfloat16()
    c = torch.randint(-1, 2, a.shape, device=DEVICE).bfloat16()
    b = torch.randint(-1, 2, (n, 256), device=DEVICE).bfloat16().T
    storage = torch.full((18, 512), -1024, dtype=a.dtype, device=DEVICE)
    expected = storage.clone()
    expected[1 : n + 1] = ((a.float() - c.float()) @ b.float()).T.to(a.dtype)
    args = (a, b, c, storage[1 : n + 1].T)
    bound = _shared_right_subtract._bind_isolated(args)
    tc = bound.config_spec.tcgen05
    assert tc.dual_b_count == 2 and tc.swap_ab
    bound.set_config(bound.config_spec.compiler_seed_configs[0])
    bound(*args)
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)


@pytest.mark.cuda
def test_dual_b_swapped_decode_clamp_and_aux_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    torch.manual_seed(11)
    n, k = 256, 512

    # 1. BF16 swapped 1-CTA decode (M=16 bk=64 & bk=128, M=13 partial-M edge) +
    #    swiglu_oai (M=256 2-CTA & M=16 swapped 1-CTA).
    wg_bf = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16) * 0.2
    wu_bf = torch.randn(n, k, device=DEVICE, dtype=torch.bfloat16) * 0.2
    for m in (16, 13):
        x_bf = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16) * 0.2
        ref_bf, _, _ = _ref_glu(x_bf, wg_bf, wu_bf, "silu")
        b_bf = _glu_silu._bind_isolated((x_bf, wg_bf, wu_bf))
        for seed in b_bf.config_spec.compiler_seed_configs[:2]:
            k_bf = helion.kernel(_glu_silu.fn, config=seed, static_shapes=True)
            torch.testing.assert_close(
                k_bf(x_bf, wg_bf, wu_bf), ref_bf, atol=2e-2, rtol=2e-2
            )

    # Rows that fill their tiles and rows that do not, on the default. The products of
    # whole numbers are exact.
    for m in (16, 32, 48):
        x_int, g_int, u_int = (
            torch.randint(-1, 2, (rows, k), device=DEVICE).to(torch.bfloat16)
            for rows in (m, n, n)
        )
        products = (x_int.float() @ g_int.float().T, x_int.float() @ u_int.float().T)
        ref = (products[0].relu() * products[1]).to(torch.bfloat16)
        for kernel, weights in (
            (_glu_relu, (g_int, u_int)),
            (_products_of_views, (g_int.T, u_int.T)),
        ):
            out = kernel(x_int, *weights)
            torch.testing.assert_close(out, ref, rtol=0, atol=0)

    for m in (256, 16):
        x_bf = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16) * 0.5
        g_ref = (x_bf @ wg_bf.T).to(torch.bfloat16).float()
        u_ref = (x_bf @ wu_bf.T).to(torch.bfloat16).float()
        cg_ref = torch.clamp(g_ref, max=7.0)
        cu_ref = torch.clamp(u_ref, min=-7.0, max=7.0) + 1.0
        ref_oai = (cg_ref * torch.sigmoid(1.702 * cg_ref) * cu_ref).to(torch.bfloat16)
        b_oai = _dual_bf16_swiglu_oai._bind_isolated((x_bf, wg_bf, wu_bf))
        k_oai = helion.kernel(
            _dual_bf16_swiglu_oai.fn,
            config=b_oai.config_spec.compiler_seed_configs[0],
            static_shapes=True,
        )
        torch.testing.assert_close(
            k_oai(x_bf, wg_bf, wu_bf), ref_oai, atol=5e-2, rtol=2e-2
        )

    # 2. 2-D exact auxiliary tensor on combined dual-B store (_glu_with_aux_load:
    #    acc_g * acc_u + aux).
    x_2d = torch.randn(256, k, device=DEVICE, dtype=torch.bfloat16) * 0.2
    aux_2d = torch.randn(256, n, device=DEVICE, dtype=torch.bfloat16) * 0.2
    b_2d = _glu_with_aux_load._bind_isolated((x_2d, wg_bf, wu_bf, aux_2d))
    k_2d = helion.kernel(
        _glu_with_aux_load.fn,
        config=b_2d.config_spec.compiler_seed_configs[0],
        static_shapes=True,
    )
    ref_2d = (
        (x_2d.float() @ wg_bf.float().T) * (x_2d.float() @ wu_bf.float().T)
        + aux_2d.float()
    ).to(torch.bfloat16)
    torch.testing.assert_close(
        k_2d(x_2d, wg_bf, wu_bf, aux_2d),
        ref_2d,
        atol=3e-2,
        rtol=2e-2,
    )


@helion.kernel(static_shapes=True, autotune_effort="none")
def _glu_chunk_pre_with_combined_aux(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = wg.size(0)
    pre = torch.empty([m, 2, n], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc_g = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xt = x[tile_m, tile_k]
            acc_g = torch.addmm(acc_g, xt, wg[tile_n, tile_k].T)
            acc_u = torch.addmm(acc_u, xt, wu[tile_n, tile_k].T)
        pre[tile_m, 0, tile_n] = acc_g.to(x.dtype)
        pre[tile_m, 1, tile_n] = acc_u.to(x.dtype)
        out[tile_m, tile_n] = (F.silu(acc_g) * acc_u * bias[:, tile_n]).to(x.dtype)
    return out, pre


@helion.kernel(static_shapes=True, autotune_effort="none")
def _dual_fp8_mixed_acc_dtype(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    n = wg.size(0)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc_g = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_n], dtype=torch.float16)
        for tile_k in hl.tile(k):
            xt = x[tile_m, tile_k]
            acc_g = hl.dot(xt, wg[tile_n, tile_k].T, acc=acc_g)
            acc_u = hl.dot(xt, wu[tile_n, tile_k].T, acc=acc_u)
        out[tile_m, tile_n] = (F.silu(acc_g) * acc_u.to(torch.float32)).to(
            torch.bfloat16
        )
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _members2_hl_dot(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xt = x[tile_m, tile_k]
            acc0 = hl.dot(xt, w0[tile_n, tile_k].T, acc=acc0)
            acc1 = hl.dot(xt, w1[tile_n, tile_k].T, acc=acc1)
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
    return y0, y1


def test_dual_b_swap_partial_n_chunk_aux_smem_and_acc_declines() -> None:
    """Checks for swapped partial-N admission/seeds, cta_group repair fixed
    point, chunk-pre + combined aux decline, swapped dual-B dual-A SMEM
    pricing, secondary hl.dot acc dtype, and hl.dot members secondary dispatch."""
    from helion._compiler.cute.tcgen05_config import smem

    with gb300_target(), forbid_cuda_work():
        # 1. Partial user N (N=200) is not admitted into swapped dual-B; N=192
        #    (divisible by 64 but not 128) emits only bm=64 seeds and renders.
        b_n200 = _glu_silu._bind_isolated(
            (
                torch.empty(16, 512, dtype=torch.bfloat16),
                torch.empty(200, 512, dtype=torch.bfloat16),
                torch.empty(200, 512, dtype=torch.bfloat16),
            )
        )
        assert not b_n200.config_spec.tcgen05.swap_ab

        b_n192 = _glu_silu._bind_isolated(
            (
                torch.empty(16, 512, dtype=torch.bfloat16),
                torch.empty(192, 512, dtype=torch.bfloat16),
                torch.empty(192, 512, dtype=torch.bfloat16),
            )
        )
        assert b_n192.config_spec.tcgen05.swap_ab
        assert b_n192.config_spec.compiler_seed_configs[0]["block_sizes"][1] == 64
        src_n192 = b_n192.to_triton_code(b_n192.config_spec.compiler_seed_configs[0])
        assert "tcgen05_dual_sw_t2r" in src_n192

        # 2. Repairing cta_group="two" on swapped dual-B produces a legal config
        #    that passes strict re-normalization.
        b_sw = _glu_silu._bind_isolated(
            (
                torch.empty(16, 512, dtype=torch.bfloat16),
                torch.empty(256, 512, dtype=torch.bfloat16),
                torch.empty(256, 512, dtype=torch.bfloat16),
            )
        )
        raw_cfg = dict(b_sw.config_spec.default_config().config)
        raw_cfg["tcgen05_cluster_m"] = 2
        raw_cfg["tcgen05_cta_group"] = "two"
        b_sw.config_spec.normalize(raw_cfg, _fix_invalid=True)
        assert raw_cfg["tcgen05_cluster_m"] == 1
        assert raw_cfg["tcgen05_cta_group"] == "auto"
        b_sw.config_spec.normalize(raw_cfg, _fix_invalid=False)

        # 3. Chunk [M, 2, I] pre-activation + combined-store aux is declined
        #    cleanly rather than hitting the two_cta_m128 assertion.
        b_ch = _glu_chunk_pre_with_combined_aux._bind_isolated(
            (
                torch.empty(64, 512, dtype=torch.bfloat16),
                torch.empty(256, 512, dtype=torch.bfloat16),
                torch.empty(256, 512, dtype=torch.bfloat16),
                torch.empty(1, 256, dtype=torch.float32),
            )
        )
        assert b_ch.config_spec.tcgen05.dual_b_count == 1

        # 4. Swapped dual-B SMEM helpers all price 2*bm A tiles: BF16 bm=128,
        #    bn=64 (M in 33..48), bk=128 fits at most 2 AB stages, not 3.
        b_m40 = _glu_silu._bind_isolated(
            (
                torch.empty(40, 512, dtype=torch.bfloat16),
                torch.empty(256, 512, dtype=torch.bfloat16),
                torch.empty(256, 512, dtype=torch.bfloat16),
            )
        )
        st_m40 = b_m40.config_spec.tcgen05
        assert st_m40.swap_ab and st_m40.dual_b_count == 2
        assert (
            smem.max_ab_stages_that_fit(st_m40, bm=128, bn=64, bk=128, cluster_m=1) == 2
        )
        assert not smem.ab_stages_three_fits(st_m40, bm=128, bn=64, bk=128, cluster_m=1)

        # 5. Secondary hl.dot with non-FP32 accumulator is declined from dual-B.
        b_acc16 = _dual_fp8_mixed_acc_dtype._bind_isolated(
            (
                torch.empty(256, 512, dtype=torch.float8_e4m3fn),
                torch.empty(256, 512, dtype=torch.float8_e4m3fn),
                torch.empty(256, 512, dtype=torch.float8_e4m3fn),
            )
        )
        assert b_acc16.config_spec.tcgen05.dual_b_count == 1

        # 6. Accumulating hl.dot members loop emits ONE stacked pipeline (not two),
        #    with the second member dispatched through _member_chain_result.
        b_mem = _members2_hl_dot._bind_isolated(
            (
                torch.empty(256, 512, dtype=torch.bfloat16),
                torch.empty(128, 512, dtype=torch.bfloat16),
                torch.empty(128, 512, dtype=torch.bfloat16),
            )
        )
        assert b_mem.config_spec.tcgen05.member_count == 2
        src_mem = b_mem.to_triton_code(
            helion.Config(
                block_sizes=[256, 64, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_persistence_model="static_persistent",
                tcgen05_ab_stages=2,
                tcgen05_c_stages=2,
                tcgen05_acc_stages=2,
            )
        )
        ast.parse(src_mem)
        assert src_mem.count("cute.gemm(") == 1
        assert "tma_atom_b_m1" in src_mem


@helion.kernel(static_shapes=True, autotune_effort="none")
def _products_of_views(
    x: torch.Tensor, g: torch.Tensor, u: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([x.size(0), g.size(1)], dtype=x.dtype, device=x.device)
    for tile_y, tile_x in hl.tile(out.size()):
        acc, acc1 = hl.zeros([tile_y, tile_x]), hl.zeros([tile_y, tile_x])
        for tile_r in hl.tile(x.size(1)):
            row = x[tile_y, tile_r]
            acc = torch.addmm(acc, row, g[tile_r, tile_x])
            acc1 = torch.addmm(acc1, row, u[tile_r, tile_x])
        out[tile_y, tile_x] = (torch.relu(acc) * acc1).to(x.dtype)
    return out


@pytest.mark.parametrize(
    "rows, tile, view",
    (
        (8, 8, False),
        (12, 8, False),
        (24, 16, False),
        (32, 32, False),
        (48, 32, False),
        (32, 32, True),
        (48, 32, True),
    ),
)
def test_two_products_of_few_rows_run_on_tensor_cores(
    rows: int, tile: int, view: bool
) -> None:
    """Without tuning, threads multiplied:

        block_sizes=[16, 64, 16], pid_type="flat"

    12, 24 and 48 rows leave a part of the last tile empty. There the search made the
    persistent CTAs of each seed flat. With weights w that a kernel reads as
    w.T[tile_r, tile_x], no seed was persistent."""
    kernel = _products_of_views if view else _glu_silu
    with gb300_target(), forbid_cuda_work():
        x, w = (
            torch.empty((rows, 1024)).bfloat16(),
            torch.empty((1024, 1024)).bfloat16(),
        )
        g, u = (q.T if view else q for q in (w, torch.empty_like(w)))
        bound = kernel._bind_isolated((x, g, u))
        assert bound.config_spec.tcgen05.swap_ab
        default = bound.config_spec.default_config()
        seeds = ConfigGeneration(bound.config_spec).seed_flat_config_pairs()
        assert len(seeds) >= 2
        sources = [bound.to_code(config) for _, config in ((None, default), *seeds[:2])]
    assert default.block_sizes[0] == tile
    assert all("cute.gemm(" in source for source in sources)


def test_dual_b_epi32_rolled_packed_bf16_and_fallback_cluster_codegen() -> None:
    """Verify dual-B transcendental epi_n=32 cap (STACK:0), c_stages=4 upgrade,
    rolled subtile loop with pipelined producer_acquire, packed
    _cute_bf16_roundtrip_f32x2, and tcgen05_fallback_cluster host wrapper."""
    from helion.runtime.cute import launcher as cute_launcher

    bf = torch.bfloat16
    x = torch.empty(512, 256, dtype=bf)
    w0 = torch.empty(512, 256, dtype=bf)
    w1 = torch.empty(512, 256, dtype=bf)
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        # 1. Transcendental combine (_glu_silu) at ab_stages=4: epi_n=32,
        #    explicit tcgen05_c_stages is honored (2 -> 2, 4 -> 4), rolled
        #    cutlass.range(4), producer_acquire after compute, packed
        #    _cute_bf16_roundtrip_f32x2, and compiler seeds pick c_stages=4
        #    when SMEM headroom fits.
        b_silu = _glu_silu._bind_isolated((x, w0, w1))
        assert any(
            s.config.get("tcgen05_c_stages") == 4
            for s in b_silu.config_spec.compiler_seed_configs
        )
        cfg_silu = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_persistence_model="static_persistent",
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
        src_silu = b_silu.to_triton_code(cfg_silu)
        ast.parse(src_silu)
        assert "'epi_tile_n': 32" in src_silu
        assert "'c_stage_count': 2" in src_silu
        assert "for _dual_s in cutlass.range(4):" in src_silu
        assert "for _dual_s in cutlass.range(4, unroll_full=True):" not in src_silu
        assert "_cute_bf16_roundtrip_f32x2(" in src_silu
        assert src_silu.index("tcgen05_dual_rOut.store(") < src_silu.index(
            "tcgen05_dual_c_pipe.producer_acquire()"
        )
        cfg_silu_c4 = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_persistence_model="static_persistent",
            tcgen05_ab_stages=4,
            tcgen05_c_stages=4,
            tcgen05_acc_stages=2,
        )
        src_silu_c4 = b_silu.to_triton_code(cfg_silu_c4)
        ast.parse(src_silu_c4)
        assert "'c_stage_count': 4" in src_silu_c4
        # Seed transfer / fix_invalid normalization must preserve c_stages=4
        # on pure-combined dual-B (never demoting it back to 2).
        from helion.autotuner.config_generation import ConfigGeneration

        transferred_seeds = [
            cfg
            for _, cfg in ConfigGeneration(b_silu.config_spec).seed_flat_config_pairs()
        ]
        assert any(c.config.get("tcgen05_c_stages") == 4 for c in transferred_seeds)

        # 2. Non-transcendental combine (_glu_relu) at ab_stages=4 still admits
        #    epi_n=64 when SMEM fits.
        b_relu = _glu_relu._bind_isolated((x, w0, w1))
        src_relu = b_relu.to_triton_code(cfg_silu)
        ast.parse(src_relu)
        assert "'epi_tile_n': 64" in src_relu

        # 3. tcgen05_fallback_cluster=True on dual-B (cluster_n=2) preserves
        #    all 6 fallback_ab_args (including tma_atom_b2_fb / tma_tensor_b2_fb)
        #    and compiles the host wrapper without SyntaxError.
        cfg_fb = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=2,
            tcgen05_fallback_cluster=True,
            tcgen05_persistence_model="clc_persistent",
            tcgen05_strategy="role_local_with_scheduler",
            tcgen05_warp_spec_scheduler_warps=1,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
        src_fb = b_silu.to_triton_code(cfg_fb)
        ast.parse(src_fb)
        assert "tma_atom_b2_fb" in src_fb and "tma_tensor_b2_fb" in src_fb
        ns: dict[str, object] = {}
        exec(src_fb, ns)
        kfn = ns["_helion__glu_silu"]
        out = torch.empty(512, 512, dtype=bf)
        sk = tuple(
            ("tensor", str(t.dtype), t.ndim, tuple(t.shape), tuple(t.stride()), 16)
            for t in (x, w0, w1, out)
        )
        cute_launcher._create_cute_wrapper(kfn, sk, (32, 6, 1))


def test_dual_b_wave_balance_seeds_and_split_k_refusal() -> None:
    """Verify [256, 64, 128] wave-balance seeding on underfilled 2-CTA dual-B
    grids (both M <= 512 and M > 512), absence on full-wave grids, codegen of
    the bn=64 fallback-cluster seed, and refusal/repair of persistent and
    cluster split-K on dual-B."""
    bf = torch.bfloat16
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        # 1. Underfilled M=256, K=4096, N=14336 (112 pairs < 2*76 SM pairs):
        #    seeds [256, 64, 128] cn=1 static/CLC and cn=2 CLC fallback_cluster,
        #    and the bn=64 fallback-cluster seed renders cleanly.
        b_m256 = _glu_silu._bind_isolated(
            (
                torch.empty(256, 4096, dtype=bf),
                torch.empty(14336, 4096, dtype=bf),
                torch.empty(14336, 4096, dtype=bf),
            )
        )
        m256_seeds = list(b_m256.config_spec.compiler_seed_configs)
        assert any(
            s.config.get("block_sizes") == [256, 64, 128]
            and s.config.get("tcgen05_cluster_n") == 1
            and s.config.get("tcgen05_persistence_model") == "clc_persistent"
            for s in m256_seeds
        )
        fb_seeds = [
            s
            for s in m256_seeds
            if s.config.get("block_sizes") == [256, 64, 128]
            and s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_fallback_cluster") is True
        ]
        assert fb_seeds
        src_fb64 = b_m256.to_triton_code(fb_seeds[0])
        ast.parse(src_fb64)
        assert "tma_atom_b2_fb" in src_fb64

        # 2. Underfilled M > 512 case (M=4096, K=512, N=1024: 128 pairs < 2*76)
        #    exercises the pairs_128 < 2 * sm_pairs wave-balance condition.
        b_narrow_n = _glu_silu._bind_isolated(
            (
                torch.empty(4096, 512, dtype=bf),
                torch.empty(1024, 512, dtype=bf),
                torch.empty(1024, 512, dtype=bf),
            )
        )
        assert any(
            s.config.get("block_sizes") == [256, 64, 128]
            and s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_fallback_cluster") is True
            for s in b_narrow_n.config_spec.compiler_seed_configs
        )

        # 3. Negative case: well-filled M=4096, K=4096, N=14336 (1792 pairs >= 2*76)
        #    emits no [256, 64, 128] wave-balance seed.
        b_large = _glu_silu._bind_isolated(
            (
                torch.empty(4096, 4096, dtype=bf),
                torch.empty(14336, 4096, dtype=bf),
                torch.empty(14336, 4096, dtype=bf),
            )
        )
        assert not any(
            s.config.get("block_sizes") == [256, 64, 128]
            for s in b_large.config_spec.compiler_seed_configs
        )

        # 4. Persistent split-K (cn=1), 4-CTA cluster split-K (cn=2), and 1-CTA
        #    cluster split-K on dual-B are all refused under strict normalize and
        #    repaired to tcgen05_split_k=1 under _fix_invalid=True (autotuner polish).
        for bad_cfg in (
            {
                "block_sizes": [256, 128, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 6,
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_split_k": 2,
            },
            {
                "block_sizes": [256, 128, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 2,
                "tcgen05_ab_stages": 2,
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_split_k": 2,
            },
            {
                "block_sizes": [128, 128, 64],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 2,
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_split_k": 2,
                "tcgen05_split_k_cluster": True,
            },
        ):
            with pytest.raises(helion.exc.InvalidConfig, match="dual-B"):
                b_m256.config_spec.normalize(dict(bad_cfg))
            repaired = dict(bad_cfg)
            b_m256.config_spec.normalize(repaired, _fix_invalid=True)
            assert repaired.get("tcgen05_split_k", 1) == 1


@pytest.mark.cuda
def test_dual_b_fallback_cluster_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    torch.manual_seed(0)
    bf = torch.bfloat16
    x = torch.randn(512, 256, dtype=bf, device=DEVICE) * 0.2
    w0 = torch.randn(512, 256, dtype=bf, device=DEVICE) * 0.2
    w1 = torch.randn(512, 256, dtype=bf, device=DEVICE) * 0.2

    cfg_fb = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_fallback_cluster=True,
        tcgen05_persistence_model="clc_persistent",
        tcgen05_strategy="role_local_with_scheduler",
        tcgen05_warp_spec_scheduler_warps=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=4,
        tcgen05_acc_stages=2,
    )
    k_fb = helion.kernel(_glu_silu.fn, config=cfg_fb, static_shapes=True)
    out_fb = k_fb(x, w0, w1)
    ref_fb, _, _ = _ref_glu(x, w0, w1, "silu")
    torch.testing.assert_close(out_fb, ref_fb, atol=2e-2, rtol=1e-2)


@pytest.mark.cuda
def test_bf16_roundtrip_f32x2_bit_exact_sm100() -> None:
    """Compare packed bf16_roundtrip_f32x2 directly against CuTe's scalar
    TensorSSA.to(BFloat16).to(Float32) bit-for-bit (including NaN/sNaN payloads)
    inside the same SM100 kernel."""
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    import cutlass
    import cutlass.cute as cute

    from helion._compiler.cute.epilogue_helpers import bf16_roundtrip_f32x2

    @cute.kernel
    def _check_bf16_rt(inp, out_packed, out_scalar):  # type: ignore[no-untyped-def]
        tidx = cute.arch.thread_idx()[0]
        base = tidx * cutlass.Int32(8)
        r_in = cute.make_rmem_tensor((8,), cutlass.Float32)
        for j in cutlass.range_constexpr(8):
            r_in[j] = inp[base + cutlass.Int32(j)]
        v_in = r_in.load()
        v_packed = bf16_roundtrip_f32x2(v_in)
        v_scalar = v_in.to(cutlass.BFloat16).to(cutlass.Float32)
        r_p = cute.make_rmem_tensor((8,), cutlass.Float32)
        r_s = cute.make_rmem_tensor((8,), cutlass.Float32)
        r_p.store(v_packed)
        r_s.store(v_scalar)
        for j in cutlass.range_constexpr(8):
            out_packed[base + cutlass.Int32(j)] = r_p[j]
            out_scalar[base + cutlass.Int32(j)] = r_s[j]

    @cute.jit
    def _launch_bf16_rt(inp, out_packed, out_scalar):  # type: ignore[no-untyped-def]
        _check_bf16_rt(inp, out_packed, out_scalar).launch(
            grid=(1, 1, 1), block=(128, 1, 1)
        )

    edge_bits = torch.tensor(
        [
            0x00000000,  # +0.0
            0x80000000,  # -0.0
            0x3F808000,  # 1.0 + 2^-8 (exact tie to even -> 1.0)
            0x3F818000,  # 1.0 + 3*2^-8 (exact tie to even -> 1.0 + 2^-6)
            0xBF808000,  # -1.0 - 2^-8
            0xBF818000,  # -1.0 - 3*2^-8
            0x00800000,  # min normal fp32
            0x00010000,  # subnormal fp32
            0x80010000,  # negative subnormal fp32
            0x7F7F0000,  # max finite bf16
            0x7F7F8000,  # rounds to +inf in bf16
            0xFF7F8000,  # rounds to -inf in bf16
            0x7F800000,  # +inf
            0xFF800000,  # -inf
            0x7FC00000,  # +qNaN
            0xFFC00000,  # -qNaN
            0x7F800001,  # +sNaN
            0xFF800001,  # -sNaN
            0x7FC12345,  # qNaN with payload
            0x7F812345,  # sNaN with payload
        ],
        dtype=torch.uint32,
        device=DEVICE,
    ).view(torch.float32)
    torch.manual_seed(0)
    rand = (
        torch.randn(1024 - edge_bits.numel(), dtype=torch.float32, device=DEVICE) * 1e3
    )
    vals = torch.cat([edge_bits, rand]).contiguous()
    got_packed = torch.empty_like(vals)
    got_scalar = torch.empty_like(vals)
    _launch_bf16_rt(
        cute.runtime.from_dlpack(vals),
        cute.runtime.from_dlpack(got_packed),
        cute.runtime.from_dlpack(got_scalar),
    )
    torch.cuda.synchronize()
    # Exact bit equality against CuTe's scalar cast across every element (NaNs included).
    assert torch.equal(got_packed.view(torch.int32), got_scalar.view(torch.int32))
    # And exact bit equality against PyTorch for all non-NaN elements.
    expected = vals.to(torch.bfloat16).to(torch.float32)
    not_nan = ~torch.isnan(expected)
    assert torch.equal(
        got_packed[not_nan].view(torch.int32), expected[not_nan].view(torch.int32)
    )
    assert torch.equal(torch.isnan(got_packed), torch.isnan(expected))


def test_dual_b_swapped_fp32_smem_cap_strict_c4_and_chunk_scalar_readonly() -> None:
    """Verify (1) swapped dual-B with FP32 output never budgets > device SMEM,
    (2) strict normalization validates tcgen05_c_stages=4 on pure-combined dual-B,
    and (3) chunk pre-activation chains reject mutated runtime scalars."""
    from helion._compiler.cute.tcgen05_config import smem as tc_smem

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def _glu_fp32_out(
        x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        i = wg.size(0)
        out = torch.empty([m, i], dtype=torch.float32, device=x.device)
        for tm, ti in hl.tile([m, i]):
            ag = hl.zeros([tm, ti], dtype=torch.float32)
            au = hl.zeros([tm, ti], dtype=torch.float32)
            for tk in hl.tile(k):
                xv = x[tm, tk]
                ag = torch.addmm(ag, xv, wg[ti, tk].T)
                au = torch.addmm(au, xv, wu[ti, tk].T)
            out[tm, ti] = F.silu(ag) * au
        return out

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def _glu_chunk_mutated_scalar(
        x: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        s: torch.Tensor,
        y_chunk: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        m, k = x.size()
        i = wg.size(0)
        for tm, ti in hl.tile([m, i]):
            ag = hl.zeros([tm, ti], dtype=torch.float32)
            au = hl.zeros([tm, ti], dtype=torch.float32)
            for tk in hl.tile(k):
                xv = x[tm, tk]
                ag = torch.addmm(ag, xv, wg[ti, tk].T)
                au = torch.addmm(au, xv, wu[ti, tk].T)
            sv = s[()]
            y_chunk[tm, 0, ti] = (ag * sv).to(y_chunk.dtype)
            y_chunk[tm, 1, ti] = (au * sv).to(y_chunk.dtype)
            out[tm, ti] = (F.silu(ag) * au).to(out.dtype)
        for idx in hl.tile(1):
            s[idx] = 2.0
        return out

    with gb300_target(), forbid_cuda_work():
        # 1. Swapped dual-B FP32 output [128, 8, 64] must stay within 232,448 B SMEM.
        b_sw = _glu_fp32_out._bind_isolated(
            (
                torch.empty((8, 512), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
            )
        )
        tc_sw = b_sw.config_spec._cute_tcgen05_config
        assert tc_sw.dual_b_count == 2 and tc_sw.swap_ab
        max_ab = tc_smem.max_ab_stages_that_fit(tc_sw, bm=128, bn=8, bk=64, cluster_m=1)
        assert max_ab <= 6

        # 2. Strict normalization rejects c_stages=4 on overflowing 1-CTA FP32 dual-B
        #    and on swapped dual-B.
        b_pl = _glu_fp32_out._bind_isolated(
            (
                torch.empty((512, 512), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
            )
        )
        bad_c4 = dict(b_pl.config_spec.default_config().config) | {
            "block_sizes": [128, 64, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 6,
            "tcgen05_c_stages": 4,
        }
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_c_stages > 2"):
            b_pl.config_spec.normalize(dict(bad_c4), _fix_invalid=False)
        sw_c4 = dict(b_sw.config_spec.default_config().config) | {
            "block_sizes": [8, 128, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 4,
            "tcgen05_c_stages": 4,
        }
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_c_stages > 2"):
            b_sw.config_spec.normalize(dict(sw_c4), _fix_invalid=False)

        # 3. Chunk pre-activation chain referencing a mutated scalar must decline dual-B.
        b_mut = _glu_chunk_mutated_scalar._bind_isolated(
            (
                torch.empty((256, 512), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
                torch.empty((1,), dtype=torch.float32),
                torch.empty((256, 2, 512), dtype=torch.bfloat16),
                torch.empty((256, 512), dtype=torch.bfloat16),
            )
        )
        assert b_mut.config_spec._cute_tcgen05_config.dual_b_count == 1


@helion.kernel(static_shapes=True, autotune_effort="none", fast_math=True)
def _glu_silu_beside_a_matrix(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    n = wg.size(0)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        gate = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        up = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            rows = x[tile_m, tile_k]
            gate = torch.addmm(gate, rows, wg[tile_n, tile_k].T)
            up = torch.addmm(up, rows, wu[tile_n, tile_k].T)
        gate = gate + bias[tile_n].to(torch.float32)
        res = residual[tile_m, tile_n].to(torch.float32)
        out[tile_m, tile_n] = (F.silu(gate) * up + res).to(x.dtype)
    return out


# Outputs whose rows or columns end inside a tile, the tile and the CTAs of a seed, and
# how a thread loads what it has of a row: eight columns, or two of a tile of 64 rows.
TILES_BESIDE_A_MATRIX = {
    "one CTA": (1000, 1000, [128, 64, 64], 1, "LDG.E.128"),
    "a pair": (512, 1000, [256, 128, 64], 2, "LDG.E.128"),
    "a pair of 128 rows": (100, 1000, [128, 64, 64], 2, "LDG.E.128"),
    "one CTA of 64 rows": (100, 1000, [64, 64, 64], 1, "LDG.E"),
}


def _seed_beside_a_matrix(bound: BoundKernel, name: str) -> helion.Config:
    _, _, tile, ctas, _ = TILES_BESIDE_A_MATRIX[name]
    seeds = [
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.block_sizes == tile and seed.config["tcgen05_cluster_m"] == ctas
    ]
    assert seeds, f"no seed of {tile} on {ctas} CTAs"
    return seeds[0]


@pytest.mark.parametrize("name", TILES_BESIDE_A_MATRIX)
def test_a_tile_that_an_edge_cuts_loads_a_matrix_in_packets(
    name: str, tmp_path: Path
) -> None:
    """An edge cuts the last tiles of the output. So every tile loaded bias[tile_n] and
    residual[tile_m, tile_n] two bytes at a time."""
    m, n, (rows, *_), _, load = TILES_BESIDE_A_MATRIX[name]
    x, w, residual = (
        torch.empty(size, dtype=torch.bfloat16) for size in ((m, 512), (n, 512), (m, n))
    )
    args = x, w, torch.empty_like(w), residual[0].clone(), residual
    with gb300_target(), forbid_cuda_work():
        bound = _glu_silu_beside_a_matrix._bind_isolated(args)
        code = bound.to_code(_seed_beside_a_matrix(bound, name))
    # Each of the two has packets, and single elements for a subtile that is cut. The
    # rows are asked for only if they cut a tile.
    whole = rf"if (.* < cutlass\.Int32\({n}\)):\n *cute\.autovec_copy\("
    tests = re.findall(whole, code)
    assert len(tests) == 2
    assert sum(" and " in test for test in tests) == (m % rows != 0)
    assert code.count("for _aux_k in cutlass.range_constexpr(") == 2
    skip_unless_nvdisasm_runs()
    sass = compile_offline(bound, args, code, tmp_path).sass
    assert sass is not None
    assert re.findall(r"\bLDG\.\S+", sass).count(load) >= 4


@pytest.mark.cuda
@pytest.mark.parametrize("name", TILES_BESIDE_A_MATRIX)
def test_a_matrix_beside_tiles_that_an_edge_cuts_sm100(name: str) -> None:
    require_blackwell_tcgen05_runtime()
    (m, n, *_), k = TILES_BESIDE_A_MATRIX[name], 512
    x = torch.randn(m, k, device=DEVICE).bfloat16()
    wg, wu = (torch.randn(n, k, device=DEVICE).bfloat16() / 16 for _ in range(2))
    # (its rows are 1088 elements apart)
    residual = torch.randn(m, 1088, device=DEVICE).bfloat16()[:, :n]
    bias = torch.randn(n, device=DEVICE).bfloat16()
    args = x, wg, wu, bias, residual
    gate, up = (x.float() @ w.float().T for w in (wg, wu))
    want = (F.silu(gate + bias.float()) * up + residual.float()).bfloat16()
    bound = _glu_silu_beside_a_matrix._bind_isolated(args)
    kernel = bound.compile_config(_seed_beside_a_matrix(bound, name))
    torch.testing.assert_close(kernel(*args), want, rtol=0.02, atol=0.02)
