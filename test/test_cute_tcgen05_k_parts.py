"""Tests for sequential K-loop (K-parts) tcgen05 accumulation.

Covers CPU codegen and normalization invariants (3-part K-major, 2-part
MN-major, short-rank LoRA ``r < bk`` in both loop orders, swapped 1-CTA decode,
general ``pointwise_epilogue`` ``silu + bias + clamp``, FP8 ``hl.dot``,
partial-N persistent repair fixed point, and decline invariants for observed
intermediate sums, non-zero init, mismatched majorities/dtypes, intervening
stores, and unaligned strides) plus SM10x hardware numerical verification.
"""

from __future__ import annotations

import ast

import pytest
import torch
from torch._inductor.codecache import PyCodeCache
import torch.nn.functional as F

import helion
from helion import exc
from helion._compiler.cute import merged_roots
from helion._compiler.cute.autotune.heuristics.cute_materialized import (
    CuteMaterializedMmaHeuristic,
)
from helion._compiler.cute.tcgen05_config import seeds as tc_seeds
from helion._compiler.cute.tcgen05_config import smem as tc_smem
from helion._compiler.cute.tcgen05_schedule_facts import analyze_native_gemm
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import stage_sources
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ksum3_nk(
    a0: torch.Tensor,
    w0: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
    a2: torch.Tensor,
    w2: torch.Tensor,
) -> torch.Tensor:
    m, n = a0.size(0), w0.size(0)
    y = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = torch.addmm(acc, a0[tile_m, tile_k], w0[tile_n, tile_k].T)
        for tile_k in hl.tile(a1.size(1)):
            acc = torch.addmm(acc, a1[tile_m, tile_k], w1[tile_n, tile_k].T)
        for tile_k in hl.tile(a2.size(1)):
            acc = torch.addmm(acc, a2[tile_m, tile_k], w2[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(a0.dtype)
    return y


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ksum2_nk(
    a0: torch.Tensor,
    w0: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
) -> torch.Tensor:
    m, n = a0.size(0), w0.size(0)
    y = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = torch.addmm(acc, a0[tile_m, tile_k], w0[tile_n, tile_k].T)
        for tile_k in hl.tile(a1.size(1)):
            acc = torch.addmm(acc, a1[tile_m, tile_k], w1[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(a0.dtype)
    return y


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ksum2_kn(
    a0: torch.Tensor,
    w0: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
) -> torch.Tensor:
    m, n = a0.size(0), w0.size(1)
    y = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = torch.addmm(acc, a0[tile_m, tile_k], w0[tile_k, tile_n])
        for tile_k in hl.tile(a1.size(1)):
            acc = torch.addmm(acc, a1[tile_m, tile_k], w1[tile_k, tile_n])
        y[tile_m, tile_n] = acc.to(a0.dtype)
    return y


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ksum2_general_epilogue(
    a0: torch.Tensor,
    w0: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    m, n = a0.size(0), w0.size(0)
    y = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = torch.addmm(acc, a0[tile_m, tile_k], w0[tile_n, tile_k].T)
        for tile_k in hl.tile(a1.size(1)):
            acc = torch.addmm(acc, a1[tile_m, tile_k], w1[tile_n, tile_k].T)
        v = F.silu(acc + bias[tile_n])
        y[tile_m, tile_n] = torch.clamp(v, min=-5.0, max=5.0).to(a0.dtype)
    return y


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ksum2_fp8_dot(
    a0: torch.Tensor,
    w0: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
) -> torch.Tensor:
    m, n = a0.size(0), w0.size(0)
    y = torch.empty([m, n], dtype=torch.bfloat16, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = hl.dot(a0[tile_m, tile_k], w0[tile_n, tile_k].T, acc=acc)
        for tile_k in hl.tile(a1.size(1)):
            acc = hl.dot(a1[tile_m, tile_k], w1[tile_n, tile_k].T, acc=acc)
        y[tile_m, tile_n] = acc.to(torch.bfloat16)
    return y


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ksum2_observed_intermediate(
    a0: torch.Tensor,
    w0: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = a0.size(0), w0.size(0)
    mid = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    y = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = torch.addmm(acc, a0[tile_m, tile_k], w0[tile_n, tile_k].T)
        mid[tile_m, tile_n] = acc.to(a0.dtype)
        for tile_k in hl.tile(a1.size(1)):
            acc = torch.addmm(acc, a1[tile_m, tile_k], w1[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(a0.dtype)
    return mid, y


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ksum2_nonzero_init(
    a0: torch.Tensor,
    w0: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
) -> torch.Tensor:
    m, n = a0.size(0), w0.size(0)
    y = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.full([tile_m, tile_n], 1.0, dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = torch.addmm(acc, a0[tile_m, tile_k], w0[tile_n, tile_k].T)
        for tile_k in hl.tile(a1.size(1)):
            acc = torch.addmm(acc, a1[tile_m, tile_k], w1[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(a0.dtype)
    return y


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ksum2_mixed_major(
    a0: torch.Tensor,
    w0_nk: torch.Tensor,
    a1: torch.Tensor,
    w1_kn: torch.Tensor,
) -> torch.Tensor:
    m, n = a0.size(0), w0_nk.size(0)
    y = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = torch.addmm(acc, a0[tile_m, tile_k], w0_nk[tile_n, tile_k].T)
        for tile_k in hl.tile(a1.size(1)):
            acc = torch.addmm(acc, a1[tile_m, tile_k], w1_kn[tile_k, tile_n])
        y[tile_m, tile_n] = acc.to(a0.dtype)
    return y


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ksum2_intervening_store(
    a0: torch.Tensor,
    w0: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = a0.size(0), w0.size(0)
    flag = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    y = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = torch.addmm(acc, a0[tile_m, tile_k], w0[tile_n, tile_k].T)
        flag[tile_m, tile_n] = hl.zeros([tile_m, tile_n], dtype=a0.dtype)
        for tile_k in hl.tile(a1.size(1)):
            acc = torch.addmm(acc, a1[tile_m, tile_k], w1[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(a0.dtype)
    return flag, y


@helion.kernel(static_shapes=True, autotune_effort="none")
def _ksum2_then_independent_seeded(
    a0: torch.Tensor,
    w0: torch.Tensor,
    a1: torch.Tensor,
    w1: torch.Tensor,
    a2: torch.Tensor,
    w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = a0.size(0), w0.size(0)
    y0 = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    y1 = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = torch.addmm(acc, a0[tile_m, tile_k], w0[tile_n, tile_k].T)
        for tile_k in hl.tile(a1.size(1)):
            acc = torch.addmm(acc, a1[tile_m, tile_k], w1[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc.to(a0.dtype)
        acc2 = hl.full([tile_m, tile_n], 1.0, dtype=torch.float32)
        for tile_k in hl.tile(a2.size(1)):
            acc2 = torch.addmm(acc2, a2[tile_m, tile_k], w2[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc2.to(a0.dtype)
    return y0, y1


@helion.kernel(static_shapes=True, autotune_effort="none")
def _barrier_two_grid_lora(
    x: torch.Tensor,
    a_mat: torch.Tensor,
    w: torch.Tensor,
    b_mat: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    r = a_mat.size(0)
    n = w.size(0)
    t = torch.empty([m, r], dtype=x.dtype, device=x.device)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm0, tr0 in hl.tile([m, r]):
        acc0 = hl.zeros([tm0, tr0], dtype=torch.float32)
        for tk0 in hl.tile(k):
            acc0 = torch.addmm(acc0, x[tm0, tk0], a_mat[tr0, tk0].T)
        t[tm0, tr0] = acc0.to(x.dtype)
    hl.barrier()
    for tm1, tn1 in hl.tile([m, n]):
        acc = hl.zeros([tm1, tn1], dtype=torch.float32)
        for tk1 in hl.tile(k):
            acc = torch.addmm(acc, x[tm1, tk1], w[tn1, tk1].T)
        for tr1 in hl.tile(r):
            acc = torch.addmm(acc, t[tm1, tr1], b_mat[tn1, tr1].T)
        y[tm1, tn1] = acc.to(x.dtype)
    return y


def _render_seed(bound: object, seed_index: int = 0) -> str:
    from helion._compiler.cute.tcgen05_config import seeds as tc_seeds

    st = bound.config_spec.tcgen05  # type: ignore[attr-defined]
    seed_cfgs = tc_seeds.autotune_seed_configs(st)
    assert seed_cfgs, "expected tcgen05 compiler seeds"
    cfg = dict(bound.config_spec.default_config().config) | dict(  # type: ignore[attr-defined]
        seed_cfgs[seed_index].config
    )
    bound.config_spec.normalize(cfg, _fix_invalid=True)  # type: ignore[attr-defined]
    bound.config_spec.normalize(cfg, _fix_invalid=False)  # type: ignore[attr-defined]
    src = bound.to_triton_code(helion.Config(**cfg))  # type: ignore[attr-defined]
    ast.parse(src)
    return src


def test_k_parts_codegen_and_epilogues() -> None:
    """CPU codegen and normalization fixed-point invariants for sequential
    K-loop accumulation across layouts, short ranks, swap-AB, epilogues, and
    output-edge shapes."""
    with gb300_target(), forbid_cuda_work():
        # 1. 3-part K-major ksum: all 3 parts stream into one pipeline.
        b3 = _ksum3_nk._bind_isolated(
            (
                torch.empty(4096, 1024, dtype=torch.bfloat16),
                torch.empty(4096, 1024, dtype=torch.bfloat16),
                torch.empty(4096, 2048, dtype=torch.bfloat16),
                torch.empty(4096, 2048, dtype=torch.bfloat16),
                torch.empty(4096, 1024, dtype=torch.bfloat16),
                torch.empty(4096, 1024, dtype=torch.bfloat16),
            )
        )
        assert b3.config_spec.tcgen05.k_parts_count == 3
        src3 = _render_seed(b3, 0)
        assert (
            "_tcgen05_kp0" in src3 and "_tcgen05_kp1" in src3 and "_tcgen05_kp2" in src3
        )
        assert src3.count("cute.gemm(") == 1

        # 2. 2-part MN-major B (w_layout="kn").
        b_kn = _ksum2_kn._bind_isolated(
            (
                torch.empty(4096, 1024, dtype=torch.bfloat16),
                torch.empty(1024, 1024, dtype=torch.bfloat16),
                torch.empty(4096, 1024, dtype=torch.bfloat16),
                torch.empty(1024, 1024, dtype=torch.bfloat16),
            )
        )
        assert b_kn.config_spec.tcgen05.k_parts_count == 2
        src_kn = _render_seed(b_kn, 0)
        assert "_tcgen05_kp0" in src_kn and "_tcgen05_kp1" in src_kn

        # 3. LoRA short-rank r=8 (< bk=64) in BOTH orders (big-K first & small-r first)
        #    and decode M=16 swap-AB.
        b_lora = _ksum2_nk._bind_isolated(
            (
                torch.empty(4096, 4096, dtype=torch.bfloat16),
                torch.empty(4096, 4096, dtype=torch.bfloat16),
                torch.empty(4096, 8, dtype=torch.bfloat16),
                torch.empty(4096, 8, dtype=torch.bfloat16),
            )
        )
        assert b_lora.config_spec.tcgen05.k_parts_count == 2
        src_lora = _render_seed(b_lora, 0)
        assert "_tcgen05_kp0" in src_lora and "_tcgen05_kp1" in src_lora

        b_lora_rev = _ksum2_nk._bind_isolated(
            (
                torch.empty(4096, 16, dtype=torch.bfloat16),
                torch.empty(4096, 16, dtype=torch.bfloat16),
                torch.empty(4096, 4096, dtype=torch.bfloat16),
                torch.empty(4096, 4096, dtype=torch.bfloat16),
            )
        )
        assert b_lora_rev.config_spec.tcgen05.k_parts_count == 2
        src_rev = _render_seed(b_lora_rev, 0)
        assert "_tcgen05_kp0" in src_rev and "_tcgen05_kp1" in src_rev

        b_swap = _ksum2_nk._bind_isolated(
            (
                torch.empty(16, 4096, dtype=torch.bfloat16),
                torch.empty(4096, 4096, dtype=torch.bfloat16),
                torch.empty(16, 16, dtype=torch.bfloat16),
                torch.empty(4096, 16, dtype=torch.bfloat16),
            )
        )
        assert b_swap.config_spec.tcgen05.k_parts_count == 2
        assert b_swap.config_spec.tcgen05.swap_ab
        src_swap = _render_seed(b_swap, 0)
        assert "_tcgen05_kp0" in src_swap and "_tcgen05_kp1" in src_swap

        # 4. General pointwise_epilogue (silu + rowvec bias + clamp) & FP8 hl.dot.
        b_epi = _ksum2_general_epilogue._bind_isolated(
            (
                torch.empty(4096, 1024, dtype=torch.bfloat16),
                torch.empty(4096, 1024, dtype=torch.bfloat16),
                torch.empty(4096, 1024, dtype=torch.bfloat16),
                torch.empty(4096, 1024, dtype=torch.bfloat16),
                torch.empty(4096, dtype=torch.bfloat16),
            )
        )
        assert b_epi.config_spec.tcgen05.k_parts_count == 2
        src_epi = _render_seed(b_epi, 0)
        assert "_tcgen05_kp0" in src_epi and "cute.where" in src_epi

        b_fp8 = _ksum2_fp8_dot._bind_isolated(
            (
                torch.empty(4096, 1024, dtype=torch.float8_e4m3fn),
                torch.empty(4096, 1024, dtype=torch.float8_e4m3fn),
                torch.empty(4096, 1024, dtype=torch.float8_e4m3fn),
                torch.empty(4096, 1024, dtype=torch.float8_e4m3fn),
            )
        )
        assert b_fp8.config_spec.tcgen05.k_parts_count == 2
        src_fp8 = _render_seed(b_fp8, 0)
        assert "_tcgen05_kp0" in src_fp8 and "_tcgen05_kp1" in src_fp8
        # Non-hoisted per-tile partition path (1024x1024 clc_persistent) also
        # defines every K-part's tma_sA/tma_gA/tma_sB/tma_gB cleanly.
        b_fp8_clc = _ksum2_fp8_dot._bind_isolated(
            (
                torch.empty(1024, 1024, dtype=torch.float8_e4m3fn),
                torch.empty(1024, 1024, dtype=torch.float8_e4m3fn),
                torch.empty(1024, 512, dtype=torch.float8_e4m3fn),
                torch.empty(1024, 512, dtype=torch.float8_e4m3fn),
            )
        )
        clc_cfg = dict(b_fp8_clc.config_spec.default_config().config)
        clc_cfg.update(
            block_sizes=[256, 256, 128, 32],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=2,
            tcgen05_persistence_model="clc_persistent",
            tcgen05_warp_spec_scheduler_warps=1,
            tcgen05_ab_stages=3,
        )
        b_fp8_clc.config_spec.normalize(clc_cfg, _fix_invalid=True)
        src_clc = b_fp8_clc.to_triton_code(helion.Config(**clc_cfg))
        ast.parse(src_clc)
        assert "tma_sA_p0," in src_clc
        assert "tma_sB_p1," in src_clc
        assert "_tcgen05_kp0" in src_clc and "_tcgen05_kp1" in src_clc

        # 5. Partial-N (M=128, N=1000) & 2-CTA ragged M (M=1000, N=1024).
        b_n1000 = _ksum2_nk._bind_isolated(
            (
                torch.empty(128, 768, dtype=torch.bfloat16),
                torch.empty(1000, 768, dtype=torch.bfloat16),
                torch.empty(128, 768, dtype=torch.bfloat16),
                torch.empty(1000, 768, dtype=torch.bfloat16),
            )
        )
        assert b_n1000.config_spec.tcgen05.k_parts_count == 2
        src_n1000 = _render_seed(b_n1000, 0)
        assert "_tcgen05_kp0" in src_n1000 and "_tcgen05_kp1" in src_n1000

        b_m1000 = _ksum2_nk._bind_isolated(
            (
                torch.empty(1000, 256, dtype=torch.bfloat16),
                torch.empty(1024, 256, dtype=torch.bfloat16),
                torch.empty(1000, 128, dtype=torch.bfloat16),
                torch.empty(1024, 128, dtype=torch.bfloat16),
            )
        )
        src_m1000_2cta = b_m1000.to_triton_code(
            helion.Config(
                block_sizes=[256, 128, 64, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
            )
        )
        ast.parse(src_m1000_2cta)
        assert "_tcgen05_kp0" in src_m1000_2cta and "_tcgen05_kp1" in src_m1000_2cta


def test_k_parts_copies_carry_the_operand_l2_policies() -> None:
    """``tcgen05_l2_policy_a`` / ``_b`` ride every part's TMA copies of the
    K-parts producer loop, as they ride the copies of a single K loop: a
    config that names a policy is no twin of the plain kernel, and a side
    warp is named for no prefetch that this producer does not issue."""
    first = "_helion_tc_pro.l2_policy_evict_first()"
    last = "_helion_tc_pro.l2_policy_evict_last()"

    def copies(source: str, operand: str) -> list[str]:
        return [
            line.strip()
            for line in source.splitlines()
            if line.strip().startswith(f"cute.copy(tma_atom_{operand}_p")
        ]

    with gb300_target(), forbid_cuda_work():
        bound = _ksum2_nk._bind_isolated(
            (
                torch.empty(768, 192, dtype=torch.bfloat16),
                torch.empty(768, 192, dtype=torch.bfloat16),
                torch.empty(768, 192, dtype=torch.bfloat16),
                torch.empty(768, 192, dtype=torch.bfloat16),
            )
        )
        config = dict(bound.config_spec.default_config().config)
        plain = bound.to_code(helion.Config(**config))
        hinted = bound.to_code(
            helion.Config(
                **{
                    **config,
                    "tcgen05_l2_policy_a": "evict_last",
                    "tcgen05_l2_policy_b": "evict_first",
                }
            )
        )
    assert "_tcgen05_kp0" in plain and "cache_policy" not in plain
    assert "tcgen05_l2_warm_release" not in plain
    assert len(copies(plain, "a")) == 2 and len(copies(plain, "b")) == 2
    assert copies(hinted, "a") == [
        copy[:-1] + f", cache_policy={last})" for copy in copies(plain, "a")
    ]
    assert copies(hinted, "b") == [
        copy[:-1] + f", cache_policy={first})" for copy in copies(plain, "b")
    ]
    stripped = hinted.replace(f", cache_policy={last}", "")
    assert stripped.replace(f", cache_policy={first}", "") == plain


def test_k_parts_decline_and_fallback_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decline invariants, strict config compatibility, and fallback safety
    when sequential K-parts cannot fuse."""
    with gb300_target(), forbid_cuda_work():
        # 1. Structural matcher declines: observed intermediate sum, non-zero
        #    init, mixed B majorities, dtype mismatch, intervening store, and
        #    unaligned K-major stride (r=4 BF16 = 8B).
        for fn, args in (
            (
                _ksum2_observed_intermediate,
                (
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                ),
            ),
            (
                _ksum2_nonzero_init,
                (
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                ),
            ),
            (
                _ksum2_mixed_major,
                (
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                ),
            ),
            (
                _ksum2_intervening_store,
                (
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                ),
            ),
            (
                _ksum2_then_independent_seeded,
                (
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                ),
            ),
            (
                _ksum2_nk,
                (
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.float16),
                    torch.empty(256, 256, dtype=torch.float16),
                ),
            ),
            (
                _ksum2_nk,
                (
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 256, dtype=torch.bfloat16),
                    torch.empty(256, 4, dtype=torch.bfloat16),
                    torch.empty(256, 4, dtype=torch.bfloat16),
                ),
            ),
        ):
            b_bad = fn._bind_isolated(args)
            assert b_bad.config_spec.tcgen05.k_parts_count == 1
            src_bad = b_bad.to_triton_code(b_bad.config_spec.default_config())
            ast.parse(src_bad)
            assert "_tcgen05_kp0" not in src_bad

        # 2. Config/runtime declines never absorb earlier K-loops, never hit
        #    AssertionError, and pass explicit strict normalization.
        std_args = (
            torch.empty(256, 256, dtype=torch.bfloat16),
            torch.empty(256, 256, dtype=torch.bfloat16),
            torch.empty(256, 128, dtype=torch.bfloat16),
            torch.empty(256, 128, dtype=torch.bfloat16),
        )
        b_std = _ksum2_nk._bind_isolated(std_args)

        # Explicit num_threads with >32 M threads must not absorb part 0.
        for pid_type in ("persistent_interleaved", "flat"):
            src_nt = b_std.to_triton_code(
                helion.Config(
                    block_sizes=[128, 128, 64, 64],
                    num_threads=[64, 8, 1, 1],
                    pid_type=pid_type,
                )
            )
            ast.parse(src_nt)
            assert "_tcgen05_kp0" not in src_nt
            assert "a0[" in src_nt and "a1[" in src_nt

        # Epilogue warp-group count must agree with root N threads: 2 groups
        # needs 16 N threads (fuses); 8 N threads declines cleanly without
        # absorbing or raising BackendUnsupported.
        src_ewg_decline = b_std.to_triton_code(
            helion.Config(
                block_sizes=[128, 128, 64, 64],
                num_threads=[32, 8, 1, 1],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_epi_warp_groups=2,
            )
        )
        ast.parse(src_ewg_decline)
        assert "_tcgen05_kp0" not in src_ewg_decline
        src_ewg_fuse = b_std.to_triton_code(
            helion.Config(
                block_sizes=[128, 128, 64, 64],
                num_threads=[32, 16, 1, 1],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_epi_warp_groups=2,
            )
        )
        ast.parse(src_ewg_fuse)
        assert "_tcgen05_kp0" in src_ewg_fuse and "_tcgen05_kp1" in src_ewg_fuse

        # N-paired tiles (block_n=512 > 256) and non-role-local cluster_m=2
        # with cta_group="one" must decline K-parts cleanly before absorbing
        # earlier K-loops (never emitting missing B2 TMA copies).
        b_n512 = _ksum2_nk._bind_isolated(
            (
                torch.empty(512, 256, dtype=torch.bfloat16),
                torch.empty(1024, 256, dtype=torch.bfloat16),
                torch.empty(512, 256, dtype=torch.bfloat16),
                torch.empty(1024, 256, dtype=torch.bfloat16),
            )
        )
        assert b_n512.config_spec.tcgen05.k_parts_count == 2
        with pytest.raises(exc.InvalidConfig):
            b_n512.to_triton_code(
                helion.Config(
                    block_sizes=[256, 512, 64, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_cluster_m=2,
                    tcgen05_cta_group="two",
                    tcgen05_acc_stages=2,
                )
            )
        src_cm2_auto = b_n512.to_triton_code(
            helion.Config(
                block_sizes=[128, 128, 64, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=2,
                tcgen05_cta_group="auto",
            )
        )
        ast.parse(src_cm2_auto)
        assert "_tcgen05_kp0" not in src_cm2_auto

        # Declined swap-AB K-parts configs (flat and 1-CTA ragged swapped-M)
        # must decline cleanly in the original unswapped frame.
        b_sw_dec = _ksum2_nk._bind_isolated(
            (
                torch.empty(16, 256, dtype=torch.bfloat16),
                torch.empty(1000, 256, dtype=torch.bfloat16),
                torch.empty(16, 16, dtype=torch.bfloat16),
                torch.empty(1000, 16, dtype=torch.bfloat16),
            )
        )
        assert b_sw_dec.config_spec.tcgen05.swap_ab
        for sw_cfg in (
            helion.Config(block_sizes=[16, 128, 64, 16], pid_type="flat"),
            helion.Config(
                block_sizes=[16, 128, 64, 16],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
            ),
        ):
            src_sw_dec = b_sw_dec.to_triton_code(sw_cfg)
            ast.parse(src_sw_dec)
            assert "_tcgen05_kp0" not in src_sw_dec

        # Multi-root barrier kernel must not absorb part 0.
        b_bar = _barrier_two_grid_lora._bind_isolated(
            (
                torch.empty(256, 256, dtype=torch.bfloat16),
                torch.empty(64, 256, dtype=torch.bfloat16),
                torch.empty(256, 256, dtype=torch.bfloat16),
                torch.empty(256, 64, dtype=torch.bfloat16),
            )
        )
        src_bar = b_bar.to_triton_code(b_bar.config_spec.default_config())
        ast.parse(src_bar)
        assert "_tcgen05_kp0" not in src_bar

        # 1-CTA ragged M=1000 declines cleanly without absorbing.
        b_m1000 = _ksum2_nk._bind_isolated(
            (
                torch.empty(1000, 256, dtype=torch.bfloat16),
                torch.empty(1024, 256, dtype=torch.bfloat16),
                torch.empty(1000, 128, dtype=torch.bfloat16),
                torch.empty(1024, 128, dtype=torch.bfloat16),
            )
        )
        src_m1000_1cta = b_m1000.to_triton_code(
            helion.Config(
                block_sizes=[128, 128, 64, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
            )
        )
        ast.parse(src_m1000_1cta)
        assert "_tcgen05_kp0" not in src_m1000_1cta

        # tcgen05_warp_spec_ab_load_warps=2: search repairs to 1; explicit
        # config declines cleanly without AssertionError.
        cfg_lw2 = dict(b_std.config_spec.default_config().config) | {
            "tcgen05_warp_spec_ab_load_warps": 2
        }
        b_std.config_spec.normalize(cfg_lw2, _fix_invalid=True)
        assert cfg_lw2.get("tcgen05_warp_spec_ab_load_warps", 1) == 1
        src_lw2 = b_std.to_triton_code(
            helion.Config(
                block_sizes=[128, 128, 64, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=4,
                tcgen05_warp_spec_ab_load_warps=2,
            )
        )
        ast.parse(src_lw2)
        assert "_tcgen05_kp0" not in src_lw2

        # Explicit flat config passes strict normalization (_fix_invalid=False).
        cfg_flat: dict[str, object] = {
            "block_sizes": [128, 128, 64, 64],
            "pid_type": "flat",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
        }
        b_std.config_spec.normalize(cfg_flat, _fix_invalid=False)
        src_flat = b_std.to_triton_code(helion.Config(**cfg_flat))
        ast.parse(src_flat)
        assert "_tcgen05_kp0" not in src_flat

        # Forced non-tcgen05 MMA impl keeps non-K-parts MMA lowering intact.
        monkeypatch.setenv("HELION_CUTE_MMA_IMPL", "warp")
        b_warp = _ksum2_nk._bind_isolated(std_args)
        src_warp = b_warp.to_triton_code(
            helion.Config(block_sizes=[16, 16, 16, 16], pid_type="flat")
        )
        ast.parse(src_warp)
        assert "_tcgen05_kp0" not in src_warp
        assert "cute.gemm(" in src_warp


@helion.kernel(static_shapes=True, autotune_effort="none")
def _dual_bwd_multi_root(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    dg: torch.Tensor,
    du: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, h = x.size()
    inter = wg.size(0)
    dx = torch.empty([m, h], dtype=x.dtype, device=x.device)
    dwg = torch.empty([inter, h], dtype=x.dtype, device=x.device)
    dwu = torch.empty([inter, h], dtype=x.dtype, device=x.device)
    for tile_m, tile_h in hl.tile([m, h]):
        acc = hl.zeros([tile_m, tile_h], dtype=torch.float32)
        for tile_i in hl.tile(inter):
            acc = torch.addmm(acc, dg[tile_m, tile_i], wg[tile_i, tile_h])
        for tile_i in hl.tile(inter):
            acc = torch.addmm(acc, du[tile_m, tile_i], wu[tile_i, tile_h])
        dx[tile_m, tile_h] = acc.to(x.dtype)
    for tile_i, tile_h in hl.tile([inter, h]):
        acc = hl.zeros([tile_i, tile_h], dtype=torch.float32)
        for tile_mk in hl.tile(m):
            acc = torch.addmm(acc, dg[tile_mk, tile_i].T, x[tile_mk, tile_h])
        dwg[tile_i, tile_h] = acc.to(x.dtype)
    for tile_i, tile_h in hl.tile([inter, h]):
        acc = hl.zeros([tile_i, tile_h], dtype=torch.float32)
        for tile_mk in hl.tile(m):
            acc = torch.addmm(acc, du[tile_mk, tile_i].T, x[tile_mk, tile_h])
        dwu[tile_i, tile_h] = acc.to(x.dtype)
    return dx, dwg, dwu


@helion.kernel(static_shapes=True, autotune_effort="none")
def _two_k_parts_roots(
    a0: torch.Tensor,
    b0: torch.Tensor,
    a1: torch.Tensor,
    b1: torch.Tensor,
    c0: torch.Tensor,
    d0: torch.Tensor,
    c1: torch.Tensor,
    d1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = a0.size(0), b0.size(1)
    y0 = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    y1 = torch.empty([m, n], dtype=a0.dtype, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a0.size(1)):
            acc = torch.addmm(acc, a0[tile_m, tile_k], b0[tile_k, tile_n])
        for tile_k in hl.tile(a1.size(1)):
            acc = torch.addmm(acc, a1[tile_m, tile_k], b1[tile_k, tile_n])
        y0[tile_m, tile_n] = acc.to(a0.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(c0.size(1)):
            acc = torch.addmm(acc, c0[tile_m, tile_k], d0[tile_k, tile_n])
        for tile_k in hl.tile(c1.size(1)):
            acc = torch.addmm(acc, c1[tile_m, tile_k], d1[tile_k, tile_n])
        y1[tile_m, tile_n] = acc.to(a0.dtype)
    return y0, y1


@helion.kernel(static_shapes=True, autotune_effort="none")
def _two_products_and_the_first(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = a.size(0), b.size(1)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    first = torch.empty_like(out)
    for i, j in hl.tile([m, n]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        for k in hl.tile(c.size(1)):
            acc = torch.addmm(acc, c[i, k], d[k, j])
        out[i, j] = acc.to(a.dtype)
    for i, j in hl.tile([m, n]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        first[i, j] = acc.to(a.dtype)
    return out, first


# 64 threads along M, more than one tcgen05 warp per row, and 16-deep K tiles.
_WIDE_M_CONFIG = helion.Config(block_sizes=[64, 16, 16, 16, 64, 16, 16])


def test_second_k_loop_on_a_wide_m_grid_reads_every_lane() -> None:
    with gb300_target(), forbid_cuda_work():
        args = tuple(
            torch.empty(shape, dtype=torch.bfloat16)
            for shape in ((64, 32), (32, 16)) * 2
        )
        bound = _two_products_and_the_first._bind_isolated(args)
        first, _ = stage_sources(bound.to_code(_WIDE_M_CONFIG))
        # The second loop used to run `indices_3 = tile_offset_3` and one
        # multiply for a tile of 16 elements.
        assert "for lane_2 in range(16):" in first
        second = first.split("for tile_offset_3 in range(")[1]
        assert "for _k in range(16):" in second
        assert "cute.gemm(tiled_mma, acc_frag, rA, rB, acc_frag)" in second


@pytest.mark.cuda
def test_second_k_loop_on_a_wide_m_grid_adds_every_product() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")
    a = torch.zeros((64, 32), dtype=torch.bfloat16, device=DEVICE)
    b = torch.zeros((32, 16), dtype=torch.bfloat16, device=DEVICE)
    c, d = torch.zeros_like(a), torch.zeros_like(b)
    a[:, 0], b[0, :] = 1, 2
    c[:, 1], d[1, :] = 1, 1
    c[:, 31], d[31, :] = 1, 4
    bound = _two_products_and_the_first._bind_isolated((a, b, c, d))
    result, first = bound.compile_config(_WIDE_M_CONFIG)(a, b, c, d)
    torch.testing.assert_close(first, a @ b, atol=0, rtol=0)
    torch.testing.assert_close(result, a @ b + c @ d, atol=0, rtol=0)


def test_multi_root_k_parts_merged_codegen() -> None:
    """Multi-root kernels mixing sequential K-parts and plain GEMM roots admit
    per-region persistent launches, flat-inherit fallback, and single-launch
    merged tcgen05 codegen (both static persistent and CLC), with
    longest-total-K-first scheduling, remapped K-parts TMA member indices,
    and split-K/M-pair/side-effect safety guards."""
    with gb300_target(), forbid_cuda_work():
        # 1. Long K-parts root (2*I = 16384 > M = 1024): search, seeds, merged
        #    static & CLC, unmerged, flat-inherit fallback, and member-index
        #    remapping.
        m1, h1, i1 = 1024, 2048, 8192
        args1 = (
            torch.empty(m1, h1, dtype=torch.bfloat16),
            torch.empty(i1, h1, dtype=torch.bfloat16),
            torch.empty(i1, h1, dtype=torch.bfloat16),
            torch.empty(m1, i1, dtype=torch.bfloat16),
            torch.empty(m1, i1, dtype=torch.bfloat16),
        )
        b1 = _dual_bwd_multi_root._bind_isolated(args1)
        tc1 = b1.config_spec.tcgen05
        assert tc1.search_enabled
        assert tc1.region_merge_search_enabled
        assert tc1.materialized_matmul_k_parts == (2, 1, 1)
        assert tc1.materialized_matmul_k_part_sizes == ((i1, i1), (m1,), (m1,))
        assert tc1.materialized_matmul_k_totals == (2 * i1, m1, m1)

        seeds1 = CuteMaterializedMmaHeuristic.get_seed_configs(
            b1.env, b1.host_function.device_ir
        )
        static_seed = next(
            s
            for s in seeds1
            if s.config.get("tcgen05_merge_roots") is True
            and "persistent_clc" not in (s.config.get("tcgen05_region_pid_types") or [])
        )
        clc_seed = next(
            s
            for s in seeds1
            if s.config.get("tcgen05_merge_roots") is True
            and "persistent_clc" in (s.config.get("tcgen05_region_pid_types") or [])
        )
        unmerged_seed = next(
            s
            for s in seeds1
            if not s.config.get("tcgen05_merge_roots")
            and s.config.get("tcgen05_region_pid_types") == ["persistent_blocked"] * 3
        )

        src_static = b1.to_triton_code(static_seed)
        ast.parse(src_static)
        (merged_static,) = stage_sources(src_static)
        assert "_tcgen05_kp0" in merged_static and "_tcgen05_kp1" in merged_static
        # Verify merged wrapper plans remap K-parts member indices onto the
        # merged kernel's tensor parameter list (dg/du for lhs, wg/wu for rhs).
        stage_mod = ast.parse(merged_static)
        kernel_fn = next(
            s
            for s in stage_mod.body
            if isinstance(s, ast.FunctionDef) and s.name.startswith("_helion_")
        )
        plans_assign = next(
            s
            for s in stage_mod.body
            if isinstance(s, ast.Assign)
            and isinstance(s.targets[0], ast.Attribute)
            and s.targets[0].attr == "_helion_cute_wrapper_plans"
        )
        plans = ast.literal_eval(plans_assign.value)
        kp_plan = next(p for p in plans if p.get("k_parts"))
        tensor_params = [a.arg for a in kernel_fn.args.args]
        lhs_names = {tensor_params[idx] for idx in kp_plan["lhs_member_idxs"]}
        rhs_names = {tensor_params[idx] for idx in kp_plan["rhs_member_idxs"]}
        assert lhs_names == {"dg", "du"}
        assert rhs_names == {"wg", "wu"}

        # Longest-total-K-first: 2*I=16384 > M=1024 -> dx deals in the first
        # merged tile branch (before dwg/dwu).
        tma_role_start = merged_static.index("while tcgen05_role_local_0_work_tile")
        tma_role = merged_static[tma_role_start:]
        first_branch = tma_role.split("elif tcgen05_merged_tile", 1)[0]
        assert "_tcgen05_kp0" in first_branch

        src_clc = b1.to_triton_code(clc_seed)
        ast.parse(src_clc)
        (merged_clc,) = stage_sources(src_clc)
        assert "_tcgen05_kp0" in merged_clc and "_tcgen05_kp1" in merged_clc
        assert "tcgen05_clc_initial_sched_params" in merged_clc
        assert "tcgen05_clc_throttle_barrier.arrive_and_wait()" in merged_clc
        clc_tma_start = merged_clc.index("while tcgen05_role_local_0_valid:")
        clc_tma_first = merged_clc[clc_tma_start:].split("elif tcgen05_merged_tile", 1)[
            0
        ]
        assert "_tcgen05_kp0" in clc_tma_first
        assert "tcgen05_clc_throttle_barrier.arrive()" in clc_tma_first

        src_unmerged = b1.to_triton_code(unmerged_seed)
        ast.parse(src_unmerged)
        unmerged_stages = stage_sources(src_unmerged)
        assert len(unmerged_stages) == 3
        assert (
            "_tcgen05_kp0" in unmerged_stages[0]
            and "_tcgen05_kp1" in unmerged_stages[0]
        )

        # Flat ("inherit") launch on the K-parts root declines K-parts cleanly
        # while the remaining persistent GEMM roots keep their persistent stages.
        flat_kp_cfg = dict(unmerged_seed.config) | {
            "tcgen05_region_pid_types": [
                "inherit",
                "persistent_blocked",
                "persistent_blocked",
            ],
            "tcgen05_merge_roots": False,
        }
        b1.config_spec.normalize(flat_kp_cfg, _fix_invalid=True)
        src_flat_kp = b1.to_triton_code(helion.Config(**flat_kp_cfg))
        ast.parse(src_flat_kp)
        flat_kp_stages = stage_sources(src_flat_kp)
        assert len(flat_kp_stages) == 3
        assert "_tcgen05_kp0" not in flat_kp_stages[0]

        # 2. Short K-parts root (M = 2048 > 2*I = 1024): dwg/dwu deal BEFORE dx.
        m2, h2, i2 = 2048, 512, 512
        args2 = (
            torch.empty(m2, h2, dtype=torch.bfloat16),
            torch.empty(i2, h2, dtype=torch.bfloat16),
            torch.empty(i2, h2, dtype=torch.bfloat16),
            torch.empty(m2, i2, dtype=torch.bfloat16),
            torch.empty(m2, i2, dtype=torch.bfloat16),
        )
        b2 = _dual_bwd_multi_root._bind_isolated(args2)
        assert b2.config_spec.tcgen05.materialized_matmul_k_totals == (2 * i2, m2, m2)
        seeds2 = CuteMaterializedMmaHeuristic.get_seed_configs(
            b2.env, b2.host_function.device_ir
        )
        m2_seed = next(s for s in seeds2 if s.config.get("tcgen05_merge_roots") is True)
        (merged2,) = stage_sources(b2.to_triton_code(m2_seed))
        tma2 = merged2[merged2.index("while tcgen05_role_local_0_work_tile") :]
        first_branch2, rest_branches2 = tma2.split("elif tcgen05_merged_tile", 1)
        assert "_tcgen05_kp0" not in first_branch2
        assert "_tcgen05_kp0" in rest_branches2


def test_multi_root_k_parts_merged_guards_and_fallback_codegen() -> None:
    """Multi-root K-parts safety guards: split-K/M-pair refusals, 512x256
    2x2 fallback clusters, K-parts one-CTA M-edge exclusion, two-K-parts
    merging, and side-effecting _merge_blocks refusals."""
    with gb300_target(), forbid_cuda_work():
        m1, h1, i1 = 1024, 2048, 8192
        args1 = (
            torch.empty(m1, h1, dtype=torch.bfloat16),
            torch.empty(i1, h1, dtype=torch.bfloat16),
            torch.empty(i1, h1, dtype=torch.bfloat16),
            torch.empty(m1, i1, dtype=torch.bfloat16),
            torch.empty(m1, i1, dtype=torch.bfloat16),
        )
        b1 = _dual_bwd_multi_root._bind_isolated(args1)
        seeds1 = CuteMaterializedMmaHeuristic.get_seed_configs(
            b1.env, b1.host_function.device_ir
        )
        unmerged_seed = next(
            s
            for s in seeds1
            if not s.config.get("tcgen05_merge_roots")
            and s.config.get("tcgen05_region_pid_types") == ["persistent_blocked"] * 3
        )

        # 3. Config safety: split-K is refused on K-parts roots (while remaining
        #    admissible on standard GEMM roots); M-pair (bm=512, bn=256) and
        #    2x2 fallback clusters are admitted on whole-tile K-parts roots,
        #    while narrow-N bm=512 (bn=128) and odd-N cluster_n=2 are refused
        #    strictly and repaired cleanly.
        split_bad = dict(unmerged_seed.config) | {"tcgen05_region_split_k": [2, 1, 1]}
        with pytest.raises(exc.InvalidConfig, match="K-parts"):
            b1.config_spec.normalize(dict(split_bad), _fix_invalid=False)
        b1.config_spec.normalize(split_bad, _fix_invalid=True)
        repaired_splits = split_bad.get("tcgen05_region_split_k")
        assert repaired_splits is None or repaired_splits[0] == 1  # type: ignore[index]

        split_ok = dict(unmerged_seed.config) | {"tcgen05_region_split_k": [1, 2, 1]}
        b1.config_spec.normalize(split_ok, _fix_invalid=False)
        assert split_ok["tcgen05_region_split_k"] == [1, 2, 1]

        mpair_bad = dict(unmerged_seed.config)
        bs_mpair = list(mpair_bad["block_sizes"])  # type: ignore[arg-type]
        bs_mpair[0] = 512
        bs_mpair[1] = 128
        mpair_bad["block_sizes"] = bs_mpair
        with pytest.raises(exc.InvalidConfig, match="block_m=512"):
            b1.config_spec.normalize(dict(mpair_bad), _fix_invalid=False)
        b1.config_spec.normalize(mpair_bad, _fix_invalid=True)
        assert mpair_bad["block_sizes"][0] == 256  # type: ignore[index]

        # Whole-tile M-paired 512x256x64 + cluster_n=2 + fallback_cluster on
        # multi-root dual_bwd (including K-parts region 0) seeds and renders
        # cleanly across all 3 regions.
        b_big = _dual_bwd_multi_root._bind_isolated(
            (
                torch.empty(4096, 4096, dtype=torch.bfloat16),
                torch.empty(2048, 4096, dtype=torch.bfloat16),
                torch.empty(2048, 4096, dtype=torch.bfloat16),
                torch.empty(4096, 2048, dtype=torch.bfloat16),
                torch.empty(4096, 2048, dtype=torch.bfloat16),
            )
        )
        all512_cn2 = [
            s
            for s in b_big.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("tcgen05_fallback_cluster") is True
            and s.config["block_sizes"][0] == 512
        ]
        assert len(all512_cn2) == 1
        clc_512 = dict(
            all512_cn2[0].config,
            tcgen05_region_pid_types=["persistent_clc"] * 3,
        )
        b_big.config_spec.normalize(clc_512, _fix_invalid=False)
        for seed_512 in (all512_cn2[0], helion.Config.from_dict(clc_512)):
            src_512 = b_big.to_triton_code(seed_512)
            ast.parse(src_512)
            stages_512 = stage_sources(src_512)
            assert len(stages_512) == 3
            assert all(
                "_helion_cute_fallback_cluster_shape = (2, 1, 1)" in st
                and "is_preferred_cluster((2, 2, 1))" in st
                for st in stages_512
            )
            assert "tma_sA2_p0" in stages_512[0] and "tma_sA2_p1" in stages_512[0]
            assert "_tcgen05_kp0" in stages_512[0] and "_tcgen05_kp1" in stages_512[0]

        # Merged K-parts M-paired 512x256x64 seed also renders cleanly into a
        # single merged launch carrying dual-A subtiles for the K-parts root.
        merged_512 = [
            s
            for s in b_big.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_merge_roots") is True
            and s.config["block_sizes"][0] == 512
        ]
        assert merged_512
        src_m512 = b_big.to_triton_code(merged_512[0])
        ast.parse(src_m512)
        stages_m512 = stage_sources(src_m512)
        assert len(stages_m512) == 1
        assert "tma_sA2_p0" in stages_m512[0] and "tma_sA2_p1" in stages_m512[0]
        assert "_tcgen05_kp0" in stages_m512[0] and "_tcgen05_kp1" in stages_m512[0]

        # Single-root K-parts (_ksum2_nk) also supports M-paired 512x256x64 +
        # cluster_n=2 + fallback_cluster=(2, 1, 1).
        b_single_fb = _ksum2_nk._bind_isolated(
            (
                torch.empty(1024, 512, dtype=torch.bfloat16),
                torch.empty(512, 512, dtype=torch.bfloat16),
                torch.empty(1024, 512, dtype=torch.bfloat16),
                torch.empty(512, 512, dtype=torch.bfloat16),
            )
        )
        single_fb_cfg = dict(b_single_fb.config_spec.default_config().config)
        single_fb_cfg.update(
            block_sizes=[512, 256, 64, 64],
            pid_type="persistent_interleaved",
            tcgen05_persistence_model="static_persistent",
            tcgen05_cta_group="auto",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=2,
            tcgen05_fallback_cluster=True,
            tcgen05_flat_role_coordinates=False,
            tcgen05_ab_stages=4,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
        )
        b_single_fb.config_spec.normalize(single_fb_cfg, _fix_invalid=False)
        src_single_fb = b_single_fb.to_triton_code(helion.Config(**single_fb_cfg))
        ast.parse(src_single_fb)
        assert "_helion_cute_fallback_cluster_shape = (2, 1, 1)" in src_single_fb
        assert "is_preferred_cluster((2, 2, 1))" in src_single_fb
        assert "tma_sA2_p0" in src_single_fb and "tma_sA2_p1" in src_single_fb
        assert "_tcgen05_kp0" in src_single_fb and "_tcgen05_kp1" in src_single_fb

        # Odd-N (H=768, bn=256 -> 768 % 512 != 0) refuses cluster_n=2 strictly
        # and repairs cluster_n back to 1; merged L2-grouped seeds (l2=[4,4,4])
        # are seeded when all roots have > 4 M-tiles and > 1 N-tile.
        b_odd_n = _dual_bwd_multi_root._bind_isolated(
            (
                torch.empty(4096, 768, dtype=torch.bfloat16),
                torch.empty(3072, 768, dtype=torch.bfloat16),
                torch.empty(3072, 768, dtype=torch.bfloat16),
                torch.empty(4096, 3072, dtype=torch.bfloat16),
                torch.empty(4096, 3072, dtype=torch.bfloat16),
            )
        )
        odd_n_cn2 = dict(all512_cn2[0].config)
        odd_n_cn2["block_sizes"] = [256, 256, 64, 16, 256, 256, 64, 256, 256, 64]
        odd_n_cn2["tcgen05_region_ab_stages"] = [6, 6, 6]
        with pytest.raises(exc.InvalidConfig, match="tcgen05_cluster_n=2"):
            b_odd_n.config_spec.normalize(dict(odd_n_cn2), _fix_invalid=False)
        b_odd_n.config_spec.normalize(odd_n_cn2, _fix_invalid=True)
        assert odd_n_cn2["tcgen05_cluster_n"] == 1
        assert odd_n_cn2.get("tcgen05_fallback_cluster", False) is False

        merged_l2 = [
            s
            for s in b_odd_n.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_merge_roots") is True
            and s.config.get("l2_groupings") == [4, 4, 4]
        ]
        assert merged_l2
        src_ml2 = b_odd_n.to_triton_code(merged_l2[0])
        ast.parse(src_ml2)
        assert len(stage_sources(src_ml2)) == 1

        # 4. Two K-parts roots merge cleanly when sharing bk, and refuse
        #    unequal side-effecting statements in _merge_blocks.
        args_2kp = tuple(torch.empty(512, 512, dtype=torch.bfloat16) for _ in range(8))
        b_2kp = _two_k_parts_roots._bind_isolated(args_2kp)
        assert b_2kp.config_spec.tcgen05.materialized_matmul_k_parts == (2, 2)
        seeds_2kp = CuteMaterializedMmaHeuristic.get_seed_configs(
            b_2kp.env, b_2kp.host_function.device_ir
        )
        seed_2kp = next(
            s for s in seeds_2kp if s.config.get("tcgen05_merge_roots") is True
        )
        (merged_2kp,) = stage_sources(b_2kp.to_triton_code(seed_2kp))
        ast.parse(merged_2kp)
        assert merged_2kp.count("_tcgen05_kp0") >= 2

        # _merge_blocks still refuses unequal statements with side effects.
        renames = merged_roots._Renames([{}, {}], set())
        blk0 = ast.parse("a = cutlass.Int32(1)\ncute.arch.sync_threads()").body
        blk1 = ast.parse("a = cutlass.Int32(2)").body
        with pytest.raises(merged_roots._Refused):
            merged_roots._merge_blocks([blk0, blk1], renames)

        # 5. Merged one-CTA M-edge admission must exclude ragged K-parts regions
        #    while still admitting whole K-parts beside ragged plain regions,
        #    keeping seeds and strict normalization aligned with
        #    _tcgen05_k_parts_planned.
        tc1_state = b1.config_spec._cute_tcgen05_config
        orig_shapes = tc1_state.materialized_matmul_shapes
        orig_pf = tc1_state.materialized_pipeline_facts
        try:
            tc1_state.materialized_pipeline_facts = tuple(
                pf._replace(output_column_major=True) if pf is not None else None
                for pf in orig_pf
            )
            m_edge_cfg = dict(unmerged_seed.config) | {
                "block_sizes": [128, 128, 64, 64, 128, 128, 64, 128, 128, 64],
                "tcgen05_merge_roots": True,
                "tcgen05_cta_group": "auto",
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
                "tcgen05_region_pid_types": ["persistent_blocked"] * 3,
            }
            # Positive control: region 0 (K-parts) has whole M=1024 while plain
            # regions 1-2 have ragged M=1000 -> both smem and seeds admit merge.
            tc1_state.materialized_matmul_shapes = (
                (1024, 128, 512),
                (1000, 128, 512),
                (1000, 128, 512),
            )
            assert (
                tc_smem._materialized_one_cta_stage_limits(tc1_state, m_edge_cfg)
                is not None
            )
            pos_merged = [
                s
                for s in tc_seeds.region_one_cta_seed_configs(
                    tc1_state, per_root_seeded=False, merge_seeded=False
                )
                if s.config.get("tcgen05_merge_roots") is True
            ]
            assert pos_merged

            # Negative control: region 0 (K-parts) has ragged M=1000 -> both
            # smem and seeds exclude merged one-CTA M-edge.
            tc1_state.materialized_matmul_shapes = (
                (1000, 128, 512),
                (1000, 128, 512),
                (1000, 128, 512),
            )
            assert (
                tc_smem._materialized_one_cta_stage_limits(tc1_state, m_edge_cfg)
                is None
            )
            neg_merged = [
                s
                for s in tc_seeds.region_one_cta_seed_configs(
                    tc1_state, per_root_seeded=False, merge_seeded=False
                )
                if s.config.get("tcgen05_merge_roots") is True
            ]
            assert not neg_merged
        finally:
            tc1_state.materialized_matmul_shapes = orig_shapes
            tc1_state.materialized_pipeline_facts = orig_pf


@pytest.mark.cuda
def test_multi_root_k_parts_merged_static_and_clc_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")

    torch.manual_seed(11)
    m, h, inter = 512, 512, 1024
    x = torch.randn(m, h, dtype=torch.bfloat16, device=DEVICE) * 0.1
    wg = torch.randn(inter, h, dtype=torch.bfloat16, device=DEVICE) * 0.1
    wu = torch.randn(inter, h, dtype=torch.bfloat16, device=DEVICE) * 0.1
    dg = torch.randn(m, inter, dtype=torch.bfloat16, device=DEVICE) * 0.1
    du = torch.randn(m, inter, dtype=torch.bfloat16, device=DEVICE) * 0.1
    ref_dx = (dg.float() @ wg.float() + du.float() @ wu.float()).to(torch.bfloat16)
    ref_dwg = (dg.float().T @ x.float()).to(torch.bfloat16)
    ref_dwu = (du.float().T @ x.float()).to(torch.bfloat16)

    b = _dual_bwd_multi_root._bind_isolated((x, wg, wu, dg, du))
    seeds = CuteMaterializedMmaHeuristic.get_seed_configs(
        b.env, b.host_function.device_ir
    )
    static_seed = next(
        s
        for s in seeds
        if s.config.get("tcgen05_merge_roots") is True
        and "persistent_clc" not in (s.config.get("tcgen05_region_pid_types") or [])
    )
    clc_cfg = helion.Config(
        **(
            dict(static_seed.config)
            | {"tcgen05_region_pid_types": ["persistent_clc"] * 3}
        )
    )
    for cfg in (static_seed, clc_cfg):
        compiled = helion.kernel(
            _dual_bwd_multi_root.fn, static_shapes=True, config=cfg
        )
        dx, dwg, dwu = compiled(x, wg, wu, dg, du)
        torch.testing.assert_close(dx, ref_dx, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(dwg, ref_dwg, atol=3e-2, rtol=2e-2)
        torch.testing.assert_close(dwu, ref_dwu, atol=3e-2, rtol=2e-2)


@pytest.mark.cuda
def test_multi_root_k_parts_flat_inherit_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")

    torch.manual_seed(11)
    m, h, inter = 512, 512, 1024
    x = torch.randn(m, h, dtype=torch.bfloat16, device=DEVICE) * 0.1
    wg = torch.randn(inter, h, dtype=torch.bfloat16, device=DEVICE) * 0.1
    wu = torch.randn(inter, h, dtype=torch.bfloat16, device=DEVICE) * 0.1
    dg = torch.randn(m, inter, dtype=torch.bfloat16, device=DEVICE) * 0.1
    du = torch.randn(m, inter, dtype=torch.bfloat16, device=DEVICE) * 0.1
    ref_dx = (dg.float() @ wg.float() + du.float() @ wu.float()).to(torch.bfloat16)
    ref_dwg = (dg.float().T @ x.float()).to(torch.bfloat16)
    ref_dwu = (du.float().T @ x.float()).to(torch.bfloat16)

    b = _dual_bwd_multi_root._bind_isolated((x, wg, wu, dg, du))
    seeds = CuteMaterializedMmaHeuristic.get_seed_configs(
        b.env, b.host_function.device_ir
    )
    unmerged_seed = next(
        s
        for s in seeds
        if not s.config.get("tcgen05_merge_roots")
        and s.config.get("tcgen05_region_pid_types") == ["persistent_blocked"] * 3
    )
    flat_kp_dict = dict(unmerged_seed.config) | {
        "tcgen05_region_pid_types": [
            "inherit",
            "persistent_blocked",
            "persistent_blocked",
        ],
        "tcgen05_merge_roots": False,
    }
    b.config_spec.normalize(flat_kp_dict, _fix_invalid=True)
    compiled = helion.kernel(
        _dual_bwd_multi_root.fn,
        static_shapes=True,
        config=helion.Config(**flat_kp_dict),
    )
    dx, dwg, dwu = compiled(x, wg, wu, dg, du)
    torch.testing.assert_close(dx, ref_dx, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(dwg, ref_dwg, atol=3e-2, rtol=2e-2)
    torch.testing.assert_close(dwu, ref_dwu, atol=3e-2, rtol=2e-2)


def _run_first_k_parts_seed(
    kern: object, args: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    from helion._compiler.cute.tcgen05_config import seeds as tc_seeds

    b = kern._bind_isolated(args)  # type: ignore[attr-defined]
    assert b.config_spec.tcgen05.k_parts_count >= 2
    ss = tc_seeds.autotune_seed_configs(b.config_spec.tcgen05)
    cfg = dict(b.config_spec.default_config().config) | dict(ss[0].config)
    b.config_spec.normalize(cfg, _fix_invalid=True)
    src = b.to_triton_code(helion.Config(**cfg))
    assert "_tcgen05_kp0" in src and "_tcgen05_kp1" in src
    compiled = helion.kernel(
        kern.fn,  # type: ignore[attr-defined]
        static_shapes=True,
        config=helion.Config(**cfg),
    )
    return compiled(*args)


@pytest.mark.cuda
def test_k_parts_core_and_epilogues_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")

    torch.manual_seed(7)
    # 1. 3-part K-major ksum
    a0 = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w0 = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    a1 = torch.randn(256, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w1 = torch.randn(256, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    a2 = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w2 = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref3 = (
        a0.float() @ w0.float().T
        + a1.float() @ w1.float().T
        + a2.float() @ w2.float().T
    ).to(torch.bfloat16)
    torch.testing.assert_close(
        _run_first_k_parts_seed(_ksum3_nk, (a0, w0, a1, w1, a2, w2)),
        ref3,
        atol=2e-2,
        rtol=2e-2,
    )

    # 2. 2-part MN-major B (w_layout="kn")
    w0_kn = torch.randn(128, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w1_kn = torch.randn(256, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref_kn = (a0.float() @ w0_kn.float() + a1.float() @ w1_kn.float()).to(
        torch.bfloat16
    )
    torch.testing.assert_close(
        _run_first_k_parts_seed(_ksum2_kn, (a0, w0_kn, a1, w1_kn)),
        ref_kn,
        atol=2e-2,
        rtol=2e-2,
    )

    # 3. LoRA short-rank r=8 (< bk=64 TMA zero-fill) & decode M=16 swap-AB
    t8 = torch.randn(256, 8, dtype=torch.bfloat16, device=DEVICE) * 0.3
    b8 = torch.randn(256, 8, dtype=torch.bfloat16, device=DEVICE) * 0.3
    ref_r8 = (a1.float() @ w1.float().T + t8.float() @ b8.float().T).to(torch.bfloat16)
    torch.testing.assert_close(
        _run_first_k_parts_seed(_ksum2_nk, (a1, w1, t8, b8)),
        ref_r8,
        atol=2e-2,
        rtol=2e-2,
    )

    x16 = torch.randn(16, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    t16 = torch.randn(16, 16, dtype=torch.bfloat16, device=DEVICE) * 0.3
    b16 = torch.randn(256, 16, dtype=torch.bfloat16, device=DEVICE) * 0.3
    ref_sw = (x16.float() @ w1.float().T + t16.float() @ b16.float().T).to(
        torch.bfloat16
    )
    torch.testing.assert_close(
        _run_first_k_parts_seed(_ksum2_nk, (x16, w1, t16, b16)),
        ref_sw,
        atol=2e-2,
        rtol=2e-2,
    )

    # 4. General pointwise_epilogue (silu + rowvec bias + clamp) & FP8 hl.dot
    bias = torch.randn(256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref_epi = torch.clamp(
        F.silu(a0.float() @ w0.float().T + a1.float() @ w1.float().T + bias.float()),
        min=-5.0,
        max=5.0,
    ).to(torch.bfloat16)
    torch.testing.assert_close(
        _run_first_k_parts_seed(_ksum2_general_epilogue, (a0, w0, a1, w1, bias)),
        ref_epi,
        atol=3e-2,
        rtol=2e-2,
    )

    a0f = a0.to(torch.float8_e4m3fn)
    w0f = w0.to(torch.float8_e4m3fn)
    a1f = a1.to(torch.float8_e4m3fn)
    w1f = w1.to(torch.float8_e4m3fn)
    ref_fp8 = (a0f.float() @ w0f.float().T + a1f.float() @ w1f.float().T).to(
        torch.bfloat16
    )
    torch.testing.assert_close(
        _run_first_k_parts_seed(_ksum2_fp8_dot, (a0f, w0f, a1f, w1f)),
        ref_fp8,
        atol=6.5e-2,
        rtol=2e-2,
    )


@pytest.mark.cuda
def test_k_parts_edges_and_declines_sm100() -> None:
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")

    torch.manual_seed(7)
    a0 = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w0 = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    a1 = torch.randn(256, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w1 = torch.randn(256, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    a2 = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w2 = torch.randn(256, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w1_kn = torch.randn(256, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    x16 = torch.randn(16, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    t16 = torch.randn(16, 16, dtype=torch.bfloat16, device=DEVICE) * 0.3

    # 1. Ragged N=1000 on fused K-parts + declined pid_type="flat" parity.
    a0_r = torch.randn(128, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w0_r = torch.randn(1000, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    a1_r = torch.randn(128, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w1_r = torch.randn(1000, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref_n1000 = (a0_r.float() @ w0_r.float().T + a1_r.float() @ w1_r.float().T).to(
        torch.bfloat16
    )
    torch.testing.assert_close(
        _run_first_k_parts_seed(_ksum2_nk, (a0_r, w0_r, a1_r, w1_r)),
        ref_n1000,
        atol=3e-2,
        rtol=2e-2,
    )

    flat_k = helion.kernel(
        _ksum2_nk.fn,
        static_shapes=True,
        config=helion.Config(block_sizes=[128, 128, 64, 64], pid_type="flat"),
    )
    ref_flat = (a0.float() @ w0.float().T + a1.float() @ w1.float().T).to(
        torch.bfloat16
    )
    torch.testing.assert_close(flat_k(a0, w0, a1, w1), ref_flat, atol=2e-2, rtol=2e-2)

    # 2. 2-CTA ragged M=1000 fused K-parts.
    a0_m = torch.randn(1000, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w0_m = torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    a1_m = torch.randn(1000, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w1_m = torch.randn(512, 128, dtype=torch.bfloat16, device=DEVICE) * 0.2
    cfg_m1000 = helion.Config(
        block_sizes=[256, 128, 64, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
    )
    b_m1000 = _ksum2_nk._bind_isolated((a0_m, w0_m, a1_m, w1_m))
    src_m1000 = b_m1000.to_triton_code(cfg_m1000)
    assert "_tcgen05_kp0" in src_m1000 and "_tcgen05_kp1" in src_m1000
    k_m1000 = helion.kernel(_ksum2_nk.fn, static_shapes=True, config=cfg_m1000)
    ref_m1000 = (a0_m.float() @ w0_m.float().T + a1_m.float() @ w1_m.float().T).to(
        torch.bfloat16
    )
    torch.testing.assert_close(
        k_m1000(a0_m, w0_m, a1_m, w1_m), ref_m1000, atol=3e-2, rtol=2e-2
    )

    # 3. Matcher-rejected sequential chains & declined swap-AB configs.
    k_mix = helion.kernel(
        _ksum2_mixed_major.fn, static_shapes=True, autotune_effort="none"
    )
    ref_mix = (a0.float() @ w0.float().T + a1.float() @ w1_kn.float()).to(
        torch.bfloat16
    )
    torch.testing.assert_close(k_mix(a0, w0, a1, w1_kn), ref_mix, atol=2e-2, rtol=2e-2)
    k_obs = helion.kernel(
        _ksum2_observed_intermediate.fn, static_shapes=True, autotune_effort="none"
    )
    mid_out, sum_out = k_obs(a0, w0, a1, w1)
    torch.testing.assert_close(
        mid_out, (a0.float() @ w0.float().T).to(torch.bfloat16), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(sum_out, ref_flat, atol=2e-2, rtol=2e-2)
    k_ist = helion.kernel(
        _ksum2_intervening_store.fn, static_shapes=True, autotune_effort="none"
    )
    flag_out, ist_out = k_ist(a0, w0, a1, w1)
    torch.testing.assert_close(flag_out, torch.zeros_like(flag_out))
    torch.testing.assert_close(ist_out, ref_flat, atol=2e-2, rtol=2e-2)

    k_ind = helion.kernel(
        _ksum2_then_independent_seeded.fn, static_shapes=True, autotune_effort="none"
    )
    ind_y0, ind_y1 = k_ind(a0, w0, a1, w1, a2, w2)
    torch.testing.assert_close(ind_y0, ref_flat, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        ind_y1,
        (1.0 + a2.float() @ w2.float().T).to(torch.bfloat16),
        atol=2e-2,
        rtol=2e-2,
    )

    w_sw = torch.randn(1000, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    b_sw = torch.randn(1000, 16, dtype=torch.bfloat16, device=DEVICE) * 0.3
    ref_sw_dec = (x16.float() @ w_sw.float().T + t16.float() @ b_sw.float().T).to(
        torch.bfloat16
    )
    for sw_cfg in (
        helion.Config(block_sizes=[16, 128, 64, 16], pid_type="flat"),
        helion.Config(
            block_sizes=[16, 128, 64, 16],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
        ),
    ):
        k_sw_dec = helion.kernel(_ksum2_nk.fn, static_shapes=True, config=sw_cfg)
        torch.testing.assert_close(
            k_sw_dec(x16, w_sw, t16, b_sw), ref_sw_dec, atol=2e-2, rtol=2e-2
        )


@pytest.mark.cuda
def test_k_parts_fallback_single_root_sm100() -> None:
    """SM10x numerical parity for single-root M-paired [512, 256, 64] K-parts
    with 2x2 fallback clusters and forced (2, 1, 1) pair body."""
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")

    torch.manual_seed(17)
    m_s, h_s, i_s = 8192, 2048, 256
    a0_s = torch.randn(m_s, i_s, dtype=torch.bfloat16, device=DEVICE) * 0.1
    w0_s = torch.randn(h_s, i_s, dtype=torch.bfloat16, device=DEVICE) * 0.1
    a1_s = torch.randn(m_s, i_s, dtype=torch.bfloat16, device=DEVICE) * 0.1
    w1_s = torch.randn(h_s, i_s, dtype=torch.bfloat16, device=DEVICE) * 0.1
    b_s = _ksum2_nk._bind_isolated((a0_s, w0_s, a1_s, w1_s))
    s_cfg = dict(b_s.config_spec.default_config().config)
    s_cfg.update(
        block_sizes=[512, 256, 64, 64],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cta_group="auto",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_fallback_cluster=True,
        tcgen05_flat_role_coordinates=False,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
    )
    b_s.config_spec.normalize(s_cfg, _fix_invalid=False)
    s_config = helion.Config(**s_cfg)
    k_s = helion.kernel(_ksum2_nk.fn, static_shapes=True, config=s_config)
    ref_s = (a0_s.float() @ w0_s.float().T + a1_s.float() @ w1_s.float().T).to(
        torch.bfloat16
    )
    torch.testing.assert_close(k_s(a0_s, w0_s, a1_s, w1_s), ref_s, atol=4e-2, rtol=2e-2)

    s_code = b_s.to_code(s_config)
    preferred = "_helion__ksum2_nk._helion_cute_cluster_shape = (2, 2, 1)\n"
    assert s_code.count(preferred) == 1
    assert (
        "_helion__ksum2_nk._helion_cute_fallback_cluster_shape = (2, 1, 1)\n"
    ) in s_code
    fb_mod = PyCodeCache.load(
        s_code.replace(preferred, preferred.replace("(2, 2, 1)", "(2, 1, 1)"))
    )
    torch.testing.assert_close(
        fb_mod._ksum2_nk(a0_s, w0_s, a1_s, w1_s), ref_s, atol=4e-2, rtol=2e-2
    )


@pytest.mark.cuda
def test_k_parts_fallback_multi_root_sm100() -> None:
    """SM10x numerical parity for multi-root ALL-512 2x2 fallback (static/CLC)
    and merged K-parts M-pair."""
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")

    torch.manual_seed(17)
    m_fb, h_fb, i_fb = 1024, 512, 512
    x_fb = torch.randn(m_fb, h_fb, dtype=torch.bfloat16, device=DEVICE) * 0.1
    wg_fb = torch.randn(i_fb, h_fb, dtype=torch.bfloat16, device=DEVICE) * 0.1
    wu_fb = torch.randn(i_fb, h_fb, dtype=torch.bfloat16, device=DEVICE) * 0.1
    dg_fb = torch.randn(m_fb, i_fb, dtype=torch.bfloat16, device=DEVICE) * 0.1
    du_fb = torch.randn(m_fb, i_fb, dtype=torch.bfloat16, device=DEVICE) * 0.1
    ref_dx_fb = (dg_fb.float() @ wg_fb.float() + du_fb.float() @ wu_fb.float()).to(
        torch.bfloat16
    )
    ref_dwg_fb = (dg_fb.float().T @ x_fb.float()).to(torch.bfloat16)
    ref_dwu_fb = (du_fb.float().T @ x_fb.float()).to(torch.bfloat16)

    b_fb = _dual_bwd_multi_root._bind_isolated((x_fb, wg_fb, wu_fb, dg_fb, du_fb))
    fb_seeds = [
        s
        for s in b_fb.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_cluster_n") == 2
        and s.config.get("tcgen05_fallback_cluster") is True
        and s.config["block_sizes"][0] == 512
    ]
    assert len(fb_seeds) == 1
    fb_clc = dict(fb_seeds[0].config, tcgen05_region_pid_types=["persistent_clc"] * 3)
    b_fb.config_spec.normalize(fb_clc, _fix_invalid=False)
    merged_512_cfg = dict(
        fb_seeds[0].config,
        tcgen05_merge_roots=True,
        tcgen05_cluster_n=1,
        tcgen05_fallback_cluster=False,
        tcgen05_region_pid_types=["persistent_blocked"] * 3,
        l2_groupings=[1, 1, 1],
    )
    b_fb.config_spec.normalize(merged_512_cfg, _fix_invalid=False)
    for s_fb in (
        fb_seeds[0],
        helion.Config.from_dict(fb_clc),
        helion.Config.from_dict(merged_512_cfg),
    ):
        k_fb = helion.kernel(_dual_bwd_multi_root.fn, static_shapes=True, config=s_fb)
        dx_out, dwg_out, dwu_out = k_fb(x_fb, wg_fb, wu_fb, dg_fb, du_fb)
        torch.testing.assert_close(dx_out, ref_dx_fb, atol=4e-2, rtol=2e-2)
        torch.testing.assert_close(dwg_out, ref_dwg_fb, atol=4e-2, rtol=2e-2)
        torch.testing.assert_close(dwu_out, ref_dwu_fb, atol=4e-2, rtol=2e-2)


@pytest.mark.cuda
def test_k_parts_l2_merged_sm100() -> None:
    """SM10x numerical parity for L2-grouped merged K-parts roots."""
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    ):
        pytest.skip("requires SM10x Blackwell GPU")

    torch.manual_seed(17)
    m_l2, h_l2, i_l2 = 2048, 768, 1536
    x_l2 = torch.randn(m_l2, h_l2, dtype=torch.bfloat16, device=DEVICE) * 0.1
    wg_l2 = torch.randn(i_l2, h_l2, dtype=torch.bfloat16, device=DEVICE) * 0.1
    wu_l2 = torch.randn(i_l2, h_l2, dtype=torch.bfloat16, device=DEVICE) * 0.1
    dg_l2 = torch.randn(m_l2, i_l2, dtype=torch.bfloat16, device=DEVICE) * 0.1
    du_l2 = torch.randn(m_l2, i_l2, dtype=torch.bfloat16, device=DEVICE) * 0.1
    b_l2 = _dual_bwd_multi_root._bind_isolated((x_l2, wg_l2, wu_l2, dg_l2, du_l2))
    l2_merged_seeds = [
        s
        for s in b_l2.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_merge_roots") is True
        and s.config.get("l2_groupings") == [4, 4, 4]
    ]
    assert l2_merged_seeds
    k_l2 = helion.kernel(
        _dual_bwd_multi_root.fn, static_shapes=True, config=l2_merged_seeds[0]
    )
    dx_l2, dwg_l2, dwu_l2 = k_l2(x_l2, wg_l2, wu_l2, dg_l2, du_l2)
    torch.testing.assert_close(
        dx_l2,
        (dg_l2.float() @ wg_l2.float() + du_l2.float() @ wu_l2.float()).to(
            torch.bfloat16
        ),
        atol=5e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        dwg_l2,
        (dg_l2.float().T @ x_l2.float()).to(torch.bfloat16),
        atol=5e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        dwu_l2,
        (du_l2.float().T @ x_l2.float()).to(torch.bfloat16),
        atol=5e-2,
        rtol=2e-2,
    )


@pytest.mark.cpu_only
def test_k_parts_analyze_native_gemm_shape() -> None:
    """``analyze_native_gemm`` collapses a sequential K-parts chain onto its
    anchor dot and reports the combined ``(M, N, sum(K_p))`` shape."""
    with cpu_target(), forbid_cuda_work():
        a0 = torch.empty((512, 192), dtype=torch.bfloat16)
        b0 = torch.empty((256, 192), dtype=torch.bfloat16)
        a1 = torch.empty((512, 160), dtype=torch.bfloat16)
        b1 = torch.empty((256, 160), dtype=torch.bfloat16)
        bk = cpu_bind(_ksum2_nk, (a0, b0, a1, b1))
        gemm = analyze_native_gemm(bk._env, bk.host_function.device_ir)
        assert gemm is not None
        assert gemm.shape == (512, 256, 352)
