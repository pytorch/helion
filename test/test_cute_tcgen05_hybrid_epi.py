"""Hybrid ``(128, 32) x 2 + (128, 16) x 1`` column-major TMA-store epilogue.

For 16-bit CtaGroup.TWO column-major outputs whose physical tile width
satisfies ``bn % 32 == 16`` (``bn >= 80``, e.g. 144 or 240), CUTLASS's default
``compute_epilogue_tile_shape`` falls back to ``(128, 16)`` across the entire
tile (9 subtiles at ``bn=144``). Splitting into ``bn // 32`` 32-column subtiles
(using ``LDTM.16dp256bit.x4`` and a 2-stage 16 KiB ``sD32`` ring) plus one
dedicated 4 KiB ``sD16`` tail cuts subtile/barrier/fence/TMA-store traffic
nearly in half while fitting beside the same AB ring (20 KiB total D SMEM).
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _cfg(
    *,
    block_sizes: list[int],
    tile_n: int,
    ab_stages: int,
    cluster_m: int = 4,
    swap_ab: bool = False,
    epi_round_subtiles: int | None = None,
) -> helion.Config:
    d: dict[str, object] = {
        "block_sizes": block_sizes,
        "tcgen05_tile_n": tile_n,
        "tcgen05_ab_stages": ab_stages,
        "tcgen05_c_stages": 2,
        "tcgen05_acc_stages": 2,
        "tcgen05_cluster_m": cluster_m,
        "tcgen05_cluster_n": 1,
        "tcgen05_cta_group": "two",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_warp_spec_scheduler_warps": 0,
        "pid_type": "persistent_interleaved",
        "l2_groupings": [1],
        "cute_pdl": True,
    }
    if swap_ab:
        d["tcgen05_swap_ab"] = True
    if epi_round_subtiles is not None:
        d["tcgen05_epi_round_subtiles"] = epi_round_subtiles
    return helion.Config(**d)


def test_hybrid_32_16_codegen_m_paired_single_and_swapped() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        w = torch.empty(5120, 2880, dtype=torch.bfloat16)
        a = torch.empty(1000, 2880, dtype=torch.bfloat16)
        out = torch.empty(1000, 5120, dtype=torch.bfloat16)
        bound = plain_mm_into._bind_isolated((w, a.t(), out.t()))

        # M-paired 512x144 ab=5 cm4: 4x(128,32) + 1x(128,16)
        code_mp = bound.to_code(
            _cfg(block_sizes=[512, 256, 64], tile_n=144, ab_stages=5, cluster_m=4)
        )
        assert "tcgen05_tma_store_atom32" in code_mp
        assert "tcgen05_sD32" in code_mp
        assert "for _tcgen05_s32 in cutlass.range(4, unroll_full=True):" in code_mp
        assert "tcgen05_tTR_tAcc[None, None, None, cutlass.Int32(8)]" in code_mp
        assert "'d_store_box_n': 32" in code_mp
        assert "'d_store_box_n': 16" in code_mp
        assert "cute.arch.fence_view_async_shared()" in code_mp

        # Single-msub 256x144 ab=8 cm2
        code_1m = bound.to_code(
            _cfg(block_sizes=[256, 256, 64], tile_n=144, ab_stages=8, cluster_m=2)
        )
        assert "tcgen05_sD32" in code_1m
        assert "for _tcgen05_s32 in cutlass.range(4, unroll_full=True):" in code_1m

        # Odd main_subtiles=7 (bn=240): 7x(128,32) + 1x(128,16)
        code_240 = bound.to_code(
            _cfg(block_sizes=[512, 256, 64], tile_n=240, ab_stages=4, cluster_m=4)
        )
        assert "for _tcgen05_s32 in cutlass.range(7, unroll_full=True):" in code_240
        assert "tcgen05_tTR_tAcc[None, None, None, cutlass.Int32(14)]" in code_240
        assert "tcgen05_tma_store_role_tile * cutlass.Int32(14)" in code_240

        # Swapped (tcgen05_swap_ab=True, transposed_output=True) 256x144 ab=8 cm2
        a_sw = torch.empty(4096, 1024, dtype=torch.bfloat16)
        w_sw = torch.empty(2048, 1024, dtype=torch.bfloat16)
        o_sw = torch.empty(4096, 2048, dtype=torch.bfloat16)
        bound_sw = plain_mm_into._bind_isolated((a_sw, w_sw.t(), o_sw))
        code_sw = bound_sw.to_code(
            _cfg(
                block_sizes=[256, 256, 64],
                tile_n=144,
                ab_stages=8,
                cluster_m=2,
                swap_ab=True,
            )
        )
        assert "tcgen05_sD32" in code_sw
        assert "for _tcgen05_s32 in cutlass.range(4, unroll_full=True):" in code_sw


def test_hybrid_32_16_untouched_on_row_major_tight_smem_and_rounds() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        w = torch.empty(5120, 2880, dtype=torch.bfloat16)
        a = torch.empty(1000, 2880, dtype=torch.bfloat16)
        # Row-major output uses (128, 48) odd-width subtile, never hybrid 32+16
        bound_rm = plain_mm_into._bind_isolated(
            (w, a.t(), torch.empty(5120, 1000, dtype=torch.bfloat16))
        )
        code_rm = bound_rm.to_code(
            _cfg(block_sizes=[512, 256, 64], tile_n=144, ab_stages=5, cluster_m=4)
        )
        assert "tcgen05_sD32" not in code_rm

        # Tight AB ring (256x240 ab=7: 7*(16+15) = 217 KiB; 217+20 > 227 KiB)
        # must stay on standard (128, 16) x 2 (217+8 = 225 KiB) without overflow.
        bound_cm = plain_mm_into._bind_isolated(
            (w, a.t(), torch.empty(1000, 5120, dtype=torch.bfloat16).t())
        )
        code_tight = bound_cm.to_code(
            _cfg(block_sizes=[256, 256, 64], tile_n=240, ab_stages=7, cluster_m=2)
        )
        assert "tcgen05_sD32" not in code_tight

        # Explicit tcgen05_epi_round_subtiles=2 must keep the rounds path rather
        # than being silently overridden by the hybrid 32+16 body.
        code_rounds = bound_cm.to_code(
            _cfg(
                block_sizes=[256, 256, 64],
                tile_n=144,
                ab_stages=8,
                cluster_m=2,
                epi_round_subtiles=2,
            )
        )
        assert "tcgen05_sD32" not in code_rounds


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_hybrid_32_16_cuda_single_and_multi_tile_match_torch_mm() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell tcgen05 (sm_10x)")
    torch.manual_seed(0)

    # 1) 1-wave M-paired 512x144 ab=5 cm4 (col-major out.t())
    a1 = torch.randn(1000, 2880, dtype=torch.bfloat16, device=DEVICE) * 0.05
    w1 = torch.randn(5120, 2880, dtype=torch.bfloat16, device=DEVICE) * 0.05
    o1 = torch.empty(1000, 5120, dtype=torch.bfloat16, device=DEVICE)
    b1 = plain_mm_into._bind_isolated((w1, a1.t(), o1.t()))
    fn1 = b1.compile_config(
        _cfg(block_sizes=[512, 256, 64], tile_n=144, ab_stages=5, cluster_m=4)
    )
    fn1(w1, a1.t(), o1.t())
    torch.testing.assert_close(o1, torch.mm(a1, w1.t()), rtol=1e-2, atol=1e-2)

    # 2) Multi-tile persistent 256x144 ab=8 cm2 (280 tiles -> exercises sD32/sD16 reuse)
    a2 = torch.randn(2000, 1024, dtype=torch.bfloat16, device=DEVICE) * 0.05
    w2 = torch.randn(5120, 1024, dtype=torch.bfloat16, device=DEVICE) * 0.05
    o2 = torch.empty(2000, 5120, dtype=torch.bfloat16, device=DEVICE)
    b2 = plain_mm_into._bind_isolated((w2, a2.t(), o2.t()))
    fn2 = b2.compile_config(
        _cfg(block_sizes=[256, 256, 64], tile_n=144, ab_stages=8, cluster_m=2)
    )
    fn2(w2, a2.t(), o2.t())
    torch.testing.assert_close(o2, torch.mm(a2, w2.t()), rtol=1e-2, atol=1e-2)

    # 3) Multi-tile odd main_subtiles=7 (512x240 ab=4 cm4, role_tile-indexed cb)
    a3 = torch.randn(4000, 1024, dtype=torch.bfloat16, device=DEVICE) * 0.05
    w3 = torch.randn(5120, 1024, dtype=torch.bfloat16, device=DEVICE) * 0.05
    o3 = torch.empty(4000, 5120, dtype=torch.bfloat16, device=DEVICE)
    b3 = plain_mm_into._bind_isolated((w3, a3.t(), o3.t()))
    fn3 = b3.compile_config(
        _cfg(block_sizes=[512, 256, 64], tile_n=240, ab_stages=4, cluster_m=4)
    )
    fn3(w3, a3.t(), o3.t())
    torch.testing.assert_close(o3, torch.mm(a3, w3.t()), rtol=1e-2, atol=1e-2)

    # 4) Swapped (tcgen05_swap_ab=True, transposed_output=True) 256x144 ab=8 cm2
    a4 = torch.randn(3000, 1024, dtype=torch.bfloat16, device=DEVICE) * 0.05
    w4 = torch.randn(2048, 1024, dtype=torch.bfloat16, device=DEVICE) * 0.05
    o4 = torch.empty(3000, 2048, dtype=torch.bfloat16, device=DEVICE)
    b4 = plain_mm_into._bind_isolated((a4, w4.t(), o4))
    fn4 = b4.compile_config(
        _cfg(
            block_sizes=[256, 256, 64],
            tile_n=144,
            ab_stages=8,
            cluster_m=2,
            swap_ab=True,
        )
    )
    fn4(a4, w4.t(), o4)
    torch.testing.assert_close(o4, torch.mm(a4, w4.t()), rtol=1e-2, atol=1e-2)
