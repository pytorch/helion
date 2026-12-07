"""Swapped 1-D rowvec bias (``tcgen05_swap_ab=True``) with hoisted colvec loads
and M-paired 4x1 B-multicast seeds.

Under ``tcgen05_swap_ab=True``, a 1-D length-N rowvec bias
``(acc + bias[cols].to(torch.float32)).to(out.dtype)`` indexes the MMA's
physical M axis (column-vector bias). On a CtaGroup.TWO column-major TMA-store
epilogue (both the hybrid ``(128, 32) + (128, 16)`` path and standard
single-width paths), each epilogue thread hoists its 4 unique scalar bias rows
per 256-row subtile ahead of ``acc_pipeline.consumer_wait(0)`` with zero bias
SMEM and zero aux-TMA warps.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import seeds
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _matmul_bias_cast(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = x.size()
    _, n = w.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + bias[tile_n].to(torch.float32)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _matmul_bias_direct(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = x.size()
    _, n = w.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + bias[tile_n]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _matmul_bias_residual(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    r: torch.Tensor,
    out: torch.Tensor,
) -> None:
    m, k = x.size()
    _, n = w.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = (
            acc + bias[tile_n].to(torch.float32) + r[tile_m, tile_n]
        ).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _matmul_bias_registered_n_cap(
    x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = x.size()
    _, n = w.size()
    bn = hl.register_block_size(16, 256)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, bn]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + bias[tile_n].to(torch.float32)).to(out.dtype)


def _swapped_cfg(
    *,
    block_sizes: list[int],
    tile_n: int,
    ab_stages: int,
    cluster_m: int = 4,
) -> helion.Config:
    return helion.Config(
        block_sizes=block_sizes,
        tcgen05_tile_n=tile_n,
        tcgen05_swap_ab=True,
        tcgen05_ab_stages=ab_stages,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
        tcgen05_cluster_m=cluster_m,
        tcgen05_cluster_n=1,
        tcgen05_cta_group="two",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_warp_spec_scheduler_warps=0,
        pid_type="persistent_interleaved",
        l2_groupings=[1],
        cute_pdl=True,
    )


def test_swap_ab_bias_seeds_and_hoisted_colvec_codegen() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        x = torch.empty(1000, 2880, dtype=torch.bfloat16)
        w = torch.empty(5120, 2880, dtype=torch.bfloat16)
        bias = torch.empty(5120, dtype=torch.bfloat16)
        out = torch.empty(1000, 5120, dtype=torch.bfloat16)
        bound = _matmul_bias_cast._bind_isolated((x, w.t(), bias, out))
        state = bound.config_spec._cute_tcgen05_config
        assert state.dense_gemm_facts is not None
        assert not state.dense_gemm_facts.swapped_colvec_bias
        assert state.swapped_dense_gemm_facts is not None
        assert state.swapped_dense_gemm_facts.swapped_colvec_bias

        sw_seeds = seeds.swapped_dense_aligned_n_seed_configs(state)
        cm4_seeds = [
            s
            for s in sw_seeds
            if s.config.get("tcgen05_cluster_m") == 4
            and s.config.get("tcgen05_tile_n") == 144
            and s.config["block_sizes"] == [256, 512, 64]
            and s.config.get("tcgen05_ab_stages") == 5
        ]
        assert len(cm4_seeds) == 2
        assert {s.config.get("cute_pdl_release") for s in cm4_seeds} == {None, "exit"}
        cm4_exit = next(
            s for s in cm4_seeds if s.config.get("cute_pdl_release") == "exit"
        )
        code_exit = bound.to_code(cm4_exit)
        # Only the MMA exit release remains (no entry release right after waits).
        assert code_exit.count("griddepcontrol_launch_dependents()") == 1

        # Hybrid (128, 32) + (128, 16) + hoisted 8-scalar colvec bias before msub loop
        code_hyb = bound.to_code(cm4_seeds[0])
        assert "cute.make_layout((4, 1, 1))" in code_hyb
        assert "raster_along_m=False" in code_hyb
        assert "tcgen05_sD32" in code_hyb
        assert "tcgen05_swapped_colvec_b_0_0" in code_hyb
        assert "tcgen05_swapped_colvec_b_1_3" in code_hyb
        assert "rowvec_smem" not in code_hyb
        assert code_hyb.index("tcgen05_swapped_colvec_b_1_3 =") < code_hyb.index(
            "for _tcgen05_msub in cutlass.range(2"
        )

        # Non-hybrid width (bn=160, bn % 32 == 0) also renders hoisted colvec bias
        code_std = bound.to_code(
            _swapped_cfg(
                block_sizes=[256, 512, 64], tile_n=160, ab_stages=5, cluster_m=4
            )
        )
        assert "tcgen05_sD32" not in code_std
        assert "tcgen05_swapped_colvec_bvec" in code_std
        assert "tcgen05_swapped_colvec_b_1_3" in code_std
        assert "rowvec_smem" not in code_std


def test_swap_ab_bias_guards_non_swapped_col_major_and_registered_bounds() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        # 1) Multi-aux epilogue (bias + residual) is not admitted for swapped bias
        x = torch.empty(1000, 2880, dtype=torch.bfloat16)
        w = torch.empty(5120, 2880, dtype=torch.bfloat16)
        bias = torch.empty(5120, dtype=torch.bfloat16)
        r = torch.empty(1000, 5120, dtype=torch.bfloat16)
        out = torch.empty(1000, 5120, dtype=torch.bfloat16)
        bound_multi = _matmul_bias_residual._bind_isolated((x, w.t(), bias, r, out))
        assert (
            bound_multi.config_spec._cute_tcgen05_config.swapped_dense_gemm_facts
            is None
        )

        # 2) As-written column-major output with 1-D bias keeps swapped_colvec_bias=False,
        # never takes hybrid 32+16, and still refuses cluster_m=4 at aligned-N plan time.
        a_cm = torch.empty(4096, 4096, dtype=torch.bfloat16)
        b_cm = torch.empty(4032, 4096, dtype=torch.bfloat16)
        bias_cm = torch.empty(4032, dtype=torch.bfloat16)
        out_cm = torch.empty(4032, 4096, dtype=torch.bfloat16).t()
        bound_cm = _matmul_bias_cast._bind_isolated((a_cm, b_cm.t(), bias_cm, out_cm))
        st_cm = bound_cm.config_spec._cute_tcgen05_config
        assert st_cm.dense_gemm_facts is not None
        assert st_cm.dense_gemm_facts.output_column_major
        assert not st_cm.dense_gemm_facts.swapped_colvec_bias
        assert st_cm.swapped_dense_gemm_facts is None
        cm4_as_written: dict[str, object] = {
            "block_sizes": [256, 256, 64],
            "tcgen05_tile_n": 144,
            "tcgen05_ab_stages": 7,
            "tcgen05_c_stages": 2,
            "tcgen05_acc_stages": 2,
            "tcgen05_cluster_m": 4,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "two",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_warp_spec_scheduler_warps": 0,
            "pid_type": "persistent_interleaved",
            "l2_groupings": [1],
        }
        assert facts._dense_aligned_n_plan(st_cm, cm4_as_written) is None
        cm2_plan = facts._dense_aligned_n_plan(
            st_cm, cm4_as_written | {"tcgen05_cluster_m": 2}
        )
        assert cm2_plan is not None
        assert not cm2_plan.col_major_hybrid_32_16

        # 3) Explicit hl.register_block_size(16, 256) on N is never widened to 512.
        bound_cap = _matmul_bias_registered_n_cap._bind_isolated((x, w.t(), bias, out))
        st_cap = bound_cap.config_spec._cute_tcgen05_config
        assert st_cap.dense_gemm_facts is not None
        assert st_cap.swapped_dense_gemm_facts is not None
        assert facts._swapped_dense_aligned_n_m_paired(st_cap)
        n_block_id = st_cap.dense_gemm_facts.block_ids[1]
        n_block = bound_cap.config_spec.block_sizes.block_id_lookup(n_block_id)
        assert n_block.max_size == 256


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_swap_ab_bias_cuda_hybrid_standard_and_dtypes_match_linear() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell tcgen05 (sm_10x)")
    torch.manual_seed(0)

    # 1) 1-wave 1000x5120x2880 bf16 + bf16 bias on swapped M-paired 512x144 cm4 (hybrid)
    x1 = torch.randn(1000, 2880, dtype=torch.bfloat16, device=DEVICE) * 0.05
    w1 = torch.randn(5120, 2880, dtype=torch.bfloat16, device=DEVICE) * 0.05
    b1 = torch.randn(5120, dtype=torch.bfloat16, device=DEVICE) * 0.5
    o1 = torch.empty(1000, 5120, dtype=torch.bfloat16, device=DEVICE)
    ref1 = (torch.mm(x1.float(), w1.t().float()) + b1.float()).to(torch.bfloat16)
    bound1 = _matmul_bias_cast._bind_isolated((x1, w1.t(), b1, o1))
    fn1 = bound1.compile_config(
        _swapped_cfg(block_sizes=[256, 512, 64], tile_n=144, ab_stages=5, cluster_m=4)
    )
    fn1(x1, w1.t(), b1, o1)
    torch.testing.assert_close(o1, ref1, rtol=1e-2, atol=1e-2)

    # 2) Same shape on non-hybrid width 512x160 cm4 (standard col-major epilogue)
    o2 = torch.empty_like(o1)
    fn2 = bound1.compile_config(
        _swapped_cfg(block_sizes=[256, 512, 64], tile_n=160, ab_stages=5, cluster_m=4)
    )
    fn2(x1, w1.t(), b1, o2)
    torch.testing.assert_close(o2, ref1, rtol=1e-2, atol=1e-2)

    # 3) Single-msub 256x144 cm2 + direct (no explicit cast) + fp32 bias
    b3 = torch.randn(5120, dtype=torch.float32, device=DEVICE) * 0.5
    o3 = torch.empty_like(o1)
    ref3 = (torch.mm(x1.float(), w1.t().float()) + b3).to(torch.bfloat16)
    bound3 = _matmul_bias_direct._bind_isolated((x1, w1.t(), b3, o3))
    fn3 = bound3.compile_config(
        _swapped_cfg(block_sizes=[256, 256, 64], tile_n=144, ab_stages=8, cluster_m=2)
    )
    fn3(x1, w1.t(), b3, o3)
    torch.testing.assert_close(o3, ref3, rtol=1e-2, atol=1e-2)

    # 4) Multi-tile persistent + partial swapped-M clamping (N=960, 960 % 256 != 0)
    x4 = torch.randn(16384, 1024, dtype=torch.bfloat16, device=DEVICE) * 0.05
    w4 = torch.randn(960, 1024, dtype=torch.bfloat16, device=DEVICE) * 0.05
    b4 = torch.randn(960, dtype=torch.bfloat16, device=DEVICE) * 0.5
    o4 = torch.empty(16384, 960, dtype=torch.bfloat16, device=DEVICE)
    ref4 = (torch.mm(x4.float(), w4.t().float()) + b4.float()).to(torch.bfloat16)
    bound4 = _matmul_bias_cast._bind_isolated((x4, w4.t(), b4, o4))
    fn4 = bound4.compile_config(
        _swapped_cfg(block_sizes=[256, 256, 64], tile_n=144, ab_stages=8, cluster_m=2)
    )
    fn4(x4, w4.t(), b4, o4)
    torch.testing.assert_close(o4, ref4, rtol=1e-2, atol=1e-2)
