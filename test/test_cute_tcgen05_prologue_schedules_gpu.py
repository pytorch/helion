from __future__ import annotations

import unittest

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.tcgen05_config import seeds as tcgen05_seeds
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing.cute_operand_prologue_kernels import k_chan_nk_b
from helion._testing.cute_operand_prologue_kernels import k_dropout_bwd_a
from helion._testing.cute_operand_prologue_kernels import k_gelu_a
from helion._testing.cute_operand_prologue_kernels import k_grp_kn_b
from helion._testing.cute_operand_prologue_kernels import k_grp_nk_b
from helion._testing.cute_operand_prologue_kernels import k_i4sym_b
from helion._testing.cute_operand_prologue_kernels import k_i4zp_b
from helion._testing.cute_operand_prologue_kernels import k_swiglu_a

pytestmark = pytest.mark.cuda


def _is_sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _pack_i4_sym(w_nk_i4: torch.Tensor) -> torch.Tensor:
    u = (w_nk_i4 + 8).to(torch.uint8)
    packed = (u[:, 0::2] & 0xF) | ((u[:, 1::2] & 0xF) << 4)
    return packed.t()


def _run_and_check(
    tc: TestCase,
    name: str,
    kernel: object,
    args: tuple[torch.Tensor, ...],
    ref: torch.Tensor,
    cfg: helion.Config | None = None,
    *,
    rtol: float = 1.5e-2,
    atol: float = 5e-2,
) -> None:
    k = helion.kernel(kernel.fn, static_shapes=True)  # type: ignore[attr-defined]
    bk = k.bind(args)
    state = bk.config_spec._cute_tcgen05_config
    if cfg is None:
        decode_seeds = tcgen05_seeds.swapped_decode_prologue_seed_configs(state)
        tc.assertTrue(decode_seeds, f"{name}: no decode seeds")
        cfg = decode_seeds[0]
    out = bk.compile_config(cfg)(*args)
    torch.cuda.synchronize()
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol, msg=name)


@onlyBackends(["cute"])
@unittest.skipUnless(_is_sm100(), "requires SM100 (Blackwell) GPU")
class TestCuteTcgen05PrologueSchedulesGPU(TestCase):
    def test_decode_swap_ab_side_a_gpu(self) -> None:
        torch.manual_seed(0)
        n_cols, k_dim = 2048, 2048
        w_t_bf16 = (
            torch.randn(n_cols, k_dim, device=DEVICE, dtype=torch.bfloat16) * 0.05
        ).t()
        x1 = torch.randn(1, k_dim, device=DEVICE, dtype=torch.bfloat16) * 0.5
        x8 = torch.randn(8, k_dim, device=DEVICE, dtype=torch.bfloat16) * 0.5
        u8 = torch.randn(8, k_dim, device=DEVICE, dtype=torch.bfloat16) * 0.5
        x32 = torch.randn(32, k_dim, device=DEVICE, dtype=torch.bfloat16) * 0.5

        _run_and_check(
            self,
            "swap_gelu_m1",
            k_gelu_a,
            (x1, w_t_bf16),
            F.gelu(x1.float()).to(torch.bfloat16) @ w_t_bf16,
        )
        _run_and_check(
            self,
            "swap_gelu_m8_bn8_sk4",
            k_gelu_a,
            (x8, w_t_bf16),
            F.gelu(x8.float()).to(torch.bfloat16) @ w_t_bf16,
            helion.Config(
                block_sizes=[8, 64, 64],
                pid_type="persistent_blocked",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_persistence_model="static_persistent",
                tcgen05_flat_role_coordinates=False,
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=4,
                tcgen05_c_stages=2,
                tcgen05_split_k=4,
                tcgen05_prologue_xform_warps=4,
            ),
        )
        _run_and_check(
            self,
            "swap_gelu_m32",
            k_gelu_a,
            (x32, w_t_bf16),
            F.gelu(x32.float()).to(torch.bfloat16) @ w_t_bf16,
        )
        _run_and_check(
            self,
            "swap_swiglu_m8",
            k_swiglu_a,
            (x8, u8, w_t_bf16),
            (F.silu(x8.float()) * u8.float()).to(torch.bfloat16) @ w_t_bf16,
        )

    def test_decode_swap_ab_side_b_gpu(self) -> None:
        torch.manual_seed(0)
        n_cols, k_dim = 2048, 2048
        w_nk_i8 = torch.randint(
            -64, 64, (n_cols, k_dim), device=DEVICE, dtype=torch.int8
        )
        w_kn_i8 = w_nk_i8.t().contiguous()
        s_chan = torch.rand(n_cols, device=DEVICE, dtype=torch.float32) * 0.01 + 0.005
        s_grp_nk = (
            torch.rand(n_cols, k_dim // 128, device=DEVICE, dtype=torch.float32) * 0.01
            + 0.005
        )
        s_grp_kn = s_grp_nk.t().contiguous()
        w_i4 = torch.randint(-7, 8, (n_cols, k_dim), device=DEVICE, dtype=torch.int32)
        wq_t = _pack_i4_sym(w_i4)
        s_i4 = (
            torch.rand(k_dim // 128, n_cols, device=DEVICE, dtype=torch.bfloat16) * 0.01
            + 0.005
        )
        z_i4 = (
            torch.rand(k_dim // 128, n_cols, device=DEVICE, dtype=torch.bfloat16) * 0.5
            + 7.5
        )
        x1 = torch.randn(1, k_dim, device=DEVICE, dtype=torch.bfloat16) * 0.5
        x8 = torch.randn(8, k_dim, device=DEVICE, dtype=torch.bfloat16) * 0.5
        x16 = torch.randn(16, k_dim, device=DEVICE, dtype=torch.bfloat16) * 0.5

        _run_and_check(
            self,
            "swap_chan_nk_m1",
            k_chan_nk_b,
            (x1, w_nk_i8, s_chan),
            x1 @ (w_nk_i8.float() * s_chan[:, None]).to(torch.bfloat16).t(),
        )
        w_grp_ref = (
            (w_nk_i8.float().view(n_cols, k_dim // 128, 128) * s_grp_nk[:, :, None])
            .view(n_cols, k_dim)
            .to(torch.bfloat16)
            .t()
        )
        _run_and_check(
            self,
            "swap_grp_nk_m16",
            k_grp_nk_b,
            (x16, w_nk_i8, s_grp_nk),
            x16 @ w_grp_ref,
        )
        _run_and_check(
            self,
            "swap_grp_kn_m16",
            k_grp_kn_b,
            (x16, w_kn_i8, s_grp_kn),
            x16 @ w_grp_ref,
        )
        w_i4_sym_ref = (
            (
                w_i4.float().view(n_cols, k_dim // 128, 128)
                * s_i4.t().float()[:, :, None]
            )
            .view(n_cols, k_dim)
            .to(torch.bfloat16)
            .t()
        )
        _run_and_check(
            self, "swap_i4sym_m8", k_i4sym_b, (x8, wq_t, s_i4), x8 @ w_i4_sym_ref
        )
        w_i4_zp_ref = (
            (
                (
                    (w_i4 + 8).float().view(n_cols, k_dim // 128, 128)
                    - z_i4.t().float()[:, :, None]
                )
                * s_i4.t().float()[:, :, None]
            )
            .view(n_cols, k_dim)
            .to(torch.bfloat16)
            .t()
        )
        _run_and_check(
            self,
            "swap_i4zp_m16",
            k_i4zp_b,
            (x16, wq_t, s_i4, z_i4),
            x16 @ w_i4_zp_ref,
        )

    def test_coop_n2_dsmem_forwarding_gpu(self) -> None:
        torch.manual_seed(1)
        x = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16) * 0.5
        u = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16) * 0.5
        keep = torch.rand(1024, 1024, device=DEVICE) > 0.3
        w = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16) * 0.05
        ref_gelu = F.gelu(x.float()).to(torch.bfloat16) @ w
        ref_swiglu = (F.silu(x.float()) * u.float()).to(torch.bfloat16) @ w
        ref_drop = torch.where(keep, x.float() * 1.25, 0.0).to(torch.bfloat16) @ w

        for xw in (4, 8):
            cfg = helion.Config(
                block_sizes=[256, 256, 64],
                pid_type="persistent_blocked",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_persistence_model="static_persistent",
                tcgen05_flat_role_coordinates=False,
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=2,
                tcgen05_ab_stages=4,
                tcgen05_c_stages=2,
                tcgen05_prologue_xform_warps=xw,
            )
            _run_and_check(self, f"coop_gelu_w{xw}", k_gelu_a, (x, w), ref_gelu, cfg)
            _run_and_check(
                self, f"coop_swiglu_w{xw}", k_swiglu_a, (x, u, w), ref_swiglu, cfg
            )
            _run_and_check(
                self,
                f"coop_dropout_w{xw}",
                k_dropout_bwd_a,
                (x, keep, w),
                ref_drop,
                cfg,
            )

    def test_wide_n2_whole_and_partial_n_gpu(self) -> None:
        torch.manual_seed(2)
        x = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16) * 0.5
        for n_cols in (1024, 768):
            w = torch.randn(1024, n_cols, device=DEVICE, dtype=torch.bfloat16) * 0.05
            ref = F.gelu(x.float()).to(torch.bfloat16) @ w
            for xw in (4, 8):
                cfg = helion.Config(
                    block_sizes=[256, 512, 64],
                    pid_type="persistent_blocked",
                    tcgen05_strategy="role_local_monolithic",
                    tcgen05_persistence_model="static_persistent",
                    tcgen05_flat_role_coordinates=False,
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=3,
                    tcgen05_c_stages=2,
                    tcgen05_acc_stages=2,
                    tcgen05_prologue_xform_warps=xw,
                )
                _run_and_check(
                    self, f"wide_n{n_cols}_w{xw}", k_gelu_a, (x, w), ref, cfg
                )


if __name__ == "__main__":
    unittest.main()
