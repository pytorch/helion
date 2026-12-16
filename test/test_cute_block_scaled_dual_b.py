"""CPU tests for dual-B block-scaled MMA and PointwiseLowering epilogues."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.autotune.heuristics.cute_block_scaled import (
    CuteBlockScaledMmaHeuristic,
)
from helion._compiler.cute.block_scaled_epilogue import render_pointwise_epilogue_source
from helion._compiler.cute.block_scaled_prepare import make_block_scaled_entry
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import sole_block_scaled_plan
from helion.exc import BackendUnsupported
import helion.language as hl
from helion.runtime.cute.launch_descriptor import _alias_plan
from helion.runtime.cute.launch_descriptor import block_scaled_aligned_inputs

pytestmark = pytest.mark.cpu_only


def _swz(row: object, col: object, cols: int) -> object:
    num_col_tiles = (cols + 3) // 4
    tile_offset = ((row // 128) * num_col_tiles + col // 4) * 512
    return tile_offset + (row % 32) * 16 + ((row % 128) // 32) * 4 + col % 4


@helion.kernel(static_shapes=True)
def _dual_nvfp4_swiglu_loop(
    a: torch.Tensor,
    bg: torch.Tensor,
    b_up: torch.Tensor,
    a_scale: torch.Tensor,
    g_scale: torch.Tensor,
    u_scale: torch.Tensor,
) -> torch.Tensor:
    m, k_groups, _ = a.shape
    n = bg.size(2)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc_g = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k_groups):
            sa = a_scale[
                _swz(tile_m.index[:, None], tile_k.index[None, :], k_groups)
            ].to(torch.float32)
            sg = g_scale[
                _swz(tile_n.index[None, :], tile_k.index[:, None], k_groups)
            ].to(torch.float32)
            su = u_scale[
                _swz(tile_n.index[None, :], tile_k.index[:, None], k_groups)
            ].to(torch.float32)
            for byte in hl.static_range(8):
                a_lo, a_hi = hl.float4_e2m1fn_x2_to_float32(a[tile_m, tile_k, byte])
                g_lo, g_hi = hl.float4_e2m1fn_x2_to_float32(bg[tile_k, byte, tile_n])
                u_lo, u_hi = hl.float4_e2m1fn_x2_to_float32(b_up[tile_k, byte, tile_n])
                acc_g = acc_g + (
                    (
                        a_lo.unsqueeze(2) * g_lo.unsqueeze(0)
                        + a_hi.unsqueeze(2) * g_hi.unsqueeze(0)
                    )
                    * sa.unsqueeze(2)
                    * sg.unsqueeze(0)
                ).sum(dim=1)
                acc_u = acc_u + (
                    (
                        a_lo.unsqueeze(2) * u_lo.unsqueeze(0)
                        + a_hi.unsqueeze(2) * u_hi.unsqueeze(0)
                    )
                    * sa.unsqueeze(2)
                    * su.unsqueeze(0)
                ).sum(dim=1)
        g = acc_g.to(torch.bfloat16).to(torch.float32)
        u = acc_u.to(torch.bfloat16).to(torch.float32)
        out[tile_m, tile_n] = (F.silu(g) * u).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True)
def _dual_dot_scaled_fp4_swiglu(
    a: torch.Tensor,
    bg: torch.Tensor,
    b_up: torch.Tensor,
    sa: torch.Tensor,
    sg: torch.Tensor,
    su: torch.Tensor,
    group_bytes: hl.constexpr,
) -> torch.Tensor:
    m, k_half = a.shape
    n = bg.size(0)
    groups = hl.specialize(k_half // group_bytes)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        gs = hl.arange(groups)
        la = sa[_swz(tile_m.index[:, None], gs[None, :], groups)]
        lg = sg[_swz(tile_n.index[:, None], gs[None, :], groups)]
        lu = su[_swz(tile_n.index[:, None], gs[None, :], groups)]
        acc_g = hl.dot_scaled(a[tile_m, :], la, "e2m1", bg[tile_n, :].T, lg, "e2m1")
        acc_u = hl.dot_scaled(a[tile_m, :], la, "e2m1", b_up[tile_n, :].T, lu, "e2m1")
        g = acc_g.to(torch.bfloat16).to(torch.float32)
        u = acc_u.to(torch.bfloat16).to(torch.float32)
        out[tile_m, tile_n] = (F.silu(g) * u).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True)
def _dual_dot_scaled_mxfp8_where(
    a: torch.Tensor,
    bg: torch.Tensor,
    b_up: torch.Tensor,
    sa: torch.Tensor,
    sg: torch.Tensor,
    su: torch.Tensor,
) -> torch.Tensor:
    m, k = a.shape
    n = bg.size(0)
    groups = hl.specialize(k // 32)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        gs = hl.arange(groups)
        la = sa[_swz(tile_m.index[:, None], gs[None, :], groups)]
        lg = sg[_swz(tile_n.index[:, None], gs[None, :], groups)]
        lu = su[_swz(tile_n.index[:, None], gs[None, :], groups)]
        acc_g = hl.dot_scaled(a[tile_m, :], la, "e4m3", bg[tile_n, :].T, lg, "e4m3")
        acc_u = hl.dot_scaled(a[tile_m, :], la, "e4m3", b_up[tile_n, :].T, lu, "e4m3")
        out[tile_m, tile_n] = (F.relu(acc_g) * acc_u).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True)
def _single_nvfp4_silu(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    m, k_half = a.shape
    n = b.size(0)
    groups = hl.specialize(k_half // 8)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        gs = hl.arange(groups)
        la = sa[_swz(tile_m.index[:, None], gs[None, :], groups)]
        lb = sb[_swz(tile_n.index[:, None], gs[None, :], groups)]
        acc = hl.dot_scaled(a[tile_m, :], la, "e2m1", b[tile_n, :].T, lb, "e2m1")
        out[tile_m, tile_n] = F.silu(acc).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True)
def _dual_mismatched_lhs(
    a0: torch.Tensor,
    a1: torch.Tensor,
    bg: torch.Tensor,
    b_up: torch.Tensor,
    sa: torch.Tensor,
    sg: torch.Tensor,
    su: torch.Tensor,
) -> torch.Tensor:
    m, k_half = a0.shape
    n = bg.size(0)
    groups = hl.specialize(k_half // 8)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        gs = hl.arange(groups)
        la = sa[_swz(tile_m.index[:, None], gs[None, :], groups)]
        lg = sg[_swz(tile_n.index[:, None], gs[None, :], groups)]
        lu = su[_swz(tile_n.index[:, None], gs[None, :], groups)]
        acc_g = hl.dot_scaled(a0[tile_m, :], la, "e2m1", bg[tile_n, :].T, lg, "e2m1")
        acc_u = hl.dot_scaled(a1[tile_m, :], la, "e2m1", b_up[tile_n, :].T, lu, "e2m1")
        out[tile_m, tile_n] = (acc_g + acc_u).to(torch.bfloat16)
    return out


def test_dual_nvfp4_loop_lowers_shared_a_dual_b_and_pointwise_epilogue() -> None:
    m, n, k = 512, 512, 512
    kg = k // 16
    args = (
        torch.empty((m, kg, 8), dtype=torch.float4_e2m1fn_x2),
        torch.empty((n, kg, 8), dtype=torch.float4_e2m1fn_x2).permute(1, 2, 0),
        torch.empty((n, kg, 8), dtype=torch.float4_e2m1fn_x2).permute(1, 2, 0),
        torch.empty((m * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((n * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((n * kg,), dtype=torch.float8_e4m3fn),
    )
    with cpu_target():
        bound = cpu_bind(_dual_nvfp4_swiglu_loop, args)
        assert bound.config_spec.tcgen05.direct_2d_dual_b is True
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        assert seeds
        plan = sole_block_scaled_plan(bound.to_code(seeds[0]))
        assert plan.get("dual_b") is True
        assert plan["bn"] == 128
        assert plan["accumulator_stages"] == 2
        assert plan["tma_output"] is True
        assert "epilogue_program" in plan
        assert plan["epilogue_program"][2] == 2
        assert "rhs1_idx" in plan and "rhs1_scale_idx" in plan
        guard = _alias_plan([plan])
        assert guard is not None
        for name in ("rhs1", "rhs1_scale"):
            slot = guard["tensor_names"].index(name)
            assert guard["tensor_idx"][slot] == plan[f"{name}_idx"]
            assert not guard["stored"][slot]
            assert f"{name}_idx" in block_scaled_aligned_inputs(plan)
        make_block_scaled_entry(plan)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_dual_dot_scaled_fp4_lowers_direct_entry_with_packed_f32x2(
    fmt: str,
) -> None:
    m, n, k = 512, 512, 512
    group_bytes = 8 if fmt == "nvfp4" else 16
    groups = k // (16 if fmt == "nvfp4" else 32)
    scale_dtype = torch.float8_e4m3fn if fmt == "nvfp4" else torch.uint8
    args = (
        torch.empty((m, k // 2), dtype=torch.uint8),
        torch.empty((n, k // 2), dtype=torch.uint8),
        torch.empty((n, k // 2), dtype=torch.uint8),
        torch.empty((m * groups,), dtype=scale_dtype),
        torch.empty((n * groups,), dtype=scale_dtype),
        torch.empty((n * groups,), dtype=scale_dtype),
        group_bytes,
    )
    with cpu_target():
        for fast_math in (False, True):
            kern = helion.kernel(
                _dual_dot_scaled_fp4_swiglu.fn,
                static_shapes=True,
                fast_math=fast_math,
                autotune_effort="none",
            )
            bound = cpu_bind(kern, args)
            assert bound.config_spec.tcgen05.direct_2d_dual_b is True
            assert bound.config_spec.tcgen05.direct_2d_dot_format == fmt
            seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
            plan = sole_block_scaled_plan(bound.to_code(seeds[0]))
            assert plan.get("dual_b") is True
            assert plan.get("scale_fold_threads") == 0
            assert plan.get("format") == fmt
            epi_src = render_pointwise_epilogue_source(*plan["epilogue_program"])
            assert "_cvt_rn_bf16_hi(" in epi_src
            assert "_pack_bf16x2(" in epi_src
            assert "else:" in epi_src
            if fast_math:
                assert "fma_packed_f32x2" in epi_src
                assert "cute.math.tanh(" in epi_src
                assert "fastmath=True" in epi_src
                assert "cute.math.rcp(" not in epi_src
            else:
                assert "cute.math.exp(" in epi_src
                assert "cute.math.rcp(" not in epi_src
                assert "cute.math.tanh(" not in epi_src
                # Negation must preserve signed zero (-0.0), never 0.0 - x.
                assert "(-(_p_" in epi_src
                assert "sub_packed_f32x2((cutlass.Float32(0.0)" not in epi_src
            make_block_scaled_entry(plan)

        # Settings.fp_contraction=False suppresses fma_packed_f32x2 fusion.
        kern_nofma = helion.kernel(
            _dual_dot_scaled_fp4_swiglu.fn,
            static_shapes=True,
            fast_math=True,
            fp_contraction=False,
            autotune_effort="none",
        )
        b_nofma = cpu_bind(kern_nofma, args)
        s_nofma = CuteBlockScaledMmaHeuristic.get_seed_configs(
            b_nofma.env, b_nofma.host_function.device_ir
        )
        p_nofma = sole_block_scaled_plan(b_nofma.to_code(s_nofma[0]))
        assert p_nofma.get("epilogue_allow_fma") is False
        epi_nofma = render_pointwise_epilogue_source(
            *p_nofma["epilogue_program"], allow_fma=False
        )
        assert "fma_packed_f32x2" not in epi_nofma
        assert "add_packed_f32x2" in epi_nofma
        make_block_scaled_entry(p_nofma)


def test_packed_epilogue_output_dtypes_sigmoid_pattern_a_and_signed_zero() -> None:
    """Cover FP16 (_pack_f16x2), FP32 (_res[_j]), standalone fast_math sigmoid,
    pattern-A ``x * torch.sigmoid(x)`` SiLU, and signed-zero negation."""
    m, n, k = 512, 512, 512
    groups = k // 16
    args = (
        torch.empty((m, k // 2), dtype=torch.uint8),
        torch.empty((n, k // 2), dtype=torch.uint8),
        torch.empty((m * groups,), dtype=torch.float8_e4m3fn),
        torch.empty((n * groups,), dtype=torch.float8_e4m3fn),
    )

    @helion.kernel(static_shapes=True, fast_math=True)
    def _single_fp16_sigmoid(
        a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor
    ) -> torch.Tensor:
        mm, kh = a.shape
        nn = b.size(0)
        g_cnt = hl.specialize(kh // 8)
        out = torch.empty([mm, nn], dtype=torch.float16, device=a.device)
        for tm, tn in hl.tile([mm, nn]):
            gs = hl.arange(g_cnt)
            la = sa[_swz(tm.index[:, None], gs[None, :], g_cnt)]
            lb = sb[_swz(tn.index[:, None], gs[None, :], g_cnt)]
            acc = hl.dot_scaled(a[tm, :], la, "e2m1", b[tn, :].T, lb, "e2m1")
            out[tm, tn] = torch.sigmoid(acc).to(torch.float16)
        return out

    @helion.kernel(static_shapes=True, fast_math=True)
    def _single_fp32_x_sigmoid(
        a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor
    ) -> torch.Tensor:
        mm, kh = a.shape
        nn = b.size(0)
        g_cnt = hl.specialize(kh // 8)
        out = torch.empty([mm, nn], dtype=torch.float32, device=a.device)
        for tm, tn in hl.tile([mm, nn]):
            gs = hl.arange(g_cnt)
            la = sa[_swz(tm.index[:, None], gs[None, :], g_cnt)]
            lb = sb[_swz(tn.index[:, None], gs[None, :], g_cnt)]
            acc = hl.dot_scaled(a[tm, :], la, "e2m1", b[tn, :].T, lb, "e2m1")
            out[tm, tn] = acc * torch.sigmoid(acc)
        return out

    @helion.kernel(static_shapes=True, fast_math=False)
    def _single_bf16_neg(
        a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor
    ) -> torch.Tensor:
        mm, kh = a.shape
        nn = b.size(0)
        g_cnt = hl.specialize(kh // 8)
        out = torch.empty([mm, nn], dtype=torch.bfloat16, device=a.device)
        for tm, tn in hl.tile([mm, nn]):
            gs = hl.arange(g_cnt)
            la = sa[_swz(tm.index[:, None], gs[None, :], g_cnt)]
            lb = sb[_swz(tn.index[:, None], gs[None, :], g_cnt)]
            acc = hl.dot_scaled(a[tm, :], la, "e2m1", b[tn, :].T, lb, "e2m1")
            out[tm, tn] = (-acc).to(torch.bfloat16)
        return out

    with cpu_target():
        b_f16 = cpu_bind(_single_fp16_sigmoid, args)
        s_f16 = CuteBlockScaledMmaHeuristic.get_seed_configs(
            b_f16.env, b_f16.host_function.device_ir
        )
        p_f16 = sole_block_scaled_plan(b_f16.to_code(s_f16[0]))
        src_f16 = render_pointwise_epilogue_source(*p_f16["epilogue_program"])
        assert "_pack_f16x2(" in src_f16
        assert "cute.math.tanh(" in src_f16
        assert "fma_packed_f32x2" in src_f16
        make_block_scaled_entry(p_f16)

        b_f32 = cpu_bind(_single_fp32_x_sigmoid, args)
        s_f32 = CuteBlockScaledMmaHeuristic.get_seed_configs(
            b_f32.env, b_f32.host_function.device_ir
        )
        p_f32 = sole_block_scaled_plan(b_f32.to_code(s_f32[0]))
        src_f32 = render_pointwise_epilogue_source(*p_f32["epilogue_program"])
        assert "_res[_j] =" in src_f32
        assert "cute.math.tanh(" in src_f32
        assert "fma_packed_f32x2" in src_f32
        make_block_scaled_entry(p_f32)

        b_neg = cpu_bind(_single_bf16_neg, args)
        s_neg = CuteBlockScaledMmaHeuristic.get_seed_configs(
            b_neg.env, b_neg.host_function.device_ir
        )
        p_neg = sole_block_scaled_plan(b_neg.to_code(s_neg[0]))
        src_neg = render_pointwise_epilogue_source(*p_neg["epilogue_program"])
        assert "(-(_p_acc0)[0], -(_p_acc0)[1])" in src_neg
        assert "sub_packed_f32x2((cutlass.Float32(0.0)" not in src_neg
        make_block_scaled_entry(p_neg)


def test_dual_dot_scaled_mxfp8_and_single_pointwise_epilogue() -> None:
    m, n, k = 512, 512, 512
    with cpu_target():
        args_mx8 = (
            torch.empty((m, k), dtype=torch.float8_e4m3fn),
            torch.empty((n, k), dtype=torch.float8_e4m3fn),
            torch.empty((n, k), dtype=torch.float8_e4m3fn),
            torch.empty((m * (k // 32),), dtype=torch.uint8),
            torch.empty((n * (k // 32),), dtype=torch.uint8),
            torch.empty((n * (k // 32),), dtype=torch.uint8),
        )
        bound8 = cpu_bind(_dual_dot_scaled_mxfp8_where, args_mx8)
        assert bound8.config_spec.tcgen05.direct_2d_dual_b is True
        seeds8 = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound8.env, bound8.host_function.device_ir
        )
        plan8 = sole_block_scaled_plan(bound8.to_code(seeds8[0]))
        assert plan8.get("dual_b") is True
        assert plan8.get("format") == "mxfp8"
        assert "cute.where(" in render_pointwise_epilogue_source(
            *plan8["epilogue_program"]
        )
        make_block_scaled_entry(plan8)

        args_s = (
            torch.empty((m, k // 2), dtype=torch.uint8),
            torch.empty((n, k // 2), dtype=torch.uint8),
            torch.empty((m * (k // 16),), dtype=torch.float8_e4m3fn),
            torch.empty((n * (k // 16),), dtype=torch.float8_e4m3fn),
        )
        bounds = cpu_bind(_single_nvfp4_silu, args_s)
        assert bounds.config_spec.tcgen05.direct_2d_dual_b is False
        seedss = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bounds.env, bounds.host_function.device_ir
        )
        plans = sole_block_scaled_plan(bounds.to_code(seedss[0]))
        assert "dual_b" not in plans
        assert plans["epilogue_program"][2] == 1
        make_block_scaled_entry(plans)


def test_dual_mismatched_lhs_is_not_offered_as_dual_b() -> None:
    m, n, k = 512, 512, 512
    groups = k // 16
    args = (
        torch.empty((m, k // 2), dtype=torch.uint8),
        torch.empty((m, k // 2), dtype=torch.uint8),
        torch.empty((n, k // 2), dtype=torch.uint8),
        torch.empty((n, k // 2), dtype=torch.uint8),
        torch.empty((m * groups,), dtype=torch.float8_e4m3fn),
        torch.empty((n * groups,), dtype=torch.float8_e4m3fn),
        torch.empty((n * groups,), dtype=torch.float8_e4m3fn),
    )
    with cpu_target():
        bound = cpu_bind(_dual_mismatched_lhs, args)
        assert bound.config_spec.tcgen05.direct_2d_dual_b is False
        assert not bound.config_spec.cute_scaled_mma_available


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [(384, 256, 512), (512, 256, 384), (128, 256, 512)],
)
def test_dual_nvfp4_loop_unpaired_shapes_keep_safe_default_config(
    m: int, n: int, k: int
) -> None:
    kg = k // 16
    args = (
        torch.empty((m, kg, 8), dtype=torch.float4_e2m1fn_x2),
        torch.empty((n, kg, 8), dtype=torch.float4_e2m1fn_x2).permute(1, 2, 0),
        torch.empty((n, kg, 8), dtype=torch.float4_e2m1fn_x2).permute(1, 2, 0),
        torch.empty((m * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((n * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((n * kg,), dtype=torch.float8_e4m3fn),
    )
    with cpu_target():
        bound = cpu_bind(_dual_nvfp4_swiglu_loop, args)
        assert CuteBlockScaledMmaHeuristic.should_promote(bound.env) is False
        # Generic default compiles cleanly without raising BackendUnsupported.
        code = bound.to_code(bound.config_spec.default_config())
        assert "def _dual_nvfp4_swiglu_loop" in code


@helion.kernel(static_shapes=True)
def _single_nvfp4_bf16_const(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    m, k_half = a.shape
    n = b.size(0)
    groups = hl.specialize(k_half // 8)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        gs = hl.arange(groups)
        la = sa[_swz(tile_m.index[:, None], gs[None, :], groups)]
        lb = sb[_swz(tile_n.index[:, None], gs[None, :], groups)]
        acc = hl.dot_scaled(a[tile_m, :], la, "e2m1", b[tile_n, :].T, lb, "e2m1")
        # 1.00390625 rounds to 1.0 in bfloat16; folding must honor BF16 rounding.
        c = torch.full([], 1.00390625, dtype=torch.bfloat16, device=a.device)
        out[tile_m, tile_n] = (acc + c).to(torch.bfloat16)
    return out


def test_pointwise_epilogue_rounds_0d_bf16_constant_fill() -> None:
    m, n, k = 512, 512, 512
    kg = k // 16
    args = (
        torch.empty((m, k // 2), dtype=torch.uint8),
        torch.empty((n, k // 2), dtype=torch.uint8),
        torch.empty((m * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((n * kg,), dtype=torch.float8_e4m3fn),
    )
    with cpu_target():
        bound = cpu_bind(_single_nvfp4_bf16_const, args)
        plan = sole_block_scaled_plan(bound.to_code(bound.config_spec.default_config()))
        epi_src = render_pointwise_epilogue_source(*plan["epilogue_program"])
        assert "1.00390625" not in epi_src
        assert "1.0" in epi_src


@helion.kernel(static_shapes=True, fast_math=True)
def _dual_nvfp4_trunc_div(
    a: torch.Tensor,
    bg: torch.Tensor,
    b_up: torch.Tensor,
    sa: torch.Tensor,
    sg: torch.Tensor,
    su: torch.Tensor,
) -> torch.Tensor:
    m, k_half = a.shape
    n = bg.size(0)
    groups = hl.specialize(k_half // 8)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        gs = hl.arange(groups)
        la = sa[_swz(tile_m.index[:, None], gs[None, :], groups)]
        lg = sg[_swz(tile_n.index[:, None], gs[None, :], groups)]
        lu = su[_swz(tile_n.index[:, None], gs[None, :], groups)]
        acc_g = hl.dot_scaled(a[tile_m, :], la, "e2m1", bg[tile_n, :].T, lg, "e2m1")
        acc_u = hl.dot_scaled(a[tile_m, :], la, "e2m1", b_up[tile_n, :].T, lu, "e2m1")
        out[tile_m, tile_n] = torch.div(acc_g, acc_u, rounding_mode="trunc").to(
            torch.bfloat16
        )
    return out


def test_fast_math_trunc_div_declines_in_pointwise_epilogue() -> None:
    m, n, k = 512, 512, 512
    kg = k // 16
    args = (
        torch.empty((m, k // 2), dtype=torch.uint8),
        torch.empty((n, k // 2), dtype=torch.uint8),
        torch.empty((n, k // 2), dtype=torch.uint8),
        torch.empty((m * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((n * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((n * kg,), dtype=torch.float8_e4m3fn),
    )
    with cpu_target():
        bound = cpu_bind(_dual_nvfp4_trunc_div, args)
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        with pytest.raises(BackendUnsupported):
            bound.to_code(seeds[0])


@helion.kernel(static_shapes=True)
def _dual_unrelated_lhs_loop(
    a0: torch.Tensor,
    a1: torch.Tensor,
    bg: torch.Tensor,
    b_up: torch.Tensor,
    a0_scale: torch.Tensor,
    a1_scale: torch.Tensor,
    g_scale: torch.Tensor,
    u_scale: torch.Tensor,
) -> torch.Tensor:
    m, k_groups, _ = a0.shape
    n = bg.size(2)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a0.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc_g = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc_u = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k_groups):
            sa0 = a0_scale[
                _swz(tile_m.index[:, None], tile_k.index[None, :], k_groups)
            ].to(torch.float32)
            sa1 = a1_scale[
                _swz(tile_m.index[:, None], tile_k.index[None, :], k_groups)
            ].to(torch.float32)
            sg = g_scale[
                _swz(tile_n.index[None, :], tile_k.index[:, None], k_groups)
            ].to(torch.float32)
            su = u_scale[
                _swz(tile_n.index[None, :], tile_k.index[:, None], k_groups)
            ].to(torch.float32)
            for byte in hl.static_range(8):
                a0_lo, a0_hi = hl.float4_e2m1fn_x2_to_float32(a0[tile_m, tile_k, byte])
                a1_lo, a1_hi = hl.float4_e2m1fn_x2_to_float32(a1[tile_m, tile_k, byte])
                g_lo, g_hi = hl.float4_e2m1fn_x2_to_float32(bg[tile_k, byte, tile_n])
                u_lo, u_hi = hl.float4_e2m1fn_x2_to_float32(b_up[tile_k, byte, tile_n])
                acc_g = acc_g + (
                    (
                        a0_lo.unsqueeze(2) * g_lo.unsqueeze(0)
                        + a0_hi.unsqueeze(2) * g_hi.unsqueeze(0)
                    )
                    * sa0.unsqueeze(2)
                    * sg.unsqueeze(0)
                ).sum(dim=1)
                acc_u = acc_u + (
                    (
                        a1_lo.unsqueeze(2) * u_lo.unsqueeze(0)
                        + a1_hi.unsqueeze(2) * u_hi.unsqueeze(0)
                    )
                    * sa1.unsqueeze(2)
                    * su.unsqueeze(0)
                ).sum(dim=1)
        out[tile_m, tile_n] = (acc_g + acc_u).to(torch.bfloat16)
    return out


def test_unrelated_lhs_two_carry_loop_is_not_rewritten() -> None:
    m, n, k = 512, 256, 512
    kg = k // 16
    args = (
        torch.empty((m, kg, 8), dtype=torch.float4_e2m1fn_x2),
        torch.empty((m, kg, 8), dtype=torch.float4_e2m1fn_x2),
        torch.empty((n, kg, 8), dtype=torch.float4_e2m1fn_x2).permute(1, 2, 0),
        torch.empty((n, kg, 8), dtype=torch.float4_e2m1fn_x2).permute(1, 2, 0),
        torch.empty((m * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((m * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((n * kg,), dtype=torch.float8_e4m3fn),
        torch.empty((n * kg,), dtype=torch.float8_e4m3fn),
    )
    with cpu_target():
        bound = cpu_bind(_dual_unrelated_lhs_loop, args)
        assert bound.config_spec.tcgen05.direct_2d_dual_b is False
        assert not bound.config_spec.cute_scaled_mma_available


def test_packed_epilogue_declines_index_remapping_overflow_and_declares_cache_deps() -> (
    None
):
    """Verify index-remapping pointwise ops (e.g. ``torch.flip``) decline the
    native block-scaled epilogue, constants overflowing past ``float32`` range
    decline the packed IR without rendering bare ``Float32(inf)``, and all
    exec'd epilogue helper modules are declared in ``source_dependencies``."""
    from helion.runtime.cute.host_wrappers import HOST_WRAPPER_EMITTERS

    deps = HOST_WRAPPER_EMITTERS["block_scaled_mma"].source_dependencies
    assert "_compiler/cute/_flash_row_mma_runtime.py" in deps
    assert "_compiler/cute/_flash_runtime.py" in deps
    assert "_compiler/cute/epilogue_helpers.py" in deps

    m, n, k = 512, 512, 512
    groups = k // 16
    args = (
        torch.empty((m, k // 2), dtype=torch.uint8),
        torch.empty((n, k // 2), dtype=torch.uint8),
        torch.empty((m * groups,), dtype=torch.float8_e4m3fn),
        torch.empty((n * groups,), dtype=torch.float8_e4m3fn),
    )

    @helion.kernel(static_shapes=True)
    def _single_flip_epilogue(
        a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor
    ) -> torch.Tensor:
        mm, kh = a.shape
        nn = b.size(0)
        g_cnt = hl.specialize(kh // 8)
        out = torch.empty([mm, nn], dtype=torch.bfloat16, device=a.device)
        for tm, tn in hl.tile([mm, nn]):
            gs = hl.arange(g_cnt)
            la = sa[_swz(tm.index[:, None], gs[None, :], g_cnt)]
            lb = sb[_swz(tn.index[:, None], gs[None, :], g_cnt)]
            acc = hl.dot_scaled(a[tm, :], la, "e2m1", b[tn, :].T, lb, "e2m1")
            out[tm, tn] = (torch.flip(acc, [1]) + 1.0).to(torch.bfloat16)
        return out

    @helion.kernel(static_shapes=True)
    def _single_overflow_const_epilogue(
        a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor
    ) -> torch.Tensor:
        mm, kh = a.shape
        nn = b.size(0)
        g_cnt = hl.specialize(kh // 8)
        out = torch.empty([mm, nn], dtype=torch.bfloat16, device=a.device)
        for tm, tn in hl.tile([mm, nn]):
            gs = hl.arange(g_cnt)
            la = sa[_swz(tm.index[:, None], gs[None, :], g_cnt)]
            lb = sb[_swz(tn.index[:, None], gs[None, :], g_cnt)]
            acc = hl.dot_scaled(a[tm, :], la, "e2m1", b[tn, :].T, lb, "e2m1")
            out[tm, tn] = (acc + 1e39).to(torch.bfloat16)
        return out

    with cpu_target():
        b_flip = cpu_bind(_single_flip_epilogue, args)
        seeds_flip = CuteBlockScaledMmaHeuristic.get_seed_configs(
            b_flip.env, b_flip.host_function.device_ir
        )
        assert seeds_flip
        with pytest.raises(helion.exc.BackendUnsupported):
            b_flip.to_code(seeds_flip[0])

        b_ovf = cpu_bind(_single_overflow_const_epilogue, args)
        seeds_ovf = CuteBlockScaledMmaHeuristic.get_seed_configs(
            b_ovf.env, b_ovf.host_function.device_ir
        )
        assert seeds_ovf
        plan = sole_block_scaled_plan(b_ovf.to_code(seeds_ovf[0]))
        assert plan["epilogue_program"][3] is None
        epi_src = render_pointwise_epilogue_source(*plan["epilogue_program"])
        assert "Float32(inf)" not in epi_src
        make_block_scaled_entry(plan)
