"""SM100/SM103 GPU parity tests for dual-B block-scaled MMA and PointwiseLowering epilogues."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.autotune.heuristics.cute_block_scaled import (
    CuteBlockScaledMmaHeuristic,
)
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
import helion.language as hl

_E2M1_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _swizzle_scales_128x4(scales_2d: torch.Tensor) -> torch.Tensor:
    rows, groups = scales_2d.shape
    assert rows % 128 == 0 and groups % 4 == 0
    return (
        scales_2d.reshape(rows // 128, 4, 32, groups // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )


def _dequant_fp4(
    packed: torch.Tensor, scales_2d: torch.Tensor, fmt: str
) -> torch.Tensor:
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=packed.device)
    lo = lut[(packed & 0x0F).to(torch.int64)]
    hi = lut[((packed >> 4) & 0x0F).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], packed.shape[1] * 2)
    vec = 16 if fmt == "nvfp4" else 32
    if fmt == "nvfp4":
        sf = scales_2d.to(torch.float32)
    else:
        sf = torch.ldexp(
            torch.ones_like(scales_2d, dtype=torch.float32),
            scales_2d.to(torch.int32) - 127,
        )
    return vals * sf.repeat_interleave(vec, dim=1)


def _dequant_mxfp8(data: torch.Tensor, scales_2d: torch.Tensor) -> torch.Tensor:
    sf = torch.ldexp(
        torch.ones_like(scales_2d, dtype=torch.float32),
        scales_2d.to(torch.int32) - 127,
    )
    return data.to(torch.float32) * sf.repeat_interleave(32, dim=1)


def _swz(row: object, col: object, cols: int) -> object:
    num_col_tiles = (cols + 3) // 4
    tile_offset = ((row // 128) * num_col_tiles + col // 4) * 512
    return tile_offset + (row % 32) * 16 + ((row % 128) // 32) * 4 + col % 4


@helion.kernel(static_shapes=True)
def _dual_nvfp4_signed_swiglu(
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
def _single_nvfp4_clamp_silu(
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
        out[tile_m, tile_n] = torch.clamp(F.silu(acc), -2.0, 2.0).to(torch.bfloat16)
    return out


def _require_sm10x() -> None:
    major, _ = torch.cuda.get_device_capability()
    if major != 10:
        pytest.skip(f"requires SM100/SM103 tcgen05 (got sm_{major}x)")


@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    ("fmt", "fast_math"),
    [("nvfp4", False), ("nvfp4", True), ("mxfp4", True)],
)
def test_dual_dot_scaled_fp4_swiglu_gpu_parity(fmt: str, fast_math: bool) -> None:
    _require_sm10x()
    torch.manual_seed(11)
    m, n, k = 512, 256, 512
    vec = 16 if fmt == "nvfp4" else 32
    group_bytes = vec // 2
    groups = k // vec
    a = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device=DEVICE)
    bg = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE)
    b_up = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE)
    if fmt == "nvfp4":
        sa_2d = (torch.rand((m, groups), device=DEVICE) * 0.4 + 0.1).to(
            torch.float8_e4m3fn
        )
        sg_2d = (torch.rand((n, groups), device=DEVICE) * 0.4 + 0.1).to(
            torch.float8_e4m3fn
        )
        su_2d = (torch.rand((n, groups), device=DEVICE) * 0.4 + 0.1).to(
            torch.float8_e4m3fn
        )
    else:
        sa_2d = torch.randint(124, 129, (m, groups), dtype=torch.uint8, device=DEVICE)
        sg_2d = torch.randint(124, 129, (n, groups), dtype=torch.uint8, device=DEVICE)
        su_2d = torch.randint(124, 129, (n, groups), dtype=torch.uint8, device=DEVICE)
    sa = _swizzle_scales_128x4(sa_2d)
    sg = _swizzle_scales_128x4(sg_2d)
    su = _swizzle_scales_128x4(su_2d)

    kern = helion.kernel(
        _dual_dot_scaled_fp4_swiglu.fn,
        static_shapes=True,
        fast_math=fast_math,
        autotune_effort="none",
    )
    args = (a, bg, b_up, sa, sg, su, group_bytes)
    bound = kern.bind(args)
    seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
        bound.env, bound.host_function.device_ir
    )
    bound.set_config(seeds[0])
    out = bound(*args)

    af = _dequant_fp4(a, sa_2d, fmt)
    gf = _dequant_fp4(bg, sg_2d, fmt)
    uf = _dequant_fp4(b_up, su_2d, fmt)
    g_ref = (af @ gf.T).to(torch.bfloat16).to(torch.float32)
    u_ref = (af @ uf.T).to(torch.bfloat16).to(torch.float32)
    ref = (F.silu(g_ref) * u_ref).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=1e-1, rtol=2e-2)


@skipIfCudaCapabilityLessThan((10, 0))
def test_dual_signed_nvfp4_swiglu_with_negative_scales_gpu_parity() -> None:
    _require_sm10x()
    torch.manual_seed(17)
    m, n, k = 512, 256, 512
    kg = k // 16
    a_u8 = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device=DEVICE)
    bg_u8 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE)
    bu_u8 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE)
    # Include negative E4M3 scales on all three operands to verify dual-B sign folding.
    sa_2d = ((torch.rand((m, kg), device=DEVICE) - 0.5) * 0.8).to(torch.float8_e4m3fn)
    sg_2d = ((torch.rand((n, kg), device=DEVICE) - 0.5) * 0.8).to(torch.float8_e4m3fn)
    su_2d = ((torch.rand((n, kg), device=DEVICE) - 0.5) * 0.8).to(torch.float8_e4m3fn)
    sa = _swizzle_scales_128x4(sa_2d)
    sg = _swizzle_scales_128x4(sg_2d)
    su = _swizzle_scales_128x4(su_2d)

    args = (
        a_u8.view(torch.float4_e2m1fn_x2).view(m, kg, 8),
        bg_u8.view(torch.float4_e2m1fn_x2).t().view(kg, 8, n),
        bu_u8.view(torch.float4_e2m1fn_x2).t().view(kg, 8, n),
        sa,
        sg,
        su,
    )
    kern = helion.kernel(
        _dual_nvfp4_signed_swiglu.fn,
        static_shapes=True,
        fast_math=True,
        autotune_effort="none",
    )
    bound = kern.bind(args)
    seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
        bound.env, bound.host_function.device_ir
    )
    bound.set_config(seeds[0])
    out = bound(*args)

    af = _dequant_fp4(a_u8, sa_2d, "nvfp4")
    gf = _dequant_fp4(bg_u8, sg_2d, "nvfp4")
    uf = _dequant_fp4(bu_u8, su_2d, "nvfp4")
    g_ref = (af @ gf.T).to(torch.bfloat16).to(torch.float32)
    u_ref = (af @ uf.T).to(torch.bfloat16).to(torch.float32)
    ref = (F.silu(g_ref) * u_ref).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=1e-1, rtol=2e-2)

    # Verify the rewritten 2-carry loop also executes accurately on the generic
    # CuTe path (``cute_scaled_mma=False``).
    kern_generic = helion.kernel(
        _dual_nvfp4_signed_swiglu.fn,
        static_shapes=True,
        autotune_effort="none",
    )
    bound_generic = kern_generic.bind(args)
    gen_cfg = helion.Config(
        block_sizes=[64, 64, 4],
        cute_scaled_mma=False,
        cute_collective_mma=False,
    )
    bound_generic.set_config(gen_cfg)
    out_generic = bound_generic(*args)
    torch.testing.assert_close(out_generic, ref, atol=1e-1, rtol=2e-2)


@skipIfCudaCapabilityLessThan((10, 0))
def test_dual_mxfp8_where_and_single_nvfp4_clamp_silu_gpu_parity() -> None:
    _require_sm10x()
    torch.manual_seed(23)
    m, n, k = 512, 256, 512
    groups32 = k // 32
    a8 = (torch.randn((m, k), device=DEVICE) * 0.25).to(torch.float8_e4m3fn)
    bg8 = (torch.randn((n, k), device=DEVICE) * 0.25).to(torch.float8_e4m3fn)
    bu8 = (torch.randn((n, k), device=DEVICE) * 0.25).to(torch.float8_e4m3fn)
    sa8_2d = torch.randint(125, 129, (m, groups32), dtype=torch.uint8, device=DEVICE)
    sg8_2d = torch.randint(125, 129, (n, groups32), dtype=torch.uint8, device=DEVICE)
    su8_2d = torch.randint(125, 129, (n, groups32), dtype=torch.uint8, device=DEVICE)
    args8 = (
        a8,
        bg8,
        bu8,
        _swizzle_scales_128x4(sa8_2d),
        _swizzle_scales_128x4(sg8_2d),
        _swizzle_scales_128x4(su8_2d),
    )
    kern8 = helion.kernel(
        _dual_dot_scaled_mxfp8_where.fn, static_shapes=True, autotune_effort="none"
    )
    b8 = kern8.bind(args8)
    b8.set_config(
        CuteBlockScaledMmaHeuristic.get_seed_configs(
            b8.env, b8.host_function.device_ir
        )[0]
    )
    out8 = b8(*args8)
    af8 = _dequant_mxfp8(a8, sa8_2d)
    gf8 = _dequant_mxfp8(bg8, sg8_2d)
    uf8 = _dequant_mxfp8(bu8, su8_2d)
    g8_ref = af8 @ gf8.T
    u8_ref = af8 @ uf8.T
    ref8 = (F.relu(g8_ref) * u8_ref).to(torch.bfloat16)
    torch.testing.assert_close(out8, ref8, atol=1e-1, rtol=2e-2)

    groups16 = k // 16
    a4 = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device=DEVICE)
    b4 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE)
    sa4_2d = (torch.rand((m, groups16), device=DEVICE) * 0.4 + 0.1).to(
        torch.float8_e4m3fn
    )
    sb4_2d = (torch.rand((n, groups16), device=DEVICE) * 0.4 + 0.1).to(
        torch.float8_e4m3fn
    )
    args4 = (
        a4,
        b4,
        _swizzle_scales_128x4(sa4_2d),
        _swizzle_scales_128x4(sb4_2d),
    )
    kern4 = helion.kernel(
        _single_nvfp4_clamp_silu.fn,
        static_shapes=True,
        fast_math=True,
        autotune_effort="none",
    )
    b4_k = kern4.bind(args4)
    b4_k.set_config(
        CuteBlockScaledMmaHeuristic.get_seed_configs(
            b4_k.env, b4_k.host_function.device_ir
        )[0]
    )
    out4 = b4_k(*args4)
    ref4 = torch.clamp(
        F.silu(_dequant_fp4(a4, sa4_2d, "nvfp4") @ _dequant_fp4(b4, sb4_2d, "nvfp4").T),
        -2.0,
        2.0,
    ).to(torch.bfloat16)
    torch.testing.assert_close(out4, ref4, atol=1e-1, rtol=2e-2)


@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    ("fmt", "epi_n", "stages"),
    [
        ("nvfp4", 16, 5),
        ("nvfp4", 32, 5),
        ("mxfp4", 16, 6),
    ],
)
def test_dual_b_overlap_prefetch_and_packed_f32x2_epilogue(
    fmt: str, epi_n: int, stages: int
) -> None:
    """Verify multi-tile dual-B single-accumulator overlap prefetch (exercising
    both slot 0 and slot 1 cross-tile release via reserved SMs), 3-4 TMA output
    stages (6 AB stages on MXFP4 e=16), and packed f32x2 tanh/bf16-roundtrip
    epilogue match exact dequantized ref."""
    _require_sm10x()
    torch.manual_seed(17)
    m, n, k = 512, 512, 512
    vec = 16 if fmt == "nvfp4" else 32
    gb = 8 if fmt == "nvfp4" else 16
    groups = k // vec
    a = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device=DEVICE)
    bg = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE)
    b_up = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE)
    if fmt == "nvfp4":
        sa_2d = (torch.rand((m, groups), device=DEVICE) * 0.4 + 0.1).to(
            torch.float8_e4m3fn
        )
        sg_2d = (torch.rand((n, groups), device=DEVICE) * 0.4 + 0.1).to(
            torch.float8_e4m3fn
        )
        su_2d = (torch.rand((n, groups), device=DEVICE) * 0.4 + 0.1).to(
            torch.float8_e4m3fn
        )
    else:
        sa_2d = torch.randint(124, 128, (m, groups), dtype=torch.uint8, device=DEVICE)
        sg_2d = torch.randint(124, 128, (n, groups), dtype=torch.uint8, device=DEVICE)
        su_2d = torch.randint(124, 128, (n, groups), dtype=torch.uint8, device=DEVICE)
    args = (
        a,
        bg,
        b_up,
        _swizzle_scales_128x4(sa_2d),
        _swizzle_scales_128x4(sg_2d),
        _swizzle_scales_128x4(su_2d),
        gb,
    )
    cfg = helion.Config(
        block_sizes=[128, 128],
        cute_scaled_mma=True,
        cute_collective_mma=False,
        cute_scaled_cluster_m=2,
        cute_scaled_tile_n=128,
        cute_scaled_tile_k=256,
        cute_scaled_stages=stages,
        cute_scaled_accumulator_stages=2,
        cute_scaled_persistent=True,
        cute_scaled_prepare="fused",
        cute_scaled_epilogue_n=epi_n,
        cute_scaled_tma_output=True,
        cute_scaled_l2_group_m=16,
        cute_pdl=True,
    )
    # Reserve all but 4 SMs (2 CTA pairs) so the 2x4=8 tiles run 4 tiles per
    # cluster, exercising both slot 0 and slot 1 cross-tile overlap prefetch.
    num_sm = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    reserved = max(0, num_sm - 4)
    af = _dequant_fp4(a, sa_2d, fmt)
    gf = _dequant_fp4(bg, sg_2d, fmt)
    uf = _dequant_fp4(b_up, su_2d, fmt)
    g_ref = (af @ gf.T).to(torch.bfloat16).to(torch.float32)
    u_ref = (af @ uf.T).to(torch.bfloat16).to(torch.float32)
    ref = (F.silu(g_ref) * u_ref).to(torch.bfloat16)
    for fast_math in (False, True):
        kern = helion.kernel(
            _dual_dot_scaled_fp4_swiglu.fn,
            static_shapes=True,
            fast_math=fast_math,
            persistent_reserved_sms=reserved,
            config=cfg,
        )
        out = kern(*args)
        torch.testing.assert_close(out, ref, atol=1e-1, rtol=2e-2)


@skipIfCudaCapabilityLessThan((10, 0))
def test_packed_epilogue_signed_zero_fp16_fp32_and_sigmoid_gpu_parity() -> None:
    """Verify bit-exact signed zero on ``(-acc).to(bfloat16)``, FP16
    ``_pack_f16x2`` standalone ``sigmoid``, and FP32 ``_res[_j]``
    ``x * sigmoid(x)`` parity on Blackwell SM100/SM103."""
    _require_sm10x()
    torch.manual_seed(23)
    m, n, k = 512, 512, 512
    groups = k // 16
    a = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device=DEVICE)
    # Zero out row 0 so acc[0, :] is exact +0.0 and (-acc)[0, :] must be -0.0 (0x8000).
    a[0].zero_()
    b = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE)
    sa_2d = (torch.rand((m, groups), device=DEVICE) * 0.4 + 0.1).to(torch.float8_e4m3fn)
    sb_2d = (torch.rand((n, groups), device=DEVICE) * 0.4 + 0.1).to(torch.float8_e4m3fn)
    args = (a, b, _swizzle_scales_128x4(sa_2d), _swizzle_scales_128x4(sb_2d))
    acc_ref = _dequant_fp4(a, sa_2d, "nvfp4") @ _dequant_fp4(b, sb_2d, "nvfp4").T

    @helion.kernel(static_shapes=True, fast_math=False, autotune_effort="none")
    def _neg_bf16(
        a_: torch.Tensor, b_: torch.Tensor, sa_: torch.Tensor, sb_: torch.Tensor
    ) -> torch.Tensor:
        mm, kh = a_.shape
        nn = b_.size(0)
        g_cnt = hl.specialize(kh // 8)
        out = torch.empty([mm, nn], dtype=torch.bfloat16, device=a_.device)
        for tm, tn in hl.tile([mm, nn]):
            gs = hl.arange(g_cnt)
            la = sa_[_swz(tm.index[:, None], gs[None, :], g_cnt)]
            lb = sb_[_swz(tn.index[:, None], gs[None, :], g_cnt)]
            acc = hl.dot_scaled(a_[tm, :], la, "e2m1", b_[tn, :].T, lb, "e2m1")
            out[tm, tn] = (-acc).to(torch.bfloat16)
        return out

    @helion.kernel(static_shapes=True, fast_math=True, autotune_effort="none")
    def _sig_fp16(
        a_: torch.Tensor, b_: torch.Tensor, sa_: torch.Tensor, sb_: torch.Tensor
    ) -> torch.Tensor:
        mm, kh = a_.shape
        nn = b_.size(0)
        g_cnt = hl.specialize(kh // 8)
        out = torch.empty([mm, nn], dtype=torch.float16, device=a_.device)
        for tm, tn in hl.tile([mm, nn]):
            gs = hl.arange(g_cnt)
            la = sa_[_swz(tm.index[:, None], gs[None, :], g_cnt)]
            lb = sb_[_swz(tn.index[:, None], gs[None, :], g_cnt)]
            acc = hl.dot_scaled(a_[tm, :], la, "e2m1", b_[tn, :].T, lb, "e2m1")
            out[tm, tn] = torch.sigmoid(acc).to(torch.float16)
        return out

    @helion.kernel(static_shapes=True, fast_math=True, autotune_effort="none")
    def _xsig_fp32(
        a_: torch.Tensor, b_: torch.Tensor, sa_: torch.Tensor, sb_: torch.Tensor
    ) -> torch.Tensor:
        mm, kh = a_.shape
        nn = b_.size(0)
        g_cnt = hl.specialize(kh // 8)
        out = torch.empty([mm, nn], dtype=torch.float32, device=a_.device)
        for tm, tn in hl.tile([mm, nn]):
            gs = hl.arange(g_cnt)
            la = sa_[_swz(tm.index[:, None], gs[None, :], g_cnt)]
            lb = sb_[_swz(tn.index[:, None], gs[None, :], g_cnt)]
            acc = hl.dot_scaled(a_[tm, :], la, "e2m1", b_[tn, :].T, lb, "e2m1")
            out[tm, tn] = acc * torch.sigmoid(acc)
        return out

    b_neg = _neg_bf16.bind(args)
    b_neg.set_config(
        CuteBlockScaledMmaHeuristic.get_seed_configs(
            b_neg.env, b_neg.host_function.device_ir
        )[0]
    )
    out_neg = b_neg(*args)
    ref_neg = (-acc_ref).to(torch.bfloat16)
    torch.testing.assert_close(out_neg, ref_neg, atol=1e-1, rtol=2e-2)
    assert torch.equal(
        out_neg[0].view(torch.int16),
        torch.full((n,), -32768, dtype=torch.int16, device=DEVICE),
    )

    b_f16 = _sig_fp16.bind(args)
    b_f16.set_config(
        CuteBlockScaledMmaHeuristic.get_seed_configs(
            b_f16.env, b_f16.host_function.device_ir
        )[0]
    )
    torch.testing.assert_close(
        b_f16(*args), torch.sigmoid(acc_ref).to(torch.float16), atol=2e-2, rtol=2e-2
    )

    b_f32 = _xsig_fp32.bind(args)
    b_f32.set_config(
        CuteBlockScaledMmaHeuristic.get_seed_configs(
            b_f32.env, b_f32.host_function.device_ir
        )[0]
    )
    torch.testing.assert_close(
        b_f32(*args), acc_ref * torch.sigmoid(acc_ref), atol=1e-1, rtol=2e-2
    )
