"""SM100/SM103 GPU parity tests for 2-D direct NVFP4, MXFP4, and MXFP8 MMA."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipIfCudaCapabilityLessThan
import helion.language as hl

_nvfp4_gemm = import_example("nvfp4_gemm")

_E2M1_TABLE = (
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


def _swz_atom(rows: object, grp: object, padded_groups: int) -> object:
    return (
        (rows // 128) * (padded_groups // 4) * 512
        + (grp // 4) * 512
        + (rows % 32) * 16
        + ((rows % 128) // 32) * 4
        + (grp % 4)
    )


def _swizzle_scales_1d(scales: torch.Tensor) -> torch.Tensor:
    rows, groups = scales.shape
    pr = (rows + 127) // 128 * 128
    pg = (groups + 3) // 4 * 4
    padded = torch.zeros((pr, pg), dtype=scales.dtype, device=scales.device)
    padded[:rows, :groups] = scales
    r = torch.arange(pr, device=scales.device)[:, None]
    g = torch.arange(pg, device=scales.device)[None, :]
    out = torch.empty((pr * pg,), dtype=scales.dtype, device=scales.device)
    out[_swz_atom(r, g, pg)] = padded
    return out


def _dequant_fp4(
    q: torch.Tensor, s: torch.Tensor, *, group_k: int, e8m0: bool
) -> torch.Tensor:
    raw = q.view(torch.uint8)
    lo = (raw & 0xF).to(torch.long)
    hi = ((raw >> 4) & 0xF).to(torch.long)
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=q.device)
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(q.shape[0], -1)
    if e8m0:
        sf = torch.exp2(s.to(torch.float32) - 127.0)
    else:
        sf = s.to(torch.float32)
    return vals * sf.repeat_interleave(group_k, dim=1)


@helion.kernel(backend="cute", static_shapes=True)
def _dot_scaled_fp4_2d(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    group_bytes: hl.constexpr,
) -> torch.Tensor:
    m, k2 = a.size()
    n, _ = b.size()
    groups = k2 // group_bytes
    pg = (groups + 3) // 4 * 4
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        g = hl.arange(groups)
        la = sa[_swz_atom(tile_m.index[:, None], g[None, :], pg)]
        lb = sb[_swz_atom(tile_n.index[:, None], g[None, :], pg)]
        acc = hl.dot_scaled(a[tile_m, :], la, "e2m1", b[tile_n, :].T, lb, "e2m1")
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _dot_scaled_mxfp8_2d(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    n, _ = b.size()
    groups = k // 32
    pg = (groups + 3) // 4 * 4
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        g = hl.arange(groups)
        la = sa[_swz_atom(tile_m.index[:, None], g[None, :], pg)]
        lb = sb[_swz_atom(tile_n.index[:, None], g[None, :], pg)]
        acc = hl.dot_scaled(a[tile_m, :], la, "e4m3", b[tile_n, :].T, lb, "e4m3")
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


def _require_sm10x() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100/SM103 native block-scaled tcgen05 required")


@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    ("fmt", "tma_output", "l2_group_m", "pdl"),
    [
        ("nvfp4", True, 1, False),
        ("nvfp4", False, 4, True),
        ("mxfp4", True, 4, True),
        ("mxfp4", False, 1, False),
    ],
)
def test_2d_dot_scaled_fp4_gpu_parity(
    fmt: str, tma_output: bool, l2_group_m: int, pdl: bool
) -> None:
    _require_sm10x()
    m, n, k = 512, 512, 512
    group_k = 16 if fmt == "nvfp4" else 32
    group_bytes = 8 if fmt == "nvfp4" else 16
    torch.manual_seed(7)
    a = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device=DEVICE).view(
        torch.float4_e2m1fn_x2
    )
    b = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE).view(
        torch.float4_e2m1fn_x2
    )
    if fmt == "nvfp4":
        # Unsigned positive E4M3 scales (UE4M3 semantics of hl.dot_scaled).
        sa_raw = (torch.rand((m, k // group_k), device=DEVICE) * 0.5 + 0.125).to(
            torch.float8_e4m3fn
        )
        sb_raw = (torch.rand((n, k // group_k), device=DEVICE) * 0.5 + 0.125).to(
            torch.float8_e4m3fn
        )
    else:
        sa_raw = torch.randint(
            125, 129, (m, k // group_k), dtype=torch.uint8, device=DEVICE
        )
        sb_raw = torch.randint(
            125, 129, (n, k // group_k), dtype=torch.uint8, device=DEVICE
        )
    sa = _swizzle_scales_1d(sa_raw)
    sb = _swizzle_scales_1d(sb_raw)
    cfg = helion.Config(
        block_sizes=[16, 16],
        cute_scaled_mma=True,
        cute_collective_mma=False,
        cute_scaled_prepare="fused",
        cute_scaled_cluster_m=2,
        cute_scaled_tile_n=256,
        cute_scaled_tile_k=256,
        cute_scaled_stages=5,
        cute_scaled_persistent=True,
        cute_scaled_epilogue_n=32 if tma_output else 64,
        cute_scaled_accumulator_stages=2,
        cute_scaled_tma_output=tma_output,
        cute_scaled_l2_group_m=l2_group_m,
        cute_pdl=pdl,
    )
    kfn = helion.kernel(
        _dot_scaled_fp4_2d.fn, backend="cute", static_shapes=True, config=cfg
    )
    actual = kfn(a, b, sa, sb, group_bytes)
    a_f = _dequant_fp4(a, sa_raw, group_k=group_k, e8m0=fmt == "mxfp4")
    b_f = _dequant_fp4(b, sb_raw, group_k=group_k, e8m0=fmt == "mxfp4")
    expected = (a_f @ b_f.T).to(torch.bfloat16)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.02)


@skipIfCudaCapabilityLessThan((10, 0))
def test_2d_dot_scaled_mxfp8_gpu_parity() -> None:
    _require_sm10x()
    m, n, k = 512, 512, 512
    torch.manual_seed(11)
    a = (torch.randn((m, k), device=DEVICE) / 4).to(torch.float8_e4m3fn)
    b = (torch.randn((n, k), device=DEVICE) / 4).to(torch.float8_e4m3fn)
    sa_raw = torch.randint(125, 129, (m, k // 32), dtype=torch.uint8, device=DEVICE)
    sb_raw = torch.randint(125, 129, (n, k // 32), dtype=torch.uint8, device=DEVICE)
    sa = _swizzle_scales_1d(sa_raw)
    sb = _swizzle_scales_1d(sb_raw)
    cfg = helion.Config(
        block_sizes=[16, 16],
        cute_scaled_mma=True,
        cute_collective_mma=False,
        cute_scaled_prepare="fused",
        cute_scaled_cluster_m=2,
        cute_scaled_tile_n=256,
        cute_scaled_tile_k=256,
        cute_scaled_stages=3,
        cute_scaled_persistent=True,
        cute_scaled_epilogue_n=32,
        cute_scaled_accumulator_stages=2,
        cute_scaled_tma_output=True,
        cute_scaled_l2_group_m=4,
    )
    kfn = helion.kernel(
        _dot_scaled_mxfp8_2d.fn, backend="cute", static_shapes=True, config=cfg
    )
    actual = kfn(a, b, sa, sb)
    expected = (
        (a.float() * torch.exp2(sa_raw.float() - 127.0).repeat_interleave(32, dim=1))
        @ (
            b.float() * torch.exp2(sb_raw.float() - 127.0).repeat_interleave(32, dim=1)
        ).T
    ).to(torch.bfloat16)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.02)


@skipIfCudaCapabilityLessThan((10, 0))
def test_2d_signed_nvfp4_paired_direct_tma_and_negative_scales_gpu() -> None:
    _require_sm10x()
    m, n, k = 512, 512, 512
    kg = k // 16
    torch.manual_seed(13)
    a = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device=DEVICE).view(
        torch.float4_e2m1fn_x2
    )
    b = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=DEVICE).view(
        torch.float4_e2m1fn_x2
    )
    # Include both positive and negative E4M3 scales to verify sign-bit folding
    # in paired 2-CTA fused mode.
    sa_raw = (torch.randn((m, kg), device=DEVICE) * 0.25).to(torch.float8_e4m3fn)
    sb_raw = (torch.randn((n, kg), device=DEVICE) * 0.25).to(torch.float8_e4m3fn)
    sa = _swizzle_scales_1d(sa_raw)
    sb = _swizzle_scales_1d(sb_raw)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=DEVICE)
    cfg = helion.Config(
        block_sizes=[16, 16, 16],
        cute_scaled_mma=True,
        cute_collective_mma=False,
        cute_scaled_prepare="fused",
        cute_scaled_cluster_m=2,
        cute_scaled_tile_n=256,
        cute_scaled_tile_k=256,
        cute_scaled_stages=5,
        cute_scaled_persistent=True,
        cute_scaled_epilogue_n=32,
        cute_scaled_accumulator_stages=2,
        cute_scaled_tma_output=True,
        cute_scaled_l2_group_m=4,
        cute_pdl=True,
    )
    kfn = helion.kernel(
        _nvfp4_gemm._nvfp4_w4a4_matmul_kernel.fn,
        backend="cute",
        static_shapes=True,
        config=cfg,
    )
    actual = kfn(a.view(m, kg, 8), b.t().view(kg, 8, n), sa, sb, out, 1.0)
    a_f = _dequant_fp4(a, sa_raw, group_k=16, e8m0=False)
    b_f = _dequant_fp4(b, sb_raw, group_k=16, e8m0=False)
    expected = (a_f @ b_f.T).to(torch.bfloat16)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, atol=0.05, rtol=0.02)
