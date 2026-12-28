from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._testing import DEVICE
from helion._testing.cute_dense_tcgen05 import group_maximum
import helion.language as hl


def _requires_sm100() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires Blackwell (SM100+) GPU")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mxfp8_narrow_gpu(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    q = torch.empty([m, n], dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty([m, n // 32], dtype=torch.uint8, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 32]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = acc.to(torch.bfloat16).to(torch.float32) + b[tile_n].to(torch.float32)
        s = torch.amax(torch.abs(y), -1) / 448.0
        e = torch.clamp(torch.ceil(torch.log2(s)), -127.0, 127.0)
        e = torch.where(s == 0.0, torch.full_like(e, -127.0), e)
        q[tile_m, tile_n] = (y / torch.exp2(e)[:, None]).to(torch.float8_e4m3fn)
        sf[tile_m, tile_n.id] = (e + 127.0).to(torch.uint8)
    return q, sf


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _col_stats_pinned_m_gpu(
    x: torch.Tensor, wt: torch.Tensor, c1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    d = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[128, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        d[tile_m, tile_n] = acc.to(x.dtype)
        c1[tile_m.id, tile_n] = torch.sum(acc, 0)
    return d, c1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _attn_stats_strip_128_gpu(
    q: torch.Tensor, k: torch.Tensor, pmax: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    b, m, kk = q.size()
    n = k.size(2)
    out = torch.empty([b, m, n], dtype=torch.float32, device=q.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n], block_size=[1, None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = torch.addmm(
                acc, q[tile_b.begin, tile_m, tile_k], k[tile_b.begin, tile_k, tile_n]
            )
        out[tile_b.begin, tile_m, tile_n] = acc
        pmax[tile_b.begin, tile_m, tile_n.id] = torch.amax(acc, 1)
    return out, pmax


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _router_topk_fixed_n_gpu(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(0)
    out_w = torch.empty([m, 4], dtype=torch.float32, device=x.device)
    out_i = torch.empty([m, 4], dtype=torch.int32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[:, tile_k].T)
        p = torch.softmax(acc, -1)
        v, i = torch.topk(p, 4, -1)
        v = v / torch.sum(v, -1, keepdim=True)
        out_w[tile_m, :] = v
        out_i[tile_m, :] = i.to(torch.int32)
    return out_w, out_i


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _q_proj_qknorm_rope_gpu(
    x: torch.Tensor,
    w4: torch.Tensor,
    nw2: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out4: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, k = x.size()
    h, j, _, _ = w4.size()
    for tile_h, tile_m in hl.tile([h, m], block_size=[1, None]):
        acc_e = hl.zeros([tile_m, j], dtype=torch.float32)
        acc_o = hl.zeros([tile_m, j], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w4[tile_h.begin, :, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w4[tile_h.begin, :, 1, tile_k].T)
        t_even = acc_e.to(x.dtype).to(torch.float32)
        t_odd = acc_o.to(x.dtype).to(torch.float32)
        ss = torch.sum(t_even * t_even, -1, keepdim=True) + torch.sum(
            t_odd * t_odd, -1, keepdim=True
        )
        rstd = torch.rsqrt(ss / (2 * j) + eps)
        x1 = t_even * rstd * nw2[None, :, 0].to(torch.float32)
        x2 = t_odd * rstd * nw2[None, :, 1].to(torch.float32)
        c = cos[tile_m, :].to(torch.float32)
        s = sin[tile_m, :].to(torch.float32)
        out4[tile_h.begin, tile_m, :, 0] = (x1 * c - x2 * s).to(x.dtype)
        out4[tile_h.begin, tile_m, :, 1] = (x2 * c + x1 * s).to(x.dtype)
    return out4


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("n", "width", "cols"), [(256, 32, 8), (248, 16, 16), (240, 32, 8), (240, 32, 7)]
)
def test_group_maximum_store_gpu(n: int, width: int, cols: int) -> None:
    _requires_sm100()
    x = torch.ones((512, 256), dtype=torch.bfloat16, device=DEVICE)
    # All products are negative, so zero padding changes the last maximum.
    row = -(torch.arange(n, device=DEVICE) // 4 % 8 + 1) / x.size(1)
    wt = row[:, None].expand(n, x.size(1)).to(x.dtype).contiguous().mT
    # One more row takes a store past the last column of the last row.
    buffer = torch.full((x.size(0) + 1, cols), -999.0, device=DEVICE)
    y = group_maximum(x, wt, buffer[:-1], width)
    acc = x.float() @ wt.float()
    padded = F.pad(acc, (0, -n % width), value=-torch.inf)
    peaks = padded.unflatten(1, (-1, width)).amax(-1)
    ref = (acc - peaks.repeat_interleave(width, 1)[:, :n]).to(x.dtype)
    assert torch.equal(buffer[:-1], peaks[:, :cols])
    assert torch.equal(buffer[-1], torch.full_like(buffer[-1], -999.0))
    assert torch.equal(y, ref)


@pytest.mark.cuda
def test_tile_factor_widening_parity_gpu() -> None:
    _requires_sm100()
    torch.manual_seed(7)
    x = torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    wt = torch.randn(256, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    b = torch.randn(512, dtype=torch.bfloat16, device=DEVICE) * 0.2

    cfg_mxfp8 = helion.Config(
        block_sizes=[256, 64],
        tcgen05_tile_factor=4,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_c_stages=2,
    )
    q, sf = _mxfp8_narrow_gpu.bind((x, wt, b)).compile_config(cfg_mxfp8)(x, wt, b)
    ref_y = (x.float() @ wt.float()).to(torch.bfloat16).float() + b.float()
    ref_yb = ref_y.view(512, 16, 32)
    ref_s = ref_yb.abs().amax(-1) / 448.0
    ref_e = torch.where(
        ref_s == 0.0,
        torch.full_like(ref_s, -127.0),
        torch.clamp(torch.ceil(torch.log2(ref_s)), -127.0, 127.0),
    )
    ref_sf = (ref_e + 127.0).to(torch.uint8)
    ref_q = (
        (ref_yb / torch.exp2(ref_e).unsqueeze(-1))
        .view(512, 512)
        .to(torch.float8_e4m3fn)
    )
    assert (sf == ref_sf).float().mean().item() > 0.995
    torch.testing.assert_close(
        q.float() * torch.exp2(sf.float() - 127.0).repeat_interleave(32, dim=-1),
        ref_q.float()
        * torch.exp2(ref_sf.float() - 127.0).repeat_interleave(32, dim=-1),
        atol=5e-2,
        rtol=5e-2,
    )

    c1 = torch.empty(4, 512, dtype=torch.float32, device=DEVICE)
    cfg_col = helion.Config(
        block_sizes=[128, 64],
        tcgen05_tile_factor=2,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_c_stages=2,
    )
    d2, c1_out = _col_stats_pinned_m_gpu.bind((x, wt, c1)).compile_config(cfg_col)(
        x, wt, c1
    )
    ref_acc = x.float() @ wt.float()
    torch.testing.assert_close(d2, ref_acc.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        c1_out, ref_acc.view(4, 128, 512).sum(1), atol=1e-1, rtol=2e-2
    )

    q3 = torch.randn(2, 256, 64, dtype=torch.bfloat16, device=DEVICE) * 0.2
    k3 = torch.randn(2, 64, 512, dtype=torch.bfloat16, device=DEVICE) * 0.2
    pmax3 = torch.empty(2, 256, 4, dtype=torch.float32, device=DEVICE)
    cfg_s = helion.Config(
        block_sizes=[128, 64],
        tcgen05_tile_factor=2,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_c_stages=2,
    )
    out3, pmax3_out = _attn_stats_strip_128_gpu.bind((q3, k3, pmax3)).compile_config(
        cfg_s
    )(q3, k3, pmax3)
    ref_out3 = torch.bmm(q3.float(), k3.float())
    torch.testing.assert_close(out3, ref_out3, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        pmax3_out, ref_out3.view(2, 256, 4, 128).amax(-1), atol=2e-2, rtol=2e-2
    )


@pytest.mark.cuda
def test_fixed_n_router_topk_and_paired_qknorm_rope_gpu() -> None:
    _requires_sm100()
    torch.manual_seed(99)
    x = torch.randn(512, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    w = torch.randn(64, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    cfg_rt = helion.Config(
        block_sizes=[128, 64],
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
    )
    out_w, out_i = _router_topk_fixed_n_gpu.bind((x, w)).compile_config(cfg_rt)(x, w)
    ref_p = torch.softmax(x.float() @ w.float().T, -1)
    ref_v, ref_i = torch.topk(ref_p, 4, -1)
    ref_v = ref_v / ref_v.sum(-1, keepdim=True)
    assert (out_i == ref_i.to(torch.int32)).float().mean().item() > 0.99
    torch.testing.assert_close(out_w, ref_v, atol=2e-2, rtol=2e-2)

    w4 = torch.randn(8, 64, 2, 256, dtype=torch.bfloat16, device=DEVICE) * 0.2
    nw2 = torch.randn(64, 2, dtype=torch.bfloat16, device=DEVICE) * 0.5 + 1.0
    angles = torch.randn(512, 64, device=DEVICE)
    cos = torch.cos(angles).to(torch.bfloat16)
    sin = torch.sin(angles).to(torch.bfloat16)
    out4 = torch.empty(8, 512, 64, 2, dtype=torch.bfloat16, device=DEVICE)
    cfg_r = helion.Config(
        block_sizes=[128, 64],
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_c_stages=2,
    )
    got4 = _q_proj_qknorm_rope_gpu.bind(
        (x, w4, nw2, cos, sin, out4, 1e-6)
    ).compile_config(cfg_r)(x, w4, nw2, cos, sin, out4, 1e-6)
    ref_e = (
        torch.einsum("mk,hjk->hmj", x.float(), w4[:, :, 0, :].float())
        .to(torch.bfloat16)
        .float()
    )
    ref_o = (
        torch.einsum("mk,hjk->hmj", x.float(), w4[:, :, 1, :].float())
        .to(torch.bfloat16)
        .float()
    )
    ref_rs = torch.rsqrt(
        ((ref_e * ref_e).sum(-1, keepdim=True) + (ref_o * ref_o).sum(-1, keepdim=True))
        / 128.0
        + 1e-6
    )
    rx1 = ref_e * ref_rs * nw2[:, 0].float()
    rx2 = ref_o * ref_rs * nw2[:, 1].float()
    ref4 = torch.stack(
        [
            (rx1 * cos.float() - rx2 * sin.float()).to(torch.bfloat16),
            (rx2 * cos.float() + rx1 * sin.float()).to(torch.bfloat16),
        ],
        dim=-1,
    )
    torch.testing.assert_close(got4, ref4, atol=3e-2, rtol=3e-2)


def _e2m1_code_gpu(v: torch.Tensor) -> torch.Tensor:
    a = torch.abs(v)
    c = (a > 0.25).to(torch.int32)
    c = c + (a >= 0.75).to(torch.int32)
    c = c + (a > 1.25).to(torch.int32)
    c = c + (a >= 1.75).to(torch.int32)
    c = c + (a > 2.5).to(torch.int32)
    c = c + (a >= 3.5).to(torch.int32)
    c = c + (a > 5.0).to(torch.int32)
    sign = ((v < 0.0) & (c > 0)).to(torch.int32) << 3
    return c | sign


def _round_e4m3_pos_gpu(x: torch.Tensor) -> torch.Tensor:
    xc = torch.clamp(x, 0.0, 448.0)
    safe = torch.where(xc > 0.0, xc, 1.0)
    e = torch.clamp(torch.floor(torch.log2(safe)), -6.0, 8.0)
    step = torch.exp2(e - 3.0)
    return torch.where(xc > 0.0, torch.round(xc / step) * step, 0.0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiled_paired_nvfp4_gpu(
    x: torch.Tensor, w3: torch.Tensor, b2: torch.Tensor, norm: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n2 = w3.size(0)
    nv = norm.reshape(1)
    q = torch.empty([m, n2], dtype=torch.uint8, device=x.device)
    sf = torch.empty([m, n2 // 8], dtype=torch.float32, device=x.device)
    for tile_m, tile_n2 in hl.tile([m, n2], block_size=[None, 8]):
        acc_e = hl.zeros([tile_m, tile_n2], dtype=torch.float32)
        acc_o = hl.zeros([tile_m, tile_n2], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w3[tile_n2, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w3[tile_n2, 1, tile_k].T)
        ye = F.gelu(acc_e + b2[tile_n2, 0].to(torch.float32))
        yo = F.gelu(acc_o + b2[tile_n2, 1].to(torch.float32))
        amax = torch.maximum(torch.amax(torch.abs(ye), 1), torch.amax(torch.abs(yo), 1))
        nrm = nv[0]
        sfd = _round_e4m3_pos_gpu(amax / 6.0 * nrm)
        r = torch.where(sfd > 0.0, nrm / sfd, 3.4028234663852886e38)
        ce = _e2m1_code_gpu(ye * r[:, None])
        co = _e2m1_code_gpu(yo * r[:, None])
        q[tile_m, tile_n2] = (ce | (co << 4)).to(torch.uint8)
        sf[tile_m, tile_n2.id] = sfd
    return q, sf


@helion.kernel(
    backend="cute", static_shapes=True, fast_math=True, autotune_effort="none"
)
def _lse_widened_strip128_gpu(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    logits = torch.empty([m, n], dtype=x.dtype, device=x.device)
    pmax = torch.empty([m, n // 128], dtype=torch.float32, device=x.device)
    psum = torch.empty([m, n // 128], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        logits[tile_m, tile_n] = acc.to(x.dtype)
        mx = torch.amax(acc, 1)
        pmax[tile_m, tile_n.id] = mx
        psum[tile_m, tile_n.id] = torch.sum(torch.exp(acc - mx[:, None]), 1)
    return logits, pmax, psum


@pytest.mark.cuda
@pytest.mark.parametrize(
    "m,n,widen", [(144, 512, False), (16, 384, False), (67, 512, True)]
)
def test_staged_partial_m_search_gpu(m: int, n: int, widen: bool) -> None:
    _requires_sm100()
    device = torch.device("cuda")
    torch.manual_seed(11)
    x = torch.randn((m, 256), dtype=torch.bfloat16, device=device) * 0.25
    wt = (torch.randn((n, 256), dtype=x.dtype, device=device) * 0.25).mT
    bound = _lse_widened_strip128_gpu.bind((x, wt))
    if widen:
        # The lane pair must combine a separate maximum and exponential
        # sum for each 128-column strip of the 256-column accumulator.
        config = helion.Config(
            block_sizes=[64, 64], pid_type="flat", tcgen05_tile_factor=2
        )
    else:
        generation = bound.config_spec.create_config_generation()
        _, config = generation.seed_flat_config_pairs()[0]
    logits, pmax, psum = bound.compile_config(config)(x, wt)
    acc = x.float() @ wt.float()
    strips = acc.reshape(m, n // 128, 128)
    hi = strips.amax(2)
    total = (strips - hi[:, :, None]).exp().sum(2)
    torch.testing.assert_close(logits, acc.to(x.dtype), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(pmax, hi, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(psum, total, atol=2e-1, rtol=2e-2)


@pytest.mark.cuda
def test_tiled_paired_nvfp4_and_widened_lse_ce_gpu() -> None:
    """Blackwell 2-CTA BM=256xBN=256 GPU parity for tiled paired even/odd
    NVFP4 (bias + GELU) and per_strip_128 widened online-LSE (BN=128->256)."""
    _requires_sm100()
    device = torch.device("cuda")
    torch.manual_seed(11)

    # 1. Tiled paired NVFP4 (M=512, N2=256 -> N=512, K=256; factor=16 -> BN=256, 2-CTA).
    x = torch.randn((512, 256), dtype=torch.bfloat16, device=device) * 0.25
    w3 = torch.randn((256, 2, 256), dtype=torch.bfloat16, device=device) * 0.25
    b2 = torch.randn((256, 2), dtype=torch.bfloat16, device=device) * 0.1
    norm = torch.tensor([1.0], dtype=torch.float32, device=device)
    bk_nv = _tiled_paired_nvfp4_gpu.bind((x, w3, b2, norm))
    cfg_nv = helion.Config(
        block_sizes=[256, 64],
        tcgen05_tile_factor=16,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=6,
        tcgen05_c_stages=2,
    )
    got_q, got_sf = bk_nv.compile_config(cfg_nv)(x, w3, b2, norm)
    ye_ref = F.gelu(x.float() @ w3[:, 0, :].float().T + b2[:, 0].float())
    yo_ref = F.gelu(x.float() @ w3[:, 1, :].float().T + b2[:, 1].float())
    amax_ref = torch.maximum(
        ye_ref.abs().reshape(512, 32, 8).amax(2),
        yo_ref.abs().reshape(512, 32, 8).amax(2),
    )
    sf_ref = _round_e4m3_pos_gpu(amax_ref / 6.0 * norm[0])
    torch.testing.assert_close(got_sf, sf_ref, atol=2e-2, rtol=2e-2)
    r_ref = torch.where(sf_ref > 0.0, norm[0] / sf_ref, 3.4028234663852886e38)
    r_rep = r_ref.repeat_interleave(8, dim=1)
    q_ref = (_e2m1_code_gpu(ye_ref * r_rep) | (_e2m1_code_gpu(yo_ref * r_rep) << 4)).to(
        torch.uint8
    )
    # Packed nibbles agree on >98% of bytes (bf16 MMA rounding near quantization thresholds).
    match_rate = (got_q == q_ref).float().mean().item()
    assert match_rate > 0.98, f"NVFP4 packed byte match_rate={match_rate:.4f}"

    # 2. Widened per_strip_128 online-LSE (M=512, N=512, K=256; factor=2 -> BN=256, 2-CTA).
    wt = torch.randn((256, 512), dtype=torch.bfloat16, device=device) * 0.25
    bk_lse = _lse_widened_strip128_gpu.bind((x, wt))
    cfg_lse = helion.Config(
        block_sizes=[256, 64],
        tcgen05_tile_factor=2,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=6,
        tcgen05_c_stages=2,
    )
    got_l, got_pm, got_ps = bk_lse.compile_config(cfg_lse)(x, wt)
    ref_acc = x.float() @ wt.float()
    ref_pm = ref_acc.reshape(512, 4, 128).amax(2)
    ref_ps = torch.exp(ref_acc.reshape(512, 4, 128) - ref_pm[:, :, None]).sum(2)
    torch.testing.assert_close(got_l, ref_acc.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(got_pm, ref_pm, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(got_ps, ref_ps, atol=2e-1, rtol=2e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _paired_e2m1_exact_ties_gpu(
    x: torch.Tensor, w3: torch.Tensor, row_scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n2 = w3.size(0)
    q = torch.empty([m, n2], dtype=torch.uint8, device=x.device)
    sf = torch.empty([m, n2 // 8], dtype=torch.float32, device=x.device)
    for tile_m, tile_n2 in hl.tile([m, n2], block_size=[None, 8]):
        ae = hl.zeros([tile_m, tile_n2], dtype=torch.float32)
        ao = hl.zeros([tile_m, tile_n2], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            ae = torch.addmm(ae, xa, w3[tile_n2, 0, tile_k].T)
            ao = torch.addmm(ao, xa, w3[tile_n2, 1, tile_k].T)
        amax = torch.maximum(torch.amax(torch.abs(ae), 1), torch.amax(torch.abs(ao), 1))
        # Preserve amax in sf while passing exact probe values scaled by row_scale
        # (including 1.0, inf, and nan rows) directly into the E2M1 code builder.
        sf[tile_m, tile_n2.id] = amax
        sc = row_scale[tile_m] + (amax * 0.0)
        ce = _e2m1_code_gpu(ae * sc[:, None])
        co = _e2m1_code_gpu(ao * sc[:, None])
        q[tile_m, tile_n2] = (ce | (co << 4)).to(torch.uint8)
    return q, sf


@pytest.mark.cuda
def test_paired_e2m1_hardware_shortcut_bit_exact_ties_and_specials_gpu() -> None:
    """Prove bit-for-bit equality (torch.equal) between the Float4E2M1FN
    hardware shortcut and eager _e2m1_code_gpu across every exact IEEE-RNE
    midpoint (+-0.25, +-0.75, +-1.25, +-1.75, +-2.5, +-3.5, +-5.0), saturation
    (+-7.0, +-100.0), tiny negatives, -0.0/+0.0, +-inf, and NaN."""
    _requires_sm100()
    device = torch.device("cuda")
    m, n2, k = 256, 128, 64
    # Single-entry exact-representable bf16 x[:, 0] == 1.0 so MMA reproduces
    # w3[:, slot, 0] with zero rounding error!
    x = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    x[:, 0] = 1.0
    probes = [
        0.0,
        -0.0,
        0.015625,
        -0.015625,
        0.25,
        -0.25,
        0.5,
        -0.5,
        0.75,
        -0.75,
        1.0,
        -1.0,
        1.25,
        -1.25,
        1.5,
        -1.5,
        1.75,
        -1.75,
        2.0,
        -2.0,
        2.5,
        -2.5,
        3.0,
        -3.0,
        3.5,
        -3.5,
        4.0,
        -4.0,
        5.0,
        -5.0,
        6.0,
        -6.0,
        7.0,
        -7.0,
        100.0,
        -100.0,
    ]
    w3 = torch.zeros((n2, 2, k), dtype=torch.bfloat16, device=device)
    for j in range(n2):
        w3[j, 0, 0] = probes[j % len(probes)]
        w3[j, 1, 0] = probes[(j * 5 + 3) % len(probes)]
    # Row 0..253: scale=1.0 (exact midpoints, saturation, -0/+0, tiny negatives);
    # Row 254: scale=+inf (produces +inf, -inf, and 0*inf = NaN);
    # Row 255: scale=NaN (produces NaN across every lane).
    row_scale = torch.ones((m,), dtype=torch.float32, device=device)
    row_scale[254] = float("inf")
    row_scale[255] = float("nan")
    bk = _paired_e2m1_exact_ties_gpu.bind((x, w3, row_scale))
    cfg = helion.Config(
        block_sizes=[256, 64],
        tcgen05_tile_factor=16,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
    )
    code = bk.to_code(cfg)
    assert "Float4E2M1FN" in code
    got_q, _ = bk.compile_config(cfg)(x, w3, row_scale)
    ve_ref = (x.float() @ w3[:, 0, :].float().T) * row_scale[:, None]
    vo_ref = (x.float() @ w3[:, 1, :].float().T) * row_scale[:, None]
    ref_q = (_e2m1_code_gpu(ve_ref) | (_e2m1_code_gpu(vo_ref) << 4)).to(torch.uint8)
    assert torch.equal(got_q, ref_q), (
        f"Bit mismatch on {(got_q != ref_q).sum().item()} bytes"
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _head_pair_qknorm_gpu(
    x: torch.Tensor, w3: torch.Tensor, nw: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    h, d, _ = w3.size()
    out = torch.empty([m, h, d], dtype=x.dtype, device=x.device)
    for tile_m, tile_h in hl.tile([m, h], block_size=[None, 1]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w3[tile_h.begin, :, tile_k].T)
        xf = acc.to(torch.bfloat16).to(torch.float32)
        rs = torch.rsqrt((xf * xf).sum(-1, keepdim=True) / float(d) + 1e-6)
        out[tile_m, tile_h.begin, :] = (xf * rs * nw[:].to(torch.float32)).to(
            torch.bfloat16
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _head_pair_rope_gpu(
    x: torch.Tensor,
    w4: torch.Tensor,
    nw2: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    h, j, _, _ = w4.size()
    out = torch.empty([m, h, j, 2], dtype=x.dtype, device=x.device)
    for tile_m, tile_h in hl.tile([m, h], block_size=[None, 1]):
        ae = hl.zeros([tile_m, j], dtype=torch.float32)
        ao = hl.zeros([tile_m, j], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            ae = torch.addmm(ae, xa, w4[tile_h.begin, :, 0, tile_k].T)
            ao = torch.addmm(ao, xa, w4[tile_h.begin, :, 1, tile_k].T)
        ef = ae.to(torch.bfloat16).to(torch.float32)
        of = ao.to(torch.bfloat16).to(torch.float32)
        rs = torch.rsqrt(
            ((ef * ef).sum(-1, keepdim=True) + (of * of).sum(-1, keepdim=True))
            / float(2 * j)
            + 1e-6
        )
        rx1 = ef * rs * nw2[:, 0].to(torch.float32)
        rx2 = of * rs * nw2[:, 1].to(torch.float32)
        c = cos[tile_m, :].to(torch.float32)
        s = sin[tile_m, :].to(torch.float32)
        out[tile_m, tile_h.begin, :, 0] = (rx1 * c - rx2 * s).to(torch.bfloat16)
        out[tile_m, tile_h.begin, :, 1] = (rx2 * c + rx1 * s).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _ln_bwd_2axis_gpu(
    x: torch.Tensor,
    wt: torch.Tensor,
    lw: torch.Tensor,
    xhat: torch.Tensor,
    r1: torch.Tensor,
    c1: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    n = wt.size(1)
    y = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[128, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        dy_hat = acc * lw[tile_n][None, :]
        xh = xhat[tile_m, tile_n]
        y[tile_m, tile_n] = dy_hat
        r1[tile_m, tile_n.id] = (dy_hat * xh).sum(dim=1)
        c1[tile_m.id, tile_n] = dy_hat.sum(dim=0)
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _head_major_normalized_mm_gpu(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.shape
    h, d, _ = w.shape
    for tile_h, tile_m in hl.tile([h, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_h.begin, :, tile_k].T)
        y = acc.to(x.dtype).float()
        scale = torch.rsqrt((y * y).sum(-1, keepdim=True) / d + 1e-6)
        out[tile_m, tile_h.begin, :] = (y * scale).to(x.dtype)
    return out


@pytest.mark.cuda
def test_head_pair_clc_odd_m_tiles_gpu() -> None:
    _requires_sm100()
    torch.manual_seed(19)
    # The loop decodes 80 head pairs by 3 row tiles. Rounding the second
    # extent up to 4 skips the middle row tile for half the head pairs.
    m, h, d, k = 768, 160, 128, 2048
    x = torch.randint(-1, 2, (m, k), dtype=torch.bfloat16, device=DEVICE)
    w = torch.randint(-1, 2, (h, d, k), dtype=x.dtype, device=DEVICE)
    out = torch.empty((m, h, d), dtype=x.dtype, device=DEVICE)
    config = helion.Config(
        block_sizes=[256, 64],
        l2_groupings=[2],
        tcgen05_tile_factor=2,
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="clc_persistent",
        tcgen05_strategy="role_local_with_scheduler",
        tcgen05_warp_spec_scheduler_warps=1,
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_fallback_cluster=True,
        tcgen05_ab_stages=6,
        tcgen05_c_stages=2,
    )
    kernel = _head_major_normalized_mm_gpu.bind((x, w, out)).compile_config(config)
    out.fill_(float("nan"))
    kernel(x, w, out)
    y = F.linear(x, w.flatten(0, 1)).view(m, h, d)
    expected = F.rms_norm(y.float(), (d,), eps=1e-6).to(x.dtype)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)


@pytest.mark.cuda
def test_head_pair_qknorm_rope_and_2axis_ln_bwd_gpu() -> None:
    """Verify SM100 numerical parity of outer-axis head_pair widening (F=2 ->
    BN=256, 2 heads per tile) on both [M, H, 128] QK-Norm and [M, H, 64, 2]
    RoPE, plus simultaneous 2-axis per_cta_and_strip_128 widening ([128, 128]
    -> [256, 256]) on LayerNorm backward."""
    _requires_sm100()
    device = torch.device("cuda")
    torch.manual_seed(17)
    m, k, h, d = 512, 256, 8, 128
    x = torch.randn((m, k), dtype=torch.bfloat16, device=device) * 0.1
    w3 = torch.randn((h, d, k), dtype=torch.bfloat16, device=device) * 0.1
    nw = torch.randn((d,), dtype=torch.bfloat16, device=device)
    bk_qk = _head_pair_qknorm_gpu.bind((x, w3, nw))
    assert bk_qk.config_spec.tcgen05.tile_factor is not None
    assert bk_qk.config_spec.tcgen05.tile_factor.mode == "head_pair"
    cfg_hp = helion.Config(
        block_sizes=[256, 64],
        tcgen05_tile_factor=2,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
    )
    got_qk = bk_qk.compile_config(cfg_hp)(x, w3, nw)
    ref_raw = (
        torch.einsum("mk,hdk->mhd", x.float(), w3.float()).to(torch.bfloat16).float()
    )
    ref_rs = torch.rsqrt((ref_raw * ref_raw).sum(-1, keepdim=True) / float(d) + 1e-6)
    ref_qk = (ref_raw * ref_rs * nw.float()).to(torch.bfloat16)
    torch.testing.assert_close(got_qk, ref_qk, atol=3e-2, rtol=3e-2)

    j = 64
    w4 = torch.randn((h, j, 2, k), dtype=torch.bfloat16, device=device) * 0.1
    nw2 = torch.randn((j, 2), dtype=torch.bfloat16, device=device)
    cos = torch.randn((m, j), dtype=torch.bfloat16, device=device)
    sin = torch.randn((m, j), dtype=torch.bfloat16, device=device)
    bk_rp = _head_pair_rope_gpu.bind((x, w4, nw2, cos, sin))
    assert bk_rp.config_spec.tcgen05.tile_factor is not None
    assert bk_rp.config_spec.tcgen05.tile_factor.mode == "head_pair"
    got_rp = bk_rp.compile_config(cfg_hp)(x, w4, nw2, cos, sin)
    re = (
        torch.einsum("mk,hjk->mhj", x.float(), w4[:, :, 0, :].float())
        .to(torch.bfloat16)
        .float()
    )
    ro = (
        torch.einsum("mk,hjk->mhj", x.float(), w4[:, :, 1, :].float())
        .to(torch.bfloat16)
        .float()
    )
    rs_rp = torch.rsqrt(
        ((re * re).sum(-1, keepdim=True) + (ro * ro).sum(-1, keepdim=True)) / 128.0
        + 1e-6
    )
    rx1 = re * rs_rp * nw2[:, 0].float()
    rx2 = ro * rs_rp * nw2[:, 1].float()
    ref_rp = torch.stack(
        [
            (rx1 * cos.float()[:, None, :] - rx2 * sin.float()[:, None, :]).to(
                torch.bfloat16
            ),
            (rx2 * cos.float()[:, None, :] + rx1 * sin.float()[:, None, :]).to(
                torch.bfloat16
            ),
        ],
        dim=-1,
    )
    torch.testing.assert_close(got_rp, ref_rp, atol=3e-2, rtol=3e-2)

    # 2-axis per_cta_and_strip_128: [128, 128] -> [256, 256] on LayerNorm backward
    ml, nl, kl = 512, 512, 256
    xl = torch.randn((ml, kl), dtype=torch.bfloat16, device=device) * 0.1
    wtl = torch.randn((kl, nl), dtype=torch.bfloat16, device=device) * 0.1
    lw = torch.randn((nl,), dtype=torch.float32, device=device)
    xhat = torch.randn((ml, nl), dtype=torch.float32, device=device)
    r1 = torch.empty((ml, nl // 128), dtype=torch.float32, device=device)
    c1 = torch.empty((ml // 128, nl), dtype=torch.float32, device=device)
    bk_ln = _ln_bwd_2axis_gpu.bind((xl, wtl, lw, xhat, r1, c1))
    assert bk_ln.config_spec.tcgen05.tile_factor is not None
    assert bk_ln.config_spec.tcgen05.tile_factor.mode == "per_cta_and_strip_128"
    cfg_ln = helion.Config(
        block_sizes=[64],
        tcgen05_tile_factor=2,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
    )
    got_y = bk_ln.compile_config(cfg_ln)(xl, wtl, lw, xhat, r1, c1)
    ref_y = (xl.float() @ wtl.float()) * lw[None, :]
    ref_r1 = (ref_y * xhat).view(ml, nl // 128, 128).sum(dim=2)
    ref_c1 = ref_y.view(ml // 128, 128, nl).sum(dim=1)
    torch.testing.assert_close(got_y, ref_y, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(r1, ref_r1, atol=5e-1, rtol=2e-2)
    torch.testing.assert_close(c1, ref_c1, atol=5e-1, rtol=2e-2)
