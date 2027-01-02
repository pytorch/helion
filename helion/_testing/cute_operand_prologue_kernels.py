from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import helion
import helion.language as hl


@helion.kernel(static_shapes=True, backend="cute")
def k_gelu_a(h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = h.size()
    _, nn = w.size()
    out = torch.empty([m, nn], dtype=h.dtype, device=h.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = F.gelu(h[tm, tk].to(torch.float32)).to(h.dtype)
            acc = torch.addmm(acc, a, w[tk, tn])
        out[tm, tn] = acc.to(h.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_swiglu_a(g: torch.Tensor, u: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = g.size()
    _, nn = w.size()
    out = torch.empty([m, nn], dtype=g.dtype, device=g.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = (F.silu(g[tm, tk].to(torch.float32)) * u[tm, tk].to(torch.float32)).to(
                g.dtype
            )
            acc = torch.addmm(acc, a, w[tk, tn])
        out[tm, tn] = acc.to(g.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_rmsnorm_a(
    x: torch.Tensor, rstd: torch.Tensor, gamma: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, nn = w.size()
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        rs = rstd[tm].to(torch.float32)
        for tk in hl.tile(k):
            g = gamma[tk].to(torch.float32)
            a = (x[tm, tk].to(torch.float32) * rs[:, None] * g[None, :]).to(x.dtype)
            acc = torch.addmm(acc, a, w[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_dropout_bwd_a(
    g: torch.Tensor, keep: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    m, k = g.size()
    _, nn = w.size()
    out = torch.empty([m, nn], dtype=w.dtype, device=w.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = torch.where(keep[tm, tk], g[tm, tk] * 1.25, 0.0).to(w.dtype)
            acc = torch.addmm(acc, a, w[tk, tn])
        out[tm, tn] = acc.to(w.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_softmax_pv_a(
    s: torch.Tensor,
    amax: torch.Tensor,
    ssum: torch.Tensor,
    fm: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    b, m, k = s.size()
    _, _, nn = v.size()
    out = torch.empty([b, m, nn], dtype=torch.bfloat16, device=s.device)
    for tb, tm, tn in hl.tile([b, m, nn], block_size=[1, None, None]):
        mx = amax[tb, tm, :]
        rcp = 1.0 / ssum[tb, tm, :]
        keep = fm[tb, tm, :]
        acc = hl.zeros([tb, tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            e = torch.exp(s[tb, tm, tk].to(torch.float32) - mx)
            p = torch.where(keep, (e * rcp).to(torch.bfloat16), 0.0).to(torch.bfloat16)
            acc = torch.baddbmm(acc, p, v[tb, tk, tn])
        out[tb, tm, tn] = acc.to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_chan_nk_b(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    nn, _ = w.size()
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        sc = s[tn].to(torch.float32)
        for tk in hl.tile(k):
            wt = (w[tn, tk].to(torch.float32) * sc[:, None]).to(x.dtype)
            acc = torch.addmm(acc, x[tm, tk], wt.T)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_chan_kn_b(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, nn = w.size()
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            wt = w[tk, tn].to(torch.float32) * s[tn].to(torch.float32)
            acc = torch.addmm(acc, x[tm, tk], wt.to(x.dtype))
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_grp_nk_b(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    nn, _ = w.size()
    g = k // s.size(1)
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k, block_size=g):
            sc = s[tn, tk.id].to(torch.float32)
            wt = (w[tn, tk].to(torch.float32) * sc[:, None]).to(x.dtype)
            acc = torch.addmm(acc, x[tm, tk], wt.T)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_grp_kn_b(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, nn = w.size()
    g = k // s.size(0)
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k, block_size=g):
            sc = s[tk.id, tn].to(torch.float32)
            wt = (w[tk, tn].to(torch.float32) * sc[None, :]).to(x.dtype)
            acc = torch.addmm(acc, x[tm, tk], wt)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_i4sym_b(x: torch.Tensor, wq_t: torch.Tensor, s_t: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, nn = wq_t.size()
    g = k // s_t.size(0)
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tkp in hl.tile(k // 2, block_size=g // 2):
            kb = tkp.begin * 2
            bk = tkp.block_size * 2
            b = wq_t[tkp, tn]
            sc = s_t[tkp.id, tn].to(torch.float32)
            lo = (((b & 0xF).to(torch.int32) - 8).to(torch.float32) * sc[None, :]).to(
                x.dtype
            )
            hi = (((b >> 4).to(torch.int32) - 8).to(torch.float32) * sc[None, :]).to(
                x.dtype
            )
            wt = torch.stack([lo, hi], dim=1).reshape(bk, tn.block_size)
            acc = hl.dot(x[tm, kb : kb + bk], wt, acc=acc)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_i4zp_b(
    x: torch.Tensor, wq_t: torch.Tensor, s_t: torch.Tensor, z_t: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, nn = wq_t.size()
    g = k // s_t.size(0)
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tkp in hl.tile(k // 2, block_size=g // 2):
            kb = tkp.begin * 2
            bk = tkp.block_size * 2
            b = wq_t[tkp, tn]
            sc = s_t[tkp.id, tn].to(torch.float32)
            zp = z_t[tkp.id, tn].to(torch.float32)
            lo = (((b & 0xF).to(torch.float32) - zp[None, :]) * sc[None, :]).to(x.dtype)
            hi = (((b >> 4).to(torch.float32) - zp[None, :]) * sc[None, :]).to(x.dtype)
            wt = torch.stack([lo, hi], dim=1).reshape(bk, tn.block_size)
            acc = hl.dot(x[tm, kb : kb + bk], wt, acc=acc)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_i4_custom_b(
    x: torch.Tensor, wq_t: torch.Tensor, s_t: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, nn = wq_t.size()
    g = k // s_t.size(0)
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tkp in hl.tile(k // 2, block_size=g // 2):
            kb = tkp.begin * 2
            bk = tkp.block_size * 2
            b = wq_t[tkp, tn]
            sc = s_t[tkp.id, tn].to(torch.float32)
            lo = torch.clamp(
                ((b & 0xF).to(torch.float32) - 7.5) * sc[None, :], -4.0, 4.0
            ).to(x.dtype)
            hi = torch.clamp(
                ((b >> 4).to(torch.float32) - 7.5) * sc[None, :], -4.0, 4.0
            ).to(x.dtype)
            wt = torch.stack([lo, hi], dim=1).reshape(bk, tn.block_size)
            acc = hl.dot(x[tm, kb : kb + bk], wt, acc=acc)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_b_gelu_mn(x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, nn = h.size()
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            b = F.gelu(h[tk, tn].to(torch.float32)).to(x.dtype)
            acc = torch.addmm(acc, x[tm, tk], b)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_b_gelu_nk_inplace(x: torch.Tensor, h_nk: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    nn, _ = h_nk.size()
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            b = F.gelu(h_nk[tn, tk].to(torch.float32)).to(x.dtype)
            acc = torch.addmm(acc, x[tm, tk], b.T)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_int8_a(x_i8: torch.Tensor, scale: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x_i8.size()
    _, nn = w.size()
    out = torch.empty([m, nn], dtype=w.dtype, device=w.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        sc = scale[tm].to(torch.float32)
        for tk in hl.tile(k):
            a = (x_i8[tm, tk].to(torch.float32) * sc[:, None]).to(w.dtype)
            acc = torch.addmm(acc, a, w[tk, tn])
        out[tm, tn] = acc.to(w.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_gelu_bf16_mul_a(
    h: torch.Tensor, u: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    m, k = h.size()
    _, nn = w.size()
    out = torch.empty([m, nn], dtype=h.dtype, device=h.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            # F.gelu directly on bf16 must round to bf16 before multiplying by u.
            a = (F.gelu(h[tm, tk]).to(torch.float32) * u[tm, tk].to(torch.float32)).to(
                h.dtype
            )
            acc = torch.addmm(acc, a, w[tk, tn])
        out[tm, tn] = acc.to(h.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_batched_kvec_a(
    x: torch.Tensor,
    gamma_shared: torch.Tensor,
    gamma_b1k: torch.Tensor,
    v: torch.Tensor,
) -> torch.Tensor:
    b, m, k = x.size()
    _, _, nn = v.size()
    out = torch.empty([b, m, nn], dtype=x.dtype, device=x.device)
    for tb, tm, tn in hl.tile([b, m, nn], block_size=[1, None, None]):
        acc = hl.zeros([tb, tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            g0 = gamma_shared[tk].to(torch.float32)
            g1 = gamma_b1k[tb, :, tk].to(torch.float32)
            a = (x[tb, tm, tk].to(torch.float32) * g0[None, None, :] * g1).to(x.dtype)
            acc = torch.baddbmm(acc, a, v[tb, tk, tn])
        out[tb, tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_gather_rows_a(
    x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    m = idx.size(0)
    k = x.size(1)
    nn = w.size(1)
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        rows = idx[tm]
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[rows, tk], w[tk, tn])
        out[tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_gather_rows_inline_a(
    x: torch.Tensor, idx: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    m = idx.size(0)
    k = x.size(1)
    nn = w.size(1)
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[idx[tm], tk], w[tk, tn])
        out[tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_gather_rows_scale_side_a(
    x: torch.Tensor,
    idx: torch.Tensor,
    r: torch.Tensor,
    s: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    m = idx.size(0)
    k = x.size(1)
    nn = w.size(1)
    out = torch.empty([m, nn], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, nn]):
        rows = idx[tm]
        rv = r[tm].to(torch.float32)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = (
                (x[rows, tk].to(torch.float32) + s[tm, tk].to(torch.float32))
                * rv[:, None]
            ).to(x.dtype)
            acc = torch.addmm(acc, a, w[tk, tn])
        out[tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_scale_qk_dual_ab(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    c = math.sqrt(1.0 / math.sqrt(d))
    out = torch.empty([b, h, sq, skv], dtype=q.dtype, device=q.device)
    for tb, th, tm, tn in hl.tile([b, h, sq, skv], block_size=[1, 1, None, None]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for td in hl.tile(d):
            qa = (q[tb.begin, tm, th.begin, td].to(torch.float32) * c).to(q.dtype)
            kb = (k[tb.begin, tn, th.begin, td].to(torch.float32) * c).to(k.dtype)
            acc = torch.addmm(acc, qa, kb.T)
        out[tb.begin, th.begin, tm, tn] = acc.to(out.dtype)
    return out.view(b * h, sq, skv)


@helion.kernel(static_shapes=True, backend="cute")
def k_scale_q_only_rank4_a(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    c = 1.0 / math.sqrt(d)
    out = torch.empty([b, h, sq, skv], dtype=q.dtype, device=q.device)
    for tb, th, tm, tn in hl.tile([b, h, sq, skv], block_size=[1, 1, None, None]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for td in hl.tile(d):
            qa = (q[tb.begin, tm, th.begin, td].to(torch.float32) * c).to(q.dtype)
            kb = k[tb.begin, tn, th.begin, td]
            acc = torch.addmm(acc, qa, kb.T)
        out[tb.begin, th.begin, tm, tn] = acc.to(out.dtype)
    return out.view(b * h, sq, skv)


@helion.kernel(static_shapes=True, backend="cute")
def k_gather_rows_b(
    a: torch.Tensor, x: torch.Tensor, idx: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    nn = idx.size(0)
    out = torch.empty([m, nn], dtype=a.dtype, device=a.device)
    for tm, tn in hl.tile([m, nn]):
        rows = idx[tn]
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tm, tk], x[rows, tk].T)
        out[tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_scale_q_i8_rank4_a(q_i8: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, sq, h, d = q_i8.size()
    skv = k.size(1)
    c = 1.0 / math.sqrt(d)
    out = torch.empty([b, h, sq, skv], dtype=k.dtype, device=k.device)
    for tb, th, tm, tn in hl.tile([b, h, sq, skv], block_size=[1, 1, None, None]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for td in hl.tile(d):
            qa = (q_i8[tb.begin, tm, th.begin, td].to(torch.float32) * c).to(k.dtype)
            kb = k[tb.begin, tn, th.begin, td]
            acc = torch.addmm(acc, qa, kb.T)
        out[tb.begin, th.begin, tm, tn] = acc.to(out.dtype)
    return out.view(b * h, sq, skv)


@helion.kernel(static_shapes=True, backend="cute")
def k_dual_scaled_2d_ab(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    nn = b.size(0)
    out = torch.empty([m, nn], dtype=a.dtype, device=a.device)
    for tm, tn in hl.tile([m, nn]):
        ra = sa[tm].to(torch.float32)
        rb = sb[tn].to(torch.float32)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            qa = (a[tm, tk].to(torch.float32) * ra[:, None]).to(a.dtype)
            kb = (b[tn, tk].to(torch.float32) * rb[:, None]).to(b.dtype)
            acc = torch.addmm(acc, qa, kb.T)
        out[tm, tn] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_paired_k_rope_qk(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    kT: torch.Tensor,
) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = kT.size(2)
    half = d // 2
    q5 = q.view(b, sq, h, 2, half)
    k4 = kT.view(b, h, 2, half, skv)
    out = torch.empty([b, h, sq, skv], dtype=q.dtype, device=q.device)
    for tb, th, tm, tn in hl.tile([b, h, sq, skv], block_size=[1, 1, None, None]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(half):
            x1 = q5[tb.begin, tm, th.begin, 0, tk].to(torch.float32)
            x2 = q5[tb.begin, tm, th.begin, 1, tk].to(torch.float32)
            c = cos[tm, tk].to(torch.float32)
            s = sin[tm, tk].to(torch.float32)
            o1 = (x1 * c - x2 * s).to(q.dtype)
            o2 = (x2 * c + x1 * s).to(q.dtype)
            acc = torch.addmm(acc, o1, k4[tb.begin, th.begin, 0, tk, tn])
            acc = torch.addmm(acc, o2, k4[tb.begin, th.begin, 1, tk, tn])
        out[tb.begin, th.begin, tm, tn] = acc.to(out.dtype)
    return out.view(b * h, sq, skv)


@helion.kernel(static_shapes=True, backend="cute")
def k_scale_dq_view_b(ds: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    bh, sq, skv = ds.size()
    b, _, h, d = k.size()
    c = math.sqrt(1.0 / math.sqrt(d))
    ds4 = ds.view(b, h, sq, skv)
    out = torch.empty([b, h, sq, d], dtype=ds.dtype, device=ds.device)
    for tb, th, tm, tn in hl.tile([b, h, sq, d], block_size=[1, 1, None, None]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(skv):
            kb = (k[tb.begin, tk, th.begin, tn].to(torch.float32) * c).to(k.dtype)
            acc = torch.addmm(acc, ds4[tb.begin, th.begin, tm, tk], kb)
        out[tb.begin, th.begin, tm, tn] = acc.to(out.dtype)
    return out.view(bh, sq, d)


@helion.kernel(static_shapes=True, backend="cute")
def k_cast_mm_side_b(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n, _ = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    wb = torch.empty([n, k], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            wt = w[tile_n, tile_k].to(x.dtype)
            if tile_m.begin == 0:
                wb[tile_n, tile_k] = wt
            acc = torch.addmm(acc, x[tile_m, tile_k], wt.T)
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out, wb


@helion.kernel(static_shapes=True, backend="cute")
def k_weight_cast_nk(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n, _ = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tn, tk].to(x.dtype).t())
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_mn_mask_zero_true(
    dy: torch.Tensor, mask: torch.Tensor, h: torch.Tensor
) -> torch.Tensor:
    k, m = dy.size()
    _, n = h.size()
    out = torch.empty([m, n], dtype=dy.dtype, device=dy.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = torch.where(mask[tk, tm], 0.0, dy[tk, tm]).to(dy.dtype).t()
            acc = torch.addmm(acc, a, h[tk, tn])
        out[tm, tn] = acc.to(dy.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_mn_mask_zero_false(
    dy: torch.Tensor, mask: torch.Tensor, h: torch.Tensor
) -> torch.Tensor:
    k, m = dy.size()
    _, n = h.size()
    out = torch.empty([m, n], dtype=dy.dtype, device=dy.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = torch.where(mask[tk, tm], dy[tk, tm], 0.0).to(dy.dtype).t()
            acc = torch.addmm(acc, a, h[tk, tn])
        out[tm, tn] = acc.to(dy.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_mn_mul_sw128(dy: torch.Tensor, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    k, m = dy.size()
    _, n = h.size()
    out = torch.empty([m, n], dtype=dy.dtype, device=dy.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = (dy[tk, tm] * x[tk, tm]).to(dy.dtype).t()
            acc = torch.addmm(acc, a, h[tk, tn])
        out[tm, tn] = acc.to(dy.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def k_weight_cast_kn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn].to(x.dtype))
        out[tm, tn] = acc.to(x.dtype)
    return out
