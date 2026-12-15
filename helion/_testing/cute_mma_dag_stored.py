"""16-bit matmuls of whole rows whose product is stored as it is, in the form
helion.inductor writes for a K in one block (the output an argument), and the
same matmuls read by a pointwise rounding first."""

from __future__ import annotations

import math

import torch

import helion.language as hl


def mm_stored(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([a.size(0), b.size(1)]):
        out[tile_y, tile_x] = torch.mm(a[tile_y, :], b[:, tile_x])


def mm_read(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_y, tile_x in hl.tile([a.size(0), b.size(1)]):
        product = torch.mm(a[tile_y, :], b[:, tile_x]).to(torch.float32)
        out[tile_y, tile_x] = product.to(out.dtype)


def bmm_stored(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile([a.size(0), a.size(1), b.size(2)]):
        out[tile_z, tile_y, tile_x] = torch.bmm(
            a[tile_z, tile_y, :], b[tile_z, :, tile_x]
        )


def bmm_read(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for tile_z, tile_y, tile_x in hl.tile([a.size(0), a.size(1), b.size(2)]):
        product = torch.bmm(a[tile_z, tile_y, :], b[tile_z, :, tile_x])
        out[tile_z, tile_y, tile_x] = product.to(torch.float32).to(out.dtype)


def rope_pair_qk(
    q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, kt: torch.Tensor
) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = kt.size(2)
    half = d // 2
    q5 = q.view(b, sq, h, 2, half)
    k4 = kt.view(b, h, 2, half, skv)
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


def scale_qk_bmm(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    c = math.sqrt(1.0 / math.sqrt(d))
    out = torch.empty([b, h, sq, skv], dtype=q.dtype, device=q.device)
    for tile_b, tile_h, tile_m, tile_n in hl.tile(
        [b, h, sq, skv], block_size=[1, 1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_d in hl.tile(d):
            qa = (
                q[tile_b.begin, tile_m, tile_h.begin, tile_d].to(torch.float32) * c
            ).to(q.dtype)
            kb = (
                k[tile_b.begin, tile_n, tile_h.begin, tile_d].to(torch.float32) * c
            ).to(k.dtype)
            acc = torch.addmm(acc, qa, kb.T)
        out[tile_b.begin, tile_h.begin, tile_m, tile_n] = acc.to(out.dtype)
    return out.view(b * h, sq, skv)


def seeded_carry_dot(
    a0: torch.Tensor, b0: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    bh, n, _c, d = k.size()
    dv = v.size(3)
    out = torch.empty([bh, d, dv], dtype=k.dtype, device=k.device)
    for tile_bh, tile_d, tile_dv in hl.tile([bh, d, dv], block_size=[1, None, None]):
        idx = tile_bh.id
        acc = hl.dot(a0[idx, :, tile_d].transpose(-2, -1), b0[idx, :, tile_dv])
        for i in hl.grid(n):
            acc = hl.dot(
                k[idx, i, :, tile_d].transpose(-2, -1),
                v[idx, i, :, tile_dv],
                acc=acc,
            )
        out[idx, tile_d, tile_dv] = acc.to(out.dtype)
    return out
