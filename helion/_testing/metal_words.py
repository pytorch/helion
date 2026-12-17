"""Kernels the Metal tests of ``:`` slices over packed 4-bit codes share: the
CPU-only ``test/test_metal_words.py`` renders them and the GPU module
``test/test_metal_words_mps.py`` runs them.  A 32-bit word holds 8 codes,
element ``8 w + j`` of a row in nibble ``j`` of word ``w``, as a split-layout
4-bit KV cache stores them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from helion.language import Tile

F32 = torch.float32
S = {"backend": "metal", "static_shapes": True}


@helion.kernel(**S)
def dequant_rows(words: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """words [M, 16] int32, scales [M, 4] fp16: element ``e`` of a row is its
    code times its 32-element group's scale.  ``hl.arange(128)`` over the
    ``:`` dim of the stored row gathers each element's word and scale."""
    m = words.size(0)
    out = torch.empty([m, 128], dtype=F32, device=words.device)
    for tile_m in hl.tile(m):
        e = hl.arange(128)
        codes = (words[tile_m, e // 8] >> ((e % 8) * 4)) & 15
        out[tile_m, :] = codes.to(F32) * scales[tile_m, e // 32].to(F32)
    return out


@helion.kernel(**S)
def word_scales(words: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """words [M, 16] int32, scales [M, 4] fp16: each word times its group's
    scale, gathered by ``hl.arange(16)`` over the words' ``:`` dim."""
    m = words.size(0)
    out = torch.empty([m, 16], dtype=F32, device=words.device)
    for tile_m in hl.tile(m):
        wi = hl.arange(16)
        out[tile_m, :] = words[tile_m, :].to(F32) * scales[tile_m, wi // 4].to(F32)
    return out


@helion.kernel(**S)
def table_columns(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """x [M, D], table [D]: each column times its table entry, gathered by
    ``hl.arange(d)``.  A ``:`` dim of 100 walks 104 or 128 positions, so the
    gather's positions past the extent are masked."""
    m, d = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        e = hl.arange(d)
        out[tile_m, :] = x[tile_m, :] * table[e][None, :]
    return out


@helion.kernel(**S)
def strided_positions(x: torch.Tensor) -> torch.Tensor:
    """x [M, D] + (16 + 2 * column): ``hl.arange(16, 16 + 2 * d, 2)``, a
    range of the ``:`` dim's extent with a start and a step."""
    m, d = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        e = hl.arange(16, 16 + 2 * d, 2)
        out[tile_m, :] = x[tile_m, :] + e[None, :].to(x.dtype)
    return out


def nibbles(w: torch.Tensor, dtype: torch.dtype) -> list[torch.Tensor]:
    """The 8 codes of each word, nibble ``j`` as part ``j``, as ``dtype``."""
    return [((w >> (4 * j)) & 15).to(dtype) for j in range(8)]


def codes_of(words: torch.Tensor) -> torch.Tensor:
    """The codes of words ``[..., W]`` as ``[..., 8 W]`` (host reference)."""
    shifts = 4 * torch.arange(8, device=words.device, dtype=words.dtype)
    return ((words[..., None] >> shifts) & 15).flatten(-2)


@helion.kernel(**S)
def words_rhs_n(p: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
    """p [M, K] fp16 @ the codes [K, 128] of words [K, 16]: each word's 8
    codes, stacked into its row's ``:`` dim of words, are the rhs's whole N."""
    m, k = p.size()
    out = torch.empty([m, 128], dtype=F32, device=p.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, 128], dtype=F32)
        for tile_k in hl.tile(k):
            w = words[tile_k, :]
            b = torch.stack(nibbles(w, p.dtype), dim=2).reshape([w.size(0), 128])
            acc = torch.addmm(acc, p[tile_m, tile_k], b)
        out[tile_m, :] = acc
    return out


@helion.kernel(**S)
def words_rhs_k(q: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
    """q [M, 128] fp16 @ the codes of words [N, 16], transposed to [128, N]:
    each word's 8 codes, stacked into the ``:`` dim of the words, are the
    rhs's whole K, as attention's dequantized keys.  (The ``hl.specialize``
    calls matter only under dynamic shapes: ``words_rhs_k_specialized``.)"""
    hl.specialize(q.size(1))
    hl.specialize(words.size(1))
    m = q.size(0)
    n = words.size(0)
    out = torch.empty([m, n], dtype=F32, device=q.device)
    for tile_m, tile_n in hl.tile([m, n]):
        # q's head dim first: the thread plan gives it, the op's K, the
        # threads, and the words' dim lanes.
        x = q[tile_m, :]
        w = words[tile_n, :].T
        b = torch.stack(nibbles(w, q.dtype), dim=1).reshape([128, w.size(1)])
        out[tile_m, tile_n] = hl.dot(x, b, out_dtype=F32)
    return out


# ``words_rhs_k`` under dynamic shapes: the words' ``:`` dim, fixed by
# ``hl.specialize``, keeps a SymInt size, and one binding serves every N.
words_rhs_k_specialized = helion.kernel(
    words_rhs_k.fn, backend="metal", static_shapes=False
)


@helion.kernel(**S)
def words_rhs_batched(p: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
    """``words_rhs_n`` batched: p [B, M, K] fp16 by the codes [B, K, 128] of
    words [B, K, 16]."""
    bsz, m, k = p.size()
    out = torch.empty([bsz, m, 128], dtype=F32, device=p.device)
    for tile_b, tile_m in hl.tile([bsz, m], block_size=[1, None]):
        acc = hl.zeros([tile_b, tile_m, 128], dtype=F32)
        for tile_k in hl.tile(k):
            w = words[tile_b, tile_k, :]
            b = torch.stack(nibbles(w, p.dtype), dim=3).reshape(
                [w.size(0), w.size(1), 128]
            )
            acc = torch.baddbmm(acc, p[tile_b, tile_m, tile_k], b)
        out[tile_b, tile_m, :] = acc
    return out


@helion.kernel(**S)
def parts_beside_factored_k(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """x [M, K] fp16 by a rhs [K, 32] stacked over v's ':' 16 into N, along a
    K of 2 * a registered block: the rhs is the same in every row, so it
    holds one element per thread along K."""
    m, k = x.size()
    out = torch.empty([m, 32], dtype=F32, device=x.device)
    bk = hl.register_block_size(k // 2)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, 32], dtype=F32)
        for tile_k in hl.tile(k // 2, block_size=bk):
            lhs = x[tile_m, 2 * tile_k.begin : 2 * tile_k.begin + 2 * bk]
            part = hl.full([2 * bk, 16], 1.0, dtype=x.dtype) + v[None, :]
            rhs = torch.stack([part, part], dim=2).reshape(2 * bk, 32)
            acc = hl.dot(lhs, rhs, acc=acc)
        out[tile_m, :] = acc
    return out


@helion.kernel(**S)
def stacked_k_batched(p: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """p [B, M, 2K] fp16 by w [B, K, N] stacked with -w into K, a K loop's
    tile: row ``2 k + r`` of the rhs is ``w[k]`` for ``r = 0`` and ``-w[k]``
    for ``r = 1``."""
    bsz, m, k2 = p.size()
    n = w.size(2)
    out = torch.empty([bsz, m, n], dtype=F32, device=p.device)
    bk = hl.register_block_size(k2 // 2)
    for tile_b, tile_m in hl.tile([bsz, m], block_size=[1, None]):
        for tile_n in hl.tile(n):
            acc = hl.zeros([tile_b, tile_m, tile_n], dtype=F32)
            for tile_k in hl.tile(k2 // 2, block_size=bk):
                s = 2 * tile_k.begin
                wt = w[tile_b, tile_k, tile_n]
                rhs = torch.stack([wt, -wt], dim=2).reshape(
                    [wt.size(0), 2 * wt.size(1), wt.size(2)]
                )
                acc = torch.baddbmm(acc, p[tile_b, tile_m, s : s + 2 * bk], rhs)
            out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def words_rhs_k_tiled(x: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
    """x [M, 8 KW] fp16 @ the codes [8 KW, N] of words [KW, N], whose word
    ``w`` of column ``n`` holds rows ``8 w`` to ``8 w + 7``: each K tile of
    words stacks its codes into the op's K (``8 * bk``)."""
    m = x.size(0)
    kw, n = words.size()
    out = torch.empty([m, n], dtype=F32, device=x.device)
    bk = hl.register_block_size(kw)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(kw, block_size=bk):
            w = words[tile_k, tile_n]
            b = torch.stack(nibbles(w, x.dtype), dim=1).reshape(
                [8 * tile_k.block_size, tile_n.block_size]
            )
            s = 8 * tile_k.begin
            acc = hl.dot(x[tile_m, s : s + 8 * bk], b, acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(**S)
def words_two_matmuls(
    q: torch.Tensor, kw: torch.Tensor, vw: torch.Tensor
) -> torch.Tensor:
    """``(q @ K^T) @ V`` over key tiles, K and V the codes of 4-bit words
    [N, 16]: attention's two ops with no softmax.  The words' ``:`` dim runs
    in lanes around the key loop, which holds both ops."""
    r, d = q.size()
    n = kw.size(0)
    hl.specialize(d)
    out = torch.empty([r, d], dtype=F32, device=q.device)
    for tile_r in hl.tile(r):
        acc = hl.zeros([tile_r, d], dtype=F32)
        for tile_n in hl.tile(n):
            x = q[tile_r, :]
            k = kw[tile_n, :].T
            kt = torch.stack(nibbles(k, q.dtype), dim=1).reshape([128, k.size(1)])
            s = hl.dot(x, kt, out_dtype=F32)
            v = vw[tile_n, :]
            vt = torch.stack(nibbles(v, q.dtype), dim=2).reshape([v.size(0), 128])
            acc = torch.addmm(acc, s.to(q.dtype), vt)
        out[tile_r, :] = acc
    return out


def _deq_words(
    words: torch.Tensor,
    sc: torch.Tensor,
    g: int,
    tile_n: Tile,
    qat: object,
    dtype: torch.dtype,
    transposed: bool,
) -> torch.Tensor:
    """A key tile's values from its [n, 16] words (element ``8 w + j`` is
    nibble ``j`` of word ``w``) and the fp16 pairs ``(a, b)`` of their
    32-element groups, gathered by ``hl.arange(16)``: ``c * a + b`` (q41) or
    ``(c + b) * a`` (qat) in float32, in ``dtype``: [n, 128], or [128, n]
    with ``transposed``."""
    wi = hl.arange(16)
    a = sc[tile_n, g, (wi // 4) * 2].to(F32)
    b = sc[tile_n, g, (wi // 4) * 2 + 1].to(F32)
    if transposed:
        words, a, b = words.T, a.T, b.T
    parts = []
    for j in range(8):
        c = ((words >> (4 * j)) & 15).to(F32)
        parts.append(((c + b) * a if qat else c * a + b).to(dtype))
    if transposed:
        return torch.stack(parts, dim=1).reshape([128, words.size(1)])
    return torch.stack(parts, dim=2).reshape([words.size(0), 128])


@helion.kernel(**S)
def words_attention(
    q: torch.Tensor,
    kc: torch.Tensor,
    ks: torch.Tensor,
    vc: torch.Tensor,
    vs: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    chunks: int,
    qat: hl.constexpr,
    stack_v: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flash decoding over a 4-bit KV cache split into words: q [G, R, D]
    (rows ``r`` of query head ``r // T``, token ``r % T``), kc / vc [S, G,
    16] int32 words, ks / vs [S, G, 8] fp16 ``(a, b)`` pairs per 32-element
    group, pos [T] (row ``r`` sees keys ``0 .. pos[0] + r % T``).  Returns o
    [chunks, G, R, D], each key range's normalized output, and lse [chunks,
    G, R] (base 2).  K is dequantized transposed, each word's codes stacked
    into the head dim; V the same way with ``stack_v``, else element by
    element at ``hl.arange(d)``."""
    g, r, d = q.size()
    t = pos.size(0)
    hl.specialize(d)
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = scale * 1.44269504
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, 1, None]):
        gi = tile_g.begin
        start = pos[0]
        live = start + t
        span = (live + chunks - 1) // chunks
        begin = tile_c.begin * span
        end = torch.minimum(begin + span, live)
        last = start + tile_r.index % t
        m_i = hl.full([tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_r], dtype=F32)
        acc = hl.zeros([tile_r, d], dtype=F32)
        for tile_n in hl.tile(begin, end):
            qt = q[gi, tile_r, :]
            kdt = _deq_words(kc[tile_n, gi, :], ks, gi, tile_n, qat, q.dtype, True)
            qk = hl.dot(qt, kdt, out_dtype=F32)
            qk = torch.where(
                tile_n.index[None, :] <= last[:, None], qk * qk_scale, float("-inf")
            )
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            m_sub = torch.where(m_ij == float("-inf"), 0.0, m_ij)
            p = torch.exp2(qk - m_sub[:, None])
            alpha = torch.exp2(m_i - m_sub)
            l_i = l_i * alpha + torch.sum(p, -1)
            if stack_v:
                vd = _deq_words(vc[tile_n, gi, :], vs, gi, tile_n, qat, q.dtype, False)
            else:
                e = hl.arange(d)
                vq = ((vc[tile_n, gi, e // 8] >> ((e % 8) * 4)) & 15).to(F32)
                va = vs[tile_n, gi, (e // 32) * 2].to(F32)
                vb = vs[tile_n, gi, (e // 32) * 2 + 1].to(F32)
                vd = ((vq + vb) * va if qat else vq * va + vb).to(q.dtype)
            acc = torch.addmm(acc * alpha[:, None], p.to(q.dtype), vd)
            m_i = m_ij
        o[tile_c.begin, gi, tile_r, :] = acc / torch.where(l_i > 0, l_i, 1.0)[:, None]
        lse[tile_c.begin, gi, tile_r] = m_i + torch.log2(l_i)
    return o, lse


@helion.kernel(**S)
def words_attention_whole(
    q: torch.Tensor,
    kc: torch.Tensor,
    ks: torch.Tensor,
    vc: torch.Tensor,
    vs: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Attention of q [G, R, D] over all S keys of a 4-bit cache in words
    (``words_attention``'s layout, q41), K and V stacked into the head dim, in
    one key range of static bounds: S a multiple of the key tile makes every
    tile whole, and its loads unmasked."""
    g, r, d = q.size()
    s = kc.size(0)
    hl.specialize(d)
    o = torch.empty([g, r, d], dtype=F32, device=q.device)
    qk_scale = scale * 1.44269504
    for tile_g, tile_r in hl.tile([g, r], block_size=[1, None]):
        gi = tile_g.begin
        m_i = hl.full([tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_r], dtype=F32)
        acc = hl.zeros([tile_r, d], dtype=F32)
        for tile_n in hl.tile(s):
            qt = q[gi, tile_r, :]
            kdt = _deq_words(kc[tile_n, gi, :], ks, gi, tile_n, False, q.dtype, True)
            qk = hl.dot(qt, kdt, out_dtype=F32) * qk_scale
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp2(qk - m_ij[:, None])
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            vd = _deq_words(vc[tile_n, gi, :], vs, gi, tile_n, False, q.dtype, False)
            acc = torch.addmm(acc * alpha[:, None], p.to(q.dtype), vd)
            m_i = m_ij
        o[gi, tile_r, :] = acc / l_i[:, None]
    return o
