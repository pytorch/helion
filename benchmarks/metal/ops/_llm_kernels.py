"""Helion kernels for the benchmark's LLM-inference operators (qmm_affine4 and
qmv_affine4 run ``_affine_qmm_rounded``, which copies ``affine_qmm``'s decode
and ``affine_qmv``'s loop).

They come from a study of LLM decoding on Apple GPUs, where they replaced
nodes of an ExecuTorch (MLX backend) program: quantized matmuls straight from
MLX's affine format and from raw GGUF Q6_K bytes, the RMSNorm -> add ->
RMSNorm between decoder layers, the per-head q/k RMSNorm with its rotary
embedding, and split-key (flash-decoding) attention for a few query rows
against a KV cache.

Each is plain Helion: nothing is fixed to a shape, a bit width or a lowering
beyond what the inputs say, and the autotuner picks the tiles and the Metal
lowering (MPP's cooperative matmul, simdgroup fragments or scalar loops) for
each shape.  ``affine_qmv`` is the matrix-vector variant of ``affine_qmm``
for decoding one or a few rows.  ``q6k_qmm``'s forms up to 16 rows are the
benchmark's own rather than the study's: the study's kernel rounded every
weight to fp16, which the benchmark's llama.cpp baseline does only past 16
rows (see its docstring).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

F32 = torch.float32

#: Bytes of one GGUF Q6_K super-block of 256 weights: ql[128], qh[64],
#: int8 scales[16], fp16 d.
Q6K_BLOCK_BYTES = 210
QK_K = 256


@helion.kernel(backend="metal", static_shapes=True)
def affine_qmm(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    """x @ W.T for W in MLX's affine format: W[n, k] = scales[n, g] * q +
    biases[n, g], g = k // group, the codes q packed little-endian into MLX's
    uint32 words, passed viewed as int16 words w [N, K * bits / 16]; scales
    and biases [N, K / group].  The bit width and the group size follow from
    the shapes.  A width that divides 16 reads one int16 word per code; any
    other width reads two for every code, which covers the codes that
    straddle a word boundary (3 bits: 2 of every 16; 5 bits: 4 of every 16;
    6 bits: 2 of every 8).  The product runs on fp32 operands and accumulates
    in fp32.

    This is the kernel as the study's ExecuTorch program runs it.  The
    benchmark's qmm_affine4 runs ``affine_qmm_rounded``
    (``_affine_qmm_rounded.py``), a copy of it that rounds the weight to x's
    dtype from 4 rows and takes ``affine_qmv``'s mat-vec form below them."""
    m, k = x.size()
    n, kw = w.size()
    bits = 16 * kw // k
    group = k // scales.size(1)
    mask = (1 << bits) - 1
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            bit = tile_k.index * bits
            lo = w[tile_n, bit // 16].to(torch.int32) & 0xFFFF
            if 16 % bits == 0:
                q = (lo >> (bit % 16)[None, :]) & mask
            else:
                nxt = torch.clamp(bit // 16 + 1, max=kw - 1)
                hi = w[tile_n, nxt].to(torch.int32) & 0xFFFF
                q = ((lo | (hi << 16)) >> (bit % 16)[None, :]) & mask
            grp = tile_k.index // group
            deq = q.to(F32) * scales[tile_n, grp].to(F32) + biases[tile_n, grp].to(F32)
            # fp32 operands: the weight is not rounded to x's dtype.  Which
            # rows MLX rounds it for depends on the bit width, the shapes and
            # the GPU; ``affine_qmm_rounded``'s docstring gives qmm_affine4's
            # case (4-bit weights at the benchmark's sizes on an M5).
            acc = torch.addmm(acc, x[tile_m, tile_k].to(F32), deq.T)
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def q6k_qmm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x @ W.T for W held as raw GGUF Q6_K bytes, weight [N, K / 256 * 210]
    (uint8).  Weight k of row n lies in super-block k // 256 at position
    p = k % 256: half h = p // 128, quarter g = (p % 128) // 32, lane
    l = p % 32.  Its 6-bit code is nibble g // 2 of ql[64 h + 32 (g % 2) + l]
    below bits 2 g of qh[32 h + l], and its value
    d * scales[8 h + 2 g + l // 16] * (code - 32) (llama.cpp's
    dequantize_row_q6_K), scales[p // 16] being its 16-weight group's.

    x is float32, as llama.cpp keeps activations, and so is the result.  The
    precision follows that of llama.cpp b13311's kernels, which the benchmark's
    baseline runs, by the number of rows M.  At one row the mat-vec
    (``kernel_mul_mv_q6_K``) applies the scales to partial sums in float32
    (four products of a group a thread, each sum times its group's scale, four
    groups added, then times d).  At 2 to 16 rows the few-row MMA kernels
    dequantize each weight exactly in float32 and multiply float32 operands.
    Past 16 rows the tensor mat-mat (``kernel_mul_mm_tensor``) rounds each
    weight to half and multiplies it with the activations truncated to 10
    mantissa bits, as TF32 holds them (``matmul2d``'s relaxed precision on an
    M5), accumulating in float32.  This kernel takes the form fixed by the row
    count it is bound to.  At one row, in the layout of
    ``_affine_qmm_rounded``'s mat-vec form, a thread holds units of 64 weights,
    one half's 16 lanes in its four quarters, which share their ql and qh bytes
    as llama.cpp's threads share them; it sums each quarter's group of 16
    products in float32 and scales the sum by d times the group's scale, exact
    in float32: llama.cpp's operands, with its multiplications by the scale and
    by d and its additions placed differently, so the two differ by float32
    rounding of the intermediate terms.  From two rows, a matmul: of x and the
    weights exact in float32 up to 16 rows; past them, of the weights rounded
    to half and x rounded to fp16, accumulating in float32.  Helion's MPP
    matmul has no relaxed precision setting, so x is rounded rather than
    truncated to TF32: the same 10 mantissa bits, with round-to-nearest-even's
    half the error of truncation, in fp16's narrower exponent range (overflow
    past 65504, subnormals below 2**-14)."""
    m, k = x.size()
    n = weight.size(0)
    # The form, fixed for the row count the kernel is bound to.  Both take
    # the format's sizes as literals (QK_K = 256, Q6K_BLOCK_BYTES = 210, 16
    # weights a scale): Helion lifts module-level names into kernel
    # arguments, so dividing by QK_K would divide by a runtime value per
    # element (1.4-3.4x slower on an M4 Max at 1 and 8 rows).
    matvec = m == 1
    # llama.cpp b13311 multiplies in float32 up to 16 rows (its few-row MMA
    # kernels) and rounds the weights to half past them (its tensor
    # mat-mat, whose relaxed precision truncates the activations).
    float_weights = m <= 16
    units = k // 64
    if matvec:
        unit_block = hl.register_block_size(1, units)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        if matvec:
            # pyrefly: ignore [unbound-name]
            parts = hl.zeros([tile_m, tile_n, unit_block], dtype=F32)
            # pyrefly: ignore [unbound-name]
            for tile_u in hl.tile(units, block_size=unit_block):
                # Unit u: super-block u // 4, half h = (u % 4) // 2, lanes
                # l = 16 (u % 2) + v, v < 16, of its four quarters g, whose
                # weights 128 h + 32 g + l share bytes: ql[64 h + l] holds
                # quarters 0 and 2, ql[64 h + 32 + l] quarters 1 and 3, and
                # qh[32 h + l] all four; quarter g's group scale is
                # scales[8 h + 2 g + u % 2].
                u = tile_u.index
                blk = u // 4
                base = blk * 210
                h = (u % 4) // 2
                lh = u % 2
                ql_at = base + 64 * h + 16 * lh
                qh_at = base + 128 + 32 * h + 16 * lh
                sc_at = base + 192 + 8 * h + lh
                first = blk * 256 + 128 * h + 16 * lh
                d_lo = weight[tile_n, base + 208].to(torch.int32)
                d_hi = weight[tile_n, base + 209].to(torch.int32)
                d = (d_lo | (d_hi << 8)).to(torch.int16).view(torch.float16)
                # pyrefly: ignore [unbound-name]
                dot0 = hl.zeros([tile_m, tile_n, unit_block], dtype=F32)
                # pyrefly: ignore [unbound-name]
                dot1 = hl.zeros([tile_m, tile_n, unit_block], dtype=F32)
                # pyrefly: ignore [unbound-name]
                dot2 = hl.zeros([tile_m, tile_n, unit_block], dtype=F32)
                # pyrefly: ignore [unbound-name]
                dot3 = hl.zeros([tile_m, tile_n, unit_block], dtype=F32)
                for v in hl.static_range(16):
                    qa = weight[tile_n, ql_at + v].to(torch.int32)
                    qb = weight[tile_n, ql_at + 32 + v].to(torch.int32)
                    qh = weight[tile_n, qh_at + v].to(torch.int32)
                    c0 = (qa & 0xF) | ((qh & 3) << 4)
                    c1 = (qb & 0xF) | (((qh >> 2) & 3) << 4)
                    c2 = (qa >> 4) | (((qh >> 4) & 3) << 4)
                    c3 = (qb >> 4) | (((qh >> 6) & 3) << 4)
                    x0 = x[tile_m, first + v].to(F32).unsqueeze(1)
                    x1 = x[tile_m, first + 32 + v].to(F32).unsqueeze(1)
                    x2 = x[tile_m, first + 64 + v].to(F32).unsqueeze(1)
                    x3 = x[tile_m, first + 96 + v].to(F32).unsqueeze(1)
                    dot0 = dot0 + (c0 - 32).to(F32).unsqueeze(0) * x0
                    dot1 = dot1 + (c1 - 32).to(F32).unsqueeze(0) * x1
                    dot2 = dot2 + (c2 - 32).to(F32).unsqueeze(0) * x2
                    dot3 = dot3 + (c3 - 32).to(F32).unsqueeze(0) * x3
                df = d.to(F32)
                s0 = weight[tile_n, sc_at].view(torch.int8).to(F32) * df
                s1 = weight[tile_n, sc_at + 2].view(torch.int8).to(F32) * df
                s2 = weight[tile_n, sc_at + 4].view(torch.int8).to(F32) * df
                s3 = weight[tile_n, sc_at + 6].view(torch.int8).to(F32) * df
                parts = (
                    parts
                    + dot0 * s0.unsqueeze(0)
                    + dot1 * s1.unsqueeze(0)
                    + dot2 * s2.unsqueeze(0)
                    + dot3 * s3.unsqueeze(0)
                )
            out[tile_m, tile_n] = parts.sum(2).to(x.dtype)
        else:
            acc = hl.zeros([tile_m, tile_n], dtype=F32)
            for tile_k in hl.tile(k):
                kk = tile_k.index
                base = (kk // 256) * 210
                p = kk % 256
                h = p // 128
                g = (p % 128) // 32
                lane = p % 32
                ql = weight[tile_n, base + 64 * h + 32 * (g % 2) + lane].to(torch.int32)
                qh = weight[tile_n, base + 128 + 32 * h + lane].to(torch.int32)
                sc = weight[tile_n, base + 192 + 8 * h + 2 * g + lane // 16]
                d_lo = weight[tile_n, base + 208].to(torch.int32)
                d_hi = weight[tile_n, base + 209].to(torch.int32)
                code = ((ql >> (4 * (g // 2))[None, :]) & 0xF) | (
                    ((qh >> (2 * g)[None, :]) & 3) << 4
                )
                d = (d_lo | (d_hi << 8)).to(torch.int16).view(torch.float16).to(F32)
                deq = d * sc.view(torch.int8).to(F32) * (code - 32).to(F32)
                if float_weights:
                    acc = torch.addmm(acc, x[tile_m, tile_k].to(F32), deq.T)
                else:
                    half = torch.float16
                    acc = torch.addmm(acc, x[tile_m, tile_k].to(half), deq.T.to(half))
            out[tile_m, tile_n] = acc.to(x.dtype)
    return out


def _rms_round(xf: torch.Tensor, inv: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (xf * inv).to(dtype).to(F32)


@helion.kernel(backend="metal", static_shapes=True)
def rms_norm_add_rms_norm(
    x: torch.Tensor,
    res: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    eps1: float,
    eps2: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """h = res + rms_norm(x) * w1 and rms_norm(h) * w2 in one pass over the
    rows: x, res [M, H] (fp16 or bf16).  Each value is rounded to x's dtype
    where MLX's RMSNorm and add round it."""
    m, hd = x.size()
    dt = x.dtype
    h_out = torch.empty_like(res)
    n_out = torch.empty_like(res)
    for tile_m in hl.tile(m):
        xf = x[tile_m, :].to(F32)
        inv = torch.rsqrt(torch.sum(xf * xf, -1) / hd + eps1)
        normed = (w1[None, :].to(F32) * _rms_round(xf, inv[:, None], dt)).to(dt)
        hb = (res[tile_m, :].to(F32) + normed.to(F32)).to(dt)
        h_out[tile_m, :] = hb
        hf = hb.to(F32)
        inv2 = torch.rsqrt(torch.sum(hf * hf, -1) / hd + eps2)
        n_out[tile_m, :] = (w2[None, :].to(F32) * _rms_round(hf, inv2[:, None], dt)).to(
            dt
        )
    return h_out, n_out


@helion.kernel(backend="metal", static_shapes=True)
def head_rmsnorm_rope(
    x: torch.Tensor,
    w: torch.Tensor,
    pos: torch.Tensor,
    inv_freq: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Per-head RMSNorm (with weight) and half-split (NeoX) rotary embedding
    of an attention input, written head-major for the attention: x
    [R, H, 2, D/2] (a q or k projection's [R, H * D], each head's halves),
    w [2, D/2], pos [R] (int64), inv_freq [D/2] (fp32) -> [H, R, 2, D/2].

    Per row and head: n = w * round(x * rsqrt(mean(x^2) + eps)) (MLX's
    RMSNorm: the normalized value rounded to x's dtype, then the weight
    multiplied in that dtype); then with x1, x2 = n's halves and angle =
    pos * inv_freq: (x1 cos - x2 sin | x1 sin + x2 cos), rounded to x's
    dtype."""
    r, h, two, half = x.size()
    hl.specialize(two)
    hl.specialize(half)
    out = torch.empty([h, r, two, half], dtype=x.dtype, device=x.device)
    for tile_r, tile_h in hl.tile([r, h]):
        a = x[tile_r, tile_h, 0, :].to(F32)
        b = x[tile_r, tile_h, 1, :].to(F32)
        ss = torch.sum(a * a, dim=-1) + torch.sum(b * b, dim=-1)
        rstd = torch.rsqrt(ss / (2 * half) + eps)
        x1 = ((a * rstd[:, :, None]).to(x.dtype) * w[0, :][None, None, :]).to(F32)
        x2 = ((b * rstd[:, :, None]).to(x.dtype) * w[1, :][None, None, :]).to(F32)
        ang = pos[tile_r].to(F32)[:, None] * inv_freq[None, :]
        c = torch.cos(ang)[:, None, :]
        s = torch.sin(ang)[:, None, :]
        out[tile_h, tile_r, 0, :] = (x1 * c - x2 * s).permute(1, 0, 2).to(x.dtype)
        out[tile_h, tile_r, 1, :] = (x1 * s + x2 * c).permute(1, 0, 2).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def gqa_attention_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor,
    scale: float,
    chunks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention of a few query rows against a KV cache, split over key
    chunks (flash decoding).  q [G, R, D] holds the query rows of each KV
    head's group of query heads, k and v [G, L, D], mask [Tm, L] (bool,
    True = attend; row r uses mask row r % Tm).  Each of the ``chunks``
    covers ceil(L / chunks) keys and writes its normalized partial output
    o [chunks, G, R, D] (fp32) and base-2 log-sum-exp [chunks, G, R];
    ``gqa_attention_combine`` merges them.  The split gives one threadgroup
    per (chunk, KV head, row tile) instead of per (KV head, row tile)."""
    g, r, d = q.size()
    n = k.size(1)
    t = mask.size(0)
    hl.specialize(d)
    hl.specialize(t)
    # The op derives chunks from the static key count: a constant span lets
    # the compiler bound each chunk's key loop.
    chunks = hl.specialize(chunks)
    span = (n + chunks - 1) // chunks
    o = torch.empty([chunks, g, r, d], dtype=F32, device=q.device)
    lse = torch.empty([chunks, g, r], dtype=F32, device=q.device)
    qk_scale = scale * 1.44269504  # exp2
    for tile_c, tile_g, tile_r in hl.tile([chunks, g, r], block_size=[1, None, None]):
        begin = tile_c.begin * span
        end = min(begin + span, n)
        m_i = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        l_i = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        qt = q[tile_g, tile_r, :]
        for tile_n in hl.tile(begin, end):
            kt = k[tile_g, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=F32)
            allowed = mask[tile_r.index % t, tile_n]
            qk = torch.where(allowed[None, :, :], qk * qk_scale, float("-inf"))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            # While every key so far is masked the max is -inf: subtract 0
            # instead, so exp2 gives 0 rather than exp2(-inf - -inf) = nan.
            m_sub = torch.where(m_ij == float("-inf"), 0.0, m_ij)
            p = torch.exp2(qk - m_sub[:, :, None])
            alpha = torch.exp2(m_i - m_sub)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_g, tile_n, :])
            m_i = m_ij
        o[tile_c.begin, tile_g, tile_r, :] = (
            acc / torch.where(l_i > 0, l_i, 1.0)[:, :, None]
        )
        lse[tile_c.begin, tile_g, tile_r] = m_i + torch.log2(l_i)
    return o, lse


@helion.kernel(backend="metal", static_shapes=True)
def gqa_attention_combine(
    o: torch.Tensor, lse: torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """Merge gqa_attention_partial's chunks in one pass over them: out =
    sum_c w_c o_c / sum_c w_c, w_c = 2^(lse_c - running max); a chunk whose
    keys are all masked has lse -inf and weight 0.  Written in like's dtype
    and shape [G, R, D]."""
    chunks, g, r, d = o.size()
    hl.specialize(d)
    out = torch.empty_like(like)
    for tile_g, tile_r in hl.tile([g, r]):
        m = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        wsum = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        for tile_c in hl.tile(chunks, block_size=1):
            ls = lse[tile_c.begin, tile_g, tile_r]
            m_new = torch.maximum(m, ls)
            m_sub = torch.where(m_new == float("-inf"), 0.0, m_new)
            keep = torch.exp2(m - m_sub)
            w = torch.exp2(ls - m_sub)
            acc = (
                acc * keep[:, :, None]
                + w[:, :, None] * o[tile_c.begin, tile_g, tile_r, :]
            )
            wsum = wsum * keep + w
            m = m_new
        out[tile_g, tile_r, :] = (
            acc / torch.where(wsum > 0, wsum, 1.0)[:, :, None]
        ).to(out.dtype)
    return out


def _codes(
    w: torch.Tensor, tile_n: hl.Tile, tile_k: hl.Tile, bits: int, words: int, vals: int
) -> list[tuple[torch.Tensor, int]]:
    """The ``vals`` codes of each pack in [tile_n, tile_k] as int32 and the
    power of two each carries, from the pack's ``words`` int16 words,
    little-endian: code v sits at bit v * bits of the pack.  A code inside
    one word is masked in place (q * 2^s for its bit s in the word); one that
    straddles two words reads both and is shifted down (q * 2^0)."""
    mask = (1 << bits) - 1
    first = tile_k.index * words
    loaded = [w[tile_n, first + j].to(torch.int32) for j in hl.static_range(words)]
    codes = []
    for v in hl.static_range(vals):
        j, s = divmod(v * bits, 16)
        if s + bits <= 16:
            codes.append((loaded[j] & (mask << s), s))
        else:
            lo = (loaded[j] & 0xFFFF) >> s
            hi = loaded[j + 1] << (16 - s)
            codes.append(((lo | hi) & mask, 0))
    return codes


@helion.kernel(backend="metal", static_shapes=True)
def affine_qmv(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    """x @ W.T for W in MLX's affine format, the arguments as affine_qmm takes
    them, without matrix units: K is walked in packs of 16 codes, ``bits``
    int16 words each, one pack per thread and K step; each thread keeps a
    partial dot per row and the reduction over K after the loop sums them.
    A code at bit s of its word is masked in place, q * 2^s, against x
    pre-scaled by 2^-s (MLX's qdot), and a group's scale and bias apply once
    per pack and row: sum(q * x) * scale + sum(x) * bias."""
    m, k = x.size()
    n, kw = w.size()
    bits = 16 * kw // k
    group = k // scales.size(1)
    vals = 16
    words = bits
    packs = k // vals
    per_group = group // vals
    bk = hl.register_block_size(1, packs)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n, bk], dtype=F32)
        for tile_k in hl.tile(packs, block_size=bk):
            codes = _codes(w, tile_n, tile_k, bits, words, vals)
            dot = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            xs = hl.zeros([tile_m, bk], dtype=F32)
            first = tile_k.index * vals
            for v in hl.static_range(vals):
                q, s = codes[v]
                xi = x[tile_m, first + v].to(F32)
                xs = xs + xi
                xq = xi * (1.0 / (1 << s)) if s else xi
                dot = dot + q.to(F32).unsqueeze(0) * xq.unsqueeze(1)
            grp = tile_k.index // per_group
            sc = scales[tile_n, grp].to(F32)
            bi = biases[tile_n, grp].to(F32)
            acc = acc + dot * sc.unsqueeze(0) + xs.unsqueeze(1) * bi.unsqueeze(0)
        out[tile_m, tile_n] = acc.sum(2).to(x.dtype)
    return out
