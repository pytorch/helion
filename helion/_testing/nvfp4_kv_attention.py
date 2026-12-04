"""GQA-packed prefill attention over an NVFP4 KV cache, and its test inputs and reference.

``nvfp4_kv_prefill_attention`` is the Helion source the CuTe SM120 lowering
``helion._compiler.cute.nvfp4_attention_sm120`` proves (its structural matcher
follows this kernel op for op).  One program owns one kv head and a tile
of query positions for all ``G = H_q / H_kv`` q heads, so every decoded K/V
tile feeds the G heads.  The KV cache is in an NVFP4 format: per key
row, E2M1 codes packed two per byte (``*q``), one E4M3 scale per 16 values
(``*s``) and one fp32 scale (``*g``).  Sliding-window layers keep a ring of
``Lk`` slots (key ``pos`` lives in slot ``pos % Lk``).  The positions
(``kv_len`` and the first query's position) are read at run time from a small
int32 device tensor, so one compiled kernel serves every chunk of a chunked
prefill; the window is a compile-time constant (one kernel per layer kind).
"""

from __future__ import annotations

import math

import torch

import helion.language as hl

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e2m1(code: torch.Tensor) -> torch.Tensor:
    """The fp32 value of the E2M1 code in the low four bits of ``code``."""
    magnitude = code & 7
    exponent = magnitude >> 1
    mantissa = (magnitude & 1).to(torch.float32)
    subnormal = exponent == 0
    value = torch.where(
        subnormal,
        mantissa * 0.5,
        (1 << exponent).to(torch.float32) * 0.5 * (mantissa * 0.5 + 1.0),
    )
    return torch.where((code & 8) != 0, -value, value)


def nvfp4_kv_prefill_attention(
    q: torch.Tensor,
    kq: torch.Tensor,
    ks: torch.Tensor,
    kg: torch.Tensor,
    vq: torch.Tensor,
    vs: torch.Tensor,
    vg: torch.Tensor,
    pos: torch.Tensor,
    window: int,
    scale: float,
) -> torch.Tensor:
    """Causal (``window == 0``) or sliding-window attention of ``q [Hq, Lq, D]``
    over the NVFP4 KV cache.  ``pos``, an int32 device tensor ``[kv_len,
    q_offset]``, is read at run time: query row ``i`` is absolute position
    ``q_offset + i`` and sees the keys below ``kv_len`` (a flat cache holds
    ``Lk`` of them), back to ``window - 1`` positions earlier on a sliding layer.
    ``window`` is a compile-time constant (one kernel per layer kind)."""
    hq, lq, d = q.size()
    hkv, lk, _ = kq.size()
    d = hl.specialize(d)
    groups = hl.specialize(hq // hkv)
    window = hl.specialize(window)
    q4 = q.view(hkv, groups, lq, d)
    out = torch.empty_like(q)
    o4 = out.view(hkv, groups, lq, d)
    block_n = hl.register_block_size(16, 128)
    for tile_h, tile_m in hl.tile([hkv, lq], block_size=[1, None]):
        kvh = tile_h.begin
        bm = tile_m.block_size
        q16 = q4[kvh, :, tile_m, :].to(torch.float16).reshape(groups * bm, d)
        kv_len = pos[0]
        q_offset = pos[1]
        if window == 0:
            kv_len = torch.clamp(kv_len, max=lk)  # the flat cache holds lk positions
        qpos = q_offset + tile_m.index
        m_i = hl.full([groups * bm], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([groups * bm], dtype=torch.float32)
        acc = hl.zeros([groups * bm, d], dtype=torch.float32)
        end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_len)
        if window > 0:
            # the oldest key the first row sees that the ring of lk slots still holds
            start = torch.clamp(
                torch.maximum(q_offset + tile_m.begin - window + 1, kv_len - lk), min=0
            )
        else:
            start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):  # pyrefly: ignore[no-matching-overload]
            key = tile_n.index
            slot = key % lk if window > 0 else key
            kc = kq[kvh, slot, :].to(torch.int32)
            ksf = ks[kvh, slot, :].view(torch.float8_e4m3fn).to(torch.float32)
            ksb = (
                ksf[:, :, None]
                .expand(tile_n.block_size, d // 16, 8)
                .reshape(tile_n.block_size, d // 2)
            )
            k_lo = (_e2m1(kc & 15) * ksb).to(torch.float16)
            k_hi = (_e2m1(kc >> 4) * ksb).to(torch.float16)
            k16 = hl.join(k_lo, k_hi).reshape(tile_n.block_size, d)
            qk = hl.dot(q16, k16.T, out_dtype=torch.float32)
            gk = kg[kvh, slot]
            # exp2 form: log2(e) folded into the per-key score scale
            qk = qk * (gk * (scale * 1.4426950408889634))[None, :]
            visible = (key[None, :] <= qpos[:, None]) & (key[None, :] < end)
            if window > 0:
                visible = visible & (key[None, :] > qpos[:, None] - window)
            vis3 = (
                visible[None, :, :]
                .expand(groups, bm, tile_n.block_size)
                .reshape(groups * bm, tile_n.block_size)
            )
            qk = torch.where(vis3, qk, float("-inf"))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            safe_m = torch.where(m_ij > float("-inf"), m_ij, 0.0)
            p = torch.exp2(qk - safe_m[:, None])
            alpha = torch.exp2(m_i - safe_m)
            l_i = l_i * alpha + torch.sum(p, -1)
            vc = vq[kvh, slot, :].to(torch.int32)
            vsf = vs[kvh, slot, :].view(torch.float8_e4m3fn).to(torch.float32)
            gv = vg[kvh, slot]
            vs16 = (vsf * gv[:, None]).to(torch.float16).to(torch.float32)
            vsb = (
                vs16[:, :, None]
                .expand(tile_n.block_size, d // 16, 8)
                .reshape(tile_n.block_size, d // 2)
            )
            v_lo = (_e2m1(vc & 15) * vsb).to(torch.float16)
            v_hi = (_e2m1(vc >> 4) * vsb).to(torch.float16)
            v16 = hl.join(v_lo, v_hi).reshape(tile_n.block_size, d)
            acc = hl.dot(p.to(torch.float16), v16, acc=acc * alpha[:, None])
            m_i = m_ij
        inv_l = torch.where(l_i > 0, 1.0 / l_i, 0.0)
        o4[kvh, :, tile_m, :] = (
            (acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d)
        )
    return out


def nvfp4_kv_attention_args(
    lq: int,
    kv_len: int,
    window: int,
    lk: int,
    *,
    q_offset: int | None = None,
    hkv: int = 2,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> tuple[object, ...]:
    """Arguments of ``nvfp4_kv_prefill_attention``: random bf16 queries for
    ``hkv * 16`` q heads, a random KV cache of ``lk`` rows per kv head and the
    position tensor ``[kv_len, q_offset]`` (``q_offset`` defaults to
    ``kv_len - lq``: the queries are the last ``lq`` positions)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(16 * hkv, lq, 128, device=device, generator=gen).to(torch.bfloat16)
    k = torch.randn(hkv, lk, 128, device=device, generator=gen)
    v = torch.randn(hkv, lk, 128, device=device, generator=gen)
    offset = kv_len - lq if q_offset is None else q_offset
    return (
        q,
        *quantize_nvfp4_rows(k),
        *quantize_nvfp4_rows(v),
        torch.tensor([kv_len, offset], device=device, dtype=torch.int32),
        window,
        1.0 / math.sqrt(128),
    )


def quantize_nvfp4_rows(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x [H, L, D]`` fp32 -> (codes uint8 ``[H, L, D/2]``, E4M3 scales uint8
    ``[H, L, D/16]``, row scales fp32 ``[H, L]``) in the NVFP4 KV cache format."""
    h, length, d = x.shape
    g = x.abs().amax(-1) / (6.0 * 448.0)
    g = torch.where(g > 0, g, torch.ones_like(g))
    blocks = x.view(h, length, d // 16, 16)
    s = (blocks.abs().amax(-1) / (6.0 * g[..., None])).to(torch.float8_e4m3fn)
    sf = s.float() * g[..., None]
    sf = torch.where(sf == 0, torch.ones_like(sf), sf)
    v = blocks / sf[..., None]
    thresholds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    index = torch.bucketize(v.abs().clamp(max=6.0), thresholds).to(torch.uint8)
    codes = (index | ((v < 0).to(torch.uint8) << 3)).view(h, length, d)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()
    return packed, s.view(torch.uint8).contiguous(), g.contiguous()


def decode_nvfp4_rows(
    codes: torch.Tensor, scales: torch.Tensor, row_scales: torch.Tensor
) -> torch.Tensor:
    """The fp32 rows ``[H, L, D]`` of an NVFP4 KV cache tensor."""
    lut = torch.tensor(
        _E2M1_VALUES + tuple(-v for v in _E2M1_VALUES), device=codes.device
    )
    lo, hi = lut[(codes & 15).long()], lut[(codes >> 4).long()]
    x = torch.stack([lo, hi], -1).flatten(-2)
    block_scales = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    return x * block_scales * row_scales[..., None]


def nvfp4_kv_attention_reference(*args: object) -> torch.Tensor:
    """fp32 attention over the decoded KV cache for the arguments of
    ``nvfp4_kv_prefill_attention``; a query that sees no key gives zeros."""
    q, kq, ks, kg, vq, vs, vg, pos, window, scale = args
    assert isinstance(q, torch.Tensor) and isinstance(pos, torch.Tensor)
    assert isinstance(window, int) and isinstance(scale, float)
    hq, lq, _ = q.shape
    hkv, lk, _ = kq.shape  # pyrefly: ignore[missing-attribute]
    kv_len, q_offset = (int(v) for v in pos.tolist())
    if window == 0:
        kv_len = min(kv_len, lk)
    key = torch.arange(max(kv_len, 0), device=q.device)
    qpos = q_offset + torch.arange(lq, device=q.device)
    visible = key[None, :] <= qpos[:, None]
    if window > 0:
        visible &= (key[None, :] > qpos[:, None] - window) & (
            key[None, :] >= kv_len - lk
        )
        slot = key % lk
    else:
        slot = key
    keys = decode_nvfp4_rows(kq, ks, kg)[:, slot]  # pyrefly: ignore[bad-argument-type]
    values = decode_nvfp4_rows(vq, vs, vg)[:, slot]  # pyrefly: ignore[bad-argument-type]
    out = torch.zeros(hq, lq, 128, device=q.device)
    for h in range(hq):
        kvh = h // (hq // hkv)
        s = (q[h].float() @ keys[kvh].t()) * scale
        s = s.masked_fill(~visible, float("-inf"))
        p = torch.softmax(s, -1).nan_to_num(0.0)
        out[h] = p @ values[kvh]
    return out
