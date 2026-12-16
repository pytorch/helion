"""GQA-packed prefill attention over a BF16 KV pool in the batched-sequence layout, and its test inputs and reference.

``bf16_kv_prefill_attention`` is the Helion source the CuTe SM120 lowering
``helion._compiler.cute.bf16_kv_attention`` proves (its structural matcher
follows this kernel op for op).  It computes the prefill attention of a packed
step of sequences over a KV pool in the layout of ExecuTorch's off-graph KV
cache: each sequence keeps its keys and values in its own column of a
``[rows, columns, H_kv, D]`` BF16 storage, at row ``position % rows`` on a
sliding-window layer (a ring) and at row ``position`` on a global layer (a flat
history).  The step's segments come at run time from ``seq_info``, the int32
``[S, 4]`` table of ``(q_start, q_len, col, kv_end)`` rows the runtime writes:
query row ``q_start + r`` (``r < q_len``) of a segment is position ``kv_end -
q_len + r`` of the sequence in column ``col``; the rows no segment covers give
zeros (and a segment of ``q_len`` 0 covers none).  One compiled kernel therefore
serves every chunk of a chunked prefill and every packing of sequences into a
step; the window is a compile-time constant (one kernel per layer kind).  These
are the semantics of ExecuTorch's ``triton::sdpa_varlen`` on BF16 storage
(causal, per-query window, every storage row backed, segments of disjoint rows).
One program owns one kv head, one segment and a tile of its query positions for
all ``G = H_q / H_kv`` q heads, so every K/V tile feeds the G heads.

``bf16_kv_varlen_prefill_attention`` (and its one-segment spelling) is the same
attention in a layout-agnostic spelling, close to FlashAttention's varlen API,
which the lowering proves too: per-sequence int32 vectors ``q_start``,
``q_len``, ``kv_len`` and ``kv_base`` (any strides below 2^31: the columns of a runtime's
table, unchanged), a row stride read at run time from a one-element int32
tensor, and the storage as flat ``[slots, H_kv, D]`` rows, key ``p`` of a
sequence at row ``kv_base + (p % ring) * stride`` (no ring: ``p * stride``),
with the window and the ring compile-time constants, each on its own.  The
``seq_info`` spelling is its special case of ``kv_base = col``, ``stride =
columns`` and ``ring = rows`` on a sliding layer; a storage laid out at a
physical row pitch narrower than its declared columns is another
(``varlen_arguments``, ``at_physical_pitch``).
"""

from __future__ import annotations

import inspect
import math
from typing import TYPE_CHECKING
from typing import cast

import torch

import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable


def bf16_kv_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_info: torch.Tensor,
    window: int,
    scale: float,
) -> torch.Tensor:
    """Causal (``window == 0``) or sliding-window attention of ``q [Hq, Lq, D]``
    bf16 over the BF16 pool ``k_cache`` / ``v_cache [rows, columns, Hkv, D]``.
    ``seq_info`` int32 ``[S, 4]`` is read at run time: each row
    ``(q_start, q_len, col, kv_end)`` places query row ``q_start + r`` (``r <
    q_len``) at position ``kv_end - q_len + r`` in column ``col``; it sees the
    keys below ``kv_end`` (a global layer's flat history holds ``rows`` of
    them), back to ``window - 1`` positions earlier on a sliding layer, whose
    ring of ``rows`` keeps key ``p`` at row ``p % rows``.  Rows no segment
    covers give zeros.
    ``window`` is a compile-time constant (one kernel per layer kind).  Everything but the query length is
    specialized, so under ``static_shapes=False`` one binding serves every ``lq`` of a pool."""
    hq, lq, d = q.size()
    rows, columns, hkv, _ = hl.specialize(k_cache.shape)
    hl.specialize(k_cache.stride())
    hl.specialize(v_cache.shape)
    hl.specialize(v_cache.stride())
    segments, _ = hl.specialize(seq_info.shape)
    hl.specialize(seq_info.stride())
    hl.specialize(q.stride(2))
    hq = hl.specialize(hq)
    d = hl.specialize(d)
    groups = hl.specialize(hq // hkv)
    window = hl.specialize(window)
    q4 = q.view(hkv, groups, lq, d)
    kf = k_cache.view(rows * columns, hkv, d)
    vf = v_cache.view(rows * columns, hkv, d)
    out = torch.zeros_like(q)  # the rows no segment covers
    o4 = out.view(hkv, groups, lq, d)
    block_n = hl.register_block_size(16, 128)
    for tile_h, tile_s, tile_m in hl.tile([hkv, segments, lq], block_size=[1, 1, None]):
        kvh = tile_h.begin
        seg = tile_s.begin
        bm = tile_m.block_size
        q_start = seq_info[seg, 0]
        q_len = seq_info[seg, 1]
        col = seq_info[seg, 2]
        kv_len = seq_info[seg, 3]  # kv_end
        q_offset = kv_len - q_len
        if window == 0:
            kv_len = torch.clamp(
                kv_len, max=rows
            )  # the flat history holds rows positions
        qpos = q_offset + tile_m.index
        live = tile_m.index < q_len  # the segment's rows
        qrow = q_start + tile_m.index  # their rows of the packed step
        qt = hl.load(
            q4, [kvh, slice(None), qrow, slice(None)], extra_mask=live[None, :, None]
        ).reshape(groups * bm, d)
        m_i = hl.full([groups * bm], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([groups * bm], dtype=torch.float32)
        acc = hl.zeros([groups * bm, d], dtype=torch.float32)
        end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_len)
        if window > 0:
            # the oldest key the first row sees that the ring of rows slots still holds
            start = torch.clamp(
                torch.maximum(q_offset + tile_m.begin - window + 1, kv_len - rows),
                min=0,
            )
        else:
            start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):  # pyrefly: ignore[no-matching-overload]
            key = tile_n.index
            slot = key % rows if window > 0 else key
            row = slot * columns + col
            k = kf[row, kvh, :]
            qk = hl.dot(qt, k.T, out_dtype=torch.float32)
            # exp2 form: log2(e) folded into the score scale
            qk = qk * (scale * 1.4426950408889634)
            visible = (
                (key[None, :] <= qpos[:, None]) & (key[None, :] < end) & live[:, None]
            )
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
            v = vf[row, kvh, :]
            acc = hl.dot(p.to(torch.bfloat16), v, acc=acc * alpha[:, None])
            m_i = m_ij
        inv_l = torch.where(l_i > 0, 1.0 / l_i, 0.0)
        hl.store(
            o4,
            [kvh, slice(None), qrow, slice(None)],
            (acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d),
            extra_mask=live[None, :, None],
        )
    return out


def bf16_kv_prefill_attention_one_segment(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_info: torch.Tensor,
    window: int,
    scale: float,
) -> torch.Tensor:
    """``bf16_kv_prefill_attention``'s earlier spelling, which the lowering also proves: the first row of
    ``seq_info`` only, a step of one sequence whose segment starts at query row 0 (its ``q_start`` is not read),
    over a root grid of kv heads x query positions; it writes zeros to the rows past ``q_len``.

    Causal (``window == 0``) or sliding-window attention of ``q [Hq, Lq, D]``
    bf16 over the BF16 pool ``k_cache`` / ``v_cache [rows, columns, Hkv, D]``.
    ``seq_info`` int32 ``[S, 4]`` is read at run time: its first row
    ``(0, q_len, col, kv_end)`` places query row ``r`` at position
    ``kv_end - q_len + r`` in column ``col``; it sees the keys below ``kv_end``
    (a global layer's flat history holds ``rows`` of them), back to
    ``window - 1`` positions earlier on a sliding layer, whose ring of ``rows``
    keeps key ``p`` at row ``p % rows``.  Rows ``r >= q_len`` give zeros.
    ``window`` is a compile-time constant (one kernel per layer kind).  Everything but the query length is
    specialized, so under ``static_shapes=False`` one binding serves every ``lq`` of a pool."""
    hq, lq, d = q.size()
    rows, columns, hkv, _ = hl.specialize(k_cache.shape)
    hl.specialize(k_cache.stride())
    hl.specialize(v_cache.shape)
    hl.specialize(v_cache.stride())
    hl.specialize(seq_info.shape)
    hl.specialize(seq_info.stride())
    hl.specialize(q.stride(2))
    hq = hl.specialize(hq)
    d = hl.specialize(d)
    groups = hl.specialize(hq // hkv)
    window = hl.specialize(window)
    q4 = q.view(hkv, groups, lq, d)
    kf = k_cache.view(rows * columns, hkv, d)
    vf = v_cache.view(rows * columns, hkv, d)
    out = torch.empty_like(q)
    o4 = out.view(hkv, groups, lq, d)
    block_n = hl.register_block_size(16, 128)
    for tile_h, tile_m in hl.tile([hkv, lq], block_size=[1, None]):
        kvh = tile_h.begin
        bm = tile_m.block_size
        qt = q4[kvh, :, tile_m, :].reshape(groups * bm, d)
        q_len = seq_info[0, 1]
        col = seq_info[0, 2]
        kv_len = seq_info[0, 3]  # kv_end
        q_offset = kv_len - q_len
        if window == 0:
            kv_len = torch.clamp(
                kv_len, max=rows
            )  # the flat history holds rows positions
        qpos = q_offset + tile_m.index
        live = tile_m.index < q_len  # the segment's rows
        m_i = hl.full([groups * bm], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([groups * bm], dtype=torch.float32)
        acc = hl.zeros([groups * bm, d], dtype=torch.float32)
        end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_len)
        if window > 0:
            # the oldest key the first row sees that the ring of rows slots still holds
            start = torch.clamp(
                torch.maximum(q_offset + tile_m.begin - window + 1, kv_len - rows),
                min=0,
            )
        else:
            start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):  # pyrefly: ignore[no-matching-overload]
            key = tile_n.index
            slot = key % rows if window > 0 else key
            row = slot * columns + col
            k = kf[row, kvh, :]
            qk = hl.dot(qt, k.T, out_dtype=torch.float32)
            # exp2 form: log2(e) folded into the score scale
            qk = qk * (scale * 1.4426950408889634)
            visible = (
                (key[None, :] <= qpos[:, None]) & (key[None, :] < end) & live[:, None]
            )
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
            v = vf[row, kvh, :]
            acc = hl.dot(p.to(torch.bfloat16), v, acc=acc * alpha[:, None])
            m_i = m_ij
        inv_l = torch.where(l_i > 0, 1.0 / l_i, 0.0)
        o4[kvh, :, tile_m, :] = (
            (acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d)
        )
    return out


def bf16_kv_varlen_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_start: torch.Tensor,
    q_len: torch.Tensor,
    kv_len: torch.Tensor,
    kv_base: torch.Tensor,
    kv_stride: torch.Tensor,
    window: int,
    ring: int,
    scale: float,
) -> torch.Tensor:
    """``bf16_kv_prefill_attention`` in a layout-agnostic spelling, close to FlashAttention's varlen API: causal
    (``window == 0``) or sliding-window attention of ``q [Hq, Lq, D]`` bf16 over ``k`` / ``v [slots, Hkv, D]`` bf16, the
    KV storage seen as flat rows.  The step's segments come at run time from per-sequence int32 vectors ``[S]`` (any
    strides below 2^31, such as columns of a wider table): segment ``s`` places query row ``q_start[s] + r`` (``r <
    q_len[s]``) at position ``kv_len[s] - q_len[s] + r`` of a sequence whose key ``p`` is at row ``kv_base[s] + (p %
    ring) * stride`` (``ring`` 0: no ring, row ``kv_base[s] + p * stride``), ``stride`` the row stride ``kv_stride[0]``,
    read at run time from an int32 tensor of one element.  It sees the keys below ``kv_len[s]``, back to ``window - 1``
    positions earlier with a window, and, with a ring, the newest ``ring`` of them (the ring's slots hold no older key).
    Rows no segment covers give zeros.  ``window`` and ``ring`` are compile-time constants (one kernel per layer kind).
    The caller keeps ``kv_base`` and the stride non-negative, every row a visible key reads within ``k`` and ``v``, and
    the ring below 2^31.

    ``bf16_kv_prefill_attention`` is the special case of a ``[rows, columns, Hkv, D]`` storage viewed as ``[rows *
    columns, Hkv, D]``, the columns of its ``seq_info`` (``q_start``, ``q_len``, ``kv_end`` and ``col`` as
    ``kv_base``), a row stride of ``columns``, and ``ring = rows`` on a sliding layer (a global layer's history is
    flat: no ring, and kv_end at most ``rows``)."""
    hq, lq, d = q.size()
    slots, hkv, _ = hl.specialize(k.shape)
    hl.specialize(k.stride())
    hl.specialize(v.shape)
    hl.specialize(v.stride())
    (segments,) = hl.specialize(q_start.shape)
    hl.specialize(q_start.stride())
    hl.specialize(q_len.shape)
    hl.specialize(q_len.stride())
    hl.specialize(kv_len.shape)
    hl.specialize(kv_len.stride())
    hl.specialize(kv_base.shape)
    hl.specialize(kv_base.stride())
    hl.specialize(kv_stride.shape)
    hl.specialize(kv_stride.stride())
    hl.specialize(q.stride(2))
    hq = hl.specialize(hq)
    d = hl.specialize(d)
    groups = hl.specialize(hq // hkv)
    window = hl.specialize(window)
    ring = hl.specialize(ring)
    q4 = q.view(hkv, groups, lq, d)
    out = torch.zeros_like(q)  # the rows no segment covers
    o4 = out.view(hkv, groups, lq, d)
    block_n = hl.register_block_size(16, 128)
    for tile_h, tile_s, tile_m in hl.tile([hkv, segments, lq], block_size=[1, 1, None]):
        kvh = tile_h.begin
        seg = tile_s.begin
        bm = tile_m.block_size
        first = q_start[seg]
        rows_q = q_len[seg]
        base = kv_base[seg]
        stride = kv_stride[0]
        kv_end = kv_len[seg]
        q_offset = kv_end - rows_q
        qpos = q_offset + tile_m.index
        live = tile_m.index < rows_q  # the segment's rows
        qrow = first + tile_m.index  # their rows of the packed step
        qt = hl.load(
            q4, [kvh, slice(None), qrow, slice(None)], extra_mask=live[None, :, None]
        ).reshape(groups * bm, d)
        m_i = hl.full([groups * bm], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([groups * bm], dtype=torch.float32)
        acc = hl.zeros([groups * bm, d], dtype=torch.float32)
        end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_end)
        if window > 0 and ring > 0:
            # the oldest key the first row sees that the ring still holds
            start = torch.clamp(
                torch.maximum(q_offset + tile_m.begin - window + 1, kv_end - ring),
                min=0,
            )
        elif window > 0:
            start = torch.clamp(q_offset + tile_m.begin - window + 1, min=0)
        elif ring > 0:
            start = torch.clamp(kv_end - ring, min=0)
        else:
            start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):  # pyrefly: ignore[no-matching-overload]
            key = tile_n.index
            slot = key % ring if ring > 0 else key
            row = base + slot * stride
            kt = k[row, kvh, :]
            qk = hl.dot(qt, kt.T, out_dtype=torch.float32)
            # exp2 form: log2(e) folded into the score scale
            qk = qk * (scale * 1.4426950408889634)
            visible = (
                (key[None, :] <= qpos[:, None]) & (key[None, :] < end) & live[:, None]
            )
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
            vt = v[row, kvh, :]
            acc = hl.dot(p.to(torch.bfloat16), vt, acc=acc * alpha[:, None])
            m_i = m_ij
        inv_l = torch.where(l_i > 0, 1.0 / l_i, 0.0)
        hl.store(
            o4,
            [kvh, slice(None), qrow, slice(None)],
            (acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d),
            extra_mask=live[None, :, None],
        )
    return out


def bf16_kv_varlen_prefill_attention_one_segment(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_start: torch.Tensor,
    q_len: torch.Tensor,
    kv_len: torch.Tensor,
    kv_base: torch.Tensor,
    kv_stride: torch.Tensor,
    window: int,
    ring: int,
    scale: float,
) -> torch.Tensor:
    """``bf16_kv_varlen_prefill_attention``'s one-segment spelling, the layout-agnostic form of
    ``bf16_kv_prefill_attention_one_segment``: the first sequence only (``q_len[0]``, ``kv_len[0]``,
    ``kv_base[0]``; ``q_start`` is not read), a step whose segment starts at query row 0, over a root grid of kv
    heads x query positions; it writes zeros to the rows past ``q_len[0]``."""
    hq, lq, d = q.size()
    slots, hkv, _ = hl.specialize(k.shape)
    hl.specialize(k.stride())
    hl.specialize(v.shape)
    hl.specialize(v.stride())
    hl.specialize(q_len.shape)
    hl.specialize(q_len.stride())
    hl.specialize(kv_len.shape)
    hl.specialize(kv_len.stride())
    hl.specialize(kv_base.shape)
    hl.specialize(kv_base.stride())
    hl.specialize(kv_stride.shape)
    hl.specialize(kv_stride.stride())
    hl.specialize(q.stride(2))
    hq = hl.specialize(hq)
    d = hl.specialize(d)
    groups = hl.specialize(hq // hkv)
    window = hl.specialize(window)
    ring = hl.specialize(ring)
    q4 = q.view(hkv, groups, lq, d)
    out = torch.empty_like(q)
    o4 = out.view(hkv, groups, lq, d)
    block_n = hl.register_block_size(16, 128)
    for tile_h, tile_m in hl.tile([hkv, lq], block_size=[1, None]):
        kvh = tile_h.begin
        bm = tile_m.block_size
        qt = q4[kvh, :, tile_m, :].reshape(groups * bm, d)
        rows_q = q_len[0]
        base = kv_base[0]
        stride = kv_stride[0]
        kv_end = kv_len[0]
        q_offset = kv_end - rows_q
        qpos = q_offset + tile_m.index
        live = tile_m.index < rows_q  # the segment's rows
        m_i = hl.full([groups * bm], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([groups * bm], dtype=torch.float32)
        acc = hl.zeros([groups * bm, d], dtype=torch.float32)
        end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_end)
        if window > 0 and ring > 0:
            # the oldest key the first row sees that the ring still holds
            start = torch.clamp(
                torch.maximum(q_offset + tile_m.begin - window + 1, kv_end - ring),
                min=0,
            )
        elif window > 0:
            start = torch.clamp(q_offset + tile_m.begin - window + 1, min=0)
        elif ring > 0:
            start = torch.clamp(kv_end - ring, min=0)
        else:
            start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):  # pyrefly: ignore[no-matching-overload]
            key = tile_n.index
            slot = key % ring if ring > 0 else key
            row = base + slot * stride
            kt = k[row, kvh, :]
            qk = hl.dot(qt, kt.T, out_dtype=torch.float32)
            # exp2 form: log2(e) folded into the score scale
            qk = qk * (scale * 1.4426950408889634)
            visible = (
                (key[None, :] <= qpos[:, None]) & (key[None, :] < end) & live[:, None]
            )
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
            vt = v[row, kvh, :]
            acc = hl.dot(p.to(torch.bfloat16), vt, acc=acc * alpha[:, None])
            m_i = m_ij
        inv_l = torch.where(l_i > 0, 1.0 / l_i, 0.0)
        o4[kvh, :, tile_m, :] = (
            (acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d)
        )
    return out


def bf16_kv_prefill_attention_module_source(
    window: int,
    scale: float,
    fn: Callable[..., torch.Tensor] | None = None,
    *,
    ring: int = 0,
) -> str:
    """The source of a module whose ``bf16_kv_prefill_attention(q, k_cache, v_cache, seq_info)`` is
    ``bf16_kv_prefill_attention`` with the window and the score scale written in as literals, line for line
    otherwise: the tensor-only form of the kernel, for callers that pass tensors only (a program export that compiles
    each call with its config, for one).  With ``fn``, the same of that spelling
    (``bf16_kv_prefill_attention_one_segment``, or a varlen spelling, whose ``ring`` is written in too), under its
    own name."""
    assert math.isfinite(scale), scale
    source = inspect.getsource(bf16_kv_prefill_attention if fn is None else fn)
    varlen = "    ring: int,\n" in source
    assert varlen or ring == 0, "only a varlen spelling takes a ring"
    replacements = [
        (
            "    window: int,\n    ring: int,\n    scale: float,\n"
            if varlen
            else "    window: int,\n    scale: float,\n",
            "",
        ),
        ("window = hl.specialize(window)", f"window = {int(window)!r}"),
        ("(scale * 1.4426950408889634)", f"({float(scale)!r} * 1.4426950408889634)"),
    ]
    if varlen:
        replacements.append(("ring = hl.specialize(ring)", f"ring = {int(ring)!r}"))
    for spelling, literal in replacements:
        assert source.count(spelling) == 1
        source = source.replace(spelling, literal)
    return f"import torch\n\nimport helion.language as hl\n\n\n{source}"


def varlen_arguments(
    seq_info: torch.Tensor, row_stride: int
) -> tuple[torch.Tensor, ...]:
    """The varlen spellings' position arguments for a runtime's ``[S, 4]`` ``seq_info`` and the pool's row stride (its
    storage's columns, or the physical pitch of a storage laid out narrower than declared): the table widened to the
    ``[S, 5]`` layout whose field 4 (row 0) holds the row stride, and its strided views ``(q_start, q_len, kv_len,
    kv_base, kv_stride)`` = ``seq_info[:, 0]``, ``[:, 1]``, ``[:, 3]``, ``[:, 2]`` and ``seq_info[0, 4:5]``, no
    copies."""
    wide = torch.cat(
        [seq_info, torch.full_like(seq_info[:, :1], row_stride)], 1
    ).contiguous()
    return seq_info_columns(wide)


def seq_info_columns(seq_info: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The varlen spellings' position arguments as views of a runtime's ``[S, 5]`` ``seq_info`` (rows ``(q_start,
    q_len, col, kv_end, ·)``, the row stride at ``[0, 4]``): ``(q_start, q_len, kv_len, kv_base, kv_stride)`` =
    ``seq_info[:, 0]``, ``[:, 1]``, ``[:, 3]``, ``[:, 2]`` and ``seq_info[0, 4:5]``."""
    assert seq_info.dim() == 2 and seq_info.shape[1] >= 5
    return (
        seq_info[:, 0],
        seq_info[:, 1],
        seq_info[:, 3],
        seq_info[:, 2],
        seq_info[0, 4:5],
    )


def at_physical_pitch(storage: torch.Tensor, declared: int) -> torch.Tensor:
    """``storage [rows, P, ...]`` laid out as a runtime lays a narrower physical pitch out: its values at pitch ``P``
    (row ``r``, column ``c`` at flat row ``r * P + c``) at the start of a storage declared ``[rows, declared, ...]``,
    whose rows past ``rows * P`` are poison (NaN, or 0xFF bytes for a packed storage) that a read shows."""
    rows, pitch, *rest = storage.shape
    assert pitch <= declared
    flat = torch.empty(
        storage.numel() // pitch * declared, dtype=storage.dtype, device=storage.device
    )
    if storage.is_floating_point():
        flat.fill_(float("nan"))
    else:
        flat.fill_(0xFF)
    flat[: storage.numel()] = storage.reshape(-1)
    return flat.view(rows, declared, *rest)


def bf16_kv_attention_args(
    lq: int,
    kv_end: int,
    window: int,
    rows: int,
    *,
    q_len: int | None = None,
    columns: int = 2,
    col: int = 0,
    hkv: int = 2,
    segments: int = 2,
    packing: list[tuple[int, int, int, int]] | None = None,
    scale: float | None = None,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> tuple[object, ...]:
    """Arguments of ``bf16_kv_prefill_attention``: random bf16 queries for
    ``hkv * 16`` q heads of dim 128, a random BF16 pool of ``rows`` rows and
    ``columns`` columns, and the ``[segments, 4]`` ``seq_info`` whose first row is
    ``(0, q_len, col, kv_end)`` (``q_len`` defaults to ``lq``) and whose other
    rows are unused (zeros), as the runtime writes a step of one sequence; or,
    with ``packing``, whose rows are those ``(q_start, q_len, col, kv_end)``
    rows (the rest zeros), a step of several sequences."""
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(16 * hkv, lq, 128, device=device, generator=gen).to(torch.bfloat16)
    k = torch.randn(rows, columns, hkv, 128, device=device, generator=gen)
    v = torch.randn(rows, columns, hkv, 128, device=device, generator=gen)
    seq_info = torch.zeros(segments, 4, device=device, dtype=torch.int32)
    if packing is None:
        packing = [(0, lq if q_len is None else q_len, col, kv_end)]
    assert len(packing) <= segments
    for i, segment in enumerate(packing):
        seq_info[i] = torch.tensor(segment)
    return (
        q,
        k.to(torch.bfloat16),
        v.to(torch.bfloat16),
        seq_info,
        window,
        1.0 / math.sqrt(128) if scale is None else scale,
    )


def bf16_kv_varlen_attention_reference(
    *args: object, one_segment: bool = False
) -> torch.Tensor:
    """fp32 attention for the arguments of ``bf16_kv_varlen_prefill_attention``: each sequence's keys below
    ``kv_len[s]`` at rows ``kv_base[s] + (p % ring) * stride`` (``ring`` 0: ``p * stride``), causal, the window's (when
    > 0) and the ring's newest ``ring`` keys (when > 0); a query that sees no key, and a row no segment covers, give
    zeros.  It reads only the rows of the keys from the oldest one a query of the sequence sees on (the source reads
    no older one).  With ``one_segment``, that of its one-segment spelling: element 0 of the vectors only, from query
    row 0 (``q_start`` not read)."""
    q, k, v, q_start, q_len, kv_len, kv_base, kv_stride, window, ring, scale = args
    assert isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor)
    assert isinstance(v, torch.Tensor) and isinstance(kv_stride, torch.Tensor)
    assert isinstance(window, int) and isinstance(ring, int)
    assert isinstance(scale, float)
    fields = [cast("torch.Tensor", x) for x in (q_len, kv_len, kv_base)]
    if one_segment:
        vectors = [[0], *([int(x[0])] for x in fields)]
    else:
        vectors = [
            cast("torch.Tensor", q_start).tolist(),
            *(x.tolist() for x in fields),
        ]
    hq, lq, d = q.shape
    hkv = k.shape[1]
    groups = hq // hkv
    stride = int(kv_stride[0])
    out = torch.zeros(hq, lq, d, device=q.device)
    for first, rows_q, kv_end, base in zip(*vectors, strict=True):
        if rows_q <= 0:
            continue
        qpos = kv_end - rows_q + torch.arange(rows_q, device=q.device)
        # the oldest key a query sees: the first query's window start, the ring's oldest key
        oldest = max(
            kv_end - rows_q - window + 1 if window > 0 else 0,
            kv_end - ring if ring > 0 else 0,
            0,
        )
        key = torch.arange(oldest, max(kv_end, oldest), device=q.device)
        visible = key[None, :] <= qpos[:, None]
        # (the keys from oldest on are the ring's newest: no ring mask)
        if window > 0:
            visible &= key[None, :] > qpos[:, None] - window
        slot = key % ring if ring > 0 else key
        rows = base + slot * stride
        keys, values = k[rows].float(), v[rows].float()  # [keys, Hkv, D]
        for h in range(hq):
            kvh = h // groups
            s = (q[h, first : first + rows_q].float() @ keys[:, kvh].t()) * scale
            s = s.masked_fill(~visible, float("-inf"))
            p = torch.softmax(s, -1).nan_to_num(0.0)
            out[h, first : first + rows_q] = p @ values[:, kvh]
    return out


def bf16_kv_varlen_attention_args(
    lq: int,
    kv_end: int,
    window: int,
    rows: int,
    *,
    ring: int | None = None,
    columns: int = 2,
    **table: object,
) -> tuple[object, ...]:
    """Arguments of ``bf16_kv_varlen_prefill_attention`` for those ``bf16_kv_attention_args`` gives the seq_info
    spelling (``table``: its keywords): the pool's flat ``[rows * columns, Hkv, D]`` views, ``varlen_arguments`` of
    its ``seq_info`` at a row stride of ``columns``, and a ring of ``rows`` slots on a sliding layer (none on a global
    one) unless ``ring`` says otherwise: the same attention as the seq_info spelling's (for every ``kv_end`` up to
    ``rows`` on a global layer)."""
    q, k, v, seq_info, _, scale = bf16_kv_attention_args(
        lq,
        kv_end,
        window,
        rows,
        columns=columns,
        **table,  # pyrefly: ignore[bad-argument-type]
    )
    assert isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor)
    assert isinstance(seq_info, torch.Tensor)
    flat = (k.view(rows * columns, *k.shape[2:]), v.view(rows * columns, *v.shape[2:]))
    ring = (rows if window else 0) if ring is None else ring
    return (q, *flat, *varlen_arguments(seq_info, columns), window, ring, scale)


def bf16_kv_live_rows(kv_end: int, window: int, rows: int) -> torch.Tensor:
    """The storage rows of the column that hold a key once ``kv_end`` positions are written: positions
    ``[max(kv_end - rows, 0), kv_end)`` at ``p % rows`` on a ring, ``[0, min(kv_end, rows))`` on a flat history."""
    if window > 0:
        return torch.arange(max(kv_end - rows, 0), kv_end) % rows
    return torch.arange(min(max(kv_end, 0), rows))


def bf16_kv_attention_reference(*args: object) -> torch.Tensor:
    """fp32 attention for the arguments of ``bf16_kv_prefill_attention``, as ExecuTorch's ``triton::sdpa_varlen``
    defines it for every segment of ``seq_info`` (per-key causal, window and ring masks); a query that sees no key,
    and a row no segment covers, give zeros."""
    q, k_cache, v_cache, seq_info, window, scale = args
    assert isinstance(q, torch.Tensor) and isinstance(seq_info, torch.Tensor)
    assert isinstance(k_cache, torch.Tensor) and isinstance(v_cache, torch.Tensor)
    assert isinstance(window, int) and isinstance(scale, float)
    hq, lq, d = q.shape
    rows, _, hkv, _ = k_cache.shape
    out = torch.zeros(hq, lq, d, device=q.device)
    groups = hq // hkv
    for q_start, q_len, col, kv_end in seq_info.tolist():
        if q_len <= 0:
            continue
        r = torch.arange(q_len, device=q.device)
        qpos = kv_end - q_len + r
        key = torch.arange(max(kv_end, 0), device=q.device)
        visible = key[None, :] <= qpos[:, None]
        if window > 0:
            visible &= (key[None, :] > qpos[:, None] - window) & (
                key[None, :] >= kv_end - rows
            )
            slot = key % rows
        else:
            visible &= key[None, :] < rows
            slot = key.clamp(max=rows - 1)
        keys = k_cache[slot, col].float()  # [keys, Hkv, D]
        values = v_cache[slot, col].float()
        for h in range(hq):
            kvh = h // groups
            s = (q[h, q_start : q_start + q_len].float() @ keys[:, kvh].t()) * scale
            s = s.masked_fill(~visible, float("-inf"))
            p = torch.softmax(s, -1).nan_to_num(0.0)
            out[h, q_start : q_start + q_len] = p @ values[:, kvh]
    return out
