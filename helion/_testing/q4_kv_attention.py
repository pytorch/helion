"""GQA-packed prefill attention over a q4_gs32_zpf16 KV pool, the format's tile decode, and their test inputs and
reference.

The pool is ExecuTorch's off-graph KV cache in the batched-sequence layout with q4_gs32_zpf16 storage
(``backends/cuda/triton/kernels/quant_kv.py``): each sequence keeps its keys and values in its own column of a
``uint8 [rows, columns, H_kv, D/2 + D/8]`` storage, one packed row per token-head::

    codes  D/2 bytes   unsigned 4-bit codes, element 2m in the low nibble of byte m
    pairs  D/8 bytes   per group g of 32 elements: fp16 scale, then fp16 offset (little-endian)

    x[d] = bf16(rn(rn(fp32(code[d]) + fp32(offset[g])) * fp32(scale[g])))        g = d // 32

The format stores a global layer's flat history (key ``p`` at row ``p``); its sliding layers keep BF16 rings.

``q4_gs32_zpf16_tile`` is the one spelling of a tile's decode the q4-KV attention sources use and the plans'
proofs check (``helion._compiler.cute.q4_gs32_zpf16_proof.decoded_tile``).  ``q4_kv_prefill_attention`` is the Helion source
the CuTe SM120 lowering ``helion._compiler.cute.q4_kv_attention`` proves: ``bf16_kv_prefill_attention`` (the
segmented BF16-KV source, every row ``(q_start, q_len, col, kv_end)`` of ``seq_info`` a segment) over a global
layer's flat history, line for line, with each K and V tile decoded from the pool's packed rows.  Its output is the
BF16-KV source's over the decoded pool.
"""

from __future__ import annotations

import inspect
import math
from typing import TYPE_CHECKING

import torch

from .bf16_kv_attention import bf16_kv_attention_reference
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

# Elements per (scale, offset) group.
GROUP = 32


def q4_gs32_zpf16_tile(
    codes: torch.Tensor,
    scales: torch.Tensor,
    offsets: torch.Tensor,
    block: int,
    d: int,
) -> torch.Tensor:
    """The bf16 ``[block, d]`` tile of ``block`` packed rows given as their codes (uint8 ``[block, d // 2]``) and
    their groups' scales and offsets (fp16 ``[block, d // 32]``)."""
    c = codes.to(torch.int32)
    # (``unsqueeze``, not a ``[:, :, None]`` subscript, which Helion rewrites only in a kernel's own body)
    s = (
        scales.to(torch.float32)
        .unsqueeze(2)
        .expand(block, d // 32, 16)
        .reshape(block, d // 2)
    )
    o = (
        offsets.to(torch.float32)
        .unsqueeze(2)
        .expand(block, d // 32, 16)
        .reshape(block, d // 2)
    )
    lo = (((c & 15).to(torch.float32) + o) * s).to(torch.bfloat16)
    hi = (((c >> 4).to(torch.float32) + o) * s).to(torch.bfloat16)
    return hl.join(lo, hi).reshape(block, d)


def q4_kv_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_info: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Causal attention of ``q [Hq, Lq, D]`` bf16 over the q4_gs32_zpf16 pool ``k_cache`` / ``v_cache``
    ``uint8 [rows, columns, Hkv, D/2 + D/8]``, a global layer's flat histories.  ``seq_info`` int32 ``[S, 4]`` is read
    at run time: each row ``(q_start, q_len, col, kv_end)`` places query row ``q_start + r`` (``r < q_len``) at
    position ``kv_end - q_len + r`` in column ``col``; it sees the keys below ``kv_end`` (the history holds ``rows`` of
    them).  Rows no segment covers give zeros.  Everything but the query length is specialized, so under
    ``static_shapes=False`` one binding serves every ``lq`` of a pool."""
    hq, lq, d = q.size()
    rows, columns, hkv, width = hl.specialize(k_cache.shape)
    hl.specialize(k_cache.stride())
    hl.specialize(v_cache.shape)
    hl.specialize(v_cache.stride())
    segments, _ = hl.specialize(seq_info.shape)
    hl.specialize(seq_info.stride())
    hl.specialize(q.stride(2))
    hq = hl.specialize(hq)
    d = hl.specialize(d)
    groups = hl.specialize(hq // hkv)
    q4 = q.view(hkv, groups, lq, d)
    # a row's codes, then its groups' (scale, offset) pairs
    kf = k_cache.view(rows * columns, hkv, width)
    vf = v_cache.view(rows * columns, hkv, width)
    kp = kf[:, :, d // 2 :].view(torch.float16)
    vp = vf[:, :, d // 2 :].view(torch.float16)
    kc, ks, ko = kf[:, :, : d // 2], kp[:, :, 0::2], kp[:, :, 1::2]
    vc, vs, vo = vf[:, :, : d // 2], vp[:, :, 0::2], vp[:, :, 1::2]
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
        kv_len = torch.clamp(kv_len, max=rows)  # the flat history holds rows positions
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
        start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):  # pyrefly: ignore[no-matching-overload]
            key = tile_n.index
            row = key * columns + col
            k = q4_gs32_zpf16_tile(
                kc[row, kvh, :], ks[row, kvh, :], ko[row, kvh, :], tile_n.block_size, d
            )
            qk = hl.dot(qt, k.T, out_dtype=torch.float32)
            # exp2 form: log2(e) folded into the score scale
            qk = qk * (scale * 1.4426950408889634)
            visible = (
                (key[None, :] <= qpos[:, None]) & (key[None, :] < end) & live[:, None]
            )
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
            v = q4_gs32_zpf16_tile(
                vc[row, kvh, :], vs[row, kvh, :], vo[row, kvh, :], tile_n.block_size, d
            )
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


def q4_kv_varlen_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_start: torch.Tensor,
    q_len: torch.Tensor,
    kv_len: torch.Tensor,
    kv_base: torch.Tensor,
    kv_stride: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """``q4_kv_prefill_attention`` in the layout-agnostic spelling of
    ``bf16_kv_attention.bf16_kv_varlen_prefill_attention``: causal attention of ``q [Hq, Lq, D]`` bf16 over the
    q4_gs32_zpf16 rows ``k`` / ``v`` ``uint8 [slots, Hkv, D/2 + D/8]`` (the storage seen as flat rows), a global
    layer's flat histories: key ``p`` of segment ``s`` is at row ``kv_base[s] + p * kv_stride[0]``; the segments come
    at run time from the int32 vectors ``q_start``, ``q_len``, ``kv_len`` and ``kv_base`` ``[S]`` (any strides below
    2^31).  Rows no segment covers give zeros."""
    hq, lq, d = q.size()
    slots, hkv, width = hl.specialize(k.shape)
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
    q4 = q.view(hkv, groups, lq, d)
    # a row's codes, then its groups' (scale, offset) pairs
    kp = k[:, :, d // 2 :].view(torch.float16)
    vp = v[:, :, d // 2 :].view(torch.float16)
    kc, ks, ko = k[:, :, : d // 2], kp[:, :, 0::2], kp[:, :, 1::2]
    vc, vs, vo = v[:, :, : d // 2], vp[:, :, 0::2], vp[:, :, 1::2]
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
        start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):  # pyrefly: ignore[no-matching-overload]
            key = tile_n.index
            row = base + key * stride
            kt = q4_gs32_zpf16_tile(
                kc[row, kvh, :], ks[row, kvh, :], ko[row, kvh, :], tile_n.block_size, d
            )
            qk = hl.dot(qt, kt.T, out_dtype=torch.float32)
            # exp2 form: log2(e) folded into the score scale
            qk = qk * (scale * 1.4426950408889634)
            visible = (
                (key[None, :] <= qpos[:, None]) & (key[None, :] < end) & live[:, None]
            )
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
            vt = q4_gs32_zpf16_tile(
                vc[row, kvh, :], vs[row, kvh, :], vo[row, kvh, :], tile_n.block_size, d
            )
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


def q4_kv_prefill_attention_module_source(
    scale: float, fn: Callable[..., torch.Tensor] | None = None
) -> str:
    """The source of a module whose ``q4_kv_prefill_attention(q, k_cache, v_cache, seq_info)`` is
    ``q4_kv_prefill_attention`` with the score scale written in as a literal, line for line otherwise (with
    ``q4_gs32_zpf16_tile``): the tensor-only form of the kernel, for callers that pass tensors only (a program export
    that compiles each call with its config, for one).  With ``fn``, the same of that spelling
    (``q4_kv_varlen_prefill_attention``), under its own name."""
    if not math.isfinite(scale):
        raise ValueError(f"the score scale must be finite, not {scale}")
    fn = q4_kv_prefill_attention if fn is None else fn
    source = inspect.getsource(fn)
    for spelling, literal in (
        (
            "torch.Tensor,\n    scale: float,\n",
            "torch.Tensor,\n",
        ),
        ("(scale * 1.4426950408889634)", f"({float(scale)!r} * 1.4426950408889634)"),
    ):
        if source.count(spelling) != 1:
            raise RuntimeError(
                f"{fn.__name__}'s source has {source.count(spelling)} copies of {spelling!r}, which the "
                "tensor-only form replaces once"
            )
        source = source.replace(spelling, literal)
    tile = inspect.getsource(q4_gs32_zpf16_tile)
    return f"import torch\n\nimport helion.language as hl\n\n\n{tile}\n\n{source}"


def quantize_q4_gs32_zpf16_rows(x: torch.Tensor) -> torch.Tensor:
    """Packed rows ``uint8 [..., D/2 + D/8]`` of ``x [..., D]`` (ExecuTorch's
    ``quant_kv.q4_gs32_zpf16_kv_quantize_reference``): per group, ``scale = fp16(max(span * fl32(1/15), 2**-24))``
    with ``span = max - min`` (``|max|`` when 0), ``offset = fp16(min / scale)``, ``code = clamp(rint(x / scale -
    offset), 0, 15)``."""
    d = x.shape[-1]
    groups = x.float().unflatten(-1, (d // GROUP, GROUP))
    # amin's sign for a +-0 minimum is implementation-defined; + 0.0 stores +0.
    low = groups.amin(-1, keepdim=True) + 0.0
    high = groups.amax(-1, keepdim=True)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    rcp15 = torch.tensor(1 / 15, dtype=torch.float32, device=span.device)
    scale = (span * rcp15).clamp_min(2**-24).to(torch.float16)
    offset = (low / scale.float()).to(torch.float16)
    codes = torch.round(groups / scale.float() - offset.float()).clamp(0, 15)
    codes = codes.to(torch.uint8).flatten(-2)
    pairs = torch.cat([scale, offset], -1).view(torch.uint8).flatten(-2)
    return torch.cat([codes[..., 0::2] | (codes[..., 1::2] << 4), pairs], -1)


def decode_q4_gs32_zpf16_rows(rows: torch.Tensor) -> torch.Tensor:
    """The BF16 values ``[..., D]`` of packed rows ``uint8 [..., D/2 + D/8]`` (ExecuTorch's
    ``quant_kv.q4_gs32_zpf16_kv_dequantize_reference``, line for line)."""
    if rows.dtype != torch.uint8 or rows.shape[-1] % 20:
        raise ValueError(
            "q4_gs32_zpf16 rows must be uint8 [..., D/2 + D/8], D a multiple of 32"
        )
    d = rows.shape[-1] * 8 // 5
    q = rows[..., : d // 2]
    codes = torch.stack([q & 15, q >> 4], -1).flatten(-2).float()
    pairs = rows[..., d // 2 :].contiguous().view(torch.float16).float()
    pairs = pairs.unflatten(-1, (d // GROUP, 2))
    x = (codes.unflatten(-1, (d // GROUP, GROUP)) + pairs[..., 1:]) * pairs[..., :1]
    return x.flatten(-2).to(torch.bfloat16)


def q4_kv_attention_args(
    lq: int,
    kv_end: int,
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
    """Arguments of ``q4_kv_prefill_attention``: random bf16 queries for ``hkv * 16`` q heads of dim 128, a pool of
    ``rows`` rows and ``columns`` columns of random values quantized to q4_gs32_zpf16, and the ``[segments, 4]``
    ``seq_info`` whose first row is ``(0, q_len, col, kv_end)`` (``q_len`` defaults to ``lq``) and whose other rows
    are unused (zeros); or, with ``packing``, whose rows are those ``(q_start, q_len, col, kv_end)`` rows (the rest
    zeros), a step of several sequences."""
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
        quantize_q4_gs32_zpf16_rows(k.to(torch.bfloat16)),
        quantize_q4_gs32_zpf16_rows(v.to(torch.bfloat16)),
        seq_info,
        1.0 / math.sqrt(128) if scale is None else scale,
    )


def q4_kv_attention_reference(*args: object) -> torch.Tensor:
    """fp32 attention for the arguments of ``q4_kv_prefill_attention``: ``bf16_kv_attention_reference`` (ExecuTorch's
    ``triton::sdpa_varlen`` on a global layer) over the decoded pool."""
    q, k_cache, v_cache, seq_info, scale = args
    assert isinstance(k_cache, torch.Tensor) and isinstance(v_cache, torch.Tensor)
    return bf16_kv_attention_reference(
        q,
        decode_q4_gs32_zpf16_rows(k_cache),
        decode_q4_gs32_zpf16_rows(v_cache),
        seq_info,
        0,
        scale,
    )
