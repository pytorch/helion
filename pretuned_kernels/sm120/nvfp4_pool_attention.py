"""GQA-packed prefill attention over an NVFP4 KV pool, the format's tile decode, and their test inputs and reference.

The pool is ExecuTorch's off-graph KV cache in the batched-sequence layout with NVFP4 storage
(``backends/cuda/triton/kernels/nvfp4_kv.py``): each sequence keeps its keys and values in its own column of a
``uint8 [rows, columns, H_kv, D/2 + D/16]`` storage, one packed row per token-head::

    codes   D/2 bytes   E2M1 codes, element 2m in the low nibble of byte m
    scales  D/16 bytes  one E4M3 scale per 16 elements; the global scale is 1

    x[d] = bf16(e2m1(code[d]) * fp32(e4m3(scale[d // 16])))

Every such product is exact in BF16 (an E2M1 value has at most 2 significant bits, an E4M3 value at most 4).  The
format stores a global layer's flat history (key ``p`` at row ``p``); its sliding layers keep BF16 rings.

``nvfp4_tile`` is the one spelling of a tile's decode the NVFP4-pool attention source uses and the plan's proof
checks (``helion._compiler.cute.nvfp4_pool_proof.decoded_tile``).  ``nvfp4_pool_prefill_attention`` is the Helion
source the CuTe SM120 lowering of the BF16-KV attention plan proves in its NVFP4 mode: ``bf16_kv_prefill_attention``
(the segmented BF16-KV source, every row ``(q_start, q_len, col, kv_end)`` of ``seq_info`` a segment) over a global
layer's flat history, line for line, with each K and V tile decoded from the pool's packed rows.  Its output is the
BF16-KV source's over the decoded pool.

(``nvfp4_kv_attention`` is another format: separate code, scale and per-row fp32 global-scale tensors, decoded to
fp16.)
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

# Elements per E4M3 scale.
BLOCK = 16


def e2m1_value(code: torch.Tensor) -> torch.Tensor:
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


def nvfp4_tile(
    codes: torch.Tensor,
    scales: torch.Tensor,
    block: int,
    d: int,
) -> torch.Tensor:
    """The bf16 ``[block, d]`` tile of ``block`` packed rows given as their codes (uint8 ``[block, d // 2]``) and
    their blocks' scales (float8_e4m3fn ``[block, d // 16]``)."""
    c = codes.to(torch.int32)
    # (``unsqueeze``, not a ``[:, :, None]`` subscript, which Helion rewrites only in a kernel's own body)
    s = (
        scales.to(torch.float32)
        .unsqueeze(2)
        .expand(block, d // 16, 8)
        .reshape(block, d // 2)
    )
    lo = (e2m1_value(c & 15) * s).to(torch.bfloat16)
    hi = (e2m1_value(c >> 4) * s).to(torch.bfloat16)
    return hl.join(lo, hi).reshape(block, d)


def nvfp4_pool_prefill_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_info: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Causal attention of ``q [Hq, Lq, D]`` bf16 over the NVFP4 pool ``k_cache`` / ``v_cache``
    ``uint8 [rows, columns, Hkv, D/2 + D/16]``, a global layer's flat histories.  ``seq_info`` int32 ``[S, 4]`` is read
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
    # a row's codes, then its blocks' E4M3 scales
    kf = k_cache.view(rows * columns, hkv, width)
    vf = v_cache.view(rows * columns, hkv, width)
    kc, ks = kf[:, :, : d // 2], kf[:, :, d // 2 :].view(torch.float8_e4m3fn)
    vc, vs = vf[:, :, : d // 2], vf[:, :, d // 2 :].view(torch.float8_e4m3fn)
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
            k = nvfp4_tile(kc[row, kvh, :], ks[row, kvh, :], tile_n.block_size, d)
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
            v = nvfp4_tile(vc[row, kvh, :], vs[row, kvh, :], tile_n.block_size, d)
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


def nvfp4_pool_varlen_prefill_attention(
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
    """``nvfp4_pool_prefill_attention`` in the layout-agnostic spelling of
    ``bf16_kv_attention.bf16_kv_varlen_prefill_attention``: causal attention of ``q [Hq, Lq, D]`` bf16 over the NVFP4
    rows ``k`` / ``v`` ``uint8 [slots, Hkv, D/2 + D/16]`` (the storage seen as flat rows), a global layer's flat
    histories: key ``p`` of segment ``s`` is at row ``kv_base[s] + p * kv_stride[0]``; the segments come at run time
    from the int32 vectors ``q_start``, ``q_len``, ``kv_len`` and ``kv_base`` ``[S]`` (any strides below 2^31).  Rows
    no segment covers give zeros."""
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
    # a row's codes, then its blocks' E4M3 scales
    kc, ks = k[:, :, : d // 2], k[:, :, d // 2 :].view(torch.float8_e4m3fn)
    vc, vs = v[:, :, : d // 2], v[:, :, d // 2 :].view(torch.float8_e4m3fn)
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
            kt = nvfp4_tile(kc[row, kvh, :], ks[row, kvh, :], tile_n.block_size, d)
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
            vt = nvfp4_tile(vc[row, kvh, :], vs[row, kvh, :], tile_n.block_size, d)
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


def nvfp4_pool_prefill_attention_module_source(
    scale: float, fn: Callable[..., torch.Tensor] | None = None
) -> str:
    """The source of a module whose ``nvfp4_pool_prefill_attention(q, k_cache, v_cache, seq_info)`` is
    ``nvfp4_pool_prefill_attention`` with the score scale written in as a literal, line for line otherwise (with
    ``nvfp4_tile`` and ``e2m1_value``): the tensor-only form of the kernel, for callers that pass tensors only (a
    program export that compiles each call with its config, for one).  With ``fn``, the same of that spelling
    (``nvfp4_pool_varlen_prefill_attention``), under its own name."""
    if not math.isfinite(scale):
        raise ValueError(f"the score scale must be finite, not {scale}")
    fn = nvfp4_pool_prefill_attention if fn is None else fn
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
                f"{fn.__name__}'s source has {source.count(spelling)} copies of {spelling!r}, which "
                "the tensor-only form replaces once"
            )
        source = source.replace(spelling, literal)
    helpers = "\n\n".join(inspect.getsource(f) for f in (e2m1_value, nvfp4_tile))
    return f"import torch\n\nimport helion.language as hl\n\n\n{helpers}\n\n{source}"


def quantize_nvfp4_pool_rows(x: torch.Tensor) -> torch.Tensor:
    """Packed rows ``uint8 [..., D/2 + D/16]`` of ``x [..., D]`` taken as BF16 values (ExecuTorch's
    ``nvfp4_kv.nvfp4_kv_quantize_reference``, at its default scale convention): per block of 16,
    ``scale = e4m3(clamp(amax * fl32(1/6), 0, 448))``, ``code = e2m1_rne(x / scale)`` saturating at 6 with its sign
    kept, +0 codes where the scale is 0."""
    d = x.shape[-1]
    xb = x.to(torch.bfloat16).float().unflatten(-1, (d // BLOCK, BLOCK))
    sixth = torch.tensor(1 / 6, dtype=torch.float32, device=x.device)
    sf = (xb.abs().amax(-1) * sixth).clamp(0, 448).to(torch.float8_e4m3fn)
    sff = sf.float()
    nz = (sff > 0)[..., None]
    rcp = torch.reciprocal(torch.where(sff > 0, sff, torch.ones_like(sff)))
    v = torch.where(nz, xb * rcp[..., None], torch.zeros_like(xb))
    a = v.abs()
    edges = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
    idx = torch.bucketize(a, edges, right=False)
    # ties go to the even code (0.75 -> 1.0, 1.75 -> 2.0, 3.5 -> 4.0); past 5 the code saturates at 6
    ties = torch.tensor([0.75, 1.75, 3.5], device=x.device)
    codes = (idx + torch.isin(a, ties).long()).to(torch.uint8)
    codes = (codes | (torch.signbit(v).to(torch.uint8) << 3)).flatten(-2)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return torch.cat([packed, sf.view(torch.uint8)], -1)


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_nvfp4_pool_rows(rows: torch.Tensor) -> torch.Tensor:
    """The BF16 values ``[..., D]`` of packed rows ``uint8 [..., D/2 + D/16]`` (ExecuTorch's
    ``nvfp4_kv.nvfp4_kv_dequantize_reference``, rounded to BF16, which is exact)."""
    if rows.dtype != torch.uint8 or rows.shape[-1] % 9:
        raise ValueError(
            "NVFP4 rows must be uint8 [..., D/2 + D/16], D a multiple of 16"
        )
    d = rows.shape[-1] * 16 // 9
    q = rows[..., : d // 2]
    lut = torch.tensor(
        [*_E2M1_VALUES, *(-v for v in _E2M1_VALUES)],
        dtype=torch.float32,
        device=rows.device,
    )
    x = torch.stack([lut[(q & 15).long()], lut[(q >> 4).long()]], -1).flatten(-2)
    sf = rows[..., d // 2 :].contiguous().view(torch.float8_e4m3fn).float()
    return (x * sf.repeat_interleave(BLOCK, dim=-1)).to(torch.bfloat16)


def nvfp4_pool_attention_args(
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
    """Arguments of ``nvfp4_pool_prefill_attention``: random bf16 queries for ``hkv * 16`` q heads of dim 128, a pool
    of ``rows`` rows and ``columns`` columns of random values quantized to NVFP4, and the ``[segments, 4]``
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
        quantize_nvfp4_pool_rows(k),
        quantize_nvfp4_pool_rows(v),
        seq_info,
        1.0 / math.sqrt(128) if scale is None else scale,
    )


def nvfp4_pool_attention_reference(*args: object) -> torch.Tensor:
    """fp32 attention for the arguments of ``nvfp4_pool_prefill_attention``: ``bf16_kv_attention_reference``
    (ExecuTorch's ``triton::sdpa_varlen`` on a global layer) over the decoded pool."""
    q, k_cache, v_cache, seq_info, scale = args
    assert isinstance(k_cache, torch.Tensor) and isinstance(v_cache, torch.Tensor)
    return bf16_kv_attention_reference(
        q,
        decode_nvfp4_pool_rows(k_cache),
        decode_nvfp4_pool_rows(v_cache),
        seq_info,
        0,
        scale,
    )
