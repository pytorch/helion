"""GQA-packed prefill attention over a BF16 KV pool in the batched-sequence layout, and its test inputs and reference.

``bf16_kv_prefill_attention`` is the Helion source the CuTe SM120 lowering
``helion._compiler.cute.bf16_kv_attention_sm120`` proves (its structural matcher
follows this kernel op for op).  It computes the prefill attention of one
sequence over a KV pool in the layout of ExecuTorch's off-graph KV cache: each
sequence keeps its keys and values in its own column of a
``[rows, columns, H_kv, D]`` BF16 storage, at row ``position % rows`` on a
sliding-window layer (a ring) and at row ``position`` on a global layer (a flat
history).  The step's segment comes at run time from ``seq_info``, the int32
``[S, 4]`` table of ``(q_start, q_len, col, kv_end)`` rows the runtime writes,
of which the kernel serves the first (``q_start`` 0): query row ``r < q_len``
is position ``kv_end - q_len + r`` and attends column ``col``; the rows past
``q_len`` give zeros.  One compiled kernel therefore serves every chunk of a
chunked prefill; the window is a compile-time constant (one kernel per layer
kind).  These are the semantics of ExecuTorch's ``triton::sdpa_varlen`` on BF16
storage for a step of one segment (causal, per-query window, every storage row
backed).  One program owns one kv head and a tile of query positions for all
``G = H_q / H_kv`` q heads, so every K/V tile feeds the G heads.
"""

from __future__ import annotations

import inspect
import math

import torch

import helion.language as hl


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


def bf16_kv_prefill_attention_module_source(window: int, scale: float) -> str:
    """The source of a module whose ``bf16_kv_prefill_attention(q, k_cache, v_cache, seq_info)`` is
    ``bf16_kv_prefill_attention`` with the window and the score scale written in as literals, line for line
    otherwise: the tensor-only form of the kernel, for callers that pass tensors only (a program export that compiles
    each call with its config, for one)."""
    assert math.isfinite(scale), scale
    source = inspect.getsource(bf16_kv_prefill_attention)
    for spelling, literal in (
        ("    window: int,\n    scale: float,\n", ""),
        ("window = hl.specialize(window)", f"window = {int(window)!r}"),
        ("(scale * 1.4426950408889634)", f"({float(scale)!r} * 1.4426950408889634)"),
    ):
        assert source.count(spelling) == 1
        source = source.replace(spelling, literal)
    return f"import torch\n\nimport helion.language as hl\n\n\n{source}"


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
    scale: float | None = None,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> tuple[object, ...]:
    """Arguments of ``bf16_kv_prefill_attention``: random bf16 queries for
    ``hkv * 16`` q heads of dim 128, a random BF16 pool of ``rows`` rows and
    ``columns`` columns, and the ``[segments, 4]`` ``seq_info`` whose first row is
    ``(0, q_len, col, kv_end)`` (``q_len`` defaults to ``lq``) and whose other
    rows are unused (zeros), as the runtime writes a step of one sequence."""
    gen = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(16 * hkv, lq, 128, device=device, generator=gen).to(torch.bfloat16)
    k = torch.randn(rows, columns, hkv, 128, device=device, generator=gen)
    v = torch.randn(rows, columns, hkv, 128, device=device, generator=gen)
    seq_info = torch.zeros(segments, 4, device=device, dtype=torch.int32)
    seq_info[0] = torch.tensor([0, lq if q_len is None else q_len, col, kv_end])
    return (
        q,
        k.to(torch.bfloat16),
        v.to(torch.bfloat16),
        seq_info,
        window,
        1.0 / math.sqrt(128) if scale is None else scale,
    )


def bf16_kv_live_rows(kv_end: int, window: int, rows: int) -> torch.Tensor:
    """The storage rows of the column that hold a key once ``kv_end`` positions are written: positions
    ``[max(kv_end - rows, 0), kv_end)`` at ``p % rows`` on a ring, ``[0, min(kv_end, rows))`` on a flat history."""
    if window > 0:
        return torch.arange(max(kv_end - rows, 0), kv_end) % rows
    return torch.arange(min(max(kv_end, 0), rows))


def bf16_kv_attention_reference(*args: object) -> torch.Tensor:
    """fp32 attention for the arguments of ``bf16_kv_prefill_attention``, as ExecuTorch's ``triton::sdpa_varlen``
    defines it for the first segment of ``seq_info`` (per-key causal, window and ring masks); a query that sees no
    key, and a row past ``q_len``, give zeros."""
    q, k_cache, v_cache, seq_info, window, scale = args
    assert isinstance(q, torch.Tensor) and isinstance(seq_info, torch.Tensor)
    assert isinstance(k_cache, torch.Tensor) and isinstance(v_cache, torch.Tensor)
    assert isinstance(window, int) and isinstance(scale, float)
    hq, lq, d = q.shape
    rows, _, hkv, _ = k_cache.shape
    _, q_len, col, kv_end = (int(v) for v in seq_info[0].tolist())
    out = torch.zeros(hq, lq, d, device=q.device)
    r = torch.arange(min(q_len, lq), device=q.device)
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
    groups = hq // hkv
    for h in range(hq):
        kvh = h // groups
        s = (q[h, : len(r)].float() @ keys[:, kvh].t()) * scale
        s = s.masked_fill(~visible, float("-inf"))
        p = torch.softmax(s, -1).nan_to_num(0.0)
        out[h, : len(r)] = p @ values[:, kvh]
    return out
