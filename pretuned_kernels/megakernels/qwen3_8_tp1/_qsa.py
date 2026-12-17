# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""Host side of Qwen3.8-Flash-Next's QSA attention chain (TP1, target verify):
shapes, the step metadata in SGLang's CUDA-graph layout, the scratch of the two
megakernels (``qsa_tp1``) and an FP32 torch reference of the whole chain.

A QSA layer (SGLang ``Qwen4ExpAttentionDecoderLayer.self_attention`` with the
``QwenSparseAttnBackend``, BF16 KV pool, target verify of W = 4 rows per request):

- qkv_proj [24 x (256 q | 256 gate), 512 k, 512 v] x 2560 and index_qk_proj
  [4 x 128 index q | 128 index k] x 2560, BF16 GEMMs (BF16 outputs);
- q / k: per-head GemmaRMSNorm (1 + w) -> BF16, NeoX rope on dims [0, 64) with
  interleaved mrope positions (``fused_qk_gemma_rmsnorm_rope_gate``); the window's
  K / V into the pool at ``out_cache_loc``;
- indexer: index q GemmaRMSNorm + rope (``qsa_index_q_prep``: eager roundings);
  each row's raw index key and its rope position into the request's pending ring;
  a row whose length closes a group of 4 compresses it (fp32 mean -> BF16 ->
  GemmaRMSNorm -> rope at the group's first position) into the compressed cache at
  ``write_locs``; rows with more than 512 complete groups score them
  (sum over the 4 heads of relu(q_h . Kc) / sqrt(128)) and take the top 512
  (SGLang's ``fast_topk``: a row with at most 512 groups takes all of them);
- attention per row: the selected groups' tokens (each group = 4 tokens) and the
  row's uncompressed tail ((pos + 1) // 4 * 4 .. pos), softmax(q k / 16) v over
  them, the output gate bf16(attn * sigmoid(gate)), o_proj [2560, 6144] BF16.
"""

from __future__ import annotations

import functools

import torch

HIDDEN = 2560
HEADS = 24
KV_HEADS = 2
GQA = HEADS // KV_HEADS  # 12
HEAD_DIM = 256
Q_SIZE = HEADS * HEAD_DIM  # 6144
QKV_ROWS = 2 * Q_SIZE + 2 * KV_HEADS * HEAD_DIM  # 13312
IDX_HEADS = 4
IDX_DIM = 128
IDX_ROWS = (IDX_HEADS + 1) * IDX_DIM  # 640
ROTARY = 64
RATIO = 4  # tokens per compressed group
BLOCK_TOPK = 512
TOKEN_TOPK = BLOCK_TOPK * RATIO  # 2048
PAGE = 64  # full-KV page (tokens)
CPAGE = PAGE // RATIO  # compressed page (groups)
W = 4  # verify rows per request (NEXTN 3 steps / 4 draft tokens)
EPS = 1e-6
SCALE = HEAD_DIM**-0.5
IDX_SCALE = IDX_DIM**-0.5
QROWS = 64  # the attention's query rows per (request, KV head): W x GQA = 48, padded


# ---------------------------------------------------------------- step metadata


def graph_metadata(seq_lens, req_pool_indices, r2t, ring_size, max_pages=None):
    """SGLang's target-verify graph metadata (``_qsa_graph_row_metadata_kernel``
    MODE 1) for committed lengths ``seq_lens`` [B] and request slots [B]: per row
    (T = W * B) its length, request, compressed length, compressed write slot (0:
    none), compressed page table, logical position, pending-ring slot and its
    group's ring slots (oldest first)."""
    dev = seq_lens.device
    B = seq_lens.numel()
    T = W * B
    rows = torch.arange(T, device=dev)
    req = req_pool_indices.long()[rows // W]
    row_len = seq_lens.long()[rows // W] + rows % W + 1
    cur = row_len - 1
    last_loc = r2t[req, cur].long()
    comp_lens = row_len // RATIO
    boundary = (row_len > 0) & (row_len % RATIO == 0)
    write_locs = torch.where(boundary, last_loc // RATIO, torch.zeros_like(last_loc))
    state_slots = req * ring_size + cur % ring_size
    members = (
        cur[:, None] - torch.arange(RATIO - 1, -1, -1, device=dev)[None, :]
    ).clamp_min(0)
    ring_locs = req[:, None] * ring_size + members % ring_size
    width_pages = r2t.shape[1] // PAGE
    if max_pages is None:
        max_pages = width_pages
    n = min(max_pages, width_pages)
    page_table = torch.zeros(T, max_pages, dtype=torch.int32, device=dev)
    page_table[:, :n] = (
        (r2t[req][:, : n * PAGE : PAGE].long() // PAGE).clamp_min(0).to(torch.int32)
    )
    i32 = torch.int32
    return {
        "row_len": row_len.to(i32),
        "row_req": req.to(i32),
        "comp_lens": comp_lens.to(i32),
        "write_locs": write_locs.to(i32),
        "page_table": page_table,
        "logical_pos": cur.to(i32),
        "state_slots": state_slots,
        "ring_locs": ring_locs.to(i32),
    }


# ---------------------------------------------------------------- rope


@functools.cache
def axis_map(device) -> torch.Tensor:
    """[32] the mrope axis of each rotary pair (interleaved sections [11, 11, 10])."""
    half = ROTARY // 2
    pair = torch.arange(half)
    m = torch.zeros(half, dtype=torch.int64)
    m[((pair % 3) == 1) & (pair < 11 * 3)] = 1
    m[((pair % 3) == 2) & (pair < 10 * 3)] = 2
    return m.to(device)


def rope_cache(max_position: int, device, theta: float = 1e7) -> torch.Tensor:
    """[max_position, 64] FP32 cos | sin (SGLang's RotaryEmbedding cache)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, ROTARY, 2, dtype=torch.float) / ROTARY))
    t = torch.arange(max_position, dtype=torch.float)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(device)


def _rope_cos_sin(cos_sin, positions):
    """cos / sin [T, 32] FP32 of each rotary pair at its mrope axis's position."""
    am = axis_map(positions.device)
    pos = positions.long()[am]  # [32, T]
    lanes = torch.arange(ROTARY // 2, device=positions.device)
    cos = cos_sin[pos, lanes[:, None]].T
    sin = cos_sin[pos, (lanes + ROTARY // 2)[:, None]].T
    return cos, sin


def bf(x):
    return x.to(torch.bfloat16).float()


def gemma_norm(x, w):
    """GemmaRMSNorm over the last dim of FP32 x (holding BF16 values) -> BF16 values."""
    inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return bf(x * inv * (1.0 + w.float()))


def rope_attn(xn, cos, sin):
    """``fused_qk_gemma_rmsnorm_rope_gate``'s rope of normed rows xn [T, H, 256]
    (FP32 math, BF16 out); cos / sin [T, 32]."""
    h = ROTARY // 2
    x1, x2 = xn[..., :h], xn[..., h:ROTARY]
    c, s = cos[:, None, :], sin[:, None, :]
    out = xn.clone()
    out[..., :h] = bf(x1 * c - x2 * s)
    out[..., h:ROTARY] = bf(x2 * c + x1 * s)
    return out


def rope_eager(xn, cos, sin):
    """``qsa_mrope_apply``'s rope (eager aten roundings: cos / sin and each product
    rounded to BF16)."""
    h = ROTARY // 2
    x1, x2 = xn[..., :h], xn[..., h:ROTARY]
    c, s = bf(cos)[:, None, :], bf(sin)[:, None, :]
    out = xn.clone()
    out[..., :h] = bf(bf(x1 * c) - bf(x2 * s))
    out[..., h:ROTARY] = bf(bf(x2 * c) + bf(x1 * s))
    return out


# ---------------------------------------------------------------- reference


def selected_tokens(topk_row, pos, length):
    """A row's attended positions as SGLang expands them: each selected group's 4
    tokens below ``length``, then the uncompressed tail (pos + 1) // 4 * 4 .. pos."""
    n = min(
        length // RATIO, BLOCK_TOPK
    )  # the list entries read (fused_kv_prepare's n / RATIO)
    blocks = topk_row[:n].long()
    blocks = blocks[blocks >= 0]
    toks = (
        blocks[:, None] * RATIO + torch.arange(RATIO, device=blocks.device)
    ).reshape(-1)
    toks = toks[toks < length]
    tail_start = (pos + 1) // RATIO * RATIO
    tail = torch.arange(tail_start, min(pos + 1, length), device=topk_row.device)
    return torch.cat([toks, tail])


def reference(x, w, st, md, positions, cos_sin, topk_override=None):
    """FP32 reference of one verify window: mutates ``st`` (K / V pool, ring,
    compressed cache) as SGLang does; returns the stages (q, k, v, gate, iq,
    logits (rows > 512 groups), topk, attn, out). ``topk_override``: use these
    selections (the served ones) instead of the reference's top-k."""
    T = x.shape[0]
    xf = x.float()
    qkv = bf(xf @ w["qkv"].float().T)
    idx = bf(xf @ w["idx"].float().T)
    qg = qkv[:, : 2 * Q_SIZE].view(T, HEADS, 2, HEAD_DIM)
    q_raw, gate = qg[:, :, 0], qg[:, :, 1]
    k_raw = qkv[:, 2 * Q_SIZE : 2 * Q_SIZE + KV_HEADS * HEAD_DIM].view(
        T, KV_HEADS, HEAD_DIM
    )
    v = qkv[:, 2 * Q_SIZE + KV_HEADS * HEAD_DIM :].view(T, KV_HEADS, HEAD_DIM)
    cos, sin = _rope_cos_sin(cos_sin, positions)
    q = rope_attn(gemma_norm(q_raw, w["q_norm"]), cos, sin)
    k = rope_attn(gemma_norm(k_raw, w["k_norm"]), cos, sin)
    loc = st["out_cache_loc"].long()
    live = loc != 0
    st["k"][loc[live]] = k[live].to(st["k"].dtype)
    st["v"][loc[live]] = v[live].to(st["v"].dtype)
    iq = rope_eager(
        gemma_norm(
            idx[:, : IDX_HEADS * IDX_DIM].view(T, IDX_HEADS, IDX_DIM), w["iq_norm"]
        ),
        cos,
        sin,
    )
    ik = idx[:, IDX_HEADS * IDX_DIM :]
    slots = md["state_slots"].long()
    st["ring_k"][slots] = ik.view(T, 1, IDX_DIM).to(st["ring_k"].dtype)
    st["ring_pos"][slots] = positions.long().T
    wl = md["write_locs"].long()
    for t in range(T):
        if int(wl[t]) == 0:
            continue
        mem = md["ring_locs"][t].long()
        mean = bf(st["ring_k"][mem].float().mean(0))  # [1, 128]
        p0 = st["ring_pos"][mem[0]]
        c0, s0 = _rope_cos_sin(cos_sin, p0.view(3, 1))
        kc = rope_eager(gemma_norm(mean, w["ik_norm"]).view(1, 1, IDX_DIM), c0, s0)
        st["comp"][wl[t]] = kc.view(1, IDX_DIM).to(st["comp"].dtype)
    comp_lens = md["comp_lens"].long()
    topk = torch.full((T, BLOCK_TOPK), -1, dtype=torch.int32, device=x.device)
    logits = {}
    for t in range(T):
        n = int(comp_lens[t])
        if n <= BLOCK_TOPK:
            topk[t, :n] = torch.arange(n, device=x.device, dtype=torch.int32)
            continue
        blocks = torch.arange(n, device=x.device)
        cslot = md["page_table"][t, blocks // CPAGE].long() * CPAGE + blocks % CPAGE
        kc = st["comp"][cslot].float().view(n, IDX_DIM)
        qi = iq[t].to(st["comp"].dtype).float()
        sc = torch.relu(qi @ kc.T).sum(0) * IDX_SCALE  # [n]
        logits[t] = sc
        topk[t] = torch.topk(sc, BLOCK_TOPK).indices.to(torch.int32)
    if topk_override is not None:
        topk = topk_override
    attn = torch.zeros(T, HEADS, HEAD_DIM, device=x.device)
    pos = md["logical_pos"].long()
    lens = md["row_len"].long()
    req = md["row_req"].long()
    for t in range(T):
        toks = selected_tokens(topk[t], int(pos[t]), int(lens[t]))
        sl = st["r2t"][req[t], toks].long()
        kk = st["k"][sl].float()  # [n, 2, 256]
        vv = st["v"][sl].float()
        qq = q[t].view(KV_HEADS, GQA, HEAD_DIM)
        s = torch.einsum("hgd,nhd->hgn", qq, kk) * SCALE
        p = s.softmax(-1)
        attn[t] = torch.einsum("hgn,nhd->hgd", p, vv).reshape(HEADS, HEAD_DIM)
    attn = bf(attn)
    gated = bf(attn * torch.sigmoid(gate))
    out = bf(gated.reshape(T, Q_SIZE) @ w["o"].float().T)
    return {
        "q": q,
        "k": k,
        "v": v,
        "gate": gate,
        "iq": iq,
        "ik": ik,
        "logits": logits,
        "topk": topk,
        "attn": attn,
        "out": out,
    }
