"""Sparse MLA splits (DeepSeek-style sparse attention over a top-k of cache slots,
absorbed MLA): a megakernel root's piece for one (row, split) of a verify window.

The MLA cache holds a slot's FP8 latent (``kv_lora`` bytes) and, when the model
has a decoupled rope, its FP8 rope dims after it (``rope_dim``: GLM-5.3 576 B a
slot, GLM-5.3 Flash 512 B and no rope). A row's queries are ``[16, kv_lora +
rope_dim]`` FP8 (the absorbed q of a TP4 rank's 16 heads); its top-k row lists
cache slots (-1 past them, packed).

A split is one block of ``split_n`` picks, no online rescaling, with swapped
operands (the picked slots as the MMA's rows, the 16 heads as its columns):
``S^T = K q^T`` over the latent (and the rope dims), the softmax in the log2
domain, P in E4M3 times ``p_scale`` against the FP8 latent (divided out), and
``O^T = K^T P^T`` over the latent. ``split`` returns the split's normalized
``O^T`` [kv_lora, 16] (FP32) and its log2-sum-exp2 [16] (-inf when no pick):
stock's trtllm-gen sparse MLA stores its multi-CTA KV-split partials so too. The
caller stores them in its own layout and merges the splits in split order.

Task shape: the caller's root, per (rows, split), in its source with a one-line
reason (GLM-5.3: one row a task, every row live with its own top-k list; Flash:
a request's lanes past one request, its dead lanes skipped and its tasks in one
wave).

Three-part queries and P (``hilo``; GLM-5.4 at <= 16 rows, where stock's
sparse MLA runs BF16 queries and F16 P against the FP8 cache converted
exactly): the queries arrive as three E4M3 parts of their BF16 values
(``[3, rows, heads, kv_lora + rope_dim]``, ``e4m3_parts``: q = p0 + p1 / 16 +
p2 / 256, exact from 2^-10 to 448 in magnitude, the range of an E4M3 query),
the QK over each part into an accumulator of its own; P (times its scale)
likewise (12 significant bits to F16's 11), the PV over the three. With
``stack_qk`` the QK's parts are one MMA's columns instead (``unstack_parts``:
head * 4 + part, a zero fourth part padding them to a power of two; bitwise the
separate MMAs' sums), so a split waits on one QK MMA chain, not three (one GB300,
a 6-row window's 96 one-wave splits alone: 8.5 -> 7.4 us). Measured on
served inputs against FP64 (8K / 256K, 6 / 12 rows, three layers): the
queries' error in S below FP32 accumulation's, the output 5-15x closer than
stock's F16 P (E4M3 q and P: 30-1000x further).

A piece reads with ``hl.load``, never a subscript (it runs on fake tensors,
where a subscript is torch's indexing, not a kernel load)."""

from __future__ import annotations

import torch

import helion.language as hl

ALL = slice(None)
# A split's window rows (``split``'s ``window_cache``): one TMA gather, the PV's
# FP8 K step (32).
W_ROWS = 32


def split(
    q: torch.Tensor,
    q_row: torch.Tensor | int,
    kv_cache: torch.Tensor,
    topk: torch.Tensor,
    row: torch.Tensor | int,
    split: torch.Tensor | int,
    *,
    split_n: int,
    top_k: int,
    kv_lora: int,
    rope_dim: int,
    scale_log2: float,
    p_scale: float,
    mask_unused: bool,
    hilo: bool = False,
    stack_qk: bool = False,
    heads: int = 16,
    window_cache: torch.Tensor | None = None,
    window_slots: torch.Tensor | None = None,
    w_n: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row ``q_row``'s queries over top-k row ``row``'s picks ``split * split_n``
    onward: (``O^T`` normalized [kv_lora, 16] FP32, log2-sum-exp2 [16]).

    ``window_cache`` (GLM-5.4's dual bank, with ``stack_qk``): the split's softmax
    also takes window row ``row``'s slots ``split * w_n`` onward (``window_slots``,
    -1 none) in ``window_cache``, ``w_n`` of them (up to ``W_ROWS``): stock's fused
    sparse decode spreads its window over its top-k splits so (each split's picks
    and window share one softmax), so the parts are the single bank's. Their
    ``W_ROWS`` rows are one TMA gather (past ``w_n`` the first's slot again, masked
    off), their QK the queries' stacked parts times the rows (``M`` 64: the 32-row
    gather is no MMA's rows), their PV K steps of the split's.

    ``mask_unused``: an unused pick (-1, or past the ``top_k`` width) loads no key
    (pointer gathers); else it reads the slot at its own top-k position (its P is
    0: an in-bounds row, no hot spot, and the gather stays a TMA gather, which
    reads every row it names).

    ``hilo``: ``q`` the three-part queries, three-part P (above; with the rope
    dims). ``stack_qk`` (with ``hilo``): the QK's parts as one MMA's columns, ``q``
    the three-part queries as rows ``[3 * rows * heads, kv_lora + rope_dim]``
    (``[3, rows, heads, ...]`` flattened), ``heads`` a row's."""
    # (the queries first: their load issues ahead of the picks' and keys' chain)
    if hilo and stack_qk:
        # row q_row's parts as rows head * 4 + part (a fourth part's rows masked: zeros)
        stack = hl.arange(4 * heads)
        part = stack % 4
        live = part < 3
        q_rows = (
            torch.where(live, part, 0) * (q.size(0) // 3) + q_row * heads + stack // 4
        )
        q_lat = hl.load(q, [q_rows, hl.arange(kv_lora)], extra_mask=live[:, None])
        q_rope = hl.load(
            q, [q_rows, kv_lora + hl.arange(rope_dim)], extra_mask=live[:, None]
        )
    elif hilo:
        q_parts = queries_hilo(q, q_row, kv_lora=kv_lora)
    elif rope_dim:
        q_lat = hl.load(q, [q_row, ALL, slice(None, kv_lora)])
        q_rope = hl.load(q, [q_row, ALL, slice(kv_lora, None)])
    else:
        q_lat = hl.load(q, [q_row, ALL, ALL])
    cols = split * split_n + hl.arange(split_n)
    if window_cache is not None:
        # (a literal: a module-level int reaches the kernel as a runtime scalar)
        w_rows = 32
        assert stack_qk and window_slots is not None and 0 < w_n <= w_rows == W_ROWS
        w_row = hl.arange(w_rows)
        w_live = w_row < w_n
        w_cols = split * w_n + torch.where(w_live, w_row, 0)
        w_slot = hl.load(window_slots, [row, w_cols])
        w_valid = w_live & (w_slot >= 0)
        w_safe = torch.where(w_valid, w_slot, w_cols)
    if mask_unused:
        listed = cols < top_k
        slot = hl.load(topk, [row, cols], extra_mask=listed)
        valid = (slot >= 0) & listed
        safe = torch.where(valid, slot, 0)
        key = hl.load(
            kv_cache,
            [safe.unsqueeze(1), hl.arange(kv_lora).unsqueeze(0)],
            extra_mask=valid.unsqueeze(1),
        )
    else:
        slot = hl.load(topk, [row, cols])
        valid = slot >= 0
        safe = torch.where(valid, slot, cols)
        key = hl.load(kv_cache, [safe, hl.arange(kv_lora)])
    if hilo:
        key_rope = hl.load(kv_cache, [safe, kv_lora + hl.arange(rope_dim)])
        if window_cache is not None:
            w_key = hl.load(window_cache, [w_safe, hl.arange(kv_lora)])
            w_rope = hl.load(window_cache, [w_safe, kv_lora + hl.arange(rope_dim)])
        if stack_qk:
            s_all = hl.dot(key, q_lat.T, out_dtype=torch.float32)
            s_all = hl.dot(key_rope, q_rope.T, acc=s_all, out_dtype=torch.float32)
            if window_cache is not None:
                sw_all = hl.dot(q_lat, w_key.T, out_dtype=torch.float32)
                sw_all = hl.dot(q_rope, w_rope.T, acc=sw_all, out_dtype=torch.float32)
            s_0, s_1, s_2 = unstack_parts(s_all, split_n, heads)
            scores = s_0 + (s_1 + s_2 * 0.0625) * 0.0625
        else:
            scores = scores_hilo(key, key_rope, *q_parts)
    elif rope_dim:
        key_rope = hl.load(kv_cache, [safe, kv_lora + hl.arange(rope_dim)])
        scores = hl.dot(key, q_lat.T, out_dtype=torch.float32)
        scores = hl.dot(key_rope, q_rope.T, acc=scores, out_dtype=torch.float32)
    else:
        scores = hl.dot(key, q_lat.T, out_dtype=torch.float32)
    scores = torch.where(valid.unsqueeze(1), scores * scale_log2, float("-inf"))
    sp_max = torch.amax(scores, dim=0)
    if window_cache is not None:
        sw_0, sw_1, sw_2 = unstack_parts(sw_all.T, w_rows, heads)
        w_scores = sw_0 + (sw_1 + sw_2 * 0.0625) * 0.0625
        w_scores = torch.where(
            w_valid.unsqueeze(1), w_scores * scale_log2, float("-inf")
        )
        sp_max = torch.maximum(sp_max, torch.amax(w_scores, dim=0))
    safe_max = torch.where(sp_max == float("-inf"), 0.0, sp_max)
    prob = torch.exp2(scores - safe_max.unsqueeze(0))
    sp_sum = torch.sum(prob, dim=0)
    if window_cache is not None:
        w_prob = torch.exp2(w_scores - safe_max.unsqueeze(0))
        sp_sum = sp_sum + torch.sum(w_prob, dim=0)
    if hilo:
        p0, p1, p2 = e4m3_parts(prob * p_scale)
        if window_cache is not None:
            # (a part's window PV right after its picks': one accumulator in
            # tensor memory at a time, as without the window)
            wp0, wp1, wp2 = e4m3_parts(w_prob * p_scale)
            acc = hl.dot(key.T, p0, out_dtype=torch.float32)
            acc = hl.dot(w_key.T, wp0, acc=acc, out_dtype=torch.float32)
            acc_1 = hl.dot(key.T, p1, out_dtype=torch.float32)
            acc_1 = hl.dot(w_key.T, wp1, acc=acc_1, out_dtype=torch.float32)
            acc_2 = hl.dot(key.T, p2, out_dtype=torch.float32)
            acc_2 = hl.dot(w_key.T, wp2, acc=acc_2, out_dtype=torch.float32)
        else:
            acc = hl.dot(key.T, p0, out_dtype=torch.float32)
            acc_1 = hl.dot(key.T, p1, out_dtype=torch.float32)
            acc_2 = hl.dot(key.T, p2, out_dtype=torch.float32)
        acc = acc + (acc_1 + acc_2 * 0.0625) * 0.0625
    else:
        acc = hl.dot(
            key.T, (prob * p_scale).to(torch.float8_e4m3fn), out_dtype=torch.float32
        )
    seen = sp_sum > 0.0
    safe_sum = torch.where(seen, sp_sum, 1.0)
    out_t = acc / (p_scale * safe_sum.unsqueeze(0))
    lse = torch.where(seen, safe_max + torch.log2(safe_sum), float("-inf"))
    return out_t, lse


# ----------------------------------------------------------------------------------------------
# Chunks: a task's run of blocks, online
# ----------------------------------------------------------------------------------------------
#
# A chunk is a run of ``split_n``-pick blocks of one row, folded with the online softmax
# (``_flash_decode.fused_step``, swap-AB: the picks as the MMA's rows) into ONE partial: a row
# takes as many tasks as fill one wave of the workers, as stock's trtllm-gen sparse MLA spreads
# a row's KV over 3 CTAs, instead of one task (and one stored partial) a block. The plan, in the
# kernel's host code (a helper call there would drop its TMA descriptors): the most chunks a row
# that keep the tasks in one wave of the workers (balanced runs, lengths differing by at most
# one), the partials' slots (the merge's columns) a power of two:
#
#     chunks = max(1, min(blocks, workers // rows))
#     slots = 1 << (chunks - 1).bit_length()
#
# and the root (device loops live in the kernel's own source):
#
#     for ck_t, ck_c in hl.tile([rows, chunks], block_size=[1, 1]):
#         ck_lo = ck_c.begin * blocks // chunks          # balanced runs of blocks
#         ck_hi = (ck_c.begin + 1) * blocks // chunks
#         ck_ql, ck_qr = queries(q, ck_t.begin, kv_lora=..., rope_dim=...)
#         ck_max = hl.full([heads], NO_MAX, dtype=torch.float32)
#         ck_sum = hl.zeros([heads], dtype=torch.float32)
#         ck_acc = hl.zeros([kv_lora, heads], dtype=torch.float32)
#         for ck_i in hl.grid(ck_lo, ck_hi):
#             ck_key, ck_rope, ck_valid = keys(kv_cache, topk, ck_t.begin, ck_i * split_n, ...)
#             ck_s = fd.masked(raw_scores(ck_key, ck_rope, ck_ql, ck_qr), ck_valid[:, None])
#             ck_max, ck_sum, ck_acc = fd.fused_step(
#                 [ck_s], [ck_key], ck_max, ck_sum, ck_acc, scale_log2, True, swap=True)
#         ck_out, ck_lse = fd.split_finish(ck_acc, ck_max, ck_sum, 1 / fd.P_SCALE_FP8, swap=True)
#
# The running max starts at NO_MAX, finite, not -inf: a block whose picks are all unused (-1:
# rows with fewer keys than the top-k width) leaves it there, its correction exp2(0) = 1 on a zero
# accumulator and its P exp2(-inf) = 0, where -inf - -inf would be NaN.
NO_MAX = -1.0e30


def queries(
    q: torch.Tensor, q_row: torch.Tensor | int, *, kv_lora: int, rope_dim: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Row ``q_row``'s queries: (latent [16, kv_lora], rope [16, rope_dim] or None)."""
    q_lat = hl.load(q, [q_row, ALL, slice(None, kv_lora)])
    if not rope_dim:
        return q_lat, None
    return q_lat, hl.load(q, [q_row, ALL, slice(kv_lora, None)])


def keys(
    kv_cache: torch.Tensor,
    topk: torch.Tensor,
    row: torch.Tensor | int,
    first: torch.Tensor | int,
    *,
    split_n: int,
    kv_lora: int,
    rope_dim: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Top-k row ``row``'s picks ``first .. first + split_n``: (latent keys [split_n, kv_lora],
    rope keys or None, valid [split_n]). An unused pick (-1) reads the slot at its own top-k
    position (in bounds, no hot spot; the gather stays a TMA gather) and is masked by ``valid``."""
    cols = first + hl.arange(split_n)
    slot = hl.load(topk, [row, cols])
    valid = slot >= 0
    safe = torch.where(valid, slot, cols)
    key = hl.load(kv_cache, [safe, hl.arange(kv_lora)])
    if not rope_dim:
        return key, None, valid
    return key, hl.load(kv_cache, [safe, kv_lora + hl.arange(rope_dim)]), valid


def raw_scores(
    key: torch.Tensor,
    key_rope: torch.Tensor | None,
    q_lat: torch.Tensor,
    q_rope: torch.Tensor | None,
) -> torch.Tensor:
    """``S^T = K q^T`` [split_n, 16] over the latent and the rope dims (unscaled, unmasked)."""
    scores = hl.dot(key, q_lat.T, out_dtype=torch.float32)
    if key_rope is None:
        return scores
    return hl.dot(key_rope, q_rope.T, acc=scores, out_dtype=torch.float32)


# ----------------------------------------------------------------------------------------------
# Three-part queries and P (``hilo``)
# ----------------------------------------------------------------------------------------------


def queries_hilo(
    q: torch.Tensor, q_row: torch.Tensor | int, *, kv_lora: int
) -> tuple[torch.Tensor, ...]:
    """Row ``q_row``'s three-part queries (``q`` [3, rows, 16, kv_lora + rope_dim]):
    (latent parts 0-2 [16, kv_lora], rope parts 0-2 [16, rope_dim])."""
    lat = tuple(hl.load(q, [i, q_row, ALL, slice(None, kv_lora)]) for i in range(3))
    rope = tuple(hl.load(q, [i, q_row, ALL, slice(kv_lora, None)]) for i in range(3))
    return (*lat, *rope)


def scores_hilo(
    key: torch.Tensor,
    key_rope: torch.Tensor,
    lat_0: torch.Tensor,
    lat_1: torch.Tensor,
    lat_2: torch.Tensor,
    rope_0: torch.Tensor,
    rope_1: torch.Tensor,
    rope_2: torch.Tensor,
) -> torch.Tensor:
    """``S^T = K q^T`` [split_n, 16] of ``queries_hilo``' parts (unscaled, unmasked):
    each part over the latent and rope dims in an accumulator of its own, then
    ``s0 + (s1 + s2 / 16) / 16``."""
    s_0 = hl.dot(key, lat_0.T, out_dtype=torch.float32)
    s_0 = hl.dot(key_rope, rope_0.T, acc=s_0, out_dtype=torch.float32)
    s_1 = hl.dot(key, lat_1.T, out_dtype=torch.float32)
    s_1 = hl.dot(key_rope, rope_1.T, acc=s_1, out_dtype=torch.float32)
    s_2 = hl.dot(key, lat_2.T, out_dtype=torch.float32)
    s_2 = hl.dot(key_rope, rope_2.T, acc=s_2, out_dtype=torch.float32)
    return s_0 + (s_1 + s_2 * 0.0625) * 0.0625


def unstack_parts(
    x: torch.Tensor, n: int, heads: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """An MMA result [n, 4 * heads] over parts stacked as columns head * 4 + part:
    parts 0-2 [n, heads] (head-major: a head's columns as the one-part MMA's)."""
    even, odd = hl.split(x.reshape(n, heads, 2, 2))
    x0, x2 = hl.split(even)
    x1, _ = hl.split(odd)
    return x0, x1, x2


def e4m3_parts(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 ``p`` (the queries' BF16 values, or P times its scale) as E4M3 (p0, p1,
    p2): p ~ p0 + p1 / 16 + p2 / 256, exact for BF16 values from 2^-10 to 448 in
    magnitude (the casts saturate past 448: +-448, as an E4M3 query's)."""
    p0 = p.to(torch.float8_e4m3fn)
    r1 = (p - p0.to(torch.float32)) * 16.0
    p1 = r1.to(torch.float8_e4m3fn)
    p2 = ((r1 - p1.to(torch.float32)) * 16.0).to(torch.float8_e4m3fn)
    return p0, p1, p2
