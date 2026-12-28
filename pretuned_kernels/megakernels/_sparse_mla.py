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

A piece reads with ``hl.load``, never a subscript (it runs on fake tensors,
where a subscript is torch's indexing, not a kernel load)."""

from __future__ import annotations

import torch

import helion.language as hl

ALL = slice(None)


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row ``q_row``'s queries over top-k row ``row``'s picks ``split * split_n``
    onward: (``O^T`` normalized [kv_lora, 16] FP32, log2-sum-exp2 [16]).

    ``mask_unused``: an unused pick (-1, or past the ``top_k`` width) loads no key
    (pointer gathers); else it reads the slot at its own top-k position (its P is
    0: an in-bounds row, no hot spot, and the gather stays a TMA gather, which
    reads every row it names)."""
    # (the queries first: their load issues ahead of the picks' and keys' chain)
    if rope_dim:
        q_lat = hl.load(q, [q_row, ALL, slice(None, kv_lora)])
        q_rope = hl.load(q, [q_row, ALL, slice(kv_lora, None)])
    else:
        q_lat = hl.load(q, [q_row, ALL, ALL])
    cols = split * split_n + hl.arange(split_n)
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
    if rope_dim:
        key_rope = hl.load(kv_cache, [safe, kv_lora + hl.arange(rope_dim)])
        scores = hl.dot(key, q_lat.T, out_dtype=torch.float32)
        scores = hl.dot(key_rope, q_rope.T, acc=scores, out_dtype=torch.float32)
    else:
        scores = hl.dot(key, q_lat.T, out_dtype=torch.float32)
    scores = torch.where(valid.unsqueeze(1), scores * scale_log2, float("-inf"))
    sp_max = torch.amax(scores, dim=0)
    safe_max = torch.where(sp_max == float("-inf"), 0.0, sp_max)
    prob = torch.exp2(scores - safe_max.unsqueeze(0))
    sp_sum = torch.sum(prob, dim=0)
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
