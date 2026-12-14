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

Task shape (the caller's root): the smallest row group whose (row group, split)
tasks fit one wave of workers (one row a task at one request), the group's rows
back to back in the task (a request's rows at several requests), so a worker's
serial rows are its own task's.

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
        q_lat = hl.load(q, [q_row, ALL, hl.arange(kv_lora)])
        q_rope = hl.load(q, [q_row, ALL, kv_lora + hl.arange(rope_dim)])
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
        key = hl.load(kv_cache, [safe.unsqueeze(1), hl.arange(kv_lora).unsqueeze(0)])
    if rope_dim:
        key_rope = hl.load(
            kv_cache,
            [safe.unsqueeze(1), (kv_lora + hl.arange(rope_dim)).unsqueeze(0)],
        )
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
