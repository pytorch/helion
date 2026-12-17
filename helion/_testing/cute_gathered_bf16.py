"""An independent paged NT contraction for CuTe source and native checks."""

from __future__ import annotations

import torch

import helion
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def routed_transposed_product(
    x: torch.Tensor,
    bank: torch.Tensor,
    order: torch.Tensor,
    nonzero_seed: hl.constexpr,
    shift_page: hl.constexpr,
    check_page: hl.constexpr,
) -> torch.Tensor:
    m, k = x.shape
    p = bank.size(1)
    out = torch.empty((order.numel(), m, p), device=x.device, dtype=torch.float32)
    for slot in hl.tile(order.numel(), block_size=1):
        address = order[slot.begin]
        if check_page:
            torch._assert_async(address >= 0, "nonnegative page")
        if shift_page:
            address = (address + 1) % bank.size(0)
        accumulator = hl.full([m, p], 1.0 if nonzero_seed else 0.0, torch.float32)
        for kk in hl.tile(k):
            accumulator = hl.dot(x[:, kk], bank[address, :, kk].T, acc=accumulator)
        out[slot.begin, :, :] = accumulator
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def masked_page_stream(
    q: torch.Tensor,
    bank: torch.Tensor,
    table: torch.Tensor,
    state: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    rows, depth = q.shape
    keys = bank.size(1)
    out = torch.empty_like(q, dtype=torch.float32)
    block_k = hl.register_block_size(depth)
    for tile_d in hl.tile(depth):
        # These two slices can share one cooperative load. The mask must read
        # the second row, including its shared-memory offset.
        limit = state[1, :]
        maximum = state[0, :].float()
        norm = hl.zeros([rows], dtype=torch.float32)
        output = hl.zeros([rows, tile_d], dtype=torch.float32)
        for page in hl.tile(0, 8, block_size=1):
            index = table[0, page.begin]
            scores = hl.zeros([rows, keys], dtype=torch.float32)
            for k in hl.tile(depth, block_size=block_k):
                scores = hl.dot(q[:, k], bank[index, :, k].T, acc=scores)
            pos = page.begin * keys + hl.arange(keys)
            scores = torch.where(
                pos[None, :] < limit[:, None], scores * scale, -float("inf")
            )
            new_max = torch.maximum(maximum, torch.amax(scores, dim=-1))
            safe = torch.where(new_max == -float("inf"), 0.0, new_max)
            alpha = torch.exp2(maximum - safe)
            probability = torch.exp2(scores - safe[:, None])
            norm = norm * alpha + torch.sum(probability, dim=-1)
            output = hl.dot(
                probability.to(torch.bfloat16),
                bank[index, :, tile_d],
                acc=output * alpha[:, None],
            )
            maximum = new_max
        out[:, tile_d] = (output + maximum[:, None]) / norm[:, None]
    return out


def split_paged_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    split_capacity: int = 64,
    value_pages: torch.Tensor | None = None,
    partial_template: torch.Tensor | None = None,
    observe_old_partial: hl.constexpr = False,  # pyrefly: ignore[bad-function-definition]
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Fixture: a causal gathered-dot producer and a split-weighted merge share a grid."""
    query_len = hl.specialize(query.size(1)) if value_pages is None else 1
    num_heads = hl.specialize(query.size(-2))
    query_dim = hl.specialize(query.size(-1))
    page = hl.specialize(kv_cache.size(-2))
    value_dim = hl.specialize(query_dim - 64)
    split_capacity = hl.specialize(split_capacity)
    rows = query_len * num_heads
    if value_pages is None:
        q2d = query.view(rows, query_dim)
        kv3 = kv_cache.view(kv_cache.size(0), page, query_dim)
        k_lat3 = kv3[:, :, :value_dim]
    else:
        q2d, kv3, k_lat3 = query, kv_cache, value_pages
    if partial_template is None:
        partial = torch.empty(
            (split_capacity, rows, value_dim), dtype=torch.float32, device=query.device
        )
    else:
        partial = torch.zeros_like(partial_template, dtype=torch.float32)
    peer = (
        partial.view(split_capacity, rows, value_dim)
        if observe_old_partial
        else partial
    )
    partial_lse = torch.empty(
        (split_capacity, rows), dtype=torch.float32, device=query.device
    )
    output = torch.empty((rows, value_dim), dtype=torch.bfloat16, device=query.device)
    qk_scale = scale * 1.44269504
    block_k = hl.register_block_size(query_dim)
    block_c = hl.register_block_size(split_capacity)

    for tile_s, tile_d in hl.tile([split_capacity, value_dim], block_size=[1, None]):
        seq_len = seq_lens[0]
        num_pages = (seq_len + page - 1) // page
        per_split = (num_pages + split_capacity - 1) // split_capacity
        begin = tile_s.begin * per_split
        end = torch.minimum(begin + per_split, num_pages)
        if begin < end:
            # Row q * H + h attends to positions < seq_len - (Q - 1) + q (causal
            # over the query tokens).
            limit = seq_len - (query_len - 1) + hl.arange(rows) // num_heads
            m_i = hl.full([rows], float("-inf"), dtype=torch.float32)
            l_i = hl.zeros([rows], dtype=torch.float32)
            acc = hl.zeros([rows, tile_d], dtype=torch.float32)
            for tile_j in hl.tile(begin, end, block_size=1):
                phys = block_tables[0, tile_j.begin]
                scores = hl.zeros([rows, page], dtype=torch.float32)
                for tile_k in hl.tile(query_dim, block_size=block_k):
                    scores = hl.dot(q2d[:, tile_k], kv3[phys, :, tile_k].T, acc=scores)
                pos = tile_j.begin * page + hl.arange(page)
                scores = torch.where(
                    pos[None, :] < limit[:, None], scores * qk_scale, float("-inf")
                )
                m_new = torch.maximum(m_i, torch.amax(scores, dim=-1))
                m_safe = torch.where(m_new == float("-inf"), 0.0, m_new)
                alpha = torch.exp2(m_i - m_safe)
                p = torch.exp2(scores - m_safe[:, None])
                l_i = l_i * alpha + torch.sum(p, dim=-1)
                v = k_lat3[phys, :, tile_d]
                acc = hl.dot(p.to(torch.bfloat16), v, acc=acc * alpha[:, None])
                m_i = m_new
            empty = l_i == 0
            safe_l = torch.where(empty, 1.0, l_i)
            previous = (
                peer[tile_s.begin, 0, tile_d.begin] + 0.0
                if observe_old_partial
                else 0.0
            )
            partial[tile_s.begin, :, tile_d] = torch.where(
                empty[:, None], 0.0, acc / safe_l[:, None]
            )
            if tile_d.begin == 0:
                lse = torch.where(empty, float("-inf"), m_i + torch.log2(safe_l))
                if observe_old_partial:
                    lse = lse + previous
                partial_lse[tile_s.begin, :] = lse

    # Combine over the live splits (masked loads skip the envelope's dead
    # splits): one pass for the maximum log-sum-exp, one for the weighted sum.
    for tile_r, tile_e in hl.tile([rows, value_dim]):
        seq_len = seq_lens[0]
        num_pages = (seq_len + page - 1) // page
        per_split = (num_pages + split_capacity - 1) // split_capacity
        live = (num_pages + per_split - 1) // per_split
        best = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        for tile_c in hl.tile(split_capacity, block_size=block_c):
            if tile_c.begin < live:
                ok = tile_c.index < live
                lse = hl.load(partial_lse, [tile_c, tile_r], extra_mask=ok[:, None])
                lse = torch.where(ok[:, None], lse, float("-inf"))
                best = torch.maximum(best, torch.amax(lse, dim=0))
        best = torch.where(best == float("-inf"), 0.0, best)
        denom = hl.zeros([tile_r], dtype=torch.float32)
        out = hl.zeros([tile_r, tile_e], dtype=torch.float32)
        for tile_c in hl.tile(split_capacity, block_size=block_c):
            if tile_c.begin < live:
                ok = tile_c.index < live
                lse = hl.load(partial_lse, [tile_c, tile_r], extra_mask=ok[:, None])
                w = torch.where(ok[:, None], torch.exp2(lse - best[None, :]), 0.0)
                vals = hl.load(
                    partial, [tile_c, tile_r, tile_e], extra_mask=ok[:, None, None]
                )
                denom = denom + torch.sum(w, dim=0)
                out = out + torch.sum(w[:, :, None] * vals, dim=0)
        output[tile_r, tile_e] = (out / denom[:, None]).to(torch.bfloat16)

    result = output.view(1, query_len, num_heads, value_dim)
    if observe_old_partial:
        return result, partial_lse
    return result


def partial_sink_inputs(
    template: torch.Tensor, observe_old_partial: bool
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    float,
    int,
    torch.Tensor,
    torch.Tensor,
    bool,
]:
    splits, rows, columns = template.shape
    depth = columns + 64
    device = template.device
    query = torch.zeros(rows, depth, device=device, dtype=torch.bfloat16)
    keys = torch.ones(2, 64, depth, device=device, dtype=torch.bfloat16)
    # A misplaced store changes the column pattern even with a single page.
    values = (torch.arange(columns, device=device) % 8 + 1).bfloat16().repeat(2, 64, 1)
    pages = torch.zeros(1, 1, device=device, dtype=torch.int32)
    length = torch.tensor([64], device=device, dtype=torch.int32)
    # Inductor retains fixed sizes even when a template stride is symbolic.
    for t in (query, keys, values, pages, length, template):
        setattr(t, HELION_STATIC_DIMS_ATTR, frozenset(range(t.ndim)))
    return (
        query,
        keys,
        pages,
        length,
        depth**-0.5,
        splits,
        values,
        template,
        observe_old_partial,
    )
