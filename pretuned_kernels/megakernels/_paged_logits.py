"""Paged index-K logits (DeepSeek-style sparse attention indexers): a megakernel
root's pieces for a task's share of a step's logits.

The index-K cache holds, per page of ``page`` (64) keys, the keys' FP8 values as
rows 0-63 of a ``[pages, 66, head_dim]`` view and their FP32 scales at ``2048 + j``
of a ``[pages, 2112]`` view (SGLang's layout: GLM-5.3, GLM-5.3 Flash's pooled keys,
Mistral-Large-4). A row's logit for key ``j`` is DeepGEMM's: the sum over heads of
``w[h] * relu(k_j . q_h)``, times the key's scale.

Work split: every request's pages (its window's last row bounds them) are split
evenly over the tasks as contiguous runs, task ``w`` taking the flattened pages
``[w * total // tasks, (w + 1) * total // tasks)``. A task reads 1-2 requests'
queries and head weights, each once, and a contiguous run of each one's pages:
no per-request prologue repeats over the tasks, and the keys stream at the
balanced rate whatever the requests' contexts.

Per page: the page's keys (a TMA box when the kernel rides ``cache_keys`` on its
ring) against each row group's queries in one MMA (keys x group rows * heads),
then DeepGEMM's epilogue as sums: relu as ``s + |s|``, the head weights' products
summed over ``h = 4 k + m`` by ``k``, then ``(c0 + c2) + (c1 + c3)``, halved,
times the key's scale, read with the page (a scale chain ahead of the page is
slower: it holds registers and loads). The page ids run three pages ahead, off
the page's chain.

Helion's device loops live in the kernel's own source, so a kernel spells the
root as (the names are the kernel's; the pieces carry everything else; they read
with ``hl.load``, never a subscript: a helper runs on fake tensors, where a
subscript is torch's indexing, not a kernel load)::

    for lg_w in hl.tile(tasks, block_size=1):
        lg_run = paged_run(lg_w, tasks, requests, window, lengths, ...)
        for lg_bt in hl.tile(requests, block_size=1):
            lg_steps, lg_p0 = paged_span(lg_bt.begin, lg_run)
            if lg_steps > 0:
                lg_req, lg_ph1, lg_ph2, lg_ph3 = paged_request(
                    lg_bt.begin, lg_steps, lg_p0, page_table, ...
                )
                for lg_i in hl.tile(lg_steps, block_size=1):
                    lg_ph1, lg_ph2, lg_ph3 = paged_page(
                        lg_i.begin, lg_req, lg_ph1, lg_ph2, lg_ph3, ...
                    )
"""

from __future__ import annotations

import torch

import helion.language as hl


def paged_run(
    task: hl.Tile,
    tasks: int,
    requests: int,
    window: int,
    lengths: torch.Tensor,
    *,
    req_lanes: int,
    min_keys: int = 0,
    page: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Task ``task``'s run of the flattened pages: ``(lanes, request pages, lo,
    hi)``. ``lengths`` [rows] holds each row's key count; a request's last row
    bounds its pages, and a request whose last row has at most ``min_keys`` keys
    gets none (SGLang's top-k then takes every key, whatever its logits).
    ``req_lanes`` is ``requests`` rounded up to a power of two."""
    lanes = hl.arange(req_lanes)
    last_lens = hl.load(
        lengths, [lanes * window + window - 1], extra_mask=lanes < requests
    )
    req_pages = torch.where(last_lens > min_keys, (last_lens + page - 1) // page, 0)
    total = torch.sum(req_pages)
    lo = task.begin * total // tasks
    hi = (task.begin + 1) * total // tasks
    return lanes, req_pages, lo, hi


def paged_span(
    b: torch.Tensor,
    run: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Request ``b``'s share of the task's run: ``(pages, first page)``; no
    pages (zero or less) when the run misses the request."""
    lanes, req_pages, lo, hi = run
    beg = torch.sum(torch.where(lanes < b, req_pages, 0))
    end = beg + torch.sum(torch.where(lanes == b, req_pages, 0))
    first = torch.maximum(lo, beg)
    return torch.minimum(hi, end) - first, first - beg


def paged_request(
    b: torch.Tensor,
    steps: torch.Tensor,
    p0: torch.Tensor,
    page_table: torch.Tensor,
    table_stride: int,
    q8_rows: torch.Tensor,
    gate: torch.Tensor,
    q_scale: torch.Tensor,
    weight_scale: float,
    *,
    window: int,
    group: int,
    heads: int = 32,
    page: int = 64,
) -> tuple[tuple, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Request ``b``'s pieces for its ``steps`` pages from page ``p0``: ``(the
    request, ids 1-3 pages ahead)``.

    - ``page_table``: request ``b``'s pages in its row ``b * table_stride``.
    - ``q8_rows`` [rows * heads, head_dim]: FP8 queries, row ``r``'s heads at
      ``r * heads``.
    - Head weights: ``gate`` (the indexer's weights_proj output: [rows, heads] FP32
      holding BF16 values, or [chunks, rows, heads] FP32 K-chunk partials, summed
      in order and rounded to BF16) * ``weight_scale`` (softmax_scale *
      heads^-0.5) * ``q_scale`` [rows, heads] (the FP8 queries' scales).
    - ``group``: the rows of one MMA (a power of two; the MMA's N is ``group *
      heads``). It divides ``window`` unless there is one request, whose last
      group may run into padding rows (``q8_rows``, ``gate``, ``q_scale`` and
      the logits cover them).
    """
    assert heads == 32
    groups = (window + group - 1) // group
    pend = p0 + steps
    row = b * table_stride
    rows = []
    queries = []
    weights = []
    for g in hl.static_range(groups):
        rg = b * window + g * group + hl.arange(group)
        rows.append(rg)
        q_at = (b * window + g * group) * heads + hl.arange(group * heads)
        queries.append(hl.load(q8_rows, [q_at, slice(None)]))
        if gate.dim() == 3:
            gw = hl.load(gate, [0, rg, slice(None, heads)])
            for c in hl.static_range(1, gate.size(0)):
                gw = gw + hl.load(gate, [c, rg, slice(None, heads)])
            gw = gw.to(torch.bfloat16).to(torch.float32)
        else:
            gw = hl.load(gate, [rg, slice(None, heads)])
        qs = hl.load(q_scale, [rg, slice(None)])
        weights.append((gw * weight_scale * qs).reshape(group, 8, 4)[None, :, :, :])
    # off the pages' chain: each page's physical page three pages ahead
    ph1 = hl.load(page_table, [row, p0])
    a2 = p0 + 1
    ph2 = hl.load(page_table, [row, a2], extra_mask=a2 < pend)
    a3 = p0 + 2
    ph3 = hl.load(page_table, [row, a3], extra_mask=a3 < pend)
    return (p0, pend, row, rows, queries, weights), ph1, ph2, ph3


def paged_page(
    i: torch.Tensor,
    request: tuple,
    ph1: torch.Tensor,
    ph2: torch.Tensor,
    ph3: torch.Tensor,
    page_table: torch.Tensor,
    cache_keys: torch.Tensor,
    cache_scales: torch.Tensor,
    logits: torch.Tensor,
    *,
    group: int,
    page: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The request's ``i``-th page: each row group's logits over its keys into
    ``logits`` [rows, pages * page] (row ``r``'s at the keys' positions); returns
    the next page's prefetch state."""
    p0, pend, row, rows, queries, weights = request
    pg = p0 + i
    phys = ph1
    ph1 = ph2
    ph2 = ph3
    at3 = pg + 3
    ph3 = hl.load(page_table, [row, at3], extra_mask=at3 < pend)
    sc = hl.load(cache_scales, [phys, slice(32 * page, 33 * page)])
    pos = pg * page + hl.arange(page)
    keys = hl.load(cache_keys, [phys, slice(None, page), slice(None)])
    for g in hl.static_range(len(rows)):
        s = hl.dot(keys, queries[g].T, out_dtype=torch.float32)
        r = (s + torch.abs(s)).reshape(page, group, 8, 4)
        c = torch.sum(r * weights[g], dim=2)
        pair = torch.sum(c.reshape(page, group, 2, 2), dim=2)
        out = torch.sum(pair, dim=2) * 0.5 * sc[:, None]
        hl.store(logits, [rows[g][:, None], pos[None, :]], out.T)
    return ph1, ph2, ph3
