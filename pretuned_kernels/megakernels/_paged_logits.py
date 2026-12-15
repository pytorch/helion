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

A run's pages go ``STEP_PAGES`` (4) at a step: each page's keys (a TMA box when
the kernel rides ``cache_keys`` on its ring) against each row group's queries in
one MMA (keys x group rows * heads), every MMA of the step issued before the
first epilogue (each page's epilogue overlaps the later pages' MMAs; one page a
step, or the pages' MMAs and epilogues interleaved, serialize them). Then per page
DeepGEMM's epilogue as sums: relu as ``s + |s|``, the head weights' products
summed over ``h = 4 k + m`` by ``k``, then ``(c0 + c2) + (c1 + c3)``, halved,
times the key's scale, read with the page (a scale chain ahead of the page is
slower: it holds registers and loads). The pages past the run's end in its last
step are computed and not stored. The physical page ids run two steps ahead,
off the pages' chain, as ``2 * STEP_PAGES`` scalars (a device loop carries
tensors, not tuples).

Helion's device loops live in the kernel's own source, so a kernel spells the
root as (the names are the kernel's; the pieces carry everything else; they read
with ``hl.load``, never a subscript: a helper runs on fake tensors, where a
subscript is torch's indexing, not a kernel load)::

    for lg_w in hl.tile(tasks, block_size=1):
        lg_run = paged_run(lg_w, tasks, requests, window, lengths, ...)
        for lg_bt in hl.tile(requests, block_size=1):
            lg_steps, lg_p0 = paged_span(lg_bt.begin, lg_run)
            if lg_steps > 0:
                # (2 * STEP_PAGES names: lg_ph1, ..., lg_ph8)
                lg_req, lg_ph1, ..., lg_ph8 = paged_request(
                    lg_bt.begin, lg_steps, lg_p0, page_table, ...
                )
                for lg_i in hl.tile(paged_steps(lg_steps), block_size=1):
                    lg_ph1, ..., lg_ph8 = paged_page(
                        lg_i.begin, lg_req, page_table, ..., lg_ph1, ..., lg_ph8, ...
                    )
"""

from __future__ import annotations

import torch

import helion.language as hl

STEP_PAGES = 4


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
    unit: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Task ``task``'s run of the flattened pages: ``(lanes, request pages, lo,
    hi)``, counted in units of ``unit`` pages (a request's last unit runs past
    its last page where ``unit`` does not divide them). ``lengths`` [rows] holds each row's key count; a request's last row
    bounds its pages, and a request whose last row has at most ``min_keys`` keys
    gets none (SGLang's top-k then takes every key, whatever its logits).
    ``req_lanes`` is ``requests`` rounded up to a power of two. The indexer's
    tasks write per-key logits with no merge, so a task may span two requests;
    merged split-KV attention uses ``_flash_decode.proportional_plan``, which
    never crosses a request."""
    lanes = hl.arange(req_lanes)
    last_lens = hl.load(
        lengths, [lanes * window + window - 1], extra_mask=lanes < requests
    )
    span = unit * page
    req_pages = torch.where(last_lens > min_keys, (last_lens + span - 1) // span, 0)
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
    q_scale: torch.Tensor | None,
    weight_scale: float,
    *,
    window: int,
    group: int,
    lanes: int = 0,
    heads: int = 32,
    page: int = 64,
    step_pages: int = STEP_PAGES,
) -> tuple:
    """Request ``b``'s pieces for its ``steps`` pages from page ``p0``: ``(the
    request, *its first two steps' physical pages)``.

    - ``page_table``: request ``b``'s pages in its row ``b * table_stride``.
    - ``q8_rows`` [rows * heads, head_dim]: FP8 queries, row ``r``'s heads at
      ``r * heads``.
    - Head weights: ``gate`` (the indexer's weights_proj output: [rows, heads] FP32
      holding BF16 values, or [chunks, rows, heads] FP32 K-chunk partials, summed
      in order and rounded to BF16) * ``weight_scale`` (softmax_scale *
      heads^-0.5) * ``q_scale`` [rows, heads] (the FP8 queries' scales); with no
      ``q_scale``, ``gate`` holds the head weights themselves.
    - ``group``: the rows of one MMA (a power of two; the MMA's N is ``group *
      heads``). It divides ``window`` unless there is one request, whose last
      group may run into padding rows (``q8_rows``, ``gate``, ``q_scale`` and
      the logits cover them).
    - ``lanes``: with several requests, a kernel whose own roots lay each request's
      rows out on ``lanes`` lanes (``window <= lanes``, a multiple of ``group``)
      passes it: the queries and head weights are read at lane ``b * lanes + t``,
      the logits written at SGLang's dense row ``b * window + t``, the dead lanes'
      (``t >= window``) logits not stored. 0: the queries' rows are the logits'.
    """
    assert heads == 32
    groups = (window + group - 1) // group
    stride = lanes or window
    pend = p0 + steps
    row = b * table_stride
    rows = []
    queries = []
    weights = []
    for g in hl.static_range(groups):
        rg = b * stride + g * group + hl.arange(group)
        rows.append(b * window + g * group + hl.arange(group) if lanes else rg)
        q_at = (b * stride + g * group) * heads + hl.arange(group * heads)
        queries.append(hl.load(q8_rows, [q_at, slice(None)]))
        if gate.dim() == 3:
            gw = hl.load(gate, [0, rg, slice(None, heads)])
            for c in hl.static_range(1, gate.size(0)):
                gw = gw + hl.load(gate, [c, rg, slice(None, heads)])
            gw = gw.to(torch.bfloat16).to(torch.float32)
        else:
            gw = hl.load(gate, [rg, slice(None, heads)])
        if q_scale is not None:
            qs = hl.load(q_scale, [rg, slice(None)])
            gw = gw * weight_scale * qs
        weights.append(gw.reshape(group, 8, 4)[None, :, :, :])
    # off the pages' chain: the physical pages two steps ahead
    ids = [hl.load(page_table, [row, p0])]
    for k in hl.static_range(1, 2 * step_pages):
        ids.append(hl.load(page_table, [row, p0 + k], extra_mask=p0 + k < pend))
    # (the live rows' count when lanes hold dead rows: their logits are not stored)
    live = window if lanes and window % group else None
    return ((p0, pend, row, rows, queries, weights, live), *ids)


def paged_steps(steps: torch.Tensor, step_pages: int = STEP_PAGES) -> torch.Tensor:
    """The steps of a run of ``steps`` pages."""
    return (steps + step_pages - 1) // step_pages


def paged_page(
    i: torch.Tensor,
    request: tuple,
    page_table: torch.Tensor,
    cache_keys: torch.Tensor,
    cache_scales: torch.Tensor,
    logits: torch.Tensor,
    *ids: torch.Tensor,
    group: int,
    page: int = 64,
    step_pages: int = STEP_PAGES,
) -> tuple[torch.Tensor, ...]:
    """The request's ``i``-th step (``ids``: its pages and the next step's): each
    row group's logits over its pages' keys into ``logits`` [rows, pages * page]
    (row ``r``'s at the keys' positions); returns the next step's ``ids``."""
    p0, pend, row, rows, queries, weights, live = request
    pg = p0 + step_pages * i
    nxt = list(ids[step_pages:])
    for k in hl.static_range(step_pages):
        at = pg + 2 * step_pages + k
        nxt.append(hl.load(page_table, [row, at], extra_mask=at < pend))
    scales = []
    keys = []
    for j in hl.static_range(step_pages):
        scales.append(hl.load(cache_scales, [ids[j], slice(32 * page, 33 * page)]))
        keys.append(hl.load(cache_keys, [ids[j], slice(None, page), slice(None)]))
    # every row group's MMAs ahead of the step's first epilogue (a group's epilogues
    # ahead of the next group's MMAs leave the tensor core idle under them)
    dots = [
        [
            hl.dot(keys[j], queries[g].T, out_dtype=torch.float32)
            for j in hl.static_range(step_pages)
        ]
        for g in hl.static_range(len(rows))
    ]
    for g in hl.static_range(len(rows)):
        s = dots[g]
        for j in hl.static_range(step_pages):
            pos = (pg + j) * page + hl.arange(page)
            r = (s[j] + torch.abs(s[j])).reshape(page, group, 8, 4)
            c = torch.sum(r * weights[g], dim=2)
            pair = torch.sum(c.reshape(page, group, 2, 2), dim=2)
            out = torch.sum(pair, dim=2) * 0.5 * scales[j][:, None]
            if live is not None:
                # (dead lanes: rows past the request's window, not stored)
                lane = g * group + hl.arange(group)
                held = (lane[:, None] + pos[None, :] * 0) < live
                if j > 0:
                    held = held & ((pos[None, :] + rows[g][:, None] * 0) < pend * page)
                hl.store(
                    logits, [rows[g][:, None], pos[None, :]], out.T, extra_mask=held
                )
            elif j == 0:
                hl.store(logits, [rows[g][:, None], pos[None, :]], out.T)
            else:
                hl.store(
                    logits,
                    [rows[g][:, None], pos[None, :]],
                    out.T,
                    extra_mask=(pos[None, :] + rows[g][:, None] * 0) < pend * page,
                )
    return (*nxt,)


# The pages a step of the signed form stacks in one ring slot, read by one M = 128
# MMA (a cat of two TMA boxes along rows).
PAIR = 2


def paged_pair_request(
    b: torch.Tensor,
    units: torch.Tensor,
    u0: torch.Tensor,
    page_table: torch.Tensor,
    q8_rows: torch.Tensor,
    lengths: torch.Tensor,
    cache_scales: torch.Tensor,
    signs: torch.Tensor,
    row_scales: torch.Tensor,
    *,
    window: int,
    group: int,
    lanes: int,
    width: int,
    heads: int = 32,
    page: int = 64,
) -> tuple:
    """Request ``b``'s pieces for its ``units`` page pairs from pair ``u0``
    (``paged_run`` with ``unit=PAIR``): ``(the request, *its first two steps'
    physical pages, *their key scales, *its row groups' sign words)``,
    ``paged_pair_step``'s (``window // group`` names of the kernel's for the
    words: a device loop carries named tensors, not tuples).

    - ``q8_rows`` [lanes * heads, head_dim]: FP8 queries whose head weights are
      folded in (``|w_h| q_h`` at one scale a row, ``row_scales`` [lanes], or
      one per ``heads / n`` consecutive heads, ``row_scales`` [lanes, n]): the
      logit is the sum over heads of ``sign(w_h) relu(q8_h . k)`` times the
      head's scale, times the key's; ``signs`` [lanes] int32, bit ``h`` set
      where ``w_h < 0``. The request's row scales are read here, once; its sign
      words ride the steps (``paged_pair_step``), a row group's words a carried
      tensor.
    - ``group`` rows to an MMA (N = ``group * heads``), a divisor of ``window``:
      no dead lanes.
    - ``lanes``: request ``b``'s row ``t`` at lane ``b * lanes + t`` (queries,
      signs, scales), its logits at SGLang's row ``b * window + t``.
    - ``width``: the logits' row in pages. Even: a request's last pair may run
      one page past its last (its logits there, past every row's length, are
      not read), and the steps store unmasked; odd: the pages past the
      request's last are not stored."""
    assert heads == 32 and window % group == 0
    pages = (hl.load(lengths, [b * window + window - 1]) + page - 1) // page
    p0 = u0 * PAIR
    rows = []
    lanes_g = []
    queries = []
    for g in hl.static_range(window // group):
        lane = b * lanes + g * group + hl.arange(group)
        lanes_g.append(lane)
        rows.append(b * window + g * group + hl.arange(group))
        q_at = (b * lanes + g * group) * heads + hl.arange(group * heads)
        queries.append(hl.load(q8_rows, [q_at, slice(None)]))
    # off the pages' chain: the physical pages two steps ahead (past the request's
    # last page: page 0, whose logits are not read), and their scales
    ids = [hl.load(page_table, [b, p0])]
    for k in hl.static_range(1, 2 * PAIR):
        ids.append(hl.load(page_table, [b, p0 + k], extra_mask=p0 + k < pages))
    scales = [
        pair_scales(cache_scales, ids[2 * m], ids[2 * m + 1], page)
        for m in hl.static_range(2)
    ]
    if row_scales.dim() == 1:
        row_sc = [hl.load(row_scales, [lane]) for lane in lanes_g]
    else:
        row_sc = [hl.load(row_scales, [lane, slice(None)]) for lane in lanes_g]
    words = [hl.load(signs, [lane]) for lane in lanes_g]
    held = width % PAIR != 0
    return ((b, p0, pages, rows, lanes_g, queries, row_sc, held), *ids, *scales, *words)


def pair_scales(
    cache_scales: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    page: int = 64,
) -> torch.Tensor:
    """A page pair's key scales [2 * page, 1], the physical pages ``first``
    then ``second`` (one gather: a pair's MMA rows)."""
    key = hl.arange(2 * page)
    at = torch.where(key < page, first, second)
    return hl.load(cache_scales, [at[:, None], (32 * page + key % page)[:, None]])


def paged_pair_step(
    i: torch.Tensor,
    request: tuple,
    page_table: torch.Tensor,
    cache_keys: torch.Tensor,
    cache_scales: torch.Tensor,
    logits: torch.Tensor,
    signs: torch.Tensor,
    *carried: torch.Tensor,
    group: int,
    page: int = 64,
) -> tuple[torch.Tensor, ...]:
    """The request's ``i``-th page pair (``carried``: its pages and the next
    pair's, their key scales, then its row groups' sign words): one M = 128 MMA a
    row group over the pair's stacked keys, then per row DeepGEMM's epilogue, the
    head's sign bit (bit ``h`` of the row's word moved to bit 31) xor'd into its
    ReLU. Returns the next ``carried``: the pages two steps on and their scales,
    and the sign words, loaded here for the next step. (Held in a register
    across the steps, a row's word lets the compiler hoist its 32 shifted copies
    out of the loop, a register each: a word loaded a step ahead keeps them in
    the step, and its load off the step's chain.)"""
    b, p0, pages, rows, lanes_g, queries, row_sc, held = request
    ids, scales, words = (
        carried[: 2 * PAIR],
        carried[2 * PAIR : 2 * PAIR + 2],
        carried[2 * PAIR + 2 :],
    )
    pg = p0 + PAIR * i
    nxt = list(ids[PAIR:])
    for k in hl.static_range(PAIR):
        at = pg + 2 * PAIR + k
        nxt.append(hl.load(page_table, [b, at], extra_mask=at < pages))
    nxt_scales = [scales[1], pair_scales(cache_scales, nxt[PAIR], nxt[PAIR + 1], page)]
    nxt_words = [hl.load(signs, [lane]) for lane in lanes_g]
    keys = [
        hl.load(cache_keys, [ids[k], slice(None, page), slice(None)])
        for k in hl.static_range(PAIR)
    ]
    pair = torch.cat(keys, dim=0)
    # every row group's MMA ahead of the step's first epilogue
    dots = [hl.dot(pair, q.T, out_dtype=torch.float32) for q in queries]
    pos = pg * page + hl.arange(PAIR * page)
    # bit h of a word to bit 31: times 2 ** (31 - h) (a shift by a tensor
    # guards its count's range)
    lift = 1 << (31 - hl.arange(32))
    for g in hl.static_range(len(rows)):
        r = (dots[g] + torch.abs(dots[g])).reshape(PAIR * page, group, 32)
        # (the bits after the group's accumulator read: not held across its wait)
        bit = (words[g][:, None] * lift[None, :]) & -(2**31)
        r = (r.view(torch.int32) ^ bit[None, :, :]).view(torch.float32)
        if row_sc[g].dim() == 1:
            r = r.reshape(PAIR * page, group, 8, 4)
            c = torch.sum(r, dim=2)
            c = torch.sum(c.reshape(PAIR * page, group, 2, 2), dim=2)
            out = torch.sum(c, dim=2) * 0.5 * scales[0] * row_sc[g][None, :]
        else:
            # a scale per n consecutive heads: each run's sum times its scale
            n = row_sc[g].size(1)
            c = torch.sum(r.reshape(PAIR * page, group, n, 32 // n), dim=3)
            out = torch.sum(c * row_sc[g][None, :, :], dim=2) * 0.5 * scales[0]
        if held:
            hl.store(
                logits,
                [rows[g][:, None], pos[None, :]],
                out.T,
                extra_mask=(pos[None, :] + rows[g][:, None] * 0) < pages * page,
            )
        else:
            hl.store(logits, [rows[g][:, None], pos[None, :]], out.T)
    return (*nxt, *nxt_scales, *nxt_words)
