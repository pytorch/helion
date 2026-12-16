# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Construct expert-major peer pointer tables from the published routing IDs."""

from __future__ import annotations

import helion
import helion.language as hl
import torch

from .helion_routing_peer import _peer_header


_CONFIG = helion.Config(block_sizes=[])
# A scan over the chunks of a long call spans several warps (384 chunks in
# twelve at 12,288 tokens). Every config a search decodes has each warp scan
# the warp totals once (``cute_scan_warp_totals``), so the pin names it: with
# every thread folding them the kernel is another one than any search elects,
# and what a config without the key renders is the compiler's choice.
_SCAN = helion.Config(block_sizes=[], cute_scan_warp_totals=True)
CHECKED_LAYOUT_MESSAGE = (
    "Dist-MoE peer token count mismatch or receive capacity exceeded"
)


@helion.kernel(backend="cute", static_shapes=True, config=_CONFIG)
def snapshot_checked(
    ids_template,
    header_template,
    bases,
    tokens: hl.constexpr,
    header_bytes: hl.constexpr,
):
    """Snapshot guarded peer IDs and validate every published header in one launch.

    As in ``snapshot``, the IDs are loaded beside the header and kept only
    under a matching one.
    """
    ranks, slots = hl.specialize(bases.size(0)), hl.specialize(ids_template.numel())
    ids = torch.empty((ranks, slots), dtype=ids_template.dtype, device=bases.device)
    ok = torch.empty(1, dtype=torch.bool, device=bases.device)
    for r, s in hl.tile([ranks, max(1, slots)], block_size=[1, 128]):
        addr = bases[r.begin]
        header = hl.stacktensor_like(header_template, addr.to(torch.uint64))
        if slots > 0:
            peer = hl.stacktensor_like(
                ids_template, (addr + header_bytes).to(torch.uint64)
            )
            read = hl.load(peer, [s])
        match = header[0] == tokens
        if slots > 0:
            ids[r.begin, s] = torch.where(match, read, 0)
        if (r.begin == 0) & (s.begin == 0):
            # The publication barrier keeps the headers stable. Only the first tile
            # checks the other peers and its first lane publishes the scalar.
            all_match = match
            for src in hl.static_range(ranks):
                if src != 0:
                    all_match = all_match & (_peer_header(bases[src]) == tokens)
            hl.store(
                ok, [s.index * 0], all_match.expand_as(s.index), extra_mask=s.index == 0
            )
    return ids, ok


@helion.kernel(backend="cute", static_shapes=True, config=_CONFIG)
def histogram(ids, experts: hl.constexpr):
    """Count each expert in each 128-slot chunk, including the last partial chunk."""
    ranks, slots = ids.shape
    per_rank = (slots + 127) // 128
    counts = torch.empty(
        (ranks * per_rank, experts), dtype=torch.int32, device=ids.device
    )
    for chunk, expert in hl.tile([ranks * per_rank, experts], block_size=[1, 16]):
        r = chunk.begin // per_rank
        slot = (chunk.begin % per_rank) * 128 + hl.arange(128)
        seen = ids[r, torch.clamp_max(slot, slots - 1)]
        hits = (seen[None, :] == expert.index[:, None]) & (slot < slots)[None, :]
        counts[chunk.begin, expert] = torch.sum(hits.to(torch.int32), dim=1)
    return counts


@helion.kernel(backend="cute", static_shapes=True, config=_SCAN)
def prefix_counts(counts):
    """Assign each source chunk its stable offset within each global expert."""
    chunks, experts = counts.shape
    prior = torch.empty_like(counts)
    totals = torch.empty(experts, dtype=counts.dtype, device=counts.device)
    for e in hl.grid(experts):
        v = counts[:, e]
        prior[:, e] = torch.cumsum(v, dim=0) - v
        totals[e] = torch.sum(v, dim=0)
    return prior, totals


@helion.kernel(backend="cute", static_shapes=True, config=_CONFIG)
def rank_layout_bf16_checked(
    totals,
    offsets,
    header_ok,
    ranks: hl.constexpr,
    rank: hl.constexpr,
    limit: hl.constexpr,
):
    """Assign unpadded BF16 rows and grouped boundaries, and fail the run on a bad header or capacity.

    The device assertion replaces the two host assertions of the staged route: it sees the
    snapshot's collective header predicate and this rank's total, and it runs before the
    compaction that derives peer addresses from the layout.
    """
    local = hl.specialize(totals.numel() // ranks)
    sizes = torch.empty(local, dtype=torch.int32, device=totals.device)
    before = torch.empty_like(sizes)
    recv = torch.empty(ranks, dtype=torch.int32, device=totals.device)
    for r in hl.grid(ranks):
        cnt = totals[r * local + hl.arange(local)]
        total = torch.sum(cnt, dim=0)
        recv[r] = total
        if r == rank:
            sizes[:] = cnt
            end = torch.cumsum(cnt, dim=0)
            before[:] = end - cnt
            offsets[0] = 0
            offsets[hl.arange(local) + 1] = end.to(torch.int64)
            torch._assert_async(header_ok[0] & (total <= limit), CHECKED_LAYOUT_MESSAGE)
    return sizes, before, recv


@helion.kernel(backend="cute", static_shapes=True, config=_CONFIG)
def compact(
    ids,
    prior,
    before,
    dispatch,
    combine,
    fwd,
    scatter,
    bwd,
    rank: hl.constexpr,
    topk: hl.constexpr,
    dispatch_stride: hl.constexpr,
    grad_stride: hl.constexpr,
    scatter_stride: hl.constexpr,
    row_codes=None,
    inverse_owners=None,
):
    """Write disjoint stable row records without touching per-expert padding."""
    ranks, slots = ids.shape
    local = before.numel()
    per_rank = (slots + 127) // 128
    for c, e in hl.tile([ranks * per_rank, local], block_size=[1, 1]):
        src = c.begin // per_rank
        # A CTA walks a line of a sum or a prefix serially and its lines side
        # by side: the chunk's 128 slots are ranked in spans of 16, then the
        # spans.
        lane = hl.arange(8)[:, None] * 16 + hl.arange(16)[None, :]
        slot = (c.begin % per_rank) * 128 + lane
        global_e = rank * local + e.begin
        hits = (slot < slots) & (ids[src, torch.clamp_max(slot, slots - 1)] == global_e)
        mine = hits.to(torch.int32)
        part = torch.sum(mine, dim=1)
        ranked = (torch.cumsum(part, dim=0) - part)[:, None] + torch.cumsum(mine, dim=1)
        dest = before[e.begin] + prior[c.begin, global_e] + ranked - 1
        s = slot.to(torch.int64)
        hl.store(
            fwd, [dest], dispatch[src] + (s // topk) * dispatch_stride, extra_mask=hits
        )
        hl.store(scatter, [dest], combine[src] + s * scatter_stride, extra_mask=hits)
        if row_codes is not None:
            row = dest - before[e.begin]
            live_row = hits & (row >= 0) & (row < row_codes.size(1))
            hl.store(
                row_codes,
                [e.begin, row],
                (src * slots + slot).to(torch.int32),
                extra_mask=live_row,
            )
            hl.store(
                inverse_owners,
                [src, slot],
                (e.begin * row_codes.size(1) + row).to(torch.int32),
                extra_mask=live_row,
            )
        if bwd is not None:
            hl.store(bwd, [dest], dispatch[src] + s * grad_stride, extra_mask=hits)
