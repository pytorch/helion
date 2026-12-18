# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Construct unpadded BF16 decode routes and grouped-projection boundaries in one CTA."""

from __future__ import annotations

import helion
import helion.language as hl
import torch

from .helion_routing_checked import _STATUS
from .helion_routing_peer import _peer_word, _published_ids


# One CTA holds every published slot, so its scans span up to 32 warps: each warp scans the
# warp totals once instead of every thread folding all of them.
_ONE_BLOCK = helion.Config(block_sizes=[], cute_scan_warp_totals=True)


@helion.kernel(backend="cute", static_shapes=True, config=_ONE_BLOCK)
def bf16_peer_offsets_checked(
    bases,
    dispatch,
    combine,
    sizes,
    recv,
    gather,
    scatter,
    offsets,
    ok,
    rank: hl.constexpr,
    tokens: hl.constexpr,
    topk: hl.constexpr,
    stride: hl.constexpr,
    header_bytes: hl.constexpr,
    limit: hl.constexpr,
    lanes: hl.constexpr,
    peer_rows=None,
    peer_rows_at=None,
):
    """``bf16_peer_offsets`` that fails the run itself on a bad header or an exceeded capacity.

    Count and scan groups of experts in the same word. The last group can
    have fewer experts. The device assertion follows the route-table writes.
    """
    world, local = bases.size(0), sizes.size(0)
    # With ``peer_rows`` the launch has more blocks than the one that routes: each of their
    # lanes brings one 8-byte word of another rank's dispatch rows into ``peer_rows`` while
    # the first block reads the published IDs, so both wait for their peer at the same time.
    words = 0
    if peer_rows is not None:
        words = peer_rows.numel()
    for tile in hl.tile(lanes + words, block_size=lanes):
        lane = tile.index
        if tile.begin != 0:
            if peer_rows is not None:
                unit = lane - lanes
                each = words // (world - 1)
                which = unit // each
                owner = torch.clamp_max(
                    which + (which >= rank).to(torch.int32), world - 1
                )
                fetched = _peer_word(
                    dispatch[owner] + (unit % each).to(torch.int64) * 8, unit < words
                )
                hl.store(peer_rows, [unit], fetched, extra_mask=unit < words)
        else:
            slots = tokens * topk
            source = lane // slots
            slot = lane % slots
            ids, valid = _published_ids(
                bases,
                rank,
                tokens,
                header_bytes,
                source,
                slot,
                slots,
                hl.zeros([tile], dtype=torch.int32) - 1,
            )
            # The experts of a rank are counted and ranked together: one count per expert, wide
            # enough for every lane, `per` of them in a 64-bit word.  One sum and, for this rank,
            # one scan per word replace one of each per expert.
            bits = lanes.bit_length()
            per = 63 // bits
            base = hl.zeros([], dtype=torch.int32)
            pos = hl.zeros([tile], dtype=torch.int32) - 1
            hl.store(
                offsets,
                [lane * 0],
                base.to(torch.int64).expand_as(lane),
                extra_mask=lane == 0,
            )
            for other in hl.static_range(world):
                received = hl.zeros([], dtype=torch.int32)
                for word in hl.static_range((local + per - 1) // per):
                    # Invalid IDs, including -1 and IDs above the last expert, belong to no word.
                    digit = ids - (other * local + word * per)
                    width = min(per, local - word * per)
                    counted = (digit >= 0) & (digit < width)
                    shift = (
                        torch.clamp(digit, min=0, max=width - 1).to(torch.int64) * bits
                    )
                    packed = counted.to(torch.int64) << shift
                    totals = torch.sum(packed, dim=0)
                    if other == rank:
                        ranks = torch.cumsum(packed, dim=0)
                    # The unroll count is the same for every packed word.
                    for field in hl.static_range(min(per, local)):
                        if word * per + field < local:
                            n = ((totals >> (field * bits)) & ((1 << bits) - 1)).to(
                                torch.int32
                            )
                            received = received + n
                            if other == rank:
                                expert = word * per + field
                                order = ((ranks >> (field * bits)) & ((1 << bits) - 1)).to(
                                    torch.int32
                                )
                                pos = torch.where(digit == field, base + order - 1, pos)
                                hl.store(
                                    sizes,
                                    [lane * 0 + expert],
                                    n.expand_as(lane),
                                    extra_mask=lane == 0,
                                )
                                base = base + n
                                hl.store(
                                    offsets,
                                    [lane * 0 + expert + 1],
                                    base.to(torch.int64).expand_as(lane),
                                    extra_mask=lane == 0,
                                )
                hl.store(
                    recv,
                    [lane * 0 + other],
                    received.expand_as(lane),
                    extra_mask=lane == 0,
                )
            # A lane holds at most one of this rank's rows, so each table takes one store.
            safe_source = torch.clamp_max(source, world - 1)
            rows_at = dispatch[safe_source]
            if peer_rows is not None:
                # ``peer_rows_at`` holds the address of each other rank's rows in ``peer_rows``.
                other_slot = torch.clamp(
                    safe_source - (safe_source > rank).to(torch.int32),
                    min=0,
                    max=world - 2,
                )
                rows_at = torch.where(
                    safe_source == rank, rows_at, peer_rows_at[other_slot]
                )
            rowaddr = rows_at + (slot.to(torch.int64) // topk) * stride
            slotaddr = combine[safe_source] + slot.to(torch.int64) * stride
            write = (pos >= 0) & (pos < limit)
            hl.store(gather, [pos], rowaddr, extra_mask=write)
            hl.store(scatter, [pos], slotaddr, extra_mask=write)
            good = (valid == world) & (base <= limit)
            hl.store(ok, [lane * 0], good.expand_as(lane), extra_mask=lane == 0)
            # Only this block writes the route tables, so none is being written when a bad
            # status is reported, and every thread of it observes the same predicate.
            status = hl.inline_asm_elementwise(
                _STATUS,
                "=r,r,r,~{memory}",
                [good.to(torch.int32).expand_as(lane), lane.to(torch.int32)],
                dtype=torch.int32,
                is_pure=False,
                pack=1,
            )
            hl.store(ok, [lane * 0], status != 0, extra_mask=lane == 0)
