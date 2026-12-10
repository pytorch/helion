# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""The staged 128-padded routes and their typed owner maps from one CTA.

``helion_routing_chunks`` builds these tables with two grids (a snapshot, then the layout and
the placement in one), which any number of published slots can use.  Up to 1,024 slots fit the
threads of one CTA, which then reads every published ID once, counts and ranks each rank's
experts in one packed word, and writes every table and the status itself: one launch.
"""

from __future__ import annotations

import helion
import helion.language as hl
import torch

from .helion_routing_checked import _STATUS
from .helion_routing_peer import _peer_word, _published_ids

# One CTA holds every published slot, so its scan spans up to 32 warps: each warp scans the
# warp totals once instead of every thread folding all of them.
_ONE_BLOCK = helion.Config(block_sizes=[], cute_scan_warp_totals=True)


@helion.kernel(backend="cute", static_shapes=True, config=_ONE_BLOCK)
def place_block_routes(
    bases,
    dispatch,
    combine,
    sizes,
    recv,
    edges,
    fwd,
    scatter,
    route_codes,
    inverse_owners,
    ok,
    rank: hl.constexpr,
    tokens: hl.constexpr,
    topk: hl.constexpr,
    wire_stride: hl.constexpr,
    output_stride: hl.constexpr,
    header_bytes: hl.constexpr,
    limit: hl.constexpr,
    rows: hl.constexpr,
    lanes: hl.constexpr,
    atom_rows=None,
    peer_rows=None,
    peer_rows_at=None,
    gradients=None,
):
    """Write the stable padded pointer tables, both owner maps and the status of one rank.

    The tables are those of ``snapshot_chunks``, ``layout_chunks`` and ``place_chunks``: rows in
    source-rank, token and slot order inside each local expert, every expert padded to 128 rows
    with null pointers, a route code per owned expert row (``route_codes``, ``rows`` to an
    expert) and the owning row of every published slot (``inverse_owners``), -1 where there is
    none.  The device assertion follows the last write of the routing block.

    ``peer_rows`` (8-byte words: every other rank's ``tokens`` wire rows, in rank order) and
    ``peer_rows_at`` (the address of each of those ranks' rows in it) make the same launch bring
    the peers' rows over, in its other blocks, and the gather table name the copies: a gather
    after it reads no peer, so its wait for the peer overlaps this launch's.

    ``gradients`` is the third table of a training route: the dispatch slot the input gradient
    of each row returns to (its source rank's ``(token, route)`` slot at ``output_stride``),
    null in the padding like the other two.
    """
    world, local = bases.size(0), sizes.size(0)
    slots = tokens * topk
    words = 0
    if peer_rows is not None:
        words = peer_rows.numel()
    # Only the first block routes: no other thread is writing a route table when it reports a
    # bad status, and every thread of it observes the same predicate.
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
            # A rank's experts are counted and ranked together: one count per expert, wide enough
            # for every lane, in a 64-bit word.  Invalid IDs, including -1 and IDs above the last
            # expert, belong to no rank.
            bits = lanes.bit_length()
            digit = ids - rank * local
            mine = (digit >= 0) & (digit < local)
            shift = torch.clamp(digit, min=0, max=local - 1).to(torch.int64) * bits
            packed = mine.to(torch.int64) << shift
            totals = torch.sum(packed, dim=0)
            ranks = torch.cumsum(packed, dim=0)
            good = valid == world
            base = hl.zeros([], dtype=torch.int32)
            # What a lane needs of its own expert, and of the expert whose padding it clears.
            row = hl.zeros([tile], dtype=torch.int32) - 1
            start = hl.zeros([tile], dtype=torch.int32)
            hole = hl.zeros([tile], dtype=torch.int32) - 1
            physical = hl.zeros([tile], dtype=torch.int32) - 1
            hl.store(
                edges,
                [lane * 0],
                base.to(torch.int64).expand_as(lane),
                extra_mask=lane == 0,
            )
            for expert in hl.static_range(local):
                n = ((totals >> (expert * bits)) & ((1 << bits) - 1)).to(torch.int32)
                padded = ((n + 127) // 128) * 128
                good = good & (n <= rows)
                order = ((ranks >> (expert * bits)) & ((1 << bits) - 1)).to(torch.int32)
                here = digit == expert
                row = torch.where(here, order - 1, row)
                start = torch.where(here, base, start)
                # Lanes 128 * expert onwards clear this expert's padding: fewer than 128 rows.
                pad = lane - 128 * expert
                hole = torch.where(
                    (pad >= 0) & (pad < padded - n), base + n + pad, hole
                )
                if atom_rows is not None:
                    # Each padded expert starts and ends on a 128-row boundary; lane ``a``
                    # describes the physical first row of atom ``a``.
                    compact = lane * 128
                    inside = (compact >= base) & (compact < base + padded)
                    physical = torch.where(
                        inside, expert * rows + compact - base, physical
                    )
                hl.store(
                    sizes,
                    [lane * 0 + expert],
                    padded.expand_as(lane),
                    extra_mask=lane == 0,
                )
                base = base + padded
                hl.store(
                    edges,
                    [lane * 0 + expert + 1],
                    base.to(torch.int64).expand_as(lane),
                    extra_mask=lane == 0,
                )
            hl.store(
                recv, [lane * 0 + rank], base.expand_as(lane), extra_mask=lane == 0
            )
            good = good & (base <= limit)
            for other in hl.static_range(world):
                if other != rank:
                    theirs = ids - other * local
                    counted = (theirs >= 0) & (theirs < local)
                    place = (
                        torch.clamp(theirs, min=0, max=local - 1).to(torch.int64) * bits
                    )
                    received = torch.sum(counted.to(torch.int64) << place, dim=0)
                    arriving = hl.zeros([], dtype=torch.int32)
                    for expert in hl.static_range(local):
                        n = ((received >> (expert * bits)) & ((1 << bits) - 1)).to(
                            torch.int32
                        )
                        arriving = arriving + ((n + 127) // 128) * 128
                    hl.store(
                        recv,
                        [lane * 0 + other],
                        arriving.expand_as(lane),
                        extra_mask=lane == 0,
                    )
            # A lane holds at most one of this rank's rows, so each table takes one store of them.
            dest = start + row
            live = (row >= 0) & (dest < limit)
            safe_source = torch.clamp_max(source, world - 1)
            s64 = slot.to(torch.int64)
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
            hl.store(fwd, [dest], rows_at + s64 // topk * wire_stride, extra_mask=live)
            hl.store(
                scatter,
                [dest],
                combine[safe_source] + s64 * output_stride,
                extra_mask=live,
            )
            if gradients is not None:
                hl.store(
                    gradients,
                    [dest],
                    dispatch[safe_source] + s64 * output_stride,
                    extra_mask=live,
                )
            owned = live & (row < rows)
            own = torch.clamp(digit, min=0, max=local - 1)
            hl.store(
                route_codes, [own * rows + row], lane.to(torch.int32), extra_mask=owned
            )
            hl.store(
                inverse_owners,
                [lane],
                torch.where(owned, own * rows + row, -1),
                extra_mask=lane < world * slots,
            )
            # The padding of every expert is null, and an expert row no route owns says so.
            clear = (hole >= 0) & (hole < limit)
            null = torch.zeros_like(lane, dtype=torch.int64)
            hl.store(fwd, [hole], null, extra_mask=clear)
            hl.store(scatter, [hole], null, extra_mask=clear)
            if gradients is not None:
                hl.store(gradients, [hole], null, extra_mask=clear)
            for step in hl.static_range((local * rows + lanes - 1) // lanes):
                cell = lane + step * lanes
                of = cell // rows
                taken = hl.zeros([tile], dtype=torch.int32)
                before = hl.zeros([], dtype=torch.int32)
                for expert in hl.static_range(local):
                    n = ((totals >> (expert * bits)) & ((1 << bits) - 1)).to(
                        torch.int32
                    )
                    # The rows a route owns: inside the slab and the pointer capacity.
                    kept = torch.clamp(
                        torch.minimum(torch.clamp(n, max=rows), limit - before), min=0
                    )
                    taken = torch.where(of == expert, kept, taken)
                    before = before + ((n + 127) // 128) * 128
                free = (cell < local * rows) & (cell % rows >= taken)
                hl.store(
                    route_codes, [cell], torch.full_like(cell, -1), extra_mask=free
                )
            if atom_rows is not None:
                hl.store(
                    atom_rows,
                    [lane],
                    torch.where(good, physical, -1),
                    extra_mask=lane < atom_rows.numel(),
                )
            hl.store(ok, [lane * 0], good.expand_as(lane), extra_mask=lane == 0)
            status = hl.inline_asm_elementwise(
                _STATUS,
                "=r,r,r,~{memory}",
                [good.to(torch.int32).expand_as(lane), lane.to(torch.int32)],
                dtype=torch.int32,
                is_pure=False,
                pack=1,
            )
            hl.store(ok, [lane * 0], status != 0, extra_mask=lane == 0)
