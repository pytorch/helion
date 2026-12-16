# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Stable multi-CTA routing for bounded staged inference.

A route is two launches: ``snapshot_chunks`` acquires every rank's published
IDs and counts each chunk of 128 slots, and ``place_chunks_with_layout`` lays
the chunks out and places their rows. ``layout_chunks`` is the layout alone,
for a route that schedules its layout itself.
"""

from __future__ import annotations

import helion
import helion.language as hl
import torch

from .helion_routing_checked import _STATUS
from .helion_routing_checked import STATUS_MESSAGE
from .helion_routing_peer import _peer_header, _peer_id


_CONFIG = helion.Config(block_sizes=[])
# A slot a thread: the four warps of a chunk's CTA rank its slots in one scan and exchange
# their totals once (``cute_scan_warp_totals``) instead of every thread folding them.
_LANES = helion.Config(block_sizes=[], cute_scan_warp_totals=True)


@helion.kernel(backend="cute", static_shapes=True, config=_CONFIG)
def snapshot_chunks(
    bases,
    tokens: hl.constexpr,
    topk: hl.constexpr,
    experts: hl.constexpr,
    header_bytes: hl.constexpr,
    placement=None,
):
    """Acquire each header and count this chunk, never from an invalid peer's IDs."""
    world = hl.specialize(bases.numel())
    slots = tokens * topk
    chunks = (slots + 127) // 128
    ids = torch.empty((world, slots), dtype=torch.int16, device=bases.device)
    counts = torch.empty(
        (world * chunks, experts), dtype=torch.int32, device=bases.device
    )
    valid = torch.empty(world, dtype=torch.bool, device=bases.device)
    # One CTA a chunk. A grid of exactly 128 chunks would share its extent with
    # the 128 lanes of a chunk, which the compiler then takes for the grid's
    # axis: such a route counts its chunks rank by rank instead.
    outer = world if world * chunks == 128 else 1
    for major, minor in hl.grid([outer, world * chunks // outer]):
        c = major * (world * chunks // outer) + minor
        src = c // chunks
        base = bases[src]
        lane = (c % chunks) * 128 + hl.arange(128)
        # The IDs are loaded beside the header rather than behind it (the
        # publication barrier fenced both, so the two cross the link
        # together) and kept only under a matching header.
        read = _peer_id(base + header_bytes + lane.to(torch.int64) * 2, lane < slots)
        matches = _peer_header(base) == tokens
        v = torch.where(matches, read, -1)
        hl.store(ids, [src, lane], v.to(torch.int16), extra_mask=lane < slots)
        if c % chunks == 0:
            valid[src] = matches
        if placement is not None:
            # Reset the complete map, including the unused expert-slab suffix,
            # before the separate placement grid writes its live mappings.
            stride = world * chunks * 128
            for j in hl.static_range((placement.numel() + stride - 1) // stride):
                idx = c * 128 + hl.arange(128) + j * stride
                hl.store(
                    placement,
                    [idx],
                    torch.full_like(idx, -1),
                    extra_mask=idx < placement.numel(),
                )
        # Three base-256 counts fit in a signed word; no digit exceeds 128.
        for g in hl.static_range((experts + 2) // 3):
            digit = v - 3 * g
            shift = torch.clamp(digit, min=0, max=2) * 8
            packed = torch.where((digit >= 0) & (digit < 3), 1 << shift, 0)
            total = torch.sum(packed, dim=0)
            for j in hl.static_range(3):
                if 3 * g + j < experts:
                    counts[c, 3 * g + j] = (total >> (j * 8)) & 255
    return ids, counts, valid


@helion.kernel(backend="cute", static_shapes=True, config=_CONFIG)
def layout_chunks(
    counts,
    valid,
    rank: hl.constexpr,
    limit: hl.constexpr,
    rows: hl.constexpr = 0,
    atom_rows=None,
    assert_status: hl.constexpr = False,
):
    """Publish stable local chunk prefixes and the padded boundaries used by experts."""
    world = hl.specialize(valid.numel())
    local = hl.specialize(counts.size(1) // world)
    prior = torch.empty(
        (counts.size(0), local), dtype=torch.int32, device=counts.device
    )
    sizes = torch.empty(local, dtype=torch.int32, device=counts.device)
    edges = torch.empty(local + 1, dtype=torch.int64, device=counts.device)
    recv = torch.empty(world, dtype=torch.int32, device=counts.device)
    ok = torch.empty(1, dtype=torch.bool, device=counts.device)
    # A CTA walks a line of a sum or a prefix serially and its lines side by
    # side. Up to 32 chunks (``LAYOUT_SPAN``) are one line; more are taken in
    # spans of 32: sums and prefixes inside each span, then across the spans.
    chunks = hl.specialize(counts.size(0))
    span = min(chunks, 32)
    spans = (chunks + span - 1) // span
    for dst in hl.grid(world):
        e = hl.arange(local)
        if spans == 1:
            v = counts[:, dst * local + e]
            n = torch.sum(v, dim=0)
        else:
            chunk = hl.arange(spans)[:, None] * span + hl.arange(span)[None, :]
            live = (chunk < chunks)[:, :, None]
            v = hl.load(
                counts,
                [chunk[:, :, None], (dst * local + e)[None, None, :]],
                extra_mask=live,
            )
            part = torch.sum(v, dim=1)
            n = torch.sum(part, dim=0)
        padded = ((n + 127) // 128) * 128
        total = torch.sum(padded, dim=0)
        recv[dst] = total
        if dst == rank:
            if spans == 1:
                prior[:, :] = torch.cumsum(v, dim=0) - v
            else:
                before = torch.cumsum(part, dim=0) - part
                within = torch.cumsum(v, dim=1) - v
                hl.store(
                    prior,
                    [chunk[:, :, None], e[None, None, :]],
                    before[:, None, :] + within,
                    extra_mask=live,
                )
            sizes[:] = padded
            edges[0] = 0
            edges[e + 1] = torch.cumsum(padded, dim=0).to(torch.int64)
            if spans == 1:
                good = torch.all(valid[:]) & (total <= limit)
            else:
                # The spans took the thread axis a reduction of the header
                # flags would use.
                good = total <= limit
                for src in hl.static_range(world):
                    good = good & valid[src]
            if rows > 0:
                good = good & (torch.max(n) <= rows)
            ok[0] = good
            if atom_rows is not None:
                # Each padded expert starts and ends on a 128-row boundary.
                # One entry describes the physical first row for an entire atom.
                ends = torch.cumsum(padded, dim=0)
                starts = ends - padded
                if spans == 1:
                    for j in hl.static_range((atom_rows.numel() + 31) // 32):
                        atom = j * 32 + hl.arange(32)
                        compact = atom[:, None] * 128
                        inside = (compact >= starts[None, :]) & (
                            compact < ends[None, :]
                        )
                        physical = e[None, :] * rows + compact - starts[None, :]
                        base = torch.amax(torch.where(inside, physical, -1), dim=1)
                        hl.store(
                            atom_rows,
                            [atom],
                            torch.where(good, base, -1),
                            extra_mask=atom < atom_rows.numel(),
                        )
                else:
                    # The atoms ride the plane of the chunks: one pass a plane.
                    plane = spans * span
                    for j in hl.static_range((atom_rows.numel() + plane - 1) // plane):
                        atom = j * plane + chunk
                        compact = atom[:, :, None] * 128
                        inside = (compact >= starts[None, None, :]) & (
                            compact < ends[None, None, :]
                        )
                        physical = (
                            e[None, None, :] * rows + compact - starts[None, None, :]
                        )
                        base = torch.amax(torch.where(inside, physical, -1), dim=2)
                        hl.store(
                            atom_rows,
                            [atom],
                            torch.where(good, base, -1),
                            extra_mask=atom < atom_rows.numel(),
                        )
            if assert_status:
                # The CTA that computes the status raises it, so no device
                # assertion has to follow this launch.
                torch._assert_async(good, STATUS_MESSAGE)
    return prior, sizes, edges, recv, ok


@helion.kernel(backend="cute", static_shapes=True, config=_LANES)
def place_chunks_with_layout(
    ids,
    counts,
    valid,
    dispatch,
    combine,
    fwd,
    scatter,
    rank: hl.constexpr,
    topk: hl.constexpr,
    wire_stride: hl.constexpr,
    output_stride: hl.constexpr,
    limit: hl.constexpr,
    rows: hl.constexpr = 0,
    route_codes=None,
    inverse_owners=None,
    atom_rows=None,
):
    """Lay the chunks out and place their rows in one launch, a CTA a chunk.

    The tables are those of ``layout_chunks`` followed by ``place_chunks``. No
    CTA waits for another: each sums the snapshot's counts of the chunks in
    front of its own (the prefix of its rows) and of all chunks (the padded
    boundaries of the experts), a count a thread, then ranks its 128 slots in
    one packed scan per group of up to eight local experts. The first chunk's CTA also
    writes the sizes, the boundaries, the receive counts and the status, and
    raises a bad status itself (a header mismatch, the receive capacity or an
    expert slab exceeded), so no device assertion has to follow this launch;
    the last one clears the padding of every expert. A CTA maps the 128 atoms
    that start at its own chunk index: ``atom_rows`` holds at most 128 atoms
    a chunk, which the atoms of a rank's expert slabs never exceed while the
    rank has at most 128 experts.

    ``route_codes`` (``rows`` to a local expert) and ``inverse_owners`` (a
    rank's slots after another's) are flat, as two index vectors of one store
    would address their product.
    """
    world, slots = ids.shape
    chunks = (slots + 127) // 128
    total = world * chunks
    local = hl.specialize(counts.size(1) // world)
    sizes = torch.empty(local, dtype=torch.int32, device=ids.device)
    edges = torch.empty(local + 1, dtype=torch.int64, device=ids.device)
    recv = torch.empty(world, dtype=torch.int32, device=ids.device)
    ok = torch.empty(1, dtype=torch.bool, device=ids.device)
    # The counts of several experts ride one 64-bit sum: a digit holds every slot.
    bits = hl.specialize(world * slots).bit_length()
    per = 64 // bits
    strides = (total + 127) // 128
    for c, tile in hl.tile([total, 128], block_size=[1, 128]):
        lane = tile.index
        src = c.begin // chunks
        slot = c.begin % chunks * 128 + lane
        seen = hl.load(ids, [src, slot], extra_mask=slot < slots)
        digit = seen.to(torch.int32) - rank * local
        mine = (slot < slots) & (digit >= 0) & (digit < local)
        own = torch.clamp(digit, min=0, max=local - 1)
        # No expert has more than 128 rows in a chunk: eight bits a rank.
        if local <= 8:
            shift = own.to(torch.int64) * 8
            ranked = torch.cumsum(mine.to(torch.int64) << shift, dim=0)
            order = ((ranked >> shift) & 255).to(torch.int32)
        else:
            # A chunk has 128 slots. Eight byte-sized counts fit in one
            # rank scan; each slot takes its position from its expert's scan.
            shift = (own % 8).to(torch.int64) * 8
            order = hl.zeros([tile], dtype=torch.int32)
            for word in hl.static_range((local + 7) // 8):
                member = mine & (own // 8 == word)
                ranked = torch.cumsum(member.to(torch.int64) << shift, dim=0)
                order = torch.where(
                    member, ((ranked >> shift) & 255).to(torch.int32), order
                )
        start = hl.zeros([tile], dtype=torch.int32)
        prefix = hl.zeros([tile], dtype=torch.int32)
        physical = hl.zeros([tile], dtype=torch.int32) - 1
        atom = c.begin * 128 + lane
        base = hl.zeros([], dtype=torch.int32)
        most = hl.zeros([], dtype=torch.int32)
        for group in hl.static_range((local + per - 1) // per):
            every = hl.zeros([tile], dtype=torch.int64)
            early = hl.zeros([tile], dtype=torch.int64)
            for stride in hl.static_range(strides):
                chunk = lane + 128 * stride
                for d in hl.static_range(min(per, local)):
                    if group * per + d < local:
                        count = hl.load(
                            counts,
                            [chunk, rank * local + group * per + d],
                            extra_mask=chunk < total,
                        )
                        word = count.to(torch.int64) << (d * bits)
                        every = every + word
                        early = early + torch.where(chunk < c.begin, word, 0)
            arrived = torch.sum(every, dim=0)
            ahead = torch.sum(early, dim=0)
            for d in hl.static_range(min(per, local)):
                if group * per + d < local:
                    expert = group * per + d
                    n = ((arrived >> (d * bits)) & ((1 << bits) - 1)).to(torch.int32)
                    padded = ((n + 127) // 128) * 128
                    here = own == expert
                    start = torch.where(here, base, start)
                    prefix = torch.where(
                        here,
                        ((ahead >> (d * bits)) & ((1 << bits) - 1)).to(torch.int32),
                        prefix,
                    )
                    most = torch.maximum(most, n)
                    if atom_rows is not None:
                        # Each padded expert starts and ends on a 128-row boundary:
                        # one entry is the physical first row of an entire atom.
                        compact = atom * 128
                        inside = (compact >= base) & (compact < base + padded)
                        physical = torch.where(
                            inside, expert * rows + compact - base, physical
                        )
                    if c.begin == 0:
                        hl.store(
                            sizes,
                            [lane * 0 + expert],
                            padded.expand_as(lane),
                            extra_mask=lane == 0,
                        )
                        hl.store(
                            edges,
                            [lane * 0 + expert + 1],
                            (base + padded).to(torch.int64).expand_as(lane),
                            extra_mask=lane == 0,
                        )
                    if c.begin == total - 1:
                        # The padding of an expert is fewer than 128 rows.
                        hole = base + n + lane
                        clear = (lane < padded - n) & (hole < limit)
                        zero = torch.zeros_like(hole, dtype=torch.int64)
                        hl.store(fwd, [hole], zero, extra_mask=clear)
                        hl.store(scatter, [hole], zero, extra_mask=clear)
                    base = base + padded
        good = base <= limit
        for peer in hl.static_range(world):
            good = good & valid[peer]
        if rows > 0:
            good = good & (most <= rows)
        dest = start + prefix + order - 1
        live = mine & (dest < limit)
        s64 = slot.to(torch.int64)
        hl.store(
            fwd, [dest], dispatch[src] + s64 // topk * wire_stride, extra_mask=live
        )
        hl.store(scatter, [dest], combine[src] + s64 * output_stride, extra_mask=live)
        if route_codes is not None:
            row = prefix + order - 1
            take = live & (row < rows)
            hl.store(
                route_codes,
                [own * rows + row],
                (src * slots + slot).to(torch.int32),
                extra_mask=take,
            )
            hl.store(
                inverse_owners,
                [src * slots + slot],
                (own * rows + row).to(torch.int32),
                extra_mask=take,
            )
        if atom_rows is not None:
            hl.store(
                atom_rows,
                [atom],
                torch.where(good, physical, -1),
                extra_mask=atom < atom_rows.numel(),
            )
        if c.begin == 0:
            hl.store(
                edges,
                [lane * 0],
                torch.zeros_like(lane, dtype=torch.int64),
                extra_mask=lane == 0,
            )
            hl.store(
                recv, [lane * 0 + rank], base.expand_as(lane), extra_mask=lane == 0
            )
            for other in hl.static_range(world):
                if other != rank:
                    arriving = hl.zeros([], dtype=torch.int32)
                    for group in hl.static_range((local + per - 1) // per):
                        theirs = hl.zeros([tile], dtype=torch.int64)
                        for stride in hl.static_range(strides):
                            chunk = lane + 128 * stride
                            for d in hl.static_range(min(per, local)):
                                if group * per + d < local:
                                    count = hl.load(
                                        counts,
                                        [chunk, other * local + group * per + d],
                                        extra_mask=chunk < total,
                                    )
                                    theirs = theirs + (count.to(torch.int64) << (d * bits))
                        sent = torch.sum(theirs, dim=0)
                        for d in hl.static_range(min(per, local)):
                            if group * per + d < local:
                                n = ((sent >> (d * bits)) & ((1 << bits) - 1)).to(
                                    torch.int32
                                )
                                arriving = arriving + ((n + 127) // 128) * 128
                    hl.store(
                        recv,
                        [lane * 0 + other],
                        arriving.expand_as(lane),
                        extra_mask=lane == 0,
                    )
            hl.store(ok, [lane * 0], good.expand_as(lane), extra_mask=lane == 0)
            # Every thread of this CTA observes the same predicate. The status
            # is the device-assert program rather than ``torch._assert_async``:
            # a root with an assertion node goes to the compiler's fragment
            # owner, which walks every scan and sum serially on one thread.
            status = hl.inline_asm_elementwise(
                _STATUS,
                "=r,r,r,~{memory}",
                [good.to(torch.int32).expand_as(lane), lane.to(torch.int32)],
                dtype=torch.int32,
                is_pure=False,
                pack=1,
            )
            hl.store(ok, [lane * 0], status != 0, extra_mask=lane == 0)
    return sizes, edges, recv, ok
