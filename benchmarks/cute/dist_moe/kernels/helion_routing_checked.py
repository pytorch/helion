# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""A bounded single-CTA peer router with a CUDA device assertion after its writes."""

from __future__ import annotations

import helion
import helion.language as hl
import torch

from .helion_routing_peer import _published_ids


STATUS_MESSAGE = "Dist-MoE peer token count mismatch or receive capacity exceeded"


def _string(name: str, value: str) -> str:
    """Declare a NUL-terminated message in CUDA device storage."""
    data = value.encode() + bytes(1)
    return f".global .align 1 .b8 {name}[{len(data)}] = {{{','.join(map(str, data))}}};"


# Inline assembly uses the CUDA SDK's device-assert ABI explicitly. A printf
# and trap is a different CUDA error; CuTe's optional debug assertions can also
# disappear from a release binary.
def _status_asm(prefix: str, message: str) -> str:
    """Build a uniform CUDA device assertion with distinct message storage."""
    return (
        "{ .extern .func __assertfail(.param .b64 x0, .param .b64 x1, "
        ".param .b32 x2, .param .b64 x3, .param .b64 x4); "
        + _string(prefix + "_msg", message)
        + _string(prefix + "_file", "helion_routing_checked.py")
        + _string(prefix + "_func", "checked_peer_pack_routes")
        + " .reg .pred good, leader; .reg .b64 s, f, n; "
        "mov.u32 $0, $1; setp.ne.u32 good, $1, 0; @good bra VALID; "
        "fence.acq_rel.gpu; bar.sync 0; setp.eq.u32 leader, $2, 0; @!leader bra VALID; "
        f"mov.u64 s, {prefix}_msg; cvta.global.u64 s, s; "
        f"mov.u64 f, {prefix}_file; cvta.global.u64 f, f; "
        f"mov.u64 n, {prefix}_func; cvta.global.u64 n, n; "
        "{ .param .b64 p0; .param .b64 p1; .param .b32 p2; .param .b64 p3; .param .b64 p4; "
        "st.param.b64 [p0], s; st.param.b64 [p1], f; st.param.b32 [p2], 1; "
        "st.param.b64 [p3], n; st.param.b64 [p4], 1; "
        "call.uni __assertfail,(p0,p1,p2,p3,p4); } VALID: }"
    )


_STATUS = _status_asm("_dist_peer_status", STATUS_MESSAGE)
_SCRATCH_STATUS = _status_asm(
    "_dist_scratch_status", "OOM: scratch overflow into activation slots"
)


# The scan of the router's lanes spans several warps (512 lanes in sixteen at
# 128 tokens). Every config a search decodes has each warp scan the warp
# totals once (``cute_scan_warp_totals``), so the pin names it: with every
# thread folding them the kernel is another one than any search elects, and
# what a config without the key renders is the compiler's choice.
@helion.kernel(
    backend="cute",
    static_shapes=True,
    config=helion.Config(block_sizes=[], cute_scan_warp_totals=True),
)
def checked_peer_pack_routes(
    bases,
    dispatch,
    combine,
    sizes,
    recv,
    fwd,
    scatter,
    ok,
    rank: hl.constexpr,
    tokens: hl.constexpr,
    topk: hl.constexpr,
    multiple: hl.constexpr,
    dispatch_stride: hl.constexpr,
    scatter_stride: hl.constexpr,
    header_bytes: hl.constexpr,
    limit: hl.constexpr,
    lanes: hl.constexpr,
    prefix_bits: hl.constexpr,
    bwd=None,
    grad_stride: hl.constexpr = 0,
    scratch_end=None,
    scratch_peak=None,
    group_bytes: hl.constexpr = 0,
    edges=None,
    training_offsets=None,
    local_recv=None,
):
    """Give a single CTA all rank totals, its local tables and final status."""
    world, local = bases.size(0), sizes.size(0)
    slots = tokens * topk
    # One full tile: no other CTA can be writing any table when a bad status
    # is reported. Every thread observes the same reduced scalar predicate.
    for tile in hl.tile(lanes, block_size=lanes):
        lane = tile.index
        src = lane // max(1, slots)
        slot = lane % max(1, slots)
        ids, matched = _published_ids(
            bases,
            rank,
            tokens,
            header_bytes,
            src,
            slot,
            slots,
            hl.zeros([tile], dtype=torch.int32) - 1,
        )
        mismatches = world - matched
        rank_index = torch.clamp_max(src, world - 1)
        s64 = slot.to(torch.int64)
        good = mismatches == 0
        local_rows = hl.zeros([], dtype=torch.int32)
        for dest in hl.static_range(world):
            base = hl.zeros([], dtype=torch.int32)
            digit = ids - dest * local
            selected = (digit >= 0) & (digit < local)
            shift = (
                torch.clamp(digit, min=0, max=local - 1).to(torch.int64) * prefix_bits
            )
            packed = selected.to(torch.int64) << shift
            total = torch.sum(packed, dim=0)
            if dest == rank:
                prefixes = torch.cumsum(packed, dim=0)
            else:
                prefixes = torch.zeros_like(packed)
            for e in hl.static_range(local):
                hit = ids == dest * local + e
                actual = ((total >> (e * prefix_bits)) & ((1 << prefix_bits) - 1)).to(
                    torch.int32
                )
                padded = ((actual + multiple - 1) // multiple) * multiple
                if dest == rank:
                    if training_offsets is not None:
                        hl.store(
                            training_offsets,
                            [lane * 0 + e],
                            base.to(torch.int64).expand_as(lane),
                            extra_mask=lane == 0,
                        )
                    hl.store(
                        sizes,
                        [lane * 0 + e],
                        padded.expand_as(lane),
                        extra_mask=lane == 0,
                    )
                    if edges is not None:
                        # Repeated boundaries are essential for an empty expert.
                        if e == 0:
                            hl.store(
                                edges,
                                [lane * 0],
                                torch.zeros_like(lane, dtype=torch.int64),
                                extra_mask=lane == 0,
                            )
                        hl.store(
                            edges,
                            [lane * 0 + e + 1],
                            (base + padded).to(torch.int64).expand_as(lane),
                            extra_mask=lane == 0,
                        )
                    prefix = (
                        (prefixes >> (e * prefix_bits)) & ((1 << prefix_bits) - 1)
                    ).to(torch.int32)
                    row = base + prefix - 1
                    live = hit & (row < limit)
                    hl.store(
                        fwd,
                        [row],
                        dispatch[rank_index] + (s64 // topk) * dispatch_stride,
                        extra_mask=live,
                    )
                    hl.store(
                        scatter,
                        [row],
                        combine[rank_index] + s64 * scatter_stride,
                        extra_mask=live,
                    )
                    if bwd is not None:
                        # Input gradients are dispatched per top-k slot. Input
                        # activations above share one row across the token's slots.
                        hl.store(
                            bwd,
                            [row],
                            dispatch[rank_index] + s64 * grad_stride,
                            extra_mask=live,
                        )
                    hole = base + actual + lane
                    clear = (lane < padded - actual) & (hole < limit)
                    zeros = torch.zeros_like(lane, dtype=torch.int64)
                    hl.store(fwd, [hole], zeros, extra_mask=clear)
                    hl.store(scatter, [hole], zeros, extra_mask=clear)
                    if bwd is not None:
                        hl.store(bwd, [hole], zeros, extra_mask=clear)
                base = base + padded
            hl.store(
                recv, [lane * 0 + dest], base.expand_as(lane), extra_mask=lane == 0
            )
            if dest == rank:
                good = good & (base <= limit)
                if training_offsets is not None:
                    hl.store(
                        training_offsets,
                        [lane * 0 + local],
                        base.to(torch.int64).expand_as(lane),
                        extra_mask=lane == 0,
                    )
                if local_recv is not None:
                    hl.store(
                        local_recv,
                        [lane * 0],
                        base.expand_as(lane),
                        extra_mask=lane == 0,
                    )
                if scratch_peak is not None:
                    local_rows = base
        # Keep the original status word as well; only the deciding lane writes it.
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
        if scratch_peak is not None:
            # Every expert span is a multiple of 128. At this granularity all
            # three native planner allocations are linear and 128-byte aligned.
            free = (
                scratch_end[0] - (local_rows.to(torch.int64) // multiple) * group_bytes
            )
            fits = hl.inline_asm_elementwise(
                _SCRATCH_STATUS,
                "=r,r,r,~{memory}",
                [(free >= 0).to(torch.int32).expand_as(lane), lane.to(torch.int32)],
                dtype=torch.int32,
                is_pure=False,
                pack=1,
            )
            low = torch.minimum(scratch_peak[0], free)
            hl.store(
                scratch_peak,
                [lane * 0],
                low.expand_as(lane),
                extra_mask=(lane == 0) & (fits != 0),
            )
