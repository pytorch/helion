# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Ordinary batched E2M1 W13 with a G8 SwiGLU epilogue, and typed peer W2."""

from __future__ import annotations


import helion
import helion.language as hl
import torch

from .helion_blockscaled import _atom_offset
from .helion_nvfp4_wire import _nv_wire_row
from .helion_transport import row_kernel

# One configuration for every shape and routing (128-row slabs of a decode
# call up to 24,576-row prefill slabs; all experts live, half of them, or an
# uneven split): one CTA per 128 x 128 tile, 256-wide K stages and two
# accumulators, so the next tile's contraction runs under the epilogue of the
# last, on one pool of workers that walks the live tiles of every expert
# ("pooled"). A share of the workers per expert leaves half the device idle
# when half the experts are empty ("shared": W13 73 / W2 47 us at 1,280, 384,
# 256 and 128 rows, against 35 / 21 for the same tiles on the pool), and a
# worker of a share in two waves, which the compiler offered until the pool
# replaced it, served one expert only. A worker without a tile exits before
# it builds its pipelines, and a tile loads each row's multiplier once.
# Measured on GB300, us per launch at 4 / 64 / 512 / 6,144 live rows per
# expert (decode, upstream, large batch, prefill):
#   W13  two-wave share, multiplier per chunk    22.5 / 22.7 / 45.6 / 357
#        + idle exit, multiplier per tile,
#          32-column chunks on three teams      18.8 / 18.9 / 39.1 / 275
#        "pooled"                               15.1 / 15.1 / 35.1 / 274
#   W2   two-wave share, multiplier per chunk     9.3 / 11.9 / 28.1 / 152
#        + idle exit, multiplier per tile,
#          retained weights                      8.6 /  9.5 / 26.3 / 143
#        "pooled"                                8.8 /  9.4 / 18.5 / 141
# With the rows in half the experts W13 / W2 take 34.8 / 18.5 us at 1,024 rows
# and 274 / 140 at 12,288. Wider tiles are faster where they fit (a 192-wide
# W13 tile takes 10.9 us at 4 and 64 rows but does not divide every width; a
# pair of CTAs per 256 x 256 tile takes 257 / 116 us at 6,144 rows but needs
# 256-row slabs): those are the search's to find per shape.
# The scaled contraction takes its tiles from the cute_scaled_* keys. The
# source loops' block sizes are the ones every scaled start of a search
# carries; the K groups' block size does not reach the generated program.
_SOURCE_TILES = [16, 16, 16]
_MMA = dict(
    cute_scaled_mma=True,
    cute_collective_mma=False,
    cute_scaled_tile_n=128,
    cute_scaled_tile_k=256,
    cute_scaled_cluster_m=1,
    cute_scaled_persistent="pooled",
    cute_scaled_prepare="fused",
    cute_scaled_accumulator_stages=2,
    cute_scaled_idle_exit=True,
    cute_scaled_reuse_row_scale="tile",
)

# The gate stores a row's gate and up lanes as one packet; three teams of
# epilogue warps drain a tile in 32-column chunks.
_GATE_CONFIG = helion.Config(
    block_sizes=_SOURCE_TILES,
    **_MMA,
    cute_scaled_stages=5,
    cute_scaled_gated_lane_pairs=True,
    cute_scaled_epilogue_n=32,
    cute_scaled_epilogue_teams=3,
)
# The placing epilogue checks a row's route once per warp instead of once per
# packet, and the weights' pages stay resident across launches.
_PLACE_CONFIG = helion.Config(
    block_sizes=_SOURCE_TILES,
    **_MMA,
    cute_scaled_stages=4,
    cute_scaled_warp_route=True,
    cute_scaled_retain_rhs=True,
)


# A wire row is a few hundred words, so a thread that moves one word spends
# the launch on starting threads: a lane of the gather moves two consecutive
# words, and a row of up to 512 words is one CTA. Measured on GB300, us per
# launch at 512 / 2,432 / 24,960 rows (decode, large batch, prefill): one word
# per lane 1.8 / 5.3 / 45.6, two 1.8 / 3.9 / 29.0, four 2.1 / 4.4 / 24.7 (the
# longer lane costs the short launch its store chain), eight 2.7 / 6.1 / 40.4.
@helion.kernel(
    backend="cute", static_shapes=True, config=helion.Config(block_sizes=[256])
)
def gather_peer_row_fields(
    storage,
    template,
    ptrs,
    edges,
    rows: hl.constexpr,
    payload: hl.constexpr,
    scales: hl.constexpr,
    scale_atoms: hl.constexpr = False,
    compact_levels: hl.constexpr = 0,
    atom_rows=None,
    schedule_extent: hl.constexpr = False,
):
    """Gather word-aligned peer rows directly into three contiguous output planes."""
    total = (edges.size(0) - 1) * rows
    fields = payload + scales + 1
    lanes = (fields + 1) // 2
    extent = ptrs.size(0) if compact_levels else total
    if atom_rows is not None:
        extent = atom_rows.numel() * 128
    # A block is one row, or the 256 lanes of a full CTA of a wider one: the
    # registered range is that width alone (both bounds), so a search starts
    # from it and a narrower selected block is raised to it. Blocks of 32
    # lanes, the default of a range from one, took 108.5 us against 101.1 in
    # the complete call on 2,048-row slabs.
    width = hl.register_block_size(
        min(256, 1 << (lanes - 1).bit_length()),
        min(256, 1 << (lanes - 1).bit_length()),
    )
    # The default ABI takes the joined host extent as a scalar. For a selected
    # row schedule use the original layout metadata: the compiler may then
    # prove a row pack divides the grid without trusting routed row contents.
    covered_rows = (
        (
            hl.specialize((atom_rows if atom_rows is not None else ptrs).size(0)) * 128
            if atom_rows is not None
            else (ptrs.size(0) if compact_levels else total)
        )
        if schedule_extent
        else extent
    )
    for batch, tile in hl.tile([covered_rows, lanes], block_size=[1, width]):
        if atom_rows is not None:
            index = batch.begin
            base = atom_rows[index // 128]
            live = base >= 0
            row = base.to(torch.int64) + index % 128
        elif compact_levels:
            # Seek the expert containing this compact router slot. Equal
            # boundaries represent empty experts; the bound is exclusive.
            index = batch.begin
            expert = edges[0] * 0
            for step in hl.static_range(compact_levels):
                candidate = expert + (1 << (compact_levels - step - 1))
                probe = candidate.clamp(max=edges.size(0) - 2)
                expert = torch.where(
                    (candidate < edges.size(0) - 1) & (edges[probe] <= index),
                    probe,
                    expert,
                )
            local = index - edges[expert]
            live = (local >= 0) & (local < rows) & (index < edges[expert + 1])
            row = expert * rows + local
        else:
            expert = batch.begin // rows
            index = edges[expert].to(torch.int64) + batch.begin % rows
            live = index < edges[expert + 1]
            row = index * 0 + batch.begin
        addr = hl.load(ptrs, [index], extra_mask=live)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        first = tile.index * 2
        copy = live & (addr != 0)
        # The lane's loads are all issued before its first store: a store is
        # not provably apart from the peer rows, so a load behind one waits.
        values = (
            hl.load(peer, [first], extra_mask=copy & (first < fields)),
            hl.load(peer, [first + 1], extra_mask=copy & (first + 1 < fields)),
        )
        for word in hl.static_range(2):
            col = first + word
            if scale_atoms:
                # A word contains four consecutive E4M3 scales. Whole 128-row
                # expert slabs can share this array of hardware scale atoms.
                scale_word = (
                    (row // 128 * scales + col - payload) * 128
                    + row % 32 * 4
                    + row % 128 // 32
                )
            else:
                scale_word = row * scales + (col - payload)
            dst = torch.where(
                col < payload,
                row * payload + col,
                torch.where(
                    col < payload + scales,
                    total * payload + scale_word,
                    total * (payload + scales) + row,
                ),
            )
            store = (
                live & (col < fields)
                if compact_levels or atom_rows is not None
                else col < fields
            )
            hl.store(storage, [dst], values[word], extra_mask=store)
    return storage


# The gather pins the 256-lane tile of the widest benchmark rows.
row_kernel(gather_peer_row_fields)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=_GATE_CONFIG,
)
def _nvfp4_g8_batched_gate(
    a,
    w,
    sa,
    sw,
    out,
    row_scale,
    post,
    edges,
    alpha: hl.constexpr = None,
    limit: hl.constexpr = None,
):
    """Contract each expert on its own device-bounded rows, rounding once to BF16."""
    groups = a.shape[2]
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[3]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for g in hl.tile(groups):
            left = sa[e, _atom_offset(m.index[:, None], g.index[None, :], groups)].to(
                torch.float32
            )
            right = sw[e, _atom_offset(n.index[None, :], g.index[:, None], groups)].to(
                torch.float32
            )
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(a[e, m, g, byte])
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(w[e, g, byte, n])
                acc = acc + (
                    (
                        (
                            a0.unsqueeze(2) * b0.unsqueeze(0)
                            + a1.unsqueeze(2) * b1.unsqueeze(0)
                        )
                        * left.unsqueeze(2)
                    )
                    * right.unsqueeze(0)
                ).sum(1)
        value = ((acc * row_scale[e, m].unsqueeze(1)) * post[e]).to(torch.bfloat16)
        # W13 preparation uses the stock Dist-MoE eight-channel gate/up layout.
        panels = value.reshape(m.block_size, n.block_size // 16, 2, 8).permute(
            0, 1, 3, 2
        )
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        if limit is None:
            sig = 1.0 / (1.0 + torch.exp(-x))
        else:
            x = torch.where(x < limit, x, limit)
            lo = torch.where(y > -limit, y, -limit)
            y = torch.where(lo < limit, lo, limit) + 1.0
            sig = 1.0 / (1.0 + torch.exp(-(alpha * x)))
        result = ((x * sig) * y).to(torch.bfloat16)
        live = edges[e + 1] - edges[e]
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(out, [e, m, cols], result, extra_mask=(m.index < live)[:, None])
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=helion.Config(block_sizes=[]),
)
def _requant_g8_peer_prefix(
    data,
    data_at: int,
    q,
    sf,
    inv,
    edges,
    atom_rows=None,
    lane_groups: hl.constexpr = 1,
):
    """Only read and encode rows that the guarded peer W2 could publish.

    ``data_at`` is the address of ``data``'s first byte, a multiple of 16 (the row
    encoder loads by address).
    """
    rows = data.size(0) // (edges.size(0) - 1)
    extent = data.size(0)
    if atom_rows is not None:
        extent = atom_rows.numel() * 128
    for r in hl.tile(extent, block_size=1):
        if atom_rows is None:
            e = r.begin // rows
            if r.begin % rows < edges[e + 1] - edges[e]:
                _nv_wire_row(data_at, q, sf, inv, r, lane_groups)
        else:
            base = atom_rows[r.begin // 128]
            if base >= 0:
                at = base + r.begin % 128
                for active in hl.tile(at, at + 1, block_size=1):
                    _nv_wire_row(data_at, q, sf, inv, active, lane_groups)


@helion.kernel(backend="cute", static_shapes=True, config=_PLACE_CONFIG)
def _nvfp4_batched_peer_rows(
    a, w, sa, sw, row_scale, post, edges, routes, owners, dest0, dest1
):
    groups = a.shape[2]
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[3]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for g in hl.tile(groups):
            left = sa[e, _atom_offset(m.index[:, None], g.index[None, :], groups)].to(
                torch.float32
            )
            right = sw[e, _atom_offset(n.index[None, :], g.index[:, None], groups)].to(
                torch.float32
            )
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(a[e, m, g, byte])
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(w[e, g, byte, n])
                acc = acc + (
                    (
                        (
                            a0.unsqueeze(2) * b0.unsqueeze(0)
                            + a1.unsqueeze(2) * b1.unsqueeze(0)
                        )
                        * left.unsqueeze(2)
                    )
                    * right.unsqueeze(0)
                ).sum(1)
        value = ((acc * row_scale[e, m].unsqueeze(1)) * post[e]).to(torch.bfloat16)
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        code = routes[e, m]
        slots = dest0.shape[0]
        offset = code % slots
        tag = e * a.shape[1] + m.index
        for peer in hl.static_range(2):
            dest = dest0 if peer == 0 else dest1
            belongs = (code // slots == peer) & (owners[peer, offset] == tag)
            hl.store(dest, [offset, n], value, extra_mask=live & belongs[:, None])
    return dest0, dest1
