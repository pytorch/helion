# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Move active BF16 expert rows between peer pointers and the planner arena."""

from __future__ import annotations


import helion
import helion.language as hl
import torch


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def expert_offsets(counts: torch.Tensor, condition: torch.Tensor | None):
    """Return exclusive expert boundaries, all zero for a skipped recompute."""
    experts = hl.specialize(counts.numel())
    offsets = torch.empty(experts + 1, dtype=torch.int64, device=counts.device)
    for _ in hl.grid(1):
        sizes = counts[:].to(torch.int64)
        if condition is not None:
            sizes = torch.where(condition[0] != 0, sizes, 0)
        offsets[0] = 0
        offsets[hl.arange(experts) + 1] = torch.cumsum(sizes, dim=0)
    return offsets


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def training_expert_offsets(
    counts: torch.Tensor,
    need_recompute: torch.Tensor,
    uniform64_flags: torch.Tensor | None = None,
):
    """Scan each expert count once for the gradient and conditional replay boundaries."""
    experts = hl.specialize(counts.numel())
    live = torch.empty(experts + 1, dtype=torch.int64, device=counts.device)
    replay = torch.empty_like(live)
    for _ in hl.grid(1):
        sizes = counts[:].to(torch.int64)
        end = torch.cumsum(sizes, dim=0)
        i = hl.arange(experts) + 1
        live[0] = 0
        replay[0] = 0
        live[i] = end
        replay[i] = torch.where(need_recompute[0] != 0, end, 0)
        if uniform64_flags is not None:
            # live[0] = 0 and live[e+1] - live[e] = sizes[e].
            # Derive this from the very same counts, independently of the
            # replay condition: saved activations can have all-zero replay edges.
            ragged = (sizes != 64).any(dim=0)
            uniform64_flags[0] = ~ragged
            uniform64_flags[1] = ragged
    return live, replay


# One row of live features per block (a row has one device address), its
# columns moved in 16-byte packets; a peer row moves through its address under
# ``cute_pointer_packets``. The source fixes only the row: the column tile, its
# threads and its lanes are the config's, each of them a choice the search
# makes. The tile is the one the compiler seeds for a wide row
# (``row_config(row_tile(4096))``), so a search of a declared kernel starts
# from the config it runs under: the bounds of a block proven from the launch
# take a division and a remainder off every thread and time the same (a
# scatter alone, 16 rows 1.38 us with and without them, 256 rows 1.60).
_ROWS = helion.Config(
    block_sizes=[4096],
    num_threads=[256],
    cute_vector_widths=[1, 8],
    cute_lane_layouts=["blocked", "strided"],
    cute_pointer_packets=True,
    cute_proven_bounds=True,
)
# The saving gather runs that tile as the compiler seeds it for a search of
# the kernel, so a search starts from the config the gather runs under. The
# seed asks the cache to keep what the gather loads (evict-last hints on its
# scalar loads and on its 16-byte packets) and names no lane layout: a thread
# has one packet. In the complete call it times as the plain tile does: the
# device span of an inference call is 88.0 us with the plain tile and 88.1
# with the seed for 16 rows, 102.9 and 102.6 for 256, 155.6 and 154.7 for
# 2,048, and the gather itself 2.0, 2.3 and 14.6 us with either. The plain
# tile stays for the gather a projection takes into its own launch
# (``helion_bf16_gather_project``).
_PEER_SAVE_ROWS = helion.Config(
    block_sizes=[4096],
    num_threads=[512],
    cute_vector_widths=[1, 8],
    cute_pointer_packets=True,
    load_eviction_policies=["l2_last", "l2_last", "l2_last", "l2_last"],
    cute_wide_packet_hints=True,
    cute_scalar_load_hints=True,
)


# A declared row kernel pins the tile of the widest rows it moves. A search
# draws the column tile of a binding from the powers of two up to the one that
# covers its row, so on a shorter row the declared tile is a config no search
# of that binding can hold, and its blocks start threads that own no element.
# Dist-MoE's host code gives such a call the kernel on the tile of its rows.
_ROW_KERNELS = set()


def row_kernel(kernel):
    """Record ``kernel`` as pinned to a row tile and return it.

    Args:
        kernel: A kernel that pins one config whose only block is the column
            tile of a row: packets on threads (``row_config``), or a thread a
            lane where the config names no threads.
    """
    _ROW_KERNELS.add(kernel)
    return kernel


@helion.kernel(backend="cute", static_shapes=True, config=_ROWS)
def peer_rows(
    dense: torch.Tensor,
    template: torch.Tensor,
    ptrs: torch.Tensor,
    offsets: torch.Tensor,
    write_peer: hl.constexpr,
):
    """Gather or scatter complete live rows at router-supplied peer addresses."""
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        # Mask both the pointer-table load and the actual peer transaction:
        # an inactive row has no valid pointer and receives no scatter store.
        addr = hl.load(ptrs, [row], extra_mask=live)
        valid = live & (addr != 0)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        if write_peer:
            # A row without a destination is not read either: a replay that
            # moves no row would otherwise load every source row (151 MB a
            # launch at 24,576 rows).
            value = hl.load(dense, [row, d], extra_mask=valid)
            hl.store(peer, [d], value, extra_mask=valid)
        else:
            value = hl.load(peer, [d], extra_mask=valid)
            hl.store(dense, [row, d], value, extra_mask=live)


@helion.kernel(backend="cute", static_shapes=True, config=_PEER_SAVE_ROWS)
def peer_gather_save(dense, template, ptrs, offsets, arena, byte_offset):
    """Read a published BF16 peer once, retaining both planner and private MMA copies."""
    for r, d in hl.tile([dense.size(0), dense.size(1)], block_size=[1, None]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        # Read the planner's offset before any store of the tile; the row's
        # first element is a 64-bit product (an arena can exceed 2**31 elements).
        base = byte_offset[0]
        slot = base // 2 + (base * 0 + row) * dense.size(1)
        addr = hl.load(ptrs, [row], extra_mask=live)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        value = hl.load(peer, [d], extra_mask=live & (addr != 0))
        hl.store(dense, [row, d], value, extra_mask=live)
        hl.store(arena, [slot + d.index.to(torch.int64)], value, extra_mask=live)


row_kernel(peer_rows)
row_kernel(peer_gather_save)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    config=helion.Config(block_sizes=[1024], num_threads=[256]),
)
def compact_expert_scatter_words(
    words, word_template, half_template, ptrs, edges, levels: hl.constexpr
):
    """Walk the compact router slots and publish each backed BF16 row in word stripes."""
    experts, rows, width = words.size()
    for slot, col in hl.tile([ptrs.size(0), width], block_size=[1, None]):
        index = slot.begin
        # Upper-bound search skips any number of adjacent empty experts.
        expert = edges[0] * 0
        for step in hl.static_range(levels):
            candidate = expert + (1 << (levels - step - 1))
            probe = candidate.clamp(max=experts - 1)
            expert = torch.where(
                (candidate < experts) & (edges[probe] <= index), probe, expert
            )
        row = index - edges[expert]
        live = (row >= 0) & (row < rows) & (index < edges[expert + 1])
        addr = hl.load(ptrs, [index], extra_mask=live)
        valid = live & (addr != 0)
        value = hl.load(words, [expert, row, col], extra_mask=valid)
        peer = hl.stacktensor_like(word_template, addr.to(torch.uint64))
        halves = hl.stacktensor_like(half_template, addr.to(torch.uint64))
        aligned = addr % 8 == 0
        dst = torch.where(valid & aligned, col.index, width)
        peer[dst] = value
        # BF16 peers need only be two-byte aligned. StackTensor stores also
        # enforce the destination bounds of a partial final word tile.
        for part in hl.static_range(4):
            half = col.index * 4 + part
            dst = torch.where(valid & ~aligned, half, half_template.size(0))
            halves[dst] = (value >> (16 * part)).to(torch.int16)
