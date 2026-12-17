# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Move four BF16 elements per lane without interpreting their floating-point bits."""

from __future__ import annotations

import helion
import helion.language as hl
import torch


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def _gather_save_words(
    words,
    word_template,
    half_template,
    ptrs,
    offsets,
    arena_words,
    arena_halves,
    byte_offset,
):
    """Copy a live peer to both private rows and the planner; a null live row is zero."""
    for r, c in hl.tile([words.size(0), words.size(1)], block_size=[1, 256]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        addr = hl.load(ptrs, [row], extra_mask=live)
        peer_words = hl.stacktensor_like(word_template, addr.to(torch.uint64))
        peer_halves = hl.stacktensor_like(half_template, addr.to(torch.uint64))
        aligned = addr % 8 == 0
        value = hl.load(peer_words, [c], extra_mask=live & (addr != 0) & aligned)
        for k in hl.static_range(4):
            bits = hl.load(
                peer_halves, [c.index * 4 + k], extra_mask=live & ~aligned
            ).to(torch.int64)
            value = value | ((bits & 65535) << (16 * k))
        hl.store(words, [row, c], value, extra_mask=live)
        start = byte_offset[0] // 2
        dst = start + row * (words.size(1) * 4) + c.index * 4
        aligned_dst = start % 4 == 0
        copy = live & (c.index < words.size(1))
        hl.store(arena_words, [dst // 4], value, extra_mask=copy & aligned_dst)
        for k in hl.static_range(4):
            hl.store(
                arena_halves,
                [dst + k],
                (value >> (16 * k)).to(torch.int16),
                extra_mask=copy & ~aligned_dst,
            )


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def _gather_words(words, word_template, half_template, ptrs, offsets):
    """Copy a live peer to its private row alone; a null live row is zero."""
    for r, c in hl.tile([words.size(0), words.size(1)], block_size=[1, 256]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        addr = hl.load(ptrs, [row], extra_mask=live)
        peer_words = hl.stacktensor_like(word_template, addr.to(torch.uint64))
        peer_halves = hl.stacktensor_like(half_template, addr.to(torch.uint64))
        aligned = addr % 8 == 0
        value = hl.load(peer_words, [c], extra_mask=live & (addr != 0) & aligned)
        for k in hl.static_range(4):
            bits = hl.load(
                peer_halves, [c.index * 4 + k], extra_mask=live & ~aligned
            ).to(torch.int64)
            value = value | ((bits & 65535) << (16 * k))
        hl.store(words, [row, c], value, extra_mask=live)


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def _scatter_words(words, word_template, half_template, ptrs, offsets):
    """Store full words to aligned peers, or four halfwords to a shifted BF16 pointer."""
    for r, c in hl.tile([words.size(0), words.size(1)], block_size=[1, 256]):
        row = r.begin
        live = row < offsets[offsets.size(0) - 1]
        addr = hl.load(ptrs, [row], extra_mask=live)
        peer_words = hl.stacktensor_like(word_template, addr.to(torch.uint64))
        peer_halves = hl.stacktensor_like(half_template, addr.to(torch.uint64))
        valid = live & (addr != 0)
        value = hl.load(words, [row, c], extra_mask=valid)
        aligned = addr % 8 == 0
        dst = torch.where(valid & aligned, c.index, words.size(1))
        peer_words[dst] = value
        for k in hl.static_range(4):
            idx = torch.where(valid & ~aligned, c.index * 4 + k, half_template.size(0))
            peer_halves[idx] = (value >> (16 * k)).to(torch.int16)
