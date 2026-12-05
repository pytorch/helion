# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Build stable rank-local expert pointers from the published peer routing rows."""

from __future__ import annotations

import helion.language as hl
import torch


def _peer_header(address):
    """Acquire the token count a peer published."""
    return hl.inline_asm_elementwise(
        "ld.acquire.sys.global.s32 $0, [$1];",
        "=r,l",
        [address],
        dtype=torch.int32,
        is_pure=False,
        pack=1,
    )


def _peer_id(address, take):
    """Sign-extend a published int16 ID, without dereferencing a masked address."""
    return hl.inline_asm_elementwise(
        "{ .reg .pred p; .reg .s16 id; setp.ne.u32 p, $2, 0; mov.s32 $0, -1; "
        "@p ld.global.s16 id, [$1]; @p cvt.s32.s16 $0, id; }",
        "=r,l,r",
        [address, take.to(torch.int32)],
        dtype=torch.int32,
        is_pure=False,
        pack=1,
    )


def _base(bases, rank):
    """The address of one rank's routing buffer, read inside the launch."""
    return hl.load(bases, [hl.zeros([], dtype=torch.int32) + rank])


def _published_ids(bases, rank, tokens, header_bytes, source, slot, slots, ids):
    """Return each lane's published ID and the number of ranks whose header matches.

    ``ids`` enters as -1 on every lane. A lane takes the ID at ``slot`` of its
    own ``source`` rank, and keeps it only under that rank's matching header:
    under any other header the lane stays -1, as if the ID had not been read.

    The IDs are loaded beside the headers rather than behind them. The
    publication barrier fenced both, so a load of an ID need not wait for
    the header that guards its use, and the two cross the link together
    instead of one after the other. No lane loads an ID outside the ``slots``
    its source publishes for this call. This rank's own header is acquired
    first: an acquire of local memory waits for a load still on the link.
    """
    own_ok = _peer_header(_base(bases, rank)) == tokens
    if slots > 0:
        for peer in hl.static_range(bases.size(0)):
            own = source == peer
            value = _peer_id(
                _base(bases, peer) + header_bytes + slot.to(torch.int64) * 2, own
            )
            ids = torch.where(own, value, ids)
    matched = hl.zeros([], dtype=torch.int32)
    for peer in hl.static_range(bases.size(0)):
        if peer == rank:
            header_ok = own_ok
        else:
            header_ok = _peer_header(_base(bases, peer)) == tokens
        matched = matched + header_ok.to(torch.int32)
        ids = torch.where((source == peer) & ~header_ok, -1, ids)
    return ids, matched


def _peer_word(address, take):
    """A published 8-byte word, without dereferencing a masked address."""
    return hl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.u32 p, $2, 0; mov.b64 $0, 0; @p ld.global.b64 $0, [$1]; }",
        "=l,l,r",
        [address, take.to(torch.int32)],
        dtype=torch.int64,
        is_pure=False,
        pack=1,
    )
