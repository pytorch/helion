# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""The batched E4M3 W13 with the gather of its rows in its own launch.

``helion_mxfp8_batched`` gathers the peer rows of every live atom in one
launch and contracts them in the next. Here the rows move while W13 runs:
one kernel holds the mover of the payload rows and, behind a barrier, the
gated contraction of ``_mxfp8_batched_gated_rows``, and the compiler runs the
mover on companion warps of the contraction's CTAs
(``cross_loop_pipeline="companion"``). A tile of W13 waits for the rows it
reads and for nothing else, so the first tiles start with the first rows.

The scale atoms of the rows stay a launch of their own
(``gather_peer_scale_atoms``, a thirtieth of the bytes): a row's scale words
land in as many atoms as it has K groups of 128, which no row mover writes
in packets.
"""

from __future__ import annotations


import helion
import helion.language as hl
import torch

from ..formats import SITU_GLU_GATE_BETA_DEFAULT
from ..formats import SITU_GLU_UP_BETA_DEFAULT
from ..formats import SWIGLU_CLAMP_ALPHA_DEFAULT
from ..formats import SWIGLU_CLAMP_LIMIT_DEFAULT
from .helion_blockscaled import _atom_offset
from .helion_blockscaled import _quant_mx_group
from .helion_mxfp8_batched import _ieee_quotient

# How the mover shares W13's launch is the compiler's own first choice for
# the pipeline (``gathered``): two companion warps of each CTA, all that a
# block-scaled contraction's threads leave room for, tickets of four slab
# rows, and the mover as one warp per row reading sixteen-byte packets, every
# load of a row ahead of its first store (half the rows are on the other
# GPU, and a remote packet costs a thread a link round trip whatever else is
# in flight). The tasks are the slab's rows, three in four of them above an
# expert's count at balanced routing: a companion warp passes their tickets
# at once (the compiler proves from the mover where they end), so the ticket
# size moves nothing. Ultra-prefill, 4 x 6,144 live rows, balanced SwiGLU,
# the complete call against the native megakernel of the same run, lanes job
# x1-ln-k04 (a gather launch of every row before W13: 0.992): these knobs
# 1.048, four rows of a ticket in flight 1.049, tickets of sixteen rows with
# four in flight 1.044. The mover's form is what counts: with one load a
# thread in flight, the form of the mover as a kernel of its own, 0.18 to
# 0.23. Before a warp passed the rows above the counts, a ticket cost it
# about 2 us live or not and small tickets lost (x1-ln-g01, x1-ln-g02:
# sixteen rows 584.0 us, four rows 730.5, two rows 895.6).
#
# The scale atoms keep a launch of their own: as a second mover inside W13's
# launch they cost the call 60 us (x1-ln-g02: 643.4 us against 584.0).


@helion.kernel(
    backend="cute", static_shapes=True, config=helion.Config(block_sizes=[256])
)
def gather_peer_scale_atoms(
    storage,
    template,
    ptrs,
    atom_rows,
    payload: hl.constexpr,
    scales: hl.constexpr,
):
    """Gather the scale words of the peer rows of every live atom into the
    plane of scale atoms.

    The words of ``gather_peer_atoms`` that are not payload: a wire row is
    ``payload`` words of E4M3 bytes and ``scales`` words of four consecutive
    E8M0 bytes each, atom ``i`` of the router holds 128 consecutive pointers
    and names the slab row its first one lands on, and a padding row has no
    pointer and is cleared. A thread moves one word to its place in the atom.
    """
    count = atom_rows.numel() * 128
    for tile in hl.tile(count * scales):
        at = tile.index
        index = at // scales
        group = at % scales
        base = atom_rows[index // 128]
        live = base >= 0
        row = base.to(torch.int64) + index % 128
        addr = hl.load(ptrs, [index], extra_mask=live)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        word = hl.load(peer, [payload + group], extra_mask=live & (addr != 0))
        slot = (row // 128 * scales + group) * 128 + row % 32 * 4 + row % 128 // 32
        hl.store(storage, [slot], word, extra_mask=live)
    return storage


def _mxfp8_gathered_gated_rows(
    a,
    w,
    sa,
    sw,
    edges,
    ptrs,
    template,
    clamped: hl.constexpr = False,
    alpha: hl.constexpr = SWIGLU_CLAMP_ALPHA_DEFAULT,
    limit: hl.constexpr = SWIGLU_CLAMP_LIMIT_DEFAULT,
    situ: hl.constexpr = False,
    gate_beta: hl.constexpr = SITU_GLU_GATE_BETA_DEFAULT,
    up_beta: hl.constexpr = SITU_GLU_UP_BETA_DEFAULT,
):
    """Move every live row of the slabs from its peer, then contract, gate
    and encode the rows as ``_mxfp8_batched_gated_rows`` does.

    ``ptrs`` is the router's padded pointer table and ``edges`` its exclusive
    prefix of the experts' padded row counts: row ``i`` of expert ``e`` reads
    the payload words of the wire row at ``ptrs[edges[e] + i]`` (a padding
    row has no pointer and is cleared). One task moves one slab row, so the
    rows of a W13 tile are the tasks it waits for. The gate's bytes
    ``[experts, rows, F]`` and the atoms of its window codes are allocated
    here and returned.
    """
    experts, rows, hidden = a.shape
    groups = hidden // 32
    features = w.size(1) // 2
    q = torch.empty(
        (experts, rows, features), dtype=torch.float8_e4m3fn, device=a.device
    )
    sf = torch.empty(
        (experts, rows * (features // 32)), dtype=torch.uint8, device=a.device
    )
    words = a.view(torch.int32)
    flat = words.view(experts * rows, hidden // 4)
    for r, lane in hl.tile([experts * rows, hidden // 4], block_size=[1, None]):
        row = r.begin
        expert = row // rows
        first = edges[expert]
        moved = row % rows < edges[expert + 1] - first
        address = hl.load(ptrs, [first + row % rows], extra_mask=moved)
        peer = hl.stacktensor_like(template, address.to(torch.uint64))
        word = hl.load(peer, [lane], extra_mask=moved & (address != 0))
        hl.store(flat, [row, lane], word, extra_mask=moved)
    hl.barrier()
    for batch, m, n in hl.tile((experts, rows, w.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _atom_offset(m.index[:, None], g[None, :], groups)]
        right = sw[e, _atom_offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", w[e, n, :].T, right, "e4m3")
        pairs = acc.to(torch.bfloat16).reshape(m.block_size, n.block_size // 16, 2, 8)
        x, y = hl.split(pairs.permute(0, 1, 3, 2))
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        if clamped:
            # The native min/max select their numeric operand for unordered input.
            x = torch.where(x < limit, x, limit)
            lo = torch.where(y > -limit, y, -limit)
            y = torch.where(lo < limit, lo, limit) + 1.0
            sig = 1.0 / (1.0 + torch.exp(-(alpha * x)))
        elif situ:
            tg = torch.tanh(_ieee_quotient(x, gate_beta))
            if gate_beta == 4.0:
                sig = 0.5 + tg / torch.addcmul(torch.full_like(tg, 1.0), tg, tg)
            else:
                sig = 1.0 / (1.0 + torch.exp(-x))
            x = gate_beta * tg
            y = up_beta * torch.tanh(_ieee_quotient(y, up_beta))
        else:
            sig = 1.0 / (1.0 + torch.exp(-x))
        gate = (x * sig) * y
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        windows = n.block_size // 64
        payload, code = _quant_mx_group(gate.reshape(m.block_size * windows, 32))
        col = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(
            q,
            [e, m, col],
            payload.reshape(m.block_size, n.block_size // 2),
            extra_mask=live,
        )
        window = n.begin // 64 + hl.arange(windows)
        hl.store(
            sf,
            [e, _atom_offset(m.index[:, None], window[None, :], features // 32)],
            code.reshape(m.block_size, windows),
            extra_mask=live,
        )
    return q, sf
