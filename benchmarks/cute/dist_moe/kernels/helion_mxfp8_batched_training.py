# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Ordinary kernels of the batched staged MXFP8 training step.

Every local expert is one batch of each contraction, as in batched inference
(``helion_mxfp8_batched``): its rows are a slab of whole 128-row scale atoms
whose live prefix the device bounds, and every scale operand is read where
the tensor cores take it, one E8M0 byte per row and 32-element K group in
128-row by four-group atoms.

Training adds the two other contractions of a layer. The input gradient
contracts the rows of the same weight bytes the forward contracted along
their columns (``w[e, :, n]``, with the preparer's DGRAD scale atoms), and
the weight gradient contracts two column-quantized operands over the live
128-row atoms of an expert's slab: ``[E, features, rows]`` payloads that the
quantizers and the planner reader below write row-contiguous.

The quantizers move words. Along the features, four threads share a group
of 32 values (the gate of batched inference); along the slab rows, four
threads share the 32 rows of a pair of features. The producers are fused
into them: the pointer gather, the gate and the gate's derivative are
evaluated where they are quantized, so no FP32 slab exists. A value that
both operands of a layer need (the gate's product, its derivative) is
evaluated once: a warp of a tile kernel holds 32 rows by 32 features and
writes both quantizations.
"""

from __future__ import annotations


import helion
import helion.language as hl
import torch

from .helion_blockscaled import _atom_offset
from .helion_blockscaled import _mx_scale_inverse
from .helion_blockscaled_activation import _activation_terms
from .helion_blockscaled_activation import _gradient_pair
from .helion_mxfp8_batched import _bf16_pair
from .helion_mxfp8_batched import _gate_pair
from .helion_mxfp8_batched import _mxfp8_batched_rows
from .helion_mxfp8_batched import _payload_word
from .helion_mxfp8_batched import _peak

# Every contraction but W13 starts from one row of the device's workers,
# divided between the experts by the rows the router gave each (and, for a
# weight gradient, their K tiles): equal experts split them as "shared" does,
# and a routing that leaves experts without rows leaves no worker without a
# tile. The block sizes are the ones the compiler's own seeds carry (the
# native plan takes its tiles from the scaled keys and launches its own
# grid), so that a config declared here is one a search of the kernel starts
# from. Dist-MoE's host code declares each kernel again with the ring and
# the accumulators of the batch it runs.
_DIVIDED = dict(
    block_sizes=[32, 32],
    cute_scaled_mma=True,
    cute_scaled_prepare="fused",
    cute_scaled_cluster_m=1,
    cute_scaled_tile_n=128,
    cute_scaled_tile_k=128,
    cute_scaled_stages=4,
    cute_scaled_persistent="balanced",
)
# A placing contraction stores every row at its peer slot, one placement
# lookup a warp, as the peer W2 of inference does.
_PLACING = dict(cute_scaled_warp_route=True)


# W13 keeps the schedule of inference: 256-column tiles and a grid of the
# device's workers for every expert, which an expert without rows leaves at
# once.
mxfp8_batched_w13_rows = _mxfp8_batched_rows


@helion.kernel(
    backend="cute", static_shapes=True, config=mxfp8_batched_w13_rows.configs[0]
)
def mxfp8_batched_w13_rows_at(a, w, sa, sw, flat, base, edges):
    """Project each expert's rows and store them where the planner keeps
    them.

    ``flat`` is the planner arena as BF16 and ``base`` the byte of its H1
    field: the live rows of an expert follow those of the experts in front
    of it, so the gate reads them there and no launch copies them. The
    contraction is ``mxfp8_batched_w13_rows``'s.
    """
    groups = a.size(2) // 32
    columns = w.size(1)
    for batch, m, n in hl.tile(
        (a.size(0), a.size(1), columns), block_size=(1, None, None)
    ):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _atom_offset(m.index[:, None], g[None, :], groups)]
        right = sw[e, _atom_offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", w[e, n, :].T, right, "e4m3")
        live = edges[e + 1] - edges[e]
        # Every term that holds a device value in 64 bits.
        first = base[0].to(torch.int64) // 2 + edges[e].to(torch.int64) * columns
        hl.store(
            flat,
            [first + m.index[:, None].to(torch.int64) * columns + n.index[None, :]],
            acc.to(torch.bfloat16),
            extra_mask=(m.index < live)[:, None],
        )
    return flat


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def place_chunks_gradients(
    ids,
    prior,
    edges,
    dispatch,
    combine,
    fwd,
    scatter,
    bwd,
    rank: hl.constexpr,
    topk: hl.constexpr,
    wire_stride: hl.constexpr,
    output_stride: hl.constexpr,
    limit: hl.constexpr,
    route_codes,
    inverse_owners,
):
    """The chunk router's placement with the table training's backward needs.

    As ``helion_routing_chunks.place_chunks``: stable rows per local expert,
    the padding of each expert cleared, and the typed codes of every live
    row. ``bwd`` names the dispatch slot an input gradient returns to: the
    row's source rank and its (token, route) slot, like ``scatter`` in the
    combine buffer.
    """
    world, slots = ids.shape
    chunks = (slots + 127) // 128
    local = hl.specialize(edges.numel() - 1)
    rows = hl.specialize(route_codes.size(1))
    for c, e in hl.tile([world * chunks, local], block_size=[1, 1]):
        src = c.begin // chunks
        i = hl.arange(128)
        s = c.begin % chunks * 128 + i
        seen = hl.load(ids, [src, s], extra_mask=s < slots)
        hits = (s < slots) & (seen == rank * local + e.begin)
        prefix = prior[c.begin, e.begin]
        base = edges[e.begin]
        dest = base + prefix + torch.cumsum(hits.to(torch.int32), dim=0) - 1
        live = hits & (dest < limit)
        s64 = s.to(torch.int64)
        hl.store(
            fwd, [dest], dispatch[src] + s64 // topk * wire_stride, extra_mask=live
        )
        hl.store(scatter, [dest], combine[src] + s64 * output_stride, extra_mask=live)
        hl.store(bwd, [dest], dispatch[src] + s64 * output_stride, extra_mask=live)
        row = (dest - base).to(torch.int32)
        take = live & (row >= 0) & (row < rows)
        hl.store(
            route_codes,
            [e.begin, row],
            (src * slots + s).to(torch.int32),
            extra_mask=take,
        )
        hl.store(
            inverse_owners,
            [src, s],
            (e.begin * rows + row).to(torch.int32),
            extra_mask=take,
        )
        if c.begin == world * chunks - 1:
            # The last chunk's exclusive prefix and subtotal give the exact
            # end of the live region, even when this source chunk has no hits.
            hole = base + prefix + torch.sum(hits.to(torch.int32), dim=0) + i
            clear = (hole < edges[e.begin + 1]) & (hole < limit)
            zero = torch.zeros_like(hole)
            hl.store(fwd, [hole], zero, extra_mask=clear)
            hl.store(scatter, [hole], zero, extra_mask=clear)
            hl.store(bwd, [hole], zero, extra_mask=clear)


def _live_group(counts, first):
    """Where row ``first`` of every expert's live atoms, laid end to end,
    lies: its expert, the rows of the experts in front of that one, the
    expert's own rows, and the rows of all experts (``first`` is one of them
    while it is below that total).

    The tile kernels walk these rows instead of every expert's whole slab:
    their grid is the rows a rank can receive, not the experts times the rows
    one of them can.
    """
    size = hl.load(counts, [0]).to(torch.int64)
    expert = 0 * size
    start = 0 * size
    count = size
    end = size
    for e in hl.static_range(counts.numel() - 1):
        size = hl.load(counts, [e + 1]).to(torch.int64)
        behind = end <= first
        expert = torch.where(behind, e + 1, expert)
        start = torch.where(behind, end, start)
        count = torch.where(behind, size, count)
        end = end + size
    return expert, start, count, end


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def read_columns_words(
    q, atoms, arena, q_offset, sf_offset, counts, live: hl.constexpr
):
    """Copy every expert's saved column operand from its planner fields into
    the slab a weight gradient contracts.

    ``q`` is the operand ``[E, features, slab rows]`` as words of four rows
    and ``atoms`` its scale atoms as words of four 32-row groups, ``E *
    atom_bytes(features, slab rows // 32) / 4`` words. ``arena`` is the
    planner arena as words, holding what ``save_columns_words`` wrote: each
    expert's E4M3 ``[features, count]`` and the scale atoms of its count.

    A block moves a 128-row atom of 32 features. Its 32 threads along the
    rows read and write consecutive words (one cache line a warp and
    feature); a thread carries the same word of eight features. The first
    four warps' threads also move the atom's scale word of one feature each.
    The grid is ``gate_quant_tiles``'s, in atoms: the ``live`` rows of every
    expert's atoms end to end. An atom at or past its expert's count is not
    written: the contraction takes the atoms in front of the same count.
    """
    experts, features, quads = q.size()
    # A dimension of their own for the eight features of a thread: its
    # stores are then apart, and need no barrier between them.
    out = q.reshape(experts, features // 8, 8, quads)
    tiles = quads // 32
    per = (features // 128) * tiles * 128
    # The rows lead the tile: a warp is then 32 consecutive words.
    for words, octets in hl.tile([live // 4, features // 8], block_size=[32, 4]):
        first = words.begin * 4
        expert, start, count, total = _live_group(counts, first)
        if first < total:
            # The atom's place in its expert's slab, and a thread's in it.
            base = (first - start) // 4
            lane_word = (words.index - words.begin)[:, None]
            word = base + lane_word
            octet = octets.index[None, :]
            step = count // 4
            source = (
                q_offset[0].to(torch.int64) // 4
                + start * (features // 4)
                + 8 * octet * step
                + word
            )
            # A thread issues its eight loads before it stores one.
            w0 = hl.load(arena, [source])
            w1 = hl.load(arena, [source + step])
            w2 = hl.load(arena, [source + 2 * step])
            w3 = hl.load(arena, [source + 3 * step])
            w4 = hl.load(arena, [source + 4 * step])
            w5 = hl.load(arena, [source + 5 * step])
            w6 = hl.load(arena, [source + 6 * step])
            w7 = hl.load(arena, [source + 7 * step])
            moved = (w0, w1, w2, w3, w4, w5, w6, w7)
            batch = expert + 0 * octet
            for i in hl.static_range(8):
                hl.store(out, [batch, octet, i + 0 * octet, word], moved[i])
            # The scale word of each of the block's 32 features: the threads
            # of its first octet, one feature each.
            lead = octet == octets.begin
            feature = octets.begin * 8 + lane_word + 0 * octet
            tile = base // 32
            lane = (feature % 32) * 4 + feature % 128 // 32
            saved = (features // 128) * (start // 128) + (feature // 128) * (
                count // 128
            )
            sw = sf_offset[0].to(torch.int64) // 4 + (saved + tile) * 128 + lane
            dst = expert * per + ((feature // 128) * tiles + tile) * 128 + lane
            hl.store(
                atoms, [dst], hl.load(arena, [sw], extra_mask=lead), extra_mask=lead
            )


def _halves_word(low, high):
    """The word of two BF16 halves loaded one at a time."""
    return (low.to(torch.int32) & 65535) | (high.to(torch.int32) << 16)


def _fma(a, b, c):
    """``a * b + c`` rounded once, as ``_gradient_pair`` forms a slope."""
    return hl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [a, b, c], torch.float32, True, 1
    )


def _situ_backward(tg, tu, s, gate, gate_beta):
    """What the native SiTU backward takes from each operand: its gate, the
    slope of that gate and the slope of the bounded up value.

    The native forward and backward are compiled apart, and their compiler
    fuses a product into a sum only where the sum is the product's one
    reader. The forward reads the square of the gate tanh once, in the
    sigmoid it forms from that tanh at the default bound of four, and fuses
    it (as ``_activation_terms`` does). The backward reads the square twice,
    there and in the slope of the bound, so both take the rounded square: its
    sigmoid and its gate are not the forward's for 130 of the 65,024 finite
    BF16 operands, and its slope differs from the fused form for 536. At any
    other bound the sigmoid is evaluated on its own and the one reader of the
    square fuses it. The slope of the gate is fused from its first product,
    the slope of the up bound is one fused operation. Compared with the
    native function over every BF16 operand, at the default bounds and at
    others (runs y1-s2w-01 and y1-s3w-01).
    """
    one = torch.full_like(tg, 1.0)
    if gate_beta == 4.0:
        # A product of its own, which no sum fuses.
        square = _fma(tg, tg, torch.zeros_like(tg))
        s = 0.5 + hl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [tg, 1.0 + square],
            torch.float32,
            True,
            1,
        )
        gate = (gate_beta * tg) * s
        bound = 1.0 - square
    else:
        bound = _fma(-tg, tg, one)
    return gate, _fma(bound, s, gate * (1.0 - s)), _fma(-tu, tu, one)


def _derivatives(x, y, z, clamped, alpha, limit, situ, gate_beta, up_beta):
    """The unrounded derivatives of one gate/up pair, in the native
    operation and rounding order."""
    u, s, gate, arg, tg, tu = _activation_terms(
        x, y, clamped, alpha, limit, situ, gate_beta, up_beta, False
    )
    if situ:
        gate, slope, up_slope = _situ_backward(tg, tu, s, gate, gate_beta)
        return (z * u) * slope, (z * gate) * up_slope
    return _gradient_pair(x, y, z, u, s, gate, arg, tg, tu, clamped, limit, situ)


def _gradient_words(x, y, z, clamped, alpha, limit, situ, gate_beta, up_beta):
    """The unrounded derivatives of the two gate/up pairs of one word: both
    gate derivatives, then both up derivatives."""
    x0, x1 = _bf16_pair(x)
    y0, y1 = _bf16_pair(y)
    z0, z1 = _bf16_pair(z)
    options = (clamped, alpha, limit, situ, gate_beta, up_beta)
    dx0, dy0 = _derivatives(x0, y0, z0, *options)
    dx1, dy1 = _derivatives(x1, y1, z1, *options)
    return dx0, dx1, dy0, dy1


# A gate evaluates an exponential and an exact division for every pair of
# values (SiTU: two precise tanhs and three exact divisions), and its
# operands are BF16: what depends on one operand alone is one of 65,536 FP32
# values. ``fill_gate_factors`` writes those once with the arithmetic of the
# direct forms, and a tile kernel that is given the tables loads an entry
# where the direct form evaluates:
#
#   swiglu          the sigmoid of the gate operand and its slope factor
#   swiglu_clamped  the gate (the clamped operand times its sigmoid) and the
#                   slope factor of that sigmoid
#   situ_glu        the gate side of the product and its derivative; in a
#                   second table the bounded up value and its derivative; in
#                   a third the gate side as the backward rounds it
#                   (``_situ_backward``), which the derivative tile reads in
#                   place of the first


def _factor(table, bits):
    """Both FP32 factors of one BF16 encoding: the halves of its entry."""
    entry = hl.load(table, [bits.to(torch.int64)])
    return _low(entry).view(torch.float32), _high(entry).view(torch.float32)


def _factors_of(word, table):
    """The factors of both BF16 values of a word: the first halves of their
    entries, then the second."""
    a0, b0 = _factor(table, word & 65535)
    a1, b1 = _factor(table, (word >> 16) & 65535)
    return a0, a1, b0, b1


def _clamped_up(y, limit):
    """The up factor of the clamped gate, as ``_activation_terms`` forms it."""
    low = torch.where(y > -limit, y, -limit)
    return torch.where(low < limit, low, limit) + 1.0


def _products(
    gate, up, gate_factors, up_factors, clamped, alpha, limit, situ, gate_beta, up_beta
):
    """``_gate_pair``, from the factor tables when the kernel has them."""
    if gate_factors is None:
        return _gate_pair(gate, up, clamped, alpha, limit, situ, gate_beta, up_beta)
    a0, a1, _, _ = _factors_of(gate, gate_factors)
    if situ:
        u0, u1, _, _ = _factors_of(up, up_factors)
        return a0 * u0, a1 * u1
    y0, y1 = _bf16_pair(up)
    if clamped:
        return a0 * _clamped_up(y0, limit), a1 * _clamped_up(y1, limit)
    x0, x1 = _bf16_pair(gate)
    return (x0 * a0) * y0, (x1 * a1) * y1


def _gradients(
    x, y, z, gate_factors, up_factors, clamped, alpha, limit, situ, gate_beta, up_beta
):
    """``_gradient_words``, from the factor tables when the kernel has them:
    the products ``_gradient_pair`` forms from the same factors."""
    if gate_factors is None:
        return _gradient_words(x, y, z, clamped, alpha, limit, situ, gate_beta, up_beta)
    z0, z1 = _bf16_pair(z)
    a0, a1, b0, b1 = _factors_of(x, gate_factors)
    if situ:
        u0, u1, du0, du1 = _factors_of(y, up_factors)
        return (z0 * u0) * b0, (z1 * u1) * b1, (z0 * a0) * du0, (z1 * a1) * du1
    x0, x1 = _bf16_pair(x)
    y0, y1 = _bf16_pair(y)
    if clamped:
        u0, u1 = _clamped_up(y0, limit), _clamped_up(y1, limit)
        return (
            torch.where(x0 > limit, 0.0, (z0 * u0) * b0),
            torch.where(x1 > limit, 0.0, (z1 * u1) * b1),
            torch.where((y0 > limit) | (y0 < -limit), 0.0, z0 * a0),
            torch.where((y1 > limit) | (y1 < -limit), 0.0, z1 * a1),
        )
    return (
        ((z0 * y0) * a0) * b0,
        ((z1 * y1) * a1) * b1,
        (z0 * x0) * a0,
        (z1 * x1) * a1,
    )


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=helion.Config(block_sizes=[]),
)
def fill_gate_factors(
    domain,
    gate_factors,
    clamped: hl.constexpr,
    alpha: hl.constexpr,
    limit: hl.constexpr,
    situ: hl.constexpr,
    gate_beta: hl.constexpr,
    up_beta: hl.constexpr,
    up_factors=None,
    slope_factors=None,
):
    """What a gate and its derivatives take from one operand alone, for every
    BF16 encoding, with the arithmetic of ``_activation_terms``,
    ``_gradient_pair`` and ``_situ_backward``.

    ``domain`` holds the 65,536 encodings in order; ``gate_factors`` and, for
    SiTU, ``up_factors`` and ``slope_factors`` are FP32 ``[65536, 2]``. With
    ``(a, b)`` the entry of a gate operand ``x`` and ``(u, v)`` that of an up
    operand ``y``:

    * swiglu: ``product = (x * a) * y``, ``dx = ((dz * y) * a) * b`` and
      ``dy = (dz * x) * a``;
    * swiglu_clamped, with the clamped up factor ``u`` evaluated from ``y``:
      ``product = a * u``, ``dx = (dz * u) * b`` and ``dy = dz * a`` (zero
      outside the limits);
    * situ_glu: ``product = a * u``, and with ``(a', b)`` the entry of ``x``
      in ``slope_factors`` (the backward's own gate): ``dx = (dz * u) * b``
      and ``dy = (dz * a') * v``.
    """
    for i in hl.tile(domain.numel(), block_size=256):
        value = domain[i].float()
        u, s, gate, arg, tg, tu = _activation_terms(
            value, value, clamped, alpha, limit, situ, gate_beta, up_beta, False
        )
        if situ:
            back, slope, up_slope = _situ_backward(tg, tu, s, gate, gate_beta)
            gate_factors[i, 0] = gate
            gate_factors[i, 1] = slope
            slope_factors[i, 0] = back
            slope_factors[i, 1] = slope
            up_factors[i, 0] = u
            up_factors[i, 1] = up_slope
        elif clamped:
            gate_factors[i, 0] = gate
            gate_factors[i, 1] = _fma(arg * s, 1.0 - s, s)
        else:
            gate_factors[i, 0] = s
            gate_factors[i, 1] = _fma(-value, s, 1.0 + value)


# The row kernels below give a 32-value group to four threads, as the gate of
# batched inference does: each thread holds eight values of the group as
# words of two BF16 values, the group's peak is the largest of the four, and
# a thread writes its eight E4M3 bytes as two words.


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def gather_quant_rows(
    dense, q, atoms, words, halves, ptrs, edges, counts, rows: hl.constexpr
):
    """Gather the BF16 peer row of every slab row of a live atom, keep it and
    quantize it along its features.

    ``dense`` is the BF16 slab as words of two values in quarters of a group,
    ``[E * rows, groups, 4, 4]``; ``q`` the E4M3 payload as words of four,
    ``[E * rows, groups, 4, 2]``; ``atoms`` the experts' scale atoms, ``E *
    atom_bytes(rows, groups)`` bytes. ``words`` and ``halves`` describe one
    peer row as words and as BF16 halves. A row whose pointer is null (the
    padding of a live atom) is zero in both results; an atom at or past its
    expert's count is neither read nor written.
    """
    groups = dense.size(1)
    per = (rows // 128) * ((groups + 3) // 4) * 512
    for row, part in hl.tile([dense.size(0), groups], block_size=[1, 32]):
        r = row.begin
        expert = r // rows
        local = r % rows
        count = counts[expert]
        live = local < count
        address = hl.load(
            ptrs, [edges[expert].to(torch.int64) + local], extra_mask=live
        )
        present = live & (address != 0)
        word = present & (address % 4 == 0)
        half = present & (address % 4 != 0)
        peer = hl.stacktensor_like(words, address.to(torch.uint64))
        odd = hl.stacktensor_like(halves, address.to(torch.uint64))
        quarter = hl.arange(4)
        first = (part.index[:, None] * 4 + quarter[None, :]) * 4
        # A thread issues its loads before it uses one: four words of a
        # word-aligned row, or their eight halves of a row that is only
        # two-byte aligned.
        w0 = hl.load(peer, [first], extra_mask=word)
        w1 = hl.load(peer, [first + 1], extra_mask=word)
        w2 = hl.load(peer, [first + 2], extra_mask=word)
        w3 = hl.load(peer, [first + 3], extra_mask=word)
        l0 = hl.load(odd, [2 * first], extra_mask=half)
        h0 = hl.load(odd, [2 * first + 1], extra_mask=half)
        l1 = hl.load(odd, [2 * first + 2], extra_mask=half)
        h1 = hl.load(odd, [2 * first + 3], extra_mask=half)
        l2 = hl.load(odd, [2 * first + 4], extra_mask=half)
        h2 = hl.load(odd, [2 * first + 5], extra_mask=half)
        l3 = hl.load(odd, [2 * first + 6], extra_mask=half)
        h3 = hl.load(odd, [2 * first + 7], extra_mask=half)
        w0 = w0 | _halves_word(l0, h0)
        w1 = w1 | _halves_word(l1, h1)
        w2 = w2 | _halves_word(l2, h2)
        w3 = w3 | _halves_word(l3, h3)
        if (local // 128) * 128 < count:
            dense[r, part, :, 0] = w0
            dense[r, part, :, 1] = w1
            dense[r, part, :, 2] = w2
            dense[r, part, :, 3] = w3
            v0, v1 = _bf16_pair(w0)
            v2, v3 = _bf16_pair(w1)
            v4, v5 = _bf16_pair(w2)
            v6, v7 = _bf16_pair(w3)
            values = (v0, v1, v2, v3, v4, v5, v6, v7)
            scale, inv = _mx_scale_inverse(_peak(values).amax(dim=1))
            q[r, part, :, 0] = _payload_word(values, 0, inv[:, None])
            q[r, part, :, 1] = _payload_word(values, 1, inv[:, None])
            at = expert * per + _atom_offset(local, part.index, groups)
            hl.store(atoms, [at], scale)


# The column kernels give the 32 slab rows of a group to four threads per
# pair of features: each thread holds eight rows of both features as words
# of two BF16 values, a feature's peak is the largest of the four, and a
# thread writes its sixteen E4M3 bytes.


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def save_columns_words(x, arena, scales, q_offset, sf_offset, edges, counts):
    """Quantize 32 slab rows per feature into a planner field: the operand a
    weight gradient copies back with ``read_columns_words``.

    ``x`` is the BF16 slab as words of two values, ``[E, rows, words]``, zero
    in every padding row of a live atom. ``arena`` and ``scales`` are the
    planner arena as words and as bytes. The planner sizes the field at
    ``q_offset`` for E4M3 ``[rows of the rank, features]`` and the field at
    ``sf_offset`` for the scales of ``[features, rows of the rank / 32]`` in
    128-by-4 atoms. Only this structure reads them back, so each expert's
    part of both holds the weight gradient's own layout, the experts back to
    back: E4M3 ``[features, count]`` as words of four rows, and the scale
    atoms of ``[features, count / 32]``.
    """
    experts, rows, words = x.size()
    flat = x.reshape(-1)
    groups = rows // 32
    for batch, col in hl.tile([experts * groups, words], block_size=[1, 32]):
        expert = batch.begin // groups
        group = batch.begin % groups
        count = counts[expert].to(torch.int64)
        if (group // 4) * 128 < count:
            part = hl.arange(4)
            first = group * 32 + part[None, :] * 8
            c = col.index[:, None]
            line = (expert * rows + first) * words + c
            w0 = hl.load(flat, [line])
            w1 = hl.load(flat, [line + words])
            w2 = hl.load(flat, [line + 2 * words])
            w3 = hl.load(flat, [line + 3 * words])
            w4 = hl.load(flat, [line + 4 * words])
            w5 = hl.load(flat, [line + 5 * words])
            w6 = hl.load(flat, [line + 6 * words])
            w7 = hl.load(flat, [line + 7 * words])
            a0, b0 = _bf16_pair(w0)
            a1, b1 = _bf16_pair(w1)
            a2, b2 = _bf16_pair(w2)
            a3, b3 = _bf16_pair(w3)
            a4, b4 = _bf16_pair(w4)
            a5, b5 = _bf16_pair(w5)
            a6, b6 = _bf16_pair(w6)
            a7, b7 = _bf16_pair(w7)
            even = (a0, a1, a2, a3, a4, a5, a6, a7)
            odd = (b0, b1, b2, b3, b4, b5, b6, b7)
            se, ie = _mx_scale_inverse(_peak(even).amax(dim=1))
            so, io = _mx_scale_inverse(_peak(odd).amax(dim=1))
            start = edges[expert].to(torch.int64)
            quads = count // 4
            at = (
                q_offset[0].to(torch.int64) // 4
                + start * (words // 2)
                + 2 * c * quads
                + first // 4
            )
            hl.store(arena, [at], _payload_word(even, 0, ie[:, None]))
            hl.store(arena, [at + 1], _payload_word(even, 1, ie[:, None]))
            hl.store(arena, [at + quads], _payload_word(odd, 0, io[:, None]))
            hl.store(arena, [at + quads + 1], _payload_word(odd, 1, io[:, None]))
            feature = 2 * col.index.to(torch.int64)
            base = sf_offset[0].to(torch.int64) + (words // 64) * (start // 128) * 512
            hl.store(scales, [base + _atom_offset(feature, group, count // 32)], se)
            hl.store(scales, [base + _atom_offset(feature + 1, group, count // 32)], so)


# The tile kernels quantize a value once for both of its operands. A warp
# holds 32 slab rows by 32 features: thread (a, b) of its 4 by 8 has eight
# consecutive rows of four consecutive features, one packet of four BF16
# values a row. A row's peak over its 32 features is the largest of the
# warp's eight threads with those rows, a feature's peak over its 32 rows the
# largest of the four threads with that feature; the thread writes its four
# bytes of each row as a word and its eight bytes of each feature as a packet.


def _eight(flat, base, step):
    """Eight packets a thread loads before it uses one: one of each row."""
    return (
        hl.load(flat, [base]),
        hl.load(flat, [base + step]),
        hl.load(flat, [base + 2 * step]),
        hl.load(flat, [base + 3 * step]),
        hl.load(flat, [base + 4 * step]),
        hl.load(flat, [base + 5 * step]),
        hl.load(flat, [base + 6 * step]),
        hl.load(flat, [base + 7 * step]),
    )


def _low(packet):
    """The first two BF16 values of a packet, as a word."""
    return packet.to(torch.int32)


def _high(packet):
    """The last two BF16 values of a packet, as a word."""
    return (packet >> 32).to(torch.int32)


def _payload_packet(values, inv):
    """Eight consecutive E4M3 bytes as one little-endian packet."""
    low = _payload_word(values, 0, inv).to(torch.int64) & 0xFFFFFFFF
    return low | (_payload_word(values, 1, inv).to(torch.int64) << 32)


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=helion.Config(block_sizes=[]),
)
def gate_quant_tiles(
    xy,
    q,
    atoms,
    counts,
    arena,
    scales,
    h1_bytes,
    q_offset,
    sf_offset,
    rows: hl.constexpr,
    live: hl.constexpr,
    clamped: hl.constexpr,
    alpha: hl.constexpr,
    limit: hl.constexpr,
    situ: hl.constexpr,
    gate_beta: hl.constexpr,
    up_beta: hl.constexpr,
    gate_factors=None,
    up_factors=None,
):
    """Gate the rounded W13 rows of every live atom once and quantize the
    FP32 product both along its features (W2's operand) and along the slab
    rows (the planner's saved operand); publish the H1 rows it read.

    ``xy`` is the BF16 gate and up halves of the slab as packets of four
    values, ``[E * rows, 2, F / 4]``, or None when W13 stored its rows in
    the planner's H1 field (``mxfp8_batched_w13_rows_at``): the rows are
    then read there and nothing is published. ``q`` is the E4M3 rows as
    words of four,
    ``[E * rows, F / 4]``, and ``atoms`` their scale atoms. ``arena`` and
    ``scales`` are the planner arena as packets and as bytes: the H1 field at
    ``h1_bytes`` takes each expert's rows behind those of the experts in
    front of it, and the column fields at ``q_offset`` and ``sf_offset`` what
    ``save_columns_words`` writes. The grid is the ``live`` rows that the
    atoms of all experts can hold, laid end to end as ``counts`` gives them
    (whole atoms): a block finds its expert there, and rows past their total
    are neither read nor written. ``gate_factors`` (and ``up_factors`` for
    SiTU) are the tables of ``fill_gate_factors`` as entries of both
    factors: with them the gate loads what it evaluates without.
    """
    experts = counts.numel()
    line = q.size(1)
    cgroups = line // 8
    if xy is not None:
        flat = xy.reshape(-1)
    # A dimension of their own for the eight rows of a thread: its stores
    # into one tensor are then apart, and need no barrier between them.
    out = q.reshape(experts * rows // 8, 8, line)
    cells = atoms.reshape(experts * (rows // 128) * (cgroups // 4), 4, 8, 4, 4)
    for tile in hl.tile(live // 32 * cgroups, block_size=4):
        first = tile.begin // cgroups * 32
        expert, start, count, total = _live_group(counts, first)
        g = (first - start) // 32
        if first < total:
            options = (clamped, alpha, limit, situ, gate_beta, up_beta)
            group = tile.index % cgroups
            quarter = hl.arange(4)
            eighth = hl.arange(8)
            c = group[:, None, None]
            a = quarter[None, :, None]
            b = eighth[None, None, :]
            row = g * 32 + 8 * a
            packet = c * 8 + b
            if xy is None:
                # The H1 rows in the planner's field: each expert's behind
                # those of the experts in front of it.
                source = (
                    h1_bytes[0].to(torch.int64) // 8
                    + (start + row) * (2 * line)
                    + packet
                )
                gates = _eight(arena, source, 2 * line)
                ups = _eight(arena, source + line, 2 * line)
            else:
                source = (expert * rows + row) * (2 * line) + packet
                gates = _eight(flat, source, 2 * line)
                ups = _eight(flat, source + line, 2 * line)
            p00, p01 = _products(
                _low(gates[0]), _low(ups[0]), gate_factors, up_factors, *options
            )
            p02, p03 = _products(
                _high(gates[0]), _high(ups[0]), gate_factors, up_factors, *options
            )
            p10, p11 = _products(
                _low(gates[1]), _low(ups[1]), gate_factors, up_factors, *options
            )
            p12, p13 = _products(
                _high(gates[1]), _high(ups[1]), gate_factors, up_factors, *options
            )
            p20, p21 = _products(
                _low(gates[2]), _low(ups[2]), gate_factors, up_factors, *options
            )
            p22, p23 = _products(
                _high(gates[2]), _high(ups[2]), gate_factors, up_factors, *options
            )
            p30, p31 = _products(
                _low(gates[3]), _low(ups[3]), gate_factors, up_factors, *options
            )
            p32, p33 = _products(
                _high(gates[3]), _high(ups[3]), gate_factors, up_factors, *options
            )
            p40, p41 = _products(
                _low(gates[4]), _low(ups[4]), gate_factors, up_factors, *options
            )
            p42, p43 = _products(
                _high(gates[4]), _high(ups[4]), gate_factors, up_factors, *options
            )
            p50, p51 = _products(
                _low(gates[5]), _low(ups[5]), gate_factors, up_factors, *options
            )
            p52, p53 = _products(
                _high(gates[5]), _high(ups[5]), gate_factors, up_factors, *options
            )
            p60, p61 = _products(
                _low(gates[6]), _low(ups[6]), gate_factors, up_factors, *options
            )
            p62, p63 = _products(
                _high(gates[6]), _high(ups[6]), gate_factors, up_factors, *options
            )
            p70, p71 = _products(
                _low(gates[7]), _low(ups[7]), gate_factors, up_factors, *options
            )
            p72, p73 = _products(
                _high(gates[7]), _high(ups[7]), gate_factors, up_factors, *options
            )
            across = (
                (p00, p01, p02, p03),
                (p10, p11, p12, p13),
                (p20, p21, p22, p23),
                (p30, p31, p32, p33),
                (p40, p41, p42, p43),
                (p50, p51, p52, p53),
                (p60, p61, p62, p63),
                (p70, p71, p72, p73),
            )
            down = (
                (p00, p10, p20, p30, p40, p50, p60, p70),
                (p01, p11, p21, p31, p41, p51, p61, p71),
                (p02, p12, p22, p32, p42, p52, p62, p72),
                (p03, p13, p23, p33, p43, p53, p63, p73),
            )
            # W2's operand: four bytes of each of the thread's eight rows.
            block = (expert * rows + g * 32) // 8 + a
            cell = (
                expert * (rows // 128) * (cgroups // 4)
                + (g // 4) * (cgroups // 4)
                + group[:, None] // 4
            )
            for j in hl.static_range(8):
                code, inv = _mx_scale_inverse(_peak(across[j]).amax(dim=2))
                hl.store(
                    out,
                    [block, j + 0 * packet, packet],
                    _payload_word(across[j], 0, inv[:, :, None]),
                )
                hl.store(
                    cells,
                    [
                        cell,
                        quarter[None, :],
                        j + 0 * cell,
                        g % 4 + 0 * cell,
                        group[:, None] % 4,
                    ],
                    code,
                )
            # The saved operand: eight bytes of each of the thread's four
            # features, in the planner's column fields.
            eighths = count // 8
            feature = c * 32 + 4 * b
            saved = (
                q_offset[0].to(torch.int64) // 8
                + start * (line // 2)
                + feature * eighths
                + g * 4
                + a
            )
            sbase = sf_offset[0].to(torch.int64) + (line // 32) * (start // 128) * 512
            for i in hl.static_range(4):
                code, inv = _mx_scale_inverse(_peak(down[i]).amax(dim=1))
                hl.store(
                    arena,
                    [saved + i * eighths],
                    _payload_packet(down[i], inv[:, None, :]),
                )
                hl.store(
                    scales,
                    [
                        sbase
                        + _atom_offset(
                            group[:, None] * 32 + 4 * eighth[None, :] + i,
                            g,
                            count // 32,
                        )
                    ],
                    code,
                )
            if xy is not None:
                # The H1 rows the derivative reads back.
                kept = (
                    h1_bytes[0].to(torch.int64) // 8
                    + (start + row) * (2 * line)
                    + packet
                )
                for j in hl.static_range(8):
                    hl.store(arena, [kept + j * (2 * line)], gates[j])
                    hl.store(arena, [kept + j * (2 * line) + line], ups[j])


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=helion.Config(block_sizes=[]),
)
def gate_derivative_quant_tiles(
    arena,
    h1_bytes,
    dz,
    counts,
    q,
    atoms,
    cq,
    catoms,
    rows: hl.constexpr,
    live: hl.constexpr,
    clamped: hl.constexpr,
    alpha: hl.constexpr,
    limit: hl.constexpr,
    situ: hl.constexpr,
    gate_beta: hl.constexpr,
    up_beta: hl.constexpr,
    gate_factors=None,
    up_factors=None,
):
    """Differentiate the gate once from the planner's H1 rows and the slab's
    dH2 rows of every live atom and quantize both FP32 derivatives along
    their features (the input gradient's operand) and along the slab rows
    (the weight gradient's).

    ``arena`` is the planner arena as packets of four BF16 values, the saved
    H1 of each expert behind the rows of those in front of it in the field
    at ``h1_bytes``; ``dz`` the gradient slab as packets,
    ``[E * rows, F / 4]``. ``q`` is the E4M3 rows as words of four,
    ``[E * rows, 2 * F / 4]`` (the gate derivatives of a row, then its up
    derivatives) with scale atoms ``atoms``; ``cq`` the E4M3 columns as
    packets of eight rows, ``[E, 2 * F, rows / 8]``, with scale atoms
    ``catoms``. The grid is ``gate_quant_tiles``'s: an atom at or past its
    expert's count is neither read nor written, and the factor tables are
    that kernel's.
    """
    experts = counts.numel()
    line = dz.size(1)
    cgroups = line // 8
    rgroups = rows // 32
    below = dz.reshape(-1)
    # Dimensions of their own for the rows, features and halves of a thread:
    # its stores into one tensor are then apart, and need no barrier.
    out = q.reshape(experts * rows // 8, 8, 2, line)
    cells = atoms.reshape(experts * (rows // 128), 2, cgroups // 4, 4, 8, 4, 4)
    columns = cq.reshape(experts, 2, line, 4, rows // 8)
    marks = catoms.reshape(experts, 2, cgroups // 4, rgroups // 4, 8, 4, 4, 4)
    for tile in hl.tile(live // 32 * cgroups, block_size=4):
        first = tile.begin // cgroups * 32
        expert, start, count, total = _live_group(counts, first)
        g = (first - start) // 32
        if first < total:
            options = (clamped, alpha, limit, situ, gate_beta, up_beta)
            group = tile.index % cgroups
            quarter = hl.arange(4)
            eighth = hl.arange(8)
            c = group[:, None, None]
            a = quarter[None, :, None]
            b = eighth[None, None, :]
            row = g * 32 + 8 * a
            packet = c * 8 + b
            source = (
                h1_bytes[0].to(torch.int64) // 8 + (start + row) * (2 * line) + packet
            )
            xs = _eight(arena, source, 2 * line)
            ys = _eight(arena, source + line, 2 * line)
            zs = _eight(below, (expert * rows + row) * line + packet, line)
            x00, x01, y00, y01 = _gradients(
                _low(xs[0]),
                _low(ys[0]),
                _low(zs[0]),
                gate_factors,
                up_factors,
                *options,
            )
            x02, x03, y02, y03 = _gradients(
                _high(xs[0]),
                _high(ys[0]),
                _high(zs[0]),
                gate_factors,
                up_factors,
                *options,
            )
            x10, x11, y10, y11 = _gradients(
                _low(xs[1]),
                _low(ys[1]),
                _low(zs[1]),
                gate_factors,
                up_factors,
                *options,
            )
            x12, x13, y12, y13 = _gradients(
                _high(xs[1]),
                _high(ys[1]),
                _high(zs[1]),
                gate_factors,
                up_factors,
                *options,
            )
            x20, x21, y20, y21 = _gradients(
                _low(xs[2]),
                _low(ys[2]),
                _low(zs[2]),
                gate_factors,
                up_factors,
                *options,
            )
            x22, x23, y22, y23 = _gradients(
                _high(xs[2]),
                _high(ys[2]),
                _high(zs[2]),
                gate_factors,
                up_factors,
                *options,
            )
            x30, x31, y30, y31 = _gradients(
                _low(xs[3]),
                _low(ys[3]),
                _low(zs[3]),
                gate_factors,
                up_factors,
                *options,
            )
            x32, x33, y32, y33 = _gradients(
                _high(xs[3]),
                _high(ys[3]),
                _high(zs[3]),
                gate_factors,
                up_factors,
                *options,
            )
            x40, x41, y40, y41 = _gradients(
                _low(xs[4]),
                _low(ys[4]),
                _low(zs[4]),
                gate_factors,
                up_factors,
                *options,
            )
            x42, x43, y42, y43 = _gradients(
                _high(xs[4]),
                _high(ys[4]),
                _high(zs[4]),
                gate_factors,
                up_factors,
                *options,
            )
            x50, x51, y50, y51 = _gradients(
                _low(xs[5]),
                _low(ys[5]),
                _low(zs[5]),
                gate_factors,
                up_factors,
                *options,
            )
            x52, x53, y52, y53 = _gradients(
                _high(xs[5]),
                _high(ys[5]),
                _high(zs[5]),
                gate_factors,
                up_factors,
                *options,
            )
            x60, x61, y60, y61 = _gradients(
                _low(xs[6]),
                _low(ys[6]),
                _low(zs[6]),
                gate_factors,
                up_factors,
                *options,
            )
            x62, x63, y62, y63 = _gradients(
                _high(xs[6]),
                _high(ys[6]),
                _high(zs[6]),
                gate_factors,
                up_factors,
                *options,
            )
            x70, x71, y70, y71 = _gradients(
                _low(xs[7]),
                _low(ys[7]),
                _low(zs[7]),
                gate_factors,
                up_factors,
                *options,
            )
            x72, x73, y72, y73 = _gradients(
                _high(xs[7]),
                _high(ys[7]),
                _high(zs[7]),
                gate_factors,
                up_factors,
                *options,
            )
            across_x = (
                (x00, x01, x02, x03),
                (x10, x11, x12, x13),
                (x20, x21, x22, x23),
                (x30, x31, x32, x33),
                (x40, x41, x42, x43),
                (x50, x51, x52, x53),
                (x60, x61, x62, x63),
                (x70, x71, x72, x73),
            )
            down_x = (
                (x00, x10, x20, x30, x40, x50, x60, x70),
                (x01, x11, x21, x31, x41, x51, x61, x71),
                (x02, x12, x22, x32, x42, x52, x62, x72),
                (x03, x13, x23, x33, x43, x53, x63, x73),
            )
            across_y = (
                (y00, y01, y02, y03),
                (y10, y11, y12, y13),
                (y20, y21, y22, y23),
                (y30, y31, y32, y33),
                (y40, y41, y42, y43),
                (y50, y51, y52, y53),
                (y60, y61, y62, y63),
                (y70, y71, y72, y73),
            )
            down_y = (
                (y00, y10, y20, y30, y40, y50, y60, y70),
                (y01, y11, y21, y31, y41, y51, y61, y71),
                (y02, y12, y22, y32, y42, y52, y62, y72),
                (y03, y13, y23, y33, y43, y53, y63, y73),
            )
            # The input gradient's operand: four bytes of each of the thread's
            # eight rows, in each half.
            block = (expert * rows + g * 32) // 8 + a
            atom = expert * (rows // 128) + g // 4 + 0 * group[:, None]
            for j in hl.static_range(8):
                code, inv = _mx_scale_inverse(_peak(across_x[j]).amax(dim=2))
                hl.store(
                    out,
                    [block, j + 0 * packet, 0 + 0 * packet, packet],
                    _payload_word(across_x[j], 0, inv[:, :, None]),
                )
                hl.store(
                    cells,
                    [
                        atom,
                        0 + 0 * atom,
                        group[:, None] // 4,
                        quarter[None, :],
                        j + 0 * atom,
                        g % 4 + 0 * atom,
                        group[:, None] % 4,
                    ],
                    code,
                )
                code, inv = _mx_scale_inverse(_peak(across_y[j]).amax(dim=2))
                hl.store(
                    out,
                    [block, j + 0 * packet, 1 + 0 * packet, packet],
                    _payload_word(across_y[j], 0, inv[:, :, None]),
                )
                hl.store(
                    cells,
                    [
                        atom,
                        1 + 0 * atom,
                        group[:, None] // 4,
                        quarter[None, :],
                        j + 0 * atom,
                        g % 4 + 0 * atom,
                        group[:, None] % 4,
                    ],
                    code,
                )
            # The weight gradient's operand: eight bytes of each of the
            # thread's four features, in each half.
            batch = expert + 0 * packet
            mark = expert + 0 * group[:, None]
            for i in hl.static_range(4):
                code, inv = _mx_scale_inverse(_peak(down_x[i]).amax(dim=1))
                hl.store(
                    columns,
                    [batch, 0 + 0 * packet, packet, i + 0 * packet, g * 4 + a],
                    _payload_packet(down_x[i], inv[:, None, :]),
                )
                hl.store(
                    marks,
                    [
                        mark,
                        0 + 0 * mark,
                        group[:, None] // 4,
                        g // 4 + 0 * mark,
                        eighth[None, :],
                        i + 0 * mark,
                        group[:, None] % 4,
                        g % 4 + 0 * mark,
                    ],
                    code,
                )
                code, inv = _mx_scale_inverse(_peak(down_y[i]).amax(dim=1))
                hl.store(
                    columns,
                    [batch, 1 + 0 * packet, packet, i + 0 * packet, g * 4 + a],
                    _payload_packet(down_y[i], inv[:, None, :]),
                )
                hl.store(
                    marks,
                    [
                        mark,
                        1 + 0 * mark,
                        group[:, None] // 4,
                        g // 4 + 0 * mark,
                        eighth[None, :],
                        i + 0 * mark,
                        group[:, None] % 4,
                        g % 4 + 0 * mark,
                    ],
                    code,
                )


# The same two gathers with sixteen bytes a transaction. A row that comes
# from the peer crosses the link in transactions, and one of sixteen bytes
# costs what one of eight does: thread (a, b) of a warp's 8 by 4 holds four
# consecutive rows of eight consecutive features, one transaction a row, read
# at the address the router's pointer table has for the row. The warp's tile,
# the peaks and the bytes written are those of the kernels above: a row's
# peak is the largest of the four threads with that row, a feature's the
# largest of the eight threads with that feature; a thread writes its eight
# bytes of each row as a packet and its four bytes of each feature as a word.
_PAIR_LOAD = (
    "{ .reg .pred p; setp.ne.u64 p, $2, 0; "
    "@p ld.global.v2.u64 {$0, $1}, [$3]; "
    "@!p mov.u64 $0, 0; @!p mov.u64 $1, 0; }"
)


def _pointer_pair(ptrs, row, offset, ok=None):
    """Sixteen bytes of the source row of slab row ``row``, ``offset`` bytes
    into it, in one transaction: two packets of four BF16 values, zero for a
    row whose pointer is null (and where ``ok`` is false). Every source row
    is sixteen-byte aligned."""
    address = hl.load(ptrs, [row], extra_mask=ok)
    return hl.inline_asm_elementwise(
        _PAIR_LOAD,
        "=l,=l,l,l",
        [address, address + offset],
        (torch.int64, torch.int64),
        True,
        1,
    )


def _rows_first(block, tiles):
    """The first row and the block of four feature groups of block ``block``
    of a pointer gather, whose grid walks the rows first.

    The rows a rank sends an expert lie in one run of its slab, so blocks
    that walked the features first would read the peer's rows in bursts, one
    an expert, with the link idle while the rank's own rows are read
    between them. Consecutive blocks take the same feature groups of
    consecutive row tiles instead: the blocks in flight at any moment then
    hold rows of every expert and of both ranks, and the link carries rows
    for the whole launch.
    """
    return block % tiles * 32, block // tiles


# The grid of a pointer gather is a grid of workers: block w of ``workers``
# takes the gather's blocks w, w + workers, ... in turn. Its launch then
# holds ``workers`` of the device's block slots for its whole time, with no
# block waiting to be dispatched, so what a second stream issues beside it
# starts at once. The gather waits for the rows of the peer; the conversions
# of a call's weights and the readers of the planner's columns move local
# bytes, and run under that wait (Dist-MoE's driver issues them).
#
# What runs beside the gather needs registers on the SMs the workers hold. A
# launch bound keeps a worker's block at a sixth of an SM's registers (80 a
# thread of 128; unbounded, the workers' loop takes 128 and four blocks fill
# the SM), and Dist-MoE's host code sizes the grid to some of the six. The bound
# is an override of the gathers' settings as well: a search times a gather
# alone, where registers no other kernel wants cost nothing.
GATHER_RESIDENT_BLOCKS = 6


def _resident(kernel):
    """``kernel`` under the launch bound of a gather's workers, in its config
    and in every candidate of its search."""
    bound = {"cute_min_blocks_per_mp": GATHER_RESIDENT_BLOCKS}
    (config,) = kernel.configs
    return helion.kernel(
        kernel.fn,
        config=helion.Config.from_dict({**config.config, **bound}),
        settings=kernel.settings.copy(
            autotune_config_overrides={
                **kernel.settings.autotune_config_overrides,
                **bound,
            }
        ),
    )


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def gather_save_pairs(
    ptrs,
    q,
    atoms,
    counts,
    arena,
    scales,
    q_offset,
    sf_offset,
    rows: hl.constexpr,
    live: hl.constexpr,
    workers: hl.constexpr,
):
    """``gather_save_tiles`` through the router's pointer table.

    ``ptrs`` holds the address of the BF16 source row of every row of the
    experts' live atoms, laid end to end (null for the padding of a live
    atom). ``q`` is the E4M3 rows as packets of eight, ``[E * rows, D / 8]``;
    ``arena`` the planner arena as words of four bytes and ``scales`` as
    bytes. The grid holds ``workers`` blocks that take ``gate_quant_tiles``'s
    tiles in turn, walked along the rows first (``_rows_first``).
    """
    experts = counts.numel()
    line = q.size(1)
    cgroups = line // 4
    # A dimension of their own for the four rows of a thread: its stores
    # into one tensor are then apart, and need no barrier between them.
    out = q.reshape(experts * rows // 4, 4, line)
    cells = atoms.reshape(experts * (rows // 128) * (cgroups // 4), 8, 4, 4, 4)
    tiles = live // 32
    blocks = tiles * cgroups // 4
    for tile in hl.tile(workers * 4, block_size=4):
        # Worker w takes blocks w, w + workers, ...: every thread masks its
        # loads and stores past the last block and past the live rows.
        for step in hl.grid(-(-blocks // workers)):
            index = tile.begin // 4 + step * workers
            first, across_tiles = _rows_first(index, tiles)
            expert, start, count, total = _live_group(counts, first)
            g = (first - start) // 32
            ok = (index < blocks) & (first < total)
            group = across_tiles * 4 + tile.index % 4
            eighth = hl.arange(8)
            quarter = hl.arange(4)
            c = group[:, None, None]
            a = eighth[None, :, None]
            b = quarter[None, None, :]
            packet = c * 4 + b
            # A thread issues its loads before it uses one.
            at = first + 4 * a + 0 * packet
            offset = packet * 16
            l0, h0 = _pointer_pair(ptrs, at, offset, ok)
            l1, h1 = _pointer_pair(ptrs, at + 1, offset, ok)
            l2, h2 = _pointer_pair(ptrs, at + 2, offset, ok)
            l3, h3 = _pointer_pair(ptrs, at + 3, offset, ok)
            v00, v01 = _bf16_pair(_low(l0))
            v02, v03 = _bf16_pair(_high(l0))
            v04, v05 = _bf16_pair(_low(h0))
            v06, v07 = _bf16_pair(_high(h0))
            v10, v11 = _bf16_pair(_low(l1))
            v12, v13 = _bf16_pair(_high(l1))
            v14, v15 = _bf16_pair(_low(h1))
            v16, v17 = _bf16_pair(_high(h1))
            v20, v21 = _bf16_pair(_low(l2))
            v22, v23 = _bf16_pair(_high(l2))
            v24, v25 = _bf16_pair(_low(h2))
            v26, v27 = _bf16_pair(_high(h2))
            v30, v31 = _bf16_pair(_low(l3))
            v32, v33 = _bf16_pair(_high(l3))
            v34, v35 = _bf16_pair(_low(h3))
            v36, v37 = _bf16_pair(_high(h3))
            across = (
                (v00, v01, v02, v03, v04, v05, v06, v07),
                (v10, v11, v12, v13, v14, v15, v16, v17),
                (v20, v21, v22, v23, v24, v25, v26, v27),
                (v30, v31, v32, v33, v34, v35, v36, v37),
            )
            down = (
                (v00, v10, v20, v30),
                (v01, v11, v21, v31),
                (v02, v12, v22, v32),
                (v03, v13, v23, v33),
                (v04, v14, v24, v34),
                (v05, v15, v25, v35),
                (v06, v16, v26, v36),
                (v07, v17, v27, v37),
            )
            # The projection's operand: eight bytes of each of the thread's
            # four rows.
            block = (expert * rows + g * 32) // 4 + a
            cell = (
                expert * (rows // 128) * (cgroups // 4)
                + (g // 4) * (cgroups // 4)
                + group[:, None] // 4
            )
            for j in hl.static_range(4):
                code, inv = _mx_scale_inverse(_peak(across[j]).amax(dim=2))
                hl.store(
                    out,
                    [block, j + 0 * packet, packet],
                    _payload_packet(across[j], inv[:, :, None]),
                    extra_mask=ok,
                )
                hl.store(
                    cells,
                    [
                        cell,
                        eighth[None, :],
                        j + 0 * cell,
                        g % 4 + 0 * cell,
                        group[:, None] % 4,
                    ],
                    code,
                    extra_mask=ok,
                )
            # The saved operand: four bytes of each of the thread's eight
            # features, in the planner's column fields.
            quarters = count // 4
            feature = c * 32 + 8 * b
            saved = (
                q_offset[0].to(torch.int64) // 4
                + start * (2 * line)
                + feature * quarters
                + g * 8
                + a
            )
            sbase = sf_offset[0].to(torch.int64) + (line // 16) * (start // 128) * 512
            for i in hl.static_range(8):
                code, inv = _mx_scale_inverse(_peak(down[i]).amax(dim=1))
                hl.store(
                    arena,
                    [saved + i * quarters],
                    _payload_word(down[i], 0, inv[:, None, :]),
                    extra_mask=ok,
                )
                hl.store(
                    scales,
                    [
                        sbase
                        + _atom_offset(
                            group[:, None] * 32 + 8 * quarter[None, :] + i,
                            g,
                            count // 32,
                        )
                    ],
                    code,
                    extra_mask=ok,
                )


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def gather_quant_pairs(
    ptrs,
    counts,
    q,
    atoms,
    cq,
    catoms,
    rows: hl.constexpr,
    live: hl.constexpr,
    workers: hl.constexpr,
):
    """``gather_quant_tiles`` through the router's pointer table.

    ``ptrs`` and the row operand are ``gather_save_pairs``'s. ``cq`` is the
    E4M3 columns as words of four rows, ``[E, D, rows / 4]``, with scale
    atoms ``catoms``. The grid is ``gather_save_pairs``'s.
    """
    experts = counts.numel()
    line = q.size(1)
    cgroups = line // 4
    rgroups = rows // 32
    # Dimensions of their own for the rows and features of a thread: its
    # stores into one tensor are then apart, and need no barrier.
    out = q.reshape(experts * rows // 4, 4, line)
    cells = atoms.reshape(experts * (rows // 128) * (cgroups // 4), 8, 4, 4, 4)
    columns = cq.reshape(experts, line, 8, rows // 4)
    marks = catoms.reshape(experts, cgroups // 4, rgroups // 4, 4, 8, 4, 4)
    tiles = live // 32
    blocks = tiles * cgroups // 4
    for tile in hl.tile(workers * 4, block_size=4):
        # Worker w takes blocks w, w + workers, ...: every thread masks its
        # loads and stores past the last block and past the live rows.
        for step in hl.grid(-(-blocks // workers)):
            index = tile.begin // 4 + step * workers
            first, across_tiles = _rows_first(index, tiles)
            expert, start, count, total = _live_group(counts, first)
            g = (first - start) // 32
            ok = (index < blocks) & (first < total)
            group = across_tiles * 4 + tile.index % 4
            eighth = hl.arange(8)
            quarter = hl.arange(4)
            c = group[:, None, None]
            a = eighth[None, :, None]
            b = quarter[None, None, :]
            packet = c * 4 + b
            # A thread issues its loads before it uses one.
            at = first + 4 * a + 0 * packet
            offset = packet * 16
            l0, h0 = _pointer_pair(ptrs, at, offset, ok)
            l1, h1 = _pointer_pair(ptrs, at + 1, offset, ok)
            l2, h2 = _pointer_pair(ptrs, at + 2, offset, ok)
            l3, h3 = _pointer_pair(ptrs, at + 3, offset, ok)
            v00, v01 = _bf16_pair(_low(l0))
            v02, v03 = _bf16_pair(_high(l0))
            v04, v05 = _bf16_pair(_low(h0))
            v06, v07 = _bf16_pair(_high(h0))
            v10, v11 = _bf16_pair(_low(l1))
            v12, v13 = _bf16_pair(_high(l1))
            v14, v15 = _bf16_pair(_low(h1))
            v16, v17 = _bf16_pair(_high(h1))
            v20, v21 = _bf16_pair(_low(l2))
            v22, v23 = _bf16_pair(_high(l2))
            v24, v25 = _bf16_pair(_low(h2))
            v26, v27 = _bf16_pair(_high(h2))
            v30, v31 = _bf16_pair(_low(l3))
            v32, v33 = _bf16_pair(_high(l3))
            v34, v35 = _bf16_pair(_low(h3))
            v36, v37 = _bf16_pair(_high(h3))
            across = (
                (v00, v01, v02, v03, v04, v05, v06, v07),
                (v10, v11, v12, v13, v14, v15, v16, v17),
                (v20, v21, v22, v23, v24, v25, v26, v27),
                (v30, v31, v32, v33, v34, v35, v36, v37),
            )
            down = (
                (v00, v10, v20, v30),
                (v01, v11, v21, v31),
                (v02, v12, v22, v32),
                (v03, v13, v23, v33),
                (v04, v14, v24, v34),
                (v05, v15, v25, v35),
                (v06, v16, v26, v36),
                (v07, v17, v27, v37),
            )
            # The input gradient's operand: eight bytes of each of the
            # thread's four rows.
            block = (expert * rows + g * 32) // 4 + a
            cell = (
                expert * (rows // 128) * (cgroups // 4)
                + (g // 4) * (cgroups // 4)
                + group[:, None] // 4
            )
            for j in hl.static_range(4):
                code, inv = _mx_scale_inverse(_peak(across[j]).amax(dim=2))
                hl.store(
                    out,
                    [block, j + 0 * packet, packet],
                    _payload_packet(across[j], inv[:, :, None]),
                    extra_mask=ok,
                )
                hl.store(
                    cells,
                    [
                        cell,
                        eighth[None, :],
                        j + 0 * cell,
                        g % 4 + 0 * cell,
                        group[:, None] % 4,
                    ],
                    code,
                    extra_mask=ok,
                )
            # The weight gradient's operand: four bytes of each of the
            # thread's eight features.
            batch = expert + 0 * packet
            mark = expert + 0 * group[:, None]
            for i in hl.static_range(8):
                code, inv = _mx_scale_inverse(_peak(down[i]).amax(dim=1))
                hl.store(
                    columns,
                    [batch, packet, i + 0 * packet, g * 8 + a],
                    _payload_word(down[i], 0, inv[:, None, :]),
                    extra_mask=ok,
                )
                hl.store(
                    marks,
                    [
                        mark,
                        group[:, None] // 4,
                        g // 4 + 0 * mark,
                        quarter[None, :],
                        i + 0 * mark,
                        group[:, None] % 4,
                        g % 4 + 0 * mark,
                    ],
                    code,
                    extra_mask=ok,
                )


gather_save_pairs = _resident(gather_save_pairs)
gather_quant_pairs = _resident(gather_quant_pairs)


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(**_DIVIDED))
def mxfp8_batched_dgrad_rows(a, w, sa, sw, out, edges):
    """Contract each expert's gradient rows with the rows of its weight.

    ``w`` is the forward weight ``[E, N, K]`` read along ``N``: ``out[e, m,
    k] = sum_n a[e, m, n] * w[e, n, k]``, rounded once to BF16. ``sw`` holds
    the preparer's DGRAD scales, one byte per ``k`` and 32 values of ``n``.
    """
    groups = a.size(2) // 32
    for batch, m, n in hl.tile(
        (a.size(0), a.size(1), w.size(2)), block_size=(1, None, None)
    ):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _atom_offset(m.index[:, None], g[None, :], groups)]
        right = sw[e, _atom_offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", w[e, :, n], right, "e4m3")
        live = edges[e + 1] - edges[e]
        hl.store(
            out,
            [e, m, n],
            acc.to(torch.bfloat16),
            extra_mask=(m.index < live)[:, None],
        )
    return out


@helion.kernel(
    backend="cute", static_shapes=True, config=helion.Config(**_DIVIDED, **_PLACING)
)
def mxfp8_batched_dgrad_peer_rows(a, w, sa, sw, edges, routes, owners, dest0, dest1):
    """Contract each expert's gradient rows with the rows of its weight and
    place every row at the peer slot that owns it.

    The contraction is ``mxfp8_batched_dgrad_rows``'s; ``routes`` and
    ``owners`` are the chunk router's maps of the forward (row to peer slot
    and back), and the destinations both ranks' ``[slots, K]`` BF16 windows
    of the buffer the input gradients return through. A row without an
    owner (the padding of a live atom) is not stored.
    """
    groups = a.size(2) // 32
    for batch, m, n in hl.tile(
        (a.size(0), a.size(1), w.size(2)), block_size=(1, None, None)
    ):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _atom_offset(m.index[:, None], g[None, :], groups)]
        right = sw[e, _atom_offset(n.index[:, None], g[None, :], groups)]
        value = hl.dot_scaled(a[e, m, :], left, "e4m3", w[e, :, n], right, "e4m3").to(
            torch.bfloat16
        )
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        code = routes[e, m]
        slots = dest0.size(0)
        offset = code % slots
        tag = e * a.size(1) + m.index
        for peer in hl.static_range(2):
            dest = dest0 if peer == 0 else dest1
            belongs = (code // slots == peer) & (owners[peer, offset] == tag)
            hl.store(dest, [offset, n], value, extra_mask=live & belongs[:, None])
    return dest0, dest1


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(**_DIVIDED))
def mxfp8_batched_wgrad(a, b, sa, sb, out, whole, edges):
    """Contract two column-quantized operands over the live slab rows of
    each expert: ``out[e, m, n] = sum_r a[e, m, r] * b[e, n, r]``, rounded
    once to the destination's type.

    ``whole`` bounds the output rows of an expert (all of them) and
    ``edges`` its slab rows: both operands are taken in the 128-row atoms
    in front of the expert's count, the rest of its slab is not read, and
    an expert without rows contracts nothing and stores zeros.
    """
    groups = a.size(2) // 32
    for batch, m, n in hl.tile(
        (a.size(0), a.size(1), b.size(1)), block_size=(1, None, None)
    ):
        e = batch.begin
        g = hl.arange(groups)
        # The 128-row atom of every slab row and of every 32-row scale
        # group: an atom is taken when it begins before the expert's count.
        count = edges[e + 1] - edges[e]
        keep = (hl.arange(a.size(2)) // 128 * 128 < count)[None, :]
        kept = (g // 4 * 128 < count)[None, :]
        left = hl.load(
            sa,
            [e, _atom_offset(m.index[:, None], g[None, :], groups)],
            extra_mask=kept,
        )
        right = hl.load(
            sb,
            [e, _atom_offset(n.index[:, None], g[None, :], groups)],
            extra_mask=kept,
        )
        lhs = hl.load(a, [e, m, slice(None)], extra_mask=keep)
        rhs = hl.load(b, [e, n, slice(None)], extra_mask=keep)
        acc = hl.dot_scaled(lhs, left, "e4m3", rhs.T, right, "e4m3")
        live = whole[e + 1] - whole[e]
        hl.store(
            out,
            [e, m, n],
            acc.to(out.dtype),
            extra_mask=(m.index < live)[:, None],
        )
    return out
