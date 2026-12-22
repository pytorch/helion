# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Ordinary batched E4M3 W13, a gate that requantizes its product (in a row
kernel, or in W13's own epilogue on G8-ordered weights), and typed peer W2.

Every local expert is one batch of the same contraction: its rows are a slab
of whole 128-row scale atoms, the live prefix of a call is bounded on the
device, and both scale operands are read where the tensor cores take them,
one E8M0 byte per row and 32-element K group in 128-row by four-group atoms.
"""

from __future__ import annotations

import math

import helion
import helion.language as hl
import torch

from ..formats import SITU_GLU_GATE_BETA_DEFAULT
from ..formats import SITU_GLU_UP_BETA_DEFAULT
from ..formats import SWIGLU_CLAMP_ALPHA_DEFAULT
from ..formats import SWIGLU_CLAMP_LIMIT_DEFAULT
from .helion_blockscaled import _atom_offset
from .helion_blockscaled import _mx_scale_inverse
from .helion_blockscaled import _quant_mx_group
from .helion_blockscaled_activation import _activation_terms
from .helion_blockscaled_activation import _clamped_up

# Fixed configs chosen in the order a call runs the two projections (W13,
# W2, W13, ...: 88 + 44 MB of weights against a 100 MiB L2; run x1-sweep-b01,
# 280 configs, all bit-exact against torch). us per W13 + W2 pair at the
# upstream / large-batch shapes: 128-column tiles with four stages for both
# and no warp route 40.5 / about 100; these 35.1 / 73.1. W13 reads the shared
# activation rows half as often with 256 output columns; W2 keeps 128, a
# deeper ring, workers shared across the experts, and one placement lookup
# per warp. The native plan takes its tiles from the scaled keys; the block
# sizes are the ones the compiler's own seeds carry, so that each config
# declared here is one a search of the kernel starts from.
_W13_CONFIG = helion.Config(
    block_sizes=[32, 32],
    cute_scaled_mma=True,
    cute_scaled_prepare="fused",
    cute_scaled_tile_n=256,
    cute_scaled_tile_k=128,
    cute_scaled_stages=4,
    cute_scaled_cluster_m=1,
    cute_scaled_persistent=True,
)
# W13 on G8-ordered weights with the gate and its quantization in the
# epilogue: the lane that owns a row of a 64-column chunk gates its 32 pairs
# and encodes them, so a column tile is whole windows of 64 columns.
_W13_GATED_CONFIG = helion.Config(
    block_sizes=[1, 64],
    cute_scaled_mma=True,
    cute_scaled_prepare="fused",
    cute_scaled_tile_n=256,
    cute_scaled_tile_k=128,
    cute_scaled_stages=4,
    cute_scaled_cluster_m=1,
    cute_scaled_persistent=True,
    cute_scaled_epilogue_n=64,
)
_W2_CONFIG = helion.Config(
    block_sizes=[32, 32],
    cute_scaled_mma=True,
    cute_scaled_prepare="fused",
    cute_scaled_tile_n=128,
    cute_scaled_tile_k=128,
    cute_scaled_stages=6,
    cute_scaled_cluster_m=1,
    cute_scaled_persistent="shared",
    cute_scaled_warp_route=True,
)


def _bf16_pair(word):
    """Both BF16 values of a little-endian word, widened exactly to FP32."""
    return (word << 16).view(torch.float32), (word & -65536).view(torch.float32)


def _magnitude_bits(value):
    """The bits of ``abs(value)``. As integers they order like the
    magnitudes, with every NaN above the infinity."""
    return value.view(torch.int32) & 0x7FFFFFFF


def _peak(values):
    """The largest magnitude among the values one thread holds, a NaN counting
    as an infinity.

    It is taken over magnitude bits, two instructions a value, and the largest
    pattern is capped at the infinity.
    """
    peak = _magnitude_bits(values[0])
    for i in hl.static_range(len(values) - 1):
        peak = torch.maximum(peak, _magnitude_bits(values[i + 1]))
    return peak.clamp(max=0x7F800000).view(torch.float32)


def _payload_word(values, word, inv):
    """Four consecutive E4M3 bytes of a group as one little-endian word.

    The conversion takes two values at once and saturates the finite ones,
    which is ``clamp(-448, 448)`` before a conversion of each.
    """
    return hl.inline_asm_elementwise(
        "{ .reg .b16 lo, hi; "
        "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1; "
        "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3; "
        "mov.b32 $0, {lo, hi}; }",
        "=r,f,f,f,f",
        [
            values[4 * word] * inv,
            values[4 * word + 1] * inv,
            values[4 * word + 2] * inv,
            values[4 * word + 3] * inv,
        ],
        dtype=torch.int32,
        is_pure=True,
        pack=1,
    )


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def _quant_mx_route_words(
    x, q, s, ids, routing, header, peer_header=None, peer_routing=None
):
    """Publish every token row: its E4M3 wire payload and natural E8M0
    scales, its expert IDs, and with the first row the token count.

    ``x`` is the BF16 row as words of two values in quarters of a group,
    ``[T, groups, 4, 4]``, and ``q`` the payload as words of four,
    ``[T, groups, 4, 2]``. Four threads share a group of 32 values, as in
    the gate: each reads four words and writes two, and the group's peak is
    the largest of the four. Group ``k`` of a row also publishes its ID ``k``.

    Each call has at least one token. Token zero publishes the count.
    When supplied, peer_header and peer_routing receive a second copy of
    the token count and IDs in the same layout. The caller synchronizes
    both ranks before reading the copies.
    """
    groups = s.size(1)
    for token, part in hl.tile([s.size(0), groups], block_size=[1, 32]):
        t = token.begin
        # A thread issues its four loads before it uses one.
        w0, w1 = x[t, part, :, 0], x[t, part, :, 1]
        w2, w3 = x[t, part, :, 2], x[t, part, :, 3]
        v0, v1 = _bf16_pair(w0)
        v2, v3 = _bf16_pair(w1)
        v4, v5 = _bf16_pair(w2)
        v6, v7 = _bf16_pair(w3)
        values = (v0, v1, v2, v3, v4, v5, v6, v7)
        scale, inv = _mx_scale_inverse(_peak(values).amax(dim=1))
        q[t, part, :, 0] = _payload_word(values, 0, inv[:, None])
        q[t, part, :, 1] = _payload_word(values, 1, inv[:, None])
        s[t, part] = scale
        group = part.index
        for page in hl.static_range((ids.size(1) + groups - 1) // groups):
            k = group + page * groups
            live_id = k < ids.size(1)
            route = hl.load(ids, [t, k], extra_mask=live_id)
            if peer_routing is not None:
                hl.store(
                    peer_routing, [t, k], route.to(torch.int16), extra_mask=live_id
                )
            hl.store(routing, [t, k], route.to(torch.int16), extra_mask=live_id)
        if t == 0:
            if peer_header is not None:
                hl.store(
                    peer_header, [group], group * 0 + ids.size(0), extra_mask=group == 0
                )
            hl.store(header, [group], group * 0 + ids.size(0), extra_mask=group == 0)


def _spread_step(count):
    """An odd step coprime with ``count``, near ``count`` over the golden
    ratio while ``(count - 1) * step`` stays an int32: ``block * step % count``
    visits every row once, and any run of blocks spreads over all of them."""
    step = min(int(count * 0.6180339887), (2**31 - 1) // count) | 1
    # ``| 1`` rounds an even cap up past the bound; step back below it.
    if step * (count - 1) > 2**31 - 1:
        step -= 2
    while math.gcd(step, count) != 1:
        step -= 2
    return step


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def gather_peer_atoms(
    storage,
    template,
    ptrs,
    atom_rows,
    total: hl.constexpr,
    payload: hl.constexpr,
    scales: hl.constexpr,
):
    """Gather the word-aligned peer rows of every live atom into a payload
    plane and a plane of scale atoms.

    A wire row is ``payload`` words of E4M3 bytes and ``scales`` words of
    four consecutive E8M0 bytes each. Atom ``i`` of the router holds 128
    consecutive pointers and names the slab row its first one lands on; a
    padding row has no pointer and is cleared. One block moves one row: a
    thread carries four consecutive payload words, or one scale word to its
    place in the atom. The block is the threads a row's lanes fill, a fact of
    the wire row and not a tile to search: the config has no block size.

    The router lists an expert's rows rank by rank, so the rows of the other
    GPU come in long runs, and blocks that ran in row order would move
    local rows while the link idles and then wait on the link alone. The
    blocks take the rows in a spread order instead: rows of both kinds are
    in flight together for the whole launch.
    """
    packets = payload // 4
    lanes = packets + scales
    width = min(256, 1 << (lanes - 1).bit_length())
    count = atom_rows.numel() * 128
    step = _spread_step(count)
    for batch, tile in hl.tile([count, lanes], block_size=[1, width]):
        index = batch.begin * step % count
        base = atom_rows[index // 128]
        live = base >= 0
        row = base.to(torch.int64) + index % 128
        addr = hl.load(ptrs, [index], extra_mask=live)
        peer = hl.stacktensor_like(template, addr.to(torch.uint64))
        present = live & (addr != 0)
        lane = tile.index
        packet = lane < packets
        group = lane - packets
        scale = (lane >= packets) & (lane < lanes)
        # Every load of a thread before its first store: half the rows are
        # on the other GPU, and loads issued together overlap.
        first = lane * 4
        v0 = hl.load(peer, [first], extra_mask=present & packet)
        v1 = hl.load(peer, [first + 1], extra_mask=present & packet)
        v2 = hl.load(peer, [first + 2], extra_mask=present & packet)
        v3 = hl.load(peer, [first + 3], extra_mask=present & packet)
        vs = hl.load(peer, [payload + group], extra_mask=present & scale)
        at = row * payload + first
        hl.store(storage, [at], v0, extra_mask=live & packet)
        hl.store(storage, [at + 1], v1, extra_mask=live & packet)
        hl.store(storage, [at + 2], v2, extra_mask=live & packet)
        hl.store(storage, [at + 3], v3, extra_mask=live & packet)
        word = (row // 128 * scales + group) * 128 + row % 32 * 4 + row % 128 // 32
        hl.store(storage, [total * payload + word], vs, extra_mask=live & scale)
    return storage


@helion.kernel(backend="cute", static_shapes=True, config=_W13_CONFIG)
def _mxfp8_batched_rows(a, w, sa, sw, out, edges):
    """Contract each expert on its own device-bounded rows, rounding once to BF16."""
    groups = a.size(2) // 32
    for batch, m, n in hl.tile(
        (a.size(0), a.size(1), w.size(1)), block_size=(1, None, None)
    ):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _atom_offset(m.index[:, None], g[None, :], groups)]
        right = sw[e, _atom_offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", w[e, n, :].T, right, "e4m3")
        live = edges[e + 1] - edges[e]
        hl.store(
            out,
            [e, m, n],
            acc.to(torch.bfloat16),
            extra_mask=(m.index < live)[:, None],
        )
    return out


def _ieee_quotient(x, divisor):
    """``x / divisor`` rounded once, as native SiTU divides before its tanh:
    torch multiplies by the reciprocal of a compile-time divisor."""
    return hl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [x, torch.full_like(x, divisor)],
        torch.float32,
        True,
        1,
    )


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=_W13_GATED_CONFIG,
)
def _mxfp8_batched_gated_rows(
    a,
    w,
    sa,
    sw,
    q,
    sf,
    edges,
    clamped: hl.constexpr = False,
    alpha: hl.constexpr = SWIGLU_CLAMP_ALPHA_DEFAULT,
    limit: hl.constexpr = SWIGLU_CLAMP_LIMIT_DEFAULT,
    situ: hl.constexpr = False,
    gate_beta: hl.constexpr = SITU_GLU_GATE_BETA_DEFAULT,
    up_beta: hl.constexpr = SITU_GLU_UP_BETA_DEFAULT,
):
    """Contract each expert on its own device-bounded rows against G8-ordered
    W13, gate the rounded pairs and encode the FP32 product where it is made.

    ``w`` holds eight gate rows, then their eight up rows, and so on
    (``_interleave_w13_rows``): adjacent 8-column panels of the product are
    the gate and up values of the same eight outputs. Their gate is quantized
    in windows of 32 along the row, as the row gate does: ``q`` takes the
    E4M3 bytes ``[experts, rows, F]`` and ``sf`` one E8M0 code per window in
    the atoms the peer W2 reads its row scales from.
    """
    groups = a.size(2) // 32
    for batch, m, n in hl.tile(
        (a.size(0), a.size(1), w.size(1)), block_size=(1, None, None)
    ):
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
            x = torch.clamp_max(x, limit)
            y = _clamped_up(y, limit)
            sig = 1.0 / (1.0 + torch.exp(-(alpha * x)))
        elif situ:
            # The terms of ``_activation_terms``. Its ``1 + tg * tg`` is
            # written as the one fused sum the row gate computes: a thread
            # kernel contracts that product, an epilogue only where asked.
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
            [e, _atom_offset(m.index[:, None], window[None, :], q.size(2) // 32)],
            code.reshape(m.block_size, windows),
            extra_mask=live,
        )
    return q


def _gate_pair(gate, up, clamped, alpha, limit, situ, gate_beta, up_beta):
    """The unrounded products of the two gate/up pairs of one word of a group."""
    x0, x1 = _bf16_pair(gate)
    y0, y1 = _bf16_pair(up)
    u0, _, g0, _, _, _ = _activation_terms(
        x0, y0, clamped, alpha, limit, situ, gate_beta, up_beta, False
    )
    u1, _, g1, _, _, _ = _activation_terms(
        x1, y1, clamped, alpha, limit, situ, gate_beta, up_beta, False
    )
    return g0 * u0, g1 * u1


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=helion.Config(block_sizes=[]),
)
def _gate_quant_atoms(
    xy,
    q,
    sf,
    atom_rows,
    ptrs,
    clamped: hl.constexpr = False,
    alpha: hl.constexpr = SWIGLU_CLAMP_ALPHA_DEFAULT,
    limit: hl.constexpr = SWIGLU_CLAMP_LIMIT_DEFAULT,
    situ: hl.constexpr = False,
    gate_beta: hl.constexpr = SITU_GLU_GATE_BETA_DEFAULT,
    up_beta: hl.constexpr = SITU_GLU_UP_BETA_DEFAULT,
):
    """Gate the rounded W13 rows of every live atom and encode the FP32
    product, its scales in the atoms the peer W2 reads.

    ``xy`` is the BF16 gate and up halves of a row as words of two values in
    quarters of a group, ``[rows, 2, groups, 4, 4]``; ``q`` the E4M3 result
    as words of four, ``[rows, groups, 4, 2]``. Four threads share a group
    of 32 products: each reads eight words, keeps its eight products in
    registers for the scale and the payload, and writes two words; the
    group's peak is the largest of the four. A thread runs the products of
    its values one after the other, so four threads a group finish sooner
    than one at every shape (run x1-lab-b01: 3.9 against 7.4 us at upstream,
    102 against 148 us at ultra-prefill), and sooner than eight.

    ``ptrs`` is the router's pointer table in atom order: a padding row of
    a live atom has no pointer and is skipped. Its result holds whatever
    the slab held: W2 never publishes a row that has no owner.
    """
    groups = xy.size(2)
    for row, part in hl.tile([atom_rows.numel() * 128, groups], block_size=[1, 32]):
        base = atom_rows[row.begin // 128]
        if (base >= 0) & (ptrs[row.begin] != 0):
            at = base + row.begin % 128
            for active in hl.tile(at, at + 1, block_size=1):
                r = active.begin
                options = (clamped, alpha, limit, situ, gate_beta, up_beta)
                # A thread issues its eight loads before it uses one.
                g0, g1 = xy[r, 0, part, :, 0], xy[r, 0, part, :, 1]
                g2, g3 = xy[r, 0, part, :, 2], xy[r, 0, part, :, 3]
                u0, u1 = xy[r, 1, part, :, 0], xy[r, 1, part, :, 1]
                u2, u3 = xy[r, 1, part, :, 2], xy[r, 1, part, :, 3]
                p0, p1 = _gate_pair(g0, u0, *options)
                p2, p3 = _gate_pair(g1, u1, *options)
                p4, p5 = _gate_pair(g2, u2, *options)
                p6, p7 = _gate_pair(g3, u3, *options)
                products = (p0, p1, p2, p3, p4, p5, p6, p7)
                scale, inv = _mx_scale_inverse(_peak(products).amax(dim=1))
                q[r, part, :, 0] = _payload_word(products, 0, inv[:, None])
                q[r, part, :, 1] = _payload_word(products, 1, inv[:, None])
                hl.store(sf, [_atom_offset(r, part.index, groups)], scale)


def _table_pair(gate, up, gate_table, up_table):
    """The unrounded products of the two gate/up pairs of one word of a
    group, every factor read by the BF16 encoding of its value."""
    g0 = hl.load(gate_table, [gate & 65535])
    g1 = hl.load(gate_table, [(gate >> 16) & 65535])
    u0 = hl.load(up_table, [up & 65535])
    u1 = hl.load(up_table, [(up >> 16) & 65535])
    return g0 * u0, g1 * u1


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=helion.Config(block_sizes=[]),
)
def _gate_table_atoms(xy, q, sf, atom_rows, ptrs, gate_table, up_table):
    """``_gate_quant_atoms`` for a gate whose two factors are each a function
    of one rounded value: ``gate_table`` and ``up_table`` hold the FP32
    factor of every BF16 encoding (``_helion_situ_tables``), computed once
    with the arithmetic of the direct gate, so the product of two entries is
    the direct gate's product bit for bit. A thread reads its eight words,
    then the sixteen factors, and multiplies; the scale, the payload and the
    skipped padding rows are the direct gate's.
    """
    groups = xy.size(2)
    for row, part in hl.tile([atom_rows.numel() * 128, groups], block_size=[1, 32]):
        base = atom_rows[row.begin // 128]
        if (base >= 0) & (ptrs[row.begin] != 0):
            at = base + row.begin % 128
            for active in hl.tile(at, at + 1, block_size=1):
                r = active.begin
                g0, g1 = xy[r, 0, part, :, 0], xy[r, 0, part, :, 1]
                g2, g3 = xy[r, 0, part, :, 2], xy[r, 0, part, :, 3]
                u0, u1 = xy[r, 1, part, :, 0], xy[r, 1, part, :, 1]
                u2, u3 = xy[r, 1, part, :, 2], xy[r, 1, part, :, 3]
                p0, p1 = _table_pair(g0, u0, gate_table, up_table)
                p2, p3 = _table_pair(g1, u1, gate_table, up_table)
                p4, p5 = _table_pair(g2, u2, gate_table, up_table)
                p6, p7 = _table_pair(g3, u3, gate_table, up_table)
                products = (p0, p1, p2, p3, p4, p5, p6, p7)
                scale, inv = _mx_scale_inverse(_peak(products).amax(dim=1))
                q[r, part, :, 0] = _payload_word(products, 0, inv[:, None])
                q[r, part, :, 1] = _payload_word(products, 1, inv[:, None])
                hl.store(sf, [_atom_offset(r, part.index, groups)], scale)


@helion.kernel(backend="cute", static_shapes=True, config=_W2_CONFIG)
def _mxfp8_batched_peer_rows(a, w, sa, sw, edges, routes, owners, dest0, dest1):
    """Contract each expert's live rows and place every row at its peer slot."""
    groups = a.size(2) // 32
    for batch, m, n in hl.tile(
        (a.size(0), a.size(1), w.size(1)), block_size=(1, None, None)
    ):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _atom_offset(m.index[:, None], g[None, :], groups)]
        right = sw[e, _atom_offset(n.index[:, None], g[None, :], groups)]
        value = hl.dot_scaled(a[e, m, :], left, "e4m3", w[e, n, :].T, right, "e4m3").to(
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


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=_W13_GATED_CONFIG,
)
def _mxfp8_batched_table_rows(a, w, sa, sw, q, sf, edges, gate_table, up_table):
    """Project G8-ordered W13 and requantize its BF16-indexed activation.

    Each table holds one FP32 factor for every BF16 bit pattern. The output
    bytes and scale atoms have the layout consumed by the peer W2 projection.
    """
    groups = a.size(2) // 32
    for batch, m, n in hl.tile(
        (a.size(0), a.size(1), w.size(1)), block_size=(1, None, None)
    ):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _atom_offset(m.index[:, None], g[None, :], groups)]
        right = sw[e, _atom_offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", w[e, n, :].T, right, "e4m3")
        pairs = acc.to(torch.bfloat16).reshape(m.block_size, n.block_size // 16, 2, 8)
        x, y = hl.split(pairs.permute(0, 1, 3, 2))
        x = x.reshape(m.block_size, n.block_size // 2).view(torch.int16).to(torch.int32)
        y = y.reshape(m.block_size, n.block_size // 2).view(torch.int16).to(torch.int32)
        gate = hl.load(gate_table, [x & 65535]) * hl.load(up_table, [y & 65535])
        windows = n.block_size // 64
        payload, code = _quant_mx_group(gate.reshape(m.block_size * windows, 32))
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        col = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(q, [e, m, col], payload.reshape(m.block_size, n.block_size // 2), extra_mask=live)
        window = n.begin // 64 + hl.arange(windows)
        hl.store(
            sf,
            [e, _atom_offset(m.index[:, None], window[None, :], q.size(2) // 32)],
            code.reshape(m.block_size, windows),
            extra_mask=live,
        )
    return q


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    cute_exact_division=True,
    config=_W13_GATED_CONFIG,
)
def _mxfp8_batched_gate_table_rows(
    a,
    w,
    sa,
    sw,
    q,
    sf,
    edges,
    gate_table,
    clamped: hl.constexpr = False,
    limit: hl.constexpr = SWIGLU_CLAMP_LIMIT_DEFAULT,
):
    """Encode the G8 product using a table from `_fill_swiglu_bf16_gate`.

    Prepare the table with the activation's alpha and this projection's
    clamped flag and limit. The rounded BF16 gate indexes its FP32 factor.
    Clamped SwiGLU clips the up operand to [-limit, limit] and adds one.
    """
    groups = a.size(2) // 32
    for batch, m, n in hl.tile(
        (a.size(0), a.size(1), w.size(1)), block_size=(1, None, None)
    ):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _atom_offset(m.index[:, None], g[None, :], groups)]
        right = sw[e, _atom_offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", w[e, n, :].T, right, "e4m3")
        pairs = acc.to(torch.bfloat16).reshape(m.block_size, n.block_size // 16, 2, 8)
        x, y = hl.split(pairs.permute(0, 1, 3, 2))
        x = x.reshape(m.block_size, n.block_size // 2).view(torch.int16).to(torch.int32)
        up = y.reshape(m.block_size, n.block_size // 2).float()
        if clamped:
            up = _clamped_up(up, limit)
        value = hl.load(gate_table, [x & 65535]) * up
        windows = n.block_size // 64
        payload, code = _quant_mx_group(value.reshape(m.block_size * windows, 32))
        live = (m.index < edges[e + 1] - edges[e])[:, None]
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
            [e, _atom_offset(m.index[:, None], window[None, :], q.size(2) // 32)],
            code.reshape(m.block_size, windows),
            extra_mask=live,
        )
    return q
