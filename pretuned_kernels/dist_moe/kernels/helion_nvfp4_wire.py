# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Co-publish canonical NVFP4 input rows and validated routing IDs."""

from __future__ import annotations

import helion
import helion.language as hl
import torch


from .helion_blockscaled import _atom_offset, _nv_token_global


def _nv_wire_row(x_at, q_TGP, s_TG, inv_T, t, lane_groups=1):
    """Encode row ``t`` of the BF16 pairs at byte address ``x_at``.

    Each lane owns ``lane_groups`` groups, lane l the groups l and l + lanes: the
    stride between a lane's groups is the lane count, so a warp's loads cover whole
    128-byte lines. Lanes that own ADJACENT groups took 2.6 times as long (73.2 against
    28.1 us at 12,288 rows of 3,072 columns, four groups per lane). Every load of the
    row is issued before its peak is reduced and the values stay in registers for the
    encode.
    """
    groups = q_TGP.size(1)
    lanes = groups // lane_groups
    # A thread past the row's lanes reads its last lane's bytes, never past the row.
    lane = torch.clamp(hl.arange(lanes), max=lanes - 1)
    at = x_at + (t.index.to(torch.int64)[:, None] * groups + lane[None, :]) * 32
    if lane_groups == 2:
        first = _nv_load_group(at)
        second = _nv_load_group(at + lanes * 32)
        _nv_encode_groups(
            (first, second),
            (_nv_group_bits(first), _nv_group_bits(second)),
            q_TGP,
            s_TG,
            inv_T,
            t,
            lanes,
            2,
        )
    else:
        words = _nv_load_group(at)
        _nv_encode_groups(
            (words,), (_nv_group_bits(words),), q_TGP, s_TG, inv_T, t, lanes, 1
        )


# A group's sixteen BF16 values are 32 bytes. Read through the tensor a lane issues
# a 4-byte load per pair word, sixteen for its two groups; by address they are four
# 16-byte loads, as in the native quantizer. Measured on GB300 at 12,288 / 24,960
# rows of 3,072 columns, us: publication 23.3 -> 20.1, requantization 48.3 -> 39.0
# (both then move their bytes at 5 TB/s, where they moved them at 4).
_PACKET = "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];"


def _nv_load_group(at):
    """The eight BF16 pair words at the 16-byte aligned address ``at[lane]``."""
    low = hl.inline_asm_elementwise(
        _PACKET,
        "=r,=r,=r,=r,l",
        [at],
        dtype=(torch.int32, torch.int32, torch.int32, torch.int32),
        is_pure=False,
        pack=1,
    )
    high = hl.inline_asm_elementwise(
        _PACKET,
        "=r,=r,=r,=r,l",
        [at + 16],
        dtype=(torch.int32, torch.int32, torch.int32, torch.int32),
        is_pure=False,
        pack=1,
    )
    return (low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3])


# The packed maximum of two BF16 pairs' magnitudes. A NaN stays one through the chain
# (``.NaN``); the sign bit the instruction leaves in a half is masked afterwards.
_PEAK_MAX = "max.NaN.xorsign.abs.bf16x2"
_GROUP_PEAK = (
    "{ .reg .b32 a, b, c, d; "
    f"{_PEAK_MAX} a, $1, $2; {_PEAK_MAX} b, $3, $4; "
    f"{_PEAK_MAX} c, $5, $6; {_PEAK_MAX} d, $7, $8; "
    f"{_PEAK_MAX} a, a, b; {_PEAK_MAX} c, c, d; {_PEAK_MAX} a, a, c; "
    "and.b32 a, a, 0x7FFF7FFF; shr.u32 b, a, 16; and.b32 a, a, 0xFFFF; "
    "max.u32 a, a, b; min.u32 $0, a, 0x7F80; }"
)


def _nv_group_bits(words):
    """A group's peak as BF16 magnitude bits.

    Positive BF16 bit patterns have integer magnitude order, so the peak is one of the
    magnitudes and seven packed maxima find it in the eight pair words: 12
    instructions a group where masking and comparing every half took 50. Saturating
    above +inf gives every NaN the same peak as the native BF16 reduction.
    """
    return hl.inline_asm_elementwise(
        _GROUP_PEAK,
        "=r,r,r,r,r,r,r,r,r",
        [
            words[0],
            words[1],
            words[2],
            words[3],
            words[4],
            words[5],
            words[6],
            words[7],
        ],
        dtype=torch.int32,
        is_pure=True,
        pack=1,
    )


def _nv_block_scale_decoded(amax, gs):
    """``_nv_block_scale`` with the E4M3 scale decoded by the device's conversion.

    Same code and multiplier bit for bit: every E4M3 value is exact in FP16, code 127
    converts to NaN, and the division is the same instruction.
    """
    raw_sf = ((amax * gs) * (1.0 / 6.0)).clamp(2.0**-9, 448.0)
    code = hl.inline_asm_elementwise(
        "{ .reg .b16 p; cvt.rn.satfinite.e4m3x2.f32 p, 0.0, $1; cvt.u32.u16 $0, p; }",
        "=r,f",
        [raw_sf],
        dtype=torch.int32,
        is_pure=True,
        pack=1,
    )
    sf = hl.inline_asm_elementwise(
        "{ .reg .b16 p, lo, hi; .reg .b32 h; cvt.u16.u32 p, $1; "
        "cvt.rn.f16x2.e4m3x2 h, p; mov.b32 {lo, hi}, h; cvt.f32.f16 $0, lo; }",
        "=f,r",
        [code],
        dtype=torch.float32,
        is_pure=True,
        pack=1,
    )
    mult = hl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [gs, sf],
        dtype=torch.float32,
        is_pure=True,
        pack=1,
    )
    return code.to(torch.uint8), mult


def _pair_codes(pair, byte):
    """PTX: BF16 pair word ``pair`` times the packed multiplier ``m`` as E2M1 byte ``byte``."""
    return (
        f"shl.b32 l, {pair}, 16; and.b32 h, {pair}, 0xFFFF0000; mov.b64 x, {{l, h}}; "
        "mul.rn.f32x2 x, x, m; mov.b64 {a, b}, x; "
        f"cvt.rn.satfinite.e2m1x2.f32 {byte}, b, a; "
    )


_PACKED_WORD = (
    "{ .reg .b8 p0, p1, p2, p3; .reg .b32 l, h; .reg .b64 x, m; .reg .f32 a, b; "
    "mov.b64 m, {$5, $5}; "
    + "".join(_pair_codes(f"${n + 1}", f"p{n}") for n in range(4))
    + "mov.b32 $0, {p0, p1, p2, p3}; }"
)


def _nv_packed_word(words, part, mult):
    """Four BF16 pairs as one word of eight E2M1 codes, the first in the low nibble.

    One block widens the pairs (a BF16 is the high half of its FP32), multiplies the
    two values of a pair in one packed instruction, converts them and lays the bytes:
    four instructions a pair. The conversion writes its byte into the word, where four
    ``_nv_packed_pair`` results each cost a byte permute, a mask, a shift and an OR
    (34 instructions a group), and a multiply per value is one more a pair.
    """
    return hl.inline_asm_elementwise(
        _PACKED_WORD,
        "=r,r,r,r,r,f",
        [
            words[part * 4],
            words[part * 4 + 1],
            words[part * 4 + 2],
            words[part * 4 + 3],
            mult,
        ],
        dtype=torch.int32,
        is_pure=True,
        pack=1,
    )


def _nv_encode_groups(w, peaks, q_TGP, s_TG, inv_T, t, lanes, lane_groups):
    """Encode the groups ``w[r]`` (lane l: group l + r * lanes) of row ``t``.

    ``peaks[r]`` are their peaks (``_nv_group_bits``), reduced once a group.
    """
    groups = q_TGP.size(1)
    lane = hl.arange(lanes)
    bits = peaks[0]
    for r in hl.static_range(1, lane_groups):
        bits = torch.maximum(bits, peaks[r])
    peak = (bits.amax(1) << 16).view(torch.float32)
    gs, inv = _nv_token_global(peak.clamp(min=1e-8))
    inv_T[t] = inv
    for r in hl.static_range(lane_groups):
        g = lane + lanes * r
        words = w[r]
        code, mult = _nv_block_scale_decoded(
            (peaks[r] << 16).view(torch.float32), gs[:, None]
        )
        if s_TG.ndim == 1:
            # Expert slabs start on 128-row boundaries, so the absolute row already
            # locates its expert. Widen before multiplying the row by the K span.
            at = _atom_offset(t.index.to(torch.int64)[:, None], g[None, :], groups)
            hl.store(s_TG, [at], code)
        else:
            hl.store(s_TG, [t, g], code)
        for part in hl.static_range(2):
            hl.store(q_TGP, [t, g, part], _nv_packed_word(words, part, mult))


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    config=helion.Config(block_sizes=[]),
)
def _quant_nv_routes_into_wire(
    x_TGP,
    x_at: int,
    q_TGP,
    s_TG,
    inv_T,
    ids_TK,
    routing_TK,
    header_1,
    lane_groups: hl.constexpr = 1,
    peer_header=None,
    peer_routing=None,
):
    """Publish one token's wire and IDs per CTA; token zero also owns the count.

    ``x_at`` is the address of ``x_TGP``'s first byte, a multiple of 16: the row
    encoder loads the pairs in 16-byte packets by address. A row is a CTA by
    the loop's own block size, as in the expert-side encoders: the compiler
    orders the packet loads only among the lanes of one thread block, so a
    block of rows that outgrows a CTA's threads does not compile, and no
    block size is left to a search.

    Each call has at least one token. Token zero publishes the count.
    When supplied, peer_header and peer_routing receive a second copy of
    the token count and IDs in the same layout. The caller synchronizes
    both ranks before reading the copies.
    """
    for t in hl.tile(x_TGP.size(0), block_size=1):
        _nv_wire_row(x_at, q_TGP, s_TG, inv_T, t, lane_groups)
        # The IDs ride on the encoder's lanes.
        width = s_TG.size(1) // lane_groups
        group = hl.arange(width)
        for page in hl.static_range((ids_TK.size(1) + width - 1) // width):
            k = group + page * width
            valid = ((group < width) & (k < ids_TK.size(1)))[None, :]
            ids = hl.load(ids_TK, [t, k], extra_mask=valid)
            if peer_routing is not None:
                hl.store(peer_routing, [t, k], ids.to(torch.int16), extra_mask=valid)
            hl.store(routing_TK, [t, k], ids.to(torch.int16), extra_mask=valid)
        pos = t.index[:, None] * 0 + group[None, :]
        hl.store(
            header_1,
            [pos],
            pos * 0 + ids_TK.size(0),
            extra_mask=(t.index[:, None] == 0) & (pos == 0),
        )
        if peer_header is not None:
            hl.store(
                peer_header,
                [pos],
                pos * 0 + ids_TK.size(0),
                extra_mask=(t.index[:, None] == 0) & (pos == 0),
            )
