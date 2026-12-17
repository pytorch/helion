# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Prepare fresh BF16 expert weights into the shared training payload and both scale layouts."""

from __future__ import annotations


import helion
import helion.language as hl
import torch

from .helion_blockscaled import _mx_scale_inverse


def _pairmax(x, y):
    return hl.inline_asm_elementwise(
        "max.u16x2 $0, $1, $2;",
        "=r,r,r",
        [x, y],
        dtype=torch.int32,
        is_pure=True,
        pack=1,
    )


def _magnitudes(word):
    # Absolute BF16 encodings are monotone over [0,+inf]. A NaN sorts above
    # infinity and is mapped to infinity only after the final integer maximum.
    return hl.inline_asm_elementwise(
        "{ .reg .b32 a,b; mov.b64 {a,b}, $1; and.b32 a,a,0x7fff7fff; "
        "and.b32 b,b,0x7fff7fff; max.u16x2 $0,a,b; }",
        "=r,l",
        [word],
        dtype=torch.int32,
        is_pure=True,
        pack=1,
    )


def _unpack_bf16x4(word):
    # PTX puts the first source of cvt.*x2 in the high byte. Keep the
    # four BF16s in their original memory order, including signed zero.
    return hl.inline_asm_elementwise(
        "{ .reg .b16 w<4>; mov.b64 {w0,w1,w2,w3}, $4; "
        "cvt.f32.bf16 $0,w0; cvt.f32.bf16 $1,w1; cvt.f32.bf16 $2,w2; cvt.f32.bf16 $3,w3; }",
        "=f,=f,=f,=f,l",
        [word],
        dtype=(torch.float32, torch.float32, torch.float32, torch.float32),
        is_pure=True,
        pack=1,
    )


def _quant4(word, inv):
    x0, x1, x2, x3 = _unpack_bf16x4(word)
    return hl.inline_asm_elementwise(
        "{ .reg .b16 a,b; cvt.rn.satfinite.e4m3x2.f32 a,$2,$1; cvt.rn.satfinite.e4m3x2.f32 b,$4,$3; "
        "mov.b32 $0,{a,b}; }",
        "=r,f,f,f,f",
        [x0 * inv, x1 * inv, x2 * inv, x3 * inv],
        dtype=torch.int32,
        is_pure=True,
        pack=1,
    )


def _quant4_typed(word, inv):
    x0, x1, x2, x3 = _unpack_bf16x4(word)
    a = (x0 * inv).to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int32)
    b = (x1 * inv).to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int32)
    c = (x2 * inv).to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int32)
    d = (x3 * inv).to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int32)
    return a | (b << 8) | (c << 16) | (d << 24)


def _blocked(row, sc, groups):
    return (
        (row // 128 * (groups // 4) + sc // 4) * 512
        + row % 32 * 16
        + (row % 128 // 32) * 4
        + sc % 4
    )


def _quant_word(word, inv, typed_sink):
    if typed_sink:
        return _quant4_typed(word, inv)
    return _quant4(word, inv)


def _weight_tile_body(group, lane, src, dst, fscale, dscale, rows, width, typed_sink):
    row_group, col_group = group // (width // 32), group % (width // 32)
    word = (row_group * 32 + lane // 8) * (width // 4) + col_group * 8 + lane % 8
    # Four independent 32x32 tiles per CTA. Each warp retains eight
    # 64-bit packets per lane, so it can write FP8 without rereading BF16.
    p0, p1 = hl.load(src, [word]), hl.load(src, [word + width])
    p2, p3 = hl.load(src, [word + 2 * width]), hl.load(src, [word + 3 * width])
    p4, p5 = hl.load(src, [word + 4 * width]), hl.load(src, [word + 5 * width])
    p6, p7 = hl.load(src, [word + 6 * width]), hl.load(src, [word + 7 * width])
    lo = _pairmax(
        _pairmax(_magnitudes(p0), _magnitudes(p1)),
        _pairmax(_magnitudes(p2), _magnitudes(p3)),
    )
    hi = _pairmax(
        _pairmax(_magnitudes(p4), _magnitudes(p5)),
        _pairmax(_magnitudes(p6), _magnitudes(p7)),
    )
    peak2 = _pairmax(lo, hi)
    peak = torch.maximum(peak2 & 65535, peak2 >> 16).amax(1).clamp_max(0x7F80)
    mag = (peak << 16).view(torch.float32)
    code, inv = _mx_scale_inverse(mag)
    inv = torch.where(mag < float("inf"), inv, float("nan"))[:, None]
    group_idx = row_group + torch.zeros_like(lane)
    row_idx = lane // 8 + torch.zeros_like(row_group)
    col_idx = col_group * 8 + lane % 8
    hl.store(
        dst,
        [group_idx, torch.full_like(word, 0), row_idx, col_idx],
        _quant_word(p0, inv, typed_sink),
    )
    hl.store(
        dst,
        [group_idx, torch.full_like(word, 1), row_idx, col_idx],
        _quant_word(p1, inv, typed_sink),
    )
    hl.store(
        dst,
        [group_idx, torch.full_like(word, 2), row_idx, col_idx],
        _quant_word(p2, inv, typed_sink),
    )
    hl.store(
        dst,
        [group_idx, torch.full_like(word, 3), row_idx, col_idx],
        _quant_word(p3, inv, typed_sink),
    )
    hl.store(
        dst,
        [group_idx, torch.full_like(word, 4), row_idx, col_idx],
        _quant_word(p4, inv, typed_sink),
    )
    hl.store(
        dst,
        [group_idx, torch.full_like(word, 5), row_idx, col_idx],
        _quant_word(p5, inv, typed_sink),
    )
    hl.store(
        dst,
        [group_idx, torch.full_like(word, 6), row_idx, col_idx],
        _quant_word(p6, inv, typed_sink),
    )
    hl.store(
        dst,
        [group_idx, torch.full_like(word, 7), row_idx, col_idx],
        _quant_word(p7, inv, typed_sink),
    )
    group_rows = rows // 32
    hl.store(fscale, [_blocked(row_group * 32 + lane, col_group, width // 32)], code[:, None])
    hl.store(dscale, [
        (row_group // group_rows) * width * group_rows
        + _blocked(col_group * 32 + lane, row_group % group_rows, group_rows)
    ], code[:, None])


@helion.kernel(backend="cute", static_shapes=True, config=helion.Config(block_sizes=[]))
def _warp_tiles(w, q, fs, ds):
    rows, width = w.size(1), w.size(2)
    src = w.view(torch.int64).reshape(-1)
    # An explicit stripe dimension gives the CuTe scheduler a disjoint
    # destination for each store. Flattening it introduces 7 CTA barriers.
    dst = q.view(torch.int32).reshape(-1, 8, 4, width // 4)
    fscale, dscale = fs.reshape(-1), ds.reshape(-1)
    for block in hl.tile(w.numel() // 1024, block_size=4):
        group = block.index[:, None]
        lane = hl.arange(32)[None, :]
        _weight_tile_body(group, lane, src, dst, fscale, dscale, rows, width, False)
