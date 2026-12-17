# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE.dist-moe file in the parent directory.

"""Block-scaled helpers of the MXFP8 and NVFP4 kernels: scale atom offsets,
E8M0 scale inverses, MX group quantization and the NVFP4 token scale."""

from __future__ import annotations


import helion.language as hl
import torch


def _atom_offset(row, group, groups):
    """Return the byte offset within one expert's padded 128-by-4 scale atoms."""
    tile = (row // 128) * ((groups + 3) // 4) + group // 4
    return tile * 512 + row % 32 * 16 + row % 128 // 32 * 4 + group % 4


def _mx_scale_inverse(mag):
    """Encode an FP32 peak as upward E8M0; decode its exact reciprocal for E4M3."""
    code = hl.inline_asm_elementwise(
        "{ .reg .b16 p; cvt.rp.ue8m0x2.f32 p, 0.0, $1; cvt.u32.u16 $0, p; }",
        "=r,f",
        [mag * (1.0 / 448.0)],
        dtype=torch.int32,
        is_pure=True,
        pack=1,
    )
    inv = hl.inline_asm_elementwise(
        "mov.b32 $0, $1;",
        "=f,r",
        [(254 - code) << 23],
        dtype=torch.float32,
        is_pure=True,
        pack=1,
    )
    return code.to(torch.uint8), torch.where(code == 255, float("nan"), inv)


def _quant_mx_group(val):
    """Return the same E4M3 payload and E8M0 scale for either destination layout."""
    mag = torch.where(torch.isnan(val), float("inf"), val.abs()).amax(dim=1)
    scale, inv = _mx_scale_inverse(mag)
    return (val * inv[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def _nv_token_global(amax):
    """Compute native FP32 token scale and separately rounded reciprocal."""
    gs = 2688.0 * hl.inline_asm_elementwise(
        "rcp.rn.f32 $0, $1;",
        "=f,f",
        [amax],
        dtype=torch.float32,
        is_pure=True,
        pack=1,
    )
    inv = hl.inline_asm_elementwise(
        "rcp.rn.f32 $0, $1;",
        "=f,f",
        [gs],
        dtype=torch.float32,
        is_pure=True,
        pack=1,
    )
    return gs, inv
