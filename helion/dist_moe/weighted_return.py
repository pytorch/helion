"""Exact packed two-route reduction for local BF16 expert output.

This compiled Blackwell kernel reinterprets its input and output BF16 buffers
in adjacent element pairs. Both buffers must have even element offsets.
"""

from __future__ import annotations

import torch

import helion
from helion.dist_moe._bindings import run_kernel
import helion.language as hl


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    config=helion.Config(
        block_sizes=[512], num_threads=[128], cute_pdl=True, cute_asm_packets=True
    ),
)
def _weighted_return_pair(
    rows: torch.Tensor,
    scores: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Pack adjacent BF16 columns and preserve their native FP32 rounding order."""
    tokens, _, columns = rows.shape
    inputs = rows.view(-1).view(torch.int32).view(tokens, 2, columns // 2)
    result = out.view(-1).view(torch.int32).view(tokens, columns // 2)
    for r, d in hl.tile([result.size(0), result.size(1)], block_size=[1, None]):
        i = r.begin
        v0 = ids[i, 0] >= 0
        v1 = ids[i, 1] >= 0
        x = hl.load(inputs, [i, 0, d], extra_mask=v0)
        y = hl.load(inputs, [i, 1, d], extra_mask=v1)
        s0 = hl.load(scores, [i, 0], extra_mask=v0).float().expand_as(x)
        s1 = hl.load(scores, [i, 1], extra_mask=v1).float().expand_as(y)
        # The multiply rounds route zero for even columns and route one for odd
        # columns. The FMA supplies the opposite route in each column.
        packed = hl.inline_asm_elementwise(
            "{ .reg .b32 xe,xo,ye,yo,ze,zo;"
            " .reg .b64 l,r,sl,sr,m,z;"
            " shl.b32 xe,$1,16; and.b32 xo,$1,0xffff0000;"
            " shl.b32 ye,$2,16; and.b32 yo,$2,0xffff0000;"
            " mov.b64 l,{xe,yo}; mov.b64 r,{ye,xo};"
            " mov.b64 sl,{$3,$4}; mov.b64 sr,{$4,$3};"
            " mul.rn.f32x2 m,l,sl; fma.rn.f32x2 z,r,sr,m;"
            " mov.b64 {ze,zo},z; cvt.rn.bf16x2.f32 $0,zo,ze; }",
            "=r,r,r,f,f",
            [x, y, s0, s1],
            dtype=torch.int32,
            is_pure=True,
            pack=1,
        )
        hl.store(result, [i, d], packed)
    return out


def weighted_return_pair(
    rows: torch.Tensor,
    scores: torch.Tensor,
    ids: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Write the two-route weighted BF16 result into a separate caller-owned output.

    On a Blackwell data-center GPU, rows is contiguous [T, 2, D] BF16
    expert output and out is contiguous [T, D] BF16. Their storage offsets
    and D must be even. The [T, 2] scores are FP32 or BF16. Negative
    int32/int64 IDs ignore the corresponding score and row. Each output
    column uses the SM103 native multiply/FMA order before rounding to BF16.
    """
    if rows.ndim != 3 or rows.size(1) != 2:
        raise ValueError("expected expert rows with shape [T, 2, D]")
    tokens, _, columns = rows.shape
    if columns % 2 or out.shape != (tokens, columns):
        raise ValueError("output must match the token and even column axes")
    if scores.shape != (tokens, 2) or ids.shape != scores.shape:
        raise ValueError("scores and expert IDs must have shape [T, 2]")
    if rows.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise TypeError("expert rows and output must use bfloat16")
    if scores.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("scores must use float32 or bfloat16")
    if ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert IDs must use int32 or int64")
    if not rows.is_contiguous() or not out.is_contiguous():
        raise ValueError("expert rows and output must be contiguous")
    if rows.storage_offset() % 2 or out.storage_offset() % 2:
        raise ValueError("BF16 input and output storage offsets must be even")
    if rows.device.type != "cuda" or any(
        t.device != rows.device for t in (scores, ids, out)
    ):
        raise ValueError("all operands must be on the same CUDA device")
    if tokens == 0 or columns == 0:
        return out
    return run_kernel(_weighted_return_pair, rows, scores, ids, out)
