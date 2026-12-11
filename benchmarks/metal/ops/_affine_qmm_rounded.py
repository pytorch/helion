"""The Metal benchmark's Helion kernel for qmm_affine4 (see qmm_affine4.py)."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

F32 = torch.float32


@helion.kernel(backend="metal", static_shapes=True)
def affine_qmm_rounded(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    """``_llm_kernels.affine_qmm`` with the dequantized weight rounded to x's
    dtype from 4 rows of x.

    Written for the Metal benchmark separately from ``affine_qmm``, the LLM
    study's kernel, which ExecuTorch runs with fp32 operands at every row
    count.  An M5's neural accelerators run matmul2d on half and bfloat
    inputs (56-60 TFLOP/s on a 40-core M5 Max) and on float inputs no faster
    than the 8x8 simdgroup MMAs (16 TFLOP/s).  The compiler keeps the operand
    types a program gives it, since rounding them would change its results,
    so only the kernel can choose half operands.  This one follows MLX, the
    benchmark's baseline, on an M5 (MLX 0.32.5): from 4 rows of this
    benchmark's matrices MLX's kernels run on the neural accelerators and
    round the dequantized weight to x's dtype (``affine_qmv_nax`` up to 16
    rows, ``affine_qmm_t_nax`` or its split-K variant past them), and below
    4 rows its mat-vec kernels keep it in float.  On a GPU without neural
    accelerators (an M4) MLX's 4-16-row kernel (``affine_qmv_mma``) keeps
    float weights where this kernel rounds them.  Rounding once is still
    more accurate than eager, which dequantizes in fp16 arithmetic.

    The arguments are ``affine_qmm``'s, and its decode of the codes is
    copied: in a helper function both kernels call, the same code traces to
    a graph whose weight operand the fragment lowering refuses."""
    m, k = x.size()
    n, kw = w.size()
    bits = 16 * kw // k
    group = k // scales.size(1)
    mask = (1 << bits) - 1
    # The operands' type, fixed for the row count the kernel is bound to (a
    # literal: a module-level int is no constant to the kernel's types).
    dtype = x.dtype if m >= 4 else F32
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=F32)
        for tile_k in hl.tile(k):
            bit = tile_k.index * bits
            lo = w[tile_n, bit // 16].to(torch.int32) & 0xFFFF
            if 16 % bits == 0:
                q = (lo >> (bit % 16)[None, :]) & mask
            else:
                nxt = torch.clamp(bit // 16 + 1, max=kw - 1)
                hi = w[tile_n, nxt].to(torch.int32) & 0xFFFF
                q = ((lo | (hi << 16)) >> (bit % 16)[None, :]) & mask
            grp = tile_k.index // group
            deq = q.to(F32) * scales[tile_n, grp].to(F32) + biases[tile_n, grp].to(F32)
            acc = torch.addmm(acc, x[tile_m, tile_k].to(dtype), deq.to(dtype).T)
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out
