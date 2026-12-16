"""The Metal benchmark's Helion kernel for qmm_affine4 and qmv_affine4 (see
qmm_affine4.py and qmv_affine4.py)."""

from __future__ import annotations

import torch

from ._llm_kernels import _codes
import helion
import helion.language as hl

F32 = torch.float32


@helion.kernel(backend="metal", static_shapes=True)
def affine_qmm_rounded(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    """``_llm_kernels.affine_qmm`` with the dequantized weight rounded to x's
    dtype from 4 rows of x, and ``_llm_kernels.affine_qmv``'s mat-vec form
    below them.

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
    float weights where this kernel rounds them.  PyTorch's int4 matmul,
    the eager baseline, keeps float weights too (see qmm_affine4.py).

    Below 4 rows the kernel takes ``affine_qmv``'s form, as MLX takes its
    mat-vec kernels there (``affine_qmv_fast`` at 1 row, ``affine_qmv_wide``
    at 2 and 3): K in packs of 16 codes, one pack per thread and K step, each
    code masked in place against x pre-scaled by the code's power of two,
    and a group's scale and bias applied once per pack and row:
    ``scale * sum(q * x) + bias * sum(x)``, the 1-row kernel's qdot.  MLX's
    2- and 3-row kernel dequantizes first instead, which rounds less where
    the two terms nearly cancel (large x against weights near zero); this
    kernel keeps qdot there, as ``affine_qmv`` does.  A matrix
    form's tiles spend most of their work on padding at so few rows (8 or
    16 rows to a fragment), which ran 1-row products at half of MLX's
    speed.

    The arguments are ``affine_qmm``'s, and its decode of the codes is
    copied: in a helper function both kernels call, the same code traces to
    a graph whose weight operand the fragment lowering refuses."""
    m, k = x.size()
    n, kw = w.size()
    bits = 16 * kw // k
    group = k // scales.size(1)
    mask = (1 << bits) - 1
    # The form, fixed for the row count the kernel is bound to (a literal: a
    # module-level int is no constant to the kernel's types).
    matvec = m < 4
    if matvec:
        # Below 4 rows, MLX's mat-vec form: ``_llm_kernels.affine_qmv``'s
        # loop body, copied (the two copies change together).
        vals = 16
        packs = k // vals
        per_group = group // vals
        bk = hl.register_block_size(1, packs)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        if matvec:
            # pyrefly: ignore [unbound-name]
            parts = hl.zeros([tile_m, tile_n, bk], dtype=F32)
            # pyrefly: ignore [unbound-name]
            for tile_p in hl.tile(packs, block_size=bk):
                # pyrefly: ignore [unbound-name]
                codes = _codes(w, tile_n, tile_p, bits, bits, vals)
                dot = hl.zeros([tile_m, tile_n, bk], dtype=F32)
                xs = hl.zeros([tile_m, bk], dtype=F32)
                first = tile_p.index * vals
                for v in hl.static_range(vals):
                    q, s = codes[v]
                    xi = x[tile_m, first + v].to(F32)
                    xs = xs + xi
                    xq = xi * (1.0 / (1 << s)) if s else xi
                    dot = dot + q.to(F32).unsqueeze(0) * xq.unsqueeze(1)
                # pyrefly: ignore [unbound-name]
                grp = tile_p.index // per_group
                sc = scales[tile_n, grp].to(F32)
                bi = biases[tile_n, grp].to(F32)
                scaled = dot * sc.unsqueeze(0)
                parts = parts + scaled + xs.unsqueeze(1) * bi.unsqueeze(0)
            out[tile_m, tile_n] = parts.sum(2).to(x.dtype)
        else:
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
                deq = q.to(F32) * scales[tile_n, grp].to(F32) + biases[tile_n, grp].to(
                    F32
                )
                # Operands of x's dtype: the weight rounded once.
                acc = torch.addmm(acc, x[tile_m, tile_k], deq.to(x.dtype).T)
            out[tile_m, tile_n] = acc.to(x.dtype)
    return out
