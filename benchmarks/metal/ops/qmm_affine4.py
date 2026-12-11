"""qmm_affine4: fp16 activations times 4-bit weights in MLX's affine format.

W[n, k] = scales[n, k // 64] * q[n, k] + biases[n, k // 64] with codes
q in [0, 15], packed eight to a uint32 word along K (code i of a word in
bits 4i), scales and biases fp16 [N, K / 64]: what ``mx.quantize(w,
group_size=64, bits=4)`` writes and an LLM's linears hold at 4 bits.

- helion: one kernel for every row count, ``affine_qmm_rounded``: the LLM
  study's ``affine_qmm`` with the weight rounded to x's dtype from 4 rows,
  as MLX's neural-accelerator kernels round it, and the study's mat-vec
  form (``affine_qmv``) below 4 rows, as MLX runs its mat-vec kernels
  there, written for this benchmark (its docstring says why).  The
  autotuner picks its tiles and its Metal lowering per shape.  It reads
  the words as int16 (a zero-copy view).
- mlx: ``mx.quantized_matmul``, MLX's hand-written quantized mat-vec and
  mat-mat Metal kernels.
- torch_eager: dequantizes W to fp16 and multiplies (PyTorch has no MPS
  kernel for this format); torch_compile compiles the same.

The reference runs in float32 on the GPU (a 512 x 28672 x 4096 product in
float64 on the host takes minutes); float32 accumulation is far below the
fp16 output's rounding.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from ._affine_qmm_rounded import affine_qmm_rounded

if TYPE_CHECKING:
    import mlx.core as mx

    from ..manifest import Case

MODE = "fwd"
HELION_KERNELS = (affine_qmm_rounded,)
GROUP = 64
BITS = 4


def inputs(case: Case, gen: torch.Generator) -> dict[str, torch.Tensor]:
    m, n, k = (case.params[key] for key in ("M", "N", "K"))
    q = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.int64)
    words = (q.reshape(n, k // 8, 8) << (4 * torch.arange(8))).sum(-1)
    scales = torch.rand(n, k // GROUP, generator=gen) * 0.01 + 0.005
    biases = -7.5 * scales + torch.randn(n, k // GROUP, generator=gen) * 1e-3
    return {
        "x": torch.randn(m, k, generator=gen).to(torch.float16),
        # The words' bits as int32: torch has few uint32 ops.
        "w": torch.from_numpy(words.numpy().astype(np.uint32).view(np.int32)),
        "scales": scales.to(torch.float16),
        "biases": biases.to(torch.float16),
    }


def dequantize(
    w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    n = w.shape[0]
    shifts = 4 * torch.arange(8, device=w.device, dtype=torch.int32)
    q = ((w[:, :, None] >> shifts) & 0xF).reshape(n, -1)
    groups = q.reshape(n, scales.shape[1], GROUP).to(dtype)
    deq = groups * scales[:, :, None].to(dtype) + biases[:, :, None].to(dtype)
    return deq.reshape(n, -1)


def reference(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    xd, wd, sd, bd = (t.to("mps") for t in (x, w, scales, biases))
    return (xd.float() @ dequantize(wd, sd, bd, torch.float32).T).cpu()


def eager(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    return x @ dequantize(w, scales, biases, x.dtype).T


def helion(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor
) -> torch.Tensor:
    return affine_qmm_rounded(x, w.view(torch.int16), scales, biases)


def mlx(x: mx.array, w: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
    import mlx.core as mx

    return mx.quantized_matmul(
        x,
        w.view(mx.uint32),
        scales,
        biases,
        transpose=True,
        group_size=GROUP,
        bits=BITS,
    )
