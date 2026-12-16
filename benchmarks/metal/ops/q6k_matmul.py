"""q6k_matmul: fp16 activations times GGUF Q6_K weights, read as raw bytes.

A Q6_K super-block packs 256 weights into 210 bytes (llama.cpp's
``block_q6_K``): low nibbles ql[128], high two-bit pairs qh[64], 16 int8
sub-block scales and an fp16 scale d; weight = d * scale * (code - 32) for
its 6-bit code.  Q4_K_M GGUF files keep some of an LLM's linears (the FFN
down projections, the output head) in this format.

- helion: ``q6k_qmm``, a Python kernel that decodes the bytes inside the
  matmul; the autotuner picks the lowering per shape.  Its precision is
  that of the mlx provider's llama.cpp kernels: at one row their
  mat-vec's exact products, with the scales applied to float32 partial
  sums (each 16-weight group's sum scaled once; llama.cpp places its
  multiplications and additions differently, which changes only float32
  rounding); from two rows their mat-mat's weights rounded to fp16.
- mlx: MLX has no Q6_K format, so this provider runs llama.cpp's
  hand-written Q6_K Metal kernels (mat-vec at one row, mat-mat above, as
  ExecuTorch's MLX backend runs them) through ``mx.fast.metal_kernel``
  (``_llama_q6k``).
- torch_eager: dequantizes W in float32 with tensor ops, rounds it to fp16
  and multiplies; torch_compile compiles the same.

The reference dequantizes and multiplies in float32 on the GPU.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ._llama_q6k import q6k_linear
from ._llm_kernels import Q6K_BLOCK_BYTES
from ._llm_kernels import QK_K
from ._llm_kernels import q6k_qmm

if TYPE_CHECKING:
    import mlx.core as mx

    from ..manifest import Case

MODE = "fwd"
HELION_KERNELS = (q6k_qmm,)


def inputs(case: Case, gen: torch.Generator) -> dict[str, torch.Tensor]:
    m, n, k = (case.params[key] for key in ("M", "N", "K"))
    nb = k // QK_K
    blocks = torch.randint(
        0, 256, (n, nb, Q6K_BLOCK_BYTES), generator=gen, dtype=torch.uint8
    )
    scales = torch.randint(-64, 64, (n, nb, 16), generator=gen, dtype=torch.int8)
    d = (torch.rand(n, nb, generator=gen) * 2e-4 + 5e-5).to(torch.float16)
    blocks[:, :, 192:208] = scales.view(torch.uint8)
    blocks[:, :, 208:210] = d.view(torch.uint8).reshape(n, nb, 2)
    return {
        "x": torch.randn(m, k, generator=gen).to(torch.float16),
        "weight": blocks.reshape(n, nb * Q6K_BLOCK_BYTES),
    }


def dequantize(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """[N, K / 256 * 210] uint8 -> [N, K] (llama.cpp's dequantize_row_q6_K)."""
    n = weight.shape[0]
    b = weight.reshape(n, -1, Q6K_BLOCK_BYTES)
    nb = b.shape[1]
    ql = b[:, :, :128].to(torch.int32).reshape(n, nb, 2, 2, 32)  # [h, g % 2, l]
    qh = b[:, :, 128:192].to(torch.int32).reshape(n, nb, 2, 32)  # [h, l]
    sc = b[:, :, 192:208].contiguous().view(torch.int8).to(dtype)
    d = b[:, :, 208:210].contiguous().view(torch.float16).to(dtype)  # [n, nb, 1]
    lo = torch.stack(
        [
            ql[:, :, :, 0] & 0xF,
            ql[:, :, :, 1] & 0xF,
            ql[:, :, :, 0] >> 4,
            ql[:, :, :, 1] >> 4,
        ],
        dim=3,
    )  # [n, nb, h, g, l]
    hi = torch.stack([(qh >> (2 * g)) & 3 for g in range(4)], dim=3)
    code = (lo | (hi << 4)) - 32
    scale = sc.reshape(n, nb, 2, 4, 2).repeat_interleave(16, dim=-1)  # [h, g, l]
    w = d[:, :, :, None, None] * scale * code.to(dtype)
    return w.reshape(n, nb * QK_K)


def reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # d (fp16: 11 significant bits) * scale (int8: at most 7) * (code - 32)
    # (in [-32, 31]: at most 5) has at most 23 significant bits, and each
    # product of the left-to-right chain fits float32's 24, so the float32
    # dequantization is exact.
    w = dequantize(weight.to("mps"), torch.float32)
    return (x.to("mps").float() @ w.T).cpu()


def eager(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x @ dequantize(weight, torch.float32).to(x.dtype).T


def helion(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return q6k_qmm(x, weight)


def mlx(x: mx.array, weight: mx.array) -> mx.array:
    return q6k_linear(x, weight)
