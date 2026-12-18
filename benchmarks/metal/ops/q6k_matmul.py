"""q6k_matmul: fp32 activations times GGUF Q6_K weights, read as raw bytes.

A Q6_K super-block packs 256 weights into 210 bytes (llama.cpp's
``block_q6_K``): low nibbles ql[128], high two-bit pairs qh[64], 16 int8
sub-block scales and an fp16 scale d; weight = d * scale * (code - 32) for
its 6-bit code.  Q4_K_M GGUF files keep some of an LLM's linears (the FFN
down projections, the output head) in this format.  The cell takes
llama.cpp's operands for every provider: fp32 activations, as ggml keeps
them, and an fp32 result.

- mlx: MLX has no Q6_K format, so this provider runs llama.cpp b13311's
  Q6_K Metal kernels, as its Metal backend dispatches them on an M5, through
  ``mx.fast.metal_kernel`` (``_llama_q6k``): at one row the mat-vec
  ``kernel_mul_mv_q6_K_f32``; at 2 to 16 rows the few-row MMA kernel, with
  each weight dequantized to float32 and multiplied in float32 8 x 8
  simdgroup MMAs; past 16 rows ``kernel_mul_mm_tensor_q6_K_f32``, with the
  weights rounded to half and Metal 4's ``matmul2d`` at relaxed precision,
  which on an M5 truncates the activations to TF32's 10 mantissa bits,
  accumulating in float32.
- helion: ``q6k_qmm``, a Python kernel that decodes the bytes inside the
  matmul; the autotuner picks the lowering per shape.  Its precision is
  llama.cpp's for each row count: float32 up to 16 rows (at one row each
  16-weight group's products summed, then scaled once), and past 16 rows
  half weights and the activations rounded to fp16, where llama.cpp
  truncates them to TF32 (see its docstring).
- torch_eager: dequantizes W in float32 with tensor ops and multiplies in
  float32; torch_compile compiles the same.

The reference dequantizes and multiplies in float64 on the CPU.  Every
provider is checked against it at the same bound for the row count, derived
from the inputs (``tolerance``): fp32's up to 16 rows, where every llama.cpp
kernel computes in float32, and fp16's past 16 rows, where it rounds the
weights to half.
"""

from __future__ import annotations

import math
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
        "x": torch.randn(m, k, generator=gen),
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


#: Weights a step of ``reference`` dequantizes, which bounds its float64
#: copy of them to 256 MB.
REFERENCE_WEIGHTS = 1 << 25

#: The most rows llama.cpp b13311 multiplies in float32 (its few-row MMA
#: kernels); past them its tensor mat-mat rounds the weights to half.
FP32_ROWS = 16


def reference(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    # d (fp16: 11 significant bits) * scale (int8: at most 7) * (code - 32)
    # (in [-32, 31]: at most 5) has at most 23 significant bits, so the
    # dequantized weights are exact in float32 and float64 alike.
    xd = x.double()
    step = max(1, REFERENCE_WEIGHTS // x.shape[1])
    parts = [
        xd @ dequantize(weight[rows : rows + step], torch.float64).T
        for rows in range(0, weight.shape[0], step)
    ]
    return torch.cat(parts, dim=1)


def magnitude(x: torch.Tensor, weight: torch.Tensor) -> float:
    """An upper bound, over the outputs, of the size of a dot product's terms,
    sqrt(sum_k (x[m, k] w[n, k])**2): the largest row norm of x times the
    largest weight, 32 |d| max|scale| over the super-blocks (|code - 32| is
    at most 32)."""
    n = weight.shape[0]
    b = weight.reshape(n, -1, Q6K_BLOCK_BYTES)
    d = b[:, :, 208:210].contiguous().view(torch.float16).double().abs()
    scales = b[:, :, 192:208].contiguous().view(torch.int8).double().abs()
    w_max = 32 * (d * scales.amax(dim=-1, keepdim=True)).max().item()
    return x.double().norm(dim=1).max().item() * w_max


def tolerance(x: torch.Tensor, weight: torch.Tensor) -> tuple[float, float]:
    """Every provider's (rtol, atol) against ``reference`` for these inputs
    (the manifest names this module's tolerance), from the error a dot
    product of K terms of ``magnitude`` S takes at each precision:

    - up to 16 rows, where every llama.cpp kernel computes in float32,
      fp32's: the size float32 rounding over the K additions takes in any
      order, its errors adding as a random walk, 2**-23 sqrt(K) S;
    - past 16 rows, where llama.cpp rounds the weights to half and truncates
      the activations to TF32, fp16's: both operands of each product held to
      10 mantissa bits, a relative error of at most 2**-11 for the rounded
      weight and 2**-10 for the truncated activation, within 2**-9 S, and
      2**-10 of the result for truncation's bias toward zero.

    Both take the terms' errors to add as a random walk, as random inputs'
    do; inputs built to round coherently can exceed either.  On the cells'
    inputs the bounds hold float32 results to about 1e-4 of
    the outputs' spread, where weights rounded to half miss them by 10x or
    more."""
    k = x.shape[1]
    scale = magnitude(x, weight)
    if x.shape[0] <= FP32_ROWS:
        return 0.0, 2.0**-23 * math.sqrt(k) * scale
    return 2.0**-10, 2.0**-9 * scale


def extra_gates(
    x: torch.Tensor, weight: torch.Tensor
) -> dict[str, tuple[object, float, float, tuple[str, ...]]]:
    """No further gates: ``reference`` is the cell's one bound."""
    return {}


def eager(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x @ dequantize(weight, torch.float32).T


def helion(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return q6k_qmm(x, weight)


def mlx(x: mx.array, weight: mx.array) -> mx.array:
    return q6k_linear(x, weight)
