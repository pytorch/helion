"""int4_gemm: bf16 activations times int4 weights in [-8, 6], no scales.

Each provider reads the weights in its own library's format, packed outside
timing:

- Helion gets the format of the example's ``matmul_bf16_int4``, which
  ``int4_gemm_tritonbench`` packs for backends other than Triton: two int4
  values per int8 along K, row 2i in the low nibble, row-major [K/2, N].  It
  runs ``_int4_gemm_metal``'s copy of the example's kernel, which skips the
  zero fill of its output (see its docstring).
- MLX gets its native 4-bit format (``w + 8`` with scale 1 and bias -8), the
  layout ``mx.quantized_matmul`` reads.
- torch gets PyTorch's int4 weight-only format (``_int4pack.py``): the
  codes ``w + 8``, converted on the GPU by
  ``torch._convert_weight_to_int4pack`` (``to_mps``), with a scale of 1 and
  a zero of 0 per group of 64 (MLX's group, so both read the same bytes of
  scales), as ``torch._weight_int4pack_mm`` dequantizes
  ``(q - 8) * scale + zero``.  Torch eager takes PyTorch's faster route for
  the row count (``_int4pack.takes_kernel`` at ``EAGER_MAX_ROWS``): at few
  rows that kernel, PyTorch's own int4 matmul on MPS, which runs one mat-vec
  per row; from more rows the example's ``reference_matmul_bf16_int4``, which
  unpacks Helion's packed weight to bf16 with int8 shifts, then
  multiplies.  torch_compile compiles the same function at its own cutoff:
  Inductor calls the kernel, or fuses ``_unpack``, which masks before
  shifting, in place of the example's shifts, which Inductor on MPS
  miscompiles.

The reference runs in float32 on the GPU: the largest rows are 5-15 TFLOP,
and float32 accumulation of these integer-weighted sums is exact far below
bf16 ulp.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from . import _int4pack
from ._int4_gemm_metal import matmul_bf16_int4
from helion._testing import import_example

reference_matmul_bf16_int4 = import_example("int4_gemm").reference_matmul_bf16_int4

if TYPE_CHECKING:
    import mlx.core as mx

    from ..manifest import Case

MODE = "fwd"
HELION_KERNELS = (matmul_bf16_int4,)
GROUP = 64  # quantization group of the MLX and torch formats (scale 1)
# torch eager's row cutoff (``_int4pack.takes_kernel``).  Its dequantize
# route, the example's unpack of the int8 bytes, costs less than
# qmm_affine4's affine dequantize, so it is the faster route from fewer rows:
# on the M5 Max int4pack is faster at every int4_gemm suite cell up to 16
# rows and the example's dequantize at every cell from 64, and the suite has
# no int4_gemm row count from 17 to 63.
EAGER_MAX_ROWS = 16


def inputs(case: Case, gen: torch.Generator) -> dict[str, torch.Tensor]:
    b, seq, k, n = (case.params[key] for key in ("B", "L", "K", "N"))
    w = torch.randint(-8, 7, (k, n), generator=gen, dtype=torch.int32)
    pairs = w.to(torch.int8).reshape(k // 2, 2, n)
    packed = (pairs[:, 0] & 0xF) | (pairs[:, 1] << 4)
    q = (w.T + 8).to(torch.uint8)  # [N, K] in [0, 15]
    nibbles = q.to(torch.int64).reshape(n, k // 8, 8)
    words = (nibbles << (4 * torch.arange(8))).sum(-1)
    return {
        "x": torch.randn(b, seq, k, generator=gen, dtype=torch.bfloat16),
        "w_packed": packed,
        "w_mlx": torch.from_numpy(words.numpy().astype(np.uint32)),
        "scales": torch.ones(n, k // GROUP, dtype=torch.bfloat16),
        "biases": torch.full((n, k // GROUP), -8.0, dtype=torch.bfloat16),
        "w_int4": _int4pack.codes(q),
        "scales_and_zeros": _int4pack.scales_and_zeros(
            torch.ones(n, k // GROUP), torch.zeros(n, k // GROUP), torch.bfloat16
        ),
    }


def to_mps(inputs: dict[str, torch.Tensor], provider: str) -> dict[str, torch.Tensor]:
    """``_int4pack.to_mps`` at int4_gemm's eager cutoff."""
    return _int4pack.to_mps(inputs, provider, max_rows=EAGER_MAX_ROWS)


def _unpack(w_packed: torch.Tensor) -> torch.Tensor:
    """[K/2, N] int8 -> [K, N] bf16.  Masks before shifting, so no int8 shift
    overflows (Inductor on MPS miscompiles ``(w << 4) >> 4``)."""
    lo = ((w_packed & 0xF) ^ 8) - 8
    hi = (((w_packed >> 4) & 0xF) ^ 8) - 8
    k2, n = w_packed.shape
    return torch.stack([lo, hi], dim=1).reshape(2 * k2, n).to(torch.bfloat16)


def reference(
    x: torch.Tensor, w_packed: torch.Tensor, *other_formats: torch.Tensor
) -> torch.Tensor:
    x2d = x.reshape(-1, x.shape[-1]).to("mps", torch.float32)
    return (x2d @ _unpack(w_packed).to("mps", torch.float32)).cpu()


def eager(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_mlx: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    w_int4: torch.Tensor,
    scales_and_zeros: torch.Tensor,
) -> torch.Tensor:
    x2d = x.reshape(-1, x.shape[-1])
    compiled = torch.compiler.is_compiling()
    if _int4pack.takes_kernel(x2d, max_rows=EAGER_MAX_ROWS, compiled=compiled):
        return torch._weight_int4pack_mm(x2d, w_int4, GROUP, scales_and_zeros)
    if compiled:
        return x2d @ _unpack(w_packed)
    return reference_matmul_bf16_int4(x2d, w_packed)


def helion(
    x: torch.Tensor, w_packed: torch.Tensor, *other_formats: torch.Tensor
) -> torch.Tensor:
    return matmul_bf16_int4(x.reshape(-1, x.shape[-1]), w_packed)


def mlx(
    x: mx.array,
    w_packed: mx.array,
    w_mlx: mx.array,
    scales: mx.array,
    biases: mx.array,
    *torch_only: mx.array,
) -> mx.array:
    import mlx.core as mx

    return mx.quantized_matmul(
        x.reshape(-1, x.shape[-1]),
        w_mlx,
        scales,
        biases,
        transpose=True,
        group_size=GROUP,
        bits=4,
    )
