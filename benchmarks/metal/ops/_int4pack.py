"""PyTorch's int4 weight-only format: the torch providers' 4-bit weights.

``torch._weight_int4pack_mm(x, w, group, scales_and_zeros)`` multiplies x
[M, K] by a weight PyTorch holds as 4-bit codes q in [0, 15], dequantized per
group of K as ``(q - 8) * scale + zero``.  ``w`` is what
``torch._convert_weight_to_int4pack`` builds on the GPU from the codes, and
the scales and zeros are [K / group, N, 2] in x's dtype.  On MPS (torch
2.16) the kernel takes x in float32, float16 or bfloat16 and groups of 32,
64, 128 or 256.
"""

from __future__ import annotations

import torch
from torch._subclasses.fake_tensor import FakeTensor

# PyTorch's int4 MPS kernel is one mat-vec per row of x, with no
# matrix-unit path, so its cost grows linearly with the rows; dequantizing
# the weight once costs the same at any row count, and the matmul after it
# runs on the matrix units.  The 4-bit operators' torch arms take the kernel
# up to a row count and dequantize past it (``takes_kernel``): PyTorch's
# faster route at either end.  In eager, that is MAX_ROWS: its dequantize
# route runs as several kernels, each a pass over the whole weight.  Under
# torch.compile it is COMPILE_MAX_ROWS: Inductor fuses the dequantization
# into one kernel ahead of the matmul, so that route is the faster one from
# fewer rows.  The suite has no row count from 65 to 511, or from 17 to 63,
# so either threshold's exact value in those ranges moves no suite cell.
MAX_ROWS = 64
COMPILE_MAX_ROWS = 16

# The int4pack tiling parameter (2, 4 or 8).  On MPS it shapes only the
# packed weight's 4-D view (the bytes and the kernel are the same for each);
# 2 asks the least of K (a multiple of 32).
INNER_K_TILES = 2


def codes(q: torch.Tensor) -> torch.Tensor:
    """Codes [N, K] in [0, 15] as ``torch._convert_weight_to_int4pack`` takes
    them: [N, K / 2] uint8, code 2i in the high nibble."""
    q = q.to(torch.uint8)
    return (q[:, 0::2] << 4) | q[:, 1::2]


def scales_and_zeros(
    scales: torch.Tensor, zeros: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Per-group scales and zeros [N, K / group] as
    ``torch._weight_int4pack_mm`` takes them: [K / group, N, 2] in
    ``dtype``, the activations'."""
    return torch.stack([scales, zeros], dim=-1).transpose(0, 1).contiguous().to(dtype)


def rows(x: torch.Tensor) -> int:
    """x's rows: the product of every dimension but K, the last."""
    return x.numel() // x.shape[-1]


def takes_kernel(x: torch.Tensor, compiled: bool | None = None) -> bool:
    """Whether a torch arm multiplies x by PyTorch's int4 kernel rather than
    dequantizing the weight: up to MAX_ROWS rows in eager, COMPILE_MAX_ROWS
    under torch.compile (``compiled``; by default, whether this call is being
    compiled)."""
    if compiled is None:
        compiled = torch.compiler.is_compiling()
    return rows(x) <= (COMPILE_MAX_ROWS if compiled else MAX_ROWS)


def to_mps(inputs: dict[str, torch.Tensor], provider: str) -> dict[str, torch.Tensor]:
    """``provider``'s inputs with ``w_int4``'s codes converted, on the GPU, to
    PyTorch's int4pack weight (``providers.mps_inputs``); as they are when
    the provider dequantizes at x's rows (``takes_kernel``)."""
    if not takes_kernel(inputs["x"], compiled=provider == "torch_compile"):
        return inputs
    codes = inputs["w_int4"]
    n, half_k = codes.shape
    # The conversion writes N * K / 2 bytes into a buffer that holds them
    # only at these sizes, and checks neither; a fake conversion (eager's
    # dtypes, ``harness.expected_dtypes``) writes nothing.
    k_step = 16 * INNER_K_TILES
    if not isinstance(codes, FakeTensor) and (n % 8 or (2 * half_k) % k_step):
        raise ValueError(
            f"int4pack needs N % 8 == 0 and K % {k_step} == 0, "
            f"not N={n}, K={2 * half_k}"
        )
    w_int4 = torch._convert_weight_to_int4pack(codes, INNER_K_TILES)
    return {**inputs, "w_int4": w_int4}
