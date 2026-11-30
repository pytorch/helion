"""Reference decodes and inputs for the ``hl.dot_scaled`` tests: E2M1 operands,
E8M0-scaled contractions and UE4M3 scales, as ``hl.dot_scaled`` documents them."""

from __future__ import annotations

import torch

# E2M1 magnitudes by code; bit 3 is the sign.
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1(packed: torch.Tensor, dim: int) -> torch.Tensor:
    """float32 values of packed E2M1 bytes (``uint8``), two per byte along ``dim``,
    the low nibble first: the result is twice as long along ``dim``."""
    dim %= packed.dim()
    codes = torch.stack((packed & 15, packed >> 4), dim + 1).flatten(dim, dim + 1)
    codes = codes.long()
    table = torch.tensor(_E2M1_MAGNITUDES, dtype=torch.float32, device=packed.device)
    return torch.where(codes >= 8, -table[codes % 8], table[codes % 8])


def reference_dot_scaled(
    x: torch.Tensor, x_scale: torch.Tensor, y: torch.Tensor, y_scale: torch.Tensor
) -> torch.Tensor:
    """``x[m, k] * 2**(x_scale[m, k // g] - 127)`` times the same for ``y[k, n]``
    with ``y_scale[n, k // g]``, summed over ``k``: float operands, uint8 E8M0
    scale bytes (``g = K // scale.size(1)``; byte 255 is NaN)."""
    group = x.shape[1] // x_scale.shape[1]
    x_factor = x_scale.view(torch.float8_e8m0fnu).float().repeat_interleave(group, 1)
    y_factor = y_scale.view(torch.float8_e8m0fnu).float().repeat_interleave(group, 1)
    return (x.float() * x_factor) @ (y.float() * y_factor.T)


def with_sign_bits(scale: torch.Tensor, rows: slice | None = None) -> torch.Tensor:
    """``float8_e4m3fn`` scales with the sign bit set in ``rows`` (every row by
    default): the same UE4M3 scales, as ``hl.dot_scaled`` reads them."""
    bits = scale.view(torch.uint8).clone()
    bits[slice(None) if rows is None else rows] |= 0x80
    return bits.view(torch.float8_e4m3fn)
