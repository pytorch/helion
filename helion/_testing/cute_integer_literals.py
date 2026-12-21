"""Generic pointwise comparisons with integer literals at and beyond the
ends of the tensor's dtype: signed Int32, and unsigned 16- and 32-bit."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="cute", autotune_effort="none")
def integer_literal_comparisons(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((8, x.numel()), dtype=torch.bool, device=x.device)
    for tile in hl.tile(x.numel()):
        value = x[tile]
        out[0, tile] = value < 2**31
        out[1, tile] = value >= -(2**31) - 1
        out[2, tile] = value == 2**32
        out[3, tile] = value != -(2**32) - 1
        out[4, tile] = value <= 2**31 - 1
        out[5, tile] = value < -(2**31)
        out[6, tile] = value > -(2**32)
        out[7, tile] = value <= 2**32 + 1
    return out


def integer_literal_inputs(device: torch.device) -> torch.Tensor:
    values = torch.tensor(
        [-(2**31), -(2**31) + 1, -1, 0, 1, 2**31 - 2, 2**31 - 1],
        dtype=torch.int32,
        device=device,
    )
    return values.repeat(6)[:37]


def integer_literal_reference(x: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            x < 2**31,
            x >= -(2**31) - 1,
            x == 2**32,
            x != -(2**32) - 1,
            x <= 2**31 - 1,
            x < -(2**31),
            x > -(2**32),
            x <= 2**32 + 1,
        ]
    )


@helion.kernel(backend="cute", autotune_effort="none")
def unsigned_literal_equalities(x: torch.Tensor) -> torch.Tensor:
    """``x`` is uint32; its uint16 values are converted in the kernel (the
    backend takes no uint16 tensor)."""
    out = torch.empty((12, x.numel()), dtype=torch.bool, device=x.device)
    for tile in hl.tile(x.numel()):
        value = x[tile]
        out[0, tile] = value == 2**32
        out[1, tile] = value != -1
        out[2, tile] = value == 2**40 + 5
        out[3, tile] = value != 2**32 + 1
        out[4, tile] = (value * -1) == 1
        out[5, tile] = (value * 4294967295) == 1
        narrow = value.to(torch.uint16)
        out[6, tile] = narrow == 2**16
        out[7, tile] = narrow != -1
        out[8, tile] = narrow == 2**40 + 5
        out[9, tile] = narrow != 2**16 + 1
        out[10, tile] = (narrow * 3) == 1
        out[11, tile] = (narrow * 65535) == 1
    return out


def unsigned_literal_reference(x: torch.Tensor) -> torch.Tensor:
    narrow = x.to(torch.uint16)
    return torch.stack(
        [
            x == 2**32,
            x != -1,
            x == 2**40 + 5,
            x != 2**32 + 1,
            (x * -1) == 1,
            (x * 4294967295) == 1,
            narrow == 2**16,
            narrow != -1,
            narrow == 2**40 + 5,
            narrow != 2**16 + 1,
            (narrow * 3) == 1,
            (narrow * 65535) == 1,
        ]
    )
