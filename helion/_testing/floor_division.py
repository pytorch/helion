"""A kernel and operands for checking float floor division against eager's."""

from __future__ import annotations

import torch

import helion.language as hl


def floor_divisions(x: torch.Tensor, y: torch.Tensor, divisor: float) -> torch.Tensor:
    """A floor division by a tensor, by a literal, by a scalar argument, of a
    literal, and by a tensor in place."""
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] // y[tile]
        out[1, tile] = x[tile] // 0.1
        out[2, tile] = x[tile] // divisor
        out[3, tile] = 0.7 // y[tile]
        quotient = x[tile]
        quotient.floor_divide_(y[tile])
        out[4, tile] = quotient
    return out


def floor_division_operands(
    dtype: torch.dtype, *, large_quotients: bool, count: int = 2048
) -> tuple[torch.Tensor, torch.Tensor]:
    """CPU dividends and divisors of ``dtype`` whose quotients lie on both
    sides of whole numbers, ``count`` of each kind.

    Random pairs; products ``k * d`` rounded to the dtype, whose exact
    quotient by ``d`` is ``k`` or a hair beside it, with their two
    neighbours; exact multiples of whole divisors and of powers of two; and
    every pair of a few special values: signed zeros, infinities, a NaN,
    subnormals, the dtype's extremes.  ``large_quotients`` adds pairs whose
    quotients are past the integers the dtype holds exactly (2**24 for
    float32), where the last bit of every step shows in the result.
    """
    generator = torch.Generator(device="cpu").manual_seed(0)

    def uniform(low: float, high: float) -> torch.Tensor:
        sample = torch.rand(count, generator=generator, dtype=torch.float64)
        return low + (high - low) * sample

    def whole(low: int, high: int) -> torch.Tensor:
        return torch.randint(low, high, (count,), generator=generator).double()

    def normal(scale: float) -> torch.Tensor:
        return torch.randn(count, generator=generator, dtype=torch.float64) * scale

    sign = torch.where(uniform(0, 1) < 0.25, -1.0, 1.0).double()
    divisor = (uniform(0.01, 3.01) * sign).to(dtype)
    multiple = whole(-200, 200).to(dtype) * divisor
    up = torch.full_like(multiple, float("inf"))
    factor = whole(-300, 300)
    integer = whole(1, 65) * sign
    power = 2.0 ** whole(-6, 7) * sign
    limits = torch.finfo(dtype)
    ordinary = [0.0, -0.0, 1.0, -1.0, 0.1, -0.1, 7.0, 2.5, 33.0]
    extreme = [limits.tiny, -limits.tiny, limits.tiny / 4, limits.max, -limits.max]
    special = torch.tensor(
        [*ordinary, float("inf"), -float("inf"), float("nan"), *extreme],
        dtype=torch.float64,
    )
    pairs = [
        (normal(50.0), normal(3.0)),
        (multiple, divisor),
        (torch.nextafter(multiple, up), divisor),
        (torch.nextafter(multiple, -up), divisor),
        (factor * integer, integer),
        (factor * power, power),
        (special.repeat_interleave(len(special)), special.repeat(len(special))),
        (normal(limits.tiny * 8), normal(limits.tiny * 2)),
    ]
    if large_quotients:
        scale = 1e7 if dtype in (torch.float32, torch.float64) else 3e4
        pairs += [
            (normal(scale), uniform(1e-3, 1.0) * sign),
            (whole(-5000, 5000).to(dtype) * divisor, divisor),
        ]
    return (
        torch.cat([x.to(dtype) for x, _ in pairs]),
        torch.cat([y.to(dtype) for _, y in pairs]),
    )


def same_floats(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """Element-wise: the same value with the same sign of zero, or both NaN."""
    equal = (actual == expected) & (actual.signbit() == expected.signbit())
    return equal | (actual.isnan() & expected.isnan())
