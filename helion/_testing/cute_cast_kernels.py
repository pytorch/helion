"""Kernels that convert between fp32 and int64, with their eager references."""

from __future__ import annotations

from typing import Annotated

import torch

import helion
from helion._compiler.rng_utils import philox_rand4x_ref
import helion.language as hl


@helion.kernel(static_shapes=True)
def nearest(x: torch.Tensor, size: Annotated[int, hl.constexpr]) -> torch.Tensor:
    """Row-wise nearest-neighbour resize: every index is bounded by its tile."""
    rows, width = x.shape
    out = torch.empty([rows, size], dtype=x.dtype, device=x.device)
    for row, columns in hl.tile([rows, size]):
        j = torch.clamp((columns.index * (width / size)).to(torch.int64), max=width - 1)
        out[row, columns] = x[row, j]
    return out


def nearest_reference(x: torch.Tensor, size: int) -> torch.Tensor:
    j = (torch.arange(size, device=x.device) * (x.size(1) / size)).to(torch.int64)
    return x[:, j.clamp(max=x.size(1) - 1)]


@helion.kernel(static_shapes=True)
def window_mean(x: torch.Tensor, size: Annotated[int, hl.constexpr]) -> torch.Tensor:
    """The mean of up to three neighbours around a scaled position, where the
    index is also compared and used as a number."""
    width = x.size(0)
    out = torch.empty([size], dtype=torch.float32, device=x.device)
    for columns in hl.tile(size):
        center = (columns.index.float() + 0.5) * (width / size)
        low = torch.clamp((center - 1.0).to(torch.int64), min=0)
        high = torch.clamp((center + 2.0).to(torch.int64), max=width)
        total = hl.zeros([columns], dtype=torch.float32)
        weight = hl.zeros([columns], dtype=torch.float32)
        for step in hl.static_range(3):
            at = low + step
            near = torch.where(at < high, 1.0 - (at.float() - center).abs() / 4.0, 0.0)
            total = total + near * hl.load(x, [at], extra_mask=at < high)
            weight = weight + near
        out[columns] = total / weight
    return out


def window_mean_reference(x: torch.Tensor, size: int) -> torch.Tensor:
    width = x.size(0)
    center = (torch.arange(size, device=x.device).float() + 0.5) * (width / size)
    low = (center - 1.0).to(torch.int64).clamp(min=0)
    high = (center + 2.0).to(torch.int64).clamp(max=width)
    total, weight = torch.zeros_like(center), torch.zeros_like(center)
    for step in range(3):
        at = low + step
        near = torch.where(at < high, 1.0 - (at.float() - center).abs() / 4.0, 0.0)
        total += near * torch.where(at < high, x[at.clamp(max=width - 1)], 0.0)
        weight += near
    return total / weight


@helion.kernel(static_shapes=True)
def casts(
    x: torch.Tensor, n: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Conversions whose 64 bits are read or needed, for x fp32 and n int64."""
    loaded, scaled, stored = (torch.empty_like(n) for _ in range(3))
    number = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        # A loaded float may be a NaN or lie outside int32.
        loaded[tile] = x[tile].to(torch.int64)
        # The product passes 2**31 within the tile's extent.
        scaled[tile] = (tile.index * 1.0e8).to(torch.int64)
        stored[tile] = (tile.index * 0.75).to(torch.int64) * 3_000_000_000
        number[tile] = n[tile].float() + torch.clamp(n[tile], 0, 1000).float() * 0.5
    return loaded, scaled, stored, number


def casts_reference(
    x: torch.Tensor, n: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    index = torch.arange(x.size(0), device=x.device)
    return (
        x.to(torch.int64),
        (index * 1.0e8).to(torch.int64),
        (index * 0.75).to(torch.int64) * 3_000_000_000,
        n.float() + n.clamp(0, 1000).float() * 0.5,
    )


@helion.kernel(static_shapes=True)
def shifted(
    x: torch.Tensor, scale: Annotated[float, hl.constexpr]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Indices of tiles that start at 40, in a root loop and in a nested one."""
    root, nested = (
        torch.zeros([x.size(0)], dtype=torch.int64, device=x.device) for _ in range(2)
    )
    for tile in hl.tile(40, x.size(0)):
        root[tile] = (tile.index * scale).to(torch.int64)
    for _ in hl.grid(1):
        for part in hl.tile(40, x.size(0), block_size=8):
            nested[part] = (part.index * scale).to(torch.int64)
    return root, nested


def shifted_reference(x: torch.Tensor, scale: float) -> tuple[torch.Tensor, ...]:
    index = torch.arange(x.size(0), device=x.device)
    values = (index * scale).to(torch.int64) * (index >= 40)
    return values, values


@helion.kernel(static_shapes=True)
def masked(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The low bits of int64 values as numbers: what a mask keeps fits int32, or
    fits it after the offset that makes a signed word of an unsigned one."""
    low, word = (torch.empty([x.size(0)], device=x.device) for _ in range(2))
    for tile in hl.tile(x.size(0)):
        low[tile] = (x[tile] & 1023).float()
        word[tile] = ((x[tile] & 0xFFFFFFFF) - 0x80000000).float()
    return low, word


def masked_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (x & 1023).float(), ((x & 0xFFFFFFFF) - 0x80000000).float()


@helion.kernel(static_shapes=True)
def nearest_2d(x: torch.Tensor, size: Annotated[int, hl.constexpr]) -> torch.Tensor:
    """x [rows, cols] resized to [size, size], reading through broadcast indices."""
    out = torch.empty([size, size], dtype=x.dtype, device=x.device)
    for i, j in hl.tile([size, size]):
        row = (i.index * (x.size(0) / size)).to(torch.int64)
        col = (j.index * (x.size(1) / size)).to(torch.int64)
        out[i, j] = x[row[:, None], col[None, :]]
    return out


def nearest_2d_reference(x: torch.Tensor, size: int) -> torch.Tensor:
    at = torch.arange(size, device=x.device)
    rows, cols = ((at * (n / size)).to(torch.int64) for n in x.shape)
    return x[rows[:, None], cols[None, :]]


@helion.kernel(static_shapes=True)
def rounded(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [2] int64.  Values that would fit int32 if fp32 held 16777217 and an int64
    fill its half: fp32 rounds the first down, and the fill drops the second."""
    index = torch.empty([2], dtype=torch.int64, device=x.device)
    number = torch.empty([2], dtype=torch.float32, device=x.device)
    for t in hl.tile(2):
        step = (t.index + 16777217) - 16777217.0
        index[t] = (step * 1500000000.0).to(torch.int64)
        half = hl.full([t], 0.5, dtype=torch.int64)
        number[t] = (((x[t] & 1) + half - 1) * 3000000000).to(torch.float32)
    return index, number


def rounded_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    at = torch.arange(2, dtype=torch.int32, device=x.device)
    step = (at + 16777217) - 16777217.0
    index = (step * 1500000000.0).to(torch.int64)
    return index, (((x & 1) - 1) * 3000000000).to(torch.float32)


@helion.kernel(static_shapes=True)
def uniforms(out: torch.Tensor, seed: int) -> torch.Tensor:
    """out [n, 4]: the four numbers that ``hl.rand4x`` draws for each row."""
    for row in hl.tile(out.size(0)):
        a, b, c, d = hl.rand4x(seed, offsets=row.index.to(torch.int64))
        out[row, 0] = a
        out[row, 1] = b
        out[row, 2] = c
        out[row, 3] = d
    return out


def uniforms_reference(out: torch.Tensor, seed: int) -> torch.Tensor:
    rows = torch.arange(out.size(0), device=out.device)
    return torch.stack(philox_rand4x_ref(seed, rows), dim=1)


@helion.kernel(static_shapes=True)
def folded_ranks(x: torch.Tensor, k: int) -> torch.Tensor:
    """The columns of the ``k`` greatest values of each row, counted from the ninth,
    as magnitudes: the sign fold of a random word, in a register top-k."""
    k = hl.specialize(k)
    out = torch.empty((x.size(0), k), dtype=torch.int64, device=x.device)
    for row in hl.tile(x.size(0)):
        _, index = torch.topk(x[row, :], k, dim=-1)
        signed = ((index - 9 + 2**31) & 0xFFFFFFFF) - 2**31
        out[row, :] = torch.where(signed < 0, -signed - 1, signed)
    return out


FOLDED_RANKS_CONFIG = {
    "block_sizes": [1],
    "cute_topk_lanes_per_row": 4,
    "cute_topk_rows_per_block": 4,
    "cute_topk_vector_width": 8,
    "cute_topk_output_vector_width": 4,
    "cute_topk_selection_layout": "distributed",
    "cute_topk_sort_network": "compact_pruned",
    "cute_topk_value_mode": "decode",
    "cute_topk_rank_mode": "ordinal",
}
