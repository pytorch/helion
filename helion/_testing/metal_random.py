"""Shared kernels for Metal uniform RNG source and numerical tests."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

#: A block of 8 on two threads, four lanes each: one vector run per thread.
LANE_RUNS = helion.Config(block_sizes=[8], num_threads=[2])
#: Row and column lanes, so a row's draw can leave the column lane loop.
ROW_LANES = helion.Config(block_sizes=[8, 32], num_threads=[2, 8])


@helion.kernel(backend="metal", static_shapes=True)
def explicit_uniform(
    helion_philox_uniform: torch.Tensor,
    seed: torch.Tensor,
    out: torch.Tensor,
    bf: torch.Tensor,
) -> None:
    for tile in hl.tile(helion_philox_uniform.numel()):
        values = hl.rand([], seed=seed[()], offsets=helion_philox_uniform[tile])
        out[tile] = values
        bf[tile] = values.to(torch.bfloat16)


@helion.kernel(backend="metal", static_shapes=True)
def tiled_uniform(out: torch.Tensor) -> None:
    for row, col in hl.tile(out.shape):
        out[row, col] = hl.rand([row, col], seed=-0x123456789ABC)


@helion.kernel(backend="metal", static_shapes=True)
def int_seed_uniform(x: torch.Tensor, seed: int) -> torch.Tensor:
    """Draws under an int argument, scaling ``x``'s elements."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] * hl.rand([tile], seed=seed)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def repeated_block_uniform(
    offsets: torch.Tensor, seed: torch.Tensor, out: torch.Tensor
) -> None:
    """Both ``:`` slices share one block, which each position of it indexes
    on its own (``repeated_blocks``)."""
    for row in hl.tile(offsets.size(0)):
        out[row, :, :] = hl.rand([], seed=seed[()], offsets=offsets[row, :, :])


@helion.kernel(backend="metal", static_shapes=True)
def row_uniform(
    x: torch.Tensor, offsets: torch.Tensor, seed: torch.Tensor
) -> torch.Tensor:
    """One draw per row, scaling the row's columns."""
    out = torch.empty_like(x)
    for row, col in hl.tile(x.shape):
        draw = hl.rand([], seed=seed[()], offsets=offsets[row])
        out[row, col] = x[row, col] * draw[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def literal_width_uniform(offsets: torch.Tensor, seed: torch.Tensor) -> torch.Tensor:
    """Draws at counters of a literal width that hold a 64-wide tile's
    columns (``literal_dims``)."""
    m, n = offsets.shape
    out = torch.empty([m, n], dtype=torch.float32, device=offsets.device)
    for row, col in hl.tile([m, n], block_size=[None, 64]):
        counters = hl.full([row, 64], 1, dtype=offsets.dtype) + offsets[row, col]
        out[row, col] = hl.rand([], seed=seed[()], offsets=counters)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def matmul_uniform(
    x: torch.Tensor, y: torch.Tensor, offsets: torch.Tensor, seed: torch.Tensor
) -> torch.Tensor:
    """A matmul whose epilogue adds a draw at each element."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        draw = hl.rand([], seed=seed[()], offsets=offsets[tile_m, tile_n])
        out[tile_m, tile_n] = acc + draw
    return out
