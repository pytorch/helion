"""Row reductions that read an operand only after their reductions, the
structure ``cute_early_sweep_loads`` is offered for (a BatchNorm's residual),
with eager references.  Shared by the GPU-free and the GPU tests of the knob.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def residual_rows(x: torch.Tensor, res: torch.Tensor, out: torch.Tensor) -> None:
    """``out = norm(x) + res`` over the last dim of 2-D rows: ``res`` is read
    after the mean and the variance."""
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :].to(torch.float32)
        mean = torch.mean(row, -1, keepdim=True)
        centered = row - mean
        var = torch.mean(centered * centered, -1, keepdim=True)
        normed = centered * torch.rsqrt(var + 1e-5)
        out[tile_m, :] = (normed + res[tile_m, :].to(torch.float32)).to(out.dtype)


def residual_rows_reference(x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    row = x.float()
    mean = row.mean(-1, keepdim=True)
    var = ((row - mean) ** 2).mean(-1, keepdim=True)
    return ((row - mean) * torch.rsqrt(var + 1e-5) + res.float()).to(x.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def channel_residual(x: torch.Tensor, res: torch.Tensor, out: torch.Tensor) -> None:
    """A training BatchNorm's normalize-and-add over two flat [C, 7, 7]
    images, as helion.inductor writes it: channel ``c`` is the row
    ``49 * c + 49 * C * (r // 49) + r % 49`` for ``r`` in 98, which pads any
    tile of threads, and the residual is gathered at the same elements after
    the statistics."""
    channels = x.size(0) // 98
    for tile_c in hl.tile(channels):
        rdim = hl.zeros([tile_c, 98]).size(1)
        r = hl.arange(rdim)
        index = (
            49 * tile_c.index.reshape([tile_c, 1])  # pyrefly: ignore
            + 49 * channels * (r // 49)
            + r % 49
        )
        row = x[index].to(torch.float32)
        mean = torch.mean(row, -1, keepdim=True)
        centered = row - mean
        var = torch.mean(centered * centered, -1, keepdim=True)
        normed = centered * torch.rsqrt(var + 1e-5)
        out[index] = (normed + res[index].to(torch.float32)).to(out.dtype)


def channel_residual_reference(x: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    """What ``channel_residual`` stores, in eager PyTorch."""
    image = x.float().view(2, -1, 49)
    mean = image.mean((0, 2), keepdim=True)
    var = ((image - mean) ** 2).mean((0, 2), keepdim=True)
    normed = (image - mean) * torch.rsqrt(var + 1e-5)
    return (normed.reshape(-1) + res.float()).to(x.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def weighted_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    """A LayerNorm's ``norm(x) * w``: ``w[:]`` is read after the reductions
    too, but every row shares it."""
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :].to(torch.float32)
        mean = torch.mean(row, -1, keepdim=True)
        centered = row - mean
        var = torch.mean(centered * centered, -1, keepdim=True)
        normed = centered * torch.rsqrt(var + 1e-5)
        out[tile_m, :] = (normed * w[:].to(torch.float32)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def residual_first_rows(x: torch.Tensor, res: torch.Tensor, out: torch.Tensor) -> None:
    """``norm(x + res)``: the residual feeds the reductions."""
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :].to(torch.float32) + res[tile_m, :].to(torch.float32)
        mean = torch.mean(row, -1, keepdim=True)
        centered = row - mean
        var = torch.mean(centered * centered, -1, keepdim=True)
        out[tile_m, :] = (centered * torch.rsqrt(var + 1e-5)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def residual_rows_in_place(x: torch.Tensor, res: torch.Tensor) -> None:
    """``res += norm(x)``: the late read is of the tensor the last sweep
    stores."""
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :].to(torch.float32)
        mean = torch.mean(row, -1, keepdim=True)
        centered = row - mean
        var = torch.mean(centered * centered, -1, keepdim=True)
        normed = centered * torch.rsqrt(var + 1e-5)
        res[tile_m, :] = (normed + res[tile_m, :].to(torch.float32)).to(res.dtype)
