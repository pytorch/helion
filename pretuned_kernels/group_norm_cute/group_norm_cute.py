"""FP32 group normalization with saved input and statistics on GB300."""

from __future__ import annotations

from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl

SHAPE = (128, 512, 512)


@helion.aot_kernel(backend="cute", static_shapes=True)
def group_norm_cute(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    groups: hl.constexpr,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Save the input, statistics and power-of-two group width for backward."""
    batch, channels, spatial = x.size()
    assert weight.shape == bias.shape == (channels,)
    assert groups > 0 and channels % groups == 0
    per_group = channels // groups
    width = per_group * spatial
    assert width > 0 and width <= 65536 and width & (width - 1) == 0
    values = x.view(batch * groups, width)
    y = torch.empty_like(values)
    mean = x.new_empty(batch * groups)
    rstd = x.new_empty(batch * groups)

    for row in hl.tile(batch * groups):
        v = values[row, :].float()
        mu = torch.sum(v, dim=1) / width
        # Center first to preserve the variance when the mean is large.
        centered = v - mu[:, None]
        var = torch.sum(centered * centered, dim=1) / width
        inv = torch.rsqrt(var + eps)
        base = (row.index % groups) * per_group
        index = base[:, None] + (hl.arange(width) // spatial)[None, :]
        normalized = centered * inv[:, None]
        y[row, :] = (normalized * weight[index].float() + bias[index].float()).to(
            x.dtype
        )
        mean[row] = mu.to(x.dtype)
        rstd[row] = inv.to(x.dtype)

    return (
        y.view(x.shape),
        x.view(x.shape),
        mean.view(batch, groups),
        rstd.view(batch, groups),
        width,
    )


def reference(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, groups: int, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    batch, channels, spatial = x.shape
    v = x.view(batch, groups, -1)
    var, mean = torch.var_mean(v, dim=-1, correction=0)
    rstd = torch.rsqrt(var + eps)
    y = (v - mean.unsqueeze(-1)) * rstd.unsqueeze(-1)
    out = y.view(batch, channels, spatial) * weight[:, None] + bias[:, None]
    return out, x, mean, rstd, v.size(-1)


def inputs(batch: int, channels: int, spatial: int) -> tuple:
    x = torch.randn((batch, channels, spatial), device="cuda", dtype=torch.float32)
    return x, x.new_ones((channels,)), x.new_zeros((channels,)), 128, 1e-6


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_torch_bench.py")
    return bench.measure(
        group_norm_cute,
        reference,
        inputs,
        (SHAPE,),
        verbose=verbose,
        rtol=1.3e-5,
        atol=1e-6,
    )


if __name__ == "__main__":
    main()
