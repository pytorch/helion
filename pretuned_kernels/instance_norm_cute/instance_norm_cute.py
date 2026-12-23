"""BF16 affine instance normalization with saved FP32 statistics on GB300."""

from __future__ import annotations

from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl

SHAPE = (16, 16, 1024)


@helion.aot_kernel(backend="cute", static_shapes=True)
def instance_norm_cute(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FlagGems input statistics with affine parameters and no running state."""
    batch, channels, spatial = x.size()
    assert weight.shape == bias.shape == (channels,)
    values = x.view(batch * channels, spatial)
    y = torch.empty_like(values)
    mean = x.new_empty(batch * channels, dtype=torch.float32)
    rstd = x.new_empty(batch * channels, dtype=torch.float32)

    for row in hl.tile(batch * channels):
        v = values[row, :].float()
        mu = torch.sum(v, dim=1) / spatial
        centered = v - mu[:, None]
        inv = torch.rsqrt(torch.sum(centered * centered, dim=1) / spatial + eps)
        c = row.index % channels
        affine = (
            centered * inv[:, None] * weight[c].float()[:, None]
            + bias[c].float()[:, None]
        )
        y[row, :] = affine.to(x.dtype)
        mean[row] = mu
        rstd[row] = inv

    return y.view(x.shape), mean.view(batch, channels), rstd.view(batch, channels)


def reference(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v = x.float()
    mean = v.mean(-1)
    centered = v - mean.unsqueeze(-1)
    rstd = torch.rsqrt(centered.square().mean(-1) + eps)
    y = centered * rstd.unsqueeze(-1)
    out = y * weight.float()[:, None] + bias.float()[:, None]
    return out.to(x.dtype), mean, rstd


def inputs(batch: int, channels: int, spatial: int) -> tuple:
    x = torch.randn((batch, channels, spatial), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, device=x.device, dtype=x.dtype)
    return x, weight, torch.randn_like(weight), 1e-5


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_torch_bench.py")
    return bench.measure(
        instance_norm_cute,
        reference,
        inputs,
        (SHAPE,),
        verbose=verbose,
        rtol=0.008,
        atol=1e-6,
    )


if __name__ == "__main__":
    main()
