"""FP32 row-wise weight normalization with saved norms on GB300."""

from __future__ import annotations

from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl

SHAPE = (4096, 256)

_TINY = torch.finfo(torch.float32).tiny


@helion.aot_kernel(
    backend="cute", static_shapes=True, fast_math=False, cute_exact_division=True
)
def weight_norm_cute(
    v: torch.Tensor, g: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """FlagGems' contiguous dim-0 interface, including the saved row norms."""
    assert v.ndim == 2 and g.shape == (v.size(0),)
    weights = torch.empty_like(v)
    norms = torch.empty_like(g)
    for rows in hl.tile(v.size(0)):
        x = v[rows, :].float()
        norm = torch.sqrt((x * x).sum(1) + _TINY)
        norms[rows] = norm.to(g.dtype)
        weights[rows, :] = ((x / norm[:, None]) * g[rows].float()[:, None]).to(v.dtype)
    return weights, norms


def reference(v: torch.Tensor, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norms = torch.sqrt(v.square().sum(1) + _TINY)
    return (v / norms[:, None]) * g[:, None], norms


def inputs(rows: int, columns: int) -> tuple[torch.Tensor, torch.Tensor]:
    v = torch.randn((rows, columns), device="cuda", dtype=torch.float32)
    return v, torch.randn(rows, device=v.device, dtype=v.dtype)


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_torch_bench.py")
    return bench.measure(
        weight_norm_cute,
        reference,
        inputs,
        (SHAPE,),
        verbose=verbose,
        rtol=1.3e-5,
        atol=1e-6,
    )


if __name__ == "__main__":
    main()
