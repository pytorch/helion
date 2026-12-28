"""FP32 matrix-vector product with a vector bias on GB300."""

from __future__ import annotations

from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl

SHAPES = ((4096, 4096), (1024, 65536))


@helion.aot_kernel(backend="cute", static_shapes=True)
def addmv_cute(bias: torch.Tensor, a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    assert bias.shape == (m,) and v.shape == (k,)
    out = torch.empty_like(bias)
    for r in hl.tile(m):
        out[r] = (a[r, :].float() * v[:].float()).sum(1) + bias[r].float()
    return out


def reference(bias: torch.Tensor, a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.addmv(bias, a, v)


def inputs(m: int, k: int) -> tuple[torch.Tensor, ...]:
    a = torch.randn((m, k), device="cuda", dtype=torch.float32)
    return torch.randn_like(a[:, 0]), a, torch.randn_like(a[0])


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_torch_bench.py")
    return bench.measure(
        addmv_cute, reference, inputs, SHAPES, verbose=verbose, rtol=1.3e-5, atol=0.002
    )


if __name__ == "__main__":
    main()
