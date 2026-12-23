"""GB300 BF16 batched matrix product with a full-shape residual."""

from __future__ import annotations

from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl

CASES = {
    ((16, 1024, 1024, 1024), "NN"): (256, False, False, 2),
    ((16, 2048, 2048, 2048), "NN"): (256, False, False),
}


@helion.aot_kernel(backend="cute", static_shapes=True)
def baddbmm_cute(
    residual: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    batch, m, k = a.shape
    n = b.size(2)
    out = torch.empty_like(residual)
    for z, i, j in hl.tile([batch, m, n]):
        acc = hl.zeros([z, i, j], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.baddbmm(acc, a[z, i, t], b[z, t, j])
        out[z, i, j] = acc + residual[z, i, j].float()
    return out


def reference(residual: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # The fused epilogue rounds once, after adding the residual.
    return (torch.bmm(a, b, out_dtype=torch.float32) + residual.float()).to(a.dtype)


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_matrix_bench.py")
    return bench.measure(
        baddbmm_cute, reference, CASES, add_residual=True, verbose=verbose
    )


if __name__ == "__main__":
    main()
