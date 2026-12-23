"""GB300 BF16 matrix product with a full-shape residual."""

from __future__ import annotations

from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl

CASES = {
    ((4096, 4096, 4096), "NN"): (224, True, True),
    ((4096, 4096, 4096), "NT"): (256, True, True, 2),
}


@helion.aot_kernel(backend="cute", static_shapes=True)
def addmm_kernel(
    residual: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    n = b.size(1)
    out = torch.empty_like(residual)
    for i, j in hl.tile([m, n]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, a[i, t], b[t, j])
        out[i, j] = acc + residual[i, j].float()
    return out


def addmm_cute(
    residual: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    # With two contiguous operands the faster layout computes the transpose.
    # All four transposes are views, including the final contiguous result.
    if b.is_contiguous():
        return addmm_kernel(residual.T, b.T, a.T).T
    return addmm_kernel(residual, a, b)


def reference(residual: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Give the compiled reference its own frame. Compiling the builtin
    # shares a recompile budget with the other matrix benchmarks.
    return torch.addmm(residual, a, b)


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_matrix_bench.py")
    return bench.measure(
        addmm_cute, reference, CASES, add_residual=True, verbose=verbose
    )


if __name__ == "__main__":
    main()
