"""Log of the sum of exponentials of each FP32 row on a GB300."""

from __future__ import annotations

from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl


@helion.aot_kernel(backend="cute", static_shapes=True)
def logsumexp_cute(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty((x.size(0),))
    for row in hl.tile(x.size(0)):
        val = x[row, :]
        maximum = torch.amax(val, dim=1)
        shift = torch.where(torch.isinf(maximum), 0.0, maximum)
        out[row] = torch.log(torch.exp(val - shift[:, None]).sum(1)) + shift
    return out


_triton_kernel = helion.kernel(logsumexp_cute.fn, backend="triton", static_shapes=True)


def reference(x: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(x, dim=1)


def inputs() -> tuple:
    x = torch.randn((8192, 4096), device="cuda", dtype=torch.float32)
    return (x,)


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_row_bench.py")
    return bench.measure(
        logsumexp_cute,
        _triton_kernel,
        inputs(),
        reference,
        _TRITON_CONFIG,
        verbose=verbose,
    )


_TRITON_CONFIG = {
    "block_sizes": [1],
    "reduction_loops": [None],
    "range_unroll_factors": [0],
    "range_warp_specializes": [None],
    "range_num_stages": [0],
    "range_multi_buffers": [None],
    "range_flattens": [None],
    "load_eviction_policies": ["first", "last", "first"],
    "num_warps": 4,
    "num_stages": 1,
    "indexing": ["pointer", "tensor_descriptor", "pointer", "tensor_descriptor"],
    "atomic_indexing": [],
    "pid_type": "flat",
    "host_tensor_descriptors": False,
    "reduction_fusion": False,
}


if __name__ == "__main__":
    main()
