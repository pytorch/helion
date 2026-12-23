"""BF16 row normalization with the inverse L2 norm saved in FP32 on a GB300."""

from __future__ import annotations

from pathlib import Path

import torch

import helion
from helion._testing import import_path
import helion.language as hl


@helion.aot_kernel(backend="cute", static_shapes=True)
def l2_normalize_cute(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    inv = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        val = x[row, :].float()
        scale = 1.0 / torch.sqrt(torch.sum(val * val, dim=1) + eps)
        out[row, :] = (val * scale[:, None]).to(x.dtype)
        inv[row] = scale
    return out, inv


_triton_kernel = helion.kernel(
    l2_normalize_cute.fn, backend="triton", static_shapes=True
)


def reference(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    values = x.float()
    inv = 1.0 / torch.sqrt(torch.sum(values * values, dim=1) + eps)
    return (values * inv[:, None]).to(x.dtype), inv


def inputs() -> tuple:
    x = torch.randn((262144, 128), device="cuda", dtype=torch.bfloat16)
    return (x, 1e-6)


def use_cudagraph() -> bool:
    return True


def main(verbose: bool = True) -> dict:
    bench = import_path(Path(__file__).resolve().parents[1] / "_row_bench.py")
    return bench.measure(
        l2_normalize_cute,
        _triton_kernel,
        inputs(),
        reference,
        _TRITON_CONFIG,
        verbose=verbose,
    )


_TRITON_CONFIG = {
    "block_sizes": [32],
    "reduction_loops": [None],
    "range_unroll_factors": [0],
    "range_warp_specializes": [None],
    "range_num_stages": [0],
    "range_multi_buffers": [None],
    "range_flattens": [None],
    "load_eviction_policies": ["first", "", ""],
    "num_warps": 4,
    "num_stages": 3,
    "indexing": [
        "pointer",
        "pointer",
        "pointer",
        "pointer",
        "pointer",
        "tensor_descriptor",
    ],
    "atomic_indexing": [],
    "pid_type": "flat",
    "host_tensor_descriptors": False,
}


if __name__ == "__main__":
    main()
