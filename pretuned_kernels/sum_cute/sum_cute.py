"""FP32 row sum on GB300, using the kernel from examples/sum.py.

Both Helion backends use the configs selected by full searches on this
device. Compare with eager PyTorch and Inductor over the same rows.
"""

from __future__ import annotations

from pathlib import Path
import sys

import torch

import helion
from helion._testing import import_path

_PRETUNED_KERNELS = Path(__file__).resolve().parents[1]
_example = import_path(_PRETUNED_KERNELS.parent / "examples" / "sum.py")
_example_kernel = import_path(_PRETUNED_KERNELS / "_example_kernel.py")
sum_cute = _example_kernel.pretuned_cute_kernel(_example.sum_kernel, __file__)
_triton_sum = helion.kernel(
    _example.sum_kernel.fn, backend="triton", static_shapes=True
)

_TRITON_DEFAULTS = {
    "range_unroll_factors": [0],
    "range_warp_specializes": [None],
    "range_num_stages": [0],
    "range_multi_buffers": [None],
    "range_flattens": [None],
    "atomic_indexing": [],
    "pid_type": "flat",
    "host_tensor_descriptors": False,
}

_TRITON_CONFIGS = {
    (32768, 1024): {
        **_TRITON_DEFAULTS,
        "block_sizes": [8],
        "reduction_loops": [128],
        "load_eviction_policies": ["first", ""],
        "num_warps": 8,
        "num_stages": 2,
        "indexing": ["pointer", "pointer", "pointer"],
    },
    (16384, 3072): {
        **_TRITON_DEFAULTS,
        "block_sizes": [1],
        "reduction_loops": [512],
        "load_eviction_policies": ["first", "first"],
        "num_warps": 8,
        "num_stages": 8,
        "indexing": ["tensor_descriptor", "tensor_descriptor", "pointer"],
    },
    (8192, 4096): {
        **_TRITON_DEFAULTS,
        "block_sizes": [1],
        "reduction_loops": [1024],
        "load_eviction_policies": ["first", "last"],
        "num_warps": 8,
        "num_stages": 6,
        "indexing": ["pointer", "pointer", "pointer"],
    },
    (8192, 8192): {
        **_TRITON_DEFAULTS,
        "block_sizes": [1],
        "reduction_loops": [2048],
        "load_eviction_policies": ["first", "first"],
        "num_warps": 16,
        "num_stages": 2,
        "indexing": ["pointer", "pointer", "pointer"],
    },
}

SHAPES = list(_TRITON_CONFIGS)


def _inputs(shape: tuple[int, int]) -> torch.Tensor:
    return torch.randn(shape, dtype=torch.float32, device="cuda")


def _torch_sum(x: torch.Tensor) -> torch.Tensor:
    return x.sum(-1)


def correctness_check(shapes: list[tuple[int, int]] | None = None) -> None:
    """Check each selected sum against a double-precision reduction."""
    for shape in SHAPES[:1] if shapes is None else shapes:
        x = _inputs(shape)
        expected = x.double().sum(-1).float()
        torch.testing.assert_close(sum_cute(x), expected, rtol=1e-4, atol=2e-4)


def use_cudagraph() -> bool:
    return False


def main(verbose: bool = True) -> dict:
    sys.path.insert(0, str(_PRETUNED_KERNELS))
    from _bench import run_sweep

    compiled = torch.compile(
        _torch_sum,
        dynamic=False,
        fullgraph=True,
        options={
            "max_autotune": True,
            "coordinate_descent_tuning": True,
            "triton.multi_kernel": 1,
            "triton.cudagraphs": False,
        },
    )

    def make_calls(shape: tuple[int, int]) -> tuple:
        x = _inputs(shape)
        triton_sum = _triton_sum.bind((x,))
        triton_sum.set_config(helion.Config.from_dict(_TRITON_CONFIGS[shape]))
        baselines = [
            ("torch", lambda: _torch_sum(x)),
            ("torch_compile", lambda: compiled(x)),
            ("helion_triton", lambda: triton_sum(x)),
        ]
        return lambda: sum_cute(x), baselines, f"{shape[0]:>6d}  {shape[1]:>5d}"

    return run_sweep(
        SHAPES,
        make_calls,
        use_cudagraph=use_cudagraph(),
        shape_header=f"{'M':>6s}  {'N':>5s}",
        rounds=9,
        rep=90,
        verbose=verbose,
    )


if __name__ == "__main__":
    main()
