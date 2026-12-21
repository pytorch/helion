"""GB300 BF16 RMSNorm with the inverse RMS used by backward."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
import sys
from typing import TYPE_CHECKING

import torch

import helion
from helion._testing import import_path

if TYPE_CHECKING:
    from collections.abc import Callable

_HOME = Path(__file__).resolve().parents[1]
_example = import_path(_HOME.parent / "examples" / "rms_norm.py")
_example_kernel = import_path(_HOME / "_example_kernel.py")
rms_norm_fwd_cute = _example_kernel.pretuned_cute_kernel(
    _example.rms_norm_fwd, __file__
)
_triton = helion.kernel(_example.rms_norm_fwd.fn, backend="triton", static_shapes=True)
_EPS = 1e-6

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
        "block_sizes": [2],
        "reduction_loops": [None],
        "load_eviction_policies": ["", "first", "", "first", ""],
        "num_warps": 4,
        "num_stages": 2,
        "indexing": [
            "pointer",
            "pointer",
            "pointer",
            "tensor_descriptor",
            "tensor_descriptor",
            "tensor_descriptor",
            "pointer",
            "pointer",
        ],
    },
    (16384, 3072): {
        **_TRITON_DEFAULTS,
        "block_sizes": [1],
        "reduction_loops": [None],
        "load_eviction_policies": ["last", "last", "last", "last", "last"],
        "num_warps": 4,
        "num_stages": 1,
        "indexing": [
            "pointer",
            "pointer",
            "pointer",
            "pointer",
            "pointer",
            "pointer",
            "pointer",
            "pointer",
        ],
    },
    (8192, 4096): {
        **_TRITON_DEFAULTS,
        "block_sizes": [1],
        "reduction_loops": [None],
        "load_eviction_policies": ["first", "last", "", "", "first"],
        "num_warps": 8,
        "num_stages": 4,
        "indexing": [
            "tensor_descriptor",
            "pointer",
            "pointer",
            "tensor_descriptor",
            "pointer",
            "pointer",
            "pointer",
            "tensor_descriptor",
        ],
    },
    (8192, 8192): {
        **_TRITON_DEFAULTS,
        "block_sizes": [1],
        "reduction_loops": [4096],
        "load_eviction_policies": ["", "first", "", "", "first"],
        "num_warps": 8,
        "num_stages": 3,
        "indexing": [
            "pointer",
            "pointer",
            "pointer",
            "tensor_descriptor",
            "pointer",
            "tensor_descriptor",
            "tensor_descriptor",
            "pointer",
        ],
    },
}

SHAPES = list(_TRITON_CONFIGS)


def _inputs(shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(shape, dtype=torch.bfloat16, device="cuda")
    return x, torch.randn(shape[1], dtype=x.dtype, device=x.device)


def _reference(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.float()
    inv = torch.rsqrt(rows.square().mean(-1, keepdim=True) + eps)
    return (rows * inv * weight.float()).to(x.dtype), inv


def correctness_check(shapes: list[tuple[int, int]] | None = None) -> None:
    """Compare the normalized output and saved row statistics to FP32."""
    for shape in SHAPES[:1] if shapes is None else shapes:
        x, weight = _inputs(shape)
        # The zero row makes the saved inverse RMS sensitive to epsilon.
        x[0].zero_()
        for eps in (1e-5, _EPS):
            result, inv = rms_norm_fwd_cute(x, weight, eps)
            expected, ref_inv = _reference(x, weight, eps)
            torch.testing.assert_close(result, expected, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(inv, ref_inv, rtol=1e-4, atol=1e-5)


def _quack(x: torch.Tensor, weight: torch.Tensor) -> Callable[[], object]:
    """Replay the best configs from the Quack 0.6.5 forward sweep."""
    from quack.rmsnorm_config import (
        RmsNormFwdConfig,  # pyrefly: ignore [missing-import]
    )

    bench = import_path(
        _HOME.parent / "benchmarks" / "cute" / "compare_rmsnorm_backends.py"
    )
    config = None
    if x.size(1) != 1024:
        split = x.size(1) == 8192
        config = RmsNormFwdConfig(
            num_threads=128,
            threads_per_row=64 if split else 128,
            cluster_n=2 if split else 1,
            reload_from="smem" if split else None,
            delay_w_load=False,
        )
    assert bench.EPS == _EPS
    call, y, inv = bench._quack_compiled_kernel(x, weight, config=config)
    call()
    bench._check(x, weight, y, inv)
    return call


def use_cudagraph() -> bool:
    return False


def main(verbose: bool = True) -> dict:
    sys.path.insert(0, str(_HOME))
    from _bench import run_sweep

    compiled = torch.compile(
        _reference,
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
        x, weight = _inputs(shape)
        args = (x, weight, _EPS)
        triton_norm = _triton.bind(args)
        triton_norm.set_config(helion.Config.from_dict(_TRITON_CONFIGS[shape]))
        baselines: list[tuple[str, Callable[[], object]]] = [
            (
                "torch",
                lambda: torch.ops.aten._fused_rms_norm(x, [shape[1]], weight, _EPS),
            ),
            ("torch_compile", lambda: compiled(*args)),
            ("helion_triton", lambda: triton_norm(*args)),
        ]
        if find_spec("quack") is not None:
            baselines.append(("quack", _quack(x, weight)))
        return (
            lambda: rms_norm_fwd_cute(*args),
            baselines,
            f"{shape[0]:>6d}  {shape[1]:>5d}",
        )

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
