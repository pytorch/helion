"""Full-search BF16 matrix multiplication configurations for GB300."""

from __future__ import annotations

from pathlib import Path

import torch

from helion._testing import import_path

# Match the wrapper's example even when these files are copied next to a wheel.
_example = import_path(Path(__file__).resolve().parents[2] / "examples/matmul.py")
_DEFAULT_EPILOGUE = _example.matmul.signature.parameters["epilogue"].default

_CONFIGS = {
    ((4096, 4096, 4096), "NN"): {
        "block_sizes": [256, 512, 64],
        "l2_groupings": [4],
        "cute_compiler_pipeline": "opt2",
        "indexing": ["pointer", "pointer", "pointer"],
        "pid_type": "persistent_interleaved",
        "tcgen05_ab_stages": 4,
        "tcgen05_c_stages": 4,
        "tcgen05_tile_n": 224,
        "tcgen05_swap_ab": True,
        "range_unroll_factors": [0, 0],
        "range_num_stages": [0, 0],
    },
    ((2048, 14336, 4096), "NT"): {
        "block_sizes": [512, 256, 64],
        "loop_orders": [[0, 1]],
        "l2_groupings": [16],
        "cute_compiler_pipeline": "opt2",
        "indexing": ["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 2,
        "tcgen05_ab_stages": 4,
        "tcgen05_c_stages": 4,
        "tcgen05_fallback_cluster": True,
        "range_unroll_factors": [0, 0],
        "range_num_stages": [0, 0],
    },
    ((8192, 1024, 4096), "NN"): {
        "block_sizes": [256, 512, 64],
        "l2_groupings": [8],
        "cute_compiler_pipeline": "default",
        "indexing": ["pointer", "tensor_descriptor", "tensor_descriptor"],
        "pid_type": "persistent_interleaved",
        "tcgen05_ab_stages": 4,
        "tcgen05_c_stages": 4,
        "tcgen05_tile_n": 224,
        "tcgen05_swap_ab": True,
        "range_unroll_factors": [0, 0],
        "range_num_stages": [0, 0],
    },
    ((2048, 4096, 14336), "NN"): {
        "block_sizes": [256, 512, 64],
        "cute_compiler_pipeline": "default",
        "indexing": ["pointer", "pointer", "pointer"],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 4,
        "tcgen05_ab_stages": 4,
        "tcgen05_tile_n": 240,
        "tcgen05_swap_ab": True,
        "range_unroll_factors": [0, 0],
        "range_num_stages": [0, 0],
    },
}


def autotune_matmul_cute(
    x: torch.Tensor, y: torch.Tensor, epilogue: object = _DEFAULT_EPILOGUE
) -> dict[str, object] | None:
    if (
        epilogue is not _DEFAULT_EPILOGUE
        or x.ndim != 2
        or y.ndim != 2
        or x.size(-1) != y.size(-2)
        or x.device != y.device
        or x.dtype != torch.bfloat16
        or y.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not (y.is_contiguous() or y.mT.is_contiguous())
        or x.data_ptr() % 16
        or y.data_ptr() % 16
    ):
        return None
    shape = (*x.shape[:-1], y.size(-1), x.size(-1))
    layout = "NN" if y.is_contiguous() else "NT"
    return _CONFIGS.get((shape, layout))
