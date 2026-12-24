"""Pointwise configurations from full GB300 searches."""

from __future__ import annotations

import torch

_LENGTHS = {torch.float32: 67108864, torch.bfloat16: 33554432}
_CONFIGS = {
    ("addcdiv", torch.float32): {
        "block_sizes": [2048],
        "num_threads": [512],
        "load_eviction_policies": ["l2_last", "l1_l2_first", "l2_last"],
        "cute_compiler_pipeline": "opt2",
        "cute_proven_bounds": False,
        "cute_vector_widths": [4],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 3,
        "cute_store_policy": "default",
    },
    ("addcdiv", torch.bfloat16): {
        "block_sizes": [1024],
        "num_threads": [128],
        "load_eviction_policies": ["l1_l2_last", "l1_l2_last", "l1_l2_last"],
        "cute_proven_bounds": True,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_vector_widths": [4],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 10,
        "cute_store_policy": "default",
    },
    ("hardsigmoid", torch.float32): {
        "block_sizes": [8192],
        "num_threads": [1024],
        "load_eviction_policies": ["l2_last"],
        "cute_compiler_pipeline": "opt2",
        "cute_proven_bounds": False,
        "cute_pair_lane_math": True,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_vector_widths": [2],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 10,
        "cute_store_policy": "default",
    },
    ("hardsigmoid", torch.bfloat16): {
        "block_sizes": [1024],
        "num_threads": [128],
        "load_eviction_policies": ["streaming"],
        "cute_proven_bounds": True,
        "cute_pair_lane_math": True,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": True,
        "cute_vector_widths": [2],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 4,
        "cute_store_policy": "default",
    },
    ("heaviside", torch.float32): {
        "block_sizes": [2048],
        "num_threads": [512],
        "load_eviction_policies": ["first", "l2_last"],
        "cute_proven_bounds": False,
        "cute_vector_widths": [4],
        "cute_lane_layouts": ["blocked"],
        "cute_min_blocks_per_mp": 10,
        "cute_store_policy": "default",
    },
    ("heaviside", torch.bfloat16): {
        "block_sizes": [2048],
        "num_threads": [256],
        "load_eviction_policies": ["l1_l2_last", "l2_last"],
        "cute_compiler_pipeline": "opt2",
        "cute_proven_bounds": True,
        "cute_uniform_lane_compares": True,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_vector_widths": [8],
        "cute_lane_layouts": ["strided"],
        "cute_store_policy": "default",
    },
    ("threshold", torch.float32): {
        "block_sizes": [8192],
        "num_threads": [1024],
        "load_eviction_policies": ["l1_l2_last"],
        "cute_store_policy": "l2_evict_last",
        "cute_compiler_pipeline": "opt2",
        "cute_proven_bounds": True,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": True,
        "cute_packet_prefetch": 4,
        "cute_vector_widths": [4],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 6,
    },
    ("threshold", torch.bfloat16): {
        "block_sizes": [16384],
        "num_threads": [128],
        "load_eviction_policies": [""],
        "cute_proven_bounds": False,
        "cute_pdl_spread": True,
        "cute_vector_widths": [4],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 4,
        "cute_store_policy": "default",
    },
}


def _select(
    name: str, x: torch.Tensor, *others: torch.Tensor
) -> dict[str, object] | None:
    if (
        not x.is_cuda
        or torch.cuda.get_device_capability(x.device) != (10, 3)
        or x.shape != (_LENGTHS.get(x.dtype),)
        or any(
            a.shape != x.shape
            or a.dtype != x.dtype
            or a.device != x.device
            or not a.is_contiguous()
            or a.data_ptr() % 32
            for a in (x, *others)
        )
    ):
        return None
    return {"cute_lane_unroll": 1, **_CONFIGS[name, x.dtype]}


def autotune_addcdiv(
    x: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> dict[str, object] | None:
    return _select("addcdiv", x, b, c)


def autotune_hardsigmoid(x: torch.Tensor) -> dict[str, object] | None:
    return _select("hardsigmoid", x)


def autotune_heaviside(
    x: torch.Tensor, zeros: torch.Tensor
) -> dict[str, object] | None:
    return _select("heaviside", x, zeros)


def autotune_threshold(x: torch.Tensor) -> dict[str, object] | None:
    return _select("threshold", x)
