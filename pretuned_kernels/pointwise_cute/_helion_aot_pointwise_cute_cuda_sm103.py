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
    ("cosh_", torch.float32): {
        "block_sizes": [8192],
        "num_threads": [1024],
        "load_eviction_policies": [""],
        "cute_proven_bounds": True,
        "cute_pdl": True,
        "cute_vector_widths": [4],
        "cute_lane_layouts": ["blocked"],
    },
    ("cosh_", torch.bfloat16): {
        "block_sizes": [2048],
        "num_threads": [128],
        "load_eviction_policies": ["l1_l2_last"],
        "cute_compiler_pipeline": "opt2",
        "cute_proven_bounds": True,
        "cute_pdl": True,
        "cute_vector_widths": [8],
        "cute_lane_layouts": ["blocked"],
    },
    ("log1p_", torch.float32): {
        "block_sizes": [8192],
        "num_threads": [1024],
        "load_eviction_policies": ["last"],
        "cute_compiler_pipeline": "opt2",
        "cute_vector_widths": [8],
        "cute_cluster_n": 16,
        "cute_min_blocks_per_mp": 8,
        "cute_proven_bounds": False,
        "cute_lane_layouts": ["blocked"],
    },
    ("log1p_", torch.bfloat16): {
        "block_sizes": [1024],
        "num_threads": [64],
        "load_eviction_policies": ["l2_last"],
        "cute_wide_packet_hints": True,
        "cute_vector_widths": [16],
        "cute_proven_bounds": False,
        "cute_lane_layouts": ["blocked"],
    },
    ("rsqrt_", torch.float32): {
        "block_sizes": [8192],
        "num_threads": [1024],
        "load_eviction_policies": [""],
        "cute_pdl": True,
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 6,
        "cute_proven_bounds": False,
        "cute_vector_widths": [1],
    },
    ("rsqrt_", torch.bfloat16): {
        "block_sizes": [4096],
        "num_threads": [256],
        "load_eviction_policies": [""],
        "cute_proven_bounds": True,
        "cute_pdl": True,
        "cute_vector_widths": [2],
        "cute_lane_layouts": ["strided"],
        "cute_cluster_n": 2,
    },
    ("sinc", torch.float32): {
        "block_sizes": [512],
        "num_threads": [64],
        "load_eviction_policies": [""],
        "cute_store_policy": "l2_evict_last",
        "cute_compiler_pipeline": "opt2",
        "cute_vector_widths": [4],
        "cute_lane_layouts": ["strided"],
        "cute_cluster_n": 4,
        "cute_min_blocks_per_mp": 8,
        "cute_proven_bounds": False,
    },
    ("sinc", torch.bfloat16): {
        "block_sizes": [4096],
        "num_threads": [256],
        "load_eviction_policies": [""],
        "cute_compiler_pipeline": "opt2",
        "cute_vector_widths": [8],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 3,
        "cute_proven_bounds": False,
    },
    ("where", torch.float32): {
        "block_sizes": [2048],
        "num_threads": [512],
        "load_eviction_policies": ["first", "l1_l2_last", "l2_last"],
        "cute_pdl": True,
        "cute_vector_widths": [4],
        "cute_min_blocks_per_mp": 2,
        "cute_proven_bounds": False,
        "cute_lane_layouts": ["blocked"],
    },
    ("where", torch.bfloat16): {
        "block_sizes": [4096],
        "num_threads": [512],
        "load_eviction_policies": ["", "l2_last", "l2_last"],
        "cute_vector_widths": [8],
        "cute_proven_bounds": False,
        "cute_lane_layouts": ["blocked"],
    },
}


def _select(
    name: str, x: torch.Tensor, *others: torch.Tensor, mask: torch.Tensor | None = None
) -> dict[str, object] | None:
    masks = () if mask is None else (mask,)
    if (
        not x.is_cuda
        or torch.cuda.get_device_capability(x.device) != (10, 3)
        or x.shape != (_LENGTHS.get(x.dtype),)
        or any(a.dtype != x.dtype for a in others)
        or any(a.dtype != torch.bool for a in masks)
        or any(
            a.shape != x.shape
            or a.device != x.device
            or not a.is_contiguous()
            or a.data_ptr() % 32
            for a in (x, *others, *masks)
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


def autotune_cosh_(x: torch.Tensor) -> dict[str, object] | None:
    return _select("cosh_", x)


def autotune_log1p_(x: torch.Tensor) -> dict[str, object] | None:
    return _select("log1p_", x)


def autotune_rsqrt_(x: torch.Tensor) -> dict[str, object] | None:
    return _select("rsqrt_", x)


def autotune_sinc(x: torch.Tensor) -> dict[str, object] | None:
    return _select("sinc", x)


def autotune_where(
    mask: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> dict[str, object] | None:
    return _select("where", x, y, mask=mask)
