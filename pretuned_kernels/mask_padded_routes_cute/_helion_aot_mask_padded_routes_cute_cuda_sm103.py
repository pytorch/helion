"""GB300 full-search choices for route masking and its gradient."""

from __future__ import annotations

import torch

_FORWARD = {
    6: {
        "block_sizes": [256],
        "num_threads": [128],
        "load_eviction_policies": ["", "streaming", "streaming"],
        "cute_store_policy": "l2_evict_last",
        "cute_proven_bounds": True,
        "cute_lane_unroll": 8,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_packet_prefetch": 8,
        "cute_vector_widths": [2],
        "cute_lane_layouts": ["strided"],
    },
    8: {
        "block_sizes": [512],
        "num_threads": [256],
        "load_eviction_policies": ["", "first", "l1_l2_last"],
        "cute_store_policy": "l2_evict_last",
        "cute_lane_unroll": 16,
        "cute_pdl_spread": True,
        "cute_vector_widths": [2],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 10,
        "cute_proven_bounds": False,
    },
    10: {
        "block_sizes": [256],
        "num_threads": [128],
        "load_eviction_policies": ["", "", "first"],
        "cute_store_policy": "l2_evict_last",
        "cute_compiler_pipeline": "opt2",
        "cute_proven_bounds": True,
        "cute_lane_unroll": 1,
        "cute_pdl_spread": True,
        "cute_packet_prefetch": 4,
        "cute_vector_widths": [2],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 1,
    },
    16: {
        "block_sizes": [1024],
        "num_threads": [256],
        "load_eviction_policies": ["", "l1_l2_first", "first"],
        "cute_store_policy": "l2_evict_last",
        "cute_proven_bounds": True,
        "cute_lane_unroll": 4,
        "cute_scalar_load_hints": True,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_vector_widths": [2],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 1,
    },
}

_BACKWARD = {
    6: {
        "block_sizes": [2048],
        "num_threads": [256],
        "load_eviction_policies": ["", "l2_last"],
        "cute_proven_bounds": True,
        "cute_lane_unroll": 1,
        "cute_vector_widths": [4],
        "cute_lane_layouts": ["blocked"],
    },
    8: {
        "block_sizes": [2048],
        "num_threads": [256],
        "load_eviction_policies": ["", "l2_last"],
        "cute_proven_bounds": True,
        "cute_lane_unroll": 1,
        "cute_wide_packet_hints": True,
        "cute_vector_widths": [8],
        "cute_lane_layouts": ["blocked"],
    },
    10: {
        "block_sizes": [2048],
        "num_threads": [256],
        "load_eviction_policies": ["", "nc_l2_first"],
        "cute_store_policy": "l2_evict_last",
        "cute_proven_bounds": True,
        "cute_lane_unroll": 4,
        "cute_guarded_lanes": True,
        "cute_vector_widths": [4],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 3,
    },
    16: {
        "block_sizes": [4096],
        "num_threads": [256],
        "load_eviction_policies": ["", "first"],
        "cute_store_policy": "l2_evict_last",
        "cute_proven_bounds": True,
        "cute_lane_unroll": 2,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_packet_prefetch": 4,
        "cute_vector_widths": [4],
        "cute_lane_layouts": ["strided"],
        "cute_min_blocks_per_mp": 4,
    },
}


def _matches(scores: torch.Tensor, padding: torch.Tensor) -> bool:
    return (
        scores.is_cuda
        and torch.cuda.get_device_capability(scores.device) == (10, 3)
        and scores.ndim == 2
        and scores.size(0) == 262144
        and scores.dtype == torch.float32
        and padding.shape == (262144,)
        and padding.dtype == torch.bool
        and scores.device == padding.device
        and all(x.is_contiguous() and x.data_ptr() % 32 == 0 for x in (scores, padding))
    )


def autotune_mask_padded_routes_cute(
    ids: torch.Tensor, scores: torch.Tensor, padding: torch.Tensor
) -> dict[str, object] | None:
    if (
        not _matches(scores, padding)
        or ids.shape != scores.shape
        or ids.dtype != torch.int64
        or ids.device != scores.device
        or not ids.is_contiguous()
        or ids.data_ptr() % 32
    ):
        return None
    return _FORWARD.get(scores.size(1))


def autotune_mask_route_grad_cute(
    grad: torch.Tensor, padding: torch.Tensor
) -> dict[str, object] | None:
    if not _matches(grad, padding):
        return None
    return _BACKWARD.get(grad.size(1))
