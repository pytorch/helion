"""Full-search GB300 configurations for chunk bmm."""

from __future__ import annotations

import torch

_PRODUCT = {
    (1024, 128): {
        "block_sizes": [1, 128, 128, 128],
        "loop_orders": [[1, 0, 2]],
        "l2_groupings": [64],
        "load_eviction_policies": ["streaming", "streaming"],
        "cute_compiler_pipeline": "default",
        "indexing": ["pointer", "tensor_descriptor", "tensor_descriptor"],
        "pid_type": "persistent_blocked",
        "tcgen05_cluster_m": 1,
        "tcgen05_ab_stages": 3,
        "cute_min_blocks_per_mp": 0,
    },
    (512, 256): {
        "block_sizes": [1, 256, 256, 128],
        "loop_orders": [[0, 1, 2]],
        "l2_groupings": [4],
        "cute_compiler_pipeline": "default",
        "indexing": ["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 2,
        "tcgen05_ab_stages": 3,
    },
}

_COMMON = {
    "loop_orders": [[2, 1, 0]],
    "flatten_loops": [False],
    "cute_store_policy": "default",
    "cute_independent_reduction": False,
    "cute_replicated_reduction": False,
    "cute_vector_packet_unroll": False,
    "cute_vloop_sink": True,
    "cute_grid_lane_jam": False,
    "cute_scratch_forwarding": False,
    "cute_lane_unroll": 4,
    "cute_unpadded_rows": False,
    "cute_uniform_lane_compares": False,
    "cute_staged_load": True,
    "cute_scalar_load_hints": True,
    "cute_pdl": True,
    "cute_pdl_release": "auto",
    "cute_pdl_spread": True,
    "cute_warp_fp32_redux": False,
    "cute_cluster_warp_online": False,
    "cute_register_row": False,
    "cute_register_row_tensor_copy": False,
    "cute_scalar_epilogue": False,
    "cute_scalar_epilogue_keep_inputs": False,
    "cute_scalar_epilogue_owner_fold": False,
    "cute_register_tile_warp_fold": False,
    "cute_register_tile_cooperative_fold": False,
    "cute_register_tile_store_first": False,
    "cute_cluster_n": 2,
    "cute_min_blocks_per_mp": 8,
}

_MASK = {
    (1024, 128): {
        **_COMMON,
        "block_sizes": [16, 8, 128],
        "num_threads": [16, 1, 32],
        "load_eviction_policies": ["first", "l1_l2_last"],
        "cute_compiler_pipeline": "opt2",
        "cute_proven_bounds": False,
        "cute_vector_widths": [2, 4, 16],
        "cute_lane_layouts": ["strided", "strided", "strided"],
    },
    (512, 256): {
        **_COMMON,
        "block_sizes": [16, 16, 128],
        "num_threads": [16, 2, 32],
        "load_eviction_policies": ["l1_l2_last", ""],
        "cute_compiler_pipeline": "default",
        "cute_proven_bounds": True,
        "cute_vector_widths": [1, 2, 1],
        "cute_lane_layouts": ["blocked", "blocked", "strided"],
    },
}


def _matches(x: torch.Tensor, other: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.device == other.device
        and torch.cuda.get_device_capability(x.device) == (10, 3)
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.is_contiguous()
        and x.data_ptr() % 32 == other.data_ptr() % 32 == 0
    )


def autotune_chunk_bmm_cute(
    a: torch.Tensor, b: torch.Tensor
) -> dict[str, object] | None:
    if not _matches(a, b) or b.dtype != a.dtype:
        return None
    batch, width, k = a.shape
    if k != 128 or b.shape != (batch, k, width) or not b.mT.is_contiguous():
        return None
    return _PRODUCT.get((batch, width))


def autotune_zero_between_segments(
    values: torch.Tensor, ids: torch.Tensor
) -> dict[str, object] | None:
    if not _matches(values, ids) or ids.dtype != torch.int32:
        return None
    batch, width, n = values.shape
    if n != width or ids.shape != (batch, width) or not ids.is_contiguous():
        return None
    return _MASK.get((batch, width))
