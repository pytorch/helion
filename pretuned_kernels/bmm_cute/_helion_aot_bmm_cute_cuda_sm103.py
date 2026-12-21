"""Full-search BF16 batched matrix multiplication configurations for GB300."""

from __future__ import annotations

import torch

_CONFIGS = {
    ((32, 1024, 1024, 1024), "NN"): {
        "block_sizes": [1, 256, 256, 64],
        "loop_orders": [[0, 1, 2]],
        "l2_groupings": [1],
        "load_eviction_policies": ["", "streaming"],
        "cute_compiler_pipeline": "default",
        "indexing": ["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 2,
        "tcgen05_ab_stages": 6,
        "tcgen05_l2_swizzle_size": 2,
        "tcgen05_batch_raster": "batch_slowest",
    },
    ((16, 512, 768, 1024), "NN"): {
        "block_sizes": [1, 256, 256, 64],
        "load_eviction_policies": ["streaming", "streaming"],
        "cute_compiler_pipeline": "opt2",
        "indexing": ["pointer", "pointer", "pointer"],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_n": 2,
        "tcgen05_ab_stages": 7,
        "tcgen05_batch_raster": "batch_slowest",
        "tcgen05_tile_n": 192,
        "tcgen05_warp_spec_ab_load_warps": 2,
    },
    ((8, 4096, 4096, 128), "NN"): {
        "block_sizes": [1, 256, 256, 64],
        "loop_orders": [[0, 1, 2]],
        "l2_groupings": [1],
        "cute_compiler_pipeline": "default",
        "indexing": ["tensor_descriptor", "tensor_descriptor", "tensor_descriptor"],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 2,
        "tcgen05_ab_stages": 6,
        "tcgen05_c_stages": 4,
        "tcgen05_l2_swizzle_size": 4,
        "tcgen05_batch_raster": "batch_slowest",
        "tcgen05_strategy": "role_local_with_scheduler",
        "tcgen05_warp_spec_scheduler_warps": 1,
        "tcgen05_persistence_model": "clc_persistent",
        "tcgen05_sched_stage_count": 4,
    },
    ((16, 512, 768, 1024), "NT"): {
        "block_sizes": [1, 256, 256, 64],
        "load_eviction_policies": ["streaming", "streaming"],
        "cute_compiler_pipeline": "default",
        "indexing": ["pointer", "pointer", "pointer"],
        "pid_type": "persistent_blocked",
        "tcgen05_cluster_n": 2,
        "tcgen05_ab_stages": 7,
        "tcgen05_acc_stages": 1,
        "tcgen05_batch_raster": "batch_slowest",
        "tcgen05_tile_n": 192,
        "tcgen05_warp_spec_ab_load_warps": 2,
    },
}


def autotune_bmm_cute(A: torch.Tensor, B: torch.Tensor) -> dict[str, object] | None:
    if (
        A.ndim != 3
        or B.ndim != 3
        or A.size(0) != B.size(0)
        or A.size(-1) != B.size(-2)
        or A.device != B.device
        or A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or not A.is_contiguous()
        or not (B.is_contiguous() or B.mT.is_contiguous())
        or A.data_ptr() % 16
        or B.data_ptr() % 16
    ):
        return None
    shape = (*A.shape[:-1], B.size(-1), A.size(-1))
    layout = "NN" if B.is_contiguous() else "NT"
    return _CONFIGS.get((shape, layout))
