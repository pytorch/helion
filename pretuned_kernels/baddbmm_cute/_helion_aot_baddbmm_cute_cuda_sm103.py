"""Full-search GB300 configurations for BF16 baddbmm."""

from __future__ import annotations

import torch

_COMMON = {
    "cute_compiler_pipeline": "default",
    "l2_groupings": [1],
    "loop_orders": [[0, 1, 2]],
    "tcgen05_aux_load_mode": "epi_tma",
    "tcgen05_batch_raster": "batch_slowest",
    "tcgen05_cluster_m": 2,
    "tcgen05_l2_swizzle_size": 8,
}

_CONFIGS = {
    1024: {
        **_COMMON,
        "block_sizes": [1, 256, 128, 64],
        "cute_min_blocks_per_mp": 1,
        "indexing": ["pointer", "pointer", "pointer", "pointer"],
        "load_eviction_policies": ["streaming", "streaming", ""],
        "pid_type": "persistent_blocked",
        "tcgen05_ab_stages": 8,
        "tcgen05_aux_load_placement": "pre_acc_wait",
        "tcgen05_cta_group": "two",
        "tcgen05_epi_subtile_n": 32,
    },
    2048: {
        **_COMMON,
        "block_sizes": [1, 256, 256, 64],
        "cute_min_blocks_per_mp": 1,
        "indexing": ['tensor_descriptor', 'tensor_descriptor', 'tensor_descriptor', 'tensor_descriptor'],
        "pid_type": "persistent_interleaved",
        "tcgen05_ab_stages": 6,
        "tcgen05_epi_subtile_n": 32,
        "tcgen05_persistence_model": "clc_persistent",
        "tcgen05_sched_stage_count": 4,
        "tcgen05_strategy": "role_local_with_scheduler",
        "tcgen05_warp_spec_scheduler_warps": 1,
    },
}


def autotune_baddbmm_cute(
    residual: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> dict[str, object] | None:
    args = (residual, a, b)
    if (
        not a.is_cuda
        or torch.cuda.get_device_capability(a.device) != (10, 3)
        or any(x.device != a.device or x.dtype != torch.bfloat16 or x.data_ptr() % 16 for x in args)
    ):
        return None
    if a.ndim != 3 or not all(x.is_contiguous() for x in args):
        return None
    size = a.size(-1)
    if not all(x.shape == (16, size, size) for x in args):
        return None
    return _CONFIGS.get(size)
