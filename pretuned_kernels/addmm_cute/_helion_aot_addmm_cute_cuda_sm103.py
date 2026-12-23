"""Full-search GB300 configurations for BF16 addmm."""

from __future__ import annotations

import torch

_COMMON = {
    "block_sizes": [256, 256, 64],
    "cute_min_blocks_per_mp": 1,
    "indexing": ['pointer', 'pointer', 'pointer', 'pointer'],
    "pid_type": "persistent_interleaved",
    "tcgen05_ab_stages": 6,
    "tcgen05_aux_load_mode": "epi_tma",
    "tcgen05_cluster_m": 2,
    "tcgen05_tile_n": 224,
}

_CONFIGS = {
    "NN": {
        **_COMMON,
        "cute_compiler_pipeline": "default",
        "l2_groupings": [16],
    },
    "NT": {
        **_COMMON,
        "cute_compiler_pipeline": "opt2",
        "l2_groupings": [2],
    },
}


def autotune_addmm_kernel(
    residual: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> dict[str, object] | None:
    args = (residual, a, b)
    if (
        not a.is_cuda
        or torch.cuda.get_device_capability(a.device) != (10, 3)
        or any(x.device != a.device or x.dtype != torch.bfloat16 or x.data_ptr() % 16 for x in args)
    ):
        return None
    if not all(x.shape == (4096, 4096) for x in args):
        return None
    if a.mT.is_contiguous() and b.mT.is_contiguous() and residual.mT.is_contiguous():
        return _CONFIGS["NN"]
    if a.is_contiguous() and b.mT.is_contiguous() and residual.is_contiguous():
        return _CONFIGS["NT"]
    return None
