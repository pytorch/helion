"""GB300 BF16 batch matrix multiplication, with either right-hand layout."""

from __future__ import annotations

import torch


def autotune_bmm_cute(A: torch.Tensor, B: torch.Tensor) -> dict[str, object] | None:
    """The two full-search winners differ only in the number of load warps."""
    if (
        A.shape != (16, 512, 1024)
        or B.shape != (16, 1024, 768)
        or A.device != B.device
        or A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or not A.is_contiguous()
        or not (B.is_contiguous() or B.mT.is_contiguous())
        or A.data_ptr() % 16
        or B.data_ptr() % 16
    ):
        return None
    return {
        "block_sizes": [1, 256, 256, 64],
        "l2_groupings": [1],
        "cute_compiler_pipeline": "default",
        "indexing": ["pointer", "pointer", "pointer"],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_n": 2,
        "tcgen05_ab_stages": 7,
        "tcgen05_batch_raster": "batch_slowest",
        "tcgen05_tile_n": 192,
        "tcgen05_warp_spec_ab_load_warps": 2 if B.is_contiguous() else 1,
    }
