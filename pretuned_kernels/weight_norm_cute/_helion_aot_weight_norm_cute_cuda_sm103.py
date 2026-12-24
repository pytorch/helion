"""Full-search GB300 configurations for weight norm."""

from __future__ import annotations

import torch

_CONFIG = {
    "block_sizes": [4],
    "num_threads": [4, 32],
    "reduction_loops": [256],
    "load_eviction_policies": ["l2_last", "last", "", ""],
    "cute_store_policy": "default",
    "cute_compiler_pipeline": "default",
    "cute_exact_div_form": "redo",
    "cute_independent_reduction": True,
    "cute_replicated_reduction": True,
    "cute_vector_packet_unroll": False,
    "cute_vloop_sink": False,
    "cute_grid_lane_jam": False,
    "cute_scratch_forwarding": False,
    "cute_pair_lane_math": True,
    "cute_lane_unroll": 1,
    "cute_unpadded_rows": False,
    "cute_uniform_lane_compares": False,
    "cute_pdl": False,
    "cute_vector_widths": [2, 16],
    "cute_lane_layouts": ["strided", "blocked"],
    "cute_reduction_reloads": ["register_prefetch"],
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
    "cute_cluster_n": 8,
    "cute_min_blocks_per_mp": 10,
}


def autotune_weight_norm_cute(
    v: torch.Tensor, g: torch.Tensor
) -> dict[str, object] | None:
    if (
        not v.is_cuda
        or torch.cuda.get_device_capability(v.device) != (10, 3)
        or v.shape != (4096, 256)
        or g.shape != (4096,)
        or any(
            t.device != v.device
            or t.dtype != torch.float32
            or not t.is_contiguous()
            or t.data_ptr() % 32
            for t in (v, g)
        )
    ):
        return None
    return _CONFIG
