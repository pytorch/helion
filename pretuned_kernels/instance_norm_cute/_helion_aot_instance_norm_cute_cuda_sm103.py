"""Full-search GB300 configurations for instance norm."""

from __future__ import annotations

import torch

_CONFIG = {
    "block_sizes": [2],
    "num_threads": [0, 32],
    "reduction_loops": [256],
    "load_eviction_policies": ["l1_l2_last", "", "", "", "", ""],
    "cute_store_policy": "default",
    "cute_compiler_pipeline": "opt2",
    "cute_independent_reduction": True,
    "cute_replicated_reduction": False,
    "cute_vector_packet_unroll": False,
    "cute_vloop_sink": False,
    "cute_grid_lane_jam": False,
    "cute_scratch_forwarding": False,
    "cute_pair_lane_math": True,
    "cute_lane_unroll": 1,
    "cute_unpadded_rows": False,
    "cute_uniform_lane_compares": True,
    "cute_guarded_lanes": True,
    "cute_pdl": True,
    "cute_pdl_release": "auto",
    "cute_pdl_spread": True,
    "cute_vector_widths": [4, 2],
    "cute_lane_layouts": ["blocked", "blocked"],
    "cute_reduction_reloads": ["register"],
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
    "cute_cluster_n": 1,
    "cute_min_blocks_per_mp": 3,
}


def autotune_instance_norm_cute(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float
) -> dict[str, object] | None:
    if (
        not x.is_cuda
        or torch.cuda.get_device_capability(x.device) != (10, 3)
        or x.shape != (16, 16, 1024)
        or weight.shape != (16,)
        or bias.shape != weight.shape
        or any(
            t.device != x.device
            or t.dtype != torch.bfloat16
            or not t.is_contiguous()
            or t.data_ptr() % 32
            for t in (x, weight, bias)
        )
    ):
        return None
    return _CONFIG
