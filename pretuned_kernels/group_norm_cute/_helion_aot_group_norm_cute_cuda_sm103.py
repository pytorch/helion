"""Full-search GB300 configurations for group norm."""

from __future__ import annotations

import torch

_CONFIG = {
    "block_sizes": [1],
    "num_threads": [0, 64],
    "reduction_loops": [None],
    "load_eviction_policies": ["", "", ""],
    "cute_store_policy": "l2_evict_last",
    "cute_compiler_pipeline": "default",
    "cute_independent_reduction": False,
    "cute_replicated_reduction": False,
    "cute_vector_packet_unroll": False,
    "cute_vloop_sink": False,
    "cute_grid_lane_jam": False,
    "cute_scratch_forwarding": False,
    "cute_pair_lane_math": True,
    "cute_lane_unroll": 1,
    "cute_unpadded_rows": False,
    "cute_uniform_lane_compares": False,
    "cute_guarded_lanes": False,
    "cute_predicated_element_loads": True,
    "cute_early_sweep_loads": False,
    "cute_pdl": False,
    "cute_vector_widths": [4, 1],
    "cute_lane_layouts": ["blocked", "blocked"],
    "cute_reduction_reloads": ["gmem"],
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
    "cute_min_blocks_per_mp": 0,
}


def autotune_group_norm_cute(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
    groups: int, eps: float
) -> dict[str, object] | None:
    if (
        not x.is_cuda
        or torch.cuda.get_device_capability(x.device) != (10, 3)
        or x.shape != (128, 512, 512)
        or groups != 128
        or weight.shape != (512,)
        or bias.shape != weight.shape
        or any(
            t.device != x.device
            or t.dtype != torch.float32
            or not t.is_contiguous()
            or t.data_ptr() % 32
            for t in (x, weight, bias)
        )
    ):
        return None
    return _CONFIG
