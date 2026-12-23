"""Full-search GB300 configurations for addmv."""

from __future__ import annotations

import torch

_COMMON = {
    "block_sizes": [1],
    "cute_store_policy": "default",
    "cute_independent_reduction": True,
    "cute_replicated_reduction": False,
    "cute_vector_packet_unroll": False,
    "cute_vloop_sink": False,
    "cute_grid_lane_jam": False,
    "cute_scratch_forwarding": False,
    "cute_share_invariant_operands": False,
    "cute_pair_lane_math": True,
    "cute_lane_unroll": 1,
    "cute_unpadded_rows": False,
    "cute_uniform_lane_compares": False,
    "cute_pdl": False,
    "cute_warp_fp32_redux": False,
    "cute_cluster_warp_online": False,
    "cute_register_row_tensor_copy": False,
    "cute_scalar_epilogue_owner_fold": False,
    "cute_register_tile_warp_fold": False,
    "cute_register_tile_cooperative_fold": False,
    "cute_register_tile_store_first": False,
}

_CONFIGS = {
    (4096, 4096): {
        **_COMMON,
        "num_threads": [1, 256],
        "reduction_loops": [2048],
        "load_eviction_policies": ["last", "streaming", "", "", ""],
        "cute_compiler_pipeline": "default",
        "cute_pdl_spread": True,
        "cute_vector_widths": [2, 16],
        "cute_lane_layouts": ["blocked", "strided"],
        "cute_reduction_reloads": ["auto"],
        "cute_register_row": False,
        "cute_scalar_epilogue": False,
        "cute_scalar_epilogue_keep_inputs": False,
        "cute_cluster_n": 1,
        "cute_min_blocks_per_mp": 2,
    },
    (1024, 65536): {
        **_COMMON,
        "num_threads": [1, 128],
        "reduction_loops": [4096],
        "load_eviction_policies": ["", "first", "l1_l2_last", "", ""],
        "cute_compiler_pipeline": "opt2",
        "cute_vector_widths": [2, 1],
        "cute_lane_layouts": ["strided", "blocked"],
        "cute_reduction_reloads": ["gmem"],
        "cute_register_row": True,
        "cute_scalar_epilogue": True,
        "cute_scalar_epilogue_keep_inputs": True,
        "cute_cluster_n": 4,
        "cute_min_blocks_per_mp": 6,
    },
}


def autotune_addmv_cute(
    bias: torch.Tensor, a: torch.Tensor, v: torch.Tensor
) -> dict[str, object] | None:
    if (
        not a.is_cuda
        or torch.cuda.get_device_capability(a.device) != (10, 3)
        or a.ndim != 2
        or bias.shape != (a.size(0),)
        or v.shape != (a.size(1),)
        or any(
            x.device != a.device
            or x.dtype != torch.float32
            or not x.is_contiguous()
            or x.data_ptr() % 32
            for x in (bias, a, v)
        )
    ):
        return None
    return _CONFIGS.get(tuple(a.shape))
