"""The CuTe configuration selected by a full search on GB300."""

from __future__ import annotations

import torch

_CONFIG = {
    "block_sizes": [
        128
    ],
    "num_threads": [
        0,
        8
    ],
    "reduction_loops": [
        128
    ],
    "load_eviction_policies": [
        "streaming",
        "",
        ""
    ],
    "cute_store_policy": "l2_evict_last",
    "cute_compiler_pipeline": "opt2",
    "cute_independent_reduction": False,
    "cute_replicated_reduction": False,
    "cute_vector_packet_unroll": False,
    "cute_vloop_sink": False,
    "cute_grid_lane_jam": False,
    "cute_scratch_forwarding": False,
    "cute_pair_lane_math": True,
    "cute_lane_unroll": 1,
    "cute_unpadded_rows": False,
    "cute_uniform_lane_compares": True,
    "cute_pdl": False,
    "cute_pdl_spread": True,
    "cute_vector_widths": [
        4,
        4
    ],
    "cute_lane_layouts": [
        "blocked",
        "blocked"
    ],
    "cute_reduction_reloads": [
        "register_prefetch"
    ],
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
    "cute_cluster_n": 16,
    "cute_min_blocks_per_mp": 2
}


def autotune_l2_normalize_cute(x: torch.Tensor, eps: float) -> dict[str, object] | None:
    if (
        x.shape == (262144, 128)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (10, 3)
        and x.data_ptr() % 32 == 0
    ):
        return _CONFIG
    return None
