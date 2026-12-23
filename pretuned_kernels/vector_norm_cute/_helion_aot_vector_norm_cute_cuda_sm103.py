"""The CuTe configuration selected by a full search on GB300."""

from __future__ import annotations

import torch

_CONFIG = {
    "block_sizes": [
        4
    ],
    "num_threads": [
        4,
        512
    ],
    "reduction_loops": [
        2048
    ],
    "load_eviction_policies": [
        "l1_l2_first",
        ""
    ],
    "cute_store_policy": "default",
    "cute_compiler_pipeline": "opt2",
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
    "cute_wide_packet_hints": True,
    "cute_pdl": False,
    "cute_pdl_spread": True,
    "cute_vector_widths": [
        8,
        2
    ],
    "cute_lane_layouts": [
        "blocked",
        "strided"
    ],
    "cute_reduction_reloads": [
        "register"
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
    "cute_cluster_n": 2,
    "cute_min_blocks_per_mp": 0
}


def autotune_vector_norm_cute(x: torch.Tensor) -> dict[str, object] | None:
    if (
        x.shape == (8192, 4096)
        and x.dtype == torch.float32
        and x.is_contiguous()
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (10, 3)
        and x.data_ptr() % 32 == 0
    ):
        return _CONFIG
    return None
