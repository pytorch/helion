"""The CuTe configuration selected by a full search on GB300."""

from __future__ import annotations

import torch

_CONFIG = {
    "block_sizes": [
        1
    ],
    "num_threads": [
        0,
        128
    ],
    "reduction_loops": [
        1024
    ],
    "load_eviction_policies": [
        "l1_l2_first",
        "",
        ""
    ],
    "cute_store_policy": "default",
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
    "cute_wide_packet_hints": True,
    "cute_pdl": False,
    "cute_vector_widths": [
        8,
        1
    ],
    "cute_lane_layouts": [
        "blocked",
        "blocked"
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
    "cute_cluster_n": 1,
    "cute_min_blocks_per_mp": 6
}


def autotune_logsumexp_cute(x: torch.Tensor) -> dict[str, object] | None:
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
