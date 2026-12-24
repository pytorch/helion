"""GB300 configurations from full searches for the shared expert gate."""

from __future__ import annotations

import torch

_CONFIGS = {
    2048: {
        "block_sizes": [8],
        "num_threads": [8,0],
        "reduction_loops": [1024],
        "load_eviction_policies": ["","first",""],
        "cute_replicated_reduction": True,
        "cute_pair_lane_math": True,
        "cute_lane_unroll": 1,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_vector_widths": [8,2],
        "cute_lane_layouts": ["blocked","strided"],
        "cute_reduction_reloads": ["gmem"],
        "cute_cluster_n": 4,
        "cute_min_blocks_per_mp": 10,
    },
    2560: {
        "block_sizes": [1],
        "num_threads": [1,256],
        "reduction_loops": [4096],
        "load_eviction_policies": ["","last",""],
        "cute_pair_lane_math": False,
        "cute_lane_unroll": 1,
        "cute_uniform_lane_compares": True,
        "cute_vector_widths": [16,1],
        "cute_lane_layouts": ["strided","blocked"],
        "cute_reduction_reloads": ["auto"],
        "cute_min_blocks_per_mp": 10,
    },
    3072: {
        "block_sizes": [1],
        "num_threads": [1,256],
        "reduction_loops": [4096],
        "load_eviction_policies": ["","l2_last",""],
        "cute_pair_lane_math": True,
        "cute_lane_unroll": 16,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": True,
        "cute_vector_widths": [8,16],
        "cute_lane_layouts": ["strided","blocked"],
        "cute_reduction_reloads": ["auto"],
        "cute_min_blocks_per_mp": 10,
    },
    4096: {
        "block_sizes": [4],
        "num_threads": [0,256],
        "reduction_loops": [None],
        "load_eviction_policies": ["","l1_l2_last",""],
        "cute_replicated_reduction": True,
        "cute_pair_lane_math": False,
        "cute_lane_unroll": 1,
        "cute_wide_packet_hints": True,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_vector_widths": [16,2],
        "cute_lane_layouts": ["blocked","blocked"],
        "cute_reduction_reloads": ["register_prefetch"],
        "cute_cluster_n": 8,
        "cute_min_blocks_per_mp": 10,
    },
    8192: {
        "block_sizes": [2],
        "num_threads": [0,512],
        "reduction_loops": [None],
        "load_eviction_policies": ["","l1_l2_last",""],
        "cute_independent_reduction": True,
        "cute_pair_lane_math": True,
        "cute_lane_unroll": 1,
        "cute_wide_packet_hints": True,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_vector_widths": [16,1],
        "cute_lane_layouts": ["blocked","blocked"],
        "cute_reduction_reloads": ["gmem"],
        "cute_min_blocks_per_mp": 4,
    },
}


def autotune_shared_expert_gate_cute(
    gate: torch.Tensor, outputs: torch.Tensor
) -> dict[str, object] | None:
    if (
        not gate.is_cuda
        or gate.device != outputs.device
        or torch.cuda.get_device_capability(gate.device) != (10, 3)
        or gate.shape != (16384, 1)
        or outputs.ndim != 2
        or outputs.size(0) != 16384
        or any(
            t.dtype != torch.bfloat16 or not t.is_contiguous() or t.data_ptr() % 32
            for t in (gate, outputs)
        )
    ):
        return None
    config = _CONFIGS.get(outputs.size(1))
    if config is None:
        return None
    return {
        "cute_proven_bounds": False,
        "cute_store_policy": "default",
        **config,
    }
