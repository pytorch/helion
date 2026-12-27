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

_GRAD_CONFIGS = {
    2048: {
        "block_sizes": [4],
        "num_threads": [0, 32, 1],
        "load_eviction_policies": [
            "",
            "",
            "streaming",
            "",
            "",
            "l2_last",
            "",
            "",
            "l2_last",
            "",
            "",
            "last",
            "l2_last",
            "",
            "l1_l2_first",
            "streaming",
            "",
        ],
        "cute_compiler_pipeline": "opt2",
        "cute_vector_widths": [2, 8, 1],
        "cute_lane_layouts": ["blocked", "blocked", "strided"],
        "cute_reduction_reloads": ["register_prefetch", "auto"],
        "cute_cluster_n": 16,
        "cute_min_blocks_per_mp": 6,
    },
    2560: {
        "block_sizes": [1],
        "num_threads": [0, 32, 1],
        "load_eviction_policies": [
            "",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l1_l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
        ],
        "cute_vector_widths": [1, 8, 4],
        "cute_lane_layouts": ["blocked", "blocked", "blocked"],
        "cute_reduction_reloads": ["auto", "register_prefetch"],
        "cute_cluster_n": 4,
        "cute_min_blocks_per_mp": 2,
    },
    3072: {
        "block_sizes": [1],
        "num_threads": [1, 32, 1],
        "load_eviction_policies": [
            "",
            "",
            "first",
            "first",
            "l1_l2_last",
            "l2_last",
            "streaming",
            "first",
            "last",
            "l1_l2_first",
            "l2_last",
            "l1_l2_first",
            "first",
            "l1_l2_first",
            "",
            "first",
            "first",
            "first",
            "l1_l2_first",
            "streaming",
            "l1_l2_first",
            "first",
            "last",
            "first",
            "l1_l2_first",
        ],
        "cute_pdl": True,
        "cute_vector_widths": [4, 8, 4],
        "cute_lane_layouts": ["blocked", "blocked", "strided"],
        "cute_reduction_reloads": ["register_prefetch", "auto"],
        "cute_cluster_n": 2,
        "cute_min_blocks_per_mp": 2,
    },
    4096: {
        "block_sizes": [1],
        "num_threads": [1, 32, 1],
        "load_eviction_policies": [
            "",
            "l1_l2_last",
            "l1_l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l1_l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
            "l2_last",
        ],
        "cute_compiler_pipeline": "opt2",
        "cute_vector_widths": [8, 8, 2],
        "cute_lane_layouts": ["blocked", "blocked", "strided"],
        "cute_reduction_reloads": ["gmem", "auto"],
        "cute_cluster_n": 4,
        "cute_min_blocks_per_mp": 2,
    },
    8192: {
        "block_sizes": [2],
        "num_threads": [2, 0, 4],
        "load_eviction_policies": [
            "",
            "l1_l2_last",
            "l1_l2_last",
            "l1_l2_last",
            "l1_l2_last",
        ],
        "cute_pdl": True,
        "cute_vector_widths": [4, 8, 8],
        "cute_lane_layouts": ["blocked", "blocked", "blocked"],
        "cute_reduction_reloads": ["gmem", "auto"],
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


def autotune_shared_expert_gate_grad_cute(
    gate: torch.Tensor, outputs: torch.Tensor, grad: torch.Tensor, lanes: int
) -> dict[str, object] | None:
    if (
        autotune_shared_expert_gate_cute(gate, outputs) is None
        or autotune_shared_expert_gate_cute(gate, grad) is None
        or grad.shape != outputs.shape
        or lanes != (512 if outputs.size(1) == 8192 else 32)
    ):
        return None
    return _GRAD_CONFIGS[outputs.size(1)]
