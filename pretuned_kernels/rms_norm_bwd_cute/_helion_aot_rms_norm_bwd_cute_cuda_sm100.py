"""
Pretuned configs for ``rms_norm_bwd_cute``: RMS norm backward (the gradients of
the input and the weight) on the Helion CuTe backend.
Backend: explicit per-shape table (exact (M, N) -> tuned config)

Tuned on an NVIDIA B200 (sm100) at the inputs of TritonBench's rms_norm-bwd:
contiguous FP32 tensors, 2048 rows.  Each config is the one that a cold full
autotune of ``rms_norm_bwd`` in ``examples/rms_norm.py`` selected for that
shape, under the structural policy that an ordinary CuTe search binds a kernel
to.

An input that the table does not hold (another shape, dtype or layout) has no
config here: ``autotune_rms_norm_bwd_cute`` returns None, and the kernel
searches as the example's does.  The layout counts because a kernel is compiled
for the strides of its tensors: a config of the table need not compile for a
transposed ``x``.

Provides, for kernel rms_norm_bwd_cute:
- key_rms_norm_bwd_cute(*args): config index, or None
- autotune_rms_norm_bwd_cute(*args): config dict for the arguments, or None
"""

from __future__ import annotations

# Tuned (M, N) shapes of ``x``, parallel to _CONFIGS_rms_norm_bwd_cute.
_KEYS_rms_norm_bwd_cute = [
    (2048, 1024),
    (2048, 2048),
    (2048, 4096),
    (2048, 16384),
    (2048, 32768),
]

_CONFIGS_rms_norm_bwd_cute = [
    # (M, N) = (2048, 1024)
    {
        "block_sizes": [16, 1],
        "num_threads": [1, 1, 128],
        "load_eviction_policies": ["", "", "", ""],
        "cute_store_policy": "default",
        "cute_compiler_pipeline": "default",
        "cute_independent_reduction": False,
        "cute_replicated_reduction": False,
        "cute_vector_packet_unroll": False,
        "cute_vloop_sink": False,
        "cute_grid_lane_jam": False,
        "cute_scratch_forwarding": False,
        "cute_pair_lane_math": False,
        "cute_lane_unroll": 8,
        "cute_unpadded_rows": False,
        "cute_uniform_lane_compares": False,
        "cute_defer_tile_reduce": False,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": False,
        "cute_reduction_pipeline_depth": 4,
        "cute_host_paired_sum": "epilogue",
        "cute_vector_widths": [1, 1, 1],
        "cute_lane_layouts": ["blocked", "strided", "strided"],
        "cute_reduction_reloads": ["register_prefetch"],
        "cute_reduction_sequence": "scalar",
        "cute_reduction_local_tree": True,
        "cute_reduction_schedule": "pipelined",
        "cute_reduction_group_rows": 4,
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
    },
    # (M, N) = (2048, 2048)
    {
        "block_sizes": [8, 1],
        "num_threads": [1, 1, 256],
        "load_eviction_policies": ["", "", "", ""],
        "cute_store_policy": "default",
        "cute_compiler_pipeline": "default",
        "cute_independent_reduction": False,
        "cute_replicated_reduction": False,
        "cute_vector_packet_unroll": False,
        "cute_vloop_sink": False,
        "cute_grid_lane_jam": False,
        "cute_scratch_forwarding": False,
        "cute_pair_lane_math": False,
        "cute_lane_unroll": 1,
        "cute_unpadded_rows": False,
        "cute_uniform_lane_compares": False,
        "cute_defer_tile_reduce": False,
        "cute_pdl": False,
        "cute_reduction_pipeline_depth": 4,
        "cute_host_paired_sum": "epilogue",
        "cute_vector_widths": [2, 1, 1],
        "cute_lane_layouts": ["blocked", "strided", "strided"],
        "cute_reduction_reloads": ["register"],
        "cute_reduction_sequence": "scalar",
        "cute_reduction_schedule": "pipelined",
        "cute_reduction_group_rows": 1,
        "cute_reduction_row_schedule": "serial",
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
        "cute_min_blocks_per_mp": 1,
    },
    # (M, N) = (2048, 4096)
    {
        "block_sizes": [16, 1],
        "num_threads": [1, 1, 128],
        "load_eviction_policies": ["", "", "", ""],
        "cute_store_policy": "default",
        "cute_compiler_pipeline": "default",
        "cute_independent_reduction": False,
        "cute_replicated_reduction": False,
        "cute_vector_packet_unroll": False,
        "cute_vloop_sink": False,
        "cute_grid_lane_jam": False,
        "cute_scratch_forwarding": False,
        "cute_pair_lane_math": False,
        "cute_lane_unroll": 1,
        "cute_unpadded_rows": False,
        "cute_uniform_lane_compares": False,
        "cute_defer_tile_reduce": False,
        "cute_pdl": False,
        "cute_reduction_pipeline_depth": 4,
        "cute_host_paired_sum": "epilogue",
        "cute_vector_widths": [2, 1, 1],
        "cute_lane_layouts": ["blocked", "strided", "strided"],
        "cute_reduction_reloads": ["register"],
        "cute_reduction_sequence": "scalar",
        "cute_reduction_schedule": "pipelined",
        "cute_reduction_group_rows": 1,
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
    },
    # (M, N) = (2048, 16384)
    {
        "block_sizes": [16, 1],
        "num_threads": [1, 1, 256],
        "load_eviction_policies": ["", "", "l2_last", ""],
        "cute_store_policy": "default",
        "cute_compiler_pipeline": "opt2",
        "cute_independent_reduction": False,
        "cute_replicated_reduction": False,
        "cute_vector_packet_unroll": False,
        "cute_vloop_sink": False,
        "cute_grid_lane_jam": False,
        "cute_scratch_forwarding": False,
        "cute_pair_lane_math": False,
        "cute_lane_unroll": 1,
        "cute_unpadded_rows": False,
        "cute_uniform_lane_compares": False,
        "cute_defer_tile_reduce": False,
        "cute_scalar_load_hints": True,
        "cute_pdl": False,
        "cute_reduction_pipeline_depth": 2,
        "cute_host_paired_sum": "epilogue",
        "cute_vector_widths": [4, 1, 1],
        "cute_lane_layouts": ["blocked", "strided", "strided"],
        "cute_reduction_reloads": ["register"],
        "cute_reduction_sequence": "scalar",
        "cute_reduction_schedule": "resident",
        "cute_reduction_group_rows": 1,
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
        "cute_min_blocks_per_mp": 1,
    },
    # (M, N) = (2048, 32768)
    {
        "block_sizes": [16, 1],
        "num_threads": [1, 0, 1024],
        "load_eviction_policies": ["", "", "l1_l2_last", ""],
        "cute_store_policy": "default",
        "cute_compiler_pipeline": "opt2",
        "cute_independent_reduction": False,
        "cute_replicated_reduction": False,
        "cute_vector_packet_unroll": False,
        "cute_vloop_sink": False,
        "cute_grid_lane_jam": False,
        "cute_scratch_forwarding": False,
        "cute_pair_lane_math": False,
        "cute_lane_unroll": 2,
        "cute_unpadded_rows": False,
        "cute_uniform_lane_compares": False,
        "cute_defer_tile_reduce": False,
        "cute_scalar_load_hints": True,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": False,
        "cute_reduction_pipeline_depth": 2,
        "cute_host_paired_sum": "off",
        "cute_vector_widths": [4, 1, 1],
        "cute_lane_layouts": ["blocked", "strided", "strided"],
        "cute_reduction_reloads": ["gmem"],
        "cute_reduction_sequence": "scalar",
        "cute_reduction_local_tree": True,
        "cute_reduction_schedule": "resident",
        "cute_reduction_group_rows": 1,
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
    },
]

_INDEX_rms_norm_bwd_cute = {
    shape: index for index, shape in enumerate(_KEYS_rms_norm_bwd_cute)
}


def key_rms_norm_bwd_cute(*args) -> int | None:
    """Config index of ``(grad_out, x, weight, rsqrt)``, or None for an input
    that was not tuned."""
    tensors = args[:4]
    if any(
        str(tensor.dtype) != "torch.float32" or not tensor.is_contiguous()
        for tensor in tensors
    ):
        return None
    return _INDEX_rms_norm_bwd_cute.get(tuple(tensors[1].shape))


def autotune_rms_norm_bwd_cute(*args) -> dict | None:
    """Config dict for the arguments, or None for an input that was not tuned."""
    index = key_rms_norm_bwd_cute(*args)
    return None if index is None else _CONFIGS_rms_norm_bwd_cute[index]
