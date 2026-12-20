"""GB300 CuTe configs from full searches of examples/sum.py::sum_kernel."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


_CUTE_DEFAULTS = {'cute_vector_packet_unroll': False,
 'cute_vloop_sink': False,
 'cute_grid_lane_jam': False,
 'cute_scratch_forwarding': False,
 'cute_lane_unroll': 1,
 'cute_unpadded_rows': False,
 'cute_uniform_lane_compares': False,
 'cute_pdl': False,
 'cute_pdl_spread': True,
 'cute_warp_fp32_redux': False,
 'cute_cluster_warp_online': False,
 'cute_register_row': False,
 'cute_register_row_tensor_copy': False,
 'cute_scalar_epilogue': False,
 'cute_scalar_epilogue_keep_inputs': False,
 'cute_scalar_epilogue_owner_fold': False,
 'cute_register_tile_warp_fold': False,
 'cute_register_tile_cooperative_fold': False,
 'cute_register_tile_store_first': False}

_CUTE_CONFIGS = {
    (32768, 1024): {
        **_CUTE_DEFAULTS,
        'block_sizes': [1],
        'num_threads': [1, 1024],
        'reduction_loops': [32],
        'load_eviction_policies': ['streaming', ''],
        'cute_store_policy': 'default',
        'cute_compiler_pipeline': 'default',
        'cute_independent_reduction': True,
        'cute_replicated_reduction': False,
        'cute_vector_widths': [1, 2],
        'cute_lane_layouts': ['strided', 'blocked'],
        'cute_reduction_reloads': ['gmem'],
        'cute_cluster_n': 1,
        'cute_min_blocks_per_mp': 1,
    },
    (16384, 3072): {
        **_CUTE_DEFAULTS,
        'block_sizes': [2],
        'num_threads': [0, 256],
        'reduction_loops': [2048],
        'load_eviction_policies': ['streaming', ''],
        'cute_store_policy': 'default',
        'cute_compiler_pipeline': 'opt2',
        'cute_independent_reduction': False,
        'cute_replicated_reduction': True,
        'cute_vector_widths': [4, 16],
        'cute_lane_layouts': ['strided', 'strided'],
        'cute_reduction_reloads': ['gmem'],
        'cute_cluster_n': 8,
        'cute_min_blocks_per_mp': 6,
    },
    (8192, 4096): {
        **_CUTE_DEFAULTS,
        'block_sizes': [4],
        'num_threads': [4, 1024],
        'reduction_loops': [2048],
        'load_eviction_policies': ['l1_l2_first', ''],
        'cute_store_policy': 'l2_evict_last',
        'cute_compiler_pipeline': 'default',
        'cute_independent_reduction': True,
        'cute_replicated_reduction': False,
        'cute_wide_packet_hints': True,
        'cute_vector_widths': [8, 8],
        'cute_lane_layouts': ['strided', 'blocked'],
        'cute_reduction_reloads': ['register_prefetch'],
        'cute_cluster_n': 8,
        'cute_min_blocks_per_mp': 4,
    },
    (8192, 8192): {
        **_CUTE_DEFAULTS,
        'block_sizes': [2],
        'num_threads': [2, 512],
        'reduction_loops': [4096],
        'load_eviction_policies': ['streaming', ''],
        'cute_store_policy': 'streaming',
        'cute_compiler_pipeline': 'opt2',
        'cute_independent_reduction': False,
        'cute_replicated_reduction': False,
        'cute_vector_widths': [4, 16],
        'cute_lane_layouts': ['strided', 'blocked'],
        'cute_reduction_reloads': ['gmem'],
        'cute_cluster_n': 8,
        'cute_min_blocks_per_mp': 10,
    },
}


def autotune_sum_cute(x: torch.Tensor) -> dict[str, object] | None:
    """Match the 32-byte alignment of the measured FP32 input matrices."""
    if str(x.dtype) != "torch.float32" or not x.is_contiguous():
        return None
    config = _CUTE_CONFIGS.get(tuple(x.shape))
    if config is None or x.data_ptr() % 32:
        return None
    return config
