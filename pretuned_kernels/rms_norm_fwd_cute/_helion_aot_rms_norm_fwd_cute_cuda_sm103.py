"""GB300 configurations measured with examples/rms_norm.py::rms_norm_fwd."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


_CUTE_DEFAULTS = {'cute_vector_packet_unroll': False,
 'cute_vloop_sink': False,
 'cute_grid_lane_jam': False,
 'cute_scratch_forwarding': False,
 'cute_share_invariant_operands': False,
 'cute_unpadded_rows': False,
 'cute_uniform_lane_compares': False,
 'cute_pdl': False,
 'cute_reduction_reloads': ['auto'],
 'cute_warp_fp32_redux': False,
 'cute_cluster_warp_online': False,
 'cute_register_row': False,
 'cute_register_row_tensor_copy': False,
 'cute_scalar_epilogue': False,
 'cute_scalar_epilogue_keep_inputs': False,
 'cute_scalar_epilogue_owner_fold': False,
 'cute_register_tile_warp_fold': False,
 'cute_register_tile_cooperative_fold': False,
 'cute_register_tile_store_first': False,
 'cute_cluster_n': 1}

_CUTE_CONFIGS = {
    (32768, 1024): {
        **_CUTE_DEFAULTS,
        'block_sizes': [2],
        'num_threads': [2, 32],
        'reduction_loops': [1024],
        'load_eviction_policies': ['last', 'l1_l2_last', 'l1_l2_last', '', ''],
        'cute_store_policy': 'default',
        'cute_compiler_pipeline': 'opt2',
        'cute_independent_reduction': False,
        'cute_replicated_reduction': False,
        'cute_pair_lane_math': False,
        'cute_lane_unroll': 2,
        'cute_vector_widths': [8, 1],
        'cute_lane_layouts': ['blocked', 'blocked'],
        'cute_min_blocks_per_mp': 6,
    },
    (16384, 3072): {
        **_CUTE_DEFAULTS,
        'block_sizes': [1],
        'num_threads': [1, 128],
        'reduction_loops': [2048],
        'load_eviction_policies': ['last', 'l2_last', 'l2_last', '', ''],
        'cute_store_policy': 'default',
        'cute_compiler_pipeline': 'opt2',
        'cute_independent_reduction': True,
        'cute_replicated_reduction': False,
        'cute_pair_lane_math': True,
        'cute_lane_unroll': 1,
        'cute_wide_packet_hints': True,
        'cute_vector_widths': [16, 1],
        'cute_lane_layouts': ['strided', 'blocked'],
        'cute_min_blocks_per_mp': 0,
    },
    (8192, 4096): {
        **_CUTE_DEFAULTS,
        'block_sizes': [1],
        'num_threads': [1, 128],
        'reduction_loops': [4096],
        'load_eviction_policies': ['last', 'l2_last', 'l1_l2_last', '', ''],
        'cute_store_policy': 'default',
        'cute_compiler_pipeline': 'default',
        'cute_independent_reduction': True,
        'cute_replicated_reduction': True,
        'cute_pair_lane_math': True,
        'cute_lane_unroll': 1,
        'cute_wide_packet_hints': True,
        'cute_vector_widths': [16, 1],
        'cute_lane_layouts': ['strided', 'blocked'],
        'cute_min_blocks_per_mp': 0,
    },
    (8192, 8192): {
        **_CUTE_DEFAULTS,
        'block_sizes': [1],
        'num_threads': [1, 256],
        'reduction_loops': [8192],
        'load_eviction_policies': ['last', 'l2_last', 'l1_l2_last', '', ''],
        'cute_store_policy': 'streaming',
        'cute_compiler_pipeline': 'default',
        'cute_independent_reduction': False,
        'cute_replicated_reduction': True,
        'cute_pair_lane_math': True,
        'cute_lane_unroll': 4,
        'cute_vector_widths': [8, 4],
        'cute_lane_layouts': ['strided', 'blocked'],
        'cute_min_blocks_per_mp': 0,
    },
}


def autotune_rms_norm_fwd_cute(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
) -> dict[str, object] | None:
    """Select the measured BF16 layouts. Epsilon is a runtime argument."""
    config = _CUTE_CONFIGS.get(tuple(x.shape))
    if (
        config is None
        or tuple(weight.shape) != (x.shape[1],)
        or weight.device != x.device
        or any(
            str(t.dtype) != "torch.bfloat16" or not t.is_contiguous() or t.data_ptr() % 32
            for t in (x, weight)
        )
    ):
        return None
    return config
