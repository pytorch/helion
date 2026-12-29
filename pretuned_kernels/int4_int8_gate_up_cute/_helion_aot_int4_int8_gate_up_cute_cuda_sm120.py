"""
Pretuned configs for ``int4_int8_gate_up_cute`` (Helion CuTe backend) on RTX 50-series (sm120).
Backend: explicit per-shape table (exact (M, F, K, gs) -> config; tuned at gs = 256, M = 4096)

At gs = 256 and M = 4096 each config is tuned over the register-MMA program's
tile, warps, ring stages, slot release and group-loop unroll; at M = 1024 it is
Helion's default config.

Each tuned (M, F, K, gs) maps to its own config; an unseen shape takes the config of
the nearest listed shape of its group size (smallest sum of absolute
log-ratios over M, F and K).  Each smaller group size has one
entry, Helion's default config at the listed shape (not tuned): at ``gs = 128``,
whose sub-group loop is one trip, that is the register-MMA program; ``gs = 32``
and ``64`` take Helion's default lowering, which that program does not match.

Provides, for kernel int4_int8_gate_up_cute:
- key_int4_int8_gate_up_cute(*args): config index (also the runtime cache key)
- autotune_int4_int8_gate_up_cute(*args): config dict for the given arguments
"""

import math


def _shape(args):
    """(M, F, K, gs) from raw kernel args: codes[M, K], qdata[2F, K / 2], scale[.., K / gs]."""
    codes, qdata, scale = args[0], args[3], args[4]
    m, k = int(codes.shape[0]), int(codes.shape[1])
    rows = int(qdata.shape[0]) // 2
    return m, rows, k, k // int(scale.shape[1])


def _select(keys, shape):
    """Exact match if listed, else the nearest listed shape of the same group size
    (of any group size if none is listed: the kernel takes none other)."""
    for i, key in enumerate(keys):
        if tuple(key) == shape:
            return i
    best_i, best_d = None, float("inf")
    for i, key in enumerate(keys):
        if key[3] != shape[3]:
            continue
        d = sum(
            abs(math.log(max(x, 1)) - math.log(max(y, 1)))
            for x, y in zip(key[:3], shape[:3])
        )
        if d < best_d:
            best_i, best_d = i, d
    if best_i is None:
        return _select([(*key[:3], shape[3]) for key in keys], shape)
    return best_i


# Listed (M, F, K, gs) shapes, parallel to _CONFIGS_int4_int8_gate_up_cute.
_KEYS_int4_int8_gate_up_cute = [(4096, 19968, 6656, 32),
 (4096, 19968, 6656, 64),
 (4096, 19968, 6656, 128),
 (4096, 19968, 6656, 256),
 (1024, 19968, 6656, 256)]

_CONFIGS_int4_int8_gate_up_cute = [
    # (M, F, K, gs) = (4096, 19968, 6656, 32): Helion's default config (not tuned)
    {'block_sizes': [32, 32],
     'loop_orders': [[0, 1]],
     'load_eviction_policies': ['',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                ''],
     'cute_store_policy': 'default',
     'cute_compiler_pipeline': 'default',
     'cute_pdl': False,
     'cute_vector_widths': [1, 1, 1, 1, 1],
     'cute_lane_layouts': ['blocked', 'blocked', 'blocked', 'blocked', 'blocked'],
     'cute_collective_mma': False,
     'cute_collective_compute': 'warp',
     'cute_collective_native_seeded': False,
     'cute_collective_tmem_seed': False,
     'cute_collective_tmem_a': False,
     'cute_collective_stages': 1,
     'cute_collective_copy': 'scalar',
     'cute_collective_recipe': 'scalar',
     'cute_collective_operand_packets': False,
     'cute_collective_epilogue': 'scalar',
     'cute_gathered_mma_n': 256,
     'cute_gathered_mma_stages': 3,
     'cute_register_chain': False,
     'cute_simt_mma': False,
     'cute_simt_mma_k_groups': 1,
     'cute_simt_mma_layout': 'blocked'},
    # (M, F, K, gs) = (4096, 19968, 6656, 64): Helion's default config (not tuned)
    {'block_sizes': [32, 32],
     'loop_orders': [[0, 1]],
     'load_eviction_policies': ['',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                '',
                                ''],
     'cute_store_policy': 'default',
     'cute_compiler_pipeline': 'default',
     'cute_pdl': False,
     'cute_vector_widths': [1, 1, 1, 1, 1],
     'cute_lane_layouts': ['blocked', 'blocked', 'blocked', 'blocked', 'blocked'],
     'cute_collective_mma': False,
     'cute_collective_compute': 'warp',
     'cute_collective_native_seeded': False,
     'cute_collective_tmem_seed': False,
     'cute_collective_tmem_a': False,
     'cute_collective_stages': 1,
     'cute_collective_copy': 'scalar',
     'cute_collective_recipe': 'scalar',
     'cute_collective_operand_packets': False,
     'cute_collective_epilogue': 'scalar',
     'cute_gathered_mma_n': 256,
     'cute_gathered_mma_stages': 3,
     'cute_register_chain': False,
     'cute_simt_mma': False,
     'cute_simt_mma_k_groups': 1,
     'cute_simt_mma_layout': 'blocked'},
    # (M, F, K, gs) = (4096, 19968, 6656, 128): Helion's default config (not tuned), the register-MMA program
    {'block_sizes': [64, 64],
     'loop_orders': [[0, 1]],
     'load_eviction_policies': ['', '', '', '', '', '', '', '', '', '', '', '', '', ''],
     'cute_store_policy': 'default',
     'cute_compiler_pipeline': 'default',
     'cute_pdl': False,
     'cute_vector_widths': [1, 1, 1, 1, 1],
     'cute_lane_layouts': ['blocked', 'blocked', 'blocked', 'blocked', 'blocked'],
     'cute_collective_mma': False,
     'cute_collective_compute': 'warp',
     'cute_collective_native_seeded': False,
     'cute_collective_tmem_seed': False,
     'cute_collective_tmem_a': False,
     'cute_collective_stages': 1,
     'cute_collective_copy': 'scalar',
     'cute_collective_recipe': 'scalar',
     'cute_collective_operand_packets': False,
     'cute_collective_epilogue': 'scalar',
     'cute_gathered_mma_n': 256,
     'cute_gathered_mma_stages': 3,
     'cute_register_chain': False,
     'cute_simt_mma': False,
     'cute_simt_mma_k_groups': 1,
     'cute_simt_mma_layout': 'blocked',
     'cute_mma_dag': 'warp',
     'cute_mma_dag_warps': 8,
     'cute_mma_dag_stages': 2,
     'cute_mma_dag_store': 'staged',
     'cute_mma_dag_exchange': 'auto',
     'cute_mma_dag_pass_warps': 'off',
     'cute_mma_dag_loads': 'tma',
     'cute_mma_dag_slot_release': 'mbarrier',
     'cute_mma_dag_unroll': 1,
     'cute_mma_dag_derived': 'exchange',
     'cute_mma_dag_epilogue': 'row',
     'cute_mma_dag_lookahead': 'off',
     'cute_mma_dag_aux': 'register',
     'cute_mma_dag_persistent': 0,
     'cute_mma_dag_ring_prefetch': 0,
     'cute_mma_dag_fixup_settle': 300,
     'cute_mma_dag_side': 'staged',
     'cute_mma_dag_cluster': 1,
     'cute_mma_dag_split': 'cluster'},
    # (M, F, K, gs) = (4096, 19968, 6656, 256)
    {'block_sizes': [128, 64],
     'loop_orders': [[0, 1]],
     'load_eviction_policies': ['', '', '', '', '', '', '', '', '', '', '', ''],
     'cute_store_policy': 'default',
     'cute_compiler_pipeline': 'default',
     'cute_pdl': False,
     'cute_vector_widths': [1, 1, 1, 1, 1],
     'cute_lane_layouts': ['blocked', 'blocked', 'blocked', 'blocked', 'blocked'],
     'cute_collective_mma': False,
     'cute_collective_compute': 'warp',
     'cute_collective_native_seeded': False,
     'cute_collective_tmem_seed': False,
     'cute_collective_tmem_a': False,
     'cute_collective_stages': 1,
     'cute_collective_copy': 'scalar',
     'cute_collective_recipe': 'scalar',
     'cute_collective_operand_packets': False,
     'cute_collective_epilogue': 'scalar',
     'cute_gathered_mma_n': 256,
     'cute_gathered_mma_stages': 3,
     'cute_register_chain': False,
     'cute_simt_mma': False,
     'cute_simt_mma_k_groups': 1,
     'cute_simt_mma_layout': 'blocked',
     'cute_mma_dag': 'warp',
     'cute_mma_dag_warps': 8,
     'cute_mma_dag_stages': 2,
     'cute_mma_dag_store': 'staged',
     'cute_mma_dag_exchange': 'auto',
     'cute_mma_dag_pass_warps': 'off',
     'cute_mma_dag_loads': 'tma',
     'cute_mma_dag_slot_release': 'mbarrier',
     'cute_mma_dag_unroll': 1,
     'cute_mma_dag_derived': 'exchange',
     'cute_mma_dag_epilogue': 'row',
     'cute_mma_dag_lookahead': 'off',
     'cute_mma_dag_aux': 'register',
     'cute_mma_dag_persistent': 0,
     'cute_mma_dag_ring_prefetch': 0,
     'cute_mma_dag_fixup_settle': 300,
     'cute_mma_dag_side': 'staged',
     'cute_mma_dag_cluster': 1,
     'cute_mma_dag_split': 'cluster'},
    # (M, F, K, gs) = (1024, 19968, 6656, 256)
    {'block_sizes': [64, 128],
     'loop_orders': [[0, 1]],
     'load_eviction_policies': ['', '', '', '', '', '', '', '', '', '', '', ''],
     'cute_store_policy': 'default',
     'cute_compiler_pipeline': 'default',
     'cute_pdl': False,
     'cute_vector_widths': [1, 1, 1, 1, 1],
     'cute_lane_layouts': ['blocked', 'blocked', 'blocked', 'blocked', 'blocked'],
     'cute_collective_mma': False,
     'cute_collective_compute': 'warp',
     'cute_collective_native_seeded': False,
     'cute_collective_tmem_seed': False,
     'cute_collective_tmem_a': False,
     'cute_collective_stages': 1,
     'cute_collective_copy': 'scalar',
     'cute_collective_recipe': 'scalar',
     'cute_collective_operand_packets': False,
     'cute_collective_epilogue': 'scalar',
     'cute_gathered_mma_n': 256,
     'cute_gathered_mma_stages': 3,
     'cute_register_chain': False,
     'cute_simt_mma': False,
     'cute_simt_mma_k_groups': 1,
     'cute_simt_mma_layout': 'blocked',
     'cute_mma_dag': 'warp',
     'cute_mma_dag_warps': 8,
     'cute_mma_dag_stages': 2,
     'cute_mma_dag_store': 'staged',
     'cute_mma_dag_exchange': 'auto',
     'cute_mma_dag_pass_warps': 'off',
     'cute_mma_dag_loads': 'tma',
     'cute_mma_dag_slot_release': 'mbarrier',
     'cute_mma_dag_unroll': 1,
     'cute_mma_dag_derived': 'exchange',
     'cute_mma_dag_epilogue': 'row',
     'cute_mma_dag_lookahead': 'off',
     'cute_mma_dag_aux': 'register',
     'cute_mma_dag_persistent': 0,
     'cute_mma_dag_ring_prefetch': 0,
     'cute_mma_dag_fixup_settle': 300,
     'cute_mma_dag_side': 'staged',
     'cute_mma_dag_cluster': 1,
     'cute_mma_dag_split': 'cluster'},
]


def key_int4_int8_gate_up_cute(*args) -> int:
    """Config index for the given args (also the cache key)."""
    return _select(_KEYS_int4_int8_gate_up_cute, _shape(args))


def autotune_int4_int8_gate_up_cute(*args) -> dict:
    """Config dict for the given args."""
    return _CONFIGS_int4_int8_gate_up_cute[key_int4_int8_gate_up_cute(*args)]
