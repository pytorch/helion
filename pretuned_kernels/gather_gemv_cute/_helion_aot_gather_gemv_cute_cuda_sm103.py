"""
Pretuned configs for ``gather_gemv_cute``: gather + GEMV (``w[idx].to(x.dtype) @
x``) on the Helion CuTe backend.
Backend: explicit per-input table (exact S -> tuned config)

Tuned on an NVIDIA GB300 (sm103) at the inputs of TritonBench's gather_gemv: int8
weights of eight S x S matrices, two 64-bit indices and a bfloat16 vector of S
elements, all contiguous.  Each config is the one that a cold full autotune of
``gather_gemv`` in ``examples/gather_gemv.py`` selected for that input, under
the structural policy that an ordinary CuTe search binds a kernel to.  All four
stream the gathered int8 rows through the cp.async ring into MMA fragments
(``cute_dot_ring_mma``).

An input that the table does not hold (another size, count of matrices or of
indices, dtype or layout, or weights or a vector whose data starts off a 16-byte
boundary) has no config here: ``autotune_gather_gemv_cute`` returns None, and
the kernel searches as the example's does.  The count of matrices counts
because a weight tensor of 2**31 elements, which eight matrices of S = 16384
are, is indexed with 64 bits.  The start of the data counts because the ring
loads both operands in 16-byte packets: for another start the same configs
compile to the kernel without the ring, which no search selected.

Provides, for kernel gather_gemv_cute:
- key_gather_gemv_cute(*args): config index, or None
- autotune_gather_gemv_cute(*args): config dict for the arguments, or None
"""

from __future__ import annotations

# Tuned sizes S, parallel to _CONFIGS_gather_gemv_cute: the weights are
# ``(_MATRICES, S, S)`` int8, the indices ``(_GATHERED,)`` int64 and the vector
# ``(S,)`` bfloat16.
_KEYS_gather_gemv_cute = [
    2048,
    4096,
    8192,
    16384,
]
_MATRICES = 8
_GATHERED = 2

_CONFIGS_gather_gemv_cute = [
    # S = 2048
    {
        "block_sizes": [16, 256],
        "cute_collective_compute": "warp",
        "cute_collective_copy": "scalar",
        "cute_collective_mma": False,
        "cute_collective_native_seeded": False,
        "cute_collective_tmem_a": False,
        "cute_collective_tmem_seed": False,
        "cute_compiler_pipeline": "default",
        "cute_dot_fragment_mma": False,
        "cute_dot_ring_mma": True,
        "cute_dot_ring_split": "k",
        "cute_dot_ring_stages": 8,
        "cute_lane_layouts": ["strided", "blocked"],
        "cute_lane_unroll": 8,
        "cute_min_blocks_per_mp": 0,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": True,
        "cute_register_chain": False,
        "cute_scalar_load_hints": True,
        "cute_store_policy": "streaming",
        "cute_vector_widths": [1, 2],
        "cute_vloop_sink": False,
        "load_eviction_policies": ["first", "", ""],
        "num_threads": [1, 128],
    },
    # S = 4096
    {
        "block_sizes": [16, 256],
        "cute_collective_compute": "warp",
        "cute_collective_copy": "scalar",
        "cute_collective_mma": False,
        "cute_collective_native_seeded": False,
        "cute_collective_tmem_a": False,
        "cute_collective_tmem_seed": False,
        "cute_compiler_pipeline": "opt2",
        "cute_dot_fragment_mma": False,
        "cute_dot_ring_mma": True,
        "cute_dot_ring_split": "k",
        "cute_dot_ring_stages": 4,
        "cute_lane_layouts": ["blocked", "blocked"],
        "cute_lane_unroll": 1,
        "cute_min_blocks_per_mp": 0,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": False,
        "cute_register_chain": False,
        "cute_store_policy": "default",
        "cute_vector_widths": [1, 2],
        "cute_vloop_sink": False,
        "load_eviction_policies": ["", "", ""],
        "num_threads": [1, 128],
    },
    # S = 8192
    {
        "block_sizes": [16, 256],
        "cute_collective_compute": "warp",
        "cute_collective_copy": "scalar",
        "cute_collective_mma": False,
        "cute_collective_native_seeded": False,
        "cute_collective_tmem_a": False,
        "cute_collective_tmem_seed": False,
        "cute_compiler_pipeline": "default",
        "cute_dot_fragment_mma": False,
        "cute_dot_ring_mma": True,
        "cute_dot_ring_split": "k",
        "cute_dot_ring_stages": 6,
        "cute_lane_layouts": ["blocked", "blocked"],
        "cute_lane_unroll": 1,
        "cute_min_blocks_per_mp": 0,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": False,
        "cute_register_chain": False,
        "cute_store_policy": "default",
        "cute_vector_widths": [1, 2],
        "cute_vloop_sink": False,
        "load_eviction_policies": ["", "", ""],
        "num_threads": [1, 128],
    },
    # S = 16384
    {
        "block_sizes": [32, 256],
        "cute_collective_compute": "warp",
        "cute_collective_copy": "scalar",
        "cute_collective_mma": False,
        "cute_collective_native_seeded": False,
        "cute_collective_tmem_a": False,
        "cute_collective_tmem_seed": False,
        "cute_compiler_pipeline": "default",
        "cute_dot_fragment_mma": False,
        "cute_dot_ring_mma": True,
        "cute_dot_ring_split": "k",
        "cute_dot_ring_stages": 3,
        "cute_lane_layouts": ["blocked", "blocked"],
        "cute_lane_unroll": 2,
        "cute_min_blocks_per_mp": 0,
        "cute_pdl": True,
        "cute_pdl_release": "auto",
        "cute_pdl_spread": True,
        "cute_register_chain": False,
        "cute_scalar_load_hints": True,
        "cute_store_policy": "default",
        "cute_vector_widths": [16, 2],
        "cute_vloop_sink": False,
        "load_eviction_policies": ["first", "", ""],
        "num_threads": [1, 128],
    },
]

_INDEX_gather_gemv_cute = {
    size: index for index, size in enumerate(_KEYS_gather_gemv_cute)
}


def key_gather_gemv_cute(*args) -> int | None:
    """Config index of ``(w, idx, x)``, or None for an input that was not
    tuned."""
    w, idx, x = args[:3]
    if (
        str(w.dtype) != "torch.int8"
        or str(idx.dtype) != "torch.int64"
        or str(x.dtype) != "torch.bfloat16"
        or not (w.is_contiguous() and idx.is_contiguous() and x.is_contiguous())
    ):
        return None
    if len(x.shape) != 1:
        return None
    size = x.shape[0]
    if tuple(w.shape) != (_MATRICES, size, size) or tuple(idx.shape) != (_GATHERED,):
        return None
    index = _INDEX_gather_gemv_cute.get(size)
    if index is None or w.data_ptr() % 16 or x.data_ptr() % 16:
        return None
    return index


def autotune_gather_gemv_cute(*args) -> dict | None:
    """Config dict for the arguments, or None for an input that was not tuned."""
    index = key_gather_gemv_cute(*args)
    return None if index is None else _CONFIGS_gather_gemv_cute[index]
