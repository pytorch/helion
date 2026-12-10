"""Apple hardware limits and the tensor dtypes shared by the Metal backend.

Kept in a leaf module (no package imports) so codegen (``backend.py``,
``reduction.py``, ``mpp_matmul.py``, ``masked_branch.py``), the MSL preamble
(``msl_reduction.py``) and ``metal_jit.py`` can all use these without import
cycles.
"""

from __future__ import annotations

import torch
from torch._inductor.codegen.mps import DTYPE_TO_METAL as _INDUCTOR_DTYPE_TO_METAL

#: The module global that marks a kernel compiled under its ``fast_math``
#: setting (``MetalBackend.launcher_keyword_args``), which MSL emission reads:
#: the max and min helpers it takes (``c10_helpers.FAST_HELPERS``) and its
#: row values' folds (``EmitState.fast_folds``).
FAST_MATH_GLOBAL = "_METAL_FAST_MATH"

#: The module global that marks a kernel compiled with ``fp_contraction``
#: off (``MetalBackend.launcher_keyword_args``): its MSL starts with
#: ``#pragma clang fp contract(off)``, since Metal's compiler otherwise fuses
#: a separately written float multiply and add into an FMA.
NO_FP_CONTRACTION_GLOBAL = "_METAL_NO_FP_CONTRACTION"

#: The module global that marks a kernel compiled with static shapes whose
#: ``index_dtype`` is at most int32's range
#: (``MetalBackend.launcher_keyword_args``): where every tensor's
#: elements also lie within 2**31 of its base, MSL emission offsets the
#: stepped form's views in 32 bits (``EmitState.index32``) and divides a K
#: tile's offset in 32 bits where only indices read the quotient
#: (``EmitState.quotients``).
INDEX_32_GLOBAL = "_METAL_INDEX_32"

#: How many of a fragment K loop's shared runs load a tile early
#: (``metal_fragment_prefetch``): codegen records it as this module global
#: where it isn't 0, which MSL emission reads (``EmitState.prefetch_runs``).
PREFETCH_GLOBAL = "_METAL_FRAGMENT_PREFETCH"

#: The kernel parameter that holds a thread's index in its threadgroup's row
#: when ``metal_flat_threadgroup`` dispatches the threads as one row
#: (``metal_jit._generate_msl_kernel``), from which the kernel lays out ``tid``.
FLAT_TID = "_flat_tid"

# Metal SIMD-group width on all Apple GPUs.  ``c10/metal/reduction_utils.h``
# hardcodes the same assumption (see its "simdgroup is 32" comment).
SIMD_WIDTH = 32

#: Maximum threads in a Metal threadgroup.
#:
#: Numerically equal to ``per_thread_planning.MAX_THREADS_PER_BLOCK``, the cap
#: the shared per-thread tile planner (``plan_per_thread_loop_strategy``)
#: enforces; everything on this backend uses this name.
MAX_THREADS_PER_THREADGROUP = 1024

#: Threadgroup memory available to one threadgroup
#: (``maxThreadgroupMemoryLength`` on Apple-silicon GPUs).
MAX_THREADGROUP_MEMORY_BYTES = 32768

#: Direct kernel argument slots, numbered 0 through 30. By-value scalars
#: passed with setBytes use a slot as well as directly bound tensors.
MAX_DIRECT_BUFFER_SLOTS = 31

#: Bytes each row of a threadgroup tile of 4-bit codes staged as int8
#: (``mpp_matmul.stages_nibbles``) pads past its K codes, which spreads the
#: rows over threadgroup memory's banks (as MLX's ``quantized_nax.h`` pads its
#: staged tiles).
NIBBLE_PAD = 16

#: A Metal threadgroup is three-dimensional:
#: ``thread_position_in_threadgroup`` is a ``uint3``.  A kernel needing a
#: fourth thread axis has no way to express it, and indexing ``tid[3]``
#: reads past the end of that vector -- which the shader compiler accepts
#: and which silently returns garbage.
MAX_THREAD_AXES = 3

#: The dtypes whose tensors Helion's MSL binds, loads and stores.
_SUPPORTED_DTYPES = frozenset(
    {
        torch.bool,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
        torch.float32,
        torch.float16,
        torch.bfloat16,
    }
)
#: The tensor dtypes the Metal backend supports, with the MSL type each one
#: binds and loads as: Inductor's ``DTYPE_TO_METAL`` restricted to the dtypes
#: Helion's MSL handles, so the set is what each PyTorch version's table
#: offers of those (2.9 to 2.11 have no ``uint16``, ``uint32`` or
#: ``uint64``).  Since PyTorch 2.16 Inductor also maps the float8 types to
#: ``c10::metal::float8_*`` and ``float4_e2m1fn_x2`` to ``uchar``; Helion
#: handles none of them (a masked fp8 load converts to and from ``float``
#: ambiguously), so tensor arguments and ``MetalBackend.dtype_str`` reject
#: them.  An in-kernel cast still lowers through Inductor's
#: ``MetalOverrides.to_dtype``, which reads Inductor's table.
DTYPE_TO_METAL: dict[torch.dtype, str] = {
    dtype: name
    for dtype, name in _INDUCTOR_DTYPE_TO_METAL.items()
    if dtype in _SUPPORTED_DTYPES
}
