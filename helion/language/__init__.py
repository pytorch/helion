from __future__ import annotations

from ._rounded_ops import _div_rn as _div_rn
from ._rounded_ops import _mul_rn as _mul_rn
from .atomic_ops import atomic_add as atomic_add
from .atomic_ops import atomic_and as atomic_and
from .atomic_ops import atomic_cas as atomic_cas
from .atomic_ops import atomic_max as atomic_max
from .atomic_ops import atomic_min as atomic_min
from .atomic_ops import atomic_or as atomic_or
from .atomic_ops import atomic_xchg as atomic_xchg
from .atomic_ops import atomic_xor as atomic_xor
from .barrier import barrier as barrier
from .builtin_ops import _builtin_max as _builtin_max
from .builtin_ops import _builtin_min as _builtin_min
from .constexpr import ConstExpr as constexpr  # noqa: F401
from .constexpr import ProcessGroupName as ProcessGroupName
from .constexpr import specialize as specialize
from .creation_ops import arange as arange
from .creation_ops import full as full
from .creation_ops import zeros as zeros
from .debug_ops import breakpoint as breakpoint  # noqa: A004
from .device_print import device_print as device_print
from .distributed_ops import AsyncCopyDescriptor as AsyncCopyDescriptor
from .distributed_ops import make_async_remote_copy as make_async_remote_copy
from .distributed_ops import remote_barrier as remote_barrier
from .inline_asm_ops import inline_asm_elementwise as inline_asm_elementwise
from .inline_triton_ops import inline_triton as inline_triton
from .inline_triton_ops import triton_kernel as triton_kernel
from .loops import grid as grid
from .loops import jagged_tile as jagged_tile
from .loops import static_range as static_range
from .loops import tile as tile
from .matmul_ops import dot as dot
from .matmul_ops import dot_scaled as dot_scaled
from .memory_ops import load as load
from .memory_ops import prefetch as prefetch
from .memory_ops import store as store
from .pdl_ops import pdl_launch_dependents as pdl_launch_dependents
from .pdl_ops import pdl_wait as pdl_wait
from .pdl_ops import prefetch_code as prefetch_code
from .quantized_ops import float4_e2m1fn_x2_to_float32 as float4_e2m1fn_x2_to_float32
from .quantized_ops import load_bfloat16_x16_to_float16 as load_bfloat16_x16_to_float16
from .quantized_ops import (
    load_float4_e2m1fn_x16_to_float16 as load_float4_e2m1fn_x16_to_float16,
)
from .random_ops import rand as rand
from .random_ops import rand4x as rand4x
from .random_ops import randint as randint
from .reduce_ops import histogram as histogram
from .reduce_ops import reduce as reduce
from .scan_ops import associative_scan as associative_scan
from .scan_ops import cumprod as cumprod
from .scan_ops import cumsum as cumsum
from .stack_tensor import StackTensor as StackTensor
from .stack_tensor import stacktensor_like as stacktensor_like
from .tile_ops import tile_begin as tile_begin
from .tile_ops import tile_block_size as tile_block_size
from .tile_ops import tile_end as tile_end
from .tile_ops import tile_id as tile_id
from .tile_ops import tile_index as tile_index
from .tile_proxy import Tile as Tile
from .tunable_ops import register_block_size as register_block_size
from .tunable_ops import register_tunable as register_tunable
from .view_ops import join as join
from .view_ops import split as split
from .view_ops import subscript as subscript

_MEMORY_OPS = (
    store,
    load,
    atomic_add,
    atomic_and,
    atomic_cas,
    atomic_max,
    atomic_min,
    atomic_or,
    atomic_xchg,
    atomic_xor,
)

# All language ops are now defined.  Import each registered backend's per-op
# codegen modules (helion/_compiler/<backend>/_codegen_modules.py) so their
# @_decorators.codegen / register_codegen handlers register with the same eager
# timing as the old per-file bottom imports.  This is driven by the backend
# registry, so adding a backend needs no edits to the core language files.
from .._compiler.backend_registry import import_backend_codegen  # noqa: E402

import_backend_codegen()
