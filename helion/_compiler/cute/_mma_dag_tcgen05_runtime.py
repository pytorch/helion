# ruff: noqa: ANN001
# Runtime support for the ``cute_mma_dag`` tcgen05 compute mode (see
# ``cute_mma_dag_tcgen05.py``).  The generated kernel imports this module as
# ``_helion_mma_dag_tc`` and reaches the CUTLASS primitives (``prims``), the
# TMA descriptor type (``cuda``), the ``device/ptx.py`` rows and ``device/sync``
# waits re-exported here and the few helpers below through it; the host
# wrapper builds the tensor maps with :func:`make_tensor_map`.
from __future__ import annotations

import cutlass
from cutlass._mlir.dialects import llvm
import cutlass.cute as cute
from cutlass.cutlass_dsl import T
from cutlass.cutlass_dsl import dsl_user_op
import cutlass.experimental.cuda as cuda
import cutlass.experimental.primitives as prims

from ._flash_row_mma_runtime import pack_bf16x2  # noqa: F401
from ._flash_row_mma_runtime import pack_f16x2  # noqa: F401
from .device.ptx import atom_add_relaxed_gpu_u32
from .device.ptx import clock_u32
from .device.ptx import fence_acq_rel_gpu
from .device.ptx import ld_acquire_gpu_u32
from .device.ptx import ld_relaxed_gpu_b64
from .device.ptx import lds_v4_f32  # noqa: F401
from .device.ptx import lds_volatile_s32
from .device.ptx import st_relaxed_gpu_b64
from .device.ptx import sts_v4_f32
from .device.sync import ASM_KW
from .device.sync import mbar_wait
from .device.sync import mbar_wait_cluster
from .device.sync import mbar_wait_sleep
from .device.sync import st_async_remote_f32

__all__ = [
    "atom_add_relaxed_gpu_u32",
    "clock_u32",
    "cta2_mbar",
    "cuda",
    "fence_acq_rel_gpu",
    "ld_acquire_gpu_u32",
    "ld_relaxed_gpu_b64",
    "make_tensor_map",
    "mbar_wait",
    "mbar_wait_cluster",
    "mbar_wait_sleep",
    "pack_relu_bf16x2",
    "pack_relu_f16x2",
    "prims",
    "spin_cycles_u32",
    "spin_until_progress",
    "st_async_remote_f32",
    "st_relaxed_gpu_b64",
    "sts_v4_f32",
    "tma_swizzle",
]


def _pack_relu_x2(
    kind: str, low: object, high: object, zero: object, *, loc: object, ip: object
) -> cutlass.Uint32:
    result = llvm.inline_asm(
        T.i32(),
        [
            cutlass.Float32(high).ir_value(loc=loc, ip=ip),
            cutlass.Float32(low).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(zero).ir_value(loc=loc, ip=ip),
        ],
        f"{{ .reg .b32 t; cvt.rn.{kind}x2.f32 t, $1, $2; max.NaN.{kind}x2 $0, t, $3; }}",
        "=r,f,f,r",
        has_side_effects=False,
        loc=loc,
        ip=ip,
        **ASM_KW,
    )
    return cutlass.Uint32(result)


@dsl_user_op
def pack_relu_bf16x2(
    low: object,
    high: object,
    zero: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cutlass.Uint32:
    """``cvt.rn.bf16x2.f32`` followed by NaN-preserving ``max.NaN.bf16x2`` with 0."""
    return _pack_relu_x2("bf16", low, high, zero, loc=loc, ip=ip)


@dsl_user_op
def pack_relu_f16x2(
    low: object,
    high: object,
    zero: object,
    *,
    loc: object = None,
    ip: object = None,
) -> cutlass.Uint32:
    """``cvt.rn.f16x2.f32`` followed by NaN-preserving ``max.NaN.f16x2`` with 0."""
    return _pack_relu_x2("f16", low, high, zero, loc=loc, ip=ip)


TMEM_SPACE = 6


def tma_swizzle(name: str) -> cuda.TensorMapSwizzle:
    return {
        "none": cuda.TensorMapSwizzle.none,
        "s32b": cuda.TensorMapSwizzle.s32b,
        "s64b": cuda.TensorMapSwizzle.s64b,
        "s128b": cuda.TensorMapSwizzle.s128b,
        "s128b_atom_32b": cuda.TensorMapSwizzle.s128b_atom_32b,
    }[name]


@cute.jit
def make_tensor_map(
    tensor: cute.Tensor,
    dims: cutlass.Constexpr,
    box: cutlass.Constexpr,
    swizzle: cutlass.Constexpr,
    tf32: cutlass.Constexpr = False,
) -> cuda.TensorMap:
    """A tiled TMA descriptor over the tensor dims ``dims`` (innermost first)
    with the box ``box`` (same order) and the named swizzle.  With ``tf32``
    the box holds the tensor's fp32 elements rounded to tf32, to nearest even.

    Runs in the host wrapper: ``tensor`` is the wrapper's view of the kernel
    argument, ``dims`` the positions of the tensor's modes in TMA order.
    """
    shape = tuple(tensor.shape[d] for d in dims)  # pyrefly: ignore[bad-index]
    # The innermost dim is the operand's contiguous dim (proven at compile
    # time); the descriptor needs that unit stride as a static value.
    stride = (1, *(tensor.stride[d] for d in dims[1:]))  # pyrefly: ignore[bad-index]
    view = cute.make_tensor(tensor.iterator, cute.make_layout(shape, stride=stride))
    return cuda.create_tensor_map_tiled_from_view(
        view,
        box_dims=tuple(box),
        stride_order=tuple(range(len(dims))),
        swizzle=tma_swizzle(swizzle),
        dtype=cutlass.TFloat32 if tf32 else None,
    )


# -- the pair split's ring (``cute_mma_dag_split = "pair"``) --------------------


class cta2_mbar:
    """The barrier operand of a ``cta_group::2`` TMA load
    (``prims.cp_async_bulk_tensor_shared_cluster_global(..., group=CTA_2)``):
    the leader's copy of the shared-memory barrier ``pointer``.  The
    primitive takes the operand's ``data_ptr()`` and clears the address bit
    holding the CTA's rank in the pair itself; it wants the result as a
    shared-memory pointer, which a plain ``cutlass.Pointer`` operand does
    not give."""

    def __init__(self, pointer) -> None:
        self.pointer = pointer

    def data_ptr(self) -> cta2_mbar:
        return self

    def __and__(self, mask) -> object:
        return cutlass.inttoptr(
            cutlass.Int32(self.pointer.toint()) & mask, 3, cutlass.Int64
        )


@cute.jit
def spin_until_progress(smem_address, count) -> object:
    """Spin until the int32 progress word at ``smem_address`` reached
    ``count``; the word's value then (``cute_mma_dag_ring_prefetch``: the
    producer's running count; the word only grows, so a waiter that is late
    passes at once and sees by how much)."""
    progress = lds_volatile_s32(smem_address)
    while progress < count:
        progress = lds_volatile_s32(smem_address)
    return progress


# -- the fixup split's global exchange (``emit_fixup_exchange``) ----------------


@cute.jit
def spin_cycles_u32(cycles) -> None:
    """Spin for ``cycles`` of the SM's cycle counter (``%clock``).  The
    difference is modular, so the counter's wrap is harmless."""
    start = cutlass.Uint32(clock_u32())
    while cutlass.Uint32(clock_u32()) - start < cycles:
        pass
