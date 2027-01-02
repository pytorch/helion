# ruff: noqa: ANN001, ANN202, ANN401
"""Gluon lowerings for Helion's ``gluon`` backend: a gluon kernel is Helion's
Triton lowering traced as a native Gluon kernel (``tl_namespace`` as ``tl``,
layouts from ``gluon_layout``), with every tcgen05 dot from ``codegen_tmem_dot``.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import dataclasses
import functools
import hashlib
from itertools import starmap
import math
import operator
import threading
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonJITFunction
from triton.experimental.gluon.language._core import builtin as gl_builtin
from triton.experimental.gluon.language.nvidia.ampere import async_copy
from triton.experimental.gluon.language.nvidia.ampere import mma_v2
from triton.experimental.gluon.language.nvidia.blackwell import TensorMemoryLayout
from triton.experimental.gluon.language.nvidia.blackwell import TensorMemoryScalesLayout
from triton.experimental.gluon.language.nvidia.blackwell import allocate_tensor_memory
from triton.experimental.gluon.language.nvidia.blackwell import tcgen05_commit
from triton.experimental.gluon.language.nvidia.blackwell import tcgen05_copy
from triton.experimental.gluon.language.nvidia.blackwell import tcgen05_mma
from triton.experimental.gluon.language.nvidia.blackwell import tcgen05_mma_scaled
from triton.experimental.gluon.language.nvidia.blackwell import tma as blackwell_tma
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared
from triton.experimental.gluon.language.nvidia.hopper import mbarrier
from triton.experimental.gluon.language.nvidia.hopper import tma
import triton.language as tl
from triton.runtime.jit import JITFunction

# pyrefly: ignore [missing-import]
from triton.tools.triton_to_gluon_translator import blackwell_helpers

# pyrefly: ignore [missing-import]
from triton.tools.triton_to_gluon_translator import common_helpers

# pyrefly: ignore [missing-import]
from triton.tools.triton_to_gluon_translator import nvidia_helpers

from ..._compat import min_dot_size
from ..._compat import torch_dtype_to_tl
from ...autotuner.config_spec import cluster_barrier_offset
from ...language import memory_ops
from ...language._tracing_ops import _for_loop
from ...language._tracing_ops import _for_loop_step
from ...language._tracing_ops import _if
from ...language._tracing_ops import _new_var
from ...language._tracing_ops import _phi
from ...language._tracing_ops import _while_loop
from ...language._tracing_ops import is_for_loop_target
from ...language.creation_ops import full
from ...language.matmul_ops import dot
from ...language.matmul_ops import dot_scaled
from ...language.view_ops import subscript

# Its stage hook compiles Gluon kernels without LLVM's SLP vectorizer.
from ...runtime.triton import gluon_slp  # noqa: F401
from ...runtime.triton import helpers as device_helpers
from ..ast_extension import ExtendedAST
from ..ast_extension import create
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..cross_loop_codegen import DESCRIPTOR_LOADS
from ..cross_loop_codegen import _is_load
from ..cross_loop_codegen import _is_tl_call
from ..cross_loop_dsmem import cluster_layout
from ..device_ir import ForLoopGraphInfo
from ..device_ir import ReductionLoopGraphInfo
from ..device_ir import control_flow_parent_entries
from ..device_ir_analysis import matmul_operand_positions
from ..indexing_strategy import concrete_extents
from ..matmul_utils import _pad_tensor
from ..matmul_utils import dot_operand
from ..node_masking import loop_carries
from . import gluon_layout

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator

    from ..device_function import DeviceFunction
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import GraphInterpreter

# The generated code's name for this module (``GluonBackend.library_imports``).
ALIAS = "_helion_gluon"


_COMPILING_NATIVE = contextvars.ContextVar("_helion_compiling_native", default=False)
# ``gluon_layout``'s trace state is process-wide: one native compile at a time
# (a thread compiling another kernel sees Triton's code generator unchanged).
_NATIVE_COMPILE_LOCK = threading.RLock()


class NativeJITFunction(GluonJITFunction):
    """A native Gluon kernel: Helion's Triton lowering traced with ``gluon_layout``,
    launched with ``maxnreg`` registers a thread (None: Triton's)."""

    maxnreg: int | None = None

    def _pack_args(  # pyrefly: ignore [bad-override]
        self,
        backend: Any,
        kwargs: dict[str, Any],
        bound_args: Any,
        specialization: Any,
        options: Any,
    ) -> Any:
        # Launches and the autotuner's precompiler both take compile options here.
        if self.maxnreg is not None:
            kwargs = {"maxnreg": self.maxnreg, **kwargs}
        return super()._pack_args(backend, kwargs, bound_args, specialization, options)

    @property
    def cache_key(self) -> str:
        # Triton keys compiled kernels on source; the layouts come from here too.
        return hashlib.sha256(
            (super().cache_key + _native_source_hash()).encode()
        ).hexdigest()

    def create_binder(self) -> Any:
        binder = super().create_binder()
        compile_source = self.compile

        def compile_native(*args: Any, **kwargs: Any) -> Any:
            with compiling_native():
                return compile_source(*args, **kwargs)

        self.compile = compile_native  # pyrefly: ignore [bad-override-param-name]
        return binder


@contextlib.contextmanager
def compiling_native() -> Iterator[None]:
    """Compile native Gluon kernels in this block: their tracing takes
    ``gluon_layout``'s semantic."""
    with _NATIVE_COMPILE_LOCK:
        token = _COMPILING_NATIVE.set(True)
        try:
            yield
        finally:
            _COMPILING_NATIVE.reset(token)


def native_kernel(fn: Any = None, *, maxnreg: int | None = None, **options: Any) -> Any:
    """Decorator of a generated gluon kernel (``maxnreg``: ``NativeJITFunction``'s;
    ``options``: ``triton.jit``'s)."""
    if fn is None:
        return functools.partial(native_kernel, maxnreg=maxnreg, **options)
    _install_native()
    kernel = NativeJITFunction(fn, **options)
    kernel.maxnreg = maxnreg
    return kernel


@functools.cache
def _native_source_hash() -> str:
    sources = (gluon_layout.__file__, __file__)
    return hashlib.sha256(b"".join(open(f, "rb").read() for f in sources)).hexdigest()


@functools.cache
def _install_native() -> None:
    gluon_layout.install(lambda generator: _COMPILING_NATIVE.get())


vector_layout = gluon_layout.vector_layout
_shared = gluon_layout._shared


# ---- software pipelining (``gluon_pipeline.software_pipeline``) -------------------------


def _pipe_layout(ptr: Any, sem: Any) -> Any:
    return sem._coalesced(ptr) if gluon_layout._is_auto(ptr) else ptr.type.layout


def _pipe_in(x: Any, shape: Any, layout: Any, sem: Any) -> Any:
    """``x`` broadcast to ``shape`` in ``layout``."""
    x = sem.settle(sem.broadcast_impl_shape(x, shape), layout)
    return x if x.type.layout == layout else sem.convert_layout(x, layout)


def _pipe_view(ptr: Any, mask: Any, shape: Any, sem: Any) -> tuple[Any, Any]:
    """``ptr`` and ``mask`` in a slot's ``shape`` (an MMA operand's: ``_mma_shape``;
    a scalar's one element, as Triton's pipeliner copies it)."""
    if not ptr.type.is_block():
        ptr = sem.splat(ptr, [1])
    if list(ptr.type.shape) == list(shape):
        return ptr, mask
    if mask is not None:
        mask = sem.reshape(sem.broadcast_impl_shape(mask, ptr.type.shape), shape, False)
    return sem.reshape(ptr, shape, False), mask


@gl_builtin
def pipe_alloc(ptr, mask, S, OPERAND=None, STAGED=False, _semantic: Any = None):
    """The ``S``-slot shared-memory ring a load of ``ptr`` streams through, None if
    ``cp.async`` cannot copy it (under 4 contiguous bytes a thread).
    An MMA operand's (``OPERAND``: ``stage``'s ``TRANSPOSED``) is in ``stage``'s
    layout when ``cp.async`` writes that (its MMA reads the slot); else an
    asynchronous MMA's (``STAGED``) is (ring or None, the restaged slots)."""
    mask = tl.core._unwrap_if_constexpr(mask)
    OPERAND, STAGED, S = map(tl.core._unwrap_if_constexpr, (OPERAND, STAGED, S))
    if OPERAND is not None:
        ptr, mask = _pipe_view(ptr, mask, _mma_shape(ptr.type.shape), _semantic)
    elif not ptr.type.is_block():
        ptr, mask = _pipe_view(ptr, mask, [1], _semantic)
    layout = _pipe_layout(ptr, _semantic)
    ty, shape = ptr.type.element_ty.element_ty, [S, *ptr.shape]
    ring = None
    if isinstance(layout, gl.BlockedLayout):
        order = layout.order
        vec = layout.size_per_thread[order[0]]
        if mask is not None and gluon_layout._is_block(mask):
            vec = min(
                vec, _semantic._ai(mask, gluon_layout._shape(ptr)).const[order[0]]
            )
        if vec * ty.primitive_bitwidth >= 32:
            ring = gl.SwizzledSharedLayout(vec, 1, 1, order)
    if OPERAND is not None:
        regs = gl.to_linear_layout(layout, ptr.shape, _semantic=_semantic)
        mma = gl.NVMMASharedLayout.get_default_for(
            ptr.shape, ty, _first_contiguous(regs, ty, OPERAND)
        )
        if ring is not None and ring.order[0] == (0 if mma.transposed else 1):  # pyrefly: ignore [missing-attribute]
            return gl.allocate_shared_memory(ty, shape, mma, _semantic=_semantic)
        if STAGED:
            staged = gl.allocate_shared_memory(ty, shape, mma, _semantic=_semantic)
            if ring is not None:
                ring = gl.allocate_shared_memory(ty, shape, ring, _semantic=_semantic)
            return tl.tuple([tl.constexpr(None) if ring is None else ring, staged])
    if ring is None:
        return None
    return gl.allocate_shared_memory(ty, shape, ring, _semantic=_semantic)


@gl_builtin
def pipe_put(
    ring, ptr, mask, pred, slot, cache_modifier="", eviction_policy="", _semantic=None
):
    """The copy of one step's load into ``slot`` of ``ring`` (masked off past the loop's end)."""
    ring, mask = (tl.core._unwrap_if_constexpr(x) for x in (ring, mask))
    if isinstance(ring, tl.tuple):
        ring = tl.core._unwrap_if_constexpr(ring[0])  # pyrefly: ignore [bad-index]
    if ring is None:
        return
    ptr, mask = _pipe_view(ptr, mask, ring.type.shape[1:], _semantic)  # pyrefly: ignore [missing-attribute]
    layout = _pipe_layout(ptr, _semantic)
    ptr = _semantic.settle(ptr, layout)  # pyrefly: ignore [missing-attribute]
    live = _semantic.splat(pred, ptr.shape, layout)  # pyrefly: ignore [missing-attribute]
    if mask is not None:
        live = _pipe_in(
            _semantic.and_(_pipe_in(mask, ptr.shape, layout, _semantic), live),  # pyrefly: ignore [missing-attribute]
            ptr.shape,
            layout,
            _semantic,
        )
    async_copy.async_load(  # pyrefly: ignore [missing-attribute]
        ring.index(slot, _semantic=_semantic),  # pyrefly: ignore [unexpected-keyword]
        ptr,
        live,
        tl.core._unwrap_if_constexpr(cache_modifier),
        tl.core._unwrap_if_constexpr(eviction_policy),
        _semantic=_semantic,
    )


@gl_builtin
def pipe_take(
    ring, slot, ptr, mask, other, cache_modifier="", eviction_policy="", _semantic=None
):
    """A pipelined load's value: read from its slot (a plain load without a ring);
    an MMA operand's slot itself, or (a pair) the value restaged in its slot."""
    ring, mask, other = (tl.core._unwrap_if_constexpr(x) for x in (ring, mask, other))
    if isinstance(ring, tl.tuple):
        # Concrete operands: a load of auto ones would anchor them (no replay
        # after the slot's store).
        ptr, mask = _pipe_view(ptr, mask, ring[1].type.shape[1:], _semantic)  # pyrefly: ignore [bad-index, missing-attribute]
        layout = _pipe_layout(ptr, _semantic)
        ptr = _semantic.settle(ptr, layout)  # pyrefly: ignore [missing-attribute]
        if mask is not None:
            mask = _pipe_in(mask, ptr.shape, layout, _semantic)
        value = pipe_take(
            ring[0],  # pyrefly: ignore [bad-index]
            slot,
            ptr,
            mask,
            other,
            cache_modifier,
            eviction_policy,
            _semantic=_semantic,
        )
        staged = ring[1].index(slot, _semantic=_semantic)  # pyrefly: ignore [bad-index]
        staged.store(value, _semantic=_semantic)
        fence_async_shared(_semantic=_semantic)
        return staged
    if ring is None:
        return tl.load(
            ptr, mask, other, cache_modifier=cache_modifier,
            eviction_policy=eviction_policy, _semantic=_semantic,
        )  # fmt: skip
    if isinstance(ring.type.layout, gl.NVMMASharedLayout):  # pyrefly: ignore [missing-attribute]
        return ring.index(slot, _semantic=_semantic)  # pyrefly: ignore [unexpected-keyword]
    scalar = not ptr.type.is_block()
    ptr, mask = _pipe_view(ptr, mask, ring.type.shape[1:], _semantic)  # pyrefly: ignore [missing-attribute]
    # (cp.async zero-fills masked lanes: a pipelined load's ``other`` is zero.)
    # The slot is refilled steps later: a use in another layout re-reads it.
    memory = ring.index(slot, _semantic=_semantic)  # pyrefly: ignore [unexpected-keyword]
    value = _semantic.slot_load(memory, _pipe_layout(ptr, _semantic))  # pyrefly: ignore [missing-attribute]
    return _semantic.unsplat(value) if scalar else value  # pyrefly: ignore [missing-attribute]


@gluon.jit
def pipe_wait(n: gl.constexpr, MMA: gl.constexpr):
    """Every thread's copies but the last ``n`` steps' landed: visible to the CTA
    (Membar puts a barrier after the wait), and with ``MMA`` (a tcgen05 MMA reads
    a slot) to the async proxy too (Membar's barrier before the MMA, one thread
    publishing every thread's fenced copies)."""
    async_copy.wait_group(n)
    if MMA:
        fence_async_shared()


@gluon.jit
def pipe_release(empty, i, S: gl.constexpr, LAST: gl.constexpr = False):  # pyrefly: ignore [bad-function-definition]
    """The MMAs of step ``i - 1`` complete (their slots free); after the loop's
    last step (``LAST``) its barriers retire."""
    mma_wait(empty, i, S)
    if LAST:
        for s in gl.static_range(S):
            mbarrier.invalidate(empty.index(s))


pipe_commit = async_copy.commit_group


# ---- ``tl`` of a gluon kernel ----------------------------------------------------
# Each ``tl.X`` Helion's Triton lowering emits is an entry of ``_TL``, else Gluon's
# namesake, else Triton's @jit standard library (traced with the Gluon semantic);
# any other name fails at trace time.


def _method(name: str) -> object:
    """``tl.<name>(x, ...)`` as the tensor method Gluon has instead."""

    @gl_builtin
    def call(x, *args: Any, _semantic: Any = None) -> Any:
        return getattr(x, name)(*args, _semantic=_semantic)

    return call


def _loaded(x: Any, _semantic: Any) -> Any:
    """``x`` in registers: a slot an MMA reads in place (``dot_input``) is read
    first (``tl`` ops leaving it unchanged return it as is)."""
    if not _shared(x.type):
        return x
    layout = gluon_layout.default_layout(x.shape, _semantic._warps())
    return x.load(layout, _semantic=_semantic)


@gl_builtin
def load_branch(x: Any, _semantic: Any = None) -> Any:
    """Choose the same register layout for each outcome of a guarded load."""
    x = _loaded(x, _semantic)
    if not x.type.is_block():
        return x
    layout = vector_layout(x.shape, x.dtype, _semantic._warps())
    return _semantic.convert_layout(x, layout)


def _slot_aware(op: Any, unchanged: Any) -> Any:
    """``tl.<op>``: a slot the op leaves as is (``unchanged``) is itself, else the
    op reads it first (``_loaded``)."""

    @gl_builtin
    def call(x: Any, *args: Any, _semantic: Any = None, **kwargs: Any) -> Any:
        if _shared(x.type) and unchanged(x, *args):
            return x
        return op(_loaded(x, _semantic), *args, _semantic=_semantic, **kwargs)

    return call


def _same_shape(x: Any, *shape: Any) -> bool:
    """(A unit batch ``pipe_alloc`` squeezed is the slot's own shape.)"""
    return list(x.shape) == tl.core._unwrap_shape(tl.core._unwrap_iterable(shape))


@gl_builtin
def _zeros(shape, dtype, layout=None, _semantic=None):
    """``tl.zeros`` as a builtin: Gluon's is a function returning an auto value."""
    return gl.full(shape, 0, dtype, layout, _semantic=_semantic)


@gl_builtin
def _integer_full(shape: Any, value: Any, dtype: Any, _semantic: Any = None) -> Any:
    # Match runtime.triton.helpers.integer_full in the caller. A separate
    # JIT function returning an AutoLayout tensor can leave the constant
    # without a layout even when its consumers have one.
    value = tl.core._unwrap_if_constexpr(value)
    dtype = tl.core._unwrap_if_constexpr(dtype)
    if not isinstance(value, tl.tensor):
        value = value != 0 if dtype == gl.int1 else int(cast("int | float", value))
    return gl.full(shape, value, dtype, _semantic=_semantic)


@gluon.jit
def _mma_drain():
    """Wait for the MMAs this thread issued so far: buffers they read are free."""
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    tcgen05_commit(bar)
    mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)


@gluon.jit
def _copy_buffer(
    dtype: gl.constexpr,
    shape: gl.constexpr,
    layout: gl.constexpr,
    TRANSPOSED: gl.constexpr,
):  # pyrefly: ignore [bad-function-definition]
    """A TMA copy's buffer and the barrier it completes on.  An MMA reading a
    copy in place (``TRANSPOSED``) reads asynchronously, so the copy waits for
    the MMAs first: a loop's next copy or restage rewrites the buffer the last
    one read."""
    if TRANSPOSED is not None:
        _mma_drain()  # pyrefly: ignore [bad-argument-count]
    smem = gl.allocate_shared_memory(dtype, shape, layout)
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    return smem, bar


@gluon.constexpr_function
def _gather_rows_layout(num_warps):
    """A TMA gather's row indices: each warp four consecutive ones a message
    (Triton's translator's ``tl_gather_tensor_descriptor``)."""
    return gl.SliceLayout(0, gl.BlockedLayout([1, 4], [32, 1], [1, num_warps], [1, 0]))


@gluon.jit
def _copied(smem, TRANSPOSED: gl.constexpr):  # pyrefly: ignore [bad-function-definition]
    """A landed TMA copy's value: read in the tile's vector layout; one an MMA
    reads in place (``TRANSPOSED``, ``stage``'s: ``plan_load``) is the copy where
    tcgen05 reads its order (``_k_major``), else restaged."""
    if TRANSPOSED is None:
        value = smem.load(vector_layout(smem.shape, smem.dtype, gl.num_warps()))  # pyrefly: ignore [missing-attribute]
    elif _k_major(smem.dtype) and TRANSPOSED:
        value = stage(
            smem.load(vector_layout(smem.shape, smem.dtype, gl.num_warps())), True  # pyrefly: ignore [bad-argument-count, missing-attribute]
        )  # fmt: skip
    else:
        value = smem
    return value


@gluon.jit
def copy_wait(copy, TRANSPOSED: gl.constexpr = None):  # pyrefly: ignore [bad-function-definition]
    """A deferred TMA copy's value (``_copied``) once it lands
    (``gluon_pipeline.sink_waits``)."""
    smem, bar = copy
    mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)
    return _copied(smem, TRANSPOSED)  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def _descriptor_load(
    desc,
    offsets,
    TRANSPOSED: gl.constexpr = None,  # pyrefly: ignore [bad-function-definition]
    DEFER: gl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    """``desc.load``: a TMA copy of the box, its value (``copy_wait``) or with
    ``DEFER`` the copy in flight."""
    smem, bar = _copy_buffer(desc.dtype, desc.block_shape, desc.layout, TRANSPOSED)  # pyrefly: ignore [bad-argument-count]
    mbarrier.expect(bar, desc.block_type.nbytes)
    tma.async_load(desc, offsets, bar, smem)  # pyrefly: ignore [missing-attribute]
    if DEFER:
        value = (smem, bar)
    else:
        value = copy_wait((smem, bar), TRANSPOSED)  # pyrefly: ignore [bad-argument-count]
    return value


@gluon.jit
def _descriptor_gather(
    desc,
    rows,
    column,
    TRANSPOSED: gl.constexpr = None,  # pyrefly: ignore [bad-function-definition]
    DEFER: gl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    """The rows ``rows`` (1-D) of a descriptor's one-row box at ``column``
    (``indexing_strategy._row_gather``) by a TMA gather into the layout its host
    laid out for them (``gluon_ring.ring_descriptor``'s ``gather_rows``), as
    ``_descriptor_load``'s copy."""
    ROWS: gl.constexpr = rows.shape[0]
    smem, bar = _copy_buffer(  # pyrefly: ignore [bad-argument-count]
        desc.dtype,
        [ROWS, desc.block_shape[1]],  # pyrefly: ignore [bad-argument-type]
        desc.layout,
        TRANSPOSED,
    )
    mbarrier.expect(bar, ROWS * desc.block_type.nbytes)
    rows = gl.convert_layout(rows, _gather_rows_layout(gl.num_warps()))
    blackwell_tma.async_gather(desc, rows, column, bar, smem)
    if DEFER:
        value = (smem, bar)
    else:
        value = copy_wait((smem, bar), TRANSPOSED)  # pyrefly: ignore [bad-argument-count]
    return value


@gluon.constexpr_function
def _mma_v2_layout(shape, num_warps):
    """mma.sync's encoding as Triton splits warps (``getMmaV2WarpsPerCTA``):
    balancing the 16-row and 8-column repetitions, ties toward M; a batched
    dot's along the batch."""
    if len(shape) == 3:
        return nvidia_helpers.tl_dot_mma_sync_layout(shape, num_warps)
    reps, warps = [-(-shape[0] // 16), -(-shape[1] // 8)], [1, 1]
    while warps[0] * warps[1] < num_warps:
        if reps[0] >= reps[1]:
            warps[0] *= 2
            reps[0] = reps[0] // 2 if reps[0] != 1 else 1
        else:
            warps[1] *= 2
            reps[1] //= 2
    return gl.NVMMADistributedLayout([2, 0], warps, [16, 8])


@gluon.constexpr_function
def _mma_shape(shape: Any) -> list[int]:
    """An MMA operand's shape: its unit batch squeezed."""
    return list(shape[1:] if len(shape) == 3 and shape[0] == 1 else shape)


@gluon.constexpr_function
def _register_dot_layout(a_ty, b_ty, precision, num_warps):
    """A register dot's result layout, operands' k width and result shape: FMA
    (fp64, fp32 ``ieee``) in the default layout, else mma.sync (a chained dot's
    warps those of the mma.sync result it reads, as Triton's)."""
    shape = [*a_ty.shape[:-1], b_ty.shape[-1]]
    dtype = a_ty.element_ty
    if dtype.is_fp64() or (dtype.is_fp32() and precision not in (None, "tf32")):
        return gluon_layout.default_layout(shape, num_warps), 0, shape
    k_width = nvidia_helpers.tl_dot_mma_sync_k_width(a_ty, b_ty)
    for lay in (a_ty.layout, b_ty.layout):
        if isinstance(lay, gl.NVMMADistributedLayout) and len(lay.warps_per_cta) == len(
            shape
        ):
            return (
                gl.NVMMADistributedLayout([2, 0], lay.warps_per_cta, lay.instr_shape),
                k_width,
                shape,
            )
    return _mma_v2_layout(shape, num_warps), k_width, shape


@gl_builtin
def _register_dot(
    a,
    b,
    acc=None,
    input_precision=None,
    allow_tf32=None,
    max_num_imprecise_acc=None,
    out_dtype=gl.float32,
    _semantic: Any = None,
):
    """``tl.dot`` of a dot ``codegen_tmem_dot`` does not take: mma.sync (fp8
    operands: ptxas upcasts them), or FMA.  A builtin, so the operand conversions
    are the caller's (``gluon_layout`` hoists loop-invariant ones); a shared-memory
    operand (a pipelined or TMA slot) is read in its operand layout."""
    precision, acc = map(tl.core._unwrap_if_constexpr, (input_precision, acc))
    layout, k_width, shape = _register_dot_layout(
        a.type, b.type, precision, _semantic._warps()
    )
    a, b = _semantic.convert_layouts(
        [(x, gl.DotOperandLayout(i, layout, k_width)) for i, x in enumerate((a, b))]
    )
    if acc is None:
        acc = gl.full(
            shape,
            0,
            tl.core._unwrap_if_constexpr(out_dtype),
            layout,
            _semantic=_semantic,
        )
    acc = gl.convert_layout(acc, layout, _semantic=_semantic)
    if k_width == 0:
        return gl.dot_fma(a, b, acc, _semantic=_semantic)
    return mma_v2(a, b, acc, precision, _semantic=_semantic)


# A register ring dot (``gluon_ring.RingLowering._ring_register_dot``) splits its
# K step across the body's warps: warp q multiplies the step's K sub-block q
# (whole 128-byte column chunks of each slot, in place: a slot of a 128-byte
# swizzled box lands chunk after chunk, and its view as [WK, rows, K / WK]
# takes chunks q, q + WK, ... as sub-block q), so no warp re-reads another's
# operand; the sub-block products are summed once, after the K loop.


@gluon.constexpr_function
def _ksplit_layout(WK, M, N, num_warps):
    """mma.sync's encoding of a [WK, M, N] K-split accumulator: a K sub-block a
    warp group, the rest of the warps on M's 16-row then N's 8-column tiles
    (replicating past them, as Triton's layouts do)."""
    rest, wm = num_warps // WK, 1
    while wm * 2 <= rest and M % (32 * wm) == 0:
        wm *= 2
    return gl.NVMMADistributedLayout([2, 0], [WK, wm, rest // wm], [1, 16, 8])


@gluon.constexpr_function
def _ksplit_rows(shape):
    return math.prod(shape[:-1])


@gluon.jit
def ksplit_zeros(M: gl.constexpr, N: gl.constexpr, WK: gl.constexpr):
    """A K-split accumulator, zero."""
    return gl.zeros([WK, M, N], gl.float32, _ksplit_layout(WK, M, N, gl.num_warps()))  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def ksplit_slot(slot, WK: gl.constexpr, TRANSPOSED: gl.constexpr):  # pyrefly: ignore [bad-function-definition]
    """A ring slot of rows x K (K contiguous, 128-byte swizzle: its box lands
    in 128-byte column chunks one after another) as ``WK`` K sub-blocks
    [WK, rows, K / WK]; ``TRANSPOSED`` (a B operand): [WK, K / WK, rows]."""
    ROWS: gl.constexpr = _ksplit_rows(slot.shape)  # pyrefly: ignore [bad-assignment]
    COLS: gl.constexpr = slot.shape[-1]
    LAYOUT: gl.constexpr = gl.NVMMASharedLayout(  # pyrefly: ignore [bad-assignment]
        128, slot.dtype.primitive_bitwidth, rank=3
    )
    view = reinterpret(slot, slot.dtype, [WK, ROWS, COLS // WK], LAYOUT)  # pyrefly: ignore [bad-argument-count]
    if TRANSPOSED:
        view = view.permute((0, 2, 1))
    return view


@gl_builtin
def ksplit_value(x, WK, TRANSPOSED, _semantic: Any = None):
    """A register operand [M, K] as ``ksplit_slot`` splits a slot's K:
    [WK, M, K / WK], sub-block q the 128-byte column chunks q, q + WK, ...;
    ``TRANSPOSED`` (a B operand [K, N]): [WK, K / WK, N].  (A plain load's
    slot is read first.)"""
    WK = cast("int", tl.core._unwrap_if_constexpr(WK))
    TRANSPOSED = tl.core._unwrap_if_constexpr(TRANSPOSED)
    x = _loaded(x, _semantic)
    rows, cols = (
        int(tl.core._unwrap_if_constexpr(s))  # pyrefly: ignore [bad-argument-type]
        for s in x.shape
    )
    k: int = rows if TRANSPOSED else cols
    chunk = 1024 // x.dtype.primitive_bitwidth  # a 128-byte column chunk
    chunks = k // WK // chunk  # a sub-block's
    if TRANSPOSED:
        x = gl.reshape(x, [chunks, WK, chunk, cols], _semantic=_semantic)
        x = gl.permute(x, (1, 0, 2, 3), _semantic=_semantic)
        return gl.reshape(x, [WK, rows // WK, cols], _semantic=_semantic)
    x = gl.reshape(x, [rows, chunks, WK, chunk], _semantic=_semantic)
    x = gl.permute(x, (2, 0, 1, 3), _semantic=_semantic)
    return gl.reshape(x, [WK, rows, cols // WK], _semantic=_semantic)


@gl_builtin
def ksplit_read(slot, M, N, WK, LHS, TRANSPOSED, _semantic: Any = None):
    """A ring slot read straight into the register layout whose ``ksplit_value``
    (after ``TRANSPOSED``, the dot's view of the value) is the K-split dot's
    operand layout (``LHS``: A, else B): elementwise ops between the read and
    the dot keep it, and the dot takes the value with no conversion.  The
    slot holds the operand ([M, K] for A, [K, N] for B), transposed if
    ``TRANSPOSED``, beside unit dimensions."""
    M, N, WK = (cast("int", tl.core._unwrap_if_constexpr(v)) for v in (M, N, WK))
    LHS, TRANSPOSED = map(tl.core._unwrap_if_constexpr, (LHS, TRANSPOSED))
    shape: list[int] = [
        int(tl.core._unwrap_if_constexpr(d))  # pyrefly: ignore [bad-argument-type]
        for d in slot.shape
    ]
    dims = [i for i, d in enumerate(shape) if d != 1]
    rows, cols = (shape[i] for i in dims)
    k = (cols if TRANSPOSED else rows) if not LHS else (rows if TRANSPOSED else cols)
    chunk = 1024 // slot.dtype.primitive_bitwidth
    k_width = 32 // slot.dtype.primitive_bitwidth
    operand = gl.DotOperandLayout(
        0 if LHS else 1, _ksplit_layout(WK, M, N, _semantic._warps()), k_width
    )
    linear: Any = tl.core._unwrap_if_constexpr(
        _semantic.to_linear_layout(
            operand, [WK, M, k // WK] if LHS else [WK, k // WK, N]
        )
    )

    def place(basis: list[int]) -> list[int]:
        """An operand coordinate (sub-block, row / K, K / column) in the slot."""
        q, i, j = basis
        rest, kk = (i, j) if LHS else (j, i)
        index = ((kk // chunk) * WK + q) * chunk + kk % chunk
        pair = (rest, index) if LHS else (index, rest)
        pair = pair[::-1] if TRANSPOSED else pair
        out = [0] * len(shape)
        out[dims[0]], out[dims[1]] = pair
        return out

    layout = gl.DistributedLinearLayout(
        [place(b) for b in linear.reg_bases],
        [place(b) for b in linear.lane_bases],
        [place(b) for b in linear.warp_bases],
        [place(b) for b in linear.block_bases],
        shape,
    )
    return slot.load(layout, _semantic=_semantic)


@gl_builtin
def ksplit_mma(a, b, acc, _semantic: Any = None):
    """``acc`` + the K sub-blocks' products: each warp group's mma.sync over its
    sub-block of ``a`` [WK, M, k] and ``b`` [WK, k, N] (a shared operand read in
    its operand layout)."""
    layout = acc.type.layout
    k_width = nvidia_helpers.tl_dot_mma_sync_k_width(a.type, b.type)
    a, b = _semantic.convert_layouts(
        [(x, gl.DotOperandLayout(i, layout, k_width)) for i, x in enumerate((a, b))]
    )
    return mma_v2(a, b, acc, None, _semantic=_semantic)


@gluon.constexpr_function
def _fold_layout(WK, M, N, num_warps):
    """Each thread holding every K sub-block's value of its outputs."""
    tn = min(N, 32)
    return gl.BlockedLayout([WK, 1, 1], [1, 32 // tn, tn], [1, num_warps, 1], [2, 1, 0])


@gluon.jit
def ksplit_fold(acc, init, INIT: gl.constexpr):  # pyrefly: ignore [bad-function-definition]
    """A K-split accumulator's sum over its sub-blocks, in sub-block order,
    through shared memory (plus ``init`` if ``INIT``)."""
    WK: gl.constexpr = acc.shape[0]
    M: gl.constexpr = acc.shape[1]
    N: gl.constexpr = acc.shape[2]
    buffer = gl.allocate_shared_memory(
        gl.float32, [WK, M, N], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    buffer.store(acc)
    gl.barrier()
    result = gl.sum(buffer.load(_fold_layout(WK, M, N, gl.num_warps())), axis=0)  # pyrefly: ignore [bad-argument-count]
    gl.barrier()
    if INIT:
        result = result + gl.convert_layout(
            init,
            result.type.layout,  # pyrefly: ignore [missing-attribute]
        )
    return result


@gluon.constexpr_function
def _float_view(dtype, fmt):
    """The float dtype whose bits an integer-stored operand of format ``fmt``
    holds (``uint8`` e4m3 / e5m2, ``uint16`` bf16 / fp16), as Triton's
    ``semantic.dot_scaled`` bitcasts it; None for float storage and e2m1.  (No
    module-level table: Gluon rejects a constexpr function that calls a dict's
    methods.)"""
    if not dtype.is_int() or fmt == "e2m1":
        return None
    return {
        "e4m3": gl.float8e4nv,
        "e5m2": gl.float8e5,
        "bf16": gl.bfloat16,
        "fp16": gl.float16,
    }[fmt]


@gluon.constexpr_function
def _compute_format(lhs_scale, lhs_format, rhs_scale, rhs_format):
    """The format the translator computes the unscaled dot in: fp16 when either
    operand is fp16, else bf16, an E4M3-scaled operand counting as bf16
    (``_decoded_format``)."""
    # (Gluon's constexpr functions call no Python helpers: the E4M3 test is inline.)
    lhs_e4m3 = lhs_scale is not None and lhs_scale.dtype == gl.float8e4nv
    rhs_e4m3 = rhs_scale is not None and rhs_scale.dtype == gl.float8e4nv
    formats = ("bf16" if lhs_e4m3 else lhs_format, "bf16" if rhs_e4m3 else rhs_format)
    return "fp16" if "fp16" in formats else "bf16"


@gluon.constexpr_function
def _decoded_format(scale, fmt, compute):
    """The format ``_decoded_operand`` leaves an operand in: its own unscaled; bf16
    scaled by E4M3 scales; ``compute`` (``_compute_format``) scaled by E8M0
    scales."""
    if scale is None:
        return fmt
    return "bf16" if scale.dtype == gl.float8e4nv else compute


@gluon.constexpr_function
def _decoded_dtype(scale, compute):
    """The dtype ``_decoded_operand`` scales an operand in (``_decoded_format``)."""
    e4m3 = scale is not None and scale.dtype == gl.float8e4nv
    return gl.bfloat16 if e4m3 or compute == "bf16" else gl.float16


@gluon.jit
def _e8m0_values(scale):
    """E8M0 scale bytes (``uint8`` / ``int8``) as their fp32 factors: ``2 ** (byte
    - 127)``, byte 0 the subnormal ``2 ** -127`` and byte 255 NaN, as
    ``hl.dot_scaled`` documents them (the translator's fast-math decode shifts the
    byte into the exponent: 255 is inf and 0 is 0)."""
    byte = scale.to(gl.uint8, bitcast=True).to(gl.int32)
    bits = gl.where(byte == 0, 0x00400000, byte << 23)
    return gl.where(byte == 255, float("nan"), bits.to(gl.float32, bitcast=True))


@gluon.jit
def _decoded_operand(
    v, scale, FORMAT: gl.constexpr, OPERAND: gl.constexpr, COMPUTE: gl.constexpr
):
    """An operand of ``tl.dot_scaled`` as the translator's decomposition takes it
    unscaled: integer storage viewed as its float format (``_float_view``), and a
    scaled operand times its block scales, in bf16 for E4M3 scales and in the
    ``COMPUTE`` format (``_compute_format``) for E8M0 scales, the dtypes the
    decomposition used before Helion decoded the scales (``_decoded_dtype``).
    E4M3 scales are unsigned (UE4M3, as ``hl.dot_scaled`` documents them and the
    block-scaled MMAs read them): a scale counts as its magnitude; E8M0 scales
    decode through ``_e8m0_values``."""
    RANK: gl.constexpr = len(v.type.shape)  # pyrefly: ignore [bad-assignment]
    K: gl.constexpr = RANK - 1 - OPERAND
    DTYPE: gl.constexpr = _decoded_dtype(scale, COMPUTE)  # pyrefly: ignore [bad-assignment]
    VIEW: gl.constexpr = _float_view(v.dtype, FORMAT)  # pyrefly: ignore [bad-assignment]
    if VIEW is not None:
        v = v.to(VIEW, bitcast=True)
    if scale is not None:
        if FORMAT == "e2m1":
            v = gl.fp4_to_fp(v, DTYPE, K)
        else:
            v = v.to(DTYPE)
        if OPERAND == 1:
            # pyrefly: ignore [bad-assignment]
            order: gl.constexpr = common_helpers.tl_dot_decomposed_get_transposed_order(
                RANK
            )
            scale = gl.permute(scale, order)
        if scale.dtype == gl.float8e4nv:
            factor = gl.abs(scale.to(DTYPE))
        else:
            factor = _e8m0_values(scale).to(DTYPE)
        factor = common_helpers.tl_dot_decomposed_broadcast_scale(
            factor, K, v.shape[K] // scale.shape[K]
        )
        v = v * gl.convert_layout(factor, v.type.layout)
    return v


@gluon.jit
def _decomposed_dot_scaled(
    lhs,
    lhs_scale,
    lhs_format,
    rhs,
    rhs_scale,
    rhs_format,
    acc=None,
    fast_math=False,
    lhs_k_pack=True,
    rhs_k_pack=True,
    out_dtype=gl.float32,
):
    """``tl.dot_scaled`` of a dot ``codegen_tmem_dot`` does not take: the operands
    decoded and scaled here (``_decoded_operand``), then the translator's
    decomposition of the unscaled dot."""
    # pyrefly: ignore [bad-assignment]
    COMPUTE: gl.constexpr = _compute_format(
        lhs_scale, lhs_format, rhs_scale, rhs_format
    )
    lhs = _decoded_operand(lhs, lhs_scale, lhs_format, 0, COMPUTE)  # pyrefly: ignore [bad-argument-count, bad-argument-type]
    rhs = _decoded_operand(rhs, rhs_scale, rhs_format, 1, COMPUTE)  # pyrefly: ignore [bad-argument-count, bad-argument-type]
    return common_helpers.tl_dot_decomposed_block_scales_impl(
        _decomposed_dot_scaled, _register_dot,  # pyrefly: ignore [bad-argument-type]
        lhs, None, _decoded_format(lhs_scale, lhs_format, COMPUTE),
        rhs, None, _decoded_format(rhs_scale, rhs_format, COMPUTE),
        acc, True, lhs_k_pack, rhs_k_pack, out_dtype,
    )  # fmt: skip


@gl_builtin
def _dot_scaled(
    *args: Any,
    acc: Any = None,
    _semantic: Any = None,
    _generator: Any = None,
    **kwargs: Any,
) -> Any:
    """``_decomposed_dot_scaled`` with its accumulator in the register dot's layout
    first: a loop's dry run then calls it with the loop's own types (a callee
    of auto values left uncalled is one Gluon rejects)."""
    if acc is not None:
        layout = _mma_v2_layout(acc.shape, _semantic._warps())
        acc = _semantic.settle(acc, layout)
    kwargs["acc"] = acc
    return _generator.call_JitFunction(_decomposed_dot_scaled, args, kwargs)


_TL: dict[str, object] = {
    "extra": types.SimpleNamespace(cuda=tl.extra.cuda, libdevice=gl.extra.libdevice),
    "range": tl.range,
    "PropagateNan": tl.PropagateNan,
    "debug_barrier": gl.barrier,
    **{name: _method(name) for name in ("permute", "trans", "view")},
    "broadcast_to": _slot_aware(tl.broadcast_to, _same_shape),
    "reshape": _slot_aware(tl.reshape, _same_shape),
    "zeros": _zeros,
    "integer_full": _integer_full,
    "scalar_integer_full": device_helpers.integer_full,
    "device_error": device_helpers.device_error,
    "max_propagate_nan": device_helpers.max_propagate_nan,
    "min_propagate_nan": device_helpers.min_propagate_nan,
    "cast": _slot_aware(
        tl.cast, lambda x, dtype, *_: x.dtype == tl.core._unwrap_if_constexpr(dtype)
    ),
    "dot": _register_dot,
    "dot_scaled": _dot_scaled,
    "load_tensor_descriptor": _descriptor_load,
    "gather_tensor_descriptor": _descriptor_gather,
    "store_tensor_descriptor": nvidia_helpers.tl_store_tensor_descriptor,
}


def _tl(name: str) -> object:
    if name in _TL:
        return _TL[name]
    if hasattr(gl, name):
        return getattr(gl, name)
    if isinstance(value := getattr(tl, name, None), JITFunction):
        return value
    raise AttributeError(f"tl.{name} is not supported on gluon")


# The generated code's ``tl`` (``GluonBackend.library_imports``).
tl_namespace = types.ModuleType("helion_gluon_tl")
tl_namespace.__getattr__ = _tl  # pyrefly: ignore [missing-attribute]


# ---- in-band transports (``distributed_ops``) -----------------------------------


@gl_builtin
def store_layout(ptr: Any, value: Any, _semantic: Any = None) -> Any:
    """``value`` in the layout a store of it through ``ptr`` takes: a push packs its
    words from the registers its tile's local store writes, so that store's
    conversion serves both (``HelionGluonSemantic.store_layout``)."""
    return _semantic.store_layout(ptr, value)


@gl_builtin
def line_operands(*args: Any, LINE: Any = None, _semantic: Any = None) -> Any:
    """``args`` (an asm store's element offsets, then its other operands) in a layout
    each warp of which writes whole lines of ``LINE`` elements: a push's values arrive
    in their producer's layout (a TMEM accumulator's holds a row a lane), whose warp
    stores would each write many lines in part (``HelionGluonSemantic.line_operands``)."""
    line = int(tl.core._unwrap_if_constexpr(LINE))  # pyrefly: ignore [bad-argument-type]
    return tuple(_semantic.line_operands(list(args), line))


# ---- dsmem transports (``cross_loop_dsmem``) ----------------------------------
# Every CTA of a launch cluster holds every entry's barrier and slab in
# ``CLUSTER_SMEM`` (``cluster_entry``).  A producer task polls the flags of the
# ranks it sends to (rank 0; every rank for a per-rank consumer or a
# replicated slab; its own CTA for a local slab) for this launch's value
# (``cluster_ready``), then sends its tile with st.async, whose bytes complete
# those ranks' barriers (``cluster_send``); the consumer task waits for phase 0
# and reads the slab from its own CTA (``cluster_recv``).  Offsets are bytes
# into ``CLUSTER_SMEM``; a tile moves ``VEC`` contiguous 32-bit elements at
# once, one of the ``COPIES`` threads holding an element sending it.
#
# The flag is a relaxed store: ``cluster_entry``'s fence.mbarrier_init orders
# the barriers' init before it, and a send that lands before the rank it
# reaches arms its barrier only takes the tx-count negative (the arrival still
# pending keeps the phase open); a release store would be a GPU-wide fence
# behind every bulk copy in flight.
#
# Shared memory is not cleared between CTAs: a CTA may take the shared memory
# of one that exited, of another kernel or of this launch (its CTAs need not
# start together: PDL, other streams).  So every CTA clears its flag as it
# exits (``cluster_exit``), after it has waited for every send to it, in its
# consumer task or (a replicated slab's, which a CTA may never read) in
# ``cluster_exit``: each poll of a rank precedes a send that rank waits for,
# so a raised flag a poll finds is that rank's.  Against what other kernels
# leave there, the flag (bytes 0 to 7, one word: the PTX memory model orders a
# vector access's elements as separate operations) holds a 64-bit hash of the
# launch epoch, the cluster's linear id and the kernel's launch-state address
# (splitmix64's finalizer), with its top bit set so it is never the cleared 0:
# data another kernel left matches it only by chance, about 1 in 2**63 a
# launch.  (The hardware cluster barrier would need every thread, which a
# warp-specialized kernel's padding warps never are.)
CLUSTER_SMEM = "helion_cluster_smem"
_CLUSTER_VALUE = (
    "mov.u32 t, %clusterid.z; mov.u32 u, %nclusterid.y; mov.u32 w, %clusterid.y; "
    "mad.lo.u32 t, t, u, w; mov.u32 u, %nclusterid.x; mov.u32 w, %clusterid.x; "
    "mad.lo.u32 t, t, u, w; cvt.u64.u32 c, t; shl.b64 c, c, 32; "
    "cvt.u64.u32 v, $1; or.b64 v, v, c; xor.b64 v, v, $2; "
    "shr.u64 s, v, 30; xor.b64 v, v, s; mul.lo.u64 v, v, 0xbf58476d1ce4e5b9; "
    "shr.u64 s, v, 27; xor.b64 v, v, s; mul.lo.u64 v, v, 0x94d049bb133111eb; "
    "shr.u64 s, v, 31; xor.b64 v, v, s; or.b64 v, v, 0x8000000000000000; "
)
_CLUSTER_FLAG = gl.constexpr(
    "{ .reg .pred p; .reg .b32 t, u, w, a; .reg .b64 v, s, c; "
    + _CLUSTER_VALUE
    + "mov.u32 t, %tid.x; setp.eq.u32 p, t, 0; "
    f"mov.u32 a, {CLUSTER_SMEM}; "
    "@p st.relaxed.cluster.shared::cta.u64 [a], v; mov.u32 $0, 0; }"
)


@gluon.constexpr_function
def _cluster_exit_asm(waits):
    """Wait for the barriers at byte offsets ``waits`` (comma separated, maybe
    none) to complete phase 0, then clear the flag (thread 0)."""
    return (
        "{ .reg .pred p, w; .reg .b32 t, a; .reg .b64 z; mov.b64 z, 0; "
        + "".join(
            f"mov.u32 a, {CLUSTER_SMEM}; add.u32 a, a, {int(offset)}; "
            f"HCLX{i}_${{:uid}}: mbarrier.try_wait.parity.acquire.cluster"
            f".shared::cta.b64 w, [a], 0; @!w bra HCLX{i}_${{:uid}}; "
            for i, offset in enumerate(o for o in str(waits).split(",") if o)
        )
        + "mov.u32 t, %tid.x; setp.eq.u32 p, t, 0; "
        f"mov.u32 a, {CLUSTER_SMEM}; "
        "@p st.relaxed.cluster.shared::cta.u64 [a], z; mov.u32 $0, $1; }"
    )


@gluon.constexpr_function
def _cluster_ready_asm(ranks):
    """Wait for the flags of ranks ``0 .. ranks - 1`` in turn (0: this CTA's)."""
    return (
        "{ .reg .pred q; .reg .b32 t, u, w, a; .reg .b64 v, s, c, f; "
        + _CLUSTER_VALUE
        + "".join(
            f"mov.u32 a, {CLUSTER_SMEM}; "
            + ("" if rank < 0 else f"mapa.shared::cluster.u32 a, a, {rank}; ")
            + f"HCLR{rank + 1}_${{:uid}}: ld.acquire.cluster.shared::cluster.u64 f, [a]; "
            f"setp.ne.u64 q, f, v; @q bra HCLR{rank + 1}_${{:uid}}; "
            for rank in (range(int(ranks)) if int(ranks) else [-1])
        )
        + "mov.u32 $0, 0; }"
    )


# Triton keys a compile by what jit code references: a plain function fails.
_cluster_barrier_offset = gluon.constexpr_function(cluster_barrier_offset)


@gluon.constexpr_function
def _cluster_entry_asm(area, expects):
    expects = [int(n) for n in str(expects).split(",")]
    barriers = [_cluster_barrier_offset(i) for i in range(len(expects))]
    return (
        f".shared .align 1024 .b8 {CLUSTER_SMEM}[{area}]; "
        "{ .reg .pred p; .reg .b32 t, b; mov.u32 t, %tid.x; setp.eq.u32 p, t, 0; "
        f"mov.u32 b, {CLUSTER_SMEM}; "
        + "".join(f"@p mbarrier.init.shared::cta.b64 [b+{o}], 1; " for o in barriers)
        + "@p fence.mbarrier_init.release.cluster; "
        + "".join(
            f"@p mbarrier.arrive.expect_tx.shared::cta.b64 _, [b+{o}], {n}; "
            for o, n in zip(barriers, expects, strict=True)
        )
        + "} mov.u32 $0, $1;"
    )


@gluon.jit
def cluster_entry(AREA: gl.constexpr, EXPECTS: gl.constexpr):
    """Declare ``CLUSTER_SMEM`` (``AREA`` bytes) and arm its barriers, one
    arrival and the bytes of ``EXPECTS`` (comma separated) each (thread 0, at
    kernel entry)."""
    gl.inline_asm_elementwise(
        # pyrefly: ignore [bad-argument-type]
        _cluster_entry_asm(AREA, EXPECTS),
        "=r,r",
        [gl.program_id(0)],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def cluster_flag(epoch, state):
    """Raise the flag to this launch's value (``epoch``, of the launch state at
    ``state``) and this cluster's id once the barriers are armed (thread 0,
    which armed them)."""
    return gl.inline_asm_elementwise(
        # pyrefly: ignore [bad-argument-type]
        _CLUSTER_FLAG,
        "=r,r,l",
        [epoch.to(gl.int32, bitcast=True), state],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def cluster_exit(WAITS: gl.constexpr):
    """Clear the flag (thread 0, at the kernel's end): a CTA that later takes
    this shared memory finds no raised flag.  First the barriers at byte
    offsets ``WAITS`` (comma separated) complete: the replicated slabs', whose
    sends reach every CTA, including one that never reads them."""
    gl.inline_asm_elementwise(
        # pyrefly: ignore [bad-argument-type]
        _cluster_exit_asm(WAITS),
        "=r,r",
        [gl.program_id(0)],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def cluster_ready(epoch, state, RANKS: gl.constexpr):
    """Wait until the flags of ranks ``0 .. RANKS - 1`` (the ranks the sends
    reach; 0: this CTA, for local slabs only) hold this launch's value and
    this cluster's id; returns the token a send depends on."""
    return gl.inline_asm_elementwise(
        # pyrefly: ignore [bad-argument-type]
        _cluster_ready_asm(RANKS),
        "=r,r,l",
        [epoch.to(gl.int32, bitcast=True), state],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


# The dimensions ``dsmem_transports`` checks the tiles against.
_cluster_layout_dims = gluon.constexpr_function(cluster_layout)


@gluon.constexpr_function
def _cluster_layout(shape, vec, num_warps):
    dims = _cluster_layout_dims([int(d) for d in shape], vec, num_warps)
    if dims is None:
        raise ValueError(f"a dsmem transport cannot move a {shape} tile")
    per, lanes, warps, _ = dims
    return gl.BlockedLayout(per, lanes, warps, list(reversed(range(len(shape)))))


@gluon.constexpr_function
def _cluster_send_asm(vec, bar, rank, guarded):
    vals = ", ".join(f"${vec + i}" for i in range(vec))
    # Guarded: only where the operand after ``ready`` is nonzero.
    guard = f"setp.ne.u32 p, ${4 * vec}, 0; @p " if guarded else ""
    # Rank -1: this CTA (its shared::cta addresses are its shared::cluster ones).
    to = (
        ""
        if int(rank) < 0
        else f"mapa.shared::cluster.u32 a, a, {rank}; "
        f"mapa.shared::cluster.u32 m, m, {rank}; "
    )
    return (
        f"{{ .reg .pred p; .reg .b32 a, m; mov.u32 a, {CLUSTER_SMEM}; "
        f"add.u32 a, a, ${2 * vec}; "
        f"mov.u32 m, {CLUSTER_SMEM}; add.u32 m, m, {bar}; {to}{guard}"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes"
        + (
            f".v{vec}.b32 [a], {{{vals}}}, [m]; "
            if vec > 1
            else f".b32 [a], {vals}, [m]; "
        )
        + " ".join(f"mov.u32 ${i}, 0;" for i in range(vec))
        + " }"
    )


@gluon.constexpr_function
def _cluster_recv_asm(vec, bar):
    vals = ", ".join(f"${i}" for i in range(vec))
    return (
        f"{{ .reg .pred w; .reg .b32 a, b; mov.u32 b, {CLUSTER_SMEM}; add.u32 b, b, {bar}; "
        "HCLW${:uid}: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 w, [b], 0; "
        f"@!w bra HCLW${{:uid}}; mov.u32 a, {CLUSTER_SMEM}; add.u32 a, a, ${vec}; "
        + (
            f"ld.shared.v{vec}.b32 {{{vals}}}, [a]; }}"
            if vec > 1
            else f"ld.shared.b32 {vals}, [a]; }}"
        )
    )


@gluon.constexpr_function
def _cluster_constraints(vec, inputs):
    return ",".join(["=r"] * vec + ["r"] * (vec * inputs))


@gluon.constexpr_function
def _cluster_copies_shape(copies, shape):
    """A tile's elements as one dimension, after a dimension of its copies."""
    return [int(copies), math.prod(int(d) for d in shape)]


@gluon.jit
def cluster_send(
    value,
    offsets,
    ready,
    BAR: gl.constexpr,
    VEC: gl.constexpr,
    RANK: gl.constexpr,
    COPIES: gl.constexpr,
):
    """Send ``value`` (32-bit elements) to rank ``RANK``'s ``CLUSTER_SMEM``
    (-1: this CTA's) at byte ``offsets``, completing that rank's barrier at
    byte ``BAR`` (``ready``: ``cluster_ready``'s token).  A tile whose layout
    puts each element on ``COPIES`` threads goes as that many copies of it
    (a leading dimension), only the first of which sends."""
    if COPIES == 1:
        layout: gl.constexpr = _cluster_layout(  # pyrefly: ignore [bad-assignment]
            value.shape, VEC, gl.num_warps()
        )
        words = gl.convert_layout(value, layout).to(gl.int32, bitcast=True)
        at = gl.convert_layout(offsets, layout)
        return gl.inline_asm_elementwise(
            # pyrefly: ignore [bad-argument-type]
            _cluster_send_asm(VEC, BAR, RANK, False),
            # pyrefly: ignore [bad-argument-type]
            _cluster_constraints(VEC, 3),
            [words, at, at * 0 + ready],
            dtype=gl.int32,
            is_pure=False,
            # pyrefly: ignore [bad-argument-type]
            pack=VEC,
        )
    # Not dedented: a constexpr branch's return leaves the code past it compiled.
    else:  # noqa: RET505
        shape: gl.constexpr = _cluster_copies_shape(  # pyrefly: ignore [bad-assignment]
            COPIES, value.shape
        )
        layout: gl.constexpr = _cluster_layout(  # pyrefly: ignore [bad-assignment]
            shape, VEC, gl.num_warps()
        )
        # pyrefly: ignore [bad-assignment, bad-argument-type]
        row: gl.constexpr = gl.SliceLayout(0, layout)
        words = gl.convert_layout(gl.reshape(value, [shape[1]]), row)
        at = gl.convert_layout(gl.reshape(offsets, [shape[1]]), row)
        # pyrefly: ignore [bad-argument-type]
        copy = gl.arange(0, COPIES, layout=gl.SliceLayout(1, layout))
        first = gl.expand_dims((copy == 0).to(gl.int32), 1)
        words, first = gl.broadcast(gl.expand_dims(words, 0), first)
        at, first = gl.broadcast(gl.expand_dims(at, 0), first)
        return gl.inline_asm_elementwise(
            # pyrefly: ignore [bad-argument-type]
            _cluster_send_asm(VEC, BAR, RANK, True),
            # pyrefly: ignore [bad-argument-type]
            _cluster_constraints(VEC, 4),
            [words.to(gl.int32, bitcast=True), at, at * 0 + ready, first],
            dtype=gl.int32,
            is_pure=False,
            # pyrefly: ignore [bad-argument-type]
            pack=VEC,
        )


@gluon.jit
def cluster_recv(offsets, DTYPE: gl.constexpr, BAR: gl.constexpr, VEC: gl.constexpr):
    """This CTA's slab at byte ``offsets`` once its barrier at byte ``BAR`` has
    completed phase 0, in ``offsets``' layout."""
    layout: gl.constexpr = _cluster_layout(  # pyrefly: ignore [bad-assignment]
        offsets.shape, VEC, gl.num_warps()
    )
    words = gl.inline_asm_elementwise(
        # pyrefly: ignore [bad-argument-type]
        _cluster_recv_asm(VEC, BAR),
        # pyrefly: ignore [bad-argument-type]
        _cluster_constraints(VEC, 1),
        [gl.convert_layout(offsets, layout)],
        dtype=gl.int32,
        is_pure=False,
        # pyrefly: ignore [bad-argument-type]
        pack=VEC,
    )
    # pyrefly: ignore [bad-argument-type]
    return gl.convert_layout(words.to(DTYPE, bitcast=True), offsets.type.layout)


# ---- single ops ----------------------------------------------------------------
# A tcgen05 dot is MMA ``count`` of its thread, arriving on ``done[count % S]``.
# Its tensor-memory accumulator stays through the loop (``acc_alloc`` /
# ``acc_read``), goes in and out per statement (``acc_put`` / ``acc_get``), or is
# a slot of an MMA partition's accumulator ring (``acc_claim`` / ``acc_take``).


@gluon.jit
def view_reshape(x, SHAPE: gl.constexpr):
    return x.reshape(SHAPE)


@gluon.jit
def view_permute(x, ORDER: gl.constexpr):
    return x.permute(ORDER)


@gl_builtin
def reinterpret(x, dtype, shape, layout, _semantic: Any = None):
    """A memory descriptor's view as ``shape`` of ``dtype`` in ``layout``
    (``_reinterpret`` on Triton 3.8, ``reinterpret`` from 3.9)."""
    method = getattr(x, "reinterpret", None) or x._reinterpret
    return method(dtype, shape, layout, _semantic=_semantic)


@gluon.jit
def view_dtype(x, DTYPE: gl.constexpr):
    return reinterpret(x, DTYPE, x.shape, x.layout)  # pyrefly: ignore [bad-argument-count]


@gl_builtin
def stage(
    x,
    TRANSPOSED,
    SHAPE=None,
    PADDED=False,
    done=None,
    count=0,
    S=1,
    _semantic: Any = None,
):
    """A body value staged as a shared-memory MMA operand, broadcast to ``SHAPE``
    there, as Triton stages one: in its registers' contiguous dimension, K-major
    where tcgen05 reads no other order (``_k_major``: first dimension contiguous
    if ``TRANSPOSED``);
    ``PADDED``: fp4 beside an 8-bit operand; a unit batch squeezed.  A
    shared-memory value (a slot read in place) is its own operand.  With ``done``
    (its MMAs' completion, number ``count`` next), the store waits for the MMA
    that read the previous restage, into memory allocated ahead of the loop
    (Triton's: nothing else reuses it while the MMA reads)."""
    TRANSPOSED, SHAPE, PADDED, done = map(
        tl.core._unwrap_if_constexpr, (TRANSPOSED, SHAPE, PADDED, done)
    )
    shape = _mma_shape(x.type.shape)
    if len(x.type.shape) != len(shape):  # pyrefly: ignore [bad-argument-type]
        x = x.reshape(shape, _semantic=_semantic)
    if _shared(x.type):
        return x
    if done is not None:
        mma_wait(done, count, S, _semantic=_semantic)
    t = _semantic.settle(x, gluon_layout.default_layout(shape, _semantic._warps()))
    if SHAPE is not None:
        t = t.broadcast_to(SHAPE, _semantic=_semantic)
    regs = gl.to_linear_layout(t.type.layout, t.shape, _semantic=_semantic)
    layout = gl.NVMMASharedLayout.get_default_for(
        t.shape, t.dtype, _first_contiguous(regs, t.dtype, TRANSPOSED), PADDED
    )
    if done is None:
        smem = gl.allocate_shared_memory(
            t.dtype, t.shape, layout, t, _semantic=_semantic
        )
    else:
        smem = _semantic.loop_buffer(t.dtype, t.shape, layout)
        smem.store(t, _semantic=_semantic)
    fence_async_shared(_semantic=_semantic)
    return smem


@gl_builtin
def slot_store(slot, x, _semantic: Any = None):
    """A body value into the shared-memory ``slot`` (``gluon_ring.ring_fill``),
    its registers settled as ``stage`` settles them."""
    shape = [int(d) for d in x.type.shape]
    t = _semantic.settle(x, gluon_layout.default_layout(shape, _semantic._warps()))
    slot.store(t, _semantic=_semantic)


@gluon.constexpr_function
def _k_major(dtype: Any) -> bool:
    """Whether tcgen05 reads ``dtype`` operands K-major only (Triton's MMAv5 rule:
    tf32, and fp4 packed in bytes); others in either order."""
    return dtype.primitive_bitwidth == 32 or dtype.is_int()


@gluon.constexpr_function
def _first_contiguous(regs: Any, dtype: Any, transposed: Any) -> bool:
    if _k_major(dtype) or len(regs.shape) != 2:
        return transposed
    basis = next((b for b in [*regs.reg_bases, *regs.lane_bases] if any(b)), [0, 1])
    return basis[1] == 0


@gluon.constexpr_function
def acc_layout(M: Any, N: Any, dtype: Any = gl.float32) -> TensorMemoryLayout:
    """Triton's tensor-memory layout of a dot accumulator ([M, N] of ``dtype``)."""
    block = [128 if M >= 128 else 64, min(N, 256)]
    return TensorMemoryLayout(block, col_stride=32 // dtype.primitive_bitwidth)  # pyrefly: ignore [bad-argument-type]


@gluon.jit
def acc_tile(M: gl.constexpr, N: gl.constexpr, DTYPE: gl.constexpr = gl.float32):  # pyrefly: ignore [bad-function-definition]
    """A dot's tensor-memory accumulator."""
    return allocate_tensor_memory(DTYPE, [M, N], acc_layout(M, N, DTYPE))


@gluon.jit
def operand_tile(DTYPE: gl.constexpr, ROWS: gl.constexpr, COLS: gl.constexpr):
    """Tensor memory for a dot's operand A, packed as tcgen05 reads it."""
    layout: gl.constexpr = TensorMemoryLayout([ROWS, COLS], col_stride=1)  # pyrefly: ignore [bad-argument-type, bad-assignment]
    return allocate_tensor_memory(DTYPE, [ROWS, COLS], layout)


@gluon.jit
def acc_alloc(M: gl.constexpr, N: gl.constexpr, DTYPE: gl.constexpr = gl.float32):  # pyrefly: ignore [bad-function-definition]
    """A dot's tensor-memory accumulator and its barrier."""
    return acc_tile(M, N, DTYPE), mma_barrier()  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def mma_barrier():
    done = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    mbarrier.init(done.index(0), count=1)
    return done


@gl_builtin
def acc_put(tm, value, _semantic: Any = None):
    """``value`` into tensor memory ``tm``: a builtin, so the caller's semantic
    converts it (a constant is created in the register layout instead)."""
    layout = tm.get_reg_layout(_semantic=_semantic, _generator=_semantic.generator)
    tm.store(gl.convert_layout(value, layout, _semantic=_semantic), _semantic=_semantic)


@gluon.jit
def acc_get(tm, done=None, count=0, operands=(), FREE: gl.constexpr = False):  # pyrefly: ignore [bad-function-definition]
    """Tensor memory ``tm`` into registers; with ``done`` (an asynchronous
    MMA's barrier, its MMA number ``count`` next), once that MMA completes,
    the shared memory it reads (``operands``) live until then; ``FREE``: the
    barrier is then invalidated (a task dot's own, ``codegen_tmem_dot``)."""
    if done is not None:
        mma_wait(done, count, 1, operands)
        if FREE:
            mbarrier.invalidate(done.index(0))
    if (
        tm.dtype == gl.float32
        and tm.shape[0] == 128
        and tm.shape[1] == 128
        and gl.num_warps() == 4
    ):
        # A single tcgen05.ld.x128 needs 128 simultaneous destination
        # registers. Two independent accumulator reads can then fail PTXAS
        # allocation. PTXAS can allocate the two x64 reads separately.
        # An eight-warp partition already uses x64 with the direct load.
        # (Halves of a reinterpreted stack: Triton's allocator keeps an
        # allocation live through those views, not through ``slice``.)
        stack = reinterpret(tm, tm.dtype, [2, 128, 64], acc_layout(128, 64))  # pyrefly: ignore [bad-argument-count]
        left = stack.index(0)
        right = stack.index(1)
        halves = gl.join(
            left.load(left.get_reg_layout()), right.load(right.get_reg_layout())
        )
        # join interleaves the halves on its new last axis. Place that
        # axis before the columns to restore their original order.
        row = gl.reshape(gl.permute(halves, (0, 2, 1)), (128, 128))
        return gl.convert_layout(row, tm.get_reg_layout())
    return tm.load(tm.get_reg_layout())


@gluon.jit
def acc_free(done):
    mbarrier.invalidate(done.index(0))


@gluon.jit
def acc_read(tm, done, SYNCED: gl.constexpr):
    """The accumulator once this thread's MMAs into it complete (``SYNCED``: each
    was waited for)."""
    if not SYNCED:
        tcgen05_commit(done.index(0))
        mbarrier.wait(done.index(0), 0)
    mbarrier.invalidate(done.index(0))
    return acc_get(tm)


@gluon.jit
def acc_buffers(M: gl.constexpr, N: gl.constexpr, B: gl.constexpr):
    """An accumulator ring: ``B`` tensor-memory accumulators of ``[M, N]``."""
    return allocate_tensor_memory(gl.float32, [B, M, N], acc_layout(M, N))


# A ring several rings merged into when tensor memory ran short (``gluon_ring``'s
# ``_acc_plan``): a narrower accumulator is the first ``N`` columns of its tile,
# a wider one all ``TILES`` of the ring's (as many tiles of its counter).


@gluon.jit
def _acc_slot(buffers, tile, N: gl.constexpr, TILES: gl.constexpr):
    """Accumulator ``tile`` of a ring (``N`` and ``TILES``: a merged ring's)."""
    B: gl.constexpr = buffers.shape[0]
    M: gl.constexpr = buffers.shape[1]
    W: gl.constexpr = buffers.shape[2]
    if TILES > 1:
        gl.static_assert(TILES == B)
        slot = reinterpret(
            buffers, gl.float32, [1, M, B * W], acc_layout(M, B * W)
        ).index(0)  # pyrefly: ignore [bad-argument-count]
    elif N > 0:
        K: gl.constexpr = W // max(N, 1)  # pyrefly: ignore [bad-assignment]
        slot = reinterpret(
            buffers.index(tile % B), gl.float32, [K, M, N], acc_layout(M, N)
        ).index(0)  # pyrefly: ignore [bad-argument-count]
    else:
        slot = buffers.index(tile % B)
    return slot


@gluon.jit
def acc_claim(buffers, empty, tile, N: gl.constexpr = 0, TILES: gl.constexpr = 1):  # pyrefly: ignore [bad-function-definition]
    """MMA side: accumulator ``tile``, once its reader released it."""
    B: gl.constexpr = buffers.shape[0]
    for t in gl.static_range(TILES):
        mbarrier.wait(empty.index((tile + t) % B), (((tile + t) // B) & 1) ^ 1)
    return _acc_slot(buffers, tile, N, TILES)  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def acc_slot(buffers, tile, N: gl.constexpr = 0, TILES: gl.constexpr = 1):  # pyrefly: ignore [bad-function-definition]
    """MMA side: accumulator ``tile`` of a step group's later dot, which the
    group's first dot claimed (``acc_claim``: one free barrier for the
    group's accumulators)."""
    return _acc_slot(buffers, tile, N, TILES)  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def acc_commit(full, tile, TILES: gl.constexpr = 1):  # pyrefly: ignore [bad-function-definition]
    """MMA side: accumulator ``tile`` is ready once this thread's MMAs complete."""
    for t in gl.static_range(TILES):
        tcgen05_commit(full.index((tile + t) % full.shape[0]))


@gluon.jit
def acc_take(buffers, full, empty, tile, N: gl.constexpr = 0, TILES: gl.constexpr = 1):  # pyrefly: ignore [bad-function-definition]
    """Reader side: accumulator ``tile``, read into the body, then released."""
    B: gl.constexpr = buffers.shape[0]
    for t in gl.static_range(TILES):
        mbarrier.wait(full.index((tile + t) % B), ((tile + t) // B) & 1)
    acc = acc_get(_acc_slot(buffers, tile, N, TILES))  # pyrefly: ignore [bad-argument-count]
    for t in gl.static_range(TILES):
        mbarrier.arrive(empty.index((tile + t) % B))
    return acc


@gluon.jit
def acc_wait(full, tile, TILES: gl.constexpr = 1):  # pyrefly: ignore [bad-function-definition]
    """Reader side: a step group's accumulators of ``tile`` ready
    (``gluon_ring.RingLowering._step_groups``), or a dot's ``TILES`` tiles
    (a lane's step, ``_place_lane_reads``); each dot's ``acc_load`` reads
    the result, which orders the loads after it."""
    B: gl.constexpr = full.shape[0]
    for t in gl.static_range(TILES):
        mbarrier.wait(full.index((tile + t) % B), ((tile + t) // B) & 1)
    return tile


@gluon.jit
def acc_load(
    buffers,
    empty,
    tile,
    ready,
    N: gl.constexpr = 0,  # pyrefly: ignore [bad-function-definition]
    TILES: gl.constexpr = 1,  # pyrefly: ignore [bad-function-definition]
    lane_empty=None,
    lane_step=0,
    LANE: gl.constexpr = 0,  # pyrefly: ignore [bad-function-definition]
):
    """Reader side: a step group dot's accumulator ``tile``, once the group's
    are ``ready`` (``acc_wait``), read into the body, then released: the
    group's free barrier counts its dots' loads.  ``LANE``: the step's lane
    entry ``lane_step`` (``gluon_ring.ring_lane_read``), read before the
    accumulator, freed with it (a plain arrive)."""
    B: gl.constexpr = buffers.shape[0]
    acc = acc_get(_acc_slot(buffers, tile, N, TILES))  # pyrefly: ignore [bad-argument-count]
    for t in gl.static_range(TILES):
        mbarrier.arrive(empty.index((tile + t) % B))
    if LANE > 0:
        # (No proxy fence: the entry's reads are in registers before the
        # arrive, which the producer's TMA write of the entry waits for, as a
        # TMA pipeline's consumer release; a fence here costs GLM-5.3 B=8 128K
        # +0.5 us.)
        mbarrier.arrive(lane_empty.index(lane_step % LANE))  # pyrefly: ignore [missing-attribute, unsupported-operation]
    return acc


# A carried accumulator (``gluon_ring``'s ``_CARRIED``): the body writes each
# step's rewritten accumulator, the MMA side accumulates the step onto it, and
# the body reads it back once those MMAs complete; ``ready`` and ``done`` are a
# barrier each, ``count`` the steps so far on either side.


@gluon.jit
def carry_ready(ready):
    """Body side: the step's accumulator and every operand the body stores for
    its MMAs written (``acc_put``, ``carry_store``): ready for them."""
    mbarrier.arrive(ready.index(0))


@gluon.jit
def carry_claim(tm, ready, count):
    """MMA side: the accumulator once the body wrote step ``count``'s."""
    mbarrier.wait(ready.index(0), count & 1)
    return tm


@gluon.jit
def carry_take(tm, done, count):
    """Body side: the accumulator once the MMAs of the steps before ``count``
    complete (which frees the operands the body stores for the next step)."""
    mma_wait(done, count, 1)
    return acc_get(tm)


@gluon.jit
def tmem_dot(
    a,
    b,
    tm,
    fresh,
    done,
    count,
    S: gl.constexpr,
    SYNC: gl.constexpr,
    own=None,
    TAIL=None,
    TAIL_INDEX=0,
    KEEP: gl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
    LAST=None,
):
    """``tm += a @ b`` (``=`` while ``fresh``), arriving on ``done[count % S]``
    and on ``own`` (its restages' barrier beside a ring channel's); with
    ``SYNC`` it waits for the MMA.  A tail step (``TAIL_INDEX`` >= 0) reads A
    from that tile of tensor memory ``TAIL`` (``gluon_ring.tail_fill``).  A
    packed group's MMA (``gluon_ring._pack_loops``) frees its slot only as the
    group's last (``LAST`` at run time, else the one not ``KEEP``), whose
    commit covers the group's earlier MMAs; those (``KEEP``) arrive on ``own``
    alone.  Its operands, for the wait that frees them (``acc_get``)."""
    s = count % S
    if LAST is not None:
        gl.static_assert(TAIL is None and not SYNC)
        if own is None:
            tcgen05_mma(
                a,
                b,
                tm,
                use_acc=fresh == 0,
                mbarriers=[done.index(s)],
                mbarrier_preds=[LAST],
            )
        else:
            tcgen05_mma(
                a,
                b,
                tm,
                use_acc=fresh == 0,
                mbarriers=[done.index(s), own.index(0)],
                mbarrier_preds=[LAST, True],
            )
    elif KEEP:
        gl.static_assert(TAIL is None and not SYNC)
        if own is None:
            tcgen05_mma(a, b, tm, use_acc=fresh == 0)
        else:
            tcgen05_mma(a, b, tm, use_acc=fresh == 0, mbarriers=[own.index(0)])
    elif TAIL is not None:
        # (A tail's dot issues from the MMA partition: no restage barrier.)
        gl.static_assert(own is None)
        if TAIL_INDEX >= 0:
            tcgen05_mma(
                TAIL.index(TAIL_INDEX),
                b,
                tm,
                use_acc=fresh == 0,
                mbarriers=[done.index(s)],
            )
        else:
            tcgen05_mma(a, b, tm, use_acc=fresh == 0, mbarriers=[done.index(s)])
    elif own is None:
        tcgen05_mma(a, b, tm, use_acc=fresh == 0, mbarriers=[done.index(s)])
    else:
        tcgen05_mma(
            a, b, tm, use_acc=fresh == 0, mbarriers=[done.index(s), own.index(0)]
        )
    if SYNC:
        mma_wait(done, count + 1, S)
    return a, b


@gl_builtin
def mma_wait(done, count, S, operands=(), _semantic: Any = None):
    """The MMA before number ``count`` complete (operands it reads free: the
    shared memory ``operands`` live until here)."""
    last = _semantic.to_tensor(count).__sub__(1, _semantic=_semantic)
    S = tl.core._unwrap_if_constexpr(S)
    mbarrier.wait(
        done.index(last.__mod__(S, _semantic=_semantic), _semantic=_semantic),
        last.__floordiv__(S, _semantic=_semantic).__and__(1, _semantic=_semantic),
        pred=last.__ge__(0, _semantic=_semantic),
        deps=operands,
        _semantic=_semantic,
    )


@gluon.constexpr_function
def _half_rows_layout(wide: Any, shape: Any) -> gl.DistributedLinearLayout:
    """``wide``, a register layout of ``2 * shape[0]`` rows, for ``shape``: its
    top row bit's basis replicated, so a thread holds row r mod ``shape[0]``
    where ``wide`` has it hold row r."""
    top = [shape[0], 0]

    def drop(bases: Any) -> list[list[int]]:
        return [[0, 0] if list(b) == top else list(b) for b in bases]

    return gl.DistributedLinearLayout(
        drop(wide.reg_bases),
        drop(wide.lane_bases),
        drop(wide.warp_bases),
        [list(b) for b in wide.block_bases],
        list(shape),
    )


@gluon.jit
def _scale_put(x, COPY: gl.constexpr, sc):
    """A dot's block scales into tensor memory ``sc``: by tcgen05.cp (``COPY``,
    ``copied_scale``), else through registers."""
    if COPY:
        tcgen05_copy(x, sc)
    elif sc.shape[0] < 16:
        # No 32x32b register layout below 16 rows (an 8-column tile's scales):
        # store them twice over through a 16-row view; the MMA reads the first.
        # The rows load in that view's register layout with its top row bit
        # replicated, so doubling them moves no data between threads.
        ROWS: gl.constexpr = 2 * x.shape[0]  # pyrefly: ignore [bad-assignment]
        wide = reinterpret(sc, sc.dtype, [ROWS, sc.shape[1]], sc.layout)  # pyrefly: ignore [bad-argument-count]
        WIDE: gl.constexpr = wide.get_reg_layout()  # pyrefly: ignore [missing-attribute]
        HALF: gl.constexpr = _half_rows_layout(WIDE, x.shape)  # pyrefly: ignore [bad-assignment]
        if _shared(x.type):
            v = x.load(HALF)  # pyrefly: ignore [missing-attribute]
        else:
            v = gl.convert_layout(x, HALF)
        v = gl.reshape(gl.permute(gl.join(v, v), [2, 0, 1]), [ROWS, x.shape[1]])
        wide.store(gl.convert_layout(v, WIDE))  # pyrefly: ignore [missing-attribute]
        if _shared(x.type):
            fence_async_shared()  # the read ahead of the slot's next TMA write
    elif _shared(x.type):
        sc.store(x.load(sc.get_reg_layout()))  # pyrefly: ignore [missing-attribute]
        fence_async_shared()  # the read ahead of the slot's next TMA write
    else:
        sc.store(gl.convert_layout(x, sc.get_reg_layout()))  # pyrefly: ignore [missing-attribute]


@gluon.jit
def _scales(dtype: gl.constexpr, shape: gl.constexpr):
    """Tensor memory for block scales of ``shape`` (at least 32 rows: Triton gives a
    16-row buffer half the lanes, which may sit at lane 64, where MMAs read none)."""
    ROWS: gl.constexpr = 32 if shape[0] < 32 else shape[0]  # noqa: FURB136  # pyrefly: ignore [bad-assignment]
    SHAPE: gl.constexpr = [ROWS, shape[1]]  # pyrefly: ignore [bad-assignment]
    sc = allocate_tensor_memory(dtype, SHAPE, TensorMemoryScalesLayout())
    if shape[0] != ROWS:
        sc = reinterpret(sc, dtype, shape, TensorMemoryScalesLayout())  # pyrefly: ignore [bad-argument-count]
    return sc


@gluon.jit
def slot_scales(
    dtype: gl.constexpr, ROWS: gl.constexpr, COLS: gl.constexpr, S: gl.constexpr
):
    """A tensor-memory buffer of ``[ROWS, COLS]`` block scales per slot of a ring
    channel (``S``), which the channel's scaled dots share by channel step
    (``tmem_dot_scaled``); the ring allocates them with the accumulator rings, so
    they last the whole kernel (an allocation a dot made would end at its MMA's
    issue, the allocator's last read)."""
    slots = (allocate_tensor_memory(dtype, [ROWS, COLS], TensorMemoryScalesLayout()),)
    for _ in gl.static_range(1, S):
        slots = slots + (  # noqa: RUF005 (a JIT tuple grows by concatenation)
            allocate_tensor_memory(dtype, [ROWS, COLS], TensorMemoryScalesLayout()),
        )
    return slots


@gluon.jit
def _slot_scale(slots, shape: gl.constexpr, index):
    """Buffer ``index`` of ``slot_scales``, as scales of ``shape`` (of the same
    storage, ``scale_storage``)."""
    sc = slots[0]
    for i in gl.static_range(1, len(slots)):
        if index == i:
            sc = slots[i]
    if shape[0] != sc.shape[0] or shape[1] != sc.shape[1]:
        sc = reinterpret(sc, sc.dtype, shape, TensorMemoryScalesLayout())  # pyrefly: ignore [bad-argument-count]
    return sc


@gluon.constexpr_function
def _mma_reads_padded(fmt: Any, other: Any) -> bool:
    """Whether tcgen05 reads an operand of format ``fmt`` beside one of format
    ``other`` padded: E2M1 beside a non-E2M1 operand (kind::f8f6f4).  A
    constexpr function, so that ``_restaged`` may read it at trace time; the
    compiler calls it as plain Python (``padded_fp4_operand``)."""
    return fmt == "e2m1" and other != "e2m1"


@gluon.constexpr_function
def _restaged(layout: Any, fmt: Any, other: Any, b: Any) -> bool:
    """Whether tcgen05 cannot read an fp4 operand's slot (``layout``) as is:
    it reads fp4 K-major, padded beside an 8-bit operand
    (``_mma_reads_padded``)."""
    return (
        fmt == "e2m1"
        and isinstance(layout, gl.NVMMASharedLayout)
        and (
            layout.transposed != b or layout.fp4_padded != _mma_reads_padded(fmt, other)
        )
    )


@gluon.jit
def _fp4_operand(x, FORMAT: gl.constexpr, OTHER: gl.constexpr, B: gl.constexpr):
    """An fp4 operand's slot, restaged if tcgen05 cannot read it (as Triton's)."""
    if _restaged(x.type.layout, FORMAT, OTHER, B):
        x = stage(
            x.load(vector_layout(x.shape, x.dtype, gl.num_warps())), B, None, _mma_reads_padded(FORMAT, OTHER)  # pyrefly: ignore [bad-argument-count]
        )  # fmt: skip
    return x


@gluon.jit
def tmem_dot_scaled(
    a,
    a_scale,
    a_format: gl.constexpr,
    b,
    b_scale,
    b_format: gl.constexpr,
    tm,
    fresh,
    done,
    count,
    S: gl.constexpr,
    A_COPY: gl.constexpr,
    B_COPY: gl.constexpr,
    SYNC: gl.constexpr,
    a_slots=None,
    b_slots=None,
    stamp=None,
):
    """``tm += (a * a_scale) @ (b * b_scale)`` (``=`` while ``fresh``).  A ring
    channel's dot (``done`` / ``count`` / ``S`` the channel's) puts each step's
    block scales in its step's slot of the channel's ``a_slots`` / ``b_slots``
    (``slot_scales``) and waits for no MMA: the slot fills again only once the
    MMA that read it completed (its release freed the slot), which completes
    every MMA before it.  So no scale is rewritten under a reading MMA, from
    registers or by tcgen05.cp (PTX orders a cp after an MMA only from ISA 9.5).
    Otherwise (no slots: ``None``) the dot allocates its scales and waits for its
    MMA right away; so does a restaged operand (one buffer: the next call's
    restage), as ``SYNC``.  A ``stamp`` (a timeline word, its mask and the
    step's full clock, ``megakernel_timeline_steps``) takes ``stamp_dot`` with
    the clocks as the A and B scales were put."""
    A_RESTAGED: gl.constexpr = _restaged(a.type.layout, a_format, b_format, False)  # pyrefly: ignore [bad-assignment]
    WAIT: gl.constexpr = (
        # pyrefly: ignore [bad-assignment]
        SYNC or A_RESTAGED or _restaged(b.type.layout, b_format, a_format, True)
    )
    RING: gl.constexpr = a_slots is not None  # pyrefly: ignore [bad-assignment]
    a = _fp4_operand(a, a_format, b_format, False)  # pyrefly: ignore [bad-argument-count, bad-argument-type]
    b = _fp4_operand(b, b_format, a_format, True)  # pyrefly: ignore [bad-argument-count, bad-argument-type]
    s = count % S
    if RING:
        gl.static_assert(len(a_slots) == S and len(b_slots) == S)  # pyrefly: ignore [bad-argument-type]
        a_sc = _slot_scale(a_slots, a_scale.shape, s)  # pyrefly: ignore [bad-argument-count, bad-argument-type]
        b_sc = _slot_scale(b_slots, b_scale.shape, s)  # pyrefly: ignore [bad-argument-count, bad-argument-type]
    else:
        a_sc = _scales(a_scale.dtype, a_scale.shape)  # pyrefly: ignore [bad-argument-count]
        b_sc = _scales(b_scale.dtype, b_scale.shape)  # pyrefly: ignore [bad-argument-count]
    _scale_put(a_scale, A_COPY, a_sc)  # pyrefly: ignore [bad-argument-count]
    if stamp is not None:
        a_put = _now()
    _scale_put(b_scale, B_COPY, b_sc)  # pyrefly: ignore [bad-argument-count]
    if stamp is not None:
        b_put = _now()
    tcgen05_mma_scaled(
        a,
        b,
        tm,
        a_sc,
        b_sc,
        a_format,
        b_format,
        use_acc=fresh == 0,
        mbarriers=[done.index(s)],
    )
    if stamp is not None:
        stamp_dot(stamp[0], stamp[1], stamp[2], a_put, b_put)  # pyrefly: ignore [bad-argument-count, unbound-name]
    if WAIT or not RING:
        mbarrier.wait(done.index(s), (count // S) & 1)


@gluon.jit
def _now():
    return gl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], gl.int64, False, 1
    )


@gluon.jit
def _back(issued, clock):
    """``clock`` 8 ns units before ``issued`` (at most 1022; 1023: none)."""
    if clock is None:
        back = 1023
    else:
        back = gl.minimum((issued - clock) >> 3, 1022)
    return back


# Timeline step words (``megakernel_timeline_steps``) take one write a step and
# partition: a write in flight holds up the partition's next proxy fence or
# releasing arrive.  A word is the clock's low 33 bits, then 30 bits of earlier
# clocks of the step (``helion.runtime.timeline`` reads them back).  The low
# bits wrap every 2**33 ns, so a word is overwritten, not maxed: the last
# launch's write stays (a max would keep a pre-wrap word for up to 8.6 s).  It
# is a plain store: an atomic issued behind in-flight tcgen05 MMAs waits for
# them (~0.3 us a stamped step), which a store does not.


@gluon.jit
def stamp_dot(word, mask, full, a_put=None, b_put=None):
    """A dot's word: the clock as it issued, then 10 bits each for when its
    step's full wait ended and its block scales A and B were put (``_back``)."""
    issued = _now()
    value = (issued & 0x1FFFFFFFF) << 30  # pyrefly: ignore [unsupported-operation]
    value |= _back(issued, full) << 20  # pyrefly: ignore [bad-argument-count]
    value |= _back(issued, a_put) << 10  # pyrefly: ignore [bad-argument-count]
    value |= _back(issued, b_put)  # pyrefly: ignore [bad-argument-count]
    gl.store(word, value, mask=mask)
    return value


@gluon.jit
def stamp_put(word, mask, ready):
    """A producer's word: the clock as its put returned (the slot free, the
    loads issued), then the ns since it reached the step (``ready``)."""
    issued = _now()
    value = (
        (issued & 0x1FFFFFFFF)  # pyrefly: ignore [unsupported-operation]
        << 30
        | gl.minimum(issued - ready, 0x3FFFFFFF)
    )
    gl.store(word, value, mask=mask)
    return value


# ---- the compiler side ---------------------------------------------------------

aten = torch.ops.aten
# The dot targets' (``matmul_operand_positions``) block scales and accumulators.
_SCALES: dict[object, tuple[int, ...]] = {dot_scaled: (1, 4)}
_FORMATS = (2, 5)  # ``dot_scaled``'s operand formats
_ACCUMULATOR: dict[object, int] = {
    dot: 2,
    dot_scaled: 6,
    aten.addmm.default: 0,
    aten.baddbmm.default: 0,
}
_TRANSPOSES = (aten.permute.default, aten.t.default, aten.transpose.int)
_RESHAPES = (aten.view.default, aten.reshape.default, aten._unsafe_view.default)
# Value copies: a memory view keeps reading the same memory.
_COPIES = (_new_var, aten.clone.default, aten.alias.default)
_SHAPE_QUERIES = (aten.sym_size.int, aten.sym_stride.int)
_CONVERTS = (torch.ops.prims.convert_element_type.default, aten._to_copy.default)


@dataclasses.dataclass(frozen=True)
class SharedValue:
    """A Gluon shared-memory descriptor in the body, or a memory view of one:
    a tensor-memory dot's operand, read by nothing else."""

    expr: ast.AST


@dataclasses.dataclass(frozen=True)
class WaitRecord:
    """A wait for an asynchronous result, as its emitter states it, on the
    waiting call (``ExtendedAST._plan``): ``gluon_pipeline.sink_waits`` moves
    its statement down its block to the first statement that reads the
    statement's result or the call's arguments, might write ``copied`` (a
    copy's source: kernel arguments), or (``blocking``: it frees what they wait
    for) might wait.  The step of argument ``counter`` (the next statement)
    moves with it.  ``back_edge``: the MMA side's wait for the body's step,
    which the next step's independent MMAs pass across the loop's back edge
    instead (``gluon_ring._rotate_loop``)."""

    blocking: bool = False
    counter: int | None = None
    copied: frozenset[int] | None = None
    back_edge: bool = False


@dataclasses.dataclass(frozen=True)
class Stamp:
    """A timeline stamp's statement (``ExtendedAST._plan``): it stamps the
    statement right after it (``before``) or right before it.  No stamp stops
    a wait, and a wait moves with the stamps after it
    (``gluon_pipeline.sink_waits``); a rotated loop's statements move with
    their stamps (``gluon_ring._rotate_loop``): a profiled kernel runs the
    served order."""

    before: bool


@dataclasses.dataclass(frozen=True)
class RingOp:
    """A ring statement, as its emitter states it (``ExtendedAST._plan``), so
    the ring's passes find it by what it does, not by its helper's name: its
    ``role``; an MMA's (``mma``, ``mma_scaled``) or its accumulator ring's
    statement's (``claim``, ``commit``, ``take``, ``tile``: the counter's
    step) ``dot`` node (names repeat across a kernel's graphs); a slot
    statement's (``acquire``, ``skip``, a shared slot's step ``capture`` and
    ``free``) ring ``step`` (None: no producer puts the slot) and producer
    ``group``.  The dots one step issues share one claim and one commit
    (``gluon_ring.RingLowering._step_groups``)."""

    role: str
    dot: torch.fx.Node | None = None
    step: int | None = None
    group: int | None = None


def waiting(call: str, record: WaitRecord | None) -> ast.AST:
    """Call ``call``, a wait ``record`` states (``WaitRecord``)."""
    node = expr_from_string(call)
    node._plan = record  # pyrefly: ignore [missing-attribute]
    return node


def wait_record(node: ast.AST) -> WaitRecord | None:
    """The wait a call's emitter recorded on it (``WaitRecord``)."""
    plan = getattr(node, "_plan", None)
    return plan if isinstance(plan, WaitRecord) else None


@dataclasses.dataclass(frozen=True)
class TensorMemoryValue:
    """A tcgen05 dot's result left in its tensor memory ``tm`` for the dot that
    accumulates onto it (``chained``), read by nothing else; ``held``: the ring
    counts ``tm`` live through the root (a task's asynchronous chain)."""

    tm: str
    held: bool = False


def is_dot(node: torch.fx.Node) -> bool:
    return node.op == "call_function" and node.target in matmul_operand_positions()


def operands(target: object) -> tuple[int, ...]:
    """A dot's A and B, then its block scales: what a shared-memory value may feed."""
    return (*matmul_operand_positions()[target], *_SCALES.get(target, ()))


def is_scale(dot_node: torch.fx.Node, position: int) -> bool:
    return position in _SCALES.get(dot_node.target, ())


def scale_tiles(dot_node: torch.fx.Node) -> list[tuple[torch.dtype, int, int]]:
    """A dot's block scales' tensor-memory buffers, (dtype, rows, 32-bit columns'
    bytes) each: at least 32 rows (``_scales``)."""
    tiles = []
    for position in _SCALES.get(dot_node.target, ()):
        val = cast("torch.fx.Node", dot_node.args[position]).meta["val"]
        rows, cols = concrete_extents(val.shape)[-2:]
        tiles.append((val.dtype, max(rows, 32), cols))
    return tiles


def scale_storage(rows: int, cols: int) -> int:
    """Triton's logical storage size of a ``[rows, cols]`` buffer of 8-bit block
    scales (``TensorMemoryScalesLayout``): what a reinterpret of it must keep."""
    return max(rows, 64) * max(cols, 4)


def scale_columns(rows: int, cols: int) -> int:
    """Tensor-memory columns Triton allocates a ``[rows, cols]`` buffer of 8-bit
    block scales (at least 32 rows): every lane, ``scale_storage`` / 128 columns,
    at least 4."""
    return max(4, scale_storage(rows, cols) // 128)


def _scale_tmem(dot_node: torch.fx.Node) -> list[tuple[int, int]]:
    """The tensor memory ``tmem_dot_scaled`` takes for a dot's block scales it
    allocates itself, as (rows, 32-bit columns): a buffer per scale."""
    return [(128, scale_columns(rows, cols)) for _, rows, cols in scale_tiles(dot_node)]


def copied_scale(dot_node: torch.fx.Node, position: int) -> bool:
    """Whether a shared-memory operand is a scale tcgen05.cp copies: 128 rows or
    more viewed (reshape / permute) from their packed blocks, the order tcgen05.cp
    reads (Triton's tmem_copy pattern); a block as loaded goes through registers."""
    arg = cast("torch.fx.Node", dot_node.args[position])
    return (
        is_scale(dot_node, position)
        and concrete_extents(arg.meta["val"].shape)[0] >= 128
        and arg.target in (*_TRANSPOSES, *_RESHAPES)
    )


def _tuple(items: Iterable[object]) -> str:
    return f"({''.join(f'{item}, ' for item in items)})"


def reshape(value: ast.AST, dims: Iterable[str]) -> ast.AST:
    return expr_from_string(f"{ALIAS}.view_reshape({{x}}, {_tuple(dims)})", x=value)


def permute(value: ast.AST, order: Iterable[int]) -> ast.AST:
    return expr_from_string(f"{ALIAS}.view_permute({{x}}, {_tuple(order)})", x=value)


def _permutation(node: torch.fx.Node) -> list[int]:
    rank = len(node.meta["val"].shape)
    if node.target is aten.t.default:
        return [1, 0]
    if node.target is aten.transpose.int:
        order = list(range(rank))
        i, j = (d % rank for d in cast("tuple[int, int]", node.args[1:3]))
        order[i], order[j] = order[j], order[i]
        return order
    return [d % rank for d in cast("list[int]", node.args[1])]


def _is_identity(node: torch.fx.Node) -> bool:
    return node.target in _COPIES or (
        node.target in _CONVERTS
        and node.meta["val"].dtype
        == cast("torch.fx.Node", node.args[0]).meta["val"].dtype
    )


def _is_view(node: torch.fx.Node) -> bool:
    return node.op == "call_function" and (
        node.target in _TRANSPOSES
        or node.target in _RESHAPES
        or node.target is aten.view.dtype
        or _is_identity(node)
    )


def view_source(value: object) -> object:
    """The value ``value`` is a memory view of (``_is_view``, any depth): itself
    if it views nothing."""
    while isinstance(value, torch.fx.Node) and _is_view(value):
        value = value.args[0]
    return value


def padded_fp4_operand(dot_node: torch.fx.Node, position: int) -> bool:
    """Whether operand ``position`` of ``dot_node`` is one its MMA reads only
    padded (``_mma_reads_padded``: E2M1 beside a non-E2M1 operand of a
    ``dot_scaled``; a ring lands it so, ``gluon_ring.SlotLayout.FP4_PADDED``)."""
    if dot_node.target is not dot_scaled:
        return False
    a, b = matmul_operand_positions()[dot_scaled]
    fmt, other = (dot_node.args[i] for i in _FORMATS)
    if position == b:
        fmt, other = other, fmt
    return position in (a, b) and _mma_reads_padded(fmt, other)


# The byte alignment a padded E2M1 TMA map (16U4_ALIGN16B) needs of its base
# and its strides.
FP4_PADDED_ALIGNMENT = 32


def padded_fp4_load(node: torch.fx.Node) -> bool:
    """Whether a Gluon ring may land load ``node`` padded: bytes (packed E2M1
    pairs) that only dots read, each as an operand its MMA reads only padded
    (``padded_fp4_operand``).  ``device_ir`` keys the inputs of such loads on
    a ``FP4_PADDED_ALIGNMENT`` base for the ring's check
    (``RingLowering._fp4_padded``)."""
    uses = dot_operands(node)
    return (
        bool(uses)
        and cast("torch.Tensor", node.meta["val"]).element_size() == 1
        and all(starmap(padded_fp4_operand, uses))
    )


def computed_operand(node: torch.fx.Node, value: ast.AST) -> ast.AST:
    """``value``, the registers of dot operand ``node``, in the operand's FX
    dtype (``dot_operand``) when an element-wise op computed it (through
    views): such a result may hold a 16-bit value in fp32, the consumer
    casting it.  Any other value (a load, a conversion) holds its dtype and is
    staged as it is."""
    from ..inductor_lowering import PointwiseLowering

    source = node
    while (
        source.target in (*_TRANSPOSES, *_RESHAPES, aten.expand.default, subscript)
        or source.target in _COPIES
    ):
        source = cast("torch.fx.Node", source.args[0])
    if (
        not isinstance(source.meta.get("lowering"), PointwiseLowering)
        or source.target in _CONVERTS
    ):
        return value
    return dot_operand(value, cast("torch.Tensor", node.meta["val"]).dtype)


def dot_operands(node: torch.fx.Node) -> list[tuple[torch.fx.Node, int]] | None:
    """The dots and operand positions a value feeds through memory views: all of
    its uses, [] if it feeds no dot, None if it feeds one and something else."""
    uses: list[tuple[torch.fx.Node, int]] = []
    other = False
    for user in node.users:
        positions = [i for i, arg in enumerate(user.args) if arg is node]
        if is_dot(user) and positions[:1] and positions[0] in operands(user.target):
            other |= len(positions) != 1
            uses.append((user, positions[0]))
        elif _is_view(user) and user.args[0] is node:
            if (more := dot_operands(user)) is None:
                return None
            other |= not more
            uses += more
        else:
            other = True
    return None if uses and other else uses


def cat_part(node: torch.fx.Node) -> tuple[torch.fx.Node, int, int] | None:
    """Load ``node``'s place in a cat of loads: (the ``torch.cat``, its index
    there, the count) where the cat's only use of it is as one of a power of
    two (at least two) loads of one tensor, each of one shape, nothing else
    reading any, concatenated along their first dimension; else None."""
    if node.target is not memory_ops.load or len(node.users) != 1:
        return None
    (cat,) = node.users
    if cat.target is not aten.cat.default or cat.kwargs:
        return None
    parts = cat.args[0]
    dim = cat.args[1] if len(cat.args) > 1 else 0
    if (
        not isinstance(parts, (list, tuple))
        or len(parts) < 2
        or len(parts).bit_count() != 1
    ):
        return None
    value = cast("torch.Tensor", node.meta["val"])
    if (
        not isinstance(dim, int)
        or value.ndim == 0
        or dim % value.ndim != 0
        or len(set(parts)) != len(parts)
    ):
        return None
    for part in parts:
        if (
            not isinstance(part, torch.fx.Node)
            or part.target is not memory_ops.load
            or part.args[0] is not node.args[0]
            or len(part.users) != 1
            or tuple(cast("torch.Tensor", part.meta["val"]).shape) != value.shape
        ):
            return None
    return cat, list(parts).index(node), len(parts)


def stack_of(node: torch.fx.Node) -> tuple[torch.fx.Node, int, int] | None:
    """Load ``node``'s place in a stacked operand: (the ``torch.cat``, its
    index there, the count) where it is one of two, four or eight 2-D loads of
    a cat of loads (``cat_part``) and the cat feeds dots alone
    (``dot_operands``); else None.  The ring puts such loads in one slot at
    consecutive boxes and the dots read them as one operand (``gluon_ring``'s
    stacked view)."""
    part = cat_part(node)
    if (
        part is None
        or part[2] > 8
        or cast("torch.Tensor", node.meta["val"]).ndim != 2
        or not dot_operands(part[0])
    ):
        return None
    return part


def reaches(node: torch.fx.Node) -> set[torch.fx.Node]:
    """The nodes ``node``'s value reaches, not through memory (a load's index or a
    stored value is no use of it)."""
    seen, todo = set(), [node]
    while todo:
        for user in todo.pop().users:
            if user not in seen and user.target not in (
                memory_ops.load,
                memory_ops.store,
            ):
                seen.add(user)
                todo.append(user)
    return seen


def dot_input(
    device_function: DeviceFunction, node: torch.fx.Node
) -> tuple[bool | None] | None:
    """How load ``node`` feeds its graph's dots (``gluon_pipeline.software_pipeline``
    reads it off the load's code): None if it feeds none (a load's index or a
    stored value is no feed); ``(TRANSPOSED,)`` if every use is an operand an MMA
    reads in place (``stage``'s orientation), directly or through one 2-D
    transpose; ``(False,)`` (the memory as is) if MMAs read it in place in both
    orders, which tcgen05 reads but of a ``_k_major`` dtype; else ``(None,)``."""
    if not any(map(is_dot, reaches(node))):
        return None
    orientations = {
        _read_in_place(device_function, node, *use) for use in dot_operands(node) or ()
    }
    if orientations == {False, True}:
        value = cast("torch.Tensor", node.meta["val"])
        return (None if _k_major(_tl_type(value, [1]).element_ty) else False,)
    return (orientations.pop(),) if len(orientations) == 1 else (None,)


# The op modules an index computation may not pass through (effects;
# ``loaded_index`` refuses control flow's results itself).
_INDEX_BARRIERS = frozenset(
    ["atomic_ops", "distributed_ops", "barrier", "pdl_ops", "inline_asm_ops",
     "inline_triton_ops", "random_ops", "debug_ops"]
)  # fmt: skip


def loaded_index(
    device_function: DeviceFunction, node: torch.fx.Node
) -> dict[torch.fx.Node, int] | None:
    """The loads whose values load ``node``'s indices and mask read (its index
    loads: a top-k row, an expert route), each by its depth (1: read by
    ``node``'s indices; 2: by an index load's; ...), through pure ops and the
    inputs a loop captures from its parent; {} if they read none, None if
    they read a value through anything else (a loop-carried or branch result,
    a store, an atomic, a collective).  A ring producer replays a
    loaded-index load's index loads at any depth (``gluon_ring``)."""
    loads: dict[torch.fx.Node, int] = {}
    todo = [(arg, 1) for arg in _address_nodes(node)]
    seen: set[tuple[torch.fx.Node, int]] = set()
    while todo:
        value, depth = todo.pop()
        if (value, depth) in seen:
            continue
        seen.add((value, depth))
        target = value.target
        if target is memory_ops.load:
            loads[value] = max(loads.get(value, 0), depth)
            todo += [(arg, depth + 1) for arg in _address_nodes(value)]
        elif value.op == "placeholder":
            outer = _captured(device_function, value)
            if outer is False:
                return None
            if isinstance(outer, torch.fx.Node):
                todo.append((outer, depth))
        elif value.op != "call_function" or (
            getattr(target, "__module__", "").rsplit(".", 1)[-1] in _INDEX_BARRIERS
            or target in (memory_ops.store, _phi, _if, _while_loop)
            or is_for_loop_target(target)
            or (
                target is operator.getitem
                and isinstance(source := value.args[0], torch.fx.Node)
                and (
                    source.target in (_if, _while_loop)
                    or is_for_loop_target(source.target)
                )
            )
        ):
            return None
        else:
            todo += [(arg, depth) for arg in value.all_input_nodes]
    return loads


def _address_nodes(load: torch.fx.Node) -> list[torch.fx.Node]:
    """The nodes a load's indices and mask name (not its tensor)."""
    nodes: list[torch.fx.Node] = []
    torch.fx.map_arg(list(load.args[1:3]), nodes.append)
    return nodes


def _captured(
    device_function: DeviceFunction, placeholder: torch.fx.Node
) -> torch.fx.Node | bool:
    """A loop body's input as its parent passes it (True: a constant); False
    for a carried one or one of a graph without a parent."""
    info = device_function.graph_info(placeholder.graph)
    entry = control_flow_parent_entries(device_function.graph_infos()).get(
        info.graph_id
    )
    if entry is None or not isinstance(info, ForLoopGraphInfo):
        return False
    loop, slot = entry
    inputs = cast("list[object]", loop.args[slot])
    index = placeholder.graph.find_nodes(op="placeholder").index(placeholder)
    if index >= len(inputs) or any(
        carry.placeholder is placeholder
        for carry in loop_carries(loop, placeholder.graph)
    ):
        return False
    outer = inputs[index]
    return outer if isinstance(outer, torch.fx.Node) else True


def _read_in_place(
    device_function: DeviceFunction,
    node: torch.fx.Node,
    dot_node: torch.fx.Node,
    position: int,
) -> bool | None:
    """``stage``'s TRANSPOSED for a dot reading ``node`` (operand ``position``)
    from its slot as is, or through one 2-D transpose (Triton's memdesc_trans);
    None if it cannot (a scale, a padded K, a decomposed ``dot_scaled``, another
    view)."""
    arg = cast("torch.fx.Node", dot_node.args[position])
    flip = (
        arg is not node
        and arg.target is aten.permute.default
        and (arg.args[0] is node and _permutation(arg) == [1, 0])
    )
    if (
        is_scale(dot_node, position)
        or padded_k(dot_node)
        or (arg is not node and not flip)
        or (
            dot_node.target is dot_scaled
            and not tmem_dot_supported(device_function, dot_node)
        )
    ):
        return None
    lhs = position == matmul_operand_positions()[dot_node.target][0]
    return _transposed(lhs, [1, 0] if flip else [0, 1])


def _transposed(lhs: bool, view: list[int]) -> bool:
    """``stage``'s TRANSPOSED for an operand whose dims are its source's ``view``
    (``view[d]``: the source dim of dim ``d``): the source's contiguous dim is not K."""
    rank = len(view)
    return view.index(rank - 1) != (rank - 1 if lhs else rank - 2)


def read_in_place(statement: ast.stmt) -> ast.Call | None:
    """The load ``statement`` assigns that a tcgen05 MMA reads in place, else
    None: a TMA copy for MMAs (``DESCRIPTOR_LOADS`` with ``TRANSPOSED``,
    ``plan_load``), or a load ``dot_input`` gave ``stage``'s layout, plain or
    broadcast, whose software-pipelined slot the MMA reads
    (``gluon_pipeline._pipelined``).  Nothing else orders that memory's next
    write after the MMA, which therefore completes synchronously
    (``gluon_pipeline._synchronous``)."""
    if not isinstance(statement, ast.Assign):
        return None
    value = statement.value
    if _is_tl_call(value, DESCRIPTOR_LOADS):
        return value if any(k.arg == "TRANSPOSED" for k in value.keywords) else None
    if _is_tl_call(value, frozenset(["broadcast_to"])):
        value = value.args[0]
    plan = getattr(value, "_plan", None)
    if _is_tl_call(value, frozenset(["load"])) and plan and plan[0] is not None:
        return value
    return None


def plan_load(
    device_function: DeviceFunction, node: torch.fx.Node, value: ast.AST
) -> None:
    """Put ``dot_input`` on the load calls of ``value`` (a load's code); a TMA copy
    MMAs read in place (``value`` itself: ``DESCRIPTOR_LOADS``) copies for them
    (``_copied``)."""
    plan = dot_input(device_function, node)
    for call in ast.walk(value):
        if _is_load(call) and isinstance(call, ExtendedAST):
            call._plan = plan
        if isinstance(call, ast.IfExp) and any(
            _is_tl_call(part, frozenset(["load_tensor_descriptor"]))
            for part in ast.walk(call)
        ):
            # A descriptor result has a concrete layout; its pointer fallback
            # and out-of-bounds zero can instead have an AutoLayout. A dynamic
            # Triton ternary requires the branch types to be identical.
            for field in ("body", "orelse"):
                branch = getattr(call, field)
                if not isinstance(branch, ast.IfExp):
                    setattr(
                        call,
                        field,
                        expr_from_string(
                            f"{ALIAS}.load_branch({{value}})", value=branch
                        ),
                    )
    if _is_tl_call(value, DESCRIPTOR_LOADS) and plan and plan[0] is not None:
        value.keywords.append(ast.keyword("TRANSPOSED", ast.Constant(plan[0])))


def _tl_type(value: torch.Tensor, shape: list[int]) -> tl.block_type:
    dtype = (
        tl.uint8
        if value.dtype == torch.float4_e2m1fn_x2
        else cast("tl.dtype", torch_dtype_to_tl(value.dtype))
    )
    return tl.block_type(dtype, shape)


def _accumulator(node: torch.fx.Node) -> object:
    position = _ACCUMULATOR.get(node.target, len(node.args))
    return node.args[position] if position < len(node.args) else None


def _zero_fill(value: object) -> bool:
    """Whether ``value`` is a zero fill (through copies)."""
    while isinstance(value, torch.fx.Node) and value.target is _new_var:
        value = value.args[0]
    return (
        isinstance(value, torch.fx.Node)
        and value.target is full
        and cast("float", value.args[1]) == 0
    )


def _carried(node: torch.fx.Node) -> torch.fx.Node | None:
    """The loop-carried accumulator a dot reads (through its phi copies)."""
    accumulator = _accumulator(node)
    while (
        isinstance(accumulator, torch.fx.Node)
        and accumulator.target is _new_var
        and len(accumulator.users) == 1
    ):
        accumulator = accumulator.args[0]
    if isinstance(accumulator, torch.fx.Node) and accumulator.op == "placeholder":
        return accumulator
    return None


def padded_k(node: torch.fx.Node) -> int | None:
    """The K a dot's Triton lowering zero-pads its operands to
    (``emit_tl_dot_with_padding``: doubling up to ``min_dot_size``), else None."""
    if node.target is dot_scaled:
        return None
    a, b = (
        cast("torch.fx.Node", node.args[i]).meta["val"]
        for i in matmul_operand_positions()[node.target]
    )
    k = concrete_extents(a.shape)[-1]
    min_k = min_dot_size(CompileEnvironment.current().device, a.dtype, b.dtype)[2]
    return min_k if k < min_k else None


def tmem_dot_supported(device_function: DeviceFunction, node: torch.fx.Node) -> bool:
    """Whether Triton lowers this dot to a tcgen05 MMA, in a form
    ``codegen_tmem_dot`` emits (one dtype, fp32 or no accumulator, no ``addmm``
    scaling, rank 2 once a unit batch squeezes)."""
    a, b = (
        cast("torch.fx.Node", node.args[i]).meta["val"]
        for i in matmul_operand_positions()[node.target]
    )
    acc = _accumulator(node)
    scaled = node.target is dot_scaled
    if (
        node.kwargs.get("alpha", 1) != 1
        or node.kwargs.get("beta", 1) != 1
        or (a.dtype != b.dtype and not scaled)
        or (acc is not None and not isinstance(acc, torch.fx.Node))
        or (
            isinstance(acc, torch.fx.Node)
            and {acc.meta["val"].dtype, node.meta["val"].dtype} != {torch.float32}
        )
    ):
        return False
    shapes = [concrete_extents(t.shape) for t in (a, b)]
    if len(shapes[0]) == 3:
        if shapes[0][0] != 1 or shapes[1][0] != 1:
            return False
        shapes = [shape[1:] for shape in shapes]
    if k := padded_k(node):
        shapes = [[shapes[0][0], k], [k, shapes[1][1]]]
    # The translator's rule (Triton's; Gluon has none); a block-scaled dot also
    # needs fp8 / fp4 operands.
    a_ty, b_ty = _tl_type(a, shapes[0]), _tl_type(b, shapes[1])
    warps = device_function.config.num_warps
    if scaled:
        # Triton's translator asks N >= 16; tcgen05's block-scaled MMA takes
        # M = 128 with N a multiple of 8 (an 8-token decode tile).
        n = shapes[1][1]
        return (
            all(isinstance(node.args[i], torch.fx.Node) for i in _SCALES[dot_scaled])
            and {node.args[i] for i in _FORMATS} <= {"e2m1", "e4m3", "e5m2"}
            and (
                bool(blackwell_helpers.tl_dot_scaled_mmav5_supported(a_ty, b_ty, warps))
                or (
                    n == 8
                    and bool(
                        blackwell_helpers.tl_dot_scaled_mmav5_supported(
                            a_ty, _tl_type(b, [shapes[1][0], 16]), warps
                        )
                    )
                )
            )
        )
    env = CompileEnvironment.current()
    precision = env.backend.map_dot_precision(env.settings.dot_precision)
    return bool(
        blackwell_helpers.tl_dot_mmav5_supported(
            a_ty, b_ty, warps, precision, None, None
        )
    )


def ring_register_dot_supported(
    device_function: DeviceFunction, node: torch.fx.Node
) -> bool:
    """Whether a dot below tcgen05's floor issues from the body as mma.sync on
    its ring slots (``gluon_ring.RingLowering._ring_register_dot``): one 16-bit
    float dtype, fp32 or no accumulator, no ``addmm`` scaling, rank 2, M a
    multiple of mma.sync's 16 rows, N of its 8 columns, K of its 16; any other
    dot tcgen05 does not take keeps the plain register path."""
    if node.target is dot_scaled or tmem_dot_supported(device_function, node):
        return False
    a, b = (
        cast("torch.fx.Node", node.args[i]).meta["val"]
        for i in matmul_operand_positions()[node.target]
    )
    acc = _accumulator(node)
    if (
        node.kwargs.get("alpha", 1) != 1
        or node.kwargs.get("beta", 1) != 1
        or a.dtype != b.dtype
        or a.dtype not in (torch.bfloat16, torch.float16)
        or a.ndim != 2
        or b.ndim != 2
        or (acc is not None and not isinstance(acc, torch.fx.Node))
        or (
            isinstance(acc, torch.fx.Node)
            and {acc.meta["val"].dtype, node.meta["val"].dtype} != {torch.float32}
        )
        or node.meta["val"].dtype != torch.float32
        or padded_k(node) is not None
    ):
        return False
    (m, k), (_, n) = (concrete_extents(t.shape) for t in (a, b))
    return m % 16 == 0 and n % 8 == 0 and k % 16 == 0


def resident(device_function: DeviceFunction, node: torch.fx.Node) -> bool:
    """Whether the dot's accumulator stays in tensor memory through its loop: a
    loop-carried fp32 one nothing else in the loop touches."""
    accumulator = _carried(node)
    info = device_function.graph_info(node.graph)
    return (
        accumulator is not None
        and len([u for u in accumulator.users if u.target not in _SHAPE_QUERIES]) == 1
        and all(user.op == "output" for user in node.users)
        and isinstance(info, ForLoopGraphInfo)
        and not isinstance(info, ReductionLoopGraphInfo)
    )


def chained(device_function: DeviceFunction, node: torch.fx.Node) -> bool:
    """Whether a tcgen05 dot accumulates onto the dot's result in place: its one
    reader, as its accumulator only (the result stays in the dot's tensor
    memory, ``TensorMemoryValue``)."""
    users = [u for u in node.users if u.target not in _SHAPE_QUERIES]
    return (
        len(users) == 1
        and is_dot(user := users[0])
        and _accumulator(user) is node
        and sum(a is node for a in (*user.args, *user.kwargs.values())) == 1
        and tmem_dot_supported(device_function, user)
    )


def per_step(device_function: DeviceFunction, node: torch.fx.Node) -> bool:
    """Whether the dot starts its accumulator at each statement (none, or a zero
    fill), outside a reduction loop: its result is a fresh value every step."""
    acc = _accumulator(node)
    info = device_function.graph_info(node.graph)
    return (acc is None or _zero_fill(acc)) and not isinstance(
        info, ReductionLoopGraphInfo
    )


def codegen_node(interp: GraphInterpreter, node: torch.fx.Node) -> object:
    """The gluon lowering of a ring slot's consumers (``gluon_ring``) and of every
    tcgen05 dot; NotImplemented for other nodes (Triton's lowering)."""
    device_function = cast("GenerateAST", interp.cg).device_function
    if device_function.ring is not None:
        result = device_function.ring.codegen_node(interp, node)
        if result is not NotImplemented:
            return result
    if is_dot(node) and tmem_dot_supported(device_function, node):
        return codegen_tmem_dot(interp, node)
    return NotImplemented


def codegen_view(interp: GraphInterpreter, node: torch.fx.Node) -> SharedValue:
    """A memory view of a shared-memory value."""
    source = interp.env[cast("torch.fx.Node", node.args[0])]
    assert isinstance(source, SharedValue) and _is_view(node), node
    if _is_identity(node):
        return source
    if node.target in _TRANSPOSES:
        return SharedValue(permute(source.expr, _permutation(node)))
    if node.target is aten.view.dtype:
        dtype = CompileEnvironment.current().backend.dtype_str(
            cast("torch.dtype", node.args[1])
        )
        return SharedValue(
            expr_from_string(f"{ALIAS}.view_dtype({{x}}, {dtype})", x=source.expr)
        )
    dims = interp.cg.device_function.tile_strategy.shape_dims(node.meta["val"].shape)
    return SharedValue(reshape(source.expr, dims))


def fresh_accumulator(device_function: DeviceFunction, node: torch.fx.Node) -> bool:
    """Whether the dot's loop starts its accumulator at zero and statically runs."""
    accumulator = cast("torch.fx.Node", _carried(node))
    info = cast("ForLoopGraphInfo", device_function.graph_info(accumulator.graph))
    loop, _ = control_flow_parent_entries(device_function.graph_infos())[info.graph_id]
    if loop.target not in (_for_loop, _for_loop_step):
        return False
    initial = info.placeholder_to_outer_arg(accumulator)
    bounds = zip(
        *cast("tuple[list[object], list[object]]", loop.args[1:3]), strict=True
    )
    return _zero_fill(initial) and all(
        type(b) is int and type(e) is int and e > b for b, e in bounds
    )


def codegen_tmem_dot(
    interp: GraphInterpreter,
    node: torch.fx.Node,
    completion: tuple[str, str, str] | None = None,
    ring: tuple[str, ...] | None = None,
    scale_slots: tuple[str, str] | None = None,
    step: bool = False,
    carry: tuple[str, ...] | None = None,
    keep: bool = False,
    counted: bool = True,
) -> ast.AST | TensorMemoryValue:
    """The dot as a tcgen05 MMA, its accumulator in tensor memory through its loop
    (``resident``, or ``ring``'s: claimed and taken around the loop, or around
    the statement with ``step``, ``per_step``; a ``carry``'s, ``carry_ready``),
    else per statement: onto the tensor memory a dot it accumulates onto left
    its result in (``chained``), its own result read only if no dot accumulates
    onto it.  It completes on ``completion`` (a ring channel's ``done``,
    ``count``, ``S``), else on its own; a scaled one on a channel takes its
    block scales in ``scale_slots`` (the ring's ``slot_scales`` of each).
    ``keep``: its MMA frees no channel slot (``KEEP``: other readers of a shared
    slot follow); ``counted``: it steps the channel's counter (not a shared
    slot's later reader, which completes on the step its first reader took)."""
    cg = cast("GenerateAST", interp.cg)
    device_function = cg.device_function
    a_pos, b_pos = matmul_operand_positions()[node.target]
    shape = concrete_extents(node.meta["val"].shape)
    M, N = shape[-2:]
    squeeze = len(shape) == 3  # a unit batch (``tmem_dot_supported``)

    def view(x: str, *batch: int) -> str:
        """The accumulator ``x`` with ``batch`` (squeezed without)."""
        return f"tl.reshape({x}, {[*batch, M, N]})" if squeeze else x

    def typed(x: str) -> str:
        """The result ``x`` read from tensor memory, as the dot's dtype."""
        if (dtype := node.meta["val"].dtype) == torch.float32:
            return x
        return f"{x}.to({CompileEnvironment.current().backend.dtype_str(dtype)})"

    k_pad = padded_k(node)
    # The loops the MMAs' set-up and read go around (none: at the statement).
    loops = [] if step else cg._active_loop_stack()
    in_place = ring is not None or resident(device_function, node)
    acc_node = _accumulator(node)
    onto = interp.env[acc_node] if isinstance(acc_node, torch.fx.Node) else None
    onto = onto if isinstance(onto, TensorMemoryValue) else None
    read = not in_place and not chained(device_function, node)
    barrier = device_function.new_var("tmem_done")
    prefix: list[str | ast.stmt] = []
    suffix: list[str | ast.stmt]
    # A dot in a loop issues asynchronously, on its own barrier ``own``: a
    # statement reading its result waits for it (a loop-resident accumulator's
    # commits once after the loop), and a restaged operand lives until then:
    # to that read if the step makes it (``in_step``), else to the operand's
    # next restage, which waits (Triton's).  Memory it reads in place frees by
    # its arrival (a ring or pipe slot) or is drained (``gluon_pipeline.
    # _synchronous``, ``_copy_buffer``).  Beside a ring channel's barrier the
    # MMA arrives on both: a step of the channel may be a register read, which
    # orders no MMA.  (A scaled dot's block scales are tensor memory it
    # allocates at the dot.)  A body dot on ring slots at a task's statements
    # (``task``) issues so too: its arrival frees its slots, and its read waits
    # for it, sunk to the first use, then frees its barrier (``FREE``).  One
    # restaging a register operand with no read in its step (a chain's earlier
    # dot), or reading memory other than ring slots in place (a TMA copy, which
    # ``gluon_pipeline._synchronous`` drains), still waits.
    values = [interp.env[cast("torch.fx.Node", node.args[p])] for p in (a_pos, b_pos)]
    unstaged = all(isinstance(v, SharedValue) for v in values)
    slots = device_function.ring.slots() if device_function.ring is not None else set()
    copies = any(
        isinstance(v, SharedValue)
        and not {n.id for n in ast.walk(v.expr) if isinstance(n, ast.Name)} & slots
        for v in values
    )
    stepped = read and all(user.op != "output" for user in node.users)
    task = (
        not loops
        and completion is not None
        and ring is None
        and node.target is not dot_scaled
        and not copies
        and (unstaged or stepped)
    )
    lazy = (bool(loops) or task) and node.target is not dot_scaled
    in_step = lazy and stepped
    beside = completion is not None and ring is None and lazy and (read or not unstaged)
    own: tuple[str, ...] = ()
    if (completion is None and ring is None) or beside:
        own = (
            device_function.new_var("tmem_mma") if lazy and in_place else barrier,
            device_function.new_var("tmem_count"),
            "1",
        )
        prefix.append(f"{own[1]} = 0")
        if lazy and in_place:
            prefix.append(f"{own[0]} = {ALIAS}.mma_barrier()")
    done, count, depth = completion or own
    operand_asts: dict[int, ast.AST] = {}
    in_smem: dict[int, bool] = {}
    for position in operands(node.target):
        arg = cast("torch.fx.Node", node.args[position])
        value = interp.env[arg]
        in_smem[position] = isinstance(value, SharedValue)
        if isinstance(value, SharedValue):
            operand_asts[position] = value.expr
            if squeeze and not is_scale(node, position):
                dims = map(str, concrete_extents(arg.meta["val"].shape)[1:])
                operand_asts[position] = reshape(value.expr, dims)
        elif is_scale(node, position):
            operand_asts[position] = cast("ast.AST", value)
        else:
            operand_asts[position] = _staged(
                interp,
                arg,
                position == a_pos,
                squeeze,
                k_pad,
                own if lazy and not in_step else (),
            )
    if carry is not None:
        # (The body's statements but the MMA side's ``carry_claim``,
        # ``tmem_dot`` and ``acc_commit``.)  A chain's later dots issue onto
        # the first's claim; its last is ready once the chain's operands are
        # stored (each dot's before its statements), commits and is taken.
        tm, ready, finished, steps = carry
        claimed = onto.tm if onto else device_function.new_var("tmem_acc")
        last = not chained(device_function, node)
        statements = [
            *([] if onto else [f"{ALIAS}.acc_put({tm}, {view('{acc}')})"]),
            *([f"{ALIAS}.carry_ready({ready})"] if last else []),
            *([] if onto else [f"{claimed} = {{claim}}"]),
            issue
            := f"{ALIAS}.tmem_dot({{a}}, {{b}}, {claimed}, 0, {done}, {count}, {depth}, False)",
            f"{count} = {count} + 1",
        ]
        name = ""
        if last:
            name = device_function.new_var(node.name)
            statements += [
                f"{ALIAS}.acc_commit({finished}, {steps})",
                f"{steps} = {steps} + 1",
                f"{name} = {view(f'{ALIAS}.carry_take({tm}, {finished}, {steps})', 1)}",
            ]
        values = {
            "a": operand_asts[a_pos],
            "b": operand_asts[b_pos],
            "claim": waiting(
                f"{ALIAS}.carry_claim({tm}, {ready}, {steps})",
                WaitRecord(back_edge=True),
            ),
        }
        if not onto:
            values["acc"] = cast(
                "ast.AST", interp.env[cast("torch.fx.Node", _accumulator(node))]
            )
        for statement in statements:
            added = statement_from_string(statement, **values)
            if statement is issue:
                added._plan = RingOp("mma", node)  # pyrefly: ignore [missing-attribute]
            cg.add_statement(added)
        return (
            create(ast.Name, id=name, ctx=ast.Load())
            if last
            else TensorMemoryValue(claimed)
        )
    if device_function.ring is not None:
        # Beside the ring's accumulators: what the dot allocates itself, its
        # accumulator around its loop (else at the dot) and its block scales at
        # the dot (the ring charges its channels' ``slot_scales``).
        # (A task's asynchronous dot holds it to its read: through its root,
        # once for its chain.)
        if ring is None and not (onto and onto.held):
            device_function.ring.nested_tmem(node, (M, N), bool(loops) or task)
        if scale_slots is None:
            for tile in _scale_tmem(node):
                device_function.ring.nested_tmem(node, tile, False)
    # Else an operand staged from registers waits for its MMA right away.
    sync = not lazy and not (in_smem[a_pos] and in_smem[b_pos])
    # A statement's zero fill the MMA overwrites instead (Triton's
    # OptimizeAccumulatorInit).
    accumulator = (
        interp.env[acc_node]
        if isinstance(acc_node, torch.fx.Node)
        and (in_place or not _zero_fill(acc_node))
        else None
    )
    tm = onto.tm if onto else device_function.new_var("tmem_acc")
    name = device_function.new_var(node.name)
    if ring is not None:
        # (A merged ring's: its view's arguments, the tiles a dot live with this
        # one claimed ahead of it and the tiles it takes, ``_acc_plan``.)
        buffers, full_barriers, empty, tile, *merged = ring
        args, ahead, tiles = merged or ("", "0", "1")
        claimed = tile if ahead == "0" else f"{tile} + {ahead}"
        claim = statement_from_string(
            f"{tm} = {ALIAS}.acc_claim({buffers}, {empty}, {claimed}{args})"
        )
        prefix.append(claim)
        # Set until the dot's first MMA (of each loop) issues.
        fresh = "1" if step else device_function.new_var("tmem_fresh", dce=True)
        if not step:
            prefix.append(f"{fresh} = 1")
        take = waiting(
            f"{ALIAS}.acc_take({buffers}, {full_barriers}, {empty}, {tile}{args})",
            WaitRecord(blocking=True, counter=3),
        )
        result = view("{take}", 1)
        commit = "" if tiles == "1" else f", TILES={tiles}"
        suffix = [
            statement_from_string(
                f"{ALIAS}.acc_commit({full_barriers}, {tile}{commit})"
            ),
            statement_from_string(
                f"{name} = {typed(result) if step else result}", take=take
            ),
            statement_from_string(f"{tile} = {tile} + {tiles}"),
        ]
        for statement, role in zip(
            (claim, *suffix), ("claim", "commit", "take", "tile"), strict=True
        ):
            statement._plan = RingOp(role, node)  # pyrefly: ignore [missing-attribute]
    elif in_place:
        # ``name`` joins the loop-carried accumulator's rename group, so before
        # the loop it names the accumulator's initial value: a zero fill the
        # loop's first MMA overwrites instead (Triton's OptimizeAccumulatorInit).
        prefix.append(f"{tm}, {barrier} = {ALIAS}.acc_alloc({M}, {N})")
        if fresh_accumulator(device_function, node):
            fresh = device_function.new_var("tmem_fresh", dce=True)
            prefix.append(f"{fresh} = 1")
        else:
            fresh = "0"
            prefix.append(f"{ALIAS}.acc_put({tm}, {view(name)})")
        suffix = [f"{name} = {view(f'{ALIAS}.acc_read({tm}, {barrier}, {sync})', 1)}"]
        if lazy and own:  # (its MMAs completed: the accumulator's commit followed)
            suffix.append(f"{ALIAS}.acc_free({own[0]})")
    else:
        fresh = "0" if accumulator is not None else "1"
        suffix = [f"{ALIAS}.acc_free({barrier})"]
        if task and not own:
            # (Its slots' barrier tracks it, the chain's read a later dot's.)
            prefix += [] if onto else [f"{tm} = {ALIAS}.acc_tile({M}, {N})"]
            suffix = []
        elif onto:
            prefix.append(f"{barrier} = {ALIAS}.mma_barrier()")
        else:
            prefix.append(f"{tm}, {barrier} = {ALIAS}.acc_alloc({M}, {N})")
        sync = not lazy
    after = [s if isinstance(s, ast.stmt) else statement_from_string(s) for s in suffix]
    before = [
        s if isinstance(s, ast.stmt) else statement_from_string(s) for s in prefix
    ]
    if loops:
        loops[-1].outer_prefix.extend(before)
        loops[-1].outer_suffix.extend(after)
    else:
        for statement in before:
            cg.add_statement(statement)
    if not in_place and accumulator is not None and not onto:
        cg.add_statement(
            statement_from_string(
                f"{ALIAS}.acc_put({tm}, {view('{acc}')})",
                acc=cast("ast.AST", accumulator),
            )
        )
    tmem = f"{tm}, {fresh}, {done}, {count}, {depth}"
    if node.target is dot_scaled:
        a_scale, b_scale = _SCALES[dot_scaled]
        a_format, b_format = (repr(node.args[i]) for i in _FORMATS)
        call = expr_from_string(
            f"{ALIAS}.tmem_dot_scaled({{a}}, {{a_scale}}, {a_format}, "
            f"{{b}}, {{b_scale}}, {b_format}, {tmem}, "
            f"{in_smem[a_scale] and copied_scale(node, a_scale)}, "
            f"{in_smem[b_scale] and copied_scale(node, b_scale)}, {sync}"
            f"{''.join(f', {slots}' for slots in scale_slots or ())})",
            a=operand_asts[a_pos],
            a_scale=operand_asts[a_scale],
            b=operand_asts[b_pos],
            b_scale=operand_asts[b_scale],
        )
    else:
        if keep and sync:
            from ..device_function import RingFallback

            raise RingFallback(
                f"{node.name}: a synchronous MMA reads a shared slot", "shares"
            )
        call = expr_from_string(
            f"{ALIAS}.tmem_dot({{a}}, {{b}}, {tmem}, {sync}"
            f"{f', {own[0]}' if beside else ''}{', KEEP=True' if keep else ''})",
            a=operand_asts[a_pos],
            b=operand_asts[b_pos],
        )
    tmem_ops = device_function.new_var("tmem_ops") if in_step else None
    mma = (
        statement_from_string(f"{tmem_ops} = {{call}}", call=call)
        if tmem_ops
        else create(ast.Expr, value=call)
    )
    mma._plan = RingOp("mma_scaled" if node.target is dot_scaled else "mma", node)  # pyrefly: ignore [missing-attribute]
    cg.add_statement(mma)
    for counter in (*((count,) if counted else ()), *((own[1],) if beside else ())):
        cg.add_statement(statement_from_string(f"{counter} = {counter} + 1"))
    if fresh not in ("0", "1"):
        cg.add_statement(statement_from_string(f"{fresh} = 0"))
    if step:  # (the ring's take reads the result)
        for statement in after:
            cg.add_statement(statement)
        return create(ast.Name, id=name, ctx=ast.Load())
    if in_place:
        # The loop carries the accumulator unchanged; it lives in tensor memory.
        cg.add_statement(
            statement_from_string(f"{name} = {{acc}}", acc=cast("ast.AST", accumulator))
        )
        return create(ast.Name, id=name, ctx=ast.Load())
    # (An asynchronous MMA's result: once it completes.)
    wait = f", {own[0]}, {own[1]}" if lazy and read else ""
    wait += f", {tmem_ops}" if tmem_ops else ""
    if task and read:
        # (Its barrier freed by the read, wherever it sinks.)
        wait, after = f"{wait}, FREE=True", []
    get = f"{ALIAS}.acc_get({tm}{wait})"
    if read:
        cg.add_statement(
            statement_from_string(
                f"{name} = {typed(view('{get}', 1))}",
                get=waiting(get, WaitRecord() if wait else None),
            )
        )
    if not loops:
        for statement in after:
            cg.add_statement(statement)
    if read:
        return create(ast.Name, id=name, ctx=ast.Load())
    held = (onto is not None and onto.held) or (task and ring is None)
    return TensorMemoryValue(tm, held)


def _stage_call(
    x: ast.AST, transposed: bool, shape: str | None, completion: tuple[str, ...]
) -> ast.AST:
    args = [str(transposed), *([shape] if shape else [])]
    if completion:
        args = [str(transposed), shape or "None", "False", *completion]
    return expr_from_string(f"{ALIAS}.stage({{x}}, {', '.join(args)})", x=x)


def _staged(
    interp: GraphInterpreter,
    node: torch.fx.Node,
    lhs: bool,
    squeeze: bool,
    k_pad: int | None,
    completion: tuple[str, ...],
) -> ast.AST:
    """A register operand staged K-major, as Triton stages tcgen05 operands:
    before its transposes, or (``squeeze``, ``k_pad``) as its value (``stage``
    squeezes the unit batch), K zero-padded to ``k_pad`` as
    ``emit_tl_dot_with_padding`` does; a computed one in its FX dtype
    (``computed_operand``)."""
    shape = cast("torch.Tensor", node.meta["val"]).shape
    operand = node
    if squeeze or k_pad:
        value = computed_operand(operand, cast("ast.AST", interp.env[node]))
        if k_pad:
            dims = concrete_extents(shape)[squeeze:]
            if squeeze:
                value = expr_from_string(f"tl.reshape({{x}}, {dims})", x=value)
            axis = 1 if lhs else 0
            value = _pad_tensor(value, axis, dims[axis], k_pad, dims[1 - axis])
        return _stage_call(value, not lhs, None, completion)
    orders: list[list[int]] = []
    while node.op == "call_function" and node.target in _TRANSPOSES:
        orders.append(_permutation(node))
        node = cast("torch.fx.Node", node.args[0])
    shape = cast("torch.Tensor", node.meta["val"]).shape
    rank = len(shape)
    view = list(range(rank))
    for order in reversed(orders):
        view = [view[d] for d in order]
    source, broadcast = node, None
    if (
        node.target is aten.expand.default
        and cast("torch.Tensor", node.args[0].meta["val"]).ndim == rank  # pyrefly: ignore [missing-attribute]
    ):
        device_function = cast("GenerateAST", interp.cg).device_function
        broadcast = _tuple(device_function.tile_strategy.shape_dims(list(shape)))
        source = cast("torch.fx.Node", node.args[0])
    value = _stage_call(
        computed_operand(operand, cast("ast.AST", interp.env[source])),
        _transposed(lhs, view),
        broadcast,
        completion,
    )
    for order in reversed(orders):
        value = permute(value, order)
    return value
