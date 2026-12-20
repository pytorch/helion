# ruff: noqa: ANN001, ANN202
"""The gluon backend's shared-memory ring (``num_stages`` >= 2): the kernel
warp-specializes slices of Helion's body: a TMA producer per gating group, an MMA
partition for the dots ``range_warp_specializes`` asks for, and the body.  The
body stays the single source of what is loaded, when, and into which slot.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import dataclasses
import enum
import functools
import inspect
import itertools
import logging
import math
import operator
import types
from typing import TYPE_CHECKING
from typing import TypeGuard
from typing import cast

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import TensorMemoryLayout
from triton.experimental.gluon.language.nvidia.blackwell import allocate_tensor_memory
from triton.experimental.gluon.language.nvidia.blackwell import tcgen05_commit
from triton.experimental.gluon.language.nvidia.blackwell import tcgen05_copy
from triton.experimental.gluon.language.nvidia.blackwell import tma as blackwell_tma
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared
from triton.experimental.gluon.language.nvidia.hopper import mbarrier
from triton.experimental.gluon.language.nvidia.hopper import tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.runtime.jit import JITFunction

from ... import exc
from ..._compat import torch_dtype_to_tl
from ...autotuner.config_spec import MAX_REGISTERS
from ...autotuner.config_spec import MIN_REGISTERS
from ...autotuner.config_spec import ring_depth
from ...language import memory_ops
from ...language import view_ops
from ...language._tracing_ops import _for_loop
from ...language._tracing_ops import _if
from ...language._tracing_ops import _while_loop
from ...language._tracing_ops import is_for_loop_target
from ...language.matmul_ops import dot_scaled
from ...runtime.triton import dist_utils
from ..ast_extension import clone_ast
from ..ast_extension import create
from ..ast_extension import create_arg
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..ast_read_writes import ast_rename
from ..ast_read_writes import dead_assignment_elimination
from ..autotuner_heuristics.triton import TritonB200FormulaMatmulHeuristic as _B200
from ..autotuner_heuristics.triton import tmem_columns as _tmem_columns
from ..compile_environment import CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE
from ..compile_environment import CompileEnvironment
from ..compile_environment import warn_dropped
from ..cross_loop_codegen import DESCRIPTOR_LOADS
from ..cross_loop_codegen import TaggedRefusal
from ..cross_loop_codegen import _access_allocations
from ..cross_loop_codegen import _all_names
from ..cross_loop_codegen import _allocation
from ..cross_loop_codegen import _argument_allocations
from ..cross_loop_codegen import _effect_kind
from ..cross_loop_codegen import _is_load
from ..cross_loop_codegen import _is_tl_call
from ..cross_loop_codegen import _is_volatile
from ..cross_loop_codegen import _launch_writes
from ..cross_loop_codegen import _may_write
from ..cross_loop_codegen import _stored_names
from ..cross_loop_codegen import peer_state
from ..cross_loop_dsmem import CLUSTER_FLAG
from ..cross_loop_dsmem import cluster_entry
from ..cross_loop_dsmem import cluster_exit
from ..cross_loop_dsmem import config_refusal
from ..cross_loop_dsmem import dsmem_transports
from ..device_function import AccRingsShort
from ..device_function import DeviceFunction
from ..device_function import RingFallback
from ..device_ir import ForLoopGraphInfo
from ..device_ir import ReductionLoopGraphInfo
from ..device_ir import WhileLoopGraphInfo
from ..device_ir import control_flow_parent_entries
from ..device_ir import control_flow_parent_ids
from ..device_ir_analysis import matmul_operand_positions
from ..emitter_protocols import RetryPolicy
from ..host_function import HostFunction
from ..indexing_strategy import BlockedSubscriptIndexing
from ..indexing_strategy import TensorDescriptorIndexingStrategy
from ..indexing_strategy import _origin_multiple
from ..indexing_strategy import _row_gather
from ..indexing_strategy import _RowGather
from ..indexing_strategy import concrete_extents
from ..indexing_strategy import in_warp_specialized_loop
from ..indexing_strategy import masks_contiguous_index_lanes
from ..indexing_strategy import whole_box_descriptor
from ..node_masking import loop_carries
from ..tile_dependency import TILE_ACCESS_META
from . import gluon_ops
from .distributed_ops import tagged_access
from .distributed_ops import tagged_tile
from .gluon_layout import range_bounds
from .gluon_ops import SharedValue
from .gluon_ops import reinterpret

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

    from ...runtime.config import Config
    from ..cross_loop_timeline import Timeline
    from ..device_function import DeviceBodyContext
    from ..device_function import SyncRole
    from ..device_function import TensorDescriptorArg
    from ..device_ir import DeviceIR
    from ..generate_ast import GenerateAST
    from ..indexing_strategy import IndexingStrategy
    from ..inductor_lowering import CodegenState
    from ..inductor_lowering import GraphInterpreter
    from ..tile_dependency import TileDependencyGraph

log = logging.getLogger(__name__)

# The generated code's name for this module (``GluonBackend.library_imports``).
ALIAS = "_helion_ring"
_MODULES = (ALIAS, gluon_ops.ALIAS)


# ---- the ring protocol -------------------------------------------------------
# A channel (the steps one partition issues) has slots, ``full`` / ``empty``
# barriers and a step counter.  A slot holds one step's operands of every gating
# group; each group's producer arrives on every step (so parity waits cannot
# alias), and the step's MMA (or register read) frees the slot.


class SlotLayout(enum.Enum):
    """A ring slot's shared layout (``_Site.slot_type``); its value is
    ``ring_descriptor``'s ``swizzle`` argument."""

    # Triton's default for the box (128-byte swizzled for an operand's).
    SWIZZLED = True
    # Whole unswizzled rows: block scales for ``tcgen05.cp``.
    UNSWIZZLED = False
    # Packed E2M1 that TMA lands padded (16U4_ALIGN16B: 16 values in 16
    # bytes), swizzled, as tcgen05 reads E2M1 beside an 8-bit operand
    # (kind::f8f6f4; ``RingLowering._fp4_padded``).
    FP4_PADDED = "fp4_padded"

    def __bool__(self) -> bool:
        raise TypeError("a SlotLayout has no truth value")

    @property
    def expansion(self) -> int:
        """A slot's bytes per byte of its box: two padded, where TMA's
        transaction count stays the box's (``_Site.tx_bytes``)."""
        return 2 if self is SlotLayout.FP4_PADDED else 1


def ring_descriptor(
    base: torch.Tensor,
    shape: list[int],
    strides: list[int],
    block_shape: list[int],
    swizzle: bool | str = True,
    gather_rows: int = 0,
) -> TensorDescriptor:
    """Host descriptor of a ring operand in Triton's default shared layout; an
    unswizzled slot (scales for ``tcgen05.cp``) keeps its whole contiguous rows;
    a padded one (``SlotLayout.FP4_PADDED``) is padded (Triton's launcher then
    maps the box as 16U4_ALIGN16B over twice the packed extent).  ``swizzle``:
    a ``SlotLayout``'s value.  A TMA gather's one-row box lands in a buffer of
    ``gather_rows`` such rows (``gluon_ops._descriptor_gather``), laid out for
    that buffer."""
    layout_shape = (gather_rows, *block_shape[1:]) if gather_rows else block_shape
    layout = _ring_layout(tuple(layout_shape), base.dtype, swizzle)
    return TensorDescriptor(base, shape, strides, block_shape, layout)


@functools.cache
def _ring_layout(
    block_shape: tuple[int, ...], dtype: torch.dtype, swizzle: SlotLayout | bool | str
) -> gl.NVMMASharedLayout:  # per launch otherwise (host overhead)
    layout = SlotLayout(swizzle)
    if layout is not SlotLayout.UNSWIZZLED:
        return gl.NVMMASharedLayout.get_default_for(  # pyrefly: ignore [bad-return]
            list(block_shape),
            torch_dtype_to_tl(dtype),
            fp4_padded=layout is SlotLayout.FP4_PADDED,
        )
    return gl.NVMMASharedLayout(0, dtype.itemsize * 8, len(block_shape))


@gluon.jit
def ring_barriers(S: gl.constexpr, COUNT: gl.constexpr = 1):  # pyrefly: ignore [bad-function-definition]
    bars = gl.allocate_shared_memory(gl.int64, [S, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(S):
        mbarrier.init(bars.index(i), count=COUNT)
    return bars


@gluon.jit
def ring_buffer(desc, S: gl.constexpr):
    SHAPE: gl.constexpr = [S] + desc.block_type.shape  # noqa: RUF005
    return gl.allocate_shared_memory(desc.dtype, SHAPE, desc.layout)


@gluon.jit
def ring_view(lane, desc, BOXES: gl.constexpr):
    """A narrower operand's view of a lane: ``BOXES`` of its boxes."""
    SHAPE: gl.constexpr = [BOXES] + desc.block_type.shape  # noqa: RUF005
    return reinterpret(lane, desc.dtype, SHAPE, desc.layout)  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def stack_view(lane, desc, N: gl.constexpr, BOXES: gl.constexpr):
    """A stacked operand's view of a lane (``gluon_ops.stack_of``): ``BOXES``
    of ``N`` of the descriptor's boxes each, stacked along their first
    dimension (consecutive boxes of a slot, the same bytes)."""
    BOX: gl.constexpr = desc.block_type.shape
    SHAPE: gl.constexpr = [BOXES, N * BOX[0]] + BOX[1:]  # noqa: RUF005
    return reinterpret(lane, desc.dtype, SHAPE, desc.layout)  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def ring_stack(view, step, S: gl.constexpr, BOX: gl.constexpr, after=None):
    """Step ``step``'s stacked operand: the stacked view's box ``BOX`` of the
    step's slot (its boxes acquired, ``ring_acquire``).  ``after``: the slot of
    the step's first box (the acquire that waits), which the view reads so that
    a partition keeping the view keeps that wait (unused here)."""
    return view.index((step % S) * (view.shape[0] // S) + BOX)


@gluon.jit
def ring_index(ring, s, S: gl.constexpr, BOX: gl.constexpr):
    """Slot ``s`` of a lane or of a view of it: the view's box ``BOX`` there."""
    return ring.index(s * (ring.shape[0] // S) + BOX)


# A packed loop (``_pack_loops``) fills each slot with a group of its steps,
# one step of the channel, which only the group's first acquire waits for and
# its first operand of each producer group expects (or a group without
# operands skips).  Where a slot holds ``PACK`` iterations, iteration ``J`` of
# the group lands at boxes ``BOX + J * STRIDE`` (``N`` iterations, the last
# group's fewer; ``NBYTES`` an iteration); a group of an iteration's steps
# takes the slot's lanes at static boxes (``PACK`` 1, ``J`` 0).


@gluon.jit
def _expect(full, NBYTES: gl.constexpr, PACK: gl.constexpr, J, N):
    """A step's expect: a packed group's ``N`` iterations at its first."""
    if PACK == 1:
        mbarrier.expect(full, NBYTES)
    else:
        for n in gl.static_range(1, PACK + 1):
            mbarrier.expect(full, NBYTES * n, pred=(J == 0) & (n == N))


@gluon.jit
def ring_acquire(
    ring,
    full,
    empty,
    step,
    S: gl.constexpr,
    desc,
    coords,
    FIRST: gl.constexpr,
    NBYTES: gl.constexpr,
    BOX: gl.constexpr,
    TAGGED=None,
    WAIT: gl.constexpr = True,  # pyrefly: ignore [bad-function-definition]
    J=0,
    N=1,
    PACK: gl.constexpr = 1,  # pyrefly: ignore [bad-function-definition]
    STRIDE: gl.constexpr = 0,  # pyrefly: ignore [bad-function-definition]
    GATHER: gl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
    LANE: gl.constexpr = 0,  # pyrefly: ignore [bad-function-definition]
    lane_empty=None,
    lane_step=0,
    LANE_FIRST: gl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    """Consumer side of a ring load (the producer's ``ring_put`` arguments): the
    step's filled slot; only a partition's first acquire of a step waits.  A
    lane box (``LANE`` deep, ``RingLowering._lane_read``): its slot in the
    lane's entry ``lane_step``, waiting for nothing (the body reads the entry
    once the step's accumulator is ready, ``ring_lane_read``)."""
    if LANE > 0:
        slot = ring.index((lane_step % LANE) * (ring.shape[0] // LANE) + BOX)  # pyrefly: ignore [unsupported-operation]
    else:
        s = step % S
        if WAIT:
            mbarrier.wait(full.index(s), (step // S) & 1, pred=J == 0)
        slot = ring.index(s * (ring.shape[0] // S) + BOX + J * STRIDE)
    return slot


@gluon.jit
def ring_put(
    ring,
    full,
    empty,
    step,
    S: gl.constexpr,
    desc,
    coords,
    FIRST: gl.constexpr,
    NBYTES: gl.constexpr,
    BOX: gl.constexpr,
    HEAD=True,
    J=0,
    N=1,
    PACK: gl.constexpr = 1,  # pyrefly: ignore [bad-function-definition]
    STRIDE: gl.constexpr = 0,  # pyrefly: ignore [bad-function-definition]
    GATHER: gl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
    LANE: gl.constexpr = 0,  # pyrefly: ignore [bad-function-definition]
    lane_empty=None,
    lane_step=0,
    LANE_FIRST: gl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    """Producer side: ``FIRST`` (the group's first operand of the step) waits for
    the slot and arrives on the full barrier expecting the group's ``NBYTES``.
    Past ``HEAD`` (a tail step, its tile in tensor memory) it loads nothing and
    only arrives.  ``GATHER``: a row gather (``_ring_copy``).  A lane box
    (``LANE``, ``_lane_slot``) lands in its lane's entry, on the step's full
    barrier."""
    s = step % S
    if FIRST:
        mbarrier.wait(empty.index(s), ((step // S) & 1) ^ 1, pred=J == 0)
        if HEAD:
            _expect(full.index(s), NBYTES, PACK, J, N)  # pyrefly: ignore [bad-argument-count]
        else:
            mbarrier.arrive(full.index(s))
    if HEAD:
        slot = _lane_slot(
            ring, s, S, BOX, J, STRIDE, LANE, lane_empty, lane_step, LANE_FIRST
        )  # pyrefly: ignore [bad-argument-count]
        _ring_copy(desc, coords, full.index(s), slot, GATHER)  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def _lane_slot(
    ring,
    s,
    S: gl.constexpr,
    BOX: gl.constexpr,
    J,
    STRIDE: gl.constexpr,
    LANE: gl.constexpr,
    lane_empty,
    lane_step,
    LANE_FIRST: gl.constexpr,
):
    """A put's slot: the step's (slot ``s``), or a lane box's entry
    ``lane_step`` (a lane ``LANE`` deep, ``RingLowering._lane_read``), which
    the step's first box of the lane waits for (the body freed it)."""
    if LANE > 0:
        lane = lane_step % LANE
        if LANE_FIRST:
            mbarrier.wait(lane_empty.index(lane), ((lane_step // LANE) & 1) ^ 1)
        slot = ring.index(lane * (ring.shape[0] // LANE) + BOX)
    else:
        slot = ring.index(s * (ring.shape[0] // S) + BOX + J * STRIDE)
    return slot


@gluon.jit
def _ring_copy(desc, coords, bar, slot, GATHER: gl.constexpr):
    """A slot's TMA copy: the box at ``coords``; with ``GATHER`` the rows
    ``coords[0]`` (a loaded-index ring load's, ``RingLowering.codegen_load``)
    of the descriptor's one-row box at column ``coords[1]``, as
    ``gluon_ops._descriptor_gather`` copies them."""
    if GATHER:
        rows = gl.convert_layout(
            coords[0], gluon_ops._gather_rows_layout(gl.num_warps())
        )
        blackwell_tma.async_gather(desc, rows, coords[1], bar, slot)
    else:
        tma.async_load(desc, coords, bar, slot)  # pyrefly: ignore [missing-attribute]


@gluon.jit
def gather_buffer(desc, ROWS: gl.constexpr, S: gl.constexpr):
    """``ring_buffer`` of a lane a row gather allocates: ``ROWS`` of its one-row
    box a slot, in the layout its descriptor holds for them."""
    SHAPE: gl.constexpr = [S, ROWS, desc.block_type.shape[1]]  # pyrefly: ignore [bad-assignment]
    return gl.allocate_shared_memory(desc.dtype, SHAPE, desc.layout)


@gluon.jit
def gather_view(lane, desc, ROWS: gl.constexpr, BOXES: gl.constexpr):
    """``ring_view`` of a row gather."""
    SHAPE: gl.constexpr = [BOXES, ROWS, desc.block_type.shape[1]]  # pyrefly: ignore [bad-assignment]
    return reinterpret(lane, desc.dtype, SHAPE, desc.layout)  # pyrefly: ignore [bad-argument-count]


@gluon.constexpr_function
def _word_layout(rows: int, words: int, num_warps: int) -> gl.BlockedLayout:
    """Registers of a [rows, words] tile of tagged words: pairs along a row."""
    # T6 (``tagged_tile``): a power-of-two count of at least two words.
    assert words >= 2 and words & (words - 1) == 0
    cols = min(32, words // 2)
    return gl.BlockedLayout([1, 2], [32 // cols, cols], [num_warps, 1], [1, 0])


@gluon.constexpr_function
def _word_slots(layout: gl.NVMMASharedLayout) -> gl.NVMMASharedLayout:
    """A slot's layout viewed as rows of 4-byte words."""
    assert not layout.transposed and not layout.fp4_padded
    return gl.NVMMASharedLayout(
        swizzle_byte_width=layout.swizzle_byte_width, element_bitwidth=32, rank=2
    )


# Tagged words' payloads once their tags are the epoch: a thread's pair of words
# re-loads (both in flight) until both are (operands: payloads, words, the
# mirror's words, word offsets, epochs).
_TAGGED_POLL = gl.constexpr(
    "{ .reg .pred p; .reg .b64 v0, v1, a; .reg .b32 l0, h0, l1, h1; "
    "mov.b64 v0, $2; mov.b64 v1, $3; "
    "TAGGED_POLL: mov.b64 {l0, h0}, v0; mov.b64 {l1, h1}, v1; "
    "setp.ne.u32 p, h0, $8; setp.ne.or.u32 p, h1, $8, p; @!p bra TAGGED_DONE; "
    "mad.wide.u32 a, $6, 8, $4; ld.relaxed.sys.global.b64 v0, [a]; "
    "mad.wide.u32 a, $7, 8, $5; ld.relaxed.sys.global.b64 v1, [a]; bra TAGGED_POLL; "
    "TAGGED_DONE: mov.b32 $0, l0; mov.b32 $1, l1; }"
)


@gluon.jit
def _tagged_payloads(loaded, words, offsets, epoch):
    """The payloads of tagged words, re-loading stale ones until each tag is ``epoch``."""
    zero = gl.zeros_like(offsets)
    return gl.inline_asm_elementwise(
        _TAGGED_POLL,  # pyrefly: ignore [bad-argument-type]
        "=r,=r,l,l,l,l,r,r,r,r",
        [
            loaded,
            words + zero,
            offsets.to(gl.uint32),
            epoch.to(gl.uint32) + zero.to(gl.uint32),  # pyrefly: ignore [missing-attribute]
        ],
        gl.uint32,
        False,
        2,
    )


@gluon.jit
def _tagged_tile(
    word0,
    ROWS: gl.constexpr,
    ROW_WORDS: gl.constexpr,
    WORDS: gl.constexpr,
    PRESENCE: gl.constexpr,
    CHUNK: gl.constexpr,
    CHUNKS: gl.constexpr,
):
    """A tagged tile's word offsets, row indices and row presence word offsets."""
    layout: gl.constexpr = _word_layout(ROWS, WORDS, gl.num_warps())  # pyrefly: ignore [bad-assignment, bad-argument-type]
    rows = gl.arange(0, ROWS, layout=gl.SliceLayout(1, layout))  # pyrefly: ignore [bad-argument-type]
    cols = gl.arange(0, WORDS, layout=gl.SliceLayout(0, layout))  # pyrefly: ignore [bad-argument-type]
    offsets = word0 + rows[:, None] * ROW_WORDS + cols[None, :]
    col = word0 + cols[None, :]
    index = (
        PRESENCE
        + col // (CHUNK * ROWS * CHUNKS) * CHUNKS
        + col % (CHUNK * CHUNKS) // CHUNK
    )
    return offsets, rows[:, None], index


@gluon.jit
def tagged_load(
    words,
    word0,
    epoch,
    ROWS: gl.constexpr,
    ROW_WORDS: gl.constexpr,
    WORDS: gl.constexpr,
    PRESENCE: gl.constexpr,
    CHUNK: gl.constexpr,
    CHUNKS: gl.constexpr,
):
    """Issue the loads of a tagged operand's step (``ring_put_tagged`` completes it):
    its tile's words and, with ``PRESENCE``, its columns' row presence words."""
    offsets, rows, index = _tagged_tile(
        word0, ROWS, ROW_WORDS, WORDS, PRESENCE, CHUNK, CHUNKS  # pyrefly: ignore [bad-argument-count]
    )  # fmt: skip
    loaded = gl.load(words + offsets, volatile=True)
    written = loaded
    if PRESENCE >= 0:
        written = gl.load(words + index, volatile=True)
    return loaded, written, words, word0


@gluon.jit
def tagged_none(
    words,
    ROWS: gl.constexpr,
    ROW_WORDS: gl.constexpr,
    WORDS: gl.constexpr,
    PRESENCE: gl.constexpr,
    CHUNK: gl.constexpr,
    CHUNKS: gl.constexpr,
):
    """``tagged_load``'s result for a step another poller fills."""
    word0 = gl.full([], 0, gl.int64)
    offsets, _, index = _tagged_tile(
        word0, ROWS, ROW_WORDS, WORDS, PRESENCE, CHUNK, CHUNKS  # pyrefly: ignore [bad-argument-count]
    )  # fmt: skip
    loaded = gl.zeros_like(offsets).to(gl.uint64)  # pyrefly: ignore [bad-argument-type, missing-attribute]
    written = loaded
    if PRESENCE >= 0:
        written = gl.zeros_like(index).to(gl.uint64)  # pyrefly: ignore [bad-argument-type, missing-attribute]
    return loaded, written, words, word0


@gluon.jit
def ring_put_tagged(
    ring,
    full,
    empty,
    step,
    S: gl.constexpr,
    issued,
    epoch,
    FIRST: gl.constexpr,
    LAST: gl.constexpr,
    BOX: gl.constexpr,
    ROWS: gl.constexpr,
    ROW_WORDS: gl.constexpr,
    WORDS: gl.constexpr,
    PRESENCE: gl.constexpr,
    CHUNK: gl.constexpr,
    CHUNKS: gl.constexpr,
):
    """Producer side of a tagged operand in place of a TMA: the words
    ``tagged_load`` issued, re-polled until their tag is ``epoch``, stored to the
    slot as payloads (with ``PRESENCE``: rows nobody wrote store zeros).  ``LAST``
    fences the stores and arrives on the step's full barrier."""
    loaded, written, words, word0 = issued
    offsets, rows, index = _tagged_tile(
        word0, ROWS, ROW_WORDS, WORDS, PRESENCE, CHUNK, CHUNKS  # pyrefly: ignore [bad-argument-count]
    )  # fmt: skip
    fresh = epoch.to(gl.uint32).to(gl.uint64) << 32
    if PRESENCE >= 0:
        bits = _tagged_payloads(written, words, index, epoch)  # pyrefly: ignore [bad-argument-count]
        loaded = gl.where(((bits >> rows.to(gl.uint32)) & 1) != 0, loaded, fresh)  # pyrefly: ignore [missing-attribute]
    payloads = _tagged_payloads(loaded, words, offsets, epoch)  # pyrefly: ignore [bad-argument-count]
    s = step % S
    if FIRST:
        mbarrier.wait(empty.index(s), ((step // S) & 1) ^ 1)
    slot = ring_index(ring, s, S, BOX)  # pyrefly: ignore [bad-argument-count]
    WORD_SLOTS: gl.constexpr = _word_slots(ring.layout)  # pyrefly: ignore [bad-assignment]
    reinterpret(slot, gl.uint32, [ROWS, WORDS], WORD_SLOTS).store(payloads)  # pyrefly: ignore [bad-argument-count, missing-attribute]
    if LAST:
        fence_async_shared()
        mbarrier.arrive(full.index(s))


@gluon.jit
def _pace_forward(
    full, pace, step, S: gl.constexpr, paced, run, K: gl.constexpr, ALL: gl.constexpr
):
    """A paced run's arrivals on its steps' full barriers once their bytes landed:
    the step K back, or (``ALL``: the run ends) every step still owed."""
    if ALL:
        for j in gl.static_range(K):
            if j < run:
                n = paced - 1 - j
                mbarrier.wait(pace.index(n % K), (n // K) & 1)
                mbarrier.arrive(full.index((step - 1 - j) % S))
    else:
        if run >= K:
            n = paced - K
            mbarrier.wait(pace.index(n % K), (n // K) & 1)
            mbarrier.arrive(full.index((step - K) % S))


@gluon.jit
def ring_put_paced(
    ring,
    full,
    pace,
    empty,
    step,
    S: gl.constexpr,
    desc,
    coords,
    FIRST: gl.constexpr,
    NBYTES: gl.constexpr,
    BOX: gl.constexpr,
    paced,
    run,
    fill,
    K: gl.constexpr,
    HEAD=True,
    J=0,
    N=1,
    PACK: gl.constexpr = 1,  # pyrefly: ignore [bad-function-definition]
    STRIDE: gl.constexpr = 0,  # pyrefly: ignore [bad-function-definition]
    GATHER: gl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
    LANE: gl.constexpr = 0,  # pyrefly: ignore [bad-function-definition]
    lane_empty=None,
    lane_step=0,
    LANE_FIRST: gl.constexpr = False,  # pyrefly: ignore [bad-function-definition]
):
    """``ring_put`` of the weight producer's paced first fill beside gated producers
    (``fill``): a step of the run lands on a pace barrier and issues once the step K
    back landed, forwarding that arrival to its full barrier.  A tail step (not
    ``HEAD``) ends the run.  Returns ``(paced, run)``.  A packed group
    (``PACK``) is one step of the run, which its first iteration paces."""
    s = step % S
    lead = (step < S - 1) & fill & HEAD
    start = J == 0
    n = paced - 1
    if FIRST:
        if start:
            if lead:
                _pace_forward(full, pace, step, S, paced, run, K, False)  # pyrefly: ignore [bad-argument-count, bad-argument-type]
            else:
                _pace_forward(full, pace, step, S, paced, run, K, True)  # pyrefly: ignore [bad-argument-count, bad-argument-type]
            mbarrier.wait(empty.index(s), ((step // S) & 1) ^ 1)
            n = paced
    slot = _lane_slot(
        ring, s, S, BOX, J, STRIDE, LANE, lane_empty, lane_step, LANE_FIRST
    )  # pyrefly: ignore [bad-argument-count]
    if lead:
        if FIRST:
            _expect(pace.index(n % K), NBYTES, PACK, J, N)  # pyrefly: ignore [bad-argument-count]
        _ring_copy(desc, coords, pace.index(n % K), slot, GATHER)  # pyrefly: ignore [bad-argument-count]
    else:
        if FIRST:
            if HEAD:
                _expect(full.index(s), NBYTES, PACK, J, N)  # pyrefly: ignore [bad-argument-count]
            else:
                mbarrier.arrive(full.index(s))
        if HEAD:
            _ring_copy(desc, coords, full.index(s), slot, GATHER)  # pyrefly: ignore [bad-argument-count]
    if FIRST:
        if start:
            if lead:
                paced = paced + 1
                run = run + 1
            else:
                run = run * 0
    return paced, run


@gluon.jit
def ring_pace_flush(full, pace, step, S: gl.constexpr, paced, run, K: gl.constexpr):
    """A paced group's owed arrivals (before a skip or kept wait, or at the end)."""
    _pace_forward(full, pace, step, S, paced, run, K, True)  # pyrefly: ignore [bad-argument-count, bad-argument-type]
    return run * 0


@gluon.jit
def ring_skip(
    full,
    empty,
    step,
    S: gl.constexpr,
    NBYTES: gl.constexpr,
    ARRIVE: gl.constexpr = True,  # pyrefly: ignore [bad-function-definition]
    J=0,
    PACK: gl.constexpr = 1,  # pyrefly: ignore [bad-function-definition]
):
    """A producer's step it fills nothing of: it waits for the slot and arrives on
    the full barrier (a producer a phase behind would alias a parity wait); not
    ``ARRIVE`` (a filled operand's step, the body arrives) it only waits.  A
    packed group's step (``PACK``) it skips at the group's first iteration."""
    s = step % S
    mbarrier.wait(empty.index(s), ((step // S) & 1) ^ 1, pred=J == 0)
    if ARRIVE:
        mbarrier.arrive(full.index(s), pred=J == 0)


# A filled operand (``RingLowering._fill``): a dot's operand the body computes,
# a slot of the dot's step that the body stores in place of a producer's TMA.


@gluon.constexpr_function
def _fill_layout(dtype, rows, cols):
    """A filled slot's layout: that of a TMA slot of its box (``_ring_layout``)."""
    return gl.NVMMASharedLayout.get_default_for([rows, cols], dtype)


@gluon.jit
def fill_buffer(
    DTYPE: gl.constexpr, ROWS: gl.constexpr, COLS: gl.constexpr, S: gl.constexpr
):
    """``ring_buffer`` of a lane a filled operand allocates."""
    SHAPE: gl.constexpr = [S, ROWS, COLS]  # pyrefly: ignore [bad-assignment]
    return gl.allocate_shared_memory(DTYPE, SHAPE, _fill_layout(DTYPE, ROWS, COLS))  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def fill_view(
    lane,
    DTYPE: gl.constexpr,
    ROWS: gl.constexpr,
    COLS: gl.constexpr,
    BOXES: gl.constexpr,
):
    """``ring_view`` of a filled operand."""
    SHAPE: gl.constexpr = [BOXES, ROWS, COLS]  # pyrefly: ignore [bad-assignment]
    return reinterpret(lane, DTYPE, SHAPE, _fill_layout(DTYPE, ROWS, COLS))  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def ring_fill(
    ring,
    full,
    empty,
    step,
    S: gl.constexpr,
    value,
    BOX: gl.constexpr,
    ARRIVALS: gl.constexpr,
):
    """The body's side of a filled operand: once the step's slot is free,
    ``value`` into it, fenced for the MMA's reads, then its group's ``ARRIVALS``
    on the full barrier (its producers only wait for the slot)."""
    s = step % S
    mbarrier.wait(empty.index(s), ((step // S) & 1) ^ 1)
    gluon_ops.slot_store(ring_index(ring, s, S, BOX), value)  # pyrefly: ignore [bad-argument-count]
    fence_async_shared()
    mbarrier.arrive(full.index(s), count=ARRIVALS)


@gluon.jit
def ring_pass(full, empty, step, S: gl.constexpr, ARRIVALS: gl.constexpr):
    """The body's step of a channel it fills an operand of, at a step it fills
    nothing of: it waits for the slot, as the channel's producers do at every
    step, and arrives for its filled groups (``ARRIVALS``, in place of their
    stand-in producer), so the MMA frees no slot of the channel ahead of it and
    it stays within a phase of the MMA's frees: no parity wait of its can
    alias."""
    s = step % S
    mbarrier.wait(empty.index(s), ((step // S) & 1) ^ 1)
    mbarrier.arrive(full.index(s), count=ARRIVALS)


# A held operand (``RingLowering._hold``): a computed operand of an MMA-partition
# dot that its loop does not vary, stored once ahead of the loop.


@gluon.jit
def hold_fill(buffer, ready, free, count, value):
    """The body's side: once the MMAs reading the previous instance completed,
    ``value`` into the buffer, fenced for the MMAs' reads."""
    mbarrier.wait(free.index(0), (count & 1) ^ 1)
    gluon_ops.slot_store(buffer.index(0), value)
    fence_async_shared()
    mbarrier.arrive(ready.index(0))


@gluon.jit
def hold_wait(buffer, ready, count):
    """The MMA side, ahead of the loop: the operand once the body stored it."""
    mbarrier.wait(ready.index(0), count & 1)
    return buffer.index(0)


@gluon.jit
def hold_free(free):
    """The MMA side, after the loop: free once the MMAs reading it complete."""
    tcgen05_commit(free.index(0))


@gluon.jit
def carry_store(buffer, value):
    """The body's side of a carried dot's step operand: ``value`` into its
    buffer (the MMAs reading the last one complete: ``gluon_ops.carry_take``),
    fenced for the MMAs' reads, which ``gluon_ops.carry_ready`` releases."""
    gluon_ops.slot_store(buffer.index(0), value)
    fence_async_shared()


# A tail (``cross_loop_tmem_prefetch``): a K loop's last steps read operand A from
# tensor memory, filled through the ring's slots by steps of their own.


@gluon.jit
def tail_buffers(desc, B: gl.constexpr, ROWS: gl.constexpr, COLS: gl.constexpr):
    """``B`` tensor-memory tiles of ``desc``'s 16-bit [``ROWS``, ``COLS``] boxes
    (unit dims dropped), two to a column."""
    layout: gl.constexpr = TensorMemoryLayout([ROWS, COLS], col_stride=1)  # pyrefly: ignore [bad-argument-type, bad-assignment]
    return allocate_tensor_memory(desc.dtype, [B, ROWS, COLS], layout)


@gluon.jit
def tail_fill(slot, empty, step, S: gl.constexpr, tiles, index):
    """MMA side of a fill step: its slot into tile ``index`` (``tcgen05.cp``),
    freeing the slot.  The tail MMAs after the fill read the tiles without a
    wait: PTX ISA 9.3 (that of ptxas 13.3, Triton 3.8's), "Pipelined tcgen05
    Instructions", pipelines ``tcgen05.cp`` -> ``tcgen05.mma`` issued by one
    warp.  It lists no ``tcgen05.mma`` -> ``tcgen05.cp`` pair (ISA 9.5 adds
    "mma (A and metadata reads) -> cp (writes)"), so the fill's first step
    waits until the partition's previous ring step is complete: the commit
    releasing that step's slot tracks every tcgen05 operation the warp issued
    before it, so the MMAs that read the tiles earlier (a previous task's
    tail, or that of an earlier loop sharing the buffer) are done.  Every MMA
    channel step is released that way (``tmem_dot``, ``tmem_dot_scaled``,
    a fill step's commit below)."""
    if index == 0:
        gluon_ops.mma_wait(empty, step, S)
    ROWS: gl.constexpr = tiles.shape[1]
    WORDS: gl.constexpr = tiles.shape[2] // 2
    words = reinterpret(slot, gl.uint32, [ROWS, WORDS], _word_slots(slot.layout))  # pyrefly: ignore [bad-argument-count]
    layout: gl.constexpr = TensorMemoryLayout([ROWS, WORDS], col_stride=1)  # pyrefly: ignore [bad-argument-type, bad-assignment]
    tile = reinterpret(tiles.index(index), gl.uint32, [ROWS, WORDS], layout)  # pyrefly: ignore [bad-argument-count]
    tcgen05_copy(words, tile)
    tcgen05_commit(empty.index(step % S))


@gluon.jit
def ring_commit(empty, step, S: gl.constexpr):
    """Free the step's slot once every tcgen05 operation this thread issued
    completes: after the last of the MMAs reading a shared slot
    (``RingLowering._take_shared``), the others' completion with them."""
    tcgen05_commit(empty.index(step % S))


@gluon.jit
def ring_release(empty, step, S: gl.constexpr):
    """The body frees the step's slot once its reads of it landed in registers:
    the reads ahead of the producer's next TMA write."""
    fence_async_shared()
    mbarrier.arrive(empty.index(step % S))  # (an arrive syncs its warps first)


@gluon.jit
def ring_read(slot, empty, step, S: gl.constexpr, FREE: gl.constexpr = True):  # pyrefly: ignore [bad-function-definition]
    """A register read of the step's slot, which then frees it (``FREE``; else
    the step's dot does)."""
    value = slot.load(gluon_ops.vector_layout(slot.shape, slot.dtype, gl.num_warps()))
    if FREE:
        ring_release(empty, step, S)
    else:
        fence_async_shared()  # the read ahead of the producer's next TMA write
    return value


@gluon.jit
def ring_lane_read(
    lane,
    desc,
    ready,
    lane_step,
    LANE: gl.constexpr,
    BOX: gl.constexpr,
    N: gl.constexpr = 1,  # pyrefly: ignore [bad-function-definition]
):
    """The body's read of box ``BOX`` of a lane's entry ``lane_step``
    (``RingLowering._lane_read``), or of ``N`` consecutive boxes from it
    stacked along their first dimension (``_lane_stacks``: a layout they
    stack in), once its step's accumulator is ``ready``
    (``gluon_ops.acc_wait``): the MMA side waited for the step's full barrier,
    which the boxes landed on, before the MMA it committed.  (The take of the
    step's dot frees the entry, ``gluon_ops.acc_load``.)"""
    PER: gl.constexpr = lane.shape[0] // LANE
    if N == 1:
        boxes = lane.index((lane_step % LANE) * PER + BOX)
    else:
        SHAPE: gl.constexpr = desc.block_type.shape
        VIEW: gl.constexpr = [LANE, PER * SHAPE[0]] + SHAPE[1:]  # noqa: RUF005
        entry = reinterpret(lane, desc.dtype, VIEW, desc.layout).index(lane_step % LANE)  # pyrefly: ignore [bad-argument-count]
        boxes = entry.slice(BOX * SHAPE[0], N * SHAPE[0])
    return boxes.load(gluon_ops.vector_layout(boxes.shape, boxes.dtype, gl.num_warps()))


# The task channel: one partition claims the tickets, the others take each.


@gluon.jit
def task_buffer(S: gl.constexpr):
    layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])  # pyrefly: ignore [bad-assignment]
    return gl.allocate_shared_memory(gl.uint64, [S, 1], layout)


@gluon.jit
def task_take(tasks, full, empty, step, S: gl.constexpr):
    """A consumer's ticket of the step, which frees the slot once read."""
    mbarrier.wait(full.index(step % S), (step // S) & 1)
    return gl.max(ring_read(tasks.index(step % S), empty, step, S), axis=0)  # pyrefly: ignore [bad-argument-count]


@gluon.jit
def task_put(tasks, full, empty, step, S: gl.constexpr, ticket):
    """The claiming partition's side: publish the step's ticket, then wait for the
    next step's slot (every consumer took the ticket ``S`` steps before it)."""
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])  # pyrefly: ignore [bad-assignment]
    tasks.index(step % S).store(gl.full([1], ticket, ticket.dtype, layout))
    mbarrier.arrive(full.index(step % S))
    after = step + 1
    mbarrier.wait(empty.index(after % S), ((after // S) & 1) ^ 1)
    return ticket


@gluon.jit
def task_pace(empty, step, S: gl.constexpr, idle):
    """The claiming partition's side, before its next claim: once it issued no
    ring step for the ticket before (``idle``: a light root's task), wait until
    every consumer took that ticket, so its worker binds the next one only as it
    starts this one."""
    if idle:
        before = step - 1
        mbarrier.wait(empty.index(before % S), (before // S) & 1)


# Asynchronous releases: a ring kernel's body posts each keyed peer release's
# counter word on a ring a one-warp publisher partition drains, so the
# release's system fence stalls the publisher, not the body.  The body's last
# post is the end word, right after its last keyed release: it stops the
# publisher, which retires while the body finishes.
RELEASE_END = gl.constexpr(1 << 62)


@gluon.jit
def release_count():
    """The count of the body's posts the publisher reads, zero at launch
    (shared memory keeps an earlier CTA's or launch's words)."""
    count = task_buffer(1)  # pyrefly: ignore [bad-argument-type]
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])  # pyrefly: ignore [bad-assignment]
    count.index(0).store(gl.full([1], 0, gl.uint64, layout))
    return count


@gluon.jit
def release_post(words, full, empty, count, step, S: gl.constexpr, word):
    """The body's side of a keyed peer release, after its stores' drain and
    its CTA barrier: the counter ``word`` the publisher adds 1 to on every
    rank (``publish_releases``).  Returns the next step."""
    mbarrier.wait(empty.index(step % S), ((step // S) & 1) ^ 1)
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])  # pyrefly: ignore [bad-assignment]
    words.index(step % S).store(gl.full([1], word, gl.uint64, layout))
    mbarrier.arrive(full.index(step % S))  # (an arrive syncs its warps first)
    after = step + 1
    count.index(0).store(gl.full([1], after.to(gl.uint64), gl.uint64, layout))
    return after


@gluon.jit
def _shared_word(buffer, index):
    slot = buffer.index(index)
    value = slot.load(gluon_ops.vector_layout(slot.shape, slot.dtype, gl.num_warps()))
    return gl.max(value, axis=0)


@gluon.jit
def publish_releases(
    ptrs,
    words,
    full,
    empty,
    count,
    S: gl.constexpr,
    WORLD: gl.constexpr,
    LANES: gl.constexpr,
):
    """The publisher partition: each wake takes every post since the last
    (the ring's full barriers, at CTA scope, acquire them), then one system
    fence and a relaxed add on every rank per counter word, each a release
    of every store the body made before posting it (release cumulativity:
    the body's CTA barrier, then the ring's barriers); until the end word (a
    batch of it alone releases nothing: no fence)."""
    step = 0
    live = 1
    while live != 0:
        mbarrier.wait(full.index(step % S), (step // S) & 1)  # pyrefly: ignore [unsupported-operation]
        posted = _shared_word(count, 0).to(gl.int32)  # pyrefly: ignore [missing-attribute]
        end = gl.minimum(gl.maximum(posted, step + 1), step + S)
        i = step + 1
        while i < end:
            mbarrier.wait(full.index(i % S), (i // S) & 1)  # pyrefly: ignore [unsupported-operation]
            i = i + 1
        # A batch of the end word alone (the last post) releases nothing: no
        # fence.
        if (end - step > 1) | (_shared_word(words, step % S) != RELEASE_END):  # pyrefly: ignore [unsupported-operation]
            gl.inline_asm_elementwise(
                "fence.acq_rel.sys; mov.u32 $0, $1;",
                "=r,r",
                [end],
                dtype=gl.int32,
                is_pure=False,
                pack=1,
            )
        i = step
        while i < end:
            word = _shared_word(words, i % S)  # pyrefly: ignore [unsupported-operation]
            if word == RELEASE_END:
                live = 0
            else:
                offset = word.to(gl.int64)  # pyrefly: ignore [missing-attribute]
                dist_utils._add_on_every_rank(ptrs, offset, WORLD, LANES, "relaxed")  # pyrefly: ignore [bad-argument-type]
            mbarrier.arrive(empty.index(i % S))  # pyrefly: ignore [unsupported-operation]
            i = i + 1
        step = end


# ---- the lowering ------------------------------------------------------------

_DEPTH_NAME = "S"  # a channel's depth (num_stages): _channel(_DEPTH_NAME, c)
_TAIL_KEY = "cross_loop_tmem_prefetch"
# Gating groups, one producer each: weights stream ungated; activations earlier
# roots write stream after the body's waits.
_UNGATED, _GATED = 0, 1
_ACC_DEPTH = 2
# The classes of the dots the MMA partition issues (``RingLowering._issue_class``).
_RESIDENT, _PER_STEP, _CARRIED = 1, 2, 3
# Gated producers polling tagged words (round-trip bound): each fills every
# _TAGGED_POLLERS-th tagged step.
_TAGGED_POLLERS = 2
_TMEM_COLUMNS = cast("int", _B200.TMEM_COLUMN_BUDGET)


@dataclasses.dataclass(frozen=True)
class _Nested:
    """Tensor memory a dot allocates in its root's code (``tile``: rows and
    32-bit columns), which Triton's allocator holds only while it is live:
    across the loop it is allocated around (``loop``, a graph id), else at its
    ``dot`` alone; ``chain`` is the dot's graph and those around it, innermost
    first.  ``mma``: the MMA partition's (it runs beside the body's)."""

    tile: tuple[int, int]
    dot: torch.fx.Node
    chain: tuple[int, ...]
    loop: int | None
    mma: bool = False


def _tmem_peak(captures: list[tuple[int, int]], nested: Iterable[_Nested]) -> int:
    """Tensor-memory columns of ``captures`` (live for the whole kernel) and the
    most of ``nested`` live at once: in a partition, those live at a dot (the
    ones allocated around a loop holding it, and the dot's own); the body's and
    the MMA partition's at once (concurrent partitions)."""

    def live(entries: list[_Nested]) -> list[list[_Nested]]:
        return [
            [
                e
                for e in entries
                if e.dot is at.dot or (e.loop is not None and e.loop in at.chain)
            ]
            for at in entries
        ] or [[]]

    entries = list(nested)
    return max(
        _tmem_columns([*captures, *(e.tile for e in (*body, *mma))])
        for body in live([e for e in entries if not e.mma])
        for mma in live([e for e in entries if e.mma])
    )


# Calls of a dot's MMA side: on its channels, and on its accumulator ring and
# held operands.
_ACC_CALLS = frozenset(
    ["acc_claim", "acc_slot", "acc_commit", "hold_wait", "hold_free", "carry_claim"]
)
_MMA_CALLS = (
    frozenset(
        ["ring_acquire", "ring_commit", "tmem_dot", "tmem_dot_scaled", "tail_fill"]
    )
    | _ACC_CALLS
)
# Views of a slot's shared memory (a stacked operand's step view, a reshape or
# permute of it): they compute a descriptor and write nothing.
_SLOT_VIEW_CALLS = frozenset(
    ["ring_stack", "view_reshape", "view_permute", "view_dtype"]
)


# Worker floors: the budget a worker's warpgroup starts from, by what it holds.
# One warp issues copies and MMAs from scalars (setmaxnreg's minimum); a wider
# producer holds tiles, an MMA side storing tensors their fragments too, and a
# tagged poller its words across a round trip: what it takes uncapped (99 in
# the Muse TP4 sliding-window layer).  Below that ptxas fits it by spilling the
# values the kernel's entry keeps live in every partition, which the body
# reloads in its loops.
_PRODUCER_FLOOR, _STORING_FLOOR, _POLLER_FLOOR = 40, 48, 104


def _cta_warps(body_warps: int, workers: list[tuple[int, bool]]) -> int:
    """A CTA's warps: the body's and the workers' (Triton's AllocateWarpGroups
    pads them to warpgroups)."""
    return body_warps + 4 * -(-sum(w for w, _ in workers) // 4)


def _maxnreg(body_warps: int, workers: list[tuple[int, bool]], ctas: int = 1) -> int:
    """Triton's AllocateWarpGroups registers a thread: a CTA's share of the
    register file with ``ctas`` resident a SM (a persistent grid's)."""
    return 65536 // ctas // _cta_warps(body_warps, workers) // 32 // 8 * 8


def _pieces(warps: int) -> list[int]:
    """``warps`` in power-of-two pieces of at most a warpgroup, the widest first:
    AllocateWarpGroups' padding."""
    pieces: list[int] = []
    while warps:
        pieces.append(min(4, 1 << (warps.bit_length() - 1)))
        warps -= pieces[-1]
    return pieces


def _warpgroups(body_warps: int, warps: list[int]) -> list[list[int]]:
    """The partitions (indices of their ``warps``) in each warpgroup: Triton's
    AllocateWarpGroups places them most warps first (equal counts in the given
    order) after the body's ``body_warps``, a warpgroup every 4 warps."""
    start, groups = body_warps, []
    for i in sorted(range(len(warps)), key=lambda i: -warps[i]):
        if start % 4 == 0:
            groups.append([])
        groups[-1].append(i)
        start += warps[i]
    return groups


def _body_registers(
    body_warps: int,
    workers: list[tuple[int, bool]],
    registers: list[int],
    ctas: int = 1,
    cap: int | None = MAX_REGISTERS,
) -> int:
    """The registers Triton's AllocateWarpGroups leaves the body beside ``workers``
    ((warps, MMA side storing tensors)) of ``registers``: warpgroups at their
    widest budget (every partition of one runs at it: setmaxnreg is a
    warpgroup's), the body the rest (up to ``cap``, setmaxnreg's maximum).
    The padding to warpgroups holds Triton's 16 registers."""
    warps = [w for w, _ in workers]
    pads = _pieces(_cta_warps(0, workers) - sum(warps))
    padded = [*zip(warps, registers, strict=True), *((w, 16) for w in pads)]
    maxnreg = _maxnreg(body_warps, workers, ctas)
    left = maxnreg * body_warps
    for group in _warpgroups(body_warps, [w for w, _ in padded]):
        r = max(-(-max(padded[i][1], MIN_REGISTERS) // 8) * 8 for i in group)
        left += (maxnreg - r) * sum(padded[i][0] for i in group)
    body = left // body_warps // 8 * 8
    return body if cap is None else min(body, cap)


def _floor(stores: bool, polls: bool, tensors: bool) -> int:
    """A worker's floor (``_PRODUCER_FLOOR``): a tagged poller's, a scalar-only
    worker's (the warp rule's one-warp workers), an MMA side's storing tensors,
    or a producer's holding tensors (on one warp too: the publisher's donor,
    ``_publisher_warp``)."""
    if polls:
        return _POLLER_FLOOR
    if not (stores or tensors):
        return MIN_REGISTERS
    return _STORING_FLOOR if stores else _PRODUCER_FLOOR


def _publisher_warp(
    workers: list[tuple[int, bool]], roles: list[str], polls: list[bool]
) -> int | None:
    """The warp the publisher of the keyed peer releases runs on, never a
    warpgroup more: the CTA's padding warp (its workers' warps short of whole
    warpgroups: None), else the gated producer's second warp (its index: it
    runs on one of its two, polling no tagged words); else none
    (``RingFallback`` "releases": the kernel regenerates with the releases
    inline, its warps and registers as they were)."""
    if sum(w for w, _ in workers) % 4:
        return None
    gated = f"producer{_GATED}"
    if gated not in roles:
        why = "there is no gated producer"
    else:
        donor = roles.index(gated)
        if workers[donor][0] == 2 and not polls[donor]:
            return donor
        why = f"the gated producer runs on {workers[donor][0]} warp(s)"
        if polls[donor]:
            why += " polling tagged words"
    raise RingFallback(
        "the publisher takes the CTA's padding warp, else the gated producer's "
        "second warp (of 2, polling no tagged words); here the workers' warps "
        f"{[w for w, _ in workers]} fill whole warpgroups and {why}",
        "releases",
    )


def _allocate(
    body_warps: int,
    workers: list[tuple[int, bool]],
    floors: list[int],
    pinned: list[bool],
    ctas: int = 1,
) -> tuple[list[int], list[int], int]:
    """The register allocation of a ring kernel: the workers' order
    in ``gl.warp_specialize``, their budgets and the body's.  Triton's
    AllocateWarpGroups packs the workers into warpgroups (``_warpgroups``) and
    runs each at its members' highest budget.  Each warpgroup starts at its
    members' highest floor (a pinned worker's: its hand-set budget), in the
    order within each warp count that leaves the body the most.  The body (the
    default partition) takes what the warpgroups leave up to ``MAX_REGISTERS``.
    While the body keeps ``MAX_REGISTERS``, the lowest-budget warpgroup without
    a pin grows by 8: past the cap the body leaves the rest of the file unused,
    and a worker at setmaxnreg's minimum spills what it keeps live (the values
    the kernel's entry computes stay live in every partition)."""

    def share(order: list[int], regs: list[int]) -> int:
        ordered = [workers[i] for i in order]
        return _body_registers(body_warps, ordered, regs, ctas, None)

    # Workers of equal warps in any order (AllocateWarpGroups keeps the given
    # one: its ``llvm::sort`` is not stable but keeps a few elements in
    # place); ``max`` keeps the first on a tie: highest floor first.
    classes = [
        sorted(
            (i for i, (w, _) in enumerate(workers) if w == warps),
            key=lambda i: -floors[i],
        )
        for warps in sorted({w for w, _ in workers}, reverse=True)
    ]
    order = max(
        (
            [i for group in perm for i in group]
            for perm in itertools.product(*(itertools.permutations(c) for c in classes))
        ),
        key=lambda o: share(o, [floors[i] for i in o]),
    )
    regs = [floors[i] for i in order]
    groups = _warpgroups(body_warps, [workers[i][0] for i in order])
    for group in groups:
        for i in group:
            regs[i] = max(regs[j] for j in group)
    fixed = {i for i, o in enumerate(order) if pinned[o]}
    growing = [g for g in groups if not fixed & set(g)]
    while True:
        for group in sorted(growing, key=lambda g: regs[g[0]]):
            more = [r + 8 * (i in group) for i, r in enumerate(regs)]
            if more[group[0]] <= MAX_REGISTERS <= share(order, more):
                regs = more
                break
        else:
            break
    body = min(share(order, regs), MAX_REGISTERS)
    return order, regs, body


def _decorate(fn: ast.FunctionDef, option: str, value: int) -> None:
    """``fn``'s native kernel decorator (its last) with keyword ``option``."""
    native = fn.decorator_list[-1]
    if not isinstance(native, ast.Call):
        native = fn.decorator_list[-1] = create(
            ast.Call, func=native, args=[], keywords=[]
        )
    native.keywords.append(create(ast.keyword, arg=option, value=ast.Constant(value)))


def _channel(name: str, channel: int) -> str:
    """A channel's ``full`` / ``empty`` / ``step`` / depth ``S`` (or ``pace`` /
    ``paced`` / ``run``)."""
    return f"_helion_ring_{name}{channel}"


def _link(dot: int, group: int, name: str) -> str:
    """The body's name for a link of ``dot``'s ``group`` operands (resolved by ``emit``)."""
    return f"_helion_ring_{name}_{dot}_{group}"


def _links(dot: int, group: int, *names: str) -> str:
    return ", ".join(_link(dot, group, name) for name in names)


def _ring_skip(dot: int, group: int, owner: int, arrive: bool) -> ast.stmt:
    """``group``'s producers' skip of ``dot``'s step (``ring_skip``), its
    bytes counted under ``owner``'s; not ``arrive``: it only waits."""
    links = _links(dot, group, "full", "empty", "step", "depth")
    waits = "" if arrive else ", False"
    skip = statement_from_string(
        f"{ALIAS}.ring_skip({links}, {_link(dot, owner, 'bytes')}{waits})"
    )
    skip._plan = gluon_ops.RingOp("skip", step=dot, group=group)  # pyrefly: ignore [missing-attribute]
    return skip


# The task channel: the weight producer claims each task once it issued the
# previous one's loads, else a claimer partition claims one task ahead.
_TASKS, _TASK_FULL, _TASK_EMPTY, _TASK_STEP = (
    f"_helion_task{k}" for k in ("s", "_full", "_empty", "_step")
)
_TASK_DEPTH = "_helion_task_S"
# The claiming producer's ring steps when it put its last ticket (``task_pace``).
_TASK_MARK = "_helion_task_mark"
# The ring of asynchronous releases (``release_post``): its counter
# words, barriers, count of posts and the body's step, ``_RELEASE_DEPTH`` posts.
_RELEASE_WORDS, _RELEASE_FULL, _RELEASE_EMPTY, _RELEASE_COUNT, _RELEASE_STEP = (
    f"_helion_release{k}" for k in ("_words", "_full", "_empty", "_count", "_step")
)
_RELEASE_S = "_helion_release_S"
_RELEASE_DEPTH = 32


def _acc(index: int) -> tuple[str, ...]:
    """Buffers, full and empty barriers and tile counter of accumulator ring."""
    return tuple(f"_helion_acc{k}{index}" for k in ("", "_full", "_empty", "_tile"))


def _acc_wait(df: DeviceFunction, args: str) -> tuple[str, ast.stmt]:
    """A split take's wait (``acc_take`` into ``acc_wait`` and ``acc_load``,
    ``_acc_load``) for accumulator tiles ``args`` (``acc_wait``'s): its
    result's name and statement."""
    ready = df.new_var("acc_ready")
    wait = gluon_ops.waiting(
        f"{gluon_ops.ALIAS}.acc_wait({args})", gluon_ops.WaitRecord()
    )
    return ready, statement_from_string(f"{ready} = {{call}}", call=wait)


def _acc_load(take: ast.Call, args: list[ast.expr]) -> None:
    """``take`` (``acc_take``) as its split's load, ``acc_load`` of ``args``
    (``_acc_wait``): a blocking wait whose counter steps next."""
    cast("ast.Attribute", take.func).attr = "acc_load"
    take.args = args
    take._plan = gluon_ops.WaitRecord(blocking=True, counter=2)  # pyrefly: ignore [missing-attribute]


def _held(index: int) -> tuple[str, ...]:
    """Buffer, ready and free barriers and instance counter of a held operand."""
    return tuple(f"_helion_hold{k}{index}" for k in ("", "_ready", "_free", "_count"))


def _carry(index: int) -> tuple[str, ...]:
    """Tensor memory, ready and done barriers and step counter of a carried
    accumulator (``gluon_ops.carry_ready``)."""
    return tuple(f"_helion_carry{k}{index}" for k in ("", "_ready", "_done", "_count"))


def _operand(index: int) -> str:
    """Buffer of an operand the body stores beside a carried accumulator."""
    return f"_helion_carry_operand{index}"


def _computes(node: torch.fx.Node) -> bool:
    """Whether an FX node only computes a value (an ATen op writing nothing, an
    item of a tuple, a subscript): ``_place_lane_reads`` may move it."""
    target = node.target
    if target in (operator.getitem, view_ops.subscript):
        return True
    return isinstance(target, torch._ops.OpOverload) and not target._schema.is_mutable


@dataclasses.dataclass
class _Site:
    dot: int
    group: int
    # None for a filled operand (``RingLowering._fill``): the body stores it.
    descriptor: TensorDescriptorArg | None
    # The body's name for the site's ring buffer (resolved by ``emit``).
    name: str
    # The slot's shared-memory bytes: its box's times ``SlotLayout.expansion``.
    nbytes: int
    slot_type: tuple[torch.dtype, tuple[int, ...], SlotLayout]
    # A tagged operand's ``ring_put_tagged`` geometry (ROWS, ROW_WORDS, WORDS,
    # PRESENCE, CHUNK, CHUNKS), else None: a TMA copy.
    tagged: tuple[int, ...] | None = None
    # A row gather's row count (``RingLowering.codegen_load``), else 0.
    gather: int = 0
    # A box of a stacked operand (``gluon_ops.stack_of``): its stack's name, the
    # box's index there and the count (``_lanes`` keeps them consecutive), else
    # None.
    stack: tuple[str, int, int] | None = None
    # A register read riding its MMA step (``RingLowering._lane_read``): its box
    # lands in its channel's lane, not the step's slot.
    lane: bool = False

    @property
    def tx_bytes(self) -> int:
        """The bytes a TMA copy of the site completes on its full barrier (its
        expect): the box's, half a padded slot's."""
        return self.nbytes // self.slot_type[2].expansion

    @property
    def tile(self) -> tuple[object, ...]:
        """The slot's dtype and its box's last two dims, unit dims dropped (a
        chunked view's [128, 1, 64] box holds a [128, 64] tile)."""
        dims = [d for d in self.slot_type[1] if d != 1]
        return (self.slot_type[0], *[1, 1, *dims][-2:])

    @property
    def lane_type(self) -> tuple[str, str]:
        """The lane helpers (``ring_*`` / ``fill_*``) and their leading arguments
        that type the slot: its descriptor, or a filled one's dtype and box."""
        if self.descriptor is not None and self.gather:
            return "gather", f"{self.descriptor.name}, {self.gather}"
        if self.descriptor is not None:
            return "ring", self.descriptor.name
        dtype = CompileEnvironment.current().backend.dtype_str(self.slot_type[0])
        return "fill", ", ".join([dtype, *map(str, self.slot_type[1])])


@dataclasses.dataclass
class _Share:
    """A shared slot (``RingLowering._take_shared``): the step its first reader
    took it in (``dot``), the slot, the step's number captured at the take
    (``taken``: the counter moves on with the first reader's dot), its first
    reader, the readers seen, and the steps opened by the take's."""

    load: torch.fx.Node
    dot: int
    slot: str
    taken: str
    first: torch.fx.Node
    seen: set[torch.fx.Node]
    opened: int


@dataclasses.dataclass(eq=False)
class _Tail:
    """A K loop whose last ``tiles`` steps read operand A (an ungated slot) from
    tensor memory (``cross_loop_tmem_prefetch``): A's load (its site's key), the
    slot its acquire names (the body is rewritten after codegen: names identify),
    and the loop's offsets (``start`` + i * ``stride``, ``trip`` steps)."""

    load: torch.fx.Node
    slot: str
    start: int
    stride: int
    trip: int
    block_id: int
    tiles: int
    # True (the deprecated pre-count entry): as many as fit, resolved per buffer in
    # ``_emit_tails`` (``tiles`` holds the trip until then).
    fit: bool = False


@dataclasses.dataclass
class _ScaleSlots:
    """The block-scale buffers a channel's scaled dots share by channel step
    (``gluon_ops.slot_scales``): their name, the first shape's rows and columns'
    bytes (a shape of the same storage views them), the channel's depth link (a
    dot reads it: ``depth`` slots) and each dot's (the dot, the tensor memory
    of scales it would allocate itself)."""

    name: str
    rows: int
    cols: int
    depth: str
    dots: list[tuple[torch.fx.Node, tuple[int, int]]] = dataclasses.field(
        default_factory=list
    )


def _thread_slots(df: DeviceFunction, ctas: int, workers: int) -> None:
    """RingFallback unless ``ctas`` CTAs a SM of the body and ``workers`` warps
    beside it fit a CTA's 32 warps and the SM's thread slots."""
    warps = _cta_warps(df.config.num_warps, [(workers, False)])
    device = CompileEnvironment.current().device
    slots = torch.cuda.get_device_properties(device).max_threads_per_multi_processor
    if warps > 32 or 32 * ctas * warps > slots:
        raise RingFallback(
            f"the ring: {ctas} CTAs a SM of {32 * warps} threads exceed a CTA's "
            "32 warps or the SM's thread slots"
        )


@dataclasses.dataclass
class _Region:
    """The kernel's warp-specialized region (``RingLowering._region``): its
    body, partitions with their workers' (warps, MMA side storing tensors) and
    roles (``producer{group}[_{poller}]``, ``mma``, ``claimer``, ``publisher``)
    and whether each computes tensor values, the shell's
    allocations, the region's arguments after the kernel's (its buffers and
    barriers), the names its body returns, its module constants and the shell's
    arguments."""

    body: ast.FunctionDef
    partitions: list[ast.FunctionDef]
    workers: list[tuple[int, bool]]
    roles: list[str]
    tensors: list[bool]
    setup: list[str]
    extra: list[str]
    returns: list[str]
    constants: list[tuple[str, object]]
    shell_arguments: ast.arguments

    def worker_warps(self) -> int:
        """The warps of its workers."""
        return sum(w for w, _ in self.workers)

    def registers(
        self, df: DeviceFunction, manual: list[int] | None
    ) -> tuple[list[ast.FunctionDef], list[tuple[int, bool]], list[int], int]:
        """The region's functions (the default partition first: the body; its
        workers in ``_allocate``'s order), their workers and budgets
        (``manual``: ``worker_registers``, pinned) and the launch's maxnreg."""
        partitions = list(self.partitions)
        workers, roles = self.workers, self.roles
        # A persistent grid of ``num_sm_multiplier`` CTAs a SM keeps them
        # resident: each takes its share of the register file (the launch's
        # ``maxnreg``).
        ctas = df.config.num_sm_multiplier
        _thread_slots(df, ctas, self.worker_warps())
        polls = [bool(_ring_calls(p, "tagged_load")) for p in partitions]
        floors = [
            _floor(s, p, t)
            for (_, s), p, t in zip(workers, polls, self.tensors, strict=True)
        ]
        body_warps = df.config.num_warps
        pinned = [False] * len(workers)
        order, regs, body = _allocate(body_warps, workers, floors, pinned, ctas)
        if any(polls) and body < MAX_REGISTERS:
            # Tagged pollers only beside a body they leave its cap (the rule's
            # call, also under hand-set budgets).
            raise TaggedRefusal(
                f"tagged pollers at {_POLLER_FLOOR} registers would take the "
                f"body's ({body} left)"
            )
        if manual is not None:
            if len(manual) != len(self.partitions):
                names = ", ".join(p.name for p in self.partitions)
                raise exc.InvalidConfig(
                    f"worker_registers has {len(manual)} values for "
                    f"{len(self.partitions)} workers ({names})"
                )
            floors, pinned = list(manual), [True] * len(workers)
            order, regs, body = _allocate(body_warps, workers, floors, pinned, ctas)
        partitions, workers, roles = (
            [partitions[i] for i in order],
            [workers[i] for i in order],
            [roles[i] for i in order],
        )
        if body < MIN_REGISTERS:
            # Triton's AllocateWarpGroups would drop every setmaxnreg silently.
            if manual is not None:
                raise exc.InvalidConfig(
                    f"worker_registers {manual} leave the body "
                    f"{MIN_REGISTERS - body} registers a thread short of "
                    f"setmaxnreg's minimum of {MIN_REGISTERS} ({ctas} CTAs a SM)"
                )
            raise RingFallback(
                f"the ring: {ctas} CTAs a SM leave the body {body} registers "
                f"a thread beside workers of {regs}"
            )
        maxnreg = _maxnreg(body_warps, workers, ctas)
        if _move_prefetch_code(
            self.body,
            partitions,
            workers,
            roles.index("mma") if "mma" in roles else None,
        ):
            # The moved call is inline assembly, which names no module, and
            # calls a function that only the compiler hook defines: the
            # source imports the module that installs the hook, for every
            # process that loads it without rendering it (a benchmark
            # worker, a saved source run on its own).
            # (the line a source gets that reads the module's name)
            df.codegen.ensure_module_statements(
                CompileEnvironment.current().backend.library_imports[
                    "helion_prefetch_code"
                ]
            )
        return [self.body, *partitions], workers, regs, maxnreg


class RingLowering:
    """Per-kernel ring state: the sites found while lowering the body, and the ring
    kernel built around the body."""

    def __init__(self, device_function: DeviceFunction) -> None:
        self.device_function = device_function
        self.depth = ring_depth(device_function.config.config, "gluon")
        # By load node, or (load, dot) for a deferred operand's slot of a dot.
        # A tail's fill step is a dot of its own, keyed by its _Tail.
        self.sites: dict[object, _Site] = {}
        self.dots: dict[torch.fx.Node | _Tail, int] = {}
        # Dots with a slot acquired that have not issued yet (their step is
        # open), in acquire order.
        self.open: dict[torch.fx.Node, None] = {}
        # Per ring dot: whether it issues from the MMA partition.
        self.mma: dict[torch.fx.Node | _Tail, bool] = {}
        # (shape, ordinal in its task; a step group's dot: its group and place,
        # ``_step_groups``) -> accumulator ring.
        self.acc_rings: dict[tuple[tuple[int, ...], object], int] = {}
        # Each ring dot's root (``tmem_root``).
        self.dot_roots: dict[torch.fx.Node, int | None] = {}
        # Each ring dot's accumulator ring key.
        self.acc_keys: dict[torch.fx.Node, tuple[tuple[int, ...], object]] = {}
        # The MMA partition stores scales from registers (4-warp layouts).
        self.mma_tensors = False
        # The MMA-partition dots whose ring takes one accumulator a statement.
        self.per_step: set[torch.fx.Node] = set()
        # Held operands (``_hold``) by loop input, in order (each one's index,
        # ``_held``): their slots and (dtype, rows, columns).
        self.held: dict[torch.fx.Node, tuple[str, tuple[torch.dtype, int, int]]] = {}
        # Carried accumulators (``_CARRIED``): each one's index (``_carry``) and
        # shape by key (``_carry_key``), and the operands the body stores beside
        # them (index, ``_operand``; dtype, rows, columns, whether in tensor
        # memory) by key, dot in its chain and position.
        self.carries: dict[tuple[object, ...], tuple[int, int, int]] = {}
        self.carried: dict[
            tuple[object, ...], tuple[int, torch.dtype, int, int, bool]
        ] = {}
        # Tensor memory the dots allocate in their roots' code (``nested_tmem``):
        # the dots outside the ring, and the block scales of those without a
        # channel's buffers.  Triton's liveness-based allocator gives columns to
        # each only while it is live, beside the accumulator rings every root
        # keeps (``_tmem_peak``).
        self.nested: list[_Nested] = []
        # The block-scale buffers a channel's scaled dots share by channel step,
        # by (issuing partition = channel, scale position, dtype,
        # ``gluon_ops.scale_storage``).  The ring allocates them for the whole
        # kernel beside the accumulator rings, which take tensor memory first
        # (every root's charge, not one root's): ``scale_buffers`` each, a buffer
        # per slot unless tensor memory runs short (``_emit_scale_buffers``).
        self.scale_slots: dict[tuple[bool, int, torch.dtype, int], _ScaleSlots] = {}
        self.scale_buffers = 0
        # Each ring load's resolved eviction policy (``codegen_load``), by node.
        self.eviction: dict[torch.fx.Node, ast.AST | None] = {}
        # An operand of several dots (each acquires its own slot), by name.
        self.deferred: dict[
            str,
            tuple[
                torch.fx.Node,
                torch.Tensor,
                BlockedSubscriptIndexing | _RowGather,
                int,
                SlotLayout,
            ],
        ] = {}
        # An operand several dots read in one slot (``_take_shared``), by its
        # deferred name: its readers and its state once its first reader took
        # it (its step holds the slot); each dot's shared slots as a later
        # reader.
        self.shared: dict[str, frozenset[torch.fx.Node]] = {}
        self.shares: dict[str, _Share] = {}
        self.share_reads: dict[torch.fx.Node, list[str]] = {}
        # Each site's last acquired slot; the tails, and the enabled loops whose
        # dot reached ``_tail`` (each takes a tail or logs why not).
        self.acquires: dict[object, str] = {}
        # The steps of dots a register read joined (``_register_read``).
        self.joined: set[int] = set()
        # The ring dots below tcgen05's floor: the body reads their slots and
        # issues mma.sync (``_ring_register_dot``).
        self.register_dots: set[torch.fx.Node] = set()
        self.tails: list[_Tail] = []
        self.tail_loops: set[int] = set()
        # Set once the body's dots hold their accumulator rings (``emit``): until
        # then a ring another dot may still share counts at _ACC_DEPTH
        # (``_acc_depth``), so sharing never grows one past the ledger.
        self.acc_keyed = False
        # The keyed peer releases the body posts (``release_post``): their
        # counters' table, ranks and lanes.
        self.releases: tuple[str, int, int] | None = None
        # A merged ring's dots' view arguments and tiles a claim takes.
        self.acc_views: dict[torch.fx.Node, tuple[str, str]] = {}
        # Stacked operands (``gluon_ops.stack_of``): each step's stack name and
        # its stacked slot once emitted, by (cat, step); a deferred box's
        # (cat, index, count), by its deferred name; a cat of deferred boxes,
        # by its placeholder name.
        self.stack_names: dict[tuple[torch.fx.Node, int], str] = {}
        self.stacked: dict[tuple[torch.fx.Node, int], str] = {}
        self.stack_parts: dict[str, tuple[torch.fx.Node, int, int]] = {}
        self.stack_values: dict[str, torch.fx.Node] = {}
        # Cats of lane reads read as one (``_lane_stack``): their boxes' sites,
        # which ``_lane_buffers`` numbers consecutively.
        self.lane_stacks: list[list[str]] = []
        self.lane_parts: set[torch.fx.Node] = set()

    # -- the body: ring sites and their consumers

    def codegen_load(
        self,
        state: CodegenState,
        tensor: torch.Tensor,
        subscript: list[object],
        extra_mask: ast.AST | None,
        strategy: IndexingStrategy,
        eviction_policy: ast.AST | None = None,
    ) -> SharedValue | ast.AST | None:
        """A ring acquire in place of an eligible load, else None; the load's
        resolved ``eviction_policy`` goes with each of its TMA copies
        (``DeviceFunction.record_tma_load``)."""
        node = state.fx_node
        if (
            node is None
            or extra_mask is not None
            or not isinstance(strategy, TensorDescriptorIndexingStrategy)
        ):
            return None
        if (uses := gluon_ops.dot_operands(node)) is None:
            return None
        # A box of a stacked operand: the tcgen05 dots its cat feeds read it
        # (any other dot reads the cat from registers).
        df = self.device_function
        if (stack := gluon_ops.stack_of(node)) is not None:
            uses = cast(
                "list[tuple[torch.fx.Node, int]]", gluon_ops.dot_operands(stack[0])
            )
            if not all(
                gluon_ops.tmem_dot_supported(df, d)
                and not gluon_ops.padded_k(d)
                and not gluon_ops.ring_register_dot_supported(df, d)
                for d, _ in uses
            ):
                stack, uses = None, []
        if uses and all(
            gluon_ops.ring_register_dot_supported(self.device_function, d)
            for d, _ in uses
        ):
            # A dot below tcgen05's floor reads its slots from the body (mma.sync).
            self.register_dots.update(d for d, _ in uses)
        elif uses and (
            # A tf32 MMA reads K-major operands only: a slot keeps the box's order.
            tensor.element_size() > 2
            or not all(
                gluon_ops.tmem_dot_supported(self.device_function, d)
                and not gluon_ops.padded_k(d)
                for d, _ in uses
            )
        ):
            log.info("the ring: %s feeds a register dot: a register read", node.name)
            uses = []
        # (A scale tcgen05.cp copies lands unswizzled: rows of any count.)
        unswizzled = bool(uses) and all(itertools.starmap(gluon_ops.copied_scale, uses))
        if not strategy.is_supported(state, tensor, subscript, unswizzled=unswizzled):
            return self._gather(state, node, tensor, subscript, uses, eviction_policy)
        if (group := self._group(node, tensor)) is None:
            return None
        if masks_contiguous_index_lanes(state, tensor, subscript, for_store=False):
            # A slot holds a whole box, with the tensor's data in the lanes
            # that the pointer path masks: the plain load keeps them at 0.
            return None
        indexing = BlockedSubscriptIndexing.create(
            state, tensor, subscript, for_descriptor=True
        )
        if indexing.broadcasts_tile and not indexing.pad_overshoot():
            # A size-1 dimension broadcast along a wider loop: no slot holds it.
            return None
        if tagged_access(state) is None and not whole_box_descriptor(
            state, indexing, subscript
        ):
            return None
        if stack is not None and (
            not uses or not self._stackable(state, tensor, indexing)
        ):
            # (Its cat joins the boxes in registers.)
            stack, uses = None, []
        if not uses:
            # Inside an open step, a register operand of its dot joins the step
            # (the dot frees it); another load stays plain.
            reached = gluon_ops.reaches(node)
            joined = next((d for d in self.open if d in reached), None)
            if joined is None and (partner := self._lane_partner(state, node)):
                # (A register read in the step of a dot the MMA side issues at
                # each step rides that step.)
                self.eviction[node] = eviction_policy
                return self._lane_read(state, node, tensor, indexing, group, partner)
            if self.open and joined is None:
                log.info("the ring: %s is read inside an open step", node.name)
                return None
            self.eviction[node] = eviction_policy
            return self._register_read(
                state,
                node,
                tensor,
                indexing,
                group,
                self._tagged(state, tensor, indexing, SlotLayout.SWIZZLED),
                joined,
            )
        block_shape = concrete_extents(indexing.block_shape)
        # A scale tcgen05.cp copies takes an unswizzled slot (as Triton's): whole
        # rows of a 16-byte multiple, at most one TMA box row (256 elements).
        swizzles = {SlotLayout(not gluon_ops.copied_scale(d, p)) for d, p in uses}
        if len(swizzles) > 1 or (
            swizzles == {SlotLayout.UNSWIZZLED}
            and (
                block_shape[-1] % (16 // tensor.element_size())
                or block_shape[-1] > CUDA_TENSOR_DESCRIPTOR_MAX_BLOCK_SIZE
            )
        ):
            return None
        (swizzle,) = swizzles
        if swizzle is SlotLayout.SWIZZLED and self._fp4_padded(
            state, node, tensor, indexing, subscript, uses
        ):
            swizzle = SlotLayout.FP4_PADDED
        tagged = self._tagged(state, tensor, indexing, swizzle)
        self.eviction[node] = eviction_policy
        # An operand of several dots, or loaded ahead of another dot than its
        # own, takes its slot at its dot: a site's step is its dot's.
        # Several dots share its slot (``_take_shared``) where they qualify.
        if len(uses) > 1 or _dot_between(node, uses[0][0]):
            if tagged is not None:
                return None
            readers = frozenset(d for d, _ in uses)
            slot = self.device_function.new_var("ring_deferred")
            self.deferred[slot] = (node, tensor, indexing, group, swizzle)
            if stack is not None:
                self.stack_parts[slot] = stack
            if self._shareable(node, readers):
                self.shared[slot] = readers
            descriptor = self._descriptor(tensor, indexing, swizzle)
        else:
            dot_index = self.dots.setdefault(uses[0][0], len(self.dots))
            self.open[uses[0][0]] = None
            slot, descriptor = self._acquire(
                state,
                node,
                tensor,
                indexing,
                dot_index,
                group,
                swizzle,
                tagged,
                stack,
            )
        value: ast.AST = expr_from_string(slot)
        if descriptor.permutation is not None:
            value = gluon_ops.permute(value, descriptor.inverse_permutation)
        if indexing.need_reshape(value):
            dims = state.tile_strategy.shape_dims(indexing.reshaped_size)
            value = gluon_ops.reshape(value, dims)
        return SharedValue(value)

    def _gather(
        self,
        state: CodegenState,
        node: torch.fx.Node,
        tensor: torch.Tensor,
        subscript: list[object],
        uses: list[tuple[torch.fx.Node, int]],
        eviction_policy: ast.AST | None,
    ) -> SharedValue | None:
        """A loaded-index ring load in place of a TMA row gather
        (``indexing_strategy._row_gather``) that tcgen05 dots read: its slot holds
        the gathered rows; the producer replays the rows' computation, its index
        loads (``gluon_ops.loaded_index``, any depth) among them, gated if
        another root writes the gathered tensor or an index one; None (a body
        gather) outside a warp-specialized loop (no producer issues for its root:
        ``ring_config_fields``' gathers), or if the rows read a value it cannot
        replay, or the gather's own root writes one of them."""
        if (
            not uses
            or tagged_access(state)
            # (mma.sync reads its slots from the body: a box's layout.)
            or any(d in self.register_dots for d, _ in uses)
            or not in_warp_specialized_loop(
                self.device_function, state.codegen, requested=True
            )
            or not isinstance(
                gather := _row_gather(state, tensor, subscript), _RowGather
            )
        ):
            return None
        index = gluon_ops.loaded_index(self.device_function, node)
        if index is not None and any(load in self.sites for load in index):
            # (The producer would replay a ring read of its slot.)
            log.info(
                "the ring: %s stays a body gather: an index is a ring load", node.name
            )
            return None
        groups = [self._group(node, tensor)]
        for load in index or ():
            source = cast("torch.fx.Node", load.args[0])
            groups.append(self._group(load, cast("torch.Tensor", source.meta["val"])))
        if index is None or None in groups:
            log.info(
                "the ring: %s stays a body gather: %s",
                node.name,
                "its rows read a value no producer replays"
                if index is None
                else "its root writes the gathered or an index tensor",
            )
            return None
        group = max(cast("list[int]", groups))
        swizzles = {SlotLayout(not gluon_ops.copied_scale(d, p)) for d, p in uses}
        if len(swizzles) > 1:
            return None
        (swizzle,) = swizzles
        self.eviction[node] = eviction_policy
        if len(uses) > 1 or _dot_between(node, uses[0][0]):
            readers = frozenset(d for d, _ in uses)
            slot = self.device_function.new_var("ring_deferred")
            self.deferred[slot] = (node, tensor, gather, group, swizzle)
            if self._shareable(node, readers):
                self.shared[slot] = readers
            self._descriptor(tensor, gather, swizzle)
        else:
            dot_index = self.dots.setdefault(uses[0][0], len(self.dots))
            self.open[uses[0][0]] = None
            slot, _ = self._acquire(
                state, node, tensor, gather, dot_index, group, swizzle
            )
        return SharedValue(expr_from_string(slot))

    def _lane_partner(
        self, state: CodegenState, node: torch.fx.Node
    ) -> torch.fx.Node | None:
        """The dot whose step a register read ``node`` rides (``_lane_read``):
        the next dot of its graph, if the MMA partition issues it at each step
        (``_PER_STEP``: the body takes its accumulator each step) and no nested
        loop or branch comes between; else None.  The read must not feed the
        dot, and what computes on it ahead of the dot only computes (no memory
        access, branch or dot): ``_place_lane_reads`` moves that after the
        step's wait for its accumulator.  None in a loop issuing a carried dot
        too, whose fresh dots the MMA side issues a step ahead
        (``_rotate_loop``): their reads keep steps of their own."""
        if "lanes" in CompileEnvironment.current().ring_off or tagged_access(state):
            return None
        nodes = list(node.graph.nodes)
        after = nodes[nodes.index(node) + 1 :]
        seen, todo = {node}, [node]
        while todo:
            for user in todo.pop().users:
                if user not in seen:
                    seen.add(user)
                    todo.append(user)
        cg = types.SimpleNamespace(cg=state.codegen)
        if any(
            gluon_ops.is_dot(other)
            and self._issue_class(cast("GraphInterpreter", cg), other) == _CARRIED
            for other in nodes
        ):
            return None
        for other in after:
            if gluon_ops.is_dot(other):
                if (
                    other in seen
                    or self._issue_class(cast("GraphInterpreter", cg), other)
                    != _PER_STEP
                ):
                    return None
                return other
            if other.op == "call_function" and (
                other.target in (_if, _while_loop) or is_for_loop_target(other.target)
            ):
                return None
            if other in seen and (
                other.op != "call_function"
                or other.target in (memory_ops.load, memory_ops.store)
                or not _computes(other)
            ):
                return None
        return None

    def _lane_read(
        self,
        state: CodegenState,
        node: torch.fx.Node,
        tensor: torch.Tensor,
        indexing: BlockedSubscriptIndexing,
        group: int,
        dot: torch.fx.Node,
    ) -> ast.AST | SharedValue:
        """A register read riding the step of ``dot`` (``_lane_partner``), the
        MMA partition's at each step: its box lands on the step's full barrier
        (its bytes in the step's expect), in an entry of the channel's lane, a
        ring of its own (``_lanes``' lane: as deep as the producer runs ahead
        of the body's reads, its own free barriers), not the step's slot.  The
        body reads it once the step's accumulator is ready, waiting for
        nothing else: the MMA side waited for the step before the MMA it
        committed (``_place_lane_reads``); the dot's take frees the entry with
        a plain arrive.  A box of a cat of such reads (``gluon_ops.cat_part``)
        whose boxes stack (``_lane_stacks``) is the cat's: one read of the
        boxes (``_lane_stack``)."""
        step = self.dots.setdefault(dot, len(self.dots))
        stacked = self._lane_stacks(state, node, tensor, indexing, dot)
        slot, descriptor = self._acquire(
            state, node, tensor, indexing, step, group, SlotLayout.SWIZZLED, lane=True
        )
        site = self.sites[node]
        if stacked:
            self.lane_parts.add(node)
            return SharedValue(expr_from_string(slot))
        value = self.device_function.new_var("ring_value")
        read = statement_from_string(
            f"{value} = {ALIAS}.ring_lane_read({site.name}, {descriptor.name}, "
            f"{_LANE_READY}, {_links(step, group, 'lstep', 'L')}, {site.name}_box)"
        )
        read._plan = gluon_ops.RingOp("lane", dot, step, group)  # pyrefly: ignore [missing-attribute]
        state.add_statement(read)
        result = value
        if descriptor.permutation is not None:
            result = f"tl.permute({result}, {list(descriptor.inverse_permutation)})"
        if indexing.need_reshape(expr_from_string(result)):
            dims = state.tile_strategy.shape_dims(indexing.reshaped_size)
            result = f"tl.reshape({result}, [{', '.join(dims)}])"
        return expr_from_string(result)

    def _lane_stacks(
        self,
        state: CodegenState,
        node: torch.fx.Node,
        tensor: torch.Tensor,
        indexing: BlockedSubscriptIndexing,
        dot: torch.fx.Node,
    ) -> bool:
        """Whether lane read ``node`` is a box of a cat of lane reads
        (``gluon_ops.cat_part``) of one step, whose boxes stack in the lane's
        entry: a TMA copy in the descriptor's order, its boxes in an
        unswizzled layout or stacking as a stacked operand's (``_stackable``).
        Then the cat's boxes are consecutive in the entry, the cat's value
        their memory in order."""
        part = gluon_ops.cat_part(node)
        if part is None or tagged_access(state) is not None:
            return False
        block = concrete_extents(indexing.block_shape)
        if self._descriptor(tensor, indexing).permutation is not None:
            return False
        unswizzled = (
            _ring_layout(tuple(block), tensor.dtype, True).swizzle_byte_width == 0
        )
        if not (unswizzled or self._stackable(state, tensor, indexing)):
            return False
        parts = cast("list[torch.fx.Node]", part[0].args[0])
        return all(self._lane_partner(state, p) is dot for p in parts)

    def _lane_stack(self, interp: GraphInterpreter, cat: torch.fx.Node) -> ast.AST:
        """A cat of lane reads whose boxes stack (``_lane_stacks``): one read
        of its consecutive boxes in the step's lane entry, as the cat's value
        (``_place_lane_reads`` places it with the step's other reads)."""
        parts = list(cast("list[torch.fx.Node]", cat.args[0]))
        sites = [self.sites[p] for p in parts]
        first = sites[0]
        steps = {index: node for node, index in self.dots.items()}
        df = self.device_function
        self.lane_stacks.append([site.name for site in sites])
        dims = df.tile_strategy.shape_dims(cat.meta["val"].shape)
        value = df.new_var("ring_value")
        read = statement_from_string(
            f"{value} = tl.reshape({ALIAS}.ring_lane_read({first.name}, "
            f"{cast('TensorDescriptorArg', first.descriptor).name}, {_LANE_READY}, "
            f"{_links(first.dot, first.group, 'lstep', 'L')}, "
            f"{first.name}_box, {len(sites)}), [{', '.join(dims)}])"
        )
        read._plan = gluon_ops.RingOp("lane", steps[first.dot], first.dot, first.group)  # pyrefly: ignore [missing-attribute]
        cast("GenerateAST", interp.cg).add_statement(read)
        return expr_from_string(value)

    def _register_read(
        self,
        state: CodegenState,
        node: torch.fx.Node,
        tensor: torch.Tensor,
        indexing: BlockedSubscriptIndexing,
        group: int,
        tagged: tuple[str, tuple[int, ...]] | None,
        dot: torch.fx.Node | None = None,
    ) -> ast.AST:
        """A ring step read into registers in place of an eligible load no dot
        reads in place: its own step, or a site of open ``dot``'s."""
        step = (
            self.dots[dot]
            if dot is not None
            else self.dots.setdefault(node, len(self.dots))
        )
        if dot is None:
            self.mma[node] = False
        else:
            self.joined.add(step)
        slot, descriptor = self._acquire(
            state, node, tensor, indexing, step, group, SlotLayout.SWIZZLED, tagged
        )
        value = self.device_function.new_var("ring_value")
        links = _links(step, group, "empty", "step")
        read = self._k_split_read(dot, node, descriptor)
        if read is not None:
            # The register dot's own release fences the read ahead of the refill.
            state.add_statement(
                statement_from_string(
                    f"{value} = {gluon_ops.ALIAS}.ksplit_read({slot}, {read})"
                )
            )
        else:
            state.add_statement(
                statement_from_string(
                    f"{value} = {ALIAS}.ring_read({slot}, {links}, "
                    f"{_link(step, group, 'depth')}, {dot is None})"
                )
            )
        if dot is None:
            counter = _link(step, group, "step")
            state.add_statement(statement_from_string(f"{counter} = {counter} + 1"))
        result = value
        if descriptor.permutation is not None:
            result = f"tl.permute({result}, {list(descriptor.inverse_permutation)})"
        if indexing.need_reshape(expr_from_string(result)):
            dims = state.tile_strategy.shape_dims(indexing.reshaped_size)
            result = f"tl.reshape({result}, [{', '.join(dims)}])"
        return expr_from_string(result)

    def _tagged(
        self,
        state: CodegenState,
        tensor: torch.Tensor,
        indexing: BlockedSubscriptIndexing,
        swizzle: SlotLayout,
    ) -> tuple[str, tuple[int, ...]] | None:
        """A tagged load's producer arguments (words, first word, epoch) and
        geometry, else None; raises TaggedRefusal for a tile it cannot poll."""
        access = tagged_access(state)
        if access is None:
            return None
        peer = peer_state(self.device_function)
        assert peer is not None
        mirror = peer.mirrors[access.allocation_id]
        lanes = mirror.lanes
        box = concrete_extents(indexing.block_shape)
        strides = tagged_tile(state, tensor, access, lanes, box)
        descriptor = self._descriptor(tensor, indexing, swizzle)
        if descriptor.permutation is not None or swizzle is SlotLayout.UNSWIZZLED:
            raise TaggedRefusal(
                f"T6: {access.tensor_name}: a ring operand not in an unpermuted, "
                "swizzled slot"
            )
        last = tensor.ndim - 1
        rows = [dim for dim in range(last) if box[dim] != 1]
        presence, chunk, chunks = -1, 1, 1
        if mirror.presence is not None:
            # The tile spans the row block its presence words name.
            index = cast("torch.fx.Node", state.fx_node).args[1]
            assert isinstance(index, (list, tuple))
            if rows != [last - 1] or index[-2] != slice(None):
                raise TaggedRefusal(
                    f"{access.tensor_name}: a consumer tile of part of a row block"
                )
            presence, chunk, chunks = mirror.presence, mirror.chunk, mirror.chunks
        offsets = [f"tl.cast({offset}, tl.int64)" for offset in indexing.offsets]
        word0 = " + ".join(
            [
                *(f"{offsets[d]} * {strides[d] // lanes}" for d in range(last)),
                f"{offsets[last]} // {lanes}",
            ]
        )
        words = f"{peer.state} + ({peer.mirror(access.allocation_id)})"
        geometry = (
            box[rows[0]] if rows else 1,
            strides[rows[0]] // lanes if rows else 0,
            box[last] // lanes,
            presence,
            chunk,
            chunks,
        )
        return f"({words}, {word0}, {peer.epoch})", geometry

    def _channels(self) -> tuple[dict[int, bool], dict[bool, int]]:
        """Whether the MMA partition issues each step (by dot index), and each
        issuer's channel, numbered as the sites first name them: the steps one
        partition issues count on its channel's one counter."""
        if any(node not in self.mma for node in self.dots):
            # (Only a lane's step names a dot ahead of its codegen, which then
            # issued from no ring.)
            raise RingFallback("the ring: a lane's dot is no ring dot", "lanes")
        issuer = {index: self.mma[node] for node, index in self.dots.items()}
        channels: dict[bool, int] = {}
        for site in self.sites.values():
            channels.setdefault(issuer[site.dot], len(channels))
        return issuer, channels

    def step_names(self) -> dict[str, str]:
        """Each site's step counter link -> its channel's counter, as ``emit``
        renames them after the cross-loop scheduler reordered the body by the
        names its statements read and store."""
        issuer, channels = self._channels()
        return {
            _link(s.dot, s.group, "step"): _channel("step", channels[issuer[s.dot]])
            for s in self.sites.values()
        }

    def _stackable(
        self,
        state: CodegenState,
        tensor: torch.Tensor,
        indexing: BlockedSubscriptIndexing,
    ) -> bool:
        """Whether a stacked operand's box (``gluon_ops.stack_of``) stacks in its
        slot: a TMA copy (not tagged words) of a box in the descriptor's order,
        whole 128-byte multiples (so consecutive boxes leave no gap), a row
        within one 128-byte swizzle span and the rows a multiple of the 8-row
        swizzle atom: then the stacked tile's shared layout is the boxes' one
        after the other.  (A wider row lands in column chunks of every row
        each, which consecutive boxes interleave.)"""
        block = concrete_extents(indexing.block_shape)
        dims = [d for d in block if d != 1]
        return (
            tagged_access(state) is None
            and self._descriptor(tensor, indexing).permutation is None
            and math.prod(block) * tensor.element_size() % 128 == 0
            and len(dims) == 2
            and dims[0] % 8 == 0
            and dims[1] * tensor.element_size() <= 128
        )

    def _fp4_padded(
        self,
        state: CodegenState,
        node: torch.fx.Node,
        tensor: torch.Tensor,
        indexing: BlockedSubscriptIndexing,
        subscript: list[object],
        uses: list[tuple[torch.fx.Node, int]],
    ) -> bool:
        """Whether load ``node``'s slot holds its packed E2M1 padded
        (``SlotLayout.FP4_PADDED``): a load ``gluon_ops.padded_fp4_load``
        names (no cat's part), each use a tcgen05 dot's that reads it in
        place K-major, so
        ``gluon_ops._fp4_operand`` need not restage the slot (through
        registers, the MMA waited for) at every step.  A padded TMA copy
        (Triton's checks, and the 16U4_ALIGN16B map's) takes a box in the
        descriptor's order, not tagged, 128-byte swizzled rows of a 64-byte
        multiple, a contiguous extent of a 64-byte multiple, and a base and
        strides of ``gluon_ops.FP4_PADDED_ALIGNMENT`` multiples (the base's
        guard ``device_ir`` registers for such loads), from a contiguous
        origin of a 64-byte multiple."""
        if not gluon_ops.padded_fp4_load(node) or tagged_access(state) is not None:
            return False
        for dot, position in uses:
            if (
                dot in self.register_dots
                or gluon_ops._read_in_place(self.device_function, node, dot, position)
                is not False
            ):
                return False
        env = CompileEnvironment.current()
        block = concrete_extents(indexing.block_shape)
        # (Bytes, and elements: ``padded_fp4_load`` takes byte-wide ones.)
        aligned = gluon_ops.FP4_PADDED_ALIGNMENT
        if (
            self._descriptor(tensor, indexing).permutation is not None
            or block[-1] % 64
            or _ring_layout(
                tuple(block), tensor.dtype, SlotLayout.FP4_PADDED
            ).swizzle_byte_width
            != 128
            or not env.specialized_multiple(tensor.size(-1), 64)
            or not all(
                env.specialized_multiple(st, aligned) for st in tensor.stride()[:-1]
            )
            or not env.tensor_descriptor_base_is_aligned(tensor, aligned)
        ):
            return False
        # The contiguous origin: a slice's start, else a proven multiple (an
        # integer index would leave a box of one element, refused above).
        pos, k = [(n, k) for n, k in enumerate(subscript) if k is not None][-1]
        if isinstance(k, slice):
            return k.start is None or (isinstance(k.start, int) and k.start % 64 == 0)
        return _origin_multiple(state, k, pos, block[-1], 64)

    def _stacked(
        self, cg: GenerateAST, cat: torch.fx.Node, sites: list[_Site], after: str
    ) -> str:
        """Stacked operand ``cat``'s slot in its boxes' step, as the cat's value:
        the step's stacked view's box (``ring_stack``), one variable a step,
        which a later reader of the shared boxes reads too.  ``after``: the slot
        of its first box, whose acquire waits for the step (the view reads it:
        the partition that issues the dot keeps that wait)."""
        first = sites[0]
        stack = cast("tuple[str, int, int]", first.stack)[0]
        key = (cat, first.dot)
        if key not in self.stacked:
            df = self.device_function
            slot = df.new_var("ring_stacked")
            cg.add_statement(
                statement_from_string(
                    f"{slot} = {ALIAS}.ring_stack({stack}, "
                    f"{_link(first.dot, first.group, 'step')}, "
                    f"{_link(first.dot, first.group, 'depth')}, {stack}_box, {after})"
                )
            )
            box = list(first.slot_type[1])
            shape = concrete_extents(cat.meta["val"].shape)
            if [box[0] * len(sites), *box[1:]] != list(shape):
                dims = df.tile_strategy.shape_dims(cat.meta["val"].shape)
                value = gluon_ops.reshape(expr_from_string(slot), dims)
                slot = df.new_var("ring_stacked")
                cg.add_statement(
                    statement_from_string(f"{slot} = {{value}}", value=value)
                )
            self.stacked[key] = slot
        return self.stacked[key]

    def _stack(self, interp: GraphInterpreter, cat: torch.fx.Node) -> SharedValue:
        """A stacked operand (``gluon_ops.stack_of``): its boxes' slot as one
        operand, or, its boxes deferred to their dots, a name each dot's take
        replaces with its slot (``_take_deferred``)."""
        env = cast("dict[torch.fx.Node, object]", interp.env)
        parts = list(cast("list[torch.fx.Node]", cat.args[0]))
        values = [cast("SharedValue", env[p]) for p in parts]
        if any(_names(v.expr) & self.stack_parts.keys() for v in values):
            name = self.device_function.new_var("ring_stacked")
            self.stack_values[name] = cat
            return SharedValue(expr_from_string(name))
        cg = cast("GenerateAST", interp.cg)
        slot = self._stacked(
            cg, cat, [self.sites[p] for p in parts], ast.unparse(values[0].expr)
        )
        return SharedValue(expr_from_string(slot))

    def _descriptor(
        self,
        tensor: torch.Tensor,
        indexing: BlockedSubscriptIndexing | _RowGather,
        swizzle: SlotLayout = SlotLayout.SWIZZLED,
    ) -> TensorDescriptorArg:
        if isinstance(indexing, _RowGather):
            # A row gather's: one row's column box, laid out for its rows.
            return self.device_function.tensor_descriptor_arg(
                tensor,
                indexing.columns.block_shape,
                ring_swizzle=swizzle,
                gather_rows=indexing.count,
            )
        return self.device_function.tensor_descriptor_arg(
            tensor, indexing.block_shape, ring_swizzle=swizzle
        )

    def _acquire(
        self,
        state: CodegenState | GenerateAST,
        node: object,
        tensor: torch.Tensor,
        indexing: BlockedSubscriptIndexing | _RowGather,
        step: int,
        group: int,
        swizzle: SlotLayout,
        tagged: tuple[str, tuple[int, ...]] | None = None,
        stack: tuple[torch.fx.Node, int, int] | None = None,
        lane: bool = False,
    ) -> tuple[str, TensorDescriptorArg]:
        """Emit ring site ``node``'s acquire; returns the slot and the descriptor.
        A row gather's slot holds its rows of the one-row box (``GATHER``: its
        coordinates are the rows and the box's column).  ``stack``: the site is
        box (cat, index, count) of a stacked operand (``gluon_ops.stack_of``),
        named per step."""
        if isinstance(indexing, _RowGather):
            gather, box = indexing, indexing.columns
        else:
            gather, box = None, indexing
        block_shape = concrete_extents(box.block_shape)
        if gather is not None:
            block_shape = [gather.count, *block_shape[1:]]
        descriptor = self._descriptor(tensor, indexing, swizzle)
        site = self.sites.get(node)
        if site is None:
            nbytes = (
                functools.reduce(operator.mul, block_shape, tensor.element_size())
                * swizzle.expansion
            )
            # The slot holds the descriptor's box, in its dimension order.
            order = descriptor.permutation or range(len(block_shape))
            slot_type = (tensor.dtype, tuple(block_shape[i] for i in order), swizzle)
            name = f"_helion_ring_site{len(self.sites)}"
            if tagged is None:
                # A TMA copy (a tagged operand's producer polls): its policy.
                load = cast(
                    "torch.fx.Node", node[0] if isinstance(node, tuple) else node
                )
                self.device_function.record_tma_load(
                    descriptor.name, self.eviction.get(load)
                )
            site = self.sites[node] = _Site(
                step,
                group,
                descriptor,
                name,
                nbytes,
                slot_type,
                None if tagged is None else tagged[1],
                0 if gather is None else gather.count,
                None
                if stack is None
                else (
                    self.stack_names.setdefault(
                        (stack[0], step), f"_helion_ring_stack{len(self.stack_names)}"
                    ),
                    stack[1],
                    stack[2],
                ),
                lane,
            )
        first = next(
            s for s in self.sites.values() if (s.dot, s.group) == (step, group)
        )
        lanes = ""
        if lane:
            lead = next(
                s
                for s in self.sites.values()
                if (s.dot, s.group) == (step, group) and s.lane
            )
            lanes = (
                f", LANE={_link(step, group, 'L')}, "
                f"lane_empty={_link(step, group, 'lempty')}, "
                f"lane_step={_link(step, group, 'lstep')}, LANE_FIRST={site is lead}"
            )
        if gather is not None:
            coords = f"{{rows}}, tl.cast({box.offsets[1]}, tl.int32)"
        else:
            offsets = box.offsets
            if descriptor.permutation is not None:
                offsets = [offsets[i] for i in descriptor.permutation]
            coords = "".join(f"tl.cast({offset}, tl.int32), " for offset in offsets)
        slot = self.device_function.new_var("ring_slot")
        acquire = statement_from_string(
            f"{slot} = {ALIAS}.ring_acquire({site.name}, "
            f"{_links(step, group, 'full', 'empty', 'step', 'depth')}, "
            f"{descriptor.name}, ({coords}), {site is first}, "
            f"{_link(step, group, 'bytes')}, {site.name}_box"
            f"{'' if tagged is None else f', {tagged[0]}'}"
            f"{'' if gather is None else ', GATHER=True'}{lanes})",
            **({} if gather is None else {"rows": gather.rows}),
        )
        acquire._plan = gluon_ops.RingOp("acquire", step=step, group=group)  # pyrefly: ignore [missing-attribute]
        state.add_statement(acquire)
        self.acquires[node] = slot
        return slot, descriptor

    def codegen_node(self, interp: GraphInterpreter, node: torch.fx.Node) -> object:
        """Views of a ring slot and its dot; NotImplemented for other nodes."""
        env = cast("dict[torch.fx.Node, object]", interp.env)
        if not any(
            isinstance(env.get(arg), SharedValue) for arg in node.all_input_nodes
        ):
            return NotImplemented
        if node.target is torch.ops.aten.cat.default:
            parts = cast("list[torch.fx.Node]", node.args[0])
            lanes = [p in self.lane_parts for p in parts]
            if any(lanes):
                if not all(lanes):
                    raise RingFallback(
                        "the ring: a cat of lane reads reads boxes of other steps",
                        "lanes",
                    )
                return self._lane_stack(interp, node)
            return self._stack(interp, node)
        if gluon_ops.is_dot(node):
            taken = self._take_deferred(interp, node)
            if taken:
                try:
                    return self.codegen_node(interp, node)
                finally:
                    env.update(taken)
        reads = self.share_reads.get(node, [])
        if node not in self.dots and not reads:
            return gluon_ops.codegen_view(interp, node)
        cg = cast("GenerateAST", interp.cg)
        # (Shared slots: their first reader keeps its step's slot; the step is
        # freed once, after the last MMA reading any shared slot of it.)
        names = [*(n for n, s in self.shares.items() if s.first is node), *reads]
        for name in reads:
            self._share_bound(self.shares[name])
        done = [
            step
            for step in dict.fromkeys(self.shares[n].dot for n in names)
            if all(
                s.seen == self.shared[n]
                for n, s in self.shares.items()
                if s.dot == step
            )
        ]
        if node not in self.dots:
            # A later reader of shared slots alone: no step of its own.
            # (Its held operands as any MMA-partition dot's; a fill needs a step.)
            share = self.shares[reads[0]]
            filled = self._hold(interp, node)
            try:
                result = self._ring_dot(
                    interp,
                    node,
                    share.dot,
                    keep=share.dot not in done,
                    step=share.taken,
                )
            finally:
                env.update(filled)
            commits = [step for step in done if step != share.dot]
        else:
            dot_index = self.dots[node]
            self.open.pop(node, None)
            if node in self.register_dots:
                return self._ring_register_dot(interp, node, dot_index)
            filled = self._fill(interp, node, dot_index) or self._hold(interp, node)
            try:
                result = self._ring_dot(
                    interp,
                    node,
                    dot_index,
                    keep=any(s.first is node for s in self.shares.values()),
                )
            finally:
                env.update(filled)
            commits = done
        for name in names:
            if self.mma[node] != self.mma[self.shares[name].first]:
                raise RingFallback(
                    f"{self.shares[name].load.name}: its readers issue from "
                    "different partitions",
                    "shares",
                )
        for step in commits:
            self._share_commit(cg, step)
        return result

    def _fill(
        self, interp: GraphInterpreter, node: torch.fx.Node, dot_index: int
    ) -> dict[torch.fx.Node, object]:
        """A dot that would issue from the MMA partition but for one operand the
        body computes takes that operand as a slot of its step the body fills
        (``ring_fill``): a member of the gating group the step lacks, for which
        the body arrives in place of the group's producers.  Returns the binding
        it replaced (none if the dot takes no fill)."""
        df = self.device_function
        cg = cast("GenerateAST", interp.cg)
        env = cast("dict[torch.fx.Node, object]", interp.env)
        computed = [
            cast("torch.fx.Node", node.args[p])
            for p in gluon_ops.operands(node.target)
            if not isinstance(env.get(cast("torch.fx.Node", node.args[p])), SharedValue)
        ]
        free = {_UNGATED, _GATED} - {
            s.group
            for s in self.sites.values()
            if s.dot == dot_index and s.descriptor is not None
        }
        if (
            len(computed) != 1
            or not free
            # A regeneration without fills (``RingFallback`` "fills").
            or "fills" in CompileEnvironment.current().ring_off
            # The body reads a joined register read's slot behind the step's
            # full barrier, which its own fill completes.
            or dot_index in self.joined
            # A tail's fill steps run on the MMA channel between the body's
            # waits (no accumulator take after them): past 2 * depth of them
            # the body's parity wait for its slot would alias.
            or any(cast("list[int]", df.config.config.get(_TAIL_KEY) or []))
            or node.target is dot_scaled
            or self._issue_class(interp, node) != _RESIDENT
            or not gluon_ops.tmem_dot_supported(df, node)
            or gluon_ops.padded_k(node) is not None
        ):
            return {}
        # The slot holds the value before its transposes (as a TMA slot its box).
        (operand,) = computed
        source, orders = operand, []
        while source.op == "call_function" and source.target in gluon_ops._TRANSPOSES:
            orders.append(gluon_ops._permutation(source))
            source = cast("torch.fx.Node", source.args[0])
        root = cast("torch.fx.Node", gluon_ops.view_source(source))
        value = cast("torch.Tensor", source.meta["val"])
        shape = concrete_extents(value.shape)
        if (
            # A plain load (a view of one) is no computed operand: the pipeline
            # stages it (an MMA reads a TMA load in place).
            root.target is memory_ops.load
            or len(shape) != 2
            # (A tf32 MMA reads K-major operands only: a slot keeps the value's order.)
            or value.element_size() > 2
            or source not in env
        ):
            return {}
        site = self.sites.get((source, node))
        if site is None:
            site = self.sites[(source, node)] = _Site(
                dot_index,
                max(free),  # gated if the step has neither
                None,
                f"_helion_ring_site{len(self.sites)}",
                math.prod(shape) * value.element_size(),
                (value.dtype, tuple(shape), SlotLayout.SWIZZLED),
            )
        name, group = site.name, site.group
        links = _links(dot_index, group, "full", "empty", "step", "depth")
        cg.add_statement(
            statement_from_string(
                f"{ALIAS}.ring_fill({name}, {links}, {{value}}, {name}_box, "
                f"{name}_arrivals)",
                value=gluon_ops.computed_operand(source, cast("ast.AST", env[source])),
            )
        )
        # The MMA side's acquire (no producer puts it: no bytes link).
        slot = df.new_var("ring_slot")
        acquire = statement_from_string(
            f"{slot} = {ALIAS}.ring_acquire({name}, {links}, None, (), False, 0, "
            f"{name}_box)"
        )
        acquire._plan = gluon_ops.RingOp("acquire", group=group)  # pyrefly: ignore [missing-attribute]
        cg.add_statement(acquire)
        self.acquires[(source, node)] = slot
        result: ast.AST = expr_from_string(slot)
        for order in reversed(orders):
            result = gluon_ops.permute(result, order)
        log.info(
            "the ring: %s fills %s of %s (group %d)",
            name,
            source.name,
            node.name,
            group,
        )
        replaced = {operand: env[operand]}
        env[operand] = SharedValue(result)
        return replaced

    def _hold(
        self, interp: GraphInterpreter, node: torch.fx.Node
    ) -> dict[torch.fx.Node, object]:
        """An MMA-partition dot (``_PER_STEP`` or ``_CARRIED``) holds the computed
        operands its loop does not vary (inputs of the loop it does not carry): the body
        stores each once ahead of the loop (the dot's innermost; an outer loop
        not varying it stores it again each run) into a buffer of its own, which
        the MMA side waits for there and frees after the loop (one instance a
        run on either side, whatever the trip count).  A carried dot's (``_CARRIED``)
        other computed operands are its step's: the body stores them into a
        buffer each before its ``carry_ready``, which their MMAs wait for, and
        rewrites them only once those complete (``carry_take``); tensor memory
        for operand A as it is (tcgen05 reads A from there) of 64 or 128 rows,
        else shared memory.  Returns the bindings it replaced: none unless every
        computed operand has a buffer."""
        df = self.device_function
        env = cast("dict[torch.fx.Node, object]", interp.env)
        computed = [
            (p, cast("torch.fx.Node", node.args[p]))
            for p in gluon_ops.operands(node.target)
            if not isinstance(env.get(cast("torch.fx.Node", node.args[p])), SharedValue)
        ]
        kind = self._issue_class(interp, node)
        if (
            not computed
            or kind not in (_PER_STEP, _CARRIED)
            or node.target is dot_scaled
        ):
            return {}
        held, stepped = [], []
        a_position = matmul_operand_positions()[node.target][0]
        for position, operand in computed:
            # The buffer holds the value before its transposes (as a TMA slot).
            source, orders = operand, []
            while source.op == "call_function" and (
                source.target in gluon_ops._TRANSPOSES or gluon_ops._is_identity(source)
            ):
                if source.target in gluon_ops._TRANSPOSES:
                    orders.append(gluon_ops._permutation(source))
                source = cast("torch.fx.Node", source.args[0])
            value = source.meta["val"]
            if (
                gluon_ops.is_scale(node, position)
                or value.ndim != 2
                or value.element_size() > 2
                or not (_loop_input(df, source) or kind == _CARRIED)
            ):
                return {}
            (held if _loop_input(df, source) else stepped).append(
                (
                    operand,
                    source,
                    orders,
                    position,
                    position == a_position and not orders,
                )
            )
        loop = cast("GenerateAST", interp.cg)._active_loop_stack()[-1]
        replaced = {}
        for operand, source, orders, *_ in held:
            if source not in self.held:
                buffer, ready, free, count = _held(len(self.held))
                value = source.meta["val"]
                rows, cols = concrete_extents(value.shape)
                slot = df.new_var("hold_slot")
                self.held[source] = (slot, (value.dtype, rows, cols))
                loop.outer_prefix += [
                    statement_from_string(
                        f"{ALIAS}.hold_fill({buffer}, {ready}, {free}, {count}, {{v}})",
                        v=_outer_value(loop, cast("ast.expr", env[source])),
                    ),
                    statement_from_string(
                        f"{slot} = {ALIAS}.hold_wait({buffer}, {ready}, {count})"
                    ),
                ]
                loop.outer_suffix += [
                    statement_from_string(f"{ALIAS}.hold_free({free})"),
                    statement_from_string(f"{count} = {count} + 1"),
                ]
            result: ast.AST = expr_from_string(self.held[source][0])
            for order in reversed(orders):
                result = gluon_ops.permute(result, order)
            replaced[operand] = env[operand]
            env[operand] = SharedValue(result)
        for operand, source, orders, position, a in stepped:
            value = source.meta["val"]
            rows, cols = concrete_extents(value.shape)
            # (The loops sharing its chain's carry take turns in it too.)
            chain = _carried_chain(df, node)
            key = (
                self._carry_key(node),
                chain.index(node),
                position,
                a,
                value.dtype,
                rows,
                cols,
            )
            if key not in self.carried:
                # (tcgen05 reads A in its accumulator's lanes: 64 rows only
                # beside a one-block accumulator, ``gluon_ops.acc_layout``.)
                n = concrete_extents(node.meta["val"].shape)[-1]
                tmem = (
                    a
                    and (rows == 128 or (rows == 64 and n <= 256))
                    and cols <= 512
                    and cols & (cols - 1) == 0
                    and self._tmem_left(operand=(key[0], value.dtype, cols)) >= 0
                )
                self.carried[key] = (len(self.carried), value.dtype, rows, cols, tmem)
            index, *_, tmem = self.carried[key]
            buffer = _operand(index)
            store = f"{gluon_ops.ALIAS}.acc_put" if tmem else f"{ALIAS}.carry_store"
            cast("GenerateAST", interp.cg).add_statement(
                statement_from_string(
                    f"{store}({buffer}, {{v}})", v=cast("ast.AST", env[source])
                )
            )
            result = expr_from_string(buffer if tmem else f"{buffer}.index(0)")
            for order in reversed(orders):
                result = gluon_ops.permute(result, order)
            replaced[operand] = env[operand]
            env[operand] = SharedValue(result)
        return replaced

    def _issue_class(self, interp: GraphInterpreter, node: torch.fx.Node) -> int | None:
        """The class of a dot under a warp-specialized loop that issues from the
        MMA partition once its operands are slots, else None (the body issues
        it): ``_RESIDENT``, its loop's accumulator resident and fresh (a ring
        accumulator a loop); of a dot in a loop's step (not a reduction loop's,
        not a task's statement), ``_PER_STEP``, a fresh result each step (an
        accumulator a step), and ``_CARRIED``, a result its loop carries into
        the input its accumulator is computed from (``_carried_chain``: tensor
        memory the body rewrites between the steps' MMAs,
        ``gluon_ops.carry_ready``).  The MMA partition issues every dot it can,
        as a dedicated MMA warp does."""
        df = self.device_function
        if not in_warp_specialized_loop(
            df, cast("GenerateAST", interp.cg), requested=True
        ):
            return None
        if gluon_ops.resident(df, node) and gluon_ops.fresh_accumulator(df, node):
            return _RESIDENT
        info = df.graph_info(node.graph)
        if not isinstance(info, ForLoopGraphInfo) or isinstance(
            info, ReductionLoopGraphInfo
        ):
            return None
        if gluon_ops.per_step(df, node):
            # (Without the tensor memory for its ring the body issues it, in
            # tensor memory of its own: ``emit``'s check.)
            return None if CompileEnvironment.current().acc_steps_body else _PER_STEP
        if _carried_chain(df, node) and self._carry_key(node) in self._carry_tiles:
            return _CARRIED
        return None

    def _acc_key(
        self, interp: GraphInterpreter, node: torch.fx.Node
    ) -> tuple[tuple[int, ...], int]:
        """An MMA-partition dot's accumulator ring key: one ring per dot of a task
        (root), so the MMA stays up to ``_acc_depth`` tasks ahead of the body; in
        a regeneration whose rings overfilled tensor memory, its merged ring
        (``_acc_plan``).  Whether the rings fit is ``emit``'s one check."""
        root = self.tmem_root(cast("GenerateAST", interp.cg))
        shape = tuple(concrete_extents(node.meta["val"].shape)[-2:])
        peers = [
            n
            for n, m in self.mma.items()
            if m
            and isinstance(n, torch.fx.Node)
            and n is not node
            and self.dot_roots.get(n) == root
        ]
        shapes = [tuple(concrete_extents(n.meta["val"].shape)[-2:]) for n in peers]
        key = (shape, shapes.count(shape) + 1)
        merged = CompileEnvironment.current().acc_merged
        if merged is not None and key in merged:
            self.acc_views[node] = cast("tuple[str, str]", merged[key][1:])
            key = cast("tuple[tuple[int, ...], int]", merged[key][0])
        return key

    def _ring_dot(
        self,
        interp: GraphInterpreter,
        node: torch.fx.Node,
        dot_index: int,
        keep: bool = False,
        step: str | None = None,
    ) -> object:
        """The tcgen05 MMA of a dot reading ring slots: from the MMA partition or
        the body.  ``keep``: its MMA frees no slot (a shared slot's other
        readers still read it); ``step``: the step it completes on is a shared
        slot's captured number, whose counter it does not step (a later reader
        with no step of its own)."""
        env = cast("dict[torch.fx.Node, object]", interp.env)
        groups = sorted({s.group for s in self.sites.values() if s.dot == dot_index})
        operands = [
            cast("torch.fx.Node", node.args[i]) for i in gluon_ops.operands(node.target)
        ]
        self.dot_roots[node] = self.tmem_root(cast("GenerateAST", interp.cg))
        kind = self._issue_class(interp, node)
        self.mma[node] = kind is not None and all(
            isinstance(env.get(a), SharedValue) for a in operands
        )
        ring = carry = None
        if self.mma[node] and kind == _CARRIED:
            key = self._carry_key(node)
            m, n = concrete_extents(node.meta["val"].shape)[-2:]
            carry = _carry(self.carries.setdefault(key, (len(self.carries), m, n))[0])
        elif self.mma[node]:
            if kind == _PER_STEP:
                self.per_step.add(node)
            key = self._acc_key(interp, node)
            ring = _acc(self.acc_rings.setdefault(key, len(self.acc_rings)))
            if (view := self.acc_views.get(node)) is not None:
                ring = (*ring, view[0], str(self._ahead(node, key)), view[1])
            self.acc_keys[node] = key
            self.mma_tensors |= node.target is dot_scaled and not all(
                gluon_ops.copied_scale(node, i) for i in gluon_ops._SCALES[dot_scaled]
            )
        if (keep or step is not None) and carry is not None:
            raise RingFallback(
                f"{node.name}: a carried dot reads a shared slot", "shares"
            )
        # The step's groups share its channel's slot: one commit frees it.
        counted = step is None
        empty, depth = (_link(dot_index, groups[0], n) for n in ("empty", "depth"))
        step = _link(dot_index, groups[0], "step") if step is None else step
        if counted and (tail := self._tail(interp, node, dot_index)) is not None:
            if keep:
                raise RingFallback(
                    f"{node.name}: a tail's dot reads a shared slot", "shares"
                )
            self.tails.append(tail)
        # A scaled dot's block scales: its channel's buffers, which every scaled
        # dot of the channel uses by channel step.
        slots = []
        for position, (dtype, rows, cols) in enumerate(gluon_ops.scale_tiles(node)):
            storage = gluon_ops.scale_storage(rows, cols)
            buffers = self.scale_slots.setdefault(
                (self.mma[node], position, dtype, storage),
                _ScaleSlots(
                    f"_helion_scales{len(self.scale_slots)}", rows, cols, depth
                ),
            )
            buffers.dots.append((node, (128, gluon_ops.scale_columns(rows, cols))))
            slots.append(buffers.name)
        return gluon_ops.codegen_tmem_dot(
            interp,
            node,
            (empty, step, depth),
            ring,
            (slots[0], slots[1]) if slots else None,
            node in self.per_step,
            carry,
            keep=keep,
            counted=counted,
        )

    def _ring_register_dot(
        self, interp: GraphInterpreter, node: torch.fx.Node, dot_index: int
    ) -> ast.AST:
        """A dot below tcgen05's floor on its ring step: the body reads the
        step's slots straight into mma.sync operands, frees the slot (the
        producer refills it under the MMAs), then issues the MMAs.  With a
        resident accumulator each K step is split across the body's warps
        (``_k_split``): warp group q multiplies the slots' K sub-block q in
        place, and the sub-block products are summed once, after the loop."""
        cg = cast("GenerateAST", interp.cg)
        df = self.device_function
        env = cast("dict[torch.fx.Node, object]", interp.env)
        self.dot_roots[node] = self.tmem_root(cg)
        self.mma[node] = False
        groups = sorted({s.group for s in self.sites.values() if s.dot == dot_index})
        empty, step, depth = (
            _link(dot_index, groups[0], name) for name in ("empty", "step", "depth")
        )
        release = [
            f"{ALIAS}.ring_release({empty}, {step}, {depth})",
            f"{step} = {step} + 1",
        ]
        a_pos, b_pos = matmul_operand_positions()[node.target]
        acc_node = gluon_ops._accumulator(node)
        name = df.new_var(node.name)
        wk = self._k_split(node)
        if wk == 1:
            # The register dot reads a shared operand in its operand layout.
            operands: dict[str, ast.AST] = {}
            for key, position in (("a", a_pos), ("b", b_pos)):
                value = env[cast("torch.fx.Node", node.args[position])]
                operands[key] = cast(
                    "ast.AST", value.expr if isinstance(value, SharedValue) else value
                )
            acc = ""
            if isinstance(acc_node, torch.fx.Node):
                operands["acc"] = cast("ast.AST", env[acc_node])
                acc = ", acc={acc}"
            cg.add_statement(
                statement_from_string(
                    f"{name} = tl.dot({{a}}, {{b}}{acc}, out_dtype=tl.float32)",
                    **operands,
                )
            )
            for statement in release:
                cg.add_statement(statement_from_string(statement))
            return create(ast.Name, id=name, ctx=ast.Load())
        loop = cg._active_loop_stack()[-1]
        m, n = concrete_extents(node.meta["val"].shape)
        acc3 = df.new_var("ksplit_acc")
        loop.outer_prefix.append(
            statement_from_string(
                f"{acc3} = {gluon_ops.ALIAS}.ksplit_zeros({m}, {n}, {wk})"
            )
        )
        a3, b3 = (
            self._k_split_operand(env, node, position, wk, transposed)
            for position, transposed in ((a_pos, False), (b_pos, True))
        )
        cg.add_statement(
            statement_from_string(
                f"{acc3} = {gluon_ops.ALIAS}.ksplit_mma({{a}}, {{b}}, {acc3})",
                a=a3,
                b=b3,
            )
        )
        for statement in release:
            cg.add_statement(statement_from_string(statement))
        # The loop carries the accumulator unchanged; its value is the folded sum.
        carried = cast("ast.AST", env[cast("torch.fx.Node", acc_node)])
        cg.add_statement(statement_from_string(f"{name} = {{acc}}", acc=carried))
        fresh = gluon_ops.fresh_accumulator(df, node)
        loop.outer_suffix.append(
            statement_from_string(
                f"{name} = {gluon_ops.ALIAS}.ksplit_fold({acc3}, "
                f"{'None' if fresh else name}, {not fresh})"
            )
        )
        return create(ast.Name, id=name, ctx=ast.Load())

    def _slot_of(
        self, node: torch.fx.Node, position: int, transposed: bool
    ) -> str | None:
        """The ring slot dot operand ``position`` reads through views: its load's
        acquired slot when the slot holds rows x the step's K (K contiguous, in
        the descriptor's order, 128-byte swizzled) and the operand is that slot
        (A) or its transpose (B, ``transposed``); else None."""
        arg = cast("torch.fx.Node", node.args[position])
        k = concrete_extents(arg.meta["val"].shape)[0 if transposed else 1]
        transposes = 0
        while gluon_ops._is_view(arg):
            if arg.target in gluon_ops._TRANSPOSES:
                transposes += 1
            arg = cast("torch.fx.Node", arg.args[0])
        key = self._site_key(arg, node)
        site = self.sites.get(key)
        if (
            site is None
            or key not in self.acquires
            or transposes != int(transposed)
            or site.descriptor is None
            or site.descriptor.permutation is not None
            or site.slot_type[2] is not SlotLayout.SWIZZLED
            or site.slot_type[1][-1] != k
        ):
            return None
        return self.acquires[key]

    def _site_key(self, load: torch.fx.Node, dot: torch.fx.Node) -> object:
        """A load's ring site for ``dot``: the dot's own slot of a deferred load
        that several dots read (``_take_deferred``), else the load's."""
        return (load, dot) if (load, dot) in self.sites else load

    def _k_split(self, node: torch.fx.Node) -> int:
        """Warp groups a register ring dot splits each K step across: the most
        of the body's warps whose K sub-blocks are whole 128-byte column chunks
        of every slot operand (read in place), with a resident accumulator;
        else 1."""
        df = self.device_function
        if not gluon_ops.resident(df, node):
            return 1
        a_pos, b_pos = matmul_operand_positions()[node.target]
        a = cast("torch.fx.Node", node.args[a_pos]).meta["val"]
        k, element = concrete_extents(a.shape)[1], a.element_size()
        for position, transposed in ((a_pos, False), (b_pos, True)):
            arg = cast("torch.fx.Node", gluon_ops.view_source(node.args[position]))
            if (
                self._site_key(arg, node) in self.sites
                and self._slot_of(node, position, transposed) is None
            ):
                return 1
        wk = df.config.num_warps
        while wk > 1 and (k // wk) * element % 128:
            wk //= 2
        return wk

    def _k_split_operand(
        self,
        env: dict[torch.fx.Node, object],
        node: torch.fx.Node,
        position: int,
        wk: int,
        transposed: bool,
    ) -> ast.AST:
        """Operand ``position`` as ``wk`` K sub-blocks: a slot's view, or a
        register value reshaped."""
        value = env[cast("torch.fx.Node", node.args[position])]
        if isinstance(value, SharedValue):
            slot = self._slot_of(node, position, transposed)
            return expr_from_string(
                f"{gluon_ops.ALIAS}.ksplit_slot({slot}, {wk}, {transposed})"
            )
        return expr_from_string(
            f"{gluon_ops.ALIAS}.ksplit_value({{x}}, {wk}, {transposed})",
            x=cast("ast.AST", value),
        )

    def _k_split_read(
        self,
        dot: torch.fx.Node | None,
        load: torch.fx.Node,
        descriptor: TensorDescriptorArg,
    ) -> str | None:
        """``ksplit_read``'s arguments after the slot for a register read that a
        K-split register dot's operand computes from elementwise (the step's
        joined read), else None."""
        if (
            dot is None
            or dot not in self.register_dots
            or descriptor.permutation is not None
            or (path := _operand_path(dot, load)) is None
            or (wk := self._k_split(dot)) == 1
        ):
            return None
        position, transposed = path
        m, n = concrete_extents(dot.meta["val"].shape)
        lhs = position == matmul_operand_positions()[dot.target][0]
        return f"{m}, {n}, {wk}, {lhs}, {transposed}"

    def _acc_plan(self) -> dict[object, tuple[object, str, str]] | None:
        """The accumulator rings, which overfill tensor memory, merged per row
        class into one ring of _ACC_DEPTH tiles as wide as its multi-buffer
        rings' widest (any ring's without one).  One rule places a dot: it
        takes ceil(n / width) consecutive tiles at its offset, the first ``N``
        columns of one tile (``N`` dividing it: a view Triton reinterprets) or,
        as wide as the whole ring, all of its tiles (``TILES``).  Its offset is the tiles of the dots claimed before it
        whose accumulators are live with its own (``_ahead``), which only
        resident dots of one loop may be, within the ring's tiles.  None where
        a ring takes another width or the dots break that: no merge holds the
        rings.  Each ring's merged key, view arguments and tiles
        (``acc_claim``)."""
        plan: dict[object, tuple[object, str, str]] = {}
        for rows in sorted({key[0][0] for key in self.acc_rings}):
            rings = {
                k: (k[0][1], self._acc_depth(k))
                for k in self.acc_rings
                if k[0][0] == rows
            }
            if len(rings) < 2:
                continue
            multi = [n for n, depth in rings.values() if depth > 1]
            width = max(multi or [n for n, _ in rings.values()])
            merged = ((rows, width), 0)
            for key, (n, _) in rings.items():
                tiles = -(-n // width)
                if tiles == 1 and width % n == 0:
                    plan[key] = (merged, f", N={n}" if n < width else "", "1")
                elif n == tiles * width == _ACC_DEPTH * width:
                    plan[key] = (merged, f", TILES={tiles}", str(tiles))
                else:
                    return None
        dots = [(dot, key) for dot, key in self.acc_keys.items() if key in plan]
        held: dict[tuple[object, int], int] = {}
        for i, (dot, key) in enumerate(dots):
            loop = self._chain(dot)[0]
            for other, k in dots[:i]:
                if plan[k][0] == plan[key][0] and self._live(dot, other):
                    if {dot, other} & self.per_step or self._chain(other)[0] != loop:
                        return None
            if dot not in self.per_step:
                group = (plan[key][0], loop)
                held[group] = held.get(group, 0) + int(plan[key][2])
                if held[group] > _ACC_DEPTH:
                    return None
        return plan

    def _passing(self, body: list[ast.stmt]) -> tuple[dict[str, int], set[str]]:
        """The steps of a filled operand's channel that the body passes
        (``ring_pass``): each other dot's step counter there (its lead group's
        link) -> the dot, and those of them whose advance a fill may follow
        (``_steps_a_fill_follows``), where ``emit`` inserts the body's pass."""
        issuer, _ = self._channels()
        filled = {s.dot for s in self.sites.values() if s.descriptor is None}
        dot_groups: dict[int, set[int]] = {}
        for site in self.sites.values():
            dot_groups.setdefault(site.dot, set()).add(site.group)
        passed = {
            _link(dot, min(groups), "step"): dot
            for dot, groups in dot_groups.items()
            if dot not in filled and issuer[dot] in {issuer[d] for d in filled}
        }
        fills = {
            _link(s.dot, s.group, "full")
            for s in self.sites.values()
            if s.descriptor is None
        }
        return passed, _steps_a_fill_follows(body, set(passed), fills)

    def _step_groups(self, body: ast.FunctionDef) -> tuple[dict[int, int], set[int]]:
        """The dots one step issues from the MMA partition (``per_step``, two or
        more in one block) share their accumulators' synchronization: the
        first claims, the later ones take their tiles of the same step
        (``acc_slot``), the last commits once for all; the body's takes each
        wait on the group's one full barrier and arrive on its one free
        barrier, which counts them, and the last steps the group's counter.
        Each dot keeps an accumulator ring of its own shape, keyed by the
        group: the dots' shapes in order, the group's place among its root's
        groups of those shapes, the dot's place in it.  So a group never shares
        a ring with a lone dot (which keeps its key, ``_acc_key``), while equal
        groups of other roots share theirs, as lone dots do.  Not in loops of
        carried dots (``_rotate_loop`` moves a step's claims and commits), nor
        in a regeneration whose rings overfilled tensor memory
        (``env.acc_groups_disabled``: groups took more; ``env.acc_merged``).
        Returns each group's first ring, by index, to the dots that take its
        accumulators each step (its free barrier's count), and the groups'
        later rings, which hold buffers only."""
        env = CompileEnvironment.current()
        counts: dict[int, int] = {}
        later: set[int] = set()
        if env.acc_groups_disabled or env.acc_merged is not None:
            return counts, later
        if len(self.per_step) < 2:
            return counts, later
        # (The body's passes of a filled operand's channel, which ``emit``
        # inserts later: one in a group's span would come after its wait.)
        _, passing = self._passing(body.body)
        groups: dict[tuple[torch.fx.Node, ...], tuple[object, ...]] = {}
        ordinals: collections.Counter[tuple[object, ...]] = collections.Counter()
        found: list[
            tuple[list[ast.stmt], dict[torch.fx.Node, dict[str, ast.stmt]]]
        ] = []
        seen: set[int] = set()  # (a block several statements share, once)
        for block in _blocks(body):
            if id(block) in seen:
                continue
            seen.add(id(block))
            marks: dict[torch.fx.Node, dict[str, ast.stmt]] = {}
            for statement in block:
                if (
                    (mark := _ring_op(statement)) is not None
                    and mark.dot is not None
                    and mark.dot in self.per_step
                    and mark.role in ("claim", "commit", "take", "tile")
                ):
                    marks.setdefault(mark.dot, {})[mark.role] = statement
            crossed = any(
                (record := gluon_ops.wait_record(c)) is not None and record.back_edge
                for statement in block
                for c in ast.walk(statement)
            )
            if (
                len(marks) >= 2
                and not crossed
                and all(len(roles) == 4 for roles in marks.values())
                and _group_span_clear(block, marks, passing)
            ):
                found.append((block, marks))
        renamed: dict[torch.fx.Node, int] = {}
        for _, marks in found:
            members = tuple(marks)
            nodes = list(members)
            shapes = tuple(
                tuple(concrete_extents(n.meta["val"].shape)[-2:]) for n in nodes
            )
            if members not in groups:
                kind = (self.dot_roots[nodes[0]], shapes)
                ordinals[kind] += 1
                groups[members] = (shapes, ordinals[kind])
            for i, node in enumerate(nodes):
                key = (shapes[i], ("step", *groups[members], i))
                if node not in renamed:
                    renamed[node] = self.acc_rings[self.acc_keys[node]]
                    self.acc_rings.setdefault(
                        key, max(self.acc_rings.values(), default=-1) + 1
                    )
                    self.acc_keys[node] = key
        if not found:
            return counts, later
        used = set(self.acc_keys.values())
        for key in [k for k in self.acc_rings if k not in used]:
            del self.acc_rings[key]
        for block, marks in found:
            nodes = list(marks)
            rings = [self.acc_rings[self.acc_keys[n]] for n in nodes]
            _, full, empty, tile = _acc(rings[0])
            if counts.setdefault(rings[0], len(nodes)) != len(nodes):
                raise AccRingsShort(None, groups=True)
            later.update(rings[1:])
            # The body waits once a step, where the first of the group's loads
            # lands (``gluon_pipeline.sink_waits`` moves the wait to the first
            # statement reading it): a wait beside each load costs that load's
            # epilogue its overlap.
            ready, wait = _acc_wait(self.device_function, f"{full}, {tile}")
            block.insert(block.index(marks[nodes[0]]["take"]), wait)
            last = len(nodes) - 1
            for i, (node, ring) in enumerate(zip(nodes, rings, strict=True)):
                roles = marks[node]
                old = _acc(renamed[node])
                names = dict(zip(old, (_acc(ring)[0], full, empty, tile), strict=True))
                claim = cast("ast.Assign", roles["claim"])
                target = cast("ast.Name", claim.targets[0]).id
                grouped = statement_from_string(
                    f"{target} = {gluon_ops.ALIAS}.acc_claim({_acc(ring)[0]}, {empty}, {tile})"
                    if i == 0
                    else f"{target} = {gluon_ops.ALIAS}.acc_slot({_acc(ring)[0]}, {tile})"
                )
                grouped._plan = claim._plan  # pyrefly: ignore [missing-attribute]
                block[block.index(claim)] = grouped
                take = cast("ast.Call", _op(roles["take"], "take"))
                _acc_load(take, [_name(n) for n in (_acc(ring)[0], empty, tile, ready)])
                for role in ("commit", "tile"):
                    if i == last:
                        ast_rename(roles[role], names)
                    else:
                        block.remove(roles[role])
        return counts, later

    def _place_lane_reads(self, body: ast.FunctionDef) -> None:
        """Each step's lane reads (``_lane_read``) right after the wait for its
        accumulator (``gluon_ops.acc_wait``: a step group's, else the dot's
        take split into the wait and its load), in order, with what computes
        on them ahead of the wait (pure statements): the reads overlap the
        accumulator's load.  The dot's take frees the lane's entry
        (``gluon_ops.acc_load``), then the lane's counter steps.  Regenerates
        without lanes (``RingFallback`` "lanes") where a lane's dot did not
        issue from the MMA partition at each step, its step holds no slot of
        its own, or its take is not in the reads' block, after them."""
        lanes = [site for site in self.sites.values() if site.lane]
        if not lanes:
            return
        steps = {index: node for node, index in self.dots.items()}
        for site in lanes:
            dot = steps[site.dot]
            if not (
                isinstance(dot, torch.fx.Node)
                and self.mma.get(dot)
                and dot in self.per_step
                and any(s.dot == site.dot and not s.lane for s in self.sites.values())
            ):
                raise RingFallback(
                    f"the ring: a lane's step ({site.name}) is no MMA step of a "
                    "dot the body takes at each step",
                    "lanes",
                )
        seen: set[int] = set()
        for block in _blocks(body):
            if id(block) in seen:
                continue
            seen.add(id(block))
            reads: dict[int, list[ast.stmt]] = {}
            takes: dict[torch.fx.Node | None, ast.stmt] = {}
            for statement in block:
                if (op := _ring_op(statement)) is not None and op.role == "lane":
                    reads.setdefault(cast("int", op.step), []).append(statement)
                elif op is not None and op.role == "take":
                    takes.setdefault(op.dot, statement)
            for mine in reads.values():
                mark = cast("gluon_ops.RingOp", _ring_op(mine[0]))
                take = takes.get(mark.dot)
                if take is None or block.index(mine[-1]) > block.index(take):
                    raise RingFallback(
                        "the ring: a lane read is not ahead of its dot's take in "
                        "one block",
                        "lanes",
                    )
                ready, wait = self._lane_wait(block, take, mark)
                place = {id(st): i for i, st in enumerate(block)}
                at = place[id(wait)]
                moved = {id(r) for r in mine if place[id(r)] < at}
                defined = {n for r in mine for n in _stored_names([r])}
                for statement in block[place[id(mine[0])] : at]:
                    if id(statement) in moved or not _read_names(statement) & defined:
                        continue
                    if not (
                        isinstance(statement, ast.Assign)
                        and all(
                            _effect_kind(c) == "pure" and not _is_load(c)
                            for c in ast.walk(statement.value)
                            if isinstance(c, ast.Call)
                        )
                    ):
                        raise RingFallback(
                            "the ring: a lane read feeds "
                            f"{ast.unparse(statement)} ahead of its step's wait",
                            "lanes",
                        )
                    moved.add(id(statement))
                    defined |= _stored_names([statement])
                for read in mine:
                    ast_rename(read, {_LANE_READY: ready})
                ordered = [st for st in block if id(st) in moved]
                kept = [st for st in block if id(st) not in moved]
                at = next(i for i, st in enumerate(kept) if st is wait)
                block[:] = [*kept[: at + 1], *ordered, *kept[at + 1 :]]
                # The counter steps after the take's (which moves with it,
                # ``gluon_pipeline.sink_waits``): the take reads it.
                counter = _link(
                    cast("int", mark.step), cast("int", mark.group), "lstep"
                )
                at = block.index(take) + 1
                tile = _arg(cast("ast.Call", _op(take, "take")), "tile")
                if at < len(block) and _stored_names([block[at]]) == _names(tile):
                    at += 1
                block.insert(at, statement_from_string(f"{counter} = {counter} + 1"))

    def _lane_wait(
        self, block: list[ast.stmt], take: ast.stmt, mark: gluon_ops.RingOp
    ) -> tuple[str, ast.stmt]:
        """The wait for lane step ``mark``'s accumulator in ``block``: (its
        result's name, its statement).  A step group's (``_step_groups``), or
        the dot's take split into the wait and its load (``acc_take`` into
        ``acc_wait`` and ``acc_load``).  The take frees the step's lane entry:
        its arguments positional (``sink_waits`` stops it at the counter's
        step, which reads one)."""
        call = cast("ast.Call", _op(take, "take"))
        n, tiles = (
            _given(call, k) or ast.Constant(v) for k, v in (("N", 0), ("TILES", 1))
        )
        if (given := _given(call, "ready")) is None:
            full, tile = (ast.unparse(_arg(call, k)) for k in ("full", "tile"))
            args = f"{full}, {tile}, {ast.unparse(tiles)}"
            ready, wait = _acc_wait(self.device_function, args)
            block.insert(block.index(take), wait)
        else:
            ready = ast.unparse(given)
            wait = next(
                st
                for st in block
                if isinstance(st, ast.Assign) and _stored_names([st]) == {ready}
            )
        kept = [_arg(call, k) for k in ("buffers", "empty", "tile")]
        links = [
            _link(cast("int", mark.step), cast("int", mark.group), k)
            for k in ("lempty", "lstep", "L")
        ]
        _acc_load(call, [*kept, _name(ready), n, tiles, *map(_name, links)])
        call.keywords = []
        return ready, wait

    def _live(self, a: torch.fx.Node, b: torch.fx.Node) -> bool:
        """Whether dots ``a`` and ``b``'s accumulators are live together: one
        dot's loop (a ring dot's own graph, ``gluon_ops.resident``) is, or
        holds, the other's, but two ``per_step`` dots' never are (each claims,
        commits and is taken at its statement, in the same order on either
        side)."""
        if a in self.per_step and b in self.per_step:
            return False
        mine, theirs = self._chain(a), self._chain(b)
        return mine[0] in theirs or theirs[0] in mine

    def _ahead(self, node: torch.fx.Node, key: object) -> int:
        """The tiles of ``node``'s merged ring that dots claimed before it hold
        while its accumulator is live: resident dots of its loop
        (``_acc_plan``).  Their claims sit ahead of the loop, their commits and
        takes after it in claim order, each stepping the counter by its tiles,
        so each finds the counter at the tile it claimed."""
        return sum(
            int(self.acc_views.get(dot, ("", "1"))[1])
            for dot, k in self.acc_keys.items()
            if k == key and dot is not node and self._live(node, dot)
        )

    def _tail(
        self, interp: GraphInterpreter, node: torch.fx.Node, dot_index: int
    ) -> _Tail | None:
        """The tail of a dot whose loop ``cross_loop_tmem_prefetch`` enables, else
        None; logs why an enabled loop takes none."""
        df = self.device_function
        env = CompileEnvironment.current()
        info = df.graph_info(node.graph)
        spec = env.config_spec.cross_loop_tmem_prefetch
        block_ids = info.block_ids if isinstance(info, ForLoopGraphInfo) else []
        if len(block_ids) != 1 or block_ids[0] not in spec.valid_block_ids():
            return None
        (block_id,) = block_ids
        counts = cast("list[int]", df.config.config.get(_TAIL_KEY, []))
        tiles = spec.config_get(counts, block_id, 0)
        if not tiles:
            return None
        graph = HostFunction.current().device_ir.tile_dependency_graph
        assert graph is not None
        if _tail_dot(cast("ForLoopGraphInfo", info), graph, False) is not node:
            return None
        self.tail_loops.add(block_id)
        load = _operand_a(node)
        site = self.sites.get(load)
        reason = None
        box = site.slot_type[1] if site is not None else ()
        if df.config.cross_loop_pipeline == "barrier":
            # Its phase loops share the roots' statements, and the tail's
            # rewrites (the fill, HEAD and TAIL) edit the first occurrence of
            # the loop in place, as if each statement occurred once.
            reason = "cross_loop_pipeline is 'barrier'"
        elif not self.mma[node]:
            reason = "its dot issues from the body"
        elif site is None or site.dot != dot_index:
            reason = "operand A is no slot of its dot's step"
        elif (
            site.tagged
            or site.slot_type[2] is not SlotLayout.SWIZZLED
            or site.descriptor.permutation  # pyrefly: ignore [missing-attribute]
        ):
            reason = "operand A's slot is tagged, unswizzled, padded or permuted"
        elif site.gather:
            reason = "operand A is a row gather"
        elif [
            s for s in self.sites.values() if (s.dot, s.group) == (site.dot, site.group)
        ] != [site]:
            reason = "another operand streams beside A in its producer's step"
        elif (
            len(tile := [d for d in box if d != 1]) != 2
            or tile[0] != _B200.TMEM_LANES
            or tile[1] * site.slot_type[0].itemsize != 128
        ):
            # A wider row would span several 128-byte swizzle units, which
            # ``tail_fill``'s copy of the slot does not handle.
            reason = (
                f"operand A's {list(box)} tiles: tensor memory takes 128 rows of "
                "128 bytes"
            )
        if reason is not None:
            _turn_away(block_id, reason)
            return None
        parent, _ = control_flow_parent_entries(df.graph_infos())[info.graph_id]
        if parent.target is not _for_loop:
            _turn_away(block_id, "a stepped loop")
            return None
        # Compile-time bounds: a dot issues from the MMA partition only then
        # (``gluon_ops.fresh_accumulator``).
        (start,), (end,) = cast("tuple[list[int], list[int]]", parent.args[1:3])
        stride = cast("int", env.block_sizes[block_id].from_config_assert(df.config))
        trip = -(-(end - start) // stride)
        fit = tiles is True
        if not fit and tiles > trip:
            raise exc.InvalidConfig(
                f"{_TAIL_KEY}[{spec.block_id_to_index(block_id)}]={tiles}: loop "
                f"{block_id} has {trip} steps"
            )
        return _Tail(
            load,
            self.acquires[load],
            start,
            stride,
            trip,
            block_id,
            trip if fit else tiles,
            fit,
        )

    @staticmethod
    def tmem_root(cg: GenerateAST) -> int | None:
        """The root whose code ``cg`` generates (its graph)."""
        root = cg.current_root_graph_info
        return None if root is None else root.graph_id

    def _chain(self, dot: torch.fx.Node) -> tuple[int, ...]:
        """The graph of ``dot`` and those around it (its loops' and branches'),
        innermost first, up to its root's."""
        parents = control_flow_parent_ids(self.device_function.graph_infos())
        graph: int | None = self.device_function.graph_info(dot.graph).graph_id
        chain = []
        while graph is not None:
            chain.append(graph)
            graph = parents.get(graph)
        return tuple(chain)

    def nested_tmem(
        self,
        dot: torch.fx.Node,
        tile: tuple[int, int],
        around_loop: bool,
        mma: bool = False,
    ) -> None:
        """Record tensor memory ``dot`` allocates in its root's code (``mma``: in
        the MMA partition): around its innermost loop (``around_loop``: live
        through that loop), else at the dot only."""
        chain = self._chain(dot)
        infos = {info.graph_id: info for info in self.device_function.graph_infos()}
        loops = (ForLoopGraphInfo, WhileLoopGraphInfo)
        loop = (
            next((g for g in chain if isinstance(infos[g], loops)), chain[-1])
            if around_loop
            else None
        )
        self.nested.append(_Nested(tile, dot, chain, loop, mma))

    def _acc_depth(self, key: tuple[tuple[int, ...], object]) -> int:
        """An accumulator ring's depth: the fills its MMA partition may run ahead
        of the body.  Depth past the fills a worker makes in a launch buys no
        overlap: a ring only one dot fills, once a task (its K loop directly in
        its root's body; not a statement's, ``per_step``), of a root a worker
        runs one task of a launch (``DeviceFunction.single_task_roots``) takes
        one accumulator; any other ring, and every ring while dots still take
        theirs (``acc_keyed``), _ACC_DEPTH.  (A resident dot sits in a K loop,
        never directly in its root graph.)"""
        dots = [dot for dot, k in self.acc_keys.items() if k == key]
        if not self.acc_keyed or len(dots) != 1 or dots[0] in self.per_step:
            return _ACC_DEPTH
        (dot,) = dots
        root = self.dot_roots.get(dot)
        if root is None or root not in self.device_function.single_task_roots:
            return _ACC_DEPTH
        return 1 if self._chain(dot)[1:2] == (root,) else _ACC_DEPTH

    def _carry_key(self, node: torch.fx.Node) -> tuple[object, ...]:
        """A carried dot's tensor memory and barriers (``_carried_chain``): one a
        shape, place among its loop's carried accumulators of that shape and
        loop depth, which loops at that depth (never live at once) take in
        turn."""
        first = _carried_chain(self.device_function, node)[0]
        shape = tuple(concrete_extents(first.meta["val"].shape)[-2:])
        peers = [
            n
            for n in first.graph.nodes
            if gluon_ops.is_dot(n)
            and _carried_chain(self.device_function, n)[:1] == [n]
            and tuple(concrete_extents(n.meta["val"].shape)[-2:]) == shape
        ]
        return shape, len(self._chain(first)), peers.index(first)

    @functools.cached_property
    def _carry_tiles(self) -> dict[tuple[object, ...], tuple[int, int]]:
        """The tensor memory of every carried accumulator the loops may hand off
        (``_carry_key``): all the kernel's, known before any ring is sized;
        none if they alone overfill a CTA's share (the body issues their
        dots)."""
        df = self.device_function
        tiles = {
            self._carry_key(n): cast("tuple[int, int]", self._carry_key(n)[0])
            for info in df.graph_infos()
            for n in info.graph.nodes
            if gluon_ops.is_dot(n) and _carried_chain(df, n)[:1] == [n]
        }
        return tiles if _tmem_columns([*tiles.values()]) <= self._tmem_share() else {}

    def _tmem_left(
        self,
        *rings: tuple[int, ...],
        operand: tuple[tuple[object, ...], torch.dtype, int] | None = None,
    ) -> int:
        """Tensor-memory columns of a CTA (``_tmem_share``) the accumulator rings
        (and ``rings`` more, _ACC_DEPTH each), the carried accumulators (all
        the loops', ahead of the rings sized before them) with their operands in
        tensor memory (and ``operand`` more: its carry, dtype and columns),
        which Triton places beside them (in their lanes), the channels'
        block-scale buffers and the root taking the most beside them leave: its
        other dots' tensor memory and the block scales they allocate."""
        carries = dict(self._carry_tiles)
        operands = [
            (cast("tuple[object, ...]", k[0]), d, c)
            for k, (_, d, _, c, tmem) in self.carried.items()
            if tmem
        ]
        for key, dtype, cols in [*operands, *([operand] if operand else [])]:
            rows, width = carries[key]
            carries[key] = (rows, width + cols * dtype.itemsize // 4)
        acc = [
            *(
                (m, n * self._acc_depth(key))
                for key in self.acc_rings
                for m, n in [key[0]]
            ),
            *((m, n * _ACC_DEPTH) for m, n in rings),
            *carries.values(),
            *(
                (128, gluon_ops.scale_columns(s.rows, s.cols))
                for s in self.scale_slots.values()
                for _ in range(self.scale_buffers)
            ),
        ]
        return self._tmem_share() - _tmem_peak(acc, self.nested)

    def _shareable(
        self, node: torch.fx.Node, readers: frozenset[torch.fx.Node]
    ) -> bool:
        """Whether ``readers``, the dots reading ``node``'s tile, share one slot
        (``_take_shared``): two or more tcgen05 dots, none a block-scaled one
        (its MMA frees its slot through its scales' path), unless a regeneration
        turned shared slots off."""
        if len(readers) < 2:
            return False
        if (why := CompileEnvironment.current().ring_off.get("shares")) is not None:
            log.info("the ring: %s: a slot a reader (%s)", node.name, why)
            return False
        if any(d in self.register_dots or d.target is dot_scaled for d in readers):
            log.info(
                "the ring: %s: a slot a reader (a register or scaled dot)", node.name
            )
            return False
        return True

    def _take_shared(self, cg: GenerateAST, node: torch.fx.Node, name: str) -> str:
        """The slot of shared operand ``name`` for its reader ``node``: its first
        reader acquires it in the reader's own step, whose number it captures
        (the step's counter moves on at that reader's dot as for any step), and
        keeps the slot (its MMA ``KEEP``s); a later reader reads the same slot
        with no acquire.  The step's slot is freed once, after the last MMA
        reading any shared slot of the step: by that MMA, or a commit after it
        (a commit tracks every earlier MMA of the thread), in
        ``codegen_node``, which falls back (``RingFallback`` "shares") where
        the readers would deadlock or lose that order (``_share_bound``,
        partitions)."""
        load = self.deferred[name][0]
        share = self.shares.get(name)
        if share is None:
            _, tensor, indexing, group, swizzle = self.deferred[name]
            step = self.dots.setdefault(node, len(self.dots))
            slot, _ = self._acquire(
                cg,
                (load, node),
                tensor,
                indexing,
                step,
                group,
                swizzle,
                stack=self.stack_parts.get(name),
            )
            taken = self.device_function.new_var("ring_taken")
            capture = statement_from_string(f"{taken} = {_link(step, group, 'step')}")
            capture._plan = gluon_ops.RingOp("capture", step=step, group=group)  # pyrefly: ignore [missing-attribute]
            cg.add_statement(capture)
            self.shares[name] = _Share(
                load, step, slot, taken, node, {node}, len(self.dots)
            )
            return slot
        share.seen.add(node)
        self.share_reads.setdefault(node, []).append(name)
        return share.slot

    def _share_bound(self, share: _Share) -> None:
        """``RingFallback`` "shares" where a later reader could wait for a step
        the producer cannot fill before the reader frees the shared slot: more
        steps opened from the take's through the reader's own (its acquires
        done) than the ring's other slots, counted as the dots of the load's
        graph (a dot of another graph, an inner loop's or a branch's, opens
        any number of them)."""
        later = [d for d, i in self.dots.items() if i > share.dot]
        if any(
            not isinstance(d, torch.fx.Node) or d.graph is not share.load.graph
            for d in later
        ):
            raise RingFallback(
                f"{share.load.name}: ring steps of another block open under its slot",
                "shares",
            )
        if (opened := len(self.dots) - share.opened) > self.depth - 1:
            raise RingFallback(
                f"{share.load.name}: {opened} ring steps open under its slot, "
                f"{self.depth} slots",
                "shares",
            )

    def _share_commit(self, cg: GenerateAST, step: int) -> None:
        """Free ``step``'s slot, its shared slots' last reader's MMA issued."""
        share = next(s for s in self.shares.values() if s.dot == step)
        group = min(s.group for s in self.sites.values() if s.dot == step)
        empty, depth = (_link(step, group, n) for n in ("empty", "depth"))
        free = statement_from_string(
            f"{ALIAS}.ring_commit({empty}, {share.taken}, {depth})"
        )
        free._plan = gluon_ops.RingOp("free", step=step, group=group)  # pyrefly: ignore [missing-attribute]
        cg.add_statement(free)

    def _take_deferred(
        self, interp: GraphInterpreter, node: torch.fx.Node
    ) -> dict[torch.fx.Node, object]:
        """Acquire the dot's own slot of each deferred operand it reads; returns the
        bindings it replaced."""
        replaced: dict[torch.fx.Node, object] = {}
        env = cast("dict[torch.fx.Node, object]", interp.env)
        cg = cast("GenerateAST", interp.cg)
        taken: dict[str, str] = {}  # one slot per tile, even read as both operands
        for position in gluon_ops.operands(node.target):
            operand = cast("torch.fx.Node", node.args[position])
            value = env.get(operand)
            if not isinstance(value, SharedValue):
                continue
            slots, read = {}, _names(value.expr)
            # A stacked operand reads its boxes (in their order).
            stacks = {
                n: sorted(
                    (b for b, part in self.stack_parts.items() if part[0] is cat),
                    key=lambda b: self.stack_parts[b][1],
                )
                for n, cat in self.stack_values.items()
                if n in read
            }
            read |= {b for boxes in stacks.values() for b in boxes}
            # In the loads' order (a set's varies from run to run).
            for name in (n for n in self.deferred if n in read):
                if name not in taken and name in self.shared:
                    taken[name] = self._take_shared(cg, node, name)
                elif name not in taken:
                    load, tensor, indexing, group, swizzle = self.deferred[name]
                    step = self.dots.setdefault(node, len(self.dots))
                    taken[name], _ = self._acquire(
                        cg,
                        (load, node),
                        tensor,
                        indexing,
                        step,
                        group,
                        swizzle,
                        stack=self.stack_parts.get(name),
                    )
                slots[name] = taken[name]
            for name, boxes in stacks.items():
                sites = [
                    self.sites[
                        (
                            self.deferred[b][0],
                            self.shares[b].first if b in self.shares else node,
                        )
                    ]
                    for b in boxes
                ]
                slots[name] = self._stacked(
                    cg, self.stack_values[name], sites, slots[boxes[0]]
                )
            if slots:
                replaced[operand] = value
                expr = cast("ast.AST", clone_ast(value.expr))
                env[operand] = SharedValue(ast_rename(expr, slots))
        return replaced

    def _group(self, node: torch.fx.Node, tensor: torch.Tensor) -> int | None:
        """Ungated if nothing writes the load's allocation (``_launch_writes``),
        gated if only other roots do and waits a producer can keep order the
        roots (``_waits_order_roots``), else None (a plain load)."""
        allocation = _allocation(tensor)
        if (written := _launch_writes()) is not None and allocation not in written:
            return _UNGATED
        if written is None or (roots := _roots()) is None:
            return None
        writers = roots.get(allocation, (set(), set()))[0]
        graph = HostFunction.current().device_ir.tile_dependency_graph
        own = {graph.accesses[i].root for i in node.meta[TILE_ACCESS_META]}  # pyrefly: ignore [missing-attribute]
        if not writers or writers & own or not _waits_order_roots(self.device_function):
            return None
        return _GATED

    def slots(self) -> set[str]:
        """The names of the ring slots the body's code reads so far (acquired
        and shared ones, and stacked operands': ``_stacked``'s and their
        placeholders, ``_stack``)."""
        return {
            *(v for v in self.acquires.values() if isinstance(v, str)),
            *(s.slot for s in self.shares.values()),
            *self.stacked.values(),
            *self.stack_values,
        }

    def _tmem_share(self) -> int:
        """Tensor-memory columns of a CTA: a power of two, ``num_sm_multiplier``
        CTAs a SM."""
        df = self.device_function
        ctas = df.config.num_sm_multiplier
        return 1 << ((_TMEM_COLUMNS // ctas).bit_length() - 1)

    def _emit_scale_buffers(self) -> None:
        """Give each channel's block scales a buffer per slot (``depth``) if the
        tensor memory the accumulator rings and the roots leave a CTA holds them
        (ahead of the tails); else its scaled dots allocate their own scales,
        each root's, and wait for their MMAs (the partitions bind the
        ``slot_scales`` names to ``None``)."""
        if not self.scale_slots:
            return
        self.scale_buffers = self.depth
        if self._tmem_left() >= 0:
            return
        self.scale_buffers = 0
        for (mma, *_), slots in self.scale_slots.items():
            for dot, tile in slots.dots:
                self.nested_tmem(dot, tile, False, mma)
        log.info(
            "gluon ring: no tensor memory for a block-scale buffer per slot; "
            "scaled dots allocate their own and wait for their MMAs"
        )
        if self._tmem_left() < 0:
            raise RingFallback("the ring: no tensor memory for its block scales")

    # -- tails: a K loop's last steps' operand A in tensor memory

    def _emit_tails(
        self, body: ast.FunctionDef
    ) -> tuple[list[tuple[str, str, int, int, int]], dict[str, str]]:
        """Give each tail its configured tiles: a buffer per tile shape, of the
        most its loops take, in program order (a fill follows the loop that last
        read its buffer: ``_emit_tail``), in the tensor memory a CTA has beside
        the accumulator rings, block-scale buffers and the dots' own (a count it
        cannot hold is an invalid config); returns the buffers (name,
        descriptor, tiles, a tile's rows and columns), and the sites of tails
        taking every step of their loop, each to its fill's site: their steps
        load nothing, so they may take no slot bytes (``_lanes``)."""
        # An enabled loop whose dot never reached ``_tail`` read no ring slot
        # (``codegen_node`` lowers such a dot as without the ring).
        spec = CompileEnvironment.current().config_spec.cross_loop_tmem_prefetch
        counts = cast(
            "list[int | bool]", self.device_function.config.config.get(_TAIL_KEY)
        )
        for block_id in spec.valid_block_ids() if counts else ():
            if spec.config_get(counts, block_id, 0) and (
                block_id not in self.tail_loops
            ):
                _turn_away(block_id, "its dot reads no ring slot")
        left = self._tmem_left()
        tailed: dict[str, str] = {}
        shapes: dict[tuple[object, ...], list[_Tail]] = {}
        for tail in self.tails:
            shapes.setdefault(self.sites[tail.load].tile, []).append(tail)
        buffers: list[tuple[str, str, int, int, int]] = []
        for tails in shapes.values():
            site = self.sites[tails[0].load]
            # A kernel with a tail fills no operand (``_fill``): its slots are TMA's.
            assert site.descriptor is not None
            dtype, rows, cols = cast("tuple[torch.dtype, int, int]", site.tile)
            tile = _tmem_columns([(rows, cols * dtype.itemsize // 4)])
            buffer = f"_helion_ring_tail{len(buffers)}"
            for tail in tails:
                if tail.fit:  # True (deprecated): every step that fits beside the rest
                    tail.tiles = min(tail.trip, left // tile)
                    if not tail.tiles:
                        _turn_away(
                            tail.block_id,
                            f"{left} tensor-memory columns left, a tile takes {tile}",
                        )
            emitted = [t for t in tails if t.tiles and self._emit_tail(body, t, buffer)]
            if not emitted:
                continue
            # A tail over its loop's every step: the site's A box may take no slot
            # bytes, its puts naming its fill's slot (``_lanes``).
            tailed.update(
                (self.sites[t.load].name, self.sites[t].name)
                for t in emitted
                if t.tiles >= t.trip
            )
            tiles = max(t.tiles for t in emitted)
            if tiles * tile > left:
                raise exc.InvalidConfig(
                    f"{_TAIL_KEY}: {tiles} tiles of {site.descriptor.name} take "
                    f"{tiles * tile} tensor-memory columns, {left} left beside the "
                    "accumulator rings, block-scale buffers and the dots' own"
                )
            left -= tiles * tile
            buffers.append((buffer, site.descriptor.name, tiles, rows, cols))
        return buffers, tailed

    def _emit_tail(self, body: ast.FunctionDef, tail: _Tail, buffer: str) -> bool:
        """The loop's last ``tail.tiles`` steps read A from ``buffer``: ring steps of
        their own fill it (A's producer loads the tiles through the slots, the
        other producers skip, the MMA partition copies each into tensor memory),
        and in the loop A's producer only arrives on those steps.  The fill goes
        ahead of the task's dependency waits, so the gated producers skip its
        steps and the tiles stream while the task waits."""
        site = self.sites[tail.load]
        # The loop and statement acquiring the slot, and the MMA reading it.
        loop, at = next(
            (s, i)
            for b in _blocks(body)
            for s in b
            if isinstance(s, ast.For)
            for i, st in enumerate(s.body)
            if isinstance(st, ast.Assign) and tail.slot in _stored_names([st])
        )
        var = cast("ast.Name", loop.target).id
        acquire = _op(loop.body[at], "acquire")
        assert acquire is not None
        (mma,) = [
            c
            for st in ast.walk(loop)
            if (c := _op(st, "mma")) is not None and tail.slot in _names(_arg(c, "a"))
        ]
        coordinates = _slice(loop.body[:at], _names(_arg(acquire, "coords")))
        if any(
            _is_load(c) or _may_write(c) or _is_tl_call(c, None, _MODULES)
            for c in (n for st in coordinates for n in ast.walk(st))
            if isinstance(c, ast.Call)
        ):
            _turn_away(
                tail.block_id,
                "A's coordinates load, write or call a ring or Gluon helper",
            )
            return False
        # What the fill steps read, the acquire's coordinates included: from
        # before the loop, as the fill runs ahead of it, so nothing the loop
        # updates (a carried value would be its initial one) but the channel
        # state the fill steps take their own of.
        steps = [*coordinates, loop.body[at]]
        reads = _free_names(steps) - {var}
        fill = len(self.dots)
        links = {
            _link(site.dot, site.group, n): _link(fill, site.group, n)
            for n in ("full", "empty", "step", "bytes")
        }
        if carried := (reads - links.keys()) & _stored_names(loop.body):
            _turn_away(
                tail.block_id,
                f"A's coordinates read {', '.join(sorted(carried))}, which the "
                "loop updates",
            )
            return False
        if (
            where := self._fill_point(body, loop, reads, buffer, tail.block_id)
        ) is None:
            return False
        block, point = where
        log.info(
            "%s: loop %d: %d of %d steps",
            _TAIL_KEY,
            tail.block_id,
            tail.tiles,
            tail.trip,
        )
        split = tail.start + (tail.trip - tail.tiles) * tail.stride
        stop = tail.start + tail.trip * tail.stride
        index = f"({var} - {split}) // {tail.stride}"
        self.dots[tail] = fill
        self.mma[tail] = True
        self.sites[tail] = filled = dataclasses.replace(
            site, dot=fill, name=f"_helion_ring_site{len(self.sites)}"
        )
        slot = self.device_function.new_var("ring_tail_slot")
        step = cast(
            "ast.Assign",
            ast_rename(
                cast("ast.stmt", clone_ast(loop.body[at])),
                {
                    tail.slot: slot,
                    site.name: filled.name,
                    f"{site.name}_box": f"{filled.name}_box",
                    **links,
                },
            ),
        )
        step._plan = gluon_ops.RingOp("acquire", step=fill, group=site.group)  # pyrefly: ignore [missing-attribute]
        empty, counter, depth = (
            _link(fill, site.group, n) for n in ("empty", "step", "depth")
        )
        filling = create(
            ast.For,
            target=create(ast.Name, id=var, ctx=ast.Store()),
            iter=expr_from_string(f"tl.range({split}, {stop}, {tail.stride})"),
            body=[
                *(cast("ast.stmt", clone_ast(st)) for st in coordinates),
                step,
                statement_from_string(
                    f"{ALIAS}.tail_fill({slot}, {empty}, {counter}, {depth}, "
                    f"{buffer}, {index})"
                ),
                statement_from_string(f"{counter} = {counter} + 1"),
            ],
            orelse=[],
            type_comment=None,
        )
        block.insert(point, filling)
        acquire.keywords.append(
            create(ast.keyword, arg="HEAD", value=expr_from_string(f"{var} < {split}"))
        )
        mma.keywords += [
            create(ast.keyword, arg="TAIL", value=_name(buffer)),
            create(ast.keyword, arg="TAIL_INDEX", value=expr_from_string(index)),
        ]
        return True

    def _fill_point(
        self,
        body: ast.FunctionDef,
        loop: ast.For,
        reads: set[str],
        buffer: str,
        block_id: int,
    ) -> tuple[list[ast.stmt], int] | None:
        """Where a tail's fill goes: in the loop's block, past the last statement
        reading ``buffer`` (an earlier tail's loop) and those defining the names
        the fill ``reads``, ahead of the task's first dependency wait; None
        (logged) if a wait comes before any of them, or if the loop sits in
        another loop of its task (the fill would rerun there, after the task's
        waits, and two tails' loops nested would refill tiles the outer one's
        tail steps read)."""
        waits = self.device_function.sync_names("wait")

        def waiting(statements: list[ast.stmt]) -> bool:
            return bool(_stored_names(statements) & waits)

        path = _path(body.body, loop)
        loops = [b[i] for b, i in path[:-1] if isinstance(b[i], (ast.For, ast.While))]
        if len(loops) > 1:  # the task loop, and another around the K loop
            _turn_away(block_id, "inside another loop of its task")
            return None
        # No wait may precede the loop's block within the task, nor the task
        # loop within its root (a root barrier's): the statements ahead of it
        # past any other root's task loop (roots sharing the CTAs' range).
        for block, index in reversed(path[:-1]):
            task = isinstance(block[index], (ast.For, ast.While))
            if waiting(_since_loops(block[:index]) if task else block[:index]):
                _turn_away(
                    block_id,
                    "a dependency wait precedes "
                    + ("its task loop" if task else "the loop's block"),
                )
                return None
            if task:
                break
        block, at = path[-1]
        low = max((i + 1 for i in range(at) if buffer in _names(block[i])), default=0)
        defined = max(
            (i + 1 for i in range(at) if _stored_names([block[i]]) & reads),
            default=0,
        )
        point = next((i for i in range(at) if waiting([block[i]])), at)
        if low > point:
            _turn_away(
                block_id,
                "an earlier loop reading its tensor-memory buffer follows a "
                "dependency wait",
            )
            return None
        if defined > point:
            _turn_away(block_id, "A's coordinates follow a dependency wait")
            return None
        return block, point

    # -- the ring kernel

    def release_post(self, word: str, ptrs: str, world: int, lanes: int) -> ast.stmt:
        """The body's post of a keyed peer release
        (``word``: its counter word in the ``ptrs`` table, added on ``world``
        ranks over ``lanes``), which the publisher partition issues."""
        assert self.releases in (None, (ptrs, world, lanes))
        self.releases = (ptrs, world, lanes)
        return statement_from_string(
            f"{_RELEASE_STEP} = {ALIAS}.release_post({_RELEASE_WORDS}, "
            f"{_RELEASE_FULL}, {_RELEASE_EMPTY}, {_RELEASE_COUNT}, {_RELEASE_STEP}, "
            f"{_RELEASE_S}, tl.cast({word}, tl.uint64))"
        )

    def emit(self, body: ast.FunctionDef) -> list[ast.stmt]:
        """The partitions and the ring kernel launching them."""
        for slot, share in self.shares.items():
            if share.seen != self.shared[slot]:
                # (A reader never issued: nothing would free the slot.)
                raise RingFallback(
                    f"{share.load.name}: a reader never issued", "shares"
                )
        # A tail's fill opens its steps in its root's task, ahead of its loop
        # (``_fill_point``): under a shared slot of that root's, maybe more than
        # the ring's other slots (``_share_bound``); another root's slots its
        # task freed.
        filled = {self._chain(t.load)[-1] for t in self.tails if t.tiles}
        if any(self._chain(s.first)[-1] in filled for s in self.shares.values()):
            raise RingFallback("shared slots beside a tail's fill steps", "shares")
        name, arguments = body.name, [a.arg for a in body.args.args]
        df = self.device_function
        pre_wait = _lift_pre_wait(body, df)
        launch_state = _launch_state(body, df)
        region = self._region(body, launch_state)
        manual = cast("list[int] | None", df.config.config.get("worker_registers"))
        functions, workers, regs, maxnreg = region.registers(df, manual)
        tasks = [
            f"({fn.name}, ({', '.join(a.arg for a in fn.args.args)},))"
            if fn.args.args
            else f"({fn.name}, ())"
            for fn in functions
        ]
        warps = [w for w, _ in workers]
        specialize = (
            f"gl.warp_specialize([{', '.join(tasks)}], "
            f"[{', '.join(map(str, warps))}], [{', '.join(map(str, regs))}])"
        )
        # The pre-wait loops first: their prefetches go out earliest.
        setup = [] if pre_wait is None else [f"{pre_wait.name}({', '.join(arguments)})"]
        setup += region.setup
        transports = dsmem_transports(df)
        if transports:
            setup.append(ast.unparse(cluster_entry(transports)))
        if region.returns:
            setup.append(f"{', '.join(region.returns)}, = {specialize}")
        else:
            setup.append(specialize)
        if launch_state is not None:
            # The launch state is rewritten once every partition has read it.
            finish, names = launch_state[1], launch_state[2]
            setup.append(f"{finish.name}({', '.join([*arguments, *names])})")
        if transports:
            setup.append(ast.unparse(cluster_exit(transports)))
        shell = _function(
            name, region.shell_arguments, list(map(statement_from_string, setup))
        )
        # The launched shell takes the kernel's decorators (its specialization
        # options) and, several CTAs a SM, their share of the register file.
        shell.decorator_list = cast("list[ast.expr]", clone_ast(body.decorator_list))
        if df.config.num_sm_multiplier > 1:
            _decorate(shell, "maxnreg", maxnreg)
        df.codegen.module_statements.extend(
            statement_from_string(f"{constant} = tl.constexpr({value})")
            for constant, value in region.constants
        )
        prologue = [] if launch_state is None else list(launch_state[:2])
        if pre_wait is not None:
            prologue.insert(0, pre_wait)
        return [*prologue, *functions, shell]

    def _region(
        self,
        body: ast.FunctionDef,
        launch_state: tuple[ast.FunctionDef, ast.FunctionDef, list[str], list[str]]
        | None,
    ) -> _Region:
        """The kernel's partitions (``body`` its statements), buffers and
        barriers."""
        name, arguments = body.name, [a.arg for a in body.args.args]
        df = self.device_function
        self.acc_keyed = True
        counts, later = self._step_groups(body)
        self._place_lane_reads(body)
        if self._tmem_left() < 0:
            # The one check whether the rings fit: each at its depth, beside the
            # rest of the CTA's tensor memory.  Short, they merge per row class;
            # still short (or no merge holds them), the per-step dots issue from
            # the body and the rest merge again; then the ring falls back.
            env = CompileEnvironment.current()
            if counts:
                raise AccRingsShort(None, groups=True)
            if env.acc_merged is None and (plan := self._acc_plan()):
                raise AccRingsShort(plan)
            if not env.acc_steps_body and self.per_step:
                raise AccRingsShort(None)
            raise RingFallback("the ring: no tensor memory for its accumulator rings")
        self._emit_scale_buffers()
        tails, tailed = self._emit_tails(body)
        # A channel carries the steps of one issuing partition; a group without
        # operands in a step arrives from its skip.
        issuer, channels = self._channels()
        group_puts: dict[int, set[str]] = {}
        mma: set[str] = set()
        rename: dict[str, str] = {}
        expects: dict[tuple[int, int], int] = {}
        steps: dict[tuple[int, int], list[_Site]] = {}
        dot_groups: dict[int, set[int]] = {}
        channel_groups: dict[bool, set[int]] = {}
        for site in self.sites.values():
            channel = channels[issuer[site.dot]]
            for link in ("full", "empty", "step", "depth"):
                rename[_link(site.dot, site.group, link)] = _channel(
                    _DEPTH_NAME if link == "depth" else link, channel
                )
            if site.lane:
                for link in ("lempty", "lstep", "L"):
                    rename[_link(site.dot, site.group, link)] = _channel(link, channel)
            if site.descriptor is not None:
                # (A filled operand's group arrives from the body.)
                group_puts.setdefault(site.group, set()).add(
                    _link(site.dot, site.group, "bytes")
                )
            if issuer[site.dot]:
                mma |= {_channel("full", channel), _channel("empty", channel)}
            if not site.lane:  # (a lane box takes no slot bytes)
                steps.setdefault((channel, site.dot), []).append(site)
            # A tagged or filled operand's bytes are stores, which its last put
            # (its fill) arrives for.
            key = (site.dot, site.group)
            stored = site.tagged or site.descriptor is None
            expects[key] = expects.get(key, 0) + (0 if stored else site.tx_bytes)
            dot_groups.setdefault(site.dot, set()).add(site.group)
            channel_groups.setdefault(issuer[site.dot], set()).add(site.group)
        # Tagged puts' geometry by box; by a group step's last box, the step's
        # tagged operands (box, site, first), which complete there.
        tagged: dict[str, tuple[int, ...]] = {}
        group_boxes: dict[str, list[tuple[str, str, bool]]] = {}
        for dot, group in list(expects):
            mine = [s for s in self.sites.values() if (s.dot, s.group) == (dot, group)]
            if not any(s.tagged for s in mine):
                continue
            if not all(s.tagged for s in mine):
                if any(s.lane for s in mine):
                    raise RingFallback(
                        "the ring: a lane box beside its step's tagged operands",
                        "lanes",
                    )
                raise TaggedRefusal(
                    "T6: a ring step's operands of one group mix tagged and TMA ones"
                )
            tagged |= {f"{s.name}_box": cast("tuple[int, ...]", s.tagged) for s in mine}
            group_boxes[f"{mine[-1].name}_box"] = [
                (f"{s.name}_box", s.name, s is mine[0]) for s in mine
            ]
        # Each producer replays every step of its channel; without operands a skip.
        # A group that only filled operands make has no producer: on a step
        # without one, the step's first streaming producer arrives for it (or
        # waits only, where the body passes the step and arrives).
        streamed: dict[int, set[int]] = {}
        for site in self.sites.values():
            if site.descriptor is not None:
                streamed.setdefault(site.dot, set()).add(site.group)
        # The body waits for a filled slot only at the steps it fills, while the
        # channel's other dots step between them.  At each other step of a filled
        # channel that a fill may follow, the body waits for the slot as the
        # producers do (unthrottled, it could run two phases ahead of the MMA's
        # frees) and arrives for its filled groups in place of their stand-in
        # producer: else the MMA would free that step's slot without it, a lap
        # ahead of a lagging body (a body-only root before the steps), and its
        # parity wait would alias.
        passed, passing = self._passing(body.body)
        body_arrives: dict[int, set[int]] = {}
        for step in passing:
            dot = passed[step]
            groups = {
                s.group
                for s in self.sites.values()
                if s.descriptor is None and issuer[s.dot] == issuer[dot]
            }
            # (Known only here, once every root's sites and the body's loops
            # are: the kernel is generated again without fills.)
            if groups & dot_groups[dot] or (tagged and _GATED in groups):
                raise RingFallback(
                    "the ring: a filled operand's group streams on another step "
                    "of its channel (or tagged pollers arrive for it), where the "
                    "body cannot arrive for it",
                    "fills",
                )
            body_arrives[dot] = groups
        skips: dict[str, list[ast.stmt]] = {}
        for dot, groups in dot_groups.items():
            lead = min(groups)
            for group in channel_groups[issuer[dot]] - groups:
                for link in ("full", "empty", "step", "depth"):
                    rename[_link(dot, group, link)] = rename[_link(dot, lead, link)]
                owner = group if group in group_puts else min(streamed[dot])
                if owner != group and owner == _GATED and tagged:
                    # Each tagged poller would keep the stand-in arrival.
                    raise RingFallback(
                        "the ring: tagged pollers would each arrive for a filled "
                        "operand's group that no producer streams",
                        "fills",
                    )
                group_puts[owner].add(_link(dot, owner, "bytes"))
                expects[(dot, group)] = 0
                # (Where the body passes, it arrives for a filled group.)
                arrive = group not in body_arrives.get(dot, ())
                skips.setdefault(_link(dot, lead, "step"), []).append(
                    _ring_skip(dot, group, owner, arrive)
                )
        # A filled step's own group's producers wait for its slot without
        # arriving (the body arrives): each producer stays in phase.
        for site in self.sites.values():
            if site.descriptor is None and site.group in group_puts:
                group_puts[site.group].add(_link(site.dot, site.group, "bytes"))
                skips.setdefault(
                    _link(site.dot, min(dot_groups[site.dot]), "step"), []
                ).append(_ring_skip(site.dot, site.group, site.group, False))
        for step in sorted(passing):
            dot = passed[step]
            arrivals = len(body_arrives[dot])
            skips.setdefault(step, []).append(
                statement_from_string(
                    f"{ALIAS}.ring_pass("
                    f"{_links(dot, min(dot_groups[dot]), 'full', 'empty', 'step', 'depth')}, "
                    f"{arrivals})"
                )
            )
        body.body = _with_skips(body.body, skips)
        packed = self._pack_loops(body, steps, channels, rename, expects, tailed)
        # Every channel streams at num_stages: a ring the CTA's shared memory
        # cannot hold is the config's to fix (Triton rejects it as out of
        # resources).
        buffers, views, box = self._lanes(
            channels.values(), steps, rename, tailed, packed
        )
        lane_rings = self._lane_buffers(channels, issuer, rename, box)
        ast_rename(body, rename)
        # The completing put reads each tagged operand's slot (after renames).
        for boxes in group_boxes.values():
            boxes[:] = [(b, rename[site], first) for b, site, first in boxes]
        claims = _take_claims(body.body, df.sync_names("claim"))
        ids = list(channels.values())
        # (A step group's later rings hold buffers only: the group's first
        # ring's barriers and counter are theirs, ``_step_groups``.)
        accs = [
            _acc(index)[:1] if index in later else _acc(index)
            for index in self.acc_rings.values()
        ]
        holds = [(shape, _held(i)) for i, (_, shape) in enumerate(self.held.values())]
        carries = [(c[1:], _carry(c[0])) for c in self.carries.values()]
        operands = [(c[1:], _operand(c[0])) for c in self.carried.values()]
        body.body[:0] = [
            statement_from_string(f"{counter} = tl.full([], 0, tl.int32)")
            for counter in [
                *(_channel("step", c) for c in ids),
                *(_channel("lstep", c) for c, *_ in lane_rings),
                *(acc[3] for acc in accs if len(acc) > 1),
                *(names[3] for _, names in holds),
                *(names[3] for _, names in carries),
                *([_TASK_STEP] if claims else []),
                *([_RELEASE_STEP] if self.releases is not None else []),
            ]
        ]
        mma |= {n for acc in accs for n in acc}
        timeline = (
            df.timeline if df.timeline is not None and df.timeline.steps else None
        )
        producers = {
            group: _Slice(df, puts, group == _GATED, tagged=(tagged, group_boxes))
            for group, puts in sorted(group_puts.items())
        }
        slices = [(f"producer{group}", s) for group, s in producers.items()]
        pollers = 1
        if tagged and _GATED in producers:
            # More pollers of the gated group's tagged steps (at most one a
            # slot); each arrives on every step.
            pollers = min(_TAGGED_POLLERS, self.depth)
            producers[_GATED].owner = (0, pollers)
            slices += [
                (
                    f"producer{_GATED}_{i}",
                    _Slice(
                        df,
                        group_puts[_GATED],
                        True,
                        tagged=(tagged, group_boxes),
                        owner=(i, pollers),
                    ),
                )
                for i in range(1, pollers)
            ]
        if any(issuer.values()):
            slices.append(("mma", _Slice(df, None, False, mma)))
        task_depth = _ACC_DEPTH + 1
        if claims and _claims_lead(body.body, claims, group_puts.get(_UNGATED)):
            producers[_UNGATED].claims = claims
            task_depth = self.depth + _ACC_DEPTH + 1
        elif claims:
            slices.append(("claimer", _Slice(df, set(), False, claims=claims)))
        stamps: dict[str, set[str]] = {}
        if timeline is not None:
            # Every slice holding a role writes its stamps: a role several hold
            # (the gated producer's pollers) shares its task words.
            held = collections.Counter(r for _, s in slices for r in _roles(s))
            shared = {role for role, count in held.items() if count > 1}
            stamps = _stamp_ring(body.body, timeline, channels, group_puts, mma, shared)
            for _suffix, body_slice in slices:
                _stamp_slice(body_slice, stamps, timeline, shared)
        # The weight producer paces its first fill (one load in flight) beside
        # gated producers on CTAs running a loading root ahead of the ring: there
        # the fill is a prefetch whose bulk loads would queue that root's; on the
        # others it is the critical path.
        ahead = _loading_ahead(body.body, df)
        pace = int(_UNGATED in group_puts and _GATED in group_puts)
        partitions: list[ast.FunctionDef] = []
        workers: list[tuple[int, bool]] = []  # (warps, MMA side storing tensors)
        tensors: list[bool] = []  # (each computes tensor values: _floor)
        # Every partition but the body slices one order of the MMA side.
        waits = df.sync_names("wait")
        rotations = {
            packed: _rotated_body(body.body, mma, waits, packed)
            for packed in (True, False)
        }
        for suffix, body_slice in slices:
            rotated = rotations[suffix == "mma"]
            partition_body, read = _partition(rotated, body_slice)
            if body_slice.gated or read:
                # A partition reading what other roots write keeps the waits
                # ordering its reads.
                names = _all_names(partition_body) if body_slice.gated else read
                storage = _argument_allocations(df)
                body_slice.reads = frozenset(storage[n] for n in names if n in storage)
                body_slice.gated = True
                partition_body, read = _partition(rotated, body_slice)
            if read:
                raise RingFallback(
                    f"the ring: a ring partition reads {sorted(read)}, "
                    "which this kernel writes"
                )
            if body_slice.puts and not body_slice.gated:
                partition_body = _rows_ahead(partition_body)
            if pace and body_slice.weights:
                stepped = _all_names(partition_body)
                partition_body = _paced_fill(
                    partition_body,
                    [c for c in ids if _channel("step", c) in stepped],
                    pace,
                    df.sync_names("wait"),
                    _any(ahead),
                )
            if body_slice.claims is not None and body_slice.puts:
                stepped = _all_names(partition_body)
                partition_body = _paced_claims(
                    partition_body,
                    [
                        _channel("step", c)
                        for c in ids
                        if _channel("step", c) in stepped
                    ],
                )
            # Warps: producers 2, an MMA side storing scales 4, scalar-only 1.
            stores = body_slice.puts is None and self.mma_tensors
            tensors.append(_computes_tensors(partition_body))
            warps = 4 if stores else 2
            if not (stores or tensors[-1]):
                warps = 1
            workers.append((min(df.config.num_warps, warps), stores))
            partitions.append(_function(f"{name}_{suffix}", body.args, partition_body))
        if transports := dsmem_transports(df):
            # A dsmem send lays its tile over ``num_warps`` warps (C3,
            # ``cross_loop_dsmem``): the body's.  A receive reads its slab in
            # any partition's layout.  The entries whose sends (by the barrier
            # each names) sit in a narrower partition are refused.
            barriers = {
                ast.literal_eval(node.args[3])
                for (warps, _), partition in zip(workers, partitions, strict=True)
                if warps != df.config.num_warps
                for node in ast.walk(partition)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "cluster_send"
            }
            if barriers:
                raise config_refusal(
                    {a: t for a, t in transports.items() if t.barrier in barriers},
                    f"C3: a send in a ring partition of fewer than {df.config.num_warps}"
                    " warps",
                )
        body.body = _without_waits(_without_mma(body.body, mma), df, frozenset())
        roles = [role for role, _ in slices]
        publisher = None
        if self.releases is not None:
            polls = [bool(_ring_calls(p, "tagged_load")) for p in partitions]
            if (donor := _publisher_warp(workers, roles, polls)) is not None:
                workers[donor] = (1, workers[donor][1])
            ptrs, world, lanes = self.releases
            publisher = _function(
                f"{name}_publisher",
                body.args,
                [
                    statement_from_string(
                        f"{ALIAS}.publish_releases({ptrs}, {_RELEASE_WORDS}, "
                        f"{_RELEASE_FULL}, {_RELEASE_EMPTY}, {_RELEASE_COUNT}, "
                        f"{_RELEASE_S}, {world}, {lanes})"
                    )
                ],
            )
            # The end word right after the last statement advancing the posts'
            # step (its own operand): the publisher retires while the body
            # finishes, and no post follows it.
            last = next(
                i
                for i in reversed(range(len(body.body)))
                if _RELEASE_STEP in _stored_names(body.body[i : i + 1])
            )
            body.body.insert(
                last + 1, self.release_post(f"{RELEASE_END.value}", ptrs, world, lanes)
            )
        if timeline is not None:
            foreign = set().union(*(n for r, n in stamps.items() if r != "body"))
            body.body = _body_stamps(
                body.body, foreign, timeline, df.sync_names("wait")
            )
        functions = [body, *partitions]
        # Scale buffers the ring holds are arguments; else ``None``.
        scale_slots = [s.name for s in self.scale_slots.values()]
        if not self.scale_buffers:
            for fn in functions:
                fn.body[:0] = [
                    statement_from_string(f"{b} = None") for b in scale_slots
                ]
            scale_slots = []
        for fn in functions:
            dead_assignment_elimination(cast("list[ast.AST]", fn.body), df.dce_vars)
            _first_waits(fn.body)
        returns: list[str] = []
        if launch_state is not None:
            launch, finish, launch_names, read_names = launch_state
            # Each partition reads the launch state in place of its grid wait
            # (without one, after its entry code prefetch).
            read = f"{', '.join(read_names)}, = {launch.name}({', '.join(arguments)})"
            waits = any(_is_gdc_wait(st) for st in launch.body)
            for fn in functions:
                at = next((i for i, st in enumerate(fn.body) if _is_gdc_wait(st)), None)
                assert (at is not None) == waits, "every partition keeps the grid wait"
                if at is None:
                    at = _after_entry_prefetch(fn.body, set(read_names))
                    fn.body.insert(at, statement_from_string(read))
                else:
                    fn.body[at] = statement_from_string(read)
            # The cluster flag (``cross_loop_dsmem``) follows the body's read
            # of the epoch it raises.
            flags = [
                st
                for st in body.body
                if isinstance(st, ast.Assign) and _stored_names([st]) == {CLUSTER_FLAG}
            ]
            if flags:
                body.body = [st for st in body.body if st not in flags]
                at = next(
                    i
                    for i, st in enumerate(body.body)
                    if _stored_names([st]) & set(launch_names)
                )
                body.body[at + 1 : at + 1] = flags
            # The body hands the state it read to the kernel's rewrite.
            returns = list(launch_names)
            body.body.append(statement_from_string(f"return {', '.join(returns)},"))
        # The body and every partition but the claiming one take each ticket.
        takers = len(partitions)
        if publisher is not None:
            # (No grid wait: it adds only what the body posted after its own.)
            functions.append(publisher)
            partitions.append(publisher)
            workers.append((1, False))
            roles.append("publisher")
            tensors.append(False)
        used = _all_names([st for fn in functions for st in fn.body])
        paces = [p for c in ids if (p := _channel("pace", c)) in used]
        extra = [
            *(_channel("full", c) for c in ids),
            *(_channel("empty", c) for c in ids),
            *paces,
            *(buffer for buffer, *_ in buffers),
            *(view for view, *_ in views),
            *(
                n
                for c, *_ in lane_rings
                for n in (_channel("lbuf", c), _channel("lempty", c))
            ),
            *(n for acc in accs for n in acc[:3]),
            *(n for _, names in holds for n in names[:3]),
            *(n for _, names in carries for n in names[:3]),
            *(name for _, name in operands),
            *(tail[0] for tail in tails),
            *scale_slots,
            *([_TASKS, _TASK_FULL, _TASK_EMPTY] if claims else []),
            *(
                [_RELEASE_WORDS, _RELEASE_FULL, _RELEASE_EMPTY, _RELEASE_COUNT]
                if publisher is not None
                else []
            ),
        ]
        shell_arguments = cast("ast.arguments", clone_ast(body.args))
        for fn in functions:
            fn.args.args.extend(create_arg(argument) for argument in extra)
        body.name = f"{name}_body"
        setup: list[str] = []
        for c, groups in ((channels[i], g) for i, g in channel_groups.items()):
            # Every group (and poller) of a channel arrives on each full phase.
            arrivals = len(groups) + (pollers - 1) * (_GATED in groups)
            setup.append(
                f"{_channel('full', c)} = "
                f"{ALIAS}.ring_barriers({_channel(_DEPTH_NAME, c)}, {arrivals})"
            )
        setup += [
            f"{_channel('empty', c)} = {ALIAS}.ring_barriers({_channel(_DEPTH_NAME, c)})"
            for c in ids
        ]
        setup += [f"{b} = {ALIAS}.ring_barriers({pace})" for b in paces]
        setup += [
            f"{b} = {ALIAS}.{kind}_buffer({d}, {_channel(_DEPTH_NAME, c)} * {k})"
            for b, (kind, d), k, c, _ in buffers
        ]
        setup += [
            f"{view} = {ALIAS}.{kind}_view({b}, {d}, "
            f"{_channel(_DEPTH_NAME, c)} * {boxes})"
            for view, b, (kind, d), boxes, c in views
        ]
        for c, (kind, d), boxes in lane_rings:
            depth = _channel("L", c)
            setup += [
                f"{_channel('lbuf', c)} = {ALIAS}.{kind}_buffer({d}, {depth} * {boxes})",
                f"{_channel('lempty', c)} = {ALIAS}.ring_barriers({depth})",
            ]
        if claims:
            setup += [
                f"{_TASKS} = {ALIAS}.task_buffer({_TASK_DEPTH})",
                f"{_TASK_FULL} = {ALIAS}.ring_barriers({_TASK_DEPTH})",
                f"{_TASK_EMPTY} = {ALIAS}.ring_barriers({_TASK_DEPTH}, {takers})",
            ]
        if publisher is not None:
            setup += [
                f"{_RELEASE_WORDS} = {ALIAS}.task_buffer({_RELEASE_S})",
                f"{_RELEASE_FULL} = {ALIAS}.ring_barriers({_RELEASE_S})",
                f"{_RELEASE_EMPTY} = {ALIAS}.ring_barriers({_RELEASE_S})",
                f"{_RELEASE_COUNT} = {ALIAS}.release_count()",
            ]
        for (key, index), (acc, *bars) in zip(
            self.acc_rings.items(), accs, strict=True
        ):
            depth = self._acc_depth(key)
            dims = ", ".join(map(str, [*key[0], depth]))
            setup.append(f"{acc} = {gluon_ops.ALIAS}.acc_buffers({dims})")
            if not bars:
                continue
            full, empty, _ = bars
            count = counts.get(index, 1)
            setup += [
                f"{full} = {ALIAS}.ring_barriers({depth})",
                f"{empty} = {ALIAS}.ring_barriers({depth}{f', {count}' if count > 1 else ''})",
            ]
        dtype_str = CompileEnvironment.current().backend.dtype_str
        for (dtype, rows, cols), (buffer, *bars, _) in holds:
            setup.append(
                f"{buffer} = {ALIAS}.fill_buffer({dtype_str(dtype)}, {rows}, {cols}, 1)"
            )
            setup += [f"{b} = {ALIAS}.ring_barriers(1)" for b in bars]
        for (rows, cols), (tm, *bars, _) in carries:
            setup.append(f"{tm} = {gluon_ops.ALIAS}.acc_tile({rows}, {cols})")
            setup += [f"{b} = {ALIAS}.ring_barriers(1)" for b in bars]
        setup += [
            f"{name} = "
            + (
                f"{gluon_ops.ALIAS}.operand_tile({dtype_str(d)}, {r}, {c})"
                if tmem
                else f"{ALIAS}.fill_buffer({dtype_str(d)}, {r}, {c}, 1)"
            )
            for (d, r, c, tmem), name in operands
        ]
        setup += [
            f"{b} = {ALIAS}.tail_buffers({d}, {n}, {rows}, {cols})"
            for b, d, n, rows, cols in tails
        ]
        setup += [
            f"{s.name} = {gluon_ops.ALIAS}.slot_scales({dtype_str(d)}, {s.rows}, "
            f"{s.cols}, {_channel(_DEPTH_NAME, channels[kind])})"
            for (kind, _, d, _), s in self.scale_slots.items()
            if self.scale_buffers
        ]
        constants: list[tuple[str, object]] = [
            *((_channel(_DEPTH_NAME, c), self.depth) for c in ids),
            # A lane as deep as its producer runs ahead of the body's reads: a
            # ring's depth and the body's accumulator depth behind the MMA.
            *((_channel("L", c), self.depth + _ACC_DEPTH + 1) for c, *_ in lane_rings),
            *([(_TASK_DEPTH, task_depth)] if claims else []),
            *([(_RELEASE_S, _RELEASE_DEPTH)] if publisher is not None else []),
            *((_link(*step, "bytes"), n) for step, n in expects.items()),
            *box.items(),
            # A filled operand arrives for its group's producers (each poller).
            *(
                (f"{s.name}_arrivals", pollers if s.group == _GATED else 1)
                for s in self.sites.values()
                if s.descriptor is None
            ),
        ]
        return _Region(
            body,
            partitions,
            workers,
            roles,
            tensors,
            setup,
            extra,
            returns,
            constants,
            shell_arguments,
        )

    # -- packed loops: a slot holds several of a loop's steps

    def _pack_loops(
        self,
        body: ast.FunctionDef,
        steps: dict[tuple[int, int], list[_Site]],
        channels: dict[bool, int],
        rename: dict[str, str],
        expects: dict[tuple[int, int], int],
        tailed: Mapping[str, str],
    ) -> dict[int, dict[str, int]]:
        """Rewrites the loops whose ring steps share slots of their channel, on
        either issuing side (``_pack_plan``).  An iteration of one slot or more
        (static groups) gives each group's steps the slot's lanes as one step's
        sites take them (``steps`` merged), where the slot stays as wide.  A
        channel with loops of several iterations a slot takes its slot as one
        buffer its lanes view: returns its sites' boxes there (``_lanes``), at
        byte offsets each a multiple of the site's box (a stacked operand's
        first box: of its boxes all, ``_stack_bytes``), which divides the
        slot."""
        sites = {s.name: s for s in self.sites.values()}
        loops = {id(n): n for n in ast.walk(body) if isinstance(n, ast.For)}
        packed: dict[int, dict[str, int]] = {}
        # Memory an MMA reads in place, which makes it synchronous
        # (``gluon_ops.read_in_place``); a packed group's MMAs cannot be (all but
        # its last arrive on no ring barrier).
        loaded = {
            name
            for st in ast.walk(body)
            if isinstance(st, ast.stmt) and gluon_ops.read_in_place(st) is not None
            for name in _stored_names([st])
        }

        def lanes(
            channel: int, steps: dict[tuple[int, int], list[_Site]]
        ) -> tuple[dict[str, int], int]:
            """The channel's sites' byte offsets in its slot and the slot's
            bytes."""
            dry: dict[str, str] = {}
            found, views, box = self._lanes([channel], steps, dry, tailed)
            lane_at: dict[str, int] = {}
            slot = 0
            for lane, *_, nbytes in found:
                lane_at[lane], slot = slot, slot + nbytes
            lane_of = {view: lane for view, lane, *_ in views}
            offsets = {
                name: lane_at[lane] + box[f"{name}_box"] * site.nbytes
                for name, site in sites.items()
                if (lane := lane_of.get(dry.get(name, ""), dry.get(name))) in lane_at
            }
            return offsets, slot

        for channel in channels.values():
            slot = lanes(channel, steps)[1]
            plans = [
                plan
                for loop in loops.values()
                if (plan := self._pack_plan(loop, sites, channel, rename, slot, loaded))
            ]
            for plan in (p for p in plans if p[1] <= len(p[4])):
                grouped = _grouped_steps(steps, channel, plan[1], plan[4])
                if lanes(channel, grouped)[1] != slot:
                    log.info(
                        "the ring: loop %s keeps its steps: grouped, they widen "
                        "the slot",
                        cast("ast.Name", plan[0].target).id,
                    )
                    continue
                steps.clear()
                steps.update(grouped)
                self._pack_rewrite(body, *plan, sites, expects)
            if not (runtime := [p for p in plans if p[1] > len(p[4])]):
                continue
            offsets = lanes(channel, steps)[0]
            for plan in runtime:
                offsets |= plan[3]
            if any(
                sites[name].descriptor is None
                or (offset - _stack_at(sites[name])) % _stack_bytes(sites[name])
                or slot % _stack_bytes(sites[name])
                for name, offset in offsets.items()
            ):
                continue
            for plan in runtime:
                self._pack_rewrite(body, *plan, sites, expects)
            packed[channel] = {n: o // sites[n].nbytes for n, o in offsets.items()}
        return packed

    def _pack_plan(
        self,
        loop: ast.For,
        sites: dict[str, _Site],
        channel: int,
        rename: dict[str, str],
        slot: int,
        loaded: set[str],
    ) -> tuple[ast.For, int, int, dict[str, int], list[list[ast.stmt]]] | None:
        """A loop waiting for no dependency whose ring statements are all one
        channel's (acquires, skips, tcgen05 MMAs and counter steps), each step's
        one MMA reading its acquires' plain swizzled TMA slots alone (and
        nothing ``loaded``, memory it would read in place), packs its steps in
        order ``m`` a slot when that is two or more: ``slot // an iteration's
        bytes`` iterations (``m`` a multiple of its ``s`` steps; several, at
        whole boxes of each site), else, its steps' bytes all one size,
        ``slot // a step's bytes`` steps where that divides ``s``.  Returns it,
        ``m``, an iteration's bytes, its sites' offsets in an iteration (each
        step's widest first) and its statements by step."""
        call = loop.iter  # (range([begin,] end[, step]))
        if not isinstance(loop.target, ast.Name) or not (
            isinstance(call, ast.Call) and 1 <= len(call.args) <= 3
        ):
            return None
        links = {n for n in rename if n.startswith("_helion_ring_")}
        mine = {_channel(c, channel) for c in ("full", "empty", "step", _DEPTH_NAME)}
        # (A CTA barrier's own fence, ``SyncRole.local``, waits for no dependency.)
        roles = self.device_function.sync_roles
        waits = {
            n for n in self.device_function.sync_names("wait") if not roles[n].local
        }
        takes = {s.taken for s in self.shares.values()}
        if takes & _all_names(loop.body):
            log.info(
                "the ring: loop %s keeps its steps: a slot several dots read",
                cast("ast.Name", loop.target).id,
            )
            return None
        steps: list[list[ast.stmt]] = [[]]
        for st in loop.body:
            if any(
                isinstance(n, ast.stmt) and _is_wait(n, waits) for n in ast.walk(st)
            ):
                return None
            if not (named := _names(st) & links):
                continue
            if {rename[n] for n in named} - mine or not (
                _step_of(st) in links or _op(st, "acquire", "skip", "mma")
            ):
                return None
            steps[-1].append(st)
            if _step_of(st) in links:
                steps.append([])
        if steps.pop() or not steps:
            return None
        offsets: dict[str, int] = {}
        sizes: set[int] = set()  # the steps' bytes
        aligned = True  # each site at whole boxes of its own
        at = 0
        for statements in steps:
            start = at
            dots = [d for st in statements if (d := _op(st, "mma"))]
            acquires = [
                cast("ast.Assign", st) for st in statements if _op(st, "acquire")
            ]
            if len(dots) != 1 or not acquires:
                return None
            dot = dots[0]
            sync = _arg(dot, "SYNC")
            operands = _names(_arg(dot, "a")) | _names(_arg(dot, "b"))
            if (
                dot.keywords
                or not (isinstance(sync, ast.Constant) and not sync.value)
                or operands & loaded
            ):
                return None
            mine_sites = []
            for st in acquires:
                acquire = cast("ast.Call", st.value)
                site = sites.get(getattr(_arg(acquire, "ring"), "id", ""))
                name = getattr(st.targets[0], "id", "")
                if (
                    site is None
                    or acquire.keywords
                    or site.tagged is not None
                    or site.descriptor is None
                    or site.slot_type[2] is not SlotLayout.SWIZZLED
                    or name not in operands
                    or any(
                        name in _read_names(other)
                        for other in loop.body
                        if getattr(other, "value", None) is not dot
                    )
                ):
                    return None
                mine_sites.append(site)
            for site in sorted(mine_sites, key=lambda s: -math.lcm(s.nbytes, 128)):
                size = math.lcm(site.nbytes, 128)
                aligned = aligned and at % size == 0
                offsets[site.name], at = at, at + size
            sizes.add(at - start)
        s, k = len(steps), slot // at
        if k > 1:  # (one buffer: each iteration at whole boxes of every site)
            if not aligned or any(at % math.lcm(sites[n].nbytes, 128) for n in offsets):
                return None
            m = k * s
        elif k == 1:
            m = s
        elif len(sizes) == 1:
            m = slot // sizes.pop()
            if m < 2 or s % m:
                return None
        else:
            return None
        return (loop, m, at, offsets, steps) if m >= 2 else None

    def _pack_rewrite(
        self,
        body: ast.FunctionDef,
        loop: ast.For,
        m: int,
        footprint: int,
        offsets: dict[str, int],
        steps: list[list[ast.stmt]],
        sites: dict[str, _Site],
        expects: dict[tuple[int, int], int],
    ) -> None:
        """Rewrite a packed loop (pre-rename): its steps in order, ``m`` a slot,
        are each slot's group, one step of the counter, which steps past the
        groups after the loop.  ``k = m // s`` iterations a slot (``s`` steps
        an iteration) are the step ``counter + n // k``, an iteration's place in
        its group ``J`` at run time; an iteration of ``q = s // m`` slots takes
        the steps ``counter + n * q + i // m`` (step ``i`` of it).  A producer
        group's first operand of a group waits and expects the group's bytes (a
        group without operands skips once); every MMA but the group's last
        keeps the slot, the last frees it."""
        df = self.device_function
        var = cast("ast.Name", loop.target).id
        bounds = range_bounds(
            cast("ast.Call", loop.iter).args, ast.Constant(0), ast.Constant(1)
        )
        lo, hi, st = map(ast.unparse, bounds)
        counter = cast("str", _step_of(steps[0][-1]))
        n, j, g, count, last = (
            df.new_var(f"pack_{x}") for x in ("n", "j", "g", "count", "last")
        )
        k, q = max(m // len(steps), 1), max(len(steps) // m, 1)
        # (Step arithmetic stays int32 beside the ring counters in a kernel of
        # int64 indices, whose loop variables and bounds are int64.)
        head = [f"{n} = tl.cast(({var} - {lo}) // {st}, tl.int32)"]
        if k > 1:
            head += [
                f"{j} = {n} % {k}",
                f"{g} = {n} // {k}",
                f"{count} = tl.cast(tl.minimum(({hi} - {var} + {st} - 1) // {st}, {k}), tl.int32)",
                f"{last} = ({j} == {k - 1}) | ({var} + {st} >= {hi})",
            ]
        trips = f"tl.maximum(({hi} - {lo} + {st} - 1) // {st}, 0)"
        groups = (
            f"({trips} + {k - 1}) // {k}"
            if k > 1
            else trips
            if q == 1
            else f"{trips} * {q}"
        )

        def step(i: int) -> str:
            """The step of an iteration's step ``i``."""
            if k > 1:
                return f"{counter} + {g}"
            slot = n if q == 1 else f"{n} * {q}"
            return f"{counter} + {slot}" + (f" + {i // m}" if i // m else "")

        index = {id(s): i for i, statements in enumerate(steps) for s in statements}
        lasts = {  # each group's last MMA
            index[id(s)] // m: d
            for s in loop.body
            if id(s) in index and (d := _op(s, "mma"))
        }
        nbytes: dict[tuple[int, int], int] = {}  # a group's bytes, by producer group
        for i, statements in enumerate(steps):
            for s in statements:
                if (call := _op(s, "acquire")) is not None:
                    site = sites[cast("ast.Name", _arg(call, "ring")).id]
                    key = (i // m, site.group)
                    nbytes[key] = nbytes.get(key, 0) + site.tx_bytes
        kept: list[ast.stmt] = []
        skips: dict[tuple[int, int], ast.stmt] = {}
        firsts: set[tuple[int, int]] = set()
        waited: set[int] = set()
        at: dict[int, int] = {}  # each group's first ring statement's place
        for statement in loop.body:
            if id(statement) not in index or _step_of(statement) is not None:
                if id(statement) not in index:
                    kept.append(statement)
                continue
            i = index[id(statement)]
            at.setdefault(i // m, len(kept))
            call = cast("ast.Call", cast("ast.Expr", statement).value)
            op = cast("gluon_ops.RingOp", _ring_op(statement))
            keys: dict[str, str] = {"J": j, "N": count, "PACK": str(k)}
            if op.role == "skip":
                # (The group it arrives for: a stand-in skip of a group without
                # producer counts its bytes under its owner's.)
                group = cast("int", op.group)
                if (key := (i // m, group)) in nbytes or key in skips:
                    continue
                skips[key] = statement
                del keys["N"]
            elif op.role == "mma":
                keys = {"LAST": last} if call is lasts[i // m] else {}
                if call is not lasts[i // m]:
                    call.keywords.append(ast.keyword("KEEP", ast.Constant(True)))
            else:
                site = sites[cast("ast.Name", _arg(call, "ring")).id]
                first = (key := (i // m, site.group)) not in firsts
                if first:
                    firsts.add(key)
                    expects[(site.dot, site.group)] = nbytes[key]
                    link = _link(site.dot, site.group, "bytes")
                    call.args[_arg_index(call, "NBYTES")] = _name(link)
                call.args[_arg_index(call, "FIRST")] = ast.Constant(first)
                keys["STRIDE"] = str(footprint // site.nbytes)
                if i // m in waited:  # (the group's step: its first acquire's)
                    call.keywords.append(ast.keyword("WAIT", ast.Constant(False)))
                waited.add(i // m)
            name = "count" if op.role == "mma" else "step"
            call.args[_arg_index(call, name)] = cast(
                "ast.expr", expr_from_string(step(i))
            )
            if k > 1:
                call.keywords += [
                    ast.keyword(key, cast("ast.expr", expr_from_string(value)))
                    for key, value in keys.items()
                ]
            if statement not in skips.values():
                kept.append(statement)
        for group in sorted(at, reverse=True):
            kept[at[group] : at[group]] = [
                s for (mine, _), s in skips.items() if mine == group
            ]
        loop.body = [*map(statement_from_string, head), *kept]
        loop._packed = True  # pyrefly: ignore [missing-attribute]
        block = next(b for b in _blocks(body) if any(s is loop for s in b))
        i = next(i for i, s in enumerate(block) if s is loop)
        block.insert(
            i + 1,
            statement_from_string(
                f"{counter} = {counter} + tl.cast({groups}, tl.int32)"
            ),
        )
        if q == 1:
            log.info(
                "the ring: loop %s packs %d iteration(s) of %d step(s) a slot (%d bytes)",
                var,
                k,
                len(steps),
                k * footprint,
            )
        else:
            log.info(
                "the ring: loop %s packs %d of its %d steps a slot (%d bytes a step)",
                var,
                m,
                len(steps),
                footprint // len(steps),
            )

    def _lane_buffers(
        self,
        channels: dict[bool, int],
        issuer: dict[int, bool],
        rename: dict[str, str],
        box: dict[str, int],
    ) -> list[tuple[int, tuple[str, str], int]]:
        """Each channel's lane (``_lane_read``): one buffer of its boxes, an
        entry a step with the most boxes, each step's boxes in their order;
        renames the lane sites to it.  A channel's lane boxes are of one
        descriptor and box (else ``RingFallback`` "lanes").  Returns (channel,
        lane helpers, boxes an entry) a lane."""
        lanes: dict[int, list[_Site]] = {}
        for site in self.sites.values():
            if site.lane:
                lanes.setdefault(channels[issuer[site.dot]], []).append(site)
        out: list[tuple[int, tuple[str, str], int]] = []
        for channel, sites in sorted(lanes.items()):
            if len({(s.lane_type, s.slot_type) for s in sites}) > 1:
                raise RingFallback(
                    "the ring: a channel's lane boxes are of several descriptors",
                    "lanes",
                )
            index: collections.Counter[int] = collections.Counter()
            for site in sites:
                box[f"{site.name}_box"] = index[site.dot]
                index[site.dot] += 1
                rename[site.name] = _channel("lbuf", channel)
            out.append((channel, sites[0].lane_type, max(index.values())))
        for names in self.lane_stacks:
            boxes = [box[f"{name}_box"] for name in names]
            if boxes != list(range(boxes[0], boxes[0] + len(boxes))):
                raise RingFallback(
                    "the ring: a cat's lane boxes are not consecutive in their entry",
                    "lanes",
                )
        return out

    @staticmethod
    def _lanes(
        channels: Iterable[int],
        steps: dict[tuple[int, int], list[_Site]],
        rename: dict[str, str],
        tailed: Mapping[str, str],
        packed_boxes: Mapping[int, Mapping[str, int]] = {},
    ) -> tuple[
        list[tuple[str, tuple[str, str], int, int, int]],
        list[tuple[str, str, tuple[str, str], int, int]],
        dict[str, int],
    ]:
        """A slot is lanes: each step's operands, widest first, fill a lane as wide
        as the widest operand left, at whole-box offsets; the widest allocates it,
        the others view it.  A TMA copy lands 128-byte aligned: an operand takes a
        whole number of 128 bytes (its boxes).  A ``tailed`` site (its loop's A
        read from tensor memory at every step; the value: its fill's site, same
        descriptor and box, same channel) loads nothing into a slot: where leaving
        such sites out shrinks a channel's slot, they take no bytes and name
        their fills' slots, which they never read; else the channel keeps its
        packing.  That relies on the site's one put, in the loop ``_emit_tail``
        rewrote (``HEAD`` false at every step): no other put may name it.
        A channel in ``packed_boxes`` (``_pack_loops``: its sites') takes its slot
        as one buffer, its first lane's, which its other lanes and views view
        whole.
        Returns the lanes (with their boxes per slot, channel and bytes per
        slot), views (with their channel) and boxes; renames sites."""
        buffers: list[tuple[str, tuple[str, str], int, int, int]] = []
        views: list[tuple[str, str, tuple[str, str], int, int]] = []
        box: dict[str, int] = {}

        def size(site: _Site) -> int:
            return math.lcm(site.nbytes, 128)

        def units(sites: list[_Site]) -> list[list[_Site]]:
            """A step's sites as packing units, widest first: a stacked
            operand's boxes in their order (``_Site.stack``), else one site."""
            stacked: dict[str, list[_Site]] = {}
            out: list[list[_Site]] = []
            for site in sites:
                if site.stack is None:
                    out.append([site])
                elif site.stack[0] not in stacked:
                    out.append(stacked.setdefault(site.stack[0], []))
                    stacked[site.stack[0]].append(site)
                else:
                    stacked[site.stack[0]].append(site)
            for unit in stacked.values():
                unit.sort(key=lambda s: cast("tuple[str, int, int]", s.stack)[1])
            return sorted(out, key=lambda u: -sum(map(size, u)))

        def pack(
            channel: int, skip: Mapping[str, str]
        ) -> tuple[list, list, dict[str, int], dict[str, str], dict[str, str]]:
            """One channel's lanes (named after the kernel's so far), without
            the ``skip`` sites, which take their fills' slots.  A stacked
            operand's boxes take consecutive boxes of one lane from a multiple
            of their count, which a stacked view views (``stack_view``)."""
            lanes: list[tuple[str, tuple[str, str], int, int, int]] = []
            aliases: list[tuple[str, str, tuple[str, str], int, int]] = []
            boxes: dict[str, int] = {}
            names: dict[str, str] = {}
            stacks: dict[str, str] = {}  # each stack's first box's site
            left = [
                units([s for s in sites if s.name not in skip])
                for (c, _), sites in steps.items()
                if c == channel
            ]
            while any(left):
                widest = max(
                    (unit[0] for unit in left if unit),
                    key=lambda u: (
                        sum(map(size, u)),
                        u[0].slot_type[2] is not SlotLayout.UNSWIZZLED,
                    ),
                )
                width = sum(map(size, widest))
                buffer = f"_helion_ring_buf{len(buffers) + len(lanes)}"
                lanes.append(
                    (
                        buffer,
                        widest[0].lane_type,
                        width // widest[0].nbytes,
                        channel,
                        width,
                    )
                )
                for unit_left in left:
                    used = 0
                    while unit_left and (
                        width - used >= (need := sum(map(size, unit_left[0])))
                        and width % need == used % need == 0
                    ):
                        unit = unit_left.pop(0)
                        if unit[0].stack is not None:
                            stack, _, count = unit[0].stack
                            stacks[stack] = unit[0].name
                            names[stack] = (
                                f"_helion_ring_view{len(views) + len(aliases)}"
                            )
                            aliases.append(
                                (
                                    names[stack],
                                    buffer,
                                    (
                                        "stack",
                                        f"{unit[0].lane_type[1]}, {count}",
                                    ),
                                    width // (count * unit[0].nbytes),
                                    channel,
                                )
                            )
                            boxes[f"{stack}_box"] = used // unit[0].nbytes // count
                        for site in unit:
                            boxes[f"{site.name}_box"] = used // site.nbytes
                            used += size(site)
                            names[site.name] = buffer
                            if site.slot_type != widest[0].slot_type:
                                names[site.name] = (
                                    f"_helion_ring_view{len(views) + len(aliases)}"
                                )
                                aliases.append(
                                    (
                                        names[site.name],
                                        buffer,
                                        site.lane_type,
                                        width // site.nbytes,
                                        channel,
                                    )
                                )
            for site, fill in skip.items():
                names[site] = names[fill]
                boxes[f"{site}_box"] = boxes[f"{fill}_box"]
            return lanes, aliases, boxes, names, stacks

        for channel in channels:
            mine = {s.name for (c, _), ss in steps.items() if c == channel for s in ss}
            skip = {a: f for a, f in tailed.items() if a in mine and f in mine}
            packed = pack(channel, {})
            if skip:
                slim = pack(channel, skip)
                if sum(b[4] for b in slim[0]) < sum(b[4] for b in packed[0]):
                    packed = slim
            lanes, aliases, boxes, names, stacks = packed
            if channel in packed_boxes:
                lane_bytes = {lane[0]: lane[4] for lane in lanes}
                slot = sum(lane_bytes.values())
                first, *others = lanes
                # The views, and the other lanes as views: of the first lane's
                # buffer, whole.
                aliases = [
                    (view, first[0], kind, slot * count // lane_bytes[lane], channel)
                    for view, lane, kind, count, _ in aliases
                ]
                for lane in others:
                    view = f"_helion_ring_view{len(views) + len(aliases)}"
                    names = {s: view if b == lane[0] else b for s, b in names.items()}
                    aliases.append(
                        (view, first[0], lane[1], slot * lane[2] // lane[4], channel)
                    )
                lanes = [
                    (first[0], first[1], slot * first[2] // first[4], channel, slot)
                ]
                boxes |= {f"{s}_box": b for s, b in packed_boxes[channel].items()}
                for stack, first_site in stacks.items():
                    count = next(
                        cast("tuple[str, int, int]", site.stack)[2]
                        for (c, _), sites in steps.items()
                        if c == channel
                        for site in sites
                        if site.name == first_site
                    )
                    boxes[f"{stack}_box"] = boxes[f"{first_site}_box"] // count
            buffers += lanes
            views += aliases
            box.update(boxes)
            rename.update(names)
        return buffers, views, box


def _stack_bytes(site: _Site) -> int:
    """The bytes ``site``'s slot offset steps by: a stacked operand's boxes
    (``_Site.stack``) all, which its stacked view indexes as one; else its
    box's."""
    return site.nbytes * (1 if site.stack is None else site.stack[2])


def _stack_at(site: _Site) -> int:
    """``site``'s bytes into its stacked operand (``_Site.stack``), else 0."""
    return 0 if site.stack is None else site.nbytes * site.stack[1]


def _turn_away(block_id: int, reason: str) -> None:
    """Warn why an enabled loop takes no tail (the entry is a hand override)."""
    spec = CompileEnvironment.current().config_spec.cross_loop_tmem_prefetch
    index = spec.block_id_to_index(block_id)
    tiles = cast("list[int]", DeviceFunction.current().config.config[_TAIL_KEY])[index]
    warn_dropped(f"{_TAIL_KEY}[{index}]", tiles, f"loop {block_id}: {reason}")


def _operand_a(dot: torch.fx.Node) -> torch.fx.Node:
    """The dot's operand A, the one tcgen05 may read from tensor memory."""
    return cast("torch.fx.Node", dot.args[matmul_operand_positions()[dot.target][0]])


def _tail_dot(
    info: ForLoopGraphInfo, graph: TileDependencyGraph, explain: bool
) -> torch.fx.Node | None:
    """The dot of a K loop a tail may take (``cross_loop_tmem_prefetch``): the
    first of its dots carrying an accumulator through the loop, in a root that
    waits for another, whose operand A (the one tcgen05 reads from tensor
    memory, ``_operand_a``) is a 16-bit load, not a view of one, of what no
    root writes; with ``explain``, logs why each such dot before it (every one,
    if none qualifies) does not."""
    if isinstance(info, ReductionLoopGraphInfo):
        return None
    gated = {e.consumer_root for e in graph.edges if e.producer_root != e.consumer_root}
    written = {a.allocation_id for a in graph.accesses if a.kind == "store"}
    for node in info.graph.nodes:
        if not gluon_ops.is_dot(node) or gluon_ops._carried(node) is None:
            continue
        load = _operand_a(node)
        accesses = [graph.accesses[i] for i in load.meta.get(TILE_ACCESS_META, ())]
        reason = None
        if node.target is dot_scaled:
            reason = "a block-scaled dot"
        elif len(info.block_ids) != 1:
            reason = "a loop over several block ids"
        elif load.target is not memory_ops.load or not accesses:
            reason = "operand A is no load (or a view of one)"
        elif load.meta["val"].element_size() != 2:
            reason = "operand A is not 16-bit"
        elif any(access.root not in gated for access in accesses):
            reason = "its root waits for no other root"
        elif any(access.allocation_id in written for access in accesses):
            reason = "a root writes operand A"
        if reason is None:
            return node
        if explain:
            log.info("%s: no candidate loop %s: %s", _TAIL_KEY, info.block_ids, reason)
    return None


def tmem_prefetch_candidates(device_ir: DeviceIR) -> list[list[int]]:
    """The K loops a tail may take (``cross_loop_tmem_prefetch``, one entry
    each, in block-id order as the ``range_*`` keys' entries, where the graphs
    list a nested loop before the loop around it): those with a ``_tail_dot``;
    logs each and why the others are not."""
    graph = device_ir.tile_dependency_graph
    assert graph is not None
    loops: list[list[int]] = []
    infos = [info for info in device_ir.graphs if isinstance(info, ForLoopGraphInfo)]
    for info in sorted(infos, key=lambda info: info.block_ids):
        # One entry a loop (``ConfigSpec._remove_duplicates`` runs before this).
        if list(info.block_ids) not in loops and _tail_dot(info, graph, True):
            log.info("%s: candidate loop %s", _TAIL_KEY, info.block_ids)
            loops.append(list(info.block_ids))
    return loops


def _operand_path(dot: torch.fx.Node, load: torch.fx.Node) -> tuple[int, bool] | None:
    """The operand position of ``dot`` that ``load`` reaches through views and
    elementwise ops of its shape (another input of an op broadcast or of
    another shape), and whether it arrives transposed; None if no such path."""
    for position in matmul_operand_positions()[dot.target]:
        node, transposes = cast("torch.fx.Node", dot.args[position]), 0
        while node is not load:
            if node.op != "call_function":
                break
            if node.target in gluon_ops._TRANSPOSES:
                transposes += 1
                node = cast("torch.fx.Node", node.args[0])
                continue
            val = node.meta["val"]
            inputs = [
                i
                for i in node.all_input_nodes
                if isinstance(i.meta.get("val"), torch.Tensor)
                and list(i.meta["val"].shape) == list(val.shape)
            ]
            if gluon_ops._is_view(node) or len(inputs) != 1:
                break
            node = inputs[0]
        if node is load:
            return position, transposes % 2 == 1
    return None


def _dot_between(load: torch.fx.Node, dot: torch.fx.Node) -> bool:
    """Whether another dot comes between ``load`` and ``dot`` (its graph's order)."""
    node = load.next
    while node is not dot and node.op != "root":
        if gluon_ops.is_dot(node):
            return True
        node = node.next
    return False


def _loop_input(device_function: DeviceFunction, node: torch.fx.Node) -> bool:
    """Whether ``node`` is an input of its loop that the loop does not carry."""
    info = device_function.graph_info(node.graph)
    if node.op != "placeholder" or not isinstance(info, ForLoopGraphInfo):
        return False
    loop, _ = control_flow_parent_entries(device_function.graph_infos())[info.graph_id]
    return all(
        carry.placeholder is not node for carry in loop_carries(loop, node.graph)
    )


def _carried_chain(
    device_function: DeviceFunction, node: torch.fx.Node
) -> list[torch.fx.Node]:
    """The dots of a dot's carried accumulator, first to last (none if it has
    none): a chain of dots each accumulating onto the one before
    (``gluon_ops.chained``) whose last's result its loop carries into an input
    the first's accumulator is computed from, but is not
    (``gluon_ops.resident``): the body uses the carried value between the
    steps' MMAs (rescales it, reads it).  Every operand is a 2-D value of at
    most 16 bits, which a buffer of the step can hold (``_hold``)."""
    chain = [node]
    while isinstance(acc := gluon_ops._accumulator(chain[0]), torch.fx.Node) and (
        gluon_ops.is_dot(acc) and gluon_ops.chained(device_function, acc)
    ):
        chain.insert(0, acc)
    while gluon_ops.chained(device_function, chain[-1]):
        chain.append(next(u for u in chain[-1].users if gluon_ops.is_dot(u)))
    info = device_function.graph_info(node.graph)
    accumulator = gluon_ops._accumulator(chain[0])
    if (
        not isinstance(accumulator, torch.fx.Node)
        or node.meta["val"].dtype != torch.float32  # (``gluon_ops.acc_tile``'s)
        or gluon_ops._carried(chain[0]) is not None
        or not isinstance(info, ForLoopGraphInfo)
        or isinstance(info, ReductionLoopGraphInfo)
        or any(
            dot.target is dot_scaled
            or any(
                (value := cast("torch.fx.Node", dot.args[p]).meta["val"]).ndim != 2
                or value.element_size() > 2
                for p in matmul_operand_positions()[dot.target]
            )
            for dot in chain
        )
    ):
        return []
    inputs, todo = set(), [accumulator]
    while todo:
        for arg in todo.pop().all_input_nodes:
            if arg not in inputs:
                inputs.add(arg)
                todo.append(arg)
    loop, _ = control_flow_parent_entries(device_function.graph_infos())[info.graph_id]
    for carry in loop_carries(loop, node.graph):
        update = carry.update
        while isinstance(update, torch.fx.Node) and gluon_ops._is_identity(update):
            update = update.args[0]
        if update is chain[-1] and carry.placeholder in inputs:
            return chain
    return []


def _outer_value(loop: object, value: ast.expr) -> ast.expr:
    """A loop input's ``value`` in the loop's body as the loop starts: through
    the copies the body makes of its inputs (``codegen_call_with_graph``; the
    loop reassigns only the names it carries, which no hold reads)."""
    copies = {
        st.targets[0].id: st.value
        for st in cast("list[ast.stmt]", getattr(loop, "inner_statements", []))
        if isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name)
    }
    while isinstance(value, ast.Name) and value.id in copies:
        value = copies[value.id]
    return value


def _slice(
    body: list[ast.stmt],
    names: set[str],
    keep: Callable[[ast.stmt], bool] = lambda _: False,
) -> list[ast.stmt]:
    """The statements of ``body`` the values of ``names`` depend on (and those
    ``keep`` takes, with theirs), in order."""
    kept: list[ast.stmt] = []
    for statement in reversed(body):
        stored = _stored_names([statement])
        if stored & names or keep(statement):
            kept.insert(0, statement)
            names = (names - stored) | _read_names(statement)
    return kept


def _since_loops(statements: list[ast.stmt]) -> list[ast.stmt]:
    """The statements after the last one holding a for loop."""
    held = [
        i
        for i, statement in enumerate(statements)
        if any(isinstance(n, ast.For) for n in ast.walk(statement))
    ]
    return statements[held[-1] + 1 :] if held else statements


def _read_names(statement: ast.stmt) -> set[str]:
    """The names ``statement`` reads: an assignment's or expression's value's,
    any other statement's every name."""
    simple = isinstance(statement, ast.Assign | ast.Expr)
    return _names(cast("ast.Assign", statement).value if simple else statement)


def _keywords(call: ast.Call, *names: str) -> list[ast.keyword]:
    """``call``'s keyword arguments named ``names``."""
    return [k for k in call.keywords if k.arg in names]


def _free_names(statements: list[ast.stmt]) -> set[str]:
    """The names ``statements`` read before (or without) storing them."""
    free: set[str] = set()
    stored: set[str] = set()
    for statement in statements:
        free |= _read_names(statement) - stored
        stored |= _stored_names([statement])
    return free


def _path(block: list[ast.stmt], target: ast.stmt) -> list[tuple[list[ast.stmt], int]]:
    """The (block, index) of each statement from ``block``'s down to ``target``."""
    for index, statement in enumerate(block):
        if statement is target:
            return [(block, index)]
        for field, inner in ast.iter_fields(statement):
            if field not in ("body", "orelse") or not isinstance(inner, list):
                continue
            if found := _path(inner, target):
                return [(block, index), *found]
    return []


# The statements a step group's span may hold beside its members' own: the MMA
# side's slot acquires, views and dots, step counters' steps, and values: none
# the MMA side could wait for from the body (``_group_span_clear``).
_GROUP_SPAN_CALLS = (
    frozenset(
        ["ring_acquire", "ring_stack", "tmem_dot", "tmem_dot_scaled", "ring_commit"]
    )
    | _SLOT_VIEW_CALLS
)


def _group_span_clear(
    block: list[ast.stmt],
    marks: Mapping[torch.fx.Node, Mapping[str, ast.stmt]],
    passing: set[str],
) -> bool:
    """Whether ``block`` holds nothing the MMA side could wait for from the body
    between a step group's first and last statements (``marks``: each
    member's): the body's one wait for the group's commit comes before its
    first take, the commit after the last member's MMA.  Only the members'
    statements, the MMA side's slot acquires, views and dots, step counters'
    steps and pure values; no loop or branch (a body-issued loop's steps, a
    wait), no other call, and no step where the body passes a filled
    operand's channel (``passing``: its ``ring_pass`` arrives for the MMA
    side's step there)."""
    at = {id(st): i for i, st in enumerate(block)}
    places = [at[id(st)] for roles in marks.values() for st in roles.values()]
    members = {id(st) for roles in marks.values() for st in roles.values()}
    for statement in block[min(places) : max(places) + 1]:
        if id(statement) in members:
            continue
        if (step := _step_of(statement)) is not None:
            if step in passing:
                return False
            continue
        if not isinstance(statement, (ast.Assign, ast.Expr)):
            return False
        for call in (c for c in ast.walk(statement) if isinstance(c, ast.Call)):
            if not (
                _is_tl_call(call, _GROUP_SPAN_CALLS, _MODULES)
                or (_effect_kind(call) == "pure" and not _is_load(call))
            ):
                return False
    return True


def _blocks(tree: ast.AST) -> list[list[ast.stmt]]:
    """The statement lists of ``tree``: its bodies and else branches."""
    return [
        block
        for node in ast.walk(tree)
        for field, block in ast.iter_fields(node)
        if field in ("body", "orelse") and isinstance(block, list)
    ]


def _rebuilt(
    statement: ast.stmt,
    block: Callable[[list[ast.stmt]], list[ast.stmt]],
    copy: bool = True,
) -> ast.stmt | None:
    """A compound statement (a copy, unless not ``copy``) with ``block`` applied to
    its body (a ``pass`` if that empties it) and else branch; None for others."""
    if not isinstance(statement, (ast.For, ast.While, ast.If)):
        return None
    out = cast(
        "ast.For | ast.While | ast.If", clone_ast(statement) if copy else statement
    )
    out.body = block(out.body) or [create(ast.Pass)]
    out.orelse = block(out.orelse)
    return out


def _first_waits(body: list[ast.stmt]) -> None:
    """Skip the wait of an acquire whose step an earlier acquire waited for."""
    waited: set[tuple[str, str]] = set()  # (``_step_key``)
    for statement in body:
        if isinstance(statement, (ast.For, ast.While, ast.If)):
            _first_waits(statement.body)
            _first_waits(statement.orelse)
            waited.clear()
            continue
        if (acquire := _ring_call(statement, "ring_acquire")) is not None:
            key = _step_key(acquire)
            if key in waited and _given(acquire, "WAIT") is None:
                acquire.keywords.append(
                    ast.keyword(arg="WAIT", value=ast.Constant(False))
                )
            waited.add(key)
        stored = _stored_names([statement])
        waited = {key for key in waited if key[1] not in stored}


def _is_wait(statement: ast.stmt, waits: set[str]) -> bool:
    if isinstance(statement, (ast.If, ast.For)):
        nested = [*statement.body, *statement.orelse]
        return bool(nested) and all(_is_wait(s, waits) for s in nested)
    if isinstance(statement, ast.While):
        return bool(_all_names([statement.test]) & waits)
    return isinstance(statement, ast.Assign) and _stored_names([statement]) <= waits


def _orders(
    device_function: DeviceFunction,
    statement: ast.stmt,
    accesses: frozenset[int] | None,
    named: AbstractSet[int],
    publishes: bool = False,
) -> bool:
    """Whether a dependency wait orders an access of ``accesses`` (None: any) or,
    for the body (``publishes``), a barrier publication.  A wait covering an
    allocation no tensor argument names (``named``: the arguments'
    allocations) orders every access (``_covering``)."""
    roles = device_function.sync_roles
    return any(
        accesses is None
        or (covers := (role := roles[name]).covers) is None
        or not covers <= named
        or covers & accesses
        or (publishes and role.publication)
        for name in _all_names([statement]) & device_function.sync_names("wait")
    )


def _body_accesses(statement: ast.stmt, allocations: dict[str, int]) -> set[int]:
    """The allocations of the tensor arguments ``statement`` names, past the
    descriptors and coordinates of its ``ring_acquire`` calls: a consumer's
    acquire waits for its slot's full barrier and reads shared memory only (it
    repeats the producer's ``ring_put`` arguments); the producer partition that
    loads the slot keeps the waits ordering that load."""
    skipped = {
        id(node)
        for call in _ring_calls(statement, "ring_acquire")
        for name in ("desc", "coords")
        for node in ast.walk(_arg(call, name))
    }
    return {
        allocations[node.id]
        for node in ast.walk(statement)
        if isinstance(node, ast.Name)
        and node.id in allocations
        and id(node) not in skipped
    }


def _without_waits(
    body: list[ast.stmt], df: DeviceFunction, after: frozenset[int]
) -> list[ast.stmt]:
    """The body without the waits ordering none of the accesses that may follow
    (``after``: those past this block) nor a barrier publication."""
    allocations = _argument_allocations(df)
    named = frozenset(allocations.values())
    waits = df.sync_names("wait")
    later = [after]  # later[i]: the allocations body[i:] (or ``after``) access
    for statement in reversed(body):
        later.append(later[-1] | _body_accesses(statement, allocations))
    later.reverse()
    kept: list[ast.stmt] = []
    for index, statement in enumerate(body):
        if _is_wait(statement, waits) and not isinstance(statement, ast.If):
            if _orders(df, statement, later[index + 1], named, publishes=True):
                kept.append(statement)
        else:
            # A loop's next iterations follow the waits in its body.
            inner = later[index + isinstance(statement, ast.If)]
            block = functools.partial(_without_waits, df=df, after=inner)
            kept.append(_rebuilt(statement, block, copy=False) or statement)
    return kept


def _roots() -> dict[int, tuple[set[int], set[int]]] | None:
    """The roots storing to and loading each allocation (``_allocation``), from
    the tile dependency graph (None without one)."""
    graph = HostFunction.current().device_ir.tile_dependency_graph
    if graph is None:
        return None
    roots: dict[int, tuple[set[int], set[int]]] = {}
    for access, allocation in _access_allocations().items():
        tile_access = graph.accesses[access]
        stores, loads = roots.setdefault(allocation, (set(), set()))
        (loads if tile_access.kind == "load" else stores).add(tile_access.root)
    return roots


def _waits_order_roots(device_function: DeviceFunction) -> bool:
    """Whether dependency waits, which a partition can keep, order the roots:
    barrier mode orders them by a grid barrier only the body runs."""
    return device_function.config.cross_loop_pipeline != "barrier"


def _ordered_tensors(device_function: DeviceFunction) -> set[str]:
    """Tensor arguments only roots that do not read them write, which a gated
    partition's kept waits order (none without such waits)."""
    if not _waits_order_roots(device_function):
        return set()
    roots = _roots() or {}
    return {
        name
        for name, allocation in _argument_allocations(device_function).items()
        if (stores := roots.get(allocation, (set(), set()))[0])
        and not stores & roots[allocation][1]
    }


def _lift_pre_wait(
    body: ast.FunctionDef, device_function: DeviceFunction
) -> ast.FunctionDef | None:
    """The pre-wait loops' statements (``DeviceFunction.pre_wait_block``: the
    entry loop and copies of the preamble values it reads) as a function the
    kernel calls before its partitions start, so before every partition's grid
    wait and launch-state read; they leave the body (the originals of those
    values stay in its preamble)."""
    block = {id(statement) for statement in device_function.pre_wait_block}
    if not block:
        return None
    lifted = [s for s in body.body if id(s) in block]
    assert len(lifted) == len(block), "the pre-wait loops sit in the kernel body"
    body.body = [s for s in body.body if id(s) not in block]
    return _function(f"{body.name}_pre_wait", body.args, lifted)


def _launch_state(
    body: ast.FunctionDef, device_function: DeviceFunction
) -> tuple[ast.FunctionDef, ast.FunctionDef, list[str], list[str]] | None:
    """The body's per-launch state reads (a function every partition calls) and
    rewrites (one the kernel calls after the join): (launch, finish, names, the
    names the launch function returns: names and the timeline's clock reads
    ahead of the first state read, which so stay right after the grid wait)."""
    launch = device_function.sync_names("launch")
    statements = [
        s
        for s in body.body
        if isinstance(s, ast.Assign)
        and (targets := _stored_names([s]))
        and targets <= launch
    ]
    if not statements:
        return None
    names = [n for s in statements for n in sorted(_stored_names([s]))]
    # The reads and the statements they depend on, in program order.
    prefix = body.body[: body.body.index(statements[-1]) + 1]
    stamps = device_function.sync_names("stamp")
    clocks = [
        s
        for s in body.body[: body.body.index(statements[0])]
        if isinstance(s, ast.Assign)
        and (targets := _stored_names([s]))
        and targets <= stamps
    ]
    prologue = [
        cast("ast.stmt", clone_ast(s))
        for s in _slice(
            prefix,
            set(),
            lambda s: s in statements or s in clocks or _is_gdc_wait(s),
        )
    ]
    # Every partition runs the reads (they must not write anything); the rewrites
    # sit at the body's top level, one per read.
    writes = {id(write) for write in device_function.launch_writes}
    rewrites = [s for s in body.body if id(s) in writes]
    if (
        any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and (node.func.attr == "store" or node.func.attr.startswith("atomic"))
            for statement in prologue
            for node in ast.walk(statement)
        )
        or not len(rewrites) == len(writes) > 0
        or not set(names) <= {n for s in rewrites for n in _names(s)}
    ):
        raise RingFallback("the ring: launch state the partitions cannot share")
    body.body = [
        s
        for s in body.body
        if s not in statements and s not in clocks and s not in rewrites
    ]
    read = [*names, *(n for s in clocks for n in sorted(_stored_names([s])))]
    returned = statement_from_string(f"return {', '.join(read)},")
    launch_fn = _function(f"{body.name}_launch", body.args, [*prologue, returned])
    finish_args = cast("ast.arguments", clone_ast(body.args))
    finish_args.args.extend(create_arg(name) for name in names)
    finish = _function(f"{body.name}_finish", finish_args, rewrites)
    return launch_fn, finish, names, read


def _function(
    name: str, args: ast.arguments, body: list[ast.stmt], decorator: str = "gluon.jit"
) -> ast.FunctionDef:
    return create(
        ast.FunctionDef,
        name=name,
        args=clone_ast(args),
        body=body,
        decorator_list=[expr_from_string(decorator)],
        type_params=[],
    )


# ---- the partitions: slices of the body -----------------------------------------


def _names(node: ast.AST | None) -> set[str]:
    return set() if node is None else _all_names([node])


def _name(name: str) -> ast.Name:
    return create(ast.Name, id=name, ctx=ast.Load())


def _call(attribute: str, args: list[ast.expr]) -> ast.Call:
    func = expr_from_string(f"{ALIAS}.{attribute}")
    return create(ast.Call, func=func, args=args, keywords=[])


def _ring_calls(node: ast.AST, attribute: str) -> list[ast.Call]:
    return [
        c for c in ast.walk(node) if _is_tl_call(c, frozenset([attribute]), _MODULES)
    ]


def _parameters(call: ast.Call) -> list[str]:
    """The parameters of the ring (or ``gluon_ops``) function ``call`` calls."""
    attr = cast("ast.Attribute", call.func).attr
    callee = globals().get(attr) or getattr(gluon_ops, attr)
    fn = callee.fn if isinstance(callee, JITFunction) else callee
    return list(inspect.signature(fn).parameters)


def _arg_index(call: ast.Call, name: str) -> int:
    """The position of parameter ``name`` of the ring (or ``gluon_ops``)
    function ``call`` calls."""
    return _parameters(call).index(name)


def _arg(call: ast.Call, name: str) -> ast.expr:
    """Argument ``name`` of a call of a ring (or ``gluon_ops``) function."""
    return call.args[_arg_index(call, name)]


def _given(call: ast.Call, name: str) -> ast.expr | None:
    """Argument ``name`` of a call of a ring (or ``gluon_ops``) function,
    positional or keyword; None where the call leaves it to its default (or
    the function has no such parameter)."""
    parameters = _parameters(call)
    if name not in parameters:
        return None
    if (index := parameters.index(name)) < len(call.args):
        return call.args[index]
    return next((k.value for k in call.keywords if k.arg == name), None)


def _skip(acquire: ast.Call) -> ast.Call:
    """The ``ring_skip`` of an acquire's step (from its same-named arguments and
    a packed group's keywords)."""
    names = ring_skip.arg_names[: ring_skip.arg_names.index("ARRIVE")]  # pyrefly: ignore [missing-attribute]
    skip = _call("ring_skip", [_arg(acquire, n) for n in names])
    skip.keywords = _keywords(acquire, "J", "PACK")
    return skip


# A lane box's acquire keywords (``RingLowering._lane_read``), its put's too.
_LANE_KEYWORDS = ("LANE", "lane_empty", "lane_step", "LANE_FIRST")
# A lane read's accumulator-ready argument until ``_place_lane_reads`` names
# its step's wait.
_LANE_READY = "_helion_lane_ready"
# A packed acquire's keywords its producer's put takes (``_pack_loops``).
_PACKED = ("J", "N", "PACK", "STRIDE")
# A put's keywords beside its group's packing: a tail step's, a row gather's.
_PUT_KEYWORDS = ("HEAD", "GATHER", *_PACKED, *_LANE_KEYWORDS)


def _grouped_steps(
    steps: dict[tuple[int, int], list[_Site]],
    channel: int,
    m: int,
    statements: list[list[ast.stmt]],
) -> dict[tuple[int, int], list[_Site]]:
    """``steps`` (``RingLowering._lanes``'s) with each ``m`` consecutive steps
    of a loop (its ``statements`` by step, ``_pack_plan``) one step, the
    group's sites in order under its first."""
    grouped = {key: list(found) for key, found in steps.items()}
    dots = [  # each step's dot
        next(
            cast("int", op.step)
            for s in found
            if (op := _ring_op(s)) and op.role == "acquire"
        )
        for found in statements
    ]
    for i, dot in enumerate(dots):
        if (lead := dots[i - i % m]) != dot and (channel, dot) in grouped:
            grouped[(channel, lead)] += grouped.pop((channel, dot))
    return grouped


def _ring_call(node: ast.AST, attribute: str) -> ast.Call | None:
    return next(iter(_ring_calls(node, attribute)), None)


def _ring_op(statement: ast.AST) -> gluon_ops.RingOp | None:
    """The ring statement's record (``gluon_ops.RingOp``), else None."""
    op = getattr(statement, "_plan", None)
    return op if isinstance(op, gluon_ops.RingOp) else None


def _op(statement: ast.AST, *roles: str) -> ast.Call | None:
    """The call of ``statement`` where its emitter recorded one of ``roles``
    (``gluon_ops.RingOp``), else None: a take's is its wait."""
    if (op := _ring_op(statement)) is None or op.role not in roles:
        return None
    if op.role == "take":
        return cast(
            "ast.Call", next(c for c in ast.walk(statement) if gluon_ops.wait_record(c))
        )
    return cast("ast.Call", cast("ast.Expr", statement).value)


def _step_of(statement: ast.stmt) -> str | None:
    """The counter ``statement`` steps (``c = c + 1``), else None."""
    if (
        isinstance(statement, ast.Assign)
        and isinstance(target := statement.targets[0], ast.Name)
        and isinstance(value := statement.value, ast.BinOp)
        and isinstance(value.op, ast.Add)
        and isinstance(value.left, ast.Name)
        and value.left.id == target.id
        and isinstance(value.right, ast.Constant)
    ):
        return target.id
    return None


def _iteration(
    statements: Iterable[ast.stmt], var: str, index: ast.AST, renames: dict[str, str]
) -> list[ast.stmt]:
    """A loop's ``statements`` as its iteration ``index`` runs them, issued ahead
    of it under ``renames``: the loop variable ``var`` bound to ``index`` under
    its own name there, else read as ``index``."""
    copies = [ast_rename(cast("ast.stmt", clone_ast(st)), renames) for st in statements]
    if var not in renames:
        return [_substituted(st, var, index) for st in copies]
    return [statement_from_string(f"{renames[var]} = {{v}}", v=index), *copies]


def _pure(statement: ast.stmt) -> bool:
    """Whether ``statement`` assigns pure calls."""
    return isinstance(statement, ast.Assign) and all(
        _effect_kind(c) == "pure"
        for c in ast.walk(statement.value)
        if isinstance(c, ast.Call)
    )


def _load_args(load: ast.Call) -> list[ast.expr]:
    """A ``tl.load``'s pointer, mask and other (None if not given), positional
    or keyword."""
    names = ["pointer", "mask", "other"]
    given = dict(zip(names, load.args, strict=False))
    given.update({k.arg: k.value for k in load.keywords if k.arg in names})  # pyrefly: ignore [no-matching-overload]
    return [given.get(name, ast.Constant(None)) for name in names]


def _substituted(statement: ast.stmt, name: str, value: ast.AST) -> ast.stmt:
    """A copy of ``statement`` reading ``value`` for the name ``name``."""

    class Substitute(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == name and isinstance(node.ctx, ast.Load):
                return cast("ast.AST", clone_ast(value))
            return node

    return cast("ast.stmt", Substitute().visit(cast("ast.AST", clone_ast(statement))))


def _rotated_body(
    body: list[ast.stmt],
    mma: set[str],
    waits: set[str],
    packed: bool = True,
) -> list[ast.stmt]:
    """``body`` with every loop ``_rotate_loop`` rotates, for the
    partitions other than the body to slice: one rotated order for all of
    them (the producers, gated ones and pollers too, their skips and puts
    replaying it), while the body's own statements keep theirs.  The rest of
    ``body`` is shared, not copied.  A packed loop (``_pack_loops``) rotates for
    the MMA side alone (``packed``): its steps are groups, which the producers
    fill in turn."""
    names = _all_names(body)

    def block(statements: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for statement in statements:
            new = statement
            if isinstance(statement, ast.For | ast.While | ast.If):
                inner, orelse = block(statement.body), block(statement.orelse)
                if inner is not statement.body or orelse is not statement.orelse:
                    new = _with_body(statement, inner, orelse)
            rotated = (
                _rotate_loop(new, mma, waits, names)
                if isinstance(new, ast.For)
                and (packed or not getattr(new, "_packed", False))
                else None
            )
            out.extend(rotated or [new])
        changed = len(out) != len(statements) or any(
            a is not b for a, b in zip(out, statements, strict=True)
        )
        return out if changed else statements

    return block(body)


def _with_body(
    statement: ast.For | ast.While | ast.If,
    body: list[ast.stmt],
    orelse: list[ast.stmt] | None = None,
) -> ast.stmt:
    """A shallow copy of ``statement`` with ``body`` (and ``orelse``)."""
    fields = {f: getattr(statement, f) for f in statement._fields}
    fields.update(body=body, orelse=statement.orelse if orelse is None else orelse)
    kind = next(k for k in (ast.For, ast.While, ast.If) if isinstance(statement, k))
    return create(kind, **fields)


def _rehold(
    moved: list[ast.stmt],
    rest: list[ast.stmt],
    stamps: dict[int, tuple[list[ast.stmt], list[ast.stmt]]],
) -> None:
    """Give ``rest`` its own copy of each clock hold (``Timeline.hold``: a
    step's full wait end, stamped once per step after its first acquire) a
    moved acquire takes and a stamp left in ``rest`` reads (a dot of the same
    step): right after ``rest``'s first acquire of that step (the same full
    barrier and step), else ahead of the first reader.  Moved under the next
    step's guard, the hold no longer dominates them."""

    def after(st: ast.stmt) -> list[ast.stmt]:
        return stamps.get(id(st), ([], []))[1]

    def key(st: ast.stmt) -> tuple[str, str] | None:
        return None if (call := _op(st, "acquire")) is None else _step_key(call)

    def first_read(names: set[str]) -> int | None:
        """The first statement of ``rest`` whose stamps read ``names`` before
        ``rest`` stores them."""
        for i, st in enumerate(rest):
            before, later = stamps.get(id(st), ([], []))
            for each in (*before, st, *later):
                if _read_names(each) & names:
                    return i
                if _stored_names([each]) & names:
                    return None
        return None

    for owner in moved:
        for hold in after(owner):
            reader = first_read(_stored_names([hold]))
            if reader is None or key(owner) is None:
                continue
            copy = cast("ast.stmt", clone_ast(hold))
            copy._plan = gluon_ops.Stamp(False)  # pyrefly: ignore [missing-attribute]
            acquire = next(
                (i for i, st in enumerate(rest[: reader + 1]) if key(st) == key(owner)),
                None,
            )
            if acquire is not None:
                after_ = stamps.setdefault(id(rest[acquire]), ([], []))[1]
                after_.insert(0, copy)
            else:
                copy._plan = gluon_ops.Stamp(True)  # pyrefly: ignore [missing-attribute]
                stamps.setdefault(id(rest[reader]), ([], []))[0].append(copy)


def _rotate_loop(
    loop: ast.For, mma: set[str], waits: set[str], names: set[str]
) -> list[ast.stmt] | None:
    """``loop`` rotated, or None: when its MMA side issues INDEPENDENT dots (on
    accumulator rings claimed in the step, ``acc_claim``) beside DEPENDENT
    ones (``carry_claim``, a back-edge wait: ``gluon_ops.WaitRecord``), the
    next step's independent dots pass the step's wait, the first step's issue
    ahead of the loop.  What moves is their MMA side: the slot
    acquires and the skips of their steps, the claims, MMAs and commits, and
    the steps of the counters they read last.  It goes right before the step's
    first remaining statement on their channels (or its first dependent
    claim), once the body took the step's fresh results (their rings then have
    room, their counters are the next step's), with the scalars it reads
    recomputed for the next step under names of their own: pure values and
    plain loads of the loop variable, loop invariants and each other.  Else
    the loop keeps its order (logged, naming the channels and why).  Timeline
    stamps go with the statements they stamp (``gluon_ops.Stamp``): a profiled
    loop takes the same order."""
    stamps: dict[int, tuple[list[ast.stmt], list[ast.stmt]]] = {}
    statements: list[ast.stmt] = []
    pending: list[ast.stmt] = []
    for st in loop.body:
        if not isinstance(anchor := getattr(st, "_plan", None), gluon_ops.Stamp):
            stamps.setdefault(id(st), ([], []))[0].extend(pending)
            statements.append(st)
            pending = []
        elif anchor.before:
            pending.append(st)
        else:
            stamps.setdefault(id(statements[-1]), ([], []))[1].append(st)

    def stamped(sts: Iterable[ast.stmt]) -> list[ast.stmt]:
        """``sts``, each with its stamps."""
        out = []
        for st in sts:
            before, after = stamps.get(id(st), ([], []))
            out += [*before, st, *after]
        return out

    def crossed(st: ast.stmt) -> bool:
        return any(
            (r := gluon_ops.wait_record(c)) is not None and r.back_edge
            for c in ast.walk(st)
        )

    if not isinstance(loop.target, ast.Name) or not any(map(crossed, statements)):
        return None
    var = loop.target.id

    def arg(st: ast.stmt, role: str, name: str) -> set[str]:
        call = _op(st, role)
        return set() if call is None else _names(_arg(call, name))

    def stored(role: str) -> dict[str, ast.stmt]:
        """The ``role`` statements (``gluon_ops.RingOp``), by the name each stores."""
        return {
            cast("ast.Name", cast("ast.Assign", st).targets[0]).id: st
            for st in statements
            if (op := _ring_op(st)) is not None and op.role == role
        }

    def step(st: ast.stmt) -> int | None:
        return None if (op := _ring_op(st)) is None else op.step

    claims, slots, captures = map(stored, ("claim", "acquire", "capture"))
    dots = [
        st
        for st in statements
        if (dot := _op(st, "mma")) is not None
        and _names(_arg(dot, "tm")) & claims.keys()
        and (_names(_arg(dot, "a")) | _names(_arg(dot, "b"))) & slots.keys()
    ]
    if not dots:
        return None
    read = set().union(*(_read_names(st) for st in dots))
    acquires = [st for n, st in slots.items() if n in read]
    mine = [st for n, st in claims.items() if n in read]
    rings = set().union(*(arg(st, "claim", "buffers") for st in mine))
    # A ring's claims, commits and takes step one tile counter.
    tiles = set().union(*(arg(st, "claim", "tile") for st in mine))
    commits = [
        st
        for st in statements
        if arg(st, "commit", "tile") & tiles
        and any(statements.index(d) < statements.index(st) for d in dots)
    ]
    steps = {step(st) for st in acquires} - {None}
    skips = [st for st in statements if _op(st, "skip") and step(st) in steps]
    counters = {c for st in statements if (c := _step_of(st)) is not None}
    # Their channels' barriers and counters: a packed loop's step is its group's
    # (``_pack_loops``), a value of the loop variable each step computes.
    channels = set().union(
        *(arg(st, "acquire", n) for st in acquires for n in ("full", "empty", "step"))
    ) - (_stored_names(statements) - counters)
    ahead = {id(st) for st in (*acquires, *mine, *dots, *commits, *skips)}
    # A shared slot's step moves whole (``RingLowering._take_shared``): the
    # capture of its number and its free go with the readers reading them.
    read_ahead = set().union(*(_read_names(st) for st in statements if id(st) in ahead))
    moved_takes = {n for n in captures if n in read_ahead}
    ahead |= {id(captures[n]) for n in moved_takes}
    ahead |= {
        id(st)
        for st in statements
        if _op(st, "free") is not None and _read_names(st) & moved_takes
    }
    # Each counter step goes with its last reader.
    last: dict[str, int] = {}
    for st in statements:
        if (counter := _step_of(st)) is not None:
            if last.get(counter) in ahead:
                ahead.add(id(st))
        else:
            last |= dict.fromkeys(_read_names(st) & counters, id(st))
    moved = [st for st in statements if id(st) in ahead]
    rest = [st for st in statements if id(st) not in ahead]
    _rehold(moved, rest, stamps)
    at = next(
        (i for i, st in enumerate(rest) if _names(st) & channels or crossed(st)),
        len(rest),
    )
    stored = _stored_names(statements)
    needed = (_free_names(moved) & stored) - {var} - counters
    # Their definitions: each the step's only one, ahead of every moved read.
    at_index = {id(st): i for i, st in enumerate(statements)}
    defined: dict[str, list[int]] = {}
    for i, st in enumerate(statements):
        for n in _stored_names([st]):
            defined.setdefault(n, []).append(i)
    deps = _slice(
        [st for st in statements[: at_index[id(moved[-1])]] if id(st) not in ahead],
        set(needed),
    )
    redefined = any(
        len(defined[n]) > 1
        or any(defined[n][0] > at_index[id(m)] for m in moved if n in _read_names(m))
        for n in _stored_names(deps)
    )
    call = loop.iter
    refusal = (
        "its MMA side sits in a nested block"
        if any(
            not isinstance(st, ast.Assign | ast.Expr) and _mma_side(st, mma)
            for st in statements
        )
        else "its range is not range([begin,] end[, step])"
        if not (isinstance(call, ast.Call) and 1 <= len(call.args) <= 3)
        else "the body steps their channels, in the order it keeps"
        if any(
            _names(st) & channels
            and not _mma_side(st, mma)
            and not _op(st, "skip")
            and _step_of(st) is None
            for st in rest
        )
        else "it waits on other roots' writes, which a step ahead would overtake"
        if any(isinstance(n, ast.stmt) and _is_wait(n, waits) for n in ast.walk(loop))
        else "a fresh dot it does not move shares their accumulator ring"
        if any(
            arg(st, "claim", "buffers") & rings and id(st) not in ahead
            for st in statements
        )
        else "the step reads what the moved statements store"
        if any(_read_names(st) & (_stored_names(moved) - counters) for st in rest)
        else "the body takes the step's fresh results after its dependent dots"
        if any(arg(st, "take", "tile") & tiles for st in rest[at:])
        else "the next step's operands read what the loop carries, or effects"
        if redefined
        or needed - _stored_names(deps)
        or (_free_names(deps) - {var}) & stored
        or not all(
            isinstance(st, ast.Assign)
            and all(
                _effect_kind(c) == "pure"
                or (_is_tl_call(c, frozenset(["load"])) and not _is_volatile(c))
                for c in ast.walk(st.value)
                if isinstance(c, ast.Call)
            )
            for st in deps
        )
        else None
    )
    if refusal is not None:
        log.info(
            "the ring: loop %s keeps its issue order, channels %s: %s",
            var,
            ", ".join(sorted(c for c in channels if "_full" in c)),
            refusal,
        )
        return None

    def fresh(n: str, suffix: str) -> str:
        new = f"{n}{suffix}"
        while new in names:
            new += "_"
        names.add(new)
        return new

    renames = {n: fresh(n, "_next") for n in sorted(_stored_names(deps))}
    # The first step's copy (ahead of the loop) stores under names of its own,
    # which the loop does not carry.
    first_renames = {
        n: fresh(n, "_first") for n in sorted(_stored_names([*deps, *moved]) - counters)
    }
    lo, hi, step = range_bounds(
        cast("ast.Call", call).args, ast.Constant(0), ast.Constant(1)
    )

    def copy(node: ast.expr) -> ast.expr:
        return cast("ast.expr", clone_ast(node))

    bound: list[ast.stmt] = []
    if not isinstance(hi, ast.Name | ast.Constant):
        # The guards' bound, once ahead of the loop (as its range reads it).
        end = fresh(f"{var}_end", "")
        bound.append(statement_from_string(f"{end} = {{hi}}", hi=copy(hi)))
        hi = _name(end)
    # The k-th moved claim (and commit) of a ring takes its tile k past the
    # counter, which the body's takes of the step advanced (theirs follow them).
    offsets: dict[int, tuple[str, int]] = {}
    for kind in ("claim", "commit"):
        seen: dict[str, int] = {}
        for st in moved:
            for tile in arg(st, kind, "tile"):
                offsets[id(st)] = (tile, seen.get(tile, 0))
                seen[tile] = seen.get(tile, 0) + 1

    def issued(index: ast.expr, names: dict[str, str]) -> list[ast.stmt]:
        statements = [*deps, *stamped(moved)]
        out = _iteration(statements, var, index, names)
        for i, st in enumerate(statements):
            if (offset := offsets.get(id(st), ("", 0)))[1]:
                tile, k = offset
                plus = cast("ast.expr", expr_from_string(f"{tile} + {k}"))
                out[i] = _substituted(out[i], tile, plus)
        return out

    following = cast(
        "ast.expr", expr_from_string("{v} + {s}", v=_name(var), s=copy(step))
    )
    guard = create(
        ast.If,
        test=expr_from_string("{f} < {h}", f=following, h=copy(hi)),
        body=issued(copy(following), renames),
        orelse=[],
    )
    first = create(
        ast.If,
        test=expr_from_string("{l} < {h}", l=copy(lo), h=copy(hi)),
        body=issued(copy(lo), {**renames, **first_renames}),
        orelse=[],
    )
    return [
        *bound,
        first,
        _with_body(loop, [*stamped(rest[:at]), guard, *stamped(rest[at:])]),
    ]


class _Slice:
    """Keeps the statements a partition's seeds depend on, plus their control flow.
    Seeds: a producer's acquires (``puts``), the MMA side (``puts`` None), the
    ticket takes (``claims``).  Only a gated partition keeps dependency waits; any
    other effect a seed depends on rejects the configuration."""

    def __init__(
        self,
        device_function: DeviceFunction,
        puts: set[str] | None,
        gated: bool,
        mma: set[str] | None = None,
        claims: dict[int, ast.expr] | None = None,
        tagged: tuple[
            dict[str, tuple[int, ...]], dict[str, list[tuple[str, str, bool]]]
        ]
        | None = None,
        owner: tuple[int, int] = (0, 1),
    ) -> None:
        self.device_function = device_function
        self.puts = puts
        self.gated = gated
        # Tagged operands' geometries and group steps (``RingLowering.emit``).
        self.tagged, self.tagged_steps = tagged or ({}, {})
        # (this poller, pollers): poller i fills tagged steps i mod pollers, only
        # poller 0 the others; each arrives on every step (no parity aliasing).
        self.owner = owner
        # The weight producer (even once its reads make it keep waits).
        self.weights = not gated and bool(puts)
        # The allocations whose reads' waits a gated producer keeps (None: all).
        self.reads: frozenset[int] | None = None
        # The allocations the tensor arguments name (``_orders``).
        self.named = frozenset(_argument_allocations(device_function).values())
        self.mma = mma or set()
        self.claims = claims
        self.scheduled = set(device_function.sync_roles)
        self.waits = device_function.sync_names("wait")
        self.polls = device_function.sync_names("poll")
        self.helpers = {name for name, *_ in device_function.triton_outlined_helpers}
        # Partition stamps (``_stamp_slice``): the stamps it keeps; for a gated
        # producer, the stamp after a kept wait spin (in a task or not), and
        # the task marks' test (the enclosing blocks a mark starts, ``tasks``).
        self.stamps: AbstractSet[str] = frozenset()
        self.wait_stamp: Callable[[bool], ast.stmt] | None = None
        self.is_mark: Callable[[ast.stmt], bool] = lambda statement: False
        self.tasks = 0

    def block(
        self, body: list[ast.stmt], live: set[str], follows: bool
    ) -> list[ast.stmt]:
        task = any(self.is_mark(statement) for statement in body)
        self.tasks += task
        kept = self._block(body, live, follows)
        self.tasks -= task
        return kept

    def _block(
        self, body: list[ast.stmt], live: set[str], follows: bool
    ) -> list[ast.stmt]:
        kept: list[ast.stmt] = []
        for statement in reversed(body):
            later = follows or bool(kept)
            producer = bool(self.puts)
            if later and producer and self.unordered(statement):
                raise RingFallback(
                    "the ring: a producer cannot order its loads after "
                    f"{ast.unparse(statement)}"
                )
            # It keeps the waits ordering its reads (guarded ones one by one).
            if (
                self.gated
                and later
                and not isinstance(statement, ast.If)
                and _is_wait(statement, self.waits)
                and _orders(self.device_function, statement, self.reads, self.named)
            ):
                if self.wait_stamp is not None and isinstance(statement, ast.While):
                    stamp = self.wait_stamp(self.tasks > 0)
                    live -= _stored_names([stamp])
                    live |= _read_names(stamp)
                    kept.append(stamp)
                live |= _names(statement) - _stored_names([statement])
                kept.append(_scalar_form(statement, self.device_function.sync_roles))
            elif (result := self.statement(statement, live, later)) is not None:
                kept.extend(reversed(result) if isinstance(result, list) else [result])
        kept.reverse()
        return kept

    def unordered(self, statement: ast.stmt) -> bool:
        """Whether a producer cannot reproduce ``statement``'s synchronization: a user
        call or impure inline asm that is not one of the scheduler's."""
        if isinstance(statement, (ast.For, ast.While, ast.If)) or (
            isinstance(statement, ast.Assign)
            and _stored_names([statement]) <= self.scheduled
        ):
            return False
        for call in (n for n in ast.walk(statement) if isinstance(n, ast.Call)):
            func = call.func
            asm = (
                isinstance(func, ast.Attribute)
                and func.attr == "inline_asm_elementwise"
            )
            user = isinstance(func, ast.Name) and func.id not in self.helpers
            if (asm or user) and _effect_kind(call) != "pure":
                return True
        return False

    def statement(
        self, statement: ast.stmt, live: set[str], follows: bool
    ) -> ast.stmt | list[ast.stmt] | None:
        # A while loop on a wait or poll is a spin, not a loop to replay.
        if isinstance(statement, ast.For) or (
            isinstance(statement, ast.While)
            and not _names(statement.test) & (self.waits | self.polls)
        ):
            return self.loop(statement, live, follows)
        if isinstance(statement, ast.If):
            body_live, else_live = set(live), set(live)
            body = self.block(statement.body, body_live, follows)
            orelse = self.block(statement.orelse, else_live, follows)
            if not body and not orelse:
                return None
            live |= body_live | else_live | _names(statement.test)
            return create(
                ast.If,
                test=statement.test,
                body=body or [create(ast.Pass)],
                orelse=orelse,
            )
        if isinstance(statement, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            return self.assignment(statement, live)
        skip = _ring_call(statement, "ring_skip")
        # Every partition waits for the previous grid (its loop bounds may read
        # what that grid wrote); the MMA side keeps every code prefetch where it
        # is (``_move_prefetch_code``).
        if isinstance(statement, ast.Expr) and (
            _is_gdc_wait(statement)
            or (self.puts is None and _is_prefetch_code(statement.value))
            or (
                (skip and _names(_arg(skip, "NBYTES")) & self.puts)
                if self.puts is not None
                else _mma_side(statement, self.mma)
            )
        ):
            live |= _names(statement)
            return statement
        if (
            _ring_call(statement, "ring_acquire") is not None
            or _stored_names([statement]) & live
        ):
            raise RingFallback(
                f"the ring: a ring partition depends on {ast.unparse(statement)}"
            )
        return None

    def loop(
        self, statement: ast.For | ast.While, live: set[str], follows: bool
    ) -> ast.stmt | None:
        if isinstance(statement, ast.For):
            defined, header = _names(statement.target), _names(statement.iter)
            body_live = set(live)
        else:
            # A kept while loop evaluates its test after every iteration.
            defined, header = set(), _names(statement.test)
            body_live = live | header
        while True:
            entry = set(body_live)
            body = self.block(statement.body, entry, follows)
            carried = entry - defined
            done = carried <= body_live and (follows or not body)
            body_live |= carried
            # A kept statement runs again in the next iteration.
            follows = follows or bool(body)
            if done:
                break
        if not body:
            return None
        live |= carried | header
        if isinstance(statement, ast.While):
            return create(ast.While, test=statement.test, body=body, orelse=[])
        return create(
            ast.For,
            target=statement.target,
            iter=statement.iter,
            body=body,
            orelse=[],
            type_comment=None,
        )

    def assignment(
        self, statement: ast.Assign | ast.AugAssign | ast.AnnAssign, live: set[str]
    ) -> ast.stmt | list[ast.stmt] | None:
        targets = _stored_names([statement])
        if targets & self.stamps:
            live -= targets
            live |= _read_names(statement)
            return statement
        if (take := _ring_call(statement, "task_take")) is not None:
            # Every partition takes every ticket (the task channel counts them).
            statement = cast("ast.Assign", clone_ast(statement))
            if self.claims is not None:
                claim = cast("ast.expr", clone_ast(self.claims[id(take)]))
                statement.value = _call("task_put", [*take.args, claim])
            live -= targets
            live |= _names(statement.value)
            return statement
        if (acquire := _ring_call(statement, "ring_acquire")) is not None:
            if self.puts is None:
                # The consumer side needs the slot alone.
                if not targets & live:
                    return None
                statement = cast("ast.Assign", clone_ast(statement))
                consumer = _ring_call(statement, "ring_acquire")
                assert consumer is not None
                for name in ("desc", "coords"):
                    consumer.args[_arg_index(consumer, name)] = ast.Constant(None)
                del consumer.args[_arg_index(consumer, "TAGGED") :]
                # A tail step's ``HEAD`` is its producer's (``ring_put``): the
                # consumer waits on the slot all the same.
                consumer.keywords = [k for k in consumer.keywords if k.arg != "HEAD"]
                live -= targets
                live |= _names(consumer)
                return statement
            if not _names(_arg(acquire, "NBYTES")) & self.puts:
                return None
            box, first, skip = (
                _arg(acquire, "BOX"),
                _arg(acquire, "FIRST"),
                _skip(acquire),
            )
            tagged = isinstance(box, ast.Name) and box.id in self.tagged
            if self.owner[0] and not tagged:
                # Poller 0's step: the others only take their turn of it.
                if not (isinstance(first, ast.Constant) and first.value):
                    return None
                live |= _names(skip)
                return create(ast.Expr, value=skip)
            live |= _names(acquire)
            if tagged:
                # A tagged operand, polled from its mirror: its loads issue here,
                # every tagged operand of the group step completes at the last.
                runtime = _arg(acquire, "TAGGED")
                assert isinstance(box, ast.Name) and isinstance(runtime, ast.Tuple)
                geometry: list[ast.expr] = [
                    ast.Constant(n) for n in self.tagged[box.id]
                ]
                load = statement_from_string(f"_helion_tagged_{box.id} = 0")
                assert isinstance(load, ast.Assign)
                load.value = _call("tagged_load", [*runtime.elts, *geometry])
                issued: list[ast.stmt] = [load]
                steps = self.tagged_steps.get(box.id, [])
                epoch = runtime.elts[2]
                for index, (other, ring, first) in enumerate(steps):
                    live |= {ring, f"_helion_tagged_{other}"}
                    put: list[ast.expr] = [
                        _name(ring),
                        *(_arg(acquire, a) for a in ring_put_tagged.arg_names[1:5]),  # pyrefly: ignore [missing-attribute]
                        _name(f"_helion_tagged_{other}"),
                        epoch,
                        ast.Constant(first),
                        ast.Constant(index == len(steps) - 1),
                        _name(other),
                        *(ast.Constant(n) for n in self.tagged[other]),
                    ]
                    call = _call("ring_put_tagged", put)
                    issued.append(create(ast.Expr, value=call))
                poller, pollers = self.owner
                if pollers == 1:
                    return issued
                # This poller's steps: on the others' it issues nothing (a zero
                # tuple keeps the name bound) and only takes its turn.
                mine = expr_from_string(
                    f"{ast.unparse(_arg(acquire, 'step'))} % {pollers} == {poller}"
                )
                none = cast("ast.Assign", clone_ast(load))
                none.value = _call("tagged_none", [runtime.elts[0], *geometry])
                result: list[ast.stmt] = [
                    create(ast.If, test=mine, body=[load], orelse=[none])
                ]
                if issued[1:]:
                    result.append(
                        create(
                            ast.If,
                            test=clone_ast(mine),
                            body=issued[1:],
                            orelse=[create(ast.Expr, value=skip)],
                        )
                    )
                return result
            ring_put_call = _call("ring_put", acquire.args)
            # A tail's (``RingLowering._emit_tail``), a packed group's.
            ring_put_call.keywords = _keywords(acquire, *_PUT_KEYWORDS)
            return create(ast.Expr, value=ring_put_call)
        if not targets & live:
            return None
        value = cast("ast.expr", statement.value)
        if self.puts is None and _mma_side(statement, self.mma):
            live -= targets
            live |= _names(value)
            return statement
        for call in (n for n in ast.walk(value) if isinstance(n, ast.Call)):
            if not _may_write(call) or _is_tl_call(call, _SLOT_VIEW_CALLS, _MODULES):
                continue
            roles = self.device_function.sync_roles
            if isinstance(statement, ast.Assign) and all(
                n in roles and roles[n].zero for n in targets
            ):
                live -= targets
                if self.gated:
                    live |= _names(value)
                    return statement
                return statement_from_string(f"{next(iter(targets))} = 0")
            raise RingFallback(
                f"the ring: a ring partition depends on {ast.unparse(statement)}"
            )
        if not isinstance(statement, ast.AugAssign):
            live -= targets
        live |= _names(value)
        return statement


def _claims_lead(
    body: list[ast.stmt], claims: dict[int, ast.expr], puts: set[str] | None
) -> bool:
    """Whether the weight producer steps in every claimed task loop (so its ring
    paces the claims it would issue)."""
    if not puts:
        return False
    for loop in (n for statement in body for n in ast.walk(statement)):
        if not isinstance(loop, ast.While) or not any(
            id(take) in claims for take in _ring_calls(loop, "task_take")
        ):
            continue
        sizes = [
            _arg(c, "NBYTES")
            for c in [
                *_ring_calls(loop, "ring_acquire"),
                *_ring_calls(loop, "ring_skip"),
            ]
        ]
        if not any(_names(size) & puts for size in sizes):
            return False
    return True


def _take_claims(body: list[ast.stmt], names: set[str]) -> dict[int, ast.expr]:
    """Turn the body's ticket claims into task-channel takes; returns each take's
    claim (by id), which the claiming partition issues instead."""
    claims: dict[int, ast.expr] = {}
    for block in _blocks(create(ast.Module, body=body, type_ignores=[])):
        for index in reversed(range(len(block))):
            statement = block[index]
            if not (
                isinstance(statement, ast.Assign)
                and (targets := _stored_names([statement]))
                and targets <= names
            ):
                continue
            take = expr_from_string(
                f"{ALIAS}.task_take({_TASKS}, {_TASK_FULL}, {_TASK_EMPTY}, "
                f"{_TASK_STEP}, {_TASK_DEPTH})"
            )
            claims[id(take)] = statement.value
            statement.value = cast("ast.expr", take)
            block.insert(
                index + 1, statement_from_string(f"{_TASK_STEP} = {_TASK_STEP} + 1")
            )
    return claims


# ---- partition stamps (``megakernel_timeline_steps``) ---------------------------
# The body carries every partition's stamps, tagged by role, next to the seeds of
# that partition: each slice keeps its own (the names they read stay live, so the
# task marks too), the body drops the others'.


def _stamp_ring(
    body: list[ast.stmt],
    timeline: Timeline,
    channels: dict[bool, int],
    group_puts: dict[int, set[str]],
    mma: set[str],
    shared: set[str],
) -> dict[str, set[str]]:
    """Insert the partitions' stamps into the body: around a step's first put of
    each producer (a packed group's: its first iteration's), after a step's first acquire (its consumer), each dot (a
    scaled dot's block scales from within; a step without a dot word, a
    register read or dot's release or a tail fill, takes its full wait's end)
    and the accumulator hand-offs, after the release syncs and atomics, and
    after each ticket take, written at the claimed task's head; at each task
    mark, the channels' step counts.  The task words of a role in ``shared``
    have several writers (``Timeline.part``); each stamp's statement says
    which statement it stamps (``gluon_ops.Stamp``).  Returns each role's
    stamps (``producer<g>``, ``mma``, ``claimer``, ``body``)."""
    tags: dict[str, set[str]] = collections.defaultdict(set)
    consumer = {c: "mma" if issued else "body" for issued, c in channels.items()}
    step_channel = {_channel("step", c): c for c in channels.values()}
    group_of = {name: group for group, puts in group_puts.items() for name in puts}
    releases = timeline.device_function.sync_names("release")
    taken, posted = timeline.held("taken"), timeline.held("posted")
    gwaited = {g: timeline.held(f"gwaited{g}") for g in group_puts}

    def tag(role: str, statement: ast.stmt) -> ast.stmt:
        tags[role] |= _stored_names([statement])
        return statement

    def part(role: str, name: str, *value: str) -> ast.stmt:
        return tag(role, timeline.part(name, *value, shared=role in shared))

    def channel_of(call: ast.Call, name: str) -> int | None:
        """The channel whose step counter argument ``name`` of ``call`` counts
        on (a packed group's step adds its group to it, ``_pack_rewrite``)."""
        counters = sorted(_names(_arg(call, name)) & step_channel.keys())
        return step_channel[counters[0]] if counters else None

    def first_put(node: ast.AST, group: int) -> bool:
        return any(
            _first(call) and group_of.get(_arg_name(call, "NBYTES")) == group
            for call in _ring_calls(node, "ring_acquire")
        )

    def walk(block: list[ast.stmt], claimed: bool, top: bool) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        acquired: set[tuple[str, str]] = set()  # (``_step_key``)
        task = create(ast.Module, body=block, type_ignores=[])
        for statement in block:
            if isinstance(statement, (ast.For, ast.While, ast.If)):
                inner = (
                    claimed
                    if isinstance(statement, ast.If)
                    else (
                        isinstance(statement, ast.While)
                        and any(_ring_call(s, "task_take") for s in statement.body)
                    )
                )
                statement.body = walk(statement.body, inner, False)
                statement.orelse = walk(statement.orelse, inner, False)
                out.append(statement)
                acquired.clear()
                continue
            before: list[ast.stmt] = []
            after: list[ast.stmt] = []
            value = (
                statement.value
                if isinstance(statement, ast.Assign | ast.Expr)
                else None
            )
            call = value if isinstance(value, ast.Call) else None
            attr = (
                call.func.attr if call and isinstance(call.func, ast.Attribute) else ""
            )
            if timeline.is_mark(statement):
                after += [
                    statement_from_string(f"{timeline.first(c)} = {step}")
                    for step, c in step_channel.items()
                ]
                if not top:
                    after += [
                        part(f"producer{g}", f"gwait{g}", gwaited[g])
                        for g in group_puts
                        if first_put(task, g)
                    ]
                if claimed:
                    after.append(part("body", "taken", taken))
                    after.append(part("claimer", "posted", posted))
            elif attr == "ring_acquire" and call is not None:
                step = _arg_name(call, "step")
                c = cast("int", channel_of(call, "step"))
                group = group_of.get(_arg_name(call, "NBYTES"))
                if _first(call) and group is not None:
                    role = f"producer{group}"
                    mask = timeline.capped(c, step)
                    if (j := _given(call, "J")) is not None:
                        # A packed group's put is its first iteration's, which
                        # waits for the slot (``_pack_rewrite``).
                        mask = f"({mask}) & ({ast.unparse(j)} == 0)"
                    put = (
                        f"{gluon_ops.ALIAS}.stamp_put({timeline.base} + "
                        f"({timeline.step_word(c, step, f'put{group}')}), "
                        f"{mask}, {timeline.held(f'ready{group}')})"
                    )
                    before.append(tag(role, timeline.hold(f"ready{group}")))
                    after.append(tag(role, timeline.stamped(put)))
                if (key := _step_key(call)) not in acquired:
                    acquired.add(key)
                    # Written after the step's dot or register read: a write
                    # still in flight would hold up a proxy fence of the step.
                    after.append(tag(consumer[c], timeline.hold(f"full{c}")))
            elif (
                attr in ("tmem_dot", "tmem_dot_scaled")
                and call is not None
                # (A dot on its own counter, off the ring's channels, has no steps.)
                and (c := channel_of(call, "count")) is not None
            ):
                step = _arg_name(call, "count")
                role = "mma" if _mma_side(statement, mma) else "body"
                stamp = (
                    f"{timeline.base} + ({timeline.step_word(c, step, 'dot')}), "
                    f"{timeline.capped(c, step)}, {timeline.held(f'full{c}')}"
                )
                if attr == "tmem_dot_scaled":
                    # (Stamped from within, as its block scales are put.)
                    call.keywords.append(
                        create(
                            ast.keyword,
                            arg="stamp",
                            value=expr_from_string(f"({stamp})"),
                        )
                    )
                else:
                    dot = f"{gluon_ops.ALIAS}.stamp_dot({stamp})"
                    after.append(tag(role, timeline.stamped(dot)))
            elif (
                call is not None
                and (
                    (attr == "ring_read" and _arg_name(call, "FREE") == "True")
                    # A register dot's release, a tail's fill step: no dot word.
                    or attr in ("ring_release", "tail_fill")
                )
                and (c := channel_of(call, "step")) is not None
            ):
                step = _arg_name(call, "step")
                full = timeline.held(f"full{c}")
                after.append(tag(consumer[c], timeline.step(c, step, "full", full)))
            elif attr == "acc_commit":
                after.append(part("mma", "commit"))
            elif attr in ("acc_take", "acc_load"):
                after.append(part("body", "acc"))
            elif attr == "task_take":
                after += [
                    tag("body", timeline.hold("taken")),
                    tag("claimer", timeline.hold("posted")),
                ]
            elif _stored_names([statement]) & releases:
                after.append(part("body", "drained"))
            elif (attr == "release_post" and call is not None) or (
                attr.startswith("atomic")
                and any(
                    k.arg == "sem"
                    and ast.literal_eval(k.value) in ("release", "acq_rel")
                    for k in cast("ast.Call", call).keywords
                )
            ):
                after.append(part("body", "released"))
            for stamp in (*before, *after):
                stamp._plan = gluon_ops.Stamp(stamp in before)  # pyrefly: ignore [missing-attribute]
            out += [*before, statement, *after]
            stored = _stored_names([statement])
            acquired = {key for key in acquired if key[1] not in stored}
        return out

    body[:] = walk(body, False, True)
    # The values read ahead of their first assignment.
    body[:0] = [
        *(
            statement_from_string(f"{timeline.first(c)} = tl.full([], 0, tl.int32)")
            for c in channels.values()
        ),
        *(
            tag(
                f"producer{g}",
                statement_from_string(f"{name} = tl.full([], 0, tl.int64)"),
            )
            for g, name in gwaited.items()
        ),
    ]
    return tags


def _stamp_slice(
    body_slice: _Slice,
    stamps: dict[str, set[str]],
    timeline: Timeline,
    shared: set[str],
) -> None:
    """Hand a slice its roles' stamps.  A producer keeping a wait spin stamps
    it: in a task, its word (``shared``: ``_stamp_ring``); ahead of one, the
    clock the task's head writes."""
    roles = _roles(body_slice)
    body_slice.stamps = set().union(*(stamps.get(r, set()) for r in roles))
    # (Every stamp is the scheduler's, made after the slice.)
    body_slice.scheduled = set(timeline.device_function.sync_roles)
    body_slice.is_mark = timeline.is_mark
    if body_slice.puts:
        group = _GATED if body_slice.gated else _UNGATED
        body_slice.wait_stamp = lambda in_task: (
            timeline.part(f"gwait{group}", shared=f"producer{group}" in shared)
            if in_task
            else timeline.hold(f"gwaited{group}")
        )


def _roles(body_slice: _Slice) -> set[str]:
    """The roles whose stamps a slice keeps: a producer of group g's (any of its
    pollers') ``producer<g>``, the MMA side's ``mma`` and, claiming, the
    claimer's."""
    # (The MMA side's seeds are no puts, the claimer's an empty set.)
    role = (
        f"producer{_GATED if body_slice.gated else _UNGATED}"
        if body_slice.puts
        else ("mma" if body_slice.puts is None else "claimer")
    )
    return {role} | ({"claimer"} if body_slice.claims is not None else set())


def _body_stamps(
    body: list[ast.stmt], foreign: set[str], timeline: Timeline, waits: set[str]
) -> list[ast.stmt]:
    """The body without the other partitions' stamps, stamping after each wait
    spin it keeps (until the next task, its last task's word)."""
    kept: list[ast.stmt] = []
    for statement in body:
        if nested := _rebuilt(
            statement,
            functools.partial(
                _body_stamps, foreign=foreign, timeline=timeline, waits=waits
            ),
            copy=False,
        ):
            kept.append(nested)
            if isinstance(statement, ast.While) and _is_wait(statement, waits):
                kept.append(timeline.part("waited"))
        elif not _stored_names([statement]) & foreign:
            kept.append(statement)
    return kept


def _first(acquire: ast.Call) -> bool:
    first = _arg(acquire, "FIRST")
    return isinstance(first, ast.Constant) and first.value is True


def _arg_name(call: ast.Call, name: str) -> str:
    return ast.unparse(_arg(call, name))


def _step_key(acquire: ast.Call) -> tuple[str, str]:
    """The step an acquire waits for: its full barrier and step counter."""
    return _arg_name(acquire, "full"), _arg_name(acquire, "step")


def _mma_side(statement: ast.stmt, mma: set[str]) -> bool:
    """Whether ``statement`` is the MMA side of a dot the MMA partition issues
    (a lane box's acquire is the body's: its reader's)."""
    return any(
        _is_tl_call(call, _MMA_CALLS, _MODULES)
        and (cast("ast.Attribute", call.func).attr in _ACC_CALLS or _names(call) & mma)
        and _given(call, "LANE") is None
        for call in ast.walk(statement)
    )


def _loading_ahead(
    body: list[ast.stmt], device_function: DeviceFunction
) -> list[ast.expr]:
    """The guards of the roots (tile loops) that load ahead of the ring's first
    ringed root (True: an unguarded one, or one guarded by the body's values).
    Launch-state scalar loads and the ringed root's own loads do not count:
    there the fill is the critical path."""
    helpers = {n: b for n, _, b, _ in device_function.triton_outlined_helpers}

    def kinds(node: ast.AST, seen: frozenset[str]) -> Iterator[str]:
        """``node``'s loads and ring steps."""
        if isinstance(node, ast.Call):
            func = node.func
            if _ring_call(node, "ring_acquire") is node:
                yield "step"
            elif _is_load(node):
                yield "load"
            elif isinstance(func, ast.Name) and func.id in helpers.keys() - seen:
                seen |= {func.id}
                for statement in helpers[func.id]:
                    yield from kinds(statement, seen)
        for child in ast.iter_child_nodes(node):
            yield from kinds(child, seen)

    guards: list[ast.expr] = []
    for statement in body:
        found = set(kinds(statement, frozenset()))
        if "step" in found:
            break
        if "load" in found and isinstance(statement, (ast.If, ast.For, ast.While)):
            guarded = isinstance(statement, ast.If) and _names(statement.test) <= {"tl"}
            guards.append(statement.test if guarded else ast.Constant(True))
    return guards


def _any(tests: list[ast.expr]) -> ast.expr:
    if len(tests) == 1:
        return tests[0]
    return (
        create(ast.BoolOp, op=ast.Or(), values=tests) if tests else ast.Constant(False)
    )


def _paced_claims(body: list[ast.stmt], steps: list[str]) -> list[ast.stmt]:
    """The claiming weight producer's task loops over several roots' tickets (a
    claim group's: the loop branches on the ticket): each claim after a ticket
    it issued no ring step for paces on that ticket (``task_pace``).  Claimed
    ahead, a run of light tickets would queue on one worker, each behind the
    last, while other workers take the tickets after them."""
    if not steps:
        return body
    total = " + ".join(steps)

    def paced(block: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for st in block:
            loop_body = st.body if isinstance(st, ast.While) else []
            claims = [
                s
                for s in loop_body
                if isinstance(s, ast.Assign) and _ring_call(s, "task_put") is not None
            ]
            tickets = {name for claim in claims for name in _names(claim.targets[0])}
            if claims and any(
                isinstance(s, ast.If) and _names(s.test) & tickets for s in loop_body
            ):
                assert isinstance(st, ast.While)
                loop: list[ast.stmt] = []
                for s in st.body:
                    if s in claims:
                        loop.append(
                            statement_from_string(
                                f"{ALIAS}.task_pace({_TASK_EMPTY}, {_TASK_STEP}, "
                                f"{_TASK_DEPTH}, {total} == {_TASK_MARK})"
                            )
                        )
                    loop.append(s)
                    if s in claims:
                        loop.append(statement_from_string(f"{_TASK_MARK} = {total}"))
                out.extend(
                    [
                        statement_from_string(f"{_TASK_MARK} = {total}"),
                        create(ast.While, test=st.test, body=loop, orelse=[]),
                    ]
                )
            elif (nested := _rebuilt(st, paced)) is not None:
                out.append(nested)
            else:
                out.append(st)
        return out

    return paced(body)


def _paced_fill(
    body: list[ast.stmt],
    channels: list[int],
    K: int,
    waits: set[str],
    busy: ast.expr,
) -> list[ast.stmt]:
    """The weight producer's paced first fill (``ring_put_paced``): its puts up to
    its first kept wait on the CTAs ``busy`` holds (owed arrivals flush after each
    put, before each skip and that wait)."""
    if isinstance(busy, ast.Constant) and not busy.value:
        return body  # no first fill to pace

    # The channel of each full barrier a step names.
    channel_of = {_channel("full", c): c for c in channels}

    def channel(call: ast.Call) -> int:
        return channel_of[cast("ast.Name", _arg(call, "full")).id]

    def flush(c: int) -> ast.stmt:
        names = [_channel(n, c) for n in ("full", "pace", "step", _DEPTH_NAME)]
        run = _channel("run", c)
        return statement_from_string(
            f"{run} = {ALIAS}.ring_pace_flush({', '.join(names)}, "
            f"{_channel('paced', c)}, {run}, {K})"
        )

    def flushed(st: ast.stmt) -> int | None:
        """The channel a flush statement flushes (else None)."""
        if isinstance(st, ast.Assign) and _is_tl_call(
            st.value, frozenset(["ring_pace_flush"]), _MODULES
        ):
            return channel(st.value)
        return None

    flushes = [flush(c) for c in channels]

    def paced(block: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for st in block:
            if (nested := _rebuilt(st, paced)) is not None:
                st = nested
            elif put := _ring_call(st, "ring_put"):
                c = channel(put)
                state = [_name(_channel(n, c)) for n in ("paced", "run")]
                st = statement_from_string(f"{state[0].id}, {state[1].id} = 0")
                paced_put = _call(
                    "ring_put_paced",
                    [  # pyrefly: ignore [bad-argument-type]
                        *put.args[:2],
                        _name(_channel("pace", c)),
                        *put.args[2:],
                        *state,
                        clone_ast(busy),
                        ast.Constant(K),
                    ],
                )
                paced_put.keywords = _keywords(put, *_PUT_KEYWORDS)
                cast("ast.Assign", st).value = paced_put
            elif skip := _ring_call(st, "ring_skip"):
                out.append(flush(channel(skip)))
            out.append(st)
        return out

    kept: list[ast.stmt] = []
    issued = False
    for index, st in enumerate(body):
        steps = bool(_ring_calls(st, "ring_put") or _ring_calls(st, "ring_skip"))
        if (issued or steps) and _all_names([st]) & waits:
            kept += [cast("ast.stmt", clone_ast(f)) for f in flushes] if issued else []
            kept += body[index:]
            break
        kept += paced([st]) if steps else [st]
        if _ring_calls(st, "ring_put"):
            kept += [cast("ast.stmt", clone_ast(f)) for f in flushes]
        issued |= steps
    paced_channels = {
        channel(put) for st in kept for put in _ring_calls(st, "ring_put_paced")
    }
    if not paced_channels:
        return body
    # A channel none of whose puts is paced owes no arrivals: its flushes would
    # forward nothing, and Triton, folding them, would find its pace barrier dead
    # after its init and give those bytes, an mbarrier still, to a ring buffer.
    channels = [c for c in channels if c in paced_channels]

    def unowed(st: ast.stmt) -> bool:
        return any(
            channel(f) not in paced_channels for f in _ring_calls(st, "ring_pace_flush")
        )

    def owed(block: list[ast.stmt]) -> list[ast.stmt]:
        """``block`` without those flushes (a statement holding none unchanged)."""
        out: list[ast.stmt] = []
        for st in block:
            if not unowed(st):
                out.append(st)
            elif (nested := _rebuilt(st, owed)) is not None:
                out.append(nested)
        return out

    kept = owed(kept)
    # A flush right after the same flush has nothing left to forward.
    kept = [
        st
        for i, st in enumerate(kept)
        if not (i and (c := flushed(st)) is not None and c == flushed(kept[i - 1]))
    ]
    counters = [_channel(n, c) for c in channels for n in ("paced", "run")]
    inits = [statement_from_string(f"{c} = tl.full([], 0, tl.int32)") for c in counters]
    return [*inits, *kept]


def _without_mma(
    body: list[ast.stmt], mma: set[str], dropped: set[str] | None = None
) -> list[ast.stmt]:
    """The body without the MMA partition's side of its dots: with them, the
    views of the slots they acquire (a stacked operand's step view reads its
    first box's slot, ``ring_stack``), the MMA side's too."""
    dropped = set() if dropped is None else dropped
    kept: list[ast.stmt] = []
    for statement in body:
        if nested := _rebuilt(
            statement, functools.partial(_without_mma, mma=mma, dropped=dropped)
        ):
            kept.append(nested)
        elif (
            _mma_side(statement, mma)
            or _ring_call(statement, "ring_skip")
            or (
                isinstance(statement, ast.Assign)
                and _names(statement.value) & dropped
                and isinstance(statement.value, ast.Call)
                and _is_tl_call(statement.value, _SLOT_VIEW_CALLS, _MODULES)
            )
        ):
            dropped |= _stored_names([statement])
        else:
            kept.append(statement)
    return kept


def _steps_a_fill_follows(
    body: list[ast.stmt], steps: set[str], fills: set[str]
) -> set[str]:
    """The ``steps`` (step counter names) whose advance a ``ring_fill`` on one of
    ``fills`` (full barriers) may follow: one later in the body, or in a loop
    around both."""
    advances: list[tuple[str, int, frozenset[int]]] = []
    filled: list[tuple[int, frozenset[int]]] = []
    order = itertools.count()

    def visit(block: list[ast.stmt], loops: frozenset[int]) -> None:
        for statement in block:
            at = next(order)
            if isinstance(statement, (ast.For, ast.While, ast.If)):
                inner = (
                    loops if isinstance(statement, ast.If) else loops | {id(statement)}
                )
                visit(statement.body, inner)
                visit(statement.orelse, inner)
                continue
            if isinstance(statement, ast.Assign):
                advances.extend(
                    (name, at, loops) for name in _stored_names([statement]) & steps
                )
            if any(
                isinstance(full := _arg(call, "full"), ast.Name) and full.id in fills
                for call in _ring_calls(statement, "ring_fill")
            ):
                filled.append((at, loops))

    visit(body, frozenset())
    return {
        name
        for name, at, loops in advances
        if any(later > at or loops & around for later, around in filled)
    }


def _with_skips(
    body: list[ast.stmt],
    skips: dict[str, list[ast.stmt]],
    seen: set[int] | None = None,
) -> list[ast.stmt]:
    """The body with each step's skips before its count advances (once in a
    compound statement several blocks share, as barrier mode's phase loops
    share the roots' statements)."""
    seen = set() if seen is None else seen
    kept: list[ast.stmt] = []
    for statement in body:
        if id(statement) not in seen:
            seen.add(id(statement))
            block = functools.partial(_with_skips, skips=skips, seen=seen)
            _rebuilt(statement, block, copy=False)
        for name in (
            _stored_names([statement]) if isinstance(statement, ast.Assign) else ()
        ):
            kept += skips.get(name, [])
        kept.append(statement)
    return kept


def _written_tensors(device_function: DeviceFunction) -> set[str]:
    """Tensor arguments the kernel writes (``_launch_writes``: all of them for a
    write that may reach any), whose reads a partition may race with.  (The
    compiler's own sync state, a grid barrier's semaphore, carries no data.)"""
    storage = _argument_allocations(device_function)
    written = _launch_writes()
    return {name for name, key in storage.items() if written is None or key in written}


def _scalar_form(statement: ast.stmt, roles: dict[str, SyncRole]) -> ast.stmt:
    """A wait as a one-warp partition runs it: its syncs' scalar forms."""
    if nested := _rebuilt(statement, lambda b: [_scalar_form(s, roles) for s in b]):
        return nested
    targets = _stored_names([statement])
    role = roles.get(next(iter(targets))) if len(targets) == 1 else None
    form = statement if role is None or role.scalar is None else role.scalar
    return cast("ast.stmt", clone_ast(form))


def _is_gdc_wait(statement: ast.stmt) -> bool:
    return (
        isinstance(statement, ast.Expr)
        and isinstance(call := statement.value, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "gdc_wait"
    )


def _partition(
    body: list[ast.stmt], body_slice: _Slice
) -> tuple[list[ast.stmt], set[str]]:
    """The partition's statements, and the tensors it reads that this kernel writes
    without the partition ordering the reads."""
    partition = cast("list[ast.stmt]", clone_ast(body_slice.block(body, set(), False)))
    module = ast.Module(body=partition, type_ignores=[])
    puts = _ring_calls(module, "ring_put")
    # A gated producer's reads of what other roots write follow the kept waits
    # (a tagged operand's mirror reads, their tags); the claims update the ticket.
    claims = _ring_calls(module, "task_put")
    sources = _names(
        ast.Tuple(
            [_arg(c, "desc") for c in [*puts, *_ring_calls(module, "ring_put_paced")]]
            + [_arg(c, "ticket") for c in claims]
            + [_arg(c, "words") for c in _ring_calls(module, "tagged_load")],
            ast.Load(),
        )
    )
    written = _written_tensors(body_slice.device_function)
    if body_slice.gated:
        written -= _ordered_tensors(body_slice.device_function)
    return partition, (_names(module) - sources) & written


def _gathered(body: list[ast.stmt]) -> list[ast.Call]:
    """``body``'s puts of row gathers (``GATHER``; a paced fill's too)."""
    module = ast.Module(body=body, type_ignores=[])
    return [
        put
        for put in (
            *_ring_calls(module, "ring_put"),
            *_ring_calls(module, "ring_put_paced"),
        )
        if any(
            k.arg == "GATHER" and isinstance(k.value, ast.Constant) and k.value.value
            for k in put.keywords
        )
    ]


def _rows_ahead(body: list[ast.stmt]) -> list[ast.stmt]:
    """A producer's row gathers' index loads an iteration ahead (the issuer
    loads the index and issues the gather ahead): in each ``range`` loop, a
    plain load whose value reaches a gathered put's coordinates and whose
    address pure statements of the iteration compute from the loop's variable
    and values the loop does not assign loads the next iteration's value at
    the top of the iteration (masked past the loop's end), the first
    iteration's ahead of the loop; the iteration takes the value loaded an
    iteration earlier, so the load's latency hides under the steps' slot
    waits.  (Only a producer keeping no dependency waits: a gated one's index
    reads follow its waits.)"""
    counter = itertools.count()

    def pure(statement: ast.stmt) -> bool:
        targets = getattr(statement, "targets", ())
        return (
            _pure(statement) and len(targets) == 1 and isinstance(targets[0], ast.Name)
        )

    def issue(
        first: ast.expr,
        suffix: str,
        iv: str,
        chain: list[ast.stmt],
        load: ast.Call,
        bounds: tuple[ast.expr, ast.expr],
        carried: str,
    ) -> list[ast.stmt]:
        """``load`` of iteration ``first`` (``iv``'s value) into ``carried``,
        ``chain`` and the load's names renamed by ``suffix``, the load masked
        past the loop's end (``bounds``: its stop and stride)."""
        renames = {n: f"{n}{suffix}" for n in {iv, *_stored_names(chain)}}
        at = renames[iv]
        out = _iteration(chain, iv, first, renames)
        copy = cast("ast.Call", ast_rename(cast("ast.Call", clone_ast(load)), renames))
        stop, stride = (cast("ast.expr", clone_ast(b)) for b in bounds)
        if (
            isinstance(stride, ast.Constant)
            and isinstance(stride.value, int)
            and stride.value > 0
        ):
            live = expr_from_string(f"{at} < {{e}}", e=stop)
        else:
            live = expr_from_string(
                f"(({{s}} > 0) & ({at} < {{e}})) | (({{s}} < 0) & ({at} > {{e}}))",
                s=stride,
                e=stop,
            )
        given = _load_args(copy)[1]
        if isinstance(given, ast.Constant) and given.value is None:
            mask = cast("ast.expr", live)
        else:
            mask = cast("ast.expr", expr_from_string("({m}) & {l}", m=given, l=live))
        if len(copy.args) > 1:
            copy.args[1] = mask
        else:
            copy.keywords = [k for k in copy.keywords if k.arg != "mask"]
            copy.keywords.append(ast.keyword("mask", mask))
        out.append(statement_from_string(f"{carried} = {{c}}", c=copy))
        for statement in out:
            statement._ahead = True  # pyrefly: ignore [missing-attribute]
        return out

    def rotate(loop: ast.For) -> list[ast.stmt]:
        call = loop.iter
        if not (
            isinstance(loop.target, ast.Name)
            and isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute | ast.Name)
            and (
                call.func.attr if isinstance(call.func, ast.Attribute) else call.func.id
            )
            == "range"
            and not loop.orelse
        ):
            return [loop]
        iv = loop.target.id
        start, stop, stride = range_bounds(call.args, ast.Constant(0), ast.Constant(1))
        assigned = _stored_names(loop.body) | {iv}
        if (_names(stop) | _names(stride)) & assigned:
            return [loop]
        reach = {n for put in _gathered(loop.body) for n in _names(_arg(put, "coords"))}
        before: list[ast.stmt] = []
        top: list[ast.stmt] = []
        for at, statement in enumerate(loop.body):
            if not (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(target := statement.targets[0], ast.Name)
                and isinstance(load := statement.value, ast.Call)
                and _is_tl_call(load, frozenset(["load"]))
                and not _is_volatile(load)
                # (A block pointer's takes no mask.)
                and not any(k.arg == "boundary_check" for k in load.keywords)
                and not getattr(statement, "_ahead", False)
            ):
                continue
            # The value reaches a gathered put's coordinates (through later
            # pure statements of the iteration).
            flows = {target.id}
            for later in loop.body[at + 1 :]:
                if pure(later) and _names(cast("ast.Assign", later).value) & flows:
                    flows |= _stored_names([later])
            if not flows & reach:
                continue
            # Its address: pure statements of the iteration, from the loop's
            # variable and values the loop does not assign (none read before
            # the iteration assigns it).
            needed = _names(load)
            chain: list[ast.stmt] = []
            for earlier in reversed(loop.body[:at]):
                if not _stored_names([earlier]) & needed:
                    continue
                if not pure(earlier):
                    break
                chain.insert(0, earlier)
                needed |= _names(cast("ast.Assign", earlier).value)
            else:
                defined = {iv}
                for st in (*chain, statement):
                    value = cast("ast.Assign", st).value
                    if _names(value) & (assigned - defined):
                        break
                    defined |= _stored_names([st])
                else:
                    k = next(counter)
                    carried, taken = f"{target.id}_ahead{k}", f"{target.id}_taken{k}"
                    rows = (iv, chain, load, (stop, stride), carried)
                    first = cast("ast.expr", clone_ast(start))
                    before += issue(first, f"_first{k}", *rows)
                    top += [statement_from_string(f"{taken} = {carried}")]
                    step = cast(
                        "ast.expr",
                        expr_from_string(
                            f"{iv} + {{s}}", s=cast("ast.expr", clone_ast(stride))
                        ),
                    )
                    top += issue(step, f"_ahead{k}", *rows)
                    loop.body[at] = statement_from_string(f"{target.id} = {taken}")
        loop.body[:0] = top
        return [*before, loop]

    class Ahead(ast.NodeTransformer):
        def visit_For(self, node: ast.For) -> list[ast.stmt]:
            self.generic_visit(node)
            return rotate(node)

    module = Ahead().visit(ast.Module(body=body, type_ignores=[]))
    return cast("list[ast.stmt]", module.body)


def _computes_tensors(body: list[ast.stmt]) -> bool:
    """Whether the partition computes tensor values (not just scalars)."""
    for call in (n for s in body for n in ast.walk(s)):
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
            continue
        # (A pointer load is a tensor only through an arange; tagged words and
        # descriptor loads are tensors.)
        tensors = (
            "arange",
            "reshape",
            "broadcast_to",
            "tagged_load",
            *DESCRIPTOR_LOADS,
        )
        if call.func.attr in tensors:
            return True
        if call.func.attr in ("full", "zeros") and not (
            call.args and isinstance(call.args[0], ast.List) and not call.args[0].elts
        ):
            return True
    return False


def _is_prefetch_code(node: ast.AST) -> TypeGuard[ast.Call]:
    return _is_tl_call(node, frozenset(["prefetch_code"]), ("helion_prefetch_code",))


def _move_prefetch_code(
    body: ast.FunctionDef,
    partitions: list[ast.FunctionDef],
    workers: list[tuple[int, bool]],
    mma: int | None,
) -> bool:
    """Move the code prefetches into the MMA partition (``mma``), idle until
    operands land: each where its slice kept it (the entry one at its start, one
    between roots at its spot), by the partition's warps, on the CTAs the call
    counts (``DeviceFunction.prefetch_code_statement``). Whether the partition
    calls a prefetch now."""
    if mma is None:
        return False
    moved = []

    def here(call: ast.Call) -> ast.stmt:
        # Imported here: importing prefetch_code installs its compiler hook.
        from ...runtime.triton.prefetch_code import prefetch_code_here

        rank = ast.unparse(call.args[0])
        moved.append(call)
        return statement_from_string(prefetch_code_here(workers[mma][0], rank))

    body.body = _rewrite_prefetch_code(body.body, lambda call: None)
    partitions[mma].body = _rewrite_prefetch_code(partitions[mma].body, here)
    return bool(moved)


def _rewrite_prefetch_code(
    statements: list[ast.stmt], replace: Callable[[ast.Call], ast.stmt | None]
) -> list[ast.stmt]:
    """``statements`` with each code prefetch call under them replaced with
    ``replace`` of it (dropped on None)."""
    out: list[ast.stmt] = []
    for statement in statements:
        if isinstance(statement, ast.Expr) and _is_prefetch_code(statement.value):
            if (new := replace(statement.value)) is not None:
                out.append(new)
        else:
            block = functools.partial(_rewrite_prefetch_code, replace=replace)
            out.append(_rebuilt(statement, block, copy=False) or statement)
    return out


def _after_entry_prefetch(body: list[ast.stmt], state: set[str]) -> int:
    """Where a function reads the launch ``state`` without a grid wait to
    replace: after a code prefetch ahead of its first block and first read of
    the state (the entry one, which ``DeviceFunction`` puts where a grid wait
    follows), so that the prefetch issues first; else first."""
    for i, statement in enumerate(body):
        if isinstance(statement, ast.Expr) and _is_prefetch_code(statement.value):
            return i + 1
        if isinstance(statement, (ast.For, ast.While, ast.If)) or (
            _names(statement) & state
        ):
            break
    return 0


# ---- regeneration and finalization ------------------------------------------------


# What a regeneration without a ring feature (``RingFallback.feature``,
# ``env.ring_off``) does instead, as its log line says it, and the reason it
# records for an empty message.
RING_FEATURES = {
    # The kernel's loads stay plain.
    "ring": ("disabled", "rejected"),
    # The ring stays; the dots of its operand fills issue from the body.
    "fills": ("fills disabled", "rejected"),
    # Each reader of an operand several dots read takes a slot of its own.
    "shares": ("shared slots disabled", "rejected"),
    # Each register read that rode its MMA step takes a step of its own.
    "lanes": ("lanes disabled", "rejected"),
    # Keyed peer releases whose publisher finds no free warp issue inline from
    # the body.
    "releases": ("releases inline", "no free warp"),
}


@dataclasses.dataclass(frozen=True)
class GluonRegeneration(RetryPolicy):
    """Generate a gluon kernel again without what its codegen rejected.

    - A ring feature the lowering rejects (``RingFallback``) is left out
      (``env.ring_off``, the rejection's reason; ``RING_FEATURES``).
    - Mirrors' tagged words a rule only codegen checks refuses
      (``TaggedRefusal``), where the compiler picked them (no
      ``cross_loop_transport``), become keyed peer counters
      (``env.tagged_mirrors_refused``, read by ``ConfigSpec.transport_picks``).
      A spelled ``cross_loop_transport`` is no repair: the config is invalid.
    - Accumulator rings that overfill tensor memory (``AccRingsShort``) first
      give the dots each step issues a ring each again, where step groups took
      more (``env.acc_groups_disabled``, ``RingLowering._step_groups``); still
      short, they merge per row class (``env.acc_merged``); still short, or
      where no merge holds them, the per-step dots issue from the body
      (``env.acc_steps_body``) and the rest merge again.

    Each fires at most once per ``generate_ast`` call and feature (its repair
    switches off what raised it), ``AccRingsShort`` at most four times (step
    groups off, merge, per-step dots to the body, merge).  (A dsmem entry a
    rule rejects is no repair: the config is invalid, ``DsmemRefusal``.)
    """

    signals: tuple[type[BaseException], ...] = (
        AccRingsShort,
        RingFallback,
        TaggedRefusal,
    )

    @contextlib.contextmanager
    def scope(self) -> Iterator[None]:
        env = CompileEnvironment.current()
        saved = (
            env.ring_off,
            env.tagged_mirrors_refused,
            env.acc_groups_disabled,
            env.acc_merged,
            env.acc_steps_body,
        )
        try:
            yield
        finally:
            (
                env.ring_off,
                env.tagged_mirrors_refused,
                env.acc_groups_disabled,
                env.acc_merged,
                env.acc_steps_body,
            ) = saved

    def repair(
        self, signal: BaseException, config: Config, *, caller_graphs: bool
    ) -> Config | None:
        env = CompileEnvironment.current()
        if isinstance(signal, AccRingsShort):
            log.info("gluon ring: %s", signal)
            if signal.groups:
                env.acc_groups_disabled = True
            elif signal.plan is None:
                env.acc_merged, env.acc_steps_body = None, True
            else:
                env.acc_merged = signal.plan
            return config
        if isinstance(signal, TaggedRefusal):
            if (
                config.get("cross_loop_transport") is not None
                or env.tagged_mirrors_refused
            ):
                return None
            log.debug(
                "cross_loop_transport: mirrors on keyed peer counters: %s", signal
            )
            env.tagged_mirrors_refused = str(signal)
            return config
        feature = cast("RingFallback", signal).feature
        if feature in env.ring_off:
            return None
        does, default = RING_FEATURES[feature]
        log.info("gluon ring %s: %s", does, signal)
        # The reason (finalize_ring names the ring's), never empty: a set flag.
        # (A new dict: ``scope`` restores the one it saved.)
        env.ring_off = {**env.ring_off, feature: str(signal) or default}
        if feature == "ring" and config.get("cross_loop_pipeline") is not None:
            # A megakernel's ring: num_stages is its depth.
            warn_dropped(
                "num_stages",
                config.num_stages,
                f"its Gluon ring falls back: {env.ring_off[feature]}",
            )
        return config


REGENERATION = GluonRegeneration()


def finalize_ring(fn_def: ast.FunctionDef, ctx: DeviceBodyContext) -> list[ast.stmt]:
    """With a ring, its partitions and the kernel launching them
    (``GluonBackend.finalize_kernel_def``), ``fn_def`` becoming the body
    partition; returns the statements after it."""
    df = ctx.device_function
    if df.ring is None:
        # Hand-set overrides of the ring (its workers' budgets, its K loops'
        # tails, its claim groups): without a ring (none
        # lowered, or it fell back) they would be ignored silently.
        config = df.config.config
        tails = cast("list[int]", config.get(_TAIL_KEY) or [])
        for key, what, given in (
            (
                "worker_registers",
                "worker budgets",
                bool(config.get("worker_registers")),
            ),
            (_TAIL_KEY, "K loops' tails", any(tails)),
            (
                "cross_loop_claim_groups",
                "claim groups",
                bool(config.get("cross_loop_claim_groups")),
            ),
        ):
            if given:
                fallback = CompileEnvironment.current().ring_off.get("ring")
                raise exc.InvalidConfig(
                    f"{key} sets a Gluon ring's {what}, but this kernel lowers "
                    "no ring for this config"
                    + (f" (its ring fell back: {fallback})" if fallback else "")
                )
        return []
    if not df.ring.sites:
        raise RingFallback("no TMA load of this kernel can stream through it")
    return [st for st in df.ring.emit(fn_def) if st is not fn_def]
