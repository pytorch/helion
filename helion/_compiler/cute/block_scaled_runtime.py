"""SM100 native E2M1/UE4M3 and E4M3/UE8M0 block-scaled pipelines.

Prepared operands contain only byte permutations, sign normalization and zero
padding. The native consumer keeps them packed through TMA and shared memory.
MXFP8 operands are read directly from their original K-major tensors; only
their scale bytes need preparation into the native 128-row, four-group layout.
Its producer, MMA and output roles communicate through CUTLASS pipelines. Scale
TMEM is disjoint from the accumulator, including while the epilogue drains it.
"""

from __future__ import annotations

from math import gcd
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import TypeVar
from typing import cast

from cuda.bindings.driver import (  # pyrefly: ignore [missing-import]
    CUstream,  # noqa: TC002
)
import cutlass
from cutlass._mlir.dialects import llvm
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import dsl_user_op
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass.utils import blackwell_helpers
from cutlass.utils import blockscaled_layout
from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout
from cutlass.utils.layout import LayoutEnum

from .block_scaled_config import BALANCED_MAX_BATCHES
from .block_scaled_config import BALANCED_STORE_K_TILES
from .block_scaled_config import K_PREFIX_K_LIMIT
from .block_scaled_config import accumulator_frees_at_load
from .block_scaled_config import balanced_worker_grid
from .block_scaled_config import block_scaled_workspace_shape
from .block_scaled_config import paired_direct_tiles
from .block_scaled_config import tma_output_stage_count
from .block_scaled_window_program import valid_window_program
from .block_scaled_window_runtime import store_gate_window
from .device.ptx import l2_policy_evict_first
from .device.ptx import l2_policy_evict_last
from .device.sync import fence_release_shared_cluster
from .device.sync import mbar_arrive_relaxed_cluster
from .device.sync import mbar_wait_shared_cluster

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._mlir_compat import ir


_Lane = TypeVar("_Lane", int, cutlass.Int32)
_Offset = TypeVar("_Offset", int, cutlass.Uint64)


def _prefix_word(value: object) -> cutlass.Uint64:
    # Uint64(Int32) zero-extends in CuTe. Sign-extend before reinterpreting
    # the bits so differences are correct across zero.
    return cutlass.Uint64(cutlass.Int64(value))


def _retain_batch_weights(
    first: _Offset, last: _Offset, lower: _Offset, upper: _Offset, limit: int
) -> bool | cutlass.Boolean:
    """Use the raw prefix for both spans, even if a product exceeds M."""
    # For a positive span this is rows * limit >= total, without overflow.
    rows = upper - lower
    return (rows != 0) & (rows > (last - first - 1) // limit)


def _route_witness_row(thread: _Lane, group: int) -> _Lane:
    """The one logical row whose checked code this epilogue lane owns."""
    return thread // group + (thread % group) * (128 // group)


def _route_witness_lane(thread: _Lane, packet: _Lane, group: int) -> _Lane:
    """The lane of this warp that holds the current packet's row code."""
    return ((thread % 32) // group) * group + packet


def _shared_release_step(team: _Lane, teams: int, shared_chunks: int) -> _Lane:
    """The step of a drain behind which a thread of ``team`` has read every
    shared chunk it reads.

    A team drains the steps ``team, team + teams, ...`` and the chunks with
    columns of both accumulators are the steps ``0 .. shared_chunks - 1``:
    the last of its own among them, or its first step when the other teams
    read them all.
    """
    behind = max(shared_chunks - teams, 0)
    return behind + (team + teams * (-(-behind // teams)) - behind) % teams


def _registers_own_full_rows(tiled_copy: cute.TiledCopy, width: int) -> bool:
    """True when the accumulator copy gives each thread a full row in column order."""
    if tiled_copy.size != 128:
        return False
    ident = cute.make_identity_tensor((128, width))
    for thread_id in range(128):
        cells = tiled_copy.get_slice(thread_id).partition_D(ident)
        if not (cute.is_static(cells.iterator) and cute.is_static(cells.layout)):
            return False
        # On an identity tensor the iterator is the first (row, column).
        # Coalescing preserves every linear register index.  A single stride
        # of 1@1 therefore maps j to (row, j) over the whole register packet.
        layout = cute.coalesce(cells.layout)
        if (
            cells.iterator != (thread_id, 0)
            or layout.shape != width
            or layout.stride != cute.E(1)
        ):
            return False
    return True


@dsl_user_op
def _scale_copy(
    shared: cute.Tensor,
    tensor: cute.Tensor,
    stage: cutlass.Int32,
    group: tcgen05.CtaGroup,
    *,
    loc: object | None = None,
    ip: object | None = None,
) -> None:
    source = cute.filter_zeros(shared, loc=loc, ip=ip)
    target = cute.filter_zeros(tensor, loc=loc, ip=ip)
    atom = cute.make_copy_atom(
        tcgen05.Cp4x32x128bOp(group), tensor.element_type, loc=loc, ip=ip
    )
    copy = tcgen05.make_s2t_copy(atom, target, loc=loc, ip=ip)
    thread = copy.get_slice(0)
    descriptor = tcgen05.get_s2t_smem_desc_tensor(
        copy, thread.partition_S(source), loc=loc, ip=ip
    )
    cute.copy(
        copy,
        descriptor[None, None, None, None, stage],
        thread.partition_D(target),
        loc=loc,
        ip=ip,
    )


def _compact_a_layouts(
    full: cute.ComposedLayout, logical_rows: int, bk: int
) -> tuple[cute.ComposedLayout, cute.ComposedLayout]:
    """Keep the MMA row view while copying only its live 128-byte K windows."""
    k_stride = cute.get(full.outer.stride, 2)
    # A single 128-byte window has a scalar stride. Wider tiles retain a
    # second K mode whose window stride follows the compact row count.
    if cute.rank(cute.get(full.outer.shape, 2)) == 2:
        k_stride = (cute.get(k_stride, 0), logical_rows * 128)
    strides = (
        cute.get(full.outer.stride, 0),
        cute.get(full.outer.stride, 1),
        k_stride,
        logical_rows * bk,
    )
    mma = cute.make_composed_layout(
        full.inner, 0, cute.make_layout(full.outer.shape, stride=strides)
    )
    load = cute.make_composed_layout(
        full.inner,
        0,
        cute.make_layout(
            (logical_rows, (128, bk // 128), 1),
            stride=(128, (1, logical_rows * 128), 0),
        ),
    )
    return mma, load


@cute.jit
def _transpose_sf_stage_inplace(
    raw_sa: cute.Tensor,
    raw_sb: cute.Tensor,
    stage: cutlass.Int32,
    k_block: cutlass.Int32,
    m_start: cutlass.Int32,
    n_start: cutlass.Int32,
    m: cutlass.Constexpr,
    n: cutlass.Constexpr,
    k: cutlass.Constexpr,
    bk: cutlass.Constexpr,
    n_chunks: cutlass.Constexpr,
    logical_m: cutlass.Constexpr,
) -> None:
    """Read a complete TMA scale stage before permuting its storage in place."""
    lane = cutlass.Int32(cute.arch.thread_idx()[0]) % 32
    k_chunks = bk // 128
    base_a = stage * (128 * k_chunks)
    base_b = stage * (128 * n_chunks * k_chunks)
    words_a = cute.make_rmem_tensor((k_chunks, 4), cutlass.Int32)
    words_b = cute.make_rmem_tensor((k_chunks, n_chunks, 4), cutlass.Int32)
    for chunk in cutlass.range_constexpr(k_chunks):
        word_k = k_block * k_chunks + chunk
        for segment in cutlass.range_constexpr(4):
            row = lane + segment * 32
            value = cutlass.Int32(0)
            if m_start + row < m and row < logical_m and word_k < (k + 127) // 128:
                value = raw_sa[base_a + chunk * 128 + row]
            if cutlass.const_expr(k % 128 != 0):
                if word_k == k // 128:
                    value = value & ((1 << ((k % 128) // 32 * 8)) - 1)
            words_a[chunk, segment] = value
        for n_chunk in cutlass.range_constexpr(n_chunks):
            for segment in cutlass.range_constexpr(4):
                row = lane + segment * 32
                value = cutlass.Int32(0)
                if n_start + n_chunk * 128 + row < n and word_k < (k + 127) // 128:
                    value = raw_sb[
                        base_b + chunk * (128 * n_chunks) + n_chunk * 128 + row
                    ]
                if cutlass.const_expr(k % 128 != 0):
                    if word_k == k // 128:
                        value = value & ((1 << ((k % 128) // 32 * 8)) - 1)
                words_b[chunk, n_chunk, segment] = value
    # B also permutes its K-chunk and N-chunk modes. Preload both complete
    # buffers before any stores, even when these outer modes overlap.
    cute.arch.sync_warp()
    for chunk in cutlass.range_constexpr(k_chunks):
        for segment in cutlass.range_constexpr(4):
            raw_sa[base_a + chunk * 128 + lane * 4 + segment] = words_a[chunk, segment]
        for n_chunk in cutlass.range_constexpr(n_chunks):
            for segment in cutlass.range_constexpr(4):
                raw_sb[
                    base_b
                    + n_chunk * (128 * k_chunks)
                    + chunk * 128
                    + lane * 4
                    + segment
                ] = words_b[chunk, n_chunk, segment]


@dsl_user_op
def _spin_wait(
    address: cutlass.Int32,
    phase: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Spin on ``mbarrier.test_wait.parity`` until the barrier at shared
    address ``address`` completes ``phase``.

    The pipelines' ``mbarrier_wait`` is a ``try_wait`` with a 10 ms suspend
    hint, which lowers to a ``NANOSLEEP``-backed retry loop.  The fused
    consumer's transform warps hand off every K stage twice (TMA to
    transform, transform to MMA) on a chain that is a few hundred
    nanoseconds long, and ptxas's schedule of that loop around the
    suspending wait made the whole kernel 25% slower (nvfp4_gemm W4A4
    1024x2048x1024: 8.0 us against 6.3 us with this spin in front of the
    waits; a dead store at the same point produced the same fast schedule).
    ``test_wait`` never suspends, so the wake-up is immediate and the
    schedule does not depend on compiler heuristics.  The pipeline's own
    wait follows and returns at once, keeping its acquire semantics."""
    llvm.inline_asm(
        None,
        [address.ir_value(loc=loc, ip=ip), phase.ir_value(loc=loc, ip=ip)],
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.test_wait.parity.shared::cta.b64 P1, [$0], $1;\n\t"
        "@P1 bra DONE;\n\t"
        "bra LAB_WAIT;\n\t"
        "DONE:\n\t"
        "}\n",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldmatrix_trans_b8(
    address: cutlass.Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> tuple[cutlass.Uint32, cutlass.Uint32]:
    """``ldmatrix.m16n16.x1.trans.b8`` (sm_100a): lanes 0-15 address the
    sixteen 16-byte rows of a block; lane ``L`` receives rows ``4 (L % 4)``
    to ``4 (L % 4) + 3`` of column ``L // 4`` as the bytes of the first word
    and of column ``L // 4 + 8`` as the second."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal(  # pyrefly: ignore[missing-attribute]
            [cutlass.Uint32.mlir_type, cutlass.Uint32.mlir_type]
        ),
        [address.ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m16n16.x1.trans.shared.b8 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    low = llvm.extractvalue(cutlass.Uint32.mlir_type, result, [0], loc=loc, ip=ip)
    high = llvm.extractvalue(cutlass.Uint32.mlir_type, result, [1], loc=loc, ip=ip)
    return cutlass.Uint32(low), cutlass.Uint32(high)


class _LdsmUnit(NamedTuple):
    """One lane's loads of a sixteen-row-by-quad unit (``_ldsm_loads``)."""

    row0: cutlass.Int32
    word0: cutlass.Int32
    word1: cutlass.Int32
    # The scale words as stored and with the padding groups masked.
    stored0: cutlass.Uint32
    stored1: cutlass.Uint32
    scales0: cutlass.Uint32
    scales1: cutlass.Uint32
    low0: cutlass.Uint32
    high0: cutlass.Uint32
    low1: cutlass.Uint32
    high1: cutlass.Uint32


class _TransformSide(NamedTuple):
    """One operand of the fused consumer as the transform warps see it."""

    transpose: bool
    rows: int
    bk: int
    half: cutlass.Int32
    sf_words: cute.Tensor
    sf_pairs: cute.Tensor
    sf_stage_words: int
    words64: cute.Tensor
    words32: cute.Tensor
    stage_bytes: int
    raw_base: cutlass.Int32
    raw_stage_bytes: int


def _transpose_units(rows: int, bk: int) -> int:
    """Units of ``_ldsm_loads``: sixteen rows by one scale quad (32 k-bytes)."""
    return (rows // 16) * (bk // 64)


def _ldsm_loads(
    ttid: cutlass.Int32,
    threads: int,
    rows: int,
    bk: int,
    stage: cutlass.Int32,
    raw_base: cutlass.Int32,
    raw_stage_bytes: int,
    raw_mask: int,
    sf_words: cute.Tensor,
    sf_stage_words: int,
    sf_half: cutlass.Int32,
    tail: tuple[cutlass.Int32 | int, int, int],
) -> list[_LdsmUnit]:
    """Loads of one raw ``[k-byte][row]`` stage (row pitch ``rows`` bytes
    under the TMA swizzle of that width): per unit, the scale words of the
    lane's two rows and two transposed 16x16-byte ldmatrix blocks, which
    give lane ``L`` k-bytes ``16 c + 4 (L % 4) ..`` of rows ``L // 4`` and
    ``L // 4 + 8`` of the unit as 32-bit words.  A warp owns whole units
    (``_transpose_units`` is a multiple of the warps), and all of a stage's
    loads are issued before its first store (``_ldsm_stores``): the
    shared-memory accesses alias for the compiler, so a store would
    serialize the following loads behind the earlier loads' latency.
    ``tail`` is ``(k step, last k step, valid groups of the last quad)``; a
    nonzero last entry masks the padding groups' scale bytes
    (``_mask_tail_scales``)."""
    warp = ttid // 32
    lane = ttid % 32
    warps = threads // 32
    quads = bk // 64
    units = _transpose_units(rows, bk)
    assert units % warps == 0
    ki, last_step, keep = tail
    loads: list[_LdsmUnit] = []
    for item in range(units // warps):
        unit = warp + warps * item
        block = unit // quads
        quad = unit % quads
        row0 = block * 16 + lane // 4
        sf_row0 = sf_half + row0
        sf_row1 = sf_row0 + 8
        # Word w of a 512-byte scale block holds groups 4q .. 4q+3 of
        # row (w // 4) + 32 (w % 4) of a 128-row chunk.
        word0 = stage * sf_stage_words + (
            quad * 128 + (sf_row0 % 32) * 4 + sf_row0 // 32
        )
        word1 = stage * sf_stage_words + (
            quad * 128 + (sf_row1 % 32) * 4 + sf_row1 // 32
        )
        stored0 = cutlass.Uint32(sf_words[word0])
        stored1 = cutlass.Uint32(sf_words[word1])
        scales0 = stored0
        scales1 = stored1
        if keep:
            scales0 = _mask_tail_scales(scales0, quad, ki, last_step, quads - 1, keep)
            scales1 = _mask_tail_scales(scales1, quad, ki, last_step, quads - 1, keep)
        address = (
            raw_base
            + stage * raw_stage_bytes
            + (quad * 32 + lane % 16) * rows
            + block * 16
        )
        address0 = address ^ (((address >> 7) & raw_mask) << 4)
        address = address + 16 * rows
        address1 = address ^ (((address >> 7) & raw_mask) << 4)
        low0, high0 = _ldmatrix_trans_b8(address0)
        low1, high1 = _ldmatrix_trans_b8(address1)
        loads.append(
            _LdsmUnit(
                row0,
                word0,
                word1,
                stored0,
                stored1,
                scales0,
                scales1,
                low0,
                high0,
                low1,
                high1,
            )
        )
    return loads


def _ldsm_stores(
    loads: list[_LdsmUnit],
    ttid: cutlass.Int32,
    threads: int,
    bk: int,
    stage: cutlass.Int32,
    sf_words: cute.Tensor,
    words32: cute.Tensor,
    stage_bytes: int,
    row_bytes: int,
    chunk_mask: int,
) -> None:
    """Stores of ``_ldsm_loads``: each 32-bit word goes to its swizzled
    K-major slot with the sign of its group folded in, and a scale word
    whose stored bytes differ from the unsigned masked ones (signs set, or
    padding groups) is written back by the first of the four lanes of its
    row (the words belong to this warp alone)."""
    warp = ttid // 32
    lane = ttid % 32
    warps = threads // 32
    quads = bk // 64
    sign_mask = cutlass.Uint32(0x88888888)
    sub = (lane % 4) // 2
    for item, unit in enumerate(loads):
        quad = (warp + warps * item) % quads
        words = ((unit.low0, unit.high0), (unit.low1, unit.high1))
        for chunk in range(2):
            low, high = words[chunk]
            shift = 8 * (sub + 2 * chunk) + 7
            low = low ^ (((unit.scales0 >> shift) & cutlass.Uint32(1)) * sign_mask)
            high = high ^ (((unit.scales1 >> shift) & cutlass.Uint32(1)) * sign_mask)
            kb = quad * 32 + chunk * 16 + 4 * (lane % 4)
            offset0 = unit.row0 * row_bytes + kb
            offset0 = offset0 ^ (((offset0 >> 7) & chunk_mask) << 4)
            offset1 = (unit.row0 + 8) * row_bytes + kb
            offset1 = offset1 ^ (((offset1 >> 7) & chunk_mask) << 4)
            words32[(stage * stage_bytes + offset0) // 4] = low
            words32[(stage * stage_bytes + offset1) // 4] = high
        _clear_scale_signs(lane, unit.word0, unit.stored0, unit.scales0, sf_words)
        _clear_scale_signs(lane, unit.word1, unit.stored1, unit.scales1, sf_words)


@cute.jit
def _mask_tail_scales(
    value: cutlass.Uint32,
    quad: cutlass.Int32,
    ki: cutlass.Int32 | int,
    last_step: int,
    last_quad: int,
    keep: int,
) -> cutlass.Uint32:
    """Zero the scale bytes of the groups past K in the last quad of the last
    K step (``keep`` valid groups there): the sources' padding bytes are
    arbitrary, and a NaN scale would poison its row even against the
    zero-filled padding data."""
    if ki == last_step and quad == last_quad:
        value = cutlass.Uint32(value & cutlass.Uint32((1 << (8 * keep)) - 1))
    return value


@cute.jit
def _mask_tail_scale_pair(
    pair: cutlass.Uint64,
    quad: cutlass.Int32,
    ki: cutlass.Int32 | int,
    last_step: int,
    last_quad: int,
    keep: int,
) -> cutlass.Uint64:
    """``_mask_tail_scales`` for a pair of words of one quad."""
    if ki == last_step and quad == last_quad:
        mask = (1 << (8 * keep)) - 1
        pair = cutlass.Uint64(pair & cutlass.Uint64(mask | (mask << 32)))
    return pair


@cute.jit
def _clear_scale_signs(
    lane: cutlass.Int32,
    word: cutlass.Int32,
    stored: cutlass.Uint32,
    masked: cutlass.Uint32,
    sf_words: cute.Tensor,
) -> None:
    """Write scale word ``word`` back as the masked value without its sign
    bits, from the first of the four lanes that share it, when that differs
    from the stored word (signs set, or padding bytes masked): the MMA reads
    the scales from shared memory, not from the lanes' registers."""
    cleaned = cutlass.Uint32(masked & cutlass.Uint32(0x7F7F7F7F))
    if lane % 4 == 0:
        if stored != cleaned:
            sf_words[word] = cleaned


@cute.jit
def _direct_scale_load(
    index: cutlass.Int32,
    guarded: bool,
    stage: cutlass.Int32,
    sf_pairs: cute.Tensor,
    sf_stage_words: int,
    words_per_chunk: int,
    tail: tuple[cutlass.Int32 | int, int, int],
) -> tuple[cutlass.Uint64, cutlass.Uint64]:
    """Scale words ``2 index`` and ``2 index + 1`` of a direct side's stage as
    one 64-bit value (0 past the end), as stored and with the padding groups
    masked; ``tail`` as in ``_ldsm_loads`` (both words of a pair belong to
    one quad)."""
    ki, last_step, keep = tail
    stored = cutlass.Uint64(0)
    masked = cutlass.Uint64(0)
    if cutlass.const_expr(not guarded) or index < sf_stage_words // 2:
        stored = cutlass.Uint64(sf_pairs[stage * (sf_stage_words // 2) + index])
        masked = stored
        if cutlass.const_expr(keep != 0):
            pair_word = 2 * index
            if cutlass.const_expr(sf_stage_words > words_per_chunk):
                # The K quads repeat in each 128-row chunk of a wide side.
                pair_word = pair_word % words_per_chunk
            masked = _mask_tail_scale_pair(
                stored,
                pair_word // 128,
                ki,
                last_step,
                words_per_chunk // 128 - 1,
                keep,
            )
    return stored, masked


@cute.jit
def _direct_scale_fold(
    stored: cutlass.Uint64,
    pair: cutlass.Uint64,
    index: cutlass.Int32,
    stage: cutlass.Int32,
    sf_pairs: cute.Tensor,
    sf_stage_words: int,
    words: cute.Tensor,
    stage_bytes: int,
    row_bytes: int,
    chunk_mask: int,
    half: cutlass.Int32,
    rows: int,
) -> None:
    """Write a direct side's scale word pair back as the masked value without
    its sign bits when that differs from the stored pair, and fold the signs
    into the side's K-major qwords. A sub-128-row tile starts at ``half``
    within its scale chunk; a wider tile spans successive 128-row chunks.
    Each 512-byte block holds four groups for every row in one chunk."""
    cleaned = cutlass.Uint64(pair & cutlass.Uint64(0x7F7F7F7F7F7F7F7F))
    if stored != cleaned:
        sf_pairs[stage * (sf_stage_words // 2) + index] = cleaned
    signs = cutlass.Uint64(pair & cutlass.Uint64(0x8080808080808080))
    if signs != 0:
        for w in cutlass.range_constexpr(2):
            word = 2 * index + w
            quad = word // 128
            position = word % 128
            col = (position // 4) + 32 * (position % 4) - half
            if cutlass.const_expr(sf_stage_words > 128 * (row_bytes // 32)):
                # All K quads of the first 128-row scale page precede the
                # second. A paired CTA may hold both pages but only one
                # page of B payload. Apply the CTA offset to the full row.
                quads_per_chunk = row_bytes // 32
                col += (quad // quads_per_chunk) * 128
                quad = quad % quads_per_chunk
            if col >= 0 and col < rows:
                for sub in cutlass.range_constexpr(4):
                    if (signs >> (32 * w + 8 * sub + 7)) & cutlass.Uint64(1):
                        g = quad * 4 + sub
                        offset = col * row_bytes + g * 8
                        offset = offset ^ (((offset >> 7) & chunk_mask) << 4)
                        slot = (stage * stage_bytes + offset) // 8
                        words[slot] = cutlass.Uint64(words[slot]) ^ cutlass.Uint64(
                            0x8888888888888888
                        )


def _transform_stage(
    ttid: cutlass.Int32,
    threads: int,
    raw_pipe: pipeline.PipelineTmaAsync,
    ab_pipe: pipeline.PipelineAsyncUmma,
    raw_state: pipeline.PipelineState,
    ab_state: pipeline.PipelineState,
    sides: tuple[_TransformSide, ...],
    tail: tuple[cutlass.Int32 | int, int, int],
) -> tuple[pipeline.PipelineState, pipeline.PipelineState]:
    """Transform one stage: wait for its raw data and K-major buffer, issue
    every load, then the stores, then commit it.  ``tail`` is ``(k step,
    last k step, valid groups of the last quad)`` for the padding-scale mask.
    Returns the advanced states: the caller's loop carries them only through
    an assignment.  Both waits are preceded by a non-suspending spin
    (``_spin_wait``)."""
    raw_full = cast("Any", raw_pipe.sync_object_full).get_barrier(raw_state.index)
    _spin_wait(cutlass.Int32(raw_full.toint()), cutlass.Int32(raw_state.phase))
    raw_pipe.consumer_wait(raw_state)
    ab_empty = cast("Any", ab_pipe.sync_object_empty).get_barrier(ab_state.index)
    _spin_wait(cutlass.Int32(ab_empty.toint()), cutlass.Int32(ab_state.phase))
    ab_pipe.producer_acquire(ab_state)
    stage = raw_state.index
    transposed: list[list[_LdsmUnit]] = []
    direct: list[list[tuple[cutlass.Uint64, cutlass.Uint64]]] = []
    for side in sides:
        if side.transpose:
            transposed.append(
                _ldsm_loads(
                    ttid,
                    threads,
                    side.rows,
                    side.bk,
                    stage,
                    side.raw_base,
                    side.raw_stage_bytes,
                    side.rows // 16 - 1,
                    side.sf_words,
                    side.sf_stage_words,
                    side.half,
                    tail,
                )
            )
            direct.append([])
        else:
            pairs = side.sf_stage_words // 2
            direct.append(
                [
                    _direct_scale_load(
                        ttid + threads * item,
                        pairs % threads != 0,
                        stage,
                        side.sf_pairs,
                        side.sf_stage_words,
                        128 * (side.bk // 64),
                        tail,
                    )
                    for item in range((pairs + threads - 1) // threads)
                ]
            )
            transposed.append([])
    for index, side in enumerate(sides):
        row_bytes = side.bk // 2
        chunk_mask = row_bytes // 16 - 1
        if side.transpose:
            _ldsm_stores(
                transposed[index],
                ttid,
                threads,
                side.bk,
                stage,
                side.sf_words,
                side.words32,
                side.stage_bytes,
                row_bytes,
                chunk_mask,
            )
        else:
            for item, (stored, pair) in enumerate(direct[index]):
                _direct_scale_fold(
                    stored,
                    pair,
                    ttid + threads * item,
                    stage,
                    side.sf_pairs,
                    side.sf_stage_words,
                    side.words64,
                    side.stage_bytes,
                    row_bytes,
                    chunk_mask,
                    side.half,
                    side.rows,
                )
    cute.arch.fence_view_async_shared()
    ab_pipe.producer_commit(ab_state)
    raw_pipe.consumer_release(raw_state)
    raw_state.advance()
    ab_state.advance()
    return raw_state, ab_state


@cute.jit
def _fold_changed_pairs(
    changed: cutlass.Uint64,
    stage: cutlass.Int32,
    pairs: tuple,
    cluster: bool = False,
) -> None:
    """Fold a warp's scale pairs of a stage (``_direct_scale_fold``) when any
    of its lanes holds one that ``changed``: the lanes vote, so a warp whose
    pairs need nothing takes one branch, and one that folds is whole again
    (``sync_warp``) before ``_commit_direct_stage`` signals for all of it.
    ``pairs`` is this thread's ``(side, pair index, stored, masked)``.
    On a CTA pair (``cluster=True``), ``_commit_direct_stage`` follows the
    warp sync with a cluster-scope release fence covering both proxies, so
    this branch omits the redundant CTA-only async-proxy fence."""
    if cute.arch.vote_any_sync(changed != cutlass.Uint64(0)):
        for i in cutlass.range_constexpr(len(pairs)):
            side, index, stored, masked = pairs[i]
            _direct_scale_fold(
                stored,
                masked,
                index,
                stage,
                side.sf_pairs,
                side.sf_stage_words,
                side.words64,
                side.stage_bytes,
                side.bk // 2,
                side.bk // 32 - 1,
                side.half,
                side.rows,
            )
        if cutlass.const_expr(not cluster):
            # The MMA reads these stores through the async proxy.
            cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()


@cute.jit
def _commit_direct_stage(
    ttid: cutlass.Int32,
    ab_pipe: pipeline.PipelineAsyncUmma,
    ab_state: pipeline.PipelineState,
) -> None:
    """``ab_pipe.producer_commit`` of a whole warp from its first lane: one
    arrival that counts for the 32, where each lane's own arrival is an
    atomic update of the leader's barrier (512 a stage for a pair).

    On a CTA pair (``ab_pipe.producer_mask is not None``), the leader's 2-CTA
    MMA reads both CTAs' shared memory: the arriving lane releases this CTA's
    shared memory at cluster scope (covering both the local TMA stage acquired
    through ``raw_pipe`` and any folded stores synchronized by
    ``_fold_changed_pairs``'s ``sync_warp``) and makes a relaxed cluster
    arrival of count 32 (``device.sync``, "cluster-scope handoff of shared
    memory")."""
    if ttid % 32 == 0:
        full = cast("Any", ab_pipe.sync_object_full)
        if cutlass.const_expr(ab_pipe.producer_mask is not None):
            fence_release_shared_cluster()
            mbar_arrive_relaxed_cluster(
                full.get_barrier(ab_state.index), ab_pipe.producer_mask, 32
            )
        else:
            cute.arch.mbarrier_arrive(
                full.get_barrier(ab_state.index), ab_pipe.producer_mask, 32
            )


def _fold_direct_stage(
    ttid: cutlass.Int32,
    threads: int,
    raw_pipe: pipeline.PipelineTmaAsync,
    ab_pipe: pipeline.PipelineAsyncUmma,
    raw_state: pipeline.PipelineState,
    ab_state: pipeline.PipelineState,
    sides: tuple[_TransformSide, ...],
    tail: tuple[cutlass.Int32 | int, int, int],
) -> tuple[pipeline.PipelineState, pipeline.PipelineState]:
    """``_transform_stage`` of two direct sides, which leave nothing to
    transpose: a thread looks at its scale pairs, and writes only where one
    carries a sign or a padding group to mask.

    Real scales carry neither, and every K stage passes through these warps
    between its TMA and its MMA, so the stage they add nothing to is kept to
    its loads, one vote and the two handoffs (the stage arrives no faster
    than the MMA takes it once two accumulators hide the epilogue: what
    these warps do then is added to every stage of the contraction):

    - no wait for the K-major stage: TMA loaded this stage in place only
      after the MMA released it (the producer's ``ab_pipe.producer_acquire``
      of the same stage and phase), so it is free once the raw stage is full;
    - one comparison for all pairs of a warp, and on one CTA no fence unless
      the warp stored (``_fold_changed_pairs``): the MMA reads what TMA wrote;
    - one arrival per warp (``_commit_direct_stage``), with a cluster-scope
      release and relaxed cluster arrival on a CTA pair.
    """
    assert not any(side.transpose for side in sides) and threads % 32 == 0
    raw_full = cast("Any", raw_pipe.sync_object_full).get_barrier(raw_state.index)
    _spin_wait(cutlass.Int32(raw_full.toint()), cutlass.Int32(raw_state.phase))
    raw_pipe.consumer_wait(raw_state)
    stage = raw_state.index
    pairs = []
    changed = cutlass.Uint64(0)
    for side in sides:
        count = side.sf_stage_words // 2
        for item in range((count + threads - 1) // threads):
            index = ttid + threads * item
            stored, masked = _direct_scale_load(
                index,
                count % threads != 0,
                stage,
                side.sf_pairs,
                side.sf_stage_words,
                128 * (side.bk // 64),
                tail,
            )
            # ``_direct_scale_fold`` writes a pair back exactly when this
            # differs from zero, and folds only signs it then finds.
            changed = changed | (stored ^ (masked & cutlass.Uint64(0x7F7F7F7F7F7F7F7F)))
            pairs.append((side, index, stored, masked))
    _fold_changed_pairs(changed, stage, tuple(pairs), ab_pipe.producer_mask is not None)
    _commit_direct_stage(ttid, ab_pipe, ab_state)
    raw_pipe.consumer_release(raw_state)
    raw_state.advance()
    ab_state.advance()
    return raw_state, ab_state


def flat_store_inside(
    address: cutlass.Int64, count: int, elements: int | cutlass.Int64
) -> cutlass.Boolean:
    """Whether the ``count`` elements from ``address`` lie in a flat
    destination of ``elements``. The origin of a row stored behind a device
    offset (``block_scaled_row_base``) is a value of the launch: a row it puts
    before or past the destination is not stored. Past the end the generic
    lowering stores nothing either; before the start it checks nothing
    (KNOWN_GAPS.md, index-tensor-out-of-bounds), and this check is the
    stricter one. The address is any 64-bit value, so the end is compared
    without adding to it: ``address + count`` wraps just below 2**63."""
    return (address >= 0) & (address <= elements - count)


def _raw_tile_layout(bk: int, rows: int) -> cute.ComposedLayout:
    """``[bk/2][rows]`` bytes with ``rows`` contiguous, swizzled like a TMA
    box of that width (SW64 for 64-byte rows, SW128 for 128)."""
    bits = {64: 2, 128: 3}.get(rows, 3)
    return cute.make_composed_layout(
        cute.make_swizzle(bits, 4, 3),
        0,
        cute.make_layout((bk // 2, rows), stride=(rows, 1)),
    )


class Sm100BlockScaledGemm:
    """One native tile family with independently tunable K and stage depth."""

    def __init__(
        self,
        m: int,
        n: int,
        k: int,
        bn: int,
        bk: int,
        stages: int,
        cluster_m: int,
        persistent: bool,
        num_sm: int,
        round_dtypes: tuple[type[cutlass.Numeric], ...] = (),
        *,
        operand_format: str = "nvfp4",
        fused_scales: bool = False,
        sf_tma: bool = False,
        sf_inplace: bool = False,
        accumulator_stages: int = 1,
        prefetch_output_registers: bool = False,
        tma_output: bool = False,
        compact_m: bool = False,
        logical_m_per_cta: int = 128,
        lhs_scale_row_stride: int = 1,
        lhs_scale_column_stride: int = 0,
        rhs_scale_row_stride: int = 1,
        rhs_scale_column_stride: int = 0,
        pdl: bool = False,
        fused: dict[str, tuple[str, int]] | None = None,
        epilogue_n: int = 64,
        gated_columns: int = 0,
        gated_clamp: tuple[float, float] | None = None,
        gated_clamp_propagates_nan: bool = False,
        row_prefix_indices: tuple[int, int | None] | None = None,
        block_scaled_batch_size: int | None = None,
        row_prefix_comparison_int32: bool = False,
        scale_fold_threads: int = 256,
        reuse_row_scale: bool = False,
        row_scale_per_tile: bool = False,
        gated_lane_pairs: bool = False,
        retain_rhs: bool | int = False,
        stream_rhs: bool = False,
        warp_route: bool = False,
        idle_exit: bool = False,
        epilogue_teams: int = 1,
        rhs_k_leading: bool = False,
        k_prefix_block: int = 0,
        k_prefix_comparison_int32: bool = False,
        balanced_workers: bool = False,
        row_base: tuple[int, int] | None = None,
        pooled: bool = False,
        mixed_rows: bool = False,
        window_program: tuple | None = None,
        window_table_count: int = 0,
        companion: tuple[int, Any] | None = None,
        rows_first: bool = False,
        l2_group_m: int = 1,
        dual_b: bool = False,
        epilogue_fn: Callable[..., object] | None = None,
    ) -> None:
        assert operand_format in ("nvfp4", "mxfp4", "mxfp8")
        assert not dual_b or (
            block_scaled_batch_size is None
            and not fused_scales
            and fused is not None
            and bn in (64, 128)
            and epilogue_fn is not None
            and not gated_columns
            and epilogue_teams == 1
            and window_program is None
        )
        assert epilogue_fn is None or (
            block_scaled_batch_size is None
            and not gated_columns
            and window_program is None
            and epilogue_teams == 1
        )
        self.dual_b = dual_b
        self.epilogue_fn = epilogue_fn
        # The batched direct consumer in its MXFP8 form: dense E4M3 rows and
        # native E8M0 scale atoms, read by TMA as they are (``direct_entry``).
        # It shares the batch axis, the live-row bound and every epilogue
        # form with the NVFP4 consumer and has no transform warps.
        self.direct_mxfp8 = (
            operand_format == "mxfp8" and block_scaled_batch_size is not None
        )
        # Direct zero-transform TMA consumer: no workspace kernel and no
        # sign-folding transform warps. Covers batched MXFP8 plus 2-D whole-K
        # ``hl.dot_scaled`` (MXFP8, MXFP4, and unsigned-UE4M3 NVFP4).
        self.direct_unfolded = self.direct_mxfp8 or (
            fused is not None
            and not fused_scales
            and block_scaled_batch_size is None
            and (
                operand_format == "mxfp4"
                or (operand_format in ("nvfp4", "mxfp8") and scale_fold_threads == 0)
            )
        )
        # NVFP4 / direct-unfolded epilogue chunk width (``cute_scaled_epilogue_n``);
        # the single-matrix MXFP8 epilogue modes choose their own below.
        assert epilogue_n in (16, 32, 64) and (
            epilogue_n == 64
            or operand_format in ("nvfp4", "mxfp4")
            or self.direct_unfolded
        )
        self.operand_format = operand_format
        self.fused_scales = fused_scales
        # The single-matrix MXFP8 consumer (its scale warp, its output modes)
        # knows neither a row prefix nor a leading batch axis (grid.y).
        row_bytes = k if operand_format == "mxfp8" else k // 2
        assert operand_format == "nvfp4" or (
            block_scaled_batch_size is None and row_prefix_indices is None
            if not self.direct_unfolded
            else fused == dict.fromkeys(("lhs", "rhs"), ("direct", row_bytes))
            and (
                row_prefix_indices == (1, 0)
                if self.direct_mxfp8
                else row_prefix_indices is None
            )
            and (
                scale_fold_threads == 256
                if self.direct_mxfp8
                else scale_fold_threads == 0
            )
            and logical_m_per_cta == 128
            and not (fused_scales or sf_tma or compact_m)
            and (not tma_output if self.direct_mxfp8 else True)
            and not prefetch_output_registers
        )
        # Batched MXFP8 whose right operand's planes are ``[K, N]`` matrices
        # (a weight contracted along its rows): N is the contiguous mode of
        # its tensor map, shared stages and MMA descriptor.
        assert type(rhs_k_leading) is bool and (not rhs_k_leading or self.direct_mxfp8)
        self.rhs_k_leading = rhs_k_leading
        # Batched MXFP8 whose batches contract a device-bounded prefix of
        # whole K blocks (``block_scaled_k_prefix``): every CTA of a tile
        # counts the K tiles of its batch, and no K tile is partly masked.
        assert type(k_prefix_block) is int and (
            k_prefix_block == 0
            or (self.direct_mxfp8 and k_prefix_block > 0 and k_prefix_block % bk == 0)
        )
        self.k_prefix_block = k_prefix_block
        self.k_prefix_comparison_int32 = k_prefix_comparison_int32
        # Batched MXFP8 whose ``num_sm`` workers are one grid row: each CTA
        # counts the work of every batch from the device bounds and runs its
        # share of one batch's tiles (``_balanced_worker``).
        assert type(balanced_workers) is bool and (
            not balanced_workers
            or (
                self.direct_mxfp8
                and cluster_m == 1
                and persistent is True
                # The scan below is traced a step a batch, twice.
                and block_scaled_batch_size is not None
                and block_scaled_batch_size <= BALANCED_MAX_BATCHES
            )
        )
        self.balanced_workers = balanced_workers
        # Batched MXFP8 whose plain store puts every batch's live rows, one
        # batch behind the other, from a device offset of a flat destination
        # (``block_scaled_row_base``): the entry of the offset's tensor and
        # the shift that turns it into elements.
        assert row_base is None or (
            self.direct_mxfp8
            and not gated_columns
            and type(row_base[0]) is int
            and row_base[0] >= 0
            and type(row_base[1]) is int
            and 0 <= row_base[1] < 32
        )
        self.row_base = row_base
        self.block_scaled_batch_size = block_scaled_batch_size
        # ``cute_scaled_persistent="pooled"``: the grid is one row of workers
        # for the whole batch. A worker finds each of its tiles' product on
        # the device (``_pooled_tile``), so no product's share is fixed here.
        assert type(pooled) is bool and (
            not pooled
            or block_scaled_batch_size is not None
            and row_prefix_indices is not None
            and persistent
        )
        self.pooled = pooled
        # ``cute_scaled_mixed_rows``: the pool walks a product's row tiles
        # alternately from the first and the second half of its live rows
        # (``_mixed_row_tile``).
        assert type(mixed_rows) is bool and (not mixed_rows or pooled)
        self.mixed_rows = mixed_rows
        # The pool finds a tile's product as it reaches the tile; these
        # forms read their batch's bound once a CTA.
        assert not pooled or not (
            balanced_workers or k_prefix_block or row_base is not None
        )
        self.grid_batches = (
            1 if pooled or balanced_workers else block_scaled_batch_size or 1
        )
        # ``cute_scaled_rows_first``: the tiles of a batch are counted a
        # column tile's live row tiles first (``_tile_position``). The pool
        # finds a tile's batch from an index that counts the columns first.
        assert type(rows_first) is bool and (
            not rows_first
            or operand_format == "mxfp8"
            and block_scaled_batch_size is not None
            and not pooled
            and not fused_scales
        )
        self.rows_first = rows_first
        assert type(l2_group_m) is int and l2_group_m in (1, 4, 8, 16)
        assert l2_group_m == 1 or (not rows_first and block_scaled_batch_size is None)
        self.l2_group_m = l2_group_m
        assert gated_columns in (0, 1, 2, 4, 8, 16)
        assert not gated_columns or (
            block_scaled_batch_size is not None
            and not tma_output
            and n % (2 * gated_columns) == 0
            and round_dtypes == (cutlass.BFloat16,)
        )
        self.gated_columns = gated_columns
        self.gated_clamp = gated_clamp
        self.gated_clamp_propagates_nan = gated_clamp_propagates_nan
        # A gate quantized again in windows (``block_scaled_window_program``):
        # the lane that owns a row of an epilogue chunk holds a whole window
        # of gated values, half the chunk's columns, and stores its bytes and
        # its code itself.
        assert window_program is None or (
            valid_window_program(window_program, window_table_count)
            and gated_columns != 0
            and not gated_lane_pairs
            and epilogue_n == 2 * window_program[0]
            and bn % epilogue_n == 0
            and n % epilogue_n == 0
            and logical_m_per_cta == 128
        )
        self.window_program = window_program
        self.window_table_count = window_table_count
        assert type(reuse_row_scale) is bool and (
            not reuse_row_scale or block_scaled_batch_size is not None
        )
        self.warp_route = warp_route
        self.reuse_row_scale = reuse_row_scale
        # ``cute_scaled_reuse_row_scale='tile'``: the lane that owns a row
        # loads what the tile's chunks share before the accumulator arrives.
        assert type(row_scale_per_tile) is bool and (
            not row_scale_per_tile or reuse_row_scale or warp_route
        )
        self.row_scale_per_tile = row_scale_per_tile
        # A lane that owns a row of an epilogue chunk (32 or 64 columns)
        # holds whole gate/up pairs of every group: twice the group divides
        # the chunk.
        assert type(gated_lane_pairs) is bool and (
            not gated_lane_pairs or gated_columns != 0
        )
        self.gated_lane_pairs = gated_lane_pairs
        assert not retain_rhs or block_scaled_batch_size is not None
        self.retain_rhs = bool(retain_rhs)
        self.rhs_batch_limit = retain_rhs if type(retain_rhs) is int else 0
        assert not self.rhs_batch_limit or (row_prefix_indices == (1, 0) and not pooled)
        # The other policy of the same loads: one or neither.
        assert type(stream_rhs) is bool and (
            not stream_rhs or block_scaled_batch_size is not None and not retain_rhs
        )
        self.stream_rhs = stream_rhs
        # Only the batched worklist strides whole grids from its block index,
        # so a first tile past the live prefix leaves the worker without tiles.
        assert type(idle_exit) is bool and (
            not idle_exit
            or block_scaled_batch_size is not None
            and row_prefix_indices is not None
        )
        self.idle_exit = idle_exit
        self.row_prefix_indices = row_prefix_indices
        self.row_prefix_comparison_int32 = row_prefix_comparison_int32
        self.sf_tma = sf_tma
        self.sf_inplace = sf_inplace
        assert not sf_tma or fused_scales
        assert not sf_inplace or (sf_tma and fused_scales)
        assert type(accumulator_stages) is int and accumulator_stages in (1, 2)
        assert type(prefetch_output_registers) is bool
        assert type(tma_output) is bool
        self.accumulator_stages = accumulator_stages
        self.prefetch_output_registers = prefetch_output_registers
        self.tma_output = tma_output
        self.output_stages = (
            tma_output_stage_count(
                bn,
                epilogue_n,
                direct_unfolded=self.direct_unfolded,
                operand_format=operand_format,
                dual_b=dual_b,
            )
            if tma_output
            else 1
        )
        self.compact_m = compact_m and logical_m_per_cta < 128 and m > 1
        self.logical_m_per_cta = logical_m_per_cta
        assert logical_m_per_cta in (32, 64, 128)
        assert fused_scales or logical_m_per_cta == 128
        self.lhs_scale_row_stride = lhs_scale_row_stride
        self.lhs_scale_column_stride = lhs_scale_column_stride
        self.rhs_scale_row_stride = rhs_scale_row_stride
        self.rhs_scale_column_stride = rhs_scale_column_stride
        # Fused preparation: no workspace kernel.  Each packed side is read
        # from its source tensor by TMA, a K-contiguous side ("direct",
        # (mode, row stride in bytes)) straight into its K-major stage and a
        # row-contiguous side ("transpose", (mode, k-byte stride in bytes))
        # into a raw [k-byte][row] staging tile that the transform warps
        # transpose into K-major words by ldmatrix.  The scales are read from their
        # swizzled source layout; the transform warps clear the sign bits
        # and fold them into the data, as the preparation kernel does.
        self.fused = (
            fused is not None and operand_format == "nvfp4" and not self.direct_unfolded
        )
        self.in_place_operands = self.fused or self.direct_unfolded
        self.lhs_mode, self.lhs_stride = fused["lhs"] if fused else ("direct", 0)
        self.rhs_mode, self.rhs_stride = fused["rhs"] if fused else ("direct", 0)
        # Both paired variants use the same two-CTA shape and direct TMA
        # operands. Only sign folding needs local TMA completion before
        # the transform warps release the cluster's UMMA input ring.
        self.paired_batch = fused is not None and cluster_m == 2
        self.paired_direct = self.fused and self.paired_batch
        assert not self.fused or operand_format == "nvfp4"
        assert not self.paired_batch or (
            (
                (
                    block_scaled_batch_size is not None
                    and 1 < block_scaled_batch_size <= 65535
                    and row_prefix_indices == (1, 0)
                    and not (pdl or tma_output)
                )
                or (block_scaled_batch_size is None and row_prefix_indices is None)
            )
            and paired_direct_tiles(m, n, k, bn, bk)
            and self.lhs_mode == self.rhs_mode == "direct"
            and self.lhs_stride == self.rhs_stride == row_bytes
            and persistent
            and (
                scale_fold_threads == 256
                if self.fused
                else scale_fold_threads in (0, 256)
            )
            and not fused_scales
        )
        assert not (self.fused and fused_scales)
        # Transform warps of the fused consumer (warps 6 and up).
        if type(scale_fold_threads) is not int or scale_fold_threads not in (
            0,
            64,
            128,
            256,
        ):
            raise ValueError("expected 0, 64, 128 or 256 scale transform threads")
        if scale_fold_threads == 0 and not self.direct_unfolded:
            raise ValueError(
                "zero scale transform threads requires direct unfolded mode"
            )
        if scale_fold_threads not in (0, 256) and not (
            self.fused and self.lhs_mode == self.rhs_mode == "direct"
        ):
            raise ValueError(
                "the reduced scale team requires ordinary direct NVFP4 operands"
            )
        self.transform_threads = scale_fold_threads if self.fused else 0
        # Warps 0-5 are the fixed roles; MXFP8 fused scales add their
        # scale warp (warp 6), the fused NVFP4 consumer its transform warps.
        self.threads = (224 if fused_scales else 192) + self.transform_threads
        # Epilogue teams: every team past the first is four more warps behind
        # the transform team that drain the accumulator's column chunks
        # ``team, team + teams, ...`` beside warps 0-3. Only the batched
        # direct consumer staggers chunks this way, with direct stores; each
        # CTA of a pair drains its own rows with its own teams.
        assert epilogue_teams in (1, 2, 3, 4) and (
            epilogue_teams == 1
            or (
                block_scaled_batch_size is not None
                and fused is not None
                and self.lhs_mode == self.rhs_mode == "direct"
                and not tma_output
                and not prefetch_output_registers
            )
        )
        self.epilogue_teams = epilogue_teams
        self.threads += 128 * (epilogue_teams - 1)
        # ``cross_loop_pipeline="companion"``: the launch runs another loop of
        # the kernel, a row mover that writes this consumer's row operand, on
        # companion warps behind every other team (``companion_device.py``).
        # ``companion`` is their count and the protocol's device functions:
        # ``arrive(state)`` counts the CTA, ``role(state, *producer_args)`` is
        # what a companion warp runs, and ``wait(state, first, end)`` holds
        # the TMA warp until rows ``[first, end)`` of the operand, counted
        # over the whole batch, are written. Every CTA of the grid arrives
        # and runs the role, with or without a tile of its own: the protocol
        # counts both per launch. One or two warps fit the half-used
        # 128-thread group the register file is handed out by, so the
        # consumer's own threads keep their registers.
        self.consumer_threads = self.threads
        self.companion: Any = None
        if companion is not None:
            warps, self.companion = companion
            assert warps in (1, 2)
            assert self.direct_mxfp8 and row_prefix_indices is not None and not pdl
            self.threads += 32 * warps
        # The batched form reads metadata in every warp at entry. The 2-D
        # form can wait per role, overlapping the prologue with preparation.
        # This launch owns the release after TMEM allocation. Generic
        # cute_pdl_release and cute_pdl_spread do not change the schedule.
        self.pdl = pdl
        self.batched_pdl = pdl and block_scaled_batch_size is not None
        assert not self.batched_pdl or (
            self.in_place_operands
            and self.lhs_mode == self.rhs_mode == "direct"
            and row_prefix_indices == (1, 0)
            and cluster_m == 1
            and persistent
        )
        self.operand_dtype = (
            cutlass.Float4E2M1FN
            if operand_format in ("nvfp4", "mxfp4")
            else cutlass.Float8E4M3FN
        )
        self.scale_dtype = (
            cutlass.Float8E4M3FN if operand_format == "nvfp4" else cutlass.Float8E8M0FNU
        )
        self.scale_vector_size = 16 if operand_format == "nvfp4" else 32
        self.mma_k = 64 if operand_format in ("nvfp4", "mxfp4") else 32
        self.scale_chunk_k = 4 * self.scale_vector_size
        assert m > 0 and n > 0 and k > 0 and k % self.scale_vector_size == 0
        assert bn in (
            (8, 16, 32, 64, 128, 224, 256)
            if operand_format == "mxfp8" and not self.direct_unfolded
            else (64, 128, 192, 256)
        )
        assert bn != 8 or cluster_m == 1
        # Only the batched direct producer follows a tile into the middle of
        # a scale chunk (and bn=64 its half chunk), in either format.
        assert bn != 192 or (
            block_scaled_batch_size is not None
            and cluster_m == 1
            and fused == dict.fromkeys(("lhs", "rhs"), ("direct", row_bytes))
            and n % 192 == 0
            and accumulator_stages == 1
        )
        assert bk in (64, 128, 256)
        assert bk % self.scale_chunk_k == 0
        assert 2 <= stages <= 12 and cluster_m in (1, 2)
        self.m, self.n, self.k = m, n, k
        self.mp, self.np, self.kp = block_scaled_workspace_shape(m, n, k, bn, bk)
        # A batch's K extent, at most ``kp``, is rounded up to prefix blocks
        # in 32 bits: the block is no longer than K, and K is below the
        # length that keeps their sum there.
        assert k_prefix_block <= self.kp
        assert not k_prefix_block or k < K_PREFIX_K_LIMIT
        self.bm, self.bn, self.bk = 128 * cluster_m, bn, bk
        self.sf_n_chunks = (bn + 127) // 128
        self.stages = stages
        self.epi_n = (
            min(gcd(bn, 64), 32)
            if tma_output and operand_format == "mxfp8" and not self.direct_unfolded
            else min(gcd(bn, 64), epilogue_n)
            if tma_output
            else gcd(bn, 64)
            if operand_format == "mxfp8"
            and not self.direct_unfolded
            and (accumulator_stages > 1 or prefetch_output_registers)
            else min(bn, epilogue_n)
        )
        # Every team drains at least one whole column chunk of each tile.
        assert epilogue_teams == 1 or (
            bn % self.epi_n == 0 and bn // self.epi_n >= epilogue_teams
        )
        self.acc_width = 2 * bn if dual_b else bn
        scale_columns = (
            (1 + (2 if dual_b else 1) * self.sf_n_chunks) * bk // self.scale_vector_size
        )
        # Two accumulators too wide to stand beside the scales share the
        # missing columns (``mxfp8_accumulator_overlap``,
        # ``nvfp4_accumulator_overlap``): the last of the first slot are the
        # first of the second. One pipeline stage then serves both slots in
        # turn. The drain of a tile reads the chunks with the shared columns
        # first and releases the stage behind them, so the next tile's
        # products, in the other slot, run under the rest of the drain; that
        # tile's drain follows this one in the same threads, and releases
        # only then.
        self.accumulator_overlap = max(
            0, self.acc_width * accumulator_stages + scale_columns - 512
        )
        # The chunks of a drain that hold shared columns: its first ones
        # (one under E8M0 scales; two of 32 columns under the E4M3 scales of
        # 256 K elements). Some chunk has none, or nothing would overlap.
        self.shared_chunks = -(-self.accumulator_overlap // self.epi_n)
        assert self.accumulator_overlap == 0 or (
            fused is not None
            and accumulator_stages == 2
            and bn % self.epi_n == 0
            and self.shared_chunks < bn // self.epi_n
        )
        # Columns from one slot to the next, and the stages of their pipeline.
        self.accumulator_pitch = self.acc_width - self.accumulator_overlap
        self.accumulator_ring = 1 if self.accumulator_overlap else accumulator_stages
        assert not prefetch_output_registers or bn <= 224
        assert not tma_output or (
            logical_m_per_cta == 128
            and block_scaled_batch_size is None
            and not gated_columns
            and epilogue_teams == 1
        )
        self.cluster_m = cluster_m
        self.round_dtypes = round_dtypes
        self.group = tcgen05.CtaGroup.ONE if cluster_m == 1 else tcgen05.CtaGroup.TWO
        self.tile = (self.bm, bn, bk)
        self.qa_bytes = (
            self.mp * self.kp // 2 if operand_format in ("nvfp4", "mxfp4") else 0
        )
        self.qb_bytes = (
            self.np * self.kp // 2 if operand_format in ("nvfp4", "mxfp4") else 0
        )
        self.sa_bytes = self.mp * self.kp // self.scale_vector_size
        self.sb_bytes = self.np * self.kp // self.scale_vector_size
        self.qb_offset = self.qa_bytes
        self.sa_offset = self.qb_offset + self.qb_bytes
        self.sb_offset = self.sa_offset + self.sa_bytes
        self.workspace_bytes = self.sb_offset + self.sb_bytes
        self.m_tiles = (m + self.logical_m_per_cta * cluster_m - 1) // (
            self.logical_m_per_cta * cluster_m
        )
        self.n_tiles = (n + bn - 1) // bn
        self.tile_count = self.m_tiles * self.n_tiles
        self.clusters = (
            min(
                self.tile_count * (block_scaled_batch_size or 1 if pooled else 1),
                max(1, num_sm // cluster_m),
            )
            if persistent
            else self.tile_count
        )
        if balanced_workers:
            assert block_scaled_batch_size is not None
            self.clusters = balanced_worker_grid(
                num_sm, block_scaled_batch_size, self.tile_count
            )

    @cute.jit
    def __call__(
        self,
        workspace: cute.Tensor,
        output: cute.Tensor,
        alpha: cutlass.Float32,
        stream: CUstream,
        bounds: cute.Tensor | None = None,
        output_scales: tuple = (),
    ) -> None:
        assert self.operand_format == "nvfp4"
        workspace_pointer = cast("cute.Pointer", workspace.iterator)
        qa = cute.make_tensor(
            cute.recast_ptr(workspace_pointer, dtype=cutlass.Float4E2M1FN),
            cute.make_layout((self.mp, self.kp, 1), stride=(self.kp, 1, 0)),
        )
        qb = cute.make_tensor(
            cute.recast_ptr(
                workspace_pointer + self.qb_offset, dtype=cutlass.Float4E2M1FN
            ),
            cute.make_layout((self.np, self.kp, 1), stride=(self.kp, 1, 0)),
        )
        sa = cute.make_tensor(
            cute.recast_ptr(workspace_pointer + self.sa_offset, dtype=cutlass.Int16),
            cute.make_layout((256, self.kp // 64, self.mp // 128)),
        )
        sb = cute.make_tensor(
            cute.recast_ptr(workspace_pointer + self.sb_offset, dtype=cutlass.Int16),
            cute.make_layout((256, self.kp // 64, self.np // 128)),
        )
        self._launch(
            qa, qb, sa, sb, output, alpha, stream, qa, qb, bounds, output_scales
        )

    @cute.jit
    def fused_entry(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sa: cute.Tensor,
        sb: cute.Tensor,
        output: cute.Tensor,
        alpha: cutlass.Float32,
        stream: CUstream,
        bounds: cute.Tensor | None = None,
        output_scales: tuple = (),
        placement: tuple = (),
        window_codes: tuple = (),
        dual_b_operands: tuple = (),
    ) -> None:
        """Consume the packed sources and swizzled scales directly."""
        assert self.operand_format == "nvfp4" and self.fused
        assert (
            not self.paired_batch
            or not len(placement)
            or (
                # Each CTA of the pair stages and places its own 128 rows,
                # from whichever accumulator holds the tile.
                self.paired_direct and not self.gated_columns
            )
        )
        groups_padded = (self.k // 16 + 3) // 4 * 4
        assert groups_padded == self.kp // 16
        a_pointer = cast("cute.Pointer", a.iterator)
        b_pointer = cast("cute.Pointer", b.iterator)
        batches = 1
        a_pitch = 0
        b_pitch = 0
        sb_planes = self.np // 128
        if cutlass.const_expr(self.block_scaled_batch_size is not None):
            assert self.block_scaled_batch_size is not None
            assert self.lhs_mode == self.rhs_mode == "direct" and (
                self.cluster_m == 1 or self.paired_batch
            )
            batches = self.block_scaled_batch_size
            a_pitch = self.m * self.k
            b_pitch = self.n * self.k
            sb_planes = batches * ((self.n + 127) // 128)
        if cutlass.const_expr(self.lhs_mode == "direct"):
            qa = cute.make_tensor(
                cute.recast_ptr(a_pointer, dtype=cutlass.Float4E2M1FN),
                cute.make_layout(
                    (self.m, self.k, batches), stride=(2 * self.lhs_stride, 1, a_pitch)
                ),
            )
            ra = qa
        else:
            qa = cute.make_tensor(
                cute.recast_ptr(a_pointer, dtype=cutlass.Float4E2M1FN),
                cute.make_layout((self.m, self.k, 1), stride=(self.k, 1, 0)),
            )
            ra = cute.make_tensor(
                cute.recast_ptr(a_pointer, dtype=cutlass.Uint8),
                cute.make_layout((self.k // 2, self.m), stride=(self.lhs_stride, 1)),
            )
        if cutlass.const_expr(self.rhs_mode == "direct"):
            qb = cute.make_tensor(
                cute.recast_ptr(b_pointer, dtype=cutlass.Float4E2M1FN),
                cute.make_layout(
                    (self.n, self.k, batches), stride=(2 * self.rhs_stride, 1, b_pitch)
                ),
            )
            rb = qb
        else:
            qb = cute.make_tensor(
                cute.recast_ptr(b_pointer, dtype=cutlass.Float4E2M1FN),
                cute.make_layout((self.n, self.k, 1), stride=(self.k, 1, 0)),
            )
            rb = cute.make_tensor(
                cute.recast_ptr(b_pointer, dtype=cutlass.Uint8),
                cute.make_layout((self.k // 2, self.n), stride=(self.rhs_stride, 1)),
            )
        sfa = cute.make_tensor(
            cute.recast_ptr(cast("cute.Pointer", sa.iterator), dtype=cutlass.Int16),
            cute.make_layout((256, self.kp // 64, batches * (self.mp // 128))),
        )
        sfb = cute.make_tensor(
            cute.recast_ptr(cast("cute.Pointer", sb.iterator), dtype=cutlass.Int16),
            cute.make_layout((256, self.kp // 64, sb_planes)),
        )
        if cutlass.const_expr(self.dual_b):
            assert len(dual_b_operands) == 2
            assert self.rhs_mode == "direct" and self.block_scaled_batch_size is None
            b1_ptr = cast("cute.Pointer", dual_b_operands[0].iterator)
            qb1 = cute.make_tensor(
                cute.recast_ptr(b1_ptr, dtype=cutlass.Float4E2M1FN),
                cute.make_layout(
                    (self.n, self.k, 1), stride=(2 * self.rhs_stride, 1, 0)
                ),
            )
            sfb1 = cute.make_tensor(
                cute.recast_ptr(
                    cast("cute.Pointer", dual_b_operands[1].iterator),
                    dtype=cutlass.Int16,
                ),
                cute.make_layout((256, self.kp // 64, sb_planes)),
            )
            dual_launch: tuple = (qb1, sfb1)
        else:
            dual_launch = ()
        self._launch(
            qa,
            qb,
            sfa,
            sfb,
            output,
            alpha,
            stream,
            ra,
            rb,
            bounds,
            output_scales,
            placement,
            window_codes=window_codes,
            dual_b_operands=dual_launch,
        )

    @cute.jit
    def direct_entry(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sa: cute.Tensor,
        sb: cute.Tensor,
        output: cute.Tensor,
        alpha: cutlass.Float32,
        stream: CUstream,
        bounds: cute.Tensor | None = None,
        output_scales: tuple = (),
        placement: tuple = (),
        k_prefix: tuple = (),
        row_base: tuple = (),
        window_codes: tuple = (),
        companion: tuple = (),
        dual_b_operands: tuple = (),
    ) -> None:
        """Direct unfolded consumer: consume dense rows and blocked scale atoms directly.

        Covers batched MXFP8 plus 2-D whole-K ``hl.dot_scaled`` (MXFP8, MXFP4,
        and unsigned-UE4M3 NVFP4). No sign bit is folded, so the TMA producer
        feeds the MMA pipeline with no transform warps.
        """
        assert self.direct_unfolded
        assert not self.fused and self.lhs_mode == self.rhs_mode == "direct"
        row_bytes = self.k if self.operand_format == "mxfp8" else self.k // 2
        assert self.lhs_stride == self.rhs_stride == row_bytes
        assert (
            self.k == self.kp and self.k % self.scale_chunk_k == 0 and self.n % 128 == 0
        )
        batches = (
            cast("int", self.block_scaled_batch_size)
            if cutlass.const_expr(self.block_scaled_batch_size is not None)
            else 1
        )
        a_batch_stride = (
            self.m * self.k
            if cutlass.const_expr(self.block_scaled_batch_size is not None)
            else 0
        )
        b_batch_stride = (
            self.n * self.k
            if cutlass.const_expr(self.block_scaled_batch_size is not None)
            else 0
        )
        qa = cute.make_tensor(
            cute.recast_ptr(cast("cute.Pointer", a.iterator), dtype=self.operand_dtype),
            cute.make_layout(
                (self.m, self.k, batches), stride=(self.k, 1, a_batch_stride)
            ),
        )
        qb = cute.make_tensor(
            cute.recast_ptr(cast("cute.Pointer", b.iterator), dtype=self.operand_dtype),
            cute.make_layout(
                (self.n, self.k, batches),
                stride=(
                    (1, self.n, b_batch_stride)
                    if self.rhs_k_leading
                    else (self.k, 1, b_batch_stride)
                ),
            ),
        )
        # As for NVFP4, the third scale mode concatenates each batch's row tiles.
        sfa = cute.make_tensor(
            cute.recast_ptr(cast("cute.Pointer", sa.iterator), dtype=cutlass.Int16),
            cute.make_layout(
                (256, self.k // self.scale_chunk_k, batches * (self.mp // 128))
            ),
        )
        sfb = cute.make_tensor(
            cute.recast_ptr(cast("cute.Pointer", sb.iterator), dtype=cutlass.Int16),
            cute.make_layout(
                (256, self.k // self.scale_chunk_k, batches * (self.n // 128))
            ),
        )
        if cutlass.const_expr(self.dual_b):
            assert len(dual_b_operands) == 2 and self.block_scaled_batch_size is None
            qb1 = cute.make_tensor(
                cute.recast_ptr(
                    cast("cute.Pointer", dual_b_operands[0].iterator),
                    dtype=self.operand_dtype,
                ),
                cute.make_layout((self.n, self.k, 1), stride=(self.k, 1, 0)),
            )
            sfb1 = cute.make_tensor(
                cute.recast_ptr(
                    cast("cute.Pointer", dual_b_operands[1].iterator),
                    dtype=cutlass.Int16,
                ),
                cute.make_layout((256, self.k // self.scale_chunk_k, self.n // 128)),
            )
            dual_launch: tuple = (qb1, sfb1)
        else:
            dual_launch = ()
        self._launch(
            qa,
            qb,
            sfa,
            sfb,
            output,
            alpha,
            stream,
            qa,
            qb,
            bounds,
            output_scales,
            placement,
            k_prefix,
            row_base,
            window_codes=window_codes,
            companion=companion,
            dual_b_operands=dual_launch,
        )

    @cute.jit
    def mxfp8(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        workspace: cute.Tensor,
        output: cute.Tensor,
        alpha: cutlass.Float32,
        stream: CUstream,
    ) -> None:
        """Read native FP8 operands directly and consume prepared E8M0 scales."""
        assert self.operand_format == "mxfp8"
        a_strides = cast("tuple[int | cutlass.Int64, int | cutlass.Int64]", a.stride)
        b_strides = cast("tuple[int | cutlass.Int64, int | cutlass.Int64]", b.stride)
        qa = cute.make_tensor(
            cute.recast_ptr(a.iterator, dtype=self.operand_dtype),
            cute.make_layout((self.m, self.k, 1), stride=(*a_strides, 0)),
        )
        qb = cute.make_tensor(
            cute.recast_ptr(b.iterator, dtype=self.operand_dtype),
            cute.make_layout((self.n, self.k, 1), stride=(*b_strides, 0)),
        )
        workspace_pointer = cast("cute.Pointer", workspace.iterator)
        sa = cute.make_tensor(
            cute.recast_ptr(workspace_pointer, dtype=cutlass.Int16),
            cute.make_layout((256, self.kp // self.scale_chunk_k, self.mp // 128)),
        )
        sb = cute.make_tensor(
            cute.recast_ptr(workspace_pointer + self.sb_offset, dtype=cutlass.Int16),
            cute.make_layout((256, self.kp // self.scale_chunk_k, self.np // 128)),
        )
        self._launch(qa, qb, sa, sb, output, alpha, stream, qa, qb)

    @cute.jit
    def mxfp8_packed(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        sa: cute.Tensor,
        sb: cute.Tensor,
        output: cute.Tensor,
        alpha: cutlass.Float32,
        stream: CUstream,
    ) -> None:
        assert self.operand_format == "mxfp8" and self.fused_scales
        a_strides = cast("tuple[int | cutlass.Int64, int | cutlass.Int64]", a.stride)
        b_strides = cast("tuple[int | cutlass.Int64, int | cutlass.Int64]", b.stride)
        qa = cute.make_tensor(
            cute.recast_ptr(a.iterator, dtype=self.operand_dtype),
            cute.make_layout((self.m, self.k, 1), stride=(*a_strides, 0)),
        )
        qb = cute.make_tensor(
            cute.recast_ptr(b.iterator, dtype=self.operand_dtype),
            cute.make_layout((self.n, self.k, 1), stride=(*b_strides, 0)),
        )
        self._launch(qa, qb, sa, sb, output, alpha, stream, qa, qb)

    @cute.jit
    def _launch(
        self,
        qa: cute.Tensor,
        qb: cute.Tensor,
        sa: cute.Tensor,
        sb: cute.Tensor,
        output: cute.Tensor,
        alpha: cutlass.Float32,
        stream: CUstream,
        ra: cute.Tensor,
        rb: cute.Tensor,
        bounds: cute.Tensor | None = None,
        output_scales: tuple = (),
        placement: tuple = (),
        k_prefix: tuple = (),
        row_base: tuple = (),
        window_codes: tuple = (),
        companion: tuple = (),
        dual_b_operands: tuple = (),
    ) -> None:
        assert (len(row_base) != 0) == (self.row_base is not None)
        assert (len(dual_b_operands) != 0) == self.dual_b
        mma = blackwell_helpers.make_blockscaled_trivial_tiled_mma(
            self.operand_dtype,
            self.operand_dtype,
            OperandMajorMode.K,
            OperandMajorMode.MN if self.rhs_k_leading else OperandMajorMode.K,
            self.scale_dtype,
            self.scale_vector_size,
            self.group,
            (self.bm, self.bn),
        )
        cluster = cute.tiled_divide(
            cute.make_layout((self.cluster_m, 1, 1)), (mma.thr_id.shape,)
        )
        al = blackwell_helpers.make_smem_layout_a(
            mma, self.tile, self.operand_dtype, self.stages
        )
        bl = blackwell_helpers.make_smem_layout_b(
            mma, self.tile, self.operand_dtype, self.stages
        )
        sal = blockscaled_layout.make_smem_layout_sfa(
            mma, self.tile, self.scale_vector_size, self.stages
        )
        sbl = blockscaled_layout.make_smem_layout_sfb(
            mma, self.tile, self.scale_vector_size, self.stages
        )
        sa_window = cute.make_layout((256, self.bk // self.scale_chunk_k, 1))
        sb_window = cute.make_layout(
            (256, self.bk // self.scale_chunk_k, self.sf_n_chunks)
        )
        assert cute.cosize(sal) == cute.cosize(sa_window) * 2 * self.stages
        assert cute.cosize(sbl) == cute.cosize(sb_window) * 2 * self.stages
        # Each transform waits on its own raw stage. The two SMs perform
        # independent G2S loads using the cooperative MMA's local A/B partitions.
        # Only the later, normalized exclusive tiles participate in group-2 MMA.
        raw_group = tcgen05.CtaGroup.ONE if self.paired_direct else self.group
        if cutlass.const_expr(self.compact_m):
            # Valid MMA rows occupy one logical stage. The remaining rows of
            # the physical MMA view are dead output lanes and overlap the next
            # stage; cosize keeps an explicit tail allocation for its final read.
            al, load_layout = _compact_a_layouts(al, self.logical_m_per_cta, self.bk)
            a_atom, a_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(self.group),
                qa,
                load_layout,
                (self.logical_m_per_cta, self.bk, 1),
            )
        else:
            a_atom, a_tma = cute.nvgpu.make_tiled_tma_atom_A(
                cpasync.CopyBulkTensorTileG2SOp(raw_group),
                qa,
                cute.slice_(al, (None, None, None, 0)),
                self.tile,
                mma,
                cluster.shape,
            )
        b_atom, b_tma = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(raw_group),
            qb,
            cute.slice_(bl, (None, None, None, 0)),
            self.tile,
            mma,
            cluster.shape,
        )
        # A statically unit row mode disappears from CuTe's coordinate tensor,
        # although the TMA descriptor and its tile retain both K and row modes.
        # Restore only the coordinate domain; descriptor bounds still describe
        # the original allocation, so TMA zero-fills the extra coordinates.
        if cutlass.const_expr(self.operand_format == "mxfp8" and self.m == 1):
            a_tma = cute.make_tensor(
                (0, 0),
                cute.make_layout(
                    (2, self.k, 1),
                    stride=(
                        cute.ScaledBasis(1, mode=[1]),
                        cute.ScaledBasis(1, mode=[0]),
                        0,
                    ),
                ),
            )
        if cutlass.const_expr(self.operand_format == "mxfp8" and self.n == 1):
            b_tma = cute.make_tensor(
                (0, 0),
                cute.make_layout(
                    (2, self.k, 1),
                    stride=(
                        cute.ScaledBasis(1, mode=[1]),
                        cute.ScaledBasis(1, mode=[0]),
                        0,
                    ),
                ),
            )
        if cutlass.const_expr(self.fused_scales and self.sf_tma):
            sa_raw = cute.make_tensor(
                cute.recast_ptr(sa.iterator, dtype=cutlass.Int32),
                cute.make_layout(
                    (self.m, (self.k + 127) // 128, 1),
                    stride=(self.lhs_scale_row_stride, self.lhs_scale_column_stride, 0),
                ),
            )
            sb_raw = cute.make_tensor(
                cute.recast_ptr(sb.iterator, dtype=cutlass.Int32),
                cute.make_layout(
                    (self.n, (self.k + 127) // 128, 1),
                    stride=(self.rhs_scale_row_stride, self.rhs_scale_column_stride, 0),
                ),
            )
            sa_raw_layout = cute.make_layout(
                (128, self.bk // 128, 1), stride=(1, 128, 0)
            )
            sb_raw_layout = cute.make_layout(
                (128 * self.sf_n_chunks, self.bk // 128, 1),
                stride=(1, 128 * self.sf_n_chunks, 0),
            )
            sa_atom, sa_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
                sa_raw,
                sa_raw_layout,
                sa_raw_layout.shape,
            )
            sb_atom, sb_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
                sb_raw,
                sb_raw_layout,
                sb_raw_layout.shape,
            )
            if cutlass.const_expr(self.m == 1):
                sa_tma = cute.make_tensor(
                    (0, 0),
                    cute.make_layout(
                        (2, (self.k + 127) // 128, 1),
                        stride=(
                            cute.ScaledBasis(1, mode=[0]),
                            cute.ScaledBasis(1, mode=[1]),
                            0,
                        ),
                    ),
                )
            if cutlass.const_expr(self.n == 1):
                sb_tma = cute.make_tensor(
                    (0, 0),
                    cute.make_layout(
                        (2, (self.k + 127) // 128, 1),
                        stride=(
                            cute.ScaledBasis(1, mode=[0]),
                            cute.ScaledBasis(1, mode=[1]),
                            0,
                        ),
                    ),
                )
        elif cutlass.const_expr(self.fused_scales):
            sa_atom, sa_tma = a_atom, sa
            sb_atom, sb_tma = b_atom, sb
        else:
            sa_atom, sa_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(raw_group),
                sa,
                sa_window,
                sa_window.shape,
            )
            sb_atom, sb_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(raw_group),
                sb,
                sb_window,
                sb_window.shape,
            )
        if cutlass.const_expr(self.tma_output):
            assert output.element_type == cutlass.BFloat16
            assert cute.get(output.stride, 1) == 1
            output_row_stride = cute.get(output.stride, 0)
            assert output_row_stride >= self.n and output_row_stride % 8 == 0
            d_layout = blackwell_helpers.make_smem_layout_epi(
                output.element_type,
                LayoutEnum.ROW_MAJOR,
                (128, self.epi_n),
                self.output_stages,
            )
            d_atom, d_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                output,
                cute.slice_(d_layout, (None, None, 0)),
                (128, self.epi_n),
            )
            assert cute.rank(d_tma.iterator) == 2
        else:
            d_atom, d_tma, d_layout = None, None, None
        if cutlass.const_expr(self.dual_b):
            assert len(dual_b_operands) == 2
            qb1, sfb1 = dual_b_operands
            b1_atom, b1_tma = cute.nvgpu.make_tiled_tma_atom_B(
                cpasync.CopyBulkTensorTileG2SOp(raw_group),
                qb1,
                cute.slice_(bl, (None, None, None, 0)),
                self.tile,
                mma,
                cluster.shape,
            )
            sb1_atom, sb1_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(raw_group),
                sfb1,
                sb_window,
                sb_window.shape,
            )
            dual_b_tma: tuple = (b1_atom, b1_tma, sb1_atom, sb1_tma)
        else:
            dual_b_tma = ()
        b_factor = 2 if self.dual_b else 1
        self.tx_bytes = (1 if self.paired_direct else self.cluster_m) * (
            (
                self.logical_m_per_cta * self.bk
                if self.compact_m
                else cute.size_in_bytes(self.operand_dtype, al) // self.stages
            )
            + b_factor * (cute.size_in_bytes(self.operand_dtype, bl) // self.stages)
            + (0 if self.fused_scales else cute.cosize(sal) // self.stages)
            + b_factor * (0 if self.fused_scales else cute.cosize(sbl) // self.stages)
        )
        # Raw staging tiles of the transposed sides: [bk/2 k-bytes][rows]
        # under the TMA swizzle of the row width (64 or 128 bytes), which
        # spreads the transform warps' ldmatrix rows over the banks.
        ral = _raw_tile_layout(self.bk, self.bm)
        rbl = _raw_tile_layout(self.bk, self.bn)
        ra_atom, ra_tma = a_atom, a_tma
        rb_atom, rb_tma = b_atom, b_tma
        if cutlass.const_expr(self.fused and self.lhs_mode == "transpose"):
            ra_atom, ra_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(self.group), ra, ral, ral.shape
            )
        if cutlass.const_expr(self.fused and self.rhs_mode == "transpose"):
            rb_atom, rb_tma = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(self.group), rb, rbl, rbl.shape
            )
        # Fused: the raw tile replaces the K-major tile in the TMA byte count
        # (same size), the rest is unchanged.
        args = (
            output,
            alpha,
            mma,
            cluster,
            a_atom,
            a_tma,
            b_atom,
            b_tma,
            sa_atom,
            sa_tma,
            sb_atom,
            sb_tma,
            al,
            bl,
            sal,
            sbl,
            d_atom,
            d_tma,
            d_layout,
            ra_atom,
            ra_tma,
            rb_atom,
            rb_tma,
            ral,
            rbl,
        )
        # The batched consumer's operands follow in the kernel's parameter
        # order; a plan without them passes nothing in their place.
        if cutlass.const_expr(len(dual_b_tma) != 0):
            assert (
                bounds is None
                and len(output_scales) == 0
                and len(placement) == 0
                and len(window_codes) == 0
                and len(k_prefix) == 0
                and len(row_base) == 0
                and len(companion) == 0
            )
            args = (
                *args,
                bounds,
                output_scales,
                placement,
                window_codes,
                k_prefix,
                row_base,
                companion,
                dual_b_tma,
            )
        elif cutlass.const_expr(len(companion) != 0):
            # The launch state and the producer's arguments close the list:
            # every parameter before them takes its place.
            assert self.companion is not None
            assert bounds is not None
            assert len(k_prefix) == 0 and len(row_base) == 0
            args = (
                *args,
                bounds,
                output_scales,
                placement,
                window_codes,
                k_prefix,
                row_base,
                companion,
            )
        elif cutlass.const_expr(len(row_base) != 0):
            # The last parameter: every one before it takes its place.
            assert len(placement) == 0
            assert len(window_codes) == 0
            args = (
                *args,
                bounds,
                output_scales,
                placement,
                window_codes,
                k_prefix,
                row_base,
            )
        elif cutlass.const_expr(len(k_prefix) != 0):
            # The last parameter but one: every one before it takes its place.
            args = (
                *args,
                bounds,
                output_scales,
                placement,
                window_codes,
                k_prefix,
            )
        else:
            if cutlass.const_expr(bounds is not None or len(output_scales) != 0):
                args = (*args, bounds)
            # A placement without multipliers still takes its own parameter, and
            # so does the plane of a window program's codes.
            if cutlass.const_expr(
                len(output_scales) != 0 or len(placement) != 0 or len(window_codes) != 0
            ):
                args = (*args, output_scales)
            if cutlass.const_expr(len(window_codes) != 0):
                args = (*args, placement, window_codes)
            elif cutlass.const_expr(len(placement) != 0):
                args = (*args, placement)
        self.kernel(*args).launch(
            grid=(self.clusters * self.cluster_m, self.grid_batches, 1),
            block=(self.threads, 1, 1),
            cluster=(self.cluster_m, 1, 1),
            stream=stream,
            use_pdl=self.pdl,
        )

    @cute.kernel
    def kernel(
        self,
        output: cute.Tensor,
        alpha: cutlass.Float32,
        mma: cute.TiledMma,
        cluster: cute.Layout,
        a_atom: cute.CopyAtom,
        a_tma: cute.Tensor,
        b_atom: cute.CopyAtom,
        b_tma: cute.Tensor,
        sa_atom: cute.CopyAtom,
        sa_tma: cute.Tensor,
        sb_atom: cute.CopyAtom,
        sb_tma: cute.Tensor,
        al: cute.ComposedLayout,
        bl: cute.ComposedLayout,
        sal: cute.Layout,
        sbl: cute.Layout,
        d_atom: cute.CopyAtom | None,
        d_tma: cute.Tensor | None,
        d_layout: cute.Layout | cute.ComposedLayout | None,
        ra_atom: cute.CopyAtom,
        ra_tma: cute.Tensor,
        rb_atom: cute.CopyAtom,
        rb_tma: cute.Tensor,
        ral: cute.ComposedLayout,
        rbl: cute.ComposedLayout,
        bounds: cute.Tensor | None = None,
        output_scales: tuple = (),
        placement: tuple = (),
        window_codes: tuple = (),
        k_prefix: tuple = (),
        row_base: tuple = (),
        companion: tuple = (),
        dual_b_tma: tuple = (),
    ) -> None:
        if cutlass.const_expr(self.batched_pdl):
            # Every warp can read batch bounds, K prefixes or route metadata
            # before it has a pipeline role. Wait even on the idle-exit path.
            # The usual in-place trigger follows TMEM allocation below.
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.companion is not None):
            # The CTA is counted before any thread of it can ask which launch
            # this is: the sync orders the count ahead of every such read.
            assert len(companion) != 0 and not self.pdl
            self.companion.arrive(companion[0])
            cute.arch.sync_threads()
        batch_index = None
        first_tile, tile_stride = None, None
        if cutlass.const_expr(self.balanced_workers):
            assert bounds is not None
            batch_index, first_tile, tile_stride = self._balanced_worker(
                bounds, k_prefix
            )
        elif cutlass.const_expr(
            self.block_scaled_batch_size is not None and not self.pooled
        ):
            batch_index = cutlass.Int32(cute.arch.block_idx()[1])
        k_tiles = None
        if cutlass.const_expr(len(k_prefix) != 0):
            # The K tiles of the blocks that begin before this batch's bound
            # (``block_scaled_k_prefix``): none for an empty batch.
            assert batch_index is not None and self.k_prefix_block > 0
            k_bounds = cast("cute.Tensor", k_prefix[0])
            span = cast("cutlass.Int32 | cutlass.Int64", k_bounds[batch_index + 1])
            span = span - cast("cutlass.Int32 | cutlass.Int64", k_bounds[batch_index])
            if cutlass.const_expr(self.k_prefix_comparison_int32):
                span = cutlass.Int32(span)
            kept = cutlass.Int32(min(max(span, 0), self.kp))
            k_tiles = min(
                (kept + self.k_prefix_block - 1)
                // self.k_prefix_block
                * (self.k_prefix_block // self.bk),
                self.kp // self.bk,
            )
        live = None
        retain_weight = None
        if cutlass.const_expr(bounds is not None and not self.pooled):
            assert bounds is not None and self.row_prefix_indices is not None
            if cutlass.const_expr(self.pdl and not self.batched_pdl):
                cute.arch.griddepcontrol_wait()
            end, start = self.row_prefix_indices
            base = 0
            if cutlass.const_expr(batch_index is not None):
                assert batch_index is not None
                base = batch_index
            upper = cast("cutlass.Int32 | cutlass.Int64", bounds[base + end])
            count = upper
            if cutlass.const_expr(start is not None):
                assert start is not None
                lower = cast("cutlass.Int32 | cutlass.Int64", bounds[base + start])
                count = upper - lower
                if cutlass.const_expr(self.rhs_batch_limit > 0):
                    assert self.block_scaled_batch_size is not None
                    retain_weight = _retain_batch_weights(
                        _prefix_word(bounds[0]),
                        _prefix_word(bounds[self.block_scaled_batch_size]),
                        _prefix_word(lower),
                        _prefix_word(upper),
                        self.rhs_batch_limit,
                    )
            if cutlass.const_expr(self.row_prefix_comparison_int32):
                count = cutlass.Int32(count)
            live = cutlass.Int32(min(max(count, 0), self.m))
        row_origin = None
        if cutlass.const_expr(len(row_base) != 0):
            # The element of the flat destination that holds this batch's
            # first row (``block_scaled_row_base``): the offset's entry in
            # elements, behind the rows of the batches in front.
            assert self.row_base is not None and batch_index is not None
            assert bounds is not None and self.row_prefix_indices == (1, 0)
            assert len(output_scales) == 0 and len(placement) == 0
            entry, shift = self.row_base
            offsets = cast("cute.Tensor", row_base[0])
            row_origin = (cutlass.Int64(offsets[entry]) >> shift) + cutlass.Int64(
                bounds[batch_index]
            ) * self.n
        if cutlass.const_expr(self.pooled):
            # ``_tile_loop`` reads each tile's product, rows and multipliers.
            assert bounds is not None
            assert len(output_scales) == 2 or (
                self.direct_mxfp8 and len(output_scales) == 0
            )
            assert self.cluster_m == 1 or self.paired_batch
        elif cutlass.const_expr(self.block_scaled_batch_size is not None):
            assert batch_index is not None and live is not None
            # NVFP4 always scales by its row and its batch; MXFP8 may not.
            assert len(output_scales) == 2 or (
                self.direct_mxfp8 and len(output_scales) == 0
            )
            assert self.cluster_m == 1 or self.paired_batch
            if cutlass.const_expr(len(output_scales) == 2):
                row, post = cast("tuple[Any, Any]", output_scales)
                output_scales = (
                    row[batch_index, None],
                    cute.domain_offset((batch_index,), post),
                )
        enabled = True
        if cutlass.const_expr(self.balanced_workers):
            # A worker behind the last share has no batch.
            assert tile_stride is not None
            enabled = tile_stride > 0
        has_tile = True
        if cutlass.const_expr(self.idle_exit and self.pooled):
            # The pool's stop is every product's live tiles together.
            assert bounds is not None
            begins, _ = self._pooled_spans(bounds)
            worker = cutlass.Int32(cute.arch.block_idx()[0]) // self.cluster_m
            has_tile = worker < begins[self.block_scaled_batch_size]
        elif cutlass.const_expr(self.idle_exit):
            # ``_tile_loop`` walks ``first, first + grid, ...`` below this
            # stop: a worker (both CTAs of a pair) that starts at or past it
            # would only build and tear down its pipelines and tensor memory.
            assert live is not None
            rows = self.logical_m_per_cta * self.cluster_m
            tile_stop = (
                cutlass.Int32((cutlass.Int64(live) + rows - 1) // rows) * self.n_tiles
            )
            first = cutlass.Int32(cute.arch.block_idx()[0]) // self.cluster_m
            if cutlass.const_expr(self.balanced_workers):
                # A balanced worker starts at its place in its batch's share.
                assert first_tile is not None
                first = first_tile
            has_tile = first < tile_stop
        if enabled and has_tile:
            self._tile_loop(
                output,
                alpha,
                mma,
                cluster,
                a_atom,
                a_tma,
                b_atom,
                b_tma,
                sa_atom,
                sa_tma,
                sb_atom,
                sb_tma,
                al,
                bl,
                sal,
                sbl,
                d_atom,
                d_tma,
                d_layout,
                ra_atom,
                ra_tma,
                rb_atom,
                rb_tma,
                ral,
                rbl,
                active_rows=live,
                retain_weight=retain_weight,
                batch_index=batch_index,
                output_scales=output_scales,
                placement=placement,
                k_tiles=k_tiles,
                first_tile=first_tile,
                tile_stride=tile_stride,
                row_origin=row_origin,
                bounds=bounds if cutlass.const_expr(self.pooled) else None,
                window_codes=window_codes,
                companion=companion,
                dual_b_tma=dual_b_tma,
            )
        elif cutlass.const_expr(self.companion is not None):
            # A CTA without a tile still runs the producer on its companion
            # warps: every CTA of the grid draws its claims.
            self._companion_role(companion)

    @cute.jit
    def _companion_role(self, companion: tuple) -> None:
        """The producer's tasks, on the warps behind the consumer's own."""
        assert self.companion is not None
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp >= self.consumer_threads // 32:
            self.companion.role(*companion)

    @cute.jit
    def _batch_work(self, bounds: cute.Tensor, k_prefix: tuple, batch: int) -> tuple:
        """The tiles ``batch`` runs and their cost (``balanced_batch_work``):
        the tiles of its live rows, each its K tiles and its store."""
        assert self.row_prefix_indices == (1, 0)
        count = cast("cutlass.Int32 | cutlass.Int64", bounds[batch + 1])
        count = count - cast("cutlass.Int32 | cutlass.Int64", bounds[batch])
        if cutlass.const_expr(self.row_prefix_comparison_int32):
            count = cutlass.Int32(count)
        live = cutlass.Int64(min(max(count, 0), self.m))
        rows = self.logical_m_per_cta
        tiles = cutlass.Int32((live + rows - 1) // rows) * self.n_tiles
        steps = cutlass.Int32(self.kp // self.bk)
        if cutlass.const_expr(len(k_prefix) != 0):
            k_bounds = cast("cute.Tensor", k_prefix[0])
            span = cast("cutlass.Int32 | cutlass.Int64", k_bounds[batch + 1])
            span = span - cast("cutlass.Int32 | cutlass.Int64", k_bounds[batch])
            if cutlass.const_expr(self.k_prefix_comparison_int32):
                span = cutlass.Int32(span)
            kept = cutlass.Int32(min(max(span, 0), self.kp))
            steps = min(
                (kept + self.k_prefix_block - 1)
                // self.k_prefix_block
                * (self.k_prefix_block // self.bk),
                self.kp // self.bk,
            )
        return tiles, cutlass.Int64(tiles) * cutlass.Int64(
            steps + BALANCED_STORE_K_TILES
        )

    def _tile_position(
        self, tile: int | cutlass.Int32, live_tiles: int | cutlass.Int32
    ) -> tuple[int | cutlass.Int32, int | cutlass.Int32]:
        """The row tile and the column tile of tile ``tile`` of a batch.

        A worker takes tiles ``first, first + workers, ...``. Counted a row
        tile's columns first, the tiles in flight are a few adjacent row
        tiles. ``cute_scaled_rows_first`` counts the ``live_tiles`` row
        tiles of a column tile first: the tiles in flight are then every
        live row tile, whatever a row placement makes of each row.
        """
        if cutlass.const_expr(self.l2_group_m > 1):
            g = self.l2_group_m
            group_tiles = g * self.n_tiles
            group_id = tile // group_tiles
            first_m = group_id * g
            group_m = cutlass.min(live_tiles - first_m, g)
            in_group = tile - group_id * group_tiles
            return first_m + in_group % group_m, in_group // group_m
        if self.rows_first:
            return tile % live_tiles, tile // live_tiles
        return tile // self.n_tiles, tile % self.n_tiles

    @cute.jit
    def _balanced_worker(self, bounds: cute.Tensor, k_prefix: tuple) -> tuple:
        """The batch this CTA serves, its first tile and its tile stride.

        The launch is one row of workers, at least one per batch. Every CTA
        computes the same division (``balanced_worker_shares``): a batch with
        tiles has one worker, and the others are divided in proportion to the
        batches' work, rounded down. Worker ``w`` of a batch runs its tiles
        ``w, w + share, ...``. A CTA behind the last share has stride 0.
        """
        assert self.block_scaled_batch_size is not None
        worker = cutlass.Int32(cute.arch.block_idx()[0])
        workers = cutlass.Int32(cute.arch.grid_dim()[0])
        total = cutlass.Int64(0)
        busy = cutlass.Int32(0)
        for index in cutlass.range_constexpr(self.block_scaled_batch_size):
            tiles, work = self._batch_work(bounds, k_prefix, index)
            total = total + work
            if tiles > 0:
                busy = busy + 1
        spare = cutlass.Int64(workers - busy)
        if total < 1:
            total = cutlass.Int64(1)
        batch = cutlass.Int32(0)
        first = cutlass.Int32(0)
        stride = cutlass.Int32(0)
        start = cutlass.Int32(0)
        for index in cutlass.range_constexpr(self.block_scaled_batch_size):
            tiles, work = self._batch_work(bounds, k_prefix, index)
            share = cutlass.Int32(0)
            if tiles > 0:
                share = cutlass.Int32(1) + cutlass.Int32(spare * work // total)
            if worker >= start and worker < start + share:
                batch = cutlass.Int32(index)
                first = worker - start
                stride = share
            start = start + share
        return batch, first, stride

    @cute.jit
    def _pooled_span(
        self, bounds: cute.Tensor, batch: int
    ) -> tuple[cutlass.Int32, cutlass.Int32]:
        """Live rows and live tiles of product ``batch``."""
        assert self.row_prefix_indices is not None
        end, start = self.row_prefix_indices
        count = cast("cutlass.Int32 | cutlass.Int64", bounds[batch + end])
        if cutlass.const_expr(start is not None):
            assert start is not None
            count = count - cast("cutlass.Int32 | cutlass.Int64", bounds[batch + start])
        if cutlass.const_expr(self.row_prefix_comparison_int32):
            count = cutlass.Int32(count)
        live = cutlass.Int32(min(max(count, 0), self.m))
        rows = self.logical_m_per_cta * self.cluster_m
        tiles = cutlass.Int32((cutlass.Int64(live) + rows - 1) // rows) * self.n_tiles
        return live, tiles

    @cute.jit
    def _pooled_spans(self, bounds: cute.Tensor) -> tuple[tuple, tuple]:
        """The pool, read once: where each product's live tiles begin in it
        (the last entry is its end) and each product's live rows."""
        assert self.block_scaled_batch_size is not None
        begins = (cutlass.Int32(0),)
        rows = ()
        for batch in cutlass.range_constexpr(self.block_scaled_batch_size):
            live, tiles = self._pooled_span(bounds, batch)
            begins = (*begins, begins[batch] + tiles)
            rows = (*rows, live)
        return begins, rows

    @cute.jit
    def _pooled_tile(
        self, pool: tuple, tile: cutlass.Int32
    ) -> tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32]:
        """Pool tile ``tile`` as (product, tile of that product, the product's
        live rows), from ``_pooled_spans``. The row counts do not change while
        the kernel runs, so every warp of every worker finds the same answer;
        a product without a live tile begins where the next one does and the
        later one is kept."""
        begins, rows = pool
        batch = cutlass.Int32(0)
        first = cutlass.Int32(0)
        stop = begins[1]
        live = rows[0]
        for index in cutlass.range_constexpr(1, len(rows)):
            if tile >= begins[index]:
                batch = cutlass.Int32(index)
                first = begins[index]
                stop = begins[index + 1]
                live = rows[index]
        local = tile - first
        if cutlass.const_expr(self.mixed_rows):
            local = self._mixed_row_tile(local, stop - first)
        return batch, local, live

    @cute.jit
    def _mixed_row_tile(
        self, tile: cutlass.Int32, tiles: cutlass.Int32
    ) -> cutlass.Int32:
        """Tile ``tile`` of a product with ``tiles`` live tiles, its row tiles
        taken alternately from the first and the second half of the live rows.

        The pool reaches a product's tiles in the order of their index, row
        tile by row tile, and its workers are a window of neighbouring tiles.
        Where the cost of a row differs in runs longer than that window, the
        pool works through the cheap run and the costly run one after the
        other: rows placed on this device and rows placed on another one
        (a row placement whose rows are ordered by destination) store at
        memory rate, then wait for the link on every worker, and the time is
        the sum of both. Of ``M`` row tiles, pool position ``2 * i`` runs
        row tile ``i`` and position ``2 * i + 1`` row tile
        ``(M + 1) // 2 + i``: every row tile once, any window half from each
        half, so the cheap rows run under the time of the costly ones. The
        column tile is unchanged, and so is every value: the same tiles run
        the same code in another order.
        """
        row = tile // self.n_tiles
        mixed = row // 2
        if row % 2 == 1:
            mixed = (tiles // self.n_tiles + 1) // 2 + row // 2
        return mixed * self.n_tiles + tile % self.n_tiles

    @cute.jit
    def _paired_gate_value(
        self, raw: cutlass.BFloat16, y: cutlass.Float32, tables: tuple
    ) -> cutlass.BFloat16:
        return cutlass.BFloat16(self._paired_gate_product(raw, y, tables))

    @cute.jit
    def _paired_gate_product(
        self, raw: cutlass.BFloat16, y: cutlass.Float32, tables: tuple
    ) -> cutlass.Float32:
        """The gate of one rounded pair, before any rounding of its own."""
        if cutlass.const_expr(len(tables) != 0):
            assert self.window_program is None and len(tables) == 1
            # Read before widening: a BF16-to-FP32 conversion can quiet a NaN.
            factor = tables[0][cutlass.Int32(raw.bitcast(cutlass.Uint16))]
            if cutlass.const_expr(self.gated_clamp is not None):
                assert self.gated_clamp is not None
                _, limit = self.gated_clamp
                y = cute.arch.fmax(
                    y, cutlass.Float32(-limit), nan=self.gated_clamp_propagates_nan
                )
                y = cute.arch.fmin(
                    y, cutlass.Float32(limit), nan=self.gated_clamp_propagates_nan
                ) + cutlass.Float32(1.0)
            return factor * y
        x = cutlass.Float32(raw)
        arg = x
        if cutlass.const_expr(self.gated_clamp is not None):
            assert self.gated_clamp is not None
            alpha, limit = self.gated_clamp
            hi = cutlass.Float32(limit)
            lo = cutlass.Float32(-limit)
            x = cute.arch.fmin(x, hi, nan=self.gated_clamp_propagates_nan)
            y = cute.arch.fmax(y, lo, nan=self.gated_clamp_propagates_nan)
            y = cute.arch.fmin(
                y, hi, nan=self.gated_clamp_propagates_nan
            ) + cutlass.Float32(1.0)
            arg = cutlass.Float32(alpha) * x
        sig = cutlass.Float32(1.0) / (cute.math.exp(-arg) + cutlass.Float32(1.0))
        return (x * sig) * y

    @cute.jit
    def store_owned_rows(
        self,
        shared: cute.Tensor,
        row: cutlass.Int32,
        col: cutlass.Int32,
        output: cute.Tensor,
        placement: tuple,
        batch: cutlass.Int32,
        gm: cutlass.Int32,
        gn: cutlass.Int32,
        atom: cute.CopyAtom,
    ) -> None:
        # One inverse map cell has one value: for a fixed (destination, slot)
        # at most one source row can pass, whatever the two maps contain.
        routes, owners, _ = placement
        slots = cute.size(owners, mode=[1])
        code = cutlass.Int32(routes[batch, gm])
        if code >= 0 and code < 2 * slots:
            which = code // slots
            offset = code % slots
            if owners[which, offset] == batch * self.m + gm:
                self._store_checked_row(
                    shared, row, col, output, placement, code, gn, atom
                )

    @cute.jit
    def _checked_row_code(
        self, placement: tuple, batch: cutlass.Int32, gm: cutlass.Int32
    ) -> cutlass.Int32:
        """The route code of row ``gm`` of ``batch``, or -1 unless its inverse
        cell names that row."""
        routes, owners, _ = placement
        slots = cute.size(owners, mode=[1])
        code = cutlass.Int32(routes[batch, gm])
        verified = cutlass.Int32(-1)
        if code >= 0 and code < 2 * slots:
            if owners[code // slots, code % slots] == batch * self.m + gm:
                verified = code
        return verified

    @cute.jit
    def _store_checked_row(
        self,
        shared: cute.Tensor,
        row: cutlass.Int32,
        col: cutlass.Int32,
        output: cute.Tensor,
        placement: tuple,
        code: cutlass.Int32,
        gn: cutlass.Int32,
        atom: cute.CopyAtom,
    ) -> None:
        _, owners, other_out = placement
        slots = cute.size(owners, mode=[1])
        which, offset = code // slots, code % slots
        for index in cutlass.range_constexpr(2):
            if which == index:
                target = output if cutlass.const_expr(index == 0) else other_out
                pos = cutlass.Int64(offset) * self.n + gn
                pointer = cast("cute.Pointer", target.iterator)
                if cutlass.const_expr(pointer.alignment >= 16):
                    src = cute.make_tensor(
                        shared.iterator
                        + cute.assume(cute.crd2idx((row, col), shared.layout), divby=8),
                        cute.make_layout(8),
                    )
                    dst = cute.make_tensor(
                        pointer + cute.assume(pos, divby=8),
                        cute.make_layout(8),
                    )
                    cute.copy(atom, src, dst)
                else:
                    for lane in cutlass.range_constexpr(8):
                        target[cutlass.Int64(offset), gn + lane] = shared[
                            row, col + lane
                        ]

    @cute.jit
    def _issue_operand_stage(
        self,
        ki: cutlass.Int32,
        stage: cutlass.Int32,
        barrier: cute.Pointer,
        a_views: tuple,
        b_views: tuple,
        sa_views: tuple,
        sb_views: tuple,
        rhs_cache_policy: cutlass.Int64 | None = None,
    ) -> None:
        """Issue the TMA loads of K step ``ki`` into ``stage``: both payloads
        and, unless the device prepares the scales, both scale tiles.  A view
        is ``(atom, global tiles, shared stages)``."""
        a_atom, ga, da = a_views
        b_atom, gb, db = b_views
        sa_atom, gsa, dsa = sa_views
        sb_atom, gsb, dsb = sb_views
        cute.copy(a_atom, ga[None, ki], da[None, stage], tma_bar_ptr=barrier)
        if cutlass.const_expr(self.retain_rhs or self.stream_rhs):
            assert rhs_cache_policy is not None
            # Every M tile reads the same RHS K panel: ask L2 to keep that
            # payload, or to give it up first where the call's other weights
            # are the ones to keep, and leave the policy of the other loads
            # alone.
            cute.copy(
                b_atom,
                gb[None, ki],
                db[None, stage],
                tma_bar_ptr=barrier,
                cache_policy=rhs_cache_policy,
            )
        else:
            cute.copy(b_atom, gb[None, ki], db[None, stage], tma_bar_ptr=barrier)
        if cutlass.const_expr(not self.fused_scales):
            assert gsa is not None and gsb is not None
            assert dsa is not None and dsb is not None
            cute.copy(sa_atom, gsa[None, ki], dsa[None, stage], tma_bar_ptr=barrier)
            cute.copy(sb_atom, gsb[None, ki], dsb[None, stage], tma_bar_ptr=barrier)

    @cute.jit
    def _tile_loop(
        self,
        output: cute.Tensor,
        alpha: cutlass.Float32,
        mma: cute.TiledMma,
        cluster: cute.Layout,
        a_atom: cute.CopyAtom,
        a_tma: cute.Tensor,
        b_atom: cute.CopyAtom,
        b_tma: cute.Tensor,
        sa_atom: cute.CopyAtom,
        sa_tma: cute.Tensor,
        sb_atom: cute.CopyAtom,
        sb_tma: cute.Tensor,
        al: cute.ComposedLayout,
        bl: cute.ComposedLayout,
        sal: cute.Layout,
        sbl: cute.Layout,
        d_atom: cute.CopyAtom | None,
        d_tma: cute.Tensor | None,
        d_layout: cute.Layout | cute.ComposedLayout | None,
        ra_atom: cute.CopyAtom,
        ra_tma: cute.Tensor,
        rb_atom: cute.CopyAtom,
        rb_tma: cute.Tensor,
        ral: cute.ComposedLayout,
        rbl: cute.ComposedLayout,
        *,
        output_scales: tuple = (),
        batch_index: cutlass.Int32 | None = None,
        active_rows: cutlass.Int32 | None = None,
        retain_weight: bool | cutlass.Boolean | None = None,
        placement: tuple = (),
        k_tiles: cutlass.Int32 | None = None,
        first_tile: cutlass.Int32 | None = None,
        tile_stride: cutlass.Int32 | None = None,
        row_origin: cutlass.Int64 | None = None,
        bounds: cute.Tensor | None = None,
        window_codes: tuple = (),
        companion: tuple = (),
        dual_b_tma: tuple = (),
    ) -> None:
        """Run this CTA's grid-stride tiles, from TMEM allocation to its release.

        ``batch_index`` selects one batch of the direct NVFP4 operands, their
        scale atoms and the output (grid.y). ``active_rows`` is the CTA-uniform
        count of live rows of that batch: tiles past it are skipped, and the
        last live tile masks its stores. With a row share, ``retain_weight``
        chooses evict-last or evict-first for all weight transfers of the CTA.
        ``output_scales`` is a per-row and a
        per-batch FP32 multiplier applied before rounding. ``placement`` is
        ``(routes, owners, other_out)``: each live row is stored at the slot
        its route names in ``output`` or in ``other_out``, once the inverse
        ``owners`` table confirms it. ``k_tiles`` is the CTA-uniform count of
        K tiles of that batch (``block_scaled_k_prefix``): the producer
        loads and the MMA warp multiplies those alone, and a tile of a batch
        without one stores the epilogue of a zero sum. ``first_tile`` and
        ``tile_stride`` are a balanced worker's share of that batch's tiles
        (``_balanced_worker``); without them the grid's row is.
        ``row_origin`` is the element of a flat ``output`` that holds the
        batch's first row (``block_scaled_row_base``).
        ``window_codes`` carries the writable code plane and any lookup tables
        for a window program, or the single read-only factor table for a dense gate.

        With ``bounds`` (``cute_scaled_persistent="pooled"``) the tiles are
        those of the whole batch: each warp looks its tile's product, rows
        and multipliers up as it reaches the tile (``_pooled_tile``), and
        the product and the live rows of the epilogue are that tile's.

        ``companion`` (the launch state, then the producer's arguments) runs
        the producer of the row operand on this CTA's companion warps: the
        TMA warp waits for the rows of each tile before it loads them.
        """
        if cutlass.const_expr(k_tiles is None):
            k_count = self.kp // self.bk
        else:
            assert k_tiles is not None
            assert self.direct_mxfp8
            k_count = k_tiles
        pool_scales = output_scales
        pool_plane = 0
        # Every product's planes: a window program stores through its tile's.
        pool_output = output
        if cutlass.const_expr(bounds is not None):
            assert self.pooled and batch_index is None and active_rows is None
            assert self.block_scaled_batch_size is not None
            assert self.row_prefix_indices is not None
            assert not self.tma_output and not self.sf_tma
            assert not self.fused_scales
            assert len(output_scales) == 2 or (
                self.direct_mxfp8 and len(output_scales) == 0
            )
            assert self.cluster_m == 1 or self.paired_batch
            assert self.direct_mxfp8 or (
                self.operand_format == "nvfp4" and self.fused
            ), "a batch needs the direct packed operand and scale descriptors"
            assert self.lhs_mode == self.rhs_mode == "direct"
            if cutlass.const_expr(len(placement) != 0):
                assert len(placement) == 3
                assert cute.rank(output) == 2
                assert output.element_type == cutlass.BFloat16
            else:
                # Every product's plane has the first one's strides and
                # alignment; a tile's stores add its plane's offset. A gate
                # stores one column for each pair of the contraction's.
                pool_plane = self.m * (self.n // 2 if self.gated_columns else self.n)
                assert pool_plane % 8 == 0
                output = cast("cute.Tensor", output[cutlass.Int64(0), None, None])
            live_m = self.m
        elif cutlass.const_expr(active_rows is None):
            live_m = self.m
        else:
            assert active_rows is not None
            assert self.row_prefix_indices is not None
            assert not self.tma_output and not self.sf_tma
            live_m = min(active_rows, self.m)
        # The elements of a flat destination (rows behind a device offset).
        flat_elements = None
        # Ordinary global offsets are 64-bit; TMA batch coordinates are i32.
        if cutlass.const_expr(batch_index is not None):
            assert batch_index is not None
            assert self.cluster_m == 1 or self.paired_batch
            assert self.direct_mxfp8 or (
                self.operand_format == "nvfp4" and self.fused
            ), "a batch needs the direct packed operand and scale descriptors"
            assert self.lhs_mode == self.rhs_mode == "direct"
            if cutlass.const_expr(len(placement) != 0):
                assert len(placement) == 3 and self.block_scaled_batch_size is not None
                assert cute.rank(output) == 2
                assert output.element_type == cutlass.BFloat16
            elif cutlass.const_expr(row_origin is not None):
                # The flat destination as rows of ``n`` from its first
                # element: every address below adds the batch's origin, a
                # device value, so no alignment is claimed for it here and
                # every store checks it against the destination's elements.
                assert cute.rank(output) == 1 and not self.tma_output
                flat_elements = cute.size(output)
                output = cute.make_tensor(
                    output.iterator,
                    cute.make_layout((self.m, self.n), stride=(self.n, 1)),
                )
            else:
                output = cast(
                    "cute.Tensor", output[cutlass.Int64(batch_index), None, None]
                )
            # Scale tensors are 512-byte atoms; their third TMA mode
            # concatenates each batch's row tiles. Data maps retain a
            # conventional batch mode.
            a_tma = cute.domain_offset((0, 0, batch_index), a_tma)
            b_tma = cute.domain_offset((0, 0, batch_index), b_tma)
            sa_tma = cute.domain_offset(
                (0, 0, batch_index * ((self.m + 127) // 128)), sa_tma
            )
            sb_tma = cute.domain_offset(
                (0, 0, batch_index * ((self.n + 127) // 128)), sb_tma
            )
        codes = None
        if cutlass.const_expr(self.window_program is not None):
            assert len(window_codes) == 1 + self.window_table_count
            assert len(placement) == 0 and not self.tma_output
            # A pool takes the plane of each tile's product in its loop.
            assert (batch_index is None) == (bounds is not None)
            if cutlass.const_expr(batch_index is not None):
                assert batch_index is not None
                codes = cast(
                    "cute.Tensor", window_codes[0][cutlass.Int64(batch_index), None]
                )
        output_pointer = cast("cute.Pointer", output.iterator)
        output_strides = cast(
            "tuple[int | cutlass.Int64, int | cutlass.Int64]", output.stride
        )
        tid = cutlass.Int32(cute.arch.thread_idx()[0])
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        block = cutlass.Int32(cute.arch.block_idx()[0])
        v = block % self.cluster_m
        leader = v == 0
        if cutlass.const_expr(first_tile is None):
            first_tile = block // self.cluster_m
        else:
            assert self.balanced_workers and self.cluster_m == 1
        tile_stop = self.tile_count
        # The row tiles a batch's tiles lie in (``_tile_position``).
        live_tiles = self.m_tiles
        pool = ((), ())
        if cutlass.const_expr(bounds is not None):
            assert bounds is not None
            # One read of the row counts per thread; each tile's product is
            # then found in registers.
            pool = self._pooled_spans(bounds)
            tile_stop = pool[0][self.block_scaled_batch_size]
        elif cutlass.const_expr(self.row_prefix_indices is not None):
            assert active_rows is not None
            rows = self.logical_m_per_cta * self.cluster_m
            live_tiles = cutlass.Int32((cutlass.Int64(live_m) + rows - 1) // rows)
            tile_stop = live_tiles * self.n_tiles
        if cutlass.const_expr(tile_stride is None):
            tile_stride = cutlass.Int32(cute.arch.grid_dim()[0]) // self.cluster_m
        ap = cute.arch.alloc_smem(
            cutlass.Uint8,
            cute.size_in_bytes(self.operand_dtype, al),
            alignment=1024,
        )
        bp = cute.arch.alloc_smem(
            cutlass.Uint8,
            cute.size_in_bytes(self.operand_dtype, bl),
            alignment=1024,
        )
        if cutlass.const_expr(self.dual_b):
            bp1 = cute.arch.alloc_smem(
                cutlass.Uint8,
                cute.size_in_bytes(self.operand_dtype, bl),
                alignment=1024,
            )
            b1 = cute.make_tensor(
                cute.recast_ptr(bp1, bl.inner, dtype=self.operand_dtype), bl.outer
            )
        else:
            bp1, b1 = None, None
        # Allocate epilogue staging right behind the 1024-byte-aligned A/B rings
        # (and ahead of the 128B/8B scale and barrier buffers) so a 1024-byte
        # aligned TMA output buffer never wastes alignment padding behind small
        # barrier arrays.
        _epi_stage_type = (
            cutlass.BFloat16 if self.gated_columns != 0 else output.element_type
        )
        if cutlass.const_expr(self.tma_output):
            assert isinstance(d_layout, cute.ComposedLayout)
            cp = cute.arch.alloc_smem(
                output.element_type, cute.cosize(d_layout), alignment=1024
            )
        elif cutlass.const_expr(self.window_program is not None):
            cp = None
        else:
            cp = cute.arch.alloc_smem(
                _epi_stage_type,
                128 * self.epi_n * self.epilogue_teams,
                alignment=128,
            )
        a = cute.make_tensor(
            cute.recast_ptr(ap, al.inner, dtype=self.operand_dtype), al.outer
        )
        if cutlass.const_expr(self.compact_m):
            a_load = cute.make_tensor(
                cute.recast_ptr(ap, al.inner, dtype=self.operand_dtype),
                cute.make_layout(
                    (self.logical_m_per_cta, (128, self.bk // 128), 1, self.stages),
                    stride=(
                        128,
                        (1, self.logical_m_per_cta * 128),
                        0,
                        self.logical_m_per_cta * self.bk,
                    ),
                ),
            )
        else:
            a_load = a
        b = cute.make_tensor(
            cute.recast_ptr(bp, bl.inner, dtype=self.operand_dtype), bl.outer
        )
        sap = cute.arch.alloc_smem(self.scale_dtype, cute.cosize(sal), alignment=128)
        sbp = cute.arch.alloc_smem(self.scale_dtype, cute.cosize(sbl), alignment=128)
        sa = cute.make_tensor(sap, sal)
        sb = cute.make_tensor(sbp, sbl)
        sa_chunks = cute.make_tensor(
            cute.recast_ptr(sap, dtype=cutlass.Int16),
            cute.make_layout((256, self.bk // self.scale_chunk_k, 1, self.stages)),
        )
        sb_chunks = cute.make_tensor(
            cute.recast_ptr(sbp, dtype=cutlass.Int16),
            cute.make_layout(
                (256, self.bk // self.scale_chunk_k, self.sf_n_chunks, self.stages)
            ),
        )
        if cutlass.const_expr(self.dual_b):
            sbp1 = cute.arch.alloc_smem(
                self.scale_dtype, cute.cosize(sbl), alignment=128
            )
            sb1 = cute.make_tensor(sbp1, sbl)
            sb1_chunks = cute.make_tensor(
                cute.recast_ptr(sbp1, dtype=cutlass.Int16),
                cute.make_layout(
                    (256, self.bk // self.scale_chunk_k, self.sf_n_chunks, self.stages)
                ),
            )
        else:
            sbp1, sb1, sb1_chunks = None, None, None
        ab_barriers = cute.arch.alloc_smem(cutlass.Int64, 2 * self.stages, alignment=8)
        c_barriers = cute.arch.alloc_smem(
            cutlass.Int64, 2 * self.accumulator_ring, alignment=8
        )
        lhs_transpose = self.fused and self.lhs_mode == "transpose"
        rhs_transpose = self.fused and self.rhs_mode == "transpose"
        # Fused: raw [k-byte][row] staging tiles of the transposed sides and a
        # TMA -> transform-warps pipeline in front of the transform -> UMMA one.
        # 1024-byte alignment: the swizzle is a function of the address.
        if cutlass.const_expr(lhs_transpose):
            rap = cute.arch.alloc_smem(
                cutlass.Uint8, cute.cosize(ral) * self.stages, alignment=1024
            )
            raw_a = cute.make_tensor(
                cute.recast_ptr(rap, ral.inner, dtype=cutlass.Uint8),
                cute.make_layout(
                    (self.bk // 2, self.bm, self.stages),
                    stride=(self.bm, 1, cute.cosize(ral)),
                ),
            )
        else:
            rap = None
            raw_a = None
        if cutlass.const_expr(rhs_transpose):
            rbp = cute.arch.alloc_smem(
                cutlass.Uint8, cute.cosize(rbl) * self.stages, alignment=1024
            )
            raw_b = cute.make_tensor(
                cute.recast_ptr(rbp, rbl.inner, dtype=cutlass.Uint8),
                cute.make_layout(
                    (self.bk // 2, self.bn, self.stages),
                    stride=(self.bn, 1, cute.cosize(rbl)),
                ),
            )
        else:
            rbp = None
            raw_b = None
        raw_barriers = (
            cute.arch.alloc_smem(cutlass.Int64, 2 * self.stages, alignment=8)
            if cutlass.const_expr(self.fused)
            else None
        )
        if cutlass.const_expr(self.fused):
            # The TMA-async consumer releases a stage from one lane per warp;
            # multicast signaling sizes the empty barrier by those lanes
            # of the chosen warp team, not by the total thread count.
            raw_pipe = pipeline.PipelineTmaAsync.create(
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread, self.transform_threads
                ),
                tx_count=self.tx_bytes,
                barrier_storage=raw_barriers,
                cta_layout_vmnk=cluster,
                enable_multicast_signaling=True,
                defer_sync=True,
            )
            ab_pipe = pipeline.PipelineAsyncUmma.create(
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(
                    # Each CTA contributes every transform lane to the leader.
                    # The one cooperative UMMA then releases both local empty stages.
                    pipeline.Agent.Thread,
                    self.cluster_m * self.transform_threads,
                ),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                barrier_storage=ab_barriers,
                cta_layout_vmnk=cluster,
                defer_sync=True,
            )
        else:
            # Unused: the TMA producer feeds the UMMA pipeline directly.
            raw_pipe = cast("pipeline.PipelineTmaAsync", None)
            ab_pipe = pipeline.PipelineTmaUmma.create(
                num_stages=self.stages,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    (1 + 32 * self.cluster_m) if self.sf_inplace else 1,
                ),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=self.tx_bytes,
                barrier_storage=ab_barriers,
                cta_layout_vmnk=cluster,
                defer_sync=True,
            )
        if cutlass.const_expr(self.fused_scales and self.sf_tma):
            if cutlass.const_expr(self.sf_inplace):
                assert cute.cosize(sal) == 128 * (self.bk // 128) * self.stages * 4
                assert cute.cosize(sbl) == (
                    128 * self.sf_n_chunks * (self.bk // 128) * self.stages * 4
                )
                raw_sa_ptr = cute.recast_ptr(sap, dtype=cutlass.Int32)
                raw_sb_ptr = cute.recast_ptr(sbp, dtype=cutlass.Int32)
            else:
                raw_sa_ptr = cute.arch.alloc_smem(
                    cutlass.Int32, 128 * (self.bk // 128) * self.stages, alignment=128
                )
                raw_sb_ptr = cute.arch.alloc_smem(
                    cutlass.Int32,
                    128 * self.sf_n_chunks * (self.bk // 128) * self.stages,
                    alignment=128,
                )
            raw_sa_shared = cute.make_tensor(
                raw_sa_ptr,
                cute.make_layout(
                    (128, self.bk // 128, 1, self.stages),
                    stride=(1, 128, 0, 128 * (self.bk // 128)),
                ),
            )
            raw_sb_shared = cute.make_tensor(
                raw_sb_ptr,
                cute.make_layout(
                    (128 * self.sf_n_chunks, self.bk // 128, 1, self.stages),
                    stride=(
                        1,
                        128 * self.sf_n_chunks,
                        0,
                        128 * self.sf_n_chunks * (self.bk // 128),
                    ),
                ),
            )
            # These flat word views name the actual complete stage buffers.
            # Indexing a Tensor is the public DSL memory-access interface;
            # a Pointer only describes the buffer's base address.
            raw_sa_words = cute.make_tensor(
                raw_sa_ptr,
                cute.make_layout(128 * (self.bk // 128) * self.stages),
            )
            raw_sb_words = cute.make_tensor(
                raw_sb_ptr,
                cute.make_layout(
                    128 * self.sf_n_chunks * (self.bk // 128) * self.stages
                ),
            )
            if cutlass.const_expr(self.sf_inplace):
                raw_sf_pipe = None
                raw_sf_barriers = cute.arch.alloc_smem(
                    cutlass.Int64, self.stages, alignment=8
                )
                raw_sf_full = pipeline.MbarrierArray(
                    barrier_storage=raw_sf_barriers,
                    num_stages=self.stages,
                    agent=(
                        pipeline.PipelineOp.TmaLoad,
                        pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                    ),
                    tx_count=(128 + 128 * self.sf_n_chunks) * (self.bk // 128) * 4,
                )
            else:
                raw_sf_full = None
                raw_sf_barriers = cute.arch.alloc_smem(
                    cutlass.Int64, 2 * self.stages, alignment=8
                )
                raw_sf_pipe = pipeline.PipelineTmaAsync.create(
                    num_stages=self.stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32),
                    tx_count=(128 + 128 * self.sf_n_chunks) * (self.bk // 128) * 4,
                    barrier_storage=raw_sf_barriers,
                    cta_layout_vmnk=cluster,
                    tidx=tid,
                    enable_multicast_signaling=True,
                    defer_sync=True,
                )
        else:
            # Disabled transfer modes have no buffers or pipeline. Keep this
            # absence explicit, then refine it inside the corresponding mode.
            raw_sa_shared, raw_sb_shared = None, None
            raw_sa_words, raw_sb_words = None, None
            raw_sf_full, raw_sf_pipe = None, None
        # On a CTA pair the scale warp of each CTA publishes its stage's
        # scales to the leader, whose 2-CTA tcgen05.cp reads both CTAs'
        # shared memory: a cluster-scope release and arrival per lane, which
        # the leader's MMA warp acquires at cluster scope (``device.sync``,
        # "cluster-scope handoff of shared memory").  The pipelines' own
        # arrival and waits are CTA-scoped and do not order the peer's
        # stores for the leader:
        #     fence_release_shared_cluster()  # replaces fence_view_async_shared
        #     mbar_arrive_relaxed_cluster(full[stage], sf_leader)
        #     ...
        #     mbar_wait_shared_cluster(full[stage], phase)  # leader MMA warp
        # (``full[stage]``: the pipeline's ``producer_get_barrier(state)``).
        sf_leader = None
        if cutlass.const_expr(self.fused_scales and self.cluster_m == 2):
            sf_leader = pipeline.PipelineAsyncUmma._compute_leading_cta_rank(
                self.cluster_m
            )
        if cutlass.const_expr(self.fused_scales):
            if cutlass.const_expr(self.sf_inplace):
                sf_target = sf_leader
                sf_pipe = pipeline.PipelineAsyncUmma(
                    ab_pipe.sync_object_full.recast_to_new_op_type(
                        pipeline.PipelineOp.AsyncThread
                    ),
                    ab_pipe.sync_object_empty,
                    self.stages,
                    sf_target,
                    ab_pipe.consumer_mask,
                    self.group,
                )
            else:
                sf_barriers = cute.arch.alloc_smem(
                    cutlass.Int64, 2 * self.stages, alignment=8
                )
                sf_pipe = pipeline.PipelineAsyncUmma.create(
                    num_stages=self.stages,
                    producer_group=pipeline.CooperativeGroup(
                        pipeline.Agent.Thread, 32 * self.cluster_m
                    ),
                    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                    barrier_storage=sf_barriers,
                    cta_layout_vmnk=cluster,
                    defer_sync=True,
                )
        else:
            sf_pipe = None
        c_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=self.accumulator_ring,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 128 * self.cluster_m * self.epilogue_teams
            ),
            barrier_storage=c_barriers,
            cta_layout_vmnk=cluster,
            defer_sync=True,
        )
        pipeline.pipeline_init_arrive(cluster_shape_mn=cluster, is_relaxed=True)
        # Every warp but the producer (warp 5) meets on the allocation: the
        # producer needs no tensor memory, and its first loads are the
        # longest wait of a tile whose operands L2 does not hold.
        allocator = utils.TmemAllocator(
            barrier_for_retrieve=pipeline.NamedBarrier(
                barrier_id=1, num_threads=self.threads - 32
            ),
            is_two_cta=self.cluster_m == 2,
        )
        # The barriers are visible to the block (and to its pair) from here
        # on, before tensor memory is asked for: the producer issues its
        # first stages while the allocation is in flight.
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster)
        c_layout = mma.make_fragment_C(mma.partition_shape_C((self.bm, self.bn))).layout
        sa_layout = blockscaled_layout.make_tmem_layout_sfa(
            mma,
            self.tile,
            self.scale_vector_size,
            cute.slice_(sal, (None, None, None, 0)),
        )
        sb_layout = blockscaled_layout.make_tmem_layout_sfb(
            mma,
            self.tile,
            self.scale_vector_size,
            cute.slice_(sbl, (None, None, None, 0)),
        )
        # Layout footprints are TMEM columns when inspected through a fake
        # pointer. Real pointers are retrieved only after allocation completes.
        c_columns = (
            self.accumulator_pitch * (self.accumulator_stages - 1) + self.acc_width
        )
        sa_columns = self.bk // self.scale_vector_size
        sb_columns = self.sf_n_chunks * (self.bk // self.scale_vector_size)
        total_sf_columns = sa_columns + (2 if self.dual_b else 1) * sb_columns
        columns = max(32, 1 << (c_columns + total_sf_columns - 1).bit_length())
        assert columns <= 512
        allocator.allocate(columns)
        # The producer neither waits for the allocation nor reads its slot:
        # the tensors below are built from a null pointer there, and the
        # producer's role touches none of them.
        tmem = cute.make_ptr(
            cutlass.Float32, 0, cute.AddressSpace.tmem, assumed_align=16
        )
        if warp != 5:
            allocator.wait_for_alloc()
            tmem = allocator.retrieve_ptr(cutlass.Float32)
        acc = cute.make_tensor(tmem, c_layout)
        tsa = cute.make_tensor(
            cute.recast_ptr(tmem + c_columns, dtype=self.scale_dtype), sa_layout
        )
        tsb = cute.make_tensor(
            cute.recast_ptr(tmem + c_columns + sa_columns, dtype=self.scale_dtype),
            sb_layout,
        )
        if cutlass.const_expr(self.dual_b):
            tsb1 = cute.make_tensor(
                cute.recast_ptr(
                    tmem + c_columns + sa_columns + sb_columns,
                    dtype=self.scale_dtype,
                ),
                sb_layout,
            )
        else:
            tsb1 = None
        assert tcgen05.find_tmem_tensor_col_offset(acc) == self.bn
        assert tcgen05.find_tmem_tensor_col_offset(tsa) == sa_columns, (
            f"SFA columns {tcgen05.find_tmem_tensor_col_offset(tsa)} != {sa_columns}"
        )
        assert tcgen05.find_tmem_tensor_col_offset(tsb) == sb_columns, (
            f"SFB columns {tcgen05.find_tmem_tensor_col_offset(tsb)} != {sb_columns}"
        )
        if cutlass.const_expr(self.pdl and self.in_place_operands):
            # Let the next grid in the stream launch now so its launch and
            # prologue overlap this kernel's mainloop and tail.  Measured
            # back to back against a release after the MMA warp's last MMA
            # (nvfp4_gemm W4A4, graph of 16+ calls): 1024x2048x1024 5.66 vs
            # 5.95 us, 512x1024x512 3.94 vs 4.00, a six-CTAs-per-SM tile at
            # 1024x2048x1024 8.48 vs 8.55; only the four-CTA 128x256x128
            # grid prefers the late release (2.68 vs 2.62).  Safe for the
            # fused form: it has no workspace, and a dependent's global
            # accesses (TMA source reads behind warp 5's griddepcontrol_wait,
            # output stores behind the pipelines that follow it) all come
            # after this grid's completion.  The trigger must stay after
            # ``allocator.allocate`` / ``wait_for_alloc`` above: released
            # earlier, a grid N+2 CTA could take the TMEM columns a grid N+1
            # CTA on the same SM has not allocated yet while N+1 waits for
            # N, and the chain would hang.  The producer warp does not wait
            # for the allocation, so the release is the other warps'.  The
            # two-kernel form keeps the implicit release at grid completion:
            # its own chain gains nothing (the preparation kernel launches
            # without the PDL attribute, so the stream serializes behind
            # this grid either way) and a release ahead of foreign
            # dependents is unmeasured there.
            if warp != 5:
                cute.arch.griddepcontrol_launch_dependents()
        if warp == 5:
            # One policy per producer, created outside both tile loops.
            rhs_cache_policy = None
            if cutlass.const_expr(self.retain_rhs):
                rhs_cache_policy = cast("cutlass.Int64", l2_policy_evict_last())
                if cutlass.const_expr(retain_weight is not None):
                    assert retain_weight is not None
                    stream = cast("cutlass.Int64", l2_policy_evict_first())
                    rhs_cache_policy = rhs_cache_policy if retain_weight else stream
            elif cutlass.const_expr(self.stream_rhs):
                rhs_cache_policy = cast("cutlass.Int64", l2_policy_evict_first())
            cpasync.prefetch_descriptor(a_atom)
            cpasync.prefetch_descriptor(b_atom)
            if cutlass.const_expr(not self.fused_scales or self.sf_tma):
                cpasync.prefetch_descriptor(sa_atom)
                cpasync.prefetch_descriptor(sb_atom)
            if cutlass.const_expr(self.dual_b):
                assert len(dual_b_tma) == 4
                cpasync.prefetch_descriptor(dual_b_tma[0])
                cpasync.prefetch_descriptor(dual_b_tma[2])
            if cutlass.const_expr(lhs_transpose):
                cpasync.prefetch_descriptor(ra_atom)
            if cutlass.const_expr(rhs_transpose):
                cpasync.prefetch_descriptor(rb_atom)
            if cutlass.const_expr(self.pdl and not self.batched_pdl):
                # This warp's TMA reads the preparation kernel's workspace,
                # or (fused) the sources the preceding grid in the stream may
                # still be writing; the only other global reads before the
                # MMA are the fused-scales scale warp's, which waits itself.
                cute.arch.griddepcontrol_wait()
            state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.stages
            )
            # Fused: the K-major stages are refilled only once the MMA has
            # released them, which the raw pipeline alone does not track.
            free_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.stages
            )
            thread_mma = mma.get_slice(v)
            for tile_index in cutlass.range(
                first_tile, tile_stop, tile_stride, unroll=1
            ):
                tile_a, tile_b, tile_sa, tile_sb = a_tma, b_tma, sa_tma, sb_tma
                tile = tile_index
                tile_product = batch_index
                if cutlass.const_expr(bounds is not None):
                    assert bounds is not None
                    # The pool's tile: its product's operand and scale planes.
                    product, tile, _ = self._pooled_tile(pool, tile_index)
                    tile_product = product
                    tile_a = cute.domain_offset((0, 0, product), a_tma)
                    tile_b = cute.domain_offset((0, 0, product), b_tma)
                    tile_sa = cute.domain_offset(
                        (0, 0, product * ((self.m + 127) // 128)), sa_tma
                    )
                    tile_sb = cute.domain_offset(
                        (0, 0, product * ((self.n + 127) // 128)), sb_tma
                    )
                mi, ni = self._tile_position(tile, live_tiles)
                if cutlass.const_expr(self.companion is not None):
                    # The rows this CTA loads of the tile, counted over the
                    # batch as the producer counts its tasks: a product's
                    # rows end with its plane.
                    assert tile_product is not None
                    assert self.logical_m_per_cta == 128
                    product_row = tile_product * self.m
                    first_row = (mi * self.cluster_m + v) * 128
                    self.companion.wait(
                        companion[0],
                        product_row + first_row,
                        product_row + min(first_row + 128, self.m),
                    )
                if cutlass.const_expr(self.compact_m):
                    ga = cute.local_tile(
                        tile_a,
                        (self.logical_m_per_cta, self.bk, 1),
                        (mi * self.cluster_m + v, None, 0),
                    )
                else:
                    ga = thread_mma.partition_A(
                        cute.local_tile(
                            cute.domain_offset(
                                (
                                    mi * self.logical_m_per_cta * self.cluster_m
                                    + v * (self.logical_m_per_cta - 128),
                                    0,
                                ),
                                tile_a[None, None, 0],
                            ),
                            (self.bm, self.bk),
                            (0, None),
                        )
                    )
                gb = thread_mma.partition_B(
                    cute.local_tile(
                        tile_b[None, None, 0], (self.bn, self.bk), (ni, None)
                    )
                )
                if cutlass.const_expr(self.sf_tma):
                    m_start = (
                        mi * self.logical_m_per_cta * self.cluster_m
                        + v * self.logical_m_per_cta
                    )
                    n_start = (
                        (ni // 2 * 128)
                        if cutlass.const_expr(self.bn == 64)
                        else ni * self.bn
                    )
                    raw_gsa = cute.local_tile(
                        cute.domain_offset((m_start, 0, 0), tile_sa),
                        (128, self.bk // 128, 1),
                        (0, None, 0),
                    )
                    raw_gsb = cute.local_tile(
                        cute.domain_offset((n_start, 0, 0), tile_sb),
                        (128 * self.sf_n_chunks, self.bk // 128, 1),
                        (0, None, 0),
                    )
                else:
                    raw_gsa, raw_gsb = None, None
                if cutlass.const_expr(not self.fused_scales):
                    gsa = cute.local_tile(
                        tile_sa,
                        (256, self.bk // self.scale_chunk_k, 1),
                        (0, None, mi * self.cluster_m + v),
                    )
                    if cutlass.const_expr(self.bn == 192):
                        # Odd tiles start 64 rows into a 128-row scale chunk:
                        # both chunks a tile touches begin at ``192 ni // 128``.
                        gsb = cute.local_tile(
                            cute.domain_offset((0, 0, ni * 3 // 2), tile_sb),
                            (256, self.bk // self.scale_chunk_k, self.sf_n_chunks),
                            (0, None, 0),
                        )
                    else:
                        gsb = cute.local_tile(
                            tile_sb,
                            (256, self.bk // self.scale_chunk_k, self.sf_n_chunks),
                            (
                                0,
                                None,
                                ni // 2 if cutlass.const_expr(self.bn == 64) else ni,
                            ),
                        )
                else:
                    gsa, gsb = None, None
                da, ga = cpasync.tma_partition(
                    a_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(a_load, 0, 3),
                    cute.group_modes(ga, 0, 3),
                )
                db, gb = cpasync.tma_partition(
                    b_atom,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(b, 0, 3),
                    cute.group_modes(gb, 0, 3),
                )
                if cutlass.const_expr(not self.fused_scales):
                    assert gsa is not None and gsb is not None
                    dsa, gsa = cpasync.tma_partition(
                        sa_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sa_chunks, 0, 3),
                        cute.group_modes(gsa, 0, 3),
                    )
                    dsb, gsb = cpasync.tma_partition(
                        sb_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sb_chunks, 0, 3),
                        cute.group_modes(gsb, 0, 3),
                    )
                else:
                    dsa, dsb = None, None
                if cutlass.const_expr(self.sf_tma):
                    assert raw_sa_shared is not None and raw_sb_shared is not None
                    assert raw_gsa is not None and raw_gsb is not None
                    raw_dsa, raw_gsa = cpasync.tma_partition(
                        sa_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(raw_sa_shared, 0, 3),
                        cute.group_modes(raw_gsa, 0, 3),
                    )
                    raw_dsb, raw_gsb = cpasync.tma_partition(
                        sb_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(raw_sb_shared, 0, 3),
                        cute.group_modes(raw_gsb, 0, 3),
                    )
                else:
                    raw_dsa, raw_dsb = None, None
                # Each payload's descriptor with its global tiles and shared
                # stages; a transposed side loads its raw tiles instead.
                a_views = (a_atom, ga, da)
                b_views = (b_atom, gb, db)
                if cutlass.const_expr(lhs_transpose):
                    gra = cute.local_tile(ra_tma, (self.bk // 2, self.bm), (None, mi))
                    dra, gra = cpasync.tma_partition(
                        ra_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(raw_a, 0, 2),
                        cute.group_modes(gra, 0, 2),
                    )
                    a_views = (ra_atom, gra, dra)
                if cutlass.const_expr(rhs_transpose):
                    grb = cute.local_tile(rb_tma, (self.bk // 2, self.bn), (None, ni))
                    drb, grb = cpasync.tma_partition(
                        rb_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(raw_b, 0, 2),
                        cute.group_modes(grb, 0, 2),
                    )
                    b_views = (rb_atom, grb, drb)
                if cutlass.const_expr(self.dual_b):
                    assert (
                        len(dual_b_tma) == 4
                        and b1 is not None
                        and sb1_chunks is not None
                    )
                    b1_atom, b1_tma, sb1_atom, sb1_tma = dual_b_tma
                    gb1 = thread_mma.partition_B(
                        cute.local_tile(
                            b1_tma[None, None, 0], (self.bn, self.bk), (ni, None)
                        )
                    )
                    db1, gb1 = cpasync.tma_partition(
                        b1_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(b1, 0, 3),
                        cute.group_modes(gb1, 0, 3),
                    )
                    gsb1 = cute.local_tile(
                        sb1_tma,
                        (256, self.bk // self.scale_chunk_k, self.sf_n_chunks),
                        (
                            0,
                            None,
                            ni // 2 if cutlass.const_expr(self.bn == 64) else ni,
                        ),
                    )
                    dsb1, gsb1 = cpasync.tma_partition(
                        sb1_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sb1_chunks, 0, 3),
                        cute.group_modes(gsb1, 0, 3),
                    )
                else:
                    b1_atom, gb1, db1, sb1_atom, gsb1, dsb1 = (
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                    )
                # Direct zero-transform TMA loop: peek empty stage with
                # producer_try_acquire so ready stages skip the suspending
                # mbarrier wait.
                direct_tma_peek = self.direct_unfolded
                peek_empty = cutlass.Boolean(False)
                if cutlass.const_expr(direct_tma_peek):
                    if k_count > 0:
                        peek_empty = ab_pipe.producer_try_acquire(state)
                for ki in cutlass.range(k_count, unroll=1):
                    if cutlass.const_expr(self.fused):
                        raw_pipe.producer_acquire(state)
                        ab_pipe.producer_acquire(free_state)
                        barrier = raw_pipe.producer_get_barrier(state)
                    elif cutlass.const_expr(direct_tma_peek):
                        ab_pipe.producer_acquire(state, peek_empty)
                        barrier = ab_pipe.producer_get_barrier(state)
                    else:
                        if cutlass.const_expr(self.sf_inplace):
                            # The same empty signal protects operands and scales.
                            # Raw SF TMA may overwrite a stage only after UTCCP/MMA
                            # has finished consuming its prior contents.
                            ab_pipe.producer_acquire(state)
                        if cutlass.const_expr(self.sf_tma):
                            assert raw_gsa is not None and raw_gsb is not None
                            assert raw_dsa is not None and raw_dsb is not None
                            if cutlass.const_expr(self.sf_inplace):
                                assert raw_sf_full is not None
                                raw_sf_full.arrive_and_expect_tx(
                                    state.index, raw_sf_full.tx_count
                                )
                                raw_barrier = raw_sf_full.get_barrier(state.index)
                            else:
                                assert raw_sf_pipe is not None
                                raw_sf_pipe.producer_acquire(state)
                                raw_barrier = raw_sf_pipe.producer_get_barrier(state)
                            cute.copy(
                                sa_atom,
                                raw_gsa[None, ki],
                                raw_dsa[None, state.index],
                                tma_bar_ptr=raw_barrier,
                            )
                            cute.copy(
                                sb_atom,
                                raw_gsb[None, ki],
                                raw_dsb[None, state.index],
                                tma_bar_ptr=raw_barrier,
                            )
                            if cutlass.const_expr(not self.sf_inplace):
                                assert raw_sf_pipe is not None
                                raw_sf_pipe.producer_commit(state)
                        if cutlass.const_expr(not self.sf_inplace):
                            ab_pipe.producer_acquire(state)
                        barrier = ab_pipe.producer_get_barrier(state)
                    self._issue_operand_stage(
                        ki,
                        state.index,
                        barrier,
                        a_views,
                        b_views,
                        (sa_atom, gsa, dsa),
                        (sb_atom, gsb, dsb),
                        rhs_cache_policy,
                    )
                    if cutlass.const_expr(self.dual_b):
                        assert (
                            b1_atom is not None
                            and gb1 is not None
                            and db1 is not None
                            and sb1_atom is not None
                            and gsb1 is not None
                            and dsb1 is not None
                        )
                        cute.copy(
                            b1_atom,
                            gb1[None, ki],
                            db1[None, state.index],
                            tma_bar_ptr=barrier,
                        )
                        cute.copy(
                            sb1_atom,
                            gsb1[None, ki],
                            dsb1[None, state.index],
                            tma_bar_ptr=barrier,
                        )
                    if cutlass.const_expr(self.fused):
                        raw_pipe.producer_commit(state)
                        free_state.advance()
                    else:
                        ab_pipe.producer_commit(state)
                    state.advance()
                    if cutlass.const_expr(direct_tma_peek):
                        peek_empty = cutlass.Boolean(True)
                        if ki + 1 < k_count:
                            peek_empty = ab_pipe.producer_try_acquire(state)
            if cutlass.const_expr(self.fused):
                raw_pipe.producer_tail(state)
            else:
                ab_pipe.producer_tail(state.clone())
                if cutlass.const_expr(self.sf_tma and not self.sf_inplace):
                    assert raw_sf_pipe is not None
                    raw_sf_pipe.producer_tail(state.clone())
        if cutlass.const_expr(self.fused):
            # Extra epilogue teams follow the transform team.
            fold_warp = (
                cutlass.Uint32(warp - 6) < cutlass.Uint32(self.transform_threads // 32)
                if cutlass.const_expr(
                    self.epilogue_teams > 1 or self.companion is not None
                )
                else warp >= 6
            )
            if fold_warp:
                # Transform warps (``_transform_stage``).  A direct side's
                # scale words are cleared of their sign bits and the signs
                # folded into its K-major qwords in place; a transposed
                # side's raw [k-byte][row] tile goes through ldmatrix into
                # the K-major stage with its signs folded and cleared on the
                # way.  Every load of a stage is issued before its first
                # store.
                if cutlass.const_expr(self.pdl and not self.batched_pdl):
                    # The first raw stage fills only after warp 5's
                    # griddepcontrol_wait returns (the preceding grid's
                    # completion), and ``_transform_stage``'s spin never
                    # suspends: under PDL these CTAs are resident while the
                    # predecessor still runs, so park the transform warps on
                    # the same hardware wait instead of spinning through its
                    # remaining runtime.  The per-stage spins that follow are
                    # bounded by the pipeline's own handoffs.  (Back to back
                    # this costs 0.05-0.12 us per launch against the spin,
                    # which kept otherwise idle SMs busy; a time-budgeted
                    # spin, a suspending mbarrier wait and a named barrier
                    # measured the same or worse.)
                    cute.arch.griddepcontrol_wait()
                ttid = tid - 192
                fold_stage = (
                    _transform_stage
                    if cutlass.const_expr(lhs_transpose or rhs_transpose)
                    else _fold_direct_stage
                )
                raw_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.stages
                )
                ab_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.stages
                )
                a_bytes = cute.size_in_bytes(self.operand_dtype, al)
                b_bytes = cute.size_in_bytes(self.operand_dtype, bl)
                a_words = cute.make_tensor(
                    cute.recast_ptr(ap, dtype=cutlass.Uint64),
                    cute.make_layout((a_bytes // 8,)),
                )
                b_words = cute.make_tensor(
                    cute.recast_ptr(bp, dtype=cutlass.Uint64),
                    cute.make_layout((b_bytes // 8,)),
                )
                a_words32 = cute.make_tensor(
                    cute.recast_ptr(ap, dtype=cutlass.Uint32),
                    cute.make_layout((a_bytes // 4,)),
                )
                b_words32 = cute.make_tensor(
                    cute.recast_ptr(bp, dtype=cutlass.Uint32),
                    cute.make_layout((b_bytes // 4,)),
                )
                sfa_words = cute.make_tensor(
                    cute.recast_ptr(sap, dtype=cutlass.Uint32),
                    cute.make_layout((cute.cosize(sal) // 4,)),
                )
                sfb_words = cute.make_tensor(
                    cute.recast_ptr(sbp, dtype=cutlass.Uint32),
                    cute.make_layout((cute.cosize(sbl) // 4,)),
                )
                sfa_pairs = cute.make_tensor(
                    cute.recast_ptr(sap, dtype=cutlass.Uint64),
                    cute.make_layout((cute.cosize(sal) // 8,)),
                )
                sfb_pairs = cute.make_tensor(
                    cute.recast_ptr(sbp, dtype=cutlass.Uint64),
                    cute.make_layout((cute.cosize(sbl) // 8,)),
                )
                if cutlass.const_expr(self.dual_b):
                    assert bp1 is not None and sbp1 is not None
                    b1_words = cute.make_tensor(
                        cute.recast_ptr(bp1, dtype=cutlass.Uint64),
                        cute.make_layout((b_bytes // 8,)),
                    )
                    b1_words32 = cute.make_tensor(
                        cute.recast_ptr(bp1, dtype=cutlass.Uint32),
                        cute.make_layout((b_bytes // 4,)),
                    )
                    sfb1_words = cute.make_tensor(
                        cute.recast_ptr(sbp1, dtype=cutlass.Uint32),
                        cute.make_layout((cute.cosize(sbl) // 4,)),
                    )
                    sfb1_pairs = cute.make_tensor(
                        cute.recast_ptr(sbp1, dtype=cutlass.Uint64),
                        cute.make_layout((cute.cosize(sbl) // 8,)),
                    )
                else:
                    b1_words, b1_words32, sfb1_words, sfb1_pairs = (
                        None,
                        None,
                        None,
                        None,
                    )
                for tile_index in cutlass.range(
                    first_tile, tile_stop, tile_stride, unroll=1
                ):
                    half = cutlass.Int32(0)
                    if cutlass.const_expr(self.bn % 128 == 64):
                        # Odd 64- and 192-column tiles start mid-chunk.
                        tile = tile_index
                        if cutlass.const_expr(bounds is not None):
                            assert bounds is not None
                            _, tile, _ = self._pooled_tile(pool, tile_index)
                        _, ni = self._tile_position(tile, live_tiles)
                        half = cutlass.Int32((ni % 2) * 64)
                    if cutlass.const_expr(self.paired_direct):
                        # Both CTAs scrub every SFB page. Each has only
                        # its contiguous BN/2 columns of the B payload.
                        half = v * (self.bn // 2)
                    rap_int = (
                        cutlass.Int32(rap.toint())
                        if rap is not None
                        else cutlass.Int32(0)
                    )
                    rbp_int = (
                        cutlass.Int32(rbp.toint())
                        if rbp is not None
                        else cutlass.Int32(0)
                    )
                    sides = (
                        _TransformSide(
                            lhs_transpose,
                            128 if self.paired_direct else self.bm,
                            self.bk,
                            cutlass.Int32(0),
                            sfa_words,
                            sfa_pairs,
                            cute.cosize(sal) // self.stages // 4,
                            a_words,
                            a_words32,
                            a_bytes // self.stages,
                            rap_int,
                            cute.cosize(ral),
                        ),
                        _TransformSide(
                            rhs_transpose,
                            self.bn // 2 if self.paired_direct else self.bn,
                            self.bk,
                            half,
                            sfb_words,
                            sfb_pairs,
                            cute.cosize(sbl) // self.stages // 4,
                            b_words,
                            b_words32,
                            b_bytes // self.stages,
                            rbp_int,
                            cute.cosize(rbl),
                        ),
                    )
                    if cutlass.const_expr(self.dual_b):
                        assert (
                            b1_words is not None
                            and b1_words32 is not None
                            and sfb1_words is not None
                            and sfb1_pairs is not None
                        )
                        sides = (
                            *sides,
                            _TransformSide(
                                False,
                                self.bn // 2 if self.paired_direct else self.bn,
                                self.bk,
                                half,
                                sfb1_words,
                                sfb1_pairs,
                                cute.cosize(sbl) // self.stages // 4,
                                b1_words,
                                b1_words32,
                                b_bytes // self.stages,
                                cutlass.Int32(0),
                                cute.cosize(rbl),
                            ),
                        )
                    for _ki in cutlass.range(self.kp // self.bk, unroll=1):
                        raw_state, ab_state = fold_stage(
                            ttid,
                            self.transform_threads,
                            raw_pipe,
                            ab_pipe,
                            raw_state,
                            ab_state,
                            sides,
                            (_ki, self.kp // self.bk - 1, self.k // 16 % 4),
                        )
                ab_pipe.producer_tail(ab_state)
        if warp == 4:
            if leader:
                ra = mma.make_fragment_A(a)
                rb = mma.make_fragment_B(b)
                rb1 = (
                    mma.make_fragment_B(b1)
                    if cutlass.const_expr(self.dual_b and b1 is not None)
                    else None
                )
                state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.stages
                )
                cstate = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.accumulator_ring
                )
                for _tile_index in cutlass.range(
                    first_tile, tile_stop, tile_stride, unroll=1
                ):
                    mma_sfb = tsb
                    mma_sfb1 = tsb1
                    if cutlass.const_expr(self.bn % 128 == 64):
                        # Two N64 tiles share one prepared 128-row SFB chunk.
                        # The upper 64 rows start two Float32 TMEM columns past
                        # the unshifted scale base, as required by tcgen05. An
                        # odd N192 tile likewise starts 64 rows into the first
                        # of its two chunks, whose columns are adjacent.
                        tile = _tile_index
                        if cutlass.const_expr(bounds is not None):
                            assert bounds is not None
                            _, tile, _ = self._pooled_tile(pool, _tile_index)
                        _, ni = self._tile_position(tile, live_tiles)
                        offset = cutlass.Int32((ni % 2) * 2)
                        mma_sfb = cute.make_tensor(
                            cute.recast_ptr(
                                tmem + c_columns + sa_columns + offset,
                                dtype=self.scale_dtype,
                            ),
                            sb_layout,
                        )
                        if cutlass.const_expr(self.dual_b):
                            mma_sfb1 = cute.make_tensor(
                                cute.recast_ptr(
                                    tmem + c_columns + sa_columns + sb_columns + offset,
                                    dtype=self.scale_dtype,
                                ),
                                sb_layout,
                            )
                    c_pipe.producer_acquire(cstate)
                    # Overlapped slots alternate under one pipeline stage.
                    slot = (
                        cstate.count % 2
                        if cutlass.const_expr(self.accumulator_overlap != 0)
                        else cstate.index
                    )
                    tile_acc = cute.make_tensor(
                        tmem + slot * self.accumulator_pitch, c_layout
                    )
                    tile_acc1 = (
                        cute.make_tensor(
                            tmem + slot * self.accumulator_pitch + self.bn, c_layout
                        )
                        if cutlass.const_expr(self.dual_b)
                        else None
                    )
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    direct_mma_peek = self.direct_unfolded
                    peek_full = cutlass.Boolean(False)
                    if cutlass.const_expr(direct_mma_peek):
                        # An empty reduction has no operand stage to wait for.
                        if k_count > 0:
                            peek_full = ab_pipe.consumer_try_wait(state)
                    for _ki in cutlass.range(k_count, unroll=1):
                        if cutlass.const_expr(
                            self.paired_direct
                            or (
                                self.fused_scales
                                and self.sf_inplace
                                and sf_leader is not None
                            )
                        ):
                            # The peer CTA's transform or scale warps arrive on
                            # ``ab_pipe``'s full barrier at cluster scope.
                            mbar_wait_shared_cluster(
                                ab_pipe.producer_get_barrier(state), state.phase
                            )
                        else:
                            ab_pipe.consumer_wait(state, peek_full)
                        if cutlass.const_expr(
                            self.fused_scales and not self.sf_inplace
                        ):
                            assert sf_pipe is not None
                            if cutlass.const_expr(sf_leader is not None):
                                mbar_wait_shared_cluster(
                                    sf_pipe.producer_get_barrier(state), state.phase
                                )
                            else:
                                sf_pipe.consumer_wait(state)
                        _scale_copy(sa, tsa, state.index, self.group)
                        _scale_copy(sb, tsb, state.index, self.group)
                        for kk in cutlass.range_constexpr(self.bk // self.mma_k):
                            mma.set(tcgen05.Field.SFA, tsa[None, None, kk].iterator)
                            mma.set(tcgen05.Field.SFB, mma_sfb[None, None, kk].iterator)
                            cute.gemm(
                                mma,
                                tile_acc,
                                ra[None, None, kk, state.index],
                                rb[None, None, kk, state.index],
                                tile_acc,
                            )
                            if cutlass.const_expr(self.dual_b):
                                assert (
                                    mma_sfb1 is not None
                                    and tile_acc1 is not None
                                    and rb1 is not None
                                )
                                if cutlass.const_expr(kk == 0):
                                    assert sb1 is not None and tsb1 is not None
                                    _scale_copy(sb1, tsb1, state.index, self.group)
                                mma.set(
                                    tcgen05.Field.SFB,
                                    mma_sfb1[None, None, kk].iterator,
                                )
                                cute.gemm(
                                    mma,
                                    tile_acc1,
                                    ra[None, None, kk, state.index],
                                    rb1[None, None, kk, state.index],
                                    tile_acc1,
                                )
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipe.consumer_release(state)
                        if cutlass.const_expr(
                            self.fused_scales and not self.sf_inplace
                        ):
                            assert sf_pipe is not None
                            sf_pipe.consumer_release(state)
                        state.advance()
                        if cutlass.const_expr(direct_mma_peek):
                            peek_full = cutlass.Boolean(True)
                            if _ki + 1 < k_count:
                                peek_full = ab_pipe.consumer_try_wait(state)
                    c_pipe.producer_commit(cstate)
                    cstate.advance()
                c_pipe.producer_tail(cstate)
        if cutlass.const_expr(self.fused_scales):
            assert sf_pipe is not None and bounds is None
            if warp == 6:
                lane = tid % 32
                if cutlass.const_expr(self.pdl and not self.sf_tma):
                    # This warp reads the packed scales from global memory
                    # (with sf_tma they arrive through warp 5's TMA, behind
                    # its wait).
                    cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(not self.sf_tma):
                    raw_sa = cute.recast_ptr(sa_tma.iterator, dtype=cutlass.Int32)
                    raw_sb = cute.recast_ptr(sb_tma.iterator, dtype=cutlass.Int32)
                else:
                    raw_sa, raw_sb = None, None
                dst_sa = cute.recast_ptr(sap, dtype=cutlass.Int32)
                dst_sb = cute.recast_ptr(sbp, dtype=cutlass.Int32)
                state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.stages
                )
                if cutlass.const_expr(self.sf_tma):
                    raw_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Consumer, self.stages
                    )
                else:
                    raw_state = None
                for tile_index in cutlass.range(
                    first_tile, self.tile_count, tile_stride, unroll=1
                ):
                    mi = tile_index // self.n_tiles
                    ni = tile_index % self.n_tiles
                    m_start = (
                        mi * self.logical_m_per_cta * self.cluster_m
                        + v * self.logical_m_per_cta
                    )
                    n_start = (
                        (ni // 2 * 128)
                        if cutlass.const_expr(self.bn == 64)
                        else ni * self.bn
                    )
                    for ki in cutlass.range(self.kp // self.bk, unroll=1):
                        sf_pipe.producer_acquire(state)
                        if cutlass.const_expr(self.sf_tma):
                            assert raw_state is not None
                            if cutlass.const_expr(self.sf_inplace):
                                assert raw_sf_full is not None
                                raw_sf_full.wait(raw_state.index, raw_state.phase)
                            else:
                                assert raw_sf_pipe is not None
                                raw_sf_pipe.consumer_wait(raw_state)
                        if cutlass.const_expr(self.sf_inplace):
                            assert raw_sa_words is not None and raw_sb_words is not None
                            _transpose_sf_stage_inplace(
                                raw_sa_words,
                                raw_sb_words,
                                state.index,
                                ki,
                                m_start,
                                n_start,
                                self.m,
                                self.n,
                                self.k,
                                self.bk,
                                self.sf_n_chunks,
                                self.logical_m_per_cta,
                            )
                        else:
                            for chunk in cutlass.range_constexpr(self.bk // 128):
                                word_k = ki * (self.bk // 128) + chunk
                                for segment in cutlass.range_constexpr(4):
                                    row = lane + segment * 32
                                    gm = m_start + row
                                    value = cutlass.Int32(0)
                                    if (
                                        gm < self.m
                                        and row < self.logical_m_per_cta
                                        and word_k < (self.k + 127) // 128
                                    ):
                                        if cutlass.const_expr(self.sf_tma):
                                            assert raw_sa_words is not None
                                            value = raw_sa_words[
                                                state.index * (128 * (self.bk // 128))
                                                + chunk * 128
                                                + row
                                            ]
                                        else:
                                            assert raw_sa is not None
                                            value = raw_sa[
                                                cutlass.Int64(gm)
                                                * self.lhs_scale_row_stride
                                                + cutlass.Int64(word_k)
                                                * self.lhs_scale_column_stride
                                            ]
                                    if cutlass.const_expr(self.k % 128 != 0):
                                        if word_k == self.k // 128:
                                            value = value & (
                                                (1 << ((self.k % 128) // 32 * 8)) - 1
                                            )
                                    dst_sa[
                                        state.index * (128 * (self.bk // 128))
                                        + chunk * 128
                                        + lane * 4
                                        + segment
                                    ] = value
                                for n_chunk in cutlass.range_constexpr(
                                    self.sf_n_chunks
                                ):
                                    for segment in cutlass.range_constexpr(4):
                                        row = lane + segment * 32
                                        gn = n_start + n_chunk * 128 + row
                                        value = cutlass.Int32(0)
                                        if (
                                            gn < self.n
                                            and word_k < (self.k + 127) // 128
                                        ):
                                            if cutlass.const_expr(self.sf_tma):
                                                assert raw_sb_words is not None
                                                value = raw_sb_words[
                                                    state.index
                                                    * (
                                                        128
                                                        * self.sf_n_chunks
                                                        * (self.bk // 128)
                                                    )
                                                    + chunk * (128 * self.sf_n_chunks)
                                                    + n_chunk * 128
                                                    + row
                                                ]
                                            else:
                                                assert raw_sb is not None
                                                value = raw_sb[
                                                    cutlass.Int64(gn)
                                                    * self.rhs_scale_row_stride
                                                    + cutlass.Int64(word_k)
                                                    * self.rhs_scale_column_stride
                                                ]
                                        if cutlass.const_expr(self.k % 128 != 0):
                                            if word_k == self.k // 128:
                                                value = value & (
                                                    (1 << ((self.k % 128) // 32 * 8))
                                                    - 1
                                                )
                                        dst_sb[
                                            state.index
                                            * (
                                                128
                                                * (self.bk // 128)
                                                * self.sf_n_chunks
                                            )
                                            + n_chunk * (128 * (self.bk // 128))
                                            + chunk * 128
                                            + lane * 4
                                            + segment
                                        ] = value
                        if cutlass.const_expr(sf_leader is not None):
                            fence_release_shared_cluster()
                        else:
                            cute.arch.fence_view_async_shared()
                        if cutlass.const_expr(self.sf_tma and not self.sf_inplace):
                            assert raw_sf_pipe is not None and raw_state is not None
                            raw_sf_pipe.consumer_release(raw_state)
                        if cutlass.const_expr(sf_leader is not None):
                            mbar_arrive_relaxed_cluster(
                                sf_pipe.producer_get_barrier(state), sf_leader
                            )
                        else:
                            sf_pipe.producer_commit(state)
                        state.advance()
                        if cutlass.const_expr(self.sf_tma):
                            assert raw_state is not None
                            raw_state.advance()
                sf_pipe.producer_tail(state.clone())
        # Epilogue team ``t > 0`` is the four warps from ``first + 4 (t - 1)``.
        # A warp reads the accumulator rows of its index modulo four, so
        # inside a team the thread index below is that row: the drain code is
        # the first team's, on other column chunks.
        first = self.consumer_threads // 32 - 4 * (self.epilogue_teams - 1)
        drain_warp = (
            cutlass.Uint32(warp - 4) >= cutlass.Uint32(first - 4)
            if cutlass.const_expr(self.epilogue_teams > 1)
            else warp < 4
        )
        if cutlass.const_expr(self.epilogue_teams > 1 and self.companion is not None):
            # The companion warps come after the last team.
            drain_warp = drain_warp and warp < self.consumer_threads // 32
        team = (
            (max(warp - first, -4) + 4) // 4
            if cutlass.const_expr(self.epilogue_teams > 1)
            else 0
        )
        tid = (
            (warp % 4) * 32 + tid % 32
            if cutlass.const_expr(self.epilogue_teams > 1)
            else tid
        )
        if drain_warp:
            epi_barrier = pipeline.NamedBarrier(barrier_id=2 + team, num_threads=128)
            # What the registers narrow to and shared memory stages: the
            # result itself, except that a gate stages its rounded BF16 pairs
            # whatever it stores (BF16, or the unrounded FP32 product).
            stage_type = output.element_type
            if cutlass.const_expr(self.gated_columns != 0):
                assert self.round_dtypes == (cutlass.BFloat16,)
                assert output.element_type in (
                    (cutlass.Float8E4M3FN,)
                    if self.window_program is not None
                    else (cutlass.BFloat16, cutlass.Float32)
                )
                stage_type = cutlass.BFloat16
            float_gate = cutlass.const_expr(
                self.gated_columns != 0 and output.element_type == cutlass.Float32
            )
            assert not (float_gate and self.gated_lane_pairs)
            if cutlass.const_expr(self.tma_output):
                assert isinstance(d_layout, cute.ComposedLayout)
                assert d_atom is not None and cp is not None
                shared_d = cute.make_tensor(
                    cute.recast_ptr(cp, d_layout.inner, dtype=output.element_type),
                    d_layout.outer,
                )
                shared_c = shared_d[None, None, 0]
                store_pipe = pipeline.PipelineTmaStore.create(
                    num_stages=self.output_stages,
                    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                )
                store_buffer = cutlass.Int32(0)
                if warp == 0:
                    cpasync.prefetch_descriptor(d_atom)
            elif cutlass.const_expr(self.window_program is not None):
                # A window program stores from the registers: no staging.
                shared_d, store_pipe, store_buffer = None, None, None
                shared_c = None
            else:
                assert cp is not None
                shared_d, store_pipe, store_buffer = None, None, None
                cl = cute.make_composed_layout(
                    cute.make_swizzle(3, 3, 3),
                    0,
                    cute.make_layout((128, self.epi_n), stride=(self.epi_n, 1)),
                )
                # Each team stages its own chunk.
                shared_c = cute.make_tensor(
                    cp + cute.assume(team * (128 * self.epi_n), divby=128)
                    if cutlass.const_expr(self.epilogue_teams > 1)
                    else cp,
                    cl,
                )
            c_tiles = cute.local_tile(
                transform_partitioned_tensor_layout(acc), (128, self.epi_n), (0, None)
            )
            atom = blackwell_helpers.get_tmem_load_op(
                (128, self.bn, self.bk),
                LayoutEnum.ROW_MAJOR,
                stage_type,
                cutlass.Float32,
                (128, self.epi_n),
                self.cluster_m == 2,
            )
            copy = tcgen05.make_tmem_copy(atom, c_tiles[None, None, 0])
            # The 128 epilogue lanes each hold one validated row route for this
            # tile. The same warp subgroup owns every column packet of that
            # row in every strip, so it can reuse the witness without shared
            # memory or rereading the mutable map inside the packet loop.
            share_routes = cutlass.const_expr(
                self.warp_route
                and len(placement) != 0
                and self.logical_m_per_cta == 128
                # Each CTA stages its own 128 rows. Both the witness and store
                # add m_start, which includes the physical CTA's row origin.
                and (self.cluster_m == 1 or self.paired_batch)
                and self.epi_n in (32, 64)
                and self.bn % self.epi_n == 0
            )
            requested_pair = cutlass.const_expr(
                self.gated_lane_pairs
                and output_pointer.alignment >= 16
                and self.epi_n in (32, 64)
                and self.logical_m_per_cta == 128
            )
            owned_rows = cutlass.const_expr(
                (self.reuse_row_scale or requested_pair)
                and len(output_scales) == 2
                and _registers_own_full_rows(copy, self.epi_n)
            )
            one_row_per_lane = cutlass.const_expr(self.reuse_row_scale and owned_rows)
            # A global load that follows this warp's stores waits for them:
            # the two multipliers of every chunk after the first, and the
            # next tile's route. Issue the shared loads during the multiply.
            # Without multipliers only the route and its owner are needed.
            tile_loads = cutlass.const_expr(
                self.row_scale_per_tile
                and (one_row_per_lane or (share_routes and len(output_scales) == 0))
            )
            lane_pair_store = cutlass.const_expr(requested_pair and owned_rows)
            # A window program runs where a lane holds its row of a chunk.
            window_store = cutlass.const_expr(self.window_program is not None)
            # With a team for every chunk of the tile, the whole tile is in
            # registers once each lane has loaded its chunk: the accumulator
            # goes back before the chunk is rounded, gated or stored, and
            # the next tile's contraction runs under that work.
            early_release = cutlass.const_expr(
                accumulator_frees_at_load(
                    self.direct_mxfp8, self.bn, self.epi_n, self.epilogue_teams
                )
            )
            assert not window_store or _registers_own_full_rows(copy, self.epi_n)
            thread = copy.get_slice(tid)
            # The TMEM layout fixes these coordinates: the logical (row,
            # column) each register of this thread's fragment holds.
            coords = cute.make_identity_tensor((128, self.epi_n))
            fragment_coords = thread.partition_D(coords)
            if cutlass.const_expr(window_store):
                # A window program stages nothing: it has only the fragment.
                destination = None
                fragment = fragment_coords.shape
            else:
                destination = thread.partition_D(shared_c)
                fragment = destination.shape
            regs = cute.make_rmem_tensor(fragment, cutlass.Float32)
            regs1 = (
                cute.make_rmem_tensor(fragment, cutlass.Float32)
                if cutlass.const_expr(self.dual_b)
                else None
            )
            # On dual-B with overlapping accumulator slots (e.g. NVFP4 e=32/16,
            # MXFP4 e=16), only ONE of the two accumulators occupies the shared
            # TMEM columns (acc_u for slot 0, acc_g for slot 1). Pre-reading
            # those 1-2 overlapped chunks at step 0 lets c_pipe release before
            # running any epilogue math or TMA store.
            dual_b_ov_prefetch = cutlass.const_expr(
                self.dual_b
                and self.accumulator_overlap > 0
                and self.shared_chunks in (2, 3)
                and self.epilogue_teams == 1
                and not self.prefetch_output_registers
                and not early_release
            )
            regs_ov1 = (
                cute.make_rmem_tensor(fragment, cutlass.Float32)
                if cutlass.const_expr(dual_b_ov_prefetch)
                else None
            )
            regs_ov2 = (
                cute.make_rmem_tensor(fragment, cutlass.Float32)
                if cutlass.const_expr(dual_b_ov_prefetch and self.shared_chunks == 3)
                else None
            )
            narrowed = cute.make_rmem_tensor(fragment, stage_type)
            if cutlass.const_expr(self.prefetch_output_registers):
                full_regs = cute.make_rmem_tensor(
                    (*fragment, self.bn // self.epi_n), cutlass.Float32
                )
            else:
                full_regs = None
            store_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), stage_type, num_bits_per_copy=128
            )
            if cutlass.const_expr(float_gate):
                float_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128
                )
            else:
                float_atom = None
            if cutlass.const_expr(self.tma_output):
                assert shared_d is not None
                r2s_atom = blackwell_helpers.get_smem_store_op(
                    LayoutEnum.ROW_MAJOR, output.element_type, cutlass.Float32, copy
                )
                r2s_copy = cute.make_tiled_copy_D(r2s_atom, copy)
                r2s_thread = r2s_copy.get_slice(tid)
                r2s_target = r2s_thread.partition_D(shared_d)
                r2s_source = r2s_copy.retile(narrowed)
            else:
                r2s_copy, r2s_source, r2s_target = None, None, None
            cstate = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.accumulator_ring
            )
            release_step = (
                _shared_release_step(team, self.epilogue_teams, self.shared_chunks)
                if cutlass.const_expr(self.accumulator_overlap != 0)
                else None
            )
            for tile_index in cutlass.range(
                first_tile, tile_stop, tile_stride, unroll=1
            ):
                tile = tile_index
                tile_batch, tile_live = batch_index, live_m
                tile_scales = output_scales
                tile_output, tile_codes = output, codes
                if cutlass.const_expr(bounds is not None):
                    assert bounds is not None
                    tile_batch, tile, tile_live = self._pooled_tile(pool, tile_index)
                    if cutlass.const_expr(len(pool_scales) == 2):
                        tile_scales = (
                            pool_scales[0][tile_batch, None],
                            cute.domain_offset((tile_batch,), pool_scales[1]),
                        )
                    if cutlass.const_expr(window_store):
                        tile_output = cast(
                            "cute.Tensor",
                            pool_output[cutlass.Int64(tile_batch), None, None],
                        )
                        tile_codes = cast(
                            "cute.Tensor",
                            window_codes[0][cutlass.Int64(tile_batch), None],
                        )
                mi, ni = self._tile_position(tile, live_tiles)
                m_start = (
                    mi * self.logical_m_per_cta * self.cluster_m
                    + v * self.logical_m_per_cta
                )
                n_start = ni * self.bn
                if cutlass.const_expr(self.tma_output):
                    assert d_tma is not None and d_atom is not None
                    assert shared_d is not None
                    # Apply the CTA origin before tiling: a single row tile
                    # has zero grid stride and would discard the second CTA's
                    # out-of-bounds row origin, aliasing the first CTA's output.
                    output_tile = cute.local_tile(
                        cute.domain_offset((m_start, n_start), d_tma),
                        (128, self.bn),
                        (0, 0),
                    )
                    output_chunks = cute.local_tile(
                        output_tile, (128, self.epi_n), (0, None)
                    )
                    tma_shared, tma_global = cpasync.tma_partition(
                        d_atom,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(shared_d, 0, 2),
                        cute.group_modes(output_chunks, 0, 2),
                    )
                else:
                    tma_shared, tma_global = None, None
                if cutlass.const_expr(not tile_loads):
                    c_pipe.consumer_wait(cstate)
                row_code = cutlass.Int32(-1)
                if cutlass.const_expr(share_routes):
                    assert tile_batch is not None
                    lanes_per_row = self.epi_n // 8
                    route_row = m_start + _route_witness_row(tid, lanes_per_row)
                    if route_row < tile_live:
                        row_code = self._checked_row_code(
                            placement, tile_batch, route_row
                        )
                tile_post, tile_factor = cutlass.Float32(0), cutlass.Float32(0)
                if cutlass.const_expr(tile_loads):
                    if cutlass.const_expr(one_row_per_lane):
                        tile_post = tile_scales[1][0]
                        if m_start + tid < tile_live:
                            tile_factor = tile_scales[0][m_start + tid]
                    c_pipe.consumer_wait(cstate)
                slot = (
                    cstate.count % 2
                    if cutlass.const_expr(self.accumulator_overlap != 0)
                    else cstate.index
                )
                current_acc = cute.make_tensor(
                    tmem + slot * self.accumulator_pitch, c_layout
                )
                current_c_tiles = cute.local_tile(
                    transform_partitioned_tensor_layout(current_acc),
                    (128, self.epi_n),
                    (0, None),
                )
                if cutlass.const_expr(self.dual_b):
                    current_acc1 = cute.make_tensor(
                        tmem + slot * self.accumulator_pitch + self.bn, c_layout
                    )
                    current_c_tiles1 = cute.local_tile(
                        transform_partitioned_tensor_layout(current_acc1),
                        (128, self.epi_n),
                        (0, None),
                    )
                else:
                    current_c_tiles1 = None
                if cutlass.const_expr(self.prefetch_output_registers):
                    assert full_regs is not None
                    for ni in cutlass.range_constexpr(self.bn // self.epi_n):
                        cute.copy(
                            copy,
                            thread.partition_S(current_c_tiles[None, None, ni]),
                            full_regs[None, None, None, ni],
                        )
                    cute.arch.fence_view_async_tmem_load()
                    c_pipe.consumer_release(cstate)
                chunks = (self.bn + self.epi_n - 1) // self.epi_n
                for step in cutlass.range(
                    team,
                    chunks,
                    self.epilogue_teams,
                    unroll_full=(
                        self.prefetch_output_registers or self.tma_output or self.dual_b
                    ),
                ):
                    # The first slot shares its last columns, the second its
                    # first: each is drained from its shared end.
                    ni = (
                        step + (1 - slot) * (chunks - 1 - 2 * step)
                        if cutlass.const_expr(self.accumulator_overlap != 0)
                        else step
                    )
                    if cutlass.const_expr(self.prefetch_output_registers):
                        assert full_regs is not None
                        rounded = full_regs[None, None, None, ni].load() * alpha
                    else:
                        if cutlass.const_expr(dual_b_ov_prefetch):
                            assert (
                                current_c_tiles1 is not None
                                and regs1 is not None
                                and regs_ov1 is not None
                            )
                            if step == 0:
                                cute.copy(
                                    copy,
                                    thread.partition_S(current_c_tiles[None, None, ni]),
                                    regs,
                                )
                                cute.copy(
                                    copy,
                                    thread.partition_S(
                                        current_c_tiles1[None, None, ni]
                                    ),
                                    regs1,
                                )
                                ni1 = 1 + (1 - slot) * (chunks - 3)
                                if slot == 0:
                                    cute.copy(
                                        copy,
                                        thread.partition_S(
                                            current_c_tiles1[None, None, ni1]
                                        ),
                                        regs_ov1,
                                    )
                                else:
                                    cute.copy(
                                        copy,
                                        thread.partition_S(
                                            current_c_tiles[None, None, ni1]
                                        ),
                                        regs_ov1,
                                    )
                                if cutlass.const_expr(self.shared_chunks == 3):
                                    assert regs_ov2 is not None
                                    ni2 = 2 + (1 - slot) * (chunks - 5)
                                    if slot == 0:
                                        cute.copy(
                                            copy,
                                            thread.partition_S(
                                                current_c_tiles1[None, None, ni2]
                                            ),
                                            regs_ov2,
                                        )
                                    else:
                                        cute.copy(
                                            copy,
                                            thread.partition_S(
                                                current_c_tiles[None, None, ni2]
                                            ),
                                            regs_ov2,
                                        )
                                cute.arch.fence_view_async_tmem_load()
                                c_pipe.consumer_release(cstate)
                            elif (
                                step == 1
                                or cutlass.const_expr(self.shared_chunks == 3)
                                and step == 2
                            ):
                                if slot == 0:
                                    cute.copy(
                                        copy,
                                        thread.partition_S(
                                            current_c_tiles[None, None, ni]
                                        ),
                                        regs,
                                    )
                                else:
                                    cute.copy(
                                        copy,
                                        thread.partition_S(
                                            current_c_tiles1[None, None, ni]
                                        ),
                                        regs1,
                                    )
                            else:
                                cute.copy(
                                    copy,
                                    thread.partition_S(current_c_tiles[None, None, ni]),
                                    regs,
                                )
                                cute.copy(
                                    copy,
                                    thread.partition_S(
                                        current_c_tiles1[None, None, ni]
                                    ),
                                    regs1,
                                )
                        else:
                            cute.copy(
                                copy,
                                thread.partition_S(current_c_tiles[None, None, ni]),
                                regs,
                            )
                            if cutlass.const_expr(self.dual_b):
                                assert (
                                    current_c_tiles1 is not None and regs1 is not None
                                )
                                cute.copy(
                                    copy,
                                    thread.partition_S(
                                        current_c_tiles1[None, None, ni]
                                    ),
                                    regs1,
                                )
                            if cutlass.const_expr(early_release):
                                # This team's only chunk of the tile.
                                cute.arch.fence_view_async_tmem_load()
                                c_pipe.consumer_release(cstate)
                            elif cutlass.const_expr(self.accumulator_overlap != 0):
                                # The shared columns are in the first chunks of
                                # the drain. A thread says the stage is free
                                # behind the last of them it reads, behind its
                                # first chunk when it reads none; the stage is
                                # free once every thread has said so. With a
                                # team for each shared chunk that is every
                                # thread's first chunk.
                                if step == release_step:
                                    cute.arch.fence_view_async_tmem_load()
                                    c_pipe.consumer_release(cstate)
                        if cutlass.const_expr(self.tma_output):
                            assert store_pipe is not None
                            if warp == 0:
                                with cute.arch.elect_one():
                                    store_pipe.producer_acquire()
                        if cutlass.const_expr(k_tiles is not None):
                            # No MMA wrote this accumulator: the sum is zero.
                            if k_count == 0:
                                regs.fill(cutlass.Float32(0.0))
                        if cutlass.const_expr(self.epilogue_fn is not None):
                            assert self.epilogue_fn is not None
                            if cutlass.const_expr(self.dual_b):
                                assert regs1 is not None
                                if cutlass.const_expr(dual_b_ov_prefetch):
                                    assert regs_ov1 is not None
                                    if step == 1:
                                        if slot == 0:
                                            regs1.store(regs_ov1.load())
                                        else:
                                            regs.store(regs_ov1.load())
                                    if cutlass.const_expr(self.shared_chunks == 3):
                                        assert regs_ov2 is not None
                                        if step == 2:
                                            if slot == 0:
                                                regs1.store(regs_ov2.load())
                                            else:
                                                regs.store(regs_ov2.load())
                                rounded = cast(
                                    "Any", self.epilogue_fn(regs.load(), regs1.load())
                                )
                            else:
                                rounded = cast("Any", self.epilogue_fn(regs.load()))
                        else:
                            rounded = regs.load() * alpha
                    if cutlass.const_expr(
                        self.epilogue_fn is None and len(output_scales) != 0
                    ):
                        assert (
                            not self.prefetch_output_registers
                            and len(output_scales) == 2
                        )
                        # Use the TMEM copy's actual per-thread accumulator coordinates;
                        # it may assign multiple logical rows to a lane.
                        row_scale, post_scale = tile_scales
                        if cutlass.const_expr(tile_loads):
                            # The staged stores below assign ``row`` under a
                            # condition; it has to hold a lane index here too.
                            row = m_start + tid
                            rounded = (regs.load() * tile_factor) * tile_post
                        elif cutlass.const_expr(one_row_per_lane):
                            post = post_scale[0]
                            row = m_start + tid
                            factor = cutlass.Float32(0)
                            if row < tile_live:
                                factor = row_scale[row]
                            rounded = (regs.load() * factor) * post
                        else:
                            post = post_scale[0]
                            for j in cutlass.range_constexpr(cute.size(regs)):
                                row = m_start + fragment_coords[j][0]
                                factor = cutlass.Float32(0)
                                if row < tile_live:
                                    factor = row_scale[row]
                                regs[j] = (regs[j] * factor) * post
                            rounded = regs.load()
                    if cutlass.const_expr(self.epilogue_fn is None):
                        for round_index in cutlass.range_constexpr(
                            len(self.round_dtypes)
                        ):
                            rounded = rounded.to(self.round_dtypes[round_index])
                    narrowed.store(rounded.to(stage_type))
                    if cutlass.const_expr(self.tma_output):
                        assert store_pipe is not None and store_buffer is not None
                        assert r2s_copy is not None and r2s_source is not None
                        assert r2s_target is not None
                        assert tma_shared is not None and tma_global is not None
                        if cutlass.const_expr(self.prefetch_output_registers):
                            if warp == 0:
                                with cute.arch.elect_one():
                                    store_pipe.producer_acquire()
                        epi_barrier.arrive_and_wait()
                        cute.copy(
                            r2s_copy,
                            r2s_source,
                            r2s_target[None, None, None, store_buffer],
                        )
                        cute.arch.fence_view_async_shared()
                        epi_barrier.arrive_and_wait()
                        if warp == 0:
                            with cute.arch.elect_one():
                                cute.copy(
                                    d_atom,
                                    tma_shared[None, store_buffer],
                                    tma_global[None, ni],
                                )
                                store_pipe.producer_commit()
                        store_buffer = (store_buffer + 1) % self.output_stages
                    elif cutlass.const_expr(lane_pair_store):
                        # A lane owns a full row. Exchange its odd/even packet with
                        # its neighbor so two lanes write one 32-byte global sector.
                        # Both lanes participate even when the last live row is odd.
                        parity = tid % 2
                        for pair in cutlass.range_constexpr(self.epi_n // 32):
                            values = cute.make_rmem_tensor(16, cutlass.BFloat16)
                            for j in cutlass.range_constexpr(16):
                                f = pair * 16 + j
                                gate = (f // self.gated_columns) * (
                                    2 * self.gated_columns
                                ) + f % self.gated_columns
                                x = narrowed[gate]
                                y = cutlass.Float32(narrowed[gate + self.gated_columns])
                                values[j] = self._paired_gate_value(x, y, window_codes)
                            packets = cute.recast_tensor(values, cutlass.Uint32)
                            even = cute.make_rmem_tensor(8, cutlass.BFloat16)
                            odd = cute.make_rmem_tensor(8, cutlass.BFloat16)
                            even_words = cute.recast_tensor(even, cutlass.Uint32)
                            odd_words = cute.recast_tensor(odd, cutlass.Uint32)
                            for word in cutlass.range_constexpr(4):
                                lo, hi = packets[word], packets[word + 4]
                                send = hi if parity == 0 else lo
                                received = cute.arch.shuffle_sync_bfly(send, 1)
                                even_words[word] = lo if parity == 0 else received
                                odd_words[word] = received if parity == 0 else hi
                            gn = (
                                (n_start + ni * self.epi_n) // 2
                                + pair * 16
                                + parity * 8
                            )
                            for which in cutlass.range_constexpr(2):
                                row = tid - parity + which
                                gm = m_start + row
                                if gm < tile_live and row < self.logical_m_per_cta:
                                    address = cutlass.Int64(gm) * output_strides[
                                        0
                                    ] + cutlass.Int64(gn)
                                    if cutlass.const_expr(bounds is not None):
                                        address = address + (
                                            cutlass.Int64(tile_batch) * pool_plane
                                        )
                                    dst = cute.make_tensor(
                                        output_pointer + cute.assume(address, divby=8),
                                        cute.make_layout(8),
                                    )
                                    if cutlass.const_expr(which == 0):
                                        cute.copy(store_atom, even, dst)
                                    else:
                                        cute.copy(store_atom, odd, dst)
                    elif cutlass.const_expr(window_store):
                        # The lane gates the pairs of its own row, quantizes
                        # the gated window and stores its bytes and its code:
                        # nothing is staged and no lane waits for another.
                        assert tile_codes is not None
                        if m_start + tid < tile_live:
                            store_gate_window(
                                self,
                                narrowed,
                                tile_output,
                                tile_codes,
                                m_start + tid,
                                (n_start + ni * self.epi_n) // self.epi_n,
                                window_codes[1:],
                            )
                    else:
                        assert shared_c is not None
                        cute.autovec_copy(narrowed, destination)
                        epi_barrier.arrive_and_wait()
                        if cutlass.const_expr(self.gated_columns != 0):
                            # The registers already hold both multipliers and
                            # the BF16 rounding of each component. Read the
                            # matching lanes of the two gate halves from shared
                            # memory.
                            for packet in cutlass.range_constexpr(self.epi_n // 16):
                                flat = (tid + packet * 128) * 8
                                row = flat // (self.epi_n // 2)
                                col = flat % (self.epi_n // 2)
                                gm = m_start + row
                                gn = (n_start + ni * self.epi_n) // 2 + col
                                if gm < tile_live and row < self.logical_m_per_cta:
                                    values = cute.make_rmem_tensor(
                                        cute.make_layout(8), cutlass.BFloat16
                                    )
                                    # An FP32 result leaves as two 16-byte halves.
                                    if cutlass.const_expr(float_gate):
                                        products = cute.make_rmem_tensor(
                                            cute.make_layout((4, 2), stride=(1, 4)),
                                            cutlass.Float32,
                                        )
                                    else:
                                        products = None
                                    # A packet of eight outputs needs exactly two
                                    # aligned octets of already-rounded BF16. The
                                    # (3,3,3) shared swizzle preserves the low three
                                    # bits of each address, so each octet is contiguous.
                                    panels = cute.make_rmem_tensor(
                                        cute.make_layout((8, 2), stride=(1, 8)),
                                        cutlass.BFloat16,
                                    )
                                    if cutlass.const_expr(self.gated_columns > 8):
                                        start = (col // self.gated_columns) * (
                                            2 * self.gated_columns
                                        ) + col % self.gated_columns
                                    else:
                                        start = 2 * col
                                    for panel in cutlass.range_constexpr(2):
                                        first = start + panel * max(
                                            8, self.gated_columns
                                        )
                                        physical = cute.crd2idx(
                                            (row, first), shared_c.layout
                                        )
                                        src = cute.make_tensor(
                                            shared_c.iterator
                                            + cute.assume(physical, divby=8),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(store_atom, src, panels[None, panel])
                                    for j in cutlass.range_constexpr(8):
                                        if cutlass.const_expr(self.gated_columns >= 8):
                                            x = panels[j, 0]
                                            y = cutlass.Float32(panels[j, 1])
                                        else:
                                            gate = (j // self.gated_columns) * (
                                                2 * self.gated_columns
                                            ) + j % self.gated_columns
                                            up = gate + self.gated_columns
                                            x = panels[gate % 8, gate // 8]
                                            y = cutlass.Float32(panels[up % 8, up // 8])
                                        if cutlass.const_expr(float_gate):
                                            assert products is not None
                                            products[j % 4, j // 4] = (
                                                self._paired_gate_product(
                                                    x, y, window_codes
                                                )
                                            )
                                        else:
                                            values[j] = self._paired_gate_value(
                                                x, y, window_codes
                                            )
                                    address = cutlass.Int64(gm) * output_strides[
                                        0
                                    ] + cutlass.Int64(gn)
                                    if cutlass.const_expr(bounds is not None):
                                        address = address + (
                                            cutlass.Int64(tile_batch) * pool_plane
                                        )
                                    if cutlass.const_expr(
                                        float_gate and output_pointer.alignment >= 16
                                    ):
                                        # Dense rows of a multiple of eight columns:
                                        # each half packet starts on 16 bytes.
                                        assert products is not None
                                        assert float_atom is not None
                                        for half in cutlass.range_constexpr(2):
                                            dst = cute.make_tensor(
                                                output_pointer
                                                + cute.assume(
                                                    address + 4 * half, divby=4
                                                ),
                                                cute.make_layout(4),
                                            )
                                            cute.copy(
                                                float_atom, products[None, half], dst
                                            )
                                    elif cutlass.const_expr(float_gate):
                                        assert products is not None
                                        plane_row = cutlass.Int64(gm)
                                        if cutlass.const_expr(bounds is not None):
                                            plane_row = plane_row + (
                                                cutlass.Int64(tile_batch) * self.m
                                            )
                                        for j in cutlass.range_constexpr(8):
                                            output[plane_row, cutlass.Int64(gn) + j] = (
                                                products[j % 4, j // 4]
                                            )
                                    elif cutlass.const_expr(
                                        output_pointer.alignment >= 16
                                    ):
                                        # The dense layout, tile origin and packet stride
                                        # put this complete eight-value output packet on 16 bytes.
                                        dst = cute.make_tensor(
                                            output_pointer
                                            + cute.assume(address, divby=8),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(store_atom, values, dst)
                                    else:
                                        plane_row = cutlass.Int64(gm)
                                        if cutlass.const_expr(bounds is not None):
                                            plane_row = plane_row + (
                                                cutlass.Int64(tile_batch) * self.m
                                            )
                                        for j in cutlass.range_constexpr(8):
                                            output[plane_row, cutlass.Int64(gn) + j] = (
                                                values[j]
                                            )
                        elif cutlass.const_expr(len(placement) != 0):
                            assert tile_batch is not None
                            if cutlass.const_expr(len(output_scales) == 0):
                                # No multiplier named a row before this loop:
                                # give its row a type the loop can carry.
                                row = cutlass.Int32(0)
                            for vi in cutlass.range(self.epi_n // 8, unroll=1):
                                flat = (tid + vi * 128) * 8
                                row = flat // self.epi_n
                                col = flat % self.epi_n
                                gm = m_start + row
                                gn = n_start + ni * self.epi_n + col
                                code = cutlass.Int32(-1)
                                if cutlass.const_expr(share_routes):
                                    # All lanes participate, including partial or empty tiles.
                                    src_lane = _route_witness_lane(
                                        tid, cutlass.Int32(vi), self.epi_n // 8
                                    )
                                    code = cute.arch.shuffle_sync(row_code, src_lane)
                                if (
                                    gm < tile_live
                                    and gn < self.n
                                    and row < self.logical_m_per_cta
                                    and ni * self.epi_n + col < self.bn
                                ):
                                    if cutlass.const_expr(not share_routes):
                                        self.store_owned_rows(
                                            shared_c,
                                            row,
                                            col,
                                            output,
                                            placement,
                                            tile_batch,
                                            gm,
                                            gn,
                                            store_atom,
                                        )
                                    elif code >= 0:
                                        self._store_checked_row(
                                            shared_c,
                                            row,
                                            col,
                                            output,
                                            placement,
                                            code,
                                            gn,
                                            store_atom,
                                        )
                        else:
                            for vi in cutlass.range_constexpr(self.epi_n // 8):
                                flat = (tid + vi * 128) * 8
                                row = flat // self.epi_n
                                col = flat % self.epi_n
                                gm = m_start + row
                                gn = n_start + ni * self.epi_n + col
                                if (
                                    gm < tile_live
                                    and gn < self.n
                                    and row < self.logical_m_per_cta
                                    and ni * self.epi_n + col < self.bn
                                ):
                                    address = (
                                        cutlass.Int64(gm) * output_strides[0]
                                        + cutlass.Int64(gn) * output_strides[1]
                                    )
                                    # Whether the packet's eight elements
                                    # are the destination's: always, but for
                                    # a row behind a device offset.
                                    inside = True
                                    if cutlass.const_expr(row_origin is not None):
                                        assert flat_elements is not None
                                        address = address + row_origin
                                        inside = flat_store_inside(
                                            address, 8, flat_elements
                                        )
                                    if cutlass.const_expr(bounds is not None):
                                        address = address + (
                                            cutlass.Int64(tile_batch) * pool_plane
                                        )
                                    if (
                                        cutlass.const_expr(
                                            output_pointer.alignment >= 16
                                        )
                                        and gn + 7 < self.n
                                        and ni * self.epi_n + col + 7 < self.bn
                                        and address % 8 == 0
                                        and output_strides[1] == 1
                                        and inside
                                    ):
                                        src = cute.make_tensor(
                                            shared_c.iterator
                                            + cute.assume(
                                                cute.crd2idx(
                                                    (row, col), shared_c.layout
                                                ),
                                                divby=8,
                                            ),
                                            cute.make_layout(8),
                                        )
                                        dst = cute.make_tensor(
                                            output_pointer
                                            + cute.assume(address, divby=8),
                                            cute.make_layout(8),
                                        )
                                        cute.copy(store_atom, src, dst)
                                    else:
                                        plane_row = cutlass.Int64(gm)
                                        if cutlass.const_expr(bounds is not None):
                                            plane_row = plane_row + (
                                                cutlass.Int64(tile_batch) * self.m
                                            )
                                        for tail in cutlass.range_constexpr(8):
                                            if (
                                                gn + tail < self.n
                                                and ni * self.epi_n + col + tail
                                                < self.bn
                                            ):
                                                if cutlass.const_expr(
                                                    row_origin is not None
                                                ):
                                                    # Row 0 and a column past
                                                    # the row: the address,
                                                    # where the destination
                                                    # holds it.
                                                    assert flat_elements is not None
                                                    if flat_store_inside(
                                                        address + tail,
                                                        1,
                                                        flat_elements,
                                                    ):
                                                        output[0, address + tail] = (
                                                            shared_c[row, col + tail]
                                                        )
                                                else:
                                                    output[
                                                        plane_row,
                                                        cutlass.Int64(gn) + tail,
                                                    ] = shared_c[row, col + tail]
                        epi_barrier.arrive_and_wait()
                if cutlass.const_expr(
                    not self.prefetch_output_registers
                    and not early_release
                    and self.accumulator_overlap == 0
                ):
                    cute.arch.fence_view_async_tmem_load()
                    c_pipe.consumer_release(cstate)
                cstate.advance()
            if cutlass.const_expr(self.tma_output):
                assert store_pipe is not None
                if warp == 0:
                    with cute.arch.elect_one():
                        store_pipe.producer_tail()
                epi_barrier.arrive_and_wait()
            if cutlass.const_expr(len(placement) != 0):
                # Either destination may be memory another device reads once
                # a later kernel publishes the rows. Order each writer's
                # stores at system scope once, also for a partly live tile.
                cute.arch.fence_acq_rel_sys()
        if cutlass.const_expr(self.companion is not None):
            # The companion warps had no part above. They depend on no tile
            # of this CTA and its tiles on rows any CTA may write, so the
            # role ends on its own; the block then meets as before.
            self._companion_role(companion)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.cluster_m == 2):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        allocator.relinquish_alloc_permit()
        allocator.free(tmem)
