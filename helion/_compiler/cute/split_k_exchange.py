"""Trace-time helpers of the tcgen05 split-K partial exchange.

``tcgen05_split_k`` runs each output tile's K loop on ``S`` CTAs. On the flat
grid every CTA stores its fp32 partial accumulator to a launcher-owned
workspace slab, takes a ticket on the tile's arrival counter, and the last
arriver adds the other partials back into its TMEM accumulator before the
unchanged epilogue runs (``render_split_k_exchange``); the TMEM write-back
needs the ``tcgen05.st`` mirror of the epilogue's ``tcgen05.ld`` atom, which
this module derives from the load atom at trace time (the generated code calls
it inside the kernel body).  The persistent split's units publish their slabs
to the tile's last split, which adds them in its store
(``render_split_k_exchange_persistent``, ``render_split_k_store_addend``).
"""

from __future__ import annotations

import ast
import dataclasses
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from ... import exc
from ...language import _tracing_ops
from ...language import atomic_ops
from ...language import barrier
from ...language import device_print
from ...language import distributed_ops
from ...language import inline_asm_ops
from ...language import memory_ops
from ..ast_extension import statement_from_string

if TYPE_CHECKING:
    from collections.abc import Collection

    import cutlass.cute as cute

    from ..device_function import DeviceFunction
    from .tcgen05_epilogue_rounds import Tcgen05EpilogueRoundNames

# ``tcgen05.ld`` op class -> its ``tcgen05.st`` mirror (same datapath shape).
_STORE_OP_NAMES: dict[str, str] = {
    "Ld16x64bOp": "St16x64bOp",
    "Ld16x128bOp": "St16x128bOp",
    "Ld16x256bOp": "St16x256bOp",
    "Ld16x32bx2Op": "St16x32bx2Op",
    "Ld32x32bOp": "St32x32bOp",
}


def tmem_store_atom(load_atom: cute.CopyAtom) -> cute.CopyAtom:
    """The ``tcgen05.st`` copy atom mirroring a ``tcgen05.ld`` epilogue atom
    (same shape op and repetition, so the per-thread register fragment of the
    load partition is exactly the store partition's source)."""
    # Imported here: the renderers below run on hosts without the CuTe DSL.
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import tcgen05

    op = load_atom.op
    store_op = getattr(tcgen05, _STORE_OP_NAMES[type(op).__name__])
    return cute.make_copy_atom(store_op(cast("Any", op).repeat), cutlass.Float32)


def split_k_partition(k_tiles: int, splits: int) -> tuple[int, int]:
    """``(quotient, remainder)`` of the balanced K-tile partition: split ``s``
    owns tiles ``[s * q + min(s, r), (s + 1) * q + min(s + 1, r))``, so every
    split gets at least one tile when ``splits <= k_tiles``."""
    return divmod(k_tiles, splits)


def render_split_k_prologue(
    *,
    splits: int,
    k_tiles: int,
    bk: int,
    k_size: int,
    idx: str,
    tile: str,
    tile_begin: str,
    tile_end: str,
    k_begin: str,
    k_end: str,
) -> list[str]:
    """Per-CTA split index and K range of a ``tcgen05_split_k`` launch (the
    flat grid holds ``splits`` consecutive CTAs per output tile)."""
    quotient, remainder = split_k_partition(k_tiles, splits)
    return [
        f"{idx} = cutlass.Int32(cute.arch.block_idx()[0]) % cutlass.Int32({splits})",
        f"{tile} = cutlass.Int32(cute.arch.block_idx()[0]) // cutlass.Int32({splits})",
        f"{tile_begin} = {idx} * cutlass.Int32({quotient}) + cutlass.min({idx}, cutlass.Int32({remainder}))",
        f"{tile_end} = ({idx} + cutlass.Int32(1)) * cutlass.Int32({quotient}) + cutlass.min({idx} + cutlass.Int32(1), cutlass.Int32({remainder}))",
        f"{k_begin} = {tile_begin} * cutlass.Int32({bk})",
        f"{k_end} = cutlass.min({tile_end} * cutlass.Int32({bk}), cutlass.Int32({k_size}))",
    ]


def render_split_k_exchange(
    *,
    splits: int,
    tiles: int,
    bm: int,
    bn: int,
    bk: int,
    epi_threads: int,
    c_layout: str,
    c_dtype: str,
    barrier_id: int,
    workspace: str,
    idx: str,
    tile: str,
    last: str,
    flag: str,
    epi_active: str,
    epi_tidx: str,
    thr_mma: str,
    epi_acc_frag_base: str,
    epi_tile: str,
    epilogue_rest_mode: str,
    acc_pipeline: str,
    acc_consumer_state: str,
) -> str:
    """The partial exchange of a ``tcgen05_split_k`` output tile, emitted
    between the K loop and the epilogue of the flat one-CTA pipeline.

    Every split's epilogue warps copy the accumulator out of TMEM subtile by
    subtile and store it to the CTA's fp32 slab of the launcher-owned
    workspace, laid out per subtile as ``[vector][thread]`` so a warp's
    16-byte stores and loads cover 512 contiguous bytes. After a gpu-scope
    release fence and an epilogue-warp barrier, thread 0 takes a ticket on
    the tile's arrival counter (``atom.add.acq_rel.gpu``). The counter only
    grows across launches: the knob admits power-of-two split counts, so the
    ticket's low bits count this launch's arrivals and every launch starts a
    fresh period without a reset. The last arriver sums every
    split's slab (its own included, so the sum order is fixed) in groups of
    four independent vector loads and writes the total back into its TMEM
    accumulator through the mirrored ``tcgen05.st`` atom; every other split
    releases the accumulator stage and skips the epilogue (the store codegen
    wraps it in ``if <last>``).
    """
    if splits & (splits - 1):
        raise exc.BackendUnsupported(
            "cute", f"tcgen05_split_k={splits} is not a power of two"
        )
    p = "tcgen05_sk"
    tile_elems = bm * bn
    group = 4
    if (bm * bn) % (4 * epi_threads):
        # The slab is exchanged as 16-byte vectors of four fp32 values per
        # epilogue thread; the ``(4, frag // 4)`` views would drop a remainder.
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05_split_k exchanges 16-byte vectors: the output tile must "
            "hold a multiple of four fp32 values per epilogue thread",
        )
    lines: list[str] = []
    emit = lines.append
    emit(f"{tile}_elems = cutlass.Int64({tile_elems})")
    emit(f"if {epi_active}:")
    emit(f"    {acc_pipeline}.consumer_wait({acc_consumer_state})")
    emit(
        f"    {p}_tAcc = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({epi_acc_frag_base})"
    )
    emit(
        f"    {p}_slab = {workspace} + cutlass.Int64({tile} * cutlass.Int32({splits}) + {idx}) * {tile}_elems * cutlass.Int64(4)"
    )
    emit(
        f"    {p}_gC = cute.make_tensor(cute.make_ptr(cutlass.Float32, {p}_slab, cute.AddressSpace.gmem, assumed_align=16), "
        f"cute.make_layout(({bm}, {bn}), stride=({bn}, 1)))"
    )
    emit(
        f"    {p}_tCgC = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({thr_mma}.partition_C({p}_gC))"
    )
    emit(
        f"    {p}_tCgC_planned = cute.make_tensor({p}_tCgC.iterator, cute.append(cute.append(cute.append({p}_tCgC.layout, {epilogue_rest_mode}), {epilogue_rest_mode}), {epilogue_rest_mode}))"
    )
    # The CUTLASS helper's body, kept inline so the load atom is at hand for
    # the mirrored store atom below.
    emit(
        f"    {p}_ld_atom = cutlass.utils.blackwell_helpers.get_tmem_load_op(({bm}, {bn}, {bk}), {c_layout}, {c_dtype}, cutlass.Float32, {epi_tile}, False)"
    )
    emit(f"    {p}_tAcc_epi = cute.flat_divide({p}_tAcc, {epi_tile})")
    emit(
        f"    {p}_t2r = cute.nvgpu.tcgen05.make_tmem_copy({p}_ld_atom, {p}_tAcc_epi[(None, None, 0, 0, 0)])"
    )
    emit(f"    {p}_thr_t2r = {p}_t2r.get_slice({epi_tidx})")
    emit(f"    {p}_tTR_tAcc_all = {p}_thr_t2r.partition_S({p}_tAcc_epi)")
    emit(f"    {p}_tCgC_epi = cute.flat_divide({p}_tCgC_planned, {epi_tile})")
    emit(f"    {p}_tTR_gC = {p}_thr_t2r.partition_D({p}_tCgC_epi)")
    emit(
        f"    {p}_tTR_rAcc = cute.make_rmem_tensor({p}_tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, cutlass.Float32)"
    )
    emit(
        f"    {p}_tTR_tAcc_stage = {p}_tTR_tAcc_all[None, None, None, None, None, {acc_consumer_state}.index]"
    )
    emit(
        f"    {p}_tTR_tAcc = cute.group_modes({p}_tTR_tAcc_stage, 3, cute.rank({p}_tTR_tAcc_stage))"
    )
    emit(
        f"    {p}_subtiles = cutlass.const_expr(cute.size({p}_tTR_tAcc.shape, mode=[3]))"
    )
    emit(f"    {p}_frag = cutlass.const_expr(cute.size({p}_tTR_rAcc))")
    # Per subtile the slab holds ``epi_threads * frag`` floats as
    # ``[vector j][thread t]`` 16-byte chunks.
    emit(
        f"    {p}_frag_layout = cute.make_layout((4, {p}_frag // 4), stride=(1, {4 * epi_threads}))"
    )
    emit(
        f"    {p}_rfrag = cute.make_tensor({p}_tTR_rAcc.iterator, cute.make_layout((4, {p}_frag // 4)))"
    )
    emit(f"    for _{p}_sub in cutlass.range({p}_subtiles, unroll_full=True):")
    emit(
        f"        cute.copy({p}_t2r, {p}_tTR_tAcc[None, None, None, cutlass.Int32(_{p}_sub)], {p}_tTR_rAcc)"
    )
    emit(
        f"        {p}_off = cutlass.Int64(cutlass.Int32(_{p}_sub) * cutlass.Int32({epi_threads}) * cutlass.Int32({p}_frag) + {epi_tidx} * cutlass.Int32(4)) * cutlass.Int64(4)"
    )
    emit(
        f"        {p}_dst = cute.make_tensor(cute.make_ptr(cutlass.Float32, {p}_slab + {p}_off, cute.AddressSpace.gmem, assumed_align=16), {p}_frag_layout)"
    )
    emit(f"        cute.autovec_copy({p}_rfrag, {p}_dst)")
    emit("    cute.arch.fence_view_async_tmem_load()")
    emit("    cute.arch.fence_acq_rel_gpu()")
    emit(
        f"    {p}_bar = cutlass.pipeline.NamedBarrier(barrier_id={barrier_id}, num_threads={epi_threads})"
    )
    emit(f"    {p}_bar.arrive_and_wait()")
    emit(f"    if {epi_tidx} == cutlass.Int32(0):")
    emit(
        f"        {p}_counter = cute.make_ptr(cutlass.Int32, {workspace} + cutlass.Int64({tiles * splits * tile_elems * 4}) + cutlass.Int64({tile}) * cutlass.Int64(4), cute.AddressSpace.gmem, assumed_align=4)"
    )
    emit(
        f"        {p}_ticket = cute.arch.atomic_add({p}_counter, cutlass.Int32(1), sem='acq_rel', scope='gpu')"
    )
    emit(f"        {p}_arrival = {p}_ticket & cutlass.Int32({splits - 1})")
    emit(f"        {flag}[0] = {p}_arrival")
    emit(f"    {p}_bar.arrive_and_wait()")
    emit(f"    if {flag}[0] == cutlass.Int32({splits - 1}):")
    emit("        cute.arch.fence_acq_rel_gpu()")
    emit(f"        {p}_st_atom = _cute_tmem_store_atom({p}_ld_atom)")
    emit(
        f"        {p}_r2t = cute.nvgpu.tcgen05.make_tmem_copy({p}_st_atom, {p}_tAcc_epi[(None, None, 0, 0, 0)])"
    )
    emit(f"        {p}_thr_r2t = {p}_r2t.get_slice({epi_tidx})")
    emit(f"        {p}_tRT_tAcc_all = {p}_thr_r2t.partition_D({p}_tAcc_epi)")
    emit(
        f"        {p}_tRT_tAcc_stage = {p}_tRT_tAcc_all[None, None, None, None, None, {acc_consumer_state}.index]"
    )
    emit(
        f"        {p}_tRT_tAcc = cute.group_modes({p}_tRT_tAcc_stage, 3, cute.rank({p}_tRT_tAcc_stage))"
    )
    emit(
        f"        {p}_tRT_rAcc = cute.make_rmem_tensor({p}_tTR_rAcc.shape, cutlass.Float32)"
    )
    emit(
        f"        {p}_rsum = cute.make_tensor({p}_tRT_rAcc.iterator, cute.make_layout((4, {p}_frag // 4)))"
    )
    for j in range(min(group, splits)):
        emit(
            f"        {p}_tmp{j} = cute.make_rmem_tensor(cute.make_layout((4, {p}_frag // 4)), cutlass.Float32)"
        )
    emit(f"        for _{p}_sub in cutlass.range({p}_subtiles, unroll_full=True):")
    emit(
        f"            {p}_off = cutlass.Int64(cutlass.Int32(_{p}_sub) * cutlass.Int32({epi_threads}) * cutlass.Int32({p}_frag) + {epi_tidx} * cutlass.Int32(4)) * cutlass.Int64(4)"
    )
    for start in range(0, splits, group):
        count = min(group, splits - start)
        for j in range(count):
            emit(
                f"            {p}_src{j} = cute.make_tensor(cute.make_ptr(cutlass.Float32, {workspace} + cutlass.Int64({tile} * cutlass.Int32({splits}) + cutlass.Int32({start + j})) * {tile}_elems * cutlass.Int64(4) + {p}_off, cute.AddressSpace.gmem, assumed_align=16), {p}_frag_layout)"
            )
        for j in range(count):
            emit(f"            cute.autovec_copy({p}_src{j}, {p}_tmp{j})")
        for j in range(count):
            if start == 0 and j == 0:
                emit(f"            {p}_sum = {p}_tmp0.load()")
            else:
                emit(f"            {p}_sum = {p}_sum + {p}_tmp{j}.load()")
    emit(f"            {p}_rsum.store({p}_sum)")
    emit(
        f"            cute.copy({p}_r2t, {p}_tRT_rAcc, {p}_tRT_tAcc[None, None, None, cutlass.Int32(_{p}_sub)])"
    )
    emit("        cute.arch.fence_view_async_tmem_store()")
    emit("    else:")
    emit("        with cute.arch.elect_one():")
    emit(f"            {acc_pipeline}.consumer_release({acc_consumer_state})")
    emit("cute.arch.sync_threads()")
    emit(f"{last} = {flag}[0] == cutlass.Int32({splits - 1})")
    return "\n".join(lines) + "\n"


def render_split_k_prologue_persistent(
    *,
    splits: int,
    k_tiles: int,
    bk: int,
    k_size: int,
    split_coord: str,
    idx: str,
    tile_begin: str,
    tile_end: str,
    k_begin: str,
    k_end: str,
) -> list[str]:
    """Per-work-unit split index and K range of a persistent ``tcgen05_split_k``
    launch: the scheduler's split axis carries the split index
    (``split_coord``, a work tile coordinate), so every role recomputes the
    range for each unit it walks."""
    quotient, remainder = split_k_partition(k_tiles, splits)
    return [
        f"{idx} = cutlass.Int32({split_coord})",
        f"{tile_begin} = {idx} * cutlass.Int32({quotient}) + cutlass.min({idx}, cutlass.Int32({remainder}))",
        f"{tile_end} = ({idx} + cutlass.Int32(1)) * cutlass.Int32({quotient}) + cutlass.min({idx} + cutlass.Int32(1), cutlass.Int32({remainder}))",
        f"{k_begin} = {tile_begin} * cutlass.Int32({bk})",
        f"{k_end} = cutlass.min({tile_end} * cutlass.Int32({bk}), cutlass.Int32({k_size}))",
    ]


# The placeholders of the persistent exchange's source, which the store fills
# in: its subtile index and its T2R register fragment
# (``render_split_k_store_addend``), and its T2R partition of the
# accumulator, the ``(tiled copy, TMEM partition, register fragment)``
# triple of ``epilogue_tmem_copy_and_partition``
# (``render_split_k_exchange_persistent``), over the tile its slab view
# ``SPLIT_K_SLAB_PARTITION`` gives.
SPLIT_K_ADDEND_SUBTILE = "__tcgen05_sk_subtile__"
SPLIT_K_ADDEND_FRAGMENT = "__tcgen05_sk_fragment__"
SPLIT_K_STORE_T2R_PARTITION = "__tcgen05_sk_t2r_partition__"
SPLIT_K_SLAB_PARTITION = "tcgen05_sk_tCgC_planned"


def render_split_k_exchange_persistent(
    *,
    splits: int,
    tiles: int,
    cta_slots: int,
    cta_rank: str,
    mma_m: int,
    bn: int,
    epi_threads: int,
    barrier_id: int,
    workspace: str,
    idx: str,
    tile: str,
    tile_expr: str,
    last: str,
    epi_tidx: str,
    thr_mma: str,
    epilogue_rest_mode: str,
    acc_pipeline: str,
    acc_consumer_state: str,
) -> str:
    """The partial exchange of one work unit of a persistent
    ``tcgen05_split_k`` GEMM, emitted in the epilogue role ahead of the tile
    store (the store codegen wraps the store in ``if <last>``).

    The last split of a tile (``idx == splits - 1``) is its reducer: the
    other splits copy their accumulators out of TMEM into their fp32 slabs
    and publish them on the tile's counter, the reducer waits for all of
    them and adds their slabs to its own accumulator in its store
    (``render_split_k_store_addend``), the one store of the tile::

        tcgen05_split_k_last = tcgen05_split_k_idx == cutlass.Int32(1)
        if not tcgen05_split_k_last:
            for _tcgen05_sk_sub in cutlass.range(tcgen05_sk_subtiles, unroll_full=True):
                cute.copy(tcgen05_sk_t2r, ..., tcgen05_sk_tTR_rAcc)  # TMEM -> registers
                cute.autovec_copy(tcgen05_sk_rfrag, tcgen05_sk_dst)  # -> this split's slab
            cute.arch.fence_view_async_tmem_load()
            tcgen05_sk_bar.arrive_and_wait()
            if tcgen05_epi_tidx == cutlass.Int32(0):
                cute.arch.red(tcgen05_sk_counter, cutlass.Int32(1), op='add', ..., sem='release', scope='gpu')
            with cute.arch.elect_one():
                tcgen05_acc_pipeline.consumer_release(tcgen05_acc_consumer_state)
            tcgen05_acc_consumer_state.advance()
        else:
            if tcgen05_epi_tidx == cutlass.Int32(0):
                while cute.arch.load(tcgen05_sk_counter, ..., sem='acquire', scope='gpu') != cutlass.Int32(1):
                    pass
                cute.arch.store(tcgen05_sk_counter, cutlass.Int32(0), sem='relaxed', scope='gpu')
            tcgen05_sk_bar.arrive_and_wait()

    The slabs are published as CUTLASS's split-K semaphore publishes its
    partials: every thread stores its part, the epilogue barrier orders the
    stores ahead of one thread's release, which is cumulative over them, and
    the reducer's acquire, then its barrier, orders every thread's slab
    reads after the producers' stores.  No thread fences at GPU scope.  The
    reducer adds the slabs in split order, its own TMEM values last, so the
    result is bitwise the same run to run, and resets the counter for the
    next launch (whose producers count only after its TMA warp's
    ``griddepcontrol_wait``).  A reducer waits only on units dealt before
    it: the persistent schedulers hand each CTA its units in increasing
    order, and a tile's producer units come first, so over a grid of
    co-resident CTAs the lowest waiting reducer's producers run.  That needs
    the grid resident at once: no second hardware wave (the envelope refuses
    ``num_sm_multiplier``), and the SMs free of other work at launch, as
    every persistent kernel assumes for its throughput (another kernel
    holding SMs delays the units it displaces, and with them their tiles'
    reducers, until it ends).  On a CLC launch (``clc_persistent``),
    progress assumes Blackwell's in-order hardware cluster hand-out (all
    producer splits precede all reducer splits in unit order, so a cluster's
    scheduler warp never claims an unstarted producer behind its own waiting
    reducer) and additionally bounds the split root's output tiles (one
    waiting reducer each) strictly below the launch's resident clusters
    (``num_sm // cluster_m``) so reducers cannot fill every SM.

    The alternative, the flat pipeline's (``render_split_k_exchange``):
    every split writes its slab, fences, takes a ticket and the last to
    arrive sums every slab back into its TMEM for the unchanged epilogue::

        ...  # every split: TMEM -> slab
        cute.arch.fence_acq_rel_gpu()
        tcgen05_sk_bar.arrive_and_wait()
        if tcgen05_epi_tidx == cutlass.Int32(0):
            tcgen05_sk_ticket = cute.arch.atomic_add(
                tcgen05_sk_counter, cutlass.Int32(1), sem="acq_rel", scope="gpu"
            )
            tcgen05_split_k_flag[0] = tcgen05_sk_ticket
        tcgen05_sk_bar.arrive_and_wait()
        tcgen05_split_k_last = tcgen05_split_k_flag[0] == cutlass.Int32(1)
        if tcgen05_split_k_last:
            cute.arch.fence_acq_rel_gpu()
            ...  # every slab -> registers, summed -> tcgen05.st into TMEM

    never waits, but its last arriver writes a slab nobody reads, holds its
    TMEM stage through the ticket's round trip and passes the sum through
    TMEM twice.  On GB200, 1024^2 x 8192 in two splits on 128x256 pairs ran
    17.5 us against 17.0 here (12.2 with no exchange at all).

    The persistent form differs from the flat one in what a role may
    synchronize and how many tiles it walks:

    * only the epilogue warps run here (the TMA-load and MMA warps are in
      their own role loops), so the exchange synchronizes on an epilogue
      named barrier, never ``sync_threads``;
    * a role walks several units, so a producer releases its accumulator
      stage *and* advances the consumer state (the store it skips would
      have done both);
    * any split count: the reducer resets the counter, so the next launch
      starts from zero (the flat form instead relies on power-of-two splits
      and an ever-growing counter);
    * a CtaGroup.TWO pair (``cta_slots=2``): each CTA exchanges the 128 rows
      it holds in its own TMEM, with its own slabs and counter
      (``cta_rank``), so the two halves of a pair tile finish independently.

    The producers copy TMEM out through the store's own T2R partition
    (``SPLIT_K_STORE_T2R_PARTITION``, which the store fills in), over the
    ``mma_m x bn`` MMA tile's per-CTA slab: its atom follows the output's
    dtype and layout, and its subtiles the store's epilogue tile, so a slab
    holds the very fragments the reducer's store adds it to.

    Workspace layout: per (output tile, CTA slot) ``splits`` slabs of
    ``mma_m // cta_slots * bn`` fp32 values (per epilogue subtile
    ``[vector][thread]`` 16-byte chunks; the reducer's own slab is unused),
    then one int32 counter per (output tile, CTA slot).
    """
    p = "tcgen05_sk"
    tile_elems = mma_m // cta_slots * bn
    if tile_elems % (4 * epi_threads):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05_split_k exchanges 16-byte vectors: the output tile must "
            "hold a multiple of four fp32 values per epilogue thread",
        )
    slot = f"({tile} * cutlass.Int32({cta_slots}) + {cta_rank})"
    lines: list[str] = []
    emit = lines.append

    def body(line: str) -> None:
        emit("    " + line)

    emit(f"{tile} = {tile_expr}")
    emit(f"{tile}_elems = cutlass.Int64({tile_elems})")
    emit(f"{acc_pipeline}.consumer_wait({acc_consumer_state})")
    emit(
        f"{p}_counter = cute.make_ptr(cutlass.Int32, {workspace} + cutlass.Int64({tiles * cta_slots * splits * tile_elems * 4}) + cutlass.Int64({slot}) * cutlass.Int64(4), cute.AddressSpace.gmem, assumed_align=4)"
    )
    emit(
        f"{p}_bar = cutlass.pipeline.NamedBarrier(barrier_id={barrier_id}, num_threads={epi_threads})"
    )
    emit(f"{last} = {idx} == cutlass.Int32({splits - 1})")
    emit(f"if not {last}:")
    body(
        f"{p}_slab = {workspace} + cutlass.Int64({slot} * cutlass.Int32({splits}) + {idx}) * {tile}_elems * cutlass.Int64(4)"
    )
    body(
        f"{p}_gC = cute.make_tensor(cute.make_ptr(cutlass.Float32, {p}_slab, cute.AddressSpace.gmem, assumed_align=16), "
        f"cute.make_layout(({mma_m}, {bn}), stride=({bn}, 1)))"
    )
    body(
        f"{p}_tCgC = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({thr_mma}.partition_C({p}_gC))"
    )
    body(
        f"{SPLIT_K_SLAB_PARTITION} = cute.make_tensor({p}_tCgC.iterator, cute.append(cute.append(cute.append({p}_tCgC.layout, {epilogue_rest_mode}), {epilogue_rest_mode}), {epilogue_rest_mode}))"
    )
    # The store's own T2R partition of the accumulator over the slab's tile
    # (its atom and its subtiles), so a slab holds the very fragments the
    # reducer's store reads.
    body(f"{p}_t2r, {p}_tTR_tAcc_all, {p}_tTR_rAcc = {SPLIT_K_STORE_T2R_PARTITION}")
    body(
        f"{p}_tTR_tAcc_stage = {p}_tTR_tAcc_all[None, None, None, None, None, {acc_consumer_state}.index]"
    )
    body(
        f"{p}_tTR_tAcc = cute.group_modes({p}_tTR_tAcc_stage, 3, cute.rank({p}_tTR_tAcc_stage))"
    )
    body(f"{p}_subtiles = cutlass.const_expr(cute.size({p}_tTR_tAcc.shape, mode=[3]))")
    body(f"{p}_frag = cutlass.const_expr(cute.size({p}_tTR_rAcc))")
    body(
        f"{p}_frag_layout = cute.make_layout((4, {p}_frag // 4), stride=(1, {4 * epi_threads}))"
    )
    body(
        f"{p}_rfrag = cute.make_tensor({p}_tTR_rAcc.iterator, cute.make_layout((4, {p}_frag // 4)))"
    )
    body(f"for _{p}_sub in cutlass.range({p}_subtiles, unroll_full=True):")
    body(
        f"    cute.copy({p}_t2r, {p}_tTR_tAcc[None, None, None, cutlass.Int32(_{p}_sub)], {p}_tTR_rAcc)"
    )
    body(
        f"    {p}_off = cutlass.Int64(cutlass.Int32(_{p}_sub) * cutlass.Int32({epi_threads}) * cutlass.Int32({p}_frag) + {epi_tidx} * cutlass.Int32(4)) * cutlass.Int64(4)"
    )
    body(
        f"    {p}_dst = cute.make_tensor(cute.make_ptr(cutlass.Float32, {p}_slab + {p}_off, cute.AddressSpace.gmem, assumed_align=16), {p}_frag_layout)"
    )
    body(f"    cute.autovec_copy({p}_rfrag, {p}_dst)")
    body("cute.arch.fence_view_async_tmem_load()")
    body(f"{p}_bar.arrive_and_wait()")
    body(f"if {epi_tidx} == cutlass.Int32(0):")
    body(
        f"    cute.arch.red({p}_counter, cutlass.Int32(1), op='add', dtype=cutlass.Int32, sem='release', scope='gpu')"
    )
    body("with cute.arch.elect_one():")
    body(f"    {acc_pipeline}.consumer_release({acc_consumer_state})")
    body(f"{acc_consumer_state}.advance()")
    emit("else:")
    body(f"if {epi_tidx} == cutlass.Int32(0):")
    body(
        f"    while cute.arch.load({p}_counter, cutlass.Int32, sem='acquire', scope='gpu') != cutlass.Int32({splits - 1}):"
    )
    body("        pass")
    # Every other split of this launch published: reset the counter for
    # the next launch, whose splits count from zero.
    body(
        f"    cute.arch.store({p}_counter, cutlass.Int32(0), sem='relaxed', scope='gpu')"
    )
    body(f"{p}_bar.arrive_and_wait()")
    return "\n".join(lines) + "\n"


def render_split_k_store_addend(
    *,
    splits: int,
    cta_slots: int,
    cta_rank: str,
    epi_threads: int,
    epi_tidx: str,
    workspace: str,
    idx: str,
    tile: str,
) -> str:
    """The persistent split's sum, in its reducer's store: after a subtile's
    TMEM read (``SPLIT_K_ADDEND_FRAGMENT``, subtile
    ``SPLIT_K_ADDEND_SUBTILE``), the other splits' parts of it from their
    slabs.

    ``render_split_k_exchange_persistent`` lays each split's slab out as the
    store's T2R fragments, subtile by subtile (``[vector][thread]`` 16-byte
    chunks), so a subtile's addend is one vector load per chunk.  The
    reducer is the last split, so the sum runs in split order, its own TMEM
    values last, the same bits every launch.  Three splits::

        tcgen05_sk_part0 = cute.make_rmem_tensor(cute.make_layout((4, frag // 4)), cutlass.Float32)
        cute.autovec_copy(<split 0's chunks of this subtile>, tcgen05_sk_part0)
        tcgen05_sk_part1 = ...
        cute.autovec_copy(<split 1's chunks of this subtile>, tcgen05_sk_part1)
        tcgen05_sk_view.store(tcgen05_sk_part0.load() + tcgen05_sk_part1.load() + tcgen05_sk_view.load())

    Summed here, ahead of the epilogue's math, the slabs need no pass
    through TMEM: the alternative, adding them into the accumulator
    (``tcgen05.st``) for the store to read back, held the stage longer and
    moved the tile through TMEM twice (``render_split_k_exchange_persistent``
    gives the timings)."""
    p = "tcgen05_sk"
    slot = f"({tile} * cutlass.Int32({cta_slots}) + {cta_rank})"
    fragment = SPLIT_K_ADDEND_FRAGMENT
    lines = [
        f"{p}_afrag = cutlass.const_expr(cute.size({fragment}))",
        f"{p}_view = cute.make_tensor({fragment}.iterator, cute.make_layout((4, {p}_afrag // 4)))",
        f"{p}_aoff = cutlass.Int64(cutlass.Int32({SPLIT_K_ADDEND_SUBTILE}) * cutlass.Int32({epi_threads}) * cutlass.Int32({p}_afrag) + {epi_tidx} * cutlass.Int32(4)) * cutlass.Int64(4)",
    ]

    def part(name: str, split: str) -> list[str]:
        return [
            f"{name} = cute.make_rmem_tensor(cute.make_layout((4, {p}_afrag // 4)), cutlass.Float32)",
            f"cute.autovec_copy(cute.make_tensor(cute.make_ptr(cutlass.Float32, {workspace} + cutlass.Int64({slot} * cutlass.Int32({splits}) + {split}) * {tile}_elems * cutlass.Int64(4) + {p}_aoff, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((4, {p}_afrag // 4), stride=(1, {4 * epi_threads}))), {name})",
        ]

    for j in range(splits - 1):
        lines.extend(part(f"{p}_part{j}", f"cutlass.Int32({j})"))
    total = " + ".join(
        [*(f"{p}_part{j}.load()" for j in range(splits - 1)), f"{p}_view.load()"]
    )
    lines.append(f"{p}_view.store({total})")
    return "\n".join(lines) + "\n"


def host_function_has_plain_store_body(
    host_function: object,
    *,
    allowed_stores: Collection[object] | None = None,
) -> bool:
    """Whether the device program's only side effect is one ``hl.store`` (or,
    when ``allowed_stores`` is supplied for a dual-B match whose paired stores
    sit under one ``tcgen05_split_k_last`` guard, exactly those stores).

    ``tcgen05_split_k`` runs each output tile's body on several CTAs and
    guards only the tcgen05 tile store with the last-arriver check; any
    other side effect (an atomic, an extra store, a data-dependent branch, a
    barrier, inline asm, a remote copy, a device print) would run once per
    split. The search offers the knob and the pipeline takes it only when
    this holds.
    """
    device_ir = cast("Any", host_function).device_ir
    stores = 0
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function":
                continue
            target = node.target
            if target is memory_ops.store:
                if allowed_stores is not None and node not in allowed_stores:
                    return False
                stores += 1
            elif (
                getattr(target, "__module__", None) in _SIDE_EFFECT_MODULES
                or target is _tracing_ops._if
            ):
                return False
    expected = len(allowed_stores) if allowed_stores is not None else 1
    return stores == expected


# Modules whose ops have effects besides the tcgen05 tile store.
_SIDE_EFFECT_MODULES = frozenset(
    module.__name__
    for module in (atomic_ops, barrier, device_print, distributed_ops, inline_asm_ops)
)


# The K-split cluster's device helpers (``_split_k_cluster_runtime``), imported
# once per generated module.
SPLIT_K_CLUSTER_RUNTIME = "_helion_skc"
_SPLIT_K_CLUSTER_PREAMBLE = f"import helion._compiler.cute._split_k_cluster_runtime as {SPLIT_K_CLUSTER_RUNTIME}"


def split_k_cluster_runtime(device_function: DeviceFunction) -> str:
    """The alias of the K-split cluster's runtime module, importing it once."""
    statements = device_function.codegen.module_statements
    if not any(ast.unparse(stmt) == _SPLIT_K_CLUSTER_PREAMBLE for stmt in statements):
        statements.append(statement_from_string(_SPLIT_K_CLUSTER_PREAMBLE))
    return SPLIT_K_CLUSTER_RUNTIME


@dataclasses.dataclass(frozen=True)
class Tcgen05SplitKClusterNames:
    """Generated-source names of the K-split cluster's exchange, beside the
    rounds renderer's (``Tcgen05EpilogueRoundNames``): the epilogue thread
    index, the pair's split index (its N-lane cluster coordinate), the fp32
    receive buffer, its transaction mbarrier and the runtime alias."""

    rounds: Tcgen05EpilogueRoundNames
    epi_tidx: str
    split_idx: str
    recv: str
    recv_bar: str
    runtime: str


def _cluster_store_prelude(
    subtile: str, aux_prelude: str, acc_prelude: str
) -> list[str]:
    # For out = acc + bias, index bias by the store's subtile. The TMA
    # store uses skc_mine + s (using s alone gives every CTA the first
    # CTA's columns). The direct store splits threads and visits all s.
    prelude = textwrap.dedent(aux_prelude + acc_prelude)
    if aux_prelude:
        prelude = f"_tcgen05_subtile = {subtile}\n{prelude}"
    return [line for line in prelude.splitlines() if line.strip()]


def render_split_k_cluster_exchange(
    names: Tcgen05SplitKClusterNames,
    *,
    acc_rhs: str,
    acc_prelude: str,
    subtile_count: int,
    device_subtile_count: str,
    c_stage_count: int,
    epi_threads: int,
    half_exchange: str | None = None,
    splits: int = 2,
    one_cta: bool = False,
    aux_prelude: str = "",
    first_aux_before_wait: bool = False,
) -> str:
    """The TMA-store epilogue of a K-split cluster's output tile
    (``tcgen05_cluster_split_k``): a reduce-scatter of the two pairs' fp32
    partials, then the plain store of this pair's half of the subtiles.

    ``splits`` = S lanes generalize it (``one_cta``: the S CTAs of a one-CTA
    tile's ``(1, S, 1)`` cluster, cluster rank = lane): lane ``p`` owns
    subtiles ``[p * h, (p + 1) * h)`` of the ``S h``, sends each peer ``q``
    its partial of ``q``'s subtiles into slot ``p - (p > q)`` of ``q``'s
    receive buffer (``S - 1`` slots, one per peer in split order), and sums
    its own partial and then the slots, in that order: each subtile is always
    reduced by the same CTA in the same order, so the result is the same bits
    every launch, whatever order the peers' bytes arrive in.  A one-CTA
    cluster's pipelines are CTA-local: its epilogue first waits for the
    cluster barrier every thread arrived on after the prologue's mbarrier
    inits, so no peer store reaches an uninitialized receive barrier.  bf16
    128x512x32768 on 128x64 tiles in 4 splits (four 128x16 subtiles, one per
    CTA, 16 values per thread)::

        cute.arch.cluster_wait()
        for skc_d in cutlass.range_constexpr(1, 4):        # the 3 peers
            skc_q = (tcgen05_split_k_idx + skc_d) % 4
            skc_slot = tcgen05_split_k_idx - (tcgen05_split_k_idx + skc_d) // 4
            skc_remote_recv = _helion_skc.peer_smem_address(recv, skc_q)
            ...load subtile skc_q from TMEM, st.async it into slot skc_slot...
        ...load own subtile; release the accumulator; wait for 3 x 16 x 128 x 4 bytes...
        tTR_rAcc[e] = skc_own[0][e] + skc_recv_view[0, 0, j, tidx, e] + ... + skc_recv_view[2, 0, j, tidx, e]

    On the 4-CTA cluster pair ``p`` (``names.split_idx``) owns subtiles
    ``[p * h, (p + 1) * h)`` of the ``2h`` epilogue subtiles.  Each epilogue
    thread loads the other pair's subtiles from TMEM and stores its fragment
    into the partner CTA (cluster rank ``(rank & 1) + 2 q``: the other pair's
    CTA holding the same 64 rows, whose thread ``t`` owns the same output
    elements) with ``st.async``, 16 bytes per store, laid out
    ``[slot][subtile][vector][thread]`` so a warp's 32 stores fill 512
    contiguous bytes (conflict-free); then it loads its own subtiles,
    releases the accumulator, waits for the partner's bytes on
    ``names.recv_bar`` (armed with the expected count before the accumulator
    wait) and adds them before the identity conversion and the TMA store.
    bf16 1024x512x4096 on 128x128 pairs (two 64x64 subtiles per CTA, 32
    values per thread)::

        if tcgen05_epi_tidx == cutlass.Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(skc_recv_bar, 1 * 1 * skc_frag * 128 * 4)
        tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)
        for skc_d in cutlass.range_constexpr(1, 2):    # the partner
            skc_q = (split + skc_d) % 2
            skc_slot = split - (split + skc_d) // 2       # 0: one slot
            skc_peer = (rank & 1) + 2 * skc_q
            for skc_s in cutlass.range_constexpr(1):   # the partner's subtile
                cute.copy(t2r, tTR_tAcc[None, None, None, skc_q * 1 + skc_s], tTR_rAcc)
                for skc_j in cutlass.range_constexpr(skc_frag // 4):
                    _helion_skc.st_async_f32x4(
                        skc_remote_recv + (((skc_slot * 1 + skc_s) * 8 + skc_j) * 128 + tidx) * 16,
                        skc_remote_bar, tTR_rAcc[4 * skc_j], ...)
        ...load own subtile; release the accumulator...
        cute.arch.mbarrier_wait(skc_recv_bar, 0)
        # own subtile: add, store
        tTR_rAcc[4 * j + e] = skc_own[0][4 * j + e] + skc_recv_view[0, 0, j, tidx, e]
        ...convert, R2S into the C ring, TMA store of subtile skc_mine + 0...

    ``acc_rhs`` converts the carrier (``names.rounds.trs_racc``) once the
    partials are summed into it. With ``first_aux_before_wait`` the owner
    runs ``aux_prelude`` for its first subtile before waiting on the MMA.
    Remaining loads reuse those registers after the exchange. The pointwise
    chain (``acc_prelude``) always follows the sum.
    ``subtile_count`` is the host's count of the plan's
    subtiles, which the generated code asserts against the layout's
    (``device_subtile_count``, a trace-time constant), so a disagreement
    fails the compile instead of leaving subtiles unwritten.

    ``half_exchange`` ("bf16" or "f16", ``tcgen05_split_k_exchange="output"``)
    sends the partials rounded to the 16-bit output dtype, eight per 16-byte
    store into a receive buffer of that dtype, half the bytes; the receiver
    still adds them to its own fp32 partials::

        for skc_j in cutlass.range_constexpr(skc_frag // 8):
            _helion_skc.st_async_b32x4(
                skc_remote_recv
                + (((skc_slot * 1 + skc_s) * 4 + skc_j) * 128 + tidx) * 16,
                skc_remote_bar,
                _helion_skc.pack_bf16x2(tTR_rAcc[8 * skc_j], tTR_rAcc[8 * skc_j + 1]),
                ...,
            )
        ...
        tTR_rAcc[8 * j + e] = skc_own[0][8 * j + e] + cutlass.Float32(
            skc_recv_view[0, 0, j, tidx, e]
        )

    (The 4-CTA cluster's pairs only: the one-CTA cluster exchanges fp32.)

    No CTA leaves while the partner may still write into it: each one waits
    for all the bytes it expects, and the grid runs one tile per cluster
    (``Tcgen05PersistentProgramIDs``), so a receive buffer and its phase
    serve one tile and a C buffer is reused only within the tile (subtile
    ``s`` stages in buffer ``s % c_stage_count``, acquired past the first
    ``c_stage_count``).
    """
    r = names.rounds
    # (the carrier the conversion reads: in the identity cast itself, or in
    # the chain's prelude, ``acc_loaded = carrier.load()``)
    assert r.trs_racc in acc_rhs + acc_prelude, (r.trs_racc, acc_rhs, acc_prelude)
    assert splits >= 2 and splits & (splits - 1) == 0, splits
    if subtile_count % splits:
        raise exc.BackendUnsupported(
            "cute",
            f"tcgen05_split_k={splits} on a K-split cluster splits the tile's "
            f"{subtile_count} epilogue subtiles between its {splits} lanes: a "
            f"subtile count that {splits} divides",
        )
    half = subtile_count // splits
    peers = splits - 1
    rt = names.runtime
    tidx = names.epi_tidx
    # values per 16-byte store, and their bytes
    per, itemsize = (8, 2) if half_exchange else (4, 4)
    vec_stride = per * epi_threads
    sub_stride = f"(skc_frag // {per}) * {vec_stride}"
    split = names.split_idx

    def peer_rank(lane: str) -> str:
        # one-CTA: the cluster rank is the lane; pair: the lane's CTA that
        # holds this CTA's rows (rank = m + 2 * lane in the (2, S, 1) cluster)
        if one_cta:
            return lane
        return (
            "(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())"
            f" & cutlass.Int32(1)) + cutlass.Int32(2) * ({lane})"
        )

    body = [
        f"assert cutlass.const_expr({device_subtile_count} == {subtile_count})",
        f"skc_frag = cute.size({r.ttr_racc})",
        *(
            # (a thread's fragment in whole 8-value stores)
            ["assert cutlass.const_expr(skc_frag % 8 == 0)"] if half_exchange else []
        ),
        (
            f"skc_recv_view = cute.make_tensor({names.recv}, cute.make_layout("
            f"({peers}, {half}, skc_frag // {per}, {epi_threads}, {per}), "
            f"stride=({half} * {sub_stride}, {sub_stride}, {vec_stride}, {per}, 1)))"
        ),
        f"skc_mine = {split} * cutlass.Int32({half})",
        f"if {tidx} == cutlass.Int32(0):",
        (
            f"    cute.arch.mbarrier_arrive_and_expect_tx({names.recv_bar}, "
            f"{peers} * {half} * skc_frag * {epi_threads} * {itemsize})"
        ),
        *(["cute.arch.cluster_wait()"] if one_cta else []),
        # Load the owner's first bias[skc_mine] while the MMA is in
        # flight. Later subtiles reuse its registers after the sum.
        *(
            _cluster_store_prelude("skc_mine + cutlass.Int32(0)", aux_prelude, "")
            if first_aux_before_wait
            else []
        ),
        f"{r.acc_pipeline}.consumer_wait({r.acc_consumer_state})",
        f"for skc_d in cutlass.range_constexpr(1, {splits}):",
        f"    skc_q = ({split} + cutlass.Int32(skc_d)) % cutlass.Int32({splits})",
        (
            f"    skc_slot = {split} - ({split} + cutlass.Int32(skc_d)) // "
            f"cutlass.Int32({splits})"
        ),
        f"    skc_peer = {peer_rank('skc_q')}",
        f"    skc_remote_recv = {rt}.peer_smem_address({names.recv}, skc_peer)",
        f"    skc_remote_bar = {rt}.peer_smem_address({names.recv_bar}, skc_peer)",
        f"    for skc_s in cutlass.range_constexpr({half}):",
        (
            f"        {r.ttr_tacc_mn} = {r.ttr_tacc}[(None, None, None, skc_q * "
            f"cutlass.Int32({half}) + cutlass.Int32(skc_s))]"
        ),
        f"        cute.copy({r.tiled_copy_t2r}, {r.ttr_tacc_mn}, {r.ttr_racc})",
        f"        for skc_j in cutlass.range_constexpr(skc_frag // {per}):",
        (
            f"            {rt}.{'st_async_b32x4' if half_exchange else 'st_async_f32x4'}("
            f"skc_remote_recv + (((skc_slot * cutlass.Int32({half}) + "
            f"cutlass.Int32(skc_s)) * cutlass.Int32(skc_frag // {per}) + "
            f"cutlass.Int32(skc_j)) * cutlass.Int32({epi_threads}) + {tidx}) * "
            "cutlass.Int32(16), skc_remote_bar, "
            + ", ".join(
                f"{rt}.pack_{half_exchange}x2({r.ttr_racc}[8 * skc_j + {2 * w}], "
                f"{r.ttr_racc}[8 * skc_j + {2 * w + 1}])"
                if half_exchange
                else f"{r.ttr_racc}[4 * skc_j + {w}]"
                for w in range(4)
            )
            + ")"
        ),
        (
            f"skc_own = [cute.make_rmem_tensor({r.ttr_racc}.shape, cutlass.Float32)"
            f" for _ in range({half})]"
        ),
        f"for skc_s in cutlass.range_constexpr({half}):",
        (
            f"    cute.copy({r.tiled_copy_t2r}, {r.ttr_tacc}[(None, None, None, "
            "skc_mine + cutlass.Int32(skc_s))], skc_own[skc_s])"
        ),
        "cute.arch.fence_view_async_tmem_load()",
        "with cute.arch.elect_one():",
        f"    {r.acc_pipeline}.consumer_release({r.acc_consumer_state})",
        f"cute.arch.mbarrier_wait({names.recv_bar}, 0)",
    ]
    for subtile in range(half):
        recv = " + ".join(
            (
                f"cutlass.Float32(skc_recv_view[{slot}, {subtile}, skc_j, {tidx}, skc_e])"
                if half_exchange
                else f"skc_recv_view[{slot}, {subtile}, skc_j, {tidx}, skc_e]"
            )
            for slot in range(peers)
        )
        if subtile >= c_stage_count:
            body.extend(
                [
                    f"if {r.epi_leader_predicate}:",
                    f"    {r.c_pipeline}.producer_acquire()",
                    f"{r.epilog_sync_barrier}.arrive_and_wait()",
                ]
            )
        body.extend(
            [
                f"for skc_j in cutlass.range_constexpr(skc_frag // {per}):",
                f"    for skc_e in cutlass.range_constexpr({per}):",
                (
                    f"        {r.ttr_racc}[{per} * skc_j + skc_e] = skc_own[{subtile}][{per} * skc_j + skc_e]"
                    f" + {recv}"
                ),
                *_cluster_store_prelude(
                    f"skc_mine + cutlass.Int32({subtile})",
                    "" if first_aux_before_wait and subtile == 0 else aux_prelude,
                    acc_prelude,
                ),
                f"{r.acc_vec} = {acc_rhs}",
                f"{r.trs_rd}.store({r.acc_vec})",
                # (the plain loop's barrier ahead of the R2S copy, which
                # publishes the leader's C-buffer acquire; the measured
                # prototype kept it on every subtile)
                f"{r.epilog_sync_barrier}.arrive_and_wait()",
                f"{r.c_buffer} = cutlass.Int32({subtile % c_stage_count})",
                f"cute.copy({r.tiled_copy_r2s}, {r.trs_rd}, {r.trs_sd}[(None, None, None, {r.c_buffer})])",
                f"{r.epilog_sync_barrier}.arrive_and_wait()",
                f"if {r.epi_leader_predicate}:",
                "    cute.arch.fence_view_async_shared()",
                (
                    f"    cute.copy({r.tma_store_atom}, {r.bsg_sd}[(None, {r.c_buffer})], "
                    f"{r.bsg_gd}[(None, skc_mine + cutlass.Int32({subtile}))]{r.tma_desc_arg})"
                ),
                f"    {r.c_pipeline}.producer_commit()",
            ]
        )
    return f"if {r.epi_active}:\n" + "".join(f"    {line}\n" for line in body)


@dataclasses.dataclass(frozen=True)
class SplitKThreadExchange:
    """One-CTA cluster partials, partitioned among the epilogue threads."""

    epi_tidx: str
    split_idx: str
    recv: str
    recv_bar: str
    runtime: str
    acc_pipeline: str
    acc_consumer_state: str
    tiled_copy_t2r: str
    ttr_tacc: str
    ttr_racc: str


@dataclasses.dataclass(frozen=True)
class Tcgen05SplitKClusterThreadNames(SplitKThreadExchange):
    """Names for a direct store of the reduced fragments."""

    epi_active: str
    ttr_rd: str
    ttr_gc_grouped: str
    ttr_gc_subtile: str
    simt_atom: str
    acc_vec: str
    tensor_name: str
    target_dtype: str


def render_split_k_scatter(
    names: SplitKThreadExchange,
    *,
    subtile_count: int,
    device_subtile_count: str,
    epi_threads: int,
    splits: int,
) -> list[str]:
    """All warps load TMEM, publish to their peers and release their stage."""
    assert splits >= 2 and splits & (splits - 1) == 0, splits
    assert epi_threads % splits == 0, (epi_threads, splits)
    group_threads = epi_threads // splits
    peers = splits - 1
    rt = names.runtime
    tidx = names.epi_tidx
    split = names.split_idx
    vec_stride = 4 * group_threads
    sub_stride = f"(skc_frag // 4) * {vec_stride}"
    return [
        f"assert cutlass.const_expr({device_subtile_count} == {subtile_count})",
        f"skc_frag = cute.size({names.ttr_racc})",
        "assert cutlass.const_expr(skc_frag % 4 == 0)",
        f"skc_owner = {tidx} // cutlass.Int32({group_threads})",
        f"skc_local_t = {tidx} % cutlass.Int32({group_threads})",
        (
            f"skc_recv_view = cute.make_tensor({names.recv}, cute.make_layout("
            f"({peers}, {subtile_count}, skc_frag // 4, {group_threads}, 4), "
            f"stride=({subtile_count} * {sub_stride}, {sub_stride}, "
            f"{vec_stride}, 4, 1)))"
        ),
        f"if {tidx} == cutlass.Int32(0):",
        (
            f"    cute.arch.mbarrier_arrive_and_expect_tx({names.recv_bar}, "
            f"{peers} * {subtile_count} * skc_frag * {group_threads} * 4)"
        ),
        "cute.arch.cluster_wait()",
        f"{names.acc_pipeline}.consumer_wait({names.acc_consumer_state})",
        (
            f"skc_own = [cute.make_rmem_tensor({names.ttr_racc}.shape, "
            f"cutlass.Float32) for _ in range({subtile_count})]"
        ),
        (
            f"skc_slot = {split} - (cutlass.Int32(1) if {split} > skc_owner "
            "else cutlass.Int32(0))"
        ),
        f"skc_remote_recv = {rt}.peer_smem_address({names.recv}, skc_owner)",
        f"skc_remote_bar = {rt}.peer_smem_address({names.recv_bar}, skc_owner)",
        f"for skc_s in cutlass.range_constexpr({subtile_count}):",
        (
            f"    cute.copy({names.tiled_copy_t2r}, "
            f"{names.ttr_tacc}[(None, None, None, cutlass.Int32(skc_s))], "
            f"{names.ttr_racc})"
        ),
        f"    if skc_owner != {split}:",
        "        for skc_j in cutlass.range_constexpr(skc_frag // 4):",
        (
            f"            {rt}.st_async_f32x4("
            f"skc_remote_recv + (((skc_slot * cutlass.Int32({subtile_count}) + "
            f"cutlass.Int32(skc_s)) * cutlass.Int32(skc_frag // 4) + "
            f"cutlass.Int32(skc_j)) * cutlass.Int32({group_threads}) + "
            f"skc_local_t) * cutlass.Int32(16), skc_remote_bar, "
            f"{names.ttr_racc}[4 * skc_j + 0], {names.ttr_racc}[4 * skc_j + 1], "
            f"{names.ttr_racc}[4 * skc_j + 2], {names.ttr_racc}[4 * skc_j + 3])"
        ),
        "    else:",
        f"        skc_own[skc_s].store({names.ttr_racc}.load())",
        "cute.arch.fence_view_async_tmem_load()",
        "with cute.arch.elect_one():",
        f"    {names.acc_pipeline}.consumer_release({names.acc_consumer_state})",
        f"cute.arch.mbarrier_wait({names.recv_bar}, 0)",
    ]


def render_split_k_fragment(
    names: SplitKThreadExchange, splits: int, subtile: str
) -> list[str]:
    """The owner reads its FP32 fragment and adds every peer in slot order."""
    peers = splits - 1
    return [
        "for skc_j in cutlass.range_constexpr(skc_frag // 4):",
        "    for skc_e in cutlass.range_constexpr(4):",
        f"        skc_sum = skc_own[{subtile}][4 * skc_j + skc_e]",
        f"        for skc_p in cutlass.range_constexpr({peers}):",
        f"            skc_sum = skc_sum + skc_recv_view[skc_p, {subtile}, skc_j, skc_local_t, skc_e]",
        f"        {names.ttr_racc}[4 * skc_j + skc_e] = skc_sum",
    ]


def render_split_k_cluster_thread_exchange(
    names: Tcgen05SplitKClusterThreadNames,
    *,
    acc_rhs: str,
    acc_prelude: str,
    subtile_count: int,
    device_subtile_count: str,
    epi_threads: int,
    splits: int,
    direct_store_align_bytes: int | None,
    store_copy_lines: str | None = None,
    aux_prelude: str = "",
) -> str:
    """Thread-owned DSMEM reduce-scatter and direct ``CopyR2GOp`` store for a
    one-CTA K-split cluster (``tcgen05_one_cta_cluster_split_k_thread_owned``).

    When the tile has fewer epilogue subtiles than ``splits`` (e.g. ``bn`` in
    ``(8, 16)`` at any split, ``64x32`` at ``S=4/8``, ``64x64`` at ``S=8/16``),
    the ``S`` CTAs cannot divide whole TMA-store subtiles. Instead, the 128
    epilogue threads are partitioned into ``S`` disjoint contiguous groups of
    ``T = 128 // S`` threads (``skc_owner = tidx // T``): because T2R assigns
    every epilogue thread a disjoint set of output elements, CTA ``q`` owns
    the output elements of threads ``[q * T, (q + 1) * T)`` across all
    subtiles and stores them directly to GMEM with ``CopyR2GOp`` (allocating
    no C staging ring in SMEM).

    Correctness invariant — ``tcgen05.ld`` must run unconditionally before any
    branch on ``skc_owner != split_idx``::

        # WRONG (deadlocks for S >= 8 where T = 128 // S <= 16 splits a warp):
        if skc_owner != tcgen05_split_k_idx:
            cute.copy(tcgen05_tiled_copy_t2r, ..., tcgen05_tTR_rAcc)  # warp-sync!

        # RIGHT (all 32 warp lanes converge on tcgen05.ld, then diverge):
        for skc_s in cutlass.range_constexpr(subtile_count):
            cute.copy(tcgen05_tiled_copy_t2r, tTR_tAcc[..., skc_s], tTR_rAcc)
            if skc_owner != tcgen05_split_k_idx:
                ...st_async_f32x4 into peer skc_owner's recv slot...
            else:
                skc_own[skc_s].store(tTR_rAcc.load())

    Each peer ``p != q`` writes into slot ``p - (p > q)`` of ``q``'s receive
    buffer, and ``q`` sums its own partial followed by slots ``0 .. S - 2`` in
    fixed order, so the result is bitwise deterministic across launches.
    """
    assert names.ttr_racc in acc_rhs + acc_prelude, (
        names.ttr_racc,
        acc_rhs,
        acc_prelude,
    )
    align_lines = (
        [
            (
                f"        {names.ttr_gc_subtile} = cute.make_tensor("
                f"cute.make_ptr({names.target_dtype}, "
                f"{names.ttr_gc_subtile}.iterator.toint(), "
                f"cute.AddressSpace.gmem, "
                f"assumed_align=min({names.tensor_name}.iterator.alignment, "
                f"{direct_store_align_bytes})), {names.ttr_gc_subtile}.layout)"
            )
        ]
        if direct_store_align_bytes is not None
        else []
    )
    prelude_lines = [
        f"        {line}"
        for line in _cluster_store_prelude("skc_s", aux_prelude, acc_prelude)
    ]
    body = [
        *render_split_k_scatter(
            names,
            subtile_count=subtile_count,
            device_subtile_count=device_subtile_count,
            epi_threads=epi_threads,
            splits=splits,
        ),
        f"if skc_owner == {names.split_idx}:",
        f"    for skc_s in cutlass.range_constexpr({subtile_count}):",
        *(
            "        " + line
            for line in render_split_k_fragment(names, splits, "skc_s")
        ),
        *prelude_lines,
        f"        {names.acc_vec} = {acc_rhs}",
        f"        {names.ttr_rd}.store({names.acc_vec})",
        (
            f"        {names.ttr_gc_subtile} = "
            f"{names.ttr_gc_grouped}[(None, None, None, cutlass.Int32(skc_s))]"
        ),
        *align_lines,
        *(
            [
                f"        {line}"
                for line in textwrap.dedent(store_copy_lines).splitlines()
                if line.strip()
            ]
            if store_copy_lines is not None
            else [
                f"        cute.copy({names.simt_atom}, {names.ttr_rd}, {names.ttr_gc_subtile})"
            ]
        ),
        f"{names.acc_consumer_state}.advance()",
    ]
    return f"if {names.epi_active}:\n" + "".join(f"    {line}\n" for line in body)
