# pyrefly: ignore-errors
# ruff: noqa: ANN001, ANN202
"""CuTe-DSL runtime: BF16-KV pool prefill attention on sm_120 (mma.sync bf16, fp32 accumulate).

Semantics (those of the Helion source ``bf16_kv_attention`` proves, ExecuTorch's ``triton::sdpa_varlen`` on BF16
storage):
  * The segments come at run time from the rows ``(q_start, q_len, col, kv_end)`` of the int32 ``seq_info``: query
    row ``q_start + i`` (``i < q_len``) of a segment is absolute position ``kv_end - q_len + i`` of the sequence in
    column ``col`` and sees the keys below ``kv_end`` (at most ``lk`` on a global layer's flat history) and above
    ``position - window`` on a sliding layer, whose ring of ``lk`` slots holds the newest ``lk`` keys.  A segmented
    launch (``MULTI``) writes only the segments' rows (the caller zeroes the others: the source's
    ``torch.zeros_like(q)``); the unsegmented one serves the first row of ``seq_info`` as a segment that starts at row
    0 (``q_start`` is not read) and writes zeros to the rows past ``q_len``.
  * Key ``p`` of the sequence lives in pool row ``slot * columns + col`` (``slot = p % lk`` on a ring, ``p`` on a
    flat history) of the ``[lk * columns, hkv, 128]`` bf16 K and V storage.
  * The varlen spelling (``VARLEN``) reads the same fields from int32 vectors of their own, each at its baked element
    stride, and the row stride from memory: key ``p`` is at row ``kv_base + slot * stride`` (``slot = p % lk`` with a
    ring of ``lk`` > 0 slots), the window and the ring each optional, ``kv_end`` not clamped.  Only the addresses
    differ: the table's spelling is ``kv_base = col``, ``stride = columns``.
  * S = (q @ K^T) * F in fp32 from bf16 MMAs (F, the score scale with log2(e) folded in, is the launch's scalar);
    online exp2 softmax; P rounded to bf16 (``cvt.rn.bf16x2``) for the PV MMAs; bf16 output.  exp2 flushes results
    below the normal fp32 range only under ``Settings.fast_math``, as the generic lowering does.  The exponents use
    the source's safe max (0 while every score so far is -inf) and the epilogue its ``l > 0 ? 1/l : 0``, so a query
    position that sees no key gives zeros.  A block whose maxima leave every row's alpha at 1 skips the accumulator
    rescale (a warp vote), which multiplies by 1 and so changes nothing.

Layout of the work (GQA packing), as in ``sm120_nvfp4_attention_runtime``: one warp owns ONE query position and the 16
q heads of one kv head (the m16 rows of every mma are the 16 heads), so every K/V fragment feeds all 16 heads and the
causal / window / ring mask is a per-column (key) predicate only.  The ``P`` warps of a CTA are adjacent positions and
sweep the union of their visible key ranges together, one block of ``BN`` keys at a time: the CTA copies a block's K
and V rows of its kv head into a double-buffered shared tile (``cp.async``; keys outside the union are zero-filled,
not read), and each warp reads its K fragments with ``ldmatrix`` and its V fragments with ``ldmatrix.trans`` (the PV
B operand pairs two keys in a word), so the K/V bytes cross L2 once per CTA and no ``prmt`` reshuffles them.  The
warps' ranges differ by fewer than ``P`` keys at each end, so only the sweep's first and last two blocks carry keys
outside a warp's own range (in a CTA whose last rows are past the segment, every block does: those rows' ranges are
empty); there each warp masks those keys' scores and zeroes their V halves, so a row's output is computed over
exactly its visible keys.  For finite K and V that is the source's value.  Where V holds a non-finite
value, the source (whose PV dot spans its query tile's key range, with p = 0 for a key a row does not see) and the
fp32 reference may give NaN in a row that does not see that key; the plan gives that row's visible keys' value.

Work units: a segment's rows are cut into position groups of ``P`` rows, numbered from its heaviest (latest) rows
first; the groups of the segments follow each other in the order of their rows of ``seq_info``, so no group holds
rows of two segments.  Each CTA reads ``q_len`` of every row of ``seq_info`` to find its group (a segmented launch's
grid covers ``ceil(Lq / P) + S - 1`` groups, the most a packing of ``Lq`` rows into ``S`` segments has; the CTAs past
the step's groups exit).

Tail split (``TAIL`` > 0, 4 warps per CTA): the last ``TAIL`` position groups of each kv head (for one segment its
positions 0 .. 4 * TAIL - 1, the lightest under causal masking, and the last the grid schedules), run as
one-position CTAs.
Warp w sweeps part w of the position's visible keys (parts of a whole number of 16-key blocks, the keys outside its
part masked, so each key counts once), staging each block's K and V rows in its own shared-memory slot (``cp.async``,
then a warp barrier). The warps then merge their (m, l, O) in shared memory: warp 0 rescales each to the common max
(the safe max again) and stores the row, the same softmax summed in another order. A tail-split CTA is about a quarter
as long as a whole one, so when the grid does not fill a whole number of waves, its last wave idles the GPU for less
time. The grid is one-dimensional with the kv heads innermost, so every kv head's tail-split CTAs come last.

q4_gs32_zpf16 storage (``Q4``, a global layer's flat history): the pool holds packed rows of 80 bytes per token-head
(``q4_gs32_zpf16``: 64 code bytes, then the 4 groups' (scale, offset) pairs), at ``(slot * columns + col) * hkv + kvh``
from ``k`` and ``v``, the source's codes views (the rows' first bytes), whose pairs it reads 64 bytes past each row's
codes; it aborts (``trap``) unless they are 16-byte aligned.  The source's scales and offsets views are not launch
operands: Helion's generated host code checks them in every call (``helion.runtime.cute.q4_kv_views``).  The CTA copies a block's packed K and V rows into a double-buffered shared stage (``cp.async``, five 16-byte packets a
row, keys outside the union zero-filled: zero codes, scales and offsets, which decode to zeros), and its threads then
decode the block into the BF16 tiles the compute reads, one 16-byte chunk (8 dims) at a time with
``q4_gs32_zpf16.decode_chunk``, to the chunk's swizzled address: the values ``triton::kv_scratch`` decodes, bit for bit,
so the output is the BF16 path's over those values.  With two BF16 stages (``q4_bf16_stages``) the next block decodes
while this one computes, behind the one barrier per block; with one, a second barrier separates the decode from the
compute.  A tail-split warp stages and decodes its 16-key blocks in its own slots.

NVFP4 storage (``KV_FORMAT_NVFP4``, a global layer's flat history) takes the same path: the pool holds packed rows of 72
bytes per token-head (``nvfp4_pool``: 64 bytes of E2M1 codes, then 8 E4M3 scales, one per 16 elements); a row's kv
heads lie 72 bytes apart, so the CTA copies a block's rows in nine 8-byte packets a row (``cp.async.ca``), and its
threads decode each 16-byte chunk (one code word under its block's scale byte) with ``nvfp4_pool.decode_chunk``: the
values ExecuTorch's ``triton::kv_scratch`` decodes, bit for bit (``nvfp4_pool``), so the output is the BF16 path's
over those values.  Zero-filled rows decode to zeros.

Fragment maps (thread lane = 4*g + c), the mma's own: k-step s of QK^T covers dims [16s, 16s + 16) (the query words
of head h0 + 8r at dims 16s + 8half + 2c, +1); n-tile i of a block covers keys [8i, 8i + 8); k-step kk of PV covers
keys [16kk, 16kk + 16); n-tile j of the output covers dims [8j, 8j + 8), so a thread stores dims 8j + 2c, +1.  The
shared tiles hold one 256-byte row per key with its 16-byte chunks xor-swizzled by the row's low three bits, so the 8
rows an ``ldmatrix`` tile reads fall in 8 different bank groups.
"""

from __future__ import annotations

import cutlass
from cutlass import Float32
from cutlass import Int32
from cutlass import Int64
from cutlass import Uint32
import cutlass.cute as cute

from helion._compiler.cute._flash_row_mma_runtime import mma_bf16
from helion._compiler.cute._flash_row_mma_runtime import pack_bf16x2
from helion._compiler.cute.bf16_kv_attention_config import BF16_KV_ATTENTION_CHOICES
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_BF16
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_NVFP4
from helion._compiler.cute.bf16_kv_attention_config import KV_FORMAT_Q4_GS32_ZPF16
from helion._compiler.cute.bf16_kv_attention_config import NVFP4_SCALES_BYTES
from helion._compiler.cute.bf16_kv_attention_config import Q4_PAIRS_BYTES
from helion._compiler.cute.bf16_kv_attention_config import bf16_kv_attention_shared_kib
from helion._compiler.cute.bf16_kv_attention_config import packed_row_bytes
from helion._compiler.cute.bf16_kv_attention_config import q4_bf16_stages
from helion._compiler.cute.device.ptx import cp_async_8_zfill
from helion._compiler.cute.device.ptx import cp_async_16_zfill
from helion._compiler.cute.device.ptx import ldmatrix_x4
from helion._compiler.cute.device.ptx import ldmatrix_x4_trans
from helion._compiler.cute.device.ptx import lds_b32
from helion._compiler.cute.device.ptx import lds_v4_f32
from helion._compiler.cute.device.ptx import mask_key_after
from helion._compiler.cute.device.ptx import ptx_op
from helion._compiler.cute.device.ptx import stg_b32
from helion._compiler.cute.device.ptx import stg_lo_b16
from helion._compiler.cute.device.ptx import sts_v4_b32
from helion._compiler.cute.device.ptx import sts_v4_f32
from helion._compiler.cute.nvfp4_pool import decode_chunk as nvfp4_decode_chunk
from helion._compiler.cute.q4_gs32_zpf16 import decode_chunk
from helion._compiler.cute.sm120_nvfp4_attention_runtime import and_b32
from helion._compiler.cute.sm120_nvfp4_attention_runtime import ex2
from helion._compiler.cute.sm120_nvfp4_attention_runtime import ex2_ftz
from helion._compiler.cute.sm120_nvfp4_attention_runtime import imax
from helion._compiler.cute.sm120_nvfp4_attention_runtime import imin
from helion._compiler.cute.sm120_nvfp4_attention_runtime import ldg_s32
from helion._compiler.cute.sm120_nvfp4_attention_runtime import ldg_u16
from helion._compiler.cute.sm120_nvfp4_attention_runtime import safe_max
from helion._compiler.cute.sm120_nvfp4_attention_runtime import visible_pair_mask
from helion._compiler.cute.sm120_nvfp4_attention_runtime import wrap
from helion._compiler.cute.sm120_nvfp4_attention_runtime import zero_unless_positive
from helion.runtime.cute.launch_descriptor import DRIVER_DEFAULT_SMEM_CARVEOUT

U = Uint32

trap = ptx_op(
    "trap",
    "trap;",
    (),
    side_effects=True,
    memory=False,
    doc="abort the launch (an operand that breaks the launch's contract)",
)

zero_unless_less = ptx_op(
    "zero_unless_less",
    "{.reg .pred p; setp.lt.s32 p, $2, $3; selp.s32 $0, $1, 0, p;}",
    (Int32, Int32, Int32),
    (Int32,),
    side_effects=False,
    memory=False,
    doc="$1 where $2 < $3, else 0",
)


select_s32 = ptx_op(
    "select_s32",
    "{.reg .pred p; setp.ne.s32 p, $1, 0; selp.s32 $0, $2, $3, p;}",
    (Int32, Int32, Int32),
    (Int32,),
    side_effects=False,
    memory=False,
    doc="$2 where $1 != 0, else $3",
)


def make_kernel(
    window: int,
    lk: int,
    columns: int,
    hkv: int,
    lq: int | None,
    P: int,
    BN: int,
    REV: bool,
    FAST_MATH: bool,
    CTAS: int = 1,
    TAIL: int = 0,
    SEGS: int = 1,
    MULTI: bool = False,
    KV_FORMAT: int = KV_FORMAT_BF16,
    VARLEN: bool = False,
    FIELD_STRIDES: tuple[int, ...] = (),
):
    """The ``@cute.jit`` launch of one problem: ``lq`` query positions over a pool of ``lk`` rows by ``columns``
    columns of ``hkv`` kv heads; a ``window`` > 0 sliding layer keeps key ``p`` in ring slot ``p % lk``; ``P`` query
    positions (warps) per CTA, ``BN`` keys per block, ``REV`` sweeps the newest keys first; ``FAST_MATH``
    (``Settings.fast_math``) lets exp2 flush results below the normal fp32 range; ``CTAS`` > 1 declares that many
    CTAs per SM to ptxas (``min_blocks_per_mp``), capping the registers per thread so they fit; ``TAIL`` > 0 runs the
    last ``TAIL`` position groups of each kv head as tail-split CTAs (``P`` = 4).  ``MULTI`` serves every one of the
    ``SEGS`` rows of the int32 ``seq_info`` table as a segment (else its first row, from query row 0), read at run
    time, so one compiled kernel serves every chunk of a prefill and every packing of a step.  ``KV_FORMAT``: the pool
    holds BF16 rows, or q4_gs32_zpf16 or NVFP4 rows (a global layer's flat history), decoded into the BF16 tiles; ``k``
    and ``v`` are then its codes views, each row's pairs (q4_gs32_zpf16) or scales (NVFP4) 64 bytes past its codes.
    Byte offsets are 64-bit; positions and ring slots are 32-bit (positions below 2**30).  A CTA's shared memory is
    ``bf16_kv_attention_shared_kib(BN, TAIL, KV_FORMAT)`` KiB.

    ``VARLEN`` (the source's layout-agnostic spelling) reads each segment's fields from int32 vectors of their own,
    ``FIELD_STRIDES`` elements apart (q_start, q_len, kv_base, kv_len, at the launch's ``qs``, ``ql``, ``kb`` and
    ``kl``), and the pool's row stride, in rows, from the int32 at ``rs`` at run time: key ``p`` of a segment is at row
    ``kv_base + (p % lk) * stride`` with a ring of ``lk`` > 0 slots, ``kv_base + p * stride`` with none (``lk`` 0), its
    window independent of the ring (``window`` 0: none) and its ``kv_len`` not clamped.  Otherwise ``qs`` holds the
    ``[SEGS, 4]`` table (``ql``, ``kb``, ``kl`` and ``rs`` are not read), ``columns`` is the row stride and ``kv_base``
    the column, a sliding layer has both a window and a ring of ``lk`` slots, and a global layer's ``kv_len`` is
    clamped to ``lk``: the same addresses for ``kv_base = col`` and ``stride = columns``, and the same arithmetic.

    ``lq`` None compiles one launch for every query length: the launch then takes ``lq`` (at least 1, any value; the
    grid is computed from it at launch) and the element strides of the query's and the output's q heads and rows (the
    head dim contiguous), and the query and output rows are read and written in 16-bit units, rows ``>= lq`` of the
    last position group skipped, so the two need no layout or alignment beyond their element type's.  The grid's
    ``(U + min(TAIL, U) * (P - 1)) * hkv`` CTAs, ``U = ceil(lq / P)`` position groups (``+ SEGS - 1`` with
    ``MULTI``), stay below 2**31 for the caller's ``lq``."""
    assert SEGS >= 1
    EXTRA = (
        SEGS - 1 if MULTI else 0
    )  # the groups beyond ceil(lq / P) a packing of lq rows into SEGS segments has
    DYN = lq is None
    assert BN in BF16_KV_ATTENTION_CHOICES["cute_bf16_kv_attn_bn"] and (
        DYN or lq % P == 0
    )
    NT = BN // 8
    KK = BN // 16
    nblk = 0 if DYN else lq // P
    if VARLEN:
        # a ring of lk slots (none: 0) and a window (none: 0), each on its own; kv_len as the vectors give it
        RING = lk > 0
        WINDOWED = window > 0
        CLAMP = False
        assert len(FIELD_STRIDES) == 4 and columns == 0
    else:
        # a sliding layer: a window and a ring of lk slots; a global layer: neither, its kv_len clamped to lk
        RING = window > 0
        WINDOWED = RING
        CLAMP = not RING
    Q4 = KV_FORMAT == KV_FORMAT_Q4_GS32_ZPF16
    NVFP4 = KV_FORMAT == KV_FORMAT_NVFP4
    PACKED = Q4 or NVFP4
    assert PACKED or KV_FORMAT == KV_FORMAT_BF16
    # packed storage is a global layer's flat history
    assert not (PACKED and (RING or WINDOWED))
    exp2 = ex2_ftz if FAST_MATH else ex2
    # packed storage: bytes of one token-head row, and of each cp.async packet of it (an 80-byte q4_gs32_zpf16 row is
    # five 16-byte packets; a 72-byte NVFP4 row, whose kv heads are 8-byte aligned only, nine 8-byte ones)
    PROW = packed_row_bytes(KV_FORMAT)
    PKT = 16 if Q4 else 8
    # bytes of one token-head row of the storage
    HEAD_BYTES = PROW if PACKED else 256
    ROW_BYTES = hkv * HEAD_BYTES
    # bytes between the rows of consecutive keys of a sequence (VARLEN: the row stride read at run time, in rows of
    # ROW_BYTES: ``slot_offset``)
    SLOT_BYTES = columns * ROW_BYTES
    TILE = BN * 256  # bytes of one block's K (or V) rows of one kv head
    STAGE_BYTES = 2 * TILE
    THREADS = 32 * P
    STAGES = 2  # double-buffered: the barrier before a block's compute also frees the stage the next copy refills
    assert (BN * 16) % THREADS == 0  # issue: whole 16-byte copies per thread
    # packed storage: the BF16 tile stages, then two stages of a block's packed K and V rows
    BSTAGES = q4_bf16_stages(BN) if PACKED else STAGES
    Q4_STAGE_BYTES = 2 * BN * PROW
    Q4_BASE = BSTAGES * STAGE_BYTES

    def ring_slot(key, base):
        # Every key a CTA reads lies in [lo_c, hi_c] with hi_c - lo_c < lk (lo_c >= kv_len - lk, hi_c < kv_len), so
        # with base = lk * (lo_c // lk) one conditional subtract gives key % lk.
        if not RING:
            return key
        return wrap(key - base, Int32(lk))

    def slot_offset(slot, sr):
        # the byte offset of a key's row from the sequence's first: slot rows of SLOT_BYTES, or (VARLEN) slot times
        # the run-time row stride sr rows of ROW_BYTES; slot * sr is part of the source's int32 row kv_base + slot *
        # sr, which lies in the flat view, and with kv_base >= 0 (the caller's contract) is below 2**31 itself
        if VARLEN:
            return Int64(slot * sr) * ROW_BYTES
        return Int64(slot) * SLOT_BYTES

    def oldest_key(first, kv_len):
        # the oldest key position first (the row's or the CTA's first query position) sees that the ring still
        # holds: past the window and the ring's newest lk keys, from 0
        if WINDOWED and RING:
            return imax(imax(first - (window - 1), kv_len - lk), Int32(0))
        if WINDOWED:
            return imax(first - (window - 1), Int32(0))
        if RING:
            return imax(kv_len - lk, Int32(0))
        return Int32(0)

    def block_start(it, lo_c, hi_c):
        if REV:  # newest keys first
            return hi_c + 1 - (it + 1) * BN
        return lo_c + it * BN

    def swizzled(row, chunk):
        # the 16-byte chunk of a 256-byte row, xor-swizzled by the row's low bits: the 8 rows an ldmatrix tile reads
        # land in 8 different bank groups
        return row * 256 + ((chunk ^ (row & 7)) * 16)

    @cute.jit
    def issue(
        n0,
        sdst,
        lo,
        hi,
        base,
        kh,
        vh,
        sr,
        tid,
        NTHREADS: cutlass.Constexpr,
        ROWS: cutlass.Constexpr,
    ):
        # thread tid's share (of NTHREADS) of the K and V rows of keys n0 .. n0 + ROWS - 1, into the tiles at sdst
        # (K, then V ROWS * 256 bytes on); keys outside [lo, hi] are zero-filled (no global read)
        for which in cutlass.range_constexpr(2):  # 0: K, 1: V
            src_head = kh if which == 0 else vh
            for i in cutlass.range_constexpr(ROWS * 16 // NTHREADS):
                idx = tid + NTHREADS * i
                r = idx // 16
                ch = idx % 16
                key = n0 + r
                # 16 bytes for a key in [lo, hi], else 0 (zero-filled)
                nbytes = zero_unless_less(
                    zero_unless_less(Int32(16), key, hi + 1), lo - 1, key
                )
                slot = ring_slot(imin(imax(key, lo), hi), base)
                src = src_head + slot_offset(slot, sr) + Int64(ch * 16)
                cp_async_16_zfill(
                    sdst + which * (ROWS * 256) + swizzled(r, ch), src, nbytes
                )

    @cute.jit
    def q4_packet(
        idx, n0, sdst, which, src_head, lo, hi, base, sr, ROWS: cutlass.Constexpr
    ):
        # packet idx (row idx // (PROW / PKT), its PKT-byte packet idx % (PROW / PKT)) of the packed K (which 0) or V
        # rows of keys n0 ..; a key outside [lo, hi] is zero-filled (no global read)
        r = idx // (PROW // PKT)
        ch = idx % (PROW // PKT)
        key = n0 + r
        nbytes = zero_unless_less(
            zero_unless_less(Int32(PKT), key, hi + 1), lo - 1, key
        )
        slot = ring_slot(imin(imax(key, lo), hi), base)
        src = src_head + slot_offset(slot, sr) + Int64(ch * PKT)
        dst = sdst + which * (ROWS * PROW) + r * PROW + ch * PKT
        if cutlass.const_expr(PKT == 16):
            cp_async_16_zfill(dst, src, nbytes)
        else:
            cp_async_8_zfill(dst, src, nbytes)

    @cute.jit
    def issue_q4(
        n0,
        sdst,
        lo,
        hi,
        base,
        kh,
        vh,
        sr,
        tid,
        NTHREADS: cutlass.Constexpr,
        ROWS: cutlass.Constexpr,
    ):
        # thread tid's share (of NTHREADS) of the packed K and V rows of keys n0 .. n0 + ROWS - 1, PROW / PKT packets
        # a row, into the stage at sdst (K, then V ROWS * PROW bytes on); keys outside [lo, hi] are zero-filled
        PACKETS = ROWS * (PROW // PKT)
        for which in cutlass.range_constexpr(2):  # 0: K, 1: V
            src_head = kh if which == 0 else vh
            for i in cutlass.range_constexpr((PACKETS + NTHREADS - 1) // NTHREADS):
                idx = tid + NTHREADS * i
                if cutlass.const_expr((i + 1) * NTHREADS <= PACKETS):
                    q4_packet(idx, n0, sdst, which, src_head, lo, hi, base, sr, ROWS)
                else:  # the last round's threads past the block's packets copy nothing
                    if idx < PACKETS:
                        q4_packet(
                            idx, n0, sdst, which, src_head, lo, hi, base, sr, ROWS
                        )

    @cute.jit
    def dequant(
        sq,
        sdst,
        tid,
        NTHREADS: cutlass.Constexpr,
        ROWS: cutlass.Constexpr,
    ):
        # thread tid's share of the BF16 decode of the packed K and V rows of a block (at sq, as issue_q4 stages them)
        # into the tiles at sdst (K, then V ROWS * 256 bytes on): one 16-byte chunk (8 dims, one code word under its
        # group's pair word) at a time, 16 consecutive threads the 16 chunks of a row, to the chunk's swizzled address
        for m in cutlass.range_constexpr(2 * ROWS * 16 // NTHREADS):
            dequant_chunk(sq, sdst, tid, m, NTHREADS, ROWS)

    @cute.jit
    def dequant_chunk(
        sq,
        sdst,
        tid,
        m: cutlass.Constexpr,
        NTHREADS: cutlass.Constexpr,
        ROWS: cutlass.Constexpr,
    ):
        # thread tid's chunk m of a block's decode (dequant): K's chunks first, then V's
        w, p = dequant_load(sq, tid, m, NTHREADS, ROWS)
        dequant_store(sdst, tid, w, p, m, NTHREADS, ROWS)

    @cute.jit
    def dequant_load(
        sq,
        tid,
        m: cutlass.Constexpr,
        NTHREADS: cutlass.Constexpr,
        ROWS: cutlass.Constexpr,
    ):
        # the code word of thread tid's chunk m (row idx // 16, chunk idx % 16), and the word of its group's pair
        # (q4_gs32_zpf16: chunks 4g .. 4g + 3 share group g's) or of its block's scale (NVFP4: the scale bytes of chunks
        # 8w .. 8w + 7, two chunks a block)
        PER = ROWS * 16 // NTHREADS
        idx = tid + NTHREADS * (m % PER)
        ch = idx % 16
        row = sq + (m // PER) * (ROWS * PROW) + (idx // 16) * PROW
        if cutlass.const_expr(NVFP4):
            return lds_b32(row + 4 * ch), lds_b32(
                row + NVFP4_SCALES_BYTES + 4 * (ch // 8)
            )
        return lds_b32(row + 4 * ch), lds_b32(row + Q4_PAIRS_BYTES + 4 * (ch // 4))

    @cute.jit
    def dequant_store(
        sdst,
        tid,
        w,
        p,
        m: cutlass.Constexpr,
        NTHREADS: cutlass.Constexpr,
        ROWS: cutlass.Constexpr,
    ):
        # chunk m decoded from its words, to its swizzled address in the BF16 tile
        PER = ROWS * 16 // NTHREADS
        idx = tid + NTHREADS * (m % PER)
        if cutlass.const_expr(NVFP4):
            # the chunk's block scale is byte (ch // 2) % 4 of its scale word: a prmt selector copying it twice
            d = nvfp4_decode_chunk(w, p, Uint32((((idx % 16) // 2) % 4) * 0x11))
        else:
            d = decode_chunk(w, p)
        sts_v4_b32(
            sdst + (m // PER) * (ROWS * 256) + swizzled(idx // 16, idx % 16),
            d[0],
            d[1],
            d[2],
            d[3],
        )

    def make_compute(NT, KK, VOFF):
        # the chunks of a block's decode each thread takes (DQ: interleaved with the MMAs of the block before: chunk m
        # after slot m % DQ_SLOTS, the slots its QK^T n-tiles and then its PV k-steps)
        DQ_CHUNKS = 2 * (8 * NT) * 16 // THREADS
        DQ_SLOTS = NT + KK

        @cute.jit
        def compute(
            n0,
            masked: cutlass.Constexpr,
            sk,
            lo_w,
            hi_w,
            scale_log2,
            g,
            c,
            lane,
            qa,
            sc,
            pa,
            acc,
            st,
            dq_src,
            dq_dst,
            tid,
            dq_live,
            DQ: cutlass.Constexpr,
        ):
            # DQ (q4_gs32_zpf16, two BF16 stages): while dq_live, also decode the next block's packed rows at dq_src into
            # its BF16 stage at dq_dst, a share of the thread's chunks after each n-tile's MMAs, so the decode issues
            # among the tensor work instead of stalling it behind the barrier
            sv = sk + VOFF
            # DQ: the next block's words are read up front, so the decode between the MMAs waits on no shared load (past
            # the sweep's last block they are a stale stage's, read and not decoded)
            words = []
            if cutlass.const_expr(DQ):
                for m in cutlass.range_constexpr(DQ_CHUNKS):
                    words.append(dequant_load(dq_src, tid, m, THREADS, BN))
            # ---- S = Q K^T: K fragments by ldmatrix (n-tile i: keys 8i..8i+7; two k-steps per x4) ----
            for i in cutlass.range_constexpr(4 * NT):
                sc[i] = Float32(0.0)
            t = lane // 8
            rr = lane % 8
            for i in cutlass.range_constexpr(NT):
                for s2 in cutlass.range_constexpr(4):
                    kf = ldmatrix_x4(sk + swizzled(8 * i + rr, 4 * s2 + t))
                    for h in cutlass.range_constexpr(2):
                        s = 2 * s2 + h
                        r4 = mma_bf16(
                            qa[2 * s],
                            qa[16 + 2 * s],
                            qa[2 * s + 1],
                            qa[16 + 2 * s + 1],
                            kf[2 * h],
                            kf[2 * h + 1],
                            sc[4 * i],
                            sc[4 * i + 1],
                            sc[4 * i + 2],
                            sc[4 * i + 3],
                        )
                        for e in cutlass.range_constexpr(4):
                            sc[4 * i + e] = r4[e]
                if cutlass.const_expr(DQ):
                    if dq_live:
                        for m in cutlass.range_constexpr(i, DQ_CHUNKS, DQ_SLOTS):
                            dequant_store(
                                dq_dst, tid, words[m][0], words[m][1], m, THREADS, BN
                            )
            # ---- scale, mask, online softmax ----
            mx0 = st[0]
            mx1 = st[1]
            for i in cutlass.range_constexpr(NT):
                for e in cutlass.range_constexpr(2):
                    kraw = n0 + 8 * i + 2 * c + e
                    x0 = sc[4 * i + e] * scale_log2
                    x1 = sc[4 * i + 2 + e] * scale_log2
                    if cutlass.const_expr(masked):
                        x0 = mask_key_after(mask_key_after(x0, lo_w, kraw), kraw, hi_w)
                        x1 = mask_key_after(mask_key_after(x1, lo_w, kraw), kraw, hi_w)
                    sc[4 * i + e] = x0
                    sc[4 * i + 2 + e] = x1
                    mx0 = cute.arch.fmax(mx0, x0)
                    mx1 = cute.arch.fmax(mx1, x1)
            for o in cutlass.range_constexpr(2):
                mx0 = cute.arch.fmax(mx0, cute.arch.shuffle_sync_bfly(mx0, 1 << o))
                mx1 = cute.arch.fmax(mx1, cute.arch.shuffle_sync_bfly(mx1, 1 << o))
            sm0 = safe_max(mx0)
            sm1 = safe_max(mx1)
            al0 = exp2(st[0] - sm0)
            al1 = exp2(st[1] - sm1)
            st[0] = mx0
            st[1] = mx1
            ls0 = Float32(0.0)
            ls1 = Float32(0.0)
            for i in cutlass.range_constexpr(NT):
                p00 = exp2(sc[4 * i] - sm0)
                p01 = exp2(sc[4 * i + 1] - sm0)
                p10 = exp2(sc[4 * i + 2] - sm1)
                p11 = exp2(sc[4 * i + 3] - sm1)
                ls0 = ls0 + p00 + p01
                ls1 = ls1 + p10 + p11
                pa[2 * i] = pack_bf16x2(p00, p01)
                pa[2 * i + 1] = pack_bf16x2(p10, p11)
            st[2] = st[2] * al0 + ls0
            st[3] = st[3] * al1 + ls1
            if cute.arch.vote_any_sync((al0 < Float32(1.0)) | (al1 < Float32(1.0))):
                for j in cutlass.range_constexpr(16):
                    acc[4 * j] = acc[4 * j] * al0
                    acc[4 * j + 1] = acc[4 * j + 1] * al0
                    acc[4 * j + 2] = acc[4 * j + 2] * al1
                    acc[4 * j + 3] = acc[4 * j + 3] * al1
            # ---- O += P V: V fragments by ldmatrix.trans (two n-tiles of 8 dims per x4) ----
            for kk in cutlass.range_constexpr(KK):
                a0 = pa[4 * kk]
                a1 = pa[4 * kk + 1]
                a2 = pa[4 * kk + 2]
                a3 = pa[4 * kk + 3]
                if cutlass.const_expr(masked):
                    # the V halves of keys outside this warp's range are zeroed (a main CTA's block holds the CTA's union
                    # of ranges; a tail-split warp's holds its own part, zero-filled past it, so there this only repeats
                    # that): a hidden key adds nothing even where its V is not finite (its P is 0, and 0 * inf is NaN)
                    m0 = visible_pair_mask(n0 + 16 * kk + 2 * c, lo_w, hi_w)
                    m1 = visible_pair_mask(n0 + 16 * kk + 8 + 2 * c, lo_w, hi_w)
                for j2 in cutlass.range_constexpr(8):
                    vf = ldmatrix_x4_trans(
                        sv + swizzled(16 * kk + 8 * (t % 2) + rr, 2 * j2 + t // 2)
                    )
                    for h in cutlass.range_constexpr(2):
                        j = 2 * j2 + h
                        b0 = vf[2 * h]
                        b1 = vf[2 * h + 1]
                        if cutlass.const_expr(masked):
                            b0 = and_b32(b0, m0)
                            b1 = and_b32(b1, m1)
                        r4 = mma_bf16(
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            acc[4 * j],
                            acc[4 * j + 1],
                            acc[4 * j + 2],
                            acc[4 * j + 3],
                        )
                        for e in cutlass.range_constexpr(4):
                            acc[4 * j + e] = r4[e]
                if cutlass.const_expr(DQ):
                    if dq_live:
                        for m in cutlass.range_constexpr(NT + kk, DQ_CHUNKS, DQ_SLOTS):
                            dequant_store(
                                dq_dst, tid, words[m][0], words[m][1], m, THREADS, BN
                            )

        return compute

    compute = make_compute(NT, KK, TILE)
    # TAIL: the last TAIL position groups of each kv head (the lightest, positions 0 .. TAIL * P - 1, scheduled last)
    # run as one-position CTAs whose P warps split the position's keys into P parts (blocks of TBN keys in each
    # warp's own shared-memory slot) and merge their softmax states in shared memory, so the grid's last wave is made
    # of short CTAs
    assert TAIL == 0 or P == 4
    if not DYN:
        TAIL = min(TAIL, nblk + EXTRA)
    # keys per block of a tail-split warp, staged in its own shared-memory slot
    TBN = 16
    compute_tail = make_compute(TBN // 8, TBN // 16, TBN * 256)
    NMAIN = nblk - TAIL  # an unsegmented static launch's main (whole) CTAs per kv head
    GRID_X = nblk + EXTRA - TAIL + TAIL * P
    SMEM_BYTES = bf16_kv_attention_shared_kib(BN, TAIL, KV_FORMAT) * 1024
    # a tail-split warp's slots: its BF16 tiles (all warps' first), then, over packed storage, its packed rows
    TAIL_SLOT = 2 * TBN * 256
    TAIL_Q4_SLOT = 2 * TBN * PROW
    assert (
        BSTAGES * STAGE_BYTES + 2 * Q4_STAGE_BYTES if PACKED else STAGES * STAGE_BYTES
    ) <= SMEM_BYTES and (
        TAIL == 0 or P * (TAIL_SLOT + (TAIL_Q4_SLOT if PACKED else 0)) <= SMEM_BYTES
    )

    def row_bounds(qi, q_len, q_offset, kv_len):
        # a position's visible keys [lo, hi] (hi = -1 for a row past the segment)
        qpos = q_offset + qi
        hi = zero_unless_less(imin(qpos, kv_len - 1) + 1, qi, q_len) - 1
        lo = oldest_key(qpos, kv_len)
        return lo, hi

    @cute.jit
    def load_q(q, row0, qi, extent, h0, c, qa, hs, rs):
        # the query fragments in the mma's own k order: word (r, s, half) holds dims 16s + 8half + 2c, +1 of head
        # h0 + 8r, of packed row row0 + qi; a position at or past extent reads nothing
        if cutlass.const_expr(not DYN and not MULTI):
            for r in cutlass.range_constexpr(2):
                qrow = q + (Int64(h0 + 8 * r) * lq + qi) * 256 + Int64(4 * c)
                for s in cutlass.range_constexpr(8):
                    for half in cutlass.range_constexpr(2):
                        qa[r * 16 + 2 * s + half] = Uint32(
                            ldg_s32(qrow + 32 * s + 16 * half)
                        )
        elif cutlass.const_expr(not DYN):
            # a segment's rows of a static layout: 32-bit reads
            for w in cutlass.range_constexpr(32):
                qa[w] = Uint32(0)
            if qi < extent:
                for r in cutlass.range_constexpr(2):
                    qrow = (
                        q
                        + (Int64(h0 + 8 * r) * lq + Int64(row0) + qi) * 256
                        + Int64(4 * c)
                    )
                    for s in cutlass.range_constexpr(8):
                        for half in cutlass.range_constexpr(2):
                            qa[r * 16 + 2 * s + half] = Uint32(
                                ldg_s32(qrow + 32 * s + 16 * half)
                            )
        else:
            # a runtime layout: head and row strides hs, rs (elements), 16-bit reads
            for w in cutlass.range_constexpr(32):
                qa[w] = Uint32(0)
            if qi < extent:
                for r in cutlass.range_constexpr(2):
                    qrow = (
                        q
                        + (Int64(h0 + 8 * r) * hs + (Int64(row0) + qi) * rs) * 2
                        + Int64(4 * c)
                    )
                    for s in cutlass.range_constexpr(8):
                        for half in cutlass.range_constexpr(2):
                            at = qrow + 32 * s + 16 * half
                            qa[r * 16 + 2 * s + half] = ldg_u16(at) | (
                                ldg_u16(at + 2) << 16
                            )

    @cute.jit
    def store_out(out, row0, qi, extent, h0, c, st, acc, hs, rs):
        # ---- epilogue: n-tile j holds dims 8j + 2c, +1 ----
        l0 = st[2]
        l1 = st[3]
        for o in cutlass.range_constexpr(2):
            l0 = l0 + cute.arch.shuffle_sync_bfly(l0, 1 << o)
            l1 = l1 + cute.arch.shuffle_sync_bfly(l1, 1 << o)
        inv = [
            zero_unless_positive(Float32(1.0) / l0, l0),
            zero_unless_positive(Float32(1.0) / l1, l1),
        ]
        if cutlass.const_expr(not DYN and not MULTI):
            for r in cutlass.range_constexpr(2):
                orow = out + (Int64(h0 + 8 * r) * lq + qi) * 256 + Int64(4 * c)
                for j in cutlass.range_constexpr(16):
                    stg_b32(
                        orow + 16 * j,
                        pack_bf16x2(
                            acc[4 * j + 2 * r] * inv[r], acc[4 * j + 2 * r + 1] * inv[r]
                        ),
                    )
        elif cutlass.const_expr(not DYN):
            # a segment's rows of a static layout: 32-bit writes; a position at or past extent writes nothing
            if qi < extent:
                for r in cutlass.range_constexpr(2):
                    orow = (
                        out
                        + (Int64(h0 + 8 * r) * lq + Int64(row0) + qi) * 256
                        + Int64(4 * c)
                    )
                    for j in cutlass.range_constexpr(16):
                        stg_b32(
                            orow + 16 * j,
                            pack_bf16x2(
                                acc[4 * j + 2 * r] * inv[r],
                                acc[4 * j + 2 * r + 1] * inv[r],
                            ),
                        )
        else:
            # a runtime layout (load_q): 16-bit writes; a position at or past extent writes nothing
            if qi < extent:
                for r in cutlass.range_constexpr(2):
                    orow = (
                        out
                        + (Int64(h0 + 8 * r) * hs + (Int64(row0) + qi) * rs) * 2
                        + Int64(4 * c)
                    )
                    for j in cutlass.range_constexpr(16):
                        pair = pack_bf16x2(
                            acc[4 * j + 2 * r] * inv[r], acc[4 * j + 2 * r + 1] * inv[r]
                        )
                        stg_lo_b16(orow + 16 * j, pair)
                        stg_lo_b16(orow + 16 * j + 2, pair >> 16)

    @cute.jit
    def q4_sweep(
        ntile,
        lo_c,
        hi_c,
        lo_w,
        hi_w,
        partial,
        args,
        scale_log2,
        g,
        c,
        lane,
        tidx,
        sbase,
        qa,
        sc,
        pa,
        acc,
        st,
    ):
        # q4_gs32_zpf16 storage: block i's packed rows land in packed stage i % 2 (issue_q4, at sq + (i % 2) *
        # Q4_STAGE_BYTES) and decode into BF16 stage i % BSTAGES (dequant), which the compute reads
        sq = sbase + Q4_BASE
        if cutlass.const_expr(BSTAGES == 2):
            # blocks 0 and 1 in flight, block 0 decoded before the sweep
            if ntile > 0:
                issue_q4(block_start(0, lo_c, hi_c), sq, *args)
            cute.arch.cp_async_commit_group()
            if ntile > 1:
                issue_q4(block_start(1, lo_c, hi_c), sq + Q4_STAGE_BYTES, *args)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()
            if ntile > 0:
                dequant(sq, sbase, tidx, THREADS, BN)
            for it in cutlass.range(ntile, unroll=1):
                # block it + 1's packed rows landed; the barrier publishes them and block it's decode, and tells every
                # warp is past block it - 1, whose BF16 stage block it + 1 decodes into; block it's packed stage, which
                # the copy issued next refills, was decoded before it
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                if it + 2 < ntile:
                    issue_q4(
                        block_start(it + 2, lo_c, hi_c),
                        sq + (it % 2) * Q4_STAGE_BYTES,
                        *args,
                    )
                cute.arch.cp_async_commit_group()
                # block it + 1 decodes among block it's QK^T MMAs (compute's DQ)
                n0 = block_start(it, lo_c, hi_c)
                state = (sbase + (it % BSTAGES) * STAGE_BYTES, lo_w, hi_w, scale_log2, g, c, lane, qa, sc, pa, acc, st,
                         sq + ((it + 1) % 2) * Q4_STAGE_BYTES, sbase + ((it + 1) % BSTAGES) * STAGE_BYTES, tidx,
                         it + 1 < ntile, True)  # fmt: skip
                if (it == 0) | (it + 2 >= ntile) | partial:
                    compute(n0, True, *state)
                else:
                    compute(n0, False, *state)
        else:
            # one BF16 stage: a block decodes between two barriers, its successor's packed rows in flight
            if ntile > 0:
                issue_q4(block_start(0, lo_c, hi_c), sq, *args)
            cute.arch.cp_async_commit_group()
            for it in cutlass.range(ntile, unroll=1):
                # block it's packed rows landed; the barrier publishes them and tells every warp is past block it - 1,
                # whose BF16 stage block it decodes into
                cute.arch.cp_async_wait_group(0)
                cute.arch.barrier()
                if it + 1 < ntile:
                    issue_q4(
                        block_start(it + 1, lo_c, hi_c),
                        sq + ((it + 1) % 2) * Q4_STAGE_BYTES,
                        *args,
                    )
                cute.arch.cp_async_commit_group()
                dequant(sq + (it % 2) * Q4_STAGE_BYTES, sbase, tidx, THREADS, BN)
                cute.arch.barrier()
                n0 = block_start(it, lo_c, hi_c)
                state = (sbase, lo_w, hi_w, scale_log2, g, c, lane, qa, sc, pa, acc, st, Int32(0), Int32(0), tidx, False,
                         False)  # fmt: skip
                if (it == 0) | (it + 2 >= ntile) | partial:
                    compute(n0, True, *state)
                else:
                    compute(n0, False, *state)

    @cute.jit
    def main_cta(
        qi0,
        row0,
        extent,
        lay,
        q,
        out,
        q_len,
        q_offset,
        kv_len,
        kh,
        vh,
        sr,
        h0,
        tidx,
        warp,
        lane,
        g,
        c,
        scale_log2,
        sbase,
        qa,
        sc,
        pa,
        acc,
        st,
    ):
        qi = qi0 + warp
        # this warp's visible keys [lo_w, hi_w] (empty for a row past the segment), and the CTA's union [lo_c, hi_c]
        lo_w, hi_w = row_bounds(qi, q_len, q_offset, kv_len)
        qlast = imin(qi0 + (P - 1), q_len - 1)
        hi_c = imin(q_offset + qlast, kv_len - 1)
        lo_c = Int32(0)
        base = Int32(0)
        if cutlass.const_expr(WINDOWED or RING):
            lo_c = oldest_key(q_offset + qi0, kv_len)
        if cutlass.const_expr(RING):
            base = (lo_c // lk) * lk
        ntile = zero_unless_less(
            (imax(hi_c - lo_c + 1, Int32(0)) + (BN - 1)) // BN, qi0, q_len
        )
        partial = qi0 + P > q_len  # some of the CTA's rows are past the segment
        load_q(q, row0, qi, extent, h0, c, qa, lay[1], lay[2])
        args = (lo_c, hi_c, base, kh, vh, sr, tidx, THREADS, BN)
        if cutlass.const_expr(PACKED):
            q4_sweep(ntile, lo_c, hi_c, lo_w, hi_w, partial, args, scale_log2, g, c, lane, tidx, sbase, qa, sc, pa,
                     acc, st)  # fmt: skip
        else:
            # blocks 0 .. STAGES - 2 in flight before the sweep
            for pre in cutlass.range_constexpr(STAGES - 1):
                if pre < ntile:
                    issue(
                        block_start(pre, lo_c, hi_c), sbase + pre * STAGE_BYTES, *args
                    )
                cute.arch.cp_async_commit_group()
            for it in cutlass.range(ntile, unroll=1):
                # block it's copies landed (at most STAGES - 2 later groups pending); the barrier also tells every warp is
                # past block it - 1, whose stage the copy issued next refills
                cute.arch.cp_async_wait_group(STAGES - 2)
                cute.arch.barrier()
                nxt = it + (STAGES - 1)
                if nxt < ntile:
                    issue(
                        block_start(nxt, lo_c, hi_c),
                        sbase + (nxt % STAGES) * STAGE_BYTES,
                        *args,
                    )
                cute.arch.cp_async_commit_group()
                sk = sbase + (it % STAGES) * STAGE_BYTES
                # only the sweep's first and last two blocks can hold keys outside this warp's range (the warps' ranges
                # differ by fewer than P keys at each end, P < BN), unless the CTA's last rows are past the segment: their
                # empty ranges are masked through the whole sweep
                n0 = block_start(it, lo_c, hi_c)
                state = (sk, lo_w, hi_w, scale_log2, g, c, lane, qa, sc, pa, acc, st, Int32(0), Int32(0), tidx,
                         False, False)  # fmt: skip
                if (it == 0) | (it + 2 >= ntile) | partial:
                    compute(n0, True, *state)
                else:
                    compute(n0, False, *state)
        store_out(out, row0, qi, extent, h0, c, st, acc, lay[3], lay[4])

    @cute.jit
    def tail_cta(
        qi,
        row0,
        extent,
        lay,
        q,
        out,
        q_len,
        q_offset,
        kv_len,
        kh,
        vh,
        sr,
        h0,
        tidx,
        warp,
        lane,
        g,
        c,
        scale_log2,
        sbase,
        qa,
        sc,
        pa,
        acc,
        st,
    ):
        lo, hi = row_bounds(qi, q_len, q_offset, kv_len)
        base = Int32(0)
        if cutlass.const_expr(RING):
            base = (lo // lk) * lk
        # warp w sweeps part w of [lo, hi], parts of a whole number of TBN-key blocks
        part = (((imax(hi - lo + 1, Int32(0)) + (P - 1)) // P + (TBN - 1)) // TBN) * TBN
        lo_w = lo + warp * part
        hi_w = imin(lo_w + part - 1, hi)
        nb = (imax(hi_w - lo_w + 1, Int32(0)) + (TBN - 1)) // TBN
        load_q(q, row0, qi, extent, h0, c, qa, lay[1], lay[2])
        wbase = sbase + warp * TAIL_SLOT
        # over packed storage, the warp's packed rows, past every warp's BF16 tiles
        wq = sbase + P * TAIL_SLOT + warp * TAIL_Q4_SLOT
        if cutlass.const_expr(PACKED):
            # block 0's packed rows in flight before the sweep; each block's copy is issued once the block before it
            # has decoded (the one packed slot is then free), so it lands while that block computes
            if nb > 0:
                n00 = lo_w
                if cutlass.const_expr(REV):
                    n00 = hi_w + 1 - TBN
                issue_q4(n00, wq, lo_w, hi_w, base, kh, vh, sr, lane, 32, TBN)
            cute.arch.cp_async_commit_group()
        for j in cutlass.range(nb, unroll=1):
            n0 = lo_w + j * TBN
            if cutlass.const_expr(REV):
                n0 = hi_w + 1 - (j + 1) * TBN
            if cutlass.const_expr(PACKED):
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_warp()
                dequant(wq, wbase, lane, 32, TBN)
                cute.arch.sync_warp()
                if j + 1 < nb:
                    n1 = n0 + TBN
                    if cutlass.const_expr(REV):
                        n1 = n0 - TBN
                    issue_q4(n1, wq, lo_w, hi_w, base, kh, vh, sr, lane, 32, TBN)
                cute.arch.cp_async_commit_group()
            else:
                issue(n0, wbase, lo_w, hi_w, base, kh, vh, sr, lane, 32, TBN)
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_warp()
            state = (wbase, lo_w, hi_w, scale_log2, g, c, lane, qa, sc, pa, acc, st, Int32(0), Int32(0), lane, False,
                     False)  # fmt: skip
            if (n0 < lo_w) | (n0 + (TBN - 1) > hi_w):
                compute_tail(n0, True, *state)
            else:
                compute_tail(n0, False, *state)
            cute.arch.sync_warp()
        # merge: warps 1 .. P - 1 hand their (m0, m1, l0, l1, acc) to warp 0 through shared memory
        cute.arch.barrier()
        if warp > 0:
            mbase = sbase + ((warp - 1) * 17) * 512 + lane * 16
            sts_v4_f32(mbase, st[0], st[1], st[2], st[3])
            for k4 in cutlass.range_constexpr(16):
                sts_v4_f32(
                    mbase + (k4 + 1) * 512,
                    acc[4 * k4],
                    acc[4 * k4 + 1],
                    acc[4 * k4 + 2],
                    acc[4 * k4 + 3],
                )
        cute.arch.barrier()
        if warp == 0:
            for w in cutlass.range_constexpr(P - 1):
                mbase = sbase + (w * 17) * 512 + lane * 16
                o = lds_v4_f32(mbase)
                mx0 = cute.arch.fmax(st[0], o[0])
                mx1 = cute.arch.fmax(st[1], o[1])
                sm0 = safe_max(mx0)
                sm1 = safe_max(mx1)
                a0 = exp2(st[0] - sm0)
                a1 = exp2(st[1] - sm1)
                b0 = exp2(o[0] - sm0)
                b1 = exp2(o[1] - sm1)
                st[0] = mx0
                st[1] = mx1
                st[2] = st[2] * a0 + o[2] * b0
                st[3] = st[3] * a1 + o[3] * b1
                for k4 in cutlass.range_constexpr(16):
                    x = lds_v4_f32(mbase + (k4 + 1) * 512)
                    acc[4 * k4] = acc[4 * k4] * a0 + x[0] * b0
                    acc[4 * k4 + 1] = acc[4 * k4 + 1] * a0 + x[1] * b0
                    acc[4 * k4 + 2] = acc[4 * k4 + 2] * a1 + x[2] * b1
                    acc[4 * k4 + 3] = acc[4 * k4 + 3] * a1 + x[3] * b1
            store_out(out, row0, qi, extent, h0, c, st, acc, lay[3], lay[4])

    @cute.kernel
    def attn_kernel(
        q: Int64,
        k: Int64,
        v: Int64,
        out: Int64,
        qs: Int64,
        ql: Int64,
        kb: Int64,
        kl: Int64,
        rs: Int64,
        scale_log2: Float32,
        lq_rt: Int32,
        q_hs: Int64,
        q_rs: Int64,
        o_hs: Int64,
        o_rs: Int64,
    ):
        # a runtime-length launch (lq None) reads its query length and layouts here; a static one folds its constants
        lay = (lq_rt, q_hs, q_rs, o_hs, o_rs)
        # the segments' fields: VARLEN's vectors (q_start, q_len, kv_base, kv_len at FIELD_STRIDES elements a
        # segment) and the row stride at rs; else the [SEGS, 4] seq_info table at qs
        info = qs
        if cutlass.const_expr(PACKED):
            # packed storage: k and v are the codes views, whose rows (codes and pairs or scales) are read in 16- or
            # 8-byte packets; abort unless they are 16-byte aligned (Helion's host code has staged such a storage
            # before the launch)
            if (k % 16 != 0) | (v % 16 != 0):
                trap()
        tidx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        # one-dimensional grid, kv heads innermost: unit u's CTAs for every kv head are adjacent, so the tail-split
        # units of every kv head come last
        unit = bx // hkv
        warp = tidx // 32
        lane = tidx % 32
        g = lane // 4
        c = lane % 4
        # the step's position groups: the segment's (MULTI: every segment's, in seq_info's order), heaviest first
        groups = Int32(nblk)
        if cutlass.const_expr(DYN):
            groups = (lq_rt + (P - 1)) // P
        counts = []
        if cutlass.const_expr(MULTI):
            groups = Int32(0)
            for sg in cutlass.range_constexpr(SEGS):
                if cutlass.const_expr(VARLEN):
                    n_rows = ldg_s32(ql + Int64(4 * FIELD_STRIDES[1] * sg))
                else:
                    n_rows = ldg_s32(info + (16 * sg + 4))
                n = (imax(n_rows, Int32(0)) + (P - 1)) // P
                counts.append(n)
                groups = groups + n
        tl = cutlass.min(groups, Int32(TAIL))
        nmain = groups - tl
        if cutlass.const_expr(not DYN and not MULTI):
            tl = Int32(TAIL)
            nmain = Int32(NMAIN)
        # this CTA's group and, in a tail-split unit, its position's rank in the group
        group = select_s32(
            zero_unless_less(Int32(1), nmain - 1, unit),
            nmain + (unit - nmain) // P,
            unit,
        )
        rank = (unit - nmain) % P
        # the group's segment and its rank among the segment's groups
        seg = Int32(0)
        gs = group
        nseg = groups
        if cutlass.const_expr(MULTI):
            first = Int32(0)
            for sg in cutlass.range_constexpr(SEGS):
                hit = zero_unless_less(
                    zero_unless_less(Int32(1), group, first + counts[sg]),
                    first - 1,
                    group,
                )
                seg = select_s32(hit, Int32(sg), seg)
                gs = select_s32(hit, group - first, gs)
                nseg = select_s32(hit, counts[sg], nseg)
                first = first + counts[sg]
        if cutlass.const_expr(VARLEN):
            # each field at its vector's baked element stride (below 2**31: 64-bit byte offsets)
            q_len = ldg_s32(ql + Int64(seg) * Int64(4 * FIELD_STRIDES[1]))
            col = ldg_s32(kb + Int64(seg) * Int64(4 * FIELD_STRIDES[2]))
            kv_len = ldg_s32(kl + Int64(seg) * Int64(4 * FIELD_STRIDES[3]))
            # the run-time row stride, in rows of the pool
            sr = ldg_s32(rs)
        else:
            row = info + Int64(seg) * 16
            q_len = ldg_s32(row + 4)
            col = ldg_s32(row + 8)
            kv_len = ldg_s32(row + 12)
            sr = Int32(0)  # not read: the row stride is the constant columns
        row0 = Int32(0)
        extent = lq_rt
        if cutlass.const_expr(not DYN):
            extent = Int32(lq)
        if cutlass.const_expr(MULTI):
            # the segment's rows of the packed step; past q_len, rows of another segment (or none)
            if cutlass.const_expr(VARLEN):
                row0 = ldg_s32(qs + Int64(seg) * Int64(4 * FIELD_STRIDES[0]))
            else:
                row0 = ldg_s32(row)
            extent = imax(q_len, Int32(0))
        q_offset = kv_len - q_len
        if cutlass.const_expr(CLAMP):
            kv_len = imin(kv_len, Int32(lk))
        qi0 = (nseg - 1 - gs) * P  # the group's first position: heaviest groups first
        kvh = bx % hkv
        # 64-bit: the matcher's grid bound allows more kv heads than 32-bit head and byte offsets hold
        h0 = Int64(kvh) * 16 + g
        # the sequence's first row (its column, VARLEN its base row) and the kv head's
        kh = k + Int64(col) * ROW_BYTES + Int64(kvh) * HEAD_BYTES
        vh = v + Int64(col) * ROW_BYTES + Int64(kvh) * HEAD_BYTES
        qa = cute.make_rmem_tensor(32, Uint32)
        acc = cute.make_rmem_tensor(64, Float32)
        for j in cutlass.range_constexpr(16):
            for e in cutlass.range_constexpr(4):
                acc[4 * j + e] = Float32(0.0)
        st = cute.make_rmem_tensor(4, Float32)
        st[0] = Float32(-float("inf"))
        st[1] = Float32(-float("inf"))
        st[2] = Float32(0.0)
        st[3] = Float32(0.0)
        sc = cute.make_rmem_tensor(4 * NT, Float32)
        pa = cute.make_rmem_tensor(2 * NT, Uint32)
        tiles = cute.arch.alloc_smem(Uint32, SMEM_BYTES // 4, alignment=128)
        sbase = Int32(tiles.toint())
        args = (
            row0,
            extent,
            lay,
            q,
            out,
            q_len,
            q_offset,
            kv_len,
            kh,
            vh,
            sr,
            h0,
            tidx,
            warp,
            lane,
            g,
            c,
            scale_log2,
            sbase,
            qa,
            sc,
            pa,
            acc,
            st,
        )
        if cutlass.const_expr(TAIL == 0 and not MULTI):
            main_cta(qi0, *args)
        elif cutlass.const_expr(TAIL == 0):
            # the CTAs past the step's groups exit
            if unit < nmain:
                main_cta(qi0, *args)
        else:
            if unit < nmain:
                main_cta(qi0, *args)
            elif unit < nmain + tl * P:
                # one position of the group, heaviest first
                tail_cta(qi0 + (P - 1) - rank, *args)

    def _launch(q, k, v, out, pos, scale_log2, lay, grid_x, stream):
        kernel = attn_kernel(q, k, v, out, *pos, scale_log2, *lay)
        if cutlass.const_expr(CTAS > 1):
            kernel.launch(
                grid=[grid_x * hkv, 1, 1],
                block=[THREADS, 1, 1],
                stream=stream,
                min_blocks_per_mp=CTAS,
                # the driver's "no preference": it sizes the carveout for the occupancy the other limits allow
                preferred_smem_carveout=DRIVER_DEFAULT_SMEM_CARVEOUT,
            )
        else:
            kernel.launch(
                grid=[grid_x * hkv, 1, 1], block=[THREADS, 1, 1], stream=stream
            )

    # Both launches take the segments' fields as five addresses (``attn_kernel``'s qs, ql, kb, kl and rs): VARLEN's
    # vectors and row stride, or the seq_info table at qs (the others not read; the host call passes the table's
    # address for each).

    @cute.jit
    def launch(
        q: Int64,
        k: Int64,
        v: Int64,
        out: Int64,
        qs: Int64,
        ql: Int64,
        kb: Int64,
        kl: Int64,
        rs: Int64,
        scale_log2: Float32,
        stream,
    ):
        lay = (Int32(lq), Int64(lq * 128), Int64(128), Int64(lq * 128), Int64(128))
        _launch(q, k, v, out, (qs, ql, kb, kl, rs), scale_log2, lay, GRID_X, stream)

    @cute.jit
    def launch_dynamic(
        q: Int64,
        k: Int64,
        v: Int64,
        out: Int64,
        qs: Int64,
        ql: Int64,
        kb: Int64,
        kl: Int64,
        rs: Int64,
        scale_log2: Float32,
        lq_rt: Int32,
        q_hs: Int64,
        q_rs: Int64,
        o_hs: Int64,
        o_rs: Int64,
        stream,
    ):
        # the grid: ceil(lq / P) position groups (+ SEGS - 1 with MULTI: the most a packing of lq rows into SEGS
        # segments has), the last min(TAIL, groups) of them tail-split into P one-position CTAs
        groups = (lq_rt + (P - 1)) // P + EXTRA
        grid_x = groups + cutlass.min(groups, Int32(TAIL)) * (P - 1)
        _launch(
            q,
            k,
            v,
            out,
            (qs, ql, kb, kl, rs),
            scale_log2,
            (lq_rt, q_hs, q_rs, o_hs, o_rs),
            grid_x,
            stream,
        )

    return launch_dynamic if DYN else launch
