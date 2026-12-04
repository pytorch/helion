# pyrefly: ignore-errors
# ruff: noqa: ANN001, ANN202
"""CuTe-DSL runtime: BF16-KV pool prefill attention on sm_120 (mma.sync bf16, fp32 accumulate).

Semantics (those of the Helion source ``bf16_kv_attention_sm120`` proves, ExecuTorch's ``triton::sdpa_varlen`` on BF16
storage for a step of one segment):
  * The segment comes at run time from the first row ``(0, q_len, col, kv_end)`` of the int32 ``seq_info``: query row
    i is absolute position ``kv_end - q_len + i`` and sees the keys below ``kv_end`` (at most ``lk`` on a global
    layer's flat history) and above ``position - window`` on a sliding layer, whose ring of ``lk`` slots holds the
    newest ``lk`` keys; rows ``i >= q_len`` give zeros.
  * Key ``p`` of the sequence lives in pool row ``slot * columns + col`` (``slot = p % lk`` on a ring, ``p`` on a
    flat history) of the ``[lk * columns, hkv, 128]`` bf16 K and V storage.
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
from helion._compiler.cute.device.ptx import cp_async_16_zfill
from helion._compiler.cute.device.ptx import ldmatrix_x4
from helion._compiler.cute.device.ptx import ldmatrix_x4_trans
from helion._compiler.cute.device.ptx import mask_key_after
from helion._compiler.cute.device.ptx import ptx_op
from helion._compiler.cute.device.ptx import stg_b32
from helion._compiler.cute.sm120_nvfp4_attention_runtime import and_b32
from helion._compiler.cute.sm120_nvfp4_attention_runtime import ex2
from helion._compiler.cute.sm120_nvfp4_attention_runtime import ex2_ftz
from helion._compiler.cute.sm120_nvfp4_attention_runtime import imax
from helion._compiler.cute.sm120_nvfp4_attention_runtime import imin
from helion._compiler.cute.sm120_nvfp4_attention_runtime import ldg_s32
from helion._compiler.cute.sm120_nvfp4_attention_runtime import safe_max
from helion._compiler.cute.sm120_nvfp4_attention_runtime import visible_pair_mask
from helion._compiler.cute.sm120_nvfp4_attention_runtime import wrap
from helion._compiler.cute.sm120_nvfp4_attention_runtime import zero_unless_positive
from helion.runtime.cute.launch_descriptor import DRIVER_DEFAULT_SMEM_CARVEOUT

U = Uint32

zero_unless_less = ptx_op(
    "zero_unless_less",
    "{.reg .pred p; setp.lt.s32 p, $2, $3; selp.s32 $0, $1, 0, p;}",
    (Int32, Int32, Int32),
    (Int32,),
    side_effects=False,
    memory=False,
    doc="$1 where $2 < $3, else 0",
)


def make_kernel(
    window: int,
    lk: int,
    columns: int,
    hkv: int,
    lq: int,
    P: int,
    BN: int,
    REV: bool,
    FAST_MATH: bool,
    CTAS: int = 1,
):
    """The ``@cute.jit`` launch of one problem: ``lq`` query positions over a pool of ``lk`` rows by ``columns``
    columns of ``hkv`` kv heads; a ``window`` > 0 sliding layer keeps key ``p`` in ring slot ``p % lk``; ``P`` query
    positions (warps) per CTA, ``BN`` keys per block, ``REV`` sweeps the newest keys first; ``FAST_MATH``
    (``Settings.fast_math``) lets exp2 flush results below the normal fp32 range; ``CTAS`` > 1 declares that many
    CTAs per SM to ptxas (``min_blocks_per_mp``), capping the registers per thread so they fit.  The segment is read
    at run time from the first row of the int32 ``seq_info`` table, so one compiled kernel serves every chunk of a
    prefill.  Byte offsets are 64-bit; positions and ring slots are 32-bit (positions below 2**30).  The CTA's shared
    tiles take ``4 * BN * 256`` bytes (two stages of K and V)."""
    assert BN in BF16_KV_ATTENTION_CHOICES["cute_bf16_kv_attn_bn"] and lq % P == 0
    NT = BN // 8
    KK = BN // 16
    nblk = lq // P
    RING = window > 0
    exp2 = ex2_ftz if FAST_MATH else ex2
    ROW_BYTES = hkv * 256
    SLOT_BYTES = columns * ROW_BYTES
    TILE = BN * 256  # bytes of one block's K (or V) rows of one kv head
    STAGE_BYTES = 2 * TILE
    THREADS = 32 * P
    STAGES = 2  # double-buffered: the barrier before a block's compute also frees the stage the next copy refills
    COPIES = (2 * BN * 16) // THREADS  # 16-byte copies per thread per block (K and V)
    assert (BN * 16) % THREADS == 0

    def ring_slot(key, base):
        # Every key a CTA reads lies in [lo_c, hi_c] with hi_c - lo_c < lk (lo_c >= kv_len - lk, hi_c < kv_len), so
        # with base = lk * (lo_c // lk) one conditional subtract gives key % lk.
        if not RING:
            return key
        return wrap(key - base, Int32(lk))

    def block_start(it, lo_c, hi_c):
        if REV:  # newest keys first
            return hi_c + 1 - (it + 1) * BN
        return lo_c + it * BN

    def swizzled(row, chunk):
        # the 16-byte chunk of a 256-byte row, xor-swizzled by the row's low bits: the 8 rows an ldmatrix tile reads
        # land in 8 different bank groups
        return row * 256 + ((chunk ^ (row & 7)) * 16)

    @cute.jit
    def issue(n0, sdst, lo_c, hi_c, base, kh, vh, tidx):
        # this thread's share of the block's K and V rows, keys outside [lo_c, hi_c] zero-filled (no global read)
        for which in cutlass.range_constexpr(2):  # 0: K, 1: V
            src_head = kh if which == 0 else vh
            for i in cutlass.range_constexpr(COPIES // 2):
                idx = tidx + THREADS * i
                r = idx // 16
                ch = idx % 16
                key = n0 + r
                # 16 bytes for a key in [lo_c, hi_c], else 0 (zero-filled)
                nbytes = zero_unless_less(
                    zero_unless_less(Int32(16), key, hi_c + 1), lo_c - 1, key
                )
                slot = ring_slot(imin(imax(key, lo_c), hi_c), base)
                src = src_head + Int64(slot) * SLOT_BYTES + Int64(ch * 16)
                cp_async_16_zfill(sdst + which * TILE + swizzled(r, ch), src, nbytes)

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
    ):
        sv = sk + TILE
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
                # the V halves of keys outside this warp's range are zeroed (the block holds the CTA's union of
                # ranges): a hidden key adds nothing even where its V is not finite (its P is 0, and 0 * inf is NaN)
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

    @cute.kernel
    def attn_kernel(
        q: Int64, k: Int64, v: Int64, out: Int64, info: Int64, scale_log2: Float32
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        g = lane // 4
        c = lane % 4
        qi0 = (nblk - 1 - bx) * P  # heaviest (latest) positions first
        qi = qi0 + warp
        q_len = ldg_s32(info + 4)
        col = ldg_s32(info + 8)
        kv_len = ldg_s32(info + 12)
        q_offset = kv_len - q_len
        if cutlass.const_expr(not RING):
            kv_len = imin(kv_len, Int32(lk))
        # this warp's visible keys [lo_w, hi_w] (empty for a row past the segment), and the CTA's union [lo_c, hi_c]
        qpos = q_offset + qi
        hi_w = zero_unless_less(imin(qpos, kv_len - 1) + 1, qi, q_len) - 1
        lo_w = Int32(0)
        qlast = imin(qi0 + (P - 1), q_len - 1)
        hi_c = imin(q_offset + qlast, kv_len - 1)
        lo_c = Int32(0)
        base = Int32(0)
        if cutlass.const_expr(RING):
            lo_w = imax(imax(qpos - (window - 1), kv_len - lk), Int32(0))
            lo_c = imax(imax(q_offset + qi0 - (window - 1), kv_len - lk), Int32(0))
            base = (lo_c // lk) * lk
        ntile = zero_unless_less(
            (imax(hi_c - lo_c + 1, Int32(0)) + (BN - 1)) // BN, qi0, q_len
        )
        partial = qi0 + P > q_len  # some of the CTA's rows are past the segment
        kvh = by
        h0 = kvh * 16 + g
        kh = k + Int64(col) * ROW_BYTES + Int64(kvh * 256)
        vh = v + Int64(col) * ROW_BYTES + Int64(kvh * 256)
        # the query fragments in the mma's own k order: word (r, s, half) holds dims 16s + 8half + 2c, +1 of head h0 + 8r
        qa = cute.make_rmem_tensor(32, Uint32)
        for r in cutlass.range_constexpr(2):
            qrow = q + (Int64(h0 + 8 * r) * lq + qi) * 256 + Int64(4 * c)
            for s in cutlass.range_constexpr(8):
                for half in cutlass.range_constexpr(2):
                    qa[r * 16 + 2 * s + half] = Uint32(
                        ldg_s32(qrow + 32 * s + 16 * half)
                    )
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
        tiles = cute.arch.alloc_smem(Uint32, STAGES * STAGE_BYTES // 4, alignment=128)
        sbase = Int32(tiles.toint())
        args = (lo_c, hi_c, base, kh, vh, tidx)
        # blocks 0 .. STAGES - 2 in flight before the sweep
        for pre in cutlass.range_constexpr(STAGES - 1):
            if pre < ntile:
                issue(block_start(pre, lo_c, hi_c), sbase + pre * STAGE_BYTES, *args)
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
            state = (sk, lo_w, hi_w, scale_log2, g, c, lane, qa, sc, pa, acc, st)
            if (it == 0) | (it + 2 >= ntile) | partial:
                compute(n0, True, *state)
            else:
                compute(n0, False, *state)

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
        for r in cutlass.range_constexpr(2):
            orow = out + (Int64(h0 + 8 * r) * lq + qi) * 256 + Int64(4 * c)
            for j in cutlass.range_constexpr(16):
                stg_b32(
                    orow + 16 * j,
                    pack_bf16x2(
                        acc[4 * j + 2 * r] * inv[r], acc[4 * j + 2 * r + 1] * inv[r]
                    ),
                )

    @cute.jit
    def launch(
        q: Int64,
        k: Int64,
        v: Int64,
        out: Int64,
        info: Int64,
        scale_log2: Float32,
        stream,
    ):
        if cutlass.const_expr(CTAS > 1):
            attn_kernel(q, k, v, out, info, scale_log2).launch(
                grid=[nblk, hkv, 1],
                block=[THREADS, 1, 1],
                stream=stream,
                min_blocks_per_mp=CTAS,
                # the driver's "no preference": it sizes the carveout for the occupancy the other limits allow
                preferred_smem_carveout=DRIVER_DEFAULT_SMEM_CARVEOUT,
            )
        else:
            attn_kernel(q, k, v, out, info, scale_log2).launch(
                grid=[nblk, hkv, 1], block=[THREADS, 1, 1], stream=stream
            )

    return launch
