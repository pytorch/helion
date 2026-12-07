# pyrefly: ignore-errors
# ruff: noqa: ANN001, ANN202
"""CuTe-DSL runtime: NVFP4-KV prefill attention on sm_120 (mma.sync f16, fp32 accumulate).

Semantics (those of the Helion source ``nvfp4_attention_sm120`` proves):
  * Positions come at run time from ``pos = [kv_len, q_offset]``: query row i is absolute position
    ``q_offset + i`` and sees the keys below ``kv_len`` (at most ``lk`` on a global layer's flat cache) and above
    ``q_offset + i - window`` on a sliding layer, whose ring of ``lk`` slots holds the newest ``lk`` keys.
  * K = E2M1 x E4M3 decoded exactly to fp16 (`cvt.rn.f16x2.e2m1x2`, `cvt.rn.f16x2.e4m3x2`, `mul.rn.f16x2`);
    the per-token K scale g and the score scale F (log2(e) folded in) are applied to the fp32 scores.
  * V: g folded into the per-16 block scale with one fp16 rounding, product rounded once (`mul.rn.f16x2`).
  * Online exp2 softmax, bf16 output; exp2 flushes results below the normal fp32 range only under
    ``Settings.fast_math``, as the generic lowering does.  The exponents use the source's safe max (0 while
    every score so far is -inf, which a visible score can be when it overflows) and the epilogue its
    ``l > 0 ? 1/l : 0``, so a query position that sees no key (older than the oldest key a sliding layer's ring
    still holds, or before position 0) or only -inf scores gives zeros.
  * The gated MXFP8 epilogue (``GATE_STRIDE``) writes the output projection's input instead: the bf16 output
    times bf16(sigmoid(gate)), rounded to bf16, then per 32 elements the UE8M0 scale of the source's MXFP8
    activation quantizer and the saturated E4M3 codes, with the instructions the model's Triton kernels use
    (``tl.sigmoid`` is ``1 / (1 + ex2.approx(-x log2 e))`` with ``div.full``), so the codes and scales are
    bit-identical to the unfused gate kernel and quantizer applied to this kernel's bf16 output.  One
    difference is the source's: its block maximum (``torch.amax``) propagates NaN, as the CuTe lowering of
    ``torch.amax`` does, while the Triton quantizer's ``tl.max`` drops it, so a block holding a NaN gets scale
    byte 254 here (NaN codes for the NaN elements, zeros for the others); NaN-free blocks are bit-identical.
  * A second difference, also with non-finite stored V only: the source loads, for every row of a query tile, the
    keys from the tile's first row's oldest to its last row's newest and multiplies the stored V of the keys a row
    does not see by p = 0, so an inf or NaN in such a key's V makes the row NaN, depending on the source's query
    block size (which the proof leaves free).  Here a row reads only its own visible keys and the keys clamped into
    them add nothing, so a row's output is computed over exactly its visible keys.  With finite V the two are equal.

Layout of the work (GQA packing): one warp owns ONE query position and the 16 q heads of one kv head
(the m16 rows of every mma are the 16 heads), so every decoded K/V fragment feeds all 16 heads and the
causal / window / ring mask is a per-column (key) predicate only.  Each warp sweeps exactly its visible
key range [lo, hi] (no fully masked blocks); the partial block at the end of the sweep reads the rows of
keys clamped into the range, so no load leaves the visible keys.  That block runs on its own after the others: it
masks those keys' scores to -inf and zeroes their V scales (so their decoded V words are zeros), so a clamped key adds
nothing to the PV MMAs even where the row it reads has a non-finite V (its p is 0, and 0 * inf is NaN).  The blocks
before it lie inside the range: they clamp and mask nothing.  Warps of one CTA are adjacent positions, so their K/V
reads hit L1.  No shared memory, no block barriers.

Fragment maps (thread lane = 4*g + c):
  QK^T k index permuted so thread c owns d in [32c, 32c+32): k-step s, pair 2c+{0,1} <-> d 32c+4s+{0,1},
  pair 2c+8+{0,1} <-> d 32c+4s+2+{0,1}; so thread c reads 16 contiguous packed K bytes per key.
  PV n index permuted: n-tile j, column n <-> d = 16n + j; thread g reads 8 contiguous packed V bytes
  (one scale block) per key; the epilogue owns d 32c+j and 32c+16+j (contiguous runs of 16).
"""

from __future__ import annotations

import struct

import cutlass
from cutlass import Float32
from cutlass import Int32
from cutlass import Int64
from cutlass import Uint32
import cutlass.cute as cute

from helion._compiler.cute._flash_row_mma_runtime import mma_f16
from helion._compiler.cute._flash_row_mma_runtime import pack_bf16x2
from helion._compiler.cute._flash_row_mma_runtime import pack_f16x2
from helion._compiler.cute._flash_row_mma_runtime import unpack_bf16x2
from helion._compiler.cute.device.ptx import mask_key_after
from helion._compiler.cute.device.ptx import ptx_op
from helion._compiler.cute.device.ptx import stg_v4_b32
from helion._compiler.cute.nvfp4_attention_config import NVFP4_ATTENTION_CHOICES

U = Uint32

ldg_v4 = ptx_op(
    "ldg_v4",
    "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
    (Int64,),
    (U, U, U, U),
    side_effects=False,
    memory=False,
    doc="16-byte read-only load",
)
ldg_v2 = ptx_op(
    "ldg_v2",
    "ld.global.nc.v2.b32 {$0, $1}, [$2];",
    (Int64,),
    (U, U),
    side_effects=False,
    memory=False,
    doc="8-byte read-only load",
)
ldg_u16 = ptx_op(
    "ldg_u16",
    "ld.global.nc.u16 $0, [$1];",
    (Int64,),
    (U,),
    side_effects=False,
    memory=False,
    doc="u16 load",
)
ldg_u8 = ptx_op(
    "ldg_u8",
    "ld.global.nc.u8 $0, [$1];",
    (Int64,),
    (U,),
    side_effects=False,
    memory=False,
    doc="u8 load",
)
ldg_f32 = ptx_op(
    "ldg_f32",
    "ld.global.nc.f32 $0, [$1];",
    (Int64,),
    (Float32,),
    side_effects=False,
    memory=False,
    doc="f32 load",
)
ldg_s32 = ptx_op(
    "ldg_s32",
    "ld.global.nc.s32 $0, [$1];",
    (Int64,),
    (Int32,),
    side_effects=False,
    memory=False,
    doc="s32 load (the run-time positions)",
)
zero_unless_positive = ptx_op(
    "zero_unless_positive",
    "{.reg .pred p; setp.gt.f32 p, $2, 0f00000000; selp.f32 $0, $1, 0f00000000, p;}",
    (Float32, Float32),
    (Float32,),
    side_effects=False,
    memory=False,
    doc="$1 where $2 > 0, else 0",
)
safe_max = ptx_op(
    "safe_max",
    "{.reg .pred p; setp.gt.f32 p, $1, 0fFF800000; selp.f32 $0, $1, 0f00000000, p;}",
    (Float32,),
    (Float32,),
    side_effects=False,
    memory=False,
    doc="$1 where $1 > -inf, else 0 (the source's safe_m: exp2 of -inf scores against it gives 0, not NaN)",
)
imax = ptx_op(
    "imax",
    "max.s32 $0, $1, $2;",
    (Int32, Int32),
    (Int32,),
    side_effects=False,
    memory=False,
    doc="max",
)
imin = ptx_op(
    "imin",
    "min.s32 $0, $1, $2;",
    (Int32, Int32),
    (Int32,),
    side_effects=False,
    memory=False,
    doc="min",
)
wrap = ptx_op(
    "wrap",
    "{.reg .pred p; .reg .s32 t; setp.ge.s32 p, $1, $2; sub.s32 t, $1, $2; selp.s32 $0, t, $1, p;}",
    (Int32, Int32),
    (Int32,),
    side_effects=False,
    memory=False,
    doc="ring slot of a key position below 2*Lk (one conditional subtract instead of an integer modulo)",
)
visible_pair_mask = ptx_op(
    "visible_pair_mask",
    "{.reg .pred p0, p1, p2, p3; .reg .b32 k1, lo16, hi16; setp.le.s32 p0, $2, $1; setp.le.s32 p1, $1, $3; "
    "and.pred p0, p0, p1; add.s32 k1, $1, 1; setp.le.s32 p2, $2, k1; setp.le.s32 p3, k1, $3; and.pred p2, p2, p3; "
    "selp.b32 lo16, 0x0000FFFF, 0, p0; selp.b32 hi16, 0xFFFF0000, 0, p2; or.b32 $0, lo16, hi16;}",
    (Int32, Int32, Int32),
    (U,),
    side_effects=False,
    memory=False,
    doc="the halves of a word packing keys $1 (low) and $1 + 1 (high) that lie in [$2, $3]: 0xFFFF per kept half",
)
and_b32 = ptx_op(
    "and_b32",
    "and.b32 $0, $1, $2;",
    (U, U),
    (U,),
    side_effects=False,
    memory=False,
    doc="$1 & $2",
)
ex2 = ptx_op(
    "ex2",
    "ex2.approx.f32 $0, $1;",
    (Float32,),
    (Float32,),
    side_effects=False,
    memory=False,
    doc="exp2 (results below the normal fp32 range kept)",
)
ex2_ftz = ptx_op(
    "ex2_ftz",
    "ex2.approx.ftz.f32 $0, $1;",
    (Float32,),
    (Float32,),
    side_effects=False,
    memory=False,
    doc="exp2 flushing results below the normal fp32 range (Settings.fast_math)",
)
bf2h = ptx_op(
    "bf2h",
    "{.reg .b16 lo, hi; .reg .f32 a, b; mov.b32 {lo, hi}, $1; cvt.f32.bf16 a, lo; cvt.f32.bf16 b, hi;"
    " cvt.rn.f16x2.f32 $0, b, a;}",
    (U,),
    (U,),
    side_effects=False,
    memory=False,
    doc="bf16x2 -> f16x2 (rn)",
)
kscale2 = ptx_op(
    "kscale2",
    "{.reg .b16 t; .reg .b32 h; cvt.u16.u32 t, $2; cvt.rn.f16x2.e4m3x2 h, t;"
    " prmt.b32 $0, h, h, 0x1010; prmt.b32 $1, h, h, 0x3232;}",
    (U,),
    (U, U),
    side_effects=False,
    memory=False,
    doc="two E4M3 block scales -> two broadcast f16x2 words",
)
kdec4 = ptx_op(
    "kdec4",
    "{.reg .b8 b0, b1, b2, b3; .reg .b32 h0, h1, h2, h3; mov.b32 {b0, b1, b2, b3}, $4;"
    " cvt.rn.f16x2.e2m1x2 h0, b0; cvt.rn.f16x2.e2m1x2 h1, b1;"
    " cvt.rn.f16x2.e2m1x2 h2, b2; cvt.rn.f16x2.e2m1x2 h3, b3;"
    " mul.rn.f16x2 $0, h0, $5; mul.rn.f16x2 $1, h1, $5; mul.rn.f16x2 $2, h2, $5; mul.rn.f16x2 $3, h3, $5;}",
    (U, U),
    (U, U, U, U),
    side_effects=False,
    memory=False,
    doc="4 packed E2M1 pairs x f16x2 scale -> 4 f16x2 words (exact)",
)
vscale2 = ptx_op(
    "vscale2",
    "{.reg .b16 ta, tb, la, xa, lb, xb; .reg .b32 ha, hb; .reg .f32 fa, fb;"
    " cvt.u16.u32 ta, $1; cvt.u16.u32 tb, $3; cvt.rn.f16x2.e4m3x2 ha, ta; cvt.rn.f16x2.e4m3x2 hb, tb;"
    " mov.b32 {la, xa}, ha; mov.b32 {lb, xb}, hb; cvt.f32.f16 fa, la; cvt.f32.f16 fb, lb;"
    " mul.rn.f32 fa, fa, $2; mul.rn.f32 fb, fb, $4; cvt.rn.f16x2.f32 $0, fb, fa;}",
    (U, Float32, U, Float32),
    (U,),
    side_effects=False,
    memory=False,
    doc="(E4M3 s_a * g_a, E4M3 s_b * g_b) rounded once to fp16 -> f16x2 (a low)",
)
_VDEC = (
    "{.reg .b8 a0, a1, a2, a3, c0, c1, c2, c3; .reg .b32 x0, x1, x2, x3, y0, y1, y2, y3, t;"
    " mov.b32 {a0, a1, a2, a3}, $8; mov.b32 {c0, c1, c2, c3}, $9;"
)
for _i in range(4):
    _VDEC += f" cvt.rn.f16x2.e2m1x2 x{_i}, a{_i}; cvt.rn.f16x2.e2m1x2 y{_i}, c{_i};"
for _i in range(4):
    _VDEC += (
        f" prmt.b32 t, x{_i}, y{_i}, 0x5410; mul.rn.f16x2 ${2 * _i}, t, $10;"
        f" prmt.b32 t, x{_i}, y{_i}, 0x7632; mul.rn.f16x2 ${2 * _i + 1}, t, $10;"
    )
_VDEC += "}"
vdec8 = ptx_op(
    "vdec8",
    _VDEC,
    (U, U, U),
    (U,) * 8,
    side_effects=False,
    memory=False,
    doc="4 packed E2M1 pairs of key a and key b -> 8 (key a, key b) f16x2 B words x (s_a, s_b)",
)

# ---- the gated MXFP8 epilogue: bit for bit the model's fused output-gate kernel (Triton's tl.sigmoid; every
# product rounded to bf16) and the source's MXFP8 activation quantizer ----
gated = ptx_op(
    "gated",
    "{.reg .b16 h; .reg .f32 s, o;"
    " cvt.rn.bf16.f32 h, $2; cvt.f32.bf16 o, h;"
    " mul.f32 s, $1, 0fBFB8AA3B; ex2.approx.f32 s, s; add.f32 s, s, 0f3F800000; div.full.f32 s, 0f3F800000, s;"
    " cvt.rn.bf16.f32 h, s; cvt.f32.bf16 s, h;"
    " mul.rn.f32 s, s, o; cvt.rn.bf16.f32 h, s; cvt.f32.bf16 $0, h;}",
    (Float32, Float32),
    (Float32,),
    side_effects=False,
    memory=False,
    doc="bf16(bf16(sigmoid($1)) * bf16($2)) as fp32; sigmoid as Triton's tl.sigmoid: 1 / (1 + ex2(-x log2 e))",
)
absmax = ptx_op(
    "absmax",
    "{.reg .f32 t; abs.f32 t, $2; max.NaN.f32 $0, $1, t;}",
    (Float32, Float32),
    (Float32,),
    side_effects=False,
    memory=False,
    doc="max($1, |$2|), NaN if either is NaN (the source's torch.amax; the cost of max.f32)",
)
_INV_448 = struct.unpack("<I", struct.pack("<f", 1.0 / 448.0))[0]
mx_exponent = ptx_op(
    "mx_exponent",
    "{.reg .f32 r; .reg .b32 b, x, e; .reg .pred p;"
    f" mul.rn.f32 r, $1, 0f{_INV_448:08X}; mov.b32 b, r; bfe.u32 x, b, 23, 8;"
    " and.b32 e, b, 0x7FFFFF; setp.ne.u32 p, e, 0; sub.s32 e, x, 127; @p add.s32 e, e, 1;"
    " setp.eq.u32 p, x, 0; @p mov.s32 e, -127; max.s32 e, e, -127; min.s32 $0, e, 127;}",
    (Float32,),
    (Int32,),
    side_effects=False,
    memory=False,
    doc="ceil(log2($1 * fp32(1/448))) from the fp32 bits (0 or subnormal -> -127), clamped to [-127, 127]",
)
mx_inv_scale = ptx_op(
    "mx_inv_scale",
    "{.reg .s32 t; neg.s32 t, $1; max.s32 t, t, -126; min.s32 t, t, 127; add.s32 t, t, 127; shl.b32 t, t, 23;"
    " mov.b32 $0, t;}",
    (Int32,),
    (Float32,),
    side_effects=False,
    memory=False,
    doc="2**-e as an exact fp32 (the exponent clamped to [-126, 127])",
)
e4m3x2 = ptx_op(
    "e4m3x2",
    "{.reg .b16 h; .reg .f32 a, b; mul.rn.f32 a, $1, $3; mul.rn.f32 b, $2, $3;"
    " cvt.rn.satfinite.e4m3x2.f32 h, b, a; cvt.u32.u16 $0, h;}",
    (Float32, Float32, Float32),
    (U,),
    side_effects=False,
    memory=False,
    doc="E4M3 codes of ($1 * $3, $2 * $3) rounded to nearest even, saturated ($1 in the low byte)",
)
pack16 = ptx_op(
    "pack16",
    "prmt.b32 $0, $1, $2, 0x5410;",
    (U, U),
    (U,),
    side_effects=False,
    memory=False,
    doc="low 16 bits of $1 | low 16 bits of $2 << 16",
)
stg_scale = ptx_op(
    "stg_scale",
    "{.reg .b16 t; .reg .b32 v; add.s32 v, $1, 127; cvt.u16.u32 t, v; st.global.u8 [$0], t;}",
    (Int64, Int32),
    side_effects=True,
    memory=True,
    doc="store the UE8M0 byte e + 127",
)


def make_kernel(
    window: int,
    lk: int,
    hkv: int,
    lq: int,
    P: int,
    BN: int,
    REV: bool,
    FAST_MATH: bool,
    GATE_STRIDE: int = 0,
):
    """The ``@cute.jit`` launch of one problem: ``lq`` query positions and a cache of ``lk`` rows per kv head; a
    ``window`` > 0 sliding layer keeps key ``pos`` in ring slot ``pos % lk``; ``P`` query positions (warps) per
    CTA, ``BN`` keys per block, ``REV`` sweeps the newest keys first; ``FAST_MATH`` (``Settings.fast_math``) lets
    exp2 flush results below the normal fp32 range.  ``kv_len`` and the query offset are read at run time from the
    int32 device tensor ``pos = [kv_len, q_offset]``, so one compiled kernel serves every chunk of a prefill.  Byte
    offsets within a kv head's K/V rows are 32-bit (``lk * 64 < 2**31``, which the matcher checks); positions are
    32-bit (below 2**30).  ``GATE_STRIDE`` > 0 selects the gated MXFP8 epilogue: the gate
    ``[lq, hkv * 16 * 128]`` bf16 has rows ``GATE_STRIDE`` elements apart, and the launch writes E4M3 codes
    ``[lq, hkv * 2048]`` and UE8M0 scales ``[lq, hkv * 64]`` instead of the bf16 output."""
    assert (
        BN in NVFP4_ATTENTION_CHOICES["cute_nvfp4_attn_bn"]
        and lq % P == 0
        and GATE_STRIDE % 8 == 0
    )
    NT = BN // 8
    KK = BN // 16
    nblk = lq // P
    RING = window > 0
    GATED = GATE_STRIDE > 0
    exp2 = ex2_ftz if FAST_MATH else ex2

    def address_key(key, lo, hi):
        # the key whose row is read: clamped into the visible range [lo, hi] (the score mask uses the raw key)
        return imax(key, lo) if REV else imin(key, hi)

    def row_key(key, lo, hi, tail):
        # every key of a block before the sweep's last lies in [lo, hi]: only the last block clamps
        return address_key(key, lo, hi) if tail else key

    def ring_slot(key, base):
        # Every key a warp reads lies in [lo, hi] with hi - lo < lk (lo >= kv_len - lk, hi < kv_len), so with
        # base = lk * (lo // lk) one conditional subtract gives key % lk.
        if not RING:
            return key
        return wrap(key - base, Int32(lk))

    @cute.kernel
    def attn_kernel(
        q: Int64,
        kq: Int64,
        ks: Int64,
        kg: Int64,
        vq: Int64,
        vs: Int64,
        vg: Int64,
        out: Int64,
        pos: Int64,
        gate: Int64,
        codes: Int64,
        scales: Int64,
        scale_log2: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        warp = tidx // 32
        lane = tidx % 32
        g = lane // 4
        c = lane % 4
        qi = (nblk - 1 - bx) * P + warp  # heaviest (latest) positions first
        kv_len = ldg_s32(pos)
        qpos = qi + ldg_s32(pos + 4)
        if cutlass.const_expr(not RING):
            kv_len = imin(kv_len, Int32(lk))  # the flat cache holds lk positions
        hi = imin(qpos, kv_len - 1)  # the newest visible key
        lo = Int32(0)  # the oldest visible key
        base = Int32(0)
        if cutlass.const_expr(RING):
            lo = imax(imax(qpos - (window - 1), kv_len - lk), Int32(0))
            base = (lo // lk) * lk
        # a query that sees no key (hi < lo) sweeps nothing and gives zeros
        ntile = (imax(hi - lo + 1, Int32(0)) + (BN - 1)) // BN
        kvh = by
        h0 = kvh * 16 + g
        head = Int64(kvh) * lk  # first K/V row of this kv head
        kqh = kq + head * 64
        ksh = ks + head * 8
        kgh = kg + head * 4
        vqh = vq + head * 64
        vsh = vs + head * 8
        vgh = vg + head * 4

        qa = cute.make_rmem_tensor(32, Uint32)
        for r in cutlass.range_constexpr(2):
            qaddr = q + ((Int64(h0 + 8 * r) * lq + qi) * 256 + Int64(64 * c))
            for v in cutlass.range_constexpr(4):
                qw = ldg_v4(qaddr + 16 * v)
                for i in cutlass.range_constexpr(4):
                    qa[r * 16 + 4 * v + i] = bf2h(qw[i])

        acc = cute.make_rmem_tensor(64, Float32)
        for i in cutlass.range_constexpr(64):
            acc[i] = Float32(0.0)
        st = cute.make_rmem_tensor(4, Float32)  # m0, m1, l0, l1
        st[0] = Float32(-float("inf"))
        st[1] = Float32(-float("inf"))
        st[2] = Float32(0.0)
        st[3] = Float32(0.0)
        sc = cute.make_rmem_tensor(4 * NT, Float32)
        pa = cute.make_rmem_tensor(2 * NT, Uint32)

        # The sweep's last block is the only one that can hold keys outside [lo, hi]: it runs on its own after the
        # others (tail = 1), clamps those keys' rows into the range, masks their scores and zeroes their V scales.
        # The blocks before it need none of that.
        for tail in cutlass.range_constexpr(2):
            first = imax(ntile - 1, Int32(0)) if tail else Int32(0)
            for it in cutlass.range(first, ntile if tail else ntile - 1, unroll=1):
                n0 = lo + it * BN
                if cutlass.const_expr(
                    REV
                ):  # newest keys first: warps of different CTAs start on different keys
                    n0 = hi + 1 - (it + 1) * BN
                # ---- S = Q K^T (16 heads x BN keys) ----
                for i in cutlass.range_constexpr(4 * NT):
                    sc[i] = Float32(0.0)
                for i in cutlass.range_constexpr(NT):
                    slot = ring_slot(row_key(n0 + 8 * i + g, lo, hi, tail), base)
                    kw = ldg_v4(kqh + Int64(slot * 64 + 16 * c))
                    s01 = kscale2(ldg_u16(ksh + Int64(slot * 8 + 2 * c)))
                    for w in cutlass.range_constexpr(4):
                        b = kdec4(kw[w], s01[w // 2])
                        for hs in cutlass.range_constexpr(2):
                            s = 2 * w + hs
                            r4 = mma_f16(
                                qa[2 * s],
                                qa[16 + 2 * s],
                                qa[2 * s + 1],
                                qa[16 + 2 * s + 1],
                                b[2 * hs],
                                b[2 * hs + 1],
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
                        slot = ring_slot(row_key(kraw, lo, hi, tail), base)
                        gk = ldg_f32(kgh + Int64(slot * 4)) * scale_log2
                        x0 = sc[4 * i + e] * gk
                        x1 = sc[4 * i + 2 + e] * gk
                        if cutlass.const_expr(tail and REV):
                            x0 = mask_key_after(x0, lo, kraw)
                            x1 = mask_key_after(x1, lo, kraw)
                        elif cutlass.const_expr(tail):
                            x0 = mask_key_after(x0, kraw, hi)
                            x1 = mask_key_after(x1, kraw, hi)
                        sc[4 * i + e] = x0
                        sc[4 * i + 2 + e] = x1
                        mx0 = cute.arch.fmax(mx0, x0)
                        mx1 = cute.arch.fmax(mx1, x1)
                for o in cutlass.range_constexpr(2):
                    mx0 = cute.arch.fmax(mx0, cute.arch.shuffle_sync_bfly(mx0, 1 << o))
                    mx1 = cute.arch.fmax(mx1, cute.arch.shuffle_sync_bfly(mx1, 1 << o))
                # exponents against the source's safe max: a row whose scores so far are all -inf (a visible score
                # can overflow) keeps p = alpha = 0 instead of exp2(-inf - -inf) = NaN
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
                    # C layout of n-tiles (2kk, 2kk+1) == A layout of k-step kk
                    pa[2 * i] = pack_f16x2(p00, p01)
                    pa[2 * i + 1] = pack_f16x2(p10, p11)
                st[2] = st[2] * al0 + ls0
                st[3] = st[3] * al1 + ls1
                for j in cutlass.range_constexpr(16):
                    acc[4 * j] = acc[4 * j] * al0
                    acc[4 * j + 1] = acc[4 * j + 1] * al0
                    acc[4 * j + 2] = acc[4 * j + 2] * al1
                    acc[4 * j + 3] = acc[4 * j + 3] * al1
                # ---- O += P V ----
                for kk in cutlass.range_constexpr(KK):
                    a0 = pa[4 * kk]
                    a1 = pa[4 * kk + 1]
                    a2 = pa[4 * kk + 2]
                    a3 = pa[4 * kk + 3]
                    vw = []
                    vsc = []
                    for kb in cutlass.range_constexpr(
                        2
                    ):  # keys 2c+{0,1} (b0) and 2c+8+{0,1} (b1)
                        slots = []
                        for e in cutlass.range_constexpr(2):
                            key = n0 + 16 * kk + 8 * kb + 2 * c + e
                            slots.append(ring_slot(row_key(key, lo, hi, tail), base))
                        wa = ldg_v2(vqh + Int64(slots[0] * 64 + 8 * g))
                        wb = ldg_v2(vqh + Int64(slots[1] * 64 + 8 * g))
                        s2 = vscale2(
                            ldg_u8(vsh + Int64(slots[0] * 8 + g)),
                            ldg_f32(vgh + Int64(slots[0] * 4)),
                            ldg_u8(vsh + Int64(slots[1] * 8 + g)),
                            ldg_f32(vgh + Int64(slots[1] * 4)),
                        )
                        if cutlass.const_expr(tail):
                            # a clamped key's scale is zeroed (selected away, not multiplied: it may be inf), so
                            # its decoded V words are zeros
                            s2 = and_b32(
                                s2,
                                visible_pair_mask(
                                    n0 + 16 * kk + 8 * kb + 2 * c, lo, hi
                                ),
                            )
                        vw.append((wa, wb))
                        vsc.append(s2)
                    for u in cutlass.range_constexpr(2):
                        B0 = vdec8(vw[0][0][u], vw[0][1][u], vsc[0])
                        B1 = vdec8(vw[1][0][u], vw[1][1][u], vsc[1])
                        for t in cutlass.range_constexpr(8):
                            j = 8 * u + t
                            r4 = mma_f16(
                                a0,
                                a1,
                                a2,
                                a3,
                                B0[t],
                                B1[t],
                                acc[4 * j],
                                acc[4 * j + 1],
                                acc[4 * j + 2],
                                acc[4 * j + 3],
                            )
                            for e in cutlass.range_constexpr(4):
                                acc[4 * j + e] = r4[e]
        # ---- epilogue ----
        l0 = st[2]
        l1 = st[3]
        for o in cutlass.range_constexpr(2):
            l0 = l0 + cute.arch.shuffle_sync_bfly(l0, 1 << o)
            l1 = l1 + cute.arch.shuffle_sync_bfly(l1, 1 << o)
        inv = [Float32(1.0) / l0, Float32(1.0) / l1]
        # l = 0 (no visible key, or only -inf scores) leaves acc = 0: the output is 0, as in the source
        inv = [zero_unless_positive(inv[0], l0), zero_unless_positive(inv[1], l1)]
        if cutlass.const_expr(GATED):
            # Row qi of the o_proj input: thread (g, c) owns dims [32c, 32c + 32) of heads h0 and h0 + 8, i.e.
            # exactly two 32-element MXFP8 blocks (block 4h + c of the row).
            for r in cutlass.range_constexpr(2):
                col = (h0 + 8 * r) * 128 + 32 * c
                gaddr = gate + (Int64(qi) * GATE_STRIDE + Int64(col)) * 2
                gv = []
                for v in cutlass.range_constexpr(4):
                    gw = ldg_v4(gaddr + 16 * v)
                    for i in cutlass.range_constexpr(4):
                        lo_hi = unpack_bf16x2(gw[i])
                        gv.extend((lo_hi[0], lo_hi[1]))
                y = []
                amax = Float32(0.0)
                for k in cutlass.range_constexpr(
                    32
                ):  # dim 32c + k: acc of n-tile k % 16, half k // 16
                    yk = gated(gv[k], acc[4 * (k % 16) + 2 * r + k // 16] * inv[r])
                    y.append(yk)
                    amax = absmax(amax, yk)
                e = mx_exponent(amax)
                inv_scale = mx_inv_scale(e)
                words = []
                for m in cutlass.range_constexpr(8):
                    words.append(
                        pack16(
                            e4m3x2(y[4 * m], y[4 * m + 1], inv_scale),
                            e4m3x2(y[4 * m + 2], y[4 * m + 3], inv_scale),
                        )
                    )
                caddr = codes + (Int64(qi) * (hkv * 2048) + Int64(col))
                stg_v4_b32(caddr, words[0], words[1], words[2], words[3])
                stg_v4_b32(caddr + 16, words[4], words[5], words[6], words[7])
                stg_scale(scales + (Int64(qi) * (hkv * 64) + Int64(col // 32)), e)
        else:
            for r in cutlass.range_constexpr(2):
                obase = out + ((Int64(h0 + 8 * r) * lq + qi) * 256 + Int64(64 * c))
                for half in cutlass.range_constexpr(
                    2
                ):  # d 32c+j (c0 / c2) and 32c+16+j (c1 / c3)
                    e = 2 * r + half
                    wds = []
                    for m in cutlass.range_constexpr(8):
                        wds.append(
                            pack_bf16x2(
                                acc[4 * (2 * m) + e] * inv[r],
                                acc[4 * (2 * m + 1) + e] * inv[r],
                            )
                        )
                    stg_v4_b32(obase + 32 * half, wds[0], wds[1], wds[2], wds[3])
                    stg_v4_b32(obase + 32 * half + 16, wds[4], wds[5], wds[6], wds[7])

    @cute.jit
    def launch(
        q: Int64,
        kq: Int64,
        ks: Int64,
        kg: Int64,
        vq: Int64,
        vs: Int64,
        vg: Int64,
        out: Int64,
        pos: Int64,
        scale_log2: Float32,
        stream,
    ):
        attn_kernel(
            q,
            kq,
            ks,
            kg,
            vq,
            vs,
            vg,
            out,
            pos,
            Int64(0),
            Int64(0),
            Int64(0),
            scale_log2,
        ).launch(grid=[nblk, hkv, 1], block=[32 * P, 1, 1], stream=stream)

    @cute.jit
    def launch_gate_mxfp8(
        q: Int64,
        kq: Int64,
        ks: Int64,
        kg: Int64,
        vq: Int64,
        vs: Int64,
        vg: Int64,
        pos: Int64,
        gate: Int64,
        codes: Int64,
        scales: Int64,
        scale_log2: Float32,
        stream,
    ):
        attn_kernel(
            q, kq, ks, kg, vq, vs, vg, Int64(0), pos, gate, codes, scales, scale_log2
        ).launch(grid=[nblk, hkv, 1], block=[32 * P, 1, 1], stream=stream)

    return launch_gate_mxfp8 if GATED else launch
