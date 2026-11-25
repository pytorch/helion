# This module holds Metal code ported from llama.cpp (ggml/src/ggml-metal),
# under the MIT License:
#
# MIT License
#
# Copyright (c) 2023-2024 The ggml authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# The port is ExecuTorch's (backends/mlx/custom_kernel_ops/gguf/q6k at
# ExecuTorch 8c3f75df): Copyright (c) Meta Platforms, Inc. and affiliates,
# under the BSD-style license of ExecuTorch, as is Helion.

"""llama.cpp's Q6_K Metal kernels, run through MLX, as the benchmark's MLX
provider for GGUF Q6_K weights (MLX has no Q6_K format).

The sources are ExecuTorch's ports (backends/mlx/custom_kernel_ops/gguf/q6k at
ExecuTorch 8c3f75df, BSD-licensed, Copyright (c) Meta Platforms, Inc. and
affiliates) of llama.cpp's ``kernel_mul_mv_q6_K_f32_impl`` (one activation
row) and ``kernel_mul_mm`` (more rows) and of its ``block_q6_K`` struct and
``dequantize_q6_K``, which are MIT-licensed (Copyright (c) 2023-2024 The ggml
authors).  ExecuTorch launches them as MLX ``MetalKernelNode``s; this module
launches the same sources, grids and template arguments with
``mx.fast.metal_kernel``.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING
from typing import Callable
from typing import cast

if TYPE_CHECKING:
    import mlx.core as mx

MATVEC_NSG = 2  # simdgroups per threadgroup of the mat-vec kernel
MATVEC_ROWS = 2  # output rows per simdgroup (the kernel's N_R0)
MATMUL_NR0 = 64  # weight rows per mat-mat threadgroup
MATMUL_NR1 = 32  # activation rows per mat-mat threadgroup

HEADER = r"""
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)

typedef matrix<bfloat, 2, 4> bfloat2x4;
template<typename T> struct vec2x4;
template<> struct vec2x4<float>   { using type = float2x4;  };
template<> struct vec2x4<half>    { using type = half2x4;   };
template<> struct vec2x4<bfloat>  { using type = bfloat2x4; };

#define QK_K 256

typedef struct {
    uint8_t ql[QK_K/2];      // lower 4 bits
    uint8_t qh[QK_K/4];      // upper 2 bits
    int8_t  scales[QK_K/16]; // per-16-element sub-block scales
    half    d;               // super-block scale
} block_q6_K;

// Vectorized Q6_K dequantize: decodes 16 values per call into a 4x4 half
// register. Ported from llama.cpp dequantize_q6_K. `il` ranges 0..15 and
// selects which 16-element slice of the 256-element block to decode.
inline void dequantize_q6_K_16(device const block_q6_K * xb, short il,
                               thread half4x4 & reg) {
    const half d_all = xb->d;
    device const uint16_t * ql = (device const uint16_t *)xb->ql;
    device const uint16_t * qh = (device const uint16_t *)xb->qh;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    ql = ql + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh = qh + 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2 * ((il/2))];
    il = (il/2) & 3;

    const uint32_t kmask1 = il>1 ? (il>2 ? 0xC0C0C0C0 : 0x30303030) : (il>0 ? 0x0C0C0C0C : 0x03030303);
    const uint32_t kmask2 = il>1 ? 0xF0F0F0F0 : 0x0F0F0F0F;
    const float coeff = d_all * sc;
    const float ml = coeff * 32.f;
    const float dl0 = coeff;
    const float dl1 = dl0 / 256.f;
    const float dl2 = dl0 / (256.f * 256.f);
    const float dl3 = dl0 / (256.f * 256.f * 256.f);
    const uint8_t shr_h = il>2 ? 2 : 0;
    const uint8_t shl_h = il>1 ? 0 : (il>0 ? 2 : 4);
    const uint8_t shr_l = il>1 ? 4 : 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t  low = (ql[2*i] | (uint32_t)(ql[2*i+1] << 16)) & kmask2;
        const uint32_t high = (qh[2*i] | (uint32_t)(qh[2*i+1] << 16)) & kmask1;
        const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
        reg[i][0] = (half)(dl0 *  ((half)(q & 0xFF))       - ml);
        reg[i][1] = (half)(dl1 * ((float)(q & 0xFF00))     - ml);
        reg[i][2] = (half)(dl2 * ((float)(q & 0xFF0000))   - ml);
        reg[i][3] = (half)(dl3 * ((float)(q & 0xFF000000)) - ml);
    }
}
"""

MATVEC_SOURCE = r"""
    const ushort tiisg = thread_index_in_simdgroup;
    const ushort sgitg = simdgroup_index_in_threadgroup;
    const uint   m     = thread_position_in_grid.y;
    const uint   tgx   = thread_position_in_grid.x / (32u * NSG);
    const int    nb    = K / QK_K;
    const int    first_row = (int)(tgx * NSG + sgitg) * N_R0;

    const short tid = tiisg / 2;
    const short ix  = tiisg % 2;
    const short ip  = tid / 8;          // 0 or 1 (which 128-half)
    const short il  = tid % 8;
    const short l0  = 4 * il;
    const short is  = 8 * ip + l0 / 16;

    const short y_offset   = 128 * ip + l0;
    const short q_offset_l =  64 * ip + l0;
    const short q_offset_h =  32 * ip + l0;

    device const block_q6_K * xrows = (device const block_q6_K *) weight;
    device const InT * yy = x + (uint)m * (uint)K;

    float sumf[N_R0];
    for (short r = 0; r < N_R0; ++r) { sumf[r] = 0.f; }

    float yl[16];
    for (int i = ix; i < nb; i += 2) {
        device const InT * yb = yy + i * QK_K + y_offset;
        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = (float) yb[l +  0];
            yl[4*l + 1] = (float) yb[l + 32];
            yl[4*l + 2] = (float) yb[l + 64];
            yl[4*l + 3] = (float) yb[l + 96];
        }

        for (short row = 0; row < N_R0; ++row) {
            const int r = first_row + row;
            if (r >= N) { break; }
            device const block_q6_K * blk = xrows + (uint)r * nb + i;
            device const uint8_t * q1 = blk->ql + q_offset_l;
            device const uint8_t * q2 = q1 + 32;
            device const uint8_t * qh = blk->qh + q_offset_h;
            device const int8_t  * sc = blk->scales + is;
            const float d = (float) blk->d;

            float4 sums = {0.f, 0.f, 0.f, 0.f};
            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * (float)((int8_t)((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32);
                sums[1] += yl[4*l + 1] * (float)((int8_t)((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32);
                sums[2] += yl[4*l + 2] * (float)((int8_t)((q1[l] >> 4)  | ((qh[l] & 0x30) << 0)) - 32);
                sums[3] += yl[4*l + 3] * (float)((int8_t)((q2[l] >> 4)  | ((qh[l] & 0xC0) >> 2)) - 32);
            }
            sumf[row] += d * (sums[0]*sc[0] + sums[1]*sc[2] + sums[2]*sc[4] + sums[3]*sc[6]);
        }
    }

    for (short row = 0; row < N_R0; ++row) {
        const int r = first_row + row;
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && r < N) {
            out[(uint)m * N + r] = (InT)(tot);
        }
    }
"""

MATMUL_SOURCE = r"""
    constexpr short NR0 = 64;   // weight/output rows per tile (N dim)
    constexpr short NR1 = 32;   // activation rows per tile (M dim)
    constexpr short NK  = 32;   // K-chunk per iteration
    constexpr short NL  = 16;   // Q6_K: QK_K / 16
    constexpr short NL0 = NK / 16;  // = 2 — dequant iterations per thread for weight
    constexpr short NL1 = NK / 8;   // = 4 — load iterations per thread for activation

    threadgroup half sa[4096];  // NR0 * NK weight tile; reused as NR1*NR0 float output staging (8 KB)
    threadgroup half sb[1024];  // NR1 * NK activation tile (strided by 64): 16 ib slots * 64

    const ushort tid   = thread_index_in_threadgroup;   // 0..127
    const ushort sgitg = simdgroup_index_in_threadgroup; // 0..3

    const uint r0 = thread_position_in_grid.y * NR0;  // first weight row
    const uint r1 = (thread_position_in_grid.x / 128u) * NR1;  // first activation row

    // M (number of activation rows) read at runtime.
    int M = 1;
    for (uint d = 0; d + 1 < x_ndim; ++d) { M *= (int) x_shape[d]; }

    const int nb = K / QK_K;

    // Clamp tile edges.
    const short nr0 = (N - (int)r0 < NR0) ? (N - (int)r0) : NR0;
    const short nr1 = (M - (int)r1 < NR1) ? (M - (int)r1) : NR1;

    // Thread → element mapping for cooperative loads.
    const short lr0 = ((short)(tid / NL0) < nr0) ? (short)(tid / NL0) : (nr0 - 1);  // 0..63
    const short lr1 = ((short)(tid / NL1) < nr1) ? (short)(tid / NL1) : (nr1 - 1);  // 0..31

    short il0 = tid % NL0;
    short il  = il0;  // current dequant sub-block index within Q6_K block

    const short offset1 = il0 / NL;  // always 0 for NL=16, NL0=2

    // Pointer to weight block for this thread's assigned row.
    device const block_q6_K * wblk = (device const block_q6_K *) weight
        + (uint)(r0 + lr0) * nb + offset1;

    // Pointer to activation row for this thread.
    const short iy = 8 * (tid % NL1);
    device const InT * yp = x + (uint)(r1 + lr1) * (uint)K + iy;

    // Accumulator: 8 simdgroup 8x8 matrices (4 sgitg configs x 2 sub-tiles).
    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; ++i) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        // --- Cooperative load: dequantized weight tile (NR0 x NK) into sa ---
        half4x4 temp_a;
        dequantize_q6_K_16(wblk, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short i = 0; i < 16; ++i) {
            const short sx = 2 * il0 + i / 8;
            const short sy = (tid / NL0) / 8;
            const short lx = (tid / NL0) % 8;
            const short ly = i % 8;
            const short ib = 8 * sx + sy;
            *(sa + 64 * ib + 8 * ly + lx) = temp_a[i / 4][i % 4];
        }

        // --- Cooperative load: activation tile (NR1 x NK) into sb ---
        const short sx_b = tid % NL1;
        const short sy_b = (tid / NL1) / 8;
        const short ly_b = (tid / NL1) % 8;
        const short ib_b = 4 * sx_b + sy_b;

        using InT2x4 = typename vec2x4<InT>::type;
        *(threadgroup half2x4 *)(sb + 64 * ib_b + 8 * ly_b) =
            (half2x4)(*(device const InT2x4 *)(yp));

        // Advance weight pointer through Q6_K sub-blocks.
        il = (il + 2 < NL) ? il + 2 : il % 2;
        wblk = (il < 2) ? wblk + (2 + NL - 1) / NL : wblk;

        yp += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- Simdgroup matmul on loaded tiles ---
        threadgroup const half * lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half * lsmb = sb + 2 * 64 * (sgitg / 2);

        for (short ik = 0; ik < NK / 8; ++ik) {
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 4; ++i) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 2; ++i) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, ulong2(0, 0), false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            for (short i = 0; i < 8; ++i) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    // --- Write results: stage the output tile in threadgroup memory, then
    // drain it to device. Staging is required for the float->InT cast.
    // Barrier needed: sa was used for weight tiles during the K-loop and is now
    // reused as float staging for the output. Without this barrier, a fast
    // simdgroup could start writing mc[] into sa while a slower one is still
    // reading the last weight tile via simdgroup_load(ma[]).
    // (Mirrors the barrier in llama.cpp kernel_mul_mm's bounds-checked write path.)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        threadgroup float * temp_str = ((threadgroup float *) sa)
            + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
        for (short i = 0; i < 8; ++i) {
            simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4),
                            NR0, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Drain all NR1*NR0 tile elements across the threadgroup's 128 threads.
        // NR0/NR1 are compile-time constants, so idx / NR0 and idx % NR0 fold
        // to a shift/mask.
        for (int idx = tid; idx < NR1 * NR0; idx += 128) {
            const int j = idx / NR0;
            const int i = idx % NR0;
            if (j < nr1 && i < nr0) {
                const float v = ((threadgroup float *) sa)[j * NR0 + i];
                out[(uint)(r1 + j) * (uint)N + (r0 + i)] = (InT)(v );
            }
        }
    }
"""


@cache
def _kernels() -> tuple[Callable[..., list[mx.array]], Callable[..., list[mx.array]]]:
    import mlx.core as mx

    matvec = mx.fast.metal_kernel(
        name="gguf_q6k_matvec",
        input_names=["x", "weight"],
        output_names=["out"],
        source=MATVEC_SOURCE,
        header=HEADER,
    )
    matmul = mx.fast.metal_kernel(
        name="gguf_q6k_matmul",
        input_names=["x", "weight"],
        output_names=["out"],
        source=MATMUL_SOURCE,
        header=HEADER,
    )
    # mx.fast.metal_kernel's stub returns object; each kernel is a callable.
    kernel = Callable[..., list["mx.array"]]
    return cast("kernel", matvec), cast("kernel", matmul)


def q6k_linear(x: mx.array, weight: mx.array) -> mx.array:
    """x [M, K] (fp16) @ W.T for W as raw Q6_K bytes [N, K / 256 * 210]:
    the mat-vec kernel at one row, the mat-mat kernel above, as ExecuTorch
    picks them."""

    m, k = x.shape
    n = weight.shape[0]
    matvec, matmul = _kernels()
    template = [("InT", x.dtype), ("N", n), ("K", k)]
    if m == 1:
        groups = -(-n // (MATVEC_NSG * MATVEC_ROWS))
        return matvec(
            inputs=[x, weight],
            template=[*template, ("NSG", MATVEC_NSG), ("N_R0", MATVEC_ROWS)],
            grid=(groups * 32 * MATVEC_NSG, m, 1),
            threadgroup=(32 * MATVEC_NSG, 1, 1),
            output_shapes=[(m, n)],
            output_dtypes=[x.dtype],
        )[0]
    return matmul(
        inputs=[x, weight],
        template=template,
        grid=(-(-m // MATMUL_NR1) * 128, -(-n // MATMUL_NR0), 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x.dtype],
    )[0]
