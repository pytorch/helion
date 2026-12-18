# This module holds Metal code copied from llama.cpp (ggml/src/ggml-metal and
# ggml/src/ggml-common.h at tag b13311), under the MIT License:
#
# MIT License
#
# Copyright (c) 2023-2026 The ggml authors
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

"""llama.cpp's Q6_K Metal kernels at tag b13311, run through MLX, as the
benchmark's MLX provider for GGUF Q6_K weights (MLX has no Q6_K format).

The kernels and their dispatch are llama.cpp's at tag b13311 (commit
ea417547250a2b6ce1a9dbb31589df5979e70769), as ggml's Metal backend picks
them for a Q6_K weight and fp32 activations on an M5, a GPU with the Metal 4
tensor API (``ggml_metal_op_mul_mat_impl`` in ggml-metal-ops.cpp, with
``ggml_metal_op_mul_mat_use_mma`` and ``ggml_metal_op_mul_mat_use_mm`` in
ggml-metal-common.cpp), by the number of activation rows M:

- M = 1: ``kernel_mul_mv_q6_K_f32`` (kernels/mul_mv.metal), each thread's
  products of a 16-weight group summed in float32, scaled by the group's
  int8 scale and then by d; N_SG_Q6_K = 2 simdgroups of N_R0_Q6_K = 2 rows a
  threadgroup.
- 2 <= M <= 16: the few-row MMA kernel ``kernel_mul_mv_mma_q6_K_f32_nt*_rt*``
  (kernels/mul_mv_mma.metal, ``kernel_mul_mv_mma_gen``): each weight
  dequantized to float32 (``dequantize_q6_K`` into a float4x4), multiplied
  with the float32 activations in 8 x 8 float simdgroup MMAs; its
  simdgroups, tiles and row tiles from ``ggml_metal_op_mul_mat_mma_tiling``
  (ggml-metal-device.cpp).
- M > 16: ``kernel_mul_mm_tensor_q6_K_f32`` (kernels/mul_mm_tensor.metal):
  each weight tile dequantized to half (rounded to nearest even) in
  threadgroup memory and multiplied with the float32 activations by Metal 4's
  ``matmul2d`` with relaxed precision, accumulating in float32.  On an M5
  Max (macOS 27.2) relaxed precision truncates the activations to 10
  mantissa bits, as TF32 holds them: a weight of 1 against x = 1 + 2**-11 +
  2**-12 gives 1 (an M4 Max gives x).  This kernel needs the Metal 4 tensor
  API (macOS 26), as llama.cpp takes it on an M5.

The Metal source copies every definition these kernels use verbatim from
the tagged sources, each marked with its file and lines.  Three mechanical
changes let ``mx.fast.metal_kernel``, which writes each kernel's entry
point, run them:

1. a function constant becomes a program-scope constant with the value
   llama.cpp's host code sets for it;
2. the two kernel templates, ``kernel_mul_mv_mma_gen`` and
   ``kernel_mul_mm_tensor``, lose the ``kernel`` qualifier and their
   parameters' attributes, so that an MLX entry point calls them, as
   llama.cpp's own entry point calls ``kernel_mul_mv_q6_K_f32_impl``;
3. the kernel arguments (``ggml_metal_kargs_*``) are a program-scope
   constant with the host code's values for the shape, and the threadgroup
   memory is a static array of the host code's size.

The grids and threadgroup shapes are those the host code dispatches.
"""

from __future__ import annotations

from functools import cache
import re
from typing import TYPE_CHECKING
from typing import Callable
from typing import cast

if TYPE_CHECKING:
    from collections.abc import Mapping

    import mlx.core as mx

#: The llama.cpp release whose kernels and dispatch this module runs.
LLAMA_CPP_TAG = "b13311"
LLAMA_CPP_COMMIT = "ea417547250a2b6ce1a9dbb31589df5979e70769"

QK_K = 256
Q6K_BLOCK_BYTES = 210

#: Activation rows the few-row MMA kernels take for Q6_K (ggml-metal-common.cpp:
#: ``ggml_metal_mul_mv_mma_rows_min``'s default and ``GGML_METAL_MMA_ROWS_MAX``).
#: Fewer run the mat-vec kernel; more, the tensor mat-mat kernel
#: (``ggml_metal_op_mul_mat_use_mm``: more than 8 rows).
MMA_ROWS_MIN = 2
MMA_ROWS_MAX = 16

# The mat-vec kernel's simdgroups and rows a simdgroup (ggml-metal-impl.h:
# N_SG_Q6_K, N_R0_Q6_K).
MV_NSG = 2
MV_NR0 = 2

# The few-row MMA tiling (ggml-metal-common.cpp, ggml-metal-device.cpp).
MMA_TILE_ROWS = 8  # GGML_METAL_MMA_TILE_ROWS: two row tiles past 8 rows
MMA_K_CHUNK = 64  # GGML_METAL_MMA_K_CHUNK: Q6_K's K step
MMA_TILE = 8  # GGML_METAL_MMA_TILE
MMA_NT_MAX = 4  # GGML_METAL_MMA_NT_MAX
MMA_SMEM_MAX = 16384  # GGML_METAL_MMA_SMEM_MAX
MMA_FEW_ROWS = 64  # GGML_METAL_MMA_FEW_ROWS
MMA_MANY_ROWS = 6144  # GGML_METAL_MMA_MANY_ROWS
MMA_NSG = (32, 16, 8)  # GGML_METAL_MMA_NSG_{FEW,MID,MANY}_ROWS
MIN_THREADGROUPS = 128  # GGML_METAL_MIN_THREADGROUPS

# The tensor mat-mat tile (ggml-metal-impl.h): NRA = SZ_SIMDGROUP *
# N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y weight rows, NRB = SZ_SIMDGROUP *
# N_MM_BLOCK_X * N_MM_SIMD_GROUP_X activation rows, N_MM_SIMD_GROUP_X *
# N_MM_SIMD_GROUP_Y simdgroups, and an NRA x N_MM_NK_TOTAL tile of halves.
MM_NRA = 64
MM_NRB = 128
MM_NSG = 4
MM_SMEM = 64 * 32 * 2

HEADER = r"""
// common.h:5-13
#include <metal_stdlib>

#ifdef GGML_METAL_HAS_TENSOR
#include <metal_tensor>

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;
// common.h:21-21
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
// common.h:23-23
#define N_SIMDWIDTH 32 // assuming SIMD group size is 32
// common.h:84-110
// OCP FP8 E4M3 -> IEEE 754 half bit patterns (all 256 encodings are exact in fp16)
constexpr constant static uint16_t kvalues_f8_e4m3_h[256] = {
    0x0000, 0x1800, 0x1C00, 0x1E00, 0x2000, 0x2100, 0x2200, 0x2300, 0x2400, 0x2480, 0x2500, 0x2580, 0x2600, 0x2680, 0x2700, 0x2780,
    0x2800, 0x2880, 0x2900, 0x2980, 0x2A00, 0x2A80, 0x2B00, 0x2B80, 0x2C00, 0x2C80, 0x2D00, 0x2D80, 0x2E00, 0x2E80, 0x2F00, 0x2F80,
    0x3000, 0x3080, 0x3100, 0x3180, 0x3200, 0x3280, 0x3300, 0x3380, 0x3400, 0x3480, 0x3500, 0x3580, 0x3600, 0x3680, 0x3700, 0x3780,
    0x3800, 0x3880, 0x3900, 0x3980, 0x3A00, 0x3A80, 0x3B00, 0x3B80, 0x3C00, 0x3C80, 0x3D00, 0x3D80, 0x3E00, 0x3E80, 0x3F00, 0x3F80,
    0x4000, 0x4080, 0x4100, 0x4180, 0x4200, 0x4280, 0x4300, 0x4380, 0x4400, 0x4480, 0x4500, 0x4580, 0x4600, 0x4680, 0x4700, 0x4780,
    0x4800, 0x4880, 0x4900, 0x4980, 0x4A00, 0x4A80, 0x4B00, 0x4B80, 0x4C00, 0x4C80, 0x4D00, 0x4D80, 0x4E00, 0x4E80, 0x4F00, 0x4F80,
    0x5000, 0x5080, 0x5100, 0x5180, 0x5200, 0x5280, 0x5300, 0x5380, 0x5400, 0x5480, 0x5500, 0x5580, 0x5600, 0x5680, 0x5700, 0x5780,
    0x5800, 0x5880, 0x5900, 0x5980, 0x5A00, 0x5A80, 0x5B00, 0x5B80, 0x5C00, 0x5C80, 0x5D00, 0x5D80, 0x5E00, 0x5E80, 0x5F00, 0x7E00,
    0x8000, 0x9800, 0x9C00, 0x9E00, 0xA000, 0xA100, 0xA200, 0xA300, 0xA400, 0xA480, 0xA500, 0xA580, 0xA600, 0xA680, 0xA700, 0xA780,
    0xA800, 0xA880, 0xA900, 0xA980, 0xAA00, 0xAA80, 0xAB00, 0xAB80, 0xAC00, 0xAC80, 0xAD00, 0xAD80, 0xAE00, 0xAE80, 0xAF00, 0xAF80,
    0xB000, 0xB080, 0xB100, 0xB180, 0xB200, 0xB280, 0xB300, 0xB380, 0xB400, 0xB480, 0xB500, 0xB580, 0xB600, 0xB680, 0xB700, 0xB780,
    0xB800, 0xB880, 0xB900, 0xB980, 0xBA00, 0xBA80, 0xBB00, 0xBB80, 0xBC00, 0xBC80, 0xBD00, 0xBD80, 0xBE00, 0xBE80, 0xBF00, 0xBF80,
    0xC000, 0xC080, 0xC100, 0xC180, 0xC200, 0xC280, 0xC300, 0xC380, 0xC400, 0xC480, 0xC500, 0xC580, 0xC600, 0xC680, 0xC700, 0xC780,
    0xC800, 0xC880, 0xC900, 0xC980, 0xCA00, 0xCA80, 0xCB00, 0xCB80, 0xCC00, 0xCC80, 0xCD00, 0xCD80, 0xCE00, 0xCE80, 0xCF00, 0xCF80,
    0xD000, 0xD080, 0xD100, 0xD180, 0xD200, 0xD280, 0xD300, 0xD380, 0xD400, 0xD480, 0xD500, 0xD580, 0xD600, 0xD680, 0xD700, 0xD780,
    0xD800, 0xD880, 0xD900, 0xD980, 0xDA00, 0xDA80, 0xDB00, 0xDB80, 0xDC00, 0xDC80, 0xDD00, 0xDD80, 0xDE00, 0xDE80, 0xDF00, 0x7E00,
};

static inline half f8_e4m3_to_fp16(uint8_t x) {
    return as_type<half>(kvalues_f8_e4m3_h[x]);
}

static inline float f8_e4m3_to_fp32(uint8_t x) {
    return (float) f8_e4m3_to_fp16(x);
}
// common.h:188-214
template <typename T> struct value_type;
template <> struct value_type<float4x4> { typedef float type; };
template <> struct value_type<half4x4>  { typedef half  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type<bfloat4x4> { typedef bfloat type; };
#endif

template <typename T> struct value_type_4x4;
template <> struct value_type_4x4<float>  { typedef float4x4 type; };
template <> struct value_type_4x4<half>   { typedef half4x4  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_4x4<bfloat> { typedef bfloat4x4 type; };
#endif

template <typename T> struct value_type_2x4;
template <> struct value_type_2x4<float>  { typedef float2x4 type; };
template <> struct value_type_2x4<half>   { typedef half2x4  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_2x4<bfloat> { typedef bfloat2x4 type; };
#endif

template <typename T> struct value_type_8x8;
template <> struct value_type_8x8<float>  { typedef simdgroup_float8x8 type; };
template <> struct value_type_8x8<half>   { typedef simdgroup_half8x8  type; };
#if defined(GGML_METAL_HAS_BF16)
template <> struct value_type_8x8<bfloat> { typedef simdgroup_bfloat8x8 type; };
#endif
// ggml-metal-impl.h:8-15
#define SZ_SIMDGROUP 16
#define N_MM_NK 2
#define N_MM_NK_TOTAL (SZ_SIMDGROUP * N_MM_NK)

#define N_MM_BLOCK_X 4
#define N_MM_BLOCK_Y 2
#define N_MM_SIMD_GROUP_X 2
#define N_MM_SIMD_GROUP_Y 2
// ggml-metal-impl.h:72-73
#define N_R0_Q6_K 2
#define N_SG_Q6_K 2
// ggml-metal-impl.h:541-599
typedef struct {
    int32_t  ne00;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
} ggml_metal_kargs_mul_mm;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  nr0;
    int16_t  r2;
    int16_t  r3;
} ggml_metal_kargs_mul_mv;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
} ggml_metal_kargs_mul_mv_ext;
// ggml-common.h:28-28
typedef half  ggml_half;
// ggml-common.h:89-89
#define QK_K 256
// ggml-common.h:374-380
typedef struct {
    uint8_t ql[QK_K/2];      // quants, lower 4 bits
    uint8_t qh[QK_K/4];      // quants, upper 2 bits
    int8_t  scales[QK_K/16]; // scales, quantized with 8 bits
    ggml_half d;             // super-block scale
} block_q6_K;
static_assert(sizeof(block_q6_K) == sizeof(ggml_half) + QK_K / 16 + 3*QK_K/4, "wrong q6_K block size/padding");
// dequantize.h:13-13
#define QK_NL 16 // shared by mul_mm and get_rows_q instantiations
// dequantize.h:48-51
#define QK_F8_E4M3 32
typedef struct {
    uint8_t qs[QK_F8_E4M3];
} block_f8_e4m3;
// dequantize.h:548-579
template <typename type4x4>
void dequantize_q6_K(device const block_q6_K *xb, short il, thread type4x4 & reg) {
    const half d_all = xb->d;
    device const uint16_t * ql = (device const uint16_t *)xb->ql;
    device const uint16_t * qh = (device const uint16_t *)xb->qh;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    ql = ql + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh = qh + 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2 * ((il/2))];
    il = (il/2) & 3;

    const uint32_t kmask1 = il>1 ? (il>2 ? 0xC0C0C0C0 : 0x30303030) : (il>0 ? 0x0C0C0C0C : 0x03030303);
    const uint32_t kmask2 = il>1 ? 0xF0F0F0F0                       : 0x0F0F0F0F;
    const float ml = d_all * sc * 32.f;
    const float dl0 = d_all * sc;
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
        reg[i][0] = (typename value_type<type4x4>::type) (dl0 *  ((half)(q & 0xFF))       - ml);
        reg[i][1] = (typename value_type<type4x4>::type) (dl1 * ((float)(q & 0xFF00))     - ml);
        reg[i][2] = (typename value_type<type4x4>::type) (dl2 * ((float)(q & 0xFF0000))   - ml);
        reg[i][3] = (typename value_type<type4x4>::type) (dl3 * ((float)(q & 0xFF000000)) - ml);
    }
}
"""

MUL_MV = r"""
// mul_mv.metal:211-216
constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];
constant short FC_mul_mv_ne12  [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2    [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3    [[function_constant(FC_MUL_MV + 4)]];
constant bool  FC_mul_mv_split [[function_constant(FC_MUL_MV + 5)]];
// mul_mv.metal:1882-1975
template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    float yl[16];

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                sums[0] += yl[4*l + 0] * ((int8_t)((q1[l] & 0xF) | ((qh[l] & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((q2[l] & 0xF) | ((qh[l] & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((q1[l]  >> 4) | ((qh[l] & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((q2[l]  >> 4) | ((qh[l] & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}
"""

MUL_MV_MMA = r"""
// mul_mv_mma.metal:4-9
constant short FC_mul_mv_mma_nsg  [[function_constant(FC_MUL_MV_MMA + 0)]];
constant short FC_mul_mv_mma_ne12 [[function_constant(FC_MUL_MV_MMA + 1)]];
constant short FC_mul_mv_mma_r2   [[function_constant(FC_MUL_MV_MMA + 2)]];
constant short FC_mul_mv_mma_r3   [[function_constant(FC_MUL_MV_MMA + 3)]];
constant int   FC_mul_mv_mma_ne00 [[function_constant(FC_MUL_MV_MMA + 4)]];
constant bool  FC_mul_mv_mma_add  [[function_constant(FC_MUL_MV_MMA + 5)]];
// mul_mv_mma.metal:11-110
// a lane of a few-row MMA tile: A fragment row fm, B fragment columns fn and fn + 1
struct mul_mv_mma_tile {
    short    fm;
    short    fn;
    int      i01;
    int      i11;
    int      i1m;
    uint64_t offset0;
    uint64_t offset1;
};

// the A fragment row and the first B fragment column that lane l holds in an 8x8 simdgroup matrix
inline short mul_mv_mma_lane_fm(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short mul_mv_mma_lane_fn(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }

template<short NT, short RT>
inline mul_mv_mma_tile mul_mv_mma_tile_init(constant ggml_metal_kargs_mul_mv_ext & args, uint3 tgpig, ushort tiisg) {
    mul_mv_mma_tile tile;
    tile.fm  = mul_mv_mma_lane_fm(tiisg);
    tile.fn  = mul_mv_mma_lane_fn(tiisg);
    tile.i01 = tgpig.x*(8*NT);
    tile.i11 = tgpig.y*(8*RT);
    tile.i1m = tgpig.z;

    const int i12 = tile.i1m%FC_mul_mv_mma_ne12;
    const int i13 = tile.i1m/FC_mul_mv_mma_ne12;

    tile.offset0 = (i12/FC_mul_mv_mma_r2)*args.nb02 + (i13/FC_mul_mv_mma_r3)*args.nb03;
    tile.offset1 = i12*args.nb12 + i13*args.nb13;

    return tile;
}

// the src0 row of A fragment row fm in 8-row tile t, clamped to the last row
inline device const char * mul_mv_mma_src0_row(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src0, short t) {
    const int r = min(tile.i01 + 8*t + tile.fm, args.ne01 - 1);
    return src0 + tile.offset0 + (uint64_t) r*args.nb01;
}

// the src1 row of B fragment column fn + e in 8-row tile rt, clamped to the last row
inline device const float * mul_mv_mma_src1_row(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src1, short rt, short e) {
    const int r = min(tile.i11 + 8*rt + tile.fn + e, args.ne11 - 1);
    return (device const float *) (src1 + tile.offset1 + (uint64_t) r*args.nb11);
}

constexpr constant static ushort mma_f16_1024_bits = 0x6400;
constexpr constant static half   mma_f16_1024      = 1024.0h;

// the halves 1024 + q for integers q < 1024: exact normal values, unlike the subnormal q*2^-24 that Metal may flush to zero
inline half2 mul_mv_mma_1024_plus(ushort2 q) {
    return as_type<half2>(q | mma_f16_1024_bits);
}

// adds up the K slices of the NSG simdgroups for an 8*NT x 8*RT output tile and writes it, plus the residual in src2 if FC_mul_mv_mma_add
template<short NT, short RT>
inline void mul_mv_mma_store(
        thread float (&acc)[RT][NT][2],
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src2,
        device char * dst,
        threadgroup char * shmem,
        thread const mul_mv_mma_tile & tile, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_mma_nsg;

    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 0] = acc[rt][t][0];
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 1] = acc[rt][t][1];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device       float * dst_f32 = (device       float *) dst  + (uint64_t) tile.i1m*args.ne0*args.ne1;
    device const float * res_f32 = (device const float *) src2 + (uint64_t) tile.i1m*args.ne0*args.ne1;

    for (short idx = sgitg*32 + tiisg; idx < RT*NT*64; idx += NSG*32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg*(RT*NT*64) + idx];
        }

        const short rt = idx/(NT*64);
        const short t  = (idx/64) % NT;
        const short l  = (idx % 64)/2;
        const short e  = idx % 2;

        const int r0 = tile.i01 + 8*t  + mul_mv_mma_lane_fm(l);
        const int r1 = tile.i11 + 8*rt + mul_mv_mma_lane_fn(l) + e;

        if (r0 < args.ne01 && r1 < args.ne11) {
            const uint64_t i = (uint64_t) r1*args.ne0 + r0;
            dst_f32[i] = FC_mul_mv_mma_add ? sum + res_f32[i] : sum;
        }
    }
}
// mul_mv_mma.metal:652-733
// few-row mat-mat for any type with a 16-weight dequantizer: a lane dequantizes 16 consecutive weights of a 64-weight chunk once for all src1 rows.
// MMA step s at MMA-k index j reads chunk weight 16*(j/2) + 8*(j%2) + s.
template<short NT, short RT, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_mul_mv_mma_gen(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    // B lane j = fm reads chunk values 16*(fm/2) + 8*(fm%2) .. +7
    device const float4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float4 *) mul_mv_mma_src1_row(tile, args, src1, rt, e) + 4*(tile.fm/2) + 2*(tile.fm%2);
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const int nch = args.ne00/64;

    for (int g = sgitg; g < nch; g += NSG) {
        simdgroup_float8x8 mb[RT][8];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const float4 a0 = y[rt][0][16*g + 0];
            const float4 a1 = y[rt][0][16*g + 1];
            const float4 b0 = y[rt][1][16*g + 0];
            const float4 b1 = y[rt][1][16*g + 1];
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                mb[rt][s    ].thread_elements()[0] = a0[s];
                mb[rt][s    ].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }

        const int ci = 4*g + tile.fn/2;

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float4x4 w;
            dequantize_func(x[t] + ci/nl, ci%nl, w);

            FOR_UNROLL (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s/4    ][s%4];
                ma.thread_elements()[1] = w[s/4 + 2][s%4];

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
                }
            }
        }
    }

    float acc[RT][NT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            acc[rt][t][0] = mc[rt][t].thread_elements()[0];
            acc[rt][t][1] = mc[rt][t].thread_elements()[1];
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}
"""

MUL_MM_TENSOR = r"""
// mul_mm_tensor.metal:6-11
constant bool    FC_mul_mm_bc_inp       [[function_constant(FC_MUL_MM + 0)]];
constant bool    FC_mul_mm_bc_out       [[function_constant(FC_MUL_MM + 1)]];
constant short   FC_mul_mm_ne12         [[function_constant(FC_MUL_MM + 2)]];
constant short   FC_mul_mm_ne13         [[function_constant(FC_MUL_MM + 3)]];
constant short   FC_mul_mm_r2           [[function_constant(FC_MUL_MM + 4)]];
constant short   FC_mul_mm_r3           [[function_constant(FC_MUL_MM + 5)]];
// mul_mm_tensor.metal:14-23
// each block_q contains 16*nl weights
template<
    typename SA, typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<SA>::type &),
    typename T0, typename T1>
struct mul_mm_tensor_dequant {
    static inline void apply(device const block_q * x, short il, thread typename value_type_4x4<SA>::type & reg, threadgroup const SA * lut) {
        dequantize_func(x, il, reg);
    }
};
// mul_mm_tensor.metal:37-189
template<
    typename SA, typename SB,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<SA>::type &),
    typename T0, typename T1>
kernel void kernel_mul_mm_tensor(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using SA_4x4 = typename value_type_4x4<SA>::type;
    using SA_8x8 = typename value_type_8x8<SA>::type;
    using SB_2x4 = typename value_type_2x4<SB>::type;
    using SB_8x8 = typename value_type_8x8<SB>::type;
    using T0_4x4 = typename value_type_4x4<T0>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    (void) sgitg;

    // Matrix dimensions: A(M,K) x B(K,N) -> C(M,N)
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    // Batch dimension handling
    const int im = tgpig.z;
    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    // Batch offsets for srcA and srcB
    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    // Tile dimensions
    constexpr int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;
    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;

    // Tile offsets in output matrix
    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    // Threadgroup memory for dequantized A tile only
    threadgroup SA * sa = (threadgroup SA *)(shmem);

    // Work-item count for A loading
    constexpr int A_WORK_ITEMS = NRA * N_MM_NK;
    constexpr int NUM_THREADS = N_SIMDWIDTH * N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;

#if defined(GGML_METAL_HAS_BF16)
    constexpr bool use_lut = is_same<block_q, block_f8_e4m3>::value && (is_same<SA, half>::value || is_same<SA, bfloat>::value);
#else
    constexpr bool use_lut = is_same<SA, half>::value && is_same<block_q, block_f8_e4m3>::value;
#endif

    threadgroup SA * lut = (threadgroup SA *)(shmem + NRA*N_MM_NK_TOTAL*sizeof(SA));
    if (use_lut) {
        for (int i = tiitg; i < 256; i += NUM_THREADS) {
            lut[i] = (SA) f8_e4m3_to_fp32(i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // tA wraps threadgroup memory
    auto tA = tensor(sa, dextents<int32_t, 2>(N_MM_NK_TOTAL, NRA));

    // tB wraps device memory directly
    device T1 * ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11 / sizeof(T1);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    // Configure matmul operation
    // note: K is dynamic_extent (clamped to the valid range in PHASE 2), since a static
    //       N_MM_NK_TOTAL K tile would read src1 out of bounds when K % N_MM_NK_TOTAL != 0
    // ref: https://github.com/ggml-org/llama.cpp/pull/27064
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    // Accumulate partial results over K dimension
    for (int loop_k = 0; loop_k < K; loop_k += N_MM_NK_TOTAL) {
        // === PHASE 1: Dequantization of A into threadgroup memory ===
        for (int work = tiitg; work < A_WORK_ITEMS; work += NUM_THREADS) {
            const int row = work / N_MM_NK;
            const int k_chunk = work % N_MM_NK;
            const int k_pos = loop_k + k_chunk * 16;
            const short k_base = k_chunk * 16;

            // Bounds check: skip device read if row is out of matrix bounds
            if (ra + row < M) {
                if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                    // Element-wise reads when K is not aligned (nb01 not aligned for half4x4/float4x4).
                    // MSL spec Table 2.5: half4x4 requires 8-byte alignment. When K is odd,
                    // nb01 = K*2 is not 8-byte aligned, so odd-row pointers are misaligned.
                    // Mirrors the legacy kernel's existing guard.
                    device const T0 * row_ptr = (device const T0 *)(srcA + args.nb01 * (ra + row) + offset0);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        sa[row * N_MM_NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? (SA) row_ptr[k_pos + i] : (SA)0;
                    }
                } else {
                    const int block_idx = k_pos / (16 * nl);
                    const short il = (k_pos / 16) % nl;

                    device const block_q * row_ptr = (device const block_q *)(srcA + args.nb01 * (ra + row) + offset0);

                    SA_4x4 temp_a;
                    mul_mm_tensor_dequant<SA, block_q, nl, dequantize_func, T0, T1>::apply(row_ptr + block_idx, il, temp_a, lut);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        // Zero-pad A for K positions beyond valid range (handles partial K iterations)
                        sa[row * N_MM_NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? temp_a[i/4][i%4] : (SA)0;
                    }
                }
            } else {
                // Zero-pad rows beyond matrix bounds
                FOR_UNROLL (short i = 0; i < 16; i++) {
                    sa[row * N_MM_NK_TOTAL + (k_base + i)] = (SA)0;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === PHASE 2: Tensor matmul ===
        // Clamp the K extent of both operand tensors to the remaining valid K range so
        // the dynamic-K op never reads past the K extent of src1 (or the staged A tile).
        const int kExt = min(N_MM_NK_TOTAL, K - loop_k);

        auto tAv = tensor(sa, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, N_MM_NK_TOTAL}));
        auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(kExt, N - rb), array<int, 2>({1, strideB}));

        mm.run(tBv, tAv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store result tile to output matrix (with batch offset)
    // a slice is not used because its byte offset is int32 and wraps at 2 GiB
    // ref: https://github.com/ggml-org/llama.cpp/pull/28748
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);

    device float * dstTile = (device float *)dst + (uint64_t) im * N * M + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}
"""

# The MLX entry points: each calls the copied kernel with the arguments
# llama.cpp's entry point (or host code) gives it.
MUL_MV_ENTRY = r"""
    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(
        kargs, (device const char *) weight, (device const char *) x,
        (device char *) out, nullptr, threadgroup_position_in_grid,
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup);
"""

MUL_MV_MMA_ENTRY = r"""
    threadgroup float4 shmem[SMEM / 16];
    kernel_mul_mv_mma_gen<NT, RT, block_q6_K, QK_NL, dequantize_q6_K>(
        kargs, (device const char *) weight, (device const char *) x,
        (device char *) out, (device const char *) out,
        (threadgroup char *) shmem, threadgroup_position_in_grid,
        thread_index_in_simdgroup, simdgroup_index_in_threadgroup);
"""

MUL_MM_TENSOR_ENTRY = r"""
    threadgroup float4 shmem[SMEM / 16];
    kernel_mul_mm_tensor<half, half, block_q6_K, QK_NL, dequantize_q6_K, float, float>(
        kargs, (device const char *) weight, (device const char *) x,
        (device char *) out, (threadgroup char *) shmem,
        threadgroup_position_in_grid, thread_index_in_threadgroup,
        simdgroup_index_in_threadgroup);
"""

_FUNCTION_CONSTANT = re.compile(
    r"constant(\s+)(\w+)(\s+)(FC_\w+)(\s*)\[\[function_constant\([^)]*\)\]\];"
)
_ATTRIBUTE = re.compile(r"\s*\[\[(?:threadgroup\(0\)|\w+)\]\]")


def _with_constants(source: str, values: Mapping[str, object]) -> str:
    """``source`` with each function constant made a program-scope constant
    holding ``values[name]`` (change 1)."""

    def value(m: re.Match[str]) -> str:
        v = values[m.group(4)]
        text = str(v).lower() if isinstance(v, bool) else str(v)
        return f"constant{m.group(1)}{m.group(2)}{m.group(3)}{m.group(4)}{m.group(5)}= {text};"

    out, count = _FUNCTION_CONSTANT.subn(value, source)
    assert count == len(values), (count, sorted(values))
    return out


def _callable(source: str, name: str) -> str:
    """``source`` with kernel template ``name`` made a function an MLX entry
    point can call (change 2)."""
    head = f"kernel void {name}("
    start = source.index(head)
    end = source.index(") {", start)
    signature = _ATTRIBUTE.sub("", source[start:end]).replace("kernel void", "void", 1)
    return source[:start] + signature + source[end:]


def _kargs(kind: str, fields: dict[str, int]) -> str:
    """The program-scope kernel arguments (change 3)."""
    values = ", ".join(f"/*.{k} =*/ {v}" for k, v in fields.items())
    return f"constant ggml_metal_kargs_{kind} kargs = {{ {values} }};\n"


def _shape(n: int, k: int, m: int) -> dict[str, int]:
    """The byte strides of ggml's tensors for a Q6_K weight [N, K], fp32
    activations [M, K] and an fp32 result [M, N], unbatched."""
    nb01 = k // QK_K * Q6K_BLOCK_BYTES
    nb11 = 4 * k
    return {
        "ne00": k, "ne01": n, "ne02": 1, "nb00": Q6K_BLOCK_BYTES, "nb01": nb01,
        "nb02": n * nb01, "nb03": n * nb01, "ne10": k, "ne11": m, "ne12": 1,
        "nb10": 4, "nb11": nb11, "nb12": m * nb11, "nb13": m * nb11,
        "ne0": n, "ne1": m,
    }  # fmt: skip


def _halve_to_limit(value: int, limit: int) -> int:
    while value > 1 and value > limit:
        value //= 2
    return value


def mma_tiling(n: int, k: int, m: int) -> tuple[int, int, int]:
    """``(nsg, nt, rt)`` of the few-row MMA kernel for a Q6_K weight [N, K]
    and M activation rows (``ggml_metal_op_mul_mat_mma_tiling``)."""
    rt = 2 if m > MMA_TILE_ROWS else 1
    steps = k // MMA_K_CHUNK
    few, mid, many = MMA_NSG
    nsg = few if n <= MMA_FEW_ROWS else mid if n <= MMA_MANY_ROWS else many
    nsg = _halve_to_limit(nsg, steps)
    nt_smem = MMA_SMEM_MAX // (nsg * rt * 8 * 8 * 4)
    nt_rows = n // (MIN_THREADGROUPS * MMA_TILE)
    nt = _halve_to_limit(MMA_NT_MAX, min(nt_smem, nt_rows))
    return nsg, nt, rt


@cache
def _kernel(form: str, n: int, k: int, m: int) -> Callable[..., list[mx.array]]:
    """The MLX kernel of ``form`` for the shape: llama.cpp's source with the
    shape's constants."""
    import mlx.core as mx

    shape = _shape(n, k, m)
    tensor = ""
    if form == "mv":
        constants = {
            "FC_mul_mv_nsg": MV_NSG,
            "FC_mul_mv_nxpsg": 0,  # not set by the host for this kernel
            "FC_mul_mv_ne12": 1,
            "FC_mul_mv_r2": 1,
            "FC_mul_mv_r3": 1,
            "FC_mul_mv_split": False,
        }
        fields = {**shape, "nr0": MV_NR0, "r2": 1, "r3": 1}
        body = _with_constants(MUL_MV, constants) + _kargs("mul_mv", fields)
        source = MUL_MV_ENTRY
    elif form == "mma":
        nsg, _, _ = mma_tiling(n, k, m)
        constants = {
            "FC_mul_mv_mma_nsg": nsg,
            "FC_mul_mv_mma_ne12": 1,
            "FC_mul_mv_mma_r2": 1,
            "FC_mul_mv_mma_r3": 1,
            "FC_mul_mv_mma_ne00": 0,  # 0 for the generic kernel
            "FC_mul_mv_mma_add": False,
        }
        fields = {**shape, "r2": 1, "r3": 1}
        body = _callable(
            _with_constants(MUL_MV_MMA, constants), "kernel_mul_mv_mma_gen"
        )
        body += _kargs("mul_mv_ext", fields)
        source = MUL_MV_MMA_ENTRY
    else:
        constants = {
            "FC_mul_mm_bc_inp": k % 32 != 0,
            "FC_mul_mm_bc_out": n % MM_NRA != 0 or m % MM_NRB != 0,
            "FC_mul_mm_ne12": 1,
            "FC_mul_mm_ne13": 1,
            "FC_mul_mm_r2": 1,
            "FC_mul_mm_r3": 1,
        }
        keys = ("ne00", "ne02", "nb01", "nb02", "nb03", "ne12", "nb10", "nb11")
        keys += ("nb12", "nb13", "ne0", "ne1")
        fields = {**{key: shape[key] for key in keys}, "r2": 1, "r3": 1}
        body = _callable(
            _with_constants(MUL_MM_TENSOR, constants), "kernel_mul_mm_tensor"
        )
        body += _kargs("mul_mm", fields)
        source = MUL_MM_TENSOR_ENTRY
        # Only this kernel takes the Metal 4 tensor API (common.h includes it
        # when the macro is defined, as ggml defines it on such a GPU).
        tensor = "#define GGML_METAL_HAS_TENSOR\n"
    kernel = mx.fast.metal_kernel(
        name=f"llama_{LLAMA_CPP_TAG}_q6k_{form}_n{n}_k{k}_m{m}",
        input_names=["weight", "x"],
        output_names=["out"],
        source=source,
        header=tensor + HEADER + body,
    )
    # mx.fast.metal_kernel's stub returns object; the kernel is a callable.
    return cast("Callable[..., list[mx.array]]", kernel)


def q6k_linear(x: mx.array, weight: mx.array) -> mx.array:
    """x [M, K] (float32) @ W.T for W as raw Q6_K bytes [N, K / 256 * 210],
    in float32, by the kernel llama.cpp b13311 dispatches for M rows on an
    M5, on the grid it dispatches."""
    import mlx.core as mx

    m, k = x.shape
    n = weight.shape[0]
    out = {"output_shapes": [(m, n)], "output_dtypes": [mx.float32]}
    if m < MMA_ROWS_MIN:
        # The mat-vec reads every row of its threadgroup's tile, which
        # ggml's padded buffers hold and an MLX array of other N does not.
        if n % (MV_NR0 * MV_NSG):
            raise ValueError(f"the Q6_K mat-vec takes N a multiple of 4, not {n}")
        groups = -(-n // (MV_NR0 * MV_NSG))
        return _kernel("mv", n, k, m)(
            inputs=[weight, x],
            grid=(groups * 32, m * MV_NSG, 1),
            threadgroup=(32, MV_NSG, 1),
            **out,
        )[0]
    if m <= MMA_ROWS_MAX:
        # ggml halves nsg while the compiled pipeline takes fewer threads
        # than nsg * 32 (``ggml_metal_library_get_pipeline_mul_mv_mma_auto``),
        # which MLX does not report: the tiling's nsg runs as ggml's would
        # where the pipeline takes them, as the suite's shapes' do (16 and 8
        # simdgroups, their outputs checked against the reference).
        nsg, nt, rt = mma_tiling(n, k, m)
        smem = nsg * nt * rt * 8 * 8 * 4
        return _kernel("mma", n, k, m)(
            inputs=[weight, x],
            template=[("NT", nt), ("RT", rt), ("SMEM", smem)],
            grid=(-(-n // (MMA_TILE * nt)) * 32, -(-m // (MMA_TILE * rt)) * nsg, 1),
            threadgroup=(32, nsg, 1),
            **out,
        )[0]
    return _kernel("mm", n, k, m)(
        inputs=[weight, x],
        template=[("SMEM", MM_SMEM)],
        grid=(-(-m // MM_NRB) * 32, -(-n // MM_NRA) * MM_NSG, 1),
        threadgroup=(32, MM_NSG, 1),
        **out,
    )[0]
