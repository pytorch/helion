# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""Device helpers of the Qwen3.8-Flash-Next MoE megakernel (``moe_tp1``): the
router's top-10 with renormalized softmax weights, the routed input's NVFP4
copy in FlashInfer's own arithmetic, and the routed SwiGLU's NVFP4 activation
with untied gate / up alphas.

The model (SGLang ``Qwen2MoeSparseMoeBlock`` with the FlashInfer trtllm-gen
NVFP4 runner):

- router: BF16 [512, 2560] -> BF16 logits; the top 10 by value (ties to the
  lower expert), weights softmax over the 10 (RenormalizeNaive);
- input: NVFP4 under the layer's input global scale (``fp4_quantize``,
  fast-math: rcp.approx of the global and of the block scale);
- routed experts: W13 [up; gate] (trtllm-gen gated-act interleave), SwiGLU on
  gate * alpha_gate and up * alpha_up, NVFP4 under the activation global scale,
  W2 times alpha2;
- shared expert: BF16 SwiGLU (intermediate 640) times sigmoid(x . w_gate).
"""

from __future__ import annotations

from pretuned_kernels.megakernels.glm5_3_flash_tp4._common import swiglu_nvfp4
from pretuned_kernels.megakernels.glm5_3_flash_tp4._common import up_gate
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._common import PICKED32
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._common import bf16_key
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._common import key_value
from pretuned_kernels.megakernels.qwen3_8_tp1 import _hc
import torch

import helion.language as hl

EXPERTS = 512
TOP_K = 10
PICK_LANES = 16  # a token's pick lanes (10..15 never picked)
WORDS = 16  # int32 words of a token's expert bitmap


def _top2(first_a, second_a, first_b, second_b):
    """Combine of a (largest, second largest) pair reduction."""
    return (
        torch.maximum(first_a, first_b),
        torch.maximum(
            torch.minimum(first_a, first_b), torch.maximum(second_a, second_b)
        ),
    )


def route10(logits, live):
    """A token's top 10 of its BF16 router logits [512] (``bf16_key`` order: value,
    then the lower expert), two picks per int32 max-pair reduction. Returns the
    pick ids [16] in pick order (512 for lanes 10.. and where ``live`` [16] fails),
    their softmax weights over the 10 (FP32) and the picks as a bitmap of 16 int32
    words (bit b of word w: expert 32 w + b)."""
    lanes = hl.arange(EXPERTS).to(torch.int32)
    keys = bf16_key(logits, lanes)
    picks = hl.arange(PICK_LANES)
    tops = hl.full([PICK_LANES], PICKED32, dtype=torch.int32)
    floor = hl.full([EXPERTS], PICKED32, dtype=torch.int32)
    for pair in hl.static_range(5):  # TOP_K / 2
        first, second = hl.reduce(_top2, (keys, floor), dim=0)
        keys = torch.where((keys == first) | (keys == second), PICKED32, keys)
        tops = torch.where(picks == 2 * pair, first, tops)
        tops = torch.where(picks == 2 * pair + 1, second, tops)
    real = picks < TOP_K
    picked = real & live
    ids = torch.where(picked, 65535 - (tops & 65535), EXPERTS)
    values = torch.where(real, key_value(tops), float("-inf"))
    exps = torch.where(real, torch.exp(values - torch.amax(values)), 0.0)
    words = hl.arange(WORDS)
    bits = torch.where(
        ((ids >> 5)[None, :] == words[:, None]) & picked[None, :],
        1 << (ids & 31)[None, :],
        0,
    )
    return ids, exps / torch.sum(exps), torch.sum(bits, dim=1)


def fi_block_scale(global_scale, amax):
    """FlashInfer ``fp4_quantize``'s block scale and quant multiplier (fast math,
    ``cvt_warp_fp16_to_fp4``): s = e4m3(global * (amax * rcp(6))), multiplier =
    rcp(s * rcp(global)) (0 for a zero s), every rcp the approximate one.
    ``global_scale`` broadcast to ``amax``'s shape. Returns (s as FP32, the
    multiplier)."""
    return hl.inline_asm_elementwise(
        """
        {
          .reg .pred nz;
          .reg .b16 pair;
          .reg .b32 h2;
          .reg .b16 lo, hi;
          .reg .f32 r6, t, sfv, sf, rg, prod, res;
          rcp.approx.ftz.f32 r6, 0f40C00000;
          mul.ftz.f32 t, $3, r6;
          mul.ftz.f32 sfv, $2, t;
          cvt.rn.satfinite.e4m3x2.f32 pair, 0f00000000, sfv;
          cvt.rn.f16x2.e4m3x2 h2, pair;
          mov.b32 {lo, hi}, h2;
          cvt.f32.f16 sf, lo;
          rcp.approx.ftz.f32 rg, $2;
          mul.ftz.f32 prod, sf, rg;
          rcp.approx.ftz.f32 res, prod;
          setp.ne.f32 nz, sf, 0f00000000;
          selp.f32 $1, res, 0f00000000, nz;
          mov.f32 $0, sf;
        }
        """,
        "=f,=f,f,f",
        [global_scale, amax],
        dtype=(torch.float32, torch.float32),
        is_pure=True,
        pack=1,
    )


def e2m1_pairs(low, high):
    """E2M1 bytes (as int32; ``low`` in the low nibble) of FP32 pairs, RN saturating
    (``cvt.rn.satfinite.e2m1x2``: FlashInfer's ``fp32_vec_to_e2m1``)."""
    return hl.inline_asm_elementwise(
        """
        {
          .reg .b8 b;
          cvt.rn.satfinite.e2m1x2.f32 b, $2, $1;
          cvt.u32.u8 $0, b;
        }
        """,
        "=r,f,f",
        [low, high],
        dtype=torch.int32,
        is_pure=True,
        pack=1,
    )


def quant_input(low, high, global_scale):
    """FlashInfer's NVFP4 of [R, G] groups of 16 BF16 values given as their even /
    odd halves ``low`` / ``high`` [R, G, 8] (FP32): packed bytes [R, G, 8] (uint8)
    and the E4M3 block scales [R, G] as FP32 (exact in E4M3)."""
    amax = torch.maximum(
        torch.amax(torch.abs(low), dim=-1), torch.amax(torch.abs(high), dim=-1)
    )
    scale, mult = fi_block_scale(torch.zeros_like(amax) + global_scale, amax)
    m = torch.unsqueeze(mult, 2)
    return e2m1_pairs(low * m, high * m).to(torch.uint8), scale


def routed_act(acc, alpha_up, alpha_gate, global_scale):
    """A routed W13 tile's FP32 accumulator [128 trtllm-gen rows, T] -> silu(gate *
    alpha_gate) * up * alpha_up as NVFP4 under ``global_scale``: packed [T, 4, 8],
    E4M3 scales [T, 4] (64 intermediates: 4 groups of 16)."""
    up, gate = up_gate(acc)
    return swiglu_nvfp4(up * alpha_up, gate * alpha_gate, global_scale)


# ------------------------------------------------- the gated-residual tail (HC)

HC_EPS = 1e-6


def write_cols(chunk, tt, rv, o, qlog):
    """The FFN write on columns of chunk ``chunk`` (branch chunk // 5): R' =
    bf16(R + s_b * o) of the streams' columns ``rv`` and the block output's ``o``
    [tt, C] (FP32), the gate from the previous read's logit partials ``qlog``
    (``_hc.gates``). Returns R' as FP32."""
    s = _hc.gates(tt, qlog)  # [tt, 4]
    g = torch.sum(torch.where(hl.arange(4)[None, :] == chunk // 5, s, 0.0), dim=1)
    return (rv + g[:, None] * o).to(torch.bfloat16).to(torch.float32)


def rstd4(tt, sq4):
    """[tt, 4] per-branch rsqrt(mean of R'^2 + eps) from the column-block sums of
    squares ``sq4`` [T, 4, 20]."""
    lane = hl.arange(32)
    sq = hl.load(
        sq4,
        [tt.index[:, None, None], hl.arange(4)[None, :, None], lane[None, None, :]],
        extra_mask=(lane < 20)[None, None, :],
    )
    return torch.rsqrt(torch.sum(sq, dim=2) / 2560 + HC_EPS)


def normed4(r_new_c, uc, tt, w1, rs):
    """x^ [tt, 4, 32] of hidden columns ``uc`` (32): R' as the write stored it
    (``r_new_c`` [T, 20, 512]) times rstd_b ``rs`` [tt, 4] times (1 + w_b)."""
    col = uc.begin % 512 + hl.arange(32)
    chunk = hl.arange(4) * 5 + uc.begin // 512
    rv = hl.load(
        r_new_c, [tt.index[:, None, None], chunk[None, :, None], col[None, None, :]]
    ).to(torch.float32)
    return rv * rs[:, :, None] * (1.0 + w1[:, uc].to(torch.float32))[None, :, :]


def up_mix_rows(acc, xn):
    """x [tt, 32] BF16 = mean_b(sigmoid(acc)_b * x^_b) of an up task's ``acc`` [tt,
    128] (t Wu^T of its 128 permuted rows: 4 branches x 32 columns)."""
    g = torch.sigmoid(acc).reshape(acc.size(0), 4, 32)
    return (torch.sum(g * xn, dim=1) * 0.25).to(torch.bfloat16)
