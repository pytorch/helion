# ruff: noqa: ANN001, ANN202
"""Synthetic Mistral-Large-4 (NVFP4) TP4 weights and inputs and the torch
references of the megakernels' checks: the MoE (``moe_*``).

Layouts are SGLang's (eea6bea826: ``flashinfer_trtllm`` MoE runner, DeepGEMM
block-FP8 linears):

- routed experts in FlashInfer's trtllm-gen NVFP4 layout (``glm5_3_tp4``'s
  helpers: [up; gate] rows, the gated-act interleave and the epilogue-tile
  shuffle, 128x4-interleaved E4M3 scales);
- the router in BF16; softmax routing (FP32), top-k, renormalized, times the
  routed scale (1.0);
- the shared expert (and every other ``FP8_PB_WO`` linear) in block FP8:
  E4M3 weights with one FP32 power-of-two scale per 128 x 128 block (SGLang
  requantizes the block scales to UE8M0 for DeepGEMM at load), applied to the
  activation quantized per token and 128 columns with a UE8M0 scale
  (``sglang_per_token_group_quant_fp8``). The kernels run these as MXFP8
  block-scaled MMAs: the weight's scale bytes per (row, 32 columns), all equal
  within a block (``mx_weight_scales``), and the activation's per 32 columns,
  all equal within its 128-column group.
"""

from __future__ import annotations

import dataclasses

from pretuned_kernels.megakernels.glm5_3_tp4._setup import nvfp4_dequant
from pretuned_kernels.megakernels.glm5_3_tp4._setup import nvfp4_experts
from pretuned_kernels.megakernels.glm5_3_tp4._setup import routed_rows
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._setup import _nvfp4_quant
import torch

HIDDEN = 6144
NORM_EPS = 1e-5
FP8_MAX = 448.0


# ----------------------------------------------------------------- block FP8


def fp8_block_weight(g: torch.Generator, rows: int, cols: int, std: float = 0.02):
    """A random [rows, cols] weight as block FP8: E4M3 values and one FP32
    power-of-two scale per 128 x 128 block (the UE8M0 requantized form)."""
    w = torch.randn(rows, cols, generator=g, device=g.device) * std
    blocks = w.reshape(rows // 128, 128, cols // 128, 128).abs().amax((1, 3))
    scale = torch.exp2(torch.ceil(torch.log2(blocks.clamp(min=1e-10) / FP8_MAX)))
    full = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    q = (w / full).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


def fp8_block_dequant(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Block-FP8 weight -> FP32."""
    return q.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)


def ue8m0(scale: torch.Tensor) -> torch.Tensor:
    """FP32 powers of two -> their E8M0 bytes (exponent + 127)."""
    return ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)


def mx_weight_scales(scale: torch.Tensor) -> torch.Tensor:
    """A block-FP8 weight's [rows / 128, cols / 128] FP32 power-of-two scales ->
    the block-scaled MMA's E8M0 bytes per (row, 32 columns) in the swizzled
    per-(128-row tile, 256-column K step) layout ``inkling2_small._scale_tile``
    reads: [rows / 128, cols / 256, 8, 128] uint8, the step's first 512 bytes
    the first 128 columns' scale, the next 512 the second's (every row of a
    tile has the same block scale, so the atom swizzle leaves the bytes as they
    are)."""
    tiles, blocks = scale.shape
    b = (
        ue8m0(scale)
        .reshape(tiles, blocks // 2, 2, 1)
        .expand(tiles, blocks // 2, 2, 512)
    )
    return b.reshape(tiles, blocks // 2, 8, 128).contiguous()


def fp8_group_quant(x: torch.Tensor, group: int = 128):
    """SGLang's per-token-group FP8 quant with UE8M0 scales
    (``sglang_per_token_group_quant_fp8(..., scale_ue8m0=True)``): [T, K] ->
    E4M3 [T, K] and FP32 power-of-two scales [T, K / group]."""
    T, K = x.shape
    g = x.float().reshape(T, K // group, group)
    amax = g.abs().amax(-1).clamp(min=1e-10)
    scale = torch.exp2(torch.ceil(torch.log2(amax / FP8_MAX)))
    q = (g / scale[..., None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(T, K), scale


def fp8_group_dequant(q: torch.Tensor, scale: torch.Tensor, group: int = 128):
    T, K = q.shape
    return (q.float().reshape(T, K // group, group) * scale[..., None]).reshape(T, K)


def block_fp8_linear(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor):
    """SGLang's DeepGEMM block-FP8 linear: the input quantized per (token, 128
    columns) with UE8M0 scales, FP32 accumulate, BF16 output."""
    xq, xs = fp8_group_quant(x)
    return (fp8_group_dequant(xq, xs) @ fp8_block_dequant(q, scale).T).to(
        torch.bfloat16
    )


# ----------------------------------------------------------------------- MoE


@dataclasses.dataclass(frozen=True)
class MoeShape:
    hidden: int = HIDDEN
    intermediate: int = 1536  # per rank (TP4 of 6144)
    num_experts: int = 128
    top_k: int = 4
    shared_intermediate: int = 1536  # per rank (TP4 of 6144)
    routed_scale: float = 1.0


MOE_SHAPE = MoeShape()


def moe_weights(shape: MoeShape = MOE_SHAPE, seed: int = 0, device="cuda") -> dict:
    """One rank's MoE weights: the routed experts (``nvfp4_experts``: logical and
    trtllm-gen copies), their alphas and global scales, the BF16 router, and the
    block-FP8 shared expert (gate rows [0, SI), up rows [SI, 2 SI): SGLang's
    merged gate_up shard; its down) with its MXFP8 scale bytes."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    E, H, SHI = shape.num_experts, shape.hidden, shape.shared_intermediate
    w = nvfp4_experts(g, E, shape.intermediate, H)
    input_global = torch.tensor([64.0], device=device)
    act_global = torch.tensor([64.0], device=device)
    alpha1 = (torch.rand(E, generator=g, device=device) * 0.5 + 0.75) / (
        input_global.item() * 64
    )
    alpha2 = (torch.rand(E, generator=g, device=device) * 0.5 + 0.75) / (
        act_global.item() * 16
    )
    router = (torch.randn(E, H, generator=g, device=device) * 0.02).to(torch.bfloat16)
    sw13, sw13_scale = fp8_block_weight(g, 2 * SHI, H)
    sw2, sw2_scale = fp8_block_weight(g, H, SHI)
    return dict(
        w,
        alpha1=alpha1,
        alpha2=alpha2,
        input_global=input_global,
        act_global=act_global,
        router=router,
        sw13=sw13,
        sw13_scale=sw13_scale,
        sw2=sw2,
        sw2_scale=sw2_scale,
        sw13_mx=mx_weight_scales(sw13_scale),
        sw2_mx=mx_weight_scales(sw2_scale),
    )


def moe_kernel_weight_args(w: dict, shape: MoeShape = MOE_SHAPE) -> tuple:
    """``ml4_moe_tp4``'s weight arguments in order (router .. scales)."""
    E, H, N = shape.num_experts, shape.hidden, shape.intermediate
    return (
        w["router"],
        w["w13"],
        w["w13s"].view(E, (2 * N // 128) * (H // 512), 16, 256),
        w["w2"],
        w["w2s"].view(E, H // 128, N // 512, 16, 256),
        w["alpha1"],
        w["alpha2"],
        w["sw13"],
        w["sw13_mx"],
        w["sw2"],
        w["sw2_mx"],
        torch.cat((w["input_global"], w["act_global"])),
    )


def route_softmax(logits: torch.Tensor, shape: MoeShape = MOE_SHAPE):
    """SGLang's softmax top-k (``grouped_topk_gpu`` with one group): FP32
    softmax, the top-k (ties to the lower index), renormalized with + 1e-20,
    times the routed scale: ids [T, k] and weights."""
    probs = torch.softmax(logits.float(), dim=-1)
    _, ids = torch.sort(probs, dim=-1, descending=True, stable=True)
    ids = ids[:, : shape.top_k]
    picked = torch.gather(probs, 1, ids)
    wts = picked / (picked.sum(-1, keepdim=True) + 1e-20) * shape.routed_scale
    return ids, wts


def moe_input_nvfp4(x: torch.Tensor, global_scale: float):
    """``glm5_3_tp4._setup.moe_input_nvfp4`` (FlashInfer's fp4_quantize: E2M1
    codes of x * global over each 16-group's E4M3 scale)."""
    from pretuned_kernels.megakernels.glm5_3_tp4._setup import moe_input_nvfp4 as f

    return f(x, global_scale)


def window_router(x: torch.Tensor, distinct: int, shape: MoeShape = MOE_SHAPE, seed=0):
    """``glm5_3_tp4._setup.window_router`` at this shape (softmax is monotone:
    the same logits give the same picks)."""
    from pretuned_kernels.megakernels.glm5_3_tp4._setup import window_router as f

    return f(x, distinct, shape, seed)


def moe_reference(x: torch.Tensor, w: dict, kernel_quant: tuple, shape=MOE_SHAPE):
    """This rank's MoE partial (BF16 [T, H]), the picks, and the kernel's NVFP4
    input and activations against their exact quantizations: the routed rows
    (``routed_rows`` on the kernel's own NVFP4 input and activations) weighted
    in pick order by BF16-rounded weights, plus the block-FP8 shared expert (SGLang's:
    DeepGEMM gate_up -> BF16, SiluAndMul -> BF16, DeepGEMM down -> BF16)."""
    xf = x.float()
    logits = xf @ w["router"].float().T
    ids, wts = route_softmax(logits, shape)
    input_q, input_scale, act_q, act_scale = kernel_quant
    xq = nvfp4_dequant(input_q, input_scale)
    y, acts = routed_rows(
        xq, ids, w, w["alpha1"], w["alpha2"], (act_q, act_scale), w["act_global"].item()
    )
    # FlashInfer's routed MoE packs each pick's weight as BF16 beside its id.
    wb = wts.to(torch.bfloat16).float()
    routed = sum(wb[:, k, None] * y[:, k].float() for k in range(shape.top_k))
    SHI = shape.shared_intermediate
    gu = block_fp8_linear(x, w["sw13"], w["sw13_scale"]).float()
    g, u = gu[:, :SHI], gu[:, SHI:]
    a = (g * torch.sigmoid(g) * u).to(torch.bfloat16)
    sh = block_fp8_linear(a, w["sw2"], w["sw2_scale"]).float()
    quant = {
        "input (NVFP4)": (xq, _nvfp4_quant(xf, w["input_global"].item(), xq)),
        "activation (NVFP4)": acts,
    }
    return (routed + sh).to(torch.bfloat16), ids.int(), wts, quant
