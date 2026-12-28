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


def mx_weight_scales(scale: torch.Tensor, step: int = 256) -> torch.Tensor:
    """A block-FP8 weight's [rows / 128, cols / 128] FP32 power-of-two scales ->
    the block-scaled MMA's E8M0 bytes per (row, 32 columns) in the swizzled
    per-(128-row tile, K step) layout ``inkling2_small._scale_tile`` reads:
    [rows / 128, cols / step, step / 32, 128] uint8 (K steps of 256: the step's
    first 512 bytes the first 128 columns' scale, the next 512 the second's; of
    128: one block's 512 bytes). Every row of a tile has the same block scale, so
    the atom swizzle leaves the bytes as they are."""
    tiles, blocks = scale.shape
    per = step // 128
    b = ue8m0(scale).reshape(tiles, blocks // per, per, 1)
    b = b.expand(tiles, blocks // per, per, 512)
    return b.reshape(tiles, blocks // per, step // 32, 128).contiguous()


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


# ------------------------------------------------------------- MLA attention


@dataclasses.dataclass(frozen=True)
class AttnShape:
    hidden: int = HIDDEN
    heads: int = 16  # per rank (TP4 of 64)
    kv_lora: int = 512
    rope: int = 64
    nope: int = 64  # RoPE layers; NoPE layers fold the rope width in (128)
    v_head: int = 128
    top_k: int = 2048
    page: int = 64
    kpool: int = 1  # (glm5_3_tp4._setup.make_cache's pooled keys: none)


ATTN_SHAPE = AttnShape()
# A RoPE layer's softmax scale without the YaRN mscale (the kernels take the scale).
SOFTMAX_SCALE = (ATTN_SHAPE.nope + ATTN_SHAPE.rope) ** -0.5


def out_weights(shape: AttnShape = ATTN_SHAPE, seed: int = 0, device="cuda") -> dict:
    """The attention output side of one rank: W_UV per head as [head, v, latent]
    (BF16, kv_b_proj's value rows, K contiguous) and o_proj's [hidden, heads * v]
    shard in block FP8 (its MXFP8 scale bytes too)."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    H, V, L = shape.heads, shape.v_head, shape.kv_lora
    w_uv = (torch.randn(H, V, L, generator=g, device=device) * L**-0.5).to(
        torch.bfloat16
    )
    o_proj, o_scale = fp8_block_weight(g, shape.hidden, H * V, std=(H * V) ** -0.5)
    return {
        "w_uv": w_uv,
        "o_proj": o_proj,
        "o_scale": o_scale,
        "o_mx": mx_weight_scales(o_scale, 256),
    }


def make_cache(
    tokens: int, context: int, shape: AttnShape = ATTN_SHAPE, seed=1, device="cuda"
):
    """``glm5_3_tp4._setup.make_cache`` at this shape (576-wide FP8 rows)."""
    from pretuned_kernels.megakernels.glm5_3_tp4._setup import make_cache as f

    return f(tokens, context, shape, seed, device)


def out_reference(
    q, kv_cache, topk, w: dict, scale: float, shape: AttnShape = ATTN_SHAPE
):
    """The sparse MLA (BF16, as the trtllm kernel returns it), the value
    up-projection (BF16 bmm) and this rank's o_proj partial: up to 16 rows SGLang's
    small-M block-FP8 o_proj (``fp8_small_m_linear``, W8A16: the BF16 activation
    against the dequantized weight, FP32 accumulate, BF16), past 16 its DeepGEMM
    W8A8 (``block_fp8_linear``)."""
    from pretuned_kernels.megakernels.glm5_3_tp4._setup import sparse_mla_reference

    attn = sparse_mla_reference(q, kv_cache, topk, scale=scale, kv_lora=shape.kv_lora)
    attn = attn.to(torch.bfloat16)
    v = torch.einsum("thl,hvl->thv", attn.float(), w["w_uv"].float()).to(torch.bfloat16)
    flat = v.reshape(v.size(0), -1)
    if flat.size(0) <= 16:
        wo = fp8_block_dequant(w["o_proj"], w["o_scale"])
        partial = (flat.float() @ wo.T).to(torch.bfloat16)
    else:
        partial = block_fp8_linear(flat, w["o_proj"], w["o_scale"])
    return attn, v, partial


# ------------------------------------------------------------ attention front


def yarn_cos_sin(max_position: int, rope: int = 64, device="cuda") -> torch.Tensor:
    """A rotary cache [max_position, rope] FP32 (cos | sin) at theta 1e4 (the
    kernels read SGLang's table as given: LeRoPE / YaRN only change its values)."""
    inv = 1.0 / (1.0e4 ** (torch.arange(0, rope, 2, device=device).float() / rope))
    freqs = torch.arange(max_position, device=device).float()[:, None] * inv[None, :]
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


def identity_cos_sin(rows: int, rope: int = 64, device="cuda") -> torch.Tensor:
    """SGLang's ``IdentityRotaryEmbedding`` table (cos 1, sin 0): a NoPE indexer."""
    return torch.cat(
        (
            torch.ones(rows, rope // 2, device=device),
            torch.zeros(rows, rope // 2, device=device),
        ),
        dim=-1,
    )


def front_weights(
    shape: AttnShape = ATTN_SHAPE,
    *,
    has_rope: bool = True,
    provider: bool = True,
    indexer: bool = True,
    seed: int = 0,
    device="cuda",
) -> dict:
    """One rank's attention front of a layer: q_proj's [heads * 128, hidden]
    shard in block FP8 (nope | pe per head, or 128 nope dims on a NoPE layer;
    its MXFP8 scale bytes too), the kv weight [kv_n, hidden] BF16 (replicated:
    kv_a's 512 latent rows and, with RoPE, k_pe's 64, on a layer that stores
    its own KV; then, on a layer with its own indexer, its wk 128 rows,
    weights_proj's 32 and 32 zero rows), the kv_a RMSNorm weight, W_UK per head
    as [head, latent, nope] (kv_b_proj's key rows, K contiguous), SSMax's
    per-head s | b (attention and indexer) and the indexer key's LayerNorm."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    H, L, R = shape.heads, shape.kv_lora, shape.rope
    nope = shape.nope if has_rope else shape.nope + shape.rope
    q_w, q_scale = fp8_block_weight(g, H * (shape.nope + shape.rope), shape.hidden)
    kv_main = L + (R if has_rope else 0) if provider else 0
    kv_w = (
        torch.randn(kv_main + 192 * indexer, shape.hidden, generator=g, device=device)
        * shape.hidden**-0.5
    ).to(torch.bfloat16)
    if indexer:  # wk (128) | weights_proj (32) | 32 zero rows (whole 64-row tiles)
        kv_w[-32:] = 0
    return {
        "q_w": q_w,
        "q_scale": q_scale,
        "q_mx": mx_weight_scales(q_scale, 256),
        "kv_w": kv_w.contiguous(),
        "kv_a_norm": (1 + 0.1 * torch.randn(L, generator=g, device=device)).to(
            torch.bfloat16
        ),
        "w_uk": (torch.randn(H, L, nope, generator=g, device=device) * nope**-0.5).to(
            torch.bfloat16
        ),
        "ssmax": torch.stack(
            (
                0.05 * torch.rand(H, generator=g, device=device),
                0.8 + 0.4 * torch.rand(H, generator=g, device=device),
            )
        ).contiguous(),
        "idx_ssmax": torch.stack(
            (
                0.05 * torch.rand(32, generator=g, device=device),
                0.8 + 0.4 * torch.rand(32, generator=g, device=device),
            )
        ).contiguous(),
        "k_norm_weight": 1 + 0.1 * torch.randn(128, generator=g, device=device),
        "k_norm_bias": 0.1 * torch.randn(128, generator=g, device=device),
        "has_rope": has_rope,
        "provider": provider,
        "indexer": indexer,
    }


def front_reference(x, w: dict, positions, cs, idx_cs, shape: AttnShape = ATTN_SHAPE):
    """SGLang's MLA prologue on one rank (``MistralLarge4AttentionMLA``): q_proj
    (DeepGEMM block FP8, BF16), SSMax (q times the BF16 per-(token, head) factor
    log1p(pos) * s + b), W_UK over the nope dims (BF16 bmm), the RoPE'd pe dims
    (zeros on a NoPE layer) -> the FP8 queries [T, heads, 576]; with its own KV,
    the window's FP8 cache rows (the kv_a RMSNorm, BF16, | RoPE'd k_pe or
    zeros); with its own indexer, the FP8 index keys and scales
    (``glm5_3_tp4``'s key reference: LayerNorm, RoPE of the leading 64 dims
    with the indexer's table, per-row FP8) and head gates (weights_proj's BF16
    output times the indexer's SSMax factor, BF16)."""
    from pretuned_kernels.megakernels.glm5_3_tp4._setup import _fp8_rows
    from pretuned_kernels.megakernels.glm5_3_tp4._setup import _rope_interleaved
    from pretuned_kernels.megakernels.glm5_3_tp4._setup import rms

    T = x.size(0)
    H, L, R = shape.heads, shape.kv_lora, shape.rope
    q = block_fp8_linear(x, w["q_w"], w["q_scale"]).view(T, H, -1)
    factor = torch.log1p(positions.float())[:, None] * w["ssmax"][0] + w["ssmax"][1]
    q = q * factor[..., None].to(torch.bfloat16)
    nope = w["w_uk"].size(-1)
    q_abs = torch.einsum("thd,hld->thl", q[..., :nope].float(), w["w_uk"].float()).to(
        torch.bfloat16
    )
    cos, sin = cs[positions, : R // 2], cs[positions, R // 2 :]
    if w["has_rope"]:
        q_pe = _rope_interleaved(q[..., nope:], cos[:, None, :], sin[:, None, :])
    else:
        q_pe = torch.zeros(T, H, R, device=x.device)
    q8 = torch.cat((q_abs.float(), q_pe), dim=-1).to(torch.float8_e4m3fn)
    out = {"q8": q8}
    kv = (x.float() @ w["kv_w"].float().T).to(torch.bfloat16)
    if w["provider"]:
        kv_n = rms(kv[:, :L], w["kv_a_norm"])
        if w["has_rope"]:
            k_pe = _rope_interleaved(kv[:, L : L + R], cos, sin)
        else:
            k_pe = torch.zeros(T, R, device=x.device)
        out["kv8"] = torch.cat((kv_n.float(), k_pe), dim=-1).to(torch.float8_e4m3fn)
    if w["indexer"]:
        key = kv[:, -192:-64].float()
        gate = kv[:, -64:-32].float()
        gfac = (
            torch.log1p(positions.float())[:, None] * w["idx_ssmax"][0]
            + w["idx_ssmax"][1]
        )
        out["gates"] = (gate * gfac).to(torch.bfloat16)
        mean = key.mean(-1, keepdim=True)
        var = ((key - mean) ** 2).mean(-1, keepdim=True)
        k = (key - mean) * torch.rsqrt(var + 1e-6) * w["k_norm_weight"] + w[
            "k_norm_bias"
        ]
        ic = idx_cs[positions]
        k = torch.cat(
            (_rope_interleaved(k[:, :64], ic[:, :32], ic[:, 32:]), k[:, 64:]), dim=-1
        )
        out["k8"], out["k_scale"] = _fp8_rows(k.to(torch.bfloat16).float())
    return out


# ------------------------------------------------------------------- indexer

# weights_out = gate * softmax_scale * heads ** -0.5 * q_scale (SGLang's
# fused_q_indexer_rope_first_quant; the gate already carries the SSMax factor).
INDEXER_WEIGHT_SCALE = 128**-0.5 * 32**-0.5


def indexer_weights(seed: int = 0, device="cuda") -> dict:
    """A layer's indexer query side: the q input LayerNorm (FP32 weight and
    bias, [hidden]) and wq_b [32 * 128, hidden] in block FP8 (replicated; per
    head rope 64 | nope 64), its MXFP8 scale bytes too."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    wq_b, wq_scale = fp8_block_weight(g, 32 * 128, HIDDEN, std=HIDDEN**-0.5)
    return {
        "ln_weight": 1 + 0.1 * torch.randn(HIDDEN, generator=g, device=device),
        "ln_bias": 0.1 * torch.randn(HIDDEN, generator=g, device=device),
        "wq_b": wq_b,
        "wq_scale": wq_scale,
        "wq_mx": mx_weight_scales(wq_scale, 256),
    }


def indexer_reference(
    inp: dict, w: dict, gates: torch.Tensor, scale_heads: int = 0
) -> dict:
    """SGLang's indexer query half and DeepGEMM's paged logits (FP32 torch):
    LayerNorm(x) (BF16), wq_b (DeepGEMM block FP8, BF16), RoPE of each head's
    leading 64 dims (the indexer's table), FP8 per (token, head) (q_scale), the
    head weights (the BF16 gates times the weight scale times q_scale) and each
    row's logits over the request's keys (``inp``'s cache as given).
    ``scale_heads`` (8): the head weights' magnitudes folded into the queries
    before one FP8 scale per ``scale_heads`` consecutive heads (``row_scale``
    [T, heads / scale_heads]), their signs (``signs`` [T] int32, bit h: w_h < 0)
    applied to the heads' ReLUs."""
    from pretuned_kernels.megakernels.glm5_3_tp4._setup import _fp8_rows
    from pretuned_kernels.megakernels.glm5_3_tp4._setup import _rope_first
    from pretuned_kernels.megakernels.glm5_3_tp4._setup import cache_views

    x = inp["x"]
    T = x.size(0)
    ln = torch.nn.functional.layer_norm(
        x.float(), (HIDDEN,), w["ln_weight"], w["ln_bias"], eps=1e-6
    ).to(torch.bfloat16)
    q = block_fp8_linear(ln, w["wq_b"], w["wq_scale"]).float().view(T, 32, 128)
    cs = inp["cos_sin"][inp["positions"]]
    q = _rope_first(q, cs[:, None, :32], cs[:, None, 32:])
    out = {}
    if scale_heads:
        wt = gates.float() * INDEXER_WEIGHT_SCALE
        groups = 32 // scale_heads
        q8, row_scale = _fp8_rows(
            (wt.abs()[:, :, None] * q).view(T, groups, scale_heads * 128)
        )
        q8 = q8.view(T, 32, 128)
        neg = wt < 0
        weights_out = torch.where(neg, -1.0, 1.0) * row_scale.repeat_interleave(
            scale_heads, 1
        )
        bit = torch.tensor([1 << h for h in range(32)], device=x.device)
        signs = (neg.long() * bit).sum(1)
        signs = torch.where(signs >= 1 << 31, signs - (1 << 32), signs)
        out.update(row_scale=row_scale, signs=signs.to(torch.int32))
    else:
        q8, q_scale = _fp8_rows(q)
        weights_out = gates.float() * INDEXER_WEIGHT_SCALE * q_scale
        out.update(q_scale=q_scale)
    keys8, scales = cache_views(inp["cache"])
    page, pt = 64, inp["page_table"].long()
    n = pt.numel() * page
    kk = keys8[pt, :page].reshape(n, 128).float()
    ks = scales[pt, 32 * page :].reshape(n)
    s = torch.einsum("thd,kd->thk", q8.float(), kk)
    logits = (torch.relu(s) * weights_out[:, :, None]).sum(1) * ks[None, :]
    out.update(q8=q8, weights=weights_out, logits=logits)
    return out
