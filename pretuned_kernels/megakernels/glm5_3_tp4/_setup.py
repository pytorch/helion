# ruff: noqa: ANN001, ANN002, ANN202, C408
"""Synthetic GLM-5.3 TP4 weights and inputs and the torch references of the
megakernels' checks: the MoE (``moe_*``), the MLA attention front and output
side (``front_*``, ``out_*``), the DSA indexer (``indexer_*``) and the MTP
draft's input (``eh_*``).

Layouts are SGLang's (main, trtllm DSA decode backend, ``flashinfer_trtllm``
MoE runner):

- routed experts in FlashInfer's trtllm-gen NVFP4 layout; the routed layout, the
  E2M1 decode and the NVFP4 rounding are Qwen3.5's (``qwen3_5_moe_tp4/_setup.py``);
  the shared expert and the router in BF16;
- the MLA cache: one unscaled E4M3 row of 576 per slot (the 512 normed latent,
  then the 64 RoPE'd key dims); the sparse attention reads, per query row, the
  top-k slots the indexer picked (-1: none);
- the index-K cache: one row of 132 * 64 bytes per page of 64 keys, the 64 E4M3
  keys of 128 dims first, then their 64 FP32 scales. A verify window of T rows:
  row i sees the request's first ``lengths[i]`` keys (the context and the window
  up to itself), its keys at ``page_table[p // 64] * 64 + p % 64``.
"""

from __future__ import annotations

import dataclasses

from pretuned_kernels.megakernels.qwen3_5_moe_tp4._setup import _nvfp4_quant
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._setup import _row_maps
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._setup import e2m1_decode
from pretuned_kernels.megakernels.qwen3_5_moe_tp4._setup import swizzle_scales
import torch

HIDDEN = 6144
VOCAB = 154880
# rms_norm_eps.
NORM_EPS = 1e-5
# GLM-5.3's default RoPE: interleaved pairs, theta 8e6, no mscale.
ROPE_THETA = 8.0e6


def rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """SGLang's RMSNorm: FP32, rounded once to BF16."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + NORM_EPS)
    return (out * w.float()).to(torch.bfloat16)


def cos_sin_cache(max_position: int, rope: int = 64, device="cuda") -> torch.Tensor:
    """SGLang's rotary cache [max_position, rope] FP32: cos of the rope / 2
    frequencies, then their sin."""
    inv = 1.0 / (ROPE_THETA ** (torch.arange(0, rope, 2, device=device).float() / rope))
    freqs = torch.arange(max_position, device=device).float()[:, None] * inv[None, :]
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1)


def _rope_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """Pairs (2i, 2i + 1) rotated by frequency i (SGLang's non-NeoX RoPE), FP32."""
    x = x.float()
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim=-1)
    return out.flatten(-2)


# -------------------------------------------------------------------------- MoE


@dataclasses.dataclass(frozen=True)
class MoeShape:
    hidden: int = HIDDEN
    intermediate: int = 512  # per rank (TP4 of 2048)
    num_experts: int = 256
    top_k: int = 8
    shared_intermediate: int = 512  # per rank
    routed_scale: float = 2.5


MOE_SHAPE = MoeShape()


def moe_weights(shape: MoeShape = MOE_SHAPE, seed: int = 0, device="cuda") -> dict:
    """One rank's MoE weights: the routed experts' logical ModelOpt copies
    (``*_log``, for the reference) and their trtllm-gen layout, alphas and
    global scales, the router and its correction bias, and the BF16 shared
    expert."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    E, H, N, SHI = (
        shape.num_experts,
        shape.hidden,
        shape.intermediate,
        shape.shared_intermediate,
    )

    def rand_bytes(*size):
        return torch.randint(
            0, 256, size, generator=g, device=device, dtype=torch.uint8
        )

    def rand_scales(*size):
        v = torch.exp2(torch.randint(-3, 0, size, generator=g, device=device).float())
        v = v * (1 + torch.randint(0, 8, size, generator=g, device=device).float() / 8)
        return v.to(torch.float8_e4m3fn)

    # Logical ModelOpt layout: w13 rows [gate (N); up (N)].
    w13_log = rand_bytes(E, 2 * N, H // 2)
    w13s_log = rand_scales(E, 2 * N, H // 16)
    w2_log = rand_bytes(E, H, N // 2)
    w2s_log = rand_scales(E, H, N // 16)
    phys13, phys2 = _row_maps(device, N, H)
    upgate = torch.cat((w13_log[:, N:], w13_log[:, :N]), dim=1)
    upgate_s = torch.cat((w13s_log[:, N:], w13s_log[:, :N]), dim=1)
    w13 = upgate[:, phys13].contiguous()
    w13s = swizzle_scales(upgate_s[:, phys13].contiguous())
    w2 = w2_log[:, phys2].contiguous()
    w2s = swizzle_scales(w2s_log[:, phys2].contiguous())

    input_global = torch.tensor([64.0], device=device)
    act_global = torch.tensor([64.0], device=device)
    alpha1 = (torch.rand(E, generator=g, device=device) * 0.5 + 0.75) / (
        input_global.item() * 64
    )
    alpha2 = (torch.rand(E, generator=g, device=device) * 0.5 + 0.75) / (
        act_global.item() * 16
    )
    router = (torch.randn(E, H, generator=g, device=device) * 0.02).to(torch.bfloat16)
    bias = torch.randn(E, generator=g, device=device) * 0.05
    # BF16 shared expert: gate rows [0, SHI), up rows [SHI, 2 SHI) (SGLang's
    # merged gate_up shard), and its down projection.
    sw13 = (torch.randn(2 * SHI, H, generator=g, device=device) * 0.02).to(
        torch.bfloat16
    )
    sw2 = (torch.randn(H, SHI, generator=g, device=device) * 0.02).to(torch.bfloat16)
    return dict(
        w13_log=w13_log,
        w13s_log=w13s_log,
        w2_log=w2_log,
        w2s_log=w2s_log,
        w13=w13,
        w13s=w13s,
        w2=w2,
        w2s=w2s,
        alpha1=alpha1,
        alpha2=alpha2,
        input_global=input_global,
        act_global=act_global,
        router=router,
        bias=bias,
        sw13=sw13,
        sw2=sw2,
    )


def moe_weight_args(w: dict, shape: MoeShape = MOE_SHAPE) -> tuple:
    """The MoE kernel's weight arguments (``router_weight`` .. ``routed_scale``)."""
    E, H, N = shape.num_experts, shape.hidden, shape.intermediate
    return (
        w["router"],
        w["bias"],
        w["w13"],
        w["w13s"].view(E, (2 * N // 128) * (H // 512), 16, 256),
        w["w2"],
        w["w2s"].view(E, H // 128, (N // 512) * 16, 256),
        w["alpha1"],
        w["alpha2"],
        w["input_global"],
        w["act_global"],
        w["sw13"],
        w["sw2"],
        shape.top_k,
        shape.routed_scale,
    )


def moe_benchmark_weights(
    layer: int, rank: int, device, shape: MoeShape = MOE_SHAPE
) -> dict:
    """Layer ``layer``'s weights on ``rank`` without the logical copies; the router
    and its bias seeded by the layer alone (TP replicates them)."""
    w = moe_weights(shape, seed=1000 * layer + rank, device=device)
    for key in ("w13_log", "w13s_log", "w2_log", "w2s_log"):
        del w[key]
    g = torch.Generator(device=device)
    g.manual_seed(1000 * layer + 777)
    w["router"] = (
        torch.randn(shape.num_experts, shape.hidden, generator=g, device=device) * 0.02
    ).to(torch.bfloat16)
    w["bias"] = torch.randn(shape.num_experts, generator=g, device=device) * 0.05
    return w


def window_router(
    x: torch.Tensor, distinct: int, shape: MoeShape = MOE_SHAPE, seed: int = 0
) -> torch.Tensor:
    """A BF16 router whose logits on the window ``x`` [T, H] route it to
    ``distinct`` experts in all (at most top_k * T), like a served window with
    that many: token t picks top_k consecutive experts of a random pool of
    ``distinct``, from t * top_k on (wrapping). The target logits (picks near 3,
    the rest near -3) are solved for exactly through ``x`` (T <= 8 rows of
    6144: x x^T is invertible), so the margins dwarf the BF16 rounding."""
    T, E, K = x.size(0), shape.num_experts, shape.top_k
    distinct = min(distinct, K * T)
    assert distinct >= K, distinct
    g = torch.Generator(device=x.device)
    g.manual_seed(seed)
    pool = torch.randperm(E, generator=g, device=x.device)[:distinct]
    target = torch.randn(T, E, generator=g, device=x.device, dtype=torch.float64)
    target = target * 0.3 - 3.0
    for t in range(T):
        picks = pool[(t * K + torch.arange(K, device=x.device)) % distinct]
        target[t, picks] += 6.0
    xd = x.double()
    return (target.T @ torch.linalg.solve(xd @ xd.T, xd)).to(torch.bfloat16)


def route_reference(x: torch.Tensor, w: dict, shape: MoeShape = MOE_SHAPE):
    """GLM-5.3's routing (DeepSeek-V3's noaux_tc with one group): FP32 logits,
    sigmoid scores, the top-k of score + bias (higher first, then the lower
    index), the picks' scores renormalized times the routed scale."""
    logits = x.float() @ w["router"].float().T
    scores = torch.sigmoid(logits)
    keyed = scores + w["bias"][None, :]
    _, ids = torch.sort(keyed, dim=-1, descending=True, stable=True)
    ids = ids[:, : shape.top_k]
    picked = torch.gather(scores, 1, ids)
    wts = picked / picked.sum(-1, keepdim=True) * shape.routed_scale
    return logits, ids, wts


def moe_reference(x: torch.Tensor, w: dict, kernel_quant: tuple, shape=MOE_SHAPE):
    """This rank's MoE output (BF16 [T, H]) and top-k ids on the logical weights,
    and the kernel's NVFP4 input and activations with their exact quantizations;
    each GEMM reads the kernel's copy of its input (``qwen3_5_moe_tp4``'s
    reference convention)."""
    H, N, K = shape.hidden, shape.intermediate, shape.top_k
    T = x.shape[0]
    xf = x.float()
    _, ids, wts = route_reference(x, w, shape)
    input_q, input_scale, act_q, act_scale = kernel_quant
    xq = e2m1_decode(input_q) * input_scale.float().repeat_interleave(16, 1)
    act_global = w["act_global"].item()
    distinct = sorted({int(e) for e in ids.flatten()})
    acts, exacts = [], []
    routed = torch.zeros(T, H, device=x.device)
    for t in range(T):
        for k in range(K):
            e = int(ids[t, k])
            w13 = e2m1_decode(w["w13_log"][e]) * w["w13s_log"][
                e
            ].float().repeat_interleave(16, 1)
            h = (w13 @ xq[t]) * w["alpha1"][e]
            gate, up = h[:N], h[N:]
            act = gate * torch.sigmoid(gate) * up
            j = distinct.index(e)
            aq = e2m1_decode(act_q[j, t]) * act_scale[j, t].float().repeat_interleave(
                16
            )
            acts.append(aq)
            exacts.append(_nvfp4_quant(act, act_global, aq))
            w2 = e2m1_decode(w["w2_log"][e]) * w["w2s_log"][
                e
            ].float().repeat_interleave(16, 1)
            y = (w2 @ aq) * w["alpha2"][e]
            routed[t] += (
                wts[t, k].to(torch.bfloat16).float() * y.to(torch.bfloat16).float()
            )
    SHI = shape.shared_intermediate
    gu = (xf @ w["sw13"].float().T).to(torch.bfloat16).float()
    g, u = gu[:, :SHI], gu[:, SHI:]
    a = (g * torch.sigmoid(g) * u).to(torch.bfloat16).float()
    sh = (a @ w["sw2"].float().T).to(torch.bfloat16).float()
    quant = {
        "input (NVFP4)": (xq, _nvfp4_quant(xf, w["input_global"].item(), xq)),
        "activation (NVFP4)": (torch.stack(acts), torch.stack(exacts)),
    }
    return (routed + sh).to(torch.bfloat16), ids.int(), quant


# ---------------------------------------------------------------- MLA attention


@dataclasses.dataclass(frozen=True)
class AttnShape:
    hidden: int = HIDDEN
    heads: int = 16  # per rank (TP4 of 64)
    kv_lora: int = 512
    rope: int = 64
    nope: int = 192
    v_head: int = 256
    q_lora: int = 2048
    top_k: int = 2048
    page: int = 64


ATTN_SHAPE = AttnShape()
# 1 / sqrt(qk_head_dim).
SOFTMAX_SCALE = (ATTN_SHAPE.nope + ATTN_SHAPE.rope) ** -0.5


def front_weights(shape: AttnShape = ATTN_SHAPE, seed: int = 0, device="cuda") -> dict:
    """The attention front of one rank: the fused q_a | kv_a projection
    [2048 + 512 + 64, hidden] (replicated), the q_a / kv_a RMSNorm weights, q_b's
    [heads * 256, 2048] shard and W_UK per head as [head, latent, nope] (kv_b_proj's
    key rows, transposed: K contiguous)."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    H, L, R, N = shape.heads, shape.kv_lora, shape.rope, shape.nope

    def rn(*size, std):
        return (torch.randn(*size, generator=g, device=device) * std).to(torch.bfloat16)

    return dict(
        qkv_a=rn(shape.q_lora + L + R, shape.hidden, std=shape.hidden**-0.5),
        q_a_norm=(1 + 0.1 * torch.randn(shape.q_lora, generator=g, device=device)).to(
            torch.bfloat16
        ),
        kv_a_norm=(1 + 0.1 * torch.randn(L, generator=g, device=device)).to(
            torch.bfloat16
        ),
        q_b=rn(H * (N + R), shape.q_lora, std=shape.q_lora**-0.5),
        w_uk=rn(H, L, N, std=N**-0.5),
    )


def front_reference(x, w: dict, positions, cs, shape: AttnShape = ATTN_SHAPE):
    """SGLang's MLA prologue on one rank: q_lora (the normed q_a, BF16, the
    indexer's input), the FP8 queries [T, heads, 576] (absorbed nope | RoPE'd
    pe) and the window's FP8 MLA cache rows [T, 576] (normed latent | RoPE'd
    k_pe). Rounding points: each GEMM's BF16 output, the norms' BF16 outputs."""
    H, L, R, N = shape.heads, shape.kv_lora, shape.rope, shape.nope
    a = (x.float() @ w["qkv_a"].float().T).to(torch.bfloat16)
    q_a = a[:, : shape.q_lora]
    kv_a = a[:, shape.q_lora : shape.q_lora + L]
    k_pe = a[:, shape.q_lora + L :]
    q_lora = rms(q_a, w["q_a_norm"])
    kv_n = rms(kv_a, w["kv_a_norm"])
    q = (q_lora.float() @ w["q_b"].float().T).to(torch.bfloat16).view(-1, H, N + R)
    q_nope, q_pe = q[..., :N], q[..., N:]
    q_abs = torch.einsum("thd,hld->thl", q_nope.float(), w["w_uk"].float()).to(
        torch.bfloat16
    )
    cos = cs[positions, : R // 2]
    sin = cs[positions, R // 2 :]
    q_rot = _rope_interleaved(q_pe, cos[:, None, :], sin[:, None, :])
    k_rot = _rope_interleaved(k_pe, cos, sin)
    q8 = torch.cat((q_abs.float(), q_rot), dim=-1).to(torch.float8_e4m3fn)
    kv8 = torch.cat((kv_n.float(), k_rot), dim=-1).to(torch.float8_e4m3fn)
    return q_lora, q8, kv8


def out_weights(shape: AttnShape = ATTN_SHAPE, seed: int = 0, device="cuda") -> dict:
    """The attention output side of one rank: W_UV per head as [head, v, latent]
    (kv_b_proj's value rows, K contiguous), o_proj's [hidden, heads * v] shard."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    H, V, L = shape.heads, shape.v_head, shape.kv_lora
    w_uv = (torch.randn(H, V, L, generator=g, device=device) * L**-0.5).to(
        torch.bfloat16
    )
    o_proj = (
        torch.randn(shape.hidden, H * V, generator=g, device=device) * (H * V) ** -0.5
    ).to(torch.bfloat16)
    return dict(w_uv=w_uv, o_proj=o_proj)


def make_cache(
    tokens: int,
    context: int,
    shape: AttnShape = ATTN_SHAPE,
    seed: int = 1,
    device="cuda",
) -> dict:
    """An MLA cache of ``context`` committed slots scattered over a pool (pages
    shuffled), FP8 query rows of the window and each row's top-k slots: every
    committed slot below the row's causal limit when the context fits top_k,
    else a random top_k of them; -1 past the picks."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    D = shape.kv_lora + shape.rope
    pages = (context + tokens + shape.page - 1) // shape.page
    pool_pages = pages * 2 + 4
    perm = torch.randperm(pool_pages, generator=g, device=device)[:pages]
    slots = (
        perm[:, None] * shape.page + torch.arange(shape.page, device=device)
    ).reshape(-1)
    kv = (torch.randn(pool_pages * shape.page, D, generator=g, device=device)).to(
        torch.float8_e4m3fn
    )
    q = (torch.randn(tokens, shape.heads, D, generator=g, device=device) * 2).to(
        torch.float8_e4m3fn
    )
    topk = torch.full((tokens, shape.top_k), -1, dtype=torch.int32, device=device)
    for t in range(tokens):
        limit = context + t + 1  # the row's own slot and those before it
        if limit <= shape.top_k:
            pick = torch.arange(limit, device=device)
        else:
            pick = torch.randperm(limit, generator=g, device=device)[: shape.top_k]
        topk[t, : pick.numel()] = slots[pick].int()
    return dict(kv_cache=kv, q=q, topk=topk)


def sparse_mla_reference(q, kv_cache, topk, scale=SOFTMAX_SCALE, kv_lora=512):
    """[T, heads, kv_lora] FP32: each row's softmax over its top-k slots of
    q . k * scale, times the slots' latent (the MLA value)."""
    T = q.size(0)
    out = []
    for t in range(T):
        idx = topk[t][topk[t] >= 0].long()
        k = kv_cache[idx].float()
        s = (q[t].float() @ k.T) * scale
        p = torch.softmax(s, dim=-1)
        out.append(p @ k[:, :kv_lora])
    return torch.stack(out)


def out_reference(q, kv_cache, topk, w: dict, shape: AttnShape = ATTN_SHAPE):
    """The sparse MLA (BF16, as the trtllm kernel returns it), the value
    up-projection (BF16 bmm) and this rank's o_proj partial (BF16)."""
    attn = sparse_mla_reference(q, kv_cache, topk, kv_lora=shape.kv_lora).to(
        torch.bfloat16
    )
    v = torch.einsum("thl,hvl->thv", attn.float(), w["w_uv"].float()).to(torch.bfloat16)
    partial = (v.reshape(v.size(0), -1).float() @ w["o_proj"].float().T).to(
        torch.bfloat16
    )
    return attn, v, partial


# ------------------------------------------------------------------ DSA indexer


@dataclasses.dataclass(frozen=True)
class IndexerShape:
    hidden: int = HIDDEN
    q_lora: int = 2048
    heads: int = 32
    head_dim: int = 128
    rope: int = 64
    page: int = 64
    top_k: int = 2048
    k_norm_eps: float = 1e-6


INDEXER_SHAPE = IndexerShape()
# weights_out = gate * softmax_scale * heads ** -0.5 * q_scale (SGLang's
# fused_q_indexer_rope_first_quant).
INDEXER_WEIGHT_SCALE = INDEXER_SHAPE.head_dim**-0.5 * INDEXER_SHAPE.heads**-0.5


def indexer_weights(shape: IndexerShape = INDEXER_SHAPE, seed: int = 0, device="cuda"):
    """wk | weights_proj as one [192, hidden] BF16 matrix (32 zero rows pad it
    to 64-row tiles), wq_b and the key LayerNorm."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    D, H = shape.head_dim, shape.heads
    wkw = torch.zeros(192, shape.hidden, device=device, dtype=torch.bfloat16)
    wkw[: D + H] = (
        torch.randn(D + H, shape.hidden, generator=g, device=device) * 0.02
    ).to(torch.bfloat16)
    wq_b = (torch.randn(H * D, shape.q_lora, generator=g, device=device) * 0.02).to(
        torch.bfloat16
    )
    return dict(
        wkw=wkw,
        wq_b=wq_b,
        k_norm_weight=1 + 0.1 * torch.randn(D, generator=g, device=device),
        k_norm_bias=0.1 * torch.randn(D, generator=g, device=device),
    )


def indexer_inputs(
    tokens: int,
    context: int,
    shape: IndexerShape = INDEXER_SHAPE,
    seed: int = 1,
    device="cuda",
):
    """A window of ``tokens`` rows after ``context`` cached keys: the layer
    input and q_lora, positions, the request's pages (shuffled in a pool), the
    index-K cache (random keys and scales) and the window's slots / lengths."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    P, T, page = context, tokens, shape.page
    pages = (P + T + page - 1) // page
    pool = max(2 * pages, 64)
    cache = torch.empty(pool, 132 * page, dtype=torch.uint8, device=device)
    keys = torch.randn(pool * page, shape.head_dim, generator=g, device=device)
    scales = torch.rand(pool * page, generator=g, device=device) * 0.01 + 0.001
    cache[:, : 128 * page] = (
        keys.to(torch.float8_e4m3fn).view(torch.uint8).view(pool, 128 * page)
    )
    cache[:, 128 * page :] = scales.view(pool, page).view(torch.uint8)
    page_table = torch.randperm(pool, generator=g, device=device)[:pages].to(
        torch.int32
    )
    pos = torch.arange(P, P + T, device=device)
    return dict(
        x=torch.randn(T, shape.hidden, generator=g, device=device).to(torch.bfloat16),
        q_lora=torch.randn(T, shape.q_lora, generator=g, device=device).to(
            torch.bfloat16
        ),
        positions=pos.to(torch.int64),
        cache=cache,
        page_table=page_table,
        cache_slot=(page_table[pos // page].to(torch.int64) * page + pos % page),
        lengths=torch.arange(P + 1, P + T + 1, device=device, dtype=torch.int32),
        cos_sin=cos_sin_cache(P + T + 64, shape.rope, device),
    )


def cache_views(cache: torch.Tensor, shape: IndexerShape = INDEXER_SHAPE):
    """The kernel's views of the [pages, 132 * 64] uint8 index-K cache: keys as
    [pages, 66, 128] E4M3 (rows 0-63), scales as [pages, 2112] FP32 (2048 + j)."""
    pages = cache.size(0)
    return (
        cache.view(torch.float8_e4m3fn).view(pages, 66, shape.head_dim),
        cache.view(torch.float32).view(pages, 33 * shape.page),
    )


def _rope_first(x, cos, sin):
    """Interleaved RoPE of the leading 64 dims of x [..., 128]."""
    return torch.cat([_rope_interleaved(x[..., :64], cos, sin), x[..., 64:]], dim=-1)


def _fp8_rows(x):
    """FP8 per-row quantization: scale max(1e-4, absmax) / 448."""
    scale = x.abs().amax(-1).clamp_min(1e-4) / 448.0
    return (x / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def indexer_reference(inp: dict, w: dict, shape: IndexerShape = INDEXER_SHAPE):
    """FP32 torch reference: the window's FP8 keys and scales, the FP8 queries
    and head weights, and each row's logits over its keys (with the window's
    keys in place); the kernel's rounding points (BF16 GEMM outputs, BF16 keys
    before quantization)."""
    T, D, H = inp["x"].shape[0], shape.head_dim, shape.heads
    kw = (inp["x"].float() @ w["wkw"].float().T).to(torch.bfloat16).float()
    key, gate = kw[:, :D], kw[:, D : D + H]
    cs = inp["cos_sin"][inp["positions"]]
    cos, sin = cs[:, :32], cs[:, 32:]
    mean = key.mean(-1, keepdim=True)
    var = ((key - mean) ** 2).mean(-1, keepdim=True)
    k = (key - mean) * torch.rsqrt(var + shape.k_norm_eps) * w["k_norm_weight"] + w[
        "k_norm_bias"
    ]
    k = _rope_first(k, cos, sin).to(torch.bfloat16).float()
    k8, k_scale = _fp8_rows(k)
    q = (inp["q_lora"].float() @ w["wq_b"].float().T).to(torch.bfloat16).float()
    q = _rope_first(q.view(T, H, D), cos[:, None], sin[:, None])
    q8, q_scale = _fp8_rows(q)
    weights_out = gate * INDEXER_WEIGHT_SCALE * q_scale
    keys8, scales = cache_views(inp["cache"].clone(), shape)
    page, pt = shape.page, inp["page_table"].long()
    n = pt.numel() * page
    kk = keys8[pt, :page].reshape(n, D).float().clone()
    ks = scales[pt, 32 * page :].reshape(n).clone()
    P = int(inp["lengths"][0]) - 1
    kk[P : P + T] = k8.float()
    ks[P : P + T] = k_scale
    s = torch.einsum("thd,kd->thk", q8.float(), kk)
    logits = (torch.relu(s) * weights_out[:, :, None]).sum(1) * ks[None, :]
    return dict(k8=k8, k_scale=k_scale, q8=q8, weights=weights_out, logits=logits)


# -------------------------------------------------------------- MTP draft input


def eh_weights(device, seed: int = 0) -> dict:
    """The MTP draft's embedding and eh weights (replicated on every rank) at
    checkpoint-like scales."""
    g = torch.Generator(device=device).manual_seed(seed)
    return {
        "embed": (
            0.02 * torch.randn(VOCAB, HIDDEN, generator=g, device=device)
        ).bfloat16(),
        "enorm": (1 + 0.1 * torch.randn(HIDDEN, generator=g, device=device)).bfloat16(),
        "hnorm": (1 + 0.1 * torch.randn(HIDDEN, generator=g, device=device)).bfloat16(),
        "eh": (
            0.01 * torch.randn(HIDDEN, 2 * HIDDEN, generator=g, device=device)
        ).bfloat16(),
        "input_norm": (
            1 + 0.1 * torch.randn(HIDDEN, generator=g, device=device)
        ).bfloat16(),
    }


def eh_inputs(rows: int, device, seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """A window's token ids and previous hidden states."""
    g = torch.Generator(device=device).manual_seed(seed)
    ids = torch.randint(0, VOCAB, (rows,), generator=g, device=device)
    prev = (3 * torch.randn(rows, HIDDEN, generator=g, device=device)).bfloat16()
    return ids, prev


def eh_reference(ids, prev, w) -> tuple[torch.Tensor, torch.Tensor]:
    """The stock chain: the embedding, fused_eh_norm (enorm / hnorm), the BF16
    eh_proj GEMM and the decoder's input RMSNorm: (normed output, residual)."""
    eh_in = torch.cat([rms(w["embed"][ids], w["enorm"]), rms(prev, w["hnorm"])], dim=-1)
    residual = torch.mm(eh_in, w["eh"].T)
    return rms(residual, w["input_norm"]), residual
