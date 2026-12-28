# ruff: noqa: ANN001, ANN202, C408
"""Synthetic GLM-5.4 TP4 inputs and the torch references of what GLM-5.4
(``GlmLoop``) adds to GLM-5.3's layers; GLM-5.3's generators and references
(``glm5_3_tp4/_setup.py``) serve everything the two models share (the MLA front,
the sparse MLA output side, the NVFP4 MoE, the DSA indexer's layouts).

GLM-5.4 runs GLM-5.3's backbone (hidden 6144, MLA, 256 experts top-8, the DSA
indexer) as 26 prelude layers, 28 loop layers run twice and 24 coda layers: 106
layer passes a token. Its additions, in SGLang's semantics (#60922):

- The dual bank: a later loop cycle's layer attends, in one softmax, the paired
  cycle-0 layer's MLA cache at that layer's top-k (the prefix bank) and its own
  MLA cache over the causal window [p - 127, p] (the current bank, in SGLang's
  hybrid SWA pool). A token in both banks counts twice (as in training).
  ``make_window`` / ``dual_bank_reference``.
- The loop's region entries (before the input norm of the first loop layer, of
  the second cycle's first layer and of the first coda layer): the residual
  stream x (BF16) is blended with the cycle's input and a per-token damp gate
  beta = sigmoid(gate(rms_norm(x))) taken (``region_entry_reference``).
- The indexer's queries and keys pass a Hadamard transform (scale 128^-0.5)
  after RoPE (SGLang's ``rotate_activation``, kept for MRoPE models), and the
  RoPE is MRoPE, which for text and for decode tokens is the plain interleaved
  RoPE at one position per token (``hadamard_matrix``,
  ``indexer_key_reference``, ``indexer_reference``).
"""

from __future__ import annotations

from pretuned_kernels.megakernels.glm5_3_tp4._setup import ATTN_SHAPE
from pretuned_kernels.megakernels.glm5_3_tp4._setup import INDEXER_SHAPE
from pretuned_kernels.megakernels.glm5_3_tp4._setup import INDEXER_WEIGHT_SCALE
from pretuned_kernels.megakernels.glm5_3_tp4._setup import SOFTMAX_SCALE
from pretuned_kernels.megakernels.glm5_3_tp4._setup import AttnShape
from pretuned_kernels.megakernels.glm5_3_tp4._setup import IndexerShape
from pretuned_kernels.megakernels.glm5_3_tp4._setup import _fp8_rows
from pretuned_kernels.megakernels.glm5_3_tp4._setup import _rope_first
from pretuned_kernels.megakernels.glm5_3_tp4._setup import cache_views
import torch

# loop_swa_window: the current bank's width.
WINDOW = 128
# The loop: prelude, loop layers, cycles, coda (106 effective layer slots).
PRELUDE, LOOP, CYCLES, CODA = 26, 28, 2, 24
# torch.nn.functional.rms_norm's eps when given none: FP32's epsilon (the gate's
# RMSNorm has no weight and no eps of its own).
GATE_EPS = torch.finfo(torch.float32).eps


# ----------------------------------------------------------------- dual bank


def make_window(
    tokens: int,
    context: int,
    shape: AttnShape = ATTN_SHAPE,
    window: int = WINDOW,
    seed: int = 21,
    device="cuda",
) -> dict:
    """A later-cycle layer's current bank for a step of ``tokens`` rows after
    ``context`` committed positions: its own MLA cache (random FP8 rows over a
    shuffled pool, as SGLang's window sub-pool holds them) and each row's window
    slots [tokens, window] int32, ascending positions max(0, p - window + 1) ..
    p (row t at p = context + t), -1 before position 0 (SGLang's split-K order;
    padded at the front)."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    D = shape.kv_lora + shape.rope
    positions = context + tokens
    pool = 2 * positions + 4 * window
    slot_of = torch.randperm(pool, generator=g, device=device)[:positions]
    cache = torch.randn(pool, D, generator=g, device=device).to(torch.float8_e4m3fn)
    p = context + torch.arange(tokens, device=device)[:, None]
    pos = p - (window - 1) + torch.arange(window, device=device)[None, :]
    slots = torch.where(pos >= 0, slot_of[pos.clamp_min(0)], -1).to(torch.int32)
    return dict(window_cache=cache, window_slots=slots)


def dual_bank_reference(
    q, kv_cache, topk, window_cache, window_slots, scale=SOFTMAX_SCALE, kv_lora=512
):
    """[T, heads, kv_lora] FP32: each row's one softmax over its top-k slots of
    ``kv_cache`` and its window slots of ``window_cache`` (a token in both banks
    counts twice) of q . k * scale, times the slots' latent."""
    out = []
    for t in range(q.size(0)):
        k = torch.cat(
            (
                kv_cache[topk[t][topk[t] >= 0].long()].float(),
                window_cache[window_slots[t][window_slots[t] >= 0].long()].float(),
            )
        )
        p = torch.softmax((q[t].float() @ k.T) * scale, dim=-1)
        out.append(p @ k[:, :kv_lora])
    return torch.stack(out)


def dual_out_reference(
    q, kv_cache, topk, window_cache, window_slots, w: dict, shape=ATTN_SHAPE
):
    """``glm5_3_tp4._setup.out_reference`` with the dual bank: the attention
    (BF16), the value up-projection (BF16) and this rank's o_proj partial."""
    attn = dual_bank_reference(
        q, kv_cache, topk, window_cache, window_slots, kv_lora=shape.kv_lora
    ).to(torch.bfloat16)
    v = torch.einsum("thl,hvl->thv", attn.float(), w["w_uv"].float()).to(torch.bfloat16)
    partial = (v.reshape(v.size(0), -1).float() @ w["o_proj"].float().T).to(
        torch.bfloat16
    )
    return attn, v, partial


# -------------------------------------------------------------- region entry


def gate_weights(hidden: int = 6144, seed: int = 31, device="cuda") -> dict:
    """A loop cycle's damp gate: nn.Linear(hidden, 1) in BF16."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return dict(
        gate_w=(torch.randn(hidden, generator=g, device=device) * hidden**-0.5).to(
            torch.bfloat16
        ),
        gate_b=(torch.randn(1, generator=g, device=device) * 0.5).to(torch.bfloat16),
    )


def region_entry_reference(pre, cycle_input=None, beta=None, gate_w=None, gate_b=None):
    """SGLang's region entry on the folded residual stream ``pre`` [T, hidden]
    BF16 (the all-reduce's sum plus the residual): with ``cycle_input`` / ``beta``
    (the second cycle's and the coda's entries) the blend x = x_in + beta (pre -
    x_in), each op rounded to BF16 as torch runs it; with ``gate_w`` (the two
    cycles' entries) beta' = sigmoid(gate(rms_norm(x))), the norm weightless at
    FP32's epsilon, BF16 at each op. Returns (x, beta' [T, 1] or None)."""
    x = pre
    if cycle_input is not None:
        d = (pre.float() - cycle_input.float()).to(torch.bfloat16)
        p = (beta.float() * d.float()).to(torch.bfloat16)
        x = (cycle_input.float() + p.float()).to(torch.bfloat16)
    if gate_w is None:
        return x, None
    xf = x.float()
    normed = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + GATE_EPS)).to(
        torch.bfloat16
    )
    logit = (normed.float() @ gate_w.float()[:, None] + gate_b.float()).to(
        torch.bfloat16
    )
    return x, torch.sigmoid(logit.float()).to(torch.bfloat16)


# ------------------------------------------------------- indexer (Hadamard)


def hadamard_matrix(n: int = 128, device="cuda") -> torch.Tensor:
    """Sylvester's +-1 Hadamard matrix [n, n] (exact in BF16; symmetric):
    H[i, j] = (-1)^popcount(i & j). x H * n^-0.5 is SGLang's rotate_activation."""
    i = torch.arange(n, device=device)
    bits = i[:, None] & i[None, :]
    parity = torch.zeros_like(bits)
    while bool(bits.any()):
        parity ^= bits & 1
        bits = bits >> 1
    return (1 - 2 * parity).float()


def _rotate(x: torch.Tensor) -> torch.Tensor:
    """rotate_activation on BF16 rows [..., 128] (FP32 math, BF16 out)."""
    n = x.size(-1)
    return (x.float() @ hadamard_matrix(n, x.device) * n**-0.5).to(torch.bfloat16)


def indexer_key_reference(
    x, positions, cos_sin, w: dict, shape: IndexerShape = INDEXER_SHAPE
):
    """GLM-5.4's indexer keys: GLM-5.3's (wk | weights_proj GEMM, LayerNorm,
    RoPE of the leading 64 dims, BF16) then the Hadamard (BF16) and the FP8 row
    quantization. Returns (FP8 keys, scales, BF16 head gates)."""
    D, H = shape.head_dim, shape.heads
    kw = (x.float() @ w["wkw"].float().T).to(torch.bfloat16).float()
    key, gate = kw[:, :D], kw[:, D : D + H]
    cs = cos_sin[positions]
    cos, sin = cs[:, :32], cs[:, 32:]
    mean = key.mean(-1, keepdim=True)
    var = ((key - mean) ** 2).mean(-1, keepdim=True)
    k = (key - mean) * torch.rsqrt(var + shape.k_norm_eps) * w["k_norm_weight"] + w[
        "k_norm_bias"
    ]
    k = _rope_first(k, cos, sin).to(torch.bfloat16)
    k8, k_scale = _fp8_rows(_rotate(k).float())
    return k8, k_scale, gate.to(torch.bfloat16)


def indexer_reference(inp: dict, w: dict, shape: IndexerShape = INDEXER_SHAPE):
    """GLM-5.3's ``indexer_reference`` (``folded``, one scale per 8 heads) with
    the Hadamard on the queries and keys: the window's FP8 keys and scales, the
    head gates, the FP8 queries, row scales and signs, and each row's logits
    over its keys (the window's keys in place)."""
    T, D, H = inp["x"].shape[0], shape.head_dim, shape.heads
    k8, k_scale, gate_bf = indexer_key_reference(
        inp["x"], inp["positions"], inp["cos_sin"], w, shape
    )
    gate = gate_bf.float()
    cs = inp["cos_sin"][inp["positions"]]
    cos, sin = cs[:, :32], cs[:, 32:]
    q = (inp["q_lora"].float() @ w["wq_b"].float().T).to(torch.bfloat16).float()
    q = _rope_first(q.view(T, H, D), cos[:, None], sin[:, None]).to(torch.bfloat16)
    q = _rotate(q).float()
    wt = gate * INDEXER_WEIGHT_SCALE
    n = 8
    q8, row_scale = _fp8_rows((wt.abs()[:, :, None] * q).view(T, H // n, n * D))
    q8 = q8.view(T, H, D)
    neg = wt < 0
    weights_out = torch.where(neg, -1.0, 1.0) * row_scale.repeat_interleave(n, 1)
    bit = torch.tensor([1 << h for h in range(H)], device=gate.device)
    signs = (neg.long() * bit).sum(1).to(torch.int64)
    signs = torch.where(signs >= 1 << 31, signs - (1 << 32), signs).to(torch.int32)
    keys8, scales = cache_views(inp["cache"].clone(), shape)
    page, pt = shape.page, inp["page_table"].long()
    nk = pt.numel() * page
    kk = keys8[pt, :page].reshape(nk, D).float().clone()
    ks = scales[pt, 32 * page :].reshape(nk).clone()
    P = int(inp["lengths"][0]) - 1
    kk[P : P + T] = k8.float()
    ks[P : P + T] = k_scale
    s = torch.einsum("thd,kd->thk", q8.float(), kk)
    logits = (torch.relu(s) * weights_out[:, :, None]).sum(1) * ks[None, :]
    return dict(
        k8=k8,
        k_scale=k_scale,
        gates=gate_bf,
        q8=q8,
        weights=weights_out,
        logits=logits,
        row_scale=row_scale,
        signs=signs,
    )
