# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""Mistral 5 Flash (NemoChonk-Flash-422B-A24B) TP4 megakernels: shapes, synthetic weights and
PyTorch references of SGLang #59465's decode / target-verify path (sgl-project/sglang PR
59465, mistral5-day0 3ea0f99cd8).

GDP block (a Gated Delta Product mixer, ``Mistral5GDPMixer`` + ``Mistral5GDPAttnBackend``'s
verify path + the fused all-reduce / wide-residual push):

- ``in_proj`` (BF16) -> BF16 ``projected`` rows ``[z | V0..V2 | K0..K2 | Q | b0..b2 | a]``;
- ``fused_gdp_decode_prep``: the depthwise causal conv (width 4: FP32 products and sum of the
  conv state's 3 columns and the token, SiLU, BF16) of the ``[V | K | Q]`` channels, the
  conv state / dedup verify window updates, ``a`` clamped to ``a_upper``;
- FlashInfer's Cake GDP verify (``cake_gated_delta_product_mtp``): per head the FP32 state
  ``S [64, 128]`` decayed by ``exp(-exp(A_log) softplus(a + dt_bias))`` (softplus threshold
  20), then 3 Householder steps ``S += sigmoid(b_j) (v_j - S k_j) k_j^T`` (``k_j``
  l2-normalized, eps 1e-6), out = ``S l2norm(q) / sqrt(128)`` (BF16); the state after every
  token to the verify scratch;
- ``RMSNormGated`` (group 64, gate first): ``rmsnorm(core * silu(z)) * w`` (BF16);
- ``out_proj`` (BF16) partial, all-reduced over TP;
- the 3-stream wide residual: ``Y_k = retention_k X_k + write_k U`` (FP32), then the next
  block's read(s) ``RMSNorm(sum_k read_k Y_k) * w`` (BF16).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os

import torch
import torch.nn.functional as F

HIDDEN = 5632
GDP_HEADS = 40
HEAD_K = 128
HEAD_V = 64
HOUSEHOLDER = 3
CONV_WIDTH = 4
STREAMS = 3
NORM_EPS = 1e-5  # rms_norm_eps: trunk RMSNorms and the GDP gated norm
QK_EPS = 1e-6  # Cake GDP's q / k l2norm
DECAY_LOWER = -20.0
WINDOW = 4  # NEXTN depth 3: verify rows per request


# The reserved SMs a kind leaves by default (served ABAB 3336644, 12-21: against all-20, C=1 -0.30 ms
# a step, C=2/4/8 within 0.04 ms): a shortcut block's GDP MK, the attention front and out MKs
# leave 48 SMs at 4 rows (the routed path beside them on the alt stream), 12 at 16, 20 otherwise.
RESERVED_DEFAULTS = {
    "GDP": "20",
    "SGDP": "4:48;16:12;20",
    "FRONT": "4:48;16:12;20",
    "OUT": "4:48;16:12;20",
}


def reserved_sms(kind: str, tokens: int | None = None) -> int:
    """The SMs a kind of MK (GDP, SGDP: a shortcut block's GDP MK, FRONT, OUT, MOE, ...) leaves free
    of its persistent grid (``persistent_reserved_sms``): M5F_RESERVED_<KIND>, else
    HELION_PERSISTENT_RESERVED_SMS, else ``RESERVED_DEFAULTS`` (0 for a kind not there); "N" for
    every width or per width "T:N,...[,N]" (a bare N: the other widths; ";" separates as well as
    ",").
    Served, SGLang's routed-MoE path (router, fc1, experts) runs on its alt stream beside the
    mixer MKs on the SMs they leave."""
    spec = os.environ.get(f"M5F_RESERVED_{kind}")
    if spec is None:
        spec = os.environ.get(
            "HELION_PERSISTENT_RESERVED_SMS", RESERVED_DEFAULTS.get(kind, "0")
        )
    return width_value(spec, tokens)


def width_value(spec: str, tokens: int | None = None) -> int:
    """A per-width int setting "N" or "T:N,...[,N]" (";" separates too; a bare N: the other
    widths) at ``tokens`` rows (None: the bare N)."""
    default, table = 0, {}
    for part in spec.replace(";", ",").split(","):
        if ":" in part:
            t, n = part.split(":")
            table[int(t)] = int(n)
        elif part.strip():
            default = int(part)
    return table.get(tokens, default) if tokens is not None else default


# Served, a shortcut GDP + MoE block runs the fused GDP + routed MK (m5f_sgdp_routed_tp4: our
# routed experts) at every width, M5F_FUSED overriding ("0": the GDP MK beside SGLang's routed
# path, FlashInfer's experts). overlap_bench 12-21 against that: B=1/2/4 54.6/73.4/109.0 vs
# 59.2/77.3/111.6 us; B=8 166.5 vs 158.0 (open).
FUSED_DEFAULT = "1"


def fused(tokens: int) -> bool:
    return width_value(os.environ.get("M5F_FUSED", FUSED_DEFAULT), tokens) != 0


# Served, a shortcut attention + MoE block on a dense verify step (every request's keys fit the
# top-k) runs the dense-step MK (m5f_sattn_dense_tp4: the front, out and routed roots in one
# launch; our routed experts) at every width, M5F_DENSE_FUSED overriding ("0": the front + out
# MKs beside SGLang's routed path). attn_overlap_bench 12-21 (context 700) against that: B=1/2/4
# 48.4/68.3/100.8 vs 53.4/72.0/104.7 us; B=8 164.0 vs 148.3 (open).
DENSE_FUSED_DEFAULT = "1"


def dense_fused(tokens: int) -> bool:
    return (
        width_value(os.environ.get("M5F_DENSE_FUSED", DENSE_FUSED_DEFAULT), tokens) != 0
    )


# Served, a shortcut attention + MoE block on a sparse verify step (a request past the top-k) runs
# the front MK with the routed head (m5f_attn_front_routed_tp4), SGLang's top-k, then the out MK
# with the routed experts (m5f_attn_out_experts_tp4; our routed experts) at every width,
# M5F_SPARSE_FUSED overriding ("0": the front + out MKs beside SGLang's routed path).
# sparse_bench 12-22 (random routing; B=1/2/4/8 us) against that at 8K: 60.7/80.4/114.6/187.2 vs
# 65.6/84.0/123.7/176.9; 32K: 65.2/87.7/122.6/199.3 vs 68.1/84.5/124.7/194.7; 128K:
# 69.9/97.6/140.1/235.2 vs 72.3/92.8/143.5/250.0 (the losses: the out MK's sparse MQA tasks hold
# most workers while the experts wait, open).
SPARSE_FUSED_DEFAULT = "1"


def sparse_fused(tokens: int) -> bool:
    return (
        width_value(os.environ.get("M5F_SPARSE_FUSED", SPARSE_FUSED_DEFAULT), tokens)
        != 0
    )


@functools.cache
def with_reserved(kernel, reserved: int):
    """``kernel`` with ``persistent_reserved_sms=reserved`` (itself when it already has it)."""
    import helion

    if kernel.settings.persistent_reserved_sms == reserved:
        return kernel
    return helion.Kernel(
        kernel.fn,
        settings=dataclasses.replace(kernel.settings, persistent_reserved_sms=reserved),
    )


def compile_for_width(kernel, kind: str, mk_config, args: tuple, token_arg: str):
    """``kernel`` compiled for ``args`` with the width's reserved SMs (the width: the first
    dimension of the argument ``token_arg``)."""
    from pretuned_kernels.megakernels._ring_config import compiled

    tokens = args[list(kernel.signature.parameters).index(token_arg)].size(0)
    return compiled(with_reserved(kernel, reserved_sms(kind, tokens)), mk_config, args)


@dataclasses.dataclass(frozen=True)
class GdpShape:
    world: int = 4
    hidden: int = HIDDEN

    @property
    def heads(self) -> int:
        return GDP_HEADS // self.world

    @property
    def value_dim(self) -> int:
        return self.heads * HEAD_V

    @property
    def key_dim(self) -> int:
        return self.heads * HEAD_K

    @property
    def conv_dim(self) -> int:
        return HOUSEHOLDER * self.value_dim + (HOUSEHOLDER + 1) * self.key_dim

    @property
    def proj_dim(self) -> int:
        """in_proj's local rows ``[z | V | K | Q | b | a]`` (unpadded)."""
        return self.value_dim + self.conv_dim + (HOUSEHOLDER + 1) * self.heads

    @property
    def proj_rows(self) -> int:
        """SGLang pads the local in_proj rows to a multiple of 32 (zero rows)."""
        return (self.proj_dim + 31) // 32 * 32

    # projected column offsets
    @property
    def v_off(self) -> int:
        return self.value_dim

    @property
    def k_off(self) -> int:
        return self.value_dim + HOUSEHOLDER * self.value_dim

    @property
    def q_off(self) -> int:
        return self.k_off + HOUSEHOLDER * self.key_dim

    @property
    def b_off(self) -> int:
        return self.value_dim + self.conv_dim

    @property
    def a_off(self) -> int:
        return self.b_off + HOUSEHOLDER * self.heads


GDP_SHAPE = GdpShape()  # the served TP4 shape


def gdp_weights(
    shape: GdpShape = GDP_SHAPE, rank: int = 0, seed: int = 0, device="cuda"
) -> dict:
    """One rank's GDP block weights (the rank's head shard) and the wide-residual
    coefficients of this block and the next block's reads."""
    g = torch.Generator(device=device)
    g.manual_seed(3000 + seed * 16 + rank)
    H, NP = shape.hidden, shape.proj_rows
    w_in = torch.randn(NP, H, generator=g, device=device) * 0.02
    w_in[shape.proj_dim :] = 0.0
    a_log = torch.log(torch.rand(shape.heads, generator=g, device=device) * 15 + 1)
    dt_bias = torch.randn(shape.heads, generator=g, device=device) * 0.5
    bound = torch.expm1(-DECAY_LOWER * torch.exp(-a_log))
    a_upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny)) - dt_bias
    gr = torch.Generator(device=device)
    gr.manual_seed(4000 + seed)  # replicated: the residual coefficients, the next norms
    logit = lambda *s: torch.randn(*s, generator=gr, device=device)  # noqa: E731
    write_w = 2.0 * torch.sigmoid(logit(STREAMS) - 3.0)
    retention = 1.0 - 0.1 * torch.sigmoid(-(logit(STREAMS) + 4.0))
    return {
        "w_in": w_in.to(torch.bfloat16),
        "conv_w": (
            torch.randn(shape.conv_dim, CONV_WIDTH, generator=g, device=device) * 0.3
        ).to(torch.bfloat16),
        "a_log": a_log.float(),
        "dt_bias": dt_bias.float(),
        "a_upper": a_upper.float(),
        "norm_w": (
            1.0 + 0.1 * torch.randn(shape.value_dim, generator=g, device=device)
        ).to(torch.bfloat16),
        "w_out": (
            torch.randn(H, shape.value_dim, generator=g, device=device) * 0.02
        ).to(torch.bfloat16),
        "conn": torch.stack([write_w, retention]).float(),
        "reads": torch.sigmoid(logit(2, STREAMS)).float(),
        "norm_next": (1.0 + 0.1 * logit(2, H)).to(torch.bfloat16),
    }


def gdp_state(shape: GdpShape, slots: int, seed: int = 0, device="cuda") -> dict:
    g = torch.Generator(device=device)
    g.manual_seed(5000 + seed)
    return {
        "conv_state": (
            torch.randn(slots, shape.conv_dim, 3, generator=g, device=device)
        ).to(torch.bfloat16),
        "ssm": torch.randn(
            slots, shape.heads, HEAD_V, HEAD_K, generator=g, device=device
        )
        * 0.1,
    }


# --------------------------------------------------------------------------- references


def in_proj(x, w_in):
    return (x.float() @ w_in.float().T).to(torch.bfloat16)


def gdp_prep(
    projected, conv_state, conv_w, a_upper, shape: GdpShape, win: int = WINDOW
):
    """SGLang's ``fused_gdp_decode_prep`` (verify, Householder-major): per request the conv
    over its ``win`` rows. Returns q [T, H, 128], k [T, n, H, 128], v [T, n, H, 64], z
    [T, H*64], a [T, H], b [T, n, H] (BF16), the post-window conv state and the dedup
    window rows [B, conv_dim, win + 2]."""
    T = projected.size(0)
    B = T // win
    h, vd, kd, cd = shape.heads, shape.value_dim, shape.key_dim, shape.conv_dim
    xin = projected[:, vd : vd + cd].float().view(B, win, cd)
    w = conv_w.float()
    st = conv_state.float().clone()  # [B, cd, 3]
    window = torch.cat([st[:, :, 1:3], xin.transpose(1, 2)], dim=2).to(torch.bfloat16)
    ys = []
    for t in range(win):
        acc = st[:, :, 0] * w[:, 0] + st[:, :, 1] * w[:, 1] + st[:, :, 2] * w[:, 2]
        acc = acc + xin[:, t] * w[:, 3]
        ys.append((acc * torch.sigmoid(acc)).to(torch.bfloat16))
        st = torch.cat([st[:, :, 1:], xin[:, t, :, None]], dim=2)
    y = torch.stack(ys, 1).reshape(T, cd)
    v = y[:, : HOUSEHOLDER * vd].reshape(T, HOUSEHOLDER, h, HEAD_V)
    k = y[:, HOUSEHOLDER * vd : HOUSEHOLDER * vd + HOUSEHOLDER * kd].reshape(
        T, HOUSEHOLDER, h, HEAD_K
    )
    q = y[:, HOUSEHOLDER * vd + HOUSEHOLDER * kd :].reshape(T, h, HEAD_K)
    z = projected[:, :vd]
    b = projected[:, shape.b_off : shape.b_off + HOUSEHOLDER * h].reshape(
        T, HOUSEHOLDER, h
    )
    a = torch.minimum(projected[:, shape.a_off : shape.a_off + h].float(), a_upper).to(
        torch.bfloat16
    )
    return {
        "q": q,
        "k": k,
        "v": v,
        "z": z,
        "a": a,
        "b": b,
        "conv_state": st.to(torch.bfloat16),
        "window": window,
        "conv": y,
    }


def _l2n(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + QK_EPS)


def gdp_core(prep, ssm, a_log, dt_bias, win: int = WINDOW):
    """Cake GDP verify: outputs [T, H, 64] (BF16) and the states after every token
    [B, win, H, 64, 128] (FP32) from the requests' states ``ssm`` [B, H, 64, 128]."""
    q, k, v, a, b = (prep[n].float() for n in ("q", "k", "v", "a", "b"))
    T, H = q.shape[0], q.shape[1]
    B = T // win
    S = ssm.float().clone()
    outs, states = [], []
    for t in range(win):
        rows = torch.arange(B, device=q.device) * win + t
        x = a[rows] + dt_bias
        sp = torch.where(x > 20.0, x, torch.log1p(torch.exp(torch.clamp(x, max=20.0))))
        alpha = torch.exp(-torch.exp(a_log) * sp)  # [B, H]
        S = S * alpha[:, :, None, None]
        for j in range(HOUSEHOLDER):
            kq = _l2n(k[rows, j])  # [B, H, 128]
            u = (S * kq[:, :, None, :]).sum(-1)  # [B, H, 64]
            beta = torch.sigmoid(b[rows, j])  # [B, H]
            S = S + (beta[:, :, None] * (v[rows, j] - u))[..., None] * kq[:, :, None, :]
        qn = _l2n(q[rows])
        outs.append(
            ((S * qn[:, :, None, :]).sum(-1) / math.sqrt(HEAD_K)).to(torch.bfloat16)
        )
        states.append(S.clone())
    out = torch.stack(outs, 1).reshape(T, H, HEAD_V)
    return out, torch.stack(states, 1)


def gated_norm(core, z, norm_w, eps: float = NORM_EPS):
    T = core.size(0)
    x = core.float().reshape(T, -1) * F.silu(z.float())
    xg = x.view(T, -1, HEAD_V)
    rstd = torch.rsqrt(xg.square().mean(-1, keepdim=True) + eps)
    return ((xg * rstd).reshape(T, -1) * norm_w.float()).to(torch.bfloat16)


def out_proj(y, w_out):
    return (y.float() @ w_out.float().T).to(torch.bfloat16)


def wide_tail(update_sum, streams, conn, reads, norm_next, eps: float = NORM_EPS):
    """The wide residual write of the all-reduced update (FP32) and the next block's
    reads: streams out [T, 3, H] FP32 and the read inputs [R, T, H] BF16."""
    write_w, retention = conn[0], conn[1]
    y = (
        retention[None, :, None] * streams.float()
        + write_w[None, :, None] * update_sum.float()[:, None, :]
    )
    # (update_sum: the all-reduce's BF16 row, plus any extra update, in FP32)
    outs = []
    for r in range(reads.size(0)):
        rd = (
            (reads[r][None, :, None] * y).sum(1).to(torch.bfloat16).float()
        )  # the read is BF16
        rstd = torch.rsqrt(rd.square().mean(-1, keepdim=True) + eps)
        outs.append((rd * rstd * norm_next[r].float()).to(torch.bfloat16))
    return y, torch.stack(outs)


# --------------------------------------------------------------------------- MoE output side
LATENT = 1536
SHARED_I = 7168  # shared expert intermediate (TP-sharded)
DENSE_I = 22528  # dense MLP intermediate (TP-sharded)
CLAMP = 16.0  # activation_clamp_value


def moe_tail_weights(
    world: int = 4, rank: int = 0, seed: int = 0, dense: bool = False, device="cuda"
) -> dict:
    """One rank's MoE output-side weights (BF16): the shared expert's up / down shards (or a
    dense MLP's), the latent RMSNorm + fc2_latent (replicated), the moe connection and the
    next block's reads."""
    g = torch.Generator(device=device)
    g.manual_seed(6000 + seed * 16 + rank)
    inter = (DENSE_I if dense else SHARED_I) // world

    def r(*s: int, sc=0.02):
        return (torch.randn(*s, generator=g, device=device) * sc).to(torch.bfloat16)

    gr = torch.Generator(device=device)
    gr.manual_seed(7000 + seed)  # replicated

    def rr(*s: int, sc=0.02):
        return (torch.randn(*s, generator=gr, device=device) * sc).to(torch.bfloat16)

    logit = lambda *s: torch.randn(*s, generator=gr, device=device)  # noqa: E731
    w = {
        "w_up": r(inter, HIDDEN, sc=0.03),
        "w_down": r(HIDDEN, inter),
        "conn": torch.stack(
            [
                2.0 * torch.sigmoid(logit(STREAMS) - 3.0),
                1.0 - 0.1 * torch.sigmoid(-(logit(STREAMS) + 4.0)),
            ]
        ).float(),
        "reads": torch.sigmoid(logit(2, STREAMS)).float(),
        "norm_next": (1.0 + 0.1 * logit(2, HIDDEN)).to(torch.bfloat16),
    }
    if not dense:
        w["fc2_norm"] = (1.0 + 0.1 * logit(LATENT)).to(torch.bfloat16)
        w["w_fc2"] = rr(HIDDEN, LATENT)
        w["f2_span"] = (
            rank * HIDDEN // world,
            (rank + 1) * HIDDEN // world,
        )  # this rank's fc2 rows
    return w


def clamped_relu2(x, clamp: float = CLAMP):
    """SGLang's fused clamped_relu2: relu(c tanh(x / c))^2 in FP32 from the BF16 input, BF16."""
    c = clamp * torch.tanh(x.float() / clamp)
    return torch.square(torch.relu(c)).to(torch.bfloat16)


def mlp_partial(x, w_up, w_down):
    """A TP shard of the (shared expert / dense) MLP: BF16 GEMM outputs."""
    h = (x.float() @ w_up.float().T).to(torch.bfloat16)
    return (clamped_relu2(h).float() @ w_down.float().T).to(torch.bfloat16)


def routed_finish(routed_sum, fc2_norm, w_fc2, eps: float = NORM_EPS):
    """finish_routed after the all-reduce: the latent RMSNorm (BF16 in) and fc2_latent (BF16)."""
    x = routed_sum.to(torch.bfloat16).float()
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    y = (x * rstd * fc2_norm.float()).to(torch.bfloat16)
    return (y.float() @ w_fc2.float().T).to(torch.bfloat16)


# --------------------------------------------------------------------------- DSA attention
# Mistral5Attention (NoPE MQA, 32 q heads / 1 kv head of 256, TP4: 8 q heads a rank, the kv
# head replicated) + Mistral5DSAIndexer (8 heads x 128, replicated) + Mistral5DsaAttnBackend's
# verify path with the FP8 KV cache: fused_indexer_q_quant, fused_store_fp8_kv_block128,
# fused_indexer_k_norm_quant_store, DeepGEMM fp8_paged_mqa_logits, topk_transform_paged_v2,
# sparse_mqa_prefill_triton (FP8 block-128 loop), o_proj, the fused push all-reduce.
Q_HEADS = 8  # per rank
HEAD_D = 256
IDX_HEADS = 8
IDX_D = 128
IDX_EPS = 1e-6  # dsa norm_eps: the indexer's LayerNorms
TOPK = 2048
PAGE = 64
FP8_MAX = 448.0
QKV_ROWS = Q_HEADS * HEAD_D + 2 * HEAD_D  # 2560 per rank
X_ROWS = QKV_ROWS + IDX_D + IDX_HEADS  # + the indexer's wk | weights_proj: 2696


def attn_weights(world: int = 4, rank: int = 0, seed: int = 0, device="cuda") -> dict:
    """One rank's attention block weights: w_x = wq shard | wk | wv | indexer wk |
    weights_proj (BF16 [2696, 5632]), the indexer's wq_b (BF16 [1024, 5632]) and LayerNorms
    (FP32 params holding the checkpoint's BF16 values), o_proj's shard (BF16 [5632, 2048]),
    the attention connection and the next block's reads."""
    g = torch.Generator(device=device)
    g.manual_seed(8000 + seed * 16 + rank)
    gr = torch.Generator(device=device)
    gr.manual_seed(9000 + seed)  # replicated

    def r(gen, *s: int, sc=0.02):
        return (torch.randn(*s, generator=gen, device=device) * sc).to(torch.bfloat16)

    logit = lambda *s: torch.randn(*s, generator=gr, device=device)  # noqa: E731
    bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    w_x = torch.cat(
        [
            r(g, Q_HEADS * HEAD_D, HIDDEN, sc=0.03),
            r(gr, 2 * HEAD_D, HIDDEN, sc=0.03),
            r(gr, IDX_D, HIDDEN, sc=0.03),
            r(gr, IDX_HEADS, HIDDEN, sc=0.05),
        ]
    )
    return {
        "w_x": w_x,
        "w_qb": r(gr, IDX_HEADS * IDX_D, HIDDEN, sc=0.03),
        "ln_w": bf(1.0 + 0.1 * logit(HIDDEN)),
        "ln_b": bf(0.05 * logit(HIDDEN)),
        "kn_w": bf(1.0 + 0.1 * logit(IDX_D)),
        "kn_b": bf(0.05 * logit(IDX_D)),
        "w_o": r(g, HIDDEN, Q_HEADS * HEAD_D, sc=0.02),
        "conn": torch.stack(
            [
                2.0 * torch.sigmoid(logit(STREAMS) - 3.0),
                1.0 - 0.1 * torch.sigmoid(-(logit(STREAMS) + 4.0)),
            ]
        ).float(),
        "reads": torch.sigmoid(logit(2, STREAMS)).float(),
        "norm_next": (1.0 + 0.1 * logit(2, HIDDEN)).to(torch.bfloat16),
    }


def pow2_scale(amax, floor: float = 0.0):
    """_ue8m0_pow2_scale: the FP32 power of two at or above max(amax, floor) / 448 (exact,
    by bits) and its reciprocal (0 for a zero scale)."""
    raw = torch.clamp(amax.float(), min=floor) / FP8_MAX
    bits = (raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    scale = bits.view(torch.float32)
    inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    return scale, inv


def fp8(x, inv):
    return torch.clamp(x * inv, -FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)


def attn_front(x, w, kv_floor: float = 0.0, idx_floor: float = 1e-10):
    """The front's outputs for the block input x [T, 5632] (BF16): q [T, 2048] (BF16), the
    window's FP8 K / V rows [T, 256] and scales [T, 4] (sk0, sk1, sv0, sv1), the index keys
    [T, 128] (E4M3) and scales [T], the index queries [T, 8, 128] (E4M3), their scales
    [T, 8] and the head weights [T, 8] (weights_proj * 8^-0.5 128^-0.5 * q_scale)."""
    T = x.size(0)
    proj = (x.float() @ w["w_x"].float().T).to(torch.bfloat16).float()
    q = proj[:, : Q_HEADS * HEAD_D].to(torch.bfloat16)
    k = proj[:, Q_HEADS * HEAD_D : Q_HEADS * HEAD_D + HEAD_D]
    v = proj[:, Q_HEADS * HEAD_D + HEAD_D : QKV_ROWS]
    kr = proj[:, QKV_ROWS : QKV_ROWS + IDX_D]
    raw_w = proj[:, QKV_ROWS + IDX_D :]
    kv8, kv_sc = [], []
    for t in (k, v):
        groups = t.view(T, 2, 128)
        sc, inv = pow2_scale(groups.abs().amax(-1), kv_floor)
        kv8.append(fp8(groups, inv[..., None]).view(T, HEAD_D))
        kv_sc.append(sc)
    kv_scales = torch.stack(
        [kv_sc[0][:, 0], kv_sc[0][:, 1], kv_sc[1][:, 0], kv_sc[1][:, 1]], dim=1
    )
    kn = (
        F.layer_norm(kr, (IDX_D,), w["kn_w"], w["kn_b"], IDX_EPS)
        .to(torch.bfloat16)
        .float()
    )
    ik_sc, ik_inv = pow2_scale(kn.abs().amax(-1), idx_floor)
    ik8 = fp8(kn, ik_inv[:, None])
    ln = F.layer_norm(x.float(), (HIDDEN,), w["ln_w"], w["ln_b"], IDX_EPS).to(
        torch.bfloat16
    )
    qi = (
        (ln.float() @ w["w_qb"].float().T)
        .to(torch.bfloat16)
        .float()
        .view(T, IDX_HEADS, IDX_D)
    )
    iq_sc, iq_inv = pow2_scale(qi.abs().amax(-1), idx_floor)
    iq8 = fp8(qi, iq_inv[..., None])
    weights = raw_w * ((IDX_HEADS**-0.5) * (IDX_D**-0.5)) * iq_sc
    return {
        "q": q,
        "k8": kv8[0],
        "v8": kv8[1],
        "kv_scales": kv_scales,
        "ik8": ik8,
        "ik_scale": ik_sc,
        "iq8": iq8,
        "iq_scale": iq_sc,
        "weights": weights,
    }


def index_logits(iq8, weights, keys8, key_scales):
    """DeepGEMM's fp8_paged_mqa_logits for one row: sum_h w_h relu(q_h . k_j) * scale_j over
    the row's keys [n, 128] (E4M3) -> [n] FP32."""
    s = keys8.float() @ iq8.float().T  # [n, heads]
    return (torch.relu(s) * weights[None, :]).sum(-1) * key_scales


def sparse_mqa(q, k8, v8, scales, sm_scale: float = HEAD_D**-0.5):
    """sparse_mqa_prefill_triton's FP8 path for one row over its picked keys: q [8, 256]
    (BF16) * sm_scale * log2(e) rounded to BF16, K / V [n, 256] (E4M3, per-128 scales
    [n, 4]), base-2 softmax, P * sv in BF16 against V -> [8, 256] BF16."""
    qs = (q.float() * (sm_scale * 1.4426950408889634)).to(torch.bfloat16).float()
    kf = k8.float()
    s = (qs[:, :128] @ kf[:, :128].T) * scales[None, :, 0] + (
        qs[:, 128:] @ kf[:, 128:].T
    ) * scales[None, :, 1]
    m = s.amax(-1, keepdim=True)
    p = torch.exp2(s - m)
    den = p.sum(-1, keepdim=True)
    vf = v8.float()
    o0 = (p * scales[None, :, 2]).to(torch.bfloat16).float() @ vf[:, :128]
    o1 = (p * scales[None, :, 3]).to(torch.bfloat16).float() @ vf[:, 128:]
    return (torch.cat([o0, o1], -1) / den).to(torch.bfloat16)
