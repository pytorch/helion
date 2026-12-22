# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""The routed-MoE roots' shared pieces for the m5f megakernels that fold SGLang #59465's
``Mistral5ShortcutMoELayer.forward_routed_local`` into a mixer MK (m5f_sgdp_routed_tp4: the
GDP MK; the attention out MK): the traced task helpers (the top-10, the MXFP8 latent, the
expert lookup, the W13 / W2 epilogues, the finalize), the scratch, SGLang's CuteDSL expert
tensors as kernel views, and the check's references (PyTorch, FlashInfer's CuteDSL W4A8
experts). The routed roots' headers and their K loops are written in each kernel (a helper
runs on proxies: it can hold no device loop).
"""

from __future__ import annotations

import functools
import inspect
import operator
import os

from pretuned_kernels.megakernels.deepseek_v3_moe_nvfp4._common import popcount
from pretuned_kernels.megakernels.gpt_oss_moe._standalone import _swizzle_scales
from pretuned_kernels.megakernels.mistral5_flash_tp4 import _setup
import torch

import helion.language as hl

CHUNKS = int(os.environ.get("M5F_ROUTED_CHUNKS", "4"))  # the head GEMMs' K chunks
EXPERTS = 512
TOPK = 10
WORDS = EXPERTS // 32  # int32 words of a token's pick map
EXPERT_I = 1792  # the experts' intermediate a rank (7168 / 4)
COLS = 512  # the latent / finalize columns a task
# The latent's MXFP8 in copies, W13 slot j reading copy j % XQ_COPIES: every W13 task reads
# the whole latent, and one copy's L2 lines under every SM's loads cost B=8 -4..-8 us
XQ_COPIES = int(os.environ.get("M5F_XQ_COPIES", "4"))


def rows(tokens: int) -> int:
    """The MMA token rows (every dot's N and every token-indexed tile): T rounded up to a
    power of two, at least 16 (tcgen05 head dots, so that every dot takes one TMA ring; two
    step-major scale rows of 16 bytes). The routed input's rows past T may hold anything (a
    view running into the next buffer): their head rows are computed and dropped."""
    return max(16, 1 << (tokens - 1).bit_length())


def slots(tokens: int) -> int:
    """The expert GEMMs' distinct-expert slots: every pick, at most every expert."""
    return min(tokens * TOPK, EXPERTS)


def _expert_of(words, counts, before, j):
    """The j-th set bit (ascending) of a 16-word bitmap (word w's bit b: expert 32 w + b),
    given each word's popcount and exclusive prefix count."""
    hit = (before <= j) & (before + counts > j)
    word = hl.reduce(operator.or_, torch.where(hit, words, 0), dim=0)
    word_index = torch.sum(torch.where(hit, hl.arange(16), 0))
    rank = j - torch.sum(torch.where(hit, before, 0))
    bits = hl.arange(32).to(torch.int32)
    upto = popcount(word & ((2 << bits) - 1))
    return word_index * 32 + torch.sum((upto <= rank).to(torch.int32))


def _topk_task(t, part, bias, ids, wts, picks, chunks, scale):
    """One token's top-10 (a traced helper: its Python loops unroll at trace time): the keys
    as order-preserving int32 bits packed over the inverted expert id (ties to the lower
    id), one top-16 selection of the packed values; the chosen logits gathered; the picks
    as a 16-word bitmap."""
    e = hl.arange(EXPERTS)
    lg = hl.load(part, [0, t, e])
    for c in range(1, chunks):
        lg = lg + hl.load(part, [c, t, e])
    keys = lg + hl.load(bias, [e])
    keys = torch.where(keys != keys, float("inf"), keys)
    bits = keys.view(torch.int32)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    packed = (ordered.to(torch.int64) << 32) | (EXPERTS - 1 - e).to(torch.int64)
    top = torch.topk(packed, 16).values
    k = hl.arange(16)
    chosen = (EXPERTS - 1 - (top & 0xFFFFFFFF)).to(torch.int32)
    kin = k < TOPK
    v = torch.gather(lg, 0, chosen.to(torch.int64))
    sw = torch.where(kin, torch.sigmoid(v), 0.0)
    w = sw * (scale / (torch.sum(sw) + 1e-20))
    hl.store(ids, [t, k], chosen, extra_mask=kin)
    hl.store(wts, [t, k], w, extra_mask=kin)
    words = hl.arange(WORDS)
    union = torch.sum(
        torch.where(
            ((chosen >> 5)[None, :] == words[:, None]) & kin[None, :],
            1 << (chosen & 31)[None, :],
            0,
        ),
        dim=1,
    )
    hl.store(picks, [t, words], union.to(torch.int32))


def _mxfp8(v):
    """[R, G, 32] FP32 -> E4M3 [R, G, 32] and E8M0 bytes [R, G]: the power of two at or
    above amax / 448 (all-zero: byte 0), values RN, saturated (mxfp8_quantize's and
    CuteDSL's GEMM1 epilogue's code)."""
    raw = torch.amax(torch.abs(v), dim=-1) * (1.0 / 448.0)
    exp_bits = (raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    s = exp_bits.view(torch.float32)
    inv = torch.where(s == 0.0, 0.0, 1.0 / s)
    q = torch.clamp(v * inv[:, :, None], -448.0, 448.0).to(torch.float8_e4m3fn)
    return q, (exp_bits >> 23).to(torch.uint8)


def _latent_task(lt_t, lt_c, part_f, x_flat, x_s_flat, chunks, m_rows):
    """A latent task (token ``lt_t``, 512 columns ``lt_c``; a traced helper): fc1_latent's
    partials in chunk order, BF16 (the GEMM's output); MXFP8 per 32 into every copy, its bytes
    step-major."""
    lt_cols = lt_c.begin * 512 + hl.arange(512)
    lt_v = hl.load(part_f, [0, lt_t.begin, lt_cols])
    for lt_p in range(1, chunks):
        lt_v = lt_v + hl.load(part_f, [lt_p, lt_t.begin, lt_cols])
    lt_h = lt_v.to(torch.bfloat16).to(torch.float32)
    lt_q, lt_e = _mxfp8(lt_h.reshape(1, 16, 32))
    lt_step = lt_c.begin * 2 + hl.arange(2)
    for lt_r in range(x_flat.size(0)):
        hl.store(x_flat, [lt_r, lt_t.begin, lt_cols], lt_q.reshape(512))
        hl.store(
            x_s_flat,
            [
                lt_r,
                (lt_step[:, None] * m_rows + lt_t.begin) * 8 + hl.arange(8)[None, :],
            ],
            lt_e.reshape(2, 8),
        )


def _pick_map(picks):
    """The window's picks (every token's bitmap OR-ed: 16 words), each word's popcount and
    exclusive prefix, and the distinct experts' count (a traced helper)."""
    words = hl.reduce(operator.or_, hl.load(picks, [slice(None), slice(None)]), dim=0)
    counts = popcount(words)
    before = hl.cumsum(counts, dim=0) - counts
    return words, counts, before, torch.sum(counts)


def _w13_epilogue(acc, clamp, z_flat, z_s_flat, j, pair, half, slot_n, m_rows):
    """A W13 tile's epilogue (a traced helper): relu(clamp tanh(acc / clamp))^2 of the FP32
    accumulator [128, M], MXFP8 per 32 intermediates for every token row, the values at slot
    ``j``'s columns, the bytes at the pair's W2 K step (groups ``half * 4 ..``)."""
    tile = pair * 2 + half
    c = clamp * torch.tanh(acc * (1.0 / clamp))
    r = torch.clamp(c, min=0.0)
    a = (r * r).T  # [M, 128]: the tile's intermediates, every token row
    q, ex = _mxfp8(a.reshape(m_rows, 4, 32))
    hl.store(
        z_flat,
        [j, slice(None), tile * 128 + hl.arange(128)],
        q.reshape(m_rows, 128)[None, :, :],
    )
    grp = half * 4 + hl.arange(4)
    hl.store(
        z_s_flat,
        [
            ((pair * slot_n + j) * m_rows + hl.arange(m_rows)[:, None]) * 8
            + grp[None, :]
        ],
        ex,
    )


def _w2_epilogue(acc, g2, route, used, tile):
    """A W2 tile's rows (BF16) at the picking tokens' route rows (a traced helper)."""
    hl.store(
        g2,
        [route[:, None], (tile * 128 + hl.arange(128))[None, :]],
        acc.T.to(torch.bfloat16),
        extra_mask=used[:, None],
    )


def _finalize_task(f2_t, f2_c, g2, wts, r_out):
    """A finalize task (token ``f2_t``, 512 columns; a traced helper): the token's 10 routes
    weighted in pick order (FP32), BF16."""
    f2_cols = f2_c.begin * 512 + hl.arange(512)
    f2_acc = hl.zeros([512], dtype=torch.float32)
    for f2_k in range(10):  # the picks, in order
        f2_row = f2_t.begin * 10 + f2_k
        f2_acc = f2_acc + hl.load(g2, [f2_row, f2_cols]).to(torch.float32) * hl.load(
            wts, [f2_t.begin, f2_k]
        )
    hl.store(r_out, [f2_t.begin, f2_cols], f2_acc.to(torch.bfloat16))


# The routed roots' dot operands through the TMA ring.
RING_LOADS = frozenset(
    ["xr_k", "w_g", "w_f", "w13", "w13_s", "x_q", "x_s", "w2", "w2_s", "z_q", "z_s"]
)


def head_tensors(xr, rw: dict, experts: dict, tokens: int, r_out=None) -> tuple:
    """The routed roots' kernel tensors: the routed input ``xr`` [rows(T), 5632] by K step, the
    head weights ``rw`` (``w_gate``, ``w_fc1``, ``bias``), the expert views (``weight_views``),
    the scratch (``SCRATCH``), ``r_out`` [T, 1536] (default: scratch)."""
    m, hidden = xr.shape
    assert m == rows(tokens), (m, tokens)
    rs = routed_scratch(xr.device, tokens)
    if r_out is None:
        r_out = rs.setdefault(
            "out",
            torch.zeros(tokens, _setup.LATENT, device=xr.device, dtype=torch.bfloat16),
        )
    w_gate, w_fc1 = rw["w_gate"], rw["w_fc1"]
    return (
        xr.view(m, hidden // 128, 128),
        w_gate.view(EXPERTS, hidden // 128, 128),
        w_fc1.view(w_fc1.size(0), hidden // 128, 128),
        rw["bias"],
        experts["w13"],
        experts["w13_s"],
        experts["w2"],
        experts["w2_s"],
        *(rs[n] for n in SCRATCH),
        r_out,
    )


def head_constants(scale, clamp=_setup.CLAMP) -> tuple:
    """The routed roots' constexprs: the routed scale, the activation clamp, the head GEMMs'
    rows a task."""
    return float(scale), float(clamp), int(os.environ.get("M5F_ROUTED_ROWS", "64"))


@functools.cache
def routed_scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """The kernel's scratch on ``device``, one set for every call of ``tokens`` rows (rows
    past T stay zero)."""
    f32, u8, e4m3, i32 = torch.float32, torch.uint8, torch.float8_e4m3fn, torch.int32
    L, inter, M, S = _setup.LATENT, EXPERT_I, rows(tokens), slots(tokens)

    def z(*size: int, dtype=f32):
        return torch.zeros(*size, device=device, dtype=dtype)

    return {
        "part_g": z(CHUNKS, M, EXPERTS),
        "part_f": z(CHUNKS, M, L),
        "ids": z(M, TOPK, dtype=i32),
        "wts": z(M, TOPK),
        "picks": z(M, WORDS, dtype=i32),
        "x_q": z(XQ_COPIES, M, L // 256, 256, dtype=e4m3),
        "x_s": z(XQ_COPIES, L // 256, M // 2, 16, dtype=u8),
        "z_q": z(S, M, inter // 256, 256, dtype=e4m3),
        "z_s": z(inter // 256, S, M // 2, 16, dtype=u8),
        "g2": z(M * TOPK, L, dtype=torch.bfloat16),
    }


SCRATCH = ("part_g", "part_f", "ids", "wts", "picks", "x_q", "x_s", "z_q", "z_s", "g2")

# ``head_tensors``' names, in its order.
TENSORS = (
    "xr_k",
    "w_g",
    "w_f",
    "bias",
    "w13",
    "w13_s",
    "w2",
    "w2_s",
    *SCRATCH,
    "r_out",
)


def tensor_args(names, xr, rw: dict, experts: dict, tokens: int, r_out=None) -> tuple:
    """The routed tensors ``names`` (``TENSORS``) of ``head_tensors``, in that order: a kernel
    holding some of the routed roots (the head in one launch, the experts in the next share
    the scratch, ``routed_scratch``)."""
    full = dict(zip(TENSORS, head_tensors(xr, rw, experts, tokens, r_out), strict=True))
    return tuple(full[n] for n in names)


def _mma_scale_view(
    scale: torch.Tensor, experts: int, rows_: int, cols: int
) -> torch.Tensor:
    """An MMA-layout scale tensor (FlashInfer's 6-D view (32, 4, m, 4, k, E) of the storage
    [E, m, k, 512]: per 128 rows and 128 columns one 128x4-swizzled block) as [E, m tiles,
    2 k, 256] bytes (a K step of 256: 4 rows), the same storage."""
    m_tiles, k_tiles = rows_ // 128, cols // 128
    base = scale.view(torch.uint8)
    return torch.as_strided(
        base,
        (experts, m_tiles, k_tiles * 2, 256),
        (m_tiles * k_tiles * 512, k_tiles * 512, 256, 1),
        base.storage_offset(),
    )


def weight_views(w13, w13_scale, w2, w2_scale) -> dict:
    """The kernel's expert views from SGLang's CuteDSL W4A8 tensors (read in place): W13
    [E, 1792, 768] / W2 [E, 1536, 896] uint8 and their MMA-layout scale bytes."""
    E, inter, LB = w13.shape
    L = LB * 2
    return {
        "w13": w13.view(torch.uint8).view(E, inter, L // 256, 128),
        "w13_s": _mma_scale_view(w13_scale, E, inter, L),
        "w2": w2.view(torch.uint8).view(E, L, inter // 256, 128),
        "w2_s": _mma_scale_view(w2_scale, E, L, inter),
    }


REQS = tuple(int(b) for b in os.environ.get("REQS", "1,2,4,8").split(","))
SCALE = 3.16


def _mma6(storage: torch.Tensor, n: int, k: int, experts: int) -> torch.Tensor:
    """FlashInfer's 6-D MMA scale view (32, 4, m, 4, k, E) of a [E, m, k, 512] byte storage."""
    m_t, k_t = n // 128, k // 128
    return torch.as_strided(
        storage,
        (32, 4, m_t, 4, k_t, experts),
        (16, 4, k_t * 512, 1, 512, m_t * k_t * 512),
    )


def mma_scales(row_major: torch.Tensor) -> torch.Tensor:
    """Row-major scale bytes [E, n, k / 32] in SGLang's CuteDSL layout (the 6-D MMA view of
    FlashInfer's ``convert_row_major_sf_to_mma_layout``): the 128x4 swizzle."""
    E, n, kb = row_major.shape
    return _mma6(_swizzle_scales(row_major).contiguous(), n, kb * 32, E)


def synthetic(seed: int, device, experts: int = EXPERTS) -> dict:
    """One layer's routed weights a rank (random MXFP4 codes, E8M0 scales near 2^-6 in
    SGLang's CuteDSL layout), plus the head's: ``w_gate`` / ``w_fc1`` BF16 (normal x 0.02),
    ``bias`` FP32 (normal x 0.1)."""
    g = torch.Generator(device=device).manual_seed(9000 + seed)
    H, L, inter = _setup.HIDDEN, _setup.LATENT, EXPERT_I
    w_gate = (torch.randn(EXPERTS, H, generator=g, device=device) * 0.02).to(
        torch.bfloat16
    )
    w_fc1 = (torch.randn(L, H, generator=g, device=device) * 0.02).to(torch.bfloat16)
    bias = torch.randn(EXPERTS, generator=g, device=device) * 0.1

    def mx(n, k, lo, hi):
        codes = torch.randint(
            0, 256, (experts, n, k // 2), dtype=torch.uint8, device=device, generator=g
        )
        s = torch.randint(
            lo, hi, (experts, n, k // 32), dtype=torch.uint8, device=device, generator=g
        )
        return codes, s, mma_scales(s)

    w13, s13, s13w = mx(inter, L, 119, 123)
    w2, s2, s2w = mx(L, inter, 117, 121)
    return {
        "w_gate": w_gate,
        "w_fc1": w_fc1,
        "bias": bias,
        "w13": w13,
        "w13_rm": s13,
        "w13_scale": s13w,
        "w2": w2,
        "w2_rm": s2,
        "w2_scale": s2w,
    }


_LUT = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def _dequant(codes, s):
    lut = torch.tensor(_LUT, device=codes.device)
    v = torch.stack((lut[(codes & 15).long()], lut[(codes >> 4).long()]), -1).flatten(
        -2
    )
    return v * torch.exp2(s.float() - 127.0).repeat_interleave(32, -1)


def _mxfp8_ref(v):
    """[R, K] FP32 -> the MXFP8 values dequantized (``_mxfp8``'s code), and the bytes."""
    R, K = v.shape
    b = v.view(R, K // 32, 32)
    raw = b.abs().amax(-1) * (1.0 / 448.0)
    bits = (raw.view(torch.int32) + 0x007FFFFF) & 0x7F800000
    s = bits.view(torch.float32)
    inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
    q = torch.clamp(b * inv[..., None], -448.0, 448.0).to(torch.float8_e4m3fn)
    return (
        (q.float() * s[..., None]).view(R, K),
        q.view(R, K),
        (bits >> 23).to(torch.uint8),
    )


def reference_head(x, w):
    """The head in PyTorch: ids, weights, the latent's MXFP8 (dequantized, values, bytes)."""
    logits = x.float() @ w["w_gate"].float().T
    ids = torch.topk(logits + w["bias"], TOPK, dim=1).indices
    sw = torch.sigmoid(torch.gather(logits, 1, ids))
    wts = sw / (sw.sum(1, keepdim=True) + 1e-20) * SCALE
    lat = (x.float() @ w["w_fc1"].float().T).to(torch.bfloat16)
    return ids.to(torch.int32), wts, *_mxfp8_ref(lat.float())


def reference_experts(xd, ids, wts, w, clamp=_setup.CLAMP):
    """The experts in PyTorch (FP32 GEMMs over the dequantized MX values) on a dequantized
    MXFP8 latent ``xd`` [T, 1536] and routes ``ids`` / ``wts`` [T, 10]."""
    out = torch.zeros(xd.size(0), _setup.LATENT, device=xd.device)
    ids = ids.long()
    for e in ids.unique().tolist():
        t, k = (ids == e).nonzero(as_tuple=True)
        h = xd[t] @ _dequant(w["w13"][e], w["w13_rm"][e]).T
        a = torch.square(torch.relu(clamp * torch.tanh(h / clamp)))
        ad, _, _ = _mxfp8_ref(a)
        y = (ad @ _dequant(w["w2"][e], w["w2_rm"][e]).T).to(torch.bfloat16)
        out[t] += y.float() * wts[t, k][:, None]
    return out.to(torch.bfloat16)


def flashinfer_experts(xq, xs, ids, wts, w, clamp=_setup.CLAMP):
    """FlashInfer's CuteDSL W4A8 experts (SGLang's flashinfer_cutedsl call: swap-AB on
    GB300, ClampedRelu2, the two-stage finalize) on the same MXFP8 latent; None when
    FlashInfer, or its swap-AB wrapper (a release before SGLang's pin), is not importable,
    or its JIT fails to build: the checks then compare with torch only."""
    try:
        from flashinfer import ActivationType
        from flashinfer import CuteDslMoEWrapper
    except ImportError:
        return None
    if "swap_ab" not in inspect.signature(CuteDslMoEWrapper).parameters:
        return None
    try:
        return _flashinfer_run(
            xq, xs, ids, wts, w, clamp, ActivationType, CuteDslMoEWrapper
        )
    except RuntimeError as e:  # (FlashInfer's JIT: a build or link failure)
        print(
            f"flashinfer_experts: FlashInfer failed ({str(e).splitlines()[0][:160]}): torch only"
        )
        return None


def _flashinfer_run(xq, xs, ids, wts, w, clamp, ActivationType, CuteDslMoEWrapper):
    E, inter, LB = w["w13"].shape
    L = LB * 2
    key = (E, inter, L)
    cache = flashinfer_experts.__dict__.setdefault("cache", {})
    if key not in cache:
        limit = torch.tensor([clamp], dtype=torch.float32, device=xq.device)
        cache[key] = (
            CuteDslMoEWrapper(
                num_experts=E,
                top_k=TOPK,
                hidden_size=L,
                intermediate_size=inter,
                use_cuda_graph=False,
                output_dtype=torch.bfloat16,
                device=str(xq.device),
                use_fused_finalize=False,
                activation_type=ActivationType.ClampedRelu2.value,
                quant_mode="w4a8",
                clamped_relu2_limit=limit,
                swap_ab=torch.cuda.get_device_capability() in ((10, 0), (10, 3)),
            ),
            limit,
        )
    wrapper = cache[key][0]

    ones = torch.ones(E, dtype=torch.float32, device=xq.device)
    return wrapper.run(
        x=xq,
        x_sf=xs,
        token_selected_experts=ids,
        token_final_scales=wts,
        w1_weight=w["w13"],
        w1_weight_sf=w["w13_scale"],
        w1_alpha=ones,
        fc2_input_scale=None,
        w2_weight=w["w2"],
        w2_weight_sf=w["w2_scale"],
        w2_alpha=ones,
    )
