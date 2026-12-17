# ruff: noqa: ANN001, ANN201, ANN202
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1, one GB300) PLE boundary as one Gluon megakernel:
layer 0's FFN write into the 4 residual streams, layer 1's n-gram embedding
(``Qwen4ExpPLELayer``, the target-verify path) joining them, and layer 1's
attention read, for a verify window of T = 4 R rows (R requests of 4 draft
rows). It replaces SGLang's FFN combine, the PLE body (the weight-scale
multiply, key / value projections, 3 grouped norms, the gate reduce, the verify
conv's prepare / depthwise conv / finish, the residual add) and the next
``GatedResidual.mix``: 16 launches.

The model, per row (R_b the streams before the write; SGLang's bf16 rounding
points kept where they are cheap):

- write: R'_b = bf16(R_b + s_b * out), s_b from the previous read's gate logits;
- embedding: e = emb * weight_scale (the gathered table rows, FP8 -> BF16);
- key = e Wk^T [10240], value = e Wv^T [2560] (BF16);
- gate_b = <norm_k(key_b), norm_q(R'_b)> / sqrt(2560) (Gemma norms per branch of
  2560), act_b = sigmoid(sign(gate_b) sqrt(max(|gate_b|, 1e-6)));
- gv_b = bf16(act_b * value), gvn = norm_c(gv) (per branch);
- conv (per channel ch of the 10240 = the stream columns; depthwise, kernel 4,
  dilation 3, over the request's 9-token state and its 4 rows):
  c_s = sum_j w_j win[s + 3 j], win = [state (9) | gvn rows (4)];
  o = valid ? bf16(silu(bf16(c)) + gv) : 0; R'' = bf16(R' + o);
- the step windows win[s + 1 .. s + 9] (zero for invalid rows) -> the
  intermediate conv cache (the state commit after verification picks one);
- read: the HC read of R'' (``_hc``).

The gate's reduction is factored through the key tiles: each key task's
partials of sum key^2, sum R'^2 and sum key (1 + wk) R' (1 + wq) over its 64
columns; gate_b = rstd_k rstd_q sum / sqrt(2560) (FP32, then SGLang's BF16
steps). norm_c's statistic is act_b^2 mean(value^2) (the value tasks' partials).

Roots, in launch order (one persistent CTA per SM, TMA ring):
  1. key: 160 tasks of 64 rows of Wk over the full K (2560), R' of their columns
     recomputed from the inputs, the gate partials;
  2. value: 40 tasks of 64 rows of Wv -> value (BF16) and its sum-of-squares
     partials;
  3. conv: 80 chunks of 128 channels x request tiles (2 requests up to 8 rows,
     else 1): the 4 rows' gates from the partials (one lane reduction per
     quantity), gv, gvn, the conv, R'' (stored: the next layer's streams), the
     step windows, and the read's prep (y, R'''s sum of squares per conv chunk);
     each output in one store statement (a request's 4 rows, the 4 step windows
     stacked): stores of one tensor from separate statements take a CTA barrier
     each; the earlier roots' outputs all loaded before the first reduction;
  4-6. the read: down, finalize, up (``_hc``, sums of squares split 80).

Module (cold weights, 8 copies, GB300): T=4 26.5 us, T=8 28.7, T=16 37.1, T=32
50.6 (SGLang's 16 launches in situ: ~49 us at 4 rows, ~59 at 16).

``main()`` checks the kernel against a torch reference of SGLang's chain on
synthetic weights and times it with cold weights::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/ple_tp1.py [--check]
"""

from __future__ import annotations

import functools
import itertools
import os
import sys

from pretuned_kernels.megakernels._ring_config import compiled
from pretuned_kernels.megakernels._ring_config import ring_config_fields
from pretuned_kernels.megakernels.qwen3_8_tp1 import _hc
from pretuned_kernels.megakernels.qwen3_8_tp1 import hc_tp1
import torch

import helion
import helion.language as hl

HIDDEN = 2560
STREAMS = 4 * HIDDEN  # 10240: the conv channels = the stream columns
EMB = 2560  # ple_embed_dim (16 lookup heads x 160)
WIDTH = 4  # draft rows per request
STATE = 9  # the conv's state tokens: (kernel 4 - 1) x dilation 3
KEY_TILES = STREAMS // 64  # 160: the gate partials' split (40 per branch)
VALUE_TILES = HIDDEN // 64  # 40
LANES = 64  # a partial split's lanes where a root reduces it (40.. masked)
EPS = 1e-6
CONV_CH = int(os.environ.get("Q38_PLE_CONV_CH", "128"))  # channels per conv task
CONV_CHUNKS = (
    STREAMS // CONV_CH
)  # 80: also the split of R'''s sum of squares (``sq_conv``)
_BOUND_NO_INTER = (
    os.environ.get("Q38_PLE_BOUND_NO_INTER") == "1"
)  # bounding experiments only (wrong results)


def _bf(x):
    return x.to(torch.bfloat16).to(torch.float32)


def branch_of(g, b):
    """[n] column ``b`` (an index) of ``g`` [n, 4]."""
    return torch.sum(torch.where(hl.arange(4)[None, :] == b, g, 0.0), dim=1)


def key_partials(kn, kt, acc, escale, r, out, qlog, nk, nq, gpart):
    """A key task's epilogue (64 key columns ``kn`` of branch kn // 2560, tokens
    ``kt``; ``acc`` [64, kt] = Wk e_raw): key = bf16(acc * weight_scale), R' of the
    columns (the write, recomputed: the conv root's bits), and the partials
    [kt, 3] of sum key^2, sum R'^2, sum key (1 + wk) R' (1 + wq) -> ``gpart``."""
    key = _bf(acc.T * hl.load(escale, [0]).to(torch.float32))
    b = kn.begin // HIDDEN
    g = branch_of(_hc.gates(kt, qlog), b)
    o = hl.load(out, [kt.index[:, None], (kn.index - b * HIDDEN)[None, :]]).to(
        torch.float32
    )
    rp = _bf(r[kt, kn].to(torch.float32) + g[:, None] * o)
    wk1 = 1.0 + nk[kn].to(torch.float32)
    wq1 = 1.0 + nq[kn].to(torch.float32)
    # gpart flat: [T, 3 x 160]
    gpart[kt, kn.id] = torch.sum(key * key, dim=1)
    gpart[kt, kn.id + 160] = torch.sum(rp * rp, dim=1)
    gpart[kt, kn.id + 320] = torch.sum(key * wk1[None, :] * rp * wq1[None, :], dim=1)


def conv_task(
    cc,
    cr,
    requests,
    r,
    out,
    qlog,
    nc,
    conv_w,
    conv_state,
    slots,
    valid,
    inter,
    inter_rows,
    w1_f,
    gpart,
    vpart,
    value_s,
    y_f,
    sq_conv,
    r_new_f,
):
    """Root body for the tile (chunk ``cc`` of CONV_CH channels, requests ``cr``):
    the gates of the chunk's branch, gv / gvn of its rows, the conv over each
    request's state and rows, R'' (stored), the step windows (``inter``) and the
    read's prep (y, the chunk's sum of squares). One store statement per output
    (a request's 4 rows stacked): the stores of one tensor from separate
    statements would each take a CTA barrier."""
    per_branch = CONV_CHUNKS // 4
    c_b = cc.begin // per_branch
    c_lane = hl.arange(CONV_CH)
    c_ch = cc.begin * CONV_CH + c_lane  # channels = stream columns
    c_vc = (cc.begin % per_branch) * CONV_CH + c_lane  # value / block-output columns
    c_req = cr.index
    c_live = c_req < requests
    c_m2 = c_live[:, None]
    c_slot = hl.load(slots, [c_req], extra_mask=c_live)
    c_irow = hl.load(inter_rows, [c_req], extra_mask=c_live)
    c_wc1 = 1.0 + hl.load(nc, [c_ch]).to(torch.float32)
    c_w11 = 1.0 + hl.load(w1_f, [c_ch]).to(torch.float32)
    st = [
        hl.load(
            conv_state, [c_slot[:, None], (c_ch * 9 + i)[None, :]], extra_mask=c_m2
        ).to(torch.float32)
        for i in range(9)
    ]
    cw = [hl.load(conv_w, [c_ch * 4 + j]).to(torch.float32)[None, :] for j in range(4)]
    s4 = hl.arange(4)[None, :]
    rows = [c_req * 4 + s for s in range(WIDTH)]
    ro = [
        hl.load(r, [rows[s][:, None], c_ch[None, :]], extra_mask=c_m2).to(torch.float32)
        for s in range(WIDTH)
    ]
    oo = [
        hl.load(out, [rows[s][:, None], c_vc[None, :]], extra_mask=c_m2).to(
            torch.float32
        )
        for s in range(WIDTH)
    ]
    vld = [
        (hl.load(valid, [rows[s]], extra_mask=c_live) != 0)[:, None]
        for s in range(WIDTH)
    ]
    vld4 = (
        hl.load(valid, [c_req[:, None] * 4 + s4], extra_mask=c_live[:, None]) != 0
    )  # [cr, 4]
    # the earlier roots' outputs: every load issued before the first reduction (a reduction's CTA barrier would
    # hold each later load, and its memory round trip, behind it)
    graw = gate_loads(c_req[:, None] * 4 + s4, c_live, c_b, gpart, vpart, qlog)
    vv = [
        hl.load(value_s, [rows[s][:, None], c_vc[None, :]], extra_mask=c_m2).to(
            torch.float32
        )
        for s in range(WIDTH)
    ]
    act4, rc4, sg4 = gate_math(*graw)
    gv = []
    gvn = []
    rp = []
    for s in range(WIDTH):
        g_s = _bf(col(act4, s)[:, None] * vv[s])
        gv.append(g_s)
        gvn.append(_bf(g_s * col(rc4, s)[:, None] * c_wc1[None, :]))
        rp.append(_bf(ro[s] + col(sg4, s)[:, None] * oo[s]))
    rpp4 = hl.zeros([cr, 4, CONV_CH], dtype=torch.float32)
    for s in range(WIDTH):
        third = gvn[0] if s == 3 else st[s + 6]
        conv = _bf(cw[0] * st[s] + cw[1] * st[s + 3] + cw[2] * third + cw[3] * gvn[s])
        silu = _bf(conv * torch.sigmoid(conv))
        rpp = _bf(rp[s] + torch.where(vld[s], _bf(silu + gv[s]), 0.0))
        rpp4 = torch.where((s4 == s)[:, :, None], rpp[:, None, :], rpp4)
    rows4 = c_req[:, None] * 4 + s4  # [cr, 4]
    m3 = c_live[:, None, None]
    hl.store(
        r_new_f,
        [rows4[:, :, None], c_ch[None, None, :]],
        rpp4.to(torch.bfloat16),
        extra_mask=m3,
    )
    hl.store(
        y_f,
        [rows4[:, :, None], c_ch[None, None, :]],
        (rpp4 * c_w11[None, None, :]).to(torch.bfloat16),
        extra_mask=m3,
    )
    hl.store(
        sq_conv,
        [rows4, cc.begin + s4 * 0],
        torch.sum(rpp4 * rpp4, dim=2),
        extra_mask=c_live[:, None],
    )
    # the step windows win[s + 1 .. s + 9] of [state (9) | gvn rows (4)], zero for invalid rows, the 4 steps in one
    # store statement (one per step would each take a CTA barrier and a bulk-store drain), built from the state taps
    # and gvn in registers (window loads of the state would be hoisted ahead of the task's wait and held live across
    # it; recomputing the gvn part from loads in the store's layout measured slower). Their cost at T >= 16 is the
    # taps' broadcasts into the store's layout (taps spread over lanes by channel, the store by tap: a layout
    # conversion each), not the stores' bytes: bound with contiguous flat stores of the same bytes T=16 +1.4 us,
    # T=32 +2.2 vs these +4.9 / +9.7.
    if not _BOUND_NO_INTER:
        ss = hl.arange(4)[None, :, None, None]
        jj = hl.arange(16)[None, None, None, :]
        pos = ss + jj + 1  # the window position of (step, tap)
        taps = [*st, *gvn]  # the 13 window positions
        win = hl.zeros([cr, 4, CONV_CH, 16], dtype=torch.float32)
        for k in range(1, 13):
            win = torch.where(pos == k, taps[k][:, None, :, None], win)
        hl.store(
            inter,
            [
                c_irow[:, None, None, None],
                ss * 92160 + c_ch[None, None, :, None] * 9 + jj,
            ],
            torch.where(vld4[:, :, None, None], win, 0.0).to(inter.dtype),
            extra_mask=c_live[:, None, None, None] & (jj < 9),
        )


def gate_loads(rows4, live, b, gpart, vpart, qlog_f):
    """The gate inputs of branch ``b`` for the rows ``rows4`` [rb, 4] (a request
    tile's 4 rows), raw: the key tasks' partials [rb, 4, 64] of sum key^2, sum R'^2
    and the dot (``gpart`` flat [T, 480]), the value tasks' [rb, 4, 64] (``vpart``)
    and the write's gate logit partials [rb, 4, 128] (``qlog_f`` flat [T, 320])."""
    lane = hl.arange(64)
    m = live[:, None, None] & (lane < 40)[None, None, :]
    rr = rows4[:, :, None]
    kl = (b * 40 + lane)[None, None, :]
    ql = hl.arange(_hc.UP_LANES)
    return (
        hl.load(gpart, [rr, kl], extra_mask=m),
        hl.load(gpart, [rr, kl + 160], extra_mask=m),
        hl.load(gpart, [rr, kl + 320], extra_mask=m),
        hl.load(vpart, [rr, lane[None, None, :]], extra_mask=m),
        hl.load(
            qlog_f,
            [rr, (b * _hc.UP_TASKS + ql)[None, None, :]],
            extra_mask=live[:, None, None] & (ql < _hc.UP_TASKS)[None, None, :],
        ),
    )


def gate_math(gk, gr, gd, gv, gq):
    """([rb, 4] act_b, [rb, 4] norm_c's rsqrt, [rb, 4] the write gate s_b) from
    ``gate_loads``: one lane reduction per quantity for all 4 rows."""
    ksq = torch.sum(gk, dim=2)
    rsq = torch.sum(gr, dim=2)
    dot = torch.sum(gd, dim=2)
    vsq = torch.sum(gv, dim=2)
    gate = _bf(dot * torch.rsqrt(ksq / HIDDEN + EPS) * torch.rsqrt(rsq / HIDDEN + EPS))
    gate = _bf(gate * (HIDDEN**-0.5))
    root = _bf(torch.sqrt(_bf(torch.clamp(torch.abs(gate), min=1.0e-6))))
    sign = torch.where(gate > 0.0, 1.0, torch.where(gate < 0.0, -1.0, 0.0))
    act = _bf(torch.sigmoid(_bf(root * sign)))
    rc = torch.rsqrt(act * act * (vsq / HIDDEN) + EPS)
    sg = 2.0 * torch.sigmoid(torch.sum(gq, dim=2) * 0.25)
    return act, rc, sg


def col(x4, s):
    """[rb] column ``s`` (an int) of ``x4`` [rb, 4]."""
    return torch.sum(torch.where(hl.arange(4)[None, :] == s, x4, 0.0), dim=1)


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    triton_do_not_specialize=False,
    ignore_warnings=[helion.exc.TensorOperationInWrapper, helion.exc.FastMathUnused],
)
def q38_ple(
    r,  # [T, 10240] bf16: the streams before layer 0's FFN write
    out,  # [T, 2560] bf16: layer 0's FFN output
    qlog,  # [T, 4, 80] fp32: the write's gate logit partials (layer 0's FFN read)
    emb,  # [T, 2560] bf16: the gathered n-gram rows (before weight_scale)
    escale,  # [1] bf16: the table's weight_scale
    wk,  # [10240, 2560] bf16: key_proj
    wv,  # [2560, 2560] bf16: value_proj
    nk,  # [10240] bf16: norm_key.weight (Gemma: 1 + w)
    nq,  # [10240] bf16: norm_query.weight
    nc,  # [10240] bf16: norm_conv.weight
    conv_w,  # [10240, 4] bf16: conv1d.weight
    conv_state,  # [S, 10240, 9]: the conv state cache (read)
    slots,  # [R] int64: the requests' state slots
    valid,  # [T] uint8: valid rows
    inter,  # [S2, 4, 10240, 9]: the intermediate conv cache (written)
    inter_rows,  # [R] int64: the requests' rows of ``inter``
    w1,  # [4, 2560] bf16: layer 1's attention hc_norm.weight
    w1_f,  # [10240] bf16: the same, flat
    wd_c,  # [320, 20, 512] bf16
    wu_p,  # [4, 2560, 320] bf16
    inj,  # [4, 4, 2560] bf16
    gpart,  # [T, 3, 160] fp32 scratch: the gate partials
    vpart,  # [T, 40] fp32 scratch: value sum-of-squares partials
    value_s,  # [T, 2560] bf16 scratch: value
    sq_conv,  # [T, 80] fp32 scratch: R'''s sum-of-squares partials per conv chunk
    y_c,  # [T, 20, 512] bf16 scratch
    d_part,  # [T, 320, 20] fp32 scratch
    sq_part,  # [T, 20] fp32 scratch
    tvec,  # [T, 320] bf16 scratch
    r_new_c,  # [T, 20, 512] bf16 out: R'' (layer 1's streams)
    x,  # [T, 2560] bf16 out: layer 1's attention input
    qlog_out,  # [T, 4, 80] fp32 out: layer 1's attention write's gate logit partials
) -> None:
    tokens = r.size(0)
    requests = slots.size(0)
    assert tokens == requests * 4
    # the weight-streaming roots' token tile: 8 rows (MMA N) up to 8, else the window padded to 16 or 32 rows (each
    # weight once; the ring's boxes past T rows read as zeros)
    tokb = 8 if tokens <= 8 else (16 if tokens <= 16 else 32)
    # the conv tasks' requests: 2 up to 2 requests (8 rows), else 1 (module: T=16 37.8 vs 45.4 us, T=32 52.8 vs 61.0;
    # T=8 28.4 vs 33.1)
    req_tile = 2 if requests == 2 else 1
    gpart_f = gpart.view(tokens, 480)
    qlog_f = qlog.view(tokens, 320)
    conv_state_f = conv_state.view(conv_state.size(0), 92160)
    inter_f = inter.view(inter.size(0), 368640)
    conv_w_f = conv_w.view(40960)
    y_f = y_c.view(tokens, 10240)
    r_new_f = r_new_c.view(tokens, 10240)
    hl.pdl_wait()
    hl.prefetch_code()

    # 1. key tiles + the gate partials
    for kn, kt in hl.tile([10240, tokens], block_size=[64, tokb]):
        k_acc = hl.zeros([kn, kt], dtype=torch.float32)
        for kk in hl.tile(2560, block_size=128):
            k_acc = hl.dot(
                hl.load(wk, [kn, kk], eviction_policy="evict_first"),
                emb[kt, kk].T,
                acc=k_acc,
            )
        key_partials(kn, kt, k_acc, escale, r, out, qlog, nk, nq, gpart_f)

    # 2. value tiles
    for vn, vt in hl.tile([2560, tokens], block_size=[64, tokb]):
        v_acc = hl.zeros([vn, vt], dtype=torch.float32)
        for vk in hl.tile(2560, block_size=128):
            v_acc = hl.dot(
                hl.load(wv, [vn, vk], eviction_policy="evict_first"),
                emb[vt, vk].T,
                acc=v_acc,
            )
        v_val = (v_acc.T * hl.load(escale, [0]).to(torch.float32)).to(torch.bfloat16)
        value_s[vt, vn] = v_val
        v_f = v_val.to(torch.float32)
        vpart[vt, vn.id] = torch.sum(v_f * v_f, dim=1)

    # 3. the conv per (chunk of 512 channels, request tile) + the read's prep
    for cc, cr in hl.tile([CONV_CHUNKS, requests], block_size=[1, req_tile]):
        conv_task(
            cc,
            cr,
            requests,
            r,
            out,
            qlog_f,
            nc,
            conv_w_f,
            conv_state_f,
            slots,
            valid,
            inter_f,
            inter_rows,
            w1_f,
            gpart_f,
            vpart,
            value_s,
            y_f,
            sq_conv,
            r_new_f,
        )

    # 4-6. layer 1's attention read
    for nt, kc, tt in hl.tile([320, 20, tokens], block_size=[64, 1, tokb]):
        acc = hl.zeros([nt, tt], dtype=torch.float32)
        for kk2 in hl.tile(512, block_size=128):
            acc = hl.dot(
                hl.load(wd_c, [nt, kc.begin, kk2], eviction_policy="evict_first"),
                y_c[tt, kc.begin, kk2].T,
                acc=acc,
            )
        d_part[tt, nt, kc.begin] = acc.T

    for ft, ft_t in hl.tile([320, tokens], block_size=[32, 8]):
        _hc.finalize(ft, ft_t, d_part, sq_conv, tvec, CONV_CHUNKS)

    hl.pdl_launch_dependents()
    for uc, ut in hl.tile([2560, tokens], block_size=[32, tokb]):
        xn = _hc.up_inputs_written(uc, ut, r_new_c, w1, sq_conv, CONV_CHUNKS)
        qlog_out[ut, :, uc.id] = _hc.up_logits(xn, uc, inj)
        u_acc = hl.zeros([128, ut], dtype=torch.float32)
        for uk in hl.tile(320, block_size=64):
            u_acc = hl.dot(
                hl.load(
                    wu_p, [slice(None), uc, uk], eviction_policy="evict_first"
                ).reshape(128, 64),
                tvec[ut, uk].T,
                acc=u_acc,
            )
        x[ut, uc] = _hc.up_mix(u_acc, xn)


# The dot operands streamed through the TMA ring; every other access is a pointer.
RING_LOADS = frozenset(
    os.environ.get("Q38_PLE_RING", "wk,wv,emb,wd_c,y_c,wu_p,tvec").split(",")
)


def mk_config(bound) -> helion.Config:
    """The dot operands through the TMA ring, every other access by pointer; one
    persistent CTA per SM claiming tasks root by root; the ring roots and their
    loops warp-specialized."""
    fields = ring_config_fields(bound, RING_LOADS, warp_specialize="root_loops")
    return helion.Config(
        indexing=fields["indexing"],
        pid_type="persistent_blocked",
        num_sm_multiplier=1,
        num_stages=int(os.environ.get("Q38_PLE_STAGES", "6")),
        num_warps=4,
        cross_loop_pipeline="dynamic",
        range_warp_specializes=fields["range_warp_specializes"],
    )


def scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """``_scratch`` of the device with its index."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _scratch(device, tokens)


@functools.cache
def _scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    f32 = torch.float32
    return {
        "gpart": torch.zeros(tokens, 3, KEY_TILES, device=device, dtype=f32),
        "vpart": torch.zeros(tokens, VALUE_TILES, device=device, dtype=f32),
        "value_s": torch.zeros(tokens, HIDDEN, device=device, dtype=torch.bfloat16),
        "sq_conv": torch.zeros(tokens, CONV_CHUNKS, device=device, dtype=f32),
    }


SCRATCH_ORDER = ("gpart", "vpart", "value_s", "sq_conv")


@functools.cache
def _arange(device: torch.device, n: int) -> torch.Tensor:
    return torch.arange(n, device=device, dtype=torch.int64)


def request_rows(device, n: int) -> torch.Tensor:
    """The intermediate cache's rows when SGLang passes none (batch row order)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _arange(device, n)


def prepared(w: dict) -> dict:
    """The PLE layer's operands (``w``: ``wk`` [10240, 2560], ``wv`` [2560, 2560],
    ``nk`` / ``nq`` / ``nc`` [10240], ``conv`` [10240, 1, 4], ``escale`` [1], BF16 as
    SGLang holds them) as views (no copy)."""
    return {
        "wk": w["wk"],
        "wv": w["wv"],
        "nk": w["nk"],
        "nq": w["nq"],
        "nc": w["nc"],
        "conv_w": w["conv"].view(STREAMS, 4),
        "escale": w["escale"].view(1),
    }


def kernel_args(
    r, out, qlog, emb, pp, conv_state, slots, valid, inter, inter_rows, pw, outs
) -> tuple:
    """``q38_ple``'s arguments: streams ``r`` [T, 10240], layer 0's FFN output ``out``
    [T, 2560] and gate logit partials ``qlog``, the gathered rows ``emb`` [T, 2560],
    the PLE's prepared weights ``pp`` (``prepared``), the conv state cache [S, 10240,
    9], ``slots`` [R] int64, ``valid`` [T] bool, the intermediate cache [S2, 4, 10240,
    9] and its rows [R] int64, layer 1's read weights ``pw`` (``_hc.prepared``),
    ``outs`` = (r_new, x, qlog_out) (``hc_tp1.new_outputs``)."""
    tokens = r.size(0)
    sc = scratch(r.device, tokens)
    hs = _hc.scratch(r.device, tokens)
    chunks = (tokens, _hc.CHUNKS, _hc.CHUNK_K)
    return (
        r,
        out,
        qlog,
        emb,
        pp["escale"],
        pp["wk"],
        pp["wv"],
        pp["nk"],
        pp["nq"],
        pp["nc"],
        pp["conv_w"],
        conv_state,
        slots,
        valid.view(torch.uint8),
        inter,
        inter_rows,
        pw["w1"],
        pw["w1"].view(-1),
        pw["wd"],
        pw["wu"],
        pw["inj"],
        *(sc[n] for n in SCRATCH_ORDER),
        *(hs[n] for n in _hc.SCRATCH_ORDER),
        outs[0].view(chunks),
        outs[1],
        outs[2],
    )


def compile_kernel(args: tuple):
    """``q38_ple`` compiled for ``args`` (once per binding)."""
    return compiled(q38_ple, mk_config, args)


# ---------------------------------------------------------------- check and timing


def _gnorm(x, w):
    """SGLang's grouped Gemma RMSNorm (groups of 2560, FP32 math, BF16 out) of BF16
    ``x`` [T, 10240] with weight ``w`` [10240]."""
    xf = x.float().view(x.size(0), 4, HIDDEN)
    y = (
        xf
        * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
        * (1.0 + w.float().view(4, HIDDEN))
    )
    return y.view_as(x).to(torch.bfloat16)


def reference(r, out, gate, emb, w, conv_state, slots, valid, inter_rows, hw):
    """Torch reference of SGLang's chain (BF16 tensors between ops, its gate and
    finish kernels' rounding): (R'' [T, 10240], x [T, 2560], next gates [T, 4],
    the step windows [R, 4, 10240, 9] (rows ``inter_rows``)). ``gate`` [T, 4]: the
    write's gates; ``w`` raw PLE weights; ``hw`` raw read weights."""
    bf = torch.bfloat16
    T = r.size(0)
    R = T // 4
    rp = (
        (
            r.float().view(T, 4, HIDDEN)
            + gate.float()[:, :, None] * out.float()[:, None, :]
        )
        .to(bf)
        .view(T, -1)
    )
    e = (emb.float() * w["escale"].float()).to(bf)
    key = (e.float() @ w["wk"].float().t()).to(bf)
    value = (e.float() @ w["wv"].float().t()).to(bf)
    kn = _gnorm(key, w["nk"]).float().view(T, 4, HIDDEN)
    qn = _gnorm(rp, w["nq"]).float().view(T, 4, HIDDEN)
    prod = (kn * qn).to(bf).float()
    g = prod.sum(-1).to(bf).float()
    g = (g * HIDDEN**-0.5).to(bf).float()
    root = torch.sqrt(g.abs().clamp_min(1e-6).to(bf).float()).to(bf).float()
    act = torch.sigmoid((root * torch.sign(g)).to(bf).float()).to(bf).float()  # [T, 4]
    gv = (act[:, :, None] * value.float()[:, None, :]).to(bf).view(T, -1)
    gvn = _gnorm(gv, w["nc"])
    state = conv_state[slots].float()  # [R, 10240, 9]
    win = torch.cat(
        [state, gvn.float().view(R, 4, STREAMS).transpose(1, 2)], dim=2
    )  # [R, 10240, 13]
    cw = w["conv"].float().view(STREAMS, 4)
    conv = torch.stack(
        [sum(cw[:, j] * win[:, :, s + 3 * j] for j in range(4)) for s in range(4)],
        dim=1,
    )  # [R, 4, C]
    conv = conv.to(bf).float().reshape(T, STREAMS)
    silu = (conv * torch.sigmoid(conv)).to(bf).float()
    o = torch.where(
        valid[:, None], (silu + gv.float()).to(bf).float(), torch.zeros_like(silu)
    )
    rpp = (rp.float() + o).to(bf)
    steps = torch.stack(
        [win[:, :, s + 1 : s + 1 + STATE] for s in range(4)], dim=1
    )  # [R, 4, C, 9]
    steps = torch.where(
        valid.view(R, 4)[:, :, None, None], steps, torch.zeros_like(steps)
    )
    _, xr, gr = hc_tp1.reference(rpp, None, None, hw, write=False)
    return rpp, xr, gr, steps


def synthetic(seed: int, device) -> dict:
    """Random BF16 PLE weights at plausible magnitudes."""
    g = torch.Generator(device=device).manual_seed(seed)

    def rn(*shape: int, scale: float):
        return (torch.randn(*shape, generator=g, device=device) * scale).to(
            torch.bfloat16
        )

    return {
        "wk": rn(STREAMS, EMB, scale=0.02),
        "wv": rn(HIDDEN, EMB, scale=0.02),
        "nk": rn(STREAMS, scale=0.1),
        "nq": rn(STREAMS, scale=0.1),
        "nc": rn(STREAMS, scale=0.1),
        "conv": rn(STREAMS, 1, 4, scale=0.3),
        "escale": torch.tensor([0.75], device=device, dtype=torch.bfloat16),
    }


def _errors(got, ref):
    d = got.float() - ref.float()
    return d.abs().max().item(), (d.norm() / ref.float().norm().clamp_min(1e-30)).item()


def _case(tokens, seed, device):
    g = torch.Generator(device=device).manual_seed(seed)
    R = tokens // 4
    slots_total = 16
    r = (torch.randn(tokens, STREAMS, generator=g, device=device) * 4).to(
        torch.bfloat16
    )
    out = (torch.randn(tokens, HIDDEN, generator=g, device=device) * 2).to(
        torch.bfloat16
    )
    qlog = hc_tp1.random_qlog(tokens, seed + 1, device)
    emb = (torch.randn(tokens, EMB, generator=g, device=device)).to(torch.bfloat16)
    conv_state = (
        torch.randn(slots_total, STREAMS, STATE, generator=g, device=device)
    ).to(torch.bfloat16)
    slots = torch.randperm(slots_total - 1, generator=g, device=device)[:R] + 1
    valid = torch.rand(tokens, generator=g, device=device) < 0.8
    valid.view(R, 4)[:, 0] = True
    inter = torch.zeros(
        slots_total, 4, STREAMS, STATE, device=device, dtype=torch.bfloat16
    )
    inter_rows = torch.randperm(slots_total, generator=g, device=device)[:R]
    return r, out, qlog, emb, conv_state, slots, valid, inter, inter_rows


def correctness_check(tokens_list=(4, 8, 16, 32, 12, 24), verbose: bool = True) -> bool:
    """Against ``reference`` on synthetic weights: R'' and the step windows within
    1e-2 relative RMS, x and the next gates within 1e-2; a second launch bitwise
    equal, and again after the scratch and outputs are NaN-filled."""
    device = torch.device("cuda")
    ok = True
    for tokens in tokens_list:
        w = synthetic(3 + tokens, device)
        hw = hc_tp1.synthetic(9 + tokens, device)
        pp, pw = prepared(w), _hc.prepared(hw)
        r, out, qlog, emb, conv_state, slots, valid, inter, inter_rows = _case(
            tokens, 5, device
        )
        outs = hc_tp1.new_outputs(r)
        args = kernel_args(
            r, out, qlog, emb, pp, conv_state, slots, valid, inter, inter_rows, pw, outs
        )
        kern = compile_kernel(args)
        kern(*args)
        torch.cuda.synchronize()
        rr, xr, gr, sr = reference(
            r,
            out,
            _hc.gates_reference(qlog),
            emb,
            w,
            conv_state,
            slots,
            valid,
            inter_rows,
            hw,
        )
        rows = []
        for name, got, ref in (
            ("r_new", outs[0], rr),
            ("x", outs[1], xr),
            ("gates", _hc.gates_reference(outs[2]), gr),
            ("windows", inter[inter_rows], sr),
        ):
            ma, rel = _errors(got, ref)
            rows.append(f"  {name:8s} max {ma:.3g} rel {rel:.3g}")
            ok &= rel <= 1e-2
        first = [o.clone() for o in outs] + [inter.clone()]
        kern(*args)
        torch.cuda.synchronize()
        same = all(
            itertools.starmap(torch.equal, zip(first, [*outs, inter], strict=True))
        )
        for buf in [
            *scratch(device, tokens).values(),
            *_hc.scratch(device, tokens).values(),
            *outs,
        ]:
            buf.fill_(float("nan"))
        kern(*args)
        torch.cuda.synchronize()
        nan_ok = all(
            itertools.starmap(torch.equal, zip(first, [*outs, inter], strict=True))
        )
        rows.append(
            f"  repeat {'bitwise' if same else 'DIFFERS'}  NaN scratch {'bitwise' if nan_ok else 'DIFFERS'}"
        )
        ok &= same and nan_ok
        if verbose:
            print(f"T={tokens}\n" + "\n".join(rows), flush=True)
    print(f"q38_ple check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def benchmark(tokens_list=(4, 8, 16, 32), verbose: bool = True) -> dict:
    """Cold-weight timing: ``LAYERS`` (default 8) distinct weight copies back to
    back, ``REPS`` (default 4) times in one CUDA graph; us per launch."""
    device = torch.device("cuda")
    layers = int(os.environ.get("LAYERS", "8"))
    reps = int(os.environ.get("REPS", "4"))
    pps = [prepared(synthetic(100 + i, device)) for i in range(layers)]
    pws = [_hc.prepared(hc_tp1.synthetic(200 + i, device)) for i in range(layers)]
    mb = (STREAMS * EMB * 2 + HIDDEN * EMB * 2 + 2 * 320 * 10240 * 2) / 1e6
    res = {}
    for tokens in tokens_list:
        r, out, qlog, emb, conv_state, slots, valid, inter, inter_rows = _case(
            tokens, 7, device
        )
        if (
            tokens < 8 and os.environ.get("Q38_PLE_PAD_EMB") == "1"
        ):  # the MMA's 8 rows in bounds
            emb = torch.cat([emb, emb.new_zeros(8 - tokens, EMB)])
        outs = hc_tp1.new_outputs(r)
        launches = []
        for pp, pw in zip(pps, pws, strict=True):
            args = kernel_args(
                r,
                out,
                qlog,
                emb,
                pp,
                conv_state,
                slots,
                valid,
                inter,
                inter_rows,
                pw,
                outs,
            )
            launches.append(functools.partial(compile_kernel(args), *args))

        def step(launches=launches):
            for launch in launches:
                launch()

        med, mn = hc_tp1.graph_time(step, layers, reps)
        res[tokens] = (med, mn)
        if verbose:
            print(
                f"KERNEL q38_ple T={tokens} us/launch med {med:.2f} min {mn:.2f} (~{mb:.1f} MB -> {mb / med:.2f} TB/s)",
                flush=True,
            )
    return res


def main(check_only: bool = False) -> None:
    ok = correctness_check()
    if not ok:
        raise AssertionError("q38_ple differs from its reference")
    if not check_only:
        benchmark()


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
