# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""Helion device helpers of Qwen3.8-Flash-Next's gated residual ("HC", SGLang's
``GatedResidual``): the root bodies of a boundary between two sublayers (the
write of one sublayer's output into the 4 residual streams and the read of the
next sublayer's input from them), and their host-side operands.

The math (per row; R_b the 4 streams of 2560, x^ = the read's normalized
streams):

- write: R'_b = bf16(R_b + s_b * out), s_b = 2 sigmoid(x^_prev . inject_b / 4)
  from the read before the sublayer;
- read: x^_b = R'_b * rsqrt(mean(R'_b^2) + eps) * (1 + w_b) (per-branch Gemma
  RMSNorm), t = silu(x^ Wd^T / 4) [320], g = sigmoid(t Wu^T) [10240], x =
  mean_b(g_b * x^_b) [2560] (the next sublayer's input), and the next write's
  gate logits x^ . inject'_b.

The norm factors out of the down projection: x^ Wd^T = sum_b rstd_b (R'_b (1 +
w_b)) Wd_b^T, so the chunk work needs no row statistics first. The hidden
columns of the 4 streams fall in 20 chunks of 512 (chunk c = branch c // 5,
columns (c % 5) * 512). Every partial is token-major with its split index last
([T, ..., split]: a split sum is a warp-local reduction):

- ``prep`` (one task per chunk): R' (the write; stored), y = bf16(R' (1 + w))
  (stored: the down projection's operand) and the chunk's sum of squares;
- down (one task per (64 rows of Wd, chunk)): the chunk's partial of y Wd^T, a
  plain GEMV (both operands streamed: its MMAs issue back to back);
- ``finalize`` (one task per 32 of the 320 low-rank values): t = silu(sum over
  the chunks of rstd_b(chunk) * partial / 4) -> ``tvec`` (BF16, the up
  projection's operand);
- up (one task per 32 hidden columns x 4 branches = 128 rows of the permuted
  Wu): x^ of its columns from R' (recomputed from the inputs, the same bits) and
  rstd, and its partial of the next write's gate logits, ahead of its dot
  (``up_inputs``, ``up_logits``); then g and x (``up_mix``).

A write takes its gates from the previous boundary's logit partials (``qlog``
[T, 4, 80], one per up task): s_b = 2 sigmoid(sum / 4), summed by every task
that needs them (``gates``), so no root of either boundary waits for a gate
task.

The loops live in the kernels' bodies (a helper holds no ``hl.tile`` loop).
Every split sum runs in a fixed order (no atomics): deterministic run to run.
Window rows past T (the token tile is 8 rows) are masked by the tile.
"""

from __future__ import annotations

import functools

import torch

import helion.language as hl

HIDDEN = 2560
BRANCHES = 4
LOWRANK = 320
EPS = 1e-6
CHUNKS = 20  # hidden chunks of the 4 streams: 5 per branch of 512 columns
CHUNK_K = 512
LANES = 32  # a chunk split's lanes where a root reduces it (20.. masked)
UP_COLS = 32  # hidden columns per up task (x 4 branches = 128 rows of the permuted Wu)
UP_TASKS = HIDDEN // UP_COLS  # 80: the gate logits' split
UP_LANES = 128  # the gate logit split's lanes (80.. masked)
TOKEN_ROWS = 16  # the token tile of the MMAs (their N: tcgen05's floor)


def triton_next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def gates(tt, qlog):
    """[tt, 4] write gates 2 sigmoid(logit / 4) from the previous boundary's logit
    partials ``qlog`` [T, 4, 80]."""
    lane = hl.arange(UP_LANES)
    q = hl.load(
        qlog,
        [
            tt.index[:, None, None],
            hl.arange(BRANCHES)[None, :, None],
            lane[None, None, :],
        ],
        extra_mask=(lane < UP_TASKS)[None, None, :],
    )
    return 2.0 * torch.sigmoid(torch.sum(q, dim=2) * 0.25)


def prep(pc, pt, r_c, out_c, qlog, w1_f, r_new_c, y_c, sq_part, *, write, read=True):
    """Root body for the tile (chunk ``pc``, tokens ``pt``). ``r_c`` / ``r_new_c`` /
    ``y_c`` [T, 20, 512], ``out_c`` [T, 5, 512]: the streams, R', y and the block
    output (BF16, or FP32: ``block_out``) by chunk; ``w1_f`` [10240] BF16 hc_norm.weight w; ``qlog``: the write's gate
    logits (``gates``). Partial ``sq_part`` [T, 20] FP32. Without ``read`` the write
    alone (R')."""
    rv = r_c[pt, pc.begin, :].to(torch.float32)
    if read:
        cols = pc.begin * CHUNK_K + hl.arange(
            CHUNK_K
        )  # the chunk's columns of the 4 streams
        w1 = 1.0 + hl.load(w1_f, [cols]).to(torch.float32)
    if write:
        o = block_out(out_c[pt, pc.begin % 5, :])
        rv = write_chunk(pc.begin, pt, rv, o, qlog, r_new_c)
    if read:
        chunk_stats(pc.begin, pt, rv, w1, y_c, sq_part)


def block_out(v):
    """A loaded tile of the block output as FP32: a BF16 output widened; an FP32 one
    (the producer's FP32 sum, e.g. the GDN MK's out_proj atomics, with no final
    conversion root) rounded to BF16 first, so either gives the BF16 output's bits."""
    if v.dtype == torch.float32:
        v = v.to(torch.bfloat16)
    return v.to(torch.float32)


def write_chunk(chunk, pt, rv, o, qlog, r_new_c):
    """The write of chunk ``chunk`` (an index): R' = bf16(R + s_b * o) of the
    streams' chunk ``rv`` and the block output's columns ``o`` [pt, 512] (FP32),
    stored to ``r_new_c``; returns R' (FP32)."""
    s = gates(pt, qlog)  # [pt, 4]
    i4 = hl.arange(BRANCHES)[None, :]
    g = torch.sum(
        torch.where(i4 == chunk // 5, s, 0.0), dim=1
    )  # the chunk branch's gate
    rb = (rv + g[:, None] * o).to(torch.bfloat16)
    r_new_c[pt, chunk, :] = rb
    return rb.to(torch.float32)


def chunk_stats(chunk, pt, rv, w1, y_c, sq_part):
    """The read's work on R' ``rv`` [pt, 512] of chunk ``chunk`` (an index): y =
    bf16(R' (1 + w)) (``w1`` = 1 + w of the chunk) and the chunk's sum of squares."""
    y_c[pt, chunk, :] = (rv * w1[None, :]).to(torch.bfloat16)
    sq_part[pt, chunk] = torch.sum(rv * rv, dim=1)


def branch_rstd(sq_part, tt, sq_chunks=CHUNKS):
    """([4] per-branch [tt] rsqrt(mean of the branch's squares + eps), [tt, 32]
    each chunk lane's own branch's) from the chunk sums ``sq_part`` [T, 20] (or
    [T, ``sq_chunks``]: finer chunks, a quarter of them per branch; the second
    result stays per 512-column chunk)."""
    lane = hl.arange(LANES)
    if sq_chunks == CHUNKS:
        sq = hl.load(
            sq_part,
            [tt.index[:, None], lane[None, :]],
            extra_mask=(lane < CHUNKS)[None, :],
        )
        ln = lane[None, :]
        rs = [
            torch.rsqrt(
                torch.sum(torch.where((ln >= 5 * b) & (ln < 5 * b + 5), sq, 0.0), dim=1)
                / HIDDEN
                + EPS
            )
            for b in range(BRANCHES)
        ]
    else:
        ln = lane[None, :]
        per = sq_chunks // BRANCHES
        sl = hl.arange(triton_next_pow2(sq_chunks))
        sq = hl.load(
            sq_part,
            [tt.index[:, None], sl[None, :]],
            extra_mask=(sl < sq_chunks)[None, :],
        )
        sln = sl[None, :]
        rs = [
            torch.rsqrt(
                torch.sum(
                    torch.where((sln >= per * b) & (sln < per * b + per), sq, 0.0),
                    dim=1,
                )
                / HIDDEN
                + EPS
            )
            for b in range(BRANCHES)
        ]
    per_lane = torch.where(
        ln < 5,
        rs[0][:, None],
        torch.where(
            ln < 10,
            rs[1][:, None],
            torch.where(ln < 15, rs[2][:, None], rs[3][:, None]),
        ),
    )
    return rs, per_lane


def finalize(ft, tt, d_part, sq_part, tvec, sq_chunks=CHUNKS):
    """Root body for the tile (low-rank values ``ft``, tokens ``tt``): t = silu(sum
    over the chunks of rstd_b(chunk) * partial / 4) -> ``tvec`` [T, 320] BF16.
    ``d_part`` [T, 320, 20]."""
    lane = hl.arange(LANES)
    dp = hl.load(
        d_part,
        [tt.index[:, None, None], ft.index[None, :, None], lane[None, None, :]],
        extra_mask=(lane < CHUNKS)[None, None, :],
    )  # [tt, ft, 32]
    _, scale = branch_rstd(sq_part, tt, sq_chunks)  # [tt, 32]
    pre = torch.sum(dp * scale[:, None, :], dim=2) * 0.25
    tvec[tt, ft] = (pre * torch.sigmoid(pre)).to(torch.bfloat16)


def up_inputs(uc, tt, r, out, qlog, w1, sq_part, *, write):
    """An up task's x^ [tt, 4, 32] (hidden columns ``uc`` (32), tokens ``tt``): R'
    of the columns (recomputed: the prep's bits) times rstd_b (1 + w_b). Issued
    ahead of the task's dot: nothing in it waits for the low-rank vector."""
    rv = r[tt, :, uc].to(torch.float32)  # [tt, 4, 32]
    if write:
        s = gates(tt, qlog)  # [tt, 4]
        rv = (
            (rv + s[:, :, None] * block_out(out[tt, uc])[:, None, :])
            .to(torch.bfloat16)
            .to(torch.float32)
        )
    return normed(rv, uc, tt, w1, sq_part)


def up_inputs_written(uc, tt, r_new_c, w1, sq_part, sq_chunks=CHUNKS):
    """``up_inputs`` from R' as the prep stored it (``r_new_c`` [T, 20, 512]): a fused
    producer's write, whose block output is not a kernel input."""
    col = uc.begin % CHUNK_K + hl.arange(UP_COLS)
    chunk = hl.arange(BRANCHES) * 5 + uc.begin // CHUNK_K
    rv = hl.load(
        r_new_c, [tt.index[:, None, None], chunk[None, :, None], col[None, None, :]]
    ).to(torch.float32)
    return normed(rv, uc, tt, w1, sq_part, sq_chunks)


def normed(rv, uc, tt, w1, sq_part, sq_chunks=CHUNKS):
    """x^ [tt, 4, 32] = R' ``rv`` [tt, 4, 32] (columns ``uc``) times rstd_b (1 + w_b)."""
    rs, _ = branch_rstd(sq_part, tt, sq_chunks)
    i4 = hl.arange(BRANCHES)[None, :]
    rs_t = torch.where(
        i4 == 0,
        rs[0][:, None],
        torch.where(
            i4 == 1,
            rs[1][:, None],
            torch.where(i4 == 2, rs[2][:, None], rs[3][:, None]),
        ),
    )  # [tt, 4]
    return rv * rs_t[:, :, None] * (1.0 + w1[:, uc].to(torch.float32))[None, :, :]


def up_logits(xn, uc, inj):
    """An up task's partial [tt, 4] of the next write's gate logits x^ . inject'_o
    (``inj`` [4 (gate), 4 (branch), 2560])."""
    xf = xn.reshape(xn.size(0), 4 * UP_COLS)
    iw = inj[:, :, uc].reshape(4, 4 * UP_COLS).to(torch.float32)
    return torch.sum(xf[:, None, :] * iw[None, :, :], dim=2)


def up_mix(acc, xn):
    """x [tt, 32] BF16 = mean_b(sigmoid(acc)_b * x^_b) of an up task's ``acc`` [128,
    tt] (Wu t of its 128 permuted rows: 4 branches x 32 columns)."""
    g = torch.sigmoid(acc.T).reshape(acc.size(1), 4, UP_COLS)
    return (torch.sum(g * xn, dim=1) * 0.25).to(torch.bfloat16)


# -------------------------------------------------------------------- host side


def prepared(w: dict) -> dict:
    """A GatedResidual's read operands (``w``: ``norm`` [10240], ``down`` [320,
    10240], ``up`` [10240, 320], ``inject`` [4, 10240] or absent (the stack's final
    mixer), BF16 as SGLang holds them), as views of the same memory (no copy): the
    norm weight [4, 2560], Wd as [320, 20, 512], Wu as [4, 2560, 320], inject as
    [4, 4, 2560] (the final mixer's: a zero tensor, built once)."""
    down_w = w["down"]
    inj = w.get("inject")
    if inj is None:
        inj = torch.zeros(
            BRANCHES, BRANCHES * HIDDEN, device=down_w.device, dtype=torch.bfloat16
        )
    return {
        "w1": w["norm"].view(BRANCHES, HIDDEN),
        "wd": down_w.view(LOWRANK, CHUNKS, CHUNK_K),
        "wu": w["up"].view(BRANCHES, HIDDEN, LOWRANK),
        "inj": inj.contiguous().view(BRANCHES, BRANCHES, HIDDEN),
    }


def scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """``_scratch`` of the device with its index (``cuda`` and ``cuda:0`` are one set)."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _scratch(device, tokens)


@functools.cache
def _scratch(device: torch.device, tokens: int) -> dict[str, torch.Tensor]:
    """The boundary's scratch on ``device`` for ``tokens`` rows (one set shared by
    every launch: launches on one stream run in order)."""
    f32 = torch.float32

    def z(*shape: int, dtype=f32):
        return torch.zeros(*shape, device=device, dtype=dtype)

    # The MMA operands y and t have TOKEN_ROWS rows (the token tile: rows past T
    # stay zero), so that no TMA box reaches past them (zero fill is slow).
    rows = tokens
    return {
        "y": z(rows, CHUNKS, CHUNK_K, dtype=torch.bfloat16),
        "d_part": z(tokens, LOWRANK, CHUNKS),
        "sq_part": z(tokens, CHUNKS),
        "tvec": z(rows, LOWRANK, dtype=torch.bfloat16),
    }


SCRATCH_ORDER = ("y", "d_part", "sq_part", "tvec")


def gates_reference(qlog: torch.Tensor) -> torch.Tensor:
    """The write gates [T, 4] of logit partials ``qlog`` [T, 4, 80] (torch)."""
    return 2.0 * torch.sigmoid(qlog.float().sum(-1) * 0.25)
