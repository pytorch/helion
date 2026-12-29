# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""Device helpers of the Qwen3.8-Flash-Next GDN mixer megakernel (``gdn_tp1``):
in_proj's window rows from its K-chunk partials and SGLang's verify
``causal_conv1d_update`` (state, deduplicated window row, post-window state).

The model (SGLang ``Qwen3_5GatedDeltaNet`` at TP1, the fused BF16 in_proj):
16 key heads and 48 value heads of 128 (group 3); in_proj rows
``[q 2048 | k 2048 | v 6144 | z 6144 | b 48 | a 48]``; causal conv width 4 over
the q|k|v channels; the gated RMSNorm gates with sigmoid(z)
(``output_gate_type``); out_proj BF16 [2560, 6144].

A window token's results never read a later token's values: those terms are
selected out, not multiplied by zero, so a non-finite later (rejected) draft
cannot reach an earlier token's output or ring record (as in SGLang's kernels)."""

from __future__ import annotations

import torch

import helion.language as hl

HIDDEN = 2560
HEADS, V_HEADS, HEAD = 16, 48, 128
GROUP = V_HEADS // HEADS
KEY_DIM = HEADS * HEAD  # 2048
VALUE_DIM = V_HEADS * HEAD  # 6144
CONV_DIM = 2 * KEY_DIM + VALUE_DIM  # 10240: the conv's q|k|v channels
Z0 = CONV_DIM  # in_proj's z rows
BA0 = Z0 + VALUE_DIM  # 16384: its b rows, then its a rows
IN_ROWS = BA0 + 2 * V_HEADS  # 16480
OUT_CHUNKS, OUT_CHUNK = 12, 512  # out_proj's K chunks (4 value heads each)
STATE_LEN = 3  # conv width - 1
RING = 16  # ReplaySSM ring length (MambaPool record_len)
LANES = 8  # window token lanes (window <= 8)
EPS = 1e-6  # rms_norm_eps


def shift(x, lanes, d):
    """``x[t + d]`` over the window lanes (0 off the window), exactly: one term."""
    pick = lanes[None, :] == lanes[:, None] + d
    return torch.sum(torch.where(pick[:, :, None], x[None, :, :], 0.0), dim=1)


def finite(x):
    """``x`` with its non-finite entries as 0, so a later product's zero terms stay
    zero: ``0 * NaN`` would carry a rejected draft's non-finite values into an
    earlier token's sums."""
    return torch.where(torch.abs(x) < float("inf"), x, 0.0)


def conv_tile(x, state2, conv_w, row0, channels, tok, lane, live):
    """``conv_silu`` of a token tile of several requests: token row t of ``x``
    [L, channels] is lane ``lane[t]`` of its request, whose state rows start at
    ``row0[t]``; its earlier window tokens are its tile's earlier rows (``tok``:
    the rows' token indices)."""
    acc = hl.zeros([tok.size(0), channels.size(0)], dtype=torch.float32)
    for j in hl.static_range(4):
        src = lane + j - 3
        from_state = live & (src < 0)
        s = hl.load(
            state2,
            [
                row0[:, None] + channels[None, :],
                torch.where(from_state, src + 3, 0)[:, None],
            ],
            extra_mask=from_state[:, None],
        ).to(torch.float32)
        e = torch.where(from_state[:, None], s, shift(x, tok, j - 3))
        w = hl.load(conv_w, [channels, j]).to(torch.float32)
        acc = acc + (e * w[None, :]).to(torch.bfloat16).to(torch.float32)
    return (acc / (1.0 + torch.exp(-acc))).to(torch.bfloat16).to(torch.float32)


def store_conv_window_tile(x, state2, win2, row0, win0, channels, lane, on):
    """``store_conv_window`` of a token tile (``conv_tile``'s rows; ``win0``: each
    row's window row start, ``on``: rows of requests with a state): lanes 0 and 1
    copy the old state's columns 1 and 2, every lane its token."""
    head = on & (lane < 2)
    hl.store(
        win2,
        [win0[:, None] + channels[None, :], torch.where(head, lane, 0)[:, None]],
        hl.load(
            state2,
            [
                row0[:, None] + channels[None, :],
                torch.where(head, lane + 1, 0)[:, None],
            ],
            extra_mask=head[:, None],
        ),
        extra_mask=head[:, None],
    )
    hl.store(
        win2,
        [win0[:, None] + channels[None, :], (lane + 2)[:, None]],
        x.to(torch.bfloat16),
        extra_mask=on[:, None],
    )


def store_conv_state_tile(x, state2, row0, channels, lane, on, window):
    """``store_conv_state`` of a token tile (``conv_tile``'s rows)."""
    tail = on & (lane >= window - STATE_LEN)
    hl.store(
        state2,
        [
            row0[:, None] + channels[None, :],
            torch.where(tail, lane - (window - STATE_LEN), 0)[:, None],
        ],
        x.to(torch.bfloat16),
        extra_mask=tail[:, None],
    )
