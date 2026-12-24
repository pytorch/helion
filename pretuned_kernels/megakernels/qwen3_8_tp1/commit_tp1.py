"""Qwen3.8-Flash-Next (TP1) GDN ReplaySSM commit after a target verify: SGLang's
``commit_gdn_replayssm_after_verify`` (cursor advance, compact fold of all layers,
cursor finish, and the conv-window scatters of the accepted step and the track
step: 9 launches) as two Helion launches.

``q38_gdn_cursors`` (one program for up to 32 requests) advances each live request's
ring cursors by its accepted count, writes what the fold needs (history length,
ring base, fold flag) to a small scratch, and leaves the cursors as SGLang's finish
does (history folded: write position 0, base advanced, no flush pending).

``q38_gdn_commit`` then streams the checkpoints: with BF16 checkpoints SGLang folds
every commit, so each live request's checkpoint becomes ``h0 exp(sum g) +
sum_t (D_t exp(G_tail_t))^T K_t`` over the history the verify just committed (D and
K as high + low BF16 parts), and a request whose track step falls inside that history
also gets the prefix's state in its track slot.  The whole checkpoint is read and
written each step (36 x 48 x 128 x 128 BF16 = 56.6 MB each way per request): one
(layer x value head, 16 V rows, request) tile a program, the checkpoint tile's load
right after the slot's, the history as the recurrence ``S <- S exp(g_r) + D_r^T K_r``
over at most ``records`` records (masked row loads, FP32 FMAs), the track state
stored when the recurrence passes its step (one accumulator: SGLang's track path
keeps a second tile live and halves its occupancy), the checkpoint stored when the
row folds.  Extra programs (2 x layers x 4 "heads") copy the accepted step's conv
window (and the track step's) from the verify's window cache into the conv state.

Numerics: FP32 throughout (SGLang splits the decayed D into BF16 high + low parts
for its dots); the checkpoint matches SGLang's to rel ~1e-5; cursors and conv
states are exact.

``main()`` checks both kernels against SGLang's whole commit on synthetic pools
(index dtypes, record counts, tracking, padding and pending-fold rows) and times
both in CUDA graphs (SGLang importable)::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/commit_tp1.py [--check]
"""

from __future__ import annotations

import itertools
import sys
import types
from typing import TYPE_CHECKING

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

V_BLOCK = 16  # checkpoint rows a program (x the whole K = 128 columns)
MAX_REQUESTS = 64  # scratch rows (the cursor kernel tiles 32 requests a program)
CONV_SPLIT = 4  # programs of a layer's conv window copy = CONV_SPLIT x V / V_BLOCK


@helion.kernel(
    static_shapes=False,  # the request count dynamic (eager, every batch size)
    config=helion.Config(block_sizes=[32], num_warps=1),
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def q38_gdn_cursors(
    write_pos: torch.Tensor,  # [rows] int32 (strided view): ring write positions
    cache_base: torch.Tensor,  # [rows] int32 (strided view): ring bases
    is_flush: torch.Tensor,  # [rows] int (strided view): a fold is pending
    accept_lens: torch.Tensor,  # [B] int: accepted positions (incl. the bonus token)
    state_idx: torch.Tensor,  # [B] int: checkpoint slots (< 0: none)
    replay_idx: torch.Tensor,  # [B] int: ring rows
    cur: torch.Tensor,  # [>= B, 4] int32 out: history length, ring base, fold
    ring: hl.constexpr,
) -> None:
    hl.specialize(write_pos.stride(0))
    hl.specialize(cache_base.stride(0))
    hl.specialize(is_flush.stride(0))
    hl.specialize(accept_lens.stride(0))
    hl.specialize(state_idx.stride(0))
    hl.specialize(replay_idx.stride(0))
    hl.specialize(cur.stride())
    requests = state_idx.size(0)
    for c_n in hl.tile(requests):
        valid = state_idx[c_n].to(torch.int32) >= 0
        rrow = torch.where(valid, replay_idx[c_n].to(torch.int32), 0)
        wp = hl.load(write_pos, [rrow], extra_mask=valid).to(torch.int32)
        base = hl.load(cache_base, [rrow], extra_mask=valid).to(torch.int32)
        pending = hl.load(is_flush, [rrow], extra_mask=valid).to(torch.int32) != 0
        acc = accept_lens[c_n].to(torch.int32)
        # SGLang's cursor advance (fold every commit) ...
        n_hist = torch.where(pending, acc, wp + acc)
        base = torch.where(pending & (acc > 0), (base + wp) & (ring - 1), base)
        cur[c_n, 0] = torch.where(valid, n_hist, 0)
        cur[c_n, 1] = base
        cur[c_n, 2] = (valid & (n_hist > 0)).to(torch.int32)
        # ... and its finish after the fold
        hl.store(cache_base, [rrow], (base + n_hist) & (ring - 1), extra_mask=valid)
        hl.store(write_pos, [rrow], n_hist * 0, extra_mask=valid)
        hl.store(is_flush, [rrow], (n_hist * 0).to(is_flush.dtype), extra_mask=valid)


@helion.kernel(
    # the request count dynamic (the commit runs eagerly between the verify and the
    # draft extend: one compile serves every batch of 2+ requests); every pool size
    # and stride specialized (unit inner strides: vector loads)
    static_shapes=False,
    config=helion.Config(block_sizes=[V_BLOCK], num_warps=2, num_stages=1),
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def q38_gdn_commit(
    h0: torch.Tensor,  # [layers, slots, HV, V, K] bf16: the checkpoints, updated in place
    d_cache: torch.Tensor,  # [layers, rslots, HV, R, V] bf16: compact D (high parts)
    k_cache: torch.Tensor,  # [layers, rslots, H, R, K] bf16: normalized K (high parts)
    g_cache: torch.Tensor,  # [layers, rslots, HV, R] fp32: log decays
    dlow_cache: torch.Tensor,  # [layers, rslots, HV, R, V] bf16: D low parts
    klow_cache: torch.Tensor,  # [layers, rslots, H, R, K] bf16: K low parts
    state_idx: torch.Tensor,  # [B] int: the requests' checkpoint slots (< 0: none)
    replay_idx: torch.Tensor,  # [B] int: their ring rows
    cur: torch.Tensor,  # [>= B, 4] int32: history length, ring base, fold (cursors)
    accept_lens: torch.Tensor,  # [B] int: accepted positions (incl. the bonus token)
    track_idx: torch.Tensor,  # [B] int: track slots (< 0: none; ``track`` only)
    track_steps: torch.Tensor,  # [B] int: track steps (< 0: none; ``track`` only)
    conv_state: torch.Tensor,  # [layers, cslots, dim, K-1]: conv states (``conv``)
    conv_window: torch.Tensor,  # [layers, wslots, steps, dim, K-1] (strided view)
    conv_steps: torch.Tensor,  # [B] int: the accepted step (< 0: none)
    src_rows: torch.Tensor,  # [B] int: the requests' window-cache rows
    track: hl.constexpr,
    conv: hl.constexpr,
    records: hl.constexpr,  # >= any row's committed history
    conv_split: hl.constexpr,  # conv "heads" a (layer, main / track)
    conv_parts: hl.constexpr,  # V tiles (= V / V_BLOCK): programs a conv "head"
    conv_chunk: hl.constexpr,  # conv window elements a program
) -> None:
    layers, slots = hl.specialize(h0.size(0)), hl.specialize(h0.size(1))
    v_heads, vdim = hl.specialize(h0.size(2)), hl.specialize(h0.size(3))
    kdim, rslots = hl.specialize(h0.size(4)), hl.specialize(k_cache.size(1))
    heads, ring = hl.specialize(k_cache.size(2)), hl.specialize(k_cache.size(3))
    cslots, km1 = hl.specialize(conv_state.size(1)), hl.specialize(conv_state.size(3))
    wslots, wsteps = (
        hl.specialize(conv_window.size(1)),
        hl.specialize(conv_window.size(2)),
    )
    hl.specialize(h0.stride())
    hl.specialize(d_cache.shape)
    hl.specialize(d_cache.stride())
    hl.specialize(k_cache.shape)
    hl.specialize(k_cache.stride())
    hl.specialize(g_cache.shape)
    hl.specialize(g_cache.stride())
    hl.specialize(dlow_cache.shape)
    hl.specialize(dlow_cache.stride())
    hl.specialize(klow_cache.shape)
    hl.specialize(klow_cache.stride())
    hl.specialize(conv_state.shape)
    hl.specialize(conv_state.stride())
    hl.specialize(conv_window.shape)
    hl.specialize(conv_window.stride())
    hl.specialize(state_idx.stride(0))
    hl.specialize(replay_idx.stride(0))
    hl.specialize(cur.stride())
    hl.specialize(accept_lens.stride(0))
    hl.specialize(track_idx.stride(0))
    hl.specialize(track_steps.stride(0))
    hl.specialize(conv_steps.stride(0))
    hl.specialize(src_rows.stride(0))
    group = v_heads // heads
    requests = state_idx.size(0)
    fold_heads = layers * v_heads
    # conv windows: per (layer, main / track) one "head" of V / V_BLOCK programs,
    # conv_chunk elements each
    chunk_p2 = 1 << (conv_chunk - 1).bit_length()
    h0_2 = h0.view(layers * slots * v_heads * vdim, kdim)
    d2 = d_cache.view(layers * rslots * v_heads * ring, vdim)
    dl2 = dlow_cache.view(layers * rslots * v_heads * ring, vdim)
    k2 = k_cache.view(layers * rslots * heads * ring, kdim)
    kl2 = klow_cache.view(layers * rslots * heads * ring, kdim)
    g1 = g_cache.view(layers * rslots * v_heads * ring)
    # (the request slowest: the dynamic count only sizes the grid)
    for c_lh, c_v, c_n in hl.tile(
        [fold_heads + (2 * layers * conv_split if conv else 0), vdim, requests],
        block_size=[1, None, 1],
    ):
        if c_lh.begin < fold_heads:
            lyr = c_lh.begin // v_heads
            hv = c_lh.begin - lyr * v_heads
            h = hv // group
            kcols = hl.arange(kdim)
            # (index dtypes vary by caller: int32 scalars throughout)
            s_in = state_idx[c_n.begin].to(torch.int32)
            valid = s_in >= 0
            slot = torch.where(valid, s_in, 0)
            rrow = torch.where(valid, replay_idx[c_n.begin].to(torch.int32), 0)
            # The checkpoint tile right after the slot (every live row folds with
            # BF16 checkpoints; the store below is masked by the fold flag).
            h0_rows = ((lyr * slots + slot) * v_heads + hv) * vdim + c_v.index
            acc = hl.load(
                h0_2, [h0_rows[:, None], kcols[None, :]], extra_mask=valid
            ).to(torch.float32)
            n_hist = cur[c_n.begin, 0]
            base = cur[c_n.begin, 1]
            fold = cur[c_n.begin, 2] != 0
            d_base = ((lyr * rslots + rrow) * v_heads + hv) * ring
            k_base = ((lyr * rslots + rrow) * heads + h) * ring
            t_len = n_hist * 0 - 1
            t_rows = h0_rows
            if track:
                # the track slot: the state after the history's first t_len records
                t_slot_in = track_idx[c_n.begin].to(torch.int32)
                t_step = track_steps[c_n.begin].to(torch.int32)
                t_len = torch.where(
                    valid & (t_slot_in >= 0) & (t_step >= 0),
                    torch.clamp(
                        torch.minimum(
                            n_hist
                            - accept_lens[c_n.begin].to(torch.int32)
                            + t_step
                            + 1,
                            n_hist,
                        ),
                        min=0,
                    ),
                    -1,
                )
                t_rows = (
                    (lyr * slots + torch.where(t_len >= 0, t_slot_in, 0)) * v_heads + hv
                ) * vdim + c_v.index
                hl.store(
                    h0_2,
                    [t_rows[:, None], kcols[None, :]],
                    acc.to(torch.bfloat16),
                    extra_mask=t_len == 0,
                )
            for r in hl.static_range(records):
                live = (r < n_hist) & valid
                row = (base + r) & (ring - 1)
                g_r = hl.load(g1, [d_base + row], extra_mask=live)
                u = hl.load(d2, [d_base + row, c_v.index], extra_mask=live).to(
                    torch.float32
                ) + hl.load(dl2, [d_base + row, c_v.index], extra_mask=live).to(
                    torch.float32
                )
                kk = hl.load(k2, [k_base + row, kcols], extra_mask=live).to(
                    torch.float32
                ) + hl.load(kl2, [k_base + row, kcols], extra_mask=live).to(
                    torch.float32
                )
                acc = acc * torch.exp(g_r) + u[:, None] * kk[None, :]
                if track:
                    hl.store(
                        h0_2,
                        [t_rows[:, None], kcols[None, :]],
                        acc.to(torch.bfloat16),
                        extra_mask=t_len == r + 1,
                    )
            hl.store(
                h0_2,
                [h0_rows[:, None], kcols[None, :]],
                acc.to(torch.bfloat16),
                extra_mask=fold,
            )
        if conv:
            if c_lh.begin >= fold_heads:
                # the accepted step's conv window into the slot's conv state, then
                # the track step's into the track slot's (one "head" a layer each)
                if c_lh.begin < fold_heads + layers * conv_split:
                    c_lyr = (c_lh.begin - fold_heads) // conv_split
                    c_part = c_lh.begin - fold_heads - c_lyr * conv_split
                    c_step = conv_steps[c_n.begin].to(torch.int32)
                    c_dst = state_idx[c_n.begin].to(torch.int32)
                    c_src = src_rows[c_n.begin].to(torch.int32)
                    ok = (
                        (c_step >= 0)
                        & (c_step < wsteps)
                        & (c_dst >= 0)
                        & (c_dst < cslots)
                        & (c_src >= 0)
                        & (c_src < wslots)
                    )
                    e = hl.arange(chunk_p2)
                    flat = (c_part * conv_parts + c_v.id) * conv_chunk + e
                    ch = flat // km1
                    win = flat - ch * km1
                    em = ok & (e < conv_chunk)
                    vals = hl.load(
                        conv_window,
                        [
                            c_lyr,
                            torch.where(ok, c_src, 0),
                            torch.where(ok, c_step, 0),
                            ch,
                            win,
                        ],
                        extra_mask=em,
                    )
                    hl.store(
                        conv_state,
                        [c_lyr, torch.where(ok, c_dst, 0), ch, win],
                        vals,
                        extra_mask=em,
                    )
                if track:
                    if c_lh.begin >= fold_heads + layers * conv_split:
                        t_j = c_lh.begin - fold_heads - layers * conv_split
                        t_lyr = t_j // conv_split
                        t_part = t_j - t_lyr * conv_split
                        t_cstep = track_steps[c_n.begin].to(torch.int32)
                        t_dst = track_idx[c_n.begin].to(torch.int32)
                        t_src = src_rows[c_n.begin].to(torch.int32)
                        t_ok = (
                            (t_cstep >= 0)
                            & (t_cstep < wsteps)
                            & (t_dst >= 0)
                            & (t_dst < cslots)
                            & (t_src >= 0)
                            & (t_src < wslots)
                        )
                        t_e = hl.arange(chunk_p2)
                        t_flat = (t_part * conv_parts + c_v.id) * conv_chunk + t_e
                        t_ch = t_flat // km1
                        t_win = t_flat - t_ch * km1
                        t_em = t_ok & (t_e < conv_chunk)
                        t_vals = hl.load(
                            conv_window,
                            [
                                t_lyr,
                                torch.where(t_ok, t_src, 0),
                                torch.where(t_ok, t_cstep, 0),
                                t_ch,
                                t_win,
                            ],
                            extra_mask=t_em,
                        )
                        hl.store(
                            conv_state,
                            [t_lyr, torch.where(t_ok, t_dst, 0), t_ch, t_win],
                            t_vals,
                            extra_mask=t_em,
                        )


def supports(spec_state: object) -> str:
    """Why the kernels can't take this pool ('' if they can)."""
    st = spec_state
    cs, d, k = st.temporal, st.replayssm_d, st.replayssm_k  # pyrefly: ignore [missing-attribute]
    if st.replayssm_rawv is None or st.replayssm_rawk is None:  # pyrefly: ignore [missing-attribute]
        return "no residual caches"
    if len(st.conv) != 1 or len(st.intermediate_conv_window) != 1:  # pyrefly: ignore [missing-attribute]
        return "conv state count"
    conv, win = st.conv[0], st.intermediate_conv_window[0]  # pyrefly: ignore [missing-attribute]
    v, kd, ring = cs.shape[3], cs.shape[4], d.shape[-2]
    if not (cs.dtype == d.dtype == k.dtype == torch.bfloat16):
        return "dtypes"
    if v % V_BLOCK or kd & (kd - 1) or ring & (ring - 1) or cs.shape[2] % k.shape[2]:
        return "shape"
    if (
        conv.dim() != 4
        or win.dim() != 5
        or (conv.shape[2] * conv.shape[3] * V_BLOCK) % (v * CONV_SPLIT)
    ):
        return "conv shape"
    if conv.shape[0] != cs.shape[0] or win.shape[3:] != conv.shape[2:]:
        return "conv layers"
    return ""


_buffers: dict = {}


def _buffer(
    name: str, device: torch.device, make: Callable[[], torch.Tensor]
) -> torch.Tensor:
    key = (name, device)
    if key not in _buffers:
        _buffers[key] = make()
    return _buffers[key]


def after_verify(
    *,
    spec_state: object,
    write_pos: torch.Tensor,
    cache_base: torch.Tensor,
    is_flush: torch.Tensor,
    state_batch_indices: torch.Tensor,
    replay_indices: torch.Tensor,
    accept_lens: torch.Tensor,
    last_correct_step_indices: torch.Tensor,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    src_indices_raw: torch.Tensor | None = None,
    records: int | None = None,
) -> None:
    """``commit_gdn_replayssm_after_verify`` with ``fold_every_commit`` and
    ``null_block_id = -1`` (its arguments; ``supports(spec_state)`` must pass) as
    two launches.  ``records`` bounds every row's committed history (default: the
    ring; with BF16 checkpoints one verify's positions)."""
    st = spec_state
    B = state_batch_indices.shape[0]
    assert B <= MAX_REQUESTS
    device = state_batch_indices.device
    ring = st.replayssm_d.shape[-2]  # pyrefly: ignore [missing-attribute]
    cur = _buffer(
        "cur",
        device,
        lambda: torch.zeros(MAX_REQUESTS, 4, dtype=torch.int32, device=device),
    )[:B]
    if src_indices_raw is None:
        src_indices_raw = _buffer(
            "rows",
            device,
            lambda: torch.arange(MAX_REQUESTS, dtype=torch.int32, device=device),
        )[:B]
    q38_gdn_cursors(
        write_pos,
        cache_base,
        is_flush,
        accept_lens,
        state_batch_indices,
        replay_indices,
        cur,
        ring,
    )
    track = mamba_track_indices is not None and mamba_steps_to_track is not None
    conv_dim, conv_km1 = st.conv[0].shape[2], st.conv[0].shape[3]  # pyrefly: ignore [missing-attribute]
    parts = st.temporal.shape[3] // V_BLOCK  # pyrefly: ignore [missing-attribute]
    q38_gdn_commit(
        st.temporal,  # pyrefly: ignore [missing-attribute]
        st.replayssm_d,  # pyrefly: ignore [missing-attribute]
        st.replayssm_k,  # pyrefly: ignore [missing-attribute]
        st.replayssm_g,  # pyrefly: ignore [missing-attribute]
        st.replayssm_rawv,  # pyrefly: ignore [missing-attribute]
        st.replayssm_rawk,  # pyrefly: ignore [missing-attribute]
        state_batch_indices,
        replay_indices,
        cur,
        accept_lens,
        mamba_track_indices if track else state_batch_indices,
        mamba_steps_to_track if track else accept_lens,
        st.conv[0],  # pyrefly: ignore [missing-attribute]
        st.intermediate_conv_window[0],  # pyrefly: ignore [missing-attribute]
        last_correct_step_indices,
        src_indices_raw,
        track,
        True,
        ring if records is None else records,
        CONV_SPLIT,
        parts,
        conv_dim * conv_km1 // (CONV_SPLIT * parts),
    )


# ---------------------------------------------------------------- check and timing


def synthetic(
    requests: int,
    device: torch.device,
    seed: int = 0,
    layers: int = 36,
    track: bool = True,
    served: bool = False,
    idx_dtypes: tuple[torch.dtype, torch.dtype] = (torch.int32, torch.int64),
) -> dict:
    """A random GDN spec pool in SGLang's MambaPool layout (deduplicated conv-window
    view) and one verify's commit arguments: pre-commit cursors (steady state:
    nothing pending; ``served`` = all live; else a padding request, one pending fold
    with history and one fresh row), accepted counts 1..4, track steps for two
    requests (``track``); ``idx_dtypes``: the slot / ring-row indices', the accept
    lengths' / steps' / track tensors' dtypes."""
    g = torch.Generator(device=device).manual_seed(seed)
    slots, rslots, hv, h, ring, v, k = 12, 12, 48, 16, 16, 128, 128
    dim, km1, draft = 10240, 3, 4

    def rn(
        *shape: int, scale: float = 1.0, dtype: torch.dtype = torch.bfloat16
    ) -> torch.Tensor:
        return (torch.randn(*shape, generator=g, device=device) * scale).to(dtype)

    phys = rn(layers, rslots + 1, dim, draft + km1 - 1)
    window = phys.as_strided(
        (layers, rslots + 1, draft, dim, km1),
        (phys.stride(0), phys.stride(1), 1, phys.stride(2), 1),
    )
    spec = types.SimpleNamespace(
        temporal=rn(layers, slots + 2, hv, v, k, scale=0.05),
        replayssm_d=rn(layers, rslots, hv, ring, v, scale=0.1),
        replayssm_k=rn(layers, rslots, h, ring, k, scale=0.09),
        replayssm_g=-torch.rand(layers, rslots, hv, ring, generator=g, device=device)
        * 0.3,
        replayssm_rawv=rn(layers, rslots, hv, ring, v, scale=1e-3),
        replayssm_rawk=rn(layers, rslots, h, ring, k, scale=1e-3),
        conv=[rn(layers, slots + 2, dim, km1)],
        intermediate_conv_window=[window],
        phys=phys,
        entry=torch.zeros(rslots, 4, dtype=torch.int32, device=device),
    )
    perm = torch.randperm(slots, generator=g, device=device)[:requests]
    rperm = torch.randperm(rslots, generator=g, device=device)[:requests]
    sbi = perm.to(torch.int32)
    entry = spec.entry  # write position, base, flush flag: views of one entry
    entry[:, 1] = torch.randint(0, ring, (rslots,), generator=g, device=device)
    if not served:
        if requests > 2:
            sbi[2] = -1  # a padding request
        if requests > 1:  # a pending fold with 3 rows of history (lazy layouts)
            entry[rperm[1], 0] = 3
            entry[rperm[1], 2] = 1
    acc = torch.randint(1, 5, (requests,), generator=g, device=device).to(torch.int32)
    a = {
        "spec_state": spec,
        "write_pos": entry[:, 0],
        "cache_base": entry[:, 1],
        "is_flush": entry[:, 2],
        "state_batch_indices": sbi.to(idx_dtypes[0]),
        "replay_indices": rperm.to(idx_dtypes[0]),
        "accept_lens": acc.to(idx_dtypes[1]),
        "last_correct_step_indices": (acc - 1).to(idx_dtypes[1]),
    }
    if track:
        ti = torch.full((requests,), -1, dtype=torch.int32, device=device)
        ts = torch.full((requests,), -1, dtype=torch.int32, device=device)
        ti[0], ts[0] = slots, acc[0] - 1  # a spare slot, the last accepted step
        if requests > 3:
            ti[3], ts[3] = slots + 1, 0  # the other spare slot, the first step
        a["mamba_track_indices"] = ti.to(idx_dtypes[1])
        a["mamba_steps_to_track"] = ts.to(idx_dtypes[1])
    return a


_POOL = (
    "temporal",
    "replayssm_d",
    "replayssm_k",
    "replayssm_g",
    "replayssm_rawv",
    "replayssm_rawk",
)


def _clone(a: dict) -> dict:
    """A deep copy that keeps the layouts: the window cache an overlapping view of
    its buffer, the cursors strided views of one entry tensor."""
    s = a["spec_state"]
    phys, entry = s.phys.clone(), s.entry.clone()
    win = s.intermediate_conv_window[0]
    spec = types.SimpleNamespace(
        **{f: getattr(s, f).clone() for f in _POOL},
        conv=[s.conv[0].clone()],
        intermediate_conv_window=[phys.as_strided(win.shape, win.stride())],
        phys=phys,
        entry=entry,
    )
    out = {n: t.clone() for n, t in a.items() if isinstance(t, torch.Tensor)}
    out.update(
        spec_state=spec,
        write_pos=entry[:, 0],
        cache_base=entry[:, 1],
        is_flush=entry[:, 2],
    )
    return out


def reference_gap() -> str | None:
    """None when SGLang's commit (the check's reference) can serve, else why not: the
    check's cursors are strided views of one entry tensor (MambaPool's layout), which
    SGLang's commit kernels take as ``STRIDE_WP`` / ``STRIDE_CB`` / ``STRIDE_FL``; an
    SGLang without them reads other elements as cursors."""
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as m

    if any("STRIDE_WP" in getattr(k, "arg_names", ()) for k in vars(m).values()):
        return None
    return (
        "SGLang's commit_gdn_replayssm_after_verify takes no cursor strides (STRIDE_WP):"
        " the check needs an SGLang that reads MambaPool's strided cursors"
    )


def _sglang_commit(a: dict) -> None:
    from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as m

    m.commit_gdn_replayssm_after_verify(
        **{n: t for n, t in a.items() if n != "records"},
        fold_every_commit=True,
        null_block_id=-1,
    )


def _ours(a: dict, records: int | None = 4) -> None:
    after_verify(**a, records=records)


def correctness_check(
    requests_list: tuple[int, ...] = (1, 2, 4, 8), verbose: bool = True
) -> bool:
    device = torch.device("cuda")
    ok = True
    i32, i64 = torch.int32, torch.int64
    for requests, track, records, dts in itertools.product(
        requests_list, (True, False), (4, None), ((i32, i32), (i64, i64), (i32, i64))
    ):
        a0 = synthetic(
            requests, device, seed=requests, layers=4, track=track, idx_dtypes=dts
        )
        a, b = _clone(a0), _clone(a0)
        _sglang_commit(a)
        _ours(b, records)
        torch.cuda.synchronize()
        sa, sb = a["spec_state"], b["spec_state"]
        x, y = sa.temporal.float(), sb.temporal.float()
        same = torch.equal(sa.temporal, sb.temporal)
        rel = ((x - y).norm() / x.norm()).item()
        moved_a = (sa.temporal != a0["spec_state"].temporal).flatten(2).any(-1)
        moved_b = (sb.temporal != a0["spec_state"].temporal).flatten(2).any(-1)
        cursors = all(
            torch.equal(a[n], b[n]) for n in ("write_pos", "cache_base", "is_flush")
        )
        conv = torch.equal(sa.conv[0], sb.conv[0])
        conv_moved = int(
            (sa.conv[0] != a0["spec_state"].conv[0]).flatten(2).any(-1).sum()
        )
        good = (
            (same or rel < 1e-4) and torch.equal(moved_a, moved_b) and cursors and conv
        )
        ok &= good
        if verbose:
            print(
                f"B={requests} track={track} records={records} "
                f"idx={str(dts[0])[6:]}/{str(dts[1])[6:]}: checkpoint "
                f"{'bitwise' if same else f'rel {rel:.2e}'} "
                f"(SGLang moved {int(moved_a.sum())} layer-slots), cursors "
                f"{'same' if cursors else 'DIFFER'}, conv {'same' if conv else 'DIFFERS'} "
                f"({conv_moved} layer-slots) {'ok' if good else 'FAIL'}",
                flush=True,
            )
    print(f"q38_gdn_commit check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def benchmark(
    requests_list: tuple[int, ...] = (1, 2, 4, 8), verbose: bool = True
) -> None:
    """SGLang's whole commit (9 launches) vs ours (2) in CUDA graphs, between L2
    flushes; each replay starts from the same pre-commit cursors (a copy in the
    graph: both sides pay it)."""
    device = torch.device("cuda")
    flush = torch.ones(64 << 20, dtype=torch.float32, device=device)  # read-only flush

    def graph_us(fn: Callable[[], object]) -> float:
        fn()  # compile / warm
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        times = []
        for _ in range(20):
            flush.sum()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            graph.replay()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1) * 1000)
        return sorted(times)[len(times) // 2]

    for requests, track in itertools.product(requests_list, ("one", "idle", "none")):
        a0 = synthetic(
            requests, device, seed=7, layers=36, track=track != "none", served=True
        )
        if track == "idle":  # track tensors as served, no request tracking now
            a0["mamba_track_indices"].fill_(-1)
            a0["mamba_steps_to_track"].fill_(-1)
        res = {}
        for name, fn in (("sglang", _sglang_commit), ("q38", _ours)):
            a = _clone(a0)
            pre = {n: a[n].clone() for n in ("write_pos", "cache_base", "is_flush")}

            def step(
                a: dict = a, pre: dict = pre, fn: Callable[[dict], None] = fn
            ) -> None:
                for n, t in pre.items():
                    a[n].copy_(t)
                fn(a)

            res[name] = graph_us(step)
        if verbose:
            print(
                f"COMMIT B={requests} track={track} (36 layers, graph) us: "
                f"sglang {res['sglang']:.1f} q38 {res['q38']:.1f}",
                flush=True,
            )


def main(check_only: bool = False) -> None:
    if (gap := reference_gap()) is not None:
        raise SystemExit(f"q38_gdn_commit check not run: {gap}")
    if not correctness_check():
        raise AssertionError("q38_gdn_commit differs from SGLang's commit")
    if not check_only:
        benchmark()


if __name__ == "__main__":
    main(check_only="--check" in sys.argv)
