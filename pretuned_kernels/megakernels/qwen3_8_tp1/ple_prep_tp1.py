# ruff: noqa: ANN001, ANN201
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1) PLE layout of a target verify in one Helion kernel
(``q38_ple_prep``): SGLang's ``_prepare_ple_batch`` target-verify branch, the
n-gram windows and ids of ``Qwen4ExpNGramEmbedding.compute_ngram_ids`` (the
fused hash) and the n-gram history commit of ``_commit_ple_batch``, which run
as about 26 one-CTA torch launches at the head of the verify graph plus 3 at
its tail. Integer copies, compares and the hash's 64-bit arithmetic only: every
output is bitwise SGLang's.

For request i (R requests of W draft rows, rows p = i W + t):

- lengths[i] = extend_seq_lens[i] (``has_lengths``) or W;
- req_indices[p] = i, token_offsets[p] = t;
- slot = max(slot_in[i], 0); live = lengths[i] != 0 and slot != 0 (and, with
  ``has_locations``, some out_cache_loc of the request's rows nonzero);
  state_indices[i] = live ? slot : 0, valid_rows[i] = live;
- ``stable_rows``: intermediate_state_indices[i] = live ? req_pool_indices[i] : 0
  (int32);
- valid_tokens[p] = t < lengths[i] and live;
- ngram_context[i] = [history[state_indices[i]] (2) | the W tokens, EOS where
  not valid];
- contexts[p] = ngram_context[i, t : t + 3];
- ids[p, h] = mix_h % vocab[h] + offset[h], mix = (c2 m0) ^ (c1' m1) for the 8
  bigram heads, ^ (c0' m2) for the 8 trigram heads (c1' = c1, c0' = EOS where c0
  or c1 is EOS);
- the commit: intermediate_context[row_i, t] = valid ? contexts[p, 1:3] : EOS,
  row_i = intermediate_state_indices[i] (``stable_rows``) or i.
"""

from __future__ import annotations

import contextlib
import sys

import torch

import helion
import helion.language as hl

HEADS = 16  # n-gram lookup heads: 8 bigram + 8 trigram
CTX = 2  # history columns (ngram_size - 1)


def token_at(tokens, i, t, width, length, live, m, shift, eos):
    """[rt, W] the request's token at column t - shift of row t (EOS where that
    token is not valid; any value where t - shift < 0)."""
    tc = t[None, :] - shift
    tok = hl.load(tokens, [i[:, None] * width + tc], extra_mask=m & (tc >= 0))
    ok = (tc < length[:, None]) & live[:, None]
    return torch.where(ok, tok, eos)


@helion.kernel(
    static_shapes=True,
    config=helion.Config(num_warps=4),
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def q38_ple_prep(
    tokens,  # [T] int64: the processed tokens
    lengths_in,  # [R] int: extend_seq_lens (``has_lengths``; any [R] int tensor otherwise)
    slots_in,  # [R] int: the forward's resolved working slots
    locations,  # [T] int64: out_cache_loc (``has_locations``; any [T] tensor otherwise)
    requests,  # [R] int: req_pool_indices (``stable_rows``; any [R] int tensor otherwise)
    history,  # [S, 2] int64: the n-gram pool's context
    multipliers,  # [3] int64
    vocab,  # [16] int64: the heads' vocab sizes
    offsets,  # [16] int64: the heads' offsets
    inter_context,  # [S2, W', 2] int64: the n-gram pool's intermediate context (the commit)
    o_lengths,  # [R] int64
    o_req,  # [T] int64
    o_off,  # [T] int64
    o_valid,  # [T] uint8 (a bool tensor's bytes)
    o_slots,  # [R] int64
    o_vrows,  # [R] uint8
    o_islots,  # [R] int32 (``stable_rows``)
    o_context,  # [R, 2 + W] int64
    o_windows,  # [T, 3] int64
    o_ids,  # [T, 16] int64
    eos: hl.constexpr,
    has_lengths: hl.constexpr,
    has_locations: hl.constexpr,
    stable_rows: hl.constexpr,
) -> None:
    rows = tokens.size(0)
    reqs = slots_in.size(0)
    width = rows // reqs
    history_f = history.view(-1)
    o_context_f = o_context.view(-1)
    o_windows_f = o_windows.view(-1)
    o_ids_f = o_ids.view(-1)
    inter_stride = inter_context.stride(0)
    inter_f = inter_context.view(-1)
    # one program, the batch's requests as one tile (lanes past it would still run the 64-bit hash)
    for rt in hl.tile(reqs, block_size=1 << (reqs - 1).bit_length()):
        i = rt.index
        r_ok = i < reqs
        t = hl.arange(width)
        m = r_ok[:, None] & (t[None, :] < width)
        p = i[:, None] * width + t[None, :]  # [rt, W]
        if has_lengths:
            length = hl.load(lengths_in, [i], extra_mask=r_ok).to(torch.int64)
        else:
            length = i.to(torch.int64) * 0 + width
        hl.store(o_lengths, [i], length, extra_mask=r_ok)
        hl.store(
            o_req, [p], (i[:, None] + t[None, :] * 0).to(torch.int64), extra_mask=m
        )
        hl.store(
            o_off, [p], (t[None, :] + i[:, None] * 0).to(torch.int64), extra_mask=m
        )
        slot = torch.clamp(
            hl.load(slots_in, [i], extra_mask=r_ok).to(torch.int64), min=0
        )
        live = (length != 0) & (slot != 0)
        if has_locations:
            loc = hl.load(locations, [p], extra_mask=m)
            live = live & (torch.sum((loc != 0).to(torch.int32), dim=1) != 0)
        slot = torch.where(live, slot, 0)
        hl.store(o_slots, [i], slot, extra_mask=r_ok)
        hl.store(o_vrows, [i], live.to(torch.uint8), extra_mask=r_ok)
        if stable_rows:
            req = hl.load(requests, [i], extra_mask=r_ok).to(torch.int64)
            hl.store(
                o_islots,
                [i],
                torch.where(live, req, 0).to(torch.int32),
                extra_mask=r_ok,
            )
        h0 = hl.load(history_f, [slot * 2], extra_mask=r_ok)
        h1 = hl.load(history_f, [slot * 2 + 1], extra_mask=r_ok)
        hl.store(o_context_f, [i * (width + 2)], h0, extra_mask=r_ok)
        hl.store(o_context_f, [i * (width + 2) + 1], h1, extra_mask=r_ok)
        # the window of row t: the tokens at t - 2, t - 1, t (the history below 0)
        c2 = token_at(tokens, i, t, width, length, live, m, 0, eos)
        c1 = torch.where(
            t[None, :] >= 1,
            token_at(tokens, i, t, width, length, live, m, 1, eos),
            h1[:, None],
        )
        c0 = torch.where(
            t[None, :] >= 2,
            token_at(tokens, i, t, width, length, live, m, 2, eos),
            torch.where(t[None, :] == 1, h1[:, None], h0[:, None]),
        )
        valid = (t[None, :] < length[:, None]) & live[:, None]
        hl.store(o_valid, [p], valid.to(torch.uint8), extra_mask=m)
        hl.store(
            o_context_f, [i[:, None] * (width + 2) + t[None, :] + 2], c2, extra_mask=m
        )
        hl.store(o_windows_f, [p * 3], c0, extra_mask=m)
        hl.store(o_windows_f, [p * 3 + 1], c1, extra_mask=m)
        hl.store(o_windows_f, [p * 3 + 2], c2, extra_mask=m)
        # the hash (SGLang's fused kernel: the window's last position only)
        prev2 = torch.where((c0 == eos) | (c1 == eos), eos, c0)
        mix2 = (c2 * hl.load(multipliers, [0])) ^ (c1 * hl.load(multipliers, [1]))
        mix3 = mix2 ^ (prev2 * hl.load(multipliers, [2]))
        hh = hl.arange(16)
        mix = torch.where(hh[None, None, :] < 8, mix2[:, :, None], mix3[:, :, None])
        ids = (
            mix % hl.load(vocab, [hh])[None, None, :]
            + hl.load(offsets, [hh])[None, None, :]
        )
        hl.store(
            o_ids_f,
            [p[:, :, None] * 16 + hh[None, None, :]],
            ids,
            extra_mask=m[:, :, None],
        )
        # the commit: each step window's last 2 tokens
        if stable_rows:
            dst = torch.where(live, req, 0)
        else:
            dst = i.to(torch.int64)
        ic = dst[:, None] * inter_stride + t[None, :] * 2
        hl.store(inter_f, [ic], torch.where(valid, c1, eos), extra_mask=m)
        hl.store(inter_f, [ic + 1], torch.where(valid, c2, eos), extra_mask=m)


def outputs(rows: int, reqs: int, width: int, device) -> dict:
    """Fresh output tensors (graph-captured once per shape)."""
    i64 = torch.int64
    return {
        "lengths": torch.empty(reqs, dtype=i64, device=device),
        "req_indices": torch.empty(rows, dtype=i64, device=device),
        "token_offsets": torch.empty(rows, dtype=i64, device=device),
        "valid_tokens": torch.empty(rows, dtype=torch.bool, device=device),
        "state_indices": torch.empty(reqs, dtype=i64, device=device),
        "valid_rows": torch.empty(reqs, dtype=torch.bool, device=device),
        "intermediate_state_indices": torch.empty(
            reqs, dtype=torch.int32, device=device
        ),
        "ngram_context": torch.empty(reqs, CTX + width, dtype=i64, device=device),
        "contexts": torch.empty(rows, CTX + 1, dtype=i64, device=device),
        "ngram_ids": torch.empty(rows, HEADS, dtype=i64, device=device),
    }


def run(
    tokens,
    lengths,
    slots,
    locations,
    requests,
    history,
    multipliers,
    vocab,
    offsets,
    inter_context,
    eos,
    stable_rows,
    stream=None,
):
    """One launch; returns ``outputs`` filled (and the commit written). The outputs
    are allocated on the current stream; with ``stream`` the launch goes there
    (the caller orders its inputs and consumers)."""
    rows, reqs = tokens.numel(), slots.numel()
    out = outputs(rows, reqs, rows // reqs, tokens.device)
    with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
        _launch(
            tokens,
            lengths,
            slots,
            locations,
            requests,
            history,
            multipliers,
            vocab,
            offsets,
            inter_context,
            eos,
            stable_rows,
            out,
        )
    return out


def _launch(
    tokens,
    lengths,
    slots,
    locations,
    requests,
    history,
    multipliers,
    vocab,
    offsets,
    inter_context,
    eos,
    stable_rows,
    out,
) -> None:
    q38_ple_prep(
        tokens,
        lengths if lengths is not None else slots,
        slots,
        locations if locations is not None else tokens,
        requests if requests is not None else slots,
        history,
        multipliers,
        vocab,
        offsets,
        inter_context,
        out["lengths"],
        out["req_indices"],
        out["token_offsets"],
        out["valid_tokens"].view(torch.uint8),
        out["state_indices"],
        out["valid_rows"].view(torch.uint8),
        out["intermediate_state_indices"],
        out["ngram_context"],
        out["contexts"],
        out["ngram_ids"],
        int(eos),
        lengths is not None,
        locations is not None,
        bool(stable_rows),
    )


# ---------------------------------------------------------------- check


def reference(
    tokens,
    lengths,
    slots,
    locations,
    requests,
    history,
    multipliers,
    vocab,
    offsets,
    inter_context,
    eos,
    stable_rows,
):
    """SGLang's torch ops (``_prepare_ple_batch``'s target-verify branch,
    ``compute_ngram_ids``' unfold + index, the fused hash's formula,
    ``_commit_ple_batch``'s verify branch), transcribed."""
    processed = tokens.numel()
    n = slots.numel()
    W = processed // n
    positions = torch.arange(processed, device=tokens.device, dtype=torch.long)
    lens = (
        lengths[:n].long()
        if lengths is not None
        else torch.full((n,), W, dtype=torch.long, device=tokens.device)
    )
    req_indices = torch.div(positions, W, rounding_mode="floor")
    token_offsets = positions - req_indices * W
    state_indices = slots.long().clamp(min=0)
    valid_rows = lens.ne(0) & state_indices.ne(0)
    if locations is not None:
        valid_rows = valid_rows & locations[:processed].reshape(n, W).ne(0).any(dim=1)
    state_indices = torch.where(valid_rows, state_indices, 0)
    valid_tokens = (
        token_offsets < lens.index_select(0, req_indices)
    ) & valid_rows.index_select(0, req_indices)
    isi = (
        torch.where(valid_rows, requests[:n], 0).to(torch.int32)
        if stable_rows
        else None
    )
    padded = tokens.new_full((n, W), eos)
    padded[req_indices, token_offsets] = torch.where(
        valid_tokens, tokens, tokens.new_full((), eos)
    )
    hist = history.index_select(0, state_indices)
    ctx = torch.cat([hist, padded], dim=1)
    contexts = ctx.unfold(1, 3, 1)[req_indices, token_offsets].to(torch.long)
    t0, t1, t2 = contexts[:, 0], contexts[:, 1], contexts[:, 2]
    prev1 = torch.where(t1 == eos, eos, t1)
    prev2 = torch.where((t0 == eos) | (t1 == eos), eos, t0)
    mixed = (t2 * multipliers[0]) ^ (prev1 * multipliers[1])
    mixed3 = mixed ^ (prev2 * multipliers[2])
    head = torch.arange(HEADS, device=tokens.device)
    mix = torch.where(head[None, :] < HEADS // 2, mixed[:, None], mixed3[:, None])
    ids = torch.remainder(mix, vocab[None, :]) + offsets[None, :]
    inter = inter_context.clone()
    step = ctx.unfold(1, CTX, 1)[:, 1:]
    vs = valid_tokens.reshape(n, W)
    val = torch.where(vs.unsqueeze(-1), step, torch.full_like(step, eos))
    if isi is None:
        inter[:n, :W] = val
    else:
        inter[isi.long(), :W] = val
    return {
        "lengths": lens,
        "req_indices": req_indices,
        "token_offsets": token_offsets,
        "valid_tokens": valid_tokens,
        "state_indices": state_indices,
        "valid_rows": valid_rows,
        "intermediate_state_indices": isi,
        "ngram_context": ctx,
        "contexts": contexts,
        "ngram_ids": ids,
    }, inter


def correctness_check(verbose: bool = True) -> bool:
    """Bitwise against ``reference`` on random batches: 1..32 requests, with and
    without lengths / locations / stable rows, padding slots and EOS tokens."""
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    eos = 248044
    mult = torch.tensor(
        [1234567891, 2233445577, 987654321123], dtype=torch.long, device=dev
    )
    vocab = torch.tensor(
        [2500003 + 6 * h for h in range(HEADS)], dtype=torch.long, device=dev
    )
    offs = torch.cumsum(vocab, 0) - vocab
    ok = True
    for n in (1, 2, 3, 4, 8, 16, 32):
        for has_len, has_loc, stable in (
            (False, True, False),
            (True, True, True),
            (False, False, False),
            (True, False, True),
        ):
            W, S = 4, 64
            tokens = torch.randint(0, 248320, (n * W,), generator=g, device=dev)
            tokens[torch.rand(n * W, generator=g, device=dev) < 0.15] = eos
            lengths = (
                torch.randint(0, W + 1, (n,), generator=g, device=dev).to(torch.int32)
                if has_len
                else None
            )
            slots = torch.randint(-1, S, (n,), generator=g, device=dev).to(torch.int32)
            locs = (
                torch.randint(0, 3, (n * W,), generator=g, device=dev)
                if has_loc
                else None
            )
            # request rows are distinct (the request pool's); row 0 is the padding row
            reqs = (
                (torch.randperm(S - 1, generator=g, device=dev)[:n] + 1).to(torch.int32)
                if stable
                else None
            )
            history = torch.randint(0, 248320, (S, 2), generator=g, device=dev)
            history[torch.rand(S, 2, generator=g, device=dev) < 0.2] = eos
            inter = torch.randint(0, 9, (S, W, 2), generator=g, device=dev)
            ref, inter_ref = reference(
                tokens,
                lengths,
                slots,
                locs,
                reqs,
                history,
                mult,
                vocab,
                offs,
                inter,
                eos,
                stable,
            )
            got = run(
                tokens,
                lengths,
                slots,
                locs,
                reqs,
                history,
                mult,
                vocab,
                offs,
                inter,
                eos,
                stable,
            )
            bad = [
                k
                for k, v in ref.items()
                if v is not None and not torch.equal(v, got[k])
            ]
            # (padding rows all write row 0 of the stable rows: its value is unobservable, any writer may land)
            lo = 1 if stable else 0
            if not torch.equal(inter[lo:], inter_ref[lo:]):
                bad.append("commit")
            ok &= not bad
            if verbose and bad:
                print(
                    f"n={n} len={has_len} loc={has_loc} stable={stable}: DIFFERS {bad}",
                    flush=True,
                )
    print(f"q38_ple_prep check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def benchmark() -> None:
    """us per launch in a CUDA graph (n = 1 / 2 / 4 / 8 requests)."""
    dev = torch.device("cuda")
    from pretuned_kernels.megakernels.qwen3_8_tp1 import hc_tp1

    eos = 248044
    mult = torch.ones(3, dtype=torch.long, device=dev)
    vocab = torch.full((HEADS,), 2500003, dtype=torch.long, device=dev)
    offs = torch.zeros(HEADS, dtype=torch.long, device=dev)
    for n in (1, 2, 4, 8):
        tokens = torch.randint(0, 248320, (n * 4,), device=dev)
        slots = torch.arange(1, n + 1, device=dev, dtype=torch.int32)
        locs = torch.arange(1, 4 * n + 1, device=dev)
        history = torch.zeros(64, 2, dtype=torch.long, device=dev)
        inter = torch.zeros(64, 4, 2, dtype=torch.long, device=dev)
        med, mn = hc_tp1.graph_time(
            lambda t=tokens, s=slots, lc=locs, h=history, i=inter: run(
                t, None, s, lc, None, h, mult, vocab, offs, i, eos, False
            ),
            1,
            20,
        )
        print(
            f"KERNEL q38_ple_prep n={n} us/launch med {med:.2f} min {mn:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    if not correctness_check():
        raise AssertionError("q38_ple_prep differs from SGLang's ops")
    if "--check" not in sys.argv:
        benchmark()
