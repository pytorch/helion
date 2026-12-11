# ruff: noqa: ANN001, ANN201
# pyrefly: ignore-errors
"""Qwen3.8-Flash-Next (TP1) MTP draft glue as Helion launches.

``q38_mtp_lookup``: a draft decode step's reuse of the draft extend's QSA selection
(SGLang ``QSAMTPSharedSparseIndices.lookup``: 13 PyTorch launches, ~45 us on the draft
step's indexer stream, ~33 us of it past the QKV projection it overlaps). Per request
(row ``rows[b]`` of the layer's state):

    out[j] = sel[j]                                   j < c   (c = #{sel[:F] >= 0})
             base + t if base + t <= pos else -1      j = c + t, 0 <= t < tail
             -1                                       else, j >= F
             sel[j]                                   else

with ``sel`` the captured row (width W = F + tail), ``base`` its captured length and
``pos`` the request's logical position (SGLang's expressions: ``out = indices[rows];
out[:, F:] = -1; out.scatter_(1, c + t, where(valid, tail, -1))``): bit-identical.

``main()`` checks every kernel against SGLang's torch expressions (bitwise) and times
them::

    PYTHONPATH=. python pretuned_kernels/megakernels/qwen3_8_tp1/draft_tp1.py [--check]
"""

from __future__ import annotations

import sys

import torch

import helion
import helion.language as hl

LOOKUP_BLOCK = 1024


@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=[1, LOOKUP_BLOCK, LOOKUP_BLOCK], num_warps=4),
)
def q38_mtp_lookup(
    sel, cap_len, rows, pos, out, tail: hl.constexpr, pos_is_len: hl.constexpr
):
    """``out`` [B, W] int32 from the layer's captured rows ``sel`` [R, W] int32 and
    lengths ``cap_len`` [R] int32 at ``rows`` [B]; ``pos`` [B]: the logical positions
    (``pos_is_len``: sequence lengths, the position + 1)."""
    width = sel.size(1)
    frozen = width - tail
    for tb in hl.tile(rows.size(0)):
        r = rows[tb]
        base = hl.load(cap_len, [r]).to(torch.int64)
        p = pos[tb].to(torch.int64)
        if pos_is_len:
            p = p - 1
        cnt = hl.zeros([tb], dtype=torch.int64)
        for tf in hl.tile(frozen):
            v = hl.load(sel, [r[:, None], tf.index[None, :]])
            cnt = cnt + torch.sum((v >= 0).to(torch.int64), dim=1)
        for tw in hl.tile(width):
            j = tw.index[None, :].to(torch.int64)
            v = hl.load(sel, [r[:, None], tw.index[None, :]]).to(torch.int64)
            t = j - cnt[:, None]
            tv = base[:, None] + t
            in_tail = (t >= 0) & (t < tail)
            keep = torch.where(j >= frozen, -1, v)
            out[tb, tw] = torch.where(
                in_tail, torch.where(tv <= p[:, None], tv, -1), keep
            ).to(torch.int32)
    return out


def lookup(
    indices, captured_len, slot: int, rows, pos, tail: int, pos_is_len: bool
) -> torch.Tensor:
    """SGLang's ``QSAMTPSharedSparseIndices.lookup`` for layer slot ``slot`` (``pos_is_len``:
    ``pos`` holds sequence lengths, as ``get_seqlens_expanded()``)."""
    out = torch.empty(
        rows.numel(), indices.size(2), dtype=indices.dtype, device=indices.device
    )
    q38_mtp_lookup(indices[slot], captured_len[slot], rows, pos, out, tail, pos_is_len)
    return out


MAX_CAPTURE_REQUESTS = 256  # (lanes of the requests' prefix sum)


@helion.kernel(
    static_shapes=True, config=helion.Config(block_sizes=[1, LOOKUP_BLOCK], num_warps=4)
)
def q38_mtp_capture(
    topk,
    ext_lens,
    accept,
    req_pool,
    seqlens,
    t2b,
    sel,
    cap_len,
    front: hl.constexpr,
    has_accept: hl.constexpr,
    trash: hl.constexpr,
):
    """A draft extend's seed capture (SGLang ``_capture_mtp_sparse_indices_from_extend_lens``
    + ``QSAMTPSharedSparseIndices.capture``) for the layer's state ``sel`` [R, W] /
    ``cap_len`` [R]: request b's anchor row a (its last accepted row of ``topk`` [N, Wt]);
    row (lens > 0 and pool row > 0 ? pool row : ``trash``) of ``sel[:, :Wt]`` = topk[a],
    of ``cap_len`` = seqlens[t2b[a]]. ``ext_lens`` / ``accept`` / ``req_pool``: [bs]."""
    bs = ext_lens.size(0)
    n = topk.size(0)
    width = topk.size(1)
    for tb in hl.tile(bs):
        lane = hl.arange(256)
        lens_all = hl.load(ext_lens, [lane], extra_mask=lane < bs).to(torch.int64)
        lens_b = ext_lens[tb].to(torch.int64)
        block_end = (
            torch.sum(
                torch.where(lane[None, :] <= tb.index[:, None], lens_all[None, :], 0),
                dim=1,
            )
            - 1
        )
        if has_accept:
            anchor = block_end - (lens_b - front - accept[tb].to(torch.int64))
        else:
            anchor = block_end
        anchor = torch.clamp(anchor, min=0, max=n - 1)
        rp = req_pool[tb].to(torch.int64)
        row = torch.where((lens_b > 0) & (rp > 0), rp, trash)
        tok = hl.load(t2b, [anchor]).to(torch.int64)
        hl.store(cap_len, [row], hl.load(seqlens, [tok]).to(cap_len.dtype))
        for tw in hl.tile(width):
            v = hl.load(topk, [anchor[:, None], tw.index[None, :]])
            hl.store(sel, [row[:, None], tw.index[None, :]], v.to(sel.dtype))


def capture(
    topk,
    ext_lens,
    accept,
    front: int,
    req_pool,
    seqlens,
    t2b,
    indices,
    captured_len,
    slot: int,
    trash: int,
):
    """SGLang's draft-extend seed capture of layer slot ``slot`` (``accept`` None: no
    accept counts); ``ext_lens`` / ``accept`` / ``req_pool``: the batch's ``bs`` rows."""
    assert ext_lens.numel() <= MAX_CAPTURE_REQUESTS
    acc = accept if accept is not None else ext_lens
    q38_mtp_capture(
        topk,
        ext_lens,
        acc,
        req_pool,
        seqlens,
        t2b,
        indices[slot],
        captured_len[slot],
        int(front),
        accept is not None,
        int(trash),
    )


@helion.kernel(
    static_shapes=True, config=helion.Config(block_sizes=[1, LOOKUP_BLOCK], num_warps=4)
)
def q38_mtp_capture_blocks(
    blocks,
    comp_lens,
    row_len,
    lpos,
    ext_lens,
    accept,
    req_pool,
    sel,
    cap_len,
    front: hl.constexpr,
    has_accept: hl.constexpr,
    trash: hl.constexpr,
    ratio: hl.constexpr,
):
    """``q38_mtp_capture`` on the block-level selection of a megakernel's top-k (``blocks``
    [N, K] groups, read only on rows with more than K groups; a row with at most K takes
    all of them, as SGLang's ``fast_topk``) instead of SGLang's expanded token rows: the
    anchor row a's expansion (SGLang ``expand_qsa_block_indices``, valid entries first)
    goes straight to the state, ``sel[row, :ratio K + ratio - 1]`` =

        groups[j // ratio] * ratio + j % ratio      j < E = ratio min(n, K)
        tail0 + j - E                               E <= j < E + tail count
        -1                                          else

    with n = ``comp_lens[a]``, tail0 = (p + 1) // ratio * ratio, p = ``lpos[a]`` (the
    logical position), the tail count min(p + 1, ``row_len[a]``) - tail0 (>= 0); and
    ``cap_len[row]`` = ``row_len[a]``. Exact for selections listing distinct groups below
    n and -1 only past their picks (SGLang's ``fast_topk``, the QSA chain's top-512)."""
    bs = ext_lens.size(0)
    n_rows = blocks.size(0)
    btopk = blocks.size(1)
    width = btopk * ratio + ratio - 1
    for tb in hl.tile(bs):
        lane = hl.arange(256)
        lens_all = hl.load(ext_lens, [lane], extra_mask=lane < bs).to(torch.int64)
        lens_b = ext_lens[tb].to(torch.int64)
        block_end = (
            torch.sum(
                torch.where(lane[None, :] <= tb.index[:, None], lens_all[None, :], 0),
                dim=1,
            )
            - 1
        )
        if has_accept:
            anchor = block_end - (lens_b - front - accept[tb].to(torch.int64))
        else:
            anchor = block_end
        anchor = torch.clamp(anchor, min=0, max=n_rows - 1)
        rp = req_pool[tb].to(torch.int64)
        row = torch.where((lens_b > 0) & (rp > 0), rp, trash)
        length = hl.load(row_len, [anchor]).to(torch.int64)
        hl.store(cap_len, [row], length.to(cap_len.dtype))
        groups = hl.load(comp_lens, [anchor]).to(torch.int64)
        dense = groups <= btopk
        expanded = torch.minimum(groups, groups * 0 + btopk) * ratio
        visible = hl.load(lpos, [anchor]).to(torch.int64) + 1
        tail0 = visible // ratio * ratio
        tail_n = torch.clamp(torch.minimum(visible, length) - tail0, min=0)
        for tw in hl.tile(width):
            j = tw.index[None, :].to(torch.int64)
            g = hl.load(
                blocks,
                [anchor[:, None], torch.clamp(j // ratio, max=btopk - 1)],
                extra_mask=(~dense)[:, None] & (j < expanded[:, None]),
            ).to(torch.int64)
            g = torch.where(dense[:, None], j // ratio, g)
            tok = torch.where(
                j < expanded[:, None],
                g * ratio + j % ratio,
                torch.where(
                    j < (expanded + tail_n)[:, None],
                    tail0[:, None] + j - expanded[:, None],
                    -1,
                ),
            )
            hl.store(sel, [row[:, None], tw.index[None, :]], tok.to(sel.dtype))


def capture_blocks(
    blocks,
    comp_lens,
    row_len,
    lpos,
    ext_lens,
    accept,
    front: int,
    req_pool,
    indices,
    captured_len,
    slot: int,
    trash: int,
    ratio: int = 4,
):
    """SGLang's draft-extend seed capture of layer slot ``slot`` from a block-level selection
    (``q38_mtp_capture_blocks``); ``ext_lens`` / ``accept`` / ``req_pool``: the batch's rows."""
    assert ext_lens.numel() <= MAX_CAPTURE_REQUESTS
    assert blocks.size(1) * ratio + ratio - 1 <= indices.size(2)
    acc = accept if accept is not None else ext_lens
    q38_mtp_capture_blocks(
        blocks,
        comp_lens,
        row_len,
        lpos,
        ext_lens,
        acc,
        req_pool,
        indices[slot],
        captured_len[slot],
        int(front),
        accept is not None,
        int(trash),
        int(ratio),
    )


TOPK1_BLOCK = 8192  # SGLang's _DRAFT_TOPK1_BLOCK: the partial argmax's split


@helion.kernel(
    static_shapes=True,
    config=helion.Config(block_sizes=[1], num_warps=4),
    ignore_warnings=[helion.exc.FastMathUnused],
)
def q38_draft_finalize(
    pvals,
    pidx,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    mrope,
    weight,
    emb,
    column: hl.constexpr,
    has_mrope: hl.constexpr,
    embed: hl.constexpr,
):
    """A draft step's top-1 finalize on SGLang's partial argmax (``pvals`` / ``pidx``
    [B, S]): ``topk_index`` [B, 1] = the row's argmax (the first split holding the
    maximum, as SGLang's finalize), ``topk_p`` = 1, ``draft_tokens[:, column]`` = it,
    ``positions`` + 1 (``pidx`` flat [B * S]); with ``has_mrope`` the M-RoPE positions ``mrope`` [3, B] + 1; with
    ``embed`` the next step's input embedding ``emb`` [B, H] = ``weight`` [V, H] row."""
    splits = pvals.size(1)
    hidden = weight.size(1)
    for tb in hl.tile(pvals.size(0)):
        lane = hl.arange(64)
        v = hl.load(
            pvals,
            [tb.index[:, None], lane[None, :]],
            extra_mask=(lane < splits)[None, :],
        )
        v = torch.where((lane < splits)[None, :], v, float("-inf"))
        mx = torch.amax(v, dim=1)
        first = torch.amin(torch.where(v == mx[:, None], lane[None, :], 64), dim=1)
        idx = hl.load(pidx, [tb.index * splits + first]).to(torch.int64)
        topk_index[tb, 0] = idx
        topk_p[tb, 0] = hl.full([tb], 1.0, dtype=torch.float32)
        draft_tokens[tb, column] = idx
        positions[tb] = positions[tb] + 1
        if has_mrope:
            for m in range(3):
                mrope[m, tb] = mrope[m, tb] + 1
        if embed:
            for th in hl.tile(hidden, block_size=1024):
                emb[tb, th] = hl.load(weight, [idx[:, None], th.index[None, :]])


def partial_argmax(logits):
    """SGLang's ``_draft_topk1_partial_argmax_kernel`` (its Triton kernel, as
    ``draft_topk1_postprocess`` launches it): (values [B, S] FP32, indices [B, S] int32)."""
    from sglang.kernels.ops.speculative.topk1 import _draft_topk1_partial_argmax_kernel

    bs, vocab = logits.shape
    splits = -(-vocab // TOPK1_BLOCK)
    pv = torch.empty((bs, splits), dtype=torch.float32, device=logits.device)
    pi = torch.empty((bs, splits), dtype=torch.int32, device=logits.device)
    _draft_topk1_partial_argmax_kernel[(bs, splits)](
        logits, pv, pi, logits.stride(0), vocab, splits, BLOCK=TOPK1_BLOCK, num_warps=8
    )
    return pv, pi


def finalize(logits, positions, draft_tokens, column: int, mrope, weight, emb):
    """SGLang's ``draft_topk1_postprocess(logits, positions, draft_tokens, column)``, the
    M-RoPE positions' + 1 (``mrope`` given) and the next step's embedding gather (``emb``
    given) as the partial argmax + one launch. Returns (topk_p, topk_index)."""
    bs = logits.shape[0]
    pv, pi = partial_argmax(logits)
    assert pv.shape[1] <= 64
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=logits.device)
    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=logits.device)
    q38_draft_finalize(
        pv,
        pi.view(-1),
        topk_p,
        topk_index,
        positions,
        draft_tokens,
        mrope if mrope is not None else positions.new_empty(3, bs),
        weight,
        emb if emb is not None else weight[:bs],
        int(column),
        mrope is not None,
        emb is not None,
    )
    return topk_p, topk_index


# ---------------------------------------------------------------- check


def lookup_reference(indices, captured_len, slot, rows, pos, tail, pos_is_len):
    """SGLang's ``QSAMTPSharedSparseIndices.lookup`` (and ``lookup_mtp_sparse_indices``'
    ``seqlens - 1``), transcribed."""
    if pos_is_len:
        pos = pos - 1
    rows = rows.to(torch.long)
    out = indices[slot, rows]
    frozen_width = out.shape[1] - tail
    base = captured_len[slot, rows].to(torch.int64)
    offs = torch.arange(tail, device=indices.device)
    tl_ = base.unsqueeze(1) + offs.unsqueeze(0)
    valid = tl_ <= pos.to(torch.int64).unsqueeze(1)
    frozen_count = (out[:, :frozen_width] >= 0).sum(dim=1, keepdim=True)
    out[:, frozen_width:] = -1
    out.scatter_(
        1, frozen_count + offs.unsqueeze(0), torch.where(valid, tl_, -1).to(out.dtype)
    )
    return out


def capture_reference(
    topk,
    ext_lens,
    accept,
    front,
    req_pool,
    seqlens,
    t2b,
    indices,
    captured_len,
    slot,
    trash,
):
    """SGLang's ``_capture_mtp_sparse_indices_from_extend_lens`` + ``capture``, transcribed."""
    lens = ext_lens.long()
    block_ends = lens.cumsum(0) - 1
    if accept is not None:
        anchor = block_ends - (lens - front - accept.long())
    else:
        anchor = block_ends
    anchor = anchor.clamp(min=0, max=topk.shape[0] - 1)
    rp = req_pool.long()
    rows = torch.where((lens > 0) & (rp > 0), rp, trash)
    caplens = seqlens.index_select(0, t2b.long())[anchor]
    indices[slot, :, : topk.shape[1]].index_copy_(
        0, rows, topk.index_select(0, anchor).to(indices.dtype)
    )
    captured_len[slot].index_copy_(0, rows, caplens.to(torch.int32))


def _lookup_case(n, layers, reqs, frozen, tail, seed, dev) -> tuple:
    g = torch.Generator(device=dev).manual_seed(seed)
    width = frozen + tail
    indices = torch.full((layers, reqs + 1, width), -1, dtype=torch.int32, device=dev)
    counts = torch.randint(0, frozen + 1, (layers, reqs + 1), generator=g, device=dev)
    counts[:, 0] = 1
    counts[0, 1] = frozen  # a full selection
    counts[0, 2] = 0  # an empty one
    for li in range(layers):
        for r in range(reqs + 1):
            c = int(counts[li, r])
            indices[li, r, :c] = torch.randint(
                0, 262144, (c,), generator=g, device=dev, dtype=torch.int32
            )  # (token slots of contexts up to 256K)
    indices[:, :, frozen:] = torch.randint(
        -5, 9, (layers, reqs + 1, tail), generator=g, device=dev, dtype=torch.int32
    )
    cap = torch.randint(
        1, 200000, (layers, reqs + 1), generator=g, device=dev, dtype=torch.int32
    )
    rows = torch.randperm(reqs, generator=g, device=dev)[:n].to(torch.int64) + 1
    rows[0] = reqs  # the trash row
    base = cap[0, rows].to(torch.int64)
    pos = base + torch.randint(-2, tail + 2, (n,), generator=g, device=dev)
    return indices, cap, rows, pos


def correctness_check(verbose: bool = True) -> bool:
    dev = torch.device("cuda")
    ok = True
    for n in (1, 2, 4, 8, 16, 32):
        for pos_is_len in (False, True):
            for frozen, tail in ((2051, 4), (64, 3)):
                indices, cap, rows, pos = _lookup_case(
                    n, 2, 64, frozen, tail, n * 7 + frozen, dev
                )
                for slot in (0, 1):
                    p = pos.to(torch.int32) if pos_is_len else pos
                    got = lookup(indices, cap, slot, rows, p, tail, pos_is_len)
                    ref = lookup_reference(
                        indices.clone(), cap, slot, rows, p, tail, pos_is_len
                    )
                    same = torch.equal(got, ref)
                    ok &= same
                    if verbose and not same:
                        bad = (got != ref).nonzero()[:5].tolist()
                        print(
                            f"lookup n={n} len={pos_is_len} W={frozen}+{tail} slot={slot} DIFFERS at {bad}",
                            flush=True,
                        )
    print(f"q38_mtp_lookup check {'PASS' if ok else 'FAIL'}", flush=True)
    ok_c = True
    g = torch.Generator(device=dev).manual_seed(5)
    for bs in (1, 2, 4, 8, 32):
        for has_acc in (True, False):
            front = 1
            lens = torch.randint(
                1, 6, (bs,), generator=g, device=dev, dtype=torch.int32
            )
            lens[bs // 2] = 0  # a request with no rows -> the trash row
            acc = torch.minimum(
                torch.randint(0, 5, (bs,), generator=g, device=dev, dtype=torch.int32),
                (lens - front).clamp(min=0),
            )
            n = int(lens.sum()) + 3
            reqs = 64
            pool = (
                torch.randperm(reqs - 1, generator=g, device=dev)[:bs].to(torch.int64)
                + 1
            )
            if bs > 2:
                pool[1] = 0  # a padding request
            t2b = torch.randint(0, bs, (n,), generator=g, device=dev, dtype=torch.int32)
            seqlens = torch.randint(
                1, 200000, (bs,), generator=g, device=dev, dtype=torch.int32
            )
            topk = torch.randint(
                -1, 262144, (n, 2051), generator=g, device=dev, dtype=torch.int32
            )
            ind0 = torch.randint(
                -1, 9, (2, reqs + 1, 2055), generator=g, device=dev, dtype=torch.int32
            )
            cap0 = torch.randint(
                1, 9, (2, reqs + 1), generator=g, device=dev, dtype=torch.int32
            )
            a_ind, a_cap, r_ind, r_cap = (
                ind0.clone(),
                cap0.clone(),
                ind0.clone(),
                cap0.clone(),
            )
            a = acc if has_acc else None
            capture(topk, lens, a, front, pool, seqlens, t2b, a_ind, a_cap, 1, reqs)
            capture_reference(
                topk, lens, a, front, pool, seqlens, t2b, r_ind, r_cap, 1, reqs
            )
            # the trash row's content is unspecified when several requests write it (SGLang's index_copy_ too)
            same = torch.equal(a_ind[:, :reqs], r_ind[:, :reqs]) and torch.equal(
                a_cap[:, :reqs], r_cap[:, :reqs]
            )
            same &= torch.equal(a_ind[0], ind0[0]) and torch.equal(a_cap[0], cap0[0])
            ok_c &= same
            if verbose and not same:
                print(f"capture bs={bs} accept={has_acc} DIFFERS", flush=True)
    print(f"q38_mtp_capture check {'PASS' if ok_c else 'FAIL'}", flush=True)
    ok_b = capture_blocks_check(g, dev, verbose)
    ok_f = True
    from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess

    weight = torch.randn(248320, 2560, generator=g, device=dev).to(torch.bfloat16)
    for bs in (1, 2, 4, 8, 32):
        for column, embed in ((1, True), (2, False)):
            logits = torch.randn(bs, 248320, generator=g, device=dev).to(torch.bfloat16)
            logits[0, 1000] = 30.0
            logits[0, 200000] = 30.0  # a tie across splits: the first wins
            if bs > 1:
                logits[1, 5] = float("nan")
            pos = torch.randint(0, 9000, (bs,), generator=g, device=dev)
            mrope = torch.randint(0, 9000, (3, bs), generator=g, device=dev)
            dt = torch.randint(0, 9, (bs, 3), generator=g, device=dev)
            p1, m1, d1 = pos.clone(), mrope.clone(), dt.clone()
            emb = torch.empty(bs, 2560, dtype=torch.bfloat16, device=dev)
            tp, ti = finalize(
                logits, p1, d1, column, m1, weight, emb if embed else None
            )
            p2, m2, d2 = pos.clone(), mrope.clone(), dt.clone()
            rp, ri = draft_topk1_postprocess(logits.float(), p2, d2, column)
            m2 += 1
            same = (
                torch.equal(tp, rp)
                and torch.equal(ti, ri)
                and torch.equal(p1, p2)
                and torch.equal(m1, m2)
                and torch.equal(d1, d2)
            )
            if embed:
                same &= torch.equal(
                    emb, torch.nn.functional.embedding(ri.flatten(), weight)
                )
            ok_f &= same
            if verbose and not same:
                print(f"finalize bs={bs} column={column} DIFFERS", flush=True)
    print(f"q38_draft_finalize check {'PASS' if ok_f else 'FAIL'}", flush=True)
    return ok and ok_c and ok_b and ok_f


def capture_blocks_check(g, dev, verbose: bool) -> bool:
    """``capture_blocks`` vs SGLang's expansion (``torch_expand_qsa_block_indices`` of the
    ``fast_topk``-form groups) + capture: draft-extend windows of 4 rows per request
    (rows of length prefix + 1 .. prefix + 4), short (<= 512 groups: the megakernel's
    groups unread, garbage here) and long (> 512: 512 distinct picks) requests."""
    from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices

    ok = True
    reqs = 64
    for bs in (1, 2, 4, 8):
        for has_acc in (True, False):
            n = 4 * bs
            prefix = torch.randint(0, 9000, (bs,), generator=g, device=dev)
            prefix[0] = 5  # a tiny request
            if bs > 1:
                prefix[1] = 2044  # crosses 512 groups inside the window
            if bs > 2:
                prefix[2] = 131070  # long contexts: 128K, 200K
            if bs > 3:
                prefix[3] = 199995
            row_len = (
                (prefix[:, None] + torch.arange(1, 5, device=dev)[None, :])
                .flatten()
                .to(torch.int32)
            )
            comp = (row_len // 4).to(torch.int32)
            lpos = row_len.to(torch.int64) - 1
            ref_blocks = torch.full((n, 512), -1, dtype=torch.int32, device=dev)
            blocks = torch.randint(
                -1, 99999, (n, 512), generator=g, device=dev, dtype=torch.int32
            )  # garbage
            for r in range(n):
                c = int(comp[r])
                if c <= 512:
                    ref_blocks[r, :c] = torch.arange(c, device=dev, dtype=torch.int32)
                else:
                    pick = torch.randperm(c, generator=g, device=dev)[:512].to(
                        torch.int32
                    )
                    ref_blocks[r] = pick
                    blocks[r] = pick
            tokens = torch_expand_qsa_block_indices(ref_blocks, lpos, row_len, 4, 2048)
            lens = torch.full((bs,), 4, dtype=torch.int32, device=dev)
            acc = torch.randint(1, 5, (bs,), generator=g, device=dev, dtype=torch.int32)
            pool = (
                torch.randperm(reqs - 1, generator=g, device=dev)[:bs].to(torch.int64)
                + 1
            )
            if bs > 2:
                pool[2] = 0  # a padding request
            t2b = torch.arange(n, device=dev, dtype=torch.int32)
            ind0 = torch.randint(
                -1, 9, (2, reqs + 1, 2054), generator=g, device=dev, dtype=torch.int32
            )
            cap0 = torch.randint(
                1, 9, (2, reqs + 1), generator=g, device=dev, dtype=torch.int32
            )
            a_ind, a_cap, r_ind, r_cap = (
                ind0.clone(),
                cap0.clone(),
                ind0.clone(),
                cap0.clone(),
            )
            a = acc if has_acc else None
            capture_blocks(
                blocks, comp, row_len, lpos, lens, a, 0, pool, a_ind, a_cap, 1, reqs
            )
            capture_reference(
                tokens, lens, a, 0, pool, row_len, t2b, r_ind, r_cap, 1, reqs
            )
            same = torch.equal(a_ind[:, :reqs], r_ind[:, :reqs]) and torch.equal(
                a_cap[:, :reqs], r_cap[:, :reqs]
            )
            same &= torch.equal(a_ind[:, :, 2051:], ind0[:, :, 2051:])
            ok &= same
            if verbose and not same:
                print(f"capture_blocks bs={bs} accept={has_acc} DIFFERS", flush=True)
    print(f"q38_mtp_capture_blocks check {'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def benchmark() -> None:
    from pretuned_kernels.megakernels.qwen3_8_tp1 import hc_tp1

    dev = torch.device("cuda")
    for n in (1, 4, 8, 32):
        indices, cap, rows, pos = _lookup_case(n, 1, 128, 2051, 4, n, dev)
        out = torch.empty(n, indices.size(2), dtype=torch.int32, device=dev)
        med, mn = hc_tp1.graph_time(
            lambda s=indices[0], c=cap[0], r=rows, p=pos, o=out: q38_mtp_lookup(
                s, c, r, p, o, 4, False
            ),
            1,
            20,
        )
        rmed, _ = hc_tp1.graph_time(
            lambda i=indices, c=cap, r=rows, p=pos: lookup_reference(
                i, c, 0, r, p, 4, False
            ),
            1,
            20,
        )
        print(
            f"KERNEL q38_mtp_lookup B={n} us/launch med {med:.2f} min {mn:.2f} | SGLang torch lookup {rmed:.2f}",
            flush=True,
        )
    from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess

    weight = torch.randn(248320, 2560, device=dev).to(torch.bfloat16)
    for bs in (1, 4, 8, 32):
        logits = torch.randn(bs, 248320, device=dev).to(torch.bfloat16)
        pos = torch.zeros(bs, dtype=torch.int64, device=dev)
        mrope = torch.zeros(3, bs, dtype=torch.int64, device=dev)
        dt = torch.zeros(bs, 4, dtype=torch.int64, device=dev)
        emb = torch.empty(bs, 2560, dtype=torch.bfloat16, device=dev)

        def ref(lg=logits, p=pos, m=mrope, d=dt, w=weight) -> None:
            _, ti = draft_topk1_postprocess(lg.float(), p, d, 1)
            m.add_(1)
            torch.nn.functional.embedding(ti.flatten(), w)

        med, mn = hc_tp1.graph_time(
            lambda lg=logits, p=pos, m=mrope, d=dt, w=weight, e=emb: finalize(
                lg, p, d, 1, m, w, e
            ),
            1,
            20,
        )
        rmed, _ = hc_tp1.graph_time(ref, 1, 20)
        print(
            f"KERNEL draft finalize B={bs} us/step med {med:.2f} min {mn:.2f} | SGLang fp32 logits + "
            f"postprocess + mrope + embedding {rmed:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    if not correctness_check():
        raise AssertionError("draft kernels differ from SGLang's ops")
    if "--check" not in sys.argv:
        benchmark()
