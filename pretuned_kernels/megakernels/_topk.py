# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""Device helpers: the exact top-k of one row of scores in global memory, with
register tensors whose size does not grow with the row (call them inside a Helion
megakernel task).

Scores are compared as int32 keys (FP32 bits are ordered keys for scores >= 0);
the threshold is the largest key ``t`` with at least ``k`` keys >= ``t``,
bisected over ``[lo, hi]``. The picks are every key above ``t`` and the first keys
equal to ``t`` in row order, up to ``k``, listed in row order (SGLang's
``fast_topk`` convention).

A row of up to ``chunk`` entries is one register tensor (``row_pick``). A longer
row goes in chunks of ``chunk`` (Helion loops live in the kernel, so the caller
writes the two chunk loops around these pieces, as ``correctness_check`` does):

1. ``chunk_bound`` over every chunk: each chunk's own threshold bounds the row's
   from below (a chunk with ``k`` keys >= its threshold puts them in the row too);
   ``bound`` is the largest;
2. ``chunk_keep`` over every chunk compacts, in row order, the keys above
   ``bound`` (fewer than ``k`` a chunk: each chunk has fewer than ``k`` above its
   own threshold) and the first ``k`` keys equal to it into ``cand`` [rows, 2, cap]
   (keys, indices);
3. ``cand_pick``: the bisection and the picks on those candidates (at most
   ``(k - 1) * chunks + k <= cap``) are the row's.

Registers hold ``chunk`` (and ``cap``) keys whatever the row's length.
"""

from __future__ import annotations

import torch

import helion.language as hl


def _isum(x):
    """Sum of an int32 tensor in int32 (torch.sum would promote it to int64: 64-bit scans and adds; the counts here
    stay below 2**31)."""
    return torch.sum(x, dtype=torch.int32)


def _count(mask):
    """The number of True entries of ``mask``, in int32."""
    return _isum(mask.to(torch.int32))


def _icumsum(x):
    """Inclusive prefix sum along dim 0 in int32 (bool / int32 input)."""
    return hl.cumsum(x.to(torch.int32), dim=0, dtype=torch.int32)


def bisect(key, k: int, lo, hi, steps: int):
    """The largest ``t`` in ``[lo, hi]`` with at least ``k`` of ``key`` >= ``t``
    (``lo`` when there are fewer; ``steps`` >= log2(hi - lo + 1))."""
    for _b in hl.static_range(steps):
        mid = lo + (hi - lo + 1) // 2
        take = _count(key >= mid) >= k
        lo = torch.where(take, mid, lo)
        hi = torch.where(take, hi, mid - 1)
    return lo


def pick(key, idx, t, k: int, out, out_row):
    """Store into ``out[out_row, :k]`` the indices ``idx`` of the keys above ``t``
    and of the first keys equal to ``t``, up to ``k`` picks, in order."""
    gt = key > t
    eq = (key == t).to(torch.int32)
    room = k - _count(gt)
    sel = gt | ((eq > 0) & (_icumsum(eq) <= room))
    pos = _icumsum(sel) - 1
    # (k picks at most, whatever ``t``: a stray position never leaves the row)
    hl.store(out, [out_row, pos], idx, extra_mask=sel & (pos < k))


def _base(n, lo: int):
    return n * 0 if lo == 0 else n * 0 + lo


def keys(scores, row, cols, n, lo: int = 0):
    """``scores[row, cols]`` as int32 keys, ``lo - 1`` at ``cols >= n``."""
    return _keys(scores, row, cols, n, lo)


def _keys(scores, row, cols, n, lo: int):
    key = hl.load(scores, [row, cols], extra_mask=cols < n).view(torch.int32)
    return torch.where(cols < n, key, lo - 1)


def base(n, lo: int):
    """``lo`` as a scalar of ``n``'s type (the bisection's and the bound's start)."""
    return n * 0 if lo == 0 else n * 0 + lo


def row_pick(scores, row, n, k: int, out, width: int, lo: int, hi: int, steps: int):
    """The top-``k`` of ``scores[row, :n]`` (``n`` > ``k``) in one pass: the row as one
    register tensor of ``width`` (the scores' row length, static) rounded up to a
    power of 2."""
    cols = hl.arange(1 << (width - 1).bit_length())
    key = _keys(scores, row, cols, n, lo)
    t = bisect(key, k, base(n, lo), n * 0 + hi, steps)
    pick(key, cols, t, k, out, row)


def chunk_bound(
    scores, row, c0, n, k: int, bound, chunk: int, lo: int, hi: int, steps: int
):
    """``bound`` raised to the threshold of the chunk at ``c0`` (when it holds ``k`` keys)."""
    cols = c0 + hl.arange(chunk)
    key = _keys(scores, row, cols, n, lo)
    t = bisect(key, k, base(n, lo), n * 0 + hi, steps)
    full = _count(cols < n) >= k
    return torch.where(full, torch.maximum(bound, t), bound)


def chunk_keep(
    scores, row, c0, n, k: int, bound, kept, ties, cand, chunk: int, lo: int
):
    """Append the chunk's keys above ``bound`` and its keys equal to it while fewer
    than ``k`` have been, in row order, to ``cand[row]`` (``kept`` so far; ``ties``:
    keys equal to ``bound`` so far); the updated (kept, ties)."""
    cols = c0 + hl.arange(chunk)
    key = _keys(scores, row, cols, n, lo)
    eq = (key == bound).to(torch.int32)
    keep = (key > bound) | ((eq > 0) & (ties + _icumsum(eq) <= k))
    pos = kept + _icumsum(keep) - 1
    # (within the candidates' capacity, whatever ``bound``)
    fits = keep & (pos < cand.size(2))
    hl.store(cand, [row, 0, pos], key, extra_mask=fits)
    hl.store(cand, [row, 1, pos], cols, extra_mask=fits)
    return (
        kept + _count(keep).to(kept.dtype),
        ties + _isum(eq).to(ties.dtype),
    )


def cand_pick(cand, row, n, kept, k: int, out, lo: int, hi: int, steps: int):
    """The top-``k`` of the ``kept`` candidates in ``cand[row]`` into ``out[row, :k]``."""
    cols = hl.arange(cand.size(2))
    key = torch.where(
        cols < kept, hl.load(cand, [row, 0, cols], extra_mask=cols < kept), lo - 1
    )
    idx = hl.load(cand, [row, 1, cols], extra_mask=cols < kept)
    t = bisect(key, k, base(n, lo), n * 0 + hi, steps)
    pick(key, idx, t, k, out, row)


# ---------------------------------------------------------------- multi-task (radix) form

# A row's threshold digit by digit over the key's bits (keys >= 0, 31 bits): level l histograms the row's
# keys by their digit (key - prefix) >> RADIX_SHIFTS[l] (bins 0 .. RADIX_BINS[l] - 1; bin RADIX_ABOVE: keys
# above the prefix's range, counted once a chunk; keys below it or none add nothing: their atomics are
# masked off), and the digit is the largest j with at least k keys >= prefix |
# (j << shift); after the last level the prefix is the threshold. The row's chunks are separate tasks (any
# number of them) that add every key to its bin atomically in counts[row, level, :] ([rows, levels,
# RADIX_SLOTS] int32, zeroed before level 0); a level reads the previous ones' complete histograms (a root
# apart). Then every chunk counts its keys above / equal to the threshold (``radix_stats``), and
# ``radix_scatter`` places each chunk's picks from the counts of the row's chunks (stats past them are a
# longer row's of an earlier launch: never cleared, never read): the same picks, in row order, as
# ``row_pick``. Three levels of up to 2048 bins: a level costs a root (its histogram complete
# before the next reads it), a wider one a longer prefix scan.
RADIX_SHIFTS = (20, 10, 0)
RADIX_BINS = (2048, 1024, 1024)
RADIX_ABOVE = 2048
RADIX_SLOTS = 2176  # (the bins and RADIX_ABOVE, padded to 128 words)


def radix_digit(counts, row, level: int, k: int):
    """Level ``level``'s digit of the threshold, shifted into place (its histogram complete; it
    counts only the keys under the previous levels' prefix, plus the ones above it)."""
    b = hl.arange(max(RADIX_BINS))
    h = hl.load(counts, [row, level, b], extra_mask=b < RADIX_BINS[level])
    above = hl.load(counts, [row, level, b * 0 + RADIX_ABOVE])
    ge = above + _isum(h) - _icumsum(h) + h  # keys >= prefix | (j << shift)
    d = _count((ge >= k) & (b < RADIX_BINS[level])) - 1
    return d << RADIX_SHIFTS[level]


def radix_prefix(counts, row, level: int, k: int):
    """The threshold's bits from the levels before ``level`` (their histograms complete)."""
    pfx = None
    for lv in hl.static_range(level):
        d = radix_digit(counts, row, lv, k)
        pfx = d if pfx is None else pfx | d
    return pfx


def radix_count(key, pfx, row, level: int, counts):
    """Add the chunk's ``key`` (int32, -1 for none) to level ``level``'s histogram in ``counts[row]``
    (``pfx``: ``radix_prefix``'s, None at level 0). Keys above the range count once a chunk; keys below
    it (and none) do no atomic (masked off: most keys past level 0)."""
    shift = RADIX_SHIFTS[level]
    if pfx is None:  # (level 0: every key is in the range)
        keep = key >= 0
        d = key >> shift
    else:
        rel = key - pfx
        above = rel >= (RADIX_BINS[level] << shift)
        keep = (rel >= 0) & ~above
        d = rel >> shift
        hl.atomic_add(counts, [row, level, RADIX_ABOVE], _count(above))
    hl.atomic_add(counts, [row, level, d], d * 0 + 1, extra_mask=keep)


def radix_count0_rows(key, row, counts_flat, n: int):
    """Level 0 of several rows' keys at once: ``key`` [rows, m] (int32, -1 for none), ``row``
    [rows, 1] the rows, into ``counts_flat`` (``counts`` flattened: a single gather index, n = rows * m
    elements)."""
    idx = (row * (len(RADIX_SHIFTS) * RADIX_SLOTS) + (key >> RADIX_SHIFTS[0])).reshape(
        n
    )
    hl.atomic_add(counts_flat, [idx], idx * 0 + 1, extra_mask=(key >= 0).reshape(n))


def radix_stats(key, t, row, chunk, stats):
    """The chunk's keys above and equal to the threshold ``t`` into ``stats[row, chunk, 0:2]``."""
    gt = _count(key > t)
    eq = _count(key == t)
    two = hl.arange(2)
    hl.store(stats, [row, chunk, two], torch.where(two == 0, gt, eq))


def radix_scatter(key, cols, t, row, chunk, chunks, k: int, stats, out):
    """The chunk's picks (``cols``: its keys' indices) into ``out[row]`` at their row-order positions,
    from ``stats[row, :chunks]`` (the row's ``chunks`` chunks', complete)."""
    nc = stats.size(1)
    ch = hl.arange(1 << (nc - 1).bit_length())
    mine = (ch < nc) & (ch < chunks)
    gt_all = hl.load(stats, [row, ch, 0], extra_mask=mine)
    eq_all = hl.load(stats, [row, ch, 1], extra_mask=mine)
    before = ch < chunk
    room = k - _isum(gt_all)
    eq_before = _isum(torch.where(before, eq_all, 0))
    picks_before = _isum(torch.where(before, gt_all, 0)) + torch.minimum(
        eq_before, room
    )
    eq = (key == t).to(torch.int32)
    sel = (key > t) | ((eq > 0) & (eq_before + _icumsum(eq) <= room))
    pos = picks_before + _icumsum(sel) - 1
    # (k picks at most, whatever the counts: a stray position never leaves the row)
    hl.store(out, [row, pos], cols, extra_mask=sel & (pos >= 0) & (pos < k))


# ---------------------------------------------------------------- check


def _reference(scores, n: int, k: int):
    """The picks of ``row_topk`` for one row (FP32 scores >= 0), in row order."""
    key = scores[:n].view(torch.int32).long()
    t = torch.sort(key, descending=True).values[k - 1]
    gt = key > t
    eq = (key == t).nonzero().flatten()[: k - int(gt.sum())]
    sel = gt.clone()
    sel[eq] = True
    return sel.nonzero().flatten().int()


def correctness_check(verbose: bool = True) -> bool:
    """``row_topk`` (k = 512) on rows of one pass and of several chunks (chunk 8192), random and tied
    scores, against ``_reference``."""
    import helion

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def topk_rows(scores, lens, out, cand):
        for t in hl.tile(scores.size(0), block_size=1):
            row = t.begin
            n = lens[row]
            if scores.size(1) <= cand.size(2):
                row_pick(scores, row, n, 512, out, scores.size(1), 0, 2139095040, 31)
            else:
                bound = base(n, 0)
                for c0 in hl.grid(0, n, cand.size(2)):
                    bound = chunk_bound(
                        scores, row, c0, n, 512, bound, cand.size(2), 0, 2139095040, 31
                    )
                kept = n * 0
                ties = n * 0
                for c1 in hl.grid(0, n, cand.size(2)):
                    kept, ties = chunk_keep(
                        scores,
                        row,
                        c1,
                        n,
                        512,
                        bound,
                        kept,
                        ties,
                        cand,
                        cand.size(2),
                        0,
                    )
                cand_pick(cand, row, n, kept, 512, out, 0, 2139095040, 31)

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    ok = True
    for width, lens in (
        (4096, (513, 1000, 4096)),
        (65536, (600, 8192, 8193, 20000, 65536)),
    ):
        rows = len(lens)
        for kind in ("random", "ties", "zeros"):
            s = torch.rand(rows, width, generator=g, device=dev)
            if kind == "ties":
                s = (
                    torch.floor(s * 7) / 7
                )  # 7 values: thousands of ties at the threshold
            elif kind == "zeros":
                s = torch.where(s < 0.97, 0.0, s)  # mostly 0 (ReLU'd scores)
            out = torch.full((rows, 512), -1, device=dev, dtype=torch.int32)
            cand = torch.zeros(rows, 2, 8192, device=dev, dtype=torch.int32)
            ln = torch.tensor(lens, device=dev, dtype=torch.int32)
            topk_rows(s, ln, out, cand)
            for r, n in enumerate(lens):
                want = _reference(s[r], n, 512)
                same = torch.equal(out[r], want)
                ok &= same
                if verbose and not same:
                    print(f"_topk FAIL width {width} n {n} {kind}")
    if verbose:
        print(f"_topk check {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    if not correctness_check():
        raise AssertionError("row_topk differs from its reference")
