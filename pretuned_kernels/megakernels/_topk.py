# ruff: noqa: ANN001, ANN202
# pyrefly: ignore-errors
"""Device helpers: the exact top-k of int32 keys (call them inside a Helion megakernel task).

Keys compare as int32 (``keys`` reads FP32 scores >= 0, whose bits already are; ``ordered`` maps any FP32 bits
to such keys, negatives included). The threshold ``thr`` is the k-th largest key; ``room`` of the entries equal
to it are taken, the first in the caller's order: SGLang's ``fast_topk`` convention when the entries are in row
order. The thresholds come from radix digits counted with ``hl.histogram``: no atomics, a fixed cost whatever
the keys, no data structure that grows with them.

Entries in one task's registers (a 1-D tile of up to a few thousand keys):

    thr, room = threshold(key, valid, k)
    sel, pos = picks(key, valid, thr, room)    # entries in row order: pos = their place among the picks
    take = tie_cut(rank, tied, room)           # entries in another order: the tied ones by their own rank key
    pos = block_places(sel, block, start, nb)  # entries in blocks of row order (chunks), the blocks in any order

Many tasks over long rows: ``count0_rows`` adds the rows' keys to a level-0 histogram by atomics (in copies the
tasks spread over: a hot bin's adds split among them), ``level0_hist`` sums a row's copies; its threshold bin
(``digit``) keeps every pick and that bin's other keys, so candidates gathered from the bin up need only the bits
below it (``threshold_in``).

A row too long for registers streams through the same steps (Helion loops live in the kernel, so the caller
writes the chunk loops): per level, the sum of ``level_hist`` over the row's chunks, then ``level_step``;
after the fourth level ``finish``; then the picks chunk by chunk in row order (``stream_picks``).
"""

from __future__ import annotations

import torch

import helion.language as hl

INT_MIN = -2147483648
LEVELS = 4  # (radix levels; a kernel writes the literal: hl.static_range(4))
LEVEL0_SHIFT = 20  # a key's level-0 bin: key >> 20 (keys >= 0: 2048 bins)
LEVEL0_BINS = 2048


def level0_width(copies: int) -> int:
    """A row's words in a level-0 histogram of ``copies`` copies: each copy's bins, then 128 words of the
    caller's."""
    return copies * LEVEL0_BINS + 128


def isum(x):
    """Sum of an int32 / bool tensor in int32 (torch.sum would promote it to int64)."""
    return torch.sum(x, dtype=torch.int32)


def count(mask):
    """The number of True entries of ``mask``, in int32."""
    return isum(mask.to(torch.int32))


def icumsum(x):
    """Inclusive prefix sum along dim 0 in int32 (bool / int32 input)."""
    return hl.cumsum(x.to(torch.int32), dim=0, dtype=torch.int32)


def suffix(h):
    """Inclusive suffix sums of a histogram in int32 (one scan: no separate total)."""
    return hl.cumsum(h.to(torch.int32), 0, True, dtype=torch.int32)


def keys(scores, row, cols, n):
    """``scores[row, cols]`` (FP32 >= 0) as int32 keys, -1 at ``cols >= n``."""
    key = hl.load(scores, [row, cols], extra_mask=cols < n).view(torch.int32)
    return torch.where(cols < n, key, -1)


def count0_rows(key, base, counts_flat, n: int):
    """Level 0 of several rows' keys at once: ``key`` [rows, m] (int32, -1 for none) into ``counts_flat``
    (``counts`` [rows, level0_width(copies)] flattened: a single gather index, n = rows * m elements) from
    ``base`` [rows, 1]: each row's first word plus the task's copy (``copy * LEVEL0_BINS``)."""
    idx = (base + (key >> LEVEL0_SHIFT)).reshape(n)
    hl.atomic_add(counts_flat, [idx], idx * 0 + 1, extra_mask=(key >= 0).reshape(n))


def level0_hist(counts, row, copies: int):
    """Row ``row``'s level-0 histogram [LEVEL0_BINS]: the sum of its ``copies`` copies in ``counts``."""
    h = hl.load(
        counts, [row, hl.arange(2048)]
    )  # (LEVEL0_BINS: a module constant is no kernel constant)
    for c in range(1, copies):
        h = h + hl.load(counts, [row, c * 2048 + hl.arange(2048)])
    return h


def ordered(bits):
    """FP32 bits (int32) -> int32 keys ordered as the floats (-0.0 just below +0.0)."""
    return bits ^ ((bits >> 31) & 0x7FFFFFFF)


def level_hist(key, valid, level: int, pfx):
    """Level ``level``'s 256-bin histogram of the valid keys under the prefix of the levels before (``pfx``:
    level_step's; ignored at level 0)."""
    if level == 0:
        return hl.histogram((key >> 24) + 128, 256, mask=valid)
    return hl.histogram(
        (key >> (24 - 8 * level)) & 255,
        256,
        mask=valid & ((key >> (32 - 8 * level)) == pfx),
    )


def digit(h, above, k):
    """(d, above') of a digit's histogram ``h`` (any number of bins): its threshold bin ``d``, the largest with
    at least ``k`` keys at or above it counting the ``above`` keys past the histogram's range, and the keys
    above that bin."""
    ge = above + suffix(h)  # keys >= bin b's start
    d = count(ge >= k) - 1
    return d, isum(torch.where(hl.arange(h.size(0)) == d, ge - h, 0))


def level_step(h, above, pfx, level: int, k):
    """(prefix, above) after level ``level``: its digit appended to the prefix (the largest bin with at least
    ``k`` keys at or above it, counting the ``above`` keys past the prefix's range), and the keys above the
    digit's bin."""
    d, above = digit(h, above, k)
    return (d - 128 if level == 0 else (pfx << 8) | d), above


def finish(n, pfx, above, k):
    """(thr, room) after the fourth level of ``n`` valid keys: (INT_MIN, k) when at most ``k`` are (all)."""
    every = n <= k
    return (
        torch.where(every, n * 0 + INT_MIN, pfx),
        torch.where(every, n * 0 + k, k - above),
    )


def threshold(key, valid, k):
    """(thr, room) of the top ``k`` of the valid entries of ``key`` [m] (int32)."""
    n = count(valid)
    pfx, above = level_step(level_hist(key, valid, 0, None), n * 0, None, 0, k)
    pfx, above = level_step(level_hist(key, valid, 1, pfx), above, pfx, 1, k)
    pfx, above = level_step(level_hist(key, valid, 2, pfx), above, pfx, 2, k)
    pfx, above = level_step(level_hist(key, valid, 3, pfx), above, pfx, 3, k)
    return finish(n, pfx, above, k)


def threshold_in(key, valid, k, shift: int, top, n=None, above=None, bits: int = 8):
    """``threshold`` when every valid key lies at or above ``top`` in ``key >> shift`` and the k-th largest has
    it (e.g. the entries a coarse histogram's threshold bin and the bins above it keep): the levels cover only
    the ``shift`` bits below (``bits`` a level, the last the rest). ``n`` / ``above``: the valid count and the
    valid keys above the bin when the caller knows them (else counted here)."""
    if n is None:
        n = count(valid)
    inb = valid & ((key >> shift) == top)
    if above is None:
        above = count(valid & ((key >> shift) > top))
    pfx = top
    hi = shift
    while hi > 0:
        width = min(bits, hi)
        lo = hi - width
        h = hl.histogram(
            (key >> lo) & ((1 << width) - 1),
            1 << width,
            mask=inb & ((key >> hi) == pfx),
        )
        d, above = digit(h, above, k)
        pfx = (pfx << width) | d
        hi = lo
    return finish(n, pfx, above, k)


def picks(key, valid, thr, room):
    """(sel, pos): the top-k entries taking ties in entry order, and each one's place among them."""
    eq = (valid & (key == thr)).to(torch.int32)
    sel = (valid & (key > thr)) | ((eq > 0) & (icumsum(eq) <= room))
    return sel, icumsum(sel) - 1


def tie_cut(rank, tied, room):
    """The ``room`` tied entries with the largest ``rank`` keys (distinct; all of the tied ones when they fit,
    none when ``room`` is 0)."""
    t, _ = threshold(rank, tied, room)
    return tied & (rank >= t) & (room > 0)


def block_places(sel, block, start, blocks: int):
    """Each pick's place among the picks in row order, the entries a list of blocks: a block a chunk of the row
    in row order, the blocks in any order (each a writer's claim of the list). ``block`` the entries' chunks
    (any value off the picks), ``start`` [blocks] each chunk's first entry (the list's length past its end at
    most). The picks of the chunks before a pick's own plus the picks before it in its block; two in-register
    gathers, no memory round trip."""
    # (the picks before each entry in the list)
    before = icumsum(sel) - sel.to(torch.int32)
    per = hl.histogram(block, blocks, mask=sel)
    lead = (
        icumsum(per)
        - per
        - torch.gather(before, 0, torch.clamp(start, 0, before.size(0) - 1).long())
    )
    return torch.gather(lead, 0, torch.where(sel, block, 0).long()) + before


def stream_picks(key, valid, thr, room, taken, ties):
    """One chunk of a streamed row's picks in row order: (sel, pos, taken', ties') from the picks (``taken``)
    and the keys equal to ``thr`` (``ties``) of the chunks before."""
    eq = (valid & (key == thr)).to(torch.int32)
    sel = (valid & (key > thr)) | ((eq > 0) & (ties + icumsum(eq) <= room))
    pos = taken + icumsum(sel) - 1
    return sel, pos, taken + count(sel), ties + isum(eq)


# ---------------------------------------------------------------- check


def _reference(scores, n: int, k: int):
    key = ordered(scores[:n].view(torch.int32)).long()
    if n <= k:
        return torch.arange(n, device=scores.device, dtype=torch.int32)
    t = torch.sort(key, descending=True).values[k - 1]
    gt = key > t
    eq = (key == t).nonzero().flatten()[: k - int(gt.sum())]
    sel = gt.clone()
    sel[eq] = True
    return sel.nonzero().flatten().int()


def correctness_check(verbose: bool = True) -> bool:
    """threshold / picks on register rows, block_places on candidate lists of shuffled blocks and the streamed
    form on long rows (k = 512), random / tied / mostly zero / signed scores, against ``_reference``."""
    import helion

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def reg_rows(scores, lens, out):
        for t in hl.tile(scores.size(0), block_size=1):
            row = t.begin
            n = lens[row]
            cols = hl.arange(scores.size(1))
            valid = cols < n
            key = ordered(
                hl.load(scores, [row, cols], extra_mask=valid).view(torch.int32)
            )
            thr, room = threshold(key, valid, 512)
            sel, pos = picks(key, valid, thr, room)
            hl.store(out, [row, pos], cols, extra_mask=sel & (pos < 512))

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def stream_rows(scores, lens, out):
        for t in hl.tile(scores.size(0), block_size=1):
            row = t.begin
            n = lens[row]
            pfx, above = n * 0, n * 0
            for lv in hl.static_range(
                4
            ):  # (LEVELS: a module constant is not a kernel constant)
                h = hl.zeros([256], dtype=torch.int32)
                for c in hl.grid(0, n, 2048):
                    cols = c + hl.arange(2048)
                    valid = cols < n
                    key = ordered(
                        hl.load(scores, [row, cols], extra_mask=valid).view(torch.int32)
                    )
                    h = h + level_hist(key, valid, lv, pfx)
                pfx, above = level_step(h, above, pfx, lv, 512)
            thr, room = finish(n, pfx, above, 512)
            taken, ties = n * 0, n * 0
            for c in hl.grid(0, n, 2048):
                cols = c + hl.arange(2048)
                valid = cols < n
                key = ordered(
                    hl.load(scores, [row, cols], extra_mask=valid).view(torch.int32)
                )
                sel, pos, taken, ties = stream_picks(key, valid, thr, room, taken, ties)
                hl.store(out, [row, pos], cols, extra_mask=sel & (pos < 512))

    @helion.kernel(static_shapes=True, autotune_effort="none")
    def block_rows(keys, cols, starts, lens, out):
        for t in hl.tile(keys.size(0), block_size=1):
            row = t.begin
            n = lens[row]
            j = hl.arange(keys.size(1))
            valid = j < n
            key = hl.load(keys, [row, j], extra_mask=valid)
            col = hl.load(cols, [row, j], extra_mask=valid)
            thr, room = threshold(key, valid, 512)
            eq = valid & (key == thr)
            take = eq
            if count(eq) > room:
                take = tie_cut(-col, eq, room)
            sel = (valid & (key > thr)) | take
            c = hl.arange(starts.size(1))
            pos = block_places(
                sel, col // 512, hl.load(starts, [row, c]), starts.size(1)
            )
            hl.store(out, [row, pos], col, extra_mask=sel & (pos < 512))

    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    ok = True
    # candidate lists: a row's 512-entry chunks as blocks in a random order, each keeping its picks and a
    # random part of the rest (the list block_places reads)
    width, lens = 4096, (513, 1000, 3000, 4096)
    for kind in ("random", "ties", "zeros"):
        s = torch.rand(len(lens), width, generator=g, device=dev)
        if kind == "ties":
            s = torch.floor(s * 7) / 7
        elif kind == "zeros":
            s = torch.where(s < 0.97, 0.0, s)
        keys = torch.zeros(len(lens), width, dtype=torch.int32, device=dev)
        cols = torch.zeros_like(keys)
        starts = torch.zeros(len(lens), width // 512, dtype=torch.int32, device=dev)
        nl = []
        for r, n in enumerate(lens):
            key = ordered(s[r, :n].view(torch.int32))
            t = torch.sort(key, descending=True).values[511]
            keep = (key >= t) | (torch.rand(n, generator=g, device=dev) < 0.5)
            m = 0
            nch = -(-n // 512)
            order = torch.randperm(width // 512, generator=g, device=dev).tolist()
            for c in [c for c in order if c < nch] + [c for c in order if c >= nch]:
                starts[r, c] = m
                idx = (
                    keep[c * 512 : (c + 1) * 512].nonzero().flatten() + c * 512
                ).int()
                keys[r, m : m + idx.numel()] = key[idx.long()]
                cols[r, m : m + idx.numel()] = idx
                m += idx.numel()
            nl.append(m)
        out = torch.full((len(lens), 512), -1, device=dev, dtype=torch.int32)
        block_rows(
            keys, cols, starts, torch.tensor(nl, device=dev, dtype=torch.int32), out
        )
        for r, n in enumerate(lens):
            same = torch.equal(out[r], _reference(s[r], n, 512))
            ok &= same
            if verbose and not same:
                print(f"_topk FAIL block_rows n {n} {kind}")
    for kernel, width, lens in (
        (reg_rows, 4096, (100, 513, 1000, 4096)),
        (stream_rows, 65536, (600, 8192, 8193, 20000, 65536)),
    ):
        for kind in ("random", "ties", "zeros", "signed"):
            s = torch.rand(len(lens), width, generator=g, device=dev)
            if kind == "ties":
                s = torch.floor(s * 7) / 7
            elif kind == "zeros":
                s = torch.where(s < 0.97, 0.0, s)
            elif kind == "signed":
                s = torch.randn(len(lens), width, generator=g, device=dev)
            out = torch.full((len(lens), 512), -1, device=dev, dtype=torch.int32)
            kernel(s, torch.tensor(lens, device=dev, dtype=torch.int32), out)
            for r, n in enumerate(lens):
                want = _reference(s[r], n, 512)
                got = out[r][: want.numel()]
                same = torch.equal(got, want) and bool(
                    (out[r][want.numel() :] == -1).all()
                )
                ok &= same
                if verbose and not same:
                    print(f"_topk FAIL {kernel.__name__} n {n} {kind}")
    if verbose:
        print(f"_topk check {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    if not correctness_check():
        raise AssertionError("_topk differs from its reference")
