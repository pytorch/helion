"""Kernels the Metal ``hl.barrier()`` tests share: the CPU-only module
(``test/test_metal_phase_codegen.py``) reads the code generated for them and
the GPU one (``test/test_metal_phases.py``) runs them."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="metal", static_shapes=True)
def pingpong(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Four phases, each reading what other threadgroups wrote in the one
    before (reversed), alternating between two buffers so every phase reads
    lines a core may already hold from an earlier phase."""
    n = a.size(0)
    for t in hl.tile(n):
        b[t] = a[n - 1 - t.index] * 0.5 + 1.0
    hl.barrier()
    for t in hl.tile(n):
        a[t] = b[n - 1 - t.index] * 0.5 + 1.0
    hl.barrier()
    for t in hl.tile(n):
        b[t] = a[n - 1 - t.index] * 0.5 + 1.0
    hl.barrier()
    for t in hl.tile(n):
        a[t] = b[n - 1 - t.index] * 0.5 + 1.0
    return a


@helion.kernel(backend="metal", static_shapes=False)
def two_roots_then_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Two roots whose task counts are known only at run time, then a
    phase that waits for them."""
    for t in hl.tile(a.size(0)):
        a[t] = a[t] + 1.0
    for t in hl.tile(b.size(0)):
        b[t] = b[t] * 2.0
    hl.barrier()
    for t in hl.tile(a.size(0)):
        a[t] = a[t] + b[t]
    return a


@helion.kernel(backend="metal", static_shapes=True)
def row_sums_then_scale(x: torch.Tensor) -> torch.Tensor:
    """Two roots in the first phase, a reduction over their outputs in the
    second, and an intermediate written through one view and read through
    another."""
    m, n = x.size()
    s = torch.empty([m], dtype=torch.float32, device=x.device)
    y = torch.empty([m, n], dtype=torch.float32, device=x.device)
    y2 = y.view(m * n)
    xf = x.view(m * n)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m):
        s[tm] = torch.sum(x[tm, :].to(torch.float32), -1)
    for t in hl.tile(m * n):
        y2[t] = xf[t].to(torch.float32) * 2.0
    hl.barrier()
    for tm, tn in hl.tile([m, n]):
        rev = s[m - 1 - tm.index]
        out[tm, tn] = y[tm, tn] + rev.unsqueeze(1)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def tile_topk_then_scale(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The top 4 of each 4 x 64 tile row of ``x`` (a 2-D thread layout),
    then ``y`` doubled (a 1-D one): the roots lay the threadgroup out
    differently, so the selection runs in its root's layout."""
    m, n = x.size()
    vals = torch.empty([m, n // 64, 4], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n], block_size=[4, 64]):
        v, _ = torch.topk(x[tm, tn], 4, dim=-1)
        vals[tm, tn.id, :] = v
    hl.barrier()
    for t in hl.tile(y.size(0)):
        y[t] = y[t] * 2
    return vals, y


@helion.kernel(backend="metal", static_shapes=True)
def matvec_then_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """A few-row matmul whose K is split over threads (a 2-D thread layout),
    then a row norm over its output written as a tile reduction (a 1-D one):
    the roots lay the threadgroup out differently."""
    m, k = x.size()
    n = w.size(0)
    bk = hl.register_block_size(k)
    bn = hl.register_block_size(n)
    y = torch.empty([m, n], dtype=torch.float32, device=x.device)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn, bk], dtype=torch.float32)
        for tk in hl.tile(k, block_size=bk):
            acc = acc + x[tm, tk][:, None, :] * w[tn, tk][None, :, :]
        y[tm, tn] = acc.sum(2)
    hl.barrier()
    for tm in hl.tile(m):
        ss = hl.zeros([tm, bn], dtype=torch.float32)
        for th in hl.tile(n, block_size=bn):
            v = y[tm, th]
            ss = ss + v * v
        inv = torch.rsqrt(ss.sum(1) / n)
        for th in hl.tile(n, block_size=bn):
            out[tm, th] = y[tm, th] * inv[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def scale_then_reverse(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Phase 0 updates ``x`` in place and writes ``y``; phase 1 reads both
    reversed.  With tiles narrower than a cache line, a threadgroup's read in
    phase 0 can cache a line whose other half another threadgroup writes."""
    n = x.size(0)
    out = torch.empty_like(x)
    for t in hl.tile(n):
        x[t] = x[t] * 2.0 + 1.0
        y[t] = x[t] * 0.5
    hl.barrier()
    for t in hl.tile(n):
        out[t] = x[n - 1 - t.index] + y[n - 1 - t.index]
    return out


@helion.kernel(backend="metal", static_shapes=False)
def three_phases(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Three phases over inputs that may be empty: phase 1 has no tasks when
    ``b`` is empty, phase 0 none when ``a`` is."""
    n = a.size(0)
    m = b.size(0)
    out = torch.empty_like(a)
    for t in hl.tile(n):
        a[t] = a[t] + 1.0
    hl.barrier()
    for t in hl.tile(m):
        b[t] = b[t] * 2.0
    hl.barrier()
    for t in hl.tile(n):
        out[t] = a[n - 1 - t.index] * 3.0
    return out


@helion.kernel(backend="metal", static_shapes=True)
def scale_then_matmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Phase 0 scales ``x`` into an intermediate that phase 1 multiplies by
    ``w``: an operand handed from one phase to the next, which an MPP
    matmul stages through its coherent alias."""
    m, k = x.size()
    n = w.size(1)
    xs = torch.empty_like(x)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for t0, t1 in hl.tile([m, k]):
        xs[t0, t1] = x[t0, t1] * 2.0
    hl.barrier()
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, xs[tm, tk], w[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def scale_by_first(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Phase 0 writes ``2 * x[0]`` into the 0-d ``scale`` through a view, and
    phase 1 multiplies ``x`` by it: a 0-d tensor handed on."""
    out = torch.empty_like(x)
    flat = scale.view(1)
    for tile in hl.tile(1):
        flat[tile] = x[tile] * 2.0
    hl.barrier()
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * hl.load(scale, [])
    return out


@helion.kernel(backend="metal", static_shapes=True)
def write_then_matmul(
    x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """Phase 0 writes ``y`` and phase 1 multiplies ``a`` by ``w``: a call
    that passes ``y`` as ``a`` hands phase 0's writes to the matmul."""
    m, k = a.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for t0, t1 in hl.tile([m, k]):
        y[t0, t1] = x[t0, t1] * 2.0
    hl.barrier()
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tm, tk], w[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def write_then_scaled_matmul(
    x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """``write_then_matmul`` with its right operand scaled, which an MPP
    register run builds in registers beside a view of ``a``."""
    m, k = a.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for t0, t1 in hl.tile([m, k]):
        y[t0, t1] = x[t0, t1] * 2.0
    hl.barrier()
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tm, tk], (w[tk, tn] * 0.5).to(a.dtype))
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def matmul_then_read(
    x: torch.Tensor, w: torch.Tensor, o: torch.Tensor, p: torch.Tensor
) -> torch.Tensor:
    """Phase 0 stores a matmul into ``o`` and phase 1 reads ``p``: a call
    that passes ``o`` as ``p`` hands the matmul's tile store on."""
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        o[tm, tn] = acc
    hl.barrier()
    for tm2, tn2 in hl.tile([m, n]):
        out[tm2, tn2] = p[tm2, tn2] * 2.0
    return out


@helion.kernel(backend="metal", static_shapes=True)
def bounded_by_tensor(x: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Phase 1 runs to a bound read from the 0-d ``n``: a data-dependent
    loop bound, which rules out the flat launch."""
    out = torch.zeros_like(x)
    for t in hl.tile(x.size(0)):
        out[t] = x[t] + 1
    hl.barrier()
    for t in hl.tile(n, block_size=32):
        out[t] = out[t] * 2
    return out


@helion.kernel(backend="metal", static_shapes=True)
def two_phase_matmuls(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two phases, each a K-loop matmul of ``x`` into its own output, reading
    nothing the kernel writes."""
    m, k = x.size()
    n = y.size(1)
    a = torch.empty([m, n], dtype=torch.float32, device=x.device)
    b = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
        a[tm, tn] = acc
    hl.barrier()
    for tm2, tn2 in hl.tile([m, n]):
        acc2 = hl.zeros([tm2, tn2], dtype=torch.float32)
        for tk2 in hl.tile(k):
            acc2 = torch.addmm(acc2, x[tm2, tk2], z[tk2, tn2])
        b[tm2, tn2] = acc2
    return a, b


@helion.kernel(backend="metal", static_shapes=True)
def split_rows_then_sum(
    x: torch.Tensor, out: torch.Tensor, chunks: int
) -> torch.Tensor:
    """Split-K row sums: phase 0 sums each of ``chunks`` column chunks of a
    row tile into ``part``, phase 1 adds a row tile's chunks into ``out``.
    The row tiles share one registered block size, so each phase-1 tile reads
    only what its own row tile's phase-0 tasks wrote."""
    m, n = x.size()
    bm = hl.register_block_size(m)
    span = (n + chunks - 1) // chunks
    part = torch.empty([chunks, m], dtype=torch.float32, device=x.device)
    for tc, tm in hl.tile([chunks, m], block_size=[1, bm]):
        acc = hl.zeros([tm], dtype=torch.float32)
        begin = tc.begin * span
        for tn in hl.tile(begin, min(begin + span, n)):
            acc = acc + torch.sum(x[tm, tn].to(torch.float32), -1)
        part[tc.begin, tm] = acc
    hl.barrier()
    for tm2 in hl.tile(m, block_size=bm):
        total = hl.zeros([tm2], dtype=torch.float32)
        for tc2 in hl.tile(chunks, block_size=1):
            total = total + part[tc2.begin, tm2]
        out[tm2] = total
    return out


@helion.kernel(backend="metal", static_shapes=True)
def split_rows_then_flip(x: torch.Tensor, chunks: int) -> torch.Tensor:
    """``split_rows_then_sum`` whose phase 1 reads the partials of the row
    tile mirrored across ``m``: another tile's, so it waits for all of phase
    0."""
    m, n = x.size()
    bm = hl.register_block_size(m)
    span = (n + chunks - 1) // chunks
    part = torch.empty([chunks, m], dtype=torch.float32, device=x.device)
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tc, tm in hl.tile([chunks, m], block_size=[1, bm]):
        acc = hl.zeros([tm], dtype=torch.float32)
        begin = tc.begin * span
        for tn in hl.tile(begin, min(begin + span, n)):
            acc = acc + torch.sum(x[tm, tn].to(torch.float32), -1)
        part[tc.begin, tm] = acc
    hl.barrier()
    for tm2 in hl.tile(m, block_size=bm):
        total = hl.zeros([tm2], dtype=torch.float32)
        for tc2 in hl.tile(chunks, block_size=1):
            total = total + part[tc2.begin, m - 1 - tm2.index]
        out[tm2] = total
    return out


@helion.kernel(backend="metal", static_shapes=True)
def split_k_mm(a: torch.Tensor, b: torch.Tensor, chunks: int) -> torch.Tensor:
    """Split-K matmul: phase 0 multiplies each K chunk of an output tile
    into ``part`` (an MPP matmul whose result phase 1 reads), phase 1 adds
    an output tile's chunks.  The output tiles share registered block
    sizes."""
    m, k = a.size()
    n = b.size(1)
    bm = hl.register_block_size(m)
    bn = hl.register_block_size(n)
    span = (k + chunks - 1) // chunks
    part = torch.empty([chunks, m, n], dtype=torch.float32, device=a.device)
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tc, tm, tn in hl.tile([chunks, m, n], block_size=[1, bm, bn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        begin = tc.begin * span
        for tk in hl.tile(begin, min(begin + span, k)):
            acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
        part[tc.begin, tm, tn] = acc
    hl.barrier()
    for tm2, tn2 in hl.tile([m, n], block_size=[bm, bn]):
        total = hl.zeros([tm2, tn2], dtype=torch.float32)
        for tc2 in hl.tile(chunks, block_size=1):
            total = total + part[tc2.begin, tm2, tn2]
        out[tm2, tn2] = total
    return out


@helion.kernel(backend="metal", static_shapes=True)
def split_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor
) -> torch.Tensor:
    """Split-key attention: phase 0 attends each row tile of ``q`` to each
    of the ``o.size(0)`` key chunks, writing a normalized partial into ``o``
    and its log-sum-exp; phase 1 merges a row tile's chunks, D tiled on
    threads of its own.  The row tiles share one registered block size, and
    the merge's D is one tile."""
    m, d = q.size()
    n = k.size(0)
    chunks = o.size(0)
    hl.specialize(d)
    bm = hl.register_block_size(m)
    bd = hl.register_block_size(d, d)
    span = (n + chunks - 1) // chunks
    lse = torch.empty([chunks, m], dtype=torch.float32, device=q.device)
    out = torch.empty([m, d], dtype=torch.float32, device=q.device)
    for tc, tm in hl.tile([chunks, m], block_size=[1, bm]):
        begin = tc.begin * span
        m_i = hl.full([tm], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([tm], dtype=torch.float32)
        acc = hl.zeros([tm, d], dtype=torch.float32)
        for tn in hl.tile(begin, min(begin + span, n)):
            s = torch.matmul(q[tm, :], k[tn, :].T)
            m_ij = torch.maximum(m_i, torch.amax(s, -1))
            p = torch.exp(s - m_ij[:, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, None] + torch.matmul(p, v[tn, :])
            m_i = m_ij
        o[tc.begin, tm, :] = acc / l_i[:, None]
        lse[tc.begin, tm] = m_i + torch.log(l_i)
    hl.barrier()
    for td, tm2 in hl.tile([d, m], block_size=[bd, bm]):
        mx = hl.full([tm2], float("-inf"), dtype=torch.float32)
        wsum = hl.zeros([tm2], dtype=torch.float32)
        merged = hl.zeros([tm2, td], dtype=torch.float32)
        for tc2 in hl.tile(chunks, block_size=1):
            ls = lse[tc2.begin, tm2]
            m_new = torch.maximum(mx, ls)
            keep = torch.exp(mx - m_new)
            w = torch.exp(ls - m_new)
            merged = merged * keep[:, None] + w[:, None] * o[tc2.begin, tm2, td]
            wsum = wsum * keep + w
            mx = m_new
        out[tm2, td] = merged / wsum[:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def shift_through(x: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
    """Phase 0 writes ``x`` into column 0 of ``scratch``, phase 1 reads
    column 1 back, both over one registered block size of rows: per tile
    when ``scratch``'s columns are apart, but through a view whose rows
    overlap (``scratch[i, 1]`` is ``scratch[i + 1, 0]``) phase 1 reads the
    next tile's writes."""
    (n,) = x.size()
    bn = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=bn):
        scratch[t, 0] = x[t]
    hl.barrier()
    for t2 in hl.tile(n, block_size=bn):
        out[t2] = scratch[t2, 1]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def rows_through_new_axis(x: torch.Tensor) -> torch.Tensor:
    """Phase 0 writes ``x`` into ``scratch`` in tiles of rows and columns,
    phase 1 reads whole rows back through ``scratch[None, rows, :]``.  A
    proof that numbered the subscripts by position would pair phase 1's row
    tiles with phase 0's column tiles."""
    m, n = x.size()
    scratch = torch.empty_like(x)
    out = torch.empty_like(x)
    for tr, tc in hl.tile([m, n]):
        scratch[tr, tc] = x[tr, tc] * 2.0
    hl.barrier()
    for tr2 in hl.tile(m):
        out[tr2, :] = scratch[None, tr2, :].sum(0)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def copy_through_one(x: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
    """Phase 0 stores ``x``'s tiles into a ``scratch`` of one element, phase
    1 reads them back, over one registered block size: codegen drops the
    subscript of the size-1 dimension, so every tile names element 0."""
    (n,) = x.size()
    bn = hl.register_block_size(n)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=bn):
        scratch[t] = x[t]
    hl.barrier()
    for t2 in hl.tile(n, block_size=bn):
        out[t2] = scratch[t2]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def split_rows_then_top(
    x: torch.Tensor, out: torch.Tensor, chunks: int
) -> torch.Tensor:
    """``split_rows_then_sum`` whose phase 1 also adds each row's largest
    element (a ``torch.topk``), with a chunk count that may be 0."""
    m, n = x.size()
    bm = hl.register_block_size(m)
    span = (n + chunks - 1) // chunks
    part = torch.empty([chunks, m], dtype=torch.float32, device=x.device)
    for tc, tm in hl.tile([chunks, m], block_size=[1, bm]):
        acc = hl.zeros([tm], dtype=torch.float32)
        begin = tc.begin * span
        for tn in hl.tile(begin, min(begin + span, n)):
            acc = acc + torch.sum(x[tm, tn].to(torch.float32), -1)
        part[tc.begin, tm] = acc
    hl.barrier()
    for tm2 in hl.tile(m, block_size=bm):
        total = hl.zeros([tm2], dtype=torch.float32)
        for tc2 in hl.tile(chunks, block_size=1):
            total = total + part[tc2.begin, tm2]
        top, _ = torch.topk(x[tm2, :], 1, dim=-1)
        out[tm2] = total + top.sum(-1)
    return out
