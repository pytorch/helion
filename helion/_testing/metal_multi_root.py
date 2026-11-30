"""Kernels the Metal multi-root tests share: the CPU-only module
(``test/test_metal_multi_root.py``) reads the code generated for them and the
GPU one (``test/test_metal.py``) runs them."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="metal", static_shapes=True)
def update_then_scale(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Two roots and no barrier: the first updates ``x`` in place, the second
    scales ``y``.  Tiles of different sizes lay them out in different
    threads, and both run in the wider root's threadgroup."""
    out = torch.empty_like(y)
    for t in hl.tile(x.size(0)):
        x[t] = x[t] * 2.0 + 1.0
    for t in hl.tile(y.size(0)):
        out[t] = y[t] * 0.5
    return out


@helion.kernel(backend="metal", static_shapes=True)
def matmul_then_scale(
    x: torch.Tensor, w: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A matmul root beside an elementwise one, without a barrier."""
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    ys = torch.empty_like(y)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        out[tm, tn] = acc
    for t in hl.tile(y.size(0)):
        ys[t] = y[t] * 2.0
    return out, ys


@helion.kernel(backend="metal", static_shapes=True)
def update_beside_rowsum(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """An in-place update beside a row sum, without a barrier.  The sum's
    reduction takes the threadgroup's threads, and every root runs its
    setup, so the update's recorded layout is as wide."""
    s = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for t in hl.tile(y.size(0)):
        y[t] = y[t] * 2.0 + 1.0
    for tm in hl.tile(x.size(0)):
        s[tm] = x[tm, :].sum(-1)
    return s


@helion.kernel(backend="metal", static_shapes=True)
def update_then_read_in_tiles(c: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """One root: each program updates its element of ``c`` in place, then the
    threads of a loop whose tiles take them read it back.  The update
    depends on none of those threads, so each would apply it."""
    out = torch.empty_like(y)
    for t in hl.tile(c.size(0)):
        c[t] = c[t] * 2.0 + 1.0
        for ty in hl.tile(y.size(1)):
            out[t, ty] = y[t, ty] + c[t][:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def argmax_bump(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Each row bumps the element of ``y`` its argmax picks: the update's
    address varies over the rows' threads, though a collective computes it."""
    for tm in hl.tile(x.size(0)):
        i = torch.argmax(x[tm, :], dim=1)
        y[i] = y[i] + 1.0
    return y


@helion.kernel(backend="metal", static_shapes=True)
def scale_beside_update_then_read(
    x: torch.Tensor, c: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Two roots and no barrier: ``x`` scaled in place, beside the root of
    :func:`update_then_read_in_tiles`."""
    out = torch.empty_like(y)
    for t in hl.tile(x.size(0)):
        x[t] = x[t] * 0.5
    for t in hl.tile(c.size(0)):
        c[t] = c[t] * 2.0 + 1.0
        for ty in hl.tile(y.size(1)):
            out[t, ty] = y[t, ty] + c[t][:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def scatter_beside_scale(
    x: torch.Tensor, out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Two roots without a barrier: each row of the first scatters 1.0 into
    ``out`` at an index summed over a loop, beside an elementwise root.  The
    scatter's address reaches its row's thread only through the sum the
    loop carries."""
    ys = torch.empty_like(y)
    for t in hl.tile(x.size(0)):
        acc = hl.zeros([t], dtype=torch.int64)
        for tk in hl.tile(x.size(1)):
            acc = acc + x[t, tk].sum(-1)
        out[acc] = 1.0
    for t2 in hl.tile(y.size(0)):
        ys[t2] = y[t2] * 2.0
    return ys


@helion.kernel(backend="metal", static_shapes=True)
def grid_beside_row(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two roots without a barrier: a 2-D tile beside a 1-D one, whose
    per-axis maximum can outgrow a threadgroup."""
    out_x = torch.empty_like(x)
    out_y = torch.empty_like(y)
    for tm, tn in hl.tile(x.size()):
        out_x[tm, tn] = x[tm, tn] * 2.0
    for t in hl.tile(y.size(0)):
        out_y[t] = y[t] * 0.5
    return out_x, out_y


@helion.kernel(backend="metal", static_shapes=True)
def write_then_read_back(
    x: torch.Tensor, s_src: torch.Tensor, s: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two roots without a barrier: each tile of the first writes its rows of
    ``s``, then every thread of the tile reads its row back to scale ``x``;
    the second scales ``y``.  Writing a row depends on no column thread, but
    each thread reads back what it wrote, so no thread the first root lays
    out may skip the write."""
    out = torch.empty_like(x)
    out_y = torch.empty_like(y)
    for tm, tn in hl.tile(x.size()):
        s[tm] = s_src[tm] * 2.0
        out[tm, tn] = x[tm, tn] * s[tm][:, None]
    for t in hl.tile(y.size(0)):
        out_y[t] = y[t] * 0.5
    return out, out_y
