"""Matmuls whose epilogue stores row reductions of the accumulator per tile.

``mm_relu_rowsum`` stores ``relu(acc)`` and the row sums of each output
tile; ``mm_row_stats`` stores the rounded output and the sum, sum of squares
and maximum of its rows (LayerNorm statistics and a log-softmax maximum),
which ride the output's store; ``mm_acc_stats`` stores the same statistics
of the accumulator itself, which walk; ``mm_rowsum`` stores the row sums
alone, over a tunable N tile whose width also sizes the partials;
``mm_rowsum_then_relu`` stores the row sums before the pointwise output;
``mm_res_ln_stats`` stores ``bias + residual`` beside the LayerNorm sums of
that stored value (its auxiliary loads ride along). Each partial is
``part[tile_m, tile_n.id]``: one value per row and N tile, which the caller
folds over the N tiles (``reference_partials`` computes them in torch).
``staged_rounded_row_sum`` stores a rounded sum and uses it in the matrix output.
``staged_row_sum_into`` subtracts a row sum and stores into a matrix view.
``staged_pair_config`` exercises the reduction across paired CTAs. ``full_width_store``
writes the complete sum to a vector with an optional matrix output.
``bmm_xy_partials`` stores the rounded matrix and reduces the same tile
in both directions, testing a mask shared by the two reductions.
``bounded_tile_sum`` and ``bounded_tile_amax`` store one sum or maximum per
tile, where the kernel bounds the rows of a tile by ``limit``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Any

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_relu_rowsum(
    x: torch.Tensor, w: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = torch.relu(acc).to(x.dtype)
        part[tile_m, tile_n.id] = torch.sum(acc, dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_row_stats(
    x: torch.Tensor,
    w: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    mx: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        v = acc.to(x.dtype)
        out[tile_m, tile_n] = v
        vf = v.to(torch.float32)
        s1[tile_m, tile_n.id] = torch.sum(vf, 1)
        s2[tile_m, tile_n.id] = torch.sum(vf * vf, 1)
        mx[tile_m, tile_n.id] = torch.amax(vf, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_acc_stats(
    x: torch.Tensor,
    w: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    mx: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
        s1[tile_m, tile_n.id] = torch.sum(acc, 1)
        s2[tile_m, tile_n.id] = torch.sum(acc * acc, 1)
        mx[tile_m, tile_n.id] = torch.amax(acc, 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_rowsum_then_relu(
    x: torch.Tensor, w: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m, tile_n.id] = torch.sum(acc, dim=-1)
        out[tile_m, tile_n] = torch.relu(acc).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_res_ln_stats(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    res: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    h = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        g = (acc + bias[tile_n].to(torch.float32)).to(x.dtype).to(torch.float32)
        v = (g + res[tile_m, tile_n].to(torch.float32)).to(x.dtype)
        h[tile_m, tile_n] = v
        vf = v.to(torch.float32)
        s1[tile_m, tile_n.id] = torch.sum(vf, 1)
        s2[tile_m, tile_n.id] = torch.sum(vf * vf, 1)
    return h


def ln_args(
    m: int, n: int, *, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 ``bias`` [N] and ``res`` [M, N] for ``mm_res_ln_stats``."""
    generator = torch.Generator(device="cpu").manual_seed(1)
    bias = (torch.randn(n, generator=generator) * 0.1).to(torch.bfloat16)
    res = torch.randn(m, n, generator=generator).to(torch.bfloat16)
    return bias.to(device), res.to(device)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_rowsum(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    block_n = hl.register_block_size(n)
    part = torch.empty(
        [m, helion.cdiv(n, block_n)], dtype=torch.float32, device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        part[tile_m, tile_n.id] = torch.sum(acc, dim=-1)
    return part


def matmul_args(
    m: int, n: int, k: int, *, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 ``x`` [M, K] and ``w`` [K, N] scaled to keep the sums O(sqrt(N))."""
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(m, k, generator=generator).to(torch.bfloat16)
    w = (torch.randn(k, n, generator=generator) / k**0.5).to(torch.bfloat16)
    return x.to(device), w.to(device)


def partials(
    m: int, n: int, block_n: int, count: int, *, device: torch.device | str
) -> list[torch.Tensor]:
    """``count`` FP32 [M, cdiv(N, block_n)] partial buffers, filled with NaN so
    a partial the kernel never writes shows."""
    return [
        torch.full((m, -(-n // block_n)), float("nan"), device=device)
        for _ in range(count)
    ]


def reference_partials(y: torch.Tensor, block_n: int, reduction: str) -> torch.Tensor:
    """The per-(row, N tile) ``"sum"`` or ``"max"`` of ``y``'s rows, the
    columns past N reading the reduction's identity."""
    m, n = y.shape
    tiles = -(-n // block_n)
    identity = 0.0 if reduction == "sum" else -math.inf
    padded = torch.nn.functional.pad(y, (0, tiles * block_n - n), value=identity)
    blocks = padded.view(m, tiles, block_n)
    return blocks.sum(-1) if reduction == "sum" else blocks.amax(-1)


def configured(bound: BoundKernel, overrides: dict[str, object]) -> helion.Config:
    """``bound``'s default config with ``overrides``: an explicit tile and
    schedule replace the default's own persistence model and CTA group."""
    config = bound.config_spec.default_config().config
    if overrides:
        config = {
            key: value
            for key, value in config.items()
            if key not in ("tcgen05_persistence_model", "tcgen05_cta_group")
        }
    return helion.Config.from_dict({**config, **overrides})


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def staged_rounded_row_sum(
    x: torch.Tensor, wt: torch.Tensor, sums: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        v = acc.to(x.dtype).float()
        s = torch.sum(v, 1).to(sums.dtype)
        sums[tile_m, tile_n.id] = s
        y[tile_m, tile_n] = (v + s[:, None].float()).to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def biased_row_sums(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    (m, k), n = a.shape, b.size(1)
    block_n = hl.register_block_size(n)
    sums = torch.empty(
        [m, helion.cdiv(n, block_n)], dtype=torch.float32, device=a.device
    )
    for i, j in hl.tile((m, n), block_size=(None, block_n)):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, a[i, t], b[t, j])
        if bias.ndim == 2:
            r = bias[i, j].float()
        elif bias.size(0) == n:
            r = bias[j].float()
        else:
            r = bias[i][:, None].float()
        sums[i, j.id] = torch.sum((acc + r).to(a.dtype).float(), -1)
    return sums


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def staged_row_sum_into(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for i in hl.tile(x.size(0)):
        acc = hl.zeros([i, w.size(0)], dtype=torch.float32)
        for t in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[i, t], w[:, t].T)
        y = acc.to(out.dtype).float()
        out[i, :] = (y - y.sum(1)[:, None]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def packed_signs(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, scale: torch.Tensor
) -> None:
    """Two 4-bit codes in each byte of out, and one scale for 16 columns."""
    m, k = x.size()
    for i, j in hl.tile([m, w.size(1)], block_size=[None, 128]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, x[i, t], w[t, j])
        groups = j.block_size // 16
        # pyrefly: ignore [bad-argument-type]
        y = acc.reshape(i, groups, 16)
        peak = torch.amax(torch.abs(y), -1)
        # pyrefly: ignore [bad-argument-type]
        code = torch.where((y / (peak[:, :, None] + 1e-6)).reshape(i, j) > 0.0, 3, 1)
        # pyrefly: ignore [bad-argument-type]
        pairs = code.reshape(i, j.block_size // 2, 2)
        packed = torch.sum(pairs << (hl.arange(0, 2) * 4)[None, None, :], -1)
        columns = j.begin // 2 + hl.arange(0, j.block_size // 2)
        out[i, columns] = packed.to(torch.uint8)
        scale[i, j.begin // 16 + hl.arange(0, groups)] = peak


def staged_pair_config() -> helion.Config:
    return helion.Config(
        block_sizes=[128, 64],
        pid_type="persistent_blocked",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def full_width_stats(
    a: torch.Tensor,
    b: torch.Tensor,
    y: torch.Tensor,
    sums: torch.Tensor,
    mean: hl.constexpr,
) -> None:
    m, k = a.size()
    n = b.size(1)
    for i in hl.tile(m):
        acc = hl.zeros([i, n], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, a[i, t], b[t, :])
        v = acc.to(a.dtype)
        y[i, :] = v
        sums[i] = torch.mean(v.float(), -1) if mean else torch.sum(v.float(), -1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def full_width_store(
    x: torch.Tensor, wt: torch.Tensor, side: hl.constexpr
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = wt.size(1)
    sums = torch.empty([m], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device) if side else None
    for i in hl.tile(m):
        acc = hl.zeros([i, n], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, x[i, t], wt[t, :])
        v = acc.to(x.dtype).float()
        if out is not None:
            out[i, :] = torch.relu(v).to(x.dtype)
        sums[i] = torch.sum(v, 1).to(x.dtype)
    if out is not None:
        return out, sums
    return sums


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def batched_row_partials(
    a: torch.Tensor, w: torch.Tensor, out: torch.Tensor | None
) -> torch.Tensor:
    b, m, k = a.shape
    n = w.size(2)
    bm = hl.register_block_size(m)
    bn = hl.register_block_size(n)
    rows = torch.empty((b, m, helion.cdiv(n, bn)), dtype=torch.float32, device=a.device)
    for z, i, j in hl.tile([b, m, n], block_size=[1, bm, bn]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[z.begin, i, r], w[z.begin, r, j])
        if out is not None:
            out[z.begin, i, j] = acc.to(out.dtype)
        rows[z.begin, i, j.id] = acc.sum(1)
    return rows


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def bmm_xy_partials(
    a: torch.Tensor, w: torch.Tensor, post: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, m, k = a.shape
    n = w.size(2)
    bm = hl.register_block_size(m)
    bn = hl.register_block_size(n)
    x = torch.empty((b, m, helion.cdiv(n, bn)), dtype=torch.float32, device=a.device)
    y = torch.empty((b, helion.cdiv(m, bm), n), dtype=torch.float32, device=a.device)
    out = torch.empty((b, m, n), dtype=a.dtype, device=a.device)
    for z, i, j in hl.tile([b, m, n], block_size=[1, bm, bn]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[z.begin, i, r], w[z.begin, r, j])
        low = acc.to(a.dtype)
        out[z.begin, i, j] = low
        v = low.float()
        if post == "max":
            x[z.begin, i, j.id] = v.amax(1)
            y[z.begin, i.id, j] = v.amax(0)
        else:
            x[z.begin, i, j.id] = v.sum(1)
            s = v.sum(0)
            y[z.begin, i.id, j] = s.relu() if post == "relu" else s
    return out, x, y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def bounded_tile_amax(
    x: torch.Tensor, wt: torch.Tensor, limit: hl.constexpr, min_n: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    # pyrefly: ignore [bad-argument-type]
    bm = hl.register_block_size(16, limit)
    # pyrefly: ignore [bad-argument-type]
    bn = hl.register_block_size(min_n, n)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    pmax = torch.empty(
        [helion.cdiv(m, bm), helion.cdiv(n, bn)],
        dtype=torch.float32,
        device=x.device,
    )
    for tm, tn in hl.tile([m, n], block_size=[bm, bn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        g = acc.to(x.dtype)
        out[tm, tn] = g
        pmax[tm.id, tn.id] = torch.amax(torch.abs(g.to(torch.float32)), [0, 1])
    return out, pmax


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def bounded_tile_sum(
    x: torch.Tensor, wt: torch.Tensor, limit: hl.constexpr, min_n: hl.constexpr
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    # pyrefly: ignore [bad-argument-type]
    bm = hl.register_block_size(16, limit)
    # pyrefly: ignore [bad-argument-type]
    bn = hl.register_block_size(min_n, n)
    psum = torch.empty(
        [helion.cdiv(m, bm), helion.cdiv(n, bn)],
        dtype=torch.float32,
        device=x.device,
    )
    for tm, tn in hl.tile([m, n], block_size=[bm, bn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        psum[tm.id, tn.id] = torch.sum(acc.to(x.dtype).to(torch.float32), [0, 1])
    return psum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def grouped_rotary(
    x: torch.Tensor,
    w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Every group's pairs of columns, normalized and rotated by an angle per row.

    w[group, pair, 2, k] and out[m, group, pair, 2] keep a pair together."""
    m, k = x.size()
    pairs = w.size(1)
    for group, i in hl.tile([w.size(0), m], block_size=[1, None]):
        even = hl.zeros([i, pairs], dtype=torch.float32)
        odd = hl.zeros([i, pairs], dtype=torch.float32)
        for t in hl.tile(k):
            row = x[i, t]
            even = torch.addmm(even, row, w[group.begin, :, 0, t].T)
            odd = torch.addmm(odd, row, w[group.begin, :, 1, t].T)
        square = torch.sum(even * even, -1) + torch.sum(odd * odd, -1)
        # pyrefly: ignore [no-matching-overload]
        scale = torch.rsqrt(square / (2 * pairs) + 1e-5).reshape([i, 1])
        a, b = even * scale, odd * scale
        c, s = cos[i, :].to(torch.float32), sin[i, :].to(torch.float32)
        out[i, group.begin, :, 0] = (c * a - s * b).to(out.dtype)
        out[i, group.begin, :, 1] = (s * a + c * b).to(out.dtype)


def grouped_config(
    block_m: int, factor: int, *, ab_stages: int | None = None
) -> helion.Config:
    """One CTA of 128 rows or a pair of 256, over ``factor`` groups of columns."""
    paired = block_m == 256
    stages: dict[str, Any] = (
        {} if ab_stages is None else {"tcgen05_ab_stages": ab_stages}
    )
    return helion.Config(
        block_sizes=[block_m, 64],
        tcgen05_tile_factor=factor,
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_strategy="role_local_monolithic",
        tcgen05_layout_strategy="default",
        tcgen05_cta_group="two" if paired else "auto",
        tcgen05_cluster_m=2 if paired else 1,
        tcgen05_c_stages=2,
        **stages,
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scale_by_row_sum(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.size()
    n = w.size(0)
    for i in hl.tile(m):
        acc = hl.zeros([i, n], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, x[i, t], w[:, t].T)
        y = acc.to(x.dtype).float()
        out[i, :] = (y * y.sum(1)[:, None]).to(x.dtype)
