"""Kernels of several top-level loops, with what PyTorch computes for them: shared by the
tests that generate code (``test_cute_loop_launches.py``) and those that run it."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def scaled_softmax(x: torch.Tensor) -> torch.Tensor:
    """The second loop reads and overwrites what the first one stored."""
    scaled = torch.empty_like(x)
    m, n = x.shape
    for i, j in hl.tile([m, n]):
        scaled[i, j] = x[i, j] * 2
    hl.barrier()
    for r in hl.tile(m):
        scaled[r, :] = torch.softmax(scaled[r, :], dim=-1)
    return scaled


@helion.kernel(static_shapes=True)
def wider_above_64(x: torch.Tensor, n: int) -> torch.Tensor:
    """The rows that it returns end with a column of zeros where ``n`` is above 64."""
    rows, columns = x.shape
    scaled = x.new_zeros((rows, columns + (n > 64)))
    for i, j in hl.tile([rows, columns]):
        scaled[i, j] = x[i, j] * 2
    hl.barrier()
    for i, j in hl.tile([rows, columns]):
        scaled[i, j] = torch.exp(scaled[i, j])
    return scaled


@helion.kernel(static_shapes=True)
def centered_product(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A product into an argument, and then the means of its columns, which are returned."""
    means = torch.empty([out.size(1)], dtype=torch.float32, device=x.device)
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[i, k], w[k, j], acc=acc)
        out[i, j] = acc
    hl.barrier()
    for c in hl.tile(out.size(1)):
        means[c] = out[:, c].to(torch.float32).mean(0)
    return means


@helion.kernel(static_shapes=True)
def doubled_product(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.tile(out.shape):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[i, k], b[k, j])
        out[i, j] = acc.to(out.dtype)
    hl.barrier()
    for i, j in hl.tile(out.shape):
        out[i, j] = out[i, j] * 2


@helion.kernel(static_shapes=True)
def two_scales(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float) -> None:
    """Two loops that do not wait for each other, and nothing to return."""
    for i, j in hl.tile(a.shape):
        a[i, j] = x[i, j] * scale
    for r in hl.tile(b.size(0)):
        b[r] = x[r, :].amax(-1)


@helion.kernel(static_shapes=True)
def normalized_rows(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """No barrier: the second loop waits for the first one, whose sums it reads."""
    sums = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for r in hl.tile(x.size(0)):
        sums[r] = x[r, :].to(torch.float32).abs().sum(-1)
    for i, j in hl.tile(x.shape):
        out[i, j] = x[i, j] / sums[i, None]
    return out


@helion.kernel(static_shapes=True)
def weighted_counts(ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The first loop adds to zeros that the host function fills in."""
    counts = torch.zeros([weights.size(0)], dtype=torch.int32, device=ids.device)
    out = torch.empty_like(weights)
    for i in hl.tile(ids.size(0)):
        hl.atomic_add(counts, [ids[i]], 1)
    hl.barrier()
    for b in hl.tile(weights.size(0)):
        out[b] = counts[b].to(torch.float32) * weights[b]
    return out
