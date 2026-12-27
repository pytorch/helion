"""Matmul kernels of the MMA-DAG lowering whose operand, table or stored
tensor is indexed by a scalar entry that can be negative.

A Python int in a subscript counts from the end of its dim, written as a
literal or held by an int argument, a host statement or a loop's coordinate.
The kernels put such an entry where the lowering places a tile: in the left
operand of the matmul, in a table whose element picks the operand's plane, and
in the stored tensor.  ``PLANES`` is the size of the indexed dim.
"""

from __future__ import annotations

import torch

import helion.language as hl

PLANES = 5
EDGE = 64


def int_entry(x: torch.Tensor, y: torch.Tensor, i: int) -> torch.Tensor:
    """``x[i] @ y``: the entry is an int argument."""
    m, k, n = x.size(1), x.size(2), y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[i, tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def literal_entry(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x[-1] @ y``: the entry is a negative literal."""
    m, k, n = x.size(1), x.size(2), y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[-1, tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def host_entry(x: torch.Tensor, y: torch.Tensor, i: int) -> torch.Tensor:
    """``x[i - 1] @ y``: the entry is a host statement's value."""
    m, k, n = x.size(1), x.size(2), y.size(1)
    j = i - 1
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[j, tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def grid_entry(x: torch.Tensor, y: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    """The sum of ``x[b] @ y`` over ``range(lo, hi)``: the entry is the
    coordinate of a grid loop that may start below zero."""
    m, k, n = x.size(1), x.size(2), y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for b in hl.grid(lo, hi):
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[b, tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def reversed_entry(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The sum of ``x[planes - 1 - b] @ y`` over the planes: the entry is
    never negative, which the loop's range shows and its begin does not."""
    planes, m, k, n = x.size(0), x.size(1), x.size(2), y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for b in hl.grid(planes):
            for tile_k in hl.tile(k):
                acc = torch.addmm(
                    acc, x[planes - 1 - b, tile_m, tile_k], y[tile_k, tile_n]
                )
        out[tile_m, tile_n] = acc
    return out


def table_entry(
    x: torch.Tensor, y: torch.Tensor, order: torch.Tensor, i: int
) -> torch.Tensor:
    """``x[order[i]] @ y``: the entry indexes the table whose element picks
    the plane."""
    m, k, n = x.size(1), x.size(2), y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        page = order[i]
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[page, tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def stored_entry(
    k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, i: int
) -> torch.Tensor:
    """``out[i]`` takes the sum of ``k[t].T @ v[t]``: the entry indexes the
    stored tensor."""
    planes, d, dv = k.size(0), k.size(2), v.size(2)
    for tile_d, tile_dv in hl.tile([d, dv]):
        acc = hl.zeros([tile_d, tile_dv], dtype=torch.float32)
        for t in hl.grid(planes):
            acc = hl.dot(k[t, :, tile_d].transpose(-2, -1), v[t, :, tile_dv], acc=acc)
        out[i, tile_d, tile_dv] = acc.to(out.dtype)
    return out


def mirrored_batch(a: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A program of the tile's shape stored at the mirrored batch: a scalar
    store subscript that is an expression of the tile's begin."""
    batches = a.shape[0]
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = acc.to(torch.float64)
        out[batches - 1 - e, m, n] = (torch.sin(v) + torch.cos(v)).to(torch.bfloat16)
    return out


def operands(
    device: torch.device | str = "cpu", *, values: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` of ``PLANES`` planes and ``y``, bf16; with ``values`` each plane
    of ``x`` is its own number, so that a product names the plane it read."""
    x = torch.empty((PLANES, EDGE, EDGE), dtype=torch.bfloat16, device=device)
    y = torch.empty((EDGE, EDGE), dtype=torch.bfloat16, device=device)
    if values:
        x[:] = torch.arange(1, PLANES + 1, device=device)[:, None, None]
        y[:] = torch.eye(EDGE, device=device)
    return x, y
