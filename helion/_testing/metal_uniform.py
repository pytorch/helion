"""Kernels for the uniform-operand collective's tests
(``test_metal_uniform_reduction.py``, ``test_metal_uniform_reduction_mps.py``):
a reduction over two thread axes, whose second stage reduces a value the same
along the first axis, the same added to a loop-carried accumulator, and a
reduction over the second axis of a value that keeps the first (which does
not take that collective)."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

#: The reductions ``two_axis`` runs, by name.
OPS = {
    "sum": torch.sum,
    "amax": torch.amax,
    "amin": torch.amin,
    "prod": torch.prod,
}


@helion.kernel(backend="metal", static_shapes=True)
def two_axis(x: torch.Tensor, op: str) -> torch.Tensor:
    """``out[m] = op(op(v, -1), -1)`` over ``x [M, G, L]``, a row of ``G``
    groups per threadgroup, one group per run of ``L`` lanes: the inner
    reduction is over the lanes (thread axis 0), the outer over the groups
    (axis 1), when the group block covers ``G``.  ``v`` is ``x`` itself for
    amax and amin, and ``x * x * 0.001 + 1`` for sum and prod: positive and
    near 1, so a product of a few hundred stays finite."""
    m, g, lanes = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m, block_size=1):
        for tg in hl.tile(g):
            v = x[tm, tg, :].to(torch.float32)
            w = v * v * 0.001 + 1.0
            if op == "sum":
                out[tm] = torch.sum(torch.sum(w, -1), -1)
            elif op == "amax":
                out[tm] = torch.amax(torch.amax(v, -1), -1)
            elif op == "amin":
                out[tm] = torch.amin(torch.amin(v, -1), -1)
            else:
                out[tm] = torch.prod(torch.prod(w, -1), -1)
    return out


def two_axis_reference(x: torch.Tensor, op: str) -> torch.Tensor:
    """``two_axis`` in float64 on the host."""
    v = x.double()
    if op in ("sum", "prod"):
        v = v * v * 0.001 + 1.0
    f = OPS[op]
    return f(f(v, -1), -1)


@helion.kernel(backend="metal", static_shapes=True)
def sums_in_loop(x: torch.Tensor) -> torch.Tensor:
    """``out[m] = sum over n of x[m, n, :].sum()``: a two-axis sum per tile
    of ``n``, added to a loop-carried accumulator."""
    m, n, _ = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m):
        acc = hl.zeros([tm], dtype=torch.float32)
        for tn in hl.tile(n):
            acc = acc + x[tm, tn, :].sum(-1).sum(-1)
        out[tm] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def column_sums(x: torch.Tensor) -> torch.Tensor:
    """``out[m, l] = x[m, :, l].sum()``: a sum over the groups (axis 1) of a
    value that keeps its lanes (axis 0)."""
    m, g, lanes = x.shape
    out = torch.empty([m, lanes], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m, block_size=1):
        for tg in hl.tile(g):
            out[tm, :] = torch.sum(x[tm, tg, :].to(torch.float32), 1)
    return out
