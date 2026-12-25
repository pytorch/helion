"""Kernels whose lane loops are split into sweeps that share values.

``online_softmax_stats``, for the lane-load stash: over an ``hl.tile`` loop the
block max and the sum of ``exp(x - max)`` are two passes over the thread's lanes,
the second reading the elements the first loaded
(``test/test_cute_stash_lane_loads.py`` on the CPU).

The others reduce over a dimension that every thread walks in a lane loop.  Up to
``two_products_and_row_sums``, for the register stash
(``test/test_cute_lane_stash_values.py`` renders them on the CPU), they reduce matrix
products, which run in a first sweep and leave their results for the later ones.  From
``halved_row_sums`` on, they update a reduction's result or its input.

``test/test_cute_lane_loop_reduce_two_pass.py`` runs them all on a GPU.
"""

from __future__ import annotations

import torch

import helion.language as hl


def online_softmax_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's max and sum of ``exp(x - max)``, one block at a time."""
    rows, n = x.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(n):
            v = x[tile_r, tile_v].to(torch.float32)
            new_max = torch.maximum(run_max, torch.amax(v, dim=-1))
            run_sum = run_sum * torch.exp(run_max - new_max) + torch.sum(
                torch.exp(v - new_max[:, None]), dim=-1
            )
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


def scaled_first_half(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The row sums of ``a @ b`` with the first half of its products scaled
    before the second half is computed."""
    out = torch.empty([a.size(0)], dtype=torch.float32, device=a.device)
    half = a.size(1) // 2
    for rows in hl.tile(a.size(0)):
        first = hl.zeros([rows, b.size(1)], dtype=torch.float32)
        for k in hl.tile(0, half):
            first = hl.dot(a[rows, k], b[k, :], acc=first)
        scaled = first * 0.5
        second = hl.zeros([rows, b.size(1)], dtype=torch.float32)
        for k in hl.tile(half, a.size(1)):
            second = hl.dot(a[rows, k], b[k, :], acc=second)
        out[rows] = (scaled + second).sum(-1)
    return out


def running_product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The row sums of ``a @ b`` plus half of what its first half adds up to:
    one sum, read after both of its loops."""
    out = torch.empty([a.size(0)], dtype=torch.float32, device=a.device)
    half = a.size(1) // 2
    for rows in hl.tile(a.size(0)):
        product = hl.zeros([rows, b.size(1)], dtype=torch.float32)
        for k in hl.tile(0, half):
            product = hl.dot(a[rows, k], b[k, :], acc=product)
        early = product * 0.5
        for k in hl.tile(half, a.size(1)):
            product = hl.dot(a[rows, k], b[k, :], acc=product)
        out[rows] = (early + product).sum(-1)
    return out


def whole_products(
    a: torch.Tensor, b: torch.Tensor, start: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """The row sums and maxima of ``start + a @ b`` as integers.  The product is
    fp32, its elements int32 and the sums int64."""
    total = torch.empty([a.size(0)], dtype=torch.int64, device=a.device)
    largest = torch.empty([a.size(0)], dtype=torch.int32, device=a.device)
    for rows in hl.tile(a.size(0)):
        product = start[rows, :]
        for k in hl.tile(a.size(1)):
            product = hl.dot(a[rows, k], b[k, :], acc=product)
        whole = product.to(torch.int32)
        total[rows] = whole.sum(-1)
        largest[rows] = whole.amax(-1)
    return total, largest


def two_products_and_row_sums(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """``s - x @ y / 2``, with ``s`` the row sums of ``x @ y / 2 + x @ z``.

    On static tiles with several columns per thread, a universal MMA can compute
    the first product, which it leaves in shared memory, and a scalar loop over
    several threads the second."""
    m, k = x.size()
    out = torch.empty([m, y.size(1)], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile(out.shape):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        half = acc * 0.5
        more = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_l in hl.tile(k):
            pairs = x[tile_m, tile_l].unsqueeze(-1) * z[tile_l, tile_n].unsqueeze(0)
            more = more + pairs.sum(1)
        out[tile_m, tile_n] = (half + more).sum(1, keepdim=True) - half
    return out


def halved_row_sums(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` minus its row sums, which a loop halves twice."""
    out = torch.empty([a.size(0), b.size(1)], dtype=torch.float32, device=a.device)
    for rows, cols in hl.tile(out.shape):
        product = hl.zeros([rows, cols], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            product = hl.dot(a[rows, k], b[k, cols], acc=product)
        total = product.sum(-1)
        for _step in hl.grid(2):
            total = total * 0.5 + 1.0
        out[rows, cols] = product - total[:, None]
    return out


def row_sums_plus_elements(x: torch.Tensor, scale: int) -> torch.Tensor:
    """The row sums of ``x``, with each element of the row added in a branch."""
    out = torch.empty_like(x)
    for rows, cols in hl.tile(x.shape):
        row = x[rows, cols]
        state = row.sum(-1)[:, None].expand_as(row)
        if scale > 0:
            state = state + row * scale
        out[rows, cols] = state
    return out


def row_sums_around_a_loop(x: torch.Tensor) -> torch.Tensor:
    """What a loop makes of ``x``, plus the row sums before it minus those after."""
    out = torch.empty_like(x)
    for rows, cols in hl.tile(x.shape):
        state = x[rows, cols]
        before = state.sum(-1)
        for _step in hl.grid(2):
            state = state * 0.5 + 1.0
        after = state.sum(-1)
        out[rows, cols] = state + (before - after)[:, None]
    return out


def weighted_row_sums_in_place(x: torch.Tensor) -> torch.Tensor:
    """``x`` minus the row sums of ``x * x.sum(0)``.  ``x`` itself goes up by one."""
    out = torch.empty_like(x)
    for rows, cols in hl.tile(x.shape):
        value = x[rows, cols]
        x[rows, cols] = value + 1.0
        weighted = value * value.sum(0)[None, :]
        out[rows, cols] = value - weighted.sum(-1)[:, None]
    return out


def row_sums_around_a_stored_loop(x: torch.Tensor) -> torch.Tensor:
    """``x`` minus the row sums of ``x * x.sum(0)`` before and after a loop, which
    leaves its own values in ``x``."""
    out = torch.empty_like(x)
    for rows, cols in hl.tile(x.shape):
        value = x[rows, cols]
        weighted = value * value.sum(0)[None, :]
        before = weighted.sum(-1)
        for _step in hl.grid(2):
            weighted = weighted * 0.5 + 1.0
            x[rows, cols] = weighted
        out[rows, cols] = value - (before + weighted.sum(-1))[:, None]
    return out
