"""Softmax kernels for the cluster online-pair rewrite and its guards.

Two have a row scalar that control flow binds again: ahead of ``ast_rename``
such a variable has several names, which the rewrite has to treat as one.
``softmax_shifted_by_max_of_negated`` sums exponentials of other values than
its max reduced, so a CTA's own maximum does not bound them.
``test/test_cute_online_cluster_compatibility.py`` renders the kernels on the
CPU, ``test/test_cute_cluster_online_pair.py`` runs them.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, fast_math=True)
def softmax_with_scalar_from_write_sweep(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The write sweep's loop also binds the row scalar ``twice``, read
    behind the loop: ``twice = 2 * sum(exp(x - max(x)))``."""
    m, n = x.size()
    out = torch.empty_like(x)
    sums = torch.empty([m], dtype=torch.float32, device=x.device)
    block_size_m = hl.register_block_size(m)
    block_size_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_size_m):
        mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_size_n):
            mi = torch.maximum(mi, torch.amax(x[tile_m, tile_n], dim=1))
        di = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_size_n):
            di = di + torch.exp(x[tile_m, tile_n] - mi[:, None]).sum(dim=1)
        twice = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_size_n):
            out[tile_m, tile_n] = (
                torch.exp(x[tile_m, tile_n] - mi[:, None]) / di[:, None]
            )
            twice = di * 2.0
        sums[tile_m] = twice
    return out, sums


@helion.kernel(backend="cute", static_shapes=True)
def softmax_with_scale_rebound_between_sweeps(
    x: torch.Tensor, flag: int
) -> torch.Tensor:
    """``exp(x * c - max(x * c)) / sum`` whose row scalar ``c`` a branch
    negates between the max sweep and the sum sweep, so the sum's terms are
    not the values the max reduced."""
    m, n = x.size()
    out = torch.empty_like(x)
    block_size_m = hl.register_block_size(m)
    block_size_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_size_m):
        c = hl.full([tile_m], 1.0, dtype=x.dtype)
        mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_size_n):
            mi = torch.maximum(mi, torch.amax(x[tile_m, tile_n] * c[:, None], dim=1))
        if flag > 0:
            c = c * -1.0
        di = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_size_n):
            di = di + torch.exp(x[tile_m, tile_n] * c[:, None] - mi[:, None]).sum(dim=1)
        for tile_n in hl.tile(n, block_size=block_size_n):
            out[tile_m, tile_n] = (
                torch.exp(x[tile_m, tile_n] * c[:, None] - mi[:, None]) / di[:, None]
            )
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=True)
def softmax_shifted_by_max_of_negated(x: torch.Tensor) -> torch.Tensor:
    """``exp(x - max(-x)) / sum``: the sum's minuend ``x`` is not the value
    ``-x`` that the max reduced."""
    m, n = x.size()
    out = torch.empty_like(x)
    block_size_m = hl.register_block_size(m)
    block_size_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_size_m):
        mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_size_n):
            mi = torch.maximum(mi, torch.amax(x[tile_m, tile_n] * -1.0, dim=1))
        di = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_size_n):
            di = di + torch.exp(x[tile_m, tile_n] - mi[:, None]).sum(dim=1)
        for tile_n in hl.tile(n, block_size=block_size_n):
            out[tile_m, tile_n] = (
                torch.exp(x[tile_m, tile_n] - mi[:, None]) / di[:, None]
            )
    return out


@helion.kernel(backend="cute")
def softmax_two_pass_kernel(x: torch.Tensor) -> torch.Tensor:
    """Unguarded recurrence. A leading all--inf tile poisons the sum."""
    m, n = x.size()
    out = torch.empty_like(x)
    block_size_m = hl.register_block_size(m)
    block_size_n = hl.register_block_size(n)
    for tile_m in hl.tile(m, block_size=block_size_m):
        mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        di = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_size_n):
            values = x[tile_m, tile_n]
            local_amax = torch.amax(values, dim=1)
            mi_next = torch.maximum(mi, local_amax)
            di = di * torch.exp(mi - mi_next) + torch.exp(
                values - mi_next[:, None]
            ).sum(dim=1)
            mi = mi_next
        for tile_n in hl.tile(n, block_size=block_size_n):
            values = x[tile_m, tile_n]
            out[tile_m, tile_n] = torch.exp(values - mi[:, None]) / di[:, None]
    return out
