"""Loops inside a root loop written with a ``torch.Size`` or another tuple,
or with an end written as ``None`` (an end left out).

Shared by the CPU tests (``test/test_device_loop_bounds.py``), their GPU twin
(``test/test_loops.py``) and Pallas's (``test/test_pallas.py``).  Each kernel
computes ``out[b, ...] = x[b, ...] * w[...] + 1`` at the elements its inner
loop visits and leaves the rest of ``out`` alone.
"""

from __future__ import annotations

from collections.abc import Callable
import math

import torch

import helion.language as hl


def tiles_over_a_size(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_b in hl.tile(x.size(0)):
        for tile_m, tile_n in hl.tile(w.size()):
            out[tile_b, tile_m, tile_n] = (
                x[tile_b, tile_m, tile_n] * w[tile_m, tile_n] + 1
            )
    return out


def tiles_of_explicit_sizes_over_a_size(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_b in hl.tile(x.size(0)):
        for tile_m, tile_n in hl.tile(w.size(), block_size=[8, 16]):
            out[tile_b, tile_m, tile_n] = (
                x[tile_b, tile_m, tile_n] * w[tile_m, tile_n] + 1
            )
    return out


def tiles_of_registered_sizes_over_a_size(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    block_m = hl.register_block_size(w.size(0))
    block_n = hl.register_block_size(w.size(1))
    for tile_b in hl.tile(x.size(0)):
        for tile_m, tile_n in hl.tile(w.size(), block_size=[block_m, block_n]):
            out[tile_b, tile_m, tile_n] = (
                x[tile_b, tile_m, tile_n] * w[tile_m, tile_n] + 1
            )
    return out


def tiles_over_a_3d_size(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_b in hl.tile(x.size(0)):
        for tile_l, tile_m, tile_n in hl.tile(w.size()):
            out[tile_b, tile_l, tile_m, tile_n] = (
                x[tile_b, tile_l, tile_m, tile_n] * w[tile_l, tile_m, tile_n] + 1
            )
    return out


def tiles_from_a_tuple_of_begins(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_b in hl.tile(x.size(0)):
        for tile_m, tile_n in hl.tile((2, 4), w.size()):
            out[tile_b, tile_m, tile_n] = (
                x[tile_b, tile_m, tile_n] * w[tile_m, tile_n] + 1
            )
    return out


def grid_over_a_size_with_steps(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_b in hl.tile(x.size(0)):
        for i, j in hl.grid((0, 0), w.size(), (2, 2)):
            out[tile_b, i, j] = x[tile_b, i, j] * w[i, j] + 1
    return out


def grid_over_lists_with_a_tuple_of_steps(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, n = w.size()
    for tile_b in hl.tile(x.size(0)):
        for i, j in hl.grid([0, 0], [m, n], (2, 2)):
            out[tile_b, i, j] = x[tile_b, i, j] * w[i, j] + 1
    return out


def grid_over_lists_with_a_list_of_steps(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, n = w.size()
    for tile_b in hl.tile(x.size(0)):
        for i, j in hl.grid([0, 0], [m, n], [2, 2]):
            out[tile_b, i, j] = x[tile_b, i, j] * w[i, j] + 1
    return out


def tiles_over_a_size_with_a_none_end(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_b in hl.tile(x.size(0)):
        for tile_m, tile_n in hl.tile(w.size(), None):
            out[tile_b, tile_m, tile_n] = (
                x[tile_b, tile_m, tile_n] * w[tile_m, tile_n] + 1
            )
    return out


def grid_over_a_size_with_a_none_end_and_steps(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile_b in hl.tile(x.size(0)):
        for i, j in hl.grid(w.size(), None, (2, 2)):
            out[tile_b, i, j] = x[tile_b, i, j] * w[i, j] + 1
    return out


Kernel = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

# Each kernel with the block sizes its config takes: the root loop's, then
# the inner loop's; registered sizes come first.
LOOPS_OVER_A_SIZE: tuple[tuple[Kernel, list[int]], ...] = (
    (tiles_over_a_size, [1, 16, 8]),
    (tiles_of_explicit_sizes_over_a_size, [1]),
    (tiles_of_registered_sizes_over_a_size, [8, 16, 1]),
    (tiles_over_a_3d_size, [1, 2, 16, 8]),
    (tiles_from_a_tuple_of_begins, [1, 16, 8]),
    (grid_over_a_size_with_steps, [1]),
    (grid_over_lists_with_a_tuple_of_steps, [1]),
    (grid_over_lists_with_a_list_of_steps, [1]),
    (tiles_over_a_size_with_a_none_end, [1, 16, 8]),
    (grid_over_a_size_with_a_none_end_and_steps, [1]),
)
STEPPED_GRIDS = (
    grid_over_a_size_with_steps,
    grid_over_lists_with_a_tuple_of_steps,
    grid_over_lists_with_a_list_of_steps,
    grid_over_a_size_with_a_none_end_and_steps,
)


def loop_args(
    fn: Kernel, device: torch.device | str, size: tuple[int, int] = (60, 28)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x``, ``w`` and a zeroed ``out`` for ``fn``, ``size`` in the dims the
    inner loop covers (by default no multiple of a block), and small
    integers, so that ``x * w + 1`` is exact."""
    inner = (2, *size) if fn is tiles_over_a_3d_size else size
    outer = (3, *inner)
    x = torch.arange(math.prod(outer), dtype=torch.float32, device=device)
    w = torch.arange(math.prod(inner), dtype=torch.float32, device=device)
    x, w = (x % 97).reshape(outer), (w % 13).reshape(inner) + 1
    return x, w, torch.zeros_like(x)


def loop_expected(fn: Kernel, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """What ``fn`` leaves in the zeroed ``out`` of ``loop_args``."""
    full = x * w + 1
    expected = torch.zeros_like(x)
    if fn is tiles_from_a_tuple_of_begins:
        expected[:, 2:, 4:] = full[:, 2:, 4:]
    elif fn in STEPPED_GRIDS:
        expected[:, ::2, ::2] = full[:, ::2, ::2]
    else:
        return full
    return expected
