"""Kernels that sort or scan a row to which their loop also stores.

``test_cute_scan_lowering.py`` runs them in the thread model on the CPU and
``test_cute_scan_numerics.py`` on the GPU.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable


def sort_in_place(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        value, index = torch.sort(x[row, :], dim=-1)
        x[row, :] = value
        out[row, :] = index.to(out.dtype)


def sort_into_a_view(x: torch.Tensor, out: torch.Tensor) -> None:
    view = x.view(x.size(0), x.size(1))
    for row in hl.tile(x.size(0)):
        value, index = torch.sort(x[row, :], dim=-1, descending=True)
        view[row, :] = value
        out[row, :] = index.to(out.dtype)


def sort_into_the_next_columns(x: torch.Tensor, out: torch.Tensor) -> None:
    left, right = x[:, :-1], x[:, 1:]
    for row in hl.tile(x.size(0)):
        right[row, :], _ = torch.sort(left[row, :], dim=-1)


def sort_in_a_branch(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        if out[0, 0] == 0:
            value, _ = torch.sort(x[row, :], dim=-1)
            x[row, :] = value


def sort_later_rows(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        if row.begin + 1 < x.size(0):
            value, _ = torch.sort(x[row.begin + 1, :], dim=-1)
            x[row.begin + 1, :] = value


def clear_ahead_of_a_sort(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        loaded = x[row, :]
        x[row, :] = 0
        value, _ = torch.sort(loaded, dim=-1)
        out[row, :] = value


def clear_ahead_of_a_top_1(x: torch.Tensor, out: torch.Tensor) -> None:
    first = x[:, :1]
    for row in hl.tile(x.size(0)):
        loaded = first[row, :]
        first[row, :] = 0
        value, _ = torch.topk(loaded, 1, dim=-1)
        out[row, :1] = value


def sort_beside_a_sum(x: torch.Tensor, out: torch.Tensor) -> None:
    source = x.clone()
    for row in hl.tile(x.size(0)):
        value, _ = torch.sort(x[row, :], dim=-1)
        x[row, :] = value + source[row, :].sum(-1, keepdim=True)


def cumsum_in_place(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        for column in hl.tile(x.size(1)):
            x[row, column] = hl.cumsum(x[row, column], dim=1)


def cumsum_into(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        for column in hl.tile(x.size(1)):
            out[row, column] = hl.cumsum(x[row, column], dim=1)


def clear_ahead_of_a_cumsum(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        for column in hl.tile(x.size(1)):
            loaded = x[row, column]
            x[row, column] = 0
            out[row, column] = hl.cumsum(loaded, dim=1)


def cumsum_backwards_in_a_loop(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        total = x[row, :] * 0
        for _ in hl.grid(2):
            total = total + hl.cumsum(x[row, :], dim=1, reverse=True)
        x[row, :] = total


def cumsum_beside_a_gathered_row(x: torch.Tensor, out: torch.Tensor) -> None:
    picked = torch.arange(x.size(0), device=x.device).flip(0)
    source = x.clone()
    for row in hl.tile(x.size(0)):
        for column in hl.tile(x.size(1)):
            other = picked[row]
            loaded = x[row, column]
            x[row, column] = hl.cumsum(loaded, dim=1) + source[other, column]


def cumsum_of_a_sorted_row(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.sort(x[row, :], dim=-1)
        x[row, :] = hl.cumsum(value, dim=1)


def stored_row_results(
    kernel: Callable[..., None], x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``x`` and ``out``, which holds zeros, as ``kernel`` leaves them."""
    out = torch.zeros_like(x)
    if kernel is sort_in_place:
        return x.sort(-1).values, x.argsort(-1).to(x.dtype)
    if kernel is sort_into_a_view:
        order = x.argsort(-1, descending=True)
        return x.gather(-1, order), order.to(x.dtype)
    if kernel is sort_into_the_next_columns:
        return torch.cat((x[:, :1], x[:, :-1].sort(-1).values), -1), out
    if kernel is sort_in_a_branch:
        return x.sort(-1).values, out
    if kernel is sort_later_rows:
        return torch.cat((x[:1], x[1:].sort(-1).values)), out
    if kernel is clear_ahead_of_a_sort:
        return out, x.sort(-1).values
    if kernel is clear_ahead_of_a_top_1:
        return (
            torch.cat((out[:, :1], x[:, 1:]), -1),
            torch.cat((x[:, :1], out[:, 1:]), -1),
        )
    if kernel is sort_beside_a_sum:
        return x.sort(-1).values + x.sum(-1, keepdim=True), out
    if kernel is cumsum_in_place:
        return x.cumsum(1, dtype=x.dtype), out
    if kernel is cumsum_backwards_in_a_loop:
        return 2 * x.flip(1).cumsum(1, dtype=x.dtype).flip(1), out
    if kernel is cumsum_beside_a_gathered_row:
        return x.cumsum(1, dtype=x.dtype) + x.flip(0), out
    if kernel is cumsum_of_a_sorted_row:
        return x.sort(-1).values.cumsum(1, dtype=x.dtype), out
    assert kernel is clear_ahead_of_a_cumsum
    return out, x.cumsum(1, dtype=x.dtype)
