"""Jagged inputs and a reference shared by the two CuTe HSTU implementations."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import torch

from . import DEVICE

if TYPE_CHECKING:
    from collections.abc import Callable


def _hstu_keep(r: torch.Tensor, c: torch.Tensor, length: int) -> torch.Tensor:
    return r >= c


def _sequence_bounds(
    seq_offsets: torch.Tensor, *, pair_table: bool = False
) -> list[tuple[int, int]]:
    values = seq_offsets.tolist()
    if pair_table:
        return list(zip(values[0::2], values[1::2], strict=True))
    return list(itertools.pairwise(values))


def _stored_rows(length: int, max_seq_len: int) -> int:
    """Rows a kernel with a root ``if`` and no store skip writes per sequence."""
    return min(-(-length // 128) * 128, max_seq_len)


def _gated_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_offsets: torch.Tensor,
    *,
    alpha: float,
    max_seq_len: int,
    keep: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
    kv_end: str,
    pair_table: bool = False,
) -> torch.Tensor:
    """fp32 reference with the kernels' semantics.

    ``keep(r, c, length)`` is the ``where`` condition for row ``r`` and column
    ``c`` of a sequence; ``kv_end`` is ``"tile_end"`` when the KV loop runs to
    ``tile_q.end`` (128-row query tiles) or ``"seq_len"``. Rows the kernels
    never store keep the output's initial value (zero here). With
    ``pair_table`` the offsets are ``(start, end)`` pairs, the output starts as
    NaN and every row of an active query tile is stored (zeros past the length).
    """
    initial = float("nan") if pair_table else 0.0
    out = torch.full(v.shape, initial, dtype=torch.float32, device=v.device)
    scale = 1.0 / max_seq_len
    for start, end in _sequence_bounds(seq_offsets, pair_table=pair_table):
        length = end - start
        if pair_table:
            out[start : start + _stored_rows(length, max_seq_len)] = 0.0
        qb, kb, vb = (t[start:end].float().transpose(0, 1) for t in (q, k, v))
        scores = torch.nn.functional.silu(qb @ kb.transpose(1, 2) * alpha) * scale
        r = torch.arange(length, device=v.device)[:, None]
        c = torch.arange(length, device=v.device)[None, :]
        mask = keep(r, c, length)
        if kv_end == "tile_end":
            mask = mask & (c < torch.clamp((r // 128 + 1) * 128, max=max_seq_len))
        scores = torch.where(mask, scores, 0.0)
        out[start:end] = (scores @ vb).transpose(0, 1)
    return out


def _jagged_inputs(
    lengths: list[int], heads: int, head_dim: int, *, padding: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_offsets = torch.tensor(
        [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int64, device=DEVICE
    )
    total = int(seq_offsets[-1]) + padding
    q = torch.randn((total, heads, head_dim), dtype=torch.bfloat16, device=DEVICE)
    return q, torch.randn_like(q), torch.randn_like(q), seq_offsets
