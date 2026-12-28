"""Collapsed attention kernels with a pointwise stage, for the CuTe tests of
the collapsed flex envelope (``helion._compiler.cute.collapsed_flex_match``).

Shared by the code generation checks of ``test/test_cute_collapsed_flex.py``
and their GPU twins in ``test/test_cute_collapsed_flex_gpu.py``: the kernel
templates (the attention-gym form: ``[B*H, S, D]`` views, one static KV loop,
the online softmax in base 2 with its starts as arguments), the stages they
are called with and a whole-row reference of the kernel's statements.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import helion
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

LOG2E = 1.44269504
SENTINEL = -1e30


@helion.kernel(backend="cute", static_shapes=True)
def collapsed_attention(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
    stage: Callable[..., torch.Tensor],
    m_start: float,
    l_start: float,
) -> torch.Tensor:
    """Attention over ``[B*H, S, D]`` views with ``stage`` between the QK
    matmul and the softmax; K/V may hold fewer heads (grouped queries)."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    group = hl.specialize(q_in.size(1)) // hl.specialize(k_in.size(1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    qk_scale = (1.0 / math.sqrt(head_dim)) * 1.44269504
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], m_start, dtype=torch.float32)
        l_i = hl.full([tile_b, tile_m], l_start, dtype=torch.float32)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kv_b = tile_b.index // group
            kt = k_view[kv_b, tile_n, :]
            qk = torch.bmm(qt * qk_scale, kt.transpose(1, 2), torch.float32)
            qk = stage(
                qk,
                tile_b.index[:, None, None],
                tile_m.index[None, :, None],
                tile_n.index[None, None, :],
                t0,
                t1,
            )
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[kv_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


@helion.kernel(backend="cute", static_shapes=True)
def collapsed_attention_natural(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    stage: Callable[..., torch.Tensor],
) -> torch.Tensor:
    """The natural-units template: ``stage`` sees ``q @ k / sqrt(d)`` and the
    result is rescaled to base 2 ahead of the softmax."""
    m_dim = q_in.size(-2)
    n_dim = k_in.size(-2)
    head_dim = hl.specialize(q_in.size(-1))
    q_view = q_in.reshape([-1, m_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    out = torch.empty_like(q_view)
    sm_scale = 1.0 / math.sqrt(head_dim)
    for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
        m_i = hl.full([tile_b, tile_m], -1e30, dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
        qt = q_view[tile_b, tile_m, :]
        for tile_n in hl.tile(v_view.size(1)):
            kt = k_view[tile_b, tile_n, :]
            qk = torch.bmm(qt * sm_scale, kt.transpose(1, 2), torch.float32)
            qk = stage(
                qk,
                tile_b.index[:, None, None],
                tile_m.index[None, :, None],
                tile_n.index[None, None, :],
            )
            qk = qk * 1.44269504
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(qk, -1, keepdim=True)
            )
            qk = qk - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(qk)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            vt = v_view[tile_b, tile_n, :]
            acc = torch.baddbmm(acc, p.to(vt.dtype), vt)
            m_i = m_ij
        acc = acc / l_i[:, :, None]
        out[tile_b, tile_m, :] = acc.to(out.dtype)
    return out.view(q_in.size())


# Stages. ``qk`` is ``[b, m, n]`` in base-2 units (natural units in the
# ``_natural`` template), ``b_idx`` ``[b, 1, 1]``, ``q_idx`` ``[1, m, 1]``,
# ``kv_idx`` ``[1, 1, n]``; ``t0`` / ``t1`` are the kernel's two tables.


def stage_dilated_window(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """Index arithmetic alone: every second key within 96 positions."""
    diff = torch.abs(q_idx - kv_idx)
    return torch.where((diff <= 96) & ((diff % 2) == 0), qk, float("-inf"))


def stage_document(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A 1-D id table gathered by row and by column, with the causal bound."""
    keep = (hl.load(t0, [q_idx]) == hl.load(t0, [kv_idx])) & (q_idx >= kv_idx)
    return torch.where(keep, qk, float("-inf"))


def stage_key_interval(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """Two per-key bound tables (queries and keys of different lengths)."""
    keep = (q_idx >= hl.load(t0, [kv_idx])) & (q_idx < hl.load(t1, [kv_idx]))
    return torch.where(keep, qk, float("-inf"))


def stage_batch_window(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A mask that reads the batch-head index: a per-head window table."""
    keep = torch.abs(q_idx - kv_idx) <= hl.load(t0, [b_idx])
    return torch.where(keep, qk, float("-inf"))


def stage_table_bias(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A score transform with tables (a relative bias times a per-head
    scale) under the causal mask."""
    qk = qk + hl.load(t0, [q_idx - kv_idx + 511]) * hl.load(t1, [b_idx % 4])
    return torch.where(q_idx >= kv_idx, qk, float("-inf"))


def stage_hidden_rows(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A mask that hides every key from the rows a boolean table marks."""
    return torch.where(hl.load(t0, [q_idx]) & (kv_idx >= 0), qk, float("-inf"))


def stage_select_window(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A predicate with constants of its own: a window whose width a
    ``where`` selects per row."""
    width = torch.where(q_idx < 128, 16, 200)
    return torch.where(torch.abs(q_idx - kv_idx) <= width, qk, float("-inf"))


# The window of ``stage_global_window``: a module global is a host scalar of
# the region (read at every launch), not a constant of the kernel.
GLOBAL_WINDOW = 96


def stage_global_window(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A mask that reads a host scalar (``GLOBAL_WINDOW``)."""
    return torch.where(torch.abs(q_idx - kv_idx) <= GLOBAL_WINDOW, qk, float("-inf"))


def stage_global_row(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A gather whose leading index is a host scalar: row ``GLOBAL_ROW`` of
    a ``[rows, N]`` table of per-key bounds."""
    return torch.where(q_idx >= hl.load(t0, [GLOBAL_ROW, kv_idx]), qk, float("-inf"))


GLOBAL_ROW = 1


def stage_rows_ahead(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A gather that runs past its table: the row a boolean table marks 64
    rows ahead (the last 64 rows index outside a table of one entry per
    row, which the fused kernel reads as 0)."""
    return torch.where(hl.load(t0, [q_idx + 64]) & (kv_idx >= 0), qk, float("-inf"))


def stage_scalar_table_window(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A rank-0 table: a window whose width is the table's one element."""
    return torch.where(torch.abs(q_idx - kv_idx) <= hl.load(t0, []), qk, float("-inf"))


def stage_selected_bound(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A gather indexed by a loaded value: the row of a ``[rows, N]`` table
    of per-key bounds that the first entry of ``t0`` selects."""
    row = hl.load(t0, [0])
    return torch.where(q_idx >= hl.load(t1, [row, kv_idx]), qk, float("-inf"))


def stage_narrow_index(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """``stage_document`` with its indices narrowed to int16."""
    row = hl.load(t0, [q_idx.to(torch.int16)])
    column = hl.load(t0, [kv_idx.to(torch.int16)])
    return torch.where((row == column) & (q_idx >= kv_idx), qk, float("-inf"))


def stage_wrapped_flags(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A conversion that wraps on the way to a gather: key ``k`` reads flag
    ``k % 256`` of a boolean table."""
    flag = hl.load(t0, [kv_idx.to(torch.uint8).to(torch.int32)])
    return torch.where(flag & (q_idx >= 0), qk, float("-inf"))


def stage_sunk_rows(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A per-row fp32 bias, which can put every score of a row below
    ``-1e30``, under ``stage_hidden_rows``'s mask."""
    keep = hl.load(t0, [q_idx]) & (kv_idx >= 0)
    return torch.where(keep, qk + hl.load(t1, [q_idx]), float("-inf"))


def stage_scaled_after_the_mask(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A trailing factor that is not ``log2(e)``, after the mask."""
    return torch.where(q_idx + 5 >= kv_idx, qk, float("-inf")) * 1.5


def stage_wide_bound(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A comparison in int64: a per-row key bound from an int64 table,
    whose entries need not fit an int32."""
    keep = kv_idx.to(torch.int64) < hl.load(t0, [q_idx])
    return torch.where(keep, qk, float("-inf"))


def stage_row_bounds(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """Per-row inclusive key bounds from two int32 tables, whose "no bound"
    entries are the int32 limits."""
    keep = (kv_idx >= hl.load(t0, [q_idx])) & (kv_idx <= hl.load(t1, [q_idx]))
    return torch.where(keep, qk, float("-inf"))


def stage_sum_that_wraps(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """An int32 sum that wraps: ``kv_idx + (2**31 - 128)`` is negative from
    key 128 on, so odd rows see the first 128 keys alone."""
    keep = ((kv_idx + 2147483520) >= 2147483520) | (q_idx % 2 == 0)
    return torch.where(keep, qk, float("-inf"))


def stage_odd_entries(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A predicate that computes a float: the keys whose entry of an fp64
    table is odd."""
    keep = (hl.load(t0, [kv_idx]) % 2.0 == 1.0) & (q_idx >= 0)
    return torch.where(keep, qk, float("-inf"))


def stage_odd_entry_bias(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A score transform with a float remainder of an fp64 table: a bias on
    the keys whose entry is odd (``2**24 + 1`` is, and is even once
    narrowed to fp32)."""
    return qk + 3.0 * (hl.load(t0, [kv_idx]) % 2.0).to(torch.float32)


def stage_magnified_tanh(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A continuous score transform that magnifies ``tanh`` near zero: an
    entry of ``2**-30`` is a bias of 4."""
    return qk + 2.0**32 * torch.tanh(hl.load(t0, [kv_idx]))


def stage_entries_above(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """A predicate that compares floats and computes none: the keys whose
    entry of an fp32 table is above a threshold."""
    keep = (hl.load(t0, [kv_idx]) > 0.25) & (q_idx >= 0)
    return torch.where(keep, qk, float("-inf"))


def stage_log_sigmoid(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
) -> torch.Tensor:
    """A score transform without a mask (natural units)."""
    return torch.log(torch.sigmoid(qk) + 1.0)


def stage_row_mean(
    qk: torch.Tensor,
    b_idx: torch.Tensor,
    q_idx: torch.Tensor,
    kv_idx: torch.Tensor,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> torch.Tensor:
    """Not pointwise: a reduction over the KV tile."""
    qk = qk - torch.mean(qk, -1, keepdim=True)
    return torch.where(q_idx >= kv_idx, qk, float("-inf"))


def _reference_load(tensor: torch.Tensor, index: list[object]) -> torch.Tensor:
    """``hl.load`` of the reference: ``tensor[index]``, a negative scalar
    counted from the end of its dimension, 0 where an index is outside the
    table."""
    inside = torch.ones((), dtype=torch.bool, device=tensor.device)
    clamped = []
    for position, size in zip(index, tensor.shape, strict=True):
        if isinstance(position, int) and -size <= position < 0:
            position += size
        position = torch.as_tensor(position, device=tensor.device).long()
        inside = inside & (position >= 0) & (position < size)
        clamped.append(position.clamp(0, size - 1))
    value = tensor[tuple(clamped)]
    return torch.where(inside, value, torch.zeros_like(value))


def reference(
    stage: Callable[..., torch.Tensor],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tables: tuple[torch.Tensor, ...] = (),
    *,
    m_start: float = SENTINEL,
    l_start: float = 1.0,
    natural: bool = False,
) -> torch.Tensor:
    """The kernel's statements over whole rows (one KV tile holding every
    key), its starts included: the scale on Q in the operands' dtype as the
    kernel writes it, the fp32 product, ``m = max(m_start, max(score))``,
    ``l = l_start * exp2(m_start - m) + sum(exp2(score - m))`` and the
    probabilities converted to V's dtype for ``p @ v``. ``stage``
    is called with torch's indexing in place of ``hl.load``; an index
    outside its table, which the kernel leaves undefined, reads 0 as in the
    fused kernel."""
    batch, heads, m_dim, head_dim = q.shape
    n_dim = k.shape[2]
    group = heads // k.shape[1]
    scale = 1.0 / math.sqrt(head_dim)
    # ``qt * qk_scale`` rounds to the operands' dtype before the matmul.
    qf = (q * (scale if natural else scale * LOG2E)).float()
    qf = qf.reshape(-1, m_dim, head_dim)
    kf = k.float().repeat_interleave(group, dim=1).reshape(-1, n_dim, head_dim)
    vf = v.float().repeat_interleave(group, dim=1).reshape(-1, n_dim, head_dim)
    score = torch.bmm(qf, kf.transpose(1, 2))
    b_idx = torch.arange(qf.shape[0], device=q.device, dtype=torch.int32)
    q_idx = torch.arange(m_dim, device=q.device, dtype=torch.int32)
    kv_idx = torch.arange(n_dim, device=q.device, dtype=torch.int32)
    original_load = hl.load
    try:
        hl.load = _reference_load  # type: ignore[assignment]
        score = stage(
            score,
            b_idx[:, None, None],
            q_idx[None, :, None],
            kv_idx[None, None, :],
            *tables,
        )
    finally:
        hl.load = original_load  # type: ignore[assignment]
    if natural:
        score = score * LOG2E
    m = torch.clamp(score.amax(-1, keepdim=True), min=m_start)
    p = torch.exp2(score - m)
    row_sum = l_start * torch.exp2(m_start - m) + p.sum(-1, keepdim=True)
    out = torch.bmm(p.to(v.dtype).float(), vf) / row_sum
    return out.reshape(batch, heads, m_dim, head_dim)
