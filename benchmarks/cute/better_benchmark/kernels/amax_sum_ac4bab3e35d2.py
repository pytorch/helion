"""better-benchmark repro amax_sum_ac4bab3e35d2 (timm/infer/swin_base_patch4_window7_224).

Swin's shifted-window attention softmax. The bf16 scores arrive padded,
``[B*H, P, P]`` with ``P = 56``, and are sliced to the window's ``Q = K = 49``
tokens and viewed as ``[B, H, Q, K]``. Two bf16 terms are added: the relative
position bias, a gather of the ``[169, H]`` table by the int64 ``[Q, K]``
position index (``table[index[q, k], h]``; the graph's permute and clone fold
into the gather), and the shift mask ``[W, Q, K]`` of the batch's window
(``b % W``: the graph views the batch as ``[B/W, W]`` to broadcast it). A
softmax over K in fp32 follows, stored in bf16 and zero-padded back to
``[B*H, P, P]``. Inductor emits two kernels:

- ``triton_per_fused_add_clone_convert_element_type_div_exp_index_permute_prepare_softmax_online_slice_sub_unsqueeze_view_0``:
  a persistent reduction over the ``B*H*Q`` rows that holds the whole
  softmax. It loads the scores, the position index, the gathered bias and
  the mask, adds them in fp32 (the graph's two bf16 sums are not rounded to
  bf16), takes the row max and the row sum of ``exp(x - max)`` and stores
  ``exp(x - max) / sum`` in bf16 to a ``[B, H, Q, K]`` buffer.
- ``triton_poi_fused_add_clone_constant_pad_nd_convert_element_type_div_exp_index_permute_slice_sub_unsqueeze_view_1``:
  the padding alone, a pointwise kernel over the padded output. Inside the
  window it loads the first kernel's buffer (viewed ``[B*H, Q, K]``, the
  load masked to the window) and stores it; the padding stores zero.

Inductor indexes both kernels by one flat dimension and recovers the head,
the row and the batch's window with divisions and remainders; the port tiles
``[B, H, Q]`` and ``[B*H, P, P]``, broadcasts the loads that do not depend
on a dim and keeps the one remainder the graph's view implies, ``b % W``.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def window_softmax(
    scores: torch.Tensor,
    rel_index: torch.Tensor,
    rel_table: torch.Tensor,
    shift_mask: torch.Tensor,
) -> torch.Tensor:
    # scores: [B, H, Q, K] bf16, the window slice of the padded [B*H, P, P]
    # input (rows P apart in memory); rel_index: [Q, K] int64; rel_table:
    # [T, H] bf16; shift_mask: [W, Q, K] bf16.
    batch, heads, q_len, k_len = scores.shape
    table_rows = rel_table.size(0)
    windows = shift_mask.size(0)
    out = torch.empty(
        [batch, heads, q_len, k_len], dtype=scores.dtype, device=scores.device
    )
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, q_len]):
        # index(rel_table, [rel_index.view(-1)]), viewed [Q, K, H] and permuted
        # to [H, Q, K]; aten.index wraps a negative index.
        position = rel_index[tile_q, :]
        position = torch.where(position < 0, position + table_rows, position)
        bias = rel_table[position[None, :, :], tile_h.index[:, None, None]]
        x = (
            scores[tile_b, tile_h, tile_q, :].to(torch.float32)
            + bias.to(torch.float32)[None, :, :, :]
        )
        # add.view(-1, W, H, Q, K) + shift_mask[None, :, None]: batch b is
        # window b % W.
        mask = shift_mask[tile_b.index % windows, tile_q, :]
        x = x + mask.to(torch.float32)[:, None, :, :]
        row_max = torch.amax(x, dim=-1, keepdim=True)
        unnormalized = torch.exp(x - row_max)
        row_sum = torch.sum(unnormalized, dim=-1, keepdim=True)
        probs = unnormalized / row_sum
        out[tile_b, tile_h, tile_q, :] = probs.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def zero_pad(
    probs: torch.Tensor, pad_q: hl.constexpr, pad_k: hl.constexpr
) -> torch.Tensor:
    # probs: [B*H, Q, K] bf16. Writes constant_pad_nd(probs, [0, pad_k, 0, pad_q]).
    rows, q_len, k_len = probs.shape
    out_q = q_len + pad_q
    out_k = k_len + pad_k
    out = torch.empty([rows, out_q, out_k], dtype=probs.dtype, device=probs.device)
    for tile_r, tile_q, tile_k in hl.tile([rows, out_q, out_k]):
        inside = (tile_q.index < q_len)[:, None] & (tile_k.index < k_len)[None, :]
        value = hl.load(
            probs, [tile_r, tile_q, tile_k], extra_mask=inside[None, :, :]
        ).to(torch.float32)
        out[tile_r, tile_q, tile_k] = torch.where(inside[None, :, :], value, 0.0).to(
            out.dtype
        )
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    padded_scores, rel_index, rel_table, shift_mask = inputs[:4]
    view_shape = inputs[4]  # _shape_param_0 = [B, H, Q, K]
    pad = inputs[10]  # _shape_param_6 = [0, pad_k, 0, pad_q, 0, 0]
    if list(pad) != [0, pad[1], 0, pad[3], 0, 0]:
        raise ValueError(f"unexpected pad {pad}")
    batch, heads, q_len, k_len = view_shape
    # slice_1, slice_2: the graph's literal 0:-7 on both window dims.
    scores = padded_scores[:, :-7, :-7].view(view_shape)
    probs = window_softmax(scores, rel_index, rel_table, shift_mask)
    # view_5 and constant_pad_nd: [B*H, Q + pad_q, K + pad_k].
    return (zero_pad(probs.view(batch * heads, q_len, k_len), pad[3], pad[1]),)
