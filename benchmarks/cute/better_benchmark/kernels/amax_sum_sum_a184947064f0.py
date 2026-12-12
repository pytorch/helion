"""better-benchmark repro amax_sum_sum_a184947064f0 (hf/infer/openai/gpt-oss-20b).

The combine step of a mixture-of-experts layer and the next RMSNorm. Each of
the ``T`` tokens is routed to ``K = 4`` experts; the ``T*K`` (token, choice)
slots arrive sorted by expert: the bf16 expert outputs ``[T*K, D]``, their
int64 expert ids, the sort permutation ``order`` (the flat slot of each sorted
position) and a bool ``[T*K, 1]`` mask of the dropped positions. The graph
adds each expert's bf16 bias row ``[E, D]`` to its outputs, scales them by the
softmax over the token's ``K`` bf16 router logits ``[T, K]`` (gathered into
sorted order), zeroes the dropped positions, permutes the rows back into slot
order with the inverse permutation (``index_put(empty, [order], iota)``), sums
the ``K`` rows of each token, adds the bf16 residual stream ``[1, T, D]``
(returned), and applies an RMSNorm (eps 1e-5, bf16 weight ``[D]``), returned
as three ``[T, D]`` views of one buffer. Inductor emits two kernels:

- ``triton_poi_fused_convert_element_type_div_exp_index_index_put_iota_prepare_softmax_online_sub_view_0``:
  a pointwise kernel over the ``T*K`` sorted positions. It loads the
  position's slot, wraps a negative one (``aten.index``), loads the slot's
  router logit and the ``K`` logits of its token (the softmax over ``K`` is
  unrolled: a chain of NaN-propagating maximums and a chain of adds of
  ``exp(x - max)``), and stores ``exp(x - max) / sum`` as a bf16 ``[T*K]``
  weight and the position itself at the slot of an int64 ``[T*K]`` buffer,
  the inverse permutation.
- ``triton_red_fused_add_convert_element_type_div_exp_full_index_mean_mul_pow_prepare_softmax_online_rsqrt_sub_sum_unsqueeze_view_where_1``:
  a looped reduction over ``D`` per token with two passes. The first loads,
  for each of the token's ``K`` slots, its sorted position from the inverse
  permutation (wrapped), and at that position the mask, the expert id
  (wrapped), the weight, the expert output row and the expert's bias row;
  forms ``where(mask, 0, (output + bias) * weight)`` in fp32, adds the ``K``
  values in slot order and the residual to that sum, stores the result in
  bf16 (the returned ``add_1``) and accumulates its squares. The second pass
  reloads the stored bf16 sum with the norm weight and stores
  ``weight * (sum * rsqrt(sum_sq / D + 1e-5))`` in bf16.

Like Inductor (no ``emulate_precision_casts``), the graph's bf16 rounding of
``output + bias``, of the weighted product and of the sum over ``K`` stays in
fp32; the mean of squares comes from the fp32 sum and the normalized values
from the bf16-rounded one, read back from the output. The port unrolls the
``K`` slots with ``hl.static_range`` as Inductor's kernels do, in the same
order.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def router_weights_inverse_order(
    order: torch.Tensor, router_logits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # order: [T*K] int64, the flat (token, choice) slot of each sorted
    # position; router_logits: [T, K] bf16.
    n = order.size(0)
    tokens, choices = router_logits.shape
    flat_logits = router_logits.view(-1)
    weights = torch.empty([n], dtype=router_logits.dtype, device=order.device)
    inverse = torch.empty([n], dtype=torch.int64, device=order.device)
    for tile_n in hl.tile(n):
        slot = order[tile_n]
        slot = torch.where(slot < 0, slot + n, slot)
        # softmax(router_logits, 1).view(-1)[slot] with Inductor's index math:
        # the element at slot % (T*K), its token's logits in row
        # (slot // K) % T.
        picked = flat_logits[slot % n].to(torch.float32)
        token = (slot // choices) % tokens
        # The token's K logits, each loaded once.
        row = [
            router_logits[token, j].to(torch.float32) for j in hl.static_range(choices)
        ]
        peak = row[0]
        for j in hl.static_range(1, choices):
            peak = torch.maximum(peak, row[j])
        total = torch.exp(row[0] - peak)
        for j in hl.static_range(1, choices):
            total = total + torch.exp(row[j] - peak)
        weights[tile_n] = (torch.exp(picked - peak) / total).to(weights.dtype)
        # index_put(empty, [order], iota): each slot's sorted position.
        inverse[slot] = tile_n.index.to(torch.int64)
    return weights, inverse


@helion.kernel(static_shapes=True)
def combine_experts_rms_norm(
    inverse: torch.Tensor,
    dropped: torch.Tensor,
    expert_out: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_bias: torch.Tensor,
    weights: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # inverse: [T*K] int64 and weights: [T*K] bf16, the first kernel's
    # outputs; dropped: [T*K] bool; expert_out: [T*K, D] bf16; expert_ids:
    # [T*K] int64; expert_bias: [E, D] bf16; residual: [T, D] bf16;
    # norm_weight: [D] bf16.
    slots, hidden = expert_out.shape
    tokens = residual.size(0)
    experts = expert_bias.size(0)
    choices = slots // tokens
    add_out = torch.empty(
        [tokens, hidden], dtype=residual.dtype, device=residual.device
    )
    norm_out = torch.empty(
        [tokens, hidden], dtype=residual.dtype, device=residual.device
    )
    for tile_t in hl.tile(tokens):
        first = tile_t.index * choices
        # The token's first slot, then the other K - 1 added in slot order.
        pos = inverse[first]
        pos = torch.where(pos < 0, pos + slots, pos)
        expert = expert_ids[pos]
        expert = torch.where(expert < 0, expert + experts, expert)
        value = expert_out[pos, :].to(torch.float32) + expert_bias[expert, :].to(
            torch.float32
        )
        value = value * weights[pos].to(torch.float32)[:, None]
        mixed = torch.where(dropped[pos][:, None], 0.0, value)
        for j in hl.static_range(1, choices):
            pos = inverse[first + j]
            pos = torch.where(pos < 0, pos + slots, pos)
            expert = expert_ids[pos]
            expert = torch.where(expert < 0, expert + experts, expert)
            value = expert_out[pos, :].to(torch.float32) + expert_bias[expert, :].to(
                torch.float32
            )
            value = value * weights[pos].to(torch.float32)[:, None]
            mixed = mixed + torch.where(dropped[pos][:, None], 0.0, value)
        summed = residual[tile_t, :].to(torch.float32) + mixed
        add_out[tile_t, :] = summed.to(add_out.dtype)
        mean_sq = torch.mean(summed * summed, dim=-1, keepdim=True)
        # Inductor's second loop normalizes the bf16 sum it stored, read back
        # from the output buffer.
        stored = add_out[tile_t, :].to(torch.float32)
        y = norm_weight[None, :].to(torch.float32) * (
            stored * torch.rsqrt(mean_sq + 1e-05)
        )
        norm_out[tile_t, :] = y.to(norm_out.dtype)
    return add_out, norm_out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    expert_bias, expert_ids, expert_out, router_logits = inputs[:4]
    order, dropped, residual, norm_weight = inputs[4:8]
    residual_shape = inputs[10]  # _shape_param_2 = [1, T, D]
    # _shape_param_3.._shape_param_5 = [T, D]
    shape_3, shape_4, shape_5 = inputs[11:14]
    batch, tokens, hidden = residual.shape
    weights, inverse = router_weights_inverse_order(order, router_logits)
    add_out, norm_out = combine_experts_rms_norm(
        inverse,
        dropped.view(-1),
        expert_out,
        expert_ids,
        expert_bias,
        weights,
        residual.view(batch * tokens, hidden),
        norm_weight,
    )
    return (
        add_out.view(residual_shape),
        norm_out.view(shape_3),
        norm_out.view(shape_4),
        norm_out.view(shape_5),
    )
