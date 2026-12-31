"""better-benchmark repro amax_sum_sum_8621de4c2766 (hf/train/MT5ForConditionalGeneration).

The seq2seq LM loss of MT5 and T5 in training (T5ForConditionalGeneration and
T5Small share the pattern at another shape point): cross entropy with ignore
index -100 over the bf16 logits ``[B*S, V]``, which are also returned as a
``[B, S, V]`` view, averaged over the non-ignored labels. The ignored rows
take their loss term from a 0-d fp32 input (``where(label != -100, nll,
fill)``). Besides the loss, the graph returns what the backward pass needs:
the row ``amax`` and the row ``log(sum(exp(x - amax)))`` of the logits (both
fp32 ``[B*S, 1]``) and the fp32 count of non-ignored labels. Inductor emits
two looped reductions:

- ``triton_red_fused_convert_element_type_log_prepare_softmax_online_view_0``:
  per row, one pass over V blocks of the logits in fp32 running an online
  softmax (``prepare_softmax_online``) that folds each block into the running
  row (max, sum) the way Inductor's ``online_softmax_reduce_scalar_combine``
  does: reduce the block to its own max and its sum of ``exp(x - block_max)``,
  then combine with the running state, rescaling whichever side has the
  smaller max by ``exp(-|max_a - max_b|)``. The final max is stored as the
  ``amax`` output and the log of the final sum as the ``log`` output.
- ``triton_red_fused_convert_element_type_div_full_gather_ne_neg_squeeze_sub_sum_unsqueeze_view_where_1``:
  one program reducing over all ``B*S`` rows: each row's logit gathered at its
  label (``where(label != -100, label, 0)``), ``-((x_t - max) - log_sum)``
  from the two statistics (like Inductor, the log-softmax stays fp32 instead
  of being rounded to bf16 before the gather, the graph's two
  ``convert_element_type``), ignored rows replaced by the 0-d fill, the
  losses summed in fp32 and the non-ignored labels counted in int64. The
  count converted to fp32 and ``loss_sum / count`` are stored as the two 0-d
  fp32 outputs.

The gather indexes the logits with two ``[1, B*S]`` index tensors (the row
and its target), which broadcast together to one element per row.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def online_log_softmax_stats(
    logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # logits: [B*S, V] bf16.
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_log_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        # The running sum and the factor that rescales it are fp64
        # (PORTING.md, "Long split sums"): neither rounds in fp32, however
        # many blocks the row is folded in.
        run_sum = hl.zeros([tile_r], dtype=torch.float64)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            # online_softmax_reduce: the block's max and sum of exp(x - max);
            # an all -inf block uses 0 instead of -inf - -inf = nan.
            block_max = torch.amax(x, dim=-1)
            delta = torch.where(
                block_max[:, None] == float("-inf"), 0.0, x - block_max[:, None]
            )
            block_sum = torch.sum(torch.exp(delta), dim=-1)
            # online_softmax_combine_with_sum
            new_max = torch.maximum(run_max, block_max)
            scale = torch.exp(-torch.abs(run_max.to(torch.float64) - block_max))
            run_scale = torch.where(run_max == new_max, 1.0, scale)
            block_scale = torch.where(block_max == new_max, 1.0, scale)
            new_sum = run_sum * run_scale + block_sum * block_scale
            run_sum = torch.where(new_max == float("inf"), float("nan"), new_sum)
            run_max = new_max
        row_max[tile_r] = run_max
        # A row that is still all -inf has no sum: eager's exp(x - amax) is
        # NaN there, where the blocks above counted the row's elements.
        run_sum = torch.where(run_max == float("-inf"), float("nan"), run_sum)
        row_log_sum[tile_r] = torch.log(run_sum.to(torch.float32))
    return row_max, row_log_sum


@helion.kernel(static_shapes=True)
def masked_nll_count_mean(
    labels: torch.Tensor,
    logits: torch.Tensor,
    row_max: torch.Tensor,
    row_log_sum: torch.Tensor,
    fill: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # labels (int64), row_max, row_log_sum (fp32): [1, B*S] views; logits: the
    # [B*S, V] bf16 logits; fill: 0-d fp32, the ignored rows' loss term.
    one = labels.size(0)
    count_out = torch.empty([one], dtype=torch.float32, device=logits.device)
    loss = torch.empty([one], dtype=torch.float32, device=logits.device)
    for tile_o in hl.tile(one):
        label = labels[tile_o, :]
        valid = label != -100
        target = torch.where(valid, label, 0)
        # Row r's logit at its target: the [1, B*S] row and target index
        # tensors broadcast together (a per-row gather, not a product).
        row = hl.arange(label.size(1))
        picked = logits[row[None, :], target].to(torch.float32)
        logp = (picked - row_max[tile_o, :]) - row_log_sum[tile_o, :]
        nll = torch.where(valid, -logp, fill[()])
        total = torch.sum(nll, dim=-1)
        count = torch.sum(valid.to(torch.int64), dim=-1).to(torch.float32)
        count_out[tile_o] = count
        loss[tile_o] = total / count
    return count_out, loss


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    logits, labels, fill = inputs[:3]
    view_shape = inputs[3]  # _shape_param_0 = [B, S, V]
    matrix_shape = inputs[4]  # _shape_param_1 = [-1, V]
    logits_view = logits.view(view_shape)
    logits_rows = logits_view.view(matrix_shape)
    rows = logits_rows.size(0)
    row_max, row_log_sum = online_log_softmax_stats(logits_rows)
    count, loss = masked_nll_count_mean(
        labels.view(1, rows),
        logits_rows,
        row_max.view(1, rows),
        row_log_sum.view(1, rows),
        fill,
    )
    return (
        logits_view,
        row_max.view(rows, 1),
        row_log_sum.view(rows, 1),
        count.view(()),
        loss.view(()),
    )
