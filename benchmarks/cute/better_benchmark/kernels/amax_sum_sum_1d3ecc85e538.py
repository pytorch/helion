"""better-benchmark repro amax_sum_sum_1d3ecc85e538 (hf/infer/MobileBertForMaskedLM).

MobileBERT's masked-LM head and loss: the bf16 logits ``[B*S, V+6]`` sliced to
the vocabulary ``V`` plus the bf16 decoder bias ``[V]`` (returned as the
contiguous ``[B, S, V]`` biased logits), and cross entropy with
``ignore_index=-100`` and mean reduction over them. Inductor emits two looped
reductions:

- ``triton_red_fused_add_convert_element_type_prepare_softmax_online_slice_view_0``:
  per row, one pass over V blocks that loads the sliced logits and the bias,
  adds them in fp32, stores the sum as the bf16 biased logits, and runs an
  online softmax (``prepare_softmax_online``) over the fp32 sums (not over
  their bf16 rounding). Inductor's ``online_softmax_reduce_scalar_combine``
  reduces the block to its own max and its sum of ``exp(x - block_max)``,
  then combines with the running state, rescaling whichever side has the
  smaller max by the fp32 ``exp(-|max_a - max_b|)``, which rounds once per
  block. The port keeps the running (max, sum) per row with the sum of
  ``exp(x - ceil(max))``: each block's max, then the sum rescaled to the new
  ``ceil(max)`` by 1 or the ``exp`` of an integer, the block's elements
  added at it (one ``exp`` per element either way), and one division per
  row by ``exp(max - ceil(max))``, the sum's largest term, for the sum that
  is stored. The final state is stored to two fp32 ``[B*S]`` workspaces.
- ``triton_red_fused_add_convert_element_type_div_full_gather_log_ne_neg_slice_squeeze_sub_sum_unsqueeze_view_where_1``:
  one program reducing over all ``B*S`` rows: gathers each row's logit and
  the bias at its label (``where(label != -100, label, 0)``) from the two
  inputs again rather than from the stored biased logits, adds them in fp32,
  forms ``-((x_t - max) - log(sum))`` for the valid rows (like Inductor, the
  log-softmax stays fp32 instead of being rounded to bf16 before the
  gather), sums the losses in fp32 and the valid labels in int64, and stores
  ``loss_sum / count`` as the 0-d bf16 loss.

The gather indexes the sliced logits with two ``[1, B*S]`` index tensors (the
row and its target), which broadcast together to one element per row.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def bias_add_online_softmax_stats(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # logits: [B*S, V], the sliced view of the padded [B*S, V+6] logits;
    # bias: [V].
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    biased = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        # The running sum is fp64 and is held at the row maximum rounded up
        # to an integer (PORTING.md, "Long split sums"): the factor that
        # rescales it is exactly 1 until that integer moves and the fp32 exp
        # of an integer then, so neither rounds once per block.
        run_sum = hl.zeros([tile_r], dtype=torch.float64)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            new_max = torch.maximum(run_max, torch.amax(x, dim=-1))
            # A row that is still all -inf shifts by 0 instead of -inf
            # (exp(-inf - -inf) = nan) and keeps a zero sum, where Inductor's
            # combine counts its elements; its loss is NaN either way, as in
            # eager. A +inf makes the sum NaN, as Inductor's combine does.
            shift = torch.where(new_max == float("-inf"), 0.0, torch.ceil(new_max))
            run_sum = run_sum * torch.exp(torch.ceil(run_max) - shift) + torch.sum(
                torch.exp(x - shift[:, None]), dim=-1
            )
            run_max = new_max
            biased[tile_r, tile_v] = x.to(biased.dtype)
        row_max[tile_r] = run_max
        # The sum of exp(x - run_max): the sum at the integer over the exp
        # that is its largest term, so the quotient is at least 1, as a sum
        # that holds exp(0) is.
        run_sum = run_sum / torch.exp(run_max - torch.ceil(run_max))
        row_sum[tile_r] = run_sum.to(torch.float32)
    return row_max, row_sum, biased


@helion.kernel(static_shapes=True)
def biased_masked_nll_mean(
    labels: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    row_max: torch.Tensor,
    row_sum: torch.Tensor,
) -> torch.Tensor:
    # labels (i64), row_max, row_sum (fp32): [1, B*S] views; logits: [B*S, V];
    # bias: [V].
    one = labels.size(0)
    loss = torch.empty([one], dtype=logits.dtype, device=logits.device)
    for tile_o in hl.tile(one):
        label = labels[tile_o, :]
        valid = label != -100
        target = torch.where(valid, label, 0)
        # Row r's logit at its target: the [1, B*S] row and target index
        # tensors broadcast together (a per-row gather, not a product).
        row = hl.arange(label.size(1))
        picked = logits[row[None, :], target].to(torch.float32) + bias[target].to(
            torch.float32
        )
        logp = (picked - row_max[tile_o, :]) - torch.log(row_sum[tile_o, :])
        nll = torch.where(valid, -logp, 0.0)
        loss_sum = torch.sum(nll, dim=-1)
        count = torch.sum(valid.to(torch.int64), dim=-1)
        loss[tile_o] = (loss_sum / count.to(torch.float32)).to(loss.dtype)
    return loss


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    labels, padded_logits, bias = inputs[:3]
    view_shape = inputs[3]  # _shape_param_0 = [B, S, V]
    matrix_shape = inputs[4]  # _shape_param_1 = [B*S, V]
    out_shape = inputs[5]  # _shape_param_2 = [B, S, V]
    logits = padded_logits[:, :-6].view(view_shape).view(matrix_shape)
    rows = logits.size(0)
    row_max, row_sum, biased = bias_add_online_softmax_stats(logits, bias)
    loss = biased_masked_nll_mean(
        labels.view(1, rows),
        logits,
        bias,
        row_max.view(1, rows),
        row_sum.view(1, rows),
    )
    return loss.view(()), biased.view(out_shape)
