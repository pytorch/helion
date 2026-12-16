"""better-benchmark repro sum_fd21659bddfb (hf GPTNeoForCausalLM training).

The causal LM head's cross-entropy backward. The labels are the int64
``[B, S + 1]`` targets shifted by one (``targets[:, 1:]``, one per token row).
The NLL backward builds the gradient of the log-probabilities,
``grad_logp = where(label == iota(V), -1.0, 0.0) * where(valid, grad_loss /
total_weight, 0.0)`` (``valid = target != -100``, ``label`` the target with
ignored entries replaced by 0), and the log-softmax backward turns it into
``grad_logp - exp(logp) * sum(grad_logp)``, with the log-probabilities
recomputed as ``logits - row_max - log_sum_exp`` (bf16 logits whose rows are
padded to a stride of ``V + 7``, fp32 ``[rows, 1]`` statistics). That gradient
is added to an incoming bf16 logits gradient, and the sum is returned
zero-padded from V = 50257 to 50264 vocabulary entries (a multiple of 8) twice,
transposed (``[V + 7, rows]``) and as is (``[rows, V + 7]``), together with the
NLL backward's 0-d fp32 zero (the ``full([], 0.0)`` its ignored rows take as
their scale). Inductor emits four kernels:

- ``triton_red_fused_add_clone_constant_pad_nd_convert_element_type_div_eq_exp_expand_full_iota_mul_ne_permute_scalar_tensor_slice_sub_sum_unsqueeze_view_where_0``:
  a looped reduction over the vocabulary per token row. It reads the row's
  label at ``targets[row // S, 1 + row % S]`` (the graph's slice and clone are
  not materialized; the port computes the same flat offset into a 1-D view of
  the targets). A first loop over the vocabulary sums ``grad_logp``,
  computed from the label and the vocabulary index alone (it loads no row
  data); a second loop recomputes ``grad_logp``, loads the logits and the
  incoming gradient and stores the summed gradient in bf16 twice: at
  ``[col, row]`` of the transposed padded output's first V rows and at
  ``[row, col]`` of the padded output's first V columns. As in Inductor, the
  graph's intermediate bf16 round trips stay in fp32.
- ``triton_poi_fused_add_clone_constant_pad_nd_convert_element_type_div_eq_exp_expand_full_iota_mul_ne_permute_scalar_tensor_slice_sub_unsqueeze_view_where_1``:
  zero-fills the 7 trailing rows of the transposed padded output, a dense
  ``[7, rows]`` alias that Inductor indexes as one flat dimension. It loads
  nothing.
- ``triton_poi_fused_add_clone_constant_pad_nd_convert_element_type_div_eq_exp_expand_full_iota_mul_ne_scalar_tensor_slice_sub_unsqueeze_view_where_2``:
  zero-fills the 7 trailing columns of the padded output, a ``[rows, 7]``
  alias with row stride ``V + 7`` (Inductor indexes it as one flat dimension
  and recovers the row and column with a division and a remainder). It loads
  nothing.
- ``triton_poi_fused_full_3``: stores 0.0 into the 0-d fp32 output and reads
  nothing.

The first kernel reduces over a full slice, like sum_6119d597d188: a looped
config rolls it into the same two loops, with the logits and the incoming
gradient loaded only in the second one, and the autotuner may also pick a
persistent reduction. The port allocates both padded outputs on the host and
passes each kernel the alias Inductor passes it.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def nll_log_softmax_backward_add_pad(
    flat_targets: torch.Tensor,
    grad_loss: torch.Tensor,
    total_weight: torch.Tensor,
    grad_in: torch.Tensor,
    logits: torch.Tensor,
    row_max: torch.Tensor,
    log_sum_exp: torch.Tensor,
    out_t: torch.Tensor,
    out: torch.Tensor,
    seq: hl.constexpr,
) -> torch.Tensor:
    # flat_targets: the int64 [B, S + 1] targets viewed as [B * (S + 1)];
    # grad_loss, total_weight: 0-d fp32; grad_in, logits: [rows, vocab] bf16
    # (logits with a padded row stride); row_max, log_sum_exp: [rows, 1] fp32;
    # out_t: [vocab, rows] bf16, the unpadded rows of the transposed padded
    # output; out: [rows, vocab] bf16, the unpadded columns of the padded
    # output (row stride vocab + pad).
    rows, vocab = grad_in.shape
    for tile_r in hl.tile(rows):
        # targets[:, 1:] at row = b * seq + s: targets[b, s + 1].
        row = tile_r.index
        label = hl.load(flat_targets, [1 + (seq + 1) * (row // seq) + row % seq])
        valid = label != -100
        target = torch.where(valid, label, 0)
        scale = torch.where(valid, grad_loss[()] / total_weight[()], 0.0)
        # The shifts as ``[tile_r]`` loads, read once per row as in Inductor
        # (``[tile_r, :]`` slices are reloaded in every step of the second loop).
        row_shift = row_max[tile_r, 0]
        row_lse = log_sum_exp[tile_r, 0]
        x = logits[tile_r, :].to(torch.float32)
        # Sized from the slice, the iota names the row's reduction dim, so a
        # looped reduction gives it each chunk's positions (``hl.arange(vocab)``
        # of the host int would keep the reduction persistent).
        cols = hl.arange(x.size(1), dtype=torch.int64)
        grad_logp = (
            torch.where(target[:, None] == cols[None, :], -1.0, 0.0) * scale[:, None]
        )
        grad_sum = torch.sum(grad_logp, dim=-1, keepdim=True)
        logp = x - row_shift[:, None] - row_lse[:, None]
        grad_x = grad_logp - torch.exp(logp) * grad_sum
        total = grad_in[tile_r, :].to(torch.float32) + grad_x
        out_t[:, tile_r] = total.permute(1, 0).to(out_t.dtype)
        out[tile_r, :] = total.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def zero_fill_padded_rows(out: torch.Tensor) -> torch.Tensor:
    # out: [pad * rows] bf16, the flat view of the transposed padded output's
    # trailing rows.
    (n,) = out.shape
    for tile_n in hl.tile(n):
        out[tile_n] = hl.zeros([tile_n], dtype=out.dtype)
    return out


@helion.kernel(static_shapes=True)
def zero_fill_padded_columns(out: torch.Tensor) -> torch.Tensor:
    # out: [rows, pad] bf16, the padded columns of the padded output (row
    # stride vocab + pad).
    rows, pad = out.shape
    for tile_r, tile_p in hl.tile([rows, pad]):
        out[tile_r, tile_p] = hl.zeros([tile_r, tile_p], dtype=out.dtype)
    return out


@helion.kernel(static_shapes=True)
def fill_zero(out: torch.Tensor) -> torch.Tensor:
    # out: 0-d fp32; full([], 0.0).
    for _ in hl.grid(1):
        out[()] = 0.0
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_loss, total_weight, targets, logits, row_max, log_sum_exp, grad_in = inputs[:7]
    rows, vocab = inputs[11]  # _shape_param_4 = [B*S, V], the gradient's view
    pad_t = inputs[12]  # _shape_param_5 = [0, 0, 0, pad]: the permuted dim 0
    pad = inputs[13]  # _shape_param_6 = [0, pad, 0, 0]: dim 1
    if list(pad_t) != [0, 0, 0, pad[1]] or list(pad) != [0, pad[1], 0, 0]:
        raise ValueError(f"unexpected pads {pad_t} and {pad}")
    batch, target_seq = targets.shape
    seq = target_seq - 1  # the graph's targets[:, 1:]
    padded_vocab = vocab + pad[1]
    padded_t = torch.empty(
        [padded_vocab, rows], dtype=grad_in.dtype, device=grad_in.device
    )
    padded = torch.empty(
        [rows, padded_vocab], dtype=grad_in.dtype, device=grad_in.device
    )
    nll_log_softmax_backward_add_pad(
        targets.view(batch * target_seq),
        grad_loss,
        total_weight,
        grad_in.view(rows, vocab),
        logits.view(rows, vocab),
        row_max,
        log_sum_exp,
        padded_t[:vocab, :],
        padded[:, :vocab],
        seq,
    )
    zero_fill_padded_rows(padded_t[vocab:, :].view(-1))
    zero_fill_padded_columns(padded[:, vocab:])
    zero = fill_zero(torch.empty([], dtype=torch.float32, device=grad_loss.device))
    return zero, padded_t, padded
