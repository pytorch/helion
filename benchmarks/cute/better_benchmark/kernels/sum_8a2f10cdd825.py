"""better-benchmark repro sum_8a2f10cdd825 (hf MobileBertForMaskedLM training).

A masked fill of a bf16 gradient and the bias gradient of the linear layer
before it: ``where(mask, fill, grad)`` of the ``[B*S, hidden]`` gradient
viewed as the bool mask's ``[B, S, hidden]`` (``fill`` a 0-d bf16 tensor) is
returned in bf16 as ``[B*S, hidden]`` with its transposed view, together with
its fp32 column sums over the rows. Inductor emits two kernels:

- ``triton_red_fused_sum_view_where_0``: the masked fill fused into the first
  level of the split column sum. Blocks of ``ROWS_PER_SPLIT`` (128)
  consecutive rows are a looped reduction per block and column that loads the
  bool mask and the bf16 gradient (the fill once), stores the selected value
  in bf16 to the output and writes the block's per-column sum to an fp32
  ``[splits, hidden]`` workspace.
- ``triton_red_fused_convert_element_type_sum_view_where_1``: sums the
  partials per column into the fp32 ``[hidden]`` output. As in Inductor (no
  ``emulate_precision_casts``), the graph's bf16 round trip of that sum stays
  in fp32.

The split is Inductor's at shape point c5bb71a2, the repro's only one: 256
blocks of 128 rows (32768 rows; ``S`` is 128 there as well, so a block is one
sequence). The blocks divide the rows evenly, so the first kernel reads
``[splits, 128, hidden]`` views of the mask and the gradient and reduces a
whole dim of them; ``forward()`` rejects row counts that are not a multiple
of 128 before its first launch.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point c5bb71a2: blocks of 128 rows (256 of them).
ROWS_PER_SPLIT = 128


@helion.kernel(static_shapes=True)
def where_fill_partial_sums(
    mask: torch.Tensor, fill: torch.Tensor, grad: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # mask (bool), grad (bf16): [splits, rows_per_split, hidden] views of the
    # inputs; fill: 0-d bf16. Returns where(mask, fill, grad) in bf16 and each
    # block's per-column sum of it as fp32 [splits, hidden].
    splits, rows_per_split, hidden = grad.shape
    out = torch.empty(
        [splits, rows_per_split, hidden], dtype=grad.dtype, device=grad.device
    )
    partials = torch.empty([splits, hidden], dtype=torch.float32, device=grad.device)
    for tile_s, tile_c in hl.tile([splits, hidden]):
        filled = torch.where(
            mask[tile_s, :, tile_c],
            fill[()].to(torch.float32),
            grad[tile_s, :, tile_c].to(torch.float32),
        )
        out[tile_s, :, tile_c] = filled.to(out.dtype)
        partials[tile_s, tile_c] = torch.sum(filled, dim=1)
    return out, partials


@helion.kernel(static_shapes=True)
def sum_partials(partials: torch.Tensor) -> torch.Tensor:
    # partials: [splits, hidden] fp32; returns their per-column sum as fp32
    # [hidden]. The graph rounds this sum to bf16 and back; Inductor keeps it
    # in fp32.
    splits, hidden = partials.shape
    out = torch.empty([hidden], dtype=torch.float32, device=partials.device)
    for tile_c in hl.tile(hidden):
        out[tile_c] = torch.sum(partials[:, tile_c], dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad, mask, fill = inputs[:3]
    rows, hidden = inputs[4]  # _shape_param_1 = [B*S, hidden]
    bias_grad_shape = inputs[5]  # _shape_param_2 = [hidden]
    if rows % ROWS_PER_SPLIT != 0:
        raise ValueError(
            f"this port splits the column sum into {ROWS_PER_SPLIT}-row blocks; "
            f"{rows} rows are not a multiple"
        )
    splits = rows // ROWS_PER_SPLIT
    filled, partials = where_fill_partial_sums(
        mask.view(splits, ROWS_PER_SPLIT, hidden),
        fill,
        grad.view(splits, ROWS_PER_SPLIT, hidden),
    )
    bias_grad = sum_partials(partials)
    out = filled.view(rows, hidden)
    return out, out.permute(1, 0), bias_grad.view(bias_grad_shape)
