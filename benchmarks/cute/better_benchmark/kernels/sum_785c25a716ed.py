"""better-benchmark repro sum_785c25a716ed (hf MegatronBert / YituTechConvBert; training).

The backward of an attention block's head split: the bf16 gradient of the
per-head tensor (``[B, heads, S, head_dim]``, the permuted view of a
``[B, S, heads, head_dim]`` buffer) is cloned to a contiguous
``[B*S, heads * head_dim]`` gradient of the linear layer's output (the
graph's ``permute``, contiguous ``clone`` and two ``view``), which is returned
with its transposed view, together with its fp32 column sums over the rows
(the layer's bias gradient). Inductor emits three kernels:

- ``triton_poi_fused_clone_permute_0``: the clone. Input and output are
  dense in the same order at this shape point, so Inductor indexes them as one
  flat dimension (one bf16 load and one bf16 store per element); the port
  tiles the same flat views.
- ``triton_red_fused_clone_permute_sum_view_1``: the first level of a split
  column sum: blocks of ``ROWS_PER_SPLIT`` (128) consecutive rows of the bf16
  clone write their per-column sum to an fp32 ``[splits, hidden]`` workspace
  (a looped reduction over a block's rows).
- ``triton_per_fused_clone_convert_element_type_permute_sum_view_2``: a
  persistent reduction of the partial sums per column into the fp32
  ``[hidden]`` output. As in Inductor (no ``emulate_precision_casts``), the
  graph's bf16 round trip of that sum stays in fp32.

The split is Inductor's: blocks of 128 rows at every shape point, 64 of them
at 903ae292 (8192 rows, the point this port was checked at) and 128 at the
other two (16384 rows). The blocks divide the rows evenly, so the split
kernel sums a whole dim of a ``[splits, 128, hidden]`` view; ``forward()``
rejects row counts that are not a multiple of 128 before its first launch.
The clone reads the flat view of an input whose permuted view is contiguous
(903ae292 and 9876fbcf); at f85fe078 the input's memory order is
``[B, S, head_dim, heads]``, where Inductor's clone is a 2-D grid, and the
flat view fails before the first launch.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at every shape point: blocks of 128 rows (64 of them at
# 903ae292).
ROWS_PER_SPLIT = 128


@helion.kernel(static_shapes=True)
def contiguous_clone(x: torch.Tensor) -> torch.Tensor:
    # x: [B*S*heads*head_dim] bf16, the flat view of the dense input.
    n = x.size(0)
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = x[tile_n]
    return out


@helion.kernel(static_shapes=True)
def column_partial_sums(grad_blocks: torch.Tensor) -> torch.Tensor:
    # grad_blocks: [splits, rows_per_split, hidden] bf16, a view of the
    # [rows, hidden] clone; returns each block's per-column sum as fp32
    # [splits, hidden].
    splits, rows_per_split, hidden = grad_blocks.shape
    partials = torch.empty(
        [splits, hidden], dtype=torch.float32, device=grad_blocks.device
    )
    for tile_s, tile_c in hl.tile([splits, hidden]):
        partials[tile_s, tile_c] = torch.sum(
            grad_blocks[tile_s, :, tile_c].to(torch.float32), dim=1
        )
    return partials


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
    x = inputs[0]
    rows, hidden = inputs[2]  # _shape_param_1 = [B*S, heads * head_dim]
    bias_grad_shape = inputs[3]  # _shape_param_2 = [heads * head_dim]
    if rows % ROWS_PER_SPLIT != 0:
        raise ValueError(
            f"this port splits the column sum into {ROWS_PER_SPLIT}-row blocks; "
            f"{rows} rows are not a multiple"
        )
    # The graph's permute; the flat view needs it to be contiguous.
    grad = contiguous_clone(x.permute(0, 2, 1, 3).view(-1)).view(rows, hidden)
    partials = column_partial_sums(
        grad.view(rows // ROWS_PER_SPLIT, ROWS_PER_SPLIT, hidden)
    )
    bias_grad = sum_partials(partials)
    return grad, grad.permute(1, 0), bias_grad.view(bias_grad_shape)
