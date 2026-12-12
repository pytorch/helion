"""better-benchmark repro pointwise_642e9b69a215 (hf/infer YituTechConvBert).

ConvBert's mixed attention joins the heads of its self-attention with the
heads of its span-based dynamic convolution: ``cat([attention.permute(0, 2,
1, 3), conv.view(batch, seq, heads, head_dim)], 2)`` of two bf16
activations, returned as ``[batch * seq, hidden]``. Inductor emits one
pointwise kernel, ``triton_poi_fused_cat_permute_view_0``. The graph's
permute, its contiguous clone and the views are free: the attention input
arrives as a ``[batch, heads, seq, head_dim]`` view whose storage is already
``[batch, seq, heads, head_dim]``, so both inputs are contiguous
``[batch * seq, heads * head_dim]`` buffers and each output row is one row of
the first followed by the same row of the second. The kernel runs over the
contiguous output as one flat dimension, takes the row, the head and the
position in the head from the index and reads one of the two inputs per
element: a bf16 load of the first masked to its heads and a bf16 load of the
second (at the head minus the first's head count) masked to the others, both
widened to fp32, merged with a ``where`` and stored in bf16.

The port tiles the same storage as ``[batch * seq, hidden]`` (the inputs are
``[batch * seq, heads * head_dim]`` views, so the head test is a column
test) with the same two masked loads.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def cat_heads(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    # first: [rows, C0], second: [rows, C1], views of the two activations
    # with their heads merged into the columns.
    rows, first_cols = first.shape
    cols = first_cols + second.size(1)
    out = torch.empty([rows, cols], dtype=first.dtype, device=first.device)
    for tile_r, tile_c in hl.tile([rows, cols]):
        c = tile_c.index
        from_first = c < first_cols
        from_second = c >= first_cols

        a = hl.load(first, [tile_r, tile_c], extra_mask=from_first[None, :]).to(
            torch.float32
        )
        b = hl.load(
            second, [tile_r, c - first_cols], extra_mask=from_second[None, :]
        ).to(torch.float32)

        # cat([first, second], 1)
        merged = torch.where(from_first[None, :], a, b)
        out[tile_r, tile_c] = merged.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1, arg1_1 = inputs[:2]
    rows_shape = inputs[2]  # _shape_param_0 = [batch * seq, heads * head_dim]
    heads_shape = inputs[3]  # _shape_param_1 = [batch, seq, heads, head_dim]
    out_shape = inputs[5]  # _shape_param_3 = [batch * seq, hidden]
    permute = arg0_1.permute(0, 2, 1, 3)  # [batch, seq, heads, head_dim]
    view_1 = arg1_1.view(rows_shape).view(heads_shape)
    rows = permute.size(0) * permute.size(1)
    # The cat's operands with the dims behind the sequence merged. The views
    # fail, before the launch, for an input whose storage is not
    # [batch, seq, heads, head_dim].
    cat = cat_heads(permute.view(rows, -1), view_1.view(rows, -1))
    return (cat.view(out_shape),)
