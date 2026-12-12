"""better-benchmark repro pointwise_260db4f7087d (hf/train XLNetLMHeadModel).

Inductor emits one pointwise kernel, ``triton_poi_fused_view_0``: the backward
of XLNet's relative shift, ``slice_scatter(base, src, 2, 1)`` of a bf16
``[N, H, rows, cols]`` base and a bf16 source that the graph views as
``[N, H, rows - 1, cols]``: row 0 of each plane is the base's and row ``r >=
1`` is the source's row ``r - 1``. The graph's views and its permute of a
size-1 dim are free. The kernel runs over the contiguous output as one flat
dimension and recovers the plane, the row and the position inside the plane
with divisions and remainders. Per element it loads the base at the output's
position (unmasked, in every row) and the source one row up, masked to the
rows ``>= 1``, widens both to fp32, selects by the row and stores one bf16
element: two loads and one store. The port tiles ``(n * H + h, row, col)`` of
the same storage (``[N*H, rows, cols]`` views of the base and the output,
``[N*H, rows - 1, cols]`` of the source) with the same two loads and the same
select; the output is returned through the graph's ``[N*H, cols', rows']``
view of the buffer.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def slice_scatter_rows(src: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    # src: [planes, rows - 1, cols] bf16; base: [planes, rows, cols] bf16;
    # views of the contiguous inputs.
    planes, rows, cols = base.shape
    out = torch.empty([planes, rows, cols], dtype=base.dtype, device=base.device)
    for tile_p, tile_r, tile_c in hl.tile([planes, rows, cols]):
        kept = base[tile_p, tile_r, tile_c].to(torch.float32)
        # slice_scatter(base, src, 2, 1): the rows from 1 on are the source's.
        scattered = (tile_r.index >= 1)[None, :, None]
        shifted = hl.load(
            src, [tile_p, tile_r.index - 1, tile_c], extra_mask=scattered
        ).to(torch.float32)
        out[tile_p, tile_r, tile_c] = torch.where(scattered, shifted, kept).to(
            out.dtype
        )
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1, arg1_1 = inputs[:2]
    src_shape = inputs[2]  # _shape_param_0 = [N, H, rows - 1, cols]
    out_shape = inputs[5]  # _shape_param_3 = [N*H, cols', rows']
    n, h, rows, cols = arg1_1.shape
    if list(src_shape) != [n, h, rows - 1, cols]:
        raise ValueError(f"unexpected source shape {src_shape} for {arg1_1.shape}")
    out = slice_scatter_rows(
        arg0_1.view(n * h, rows - 1, cols), arg1_1.view(n * h, rows, cols)
    )
    return (out.view(out_shape),)
