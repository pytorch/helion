"""better-benchmark repro pointwise_f88c36f2e98a (torchbench/infer+train nvidia_deeprecommender).

Inductor emits one pointwise kernel, ``triton_poi_fused_constant_pad_nd_0``:
the graph's ``constant_pad_nd(x, [0, 0, 0, 1])``, a bf16 ``[rows, cols]``
activation with one zero row appended, written to a new contiguous bf16
``[rows + 1, cols]`` buffer. Inductor indexes the output as one flat dimension
of ``(rows + 1) * cols`` elements and recovers the row and the column with a
division and a remainder; each element loads the input at ``[row, col]``
(masked to the input's rows, the masked lanes reading as zero; widened to
fp32), selects zero in the padded row and is stored in bf16 (one load and one
store per element, no arithmetic). The port tiles the output's two dimensions
with the same masked load, select and store.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def pad_rows(x: torch.Tensor, pad: hl.constexpr) -> torch.Tensor:
    # x: [rows, cols] bf16; writes constant_pad_nd(x, [0, 0, 0, pad]), pad
    # zero rows below the input's.
    rows, cols = x.shape
    out_rows = rows + pad
    out = torch.empty([out_rows, cols], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([out_rows, cols]):
        in_rows = (tile_r.index < rows)[:, None]
        v = hl.load(x, [tile_r, tile_c], extra_mask=in_rows).to(torch.float32)
        out[tile_r, tile_c] = torch.where(in_rows, v, 0.0).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    # constant_pad_nd(arg0_1, [0, 0, 0, 1]): a graph literal, one row below.
    out = pad_rows(arg0_1, 1)
    return (out,)
