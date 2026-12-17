"""better-benchmark repro pointwise_f68e5f0d951d (torchbench/infer+train demucs).

Inductor emits one pointwise kernel, ``triton_poi_fused_add_relu_slice_0``: a
decoder step's ``relu(x) + skip[:, :, 1426:-1426]``, the ReLU of a contiguous
bf16 ``[N, C, L]`` activation added to the centre crop of the longer bf16
``[N, C, L + 2 * 1426]`` skip connection, computed in fp32 and stored in bf16
as a new contiguous ``[N, C, L]`` buffer (two loads and one store per
element). The crop is free: Inductor indexes the output as one flat dimension,
loads the activation at the flat index and the skip connection at
``1426 + index % L + (L + 2 * 1426) * (index // L)`` of its storage. The port
tiles the same two index components, the row (``index // L``, batch and
channel merged) and the position in it, over ``[N * C, L]`` views of the
activation and of the cropped skip connection (a strided view of the same
storage, taken in ``forward``).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def relu_add_cropped_skip(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    # x: [N*C, L] bf16; skip: [N*C, L] bf16, the crop of the skip connection's
    # longer rows.
    rows, length = x.shape
    out = torch.empty([rows, length], dtype=x.dtype, device=x.device)
    for tile_r, tile_l in hl.tile([rows, length]):
        act = torch.relu(x[tile_r, tile_l].to(torch.float32))
        res = skip[tile_r, tile_l].to(torch.float32)
        out[tile_r, tile_l] = (act + res).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1, arg1_1 = inputs[:2]
    batch, channels, length = arg0_1.shape
    rows = batch * channels
    # The graph's slice(arg1_1, 2, 1426, -1426), on the rows of a [N*C, L'] view.
    cropped = arg1_1.view(rows, arg1_1.size(2))[:, 1426:-1426]
    out = relu_add_cropped_skip(arg0_1.view(rows, length), cropped)
    return (out.view(batch, channels, length),)
