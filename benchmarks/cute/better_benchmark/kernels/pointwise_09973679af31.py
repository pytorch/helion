"""better-benchmark repro pointwise_09973679af31 (torchbench/infer+train demucs).

Inductor emits one pointwise kernel, ``triton_poi_fused_glu_0``: the gated
linear unit over the channel dim of a contiguous bf16 ``[N, 2C, L]``
activation, ``x[:, :C] * sigmoid(x[:, C:])``, computed in fp32 and stored in
bf16 as a new contiguous ``[N, C, L]`` buffer (two loads and one store per
element). The two halves are free: Inductor indexes the output as one flat
dimension and, with ``M = C * L`` the size of a half, loads the value at
``index % M + 2 * M * (index // M)`` of the input's storage and its gate ``M``
elements further. The port tiles the same two index components, the batch
(``index // M``) and the position in a half (``index % M``), over the input
viewed as ``[N, 2, M]`` (free, since it is contiguous): half 0 holds the
values, half 1 the gates.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def glu(x: torch.Tensor) -> torch.Tensor:
    # x: [N, 2, M] bf16, the two halves of the gated dim with their dims merged.
    batch, _, half = x.shape
    out = torch.empty([batch, half], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([batch, half]):
        value = x[tile_n, 0, tile_m].to(torch.float32)
        gate = x[tile_n, 1, tile_m].to(torch.float32)
        out[tile_n, tile_m] = (value * torch.sigmoid(gate)).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    batch, channels, length = arg0_1.shape
    kept = channels // 2  # glu(x, 1) halves dim 1
    out = glu(arg0_1.view(batch, 2, kept * length))
    return (out.view(batch, kept, length),)
