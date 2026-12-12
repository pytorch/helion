"""better-benchmark repro pointwise_ccd411f2a45d (torchbench nvidia_deeprecommender and others).

Inductor emits one pointwise kernel,
``triton_poi_fused_convert_element_type_0``: the bf16 cast of an fp32
parameter (the autocast copy of a weight or bias; ``[rows, cols]`` at this
shape point, rank 1, 3 or 4 at others). The input is dense, so Inductor
indexes its storage as one flat dimension (one fp32 load and one bf16 store
per element) and returns a buffer with the input's strides. The port tiles
the same flat view of the storage and returns the same view of its output.
Some of the repro's rank-4 points are channels-last weights: their storage is
dense in the order ``[N, H, W, C]``, which ``forward`` reads off the strides.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def cast_bf16(x: torch.Tensor) -> torch.Tensor:
    # x: [n] fp32, the flat view of the input's storage.
    n = x.size(0)
    out = torch.empty([n], dtype=torch.bfloat16, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = x[tile_n].to(torch.float32).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    dims = range(arg0_1.dim())
    # The input's dims in the order of its storage, outermost first (the
    # identity for a contiguous input); view() raises for an input that is
    # not dense in that order.
    order = sorted(dims, key=lambda dim: -arg0_1.stride(dim))
    storage = arg0_1.permute(order)
    out = cast_bf16(storage.view(-1)).view(storage.shape)
    return (out.permute([order.index(dim) for dim in dims]),)
