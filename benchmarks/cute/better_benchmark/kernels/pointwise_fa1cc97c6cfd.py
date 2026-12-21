"""better-benchmark repro pointwise_fa1cc97c6cfd (hf/train BartForCausalLM and others).

Inductor emits one pointwise kernel,
``triton_poi_fused_convert_element_type_slice_0``: the graph's
``x[0:-7].to(float32)``, a bf16 ``[rows, cols]`` table without its last seven
rows widened to a new contiguous fp32 ``[rows - 7, cols]`` buffer (one bf16
load and one fp32 store per element, no arithmetic). The slice is free: the
input is contiguous and the dropped rows are its last ones, so Inductor
indexes input and output as one flat dimension of ``(rows - 7) * cols``
elements and never reads the dropped rows. The port takes the same unsliced
input and tiles the same flat prefix of its flat view.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def slice_rows_to_fp32(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    flat = x.view(-1)
    n = (rows - 7) * cols  # the graph's slice(x, 0, 0, -7)
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n] = flat[tile_n].to(torch.float32)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    rows, cols = arg0_1.shape
    out = slice_rows_to_fp32(arg0_1)
    return (out.view(rows - 7, cols),)
