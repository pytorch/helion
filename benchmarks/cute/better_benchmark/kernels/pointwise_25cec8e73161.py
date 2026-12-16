"""better-benchmark repro pointwise_25cec8e73161 (hf/infer openai/gpt-oss-20b).

The gated activation of a mixture-of-experts MLP: each token's int64 expert
id is clamped to the last expert, the expert's bf16 bias row is added to the
token's bf16 ``[rows, 2 * half]`` projection, and the sum's interleaved
columns are split into a gate (the even columns) and a linear part (the odd
columns): ``out = (clamp(linear, -7, 7) + 1) * (g * sigmoid(g * 1.702))`` with
``g = min(gate, 7)``. Inductor emits two pointwise kernels:

- ``triton_poi_fused_clamp_max_0``: ``min(id, 31)`` over the int64 ids, stored
  in an int64 buffer that is returned and read by the next kernel.
- ``triton_poi_fused_add_clamp_max_clamp_min_convert_element_type_index_mul_sigmoid_slice_1``:
  a pointwise kernel over the bf16 ``[rows, half]`` output. Each element loads
  its row's clamped id (wrapping a negative one by the number of experts, as
  ``aten.index`` does), the odd and the even column of its pair from the
  projection and from the gathered bias row (four bf16 loads at stride 2),
  and computes everything in fp32: none of the graph's bf16 roundings is
  materialized (no ``emulate_precision_casts``), so the clamps read the fp32
  sums and the products the fp32 clamps. One bf16 store per element. Inductor
  indexes the output as one flat dimension and recovers the row and the
  column with a division and a remainder; the port tiles the two dimensions
  and reads the pairs through ``[rows, half, 2]`` and ``[experts, half, 2]``
  views of the two inputs (the graph's stride-2 slices of the sum).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def clamp_ids(ids: torch.Tensor) -> torch.Tensor:
    # ids: [rows] int64.
    n = ids.size(0)
    out = torch.empty([n], dtype=ids.dtype, device=ids.device)
    for tile_n in hl.tile(n):
        out[tile_n] = torch.clamp_max(ids[tile_n], 31)
    return out


@helion.kernel(static_shapes=True)
def gather_add_gated_activation(
    x: torch.Tensor, ids: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    # x: [rows, half, 2] bf16; ids: [rows] int64; table: [experts, half, 2]
    # bf16. Element 0 of a pair is the gate, element 1 the linear part.
    rows, half, _ = x.shape
    experts = table.size(0)
    out = torch.empty([rows, half], dtype=x.dtype, device=x.device)
    for tile_r, tile_h in hl.tile([rows, half]):
        # index(table, [ids])
        src = ids[tile_r]
        src = torch.where(src < 0, src + experts, src)
        linear = x[tile_r, tile_h, 1].to(torch.float32) + table[src, tile_h, 1].to(
            torch.float32
        )
        linear = torch.clamp_max(torch.clamp_min(linear, -7.0), 7.0) + 1.0
        gate = x[tile_r, tile_h, 0].to(torch.float32) + table[src, tile_h, 0].to(
            torch.float32
        )
        gate = torch.clamp_max(gate, 7.0)
        act = gate * torch.sigmoid(gate * 1.702)
        out[tile_r, tile_h] = (linear * act).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1, arg1_1, arg2_1 = inputs[:3]
    rows, cols = arg2_1.shape
    if cols % 2:
        raise ValueError(f"the port splits pairs of columns, got {cols} columns")
    half = cols // 2
    ids = clamp_ids(arg0_1)
    out = gather_add_gated_activation(
        arg2_1.view(rows, half, 2), ids, arg1_1.view(arg1_1.size(0), half, 2)
    )
    return ids, out
