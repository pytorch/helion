"""better-benchmark repro pointwise_c7d4871a86a8 (timm dm_nfnet_f0).

The end of an NFNet block, the activation that opens the next (downsampling)
block and the 2x2 average pool of that block's shortcut. Inductor emits two
pointwise kernels:

- ``triton_poi_fused_add_convert_element_type_erf_mul_sigmoid_0``: the
  squeeze-and-excitation gate (``sigmoid`` of a bf16 ``[N, C, 1, 1]`` tensor)
  scales the channels-last bf16 ``[N, C, H, W]`` branch output, which is then
  multiplied by ``2.0``, by the block's 0-d skip-init gain (bf16 at the
  inference shape points, fp32 at the training one) and by ``0.2`` (the
  block's ``alpha``) and added to the channels-last bf16 shortcut. The kernel
  stores the scaled exact (erf) GELU of the sum, ``(sum * 0.5) * (erf(sum *
  0.7071067811865476) + 1) * 1.7015043497085571 * 0.8980265101338745``, in
  bf16, channels-last; the sum itself is not an output. Inductor indexes the
  dense storage as one flat dimension (the branch, the shortcut and the
  output at the flat index; the gate at ``(index // (H*W*C)) * C + index %
  C``; the gain at offset 0, i.e. four loads and one store per element) and
  computes everything in fp32: none of the graph's bf16 roundings is
  materialized (no ``emulate_precision_casts``), so the GELU reads the fp32
  sum and the ``1.7015...`` scale multiplies the fp32 GELU. Inductor's fp
  fusion contracts the ``0.2`` product into the add of the shortcut, which
  the port states with ``torch.add(..., alpha=0.2)``. The port tiles the
  same storage as ``[N, H*W, C]`` (views of the channels-last tensors),
  loads the ``[N, C]`` gate once per batch/channel tile and broadcasts it
  over the spatial dim.
- ``triton_poi_fused_avg_pool2d_1``: ``avg_pool2d`` of the activation with a
  2x2 window, stride 2, no padding, ``ceil_mode=True`` and
  ``count_include_pad=False`` (graph literals). ``H`` and ``W`` are even at
  every shape point, so every window is whole: each element of the dense
  channels-last ``[N, C, H/2, W/2]`` output loads its four bf16 activations
  unmasked, sums them in fp32 in row-major window order and divides by the
  literal ``4.0`` before the bf16 store. Inductor indexes the output as one
  flat dimension and recovers ``(n * H/2 + oh, ow, c)`` from it with
  divisions and remainders; the port tiles the four dimensions of the same
  storage (``[N, H, W, C]`` and ``[N, H/2, W/2, C]`` views) and gathers the
  window with the same affine index math, ``(2 * oh + i, 2 * ow + j)``.
  ``forward()`` rejects odd sizes, whose clipped windows Inductor would
  compile with masked loads and a per-position count.

Both outputs are returned as channels-last views.

With the fused add stated, the Triton backend's outputs equal Inductor's in
every element at the 128x256x64x64 shape point (with the product and the add
written out, 504 of the activation's 134217728 elements are one bf16 step
off). The CuTe backend's activation differs from Inductor's by one bf16 step
in 1547 elements either way, all of them from ``torch.erf``: CuTe's erf and
Triton's ``libdevice.erf`` are two implementations of the exact function,
each within about one fp32 ulp of it, whose results differ by one ulp for
22% of the arguments; on Triton's erf values CuTe's other statements give
Inductor's activation in every element, as does its pool on Inductor's
activation.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def se_scale_gain_add_gelu(
    x: torch.Tensor, gate: torch.Tensor, gain: torch.Tensor, shortcut: torch.Tensor
) -> torch.Tensor:
    # x, shortcut: [N, H*W, C], views of the channels-last tensors; gate: [N, C];
    # gain: 0-d.
    batch, plane, channels = x.shape
    out = torch.empty([batch, plane, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_s, tile_c in hl.tile([batch, plane, channels]):
        scale = torch.sigmoid(gate[tile_n, tile_c].to(torch.float32))
        y = x[tile_n, tile_s, tile_c].to(torch.float32) * scale[:, None, :]
        y = y * 2.0
        y = y * gain[()].to(torch.float32)
        # y * 0.2 + shortcut as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(y, 0.2, shortcut).
        y = torch.add(shortcut[tile_n, tile_s, tile_c].to(torch.float32), y, alpha=0.2)
        half = y * 0.5
        cdf = torch.erf(y * 0.7071067811865476) + 1
        gelu = half * cdf
        gelu = gelu * 1.7015043497085571
        out[tile_n, tile_s, tile_c] = (gelu * 0.8980265101338745).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def avg_pool_2x2(x: torch.Tensor) -> torch.Tensor:
    # x: [N, H, W, C], the storage-order view of the channels-last activation.
    n, height, width, channels = x.shape
    out_h = height // 2
    out_w = width // 2
    out = torch.empty([n, out_h, out_w, channels], dtype=x.dtype, device=x.device)
    for tile_n, tile_h, tile_w, tile_c in hl.tile([n, out_h, out_w, channels]):
        # The window's first row and column.
        row = tile_h.index * 2
        col = tile_w.index * 2
        # The 2x2 window in row-major order, v<row><col>.
        v00 = hl.load(x, [tile_n, row, col, tile_c]).to(torch.float32)
        v01 = hl.load(x, [tile_n, row, col + 1, tile_c]).to(torch.float32)
        v10 = hl.load(x, [tile_n, row + 1, col, tile_c]).to(torch.float32)
        v11 = hl.load(x, [tile_n, row + 1, col + 1, tile_c]).to(torch.float32)
        total = v00 + v01 + v10 + v11
        out[tile_n, tile_h, tile_w, tile_c] = (total / 4.0).to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    gate, x, gain, shortcut = inputs[:4]
    n, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError(f"the port pools whole 2x2 windows only, got {h}x{w}")
    act = se_scale_gain_add_gelu(
        x.permute(0, 2, 3, 1).view(n, h * w, c),
        gate.view(n, c),
        gain,
        shortcut.permute(0, 2, 3, 1).view(n, h * w, c),
    )
    act = act.view(n, h, w, c)
    # avg_pool2d(act, [2, 2], [2, 2], [0, 0], True, False): graph literals.
    pooled = avg_pool_2x2(act)
    return act.permute(0, 3, 1, 2), pooled.permute(0, 3, 1, 2)
