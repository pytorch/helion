"""better-benchmark repro pointwise_dfa214dc993f (torchbench squeezenet1_1).

The end of a SqueezeNet Fire module and the pooling after it: the ReLUs of the
two expand branches (contiguous bf16 ``[N, C, H, W]`` activations), their
concatenation along the channels, and a max pooling without padding (3x3
window, stride 2, dilation 1, ceil mode; the pooling's offsets output is
dead).

The port is one pointwise kernel, in the structure of the repro's oracle
(``_relu_cat_maxpool_values_kernel``): each element of a branch's half of the
pooled ``[N, 2C, OH, OW]`` output loads its ``kernel_h * kernel_w`` window
from that branch (nine unmasked loads: at these shape points the ceil-mode
windows end exactly at the image's edge), takes the NaN-propagating ReLU of
each value in fp32 and folds them with a NaN-propagating maximum in row-major
window order before the bf16 store. The kernel tiles the output of one
branch and computes both branches' elements at each position, so no load is
masked by its channel; the concatenation is never stored.

That is an exception to PORTING.md's first rule, by the user's decision of
2026-12-26 for this port. Inductor materializes the concatenation, since the
pooling reads each of its elements from several windows, and emits two
pointwise kernels: ``triton_poi_fused_cat_relu_0`` stores
``cat([relu(x0), relu(x1)], 1)`` to a temporary and
``triton_poi_fused__low_memory_max_pool_with_offsets_cat_relu_1`` pools it.
As those two kernels the port wrote and read back 12.6 MB that the oracle
never stores, and read 0.93 of it on a GB300 at the 55x55 shape point (two
launches of its kernels without any arithmetic took the oracle's time).

The math is that of Inductor's two kernels: the ReLU of each loaded bf16
value in fp32, then the window's maximum. The temporary held the ReLU's
results, which are bf16 values, so rounding them to it changed nothing.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def relu_cat_max_pool(
    x0: torch.Tensor,
    x1: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
    kernel_h: hl.constexpr,
    kernel_w: hl.constexpr,
    stride_h: hl.constexpr,
    stride_w: hl.constexpr,
) -> torch.Tensor:
    # x0, x1: [N, C, H, W] bf16, the contiguous activations; out0, out1:
    # [N, C, OH, OW] bf16, the first and the last C channels of the pooled
    # [N, 2C, OH, OW] output.
    batch, channels, out_h, out_w = out0.shape
    for tile_n, tile_c, tile_h, tile_w in hl.tile([batch, channels, out_h, out_w]):
        row = (tile_h.index * stride_h)[:, None]
        col = (tile_w.index * stride_w)[None, :]
        best0 = torch.relu(x0[tile_n, tile_c, row, col].to(torch.float32))
        best1 = torch.relu(x1[tile_n, tile_c, row, col].to(torch.float32))
        for offset in hl.static_range(1, kernel_h * kernel_w):
            i = offset // kernel_w
            j = offset % kernel_w
            value0 = torch.relu(x0[tile_n, tile_c, row + i, col + j].to(torch.float32))
            value1 = torch.relu(x1[tile_n, tile_c, row + i, col + j].to(torch.float32))
            best0 = torch.maximum(best0, value0)
            best1 = torch.maximum(best1, value1)
        out0[tile_n, tile_c, tile_h, tile_w] = best0.to(out0.dtype)
        out1[tile_n, tile_c, tile_h, tile_w] = best1.to(out1.dtype)
    return out0


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1, arg1_1 = inputs[:2]
    kernel_h, kernel_w = inputs[2]  # _shape_param_0 = kernel_size
    stride_h, stride_w = inputs[3]  # _shape_param_1 = stride
    n, channels, h, w = arg0_1.shape
    # The graph's padding is the literal [0, 0], its dilation [1, 1] and its
    # ceil mode True: a last window that overhangs the image would need
    # masked loads, which Inductor's kernel does not have at these shapes.
    if (h - kernel_h) % stride_h != 0 or (w - kernel_w) % stride_w != 0:
        raise ValueError(
            f"ceil-mode windows overhang the {h}x{w} image "
            f"(kernel {kernel_h}x{kernel_w}, stride {stride_h}x{stride_w})"
        )
    # The kernel computes an element of each branch at every position it
    # tiles, so the branches have one shape (a Fire module's expand branches).
    if arg1_1.shape != arg0_1.shape:
        raise ValueError(
            f"this port pools two branches of one shape, not "
            f"{tuple(arg0_1.shape)} and {tuple(arg1_1.shape)}"
        )
    out_h = (h - kernel_h) // stride_h + 1
    out_w = (w - kernel_w) // stride_w + 1
    out = torch.empty(
        [n, 2 * channels, out_h, out_w], dtype=arg0_1.dtype, device=arg0_1.device
    )
    out0, out1 = out.split(channels, 1)
    relu_cat_max_pool(
        arg0_1, arg1_1, out0, out1, kernel_h, kernel_w, stride_h, stride_w
    )
    return (out,)
