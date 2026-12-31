"""better-benchmark repro pointwise_ba25986618ef (torchbench shufflenet_v2_x1_0).

The end of a ShuffleNetV2 unit and the start of the next one: the second
branch's BatchNorm-inference + ReLU of a bf16 activation
(``relu((x - mean) * rsqrt(var + 1e-05) * weight + bias)`` with per-channel
bf16 statistics and affine parameters) is concatenated along the channels
behind the first branch's activation, which passes through unchanged; the
channel shuffle interleaves the two halves
(``cat.view(N, 2, C, H, W).permute(0, 2, 1, 3, 4).clone().view(N, 2C, H, W)``);
and the next unit splits the shuffled channels into two halves of C.

The port is one pointwise kernel, in the structure of the repro's oracle
(``_shuffle_bn_relu_kernel``): for each element of the two branches it loads
the first branch's value and the second branch's value with its channel's
four parameters, and stores the first to channel ``2c`` and the BatchNorm +
ReLU of the second to channel ``2c + 1`` of the shuffled output. Each branch
is read once and the output written once; no concatenation and no shuffled
temporary exist.

That is an exception to PORTING.md's first rule, by the user's decision of
2026-12-26 for this port. Inductor emits four pointwise kernels
(``triton_poi_fused_add_cat_convert_element_type_mul_relu_sub_unsqueeze_0``
stores the concatenation, ``triton_poi_fused_clone_permute_view_1`` the
shuffle's clone into a padded temporary, and
``triton_poi_fused_clone_permute_split_view_2`` and ``_3`` copy the
temporary's halves out): three passes over the activation behind the first.
As those four kernels, three of them copies at a copy's rate, the port read
0.61 of the oracle on a GB300.

The math is that of Inductor's first kernel, statement for statement: fp32
between the bf16 loads and stores, the graph's sqrt/reciprocal as ``rsqrt``,
and the bf16 cast before the ReLU not materialized (the ReLU of the rounded
value is the rounded ReLU). The oracle takes the reciprocal square root of
the 58 variances in a kernel of its own; here it is the fused kernel's.

Eager returns two views of the one shuffled ``[N, 2C, H, W]`` tensor, and so
does the port: the host allocates that tensor and hands the kernel the views
of its even and odd channels.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def shuffle_cat_batchnorm_relu(
    first: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out_first: torch.Tensor,
    out_x: torch.Tensor,
) -> torch.Tensor:
    # first: [N, C, H*W] bf16, a view of the strided first branch; x:
    # [N, C, H*W] bf16; mean, var, weight, bias: [C] bf16; out_first, out_x:
    # [N, C, H*W] bf16, the even and the odd channels of the shuffled
    # [N, 2C, H*W] output.
    batch, channels, plane = x.shape
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        passed = first[tile_n, tile_c, tile_s].to(torch.float32)
        y = x[tile_n, tile_c, tile_s].to(torch.float32)
        y = y - mean[tile_c].to(torch.float32)[None, :, None]
        rstd = torch.rsqrt(var[tile_c].to(torch.float32) + 1e-05)
        y = y * rstd[None, :, None]
        y = y * weight[tile_c].to(torch.float32)[None, :, None]
        y = y + bias[tile_c].to(torch.float32)[None, :, None]
        y = torch.relu(y)
        out_first[tile_n, tile_c, tile_s] = passed.to(out_first.dtype)
        out_x[tile_n, tile_c, tile_s] = y.to(out_x.dtype)
    return out_first


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    mean, x, var, weight, bias, first = inputs[:6]
    shuffle_shape = inputs[6]  # _shape_param_0 = [N, G, C, H, W]
    out_shape = inputs[7]  # _shape_param_1 = [N, G * C, H, W]
    n, groups, per_group, h, w = shuffle_shape
    plane = h * w
    # split(view_1, 58, 1) with two results: the graph's literal chunk size
    # covers half of the shuffled channels.
    half = 58
    if groups * per_group != 2 * half:
        raise ValueError(
            f"this port splits {groups * per_group} shuffled channels "
            f"into two chunks of {half}"
        )
    # The kernel stores a group of the shuffle per branch: cat([first, y], 1)
    # viewed as [N, G, C, H, W] has the first branch as group 0 and the second
    # as group 1 when there are two groups and each branch holds C channels.
    if groups != 2 or first.size(1) != per_group or x.size(1) != per_group:
        raise ValueError(
            f"this port shuffles two branches of equal width in two groups, not "
            f"{first.size(1)} and {x.size(1)} channels in {groups} groups of "
            f"{per_group}"
        )
    # Eager's layout of the two results: halves of one [N, G * C, H, W] tensor.
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    shuffled = out.view(n, per_group, groups, plane)
    shuffle_cat_batchnorm_relu(
        first.view(n, per_group, plane),
        x.view(n, per_group, plane),
        mean,
        var,
        weight,
        bias,
        shuffled[:, :, 0],
        shuffled[:, :, 1],
    )
    out0, out1 = out.split(half, 1)
    return out0, out1
