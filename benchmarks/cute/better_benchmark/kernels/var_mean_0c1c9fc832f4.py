"""better-benchmark repro var_mean_0c1c9fc832f4 (torchbench ResNets, training).

The end of a ResNet block in training: a BatchNorm training forward (eps
1e-5, momentum 0.1) on a contiguous NCHW bf16 activation, updating its running
mean and running variance inputs in place, whose affine output is added to
the bf16 shortcut and passed through ReLU. At the ported shape point
(e7ff3dbe, 128x1024x14x14) Inductor emits one looped reduction per channel,
``triton_red_fused_add_convert_element_type_copy__mul_relu_rsqrt_squeeze_sub_unsqueeze_var_mean_0``,
with two passes over the channel's ``N*H*W`` elements (flattened in (n, h, w)
order, ``n = r // (H*W)``, ``hw = r % (H*W)``):

- the first folds the activation into the channel's Welford ``var_mean``;
- after it the kernel stores the mean and ``rsqrt(m2 / (N*H*W) + 1e-5)`` and
  updates the running statistics (the graph's Bessel factor is the literal
  1.0001627869119323, 6144 / 6143 from the captured 96x8x8 activation, at
  every shape point);
- the second reloads the activation with the shortcut and stores
  ``relu((x - mean) * rstd * weight + bias + shortcut)`` in bf16. Like
  Inductor (no ``emulate_precision_casts``), the graph's bf16 rounding of the
  affine output before the add stays in fp32. Inductor's fp fusion contracts
  the affine's product into its add, ``fma((x - mean) * rstd, weight, bias)``,
  which the port states with ``torch.addcmul``: written as a product and an
  add, the Triton backend rounds twice (192 of the 25690112 bf16 elements
  differ), while CuTe's compiler contracts the product itself.

So the kernel reads the activation twice and the shortcut, the running
statistics, the weight and the bias once, and writes the mean, ``rstd``, both
running statistics and the output.

The port's kernel tiles the channels and, inside a channel tile, loops twice
over the channel's flattened ``(n, h*w)`` index with Inductor's index math
(element ``n * C * H*W + c * H*W + hw`` of the flat activation, ``n = r //
(H*W)``, ``hw = r % (H*W)``), as Inductor's kernel does. The loops are written
out because the channel's elements are two tensor dims of an NCHW activation
with the channel dim between them, not one strided dim of a view: reductions
over both full slices (``torch.sum(x[:, tile_c, :], dim=[0, 2])``) compile on
Triton, but CuTe declines them, and it declines loops over tiles of ``(n,
h*w)`` as well once the loop carries the two sums about a pivot. The first
loop adds each chunk's sums to the channel's.

The batch statistics are not computed the way Inductor's kernel computes
them. Inductor runs a Welford recurrence in fp32 (``welford_reduce`` per
element in lanes, a ``welford_combine`` tree over the lanes). The port takes a
channel's moments in one pass and in fp64: the sum of the elements' deviations
from the channel's first element (the pivot) and the sum of their squares. For
bf16 values these deviations and their squares are exact in fp64 (while the
channel's values stay within a factor 2**17 of the pivot), and so are their
sums while they fit 53 bits; past that they round at 2**-53. The chunks that
the loop cuts a channel into add their sums to the channel's, without a fold
or a division. The mean (the pivot plus the mean deviation), the variance
(``(sum_sq - sum * sum / count) / count``, whose cancellation is harmless
about a pivot that is one of the channel's values) and ``rstd = rsqrt(var +
eps)`` are fp64 values, each rounded once to fp32: in fp32, ``torch.rsqrt`` is
the GPU's approximate reciprocal square root on both backends and in
Inductor's kernel (in fp64 it measured within one fp64 ulp on both). The
running statistics' momentum updates are fp64 too (the variance's from the
fp64 variance, the mean's from the stored mean), with the graph's scalars as
the fp32 constants they are in the graph, and rounded once: in fp32 the update
rounds two or three times, depending on which product a compiler contracts
into the sum. A channel that holds an infinity or a NaN gets NaN for the mean,
``rstd`` and both running statistics, which is what Inductor's recurrence
returns (inf - inf) unless the infinity is the last element it folds. Finite
values give a finite mean and ``rstd``.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# The graph's scalars as the fp32 constants they are in its fp32 ops, in eager
# on CUDA and in Inductor's kernel alike: eps, the momentum weights of the
# batch and of the running statistics, and the unbiased-variance factor (the
# graph's literal, 6144 / 6143, at every shape point). The kernel computes
# with them in fp64, where the literals would be other numbers (fp64's 0.9 is
# 0.4 fp32 ulps above fp32's).
EPS, MOMENTUM, KEEP, UNBIAS = torch.tensor(
    [1e-05, 0.1, 0.9, 1.0001627869119323], dtype=torch.float32
).tolist()


@helion.kernel(static_shapes=True)
def bn_shortcut_add_relu(
    x: torch.Tensor,
    shortcut: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: hl.constexpr,
    momentum: hl.constexpr,
    keep: hl.constexpr,
    unbias: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # x, shortcut: [N, C, H*W] bf16, views of the contiguous NCHW inputs;
    # running_*: [C] fp32, updated in place; weight, bias: [C] fp32.
    batch, channels, plane = x.shape
    count = batch * plane
    x_flat = x.view(-1)
    shortcut_flat = shortcut.view(-1)
    mean_out = torch.empty([channels], dtype=torch.float32, device=x.device)
    rstd_out = torch.empty([channels], dtype=torch.float32, device=x.device)
    out = torch.empty([batch * channels * plane], dtype=x.dtype, device=x.device)
    for tile_c in hl.tile(channels):
        # The channel's moments about its first element, in fp64: the
        # deviations of bf16 values and their squares are exact there, and so
        # are their sums while they fit 53 bits, whatever chunks the channel
        # is cut into.
        pivot = x[0, tile_c, 0].to(torch.float64)
        shifted_sum = hl.zeros([tile_c], dtype=torch.float64)
        shifted_sq = hl.zeros([tile_c], dtype=torch.float64)
        for tile_r in hl.tile(count):
            # r: an index into the channel's flattened (n, h, w) elements;
            # index: that element's position in the flat activation.
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            shifted = x_flat[index].to(torch.float64) - pivot[None, :]
            shifted_sum = shifted_sum + torch.sum(shifted, dim=0)
            shifted_sq = shifted_sq + torch.sum(shifted * shifted, dim=0)
        offset = shifted_sum / count
        var64 = (shifted_sq - shifted_sum * offset) / count
        # A channel that holds an infinity has an infinite or NaN mean here
        # and a NaN variance (inf - inf); its mean is stored as NaN, as
        # Inductor's recurrence returns it.
        mean64 = pivot + offset
        spread = mean64 - mean64
        mean = torch.where(torch.isnan(spread), spread, mean64).to(torch.float32)
        # rstd from the fp64 variance, rounded once: fp64 rsqrt is within an
        # fp64 ulp; fp32 rsqrt is the GPU's approximation (in Inductor's too).
        rstd = torch.rsqrt(var64 + eps).to(torch.float32)
        mean_out[tile_c] = mean
        rstd_out[tile_c] = rstd
        # The momentum updates in fp64, rounded once: of the fp64 variance,
        # and of the mean as it is stored. In fp32 the two products' sum rounds
        # two or three times (Inductor's kernel: twice, one product fused).
        running_var[tile_c] = (
            var64 * unbias * momentum + running_var[tile_c].to(torch.float64) * keep
        ).to(torch.float32)
        running_mean[tile_c] = (
            mean.to(torch.float64) * momentum
            + running_mean[tile_c].to(torch.float64) * keep
        ).to(torch.float32)
        scale = weight[tile_c]
        shift = bias[tile_c]
        for tile_r in hl.tile(count):
            r = tile_r.index
            index = (
                (r // plane)[:, None] * (channels * plane)
                + tile_c.index[None, :] * plane
                + (r % plane)[:, None]
            )
            normalized = (x_flat[index].to(torch.float32) - mean[None, :]) * rstd[
                None, :
            ]
            # mul(mul, weight) + bias as Inductor's kernel computes it: fp
            # fusion contracts the product into the add,
            # fma(normalized, weight, bias).
            y = torch.addcmul(shift[None, :], normalized, scale[None, :])
            y = y + shortcut_flat[index].to(torch.float32)
            out[index] = torch.relu(y).to(out.dtype)
    return mean_out, rstd_out, out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    x, running_mean, running_var, weight, bias, shortcut = inputs[:6]
    if not (x.is_contiguous() and shortcut.is_contiguous()):
        # The kernel reads [N, C, H*W] views; checked before it updates the
        # running statistics in place.
        raise ValueError("this port handles contiguous NCHW activations")
    n, c, h, w = x.shape
    mean, rstd, out = bn_shortcut_add_relu(
        x.view(n, c, h * w),
        shortcut.view(n, c, h * w),
        running_mean,
        running_var,
        weight,
        bias,
        EPS,
        MOMENTUM,
        KEEP,
        UNBIAS,
    )
    return (
        rstd,
        out.view(n, c, h, w),
        mean.view(1, c, 1, 1),
        running_mean,
        running_var,
    )
