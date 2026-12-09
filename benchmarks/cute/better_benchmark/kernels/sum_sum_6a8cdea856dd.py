"""better-benchmark repro sum_sum_6a8cdea856dd (torchbench LearningToPaint training et al.).

A gradient join and a ReLU backward feeding the BatchNorm training backward
on channels-last bf16 activations (inception_v3, adv_inception_v3,
ghostnet_100, LearningToPaint and phlippe_resnet training): the two incoming
gradients are added and masked by the ReLU, ``grad = where(relu_out <= 0,
fill, grad_a + grad_b)`` (``fill`` a 0-d bf16 tensor); the BatchNorm backward
takes the per-channel sums ``sum(grad)`` and ``sum(grad * (x - mean))`` over
(N, H, W) and returns ``sum(grad)``, the weight gradient ``sum(grad * (x -
mean)) * invstd`` and the input gradient ``(grad - (x - mean) * (sum_dot * c)
* invstd**2 - sum_grad * c) * invstd * weight`` in bf16; ``c`` is the graph
literal 0.0001220703125 (1 / 8192, from the captured 128x8x8 activation) at
every shape point, not 1 / (N*H*W). Inductor emits four kernels:

- ``triton_red_fused_add_convert_element_type_le_mul_sub_sum_where_0``: split
  reduction; a looped reduction over each block of ``ROWS_PER_SPLIT`` rows of
  the ``[N*H*W, C]`` view recomputes ``grad`` and writes the block's
  per-channel partials ``sum(grad * (x - mean))`` and ``sum(grad)`` to two
  fp32 ``[splits, C]`` workspaces.
- ``triton_red_fused_add_convert_element_type_le_mul_sub_sum_where_1``: sums
  the ``grad * (x - mean)`` partials per channel and stores the sum and the
  weight gradient (the sum times ``invstd``).
- ``triton_red_fused_add_convert_element_type_le_sum_where_2``: sums the
  ``grad`` partials per channel.
- ``triton_poi_fused_add_convert_element_type_le_mul_sub_unsqueeze_where_3``:
  recomputes ``grad`` and ``x - mean`` and writes the input gradient.

Like Inductor (no ``emulate_precision_casts``), the graph's bf16 rounding of
the gradients' sum stays in fp32.

The split is Inductor's at shape point 1f3fcf29: 1024 blocks of 384 rows
(393216 rows). The blocks divide the rows evenly there, so the split kernel
sums a whole dim of ``[splits, 384, C]`` views; ``forward()`` rejects rows
that are not a multiple of 384 (the repro's other three shape points) before
its first launch. The kernels read views of channels-last activations; for
another layout a view fails before the first launch.

Inductor's fp fusion contracts the projection's product into its subtraction
in the last kernel, ``fma(-(x - mean), projection, grad)``, which the port
states with ``torch.addcmul``. No bf16 element of the repro's inputs depends
on it (their random ``mean`` and ``invstd`` make the projection large); with
the BatchNorm input's own mean and invstd, Inductor's output follows the fma
in each of the 18 elements, of 25M, where the rounded product gives another
value. The products with ``c``, a power of two, are exact, so the
subtraction of ``sum_grad * c`` stays as the graph writes it. With Inductor's
own sums, the last kernel reproduces Inductor's input gradient bit for bit
on both backends at the default configs. The port's sums add in another
order, which moves about 200 (Triton) and 900 (CuTe) of the 25M elements.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point 1f3fcf29: blocks of 384 rows (1024 of them).
ROWS_PER_SPLIT = 384


@helion.kernel(static_shapes=True)
def relu_bn_bwd_partial_sums(
    relu_out: torch.Tensor,
    fill: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    bn_input: torch.Tensor,
    mean: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # relu_out, grad_a, grad_b, bn_input: [splits, rows_per_split, C] bf16,
    # views of the channels-last activations; fill: 0-d bf16; mean: [C] fp32.
    splits, rows_per_split, channels = relu_out.shape
    dot_partial = torch.empty(
        [splits, channels], dtype=torch.float32, device=relu_out.device
    )
    grad_partial = torch.empty(
        [splits, channels], dtype=torch.float32, device=relu_out.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        total = grad_a[tile_s, :, tile_c].to(torch.float32) + grad_b[
            tile_s, :, tile_c
        ].to(torch.float32)
        grad = torch.where(
            relu_out[tile_s, :, tile_c].to(torch.float32) <= 0.0,
            fill[()].to(torch.float32),
            total,
        )
        centered = bn_input[tile_s, :, tile_c].to(torch.float32) - mean[tile_c]
        dot_partial[tile_s, tile_c] = torch.sum(grad * centered, dim=1)
        grad_partial[tile_s, tile_c] = torch.sum(grad, dim=1)
    return dot_partial, grad_partial


@helion.kernel(static_shapes=True)
def bn_bwd_dot_sum_weight_grad(
    dot_partial: torch.Tensor, invstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    splits, channels = dot_partial.shape
    dot_sum = torch.empty([channels], dtype=torch.float32, device=dot_partial.device)
    weight_grad = torch.empty(
        [channels], dtype=torch.float32, device=dot_partial.device
    )
    for tile_c in hl.tile(channels):
        total = torch.sum(dot_partial[:, tile_c], dim=0)
        dot_sum[tile_c] = total
        weight_grad[tile_c] = total * invstd[tile_c]
    return dot_sum, weight_grad


@helion.kernel(static_shapes=True)
def bn_bwd_grad_sum(grad_partial: torch.Tensor) -> torch.Tensor:
    splits, channels = grad_partial.shape
    grad_sum = torch.empty([channels], dtype=torch.float32, device=grad_partial.device)
    for tile_c in hl.tile(channels):
        grad_sum[tile_c] = torch.sum(grad_partial[:, tile_c], dim=0)
    return grad_sum


@helion.kernel(static_shapes=True)
def relu_bn_bwd_grad_input(
    relu_out: torch.Tensor,
    fill: torch.Tensor,
    grad_a: torch.Tensor,
    grad_b: torch.Tensor,
    bn_input: torch.Tensor,
    mean: torch.Tensor,
    dot_sum: torch.Tensor,
    invstd: torch.Tensor,
    grad_sum: torch.Tensor,
    weight: torch.Tensor,
    inv_count: hl.constexpr,
) -> torch.Tensor:
    # relu_out, grad_a, grad_b, bn_input: [N*H*W, C] bf16, views of the
    # channels-last activations; fill: 0-d bf16; the rest: [C] fp32.
    rows, channels = relu_out.shape
    out = torch.empty([rows, channels], dtype=grad_a.dtype, device=grad_a.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        total = grad_a[tile_r, tile_c].to(torch.float32) + grad_b[tile_r, tile_c].to(
            torch.float32
        )
        grad = torch.where(
            relu_out[tile_r, tile_c].to(torch.float32) <= 0.0,
            fill[()].to(torch.float32),
            total,
        )
        centered = bn_input[tile_r, tile_c].to(torch.float32) - mean[tile_c]
        scale = invstd[tile_c]
        projection = dot_sum[tile_c] * inv_count * (scale * scale)
        # grad - centered * projection as Inductor's kernel computes it: fp
        # fusion contracts the product into the subtraction,
        # fma(-centered, projection, grad). It contracts grad_sum * inv_count
        # into the next subtraction too, which changes no result: a product
        # with a power of two is exact.
        y = torch.addcmul(grad, centered, -projection)
        y = y - grad_sum[tile_c] * inv_count
        y = y * (scale * weight[tile_c])
        out[tile_r, tile_c] = y.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_a, grad_b, relu_out, fill, bn_input, mean, invstd, weight = inputs[:8]
    n, c, h, w = relu_out.shape
    rows = n * h * w
    if rows % ROWS_PER_SPLIT != 0:
        raise ValueError(
            f"this port splits the channel sums into {ROWS_PER_SPLIT}-row blocks; "
            f"{rows} rows are not a multiple"
        )
    splits = rows // ROWS_PER_SPLIT

    def flat(t: torch.Tensor) -> torch.Tensor:
        return t.permute(0, 2, 3, 1).view(rows, c)

    # Every view is taken before the first launch, so a layout the port does
    # not handle fails here.
    activations = [flat(t) for t in (relu_out, grad_a, grad_b, bn_input)]
    relu_rows, a_rows, b_rows, x_rows = activations
    relu_blocks, a_blocks, b_blocks, x_blocks = (
        t.view(splits, ROWS_PER_SPLIT, c) for t in activations
    )
    mean_c = mean.view(c)

    dot_partial, grad_partial = relu_bn_bwd_partial_sums(
        relu_blocks, fill, a_blocks, b_blocks, x_blocks, mean_c
    )
    dot_sum, weight_grad = bn_bwd_dot_sum_weight_grad(dot_partial, invstd)
    grad_sum = bn_bwd_grad_sum(grad_partial)
    grad_input = relu_bn_bwd_grad_input(
        relu_rows,
        fill,
        a_rows,
        b_rows,
        x_rows,
        mean_c,
        dot_sum,
        invstd,
        grad_sum,
        weight,
        0.0001220703125,
    )
    return grad_sum, weight_grad, grad_input.view(n, h, w, c).permute(0, 3, 1, 2)
