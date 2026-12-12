"""better-benchmark repro sum_sum_e2c16e4d1008 (timm visformer_small training).

The BatchNorm training backward on channels-last activations, accumulated
into an existing gradient: from the bf16 output gradient ``grad``, the fp32
centered BatchNorm input ``x - mean`` (an input of the repro), ``invstd`` and
``weight`` it takes the per-channel sums ``sum(grad)`` and
``sum(grad * (x - mean))`` over (N, H, W) and returns ``sum(grad)``, the
weight gradient ``sum(grad * (x - mean)) * invstd`` and the accumulated input
gradient ``residual + (grad - (x - mean) * (sum_dot * c) * invstd**2
- sum_grad * c) * invstd * weight`` twice, in fp32 and rounded to bf16; ``c``
is the graph literal 9.964923469387754e-06 (1 / 100352, from the captured
128x28x28 activation) at every shape point. Inductor emits four kernels:

- ``triton_red_fused_convert_element_type_mul_sum_0``: split reduction; a
  looped reduction over each block of ``ROWS_PER_SPLIT`` rows of the
  ``[N*H*W, C]`` view writes the block's per-channel partial
  ``sum(grad * (x - mean))`` and ``sum(grad)`` to two fp32 ``[splits, C]``
  workspaces.
- ``triton_red_fused_convert_element_type_mul_sum_1``: sums the
  ``grad * (x - mean)`` partials per channel and stores the sum and the weight
  gradient (the sum times ``invstd``).
- ``triton_red_fused_convert_element_type_sum_2``: sums the ``grad`` partials
  per channel.
- ``triton_poi_fused_add_convert_element_type_mul_sub_unsqueeze_3``: reloads
  ``grad`` and ``x - mean`` and writes the accumulated input gradient to an
  fp32 and a bf16 output. Inductor's fp fusion contracts its three products
  that an add or a subtraction reads (the projection's, the mean's and the
  one added to the residual) into fmas, which the port states with
  ``torch.addcmul`` and ``torch.add(..., alpha=)``: with channel sums that
  are exact, both backends' gradients then equal Inductor's bit for bit,
  where the products and sums written out round up to three times more (a
  quarter of the fp32 elements differ on Triton, which contracts none of
  them here, and 0.2% on CuTe, which leaves the product it subtracts from
  the widened bf16 ``grad`` rounded).

The split is Inductor's at shape point 11133330: 512 blocks of 196 rows
(100352 rows). The blocks divide the rows evenly there and at the repro's
other two shape points, so the split kernel sums a whole dim of
``[splits, 196, C]`` views; ``forward()`` rejects rows that are not a multiple
of 196 before its first launch. The kernels read views of channels-last
activations; where an activation has another layout (the NCHW residual of
shape point 2e5336a2) the view fails before the first launch.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point 11133330: blocks of 196 rows (512 of them).
ROWS_PER_SPLIT = 196


@helion.kernel(static_shapes=True)
def bn_bwd_partial_sums(
    grad_blocks: torch.Tensor, centered_blocks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # grad_blocks (bf16), centered_blocks (fp32): [splits, rows_per_split, C]
    # views of the channels-last gradient and centered BatchNorm input.
    splits, rows_per_split, channels = grad_blocks.shape
    dot_partial = torch.empty(
        [splits, channels], dtype=torch.float32, device=grad_blocks.device
    )
    grad_partial = torch.empty(
        [splits, channels], dtype=torch.float32, device=grad_blocks.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        grad = grad_blocks[tile_s, :, tile_c].to(torch.float32)
        centered = centered_blocks[tile_s, :, tile_c]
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
def bn_bwd_grad_input_accumulate(
    residual: torch.Tensor,
    grad: torch.Tensor,
    centered: torch.Tensor,
    dot_sum: torch.Tensor,
    invstd: torch.Tensor,
    grad_sum: torch.Tensor,
    weight: torch.Tensor,
    inv_count: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # residual (fp32), grad (bf16), centered (fp32): [N*H*W, C] views of the
    # channels-last activations; the rest: [C] fp32.
    rows, channels = grad.shape
    out = torch.empty([rows, channels], dtype=torch.float32, device=grad.device)
    out_lowp = torch.empty([rows, channels], dtype=grad.dtype, device=grad.device)
    for tile_r, tile_c in hl.tile([rows, channels]):
        scale = invstd[tile_c]
        projection = dot_sum[tile_c] * inv_count * (scale * scale)
        g = grad[tile_r, tile_c].to(torch.float32)
        # residual + (grad - centered * projection - grad_sum * inv_count)
        # * (scale * weight) as Inductor's kernel computes it: fp fusion
        # contracts all three products with the subtraction or add that
        # reads them, fma(-centered, projection, grad),
        # fma(-grad_sum, inv_count, .) and fma(., scale * weight, residual).
        y = torch.addcmul(g, centered[tile_r, tile_c], -projection)
        y = torch.add(y, grad_sum[tile_c], alpha=-inv_count)
        total = torch.addcmul(residual[tile_r, tile_c], y, scale * weight[tile_c])
        out[tile_r, tile_c] = total
        out_lowp[tile_r, tile_c] = total.to(out_lowp.dtype)
    return out, out_lowp


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad, centered, invstd, weight, residual = inputs[:5]
    n, c, h, w = grad.shape
    rows = n * h * w
    if rows % ROWS_PER_SPLIT != 0:
        raise ValueError(
            f"this port splits the channel sums into {ROWS_PER_SPLIT}-row blocks; "
            f"{rows} rows are not a multiple"
        )
    splits = rows // ROWS_PER_SPLIT

    def flat(t: torch.Tensor) -> torch.Tensor:
        return t.permute(0, 2, 3, 1).view(rows, c)

    grad_rows = flat(grad)
    centered_rows = flat(centered)
    residual_rows = flat(residual)
    dot_partial, grad_partial = bn_bwd_partial_sums(
        grad_rows.view(splits, ROWS_PER_SPLIT, c),
        centered_rows.view(splits, ROWS_PER_SPLIT, c),
    )
    dot_sum, weight_grad = bn_bwd_dot_sum_weight_grad(dot_partial, invstd)
    grad_sum = bn_bwd_grad_sum(grad_partial)
    grad_input, grad_input_lowp = bn_bwd_grad_input_accumulate(
        residual_rows,
        grad_rows,
        centered_rows,
        dot_sum,
        invstd,
        grad_sum,
        weight,
        9.964923469387754e-06,
    )
    return (
        grad_sum,
        weight_grad,
        grad_input.view(n, h, w, c).permute(0, 3, 1, 2),
        grad_input_lowp.view(n, h, w, c).permute(0, 3, 1, 2),
    )
