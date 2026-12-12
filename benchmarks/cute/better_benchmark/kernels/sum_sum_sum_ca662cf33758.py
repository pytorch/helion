"""better-benchmark repro sum_sum_sum_ca662cf33758 (torchbench/train/pytorch_unet).

ReLU backward feeding the BatchNorm training backward on NCHW bf16
activations with a batch of one, and the per-channel sums of its result (they
read like the bias gradient of the convolution before the BatchNorm):
``grad = where(relu_out <= 0, fill, grad_out)`` (``fill`` a 0-d bf16 tensor),
the per-channel sums ``sum(grad)`` and ``sum(grad * (x - mean))`` over
(N, H, W), the weight gradient ``sum(grad * (x - mean)) * invstd``, the input
gradient ``(grad - (x - mean) * (sum_dot * c) * invstd**2 - sum_grad * c)
* invstd * weight`` in bf16 and its per-channel sums in fp32; ``c`` is the
graph literal 1.6293013555787278e-06 (1 / 613760, the captured N*H*W) at
every shape point. Inductor emits six kernels:

- ``triton_red_fused_convert_element_type_le_mul_sub_sum_where_0``: split
  reduction; each block of ``elems_per_split`` elements of a channel's row
  of the ``[C, H*W]`` view writes its partial ``sum(grad * (x - mean))`` and
  ``sum(grad)`` to two fp32 ``[C, splits]`` workspaces.
- ``triton_per_fused_convert_element_type_le_mul_sub_sum_where_1``: sums a
  channel's ``grad * (x - mean)`` partials (a persistent reduction) and
  stores the weight gradient (the sum times ``invstd``) and the sum.
- ``triton_per_fused_convert_element_type_le_sum_where_2``: sums a channel's
  ``grad`` partials.
- ``triton_poi_fused_convert_element_type_le_mul_sub_unsqueeze_where_3``:
  recomputes ``grad`` and ``x - mean`` and writes the input gradient.
- ``triton_red_fused_sum_4``: the first level of the split reduction of the
  bf16 input gradient: the same blocks write their fp32 partial sum to an
  fp32 ``[C, splits]`` workspace.
- ``triton_per_fused_convert_element_type_sum_5``: sums a channel's partials.
  Like Inductor, the graph's bf16 round trip of this sum stays in fp32.
  Inductor's wrapper reuses the buffer of the ``grad * (x - mean)`` sums,
  dead after the pointwise kernel, as this output's storage; the port hands
  the kernel that buffer to write in place.

The split is Inductor's at shape point 39b5812f: 11 blocks of 55797 elements
per channel, the last one partial (55790 elements). Elsewhere the port keeps
55797-element blocks, so the split kernels loop over a block's elements with
an explicit ``hl.tile`` and masked loads, as Inductor's looped split
reductions do. The kernels read ``[C, H*W]`` views of NCHW activations with a
batch of one, which every shape point has; for a larger batch the view fails
before the first launch.

Each block is summed in Inductor's accumulator structure, in fp64: one
accumulator per lane of a registered element block (Inductor's ``_tmp20``
and ``_tmp25``, ``[XBLOCK, R0_BLOCK]``; 1024 lanes of 55 terms at this shape
point), a lane's fp32 term widened and added to its accumulator in every
step of the loop, and the accumulators summed once after it, that sum
rounded once at the fp32 store. The order of the adds is the config's, and
in fp32 some configs that the search can pick add a block's 55797 terms to
one accumulator in order and fail the anchored gate on the weight gradient:
an element block of one and, on the CuTe backend, which holds such an
accumulator as one scalar per thread, one thread along the block, as at its
default config at this shape point. fp64 accumulators round at 2**-53 of
the partial sums, so every config stores each block's sum of fp32 terms
within an fp64 rounding of its correctly rounded fp32 value and passes, for
fp64 additions that Inductor's kernel does not make (PORTING.md, "Long split
sums"; ``test/test_better_benchmark_statistics.py``).
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point 39b5812f: blocks of 55797 elements (11 per
# channel).
ELEMS_PER_SPLIT = 55797


@helion.kernel(static_shapes=True)
def relu_bn_bwd_partial_sums(
    relu_out: torch.Tensor,
    fill: torch.Tensor,
    grad_out: torch.Tensor,
    bn_input: torch.Tensor,
    mean: torch.Tensor,
    elems_per_split: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # relu_out, grad_out, bn_input: [C, H*W] views of the NCHW activations;
    # fill: 0-d; mean: [C].
    channels, elems = relu_out.shape
    splits = (elems + elems_per_split - 1) // elems_per_split
    dot_partial = torch.empty(
        [channels, splits], dtype=torch.float32, device=relu_out.device
    )
    grad_partial = torch.empty(
        [channels, splits], dtype=torch.float32, device=relu_out.device
    )
    # One accumulator per lane of the element block, like Inductor's R0_BLOCK
    # (module docstring).
    block_e = hl.register_block_size(elems_per_split)
    for tile_c, tile_s in hl.tile([channels, splits]):
        fill_value = fill[()].to(torch.float32)
        mean_c = mean[tile_c]
        dot = hl.zeros([tile_c, tile_s, block_e], dtype=torch.float64)
        total = hl.zeros([tile_c, tile_s, block_e], dtype=torch.float64)
        for tile_e in hl.tile(elems_per_split, block_size=block_e):
            elem = tile_s.index[:, None] * elems_per_split + tile_e.index[None, :]
            valid = (elem < elems) & (tile_e.index[None, :] < elems_per_split)
            mask = valid[None, :, :]
            relu = hl.load(relu_out, [tile_c, elem], extra_mask=mask)
            grad = torch.where(
                relu.to(torch.float32) <= 0.0,
                fill_value,
                hl.load(grad_out, [tile_c, elem], extra_mask=mask).to(torch.float32),
            )
            grad = torch.where(mask, grad, 0.0)
            x = hl.load(bn_input, [tile_c, elem], extra_mask=mask).to(torch.float32)
            centered = x - mean_c[:, None, None]
            # A lane past the end of a block holds x = 0, so its centered
            # value is -mean: the product is masked as well (0 * inf).
            dot = dot + torch.where(mask, grad * centered, 0.0).to(torch.float64)
            total = total + grad.to(torch.float64)
        dot_partial[tile_c, tile_s] = torch.sum(dot, dim=2).to(torch.float32)
        grad_partial[tile_c, tile_s] = torch.sum(total, dim=2).to(torch.float32)
    return dot_partial, grad_partial


@helion.kernel(static_shapes=True)
def bn_bwd_dot_sum_weight_grad(
    dot_partial: torch.Tensor, invstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    channels, splits = dot_partial.shape
    dot_sum = torch.empty([channels], dtype=torch.float32, device=dot_partial.device)
    weight_grad = torch.empty(
        [channels], dtype=torch.float32, device=dot_partial.device
    )
    for tile_c in hl.tile(channels):
        total = torch.sum(dot_partial[tile_c, :], dim=1)
        weight_grad[tile_c] = total * invstd[tile_c]
        dot_sum[tile_c] = total
    return dot_sum, weight_grad


@helion.kernel(static_shapes=True)
def bn_bwd_grad_sum(grad_partial: torch.Tensor) -> torch.Tensor:
    channels, splits = grad_partial.shape
    grad_sum = torch.empty([channels], dtype=torch.float32, device=grad_partial.device)
    for tile_c in hl.tile(channels):
        grad_sum[tile_c] = torch.sum(grad_partial[tile_c, :], dim=1)
    return grad_sum


@helion.kernel(static_shapes=True)
def relu_bn_bwd_grad_input(
    relu_out: torch.Tensor,
    fill: torch.Tensor,
    grad_out: torch.Tensor,
    bn_input: torch.Tensor,
    mean: torch.Tensor,
    dot_sum: torch.Tensor,
    invstd: torch.Tensor,
    grad_sum: torch.Tensor,
    weight: torch.Tensor,
    inv_count: hl.constexpr,
) -> torch.Tensor:
    # relu_out, grad_out, bn_input: [C, H*W] views of the NCHW activations;
    # fill: 0-d; the rest: [C].
    channels, elems = relu_out.shape
    out = torch.empty([channels, elems], dtype=grad_out.dtype, device=grad_out.device)
    for tile_c, tile_e in hl.tile([channels, elems]):
        grad = torch.where(
            relu_out[tile_c, tile_e].to(torch.float32) <= 0.0,
            fill[()].to(torch.float32),
            grad_out[tile_c, tile_e].to(torch.float32),
        )
        centered = bn_input[tile_c, tile_e].to(torch.float32) - mean[tile_c][:, None]
        scale = invstd[tile_c]
        projection = dot_sum[tile_c] * inv_count * (scale * scale)
        y = grad - centered * projection[:, None]
        y = y - (grad_sum[tile_c] * inv_count)[:, None]
        y = y * (scale * weight[tile_c])[:, None]
        out[tile_c, tile_e] = y.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def grad_input_partial_sums(
    grad_input: torch.Tensor, elems_per_split: hl.constexpr
) -> torch.Tensor:
    # grad_input: [C, H*W] bf16; returns each channel's sums over its blocks
    # of elems_per_split elements as fp32 [C, splits].
    channels, elems = grad_input.shape
    splits = (elems + elems_per_split - 1) // elems_per_split
    partial = torch.empty(
        [channels, splits], dtype=torch.float32, device=grad_input.device
    )
    # The accumulators of relu_bn_bwd_partial_sums (module docstring).
    block_e = hl.register_block_size(elems_per_split)
    for tile_c, tile_s in hl.tile([channels, splits]):
        total = hl.zeros([tile_c, tile_s, block_e], dtype=torch.float64)
        for tile_e in hl.tile(elems_per_split, block_size=block_e):
            elem = tile_s.index[:, None] * elems_per_split + tile_e.index[None, :]
            valid = (elem < elems) & (tile_e.index[None, :] < elems_per_split)
            mask = valid[None, :, :]
            values = hl.load(grad_input, [tile_c, elem], extra_mask=mask)
            values = torch.where(mask, values.to(torch.float32), 0.0)
            total = total + values.to(torch.float64)
        partial[tile_c, tile_s] = torch.sum(total, dim=2).to(torch.float32)
    return partial


@helion.kernel(static_shapes=True)
def grad_input_sum(partial: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # partial: [C, splits] fp32; out: [C] fp32, written in place: the buffer
    # of the grad * (x - mean) sums, which Inductor's wrapper reuses as this
    # output's storage. The graph rounds this sum to bf16 and back; Inductor
    # keeps it in fp32.
    channels, splits = partial.shape
    for tile_c in hl.tile(channels):
        out[tile_c] = torch.sum(partial[tile_c, :], dim=1)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    relu_out, fill, grad_out, bn_input, mean, invstd, weight = inputs[:7]
    n, c, h, w = relu_out.shape
    elems = h * w

    def flat(t: torch.Tensor) -> torch.Tensor:
        # Fails for a batch of more than one image.
        return t.view(c, elems)

    mean_c = mean.view(c)
    dot_partial, grad_partial = relu_bn_bwd_partial_sums(
        flat(relu_out), fill, flat(grad_out), flat(bn_input), mean_c, ELEMS_PER_SPLIT
    )
    dot_sum, weight_grad = bn_bwd_dot_sum_weight_grad(dot_partial, invstd)
    grad_sum = bn_bwd_grad_sum(grad_partial)
    grad_input = relu_bn_bwd_grad_input(
        flat(relu_out),
        fill,
        flat(grad_out),
        flat(bn_input),
        mean_c,
        dot_sum,
        invstd,
        grad_sum,
        weight,
        1.6293013555787278e-06,
    )
    partial = grad_input_partial_sums(grad_input, ELEMS_PER_SPLIT)
    grad_input_total = grad_input_sum(partial, dot_sum)
    return grad_sum, weight_grad, grad_input.view(n, c, h, w), grad_input_total
