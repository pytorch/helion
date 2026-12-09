"""better-benchmark repro sum_sum_f9e4c9d243d2 (torchbench shufflenet_v2_x1_0 training).

Part of the backward of two consecutive ShuffleNetV2 units. The gradient of a
unit's input is a concatenation along the channels: the first 116 channels of
a contiguous bf16 ``[N, 232, H, W]`` gradient (the half that the unit passes
through) and a channels-last bf16 ``[N, 116, H, W]`` gradient (its branch's).
The backward of the channel shuffle that produced that input transposes the
concatenation's channel pairs, ``cat.view(N, 116, 2, H, W).permute(0, 2, 1,
3, 4)`` cloned to a contiguous ``[N, 232, H, W]`` output. The second half of
that output is the gradient of the ReLU that ends the previous unit's branch,
whose backward is ``grad = where(relu(y) <= 0, fill, shuffled[:, 116:])``
with the BatchNorm output recomputed from its saved statistics, ``y = (x -
mean) * invstd * weight + bias`` (``x`` the channels-last bf16 BatchNorm
input, ``fill`` a 0-d bf16 tensor). The BatchNorm training backward takes the
per-channel sums ``sum(grad)`` and ``sum(grad * (x - mean))`` over (N, H, W)
and returns ``sum(grad)``, the weight gradient ``sum(grad * (x - mean)) *
invstd`` and the input gradient ``(grad - (x - mean) * (sum_dot * c) *
invstd**2 - sum_grad * c) * invstd * weight`` in bf16; ``c`` is the graph
literal 3.985969387755102e-05 (1 / 25088, from the captured 128x14x14
activation). Inductor emits five kernels:

- ``triton_poi_fused_cat_clone_permute_slice_view_0``: the shuffled
  concatenation. Inductor runs over the ``[N * 232, H * W]`` concatenation
  in its own channel order; each element is one load, of the gradient its
  channel belongs to (two loads masked to their channel ranges, widened to
  fp32 and merged with a ``where``), and one bf16 store at its transposed
  channel pair.
- ``triton_poi_fused_add_cat_clone_convert_element_type_le_mul_permute_relu_slice_sub_unsqueeze_view_where_1``:
  the ReLU backward. It recomputes ``y``, loads the second half of the
  shuffled gradient and stores ``grad`` to an fp32 NCHW temporary. Inductor's
  fp fusion contracts ``y``'s last product into its add, ``fma((x - mean) *
  invstd, weight, bias)``, which the port states with ``torch.addcmul``: the
  mask follows the fma where the rounded product cancels the bias (eager's
  mask follows the rounded product there).
- ``triton_red_fused_convert_element_type_mul_squeeze_sub_sum_unsqueeze_2``:
  split reduction; a looped reduction over each block of ``ROWS_PER_SPLIT``
  rows of the ``[N*H*W, C]`` view writes the block's per-channel partial
  ``sum(grad * (x - mean))`` to an fp32 ``[C, splits]`` workspace.
- ``triton_per_fused_convert_element_type_mul_squeeze_sub_sum_unsqueeze_3``:
  a persistent reduction that sums the partials per channel and stores the
  sum and the weight gradient (the sum times ``invstd``).
- ``triton_red_fused_convert_element_type_mul_squeeze_sub_sum_unsqueeze_4``:
  a looped reduction over the ``N*H*W`` rows per channel. Its first loop sums
  ``grad`` and the kernel stores the sum; its second loop reloads ``grad``,
  recomputes ``x - mean`` and stores the channels-last bf16 input gradient.

Like Inductor (no ``emulate_precision_casts``), the graph's bf16 rounding of
``y`` before the ReLU stays in fp32.

The port states two fmas in the input gradient: ``fma(-(x - mean),
projection, grad)`` with ``torch.addcmul`` and ``fma(-sum_grad, c, .)`` with
``torch.add`` and ``alpha``. The first is Inductor's fp fusion, in each of
its compiles. The second is not fp fusion: only ptxas makes it, and only in
Inductor's default compile, so either rounding is Inductor's, and the port
keeps the fused one, which is not the less accurate. ``sum_grad * c`` does
not change in the row loop, so the PTX of every compile takes the product
ahead of the loop; with one channel per program (``XBLOCK = 1``, the default
compile) ptxas folds it into the loop's subtraction, while the
coordinate-descent and max-autotune compiles, tuned to two channels per
program (``XBLOCK = 2``), take both channels' products in one packed
multiply and subtract them rounded. That moves a bf16 ulp in about 6500 of
the 2.9M elements between Inductor's own compiles. The port's input gradient
differs from the default compile's, the one the checks judge it against,
only in channels whose sums the two add in another order (about 100
elements at the default configs) and from the tuned compiles' as the
default compile's does.

The port tiles the first two kernels' own dims (Inductor indexes each as two
flat dimensions and recovers the others with divisions and remainders): the
shuffle over ``[N, 116, 2, H * W]``, the concatenation's channel pairs, with
both gradients viewed as their halves of it, and the ReLU backward over
``[N, H * W, C]``. The two reductions run over rows of the ``[N*H*W, C]``
view of the channels-last BatchNorm input, where the NCHW temporary has no
such view: they load row ``j`` of it at ``(j // (H * W), j % (H * W))``, as
Inductor takes them from its row index.

The temporary has Inductor's layout: comprehensive padding rounds its
per-sample stride up to 128 bytes (``C * H * W = 22736`` to 22752 fp32
elements), so every sample the ReLU backward stores starts aligned. The port
allocates that storage on the host and passes the kernels a ``[N, H * W, C]``
alias of it.

The split is Inductor's at shape point 82bc110b, the repro's only one: 196
blocks of 128 rows (25088 rows). The blocks divide the rows evenly, so the
split kernel sums a whole dim of a ``[splits, 128, C]`` view; ``forward()``
rejects rows that are not a multiple of 128 before its first launch. The
kernels read views of the channels-last activations; for another layout a
view fails before the first launch.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split at shape point 82bc110b: blocks of 128 rows (196 of them).
ROWS_PER_SPLIT = 128

# Inductor's comprehensive padding (``padding_alignment_bytes`` and
# ``padding_stride_threshold``): a temporary's stride above 1024 elements is
# rounded up to a multiple of 128 bytes.
PADDING_ALIGNMENT_BYTES = 128
PADDING_STRIDE_THRESHOLD = 1024


@helion.kernel(static_shapes=True)
def cat_channel_shuffle_bwd(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    # x0: [N, K0, groups, H*W] bf16, the first channels of the contiguous
    # gradient; x1: [N, K1, groups, H*W] bf16, a view of the channels-last
    # gradient. With cat = cat([x0, x1], 1), a [N, K0 + K1, groups, H*W] view
    # of the concatenated channels, writes cat.permute(0, 2, 1, 3).
    batch, pairs0, groups, plane = x0.shape
    pairs = pairs0 + x1.size(1)
    out = torch.empty([batch, groups, pairs, plane], dtype=x0.dtype, device=x0.device)
    for tile_n, tile_k, tile_g, tile_s in hl.tile([batch, pairs, groups, plane]):
        k = tile_k.index
        from_x0 = (k < pairs0)[None, :, None, None]
        from_x1 = (k >= pairs0)[None, :, None, None]
        v0 = hl.load(x0, [tile_n, tile_k, tile_g, tile_s], extra_mask=from_x0).to(
            torch.float32
        )
        v1 = hl.load(x1, [tile_n, k - pairs0, tile_g, tile_s], extra_mask=from_x1).to(
            torch.float32
        )
        v = torch.where(from_x0, v0, v1)
        out[tile_n, tile_g, tile_k, tile_s] = v.permute(0, 2, 1, 3).to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def relu_bwd(
    bn_input: torch.Tensor,
    mean: torch.Tensor,
    invstd: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    fill: torch.Tensor,
    grad_out: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    # bn_input: [N, H*W, C] bf16, a view of the channels-last BatchNorm input;
    # mean, invstd, weight, bias: [C] fp32; fill: 0-d bf16; grad_out:
    # [N, H*W, C] bf16, a view of the shuffled gradient's second half; out:
    # [N, H*W, C] fp32, a view of the NCHW temporary (padded sample stride).
    batch, plane, channels = bn_input.shape
    for tile_n, tile_s, tile_c in hl.tile([batch, plane, channels]):
        centered = bn_input[tile_n, tile_s, tile_c].to(torch.float32) - mean[tile_c]
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(centered * invstd, weight,
        # bias). The rounded product differs where it cancels against the
        # bias, at the zero that the ReLU mask compares y with.
        y = torch.addcmul(bias[tile_c], centered * invstd[tile_c], weight[tile_c])
        out[tile_n, tile_s, tile_c] = torch.where(
            torch.relu(y) <= 0.0,
            fill[()].to(torch.float32),
            grad_out[tile_n, tile_s, tile_c].to(torch.float32),
        )
    return out


@helion.kernel(static_shapes=True)
def bn_bwd_dot_partials(
    grad: torch.Tensor, x_blocks: torch.Tensor, mean: torch.Tensor
) -> torch.Tensor:
    # grad: [N, H*W, C] fp32, a view of the NCHW temporary; x_blocks:
    # [splits, rows_per_split, C] bf16, a view of the channels-last BatchNorm
    # input; mean: [C] fp32.
    plane = grad.size(1)
    splits, rows_per_split, channels = x_blocks.shape
    dot_partial = torch.empty(
        [channels, splits], dtype=torch.float32, device=grad.device
    )
    for tile_s, tile_c in hl.tile([splits, channels]):
        x = x_blocks[tile_s, :, tile_c].to(torch.float32)
        # The rows of the blocks (the iota over the block's reduction dim
        # takes each chunk's positions when the reduction is looped), and
        # each row's sample and plane position, as Inductor takes them from
        # the row index.
        row = tile_s.index[:, None] * rows_per_split + hl.arange(x.size(1))[None, :]
        g = hl.load(grad, [row // plane, row % plane, tile_c])
        dot = torch.sum(g * (x - mean[tile_c]), dim=1)
        dot_partial[tile_c, tile_s] = dot.permute(1, 0)
    return dot_partial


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
        dot_sum[tile_c] = total
        weight_grad[tile_c] = total * invstd[tile_c]
    return dot_sum, weight_grad


@helion.kernel(static_shapes=True)
def bn_bwd_grad_sum_grad_input(
    grad: torch.Tensor,
    bn_input: torch.Tensor,
    mean: torch.Tensor,
    dot_sum: torch.Tensor,
    invstd: torch.Tensor,
    weight: torch.Tensor,
    inv_count: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    # grad: [N, H*W, C] fp32, a view of the NCHW temporary; bn_input:
    # [N*H*W, C] bf16, a view of the channels-last BatchNorm input; the rest:
    # [C] fp32.
    plane = grad.size(1)
    rows, channels = bn_input.shape
    grad_sum = torch.empty([channels], dtype=torch.float32, device=grad.device)
    out = torch.empty([rows, channels], dtype=bn_input.dtype, device=grad.device)
    for tile_c in hl.tile(channels):
        x = bn_input[:, tile_c].to(torch.float32)
        # Each row's sample and plane position, as Inductor takes them from
        # the row index (the iota over the rows' reduction dim takes each
        # chunk's positions when the reduction is looped).
        row = hl.arange(x.size(0))[:, None]
        g = hl.load(grad, [row // plane, row % plane, tile_c.index[None, :]])
        total = torch.sum(g, dim=0)
        grad_sum[tile_c] = total
        centered = x - mean[tile_c]
        scale = invstd[tile_c]
        projection = dot_sum[tile_c] * inv_count * (scale * scale)
        # grad - centered * projection - total * inv_count with each product
        # fused into its subtraction, fma(-centered, projection, grad) and
        # fma(-total, inv_count, .). The first is Inductor's fp fusion. The
        # second is not: only ptxas makes it, in Inductor's default compile
        # only (its tuned compiles subtract total * inv_count rounded; see
        # the module docstring).
        y = torch.addcmul(g, centered, -projection)
        y = torch.add(y, total, alpha=-inv_count)
        y = y * (scale * weight[tile_c])
        out[:, tile_c] = y.to(out.dtype)
    return grad_sum, out


def _padded_stride(stride: int, dtype: torch.dtype) -> int:
    """``stride`` (in elements) as Inductor's comprehensive padding leaves it."""
    align = PADDING_ALIGNMENT_BYTES // dtype.itemsize
    if stride > PADDING_STRIDE_THRESHOLD:
        stride = (stride + align - 1) // align * align
    return stride


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    grad_a, grad_b, bn_input, mean, invstd, weight, bias, fill = inputs[:8]
    pairs_shape = inputs[8]  # _shape_param_0 = [N, C, groups, H, W]
    shuffled_shape = inputs[9]  # _shape_param_1 = [N, groups * C, H, W]
    n, c, h, w = bn_input.shape
    groups = pairs_shape[2]
    plane = h * w
    rows = n * plane
    if rows % ROWS_PER_SPLIT != 0:
        raise ValueError(
            f"this port splits the channel sums into {ROWS_PER_SPLIT}-row blocks; "
            f"{rows} rows are not a multiple"
        )
    splits = rows // ROWS_PER_SPLIT

    # Every view of an input is taken before the first launch, so a layout
    # the port does not handle fails here. The graph's slice of the first
    # gradient is the literal [:, 0:116].
    x0 = grad_a[:, 0:116].view(n, -1, groups, plane)
    x1 = grad_b.permute(0, 2, 3, 1).view(n, plane, -1, groups).permute(0, 2, 3, 1)
    x_nhwc = bn_input.permute(0, 2, 3, 1)
    x_planes = x_nhwc.view(n, plane, c)
    x_blocks = x_nhwc.view(splits, ROWS_PER_SPLIT, c)
    x_rows = x_nhwc.view(rows, c)
    mean_c = mean.view(c)
    invstd_c = invstd.view(c)

    shuffled = cat_channel_shuffle_bwd(x0, x1).view(shuffled_shape)
    # The graph's slice of the shuffled gradient is the literal [:, 116:232].
    grad_out = shuffled[:, 116:232].view(n, c, plane).permute(0, 2, 1)

    # The temporary's NCHW storage with the plane and sample strides as
    # Inductor pads them, and its [N, H*W, C] alias.
    plane_stride = _padded_stride(plane, torch.float32)
    sample_stride = _padded_stride(c * plane_stride, torch.float32)
    grad = (
        torch.empty([n, sample_stride], dtype=torch.float32, device=bn_input.device)[
            :, : c * plane_stride
        ]
        .view(n, c, plane_stride)[:, :, :plane]
        .permute(0, 2, 1)
    )
    relu_bwd(x_planes, mean_c, invstd_c, weight, bias, fill, grad_out, grad)
    dot_partial = bn_bwd_dot_partials(grad, x_blocks, mean_c)
    dot_sum, weight_grad = bn_bwd_dot_sum_weight_grad(dot_partial, invstd_c)
    grad_sum, grad_input = bn_bwd_grad_sum_grad_input(
        grad, x_rows, mean_c, dot_sum, invstd_c, weight, 3.985969387755102e-05
    )
    return (
        shuffled,
        grad_sum,
        weight_grad,
        grad_input.view(n, h, w, c).permute(0, 3, 1, 2),
    )
