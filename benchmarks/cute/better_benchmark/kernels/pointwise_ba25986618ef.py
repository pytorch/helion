"""better-benchmark repro pointwise_ba25986618ef (torchbench shufflenet_v2_x1_0).

The end of a ShuffleNetV2 unit and the start of the next one: the second
branch's BatchNorm-inference + ReLU of a bf16 activation
(``relu((x - mean) * rsqrt(var + 1e-05) * weight + bias)`` with per-channel
bf16 statistics and affine parameters) is concatenated along the channels
behind the first branch's activation, which passes through unchanged; the
channel shuffle interleaves the two halves
(``cat.view(N, 2, C, H, W).permute(0, 2, 1, 3, 4).clone().view(N, 2C, H, W)``);
and the next unit splits the shuffled channels into two halves of C. Inductor
emits four pointwise kernels:

- ``triton_poi_fused_add_cat_convert_element_type_mul_relu_sub_unsqueeze_0``:
  a pointwise kernel over the contiguous ``[N, 2C, H * W]`` concatenation,
  indexed as one flat dimension with the channel and the position in the
  plane recovered by divisions and remainders. The first C channels are one
  load of the first branch (a strided ``[N, C, H, W]`` slice of a wider
  activation) masked to that channel range; the others are five loads (the
  second branch's activation and its four per-channel vectors) masked to
  theirs, computed in fp32 (the graph's sqrt/reciprocal becomes ``rsqrt``, and
  the bf16 cast before the ReLU is not materialized). The two are merged with
  a ``where`` and stored in bf16.
- ``triton_poi_fused_clone_permute_view_1``: the shuffle's clone. Each element
  of the ``[N, C, 2, H * W]`` temporary loads its element of the permuted
  ``[N, 2, C, H * W]`` view of the concatenation (one bf16 load, widened to
  fp32, and one bf16 store).
- ``triton_poi_fused_clone_permute_split_view_2`` and
  ``triton_poi_fused_clone_permute_split_view_3``: each copies one half of the
  temporary (its first or last ``C / 2`` rows of ``[2, H * W]``) into an
  output of C channels, one bf16 load and one bf16 store per element.

The temporary between the last three kernels has Inductor's layout:
comprehensive padding rounds the stride of its ``[2, H * W]`` rows up to 128
bytes (``2 * 784 = 1568`` to 1600 bf16 elements), so every row the shuffle
stores starts aligned. Its ``[N, 2C, H, W]`` view no longer exists in that
layout, which is why Inductor copies the two halves out of it instead of
returning views. The port allocates that storage on the host and passes the
shuffle the ``[N, C, 2, H * W]`` alias of it, and the two copies the first and
the last ``C / 2`` rows.

Inductor writes each half into a buffer of its own; eager returns two views
of the one shuffled ``[N, 2C, H, W]`` tensor, whose batch stride is that of 2C
channels. The port keeps eager's layout: the host allocates the
``[N, 2C, H, W]`` storage, each copy kernel writes its half of it (the same
loads and stores, the output's rows of ``[2, H * W]`` tiled like the
temporary's), and the two halves are returned.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's comprehensive padding (``padding_alignment_bytes`` and
# ``padding_stride_threshold``): a temporary's stride above 1024 elements is
# rounded up to a multiple of 128 bytes.
PADDING_ALIGNMENT_BYTES = 128
PADDING_STRIDE_THRESHOLD = 1024


@helion.kernel(static_shapes=True)
def cat_batchnorm_relu(
    first: torch.Tensor,
    x: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    # first: [N, C0, H*W] bf16, a view of the strided first branch; x:
    # [N, C1, H*W] bf16; mean, var, weight, bias: [C1] bf16. Writes
    # cat([first, relu(batchnorm(x))], 1).
    batch, first_channels, plane = first.shape
    channels = first_channels + x.size(1)
    out = torch.empty([batch, channels, plane], dtype=first.dtype, device=first.device)
    for tile_n, tile_c, tile_s in hl.tile([batch, channels, plane]):
        c = tile_c.index
        from_first = c < first_channels
        from_x = c >= first_channels
        cx = c - first_channels

        passed = hl.load(
            first, [tile_n, tile_c, tile_s], extra_mask=from_first[None, :, None]
        ).to(torch.float32)

        y = hl.load(x, [tile_n, cx, tile_s], extra_mask=from_x[None, :, None]).to(
            torch.float32
        )
        y = y - hl.load(mean, [cx], extra_mask=from_x).to(torch.float32)[None, :, None]
        rstd = torch.rsqrt(
            hl.load(var, [cx], extra_mask=from_x).to(torch.float32) + 1e-05
        )
        y = y * rstd[None, :, None]
        y = (
            y
            * hl.load(weight, [cx], extra_mask=from_x).to(torch.float32)[None, :, None]
        )
        y = y + hl.load(bias, [cx], extra_mask=from_x).to(torch.float32)[None, :, None]
        y = torch.relu(y)

        # cat([first, y], 1)
        merged = torch.where(from_first[None, :, None], passed, y)
        out[tile_n, tile_c, tile_s] = merged.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def shuffle_channels(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # x: [N, C, G, H*W] bf16, the permuted view of the concatenation; out:
    # [N, C, G, H*W] bf16, the temporary (padded row stride).
    batch, channels, groups, plane = x.shape
    for tile_n, tile_c, tile_g, tile_s in hl.tile([batch, channels, groups, plane]):
        v = x[tile_n, tile_c, tile_g, tile_s].to(torch.float32)
        out[tile_n, tile_c, tile_g, tile_s] = v.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def copy_first_half(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # x: [N, C/2, G, H*W] bf16, the temporary's first rows (padded row
    # stride); out: [N, C/2, G, H*W] bf16, the first output's storage.
    batch, rows, groups, plane = x.shape
    for tile_n, tile_r, tile_g, tile_s in hl.tile([batch, rows, groups, plane]):
        v = x[tile_n, tile_r, tile_g, tile_s].to(torch.float32)
        out[tile_n, tile_r, tile_g, tile_s] = v.to(out.dtype)
    return out


@helion.kernel(static_shapes=True)
def copy_second_half(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # x: [N, C/2, G, H*W] bf16, the temporary's last rows (padded row
    # stride); out: [N, C/2, G, H*W] bf16, the second output's storage.
    batch, rows, groups, plane = x.shape
    for tile_n, tile_r, tile_g, tile_s in hl.tile([batch, rows, groups, plane]):
        v = x[tile_n, tile_r, tile_g, tile_s].to(torch.float32)
        out[tile_n, tile_r, tile_g, tile_s] = v.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    mean, x, var, weight, bias, first = inputs[:6]
    shuffle_shape = inputs[6]  # _shape_param_0 = [N, G, C, H, W]
    out_shape = inputs[7]  # _shape_param_1 = [N, G * C, H, W]
    n, groups, per_group, h, w = shuffle_shape
    plane = h * w
    channels = groups * per_group
    # split(view_1, 58, 1) with two results: the graph's literal chunk size
    # covers half of the shuffled channels, a whole number of [G, H*W] rows.
    half = 58
    if channels != 2 * half or half % groups != 0:
        raise ValueError(
            f"this port splits {channels} channels shuffled in {groups} groups "
            f"into two chunks of {half}"
        )
    half_rows = half // groups
    cat = cat_batchnorm_relu(
        first.view(n, first.size(1), plane),
        x.view(n, x.size(1), plane),
        mean,
        var,
        weight,
        bias,
    )
    # The temporary's row stride, as Inductor pads it.
    align = PADDING_ALIGNMENT_BYTES // cat.dtype.itemsize
    row = groups * plane
    row_stride = row
    if row_stride > PADDING_STRIDE_THRESHOLD:
        row_stride = (row_stride + align - 1) // align * align
    shuffled = torch.empty(
        [n, per_group, row_stride], dtype=cat.dtype, device=cat.device
    )[:, :, :row].view(n, per_group, groups, plane)
    shuffle_channels(
        cat.view(n, groups, per_group, plane).permute(0, 2, 1, 3), shuffled
    )
    # Eager's layout of the two results: halves of one [N, G * C, H, W] tensor.
    out = torch.empty(out_shape, dtype=cat.dtype, device=cat.device)
    out0, out1 = out.split(half, 1)
    copy_first_half(shuffled[:, :half_rows], out0.view(n, half_rows, groups, plane))
    copy_second_half(shuffled[:, half_rows:], out1.view(n, half_rows, groups, plane))
    return out0, out1
