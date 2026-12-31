"""Row kernels at the edges of the CuTe row heuristics' gate
(``_row_tile_axes``): kernels that reduce a second block beside the row of
their reduction loop, and kernels with a block size that is no tile axis of
the rows.

Plain functions, which ``test/test_cute_row_seed_gates.py``,
``test/test_cute_row_packet_seeds.py`` and
``test/test_cute_rows_on_shared_threads.py`` bind with the settings they need.
"""

from __future__ import annotations

import torch

import helion.language as hl


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    """A row's max and sum: two reductions of one block."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = torch.softmax(row, dim=-1).to(out.dtype)
    return out


def softmax_rows_over_two_tiles(x: torch.Tensor) -> torch.Tensor:
    """``softmax_rows`` over ``(batch, row)`` tiles: two block sizes, both
    tile axes of the rows."""
    out = torch.empty_like(x)
    for tile_b, tile_m in hl.tile([x.size(0), x.size(1)]):
        row = x[tile_b, tile_m, :].to(torch.float32)
        out[tile_b, tile_m, :] = torch.softmax(row, dim=-1).to(out.dtype)
    return out


def row_and_half_norms(x: torch.Tensor) -> torch.Tensor:
    """An RMSNorm over the row and one over its first half: the kernel
    reduces two blocks, the row and its half."""
    rows, dim = x.shape
    half = dim // 2
    out = torch.empty_like(x)
    for tile in hl.tile(rows):
        row = x[tile, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        lo = x[tile, :half].to(torch.float32)
        lstd = torch.rsqrt(torch.mean(lo * lo, dim=-1, keepdim=True) + 1e-6)
        out[tile, :half] = (lo * rstd * lstd).to(out.dtype)
        out[tile, half:] = (x[tile, half:].to(torch.float32) * rstd).to(out.dtype)
    return out


def half_then_row_norms(x: torch.Tensor) -> torch.Tensor:
    """``row_and_half_norms`` with the half reduced first, so the half row
    holds the kernel's reduction loop and the whole row is the second
    reduced block."""
    half = x.size(1) // 2
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        lo = x[tile, :half].to(torch.float32)
        lstd = torch.rsqrt(torch.mean(lo * lo, dim=-1, keepdim=True) + 1e-6)
        row = x[tile, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        out[tile, :] = (row * rstd * lstd).to(out.dtype)
    return out


def row_and_half_norms_over_two_tiles(x: torch.Tensor) -> torch.Tensor:
    """``row_and_half_norms`` over ``(token, head)`` tiles."""
    half = x.size(2) // 2
    out = torch.empty_like(x)
    for tile_t, tile_h in hl.tile([x.size(0), x.size(1)]):
        row = x[tile_t, tile_h, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        lo = x[tile_t, tile_h, :half].to(torch.float32)
        lstd = torch.rsqrt(torch.mean(lo * lo, dim=-1, keepdim=True) + 1e-6)
        out[tile_t, tile_h, :half] = (lo * rstd * lstd).to(out.dtype)
        out[tile_t, tile_h, half:] = (
            x[tile_t, tile_h, half:].to(torch.float32) * rstd
        ).to(out.dtype)
    return out


def rows_over_two_sums(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Each row of ``x`` divided by its sum plus the sum of the row of ``y``,
    a tensor of another width: the kernel reduces two blocks."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        total = row.sum(-1, keepdim=True)
        other = y[tile, :].to(torch.float32).sum(-1, keepdim=True)
        out[tile, :] = (row / (total + other)).to(out.dtype)
    return out


def row_norm_beside_an_argmax(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row normalization of ``x`` and where the row of ``y``, of another width, has its
    largest element: an argmax combines within a warp, on threads of its own."""
    out = torch.empty_like(x)
    largest = torch.empty(y.size(0), dtype=torch.int64, device=y.device)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
        largest[tile] = torch.argmax(y[tile, :].to(torch.float32), dim=-1)
    return out, largest


def row_sum_then_half_row_sum_in_a_second_loop(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The sums of the rows and of their first halves, in a root loop each."""
    total = torch.empty(x.size(0), dtype=torch.float32, device=x.device)
    first = torch.empty_like(total)
    for tile in hl.tile(x.size(0)):
        total[tile] = x[tile, :].to(torch.float32).sum(-1)
    for tile in hl.tile(x.size(0)):
        first[tile] = x[tile, : x.size(1) // 2].to(torch.float32).sum(-1)
    return total, first


def row_norm_then_tiled_columns(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row normalization, then a device loop that tiles the columns of
    ``y``: a block size that is no axis of the root grid."""
    out = torch.empty_like(x)
    doubled = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
        for tile_c in hl.tile(y.size(1)):
            doubled[tile, tile_c] = y[tile, tile_c] * 2
    return out, doubled


def grid_row_norm_then_tiled_columns(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``row_norm_then_tiled_columns`` with the rows on ``hl.grid``: the
    kernel's one block size tiles the columns of ``y``."""
    out = torch.empty_like(x)
    doubled = torch.empty_like(y)
    for i in hl.grid(x.size(0)):
        row = x[i, :].to(torch.float32)
        out[i, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
        for tile_c in hl.tile(y.size(1)):
            doubled[i, tile_c] = y[i, tile_c] * 2
    return out, doubled


def softmax_rows_inner_block_size_first(x: torch.Tensor) -> torch.Tensor:
    """``softmax_rows_over_two_tiles`` whose inner tile axis takes a block
    size registered before the loop: the block sizes' order is not the tile
    axes' order."""
    out = torch.empty_like(x)
    block_size = hl.register_block_size(x.size(1))
    for tile_b, tile_m in hl.tile(
        [x.size(0), x.size(1)], block_size=[None, block_size]
    ):
        row = x[tile_b, tile_m, :].to(torch.float32)
        out[tile_b, tile_m, :] = torch.softmax(row, dim=-1).to(out.dtype)
    return out


def row_norm_beside_a_loop_sharing_a_block_size(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row normalization over ``(batch, row)`` tiles, then a root loop
    that tiles the vector ``y``, of another length, with the row axis' block
    size: a block size that two loops use over different extents."""
    out = torch.empty_like(x)
    doubled = torch.empty_like(y)
    block_size = hl.register_block_size(x.size(1))
    for tile_b, tile_m in hl.tile(
        [x.size(0), x.size(1)], block_size=[None, block_size]
    ):
        row = x[tile_b, tile_m, :].to(torch.float32)
        out[tile_b, tile_m, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    for tile in hl.tile(y.size(0), block_size=block_size):
        doubled[tile] = y[tile] * 2
    return out, doubled


def first_elements_then_row_norm(x: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    """A root loop of its own over the rows, tiled, then the row
    normalization in a second root loop: the first loop's block size is no
    tile axis of the reduced rows."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        first[tile] = x[tile, 0].to(torch.float32)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    return out


def grid_first_elements_then_row_norm(
    x: torch.Tensor, first: torch.Tensor
) -> torch.Tensor:
    """``first_elements_then_row_norm`` with the first loop on ``hl.grid``:
    the kernel's one block size tiles the reduced rows."""
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        first[i] = x[i, 0].to(torch.float32)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    return out


def tiled_first_elements_then_grid_row_norm(
    x: torch.Tensor, first: torch.Tensor
) -> torch.Tensor:
    """A tiled root loop without a reduction, then the row normalization on
    ``hl.grid``: the kernel's one block size is an axis of a root grid, but
    not of the one that reduces the rows."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        first[tile] = x[tile, 0].to(torch.float32)
    for i in hl.grid(x.size(0)):
        row = x[i, :].to(torch.float32)
        out[i, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    return out


def tiled_first_elements_then_grid_doubled_rows(
    x: torch.Tensor, first: torch.Tensor
) -> torch.Tensor:
    """``tiled_first_elements_then_grid_row_norm`` without the reduction:
    the row loop rolls a full slice that nothing reduces."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        first[tile] = x[tile, 0].to(torch.float32)
    for i in hl.grid(x.size(0)):
        out[i, :] = (x[i, :].to(torch.float32) * 2).to(out.dtype)
    return out


def row_norm_then_grid_doubled_rows(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row normalization, then an ``hl.grid`` root loop that sweeps rows of
    the same width: the second loop shares the row's block and has no block
    size."""
    out = torch.empty_like(x)
    doubled = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    for i in hl.grid(x.size(0)):
        doubled[i, :] = x[i, :] * 2
    return out, doubled


def two_row_norms_sharing_a_block_size(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two root loops over the rows with one registered block size, each
    reducing the row."""
    out = torch.empty_like(x)
    scaled = torch.empty_like(x)
    block_size = hl.register_block_size(x.size(0))
    for tile in hl.tile(x.size(0), block_size=block_size):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    for tile in hl.tile(x.size(0), block_size=block_size):
        row = x[tile, :].to(torch.float32)
        scaled[tile, :] = (row / row.amax(-1, keepdim=True)).to(scaled.dtype)
    return out, scaled


def two_row_norms_in_swapped_tile_orders(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two root loops that each reduce rows of one width, over the same two
    registered block sizes in opposite tile orders: ``x`` is ``[batch, head,
    row]`` and ``y`` is ``[head, batch, row]``."""
    out = torch.empty_like(x)
    scaled = torch.empty_like(y)
    batch = hl.register_block_size(x.size(0))
    heads = hl.register_block_size(x.size(1))
    for tile_b, tile_h in hl.tile([x.size(0), x.size(1)], block_size=[batch, heads]):
        row = x[tile_b, tile_h, :].to(torch.float32)
        out[tile_b, tile_h, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    for tile_h, tile_b in hl.tile([y.size(0), y.size(1)], block_size=[heads, batch]):
        row = y[tile_h, tile_b, :].to(torch.float32)
        scaled[tile_h, tile_b, :] = (row / row.amax(-1, keepdim=True)).to(scaled.dtype)
    return out, scaled


def row_norm_over_two_tiles_then_doubled_rows(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row normalization over ``(batch, head)`` tiles, then a root loop
    that sweeps the rows of ``y``, of the same width, over the batch axis'
    block size alone."""
    out = torch.empty_like(x)
    doubled = torch.empty_like(y)
    batch = hl.register_block_size(x.size(0))
    for tile_b, tile_h in hl.tile([x.size(0), x.size(1)], block_size=[batch, None]):
        row = x[tile_b, tile_h, :].to(torch.float32)
        out[tile_b, tile_h, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    for tile in hl.tile(y.size(0), block_size=batch):
        doubled[tile, :] = y[tile, :] * 2
    return out, doubled


def row_norm_then_grid_row_norm(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row normalization over tiles, then one on ``hl.grid`` over the same
    rows: both root loops reduce the row's block, and only the first has the
    kernel's block size."""
    out = torch.empty_like(x)
    scaled = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    for i in hl.grid(x.size(0)):
        row = x[i, :].to(torch.float32)
        scaled[i, :] = (row / row.amax(-1, keepdim=True)).to(scaled.dtype)
    return out, scaled


def two_row_norms_over_tiles_of_their_own(
    q: torch.Tensor, k: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A normalization of the rows of ``q`` and one of the rows of ``k``, of
    the same width, in two root loops: each loop reduces the row's block
    over a block size of its own."""
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    for tile in hl.tile(q.size(0)):
        row = q[tile, :].to(torch.float32)
        q_out[tile, :] = (row / row.sum(-1, keepdim=True)).to(q_out.dtype)
    for tile in hl.tile(k.size(0)):
        row = k[tile, :].to(torch.float32)
        k_out[tile, :] = (row / row.amax(-1, keepdim=True)).to(k_out.dtype)
    return q_out, k_out


def row_norm_beside_doubled_rows(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row normalization of ``x`` and, in the same loop, the rows of
    ``y``, of another width, doubled: a full slice swept beside the one
    reduced row."""
    out = torch.empty_like(x)
    doubled = torch.empty_like(y)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
        doubled[tile, :] = y[tile, :] * 2
    return out, doubled


def row_norm_then_tiled_doubled_rows(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row normalization, then a second tiled root loop that sweeps the
    same rows without reducing them: its block size tiles rows that nothing
    reduces."""
    out = torch.empty_like(x)
    doubled = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        out[tile, :] = (row / row.sum(-1, keepdim=True)).to(out.dtype)
    for tile in hl.tile(x.size(0)):
        doubled[tile, :] = x[tile, :] * 2
    return out, doubled


def masked_softmax_backward_rows(
    grad: torch.Tensor,
    keep: torch.Tensor,
    logits: torch.Tensor,
    row_max: torch.Tensor,
    row_sum: torch.Tensor,
    mask: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """An attention softmax's backward over ``[batch, heads, queries]`` rows of
    keys, as helion.inductor emits it (better-benchmark sum_1eeba9a28a57):
    dropout-kept gradient times the recomputed probabilities, their row sum,
    then the gradient swept over the row again, masked.  The lane split
    reduces and sweeps the row in two passes, and no reduction loop rolls
    it."""
    batch, heads, queries = row_max.shape
    for tile_z, tile_y, tile_x in hl.tile([batch, heads, queries]):
        # The mask's row as helion.inductor broadcasts it: through the row's
        # size, which keeps the row out of a reduction loop.
        rdim = hl.zeros([tile_x, grad.size(3)]).size(1)
        g = grad[tile_z, tile_y, tile_x, :].to(torch.float32)
        kept = keep[tile_z, tile_y, tile_x, :].to(torch.float32) * 1.1111111111111112
        s = logits[tile_z, tile_y, tile_x, :].to(torch.float32)
        m = row_max[tile_z, tile_y, tile_x][:, :, :, None]
        d = row_sum[tile_z, tile_y, tile_x][:, :, :, None]
        p = torch.exp(s - m) / d
        gp = g * kept * p
        dx = torch.addcmul(gp, -p, torch.sum(gp, -1, keepdim=True))
        row_mask = mask[tile_z, tile_x, :]
        masked = row_mask.reshape([tile_z, 1, tile_x, rdim])  # pyrefly: ignore
        out[tile_z, tile_y, tile_x, :] = torch.where(masked, 0.0, dx).to(out.dtype)
    return out


def row_norm_with_running_mean(x: torch.Tensor, stat: torch.Tensor) -> torch.Tensor:
    """A row's mean-centred values, its mean also folded into ``stat`` in
    place (a BatchNorm's running statistics): a buffer the kernel reads and
    writes behind its reduction."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        mean = torch.mean(row, dim=-1)
        out[tile, :] = (row - mean[:, None]).to(out.dtype)
        stat[tile] = stat[tile] * 0.9 + mean * 0.1
    return out


def two_part_row_means(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The means of the rows of two tensors whose rows have one length, each
    tensor in a root loop of its own over its rows, with a loop over each
    row's elements: the kernel of a reduction over a cat's two parts that
    helion.inductor emits as segment loops."""
    mean_a = torch.empty(a.size(0), dtype=torch.float32, device=a.device)
    mean_b = torch.empty(b.size(0), dtype=torch.float32, device=b.device)
    for tile in hl.tile(a.size(0)):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(a.size(1)):
            acc = acc + torch.sum(a[tile, tile_r].to(torch.float32), -1)
        mean_a[tile] = acc / a.size(1)
    for tile in hl.tile(b.size(0)):
        acc = hl.zeros([tile], dtype=torch.float32)
        for tile_r in hl.tile(b.size(1)):
            acc = acc + torch.sum(b[tile, tile_r].to(torch.float32), -1)
        mean_b[tile] = acc / b.size(1)
    return mean_a, mean_b


def two_run_row_norm(x: torch.Tensor, stat: torch.Tensor) -> torch.Tensor:
    """Each row of a ``[rows, 2, n]`` tensor centred on its mean over its two
    runs of ``n``, one load per run, the mean also folded into ``stat`` in
    place: the persistent kernel helion.inductor emits for a BatchNorm over
    two images, its runs unrolled."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        first = x[tile, 0, :].to(torch.float32)
        second = x[tile, 1, :].to(torch.float32)
        mean = torch.sum(first + second, -1) / (2 * x.size(2))
        out[tile, 0, :] = (first - mean[:, None]).to(out.dtype)
        out[tile, 1, :] = (second - mean[:, None]).to(out.dtype)
        stat[tile] = stat[tile] * 0.9 + mean * 0.1
    return out


def batch_norm_training_flat_runs(
    x: torch.Tensor,
    running_var: torch.Tensor,
    running_mean: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """A BatchNorm in training over a flat bf16 ``[32, 512, 4, 4]`` input with
    a LeakyReLU, as helion.inductor emits it (better-benchmark
    var_mean_3b8a231721ed): each channel's 512 elements, 32 runs of 16, read
    and written through a flat index of the channel and of the row's
    ``rdim`` (no reduction loop rolls the row), the running statistics read
    ahead of the reductions and updated in place behind them."""
    for tile_x in hl.tile(512):
        rdim = hl.zeros([tile_x, 512]).size(1)
        index = (
            16 * tile_x.index.reshape([tile_x, 1])  # pyrefly: ignore
            + 8192 * (hl.arange(rdim) // 16)
            + hl.arange(rdim) % 16
        )
        v = x[index].to(torch.float32)
        old_var = running_var[tile_x]
        old_mean = running_mean[tile_x]
        w = weight[tile_x]
        b = bias[tile_x]
        m = torch.sum(v, -1) / 512.0
        centred = v - m.reshape([tile_x, 1])  # pyrefly: ignore
        var = torch.sum(centred * centred, -1) / 512.0
        r = torch.rsqrt(var + 1e-05)
        y = centred * r.reshape([tile_x, 1]) * w.reshape([tile_x, 1])  # pyrefly: ignore
        y = y + b.reshape([tile_x, 1])  # pyrefly: ignore
        out[index] = torch.where(y > 0.0, y, y * 0.2).to(torch.bfloat16)
        mean[tile_x] = m
        rstd[tile_x] = r
        running_var[tile_x] = var * 1.0019569471624266 * 0.1 + old_var * 0.9
        running_mean[tile_x] = m * 0.1 + old_mean * 0.9


def argmax_rows(x: torch.Tensor) -> torch.Tensor:
    """Each row's argmax, whose combine stays within a warp: normalization
    rolls its row past the reduction thread cap whatever the threads
    (``cute_config_forms_wide_vector_row`` and
    ``cute_config_forms_unrolled_masked_row`` decline it)."""
    out = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = torch.argmax(x[tile, :], dim=-1)
    return out
