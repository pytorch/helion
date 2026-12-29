"""Grid lane loops around device loops, for ``cute_grid_lane_jam``.

Shared by the CuTe codegen tests (``test/test_cute_jam_grid_lanes_codegen.py``)
and their GPU twins (``test/test_cute_jam_grid_lanes_cuda.py``).  Under
``heads_config`` the eight heads of a tile are a lane loop of one thread
around the kernel's device loops over the keys.
"""

from __future__ import annotations

import torch

import helion.language as hl


def heads_config(key_loops: int, keys: int = 256) -> dict[str, object]:
    """One CTA per (batch, query): the eight heads as a thread's lane loop
    and, in each of ``key_loops`` device loops, ``keys`` keys on one thread
    per eight-wide packet (a warp for 256 keys, a two-warp shared-memory
    reduce for 512)."""
    return {
        "block_sizes": [1, 8, 1, *[keys] * key_loops],
        "num_threads": [1, 1, 1, *[keys // 8] * key_loops],
        "cute_vector_widths": [1, 1, 1, *[8] * key_loops],
        "cute_lane_layouts": ["blocked"] * (3 + key_loops),
    }


def bias_softmax(scores: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """T5's relative-position softmax: an online max and sum over the keys,
    then the normalized probabilities.  ``bias`` is laid out heads-innermost
    (``heads_innermost_bias``), so the heads of one key are adjacent."""
    batch, heads, q_len, k_len = bias.shape
    out = torch.empty_like(scores)
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, q_len]):
        row_max = hl.full([tile_b, tile_h, tile_q], float("-inf"), dtype=torch.float32)
        row_sum = hl.zeros([tile_b, tile_h, tile_q], dtype=torch.float32)
        for tile_k in hl.tile(k_len):
            x = scores[tile_b, tile_h, tile_q, tile_k].to(torch.float32) + bias[
                tile_b, tile_h, tile_q, tile_k
            ].to(torch.float32)
            new_max = torch.maximum(row_max, torch.amax(x, dim=-1))
            row_sum = row_sum * torch.exp(row_max - new_max) + torch.sum(
                torch.exp(x - new_max[:, :, :, None]), dim=-1
            )
            row_max = new_max
        for tile_k in hl.tile(k_len):
            x = scores[tile_b, tile_h, tile_q, tile_k].to(torch.float32) + bias[
                tile_b, tile_h, tile_q, tile_k
            ].to(torch.float32)
            probs = torch.exp(x - row_max[:, :, :, None]) / row_sum[:, :, :, None]
            out[tile_b, tile_h, tile_q, tile_k] = probs.to(out.dtype)
    return out


def head_quotients(scores: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``scores / bias + bias / (scores + 1)`` over a device loop of keys, with
    ``bias_softmax``'s heads-innermost bias: two elementwise fp32 quotients a
    key."""
    batch, heads, q_len, k_len = bias.shape
    out = torch.empty_like(scores)
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, q_len]):
        for tile_k in hl.tile(k_len):
            x = scores[tile_b, tile_h, tile_q, tile_k].to(torch.float32)
            y = bias[tile_b, tile_h, tile_q, tile_k].to(torch.float32)
            out[tile_b, tile_h, tile_q, tile_k] = (x / y + y / (x + 1.0)).to(out.dtype)
    return out


def nested_bias_exp(scores: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``exp(scores + bias)`` with ``bias_softmax``'s heads-innermost bias, in
    a device loop over the keys nested in one over the queries."""
    batch, heads, q_len, k_len = bias.shape
    out = torch.empty_like(scores)
    for tile_b, tile_h in hl.tile([batch, heads]):
        for tile_q in hl.tile(q_len):
            for tile_k in hl.tile(k_len):
                x = scores[tile_b, tile_h, tile_q, tile_k].to(torch.float32) + bias[
                    tile_b, tile_h, tile_q, tile_k
                ].to(torch.float32)
                out[tile_b, tile_h, tile_q, tile_k] = torch.exp(x).to(out.dtype)
    return out


def leading_batch_bias_exp(scores: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``exp(scores + bias)`` over a device loop of keys, with HF T5's
    batch-broadcast ``[1, heads, q, k]`` heads-innermost bias read as
    ``bias[0, ...]``."""
    batch, heads, q_len, k_len = scores.shape
    out = torch.empty_like(scores)
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, q_len]):
        for tile_k in hl.tile(k_len):
            x = scores[tile_b, tile_h, tile_q, tile_k].to(torch.float32) + bias[
                0, tile_h, tile_q, tile_k
            ].to(torch.float32)
            out[tile_b, tile_h, tile_q, tile_k] = torch.exp(x).to(out.dtype)
    return out


def row_norm(x: torch.Tensor) -> torch.Tensor:
    """Two device loops over each row: its mean square, then the scaled row.
    Rows are ``x``'s outer dimension, so a row lane's elements are not
    adjacent to the next lane's: the jam interleaves the rows and batches
    their reduces, and loads nothing as a vector across them."""
    rows, n = x.shape
    out = torch.empty_like(x)
    for tile_r in hl.tile(rows):
        total = hl.zeros([tile_r], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_r, tile_n].to(torch.float32)
            total = total + torch.sum(v * v, dim=-1)
        scale = torch.rsqrt(total / n + 1e-6)
        for tile_n in hl.tile(n):
            v = x[tile_r, tile_n].to(torch.float32)
            out[tile_r, tile_n] = (v * scale[:, None]).to(out.dtype)
    return out


def kept_row_norm(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """``row_norm`` of the elements a boolean mask keeps: the mask's loads
    compare each loaded byte with zero, which compares no index."""
    rows, n = x.shape
    out = torch.empty_like(x)
    for tile_r in hl.tile(rows):
        total = hl.zeros([tile_r], dtype=torch.float32)
        for tile_n in hl.tile(n):
            v = x[tile_r, tile_n].to(torch.float32) * keep[tile_r, tile_n].to(
                torch.float32
            )
            total = total + torch.sum(v * v, dim=-1)
        scale = torch.rsqrt(total / n + 1e-6)
        for tile_n in hl.tile(n):
            v = x[tile_r, tile_n].to(torch.float32) * keep[tile_r, tile_n].to(
                torch.float32
            )
            out[tile_r, tile_n] = (v * scale[:, None]).to(out.dtype)
    return out


def centered_rows(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Each row minus its mean, over full slices: a looped reduction per row
    under ``CENTERED_ROWS_CONFIG``, and no device loop, so the one-axis row
    tile lays out flattened and addresses its tensors by a copy of the lane
    index."""
    rows, n = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        mean = torch.sum(v, dim=-1, keepdim=True) / n
        out[tile_r, :] = (v - mean).to(out.dtype)
    return out


def centered_rows_transposed(
    x: torch.Tensor, out_t: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``centered_rows`` stored twice, as is and transposed
    (``out_t[n, rows]``): the rows of one column are adjacent in ``out_t``,
    so the transposed store addresses the row tile on its stride-1
    dimension."""
    rows, n = x.shape
    for tile_r in hl.tile(rows):
        v = x[tile_r, :].to(torch.float32)
        centered = v - torch.sum(v, dim=-1, keepdim=True) / n
        out_t[:, tile_r] = centered.permute(1, 0).to(out_t.dtype)
        out[tile_r, :] = centered.to(out.dtype)
    return out


CENTERED_ROWS_CONFIG = {
    # Eight rows as one thread's lanes around a looped reduction of 256
    # columns a chunk on 64 threads, the second sweep reloading the row.
    "block_sizes": [8],
    "num_threads": [1, 64],
    "reduction_loops": [256],
    "cute_vector_widths": [1, 1],
    "cute_lane_layouts": ["blocked", "blocked"],
    "cute_reduction_reloads": ["gmem"],
}


ROW_NORM_CONFIG = {
    # Four rows as one thread's lanes, each loop's 512 columns on 64 threads.
    "block_sizes": [4, 512, 512],
    "num_threads": [1, 64, 64],
    "cute_vector_widths": [1, 8, 8],
    "cute_lane_layouts": ["blocked"] * 3,
}


def scale_rows_in_place(x: torch.Tensor) -> torch.Tensor:
    """Each row read back from the tensor it updates: every access names the
    row's head, so each head lane updates its own row."""
    batch, heads, q_len, k_len = x.shape
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, q_len]):
        for tile_k in hl.tile(k_len):
            x[tile_b, tile_h, tile_q, tile_k] = x[tile_b, tile_h, tile_q, tile_k] * 2
    return x


def rows_into_two(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
    """Each row of ``x`` stored twice, scaled, into ``a`` and into ``b``,
    every store naming the row's head."""
    batch, heads, q_len, k_len = x.shape
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, q_len]):
        for tile_k in hl.tile(k_len):
            v = x[tile_b, tile_h, tile_q, tile_k]
            a[tile_b, tile_h, tile_q, tile_k] = v * 2
            b[tile_b, tile_h, tile_q, tile_k] = v * 3


def invariant_rows_over_heads(x: torch.Tensor, out: torch.Tensor) -> None:
    """``x[b, q, :]``, doubled, stored to every head's row of
    ``out[b, :, q, :]``: the stored values do not vary with the head."""
    batch, heads, q_len, k_len = out.shape
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, q_len]):
        for tile_k in hl.tile(k_len):
            out[tile_b, tile_h, tile_q, tile_k] = (x[tile_b, tile_q, tile_k] * 2)[
                :, None, :, :
            ]


def heads_innermost_bias(
    batch: int, heads: int, q_len: int, k_len: int, device: torch.device | str
) -> torch.Tensor:
    """A ``[batch, heads, q, k]`` view of a ``[batch, q, k, heads]`` tensor."""
    return torch.randn(
        batch, q_len, k_len, heads, device=device, dtype=torch.bfloat16
    ).permute(0, 3, 1, 2)


SCALAR_ROWS_CONFIG = {
    # Four rows as one thread's lanes, each loop's 512 columns on 512 threads:
    # every load is one element, so both loops load ``x`` in the same form.
    "block_sizes": [4, 512, 512],
    "num_threads": [1, 512, 512],
    "cute_vector_widths": [1, 1, 1],
    "cute_lane_layouts": ["blocked"] * 3,
}


def doubled_rows_plus_one(x: torch.Tensor) -> torch.Tensor:
    """Each row doubled in place, then read back: the second loop reads what
    the first stored, not what the first loaded (``SCALAR_ROWS_CONFIG``)."""
    rows, n = x.shape
    out = torch.empty_like(x)
    for tile_r in hl.tile(rows):
        for tile_n in hl.tile(n):
            x[tile_r, tile_n] = x[tile_r, tile_n] * 2
        for tile_n in hl.tile(n):
            out[tile_r, tile_n] = x[tile_r, tile_n] + 1
    return out


def head_bias_softmax_bwd(
    grad: torch.Tensor,
    scores: torch.Tensor,
    bias: torch.Tensor,
    row_max: torch.Tensor,
    row_sum: torch.Tensor,
) -> torch.Tensor:
    """T5's softmax backward over each (batch, head) row: the probabilities
    from the scores and the head's bias row, stored to a workspace that the
    row's second sweep reads back.  ``bias`` is ``[heads, q, k]`` laid out
    heads-innermost (``head_bias``), and a tile's rows ``bh`` are heads
    ``bh % heads`` of one batch, so the heads of one key are adjacent."""
    bh, q_len, k_len = scores.shape
    heads = bias.size(0)
    probs_ws = torch.empty(
        [bh, q_len, k_len], dtype=torch.float32, device=scores.device
    )
    out = torch.empty_like(scores)
    for tile_bh, tile_q in hl.tile([bh, q_len]):
        head = tile_bh.index % heads
        logits = scores[tile_bh, tile_q, :].to(torch.float32) + bias[head, tile_q, :]
        probs = (
            torch.exp(logits - row_max[tile_bh, tile_q][:, :, None])
            / row_sum[tile_bh, tile_q][:, :, None]
        )
        probs_ws[tile_bh, tile_q, :] = probs
        g = grad[tile_bh, tile_q, :].to(torch.float32)
        total = torch.sum(g * probs, dim=-1, keepdim=True)
        out[tile_bh, tile_q, :] = (probs_ws[tile_bh, tile_q, :] * (g - total)).to(
            out.dtype
        )
    return out


HEAD_ROWS_CONFIG = {
    "block_sizes": [4, 1],
    "num_threads": [1, 0, 128],
    "reduction_loops": [512],
    "cute_vector_widths": [1, 1, 1],
    "cute_reduction_reloads": ["gmem"],
}
"""For ``head_bias_softmax_bwd``: four heads as a thread's lane loop around a
512-key looped reduction on 128 threads, the second sweep reloading the
gradient from memory."""


def head_bias(
    heads: int, q_len: int, k_len: int, device: torch.device | str
) -> torch.Tensor:
    """A ``[heads, q, k]`` view of a ``[q, k, heads]`` fp32 tensor."""
    return torch.randn(q_len, k_len, heads, device=device).permute(2, 0, 1)


def hinted_head_rows(scores: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Each (batch * head) row of ``scores`` plus its head's ``bias`` row
    (``head_bias``), loaded with a cache hint, minus the row maximum."""
    bh, q_len, k_len = scores.shape
    heads = bias.size(0)
    out = torch.empty_like(scores)
    for tile_bh, tile_q in hl.tile([bh, q_len]):
        head = tile_bh.index % heads
        row = hl.load(bias, [head, tile_q, slice(None)], eviction_policy="evict_last")
        logits = scores[tile_bh, tile_q, :].to(torch.float32) + row
        out[tile_bh, tile_q, :] = (
            logits - torch.amax(logits, dim=-1, keepdim=True)
        ).to(out.dtype)
    return out


def gathered_bias_softmax(
    scores: torch.Tensor, index: torch.Tensor, table: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Swin's window softmax over the keys of each ``(batch, head, query)``
    row: the scores plus a bias gathered through a loaded position index,
    ``table[index[q, k], h]`` (the same for every batch), plus the mask row
    of the batch's window, ``mask[b % windows, q, :]`` (the same for every
    head)."""
    batch, heads, q_len, _ = scores.shape
    windows = mask.size(0)
    out = torch.empty_like(scores)
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, q_len]):
        position = index[tile_q, :]
        bias = table[position[None, :, :], tile_h.index[:, None, None]]
        x = (
            scores[tile_b, tile_h, tile_q, :].to(torch.float32)
            + bias.to(torch.float32)[None, :, :, :]
        )
        x = x + mask[tile_b.index % windows, tile_q, :].to(torch.float32)[:, None, :, :]
        row_max = torch.amax(x, dim=-1, keepdim=True)
        unnormalized = torch.exp(x - row_max)
        row_sum = torch.sum(unnormalized, dim=-1, keepdim=True)
        out[tile_b, tile_h, tile_q, :] = (unnormalized / row_sum).to(out.dtype)
    return out


def gained_bias_softmax_into(
    scores: torch.Tensor,
    index: torch.Tensor,
    table: torch.Tensor,
    mask: torch.Tensor,
    gain: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``gathered_bias_softmax`` into a caller's tensor, the logits scaled by
    ``gain[h, q]``, which is loaded ahead of the keys' sweeps: a tensor the
    batch lanes' device loops do not name."""
    batch, heads, q_len, _ = scores.shape
    windows = mask.size(0)
    for tile_b, tile_h, tile_q in hl.tile([batch, heads, q_len]):
        scale = gain[tile_h, tile_q]
        position = index[tile_q, :]
        bias = table[position[None, :, :], tile_h.index[:, None, None]]
        x = (
            scores[tile_b, tile_h, tile_q, :].to(torch.float32)
            + bias.to(torch.float32)[None, :, :, :]
        )
        x = x + mask[tile_b.index % windows, tile_q, :].to(torch.float32)[:, None, :, :]
        x = x * scale.to(torch.float32)[None, :, :, None]
        row_max = torch.amax(x, dim=-1, keepdim=True)
        unnormalized = torch.exp(x - row_max)
        row_sum = torch.sum(unnormalized, dim=-1, keepdim=True)
        out[tile_b, tile_h, tile_q, :] = (unnormalized / row_sum).to(out.dtype)
    return out


SHARED_LOADS_CONFIG = {
    "block_sizes": [8, 1, 1],
    "num_threads": [2, 1, 1, 16],
    "reduction_loops": [16],
    "cute_reduction_reloads": ["register"],
}
"""For ``gathered_bias_softmax``: four batches as a thread's lane loop around
a row on 16 threads, its sweeps' values in registers."""


def bucket_grad_scatter(
    grads: torch.Tensor, buckets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """T5's relative-position-bias gradient, ``out[buckets[q, k], h] +=
    grads[:, h, q, k].sum(0)``: under ``cute_privatize_atomics`` the adds go
    to a shared-memory copy of the small ``out``."""
    _, heads, q_len, k_len = grads.shape
    for tile_h, tile_q, tile_k in hl.tile([heads, q_len, k_len]):
        total = torch.sum(grads[:, tile_h, tile_q, tile_k].to(torch.float32), dim=0)
        head = tile_h.index.unsqueeze(1).unsqueeze(2)
        hl.atomic_add(out, [buckets[tile_q, tile_k].unsqueeze(0), head], total)
    return out


def bucket_grad_scatter_twice(
    grads: torch.Tensor, buckets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``bucket_grad_scatter`` adding each total twice, into its bucket and
    into the next one."""
    _, heads, q_len, k_len = grads.shape
    num_buckets = out.size(0)
    for tile_h, tile_q, tile_k in hl.tile([heads, q_len, k_len]):
        total = torch.sum(grads[:, tile_h, tile_q, tile_k].to(torch.float32), dim=0)
        head = tile_h.index.unsqueeze(1).unsqueeze(2)
        bucket = buckets[tile_q, tile_k].unsqueeze(0)
        hl.atomic_add(out, [bucket, head], total)
        hl.atomic_add(out, [(bucket + 1) % num_buckets, head], total)
    return out


SCATTER_CONFIG = {
    # One query row of one head per CTA: its 256 keys as 32 threads of eight
    # consecutive keys, a lane loop around the batch sum's loop.
    "block_sizes": [1, 1, 256],
    "num_threads": [1, 1, 32, 1],
    "reduction_loops": [8],
    "cute_vector_widths": [1, 1, 8, 1],
    "cute_privatize_atomics": True,
}
"""For ``bucket_grad_scatter`` over a batch of 16: two trips of the batch loop."""


def row_dot(x: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    """The dot of each row of x with xt's row, over a one-axis tile: its lanes
    index through a copy of the lane index (indices_0 = offsets_0), which the
    jam reads as the lane index itself."""
    m = x.size(0)
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = torch.sum(
            x[tile_m, :].to(torch.float32) * xt[tile_m, :].to(torch.float32), dim=-1
        )
    return out


def scaled_copy_and_sum(
    x: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    """``out[y, r, c] = x[y, r, c] * 0.5`` and ``total[y, c] = sum_r x * 0.5``
    with ``x`` contiguous along r and ``out`` along c (better-benchmark's
    471fe712: a transposed scaled copy beside a sum over r).  Under
    ``TRANSPOSED_SUM_CONFIG`` each thread runs eight blocked columns as a
    lane loop around the r loop; jammed, the lanes' stores of one r address
    eight consecutive elements of ``out``'s stride-1 dimension."""
    batch, n_r, n_c = x.shape
    for tile_y, tile_c in hl.tile([batch, n_c]):
        acc = hl.zeros([tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(n_r):
            v = x[tile_y, tile_r, tile_c].to(torch.float32) * 0.5
            out[tile_y, tile_r, tile_c] = v.to(out.dtype)
            acc = acc + torch.sum(v, -2)
        total[tile_y, tile_c] = acc


TRANSPOSED_SUM_CONFIG = {
    # 32 columns on 4 threads of 8 blocked lanes each, r on 8 threads of 16.
    "block_sizes": [1, 32, 128],
    "num_threads": [1, 4, 8],
    "cute_vector_widths": [1, 1, 16],
    "cute_lane_layouts": ["blocked"] * 3,
    "cute_cluster_n": 1,
    "cute_pdl": False,
}


def transposed_sum_inputs(
    batch: int,
    n_c: int,
    dtype: torch.dtype = torch.bfloat16,
    *,
    device: str | torch.device | None = None,
    out_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``scaled_copy_and_sum``'s arguments: x ``[batch, 128, n_c]`` stored
    r-innermost, ``out`` contiguous along c (its storage shifted by
    ``out_offset`` elements, a misaligned view when not a multiple of the
    packet) and an fp32 ``total``, on ``device`` (torch's default when
    None)."""
    x = torch.randn(batch, n_c, 128, device=device, dtype=torch.float32).to(dtype)
    x = x.transpose(1, 2)
    storage = torch.empty(batch * 128 * n_c + out_offset, device=device, dtype=dtype)
    out = storage[out_offset:].view(batch, 128, n_c)
    total = torch.empty(batch, n_c, device=device, dtype=torch.float32)
    return x, out, total
