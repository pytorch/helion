"""The seed of ``CuteMaskedElementColumnsHeuristic``: one element per thread
where the loads along the stride-1 axis are masked short of a packet, a
column of the outermost axis per thread with its loads issued first, behind
the kernel's other seeds and named as the compiler's pick; no seed for the
other pointwise kernels, and none where it would be the kernel's only seed
that unrolls lanes, so the search space is the one without it."""

from __future__ import annotations

import functools
import inspect
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics import (
    cute_masked_element_columns as element_columns,
)
from helion._compiler.cute.autotune.heuristics.cute_masked_element_columns import (
    CuteMaskedElementColumnsHeuristic,
)
from helion._compiler.cute.autotune.search_surface import pointwise_guarded_lane_sites
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

cutlass = pytest.importorskip("cutlass")

NAME = CuteMaskedElementColumnsHeuristic.name


@pytest.fixture(autouse=True)
def cpu_only() -> Iterator[None]:
    with cpu_render_target():
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _padded_window(
    scores: torch.Tensor,
    bias: torch.Tensor,
    pad_q: hl.constexpr,
    pad_k: hl.constexpr,
) -> torch.Tensor:
    """``scores + bias`` over a ``[Q, K]`` window, zero-padded to
    ``[Q + pad_q, K + pad_k]``: every load masked to the window, the bias
    one ``[Q, K]`` tensor for every batch element and head."""
    batch, heads, q_len, k_len = scores.shape
    out_q = q_len + pad_q
    out_k = k_len + pad_k
    out = torch.empty(
        [batch, heads, out_q, out_k], dtype=scores.dtype, device=scores.device
    )
    for tile_b, tile_h, tile_q, tile_k in hl.tile([batch, heads, out_q, out_k]):
        in_rows = tile_q.index < q_len
        inside = in_rows[:, None] & (tile_k.index < k_len)[None, :]
        score = hl.load(
            scores,
            [tile_b, tile_h, tile_q, tile_k],
            extra_mask=inside[None, None, :, :],
        ).to(torch.float32)
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside).to(torch.float32)
        out[tile_b, tile_h, tile_q, tile_k] = torch.where(
            inside[None, None, :, :], score + offset[None, None, :, :], 0.0
        ).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _padded_rows(x: torch.Tensor, pad_k: hl.constexpr) -> torch.Tensor:
    """Rows zero-padded along their stride-1 dim: two tiles."""
    rows, k_len = x.shape
    out = torch.empty([rows, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_r, tile_k in hl.tile([rows, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_r, tile_k], extra_mask=inside[None, :])
        out[tile_r, tile_k] = torch.where(inside[None, :], value, 0.0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _padded_batch(
    x: torch.Tensor, bias: torch.Tensor, pad_b: hl.constexpr, pad_k: hl.constexpr
) -> torch.Tensor:
    """``x + bias`` zero-padded along the outermost dim as well as the
    stride-1 one, the bias one ``[Q, K]`` tensor for every batch element:
    three tiles."""
    batch, q_len, k_len = x.shape
    out = torch.empty(
        [batch + pad_b, q_len, k_len + pad_k], dtype=x.dtype, device=x.device
    )
    for tile_b, tile_q, tile_k in hl.tile([batch + pad_b, q_len, k_len + pad_k]):
        in_k = tile_k.index < k_len
        inside = (tile_b.index < batch)[:, None, None] & in_k[None, None, :]
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside)
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=in_k[None, :])
        out[tile_b, tile_q, tile_k] = torch.where(
            inside, value + offset[None, :, :], 0.0
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _padded_plane(
    x: torch.Tensor, bias: torch.Tensor, pad_k: hl.constexpr
) -> torch.Tensor:
    """``x + bias`` zero-padded along the stride-1 dim, the bias one
    ``[Q, K]`` tensor for every batch element: three tiles, and no mask
    along the batch."""
    batch, q_len, k_len = x.shape
    out = torch.empty([batch, q_len, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside[None, :])
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :], value + offset[None, :, :], 0.0
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _padded_plane_into(
    x: torch.Tensor, bias: torch.Tensor, out: torch.Tensor, pad_k: hl.constexpr
) -> torch.Tensor:
    """``_padded_plane`` stored into an argument."""
    batch, q_len, k_len = x.shape
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside[None, :])
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :], value + offset[None, :, :], 0.0
        )
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _dynamic_plane(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """``_padded_plane`` over an output of ``[512, 24, 64]``, a size its
    source gives, in a kernel of dynamic shapes: the tiles have the extents
    the source names, and ``x`` and ``bias`` the lengths of the call."""
    k_len = x.size(2)
    out = torch.empty([512, 24, 64], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([512, 24, 64]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside[None, :])
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :], value + offset[None, :, :], 0.0
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _counted_plane(
    x: torch.Tensor, bias: torch.Tensor, count: torch.Tensor, pad_k: hl.constexpr
) -> torch.Tensor:
    """``_padded_plane`` over the first ``count`` batch elements, ``count``
    a scalar tensor: the batch tile's bound is a value of the call."""
    batch, q_len, k_len = x.shape
    out = torch.empty([batch, q_len, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([count, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside[None, :])
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :], value + offset[None, :, :], 0.0
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plane_and_shift(
    x: torch.Tensor, bias: torch.Tensor, shift: torch.Tensor, pad_k: hl.constexpr
) -> torch.Tensor:
    """``_padded_plane`` plus one of ``shift``'s ``[W, Q, K]`` windows for
    each batch element, read at ``tile_b.index % W`` under the mask of K: a
    tensor shorter than the batch whose loads no mask along it guards.  The
    padding is selected by a compare of ``tile_k.index[None, None, :]``: a
    new axis ahead of the subscript of a tile's index, which is no tensor
    of the kernel."""
    batch, q_len, k_len = x.shape
    windows = shift.size(0)
    out = torch.empty([batch, q_len, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside[None, :])
        window = hl.load(
            shift,
            [tile_b.index % windows, tile_q, tile_k],
            extra_mask=inside[None, None, :],
        )
        out[tile_b, tile_q, tile_k] = torch.where(
            tile_k.index[None, None, :] < k_len,
            value + offset[None, :, :] + window,
            0.0,
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plane_and_table(
    x: torch.Tensor, bias: torch.Tensor, table: torch.Tensor, pad_k: hl.constexpr
) -> torch.Tensor:
    """``_padded_plane`` plus, for the first half of the batch, the element
    of ``table`` at twice the batch index: a load at a computed coordinate
    of the batch under a mask along it."""
    batch, q_len, k_len = x.shape
    out = torch.empty([batch, q_len, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside[None, :])
        tap = hl.load(table, [tile_b.index * 2], extra_mask=tile_b.index < batch // 2)
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :],
            value + offset[None, :, :] + tap[:, None, None],
            0.0,
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plane_and_pairs(
    x: torch.Tensor, bias: torch.Tensor, table: torch.Tensor, pad_k: hl.constexpr
) -> torch.Tensor:
    """``_padded_plane`` plus the first of each batch element's pair of
    ``table``, the pairs loaded two for each element of the batch tile
    under a mask of their own: a mask of twice the batch tile's size."""
    batch, q_len, k_len = x.shape
    out = torch.empty([batch, q_len, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside[None, :])
        pairs = 2 * tile_b.begin + hl.arange(2 * tile_b.block_size)
        taps = hl.load(table, [pairs], extra_mask=pairs < table.size(0))
        tap = taps.reshape(tile_b.block_size, 2).select(1, 0)
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :],
            value + offset[None, :, :] + tap[:, None, None],
            0.0,
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shared_plane(
    x: torch.Tensor, shared: torch.Tensor, pad_k: hl.constexpr
) -> torch.Tensor:
    """``x + shared`` zero-padded along the stride-1 dim, ``shared`` a
    ``[1, Q, K]`` tensor read through the batch tile: its one row is every
    batch element's, under no mask along the batch."""
    batch, q_len, k_len = x.shape
    out = torch.empty([batch, q_len, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(
            shared, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :]
        )
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :], value + offset, 0.0
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _weighted_plane(
    x: torch.Tensor, bias: torch.Tensor, weights: torch.Tensor, pad_k: hl.constexpr
) -> torch.Tensor:
    """``_padded_plane`` scaled by ``weights``, one per element of the
    padded stride-1 dim, read as ``weights[None, tile_k]``: a load along
    the whole tile, under no mask, behind a new axis."""
    batch, q_len, k_len = x.shape
    out = torch.empty([batch, q_len, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside[None, :])
        weight = weights[None, tile_k]
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :],
            (value + offset[None, :, :]) * weight[None, :, :],
            0.0,
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stacked_plane(
    x: torch.Tensor,
    bias: torch.Tensor,
    weights: torch.Tensor,
    pointers: torch.Tensor,
    pad_k: hl.constexpr,
) -> torch.Tensor:
    """``_weighted_plane`` with the weights read through a stack of one
    tensor like ``weights``: a load along the whole tile, under no mask,
    of a stack tensor."""
    batch, q_len, k_len = x.shape
    out = torch.empty([batch, q_len, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside[None, :])
        weight = hl.stacktensor_like(weights, pointers[:])[tile_k]
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :],
            (value + offset[None, :, :]) * weight[None, :, :],
            0.0,
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plane_and_copy(
    x: torch.Tensor, bias: torch.Tensor, copy: torch.Tensor, pad_k: hl.constexpr
) -> torch.Tensor:
    """``_padded_plane`` stored a second time, as ``copy[None, tile_b,
    tile_q, tile_k]``: a store behind a new axis."""
    batch, q_len, k_len = x.shape
    out = torch.empty([batch, q_len, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        value = hl.load(x, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :])
        offset = hl.load(bias, [tile_q, tile_k], extra_mask=inside[None, :])
        padded = torch.where(inside[None, None, :], value + offset[None, :, :], 0.0)
        out[tile_b, tile_q, tile_k] = padded
        copy[None, tile_b, tile_q, tile_k] = padded[None, :, :, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _strided_window(x: torch.Tensor) -> torch.Tensor:
    """Every other element of every other row: the loads gather along the
    output's stride-1 dim."""
    planes, height, width = x.shape
    out = torch.empty([planes, height // 2, width // 2], dtype=x.dtype, device=x.device)
    for tile_p, tile_h, tile_w in hl.tile([planes, height // 2, width // 2]):
        row = (tile_h.index * 2)[:, None]
        col = (tile_w.index * 2)[None, :]
        out[tile_p, tile_h, tile_w] = x[tile_p, row, col]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _padded_window_and_gather(
    scores: torch.Tensor, table: torch.Tensor, pad_k: hl.constexpr
) -> torch.Tensor:
    """A window zero-padded along K beside a load of every other element
    of a table along K: a masked load of the tile and a gather."""
    batch, q_len, k_len = scores.shape
    out = torch.empty(
        [batch, q_len, k_len + pad_k], dtype=scores.dtype, device=scores.device
    )
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        score = hl.load(
            scores, [tile_b, tile_q, tile_k], extra_mask=inside[None, None, :]
        )
        tap = hl.load(table, [tile_k.index * 2], extra_mask=inside)
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :], score + tap[None, None, :], 0.0
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_rows(x: torch.Tensor, k_len: hl.constexpr) -> torch.Tensor:
    """Every row's value along a new stride-1 dim: no load indexes it."""
    batch, q_len = x.shape
    out = torch.empty([batch, q_len, k_len], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len]):
        out[tile_b, tile_q, tile_k] = x[tile_b, tile_q][:, :, None] + (
            tile_k.index * 0
        )[None, None, :].to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _padded_column_sum(x: torch.Tensor, pad_k: hl.constexpr) -> torch.Tensor:
    """The sums along the first dim of a window zero-padded along K: the
    loads of the padded window, in a kernel that reduces."""
    _, batch, q_len, k_len = x.shape
    out = torch.empty([batch, q_len, k_len + pad_k], dtype=x.dtype, device=x.device)
    for tile_b, tile_q, tile_k in hl.tile([batch, q_len, k_len + pad_k]):
        inside = tile_k.index < k_len
        slab = hl.load(
            x, [slice(None), tile_b, tile_q, tile_k], extra_mask=inside[None, None, :]
        )
        out[tile_b, tile_q, tile_k] = torch.where(
            inside[None, None, :], torch.sum(slab, dim=0), 0.0
        )
    return out


@functools.cache
def _bound(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    pads: tuple[int, ...],
    dtype: torch.dtype = torch.bfloat16,
    transposed_bias: bool = False,
) -> BoundKernel:
    """``kernel`` bound on CPU, once per module, to an input of ``shape``
    padded by ``pads``, with the ``[Q, K]`` bias of the kernels that take
    one (contiguous, or the transpose of a ``[K, Q]`` tensor) and the
    operand a kernel takes after it."""
    batch, q_len, k_len = shape[0], *shape[-2:]
    args: list[object] = [torch.empty(shape, dtype=dtype)]
    if "bias" in inspect.signature(kernel.fn).parameters:
        args.append(
            torch.empty((k_len, q_len), dtype=dtype).T
            if transposed_bias
            else torch.empty((q_len, k_len), dtype=dtype)
        )
    if kernel is _padded_window_and_gather:
        args.append(torch.empty(2 * k_len, dtype=dtype))
    elif kernel is _counted_plane:
        args.append(torch.tensor(batch))
    elif kernel is _plane_and_shift:
        args.append(torch.empty((4, q_len, k_len), dtype=dtype))
    elif kernel in (_plane_and_table, _plane_and_pairs):
        args.append(torch.empty(batch - 1, dtype=dtype))
    elif kernel is _shared_plane:
        args.append(torch.empty((1, q_len, k_len), dtype=dtype))
    elif kernel in (_weighted_plane, _stacked_plane):
        args.append(torch.empty(k_len + pads[-1], dtype=dtype))
        if kernel is _stacked_plane:
            args.append(torch.zeros(1, dtype=torch.uint64))
    elif kernel is _plane_and_copy:
        args.append(torch.empty((batch, q_len, k_len + pads[-1]), dtype=dtype))
    return cpu_bind(kernel, (*args, *pads))


def _knobs(seeds: list[helion.Config]) -> list[dict[str, object]]:
    return [
        {
            key: seed.config[key]
            for key in ("block_sizes", "num_threads", "loop_orders", "cute_lane_unroll")
        }
        for seed in seeds
    ]


def _layout(bound: BoundKernel) -> list[dict[str, object]]:
    """The heuristic's layout for ``bound``, whether or not it is planted,
    as the knobs its seed sets."""
    with bound.env:
        device_ir = bound.host_function.device_ir
        seeds = CuteMaskedElementColumnsHeuristic.get_seed_configs(bound.env, device_ir)
        assert CuteMaskedElementColumnsHeuristic.is_eligible(
            bound.env, device_ir
        ) is bool(seeds)
    return _knobs(seeds)


def _seeds(bound: BoundKernel) -> list[dict[str, object]]:
    """The seeds the heuristic planted for ``bound``: the tail of the
    kernel's seed list and its lead seeds, each the heuristic's layout and
    behind a seed that unrolls lanes, as the knobs they set."""
    spec = bound.config_spec
    seeds = list(spec.autotuner_lead_seeds)
    assert (NAME in spec.autotuner_heuristics) is bool(seeds)
    if seeds:
        kept = len(spec.compiler_seed_configs) - len(seeds)
        assert spec.compiler_seed_configs[kept:] == seeds
        assert _knobs(seeds) == _layout(bound)
        assert any(
            seed.config.get("cute_lane_unroll", 1) > 1
            for seed in spec.compiler_seed_configs[:kept]
        )
    return _knobs(seeds)


def test_a_window_no_packet_divides_gets_element_columns() -> None:
    """21 of 24 bf16 along K and Q: a warp of 8 by 4 threads, one element
    each, a column of 32 of the 512 batch elements per thread in lane
    blocks of eight, the head a tile of one; the thread axes lead the loop
    order, then the column axis."""
    bound = _bound(_padded_window, (512, 2, 21, 21), (3, 3))
    assert _seeds(bound) == [
        {
            "block_sizes": [32, 1, 4, 8],
            "num_threads": [1, 0, 4, 8],
            "loop_orders": [[3, 2, 0, 1]],
            "cute_lane_unroll": 8,
        }
    ]


# The layout of 61 of 64 bf16 along K in a kernel of three tiles.
_PLANE_COLUMNS = {
    "block_sizes": [32, 1, 32],
    "num_threads": [1, 1, 32],
    "loop_orders": [[2, 0, 1]],
    "cute_lane_unroll": 8,
}


def test_a_run_of_a_whole_warp_leaves_the_next_axis_a_tile_of_one() -> None:
    """61 of 64 bf16 along K in a kernel of three tiles: the warp is one run
    of K, and Q, a tile of one, follows the column axis in the loop order."""
    bound = _bound(_padded_plane, (512, 24, 61), (3,))
    assert _seeds(bound) == [_PLANE_COLUMNS]


def test_a_short_tensor_at_a_computed_batch_coordinate_keeps_the_seed() -> None:
    """Four windows for 512 batch elements, read at the batch index modulo
    four under the mask of K, as the first measured kernel reads its shift
    mask: the tensor is shorter than the column axis and no lane of the
    column needs a mask, so the seed is the one without it.  Nor does the
    new axis ahead of a tile index's subscript, where the padding is
    selected, move a fact of a tensor."""
    bound = _bound(_plane_and_shift, (512, 24, 61), (3,))
    (shift,) = [
        fact
        for fact in bound.config_spec.memory_op_facts
        if fact.tensor_name == "shift"
    ]
    column = bound.config_spec.block_sizes.valid_block_ids()[0]
    assert shift.subscript_block_ids[0] is None
    assert shift.subscript_affine_block_ids[0] == column
    assert shift.subscript_extents[0] == 4
    assert _seeds(bound) == [_PLANE_COLUMNS]


def test_the_layout_is_not_planted_where_no_other_seed_unrolls_lanes() -> None:
    """24 batch elements: the layout holds, with the column the one lane
    block it takes at least.  The pointwise seeds with several rows a thread
    do not fit that batch, so no seed unrolls lanes, and the seed is not
    planted.  The search varies ``cute_lane_unroll`` all the same, as at the
    kernel's other shapes: its loads are under an ``extra_mask``, which
    opens the knob on the kernel's structure
    (``pointwise_guarded_lane_sites``), so the search space is that of the
    shape the seed is planted at."""
    bound = _bound(_padded_window, (24, 2, 21, 21), (3, 3))
    spec = bound.config_spec
    assert _layout(bound) == [
        {
            "block_sizes": [8, 1, 4, 8],
            "num_threads": [1, 0, 4, 8],
            "loop_orders": [[3, 2, 0, 1]],
            "cute_lane_unroll": 8,
        }
    ]
    assert _seeds(bound) == []
    assert spec.compiler_seed_configs
    assert all(
        seed.config.get("cute_lane_unroll", 1) == 1
        for seed in spec.compiler_seed_configs
    )
    unroll = spec._flat_fields()["cute_lane_unroll"]
    assert isinstance(unroll, EnumFragment)
    assert pointwise_guarded_lane_sites(spec)
    assert unroll.search_choices == unroll.choices
    planted = _bound(_padded_window, (512, 2, 21, 21), (3, 3))
    assert _seeds(planted)
    assert spec.structural_fingerprint() == (
        planted.config_spec.structural_fingerprint()
    )


@pytest.mark.parametrize(
    ("window", "dtype", "seeded"),
    [
        # Eight bf16 or four fp32 to a 16-byte packet: 20 elements end on an
        # fp32 packet and inside a bf16 one, 16 on a packet of either.
        (20, torch.bfloat16, True),
        (20, torch.float32, False),
        (21, torch.float32, True),
        (16, torch.bfloat16, False),
    ],
)
def test_the_window_decides_by_the_packet_of_its_dtype(
    window: int, dtype: torch.dtype, seeded: bool
) -> None:
    bound = _bound(_padded_window, (512, 2, window, window), (24 - window,) * 2, dtype)
    assert bool(_seeds(bound)) is seeded
    assert bool(_layout(bound)) is seeded


# One case per condition of the layout (``_plan``), each a kernel or a
# shape that fails that condition alone, but for three: the padded batch
# (``masked_column``) is a tensor shorter than the column axis through the
# column's tile and is masked along the column, the lone gather
# (``gather``) masks no load either, and the weights behind a new axis
# (``new_axis_load``) are a load along the whole tile under no mask as
# well, as their fact says.
@pytest.mark.parametrize(
    ("kernel", "shape", "pads", "transposed_bias"),
    [
        # Nothing is masked: with a negative padding the tiles cover the
        # first 24 of the tensors' 27 elements.
        (_padded_window, (64, 2, 27, 27), (-3, -3), False),
        # 22 along Q: runs of eight along K on two rows are half a warp.
        (_padded_window, (64, 2, 19, 21), (3, 3), False),
        # 60 along K: the warp would read runs of four, half a bf16 packet.
        (_padded_window, (64, 2, 61, 57), (3, 3), False),
        # A column of four elements is no lane block.
        (_padded_window, (4, 2, 21, 21), (3, 3), False),
        # 64 heads beside 512 batch elements: the search tiles the heads no
        # finer than four, and the layout wants a tile of one.
        (_padded_window, (512, 64, 21, 21), (3, 3), False),
        # Dynamic shapes: the tiles have the extents the source names, and
        # the window's length is the size hint of this call.
        (_dynamic_plane, (512, 24, 61), (), False),
        # The batch loop's bound is a tensor's value: no extent to size the
        # column from.
        (_counted_plane, (8192, 24, 61), (3,), False),
        # Two tiles leave no axis for the column.
        (_padded_rows, (64, 21), (3,), False),
        # The column's lanes would load under a mask of their own: a batch
        # padded as K is; a load at twice the batch index under a mask
        # along the batch; and two loads for each batch element under a
        # mask of twice the batch tile's size.  A tensor of one row read
        # through the batch tile is shorter than the column axis too.
        (_padded_batch, (61, 24, 21), (3, 3), False),
        (_plane_and_table, (512, 24, 61), (3,), False),
        (_plane_and_pairs, (512, 24, 61), (3,), False),
        (_shared_plane, (512, 24, 61), (3,), False),
        # A new axis ahead of a subscript, in a load and in a store: an
        # access the layout was not measured with.  A stack tensor's fact
        # names no dim.
        (_weighted_plane, (512, 24, 61), (3,), False),
        (_plane_and_copy, (512, 24, 61), (3,), False),
        (_stacked_plane, (512, 24, 61), (3,), False),
        # A gather along the stride-1 axis: a strided coordinate, alone and
        # beside a masked load of the tile, and the tile at a strided dim of
        # a transposed operand.
        (_strided_window, (64, 48, 48), (), False),
        (_padded_window_and_gather, (64, 4, 21), (3,), False),
        (_padded_window, (64, 2, 21, 21), (3, 3), True),
        # No load along the stride-1 axis.
        (_broadcast_rows, (64, 4), (24,), False),
        # A reduction's loads are not a pointwise kernel's.
        (_padded_column_sum, (16, 64, 4, 21), (3,), False),
    ],
    ids=[
        "unmasked",
        "no_warp",
        "short_run",
        "short_column",
        "floored_tile_of_one",
        "dynamic",
        "tensor_bound",
        "two_tiles",
        "masked_column",
        "column_mask",
        "derived_column_mask",
        "one_row_column",
        "new_axis_load",
        "new_axis_store",
        "stack_tensor",
        "gather",
        "gather_beside_masked",
        "transposed_operand",
        "no_row_load",
        "reduction",
    ],
)
def test_other_pointwise_kernels_get_no_seed(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    pads: tuple[int, ...],
    transposed_bias: bool,
) -> None:
    bound = _bound(kernel, shape, pads, transposed_bias=transposed_bias)
    assert _layout(bound) == []
    assert _seeds(bound) == []


def test_an_output_that_may_share_storage_with_an_input_gets_no_seed() -> None:
    """A thread stores a block of eight lanes of its column ahead of the
    next block's loads, where the program loads its tile before it stores
    it (``KNOWN_GAPS.md``, cute-lane-loop-runs-accesses-lane-by-lane).
    An output argument proven apart from the inputs takes the seed; one
    that is a view of the input's buffer a batch element further, which a
    later block's loads would read, takes none, and is the layout's but
    for that."""
    bias = torch.empty(24, 61, dtype=torch.bfloat16)
    apart = cpu_bind(
        _padded_plane_into,
        (
            torch.empty(512, 24, 61, dtype=torch.bfloat16),
            bias,
            torch.empty(512, 24, 64, dtype=torch.bfloat16),
            3,
        ),
    )
    assert _seeds(apart) == [_PLANE_COLUMNS]
    buffer = torch.empty(513, 24, 64, dtype=torch.bfloat16)
    shared = cpu_bind(_padded_plane_into, (buffer[:-1, :, :61], bias, buffer[1:], 3))
    assert _layout(shared) == []
    assert _seeds(shared) == []
    with patch.object(element_columns, "lanes_may_reorder", return_value=False):
        assert _layout(shared) == [_PLANE_COLUMNS]


def test_the_seed_follows_every_other_seed_and_keeps_the_default() -> None:
    """The kernel's other seeds, in their order, the config it runs with
    untuned and its search space are what they are without the heuristic;
    the search space is also that of a shape of the kernel that gets no
    seed (a window that ends on a packet), as ``autotune_multi`` needs."""
    args = (
        torch.empty((512, 2, 21, 21), dtype=torch.bfloat16),
        torch.empty((21, 21), dtype=torch.bfloat16),
        3,
        3,
    )
    with patch.object(
        CuteMaskedElementColumnsHeuristic, "get_seed_configs", return_value=[]
    ):
        control = cpu_bind(_padded_window, args).config_spec
    spec = _bound(_padded_window, (512, 2, 21, 21), (3, 3)).config_spec
    assert NAME not in control.autotuner_heuristics
    assert control.autotuner_lead_seeds == []
    assert control.compiler_seed_configs
    assert spec.compiler_seed_configs[:-1] == control.compiler_seed_configs
    assert len(spec.autotuner_lead_seeds) == 1
    assert spec.compiler_default_config == control.compiler_default_config
    assert spec.default_config() == control.default_config()
    assert spec.structural_fingerprint() == control.structural_fingerprint()
    unseeded = _bound(_padded_window, (512, 2, 16, 16), (8, 8))
    assert _seeds(unseeded) == []
    assert spec.structural_fingerprint() == (
        unseeded.config_spec.structural_fingerprint()
    )


def test_the_seed_renders_a_warp_of_elements_with_the_column_loads_first() -> None:
    """A CTA of 8 by 4 threads, K on ``thread_idx[0]``; the bias, which does
    not index the batch, loads once per thread ahead of the lane loop, and
    the scores of the eight lanes of a block load before the first of them
    computes, under the thread's one window value."""
    bound = _bound(_padded_window, (512, 2, 21, 21), (3, 3))
    spec = bound.config_spec
    (lead,) = spec.autotuner_lead_seeds
    code = bound.to_code(spec.normalized_config(lead))
    assert "block=(8, 4, 1)" in code
    assert re.search(r"indices_3 = tile_offset_3 \+ .*thread_idx\(\)\[0\]", code), code
    assert re.search(r"indices_2 = tile_offset_2 \+ .*thread_idx\(\)\[1\]", code), code
    kernel = code[code.index("@cute.kernel") : code.index("_launcher(")]
    blocks = kernel.index("for lane_0_blk in range(4):")
    load_phase = kernel.index("for lane_0_u in cutlass.range_constexpr(8):")
    assert blocks < load_phase
    assert len(re.findall(r"_lane_unroll_loads_\d+ = \[\]", kernel)) == 1
    assert len(re.findall(r"scores\.iterator .*\.load\(\) if ", kernel)) == 1
    assert kernel.index("scores.iterator") > load_phase
    assert kernel.index("bias.iterator") < blocks
