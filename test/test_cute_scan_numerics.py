"""GPU numerics for the CuTe ``hl.associative_scan`` lowering.

``test_cute_scan_lowering.py`` pins down (without a GPU) which configs take
the register / warp-shuffle paths and which keep the serial fallback.  This
file runs the same shapes on the GPU and checks every path against torch or a
straightforward Python fold of the combine, in particular the cases the
lowering review flagged: a scan sharing its lane loop with a row reduction, a
reverse scan with a non-commutative combine under both lowerings, reverse scans
over device-loop and vectorised lane loops, and a masked reverse cross-warp
scan.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import code_and_output
from helion._testing import output_only
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing.cluster_split_kernels import row_cumsum
from helion._testing.cluster_split_kernels import row_cumsum_in_place
from helion._testing.cute_reverse_scan_kernels import (
    reverse_row_scan_after_column_bumps,
)
from helion._testing.cute_reverse_scan_kernels import (
    reverse_row_scan_with_column_counts,
)
from helion._testing.cute_reverse_scan_kernels import reverse_scan_then_centering
from helion._testing.cute_reverse_scan_kernels import (
    reverse_scan_then_centering_with_totals,
)
from helion._testing.cute_reverse_scan_kernels import reverse_scan_then_column_sums
from helion._testing.cute_reverse_scan_kernels import reverse_scan_then_row_sums
from helion._testing.cute_reverse_scan_kernels import (
    reverse_scans_in_two_loops_over_one_block,
)
from helion._testing.cute_reverse_scan_kernels import (
    reverse_then_forward_scans_in_two_loops_over_one_block,
)
from helion._testing.cute_reverse_scan_kernels import (
    root_reverse_row_scan_after_column_bumps,
)
from helion._testing.cute_reverse_scan_kernels import (
    root_reverse_row_scan_with_column_counts,
)
from helion._testing.cute_scan_kernels import changed_layout_scan_case
from helion._testing.cute_scan_kernels import pitched_scan
from helion._testing.cute_stored_row_kernels import clear_ahead_of_a_cumsum
from helion._testing.cute_stored_row_kernels import clear_ahead_of_a_sort
from helion._testing.cute_stored_row_kernels import clear_ahead_of_a_top_1
from helion._testing.cute_stored_row_kernels import cumsum_backwards_in_a_loop
from helion._testing.cute_stored_row_kernels import cumsum_beside_a_gathered_row
from helion._testing.cute_stored_row_kernels import cumsum_in_place
from helion._testing.cute_stored_row_kernels import cumsum_into
from helion._testing.cute_stored_row_kernels import cumsum_of_a_sorted_row
from helion._testing.cute_stored_row_kernels import sort_beside_a_sum
from helion._testing.cute_stored_row_kernels import sort_in_a_branch
from helion._testing.cute_stored_row_kernels import sort_in_place
from helion._testing.cute_stored_row_kernels import sort_into_a_view
from helion._testing.cute_stored_row_kernels import sort_into_the_next_columns
from helion._testing.cute_stored_row_kernels import sort_later_rows
from helion._testing.cute_stored_row_kernels import stored_row_results
import helion.language as hl
from helion.runtime.ref_mode import is_ref_mode_enabled

if TYPE_CHECKING:
    from collections.abc import Callable

pytest.importorskip("cutlass")
pytest.importorskip("cutlass.cute")

_SERIAL_RESCAN = "for scan_i in range("


def _segment_combine(
    left_values: torch.Tensor,
    left_indices: torch.Tensor,
    right_values: torch.Tensor,
    right_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Segmented sum: not commutative, the right index always wins."""
    return (
        torch.where(
            left_indices == right_indices, left_values + right_values, right_values
        ),
        right_indices,
    )


@helion.kernel(backend="cute", static_shapes=True)
def _segment_scan(indices: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    num_elements, num_features = x.shape
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile([num_elements, num_features]):
        vals = x[tile_e, tile_f]
        idxs = indices[tile_e].float().unsqueeze(1).expand_as(vals)
        out_vals, _ = hl.associative_scan(_segment_combine, (vals, idxs), dim=0)
        out[tile_e, tile_f] = out_vals
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _segment_scan_reverse(indices: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    num_elements, num_features = x.shape
    out = torch.empty_like(x)
    for tile_e, tile_f in hl.tile([num_elements, num_features]):
        vals = x[tile_e, tile_f]
        idxs = indices[tile_e].float().unsqueeze(1).expand_as(vals)
        out_vals, _ = hl.associative_scan(
            _segment_combine, (vals, idxs), dim=0, reverse=True
        )
        out[tile_e, tile_f] = out_vals
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _scan_then_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        row = x[i, :]
        prefix = hl.cumsum(row, dim=1)
        out[i, :] = prefix / prefix.sum(-1, keepdim=True)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _scan_and_row_total(x: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        row = x[i, :]
        out[i, :] = hl.cumsum(row, dim=1)
        total[i] = row.sum(-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _row_cumsum_reverse_and_total(x: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        row = x[i, :]
        out[i, :] = hl.cumsum(row, dim=1, reverse=True)
        total[i] = row.sum(-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _column_cumsum_reverse(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for channel, row in hl.tile([x.size(1), x.size(0)], block_size=[1, 128]):
        out[row, channel] = hl.cumsum(x[row, channel], dim=0, reverse=True)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _device_loop_row_cumsum_reverse(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m in hl.tile(x.size(0)):
        for tile_n in hl.tile(x.size(1)):
            out[tile_m, tile_n] = hl.cumsum(x[tile_m, tile_n], dim=1, reverse=True)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _flat_cumsum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.cumsum(x[tile], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _flat_cumsum_reverse(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = hl.cumsum(x[tile], dim=0, reverse=True)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _flat_scan(x: torch.Tensor, combine: hl.constexpr) -> torch.Tensor:
    # One scan a kernel, of elements loaded at the tile and stored at it: the
    # form in which a scan of unsigned elements across warps compiles.
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if combine == "maximum":
            out[tile] = hl.associative_scan(torch.maximum, x[tile], dim=0)
        elif combine == "minimum":
            out[tile] = hl.associative_scan(torch.minimum, x[tile], dim=0)
        else:
            out[tile] = hl.associative_scan(torch.add, x[tile], dim=0)
    return out


def _sum_by_keyword(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.sub(left, right, alpha=-1)


def _sum_less_three(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """``alpha`` by position."""
    return torch.ops.aten.sub.Scalar(left + right, 1, 3)


def _first_off_64(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The first element that is no multiple of 64: four times a multiple is 0 in int8."""
    return torch.where(left * 4 == 0, right, left)


def _first_off_three_tenths(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The number is rounded to fp16, like the elements it is compared with."""
    return torch.where(left == 0.3, right, left)


def _first_finite(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.where(left == float("-inf"), right, left)


def _first_positive(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """The sum of two booleans is one of them or 1, whatever scales the second."""
    doubled = torch.add(left > 0, left > 0, alpha=2)
    return torch.where(doubled.int() == 1, left, right)


def _first_outside_int8(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.where(left == left.to(torch.int8), right, left)


def _sum_through_negations(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.neg(torch.neg(left) + torch.neg(right))


def _zero(left: torch.Tensor, right: torch.Tensor) -> int:
    return 0


@helion.kernel(backend="cute", static_shapes=True)
def _flat_scan_of_calls(x: torch.Tensor, combine: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if combine == "a keyword":
            out[tile] = hl.associative_scan(_sum_by_keyword, x[tile], dim=0)
        elif combine == "a position":
            out[tile] = hl.associative_scan(_sum_less_three, x[tile], dim=0)
        elif combine == "a product with a number":
            out[tile] = hl.associative_scan(_first_off_64, x[tile], dim=0)
        elif combine == "a rounded number":
            out[tile] = hl.associative_scan(_first_off_three_tenths, x[tile], dim=0)
        elif combine == "an infinity":
            out[tile] = hl.associative_scan(_first_finite, x[tile], dim=0)
        elif combine == "a scaled boolean":
            out[tile] = hl.associative_scan(_first_positive, x[tile], dim=0)
        else:
            out[tile] = hl.associative_scan(_first_outside_int8, x[tile], dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _scan_of_sorted_rows(x: torch.Tensor, stream: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        values, indices = torch.sort(x[tile, :], dim=-1, descending=True)
        if stream == "values":
            out[tile, :] = hl.associative_scan(torch.maximum, values, dim=1)
        elif stream == "values by a keyword":
            out[tile, :] = hl.associative_scan(_sum_by_keyword, values, dim=1)
        elif stream == "negated values":
            out[tile, :] = hl.associative_scan(_sum_through_negations, values, dim=1)
        elif stream == "a number":
            out[tile, :] = hl.associative_scan(_zero, values, dim=1)
        else:
            totals = hl.associative_scan(torch.add, indices, dim=1)
            out[tile, :] = totals.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _scan_through_int8(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        narrow = x[tile].to(torch.int8).to(torch.int32)
        out[tile] = hl.associative_scan(torch.maximum, narrow, dim=0)
    return out


_reverse_scan_then_row_sums = helion.kernel(
    reverse_scan_then_row_sums, backend="cute", static_shapes=True
)
_reverse_scan_then_column_sums = helion.kernel(
    reverse_scan_then_column_sums, backend="cute", static_shapes=True
)
_reverse_scan_then_centering = helion.kernel(
    reverse_scan_then_centering, backend="cute", static_shapes=True
)
_reverse_scan_then_centering_with_totals = helion.kernel(
    reverse_scan_then_centering_with_totals, backend="cute", static_shapes=True
)
_reverse_scans_in_two_loops_over_one_block = helion.kernel(
    reverse_scans_in_two_loops_over_one_block, backend="cute", static_shapes=True
)
_reverse_then_forward_scans_in_two_loops_over_one_block = helion.kernel(
    reverse_then_forward_scans_in_two_loops_over_one_block,
    backend="cute",
    static_shapes=True,
)
_reverse_row_scan_with_column_counts = helion.kernel(
    reverse_row_scan_with_column_counts, backend="cute", static_shapes=True
)
_root_reverse_row_scan_with_column_counts = helion.kernel(
    root_reverse_row_scan_with_column_counts, backend="cute", static_shapes=True
)
_reverse_row_scan_after_column_bumps = helion.kernel(
    reverse_row_scan_after_column_bumps, backend="cute", static_shapes=True
)
_root_reverse_row_scan_after_column_bumps = helion.kernel(
    root_reverse_row_scan_after_column_bumps, backend="cute", static_shapes=True
)


def _run(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    *,
    static_shapes: bool = True,
    **overrides: Any,
) -> tuple[str, Any]:
    """Run ``kernel`` under its default config with ``overrides`` applied.

    Every run compiles a fresh kernel object.  Compiling several configs of
    the same bound kernel interleaved with other kernels can make the lane
    reduction split's aliasing proof (``proven_disjoint_tensor_pairs``) lose
    the ``x`` / ``total`` disjointness and reject the config; that failure
    predates the scan lowering and is not what these tests measure.
    """
    fresh = helion.kernel(kernel.fn, backend="cute", static_shapes=static_shapes)
    bound = fresh.bind(args)
    config: dict[str, Any] = {**bound.config_spec.default_config().config, **overrides}
    return code_and_output(fresh, args, **config)


def _blockwise_cumsum(
    x: torch.Tensor, dim: int, block: int, *, reverse: bool = False
) -> torch.Tensor:
    """Inclusive cumsum restarted every ``block`` elements along ``dim``.

    ``hl.associative_scan`` scans one tile at a time, so a scan axis split
    into several tiles restarts at every tile boundary.
    """
    chunks = []
    for chunk in torch.split(x, block, dim=dim):
        if reverse:
            chunk = torch.flip(torch.cumsum(torch.flip(chunk, [dim]), dim), [dim])
        else:
            chunk = torch.cumsum(chunk, dim)
        chunks.append(chunk)
    return torch.cat(chunks, dim=dim)


def _flipped_cumsum(x: torch.Tensor, dim: int, block: int) -> torch.Tensor:
    return _blockwise_cumsum(x, dim, block, reverse=True)


def _segmented_reference(
    indices: torch.Tensor, x: torch.Tensor, *, reverse: bool, block: int
) -> torch.Tensor:
    """Fold ``combine(accumulated, current)`` in scan order like the ref impl,
    restarting at every ``block``-row tile like the kernel does."""
    out = torch.empty_like(x)
    for base in range(0, x.size(0), block):
        rows = range(base, min(base + block, x.size(0)))
        accumulated: tuple[torch.Tensor, torch.Tensor] | None = None
        for k in reversed(rows) if reverse else rows:
            current = (x[k], indices[k].float().expand_as(x[k]))
            if accumulated is None:
                accumulated = current
            else:
                accumulated = _segment_combine(*accumulated, *current)
            out[k] = accumulated[0]
    return out


def _segment_data(
    num_elements: int = 100, num_features: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    steps = torch.randint(0, 2, (num_elements,), generator=generator)
    # Rows 0..3 spell out the review's example: segments [0, 0], [1], [2, ...]
    # with values 1, 2, 3 in column 0, whose reverse segmented sum is
    # [3, 2, 3] (the ascending fold used to give [3, 3, 3]).
    steps[:4] = torch.tensor([0, 0, 1, 1])
    indices = steps.cumsum(0)
    values = torch.randint(-4, 5, (num_elements, num_features), generator=generator)
    values = values.float()
    values[:3, 0] = torch.tensor([1.0, 2.0, 3.0])
    return indices.to(DEVICE), values.to(DEVICE)


_SEGMENT_CONFIGS: dict[str, dict[str, Any]] = {
    # Blocked 4 x 8 rows per thread has no parallel lowering.
    "serial_fallback": {
        "block_sizes": [32, 128],
        "num_threads": [4, 32],
        "cute_lane_layouts": ["blocked", "blocked"],
    },
    # One thread walks the rows; 32 threads x 4-wide vectors cover the columns.
    "lane_loop": {
        "block_sizes": [32, 128],
        "num_threads": [1, 32],
        "cute_vector_widths": [1, 4],
    },
    # 32 threads own the 32 rows: one Kogge-Stone warp scan.
    "warp_scan": {"block_sizes": [32, 128], "num_threads": [32, 4]},
    # 4 threads x 8 strided chunks, carrying each chunk's total.
    "strided_chunks": {
        "block_sizes": [32, 128],
        "num_threads": [4, 32],
        "cute_lane_layouts": ["strided", "blocked"],
    },
}


@skipIfNotCUDA()
@pytest.mark.parametrize("name", sorted(_SEGMENT_CONFIGS))
@pytest.mark.parametrize(
    ("kernel", "reverse"), [(_segment_scan, False), (_segment_scan_reverse, True)]
)
def test_segmented_scan_matches_reference_under_every_lowering(
    kernel: helion.Kernel, reverse: bool, name: str
) -> None:
    indices, values = _segment_data()
    code, out = _run(kernel, (indices, values), **_SEGMENT_CONFIGS[name])
    if name == "serial_fallback":
        assert _SERIAL_RESCAN in code
    else:
        assert _SERIAL_RESCAN not in code
    expected = _segmented_reference(indices, values, reverse=reverse, block=32)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    if reverse:
        assert out[:3, 0].tolist() == [3.0, 2.0, 3.0]


@skipIfNotCUDA()
@pytest.mark.parametrize("threads", [0, 128])
def test_scan_sharing_a_lane_loop_with_a_row_reduction(threads: int) -> None:
    # (By default the threads hold the row in packets: ``test_cute_packet_scans.py``.)
    overrides: dict[str, Any] = {
        "block_sizes": [32],
        "num_threads": [0, threads],
        "cute_vector_widths": [1, 1],
        "cute_lane_unroll": 1,
    }
    x = torch.rand(64, 128, device=DEVICE) + 0.5
    prefix = torch.cumsum(x, 1)
    code, out = _run(_scan_then_sum, (x,), **overrides)
    assert _SERIAL_RESCAN in code
    torch.testing.assert_close(
        out, prefix / prefix.sum(1, keepdim=True), rtol=1e-4, atol=1e-5
    )
    total = torch.empty(64, device=DEVICE)
    code, out = _run(_scan_and_row_total, (x, total), **overrides)
    assert _SERIAL_RESCAN in code
    torch.testing.assert_close(out, prefix, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(total, x.sum(1), rtol=1e-4, atol=1e-4)
    total = torch.empty(64, device=DEVICE)
    code, out = _run(_row_cumsum_reverse_and_total, (x, total), **overrides)
    assert _SERIAL_RESCAN in code
    torch.testing.assert_close(out, _flipped_cumsum(x, 1, 128), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(total, x.sum(1), rtol=1e-4, atol=1e-4)


@helion.kernel(backend="cute", static_shapes=True)
def _row_cumsum_reverse_counted(x: torch.Tensor, hits: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.tile(x.size(0)):
        out[i, :] = hl.cumsum(x[i, :], dim=1, reverse=True)
        hl.atomic_add(hits, [i], 1.0)
    return out


@skipIfNotCUDA()
@pytest.mark.parametrize("columns", [250, 1000])
def test_atomic_beside_a_reverse_scan_counts_each_row_once(columns: int) -> None:
    # The default config walks 8 (or 32) elements of the row per thread, from
    # the last one down; the count is once per row, not once per element.
    x = torch.randn(8, columns, device=DEVICE)
    hits = torch.zeros(8, device=DEVICE)
    code, out = _run(_row_cumsum_reverse_counted, (x, hits))
    assert re.search(r"for synthetic_lane_\d+ in range\(\d+, -1, -1\):", code)
    torch.testing.assert_close(hits, torch.ones_like(hits), rtol=0, atol=0)
    torch.testing.assert_close(
        out, _flipped_cumsum(x, 1, columns), rtol=1e-4, atol=1e-3
    )


@skipIfNotCUDA()
@pytest.mark.parametrize("second_reverse", [True, False])
def test_scans_in_two_loops_over_one_block_match_the_reference(
    second_reverse: bool,
) -> None:
    # One thread walks the eight columns in each of two loops over one
    # registered block size; each loop's scan runs its own lane loop its way.
    x = torch.randn(4, 8, device=DEVICE)
    y = torch.randn(4, 8, device=DEVICE)
    _code, (first, second) = _run(
        _reverse_scans_in_two_loops_over_one_block
        if second_reverse
        else _reverse_then_forward_scans_in_two_loops_over_one_block,
        (x, y),
        block_sizes=[8, 1],
        num_threads=[1, 1],
    )
    torch.testing.assert_close(first, _flipped_cumsum(x, 1, 8), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        second,
        _blockwise_cumsum(y, 1, 8, reverse=second_reverse),
        rtol=1e-4,
        atol=1e-4,
    )


@skipIfNotCUDA()
@pytest.mark.parametrize("rows", [4, 3], ids=["full", "partial"])
@pytest.mark.parametrize("root", [False, True], ids=["device_loop", "root"])
def test_count_kept_in_a_reversed_lane_loop_counts_each_column_once(
    root: bool, rows: int
) -> None:
    # One thread walks a 4 x 4 tile, the rows from the last one down; the
    # count per column stays in that row loop and is issued in its first
    # iteration, lane 3, which lies outside the partial tile.
    x = torch.randn(rows, 3, device=DEVICE)
    if root:
        hits = torch.zeros(3, device=DEVICE)
        code, out = _run(
            _root_reverse_row_scan_with_column_counts,
            (x, hits),
            block_sizes=[4, 4],
            num_threads=[1, 1],
        )
    else:
        hits = torch.zeros(1, 3, device=DEVICE)
        code, out = _run(
            _reverse_row_scan_with_column_counts,
            (x[None], hits),
            block_sizes=[1, 4, 4],
            num_threads=[1, 1, 1],
        )
    assert re.search(r"if .*\blane_\d == 3:", code)
    torch.testing.assert_close(hits, torch.ones_like(hits), rtol=0, atol=0)
    torch.testing.assert_close(
        out.reshape(rows, 3), _flipped_cumsum(x, 0, 4), rtol=1e-4, atol=1e-4
    )


@skipIfNotCUDA()
@pytest.mark.parametrize("root", [False, True], ids=["device_loop", "root"])
def test_bump_kept_in_a_reversed_lane_loop_reaches_the_scan(root: bool) -> None:
    # The bump of the tile's last row stands ahead of the scan, which reads
    # that row first: issued in the row loop's first iteration, it is in
    # every suffix sum.
    x = torch.randn(4, 4, device=DEVICE)
    bumped = x.clone()
    bumped[3] += 1.0
    if root:
        code, out = _run(
            _root_reverse_row_scan_after_column_bumps,
            (x,),
            block_sizes=[4, 4],
            num_threads=[1, 1],
        )
    else:
        code, out = _run(
            _reverse_row_scan_after_column_bumps,
            (x[None],),
            block_sizes=[1, 4, 4],
            num_threads=[1, 1, 1],
        )
    assert re.search(r"if .*\blane_\d == 3:", code)
    torch.testing.assert_close(x, bumped, rtol=0, atol=0)
    torch.testing.assert_close(
        out.reshape(4, 4), _flipped_cumsum(bumped, 0, 4), rtol=1e-4, atol=1e-4
    )


@skipIfNotCUDA()
@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint32])
@pytest.mark.parametrize("combine", ["maximum", "minimum", "sum"])
def test_a_scan_of_unsigned_elements_across_warps(
    combine: str, dtype: torch.dtype
) -> None:
    # Four warps exchange their totals through shared memory: what a warp
    # reads back is the unsigned value, so the values with the high bit set
    # order above the others, and a running sum wraps in its element type.
    generator = torch.Generator().manual_seed(0)
    high = 2 ** (8 * dtype.itemsize)
    x = torch.randint(0, high, (1000,), generator=generator).to(dtype).to(DEVICE)
    folds = {
        "maximum": lambda chunk: chunk.cummax(0).values,
        "minimum": lambda chunk: chunk.cummin(0).values,
        "sum": lambda chunk: chunk.cumsum(0) % high,
    }
    expected = torch.cat(
        [folds[combine](chunk) for chunk in torch.split(x.to(torch.int64), 128)]
    )
    code, out = _run(_flat_scan, (x, combine), block_sizes=[128], num_threads=[128])
    assert "scan_smem" in code
    assert torch.equal(out, expected.to(dtype))


def _fold(
    combine: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    block: int,
) -> torch.Tensor:
    """The scan of each block of ``x``, one element after another."""
    folded: list[torch.Tensor] = []
    for index, value in enumerate(x.unbind()):
        folded.append(value if index % block == 0 else combine(folded[-1], value))
    return torch.stack(folded)


@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("combine", "function", "dtype", "threads"),
    [
        ("a keyword", _sum_by_keyword, torch.int16, 128),
        ("a keyword", _sum_by_keyword, torch.uint8, 128),
        ("a position", _sum_less_three, torch.int32, 128),
        ("a product with a number", _first_off_64, torch.int8, 128),
        ("a rounded number", _first_off_three_tenths, torch.float16, 128),
        ("an infinity", _first_finite, torch.float32, 128),
        ("a scaled boolean", _first_positive, torch.int32, 128),
        # (Such a scan of unsigned elements stays inside a warp.)
        ("two element types", _first_outside_int8, torch.uint8, 32),
    ],
    ids=lambda value: getattr(value, "__name__", str(value)),
)
def test_a_combine_function_computes_what_pytorch_computes(
    combine: str,
    function: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    dtype: torch.dtype,
    threads: int,
) -> None:
    """Its calls run with their arguments and in the dtypes that PyTorch gives them."""
    generator = torch.Generator().manual_seed(1)
    x = torch.randint(-3, 4, (300,), generator=generator) * 64
    if dtype.is_floating_point:
        x = torch.full((300,), 0.3 if combine == "a rounded number" else -torch.inf)
    x[70::90] = 5
    x = x.to(dtype)
    args = (x.to(DEVICE), combine)
    if combine == "a position":
        try:
            _flat_scan_of_calls.bind(args)
        except TypeError as error:
            # PyTorch's releases fail to trace this call, on every backend.
            pytest.skip(str(error))
    code, out = _run(
        _flat_scan_of_calls, args, block_sizes=[threads], num_threads=[threads]
    )
    assert ("scan_smem" in code) == (threads > 32)
    assert torch.equal(out.cpu(), _fold(function, x, threads))


@skipIfNotCUDA()
@pytest.mark.parametrize("scan_totals", [False, True])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64], ids=str
)
def test_a_running_extremum_keeps_a_nan(dtype: torch.dtype, scan_totals: bool) -> None:
    """Four warps scan their elements and exchange their extrema, by either exchange."""
    x = torch.randn(256, generator=torch.Generator().manual_seed(2)).to(dtype)
    x[[40, 170]] = torch.nan
    for combine in ("maximum", "minimum"):
        code, out = _run(
            _flat_scan,
            (x.to(DEVICE), combine),
            block_sizes=[128],
            num_threads=[128],
            cute_scan_warp_totals=scan_totals,
        )
        assert ("scan_tot_position" in code) == scan_totals and "scan_smem" in code
        want = _fold(getattr(torch, combine), x, 128)
        assert want.isnan().sum() == 128 - 40 + 128 - 42
        torch.testing.assert_close(out.cpu(), want, rtol=0, atol=0, equal_nan=True)


@skipIfNotCUDA()
@pytest.mark.parametrize(
    "stream",
    ["values", "values by a keyword", "negated values", "a number", "indices"],
)
def test_a_scan_of_a_sorted_row_runs_its_combine_function(stream: str) -> None:
    """Each thread sorts the row again for every position of the scan.  A NaN comes
    first in descending order."""
    x = torch.randperm(120, generator=torch.Generator().manual_seed(3)).view(3, 40)
    x = x.to(torch.float32)
    if stream == "values":
        x[1, 7] = torch.nan
    values, indices = torch.sort(x, dim=-1, descending=True)
    want = {
        "values": values[:, :1].expand_as(values),
        "values by a keyword": values.cumsum(-1),
        "negated values": values.cumsum(-1),
        "a number": values * (torch.arange(40) == 0),
        "indices": indices.cumsum(-1).to(x.dtype),
    }[stream]
    _, out = _run(_scan_of_sorted_rows, (x.to(DEVICE), stream))
    torch.testing.assert_close(out.cpu(), want, rtol=0, atol=0, equal_nan=True)


@skipIfNotCUDA()
@pytest.mark.parametrize("threads", [4, 128])
def test_a_scan_reads_its_elements_through_every_conversion(threads: int) -> None:
    """The four threads read each element again: 300 is 44 in int8."""
    x = torch.randint(-300, 301, (256,), generator=torch.Generator().manual_seed(4))
    x = x.to(torch.int32)
    config = {"block_sizes": [128], "num_threads": [threads]}
    code, out = _run(_scan_through_int8, (x.to(DEVICE),), **config)
    assert (_SERIAL_RESCAN in code) == (threads == 4)
    narrow = x.to(torch.int8).to(torch.int32)
    assert torch.equal(out.cpu(), _fold(torch.maximum, narrow, 128))


@skipIfNotCUDA()
def test_reverse_masked_cross_warp_scan() -> None:
    x = torch.randn(100, 3, device=DEVICE)
    out = torch.empty_like(x)
    code, result = _run(_column_cumsum_reverse, (x, out))
    assert "scan_smem_valid" in code
    assert "cute.arch.shuffle_sync_down(" in code
    torch.testing.assert_close(result, _flipped_cumsum(x, 0, 128), rtol=1e-4, atol=1e-4)


@skipIfNotCUDA()
@pytest.mark.parametrize(
    "overrides",
    [
        {"block_sizes": [32, 64], "num_threads": [32, 1]},
        {"block_sizes": [8, 128], "num_threads": [8, 1], "cute_vector_widths": [1, 4]},
    ],
)
def test_device_loop_reverse_scan(overrides: dict[str, Any]) -> None:
    x = torch.randn(64, 256, device=DEVICE)
    code, out = _run(_device_loop_row_cumsum_reverse, (x,), **overrides)
    if "cute_vector_widths" in overrides:
        # A vectorised scan axis cannot run its vector loop backwards: the
        # serial fallback scans each column tile of the device loop.
        assert _SERIAL_RESCAN in code
    else:
        assert re.search(r"for lane_1 in range\(\d+, -1, -1\):", code)
    expected = _flipped_cumsum(x, 1, overrides["block_sizes"][1])
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


@skipIfNotCUDA()
@pytest.mark.parametrize("numel", [1024, 1000])
def test_grid_vectorised_scan(numel: int) -> None:
    x = torch.randn(numel, device=DEVICE)
    config = {"block_sizes": [128], "num_threads": [1], "cute_vector_widths": [4]}
    # Forward: one thread per tile walks 32 vectors of 4 with a register carry.
    code, out = _run(_flat_cumsum, (x,), **config)
    assert _SERIAL_RESCAN not in code
    assert "scan_carry = scan_out" in code
    torch.testing.assert_close(out, _blockwise_cumsum(x, 0, 128), rtol=1e-4, atol=1e-4)
    # Reverse: the vector loop cannot run backwards, so the tile is rescanned
    # serially (block-local rows, including the masked partial last tile).
    code, out = _run(_flat_cumsum_reverse, (x,), **config)
    assert _SERIAL_RESCAN in code
    torch.testing.assert_close(out, _flipped_cumsum(x, 0, 128), rtol=1e-4, atol=1e-4)


@skipIfNotCUDA()
@pytest.mark.parametrize("numel", [1024, 1000])
def test_multi_tile_flat_serial_fallback_scans_block_local_rows(numel: int) -> None:
    # Blocked 32 rows per thread keeps the serial fallback; it has to rescan
    # the rows of *this* tile (the old last-dim rescan reread the first tile).
    x = torch.randn(numel, device=DEVICE)
    config = {"block_sizes": [128], "num_threads": [4]}
    code, out = _run(_flat_cumsum, (x,), **config)
    assert _SERIAL_RESCAN in code
    torch.testing.assert_close(out, _blockwise_cumsum(x, 0, 128), rtol=1e-4, atol=1e-4)
    code, out = _run(_flat_cumsum_reverse, (x,), **config)
    assert _SERIAL_RESCAN in code
    torch.testing.assert_close(out, _flipped_cumsum(x, 0, 128), rtol=1e-4, atol=1e-4)


@skipIfNotCUDA()
def test_reverse_scan_lane_loop_around_interchanged_reductions() -> None:
    # Each scan's descending lane loop also wraps a device loop reducing over
    # those lanes; the interchange reruns the reduction in a second nest and
    # drops the first nest's dead partial stores or empty column loop.
    x = torch.randn(64, 128, device=DEVICE)
    y = torch.randn(64, 32, 128, device=DEVICE)
    code, (out, totals) = _run(
        _reverse_scan_then_row_sums,
        (x, y),
        block_sizes=[32, 32],
        num_threads=[32, 32, 1],
    )
    assert code.count("for synthetic_lane_1 in range(127, -1, -1):") == 2
    assert code.count("(totals.iterator") == 1
    torch.testing.assert_close(out, _flipped_cumsum(x, 1, 128), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(totals, y.sum(-1), rtol=1e-4, atol=1e-4)
    x = torch.randn(37, 100, device=DEVICE)
    w = torch.randn(37, device=DEVICE)
    code, (sums, suffix) = _run(
        _reverse_scan_then_column_sums,
        (x, w),
        block_sizes=[8, 32],
        num_threads=[1, 32],
        cute_vector_widths=[1, 1],
        cute_lane_layouts=["strided", "strided"],
    )
    assert code.count("for lane_0 in range(7, -1, -1):") == 2
    assert code.count("for tile_offset_1 in range(") == 1
    torch.testing.assert_close(sums, x.sum(0), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(suffix, _flipped_cumsum(w, 0, 8), rtol=1e-4, atol=1e-4)


@skipIfNotCUDA()
def test_reverse_scan_lane_loop_around_an_in_place_update() -> None:
    # The descending lane loop also wraps an in-place row update: the first
    # nest's partial store of ``y`` is dropped, so the final nest centers the
    # rows the kernel started from.
    x = torch.randn(64, 128, device=DEVICE)
    y = torch.randn(64, 32, 128, device=DEVICE)
    expected = y - y.sum(-1, keepdim=True)
    code, (out, centered) = _run(
        _reverse_scan_then_centering,
        (x, y),
        block_sizes=[32, 32],
        num_threads=[32, 32, 1],
    )
    assert code.count("for synthetic_lane_1 in range(127, -1, -1):") == 3
    assert code.count("(y.iterator") == 3
    torch.testing.assert_close(out, _flipped_cumsum(x, 1, 128), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(centered, expected, rtol=1e-4, atol=1e-4)


@skipIfNotCUDA()
def test_reverse_scan_lane_loop_around_an_in_place_update_with_totals() -> None:
    # The first nest keeps its load of ``y`` ahead of the dropped partial
    # store: each iteration of the loop over ``k`` loads only the row it
    # updates, so the totals add up the rows the kernel started from.
    x = torch.randn(64, 128, device=DEVICE)
    y = torch.randn(64, 8, 128, device=DEVICE)
    expected = y - y.sum(-1, keepdim=True)
    expected_totals = y.sum(1)
    code, (out, centered, totals) = _run(
        _reverse_scan_then_centering_with_totals, (x, y), num_threads=[32, 1]
    )
    assert code.count("for synthetic_lane_1 in range(127, -1, -1):") == 3
    assert code.count("(y.iterator") == 4
    torch.testing.assert_close(out, _flipped_cumsum(x, 1, 128), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(centered, expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(totals, expected_totals, rtol=1e-4, atol=1e-4)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((9, 0))
def test_serial_scan_across_a_cluster_split() -> None:
    # A row in one tile divided over a cluster of two CTAs
    # (``cute_cluster_n``) has only the serial fallback, which reads the
    # whole row again from memory in each CTA.  Into a new tensor that is
    # the row's prefix sums.  Stored over the row, a CTA would read columns
    # its peer has stored to, and the config is refused
    # (test_cute_lane_cluster_split.py reads the source).
    config = {
        "block_sizes": [1, 256],
        "num_threads": [1, 64],
        "cute_vector_widths": [1, 1],
        "cute_lane_layouts": ["blocked", "strided"],
        "cute_cluster_n": 2,
    }
    x = torch.randint(-4, 5, (4, 256), device=DEVICE).float()
    code, out = code_and_output(
        helion.kernel(row_cumsum, backend="cute", static_shapes=True), (x,), **config
    )
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
    assert _SERIAL_RESCAN in code
    torch.testing.assert_close(out, x.cumsum(1), atol=0, rtol=0)
    with pytest.raises(
        helion.exc.BackendUnsupported, match="reads again from a tensor the kernel"
    ):
        code_and_output(
            helion.kernel(row_cumsum_in_place, backend="cute", static_shapes=True),
            (x.clone(),),
            **config,
        )


def _check_stored_rows(
    kernel: Callable[..., None], x: torch.Tensor, **options: Any
) -> str:
    out = torch.zeros_like(x)
    expected = stored_row_results(kernel, x)
    code, _ = _run(helion.kernel(kernel), (x, out), **options)
    torch.testing.assert_close((x, out), expected, atol=0, rtol=0)
    return code


@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "dtype", "options"),
    [
        # The default config gives a thread two of the 64 elements.
        (sort_in_place, torch.float32, {}),
        # A byte is loaded as a signed one: half of them have the high bit set.
        (sort_in_place, torch.uint8, {}),
        (sort_in_place, torch.int64, {"static_shapes": False}),
        (sort_into_a_view, torch.float32, {}),
        (sort_into_the_next_columns, torch.float32, {"static_shapes": False}),
        (sort_in_a_branch, torch.float32, {}),
        (
            sort_later_rows,
            torch.float32,
            {"block_sizes": [1], "num_threads": [1, 32]},
        ),
        (clear_ahead_of_a_sort, torch.float32, {}),
        (clear_ahead_of_a_sort, torch.float32, {"num_threads": [1, 64]}),
        (clear_ahead_of_a_top_1, torch.float32, {}),
        # With static shapes the sorted row of a scan comes out of shared memory.
        (cumsum_of_a_sorted_row, torch.float32, {"static_shapes": False}),
    ],
)
def test_a_row_that_the_loop_stores_is_sorted_as_it_was_loaded(
    kernel: Callable[..., None], dtype: torch.dtype, options: dict[str, Any]
) -> None:
    x = torch.stack([torch.randperm(256)[:64] for _ in range(128)])
    _check_stored_rows(kernel, x.to(DEVICE, dtype), **options)


@skipIfNotCUDA()
@pytest.mark.parametrize(("columns", "packets"), [(16, True), (64, False)])
def test_a_row_is_sorted_as_it_was_loaded_beside_a_sum(
    columns: int, packets: bool
) -> None:
    # A short row is stored in packets, behind the loop over its elements.
    x = torch.stack([torch.randperm(256)[:columns] for _ in range(128)])
    code = _check_stored_rows(
        sort_beside_a_sum,
        x.to(DEVICE, torch.float32),
        block_sizes=[1],
        num_threads=[1, 1],
        cute_vector_widths=[4, 4],
    )
    assert ("_cute_store_u32_vec(x.iterator" in code) == packets


@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "overrides"),
    [
        (cumsum_in_place, {"cute_lane_layouts": ["blocked", "blocked"]}),
        (clear_ahead_of_a_cumsum, {"cute_lane_layouts": ["blocked", "blocked"]}),
        (cumsum_beside_a_gathered_row, {"cute_vector_widths": [1, 4]}),
    ],
)
def test_a_row_that_the_loop_stores_is_scanned_as_it_was_loaded(
    kernel: Callable[..., None], overrides: dict[str, Any]
) -> None:
    code = _check_stored_rows(
        kernel,
        torch.randint(-4, 5, (4, 256), device=DEVICE).float(),
        block_sizes=[1, 256],
        num_threads=[1, 64],
        **overrides,
    )
    assert _SERIAL_RESCAN in code


def _scan_values(rows: int, columns: int) -> torch.Tensor:
    values = torch.arange(rows * columns, device=DEVICE) % 9 - 4
    return values.reshape(rows, columns).float()


@skipIfNotCUDA()
def test_store_through_a_shifted_view() -> None:
    base = _scan_values(3, 128)
    x, out = base[:, :64], base[:, 1:65]
    expected = base.clone()
    expected[:, 1:65] = x.cumsum(1)
    kernel = helion.kernel(cumsum_into, backend="cute", static_shapes=True)
    output_only(kernel, (x, out), block_sizes=[1, 64], num_threads=[1, 8])
    torch.testing.assert_close(base, expected, rtol=0, atol=0)


@skipIfNotCUDA()
def test_load_after_a_write_through_a_shifted_view() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def exclusive(x: torch.Tensor, dst: torch.Tensor, out: torch.Tensor) -> None:
        for r in hl.tile(x.size(0)):
            for c in hl.tile(x.size(1)):
                dst[r, c] = 1.0
                row = x[r, c]
                out[r, c] = hl.cumsum(row, dim=1) - row

    base = _scan_values(4, 128)
    expected = base.clone()
    expected[:, :64] = 1
    row = expected[:, 1:65]
    out = torch.empty_like(row)
    output_only(
        exclusive,
        (base[:, 1:65], base[:, :64], out),
        block_sizes=[1, 64],
        num_threads=[1, 8],
    )
    torch.testing.assert_close(out, row.cumsum(1) - row, rtol=0, atol=0)
    torch.testing.assert_close(base, expected, rtol=0, atol=0)


@skipIfNotCUDA()
def test_shifted_store_in_a_reduction_pass() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def shifted(x: torch.Tensor, y: torch.Tensor) -> None:
        for r in hl.tile(x.size(0)):
            x[r, 1:65] = hl.cumsum(x[r, :64], dim=1) - y[r, :].sum(1, keepdim=True)

    x, y = _scan_values(4, 65), _scan_values(4, 64)
    expected = x.clone()
    expected[:, 1:] = x[:, :64].cumsum(1) - y.sum(1, keepdim=True)
    output_only(shifted, (x, y), block_sizes=[1], num_threads=[1, 1])
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@skipIfNotCUDA()
def test_shape_only_load_after_a_store() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def suffix(
        x: torch.Tensor, z: torch.Tensor, dst: torch.Tensor, out: torch.Tensor
    ) -> None:
        for t in hl.tile(x.numel()):
            dst[t] = 1.0
            n = x[:].size(0)
            out[t] = hl.cumsum(x[t], 0, reverse=True) + z[t] + n / 128

    x = torch.zeros(128, device=DEVICE)
    buf = torch.zeros(160, device=DEVICE)
    z, out = buf[32:], buf[:128]
    stored = torch.ones_like(x)
    expected = stored.flip(0).cumsum(0).flip(0) + z + 1
    # The full slice takes the first vector width. The tile uses the second.
    output_only(
        suffix,
        (x, z, x.view_as(x), out),
        block_sizes=[128],
        num_threads=[1, 1],
        cute_vector_widths=[1, 4],
    )
    torch.testing.assert_close(x, stored)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def _add_pair(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return a + c, b + d


@skipIfNotCUDA()
@pytest.mark.parametrize("dim", [1, 0])
def test_store_before_a_scan_through_a_view_shifted_across_lanes(dim: int) -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def suffixes(
        x: torch.Tensor,
        y: torch.Tensor,
        dst: torch.Tensor,
        z: torch.Tensor,
        out: torch.Tensor,
        axis: hl.constexpr,
    ) -> None:
        for r, c in hl.tile(x.shape):
            dst[r, c] = 1.0
            p = hl.cumsum(z[r, c], dim=axis)
            a, b = hl.associative_scan(
                _add_pair, (x[r, c], y[r, c]), dim=axis, reverse=True
            )
            hl.store(
                out, [r, c], p + a - b, extra_mask=r.index[:, None] == c.index[None, :]
            )

    def views(buf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The inner loop scans columns with y one row ahead, or
        # scans rows with x one column ahead.
        if dim == 1:
            return buf[:8, 1:], buf[1:, 1:]
        return buf[1:, 1:], buf[1:, :8]

    base = torch.zeros(9, 9, device=DEVICE)
    z = torch.zeros(8, 8, device=DEVICE)
    out = torch.zeros_like(z)
    expected_base = base.clone()
    expected_base[:8, :8] = 1
    x, y = views(expected_base)
    a = x.flip(dim).cumsum(dim).flip(dim)
    b = y.flip(dim).cumsum(dim).flip(dim)
    expected = (z.cumsum(dim) + a - b).diagonal().diag()
    output_only(
        suffixes,
        (*views(base), base[:8, :8], z, out, dim),
        block_sizes=[8, 8],
        num_threads=[1, 1],
        loop_orders=[[1 - dim, dim]],
    )
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(base, expected_base, rtol=0, atol=0)


@skipIfNotCUDA()
def test_two_streams_convert_one_saved_load_differently() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def suffixes(x: torch.Tensor, out: torch.Tensor) -> None:
        for t in hl.tile(x.numel()):
            row = x[t]
            signed = row.to(torch.int8).to(torch.int32)
            unsigned = row.to(torch.uint8).to(torch.int32)
            a, b = hl.associative_scan(
                _add_pair, (signed, unsigned), dim=0, reverse=True
            )
            out[t] = a + 2 * b

    base = torch.arange(65, device=DEVICE, dtype=torch.int32) * 11 + 227
    x, out = base[:64], base[1:]
    values = x.to(torch.int8).int() + 2 * x.to(torch.uint8).int()
    expected = values.flip(0).cumsum(0).flip(0).int()
    output_only(suffixes, (x, out), block_sizes=[64], num_threads=[8])
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@skipIfNotCUDA()
def test_a_reverse_scan_of_a_row_in_packets_needs_no_copy() -> None:
    # One thread has the row, and stores each element behind the loop that needs it.
    code = _check_stored_rows(
        cumsum_backwards_in_a_loop,
        torch.randint(-4, 5, (128, 4), device=DEVICE).float(),
        block_sizes=[1],
        num_threads=[1, 1],
        cute_vector_widths=[4, 2],
    )
    assert "cutlass.range_constexpr(4)" in code and "reread_row" not in code


@helion.kernel(backend="cute", static_shapes=True)
def _blocked_prefix_values(x: torch.Tensor, exclusive: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for _ in hl.grid(1):
        values = x[:]
        prefix = hl.cumsum(values, 0, dtype=torch.int32)
        if exclusive:
            prefix = prefix - values
        out[:] = prefix
    return out


@skipIfNotCUDA()
@pytest.mark.parametrize(("threads", "exclusive"), [(128, False), (256, True)])
def test_blocked_prefix_packet_tail_and_overflow(threads: int, exclusive: bool) -> None:
    # The final CTA lanes and the final vector are partial. This also makes
    # every thread see nonzero signed values with modular int32 wraparound.
    x = torch.arange(1537, dtype=torch.int64, device=DEVICE).mul_(0x614B1D15).int()
    code, result = code_and_output(
        _blocked_prefix_values,
        (x, exclusive),
        num_threads=[threads],
        cute_vector_widths=[4, 1],
        cute_lane_layouts=["blocked", "blocked"],
        pid_type="flat",
    )
    if not is_ref_mode_enabled(_blocked_prefix_values.settings):
        assert f"1537, {threads}, 4, {exclusive})" in code
    expected = x.long().cumsum(0)
    if exclusive:
        expected = expected - x
    assert torch.equal(result, expected.int())


@skipIfNotCUDA()
def test_blocked_prefix_pitched_rows_and_output_padding() -> None:
    rows, width, dst_pitch = 5, 515, 523
    x = torch.arange(rows * 521, dtype=torch.int32, device=DEVICE).view(rows, 521)[
        :, :width
    ]
    dest = torch.full((rows, dst_pitch), -12345, dtype=torch.int32, device=DEVICE)
    code, got = code_and_output(
        pitched_scan,
        (x, dest[:, :width]),
        num_threads=[128],
        cute_vector_widths=[4, 1],
        cute_lane_layouts=["blocked", "blocked"],
        pid_type="flat",
    )
    if not is_ref_mode_enabled(pitched_scan.settings):
        assert "515, 128, 1, False)" in code
    assert torch.equal(got, x.long().cumsum(1).int())
    assert torch.all(dest[:, width:] == -12345)


@skipIfNotCUDA()
@pytest.mark.parametrize("case", ["moved", "cloned", "strided"])
def test_blocked_prefix_host_layout_changes(case: str) -> None:
    fn, args, expected = changed_layout_scan_case(case, torch.device(DEVICE))
    code, got = code_and_output(
        fn,
        args,
        num_threads=[128],
        cute_vector_widths=[4, 1],
        cute_lane_layouts=["blocked", "blocked"],
        pid_type="flat",
    )
    if not is_ref_mode_enabled(fn.settings):
        assert "_helion_blocked_prefix" not in code
    assert torch.equal(got, expected)
    if case == "strided":
        # Every physical destination outside the derived view is untouched.
        physical = args[1].as_strided((4200,), (1,), 0)
        wanted = torch.full_like(physical, -1)
        wanted.as_strided((2, 512), (2050, 3), 0).copy_(expected)
        assert torch.equal(physical, wanted)


@skipIfNotCUDA()
@skipIfRefEagerMark("exercise the compiled root against its actual launch schema")
def test_blocked_prefix_uses_the_launched_strided_storage() -> None:
    rows, width = 3, 512
    shape = (rows, width)
    bound = pitched_scan.bind(
        (
            torch.empty(shape, dtype=torch.int32, device=DEVICE),
            torch.empty(shape, dtype=torch.int32, device=DEVICE),
        )
    )
    cfg = helion.Config(
        num_threads=[128],
        cute_vector_widths=[4, 1],
        cute_lane_layouts=["blocked", "blocked"],
        pid_type="flat",
    )
    assert "512, 128, 4, False)" in bound.to_code(cfg)
    compiled = bound.compile_config(cfg)
    # The existing compiled wrapper specializes CuTe on these tensors' actual
    # strides and pointers, exercising the blocked scalar loads and stores.
    src = torch.arange(rows * 4096, dtype=torch.int32, device=DEVICE).as_strided(
        (rows, width), (4096, 2), 3
    )
    dst = torch.full((rows * 4096,), -1, dtype=torch.int32, device=DEVICE)
    view = dst.as_strided((rows, width), (4080, 3), 2)
    expected = torch.full_like(dst, -1)
    expected.as_strided(view.shape, view.stride(), view.storage_offset()).copy_(
        src.cumsum(1, dtype=torch.int32)
    )
    compiled(src, view)
    assert torch.equal(dst, expected)
