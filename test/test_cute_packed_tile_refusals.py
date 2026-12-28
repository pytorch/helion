"""What the CuTe backend refuses where ``cute_tiles_per_block`` packs tiles.

The knob puts several one-element tiles of a grid axis into one CTA, each on
threads of its own.  Two lowerings kept something once a CTA where each of
those tiles needs its own: the leader's guard of an atomic, and the
shared-memory buffer that stages a tile's elements.  Both are refused where
the launch packs tiles, and only there.  Beside them: the leaders of an
atomic through a stepped slice and of one indexed by a flattened tile.
Renders on the CPU; the two ``cuda`` tests launch seven kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

ATOMIC_REFUSAL = "an atomic that does not vary along the grid tile"
STAGING_REFUSAL = "would share its shared-memory staging buffer"


def _render(
    fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...], **config: object
) -> str:
    with cpu_target():
        kernel = helion.kernel(
            fn, backend="cute", static_shapes=True, autotune_effort="none"
        )
        bound = cpu_bind(kernel, args)
        defaults = bound.config_spec.default_config().config
        return bound.to_code(helion.Config(**{**defaults, **config}))


def _count_at_zero(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, col in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        out[row, col] = x[row, col] * 2.0
        hl.atomic_add(count, [0], 1)
    return out


def _count_at_the_row_begin(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, col in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        out[row, col] = x[row, col] * 2.0
        hl.atomic_add(count, [row.begin], 1)
    return out


def _count_at_the_row_id(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, col in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        out[row, col] = x[row, col] * 2.0
        hl.atomic_add(count, [row.id], 1)
    return out


def _count_at_a_stepped_slice(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, col in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        out[row, col] = x[row, col] * 2.0
        hl.atomic_add(count, [row.begin, slice(0, 8, 2)], 1)
    return out


def _count_at_a_stepped_range(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, col in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        out[row, col] = x[row, col] * 2.0
        hl.atomic_add(count, [hl.arange(0, 8, step=2)], 1)
    return out


def _count_at_a_grid_row(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.grid(x.size(0)):
        for col in hl.tile(x.size(1)):
            out[row, col] = x[row, col] * 2.0
        hl.atomic_add(count, [row], 1)
    return out


def _count_at_gathered_columns(
    x: torch.Tensor, index: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, col in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        out[row, col] = x[row, col] * 2.0
        hl.atomic_add(count, [index[col]], 1)
    return out


def _count_at_the_row_and_a_stepped_slice(
    x: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, col in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        out[row, col] = x[row, col] * 2.0
        hl.atomic_add(count, [row, slice(0, 8, 2)], 1)
    return out


def _count_at_the_row(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, col in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        out[row, col] = x[row, col] * 2.0
        hl.atomic_add(count, [row], 1)
    return out


_X = torch.empty(8, 16)
_COUNT = torch.zeros(8, dtype=torch.int32)
_COUNTS = torch.zeros(8, 8, dtype=torch.int32)


@pytest.mark.parametrize(
    ("fn", "args"),
    [
        (_count_at_zero, (_X, _COUNT)),
        (_count_at_the_row_begin, (_X, _COUNT)),
        (_count_at_the_row_id, (_X, _COUNT)),
        (_count_at_a_stepped_slice, (_X, _COUNTS)),
        (_count_at_a_stepped_range, (_X, _COUNT)),
        (_count_at_a_grid_row, (_X, _COUNT)),
        (
            _count_at_gathered_columns,
            (
                _X,
                torch.zeros(16, dtype=torch.int64),
                torch.zeros(16, dtype=torch.int32),
            ),
        ),
    ],
)
def test_an_atomic_that_a_leader_of_the_packed_axis_would_issue_is_refused(
    fn: Callable[..., torch.Tensor], args: tuple[torch.Tensor, ...]
) -> None:
    """Each row owes its atomic.  With one row a CTA the leader of the
    column tile's threads issues it; with two rows a CTA the rows are the
    threads of an axis, and that axis's leader would issue it for the first
    row of each CTA alone (16 adds for 32).  The index decides the leaders
    in several ways (no tile, a tile's begin or id, a stepped slice beside
    the begin, an ``hl.arange`` with a step, whose leader loop makes its own
    guard, an ``hl.grid`` index, a gathered index): all are refused."""
    assert "atomic_add" in _render(fn, args, block_sizes=[4], cute_tiles_per_block=1)
    with pytest.raises(exc.BackendUnsupported, match=ATOMIC_REFUSAL):
        _render(fn, args, block_sizes=[4], cute_tiles_per_block=2)


def test_an_atomic_indexed_by_the_packed_tile_keeps_its_guard() -> None:
    """An atomic that the row tile indexes varies along the packed axis:
    every row's threads issue it, behind the leader of the column tile."""
    code = _render(
        _count_at_the_row, (_X, _COUNT), block_sizes=[4], cute_tiles_per_block=2
    )
    assert "(16,), x, out, count, block=(2, 4, 1)" in code, code
    assert "if cute.arch.thread_idx()[1] == 0:" in code, code
    assert "cute.arch.thread_idx()[0] == 0" not in code, code


def test_an_atomic_in_a_flattened_grid_is_not_refused() -> None:
    """``flatten_loops`` lays the rows and columns out on one thread axis:
    the config asks for two rows a CTA and the launch packs none, so each
    CTA holds one tile and the leader's guard is right."""
    code = _render(
        _count_at_zero,
        (_X, _COUNT),
        block_sizes=[4],
        flatten_loops=[True],
        cute_tiles_per_block=2,
    )
    assert "(32,), x, out, count, block=(4, 1, 1)" in code, code
    assert "if cute.arch.thread_idx()[0] == 0:" in code, code


@pytest.mark.parametrize(
    "fn", [_count_at_a_stepped_slice, _count_at_the_row_and_a_stepped_slice]
)
def test_an_atomic_through_a_stepped_slice_varies_along_the_slice(
    fn: Callable[..., torch.Tensor],
) -> None:
    """The pointer takes a stepped slice from the threads of an axis of its
    own (axis 0 here, the column tile on axis 1), so the atomic varies along
    that axis and the column tile's leader issues it.  The slice counted for
    nothing: beside ``row.begin`` no thread was a leader and each column
    thread repeated the adds, and beside ``row`` the leader of the slice's
    own axis added its first element alone."""
    code = _render(fn, (_X, _COUNTS), block_sizes=[4], cute_tiles_per_block=1)
    assert "(32,), x, out, count, block=(4, 4, 1)" in code, code
    assert "indices_2 = cutlass.Int32(cute.arch.thread_idx()[0])" in code, code
    assert "if cute.arch.thread_idx()[1] == 0:" in code, code
    assert "cute.arch.thread_idx()[0] == 0" not in code, code


def _add_at_flat_rows_and_a_stepped_slice(
    x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    for row, column in hl.tile([8, 16], block_size=[1, 16]):
        at = (0 * x[row, column]).to(torch.int64).reshape(-1)  # 16 zeros
        hl.atomic_add(table, [at, slice(0, 8, 2)], 1.0)
    return table


def _add_at_flat_rows_and_a_slice(x: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    for row, column in hl.tile([8, 16], block_size=[1, 16]):
        at = (0 * x[row, column]).to(torch.int64).reshape(-1)
        hl.atomic_add(table, [at, slice(0, 4)], 1.0)
    return table


def _add_at_the_row_flat_rows_and_a_slice(
    x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    for row, column in hl.tile([8, 16], block_size=[1, 16]):
        at = (0 * x[row, column]).to(torch.int64).reshape(-1)
        hl.atomic_add(table, [row, at, slice(0, 4)], 1.0)
    return table


def _add_at_flat_rows_beside_a_third_tile(
    x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    copy = torch.zeros([8, 16, 2], device=x.device)
    for row, column, extra in hl.tile([8, 16, 2], block_size=[1, 16, 2]):
        at = (0 * x[row, column]).to(torch.int64).reshape(-1)
        hl.atomic_add(table, [at, slice(0, 8, 2)], 1.0)
        copy[row, column, extra] = x[row, column][:, :, None] + copy[row, column, extra]
    return table


def _add_a_slices_values_at_flat_rows(
    x: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    w = torch.arange(1, 9, device=x.device, dtype=torch.float32)
    for row, column in hl.tile([8, 16], block_size=[1, 1]):
        at = (0 * x[row, column]).to(torch.int64).reshape(-1)
        hl.atomic_add(table, [at, slice(0, 4)], w[:4])
    return table


# Each kernel with its table's shape, the cells it adds to and what each
# holds afterwards: every element of the 8 x 16 ``x`` adds once.
_FLAT_ROWS: dict[
    Callable[..., torch.Tensor], tuple[tuple[int, ...], object, object]
] = {
    _add_at_flat_rows_and_a_stepped_slice: ((4, 16), (0, slice(0, 8, 2)), 128.0),
    _add_at_flat_rows_and_a_slice: ((4, 16), (0, slice(0, 4)), 128.0),
    _add_at_the_row_flat_rows_and_a_slice: (
        (8, 4, 16),
        (slice(None), 0, slice(0, 4)),
        16.0,
    ),
    _add_at_flat_rows_beside_a_third_tile: ((4, 16), (0, slice(0, 8, 2)), 128.0),
    _add_a_slices_values_at_flat_rows: (
        (4, 16),
        (0, slice(0, 4)),
        128.0 * torch.arange(1, 5),
    ),
}


@pytest.mark.parametrize(
    "fn", [_add_at_flat_rows_and_a_stepped_slice, _add_at_flat_rows_and_a_slice]
)
def test_an_index_of_a_flattened_tile_names_both_tiles(
    fn: Callable[..., torch.Tensor],
) -> None:
    """The size of ``x[row, column].reshape(-1)`` is the product of two tile
    sizes, and an atomic it indexes varies along both tiles.  It named no
    axis: beside it a slice was the one axis the atomic was known to vary
    along, and the column tile's threads (axis 1), which hold the index's
    elements, left the atomic to their leader, 32 adds where 512 are due.
    No thread is a leader here."""
    with cpu_target():
        kernel = helion.kernel(fn, backend="cute", autotune_effort="none")
        bound = cpu_bind(kernel, (torch.ones(8, 16), torch.zeros(4, 16)))
        code = bound.to_code(bound.config_spec.default_config())
    assert "(8,), x, table, block=(4, 16, 1)" in code, code
    assert "indices_2 = cutlass.Int32(cute.arch.thread_idx()[0])" in code, code
    assert "cute.arch.thread_idx()[0] == 0" not in code, code
    assert "cute.arch.thread_idx()[1] == 0" not in code, code


def test_a_tile_beside_a_flattened_index_leaves_the_atomic_to_its_leader() -> None:
    """A third tile that the atomic does not index holds its own threads
    (axis 2).  With the index's axes unknown each of them repeated the adds;
    the leader of that axis issues them."""
    with cpu_target():
        kernel = helion.kernel(
            _add_at_flat_rows_beside_a_third_tile,
            backend="cute",
            autotune_effort="none",
        )
        bound = cpu_bind(kernel, (torch.ones(8, 16), torch.zeros(4, 16)))
        code = bound.to_code(bound.config_spec.default_config())
    assert "block=(4, 16, 2)" in code, code
    assert "if cute.arch.thread_idx()[2] == 0:" in code, code
    assert "cute.arch.thread_idx()[0] == 0" not in code, code
    assert "cute.arch.thread_idx()[1] == 0" not in code, code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("fn", list(_FLAT_ROWS))
def test_cuda_an_atomic_at_a_flattened_index_adds_every_element(
    fn: Callable[..., torch.Tensor],
) -> None:
    shape, cells, value = _FLAT_ROWS[fn]
    kernel = helion.kernel(fn, backend="cute", autotune_effort="none")
    x = torch.ones(8, 16, device=DEVICE)
    table = kernel(x, torch.zeros(shape, device=DEVICE)).cpu()
    expected = torch.zeros(shape)
    expected[cells] = value
    assert table.equal(expected), table


def _count_at_a_stepped_slice_beside_a_row_sum(
    x: torch.Tensor, y: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for row, col in hl.tile([8, 16], block_size=[1, 4]):
        total = y[row, :].sum(-1)
        out[row, col] = x[row, col] + total[:, None]
        hl.atomic_add(count, [row.begin, slice(0, 8, 2)], 1)
    return out


def _add_at_two_stepped_slices_beside_a_row_mean(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, _ = x.shape
    mean = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        mean[tile_m] = torch.mean(row * row, dim=-1)
        hl.atomic_add(out, [tile_m.begin, slice(0, 32, 2), slice(0, 16, 2)], 1.0)
    return mean


_SUM_ARGS = (torch.ones(8, 16), torch.ones(8, 64), torch.zeros(8, 8, dtype=torch.int32))
_MEAN_ARGS = (torch.ones(48, 256), torch.zeros(48, 32, 16))


def test_a_stepped_slice_on_a_row_reductions_axis_has_that_axis() -> None:
    """The plan puts a slice on the thread axis of a row reduction of its
    tile (``_cute_axis_partner``), and the leaders leave such an axis alone
    where the atomic indexes the slice.  So the slice counts there: beside
    ``row.begin`` the column tile's leader (axis 1) issues the atomic,
    where each of its four threads repeated the adds, and two stepped
    slices count together."""
    code = _render(_count_at_a_stepped_slice_beside_a_row_sum, _SUM_ARGS)
    assert "block=(64, 4, 1)" in code, code
    assert "and cute.arch.thread_idx()[1] == 0:" in code, code
    assert "cute.arch.thread_idx()[0] == 0" not in code, code
    # (a persistent reduction, whose block is still on axis 0 at the atomic)
    code = _render(
        _add_at_two_stepped_slices_beside_a_row_mean,
        _MEAN_ARGS,
        block_sizes=[1],
        reduction_loops=[None],
    )
    assert "block=(256, 4, 1)" in code, code
    assert "cute.arch.thread_idx()[0] == 0" not in code, code
    assert "cute.arch.thread_idx()[1] == 0" not in code, code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_stepped_slice_on_a_row_reductions_axis_adds_every_element() -> None:
    def launch(
        fn: Callable[..., torch.Tensor],
        args: tuple[torch.Tensor, ...],
        **config: object,
    ) -> None:
        kernel = helion.kernel(
            fn, backend="cute", static_shapes=True, autotune_effort="none"
        )
        bound = kernel.bind(args)
        defaults = bound.config_spec.default_config().config
        bound.compile_config(helion.Config(**{**defaults, **config}))(*args)

    x, y, count = (value.to(DEVICE) for value in _SUM_ARGS)
    launch(_count_at_a_stepped_slice_beside_a_row_sum, (x, y, count))
    expected = torch.zeros(8, 8, dtype=torch.int32)
    expected[:, 0:8:2] = 4
    assert count.cpu().equal(expected), count
    x, out = (value.to(DEVICE) for value in _MEAN_ARGS)
    # (one row a tile, so that every row is a tile's first)
    launch(
        _add_at_two_stepped_slices_beside_a_row_mean,
        (x, out),
        block_sizes=[1],
        reduction_loops=[None],
    )
    expected = torch.zeros(48, 32, 16)
    expected[:, 0:32:2, 0:16:2] = 1.0
    assert out.cpu().equal(expected), out


def test_an_atomic_through_the_packed_tile_and_a_stepped_slice_is_kept() -> None:
    """Indexed by the packed row and a stepped slice, the atomic varies
    along both: the column tile's leader (axis 2) issues it in every row."""
    code = _render(
        _count_at_the_row_and_a_stepped_slice,
        (_X, _COUNTS),
        block_sizes=[4],
        cute_tiles_per_block=2,
    )
    assert "(16,), x, out, count, block=(4, 2, 4)" in code, code
    assert "if cute.arch.thread_idx()[2] == 0:" in code, code
    assert "cute.arch.thread_idx()[1] == 0" not in code, code


def _transpose_each_batch(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for batch, i, j in hl.tile(x.shape, block_size=[1, None, None]):
        out[batch.id, i, j] = x[batch.id, i, j].T
    return out


def _swap_the_halves_of_each_batch(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for batch, tile_n, tile_d in hl.tile(x.shape, block_size=[1, None, None]):
        pair = (
            (x[batch.id, tile_n, tile_d] * 2.0)
            .reshape([tile_n, 2, tile_d.block_size // 2])
            .permute(0, 2, 1)
        )
        lo, hi = hl.split(pair)
        out[batch.id, tile_n, tile_d] = (
            hl.join(hi, lo).permute(0, 2, 1).reshape([tile_n, tile_d])
        )
    return out


def _argmax_of_each_batch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        (a.shape[0], a.shape[1], (b.shape[1] + 127) // 128),
        dtype=torch.int64,
        device=a.device,
    )
    for batch, row, tile in hl.tile(
        [a.shape[0], a.shape[1], b.shape[1]], block_size=[1, None, None]
    ):
        value = hl.dot(a[batch.id, row, :], b[:, tile])
        out[batch.id, row, tile.begin // 128] = torch.argmax(value, dim=1)
    return out


@pytest.mark.parametrize(
    ("fn", "args", "block_sizes", "buffer"),
    [
        (_transpose_each_batch, (torch.empty(2, 8, 8),), [8, 8], "rebind_smem"),
        (
            _swap_the_halves_of_each_batch,
            (torch.empty(2, 128, 64),),
            [4, 32],
            "split_smem",
        ),
        (
            _argmax_of_each_batch,
            (torch.empty(2, 3, 16), torch.empty(16, 128)),
            [2, 128],
            "argreduce_smem",
        ),
    ],
)
def test_a_staging_buffer_of_one_tile_is_refused_for_packed_tiles(
    fn: Callable[..., torch.Tensor],
    args: tuple[torch.Tensor, ...],
    block_sizes: list[int],
    buffer: str,
) -> None:
    """The buffer is indexed by the coordinates inside one tile, so the two
    batches of a packed CTA would write the same slots and read each other's
    elements.  With one batch a CTA the buffer is there."""
    one = _render(fn, args, block_sizes=block_sizes, cute_tiles_per_block=1)
    assert f"{buffer} = cute.make_tensor({buffer}_ptr, " in one, one
    with pytest.raises(exc.BackendUnsupported, match=STAGING_REFUSAL):
        _render(fn, args, block_sizes=block_sizes, cute_tiles_per_block=2)


def _cumsum_of_each_column(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows, column in hl.tile(x.shape, block_size=[None, 1]):
        out[rows, column] = torch.cumsum(x[rows, column], dim=0)
    return out


def test_a_scan_across_warps_keeps_its_buffer_for_packed_tiles() -> None:
    """The scan's buffer holds one total a warp and is indexed by the warp
    of the CTA, so the columns of a packed CTA, each on warps of its own,
    have slots of their own: nothing to refuse."""
    code = _render(
        _cumsum_of_each_column,
        (torch.empty(128, 8),),
        block_sizes=[64],
        cute_tiles_per_block=2,
    )
    assert "(8,), x, out, block=(64, 2, 1)" in code, code
    assert "scan_cta_warp = cutlass.Int32(cute.arch.warp_idx())" in code, code
    assert "scan_smem[scan_cta_warp] = " in code, code
