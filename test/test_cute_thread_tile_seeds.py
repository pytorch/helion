"""The thread tiles of the CuTe backend (``CuteThreadTileHeuristic``): tiles
of one element per thread for a kernel with two accesses of one tensor that
no lane loop can order, appended after every other seed."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_launch_bounds import MIN_BLOCKS_KEY
from helion._compiler.cute.autotune.heuristics.cute_launch_bounds import (
    POINTWISE_MIN_BLOCKS,
)
from helion._compiler.cute.autotune.heuristics.cute_launch_bounds import (
    POINTWISE_THREADS,
)
from helion._compiler.cute.autotune.heuristics.cute_launch_bounds import (
    CutePointwiseMinBlocksHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_thread_tiles import (
    CuteThreadTileHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_thread_tiles import (
    _lanes_cannot_be_ordered,
)
from helion._testing import cpu_render_target
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion.exc import BackendUnsupported
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

REFUSAL = "across the lanes of one lane loop"


# Kernels whose lanes cannot be ordered: a storage with two accesses, a store
# among them, of which one is addressed by loaded values alone.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scatter_update(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        hl.store(out, [where], hl.load(out, [where]) + x[tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_scatters(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        value = x[tile]
        hl.store(out, [where], value)
        hl.store(out, [where + x.size(0)], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gather_from_stored(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.store(out, [tile.index], hl.load(out, [index[tile]]) + x[tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_table_update(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # Rows of a flat table at loaded positions, read and stored.
    for rows, cols in hl.tile([x.size(0), x.size(1)]):
        where = index[rows].to(torch.int64)[:, None] * x.size(1) + cols.index[None, :]
        hl.store(out, [where], hl.load(out, [where]) + x[rows, cols])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _cube_table_update(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    planes, rows, cols = x.shape
    for tile_p, tile_r, tile_c in hl.tile([planes, rows, cols]):
        where = (
            index[tile_p].to(torch.int64)[:, None, None] * (rows * cols)
            + tile_r.index[None, :, None] * cols
            + tile_c.index[None, None, :]
        )
        hl.store(out, [where], hl.load(out, [where]) + x[tile_p, tile_r, tile_c])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_in_branch(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    # The branch's graph gets the loaded positions from the grid's.
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        if flag[0] > 0:
            hl.store(out, [where], hl.load(out, [where]) + x[tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plane_from_its_slice(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # The slice covers the plane the store names.
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        hl.store(out, [1, where], hl.load(out, [slice(1, 2), where]).squeeze(0))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_counted_from_the_end(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # The lowering wraps -1 to the last of the two rows: the row stored.
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        hl.store(out, [1, where], hl.load(out, [-1, where]) + x[tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_beside_a_tile_loop(
    x: torch.Tensor,
    index: torch.Tensor,
    out: torch.Tensor,
    weights: torch.Tensor,
    plane: torch.Tensor,
) -> torch.Tensor:
    # The scatter update, and a tile loop inside the grid: a thread of the
    # grid would walk that loop's 32 elements beside its own.
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        hl.store(out, [where], hl.load(out, [where]) + x[tile])
        for cols in hl.tile(64, block_size=32):
            plane[tile, cols] = x[tile][:, None] * weights[cols][None, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _declared_minimum(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    rows_block = hl.register_block_size(64, 4096)
    for rows, cols in hl.tile([x.size(0), x.size(1)], block_size=[rows_block, None]):
        where = index[rows].to(torch.int64)[:, None] * x.size(1) + cols.index[None, :]
        hl.store(out, [where], hl.load(out, [where]) + x[rows, cols])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _literal_columns(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for rows, cols in hl.tile([x.size(0), x.size(1)], block_size=[None, 32]):
        where = index[rows].to(torch.int64)[:, None] * x.size(1) + cols.index[None, :]
        hl.store(out, [where], hl.load(out, [where]) + x[rows, cols])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _one_row_blocks(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # A block is one row: a literal tile of one row, a width of both bounds.
    width = hl.register_block_size(32, 32)
    for rows, cols in hl.tile([x.size(0), x.size(1)], block_size=[1, width]):
        where = index[rows.begin].to(torch.int64) * x.size(1) + cols.index
        hl.store(out, [where], hl.load(out, [where]) + x[rows.begin, cols])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _literal_middle(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    planes, rows, cols = x.shape
    for tile_p, tile_r, tile_c in hl.tile(
        [planes, rows, cols], block_size=[None, 4, None]
    ):
        where = (
            index[tile_p].to(torch.int64)[:, None, None] * (rows * cols)
            + tile_r.index[None, :, None] * cols
            + tile_c.index[None, None, :]
        )
        hl.store(out, [where], hl.load(out, [where]) + x[tile_p, tile_r, tile_c])
    return out


# Kernels whose lanes the lowering orders: one scatter, gathers of a tensor
# the kernel does not store, a row at a loaded position with the tile of its
# columns, two stores at positions of the tile index, and a scatter of values
# loaded through device pointers.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scatter(x: torch.Tensor, index: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        hl.store(out, [index[tile]], x[tile])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_gathers(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        where = index[tile]
        out[tile] = hl.load(x, [where]) + hl.load(x, [where + 1])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_update(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for rows, cols in hl.tile([x.size(0), x.size(1)]):
        row = index[rows]
        hl.store(out, [row, cols], hl.load(out, [row, cols]) + x[rows, cols])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_strided_stores(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        value = x[tile]
        hl.store(out, [2 * tile.index], value)
        hl.store(out, [2 * tile.index + 1], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_stores_at_index_values(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Two stores of a flat tensor at positions of the tile indices.  A
    subscript of a tile's index is a load in the IR, of the tile itself."""
    rows, cols = x.shape
    for tile_r, tile_c in hl.tile([rows, cols]):
        at = cols * tile_r.index[:, None] + tile_c.index[None, :]
        value = x[tile_r, tile_c]
        hl.store(out, [2 * at], value)
        hl.store(out, [2 * at + 1], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scatter_from_pointers(
    pointers: torch.Tensor,
    template: torch.Tensor,
    index: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(pointers.size(0)):
        peer = hl.stacktensor_like(template, pointers[tile].to(torch.uint64))
        hl.store(out, [index[tile]], hl.load(peer, [0]))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_planes(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Two scatters into the planes of one tensor: the plain integers keep
    their elements apart, whichever lanes."""
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        value = x[tile]
        hl.store(out, [0, where], value)
        hl.store(out, [1, where], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_planes_in_branches(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """The same planes from two graphs, the grid's and a branch's."""
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        value = x[tile]
        hl.store(out, [0, where], value)
        if flag[0] > 0:
            hl.store(out, [1, where], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plane_from_another_slice(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A scatter into one plane of what a slice of the other holds: the
    slice's bounds keep the two apart."""
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        hl.store(out, [1, where], hl.load(out, [slice(0, 1), where]).squeeze(0))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _other_row_counted_from_the_end(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # -1 is the second row; the store names the first.
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        hl.store(out, [0, where], hl.load(out, [-1, where]) + x[tile])
    return out


# Atomics: the lowering lets two atomics of one tensor run in either order
# (the two ``atomic_add`` calls of ``_two_atomics``) and refuses one beside a
# store of the tensor (``_atomic_and_store``).
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_atomics(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        value = x[tile]
        hl.atomic_add(out, [where], value)
        hl.atomic_add(out, [where + x.size(0)], value)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_and_store(
    x: torch.Tensor, index: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        where = index[tile]
        value = x[tile]
        hl.atomic_add(out, [where], value)
        hl.store(out, [where + x.size(0)], value)
    return out


def _vector_args(elements: int = 8192) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(elements, dtype=torch.int32),
        torch.empty(elements, dtype=torch.int64),
        torch.empty(2 * elements, dtype=torch.int32),
    )


def _plane_args(elements: int = 8192) -> tuple[torch.Tensor, ...]:
    return (*_vector_args(elements)[:2], torch.empty(2, elements, dtype=torch.int32))


def _table_args(rows: int = 4096, cols: int = 25) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(rows, cols, dtype=torch.int32),
        torch.empty(rows, dtype=torch.int32),
        torch.empty(2 * rows * cols, dtype=torch.int32),
    )


def _cube_args(rows: int) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(512, rows, 25, dtype=torch.int32),
        torch.empty(512, dtype=torch.int32),
        torch.empty(2 * 512 * rows * 25, dtype=torch.int32),
    )


_FLAG = torch.empty(1, dtype=torch.int32)


def _bind(kernel: Kernel[object], args: tuple[object, ...]) -> BoundKernel:
    return cpu_bind(kernel, args, capability=(10, 0))


def _seeds(bound: BoundKernel) -> list[dict[str, object]]:
    return [dict(seed.config) for seed in bound.config_spec.compiler_seed_configs]


def _thread_tiles(bound: BoundKernel) -> list[dict[str, object]]:
    assert bound.host_function is not None
    return [
        dict(seed.config)
        for seed in CuteThreadTileHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    ]


def _tiles(*sizes: list[int]) -> list[dict[str, object]]:
    return [{"block_sizes": size, "num_threads": size} for size in sizes]


def _code(bound: BoundKernel, config: dict[str, object]) -> str:
    return bound.to_code(bound.config_spec.normalized_config(helion.Config(**config)))


def _cannot_be_ordered(bound: BoundKernel) -> bool:
    assert bound.host_function is not None
    return _lanes_cannot_be_ordered(bound.host_function.device_ir)


def test_thread_tiles_follow_the_seeds_the_lowering_refuses() -> None:
    """A scatter that reads what it stores into: every other seed gives a
    thread several elements, which the lowering refuses, and the two thread
    tiles after them compile to one element per thread, the block's loads
    ahead of its stores by one barrier."""
    with cpu_render_target():
        bound = _bind(_scatter_update, _vector_args())
        seeds = _seeds(bound)
        assert seeds[-2:] == _tiles([256], [512]) == _thread_tiles(bound)
        assert (
            bound.config_spec.autotuner_heuristics[-1] == CuteThreadTileHeuristic.name
        )
        assert len(seeds) > 2
        assert all(seed["block_sizes"] != seed["num_threads"] for seed in seeds[:-2])
        with pytest.raises(BackendUnsupported, match=REFUSAL):
            _code(bound, seeds[0])
        code = _code(bound, seeds[-2])
    assert "block=(256, 1, 1))" in code
    assert "for lane" not in code
    assert code.count("cute.arch.sync_threads()") == 1


# 9 cases.  One for each form of the two accesses: two stores at loaded
# positions, a gather from the tensor the tile stores, a loaded position
# among two tiles and among three (a load and a store at one loaded position
# is the test above), positions loaded in the graph around a branch, a plane
# read through a slice that covers it, and a plane named by a row counted
# from the dimension's end, which the lowering wraps.  Two for what the config does
# not size: a tile with a declared minimum, which the row makes room for, and
# a tile of literal block size, whose 32 threads come off the CTA before the
# rows take theirs.
@pytest.mark.parametrize(
    ("kernel", "args", "tiles", "launch"),
    [
        (_two_scatters, _vector_args(), _tiles([256], [512]), "256, 1, 1"),
        (_gather_from_stored, _vector_args(), _tiles([256], [512]), "256, 1, 1"),
        (_row_table_update, _table_args(), _tiles([8, 32], [16, 32]), "8, 32, 1"),
        (
            _cube_table_update,
            _cube_args(3),
            _tiles([8, 1, 32], [16, 1, 32]),
            "8, 32, 1",
        ),
        (
            _update_in_branch,
            (*_vector_args(), _FLAG),
            _tiles([256], [512]),
            "256, 1, 1",
        ),
        (_plane_from_its_slice, _plane_args(), _tiles([256], [512]), "256, 1, 1"),
        (
            _row_counted_from_the_end,
            _plane_args(),
            _tiles([256], [512]),
            "256, 1, 1",
        ),
        (_declared_minimum, _table_args(), _tiles([64, 4], [64, 8]), "64, 4, 1"),
        (_literal_columns, _table_args(), _tiles([8], [16]), "8, 32, 1"),
    ],
    ids=[
        "two-scatters",
        "gather-from-stored",
        "row-table",
        "cube-table",
        "branch",
        "slice",
        "row-from-the-end",
        "declared-minimum",
        "literal-columns",
    ],
)
def test_thread_tiles_cover_the_innermost_tile_and_thread_the_outermost(
    kernel: Kernel[object],
    args: tuple[object, ...],
    tiles: list[dict[str, object]],
    launch: str,
) -> None:
    with cpu_render_target():
        bound = _bind(kernel, args)
        assert _cannot_be_ordered(bound)
        seeds = _seeds(bound)
        assert seeds[-2:] == tiles == _thread_tiles(bound)
        # The first of the other seeds is refused, as every one of them is.  A kernel
        # with a declared minimum has none: they flatten its loop, which is pinned.
        assert (len(seeds) == 2) == (kernel is _declared_minimum)
        for other in seeds[:-2][:1]:
            with pytest.raises(BackendUnsupported, match=REFUSAL):
                _code(bound, other)
        code = _code(bound, tiles[0])
    # A tile of one element is no axis of the block's threads.
    assert f"block=({launch}))" in code
    assert "for lane" not in code


@pytest.mark.usefixtures("seeds_by_structure")
def test_literal_tiles_keep_their_threads() -> None:
    """Kernels the pointwise heuristic seeds nothing for.  A block of one
    row and a width of both bounds is one tile; a literal tile between two
    sized ones takes the second of three thread axes."""
    with cpu_render_target():
        bound = _bind(_one_row_blocks, _table_args())
        assert _seeds(bound) == _tiles([32]) == _thread_tiles(bound)
        assert bound.config_spec.autotuner_heuristics == [CuteThreadTileHeuristic.name]
        assert "block=(32, 1, 1))" in _code(bound, _tiles([32])[0])
        bound = _bind(_literal_middle, _cube_args(8))
        tiles = _tiles([2, 32], [4, 32])
        assert _seeds(bound) == tiles == _thread_tiles(bound)
        code = _code(bound, tiles[0])
    assert "block=(2, 4, 32))" in code
    assert "for lane" not in code


def test_a_tile_of_many_ctas_keeps_its_seeds_of_one_element_per_thread() -> None:
    """A one-dimensional tile of more CTAs than stay resident has the two
    seeds of ``pointwise_min_blocks_seeds``, one element per thread in CTAs
    of 128 threads, which render: they keep their places, the thread tiles
    behind them."""
    with cpu_render_target():
        bound = _bind(_scatter_update, _vector_args(1 << 20))
        seeds = _seeds(bound)
        assert seeds[-2:] == _tiles([256], [512]) == _thread_tiles(bound)
        assert bound.config_spec.autotuner_heuristics[-2:] == [
            CutePointwiseMinBlocksHeuristic.name,
            CuteThreadTileHeuristic.name,
        ]
        resident = seeds[-4:-2]
        assert [seed[MIN_BLOCKS_KEY] for seed in resident] == [POINTWISE_MIN_BLOCKS, 0]
        assert all(
            seed["block_sizes"] == seed["num_threads"] == [POINTWISE_THREADS]
            for seed in resident
        )
        assert all(seed["block_sizes"] != seed["num_threads"] for seed in seeds[:-4])
        code = _code(bound, resident[1])
    assert f"block=({POINTWISE_THREADS}, 1, 1))" in code
    assert "for lane" not in code


def test_thread_tiles_sit_below_the_grid_floor_of_the_search() -> None:
    """The search floors the row tile of a large grid (32 rows a CTA here,
    which leaves one element per thread the CTAs of 1024 threads alone); the
    thread tiles are starts of the search all the same."""
    with cpu_render_target():
        bound = _bind(_row_table_update, _table_args(rows=24960))
        spec = bound.config_spec
        rows = spec.block_sizes[0]
        assert rows._fragment(spec).low == 32
        tiles = _thread_tiles(bound)
        assert tiles == _tiles([8, 32], [16, 32])
        generation = spec.create_config_generation()
        starts = [
            dict(seed.config) for _flat, seed in generation.seed_flat_config_pairs()
        ]
    for tile in tiles:
        assert [
            start
            for start in starts
            if (start["block_sizes"], start["num_threads"])
            == (tile["block_sizes"], tile["num_threads"])
        ]


def test_a_short_axis_takes_one_tile() -> None:
    # 100 elements: one CTA of 128 threads, once.
    with cpu_render_target():
        bound = _bind(_scatter_update, _vector_args(100))
        assert _thread_tiles(bound) == _tiles([128])


# 10 cases, one for each structure the lowering orders lane by lane (see the
# kernels): none gets a thread tile, so its seeds are those it had.
@pytest.mark.parametrize(
    ("kernel", "args"),
    [
        (_scatter, _vector_args()),
        (_two_gathers, _vector_args()[::-1]),
        (
            _row_update,
            (*_table_args(cols=32)[:2], torch.empty(8192, 32, dtype=torch.int32)),
        ),
        (_two_strided_stores, _vector_args()[::2]),
        (_two_stores_at_index_values, _table_args(cols=32)[::2]),
        (
            _scatter_from_pointers,
            (
                torch.empty(8192, dtype=torch.int64),
                torch.empty(4, dtype=torch.int32),
                *_vector_args()[1:],
            ),
        ),
        (_two_planes, _plane_args()),
        (_two_planes_in_branches, (*_plane_args(), _FLAG)),
        (_plane_from_another_slice, _plane_args()),
        (_other_row_counted_from_the_end, _plane_args()),
    ],
    ids=[
        "scatter",
        "gathers",
        "row-and-tile",
        "strided-stores",
        "index-values",
        "device-pointers",
        "planes",
        "planes-in-branches",
        "slice-of-another-plane",
        "other-row-from-the-end",
    ],
)
def test_kernels_whose_lanes_are_ordered_keep_their_seeds(
    kernel: Kernel[object], args: tuple[object, ...]
) -> None:
    with cpu_render_target():
        bound = _bind(kernel, args)
        assert not _cannot_be_ordered(bound)
        assert _thread_tiles(bound) == []
        seeds = _seeds(bound)
        assert seeds
        assert all(seed["block_sizes"] != seed["num_threads"] for seed in seeds)
        assert (
            CuteThreadTileHeuristic.name not in bound.config_spec.autotuner_heuristics
        )
        # The lowering takes a lane loop over the kernel.
        assert "for lane" in _code(bound, seeds[0])


def test_a_tile_loop_inside_the_grid_takes_no_thread_tile() -> None:
    """A thread tile gives a thread one element of the grid.  A tile loop
    inside the grid is a second level of the loop path: every thread would
    walk that loop's tile beside its element, so the kernel keeps the seeds
    it had, although no lane loop can order its update."""
    args = (
        *_vector_args(),
        torch.empty(64, dtype=torch.int32),
        torch.empty(8192, 64, dtype=torch.int32),
    )
    with cpu_render_target():
        bound = _bind(_update_beside_a_tile_loop, args)
        assert _cannot_be_ordered(bound)
        (path,) = bound.config_spec.cute_tile_loop_paths
        assert len(path) == 2
        assert _thread_tiles(bound) == []
        assert (
            CuteThreadTileHeuristic.name not in bound.config_spec.autotuner_heuristics
        )


@pytest.mark.usefixtures("seeds_by_structure")
def test_two_atomics_commute() -> None:
    """The lowering runs two atomics of one tensor in a lane loop and refuses
    an atomic beside a store of it.  Neither kernel is a pointwise one, so
    neither has seeds for the thread tiles to follow."""
    lanes = {"block_sizes": [1024], "num_threads": [256]}
    with cpu_render_target():
        bound = _bind(_two_atomics, _vector_args())
        assert not _cannot_be_ordered(bound)
        assert "for lane" in _code(bound, lanes)
        bound = _bind(_atomic_and_store, _vector_args())
        assert _cannot_be_ordered(bound)
        with pytest.raises(BackendUnsupported, match=REFUSAL):
            _code(bound, lanes)
        assert _thread_tiles(bound) == _seeds(bound) == []
