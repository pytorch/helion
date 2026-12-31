"""Starting configs of plain tile loops: packets inside, threads from there out, one
thread block for every loop of a launch (``cute_tile_packets``)."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_tile_packets import _LAYOUTS
from helion._compiler.cute.autotune.heuristics.cute_tile_packets import (
    CuteTilePacketsHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_tile_packets import _lay_out
from helion._compiler.cute.autotune.heuristics.cute_tile_packets import _loops
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True)
def _to_fp8_beside_a_copy(
    x: torch.Tensor, y: torch.Tensor, q: torch.Tensor, out: torch.Tensor
) -> None:
    """A large loop that converts rows of 512, and a small one that copies rows of 64."""
    for r, h, d in hl.tile(x.shape):
        q[r, h, d] = x[r, h, d].to(torch.float8_e4m3fn)
    for r, h, d in hl.tile(y.shape):
        out[r, h, d] = y[r, h, d]


@helion.kernel(backend="cute", static_shapes=True)
def _row_sums(x: torch.Tensor, out: torch.Tensor) -> None:
    for r in hl.tile(x.size(0)):
        out[r] = x[r, :].sum(-1)


@helion.kernel(backend="cute", static_shapes=True)
def _two_copies(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, copied: torch.Tensor
) -> None:
    """The second loop has one axis, whose threads are on the block's first one."""
    for r, c in hl.tile(x.shape):
        out[r, c] = x[r, c]
    for i in hl.tile(y.size(0)):
        copied[i] = y[i]


@helion.kernel(backend="cute", static_shapes=True)
def _row_sums_beside_a_copy(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, copied: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        out[r] = x[r, :].sum(-1)
    for a, b in hl.tile(y.shape):
        copied[a, b] = y[a, b]


@helion.kernel(backend="cute", static_shapes=True)
def _stored_twice(x: torch.Tensor, first: torch.Tensor, second: torch.Tensor) -> None:
    for r, c in hl.tile(x.shape):
        first[r, c] = x[r, c]
        second[r, c] = x[r, c]


@helion.kernel(backend="cute", static_shapes=True)
def _in_place(x: torch.Tensor) -> None:
    for r, c in hl.tile(x.shape):
        x[r, c] = x[r, c] * 2


@helion.kernel(backend="cute", static_shapes=True)
def _in_place_of_the_other(x: torch.Tensor) -> None:
    for r, c in hl.tile(x.shape):
        x[r, c] = x[c, r]


@helion.kernel(backend="cute", static_shapes=True)
def _to_two_columns(x: torch.Tensor, out: torch.Tensor) -> None:
    for r, c in hl.tile(x.shape):
        out[r, c, 0] = x[r, c]
        out[r, c, 1] = -x[r, c]


@helion.kernel(backend="cute", static_shapes=True)
def _to_even_and_odd(x: torch.Tensor, out: torch.Tensor) -> None:
    for r, c in hl.tile(x.shape):
        out[r, c.index * 2] = x[r, c]
        out[r, c.index * 2 + 1] = -x[r, c]


@helion.kernel(backend="cute", static_shapes=True)
def _to_neighbors(x: torch.Tensor, out: torch.Tensor) -> None:
    for r, c in hl.tile(x.shape):
        out[r, c] = x[r, c]
        out[r, c.index + 1] = -x[r, c]


@helion.kernel(backend="cute", static_shapes=True)
def _in_steps(x: torch.Tensor, out: torch.Tensor) -> None:
    """One store, which writes an element for up to four others."""
    for r, c in hl.tile(x.shape):
        for step in range(4):
            out[r, c.index + step] = x[r, c] * step


@helion.kernel(backend="cute", static_shapes=True)
def _sum_of_neighbors(x: torch.Tensor, out: torch.Tensor) -> None:
    for r, c in hl.tile(out.shape):
        total = x[r, c]
        for step in range(1, 4):
            total = total + x[r, c.index + step]
        out[r, c] = total


@helion.kernel(backend="cute", static_shapes=True)
def _to_halves(
    x: torch.Tensor, y: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> None:
    for r, c in hl.tile(x.shape):
        left[r, c] = x[r, c]
    for r, c in hl.tile(y.shape):
        right[r, c] = y[r, c]


@helion.kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _copy_of_a_view(buffer: torch.Tensor) -> torch.Tensor:
    view = buffer.as_strided((256, 64), (64, 1), 5)
    out = torch.empty_like(view)
    for r, c in hl.tile(view.shape):
        out[r, c] = view[r, c]
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _add_to_a_view(buffer: torch.Tensor) -> torch.Tensor:
    view = buffer.as_strided((256, 64), (64, 1), 5)
    for r, c in hl.tile(view.shape):
        hl.atomic_add(view, [r, c], 1.0)
    return buffer


@helion.kernel(backend="cute", static_shapes=True)
def _in_tiles_of_four(x: torch.Tensor, out: torch.Tensor) -> None:
    columns = hl.register_block_size(4)
    for r, c in hl.tile(x.shape, block_size=[None, columns]):
        out[r, c] = x[r, c]


@helion.kernel(backend="cute", static_shapes=True)
def _in_fixed_tiles(x: torch.Tensor, out: torch.Tensor) -> None:
    for a, b in hl.tile([x.size(0), x.size(1)], block_size=[2, 2]):
        for c in hl.tile(x.size(2)):
            out[a, b, c] = x[a, b, c]


@helion.kernel(backend="cute", static_shapes=True)
def _two_copies_in_tiles_of_one_size(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, copied: torch.Tensor
) -> None:
    columns = hl.register_block_size(128)
    for r, c in hl.tile(x.shape, block_size=[None, columns]):
        out[r, c] = x[r, c]
    for c in hl.tile(y.size(0), block_size=columns):
        copied[c] = y[c]


@helion.kernel(backend="cute", static_shapes=True)
def _two_loops_with_tiles_of_one_size(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, copied: torch.Tensor
) -> None:
    columns = hl.register_block_size(128)
    for r in hl.tile(x.size(0)):
        for c in hl.tile(x.size(1), block_size=columns):
            out[r, c] = x[r, c]
    for r in hl.tile(y.size(0)):
        for c in hl.tile(y.size(1), block_size=columns):
            copied[r, c] = y[r, c]


@helion.kernel(backend="cute", static_shapes=True)
def _counts_beside_a_copy_in_tiles_of_one_size(
    x: torch.Tensor, y: torch.Tensor, counts: torch.Tensor, copied: torch.Tensor
) -> None:
    """No load or store of the first loop names an axis."""
    columns = hl.register_block_size(1024)
    for r in hl.tile(x.size(0)):
        for c in hl.tile(x.size(1), block_size=columns):
            hl.atomic_add(counts, [r, c], 1.0)
    for r in hl.tile(y.size(0)):
        for c in hl.tile(y.size(1), block_size=columns):
            copied[r, c] = y[r, c]


@helion.kernel(backend="cute", static_shapes=True)
def _two_copies_of_any_rank(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, copied: torch.Tensor
) -> None:
    for tile in hl.tile(x.shape):
        out[tile] = x[tile]
    for tile in hl.tile(y.shape):
        copied[tile] = y[tile]


@helion.kernel(backend="cute", static_shapes=True)
def _transposed(x: torch.Tensor, out: torch.Tensor) -> None:
    """The contiguous axis is the first one that the loop names."""
    for d, h in hl.tile([x.size(1), x.size(0)]):
        out[h, d] = x[h, d] + 1


@helion.kernel(backend="cute", static_shapes=True)
def _to_the_next_column(x: torch.Tensor) -> None:
    """The columns are a range, which the tile's axes do not name."""
    for r in hl.tile(x.size(0)):
        columns = hl.arange(x.size(1) - 1)
        x[r, columns + 1] = x[r, columns]


@helion.kernel(backend="cute", static_shapes=True)
def _from_the_last_column(x: torch.Tensor) -> None:
    """Every other column, the last one among them where their number is odd."""
    for r, c in hl.tile([x.size(0), (x.size(1) + 1) // 2]):
        x[r, c.index * 2] = x[r, -1][:, None] + 1


@helion.kernel(backend="cute", static_shapes=True)
def _pairs_of_a_table(
    table: torch.Tensor, place: torch.Tensor, out: torch.Tensor
) -> None:
    for t in hl.tile(place.size(0)):
        out[t, :] = table[torch.stack([place[t], place[t] + 1], 1)]


@helion.kernel(backend="cute", static_shapes=True)
def _two_row_sums(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> None:
    for r in hl.tile(x.size(0)):
        out[r] = x[r, :].sum(-1)
    for r in hl.tile(y.size(0)):
        other[r] = y[r, :].sum(-1)


@helion.kernel(backend="cute", static_shapes=True)
def _tiles_in_a_tile(x: torch.Tensor, out: torch.Tensor) -> None:
    for a, b in hl.tile([x.size(0), x.size(1)]):
        for c in hl.tile(x.size(2)):
            out[a, b, c] = x[a, b, c]


@helion.kernel(backend="cute", static_shapes=True)
def _times_a_tunable(x: torch.Tensor, out: torch.Tensor, own: hl.constexpr) -> None:
    factor = hl.register_tunable("factor", own)
    for i in hl.tile(x.size(0)):
        out[i] = x[i] * factor


@helion.kernel(backend="cute", static_shapes=True)
def _product(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for m, n in hl.tile(out.shape):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = hl.dot(x[m, k], y[k, n], acc=acc)
        out[m, n] = acc


@helion.kernel(backend="cute", static_shapes=True)
def _ragged_copy(
    x: torch.Tensor, starts: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Lists of unequal length: the second axis has no size of its own."""
    for c in hl.grid(starts.size(0) - 1):
        for i in hl.tile(starts[c], starts[c + 1]):
            out[i] = x[i] * 2
    return out


def _seeds(bound: BoundKernel) -> list[helion.Config]:
    """This heuristic's seeds.  They stand behind the kernel's other seeds, where those
    are few.  (No kernel here stores a row several times, which gets one seed more,
    behind these: ``test_cute_repeated_rows.py``.)"""
    assert bound.host_function is not None
    with bound.env:
        found = CuteTilePacketsHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    spec = bound.config_spec
    own = spec.cute_tile_packet_seeds
    others = [seed for seed in spec.compiler_seed_configs if seed not in own]
    few = len(others) < CuteTilePacketsHeuristic.ENOUGH_SEEDS
    assert own == ([seed for seed in found if seed not in others] if few else [])
    assert spec.compiler_seed_configs == [*others, *own]
    assert (CuteTilePacketsHeuristic.name in spec.autotuner_heuristics) == bool(own)
    return found


def _axes(
    bound: BoundKernel, seed: helion.Config
) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
    """Tiles, threads and packet widths of a seed, by axis."""
    spec = bound.config_spec
    widths = cast("list[int]", seed.config["cute_vector_widths"])
    return (
        dict(zip(spec.block_sizes.valid_block_ids(), seed.block_sizes, strict=True)),
        dict(zip(spec.num_threads.valid_block_ids(), seed.num_threads, strict=True)),
        dict(zip(spec.cute_vector_widths.valid_block_ids(), widths, strict=True)),
    )


def test_loops_of_a_launch_have_one_thread_block() -> None:
    bf16 = torch.bfloat16
    x = torch.empty(256, 128, 512, dtype=bf16)
    y = torch.empty(256, 128, 64, dtype=bf16)
    args = (x, y, torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.empty_like(y))
    bound = cpu_bind(_to_fp8_beside_a_copy, args)
    seeds = _seeds(bound)
    # 128 threads that move 32 bytes each in the first loop: 32 packets of 16
    # elements in a row of 512, for four rows.  The second loop runs on the same
    # block of 32 x 4 threads.  It puts the four on its rows of 64, a whole packet
    # for each, and the 32 on 32 rows.
    first = seeds[0]
    assert first.block_sizes == [1, 4, 512, 1, 32, 64]
    assert first.num_threads == [1, 4, 32, 1, 32, 4]
    assert first.config["cute_vector_widths"] == [1, 1, 16, 1, 1, 16]
    assert first.config["loop_orders"] == [[2, 1, 0], [1, 2, 0]]
    code = bound.to_code(bound.config_spec.normalized_config(first))
    assert "block=(32, 4, 1)" in code
    assert code.count("ir.VectorType.get([16]") == 2  # a packet load in each loop
    for seed in seeds:
        orders = cast("list[list[int]]", seed.config["loop_orders"])
        blocks = [
            [threads[index] for index in order if threads[index] > 1]
            for threads, order in zip(
                (seed.num_threads[:3], seed.num_threads[3:]), orders, strict=True
            )
        ]
        # The second loop has the block's axes in the block's order.  (An axis of 64
        # or 128 elements may have no room for all threads of one.)
        assert len(blocks[1]) <= len(blocks[0])
        assert all(b <= a for a, b in zip(*blocks, strict=False))


def test_packets_are_on_the_contiguous_axis_and_blocks_follow_it() -> None:
    args = (torch.empty(4096, 256), torch.empty(4096, 256))
    bound = cpu_bind(_transposed, args)
    contiguous, rows = bound.config_spec.num_threads.valid_block_ids()
    for seed in _seeds(bound):
        tiles, threads, widths = _axes(bound, seed)
        assert widths[contiguous] > 1 and widths[rows] == 1
        assert tiles[contiguous] % (threads[contiguous] * widths[contiguous]) == 0
        assert tiles[rows] >= threads[rows]
        assert seed.config["loop_orders"] == [[0, 1]]
        # A thread that has several rows loads them by packets too.
        assert (seed.config.get("cute_vloop_sink") is True) == (
            tiles[rows] > threads[rows]
        )


def test_an_axis_of_one_element_is_not_the_contiguous_one() -> None:
    bound = cpu_bind(_transposed, (torch.empty(4096, 1), torch.empty(4096, 1)))
    one, rows = bound.config_spec.num_threads.valid_block_ids()
    for seed in _seeds(bound):
        tiles, threads, widths = _axes(bound, seed)
        assert (tiles[one], threads[one], widths[one]) == (1, 1, 1)
        assert widths[rows] > 1


def test_a_packet_of_bytes_has_at_most_16() -> None:
    args = tuple(torch.empty(4096, 256, dtype=torch.uint8) for _ in range(2))
    bound = cpu_bind(_transposed, args)
    seeds = _seeds(bound)
    assert seeds
    for seed in seeds:
        assert max(cast("list[int]", seed.config["cute_vector_widths"])) <= 16
        bound.config_spec.normalized_config(seed)


def test_a_ragged_axis_goes_by_its_hint() -> None:
    starts = torch.tensor([0, 700, 1000, 4096])
    bound = cpu_bind(_ragged_copy, (torch.empty(4096), starts, torch.empty(4096)))
    first, *others = map(bound.config_spec.normalized_config, _seeds(bound))
    assert others
    assert "block=(" in bound.to_code(first)


def _block(bound: BoundKernel, seed: helion.Config) -> tuple[int, ...]:
    code = bound.to_code(bound.config_spec.normalized_config(seed))
    (dims,) = {*re.findall(r"block=\((\d+), (\d+), (\d+)\)", code)}
    return tuple(map(int, dims))


def test_a_loop_of_one_axis_runs_on_the_first_one_of_the_block() -> None:
    x, y = torch.empty(1024, 16), torch.empty(128)
    args = (x, y, torch.empty_like(x), torch.empty_like(y))
    bound = cpu_bind(_two_copies, args)
    seeds = _seeds(bound)
    for seed in seeds:
        rows, columns, single = seed.num_threads
        orders = cast("list[list[int]]", seed.config["loop_orders"])
        block = [n for index in orders[0] if (n := (rows, columns)[index]) > 1]
        assert single == min(block[0], 128)
    assert _block(bound, seeds[0]) == (2, 64, 1)


def test_a_reduction_keeps_its_thread_axis_in_every_loop() -> None:
    x, y = torch.empty(8192, 1024), torch.empty(256, 256)
    args = (x, y, torch.empty(8192), torch.empty_like(y))
    bound = cpu_bind(_row_sums_beside_a_copy, args)
    (inner,) = bound.config_spec.reduction_loops.valid_block_ids()
    seeds = _seeds(bound)
    for seed in seeds:
        _tiles, threads, _widths = _axes(bound, seed)
        reduced = threads.pop(inner)
        rows, *copy = threads.values()
        # The copy has the axes behind the reduction's, which are the rows'.
        assert reduced >= 8 and sorted(copy) == [1, rows]
    assert _block(bound, seeds[0]) == (128, 1, 1)
    # 256 threads that move four packets of 8 bytes each.
    assert _block(bound, seeds[5]) == (128, 2, 1)


def test_a_block_that_no_launch_takes_is_no_seed() -> None:
    """The third axis of a block has at most 64 threads: 512 of them would be 2 x 2 x 128
    in this kernel, where the other seven layouts fit."""
    x = torch.empty(128, 2, 32)
    args = (x, x, torch.empty_like(x), torch.empty_like(x))
    bound = cpu_bind(_two_copies_of_any_rank, args)
    seeds = _seeds(bound)
    assert len(seeds) == len(_LAYOUTS) - 1
    assert max(max(seed.num_threads) for seed in seeds) == 64


@pytest.mark.parametrize(
    ("kernel", "shapes"),
    [
        # (An axis of one element takes none of the block's.)
        (_two_copies_of_any_rank, ((1024, 16), (1, 128), (1024, 16), (1, 128))),
        (_tiles_in_a_tile, ((64, 16, 64), (64, 16, 64))),
        (_row_sums_beside_a_copy, ((8192, 64), (256, 256), (8192,), (256, 256))),
    ],
)
def test_a_launch_has_the_block_that_its_seed_lays_out(
    kernel: Kernel, shapes: tuple[tuple[int, ...], ...]
) -> None:
    bound = cpu_bind(kernel, tuple(map(torch.empty, shapes)))
    grid = bound.config_spec.kernel_grid_fact
    assert grid is not None
    with bound.env:
        loops = _loops(bound.env, grid)
    packed = {*bound.config_spec.cute_vector_widths.valid_block_ids()}
    threads, packet, packets = _LAYOUTS[0]
    layout = _lay_out(loops, packed, threads=threads, packet=packet, packets=packets)
    assert layout is not None
    assert _block(bound, _seeds(bound)[0]) == (*layout.block, 1, 1)[:3]


def test_a_kernel_with_two_reductions_has_no_seeds() -> None:
    """Each of them has a thread axis of its own, in every loop."""
    x, y = torch.empty(8192, 64), torch.empty(8192, 32)
    bound = cpu_bind(_two_row_sums, (x, y, torch.empty(8192), torch.empty(8192)))
    assert not _seeds(bound)


@pytest.mark.parametrize(
    ("kernel", "shapes"),
    [
        (_in_fixed_tiles, ((2, 2, 2047),)),
        (_two_copies_in_tiles_of_one_size, ((1024, 128), (128,))),
        (_two_loops_with_tiles_of_one_size, ((1024, 128), (512, 128))),
        (_counts_beside_a_copy_in_tiles_of_one_size, ((1024, 1024), (1, 1024))),
    ],
)
def test_a_tile_axis_of_no_option_or_of_two_loops_takes_no_seeds(
    kernel: Kernel, shapes: tuple[tuple[int, ...], ...]
) -> None:
    """A fixed tile has a thread axis that no option of the config names, and a block
    size that two loops share has its threads in both of them."""
    args = tuple(map(torch.empty, shapes))
    assert not _seeds(cpu_bind(kernel, (*args, *map(torch.empty_like, args))))


def test_a_loop_of_ten_axes_binds_at_once() -> None:
    """A loop has 720 ways to take three thread axes, and ten axes 3,628,800 orders."""
    x, y = torch.empty([4] * 10), torch.empty([2] * 10)
    args = (x, y, torch.empty_like(x), torch.empty_like(y))
    seeds = _seeds(cpu_bind(_two_copies_of_any_rank, args))
    assert seeds
    for seed in seeds:
        assert all(threads <= 4 for threads in seed.num_threads[:10])
        assert all(threads <= 2 for threads in seed.num_threads[10:])


def test_a_tile_keeps_the_range_that_the_kernel_gives_it() -> None:
    args = torch.empty(4096, 256), torch.empty(4096, 256)
    bound = cpu_bind(_in_tiles_of_four, args)
    columns, rows = bound.config_spec.num_threads.valid_block_ids()
    seeds = _seeds(bound)
    assert seeds
    for seed in seeds:
        tiles, threads, widths = _axes(bound, seed)
        assert tiles[columns] <= 4 and tiles[rows] >= threads[rows] >= 8
        assert tiles[columns] % (threads[columns] * widths[columns]) == 0


def test_a_store_that_may_reach_another_element_takes_no_seed() -> None:
    """A thread that has several elements loads and stores one after the other
    (KNOWN_GAPS.md, cute-lane-loop-runs-accesses-lane-by-lane): no seed gives it several
    where a store may land on what a later one loads, or stores first."""
    x, out = torch.empty(4096, 256), torch.empty(4096, 256)
    buffer = torch.empty(4096, 257)
    left, right = buffer[:, :-1], buffer[:, 1:]
    assert _seeds(cpu_bind(_transposed, (x, out)))
    for args in ((left, right), (x, x)):
        assert not _seeds(cpu_bind(_transposed, args))
    assert _seeds(cpu_bind(_stored_twice, (x, out, left)))
    assert not _seeds(cpu_bind(_stored_twice, (x, left, right)))


# Nine cases: in each of them two accesses name their places in another way.
@pytest.mark.parametrize(
    ("kernel", "shapes", "seeded"),
    [
        # The same place, and that of the mirrored lane.
        (_in_place, ((256, 256),), True),
        (_in_place_of_the_other, ((256, 256),), False),
        # Apart by a literal of an axis without lanes, and by a stride with an offset.
        (_to_two_columns, ((256, 256), (256, 256, 2)), True),
        (_to_even_and_odd, ((256, 256), (256, 512)), True),
        # An offset that the next lane reaches: two stores of a tile, and a load and a
        # store of a range.
        (_to_neighbors, ((256, 256), (256, 257)), False),
        (_to_the_next_column, ((256, 256),), False),
        # A place counted from the end (the last of 7 columns is column 6).
        (_from_the_last_column, ((4096, 7),), False),
        # One store in four steps, of which one lane's reach the places of the next.
        (_in_steps, ((256, 256), (256, 259)), False),
        # Loads alone.
        (_sum_of_neighbors, ((256, 259), (256, 256)), True),
    ],
)
def test_a_lane_that_meets_only_itself_keeps_the_seeds(
    kernel: Kernel, shapes: tuple[tuple[int, ...], ...], seeded: bool
) -> None:
    """Of two places in one tensor, by what their subscripts say."""
    bound = cpu_bind(kernel, tuple(map(torch.empty, shapes)))
    assert bool(_seeds(bound)) == seeded


def test_elements_that_share_an_address_take_no_seed() -> None:
    """The second of a column's two places is the first one of the next column."""
    x, out = torch.empty(512, 4), torch.empty(512, 5)
    assert _seeds(cpu_bind(_to_two_columns, (x, torch.empty(512, 4, 2))))
    assert not _seeds(cpu_bind(_to_two_columns, (x, out.unfold(1, 2, 1))))


def test_a_view_that_the_wrapper_places_takes_no_seed() -> None:
    """The proof of a packet's base may place such a view elsewhere (KNOWN_GAPS.md,
    cute-packet-base-proof-places-views-on-the-stand-in), and the kernel may have no
    other packets.  A cache of AOT bundles ranks the seeds of the others again."""
    for kernel in (_copy_of_a_view, _add_to_a_view):
        assert not _seeds(cpu_bind(kernel, (torch.empty(256 * 64 + 5),)))
    bound = cpu_bind(_transposed, (torch.empty(256, 64), torch.empty(256, 64)))
    # (The ranking of the bind says so, before ``_seeds`` asks the rule itself.)
    assert bound.config_spec.compiler_seed_configs
    assert bound.config_spec.seeds_rest_on_addresses
    assert _seeds(bound)


def test_an_index_of_several_tensors_is_read_as_it_is() -> None:
    place = torch.empty(4096, dtype=torch.int64)
    args = torch.empty(8192), place, torch.empty(4096, 2)
    assert _seeds(cpu_bind(_pairs_of_a_table, args))


def test_loops_that_store_side_by_side_in_one_buffer_have_seeds() -> None:
    """A thread finishes the lanes of one loop before those of the next one."""
    x, buffer = torch.empty(4096, 256), torch.empty(4096, 512)
    args = (x, torch.empty_like(x), buffer[:, :256], buffer[:, 256:])
    assert _seeds(cpu_bind(_to_halves, args))


@pytest.mark.parametrize("shape", [(4096, 256), (4096, 16), (64, 2), (3, 5000)])
def test_the_seeds_leave_the_search_as_it_is(shape: tuple[int, int]) -> None:
    """``autotune_multi`` takes shapes together that have one search space, and a seed
    with lanes of the rows inside its packets fits only some of these."""
    args = torch.empty(shape), torch.empty(shape)
    bound = cpu_bind(_transposed, args)
    assert _seeds(bound)
    with patch.object(CuteTilePacketsHeuristic, "get_seed_configs", return_value=[]):
        without = cpu_bind(_transposed, args).config_spec
    spec = bound.config_spec
    assert spec.structural_fingerprint() == without.structural_fingerprint()
    assert spec.default_config() == without.default_config()


def test_a_row_that_the_threads_reduce_is_the_inner_axis() -> None:
    bound = cpu_bind(_row_sums, (torch.empty(4096, 256), torch.empty(4096)))
    (inner,) = bound.config_spec.reduction_loops.valid_block_ids()
    seeds = _seeds(bound)
    assert seeds
    for seed in seeds:
        _tiles, threads, widths = _axes(bound, seed)
        assert threads[inner] >= 8 and widths[inner] > 1
        assert all(width == 1 for axis, width in widths.items() if axis != inner)


def test_a_tunable_that_is_a_nan_with_a_sign_keeps_the_seeds() -> None:
    """The compiler keeps seeds as text (``CoverageWitness``): that of a NaN has its bits."""
    x = torch.empty(37)
    for value in (math.nan, -math.nan):
        args = (x, torch.empty_like(x), hl.constexpr(EnumFragment((value,))))
        assert _seeds(cpu_bind(_times_a_tunable, args))


def test_a_matrix_product_has_seeds_of_its_own() -> None:
    x = torch.empty(256, 256)
    assert not _seeds(cpu_bind(_product, (x, x, x)))
