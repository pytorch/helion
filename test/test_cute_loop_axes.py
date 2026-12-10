"""The loops of a CuTe kernel as its search surface names them for
``HeuristicSearch`` (``cute_loop_axes``), and the lane loops the code
generator makes of them: bound and rendered on CPU."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristic_search_policy import cute_heuristic_policy
from helion._compiler.cute.autotune.loop_axes import folded_row_widths
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner.benchmarking import times_replay_bursts
from helion.autotuner.heuristic_policy import LoopAxis
import helion.language as hl
from helion.runtime.config import Config

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True)
def row_sums(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile in hl.tile(m):
        out[tile] = x[tile, :].sum(-1)
    return out


@helion.kernel(static_shapes=True)
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.shape):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(static_shapes=True)
def row_sums_of_fixed_tiles(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile in hl.tile(m, block_size=32):
        out[tile] = x[tile, :].sum(-1)
    return out


@helion.kernel(static_shapes=True)
def tiles_beside_a_row_sum(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    out_x = torch.empty_like(x)
    out_y = torch.empty_like(y)
    out_z = torch.empty([z.size(0)], dtype=z.dtype, device=z.device)
    for row in hl.grid(x.size(0)):
        for a, b in hl.tile([x.size(1), x.size(2)]):
            out_x[row, a, b] = x[row, a, b] + 1
        for c, d in hl.tile([y.size(1), y.size(2)]):
            out_y[row, c, d] = y[row, c, d] * 2
        out_z[row] = z[row, :].sum()
    return out_x, out_y, out_z


@helion.kernel(static_shapes=True)
def add_fixed_columns(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    for tile in hl.tile([m, n], block_size=[None, 8]):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(static_shapes=True)
def add_columns_registered_first(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    columns = hl.register_block_size(n)
    rows = hl.register_block_size(m)
    out = torch.empty_like(x)
    for tile in hl.tile([m, n], block_size=[rows, columns]):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(static_shapes=True)
def two_loops(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.empty_like(x)
    b = torch.empty_like(y)
    for tile in hl.tile(x.shape):
        a[tile] = x[tile] + 1
    for tile in hl.tile(y.shape):
        b[tile] = y[tile] * 2
    return a, b


@helion.kernel(static_shapes=True)
def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@pytest.fixture(scope="module")
def cpu() -> Iterator[None]:
    with cpu_target():
        yield


def axes(spec: ConfigSpec) -> tuple[LoopAxis, ...]:
    return spec.search_surface.heuristic_search_policy(spec).axes


def test_a_tile_and_a_rolled_reduction_are_axes_by_block(cpu: None) -> None:
    """The thread counts list the tile block first and the widths the
    reduction row: an axis takes each of its knobs by block id."""
    spec = cpu_bind(row_sums, (torch.zeros([8, 200]),)).config_spec
    (tile,) = spec.block_sizes.valid_block_ids()
    (row,) = spec.reduction_loops.valid_block_ids()
    assert [item.block_id for item in spec.num_threads] == [tile, row]
    assert [item.block_id for item in spec.cute_vector_widths] == [row, tile]
    assert axes(spec) == (
        LoopAxis(
            threads=("num_threads", 0),
            size=("block_sizes", 0),
            width=("cute_vector_widths", 1),
        ),
        # A chunk of 200 elements or more is the whole row, which runs
        # padded to 256. Its threads share a block with the tile's, and
        # with every tile a block packs. (Held whole it is masked, and
        # reads no width: nothing folds.)
        LoopAxis(
            threads=("num_threads", 1),
            size=("reduction_loops", 0),
            width=("cute_vector_widths", 0),
            extent=256,
            thread_limit=1024,
            thread_factors=(("cute_tiles_per_block", None),),
        ),
    )
    # the rest of the policy is the measured one
    policy = spec.search_surface.heuristic_search_policy(spec)
    assert dataclasses.replace(policy, axes=()) == cute_heuristic_policy(
        bursts=times_replay_bursts()
    )


def test_a_flattened_tile_loop_merges_its_blocks(cpu: None) -> None:
    args = (torch.zeros([8, 64]), torch.zeros([8, 64]))
    spec = cpu_bind(add, args).config_spec
    assert [axis.merged for axis in axes(spec)] == [("flatten_loops", 0)] * 2
    assert [axis.size for axis in axes(spec)] == [
        ("block_sizes", 0),
        ("block_sizes", 1),
    ]
    assert [axis.merged_width for axis in axes(spec)] == [("cute_vector_widths", 1)] * 2
    # Beside another root loop the planner lays a loop out N-D whatever its
    # ``flatten_loops`` entry: one lane loop per block.
    spec = cpu_bind(two_loops, args).config_spec
    assert len(spec.flatten_loops) == 2
    assert [axis.merged for axis in axes(spec)] == [None] * 4
    assert [axis.merged_width for axis in axes(spec)] == [None] * 4


def test_a_kernel_with_a_matmul_has_no_axes(cpu: None) -> None:
    """Its tiles have thread counts to search, but their layout is the
    MMA's: the search steps none of them."""
    args = (torch.zeros([64, 64]), torch.zeros([64, 64]))
    spec = cpu_bind(matmul, args).config_spec
    assert spec.matmul_facts
    assert len(spec.num_threads) == 3
    assert axes(spec) == ()


@pytest.fixture(scope="module")
def long_rows(cpu: None) -> BoundKernel:
    """64 rows of 4096 elements, bound once for the rendering tests."""
    return cpu_bind(row_sums, (torch.zeros([64, 4096], dtype=torch.bfloat16),))


def rendered(bound: BoundKernel, **knobs: object) -> str:
    """The source of the first seed (the default config of a kernel without
    seeds) with ``knobs``, which the config repair leaves as they are."""
    generation = bound.config_spec.create_config_generation()
    seeds = generation.seed_flat_config_pairs()
    seed = seeds[0][1] if seeds else bound.config_spec.default_config()
    pair = generation.transfer_seed(Config.from_dict({**seed.config, **knobs}))
    assert pair is not None
    assert {key: pair[1].config[key] for key in knobs} == knobs
    return bound.to_triton_code(pair[1])


def test_a_width_the_lane_loop_does_not_have_renders_the_scalar_loop(
    long_rows: BoundKernel,
) -> None:
    """What the axes stand for in generated code: a rolled row's lane loop
    is its chunk over its threads, automatic threads are one per element up
    to 1024, and a width that does not divide the lane loop is dropped, so
    such a config is the scalar one under another name."""
    bound = long_rows
    (axis,) = [a for a in axes(bound.config_spec) if a.extent]
    assert axis.extent == 4096

    def row(threads: int, width: int, chunk: int = 256) -> str:
        return rendered(
            bound,
            block_sizes=[1],
            num_threads=[1, threads],
            reduction_loops=[chunk],
            cute_vector_widths=[width, 1],
        )

    # 256 elements on 64 threads: a lane loop of four
    scalar = row(64, 1)
    assert row(64, 4) != scalar
    assert row(64, 8) == scalar
    # 4096 elements on automatic threads: 1024 of them, a lane loop of four
    scalar = row(0, 1, chunk=4096)
    assert row(0, 4, chunk=4096) != scalar
    assert row(0, 8, chunk=4096) == scalar


def test_a_row_runs_on_the_threads_the_tile_leaves_it(long_rows: BoundKernel) -> None:
    """Why a row's axis has a ``thread_limit``: beside 32 tile threads a row
    runs on 32 of a block's 1024, whatever its config asks for above that,
    and the config keeps what it asked for (``rendered`` checks that). So
    512 threads are the code of 256, and of 32, and the lane loop of a chunk
    of 1024 has 32 elements, not the two or four the config reads as: it
    takes a width of 16."""
    (axis,) = [a for a in axes(long_rows.config_spec) if a.extent]
    assert axis.thread_limit == 1024

    def row(threads: int, width: int) -> str:
        return rendered(
            long_rows,
            block_sizes=[32],
            num_threads=[32, threads],
            reduction_loops=[1024],
            cute_vector_widths=[width, 1],
        )

    wide = row(512, 16)
    assert wide != row(512, 1)
    assert wide != row(512, 2)
    assert wide == row(256, 16)
    assert wide == row(32, 16)


def test_a_flattened_loop_reads_its_lanes_at_the_last_blocks_width(
    cpu: None,
) -> None:
    bound = cpu_bind(add, (torch.zeros([8, 64]), torch.zeros([8, 64])))

    def tile(widths: list[int]) -> str:
        # 4 x 64 elements on 4 x 8 threads: a lane loop of eight
        return rendered(
            bound,
            block_sizes=[4, 64],
            num_threads=[4, 8],
            flatten_loops=[True],
            cute_vector_widths=widths,
        )

    scalar = tile([1, 1])
    assert tile([1, 8]) != scalar
    assert tile([8, 1]) == scalar
    assert tile([1, 16]) == scalar


def test_a_flattened_loop_names_the_width_of_its_last_block(cpu: None) -> None:
    """The last block of a flattened loop need not be its last axis: the
    thread counts list the blocks by id, which is the order they were
    registered in, and a block with a fixed size has a width and no thread
    count. The axes name the width the code reads either way."""
    args = (torch.zeros([64, 64]), torch.zeros([64, 64]))
    # block ids: the columns 0, the rows 1; the loop takes the rows first
    bound = cpu_bind(add_columns_registered_first, args)
    spec = bound.config_spec
    assert [tuple(loop.block_ids) for loop in spec.flatten_loops] == [(1, 0)]
    assert [axis.threads for axis in axes(spec)] == [
        ("num_threads", 0),
        ("num_threads", 1),
    ]
    assert [axis.merged_width for axis in axes(spec)] == [("cute_vector_widths", 0)] * 2

    def tile(widths: list[int]) -> str:
        # 4 x 64 elements on 4 x 8 threads: a lane loop of eight
        return rendered(
            bound,
            block_sizes=[64, 4],
            num_threads=[8, 4],
            flatten_loops=[True],
            cute_vector_widths=widths,
        )

    scalar = tile([1, 1])
    assert tile([8, 1]) != scalar
    assert tile([1, 8]) == scalar

    # a fixed last block: the one axis is the rows', the width the columns'
    bound = cpu_bind(add_fixed_columns, args)
    spec = bound.config_spec
    assert [item.block_id for item in spec.num_threads] == [0]
    assert [item.block_id for item in spec.cute_vector_widths] == [0, 1]
    (axis,) = axes(spec)
    assert axis.width == ("cute_vector_widths", 0)
    assert axis.merged == ("flatten_loops", 0)
    assert axis.merged_width == ("cute_vector_widths", 1)

    def rows(widths: list[int]) -> str:
        # 8 x 8 elements on 4 x 8 threads: a lane loop of two
        return rendered(
            bound,
            block_sizes=[8],
            num_threads=[4],
            flatten_loops=[True],
            cute_vector_widths=widths,
        )

    scalar = rows([1, 1])
    assert rows([1, 2]) != scalar
    assert rows([2, 1]) == scalar


def test_a_row_beside_a_fixed_tile_shares_what_the_tile_leaves(cpu: None) -> None:
    """A tile with a fixed block size has no thread count, so it is no
    axis, and runs on a thread per element all the same: the row's limit is
    what it leaves of a block. Beside 32 tile threads a chunk of 1024 on
    512 threads runs on 32, and reads a width of 16."""
    bound = cpu_bind(
        row_sums_of_fixed_tiles, (torch.zeros([64, 4096], dtype=torch.bfloat16),)
    )
    (axis,) = axes(bound.config_spec)
    assert axis.extent == 4096
    assert axis.thread_limit == 32

    def row(threads: int, width: int) -> str:
        return rendered(
            bound,
            num_threads=[threads],
            reduction_loops=[1024],
            cute_vector_widths=[width, 1],
        )

    wide = row(512, 16)
    assert wide != row(512, 2)
    assert wide == row(32, 16)


def test_a_row_beside_packed_tiles_shares_what_they_leave(cpu: None) -> None:
    """A block that packs grid tiles runs each on threads of its own
    (``cute_tiles_per_block``): beside eight of them a chunk of 1024 on 512
    threads runs on 128, and reads a width of 8. The row's axis names the
    knob, which the search multiplies into the threads the loops ask for."""
    bound = cpu_bind(
        tiles_beside_a_row_sum,
        (
            torch.zeros([64, 2, 16]),
            torch.zeros([64, 16, 2]),
            torch.zeros([64, 4096], dtype=torch.bfloat16),
        ),
    )
    (axis,) = [a for a in axes(bound.config_spec) if a.extent]
    assert axis.thread_limit == 1024
    assert axis.thread_factors == (("cute_tiles_per_block", None),)
    identities = (
        bound.config_spec.create_config_generation()._flat_coordinate_identities()
    )
    assert ("cute_tiles_per_block", None) in identities

    def row(threads: int, width: int) -> str:
        return rendered(
            bound,
            block_sizes=[1, 1, 1, 1],
            num_threads=[1, 1, 1, 1, threads],
            reduction_loops=[1024],
            cute_vector_widths=[width, 1, 1, 1, 1, 1],
            cute_tiles_per_block=8,
        )

    wide = row(512, 8)
    assert "block=(128, 8, 1)" in wide
    assert wide != row(512, 1)
    assert wide == row(128, 8)


def test_a_whole_row_on_more_than_a_warp_runs_on_one(cpu: None) -> None:
    """Why a row's axis names its ``folded``: a row of 256 elements that a
    config holds whole (the largest chunk, 512, stands for it) on 64 threads
    runs on them where each reads its 4 elements as one vector. With any
    other width it is the row on 32 threads, a lane loop of 8, which reads
    a width of 8, and the config keeps its 64."""
    bound = cpu_bind(row_sums, (torch.zeros([64, 256], dtype=torch.bfloat16),))
    (axis,) = [a for a in axes(bound.config_spec) if a.extent]
    assert axis.extent == 256
    assert axis.folded == (512, 32, (2, 4, 8))

    def row(threads: int, width: int, of: BoundKernel = bound) -> str:
        return rendered(
            of,
            block_sizes=[1],
            num_threads=[1, threads],
            reduction_loops=[None],
            cute_vector_widths=[width, 1],
        )

    one_warp = row(32, 8)
    assert row(64, 8) == one_warp
    assert row(64, 4) != one_warp
    assert row(64, 4) != row(32, 4)
    assert one_warp != row(32, 1)
    # The folded row reads several vectors per thread only where each fits
    # a packet: 1024 fp32 elements on one warp are 32 a thread, read 8 at a
    # time (32 bytes) and not 16. (One vector of all 32 would be read, and
    # is no width the knob has.)
    bound = cpu_bind(row_sums, (torch.zeros([64, 1024]),))
    (axis,) = [a for a in axes(bound.config_spec) if a.extent]
    assert axis.folded == (2048, 32, (2, 4, 8, 32))
    scalar = row(128, 1, bound)
    assert row(128, 16, bound) == scalar
    assert row(128, 4, bound) != scalar
    # a scanned row reads no more than one vector per thread
    (block,) = bound.config_spec.reduction_loops.valid_block_ids()
    with patch.object(bound.config_spec, "cute_scanned_block_ids", {block}):
        assert folded_row_widths(bound.config_spec, block, 1024) == (32,)
    # A longer row on one warp has more lanes than it reads as vectors
    # (``MAX_VECTOR_ROW_LANES``), and names no fold.
    spec = cpu_bind(row_sums, (torch.zeros([64, 2048]),)).config_spec
    (axis,) = [a for a in axes(spec) if a.extent]
    assert (axis.extent, axis.folded) == (2048, None)
