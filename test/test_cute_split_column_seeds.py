"""CPU tests: the split column reduction's seeds put the column tile first in
the grid order where the grid is more CTAs than the SMs hold at once, a row
spans several column tiles and the splits read rows of their own: the CTAs
that run together are then every column tile of some splits instead of the
same column windows of every split.  Where the row loop also loads an fp64
tensor, which no packet load takes, and a seed's grid leaves SMs idle, the
seed gives each column thread one column; it keeps the sink knob, so the
search space is the same whichever seeds do.  Where the loop also reads or
writes a tensor along another axis of the grid, one more seed has threads on
that axis, on the columns and on the rows."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteSplitColumnReductionHeuristic,
)
from helion._compiler.cute.target_facts import B200
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.split_reduction_kernels import SPLIT_CONFIG
from helion._testing.split_reduction_kernels import batched_column_sum
from helion._testing.split_reduction_kernels import broadcast_sum_matmul
from helion._testing.split_reduction_kernels import split_column_sums
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("seeds_by_structure")]

_KNOB = "cute_defer_tile_reduce"
_COLUMN_FIRST = [[1, 0]]


def _bind(
    kernel: Kernel[Any], args: tuple[object, ...], num_sm: int
) -> BoundKernel[Any]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        return cpu_bind(kernel, args, num_sm=num_sm)


def _orders(bound: BoundKernel[Any]) -> list[tuple[object, object, object]]:
    """``(block_sizes, num_threads, loop_orders)`` of each compiler seed."""
    assert "cute_split_column_reduction" in bound.config_spec.autotuner_heuristics
    return [
        (
            seed.config["block_sizes"],
            seed.config["num_threads"],
            seed.config.get("loop_orders"),
        )
        for seed in bound.config_spec.compiler_seed_configs
    ]


def test_a_grid_the_sms_cannot_hold_runs_a_splits_column_tiles_together() -> None:
    # Eight splits of 256 columns: 128 one-warp CTAs of 16 columns, 64 CTAs
    # of 32 columns on a warp or on sixteen.  Two SMs hold 64 warps or 8
    # CTAs of 512 threads, so the 32-column warps are all resident at once.
    x = torch.empty(4700, 256, dtype=torch.bfloat16)
    bound = _bind(split_column_sums, (x, x, 600), 2)
    assert _orders(bound) == [
        ([1, 16, 128], [1, 2, 16], _COLUMN_FIRST),
        ([1, 32, 1024], [1, 4, 128], _COLUMN_FIRST),
        ([1, 32, 128], [1, 4, 8], None),
    ]
    spec = bound.config_spec
    # The column tile is the grid's fastest axis in the seed's code, the
    # split in the default order's.
    first = spec.compiler_seed_configs[0]
    code = bound.to_code(spec.normalized_config(first))
    assert "tile_offset_1 = pid_0 * _BLOCK_SIZE_1" in code
    assert "tile_offset_0 = pid_1" in code
    default = helion.Config.from_dict({**first.config, "loop_orders": [[0, 1]]})
    code = bound.to_code(spec.normalized_config(default))
    assert "tile_offset_0 = pid_0" in code
    assert "tile_offset_1 = pid_1 * _BLOCK_SIZE_1" in code
    # The knob the first seed defers with keeps its witness: the seed again,
    # on a carrier in its grid order.
    generation = spec.create_config_generation()
    seeds = [seed.config for _flat, seed in generation.seed_flat_config_pairs()]
    witnesses = [
        {**witness.carrier.config, _KNOB: witness.value}
        for group in spec.compiler_coverage_groups
        if group.key == _KNOB
        for witness in group.witnesses
    ]
    assert witnesses[0] == seeds[0]
    assert seeds[0]["loop_orders"] == _COLUMN_FIRST
    # The order depends on the SM count: the bound kernel is keyed on it.
    assert [
        extractor.fact for extractor in bound._compiler_seed_specialization_extractors
    ] == ["device_num_sm"]


@pytest.mark.parametrize(
    ("num_sm", "order", "keyed"),
    [(None, None, 0), (1, _COLUMN_FIRST, 1), (148, None, 148)],
)
def test_a_meta_binding_is_keyed_on_the_sm_count_its_seeds_read(
    num_sm: int | None, order: object, keyed: int
) -> None:
    # A meta tensor has no SM count unless a target model answers for it
    # (``None`` leaves ``get_num_sm`` as it is).  Without one the seeds keep
    # the default order and the bound kernel's key reads 0, as it does for a
    # CPU tensor; with one the seeds and the key follow the model's count, so
    # bindings under two models stay apart.
    x = torch.empty(
        (8, 600, 256),
        dtype=torch.bfloat16,
        device="meta",  # @ignore-device-lint
    )
    with cpu_render_target(
        dataclasses.replace(B200, num_sm=num_sm), reduction_smem_budget_bytes=232448
    ):
        bound = batched_column_sum._bind_isolated((x,))
    assert _orders(bound) == [
        ([1, 16, 128], [1, 2, 16], order),
        ([1, 32, 1024], [1, 4, 128], order),
        ([1, 32, 128], [1, 4, 8], order),
    ]
    assert bound._compiler_seed_specialization_results == (("device_num_sm", keyed),)


@pytest.mark.parametrize(
    ("num_sm", "column_first"),
    [(148, [False, False, False]), (1, [True, True, True])],
)
def test_the_grid_order_follows_the_sm_count(
    num_sm: int, column_first: list[bool]
) -> None:
    # The grids above on a B200 (which holds each of them) and on one SM.
    x = torch.empty(4700, 256, dtype=torch.bfloat16)
    orders = _orders(_bind(split_column_sums, (x, x, 600), num_sm))
    assert [order == _COLUMN_FIRST for *_layout, order in orders] == column_first


def test_the_three_shapes_are_the_shared_seeds_where_no_gate_fires() -> None:
    # A grid the SMs hold, splits of one chunk and no fp64 load: no grid
    # order, no deferred combine and no one-column form, and the kernel's
    # seeds are the ones the column heuristics' shared builder makes of the
    # three shapes.
    bound = _bind(
        batched_column_sum, (torch.empty(8, 96, 256, dtype=torch.bfloat16),), 148
    )
    with bound.env:
        plan = CuteSplitColumnReductionHeuristic._plan(
            bound.env, bound.host_function.device_ir
        )
    assert plan is not None
    assert "cute_split_column_reduction" in bound.config_spec.autotuner_heuristics
    assert (
        bound.config_spec.compiler_seed_configs
        == CuteSplitColumnReductionHeuristic._shape_seeds(
            bound.config_spec, plan, ((2, 16, 128), (4, None, None), (4, 8, 128))
        )
    )


def test_a_dynamic_grid_takes_the_order_from_its_bound_extents() -> None:
    # The same grids with dynamic shapes: the bound kernel is keyed on the
    # input sizes, whose hints count the CTAs.
    dynamic = helion.kernel(
        split_column_sums.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
    )
    x = torch.empty(4700, 256, dtype=torch.bfloat16)
    bound = _bind(dynamic, (x, x, 600), 2)
    assert _orders(bound) == [
        ([1, 16, 128], [1, 2, 16], _COLUMN_FIRST),
        ([1, 32, 1024], [1, 4, 128], _COLUMN_FIRST),
        ([1, 32, 128], [1, 4, 8], None),
    ]
    spec = bound.config_spec
    code = bound.to_code(spec.normalized_config(spec.compiler_seed_configs[0]))
    assert "tile_offset_1 = cutlass.Int64(pid_0) * _BLOCK_SIZE_1" in code
    assert "tile_offset_0 = cutlass.Int64(pid_1)" in code


def test_a_row_of_one_column_tile_keeps_the_default_order() -> None:
    # 34 splits of 32 columns on one SM: 68 CTAs of 16 columns, two a row,
    # and 34 CTAs that take their split's whole rows, whose order says
    # nothing about which rows the resident CTAs read.
    x = torch.empty(20000, 32, dtype=torch.bfloat16)
    assert _orders(_bind(split_column_sums, (x, x, 600), 1)) == [
        ([1, 16, 128], [1, 2, 16], _COLUMN_FIRST),
        ([1, 32, 1024], [1, 4, 128], None),
        ([1, 32, 128], [1, 4, 8], None),
    ]


def test_the_order_changes_only_where_the_splits_read_rows_of_their_own() -> None:
    # Planes of a batch are rows of their own: 8 x 16 warps on one SM.
    bound = _bind(
        batched_column_sum, (torch.empty(8, 600, 256, dtype=torch.bfloat16),), 1
    )
    assert [order for *_layout, order in _orders(bound)] == [_COLUMN_FIRST] * 3
    # An expanded batch reads one plane, whatever its ``tile_b``.
    expanded = torch.empty(1, 600, 256, dtype=torch.bfloat16).expand(8, -1, -1)
    bound = _bind(batched_column_sum, (expanded,), 1)
    assert [order for *_layout, order in _orders(bound)] == [None] * 3
    # Every CTA of a column tile reads the same ``b[tile_k, tile_n]``,
    # whatever its ``tile_m``: 64 x 16 warps keep the default order.
    a = torch.empty(64, 256, dtype=torch.bfloat16)
    b = torch.empty(256, 256, dtype=torch.bfloat16)
    orders = _orders(_bind(broadcast_sum_matmul, (a, b), 1))
    assert ([1, 16, 128], [1, 2, 16], None) in orders
    assert all(order is None for *_layout, order in orders)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _paired_batch_column_sum(x: torch.Tensor) -> torch.Tensor:
    """``batched_column_sum`` on batch tiles of two planes or more."""
    batches, rows, n = x.size()
    out = torch.empty([batches, n], dtype=torch.float32, device=x.device)
    batch_tile = hl.register_block_size(2, batches)
    for tile_b, tile_c in hl.tile([batches, n], block_size=[batch_tile, None]):
        acc = hl.zeros([tile_b, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            acc = acc + torch.sum(x[tile_b, tile_r, tile_c].to(torch.float32), dim=1)
        out[tile_b, tile_c] = acc
    return out


def test_the_grid_counts_the_split_tiles_that_launch() -> None:
    # Eight planes of 256 columns on two SMs, as 128 one-warp CTAs of 16
    # columns: more than the 64 warps the SMs hold.  A batch tile registered
    # with a minimum of two planes launches 4 x 16 of them, which they hold;
    # its 4 x 8 CTAs of 512 threads are still more than their 8.
    x = torch.empty(8, 600, 256, dtype=torch.bfloat16)
    orders = _orders(_bind(batched_column_sum, (x,), 2))
    assert [order for *_layout, order in orders] == [_COLUMN_FIRST, _COLUMN_FIRST, None]
    bound = _bind(_paired_batch_column_sum, (x,), 2)
    assert [order for *_layout, order in _orders(bound)] == [None, _COLUMN_FIRST, None]
    spec = bound.config_spec
    first = spec.normalized_config(spec.compiler_seed_configs[0])
    assert first.config["block_sizes"] == [2, 16, 128]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plane_column_sum(x: torch.Tensor) -> torch.Tensor:
    """Column sums of each ``[rows, C]`` plane of a ``[B, S, rows, C]`` input."""
    b, s, rows, n = x.size()
    out = torch.empty([b, s, n], dtype=torch.float32, device=x.device)
    for tile_b, tile_s, tile_c in hl.tile([b, s, n]):
        acc = hl.zeros([tile_b, tile_s, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            acc = acc + torch.sum(
                x[tile_b, tile_s, tile_r, tile_c].to(torch.float32), dim=2
            )
        out[tile_b, tile_s, tile_c] = acc
    return out


def test_a_grid_of_three_axes_keeps_the_other_axes_in_memory_order() -> None:
    # 4 x 6 planes of 256 columns on one SM: the column tile fastest, then
    # the planes of one batch, the batch slowest, as the rows lie in ``x``.
    bound = _bind(
        _plane_column_sum, (torch.empty(4, 6, 600, 256, dtype=torch.bfloat16),), 1
    )
    orders = _orders(bound)
    assert orders[0] == ([1, 1, 16, 128], [1, 1, 2, 16], [[2, 1, 0]])
    spec = bound.config_spec
    code = bound.to_code(spec.normalized_config(spec.compiler_seed_configs[0]))
    assert "tile_offset_2 = pid_0 * _BLOCK_SIZE_2" in code
    assert "tile_offset_1 = pid_1" in code
    assert "tile_offset_0 = pid_2" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _paired_plane_sums(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The rows ``a + b`` of each ``[rows, C]`` plane, and their column sums."""
    z, y, rows, n = a.size()
    total = torch.empty([z, y, n], dtype=torch.float32, device=a.device)
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            out[tile_z, tile_y, tile_r, tile_c] = row.to(out.dtype)
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc
    return total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_plane_sums(
    a: torch.Tensor, scale: torch.Tensor, form: hl.constexpr, most: hl.constexpr
) -> torch.Tensor:
    """The column sums of each plane times ``scale``, which has the dims that ``form``
    names, over tiles of at most ``most`` rows.  They are added up in its dtype.  (The
    rows come first in a config: their size is registered ahead of the grid.)"""
    z, y, rows, n = a.size()
    total = torch.empty([z, y, n], dtype=torch.float32, device=a.device)
    size = hl.register_block_size(1, most)
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=scale.dtype)
        for tile_r in hl.tile(rows, block_size=size):
            if form == "y":
                factor = scale[tile_y][None, :, None, None]
            elif form == "z y rows":
                factor = scale[tile_z, tile_y, tile_r][:, :, :, None]
            elif form == "z y columns":
                factor = scale[tile_z, tile_y, tile_c][:, :, None, :]
            elif form == "z rows columns":
                factor = scale[tile_z, None, tile_r, tile_c]
            else:
                factor = scale[tile_z, tile_y, tile_r, tile_c]
            row = a[tile_z, tile_y, tile_r, tile_c].to(scale.dtype)
            acc = acc + torch.sum(row * factor, dim=-2)
        total[tile_z, tile_y, tile_c] = acc.to(torch.float32)
    return total


def _planes(size: tuple[int, int, int, int], dtype: torch.dtype) -> torch.Tensor:
    """``[z, y, rows, C]`` with the columns last in memory."""
    z, y, rows, n = size
    return torch.empty(z, rows, y, n, dtype=dtype).permute(0, 2, 1, 3)


def _planes_along_y(
    size: tuple[int, int, int, int], dtype: torch.dtype
) -> torch.Tensor:
    """``[z, y, rows, C]`` with y last in memory."""
    z, y, rows, n = size
    return torch.empty(z, rows, n, y, dtype=dtype).permute(0, 3, 1, 2)


def _three_axes(
    bound: BoundKernel[Any], axes: tuple[int, int] = (1, 2)
) -> list[dict[str, object]]:
    """The seeds with threads on y and on the columns, which are ``axes`` of a config."""
    y, columns = axes
    return [
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if (threads := seed.config.get("num_threads"))
        and min(threads[y], threads[columns]) > 1
    ]


@pytest.mark.parametrize(
    ("size", "dtype", "num_sm", "blocks", "threads", "width"),
    [
        # 8 values of y, 4 packets of the columns, and the rows what is left of 256.
        ((11, 88, 90, 104), torch.bfloat16, 1, [1, 8, 32, 32], [1, 8, 4, 8], 8),
        ((11, 88, 90, 104), torch.float32, 1, [1, 8, 16, 32], [1, 8, 4, 8], 4),
        # Few rows: a thread for each four.
        ((11, 88, 12, 104), torch.bfloat16, 1, [1, 8, 32, 16], [1, 8, 4, 4], 8),
        ((44, 240, 4, 208), torch.bfloat16, 1, [1, 8, 32, 4], [1, 8, 4, 1], 8),
        ((44, 240, 1, 208), torch.bfloat16, 1, [1, 8, 32, 1], [1, 8, 4, 1], 8),
        # The least y that gets a seed, and few columns.
        ((11, 4, 90, 16), torch.bfloat16, 1, [1, 4, 16, 128], [1, 4, 2, 32], 8),
        # The least tile of a grid of many tiles is 16 values of y, or 8 packets here.
        ((22, 400, 32, 104), torch.bfloat16, 1, [1, 16, 32, 16], [1, 16, 4, 4], 8),
        ((5, 40, 90, 770), torch.bfloat16, 1, [1, 8, 16, 16], [1, 8, 8, 4], 2),
        # 100 columns are whole packets of 8 bytes, not of 16.
        ((11, 88, 90, 100), torch.bfloat16, 1, [1, 8, 16, 32], [1, 8, 4, 8], 4),
        # 160 CTAs for 152 SMs.
        ((10, 32, 90, 104), torch.bfloat16, 152, [1, 8, 32, 32], [1, 8, 4, 8], 8),
    ],
)
def test_a_tensor_along_another_axis_gets_threads_on_three_axes(
    size: tuple[int, int, int, int],
    dtype: torch.dtype,
    num_sm: int,
    blocks: list[int],
    threads: list[int],
    width: int,
) -> None:
    rows = _planes(size, dtype)
    bound = _bind(
        _paired_plane_sums,
        (rows, _planes_along_y(size, dtype), _planes(size, dtype)),
        num_sm,
    )
    (seed,) = _three_axes(bound, (1, 1))
    # Behind the others, whose places in a search stay the same.
    assert seed == bound.config_spec.compiler_seed_configs[-1].config
    assert seed["block_sizes"] == blocks
    assert seed["num_threads"] == threads
    assert seed["cute_vector_widths"] == [1, 1, width, 1]
    assert seed["loop_orders"] == [[2, 1, 0]]
    assert seed["cute_min_blocks_per_mp"] == 1
    # All rows of a thread in one pass, up to four.
    assert seed["cute_lane_unroll"] == min(4, blocks[3] // threads[3])
    # One pass over the rows, and one sum over their threads behind the loop.
    assert seed["cute_accumulate_stores"] is True
    assert seed["cute_defer_tile_reduce"] is True
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pair_sums_of_two_planes(
    a: torch.Tensor, b: torch.Tensor, total: torch.Tensor
) -> None:
    """The column sums of ``a + b``, two planes or more a CTA."""
    z, y, rows, n = a.size()
    size = [hl.register_block_size(2, 64), None, None]
    for tile_z, tile_y, tile_c in hl.tile([z, y, n], block_size=size):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc


@pytest.mark.parametrize(
    ("a_order", "b_order", "b_dtype", "grid_order"),
    [
        # z lies outside of y and the columns in both.
        ("zryc", "zrcy", torch.bfloat16, [2, 1, 0]),
        # c, z, y from the inside in two tensors, y, z, c in the third: the bytes decide.
        ("yrzc", "crzy", torch.bfloat16, [2, 0, 1]),
        ("yrzc", "crzy", torch.float64, [1, 0, 2]),
        # c, z, y in two and y, c, z in the third: z and y are equal, and y comes first.
        ("yrzc", "rzcy", torch.bfloat16, [2, 1, 0]),
    ],
)
def test_the_ctas_run_in_the_memory_order_of_the_tensors(
    a_order: str, b_order: str, b_dtype: torch.dtype, grid_order: list[int]
) -> None:
    size = {"z": 22, "y": 88, "r": 64, "c": 104}

    def plane(order: str, dtype: torch.dtype) -> torch.Tensor:
        tensor = torch.empty([size[axis] for axis in order], dtype=dtype)
        return tensor.permute([order.index(axis) for axis in "zyrc"])

    bound = _bind(
        _paired_plane_sums,
        (
            plane(a_order, torch.bfloat16),
            plane(b_order, b_dtype),
            plane(a_order, torch.bfloat16),
        ),
        152,
    )
    (seed,) = _three_axes(bound, (1, 1))
    assert seed["loop_orders"] == [grid_order]


def test_a_tensor_that_lacks_an_axis_does_not_order_the_ctas() -> None:
    # Its stride of 0 along z would put z innermost.
    size = (22, 88, 90, 104)
    b = _planes_along_y((1, 88, 90, 104), torch.float64).expand(size)
    planes = [_planes(size, torch.bfloat16) for _ in range(2)]
    bound = _bind(_paired_plane_sums, (planes[0], b, planes[1]), 152)
    (seed,) = _three_axes(bound, (1, 1))
    assert seed["loop_orders"] == [[2, 1, 0]]


@pytest.mark.parametrize(
    ("a_order", "b_order", "splits", "rows", "seeds"),
    [
        # z lies outside of the rows, y and the columns.
        ("zryc", "zrcy", 11, 4, 1),
        ("zryc", "zrcy", 11, 90, 1),
        # The CTAs of a search want several values of z too, or have none of y.
        ("rzyc", "zrcy", 11, 4, 0),
        ("rzyc", "zrcy", 11, 5, 1),
        ("rzyc", "zrcy", 11, 64, 1),
        ("rzyc", "zrcy", 11, 65, 0),
        # It lies inside of y alone, or of the columns alone.
        ("yzrc", "zrcy", 11, 90, 0),
        ("zryc", "czry", 11, 90, 0),
        # A z of 1 lies nowhere.
        ("ryzc", "zrcy", 1, 90, 1),
    ],
)
def test_few_and_many_rows_get_a_seed_where_the_other_axes_lie_outside(
    a_order: str, b_order: str, splits: int, rows: int, seeds: int
) -> None:
    size = {"z": splits, "y": 320, "r": rows, "c": 104}

    def plane(order: str) -> torch.Tensor:
        tensor = torch.empty([size[axis] for axis in order], dtype=torch.bfloat16)
        return tensor.permute([order.index(axis) for axis in "zyrc"])

    planes = (plane(a_order), plane(b_order), plane(a_order))
    bound = _bind(_paired_plane_sums, planes, 76)
    assert len(_three_axes(bound, (1, 1))) == seeds


def test_each_transposed_axis_gets_a_seed() -> None:
    size = (22, 88, 64, 104)
    z, y, rows, n = size
    along_z = torch.empty(y, rows, n, z, dtype=torch.bfloat16).permute(3, 0, 1, 2)
    bound = _bind(
        _paired_plane_sums,
        (_planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16), along_z),
        152,
    )
    seeds = bound.config_spec.compiler_seed_configs[-2:]
    assert [seed.config["num_threads"] for seed in seeds] == [
        [8, 1, 4, 8],
        [1, 8, 4, 8],
    ]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _ordered_plane_sums(
    a: torch.Tensor, b: torch.Tensor, order: torch.Tensor, total: torch.Tensor
) -> None:
    """The column sums of ``a`` plus the rows ``order`` of ``b``."""
    z, y, rows, n = a.size()
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, order[tile_r], tile_c].to(torch.float32)
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _biased_plane_sums(
    a: torch.Tensor, bias: torch.Tensor, order: torch.Tensor, total: torch.Tensor
) -> None:
    """The column sums of ``a`` plus one value a column from the plane ``order`` of
    ``bias``."""
    z, y, rows, n = a.size()
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + bias[order[tile_z], tile_y, tile_c][:, :, None, :]
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc


def test_a_loaded_index_is_one_of_the_rows_only_with_their_tile() -> None:
    size = (11, 88, 90, 104)
    bias = torch.empty(11, 104, 88).transpose(1, 2)
    order = torch.empty(11, dtype=torch.int32)
    args = (_planes(size, torch.bfloat16), bias, order, torch.empty(11, 88, 104))
    bound = _bind(_biased_plane_sums, args, 152)
    assert bound.config_spec.compiler_seed_configs
    assert _three_axes(bound, (1, 1)) == []


def test_rows_at_a_loaded_index_get_threads_on_three_axes() -> None:
    size = (11, 88, 90, 104)
    planes = (_planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16))
    order = torch.empty(90, dtype=torch.int32)
    bound = _bind(_ordered_plane_sums, (*planes, order, torch.empty(11, 88, 104)), 152)
    (seed,) = _three_axes(bound, (1, 1))
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))


def test_a_grid_that_leaves_sms_idle_gets_no_threads_on_three_axes() -> None:
    # 9 x 4 x 4 = 144 CTAs for 152 SMs.
    size = (9, 32, 90, 104)
    planes = (_planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16))
    bound = _bind(_paired_plane_sums, (*planes, _planes(size, torch.bfloat16)), 152)
    assert bound.config_spec.compiler_seed_configs
    assert _three_axes(bound, (1, 1)) == []
    # 200 CTAs, though the search's own tiles of this grid have four planes or more.
    size = (200, 8, 90, 32)
    planes = (_planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16))
    bound = _bind(_paired_plane_sums, (*planes, _planes(size, torch.bfloat16)), 152)
    (seed,) = _three_axes(bound, (1, 1))
    assert seed["block_sizes"] == [1, 8, 32, 32]
    # 10 x 4 x 4 = 160 with one plane a CTA, 80 with a registered least tile of two.
    size = (10, 32, 90, 104)
    planes = (_planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16))
    bound = _bind(_pair_sums_of_two_planes, (*planes, torch.empty(10, 32, 104)), 152)
    assert bound.config_spec.compiler_seed_configs
    assert _three_axes(bound, (1, 1)) == []


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums_over_whole_planes(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The column sums of ``a + b``, ``[z, y, rows, C]``, over the rows and all of y, which
    has a tile of a fixed size, and those of the first rows.  (The sum over ``every_y`` runs
    as threads, so the kernel has thread counts for the tile along y too.  A block that no
    loop uses makes up for its missing block size.)"""
    z, y, rows, n = a.size()
    out = torch.empty([z, n], dtype=torch.float32, device=a.device)
    hl.register_block_size(1, 8)
    for tile_z, tile_y, tile_c in hl.tile([z, y, n], block_size=[None, y, None]):
        every_y = hl.arange(y)[None, :, None]
        first = [tile_z.index[:, None, None], every_y, 0, tile_c.index[None, None, :]]
        head = torch.sum(hl.load(a, first).to(torch.float32), dim=1)
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            acc = acc + torch.sum(row, dim=-2)
        out[tile_z, tile_c] = head + acc.sum(1)
    return out


def test_an_axis_of_a_fixed_block_size_keeps_the_start_configs() -> None:
    """``b`` lies along y, whose block has no entry among the block sizes of a config."""
    size = (11, 8, 90, 104)
    planes = (_planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16))
    spec = _bind(_sums_over_whole_planes, planes, 1).config_spec
    y = spec.num_threads.valid_block_ids()[-1]
    assert y not in spec.block_sizes.valid_block_ids()
    assert "cute_split_column_reduction" in spec.autotuner_heuristics


@pytest.mark.parametrize("order", [(114, 132), (132, 114)])
def test_a_device_of_fewer_sms_binds_again_and_gets_threads_on_three_axes(
    order: tuple[int, int],
) -> None:
    # 120 CTAs fill 114 SMs, and leave some of 132 idle.
    kernel = helion.kernel(
        _paired_plane_sums.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    size = (10, 32, 4, 96)
    planes = (_planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16))
    args = (*planes, _planes(size, torch.bfloat16))
    seeded = {}
    for num_sm in order:
        # The CPU arguments stand for a device's: ``Kernel.bind`` keys them on that
        # device's SM count (a CPU tensor's key has none).
        with cpu_render_target(
            fake_device_sm_count=num_sm,
            num_sm=num_sm,
            reduction_smem_budget_bytes=232448,
        ):
            spec = kernel.bind(args).config_spec
        seeded[num_sm] = "cute_split_column_reduction" in spec.autotuner_heuristics
    assert seeded == {114: True, 132: False}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _counted_plane_sums(
    a: torch.Tensor, b: torch.Tensor, count: torch.Tensor, less: hl.constexpr
) -> torch.Tensor:
    """The column sums of ``a + b`` over as many rows as ``count`` says, or (``less``) of
    the rows of ``b`` but the last one less those of ``a``: one block for two lengths."""
    z, y, rows, n = a.size()
    total = torch.empty([z, y, n], dtype=torch.float32, device=a.device)
    size = hl.register_block_size(1, 128)
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        if less:
            for tile_r in hl.tile(rows, block_size=size):
                row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
                acc = acc + torch.sum(row, dim=-2)
            mean = acc
            acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
            for tile_r in hl.tile(rows - 1, block_size=size):
                row = b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
                acc = acc + torch.sum(row - mean[:, :, None, :], dim=-2)
        else:
            for tile_r in hl.tile(count[0], block_size=size):
                row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
                row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
                acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc
    return total


@pytest.mark.parametrize("less", [False, True])
def test_loops_without_one_length_keep_their_seeds(less: bool) -> None:
    """The older start configs, which do not depend on the layout of the second tensor.
    One with threads on three axes would open options of the search at some extents only."""
    size = (11, 88, 90, 104)
    count = torch.empty(1, dtype=torch.int64)
    a, b = _planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16)
    bound = _bind(_counted_plane_sums, (a, b, count, less), 1)
    alike = _bind(_counted_plane_sums, (a, torch.empty_like(a), count, less), 1)
    assert "cute_split_column_reduction" in bound.config_spec.autotuner_heuristics
    seeds = bound.config_spec.compiler_seed_configs
    assert seeds == alike.config_spec.compiler_seed_configs
    assert _three_axes(bound, (2, 3)) == []
    bound.to_code(seeds[0])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums_of_counted_planes(a: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """The column sums of as many planes of ``a``, ``[z, rows, C]``, as ``count`` says."""
    z, rows, n = a.size()
    total = torch.zeros([z, n], dtype=torch.float32, device=a.device)
    for tile_z, tile_c in hl.tile([count, n]):
        acc = hl.zeros([tile_z, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_r, tile_c].to(torch.float32)
            acc = acc + torch.sum(row, dim=1)
        total[tile_z, tile_c] = acc
    return total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums_beside_fewer_planes(
    a: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The column sums of ``a``, and twice ``w`` in tiles of the same block sizes over
    fewer planes: one block for two lengths."""
    z, rows, n = a.size()
    total = torch.empty([z, n], dtype=torch.float32, device=a.device)
    double = torch.empty_like(w)
    sizes = [hl.register_block_size(1, 64), hl.register_block_size(1, 64)]
    for tile_z, tile_c in hl.tile([z, n], block_size=sizes):
        acc = hl.zeros([tile_z, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_r, tile_c].to(torch.float32)
            acc = acc + torch.sum(row, dim=1)
        total[tile_z, tile_c] = acc
    for tile_z, tile_c in hl.tile([w.size(0), n], block_size=sizes):
        double[tile_z, tile_c] = w[tile_z, tile_c] * 2
    return total, double


@pytest.mark.parametrize("beside", [False, True])
def test_grids_without_one_length_keep_their_seeds(beside: bool) -> None:
    a = torch.empty(8, 90, 104, dtype=torch.bfloat16)
    if beside:
        w = torch.empty(4, 104, dtype=torch.bfloat16)
        spec = _bind(_sums_beside_fewer_planes, (a, w), 1).config_spec
    else:
        spec = _bind(_sums_of_counted_planes, (a, torch.tensor(8)), 1).config_spec
    assert "cute_split_column_reduction" in spec.autotuner_heuristics


def test_tensors_along_the_columns_get_no_threads_on_three_axes() -> None:
    size = (11, 88, 90, 104)
    planes = [_planes(size, torch.bfloat16) for _ in range(3)]
    assert not _three_axes(_bind(_paired_plane_sums, tuple(planes), 1))
    # Nor does one along the rows, which a thread reads in packets of its own.
    z, y, rows, n = size
    along_rows = torch.empty(z, y, n, rows, dtype=torch.bfloat16).permute(0, 1, 3, 2)
    planes[1] = along_rows
    assert not _three_axes(_bind(_paired_plane_sums, tuple(planes), 1))


@pytest.mark.parametrize(
    ("form", "in_memory"),
    [
        ("y", "y"),
        ("z y rows", "zry"),
        ("z y columns", "zcy"),
        # The subscript of this one has a None more than the tensor has dims.
        ("z rows columns", "zrc"),
    ],
)
def test_a_smaller_tensor_gets_no_threads_on_three_axes(
    form: str, in_memory: str
) -> None:
    """One without the rows or the columns is little to read next to a whole one."""
    size = dict(zip("zyrc", (11, 88, 90, 104), strict=True))
    scale = torch.empty([size[dim] for dim in in_memory])
    scale = scale.permute([in_memory.index(d) for d in "zyrc" if d in in_memory])
    planes = _planes(tuple(size.values()), torch.bfloat16)
    bound = _bind(_scaled_plane_sums, (planes, scale, form, 1024), 1)
    assert "cute_split_column_reduction" in bound.config_spec.autotuner_heuristics
    assert not _three_axes(bound, (2, 3))
    # Nor does it where it is expanded to a whole one.
    whole = scale[
        tuple(slice(None) if dim in in_memory else None for dim in "zyrc")
    ].expand(tuple(size.values()))
    bound = _bind(_scaled_plane_sums, (planes, whole, "all", 1024), 1)
    assert not _three_axes(bound, (2, 3))


def test_threads_on_three_axes_need_an_axis_and_a_tile_that_the_loop_has() -> None:
    bf16 = torch.bfloat16
    for values in (1, 3):
        size = (11, values, 90, 104)
        args = (_planes(size, bf16), _planes_along_y(size, bf16), _planes(size, bf16))
        bound = _bind(_paired_plane_sums, args, 1)
        with patch.object(
            CuteSplitColumnReductionHeuristic, "_transposed_seeds", return_value=[]
        ):
            without = _bind(_paired_plane_sums, args, 1)
        assert (
            bound.config_spec.compiler_seed_configs
            == without.config_spec.compiler_seed_configs
        )
    # The least tiles of this grid take 64 threads on y and the columns.
    size = (22, 400, 32, 104)
    args = (_planes(size, bf16), _planes_along_y(size, bf16), _planes(size, bf16))
    for most, seeds in ((64, 1), (32, 0)):
        with patch.object(
            CuteSplitColumnReductionHeuristic, "TRANSPOSED_THREADS", most
        ):
            assert len(_three_axes(_bind(_paired_plane_sums, args, 1))) == seeds
    # Four rows for each of 8 threads are more than a tile of 16 rows.
    size = (11, 88, 90, 104)
    args = (_planes(size, bf16), _planes_along_y(size, torch.float32), "all")
    assert _three_axes(_bind(_scaled_plane_sums, (*args, 64), 1), (2, 3))
    assert not _three_axes(_bind(_scaled_plane_sums, (*args, 16), 1), (2, 3))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_planes(
    a: torch.Tensor, b: torch.Tensor, total: torch.Tensor, form: hl.constexpr
) -> None:
    """``b`` is added to the rows of ``a``, and the column sums of the new rows to
    ``total``.  ``form`` names another access of ``a``, or other rows of it."""
    z, y, rows, n = b.size()
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = total[tile_z, tile_y, tile_c]
        for tile_r in hl.tile(rows):
            half = tile_r.index // 2
            if form == "two into one":
                row = hl.load(a, [tile_z, tile_y, half, tile_c]).to(torch.float32)
            else:
                row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            if form == "with the rows below":
                below = [tile_z, tile_y, tile_r.index + rows, tile_c]
                row = row + hl.load(a, below).to(torch.float32)
            if form == "stored below first":
                below = [tile_z, tile_y, tile_r.index + rows, tile_c]
                hl.store(a, below, row.to(a.dtype))
            if form == "two into one":
                hl.store(a, [tile_z, tile_y, half, tile_c], row.to(a.dtype))
            elif form == "atomic":
                hl.atomic_add(a, [tile_z, tile_y, tile_r, tile_c], row.to(a.dtype))
            else:
                a[tile_z, tile_y, tile_r, tile_c] = row.to(a.dtype)
            if form == "loaded again":
                row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _placed_plane_sums(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    order: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    """The column sums of ``a + b``, whose rows go into the ones of ``out`` that ``form``
    names."""
    z, y, rows, n = a.size()
    total = torch.empty([z, y, n], dtype=torch.float32, device=a.device)
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            if form == "order, of updated rows":
                a[tile_z, tile_y, tile_r, tile_c] = row.to(a.dtype)
            at = tile_r.index
            if form in ("order", "order, of updated rows", "order, twice"):
                at = order[tile_r]
            elif form == "half":
                at = at // 2
            elif form == "below":
                at = at + 1
            if form == "turned":
                out[tile_z, tile_y, None, tile_c, tile_r] = row.mT[:, :, None]
            elif form == "atomic":
                hl.atomic_add(out, [tile_z, tile_y, order[tile_r], tile_c], row)
            elif form == "half, of loaded planes":
                plane, half = order[tile_z][:, None], (at // 2)[None, :]
                out[plane, tile_y, half, tile_c] = row.transpose(1, 2).to(out.dtype)
            else:
                out[tile_z, tile_y, at, tile_c] = row.to(out.dtype)
            if form == "order, twice":
                out[tile_z, tile_y, order[tile_r], tile_c] = -row.to(out.dtype)
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc
    return total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums_stored_through_pointers(
    a: torch.Tensor, b: torch.Tensor, like: torch.Tensor, ptrs: torch.Tensor
) -> torch.Tensor:
    """The column sums of ``a + b``, and the rows themselves in the tensors that ``ptrs``
    points to."""
    z, y, rows, n = b.size()
    total = torch.empty([z, y, n], dtype=torch.float32, device=b.device)
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            stored = hl.stacktensor_like(like, ptrs[:])
            stored[tile_z, tile_y, tile_r, tile_c] = row.to(like.dtype)[None]
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc
    return total


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums_read_through_a_pointer(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, ptrs: torch.Tensor
) -> torch.Tensor:
    """``out`` gets the rows ``a + b``.  Their column sums also take the rows of the tensor
    that ``ptrs`` points to, which can be ``out``."""
    z, y, rows, n = b.size()
    total = torch.empty([z, y, n], dtype=torch.float32, device=b.device)
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            out[tile_z, tile_y, tile_r, tile_c] = row.to(out.dtype)
            behind = hl.stacktensor_like(out, ptrs[0])
            row = row + behind[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc
    return total


def test_rows_that_may_meet_get_no_threads_on_three_axes() -> None:
    """The backend refuses a thread several rows there, where its passes over them would
    bring a load ahead of a store, or two stores into one place.  It takes an update in
    place, a store some rows away, and one at loaded rows, whose order the program leaves
    open."""
    size = (11, 88, 90, 104)
    planes = _planes(size, torch.float32)
    along_y = _planes_along_y(size, torch.float32)
    updated = (_planes((11, 88, 180, 104), torch.float32), along_y)
    total = torch.empty(11, 88, 104)
    bound = _bind(_update_planes, (*updated, total, "each row"), 1)
    (seed,) = _three_axes(bound)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
    placed = _planes((11, 88, 91, 104), torch.bfloat16)
    order = torch.empty(90, dtype=torch.int32)
    turned = torch.empty(11, 88, 104, 90)
    for out, form in (
        (placed, "each"),
        (placed, "below"),
        (placed, "order"),
        (turned, "turned"),
    ):
        bound = _bind(_placed_plane_sums, (planes, along_y, out, order, form), 1)
        (seed,) = _three_axes(bound)
        with cpu_render_target(reduction_smem_budget_bytes=232448):
            bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))
    # All rows of this one are the same memory.
    one_row = torch.empty(11, 88, 1, 104).expand(11, 88, 180, 104)
    for bound in (
        _bind(_update_planes, (one_row, along_y, total, "each row"), 1),
        *(
            _bind(_update_planes, (*updated, total, form), 1)
            for form in (
                "loaded again",
                "with the rows below",
                "stored below first",
                "two into one",
                "atomic",
            )
        ),
        # Two rows may go to one place.
        *(
            _bind(_placed_plane_sums, (planes, along_y, placed, order, form), 1)
            for form in (
                "order, of updated rows",
                "order, twice",
                "half",
                "half, of loaded planes",
            )
        ),
        _bind(_placed_plane_sums, (planes, along_y, turned, order, "atomic"), 1),
        # The output is one of the inputs, or shares memory with it.
        _bind(_paired_plane_sums, (planes, along_y, planes), 1),
        _bind(_paired_plane_sums, (planes, along_y, along_y[:]), 1),
        # Nothing says what memory a pointer reaches.
        _bind(
            _sums_stored_through_pointers,
            (planes, along_y, planes, torch.empty(2, dtype=torch.uint64)),
            1,
        ),
        _bind(
            _sums_read_through_a_pointer,
            (planes, along_y, placed, torch.empty(1, dtype=torch.uint64)),
            1,
        ),
    ):
        assert "cute_split_column_reduction" in bound.config_spec.autotuner_heuristics
        assert not _three_axes(bound)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _branched_plane_sums(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, few: int, form: hl.constexpr
) -> torch.Tensor:
    """The column sums of ``a + b``.  Where there are more than ``few`` rows, a branch adds
    to them, or a branch in it stores them."""
    z, y, rows, n = b.size()
    total = torch.empty([z, y, n], dtype=torch.float32, device=b.device)
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            if form == "updated":
                a[tile_z, tile_y, tile_r, tile_c] = row.to(a.dtype)
            if rows > few:
                if form != "stored":
                    row = row + a[tile_z, tile_y, tile_r + 1, tile_c].to(torch.float32)
                elif rows > few + 1:
                    out[tile_z, tile_y, tile_r, tile_c] = row.to(out.dtype)
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc
    return total


def test_a_branch_of_the_row_loop_is_part_of_it() -> None:
    size = (11, 88, 90, 104)
    along_y = _planes_along_y(size, torch.bfloat16)
    more = _planes((11, 88, 91, 104), torch.bfloat16)
    out = _planes(size, torch.bfloat16)

    def three_axes(form: str) -> list[dict[str, object]]:
        args = (more, along_y, out, 64, form)
        bound = _bind(_branched_plane_sums, args, 152)
        assert bound.config_spec.compiler_seed_configs
        seeds = _three_axes(bound, (1, 1))
        with cpu_render_target(reduction_smem_budget_bytes=232448):
            for seed in seeds:
                bound.to_code(
                    bound.config_spec.normalized_config(helion.Config(**seed))
                )
        return seeds

    assert len(three_axes("loaded")) == 1
    # It loads what the loop has stored, or stores itself.
    assert three_axes("updated") == []
    assert three_axes("stored") == []


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _weighted_plane_sums(
    a: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor,
    few: int,
    form: hl.constexpr,
) -> torch.Tensor:
    """The column sums of ``a + b``, with a second reduction in the loop over the rows: of
    the ``weights`` of each row, or of the rows themselves in a branch."""
    z, y, rows, n = a.size()
    total = torch.empty([z, y, n], dtype=torch.float32, device=a.device)
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            if form == "weights":
                row = row * torch.sum(weights[tile_r, :], dim=-1)[None, None, :, None]
            if form == "branch":
                if rows > few:
                    row = row - torch.amax(row, dim=-2, keepdim=True)
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc
    return total


@pytest.mark.parametrize("form", ["weights", "branch"])
def test_a_second_reduction_gets_no_threads_on_three_axes(form: str) -> None:
    """One over another dim takes a thread for each of its values, here 16, which are too
    many beside 256."""
    size = (11, 88, 90, 104)
    planes = (_planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16))
    bound = _bind(_weighted_plane_sums, (*planes, torch.empty(90, 16), 64, form), 152)
    assert "cute_split_column_reduction" in bound.config_spec.autotuner_heuristics
    assert _three_axes(bound) == []


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_plane_sums(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    summed: torch.Tensor,
    order: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    """The rows of ``b`` less the column sums of ``a + b``, which go to the rows ``order``
    of ``out``, and their column sums: two loops over one block of rows.  The first can
    store its rows too."""
    z, y, rows, n = a.size()
    total = torch.empty([z, y, n], dtype=torch.float32, device=a.device)
    size = hl.register_block_size(1, 128)
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows, block_size=size):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            if form == "both stored":
                summed[tile_z, tile_y, order[tile_r], tile_c] = row.to(summed.dtype)
            acc = acc + torch.sum(row, dim=-2)
        rest = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows, block_size=size):
            row = b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            if form == "updated":
                b[tile_z, tile_y, tile_r, tile_c] = row.to(b.dtype) + 1
            row = row - acc[:, :, None, :]
            out[tile_z, tile_y, order[tile_r], tile_c] = row.to(out.dtype)
            rest = rest + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = rest
    return total


@pytest.mark.parametrize(
    ("form", "seeds"), [("stored", 1), ("both stored", 1), ("updated", 0)]
)
def test_two_loops_over_the_rows_keep_their_seeds(form: str, seeds: int) -> None:
    size = (11, 88, 90, 104)
    planes = (_planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16))
    outs = (_planes(size, torch.bfloat16), _planes(size, torch.bfloat16))
    args = (*planes, *outs, torch.empty(90, dtype=torch.int32), form)
    bound = _bind(_residual_plane_sums, args, 152)
    with patch.object(
        CuteSplitColumnReductionHeuristic, "_transposed_seeds", return_value=[]
    ):
        without = _bind(_residual_plane_sums, args, 152)
    older = without.config_spec.compiler_seed_configs
    assert "cute_split_column_reduction" in without.config_spec.autotuner_heuristics
    assert bound.config_spec.compiler_seed_configs[: len(older)] == older
    # (the rows are the first block of this kernel: their size is registered)
    seeded = _three_axes(bound, (2, 3))
    assert len(seeded) == seeds
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        for seed in seeded:
            bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_flat_planes(a: torch.Tensor, b: torch.Tensor, total: torch.Tensor) -> None:
    """``b`` is added to the planes that ``a``, ``[y, z * rows, C]``, has one behind the
    other, and their column sums to ``total``."""
    z, y, rows, n = b.size()
    for tile_z, tile_y, tile_c in hl.tile([z, y, n]):
        acc = total[tile_z, tile_y, tile_c]
        for tile_r in hl.tile(rows):
            at = tile_z.index[:, None] * rows + tile_r.index[None, :]
            row = a[tile_y, at, tile_c].to(torch.float32).transpose(0, 1)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            b[tile_z, tile_y, tile_r, tile_c] = row.to(b.dtype)
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc


def test_rows_at_a_flat_index_get_threads_on_three_axes() -> None:
    """The index is computed from ``tile_z.index``, whose load reads no memory."""
    size = (11, 88, 90, 104)
    planes = torch.empty(11 * 90, 88, 104, dtype=torch.bfloat16).transpose(0, 1)
    args = (planes, _planes_along_y(size, torch.bfloat16), torch.empty(11, 88, 104))
    bound = _bind(_update_flat_planes, args, 1)
    (seed,) = _three_axes(bound)
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        bound.to_code(bound.config_spec.normalized_config(helion.Config(**seed)))


def test_threads_on_three_axes_name_only_options_that_the_kernel_has() -> None:
    size = (11, 88, 90, 104)
    planes = _planes(size, torch.bfloat16)
    for dtype, deferred in ((torch.float32, True), (torch.bfloat16, None)):
        args = (planes, _planes_along_y(size, dtype), "all", 1024)
        (seed,) = _three_axes(_bind(_scaled_plane_sums, args, 1), (2, 3))
        # The loop stores no rows, and sums of bf16 meet in it.
        assert "cute_accumulate_stores" not in seed
        assert seed.get("cute_defer_tile_reduce") is deferred


def test_threads_on_three_axes_add_no_guard_to_a_dynamic_kernel() -> None:
    """A stride of a dynamic kernel is a symbol; comparing it would guard its value."""
    kernel = helion.kernel(
        _paired_plane_sums.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
    )
    size = (11, 88, 64, 104)
    args = (
        _planes(size, torch.bfloat16),
        _planes_along_y(size, torch.bfloat16),
        _planes(size, torch.bfloat16),
    )
    bound = _bind(kernel, args, 1)
    assert [seed["num_threads"] for seed in _three_axes(bound)] == [[1, 8, 4, 8]]
    with patch.object(
        CuteSplitColumnReductionHeuristic, "_transposed_seeds", return_value=[]
    ):
        without = _bind(kernel, args, 1)
    assert not _three_axes(without)
    assert [str(guard.expr) for guard in bound.env.shape_env.guards] == [
        str(guard.expr) for guard in without.env.shape_env.guards
    ]


def _columns_first_plane_sums(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The column sums of ``a + b`` over a grid with the columns ahead of the planes."""
    z, y, rows, n = a.size()
    total = torch.empty([z, y, n], dtype=torch.float32, device=a.device)
    for tile_c, tile_z, tile_y in hl.tile([n, z, y]):
        acc = hl.zeros([tile_z, tile_y, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(rows):
            row = a[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            row = row + b[tile_z, tile_y, tile_r, tile_c].to(torch.float32)
            acc = acc + torch.sum(row, dim=-2)
        total[tile_z, tile_y, tile_c] = acc
    return total


@pytest.mark.parametrize("static_shapes", [True, False])
def test_the_ctas_run_along_the_columns_first_where_no_stride_says_more(
    static_shapes: bool,
) -> None:
    """Dynamic shapes have symbolic strides.  Of the static ones here, one tensor has y
    inside of the columns and the other one outside: they lie innermost alike."""
    kernel = helion.kernel(
        _columns_first_plane_sums,
        backend="cute",
        static_shapes=static_shapes,
        autotune_effort="none",
    )
    size = (22, 88, 64, 104)
    planes = (_planes(size, torch.bfloat16), _planes_along_y(size, torch.bfloat16))
    seeds = _three_axes(_bind(kernel, planes, 1), (0, 2))
    # The columns are the first axis of this grid, y the last.
    assert [seed["loop_orders"] for seed in seeds] == [[[0, 2, 1]]]


def test_an_output_along_another_axis_gets_threads_on_three_axes() -> None:
    size = (11, 88, 90, 104)
    planes = [_planes(size, torch.bfloat16) for _ in range(2)]
    bound = _bind(
        _paired_plane_sums, (*planes, _planes_along_y(size, torch.bfloat16)), 1
    )
    (seed,) = _three_axes(bound)
    assert seed["num_threads"] == [1, 8, 4, 8]


def _layouts(bound: BoundKernel[Any]) -> list[tuple[object, object, object, object]]:
    """``(block_sizes, num_threads, vector widths, loop_orders)`` of each
    seed."""
    return [
        (
            seed.config["block_sizes"],
            seed.config["num_threads"],
            seed.config["cute_vector_widths"],
            seed.config.get("loop_orders"),
        )
        for seed in bound.config_spec.compiler_seed_configs
    ]


def test_idle_sms_beside_an_fp64_load_get_a_column_per_thread() -> None:
    # ``y`` in fp64 beside the bf16 ``x``, eight splits of 64 columns: the
    # packet seeds are 32, 16 and 16 CTAs.  On 148 SMs each leaves SMs idle
    # and keeps its threads on one column per column thread, eight times
    # the CTAs, without lanes.
    x = torch.empty(4700, 64, dtype=torch.bfloat16)
    packets = [
        ([1, 16, 128], [1, 2, 16], [1, 8, 1], None),
        ([1, 32, 1024], [1, 4, 128], [1, 8, 1], None),
        ([1, 32, 128], [1, 4, 8], [1, 8, 1], None),
    ]
    columns = [
        ([1, 2, 128], [1, 2, 16], [1, 1, 1], None),
        ([1, 4, 1024], [1, 4, 128], [1, 1, 1], None),
        ([1, 4, 128], [1, 4, 8], [1, 1, 1], None),
    ]
    bound = _bind(split_column_sums, (x, x.double(), 600), 148)
    assert _layouts(bound) == columns
    spec = bound.config_spec
    idle = spec.structural_fingerprint()
    assert spec._flat_fields()["cute_vloop_sink"].search_choices == (False, True)
    first = spec.compiler_seed_configs[0]
    # The layout ``test_cute_defer_tile_reduce_cuda.py`` runs on a device.
    assert dict(first.config) == {
        **SPLIT_CONFIG,
        "block_sizes": [1, 2, 128],
        "cute_vector_widths": [1, 1, 1],
        _KNOB: True,
    }
    code = bound.to_code(spec.normalized_config(first))
    assert "(256,), x, y, total, dot, block=(2, 16, 1)" in code
    # Every seed keeps the sink knob, which has no lanes to sink in these:
    # their code is that of the knob off.
    assert [seed.config["cute_vloop_sink"] for seed in spec.compiler_seed_configs] == [
        True
    ] * 3
    assert "_vsink_vec" not in code
    unsunk = helion.Config.from_dict({**first.config, "cute_vloop_sink": False})
    assert bound.to_code(spec.normalized_config(unsunk)) == code
    # 20 SMs: the first seed's 32 CTAs fill them and keep the packets (the
    # sink fires for ``x``), the 16 CTAs of the other two do not.  The
    # whole-split seed is then 128 CTAs of 512 threads, more than the 80
    # that 20 SMs hold: it takes the column-first order as well.
    mixed = [packets[0], (*columns[1][:3], _COLUMN_FIRST), columns[2]]
    bound = _bind(split_column_sums, (x, x.double(), 600), 20)
    assert _layouts(bound) == mixed
    spec = bound.config_spec
    code = bound.to_code(spec.normalized_config(spec.compiler_seed_configs[0]))
    assert "_vsink_vec" in code
    assert "(32,), x, y, total, dot, block=(2, 16, 1)" in code
    # 320 columns on 148 SMs: the first seed's 160 CTAs fill them, the 80 of
    # the other two do not (the whole-split seed is then 640 CTAs, more
    # than the 592 that 148 SMs hold).  The search space is that of the 64
    # columns, whose seeds are all one column per thread (``autotune_multi``
    # takes shapes of one search space only), with the sink in it.
    wide = torch.empty(4700, 320, dtype=torch.bfloat16)
    bound = _bind(split_column_sums, (wide, wide.double(), 600), 148)
    assert _layouts(bound) == mixed
    spec = bound.config_spec
    assert spec._flat_fields()["cute_vloop_sink"].search_choices == (False, True)
    assert spec.structural_fingerprint() == idle
    # Without an fp64 load the seeds keep the packets on idle SMs too: beside
    # fp32, and beside int64, which no packet load takes either.
    assert _layouts(_bind(split_column_sums, (x, x.float(), 600), 148)) == packets
    assert _layouts(_bind(split_column_sums, (x, x.long(), 600), 148)) == packets


def test_a_one_packet_column_tile_keeps_its_folded_seeds() -> None:
    # Eight bf16 columns hold none of the three shapes, which fold their
    # column threads into the row threads (``_folded_shapes``), the first
    # and the third into one seed.  The folded seeds stay as the shared
    # builder makes them where the three unfolded would convert: a warp
    # that walks a 600-row split in chunks combines per chunk, and the eight
    # CTAs beside an fp64 load keep their packets on 148 SMs.
    x = torch.empty(4700, 8, dtype=torch.bfloat16)
    bound = _bind(split_column_sums, (x, x.double(), 600), 148)
    assert _layouts(bound) == [
        ([1, 8, 128], [1, 1, 32], [1, 8, 1], None),
        ([1, 8, 1024], [1, 1, 128], [1, 8, 1], None),
    ]
    spec = bound.config_spec
    assert not any(_KNOB in seed.config for seed in spec.compiler_seed_configs)
    with bound.env:
        plan = CuteSplitColumnReductionHeuristic._plan(
            bound.env, bound.host_function.device_ir
        )
    assert plan is not None
    assert spec.compiler_seed_configs == CuteSplitColumnReductionHeuristic._shape_seeds(
        spec, plan, ((1, 32, 128), (1, None, None))
    )


def test_packets_narrower_than_16_bytes_keep_their_scaled_seeds() -> None:
    # 60 bf16 columns divide by four and not by eight: the three shapes take
    # 8-byte packets on twice the column threads over half the row threads
    # (``_seed_vec``).  Those seeds stay as the shared builder makes them
    # where the three at 16-byte packets would convert: on one SM, which
    # holds 4 of the whole-split seed's 16 CTAs and whose first seed is a
    # warp that walks a 600-row split in chunks, no column-first order and
    # no deferred combine; beside an fp64 load on 148 SMs, which the 32, 16
    # and 16 CTAs leave idle, the packets.
    x = torch.empty(4700, 60, dtype=torch.bfloat16)
    scaled = [
        ([1, 16, 128], [1, 4, 8], [1, 4, 1], None),
        ([1, 32, 1024], [1, 8, 64], [1, 4, 1], None),
        ([1, 32, 128], [1, 8, 4], [1, 4, 1], None),
    ]
    for y, num_sm in ((x, 1), (x.double(), 148)):
        bound = _bind(split_column_sums, (x, y, 600), num_sm)
        assert _layouts(bound) == scaled
        spec = bound.config_spec
        assert not any(_KNOB in seed.config for seed in spec.compiler_seed_configs)
        with bound.env:
            plan = CuteSplitColumnReductionHeuristic._plan(
                bound.env, bound.host_function.device_ir
            )
        assert plan is not None
        assert (
            spec.compiler_seed_configs
            == CuteSplitColumnReductionHeuristic._shape_seeds(
                spec, plan, ((4, 8, 128), (8, None, None), (8, 4, 128)), vec=4
            )
        )
