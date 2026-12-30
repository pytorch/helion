"""CPU tests: the split column reduction's seeds put the column tile first in
the grid order where the grid is more CTAs than the SMs hold at once, a row
spans several column tiles and the splits read rows of their own: the CTAs
that run together are then every column tile of some splits instead of the
same column windows of every split.  Where the row loop also loads an fp64
tensor, which no packet load takes, and a seed's grid leaves SMs idle, the
seed gives each column thread one column; it keeps the sink knob, so the
search space is the same whichever seeds do."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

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
