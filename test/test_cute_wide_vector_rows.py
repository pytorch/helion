"""Persistent rows past the reduction thread cap as one vector per thread.

A rollable reduction dim (``rdim = in1[:].size(0)``, as helion.inductor names
an rdim past 1024 elements) rolled past CuTe's 1024-thread cap whatever the
config said, so a 2048-wide row could not take the layout a factory-sized row
of the same width takes: 256 threads of one 16-byte packet each, the row held
in registers across its sweeps.  The threads, not the extent, now meet the
cap (``cute_config_forms_wide_vector_row``), and the one-vector seeds reach
such rows among the reduction tile family's seeds; they stay out where the
seeds before them take row stream retention twins.  CPU codegen only.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute import CuteReductionTileHeuristic
from helion._compiler.cute.autotune.heuristics.cute_row_stream_retention import (
    CuteRowStreamRetentionHeuristic,
)
from helion._compiler.cute.backend import CuteBackend
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_row_seed_kernels import argmax_rows
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(reduction_smem_budget_bytes=232448),
]

_ROWS, _R = 64, 2048


@helion.kernel(backend="cute", static_shapes=True)
def _centered_rows(in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor) -> None:
    # helion.inductor's spelling of a row read through a flat index: the
    # rdim is named by the weight's full slice, whose load nothing reads.
    for tile_x in hl.tile(_ROWS):
        rdim = in1[:].size(0)
        tmp0 = in0[2048 * tile_x.index.reshape([tile_x, 1]) + hl.arange(rdim)].to(
            torch.float32
        )
        tmp1 = in1[:].to(torch.float32)
        tmp2 = torch.sum(tmp0, -1)
        tmp3 = (tmp0 - (tmp2 / 2048.0).reshape([tile_x, 1])) * tmp1
        out0[tile_x, :] = tmp3.to(torch.bfloat16)


def _bound() -> Any:
    args = (
        torch.empty(_ROWS * _R, dtype=torch.bfloat16),
        torch.empty(_R, dtype=torch.bfloat16),
        torch.empty(_ROWS, _R, dtype=torch.bfloat16),
    )
    return cpu_bind(_centered_rows, args)


def _row(bound: Any) -> int:
    (row,) = [b.block_id for b in bound.env.block_sizes if b.reduction]
    return row


def _config(bound: Any, threads: int, vec: int) -> helion.Config:
    spec = bound.config_spec
    row = _row(bound)
    return helion.Config(
        block_sizes=[1 for _ in spec.block_sizes.valid_block_ids()],
        num_threads=[
            threads if block_id == row else 0
            for block_id in spec.num_threads.valid_block_ids()
        ],
        cute_vector_widths=[
            vec if block_id == row else 1
            for block_id in spec.cute_vector_widths.valid_block_ids()
        ],
        reduction_loops=[None],
    )


def _layout(bound: Any, config: helion.Config) -> tuple[object, object]:
    spec = bound.config_spec
    row = _row(bound)
    return (
        spec.num_threads.config_get(config.config["num_threads"], row, 0),
        spec.cute_vector_widths.config_get(config.config["cute_vector_widths"], row, 1),
    )


@pytest.mark.parametrize(("threads", "vec"), [(256, 8), (128, 16)])
def test_a_row_past_the_cap_holds_one_vector_per_thread(threads: int, vec: int) -> None:
    bound = _bound()
    normalized = bound.config_spec.normalized_config(_config(bound, threads, vec))
    assert normalized.config["reduction_loops"] == [None]
    code = bound.to_code(normalized)
    assert f"block=({threads}, 1, 1)" in code
    assert "roffset" not in code
    assert f"cutlass.range_constexpr({vec})" in code
    # The weight loads once per thread as a packet; the slice that names the
    # rdim emits nothing.
    assert code.count("in1.iterator") == 1
    assert f"ir.VectorType.get([{vec}], cutlass.Uint16.mlir_type)" in code


def test_a_layout_that_does_not_cover_the_row_rolls() -> None:
    # 512 threads of 8 cover twice the row: each thread would hold half a
    # vector (4 elements), which plan_synthetic_lanes folds to one warp of 64
    # scalar lanes, so the row rolls at the cap as before.
    bound = _bound()
    normalized = bound.config_spec.normalized_config(_config(bound, 512, 8))
    assert normalized.config["reduction_loops"] == [1024]


def test_a_backend_without_the_lane_walk_keeps_no_wide_vector_row() -> None:
    # One vector of lanes per thread is a lane walk of a row wider than its
    # threads, so a backend that withholds the walk
    # (Backend.walks_wide_persistent_reductions) rolls the row at the cap,
    # as it rolls the unrolled masked row.
    bound = _bound()
    config = _config(bound, 256, 8)
    spec = bound.config_spec
    assert spec.normalized_config(config).config["reduction_loops"] == [None]
    with patch.object(CuteBackend, "walks_wide_persistent_reductions", False):
        assert spec.normalized_config(config).config["reduction_loops"] == [1024]


def test_the_one_vector_rows_are_seeded_past_the_cap() -> None:
    bound = _bound()
    spec = bound.config_spec
    persistent = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("reduction_loops") == [None]
    ]
    assert [_layout(bound, seed) for seed in persistent] == [(256, 8), (128, 16)]
    for seed in persistent:
        assert spec.normalized_config(seed).config["reduction_loops"] == [None]


@helion.kernel(backend="cute", static_shapes=True)
def _residual_rows(in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor) -> None:
    # A residual add centred over rows of 2048 elements: two input streams
    # read as slices of a rollable reduction dim.
    for tile_x in hl.tile(in0.size(0)):
        tmp0 = in0[tile_x, :] + in1[tile_x, :].to(torch.float32)
        tmp1 = tmp0 - (torch.sum(tmp0, -1) / 2048.0).reshape([tile_x, 1])
        out0[tile_x, :] = tmp1.to(torch.bfloat16)


def _residual_seeds(
    dtype: torch.dtype,
) -> tuple[Any, list[helion.Config], list[helion.Config]]:
    """``_residual_rows`` bound over 256 rows with a ``dtype`` first input, its
    seeds, and the one-vector rows past the cap it would take."""
    args = (
        torch.empty(256, _R, dtype=dtype),
        torch.empty(256, _R, dtype=torch.bfloat16),
        torch.empty(256, _R, dtype=torch.bfloat16),
    )
    bound = cpu_bind(_residual_rows, args)
    held = CuteReductionTileHeuristic.past_cap_vector_row_seeds(
        bound.env, bound.host_function.device_ir
    )
    assert [_layout(bound, seed) for seed in held] == (
        [(512, 4), (256, 8)] if dtype == torch.float32 else [(256, 8), (128, 16)]
    )
    return bound, bound.config_spec.compiler_seed_configs, held


def test_the_rows_past_the_cap_stay_out_beside_the_retention_twins() -> None:
    # Over two input streams of rows of fp32 elements, whose older seeds name
    # no load policy, the row stream retention family twins the first row
    # seeds that load packets.  The one-vector rows past the cap stay out
    # there: the kernel keeps the seeds and twins it had without them.
    bound, seeds, held = _residual_seeds(torch.float32)
    assert (
        CuteRowStreamRetentionHeuristic.name in bound.config_spec.autotuner_heuristics
    )
    twins = [
        seed
        for seed in seeds
        if "l1_l2_last" in (seed.config.get("load_eviction_policies") or ())
    ]
    assert twins
    assert all(seed.config.get("reduction_loops") != [None] for seed in twins)
    assert not any(seed in seeds for seed in held)
    # The same rows over bf16 elements: the older seeds name load policies,
    # the retention family twins none of them, and the rows join the
    # reduction tile family's seeds, right after its primary seed.
    bound, seeds, held = _residual_seeds(torch.bfloat16)
    assert (
        CuteRowStreamRetentionHeuristic.name
        not in bound.config_spec.autotuner_heuristics
    )
    primary = seeds.index(
        CuteReductionTileHeuristic.get_seed_config(
            bound.env, bound.host_function.device_ir
        )
    )
    assert [seeds.index(seed) for seed in held] == [primary + 1, primary + 2]


def _rolled_persistent_seeds(bound: Any) -> list[helion.Config]:
    """The compiler seeds that spell a persistent row normalization rolls."""
    spec = bound.config_spec
    return [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("reduction_loops") == [None]
        and spec.normalized_config(seed).config["reduction_loops"] != [None]
    ]


def test_a_row_past_the_cap_that_rolls_takes_no_one_vector_seed() -> None:
    # An argmax keeps its combine within a warp, so normalization rolls its
    # 2048-wide row whatever the threads.  Without the past-cap check of
    # multiwarp_vector_row_seed_config the reduction tile family would add
    # the one-vector rows (256 x 8, 128 x 16), which normalize to its loop of
    # 32.
    kernel = helion.kernel(backend="cute", static_shapes=True)(argmax_rows)
    bound = cpu_bind(kernel, (torch.empty(_ROWS, _R, dtype=torch.bfloat16),))
    assert CuteReductionTileHeuristic.name in bound.config_spec.autotuner_heuristics
    assert _rolled_persistent_seeds(bound) == []
