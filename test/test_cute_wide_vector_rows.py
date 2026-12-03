"""Persistent rows past the reduction thread cap as one vector per thread.

A rollable reduction dim (``rdim = in1[:].size(0)``, as helion.inductor names
an rdim past 1024 elements) rolled past CuTe's 1024-thread cap whatever the
config said, so a 2048-wide row could not take the layout a factory-sized row
of the same width takes: 256 threads of one 16-byte packet each, the row held
in registers across its sweeps.  The threads, not the extent, now meet the
cap (``cute_config_forms_wide_vector_row``).  CPU codegen only.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.backend import CuteBackend
from helion._testing.cute_codegen import cpu_bind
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
