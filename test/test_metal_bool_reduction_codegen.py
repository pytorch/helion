from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal_bool_reduction import row_flags
from helion._testing.metal_bool_reduction import tile_flags

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def test_any_lane_fold_and_all_mask() -> None:
    # 79 columns take two values per lane with this 128-thread budget (two rows).
    config = helion.Config(block_sizes=[2], num_warps=4, reduction_loops=[None])
    msl = render_msl(row_flags, (torch.empty(7, 79),), config)
    body = msl.split("kernel void ", 1)[1]
    assert body.count("static_cast<bool>(helion_red::group_any(") == 2
    assert "threadgroup int _red_scratch[4];" in body
    assert body.count(" | static_cast<int>(") == 2
    # Neither the predicate nor its negation may count padded columns.
    assert body.count(" : static_cast<bool>(false));") == 4


def test_any_rolled_accumulator() -> None:
    config = helion.Config(block_sizes=[2], reduction_loops=[64])
    msl = render_msl(row_flags, (torch.empty(7, 137),), config)
    body = msl.split("kernel void ", 1)[1]
    assert body.count(" = int(false);") == 2
    assert body.count("_acc | static_cast<int>(") == 2
    assert body.count("static_cast<bool>(helion_red::group_any(") == 2
    assert body.rindex("for (int roffset_") < body.rindex("helion_red::group_any(")


def test_any_on_a_user_tile() -> None:
    config = helion.Config(block_sizes=[64, 2], num_threads=[64, 2])
    msl = render_msl(tile_flags, (torch.empty(7, 139, dtype=torch.bool),), config)
    body = msl.split("kernel void ", 1)[1]
    assert body.index("for (int offset_") < body.index("helion_red::group_any(")
    assert body.count("tid, 0, 64, _TG_SIZE_X, _TG_SIZE_Y, _TG_SIZE_Z)") == 2
