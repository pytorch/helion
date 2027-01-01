"""CPU semantics and Helion tracing for tensor selection decompositions."""

from __future__ import annotations

import ast
import copy
import operator
import re
import sys
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from test.cute_population_contracts import _target

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import topk_store_mask
from helion._compiler.cute.selection.selection_coarse import coarse_rank_full_keys
from helion._compiler.cute.selection.selection_coarse import coarse_rank_guard
from helion._compiler.cute.selection.selection_coarse import coarse_rank_keys
from helion._compiler.cute.selection.selection_coarse import coarse_rank_recover
from helion._compiler.cute.selection.selection_coarse import trace_coarse_rank_selection
from helion._compiler.cute.selection.selection_network import selection_network
from helion._compiler.device_ir import IfGraphInfo
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl
from helion.language import _tracing_ops
from helion.language import creation_ops
from helion.language import view_ops

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only


def test_topk_aliased_destination_keeps_consumer_refusal():
    """Without disjoint storage, the fallback cannot reduce selected lanes."""

    @helion.kernel(autotune_effort="none", static_shapes=True)
    def topk_sum_aliased(x: torch.Tensor) -> torch.Tensor:
        out = x[:, 0]
        for tile in hl.tile(x.size(0)):
            top_vals, _ = torch.topk(x[tile, :], 4, dim=-1)
            out[tile] = top_vals.sum(-1)
        return out

    with cpu_render_target():
        bound = cpu_bind(topk_sum_aliased, (torch.empty(40, 64),))
        config = bound.config_spec.default_config()
        config.config["block_sizes"] = [8]
        with pytest.raises(helion.exc.BackendUnsupported, match="torch.topk output"):
            bound.to_code(config)


def _topk_under_a_range_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        hl.store(out, [tile, slice(None)], values, extra_mask=hl.arange(4)[None, :] < 2)
    return out


def _topk_under_a_range_mask_of_every_column(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        every = hl.arange(4)[None, :] >= 0
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_a_range_against_a_tensor_of_a_number(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        every = hl.arange(4)[None, :] >= torch.tensor(0)
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_a_range_against_a_fill_of_a_literal_shape(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        every = hl.arange(4)[None, :] >= hl.zeros([1, 4], dtype=torch.int32)
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_a_range_against_zeros_like_it(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        columns = hl.arange(4)[None, :]
        hl.store(
            out,
            [tile, slice(None)],
            values,
            extra_mask=columns >= torch.zeros_like(columns),
        )
    return out


def _topk_under_a_range_against_a_fill_of_the_tiles_shape(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        every = hl.arange(4)[None, :] >= hl.zeros([tile, 4], dtype=torch.int32)
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_a_range_below_a_fill_of_a_literal_shape(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        first_two = hl.arange(4)[None, :] < hl.full([1, 4], 2, dtype=torch.int32)
        hl.store(out, [tile, slice(None)], values, extra_mask=first_two)
    return out


def _topk_under_a_range_below_a_fill_of_the_tiles_shape(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        first_two = hl.arange(4)[None, :] < hl.full([tile, 4], 2, dtype=torch.int32)
        hl.store(out, [tile, slice(None)], values, extra_mask=first_two)
    return out


def _topk_under_a_range_spread_to_the_tile(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        every = hl.arange(4)[None, :].expand(values.size(0), 4) >= 0
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_a_range_spread_as_the_values(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        every = hl.arange(4)[None, :].expand_as(values) >= 0
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_a_view_of_a_spread_range(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        spread = hl.arange(4)[None, :].expand(values.size(0), 4)
        every = (spread.reshape(values.size(0), 4) >= 0).view(-1, 4)
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_the_first_two_of_a_range_spread_to_the_tile(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        first_two = hl.arange(4)[None, :].expand(values.size(0), 4) < 2
        hl.store(out, [tile, slice(None)], values, extra_mask=first_two)
    return out


def _topk_under_a_range_added_to_the_tiles_index(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        every = hl.arange(4)[None, :] + tile.index[:, None] >= 0
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_a_range_added_to_zeros_of_the_tiles_index(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        every = hl.arange(4)[None, :] + tile.index[:, None] * 0 >= 0
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_a_range_below_a_row_length(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        shorter = hl.arange(4)[None, :] < flags[tile, 0:1]
        hl.store(out, [tile, slice(None)], values, extra_mask=shorter)
    return out


def _topk_under_a_range_mask_of_no_column(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        hl.store(out, [tile, slice(None)], values, extra_mask=hl.arange(4)[None, :] < 0)
    return out


def _topk_under_a_row_flag_and_a_range_mask_of_every_column(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        keep = (hl.arange(4)[None, :] + 1 > 0) & (flags[tile, 0:1] > 0)
        hl.store(out, [tile, slice(None)], values, extra_mask=keep)
    return out


def _topk_under_a_floor_divided_range(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        every = hl.arange(4)[None, :] // 5 == 0
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_no_column_of_a_range_and_a_loaded_row(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        none = (hl.arange(4)[None, :] < 0) & (flags[tile, :] > 0)
        hl.store(out, [tile, slice(None)], values, extra_mask=none)
    return out


def _topk_under_every_column_of_a_range_or_a_loaded_row(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        every = (hl.arange(4)[None, :] >= 0) | (flags[tile, :] > 0)
        hl.store(out, [tile, slice(None)], values, extra_mask=every)
    return out


def _topk_under_a_loaded_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        hl.store(out, [tile, slice(None)], values, extra_mask=flags[tile, :] > 0)
    return out


def _topk_under_a_row_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        hl.store(out, [tile, slice(None)], values, extra_mask=flags[tile, 0:1] > 0)
    return out


def _topk_under_a_spread_row_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        spread = (flags[tile, 0:1] > 0).expand(-1, 4)
        hl.store(out, [tile, slice(None)], values, extra_mask=spread)
    return out


def _topk_under_a_mask_of_one_fill(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        keep = hl.full([tile, 4], True, dtype=torch.bool)
        hl.store(out, [tile, slice(None)], values, extra_mask=keep)
    return out


def _topk_under_an_empty_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        drop = hl.zeros([tile, 4], dtype=torch.bool)
        hl.store(out, [tile, slice(None)], values, extra_mask=drop)
    return out


def _topk_under_a_mask_of_torch_ones(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        keep = torch.ones([tile, 4], dtype=torch.bool, device=x.device)
        hl.store(out, [tile, slice(None)], values, extra_mask=keep)
    return out


def _topk_under_a_repeated_row_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        spread = (flags[tile, 0:1] > 0).repeat(1, 4)
        hl.store(out, [tile, slice(None)], values, extra_mask=spread)
    return out


def _topk_under_a_spread_and_a_loaded_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        keep = (flags[tile, 0:1] > 0).expand(-1, 4) & (flags[tile, :] > -0.5)
        hl.store(out, [tile, slice(None)], values, extra_mask=keep)
    return out


def _topk_under_a_viewed_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        viewed = (flags[tile, :] > 0).view(-1, 4)
        hl.store(out, [tile, slice(None)], values, extra_mask=viewed)
    return out


def _topk_under_a_scanned_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        seen = torch.cumsum(flags[tile, :], dim=-1) > 0
        hl.store(out, [tile, slice(None)], values, extra_mask=seen)
    return out


def _topk_through_a_range_under_a_loaded_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        hl.store(out, [tile, hl.arange(4)], values, extra_mask=flags[tile, :] > 0)
    return out


def _topk_through_a_range_under_a_sorted_loaded_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        ordered, _ = torch.sort(flags[tile, :], dim=-1)
        picked = ordered > 0
        hl.store(out, [tile, hl.arange(4)], values, extra_mask=picked)
    return out


def _topk_under_a_mask_loaded_through_a_range(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        picked = hl.load(flags, [tile, hl.arange(4)]) > 0
        hl.store(out, [tile, slice(None)], values, extra_mask=picked)
    return out


def _topk_through_a_range_under_a_mask_loaded_through_a_range(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        values, _ = torch.topk(x[tile, :], 4, dim=-1)
        picked = hl.load(flags, [tile, hl.arange(4)]) > 0
        hl.store(out, [tile, hl.arange(4)], values, extra_mask=picked)
    return out


def _doubled_rows_beside_a_topk_under_a_loaded_mask(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        hl.store(second, [tile, slice(None)], values, extra_mask=flags[tile, :] > 0)
    return first


def _doubled_rows_beside_a_topk_under_a_range_mask(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        last_two = hl.arange(4)[None, :] >= 2
        hl.store(second, [tile, slice(None)], values, extra_mask=last_two)
    return first


def _doubled_rows_beside_a_topk_under_row_lengths(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        shorter = hl.arange(4)[None, :] < flags[tile, 0:1]
        hl.store(second, [tile, slice(None)], values, extra_mask=shorter)
    return first


def _doubled_rows_beside_a_topk_under_a_sorted_loaded_mask(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        ordered, _ = torch.sort(flags[tile, :], dim=-1)
        picked = ordered > 0
        hl.store(second, [tile, slice(None)], values, extra_mask=picked)
    return first


def _doubled_rows_beside_a_topk_under_a_scanned_mask(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        seen = torch.cumsum(flags[tile, :], dim=-1) > 0
        hl.store(second, [tile, slice(None)], values, extra_mask=seen)
    return first


def _doubled_rows_beside_a_topk_under_its_first_loaded_flags(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        first_two = (hl.arange(4)[None, :] < 2) & (flags[tile, :] > 0)
        hl.store(second, [tile, slice(None)], values, extra_mask=first_two)
    return first


def _doubled_rows_beside_a_topk_under_its_last_loaded_flags(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        last_two = (hl.arange(4)[None, :] >= 2) & (flags[tile, :] > 0)
        hl.store(second, [tile, slice(None)], values, extra_mask=last_two)
    return first


def _doubled_rows_beside_a_topk_under_a_scan_of_ones(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        counted = torch.cumsum(torch.ones_like(flags[tile, :]), dim=-1) > 2
        hl.store(second, [tile, slice(None)], values, extra_mask=counted)
    return first


def _doubled_rows_beside_a_topk_under_a_scan_of_a_range(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        summed = torch.cumsum(hl.arange(4)[None, :], dim=-1) > 2
        hl.store(second, [tile, slice(None)], values, extra_mask=summed)
    return first


def _doubled_rows_beside_a_topk_under_a_loaded_row_and_a_scan_of_a_range(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        summed = torch.cumsum(hl.arange(4)[None, :], dim=-1) > 2
        hl.store(
            second,
            [tile, slice(None)],
            values,
            extra_mask=(flags[tile, :] > 0) & summed,
        )
    return first


def _doubled_rows_beside_a_topk_under_a_scan_of_a_range_and_a_loaded_row(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        summed = torch.cumsum(hl.arange(4)[None, :], dim=-1) > 2
        hl.store(
            second,
            [tile, slice(None)],
            values,
            extra_mask=summed & (flags[tile, :] > 0),
        )
    return first


def _doubled_rows_beside_a_topk_under_a_false_fill_and_a_loaded_row(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        no_flag = hl.full([tile, 4], False, dtype=torch.bool) & (flags[tile, :] > 0)
        hl.store(second, [tile, slice(None)], values, extra_mask=no_flag)
    return first


def _doubled_rows_beside_a_topk_under_a_true_fill_or_a_loaded_row(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        every_flag = hl.full([tile, 4], True, dtype=torch.bool) | (flags[tile, :] > 0)
        hl.store(second, [tile, slice(None)], values, extra_mask=every_flag)
    return first


def _doubled_rows_beside_a_topk_under_a_doubled_range(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        steps = hl.arange(4)
        # 2 ** 40 calls for a walk that computes an operand each time it is
        # read.
        for _step in hl.static_range(40):
            steps = steps + steps
        hl.store(
            second,
            [tile, slice(None)],
            values,
            extra_mask=steps[None, :] >= 0,
        )
    return first


def _doubled_rows_beside_a_topk_under_a_mask_of_one_fill(
    x: torch.Tensor,
    y: torch.Tensor,
    flags: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        first[tile, :] = x[tile, :] * 2
    for tile in hl.tile(y.size(0)):
        values, _ = torch.topk(y[tile, :], 4, dim=-1)
        keep = hl.full([tile, 4], True, dtype=torch.bool)
        hl.store(second, [tile, slice(None)], values, extra_mask=keep)
    return first


def _topk_store_code(
    fn: object, static_shapes: bool, args: tuple[torch.Tensor, ...] | None = None
) -> str:
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=static_shapes, autotune_effort="none"
    )
    if args is None:
        args = (torch.randn(3, 16), torch.randn(3, 4), torch.zeros(3, 4))
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        return bound.to_code(bound.config_spec.default_config())


def _store_guard_equalities(code: str) -> list[str]:
    """The equalities in the guards of the kernel's stores."""
    guards = [
        node.test
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.If) and ".store(" in ast.unparse(node.body[0])
    ]
    return [
        ast.unparse(node)
        for guard in guards
        for node in ast.walk(guard)
        if isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.Eq)
    ]


_FLAG_LOAD = "(indices_2) * cutlass.Int32(flags.layout.stride[1])"


def _top_1_under_a_range_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        value, _ = torch.topk(x[tile, :], 1, dim=-1)
        hl.store(out, [tile, slice(None)], value, extra_mask=hl.arange(4)[None, :] < 2)
    return out


def _top_1_through_a_range_under_a_loaded_mask(
    x: torch.Tensor, flags: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        value, _ = torch.topk(x[tile, :], 1, dim=-1)
        hl.store(out, [tile, hl.arange(4)], value, extra_mask=flags[tile, :] > 0)
    return out


def _top_1_beside_a_pointer(
    x: torch.Tensor, pointers: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        value, _ = torch.topk(x[tile, :], 1, dim=-1)
        hl.store(out, [tile, slice(None)], value, extra_mask=x[tile, :4] > 0)
        other = hl.stacktensor_like(out, pointers[0])
        other[tile, :] = out[tile, :]
    return out


def test_a_pointer_beside_a_repeated_top_1_leaves_it_in_one_lane():
    """The pointer leads to other memory here (``hl.store`` asks for that), but the
    compiler cannot tell, and no pass over the lanes would keep the order of the two."""
    args = torch.randn(3, 16), torch.zeros(1, dtype=torch.uint64), torch.zeros(3, 4)
    code = _topk_store_code(_top_1_beside_a_pointer, True, args)
    assert re.search(r"indices_\d+ - 0 < 1", code)


def test_a_repeated_top_1_needs_the_lanes_of_its_flags():
    """Every lane holds a top-1 that a store repeats along a row. With symbolic
    shapes the range of 4 is not known to be the row: it takes the lanes of the
    tile of 4 rows, which would store whole rows."""
    # ``test_a_top_1_is_repeated_under_a_range_mask`` has the values.
    static = [_top_1_under_a_range_mask, _top_1_through_a_range_under_a_loaded_mask]
    for fn in static:
        assert ".store(" in _topk_store_code(fn, True)
    with pytest.raises(helion.exc.BackendUnsupported, match="under an extra_mask"):
        _topk_store_code(_top_1_under_a_range_mask, False)
    # Refused as well, and generated again with this one in one lane, which stores one
    # column (KNOWN_GAPS.md, cute-top-1-into-memory-that-another-access-may-touch).
    code = _topk_store_code(_top_1_through_a_range_under_a_loaded_mask, False)
    assert "indices_1 - 0 < 1 and" in code


def _top_1_and_a_store_that_all_lanes_share(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        column = y[row, :] - 1000
        mask = (column - 1).abs() == 1
        hl.store(out, [row, slice(None)], value, extra_mask=mask)
        hl.store(out, [row.index[:, None], 2], y[row, :], extra_mask=column == 0)


def _top_1_and_a_store_through_a_masked_index(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(4, block_size=1):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        column = y[row, :] - 1000
        mask = (column - 1).abs() == 1
        hl.store(out, [row, slice(None)], value, extra_mask=mask)
        rows = row.index[:, None]
        low = hl.load(row.index, [slice(None), None], extra_mask=rows < 2)
        in_the_third = (column == 0) & (rows == 2)
        hl.store(out, [low + 2, 2], y[row, :], extra_mask=in_the_third)


def _top_1_through_loaded_positions(
    x: torch.Tensor, positions: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        place = [row.index[:, None], positions[row, :]]
        hl.store(out, place, value, extra_mask=row.index[:, None] < 4)


def _top_1_through_an_order(
    x: torch.Tensor, order: torch.Tensor, out: torch.Tensor
) -> None:
    for row, column in hl.tile([x.size(0), order.size(0)]):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        hl.store(out, [row, order[column]], value, extra_mask=row.index[:, None] < 3)


def _top_1_in_a_loop_from_below_zero(
    x: torch.Tensor, order: torch.Tensor, out: torch.Tensor
) -> None:
    for tile in hl.tile(-2, 2):
        value, _ = torch.topk(x[0, :], 1)
        hl.store(out, [tile, slice(None)], value, extra_mask=tile.index[:, None] < 1)


def _top_1_and_a_store_that_counts_from_the_end(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        column = y[row, :] - 1000
        hl.store(out, [row, slice(None)], value, extra_mask=column == 2)
        place = [row.index.unsqueeze(1), row.begin - 6]
        hl.store(out, place, y[row, :], extra_mask=column == 0)


def _top_1_in_a_row_that_counts_from_the_end(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(4, block_size=1):
        value, _ = torch.topk(x[row.begin, :], 1)
        mask = (y[row.begin, :] - 1001).abs() == 1
        hl.store(out, [row.begin - 4, slice(None)], value, extra_mask=mask)
        place = [row.index.unsqueeze(1), 2]
        hl.store(out, place, y[row, :], extra_mask=y[row, :] == 1000)


def _top_1_under_a_mask_of_its_rows(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        hl.store(out, [row, slice(None)], value, extra_mask=row.index[:, None] < 2)


def _top_1_along_another_tile(
    x: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> None:
    for tile in hl.tile(2):
        value, index = torch.topk(x[0, :], 1)
        left[tile] = value
        hl.store(right, [tile], index.float(), extra_mask=tile.index == 0)


def _top_1_along_another_tile_ahead_of_a_store(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for tile in hl.tile(2):
        value, _ = torch.topk(x[0, :], 1)
        out[tile] = value
        out[tile.index + 1] = y[0, tile]


def _top_1_in_rows_that_overlap(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        out[row, 0, :] = value
        out[row, 1, :] = y[row, :]


def _top_1_ahead_of_another_tensor(
    x: torch.Tensor, y: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        left[row, :] = value
        hl.store(right, [row, slice(None)], y[row, :], extra_mask=y[row, :] > 0)


def _top_1_along_another_tile_under_a_loaded_mask(
    x: torch.Tensor,
    flags: torch.Tensor,
    out: torch.Tensor,
    order: torch.Tensor,
    turned: torch.Tensor,
    deep: torch.Tensor,
    deeper: torch.Tensor,
    ranged: torch.Tensor,
    sized: torch.Tensor,
    filled: torch.Tensor,
    divided: torch.Tensor,
    expanded: torch.Tensor,
    one: int,
    eight: int,
) -> None:
    for row, column in hl.tile([x.size(0), 8]):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        mask = flags[row, column] > 0
        hl.store(out, [row, column], value, extra_mask=mask)
        hl.store(turned, [row, order[column]], value, extra_mask=mask)
        hl.store(deep, [row, order[column], 0], value, extra_mask=mask)
        rows, first = row.index[:, None], hl.full([1], 0, dtype=torch.int64)
        hl.store(deeper, [rows, order[column], first], value, extra_mask=mask)
        first = hl.arange(0, 1, 1, dtype=torch.int64)
        hl.store(ranged, [rows, order[column], first], value, extra_mask=mask)
        first = hl.full([one], 0, dtype=torch.int64)
        hl.store(sized, [rows, order[column], first], value, extra_mask=mask)
        first = hl.full([eight], 0, dtype=torch.int64)
        hl.store(filled, [rows, order[column], first], value, extra_mask=mask)
        first = hl.full([eight // 8], 0, dtype=torch.int64)
        hl.store(divided, [rows, order[column], first], value, extra_mask=mask)
        first = hl.arange(1, dtype=torch.int64).expand(8)
        hl.store(expanded, [rows, order[column], first], value, extra_mask=mask)


def _top_1_along_another_tile_beside_a_range(
    x: torch.Tensor, flags: torch.Tensor, order: torch.Tensor, out: torch.Tensor
) -> None:
    for row, column in hl.tile([x.size(0), 8]):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        place = [row.index[:, None], order[column], hl.arange(8, dtype=torch.int64)]
        hl.store(out, place, value, extra_mask=flags[row, column] > 0)


def _top_1_along_another_tile_beside_a_range_of_the_outer_loop(
    x: torch.Tensor, flags: torch.Tensor, order: torch.Tensor, out: torch.Tensor
) -> None:
    for row, column in hl.tile([x.size(0), 8]):
        behind = hl.arange(8, dtype=torch.int64)
        for _ in hl.grid(1):
            value, _index = torch.topk(x[row, :], 1, dim=-1)
            place = [row.index[:, None], order[column], behind]
            hl.store(out, place, value, extra_mask=flags[row, column] > 0)


def _top_1_along_another_tile_beside_a_slice(
    x: torch.Tensor, flags: torch.Tensor, order: torch.Tensor, out: torch.Tensor
) -> None:
    for row, column in hl.tile([x.size(0), 8]):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        place = [row.index[:, None], order[column], order[:]]
        hl.store(out, place, value, extra_mask=flags[row, column] > 0)


def _top_1_through_two_slices_of_two_lengths(
    x: torch.Tensor, order: torch.Tensor, out: torch.Tensor, n: int
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        hl.store(out, [row.index[:, None], order[:], order[:n]], value)


def _top_1_through_a_range_and_a_slice_of_two_lengths(
    x: torch.Tensor, order: torch.Tensor, out: torch.Tensor, n: int
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        places = 7 - hl.arange(8, dtype=torch.int64)
        hl.store(out, [row.index[:, None], places, order[:n]], value)


def _top_1_through_a_slice_and_a_range(
    x: torch.Tensor, order: torch.Tensor, out: torch.Tensor, n: int
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        behind = hl.arange(8, dtype=torch.int64)
        hl.store(out, [row.index[:, None], order[:], behind], value)


def _top_1_through_two_slices_and_a_range(
    x: torch.Tensor, order: torch.Tensor, out: torch.Tensor, n: int
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        behind = hl.arange(8, dtype=torch.int64)
        hl.store(out, [row.index[:, None], order[:], order[:n], behind], value)


def _top_1_along_two_other_tiles(
    x: torch.Tensor, flags: torch.Tensor, order: torch.Tensor, out: torch.Tensor
) -> None:
    for row, column, slot in hl.tile([x.size(0), 8, 8]):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        place = [row.index[:, None], order[column], order[slot]]
        hl.store(out, place, value, extra_mask=flags[row, column] > 0)


def _top_1_along_another_tile_and_the_index_of_a_third(
    x: torch.Tensor, flags: torch.Tensor, order: torch.Tensor, out: torch.Tensor
) -> None:
    for row, column, slot in hl.tile([x.size(0), 8, 8]):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        place = [row.index[:, None], order[column], slot.index]
        # (A mask along ``column`` is refused beside ``slot``.)
        hl.store(out, place, value)


def _top_1_along_another_tile_beside_a_range_apart_from_a_tile(
    x: torch.Tensor, flags: torch.Tensor, order: torch.Tensor, out: torch.Tensor
) -> None:
    for plane, row, column in hl.tile([1, x.size(0), 8]):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        behind = hl.arange(8, dtype=torch.int64)
        place = [plane, 0, row.index[:, None], order[column], behind]
        hl.store(out, place, value, extra_mask=flags[row, column] > 0)


def _top_1_through_positions_behind_a_tile(
    x: torch.Tensor, positions: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(out.size(1)):
        value, _ = torch.topk(x[0, :], 1)
        plane = hl.full([1], 0, dtype=torch.int64)
        hl.store(out, [plane, row, positions[None, :]], value)


def _top_1_along_another_tile_apart_from_a_range(
    x: torch.Tensor, order: torch.Tensor, out: torch.Tensor
) -> None:
    for row, column in hl.tile([x.size(0), 8]):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        place = [order[column], 0, row.index[:, None], hl.arange(8, dtype=torch.int64)]
        hl.store(out, place, value)


def _runs_as_in_eager_mode(
    fn: Callable[..., None], args: tuple[torch.Tensor, ...], **config: list[int]
) -> str:
    """Run the generated code in the CPU thread model. Two arguments may be views of one
    tensor, which they stay in the copy for eager mode."""
    expected = copy.deepcopy(args)
    helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(*expected)
    with mock_cuda_unavailable():
        bound = cpu_bind(helion.kernel(fn, backend="cute", static_shapes=True), args)
        widths = [1] * len(config["num_threads"])
        code = bound.to_code(helion.Config(cute_vector_widths=widths, **config))
    execute_thread_program(code, args)
    for value, reference in zip(args, expected, strict=True):
        assert torch.equal(value, reference), code
    return code


def test_a_top_1_fills_its_columns_only_if_nothing_else_touches_them():
    """In each of these kernels, one lane stores the top-1 into one column, and later
    stores or masks leave no other column to fill.  If each lane stored it, one lane would
    store it over what the lane ahead of it has stored behind it: at a place that all
    lanes share, also one that counts from the end, through another tile, by a second name
    of the memory, and into a row that overlaps the next one (KNOWN_GAPS.md,
    cute-top-1-into-memory-that-another-access-may-touch)."""
    x, y = torch.arange(1.0, 9.0).repeat(4, 1), 1000 + torch.arange(8.0).repeat(4, 1)
    one, two = torch.zeros(4, 9), torch.zeros(3)
    in_one_lane = {"block_sizes": [1], "num_threads": [1, 1]}
    _runs_as_in_eager_mode(
        _top_1_and_a_store_that_all_lanes_share, (x, y, x + 100), **in_one_lane
    )
    # Row 0 stores 1000 into column 2, the sixth from the end.
    flags = torch.tensor([[1000.0, 1001, 1002, 1001, 1001, 1001, 1001, 1001]])
    _runs_as_in_eager_mode(
        _top_1_and_a_store_that_counts_from_the_end,
        (x[:1], flags, x[:1] * 3),
        **in_one_lane,
    )
    _runs_as_in_eager_mode(
        _top_1_in_rows_that_overlap, (x, y, one.unfold(1, 8, 1)), **in_one_lane
    )
    _runs_as_in_eager_mode(
        _top_1_in_a_row_that_counts_from_the_end, (x, y, x * 5), num_threads=[1]
    )
    # Row 2 stores 1000 into column 2, at the index 0 + 2.
    flags = torch.full((4, 8), 1001.0)
    flags[:, 0], flags[2, 2] = 1000, 1002
    _runs_as_in_eager_mode(
        _top_1_and_a_store_through_a_masked_index, (x, flags, x * 7), num_threads=[1]
    )
    in_two_lanes = {"block_sizes": [2], "num_threads": [1, 8]}
    _runs_as_in_eager_mode(
        _top_1_along_another_tile, (x, two[:2], two[1:]), **in_two_lanes
    )
    _runs_as_in_eager_mode(
        _top_1_along_another_tile_ahead_of_a_store, (x, y, two), **in_two_lanes
    )


def test_a_top_1_fills_its_columns_under_a_mask_of_its_rows():
    """``row.index[:, None]`` is a load, but it reads no memory."""
    args = (torch.arange(1.0, 9.0).repeat(4, 1), torch.zeros(4, 8))
    _runs_as_in_eager_mode(
        _top_1_under_a_mask_of_its_rows, args, block_sizes=[2], num_threads=[1, 1]
    )


@pytest.mark.parametrize(
    ("fn", "positions", "width", "config"),
    [
        (
            _top_1_through_loaded_positions,
            [[2, -1, -1, -1, -1, 9, -1, -1]] * 4,
            8,
            {"block_sizes": [1], "num_threads": [1, 1]},
        ),
        # The mask of the partial tile of seven stands beside the bounds.
        (
            _top_1_through_an_order,
            [2, 8, -1, 0, 8, 8, 8],
            8,
            {"block_sizes": [1, 8], "num_threads": [1, 1, 1]},
        ),
        # The one column has the address 0 at any position.
        (
            _top_1_through_an_order,
            [-1, 1, 1, -1, 1, 1, 1, 1],
            1,
            {"block_sizes": [1, 8], "num_threads": [1, 1, 1]},
        ),
        (
            _top_1_in_a_loop_from_below_zero,
            [0],
            8,
            {"block_sizes": [4], "num_threads": [1, 1]},
        ),
    ],
)
def test_a_top_1_stores_nothing_outside_its_tensor(
    fn: Callable[..., None],
    positions: list[int] | list[list[int]],
    width: int,
    config: dict[str, list[int]],
):
    """Each lane stores its own column, where one lane alone could count on its place."""
    x, buffer = torch.arange(1.0, 9.0).repeat(4, 1), torch.zeros(8, 10)
    inside = torch.zeros(8, 10, dtype=torch.bool)
    inside[2:6, 1 : 1 + width] = True
    code = _runs_as_in_eager_mode(
        fn, (x, torch.tensor(positions), buffer[2:6, 1 : 1 + width]), **config
    )
    assert not buffer[~inside].any(), code


def test_a_top_1_fills_its_columns_only_in_memory_that_is_known_to_be_apart():
    """A module of the ahead-of-time cache checks no call, so ``left`` and ``right`` may
    be views of one buffer there, though they are not in the call that it is made for."""
    x, y = torch.arange(1.0, 9.0).repeat(4, 1), 1000 + torch.arange(8.0).repeat(4, 1)
    config = helion.Config(block_sizes=[1], num_threads=[1, 1])
    apart, buffer = (torch.zeros(4, 9), torch.zeros(4, 9)), torch.zeros(4, 9)
    with mock_cuda_unavailable():
        kernel = helion.kernel(
            _top_1_ahead_of_another_tensor, backend="cute", static_shapes=True
        )
        bound = cpu_bind(kernel, (x, y, apart[0][:, :8], apart[1][:, 1:]))
        checked = bound.to_code(config)
        with bound.env.without_storage_facts():
            unchecked = bound.to_code(config)
    execute_thread_program(checked, (x, y, apart[0][:, :8], apart[1][:, 1:]))
    assert torch.equal(apart[0][:, :8], torch.full((4, 8), 8.0))
    execute_thread_program(unchecked, (x, y, buffer[:, :8], buffer[:, 1:]))
    assert torch.equal(buffer, torch.cat([torch.full((4, 1), 8.0), y], 1))


@pytest.mark.parametrize("threads", [[1, 1, 1], [1, 8, 1], [1, 1, 8]])
def test_a_top_1_along_another_tile_takes_the_flags_of_its_columns(threads: list[int]):
    """Each column is stored under its own flag, by a lane that has the column, also with
    an index behind it that is the same place for all of them."""
    x, flags = torch.arange(1.0, 9.0).repeat(4, 1), (torch.arange(32) % 3).view(4, 8)
    out, turned = torch.full((4, 8), -1.0), torch.full((4, 8), -1.0)
    deep = [torch.full((4, 8, 2), -1.0) for _ in range(7)]
    args = (x, flags.float(), out, torch.arange(7, -1, -1), turned, *deep, 1, 8)
    with mock_cuda_unavailable():
        bound = cpu_bind(
            helion.kernel(
                _top_1_along_another_tile_under_a_loaded_mask,
                backend="cute",
                static_shapes=True,
            ),
            args,
        )
        code = bound.to_code(helion.Config(block_sizes=[1, 8], num_threads=threads))
    execute_thread_program(code, args)
    assert torch.equal(out, torch.where(flags > 0, 8.0, -1.0)), code
    assert torch.equal(turned, out.flip(1)), code
    for one in deep:
        assert torch.equal(one[..., 0], turned), code
        assert torch.equal(one[..., 1], torch.full((4, 8), -1.0)), code


@pytest.mark.parametrize(
    ("fn", "blocks", "one_lane"),
    [
        (_top_1_along_another_tile_beside_a_range, [1, 8], np.s_[:0]),
        (_top_1_along_another_tile_beside_a_range_of_the_outer_loop, [1, 8], np.s_[:0]),
        (
            _top_1_along_another_tile_beside_a_range_apart_from_a_tile,
            [1, 1, 8],
            np.s_[:0],
        ),
        (_top_1_along_another_tile_beside_a_slice, [1, 8], np.s_[:0]),
        (_top_1_along_two_other_tiles, [1, 8, 8], np.s_[:, 7]),
        (_top_1_along_another_tile_and_the_index_of_a_third, [1, 8, 8], np.s_[..., 0]),
    ],
)
def test_a_top_1_stores_nothing_where_no_lane_has_all_of_its_indices(
    fn: Callable[..., None], blocks: list[int], one_lane: tuple[slice | int, ...]
):
    """Eager mode stores at ``[row, order[j], j]`` for each flagged ``j``.  Here one lane
    stores for ``j = 0`` alone (KNOWN_GAPS.md,
    cute-top-1-into-memory-that-another-access-may-touch), and one of each other tile
    for that ``j``.  If every lane did, they would store at ``[row, order[j], k]`` for
    the ``k`` of other lanes."""
    flags = (torch.arange(32) % 3).view(4, 8)
    x, out = torch.arange(1.0, 9.0).repeat(4, 1), torch.full((4, 8, 8), -1.0)
    apart = fn is _top_1_along_another_tile_beside_a_range_apart_from_a_tile
    shown = out[None, None] if apart else out
    args = (x, flags.float(), torch.arange(7, -1, -1), shown)
    expected = copy.deepcopy(args)
    helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(*expected)
    with mock_cuda_unavailable():
        bound = cpu_bind(helion.kernel(fn, backend="cute", static_shapes=True), args)
        threads = [1] * (len(blocks) + 1)
        code = bound.to_code(helion.Config(block_sizes=blocks, num_threads=threads))
    execute_thread_program(code, args)
    stored, eager = out != -1, expected[-1].view_as(out) != -1
    assert (stored & eager).any(), code
    stored[one_lane] = False
    assert eager[stored].all(), code


@pytest.mark.parametrize(
    ("fn", "static_shapes", "threads"),
    [
        (_top_1_through_two_slices_of_two_lengths, True, [1, 1, 1]),
        (_top_1_through_two_slices_of_two_lengths, False, [1, 1, 1]),
        (_top_1_through_a_range_and_a_slice_of_two_lengths, True, [1, 1, 1]),
        (_top_1_through_two_slices_and_a_range, True, [1, 1, 1]),
        # With static shapes, the slice and the range have one row of lanes.
        (_top_1_through_a_slice_and_a_range, False, [1, 1]),
    ],
)
def test_a_top_1_stores_no_pair_of_indices_of_two_lengths(
    fn: Callable[..., None], static_shapes: bool, threads: list[int]
):
    """Eager mode pairs the elements at one position ``k`` of both index tensors, as in
    ``[row, order[k], order[k]]`` or ``[row, order[k], k]``.  ``order[:n]`` has lanes of
    its own here, as ``n`` is no constant, and so has a range beside a row of symbolic
    length.  Of the lanes of the sorted row, only the first one stores, where ``order``
    has 7.  If all did, ``out`` would have pairs of elements at any two positions."""
    dims = 3 if fn is _top_1_through_two_slices_and_a_range else 2
    x, out = torch.arange(1.0, 9.0).repeat(4, 1), torch.full([4] + [8] * dims, -1.0)
    args = (x, torch.arange(7, -1, -1), out, 8)
    with mock_cuda_unavailable():
        kernel = helion.kernel(fn, backend="cute", static_shapes=static_shapes)
        code = cpu_bind(kernel, args).to_code(
            helion.Config(block_sizes=[1], num_threads=threads)
        )
    execute_thread_program(code, args)
    assert (out[:, :7] == -1).all() and (out[:, 7] == 8).any(), code


@pytest.mark.parametrize(
    ("fn", "shape", "blocks"),
    [
        (_top_1_along_another_tile_apart_from_a_range, (8, 1, 4, 8), [1, 8]),
        (_top_1_through_positions_behind_a_tile, (1, 4, 8), [4]),
    ],
)
def test_a_top_1_fills_its_columns_where_its_index_tensors_do_not_broadcast(
    fn: Callable[..., None], shape: tuple[int, ...], blocks: list[int]
):
    """A ``0`` or a tile stands between them, so each has a dim of its own."""
    x, order = torch.arange(1.0, 9.0).repeat(4, 1), torch.arange(7, -1, -1)
    threads = [1] * (len(blocks) + 1)
    args = (x, order, torch.zeros(shape))
    _runs_as_in_eager_mode(fn, args, block_sizes=blocks, num_threads=threads)


@pytest.mark.parametrize(
    ("fn", "static_shapes", "mask_lane", "guard"),
    [
        (
            _topk_under_a_range_mask,
            True,
            "iota = indices_2 - 0",
            "indices_2 == indices_1 - 0",
        ),
        (_topk_under_a_loaded_mask, True, _FLAG_LOAD, "indices_2 == indices_1 - 0"),
        (_topk_under_a_loaded_mask, False, _FLAG_LOAD, "indices_2 == indices_1 - 0"),
        # The loaded row's length is the literal 4 of the expand beside it,
        # the row stored through has a symbolic size: the row holds it.
        (
            _topk_under_a_spread_and_a_loaded_mask,
            False,
            _FLAG_LOAD,
            "indices_2 == indices_1 - 0",
        ),
        # A view in the shape of its input keeps the loaded flags in their
        # columns.
        (_topk_under_a_viewed_mask, True, _FLAG_LOAD, "indices_2 == indices_1 - 0"),
        # An hl.arange index names no row: the mask's own last dim does.
        (
            _topk_through_a_range_under_a_loaded_mask,
            False,
            _FLAG_LOAD,
            "indices_2 - 0 == indices_1 - 0",
        ),
    ],
    ids=[
        "range-static",
        "loaded-static",
        "loaded-symbolic",
        "spread-and-loaded",
        "viewed",
        "range-index",
    ],
)
def test_topk_store_reads_a_column_mask_at_the_stored_column(
    fn, static_shapes, mask_lane, guard
):
    """Output ``j`` of a top-k is held on lane ``j`` of the sorted input dim
    (``indices_1``), and the store is addressed by that lane.  An
    ``extra_mask`` with a flag per stored column is held on the lanes of the
    row the store is written through (``indices_2``, another thread axis
    here), so the threads that store column ``j`` hold every flag of the row
    between them: with ``arange(4) < 2`` all four columns were stored.  The
    store is left to the thread whose lane of that row is the stored column.
    """
    code = _topk_store_code(fn, static_shapes)
    assert "sort_out_pos = cutlass.Int32(indices_1 - 0)" in code
    assert mask_lane in code
    assert _store_guard_equalities(code) == [guard]


@pytest.mark.parametrize(
    ("fn", "static_shapes"),
    [
        (_topk_under_a_row_mask, False),
        (_topk_under_a_spread_row_mask, False),
        (_topk_under_a_mask_of_one_fill, False),
        (_topk_under_a_mask_of_one_fill, True),
        (_topk_under_an_empty_mask, False),
        (_topk_under_a_mask_of_torch_ones, False),
        (_topk_under_a_repeated_row_mask, False),
    ],
    ids=["one", "spread", "full", "full-static", "zeros", "torch-ones", "repeat"],
)
def test_topk_store_keeps_a_mask_of_one_flag_per_row_on_every_lane(fn, static_shapes):
    """A mask with one flag for the row is the same on every lane, those of
    the sorted dim included: the store takes no guard for it and is not
    refused, also where the flag is expanded or repeated to the row's width
    or the mask is a tensor of one fill value, a literal length beside a row
    of symbolic size."""
    code = _topk_store_code(fn, static_shapes)
    assert "sort_out_pos = cutlass.Int32(indices_1 - 0)" in code
    assert _store_guard_equalities(code) == []


@pytest.mark.parametrize(
    "fn",
    [
        _topk_under_a_range_mask_of_every_column,
        _topk_under_a_range_mask_of_no_column,
        _topk_under_a_row_flag_and_a_range_mask_of_every_column,
        _topk_under_a_floor_divided_range,
        _topk_under_no_column_of_a_range_and_a_loaded_row,
        _topk_under_every_column_of_a_range_or_a_loaded_row,
        _topk_under_a_range_against_a_tensor_of_a_number,
        _topk_under_a_range_against_a_fill_of_a_literal_shape,
        _topk_under_a_range_against_zeros_like_it,
        _topk_under_a_range_against_a_fill_of_the_tiles_shape,
        _topk_under_a_range_spread_to_the_tile,
        _topk_under_a_range_spread_as_the_values,
        _topk_under_a_view_of_a_spread_range,
        _topk_under_a_range_added_to_zeros_of_the_tiles_index,
    ],
    ids=[
        "every-column",
        "no-column",
        "beside-a-row-flag",
        "floor-divided",
        "no-column-and-loaded",
        "every-column-or-loaded",
        "against-a-tensor-of-a-number",
        "against-a-fill",
        "against-zeros-like-it",
        "against-a-fill-of-the-tile",
        "spread-to-the-tile",
        "spread-as-the-values",
        "a-view-of-a-spread-range",
        "added-to-an-index-times-zero",
    ],
)
def test_topk_store_takes_a_range_that_is_one_value_along_the_row_as_one_flag(fn):
    """An expression of an ``hl.arange`` and numbers has no data in it: its
    value is computed when the kernel is compiled, whatever its operations.
    A number may stand in a tensor that the kernel makes of literals
    (``torch.tensor(0)``, a fill, of a literal shape or a tile's), and the
    range may be spread to the tile's rows (``expand``, ``expand_as``, a
    view): the sizes of a shape say nothing of an element.  Nor does an
    integer that is multiplied by the number 0 (the tile's index).  An
    expression
    that holds in every column, or in none, is one flag for the row, and so
    is its ``&`` with anything where it holds in none and its ``|`` where it
    holds in all: beside a row of symbolic size the store keeps its code and
    is not refused."""
    code = _topk_store_code(fn, False)
    assert "sort_out_pos = cutlass.Int32(indices_1 - 0)" in code
    assert _store_guard_equalities(code) == []


def test_topk_mask_range_expression_that_cannot_be_called_has_no_value():
    """A statement of a range that raises when it is called while the kernel
    is compiled (a remainder of zero) gives the expression no value: the
    mask walk takes it for a statement it does not place."""
    graph, iota = _range_graph(torch.int32)
    constants = topk_store_mask._Constants()
    quotient = _statement(graph, torch.ops.aten.floor_divide.Scalar, iota, 5)
    assert topk_store_mask._range_factor(constants, quotient).tolist() == [0, 0, 0, 0]
    remainder = _statement(graph, torch.ops.aten.remainder.Scalar, iota, 0)
    with pytest.raises(topk_store_mask._Uncomputed):
        topk_store_mask._range_factor(constants, remainder)


def _range_graph(dtype: torch.dtype) -> tuple[torch.fx.Graph, torch.fx.Node]:
    """A graph with an ``hl.arange(4)`` of ``dtype``."""
    graph = torch.fx.Graph()
    iota = graph.call_function(
        torch.ops.prims.iota.default, (4,), {"start": 0, "step": 1, "dtype": dtype}
    )
    iota.meta["val"] = torch.empty(4, dtype=dtype)
    return graph, iota


def _statement(graph: torch.fx.Graph, target: object, *args: object) -> torch.fx.Node:
    """A statement of ``graph`` with a value four elements long, as a trace
    records one."""
    node = graph.call_function(target, args)
    node.meta["val"] = torch.empty(4)
    return node


def test_topk_mask_constants_are_computed_once_and_without_recursion():
    """Each statement of an expression of ranges is called once, however
    many statements read it: sixty doublings of a range, each reading the
    one before it twice, are sixty calls and not 2 ** 60.  A chain longer
    than the interpreter's stack is walked without recursion."""
    graph, iota = _range_graph(torch.int64)
    doubled = iota
    for _ in range(60):
        doubled = _statement(graph, torch.ops.aten.add.Tensor, doubled, doubled)
    constants = topk_store_mask._Constants()
    known = topk_store_mask._range_factor(constants, doubled)
    assert known.tolist() == [column << 60 for column in range(4)]
    chained = iota
    for _ in range(3 * sys.getrecursionlimit()):
        chained = _statement(graph, torch.ops.aten.add.Scalar, chained, 1)
    known = topk_store_mask._range_factor(constants, chained)
    assert known.tolist()[0] == 3 * sys.getrecursionlimit()


def test_topk_mask_data_beside_a_statement_without_a_value_is_data():
    """A statement with data in one argument is no constant, whatever its
    other arguments are: one of them having no value (a statement that is no
    ATen overload) does not make the statement an expression of ranges, in
    either order of the two."""
    graph, iota = _range_graph(torch.int32)
    loaded = graph.placeholder("flags")
    loaded.meta["val"] = torch.empty(4)
    scanned = _statement(graph, operator.neg, iota)
    constants = topk_store_mask._Constants()
    with pytest.raises(topk_store_mask._Uncomputed):
        topk_store_mask._range_factor(constants, scanned)
    for operands in ((loaded, scanned), (scanned, loaded)):
        both = _statement(graph, torch.ops.aten.bitwise_and.Tensor, *operands)
        assert topk_store_mask._range_factor(constants, both) is None


def test_topk_mask_tensor_made_of_literals_is_a_constant():
    """A tensor that the kernel makes of literals is a constant, as a range
    of a literal length is: ``torch.tensor(0)``, ``hl.full`` and ATen's fill
    of a literal value.  A fill of a tile's shape has that value in every
    element, which an elementwise statement reads and no other does.  A fill
    of a loaded value, a host tensor and a statement that draws its tensor
    are data."""
    graph, iota = _range_graph(torch.int32)
    constants = topk_store_mask._Constants()

    def made(target: object, *args: object, **kwargs: object) -> torch.fx.Node:
        node = graph.call_function(target, args, kwargs)
        node.meta["val"] = torch.empty(4)
        return node

    elsewhere = torch.device("meta")
    number = made(_tracing_ops._constant_tensor, 2, torch.int64)
    number.meta["val"] = torch.empty(())
    fills = [
        made(creation_ops.full, [4], 2, torch.int32, None),
        # Computed here, wherever the kernel keeps the tensor.
        made(torch.ops.aten.full.default, [4], 2, dtype=torch.int32, device=elsewhere),
        made(torch.ops.aten.full.default, [4], 2),
    ]
    for literal in (number, *fills):
        below = _statement(graph, torch.ops.aten.lt.Tensor, iota, literal)
        known = topk_store_mask._range_factor(constants, below)
        assert known.tolist() == [True, True, False, False]
    moved = made(
        torch.ops.aten._to_copy.default, iota, dtype=torch.int64, device=elsewhere
    )
    assert topk_store_mask._range_factor(constants, moved).tolist() == [0, 1, 2, 3]
    size = made(_tracing_ops._get_symnode, "block_size_0")
    size.meta["val"] = 4
    of_a_tile = made(creation_ops.full, [size, 4], 2, torch.int32, None)
    below = _statement(graph, torch.ops.aten.lt.Tensor, iota, of_a_tile)
    known = topk_store_mask._range_factor(constants, below)
    assert known.tolist() == [True, True, False, False]
    turned = _statement(graph, torch.ops.aten.flip.default, below, [0])
    with pytest.raises(topk_store_mask._Uncomputed):
        topk_store_mask._range_factor(constants, turned)
    host = made(_tracing_ops._host_tensor, "flags")
    data = [
        made(creation_ops.full, [size, 4], host, torch.int32, None),
        host,
        made(torch.ops.aten.randint.low, 0, 2, [4]),
    ]
    for source in data:
        below = _statement(graph, torch.ops.aten.lt.Tensor, iota, source)
        assert topk_store_mask._range_factor(constants, below) is None


def test_topk_mask_fill_of_a_tile_is_read_by_elementwise_statements_alone():
    """A fill of a tile's shape is one element for every element.  A
    statement that computes each element of its result from its operands'
    elements at that place reads it: ``torch.where`` with the fill as its
    condition or as an arm, a clamp, arithmetic beside a range of another
    dtype (promoted as a tensor with dims is: int64 beside int32 is int64, a
    bool beside an int the int) or beside a computed tensor of more dims.
    An in-place form and a cast have no value, and an in-place form leaves
    the value of its operand as it was."""
    graph, iota = _range_graph(torch.int32)
    constants = topk_store_mask._Constants()
    size = graph.call_function(_tracing_ops._get_symnode, ("block_size_0",))

    def fill(number: float, dtype: torch.dtype) -> torch.fx.Node:
        return graph.call_function(creation_ops.full, ([size, 4], number, dtype, None))

    def value(target: object, *args: object) -> torch.Tensor:
        known = topk_store_mask._range_factor(
            constants, _statement(graph, target, *args)
        )
        assert known is not None
        return known

    one, zero = fill(1, torch.int32), fill(0, torch.int32)
    every, wide = fill(True, torch.bool), fill(1 << 31, torch.int64)
    aten = torch.ops.aten
    assert value(aten.where.self, every, iota, zero).tolist() == [0, 1, 2, 3]
    first_two = _statement(graph, aten.lt.Scalar, iota, 2)
    assert value(aten.where.self, first_two, one, zero).tolist() == [1, 1, 0, 0]
    assert value(aten.clamp.Tensor, iota, one, fill(2, torch.int32)).tolist() == [
        1,
        1,
        2,
        2,
    ]
    scaled = value(aten.mul.Tensor, iota, wide)
    assert scaled.dtype == torch.int64
    assert scaled.tolist() == [column << 31 for column in range(4)]
    counted = value(aten.add.Tensor, iota, every)
    assert counted.dtype == torch.int32 and counted.tolist() == [1, 2, 3, 4]
    columns = _statement(graph, view_ops.subscript, iota, [None, slice(None)])
    rows = _statement(graph, view_ops.subscript, iota, [slice(None), None])
    square = _statement(graph, aten.add.Tensor, columns, rows)
    below = value(aten.lt.Tensor, square, fill(3, torch.int32))
    assert below.tolist() == [
        [row + column < 3 for column in range(4)] for row in range(4)
    ]
    copied = _statement(graph, aten.add.Scalar, iota, 0)
    for target, args in (
        (aten.add_.Tensor, (copied, one)),
        (aten.to.dtype, (every, torch.int32)),
    ):
        with pytest.raises(topk_store_mask._Uncomputed):
            topk_store_mask._range_factor(constants, _statement(graph, target, *args))
    assert topk_store_mask._range_factor(constants, copied).tolist() == [0, 1, 2, 3]
    with pytest.raises(topk_store_mask._Uncomputed):
        topk_store_mask._range_factor(
            constants, _statement(graph, aten.add_.Scalar, copied, 1)
        )
    assert topk_store_mask._range_factor(constants, copied).tolist() == [0, 1, 2, 3]


def test_topk_mask_statement_that_arranges_a_constant_keeps_its_rows():
    """The sizes that a statement arranges its operand by say nothing of an
    element: a range spread to a tile's rows is no data.  Where each row of
    the result is a row of the operand, the result has the operand's rows,
    which an elementwise statement reads: after an ``expand``; after a view,
    a ``repeat``, an ``unsqueeze`` and a subscript of full slices and new
    dims that leave the last dim as long as it was; and for a constant of
    one element (a fill of a tile's shape) however it is arranged.  A view
    that cuts the rows anew, a ``repeat`` along the row, an ``unsqueeze``
    behind the row, a subscript that selects columns or rows and a result
    without a dim have no value.  Data stays data."""
    graph, iota = _range_graph(torch.int32)
    constants = topk_store_mask._Constants()
    size = graph.call_function(_tracing_ops._get_symnode, ("block_size_0",))
    aten = torch.ops.aten
    whole = slice(None)

    def arranged(
        shape: tuple[int, ...], target: object, *args: object
    ) -> torch.fx.Node:
        """A statement whose value the trace recorded with ``shape``."""
        node = graph.call_function(target, args)
        node.meta["val"] = torch.empty(shape)
        return node

    def rows(node: torch.fx.Node) -> list[object]:
        known = topk_store_mask._range_factor(constants, node)
        assert known is not None
        return known.tolist()

    def has_no_value(node: torch.fx.Node) -> bool:
        with pytest.raises(topk_store_mask._Uncomputed):
            topk_store_mask._range_factor(constants, node)
        return True

    row = arranged((1, 4), view_ops.subscript, iota, [None, whole])
    spread = arranged((3, 4), aten.expand.default, row, [size, 4])
    fill = arranged((3, 4), creation_ops.full, [size, 4], 7, torch.int32, None)
    flags = graph.placeholder("flags")
    flags.meta["val"] = torch.empty(1, 4)
    # ``known_equal`` of the sizes that the trace recorded.
    with CompileEnvironment(torch.device("cpu"), helion.Settings(backend="cute")):
        assert rows(spread) == [[0, 1, 2, 3]]
        below = _statement(graph, aten.lt.Scalar, spread, 2)
        assert rows(below) == [[True, True, False, False]]
        kept = [
            arranged((3, 4), aten.view.default, spread, [size, 4]),
            arranged((3, 4), aten.view.default, spread, [-1, 4]),
            arranged((3, 4), aten.repeat.default, row, [size, 1]),
            arranged((3, 1, 4), aten.unsqueeze.default, spread, 1),
            arranged((3, 1, 4), view_ops.subscript, spread, [whole, None, whole]),
        ]
        assert all(rows(node) == [[0, 1, 2, 3]] for node in kept)
        assert all(
            has_no_value(node)
            for node in (
                arranged((6, 2), aten.view.default, spread, [-1, 2]),
                arranged((1, 12), aten.repeat.default, row, [1, size]),
                arranged((3, 4, 1), aten.unsqueeze.default, spread, -1),
                arranged((3, 2), view_ops.subscript, spread, [whole, slice(0, 2)]),
                arranged((4,), view_ops.subscript, spread, [0]),
                arranged((), view_ops.subscript, fill, [0, 0]),
            )
        )
        of_one_element = [
            arranged((6, 2), aten.view.default, fill, [-1, 2]),
            arranged((3, 12), aten.repeat.default, fill, [1, size]),
            arranged((3, 4, 1), aten.unsqueeze.default, fill, -1),
            arranged((3, 2), view_ops.subscript, fill, [whole, slice(0, 2)]),
        ]
        assert all(rows(node) == [7] for node in of_one_element)
        # Several rows stay in their places under an ``expand``; where a
        # view lays them is not known.
        column = arranged((4, 1), view_ops.subscript, iota, [whole, None])
        square = arranged((4, 4), aten.add.Tensor, row, column)
        tall = arranged((3, 4, 4), aten.expand.default, square, [size, 4, 4])
        assert rows(tall) == [[down + along for along in range(4)] for down in range(4)]
        assert has_no_value(arranged((12, 4), aten.view.default, tall, [-1, 4]))
        loaded = arranged((3, 4), aten.expand.default, flags, [size, 4])
        assert topk_store_mask._range_factor(constants, loaded) is None


def test_topk_mask_integer_times_the_number_zero_is_zero_whatever_the_data():
    """``tile.index[:, None] * 0`` is zeros in the tile's rows, as a fill of
    its shape is: an integer product with the number 0 has that value
    whatever its other operand, and an elementwise statement reads it.  A
    product with 1 is data, and so is a float's with 0 (``nan * 0``)."""
    graph, iota = _range_graph(torch.int32)
    constants = topk_store_mask._Constants()
    aten = torch.ops.aten

    def times(dtype: torch.dtype, number: int) -> torch.fx.Node:
        loaded = graph.placeholder("loaded")
        product = graph.call_function(aten.mul.Tensor, (loaded, number))
        product.meta["val"] = torch.empty(3, 1, dtype=dtype)
        return product

    zeros = times(torch.int32, 0)
    known = topk_store_mask._range_factor(constants, zeros)
    assert known is not None and known.tolist() == [0] and known.dtype == torch.int32
    shifted = _statement(graph, aten.add.Tensor, iota, zeros)
    assert topk_store_mask._range_factor(constants, shifted).tolist() == [0, 1, 2, 3]
    for data in (times(torch.int32, 1), times(torch.float32, 0)):
        assert topk_store_mask._range_factor(constants, data) is None


def test_topk_mask_constant_too_large_to_compute_has_no_value():
    """A statement whose result is larger than the bound is not called: the
    expression has no value, as with a statement that cannot be called."""
    graph, iota = _range_graph(torch.int32)
    spread = _statement(graph, torch.ops.aten.repeat.default, iota, [1 << 20])
    spread.meta["val"] = torch.empty(1).expand(4 << 20)
    with pytest.raises(topk_store_mask._Uncomputed):
        topk_store_mask._range_factor(topk_store_mask._Constants(), spread)


@pytest.mark.parametrize("static_shapes", [True, False])
def test_topk_store_guards_a_mask_it_cannot_place(static_shapes):
    """The walk does not follow a scan: what the mask's flags vary with is
    not known.  The thread whose lane of the stored row is the stored column
    tests that column's flag, whatever computes it: the store takes the
    guard."""
    code = _topk_store_code(_topk_under_a_scanned_mask, static_shapes)
    assert "sort_out_pos = cutlass.Int32(indices_1 - 0)" in code
    assert _store_guard_equalities(code) == ["indices_2 == indices_1 - 0"]


def test_topk_store_finds_a_load_below_a_statement_with_several_outputs():
    """The sort's values output of a loaded row is a tuple's element: the walk
    took a value that is no tensor for one without the dim and stopped at
    the sort, so no load was seen, and through an ``hl.arange`` index, which
    names no row, the store kept the code without a guard.  The flags are
    known to vary, as the loaded row's are, and the store takes the guard."""
    code = _topk_store_code(_topk_through_a_range_under_a_sorted_loaded_mask, False)
    assert "sort_out_pos = cutlass.Int32(indices_1 - 0)" in code
    assert _store_guard_equalities(code) == ["indices_2 - 0 == indices_1 - 0"]


_OTHER_LENGTH = "whose length is not known to be that of the row it is stored through"
_NO_ROW = "whose last dim is the dim of no one row or tile"


@pytest.mark.parametrize(
    ("fn", "static_shapes", "rows", "unknown"),
    [
        (_topk_under_a_range_mask, False, 3, _OTHER_LENGTH),
        # Against a fill, of a literal shape or the tile's, the range varies
        # by its value.
        (_topk_under_a_range_below_a_fill_of_a_literal_shape, False, 3, _OTHER_LENGTH),
        (_topk_under_a_range_below_a_fill_of_the_tiles_shape, False, 3, _OTHER_LENGTH),
        # Spread to the tile's rows, it varies by its value too.
        (
            _topk_under_the_first_two_of_a_range_spread_to_the_tile,
            False,
            3,
            _OTHER_LENGTH,
        ),
        (_topk_under_a_mask_loaded_through_a_range, False, 3, _OTHER_LENGTH),
        (_topk_through_a_range_under_a_mask_loaded_through_a_range, True, 3, _NO_ROW),
        # As many rows as the mask has columns: a dim of the range's length
        # that is the tile's, not the range's.
        (_topk_through_a_range_under_a_mask_loaded_through_a_range, True, 4, _NO_ROW),
    ],
    ids=[
        "literal-beside-symbolic-row",
        "literal-below-a-fill-beside-symbolic-row",
        "literal-below-a-fill-of-the-tile-beside-symbolic-row",
        "literal-spread-to-the-tile-beside-symbolic-row",
        "loaded-through-a-literal-beside-symbolic-row",
        "no-row",
        "no-row-beside-a-tile-of-its-size",
    ],
)
def test_topk_store_refuses_a_column_mask_on_unknown_lanes(
    fn, static_shapes, rows, unknown
):
    """A range of a literal length names no row, as a comparison's operand or
    as the index that flags are loaded through.  Beside a row of symbolic
    size, or with a store index that names no row either, the lanes that
    hold the flags are not known at the store, whatever dims have the
    range's length."""
    args = (torch.randn(rows, 16), torch.randn(rows, 4), torch.zeros(rows, 4))
    with pytest.raises(helion.exc.BackendUnsupported, match=unknown):
        _topk_store_code(fn, static_shapes, args)


@pytest.mark.parametrize(
    "fn",
    [
        _topk_under_a_range_below_a_row_length,
        _topk_under_a_range_added_to_the_tiles_index,
    ],
    ids=["row-lengths", "set-in-every-column"],
)
def test_topk_store_takes_a_range_in_a_statement_with_data_to_vary(fn):
    """A range in one statement with data has no value when the kernel is
    compiled, and is taken to vary: ``hl.arange(4)[None, :] <
    lengths[tile, 0:1]`` keeps a count of columns per row.  With static
    shapes the range's length is the stored row's and the store takes the
    guard; beside a row of symbolic size no thread is named and the store
    is refused.  So is ``hl.arange(4)[None, :] + tile.index[:, None] >=
    0``, which is set in every column by what an index can be and not by a
    value that is computed here."""
    code = _topk_store_code(fn, True)
    assert _store_guard_equalities(code) == ["indices_2 == indices_1 - 0"]
    with pytest.raises(helion.exc.BackendUnsupported, match=_OTHER_LENGTH):
        _topk_store_code(fn, False)


def test_topk_store_takes_flags_loaded_through_a_range_on_the_stored_row():
    """Flags loaded through an ``hl.arange`` of the stored row's length sit
    on that row's lanes: the store takes the guard."""
    code = _topk_store_code(_topk_under_a_mask_loaded_through_a_range, True)
    assert "sort_out_pos = cutlass.Int32(indices_1 - 0)" in code
    assert _store_guard_equalities(code) == ["indices_2 == indices_1 - 0"]


def test_topk_store_with_four_threads_for_each_row_on_one_axis_compiles():
    """With four threads asked for each row, the sorted row walks its lanes
    on the thread axis of the four-wide row of flags: each of the four
    threads holds its own flag and indexes the sorted row there."""
    kernel = helion.kernel(
        _topk_under_a_loaded_mask,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    args = (torch.randn(3, 16), torch.randn(3, 4), torch.zeros(3, 4))
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.default_config()
        config.config["block_sizes"] = [4]
        config.config["num_threads"] = [0, 4, 4]
        code = bound.to_code(config)
    assert "block=(4, 4, 1)" in code, code
    assert len(_store_guard_equalities(code)) == 1


@pytest.mark.parametrize(
    "fn",
    [_topk_under_a_loaded_mask, _topk_under_a_range_mask],
    ids=["loaded", "range"],
)
def test_topk_store_names_no_thread_for_a_row_in_vectors_on_a_shared_axis(fn):
    """With four threads asked for each row and a vector width of 4 on the
    sorted row, thread ``t`` holds columns ``4 * t`` to ``4 * t + 3`` of the
    sorted row and flag ``t`` on the same axis: only column 0 has a thread
    with both its flag and its selected value, for a flag computed from its
    index too.  The store is refused."""
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    args = (torch.randn(3, 16), torch.randn(3, 4), torch.zeros(3, 4))
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.default_config()
        config.config["block_sizes"] = [1]
        config.config["num_threads"] = [0, 4, 4]
        config.config["cute_vector_widths"] = [4, 1, 1]
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="in vectors: no thread holds both a column's flag",
        ):
            bound.to_code(config)


def test_topk_store_refuses_a_row_of_flags_rolled_in_its_own_loop():
    """A rolled row loads its flags in its trip loop.  The top-k store, no
    value of that row, comes after the loop in a lane loop of its own and
    would test the flags of the last trip: flags 2 and 3 for columns 0 and
    1 with trips of two."""
    kernel = helion.kernel(
        _topk_under_a_loaded_mask,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    args = (torch.randn(5, 16), torch.randn(5, 4), torch.zeros(5, 4))
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.default_config()
        config.config["reduction_loops"] = [2]
        with pytest.raises(
            helion.exc.BackendUnsupported, match="rolled in a loop of its own"
        ):
            bound.to_code(config)


def _two_root_args(columns: int) -> tuple[torch.Tensor, ...]:
    """A 2 x 32 row to double, and a row of ``columns`` to take the top 4 of
    under 3 x 4 flags."""
    return (
        torch.randn(2, 32),
        torch.randn(3, columns),
        torch.randn(3, 4),
        torch.zeros(2, 32),
        torch.zeros(3, 4),
    )


@pytest.mark.parametrize(
    ("fn", "static_shapes"),
    [
        (_doubled_rows_beside_a_topk_under_a_loaded_mask, False),
        # A scan the walk does not place, of a loaded row: known to vary.
        (_doubled_rows_beside_a_topk_under_a_scanned_mask, True),
        # A loaded row beside a scan of a range, which has no value when the
        # kernel is compiled: the load is found on either side of it.
        (_doubled_rows_beside_a_topk_under_a_loaded_row_and_a_scan_of_a_range, True),
        (_doubled_rows_beside_a_topk_under_a_scan_of_a_range_and_a_loaded_row, True),
        # A statement with several outputs (``torch.sort``) of a loaded row:
        # the load is found below its tuple.
        (_doubled_rows_beside_a_topk_under_a_sorted_loaded_mask, True),
    ],
    ids=["loaded", "scan-of-loaded", "loaded-and-scan", "scan-and-loaded", "sorted"],
)
def test_topk_store_needs_a_thread_with_both_the_flag_and_the_value(fn, static_shapes):
    """Beside a root whose 32-wide row is as wide as the sorted one, the two
    share a block, and the 4-wide row of flags lands on that block's thread
    axis with two threads walking two lanes: flags 2 and 3 are held by
    threads 0 and 1, the third and fourth largest by threads 2 and 3.  Only
    the launch's threads past the row's own, each reading the row from its
    thread index, held both, and no mask of the row may keep them: the store
    is refused."""
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="no thread holds both a column's flag and its selected value",
    ):
        _topk_store_code(fn, static_shapes, _two_root_args(32))


def test_topk_store_beside_a_wider_root_compiles_with_a_row_of_its_own():
    """A sorted row of 16 beside the 32-wide root has a block of its own; one
    thread walks the row of flags, and the store compiles with its guard."""
    code = _topk_store_code(
        _doubled_rows_beside_a_topk_under_a_loaded_mask, False, _two_root_args(16)
    )
    assert len(_store_guard_equalities(code)) == 1


@pytest.mark.parametrize(
    "fn",
    [
        _doubled_rows_beside_a_topk_under_a_range_mask,
        _doubled_rows_beside_a_topk_under_row_lengths,
    ],
    ids=["range", "row-lengths"],
)
def test_topk_store_takes_a_flag_computed_from_its_index_on_any_thread(fn):
    """In the layout that is refused for loaded flags (their row on two
    threads of the sorted row's axis), a flag computed from its column's
    index, alone or against one value per row, is the same on every thread:
    threads 2 and 3 store columns 2 and 3 under it."""
    code = _topk_store_code(fn, True, _two_root_args(32))
    assert "block=(32, 1," in code, code
    assert len(_store_guard_equalities(code)) == 1


def test_topk_store_needs_a_thread_only_for_the_flags_that_can_be_set():
    """In that layout threads 0 and 1 hold the flags of columns 0 and 1 and
    their selected values.  A loaded mask whose range factor leaves only
    those two columns to store compiles with its guard; with the factor that
    leaves columns 2 and 3 it is refused."""
    code = _topk_store_code(
        _doubled_rows_beside_a_topk_under_its_first_loaded_flags,
        True,
        _two_root_args(32),
    )
    assert "block=(32, 1," in code, code
    assert len(_store_guard_equalities(code)) == 1
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="no thread holds both a column's flag and its selected value",
    ):
        _topk_store_code(
            _doubled_rows_beside_a_topk_under_its_last_loaded_flags,
            True,
            _two_root_args(32),
        )


@pytest.mark.parametrize(
    "fn",
    [
        _doubled_rows_beside_a_topk_under_a_scan_of_ones,
        _doubled_rows_beside_a_topk_under_a_scan_of_a_range,
    ],
    ids=["scan-of-ones", "scan-of-a-range"],
)
def test_topk_store_keeps_its_code_where_no_thread_has_an_unplaced_flag(fn):
    """In that layout a mask with no load below it that the walk cannot
    place, or whose value is not computed when the kernel is compiled, is
    not refused: it may have one flag per row (a scan of ones compared with
    0), and the store is right as it is with such a mask.  The store keeps
    its code, which stores a column under any flag of the row when the flags
    do vary, as these scans' do (``KNOWN_GAPS.md``,
    cute-topk-store-mask-without-a-thread-for-its-flags)."""
    code = _topk_store_code(fn, True, _two_root_args(32))
    assert "block=(32, 1," in code, code
    assert _store_guard_equalities(code) == []


@pytest.mark.parametrize("static_shapes", [True, False])
@pytest.mark.parametrize(
    "fn",
    [
        _doubled_rows_beside_a_topk_under_a_false_fill_and_a_loaded_row,
        _doubled_rows_beside_a_topk_under_a_true_fill_or_a_loaded_row,
    ],
    ids=["false-and-loaded", "true-or-loaded"],
)
def test_topk_store_reads_a_fill_of_the_tiles_shape_by_its_value(fn, static_shapes):
    """In that layout, where loaded flags are refused, a fill of the tile's
    shape beside a loaded row decides the mask by its value: false ``&``
    anything sets no flag, true ``|`` anything sets each.  The fill's shape
    is no literal and its value is: the store keeps its code and is not
    refused."""
    code = _topk_store_code(fn, static_shapes, _two_root_args(32))
    assert "block=(32, 1," in code, code
    assert _store_guard_equalities(code) == []


def test_topk_store_computes_a_range_operand_that_is_read_twice_once():
    """A mask whose range is doubled forty times, each sum reading the one
    before it twice, is forty statements to compute: the store compiles, and
    by its value (``hl.arange``'s int32 wraps to 0 in every column, which is
    not below 0) the mask is one flag for the row."""
    code = _topk_store_code(
        _doubled_rows_beside_a_topk_under_a_doubled_range, False, _two_root_args(32)
    )
    assert "block=(32, 1," in code, code
    assert _store_guard_equalities(code) == []


def test_topk_store_keeps_a_mask_of_one_fill_in_the_two_root_layout():
    """In that layout too a mask of one fill value is no flag of a thread:
    the store compiles and takes no guard."""
    code = _topk_store_code(
        _doubled_rows_beside_a_topk_under_a_mask_of_one_fill, True, _two_root_args(32)
    )
    assert "block=(32, 1," in code, code
    assert _store_guard_equalities(code) == []


def _expected(
    keys: torch.Tensor, k: int, groups_per_result: int, mode: str = "distributed"
) -> torch.Tensor:
    groups, registers = keys.shape
    rows = groups // groups_per_result
    ordered = (
        keys.reshape(rows, groups_per_result * registers)
        .sort(dim=1, descending=True)
        .values[:, :k]
    )
    if mode == "replicated":
        return ordered[:, None, :].expand(-1, groups_per_result, -1).reshape(groups, k)
    if groups_per_result > k:
        return ordered.repeat(1, groups_per_result // k).reshape(groups, 1)
    return (
        ordered.reshape(rows, k // groups_per_result, groups_per_result)
        .transpose(1, 2)
        .reshape(groups, k // groups_per_result)
    )


@pytest.mark.parametrize("network", ["batcher", "compact", "compact_pruned"])
@pytest.mark.parametrize("schedule", ["sequential", "balanced"])
@pytest.mark.parametrize(
    "groups,registers,k",
    [(1, 8, 1), (1, 16, 4), (2, 1, 2), (8, 1, 4), (8, 2, 16), (4, 8, 4)],
)
def test_selection_network_families(groups, registers, k, network, schedule):
    generator = torch.Generator().manual_seed(31)
    keys = torch.randint(-100, 100, (groups, registers), generator=generator)
    actual = selection_network(keys, k, network, schedule)
    torch.testing.assert_close(actual, _expected(keys, k, groups))


@pytest.mark.parametrize("groups_per_result", [1, 2, 4, 8])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_selection_network_zero_one_principle(groups_per_result, k):
    # Check all Boolean inputs to the same eight-candidate network together.
    # Each consecutive set of groups is an independent selection problem.
    registers = 8 // groups_per_result
    keys = ((torch.arange(256)[:, None] >> torch.arange(8)) & 1).reshape(
        256 * groups_per_result, registers
    )
    actual = selection_network(
        keys, k, "compact_pruned", "balanced", groups_per_result=groups_per_result
    )
    torch.testing.assert_close(actual, _expected(keys, k, groups_per_result))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32])
@pytest.mark.parametrize("mode", ["replicated", "distributed"])
def test_selection_network_extreme_keys_and_independent_results(dtype, mode):
    keys = torch.arange(256, dtype=dtype).reshape(32, 8) - 128
    if dtype == torch.float32:
        keys[0, 0] = -float("inf")
    else:
        keys[0, 0] = torch.iinfo(dtype).min
        keys[3, 7] = torch.iinfo(dtype).max
    actual = selection_network(
        keys, 4, "compact", "balanced", mode, groups_per_result=4
    )
    torch.testing.assert_close(actual, _expected(keys, 4, 4, mode))


def _positive_ranks(groups: int, registers: int, index_bits: int) -> torch.Tensor:
    index = torch.arange(groups * registers, dtype=torch.int32).reshape(
        groups, registers
    )
    mask = (1 << index_bits) - 1
    return 0x3F800000 + index * (mask + 1) + ((index * 197) & mask)


def _full_keys_reference(
    rank: torch.Tensor, index_bits: int, vector_width: int, subgroup: int
) -> torch.Tensor:
    group = torch.arange(rank.shape[0])[:, None] % subgroup
    slot = torch.arange(rank.shape[1])
    column = ((slot // vector_width) * subgroup + group) * vector_width
    column = column + slot % vector_width
    full = (rank.to(torch.int64) << index_bits) | ((1 << index_bits) - 1 - column)
    return torch.where(rank != -2147483648, full, -9223372036854775808)


@pytest.mark.parametrize(
    "case,full_fallback,payload_fallback",
    [
        ("unique", False, False),
        ("cutoff_collision", True, True),
        ("higher_collision", False, True),
        ("unsupported_other_row", True, True),
        ("insufficient_normal", True, True),
        ("lower_negative_and_subnormal", False, False),
        ("padding", False, False),
    ],
)
def test_coarse_rank_guard_is_exact_and_uniform(case, full_fallback, payload_fallback):
    rank = _positive_ranks(32, 8, 5)
    if case == "cutoff_collision":
        rank[3, 4] = rank[3, 5]
    elif case == "higher_collision":
        rank[3, 7] = rank[3, 6] + 1
    elif case == "unsupported_other_row":
        rank[31, 7] = 0x7F800000
    elif case == "insufficient_normal":
        rank[:4] = 1
    elif case == "lower_negative_and_subnormal":
        rank[0, 0] = -1
        rank[0, 1] = 1
    elif case == "padding":
        rank[0, 0] = -2147483648
    coarse = coarse_rank_keys(rank, 5, 2, 4)
    selected = selection_network(coarse, 4, groups_per_result=4)
    guard = coarse_rank_guard(rank, selected, 4, 5, 4)
    assert guard.ndim == 0
    assert guard.item() is full_fallback
    assert coarse_rank_guard(rank, selected, 4, 5, 4, True).item() is payload_fallback


@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("k", [4, 16])
def test_coarse_rank_resident_recovery_preserves_bits(input_dtype, k):
    # Eight-bit residues pack four per Int32, including words whose high bit
    # is set. k=4 also exercises replicated selection with eight groups/row.
    rank = _positive_ranks(32, 32, 8)
    full = _full_keys_reference(rank, 8, 4, 8)
    keys = rank if input_dtype == torch.int32 else full
    torch.testing.assert_close(coarse_rank_full_keys(keys, 8, 4, 8), full)
    coarse = coarse_rank_keys(keys, 8, 4, 8)
    selected = selection_network(coarse, k, groups_per_result=8)
    assert not coarse_rank_guard(keys, selected, k, 8, 8).item()
    direct = coarse_rank_recover(keys, selected, k, 8, 4, 8, "direct")
    packed = coarse_rank_recover(keys, selected, k, 8, 4, 8, "packed")
    torch.testing.assert_close(direct, packed)
    actual = selection_network(packed, k, groups_per_result=8)
    torch.testing.assert_close(actual, _expected(full, k, 8))


@pytest.mark.parametrize("recovery", ["direct", "packed"])
@pytest.mark.parametrize("payload_only", [False, True])
def test_coarse_rank_conditional_graph_runs_both_branches(recovery, payload_only):
    graph = trace_coarse_rank_selection(
        4, 4, 4, torch.int32, "compact", "balanced", 4, 1, 4, recovery, payload_only
    )
    for fallback in (False, True):
        rank = _positive_ranks(4, 4, 4)
        if fallback:
            rank[3, 3] = 0x7F800000
        expected = _expected(_full_keys_reference(rank, 4, 1, 4), 4, 4)
        actual = graph(rank)
        if payload_only:
            actual, expected = actual & 15, expected & 15
        torch.testing.assert_close(actual, expected)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _direct_selection_expression(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.size(0), 4, 2), dtype=x.dtype, device=x.device)
    for row in hl.grid(x.size(0)):
        keys = x[row, :, :].reshape(4, 8)
        selected = selection_network(keys, 8, "compact_pruned", "balanced")
        out[row, :, :] = selected
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _direct_coarse_expression(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x.size(0), 32, 1), dtype=torch.int64, device=x.device)
    for row in hl.grid(x.size(0)):
        keys = x[row, :, :].reshape(32, 4)
        coarse = coarse_rank_keys(keys, 4, 1, 4)
        selected = selection_network(
            coarse, 4, "compact", "balanced", groups_per_result=4
        )
        fallback = coarse_rank_guard(keys, selected, 4, 4, 4)
        if fallback:
            full = coarse_rank_full_keys(keys, 4, 1, 4)
            result = selection_network(
                full, 4, "compact", "balanced", groups_per_result=4
            )
        else:
            recovered = coarse_rank_recover(keys, selected, 4, 4, 1, 4, "packed")
            result = selection_network(
                recovered, 4, "compact", "balanced", groups_per_result=4
            )
        out[row, :, :] = result
    return out


@pytest.mark.parametrize("coarse", [False, True])
def test_selection_tensor_helpers_trace_directly_in_helion(coarse):
    kernel = _direct_coarse_expression if coarse else _direct_selection_expression
    x = (
        torch.ones((3, 32, 4), dtype=torch.int32)
        if coarse
        else torch.ones((3, 4, 8), dtype=torch.int64)
    )
    with mock_cuda_unavailable(), _target(), forbid_native_compile():
        bound = cpu_bind(kernel, (x,))
    graphs = bound.host_function.device_ir.graphs
    targets = {node.target for info in graphs for node in info.graph.nodes}
    assert torch.ops.aten.topk.default not in targets
    assert torch.ops.aten.gather.default in targets
    assert torch.ops.aten.fmax.default in targets
    if coarse:
        assert any(isinstance(info, IfGraphInfo) for info in graphs)
