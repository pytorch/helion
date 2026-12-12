"""The autotuner's seed for row grids that merge a fixed-step loop's rows
(``metal/merge_rows_heuristic.py``), from CPU binds."""

from __future__ import annotations

from typing import TYPE_CHECKING
import unittest
from unittest import mock

import pytest
import torch

import helion
from helion._compiler.metal.merge_rows_heuristic import MetalMergeRowsHeuristic
from helion._testing import skipUnlessBackends
from helion._testing.metal import heuristic_seeds
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

# Metal codegen only: other backends' CPU lanes skip the module.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

F32 = torch.float32


@helion.kernel(backend="metal", static_shapes=True)
def merge(o: torch.Tensor, lse: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Flash decoding's combine: each row's chunk partials merged by their
    log-sum-exp weights, one chunk a step."""
    chunks, g, r, d = o.size()
    hl.specialize(d)
    out = torch.empty_like(like)
    for tile_g, tile_r in hl.tile([g, r]):
        m = hl.full([tile_g, tile_r], float("-inf"), dtype=F32)
        wsum = hl.zeros([tile_g, tile_r], dtype=F32)
        acc = hl.zeros([tile_g, tile_r, d], dtype=F32)
        for tile_c in hl.tile(chunks, block_size=1):
            ls = lse[tile_c.begin, tile_g, tile_r]
            m_new = torch.maximum(m, ls)
            m_sub = torch.where(m_new == float("-inf"), 0.0, m_new)
            keep = torch.exp2(m - m_sub)
            w = torch.exp2(ls - m_sub)
            acc = (
                acc * keep[:, :, None]
                + w[:, :, None] * o[tile_c.begin, tile_g, tile_r, :]
            )
            wsum = wsum * keep + w
            m = m_new
        out[tile_g, tile_r, :] = (acc / wsum[:, :, None]).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def sum_steps(x: torch.Tensor) -> torch.Tensor:
    """Each row's sum over a leading dim, one step at a time."""
    steps, n, d = x.size()
    hl.specialize(d)
    out = torch.empty([n, d], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([tile_n, d], dtype=F32)
        for tile_s in hl.tile(steps, block_size=1):
            acc = acc + x[tile_s.begin, tile_n, :]
        out[tile_n, :] = acc.to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def first_of_tuned_steps(x: torch.Tensor) -> torch.Tensor:
    """Each row's sum of every step block's first step: a step block the
    search tunes, no reduction."""
    steps, n, d = x.size()
    hl.specialize(d)
    out = torch.empty([n, d], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([tile_n, d], dtype=F32)
        for tile_s in hl.tile(steps):
            acc = acc + x[tile_s.begin, tile_n, :]
        out[tile_n, :] = acc.to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def sum_half_rows(x: torch.Tensor) -> torch.Tensor:
    """The step sum of each row's first half: a partial slice, not ``:``."""
    steps, n, d = x.size()
    out = torch.zeros([n, d], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([tile_n, 64], dtype=F32)
        for tile_s in hl.tile(steps, block_size=1):
            acc = acc + x[tile_s.begin, tile_n, :64]
        out[tile_n, :64] = acc.to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def clear_then_sum(x: torch.Tensor) -> torch.Tensor:
    """Each row cleared by a whole-row store before the loop, then its
    step sum stored after it."""
    steps, n, d = x.size()
    hl.specialize(d)
    out = torch.empty([n, d], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        out[tile_n, :] = hl.zeros([tile_n, d], dtype=x.dtype)
        acc = hl.zeros([tile_n, d], dtype=F32)
        for tile_s in hl.tile(steps, block_size=1):
            acc = acc + x[tile_s.begin, tile_n, :]
        out[tile_n, :] = acc.to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def sum_and_count(x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Each row's step sum, the steps also counted with an atomic add."""
    steps, n, d = x.size()
    hl.specialize(d)
    out = torch.empty([n, d], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([tile_n, d], dtype=F32)
        for tile_s in hl.tile(steps, block_size=1):
            acc = acc + x[tile_s.begin, tile_n, :]
            hl.atomic_add(count, [tile_n], 1)
        out[tile_n, :] = acc.to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def sum_plus_first(x: torch.Tensor) -> torch.Tensor:
    """Each row's step sum plus the sum of its first elements, read as one
    value a row at an integer column."""
    steps, n, d = x.size()
    hl.specialize(d)
    out = torch.empty([n, d], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([tile_n, d], dtype=F32)
        lead = hl.zeros([tile_n], dtype=F32)
        for tile_s in hl.tile(steps, block_size=1):
            acc = acc + x[tile_s.begin, tile_n, :]
            lead = lead + x[tile_s.begin, tile_n, 0]
        out[tile_n, :] = (acc + lead[:, None]).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def sum_and_first(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's step sum, stored whole, beside the sum of its first
    elements, stored as one value a row."""
    steps, n, d = x.size()
    hl.specialize(d)
    out = torch.empty([n, d], dtype=x.dtype, device=x.device)
    first = torch.empty([n], dtype=F32, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([tile_n, d], dtype=F32)
        lead = hl.zeros([tile_n], dtype=F32)
        for tile_s in hl.tile(steps, block_size=1):
            acc = acc + x[tile_s.begin, tile_n, :]
            lead = lead + x[tile_s.begin, tile_n, 0]
        out[tile_n, :] = (acc + lead[:, None]).to(out.dtype)
        first[tile_n] = lead
    return out, first


@helion.kernel(backend="metal", static_shapes=True)
def row_norms(x: torch.Tensor) -> torch.Tensor:
    """Each row's sum of squares over the steps: a reduction."""
    steps, n, d = x.size()
    hl.specialize(d)
    out = torch.empty([n], dtype=F32, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([tile_n], dtype=F32)
        for tile_s in hl.tile(steps, block_size=1):
            v = x[tile_s.begin, tile_n, :].to(F32)
            acc = acc + (v * v).sum(-1)
        out[tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def scale_rows(x: torch.Tensor) -> torch.Tensor:
    """Rows scaled in one pass: no loop."""
    n, d = x.size()
    hl.specialize(d)
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        out[tile_n, :] = x[tile_n, :] * 2
    return out


def _cores(count: int) -> mock._patch[mock.MagicMock]:
    return mock.patch(
        "helion._compiler.metal.grid_budget.gpu_cores", return_value=count
    )


def _seeds(bound: BoundKernel, cores: int = 16) -> list[tuple[object, object]]:
    """The heuristic's seeds' ``(block_sizes, num_warps)`` on ``cores`` GPU
    cores."""
    with _cores(cores):
        seeds = heuristic_seeds(MetalMergeRowsHeuristic, bound)
    return [(c.config["block_sizes"], c.config["num_warps"]) for c in seeds]


def _merge_args(d: int) -> tuple[torch.Tensor, ...]:
    return (
        torch.randn(4, 8, 4, d, dtype=F32),
        torch.randn(4, 8, 4, dtype=F32),
        torch.randn(8, 4, d, dtype=torch.float16),
    )


def _steps(n: int, d: int = 128) -> tuple[torch.Tensor]:
    return (torch.randn(4, n, d, dtype=torch.float16),)


class TestMergeRowsSeed(unittest.TestCase):
    def test_merge(self) -> None:
        """One row per program on both grid axes, a row's 128 elements one
        a thread; search-only, so the default keeps its tile."""
        with _cores(16):
            bound = merge.bind(_merge_args(128))
            spec = bound.config_spec
        self.assertEqual(_seeds(bound), [([1, 1], 4)])
        self.assertIn(MetalMergeRowsHeuristic.name, spec.autotuner_heuristics)
        self.assertEqual(spec.default_config().config["block_sizes"], [8, 4])

    def test_row_width_sets_the_simd_groups(self) -> None:
        """One SIMD group for 32 elements; 96, padded to 128, take four;
        4096 take the full threadgroup."""
        self.assertEqual(_seeds(merge.bind(_merge_args(32))), [([1, 1], 1)])
        self.assertEqual(_seeds(merge.bind(_merge_args(96))), [([1, 1], 4)])
        self.assertEqual(_seeds(merge.bind(_merge_args(4096))), [([1, 1], 32)])

    def test_row_narrower_than_a_simd_group_gets_none(self) -> None:
        self.assertEqual(_seeds(merge.bind(_merge_args(16))), [])

    def test_one_axis_grid(self) -> None:
        self.assertEqual(_seeds(sum_steps.bind(_steps(64, 256))), [([1], 8)])

    def test_rows_past_the_occupancy_budget_get_none(self) -> None:
        """One core budgets 64 programs: 64 rows fit, 128 do not."""
        self.assertEqual(_seeds(sum_steps.bind(_steps(64)), cores=1), [([1], 4)])
        self.assertEqual(_seeds(sum_steps.bind(_steps(128)), cores=1), [])

    def test_tuned_step_block_gets_none(self) -> None:
        self.assertEqual(_seeds(first_of_tuned_steps.bind(_steps(64))), [])

    def test_partial_slice_gets_none(self) -> None:
        self.assertEqual(_seeds(sum_half_rows.bind(_steps(64))), [])

    def test_store_before_the_loop_gets_none(self) -> None:
        self.assertEqual(_seeds(clear_then_sum.bind(_steps(64))), [])

    def test_atomics_get_none(self) -> None:
        count = torch.zeros(64, dtype=torch.int32)
        self.assertEqual(_seeds(sum_and_count.bind((*_steps(64), count))), [])

    def test_load_of_one_value_a_row(self) -> None:
        """A step's value of each row read at an integer column."""
        self.assertEqual(_seeds(sum_plus_first.bind(_steps(64))), [([1], 4)])

    def test_store_of_one_value_a_row_gets_none(self) -> None:
        self.assertEqual(_seeds(sum_and_first.bind(_steps(64))), [])

    def test_reduction_gets_none(self) -> None:
        self.assertEqual(_seeds(row_norms.bind(_steps(64))), [])

    def test_no_loop_gets_none(self) -> None:
        x = torch.randn(64, 256, dtype=torch.float16)
        self.assertEqual(_seeds(scale_rows.bind((x,))), [])


if __name__ == "__main__":
    unittest.main()
