"""What a ``cute_cluster_n`` split of a lane loop reaches
(``helion/_compiler/cute/lane_cluster_split.py``).

The split divides the one tile of a per-thread strategy's lane-looped axis
across the CTAs of a thread-block cluster, so a reduction over that tile
has to combine across the cluster.  The cluster exchange needs a cross-warp
group: with one warp per CTA the config is refused, where the direct warp
reduction of a vectorized lane loop used to reduce each CTA's slice alone.
The split is also that strategy's alone: ``hl.tile([n, k], block_size=[bn,
bk])`` beside ``hl.tile(n, block_size=bn)`` is another strategy over ``bn``,
whose loops the split's checks took to run whole in every CTA.  They shared
the block's lane context and were sliced through it.  And a scan, a sort or
a gather along the split axis reads the tile from memory again in every CTA,
its peers' slices included: a split of a tile whose tensor the kernel stores
to is refused.
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import cpu_render_target
from helion._testing.cluster_split_kernels import copy_then_carry_sum
from helion._testing.cluster_split_kernels import copy_then_tile_sums
from helion._testing.cluster_split_kernels import row_cumsum
from helion._testing.cluster_split_kernels import row_cumsum_in_place
from helion._testing.cluster_split_kernels import squared_tile_sums
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    import contextlib

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_CTA_REDUCE = "_cute_grouped_reduce_shared_two_stage("
_CLUSTER_REDUCE = "_cute_grouped_reduce_cluster("
_WARP_REDUCE = "cute.arch.warp_reduction_sum("


def _row_sort_in_place(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            values, _ = torch.sort(x[tile_m, tile_n], dim=-1)
            x[tile_m, tile_n] = values
    return x


def _row_stable_sort_in_place(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            values, _ = torch.sort(x[tile_m, tile_n], dim=-1, stable=True)
            x[tile_m, tile_n] = values
    return x


def _fill_then_gather(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Two loops of one strategy over ``bn``: the first stores what the
    second gathers along the row."""
    m, n = x.shape
    bn = hl.register_block_size(n)
    doubled = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=bn):
            doubled[tile_m, tile_n] = x[tile_m, tile_n] * 2
        for tile_n in hl.tile(n, block_size=bn):
            out[tile_m, tile_n] = torch.gather(
                doubled[tile_m, tile_n], 1, ids[tile_m, tile_n]
            )
    return out


def _fill_then_gather_rows(x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """``_fill_then_gather`` gathering along the rows."""
    m, n = x.shape
    bn = hl.register_block_size(n)
    doubled = torch.empty_like(x)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=bn):
            doubled[tile_m, tile_n] = x[tile_m, tile_n] * 2
        for tile_n in hl.tile(n, block_size=bn):
            out[tile_m, tile_n] = torch.gather(
                doubled[tile_m, tile_n], 0, ids[tile_m, tile_n]
            )
    return out


def _target() -> contextlib.AbstractContextManager[None]:
    # The cluster exchange sizes its buffers against the reduction budget.
    return cpu_render_target(reduction_smem_budget_bytes=232448)


def _bind(fn: Callable[..., object], *args: torch.Tensor) -> BoundKernel[object]:
    with _target():
        return cpu_bind(helion.kernel(fn, backend="cute", static_shapes=True), args)


@pytest.fixture(scope="module")
def squared_sums() -> BoundKernel[object]:
    return _bind(squared_tile_sums, torch.empty((8, 2048), dtype=torch.bfloat16))


@pytest.fixture(scope="module")
def sibling_sums() -> BoundKernel[object]:
    return _bind(copy_then_tile_sums, torch.empty(4, 1024), torch.empty(4, 8))


def _row_code(bound: BoundKernel[object], threads: int, vec: int) -> str:
    """Rows of 2048 columns in one tile on ``threads`` threads of ``vec``-wide
    packets, each row split over a cluster of two CTAs."""
    with _target():
        return bound.to_code(
            helion.Config(
                block_sizes=[1, 2048],
                num_threads=[1, threads],
                cute_vector_widths=[1, vec],
                cute_lane_layouts=["blocked", "strided"],
                cute_cluster_n=2,
            )
        )


def _sibling_loops(bound: BoundKernel[object], threads: int) -> tuple[str, str, str]:
    """A kernel that copies 1024 columns in a loop over bn and then runs a
    loop over bn and bk (8 columns on one thread), on ``threads`` threads of
    4-wide packets with a cluster of two CTAs: the rendered source and its
    two device loops, the copy loop first."""
    with _target():
        code = bound.to_code(
            helion.Config(
                block_sizes=[1024, 8, 1],
                num_threads=[threads, 1, 1],
                cute_vector_widths=[4, 1, 1],
                cute_lane_layouts=["strided", "blocked", "blocked"],
                cute_cluster_n=2,
            )
        )
    kernel = next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    copy_loop, sibling_loop = (
        ast.unparse(node) for node in kernel.body if isinstance(node, ast.For)
    )
    return code, copy_loop, sibling_loop


def _lane_trips(loop: str) -> list[int]:
    return [int(trips) for trips in re.findall(r"for lane_\d+ in range\((\d+)\)", loop)]


@pytest.mark.parametrize("vec", [4, 16])
def test_a_one_warp_split_of_a_vectorized_lane_loop_is_refused(
    squared_sums: BoundKernel[object], vec: int
) -> None:
    # A warp shuffle never leaves its CTA.  The config used to compile to
    # cute.arch.warp_reduction_sum under the cluster's launch shape, and
    # stored the square of one CTA's 1024 columns.
    with pytest.raises(exc.BackendUnsupported, match="cross-warp reduce group"):
        _row_code(squared_sums, 32, vec)


def test_a_two_warp_split_reduces_across_the_cluster(
    squared_sums: BoundKernel[object],
) -> None:
    code = _row_code(squared_sums, 64, 16)
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
    assert "cute.arch.block_idx()[1]) * 1024" in code
    assert code.count(_CLUSTER_REDUCE) == 1
    assert "cute.arch.warp_reduction_" not in code
    assert _CTA_REDUCE not in code


def test_a_loop_of_another_strategy_over_the_split_block_runs_whole() -> None:
    # The copy loop over bn takes the split.  The loop over bn and bk has two
    # lane-looped axes, which the split does not take, and the split's race
    # check counted its accesses as replayed by every CTA: each CTA folds
    # the whole row into the carry and stores the row's sum.  Sliced, each
    # CTA stored the sum of its own 512 columns.
    bound = _bind(copy_then_carry_sum, torch.empty(4, 1024), torch.empty(4, 8))
    code, copy_loop, carry_loop = _sibling_loops(bound, 64)
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
    # 1024 columns on 64 threads of 4-wide packets: 2 packets per thread in
    # a CTA's slice of 512, 4 in the whole row.
    assert "cute.arch.block_idx()[1]) * 512" in copy_loop
    assert _lane_trips(copy_loop) == [2]
    assert "block_idx()[1]" not in carry_loop
    assert _lane_trips(carry_loop) == [4, 8]
    assert code.count(_CTA_REDUCE) == 1
    assert _CLUSTER_REDUCE not in code


@pytest.mark.parametrize(
    ("threads", "packets", "reduce"),
    [(64, 4, _CTA_REDUCE), (32, 8, _WARP_REDUCE)],
    ids=["two_warps", "one_warp"],
)
def test_a_reduction_in_that_loop_stays_within_the_cta(
    sibling_sums: BoundKernel[object], threads: int, packets: int, reduce: str
) -> None:
    # The reduction asks the strategy of the loop it is in whether its block
    # is split, and that loop reads the whole row.  Through the shared lane
    # context it took the cluster exchange on two warps, and on one warp the
    # direct warp reduce of a slice (which the split's own loop now refuses).
    code, copy_loop, sum_loop = _sibling_loops(sibling_sums, threads)
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
    assert "cute.arch.block_idx()[1]) * 512" in copy_loop
    assert "block_idx()[1]" not in sum_loop
    assert _lane_trips(sum_loop) == [packets, 8]
    assert sum_loop.count(reduce) == 1
    assert code.count(reduce) == 1
    assert _CLUSTER_REDUCE not in code


def _reread_code(fn: Callable[..., object], *, gathers: bool = False) -> str:
    """Rows of 256 columns in one tile on 64 scalar threads, strided, each
    row split over a cluster of two CTAs.  ``gathers`` is for the kernel
    with an index argument, whose column block is registered and comes
    first in the config."""
    args = [torch.empty(4, 256)]
    order = slice(None)
    if gathers:
        args.append(torch.zeros(4, 256, dtype=torch.int64))
        order = slice(None, None, -1)
    bound = _bind(fn, *args)
    with _target():
        return bound.to_code(
            helion.Config(
                block_sizes=[1, 256][order],
                num_threads=[1, 64][order],
                cute_vector_widths=[1, 1],
                cute_lane_layouts=["blocked", "strided"][order],
                cute_cluster_n=2,
            )
        )


@pytest.mark.parametrize(
    "fn",
    [
        row_cumsum_in_place,
        _row_sort_in_place,
        _row_stable_sort_in_place,
        _fill_then_gather,
    ],
)
def test_a_split_of_a_stored_tile_that_an_op_reads_again_is_refused(
    fn: Callable[..., object],
) -> None:
    # Under a split a scan has only its serial fallback, which like the rank
    # sort reads every position of the tile from memory again, and a gather
    # reads the positions its indices name: a CTA would read its peer's
    # slice, which the peer stores to, in no order.  The race check took the
    # load for the CTA's own slice and admitted all four.
    with pytest.raises(
        exc.BackendUnsupported, match="reads again from a tensor the kernel stores"
    ):
        _reread_code(fn, gathers=fn is _fill_then_gather)


def test_a_split_of_a_scanned_tile_that_nothing_stores_is_kept() -> None:
    code = _reread_code(row_cumsum)
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
    assert "cute.arch.block_idx()[1]) * 128" in code
    # Every CTA reads all 256 columns of the row for its own 128 prefixes.
    assert "for scan_i in range(cutlass.Int32(0), cutlass.Int32(256)" in code


def test_a_reread_along_another_block_of_the_same_extent_keeps_the_split() -> None:
    # 128 rows and 128 columns: two blocks of one extent.  The gather reads
    # along the rows, so every element it reads is in its CTA's own 64
    # columns, although the kernel stores to the tensor it gathers from.
    bound = _bind(
        _fill_then_gather_rows,
        torch.empty(128, 128),
        torch.zeros(128, 128, dtype=torch.int64),
    )
    with _target():
        code = bound.to_code(
            helion.Config(
                block_sizes=[128, 1],
                num_threads=[64, 1],
                cute_vector_widths=[1, 1],
                cute_lane_layouts=["strided", "blocked"],
                cute_cluster_n=2,
            )
        )
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
    assert code.count("cute.arch.block_idx()[1]) * 64") == 2
