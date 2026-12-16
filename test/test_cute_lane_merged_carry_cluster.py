"""The sum of a lane-merged carry after a cluster-split loop.

``acc = hl.zeros([tile_m, bn])`` accumulated in ``for tile_n in hl.tile(n,
block_size=bn)`` and read by ``acc.sum(-1)`` after the loop is one scalar per
thread on CuTe (test_cute_lane_merged_carries.py).  Under ``cute_cluster_n``
the loop's one tile divides across the CTAs of a thread-block cluster, so a
thread leaves the loop with the partial of its own CTA's slice.  The sum
after the loop has to combine those across the cluster: a CTA-local reduce
would have every CTA store its own slice's sum to the row's one output
element.  A value that does not come out of the loop is computed alike by
every CTA, and its reduction over the same dim stays within the CTA; so does
the sum of a carry from a loop the cluster did not split, when another loop
over the same block takes the split.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    import contextlib

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

_CTA_REDUCE = "_cute_grouped_reduce_shared_two_stage"
_CLUSTER_REDUCE = "_cute_grouped_reduce_cluster"


@helion.kernel(backend="cute", static_shapes=True)
def _manual_sum(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    bn = hl.register_block_size(n)
    out = torch.zeros([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, bn], dtype=x.dtype)
        for tile_n in hl.tile(n, block_size=bn):
            acc = acc + x[tile_m, tile_n]
        out[tile_m] = acc.sum(-1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _manual_sum_and_first(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    bn = hl.register_block_size(n)
    out = torch.zeros([m], dtype=x.dtype, device=x.device)
    first = torch.zeros([m], dtype=torch.int32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, bn], dtype=x.dtype)
        for tile_n in hl.tile(n, block_size=bn):
            acc = acc + x[tile_m, tile_n]
        out[tile_m] = acc.sum(-1)
        first[tile_m] = x[tile_m, 0].to(torch.int32)[:, None].expand(-1, bn).amax(-1)
    return out, first


@helion.kernel(backend="cute", static_shapes=True)
def _manual_sum_then_copy(
    x: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    bn = hl.register_block_size(n)
    bk = hl.register_block_size(z.shape[1])
    out = torch.zeros([m], dtype=x.dtype, device=x.device)
    z_copy = torch.zeros_like(z)
    x_copy = torch.zeros_like(x)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, bn], dtype=x.dtype)
        for tile_n, tile_k in hl.tile([n, z.shape[1]], block_size=[bn, bk]):
            acc = acc + x[tile_m, tile_n]
            z_copy[tile_m, tile_k] = z[tile_m, tile_k]
        for tile_n in hl.tile(n, block_size=bn):
            x_copy[tile_m, tile_n] = x[tile_m, tile_n]
        out[tile_m] = acc.sum(-1)
    return out, z_copy, x_copy


@helion.kernel(backend="cute", static_shapes=True)
def _copy_then_repeated_manual_sum(
    x: torch.Tensor, z: torch.Tensor, limits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    bn = hl.register_block_size(n)
    bk = hl.register_block_size(z.shape[1])
    out = torch.zeros([m], dtype=x.dtype, device=x.device)
    z_copy = torch.zeros_like(z)
    x_copy = torch.zeros_like(x)
    for row in hl.grid(m):
        for tile_n in hl.tile(n, block_size=bn):
            x_copy[row, tile_n] = x[row, tile_n]
        iteration = hl.full([], 0, dtype=torch.int32)
        limit = limits[row]
        total = hl.zeros([], dtype=x.dtype)
        while iteration < limit:
            acc = hl.zeros([bn], dtype=x.dtype)
            for tile_n, tile_k in hl.tile([n, z.shape[1]], block_size=[bn, bk]):
                acc = acc + x[row, tile_n] * (limit - iteration)
                z_copy[row, tile_k] = z[row, tile_k]
            total = total + acc.sum(-1)
            iteration = iteration + 1
        out[row] = total
    return out, z_copy, x_copy


def _target() -> contextlib.AbstractContextManager[None]:
    # The cluster exchange sizes its buffers against the reduction budget.
    return cpu_render_target(reduction_smem_budget_bytes=232448)


@pytest.fixture(scope="module")
def bound() -> BoundKernel[object]:
    with _target():
        return cpu_bind(_manual_sum, (torch.empty(4, 4096),))


def _code(bound: BoundKernel[object], block: int, threads: int, cluster: int) -> str:
    """Four rows of 4096 columns in tiles of ``block`` on ``threads``
    threads of 16-byte packets, each row split over ``cluster`` CTAs."""
    with _target():
        return bound.to_code(
            helion.Config(
                block_sizes=[block, 1],
                num_threads=[threads, 0],
                cute_vector_widths=[4, 1],
                cute_lane_layouts=["strided", "blocked"],
                cute_cluster_n=cluster,
            )
        )


def _kernel(code: str) -> ast.FunctionDef:
    return next(
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )


def _reduces(code: str) -> tuple[list[ast.Call], list[ast.Call]]:
    """The cross-thread reduce calls of the rendered kernel: those in the
    statements after its last device loop, and those in a loop or before
    it."""
    function = _kernel(code)
    loop = max(
        index for index, node in enumerate(function.body) if isinstance(node, ast.For)
    )

    def calls(nodes: list[ast.stmt]) -> list[ast.Call]:
        return [
            node
            for statement in nodes
            for node in ast.walk(statement)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in (_CTA_REDUCE, _CLUSTER_REDUCE)
        ]

    return calls(function.body[loop + 1 :]), calls(function.body[: loop + 1])


def _name(call: ast.Call) -> str:
    assert isinstance(call.func, ast.Name)
    return call.func.id


def test_the_sum_after_a_cluster_split_loop_combines_across_the_cluster(
    bound: BoundKernel[object],
) -> None:
    code = _code(bound, 4096, 64, 2)
    # Two CTAs per row, each loading its own 2048 columns.
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
    assert "cute.arch.block_idx()[1]) * 2048" in code
    after_loop, elsewhere = _reduces(code)
    assert not elsewhere
    (reduce,) = after_loop
    assert _name(reduce) == _CLUSTER_REDUCE
    keywords = {
        keyword.arg: ast.literal_eval(keyword.value) for keyword in reduce.keywords
    }
    assert keywords == {"group_span": 64, "cluster_n": 2}


def test_another_reduction_after_the_split_loop_stays_within_the_cta() -> None:
    # Every CTA loads x[row, 0] itself, so the maximum of its broadcast along
    # bn needs no exchange (which has no int32 store, and would refuse the
    # config): only the carry's sum takes the cluster's.
    with _target():
        bound = cpu_bind(_manual_sum_and_first, (torch.empty(4, 4096),))
    code = _code(bound, 4096, 64, 2)
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
    after_loop, elsewhere = _reduces(code)
    assert not elsewhere
    assert [(_name(call), ast.literal_eval(call.args[1])) for call in after_loop] == [
        (_CLUSTER_REDUCE, "sum"),
        (_CTA_REDUCE, "max"),
    ]


def test_the_sum_of_a_carry_from_an_unsplit_loop_stays_within_the_cta() -> None:
    # The loop over bn and bk has two lane-looped axes and is not split, so
    # every CTA folds the whole row into the carry.  The copy loop after it
    # splits bn across the cluster; the sum still reads whole rows, which
    # the exchange would add once per CTA.
    with _target():
        bound = cpu_bind(
            _manual_sum_then_copy, (torch.empty(4, 4096), torch.empty(4, 8))
        )
        code = bound.to_code(
            helion.Config(
                block_sizes=[4096, 8, 1],
                num_threads=[64, 1, 0],
                cute_vector_widths=[4, 1, 1],
                cute_lane_layouts=["strided", "blocked", "blocked"],
                cute_cluster_n=2,
            )
        )
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
    carry_loop, copy_loop = (
        ast.unparse(node) for node in _kernel(code).body if isinstance(node, ast.For)
    )
    assert "block_idx()[1]" not in carry_loop
    assert "cute.arch.block_idx()[1]) * 2048" in copy_loop
    after_loops, elsewhere = _reduces(code)
    assert not elsewhere
    assert [_name(call) for call in after_loops] == [_CTA_REDUCE]


def test_a_carry_sum_across_the_cluster_does_not_repeat_in_a_while() -> None:
    # The copy loop takes the split.  The loop over bn and bk in the while
    # is another strategy's and is not sliced with it: every CTA folds the
    # whole row into the carry, and its sum stays within the CTA.  The
    # exchange, whose barrier has one phase, would wait on it again in the
    # second trip of the while.
    with _target():
        bound = cpu_bind(
            _copy_then_repeated_manual_sum,
            (
                torch.empty(4, 4096),
                torch.empty(4, 8),
                torch.empty(4, dtype=torch.int32),
            ),
        )
        code = bound.to_code(
            helion.Config(
                block_sizes=[4096, 8],
                num_threads=[64, 1],
                cute_vector_widths=[4, 1],
                cute_lane_layouts=["strided", "blocked"],
                cute_cluster_n=2,
            )
        )
    assert "_helion_cute_cluster_shape = (1, 2, 1)" in code
    (loop,) = (node for node in ast.walk(_kernel(code)) if isinstance(node, ast.While))
    repeated = ast.unparse(loop)
    assert "block_idx()[1]" not in repeated
    assert _CTA_REDUCE in repeated
    assert _CLUSTER_REDUCE not in repeated


def test_a_loop_of_several_tiles_is_not_split(bound: BoundKernel[object]) -> None:
    # The cluster exchange runs once per kernel, so the split takes the
    # whole extent in one tile; two tiles of 2048 keep one CTA per row.
    code = _code(bound, 2048, 64, 2)
    assert "_helion_cute_cluster_shape" not in code
    after_loop, elsewhere = _reduces(code)
    assert not elsewhere
    assert [_name(call) for call in after_loop] == [_CTA_REDUCE]


def test_a_split_with_one_warp_per_cta_is_refused(bound: BoundKernel[object]) -> None:
    # A warp shuffle never leaves its CTA; the config used to compile and
    # store each CTA's partial.
    with pytest.raises(exc.BackendUnsupported, match="cross-warp reduce group"):
        _code(bound, 4096, 32, 2)
