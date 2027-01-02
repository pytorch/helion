"""A cross-thread reduce recorded over a vectorized lane loop's block is
emitted once a lane and is the block's only once a pass has folded the lanes
into it (``hoist_warp_reduce._try_collapse_lane_reduce``,
``fold_lane_reductions``).  ``hoist_warp_reduce``'s V-loop of their own
gives a store a place where the kernel was refused before, counting on that
fold.  The refusal it stands in for is asked again of the statements that
the rewrites of the device body leave
(``refuse_reductions_left_in_their_lanes``): the bounded reduction
sequence's variant rewrites its lane loops and folds none of them, and a
vector lane loop that the hoist leaves in place keeps its reduces."""

from __future__ import annotations

import ast
import contextvars
import itertools
import textwrap
import threading
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.ast_read_writes import binding_targets
from helion._compiler.cute import companion_config
from helion._compiler.cute import hoist_warp_reduce
from helion._compiler.cute.fold_lane_reductions import fold_site_identity
from helion._compiler.cute.hoist_warp_reduce import hoist_warp_reduce_from_vloop
from helion._compiler.cute.hoist_warp_reduce import refuse_reductions_left_in_a_kernel
from helion._compiler.cute.hoist_warp_reduce import (
    refuse_reductions_left_in_their_lanes,
)
from helion._compiler.cute.kernel_generators import REGENERATION
from helion._compiler.cute.lane_memory_order import MemoryFacts
from helion._compiler.cute.state import collect_lane_reduces
from helion._compiler.cute.state import lane_reduce_lists
from helion._compiler.cute.state import rendered_lane_reduces
from helion._compiler.cute.unroll_lane_loads import LaneUnrollNotApplied
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import stage_sources
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only

_PARTIAL_READ = (
    "reduction left in a vector lane loop: a statement other than an "
    "assignment reads one V lane's partial"
)


@pytest.fixture
def cpu_target() -> Iterator[None]:
    pytest.importorskip("cutlass")
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _centred_rows_then_sum(
    x: torch.Tensor, out: torch.Tensor, top: torch.Tensor, total: torch.Tensor
) -> torch.Tensor:
    """Sweep 1: the row's maximum of squares, carried, and the row stored
    centred on the tile's maximum.  Sweep 2: a sum that reads the carry."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        best = hl.zeros([tile_r], dtype=torch.float32)
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            tile_max = torch.amax(v * v, dim=-1)
            out[tile_r, tile_c] = (v - tile_max[:, None]).to(out.dtype)
            best = torch.maximum(best, tile_max)
        for tile_d in hl.tile(cols):
            w = x[tile_r, tile_d].to(torch.float32)
            acc = acc + torch.sum(w - best[:, None], dim=-1)
        top[tile_r] = best
        total[tile_r] = acc
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _max_then_sum(
    x: torch.Tensor, top: torch.Tensor, total: torch.Tensor
) -> torch.Tensor:
    """The twin without a store: a maximum into a maximum."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        best = hl.zeros([tile_r], dtype=torch.float32)
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            best = torch.maximum(best, torch.amax(v * v, dim=-1))
        for tile_d in hl.tile(cols):
            w = x[tile_r, tile_d].to(torch.float32)
            acc = acc + torch.sum(w - best[:, None], dim=-1)
        top[tile_r] = best
        total[tile_r] = acc
    return top


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _sum_into_max_then_stored_sum(
    x: torch.Tensor, out: torch.Tensor, top: torch.Tensor, total: torch.Tensor
) -> torch.Tensor:
    """Sweep 1 stores nothing and carries a maximum of the tiles' sums;
    sweep 2 stores the row beside a sum that reads the carry."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        best = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            best = torch.maximum(best, torch.sum(v, dim=-1))
        for tile_d in hl.tile(cols):
            w = x[tile_r, tile_d].to(torch.float32)
            acc = acc + torch.sum(w - best[:, None], dim=-1)
            out[tile_r, tile_d] = (w * best[:, None]).to(out.dtype)
        top[tile_r] = best
        total[tile_r] = acc
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _last_max_then_sum(
    x: torch.Tensor, top: torch.Tensor, total: torch.Tensor
) -> torch.Tensor:
    """``_max_then_sum`` with the last tile's maximum for the carry: the
    bounded variant keeps that maximum once a lane and is declined."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        best = hl.zeros([tile_r], dtype=torch.float32)
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            best = torch.amax(v * v, dim=-1)
        for tile_d in hl.tile(cols):
            w = x[tile_r, tile_d].to(torch.float32)
            acc = acc + torch.sum(w - best[:, None], dim=-1)
        top[tile_r] = best
        total[tile_r] = acc
    return top


def _bound(kernel: helion.Kernel) -> helion.runtime.kernel.BoundKernel:
    x = torch.empty(3, 768, dtype=torch.float32)
    stats = (torch.empty(3), torch.empty(3))
    stored = kernel not in (_max_then_sum, _last_max_then_sum)
    args = (x, torch.empty_like(x), *stats) if stored else (x, *stats)
    return cpu_bind(kernel, args)


_FOUR_PACKETS = {
    "block_sizes": [1, 1024, 1024],
    "num_threads": [0, 64, 64],
    "pid_type": "flat",
    "cute_vector_widths": [1, 4, 4],
    "cute_lane_layouts": ["blocked", "strided", "strided"],
    "cute_cluster_n": 1,
}
_SEQUENCES = ("bounded", "bounded_layout")


def _at(bound: helion.runtime.kernel.BoundKernel, sequence: str | None) -> str:
    extra = {} if sequence is None else {"cute_reduction_sequence": sequence}
    config = helion.Config(**_FOUR_PACKETS, **extra)
    return bound.to_code(bound.config_spec.normalized_config(config))


def _bounded_seed(bound: helion.runtime.kernel.BoundKernel) -> helion.Config:
    """The first of the compiler's seeds that names a bounded sequence."""
    return next(
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_reduction_sequence") in _SEQUENCES
    )


@pytest.mark.parametrize("sequence", _SEQUENCES)
def test_a_bounded_variant_does_not_store_from_one_lanes_reduction(
    cpu_target: None, sequence: str
) -> None:
    """The variant's lane loops are rewritten for the cache and no pass
    folds them, so the maximum that the loop of its own lets the hoist take
    out of the vector lane loop stays in the lane loop, once a lane, and
    the store behind it would read one lane's maximum.  The config is
    refused with the message it had before the loop of its own.  The same
    layout without the sequence has no variant: the lanes are folded and
    the store reads the tile's maximum."""
    bound = _bound(_centred_rows_then_sum)
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_READ):
        _at(bound, sequence)
    code = _at(bound, None)
    assert "_bounded(" not in code and "_fold_parts_" in code


def test_a_seed_with_the_bounded_sequence_does_not_store_from_one_lanes_reduction(
    cpu_target: None,
) -> None:
    bound = _bound(_centred_rows_then_sum)
    with pytest.raises(exc.BackendUnsupported, match=_PARTIAL_READ):
        bound.to_code(_bounded_seed(bound))


def test_a_bounded_variant_without_a_store_is_as_it_was(cpu_target: None) -> None:
    """The twin without a store has no loop of its own and no store in a
    lane loop: its variant is attached as before, and stands beside the
    kernel among its device functions."""
    bound = _bound(_max_then_sum)
    for sequence in _SEQUENCES:
        with collect_lane_reduces() as functions:
            assert "_bounded(" in _at(bound, sequence)
        assert functions == [((), False), ((), False)]
    assert "_bounded(" in bound.to_code(_bounded_seed(bound))


def test_a_bounded_variant_that_is_dropped_is_no_device_function_of_the_kernel(
    cpu_target: None,
) -> None:
    """The kernel's device functions are those of its module: the variant
    that keeps a maximum once a lane is declined and leaves the kernel
    alone."""
    with collect_lane_reduces() as functions:
        code = _at(_bound(_last_max_then_sum), "bounded")
    assert "_bounded(" not in code
    assert functions == [((), False)]


def test_a_kernel_that_only_a_loop_of_its_own_compiles_keeps_no_reduce_in_a_lane_loop(
    cpu_target: None,
) -> None:
    """The second sweep's store has its place by the loop of its own; the
    first sweep stores nothing, and its sum stays once a lane in the
    variant (the carry is a maximum, which the lane-reduce collapse does
    not fold a sum into), as it does in a kernel without the second
    sweep's store.  Such a kernel compiled to that before; this one did not
    compile at all, so it is refused, with the message it had."""
    bound = _bound(_sum_into_max_then_stored_sum)
    with pytest.raises(exc.BackendUnsupported, match="cross-lane reduction fold"):
        bound.to_code(_bounded_seed(bound))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _kept_sums(
    x: torch.Tensor, y: torch.Tensor, o2: torch.Tensor, r4: torch.Tensor
) -> torch.Tensor:
    """The row stored between two sums, which keeps the vector lane loop
    with a reduce once per V lane, and a decayed carry fed from it."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        a4 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v1 = x[tile_r, tile_c].to(torch.float32)
            s2 = torch.sum(y[tile_r, tile_c].to(torch.float32), dim=-1)
            o2[tile_r, tile_c] = v1.to(o2.dtype)
            s3 = torch.sum(v1, dim=-1)
            a4 = a4 * 0.5 + s3 + s2
        r4[tile_r] = a4
    return o2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_maximum(
    x: torch.Tensor, o3: torch.Tensor, r4: torch.Tensor, r5: torch.Tensor
) -> torch.Tensor:
    """The row stored beside a maximum that reads a row operand."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        a4 = r4[tile_r]
        a5 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_d in hl.tile(cols):
            w1 = x[tile_r, tile_d].to(torch.float32)
            t1 = torch.amax(w1 - a4[:, None], dim=-1)
            a5 = torch.maximum(a5, t1)
            o3[tile_r, tile_d] = (w1 * a4[:, None]).to(o3.dtype)
        r5[tile_r] = a5
    return o3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _kept_sums_then_stored_maximum(
    x: torch.Tensor,
    y: torch.Tensor,
    o2: torch.Tensor,
    o3: torch.Tensor,
    r4: torch.Tensor,
    r5: torch.Tensor,
) -> torch.Tensor:
    """Both sweeps of the two kernels above over one row."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        a4 = hl.zeros([tile_r], dtype=torch.float32)
        a5 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v1 = x[tile_r, tile_c].to(torch.float32)
            s2 = torch.sum(y[tile_r, tile_c].to(torch.float32), dim=-1)
            o2[tile_r, tile_c] = v1.to(o2.dtype)
            s3 = torch.sum(v1, dim=-1)
            a4 = a4 * 0.5 + s3 + s2
        for tile_d in hl.tile(cols):
            w1 = x[tile_r, tile_d].to(torch.float32)
            t1 = torch.amax(w1 - a4[:, None], dim=-1)
            a5 = torch.maximum(a5, t1)
            o3[tile_r, tile_d] = (w1 * a4[:, None]).to(o3.dtype)
        r4[tile_r] = a4
        r5[tile_r] = a5
    return o3


def _static_code(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], **config: object
) -> str:
    bound = cpu_bind(kernel, args)
    return bound.to_code(bound.config_spec.normalized_config(helion.Config(**config)))


def _reduces_in_a_vector_lane_loop(
    code: str, lane: str = "vec_lane", helper: str = "_cute_grouped_reduce"
) -> int:
    return sum(
        isinstance(node, ast.Call) and helper in ast.unparse(node.func)
        for loop in ast.walk(ast.parse(code))
        if isinstance(loop, ast.For)
        and isinstance(loop.target, ast.Name)
        and loop.target.id.startswith(lane)
        for node in ast.walk(loop)
    )


def test_a_kernel_that_only_a_loop_of_its_own_compiles_keeps_no_reduce_in_a_vector_lane_loop(
    cpu_target: None,
) -> None:
    """The first sweep's vector lane loop keeps its reduces for the store
    between them, and a carry takes a V lane's partial from it: what the
    hoist takes for granted of a loop it leaves in place (KNOWN_GAPS.md,
    vector-lane-reduction-hoist).  That sweep alone compiles as it did.
    The second sweep's store has its place by the loop of its own, and
    without that form the lane fold refuses the kernel; with both sweeps
    the kernel would compile only by the form, with the first sweep's
    partial in it: it is refused with the message it had."""
    x = torch.empty(3, 1024, dtype=torch.bfloat16)
    rows = (torch.empty(3), torch.empty(3))
    wide = {"cute_lane_layouts": ["blocked", "strided"]}
    alone = _static_code(
        _kept_sums,
        (x, x.clone(), x.clone(), rows[0]),
        block_sizes=[1, 1024],
        num_threads=[0, 128],
        cute_vector_widths=[1, 8],
        **wide,
    )
    assert _reduces_in_a_vector_lane_loop(alone) == 2
    stored = _static_code(
        _stored_maximum,
        (x, x.clone(), *rows),
        block_sizes=[1, 1024],
        num_threads=[0, 128],
        cute_vector_widths=[1, 2],
        **wide,
    )
    assert _reduces_in_a_vector_lane_loop(stored) == 0
    assert "_cute_grouped_reduce" in stored
    with pytest.raises(exc.BackendUnsupported, match="cross-lane reduction fold"):
        _static_code(
            _kept_sums_then_stored_maximum,
            (x, x.clone(), x.clone(), x.clone(), *rows),
            block_sizes=[1, 1024, 1024],
            num_threads=[0, 64, 128],
            cute_vector_widths=[1, 8, 2],
            cute_lane_layouts=["blocked", "strided", "strided"],
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_carry(x: torch.Tensor, o3: torch.Tensor, r5: torch.Tensor) -> torch.Tensor:
    """The row stored minus the maximum of the tiles before, behind the
    maximum that the carry takes."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        a5 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_d in hl.tile(cols):
            w1 = x[tile_r, tile_d].to(torch.float32)
            t1 = torch.amax(w1, dim=-1)
            o3[tile_r, tile_d] = (w1 - a5[:, None]).to(o3.dtype)
            a5 = torch.maximum(a5, t1)
        r5[tile_r] = a5
    return o3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _kept_sums_then_stored_carry(
    x: torch.Tensor,
    y: torch.Tensor,
    o2: torch.Tensor,
    o3: torch.Tensor,
    r4: torch.Tensor,
    r5: torch.Tensor,
) -> torch.Tensor:
    """The sweep of ``_kept_sums``, then that of ``_stored_carry``."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        a4 = hl.zeros([tile_r], dtype=torch.float32)
        a5 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v1 = x[tile_r, tile_c].to(torch.float32)
            s2 = torch.sum(y[tile_r, tile_c].to(torch.float32), dim=-1)
            o2[tile_r, tile_c] = v1.to(o2.dtype)
            s3 = torch.sum(v1, dim=-1)
            a4 = a4 * 0.5 + s3 + s2
        for tile_d in hl.tile(cols):
            w1 = x[tile_r, tile_d].to(torch.float32)
            t1 = torch.amax(w1, dim=-1)
            o3[tile_r, tile_d] = (w1 - a5[:, None]).to(o3.dtype)
            a5 = torch.maximum(a5, t1)
        r4[tile_r] = a4
        r5[tile_r] = a5
    return o3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_maximum_then_stored_carry_then_kept_sums(
    x: torch.Tensor,
    y: torch.Tensor,
    o1: torch.Tensor,
    o2: torch.Tensor,
    o3: torch.Tensor,
    r4: torch.Tensor,
    r5: torch.Tensor,
    r6: torch.Tensor,
    r7: torch.Tensor,
) -> torch.Tensor:
    """The sweeps of ``_stored_maximum``, ``_stored_carry`` and
    ``_kept_sums`` over one row."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        b4 = r4[tile_r]
        b5 = hl.zeros([tile_r], dtype=torch.float32)
        a5 = hl.zeros([tile_r], dtype=torch.float32)
        a4 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_b in hl.tile(cols):
            u1 = x[tile_r, tile_b].to(torch.float32)
            q1 = torch.amax(u1 - b4[:, None], dim=-1)
            b5 = torch.maximum(b5, q1)
            o1[tile_r, tile_b] = (u1 * b4[:, None]).to(o1.dtype)
        for tile_d in hl.tile(cols):
            w1 = x[tile_r, tile_d].to(torch.float32)
            t1 = torch.amax(w1, dim=-1)
            o3[tile_r, tile_d] = (w1 - a5[:, None]).to(o3.dtype)
            a5 = torch.maximum(a5, t1)
        for tile_c in hl.tile(cols):
            v1 = x[tile_r, tile_c].to(torch.float32)
            s2 = torch.sum(y[tile_r, tile_c].to(torch.float32), dim=-1)
            o2[tile_r, tile_c] = v1.to(o2.dtype)
            s3 = torch.sum(v1, dim=-1)
            a4 = a4 * 0.5 + s3 + s2
        r5[tile_r] = b5
        r6[tile_r] = a5
        r7[tile_r] = a4
    return o3


_APPENDED_PARTIAL = (
    "reduction left in a vector lane loop: a lane's entry is appended to a "
    "list from one V lane's partial"
)


def test_a_kernel_that_only_a_loop_of_its_own_compiles_keeps_the_refusal_of_an_append(
    cpu_target: None,
) -> None:
    """The second sweep stores the row minus a carry, behind the maximum
    that the carry takes.  Left in its vector lane loop the store's append
    takes the carry that the lanes before have raised, and the hoist
    refuses the kernel for it.  With the loop of its own the maximum is
    hoisted and each entry reads the carry from ahead of the block: the
    sweep alone compiles, at one packet a thread, where no lane loop is
    around it.  Beside the first sweep, whose vector lane loop keeps its
    reduces (``_kept_sums``), the kernel would compile only by the form,
    with that sweep's partial in it: it is refused with the message it
    had."""
    x = torch.empty(3, 1024, dtype=torch.bfloat16)
    rows = (torch.empty(3), torch.empty(3))
    alone = _static_code(
        _stored_carry,
        (x, x.clone(), rows[0]),
        block_sizes=[1, 1024],
        num_threads=[0, 128],
        cute_vector_widths=[1, 8],
        cute_lane_layouts=["blocked", "strided"],
    )
    assert _reduces_in_a_vector_lane_loop(alone) == 0
    assert "_cute_grouped_reduce" in alone
    with pytest.raises(exc.BackendUnsupported, match=_APPENDED_PARTIAL):
        _static_code(
            _kept_sums_then_stored_carry,
            (x, x.clone(), x.clone(), x.clone(), *rows),
            block_sizes=[1, 1024, 1024],
            num_threads=[0, 128, 128],
            cute_vector_widths=[1, 8, 8],
            cute_lane_layouts=["blocked", "strided", "strided"],
        )


def test_a_kernel_is_refused_with_the_hoists_refusal_ahead_of_the_lane_folds(
    cpu_target: None,
) -> None:
    """Three sweeps of one row.  The first, at four packets a thread,
    stands in for the lane fold's refusal, the second for the hoist's of an
    appended partial, and the third keeps its reduces in its vector lane
    loop.  Without the form the hoist runs over the whole body ahead of the
    lane fold, so the kernel is refused for the append: that refusal is
    raised, not the one recorded first."""
    x = torch.empty(3, 1024, dtype=torch.bfloat16)
    outs = (x.clone(), x.clone(), x.clone(), x.clone())
    with pytest.raises(exc.BackendUnsupported, match=_APPENDED_PARTIAL):
        _static_code(
            _stored_maximum_then_stored_carry_then_kept_sums,
            (x, *outs, *(torch.empty(3) for _ in range(4))),
            block_sizes=[1, 1024, 1024, 1024],
            num_threads=[0, 128, 128, 128],
            cute_vector_widths=[1, 2, 8, 8],
            cute_lane_layouts=["blocked", "strided", "strided", "strided"],
        )


def test_a_loop_of_its_own_inside_rows_that_are_vector_lanes_compiles(
    cpu_target: None,
) -> None:
    """With a vector width on the row tile the rows of a thread are vector
    lanes that hold the column sweep, each row an output element of its
    own (``unfoldable_vec_lanes``): that loop keeps the sweep's reduce by
    design and is no loop over the reduce's lanes.  The sweep's store has
    its place by the loop of its own, which stands in for a refusal, and
    the kernel compiles, with no reduce in the columns' vector lane loop."""
    x = torch.empty(8, 1024, dtype=torch.bfloat16)
    code = _static_code(
        _stored_carry,
        (x, x.clone(), torch.empty(8)),
        block_sizes=[4, 1024],
        num_threads=[2, 128],
        cute_vector_widths=[2, 8],
        cute_lane_layouts=["blocked", "strided"],
    )
    assert _reduces_in_a_vector_lane_loop(code, "vec_lane_0") >= 1
    assert _reduces_in_a_vector_lane_loop(code, "vec_lane_1") == 0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _kept_sums_launch_then_stored_maximum_launch(
    x: torch.Tensor,
    y: torch.Tensor,
    o2: torch.Tensor,
    o3: torch.Tensor,
    r4: torch.Tensor,
    r5: torch.Tensor,
) -> torch.Tensor:
    """The sweeps of ``_kept_sums`` and of ``_stored_maximum`` as two
    launches."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        a4 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v1 = x[tile_r, tile_c].to(torch.float32)
            s2 = torch.sum(y[tile_r, tile_c].to(torch.float32), dim=-1)
            o2[tile_r, tile_c] = v1.to(o2.dtype)
            s3 = torch.sum(v1, dim=-1)
            a4 = a4 * 0.5 + s3 + s2
        r4[tile_r] = a4
    hl.barrier()
    for tile_q in hl.tile(rows):
        b4 = r4[tile_q]
        a5 = hl.zeros([tile_q], dtype=torch.float32)
        for tile_d in hl.tile(cols):
            w1 = x[tile_q, tile_d].to(torch.float32)
            t1 = torch.amax(w1 - b4[:, None], dim=-1)
            a5 = torch.maximum(a5, t1)
            o3[tile_q, tile_d] = (w1 * b4[:, None]).to(o3.dtype)
        r5[tile_q] = a5
    return o3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _kept_sums_launch_then_stored_carry_launch(
    x: torch.Tensor,
    y: torch.Tensor,
    o2: torch.Tensor,
    o3: torch.Tensor,
    r4: torch.Tensor,
    r5: torch.Tensor,
) -> torch.Tensor:
    """The sweeps of ``_kept_sums`` and of ``_stored_carry`` as two
    launches."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        a4 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v1 = x[tile_r, tile_c].to(torch.float32)
            s2 = torch.sum(y[tile_r, tile_c].to(torch.float32), dim=-1)
            o2[tile_r, tile_c] = v1.to(o2.dtype)
            s3 = torch.sum(v1, dim=-1)
            a4 = a4 * 0.5 + s3 + s2
        r4[tile_r] = a4
    hl.barrier()
    for tile_q in hl.tile(rows):
        a5 = hl.zeros([tile_q], dtype=torch.float32)
        for tile_d in hl.tile(cols):
            w1 = x[tile_q, tile_d].to(torch.float32)
            t1 = torch.amax(w1, dim=-1)
            o3[tile_q, tile_d] = (w1 - a5[:, None]).to(o3.dtype)
            a5 = torch.maximum(a5, t1)
        r5[tile_q] = a5
    return o3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_carry_launch_then_kept_sums_launch(
    x: torch.Tensor,
    y: torch.Tensor,
    o2: torch.Tensor,
    o3: torch.Tensor,
    r4: torch.Tensor,
    r5: torch.Tensor,
) -> torch.Tensor:
    """The two launches above in the other order."""
    rows, cols = x.shape
    for tile_q in hl.tile(rows):
        a5 = hl.zeros([tile_q], dtype=torch.float32)
        for tile_d in hl.tile(cols):
            w1 = x[tile_q, tile_d].to(torch.float32)
            t1 = torch.amax(w1, dim=-1)
            o3[tile_q, tile_d] = (w1 - a5[:, None]).to(o3.dtype)
            a5 = torch.maximum(a5, t1)
        r5[tile_q] = a5
    hl.barrier()
    for tile_r in hl.tile(rows):
        a4 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v1 = x[tile_r, tile_c].to(torch.float32)
            s2 = torch.sum(y[tile_r, tile_c].to(torch.float32), dim=-1)
            o2[tile_r, tile_c] = v1.to(o2.dtype)
            s3 = torch.sum(v1, dim=-1)
            a4 = a4 * 0.5 + s3 + s2
        r4[tile_r] = a4
    return o3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _hoisted_sum_launch_then_stored_maximum_launch(
    x: torch.Tensor, o3: torch.Tensor, r4: torch.Tensor, r5: torch.Tensor
) -> torch.Tensor:
    """The twin: the first launch's vector lane loop hoists its one sum (no
    statement of the lane keeps it), the second is ``_stored_maximum``."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        a4 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v1 = x[tile_r, tile_c].to(torch.float32)
            a4 = a4 + torch.sum(v1, dim=-1)
        r4[tile_r] = a4
    hl.barrier()
    for tile_q in hl.tile(rows):
        b4 = r4[tile_q]
        a5 = hl.zeros([tile_q], dtype=torch.float32)
        for tile_d in hl.tile(cols):
            w1 = x[tile_q, tile_d].to(torch.float32)
            t1 = torch.amax(w1 - b4[:, None], dim=-1)
            a5 = torch.maximum(a5, t1)
            o3[tile_q, tile_d] = (w1 * b4[:, None]).to(o3.dtype)
        r5[tile_q] = a5
    return o3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_maximum_launch_then_two_sweeps_launch(
    x: torch.Tensor,
    y: torch.Tensor,
    o1: torch.Tensor,
    o2: torch.Tensor,
    o3: torch.Tensor,
    r4: torch.Tensor,
    r5: torch.Tensor,
) -> torch.Tensor:
    """The sweep of ``_stored_maximum`` as one launch and both sweeps of
    ``_kept_sums_then_stored_carry`` as the next."""
    rows, cols = x.shape
    for tile_q in hl.tile(rows):
        b4 = r4[tile_q]
        b5 = hl.zeros([tile_q], dtype=torch.float32)
        for tile_b in hl.tile(cols):
            u1 = x[tile_q, tile_b].to(torch.float32)
            q1 = torch.amax(u1 - b4[:, None], dim=-1)
            b5 = torch.maximum(b5, q1)
            o1[tile_q, tile_b] = (u1 * b4[:, None]).to(o1.dtype)
        r5[tile_q] = b5
    hl.barrier()
    for tile_r in hl.tile(rows):
        a4 = hl.zeros([tile_r], dtype=torch.float32)
        a5 = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v1 = x[tile_r, tile_c].to(torch.float32)
            s2 = torch.sum(y[tile_r, tile_c].to(torch.float32), dim=-1)
            o2[tile_r, tile_c] = v1.to(o2.dtype)
            s3 = torch.sum(v1, dim=-1)
            a4 = a4 * 0.5 + s3 + s2
        for tile_d in hl.tile(cols):
            w1 = x[tile_r, tile_d].to(torch.float32)
            t1 = torch.amax(w1, dim=-1)
            o3[tile_r, tile_d] = (w1 - a5[:, None]).to(o3.dtype)
            a5 = torch.maximum(a5, t1)
        r4[tile_r] = a4
        r5[tile_r] = a5
    return o3


def _two_launches(
    kernel: helion.Kernel, args: tuple[torch.Tensor, ...], *vector: int
) -> str:
    return _static_code(
        kernel,
        args,
        pid_type="flat",
        block_sizes=[1, 1024, 1, 1024],
        num_threads=[0, 128, 0, 128],
        cute_vector_widths=[1, vector[0], 1, vector[1]],
        cute_lane_layouts=["blocked", "strided", "blocked", "strided"],
    )


@pytest.mark.parametrize(
    ("kernel", "vector", "refusal"),
    [
        (
            _kept_sums_launch_then_stored_maximum_launch,
            (8, 2),
            "cross-lane reduction fold",
        ),
        (_kept_sums_launch_then_stored_carry_launch, (8, 8), _APPENDED_PARTIAL),
        (_stored_carry_launch_then_kept_sums_launch, (8, 8), _APPENDED_PARTIAL),
    ],
)
def test_a_kernel_of_two_launches_that_only_a_loop_of_its_own_compiles_keeps_no_reduce_in_a_vector_lane_loop(
    cpu_target: None, kernel: helion.Kernel, vector: tuple[int, int], refusal: str
) -> None:
    """One launch's store has its place by the loop of its own, and
    without that form the kernel is refused.  The other launch's vector
    lane loop keeps its reduces (``_kept_sums``), and a carry takes a V
    lane's partial from it.  The two sweeps over one row tile are refused
    (the tests above); so are they as two launches, which are two device
    functions of the one kernel, in either order."""
    x = torch.empty(3, 1024, dtype=torch.bfloat16)
    rows = (torch.empty(3), torch.empty(3))
    with pytest.raises(exc.BackendUnsupported, match=refusal):
        _two_launches(kernel, (x, x.clone(), x.clone(), x.clone(), *rows), *vector)


def test_a_kernel_of_two_launches_whose_other_launch_folds_its_reduce_takes_the_loop_of_its_own(
    cpu_target: None,
) -> None:
    """The twin: the first launch keeps no reduce in a vector lane loop, so
    the second launch's loop of its own makes the kernel compile."""
    x = torch.empty(3, 1024, dtype=torch.bfloat16)
    rows = (torch.empty(3), torch.empty(3))
    code = _two_launches(
        _hoisted_sum_launch_then_stored_maximum_launch, (x, x.clone(), *rows), 8, 2
    )
    stages = stage_sources(code)
    assert [_reduces_in_a_vector_lane_loop(stage) for stage in stages] == [0, 0]
    assert all("_cute_grouped_reduce" in stage for stage in stages)


def test_a_kernel_of_two_launches_is_refused_with_its_first_launchs_refusal(
    cpu_target: None,
) -> None:
    """Both launches compile only by a loop of their own, and the second
    one's first sweep keeps its reduces in its vector lane loop.  Without
    the form the kernel is refused at its first launch, for the lane fold;
    that refusal is raised, not the append's of the launch that the check
    fires in."""
    x = torch.empty(3, 1024, dtype=torch.bfloat16)
    outs = (x.clone(), x.clone(), x.clone(), x.clone())
    with pytest.raises(exc.BackendUnsupported, match="cross-lane reduction fold"):
        _static_code(
            _stored_maximum_launch_then_two_sweeps_launch,
            (x, *outs, torch.empty(3), torch.empty(3)),
            pid_type="flat",
            block_sizes=[1, 1024, 1, 1024, 1024],
            num_threads=[0, 128, 0, 128, 128],
            cute_vector_widths=[1, 2, 1, 8, 8],
            cute_lane_layouts=["blocked", "strided", "blocked", "strided", "strided"],
        )


def _two_sweeps_then_project(
    dense: torch.Tensor,
    source: torch.Tensor,
    other: torch.Tensor,
    kept: torch.Tensor,
    sums: torch.Tensor,
    offsets: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """The sweep of ``_stored_carry`` into ``dense``, the sweep of
    ``_kept_sums``, and a grouped worklist that reads ``dense``: with
    ``cross_loop_pipeline="companion"`` the sweeps are producer roots,
    kernels of their own joined into the worklist's launch."""
    out = torch.empty(
        (dense.size(0), weight.size(1)), dtype=dense.dtype, device=dense.device
    )
    groups, width, features = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for r in hl.tile(dense.size(0), block_size=1):
        a5 = hl.zeros([r], dtype=torch.float32)
        for d in hl.tile(dense.size(1)):
            w1 = source[r, d].to(torch.float32)
            t1 = torch.amax(w1, dim=-1)
            dense[r, d] = (w1 - a5[:, None]).to(dense.dtype)
            a5 = torch.maximum(a5, t1)
    for q in hl.tile(other.size(0), block_size=1):
        a4 = hl.zeros([q], dtype=torch.float32)
        for e in hl.tile(other.size(1)):
            v1 = other[q, e].to(torch.float32)
            s2 = torch.sum(v1 * 2, dim=-1)
            kept[q, e] = v1.to(kept.dtype)
            s3 = torch.sum(v1, dim=-1)
            a4 = a4 * 0.5 + s3 + s2
        sums[q] = a4
    for group, tm, tn in hl.tile(
        [groups, dense.size(0), width], block_size=[1, bm, bn]
    ):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        rows = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(features, block_size=bk):
            x = hl.load(dense, [rows, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [rows, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def test_roots_of_the_companion_pipeline_are_device_functions_of_one_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root of the companion pipeline is bound as a kernel of its own and
    rendered in its own environment.  The first producer compiles only by
    the loop of its own (``_stored_carry``).  Where the second producer's
    vector lane loop keeps its reduces the kernel is refused with the
    message it had; at scalar lanes that producer keeps none and the kernel
    compiles.  The consumer is asked like the producers: no worklist keeps
    a reduce in a loop over its lanes, so the check is made to say that it
    does."""
    pytest.importorskip("cutlass")
    dtype = torch.bfloat16
    plane = torch.empty((640, 256), dtype=dtype)
    args = (
        plane,
        plane.clone(),
        plane.clone(),
        plane.clone(),
        torch.empty(640),
        torch.zeros(5, dtype=torch.int64),
        torch.empty((4, 512, 256), dtype=dtype),
    )
    kernel = helion.kernel(
        _two_sweeps_then_project,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=torch.int32,
    )

    sweep = {"block_sizes": [256], "num_threads": [32]}
    strided = {"cute_lane_layouts": ["blocked", "strided"]}

    def code(vector: int) -> str:
        config = {
            "cross_loop_pipeline": "companion",
            companion_config.WARPS_KEY: 4,
            companion_config.CHUNK_KEY: 4,
            companion_config.ROWS_KEY: 1,
            companion_config.CONFIGS_KEY: [
                sweep | strided | {"cute_vector_widths": [1, 8]},
                sweep | strided | {"cute_vector_widths": [1, vector]},
                {
                    "block_sizes": [256, 128, 64],
                    "pid_type": "persistent_interleaved",
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_ab_stages": 2,
                    "tcgen05_acc_stages": 2,
                    "tcgen05_c_stages": 2,
                    "tcgen05_num_epi_warps": 4,
                    "tcgen05_grouped_mode": "worklist_nm",
                    "tcgen05_grouped_worklist_orientation": "mn",
                    "tcgen05_grouped_worklist_mma_n": 256,
                    "tcgen05_grouped_worklist_source_m_tile": 128,
                    "tcgen05_grouped_full_allocation_a": True,
                    "tcgen05_grouped_d_shift": True,
                },
            ],
        }
        return bound.to_code(helion.Config.from_dict(config))

    with (
        mock_cuda_unavailable(),
        cpu_render_target(
            mma_support=default_cute_mma_support(),
            fake_device_sm_count=152,
            matmul_num_sm=152,
            smem_budget_bytes=232448,
            reduction_smem_budget_bytes=232448,
        ),
    ):
        bound = kernel._bind_isolated(args)
        with pytest.raises(exc.BackendUnsupported, match=_APPENDED_PARTIAL):
            code(8)
        assert "warp_reduction_max" in code(1)
        # The device functions are the render's and not the binding's:
        # another thread that renders the second producer with its reduces
        # kept, between this kernel's renders of its roots, changes nothing.
        roots = companion_config.companion_state_of(bound.config_spec).roots
        consumer_code = roots.consumer.to_code
        kept: list[str] = []

        def another_render() -> None:
            lanes = {"cute_vector_widths": [1, 8]}
            other = helion.Config.from_dict(sweep | strided | lanes)
            kept.append(roots.producers[1].to_code(other))

        def behind_another_render(config: helion.Config) -> str:
            # (a thread that is started with a copy of this one's context)
            context = contextvars.copy_context()
            thread = threading.Thread(target=context.run, args=(another_render,))
            thread.start()
            thread.join()
            return consumer_code(config)

        with monkeypatch.context() as patch:
            patch.setattr(roots.consumer, "to_code", behind_another_render)
            assert "warp_reduction_max" in code(1)
        assert [
            _reduces_in_a_vector_lane_loop(source, helper="warp_reduction_sum")
            for source in kept
        ] == [2]
        check = hoist_warp_reduce.refuse_reductions_left_in_their_lanes

        def worklist_keeps_a_reduce(
            body: list[ast.stmt], *facts: object, **earlier: object
        ) -> bool:
            statements = ast.unparse(ast.Module(body=body, type_ignores=[]))
            return (
                check(body, *facts, **earlier)  # type: ignore[arg-type]
                or "warp_reduction" not in statements
            )

        monkeypatch.setattr(
            hoist_warp_reduce,
            "refuse_reductions_left_in_their_lanes",
            worklist_keeps_a_reduce,
        )
        with pytest.raises(exc.BackendUnsupported, match=_APPENDED_PARTIAL):
            code(1)


def test_the_refusal_a_loop_of_its_own_lifts_is_the_kernels() -> None:
    """Over the device functions of a kernel, in its order: the first
    refusal that a loop of its own stands in for is raised where any of
    them keeps a reduce in a loop over its lanes, whichever comes first."""
    own, kept = (("the form stood in for this",), False), ((), True)
    for functions in ([own, kept], [kept, own], [own, (("a later one",), True)]):
        with pytest.raises(exc.BackendUnsupported, match="the form stood in for"):
            refuse_reductions_left_in_a_kernel(functions)
    refuse_reductions_left_in_a_kernel([own, own])
    refuse_reductions_left_in_a_kernel([kept, kept])
    refuse_reductions_left_in_a_kernel([])


def test_the_device_functions_so_far_are_those_of_every_collector_in_progress() -> None:
    """A kernel may be rendered while another collector is open in its
    thread (a test's own, a kernel whose generator renders this one inside
    its own render): the device functions it has rendered so far are then
    in the lists of the collectors behind the outermost one, and its check
    reads them all, in the kernel's order."""
    own, kept = (("the form stood in for this",), False), ((), True)
    with collect_lane_reduces() as outermost:
        with collect_lane_reduces() as kernel:
            kernel.append(own)
            with collect_lane_reduces() as launch:
                launch.append(kept)
                assert rendered_lane_reduces() == [own, kept]
                with pytest.raises(
                    exc.BackendUnsupported, match="the form stood in for"
                ):
                    refuse_reductions_left_in_a_kernel(rendered_lane_reduces())
        assert outermost == []
    assert rendered_lane_reduces() == []


def test_a_pass_that_is_abandoned_leaves_no_device_function_in_the_kernel(
    cpu_target: None,
) -> None:
    """The device functions of a kernel are those of the passes that made
    its module: a ``generate_ast`` call hands its own to the call around it
    when it returns, and leaves none where it raises or where the pass is
    generated again.  They are the render's: another thread has none."""
    x = torch.empty(3, 1024, dtype=torch.bfloat16)
    bound = cpu_bind(_stored_carry, (x, x.clone(), torch.empty(3)))
    function = (("the form stood in for this",), True)
    assert lane_reduce_lists() == ()
    with bound.env, collect_lane_reduces() as kernel:
        with REGENERATION.scope():
            lane_reduce_lists()[-1].append(function)
            signal = LaneUnrollNotApplied("no loop took the unroll")
            config = bound.config_spec.default_config()
            assert REGENERATION.repair(signal, config, caller_graphs=False) is not None
            assert lane_reduce_lists() == ([], [])
        assert kernel == []
        with pytest.raises(exc.BackendUnsupported), REGENERATION.scope():
            lane_reduce_lists()[-1].append(function)
            raise exc.BackendUnsupported("cute", "a stage is refused")
        assert kernel == []
        with REGENERATION.scope():
            lane_reduce_lists()[-1].append(function)
        assert kernel == [function]
        # (also one that is started with a copy of this thread's context)
        elsewhere: list[object] = []
        other = threading.Thread(
            target=contextvars.copy_context().run,
            args=(lambda: elsewhere.append(lane_reduce_lists()),),
        )
        other.start()
        other.join()
        assert elsewhere == [()]
    assert lane_reduce_lists() == ()
    # A pass that is generated again empties the list of its own call and no
    # list of the calls around it: a launch whose render retries once (a
    # root, a bounded variant) stands behind launches that are rendered
    # already, and the kernel's check still reads those.  Without that, a
    # launch that keeps a reduce in a vector lane loop, ahead of one that
    # compiles only by a loop of its own and is generated twice, would be
    # forgotten and the kernel would compile.
    earlier, own = ((), True), (("the form stood in for this",), False)
    with bound.env, collect_lane_reduces() as kernel:
        kernel.append(earlier)  # the first launch, rendered and handed on
        with REGENERATION.scope():  # the second launch's ``generate_ast``
            lane_reduce_lists()[-1].append(own)
            signal = LaneUnrollNotApplied("no loop took the unroll")
            config = bound.config_spec.default_config()
            assert REGENERATION.repair(signal, config, caller_graphs=False) is not None
            assert lane_reduce_lists() == ([earlier], [])
            lane_reduce_lists()[-1].append(own)  # the pass generated again
        assert kernel == [earlier, own]
        with pytest.raises(exc.BackendUnsupported, match="the form stood in for"):
            refuse_reductions_left_in_a_kernel(rendered_lane_reduces())
    assert lane_reduce_lists() == ()


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _seeded_carry(
    x: torch.Tensor, floor: torch.Tensor, out: torch.Tensor, top: torch.Tensor
) -> torch.Tensor:
    """The row centred on its tile's maximum, and the maximum carried from
    a row operand."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        best = floor[tile_r]
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            m = torch.amax(v, dim=-1)
            best = torch.maximum(best, m)
            out[tile_r, tile_c] = (v - m[:, None]).to(out.dtype)
        top[tile_r] = best
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _constant_carry(
    x: torch.Tensor, floor: torch.Tensor, out: torch.Tensor, top: torch.Tensor
) -> torch.Tensor:
    """The twin: the carry starts at a constant and meets the row operand
    behind the loop."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        best = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            m = torch.amax(v, dim=-1)
            best = torch.maximum(best, m)
            out[tile_r, tile_c] = (v - m[:, None]).to(out.dtype)
        top[tile_r] = torch.maximum(best, floor[tile_r])
    return out


@pytest.mark.parametrize(
    ("kernel", "hint", "dtype"),
    [
        (_seeded_carry, "", torch.bfloat16),
        (_seeded_carry, "first", torch.bfloat16),
        (_seeded_carry, "last", torch.float32),
        (_seeded_carry, "streaming", torch.float32),
        (_constant_carry, "first", torch.float32),
        (_constant_carry, "streaming", torch.bfloat16),
    ],
)
def test_a_carry_seeded_by_a_hinted_scalar_load_takes_the_loop_of_its_own(
    cpu_target: None, kernel: helion.Kernel, hint: str, dtype: torch.dtype
) -> None:
    """A scalar load with a cache hint is written with the packet load's
    path (``cute.arch.load(PTR, cutlass.Float32, level1_eviction_priority=
    ...)``, ``cop='cs'`` for a streaming load) and binds a value, no
    register: the carry it seeds, which the final rename folds with its
    other spellings, takes no register name from the kernel, and the packet
    store's list stays a known list.  Without a hint, and in the twin
    whose carry starts at a constant, no such load seeds a carry."""
    x = torch.empty(3, 1024, dtype=dtype)
    args = (x, torch.empty(3), torch.empty_like(x), torch.empty(3))
    sites = cpu_bind(kernel, args).config_spec.default_config()
    code = _static_code(
        kernel,
        args,
        block_sizes=[1, 1024],
        num_threads=[0, 128],
        cute_vector_widths=[1, 8],
        cute_lane_layouts=["blocked", "strided"],
        load_eviction_policies=[hint] * len(sites.config["load_eviction_policies"]),
    )
    assert "_cute_grouped_reduce" in code
    assert _reduces_in_a_vector_lane_loop(code) == 0


_REDUCE = (
    "_cute_grouped_reduce_shared_two_stage({input}, 'max', "
    "cutlass.Float32(float('-inf')), strided_lane, strided_lane % 64, 0, pre=1, "
    "group_span=64, group_count=1)"
)
_FINAL = """
a = cutlass.Float32(float('-inf'))
for tile_offset_1 in cutlass.range_constexpr(1):
    {loop}
        lane_base_1 = (cutlass.Int32(lane_1) * 64 + cutlass.Int32(cute.arch.thread_idx()[0])) * 4
        strided_lane = cutlass.Int32(cute.arch.thread_idx()[0])
        acc = cutlass.Float32(float('-inf'))
        for vec_lane_1 in cutlass.range_constexpr(4):
            v = (x.iterator + lane_base_1 + vec_lane_1).load()
            acc = cute.arch.fmax(acc, v, nan=True)
        {reduce_in}
        {store}
    {reduce_behind}
"""  # noqa: B950
_CACHED = (
    "for _helion_cache_lane in cutlass.range_constexpr({trips}):\n"
    "        lane_1 = cutlass.Int32(_helion_cache_lane)"
)
_OWN = "for lane_1 in cutlass.range_constexpr({trips}):\n        pass"
_IN = f"r = {_REDUCE.format(input='acc')}\n        a = cute.math.max(a, r)"
_BEHIND = _IN.replace("\n        ", "\n    ")
_NESTED = "for part in cutlass.range_constexpr(2):\n            " + _IN.replace(
    "\n        ", "\n            "
)
_STORE = "(out.iterator + lane_base_1).store(a)"


def _final(
    loop: str,
    *,
    trips: int | str = 4,
    reduce_in: str = _IN,
    store: str = "pass",
    reduce_behind: str = "pass",
) -> list[ast.stmt]:
    return ast.parse(
        _FINAL.format(
            loop=loop.format(trips=trips),
            reduce_in=reduce_in,
            store=store,
            reduce_behind=reduce_behind,
        )
    ).body


_SITES = {"lane_1": {"_"}}
_VECTOR = """
acc = cutlass.Float32(0)
for vec_lane_1 in cutlass.range_constexpr({trips}):
    v = (x.iterator + base + vec_lane_1).load()
    s = cutlass.Float32(cute.arch.warp_reduction_sum(v, threads_in_group=32))
    acc = acc * 0.5 + s
    (out.iterator + base + vec_lane_1).store(v)
"""


def test_a_reduce_left_in_a_vector_lane_loop_is_refused_beside_a_lifted_refusal() -> (
    None
):
    """A vector lane loop that the hoist left in place runs its reduce once
    per V lane.  What a carry makes of that partial is taken for granted
    (the kernel is as it was), but not in a kernel that compiles only by a
    loop of its own: there the refusal that loop stands in for is raised
    again (the first recorded one, which is where the kernel was refused
    without the form).  The twins: a loop of one trip, and a loop whose
    lanes are output elements of their own."""
    lifted = ["the form stood in for this", "a later loop's refusal"]
    kept = ast.parse(_VECTOR.format(trips=4)).body
    refuse_reductions_left_in_their_lanes(kept, {})
    refuse_reductions_left_in_their_lanes(kept, _SITES)
    with pytest.raises(exc.BackendUnsupported, match="the form stood in for"):
        refuse_reductions_left_in_their_lanes(kept, {}, lifted)
    refuse_reductions_left_in_their_lanes(kept, {}, lifted, {"vec_lane_1"})
    one_trip = ast.parse(_VECTOR.format(trips=1)).body
    refuse_reductions_left_in_their_lanes(one_trip, {}, lifted)
    # The kernel's device functions ahead of this one: theirs is the first
    # refusal, and they make no refusal of a function that lifted none.
    earlier = [((), True), (("an earlier launch's refusal",), False)]
    with pytest.raises(exc.BackendUnsupported, match="an earlier launch's refusal"):
        refuse_reductions_left_in_their_lanes(kept, {}, lifted, earlier=earlier)
    assert refuse_reductions_left_in_their_lanes(kept, {}, earlier=earlier)
    assert not refuse_reductions_left_in_their_lanes(
        one_trip, {}, lifted, earlier=earlier
    )


@pytest.mark.parametrize("loop", [_CACHED, _OWN])
def test_a_reduce_left_in_its_lane_loop_is_refused_beside_a_lifted_refusal(
    loop: str,
) -> None:
    """A loop of several trips that walks a recorded lane (as its target, or
    by an assignment of its own, as the bounded cache writes it) and still
    holds a cross-thread reduce: one lane's partial.  Where a loop of its
    own stands in for a refusal anywhere in the kernel, the kernel is
    refused with that refusal's message, with a store in the lane's loop
    and without, with the reduce in a loop of the lane's statements, and
    in a lane's loop whose trips are no literal (only a loop of one trip is
    no loop over several lanes).  A kernel without such a loop is as it
    was: the bounded variant that keeps the reduce is taken back behind
    this check (``test_cute_lane_taken_for_block.py``)."""
    lifted = ["the form stood in for this"]
    forms = ({}, {"store": _STORE}, {"reduce_in": _NESTED}, {"trips": "n"})
    for kept in (_final(loop, **form) for form in forms):
        refuse_reductions_left_in_their_lanes(kept, _SITES)
        with pytest.raises(exc.BackendUnsupported, match="the form stood in for"):
            refuse_reductions_left_in_their_lanes(kept, _SITES, lifted)
    # (a lane is bound by the place of its name: a generated target may
    # carry no Store context)
    stored = _final(loop, store=_STORE)
    for node in ast.walk(ast.Module(body=stored, type_ignores=[])):
        for target in binding_targets(node):
            if isinstance(target, ast.Name) and target.id == "lane_1":
                target.ctx = ast.Load()
    with pytest.raises(exc.BackendUnsupported, match="the form stood in for"):
        refuse_reductions_left_in_their_lanes(stored, _SITES, lifted)


@pytest.mark.parametrize("loop", [_CACHED, _OWN])
def test_a_reduce_that_no_lane_loop_holds_is_the_blocks(loop: str) -> None:
    """The twins: the reduce behind the lane loop (the lanes folded), a loop
    of one trip, a lane that is not recorded, and no recorded lane at all."""
    lifted = ["the form stood in for this"]
    behind = _final(loop, reduce_in="pass", store=_STORE, reduce_behind=_BEHIND)
    refuse_reductions_left_in_their_lanes(behind, _SITES, lifted)
    one_trip = _final(loop, trips=1, store=_STORE)
    refuse_reductions_left_in_their_lanes(one_trip, _SITES, lifted)
    stored = _final(loop, store=_STORE)
    refuse_reductions_left_in_their_lanes(stored, {"lane_2": {"_"}}, lifted)
    refuse_reductions_left_in_their_lanes(stored, {}, lifted)


_LANE_ROW = """
a = cutlass.Float32(float('-inf'))
for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(1024), cutlass.Int32(1024)):
    for lane_1 in range({lanes}):
        lane_base_1 = tile_offset_1 + (cutlass.Int32(lane_1) * 64 + cutlass.Int32(cute.arch.thread_idx()[0])) * 4
        _v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
        for vec_lane_1 in cutlass.range_constexpr(4):
            a_copy = a
            v = cutlass.Float32(_v0[vec_lane_1])
            strided_lane = cutlass.Int32(cute.arch.thread_idx()[0])
            r = cutlass.Float32({reduce})
            (out.iterator + lane_base_1 + vec_lane_1).store({stored})
            a_next = cute.math.max(cutlass.Float32(a_copy), cutlass.Float32(r), propagate_nan=True)
(res.iterator + cutlass.Int32(0)).store(cutlass.Float32(a))
"""  # noqa: B950


def _lifted(
    stored: str,
    lanes: int = 4,
    recorded: bool = True,
    site: str = "v",
    under: str | None = None,
) -> list[str]:
    """What the hoist reports of ``_LANE_ROW``'s loop of its own; ``site``
    is the value that the reduce recorded for ``lane_1`` reduces, and
    ``under`` a header of the lane body that the vector lane loop is put
    under."""
    text = _LANE_ROW
    if under is not None:
        head, vloop = text.split("        for vec_lane_1")
        vloop, tail = ("        for vec_lane_1" + vloop).split("\n(res.")
        text = f"{head}        {under}:\n{textwrap.indent(vloop, '    ')}\n(res.{tail}"
    body = ast.parse(
        text.format(lanes=lanes, reduce=_REDUCE.format(input="v"), stored=stored)
    ).body
    tensors = ("x", "out", "res")
    renames = {"a_next": "a", "a": "a"}
    memory = MemoryFacts.of(
        body,
        frozenset(tensors),
        [frozenset(pair) for pair in itertools.combinations(tensors, 2)],
        frozenset({"out", "res"}),
        renames,
    )
    lifted: list[str] = []
    result = hoist_warp_reduce_from_vloop(
        body,
        rename_groups=renames,
        reduce_input_dtypes={"v": "cutlass.Float32"},
        own_block_sites=(
            {"lane_1": {fold_site_identity(_REDUCE.format(input=site))}}
            if recorded
            else {}
        ),
        memory=memory,
        lifted=lifted,
    )
    code = ast.unparse(ast.Module(body=result, type_ignores=[]))
    assert code.count("for vec_lane_1") == 2, code
    return lifted


_NOT_FOLDED = (
    "cross-lane reduction fold: reduction in lane_1 is not a plain "
    "assignment of the lane body"
)


def test_a_loop_of_its_own_keeps_the_refusal_it_stands_in_for() -> None:
    """Where the hoist forms a loop of its own it reports what the kernel
    was refused for without that form: its own refusal where a statement
    reads a lane's partial, and the lane fold's where the loop holds a
    reduction recorded over the block of a lane loop around it (kept in the
    vector lane loop, that pass does not fold its lanes).  A loop that
    compiled as it was written, the reduction of another block (no lane
    recorded, or another reduce of that shape recorded for the lane) or of
    a lane loop of one trip beside a store that reads no partial, stands in
    for nothing."""
    assert _lifted("v - r") == [_PARTIAL_READ]
    assert _lifted("v") == [_NOT_FOLDED]
    assert _lifted("v", recorded=False) == []
    assert _lifted("v", site="another_value") == []
    assert _lifted("v", lanes=1) == []
    assert _lifted("v - r", recorded=False) == [_PARTIAL_READ]


_PLAIN_ROW = """
total = cutlass.Float32(0)
{ahead}
_v0 = cute.arch.load(x.iterator + base, ir.VectorType.get([4], cutlass.Float32.mlir_type))
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[vec_lane_1])
{body}
    (out.iterator + base + vec_lane_1).store(v)
(res.iterator + cutlass.Int32(0)).store(cutlass.Float32(total))
"""
_SUM = "cutlass.Float32(cute.arch.warp_reduction_sum({}, threads_in_group=32))"
_MAX = "cutlass.Float32(cute.arch.warp_reduction_max({}, threads_in_group=32))"
_KEPT = "reduction left in a vector lane loop: "


def _lifted_of_a_plain_row(*statements: str, ahead: str = "pass") -> list[str]:
    """What the hoist reports of ``_PLAIN_ROW``'s loop of its own."""
    text = _PLAIN_ROW.format(
        ahead=ahead, body="\n".join(f"    {line}" for line in statements)
    )
    body = ast.parse(text).body
    tensors = ("x", "out", "res")
    pairs = [frozenset(pair) for pair in itertools.combinations(tensors, 2)]
    memory = MemoryFacts.of(body, frozenset(tensors), pairs, frozenset({"out", "res"}))
    lifted: list[str] = []
    result = hoist_warp_reduce_from_vloop(
        body,
        reduce_input_dtypes={"v": "cutlass.Float32", "w": "cutlass.Float32"},
        memory=memory,
        lifted=lifted,
    )
    # (the loop of its own was formed: no reduce is left in a loop)
    for node in ast.walk(ast.Module(body=result, type_ignores=[])):
        assert not isinstance(node, ast.For) or "warp_reduction" not in ast.unparse(
            node
        )
    return lifted


def test_a_loop_of_its_own_keeps_each_refusal_of_the_hoist() -> None:
    """The refusal a loop of its own stands in for is whichever the hoist
    gives without the form.  A sum that reads the maximum's result beside a
    store that reads neither: the store keeps the reductions in the loop,
    and the hoist refuses it for the second reduce, a reason of its own
    walk.  A sum divided by a count that a statement ahead of the loop
    computes from the tile's end: a lane's partial weighed as the tile's,
    which the hoist tells by the extents in view ahead of the loop.  The
    twin without the division stands in for nothing."""
    two = (f"m = {_MAX.format('v')}", "w = cutlass.Float32(v - m)")
    assert _lifted_of_a_plain_row(*two, f"s = {_SUM.format('w')}") == [
        _KEPT + "a statement of the lane that feeds no reduction keeps the "
        "reductions in the loop, where one of them reads a lane's partial"
    ]
    count = "count = cutlass.Float32(tile_end_1 - tile_offset_1)"
    summed = f"s = {_SUM.format('v')}"
    assert _lifted_of_a_plain_row(summed, "mean = s / count", ahead=count) == [
        _KEPT + "one V lane's partial is combined with the tile's extent (count), "
        "as if it were the tile's"
    ]
    assert _lifted_of_a_plain_row(summed, ahead=count) == []


@pytest.mark.parametrize(
    "under", ["if tile_offset_1 < 512", "with cute.arch.elect_one()"]
)
def test_a_loop_of_its_own_under_a_branch_of_a_lane_loop_keeps_the_lane_folds_refusal(
    under: str,
) -> None:
    """The lane loops around a vector lane loop are those around the
    statement list it stands in, through an ``if`` and a ``with`` of the
    lane body as well: a loop of its own under one still holds a reduction
    recorded over the block of the lane loop around it."""
    assert _lifted("v", under=under) == [_NOT_FOLDED]


_TWO_ROWS = f"""
total = cutlass.Float32(0)
count = cutlass.Float32(tile_end_1 - tile_offset_1)
_v0 = cute.arch.load(x.iterator + base, ir.VectorType.get([4], cutlass.Float32.mlir_type))
for vec_lane_1 in cutlass.range_constexpr(4):
    v = cutlass.Float32(_v0[vec_lane_1])
    s = {_SUM.format("v")}
    mean = s / count
    (out.iterator + base + vec_lane_1).store(v)
_v1 = cute.arch.load(x.iterator + base2, ir.VectorType.get([4], cutlass.Float32.mlir_type))
for vec_lane_2 in cutlass.range_constexpr(4):
    u = cutlass.Float32(_v1[vec_lane_2])
    m = {_MAX.format("u")}
    w = cutlass.Float32(u - m)
    t = {_SUM.format("w")}
    (out.iterator + base2 + vec_lane_2).store(u)
(res.iterator + cutlass.Int32(0)).store(cutlass.Float32(total))
"""  # noqa: B950


_TWO_LANE_ROWS = """
a = cutlass.Float32(float('-inf'))
b = cutlass.Float32(float('-inf'))
for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(1024), cutlass.Int32(1024)):
    for lane_1 in range(4):
        lane_base_1 = tile_offset_1 + (cutlass.Int32(lane_1) * 64 + cutlass.Int32(cute.arch.thread_idx()[0])) * 4
        _v0 = cute.arch.load(x.iterator + lane_base_1, ir.VectorType.get([4], cutlass.Float32.mlir_type))
        for vec_lane_1 in cutlass.range_constexpr(4):
            a_copy = a
            v = cutlass.Float32(_v0[vec_lane_1])
            strided_lane = cutlass.Int32(cute.arch.thread_idx()[0])
            r = cutlass.Float32({first})
            (out.iterator + lane_base_1 + vec_lane_1).store(v)
            a_next = cute.math.max(cutlass.Float32(a_copy), cutlass.Float32(r), propagate_nan=True)
    for lane_2 in range(4):
        lane_base_2 = tile_offset_1 + (cutlass.Int32(lane_2) * 64 + cutlass.Int32(cute.arch.thread_idx()[0])) * 4
        _v1 = cute.arch.load(y.iterator + lane_base_2, ir.VectorType.get([4], cutlass.Float32.mlir_type))
        for vec_lane_2 in cutlass.range_constexpr(4):
            b_copy = b
            u = cutlass.Float32(_v1[vec_lane_2])
            strided_lane_2 = cutlass.Int32(cute.arch.thread_idx()[0])
            q = cutlass.Float32({second})
            (out2.iterator + lane_base_2 + vec_lane_2).store(u)
            b_next = cute.math.max(cutlass.Float32(b_copy), cutlass.Float32(q), propagate_nan=True)
(res.iterator + cutlass.Int32(0)).store(cutlass.Float32(a))
(res.iterator + cutlass.Int32(1)).store(cutlass.Float32(b))
"""  # noqa: B950


def test_the_loops_of_their_own_record_their_refusals_in_the_kernels_order() -> None:
    """The refusal that is raised again is the first recorded one, which
    is where the kernel was refused without the form: two loops of their
    own that stand in for a refusal of the hoist record in the order in
    which its walk meets them (the lane fold's refusals stand behind the
    hoist's, as its pass does)."""
    body = ast.parse(_TWO_ROWS).body
    tensors = ("x", "out", "res")
    pairs = [frozenset(pair) for pair in itertools.combinations(tensors, 2)]
    lifted: list[str] = []
    hoist_warp_reduce_from_vloop(
        body,
        reduce_input_dtypes=dict.fromkeys("vuw", "cutlass.Float32"),
        memory=MemoryFacts.of(
            body, frozenset(tensors), pairs, frozenset({"out", "res"})
        ),
        lifted=lifted,
    )
    first, second = lifted
    left = "reduction left in a vector lane loop: "
    assert first.startswith(left + "one V lane's partial is combined with ")
    assert second.startswith(left + "a statement of the lane that feeds no ")
    # So do the lane fold's: two sweeps of one row at several packets a
    # thread, each with a loop of its own that stands in for the lane
    # fold's refusal of its lane loop.  The lane fold walks the body in
    # statement order, so without the form the kernel is refused for the
    # first sweep's lane.
    reduces = (_REDUCE, _REDUCE.replace("strided_lane", "strided_lane_2"))
    body = ast.parse(
        _TWO_LANE_ROWS.format(
            first=reduces[0].format(input="v"), second=reduces[1].format(input="u")
        )
    ).body
    tensors = ("x", "y", "out", "out2", "res")
    renames = {"a_next": "a", "a": "a", "b_next": "b", "b": "b"}
    lifted = []
    result = hoist_warp_reduce_from_vloop(
        body,
        rename_groups=renames,
        reduce_input_dtypes={"v": "cutlass.Float32", "u": "cutlass.Float32"},
        own_block_sites={
            "lane_1": {fold_site_identity(reduces[0].format(input="v"))},
            "lane_2": {fold_site_identity(reduces[1].format(input="u"))},
        },
        memory=MemoryFacts.of(
            body,
            frozenset(tensors),
            [frozenset(pair) for pair in itertools.combinations(tensors, 2)],
            frozenset({"out", "out2", "res"}),
            renames,
        ),
        lifted=lifted,
    )
    code = ast.unparse(ast.Module(body=result, type_ignores=[]))
    assert code.count("for vec_lane_1") == 2 and code.count("for vec_lane_2") == 2
    assert lifted == [_NOT_FOLDED, _NOT_FOLDED.replace("lane_1", "lane_2")]


_CARRY_ROW = """
total = cutlass.Float32(0)
_v0 = cute.arch.load(x.iterator + base, ir.VectorType.get([4], cutlass.Float32.mlir_type))
vals = []
for vec_lane_1 in cutlass.range_constexpr(4):
    total_copy = total
    v = cutlass.Float32(_v0[vec_lane_1])
    m = cutlass.Float32(cute.arch.warp_reduction_max(v, threads_in_group=32))
    vals.append(cutlass.Float32(v - total_copy).bitcast(cutlass.Uint32))
    total_next = cute.math.max(cutlass.Float32(total_copy), cutlass.Float32(m), propagate_nan=True)
_cute_store_u32_vec(out.iterator + base, vals)
(res.iterator + cutlass.Int32(0)).store(cutlass.Float32(total))
"""  # noqa: B950


def test_a_loop_of_its_own_keeps_the_hoists_refusal_of_an_appended_partial() -> None:
    """A packet's entry computed from the carry of the lanes before, behind
    the maximum that the carry takes: no statement of the loop reads the
    maximum's result but the carry, so the hoist without the form refuses
    the loop for the append alone, the last part of its verdict of a loop
    left in place.  The loop of its own stands in for that refusal."""
    tensors = ("x", "out", "res")
    renames = {"total_next": "total", "total": "total"}

    def hoisted(memory: MemoryFacts) -> tuple[str, list[str]]:
        body = ast.parse(_CARRY_ROW).body
        lifted: list[str] = []
        result = hoist_warp_reduce_from_vloop(
            body,
            rename_groups=renames,
            reduce_input_dtypes={"v": "cutlass.Float32"},
            memory=memory,
            lifted=lifted,
        )
        return ast.unparse(ast.Module(body=result, type_ignores=[])), lifted

    with pytest.raises(exc.BackendUnsupported, match=_APPENDED_PARTIAL):
        hoisted(MemoryFacts())
    code, lifted = hoisted(
        MemoryFacts.of(
            ast.parse(_CARRY_ROW).body,
            frozenset(tensors),
            [frozenset(pair) for pair in itertools.combinations(tensors, 2)],
            frozenset({"out", "res"}),
            renames,
        )
    )
    assert code.count("for vec_lane_1") == 2, code
    assert len(lifted) == 1 and lifted[0].startswith(_APPENDED_PARTIAL), lifted
