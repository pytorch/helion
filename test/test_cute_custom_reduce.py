"""``hl.reduce`` with a combine function of the user's own on CuTe.

A combine that is neither a built-in reduction nor an arg-reduction (the
Welford combine of a running mean, second moment and weight, say) has no
identity and no warp primitive.  Its reduction dim rolls: every thread folds
the elements its lanes walk into accumulators of its own, starting from its
first element, and the threads of the reduction's group join theirs through
warp shuffles, the lower lane as the combine's left operand.  A row of at
most a warp's threads may stay persistent, one element per thread, and only
joins.  Elements past the reduced extent are not folded, which is the
reference's result.  A tile's dim (an explicit ``hl.tile`` loop's) holds one
element a trip: the tile's block size is pinned to one, the element is its
chunk's reduction, and the statements around the call fold the trips in
order; a loop that does nothing but fold its tiles' reductions into carried
values with the same combine is one reduction over the loop instead
(``test_cute_carried_fold.py``).  The kernels render on CPU; the ``cuda``
tests run them against float64 statistics and against the reference's left
fold.
"""

from __future__ import annotations

import ast
import functools
import itertools
import logging

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import roll_loops
from helion.autotuner.config_fragment import PowerOfTwoFragment
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _welford_combine(left, right):
    """``torch._inductor.runtime.triton_helpers.welford_combine``."""
    mean_1, m2_1, weight_1 = left
    mean_2, m2_2, weight_2 = right
    delta = mean_2 - mean_1
    new_weight = weight_1 + weight_2
    w2_over_w = torch.where(new_weight == 0.0, 0.0, weight_2 / new_weight)
    return (
        mean_1 + delta * w2_over_w,
        m2_1 + m2_2 + delta * delta * weight_1 * w2_over_w,
        new_weight,
    )


def _scaled_max(left, right):
    """Not associative: the reference's left fold gives
    ``max(x[0], 2 * x[1:])``."""
    return torch.maximum(left, right * 2)


def _plus_one(left, right):
    """Associative and commutative, with the identity -1."""
    return left + right + 1.0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _welford_stats(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    blocks, _, channels = x.shape
    mean = torch.empty([blocks, channels], dtype=torch.float32, device=x.device)
    m2 = torch.empty([blocks, channels], dtype=torch.float32, device=x.device)
    weight = torch.empty([blocks, channels], dtype=torch.float32, device=x.device)
    for tile_b, tile_c in hl.tile([blocks, channels]):
        values = x[tile_b, :, tile_c].to(torch.float32)
        mean[tile_b, tile_c], m2[tile_b, tile_c], weight[tile_b, tile_c] = hl.reduce(
            _welford_combine,
            (values, torch.zeros_like(values), torch.ones_like(values)),
            dim=1,
        )
    return mean, m2, weight


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_scaled_max(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        out[row] = hl.reduce(_scaled_max, x[row, :].to(torch.float32), dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_plus_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        # ``other`` is not the combine's identity: a padded lane that folded
        # it would add 3 to its row.
        out[row] = hl.reduce(_plus_one, x[row, :].to(torch.float32), dim=1, other=2.0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _chunked_welford(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        total = hl.zeros([row], dtype=torch.float32)
        for cols in hl.tile(x.size(1)):
            values = x[row, cols].to(torch.float32)
            mean, _, _ = hl.reduce(
                _welford_combine,
                (values, torch.zeros_like(values), torch.ones_like(values)),
                dim=1,
            )
            total = total + mean
        out[row] = total
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fixed_chunk_welford(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        total = hl.zeros([row], dtype=torch.float32)
        for cols in hl.tile(x.size(1), block_size=8):
            values = x[row, cols].to(torch.float32)
            mean, _, _ = hl.reduce(
                _welford_combine,
                (values, torch.zeros_like(values), torch.ones_like(values)),
                dim=1,
            )
            total = total + mean
        out[row] = total
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _registered_chunk_welford(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    chunk = hl.register_block_size(8, 32)
    for row in hl.tile(x.size(0)):
        total = hl.zeros([row], dtype=torch.float32)
        for cols in hl.tile(x.size(1), block_size=chunk):
            values = x[row, cols].to(torch.float32)
            mean, _, _ = hl.reduce(
                _welford_combine,
                (values, torch.zeros_like(values), torch.ones_like(values)),
                dim=1,
            )
            total = total + mean
        out[row] = total
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _block_welford(
    x: torch.Tensor, block_rows: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Welford statistics of blocks of ``block_rows`` rows (the last block
    partial) per column: each trip of the loop over a block's rows reduces
    its chunk, a masked row with no weight, and the chunks combine."""
    rows, channels = x.shape
    blocks = (rows + block_rows - 1) // block_rows
    mean_out = torch.empty([blocks, channels], dtype=torch.float32, device=x.device)
    m2_out = torch.empty([blocks, channels], dtype=torch.float32, device=x.device)
    weight_out = torch.empty([blocks, channels], dtype=torch.float32, device=x.device)
    for tile_b, tile_c in hl.tile([blocks, channels]):
        first = tile_b.index * block_rows
        mean = hl.zeros([tile_b, tile_c], dtype=torch.float32)
        m2 = hl.zeros([tile_b, tile_c], dtype=torch.float32)
        weight = hl.zeros([tile_b, tile_c], dtype=torch.float32)
        for tile_r in hl.tile(block_rows):
            row = first[:, None] + tile_r.index[None, :]
            valid = (row < rows) & (tile_r.index[None, :] < block_rows)
            values = hl.load(x, [row, tile_c], extra_mask=valid[:, :, None]).to(
                torch.float32
            )
            counts = torch.where(valid[:, :, None], 1.0, 0.0) + torch.zeros_like(values)
            chunk = hl.reduce(
                _welford_combine, (values, torch.zeros_like(values), counts), dim=1
            )
            mean, m2, weight = _welford_combine((mean, m2, weight), chunk)
        mean_out[tile_b, tile_c] = mean
        m2_out[tile_b, tile_c] = m2
        weight_out[tile_b, tile_c] = weight
    return mean_out, m2_out, weight_out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _chunked_scaled_max(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        peak = hl.full([row], float("-inf"), dtype=torch.float32)
        for cols in hl.tile(x.size(1)):
            chunk = hl.reduce(_scaled_max, x[row, cols].to(torch.float32), dim=1)
            peak = torch.maximum(peak, chunk)
        out[row] = peak
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _symbolic_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    peak = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        values = x[row, :].to(torch.float32)
        mean[row], _, _ = hl.reduce(
            _welford_combine,
            (values, torch.zeros_like(values), torch.ones_like(values)),
            dim=-1,
        )
        peak[row] = hl.reduce(_scaled_max, values, dim=1)
    return mean, peak


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _vector_plus_one(x: torch.Tensor) -> torch.Tensor:
    # ``dim`` left out: the one dim of the tile's vector.
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        values = x[tile].to(torch.float32)
        out[tile] = values + hl.reduce(_plus_one, values)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reduce_past_eight(x: torch.Tensor) -> torch.Tensor:
    """A custom reduction on a side of a branch that the tile's block size
    decides; the other side reads the block size."""
    out = torch.empty_like(x)
    block = hl.register_block_size(x.size(0))
    for tile in hl.tile(x.size(0), block_size=block):
        if block > 8:
            out[tile] = x[tile] + hl.reduce(_plus_one, x[tile], dim=0)
        else:
            out[tile] = x[tile] + block
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gathered_row(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row gathered by ``hl.arange``: its dim carries no block's symbol,
    and its reduction has no ``reduction_loops`` slot."""
    sums = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    folds = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for i in hl.grid(x.size(0)):
        row = hl.load(x, [i, hl.arange(12)]).to(torch.float32)
        sums[i] = row.sum(0)
        folds[i] = hl.reduce(_plus_one, row, dim=0)
    return sums, folds


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gathered_row_beside_a_sum(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_gathered_row`` beside the sum of another row, of another extent."""
    sums = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    folds = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    others = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for i in hl.grid(x.size(0)):
        row = hl.load(x, [i, hl.arange(12)]).to(torch.float32)
        sums[i] = row.sum(0)
        folds[i] = hl.reduce(_plus_one, row, dim=0)
        others[i] = y[i, :].to(torch.float32).sum(0)
    return sums, folds, others


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_reduced_past_eight(x: torch.Tensor) -> torch.Tensor:
    """A row's custom reduction on a side of a branch that the tile's block
    size decides, its built-in sum on the other."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    block = hl.register_block_size(x.size(0))
    for tile in hl.tile(x.size(0), block_size=block):
        row = x[tile, :].to(torch.float32)
        if block > 8:
            out[tile] = hl.reduce(_plus_one, row, dim=1)
        else:
            out[tile] = row.sum(1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_folded_past_eight(x: torch.Tensor) -> torch.Tensor:
    """The same with one store behind the branch, so that the row's
    reductions can roll: rolling's analysis then holds copies of the
    branch's graphs that no root reaches."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    block = hl.register_block_size(x.size(0))
    for tile in hl.tile(x.size(0), block_size=block):
        row = x[tile, :].to(torch.float32)
        if block > 8:
            total = hl.reduce(_plus_one, row, dim=1)
        else:
            total = row.sum(1)
        out[tile] = total
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _vector_folded_past_eight(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A custom reduction of one row of ``x``, without a ``dim``, on a side
    of a branch that the block size decides, beside the built-in sums of
    ``y``'s rows."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    block = hl.register_block_size(x.size(0))
    for tile in hl.tile(x.size(0), block_size=block):
        sums = y[tile, :].to(torch.float32).sum(1)
        if block > 8:
            out[tile] = sums + hl.reduce(_plus_one, x[tile.begin, :].to(torch.float32))
        else:
            out[tile] = sums
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _row_folded_past_a_run_time_block(x: torch.Tensor) -> torch.Tensor:
    """The branch's test reads a fixed block size that is a run-time value:
    no config decides it, and both sides are emitted."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0), block_size=x.size(0) // 2):
        row = x[tile, :].to(torch.float32)
        if tile.block_size > 8:
            total = hl.reduce(_plus_one, row, dim=1)
        else:
            total = row.sum(1)
        out[tile] = total
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _row_folded_past_a_scaled_block(x: torch.Tensor) -> torch.Tensor:
    """The same with a fixed block size that a tunable scales: 8 at
    ``scale=2``, a run-time value at every other."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    scale = hl.register_tunable("scale", PowerOfTwoFragment(2, 8))
    block = 8 + (helion.next_power_of_2(scale) - 2) * x.size(0)
    for tile in hl.tile(x.size(0), block_size=block):
        row = x[tile, :].to(torch.float32)
        if tile.block_size > 8:
            total = hl.reduce(_plus_one, row, dim=1)
        else:
            total = row.sum(1)
        out[tile] = total
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sums_then_folds(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Two roots: the built-in sum of ``x``'s rows, then a custom reduction
    of ``y``'s.  The roots share one launch."""
    sums = torch.empty([x.size(0)], device=x.device)
    folds = torch.empty([y.size(0)], device=y.device)
    for tile in hl.tile(x.size(0)):
        sums[tile] = x[tile, :].sum(-1)
    for tile in hl.tile(y.size(0)):
        folds[tile] = hl.reduce(_plus_one, y[tile, :], dim=-1)
    return sums, folds


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_of_one_column_plus_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        # The first column broadcast along the row: no load reads the row's
        # index.
        spread = x[row, 0][:, None] + torch.zeros_like(x[row, :])
        out[row] = hl.reduce(_plus_one, spread, dim=1)
    return out


def _widest(left, right):
    return torch.maximum(left.float(), right.float()).to(left.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_widest(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        out[row] = hl.reduce(_widest, x[row, :], dim=1)
    return out


def _widened_sum(left, right):
    """Returns fp32 for the bf16 elements it is given."""
    return left.float() + right.float()


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_widened_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for row in hl.tile(x.size(0)):
        out[row] = hl.reduce(_widened_sum, x[row, :], dim=1)
    return out


def _either_layout(a, b, c=None, d=None, add=torch.add):
    """Binds two tuples (the reference's call: five parameters are not two
    an input) and their four elements (the compiled call: four parameters
    or more): the two sum other things."""
    if c is None:
        return add(a[0], b[0]), add(a[1], b[1])
    return add(a, c) + 1, add(b, d) + 1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_either_layout(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    second = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        values = x[row, :].to(torch.float32)
        first[row], second[row] = hl.reduce(_either_layout, (values, values + 1), dim=1)
    return first, second


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _even_rows_plus_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        if row.index % 2 == 0:
            out[row] = hl.reduce(_plus_one, x[row, :].to(torch.float32), dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_row_plus_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.size(0), x.size(1)], dtype=torch.float32, device=x.device)
    for row, col in hl.tile([x.size(0), x.size(1)], block_size=[1, None]):
        if row.begin == 0:
            out[row, col] = hl.reduce(
                _plus_one, x[row, col, :].to(torch.float32), dim=2
            )
    return out


def _render(kernel: helion.Kernel, shape: tuple[int, ...], **config: object) -> str:
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(kernel, (torch.empty(shape, dtype=torch.bfloat16),))
        return bound.to_code(helion.Config(**config))


def _device_body(code: str) -> list[ast.stmt]:
    (function,) = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    ]
    return function.body


def _assigned(statements: list[ast.stmt]) -> list[str]:
    return [
        target.id
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    ]


def _shuffles(statements: list[ast.stmt]) -> list[int]:
    """The strides of the warp shuffles in ``statements``, in order."""
    return [
        ast.literal_eval(node.args[1])
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "cute.arch.shuffle_sync_bfly"
    ]


def test_a_rolled_fold_starts_from_each_threads_first_element() -> None:
    # Two threads a cell, each over 64 of the 128 rows.
    code = _render(
        _welford_stats,
        (4, 128, 16),
        block_sizes=[1, 16],
        reduction_loops=[32],
        num_threads=[1, 0, 2],
    )
    body = _device_body(code)
    (index,) = [
        i
        for i, statement in enumerate(body)
        if isinstance(statement, ast.For)
        and ast.unparse(statement.target) == "roffset_2"
    ]
    loop = body[index]
    accumulators = [name for name in _assigned(body[:index]) if "_acc" in name]
    # One accumulator per input and the flag that the thread holds an element.
    assert len(accumulators) == 3, code
    (seen,) = [name for name in _assigned(body[:index]) if name.endswith("_seen")]
    folded = _assigned([loop])
    assert set(accumulators) <= set(folded) and seen in folded, code
    # The first element replaces the accumulators: they hold no identity.
    assert ast.unparse(loop).count(f"if {seen} else") == 3, code
    assert not _shuffles([loop]), code
    # The two lanes of a cell join once: three values and the flag.
    assert _shuffles(body[index + 1 :]) == [1, 1, 1, 1], code


def test_one_thread_a_row_folds_without_a_join() -> None:
    code = _render(
        _welford_stats,
        (4, 128, 16),
        block_sizes=[1, 16],
        reduction_loops=[32],
        num_threads=[1, 0, 1],
    )
    assert roll_loops(code, "roffset_2") and not _shuffles(_device_body(code)), code


def test_a_thread_group_joins_within_its_warp() -> None:
    # A chunk as wide as the row and past a warp: 32 threads a cell, four
    # lanes each, joined over five butterfly stages.
    code = _render(
        _welford_stats, (4, 128, 16), block_sizes=[1, 1], reduction_loops=[128]
    )
    assert "block=(32, 1, 1)" in code, code
    assert _shuffles(_device_body(code)) == [
        stride for stride in (1, 2, 4, 8, 16) for _ in range(4)
    ], code


def test_a_join_is_refused_inside_a_branch_a_thread_decides() -> None:
    # Both rows of a tile share a warp and the odd row's threads skip the
    # branch: the join's shuffles name every lane of the warp, so they
    # cannot stand where some lanes never reach them.  At one row a block
    # every thread takes the same side, and the refusal is conservative:
    # the condition is not proven uniform.  A row of one element has one
    # thread and no join, and compiles.
    for config in ({"block_sizes": [2], "num_threads": [2, 8]}, {"block_sizes": [1]}):
        with pytest.raises(exc.BackendUnsupported, match="inside a branch or while"):
            _render(_even_rows_plus_one, (8, 8), **config)
    code = _render(_even_rows_plus_one, (8, 1), block_sizes=[2])
    assert "if v_" in code and not _shuffles(_device_body(code)), code


def test_a_join_is_refused_under_a_branch_on_a_packed_tile() -> None:
    # A CTA of one row takes or skips the branch on the row's begin as a
    # whole, and the join stands in it.  ``cute_tiles_per_block=2`` puts two
    # rows into the CTA, each on eight threads of one warp, and the second
    # row's threads skip the branch: refused as a branch on a thread's index.
    code = _render(_first_row_plus_one, (8, 4, 8), block_sizes=[1])
    assert "(32,), x, out, block=(8, 1, 1)" in code, code
    body = _device_body(code)
    (branch,) = [
        node
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.If)
    ]
    assert len(_shuffles([branch])) == len(_shuffles(body)) == 6, code
    with pytest.raises(exc.BackendUnsupported, match="inside a branch or while"):
        _render(_first_row_plus_one, (8, 4, 8), block_sizes=[1], cute_tiles_per_block=2)


def test_one_range_cannot_follow_a_tile_and_a_folded_row() -> None:
    # One hl.arange() gathers the lanes of a row and masks the store of the
    # row tile, which has the same length.  The range walk
    # (iota_utils.cute_range_tile) refuses that beside a built-in sum, whose
    # node has a reduction lowering.  A fold's hl.reduce node has none: were
    # it not found, the range would take the tile's coordinate and every
    # thread of a row would load one element.
    @helion.kernel(backend="cute", static_shapes=True)
    def shared(
        x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, custom: hl.constexpr
    ) -> torch.Tensor:
        for rows in hl.tile(x.size(0)):
            lanes = hl.arange(32)
            row = hl.load(x, [rows, lanes])
            total = y[rows, :].sum(1)
            if custom:
                folded = hl.reduce(_plus_one, row, dim=1)
            else:
                folded = row.sum(1)
            hl.store(out, [rows], folded + total, extra_mask=lanes < 16)
        return out

    args = (torch.empty(64, 32), torch.empty(64, 32), torch.empty(64))
    for custom in (False, True):
        bound = cpu_bind(shared, (*args, custom))
        with pytest.raises(
            exc.BackendUnsupported, match="along a tile and along another"
        ):
            bound.to_code(helion.Config(block_sizes=[32], num_threads=[32, 32]))


def test_a_range_is_followed_through_a_reduction_over_another_dim() -> None:
    # The range's axis survives the operation over the last dim (a sum, a
    # fold, a mean and a variance, whose lowerings make several buffers,
    # ``var_mean``, which returns two results, and a scan with a sum)
    # and is the dim of the second reduction, a fold or a built-in sum; the
    # gathered dim carries the symbol of the reduction block of its length.
    # The range also masks the store of the row tile, which has the same
    # length.
    @helion.kernel(backend="cute", static_shapes=True)
    def two(
        x: torch.Tensor,
        y: torch.Tensor,
        out: torch.Tensor,
        first: hl.constexpr,
        second: hl.constexpr,
    ) -> torch.Tensor:
        for rows in hl.tile(x.size(0)):
            lanes = hl.arange(8)
            total = y[rows, :].sum(1)
            v = hl.load(x, [rows, lanes, slice(None)])
            if first == "fold":
                partial = hl.reduce(_plus_one, v, dim=2)
            elif first == "mean":
                partial = v.mean(2)
            elif first == "var":
                partial = v.var(2)
            elif first == "var_mean":
                _, partial = torch.var_mean(v, dim=2, correction=0)
            elif first == "scan":
                partial = hl.cumsum(v, dim=2).sum(2)
            else:
                partial = v.sum(2)
            if second:
                folded = hl.reduce(_plus_one, partial, dim=1)
            else:
                folded = partial.sum(1)
            hl.store(out, [rows], folded + total, extra_mask=lanes < 4)
        return out

    args = (torch.empty(16, 8, 2), torch.empty(16, 8), torch.empty(16))
    firsts = ("sum", "fold", "mean", "var", "var_mean", "scan")
    for first, second in itertools.product(firsts, (False, True)):
        bound = cpu_bind(two, (*args, first, second))
        with pytest.raises(
            exc.BackendUnsupported, match="along a tile and along another"
        ):
            bound.to_code(helion.Config(block_sizes=[8]))


def test_a_range_is_followed_through_a_sort_in_the_ordinary_lowering() -> None:
    # A sort's results have its input's shape.  The atomic on another tensor
    # keeps the kernel off the computed fragment, which evaluates a range
    # where it is asked; the ordinary lowering reads the load again with the
    # gathered column on the range's coordinate.
    @helion.kernel(backend="cute", static_shapes=True)
    def sorted_rows(
        x: torch.Tensor,
        y: torch.Tensor,
        out: torch.Tensor,
        counter: torch.Tensor,
        custom: hl.constexpr,
        count: hl.constexpr,
    ) -> torch.Tensor:
        for rows in hl.tile(x.size(0)):
            lanes = hl.arange(8)
            total = y[rows, :].sum(1)
            v = hl.load(x, [rows, lanes, slice(None)])
            partial = torch.sort(v, dim=2).values.sum(2)
            if custom:
                folded = hl.reduce(_plus_one, partial, dim=1)
            else:
                folded = partial.sum(1)
            if count:
                hl.atomic_add(counter, [rows], 1.0)
            hl.store(out, [rows], folded + total, extra_mask=lanes < 4)
        return out

    args = (torch.empty(16, 8, 2), torch.empty(16, 8), torch.empty(16), torch.empty(16))
    config = helion.Config(block_sizes=[8])
    for custom, count in ((False, True), (True, True), (True, False)):
        with pytest.raises(
            exc.BackendUnsupported, match="along a tile and along another"
        ):
            cpu_bind(sorted_rows, (*args, custom, count)).to_code(config)
    # The computed fragment's kernel compiles as it did.
    cpu_bind(sorted_rows, (*args, False, False)).to_code(config)


def test_a_fold_fails_closed_where_the_range_walk_ends() -> None:
    # The walk has no rule for a stack and ends there, ahead of the store
    # whose mask it is, so it finds no tile.  In a kernel that folds a custom
    # combine, which compiles only since the fold, the range is refused all
    # the same.
    @helion.kernel(backend="cute", static_shapes=True)
    def stacked(x: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
        for rows in hl.tile(x.size(0)):
            lanes = hl.arange(32)
            folded = hl.reduce(_plus_one, x[rows, :], dim=1)
            mask = torch.stack([lanes < 8, lanes >= 24])
            hl.store(pair, [slice(None), rows], folded[None, :], extra_mask=mask)
        return pair

    with pytest.raises(exc.BackendUnsupported, match="through stack.default, where"):
        cpu_bind(stacked, (torch.empty(64, 32), torch.empty(2, 64))).to_code(
            helion.Config(block_sizes=[32])
        )


@pytest.mark.parametrize("custom", [False, True])
def test_one_range_cannot_follow_a_tile_and_an_atomics_index(custom: bool) -> None:
    # An atomic's index is an access as a store's is: the range that indexes
    # the columns of the atomic also masks the store of the row tile.
    @helion.kernel(backend="cute", static_shapes=True)
    def counted(
        x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, custom: hl.constexpr
    ) -> torch.Tensor:
        for rows in hl.tile(x.size(0)):
            lanes = hl.arange(8)
            if custom:
                folded = hl.reduce(_plus_one, y[rows, :], dim=1)
            else:
                folded = y[rows, :].sum(1)
            hl.atomic_add(x, [rows, lanes], 1.0)
            hl.store(out, [rows], folded, extra_mask=lanes < 4)
        return out

    args = (torch.empty(16, 8), torch.empty(16, 8), torch.empty(16))
    with pytest.raises(exc.BackendUnsupported, match="along a tile and along another"):
        cpu_bind(counted, (*args, custom)).to_code(helion.Config(block_sizes=[8]))


@pytest.mark.parametrize("custom", [False, True])
def test_a_range_follows_the_tile_of_an_atomic_cas_value(custom: bool) -> None:
    # The new value of an atomic compare-and-swap is an operand as a store's
    # value is (an atomic's arguments are its target, its index, its values,
    # the memory order and the mask): the range runs along the row tile and
    # not along the reduction of its length.
    @helion.kernel(backend="cute", static_shapes=True)
    def swapped(
        x: torch.Tensor, dest: torch.Tensor, custom: hl.constexpr
    ) -> torch.Tensor:
        out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
        for rows in hl.tile(x.size(0)):
            lanes = hl.arange(8)
            if custom:
                out[rows] = hl.reduce(_plus_one, x[rows, :], dim=1)
            else:
                out[rows] = x[rows, :].sum(1)
            hl.atomic_cas(dest, [rows], 0, lanes.to(torch.int32))
        return out

    args = (torch.empty(16, 8), torch.zeros(16, dtype=torch.int32), custom)
    code = cpu_bind(swapped, args).to_code(helion.Config(block_sizes=[8]))
    assert "lanes = cutlass.Int32(cute.arch.thread_idx()[1])" in code, code


@pytest.mark.parametrize("custom", [False, True])
def test_a_range_does_not_follow_the_side_a_config_leaves_out(custom: bool) -> None:
    # The row is loaded ahead of a branch on the block size.  At 32 rows the
    # range masks the tile's store and the reduction of the other side is no
    # code of the config; at 16 rows the range gathers the reduced row alone
    # and the store of the first side is none.
    @helion.kernel(backend="cute", static_shapes=True)
    def sided(
        x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, custom: hl.constexpr
    ) -> torch.Tensor:
        for rows in hl.tile(x.size(0)):
            lanes = hl.arange(32)
            row = hl.load(x, [rows, lanes])
            total = y[rows, :].sum(1)
            if rows.block_size == 32:
                hl.store(out, [rows], total, extra_mask=lanes < 16)
            elif custom:
                out[rows] = hl.reduce(_plus_one, row, dim=1)
            else:
                out[rows] = row.sum(1)
        return out

    args = (torch.empty(64, 32), torch.empty(64, 32), torch.empty(64))
    bound = cpu_bind(sided, (*args, custom))
    code = bound.to_code(helion.Config(block_sizes=[32]))
    assert "lanes = cutlass.Int32(cute.arch.thread_idx()[1])" in code, code
    code = bound.to_code(helion.Config(block_sizes=[16]))
    assert "lanes = indices_1 - 0" in code, code


def test_a_range_does_not_follow_a_result_of_the_side_a_config_leaves_out() -> None:
    # The side that 32 rows leave out passes the gathered row through to
    # the reduction behind the branch; the side they take assigns a row that
    # no range gathers, so the range only masks the tile's store.
    @helion.kernel(backend="cute", static_shapes=True)
    def merged(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for rows in hl.tile(x.size(0)):
            lanes = hl.arange(32)
            value = hl.load(x, [rows, lanes])
            if rows.block_size == 32:
                value = y[rows, :]
            hl.store(out, [rows], value.sum(1), extra_mask=lanes < 16)
        return out

    args = (torch.empty(64, 32), torch.empty(64, 32), torch.empty(64))
    code = cpu_bind(merged, args).to_code(helion.Config(block_sizes=[32]))
    assert "lanes = cutlass.Int32(cute.arch.thread_idx()[1])" in code, code


def test_a_long_persistent_row_rolls() -> None:
    # 392 elements a thread group cannot hold one each: the persistent
    # setting rolls, as it does where the tiles leave it no threads.
    code = _render(_welford_stats, (4, 392, 16), block_sizes=[1, 1])
    assert roll_loops(code, "roffset_2"), code


def test_a_long_row_rolls_under_an_override_that_keeps_rows_persistent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The override's None keeps a row persistent past its threads, walked in
    # lanes, which this fold has no form for: the config that keeps it is
    # refused, normalized as without the override, and the binding says so.
    kernel = helion.kernel(
        _welford_stats.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        autotune_config_overrides={"reduction_loops": [None]},
    )
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(kernel, (torch.empty((4, 392, 16), dtype=torch.bfloat16),))
        spec = bound.config_spec
        assert [loop.override_persistent for loop in spec.reduction_loops] == [True]
        with caplog.at_level(logging.WARNING, logger="helion.autotuner.config_spec"):
            for _ in range(2):
                config = helion.Config(block_sizes=[1, 1], reduction_loops=[None])
                spec.normalize(config)
                assert config.config["reduction_loops"] == [32]
        refusals = [
            record
            for record in caplog.records
            if "persistent as autotune_config_overrides asks" in record.getMessage()
        ]
        assert len(refusals) == 1
        assert "custom combine function" in refusals[0].getMessage()
        code = bound.to_code(config)
    assert roll_loops(code, "roffset_2"), code


def test_a_short_persistent_row_only_joins() -> None:
    # 12 elements, one per thread of a group of 16: no loop, no accumulator
    # carried, four stages; the masked lanes are not folded.
    code = _render(_welford_stats, (4, 12, 16), block_sizes=[1, 1])
    body = _device_body(code)
    assert not roll_loops(code, "roffset_2"), code
    assert _shuffles(body) == [stride for stride in (1, 2, 4, 8) for _ in range(4)], (
        code
    )
    (seen,) = [
        ast.unparse(statement.value)
        for statement in body
        if isinstance(statement, ast.Assign)
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id.endswith("_seen")
        and "shuffle" not in ast.unparse(statement.value)
        and "!=" not in ast.unparse(statement.value)
    ]
    assert "mask_2" in seen, code


def test_a_short_persistent_row_takes_one_element_a_thread() -> None:
    # Fewer threads than the row's 16 would split it across per-thread
    # lanes, which this fold has no form for: the row takes its default
    # count, whatever a config or a search names.
    default = _render(_welford_stats, (4, 12, 16), block_sizes=[1, 1])
    for threads in (1, 2, 4, 8):
        code = _render(
            _welford_stats, (4, 12, 16), block_sizes=[1, 1], num_threads=[0, 0, threads]
        )
        assert code == default, threads
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_welford_stats, (torch.empty((4, 12, 16)),))
        config = helion.Config(block_sizes=[1, 1], num_threads=[0, 0, 4])
        assert bound.config_spec.normalize(config) is None
        assert config.config["num_threads"][2] == 0


def test_a_persistent_row_without_a_loop_slot_takes_one_element_a_thread() -> None:
    # The same for a row that cannot roll (gathered by hl.arange: no
    # reduction_loops slot): normalization visits it all the same.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_gathered_row, (torch.empty((8, 12), dtype=torch.bfloat16),))
        spec = bound.config_spec
        assert not spec.reduction_loops
        assert spec.cute_custom_reduce_block_ids == set(
            spec.num_threads.valid_block_ids()
        )
        default = bound.to_code(spec.default_config())
        config = helion.Config(num_threads=[4])
        spec.normalize(config)
        assert config.config["num_threads"] == [0]
        assert bound.to_code(config) == default
    assert _shuffles(_device_body(default)), default


def test_a_gathered_row_marks_the_reduction_block_of_its_extent() -> None:
    # The gathered row's dim carries no block's symbol; it is the reduction
    # block of its extent, as the lowering resolves it, so the other row's
    # block is no custom combine's and keeps its planning.
    with mock_cuda_unavailable(), forbid_native_compile():
        args = (
            torch.empty((8, 12), dtype=torch.bfloat16),
            torch.empty((8, 40), dtype=torch.bfloat16),
        )
        spec = cpu_bind(_gathered_row_beside_a_sum, args).config_spec
    extents = {
        block_id: spec.num_threads.block_id_lookup(block_id).size_hint
        for block_id in spec.num_threads.valid_block_ids()
    }
    assert sorted(extents.values()) == [16, 40]
    assert [extents[block] for block in spec.cute_custom_reduce_block_ids] == [16]


@pytest.mark.parametrize(
    "kernel", [_row_reduced_past_eight, _row_folded_past_eight], ids=["stored", "rolls"]
)
def test_a_row_reduction_in_a_branch_on_the_block_size_plans_nothing(
    kernel: helion.Kernel,
) -> None:
    # A config that leaves the custom reduction's side out compiles the
    # other side as it did before custom reductions folded: the row is no
    # custom reduction's, so its sum keeps the threads the config names
    # (a custom combine's group is capped at one warp) and stays persistent.
    # That holds where the reductions can roll, too: the copies of the
    # branch's graphs that rolling's analysis keeps count for nothing.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(kernel, (torch.empty((64, 128), dtype=torch.bfloat16),))
        spec = bound.config_spec
        assert not spec.cute_custom_reduce_block_ids
        config = helion.Config(block_sizes=[1], num_threads=[0, 128])
        spec.normalize(config)
        assert config.config["num_threads"] == [0, 128]
        assert not any(config.config.get("reduction_loops") or [])
        code = bound.to_code(config)
        assert "reduce_combined" not in code, code
        assert "threads_in_group=32" not in code, code
        # A config that takes the side meets the lowering as it stands. A
        # row that can roll folds in its loop and joins its threads; one
        # that cannot would need 128 threads to hold an element each, more
        # than a warp's.
        taken = helion.Config(block_sizes=[16])
        if kernel is _row_folded_past_eight:
            code = bound.to_code(taken)
            assert roll_loops(code, "roffset_1") and _shuffles(_device_body(code))
        else:
            with pytest.raises(exc.BackendUnsupported, match="custom combine"):
                bound.to_code(taken)


def test_a_long_row_beside_a_left_out_custom_reduction_rolls() -> None:
    # What the fold changes for a kernel that compiled before it, at a
    # config that leaves its custom reduction out.  The roller gives every
    # dim that a custom combine reduces a ``reduction_loops`` slot, whatever
    # side of a branch the reduction is on (a config that takes the side
    # needs the slot to roll), so the built-in sum of the same row on the
    # other side has the slot too.  A row longer than a block's threads
    # then rolls, by the rule for every row with a slot; without the slot
    # it ran persistent, several elements a thread.  A row that fits keeps
    # its code (the test above).
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            _row_folded_past_eight, (torch.empty((64, 2048), dtype=torch.bfloat16),)
        )
        spec = bound.config_spec
        assert [loop.size_hint for loop in spec.reduction_loops] == [2048]
        assert not spec.cute_custom_reduce_block_ids
        config = helion.Config(block_sizes=[1])
        spec.normalize(config)
        assert config.config["reduction_loops"] == [1024]
        code = bound.to_code(config)
    assert "reduce_combined" not in code, code
    assert roll_loops(code, "roffset_1"), code


def test_a_vector_reduced_without_a_dim_marks_its_own_row_alone() -> None:
    # ``dim=None`` on a vector names its one dim under a custom combine, in
    # every graph: the row of ``x`` is an ``hl.reduce``'s (its padding
    # would fold ``other``), and the rows of ``y``, which only a built-in
    # sum reduces, are not.  (Read as every dim, which ``None`` is under a
    # built-in combine, it marked both.)
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            _vector_folded_past_eight,
            (
                torch.empty((64, 96), dtype=torch.bfloat16),
                torch.empty((64, 48), dtype=torch.bfloat16),
            ),
        )
        spec = bound.config_spec
    assert sorted(spec.cute_static_reduction_extents.values()) == [48, 96]
    assert [
        spec.cute_static_reduction_extents[block_id]
        for block_id in spec.cute_user_reduce_block_ids
    ] == [96]
    assert not spec.cute_custom_reduce_block_ids


def test_a_branch_on_a_run_time_block_size_leaves_nothing_out() -> None:
    # Both sides of such a branch are emitted at every config, so the
    # custom reduction on one of them is planned for like any other.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            _row_folded_past_a_run_time_block,
            (torch.empty((64, 128), dtype=torch.bfloat16),),
        )
        spec = bound.config_spec
    assert spec.cute_custom_reduce_block_ids == {
        loop.block_id for loop in spec.reduction_loops
    }
    assert spec.cute_custom_reduce_block_ids


def test_a_branch_that_some_config_decides_plans_nothing() -> None:
    # A block size that a tunable scales may be a number under a config: at
    # ``scale=2`` it is 8, the test is decided and the reduction's side is
    # left out.  That config must keep its code, so the reduction is
    # planned for nowhere; a config that emits the side meets the lowering
    # as it stands.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            _row_folded_past_a_scaled_block,
            (torch.empty((64, 128), dtype=torch.bfloat16),),
        )
        spec = bound.config_spec
        assert spec.reduction_loops and not spec.cute_custom_reduce_block_ids
        config = helion.Config(scale=2, num_threads=[128])
        spec.normalize(config)
        assert config.config["num_threads"] == [128]
        assert not any(config.config.get("reduction_loops") or [])
        code = bound.to_code(config)
    assert "_BLOCK_SIZE_0 = 8" in code, code
    assert "reduce_combined" not in code and "threads_in_group=32" not in code, code


def test_a_vector_reduced_without_a_dim_is_its_tiles_dim() -> None:
    # ``dim=None`` on a vector is its one dim, in planning as in the
    # lowering: the tile is pinned and the kernel compiles at its default.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_vector_plus_one, (torch.empty(64, dtype=torch.bfloat16),))
        spec = bound.config_spec
        assert [size.structural_pin for size in spec.block_sizes] == [1]
        code = bound.to_code(spec.default_config())
    assert not _shuffles(_device_body(code)), code


def test_a_reduction_in_a_branch_on_the_block_size_pins_nothing() -> None:
    # A config whose block size leaves the reduction's side out keeps the
    # size it names (the other side reads it); one that takes the side with
    # several elements a trip is refused, as a fixed block size is.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_reduce_past_eight, (torch.empty(64),))
        spec = bound.config_spec
        assert [size.structural_pin for size in spec.block_sizes] == [None]
        config = helion.Config(block_sizes=[8])
        spec.normalize(config)
        assert config.block_sizes == [8]
        code = bound.to_code(config)
        assert "_BLOCK_SIZE_0 = 8" in code and "reduce_combined" not in code, code
        with pytest.raises(exc.BackendUnsupported, match="several elements a trip"):
            bound.to_code(helion.Config(block_sizes=[16]))


def test_a_tile_dim_holds_one_element_a_trip() -> None:
    # The tile's block size is pinned to one element, whatever a config
    # names: the loop steps by one, the element is its chunk's reduction and
    # nothing joins.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            _chunked_welford, (torch.empty((4, 128), dtype=torch.bfloat16),)
        )
        spec = bound.config_spec
        assert [size.structural_pin for size in spec.block_sizes] == [None, 1]
        assert spec.default_config().block_sizes[1] == 1
        code = bound.to_code(helion.Config(block_sizes=[1, 32]))
    body = _device_body(code)
    (loop,) = [statement for statement in body if isinstance(statement, ast.For)]
    assert ast.unparse(loop.iter) == "range(cutlass.Int32(0), cutlass.Int32(128))", code
    assert not _shuffles(body), code
    assert not [name for name in _assigned(body) if "_acc" in name], code


def test_a_tile_of_several_elements_is_refused() -> None:
    # A block size the kernel fixes is not the search's to pin.
    with pytest.raises(exc.BackendUnsupported, match="several elements a trip"):
        _render(_fixed_chunk_welford, (4, 128), block_sizes=[1])


def test_a_tile_registered_above_one_element_is_not_pinned() -> None:
    # ``hl.register_block_size(8, 32)`` admits no tile of one element: a pin
    # to one beside the minimum of eight normalized 8 to 1 and 1 back to 8.
    # The spec stays as registered and the lowering refuses the tile.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            _registered_chunk_welford, (torch.empty((4, 128), dtype=torch.bfloat16),)
        )
        spec = bound.config_spec
        (chunk, _row) = spec.block_sizes
        assert (chunk.min_size, chunk.max_size, chunk.structural_pin) == (8, 32, None)
        once = spec.normalized_config(helion.Config(block_sizes=[8, 1]))
        assert once.block_sizes == [8, 1]
        assert spec.normalized_config(once) == once
        with pytest.raises(exc.BackendUnsupported, match="several elements a trip"):
            bound.to_code(once)


def test_a_broadcast_operand_keeps_the_threads_its_join_shuffles() -> None:
    # The launch keeps a thread axis that the kernel's code reads.  An
    # operand broadcast along the reduced dim reads the row's axis nowhere,
    # so a join that told its lanes apart by ``lane_idx()`` ran on a launch
    # without the axis (``block=(1, 32, 1)``: the 32 rows of a CTA alone)
    # and shuffled the accumulators of other rows.  The join reads its
    # lane's place from the axis: eight threads a row, one element each.
    code = _render(_row_of_one_column_plus_one, (64, 8), block_sizes=[32])
    assert "block=(8, 32, 1)" in code, code
    body = _device_body(code)
    assert _shuffles(body) == [1, 1, 2, 2, 4, 4], code
    (lane,) = [
        ast.unparse(node.value)
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id.endswith("_lane")
    ]
    assert lane == "cutlass.Int32(cute.arch.thread_idx()[0])", code


def test_elements_that_load_as_their_raw_bytes_are_refused() -> None:
    # A float8_e4m3fn element loads as its byte, a ``cutlass.Uint8``, which
    # the fold's cast to the element's dtype would convert as the integer
    # it is: 0x38, 1.0, to 56.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_row_widest, (torch.empty((8, 2), dtype=torch.float8_e4m3fn),))
        with pytest.raises(exc.BackendUnsupported, match="float8_e4m3fn elements"):
            bound.to_code(helion.Config(block_sizes=[1]))


def test_a_row_narrower_than_the_launch_another_root_shares_is_refused() -> None:
    # Roots share the widest launch.  A 16-wide row behind a root whose sum
    # takes 32 threads would run 32 lanes: the upper 16 would load past the
    # row, join among themselves and store beside the row's result.  (The
    # built-in reductions' guard reads their lowering nodes and does not
    # see an ``hl.reduce``.)  Rows as wide as the launch join as ever.
    def render(first: tuple[int, int], second: tuple[int, int]) -> str:
        with mock_cuda_unavailable(), forbid_native_compile():
            bound = cpu_bind(
                _sums_then_folds, (torch.empty(first), torch.empty(second))
            )
            return bound.to_code(helion.Config(block_sizes=[1, 1]))

    with pytest.raises(exc.BackendUnsupported, match="surplus lanes"):
        render((64, 32), (32, 16))
    code = render((64, 16), (32, 16))
    assert "block=(16, 1, 1)" in code, code
    # (each stage shuffles the accumulator and the lanes' flags)
    assert _shuffles(_device_body(code)) == [1, 1, 2, 2, 4, 4, 8, 8], code


def test_a_combine_that_returns_another_dtype_is_refused() -> None:
    # The fold keeps its accumulators in the input's dtype.  A combine that
    # returns fp32 for bf16 elements would be rounded at every step, where
    # the reference carries its fp32 result through the fold and rounds
    # once, at the store: the row 256, 1, 1 gives 258 there and 256 here.
    for config in ({"num_threads": [0, 1]}, {}):
        with pytest.raises(exc.BackendUnsupported, match=r"float32.*bfloat16"):
            _render(_row_widened_sum, (4, 64), block_sizes=[1], **config)


def test_a_combine_that_takes_tuples_and_elements_alike_is_refused() -> None:
    # The reference calls such a callback with two tuples and the compiled
    # graph was traced with their four elements: the two calls take other
    # branches of ``_either_layout`` (KNOWN_GAPS.md,
    # ambiguous-multi-input-reduction-callback).  The fold of a custom
    # combine is new on this backend, so it does not take the callback.
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_row_either_layout, (torch.empty((4, 64)),))
        with pytest.raises(exc.BackendUnsupported, match="keyword-only"):
            bound.to_code(helion.Config(block_sizes=[1]))


def _float64_statistics(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    values = x.double()
    mean = values.mean(1)
    m2 = ((values - mean[:, None, :]) ** 2).sum(1)
    return mean, m2, torch.full_like(mean, x.size(1))


def _run(
    kernel: helion.Kernel, x: torch.Tensor, **config: object
) -> tuple[torch.Tensor, ...]:
    bound = kernel.bind((x,))
    result = bound.compile_config(helion.Config(**config))(x)
    return result if isinstance(result, tuple) else (result,)


@functools.cache
def _rows(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return (torch.randn(shape, generator=generator) * 2 + 0.75).to(DEVICE, dtype)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("shape", "dtype", "config"),
    [
        # Two threads a cell with unrolled lanes; a warp a cell; one thread a
        # cell; a row that is no multiple of its chunk (masked lanes); a short
        # persistent row with masked threads.
        pytest.param(
            (8, 128, 48),
            torch.bfloat16,
            {
                "block_sizes": [1, 16],
                "reduction_loops": [32],
                "num_threads": [1, 0, 2],
                "cute_lane_unroll": 2,
            },
            id="two-threads",
        ),
        pytest.param(
            (8, 128, 48),
            torch.bfloat16,
            {"block_sizes": [1, 1], "reduction_loops": [128]},
            id="warp",
        ),
        pytest.param(
            (8, 128, 48),
            torch.bfloat16,
            {"block_sizes": [1, 16], "reduction_loops": [16], "num_threads": [1, 0, 1]},
            id="one-thread",
        ),
        pytest.param(
            (3, 1000, 17),
            torch.float32,
            {"block_sizes": [2, 8], "reduction_loops": [64]},
            id="masked-chunk",
        ),
        pytest.param(
            (5, 12, 9), torch.float32, {"block_sizes": [1, 1]}, id="persistent"
        ),
    ],
)
def test_cuda_welford_statistics_match_float64(
    shape: tuple[int, ...], dtype: torch.dtype, config: dict[str, object]
) -> None:
    x = _rows(shape, dtype)
    mean, m2, weight = _run(_welford_stats, x, **config)
    expected_mean, expected_m2, expected_weight = _float64_statistics(x)
    torch.testing.assert_close(mean.double(), expected_mean, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(m2.double(), expected_m2, rtol=1e-5, atol=0)
    torch.testing.assert_close(weight.double(), expected_weight, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_one_thread_folds_in_the_reference_order() -> None:
    # A combine that is not associative tells the orders apart: one thread a
    # row walks its elements from the first, the reference's left fold.
    x = _rows((6, 40), torch.float32)
    (out,) = _run(
        _row_scaled_max, x, block_sizes=[2], reduction_loops=[8], num_threads=[0, 1]
    )
    expected = torch.maximum(x[:, 0], (2 * x[:, 1:]).amax(1))
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "config",
    [
        pytest.param({"block_sizes": [1]}, id="persistent"),
        pytest.param({"block_sizes": [2], "reduction_loops": [8]}, id="rolled"),
    ],
)
def test_cuda_padded_lanes_are_not_folded(config: dict[str, object]) -> None:
    # 11 elements in 16 lanes: the reference folds the 11.
    x = _rows((6, 11), torch.float32)
    (out,) = _run(_row_plus_one, x, **config)
    expected = x.double().sum(1) + (x.size(1) - 1)
    torch.testing.assert_close(out.double(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "config",
    [
        pytest.param({}, id="default"),
        # Chunks of 16 rows: the loop is a carried fold, and with threads on
        # both grid tiles the chunk's rows are one thread's lanes.
        pytest.param(
            {"block_sizes": [4, 8, 16], "cute_vector_widths": [1, 4, 1]}, id="lanes"
        ),
    ],
)
def test_cuda_a_tile_loop_folds_its_trips(config: dict[str, object]) -> None:
    # 1000 rows in blocks of 96: ten whole blocks and one of 40 rows, whose
    # masked rows have no weight.
    x = _rows((1000, 17), torch.bfloat16)
    bound = _block_welford.bind((x, 96))
    if config:
        mean, m2, weight = bound.compile_config(helion.Config(**config))(x, 96)
    else:
        mean, m2, weight = bound.compile_config(bound.config_spec.default_config())(
            x, 96
        )
    for block in range(11):
        rows = x[block * 96 : (block + 1) * 96].double()
        expected_mean = rows.mean(0)
        expected_m2 = ((rows - expected_mean) ** 2).sum(0)
        torch.testing.assert_close(
            mean[block].double(), expected_mean, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(m2[block].double(), expected_m2, rtol=1e-5, atol=0)
        assert (weight[block] == rows.size(0)).all()


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_a_broadcast_operand_joins_its_own_rows_lanes() -> None:
    # Eight copies of a row's first element: seven combines, each adding 1.
    x = _rows((64, 8), torch.float32)
    (out,) = _run(_row_of_one_column_plus_one, x, block_sizes=[32])
    torch.testing.assert_close(out, 8 * x[:, 0] + 7, rtol=1e-6, atol=1e-6)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_one_element_is_its_own_reduction() -> None:
    # The combine is never applied to a chunk of one element: the loop's own
    # maximum folds the trips.
    x = _rows((6, 40), torch.float32)
    (out,) = _run(_chunked_scaled_max, x, block_sizes=[2, 8])
    torch.testing.assert_close(out, x.amax(1), rtol=0, atol=0)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("width", [12, 50])
def test_cuda_symbolic_rows_fold_their_elements(width: int) -> None:
    # A persistent row of 12 and a rolled one of 50, both with masked lanes,
    # of a kernel with two reductions of the row; one thread a row for the
    # combine that is not associative.
    x = _rows((6, width), torch.float32)
    config: dict[str, object] = {"block_sizes": [2]}
    if width > 32:
        config |= {"reduction_loops": [16], "num_threads": [0, 1]}
    mean, peak = _run(_symbolic_rows, x, **config)
    torch.testing.assert_close(mean.double(), x.double().mean(1), rtol=1e-5, atol=1e-6)
    if width > 32:
        expected = torch.maximum(x[:, 0], (2 * x[:, 1:]).amax(1))
        torch.testing.assert_close(peak, expected, rtol=0, atol=0)
