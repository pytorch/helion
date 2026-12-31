"""The seed of ``CuteTileVecStoredHeuristic``: one warp per row on scalar
strided lanes for a row grid whose one device loop folds its tile online (a
max, then a sum that reads it) and stores the tile, appended behind the
kernel's other seeds as the compiler's pick, and no seed for the row loops
around it."""

from __future__ import annotations

import ast
import functools
import re
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from helion._compiler.cute.autotune import heuristics
from helion._compiler.cute.autotune.heuristics.cute_tile_vec_stored import (
    CuteTileVecStoredHeuristic,
)
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import codes_not_held_to_the_storage_facts
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

cutlass = pytest.importorskip("cutlass")

NAME = CuteTileVecStoredHeuristic.name
# Rows that fill the modelled B200 at one warp per row (148 SMs of 32 CTAs).
ROWS = 4800


@pytest.fixture(autouse=True)
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The online softmax statistics of ``logits + bias``, which the loop
    also stores."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    biased = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            biased[tile_r, tile_v] = x.to(biased.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, biased


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_between(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_stored_stats`` with the store between the two reductions."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    biased = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            biased[tile_r, tile_v] = x.to(biased.dtype)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, biased


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats_capped(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_stored_stats`` with tiles of at most 512 elements."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    biased = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    block = hl.register_block_size(512)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab, block_size=block):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            biased[tile_r, tile_v] = x.to(biased.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, biased


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats_floored(
    logits: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_stored_stats`` with tiles of 2048 to 4096 elements."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    biased = torch.empty([rows, vocab], dtype=logits.dtype, device=logits.device)
    block = hl.register_block_size(2048, 4096)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab, block_size=block):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            biased[tile_r, tile_v] = x.to(biased.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, biased


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats_into(
    logits: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_stored_stats`` storing into an argument, which a caller may bind
    to the rows it reads."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            out[tile_r, tile_v] = x.to(out.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_twice_into(
    logits: torch.Tensor, bias: torch.Tensor, out: torch.Tensor, negated: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_stored_stats_into`` storing the negated tile into a second
    argument, which a caller may bind to elements of the first."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) + bias[tile_v].to(
                torch.float32
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            out[tile_r, tile_v] = x.to(out.dtype)
            negated[tile_r, tile_v] = (-x).to(negated.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_raw_into(logits: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A carried maximum of the tile's values, which the loop stores as it
    loaded them: a loop whose vector-lane configs compile with the
    reduction in the V-loop where no loop of its own takes the store."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v]
            run_max = torch.maximum(run_max, torch.amax(x.to(torch.float32), dim=-1))
            out[tile_r, tile_v] = x
        row_max[tile_r] = run_max
    return row_max


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_other_into(
    logits: torch.Tensor, other: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two reductions that read the logits beside a store of another
    input's values: the reductions alone read the first input."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            y = other[tile_r, tile_v]
            run_max = torch.maximum(run_max, torch.amax(x, dim=-1))
            run_sum = run_sum + torch.sum(x + y.to(torch.float32), dim=-1)
            out[tile_r, tile_v] = y
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_rows_into(
    logits: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A row's scale read ahead of the column loop, whose statements sum
    and store the scaled values: no statement of the loop loads the
    scale."""
    rows, vocab = logits.shape
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        weight = scale[tile_r].to(torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) * weight[:, None]
            run_sum = run_sum + torch.sum(x, dim=-1)
            out[tile_r, tile_v] = x.to(out.dtype)
        row_sum[tile_r] = run_sum
    return row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _lead_stored_rows_into(
    logits: torch.Tensor, first: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A row's first value stored through another argument ahead of the
    column loop, whose statements sum and store the row: no statement
    loads through ``first``."""
    rows, vocab = logits.shape
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        first[tile_r] = logits[tile_r, 0]
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            run_sum = run_sum + torch.sum(x, dim=-1)
            out[tile_r, tile_v] = (x + x).to(out.dtype)
        row_sum[tile_r] = run_sum
    return row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stack_scaled_rows_into(
    logits: torch.Tensor, ptrs: torch.Tensor, template: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_scaled_rows_into`` with the row's scale read through a stack
    tensor: memory at an address the kernel loads on the device, which is
    no tensor argument's."""
    rows, vocab = logits.shape
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        peer = hl.stacktensor_like(template, hl.load(ptrs, [tile_r]).to(torch.uint64))
        weight = hl.load(peer, [0]).to(torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32) * weight[:, None]
            run_sum = run_sum + torch.sum(x, dim=-1)
            out[tile_r, tile_v] = x.to(out.dtype)
        row_sum[tile_r] = run_sum
    return row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stack_noted_rows_into(
    logits: torch.Tensor, ptrs: torch.Tensor, template: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The row's sum stored through a stack tensor behind the column loop,
    whose statements sum and store the row: the kernel never loads through
    the stack tensor."""
    rows, vocab = logits.shape
    for tile_r in hl.tile(rows):
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        peer = hl.stacktensor_like(template, hl.load(ptrs, [tile_r]).to(torch.uint64))
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            run_sum = run_sum + torch.sum(x, dim=-1)
            out[tile_r, tile_v] = (x + x).to(out.dtype)
        hl.store(peer, [0], run_sum.to(template.dtype))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_lead_rows_into(
    logits: torch.Tensor, total: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A row's first value added through another argument by an atomic
    ahead of the column loop, whose statements sum and store the row."""
    rows, vocab = logits.shape
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        hl.atomic_add(total, [tile_r], logits[tile_r, 0].to(total.dtype))
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            run_sum = run_sum + torch.sum(x, dim=-1)
            out[tile_r, tile_v] = (x + x).to(out.dtype)
        row_sum[tile_r] = run_sum
    return row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _half_noted_rows_into(
    logits: torch.Tensor, note: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The sums of the first half of the rows stored through another
    argument behind the column loop, under a condition of the device: a
    store in a nested graph of the device IR."""
    rows, vocab = logits.shape
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            run_sum = run_sum + torch.sum(x, dim=-1)
            out[tile_r, tile_v] = (x + x).to(out.dtype)
        if tile_r.begin < rows // 2:
            note[tile_r] = run_sum.to(note.dtype)
        row_sum[tile_r] = run_sum
    return row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stats(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The online softmax statistics alone: the loop stores nothing."""
    rows, vocab = logits.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=logits.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=logits.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = logits[tile_r, tile_v].to(torch.float32)
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_sum(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A row sum whose loop stores the doubled row: one reduction, no online
    fold."""
    rows, cols = x.shape
    total = torch.empty([rows], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, cols], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows):
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32) * 2.0
            acc = acc + torch.sum(v, dim=-1)
            out[tile_r, tile_c] = v.to(out.dtype)
        total[tile_r] = acc
    return total, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_max_and_sum(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A row's max and its sum, which does not read the max, beside the
    stored row: two reductions, no online fold."""
    rows, cols = x.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=x.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, cols], dtype=x.dtype, device=x.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            run_max = torch.maximum(run_max, torch.amax(v, dim=-1))
            run_sum = run_sum + torch.sum(v, dim=-1)
            out[tile_r, tile_c] = v.to(out.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_stats_of_three(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_stored_stats`` of three loads along the tile."""
    rows, vocab = a.shape
    row_max = torch.empty([rows], dtype=torch.float32, device=a.device)
    row_sum = torch.empty([rows], dtype=torch.float32, device=a.device)
    out = torch.empty([rows, vocab], dtype=a.dtype, device=a.device)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_v in hl.tile(vocab):
            x = (
                a[tile_r, tile_v].to(torch.float32)
                + b[tile_r, tile_v].to(torch.float32)
                + c[tile_v].to(torch.float32)
            )
            block_max = torch.amax(x, dim=-1)
            block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
            out[tile_r, tile_v] = x.to(out.dtype)
        row_max[tile_r] = run_max
        row_sum[tile_r] = run_sum
    return row_max, row_sum, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_pass_softmax(x: torch.Tensor) -> torch.Tensor:
    """The statistics in one device loop and the store in a second."""
    rows, cols = x.shape
    out = torch.empty_like(x)
    block = hl.register_block_size(cols)
    for tile_r in hl.tile(rows):
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols, block_size=block):
            v = x[tile_r, tile_c].to(torch.float32)
            block_max = torch.amax(v, dim=-1)
            block_sum = torch.sum(torch.exp(v - block_max[:, None]), dim=-1)
            new_max = torch.maximum(run_max, block_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + block_sum * torch.exp(
                block_max - new_max
            )
            run_max = new_max
        for tile_c in hl.tile(cols, block_size=block):
            v = x[tile_r, tile_c].to(torch.float32)
            out[tile_r, tile_c] = (
                torch.exp(v - run_max[:, None]) / run_sum[:, None]
            ).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_sum_of_max(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The sum over each tile of the tile's maximum, expanded over the
    tile, beside a store of the tile: the second reduction reduces a value
    that is the same in every lane."""
    rows, cols = x.shape
    stat = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        total = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            top = torch.amax(v, dim=-1)
            total = total + torch.sum(top[:, None].expand_as(v), dim=-1)
            out[tile_r, tile_c] = v.to(out.dtype)
        stat[tile_r] = total
    return stat


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_sum_below_max(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``_stored_sum_of_max`` with a second reduction of a per-lane value:
    the sum of each element's distance from the tile's maximum."""
    rows, cols = x.shape
    stat = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        total = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            top = torch.amax(v, dim=-1)
            total = total + torch.sum(v - top[:, None], dim=-1)
            out[tile_r, tile_c] = v.to(out.dtype)
        stat[tile_r] = total
    return stat


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_count_centered(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The count of each tile's elements and the tile's sum, beside a store
    of the tile centered on its sum: the count reduces a value that is the
    same in every lane and that no reduce binds."""
    rows, cols = x.shape
    out = torch.empty_like(x)
    sums = torch.empty([rows], dtype=torch.float32, device=x.device)
    counts = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        total = hl.zeros([tile_r], dtype=torch.float32)
        count = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            count = count + torch.sum(torch.ones_like(v), dim=-1)
            tile_sum = torch.sum(v, dim=-1)
            total = total + tile_sum
            out[tile_r, tile_c] = (v - tile_sum[:, None]).to(out.dtype)
        sums[tile_r] = total
        counts[tile_r] = count
    return out, sums, counts


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_gain_centered(
    x: torch.Tensor, gain: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """``_stored_count_centered`` with a row operand summed over the tile
    in the count's place."""
    rows, cols = x.shape
    out = torch.empty_like(x)
    sums = torch.empty([rows], dtype=torch.float32, device=x.device)
    counts = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        total = hl.zeros([tile_r], dtype=torch.float32)
        count = hl.zeros([tile_r], dtype=torch.float32)
        g = gain[tile_r].to(torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            count = count + torch.sum(g[:, None].expand_as(v), dim=-1)
            tile_sum = torch.sum(v, dim=-1)
            total = total + tile_sum
            out[tile_r, tile_c] = (v - tile_sum[:, None]).to(out.dtype)
        sums[tile_r] = total
        counts[tile_r] = count
    return out, sums, counts


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_count(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``_stored_count_centered`` with the tile stored as it is: the store
    reads no reduction."""
    rows, cols = x.shape
    out = torch.empty_like(x)
    sums = torch.empty([rows], dtype=torch.float32, device=x.device)
    counts = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        total = hl.zeros([tile_r], dtype=torch.float32)
        count = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            count = count + torch.sum(torch.ones_like(v), dim=-1)
            total = total + torch.sum(v, dim=-1)
            out[tile_r, tile_c] = v.to(out.dtype)
        sums[tile_r] = total
        counts[tile_r] = count
    return out, sums, counts


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _stored_squares_centered(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """``_stored_count_centered`` with a reduction of a per-lane value, the
    sum of the squares, in the count's place."""
    rows, cols = x.shape
    out = torch.empty_like(x)
    sums = torch.empty([rows], dtype=torch.float32, device=x.device)
    counts = torch.empty([rows], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(rows):
        total = hl.zeros([tile_r], dtype=torch.float32)
        count = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            count = count + torch.sum(v * v, dim=-1)
            tile_sum = torch.sum(v, dim=-1)
            total = total + tile_sum
            out[tile_r, tile_c] = (v - tile_sum[:, None]).to(out.dtype)
        sums[tile_r] = total
        counts[tile_r] = count
    return out, sums, counts


@functools.cache
def _bound(
    kernel: helion.Kernel,
    rows: int = ROWS,
    cols: int = 3001,
    dtype: torch.dtype = torch.bfloat16,
    num_sm: int = 148,
    step: int = 1,
) -> BoundKernel:
    """``kernel`` bound on CPU, once per module, to rows of ``cols``
    elements (every ``step``-th element of rows ``step`` times as long) and
    then what it takes besides: a second such operand and a row, or a row."""
    row = torch.empty(rows, cols * step, dtype=dtype)[:, ::step]
    vector = torch.empty(cols, dtype=dtype)
    args: tuple[torch.Tensor, ...] = (row,)
    if kernel is _stored_stats_of_three:
        args = (row, torch.empty_like(row), vector)
    elif kernel in (
        _stored_stats,
        _stored_between,
        _stored_stats_capped,
        _stored_stats_floored,
    ):
        args = (row, vector)
    return cpu_bind(kernel, args, num_sm=num_sm)


def _check_seed(bound: BoundKernel) -> None:
    """``bound`` ends its seed list with the heuristic's seed, its one lead
    seed: a row per CTA on one warp, 32 scalar strided lanes per thread.
    Its binding is keyed on the SM count, as every seeded one is."""
    spec = bound.config_spec
    assert "config_num_sm" in bound.env.compiler_fact_specialization_facts
    row, tile = spec.block_sizes.valid_block_ids()
    seed = spec.compiler_seed_configs[-1]
    assert NAME in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == [seed]
    assert spec.compiler_seed_configs.count(seed) == 1
    config = seed.config
    assert config["block_sizes"] == [1, 1024]
    assert spec.num_threads.config_get(config["num_threads"], tile) == 32
    assert spec.num_threads.config_get(config["num_threads"], row) == 0
    assert config["cute_vector_widths"] == [1, 1]
    assert spec.cute_lane_layouts.config_get(config["cute_lane_layouts"], tile) == (
        "strided"
    )


def _check_no_seed(bound: BoundKernel) -> None:
    spec = bound.config_spec
    with bound.env:
        assert not CuteTileVecStoredHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
    assert NAME not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == []


def _device_function(bound: BoundKernel, config: helion.Config) -> ast.FunctionDef:
    code = bound.to_code(bound.config_spec.normalized_config(config))
    return next(
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )


def _lane_loops(function: ast.FunctionDef, prefix: str) -> list[ast.For]:
    return [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith(prefix)
    ]


@pytest.mark.parametrize(
    ("kernel", "cols", "dtype"),
    [
        # The measured loop: bf16 rows no tile divides.
        (_stored_stats, 3001, torch.bfloat16),
        # The store between the reductions.
        (_stored_between, 3001, torch.bfloat16),
        # On the mechanism alone: fp32 rows, here of one element more than a
        # tile, and rows the tile divides.
        (_stored_stats, 1025, torch.float32),
        (_stored_stats, 4096, torch.float16),
    ],
)
def test_a_stored_online_fold_gets_scalar_strided_lanes_on_one_warp(
    kernel: helion.Kernel, cols: int, dtype: torch.dtype
) -> None:
    _check_seed(_bound(kernel, cols=cols, dtype=dtype))


def test_the_seed_reduces_once_per_tile_and_stores_from_registers() -> None:
    """Three passes over a thread's 32 lanes (the max, the sum, the store)
    with each cross-thread reduction after its pass, the two loads of the
    first pass kept in registers for the other two."""
    bound = _bound(_stored_stats)
    function = _device_function(bound, bound.config_spec.autotuner_lead_seeds[0])
    lanes = _lane_loops(function, "lane_")
    assert [ast.unparse(loop.iter) for loop in lanes] == ["range(32)"] * 3
    bodies = [ast.unparse(loop) for loop in lanes]
    assert not any("warp_reduction" in body for body in bodies)
    source = ast.unparse(function)
    assert source.count("cute.arch.warp_reduction_") == 2
    # The lanes of a warp's threads are adjacent elements.
    assert "cute.arch.thread_idx()[0]) + cutlass.Int32(lane_1) * 32" in bodies[0]
    assert [body.count(".load()") for body in bodies] == [2, 0, 0]
    assert [body.count(".store(") for body in bodies] == [0, 0, 1]
    assert source.count("cute.make_rmem_tensor(32, cutlass.BFloat16)") == 2


# Two of the tile-vec family's seeds, both of 8-wide vector lanes: one warp
# on a tile of one packet per thread, and the wide tile, of four.
_ONE_WARP_VECTOR_SEED = helion.Config(
    block_sizes=[1, 256], num_threads=[0, 32], cute_vector_widths=[1, 8]
)
_WIDE_VECTOR_SEED = helion.Config(
    block_sizes=[1, 2048],
    num_threads=[0, 64],
    cute_vector_widths=[1, 8],
    cute_lane_layouts=["blocked", "strided"],
)


def test_vector_lanes_of_a_loop_that_stores_its_tile_are_refused() -> None:
    """What the seed is for, with the store of the tile between the two
    reductions.  The store has to run in every lane of a packet, a vector
    lane loop whose reductions are hoisted has no place for it, and in a
    loop left as it is the sum would read each lane's max (NaN for a lane
    that holds nothing but ``-inf`` in a tile whose max is finite): the
    family's one-warp seed is refused, and so is its wide seed.  The
    heuristic's seed, of scalar lanes, compiles, with the store in a third
    pass behind both reductions."""
    bound = _bound(_stored_between)
    for config in (_ONE_WARP_VECTOR_SEED, _WIDE_VECTOR_SEED):
        with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
            _device_function(bound, config)
    function = _device_function(bound, bound.config_spec.autotuner_lead_seeds[0])
    lanes = _lane_loops(function, "lane_")
    assert [ast.unparse(loop.iter) for loop in lanes] == ["range(32)"] * 3
    assert [ast.unparse(loop).count(".store(") for loop in lanes] == [0, 0, 1]
    assert ast.unparse(function).count("cute.arch.warp_reduction_") == 2


def test_vector_lanes_store_the_tile_behind_its_hoisted_reductions() -> None:
    """The store of the tile behind the two reductions (the measured loop)
    runs in a V-loop of its own behind the hoisted reductions
    (``hoist_warp_reduce._trailing_vloop_members``): the family's vector
    seeds compile, with no reduction left in a lane of a packet, where a
    loop left as it is would be refused as above.  The heuristic's seed,
    of scalar lanes, is the kernel's lead seed all the same."""
    bound = _bound(_stored_stats)
    for config in (_ONE_WARP_VECTOR_SEED, _WIDE_VECTOR_SEED):
        function = _device_function(bound, config)
        loops = _lane_loops(function, "vec_lane")
        assert loops

        def reduces(node: ast.AST) -> list[int]:
            # (a warp's reduction, or the grouped one of several warps)
            return [
                call.lineno
                for call in ast.walk(node)
                if isinstance(call, ast.Call) and "reduc" in ast.unparse(call.func)
            ]

        assert reduces(function)
        assert not any(reduces(loop) for loop in loops)
        # The elements are stored from V-loops of their own, which stand
        # behind both reductions.
        stores = [loop.lineno for loop in loops if ".store(" in ast.unparse(loop)]
        assert stores
        assert max(reduces(function)) < min(stores)
    function = _device_function(bound, bound.config_spec.autotuner_lead_seeds[0])
    lanes = _lane_loops(function, "lane_")
    assert [ast.unparse(loop.iter) for loop in lanes] == ["range(32)"] * 3
    assert [ast.unparse(loop).count(".store(") for loop in lanes] == [0, 0, 1]
    assert ast.unparse(function).count("cute.arch.warp_reduction_") == 2


def _folds_of_nothing(function: ast.FunctionDef) -> list[str]:
    """The V-fold accumulators of ``function`` that nothing is added to:
    bound to their identity and never updated."""
    code = ast.unparse(function)
    names = sorted(set(re.findall(r"(_helion_vfold_acc_\d+) = cutlass", code)))
    return [
        name
        for name in names
        if not re.search(rf"^\s*{name} = .*{name}", code, re.MULTILINE)
    ]


def test_a_reduction_of_a_value_that_is_the_same_in_every_lane_gets_no_loop_of_its_own() -> (
    None
):
    """A tile's maximum summed over the tile, beside a store of the tile.
    The hoist folds a reduce's input lane by lane where its fold loop meets
    the per-lane statement that binds the input, and the maximum is bound
    by a reduce, for all lanes: its fold would stay at zero.  The hoist
    refuses a loop with such a reduce, with the store or without, and the
    loop of its own does not make such a config compile: one packet a
    thread is refused, at eight and at four lanes, and no seed of the
    kernel compiles to a fold of nothing.  The twin that sums a per-lane
    value takes the loop of its own at both."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    packets = [
        helion.Config(
            block_sizes=[1, 32 * lanes],
            num_threads=[0, 32],
            cute_vector_widths=[1, lanes],
        )
        for lanes in (8, 4)
    ]
    bound = cpu_bind(_stored_sum_of_max, (rows, torch.empty_like(rows)))
    for config in packets:
        with pytest.raises(exc.BackendUnsupported, match="another reduction's result"):
            _device_function(bound, config)
    spec = bound.config_spec
    compiled = 0
    for seed in (*spec.autotuner_lead_seeds, *spec.compiler_seed_configs):
        try:
            function = _device_function(bound, helion.Config(**seed.config))
        except (exc.BackendUnsupported, exc.InvalidConfig):
            continue
        compiled += 1
        assert not _folds_of_nothing(function), seed.config
    assert compiled
    twin = cpu_bind(_stored_sum_below_max, (rows, torch.empty_like(rows)))
    for config in packets:
        function = _device_function(twin, config)
        assert not _folds_of_nothing(function)
        loops = _lane_loops(function, "vec_lane")
        assert len(loops) == 3
        assert not any("reduc" in ast.unparse(loop) for loop in loops)
        # (the tile is stored from the lanes the last loop collects)
        code = ast.unparse(function)
        assert code.rindex("reduc") < code.rindex("for vec_lane") < code.rindex("store")


def _packets(lanes: int, packets: int, threads: int = 32) -> helion.Config:
    """``packets`` packets of ``lanes`` elements a thread, on ``threads``
    threads a row."""
    return helion.Config(
        block_sizes=[1, threads * lanes * packets],
        num_threads=[0, threads],
        cute_vector_widths=[1, lanes],
    )


def test_a_reduction_that_the_lanes_do_not_feed_gets_no_loop_of_its_own() -> None:
    """``torch.sum(torch.ones_like(v), dim=-1)``, or the sum of a row
    operand expanded over the tile, reads no lane value, so the lane-loop
    split leaves its reduce at the tile's head, where it would combine one
    value a thread.  Such a kernel is refused at vector lanes before a
    loop is formed, and the loops of their own for a store of the tile
    make none of its configs compile: centered on the tile's sum, one
    packet a thread at eight and at four lanes and on two warps, and every
    seed of the kernel; stored as it is, two and four packets a thread.
    The twin that sums a per-lane value in the count's place takes the
    V-loop of its own."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    gain = torch.empty(ROWS, dtype=torch.bfloat16)
    one_packet = [_packets(8, 1), _packets(4, 1), _packets(8, 1, threads=64)]
    refused = (
        (_stored_count_centered, (rows,), one_packet),
        (_stored_gain_centered, (rows, gain), one_packet),
        (_stored_count, (rows,), [_packets(8, 2), _packets(8, 4)]),
    )
    for kernel, args, configs in refused:
        bound = cpu_bind(kernel, args)
        for config in configs:
            with pytest.raises(exc.BackendUnsupported, match="left outside the loop"):
                _device_function(bound, config)
    bound = cpu_bind(_stored_count_centered, (rows,))
    spec = bound.config_spec
    for seed in (*spec.autotuner_lead_seeds, *spec.compiler_seed_configs):
        try:
            function = _device_function(bound, helion.Config(**seed.config))
        except (exc.BackendUnsupported, exc.InvalidConfig):
            continue
        # (No seed compiles today: each has vector lanes on the columns,
        # where the count is refused.  A seed of scalar lanes would add the
        # count lane by lane, and this holds it to that.)
        assert not _lane_loops(function, "vec_lane"), seed.config
    twin = cpu_bind(_stored_squares_centered, (rows,))
    for config in one_packet:
        function = _device_function(twin, config)
        loops = _lane_loops(function, "vec_lane")
        assert not any("reduc" in ast.unparse(loop) for loop in loops)
        code = ast.unparse(function)
        assert code.rindex("reduc") < code.rindex("for vec_lane") < code.rindex("store")


def test_the_seed_follows_every_other_seed_and_keeps_the_default() -> None:
    """The kernel's other seeds, in their order, and the config it runs with
    untuned are what they are without the heuristic."""
    args = (
        torch.empty(ROWS, 3001, dtype=torch.bfloat16),
        torch.empty(3001, dtype=torch.bfloat16),
    )
    with patch.object(heuristics, "stored_tile_warp_seeds", return_value=[]):
        control = cpu_bind(_stored_stats, args).config_spec
    spec = _bound(_stored_stats).config_spec
    assert NAME not in control.autotuner_heuristics
    assert control.autotuner_lead_seeds == []
    assert control.compiler_seed_configs
    assert spec.compiler_seed_configs[:-1] == control.compiler_seed_configs
    assert spec.compiler_default_config == control.compiler_default_config
    assert spec.default_config() == control.default_config()
    assert spec._flat_fields().keys() == control._flat_fields().keys()


def test_an_output_that_may_be_an_input_takes_no_seed() -> None:
    """The scalar-lane split runs the passes that load ahead of the pass
    that stores, and the lowering declines to move a store past a load it
    may alias.  The loop storing into an argument takes the seed, and the
    SM-count key with it, where that argument is proven apart from the
    tensors the kernel loads, and neither where it is the rows the loop
    reads: the seed's config is refused there."""
    logits = torch.empty(ROWS, 3001, dtype=torch.bfloat16)
    bias = torch.empty(3001, dtype=torch.bfloat16)
    apart = cpu_bind(_stored_stats_into, (logits, bias, torch.empty_like(logits)))
    _check_seed(apart)
    aliased = cpu_bind(_stored_stats_into, (logits, bias, logits))
    _check_no_seed(aliased)
    assert "config_num_sm" not in aliased.env.compiler_fact_specialization_facts
    with pytest.raises(exc.BackendUnsupported, match="potentially aliasing write"):
        _device_function(aliased, apart.config_spec.autotuner_lead_seeds[0])


def test_two_stores_that_may_overlap_take_no_seed() -> None:
    """The loop of two stores takes the seed, and the SM-count key with it,
    where its two outputs are proven apart, and neither where they are
    views of one buffer 32 elements apart.

    What the gate keeps the seed away from is a gap of the lowering
    (``KNOWN_GAPS.md``, cute-lane-loop-runs-accesses-lane-by-lane), which
    the last assertion pins: the seed's config compiles on that binding with
    both stores in one pass over the lanes, so a thread's next lane
    overwrites, by its first store, what its second store of this lane
    wrote, where the program finishes one store of a tile before it begins
    the next."""
    logits = torch.empty(ROWS, 3001, dtype=torch.bfloat16)
    bias = torch.empty(3001, dtype=torch.bfloat16)
    apart = cpu_bind(
        _stored_twice_into,
        (logits, bias, torch.empty_like(logits), torch.empty_like(logits)),
    )
    _check_seed(apart)
    buffer = torch.empty(ROWS, 3001 + 32, dtype=torch.bfloat16)
    overlapping = cpu_bind(
        _stored_twice_into, (logits, bias, buffer[:, :-32], buffer[:, 32:])
    )
    _check_no_seed(overlapping)
    assert "config_num_sm" not in overlapping.env.compiler_fact_specialization_facts
    function = _device_function(overlapping, apart.config_spec.autotuner_lead_seeds[0])
    stores = [
        ast.unparse(loop).count(".store(") for loop in _lane_loops(function, "lane_")
    ]
    assert stores == [0, 0, 2]


def test_vector_lanes_run_two_stores_in_one_loop_only_where_they_are_apart() -> None:
    """The V-loop behind the hoisted reductions
    (``test_vector_lanes_store_the_tile_behind_its_hoisted_reductions``)
    runs both stores of an element, and of a thread's packet, ahead of the
    next one's.  Two outputs proven apart are stored that way.  Where they
    are views of one buffer, 32 elements apart or one, an element that both
    stores write would keep the later lane's value, so no such loop is
    formed: the reductions stay in the lane loop and the family's vector
    seeds are refused, as for the store between the reductions."""
    logits = torch.empty(ROWS, 3001, dtype=torch.bfloat16)
    bias = torch.empty(3001, dtype=torch.bfloat16)
    apart = cpu_bind(
        _stored_twice_into,
        (logits, bias, torch.empty_like(logits), torch.empty_like(logits)),
    )
    for config in (_ONE_WARP_VECTOR_SEED, _WIDE_VECTOR_SEED):
        function = _device_function(apart, config)
        stores = [
            ast.unparse(loop).count(".store(")
            for loop in _lane_loops(function, "vec_lane")
        ]
        assert max(stores) == 2
    for shift in (32, 1):
        buffer = torch.empty(ROWS, 3001 + shift, dtype=torch.bfloat16)
        overlapping = cpu_bind(
            _stored_twice_into, (logits, bias, buffer[:, :-shift], buffer[:, shift:])
        )
        for config in (_ONE_WARP_VECTOR_SEED, _WIDE_VECTOR_SEED):
            with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
                _device_function(overlapping, config)


def test_vector_lanes_store_two_packets_only_where_they_are_apart() -> None:
    """On rows that start on 16-byte boundaries (4096 columns) a thread
    stores its packet whole: the V-loop behind the hoisted reductions only
    collects the lanes, and the two packet stores stand behind it.  A
    thread runs them in the program's order, and nothing orders one
    thread's against another's through a second argument (``KNOWN_GAPS.md``,
    cute-lane-loop-runs-accesses-lane-by-lane).  Two outputs proven apart
    are stored that way, one packet a thread on one warp and on four.
    Views of one buffer 32 elements apart get no such loop here either: the
    reductions stay in the lane loop and the configs are refused, as they
    are without the loop behind the reductions."""
    logits = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    bias = torch.empty(4096, dtype=torch.bfloat16)
    configs = [
        helion.Config(
            block_sizes=[1, 8 * threads],
            num_threads=[0, threads],
            cute_vector_widths=[1, 8],
        )
        for threads in (32, 128)
    ]
    apart = cpu_bind(
        _stored_twice_into,
        (logits, bias, torch.empty_like(logits), torch.empty_like(logits)),
    )
    for config in configs:
        function = _device_function(apart, config)
        loops = _lane_loops(function, "vec_lane")
        assert not any("reduc" in ast.unparse(loop) for loop in loops)
        assert [ast.unparse(loop).count(".append(") for loop in loops][-1] == 2
        code = ast.unparse(function)
        assert code.count("_cute_store_u16_vec(") == 2
        assert code.rindex(".append(") < code.index("_cute_store_u16_vec(")
    buffer = torch.empty(ROWS, 4096 + 32, dtype=torch.bfloat16)
    overlapping = cpu_bind(
        _stored_twice_into, (logits, bias, buffer[:, :-32], buffer[:, 32:])
    )
    for config in configs:
        with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
            _device_function(overlapping, config)


def _reductions(code: str) -> list[int]:
    """Where the reductions across a row's threads stand in ``code``."""
    return [
        found.start()
        for found in re.finditer(
            r"warp_reduction_\w+\(|_cute_grouped_reduce\w*\(", code
        )
    ]


def _packet_configs() -> list[helion.Config]:
    """One packet of 8 columns a thread on one warp and on four, and two
    packets a thread."""
    return [
        *(
            helion.Config(
                block_sizes=[1, 8 * threads],
                num_threads=[0, threads],
                cute_vector_widths=[1, 8],
            )
            for threads in (32, 128)
        ),
        helion.Config(
            block_sizes=[1, 16 * 32],
            num_threads=[0, 32],
            cute_vector_widths=[1, 8],
            cute_lane_layouts=["blocked", "strided"],
        ),
    ]


def test_vector_lanes_store_a_packet_only_where_no_load_may_see_it() -> None:
    """On rows that start on 16-byte boundaries a thread loads its packets
    ahead of the reductions and stores its packet whole behind the loop
    that collects the lanes: to that loop the lanes are registers.  The
    loop of its own is formed where the stored tensor is proven apart from
    the loaded ones.  Where the output is a view of the buffer the logits
    are in, 32 elements on or back, or the bias is a row of the output's
    buffer, the store may write what another thread loads, and the
    reductions that stood between a tile's loads and its store need not
    stand there behind the loop: no such loop is formed, the reductions
    stay in the lane loop and the configs are refused, as they are without
    the loop behind the reductions."""
    logits = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    bias = torch.empty(4096, dtype=torch.bfloat16)
    apart = cpu_bind(_stored_stats_into, (logits, bias, torch.empty_like(logits)))
    for config in _packet_configs():
        function = _device_function(apart, config)
        code = ast.unparse(function)
        assert code.count("_cute_store_u16_vec(") == 1
        assert _reductions(code)[-1] < code.index("_cute_store_u16_vec(")
        assert not any(
            "reduc" in ast.unparse(loop) for loop in _lane_loops(function, "vec_lane")
        )
    buffer = torch.empty(ROWS, 4096 + 32, dtype=torch.bfloat16)
    for args in (
        (buffer[:, :-32], bias, buffer[:, 32:]),
        (buffer[:, 32:], bias, buffer[:, :-32]),
        (logits, buffer[0, :4096], buffer[:, :4096]),
    ):
        shared = cpu_bind(_stored_stats_into, args)
        for config in _packet_configs():
            with pytest.raises(exc.BackendUnsupported, match="feeds no reduction"):
                _device_function(shared, config)


def test_a_store_that_a_load_may_see_keeps_the_reduction_ahead_of_it() -> None:
    """A loop that carries a maximum and stores its values compiles at one
    packet a thread with the reduction in the V-loop, between every load of
    a tile and its store.  The loop of its own behind the reductions, from
    which the lane-reduce collapse takes the reduction behind the lane loop
    and so behind the store, is formed where the output is proven apart
    from the rows the loop loads.  Where the two are views of one buffer,
    with the load a packet (32 elements in) or per lane (one element in),
    the loop is left as it is."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    configs = _packet_configs()[:2]
    apart = cpu_bind(_stored_raw_into, (rows, torch.empty_like(rows)))
    for config in configs:
        function = _device_function(apart, config)
        code = ast.unparse(function)
        assert code.index("_cute_store_u16_vec(") < _reductions(code)[0]
        assert len(_lane_loops(function, "vec_lane")) == 2
    # (rows of 4128 elements start on 16-byte boundaries too)
    buffer = torch.empty(ROWS, 4096 + 32, dtype=torch.bfloat16)
    for shift in (32, 1):
        shared = cpu_bind(
            _stored_raw_into, (buffer[:, shift : shift + 4096], buffer[:, :4096])
        )
        for config in configs:
            function = _device_function(shared, config)
            (loop,) = _lane_loops(function, "vec_lane")
            assert len(_reductions(ast.unparse(loop))) == 1
            code = ast.unparse(function)
            assert _reductions(code)[-1] < code.index("_cute_store_u16_vec(")
            assert (".load()" in ast.unparse(loop)) is (shift == 1)


def test_a_store_that_a_reduced_input_may_see_keeps_the_reductions_ahead() -> None:
    """The reductions read the logits and the store behind them takes the
    other input's values, which alone the loop of its own reads again.
    The loop is formed where the output is proven apart from both inputs:
    the store then stands ahead of the reductions, which the lane-reduce
    collapse takes behind the lane loop, at one packet a thread and at
    two.  Where the output is a view of the buffer the logits are in (32
    or 8 elements on, or 32 back), or the logits' tensor through a second
    argument, the store may write what the reductions' loads read, and at
    two packets a thread the lane loop would load a thread's second packet
    after it stored the first.  The loop is left as it is: both reductions
    stand between a tile's loads and its store at one packet a thread, and
    two packets a thread are refused, as they are without the loop behind
    the reductions."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    other = torch.empty_like(rows)
    apart = cpu_bind(_stored_other_into, (rows, other, torch.empty_like(rows)))
    for config in _packet_configs():
        function = _device_function(apart, config)
        code = ast.unparse(function)
        assert code.index("_cute_store_u16_vec(") < _reductions(code)[0]
        assert not any(
            "reduc" in ast.unparse(loop) for loop in _lane_loops(function, "vec_lane")
        )
    buffer = torch.empty(ROWS, 4096 + 32, dtype=torch.bfloat16)
    one_warp, four_warps, two_packets = _packet_configs()
    for args in (
        (buffer[:, :4096], other, buffer[:, 32:]),
        (buffer[:, :4096], other, buffer[:, 8:4104]),
        (buffer[:, 32:], other, buffer[:, :4096]),
        (rows, other, rows),
    ):
        shared = cpu_bind(_stored_other_into, args)
        for config in (one_warp, four_warps):
            function = _device_function(shared, config)
            (loop,) = _lane_loops(function, "vec_lane")
            assert len(_reductions(ast.unparse(loop))) == 2
            code = ast.unparse(function)
            assert _reductions(code)[-1] < code.index("_cute_store_u16_vec(")
        with pytest.raises(exc.BackendUnsupported, match="not a plain assignment"):
            _device_function(shared, two_packets)


def test_a_store_that_a_load_ahead_of_the_loop_may_see_keeps_the_reduction_ahead() -> (
    None
):
    """A row's scale is loaded once, ahead of the column loop, and the lane
    statements read it as a scalar: no statement of the loop loads it and
    no register holds a packet of it.  Its load is held against the store
    all the same.  Where the scale is a column of the buffer the output is
    a view of (the row's element 5, which the row's first tile stores, or
    a column behind the output's, which shares no element with it), the
    loop is left as it is: the reduction stands between every thread's
    load of the scale and a thread's first store at one packet a thread,
    and two packets a thread are refused.  Where the output is proven
    apart from the scale and the logits the store stands ahead of the
    reduction."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    scale = torch.empty(ROWS, dtype=torch.bfloat16)
    apart = cpu_bind(_scaled_rows_into, (rows, scale, torch.empty_like(rows)))
    for config in _packet_configs():
        function = _device_function(apart, config)
        code = ast.unparse(function)
        assert code.index("_cute_store_u16_vec(") < _reductions(code)[0]
        assert not any(
            "reduc" in ast.unparse(loop) for loop in _lane_loops(function, "vec_lane")
        )
    buffer = torch.empty(ROWS, 4096 + 32, dtype=torch.bfloat16)
    one_warp, four_warps, two_packets = _packet_configs()
    for column in (5, 4096 + 3):
        shared = cpu_bind(
            _scaled_rows_into, (rows, buffer[:, column], buffer[:, :4096])
        )
        for config in (one_warp, four_warps):
            function = _device_function(shared, config)
            (loop,) = _lane_loops(function, "vec_lane")
            assert len(_reductions(ast.unparse(loop))) == 1
            code = ast.unparse(function)
            assert _reductions(code)[-1] < code.index("_cute_store_u16_vec(")
        with pytest.raises(exc.BackendUnsupported, match="not a plain assignment"):
            _device_function(shared, two_packets)


def test_a_store_through_another_argument_ahead_of_the_loop_keeps_the_reduction() -> (
    None
):
    """A row's first value is stored through another argument ahead of the
    column loop: every thread of the block runs that store, and the
    reduction in the V-loop stands between it and a thread's first packet
    store.  No statement loads through that argument, and the rule does
    not ask: where it is a column of the buffer the output is a view of
    (the row's element 5, which the row's first tile stores behind it, or
    a column behind the output's), the output is not proven apart from
    every other tensor of the kernel, and the loop is left as it is, the
    reduction ahead of the packet store at one packet a thread and two
    packets a thread refused.  So it is where that argument is a column of
    the buffer the input is a view of and the output has storage of its
    own.  With every stored tensor of its own storage the store stands
    ahead of the reduction, also where the two inputs are one tensor."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    first = torch.empty(ROWS, dtype=torch.bfloat16)
    apart = cpu_bind(_lead_stored_rows_into, (rows, first, torch.empty_like(rows)))
    for config in _packet_configs():
        function = _device_function(apart, config)
        code = ast.unparse(function)
        assert code.index("_cute_store_u16_vec(") < _reductions(code)[0]
        assert not any(
            "reduc" in ast.unparse(loop) for loop in _lane_loops(function, "vec_lane")
        )
    buffer = torch.empty(ROWS, 4096 + 32, dtype=torch.bfloat16)
    one_warp, four_warps, two_packets = _packet_configs()
    for column in (5, 4096 + 3):
        shared = cpu_bind(
            _lead_stored_rows_into, (rows, buffer[:, column], buffer[:, :4096])
        )
        for config in (one_warp, four_warps):
            function = _device_function(shared, config)
            (loop,) = _lane_loops(function, "vec_lane")
            assert len(_reductions(ast.unparse(loop))) == 1
            code = ast.unparse(function)
            assert _reductions(code)[-1] < code.index("_cute_store_u16_vec(")
        with pytest.raises(exc.BackendUnsupported, match="not a plain assignment"):
            _device_function(shared, two_packets)
    # The output of its own storage, and the stored-through argument a
    # column of the buffer the LOGITS are a view of: the loop of its own
    # would move the logits' loads (every lane's ahead of the reduction),
    # which that store may write.  Every tensor the kernel stores through
    # is held against every other, not only the loop's output.
    for column in (5, 4096 + 3):
        shared = cpu_bind(
            _lead_stored_rows_into,
            (buffer[:, :4096], buffer[:, column], torch.empty_like(rows)),
        )
        for config in (one_warp, four_warps):
            function = _device_function(shared, config)
            (loop,) = _lane_loops(function, "vec_lane")
            assert len(_reductions(ast.unparse(loop))) == 1
        with pytest.raises(exc.BackendUnsupported, match="not a plain assignment"):
            _device_function(shared, two_packets)
    # Two inputs that nothing stores through may share a buffer: no access
    # tells the order of two loads.
    twice = cpu_bind(_stored_other_into, (rows, rows, torch.empty_like(rows)))
    for config in _packet_configs():
        function = _device_function(twice, config)
        assert not any(
            "reduc" in ast.unparse(loop) for loop in _lane_loops(function, "vec_lane")
        )


def test_a_tensor_that_is_no_tensor_argument_keeps_the_reduction_ahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rule's proof is about the device function's tensor arguments.
    Where the function takes a tensor under another name (a host wrapper
    plan's parameter, a tensor descriptor:
    ``pdl_defer_wait.tensors_are_arguments``), the tensors it stores
    through are not known, and the loop is left as it is with every tensor
    of the kernel in storage of its own: the reduction ahead of the packet
    store at one packet a thread, two packets a thread refused."""
    from helion._compiler.cute import pdl_defer_wait

    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    scale = torch.empty(ROWS, dtype=torch.bfloat16)
    apart = cpu_bind(_scaled_rows_into, (rows, scale, torch.empty_like(rows)))
    one_warp, four_warps, two_packets = _packet_configs()
    code = ast.unparse(_device_function(apart, one_warp))
    assert code.index("_cute_store_u16_vec(") < _reductions(code)[0]
    monkeypatch.setattr(pdl_defer_wait, "tensors_are_arguments", lambda codegen: False)
    for config in (one_warp, four_warps):
        function = _device_function(apart, config)
        (loop,) = _lane_loops(function, "vec_lane")
        assert len(_reductions(ast.unparse(loop))) == 1
        code = ast.unparse(function)
        assert _reductions(code)[-1] < code.index("_cute_store_u16_vec(")
    with pytest.raises(exc.BackendUnsupported, match="not a plain assignment"):
        _device_function(apart, two_packets)


def test_a_tensor_argument_a_lowering_adds_is_held_against_the_stores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rule's tensors are the device function's tensor arguments at
    the time a pass asks.  One that a lowering added behind the host
    function (it has no origin there, so no proven pair) is a tensor the
    device function can reach: nothing is proven apart, and the loop is
    left as it is with every tensor of the kernel in storage of its own."""
    from helion._compiler.cute import lane_memory_order
    from helion._compiler.device_function import TensorArg

    seen: list[frozenset[str]] = []
    build = lane_memory_order.device_memory_facts

    def with_a_lowered_argument(fn: Any, *args: Any) -> Any:
        added = TensorArg("lowered", torch.empty(4), "lowered")
        fn.arguments.append(added)
        try:
            facts = build(fn, *args)
        finally:
            fn.arguments.remove(added)
        seen.append(facts.tensors)
        return facts

    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    scale = torch.empty(ROWS, dtype=torch.bfloat16)
    apart = cpu_bind(_scaled_rows_into, (rows, scale, torch.empty_like(rows)))
    _store_ahead_of_the_reduction(apart)
    monkeypatch.setattr(
        lane_memory_order, "device_memory_facts", with_a_lowered_argument
    )
    _kept_as_it_is(apart)
    assert seen and all("lowered" in tensors for tensors in seen)


def test_a_value_loaded_through_a_stack_tensor_keeps_the_reduction_ahead() -> None:
    """A row's scale is loaded through a stack tensor: at an address the
    kernel reads on the device.  What that address points at is no tensor
    argument, so no fact about the arguments proves the output apart from
    it (a caller may hand the output's own storage in as the member), and
    the loop is left as it is though every argument has storage of its
    own: the reduction between every thread's load of the scale and a
    thread's first store at one packet a thread, two packets a thread
    refused.  ``_scaled_rows_into`` is its twin with the scale in a tensor
    argument, where the store stands ahead of the reduction
    (test_a_store_that_a_load_ahead_of_the_loop_may_see_keeps_the_reduction_ahead)."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    bound = cpu_bind(
        _stack_scaled_rows_into,
        (
            rows,
            torch.zeros(ROWS, dtype=torch.int64),
            torch.empty(8, dtype=torch.bfloat16),
            torch.empty_like(rows),
        ),
    )
    one_warp, four_warps, two_packets = _packet_configs()
    for config in (one_warp, four_warps):
        function = _device_function(bound, config)
        assert "cute.make_ptr(" in ast.unparse(function)
        (loop,) = _lane_loops(function, "vec_lane")
        assert len(_reductions(ast.unparse(loop))) == 1
        code = ast.unparse(function)
        assert _reductions(code)[-1] < code.index("_cute_store_u16_vec(")
    with pytest.raises(exc.BackendUnsupported, match="not a plain assignment"):
        _device_function(bound, two_packets)


def _kept_as_it_is(bound: BoundKernel) -> None:
    """The loop is the parent's: its reduction in the V-loop, ahead of the
    packet store, at one packet a thread, and two packets refused."""
    one_warp, four_warps, two_packets = _packet_configs()
    for config in (one_warp, four_warps):
        function = _device_function(bound, config)
        (loop,) = _lane_loops(function, "vec_lane")
        assert len(_reductions(ast.unparse(loop))) == 1
        code = ast.unparse(function)
        assert _reductions(code)[-1] < code.index("_cute_store_u16_vec(")
    with pytest.raises(exc.BackendUnsupported, match="not a plain assignment"):
        _device_function(bound, two_packets)


def _store_ahead_of_the_reduction(bound: BoundKernel) -> None:
    """The loop of its own: the packet store ahead of the reduction and no
    reduction in a V-loop, two packets a thread included."""
    for config in _packet_configs():
        function = _device_function(bound, config)
        code = ast.unparse(function)
        assert code.index("_cute_store_u16_vec(") < _reductions(code)[0]
        assert not any(
            "reduc" in ast.unparse(loop) for loop in _lane_loops(function, "vec_lane")
        )


def test_a_value_stored_through_a_stack_tensor_keeps_the_reduction_ahead() -> None:
    """The row's sum is stored through a stack tensor behind the column
    loop, and the kernel loads nothing through it.  What its member points
    at is no tensor argument (a caller may hand the input's own storage
    in), so the tensors the kernel stores through are not known and the
    loop is left as it is though every argument has storage of its own."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    bound = cpu_bind(
        _stack_noted_rows_into,
        (
            rows,
            torch.zeros(ROWS, dtype=torch.int64),
            torch.empty(8, dtype=torch.bfloat16),
            torch.empty_like(rows),
        ),
    )
    assert "cute.make_ptr(" in ast.unparse(
        _device_function(bound, _packet_configs()[0])
    )
    _kept_as_it_is(bound)


def test_an_atomic_through_another_argument_is_a_store_of_the_kernel() -> None:
    """The tensors the kernel may store through hold the target of an
    atomic.  Where that target is a column of the buffer the input is a
    view of (the output apart), a moved load could meet the atomic, and the
    loop is left as it is; with storage of its own the store stands ahead
    of the reduction."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    total = torch.empty(ROWS, dtype=torch.bfloat16)
    _store_ahead_of_the_reduction(
        cpu_bind(_atomic_lead_rows_into, (rows, total, torch.empty_like(rows)))
    )
    buffer = torch.empty(ROWS, 4096 + 32, dtype=torch.bfloat16)
    _kept_as_it_is(
        cpu_bind(
            _atomic_lead_rows_into,
            (buffer[:, :4096], buffer[:, 4096 + 3], torch.empty_like(rows)),
        )
    )


def test_a_store_under_a_device_condition_is_a_store_of_the_kernel() -> None:
    """The tensors the kernel may store through are those of every store
    of its device IR, one under a device ``if`` included: where its tensor
    is a column of the buffer the input is a view of (the output apart)
    the loop is left as it is; with storage of its own the store stands
    ahead of the reduction."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    note = torch.empty(ROWS, dtype=torch.bfloat16)
    _store_ahead_of_the_reduction(
        cpu_bind(_half_noted_rows_into, (rows, note, torch.empty_like(rows)))
    )
    buffer = torch.empty(ROWS, 4096 + 32, dtype=torch.bfloat16)
    _kept_as_it_is(
        cpu_bind(
            _half_noted_rows_into,
            (buffer[:, :4096], buffer[:, 4096 + 3], torch.empty_like(rows)),
        )
    )


def test_the_stored_tensors_are_those_of_every_store_of_the_device_ir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fact as the rule's one builder reads it
    (``lane_memory_order.device_memory_facts``): the target of an atomic
    and the tensor of a store under a device condition are among the
    stored tensors, and a store through a stack tensor leaves them unknown
    (None)."""
    from helion._compiler.cute import lane_memory_order

    seen: list[frozenset[str] | None] = []
    build = lane_memory_order.device_memory_facts

    def record(*args: object) -> object:
        facts = build(*args)
        seen.append(facts.written)
        return facts

    monkeypatch.setattr(lane_memory_order, "device_memory_facts", record)
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    word = torch.empty(ROWS, dtype=torch.bfloat16)
    one_warp = _packet_configs()[0]
    for kernel, stored in (
        (_atomic_lead_rows_into, {"out", "total", "row_sum"}),
        (_half_noted_rows_into, {"out", "note", "row_sum"}),
    ):
        _device_function(
            cpu_bind(kernel, (rows, word, torch.empty_like(rows))), one_warp
        )
        assert seen and all(written == stored for written in seen), (kernel, seen)
        seen.clear()
    bound = cpu_bind(
        _stack_noted_rows_into,
        (
            rows,
            torch.zeros(ROWS, dtype=torch.int64),
            torch.empty(8, dtype=torch.bfloat16),
            torch.empty_like(rows),
        ),
    )
    _device_function(bound, one_warp)
    assert seen and all(written is None for written in seen)


def test_calls_that_are_not_asked_their_storage_keep_the_reduction_ahead() -> None:
    """The bind proves two tensors of the caller apart by the storage spans
    of its key, which dispatch holds the bound kernel's own launches to.
    Code for other callers is generated from the same binding: the
    ahead-of-time cache's standalone module without a structural policy
    selects a static variant by a key in which two views of one memory are
    two tensors, and an Inductor graph runs the code on its own buffers.
    A kernel that stores through tensors it is handed is the parent's
    there (the reduction in the V-loop, ahead of the packet store; two
    packets a thread refused), also where the graph copies every tensor
    it hands the kernel for the call: the caches of tuned configs do not
    key by the copies, so a config is not refused for one of the two
    alone.  The
    answer is read at every render: the binding's own code keeps the loop
    of its own before and behind."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    first = torch.empty(ROWS, dtype=torch.bfloat16)
    handed = cpu_bind(_lead_stored_rows_into, (rows, first, torch.empty_like(rows)))
    _store_ahead_of_the_reduction(handed)
    unasked = codes_not_held_to_the_storage_facts(handed)
    assert len(unasked) == 3
    for context in unasked.values():
        with context():
            _kept_as_it_is(handed)
    _store_ahead_of_the_reduction(handed)


def _own_loop(function: ast.FunctionDef) -> bool:
    """Whether the packet store runs in a loop of its own: no V-loop of
    ``function`` holds a reduction."""
    return "_cute_store_u16_vec(" in ast.unparse(function) and not any(
        "reduc" in ast.unparse(loop) for loop in _lane_loops(function, "vec_lane")
    )


def test_a_kernel_that_stores_into_its_own_allocations_keeps_its_loop_in_every_code() -> (
    None
):
    """The twin, and the ports' shape: every stored tensor is an allocation
    of the kernel's, which no call can hand it under another name.  Its
    device function is the same in a module without storage facts, in an
    Inductor graph and in a binding whose code an unversioned bundle may
    hold."""
    logits = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    own = cpu_bind(_stored_stats, (logits, torch.empty(4096, dtype=torch.bfloat16)))
    codes = []
    for config in _packet_configs():
        function = _device_function(own, config)
        assert _own_loop(function)
        codes.append(ast.unparse(function))
        for context in codes_not_held_to_the_storage_facts(own).values():
            with context():
                assert ast.unparse(_device_function(own, config)) == codes[-1]
    own.config_spec.unversioned_aot_owner = True
    for config, code in zip(_packet_configs(), codes, strict=True):
        assert ast.unparse(_device_function(own, config)) == code


def test_a_binding_that_an_unversioned_bundle_may_hold_generates_what_it_exports() -> (
    None
):
    """The ahead-of-time cache times, and runs in process, the code that
    it exports, and without a structural policy it exports a module that
    asks no call which of its tensors share memory.  A binding whose code
    such a bundle may hold (the kernel's default cache is that one, or
    such a cache took the binding later) is therefore the parent's in its
    own launches too, where it stores through tensors it is handed: a
    config that only the loop of its own admits is refused when it is
    timed and not first when it is exported."""
    rows = torch.empty(ROWS, 4096, dtype=torch.bfloat16)
    first = torch.empty(ROWS, dtype=torch.bfloat16)
    args = (rows, first, torch.empty_like(rows))
    cached = helion.kernel(
        _lead_stored_rows_into.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        autotune_cache="AOTAutotuneCache",
    )
    default = cpu_bind(cached, args)
    assert default.config_spec.unversioned_aot_code
    _kept_as_it_is(default)
    taken = cpu_bind(_lead_stored_rows_into, args)
    _store_ahead_of_the_reduction(taken)
    taken.config_spec.unversioned_aot_owner = True
    _kept_as_it_is(taken)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_launches(
    x: torch.Tensor, out: torch.Tensor, res: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Two top-level loops with a barrier between them: at
    ``pid_type="flat"`` one launch each.  The first stores a row's tile
    and its sum; the second stores the same output from another input."""
    rows, cols = x.shape
    for tile_r in hl.tile(rows):
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_c in hl.tile(cols):
            v = x[tile_r, tile_c].to(torch.float32)
            acc = acc + v.sum(-1)
            out[tile_r, tile_c] = v.to(out.dtype)
        res[tile_r] = acc
    hl.barrier()
    for tile_r2, tile_c2 in hl.tile([rows, cols]):
        out[tile_r2, tile_c2] = (y[tile_r2, tile_c2].to(torch.float32) + 1.0).to(
            out.dtype
        )
    return out


def test_a_launchs_stores_are_held_against_the_tensors_of_that_launch() -> None:
    """The rule orders the accesses of one launch.  A kernel of two loops
    with a barrier between them is two launches at ``pid_type="flat"``,
    each with a device function of its own, and the second runs behind the
    first (on the stream, or behind its dependency wait).  A tensor that
    only the second launch reaches is not accessed while the first runs:
    where it shares storage with a tensor the first launch stores through
    (the same tensor for ``out`` and ``y``, ``res`` a column of the buffer
    ``y`` is a view of), the first launch keeps its loop of its own, and
    the module is the one for storage of its own.  A tensor of the first
    launch itself is held: with ``out`` and ``x`` in one buffer the config
    is refused, as it is without the loop of its own."""
    rows, cols = 64, 1021
    config = helion.Config(
        pid_type="flat",
        block_sizes=[1, 2048, 16, 256],
        num_threads=[0, 64, 0, 32],
        cute_vector_widths=[1, 8, 1, 1],
        cute_lane_layouts=["blocked", "strided", "blocked", "blocked"],
    )

    def code(*args: torch.Tensor) -> str:
        bound = cpu_bind(_two_launches, args)
        return bound.to_code(bound.config_spec.normalized_config(config))

    x, out, y = (torch.zeros(rows, cols) for _ in range(3))
    res = torch.zeros(rows)
    own = code(x, out, res, y)
    first, second = (
        ast.parse(node.args[0].value)
        for node in ast.walk(ast.parse(own))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and "cutlass" in str(node.args[0].value)
    )
    functions = [
        next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
        )
        for tree in (first, second)
    ]
    assert [[arg.arg for arg in fn.args.args] for fn in functions] == [
        ["x", "out", "res"],
        ["y", "out"],
    ]
    loops = _lane_loops(functions[0], "vec_lane")
    assert len(loops) > 1 and not any("reduc" in ast.unparse(loop) for loop in loops)
    buffer = torch.zeros(rows, cols + 8)
    assert code(x, out, res, out) == own
    assert code(x, out, buffer[:, cols + 2], buffer[:, :cols]) == own
    with pytest.raises(exc.BackendUnsupported, match="not a plain assignment"):
        code(buffer[:, :cols], buffer[:, 1 : cols + 1], res, y)


def test_rows_that_do_not_fill_the_device_take_no_seed_but_key_on_its_sms() -> None:
    """2048 rows leave CTA slots of 148 SMs idle at one warp per row and
    fill those of 64: the kernel takes the seed there, and binds again for
    it, its binding keyed on the SM count where the seed does not fire."""
    few = _bound(_stored_stats, rows=2048)
    _check_no_seed(few)
    assert "config_num_sm" in few.env.compiler_fact_specialization_facts
    _check_seed(_bound(_stored_stats, rows=2048, num_sm=64))
    assert CuteTileVecStoredHeuristic in heuristics.CUTE_SEED_FACT_HEURISTICS
    assert (
        compiler_seed_specialization_facts("cute", (NAME,))
        == CuteTileVecStoredHeuristic.CACHE_SPECIALIZATION_FACTS
    )


@pytest.mark.parametrize(
    ("kernel", "cols", "step"),
    [
        # A loop that stores nothing: its vector lanes fold.
        (_stats, 3001, 1),
        # One reduction, no online fold.
        (_stored_sum, 3001, 1),
        # A max and a sum that does not read it.
        (_stored_max_and_sum, 3001, 1),
        # Three loads along the tile: one more than the measured loop has.
        (_stored_stats_of_three, 3001, 1),
        # The store in a second device loop.
        (_two_pass_softmax, 3001, 1),
        # A row of one tile.
        (_stored_stats, 1024, 1),
        # Tiles capped below the seed's, and tiles of no less than twice it.
        (_stored_stats_capped, 3001, 1),
        (_stored_stats_floored, 3001, 1),
        # Rows whose elements are not adjacent along the tile.
        (_stored_stats, 3001, 2),
    ],
)
def test_other_row_loops_take_no_seed(
    kernel: helion.Kernel, cols: int, step: int
) -> None:
    bound = _bound(kernel, cols=cols, step=step)
    _check_no_seed(bound)
    # No SM count gives one of them the seed, so none keys its binding on it.
    # (Nine cases: one per condition of the gate, the tile's two bounds each.)
    assert "config_num_sm" not in bound.env.compiler_fact_specialization_facts
