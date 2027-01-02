"""A reduction over a tile dim combines across the threads that hold the dim, and only those.

A block of one holds no threads: its strategy's starting axis is the next
block's, so ``x[tile_b, tile_m].sum(dim=0)`` over a one-row tile combined the
128 column threads and every column received the row's total.  The single
element passes through now.  So it does beside a tile whose literal block
size equals the one-row tile's extent, which the strided thread reduction's
lookups of the row block's axis matched by that size: the combine ran over
that tile's threads.  A row tile of one whose tiles ``cute_tiles_per_block``
packs onto threads, one row each, has the pack count as its thread extent,
and the packed rows were combined: its element passes through as well.

A group of three threads (a literal block size of three) cannot be combined
by a warp's butterfly: its shuffles at offsets ``span // 2``, ..., 1 pair
aligned groups of a power of two, so a butterfly over three lanes paired the
last lane with the next group's first.  The strided thread reduction emitted
one for such a group, as a grouped warp reduce or as the direct warp
reduction of a CTA that is one group.  The shared-memory tree, which takes
any span, combines it now.  The lane-loop finalize has no such form, and
declines the group.

A block whose loop has exited still lives one element per thread along its
axis.  ``acc.mean(dim=1)`` after the column loop, with one warp per CTA, took
the direct-reduction shortcut that ``codegen_reduction`` routes to the
loop-carried passthrough for a block without a live thread axis, so each
thread kept its own column.  Such a block keeps the strided warp combine now.

A mean over a masked tile dim divides by the tile's extent, ``min(begin +
block, end) - begin``; a masked loop that carries no end variable has no such
extent, and the mean is declined there rather than divided by the block.

A tile beside a sibling root loop that runs more threads on its axis is
widened to the launch: its surplus threads hold the identity and the combine
spans them all.  Its index and mask definitions, hoisted ahead of lane loops
it does not have, were never emitted, so the body read ``mask_1`` undefined.
They precede the body now.

A block walked by the lane loop of one thread holds no thread either: the
loop walks all of it, so each thread's lane accumulator is the reduction.
The two-pass lane reduction looked the block's thread axis up by block size
and found a sibling tile whose literal block size equals the block's extent,
then combined across that sibling's threads.  With ``g``, ``sub`` and the
rows on the launch axes and the word tile on the lane loop,
``x[row, g, sub, word].sum(3)`` added the four ``sub`` elements' sums
together; a sum over an inner loop's lane-looped ``sub`` tile added up the
four replicas on the word axis.  No threads are combined now.

A row tile walked by the lane loop of one thread holds no thread either, and
an output word axis after it in block order then takes a launch axis of its
own, its threads replicas of one another.  Mapping the dims of a reduction's
input to thread axes could give another dim the axis of the reduced dim's
own block: the row dim or a size-1 dim (keepdim, a None index) took the
first unused axis, and a dim of the reduced dim's extent matched it.  The
reduced dim then fell to the word axis of its extent: ``acc.sum(1).sum(1)``
over 8 x 4 lanes summed the four word replicas in shared memory and dropped
the last two butterfly steps, and the 128 threads stored four different sums
to each row's element.  Where the row dim and a size-1 dim took both axes of
that extent, the reduced dim fell back to its own as a last resort and the
sum was right by cancellation.  The reduced dim's own axis is withheld from
the other dims now.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import math
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler import tile_strategy
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_sibling_roots import ONE_GROUP_CONFIG
from helion._testing.cute_sibling_roots import row_sums_beside_a_wider_tile
from helion._testing.cute_sibling_roots import sibling_config
from helion._testing.cute_sibling_roots import sum_of_zeros_ahead_of_a_range
from helion._testing.cute_thread_model import ThreadProgramRun
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel


def _column_sums_added(x: torch.Tensor) -> torch.Tensor:
    """The column sums of every row tile added into ``out``."""
    b, m = x.size()
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_b in hl.tile(b):
        for tile_m in hl.tile(m):
            hl.atomic_add(out, [tile_m], x[tile_b, tile_m].sum(dim=0))
    return out


def _column_means_added(x: torch.Tensor) -> torch.Tensor:
    b, m = x.size()
    out = torch.zeros([m], dtype=torch.float32, device=x.device)
    for tile_b in hl.tile(b):
        for tile_m in hl.tile(m):
            hl.atomic_add(out, [tile_m], x[tile_b, tile_m].mean(dim=0))
    return out


def _row_means_after_the_column_loop(x: torch.Tensor) -> torch.Tensor:
    """The mean over a registered block dim, taken once its loop has ended."""
    b, m = x.size()
    bs = hl.register_block_size(m)
    out = torch.empty([b], dtype=x.dtype, device=x.device)
    for tile_b in hl.tile(b):
        acc = hl.zeros([tile_b, bs], dtype=torch.float32)
        for tile_m in hl.tile(m, block_size=bs):
            acc = acc + x[tile_b, tile_m]
        out[tile_b] = acc.mean(dim=1)
    return out


def _row_sums_after_the_column_loop(x: torch.Tensor) -> torch.Tensor:
    b, m = x.size()
    bs = hl.register_block_size(m)
    out = torch.empty([b], dtype=x.dtype, device=x.device)
    for tile_b in hl.tile(b):
        acc = hl.zeros([tile_b, bs], dtype=torch.float32)
        for tile_m in hl.tile(m, block_size=bs):
            acc = acc + x[tile_b, tile_m]
        out[tile_b] = acc.sum(dim=1)
    return out


def _plus_one_row_sums(x: torch.Tensor) -> torch.Tensor:
    """``x`` [4, 4] plus its sum over a row tile of one: ``2 * x``.  The
    column tile's literal block size of 4 equals the row tile's extent."""
    out = torch.empty_like(x)
    for row, col in hl.tile([4, 4], block_size=[1, 4]):
        out[row, col] = x[row, col] + x[row, col].sum(0, keepdim=True)
    return out


def _plus_one_row_sums_beside_g(x: torch.Tensor) -> torch.Tensor:
    """``x`` [8, 8, 4] plus its sum over the row tile: ``2 * x`` at
    ``block_sizes=[1]``.  The ``g`` tile's literal block size of 8 equals
    the row tile's extent."""
    out = torch.empty_like(x)
    rb = hl.register_block_size(1, 8)
    for sub, g, row in hl.tile([4, 8, x.size(0)], block_size=[4, 8, rb]):
        out[row, g, sub] = x[row, g, sub] + x[row, g, sub].sum(0, keepdim=True)
    return out


def _row_sums_over_three(x: torch.Tensor) -> torch.Tensor:
    """The sums of ``x`` [rows, 3] over a literal tile of three columns: one
    row a CTA, the CTA's three threads one group."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for row, col in hl.tile([x.size(0), 3], block_size=[1, 3]):
        out[row] = x[row, col].sum(1)
    return out


def _column_sums_over_three(x: torch.Tensor) -> torch.Tensor:
    """The column sums of ``x`` [3, 2] on a (3, 2) launch: two groups of
    three lanes."""
    out = torch.empty([2], dtype=torch.float32, device=x.device)
    for row, col in hl.tile([3, 2], block_size=[3, 2]):
        out[col] = x[row, col].sum(0)
    return out


def _lane_looped_sums_of_three_rows(x: torch.Tensor) -> torch.Tensor:
    """The row sums of ``x`` [3, 4] with a literal row tile of three and the
    column tile on a lane loop of two threads: a lane-loop group of six."""
    out = torch.empty([3], dtype=torch.float32, device=x.device)
    for row, col in hl.tile([3, 4], block_size=[3, None]):
        out[row] = x[row, col].sum(1)
    return out


def _sub_sums_of_three_beside_word_lanes(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The sums over ``sub`` of ``x`` [rows, 8, 3] with literal tiles of
    three ``sub`` and three words, beside three words per lane that scale
    the lane's element by its sum."""
    rows = x.size(0)
    total = torch.empty([rows, 8], dtype=torch.float32, device=x.device)
    words = torch.empty([rows, 8, 3, 3], dtype=torch.float32, device=x.device)
    rb = hl.register_block_size(1, 8)
    for sub, g, row, word in hl.tile([3, 8, rows, 3], block_size=[3, 8, rb, 3]):
        acc = x[row, g, sub]
        s = acc.sum(2)
        total[row, g] = s
        words[row, g, sub, word] = (
            acc[:, :, :, None] * s[:, :, None, None]
            + word.index.to(torch.float32)[None, None, None, :]
        )
    return total, words


def _word_sums(x: torch.Tensor) -> torch.Tensor:
    """The sum of each (row, g, sub) element's four words (``x`` is [rows, 8, 4, 4]).

    With ``g``, ``sub`` and the row tile on the three launch axes, the word
    tile is walked by a lane loop of one thread."""
    rows = x.size(0)
    out = torch.empty([rows, 8, 4], dtype=torch.float32, device=x.device)
    rb = hl.register_block_size(1, 8)
    for sub, g, row, word in hl.tile([4, 8, rows, 4], block_size=[4, 8, rb, 4]):
        out[row, g, sub] = x[row, g, sub, word].sum(3)
    return out


def _inner_sub_sums_beside_word_lanes(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The sum over ``sub`` of ``x`` [rows, 8, 4], tiled by an inner loop,
    and four words per (row, g) that add the word index to it.

    The row, ``g`` and word tiles take the three launch axes, so the inner
    ``sub`` tile is walked by a lane loop of one thread."""
    rows = x.size(0)
    total = torch.empty([rows, 8], dtype=torch.float32, device=x.device)
    words = torch.empty([rows, 8, 4], dtype=torch.float32, device=x.device)
    rb = hl.register_block_size(1, 8)
    for row, g, word in hl.tile([rows, 8, 4], block_size=[rb, 8, 4]):
        t = hl.zeros([row, g], dtype=torch.float32)
        for sub in hl.tile(4, block_size=4):
            t = t + x[row, g, sub].sum(2)
        total[row, g] = t
        words[row, g, word] = (
            t[:, :, None] + word.index.to(torch.float32)[None, None, :]
        )
    return total, words


def _row_sums_beside_word_lanes(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row sums over 32 lanes, 8 groups of 4 (``x`` is [rows, 8, 4]), and
    four words per lane that scale the lane's element by its row's sum.

    The word axis comes after the row in block order: the thread planner
    keeps it in the thread while the row tile has threads, and gives it the
    third launch axis when the row tile has one."""
    rows = x.size(0)
    total = torch.empty([rows], dtype=torch.float32, device=x.device)
    words = torch.empty([rows, 8, 4, 4], dtype=torch.float32, device=x.device)
    rb = hl.register_block_size(1, 8)
    for sub, g, row, word in hl.tile([4, 8, rows, 4], block_size=[4, 8, rb, 4]):
        acc = x[row, g, sub]
        s = acc.sum(1).sum(1)
        total[row] = s
        words[row, g, sub, word] = (
            acc[:, :, :, None] * s[:, None, None, None]
            + word.index.to(torch.float32)[None, None, None, :]
        )
    return total, words


def _kept_row_sums_beside_word_lanes(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_sums_beside_word_lanes`` whose first sum keeps its dim: the
    second sum's input has a size-1 dim ahead of the lane dim it reduces."""
    rows = x.size(0)
    total = torch.empty([rows, 1], dtype=torch.float32, device=x.device)
    words = torch.empty([rows, 8, 4, 4], dtype=torch.float32, device=x.device)
    rb = hl.register_block_size(1, 8)
    for sub, g, row, word in hl.tile([4, 8, rows, 4], block_size=[4, 8, rb, 4]):
        acc = x[row, g, sub]
        s = acc.sum(1, keepdim=True).sum(2)
        total[row, :] = s
        words[row, g, sub, word] = (
            acc[:, :, :, None] * s[:, :, None, None]
            + word.index.to(torch.float32)[None, None, None, :]
        )
    return total, words


def _indexed_row_sums_beside_word_lanes(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_row_sums_beside_word_lanes`` over ``acc[:, None]``: both sums'
    inputs have a size-1 dim ahead of the lane dims they reduce."""
    rows = x.size(0)
    total = torch.empty([rows, 1], dtype=torch.float32, device=x.device)
    words = torch.empty([rows, 8, 4, 4], dtype=torch.float32, device=x.device)
    rb = hl.register_block_size(1, 8)
    for sub, g, row, word in hl.tile([4, 8, rows, 4], block_size=[4, 8, rb, 4]):
        acc = x[row, g, sub]
        s = acc[:, None, :, :].sum(2).sum(2)
        total[row, :] = s
        words[row, g, sub, word] = (
            acc[:, :, :, None] * s[:, :, None, None]
            + word.index.to(torch.float32)[None, None, None, :]
        )
    return total, words


def _slice_and_lane_sums_beside_word_lanes(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row sums of ``x`` [rows, 4, 4] over a full slice of its second dim,
    then over 4 lanes, with a size-1 dim ahead of both, beside four words
    per lane."""
    rows = x.size(0)
    total = torch.empty([rows, 1], dtype=torch.float32, device=x.device)
    words = torch.empty([rows, 4, 4, 4], dtype=torch.float32, device=x.device)
    rb = hl.register_block_size(1, 8)
    for sub, row, word in hl.tile([4, rows, 4], block_size=[4, rb, 4]):
        acc = x[row, :, sub]
        s = acc[:, None, :, :].sum(2).sum(2)
        total[row, :] = s
        words[row, :, sub, word] = (
            acc[:, :, :, None] * s[:, :, None, None]
            + word.index.to(torch.float32)[None, None, None, :]
        )
    return total, words


def _expanded_row_sums_beside_word_lanes(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row sums over 4 lanes (``x`` is [rows, 4]) of an input expanded by a
    dim of 4 that no block backs, beside four words per lane."""
    rows = x.size(0)
    total = torch.empty([rows, 4], dtype=torch.float32, device=x.device)
    words = torch.empty([rows, 4, 4], dtype=torch.float32, device=x.device)
    rb = hl.register_block_size(1, 8)
    for sub, row, word in hl.tile([4, rows, 4], block_size=[4, rb, 4]):
        acc = x[row, sub]
        s = acc[:, None, :].expand(acc.size(0), 4, acc.size(1)).sum(2)
        total[row, :] = s
        words[row, sub, word] = (
            acc[:, :, None] * 2.0 + word.index.to(torch.float32)[None, None, :]
        )
    return total, words


def _kernel(fn: Callable[..., object], *, static_shapes: bool = True) -> helion.Kernel:
    return helion.kernel(
        fn, backend="cute", static_shapes=static_shapes, autotune_effort="none"
    )


def _config(
    bound: BoundKernel, block_sizes: list[int], num_threads: list[int]
) -> helion.Config:
    config = dict(bound.config_spec.default_config().config)
    config.update(
        block_sizes=block_sizes,
        num_threads=num_threads,
        cute_vector_widths=[1] * len(block_sizes),
        cute_lane_layouts=["strided"] * len(block_sizes),
    )
    return helion.Config.from_dict(config)


def _one_row_thread_config(
    bound: BoundKernel, loop_order: list[int] | None = None
) -> helion.Config:
    """Two rows a CTA on one thread: a lane loop over the row tile."""
    config = dict(bound.config_spec.default_config().config)
    config.update(block_sizes=[2], num_threads=[1])
    if loop_order is not None:
        config.update(loop_orders=[loop_order])
    return helion.Config.from_dict(config)


def _launch_block(code: str) -> tuple[int, ...]:
    (block,) = (
        keyword.value
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "block"
    )
    return ast.literal_eval(block)


def _combined_axes(code: str, block: tuple[int, ...]) -> list[tuple[int, int]]:
    """(launch axis, butterfly steps) of each grouped reduce of ``code``.

    A grouped reduce combines the lanes of its ``group_span``-lane group
    that share ``lane % pre``, the CTA's linear thread index: lanes ``pre``
    apart, ``log2(group_span // pre)`` steps whose strides index the axis
    that holds them."""
    strides = [math.prod(block[:axis]) for axis in range(len(block))]
    calls = sorted(
        (
            node
            for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id.startswith("_cute_grouped_reduce")
        ),
        key=lambda node: (node.lineno, node.col_offset),
    )
    combines = []
    for node in calls:
        sizes = {
            keyword.arg: ast.literal_eval(keyword.value) for keyword in node.keywords
        }
        pre, span = sizes["pre"], sizes["group_span"]
        (axis,) = {
            axis
            for step in range((span // pre).bit_length() - 1)
            for axis, stride in enumerate(strides)
            if stride <= pre << step < stride * block[axis]
        }
        combines.append((axis, (span // pre).bit_length() - 1))
    return combines


def _stored_values(run: ThreadProgramRun, tensor: torch.Tensor) -> list[set[float]]:
    """The values the threads stored to each element of ``tensor``."""
    address = tensor.untyped_storage().data_ptr()
    return [set(run.stored[(address, element)]) for element in range(tensor.numel())]


@contextmanager
def _cpu_codegen() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


def _kernel_body(code: str) -> str:
    return "\n".join(
        line for line in code.splitlines() if not line.lstrip().startswith("#")
    )


class _WithoutEndVariable(tile_strategy.LoopDimInfo):
    """A loop's dim info with its end variable withheld.

    No shipped strategy hosts a reduction in a masked loop without an end
    variable (a loop with a reduction is never flattened), so the shape is
    modelled rather than reached.
    """

    def __init__(
        self,
        *,
        begin_var_name: str | None = None,
        begin_expr: object = None,
        end_var_name: str | None = None,
        end_expr: object = None,
        mask_has_lower_bound: bool = False,
    ) -> None:
        super().__init__(
            begin_var_name=begin_var_name,
            begin_expr=begin_expr,  # pyrefly: ignore [bad-argument-type]
            end_var_name=None,
            end_expr=end_expr,  # pyrefly: ignore [bad-argument-type]
            mask_has_lower_bound=mask_has_lower_bound,
        )


@pytest.mark.parametrize(
    "num_threads", [[1, 128], [1, 64], [1, 32]], ids=["cta", "lanes", "warp"]
)
def test_a_reduction_over_a_one_row_tile_passes_the_element_through(
    num_threads: list[int],
) -> None:
    """``block_sizes=[1, 128]``: the row block holds one element per thread and no thread axis, so there is nothing to combine; the 128 column threads were folded into one total (every column got the row's sum, 130 times too large over 32 rows)."""
    with _cpu_codegen():
        bound = cpu_bind(_kernel(_column_sums_added), (torch.randn(32, 128),))
        code = bound.to_code(_config(bound, [1, 128], num_threads))
    body = _kernel_body(code)
    assert "sum_1 = cutlass.Float32(load)" in body, code
    for combine in ("_cute_grouped_reduce", "warp_reduction", "strided_lane"):
        assert combine not in body, code
    assert body.count("cute.arch.atomic_add(") == 1, code


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("fn", "shape", "config"),
    [
        pytest.param(_plus_one_row_sums, (4, 4), {}, id="beside-columns"),
        pytest.param(
            _plus_one_row_sums_beside_g, (8, 8, 4), {"block_sizes": [1]}, id="beside-g"
        ),
        pytest.param(
            _plus_one_row_sums,
            (4, 4),
            {"cute_tiles_per_block": 2, "pid_type": "flat"},
            id="two-rows-packed",
        ),
        pytest.param(
            _plus_one_row_sums,
            (4, 4),
            {"cute_tiles_per_block": 4, "pid_type": "flat"},
            id="four-rows-packed",
        ),
    ],
)
def test_a_sum_over_a_one_row_tile_beside_a_tile_of_its_extent_combines_nothing(
    fn: Callable[..., torch.Tensor], shape: tuple[int, ...], config: dict[str, object]
) -> None:
    """A row tile of one, beside a tile whose literal block size equals the row tile's extent: each thread's element is its sum, and every element of the result is ``2 * x``.  The strided thread reduction looked the row block's axis up among the active thread axes by that size and combined across the other tile's threads.  In the second kernel the strategies' blocks match it as well (``g``), so skipping only the first lookup leaves it combined.  With two or four rows packed a CTA (``cute_tiles_per_block``), the row block's thread extent is the pack count, and both the strided and the direct reduction combined the packed rows."""
    x = torch.randint(-8, 9, shape, generator=torch.Generator().manual_seed(0)).to(
        torch.float32
    )
    with _cpu_codegen():
        bound = cpu_bind(_kernel(fn), (x,))
        settings = dict(bound.config_spec.default_config().config)
        settings.update(config)
        code = bound.to_code(helion.Config.from_dict(settings))
    body = _kernel_body(code)
    for combine in ("_cute_grouped_reduce", "warp_reduction", "strided_lane"):
        assert combine not in body, code
    run = execute_thread_program(code, (x,))
    assert _stored_values(run, run.result) == [
        {value} for value in (2 * x).reshape(-1).tolist()
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("fn", "shape", "config", "reference"),
    [
        pytest.param(
            _row_sums_over_three, (13, 3), {}, lambda x: (x.sum(1),), id="one-group"
        ),
        pytest.param(
            _column_sums_over_three,
            (3, 2),
            {},
            lambda x: (x.sum(0),),
            id="two-groups",
        ),
        pytest.param(
            _sub_sums_of_three_beside_word_lanes,
            (13, 8, 3),
            {"block_sizes": [2], "num_threads": [1]},
            lambda x: (
                x.sum(2),
                x[..., None] * x.sum(2)[:, :, None, None] + torch.arange(3.0),
            ),
            id="beside-word-lanes",
        ),
    ],
)
def test_a_sum_over_a_group_of_three_threads_is_combined_in_shared_memory(
    fn: Callable[..., object],
    shape: tuple[int, ...],
    config: dict[str, object],
    reference: Callable[[torch.Tensor], tuple[torch.Tensor, ...]],
) -> None:
    """A reduced tile of three threads (a literal block size): the shared-memory tree combines each group of three, and every thread stores its element's one sum.  A warp's butterfly over three lanes is one XOR-1 step, which pairs the group's last lane with the next group's first: the strided thread reduction emitted ``cute.arch.warp_reduction_sum(threads_in_group=3)`` for the first kernel and ``_cute_grouped_reduce_warp(group_span=3)`` for the others.  The last kernel reached it once the reduced dim kept its own axis; before, it summed the three word replicas."""
    x = torch.randint(-8, 9, shape, generator=torch.Generator().manual_seed(0)).to(
        torch.float32
    )
    with _cpu_codegen():
        bound = cpu_bind(_kernel(fn), (x,))
        settings = dict(bound.config_spec.default_config().config)
        settings.update(config)
        code = bound.to_code(helion.Config.from_dict(settings))
    body = _kernel_body(code)
    assert "_cute_grouped_reduce_shared_tree(" in body, code
    assert "group_span=3," in body, code
    for combine in ("_cute_grouped_reduce_warp", "warp_reduction"):
        assert combine not in body, code
    # Integers, so that every order of the adds gives the device's sums.
    run = execute_thread_program(code, (x,))
    result = run.result if isinstance(run.result, tuple) else (run.result,)
    for got, expected in zip(result, reference(x), strict=True):
        stored = _stored_values(run, got)
        assert stored == [{value} for value in expected.reshape(-1).tolist()], stored


def _bytes_with_three_threads_for_k(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(1)], dtype=torch.int32, device=x.device)
    for i, j in hl.tile([x.size(0), y.size(1)], block_size=[1, 1]):
        acc = hl.zeros([i, j], dtype=torch.int32)
        for k in hl.tile(x.size(1), block_size=3):
            acc = hl.dot(x[i, k], y[k, j], acc=acc)
        out[i, j] = acc
    return out


def _bytes_with_two_threads_for_k(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), y.size(1)], dtype=torch.int32, device=x.device)
    for i, j in hl.tile([x.size(0), y.size(1)], block_size=[3, 1]):
        acc = hl.zeros([i, j], dtype=torch.int32)
        for k in hl.tile(x.size(1), block_size=2):
            acc = hl.dot(x[i, k], y[k, j], acc=acc)
        out[i, j] = acc
    return out


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("fn", "group"),
    [(_bytes_with_three_threads_for_k, 3), (_bytes_with_two_threads_for_k, 6)],
)
def test_a_product_of_bytes_is_summed_over_a_group_of_any_size(
    fn: Callable[..., object], group: int
) -> None:
    """The threads of K hold the products of one sum, and with three rows a group is six
    threads. A warp's shuffles, at offsets of 3 and 1, do not bring the two of a row
    together: 376 of 576 elements were wrong at the default config, on a B200."""
    x, y = (
        torch.randint(-3, 4, (6, 6), generator=torch.Generator().manual_seed(seed)).to(
            torch.int8
        )
        for seed in range(2)
    )
    with _cpu_codegen():
        bound = cpu_bind(_kernel(fn), (x, y))
        code = bound.to_code(bound.config_spec.default_config())
    body = _kernel_body(code)
    assert "_cute_grouped_reduce_shared_tree(" in body, code
    assert f"group_span={group}," in body, code
    run = execute_thread_program(code, (x, y))
    expected = x.to(torch.int32) @ y.to(torch.int32)
    stored = _stored_values(run, run.result)
    assert stored == [{value} for value in expected.reshape(-1).tolist()], stored


@pytest.mark.cpu_only
def test_a_lane_loop_group_that_is_no_power_of_two_is_declined() -> None:
    """Three rows on three threads beside a column tile on a lane loop of two threads: the finalize's group of six lanes is declined.  It rendered ``_cute_grouped_reduce_warp(pre=3, group_span=6)``, whose butterfly pairs lanes of other rows; the lane-loop finalize has no shared-memory form for such a group."""
    x = torch.randn(3, 4)
    with _cpu_codegen():
        bound = cpu_bind(_kernel(_lane_looped_sums_of_three_rows), (x,))
        config = dict(bound.config_spec.default_config().config)
        config.update(block_sizes=[4], num_threads=[2], loop_orders=[[0, 1]])
        with pytest.raises(exc.BackendUnsupported, match="group of 6 lanes"):
            bound.to_code(helion.Config.from_dict(config))


@pytest.mark.parametrize(
    ("num_threads", "combine"),
    [
        pytest.param([32, 1], "_cute_grouped_reduce_warp(acc, 'sum'", id="warp"),
        pytest.param([16, 1], "_cute_grouped_reduce_warp(acc, 'sum'", id="half_warp"),
        pytest.param(
            [128, 1], "_cute_grouped_reduce_shared_two_stage(acc, 'sum'", id="cta"
        ),
    ],
)
@pytest.mark.cpu_only
def test_a_reduction_after_the_blocks_loop_combines_its_threads(
    num_threads: list[int], combine: str
) -> None:
    """One row per CTA on ``bs`` column threads: ``acc.mean(dim=1)`` after the column loop combines the threads' columns (one warp per CTA took the direct shortcut into the loop-carried passthrough and kept each thread's own column)."""
    with _cpu_codegen():
        bound = cpu_bind(
            _kernel(_row_means_after_the_column_loop), (torch.randn(37, 100),)
        )
        code = bound.to_code(_config(bound, [num_threads[0], 1], num_threads))
    body = _kernel_body(code)
    assert combine in body, code
    assert f"group_span={num_threads[0]}" in body, code
    assert "mean_extra = cutlass.Float32(acc)" not in body, code
    # The mean divides by the block's size, with the rounded division.
    assert "cutlass.Float32(_BLOCK_SIZE_0), rounding=" in body, code


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "num_threads", [[1, 128], [1, 64], [1, 32]], ids=["cta", "lanes", "warp"]
)
@pytest.mark.parametrize("static_shapes", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_one_row_tiles_give_the_column_sums(
    num_threads: list[int], static_shapes: bool, reduction: str
) -> None:
    fn = _column_sums_added if reduction == "sum" else _column_means_added
    for shape in ((32, 128), (37, 100)):
        x = torch.randn(shape, device=DEVICE)
        bound = _kernel(fn, static_shapes=static_shapes).bind((x,))
        config = _config(bound, [1, 128], num_threads)
        out = bound.compile_config(config)(x)
        torch.testing.assert_close(out, x.sum(dim=0), rtol=1e-4, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("block", [16, 32, 64, 128])
@pytest.mark.parametrize("static_shapes", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_a_reduction_after_the_blocks_loop_matches_reference(
    block: int, static_shapes: bool, reduction: str
) -> None:
    """``acc`` holds ``block`` columns, zero past the row's end: the sum is the row's sum and the mean divides it by the block."""
    fn = (
        _row_sums_after_the_column_loop
        if reduction == "sum"
        else _row_means_after_the_column_loop
    )
    x = torch.randn(37, 100, device=DEVICE)
    bound = _kernel(fn, static_shapes=static_shapes).bind((x,))
    config = _config(bound, [block, 1], [block, 1])
    out = bound.compile_config(config)(x)
    expected = x.sum(dim=1) if reduction == "sum" else x.sum(dim=1) / block
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("pid_type", ["flat", "persistent_blocked"])
def test_a_tile_reduction_beside_a_wider_sibling_matches_reference(
    pid_type: str,
) -> None:
    # ``test_cute_multigrid_reduction_threads.py`` checks the code.
    x = torch.randn(64, 128, device=DEVICE)
    y = torch.randn(64, 1024, device=DEVICE)
    bound = _kernel(row_sums_beside_a_wider_tile).bind((x, y))
    partial, out = bound.compile_config(sibling_config(bound, pid_type))(x, y)
    torch.testing.assert_close(partial, x.sum(dim=1), rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(out, y.sum(dim=1), rtol=1e-4, atol=1e-3)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("fn", "shape", "loop_orders", "block", "reference"),
    [
        pytest.param(
            _word_sums,
            (8, 4, 4),
            [[1, 0, 2, 3]],
            (8, 4, 2),
            lambda x: (x.sum(3),),
            id="grid-lanes",
        ),
        pytest.param(
            _inner_sub_sums_beside_word_lanes,
            (8, 4),
            [[0, 1, 2]],
            (2, 8, 4),
            lambda x: (x.sum(2), x.sum(2)[..., None] + torch.arange(4.0)),
            id="inner-loop-lanes",
        ),
    ],
)
def test_a_sum_over_a_one_thread_lane_loop_combines_no_threads(
    fn: Callable[..., object],
    shape: tuple[int, ...],
    loop_orders: list[list[int]],
    block: tuple[int, int, int],
    reference: Callable[[torch.Tensor], tuple[torch.Tensor, ...]],
) -> None:
    """Two rows a CTA on two threads and the reduced tile on a lane loop of one thread: each thread's lane accumulator is the sum, and every thread stores its element's one sum.  The two-pass lane reduction combined across the threads of the tile whose block size equals the reduced extent: ``x[row, g, sub, word].sum(3)`` added up the sums of ``sub``'s four threads, and the inner ``sub`` sum the four word replicas."""
    x = torch.randint(
        -8, 9, (13, *shape), generator=torch.Generator().manual_seed(0)
    ).to(torch.float32)
    with _cpu_codegen():
        bound = cpu_bind(_kernel(fn), (x,))
        config = dict(bound.config_spec.default_config().config)
        config.update(block_sizes=[2], num_threads=[2], loop_orders=loop_orders)
        code = bound.to_code(helion.Config.from_dict(config))
    assert _launch_block(code) == block, code
    body = _kernel_body(code)
    assert "for lane_3 in range(4):" in body, code
    for combine in ("_cute_grouped_reduce", "warp_reduction", "strided_lane"):
        assert combine not in body, code
    # Integers, so that every order of the adds gives the device's sums.
    run = execute_thread_program(code, (x,))
    result = run.result if isinstance(run.result, tuple) else (run.result,)
    for got, expected in zip(result, reference(x), strict=True):
        stored = _stored_values(run, got)
        assert stored == [{value} for value in expected.reshape(-1).tolist()], stored


@pytest.mark.cpu_only
def test_a_row_sum_on_one_row_thread_combines_the_lanes_not_the_word_replicas() -> None:
    """Rows on one thread, ``(sub, g, word)`` on the launch's ``(4, 8, 4)``: ``acc.sum(1).sum(1)`` is XOR 16, 8, 4 over ``g`` and XOR 2, 1 over ``sub``, and every thread stores its row's one sum (the second combine was a shared-memory sum over the four word threads, and each row's element got four values)."""
    x = torch.randint(-8, 9, (16, 8, 4), generator=torch.Generator().manual_seed(0)).to(
        torch.float32
    )
    with _cpu_codegen():
        bound = cpu_bind(_kernel(_row_sums_beside_word_lanes), (x,))
        code = bound.to_code(_one_row_thread_config(bound))
    block = _launch_block(code)
    assert block == (4, 8, 4), code
    assert _combined_axes(code, block) == [(1, 3), (0, 2)], code
    # Integers, so that every order of the adds gives the device's sums.
    run = execute_thread_program(code, (x,))
    total, words = run.result
    expected = x.sum((1, 2))
    stored = _stored_values(run, total)
    assert stored == [{value} for value in expected.tolist()], stored
    torch.testing.assert_close(total, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        words,
        x[..., None] * expected[:, None, None, None] + torch.arange(4.0),
        rtol=0,
        atol=0,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("fn", "loop_order", "block", "combines"),
    [
        (_kept_row_sums_beside_word_lanes, [0, 2, 3, 1], (4, 4, 8), [(2, 3), (0, 2)]),
        (_kept_row_sums_beside_word_lanes, [0, 1, 2, 3], (4, 8, 4), [(1, 3), (0, 2)]),
        (
            _indexed_row_sums_beside_word_lanes,
            [0, 2, 3, 1],
            (4, 4, 8),
            [(2, 3), (0, 2)],
        ),
        (
            _indexed_row_sums_beside_word_lanes,
            [0, 1, 2, 3],
            (4, 8, 4),
            [(1, 3), (0, 2)],
        ),
    ],
    ids=["keepdim-0231", "keepdim-0123", "none-0231", "none-0123"],
)
def test_a_size_one_dim_leaves_the_reduced_lane_axis_to_the_reduction(
    fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    loop_order: list[int],
    block: tuple[int, int, int],
    combines: list[tuple[int, int]],
) -> None:
    """Rows on one thread, a size-1 dim (keepdim, or a None index) ahead of the reduced ``sub`` dim: the second combine is XOR 2, 1 over ``sub``'s axis, and every thread stores its row's one sum.  The row dim or the size-1 dim took ``sub``'s axis by the lane-axis fallback, and ``sub`` fell to the word axis of its extent: a combine over the four word replicas."""
    x = torch.randint(-8, 9, (13, 8, 4), generator=torch.Generator().manual_seed(0)).to(
        torch.float32
    )
    with _cpu_codegen():
        bound = cpu_bind(_kernel(fn), (x,))
        code = bound.to_code(_one_row_thread_config(bound, loop_order))
    assert _launch_block(code) == block, code
    assert _combined_axes(code, block) == combines, code
    run = execute_thread_program(code, (x,))
    total, words = run.result
    expected = x.sum((1, 2))
    stored = _stored_values(run, total)
    assert stored == [{value} for value in expected.tolist()], stored
    torch.testing.assert_close(
        words,
        x[..., None] * expected[:, None, None, None] + torch.arange(4.0),
        rtol=0,
        atol=0,
    )


@pytest.mark.cpu_only
def test_a_size_one_dim_after_a_full_slice_sum_leaves_the_lane_axis() -> None:
    """Rows on one thread, ``(slice, sub, word)`` on the launch's ``(4, 4, 4)``: the full slice is a warp reduction over 4 lanes, then the size-1 dim ahead of ``sub`` leaves ``sub``'s axis to the second sum, XOR 8, 4, and every thread stores its row's sum (the second sum was a shared-memory sum over the word threads)."""
    x = torch.randint(-8, 9, (13, 4, 4), generator=torch.Generator().manual_seed(0)).to(
        torch.float32
    )
    with _cpu_codegen():
        bound = cpu_bind(_kernel(_slice_and_lane_sums_beside_word_lanes), (x,))
        code = bound.to_code(_one_row_thread_config(bound, [0, 1, 2]))
    block = _launch_block(code)
    assert block == (4, 4, 4), code
    assert "cute.arch.warp_reduction_sum(" in code, code
    assert _combined_axes(code, block) == [(1, 2)], code
    run = execute_thread_program(code, (x,))
    total, words = run.result
    expected = x.sum((1, 2))
    stored = _stored_values(run, total)
    assert stored == [{value} for value in expected.tolist()], stored
    torch.testing.assert_close(
        words,
        x[..., None] * expected[:, None, None, None] + torch.arange(4.0),
        rtol=0,
        atol=0,
    )


@pytest.mark.cpu_only
def test_a_dim_matching_the_reduced_lanes_extent_leaves_their_axis() -> None:
    """Rows on one thread, ``total``'s full slice of 4, ``sub`` and ``word`` on the launch's ``(4, 4, 4)``: an expanded dim of 4, ahead of the reduced ``sub`` dim, matches ``sub``'s axis by its extent but takes another, the sum is XOR 8, 4 over ``sub``, and every thread stores its row's sum (the expanded dim took ``sub``'s axis, and ``sub`` fell to the word axis)."""
    x = torch.randint(-8, 9, (13, 4), generator=torch.Generator().manual_seed(0)).to(
        torch.float32
    )
    with _cpu_codegen():
        bound = cpu_bind(_kernel(_expanded_row_sums_beside_word_lanes), (x,))
        code = bound.to_code(_one_row_thread_config(bound, [0, 1, 2]))
    block = _launch_block(code)
    assert block == (4, 4, 4), code
    assert _combined_axes(code, block) == [(1, 2)], code
    run = execute_thread_program(code, (x,))
    total, words = run.result
    expected = x.sum(1)[:, None].expand(-1, 4)
    stored = _stored_values(run, total)
    assert stored == [{value} for value in expected.reshape(-1).tolist()], stored
    torch.testing.assert_close(
        words, x[..., None] * 2.0 + torch.arange(4.0), rtol=0, atol=0
    )


_COLLECTIVE_PROGRAM = """
def _kernel(x, out):
    lane = cutlass.Int32(cute.arch.thread_idx()[0])
    value = (x.iterator + lane).load()
    (out.iterator + lane).store(cutlass.Float32({call}))

def collective(x):
    out = torch.empty_like(x)
    _default_cute_launcher(_kernel, (1,), x, out, block=({threads}, 1, 1))
    return out
"""


def _run_collective(call: str, threads: int) -> torch.Tensor:
    x = torch.arange(float(threads))
    program = _COLLECTIVE_PROGRAM.format(call=call, threads=threads)
    return execute_thread_program(program, (x,)).result


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("call", "threads", "pre", "span"),
    [
        (
            "_cute_grouped_reduce_warp(value, 'sum', 0.0, lane, pre=2, group_span=4)",
            8,
            2,
            4,
        ),
        ("cute.arch.warp_reduction_sum(value, threads_in_group=4)", 8, 1, 4),
        (
            (
                "_cute_grouped_reduce_shared_two_stage(value, 'sum', 0.0, lane, "
                "lane % 64, lane % 64 % 2, pre=2, group_span=64, group_count=2)"
            ),
            128,
            2,
            64,
        ),
        (
            (
                "_cute_grouped_reduce_shared_tree(value, 'sum', 0.0, lane, "
                "lane % 6, lane % 6 % 2, pre=2, group_span=6, num_threads=12, "
                "group_count=2)"
            ),
            12,
            2,
            6,
        ),
    ],
    ids=["warp", "warp-reduction", "two-stage", "tree"],
)
def test_the_thread_model_combines_a_group_of_lanes(
    call: str, threads: int, pre: int, span: int
) -> None:
    """Each lane receives the sum of the lanes of its ``span``-lane group that share its residue modulo ``pre``."""
    expected = [
        float(
            sum(
                other
                for other in range(threads)
                if other // span == lane // span and other % pre == lane % pre
            )
        )
        for lane in range(threads)
    ]
    assert _run_collective(call, threads).tolist() == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("call", "threads", "message"),
    [
        (
            "_cute_grouped_reduce_warp(value, 'sum', 0.0, lane, pre=1, group_span=3)",
            6,
            "group_span=3",
        ),
        ("cute.arch.warp_reduction_sum(value, threads_in_group=6)", 12, "6 lanes"),
        (
            (
                "_cute_grouped_reduce_shared_two_stage(value, 'sum', 0.0, lane, "
                "lane % 64, 0, pre=1, group_span=64, group_count=1)"
            ),
            128,
            "group_count=1",
        ),
        (
            (
                "_cute_grouped_reduce_shared_tree(value, 'sum', 0.0, lane, "
                "lane % 3, 0, pre=1, group_span=3, num_threads=3, group_count=2)"
            ),
            6,
            "num_threads=3",
        ),
        (
            "_cute_grouped_reduce_warp(value, 'prod', 1.0, lane, pre=1, group_span=4)",
            4,
            "'prod'",
        ),
    ],
    ids=["warp-of-3", "warp-reduction-of-6", "group-count", "tree-threads", "prod"],
)
def test_the_thread_model_refuses_a_group_the_device_combines_otherwise(
    call: str, threads: int, message: str
) -> None:
    """A butterfly over a span that is not a power of two pairs other lanes than the group's, a group or thread count short of the CTA's indexes past the shared slots, and the model has no product."""
    with pytest.raises(AssertionError, match=message):
        _run_collective(call, threads)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_row_sum_on_one_row_thread_matches_reference() -> None:
    """37 rows, two a CTA on one thread, the last tile masked."""
    x = torch.randn(37, 8, 4, device=DEVICE)
    bound = _kernel(_row_sums_beside_word_lanes).bind((x,))
    total, words = bound.compile_config(_one_row_thread_config(bound))(x)
    expected = x.sum((1, 2))
    torch.testing.assert_close(total, expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        words,
        x[..., None] * expected[:, None, None, None] + torch.arange(4.0, device=DEVICE),
        rtol=1e-4,
        atol=1e-4,
    )


def test_a_mean_in_a_masked_loop_without_an_end_variable_is_declined() -> None:
    """The row tile of 37 rows in blocks of 8 is masked, so ``mean(dim=0)`` divides by the tile's extent off the loop's end variable; without one the mean is declined instead of dividing by the block."""
    with _cpu_codegen():
        bound = cpu_bind(
            _kernel(_column_means_added, static_shapes=False), (torch.randn(37, 100),)
        )
        config = _config(bound, [8, 32], [1, 32])
        body = _kernel_body(bound.to_code(config))
        assert "- tile_offset_0" in body, body
        assert "_helion_inv_div" not in body, body
        bound = cpu_bind(
            _kernel(_column_means_added, static_shapes=False), (torch.randn(37, 100),)
        )
        with (
            patch("helion._compiler.tile_strategy.LoopDimInfo", _WithoutEndVariable),
            pytest.raises(exc.BackendUnsupported, match="without an end variable"),
        ):
            bound.to_code(config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_a_shared_sum_has_places_for_the_groups_of_a_later_range() -> None:
    # The kernel stopped with an illegal address.  ``test_cute_launch_thread_coverage.py``
    # checks the code.
    x = torch.arange(16, device=DEVICE).float()
    out, r = torch.empty(16, device=DEVICE), torch.empty(4, device=DEVICE)
    y = torch.zeros(4, 32, device=DEVICE)
    helion.kernel(
        sum_of_zeros_ahead_of_a_range, static_shapes=True, config=ONE_GROUP_CONFIG
    )(x, out, y, r)
    assert torch.equal(out, x)
    assert torch.equal(r, torch.full_like(r, 16.0))
