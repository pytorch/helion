"""Seed of ``CuteTransposedSlabReductionHeuristic``: a thread per column for a
column reduction that stores its slab transposed, appended behind the
kernel's other seeds as the compiler's pick, and no seed for the other
strided reductions or for a grid that leaves the device idle."""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from helion._compiler.cute.autotune.heuristics.cute import CuteStridedReductionHeuristic
from helion._compiler.cute.autotune.heuristics.cute_strided_launch_bound import (
    CuteStridedLaunchBoundHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_transposed_slab_reduction import (
    CuteTransposedSlabReductionHeuristic,
)
from helion._testing import cpu_render_target
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel

cutlass = pytest.importorskip("cutlass")

NAME = CuteTransposedSlabReductionHeuristic.name
# The SMs of the device the kernels are bound for unless a test names
# another count: one, to which the eight CTAs of 256 columns are a grid the
# seed takes (``MIN_CTAS_PER_SM``).
NUM_SM = 1


@pytest.fixture(autouse=True)
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448, num_sm=NUM_SM):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_transpose_column_sum(
    x: torch.Tensor, copy: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """A column sum whose body stores the slab as it is loaded and
    transposed."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        copy[:, tile_c] = slab.to(copy.dtype)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transpose_column_sum(x: torch.Tensor, copy_t: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_column_sum(x: torch.Tensor, copy: torch.Tensor) -> torch.Tensor:
    """A column sum whose body stores the slab as it is loaded."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        copy[:, tile_c] = slab.to(copy.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_transpose_column_sum(x: torch.Tensor, copy_t: torch.Tensor) -> torch.Tensor:
    """The transposed store under an ``extra_mask``."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        rows = slab.permute(1, 0)
        hl.store(
            copy_t, [tile_c, slice(None)], rows.to(copy_t.dtype), extra_mask=rows > 0
        )
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_copy_transpose_column_sum(
    x: torch.Tensor, copy: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """The untransposed store under an ``extra_mask``."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        hl.store(copy, [slice(None), tile_c], slab.to(copy.dtype), extra_mask=slab > 0)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_copy_transpose_column_sum(
    x: torch.Tensor, copy: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """The slab added to an untransposed tensor atomically."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        hl.atomic_add(copy, [slice(None), tile_c], slab.to(copy.dtype))
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_load_transpose_column_sum(
    x: torch.Tensor, keep: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """The slab loaded under an ``extra_mask``."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = hl.load(x, [slice(None), tile_c], extra_mask=keep[tile_c] > 0)
        slab = slab.to(torch.float32)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_operand_column_sum(
    x: torch.Tensor, y_t: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """A second slab operand loaded the transposed way."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32) + y_t[tile_c, :].permute(1, 0)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _broadcast_operand_column_sum(
    x: torch.Tensor, bias: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """A second operand of one row, broadcast along the reduction."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32) + bias[:, tile_c].to(torch.float32)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bounded_transpose_column_sum(
    x: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """The transposed store through a slice with bounds."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        copy_t[tile_c, 0 : x.size(0)] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _unit_dim_transpose_column_sum(
    x: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """The transposed store with an integer index of a unit dim ahead of the
    rows."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        copy_t[tile_c, 0, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _column_major_transpose_column_sum(
    x: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """The transposed store into a column-major view: the rows ahead of the
    tile in the subscript, as the load has them, and on the stride-1 dim."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        copy_t[:, tile_c] = slab.to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transpose_column_argmax(x: torch.Tensor, copy_t: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=torch.int64, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.argmax(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_transpose_column_sum(
    x: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """The transposed store with a second grid axis in every subscript."""
    batch, _, columns = x.shape
    out = torch.empty([batch, columns], dtype=torch.float32, device=x.device)
    for tile_n, tile_c in hl.tile([batch, columns]):
        slab = x[tile_n, :, tile_c].to(torch.float32)
        copy_t[tile_n, tile_c, :] = slab.permute(0, 2, 1).to(copy_t.dtype)
        out[tile_n, tile_c] = torch.sum(slab, dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeated_transpose_column_sum(
    x: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    """The transposed store under a second grid axis that no access indexes
    (every tile of it computes and stores the same)."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for _tile_n, tile_c in hl.tile([2, x.size(1)]):
        slab = x[:, tile_c].to(torch.float32)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transpose_column_sum_and_scale(
    x: torch.Tensor, copy_t: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The transposed slab store and a second grid loop on its registered
    block size."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    scaled = torch.empty([y.size(0)], dtype=torch.float32, device=x.device)
    block = hl.register_block_size(1, 128)
    for tile_c in hl.tile(x.size(1), block_size=block):
        slab = x[:, tile_c]
        copy_t[tile_c, :] = slab.transpose(0, 1)
        out[tile_c] = torch.sum(slab.to(torch.float32), dim=0)
    for tile_y in hl.tile(y.size(0), block_size=block):
        scaled[tile_y] = y[tile_y] * 2.0
    return out, scaled


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gathered_transpose_column_sum(
    x: torch.Tensor, copy_t: torch.Tensor, table: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """The transposed store beside a gather: a load no tile index addresses."""
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0) + table[index[tile_c]]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_row_sum(x: torch.Tensor, copy: torch.Tensor) -> torch.Tensor:
    """A row sum that stores its rows: the reduction along the stride-1 dim
    of everything."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(x.size(0)):
        rows = x[tile_r, :].to(torch.float32)
        copy[tile_r, :] = rows.to(copy.dtype)
        out[tile_r] = torch.sum(rows, dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _dynamic_transpose_column_sum(
    x: torch.Tensor, copy_t: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _transpose_into_a_view(x: torch.Tensor, buffer: torch.Tensor) -> torch.Tensor:
    """The transposed slab stored to a view that the wrapper takes of
    ``buffer`` at a storage offset of its own choosing."""
    copy_t = buffer.as_strided((x.size(1), x.size(0)), (x.size(0), 1), 1)
    out = torch.empty([x.size(1)], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(x.size(1)):
        slab = x[:, tile_c].to(torch.float32)
        copy_t[tile_c, :] = slab.permute(1, 0).to(copy_t.dtype)
        out[tile_c] = torch.sum(slab, dim=0)
    return out


@functools.cache
def _bound(
    kernel: helion.Kernel,
    rows: int = 2048,
    columns: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    store_dtype: torch.dtype | None = None,
    row_stride: int | None = None,
    first_row: int = 0,
    num_sm: int = NUM_SM,
) -> BoundKernel:
    """``kernel`` bound on CPU for a device of ``num_sm`` SMs, once per
    module, to a ``[rows, columns]`` input of ``dtype`` and the outputs it
    takes: a copy of that shape, a transposed ``[columns, rows]`` one of
    ``store_dtype`` (``dtype`` by default), or both.  With ``row_stride``
    the transposed output is the elements from ``first_row`` on of rows that
    long: a view with that row stride whose base pointer is ``first_row``
    elements past the 64-byte alignment of its allocation."""
    store_dtype = store_dtype or dtype
    x = torch.empty(rows, columns, dtype=dtype)
    copy = torch.empty(rows, columns, dtype=store_dtype)
    copy_t = torch.empty(columns, row_stride or rows, dtype=store_dtype)[
        :, first_row : first_row + rows
    ]
    args: tuple[object, ...]
    if kernel in (
        _copy_transpose_column_sum,
        _masked_copy_transpose_column_sum,
        _atomic_copy_transpose_column_sum,
    ):
        args = (x, copy, copy_t)
    elif kernel is _masked_load_transpose_column_sum:
        args = (x, torch.empty(columns), copy_t)
    elif kernel in (_copy_column_sum, _copy_row_sum):
        args = (x, copy)
    elif kernel is _transposed_operand_column_sum:
        args = (x, torch.empty(columns, rows, dtype=dtype), copy_t)
    elif kernel is _broadcast_operand_column_sum:
        args = (x, torch.empty(1, columns, dtype=dtype), copy_t)
    elif kernel is _batched_transpose_column_sum:
        args = (
            torch.empty(4, rows, columns, dtype=dtype),
            torch.empty(4, columns, rows, dtype=store_dtype),
        )
    elif kernel is _gathered_transpose_column_sum:
        args = (x, copy_t, torch.empty(16), torch.zeros(columns, dtype=torch.int64))
    else:
        args = (x, copy_t)
    return cpu_bind(kernel, args, num_sm=num_sm)


def _shapes(
    bound: BoundKernel, num_sm: int = NUM_SM
) -> list[tuple[int, int, int, int, int, int]]:
    """Each seed of the heuristic for ``bound`` (bound for ``num_sm`` SMs) as
    ``(columns per CTA, tile threads, reduction threads, elements per vector
    along the reduction, rows per chunk, lane unroll)``: the tail of the
    kernel's seed list."""
    spec = bound.config_spec
    with bound.env, patch_target_facts(num_sm=num_sm):
        seeds = CuteTransposedSlabReductionHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    kept = len(spec.compiler_seed_configs) - len(seeds)
    assert spec.compiler_seed_configs[kept:] == seeds
    (tile,) = spec.block_sizes.valid_block_ids()
    (reduction,) = spec.reduction_loops.valid_block_ids()
    return [
        (
            seed.config["block_sizes"][0],
            spec.num_threads.config_get(seed.config["num_threads"], tile),
            spec.num_threads.config_get(seed.config["num_threads"], reduction),
            spec.cute_vector_widths.config_get(
                seed.config["cute_vector_widths"], reduction
            ),
            seed.config["reduction_loops"][0],
            seed.config["cute_lane_unroll"],
        )
        for seed in seeds
    ]


def _check_seed(
    bound: BoundKernel,
    expected: tuple[int, int, int, int, int, int],
    num_sm: int = NUM_SM,
) -> None:
    """``bound`` (bound for ``num_sm`` SMs) has the heuristic's one seed, of
    the shape ``expected``, at the end of its seed list and as its one lead
    seed."""
    spec = bound.config_spec
    assert _shapes(bound, num_sm) == [expected]
    assert NAME in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == [spec.compiler_seed_configs[-1]]


def _check_no_seed(bound: BoundKernel, num_sm: int = NUM_SM) -> None:
    """No seed of the heuristic, and no lead seed but the bounded twins of
    ``CuteStridedLaunchBoundHeuristic`` (a slab with a second grid axis has
    them)."""
    spec = bound.config_spec
    with bound.env, patch_target_facts(num_sm=num_sm):
        assert not CuteTransposedSlabReductionHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
        bounded = CuteStridedLaunchBoundHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert NAME not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == bounded


@pytest.mark.parametrize(
    ("kernel", "columns", "dtype", "expected"),
    [
        # A warp of columns per CTA with a thread each, one reduction thread,
        # 32 bytes of the transposed rows per vector and four vectors' loads
        # (64 of them) ahead of the first store.
        (_copy_transpose_column_sum, 256, torch.bfloat16, (32, 32, 1, 16, 1024, 4)),
        (_transpose_column_sum, 256, torch.bfloat16, (32, 32, 1, 16, 1024, 4)),
        (_transpose_column_sum, 256, torch.float16, (32, 32, 1, 16, 1024, 4)),
        # Columns no packet divides, which the strided reduction's seeds
        # leave out: the transposed rows keep theirs.
        (_transpose_column_sum, 257, torch.bfloat16, (32, 32, 1, 16, 1024, 4)),
    ],
    ids=["copy_and_transpose", "transpose", "fp16", "odd_columns"],
)
def test_a_transposed_slab_store_gets_a_thread_per_column(
    kernel: helion.Kernel,
    columns: int,
    dtype: torch.dtype,
    expected: tuple[int, int, int, int, int, int],
) -> None:
    _check_seed(_bound(kernel, columns=columns, dtype=dtype), expected)


@pytest.mark.parametrize("elements", [1536, 512], ids=["same_extent", "other_extent"])
def test_a_second_grid_loop_on_the_block_size_gets_no_seed(elements: int) -> None:
    """Two grid loops on one registered block size are one tile-loop path
    and one block size.  Of one extent they are two tiled roots, which was
    not measured; of two the block size has no extent at all, and the
    kernel binds as it does without the heuristic."""
    x = torch.empty(4096, 1536, dtype=torch.bfloat16)
    copy_t = torch.empty(1536, 4096, dtype=torch.bfloat16)
    bound = cpu_bind(
        _transpose_column_sum_and_scale,
        (x, copy_t, torch.empty(elements)),
        num_sm=NUM_SM,
    )
    assert len(bound.host_function.device_ir.root_ids) == 2
    assert len(bound.config_spec.block_sizes) == 1
    _check_no_seed(bound)


def test_odd_columns_leave_the_strided_reduction_without_seeds() -> None:
    """What the heuristic is for: 257 columns take no packet along the tile,
    so the strided reduction seeds nothing, and with 256 it seeds its sunk
    packets beside this seed.  Of the families that fire for the kernel,
    this one alone brings the SM count; its structure keys the binding on
    the count as well, whatever fires
    (``CuteStridedReductionHeuristic.register_facts``)."""
    odd = _bound(_transpose_column_sum, columns=257).config_spec
    even = _bound(_transpose_column_sum, columns=256).config_spec
    assert CuteStridedReductionHeuristic.name not in odd.autotuner_heuristics
    assert CuteStridedReductionHeuristic.name in even.autotuner_heuristics
    others = [name for name in odd.autotuner_heuristics if name != NAME]
    assert "device_num_sm" not in compiler_seed_specialization_facts("cute", others)
    assert "device_num_sm" in compiler_seed_specialization_facts(
        "cute", odd.autotuner_heuristics
    )


@pytest.mark.parametrize(
    ("columns", "num_sm", "seeded"),
    [
        # Eight CTAs of a warp of columns each on one SM,
        (256, 1, True),
        # the last of them one column wide;
        (225, 1, True),
        # seven are too few.
        (224, 1, False),
        # Two SMs take sixteen,
        (256, 2, False),
        (512, 2, True),
        # and a B200's 148 SMs 1184.
        (256, 148, False),
    ],
)
def test_a_grid_of_fewer_ctas_than_eight_per_sm_gets_no_seed(
    columns: int, num_sm: int, seeded: bool
) -> None:
    """The layout's threads are the columns: a grid of fewer warps of them
    than ``MIN_CTAS_PER_SM`` per SM keeps its seeds."""
    assert CuteTransposedSlabReductionHeuristic.MIN_CTAS_PER_SM == 8
    bound = _bound(_transpose_column_sum, columns=columns, num_sm=num_sm)
    if seeded:
        _check_seed(bound, (32, 32, 1, 16, 1024, 4), num_sm)
    else:
        _check_no_seed(bound, num_sm)


@pytest.mark.parametrize(
    ("rows", "row_stride", "first_row", "expected"),
    [
        # Transposed rows of 2056 elements are 16-byte aligned: 8 elements a
        # vector, and eight vectors' loads first.
        (2056, None, 0, (32, 32, 1, 8, 1024, 8)),
        # Stored 2064 elements apart they are 32-byte aligned, and no vector
        # of 16 elements divides the 2056 rows of the reduction.
        (2056, 2064, 0, (32, 32, 1, 8, 1024, 8)),
        # 2050 elements are 4-byte aligned: two elements a vector.
        (2050, None, 0, (32, 32, 1, 2, 1024, 16)),
        # An odd row length aligns no packet.
        (2049, None, 0, None),
        # A base pointer 16 bytes into a sector takes the 16-byte packet,
        (2048, 2080, 8, (32, 32, 1, 8, 1024, 8)),
        # and one 2 bytes in no packet.
        (2048, 2080, 1, None),
        # A reduction of one chunk or less is not rolled in whole chunks.
        (1024, None, 0, None),
    ],
)
def test_the_vector_is_the_packet_the_transposed_rows_align(
    rows: int,
    row_stride: int | None,
    first_row: int,
    expected: tuple[int, int, int, int, int, int] | None,
) -> None:
    bound = _bound(
        _transpose_column_sum, rows=rows, row_stride=row_stride, first_row=first_row
    )
    if expected is None:
        _check_no_seed(bound)
    else:
        _check_seed(bound, expected)


@pytest.mark.parametrize(
    ("kernel", "shape", "permutation", "expected"),
    [
        # Behind a unit dim with a stride of its own (strides 2048, 2048, 1)
        # the rows are the last index on the tensor's one stride-1 dim.
        (
            _unit_dim_transpose_column_sum,
            (256, 1, 2048),
            (0, 1, 2),
            (32, 32, 1, 16, 1024, 4),
        ),
        # Behind a unit dim of stride 1 (strides 2048, 1, 1) they are not:
        # the lowering takes the tensor's first stride-1 dim for the lanes
        # and stores the rows an element at a time.
        (_unit_dim_transpose_column_sum, (256, 2048, 1), (0, 2, 1), None),
        # Nor ahead of the tile in a column-major view (strides 1, 2048):
        # those rows are stored as packets too, but the layout was not
        # measured on them.
        (_column_major_transpose_column_sum, (256, 2048), (1, 0), None),
    ],
    ids=["strided_unit_dim", "unit_dim", "column_major"],
)
def test_the_transposed_rows_are_the_last_index_on_the_one_stride_1_dim(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    permutation: tuple[int, ...],
    expected: tuple[int, int, int, int, int, int] | None,
) -> None:
    """The form of a transposed store that the layout was measured on,
    whose rows the seed renders as one packet store; a kernel that stores
    them in another form keeps its seeds."""
    x = torch.empty(2048, 256, dtype=torch.bfloat16)
    copy_t = torch.empty(shape, dtype=torch.bfloat16).permute(permutation)
    bound = cpu_bind(kernel, (x, copy_t), num_sm=NUM_SM)
    if expected is None:
        _check_no_seed(bound)
        return
    _check_seed(bound, expected)
    spec = bound.config_spec
    (lead,) = spec.autotuner_lead_seeds
    code = bound.to_code(spec.normalized_config(lead))
    assert code.count("_cute_store_u16_vec(copy_t.iterator") == 1, code
    assert not re.search(r"\(copy_t\.iterator[^\n]*\)\.store\(", code), code


def test_the_seed_follows_every_other_seed_and_keeps_the_default() -> None:
    """The kernel's other seeds, in their order, and the config it runs with
    untuned are what they are without the heuristic."""
    with patch.object(
        CuteTransposedSlabReductionHeuristic, "get_seed_configs", return_value=[]
    ):
        control = cpu_bind(
            _copy_transpose_column_sum,
            (
                torch.empty(2048, 256, dtype=torch.bfloat16),
                torch.empty(2048, 256, dtype=torch.bfloat16),
                torch.empty(256, 2048, dtype=torch.bfloat16),
            ),
            num_sm=NUM_SM,
        ).config_spec
    spec = _bound(_copy_transpose_column_sum).config_spec
    assert NAME not in control.autotuner_heuristics
    assert control.compiler_seed_configs
    assert control.autotuner_lead_seeds == []
    assert spec.compiler_seed_configs[:-1] == control.compiler_seed_configs
    assert spec.compiler_default_config == control.compiler_default_config
    assert spec.default_config() == control.default_config()
    assert spec._flat_fields().keys() == control._flat_fields().keys()
    assert [*control.autotuner_heuristics, NAME] == spec.autotuner_heuristics


# Sixteen cases, one for each reason the structure declines: no axis is a
# product.
@pytest.mark.parametrize(
    ("kernel", "dtype", "store_dtype"),
    [
        # Stores with the rows strided, as the load has them: the strided
        # reduction's seeds sink the tile's packets under them.
        (_copy_column_sum, torch.bfloat16, None),
        (_copy_row_sum, torch.bfloat16, None),
        # The lowering stores no packet under an ``extra_mask``.
        (_masked_transpose_column_sum, torch.bfloat16, None),
        # Not measured: a masked or atomic access of the slab beside the
        # transposed store,
        (_masked_copy_transpose_column_sum, torch.bfloat16, None),
        (_atomic_copy_transpose_column_sum, torch.bfloat16, None),
        (_masked_load_transpose_column_sum, torch.bfloat16, None),
        # slabs of other dtypes than two-byte floats (an fp32 slab, an fp32
        # or int32 transposed copy of a bf16 one),
        (_transpose_column_sum, torch.float32, None),
        (_transpose_column_sum, torch.bfloat16, torch.float32),
        (_transpose_column_sum, torch.bfloat16, torch.int32),
        # a second slab operand loaded the transposed way, one of a single
        # row, a transposed store through a slice with bounds, an argmax
        # (its chunk is a warp's rows), a second grid axis: one every
        # subscript has, and one no access indexes.
        (_transposed_operand_column_sum, torch.bfloat16, None),
        (_broadcast_operand_column_sum, torch.bfloat16, None),
        (_bounded_transpose_column_sum, torch.bfloat16, None),
        (_transpose_column_argmax, torch.bfloat16, None),
        (_batched_transpose_column_sum, torch.bfloat16, None),
        (_repeated_transpose_column_sum, torch.bfloat16, None),
        # A gather beside the slab leaves no single layout.
        (_gathered_transpose_column_sum, torch.bfloat16, None),
    ],
    ids=[
        "untransposed_store",
        "row_sum",
        "masked_store",
        "masked_copy",
        "atomic_copy",
        "masked_load",
        "fp32_slab",
        "fp32_store",
        "int32_store",
        "transposed_load",
        "broadcast_operand",
        "bounded_slice",
        "argmax",
        "batched_slab",
        "unindexed_grid_axis",
        "gather",
    ],
)
def test_other_reductions_get_no_seed(
    kernel: helion.Kernel, dtype: torch.dtype, store_dtype: torch.dtype | None
) -> None:
    _check_no_seed(_bound(kernel, dtype=dtype, store_dtype=store_dtype))


def test_dynamic_shapes_get_no_seed() -> None:
    """A kernel of dynamic shapes is no strided reduction to begin with (its
    strides are symbols)."""
    bound = _bound(_dynamic_transpose_column_sum)
    with bound.env:
        assert not CuteStridedReductionHeuristic.strided_reduction(
            bound.env, bound.host_function.device_ir
        )
    _check_no_seed(bound)


def test_the_lead_seed_renders_its_layout() -> None:
    """Thread axis 0 runs along the tile, a thread per column; each thread
    issues the loads of four 16-row vectors before the first of them stores,
    and stores every vector's transposed rows as one 32-byte packet beside
    the element stores of the untransposed copy."""
    bound = _bound(_copy_transpose_column_sum)
    spec = bound.config_spec
    (lead,) = spec.autotuner_lead_seeds
    code = bound.to_code(spec.normalized_config(lead))
    assert "block=(32, 1, 1)" in code
    assert re.search(r"offsets_0 = .*thread_idx\(\)\[0\]", code), code
    lanes = re.findall(
        r"for reduction_lane_\d_u in cutlass\.range_constexpr\((\d+)\)", code
    )
    vectors = re.findall(
        r"for reduction_vec_lane_\d in cutlass\.range_constexpr\((\d+)\)", code
    )
    # The load phase and the compute phase of the unrolled lanes.
    assert lanes == ["4", "4"], code
    assert vectors == ["16", "16"], code
    first_store = code.index(".store(")
    assert code.index("_lane_unroll_loads_0.append(load)") < first_store, code
    assert code.count("_cute_store_u16_vec(copy_t.iterator") == 1, code
    assert not re.search(r"\(copy_t\.iterator[^\n]*\)\.store\(", code), code
    assert len(re.findall(r"\(copy\.iterator[^\n]*\)\.store\(", code)) == 1, code


def test_a_transposed_store_into_a_wrapper_view_gets_no_seed() -> None:
    """The base proof places a view that the wrapper takes of an argument
    by the argument's stand-in, which starts its storage: 15 elements into
    its storage and one more for the view, the transposed rows read as 32
    bytes in and are 2 bytes into a packet (``KNOWN_GAPS.md``,
    cute-packet-base-proof-places-views-on-the-stand-in).  No other seed
    stores these rows as packets, so the kernel gets none from this family;
    the same rows in an argument of their own keep the seed."""
    x = torch.empty(2048, 256, dtype=torch.bfloat16)
    buffer = torch.empty(256 * 2048 + 16, dtype=torch.bfloat16)[15:]
    assert buffer.as_strided((256, 2048), (2048, 1), 1).data_ptr() % 32 == 2
    _check_no_seed(cpu_bind(_transpose_into_a_view, (x, buffer), num_sm=NUM_SM))
    _check_seed(_bound(_transpose_column_sum), (32, 32, 1, 16, 1024, 4))


@pytest.mark.parametrize(
    "order", [(2, 1), (1, 2)], ids=["more-sms-first", "fewer-first"]
)
def test_a_device_of_fewer_sms_binds_again_and_gets_the_seed(
    order: tuple[int, int],
) -> None:
    """257 columns are 9 CTAs: eight for the one SM of one device, not for
    the two of another.  No seed of another family keys this kernel on the
    count (an odd number of columns takes no packet); its structure does,
    with or without the seed (``register_facts``, and that of
    ``CuteStridedReductionHeuristic``), so in either order the second device
    binds for itself."""
    kernel = helion.kernel(
        _transpose_column_sum.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    args = (
        torch.empty(2048, 257, dtype=torch.bfloat16),
        torch.empty(257, 2048, dtype=torch.bfloat16),
    )
    bounds = {}
    for num_sm in order:
        # The CPU arguments stand for a device's: ``Kernel.bind`` keys them
        # on that device's SM count (a CPU tensor's key has none).
        with cpu_render_target(fake_device_sm_count=num_sm, num_sm=num_sm):
            bounds[num_sm] = kernel.bind(args)
    assert NAME not in bounds[2].config_spec.autotuner_heuristics
    assert NAME in bounds[1].config_spec.autotuner_heuristics
    for bound in bounds.values():
        assert "device_num_sm" in bound.env.compiler_fact_specialization_facts


def test_a_slab_keys_on_the_count_by_its_other_gates() -> None:
    """The key goes with every gate but the count's (``_seed``): a grid too
    small for the device is keyed; a slab whose transposed rows take no
    packet, one stored as it is loaded and one bound with the heuristics
    disabled, which no count seeds, are not."""
    unseeded = helion.kernel(
        _transpose_column_sum.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        disable_autotuner_heuristics=True,
    )
    args = (
        torch.empty(2048, 256, dtype=torch.bfloat16),
        torch.empty(256, 2048, dtype=torch.bfloat16),
    )
    for bound, keyed in (
        (_bound(_transpose_column_sum, num_sm=148), True),
        (_bound(_transpose_column_sum, rows=2049), False),
        (_bound(_copy_column_sum), False),
        (cpu_bind(unseeded, args, num_sm=148), False),
    ):
        assert NAME not in bound.config_spec.autotuner_heuristics
        with bound.env:
            facts = CuteTransposedSlabReductionHeuristic.register_facts(
                bound.env, bound.host_function.device_ir
            )
        assert facts == (frozenset({"device_num_sm"}) if keyed else frozenset())
