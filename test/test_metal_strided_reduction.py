"""CPU tests for the strided (column) reduction search seeds."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.metal import metal_jit
from helion._compiler.metal.strided_reduction_heuristic import (
    MetalStridedReductionHeuristic,
)
from helion._testing import skipUnlessBackends
from helion._testing.metal import heuristic_seeds
from helion._testing.metal import render_msl
from helion._testing.metal import two_column_sums
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True)
def column_mean(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    for cols in hl.tile(m):
        acc = hl.zeros([cols], dtype=torch.float32)
        for rows in hl.tile(n):
            acc = acc + x[rows, cols].float().sum(0)
        out[cols] = acc / n
    return out


@helion.kernel(backend="metal", static_shapes=True)
def batched_column_mean(x: torch.Tensor) -> torch.Tensor:
    b, n, m = x.shape
    out = torch.empty(b, m, dtype=torch.float32, device=x.device)
    for batch, cols in hl.tile([b, m]):
        acc = hl.zeros([batch, cols], dtype=torch.float32)
        for rows in hl.tile(n):
            acc = acc + x[batch, rows, cols].float().sum(1)
        out[batch, cols] = acc / n
    return out


@helion.kernel(backend="metal", static_shapes=True)
def row_sum(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        acc = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(n):
            acc = acc + x[rows, cols].float().sum(1)
        out[rows] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def gathered_column_sum(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    for cols in hl.tile(m):
        acc = hl.zeros([cols], dtype=torch.float32)
        for rows in hl.tile(n):
            acc = acc + x[idx[rows], cols].float().sum(0)
        out[cols] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def chunk_argmax_sums(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m], dtype=torch.int64, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.int64)
        for tile_n in hl.tile(n):
            acc = acc + torch.argmax(x[tile_m, tile_n], -1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="metal", static_shapes=False)
def dynamic_column_sum(x: torch.Tensor) -> torch.Tensor:
    n, m = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    for cols in hl.tile(m):
        acc = hl.zeros([cols], dtype=torch.float32)
        for rows in hl.tile(n):
            acc = acc + x[rows, cols].float().sum(0)
        out[cols] = acc
    return out


def _x(n: int = 8192, m: int = 144) -> torch.Tensor:
    # Uninitialized CPU allocations: rendering reads only tensor metadata.
    return torch.empty(n, m, dtype=torch.bfloat16)


def _batched() -> torch.Tensor:
    # Channels-last statistics: 64 images, 512 positions, 144 channels.
    return torch.empty(64, 512, 144, dtype=torch.bfloat16)


def test_column_reduction_seeds_thread_the_contiguous_axis() -> None:
    bound = batched_column_mean.bind((_batched(),))
    spec = bound.config_spec
    assert MetalStridedReductionHeuristic.name in spec.autotuner_heuristics
    # 144 channels: 32 threads fill 90% of 5 tiles; one image per
    # threadgroup; each thread walks its channel 64 rows per step.
    (seed,) = heuristic_seeds(MetalStridedReductionHeuristic, bound)
    assert spec.compiler_default_config == seed
    assert seed.num_threads == [1, 32, 1]
    assert seed.block_sizes == [1, 32, 64]
    assert seed.num_warps == 1
    msl = render_msl(batched_column_mean, (_batched(),), seed)
    assert "required_threads_per_threadgroup(32, 1, 1)" in msl
    assert "(offset_1 + tid[0])" in msl  # channels on the fastest lanes
    assert "helion_red::" not in msl  # each thread sums its own channel
    assert msl.count("for (int lane_") == 1
    # With no collective, its tile carry keeps its rounding error (Neumaier),
    # which joins the sum once, after the loop; bf16 terms keep plain lane
    # adds (FP32 ones are compensated too: test_every_sum_of_a_lane_pass...).
    lane = msl.index("for (int lane_")
    assert "lane_sum_err" not in msl
    assert "acc_err = (metal::isfinite(acc_next) ? (acc_err + acc_residual)" in msl
    assert lane < msl.index("acc = (acc + acc_err);") < msl.index("out[")


@helion.kernel(backend="metal", static_shapes=True)
def where_column_sum(x: torch.Tensor, out: torch.Tensor) -> None:
    b, n, m = x.shape
    for batch, cols in hl.tile([b, m]):
        acc = hl.zeros([batch, cols], dtype=torch.float32)
        for rows in hl.tile(n):
            v = x[batch, rows, cols].float()
            acc = acc + torch.where(v > 0, v, -v).sum(1)
        out[batch, cols] = acc


def test_selects_of_bf16_terms_keep_plain_lane_adds() -> None:
    # ``torch.where`` casts its arms to ``decltype(b + c)``: still a select
    # of bf16 values, so only the tile carry is compensated.
    args = (_batched(), torch.empty(64, 144))
    (seed,) = heuristic_seeds(
        MetalStridedReductionHeuristic, where_column_sum.bind(args)
    )
    msl = render_msl(where_column_sum, args, seed)
    assert "decltype" in msl
    assert "lane_sum_err" not in msl
    assert "acc_err" in msl


def test_fast_math_private_column_sums_keep_plain_addition() -> None:
    bound = batched_column_mean.bind((_batched(),))
    (seed,) = heuristic_seeds(MetalStridedReductionHeuristic, bound)
    fast = helion.kernel(
        batched_column_mean.fn, backend="metal", static_shapes=True, fast_math=True
    )
    assert "_err" not in render_msl(fast, (_batched(),), seed)


def _two_column_sums_args() -> tuple[torch.Tensor, ...]:
    args = (torch.empty(64, 2048), torch.empty(64, 2048))
    return (*args, torch.empty(2048), torch.empty(2048))


def test_every_sum_of_a_lane_pass_is_compensated() -> None:
    # Both folds share one lane loop; each gets its error and its carry.
    args = _two_column_sums_args()
    bound = two_column_sums.bind(args)
    (seed,) = heuristic_seeds(MetalStridedReductionHeuristic, bound)
    msl = render_msl(two_column_sums, args, seed)
    assert msl.count("for (int lane_") == 1
    for acc, part in (("ax", "lane_sum"), ("ay", "lane_sum_1")):
        assert f"{part}_err = (metal::isfinite({part}_next)" in msl
        assert f"{acc}_err + ({acc}_residual + {part}_err)" in msl
        assert msl.index(f"{acc} = ({acc} + {acc}_err);") < msl.index("out_x[")


def test_the_plain_render_keeps_private_sums_plain() -> None:
    # When Apple's shader compiler refuses the compensated render, ``_plan``
    # launches one without compensated sums: for a kernel whose only sums are
    # private, that render must differ, its lanes and carries adding plainly.
    args = _two_column_sums_args()
    (seed,) = heuristic_seeds(
        MetalStridedReductionHeuristic, two_column_sums.bind(args)
    )
    generate = metal_jit._generate_msl_kernel
    with patch.object(
        metal_jit,
        "_generate_msl_kernel",
        side_effect=lambda *a, **kw: generate(*a, **(kw | {"compensate_sums": False})),
    ):
        plain = render_msl(two_column_sums, args, seed)
    assert "_err" in render_msl(two_column_sums, args, seed)
    assert "_err" not in plain
    assert plain.count("for (int lane_") == 1


@pytest.mark.parametrize(
    "kernel, args",
    [
        (row_sum, (_x(144, 8192),)),
        (gathered_column_sum, (_x(), torch.empty(8192, dtype=torch.int64))),
        (dynamic_column_sum, (_x(),)),
        # A transposed input leaves the reduced axis strided (64 groups of
        # 32 columns), but Metal refuses an indexed reduction's private lanes.
        (chunk_argmax_sums, (torch.empty(128, 2048).T,)),
    ],
)
def test_other_reductions_decline(kernel: helion.Kernel, args: tuple) -> None:
    bound = kernel.bind(args)
    assert (
        MetalStridedReductionHeuristic.name
        not in bound.config_spec.autotuner_heuristics
    )
    assert not heuristic_seeds(MetalStridedReductionHeuristic, bound)


def test_too_few_groups_decline() -> None:
    # 144 columns with no other grid axis: five threadgroups cannot
    # occupy the GPU, whatever the rows.
    bound = column_mean.bind((_x(),))
    assert not heuristic_seeds(MetalStridedReductionHeuristic, bound)


def test_column_steps_never_pass_int_max() -> None:
    # 2048 columns give 64 threadgroups; 64-row steps over 2**31 - 32 rows
    # would end at 2**31, so the seed takes 32-row steps.
    x = torch.empty(1, 2048).expand(2**31 - 32, 2048)
    (seed,) = heuristic_seeds(MetalStridedReductionHeuristic, column_mean.bind((x,)))
    assert seed.block_sizes == [32, 32]


@helion.kernel(backend="metal", static_shapes=True)
def split_column_partials(
    x: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    # Inductor's split column reduction, its constants inline as Inductor
    # writes them: 64-row chunks of 128 columns walked through a flattened
    # view, each row scaled by a per-row factor.
    for tile_y, tile_x in hl.tile([64, 128]):
        acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(64):
            row = tile_r.index + 64 * tile_y.index.reshape([tile_y, 1])
            v = hl.load(
                x,
                [
                    tile_x.index
                    + 128 * tile_r.index.reshape([tile_r, 1])
                    + 8192 * tile_y.index.reshape([tile_y, 1, 1])
                ],
            ).float()
            s = hl.load(scale, [row]).reshape([tile_y, tile_r, 1])
            acc = acc + torch.sum(v * s, -2)
        out[tile_y, tile_x] = acc


@helion.kernel(backend="metal", static_shapes=True)
def aliased_split_partials(
    x: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    # The split reduction read through a name for its argument.
    for tile_y, tile_x in hl.tile([64, 128]):
        acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
        xx = x
        for tile_r in hl.tile(64):
            row = tile_r.index + 64 * tile_y.index.reshape([tile_y, 1])
            v = hl.load(
                xx,
                [
                    tile_x.index
                    + 128 * tile_r.index.reshape([tile_r, 1])
                    + 8192 * tile_y.index.reshape([tile_y, 1, 1])
                ],
            ).float()
            s = hl.load(scale, [row]).reshape([tile_y, tile_r, 1])
            acc = acc + torch.sum(v * s, -2)
        out[tile_y, tile_x] = acc


@helion.kernel(backend="metal", static_shapes=True)
def wrapped_column_partials(x: torch.Tensor, out: torch.Tensor) -> None:
    # A modulo wraps the flattened row: the address is not affine.
    for tile_y, tile_x in hl.tile([64, 128]):
        acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(64):
            row = (
                tile_r.index.reshape([tile_r, 1])
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
            ) % 4000
            acc = acc + torch.sum(hl.load(x, [tile_x.index + 128 * row]).float(), -2)
        out[tile_y, tile_x] = acc


def _split_args() -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(64 * 64 * 128, dtype=torch.bfloat16),
        torch.empty(64 * 64),
        torch.empty(64, 128),
    )


def test_flattened_split_reduction_reads_its_affine_strides() -> None:
    # The address x + 128 r + 8192 y walks the columns with unit stride; the
    # per-row scale walks the rows with unit stride but is a small access.
    seeds = heuristic_seeds(
        MetalStridedReductionHeuristic, split_column_partials.bind(_split_args())
    )
    assert [(s.block_sizes, s.num_threads) for s in seeds] == [
        ([1, 32, 64], [1, 32, 1])
    ]
    msl = render_msl(split_column_partials, _split_args(), seeds[0])
    assert "helion_red::" not in msl


def test_wrapped_flattened_address_declines() -> None:
    x, _scale, out = _split_args()
    bound = wrapped_column_partials.bind((x, out))
    assert not heuristic_seeds(MetalStridedReductionHeuristic, bound)


@helion.kernel(backend="metal", static_shapes=True)
def scaled_batched_column_mean(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    b, n, m = x.shape
    out = torch.empty(b, m, dtype=torch.float32, device=x.device)
    for batch, cols in hl.tile([b, m]):
        acc = hl.zeros([batch, cols], dtype=torch.float32)
        for rows in hl.tile(n):
            acc = acc + x[batch, rows, cols].float().sum(1)
        out[batch, cols] = acc * scale[batch.begin]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def atomic_column_sum(x: torch.Tensor, out: torch.Tensor) -> None:
    n, m = x.shape
    for cols in hl.tile(m):
        acc = hl.zeros([cols], dtype=torch.float32)
        for rows in hl.tile(n):
            acc = acc + x[rows, cols].float().sum(0)
        hl.atomic_add(out, [cols], acc)


@helion.kernel(backend="metal", static_shapes=True)
def subscripted_split_partials(x: torch.Tensor, out: torch.Tensor) -> None:
    # The split reduction written by hand, its indices expanded by subscript.
    for tile_y, tile_x in hl.tile([64, 128]):
        acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(64):
            v = hl.load(
                x,
                [
                    tile_x.index[None, None, :]
                    + 128 * tile_r.index[None, :, None]
                    + 8192 * tile_y.index[:, None, None]
                ],
            ).float()
            acc = acc + torch.sum(v, -2)
        out[tile_y, tile_x] = acc


@helion.kernel(backend="metal", static_shapes=True)
def alpha_column_sum(x: torch.Tensor, out: torch.Tensor) -> None:
    # ``alpha=2`` doubles the column stride.
    for cols in hl.tile(2048):
        acc = hl.zeros([cols], dtype=torch.float32)
        for rows in hl.tile(1024):
            index = torch.add(4096 * rows.index.reshape([rows, 1]), cols.index, alpha=2)
            acc = acc + hl.load(x, [index]).float().sum(0)
        out[cols] = acc


@helion.kernel(backend="metal", static_shapes=True)
def cast_column_sum(x: torch.Tensor, out: torch.Tensor) -> None:
    # A bool cast maps every positive column to 1.
    for cols in hl.tile(2048):
        acc = hl.zeros([cols], dtype=torch.float32)
        for rows in hl.tile(1024):
            index = 2048 * rows.index.reshape([rows, 1]) + cols.index.bool().int()
            acc = acc + hl.load(x, [index]).float().sum(0)
        out[cols] = acc


@helion.kernel(backend="metal", static_shapes=True)
def narrowed_column_sum(x: torch.Tensor, out: torch.Tensor) -> None:
    # The int cast wraps (2**32 + 1) * row back to row: the row stride is 1.
    for cols in hl.tile(2048):
        acc = hl.zeros([cols], dtype=torch.float32)
        for rows in hl.tile(1024):
            row = ((2**32 + 1) * rows.index.long()).int().reshape([rows, 1])
            acc = acc + hl.load(x, [row + cols.index]).float().sum(0)
        out[cols] = acc


@helion.kernel(backend="metal", static_shapes=True)
def aliased_row_sum(x: torch.Tensor) -> torch.Tensor:
    # A row sum read through a name for its argument: still a row sum.
    m, n = x.shape
    out = torch.empty(m, dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        acc = hl.zeros([rows], dtype=torch.float32)
        xx = x
        for cols in hl.tile(n):
            acc = acc + xx[rows, cols].float().sum(1)
        out[rows] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def carried_column_sum(x: torch.Tensor, out: torch.Tensor) -> None:
    # The loop carries the base address and advances it: its start is not
    # its value in later iterations.
    for cols in hl.tile(2048):
        acc = hl.zeros([cols], dtype=torch.float32)
        base = cols.index + 0
        for rows in hl.tile(1024):
            index = base + 4 * rows.index.reshape([rows, 1])
            acc = acc + hl.load(x, [index]).float().sum(0)
            base = base + 1
        out[cols] = acc


def _flat() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty(4096 * 1024, dtype=torch.bfloat16), torch.empty(2048)


def _scaled_batched() -> tuple[torch.Tensor, ...]:
    return _batched(), torch.empty(64)


def _atomic() -> tuple[torch.Tensor, ...]:
    return torch.empty(512, 2048, dtype=torch.bfloat16), torch.empty(2048)


def _subscripted() -> tuple[torch.Tensor, ...]:
    x, _scale, out = _split_args()
    return x, out


@pytest.mark.parametrize(
    ("kernel", "args", "seed"),
    [
        # ``scale[batch.begin]`` is one value across the tile's lanes.
        (scaled_batched_column_mean, _scaled_batched, ([1, 32, 64], [1, 32, 1])),
        # An atomic's address is read like a store's.
        (atomic_column_sum, _atomic, ([32, 64], [32, 1])),
        # ``index[None, :]`` keeps the index's values.
        (subscripted_split_partials, _subscripted, ([1, 32, 64], [1, 32, 1])),
    ],
)
def test_other_affine_addresses_get_the_seed(
    kernel: helion.Kernel,
    args: Callable[[], tuple[torch.Tensor, ...]],
    seed: tuple[list[int], list[int]],
) -> None:
    seeds = heuristic_seeds(MetalStridedReductionHeuristic, kernel.bind(args()))
    assert [(s.block_sizes, s.num_threads) for s in seeds] == [seed]


def test_an_alias_reads_its_arguments_strides() -> None:
    # ``xx = x`` reads x itself: contiguous it gets the seed; every other
    # element (stride 2) it does not, as without the alias.
    bound = aliased_split_partials.bind(_split_args())
    assert [
        (s.block_sizes, s.num_threads)
        for s in heuristic_seeds(MetalStridedReductionHeuristic, bound)
    ] == [([1, 32, 64], [1, 32, 1])]
    x, scale, out = _split_args()
    strided = torch.empty(2 * x.numel(), dtype=x.dtype)[::2]
    for kernel in (aliased_split_partials, split_column_partials):
        bound = kernel.bind((strided, scale, out))
        assert not heuristic_seeds(MetalStridedReductionHeuristic, bound)


def test_an_aliased_argument_is_still_read() -> None:
    # The load reads ``_new_var(x)``: it is x's access, a row reduction's.
    x = torch.empty(2048, 4096, dtype=torch.bfloat16)
    assert not heuristic_seeds(
        MetalStridedReductionHeuristic, aliased_row_sum.bind((x,))
    )


@pytest.mark.parametrize(
    "kernel",
    [alpha_column_sum, cast_column_sum, narrowed_column_sum, carried_column_sum],
)
def test_addresses_that_only_look_affine_decline(kernel: helion.Kernel) -> None:
    assert not heuristic_seeds(MetalStridedReductionHeuristic, kernel.bind(_flat()))
