"""CPU tests: the seeds and the untuned config of a CuTe kernel keep to the range that the
kernel registered for a block."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only


def _first_row_of_a_tile(
    x: torch.Tensor, out: torch.Tensor, low: hl.constexpr, high: hl.constexpr
) -> None:
    for tile in hl.tile(x.size(0), block_size=hl.register_block_size(low, high)):
        # Only a tile of one row has no other rows.
        row = tile.begin
        out[row] = x[row, :].sum()


def _column_sums(
    x: torch.Tensor, out: torch.Tensor, low: hl.constexpr, high: hl.constexpr
) -> None:
    for tile in hl.tile(x.size(1), block_size=hl.register_block_size(low, high)):
        out[tile] = x[:, tile].sum(0)


def _row_sums_in_tiles(
    x: torch.Tensor, out: torch.Tensor, low: hl.constexpr, high: hl.constexpr
) -> None:
    for row in hl.tile(x.size(0)):
        total = hl.zeros([row], dtype=torch.float32)
        block = hl.register_block_size(low, high)
        for column in hl.tile(x.size(1), block_size=block):
            total = total + x[row, column].sum(-1)
        out[row] = total


def _row_sums_of_tiles_of_rows(
    x: torch.Tensor, out: torch.Tensor, low: hl.constexpr, high: hl.constexpr
) -> None:
    for row in hl.tile(x.size(0), block_size=hl.register_block_size(low, high)):
        total = hl.zeros([row], dtype=torch.float32)
        for column in hl.tile(x.size(1)):
            total = total + x[row, column].sum(-1)
        out[row] = total


def _transposed(
    x: torch.Tensor, out: torch.Tensor, low: hl.constexpr, high: hl.constexpr
) -> None:
    for row in hl.tile(x.size(0), block_size=hl.register_block_size(low, high)):
        for column in hl.tile(x.size(1)):
            out[column, row] = x[row, column].transpose(0, 1)


def _twice(
    x: torch.Tensor, out: torch.Tensor, low: hl.constexpr, high: hl.constexpr
) -> None:
    for tile in hl.tile(x.size(0), block_size=hl.register_block_size(low, high)):
        out[tile] = x[tile] * 2


def _largest_of_a_row(
    x: torch.Tensor, out: torch.Tensor, low: hl.constexpr, high: hl.constexpr
) -> None:
    for row in hl.tile(x.size(0)):
        best = hl.full([row], -(2**31), dtype=torch.int32)
        block = hl.register_block_size(low, high)
        for column in hl.tile(x.size(1), block_size=block):
            best = torch.maximum(best, x[row, column].amax(-1))
        out[row] = best


def _largest_of_a_row_in_tiles_of_128(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        best = hl.full([row], -(2**31), dtype=torch.int32)
        for column in hl.tile(x.size(1), block_size=128):
            best = torch.maximum(best, x[row, column].amax(-1))
        out[row] = best


def _own_configs(
    fn: Callable[..., None],
    x: torch.Tensor,
    out: torch.Tensor,
    low: int,
    high: int,
) -> tuple[list[helion.Config], list[int]]:
    """The untuned config of `fn`, which compiles, and each seed, and the size of the
    registered block in them."""
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    with cpu_target():
        bound = cpu_bind(kernel, (x, out, low, high))
        spec = bound.config_spec
        seeds = spec.create_config_generation().seed_flat_config_pairs()
        configs = [spec.default_config(), *(config for _, config in seeds)]
        bound.to_code(configs[0])
    (index,) = (
        index
        for index, block in enumerate(spec.block_sizes)
        if block.registered_bounds == (low, high)
    )
    return configs, [config.block_sizes[index] for config in configs]


# Heuristics that name a longer block: the register tile, the tile of one vector, several
# rows per CTA, a transposed store and 128 threads of a pointwise kernel.
@pytest.mark.parametrize(
    ("fn", "shape", "out"),
    [
        (_first_row_of_a_tile, (256, 64), (256,)),
        (_column_sums, (256, 64), (64,)),
        (_row_sums_in_tiles, (256, 64), (256,)),
        (_row_sums_of_tiles_of_rows, (256, 128), (256,)),
        (_transposed, (256, 64), (64, 256)),
        (_twice, (384_000,), (384_000,)),
    ],
)
def test_seeds_and_the_untuned_config_keep_to_a_registered_size(
    fn: Callable[..., None], shape: tuple[int, ...], out: tuple[int, ...]
) -> None:
    _, blocks = _own_configs(fn, torch.empty(shape), torch.empty(out), 1, 1)
    assert set(blocks) == {1}


@pytest.mark.parametrize(
    ("columns", "high", "tile"),
    [
        # (columns, vector threads, elements of a vector) of a tile
        (64, 64, (32, 8, 4)),
        (64, 8, (8, 2, 4)),
        (64, 2, (2, 1, 2)),
        # 16 columns do not divide 24.
        (24, 16, (8, 2, 4)),
    ],
)
def test_the_threads_of_a_shorter_block_keep_their_vectors(
    columns: int, high: int, tile: tuple[int, int, int]
) -> None:
    configs, blocks = _own_configs(
        _column_sums, torch.empty(256, columns), torch.empty(columns), 1, high
    )
    assert max(blocks) <= high
    untuned = configs[0]
    assert (
        untuned.block_sizes[0],
        untuned.num_threads[0],
        max(untuned.config["cute_vector_widths"]),
    ) == tile


def test_shapes_with_and_without_shorter_seeds_share_a_search_space() -> None:
    # autotune_multi() searches both shapes in one. An option is searched only where a
    # seed sets it: without the seeds whose tiles get shorter, 64 columns would have
    # fewer options than 24, whose tiles have 8 columns from the start.
    fingerprints = []
    with cpu_target():
        for columns in (24, 64):
            kernel = helion.kernel(_column_sums, backend="cute", static_shapes=True)
            bound = cpu_bind(
                kernel, (torch.empty(256, columns), torch.empty(columns), 1, 8)
            )
            fingerprints.append(bound.config_spec.structural_fingerprint())
    assert fingerprints[0] == fingerprints[1]


def test_the_witness_of_an_integer_reduction_keeps_to_the_range() -> None:
    """The option stays for each range, as ``autotune_multi()`` wants one search space
    for all its shapes.  In a tile of 8 or 32 columns it does not change the code."""
    kernel = helion.kernel(_largest_of_a_row, backend="cute", static_shapes=True)
    args = (
        torch.empty(256, 4096, dtype=torch.int32),
        torch.empty(256, dtype=torch.int32),
    )
    key = "cute_integer_loop_reduction"
    spaces = set()
    for low, high, tile in (
        (1, 256, 128),
        (1, 64, 64),
        (256, 256, 256),
        (2048, 4096, 2048),
        (1, 32, 32),
        (1, 8, 8),
    ):
        with cpu_target():
            bound = cpu_bind(kernel, (*args, low, high))
            spec = bound.config_spec
            (witness,) = (
                witness
                for group in spec.compiler_coverage_groups
                if group.key == key
                for witness in group.witnesses
            )
            off, on = (
                [
                    line
                    for line in bound.to_code(
                        helion.Config.from_dict(witness.carrier.config | {key: value})
                    ).splitlines()
                    if "source_hash" not in line
                ]
                for value in (False, True)
            )
        assert witness.carrier.block_sizes == [1, tile]
        assert witness.carrier.num_threads == [1, min(tile, 1024)]
        # A tile of 2,048 columns has two for each thread.
        assert (off != on) is (32 < tile <= 1024)
        spaces.add(spec.structural_fingerprint())
    assert len(spaces) == 1


def test_an_integer_reduction_over_fixed_tiles_binds() -> None:
    # A fixed tile has no block in the config.
    kernel = helion.kernel(_largest_of_a_row_in_tiles_of_128, backend="cute")
    args = (
        torch.empty(256, 4096, dtype=torch.int32),
        torch.empty(256, dtype=torch.int32),
    )
    with cpu_target():
        spec = cpu_bind(kernel, args).config_spec
    assert spec.cute_integer_loop_reduction_available and len(spec.block_sizes) == 1
