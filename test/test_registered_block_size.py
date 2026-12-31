"""CPU tests: a block that a kernel registers with one size,
``hl.register_block_size(1, 1)``, has that size in every config, also in one that names
another."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute"]),
    skipIfRefEagerMark("binds kernels and reads their configs"),
]


def _first_row_of_a_tile(
    x: torch.Tensor, out: torch.Tensor, size: hl.constexpr
) -> None:
    block = hl.register_block_size(size, size)
    for tile in hl.tile(x.size(0), block_size=block):
        # Only a tile of one row has no other rows.
        row = tile.begin
        out[row] = x[row, :].sum()


ROWS = 1
WIDTH = 32


def _first_row_of_a_tile_of_ROWS(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile in hl.tile(x.size(0), block_size=hl.register_block_size(ROWS, ROWS)):
        row = tile.begin
        out[row] = x[row, :].sum()


def _tiles(x: torch.Tensor, out: torch.Tensor, size: hl.constexpr) -> None:
    for tile in hl.tile(x.size(0), block_size=hl.register_block_size(size, size)):
        out[tile] = x[tile, :].sum(-1)


def _tiles_of_a_tensors_size(x: torch.Tensor, k: int) -> None:
    block = hl.register_block_size(x.size(0), x.size(0))
    for tile in hl.tile(x.size(0), block_size=block):
        x[tile] += 1


def _tiles_of_an_argument(x: torch.Tensor, k: int) -> None:
    for tile in hl.tile(x.size(0), block_size=hl.register_block_size(k, k)):
        x[tile] += 1


def _tiles_of_a_name(x: torch.Tensor, k: int) -> None:
    n = 32
    for tile in hl.tile(x.size(0), block_size=hl.register_block_size(n, n)):
        x[tile] += 1


def _one_call_for_a_constant_or_an_argument(x: torch.Tensor, k: int) -> None:
    sizes = WIDTH, k, k
    for _ in hl.grid(1):
        for step in hl.static_range(1, 3):
            # The call is typed with ``WIDTH``, and each step asks for ``k``.
            n = sizes[step]
            block = hl.register_block_size(n, n)
            for tile in hl.tile(x.size(0), block_size=block):
                x[tile] += 1


def _one_call_in_a_nested_function(x: torch.Tensor, k: int) -> None:
    def register(WIDTH: int) -> int:
        return hl.register_block_size(WIDTH, WIDTH)

    for tile in hl.tile(x.size(0), block_size=register(32)):
        x[tile] += 1


def _registered_again(x: torch.Tensor, k: int) -> None:
    block = hl.register_block_size(64, 64)
    for tile in hl.tile(x.size(0), block_size=hl.register_block_size(block, block)):
        x[tile] += 1


def _tiles_of_a_converted_argument(x: torch.Tensor, k: int) -> None:
    int(k)
    for tile in hl.tile(x.size(0), block_size=hl.register_block_size(k, k)):
        x[tile] += 1


def _tiles_of_a_specialized_argument(x: torch.Tensor, k: int) -> None:
    hl.specialize(k)
    for tile in hl.tile(x.size(0), block_size=hl.register_block_size(k, k)):
        x[tile] += 1


def _at_most_the_rows(x: torch.Tensor, out: torch.Tensor) -> None:
    block = hl.register_block_size(x.size(0))
    for tile in hl.tile(x.size(0), block_size=block):
        out[tile] = x[tile, :].sum(-1)


def _between_two_values(x: torch.Tensor, out: torch.Tensor) -> None:
    bounds = (16, x.size(0))
    for tile in hl.tile(x.size(0), block_size=hl.register_block_size(*bounds)):
        out[tile] = x[tile, :].sum(-1)


def _at_least_16(x: torch.Tensor, out: torch.Tensor) -> None:
    block = hl.register_block_size(16, x.size(0))
    for tile in hl.tile(x.size(0), block_size=block):
        out[tile] = x[tile, :].sum(-1)


def _matmul(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, size: hl.constexpr
) -> None:
    fixed = hl.register_block_size(size, size)
    rows = hl.register_block_size(16, fixed)
    columns = hl.register_block_size(16, 16)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)], block_size=[rows, columns]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc


def _rows_and_columns(x: torch.Tensor, out: torch.Tensor) -> None:
    blocks = [hl.register_block_size(8, 8), hl.register_block_size(8, 8)]
    for tile, columns in hl.tile(x.shape, block_size=blocks):
        out[tile, columns] = x[tile, columns] * 2


def _bind(
    fn: Callable[..., None], *args: object, static_shapes: bool = True, **settings
) -> BoundKernel:
    kernel = helion.kernel(fn, static_shapes=static_shapes, **settings)
    with cpu_target() if kernel.settings.backend == "cute" else mock_cuda_unavailable():
        return kernel.bind(args)


def _block(bound: BoundKernel, size: int) -> int:
    """The first block size that `bound` runs for a config that names `size`."""
    default = bound.config_spec.default_config()
    named = helion.Config.from_dict(
        default.config | {"block_sizes": [size, *default.block_sizes[1:]]}
    )
    return bound.config_spec.normalized_config(named).block_sizes[0]


@pytest.mark.parametrize("size", [1, 32])
def test_every_config_has_the_registered_size(size: int) -> None:
    bound = _bind(_first_row_of_a_tile, torch.empty(256, 64), torch.empty(256), size)
    assert {_block(bound, named) for named in (1, 16, 32, 64, 128)} == {size}


def test_a_constant_of_the_module_is_one_size() -> None:
    args = torch.empty(256, 64), torch.empty(256)
    bound = _bind(_first_row_of_a_tile_of_ROWS, *args)
    assert {_block(bound, named) for named in (1, 16, 32, 64)} == {1}


def test_an_override_does_not_change_the_registered_size() -> None:
    args = torch.empty(256, 64), torch.empty(256), 1
    overrides = {"block_sizes": [4]}
    bound = _bind(_first_row_of_a_tile, *args, autotune_config_overrides=overrides)
    search = bound.config_spec.create_config_generation(overrides=overrides)
    _, config = search.default_flat_config_pair()
    assert config.block_sizes == [1]


@pytest.mark.parametrize("fn", [_at_least_16, _between_two_values])
@pytest.mark.parametrize("rows", [64, 16])
def test_a_range_bounds_the_search_alone(fn: Callable[..., None], rows: int) -> None:
    # Also where its ends meet: ``examples/nvfp4_gemv.py`` registers (16, groups) and
    # runs 16 groups in a block of 128, one thread for each.
    bound = _bind(fn, torch.empty(rows, 64), torch.empty(rows))
    assert bound.config_spec.block_sizes[0].registered_bounds == (16, rows)
    assert [_block(bound, named) for named in (1, 32, 128)] == [16, 32, 128]


def test_a_maximum_bounds_the_search_alone() -> None:
    # One row makes it 1.
    bound = _bind(_at_most_the_rows, torch.empty(1, 64), torch.empty(1))
    assert bound.config_spec.block_sizes[0].registered_bounds == (1, 1)
    assert _block(bound, 32) == 32


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(("threads", "fitted"), [(128, 64), (64, 32)])
def test_the_threads_fit_the_registered_size(threads: int, fitted: int) -> None:
    """A tile of 128 rows gets 64: with a row for each thread it has 64 threads then,
    and with two rows for each it has 32."""
    bound = _bind(_tiles, torch.empty(256, 64), torch.empty(256), 64)
    default = bound.config_spec.default_config().config
    assert len(default["block_sizes"]) == 1
    named = default | {"block_sizes": [128], "num_threads": [threads, 1]}
    config = bound.config_spec.normalized_config(helion.Config.from_dict(named))
    assert config.block_sizes == [64] and config.num_threads[0] == fitted


@skipUnlessBackends(["triton"])
def test_a_shorter_tile_has_no_warp_of_its_own_for_its_loads() -> None:
    """With tiles of 8 rows and 8 columns in place of 32 and 8, Triton's compiler fails
    beside loads through tensor descriptors. It fails so on main for a config that names
    8 rows."""
    with patch("helion.language.loops._supports_warp_specialize", lambda: True):
        bound = _bind(_rows_and_columns, torch.empty(96, 32), torch.empty(96, 32))
    default = bound.config_spec.default_config().config
    # Tiles of 4 rows are raised to the 8 of the block's range before that, as on main.
    for rows, specialized in ((4, [True]), (8, [True]), (32, [None])):
        named = default | {
            "block_sizes": [rows, 8],
            "pid_type": "persistent_blocked",
            "range_warp_specializes": [True],
            "num_warps": 8,
        }
        config = bound.config_spec.normalized_config(helion.Config.from_dict(named))
        assert config.block_sizes == [8, 8]
        assert config.config["range_warp_specializes"] == specialized


@pytest.mark.parametrize(
    ("fn", "size"),
    [
        (_tiles_of_a_tensors_size, 256),
        (_tiles_of_an_argument, 32),
        (_tiles_of_a_converted_argument, 32),
        (_tiles_of_a_specialized_argument, 32),
        (_tiles_of_a_name, 32),
        (_one_call_for_a_constant_or_an_argument, 32),
        (_one_call_in_a_nested_function, 32),
        (_registered_again, 64),
    ],
)
def test_any_other_call_bounds_the_search_alone(
    fn: Callable[..., None], size: int
) -> None:
    bound = _bind(fn, torch.empty(256), 32)
    (block,) = bound.config_spec.block_sizes
    assert block.registered_bounds == (size, size)
    assert [_block(bound, named) for named in (1, size, 2 * size)] == [
        size,
        size,
        2 * size,
    ]


def test_a_gradient_sees_the_tiles_that_the_forward_runs() -> None:
    """The config names a tile over all 8 values, whose cumsum has a gradient.  The
    forward runs two tiles, each with a cumsum of its own."""

    @helion.kernel(config=helion.Config(block_sizes=[8]))
    def scan(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0), block_size=hl.register_block_size(4, 4)):
            out[tile] = torch.cumsum(x[tile], dim=0)
        return out

    x = torch.ones(8)
    refusal = pytest.raises(helion.exc.AutodiffNotSupported, match="forward tiles")
    with cpu_target() if scan.settings.backend == "cute" else mock_cuda_unavailable():
        # A call of the forward, which needs a GPU, leaves its config there.
        scan.bind((x,))._config = scan.configs[0]
        with refusal:
            helion.experimental.backward(scan, x, x)


@skipUnlessBackends(["triton"])
def test_a_gradient_sees_the_tiles_of_a_forward_for_another_shape() -> None:
    """A dynamic kernel keeps the tiles of 8 values that it got for 8 values, also for
    16 of them, where a new binding of it has a tile of 16."""

    @helion.kernel(static_shapes=False, config=helion.Config(block_sizes=[8]))
    def scan(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        block = hl.register_block_size(x.size(0), x.size(0))
        for tile in hl.tile(x.size(0), block_size=block):
            out[tile] = torch.cumsum(x[tile], dim=0)
        return out

    x = torch.ones(16)
    refusal = pytest.raises(helion.exc.AutodiffNotSupported, match="forward tiles")
    with mock_cuda_unavailable():
        scan.bind((x[:8],))._config = scan.configs[0]
        with refusal:
            helion.experimental.backward(scan, x, x)


@pytest.mark.parametrize("size", [16, 64])
def test_a_matmul_keeps_its_own_tiles(size: int) -> None:
    # Its M is registered with one size, and then again as (16, fixed).
    a, b = torch.empty(256, 256), torch.empty(256, 256)
    bound = _bind(_matmul, a, b, torch.empty(256, 256), size)
    assert [_block(bound, named) for named in (16, 32, 64)] == [16, 32, 64]
