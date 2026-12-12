"""A nested ``hl.grid`` with a number step on the per-thread backends.

The block of an ``hl.grid`` is sized by its step, the stride between two
iterations.  Where the per-thread strategy runs such a block on fewer
threads than its size, it walked the rest of the size as lanes: the elements
between two iterations.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.autotune.heuristics.cute import CuteCollectiveMatmulHeuristic
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated code; reference mode makes none"),
]


def _rows_with_a_stepped_grid(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A grid with a number step inside a root tile."""
    for tile in hl.tile(x.size(0)):
        for j in hl.grid(0, 5, 2):
            out[tile, j] = x[tile, j]
    return out


def _rows_with_a_wide_step(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The same with a step above a block's 1024 threads."""
    for tile in hl.tile(x.size(0)):
        for j in hl.grid(0, 4001, 2000):
            out[tile, j] = x[tile, j]
    return out


def _a_stepped_grid_under_three_tile_dims(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A root tile that takes the launch's three thread axes."""
    for a, b, c in hl.tile([x.size(0), x.size(1), x.size(2)]):
        for j in hl.grid(0, 5, 2):
            out[a, b, c, j] = x[a, b, c, j]
    return out


def _a_descending_grid_under_three_tile_dims(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The same with a step below zero."""
    for a, b, c in hl.tile([x.size(0), x.size(1), x.size(2)]):
        for j in hl.grid(4, -1, -2):
            out[a, b, c, j] = x[a, b, c, j]
    return out


def _a_tile_inside_a_stepped_grid(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A tile nested inside the grid."""
    for tile in hl.tile(x.size(0)):
        for j in hl.grid(0, 4, 2):
            for inner in hl.tile(x.size(2)):
                out[tile, j, inner] = x[tile, j, inner]
    return out


def _a_grid_over_two_dims_with_steps(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A grid over two dims, each with a step."""
    for tile in hl.tile(x.size(0)):
        for j, k in hl.grid([0, 0], [4, 6], [2, 2]):
            out[tile, j, k] = x[tile, j, k]
    return out


def _columns(*columns: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """The elements of a last dim's ``columns``."""

    def stored(x: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(x, dtype=torch.bool)
        mask[..., list(columns)] = True
        return mask

    return stored


def _every_other_row(x: torch.Tensor) -> torch.Tensor:
    """The rows 0 and 2 of the second dim."""
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 0::2] = True
    return mask


def _every_other_of_two_dims(x: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 0::2, 0::2] = True
    return mask


def _cute_code(
    fn: object, args: tuple[torch.Tensor, ...], block_sizes: list[int]
) -> str:
    """``fn``'s CuTe code under ``block_sizes``, bound on the CPU."""
    config = helion.Config(block_sizes=block_sizes)
    kernel = helion.kernel(
        fn, backend="cute", autotune_effort="none", static_shapes=True, config=config
    )
    with mock_cuda_unavailable():
        return cpu_bind(kernel, args).to_code(config)


# A grid's block is sized by its step, the stride between two iterations.
# The planner gives the block one thread where the launch has no room for a
# thread axis of that size: a root tile of 1024 threads times a step of 2 is
# over a block's 1024, a step of 2000 is over it alone (also under a root of
# one thread), and three tile dims leave no thread axis.  The strategy walked
# a one-thread block's size as lanes: the columns between two iterations,
# and past a dim that ends at the grid's end outside the tensor.  The grid's
# thread walks no lanes.  A step below zero had none to walk.
@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    ("fn", "shape", "block_sizes", "stored", "grid_blocks", "launch"),
    [
        (
            _rows_with_a_stepped_grid,
            (12, 5),
            [1024],
            _columns(0, 2, 4),
            [1],
            "(1024, 1, 1)",
        ),
        (
            _rows_with_a_wide_step,
            (4, 4001),
            [4],
            _columns(0, 2000, 4000),
            [1],
            "(4, 1, 1)",
        ),
        (
            _rows_with_a_wide_step,
            (4, 4001),
            [1],
            _columns(0, 2000, 4000),
            [1],
            "(1, 1, 1)",
        ),
        (
            _a_stepped_grid_under_three_tile_dims,
            (2, 2, 2, 5),
            [2, 2, 2],
            _columns(0, 2, 4),
            [3],
            "(2, 2, 2)",
        ),
        (
            _a_descending_grid_under_three_tile_dims,
            (2, 2, 2, 5),
            [2, 2, 2],
            _columns(0, 2, 4),
            [3],
            "(2, 2, 2)",
        ),
        (
            _a_tile_inside_a_stepped_grid,
            (8, 4, 128),
            [8, 128],
            _every_other_row,
            [1],
            "(8, 1, 1)",
        ),
        (
            _a_grid_over_two_dims_with_steps,
            (12, 4, 6),
            [1024],
            _every_other_of_two_dims,
            [1, 2],
            "(1024, 1, 1)",
        ),
    ],
)
def test_a_cute_stepped_grid_on_one_thread_walks_no_lanes(
    fn: object,
    shape: tuple[int, ...],
    block_sizes: list[int],
    stored: Callable[[torch.Tensor], torch.Tensor],
    grid_blocks: list[int],
    launch: str,
) -> None:
    """Every element of the grid's iterations is stored once, and no other."""
    x = torch.arange(1, 1 + torch.Size(shape).numel(), dtype=torch.float32)
    x = x.reshape(shape)
    out = torch.zeros(shape)
    code = _cute_code(fn, (x, out), block_sizes)
    mask = stored(x)
    result, _ = execute_pointwise_thread_program(
        code, (x, out), expected_writes=int(mask.sum())
    )
    torch.testing.assert_close(result, torch.where(mask, x, 0.0), rtol=0, atol=0)
    for block in grid_blocks:
        assert f"for lane_{block} in" not in code
    assert f"block={launch})" in code, code


def _a_descending_grid_beside_a_tile(
    x: torch.Tensor, out: torch.Tensor, beside: torch.Tensor
) -> torch.Tensor:
    """A stepped grid and, in the next loop, a tile, each with its output."""
    for tile in hl.tile(x.size(0)):
        for j in hl.grid(4, -1, -2):
            out[tile, j] = x[tile, j]
        for inner in hl.tile(x.size(1)):
            beside[tile, inner] = x[tile, inner]
    return out


def _an_ascending_grid_beside_a_tile(
    x: torch.Tensor, out: torch.Tensor, beside: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        for j in hl.grid(0, 5, 2):
            out[tile, j] = x[tile, j]
        for inner in hl.tile(x.size(1)):
            beside[tile, inner] = x[tile, inner]
    return out


# Sibling loops share the launch's thread axes.  Over the budget, where the
# tiles' 1024 threads leave the sibling tile its lanes, a step above 1 was
# walked as lanes too.
@skipUnlessBackends(["cute"])
@pytest.mark.parametrize(
    "fn", [_a_descending_grid_beside_a_tile, _an_ascending_grid_beside_a_tile]
)
def test_a_cute_stepped_grid_beside_a_tile_over_the_budget_walks_no_lanes(
    fn: object,
) -> None:
    """The grid's three columns and the whole of the tile's output are
    stored once each."""
    x = torch.arange(72, dtype=torch.float32).reshape(12, 6)
    out, beside = torch.zeros(12, 6), torch.zeros(12, 6)
    code = _cute_code(fn, (x, out, beside), [1024, 2])
    result, _ = execute_pointwise_thread_program(
        code, (x, out, beside), expected_writes=12 * 3 + 72
    )
    expected = torch.zeros(12, 6)
    expected[:, [0, 2, 4]] = x[:, [0, 2, 4]]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(beside, x, rtol=0, atol=0)
    assert "for lane_1 in" not in code
    assert "block=(1024, 1, 1))" in code, code


def _a_stepped_grid_beside_a_matmul(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent roots beside a matmul root; the last holds a grid whose
    step, a prime, divides no thread count."""
    out = torch.empty((a.size(0), b.size(1)), device=a.device, dtype=a.dtype)
    px, py = torch.empty_like(x), torch.empty_like(y)
    for i in hl.tile(x.numel()):
        px[i] = x[i] + 1
    for m, n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            acc = hl.dot(a[m, k] * 0.5, b[k, n], acc)
        out[m, n] = acc.to(out.dtype)
    for outer in hl.tile(y.size(0)):
        for middle in hl.grid(0, y.size(1), 2003):
            for inner in hl.tile(y.size(2)):
                py[outer, middle, inner] = y[outer, middle, inner] * 2
    return out, px, py


# The collective matmul's launch is fitted to its sibling roots' blocks: a
# block that the launch's axis does not divide gets a divisor's threads and
# walks the rest as lanes.  A grid's step is no size to walk.
@skipUnlessBackends(["cute"])
def test_a_cute_stepped_grid_beside_a_collective_matmul_walks_no_lanes() -> None:
    """Rendered on the CPU with the collective's first warp seed: the grid's
    loop over a dim of 2 in steps of 2003 assigns its index from the loop's
    counter and has no lane loop."""
    args = (
        torch.zeros(64, 128, dtype=torch.float16),
        torch.zeros(128, 64, dtype=torch.float16),
        torch.zeros(257),
        torch.zeros(5, 2, 257),
    )
    kernel = helion.kernel(
        _a_stepped_grid_beside_a_matmul,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        assert bound.host_function is not None
        seeds = CuteCollectiveMatmulHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        seed = next(
            s for s in seeds if s.get("cute_collective_compute", "warp") == "warp"
        )
        code = bound.to_code(seed)
    (grid_block,) = re.findall(
        r"for tile_offset_(\d+) in range\(cutlass\.Int32\(0\), "
        r"cutlass\.Int32\(2\), cutlass\.Int32\(2003\)\):",
        code,
    )
    assert f"indices_{grid_block} = tile_offset_{grid_block}\n" in code, code
    assert f"for lane_{grid_block} in" not in code


def _a_stepped_grid_under_a_root_grid(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for i in hl.grid(x.size(0)):
        for j in hl.grid(0, 5, 2):
            out[i, j] = x[i, j]
    return out


# What stays: with automatic threads the strategy reads the step as the
# block's thread extent.
@skipUnlessBackends(["cute"])
def test_a_cute_stepped_grid_takes_a_thread_axis_of_its_step() -> None:
    """KNOWN_GAPS.md, `per-thread-stepped-grid-takes-a-thread-axis`: under a
    root grid a step of 2 launches two threads a block, and beside a tile a
    step of -2 is refused as an axis that a kernel argument sizes."""
    x = torch.zeros(12, 6)
    code = _cute_code(_a_stepped_grid_under_a_root_grid, (x, torch.zeros(12, 6)), [])
    assert "block=(2, 1, 1))" in code, code
    with pytest.raises(exc.BackendUnsupported, match=r"launch axis 1 \(-2\)"):
        _cute_code(
            _a_descending_grid_beside_a_tile,
            (x, torch.zeros(12, 6), torch.zeros(12, 6)),
            [8, 2],
        )


def _wide_rows_with_a_step_of_two(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``_rows_with_a_wide_step`` with a step of 2."""
    for tile in hl.tile(x.size(0)):
        for j in hl.grid(0, 4001, 2):
            out[tile, j] = x[tile, j]
    return out


def _metal_statements(
    fn: object, shape: tuple[int, ...], block_sizes: list[int]
) -> list[str]:
    """The lines of ``fn``'s Metal code, bound on the CPU, that do not hold
    the kernel's name or its source: no comment, signature or one-line
    docstring, and the launch without the kernel it names."""
    x = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    config = helion.Config(block_sizes=block_sizes)
    kernel = helion.kernel(
        fn, backend="metal", autotune_effort="none", static_shapes=True, config=config
    )
    code = cpu_bind(kernel, (x, torch.zeros(shape))).to_code(config)
    return [
        re.sub(r"_launcher\(\w+,", "_launcher(KERNEL,", line)
        for line in code.splitlines()
        if line.strip() and not line.lstrip().startswith(("#", "def ", "@", '"""'))
    ]


# Metal shares the strategy.  Around a grid with a step of 2000 a root tile
# of 4 rows has the code that it has around a grid with a step of 2.
@skipUnlessBackends(["metal"])
def test_metal_keeps_a_stepped_grid_s_plain_loop_under_a_root_tile() -> None:
    """Rendered on the CPU.  A root tile of 1024 elements walks lanes of its
    own (128 threads of 8); the grid inside is the plain loop over its step,
    and its load and store carry the tile's mask.  A grid with a step of
    2000 gives its root tile the code that one with a step of 2 does."""
    over_the_budget = "\n".join(
        _metal_statements(_rows_with_a_stepped_grid, (12, 5), [1024])
    )
    assert "\n        mask_0 = tid[0] < 128 and indices_0 < 12\n" in over_the_budget
    assert (
        "\n        for offset_1 in tl.range(0, 5, 2):\n"
        "            load = tl.load(x + (indices_0 * 5 + offset_1 * 1), mask_0, other=0)\n"
        "            tl.store(out + (indices_0 * 5 + offset_1 * 1), load, mask_0)\n"
    ) in over_the_budget, over_the_budget
    assert re.findall(r"for (\w+) in ", over_the_budget) == ["lane_0", "offset_1"]

    wide = _metal_statements(_rows_with_a_wide_step, (4, 4001), [4])
    by_two = _metal_statements(_wide_rows_with_a_step_of_two, (4, 4001), [4])
    assert "    for offset_1 in tl.range(0, 4001, 2000):" in wide, wide
    assert [line.replace("4001, 2000)", "4001, 2)") for line in wide] == by_two
