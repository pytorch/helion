"""The threads of a reduction over tiles that a reshape merges into one axis (CuTe)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import is_cuda
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_thread_model import execute_thread_program
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only


def _sums(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        acc = hl.zeros([row], dtype=x.dtype)
        for first, second in hl.tile([x.size(1), x.size(2)]):
            acc += x[row, first, second].reshape(row, -1).sum(-1)
        out[row] = acc


def _sums_of_three_rows(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0), block_size=3):
        acc = hl.zeros([row], dtype=x.dtype)
        for first, second in hl.tile([x.size(1), x.size(2)]):
            acc += x[row, first, second].reshape(row, -1).sum(-1)
        out[row] = acc


def _sums_of_tiles_of_three(x: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        acc = hl.zeros([row], dtype=x.dtype)
        for first, second in hl.tile([x.size(1), x.size(2)], block_size=[3, None]):
            acc += x[row, first, second].reshape(row, -1).sum(-1)
        out[row] = acc


def _code(
    fn: Callable[..., None], shape: tuple[int, int, int], **options: list[int]
) -> str:
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with cpu_target():
        bound = kernel.bind((torch.empty(shape), torch.empty(shape[0])))
        config = helion.Config(**bound.config_spec.default_config().config | options)
        return bound.to_code(bound.config_spec.normalized_config(config))


@pytest.mark.parametrize("threads_of_the_merged_block", [0, 1, 2, 32])
@pytest.mark.parametrize(("tiles", "threads"), [((0, 1), 4), ((1, 0), 8)])
def test_the_threads_are_those_of_the_tiles(
    tiles: tuple[int, int], threads: int, threads_of_the_merged_block: int
) -> None:
    # The merged block has an entry of ``num_threads`` too, but no thread of its own.  The
    # sum took its number of threads from there: with 1 it added up none, and each row got
    # the elements of one thread.
    code = _code(
        _sums,
        (3, 4, 8),
        block_sizes=[1, 4, 8],
        num_threads=[0, *tiles, threads_of_the_merged_block],
    )
    assert f"warp_reduction_sum(sum_1_lane_acc, threads_in_group={threads})" in code


@pytest.mark.parametrize(
    ("fn", "options"),
    [
        (_sums_of_three_rows, {"block_sizes": [4, 8]}),
        (_sums_of_tiles_of_three, {"block_sizes": [1, 8], "num_threads": [1, 1, 0]}),
    ],
)
def test_a_warp_combines_no_groups_of_three(
    fn: Callable[..., None], options: dict[str, list[int]]
) -> None:
    # A warp's shuffles only join groups of 2, 4, 8, 16 or 32 threads.  Among 3 x 4 threads
    # the third row never met all of its elements: at the default config 685 of 699 sums
    # were wrong.
    with pytest.raises(exc.BackendUnsupported, match="warp's shuffles"):
        _code(fn, (6, 12, 8), **options)


def _sums_beside_a_row(
    x: torch.Tensor, out: torch.Tensor, w: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.grid(x.size(0)):
        acc = hl.zeros([], dtype=x.dtype)
        for a, b in hl.tile([2, 8], block_size=[2, 8]):
            acc = acc + x[i, a, b].reshape(-1).sum(-1)
        out[i] = acc
    for i in hl.grid(w.size(0)):
        rows[i] = w[i, :].sum(-1)


def _reduces_beside_a_row(
    x: torch.Tensor, out: torch.Tensor, w: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.grid(x.size(0)):
        acc = hl.zeros([], dtype=x.dtype)
        for a, b in hl.tile([2, 8], block_size=[2, 8]):
            acc = acc + hl.reduce(torch.add, x[i, a, b].reshape(-1), dim=-1)
        out[i] = acc
    for i in hl.grid(w.size(0)):
        rows[i] = w[i, :].sum(-1)


def _sums_by_tile_beside_a_row(
    x: torch.Tensor, out: torch.Tensor, w: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.grid(x.size(0)):
        acc = hl.zeros([], dtype=x.dtype)
        for a, b in hl.tile([2, 8], block_size=[2, 8]):
            acc = acc + x[i, a, b].sum(-1).sum(-1)
        out[i] = acc
    for i in hl.grid(w.size(0)):
        rows[i] = w[i, :].sum(-1)


def _one_value_beside_a_row(
    x: torch.Tensor, out: torch.Tensor, w: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.grid(x.size(0)):
        acc = hl.zeros([], dtype=x.dtype)
        for a, b in hl.tile([2, 8], block_size=[2, 8]):
            acc = acc + x[i, 0, 0][None, None].expand(a, b).reshape(-1).sum(-1)
        out[i] = acc
    for i in hl.grid(w.size(0)):
        rows[i] = w[i, :].sum(-1)


def _one_value_beside_a_longer_row(
    x: torch.Tensor, out: torch.Tensor, w: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.grid(x.size(0)):
        acc = hl.zeros([], dtype=x.dtype)
        for a, b in hl.tile([16, 1]):
            acc = acc + x[i, 0, 0][None, None].expand(a, b).reshape(-1).sum(-1)
        out[i] = acc
    for i in hl.tile(w.size(0), block_size=1):
        rows[i] = w[i, :].amax(-1)


def _run(fn: Callable[..., None]) -> torch.Tensor:
    """What ``fn`` stores to ``out`` in the model of the threads."""
    x = torch.arange(1.0, 65.0).view(4, 2, 8)
    args = (x, torch.zeros(4), torch.ones(4, 16), torch.zeros(4))
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with cpu_target():
        bound = kernel.bind(args)
        code = bound.to_code(bound.config_spec.default_config())
    execute_thread_program(code, args)
    return args[1]


@pytest.mark.parametrize("fn", [_sums_beside_a_row, _reduces_beside_a_row])
def test_merged_tiles_do_not_take_the_threads_of_a_row(
    fn: Callable[..., None],
) -> None:
    # Dims of one size share a reduction block.  The row of 16 has 16 threads on axis 0,
    # the tiles have 2 x 8 on axes 1 and 2.  The first sum added up 16 threads along axis
    # 0, which all hold the same element, and no sum was right.
    with pytest.raises(exc.BackendUnsupported, match="Reduce the tiles one at a time"):
        _run(fn)


def test_tiles_reduced_one_at_a_time_beside_a_row_of_as_many_elements() -> None:
    sums = torch.arange(1.0, 65.0).view(4, 16).sum(-1)
    assert torch.equal(_run(_sums_by_tile_beside_a_row), sums)


def test_any_threads_sum_tiles_of_one_value() -> None:
    # The first sum gets the 16 threads of the row, and each has the value of the tiles.
    assert torch.equal(
        _run(_one_value_beside_a_row), 16 * torch.tensor([1.0, 17.0, 33.0, 49.0])
    )


@pytest.mark.cuda
@pytest.mark.skipif(not is_cuda(), reason="requires CUDA")
def test_any_threads_sum_a_tile_of_one_value() -> None:
    # The longer row makes the axis below the tile's wider.  Then 16 threads that follow one
    # another are not those of the tile, and the launch is refused for other values.  (The
    # model of the threads refuses it for any.)
    x = torch.arange(1.0, 65.0, device=DEVICE).view(4, 2, 8)
    out, rows = torch.zeros(4, device=DEVICE), torch.zeros(4, device=DEVICE)
    w = torch.ones(4, 48, device=DEVICE)
    kernel = helion.kernel(
        _one_value_beside_a_longer_row,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    kernel(x, out, w, rows)
    assert torch.equal(out, 16 * x[:, 0, 0])
