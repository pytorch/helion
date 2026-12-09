"""CPU tests: a tile whose dimensions share one registered block size.

``hl.tile([m, n], block_size=[bs, bs])`` with one ``hl.register_block_size``
hands both dimensions the block of ``bs``.  Every strategy keeps a tile's
offset, index and mask by block, so the two dimensions shared them: the
kernel read and wrote the diagonal blocks only, and was right just for a
square tensor that one block covers.  CuTe and Metal refused the form; now
every backend does, when the code is generated.  A block size per dimension,
a registered and a free dimension, and a scaled block size are other blocks
and stay as they were.

A block size that is no int, no registered block size and no size of a
tensor (a tensor; in a list, a float) is refused by name where the loop is
typed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("binds kernels and reads their generated code"),
]


def _one_size_for_two_dims(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    block = hl.register_block_size(out.size(0))
    for rows, cols in hl.tile([out.size(0), out.size(1)], block_size=[block, block]):
        out[rows, cols] = x[rows, cols] * 2
    return out


def _one_size_for_the_first_and_last_dim(
    out: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    block = hl.register_block_size(out.size(0))
    for rows, mid, cols in hl.tile(out.size(), block_size=[block, None, block]):
        out[rows, mid, cols] = x[rows, mid, cols] * 2
    return out


def _a_size_per_dim(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    block0 = hl.register_block_size(out.size(0))
    block1 = hl.register_block_size(out.size(1))
    for rows, cols in hl.tile([out.size(0), out.size(1)], block_size=[block0, block1]):
        out[rows, cols] = x[rows, cols] * 2
    return out


def _a_registered_and_a_free_dim(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    block = hl.register_block_size(out.size(0))
    for rows, cols in hl.tile([out.size(0), out.size(1)], block_size=[block, None]):
        out[rows, cols] = x[rows, cols] * 2
    return out


def _a_scaled_size(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    block = hl.register_block_size(out.size(0))
    for rows, cols in hl.tile(
        [out.size(0), out.size(1)], block_size=[block, block * 2]
    ):
        out[rows, cols] = x[rows, cols] * 2
    return out


def _a_tensor_for_one_of_two_sizes(
    out: torch.Tensor, x: torch.Tensor, size: torch.Tensor
) -> torch.Tensor:
    for rows, cols in hl.tile([out.size(0), out.size(1)], block_size=[size, 2]):
        out[rows, cols] = x[rows, cols] * 2
    return out


def _a_float_for_one_of_two_sizes(
    out: torch.Tensor, x: torch.Tensor, size: torch.Tensor
) -> torch.Tensor:
    for rows, cols in hl.tile([out.size(0), out.size(1)], block_size=[2.5, 2]):
        out[rows, cols] = x[rows, cols] * 2
    return out


def _a_float_for_the_size(
    out: torch.Tensor, x: torch.Tensor, size: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(out.size(0), block_size=2.5):
        out[tile] = x[tile] * 2
    return out


def _args(shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    return torch.zeros(shape), x


@pytest.mark.parametrize(
    ("function", "shape", "block_sizes", "block_ids"),
    [
        (_one_size_for_two_dims, (6, 4), [2], "[0, 0]"),
        (_one_size_for_the_first_and_last_dim, (4, 3, 4), [2, 2], "[0, 1, 0]"),
    ],
)
def test_tile_dimensions_sharing_one_block_size_are_refused(
    function: Callable[..., torch.Tensor],
    shape: tuple[int, ...],
    block_sizes: list[int],
    block_ids: str,
) -> None:
    """The kernel binds; generating its code names the form and the remedy."""
    kernel = helion.kernel(function, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, _args(shape))
        with pytest.raises(exc.BackendUnsupported) as refusal:
            bound.to_code(helion.Config(block_sizes=block_sizes))
    assert (
        "a tile whose dimensions share one block size symbol "
        f"(block ids {block_ids}); register a block size per dimension"
    ) in str(refusal.value)


@pytest.mark.parametrize(
    ("function", "block_sizes"),
    [
        (_a_size_per_dim, [2, 2]),
        (_a_registered_and_a_free_dim, [2, 2]),
        (_a_scaled_size, [2]),
    ],
)
def test_tile_dimensions_with_blocks_of_their_own_cover_the_tensor(
    function: Callable[..., torch.Tensor],
    block_sizes: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Triton's code on its CPU interpreter, a 6 x 4 tensor in tiles of two
    rows: every element is written."""
    args = _args((6, 4))
    kernel = helion.kernel(function, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable():
        code = cpu_bind(kernel, args).to_code(helion.Config(block_sizes=block_sizes))
    result = interpret_triton_selection(
        code, args, tmp_path / "tile_block_sizes.py", monkeypatch
    )
    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result, args[1] * 2)


_NO_BLOCK_SIZE = (
    "hl.tile block_size must be an int, None or a SymInt (an int argument, "
    "hl.register_block_size(...) or a tile's block size), got"
)


@pytest.mark.parametrize(
    ("function", "shape", "error", "text"),
    [
        (
            _a_tensor_for_one_of_two_sizes,
            (6, 4),
            exc.InvalidAPIUsage,
            f"{_NO_BLOCK_SIZE} a tensor",
        ),
        (
            _a_float_for_one_of_two_sizes,
            (6, 4),
            exc.InvalidAPIUsage,
            f"{_NO_BLOCK_SIZE} 2.5",
        ),
        (
            _a_float_for_the_size,
            (6,),
            exc.IncorrectTileUsage,
            "expected type hl.tile args to match",
        ),
    ],
    ids=["a_tensor_in_a_list", "a_float_in_a_list", "a_float"],
)
def test_a_block_size_that_is_no_int_is_refused(
    function: Callable[..., torch.Tensor],
    shape: tuple[int, ...],
    error: type[Exception],
    text: str,
) -> None:
    """A block size is an int, None or a SymInt.  A tensor, and in a list
    any other value, is refused where the loop is typed, with the words of
    test/test_cartesian_grid_codegen.py's test of a tensor alone (which
    this module leaves to it).  A float that stands alone is refused
    before, by the check of the loop's arguments, and is the control."""
    kernel = helion.kernel(function, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable(), pytest.raises(error) as refusal:
        cpu_bind(kernel, (*_args(shape), torch.tensor(2)))
    assert type(refusal.value) is error
    assert text in str(refusal.value)
    assert "block_size=" in str(refusal.value)
