"""A jagged tile's index that shares one dim of the value with an index
tensor not of it is refused, and a jagged tile's mask lies along each
position the tile holds.

Triton's generated code runs on Triton's CPU interpreter, on targets that are
views into larger buffers: a lane that leaves the target shows in the buffer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing import triton_codegen
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


def _atomic_through_two_tile_indexes(
    out: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """The indexes of two tiles behind a zero-dimensional index tensor, which
    makes the three broadcast together: one dim of the value for both tiles."""
    for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
        hl.atomic_add(out, [rows[0], tile_r.index, tile_c.index], 1)
    return out


def _atomic_through_two_gathered_indexes(
    out: torch.Tensor, rows: torch.Tensor, r: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """The same with index tensors gathered through the tiles."""
    for tile_r, tile_c in hl.tile([r.size(0), c.size(0)]):
        hl.atomic_add(out, [rows[0], r[tile_r], c[tile_c]], 1)
    return out


def _atomic_through_a_jagged_tile_index_last(
    out: torch.Tensor, rows: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """A jagged tile's index behind its outer tile's, in one dim with it."""
    for tile_r in hl.tile(out.size(1)):
        nnz = counts[tile_r]
        for tile_k in hl.jagged_tile(nnz):
            hl.atomic_add(out, [rows[0], tile_r.index, tile_k.index], 1)
    return out


def _atomic_through_a_jagged_tile_index_first(
    out: torch.Tensor, rows: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """The jagged tile's index in front of its outer tile's."""
    for tile_r in hl.tile(out.size(2)):
        nnz = counts[tile_r]
        for tile_k in hl.jagged_tile(nnz):
            hl.atomic_add(out, [rows[0], tile_k.index, tile_r.index], 1)
    return out


def _atomic_through_a_range_and_a_jagged_tile_index(
    out: torch.Tensor, rows: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """The jagged tile's index in one dim with an index tensor of no tile."""
    for tile_r in hl.tile(counts.size(0)):
        nnz = counts[tile_r]
        for tile_k in hl.jagged_tile(nnz):
            hl.atomic_add(out, [rows[0], hl.arange(3), tile_k.index], 1)
    return out


def _atomic_through_a_jagged_tile_index_twice_in_one_dim(
    out: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """A jagged tile's index twice along one dim of the value: the diagonal
    of each row."""
    for tile_r in hl.tile(counts.size(0)):
        nnz = counts[tile_r]
        for tile_k in hl.jagged_tile(nnz):
            hl.atomic_add(
                out,
                [tile_r.index[:, None], tile_k.index[None, :], tile_k.index[None, :]],
                1,
            )
    return out


def _store_through_a_jagged_tile_twice(
    out: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """A jagged tile at two positions of one subscript, each a dim of its
    own, in front of its outer tile."""
    for tile_r in hl.tile(counts.size(0)):
        nnz = counts[tile_r]
        for tile_k in hl.jagged_tile(nnz):
            out[tile_k, tile_k, tile_r] = 1
    return out


def _store_through_a_jagged_tile_index_in_two_dims(
    out: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """A jagged tile's index at two positions, reshaped to a dim of its own
    each, behind its outer tile's."""
    for tile_r in hl.tile(counts.size(0)):
        nnz = counts[tile_r]
        for tile_k in hl.jagged_tile(nnz):
            out[
                tile_r.index[:, None, None],
                tile_k.index[None, :, None],
                tile_k.index[None, None, :],
            ] = 1
    return out


def _sum_of_a_value_with_a_jagged_tile_in_two_dims(
    out: torch.Tensor, x: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """A value with the jagged tile's size at two dims, summed over both.
    Its padding lanes hold 1."""
    for tile_r in hl.tile(counts.size(0)):
        nnz = counts[tile_r]
        for tile_k in hl.jagged_tile(nnz):
            out[tile_r] += (x[tile_r, tile_k, tile_k] + 1).sum(-1).sum(-1)
    return out


def _target(
    shape: tuple[int, int, int] = (2, 2, 3),
) -> tuple[torch.Tensor, torch.Tensor]:
    """A zeroed tensor as a view into a buffer with eight more elements on
    each side."""
    buffer = torch.zeros(shape[0] * shape[1] * shape[2] + 16, dtype=torch.int32)
    return buffer, buffer[8:-8].view(shape)


def _interpret(
    kernel_fn: Callable[..., torch.Tensor],
    args: tuple[torch.Tensor, ...],
    blocks: list[int],
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> torch.Tensor:
    """What Triton's code for ``kernel_fn`` with ``blocks`` computes on
    Triton's CPU interpreter."""
    kernel = helion.kernel(kernel_fn, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        config = bound.config_spec.default_config()
        config.config["block_sizes"] = blocks
        code = bound.to_code(config)
    return triton_codegen.interpret_triton_selection(code, args, path, monkeypatch)


_ROWS = torch.tensor([1, 0])
_GATHERED = (torch.tensor([1, 0]), torch.tensor([2, 0, 1]))


@skipUnlessBackends(["triton"])
@skipIfRefEager("executes generated source through Triton's CPU interpreter")
@pytest.mark.parametrize(
    ("kernel_fn", "more", "blocks", "reached"),
    [
        (_atomic_through_two_tile_indexes, (), [2, 2], 3),
        (_atomic_through_two_tile_indexes, (), [1, 2], 6),
        (_atomic_through_two_tile_indexes, (), [1, 1], 6),
        (_atomic_through_two_gathered_indexes, _GATHERED, [2, 2], 3),
        (_atomic_through_two_gathered_indexes, _GATHERED, [1, 2], 6),
        (_atomic_through_two_gathered_indexes, _GATHERED, [1, 1], 6),
    ],
)
def test_index_tensors_of_two_tiles_beside_a_zero_dim_index_pair_by_block(
    kernel_fn, more, blocks, reached, tmp_path, monkeypatch
):
    """``KNOWN_GAPS.md``, ``zero-dim-index-counts-among-index-tensors``: the
    index tensors of two tiles beside a zero-dimensional one broadcast
    together, so which elements the atomic reaches depends on the block
    sizes.  Blocks of 2 x 2 pair the two tiles' lanes and reach three of
    the six elements of ``out[1]``; blocks of 1 x 2 and of 1 x 1 reach all
    six.  Each is added to once, and no lane leaves the tensor.  The same
    through the tiles' own indexes and through index tensors gathered
    through the tiles."""
    buffer, out = _target()
    actual = _interpret(
        kernel_fn,
        (out, _ROWS, *more),
        blocks,
        tmp_path / "two_tiles_beside_a_zero_dim_index.py",
        monkeypatch,
    )
    assert not buffer[:8].any()
    assert not buffer[-8:].any()
    assert not actual[0].any()
    assert int((actual[1] != 0).sum()) == reached
    assert int(actual[1].max()) == 1


@skipUnlessBackends(["triton"])
@skipIfRefEager("reads the refusal of Triton's code generation")
@pytest.mark.parametrize(
    ("kernel_fn", "shape", "counts"),
    [
        (_atomic_through_a_jagged_tile_index_last, (2, 2, 3), [3, 2]),
        (_atomic_through_a_jagged_tile_index_first, (2, 2, 3), [2, 1, 2]),
        (_atomic_through_a_range_and_a_jagged_tile_index, (2, 3, 3), [3, 2]),
    ],
)
def test_a_jagged_tile_index_in_one_dim_with_an_index_tensor_not_of_it_is_refused(
    kernel_fn, shape, counts
):
    """A jagged tile's mask has a dim for each tile it depends on and no
    place along one dim that its index shares with the index tensor of
    another tile, or of no tile.  Behind its outer tile's index the atomic
    was emitted without that mask: lanes behind a row's count added to
    elements a second time, or past the end of the tensor.  In front of it
    code generation failed an assertion."""
    _, out = _target(shape)
    kernel = helion.kernel(kernel_fn, backend="triton", autotune_effort="none")
    with (
        mock_cuda_unavailable(),
        pytest.raises(exc.InvalidJaggedTileUsage, match="shares one dim"),
    ):
        bound = cpu_bind(kernel, (out, _ROWS, torch.tensor(counts)))
        bound.to_code(bound.config_spec.default_config())


@skipUnlessBackends(["triton"])
@skipIfRefEager("executes generated source through Triton's CPU interpreter")
def test_index_tensors_of_one_jagged_tile_in_one_dim_take_its_mask(
    tmp_path, monkeypatch
):
    """Index tensors that all run along the jagged tile share its lanes, and
    its mask covers them: no lane of another tile is among them, so this is
    no refusal.  Row 0 has three elements and row 1 two; each row's diagonal
    is added to once, as before this module's change."""
    buffer, out = _target((2, 3, 3))
    counts = torch.tensor([3, 2])
    actual = _interpret(
        _atomic_through_a_jagged_tile_index_twice_in_one_dim,
        (out, counts),
        [2, 2],
        tmp_path / "jagged_index_twice_in_one_dim.py",
        monkeypatch,
    )
    want = torch.zeros((2, 3, 3), dtype=torch.int32)
    want[0, [0, 1, 2], [0, 1, 2]] = 1
    want[1, [0, 1], [0, 1]] = 1
    torch.testing.assert_close(actual, want, rtol=0, atol=0)
    assert not buffer[:8].any()
    assert not buffer[-8:].any()


@skipUnlessBackends(["triton"])
@skipIfRefEager("executes generated source through Triton's CPU interpreter")
def test_a_jagged_tile_twice_in_a_subscript_is_masked_at_both_positions(
    tmp_path, monkeypatch
):
    """The jagged tile's mask was laid along the first of its two positions:
    its dim was found by its size, which the second has as well.  Along the
    second, lanes behind a row's count stored, and behind the dim's end they
    stored outside the tensor.

    Row 0 has three elements and row 1 two; the jagged tile walks them in
    blocks of two, so the store writes the square of each block that a row
    reaches: for row 0 the elements 0 and 1 squared and (2, 2), for row 1
    the elements 0 and 1 squared."""
    buffer, out = _target((3, 3, 2))
    counts = torch.tensor([3, 2])
    actual = _interpret(
        _store_through_a_jagged_tile_twice,
        (out, counts),
        [2, 2],
        tmp_path / "jagged_tile_twice.py",
        monkeypatch,
    )
    want = torch.zeros((3, 3, 2), dtype=torch.int32)
    want[:2, :2, :] = 1
    want[2, 2, 0] = 1
    torch.testing.assert_close(actual, want, rtol=0, atol=0)
    assert not buffer[:8].any()
    assert not buffer[-8:].any()


@skipUnlessBackends(["triton"])
@skipIfRefEager("executes generated source through Triton's CPU interpreter")
def test_a_jagged_tile_index_in_two_dims_is_masked_along_both(tmp_path, monkeypatch):
    """The same through index tensors: the jagged tile's index reshaped to
    two dims of its own.  Each of the two took the mask along the first of
    them, so along the second the lanes behind a row's count stored.

    One block holds both rows and all three lanes of the longer one: row 0
    stores its three elements squared, row 1 its two."""
    buffer, out = _target((2, 3, 3))
    counts = torch.tensor([3, 2])
    actual = _interpret(
        _store_through_a_jagged_tile_index_in_two_dims,
        (out, counts),
        [2, 4],
        tmp_path / "jagged_index_in_two_dims.py",
        monkeypatch,
    )
    want = torch.zeros((2, 3, 3), dtype=torch.int32)
    want[0] = 1
    want[1, :2, :2] = 1
    torch.testing.assert_close(actual, want, rtol=0, atol=0)
    assert not buffer[:8].any()
    assert not buffer[-8:].any()


@skipUnlessBackends(["triton"])
@skipIfRefEager("executes generated source through Triton's CPU interpreter")
def test_a_value_with_a_jagged_tile_in_two_dims_is_masked_along_both(
    tmp_path, monkeypatch
):
    """A reduction masks its operand by the tiles of the operand's dims, and
    the jagged tile's mask was laid along the first of its two dims for
    both, so the padding lanes of the second were summed.

    Each row adds one for every pair of its elements inside a block of the
    jagged tile.  With blocks of two that is 2 x 2 + 1 for the row of three
    and 2 x 2 for the row of two; the first was 6."""
    args = (torch.zeros(2), torch.zeros(2, 3, 3), torch.tensor([3, 2]))
    actual = _interpret(
        _sum_of_a_value_with_a_jagged_tile_in_two_dims,
        args,
        [2, 2],
        tmp_path / "jagged_value_in_two_dims.py",
        monkeypatch,
    )
    torch.testing.assert_close(actual, torch.tensor([5.0, 4.0]), rtol=0, atol=0)
