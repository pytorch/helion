"""A pointwise operand of lower rank than its result stands where torch's
broadcasting puts it, also where two dims of the result are one block's."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.broadcast_placement import broadcast_positions
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


def _reductions_of_a_square_of_ranges(results: torch.Tensor) -> torch.Tensor:
    """The second range of a 4 x 4 value meets its last dim, the first's
    block as well."""
    for tile in hl.tile(results.size(1)):
        values = (hl.arange(4).unsqueeze(1) * 10 + hl.arange(4)).float()
        results[0, tile] = values.mean(1).sum() + tile.index * 0
        results[1, tile] = values.amax(1).sum() + tile.index * 0
    return results


def _scaled_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Rows of ``x`` less their mean, scaled by ``w`` along the last dim: the
    two full slices of one size share a block."""
    out = torch.empty_like(x)
    for tile_g in hl.tile(x.size(0)):
        rows = x[tile_g, :, :]
        out[tile_g, :, :] = (rows - rows.mean(-1, keepdim=True)) * w[:]
    return out


def _a_cube_scaled_along_its_second_dim(results: torch.Tensor) -> torch.Tensor:
    """A 4 x 1 operand meets the middle and last dims of a 4 x 4 x 3 value
    whose 4s are one block: its dim of one broadcasts."""
    for tile in hl.tile(results.size(0)):
        values = (
            hl.arange(4).unsqueeze(1).unsqueeze(2) * 100
            + hl.arange(4).unsqueeze(0).unsqueeze(2) * 10
            + hl.arange(3)
        ).float()
        scaled = values * hl.arange(4)[:, None]
        results[tile] = scaled.sum(2).sum(1).sum(0) + tile.index * 0
    return results


def _ones(results: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(results.size(0)):
        results[tile] = 1.0
    return results


def _interpret(
    fn: object,
    args: tuple[object, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> object:
    kernel = helion.kernel(fn, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        code = bound.to_code(bound.config_spec.default_config())
    return interpret_triton_selection(code, args, tmp_path / "kernel.py", monkeypatch)


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("executes generated source through Triton's CPU interpreter")
def test_a_range_meets_the_last_dim_of_a_square(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Placed at the first dim of its size the second range made a 4 x 1
    value: 16.5 for the mean and 66 for the largest, for 66 and 72."""
    results = torch.zeros(2, 5)
    _interpret(_reductions_of_a_square_of_ranges, (results,), tmp_path, monkeypatch)
    assert results[0].eq(66).all(), results
    assert results[1].eq(72).all(), results


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("executes generated source through Triton's CPU interpreter")
def test_a_vector_meets_the_last_of_two_full_slices_of_one_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.randn(2, 16, 16)
    w = torch.randn(16)
    result = _interpret(_scaled_rows, (x, w), tmp_path, monkeypatch)
    torch.testing.assert_close(result, (x - x.mean(-1, keepdim=True)) * w)


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("executes generated source through Triton's CPU interpreter")
def test_a_dim_of_one_broadcasts_where_torch_broadcasts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Placed at the first dim of its size the operand scaled the first dim:
    17952 for 12552."""
    results = torch.zeros(5)
    _interpret(_a_cube_scaled_along_its_second_dim, (results,), tmp_path, monkeypatch)
    assert results.eq(12552).all(), results


@skipUnlessBackends(["triton"])
def test_an_operand_torch_does_not_fit_takes_dims_of_its_own() -> None:
    """A non-block dim takes the first non-block result dim of its size, and
    an unmatched dim the last unused one.  An operand that fits the result's
    last dims meets them."""
    kernel = helion.kernel(_ones, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (torch.zeros(4),))
    with bound.env as env:
        assert broadcast_positions(env, [8, 4], [8, 2, 4]) == [0, 2]
        assert broadcast_positions(env, [3], [8, 2]) == [1]
        assert broadcast_positions(env, [4], [4, 4]) == [1]
