"""``torch.var``, ``torch.std`` and ``torch.var_mean`` of a value computed
from a literal ``hl.arange`` whose length is no power of two.

Triton holds such a range in ``next_power_of_2(length)`` lanes, and a
reduction over it masks the lanes past its length.  The variance is two
reductions: the mean, and the sum of the squared deviations from it, which
is a buffer of the lowering's own.  The node that stands for that buffer has
to have the buffer's size for its mask to be found.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.tensor_utils import exact_tensor_factories
from helion._compiler.tensor_utils import patch_tensor_factories
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


def _spread_of_a_range(results: torch.Tensor) -> torch.Tensor:
    """The variance and the standard deviation of 4, 8 and 12."""
    for tile in hl.tile(results.size(1)):
        values = (hl.arange(3) + 1) * 4.0
        results[0, tile] = values.var() + tile.index * 0
        results[1, tile] = values.std() + tile.index * 0
        results[2, tile] = torch.var_mean(values)[0] + tile.index * 0
    return results


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("executes generated source through Triton's CPU interpreter")
def test_a_variance_leaves_the_padding_lane_of_a_range_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fourth lane holds 16.  Its squared deviation from the mean, 64,
    joined the sum: a variance of 48 and a standard deviation of 6.93."""
    results = torch.zeros(3, 5, dtype=torch.float32)
    kernel = helion.kernel(_spread_of_a_range, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (results,))
        code = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(
        code, (results,), tmp_path / "spread_of_a_range.py", monkeypatch
    )
    assert results[:, 0].tolist() == [16, 4, 16], results
    assert results.eq(results[:, :1]).all(), results


def test_exact_tensor_factories_take_sizes_as_given() -> None:
    """The factories that a kernel calls are padded to powers of two; a fake
    value that the compiler makes for a buffer keeps the buffer's size.

    A kernel is traced inside a compile environment, which the padding may
    ask, so the test enters one."""
    env = CompileEnvironment(torch.device("cpu"), helion.Settings())
    with env, patch_tensor_factories():
        assert torch.empty([3, 5]).shape == (4, 8)
        with exact_tensor_factories():
            assert torch.empty([3, 5]).shape == (3, 5)
            assert torch.zeros([3]).new_empty([5]).shape == (5,)
        assert torch.empty([3, 5]).shape == (4, 8)


def _variance_of_rows_of_two_lengths(results: torch.Tensor) -> torch.Tensor:
    """The variance of each row of a 3 x 5 value of two literal ranges."""
    for tile in hl.tile(results.size(0)):
        values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(5)).float()
        results[tile] = values.var(1).sum() + tile.index * 0
    return results


def _variance_of_rows_of_one_length(results: torch.Tensor) -> torch.Tensor:
    """The same of a 3 x 3 value: two dims of one size."""
    for tile in hl.tile(results.size(0)):
        values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(3)).float()
        results[tile] = values.var(1).sum() + tile.index * 0
    return results


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("executes generated source through Triton's CPU interpreter")
def test_a_variance_along_a_dim_of_a_value_of_two_padded_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sum of the mean keeps the reduced dim: a buffer of 3 x 1.  Its
    padded value, 4 x 1, failed the broadcast check of the squared
    deviations against the value of 3 x 5 (``ShapeMismatch``); each row of
    0 to 4 has the variance 2.5."""
    results = torch.zeros(5, dtype=torch.float32)
    kernel = helion.kernel(
        _variance_of_rows_of_two_lengths, backend="triton", autotune_effort="none"
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (results,))
        code = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(
        code, (results,), tmp_path / "variance_of_rows.py", monkeypatch
    )
    assert results.tolist() == [7.5] * 5, results


def _variance_below_a_reduction_of_rows_of_one_length(
    results: torch.Tensor,
) -> torch.Tensor:
    """The variance of a 3 x 5 value made from the largest of each row of
    the 3 x 3 value."""
    for tile in hl.tile(results.size(0)):
        values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(3)).float()
        spread = values.amax(1).unsqueeze(1) * (hl.arange(5) + 1)
        results[tile] = spread.var(1).sum() + tile.index * 0
    return results


def _mean_of_rows_of_two_lengths(results: torch.Tensor) -> torch.Tensor:
    """The mean of each row of the 3 x 5 value."""
    for tile in hl.tile(results.size(0)):
        values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(5)).float()
        results[tile] = values.mean(1).sum() + tile.index * 0
    return results


@pytest.mark.cuda
@skipIfNotCUDA()
@skipUnlessBackends(["cute"])
@skipIfRefEagerMark("runs CuTe's code")
def test_reductions_of_literal_ranges_under_cute() -> None:
    """CuTe pads the tensor factories as Triton does, so its code for these
    kernels changes with the buffers' own sizes: the masks of the extra
    buffers.  Its results do not: the mean and the variance of each row of
    0 to 4, 10 to 14 and 20 to 24, summed."""
    for fn, expected in (
        (_mean_of_rows_of_two_lengths, 36.0),
        (_variance_of_rows_of_two_lengths, 7.5),
    ):
        results = torch.zeros(5, dtype=torch.float32, device=DEVICE)
        kernel = helion.kernel(fn, backend="cute", autotune_effort="none")
        torch.testing.assert_close(kernel(results).cpu(), torch.full((5,), expected))


def _variance_in_a_nested_loop_below_rows_of_one_length(
    results: torch.Tensor,
) -> torch.Tensor:
    """As above, with the variance in a nested loop's body: the largest of
    each row enters that graph as one of its arguments."""
    for tile in hl.tile(results.size(0)):
        values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(3)).float()
        largest = values.amax(1)
        for inner in hl.tile(results.size(1)):
            spread = largest.unsqueeze(1) * (hl.arange(5) + 1)
            results[tile, inner] = (
                spread.var(1).sum() + tile.index[:, None] * 0 + inner.index[None, :] * 0
            )
    return results


def _variance_below_a_branch_of_rows_of_one_length(
    results: torch.Tensor, n: int
) -> torch.Tensor:
    """The largest of each row of the 3 x 3 value is assigned in a branch."""
    for tile in hl.tile(results.size(0)):
        largest = hl.arange(3).float()
        if n > 5:
            values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(3)).float()
            largest = values.amax(1)
        spread = largest.unsqueeze(1) * (hl.arange(5) + 1)
        results[tile] = spread.var(1).sum() + tile.index * 0
    return results


def _variance_below_a_loop_of_rows_of_one_length(
    results: torch.Tensor, n: int
) -> torch.Tensor:
    """It is added up in a nested loop's body."""
    for tile in hl.tile(results.size(0)):
        spread = (hl.arange(3).unsqueeze(1) * 0 + hl.arange(5)).float() * 0
        for _ in hl.grid(1):
            values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(3)).float()
            spread = spread + values.amax(1).unsqueeze(1) * (hl.arange(5) + 1)
        results[tile] = spread.var(1).sum() + tile.index * 0
    return results


def _variance_of_a_carried_value_before_its_update(
    results: torch.Tensor, n: int
) -> torch.Tensor:
    """The variance reads the value that the loop carries, ahead of the
    statement that updates it from the 3 x 3 value."""
    for tile in hl.tile(results.size(0)):
        spread = (hl.arange(3).unsqueeze(1) * 0 + hl.arange(5)).float() * 0
        total = tile.index * 0.0
        for _ in hl.grid(2):
            total = total + spread.var(1).sum()
            values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(3)).float()
            spread = spread + values.amax(1).unsqueeze(1) * (hl.arange(5) + 1)
        results[tile] = total
    return results


def _variance_below_a_branch_of_rows_of_two_lengths(
    results: torch.Tensor, n: int
) -> torch.Tensor:
    """The same below a branch whose value is 3 x 4: the rows' largest are
    3, 13 and 23."""
    for tile in hl.tile(results.size(0)):
        largest = hl.arange(3).float()
        if n > 5:
            values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(4)).float()
            largest = values.amax(1)
        spread = largest.unsqueeze(1) * (hl.arange(5) + 1)
        results[tile] = spread.var(1).sum() + tile.index * 0
    return results


def _variance_of_a_value_of_two_dims_of_one_size(results: torch.Tensor) -> torch.Tensor:
    """The variance along the last dim of a 4 x 4 x 3 value."""
    for tile in hl.tile(results.size(0)):
        values = (
            hl.arange(4).unsqueeze(1).unsqueeze(2) * 100
            + hl.arange(4).unsqueeze(0).unsqueeze(2) * 10
            + hl.arange(3)
        ).float()
        results[tile] = values.var(2).sum(1).sum(0) + tile.index * 0
    return results


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("executes generated source through Triton's CPU interpreter")
@pytest.mark.parametrize(
    ("fn", "n", "expected"),
    [
        (_variance_of_rows_of_one_length, None, 3.0),
        (_variance_below_a_reduction_of_rows_of_one_length, None, 1580.0),
        (_variance_in_a_nested_loop_below_rows_of_one_length, None, 1580.0),
        (_variance_below_a_branch_of_rows_of_one_length, 9, 1580.0),
        (_variance_below_a_loop_of_rows_of_one_length, 9, 1580.0),
        (_variance_of_a_carried_value_before_its_update, 9, 1580.0),
        (_variance_of_a_value_of_two_dims_of_one_size, None, 16.0),
        (_variance_below_a_branch_of_rows_of_two_lengths, 9, 1767.5),
    ],
    ids=[
        "rows",
        "reduction",
        "nested",
        "branch",
        "loop",
        "carried",
        "4x4x3",
        "branch of 3x4",
    ],
)
def test_a_value_with_two_dims_of_one_size_has_buffers_of_their_own_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fn: object,
    n: int | None,
    expected: float,
) -> None:
    """A range broadcast against a dim of its size stands at its own dim, so
    the buffers of the variance take their own sizes wherever the value
    comes from: the mask of the dim of three leaves its padding lane out.
    Eight cases: each place a value can come from (a reduction, a nested
    loop, a branch, a loop, a carried value) once, and the shapes that put
    two dims of one size at the variance or keep them apart."""
    nested = fn is _variance_in_a_nested_loop_below_rows_of_one_length
    results = torch.zeros(5, 6) if nested else torch.zeros(5)
    args = (results,) if n is None else (results, n)
    kernel = helion.kernel(fn, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        code = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(code, args, tmp_path / "variance.py", monkeypatch)
    assert results.eq(expected).all(), results
