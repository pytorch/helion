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
from helion import exc
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.tensor_utils import exact_tensor_factories
from helion._compiler.tensor_utils import patch_tensor_factories
from helion._compiler.tensor_utils import sizes_tell_dims_apart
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


def test_sizes_tell_dims_apart() -> None:
    """The block of a literal dim is found by its size.  A size at two dims
    of one shape names one block for both, a power of two as any other; a
    dim of one element is no block's."""
    assert sizes_tell_dims_apart([3])
    assert sizes_tell_dims_apart([3, 5])
    assert sizes_tell_dims_apart([3, 1, 1])
    assert not sizes_tell_dims_apart([3, 3])
    assert not sizes_tell_dims_apart([4, 3, 4])
    assert not sizes_tell_dims_apart([5, 3, 5])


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


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("reads the error of Triton's code generation")
def test_a_value_with_two_dims_of_one_size_keeps_its_padded_buffer() -> None:
    """With two dims of three elements the second range is placed at the
    first of them (KNOWN_GAPS.md,
    ``lower-rank-operand-placed-at-the-first-dim-of-its-size``), and the
    value does not vary along its last dim.  The kernel is stopped by an
    accident: the sum of the mean keeps the reduced dim, 3 x 1, and the
    padded value of that buffer, 4 x 1, fails the broadcast check of the
    squared deviations against the value of 3 x 3.  With the buffer's own
    size it would compile and return a variance of 0 for each row."""
    results = torch.zeros(5, dtype=torch.float32)
    kernel = helion.kernel(
        _variance_of_rows_of_one_length, backend="triton", autotune_effort="none"
    )
    with mock_cuda_unavailable(), pytest.raises(exc.ShapeMismatch):
        bound = cpu_bind(kernel, (results,))
        bound.to_code(bound.config_spec.default_config())


def _variance_below_a_reduction_of_rows_of_one_length(
    results: torch.Tensor,
) -> torch.Tensor:
    """The variance of a 3 x 5 value made from the largest of each row of
    the 3 x 3 value: no shape at the variance has two dims of one size."""
    for tile in hl.tile(results.size(0)):
        values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(3)).float()
        spread = values.amax(1).unsqueeze(1) * (hl.arange(5) + 1)
        results[tile] = spread.var(1).sum() + tile.index * 0
    return results


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("reads the error of Triton's code generation")
def test_a_value_computed_from_two_dims_of_one_size_keeps_its_padded_buffer() -> None:
    """A reduction takes the repeated dim of the 3 x 3 value away, and what
    is computed from it is as wrong as the value: the largest of each row
    is 0, 11 and 22 for 2, 12 and 22.  The variance's buffers and their
    inputs, 3 x 5, 3 x 1 and 3, tell their dims apart; asked alone, they
    took the buffers' own sizes, and the kernel that the padded 4 x 1 had
    stopped compiled and returned 1512.5 for 1580.  Every value below the
    buffer is asked, and the kernel stops as it did."""
    results = torch.zeros(5, dtype=torch.float32)
    kernel = helion.kernel(
        _variance_below_a_reduction_of_rows_of_one_length,
        backend="triton",
        autotune_effort="none",
    )
    with mock_cuda_unavailable(), pytest.raises(exc.ShapeMismatch):
        bound = cpu_bind(kernel, (results,))
        bound.to_code(bound.config_spec.default_config())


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


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("reads the error of Triton's code generation")
def test_a_value_handed_into_a_nested_loop_is_followed_to_what_it_is_computed_from() -> (
    None
):
    """The nested loop's graph holds the largest of each row as a
    placeholder of three elements; the 3 x 3 value is in the outer graph.
    The placeholder is followed to the node it stands for, and the kernel
    stops as it does with the variance in the outer loop's body."""
    results = torch.zeros(5, 6, dtype=torch.float32)
    kernel = helion.kernel(
        _variance_in_a_nested_loop_below_rows_of_one_length,
        backend="triton",
        autotune_effort="none",
    )
    with mock_cuda_unavailable(), pytest.raises(exc.ShapeMismatch):
        bound = cpu_bind(kernel, (results,))
        bound.to_code(bound.config_spec.default_config())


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
    """The branch's value is 3 x 4: its sizes tell its dims apart."""
    for tile in hl.tile(results.size(0)):
        largest = hl.arange(3).float()
        if n > 5:
            values = (hl.arange(3).unsqueeze(1) * 10 + hl.arange(4)).float()
            largest = values.amax(1)
        spread = largest.unsqueeze(1) * (hl.arange(5) + 1)
        results[tile] = spread.var(1).sum() + tile.index * 0
    return results


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("reads the error of Triton's code generation")
@pytest.mark.parametrize(
    "fn",
    [
        _variance_below_a_branch_of_rows_of_one_length,
        _variance_below_a_loop_of_rows_of_one_length,
        _variance_of_a_carried_value_before_its_update,
    ],
    ids=["branch", "loop", "carried"],
)
def test_a_value_out_of_a_loop_or_a_branch_keeps_its_padded_buffer(
    fn: object,
) -> None:
    """A value that a branch or a nested loop assigns is computed in that
    body, and a value that a loop carries is updated in the loop's own body:
    in the graph of the variance each is the output of the loop or the
    branch, a merge with it, or a placeholder.  The walk stopped there, the
    3 x 3 value in the body was not asked, and the three kernels compiled
    and returned 1512.5 for 1580.  The bodies are asked, and the kernels
    stop as the one without the loop or the branch does."""
    results = torch.zeros(5, dtype=torch.float32)
    kernel = helion.kernel(fn, backend="triton", autotune_effort="none")
    with mock_cuda_unavailable(), pytest.raises(exc.ShapeMismatch):
        bound = cpu_bind(kernel, (results, 9))
        bound.to_code(bound.config_spec.default_config())


@skipUnlessBackends(["triton"])
@skipIfRefEagerMark("executes generated source through Triton's CPU interpreter")
def test_a_variance_below_a_branch_of_a_value_of_two_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With 3 x 4 in the branch every value below the variance tells its
    dims apart, in the branch's body too: the buffers have their own sizes.
    The rows' largest are 3, 13 and 23, and the variances of their
    multiples by 1 to 5 sum to 1767.5."""
    results = torch.zeros(5, dtype=torch.float32)
    kernel = helion.kernel(
        _variance_below_a_branch_of_rows_of_two_lengths,
        backend="triton",
        autotune_effort="none",
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, (results, 9))
        code = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(
        code, (results, 9), tmp_path / "variance_below_a_branch.py", monkeypatch
    )
    assert results.tolist() == [1767.5] * 5, results
