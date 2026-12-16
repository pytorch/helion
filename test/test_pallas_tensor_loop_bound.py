"""A tensor as the bound of a loop outside device code, under Pallas.

Pallas's launcher takes its grid as integers that the host computes from
the device's read of the bound, over the tensor as the kernel has it.  A
0-dim tensor has no element zero there: the launch raised, and the kernel
is refused when its code is generated, where the grid's count reads the
bound.  A grid with a literally empty axis has the count 0 and reads no
bound: such a kernel launches nothing, as it did.  A tensor of one element
gives a tensor where the launcher takes an integer, except for an empty
loop, whose count is the number 0: KNOWN_GAPS.md,
pallas-root-loop-bound-of-one-element, which the last two tests pin.  The
tests that launch are measured under Pallas's interpreter and skipped on a
TPU, where nothing was measured; the commit that fixes the gap changes its
two and removes the entry.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfPallasTpu
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["pallas"]),
    skipIfRefEagerMark("checks errors of the compile and the launch"),
]

_INTERPRETER = "measured under Pallas's interpreter only"
_REFUSAL = "a 0-dim tensor as a bound of a loop outside device code"


@helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
def _a_tensor_for_the_end(
    x: torch.Tensor, end: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(end):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
def _a_tensor_for_the_begin(
    x: torch.Tensor, begin: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(begin, 8):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(backend="pallas", static_shapes=True, autotune_effort="none")
def _a_tensor_beside_an_empty_axis(
    end: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for rows, cols in hl.tile([0, end], block_size=[1, 4]):
        out[rows, cols] = 1
    return out


def _operands(bound: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.arange(64, dtype=torch.float32, device=DEVICE) / 8
    return x, bound.to(DEVICE), torch.zeros(64, device=DEVICE)


@pytest.mark.parametrize(
    "kernel", [_a_tensor_for_the_end, _a_tensor_for_the_begin], ids=["end", "begin"]
)
def test_a_0_dim_tensor_as_a_root_loops_bound_is_refused(
    kernel: helion.Kernel,
) -> None:
    """The refusal names the form and stands at the loop; the launch raised
    ``IndexError``."""
    with pytest.raises(helion.exc.BackendUnsupported, match=_REFUSAL) as refusal:
        kernel(*_operands(torch.tensor(3, dtype=torch.int32)))
    assert "hl.tile(" in str(refusal.value)


@skipIfPallasTpu(_INTERPRETER)
def test_a_0_dim_tensor_beside_a_literally_empty_axis_launches_nothing() -> None:
    """The control of the refusal: the count of a grid with a literally
    empty axis is 0 and reads no bound, so the kernel compiles, launches
    nothing and leaves ``out`` as it was."""
    end = torch.tensor(3, dtype=torch.int32, device=DEVICE)
    out = torch.full((8, 8), 7.0, device=DEVICE)
    result = _a_tensor_beside_an_empty_axis(end, out)
    torch.testing.assert_close(result, torch.full((8, 8), 7.0, device=DEVICE))


@skipIfPallasTpu(_INTERPRETER)
def test_a_one_element_tensor_as_a_root_loops_end_fails_at_launch() -> None:
    with pytest.raises(ValueError, match="Grid must consist of Python integers"):
        _a_tensor_for_the_end(*_operands(torch.tensor([3], dtype=torch.int32)))


@skipIfPallasTpu(_INTERPRETER)
def test_a_one_element_tensor_that_bounds_an_empty_loop_launches() -> None:
    """Why the form is not refused when the kernel is compiled: this call
    works."""
    x, end, out = _operands(torch.tensor([0], dtype=torch.int32))
    torch.testing.assert_close(_a_tensor_for_the_end(x, end, out), torch.zeros(64))
