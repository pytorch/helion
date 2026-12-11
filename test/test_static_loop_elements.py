"""Loops over a tuple or list display that are right, and have to stay right.

Such a loop is unrolled ahead of tracing into ``v = a; <body>; v = b;
<body>``, so an element is evaluated where its iteration starts, behind the
earlier bodies, where Python evaluates every element ahead of the first
body.  A body that changes what a later element reads therefore changes the
element (``KNOWN_GAPS.md``, static-loop-elements-evaluated-per-iteration).
The same late evaluation is what makes the loops of this module right, and
each of the two local fixes of the defect turned some of them wrong.  They
are the guard that a fix has to pass.  The generated code runs on the CPU,
Triton's in Triton's interpreter and CuTe's thread by thread through
stand-ins for the DSL's scalars, against the kernel's own Python run eagerly
(ref mode).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import default_code_once
from helion._testing.cpu_generated_code import eager_reference
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cpu_generated_code import small_rows
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._utils import triton_is_available
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("executes generated code, which ref mode does not make"),
]


def names_that_nothing_changes(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f):
            acc = acc + v
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def pairs_that_nothing_changes(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for a, b in ((e, 2.0), (f, 3.0)):
            acc = acc + a * b
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def constants_in_host_code(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    total = 0
    for k in (1, 2, 3):
        total = total + k
    for rows in hl.tile(m):
        out[rows, 0] = x[rows, 0] * total
        out[rows, 1] = x[rows, 1]
    return out


def element_with_an_augmented_assignment(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """``f += 1.0`` updates the tensor in place, and the second element is
    that tensor."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f):
            acc = acc + v
            f += 1.0
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def element_added_to_itself(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    """The second iteration adds the updated ``f`` to itself."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        for v in (e, f):
            f += v
        out[rows, 0] = e
        out[rows, 1] = f
    return out


def view_of_a_tensor_updated_in_place(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """The second element is a view of ``f``, and has the update."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f.view(-1)):
            acc = acc + v
            f.add_(1.0)
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def assignment_expression_in_the_iterable(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """The first element is the ``step`` ahead of the assignment
    expression."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    step = n
    total = 0
    for k in (step, (step := step + 1)):
        total += k
    for rows in hl.tile(m):
        out[rows, 0] = x[rows, 0] * total
        out[rows, 1] = x[rows, 1] * step
    return out


def conditional_element_and_a_negation(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """Read late, the test and the arm both see the negated ``step``, and
    the element is the ``step`` of the loop's start again."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    step = n
    total = 0
    for k in (1, step if step > 0 else -step):
        step = -step
        total += k
    for rows in hl.tile(m):
        out[rows, 0] = x[rows, 0] * total
        out[rows, 1] = x[rows, 1] * step
    return out


def two_names_that_change_together(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    """Read late, ``step * sign`` is the product of the loop's start: both
    factors changed sign, one by an assignment and one by ``*=``."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    step = n
    sign = 1
    total = 0
    for k in (1, step * sign):
        step = -step
        sign *= -1
        total += k
    for rows in hl.tile(m):
        out[rows, 0] = x[rows, 0] * total
        out[rows, 1] = x[rows, 1] * step
    return out


def arm_then_a_restoring_assignment(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """Where the arm is taken, the halving undoes its doubling, and the
    second element is the ``f`` of the loop's start."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f):
            acc = acc + v
            if flag[0] > 0:
                f = f * 2.0
            f = f * 0.5
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def new_value_behind_an_update_and_its_inverse(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """Read late, ``f * 2.0`` is computed from the ``f`` of the loop's
    start: the assignment undoes the update in place."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f * 2.0):
            acc = acc + v
            f.add_(1.0)
            f = f - 1.0
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def update_through_the_target_mirrored_by_an_assignment(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """Both elements are the tensor of ``f``, which ``v.add_`` updates in
    Python; the target is a copy here, and the assignment gives ``f`` the
    same value."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        f = x[rows, 1] + 0.0
        for v in (f, f):
            v.add_(1.0)
            f = f + 1.0
        out[rows, 0] = v
        out[rows, 1] = x[rows, 1]
    return out


def dtype_target_among_its_elements(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """The second ``kind`` is the first one, read late, where Python has
    float64; both give the same values here, and the loop compiles."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        kind = torch.float64
        for kind in (torch.float32, kind):  # noqa: B020
            out[rows, 0] = x[rows, 0].to(kind).to(x.dtype)
        out[rows, 1] = x[rows, 1]
    return out


# Loops that nothing changes.
UNCHANGED = [
    names_that_nothing_changes,
    pairs_that_nothing_changes,
    constants_in_host_code,
]
# An element that has to follow what the body does to its tensor, and an
# iterable that binds a name between two elements: wrong when the elements
# are evaluated ahead of the loop.
FOLLOWED = [
    element_with_an_augmented_assignment,
    element_added_to_itself,
    view_of_a_tensor_updated_in_place,
    assignment_expression_in_the_iterable,
]
# Two changes of the body that cancel in the late read, and a loop that
# compiles because of it: wrong, or refused, when the elements read the names
# of the loop's start through second names bound ahead of the loop.
CANCELLED = [
    conditional_element_and_a_negation,
    two_names_that_change_together,
    arm_then_a_restoring_assignment,
    new_value_behind_an_update_and_its_inverse,
    update_through_the_target_mirrored_by_an_assignment,
    dtype_target_among_its_elements,
]
CASES = [*UNCHANGED, *FOLLOWED, *CANCELLED]


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    return small_rows(), torch.tensor([2.0])


@pytest.mark.skipif(not triton_is_available(), reason="Triton is required")
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("fn", CASES, ids=lambda fn: fn.__name__)
def test_triton_static_loop_is_right(
    fn: Callable[..., torch.Tensor],
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = default_code_once("triton", fn, _inputs())
    actual = run_on_cpu("triton", code, _inputs(), tmp_path, monkeypatch)
    torch.testing.assert_close(actual, eager_reference(fn, _inputs()))


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("fn", CASES, ids=lambda fn: fn.__name__)
def test_cute_static_loop_is_right(
    fn: Callable[..., torch.Tensor],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = default_code_once("cute", fn, _inputs())
    actual = run_on_cpu("cute", code, _inputs(), tmp_path, monkeypatch)
    torch.testing.assert_close(actual, eager_reference(fn, _inputs()))
