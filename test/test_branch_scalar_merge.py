"""A value that a run-time branch merges but cannot: an int, a bool, a
constant, a tuple.

A branch that runs on the device merges what its arms bind: tensors, and
floats computed from the kernel's scalar arguments.  An int, a bool or a
constant reached an assertion of the merge (``InternalError``), and so did a
tuple of tensors; a loop already refused them by name.  The branch now raises
the loop's error, which names the variable, and the error says what to write
instead, from a loop as well.  Those ways out, and the branches that merge
nothing, run on the CPU against the kernel's own Python (ref mode): Triton's
code in Triton's interpreter, CuTe's thread by thread through stand-ins for
the DSL's scalars.

The stand-ins do not go through CuTe's DSL.  On a device CuTe compiles a
float that two arms of a branch bind where its values are of float arguments
and constants; where an int makes a value a wider float, the join would
round it and CuTe refuses the kernel by name (``BackendUnsupported``).  A
float that is bound ahead of the branch and rebound in one arm compiles and
is right under both backends; that is the shape the hint names and the float
way out that runs here under both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from helion import exc
from helion._testing import matchesBackends
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import bind_on_cpu
from helion._testing.cpu_generated_code import default_code_once
from helion._testing.cpu_generated_code import eager_reference
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cpu_generated_code import small_rows
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("binds kernels, which ref mode does not"),
]


def int_in_both_arms(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            col = k + 1
        else:
            col = k - 1
        out[rows, 0] = x[rows, 0] * col
        out[rows, 1] = x[rows, 1]
    return out


def int_in_an_elif_chain(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            col = k + 1
        elif flag[0] > 0:
            col = k + 2
        else:
            col = k
        out[rows, 0] = x[rows, 0] * col
        out[rows, 1] = x[rows, 1]
    return out


def int_constants_in_both_arms(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            col = 1
        else:
            col = 2
        out[rows, 0] = x[rows, col]
        out[rows, 1] = x[rows, 1]
    return out


def bool_in_both_arms(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            keep = k > 1
        else:
            keep = k > 5
        out[rows, 0] = x[rows, 0] * keep
        out[rows, 1] = x[rows, 1]
    return out


def bool_in_one_arm_over_a_binding(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        keep = k > 5
        if flag[0] > 1:
            keep = k > 1
        out[rows, 0] = x[rows, 0] * keep
        out[rows, 1] = x[rows, 1]
    return out


def bool_in_the_other_arm_over_a_binding(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        keep = k > 5
        if flag[0] > 1:
            out[rows, 1] = x[rows, 1]
        else:
            keep = k > 1
            out[rows, 1] = x[rows, 2]
        out[rows, 0] = x[rows, 0] * keep
    return out


def float_constants_in_both_arms(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            factor = 1 * 1.0
        else:
            factor = 2.5
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def tuple_in_both_arms(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            held = (x[rows, 0] * 3.0, x[rows, 1])
        else:
            held = (x[rows, 0] + 0.0, x[rows, 1] * 2.0)
        out[rows, 0] = held[0]
        out[rows, 1] = held[1]
    return out


def tuple_in_one_arm_over_a_binding(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        held = (x[rows, 0] + 0.0, x[rows, 1] * 2.0)
        if flag[0] > 1:
            held = (held[0] * 3.0, held[1])
        out[rows, 0] = held[0]
        out[rows, 1] = held[1]
    return out


def list_in_both_arms(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            held = [x[rows, 0] * 3.0, x[rows, 1]]
        else:
            held = [x[rows, 0] + 0.0, x[rows, 1] * 2.0]
        out[rows, 0] = held[0]
        out[rows, 1] = held[1]
    return out


def dict_in_both_arms(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            held = {"p": x[rows, 0] * 3.0, "q": x[rows, 1]}
        else:
            held = {"p": x[rows, 0] + 0.0, "q": x[rows, 1] * 2.0}
        out[rows, 0] = held["p"]
        out[rows, 1] = held["q"]
    return out


def int_carried_through_a_for_loop(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        col = k + 0
        for _cols in hl.tile(n):
            col = col + 1
        out[rows, 0] = x[rows, 0] * col
        out[rows, 1] = x[rows, 1]
    return out


def tuple_carried_through_a_while_loop(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        held = (x[rows, 0] + 0.0, x[rows, 1] * 2.0)
        count = flag[0]
        while count > 0:
            held = (held[0] * 3.0, held[1])
            count = count - 1
        out[rows, 0] = held[0]
        out[rows, 1] = held[1]
    return out


def float_computed_from_the_int(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            col = (k + 1) * 1.0
        else:
            col = (k - 1) * 1.0
        out[rows, 0] = x[rows, 0] * col
        out[rows, 1] = x[rows, 1]
    return out


def float_computed_from_the_float(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        col = scale * 2.0
        if flag[0] > 1:
            col = scale * 0.5
        out[rows, 0] = x[rows, 0] * col
        out[rows, 1] = x[rows, 1]
    return out


def bool_in_a_tensor(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            keep = hl.full([rows], k > 1, dtype=torch.bool)
        else:
            keep = hl.full([rows], k > 5, dtype=torch.bool)
        out[rows, 0] = x[rows, 0] * keep
        out[rows, 1] = x[rows, 1]
    return out


def float_constants_in_tensors(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            factor = hl.full([rows], 1.5)
        else:
            factor = hl.full([rows], 2.5)
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def int_under_a_name_of_its_own_in_each_arm(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            above = k + 1
            out[rows, 0] = x[rows, 0] * above
        else:
            below = k - 1
            out[rows, 0] = x[rows, 0] * below
        out[rows, 1] = x[rows, 1]
    return out


def tuple_elements_under_names_of_their_own(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        first, second = (x[rows, 0] + 0.0, x[rows, 1] * 2.0)
        if flag[0] > 1:
            first, second = (first * 3.0, second)
        out[rows, 0] = first
        out[rows, 1] = second
    return out


def int_in_a_compile_time_branch(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if n > 2:
            col = k + 1
        else:
            col = k - 1
        out[rows, 0] = x[rows, 0] * col
        out[rows, 1] = x[rows, 1]
    return out


def int_read_in_the_arm_that_binds_it(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        out[rows, 0] = x[rows, 0]
        if flag[0] > 1:
            col = k + 1
            out[rows, 0] = x[rows, 0] * col
        out[rows, 1] = x[rows, 1]
    return out


_SCALAR_HINT = (
    r"a loop or branch that runs on the device merges a scalar only when it is "
    r"a float computed from the kernel's float arguments, not an int, a bool "
    r"or a constant; for a branch, bind the float ahead of it and rebind it in "
    r"one arm\. Keep the value in a tensor \(for example `hl\.full`\), or bind "
    r"it to another name if nothing reads this name afterwards, which in a "
    r"loop includes the next iteration\."
)
_CONTAINER_HINT = (
    r"a loop or branch that runs on the device does not merge a tuple, list or "
    r"dict\. Bind its elements to names of their own\."
)
# What a branch refuses, with the hint of its kind.  The scalars cover the
# three merges of a branch (a name that both arms bind, and a name bound above
# the branch that one arm or the other binds again), an elif chain, and the
# scalars that never merge: an int, a bool, and a constant, which a float can
# be as well (`1 * 1.0`).  A tuple of tensors is no value that a merge takes
# either, in two of the merges, and nor is a list or a dict.  The last two
# are the merges of a loop, which raised the error before and carry the hint
# now: a ``for`` loop that carries an int, a ``while`` loop that carries a
# tuple.
REFUSED = [
    (int_in_both_arms, "col", _SCALAR_HINT),
    (int_in_an_elif_chain, "col", _SCALAR_HINT),
    (int_constants_in_both_arms, "col", _SCALAR_HINT),
    (bool_in_both_arms, "keep", _SCALAR_HINT),
    (bool_in_one_arm_over_a_binding, "keep", _SCALAR_HINT),
    (bool_in_the_other_arm_over_a_binding, "keep", _SCALAR_HINT),
    (float_constants_in_both_arms, "factor", _SCALAR_HINT),
    (tuple_in_both_arms, "held", _CONTAINER_HINT),
    (tuple_in_one_arm_over_a_binding, "held", _CONTAINER_HINT),
    (list_in_both_arms, "held", _CONTAINER_HINT),
    (dict_in_both_arms, "held", _CONTAINER_HINT),
    (int_carried_through_a_for_loop, "col", _SCALAR_HINT),
    (tuple_carried_through_a_while_loop, "held", _CONTAINER_HINT),
]
# What the hints name, and two branches that merge nothing, each on both
# paths.  The ways out of the scalar hint: a float computed from a float
# argument, bound ahead of the branch and rebound in one arm; a tensor for a
# bool and for a constant; and a name of its own in each arm for a value that
# nothing reads behind the branch.  The way out of the container hint: names
# for the elements.  Then a branch that is decided when the kernel is
# compiled, and one whose int does not leave its arm.  A float of an int
# argument that both arms bind merges as well and runs under Triton alone
# (``_TRITON_ALONE``).
COMPILED = [
    float_computed_from_the_float,
    float_computed_from_the_int,
    bool_in_a_tensor,
    float_constants_in_tensors,
    int_under_a_name_of_its_own_in_each_arm,
    tuple_elements_under_names_of_their_own,
    int_in_a_compile_time_branch,
    int_read_in_the_arm_that_binds_it,
]
# Both arms of this kernel bind a float that an int argument makes, to CuTe
# a wider float than a float argument's.  On a device CuTe refuses the kernel
# by name (the join would round the float; the module's docstring), and the
# stand-ins that run CuTe's code here have one float type and would pass it.
_TRITON_ALONE = {float_computed_from_the_int}


def _inputs(flag: float) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    return small_rows(), torch.tensor([flag]), 3, 1.25


def _backend(request: pytest.FixtureRequest) -> str:
    if matchesBackends(["cute"]):
        return "cute"
    request.getfixturevalue("cpu_codegen")
    return "triton"


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize(
    ("fn", "name", "hint"), REFUSED, ids=[fn.__name__ for fn, _name, _hint in REFUSED]
)
def test_what_cannot_be_merged_is_refused_by_name_with_its_hint(
    fn: Callable[..., torch.Tensor],
    name: str,
    hint: str,
    request: pytest.FixtureRequest,
) -> None:
    with pytest.raises(
        exc.CantCombineTypesInControlFlow,
        match=rf"Cannot combine types for '{name}' in control flow: .*\nHint: {hint}",
    ):
        bind_on_cpu(_backend(request), fn, _inputs(2.0))


@skipUnlessBackends(["triton", "cute"])
@pytest.mark.parametrize("flag", [2.0, 0.0])
@pytest.mark.parametrize("fn", COMPILED, ids=lambda fn: fn.__name__)
def test_the_ways_out_and_unmerged_scalars_are_right(
    fn: Callable[..., torch.Tensor],
    flag: float,
    request: pytest.FixtureRequest,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _backend(request)
    if backend == "cute" and fn in _TRITON_ALONE:
        pytest.skip("CuTe refuses a join that would round a float an int makes")
    # One compile for the two paths: they differ in the flag's value only.
    code = default_code_once(backend, fn, _inputs(2.0))
    actual = run_on_cpu(backend, code, _inputs(flag), tmp_path, monkeypatch)
    torch.testing.assert_close(actual, eager_reference(fn, _inputs(flag)))
