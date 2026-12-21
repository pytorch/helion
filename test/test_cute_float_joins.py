"""A device float keeps one type where the paths of CuTe's code join.

The CuTe DSL gives a variable one type where paths come back together:
behind the arms of a run-time ``if`` and around a loop that carries it.  A
device float is a Float32, the type the launcher gives a float argument, and
two things broke that.  A float that both arms bind was first assigned inside
them (``NameError: name 'host_float_0' is not defined``).  And a new value
with a run-time int mixed in is a Float64 to the DSL (``k + 0.0``), so a float
that one arm rebinds, or that a ``for`` or ``while`` loop carries, had two
types (``TYPE_UNSTABLE_JOIN``).  The branch and loop codegen cast a tensor at
these joins and left a float as it was.  A float now joins with a cast that
may widen it and may not round it: a join that keeps or widens the float's
type compiles, and one that would make a Float32 of a Float64 is refused by
name while the DSL traces the kernel (the ``ROUNDED`` kernels).  The generated
code is read, run thread by thread through stand-ins for the DSL's scalars
against the kernel's own Python (ref mode), and compiled by the DSL itself on
the CPU, which is what tells: the stand-ins run Python that the DSL refuses.
"""

from __future__ import annotations

import ast
import re
from typing import TYPE_CHECKING

from cutlass.cutlass_dsl import CuTeDSL
import pytest
import torch

from helion import exc
from helion._testing import skipIfRefEagerMark
from helion._testing.cpu_generated_code import default_code_once
from helion._testing.cpu_generated_code import eager_reference
from helion._testing.cpu_generated_code import small_rows
from helion._testing.cute_dsl_compile import compile_launches
from helion._testing.cute_scalar_threads import run_scalar_threads
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads and runs generated code, which ref mode does not make"),
]


def float_bound_in_both_arms(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            factor = scale + 1.0
        else:
            factor = scale + 2.0
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def float_bound_in_both_arms_with_an_int(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    """Each arm's value is a Float64 to the DSL, and the float is declared
    a Float32."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            factor = scale * k
        else:
            factor = scale * (k + 1)
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def float_bound_in_both_arms_over_a_tensor(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    """Ahead of the ``if`` the variable is an int32 tensor, which both arms
    replace: the float is new there, and the tensor's type is not its
    type."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = flag[0].to(torch.int32)
        if flag[0] > 1:
            factor = scale + 1.0
        else:
            factor = scale + 2.0
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def float_bound_in_both_arms_then_in_one(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            factor = scale + 1.0
        else:
            factor = scale + 2.0
        if flag[0] > 0:
            factor = factor * 2.0
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def float_bound_in_both_arms_then_in_a_while(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 5:
            factor = scale + 1.0
        else:
            factor = scale + 2.0
        count = flag[0]
        while count > 0:
            factor = factor * 3.0
            count = count - 1
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def one_arm_rebinds_with_an_int(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = scale + 1.0
        if flag[0] > 0:
            factor = factor * k
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def other_arm_rebinds_with_an_int(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = scale + 1.0
        if flag[0] > 1:
            out[rows, 1] = x[rows, 1]
        else:
            factor = factor * k
            out[rows, 1] = x[rows, 2]
        out[rows, 0] = x[rows, 0] * factor
    return out


def both_arms_then_one_with_an_int(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        if flag[0] > 1:
            factor = scale + 1.0
        else:
            factor = scale + 2.0
        if flag[0] > 0:
            factor = factor * k
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def for_loop_carries_with_an_int(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = scale + 1.0
        for _cols in hl.tile(n):
            factor = factor + k
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def while_loop_carries_with_an_int(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = scale + 1.0
        count = flag[0]
        while count > 0:
            factor = factor + k
            count = count - 1
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def while_loop_in_an_arm_carries_with_an_int(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = scale + 1.0
        if flag[0] > 0:
            count = flag[0]
            while count > 0:
                factor = factor + k
                count = count - 1
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def arm_in_a_while_loop_rebinds_with_an_int(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = scale + 1.0
        count = flag[0]
        while count > 0:
            if count > 1:
                factor = factor * k
            count = count - 1
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def both_arms_rebind_a_float_bound_above(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = scale * k
        if flag[0] > 1:
            factor = factor * 2.0
        else:
            factor = factor * 3.0
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def both_arms_rebind_a_float_that_a_loop_carries(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = scale * k
        for _cols in hl.tile(n):
            if flag[0] > 1:
                factor = factor * 2.0
            else:
                factor = factor * 3.0
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def one_arm_rebinds_a_wide_float_with_a_narrow_one(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    """The float is a Float64 ahead of the ``if`` and the arm's value a
    Float32: the cast widens it."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = scale * k
        if flag[0] > 0:
            factor = scale + 1.0
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def while_loop_carries_a_wide_float(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        factor = scale * k
        count = flag[0]
        while count > 0:
            factor = factor + k
            count = count - 1
        out[rows, 0] = x[rows, 0] * factor
        out[rows, 1] = x[rows, 1]
    return out


def tensor_carried_by_a_while_loop(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        total = x[rows, 0].to(torch.int32)
        count = flag[0]
        while count > 0:
            total = total + k
            count = count - 1
        out[rows, 0] = total.to(torch.float32)
        out[rows, 1] = x[rows, 1]
    return out


def bf16_tensor_carried_by_a_while_loop(
    x: torch.Tensor, flag: torch.Tensor, k: int, scale: float
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        total = x[rows, 0].to(torch.bfloat16)
        count = flag[0]
        while count > 0:
            total = total * 2.0
            count = count - 1
        out[rows, 0] = total.to(torch.float32)
        out[rows, 1] = x[rows, 1]
    return out


# A float that both arms bind, which is declared ahead of the ``if``: alone,
# where the variable held a tensor ahead of the ``if``, rebound by one arm of
# a second ``if``, and carried by a ``while`` loop.
DECLARED = [
    float_bound_in_both_arms,
    float_bound_in_both_arms_over_a_tensor,
    float_bound_in_both_arms_then_in_one,
    float_bound_in_both_arms_then_in_a_while,
]
# A float that is bound ahead of an ``if`` and that both arms rebind.  An int
# is mixed into its first value, so it is a Float64 there, and the join has
# to leave it one: a Float32 declared for it would round it in every arm, in
# the second kernel on every iteration of a loop that compiled before.
KEPT = [
    both_arms_rebind_a_float_bound_above,
    both_arms_rebind_a_float_that_a_loop_carries,
]
# A join whose cast would round a float: the value has an int mixed in (a
# Float64) and the variable is a Float32 ahead of the join, or is declared
# one.  Either arm of an ``if``, both arms, a ``for`` and a ``while`` loop,
# and a join of each kind inside one of the other.  The code holds the exact
# cast; the DSL refuses the kernel when it traces that cast.
ROUNDED = [
    (float_bound_in_both_arms_with_an_int, {"declared"}),
    (one_arm_rebinds_with_an_int, {"if"}),
    (other_arm_rebinds_with_an_int, {"if"}),
    (both_arms_then_one_with_an_int, {"declared", "if"}),
    (for_loop_carries_with_an_int, {"loop"}),
    (while_loop_carries_with_an_int, {"loop"}),
    (while_loop_in_an_arm_carries_with_an_int, {"if", "loop"}),
    (arm_in_a_while_loop_rebinds_with_an_int, {"if", "loop"}),
]
# A join that keeps a float as it is, with its exact cast: a Float64 that
# both arms rebind, alone and in a loop that carries it; a Float64 that one
# arm rebinds with a Float32, which the cast widens; and a Float64 that a
# ``while`` loop carries.  The last kernel is the guard of what stays: an
# int32 tensor that a ``while`` loop carries, which a ``for`` loop would
# cast, compiled without a cast before and is left that way.
JOINS = [
    (both_arms_rebind_a_float_bound_above, {"if"}),
    (both_arms_rebind_a_float_that_a_loop_carries, {"if", "loop"}),
    (one_arm_rebinds_a_wide_float_with_a_narrow_one, {"if"}),
    (while_loop_carries_a_wide_float, {"loop"}),
    (tensor_carried_by_a_while_loop, set()),
]
CASES = [*DECLARED, *(fn for fn, _joins in JOINS)]


def _inputs(flag: float) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    return small_rows(), torch.tensor([flag]), 3, 1.25


def _code(fn: Callable[..., torch.Tensor]) -> str:
    """The CuTe code of ``fn`` at its default config, generated once: the
    flags differ in value only."""
    return default_code_once("cute", fn, _inputs(2.0))


def _first_bound_in_both_arms(code: str) -> list[str]:
    """The names that both arms of an ``if`` assign, that are read behind it
    and that nothing assigns ahead of it in their function."""

    def names(nodes: list[ast.stmt], ctx: type[ast.expr_context]) -> set[str]:
        return {
            node.id
            for statement in nodes
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ctx)
        }

    found = []

    def visit(block: list[ast.stmt], ahead: set[str], behind: set[str]) -> None:
        """``block`` with the names assigned ahead of it and read behind it;
        an ``if`` inside a loop or an arm is looked at as well."""
        for index, statement in enumerate(block):
            before = ahead | names(block[:index], ast.Store)
            after = behind | names(block[index + 1 :], ast.Load)
            if isinstance(statement, ast.If):
                both = names(statement.body, ast.Store) & names(
                    statement.orelse, ast.Store
                )
                found.extend(sorted((both & after) - before))
            if isinstance(statement, (ast.If, ast.For, ast.While)):
                visit(statement.body, before, after)
                visit(statement.orelse, before, after)

    for function in ast.walk(ast.parse(code)):
        if isinstance(function, ast.FunctionDef):
            visit(
                function.body, {argument.arg for argument in function.args.args}, set()
            )
    return found


def test_an_if_inside_a_loop_is_looked_at() -> None:
    """The check itself: a name that both arms first assign inside a loop
    is found, and is not once it is assigned ahead of the ``if``."""
    loop = "def f(a):\n    for i in a:\n{0}        if i:\n            v = 1\n        else:\n            v = 2\n        a = v\n"
    assert _first_bound_in_both_arms(loop.format("")) == ["v"]
    assert _first_bound_in_both_arms(loop.format("        v = 0\n")) == []


@pytest.mark.parametrize("fn", DECLARED, ids=lambda fn: fn.__name__)
def test_a_float_that_both_arms_bind_is_declared_ahead_of_the_if(
    fn: Callable[..., torch.Tensor],
) -> None:
    assert _first_bound_in_both_arms(_code(fn)) == []


def test_a_float_that_replaces_a_tensor_in_both_arms_is_declared_a_float32() -> None:
    """The variable's value ahead of the ``if`` is no float: the arms cast
    to a Float32 declared for the float, not to the type of that value (an
    int32 would truncate the float, which the stand-ins do not see: their
    cast keeps the value)."""
    code = _code(float_bound_in_both_arms_over_a_tensor)
    assert "_before_if" not in code
    assert len(re.findall(r"^ +\w+ = cutlass\.Float32\(0\)$", code, re.MULTILINE)) == 1
    assert code.count(", cutlass.Float32(0), exact=True)") == 2


def test_a_16_bit_tensor_carried_by_a_while_loop_compiles_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``while`` loop casts no tensor it carries, and the DSL takes the
    loop: the emitted value keeps its 16-bit type through the body.  (The
    stand-ins have no 16-bit type, so the values are not run here.)

    The one compile also shows where the DSL writes what it is asked to
    keep.  Its dump directory is by default the working directory of the
    process when the DSL was set up (a checkout's root under pytest), and
    its default compile options keep a dump that an earlier compile of the
    process switched on.  The helper gives each compile options of its own,
    with the generated module's directory for the dump: a kept PTX is
    written there, a directory with a space in its name too, and not into
    the DSL's own dump directory."""
    fn = bf16_tensor_carried_by_a_while_loop
    code = _code(fn)
    assert "_cute_join_cast" not in code
    default = tmp_path / "default"
    generated = tmp_path / "generated files"
    default.mkdir()
    generated.mkdir()
    source = generated / f"{fn.__name__}.py"
    source.write_text(code)
    envar = CuTeDSL._get_dsl().envar
    monkeypatch.setattr(envar, "keep_ptx", True)
    monkeypatch.setattr(envar, "dump_dir", str(default))
    (module,) = compile_launches(source, fn.__name__, _inputs(2.0))
    assert module
    assert not list(default.iterdir())
    assert len(list(generated.glob("*.ptx"))) == 1


@pytest.mark.parametrize("fn", KEPT, ids=lambda fn: fn.__name__)
def test_a_float_bound_ahead_of_the_if_keeps_the_type_it_had(
    fn: Callable[..., torch.Tensor],
) -> None:
    """Both arms cast to an alias of the earlier value, which also defines
    the name ahead of the ``if``; no Float32 is declared for it."""
    code = _code(fn)
    assert _first_bound_in_both_arms(code) == []
    assert "cutlass.Float32(0)" not in code
    in_the_arms = re.findall(
        r"_cute_join_cast\(\w+, (\w+_before_if\w*), exact=True\)", code
    )
    assert len(in_the_arms) == 2 and len(set(in_the_arms)) == 1


def _casts(code: str) -> set[str]:
    """The kinds of the exact casts in ``code``: to an alias of the float
    taken ahead of an ``if`` or a loop, or to a Float32 declared for a
    float that both arms first bind."""
    aliases = re.findall(
        r"_cute_join_cast\(.*, \w+_before_(if|loop)\w*, exact=True\)", code
    )
    declared = ", cutlass.Float32(0), exact=True)" in code
    return {*aliases, *(["declared"] if declared else [])}


@pytest.mark.parametrize(
    ("fn", "joins"), JOINS, ids=[fn.__name__ for fn, _joins in JOINS]
)
def test_a_float_that_a_join_rebinds_is_cast_to_the_type_it_had(
    fn: Callable[..., torch.Tensor], joins: set[str]
) -> None:
    """The value is cast to an alias of the float taken ahead of the ``if``
    or the loop, whose type only the DSL's tracing knows.  The cast of a
    float is exact, and no cast of a float is left that is not."""
    code = _code(fn)
    assert _casts(code) == joins
    assert code.count("_cute_join_cast(") == code.count(", exact=True)")


@pytest.mark.parametrize(
    ("fn", "joins"), ROUNDED, ids=[fn.__name__ for fn, _joins in ROUNDED]
)
def test_the_dsl_refuses_a_join_that_would_round_a_float(
    fn: Callable[..., torch.Tensor], joins: set[str], tmp_path: Path
) -> None:
    """A float is a double in Python until a tensor takes it.  The DSL
    keeps one type for a variable across a branch or a loop, and a Float64
    cast to a Float32 there is another value (in a float64 kernel as it
    stands, in any kernel after the next operation on the float): the exact
    cast in the code refuses it when the DSL traces the kernel."""
    code = _code(fn)
    assert _casts(code) == joins
    source = tmp_path / f"{fn.__name__}.py"
    source.write_text(code)
    with pytest.raises(exc.BackendUnsupported, match="would round the value"):
        compile_launches(source, fn.__name__, _inputs(2.0))


# Three flags per kernel, for the paths behind its joins: either arm of the
# first ``if`` and a second ``if`` taken (flags 2 and 1) and not (flag 0); a
# ``while`` loop with two iterations, one and none.  The code of a kernel is
# generated once (``_code``); a case only runs it through the stand-ins.
@pytest.mark.parametrize("flag", [2.0, 1.0, 0.0])
@pytest.mark.parametrize("fn", CASES, ids=lambda fn: fn.__name__)
def test_the_float_holds_what_python_gives_it(
    fn: Callable[..., torch.Tensor], flag: float
) -> None:
    actual = run_scalar_threads(_code(fn), _inputs(flag))
    torch.testing.assert_close(actual, eager_reference(fn, _inputs(flag)))


# One compile per kernel: the DSL is what refused each of them.
@pytest.mark.parametrize("fn", CASES, ids=lambda fn: fn.__name__)
def test_the_dsl_compiles_a_float_at_a_join(
    fn: Callable[..., torch.Tensor], tmp_path: Path
) -> None:
    """The CuTe DSL stages the kernel: no device, no JIT engine."""
    source = tmp_path / f"{fn.__name__}.py"
    source.write_text(_code(fn))
    (module,) = compile_launches(source, fn.__name__, _inputs(2.0))
    assert module
