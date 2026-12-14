"""The conversions to bfloat of floats that are bfloat values
(``metal/exact_bf16.py``), on the AST the lane passes leave."""

from __future__ import annotations

import ast

import pytest

from helion._compiler.metal.exact_bf16 import convert_exact_bf16_casts
from helion._compiler.metal.mpp_matmul import BIND
from helion._testing import skipUnlessBackends

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def _values(stmts: list[ast.stmt]) -> dict[str, str]:
    """Each assigned name's value, as source."""
    return {
        ast.unparse(stmt.targets[0]): ast.unparse(stmt.value)
        for stmt in stmts
        if isinstance(stmt, ast.Assign)
    }


def _select_chain(name: str, levels: int) -> str:
    """``levels`` selects, each between the last one and itself, and a
    conversion of the last to ``name``: each select's bits appear twice in
    the next."""
    lines = [f"{name}_0 = v_0"]
    for i in range(levels):
        lines += [
            f"{name}_t{i} = d > {i}",
            f"{name}_{i + 1} = {name}_{i} if {name}_t{i} else {name}_{i}",
        ]
    lines.append(f"{name} = helion_bf16_cast(static_cast(float, {name}_{levels}))")
    return "\n".join(lines) + "\n"


def test_follows_aliases_no_deeper_than_its_depth() -> None:
    # A negation of the last of 300 aliases of a float: past the followed
    # depth, the conversion rounds.
    lines = ["load = _helion_masked(tl.load(x + j), mask, 0)"]
    lines.append("a_0 = static_cast(float, load)")
    lines += [f"a_{i + 1} = a_{i}" for i in range(300)]
    lines.append("near = helion_bf16_cast(-a_2)")
    lines.append("far = helion_bf16_cast(-a_300)")
    # Two names assigned from each other: the walk ends at its depth.
    lines += ["c = d", "d = c", "loop = helion_bf16_cast(-c)"]
    got = _values(
        convert_exact_bf16_casts(
            ast.parse("\n".join(lines)).body, frozenset({"x"}), frozenset()
        )
    )
    assert got["near"].startswith("as_type(bfloat, ")
    assert got["far"].startswith("helion_bf16_cast(")
    assert got["loop"].startswith("helion_bf16_cast(")


def test_converts_only_values_that_are_bfloat_values() -> None:
    # A lane copy's conversions after the masked loads' selects: x holds
    # bfloat elements, f bool ones and h half ones.
    body = ast.parse(
        (
            """
load = _helion_masked(tl.load(x + j), mask, 0)
c = d > 1
v_0 = static_cast(float, load)
widened = helion_bf16_cast(static_cast(float, v_0))
product = v_0 * 2.5
rounded = helion_bf16_cast(static_cast(float, product))
v_1 = static_cast(float, rounded)
picked = v_0 if c else v_1
select = helion_bf16_cast(static_cast(float, picked))
test = helion_bf16_cast(static_cast(float, v_0 > v_1))
neg = helion_bf16_cast(-v_0)
v_2 = static_cast(decltype(v_0), -v_0)
negated = helion_bf16_cast(static_cast(float, v_2))
inf = helion_bf16_cast(static_cast(float, float('-inf')))
one = helion_bf16_cast(static_cast(float, 1))
s0 = x[0]
scalar = helion_bf16_cast(static_cast(float, s0))
filled = _helion_masked(tl.load(x + j), mask, 0.1)
other = helion_bf16_cast(static_cast(float, filled))
guarded = tl.load(x + i, mask, other=0)
branch = helion_bf16_cast(static_cast(float, guarded))
floated = tl.load(x + i, mask, other=0.5)
float_other = helion_bf16_cast(static_cast(float, floated))
plain = tl.load(x + i)
unmasked = helion_bf16_cast(static_cast(float, plain))
acc = static_cast(float, 0)
acc = acc + v_0
carry = helion_bf16_cast(acc)
flag = _helion_masked(tl.load(f + j), mask, 0)
kept = helion_bf16_cast(static_cast(float, flag))
lh = _helion_masked(tl.load(h + j), mask, 0)
half = helion_bf16_cast(static_cast(float, lh))
tenth = helion_bf16_cast(static_cast(float, 0.1))
tiny = helion_bf16_cast(static_cast(float, 1e-39))
wide = helion_bf16_cast(static_cast(float, static_cast(long, v_0)))
param = helion_bf16_cast(s)
peak = helion_bf16_cast(c10.metal.max(v_0, v_1))
picked_late = v_0 if late else v_1
late = d > 0
late = e > 0
moved = helion_bf16_cast(static_cast(float, picked_late))
negated_bool = helion_bf16_cast(static_cast(float, -(v_0 > v_1)))
zero = 0
negated_int = helion_bf16_cast(static_cast(float, -zero))
one_or_zero = 1 if c else 0
negated_select = helion_bf16_cast(static_cast(float, -one_or_zero))
finite = helion_bf16_cast(static_cast(float, float('1.5')))
bound_t = d > 2
picked_bound = v_0 if bound_t else v_1
{BIND}('bound_t', e)
rebound = helion_bf16_cast(static_cast(float, picked_bound))
"""
        ).replace("{BIND}", BIND)
        + _select_chain("shallow", 1)
        + _select_chain("deep", 8)
    ).body
    got = _values(convert_exact_bf16_casts(body, frozenset({"x"}), frozenset({"f"})))
    rounds = {
        name: got[name] for name in got if got[name].startswith("helion_bf16_cast(")
    }
    # A bfloat value is copied; selects and negations work on bits.
    assert got["widened"] == "load"
    assert got["select"] == (
        "as_type(bfloat, as_type(ushort, load) if c else as_type(ushort, rounded))"
    )
    assert (
        got["test"] == "as_type(bfloat, static_cast(ushort, 16256 if v_0 > v_1 else 0))"
    )
    flipped = "as_type(bfloat, static_cast(ushort, as_type(ushort, load) ^ 32768))"
    assert got["neg"] == flipped
    assert got["negated"] == flipped
    assert got["inf"] == "as_type(bfloat, static_cast(ushort, 65408))"
    assert got["one"] == "as_type(bfloat, static_cast(ushort, 16256))"
    assert got["kept"] == "as_type(bfloat, static_cast(ushort, 16256 if flag else 0))"
    assert got["scalar"] == "s0"
    assert got["unmasked"] == "plain"
    assert got["branch"] == "guarded"
    assert got["shallow"].startswith("as_type(bfloat, ")
    assert set(rounds) == {
        "rounded",  # a product of bfloats rounds
        "other",  # a float masked-off value makes the select float
        "float_other",
        "carry",  # assigned twice: a loop's carry
        "half",  # a half needs 11 significant bits
        "tenth",
        "tiny",  # a subnormal literal stays with the rounding
        "wide",  # an integer of unknown range
        "param",  # a scalar of the launch
        "peak",
        "moved",  # its select's test reads a name assigned again
        "negated_bool",  # a bool negates as an integer
        "negated_int",  # and so does an integer
        "negated_select",
        "rebound",  # its select's test an element loop binds again
        "finite",
        "deep",  # past the node budget
    }


def test_leaves_kernels_without_bfloat_values_alone() -> None:
    body = ast.parse("y = helion_bf16_cast(static_cast(float, a * b))").body
    assert convert_exact_bf16_casts(body, frozenset({"a", "b"}), frozenset()) is body
