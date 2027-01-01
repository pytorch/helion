"""Loop variables that Triton's frontend would take for unchanged
(``helion/_compiler/triton/loop_starts.py``).

The native execution tests are in ``test_control_flow.py``."""

from __future__ import annotations

import ast
import re
import textwrap
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.ast_extension import statement_from_string
from helion._compiler.triton.backend import TritonBackend
from helion._compiler.triton.loop_starts import Surroundings
from helion._compiler.triton.loop_starts import name_loop_starts_apart
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

    from helion._compiler.device_function import DeviceFunction

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["triton"])]


def _same(value: torch.Tensor) -> torch.Tensor:
    return value


def _starts_apart(source: str, around: Surroundings | None = None) -> list[str]:
    """The names that get a start of their own, in order, those inside a loop
    behind its variable, as in ``t:b``."""
    around = around or Surroundings()
    statements = name_loop_starts_apart(ast.parse(source).body, lambda: around)
    found = []

    def visit(body: list[ast.stmt], loop: str) -> None:
        for statement in body:
            text = ast.unparse(statement)
            if match := re.fullmatch(r"(\w+) = tl\.where\(True, \1, \1\)", text):
                found.append(loop + match[1])
            inner = loop
            if isinstance(statement, ast.For):
                inner = f"{ast.unparse(statement.target)}:"
            for arm in ("body", "orelse"):
                visit(getattr(statement, arm, []), inner)

    visit(statements, "")
    return found


@pytest.mark.parametrize(
    ("source", "names"),
    [
        # The value of the pass before: ``last = a`` assigns what it holds.
        ("last = a\nfor t in tl.range(4):\n    last = a\n    a = a + 1", ["last"]),
        # Two names swap, in one statement and through a third.
        ("b = a\nfor t in tl.range(4):\n    a, b = b, a + b", ["a"]),
        ("b = a\nfor t in tl.range(4):\n    c = a\n    a = b\n    b = c + b", ["a"]),
        # The copies of the two names that Helion makes in a loop.
        (
            """
            b = a
            for t in tl.range(4):
                a_copy = a
                b_copy = b
                b = a_copy + b_copy
                a = b_copy
            """,
            ["a"],
        ),
        # A loop and a branch inside the loop hide the change as well.
        (
            """
            b = a
            for s in tl.range(2):
                for t in tl.range(2):
                    b = a
                    a = a + 1
            """,
            ["b"],
        ),
        (
            """
            b = a
            for t in tl.range(4):
                if flag > 0:
                    b = a
                    a = a + 1
            """,
            ["b"],
        ),
        # A cast to the type that the value has returns the value, and one to
        # another type does not.
        (
            "b = a.to(tl.float32)\nfor t in tl.range(4):\n    b = a\n    a = a + 1",
            ["b"],
        ),
        (
            """
            last = a
            for t in tl.range(4):
                last = a
                a_int = a.to(tl.int32)
                a = a_int.to(tl.float32)
            """,
            ["last"],
        ),
        # A name that only the loop's condition reads.
        ("b = a\nwhile b < 4:\n    b = tl.cast(a, tl.float32)\n    a = a + 1", ["b"]),
        # Three names in a ring.
        (
            "b = a\nc = a\nfor t in tl.range(4):\n    a, b, c = b, c, a + 1",
            ["a", "b"],
        ),
        # Only the inner loop starts from one value. With its start there, Triton
        # sees that the outer loop changes ``a``.
        (
            """
            for s in tl.range(2):
                b = a
                for t in tl.range(2):
                    b = a
                    a = a + 1
            """,
            ["s:b"],
        ),
        (
            """
            for s in tl.range(2):
                c = a
                for t in tl.range(2):
                    a = c
                    c = c + 1
            """,
            ["s:a"],
        ),
        # Triton unrolls ``s``: the first copy of the inner loop starts from one
        # value, and so does the loop behind.
        (
            """
            b = a
            for s in tl.static_range(2):
                for t in tl.range(2):
                    b = a
                    a = a + 1
            """,
            ["s:b"],
        ),
        (
            """
            b = a + 1
            for s in tl.static_range(0, 2):
                b = a
            for t in tl.range(4):
                b = a
                a = a + 1
            """,
            ["b"],
        ),
    ],
)
def test_a_name_that_triton_misses_gets_a_start_of_its_own(
    source: str, names: list[str]
) -> None:
    source = textwrap.dedent(source).strip("\n")
    behind = "" if "while" in source else "\ntl.store(y, a, b, c, last)"
    assert _starts_apart(f"a = tl.load(x)\nt = 0\n{source}{behind}") == names


@pytest.mark.parametrize(
    "source",
    [
        # Each name has a start of its own.
        "b = a + 0\nfor t in tl.range(4):\n    a, b = b, a + b",
        "b = tl.zeros([8], tl.float32)\nfor t in tl.range(4):\n    b = a\n    a = a + 1",
        # Both arms assign the name: Triton makes a new value of it.
        """
b = a
for t in tl.range(4):
    if flag > 0:
        b = a
    else:
        b = a
    a = a + 1
""",
        # So does a branch in the arm that a constant decides.
        """
b = a
for t in tl.range(4):
    if flag > 0:
        if True:
            b = a
    else:
        b = a
    a = a + 1
""",
        # And a loop in the arm that Triton unrolls.
        """
b = a
for t in tl.range(4):
    if flag > 0:
        for s in tl.static_range(1):
            b = a
    else:
        b = a
    a = a + 1
""",
        # Triton sees that the names change.
        "b = a\nfor t in tl.range(4):\n    a = a + 1\n    b = b * 2",
        "b = a\nfor t in tl.range(4):\n    a = a + 1\n    b = a",
        # The names do not change.
        "b = a\nfor t in tl.range(4):\n    b_copy = b\n    b = b_copy\n    c = a + b",
        "for t in tl.range(4):\n    b = a\n    a = b + 1",
        # Each pass assigns the value from ahead of the loop, or swaps equal ones.
        "b = a\nfor t in tl.range(4):\n    b = a\n    c = b + t",
        "b = a\nfor t in tl.range(4):\n    a, b = b, a",
        # An arm hands a name its own value, cast to its own type.
        """
b = a
for t in tl.range(4):
    b_copy = b
    if flag > 0:
        b_before = b
        b = b_copy.to(b_before.dtype)
""",
        # Triton sees that a cast to another type gives another value.
        "for t in tl.range(4):\n    b = tl.cast(a, tl.int32)\n    a = b.to(tl.float32)",
        # Nothing reads the name that Triton misses.
        "last = a\nfor t in tl.range(4):\n    last = a\n    a = a + 1",
        # Each pass, and a later loop, assigns the name ahead of reading it.
        """
last = a
for t in tl.range(4):
    last = a
    a = a + last
for t in tl.range(4):
    last = a + t
    a = a + last
""",
        # Triton unrolls the loop.
        "b = a\nfor t in tl.static_range(4):\n    b = a\n    a = a + 1",
        # The loop's own variable is new in every pass.
        "for t in tl.range(4):\n    a = a + t\nb = t\nfor t in tl.range(4):\n    b = t",
        # No loop.
        "b = a\nif flag > 0:\n    b = a\n    a = a + 1",
        "b = a\nb = a\na = a + 1",
    ],
)
def test_other_loops_keep_their_code(source: str) -> None:
    kept = "\ntl.store(y, a)" if "last" in source else "\ntl.store(y, a, b)"
    source = f"a = tl.load(x)\n{source}{kept}"
    assert _starts_apart(source) == []
    statements = name_loop_starts_apart(ast.parse(source).body)
    assert ast.unparse(ast.Module(statements, [])) == ast.unparse(ast.parse(source))


def test_code_that_writes_the_index_of_a_tile_stays_as_it_is() -> None:
    # ``i`` stands for the index. With a start for ``j`` ahead of the first loop,
    # Triton would see that the second one gives ``i`` another value.
    source = """
i = a
j = i
k = j
for s in tl.range(3):
    j = k
    k = 7 - k
for t in tl.range(2):
    i = j
    j = 7 - j
tl.store(y, i, j, k)
"""
    assert _starts_apart(source) == ["j"]
    assert _starts_apart(source, Surroundings(keeps_its_code=True)) == []


@pytest.mark.parametrize("last", [0, 1, 2])
def test_a_branch_on_the_counter_of_an_unrolled_loop(last: int) -> None:
    # Triton decides ``if s == ...`` in each pass. ``b`` ends as ``a`` if the last
    # pass takes that arm, and an arm that no pass takes is not looked at.
    source = f"""
b = a
for s in tl.static_range(3):
    if s == {last}:
        b = a
    elif s < 5:
        b = a + s
    else:
        for u in tl.static_range(8 // 0):
            b = a
for t in tl.range(4):
    b = a
    a = a + 1
tl.store(y, b)
"""
    assert _starts_apart(source) == (["b"] if last == 2 else [])


@pytest.mark.parametrize(
    ("between", "body", "needed"),
    [
        ("", "b = c", False),
        # Nothing needs what is computed from it.
        ("b = tl.maximum(b, c) + 1", "b = c", False),
        ("d, c = b, c + 1", "b = c", False),
        ("d = tl.load(z + b)", "b = c", False),
        # The branch may leave the value, and then the loop replaces it.
        ("if flag > 0: b = c", "b = c", False),
        ("", "if flag > 0: b = c\n    else: b = c + 1", False),
        ("d = tl.full([], 0, b.dtype)", "b = c", False),
        ("tl.store(z, b)", "b = c", True),
        ("d = b + 1\ntl.store(z, d)", "b = c", True),
        ("d = helper(b)", "b = c", True),
        # So does the condition of a branch, if the branch computes something.
        ("if b > 0:\n    tl.store(z, c)", "b = c", True),
        ("if b > 0:\n    d = c", "b = c", False),
        ("for u in tl.range(0, b):\n    d = c", "b = c", False),
        ("", "if flag > 0: b = c", True),
        # An effect in what decides a branch or a loop that computes nothing.
        ("if tl.atomic_add(z, b) > 0:\n    d = c", "b = c", True),
        ("for u in tl.range(0, tl.atomic_add(z, b)):\n    d = c", "b = c", True),
        ("if tl_math.exp(b) > 0:\n    d = c", "b = c", False),
        # Only the compiler runs it.
        ("if b > 0:\n    tl.static_assert(c.dtype == a.dtype)", "b = c", False),
        # Code that no pass reaches.
        ("for u in tl.static_range(0):\n    tl.store(z, b)", "b = c", False),
        ("for u in tl.range(3, 3):\n    tl.store(z, b)", "b = c", False),
        (
            "for u in tl.static_range(2):\n    if u == 5: tl.store(z, b)",
            "b = c",
            False,
        ),
        ("for u in tl.static_range(2):\n    if u == 1: tl.store(z, b)", "b = c", True),
    ],
)
def test_a_value_that_nothing_needs_gets_no_start(
    between: str, body: str, needed: bool
) -> None:
    # With a start, ``b`` comes out of the ``while`` loop. If only the ``for`` loop
    # refers to it, a pass of Triton's own then loses the value that this loop
    # gives it.
    source = f"""
b = a
while s < 2:
    b = a
    a = a + 1
    s = s + 1
{between}
for t in tl.range(0, {{passes}}):
    {body}
    c = c + 1
tl.store(y, b)
"""
    assert _starts_apart(source.format(passes=3)) == (["b"] if needed else [])
    # A loop that may have no pass leaves the value.
    assert _starts_apart(source.format(passes="n")) == ["b"]


@pytest.mark.parametrize(
    "statement",
    [
        # The fourth argument is the number of stages.
        "for u in tl.range(0, 4, 1, 2):\n        c = c + 1",
        "for u in tl.range(4, num_stages=2):\n        c = c + 1",
        "c = tl.where(True, c + 1, c)",
        # Triton skips the arm. Its passes are too many to follow.
        """if c.dtype == tl.float16:
        for u in tl.static_range(30, 31):
            for v in tl.static_range(1 << u):
                c = c + 1""",
    ],
)
def test_the_code_around_a_start(statement: str) -> None:
    source = f"""
b = a
for t in tl.range(4):
    b = a
    a = a + 1
    {statement}
tl.store(y, b, c)
"""
    assert _starts_apart(source) == ["b"]


@pytest.mark.parametrize(
    ("start", "is_operand"),
    [
        # Of a scalar.
        ("tl.full([], a, tl.float32)", True),
        ("tl.full([], a[0], tl.float32)", True),
        ("tl.reshape(a, [])", True),
        ("tl.reshape(a, [], can_reorder=False)", True),
        ("tl.expand_dims(a, [])", True),
        ("tl.broadcast_to(a, [])", True),
        ("tl.cast(tl.reshape(a, []), tl.float32)", True),
        # Of an unsigned one.
        ("tl_math.abs(a)", True),
        ("a[0]", True),
        ("a or c", True),
        ("+a", True),
        ("tl.expand_dims(a, -1)", False),
        ("tl.full([8], a, tl.float32)", False),
        ("tl.reshape(a, [8, 1])", False),
        ("tl.maximum(a, a)", False),
        ("combine_0(a, a)", False),
        ("a[:, None]", False),
        ("tl.full([], 0.5, tl.float32)", False),
        ("tl.full([], s, tl.float32)", False),
    ],
)
def test_expressions_that_give_an_operand(start: str, is_operand: bool) -> None:
    source = f"b = {start}\nfor t in tl.range(4):\n    b = a\n    a = a + 1"
    assert _starts_apart(f"{source}\ntl.store(y, b)") == ["b"] * is_operand


def test_a_loop_that_no_pass_reaches() -> None:
    source = """
b = a
for u in tl.range(3, 3):
    for t in tl.range(4):
        b = a
        a = a + 1
tl.store(y, b)
"""
    assert _starts_apart(source) == []


# The snippet and tile-index bypass must apply the same safety proof
# to every overwritten, read-before-write and possibly empty body.
@pytest.mark.parametrize(
    ("bounds", "body", "sever"),
    [
        ("3", "a = b", True),
        ("3", "a, b = b, b * 2", True),
        ("0", "a = b", False),
        ("n", "a = b", False),
        ("3", "a, b = b, a + b", False),
        ("3", "if flag: a = b", False),
        ("3", "tl.store(z, a)\n    a = b", False),
        ("3", "if a > 0: a = b\n    else: a = c", False),
    ],
)
@pytest.mark.parametrize("keeps", [False, True])
def test_only_a_definitely_overwritten_while_result_gets_a_zero(
    bounds: str, body: str, sever: bool, keeps: bool
) -> None:
    source = f"""
a = tl.load(x)
b = a + 1
while tl.atomic_add(p, 1) < 2:
    a = b
for i in tl.range({bounds}):
    {body}
    b = b * 2
tl.store(y, a)
"""
    around = Surroundings(keeps_its_code=keeps, tensors=frozenset({"a", "b"}))
    statements = name_loop_starts_apart(ast.parse(source).body, lambda: around)
    code = ast.unparse(ast.Module(statements, []))
    assert code.count("tl.atomic_add") == 1
    assert ("a = tl.zeros_like(a)" in code) == sever
    assert "tl.zeros_like(b)" not in code


@skipIfRefEager("checks compiled Triton IR")
@pytest.mark.parametrize(
    "variant", ["plain", "zero", "snippet", "copy", "restore", "transfer"]
)
def test_a_for_loop_replacing_a_while_result_keeps_its_last_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def kernel(x: torch.Tensor, mode: hl.constexpr) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            a = x[tile]
            if mode == "zero":
                a = hl.zeros([tile], dtype=x.dtype)
                b = x[tile] + 1
            elif mode == "snippet" or mode == "copy":
                b = hl.inline_triton("tmp = {0} + 1\ntmp", args=(a,), output_like=a)
            else:
                b = a + 1
            steps = hl.full([], 0, dtype=torch.int32)
            while steps < 2:
                a = b
                steps = steps + 1
            if mode == "restore":
                # This reassigns the name but leaves its SSA value intact.
                hl.inline_triton("tmp = {0}\n{0} = tmp", args=(a,), output_like=None)
            if mode == "copy" or mode == "transfer":
                if mode == "transfer":
                    # A snippet can also change a different carry, and
                    # use a builtin name as its temporary.
                    last = b + 1
                    hl.inline_triton(
                        "isinstance = {0}\n{1} = isinstance",
                        args=(a, last),
                        output_like=None,
                    )
                else:
                    last = a
                for _ in range(3):
                    last = b
                    b = b * 2
                out[tile] = last
            else:
                for _ in range(3):
                    a = b
                    b = b * 2
                out[tile] = a
        return out

    x = torch.arange(64, dtype=torch.float32)
    args = (x, variant)
    bound = cpu_bind(kernel, args)
    for size in (1, 8, 32) if variant == "plain" else (8,):
        code = bound.to_code(helion.Config(block_sizes=[size]))
        assert "tl.zeros_like(" in code
        actual = interpret_triton_selection(
            code, args, tmp_path / f"kernel{size}.py", monkeypatch
        )
        torch.testing.assert_close(actual, 4 * (x + 1))
        # The interpreter alone passed before the fix. In optimized TTGIR
        # all the multiplies had disappeared and the store wrote x + 1.
        if compiles_for_nvidia():
            ir, _ = compile_ttgir(code, args, tmp_path / f"compiled{size}.py")
            assert "arith.mulf" in ir, ir


@skipIfRefEager("checks compiled Triton IR")
@pytest.mark.parametrize("outlined", [False, True])
def test_inline_loop_can_reuse_a_while_result_as_a_tuple(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outlined: bool
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def kernel(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            a = x[tile]
            b = a + 1
            steps = hl.full([], 0, dtype=torch.int32)
            while steps < 2:
                a = b
                steps = steps + 1
            out[tile] = hl.inline_triton(
                "{0} = ({0}, {0})\n"
                "for j in tl.range(2):\n"
                "    {0} = ({1} + 1, {1} + 2)\n"
                "{0}[0]",
                args=(a, b),
                output_like=b,
            )
        return out

    if outlined:
        # Run the same body through both copies made by the outliner.
        # The loop pass runs on the helper when it is emitted.
        pipeline = TritonBackend.pipeline_loops

        def outline(
            backend: TritonBackend, body: list[ast.stmt], function: DeviceFunction
        ) -> list[ast.stmt]:
            if function.triton_outlined_helpers:
                return pipeline(backend, body, function)
            name, args = function.register_triton_outlined_helper("outlined", body)
            return [statement_from_string(f"{name}({', '.join(args)})")]

        monkeypatch.setattr(TritonBackend, "pipeline_loops", outline)

    x = torch.arange(64, dtype=torch.float32)
    code = cpu_bind(kernel, (x,)).to_code(helion.Config(block_sizes=[8]))
    assert ("def outlined(" in code) == outlined
    assert "tl.zeros_like(" not in code
    actual = interpret_triton_selection(code, (x,), tmp_path / "inline.py", monkeypatch)
    torch.testing.assert_close(actual, x + 2)
    if compiles_for_nvidia():
        compile_ttgir(code, (x,), tmp_path / "compiled.py")


def test_an_overwrite_ends_the_dependency_on_a_while_result() -> None:
    source = """
while cond:
    a = b
a = c
for i in tl.range(3):
    a = b
tl.store(y, a)
"""
    around = Surroundings(keeps_its_code=True, tensors=frozenset({"a"}))
    statements = name_loop_starts_apart(ast.parse(source).body, lambda: around)
    assert "tl.zeros_like(" not in ast.unparse(ast.Module(statements, []))


@skipIfRefEager("checks compiled Triton IR")
def test_a_static_counter_can_leave_a_while_result_live_on_only_one_visit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(static_shapes=True, autotune_effort="none")
    def kernel(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty([2, x.size(0)], device=x.device, dtype=x.dtype)
        for tile in hl.tile(x.size(0)):
            for k in range(2):
                a = x[tile]
                b = a + 1
                steps = hl.full([], 0, dtype=torch.int32)
                while steps < 2:
                    a = b
                    steps = steps + 1
                for _ in range(3 * k):
                    a = b
                    b = b * 2
                out[k, tile] = a
        return out

    x = torch.arange(8, dtype=torch.float32)
    code = cpu_bind(kernel, (x,)).to_code(
        helion.Config(block_sizes=[8], static_ranges=[True])
    )
    assert "tl.static_range(" in code and "tl.zeros_like(" in code
    actual = interpret_triton_selection(
        code, (x,), tmp_path / "counted.py", monkeypatch
    )
    torch.testing.assert_close(actual, torch.stack((x + 1, 4 * (x + 1))))
    if compiles_for_nvidia():
        ir, _ = compile_ttgir(code, (x,), tmp_path / "compiled.py")
        assert "arith.mulf" in ir, ir


@skipIfRefEager("ref eager mode generates no code")
@pytest.mark.parametrize(
    ("snippet", "starts"),
    [
        ("{0} + 1", True),
        ("{0}", True),
        ("({0}, {0})[1]", False),
        ("tl.abs({0})", False),
        ("{0} if {0}.dtype == tl.float32 else {0} + 1", False),
        # Triton does not visit the loop.
        (
            """
            if {0}.dtype == tl.float16:
                for u in tl.static_range(*(0, 2)):
                    pass
            {0}
            """,
            False,
        ),
        ("(total := {0} + 1)", False),
        ("total = {0} + 1\ntotal", False),
    ],
)
def test_a_snippet_beyond_arithmetic_keeps_the_code_of_its_kernel(
    snippet: str, starts: bool
) -> None:
    # KNOWN_GAPS.md, triton-loop-variable-lost-beside-a-snippet.
    @helion.kernel(static_shapes=True)
    def fn(x: torch.Tensor, source: hl.constexpr) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            value = hl.inline_triton(source, args=(x[tile],), output_like=x[tile])
            last = value
            for _i in range(3):
                last = value
                value = value + 1
            out[tile] = last
        return out

    code = cpu_bind(fn, (torch.ones(8), snippet)).to_code(
        helion.Config(block_sizes=[8])
    )
    assert ("= tl.where(True, " in code) == starts


@skipIfRefEager("ref eager mode generates no code")
def test_the_result_of_a_snippet_may_be_its_argument() -> None:
    @helion.kernel(static_shapes=True)
    def fn(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            value = x[tile]
            last = hl.inline_triton("{0}", args=(value,), output_like=value)
            for _i in range(3):
                last = value
                value = value + 1
            out[tile] = last
        return out

    code = cpu_bind(fn, (torch.ones(8),)).to_code(helion.Config(block_sizes=[8]))
    assert "= tl.where(True, " in code


@skipIfRefEager("ref eager mode generates no code")
def test_a_loop_that_gives_the_index_of_a_tile_a_value() -> None:
    # The store reads the index's variable as well (KNOWN_GAPS.md,
    # tile-index-written-by-a-loop-or-branch). The kernel is right only because
    # Triton misses that the second loop changes ``i``: with a start for ``j``
    # ahead of the first loop it would not.
    @helion.kernel(static_shapes=True)
    def fn(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            i = _same(tile.index)
            j = i
            k = j
            for _s in range(3):
                j = k
                k = 7 - k
            for _t in range(2):
                i = j
                j = 7 - j
            out[tile] = j.to(torch.float32)
        return out

    code = cpu_bind(fn, (torch.ones(8),)).to_code(helion.Config(block_sizes=[8]))
    assert "tl.where(True, " not in code


def test_a_dead_arm_may_not_compile() -> None:
    # The dtype is known to Triton alone.
    source = """
b = a + 1
if a.dtype == tl.float16:
    for s in tl.static_range(8 // 0):
        b = a
for t in tl.range(4):
    b = a
    a = a + 1
tl.store(y, b)
"""
    assert _starts_apart(source) == ["b"]


@pytest.mark.parametrize(
    "tests_for", ["use_add", "use_add and v_1", "v_1.shape[0] > 1"]
)
def test_a_branch_that_triton_may_decide_can_hide_a_start(tests_for: str) -> None:
    # A test on a ``tl.constexpr``, a tunable for one, leaves ``b`` the value of
    # ``a`` ahead of the loop. One on a value that the kernel computes makes a
    # new value, which Triton tells apart.
    source = f"""
a = tl.load(x)
v_1 = a > 0
b = a + 1
if {tests_for}:
    b = a
for t in tl.range(4):
    b = a
    a = a + 1
tl.store(y, b)
"""
    around = Surroundings(constants={"use_add": None})
    assert _starts_apart(source, around) == ["b"]
    assert _starts_apart(source.replace(tests_for, "v_1"), around) == []


@pytest.mark.parametrize(
    ("bounds", "starts"),
    [
        # Each visit of the body swaps the two values that ``b`` may hold. Behind
        # an odd number of them it is that of ``a``.
        ("3", ["b"]),
        ("0, _BLOCK_SIZE_1 * 3, _BLOCK_SIZE_1", ["b"]),
        ("-1, 2", ["b"]),
        ("4", []),
        ("0, _BLOCK_SIZE_1 * 4, _BLOCK_SIZE_1", []),
        ("-1, 1", []),
        ("0", []),
        # The number of visits is not known.
        ("arg1=2", ["b"]),
        ("0, 4, step=2", ["b"]),
        ("tunable", ["b"]),
    ],
)
def test_the_passes_that_triton_unrolls(bounds: str, starts: list[str]) -> None:
    source = f"""
b = a + 1
c = a
for s in tl.static_range({bounds}):
    b, c = c, b
for t in tl.range(4):
    b = a
    a = a + 1
tl.store(y, b)
"""
    around = Surroundings(constants={"_BLOCK_SIZE_1": 2, "tunable": None})
    assert _starts_apart(source, around) == starts


def test_a_loop_that_triton_visits_several_times_gets_one_start() -> None:
    source = """
b = a
for s in tl.static_range(3):
    b = a
    for t in tl.range(2):
        if tunable:
            b = a
        a = a + 1
tl.store(y, b)
"""
    around = Surroundings(constants={"tunable": None})
    assert _starts_apart(source, around) == ["s:b"]


def test_deep_nests_finish() -> None:
    # Every loop asks what the loops inside it change.
    source = "b = a\n"
    for depth in range(60):
        source += f"{'  ' * depth}for t{depth} in tl.range(4):\n"
    source += f"{'  ' * 60}b = a\n{'  ' * 60}a = a + 1\ntl.store(y, b)"
    assert _starts_apart(source) == ["b"]
