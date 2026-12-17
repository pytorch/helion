"""The loop-invariant hoists' analyses: dominance summaries keep large
generated loops cheap to analyze, the alias inlining keeps a snapshot
that a read elsewhere still sees (a read after its loop, a root rebound in
a nested block), and the scale hoist reads a named difference's operand
at the product only where nothing between the two binds it."""

from __future__ import annotations

import ast
import builtins
import contextlib
import math
import re
import sys
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy
import pytest
import torch

import helion
from helion._compiler.ast_read_writes import ast_rename
from helion._compiler.cute.hoist_loop_invariant_recip import _collect_assigns_in_body
from helion._compiler.cute.hoist_loop_invariant_recip import _find_invariant_scale_subs
from helion._compiler.cute.hoist_loop_invariant_recip import _names_bound_by
from helion._compiler.cute.hoist_loop_invariant_recip import (
    hoist_exact_invariant_divisions,
)
from helion._compiler.cute.hoist_loop_invariant_recip import hoist_loop_invariant_recips
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("nested", [False, True])
def test_large_body_read_analysis_has_linear_walk_work(
    monkeypatch: pytest.MonkeyPatch, nested: bool
) -> None:
    original_walk = ast.walk
    visited = 0

    def counted_walk(node: ast.AST) -> Iterator[ast.AST]:
        nonlocal visited
        for child in original_walk(node):
            visited += 1
            yield child

    monkeypatch.setattr(ast, "walk", counted_walk)
    work = []
    for count in (128, 256):
        source = "\n".join(f"v{i} = external + {i}" for i in range(count))
        source += "\nconsume(" + ", ".join(f"v{i}" for i in range(count)) + ")"
        if nested:
            source = "for step in steps:\n" + textwrap.indent(source, "    ")
        body = ast.parse(source).body
        visited = 0
        assignments, _ = _collect_assigns_in_body(body)
        assert set(assignments) == {f"v{i}" for i in range(count)}
        work.append(visited)
    # Doubling the input doubles linear work; the old per-definition scan
    # quadruples it. This is independent of timing and permits more linear
    # passes without loosening the asymptotic complexity requirement.
    assert work[0] > 0
    assert work[1] < 3 * work[0]


@pytest.mark.parametrize("batched", [False, True])
def test_named_scaled_differences_have_linear_work(
    monkeypatch: pytest.MonkeyPatch, batched: bool
) -> None:
    # Each product reads its difference by name, so each match looks up
    # where the two statements sit and what the statements between them
    # bind: next to each other, or all the differences ahead of all the
    # products.
    original_walk = ast.walk
    visited = 0

    def counted_walk(node: ast.AST) -> Iterator[ast.AST]:
        nonlocal visited
        for child in original_walk(node):
            visited += 1
            yield child

    monkeypatch.setattr(ast, "walk", counted_walk)
    work = []
    for count in (128, 256):
        steps = [
            (f"a{i} = x + {i}", f"s{i} = a{i} - invariant", f"p{i} = s{i} * 2.0")
            for i in range(count)
        ]
        lines = (
            [line for column in zip(*steps, strict=True) for line in column]
            if batched
            else [line for step in steps for line in step]
        )
        body = ast.parse("\n".join(lines)).body
        visited = 0
        found = _find_invariant_scale_subs(body, "step")
        assert [len(matches) for matches in found.values()] == [count]
        work.append(visited)
    assert work[0] > 0
    assert work[1] < 3 * work[0]


def test_snapshots_of_a_loop_body_have_linear_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each snapshot the loop body drops is first looked for after the loop
    # (``_read_after_its_body``); the statements there are walked once for
    # all of them, and one visit of each statement replaces every snapshot.
    original_walk = ast.walk
    visited = 0

    def counted_walk(node: ast.AST) -> Iterator[ast.AST]:
        nonlocal visited
        for child in original_walk(node):
            visited += 1
            yield child

    monkeypatch.setattr(ast, "walk", counted_walk)
    work = []
    for count in (64, 128):
        loop = "".join(
            f"    a{i}_copy = a{i}\n    acc = acc + a{i}_copy\n" for i in range(count)
        )
        after = "".join(f"b{i} = a{i} + acc\n" for i in range(count))
        body = ast.parse(f"for step in steps:\n{loop}{after}").body
        visited = 0
        code = _text(hoist_loop_invariant_recips(body, fast_math=False))
        assert "_copy" not in code
        assert code.count("acc = acc + a") == count
        work.append(visited)
    assert work[0] > 0
    assert work[1] < 3 * work[0]


def test_a_difference_spliced_into_two_statements_is_left_alone() -> None:
    # One expression object at two positions has no one position to check
    # from: the binding of ``a`` sits between its first statement and the
    # product, and behind its second.
    source = (
        "b = cutlass.Float32(1.0)\n"
        "for step in range(2):\n"
        "    a = cutlass.Float32(1.0)\n"
        "    t0 = a - b\n"
        "    a = cutlass.Float32(3.0)\n"
        "    t1 = a - b\n"
        "    p = t0 * 2.0\n"
        "    store(p)\n"
        "    store(t1)\n"
    )
    body = ast.parse(source).body
    loop = body[1]
    assert isinstance(loop, ast.For)
    first, second = loop.body[1], loop.body[3]
    assert isinstance(first, ast.Assign) and isinstance(second, ast.Assign)
    second.value = first.value
    text = ast.unparse(
        ast.Module(
            body=hoist_loop_invariant_recips(body, {}, fast_math=True),
            type_ignores=[],
        )
    )
    assert "p = t0 * 2.0" in text


@pytest.mark.parametrize(
    "source,accepted",
    [
        ("a = external\nconsume(a)", True),
        ("consume(a)\na = external", False),
        ("a = a + external\nconsume(a)", False),
        ("for i in steps:\n    a = external\n    consume(a)", True),
        ("for i in steps:\n    a = external\nconsume(a)", False),
        ("for i in steps:\n    a = external", True),
    ],
)
def test_reads_must_follow_assignment_in_its_own_body(
    source: str, accepted: bool
) -> None:
    assignments, _ = _collect_assigns_in_body(ast.parse(source).body)
    assert ("a" in assignments) == accepted


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # Read in its own body only: inlined to its root, the snapshot dropped.
        ("for i in steps:\n    x_copy = x\n    consume(x_copy)", False),
        # Read nowhere: dropped.
        ("for i in steps:\n    x_copy = x", False),
        # Read after its loop, as a packet store flushed after the V-loop
        # reads the row its scalar store took inside it: kept.
        ("for i in steps:\n    x_copy = x\nconsume(x_copy)", True),
        (
            "for j in rows:\n    for i in steps:\n        x_copy = x\n    consume(x_copy)",
            True,
        ),
        ("if c:\n    x_copy = x\nconsume(x_copy)", True),
        # Read at the top of the enclosing loop's next iteration: kept.
        (
            "for j in rows:\n    consume(x_copy)\n    for i in steps:\n        x_copy = x",
            True,
        ),
        # A peeled copy of the loop takes its own snapshot before its reads:
        # each copy is inlined as before.
        (
            (
                "for i in steps:\n    x_copy = x\n    consume(x_copy)\n"
                "for i in tail:\n    x_copy = x\n    consume(x_copy)"
            ),
            False,
        ),
        # Rebound after the loop, before the read: that read sees the rebinding.
        ("for i in steps:\n    x_copy = x\nx_copy = y\nconsume(x_copy)", False),
        # A while test re-reads it after each pass of the body.
        (
            "x_copy = -1\nwhile x_copy < 0:\n    for i in steps:\n        x_copy = x\n        consume(x)",
            True,
        ),
        # A loop's else block runs after its body.
        ("for i in steps:\n    x_copy = x\nelse:\n    consume(x_copy)", True),
        # The next iteration of an enclosing loop re-evaluates a branch test
        # and runs the other branch.
        ("for j in rows:\n    if x_copy:\n        x_copy = x", True),
        (
            "for j in rows:\n    if c:\n        x_copy = x\n    else:\n        consume(x_copy)",
            True,
        ),
        # So does it inside a branch of that loop's body: the other branch,
        # the test and the statements before the branch all run again.
        (
            (
                "for j in rows:\n    if c:\n        if d:\n            x_copy = x\n"
                "            consume(x_copy)\n        else:\n            consume(x_copy)"
            ),
            True,
        ),
        ("for j in rows:\n    if c:\n        if x_copy:\n            x_copy = x", True),
        (
            (
                "for j in rows:\n    if c:\n        consume(x_copy)\n        if d:\n"
                "            x_copy = x"
            ),
            True,
        ),
        # Dropped from an else block, which may be left empty.
        ("if c:\n    consume(x)\nelse:\n    x_copy = x", False),
        # The dead assignment the dropped snapshot read goes as well
        # (``_dce_pure_assigns``), and with it the rest of the loop's body.
        ("for i in steps:\n    v_0 = x\n    v_0_copy = v_0", False),
    ],
)
def test_a_snapshot_read_outside_its_loop_stays(source: str, kept: bool) -> None:
    body = hoist_loop_invariant_recips(ast.parse(source).body, fast_math=False)
    module = ast.Module(body=body, type_ignores=[])
    code = ast.unparse(module)
    assert ("x_copy = x\n" in code + "\n") == kept
    # A body the dropped statements emptied holds a ``pass``.
    compile(module, "<snapshots>", "exec")


def _unbound_names(code: str) -> set[str]:
    """The names the ``@cute.kernel`` function reads that nothing binds: not
    an argument, an assignment, a loop target or a module-level name."""
    module = ast.parse(code)
    kernel = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
    )
    bound = {arg.arg for arg in kernel.args.args}
    for node in ast.walk(module):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update(
                (alias.asname or alias.name).split(".")[0] for alias in node.names
            )
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
    reads = {
        node.id
        for node in ast.walk(kernel)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    return {name for name in reads - bound if not hasattr(builtins, name)}


def _window_layer_norm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    """Swin's LayerNorm stored through its window permute: each [z, y, x]
    row of 256 goes to row x + 7 * (z % 7) + 49 * y + 196 * (z // 7)."""
    for tile_z, tile_y, tile_x in hl.tile([14, 4, 7]):
        row = x[tile_z, tile_y, tile_x, :].to(torch.float32)
        mean = torch.sum(row, -1) / 256.0
        centered = row - mean.reshape([tile_z, tile_y, tile_x, 1])
        var = torch.sum(centered * centered, -1) / 256.0
        normed = centered * torch.rsqrt(var + 1e-05).reshape(
            [tile_z, tile_y, tile_x, 1]
        )
        out[
            tile_x.index
            + 7 * (tile_z.index.reshape([tile_z, 1, 1]) % 7)
            + 49 * tile_y.index.reshape([tile_y, 1])
            + 196 * (tile_z.index.reshape([tile_z, 1, 1]) // 7),
            :,
        ] = (normed * w[:].to(torch.float32)).to(torch.bfloat16)


def test_a_looped_rows_packet_store_keeps_its_row() -> None:
    """A looped rdim whose consume sweep stores bf16 packets through a
    computed row: the flush after the V-loop reads the row through the
    snapshot the loop body took (``v_N_copy``), which the alias inlining
    used to drop as unused, leaving the kernel an undefined name the CuTe
    DSL refused (NameError)."""
    kernel = helion.kernel(
        _window_layer_norm, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with cpu_render_target():
        bound = cpu_bind(
            kernel,
            (
                torch.empty([14, 4, 7, 256], dtype=torch.bfloat16),
                torch.empty([256], dtype=torch.bfloat16),
                torch.empty([392, 256], dtype=torch.bfloat16),
            ),
        )
        config = helion.Config(
            **{
                **dict(bound.config_spec.default_config()),
                "block_sizes": [1, 1, 2],
                "num_threads": [0, 0, 2, 32],
                "reduction_loops": [256],
                "cute_vector_widths": [8, 1, 1, 1],
            }
        )
        code = bound.to_code(config)
    assert "_cute_store_u16_vec(" in code
    assert _unbound_names(code) == set()


@pytest.mark.parametrize(
    ("source", "inlined"),
    [
        # The root rebound in a nested block between the snapshot and its
        # read: the read keeps the snapshot.
        (
            "for i in steps:\n    x_copy = x\n    if c:\n        x = y\n    consume(x_copy)",
            False,
        ),
        (
            "for i in steps:\n    x_copy = x\n    for j in rows:\n        x = y\n    consume(x_copy)",
            False,
        ),
        ("for i in steps:\n    x_copy = x\n    x += 1\n    consume(x_copy)", False),
        ("for i in steps:\n    x_copy = x\n    x, z = y\n    consume(x_copy)", False),
        (
            "for i in steps:\n    x_copy = x\n    z = (x := y)\n    consume(x_copy)",
            False,
        ),
        # Rebound only after the read: inlined as before.
        (
            "for i in steps:\n    x_copy = x\n    consume(x_copy)\n    if c:\n        x = y",
            True,
        ),
    ],
)
def test_a_root_rebound_in_a_nested_block_keeps_its_snapshot(
    source: str, inlined: bool
) -> None:
    body = hoist_loop_invariant_recips(ast.parse(source).body, fast_math=False)
    code = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert ("consume(x)" in code) == inlined
    assert ("x_copy = x" in code) != inlined


def test_a_chain_link_after_a_rebinding_keeps_the_snapshot_it_reads() -> None:
    """``x_copy_0 = x_copy`` reads ``x_copy`` after the root's rebinding:
    the first link stays, and the kept second link still reads it."""
    source = (
        "for i in steps:\n    x_copy = x\n    if c:\n        x = y\n"
        "    x_copy_0 = x_copy\n    consume(x_copy_0)"
    )
    body = hoist_loop_invariant_recips(ast.parse(source).body, fast_math=False)
    code = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert "x_copy = x" in code
    assert "x_copy_0 = x_copy" in code


@pytest.mark.parametrize(
    "source",
    [
        "for i in steps:\n    consume(x_copy)\n    x_copy = x\n    x = x_next",
        # A chain link reads the link before it ahead of that link's
        # definition: it holds the previous iteration's snapshot.
        "for i in steps:\n    x_copy_0 = x_copy\n    x_copy = x\n    consume(x_copy_0)\n    x = x + 1",
    ],
)
def test_a_read_before_its_snapshot_in_a_loop_keeps_it(source: str) -> None:
    """A read ahead of the snapshot in a loop's body sees the previous
    iteration's snapshot, which the root's rebinding after it has left
    behind: it is not inlined."""
    body = hoist_loop_invariant_recips(ast.parse(source).body, fast_math=False)
    code = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert "consume(x)" not in code
    assert "x_copy = x" in code


def test_a_kept_chain_link_reads_the_link_before_it() -> None:
    """The second link stays (a read after the loop sees it); the first,
    which it reads after the root's rebinding, stays too: rewritten to the
    root, the second link would read y."""
    source = (
        "for i in steps:\n    x_copy = x\n    x = y\n"
        "    x_copy_0 = x_copy\nconsume(x_copy_0)"
    )
    body = hoist_loop_invariant_recips(ast.parse(source).body, fast_math=False)
    code = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert "x_copy_0 = x_copy" in code
    assert "x_copy = x\n" in code + "\n"


# A device loop's inputs as its codegen snapshots them, two links each
# (``a_copy = a; a_copy_0 = a_copy``).  The rename makes one variable of a
# carried value's names: here ``v_3``, the name the loop's body binds ``a``
# under, and ``v_2`` for ``b``.
_BINDS_A = {"a": "a", "v_3": "a", "b": "b", "v_2": "b"}
_START = """
a = cutlass.Float32(1.0)
b = cutlass.Float32(2.0)
"""
# The first link is inlined into the second's definition, ahead of the
# binding; the second stays for its read behind it.
_LAST_LINK = ["a_copy_0 = a", "v_1 = a_copy_0 * 0.5"]
# (statements, the names the rename merges, the lines that name a snapshot
# of ``a`` once the pass has run)
_SNAPSHOTS = {
    # The binding is of another name of the root's variable, inside another
    # statement: one arm of a branch, a nested loop.
    "bound_in_a_branch": (
        """
for i in range(6):
    b_copy = b
    a_copy = a
    a_copy_0 = a_copy
    if i > 2:
        v_3 = cutlass.Float32(7.0)
    v_1 = a_copy_0 * 0.5
    v_2 = v_1 + b_copy
""",
        _BINDS_A,
        _LAST_LINK,
    ),
    "bound_in_a_nested_loop": (
        """
for i in range(3):
    b_copy = b
    a_copy = a
    a_copy_0 = a_copy
    for j in range(2):
        v_3 = cutlass.Float32(i + j)
    v_1 = a_copy_0 * 0.5
    v_2 = v_1 + b_copy
""",
        _BINDS_A,
        _LAST_LINK,
    ),
    # ... or is no plain assignment of one name.
    "bound_by_a_tuple_assignment": (
        """
for i in range(3):
    b_copy = b
    a_copy = a
    a_copy_0 = a_copy
    v_3, unused = (cutlass.Float32(7.0), 0.0)
    v_1 = a_copy_0 * 0.5
    v_2 = v_1 + b_copy
""",
        _BINDS_A,
        _LAST_LINK,
    ),
    # The read behind the binding is in a ``with`` item, or in a statement
    # of another kind.
    "read_by_a_with_item": (
        """
for i in range(3):
    b_copy = b
    a_copy = a
    a_copy_0 = a_copy
    v_3 = cutlass.Float32(7.0)
    with entered(a_copy_0):
        pass
    v_2 = b_copy + 1.0
""",
        _BINDS_A,
        ["a_copy_0 = a", "with entered(a_copy_0):"],
    ),
    "read_by_an_assert": (
        """
for i in range(3):
    b_copy = b
    a_copy = a
    a_copy_0 = a_copy
    v_3 = cutlass.Float32(7.0)
    assert a_copy_0 * 0.5 < 9.0
    v_2 = b_copy + 1.0
""",
        _BINDS_A,
        ["a_copy_0 = a", "assert a_copy_0 * 0.5 < 9.0"],
    ),
    # A list comprehension runs where it stands (unlike a generator): its
    # read is one of the statement's own.
    "read_by_a_list_comprehension": (
        """
for i in range(3):
    b_copy = b
    a_copy = a
    a_copy_0 = a_copy
    v_3 = cutlass.Float32(7.0)
    v_1 = [a_copy_0 * 0.5 for _k in range(1)][0]
    v_2 = v_1 + b_copy
""",
        _BINDS_A,
        ["a_copy_0 = a", "v_1 = [a_copy_0 * 0.5 for _k in range(1)][0]"],
    ),
    # The snapshot's own name is assigned inside a statement behind it.
    "snapshot_assigned_again_in_a_branch": (
        """
for i in range(3):
    b_copy = b
    a_copy = a
    if i > 0:
        a_copy = cutlass.Float32(5.0)
    v_1 = a_copy * 0.5
    v_2 = v_1 + b_copy
""",
        _BINDS_A,
        ["a_copy = a", "a_copy = cutlass.Float32(5.0)", "v_1 = a_copy * 0.5"],
    ),
    # ... or ahead of it, as in the lane loops that the lane split leaves
    # with copies of a loop's snapshots: assigned twice, the snapshot stays,
    # and so does the link that reads it; the lane loop's own copies, read
    # nowhere behind it, go.
    "snapshot_also_in_an_earlier_lane_loop": (
        """
for i in range(3):
    for lane in range(2):
        a_copy = a
        a_copy_0 = a_copy
        store(b)
    b_copy = b
    a_copy = a
    a_copy_0 = a_copy
    v_1 = a_copy_0 * 0.5
    v_2 = v_1 + b_copy
""",
        _BINDS_A,
        ["a_copy = a", "a_copy_0 = a_copy", "v_1 = a_copy_0 * 0.5"],
    ),
}


def _combine(value: float, combinator: Callable[[float, float], float]) -> float:
    """A reduction's stand-in that calls its combinator on the value twice."""
    return combinator(value, value)


def _clip(value: float) -> float:
    """A user's function of one value, which is no float conversion."""
    return max(value, 0.0)


class _KeysCounter:
    """A mapping with no items that counts how often ``**`` asked its keys."""

    def __init__(self) -> None:
        self.calls = 0

    def keys(self) -> list[str]:
        self.calls += 1
        return []

    def __getitem__(self, key: str) -> float:
        return 0.0


class _Cell:
    """One element of memory that ``load`` and ``store`` read and write."""

    def __init__(self, value: float) -> None:
        self.value = value

    def load(self) -> float:
        return self.value

    def store(self, value: float) -> None:
        self.value = value


def _float16(value: float) -> float:
    """``cutlass.Float16``: the nearest fp16 value."""
    return torch.tensor(value, dtype=torch.float16).item()


def _stores(
    source: str, renames: dict[str, str], *, hoist: bool, fast_math: bool = False
) -> tuple[list[float], str]:
    """What the loop leaves in ``a`` and ``b`` once renamed, with or without
    the pass (and what it stores on the way), and the statements' text."""
    body = ast.parse(_START + source + "store(a)\nstore(b)\n").body
    if hoist:
        body = hoist_loop_invariant_recips(body, renames, fast_math=fast_math)
    text = ast.unparse(ast_rename(ast.Module(body=body, type_ignores=[]), renames))
    return _stores_text(text)


def _stores_text(text: str) -> tuple[list[float], str]:
    """What the statements of ``text`` store, and the text."""
    stored: list[float] = []

    @contextlib.contextmanager
    def entered(value: float) -> Iterator[float]:
        stored.append(value)
        yield value

    scope = {
        "cutlass": SimpleNamespace(
            Float32=float, Float64=float, Float16=_float16, range_constexpr=range
        ),
        "numpy": numpy,
        "keys_counter": _KeysCounter,
        "store": stored.append,
        "entered": entered,
        "dest": {},
        "cell": _Cell,
        "math": math,
        "clip": _clip,
        "combine": _combine,
    }
    exec(compile(text, "<snapshots>", "exec"), scope)
    return stored, text


# The binding of the snapshot's variable is by a name that the rename gives
# it, or of the snapshot's own name, inside another statement, and the
# reader behind it is of each kind that Pass 3 reads; each case runs a few
# statements.  Upstream's own tests bind the root's own name.
@pytest.mark.parametrize("name", _SNAPSHOTS)
def test_a_snapshot_is_not_read_behind_a_binding_of_its_variable(name: str) -> None:
    """Inlining the loop-input snapshots must leave what the statements
    store.  A snapshot stays when one of its reads (a ``with`` item and an
    annotated assignment among them) is behind a binding of the root's
    variable by another name of it, or of the snapshot itself, anywhere
    in a statement."""
    source, renames, snapshots = _SNAPSHOTS[name]
    expected, _ = _stores(source, renames, hoist=False)
    stored, text = _stores(source, renames, hoist=True)
    assert stored == expected
    assert [line.strip() for line in text.splitlines() if "a_copy" in line] == snapshots


# Snapshots read where the pass has to look on purpose: under a compiler
# temporary's name (``v_0_copy_0``), which the dead-code step removes where it
# sees no read, by a ``with`` item or its ``as`` target, in the loop's body or
# behind the loop.  And bodies that hold a function, a lambda or a generator,
# which the alias step leaves as they are: their reads run where the function
# is called or the generator advanced, and a ``def`` binds its name (here the
# snapshot's root).  The dead-code step still runs there and has to see the
# read of a default.
_READ_ELSEWHERE = {
    "compiler_temporary_read_by_a_with_item": """
v_0 = cutlass.Float32(3.0)
for i in range(3):
    v_0_copy = v_0
    v_0_copy_0 = v_0_copy
    v_0 = cutlass.Float32(7.0 + i)
    with entered(v_0_copy_0):
        pass
""",
    "compiler_temporary_read_by_an_as_target": """
v_0 = cutlass.Float32(3.0)
for i in range(3):
    v_0_copy = v_0
    v_0_copy_0 = v_0_copy
    v_0 = cutlass.Float32(7.0 + i)
    with entered(1.0) as dest[v_0_copy_0]:
        pass
store(sorted(dest))
""",
    "read_by_an_as_target_behind_the_loop": """
v_0 = cutlass.Float32(3.0)
for i in range(3):
    v_0_copy = v_0
    v_0 = cutlass.Float32(7.0 + i)
with entered(1.0) as dest[v_0_copy]:
    pass
store(sorted(dest))
""",
    "read_by_a_nested_def": """
for i in range(2):
    a_copy = a
    def read():
        return a_copy
    a = cutlass.Float32(5.0 + i)
    store(read())
""",
    "read_by_a_lambda": """
for i in range(2):
    a_copy = a
    read = lambda: a_copy
    a = cutlass.Float32(5.0 + i)
    store(read())
""",
    "read_by_a_generator": """
for i in range(2):
    a_copy = a
    read = (a_copy for _k in range(1))
    a = cutlass.Float32(5.0 + i)
    store(next(read))
""",
    "read_by_a_def_ahead_of_the_loop": """
def read():
    return a_copy
for i in range(2):
    a_copy = a
    a = cutlass.Float32(5.0 + i)
store(read())
""",
    "compiler_temporary_read_by_a_default": """
v_0 = cutlass.Float32(3.0)
v_0_copy = v_0
def read(value=v_0_copy):
    return value
store(read())
""",
    "root_rebound_by_a_def": """
a_copy = a
def a():
    return 7.0
store(a_copy)
a = cutlass.Float32(9.0)
""",
}


@pytest.mark.parametrize("name", _READ_ELSEWHERE)
def test_a_snapshot_read_by_an_item_or_a_deferred_body_keeps_its_value(
    name: str,
) -> None:
    """What the statements store is left as it is: the snapshot stays where
    a ``with`` item or an ``as`` target reads it, and a body that holds a
    function, a lambda or a generator is not rewritten."""
    source = _READ_ELSEWHERE[name]
    expected, _ = _stores(source, {}, hoist=False)
    stored, _ = _stores(source, {}, hoist=True)
    assert stored == expected


# A lambda lets the alias step run where it reads only its own parameters and
# names that no statement of the body binds, as the combinators that CuTe's
# warp reductions hand ``cute.arch.warp_reduction`` do
# (``lambda a, b: cute.math.max(a, b, propagate_nan=True)``); the step does not
# look into it, so a parameter that spells a name of the body stays the
# parameter.  The snapshot is read ahead of the binding of ``a``'s variable
# (``v_3``), so a step that runs inlines it; a body that the step leaves alone
# keeps it.
_LAMBDA_SNAPSHOT = """
for i in range(3):
    b_copy = b
    a_copy = a
    a_copy_0 = a_copy
    v_1 = combine(a_copy_0, {combinator})
    v_3 = cutlass.Float32(7.0)
    v_2 = v_1 + b_copy
"""
# (the lambda, whether the step runs)
_LAMBDAS = {
    "reads_its_parameters_and_a_global": ("lambda p, q: math.hypot(p, q)", True),
    "nested_lambda_reads_its_own_and_the_outer_parameters": (
        "lambda p, q: (lambda s: math.hypot(s, q))(p)",
        True,
    ),
    "parameter_shadows_a_bound_name": ("lambda a, q: math.hypot(a, q)", True),
    "reads_a_bound_name": ("lambda p, q: math.hypot(p, b_copy)", False),
    "default_reads_a_bound_name": ("lambda p, q, r=b_copy: math.hypot(p, q)", False),
}


@pytest.mark.parametrize("name", _LAMBDAS)
def test_a_lambda_that_reads_only_its_own_names_lets_the_alias_step_run(
    name: str,
) -> None:
    combinator, runs = _LAMBDAS[name]
    source = _LAMBDA_SNAPSHOT.format(combinator=combinator)
    expected, _ = _stores(source, _BINDS_A, hoist=False)
    stored, text = _stores(source, _BINDS_A, hoist=True)
    assert stored == expected
    assert ("a_copy" not in text) == runs


# ``(A - INV) * CONST`` with a loop-invariant ``INV`` (here ``b``), which the
# pass turns into ``A * CONST - SCALED`` under ``fast_math``.  Where the
# difference has a name, that moves the read of ``A`` (the carried ``a``)
# from the subtraction to the product.
_SCALED = "_helion_scaled_0 = b * 2.0"
# (statements, whether the product is rewritten)
_SCALED_DIFFERENCES = {
    "operand_bound_between": (
        """
for i in range(3):
    a_copy = a
    v_0 = a_copy - b
    v_3 = cutlass.Float32(i + 2)
    v_1 = v_0 * 2.0
    store(v_1)
""",
        False,
    ),
    "operand_bound_in_a_branch_between": (
        """
for i in range(3):
    a_copy = a
    v_0 = a_copy - b
    if i > 0:
        v_3 = cutlass.Float32(i + 2)
    v_1 = v_0 * 2.0
    store(v_1)
""",
        False,
    ),
    "operand_bound_by_a_definition_between": (
        """
for i in range(3):
    v_4 = cutlass.Float32(i + 2)
    v_0 = v_4 - b
    def v_4():
        return i
    v_1 = v_0 * 2.0
    store(v_1)
""",
        False,
    ),
    "product_in_a_branch": (
        """
for i in range(3):
    a_copy = a
    v_0 = a_copy - b
    v_3 = cutlass.Float32(i + 2)
    if i > 0:
        v_1 = v_0 * 2.0
        store(v_1)
""",
        False,
    ),
    "operand_bound_behind_the_product": (
        """
for i in range(3):
    a_copy = a
    v_0 = a_copy - b
    v_1 = v_0 * 2.0
    store(v_1)
    v_3 = cutlass.Float32(i + 2)
""",
        True,
    ),
    "in_an_inner_loop": (
        """
for i in range(2):
    for j in range(3):
        v_4 = cutlass.Float32(i + j)
        v_0 = v_4 - b
        v_1 = v_0 * 2.0
        store(v_1)
""",
        True,
    ),
    # The operand reads memory that a statement between writes, which no
    # name binding shows: through a subscript, through a load.
    "operand_subscripted_and_stored_between": (
        """
m = [3.0]
for i in range(3):
    v_0 = m[0] - b
    m[0] = cutlass.Float32(4.0 + i)
    v_1 = v_0 * 2.0
    store(v_1)
""",
        False,
    ),
    "operand_loaded_and_stored_between": (
        """
p = cell(3.0)
for i in range(3):
    v_0 = p.load() - b
    p.store(cutlass.Float32(4.0 + i))
    v_1 = v_0 * 2.0
    store(v_1)
""",
        False,
    ),
    # The product runs elsewhere than its statement, or behind a binding of
    # the operand in that statement: a body with a lambda or a walrus is left
    # as it is.
    "product_in_a_lambda": (
        """
for i in range(2):
    v_0 = a - b
    read = lambda: v_0 * 2.0
    a = cutlass.Float32(4.0 + i)
    store(read())
""",
        False,
    ),
    "operand_rebound_by_a_walrus_in_the_products_statement": (
        """
for i in range(2):
    v_0 = a - b
    store((a := cutlass.Float32(4.0 + i)) + v_0 * 2.0)
""",
        False,
    ),
    # The call around the difference is looked through only where it is a
    # conversion to fp32 or fp64, which does not narrow an fp32 operand: an
    # fp16 conversion rounds 2049 to 2048 before the difference is taken,
    # and ``abs``, a math function and a user's function keep the difference
    # whole.
    "float_conversion_of_the_difference": (
        """
for i in range(3):
    v_4 = cutlass.Float32(i - 2)
    store(cutlass.Float32(v_4 - b) * 2.0)
""",
        True,
    ),
    "float64_conversion_of_the_difference": (
        """
for i in range(3):
    v_4 = cutlass.Float32(i - 2)
    store(cutlass.Float64(v_4 - b) * 2.0)
""",
        True,
    ),
    "float16_conversion_of_the_difference": (
        """
b = cutlass.Float32(2048.0)
for i in range(2):
    v_4 = cutlass.Float32(2049.0 + 0 * i)
    store(cutlass.Float16(v_4 - b) * 2.0)
""",
        False,
    ),
    "abs_of_the_difference": (
        """
for i in range(3):
    v_4 = cutlass.Float32(i - 2)
    store(abs(v_4 - b) * 2.0)
""",
        False,
    ),
    "math_function_of_the_difference": (
        """
for i in range(3):
    v_4 = cutlass.Float32(6 + i)
    store(math.sqrt(v_4 - b) * 2.0)
""",
        False,
    ),
    "user_function_of_the_difference": (
        """
for i in range(3):
    v_4 = cutlass.Float32(i - 2)
    store(clip(v_4 - b) * 2.0)
""",
        False,
    ),
}


@pytest.mark.parametrize("name", _SCALED_DIFFERENCES)
def test_a_scaled_difference_reads_its_operand_where_it_was_read(name: str) -> None:
    """The scale hoist may read the difference's operand at the product
    only if the operand reads variables alone and nothing between the two
    statements binds one of them, looks through a call around the
    difference only where it is a conversion to fp32 or fp64, and leaves a
    body with a lambda that reads the body or a walrus as it is; a
    difference it leaves alone keeps its statement and the product."""
    source, rewritten = _SCALED_DIFFERENCES[name]
    expected, _ = _stores(source, _BINDS_A, hoist=False)
    stored, text = _stores(source, _BINDS_A, hoist=True, fast_math=True)
    assert stored == expected
    assert (_SCALED in text) == rewritten
    # Hoisted, the scaled invariant is computed once, ahead of every loop.
    assert not rewritten or text.index(_SCALED) < text.index("for i in")


# The forms in which the bodies these passes are given bind a name, as
# templates over the name (``{n}``) and its new value (``{v}``): an assignment
# of a name, of a tuple of names, an augmented assignment, a loop's target.
# Each rewriting step has to see each of them where its rewrite would
# read past it, so each test below runs every row: the alias step's write
# recorder, the scale hoist's invariance and its operand read, the reciprocal
# hoist's invariance and the reciprocal sharing.  Every other binding form is
# outside the list, and its body comes back as it came (``_OUTSIDE``).
_BINDINGS = {
    "assignment": "{n} = cutlass.Float32({v})",
    "tuple_target": "{n}, unused = (cutlass.Float32({v}), 0.0)",
    "augmented_assignment": "{n} += cutlass.Float32({v})",
    "loop_target": "for {n} in (cutlass.Float32({v}),):\n    store(0.0)",
}


# What the binding helper reads off each modeled form, one case per form: the
# rows above, the header of a compound statement alone, a comprehension's
# target, a lambda's parameters (its own).  (statement, blocks, the names)
_BOUND_BY = {
    "assignment": ("x = y", True, {"x"}),
    "tuple_target": ("x, y = z", True, {"x", "y"}),
    "augmented_assignment": ("x += y", True, {"x"}),
    "loop_with_its_block": ("for x in y:\n    z = x", True, {"x", "z"}),
    "loop_header_alone": ("for x in y:\n    z = x", False, {"x"}),
    "with_header_alone": ("with f():\n    z = 1", False, set()),
    "comprehension_target": ("v = [x for x in y]", True, {"v", "x"}),
    "lambda_parameters_are_its_own": ("f = lambda p, q=r: p", True, {"f"}),
}


@pytest.mark.parametrize("name", _BOUND_BY)
def test_the_binding_helper_reads_each_form(name: str) -> None:
    source, blocks, names = _BOUND_BY[name]
    (stmt,) = ast.parse(source).body
    assert _names_bound_by(stmt, blocks=blocks) == names


def _bind(row: str, name: str) -> str:
    """Row ``row`` of ``_BINDINGS`` binding ``name`` to a value that
    changes with the loop's ``i``, as a statement of the loop's body."""
    statement = _BINDINGS[row].format(n=name, v="5.0 + i")
    return textwrap.indent(statement, "    ")


def _hoisted(source: str, *, fast_math: bool) -> tuple[list[float], list[float], str]:
    """What ``source`` stores as written and through the pass, and the
    pass's text."""
    expected, _ = _stores(source, {}, hoist=False)
    stored, text = _stores(source, {}, hoist=True, fast_math=fast_math)
    return expected, stored, text


@pytest.mark.parametrize("row", _BINDINGS)
def test_each_binding_of_the_root_keeps_its_snapshot(row: str) -> None:
    """The alias step's write recorder sees each binding of a snapshot's
    root between the snapshot and its read: the snapshot stays, where the
    read moved to the root would store the new value."""
    binding = _bind(row, "a")
    source = f"for i in range(3):\n    a_copy = a\n{binding}\n    store(a_copy)\n"
    expected, stored, text = _hoisted(source, fast_math=False)
    assert stored == expected
    assert "a_copy = a" in text
    moved = source.replace("    a_copy = a\n", "").replace("a_copy", "a")
    assert _stores(moved, {}, hoist=False)[0] != expected


@pytest.mark.parametrize("row", _BINDINGS)
def test_each_binding_of_the_invariant_keeps_its_scaled_difference(row: str) -> None:
    """The scale hoist takes ``b`` in ``(a - b) * 2.0`` for invariant only
    where no statement of the loop binds it; ``b * 2.0`` hoisted ahead of
    the loop would hold the value from before it.  (``a`` is invariant: it
    scales ``a`` instead.)"""
    binding = _bind(row, "b")
    source = f"for i in range(3):\n{binding}\n    store((a - b) * 2.0)\n"
    expected, stored, text = _hoisted(source, fast_math=True)
    assert stored == expected
    assert "_helion_scaled_0 = a * 2.0" in text
    assert "= b * 2.0" not in text


@pytest.mark.parametrize("row", _BINDINGS)
def test_each_binding_of_the_operand_keeps_its_read_at_the_difference(
    row: str,
) -> None:
    """The scale hoist reads a named difference's operand at the product
    only where no statement between them binds it."""
    binding = _bind(row, "a")
    source = f"for i in range(3):\n    v_0 = a - b\n{binding}\n    store(v_0 * 2.0)\n"
    expected, stored, text = _hoisted(source, fast_math=True)
    assert stored == expected
    assert "_helion_scaled_" not in text


@pytest.mark.parametrize("row", _BINDINGS)
def test_each_binding_of_the_divisor_keeps_its_division_in_the_loop(row: str) -> None:
    """The reciprocal hoist takes the divisor for invariant only where no
    statement of the loop binds it."""
    binding = _bind(row, "b")
    source = f"for i in range(3):\n{binding}\n    store(a / b)\n"
    expected, stored, text = _hoisted(source, fast_math=True)
    assert stored == expected
    assert "_helion_inv_div_" not in text


@pytest.mark.parametrize("row", _BINDINGS)
def test_each_binding_of_the_divisor_ends_its_shared_reciprocal(row: str) -> None:
    """The reciprocal sharing shares one reciprocal between two divisions
    only where no statement between them binds the divisor."""
    binding = _bind(row, "v")
    source = (
        "for i in range(3):\n    v = cutlass.Float32(i + 1.0)\n    store(a / v)\n"
        f"{binding}\n    store(b / v)\n"
    )
    expected, stored, text = _hoisted(source, fast_math=True)
    assert stored == expected
    assert "_helion_inv_div_" not in text


# The scopes that the rewriting steps let through.  A lambda that reads nothing
# of the body, which no step looks into: its parameters may spell the body's
# names.  A list comprehension over a name, which runs where it stands: its
# target counts as a binding of its statement.  And a twin per step
# where nothing binds what it reads, which it rewrites.  (statements,
# fast_math, texts the pass's output holds, texts it does not hold)
_SCOPES = {
    # The alias step.
    "lambda_parameter_spells_the_snapshot": (
        "a_copy = a\nstore((lambda a_copy: a_copy)(9.0))\n",
        False,
        ("lambda a_copy: a_copy",),
        ("a_copy = a",),
    ),
    "lambda_parameter_spells_the_root": (
        "a_copy = a\nstore((lambda a: a + 1.0)(9.0))\nstore(a_copy)\n",
        False,
        ("lambda a: a + 1.0",),
        ("a_copy = a",),
    ),
    "list_comprehension_target_is_the_root": (
        "for i in range(3):\n    a_copy = a\n    store([a_copy for a in (5.0 + i,)][0])\n",
        False,
        ("a_copy = a",),
        (),
    ),
    "comprehension_target_is_the_snapshot": (
        (
            "for i in range(3):\n    a_copy = a\n"
            "    store([a_copy for a_copy in (5.0 + i,)][0])\n    store(a_copy)\n"
        ),
        False,
        ("a_copy = a",),
        (),
    ),
    "comprehension_reads_the_snapshot": (
        "for i in range(3):\n    a_copy = a\n    store([a_copy * k for k in (2.0,)][0])\n",
        False,
        (),
        ("a_copy",),
    ),
    # The scale hoist.
    "lambda_scales_a_difference_of_its_parameters": (
        "for i in range(2):\n    store(combine(3.0, lambda p, q: (p - q) * 2.0))\n",
        True,
        ("lambda p, q: (p - q) * 2.0",),
        ("_helion_scaled_",),
    ),
    "lambda_parameter_spells_a_named_difference": (
        (
            "for i in range(2):\n    v_0 = a - b\n"
            "    store(combine(3.0, lambda v_0, e: v_0 * 2.0))\n    store(v_0)\n"
        ),
        True,
        ("lambda v_0, e: v_0 * 2.0",),
        ("_helion_scaled_",),
    ),
    "comprehension_target_is_the_invariant": (
        "for i in range(3):\n    store([(a - b) * 2.0 for b in (5.0 + i,)][0])\n",
        True,
        ("_helion_scaled_0 = a * 2.0",),
        ("= b * 2.0",),
    ),
    "comprehension_target_is_the_operand_in_the_products_statement": (
        "for i in range(3):\n    v_0 = a - b\n    store([v_0 * 2.0 for a in (5.0 + i,)][0])\n",
        True,
        (),
        ("_helion_scaled_",),
    ),
    "comprehension_scales_a_difference": (
        "for i in range(3):\n    store([(a - b) * 2.0 for k in (1,)][0])\n",
        True,
        ("_helion_scaled_0 = b * 2.0",),
        (),
    ),
    # The reciprocal hoist.
    "lambda_divides_its_parameters": (
        "for i in range(2):\n    store(combine(3.0, lambda p, q: p / q))\n",
        True,
        ("lambda p, q: p / q",),
        ("_helion_inv_div_",),
    ),
    "comprehension_target_is_the_divisor": (
        "for i in range(3):\n    store([a / b for b in (5.0 + i,)][0])\n",
        True,
        (),
        ("_helion_inv_div_",),
    ),
    "comprehension_divides_by_the_invariant": (
        "for i in range(3):\n    store([a / b for k in (1,)][0])\n",
        True,
        ("_helion_inv_div_0 = 1.0 / b",),
        (),
    ),
    # The reciprocal sharing.
    "comprehension_target_is_a_shared_divisor": (
        (
            "for i in range(3):\n    v = cutlass.Float32(i + 1.0)\n    store(a / v)\n"
            "    store([b / v for v in (5.0 + i,)][0])\n"
        ),
        True,
        (),
        ("_helion_inv_div_",),
    ),
    "lambda_parameter_is_a_shared_divisor": (
        (
            "for i in range(3):\n    v = cutlass.Float32(i + 1.0)\n    store(a / v)\n"
            "    store(combine(5.0 + i, lambda v, q: 3.0 / v))\n"
        ),
        True,
        ("lambda v, q: 3.0 / v",),
        ("_helion_inv_div_",),
    ),
    "two_divisions_share_one_reciprocal": (
        (
            "for i in range(3):\n    v = cutlass.Float32(i + 1.0)\n    store(a / v)\n"
            "    store(b / v)\n"
        ),
        True,
        ("_helion_inv_div_0 = 1.0 / v",),
        (),
    ),
}


@pytest.mark.parametrize("name", _SCOPES)
def test_a_lambda_or_a_comprehension_keeps_its_own_names(name: str) -> None:
    source, fast_math, held, not_held = _SCOPES[name]
    expected, stored, text = _hoisted(source, fast_math=fast_math)
    assert stored == expected
    assert all(piece in text for piece in held)
    assert not any(piece in text for piece in not_held)


# A loop body that each step of the recip hoist rewrites: the alias step
# inlines the snapshot, the reciprocal hoist hoists ``1.0 / b``, the sharing
# shares ``1.0 / v``, the scale hoist hoists ``b * 2.0`` and the dead-code step
# removes the unread ``v_9``.  ``construct()`` stands for one more statement.
_ALL_STEPS = """
for i in range(3):
    a_copy = a
    v = cutlass.Float32(i + 1.0)
    v_9 = 1.0
    construct()
    store(a_copy)
    store(i / b)
    store(a / v + b / v)
    store((a - b) * 2.0)
"""
_REWRITES = (
    "_helion_inv_div_0 = 1.0 / b",
    "_helion_inv_div_1 = 1.0 / v",
    "_helion_scaled_0 = b * 2.0",
)
# A sweep that the exact division's redo takes (test_cute_exact_division.py's),
# with one more statement ahead of it.
_SWEEP = """
construct()
d = cutlass.Float32(total)
acc = cutlass.Float32(0)
for i in range(cutlass.Int32(0), cutlass.Int32(n), cutlass.Int32(16)):
    load = (x.iterator + cutlass.Int32(i)).load()
    v_0 = load / d
    acc = acc + cutlass.Float32(v_0)
    (out.iterator + cutlass.Int32(i)).store(cutlass.Float32(v_0))
"""


def _body_with(
    template: str, construct: str, *, load: type[ast.AST] | None = None
) -> list[ast.stmt]:
    """``template``'s statements with ``construct``'s in place of its
    ``construct()`` line; ``load`` (``ast.For``, ``ast.Assign``,
    ``ast.AugAssign`` or ``ast.comprehension``) gives the names in the target
    of each such node of the construct a ``Load`` context, as a generated
    loop's may carry."""
    inserted = ast.parse(construct).body
    if load is not None:
        for node in (n for stmt in inserted for n in ast.walk(stmt)):
            if isinstance(node, load):
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    for name in ast.walk(target):
                        if isinstance(name, ast.Name):
                            name.ctx = ast.Load()

    def place(stmts: list[ast.stmt]) -> list[ast.stmt]:
        placed: list[ast.stmt] = []
        for stmt in stmts:
            if isinstance(stmt, ast.Expr) and ast.unparse(stmt) == "construct()":
                placed.extend(inserted)
                continue
            if isinstance(stmt, ast.For):
                stmt.body = place(stmt.body)
            placed.append(stmt)
        return placed

    return place(ast.parse(template).body)


def _recip(body: list[ast.stmt]) -> list[ast.stmt]:
    return hoist_loop_invariant_recips(body, {}, fast_math=True)


def _redo(body: list[ast.stmt]) -> list[ast.stmt]:
    return hoist_exact_invariant_divisions(
        body,
        None,
        tensor_dtypes={"x": "cutlass.Float32", "out": "cutlass.Float32"},
        argument_names=("x", "out"),
        proven_disjoint_tensor_pairs=(frozenset({"x", "out"}),),
    )


def _text(body: list[ast.stmt]) -> str:
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


_PY311 = pytest.mark.skipif(sys.version_info < (3, 11), reason="except* is 3.11+")
_PY312 = pytest.mark.skipif(sys.version_info < (3, 12), reason="type syntax is 3.12+")
# The forms that the bodies these passes are given hold (a census of the
# suite's bodies): one case per form, each a statement that the census found.
_MODELED_FORMS = {
    "assignment_of_a_name": "unused = cutlass.Float32(0.0)",
    "assignment_of_an_element": "dest[0] = 1.0",
    "assignment_of_an_element_of_an_element": "dest[0][1] = 1.0",
    "assignment_of_an_attribute": "cell.value = 1.0",
    "assignment_of_a_tuple_of_names": "unused, unused_0 = (1.0, 2.0)",
    "assignment_of_a_tuple_of_elements": "dest[0], dest[1] = (1.0, 2.0)",
    "augmented_assignment_of_a_name": "unused = 0.0\nunused += 1.0",
    "augmented_assignment_of_an_element": "dest[0] += 1.0",
    "loop_over_a_name": "for unused in (1.0,):\n    store(unused)",
    "while_loop": "while False:\n    store(0.0)",
    "with_of_one_item": "with entered(1.0):\n    store(0.0)",
    "branch": "if i > 5:\n    store(0.0)\nelse:\n    store(1.0)",
    "pass_in_a_branch": "if i > 5:\n    pass",
    "assert": "assert i < 9",
    "list_comprehension_over_a_name": "unused = [k * 2.0 for k in (1.0,)]",
    "dict_display": "unused = {'k': 1.0}",
    "lambda_that_reads_nothing_of_the_body": "unused = lambda p, q: cutlass.Float32(p)",
}


@pytest.mark.parametrize("name", _MODELED_FORMS)
def test_a_body_of_the_modeled_forms_takes_each_rewrite(name: str) -> None:
    text = _text(_recip(_body_with(_ALL_STEPS, _MODELED_FORMS[name])))
    assert "a_copy" not in text
    assert "v_9" not in text
    assert all(rewrite in text for rewrite in _REWRITES)
    sweep = _text(_redo(_body_with(_SWEEP, _MODELED_FORMS[name])))
    assert "_cute_exact_div_redo_f32(" in sweep


def test_the_rewrites_store_what_the_statements_store() -> None:
    source = _ALL_STEPS.replace("construct()", "unused = cutlass.Float32(0.0)")
    expected, stored, text = _hoisted(source, fast_math=True)
    assert stored == expected
    assert all(rewrite in text for rewrite in _REWRITES)


# Every other form: each class of statement or expression outside the list,
# and each kind of node outside the modeled kinds, one case per class (the
# classes are disjoint, so each case is needed): several targets, a target
# of another shape, an augmented attribute, a loop over another target or
# with ``else``, a
# ``while`` with ``else``, a ``with`` with ``as`` or two items, ``return``,
# ``break``, ``continue``, ``raise``, a walrus (in a dead temporary's value
# too), the other comprehensions and displays, a lambda that reads the body,
# and the statements that bind a name or open a scope otherwise.  (statement,
# whether its loop target gets a ``Load`` context)
_OUTSIDE = [
    pytest.param("v_7 = dest[0] = 1.0", None, id="several_targets"),
    pytest.param("[v_7, unused] = [1.0, 2.0]", None, id="list_target"),
    pytest.param("*unused, v_7 = (0.0, 1.0)", None, id="starred_target"),
    pytest.param(
        "v_7, dest[0] = (1.0, 2.0)", None, id="tuple_of_a_name_and_an_element"
    ),
    pytest.param("dest[0][1][2] = 1.0", None, id="element_of_an_element_of_an_element"),
    pytest.param("dest[0].x = 1.0", None, id="attribute_of_an_element"),
    pytest.param("v_7: float = 1.0", None, id="annotated_assignment"),
    pytest.param("cell.value += 1.0", None, id="augmented_attribute"),
    pytest.param(
        "for v_7, unused in ((1.0, 2.0),):\n    store(v_7)",
        None,
        id="loop_over_a_tuple",
    ),
    pytest.param(
        "for dest[v_9] in (1,):\n    store(0.0)", None, id="loop_over_an_element"
    ),
    pytest.param(
        "for v_7 in (1.0,):\n    store(v_7)\nelse:\n    store(0.0)",
        None,
        id="loop_with_else",
    ),
    pytest.param(
        "while False:\n    store(0.0)\nelse:\n    store(1.0)",
        None,
        id="while_with_else",
    ),
    pytest.param("with entered(1.0) as v_7:\n    store(v_7)", None, id="with_as"),
    pytest.param(
        "with entered(1.0), entered(2.0):\n    store(0.0)", None, id="with_two_items"
    ),
    pytest.param("if i > 5:\n    return", None, id="return"),
    pytest.param("if i > 5:\n    break", None, id="break"),
    pytest.param("if i > 5:\n    continue", None, id="continue"),
    pytest.param("if i > 5:\n    raise ValueError", None, id="raise"),
    pytest.param("v_7 = (k := 1.0)", None, id="walrus_in_a_dead_temporary"),
    pytest.param("store(k := 1.0)", None, id="walrus"),
    pytest.param("unused = (k for k in range(1))", None, id="generator"),
    pytest.param("unused = {k for k in (1,)}", None, id="set_comprehension"),
    pytest.param("unused = {k: k for k in (1,)}", None, id="dict_comprehension"),
    pytest.param(
        "unused = [k for k, j in ((1, 2),)]", None, id="comprehension_over_a_tuple"
    ),
    pytest.param("unused = {1.0}", None, id="set_display"),
    pytest.param("unused = lambda: i", None, id="lambda_reads_a_name_of_the_body"),
    pytest.param(
        "unused = lambda k=i: k", None, id="lambda_default_reads_a_name_of_the_body"
    ),
    pytest.param("unused = f'{i}'", None, id="f_string"),
    pytest.param("def unused():\n    return 0.0", None, id="def"),
    pytest.param("async def unused():\n    return 0.0", None, id="async_def"),
    pytest.param(
        "def unused[T](x: T) -> T:\n    return x",
        None,
        id="def_with_type_parameters",
        marks=_PY312,
    ),
    pytest.param("def unused():\n    nonlocal v_9", None, id="nonlocal"),
    pytest.param("class Unused:\n    pass", None, id="class"),
    pytest.param("import math as unused", None, id="import"),
    pytest.param("from math import pi as unused", None, id="import_from"),
    pytest.param(
        "try:\n    store(0.0)\nexcept ValueError as unused:\n    store(1.0)",
        None,
        id="exception_handler_name",
    ),
    pytest.param(
        "try:\n    store(0.0)\nexcept* ValueError as unused:\n    store(1.0)",
        None,
        id="exception_group_handler_name",
        marks=_PY311,
    ),
    pytest.param(
        "match i:\n    case unused:\n        store(0.0)", None, id="match_capture"
    ),
    pytest.param(
        "match [i]:\n    case [*unused]:\n        store(0.0)", None, id="match_star"
    ),
    pytest.param(
        "match {}:\n    case {**unused}:\n        store(0.0)",
        None,
        id="match_mapping_rest",
    ),
    pytest.param("global unused", None, id="global"),
    pytest.param("del v_9", None, id="delete"),
    pytest.param("type Unused = int", None, id="type_alias", marks=_PY312),
]


@pytest.mark.parametrize(("construct", "load"), _OUTSIDE)
def test_a_body_outside_the_modeled_forms_comes_back_as_it_came(
    construct: str, load: type[ast.AST] | None
) -> None:
    """Through every step of the recip hoist (the dead-code step among
    them, which would remove ``v_9``) and through the exact division's
    redo, a body that holds the construct comes back as it came."""
    for template, run in ((_ALL_STEPS, _recip), (_SWEEP, _redo)):
        body = _body_with(template, construct, load=load)
        before = ast.dump(ast.Module(body=body, type_ignores=[]))
        after = run(body)
        assert ast.dump(ast.Module(body=after, type_ignores=[])) == before


def test_the_dead_code_step_keeps_a_temporary_that_an_augmented_assignment_reads() -> (
    None
):
    """``v_9 += 2.0`` reads ``v_9`` without a load of it: the assignment
    ahead of it stays."""
    source = "v_9 = 1.0\nfor i in range(2):\n    v_9 += 2.0\n"
    expected, stored, text = _hoisted(source, fast_math=False)
    assert stored == expected
    assert "v_9 = 1.0" in text


# A value that consumes an iterator: the dead-code step keeps its assignment,
# which the store behind it sees.
_CONSUMES = {
    "comprehension": "it = iter((1.0, 2.0))\nv_0 = [x for x in it]\nstore(next(it, 0.0))\n",
    "starred_element": "it = iter((1.0, 2.0))\nv_0 = [*it]\nstore(next(it, 0.0))\n",
    "dict_unpacking": "m = keys_counter()\nv_0 = {**m}\nstore(m.calls)\n",
}


@pytest.mark.parametrize("name", _CONSUMES)
def test_the_dead_code_step_keeps_an_assignment_whose_value_consumes_an_iterator(
    name: str,
) -> None:
    expected, stored, text = _hoisted(_CONSUMES[name], fast_math=False)
    assert stored == expected
    assert "v_0 = " in text


# A statement ahead of the redo's sweep that binds ``load``, which the sweep
# binds first, and the names the redo saves ahead of the sweep: a
# comprehension's target binds nothing there (``acc`` alone is saved), a loop
# that surely runs binds it (it is saved too), a loop of no trips and a branch
# taken at trace time may not, and the redo is declined.  (statement, the names
# saved, or None for no redo)
_AHEAD = {
    "comprehension_target": ("unused = [load for load in (1.0,)]", ["acc"]),
    "loop_that_surely_runs": (
        "for load in (1.0,):\n    unused = load",
        ["acc", "load"],
    ),
    "loop_of_no_trips": ("for load in ():\n    unused = load", None),
    "branch_taken_at_trace_time": (
        "if cutlass.const_expr(flag):\n    load = cutlass.Float32(1.0)",
        None,
    ),
}


@pytest.mark.parametrize("name", _AHEAD)
def test_the_redo_saves_only_what_is_bound_ahead_of_the_sweep(name: str) -> None:
    construct, saves = _AHEAD[name]
    text = _text(_redo(_body_with(_SWEEP, construct)))
    saved = sorted(re.findall(r"_helion_exdiv_save_\d+_(\w+) = ", text))
    if saves is None:
        assert "_cute_exact_div_redo_f32(" not in text
        assert saved == []
    else:
        assert "_cute_exact_div_redo_f32(" in text
        assert saved == saves


# The barriers of the reciprocal hoist and sharing and of the scale hoist: a
# store through a name (``d[()] = v``, a 0-d numpy array here) changes what it
# holds, so the steps do not take it for unchanged across the store; and ahead
# of an unrolled loop that may run no trip (``cutlass.range_constexpr(n)``) no
# value is computed from what its body reads.  With a twin each where the step
# rewrites.  (statements, texts the pass's output holds, texts it does not)
_BARRIERS = {
    "store_through_the_divisor": (
        (
            "d = numpy.array(2.0)\nfor i in range(3):\n    d[()] = 5.0 + i\n"
            "    store(float(a / d))\n"
        ),
        (),
        ("_helion_inv_div_",),
    ),
    "store_through_a_shared_divisor": (
        (
            "v = numpy.array(2.0)\nfor i in range(3):\n    store(float(a / v))\n"
            "    v[()] = 5.0 + i\n    store(float(b / v))\n"
        ),
        (),
        ("_helion_inv_div_",),
    ),
    "store_through_the_invariant": (
        (
            "d = numpy.array(2.0)\nfor i in range(3):\n    d[()] = 5.0 + i\n"
            "    store(float((a - d) * 2.0))\n"
        ),
        ("_helion_scaled_0 = a * 2.0",),
        ("= d * 2.0",),
    ),
    "store_through_the_operand": (
        (
            "d = numpy.array(2.0)\nfor i in range(3):\n    v_0 = d - b\n"
            "    d[()] = 5.0 + i\n    store(float(v_0 * 2.0))\n"
        ),
        (),
        ("_helion_scaled_",),
    ),
    "unrolled_loop_of_no_trips": (
        (
            "n = 0\nfor j in range(2):\n    for k in cutlass.range_constexpr(n):\n"
            "        store(a / d)\n    d = cutlass.Float32(2.0 + j)\n"
        ),
        (),
        ("_helion_inv_div_",),
    ),
    "unrolled_loop_that_surely_runs": (
        (
            "for j in range(2):\n    d = cutlass.Float32(2.0 + j)\n"
            "    for k in cutlass.range_constexpr(2):\n        store(a / d)\n"
        ),
        ("_helion_inv_div_0 = 1.0 / d",),
        (),
    ),
}


@pytest.mark.parametrize("name", _BARRIERS)
def test_a_store_through_a_name_or_a_loop_of_no_trips_is_a_barrier(name: str) -> None:
    source, held, not_held = _BARRIERS[name]
    expected, stored, text = _hoisted(source, fast_math=True)
    assert stored == expected
    assert all(piece in text for piece in held)
    assert not any(piece in text for piece in not_held)


# A target that the lowering builds in a ``Load`` context binds by its position:
# each step sees the binding (the snapshot stays, the divisor and the operand
# are not taken for unchanged).  (statements, the node kind whose target gets
# a ``Load`` context, fast_math, texts the pass's output does not hold)
_BY_POSITION = {
    "assignment_rebinds_the_root": (
        (
            "for i in range(3):\n    a_copy = a\n    a = cutlass.Float32(5.0 + i)\n"
            "    store(a_copy)\n"
        ),
        ast.Assign,
        False,
        (),
    ),
    "tuple_target_rebinds_the_divisor": (
        (
            "for i in range(3):\n    b, unused = (cutlass.Float32(5.0 + i), 0.0)\n"
            "    store(a / b)\n"
        ),
        ast.Assign,
        True,
        ("_helion_inv_div_",),
    ),
    "augmented_target_is_the_divisor": (
        "for i in range(3):\n    b += 1.0\n    store(a / b)\n",
        ast.AugAssign,
        True,
        ("_helion_inv_div_",),
    ),
    "loop_target_is_the_divisor": (
        (
            "for i in range(2):\n    for b in (4.0 + i,):\n        store(0.0)\n"
            "    store(a / b)\n"
        ),
        ast.For,
        True,
        ("_helion_inv_div_",),
    ),
    "comprehension_target_is_the_operand": (
        "for i in range(3):\n    v_0 = a - b\n    store([v_0 * 2.0 for a in (5.0 + i,)][0])\n",
        ast.comprehension,
        True,
        ("_helion_scaled_",),
    ),
}


@pytest.mark.parametrize("name", _BY_POSITION)
def test_a_target_in_a_load_context_binds_by_its_position(name: str) -> None:
    source, kind, fast_math, not_held = _BY_POSITION[name]
    expected, _ = _stores(source, {}, hoist=False)
    body = _body_with(_START + "construct()\nstore(a)\nstore(b)\n", source, load=kind)
    body = hoist_loop_invariant_recips(body, {}, fast_math=fast_math)
    text = _text(body)
    stored, _ = _stores_text(text)
    assert stored == expected
    assert not any(piece in text for piece in not_held)
