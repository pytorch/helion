"""The loop-invariant hoists' analyses: dominance summaries keep large
generated loops cheap to analyze, and the alias inlining keeps a snapshot
that a read elsewhere still sees (a read after its loop, a root rebound in
a nested block)."""

from __future__ import annotations

import ast
import builtins
import textwrap
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.hoist_loop_invariant_recip import _collect_assigns_in_body
from helion._compiler.cute.hoist_loop_invariant_recip import hoist_loop_invariant_recips
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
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
    ],
)
def test_a_snapshot_read_outside_its_loop_stays(source: str, kept: bool) -> None:
    body = hoist_loop_invariant_recips(ast.parse(source).body, fast_math=False)
    code = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert ("x_copy = x\n" in code + "\n") == kept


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
