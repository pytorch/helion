"""CPU-only unit tests for cross-block MPP tile sharing and barrier elision."""

from __future__ import annotations

import ast
import textwrap

import pytest

from helion._compiler.metal.mpp_matmul import BARRIER
from helion._compiler.metal.msl_ast_walker import EmitState
from helion._compiler.metal.tile_sharing import share_tiles
from helion._testing import skipUnlessBackends

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def _is_barrier(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == BARRIER
    )


def test_share_tiles_merges_disjoint_sibling_loops_with_lca_barriers() -> None:
    body = ast.parse(
        textwrap.dedent(
            """
            for h in range(4):
                for i in range(2):
                    _helion_mpp_materialize(s0, _mpp_mat, 16)
                    v0 = _mpp_mat[idx]
                for j in range(2):
                    _helion_mpp_materialize(s1, _mpp_mat_1, 16)
                    v1 = _mpp_mat_1[idx]
            """
        )
    ).body
    buffers: list[tuple[str, str, int | str]] = [
        ("_mpp_mat", "float", 256),
        ("_mpp_mat_1", "float", 256),
    ]
    shared_body, declared = share_tiles(body, buffers)
    assert declared == [("_mpp_mat", "float", 256)]
    outer_for = shared_body[0]
    assert isinstance(outer_for, ast.For)
    # Enclosing loop now has: full_for, BARRIER, partial_for, BARRIER.
    assert len(outer_for.body) == 4
    assert isinstance(outer_for.body[0], ast.For)
    assert _is_barrier(outer_for.body[1])
    assert isinstance(outer_for.body[2], ast.For)
    assert _is_barrier(outer_for.body[3])
    # Second loop was renamed to the shared buffer.
    assert "_mpp_mat_1" not in ast.unparse(outer_for.body[2])
    assert "_mpp_mat" in ast.unparse(outer_for.body[2])


def test_share_tiles_refuses_cross_block_merge_under_if_or_vec_prefix() -> None:
    if_body = ast.parse(
        textwrap.dedent(
            """
            for h in range(4):
                if flag:
                    for i in range(2):
                        _helion_mpp_materialize(s0, _mpp_mat, 16)
                        v0 = _mpp_mat[idx]
                for j in range(2):
                    _helion_mpp_materialize(s1, _mpp_mat_1, 16)
                    v1 = _mpp_mat_1[idx]
            """
        )
    ).body
    buffers: list[tuple[str, str, int | str]] = [
        ("_mpp_mat", "float", 256),
        ("_mpp_mat_1", "float", 256),
    ]
    _, declared = share_tiles(if_body, buffers)
    assert len(declared) == 2

    def make_vec_fixture(
        second_name: str,
    ) -> tuple[list[ast.stmt], list[tuple[str, str, int | str]]]:
        src = textwrap.dedent(
            f"""
            for h in range(4):
                for i in range(2):
                    _helion_mpp_materialize(s0, _mpp_mat, 16)
                    v0 = _mpp_mat[idx]
                for j in range(2):
                    _helion_mpp_materialize(s2, _mpp_mat_2, 16)
                    v2 = _mpp_mat_2[idx]
                    _helion_mpp_stage({second_name}, idx, x, True, ())
                    v1 = {second_name}[idx]
            """
        )
        return (
            ast.parse(src).body,
            [
                ("_mpp_mat", "float", 256),
                ("_mpp_mat_2", "float", 256),
                (second_name, "float", 16),
            ],
        )

    vec_body, vec_buffers = make_vec_fixture("_mpp_vec_1")
    vec_shared, vec_declared = share_tiles(vec_body, vec_buffers)
    assert any(n == "_mpp_vec_1" for n, _, _ in vec_declared)
    assert "_mpp_vec_1" in ast.unparse(ast.Module(vec_shared, []))

    # Positive control: renaming the same fenced buffer to an eligible prefix merges it.
    tile_body, tile_buffers = make_vec_fixture("_mpp_tile_1")
    tile_shared, tile_declared = share_tiles(tile_body, tile_buffers)
    assert not any(n == "_mpp_tile_1" for n, _, _ in tile_declared)
    assert "_mpp_tile_1" not in ast.unparse(ast.Module(tile_shared, []))


def test_emit_state_barrier_elides_consecutive_duplicate() -> None:
    state = EmitState()
    parts: list[str] = []
    state.barrier(parts, "    ")
    parts.append("    thread auto& s_t = _mpp_c_0;")
    state.barrier(parts, "    ")
    parts.append("    _mpp_mat[0] = 1.0f;")
    state.barrier(parts, "    ")
    assert parts == [
        "    threadgroup_barrier(mem_flags::mem_threadgroup);",
        "    thread auto& s_t = _mpp_c_0;",
        "    _mpp_mat[0] = 1.0f;",
        "    threadgroup_barrier(mem_flags::mem_threadgroup);",
    ]
