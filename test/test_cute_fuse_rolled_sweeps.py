"""Tests for ``helion._compiler.cute.fuse_rolled_sweeps``."""

from __future__ import annotations

import ast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.ast_read_writes import ReadWrites
from helion._compiler.cute.fuse_rolled_sweeps import fuse_independent_rolled_sweeps
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _three_independent_sums(
    g: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s0 = torch.empty((g.size(0),), dtype=torch.float32, device=g.device)
    s1 = torch.empty((g.size(0),), dtype=torch.float32, device=g.device)
    s2 = torch.empty((g.size(0),), dtype=torch.float32, device=g.device)
    out = torch.empty_like(g)
    for tile_r, tile_q in hl.tile([g.size(0), g.size(1)], block_size=[None, 4]):
        gv = g[tile_r, tile_q, :].to(torch.float32)
        v1 = x1[tile_r, tile_q, :].to(torch.float32)
        v2 = x2[tile_r, tile_q, :].to(torch.float32)
        t0 = torch.sum(torch.sum(gv, -1), -1)
        t1 = torch.sum(torch.sum(gv * v1, -1), -1)
        t2 = torch.sum(torch.sum(gv * v2, -1), -1)
        s0[tile_r] = t0
        s1[tile_r] = t1
        s2[tile_r] = t2
        out[tile_r, tile_q, :] = (
            gv + v1 + v2 - t0[:, None, None] - t1[:, None, None] - t2[:, None, None]
        ).to(g.dtype)
    return s0, s1, s2, out


def _dependent_softmax(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r in hl.tile(x.size(0)):
        xv = x[tile_r, :].to(torch.float32)
        m = torch.amax(xv, -1, keepdim=True)
        e = torch.exp(xv - m)
        d = torch.sum(e, -1, keepdim=True)
        out[tile_r, :] = (e / d).to(x.dtype)
    return out


def _rolled_config(bound: object) -> helion.Config:
    spec = bound.config_spec  # type: ignore[attr-defined]
    (rdim,) = spec.reduction_loops.valid_block_ids()
    return spec.normalized_config(
        helion.Config(
            block_sizes=[1],
            reduction_loops=[1024],
            num_threads=[
                256 if bid == rdim else 1 for bid in spec.num_threads.valid_block_ids()
            ],
            cute_vector_widths=[
                4 if bid == rdim else 1
                for bid in spec.cute_vector_widths.valid_block_ids()
            ],
            cute_reduction_reloads=["gmem"],
        )
    )


def test_independent_rolled_reduction_sweeps_fuse_and_cse_loads() -> None:
    """Three independent rolled sums over ``(g, x1, x2)`` merge from 4
    ``for roffset_`` sweeps into 2 (one fused reduction sweep plus one
    epilogue sweep) and load each of the 4 ``tile_q`` rows of ``g`` once in
    the fused sweep instead of three times."""
    k = helion.kernel(_three_independent_sums, backend="cute", static_shapes=True)
    args = (
        torch.empty(16, 4, 2048, dtype=torch.bfloat16),
        torch.empty(16, 4, 2048, dtype=torch.bfloat16),
        torch.empty(16, 4, 2048, dtype=torch.bfloat16),
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(k, args)
        code = bound.to_code(_rolled_config(bound))
    assert code.count("for roffset_") == 2, code
    tree = ast.parse(code)
    kdef = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("_helion_")
    )
    sweeps = [n for n in kdef.body if isinstance(n, ast.For)]
    assert len(sweeps) == 2
    assert ast.unparse(sweeps[0]).count("g.iterator") == 4, ast.unparse(sweeps[0])


def test_dependent_rolled_reductions_do_not_fuse() -> None:
    """Softmax's ``sum(exp(x - amax))`` depends on ``amax``, so its two
    reduction sweeps stay separate (3 sweeps total with the epilogue)."""
    k = helion.kernel(_dependent_softmax, backend="cute", static_shapes=True)
    with mock_cuda_unavailable():
        bound = cpu_bind(k, (torch.empty(16, 2048, dtype=torch.bfloat16),))
        code = bound.to_code(_rolled_config(bound))
    assert code.count("for roffset_") == 3, code


def test_fuse_rolled_sweeps_merges_with_collision_renames_and_prefix_cse() -> None:
    """Positive AST test: merging two independent sweeps that share a load
    renames colliding locals, value-numbers identical prefix expressions, and
    preserves a prefix variable updated inside the V-loop."""
    src = """
seed = cutlass.Float32(1.0)
acc0 = cutlass.Float32(0.0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
    for lane in range(1):
        base0 = roffset_1 + lane
        vec0 = cute.arch.load(x.iterator + base0, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
        tmp = base0 + 10
        running = seed
        for v0 in cutlass.range_constexpr(2):
            saved = running
            running = running + cutlass.Float32(1.0)
            acc0 = acc0 + saved + cutlass.Float32(tmp) + cutlass.Float32(vec0[v0])
r0 = _cute_grouped_reduce_shared_two_stage(acc0, 'sum', cutlass.Float32(0.0))
acc1 = cutlass.Float32(0.0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
    for lane in range(1):
        base1 = roffset_1 + lane
        vec1 = cute.arch.load(x.iterator + base1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
        tmp = base1 + 20
        for v1 in cutlass.range_constexpr(2):
            acc1 = acc1 + cutlass.Float32(tmp) + cutlass.Float32(vec1[v1])
r1 = _cute_grouped_reduce_shared_two_stage(acc1, 'sum', cutlass.Float32(0.0))
"""
    fused = fuse_independent_rolled_sweeps(ast.parse(src).body)
    assert sum(isinstance(s, ast.For) for s in fused) == 1
    rendered = ast.unparse(ast.Module(body=fused, type_ignores=[]))
    # ``base1`` and ``vec1`` were CSE'd into ``base0`` and ``vec0``; colliding
    # ``tmp`` was renamed; ``running = seed`` and ``saved = running`` were both
    # preserved because the V-loop mutates ``running`` after ``saved`` reads it.
    assert "base1" not in rendered, rendered
    assert "vec1" not in rendered, rendered
    assert "tmp_rf1" in rendered, rendered
    assert "running = seed" in rendered, rendered
    assert "saved = running" in rendered, rendered
    assert (
        "acc0 = acc0 + saved + cutlass.Float32(tmp) + cutlass.Float32(vec0[v0])"
        in rendered
    ), rendered


def test_fuse_rolled_sweeps_rejects_dependencies_stores_and_outer_liveness() -> None:
    """Direct AST regressions: refuse fusion for cross-loop RAW, WAR against
    a protected name (live-out or carried), loop-1 writes to ``iter`` reads,
    enclosing-block live-out collisions, intervening stores, differing bounds,
    and disjoint-input sweeps with no shared load."""
    cases = [
        # 1. Sweep 2 reads ``carried_tmp`` written in sweep 1.
        """
acc0 = cutlass.Float32(0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2048), cutlass.Int32(1024)):
    for lane in range(1):
        vec0 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([4], cutlass.Uint32.mlir_type))
        carried_tmp = roffset_1 + 1
        for v in cutlass.range_constexpr(4):
            acc0 = acc0 + cutlass.Float32(vec0[v])
r0 = _cute_grouped_reduce_shared_two_stage(acc0, 'sum', cutlass.Float32(0))
acc1 = cutlass.Float32(0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2048), cutlass.Int32(1024)):
    for lane in range(1):
        vec1 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([4], cutlass.Uint32.mlir_type))
        y = carried_tmp + lane
        for v in cutlass.range_constexpr(4):
            acc1 = acc1 + cutlass.Float32(y) + cutlass.Float32(vec1[v])
""",
        # 2. Protected live-out ``y`` written in sweep 2 and read in sweep 1.
        """
y = cutlass.Float32(1.0)
acc0 = cutlass.Float32(0.0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
    for lane in range(1):
        vec0 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(2):
            acc0 = acc0 + y + cutlass.Float32(vec0[v])
acc1 = cutlass.Float32(0.0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
    for lane in range(1):
        vec1 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
        y = cutlass.Float32(2.0)
        for v in cutlass.range_constexpr(2):
            acc1 = acc1 + y + cutlass.Float32(vec1[v])
out = y + acc0 + acc1
""",
        # 3. Protected carried ``factor`` updated in sweep 2 and read in sweep 1.
        """
factor = cutlass.Float32(1.0)
acc0 = cutlass.Float32(0.0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
    for lane in range(1):
        vec0 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(2):
            acc0 = acc0 + factor + cutlass.Float32(vec0[v])
acc1 = cutlass.Float32(0.0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
    for lane in range(1):
        vec1 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(2):
            factor = factor + cutlass.Float32(1.0)
            acc1 = acc1 + factor + cutlass.Float32(vec1[v])
""",
        # 4. Sweep 1 writes a name read by the loop ``iter`` bound ``n``.
        """
acc0 = cutlass.Float32(0.0)
for roffset_1 in range(cutlass.Int32(0), n, cutlass.Int32(1)):
    for lane in range(1):
        vec0 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
        n = cutlass.Int32(4)
        for v in cutlass.range_constexpr(2):
            acc0 = acc0 + cutlass.Float32(vec0[v])
acc1 = cutlass.Float32(0.0)
for roffset_1 in range(cutlass.Int32(0), n, cutlass.Int32(1)):
    for lane in range(1):
        vec1 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(2):
            acc1 = acc1 + cutlass.Float32(vec1[v])
""",
        # 5. Intervening memory store prevents fusion.
        """
acc0 = cutlass.Float32(0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2048), cutlass.Int32(1024)):
    for lane in range(1):
        vec0 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([4], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(4):
            acc0 = acc0 + cutlass.Float32(vec0[v])
out0.iterator.store(acc0)
acc1 = cutlass.Float32(0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2048), cutlass.Int32(1024)):
    for lane in range(1):
        vec1 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([4], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(4):
            acc1 = acc1 + cutlass.Float32(vec1[v])
""",
        # 6. Differing loop bounds prevent fusion.
        """
acc0 = cutlass.Float32(0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2048), cutlass.Int32(1024)):
    for lane in range(1):
        vec0 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([4], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(4):
            acc0 = acc0 + cutlass.Float32(vec0[v])
acc1 = cutlass.Float32(0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(4096), cutlass.Int32(1024)):
    for lane in range(1):
        vec1 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([4], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(4):
            acc1 = acc1 + cutlass.Float32(vec1[v])
""",
        # 7. Disjoint input loads (zero shared memory traffic) do not fuse.
        """
acc0 = cutlass.Float32(0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2048), cutlass.Int32(1024)):
    for lane in range(1):
        vec0 = cute.arch.load(a.iterator + roffset_1, ir.VectorType.get([4], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(4):
            acc0 = acc0 + cutlass.Float32(vec0[v])
r0 = _cute_grouped_reduce_shared_two_stage(acc0, 'sum', cutlass.Float32(0))
acc1 = cutlass.Float32(0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2048), cutlass.Int32(1024)):
    for lane in range(1):
        vec1 = cute.arch.load(b.iterator + roffset_1, ir.VectorType.get([4], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(4):
            acc1 = acc1 + cutlass.Float32(vec1[v])
""",
    ]
    for src in cases:
        out = fuse_independent_rolled_sweeps(ast.parse(src).body)
        assert sum(isinstance(s, ast.For) for s in out) == 2, src

    # 8. Enclosing ``if`` live-out collision: ``t`` is read after the ``if``.
    src_enclosing = """
if cond:
    acc0 = cutlass.Float32(0.0)
    for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
        for lane in range(1):
            vec0 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
            t = cutlass.Float32(1.0)
            for v in cutlass.range_constexpr(2):
                acc0 = acc0 + t + cutlass.Float32(vec0[v])
    acc1 = cutlass.Float32(0.0)
    for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
        for lane in range(1):
            vec1 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
            t = cutlass.Float32(2.0)
            for v in cutlass.range_constexpr(2):
                acc1 = acc1 + t + cutlass.Float32(vec1[v])
out = t + acc0 + acc1
"""
    out_enc = fuse_independent_rolled_sweeps(ast.parse(src_enclosing).body)
    if_node = out_enc[0]
    assert isinstance(if_node, ast.If)
    assert sum(isinstance(s, ast.For) for s in if_node.body) == 2

    # 9. Enclosing ``for ... else`` live-out collision: ``t`` is read in ``else``.
    src_for_else = """
for outer in range(1):
    acc0 = cutlass.Float32(0.0)
    for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
        for lane in range(1):
            vec0 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
            t = cutlass.Float32(1.0)
            for v in cutlass.range_constexpr(2):
                acc0 = acc0 + t + cutlass.Float32(vec0[v])
    acc1 = cutlass.Float32(0.0)
    for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
        for lane in range(1):
            vec1 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
            t = cutlass.Float32(2.0)
            for v in cutlass.range_constexpr(2):
                acc1 = acc1 + t + cutlass.Float32(vec1[v])
else:
    out = t + acc0 + acc1
"""
    out_for_else = fuse_independent_rolled_sweeps(ast.parse(src_for_else).body)
    for_node = out_for_else[0]
    assert isinstance(for_node, ast.For)
    assert sum(isinstance(s, ast.For) for s in for_node.body) == 2

    # 10. Pre-rename ``_phi`` alias group: ``seed_next = seed + 1`` between the
    # sweeps merges into ``seed`` when ``ast_rename`` runs later, so moving it
    # ahead of sweep 1 would corrupt sweep 1's read of ``seed``.
    src_phi_alias = """
seed = cutlass.Float32(1.0)
acc0 = cutlass.Float32(0.0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
    for lane in range(1):
        vec0 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(2):
            acc0 = acc0 + seed * cutlass.Float32(vec0[v])
seed_next = seed + cutlass.Float32(1.0)
acc1 = cutlass.Float32(0.0)
for roffset_1 in range(cutlass.Int32(0), cutlass.Int32(2), cutlass.Int32(1)):
    for lane in range(1):
        vec1 = cute.arch.load(x.iterator + roffset_1, ir.VectorType.get([2], cutlass.Uint32.mlir_type))
        for v in cutlass.range_constexpr(2):
            acc1 = acc1 + seed_next * cutlass.Float32(vec1[v])
"""
    out_alias_blocked = fuse_independent_rolled_sweeps(
        ast.parse(src_phi_alias).body,
        rename_groups={"seed_next": "seed"},
    )
    assert sum(isinstance(s, ast.For) for s in out_alias_blocked) == 2
    out_unaliased = fuse_independent_rolled_sweeps(ast.parse(src_phi_alias).body)
    assert sum(isinstance(s, ast.For) for s in out_unaliased) == 1


def test_the_statements_behind_an_if_are_read_once() -> None:
    """The code in which warps multiply a tile of 32 x 8 has 772 ``if`` statements
    among 4,402, and the pass read all statements behind each of them again."""

    def statements_read(count: int) -> int:
        source = "if thread == {0}:\n    x_{0} = y[{0}]\n"
        body = ast.parse("".join(map(source.format, range(count)))).body
        with patch.object(ReadWrites, "from_ast", wraps=ReadWrites.from_ast) as reads:
            fuse_independent_rolled_sweeps(body)
        return reads.call_count

    assert statements_read(64) < 2.5 * statements_read(32)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_fused_independent_rolled_sweeps_match_eager() -> None:
    """GPU numerics check for fusing three independent rolled reduction
    sweeps."""
    torch.manual_seed(0)
    g = torch.randn(16, 4, 2048, device=DEVICE, dtype=torch.bfloat16)
    x1 = torch.randn(16, 4, 2048, device=DEVICE, dtype=torch.bfloat16)
    x2 = torch.randn(16, 4, 2048, device=DEVICE, dtype=torch.bfloat16)
    k = helion.kernel(
        _three_independent_sums,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    bound = k.bind((g, x1, x2))
    cfg = _rolled_config(bound)
    code = bound.to_code(cfg)
    assert code.count("for roffset_") == 2, code
    s0, s1, s2, out_g = bound.compile_config(cfg)(g, x1, x2)
    gf, x1f, x2f = g.float(), x1.float(), x2.float()
    expected_s0 = gf.sum((-1, -2))
    expected_s1 = (gf * x1f).sum((-1, -2))
    expected_s2 = (gf * x2f).sum((-1, -2))
    expected_out = (
        gf
        + x1f
        + x2f
        - expected_s0[:, None, None]
        - expected_s1[:, None, None]
        - expected_s2[:, None, None]
    ).to(torch.bfloat16)
    torch.testing.assert_close(s0, expected_s0, rtol=2e-3, atol=5e-3)
    torch.testing.assert_close(s1, expected_s1, rtol=2e-3, atol=5e-3)
    torch.testing.assert_close(s2, expected_s2, rtol=2e-3, atol=5e-3)
    torch.testing.assert_close(
        out_g.float(), expected_out.float(), rtol=2e-2, atol=2e-2
    )
