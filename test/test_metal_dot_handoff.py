"""CPU codegen tests for Metal multi-producer dot handoffs and MPP optimizations."""

from __future__ import annotations

import ast
import re
import textwrap

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask

import helion
from helion._compiler.metal import metal_jit
from helion._compiler.metal.lane_fold import unroll_lane_folds
from helion._compiler.metal.mask_elision import MppHandoffUnavailable
from helion._compiler.metal.mpp_matmul import _run_lane_loops_once
from helion._compiler.metal.mpp_matmul import names_read
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def _window(b, h, q, kv):
    return (q >= kv) & (q - kv < 128)


def _causal(b, h, q, kv):
    return q >= kv


def _score(score, b, h, q, kv):
    return score + (q - kv) * 0.001


def _example_source(
    dtype, ragged, warps, block_m=16, block_n=16, block_size=64, mode="mpp"
):
    flex = import_example("flex_attention")
    mask_fn = _window if block_size == 64 else _causal
    m, n, hq, hk = (
        (193, 177, 4, 2)
        if ragged
        else (max(192, block_size * 2), max(192, block_size * 2), 2, 2)
    )
    q = torch.empty((1, hq, m, 64), dtype=dtype)
    k = torch.empty((1, hk, n, 64), dtype=dtype)
    lse2 = torch.empty((1, hq, m))
    mask = create_block_mask(
        mask_fn, None, None, m, n, device=q.device, BLOCK_SIZE=block_size
    )
    tables = flex._q_block_tables(mask)
    assert int(tables[0].sum()) > 0 and int(tables[2].sum()) > 0
    backward = helion.kernel(
        flex.helion_flex_attention_backward_kernel.fn,
        backend="metal",
        static_shapes=True,
        fast_math=True,
    )
    return render_msl(
        backward,
        (
            q,
            k,
            k.clone(),
            q.clone(),
            lse2,
            lse2.clone(),
            _score,
            flex._identity_grad,
            *tables,
            mask_fn,
            block_size,
            block_size,
            0.125,
            ragged,
        ),
        helion.Config(
            block_sizes=[block_m, block_n], num_warps=warps, metal_matmul=mode
        ),
    )


@pytest.mark.parametrize(
    "dtype, ragged, warps",
    [
        (torch.float16, False, 2),
        (torch.bfloat16, True, 4),
        (torch.float32, False, 4),
    ],
)
def test_flex_backward_local_dot_handoff(dtype, ragged, warps):
    msl = _example_source(dtype, ragged, warps)
    # QK, dOV, dV, dQ, dK in each of the unchanged full and partial walks.
    runs = re.findall(r"(_mpp_op_\d+)\.run\(", msl)
    assert len(set(runs)) == 10
    assert "atomic_fetch_add_explicit" in msl
    assert "tid[1] == 0" in msl
    assert "group_sum" not in msl
    # Shared transposed dS staging computes exp2 twice per walk (P and dS),
    # never three times, and reads dS transposed in dQ's descriptor.
    assert msl.count("exp2(") == 4
    assert msl.count("true, false, false, matmul2d_descriptor::mode::multiply)") == 2
    # Sibling-loop tile sharing plus SymInt invariant K/V device views keep
    # 16x16 scratch to 3 threadgroup buffers (no separate full/partial copies).
    tg_bufs = [
        ln.strip() for ln in msl.splitlines() if ln.strip().startswith("threadgroup ")
    ]
    assert len(tg_bufs) == 3
    assert re.search(r"tensor<device \w+.*>\(key \+", msl)
    assert re.search(r"tensor<device \w+.*>\(value \+", msl)
    # Prerequisite float results publish to row-major threadgroup scratch.
    publishes = re.findall(
        r"_mpp_(?:mat|tile|seed)\w*\[_e_m \* 16 \+ _e_n\] = \*_it;", msl
    )
    assert len(publishes) >= 4
    # No back-to-back redundant threadgroup barriers.
    assert not re.search(
        r"threadgroup_barrier\(mem_flags::mem_threadgroup\);\s*"
        r"threadgroup_barrier\(mem_flags::mem_threadgroup\);",
        msl,
    )
    if ragged:
        assert "177" in msl and "193" in msl
        assert msl.count("helion_bf16_rne(") > 2
        assert not re.search(r"threadgroup bfloat _mpp_tile", msl)


def test_flex_backward_handoff_falls_back_when_scratch_exceeds_budget(
    monkeypatch: pytest.MonkeyPatch,
):
    # 128x16 dQ materialization (128 * 64 * 4 = 32 KiB) plus score/dS tiles
    # exceeds Metal's 32 KiB threadgroup memory limit -> clean scalar fallback.
    raised: list[str] = []
    orig = metal_jit.check_materialized_dot_body

    def spy(*args: object, **kwargs: object) -> None:
        try:
            orig(*args, **kwargs)  # type: ignore[arg-type]
        except MppHandoffUnavailable as exc:
            raised.append(str(exc))
            raise

    monkeypatch.setattr(metal_jit, "check_materialized_dot_body", spy)
    msl = _example_source(
        torch.float32, False, 4, block_m=128, block_n=16, block_size=128
    )
    assert any("threadgroup scratch budget" in msg for msg in raised)
    assert not re.search(r"_mpp_op_\d+\.run\(", msl)
    assert "atomic_fetch_add_explicit" in msl
    assert "_mpp_mat" not in msl


def test_invariant_view_outer_symint_sign_checks():
    # Single-trip inner loop (M=16, block=16) activates _once_views so
    # _invariant_view directly decides whether q_i binds as a device view.
    @helion.kernel(backend="metal", static_shapes=True)
    def pos_outer_head(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        H, M, D = q.size()
        D = hl.specialize(D)
        out = torch.empty((H, M, M), dtype=torch.float32, device=q.device)
        for tile_h, tile_m in hl.tile([H, M]):
            q_i = q[tile_h.begin, tile_m, :]
            for tile_n in hl.tile(M):
                k_j = k[tile_h.begin, tile_n, :]
                out[tile_h.begin, tile_m, tile_n] = hl.dot(
                    q_i, k_j.T, out_dtype=torch.float32
                )
        return out

    @helion.kernel(backend="metal", static_shapes=True)
    def neg_expr_outer_head(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        H, M, D = q.size()
        D = hl.specialize(D)
        out = torch.empty((H, M, M), dtype=torch.float32, device=q.device)
        for tile_h, tile_m in hl.tile([H, M]):
            q_i = q[tile_h.begin - H, tile_m, :]
            for tile_n in hl.tile(M):
                k_j = k[tile_h.begin, tile_n, :]
                out[tile_h.begin, tile_m, tile_n] = hl.dot(
                    q_i, k_j.T, out_dtype=torch.float32
                )
        return out

    @helion.kernel(backend="metal", static_shapes=True)
    def neg_begin_outer_head(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        _, M, D = q.size()
        D = hl.specialize(D)
        out = torch.empty((M, M), dtype=torch.float32, device=q.device)
        for tile_h, tile_m in hl.tile([-1, 0], [0, M]):
            q_i = q[tile_h.begin, tile_m, :]
            for tile_n in hl.tile(M):
                k_j = k[0, tile_n, :]
                out[tile_m, tile_n] = hl.dot(q_i, k_j.T, out_dtype=torch.float32)
        return out

    q = torch.empty((2, 16, 64), dtype=torch.float16)
    k = torch.empty((2, 16, 64), dtype=torch.float16)
    cfg = helion.Config(block_sizes=[1, 16, 16], num_warps=4, metal_matmul="mpp")
    pos_msl = render_msl(pos_outer_head, (q, k), cfg)
    neg_expr_msl = render_msl(neg_expr_outer_head, (q, k), cfg)
    neg_begin_msl = render_msl(neg_begin_outer_head, (q, k), cfg)
    assert re.search(r"_mpp_op_\d+\.run\(", pos_msl)
    assert re.search(r"_mpp_op_\d+\.run\(", neg_expr_msl)
    assert re.search(r"_mpp_op_\d+\.run\(", neg_begin_msl)
    assert re.search(r"tensor<device half.*>\(q \+", pos_msl)
    assert not re.search(r"tensor<device half.*>\(q \+", neg_expr_msl)
    assert not re.search(r"tensor<device half.*>\(q \+", neg_begin_msl)


def test_transpose_sharing_keeps_partner_descriptor_classes_consistent():
    @helion.kernel(backend="metal", static_shapes=True)
    def partner_with_transpose(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, D = a.size()
        D = hl.specialize(D)
        out1 = torch.empty((N, D), dtype=torch.float32, device=a.device)
        out2 = torch.empty((N, D), dtype=torch.float32, device=a.device)
        for tile_n in hl.tile(N):
            a_j = a[tile_n, :]
            b_j = b[tile_n, :]
            acc = hl.zeros([tile_n, D], dtype=torch.float32)
            for tile_m in hl.tile(N):
                c_i = c[tile_m, :]
                d_i = d[tile_m, :]
                s = hl.dot(a_j, c_i.T, out_dtype=torch.float32)
                dp = hl.dot(b_j, d_i.T, out_dtype=torch.float32)
                u = s * dp
                p1 = hl.dot(u.T, a_j, out_dtype=torch.float32)
                p2 = hl.dot(u.T + 1.0, a_j, out_dtype=torch.float32)
                out1[tile_m, :] = p1 + p2
                acc = hl.dot(u, c_i, acc=acc)
            out2[tile_n, :] = acc
        return out1, out2

    x = torch.empty((64, 64), dtype=torch.float32)
    msl = render_msl(
        partner_with_transpose,
        (x, x.clone(), x.clone(), x.clone()),
        helion.Config(block_sizes=[16, 16], num_warps=4, metal_matmul="mpp"),
    )
    assert len(set(re.findall(r"(_mpp_op_\d+)\.run\(", msl))) == 5


def test_handoff_trial_matches_final_planner_with_invariant_views():
    # Outer load a_j becomes an invariant view under materialized+once_views,
    # while b_j is loaded inside tile_m so s and dp become partners and
    # stage s*dp via elements; trial and final planner must agree cleanly.
    @helion.kernel(backend="metal", static_shapes=True)
    def trial_final_parity(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
    ) -> torch.Tensor:
        N, D = a.size()
        D = hl.specialize(D)
        out = torch.empty((N, D), dtype=torch.float32, device=a.device)
        for tile_n in hl.tile(N):
            a_j = a[tile_n, :]
            acc = hl.zeros([tile_n, D], dtype=torch.float32)
            for tile_m in hl.tile(N):
                b_j = b[tile_n, :]
                c_i = c[tile_m, :]
                d_i = d[tile_m, :]
                s = hl.dot(a_j, c_i.T, out_dtype=torch.float32)
                dp = hl.dot(b_j, d_i.T, out_dtype=torch.float32)
                acc = hl.dot(s * dp, c_i, acc=acc)
            out[tile_n, :] = acc
        return out

    x = torch.empty((64, 64), dtype=torch.float32)
    msl = render_msl(
        trial_final_parity,
        (x, x.clone(), x.clone(), x.clone()),
        helion.Config(block_sizes=[16, 16], num_warps=4, metal_matmul="mpp"),
    )
    assert "kernel void" in msl
    # Trial and final planner both decline materialized handoff here, falling
    # back cleanly to the scalar contraction instead of crashing mid-planning.
    assert not re.search(r"_mpp_op_\d+\.run\(", msl)


def test_distributed_bf16_lane_loop_skips_deal_when_sibling_folds_same_lane():
    def run_case(with_fold: bool) -> list[ast.stmt]:
        fold_sibling = (
            "\nfor slice_lane_0 in range(16):\n"
            "    s = _metal_lane_fold('sum', static_cast(float, slice_lane_0), slice_lane_0, 'float')\n"
            "tl.store(out, s)\n"
            if with_fold
            else ""
        )
        body = ast.parse(
            textwrap.dedent(
                """
                _mpp_owner = tid[0] == 0 and tid[2] == 0
                for slice_lane_0 in range(16):
                    v_1 = helion_bf16_rne(static_cast(float, slice_lane_0))
                    _helion_mpp_stage(_mpp_tile, tid[1] * 16 + slice_lane_0, v_1, slice_lane_0 < 16 and _mpp_owner, (0, 2))
                    for offset_3 in tl.range(0, 64, 16):
                        acc = _helion_mpp_run(0)
                    _helion_mpp_stage(_mpp_tile_1, tid[1] * 16 + slice_lane_0, v_1, slice_lane_0 < 16 and _mpp_owner, (0, 2))
                """
            )
            + fold_sibling
        ).body
        return _run_lane_loops_once(
            body,
            {"acc"},
            {},
            frozenset({"_mpp_tile", "_mpp_tile_1"}),
            tg_size=(16, 32, 1),
        )

    def unparse(stmts: list[ast.stmt]) -> str:
        return ast.unparse(ast.fix_missing_locations(ast.Module(stmts, [])))

    # Positive control: without the sibling fold, distributed loops are dealt.
    no_fold_src = unparse(run_case(with_fold=False))
    assert "range(tid[" in no_fold_src

    # With a sibling fold on slice_lane_0, deal() skips the distributed loops
    # so unroll_lane_folds sees a constant range(16) extent.
    rewritten = run_case(with_fold=True)
    assert "range(tid[" not in unparse(rewritten)
    unrolled = unroll_lane_folds(rewritten, names_read)
    assert "_metal_lane_fold(" not in unparse(unrolled)

    # Nested lane loops: inner slice_lane_0 folded by a sibling must also skip
    # dealing the nest via spread_nest.
    def run_nested(with_fold: bool) -> list[ast.stmt]:
        fold_sibling = (
            "\nfor slice_lane_0 in range(32):\n"
            "    s = _metal_lane_fold('sum', static_cast(float, slice_lane_0), slice_lane_0, 'float')\n"
            "tl.store(out, s)\n"
            if with_fold
            else ""
        )
        body = ast.parse(
            textwrap.dedent(
                """
                _mpp_owner = tid[0] == 0 and tid[2] == 0
                for slice_lane_1 in range(8):
                    for slice_lane_0 in range(32):
                        v_1 = helion_bf16_rne(static_cast(float, slice_lane_1 * 32 + slice_lane_0))
                        _helion_mpp_stage(_mpp_tile, slice_lane_1 * 32 + slice_lane_0, v_1, _mpp_owner, (0, 2))
                    for offset_3 in tl.range(0, 64, 16):
                        acc = _helion_mpp_run(0)
                """
            )
            + fold_sibling
        ).body
        return _run_lane_loops_once(
            body,
            {"acc"},
            {},
            frozenset({"_mpp_tile"}),
            tg_size=(8, 1, 4),
        )

    assert "range(tid[" in unparse(run_nested(with_fold=False))
    nested_rewritten = run_nested(with_fold=True)
    assert "range(tid[" not in unparse(nested_rewritten)
    nested_unrolled = unroll_lane_folds(nested_rewritten, names_read)
    assert "_metal_lane_fold(" not in unparse(nested_unrolled)
