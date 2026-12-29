"""CPU-only codegen tests for in-register MPP/fragment carry across sibling K loops."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._compiler.metal import mpp_matmul
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True, fast_math=True)
def _two_walk_sibling_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    full_counts: torch.Tensor,
    partial_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, M, D = query.size()
    D = hl.specialize(D)
    N = key.size(2)
    block_m = hl.register_block_size(64)
    block_n = hl.register_block_size(64)
    out = torch.empty_like(query)
    lse = torch.empty((B, H, M), dtype=torch.float32, device=query.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M], block_size=[1, 1, block_m]):
        h = tile_h.begin
        r = tile_m.begin // 64
        fc = full_counts[r]
        pc = partial_counts[r]
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        q = query[tile_b, h, tile_m, :]
        acc = hl.zeros([tile_b, tile_m, D], dtype=torch.float32)
        # First sibling walk (full blocks, no mask).
        for tile_n in hl.tile(fc * 64, block_size=block_n):
            k = key[tile_b, h, tile_n, :]
            v = value[tile_b, h, tile_n, :]
            score = torch.bmm(q, k.transpose(1, 2), out_dtype=torch.float32) * 0.125
            m_ij = torch.maximum(m_i, torch.amax(score, -1))
            p = torch.exp2(score - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            m_i = m_ij
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v)
        # Second sibling walk (partial blocks, masked, sharing block_n).
        for tile_n in hl.tile(pc * 64, block_size=block_n):
            k = key[tile_b, h, tile_n, :]
            v = value[tile_b, h, tile_n, :]
            score = torch.bmm(q, k.transpose(1, 2), out_dtype=torch.float32) * 0.125
            valid = tile_m.index[None, :, None] >= tile_n.index[None, None, :]
            score = torch.where(
                valid & (tile_n.index[None, None, :] < N), score, -float("inf")
            )
            m_ij = torch.maximum(m_i, torch.amax(score, -1))
            m_safe = torch.where(m_ij == float("-inf"), 0.0, m_ij)
            p = torch.exp2(score - m_safe[:, :, None])
            alpha = torch.exp2(m_i - m_safe)
            m_i = m_ij
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v)
        out[tile_b, h, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
        lse[tile_b, tile_h, tile_m] = (m_i + torch.log2(l_i))[:, None, :]
    return out, lse


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_sibling_walk_carries_accumulator_in_registers_without_seed_tile(
    dtype: torch.dtype,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q = torch.empty((1, 4, 128, 64), dtype=dtype)
    k = torch.empty((1, 4, 128, 64), dtype=dtype)
    v = torch.empty((1, 4, 128, 64), dtype=dtype)
    fc = torch.ones((2,), dtype=torch.int32)
    pc = torch.ones((2,), dtype=torch.int32)

    # Record the MPP plan before retry so we verify _check_line_inputs accepts
    # plan.line_seeds (carrying m_i/l_i across sibling walks) rather than
    # rejecting with MppLinesUnavailable.
    seen_plans: list[mpp_matmul.MppPlan] = []
    orig_check = mpp_matmul._check_line_inputs

    def spy_check(plan: mpp_matmul.MppPlan) -> None:
        orig_check(plan)
        seen_plans.append(plan)

    monkeypatch.setattr(mpp_matmul, "_check_line_inputs", spy_check)

    # MPP carries acc from the first walk into the second in registers (no
    # _mpp_seed staging buffer), emits an accumulator-to-accumulator slot copy,
    # and BF16 float32 register line m_i passes _round_conversions cleanly.
    mpp_msl = render_msl(
        _two_walk_sibling_attention,
        (q, k, v, fc, pc),
        helion.Config(block_sizes=[32, 64], num_warps=2, metal_matmul="mpp"),
    )
    assert "_mpp_seed" not in mpp_msl
    assert re.search(
        r"for \(ushort _e = 0; _e < (\w+)\.get_capacity\(\); _e\+\+\) \1\[_e\] = (?!\1)\w+\[_e\];",
        mpp_msl,
    )
    # Row lines m_i/l_i are carried across the sibling walks in registers too.
    assert re.search(r"(_line_\d+)\[_ri\] = (?!\1)_line_\d+\[_ri\];", mpp_msl)
    assert seen_plans and seen_plans[0].line_seeds and seen_plans[0].carried

    # Fragment lowering keeps both sibling walks in registers (zero threadgroup
    # buffers in the kernel body) despite both loops sharing block_n's tile
    # index variable name.
    frag_msl = render_msl(
        _two_walk_sibling_attention,
        (q, k, v, fc, pc),
        helion.Config(
            block_sizes=[64, 32],
            num_warps=1,
            metal_matmul="fragment",
            metal_fragment_row_split=4,
            metal_fragment_hoist=True,
        ),
    )
    frag_body = frag_msl.split("kernel void", 1)[1]
    assert "_line_0" in frag_body
    assert "_mpp_seed" not in frag_body
    assert "threadgroup " not in frag_body


def test_mpp_carry_diverged_op_dims_retries_with_seed_tile() -> None:
    # Two sibling K loops whose left operand is computed (x * 2.0) under a
    # single-SIMD-group MPP config take register runs (plan.dest_ops[gid] is
    # None), so MppCarryUnavailable retries cleanly with _mpp_seed staging
    # instead of failing compilation.
    @helion.kernel(backend="metal", static_shapes=True)
    def register_sibling_acc(
        a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
    ) -> torch.Tensor:
        M, K = a.size()
        N = b.size(1)
        block_k = hl.register_block_size(16)
        out = torch.empty((M, N), dtype=torch.float32, device=a.device)
        for tile_m, tile_n in hl.tile([M, N]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(K, block_size=block_k):
                acc = torch.addmm(acc, a[tile_m, tile_k] * 2.0, b[tile_k, tile_n])
            for tile_k in hl.tile(K, block_size=block_k):
                acc = torch.addmm(acc, c[tile_m, tile_k] * 2.0, d[tile_k, tile_n])
            out[tile_m, tile_n] = acc
        return out

    a = torch.empty((16, 64), dtype=torch.float32)
    b = torch.empty((64, 32), dtype=torch.float32)
    msl = render_msl(
        register_sibling_acc,
        (a, b, a.clone(), b.clone()),
        helion.Config(block_sizes=[16, 32, 16], num_warps=1, metal_matmul="mpp"),
    )
    assert "_mpp_seed" in msl
