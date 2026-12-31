"""CPU-only codegen tests for singleton tile dims in fragment lines and guarded vector reads."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion import exc
from helion._compiler.metal import fragment_mma
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


@helion.kernel(backend="metal", static_shapes=True, fast_math=True)
def _batched_head_attention_lse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    row_shift: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, M, D = query.size()
    D = hl.specialize(D)
    N = key.size(2)
    out = torch.empty_like(query)
    lse = torch.empty((B, H, M), dtype=torch.float32, device=query.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M], block_size=[1, 1, None]):
        h = tile_h.begin
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        q = query[tile_b, h, tile_m, :]
        acc = hl.zeros([tile_b, tile_m, D], dtype=torch.float32)
        for tile_n in hl.tile(N):
            shift = row_shift[tile_n.begin // 32]
            key_rows = tile_n.index + shift
            k = hl.load(key, [tile_b, h, key_rows, slice(None)])
            v = hl.load(value, [tile_b, h, key_rows, slice(None)])
            score = torch.bmm(q, k.transpose(1, 2), out_dtype=torch.float32) * 0.125
            m_ij = torch.maximum(m_i, torch.amax(score, -1))
            p = torch.exp2(score - m_ij[:, :, None])
            alpha = torch.exp2(m_i - m_ij)
            m_i = m_ij
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v)
        out[tile_b, h, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
        lse[tile_b, tile_h, tile_m] = (m_i + torch.log2(l_i))[:, None, :]
    return out, lse


@helion.kernel(backend="metal", static_shapes=True, fast_math=True)
def _non_singleton_extra_tile_store(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, M, D = query.size()
    D = hl.specialize(D)
    N = key.size(2)
    out = torch.empty_like(query)
    lse = torch.empty((B, H, M), dtype=torch.float32, device=query.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M], block_size=[1, 2, None]):
        h = tile_h.begin
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        q = query[tile_b, h, tile_m, :]
        acc = hl.zeros([tile_b, tile_m, D], dtype=torch.float32)
        for tile_n in hl.tile(N):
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
        out[tile_b, h, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
        lse[tile_b, tile_h, tile_m] = (m_i + torch.log2(l_i))[:, None, :]
    return out, lse


def test_singleton_tile_store_keeps_register_lines_and_rejects_non_singleton() -> None:
    q = torch.empty((1, 4, 128, 64), dtype=torch.bfloat16)
    k = torch.empty((1, 4, 128, 64), dtype=torch.bfloat16)
    v = torch.empty((1, 4, 128, 64), dtype=torch.bfloat16)
    shift = torch.zeros((4,), dtype=torch.int32)
    cfg = helion.Config(
        block_sizes=[64, 32],
        num_warps=1,
        metal_matmul="fragment",
        metal_fragment_row_split=4,
        metal_fragment_hoist=True,
    )

    # Fixed size-1 tile_h in lse[tile_b, tile_h, tile_m] stays in register lines.
    frag_msl = render_msl(_batched_head_attention_lse, (q, k, v, shift), cfg)
    assert "_line_0" in frag_msl
    assert "simdgroup_multiply_accumulate" in frag_msl or "_nax_op" in frag_msl

    # A non-singleton tile_h (block_size=2) is NOT a 1-element-per-row line store.
    with pytest.raises(exc.BackendUnsupported, match="Scalar layout"):
        render_msl(_non_singleton_extra_tile_store, (q, k, v), cfg)


@pytest.mark.m5
def test_guarded_vector_reads_zero_else_when_unit_stride_dim_unmasked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise the 16x16 NAX vector-read path on CPU so the test runs without
    # an M5 GPU while inspecting the generated guarded vector loads.
    monkeypatch.setattr(fragment_mma, "nax_available", lambda: True)
    q = torch.empty((1, 4, 128, 64), dtype=torch.float16)
    k = torch.empty((1, 4, 128, 64), dtype=torch.float16)
    v = torch.empty((1, 4, 128, 64), dtype=torch.float16)
    shift = torch.zeros((4,), dtype=torch.int32)
    msl = render_msl(
        _batched_head_attention_lse,
        (q, k, v, shift),
        helion.Config(
            block_sizes=[64, 32],
            num_warps=1,
            metal_matmul="fragment",
            metal_fragment_row_split=4,
            metal_fragment_hoist=True,
        ),
    )
    kernel_body = msl.split("kernel void", 1)[1]
    # Because head_dim (the unit-stride dim) is unmasked, a false row/outer
    # guard masks all four elements to 0 directly with no scalar _helion_masked
    # global loads in the else branch.
    assert "_helion_packed4<" in kernel_body
    assert "_helion_masked(" not in kernel_body
    assert re.search(r"_frag_b\[\d+\] = 0;", kernel_body)
