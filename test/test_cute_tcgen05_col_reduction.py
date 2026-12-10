"""CPU tests for tcgen05 column-reduction (axis=0) epilogue sinks and riders."""

from __future__ import annotations

import random

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_constants import TCGEN05_COL_REDUCTION_EXCHANGE_BYTES
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _head_merge_colsum(
    p: torch.Tensor, v: torch.Tensor, out3: torch.Tensor, c1: torch.Tensor
) -> torch.Tensor:
    h, m, k = p.size()
    d = v.size(2)
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, 128, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, p[tile_h.begin, tile_m, tile_k], v[tile_h.begin, tile_k, tile_d]
            )
        y = acc.to(p.dtype)
        out3[tile_h.begin, tile_m, tile_d] = y
        c1[tile_h.begin, tile_m.id, tile_d] = torch.sum(y.to(torch.float32), 0)
    return out3


@helion.kernel(backend="cute", static_shapes=True)
def _dense_col_stats(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    col_sum: torch.Tensor,
    col_sq: torch.Tensor,
    col_max: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        y = acc.to(a.dtype)
        out[tile_m, tile_n] = y
        yf = y.to(torch.float32)
        col_sum[tile_m.id, tile_n] = torch.sum(yf, 0)
        col_sq[tile_m.id, tile_n] = torch.sum(yf * yf, 0)
        col_max[tile_m.id, tile_n] = torch.amax(yf, 0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _standalone_col_sum(
    a: torch.Tensor, b: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n], block_size=[128, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        part[tile_m.id, tile_n] = torch.sum(acc, 0)
    return part


@helion.kernel(backend="cute", static_shapes=True)
def _pinned_n_col_sum(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 64]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        y = acc.to(a.dtype)
        out[tile_m, tile_n] = y
        part[tile_m.id, tile_n] = torch.sum(y.to(torch.float32), 0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _rider_and_walker_col_sinks(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    c_ride: torch.Tensor,
    c_walk: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        y = acc.to(a.dtype)
        out[tile_m, tile_n] = y
        c_ride[tile_m.id, tile_n] = torch.sum(y.to(torch.float32), 0)
        c_walk[tile_m.id, tile_n] = torch.amax(acc, 0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _negative_leading_col_sum(
    p: torch.Tensor, v: torch.Tensor, out3: torch.Tensor, c1: torch.Tensor
) -> torch.Tensor:
    h, m, k = p.size()
    d = v.size(2)
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, 128, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, p[tile_h.begin, tile_m, tile_k], v[tile_h.begin, tile_k, tile_d]
            )
        y = acc.to(p.dtype)
        out3[tile_h.begin, tile_m, tile_d] = y
        c1[-1, tile_m.id, tile_d] = torch.sum(y.to(torch.float32), 0)
    return out3


@helion.kernel(backend="cute", static_shapes=True)
def _col_sum_with_atomic(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    part: torch.Tensor,
    counter: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n], block_size=[128, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        y = acc.to(a.dtype)
        out[tile_m, tile_n] = y
        part[tile_m.id, tile_n] = torch.sum(y.to(torch.float32), 0)
        hl.atomic_add(counter, [0], 1)
    return out


def test_head_merge_colsum_tcgen05_codegen_and_seeds() -> None:
    with gb300_target(), forbid_cuda_work():
        h, m, k, d = 384, 512, 512, 64
        p = torch.empty((h, m, k), dtype=torch.bfloat16)
        v = torch.empty((h, k, d), dtype=torch.bfloat16)
        out3 = torch.empty((h, m, d), dtype=torch.bfloat16)
        c1 = torch.empty((h, m // 128, d), dtype=torch.float32)
        bound = _head_merge_colsum._bind_isolated((p, v, out3, c1))
        state = bound.config_spec.tcgen05
        assert state.search_enabled
        assert state.has_col_reduction_sink

        # Every compiler seed is single-CTA (cluster_m=1) and strictly valid.
        seeds = bound.config_spec.compiler_seed_configs
        assert len(seeds) >= 2
        for seed in seeds:
            assert seed.config.get("tcgen05_cluster_m", 1) == 1
            cfg = dict(seed.config)
            bound.config_spec.normalize(cfg, _fix_invalid=False)
        # Deep-AB 1-CTA persistent seeds cover both bk=64 (ab=8) and bk=128 (ab=4).
        ab_by_bk = {
            s.config["block_sizes"][-1]: s.config.get("tcgen05_ab_stages")
            for s in seeds
            if s.config.get("pid_type") == "persistent_interleaved"
        }
        assert ab_by_bk.get(64, 0) >= 6
        assert ab_by_bk.get(128, 0) >= 3

        # Render the deep-AB seed and confirm reduce-scatter warp reduction +
        # 1024-byte SMEM exchange buffer + coalesced c1 store.
        code = bound.to_code(seeds[1])
        assert "tcgen05_col_exchange" in code
        assert "cute.arch.shuffle_sync_bfly(" in code
        assert "c1.iterator" in code
        assert f"cutlass.Float32, {TCGEN05_COL_REDUCTION_EXCHANGE_BYTES // 4}" in code

        # Strict normalization rejects cluster_m=2 for column-reduction sinks.
        bad = dict(seeds[1].config)
        bad["tcgen05_cluster_m"] = 2
        with pytest.raises(helion.exc.InvalidConfig, match="column-reduction"):
            bound.config_spec.normalize(bad, _fix_invalid=False)

        # SMEM model charges exactly TCGEN05_COL_REDUCTION_EXCHANGE_BYTES for 1-CTA bm=128.
        with_col = smem.default_layout_smem_bytes(
            state,
            bm=128,
            bn=64,
            bk=64,
            cluster_m=1,
            ab_stages=6,
            c_stages=2,
            stage_rows=False,
        )
        state.has_col_reduction_sink = False
        try:
            without_col = smem.default_layout_smem_bytes(
                state,
                bm=128,
                bn=64,
                bk=64,
                cluster_m=1,
                ab_stages=6,
                c_stages=2,
                stage_rows=False,
            )
        finally:
            state.has_col_reduction_sink = True
        assert with_col is not None and without_col is not None
        assert with_col - without_col == TCGEN05_COL_REDUCTION_EXCHANGE_BYTES


def test_dense_col_stats_and_standalone_col_sum_codegen() -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((256, 128), dtype=torch.bfloat16)
        b = torch.empty((128, 128), dtype=torch.bfloat16)
        out = torch.empty((256, 128), dtype=torch.bfloat16)
        col_sum = torch.empty((2, 128), dtype=torch.float32)
        col_sq = torch.empty((2, 128), dtype=torch.float32)
        col_max = torch.empty((2, 128), dtype=torch.float32)
        bound = _dense_col_stats._bind_isolated((a, b, out, col_sum, col_sq, col_max))
        state = bound.config_spec.tcgen05
        assert state.search_enabled
        assert state.has_col_reduction_sink

        # Randomized search-space repairs clamp to cluster_m=1, bm=128 and are
        # strictly valid & idempotent.
        rng = random.Random(23)
        base = dict(bound.config_spec.default_config().config)
        for _ in range(40):
            cand = dict(base)
            cand["block_sizes"] = [
                rng.choice([64, 128, 256]),
                rng.choice([64, 128]),
                rng.choice([64, 128]),
            ]
            cand["tcgen05_cluster_m"] = rng.choice([1, 2])
            cand["tcgen05_cluster_n"] = rng.choice([1, 2])
            bound.config_spec.normalize(cand, _fix_invalid=True)
            assert cand.get("tcgen05_cluster_m", 1) == 1
            assert cand["block_sizes"][0] == 128
            snap = dict(cand)
            bound.config_spec.normalize(cand, _fix_invalid=False)
            assert cand == snap

        code = bound.to_code(bound.config_spec.compiler_seed_configs[0])
        assert "tcgen05_col_exchange" in code
        assert "col_sum.iterator" in code
        assert "col_sq.iterator" in code
        assert "col_max.iterator" in code
        assert "cute.arch.fmax(" in code

        # Standalone column reduction (no tile store) renders on tcgen05 too.
        bound_s = _standalone_col_sum._bind_isolated((a, b, col_sum))
        assert bound_s.config_spec.tcgen05.search_enabled
        assert bound_s.config_spec.tcgen05.has_col_reduction_sink
        code_s = bound_s.to_code(bound_s.config_spec.default_config())
        assert "tcgen05_col_exchange" in code_s
        assert "part.iterator" in code_s


def test_col_reduction_edge_guards() -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((256, 128), dtype=torch.bfloat16)
        b = torch.empty((128, 128), dtype=torch.bfloat16)
        out = torch.empty((256, 128), dtype=torch.bfloat16)
        part = torch.empty((2, 128), dtype=torch.float32)

        # 1. Pinned N axis: _normalize_col_reduction_sink indexes
        # config["block_sizes"][m_index] directly to repair bm=64 -> 128 in
        # place and passes strict normalization after.
        bound_pin = _pinned_n_col_sum._bind_isolated((a, b, out, part))
        cand_pin = dict(bound_pin.config_spec.default_config().config)
        cand_pin["block_sizes"] = [64, 64]
        bound_pin.config_spec.normalize(cand_pin, _fix_invalid=True)
        assert cand_pin["block_sizes"][0] == 128
        bound_pin.config_spec.normalize(cand_pin, _fix_invalid=False)

        # 2. Rider (sum of stored y) + standalone walker (amax of acc) share a
        # single 1024-byte tcgen05_col_exchange SMEM allocation.
        c_walk = torch.empty((2, 128), dtype=torch.float32)
        bound_rw = _rider_and_walker_col_sinks._bind_isolated((a, b, out, part, c_walk))
        code_rw = bound_rw.to_code(bound_rw.config_spec.default_config())
        assert code_rw.count("alloc_smem(cutlass.Float32, 256)") == 1
        assert "c_ride.iterator" in code_rw
        assert "c_walk.iterator" in code_rw

        # 3. Negative constant leading index is refused (not lowered as a sink).
        p = torch.empty((4, 256, 64), dtype=torch.bfloat16)
        v = torch.empty((4, 64, 64), dtype=torch.bfloat16)
        out3 = torch.empty((4, 256, 64), dtype=torch.bfloat16)
        c1 = torch.empty((4, 2, 64), dtype=torch.float32)
        bound_neg = _negative_leading_col_sum._bind_isolated((p, v, out3, c1))
        assert not bound_neg.config_spec.tcgen05.has_col_reduction_sink

        # 4. Column reduction alongside an atomic keeps the flat default and
        # emits no persistent_interleaved seeds.
        counter = torch.zeros((1,), dtype=torch.int32)
        bound_at = _col_sum_with_atomic._bind_isolated((a, b, out, part, counter))
        assert bound_at.config_spec.tcgen05.has_col_reduction_sink
        assert bound_at.config_spec.tcgen05.kernel_has_atomics
        assert bound_at.config_spec.default_config().config.get("pid_type") == "flat"
        assert all(
            s.config.get("pid_type") != "persistent_interleaved"
            for s in bound_at.config_spec.compiler_seed_configs
        )
