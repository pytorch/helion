"""CPU tests for tcgen05 column/tile-reduction sinks and slice-broadcast aux."""

from __future__ import annotations

import random

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.pipeline_smem import pipeline_smem_bytes
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_constants import TCGEN05_COL_REDUCTION_EXCHANGE_BYTES
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_COL_REDUCTION_TWO_CTA_SYNC_BYTES,
)
from helion._compiler.cute.tcgen05_constants import tcgen05_col_reduction_exchange_bytes
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import masked_gemm_columns
from helion._testing.cute_row_reduction import bounded_tile_amax
from helion._testing.cute_row_reduction import bounded_tile_sum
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
    c_walk2: torch.Tensor,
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
        c_walk2[tile_m.id, tile_n] = torch.sum(acc * acc, 0)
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

        # Randomized search-space repairs enforce 128 rows/CTA (cm=1->bm=128,
        # cm=2->bm=256) with cluster_n=1 and are strictly valid & idempotent.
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
            cm = cand.get("tcgen05_cluster_m", 1)
            assert cm in (1, 2)
            assert cand.get("tcgen05_cluster_n", 1) == 1
            assert cand["block_sizes"][0] == (256 if cm == 2 else 128)
            snap = dict(cand)
            bound.config_spec.normalize(cand, _fix_invalid=False)
            assert cand == snap

        code = bound.to_code(bound.config_spec.compiler_seed_configs[0])
        assert "tcgen05_col_exchange" in code
        assert "col_sum.iterator" in code
        assert "_cute_col_sum_unpack_bf16x2(" in code
        assert "cute.arch.add_packed_f32x2(" in code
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
        assert "_cute_col_sum_unpack" not in code_s


@helion.kernel(backend="cute", static_shapes=True)
def _exp_col_sum(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    for tm, tn in hl.tile([m, b.size(1)], block_size=[128, None]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
        x = torch.exp(acc)
        out[tm, tn] = x.to(a.dtype)
        part[tm.id, tn] = x.to(a.dtype).float().sum(0)
    return out


def test_col_sum_keeps_transcendental_chain_unpacked() -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((256, 128), dtype=torch.float16)
        b = torch.empty((128, 128), dtype=torch.float16)
        part = torch.empty((2, 128), dtype=torch.float32)
        args = (a, b, torch.empty_like(a), part)
        bound = _exp_col_sum._bind_isolated(args)
        code = bound.to_code(bound.config_spec.default_config())
        assert "tcgen05_col_exchange" in code
        assert "_cute_col_sum_unpack" not in code


def test_column_exchange_fits_beside_one_store_ring() -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((4096, 1024), dtype=torch.bfloat16)
        b = torch.empty((1024, 4096), dtype=torch.bfloat16)
        out = torch.empty((4096, 4096), dtype=torch.float32)
        partials = [torch.empty((32, 4096), dtype=torch.float32) for _ in range(3)]
        spec = _dense_col_stats._bind_isolated((a, b, out, *partials)).config_spec
        for bk, depth in ((32, 12), (64, 6), (128, 3)):
            # Each AB ring is 192 KiB. Two stages of out (32 KiB) fit
            # without the three sums' 12 KiB exchange, but not beside it.
            config: dict[str, object] = {
                "block_sizes": [256, 256, bk],
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 2,
                "tcgen05_cta_group": "auto",
                "tcgen05_ab_stages": depth,
                "tcgen05_c_stages": 2,
            }
            with pytest.raises(exc.InvalidConfig, match="column exchange"):
                spec.normalize(dict(config), _fix_invalid=False)
            repaired = dict(config)
            spec.normalize(repaired, _fix_invalid=True)
            assert repaired["tcgen05_ab_stages"] == depth - 1
            assert repaired["tcgen05_c_stages"] == 2
            spec.normalize(repaired, _fix_invalid=False)

            # Dropping one C stage instead leaves all AB stages legal.
            config["tcgen05_c_stages"] = 1
            spec.normalize(config, _fix_invalid=False)
            assert config["tcgen05_ab_stages"] == depth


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

        # 2. Rider (1 col sink) + standalone walker (2 col sinks) share a
        # single tcgen05_col_exchange SMEM allocation sized for all 3 col sinks
        # (never undersized to the rider group's 1 sink).
        c_walk = torch.empty((2, 128), dtype=torch.float32)
        c_walk2 = torch.empty((2, 128), dtype=torch.float32)
        bound_rw = _rider_and_walker_col_sinks._bind_isolated(
            (a, b, out, part, c_walk, c_walk2)
        )
        default_rw = bound_rw.config_spec.default_config()
        bn_rw = default_rw.config["block_sizes"][1]
        expected_floats = tcgen05_col_reduction_exchange_bytes(bn_rw, 3) // 4
        code_rw = bound_rw.to_code(default_rw)
        assert code_rw.count(f"alloc_smem(cutlass.Float32, {expected_floats})") == 1
        assert "c_ride.iterator" in code_rw
        assert "c_walk.iterator" in code_rw
        assert "c_walk2.iterator" in code_rw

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


@helion.kernel(backend="cute", static_shapes=True)
def _tunable_m_col_stats(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = a.size()
    _, n = b.size()
    block_m = hl.register_block_size(m)
    y = torch.empty([m, n], dtype=a.dtype, device=a.device)
    c1 = torch.empty([helion.cdiv(m, block_m), n], dtype=torch.float32, device=a.device)
    c2 = torch.empty([helion.cdiv(m, block_m), n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        v = acc.to(a.dtype)
        y[tile_m, tile_n] = v
        vf = v.to(torch.float32)
        c1[tile_m.id, tile_n] = torch.sum(vf, 0)
        c2[tile_m.id, tile_n] = torch.sum(vf * vf, 0)
    return y, c1, c2


@helion.kernel(backend="cute", static_shapes=True)
def _bounded_m_col_sum(
    a: torch.Tensor, b: torch.Tensor, c1: torch.Tensor, limit: hl.constexpr
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    bm = hl.register_block_size(16, limit)
    d = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[bm, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        v = acc.to(a.dtype)
        d[tile_m, tile_n] = v
        c1[tile_m.id, tile_n] = torch.sum(v.to(torch.float32), 0)
    return d


@pytest.mark.parametrize("limit", [32, 64, 128])
def test_column_sum_keeps_reduction_outside_lane_loops(limit: int) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((1000, 256), dtype=torch.float16)
        b = torch.empty((256, 128), dtype=a.dtype)
        c1 = torch.empty((helion.cdiv(1000, 16), 128), dtype=torch.float32)
        bound = _bounded_m_col_sum._bind_isolated((a, b, c1, limit))
        cfg = bound.config_spec.default_config()
        assert 16 <= cfg.block_sizes[0] <= limit
        code = bound.to_code(cfg)
        if limit < 128:
            assert "dot_product_0" in code
        else:
            assert "cute.gemm(" in code


@helion.kernel(backend="cute", static_shapes=True)
def _batched_matrix_sums(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, m, k = a.size()
    n = b.size(2)
    bm = hl.register_block_size(m)
    bn = hl.register_block_size(n)
    cols = torch.empty(
        [batch, helion.cdiv(m, bm), n], device=a.device, dtype=torch.float32
    )
    rows = torch.empty(
        [batch, m, helion.cdiv(n, bn)], device=a.device, dtype=torch.float32
    )
    for z, i, j in hl.tile([batch, m, n], block_size=[1, bm, bn]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, a[z.begin, i, t], b[z.begin, t, j])
        y = acc.to(a.dtype)
        out[z.begin, i, j] = y
        cols[z.begin, i.id, j] = y.float().sum(0)
        rows[z.begin, i, j.id] = y.float().sum(1)
    return cols, rows


def test_batched_matrix_sums_share_the_thread_budget() -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, 960, 80), dtype=torch.bfloat16)
        b = torch.empty((8, 512, 80), dtype=a.dtype).mT
        out = torch.empty((8, 960, 512), dtype=a.dtype)
        bound = _batched_matrix_sums._bind_isolated((a, b, out))
        code = bound.to_code(bound.config_spec.default_config())
        assert "cols.iterator" in code
        assert "rows.iterator" in code


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_slice_broadcast_gelu(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        yv = acc * sa[tile_m, :] * sb[:, tile_n] + bias[tile_n].to(torch.float32)
        out[tile_m, tile_n] = torch.nn.functional.gelu(yv).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_slice_broadcast_fp8_out(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.float8_e4m3fn, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = (acc * sa[tile_m, :] * sb[:, tile_n]).to(
            torch.float8_e4m3fn
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bf16_subscript_broadcast_aux(
    a: torch.Tensor, b: torch.Tensor, v: torch.Tensor, lw: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc * v[tile_m][:, None] + lw[tile_n][None, :]).to(
            torch.bfloat16
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _batched_column_sum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # helion.inductor's kernel for torch.bmm(a, b).sum(1).
    batch, m, k = a.size()
    n = b.size(2)
    block_i = hl.register_block_size(m)
    block_j = hl.register_block_size(n)
    cols = torch.empty(
        [batch, helion.cdiv(m, block_i), n], dtype=torch.float32, device=a.device
    )
    for z, i, j in hl.tile([batch, m, n], block_size=[1, block_i, block_j]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for t in hl.tile(k):
            acc = torch.addmm(acc, a[z.begin, i, t], b[z.begin, t, j])
        cols[z.begin, i.id, j] = torch.sum(acc, 0)
    return cols


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (1024, 1024, 200),
        (1000, 1024, 192),
        (1000, 96, 1000),
        (1000, 48, 200),
        (1000, 512, 40),
    ],
)
def test_partial_tiles_of_a_batched_column_sum_run_flat(m: int, n: int, k: int) -> None:
    # A K tail, or one in both M and K. No persistent CTA takes these tiles
    # in a batch. The 128x16x16 default accumulated on scalar threads, and
    # the search had no seed.
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, m, k), dtype=torch.bfloat16)
        b = torch.empty((8, k, n), dtype=torch.bfloat16)
        bound = _batched_column_sum._bind_isolated((a, b))
        config = bound.config_spec.default_config()
        assert config.config["pid_type"] == "flat"
        assert "tcgen05" in bound.to_code(config)
        assert bound.config_spec.compiler_seed_configs


def test_two_cta_col_reduction_and_pinned_m_seeds_codegen() -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((4096, 1024), dtype=torch.bfloat16)
        b = torch.empty((1024, 4096), dtype=torch.bfloat16)
        bound = _tunable_m_col_stats._bind_isolated((a, b))
        state = bound.config_spec.tcgen05
        assert state.search_enabled
        assert state.has_col_reduction_sink

        # Large tunable-M column reduction prefers 2-CTA 256x256 seeds first,
        # emits DSMEM cluster sync helpers, and passes strict normalization.
        seeds = bound.config_spec.compiler_seed_configs
        cm2_seeds = [s for s in seeds if s.config.get("tcgen05_cluster_m") == 2]
        cm1_seeds = [s for s in seeds if s.config.get("tcgen05_cluster_m", 1) == 1]
        assert cm2_seeds and cm1_seeds
        assert seeds[0].config.get("tcgen05_cluster_m") == 2
        assert seeds[0].config["block_sizes"][:2] == [256, 256]
        for seed in seeds:
            bound.config_spec.normalize(dict(seed.config), _fix_invalid=False)
        code_2cta = bound.to_code(cm2_seeds[0])
        assert "_cute_cluster_load_remote_f32" in code_2cta
        assert "_cute_fence_release_shared_cluster" in code_2cta
        assert "_cute_mbar_arrive_relaxed_cluster" in code_2cta
        assert "_cute_mbar_wait_shared_cluster" in code_2cta
        assert "tcgen05_col_ready_mbar" in code_2cta
        assert "tcgen05_col_done_mbar" in code_2cta
        assert "tcgen05_col_phase" in code_2cta
        # Per-tile batched exchange allocates 4 * bn * col_sink_count FP32 slots
        # and emits a single 2-CTA handshake per tile (1 wait on CTA 0 + 1 wait
        # on CTA 1, plus the import line).
        assert (
            code_2cta.count(
                f"alloc_smem(cutlass.Float32, {tcgen05_col_reduction_exchange_bytes(256, 2) // 4})"
            )
            == 1
        )
        assert code_2cta.count("_cute_mbar_wait_shared_cluster") == 3

        # Strict normalization rejects cm=2 with bm=128 and admits 2x2 clusters
        # (cluster_n=2) using pair-local parity (block_idx_in_cluster & 1 / ^ 1).
        bad_bm = dict(cm2_seeds[0].config)
        bad_bm["block_sizes"] = [128, 256, 64]
        with pytest.raises(helion.exc.InvalidConfig, match="bm=256"):
            bound.config_spec.normalize(bad_bm, _fix_invalid=False)
        cn2_seed = next(s for s in cm2_seeds if s.config.get("tcgen05_cluster_n") == 2)
        bound.config_spec.normalize(dict(cn2_seed.config), _fix_invalid=False)
        code_cn2 = bound.to_code(cn2_seed)
        assert "& cutlass.Int32(1)" in code_cn2
        assert "^ cutlass.Int32(1)" in code_cn2

        # SMEM model charges exchange + 2-CTA sync bytes for cm=2, bm=256.
        with_col = smem.default_layout_smem_bytes(
            state,
            bm=256,
            bn=256,
            bk=64,
            cluster_m=2,
            ab_stages=6,
            c_stages=2,
            stage_rows=False,
        )
        state.has_col_reduction_sink = False
        try:
            without_col = smem.default_layout_smem_bytes(
                state,
                bm=256,
                bn=256,
                bk=64,
                cluster_m=2,
                ab_stages=6,
                c_stages=2,
                stage_rows=False,
            )
        finally:
            state.has_col_reduction_sink = True
        assert with_col is not None and without_col is not None
        assert (
            with_col - without_col
            == tcgen05_col_reduction_exchange_bytes(256, state.col_reduction_sink_count)
            + TCGEN05_COL_REDUCTION_TWO_CTA_SYNC_BYTES
        )


def test_slice_and_subscript_broadcast_aux_codegen() -> None:
    with gb300_target(), forbid_cuda_work():
        a8 = torch.empty((4096, 4096), dtype=torch.float8_e4m3fn)
        b8 = torch.empty((4096, 4096), dtype=torch.float8_e4m3fn).t()
        sa = torch.empty((4096, 1), dtype=torch.float32)
        sb = torch.empty((1, 4096), dtype=torch.float32)
        bias = torch.empty((4096,), dtype=torch.bfloat16)
        bound_fp8 = _fp8_slice_broadcast_gelu._bind_isolated((a8, b8, sa, sb, bias))
        assert bound_fp8.config_spec.compiler_seed_configs
        code_fp8 = bound_fp8.to_code(bound_fp8.config_spec.compiler_seed_configs[0])
        assert "tcgen05_tma_store" in code_fp8
        assert (
            "cute.make_tensor(sa.iterator, cute.make_layout((4096, 4096), stride=(1, 0)))"
            in code_fp8
        )
        assert (
            "cute.make_tensor(sb.iterator, cute.make_layout((4096, 4096), stride=(0, 1)))"
            in code_fp8
        )

        a16 = torch.empty((512, 256), dtype=torch.bfloat16)
        b16 = torch.empty((256, 512), dtype=torch.bfloat16)
        v = torch.empty((512,), dtype=torch.float32)
        lw = torch.empty((512,), dtype=torch.float32)
        bound_bf16 = _bf16_subscript_broadcast_aux._bind_isolated((a16, b16, v, lw))
        code_bf16 = bound_bf16.to_code(bound_bf16.config_spec.default_config())
        assert "tcgen05_tma_store" in code_bf16
        assert (
            "cute.make_tensor(v.iterator, cute.make_layout((512, 512), stride=(1, 0)))"
            in code_bf16
        )
        assert (
            "cute.make_tensor(lw.iterator, cute.make_layout((512, 512), stride=(0, 1)))"
            in code_bf16
        )

        # FP8-in -> FP8-out with (M, 1) and (1, N) FP32 scales renders a
        # Float8E4M3FN tcgen05 TMA store.
        bound_fp8_out = _fp8_slice_broadcast_fp8_out._bind_isolated((a8, b8, sa, sb))
        assert bound_fp8_out.config_spec.compiler_seed_configs
        code_fp8_out = bound_fp8_out.to_code(
            bound_fp8_out.config_spec.compiler_seed_configs[0]
        )
        assert "cutlass.Float8E4M3FN" in code_fp8_out
        assert "tcgen05_tma_store" in code_fp8_out


@helion.kernel(backend="cute", static_shapes=True)
def _ln_bwd_multi_dag(
    dy: torch.Tensor,
    w: torch.Tensor,
    lw: torch.Tensor,
    xhat: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
) -> torch.Tensor:
    m, k = dy.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=dy.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[128, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, dy[tile_m, tile_k], w[tile_k, tile_n])
        g = acc.to(dy.dtype).to(torch.float32)
        a = g * lw[tile_n][None, :]
        xh = xhat[tile_m, tile_n]
        out[tile_m, tile_n] = a * n
        r1[tile_m, tile_n.id] = torch.sum(a, 1)
        r2[tile_m, tile_n.id] = torch.sum(a * xh, 1)
        c1[tile_m.id, tile_n] = torch.sum(g * xh, 0)
        c2[tile_m.id, tile_n] = torch.sum(g, 0)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bmm_rank3_row_sink(
    do: torch.Tensor,
    vt: torch.Tensor,
    keep: torch.Tensor,
    p: torch.Tensor,
    prs: torch.Tensor,
) -> torch.Tensor:
    bs, m, kk = do.size()
    n = vt.size(2)
    out = torch.empty([bs, m, n], dtype=torch.float32, device=do.device)
    for tile_l, tile_m, tile_n in hl.tile([bs, m, n], block_size=[1, None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = torch.addmm(
                acc,
                do[tile_l.begin, tile_m, tile_k],
                vt[tile_l.begin, tile_k, tile_n],
            )
        kf = keep[tile_l.begin, tile_m, tile_n].to(do.dtype).to(torch.float32)
        dpk = (acc.to(do.dtype).to(torch.float32) * (kf * 1.1111111111111112)).to(
            do.dtype
        )
        t = dpk.to(torch.float32) * p[tile_l.begin, tile_m, tile_n].to(torch.float32)
        out[tile_l.begin, tile_m, tile_n] = t
        prs[tile_l.begin, tile_m, tile_n.id] = torch.sum(t, 1)
    return out


@pytest.mark.parametrize(("limit", "min_n"), [(32, 1), (64, 1), (64, 128), (128, 1)])
def test_bounded_tile_reduction_keeps_one_writer(limit: int, min_n: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((1000, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 128), dtype=x.dtype)
        for kernel, name in (
            (bounded_tile_sum, "psum"),
            (bounded_tile_amax, "pmax"),
        ):
            bound = kernel._bind_isolated((x, wt, limit, min_n))
            config = bound.config_spec.default_config()
            assert 16 <= config.block_sizes[0] <= limit
            code = bound.to_code(config)
            assert f"{name}.iterator" in code
            if limit < 128:
                assert "dot_product_0" in code
                guard = code.split(f"({name}.iterator", 1)[0].rstrip().splitlines()[-1]
                assert "thread_idx()[0] == 0" in guard
                assert "thread_idx()[1] == 0" in guard
                if min_n == 128:
                    assert config.block_sizes[1] == min_n
                    assert "lane_acc" in code
                else:
                    explicit = bound.to_code(helion.Config(block_sizes=[32, 32, 16]))
                    assert "lane_acc" in explicit
                    assert f"{name}.iterator" in explicit
                    # One column takes no thread axis, so only the row axis has
                    # threads to choose the writer from.
                    column = bound.to_code(helion.Config(block_sizes=[32, 1, 16]))
                    guard = (
                        column.split(f"({name}.iterator", 1)[0]
                        .rstrip()
                        .splitlines()[-1]
                    )
                    assert "thread_idx()[0] == 0" in guard
                    assert "thread_idx()[1]" not in guard
            else:
                assert "cute.gemm(" in code


@helion.kernel(backend="cute", static_shapes=True)
def _non_matmul_2d_sum(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    part = torch.empty(
        [helion.cdiv(m, 128), helion.cdiv(n, 64)], dtype=torch.float32, device=x.device
    )
    for tm, tn in hl.tile([m, n], block_size=[128, 64]):
        part[tm.id, tn.id] = x[tm, tn].sum((0, 1))
    return part


@helion.kernel(backend="cute", static_shapes=True)
def _non_matmul_2d_amax(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty(
        [helion.cdiv(m, 128), helion.cdiv(n, 64)], dtype=torch.float32, device=x.device
    )
    for tm, tn in hl.tile([m, n], block_size=[128, 64]):
        out[tm.id, tn.id] = torch.amax(x[tm, tn].to(torch.float32) * 2.0, [0, 1])
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _two_store_dag_rider_a_first(
    x: torch.Tensor,
    w: torch.Tensor,
    lw: torch.Tensor,
    rw: torch.Tensor,
    part: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(1)
    out1 = torch.empty([m, n], dtype=torch.float32, device=x.device)
    out2 = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n], block_size=[128, 128]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        a = acc * lw[tn][None, :]
        out1[tm, tn] = a
        out2[tm, tn] = acc * rw[tn][None, :]
        part[tm, tn.id] = torch.sum(torch.relu(a), 1)
    return out1, out2


@helion.kernel(backend="cute", static_shapes=True)
def _two_store_dag_rider_b_first(
    x: torch.Tensor,
    w: torch.Tensor,
    lw: torch.Tensor,
    rw: torch.Tensor,
    part: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(1)
    out1 = torch.empty([m, n], dtype=torch.float32, device=x.device)
    out2 = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n], block_size=[128, 128]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        a = acc * lw[tn][None, :]
        out2[tm, tn] = acc * rw[tn][None, :]
        out1[tm, tn] = a
        part[tm, tn.id] = torch.sum(torch.relu(a), 1)
    return out1, out2


@helion.kernel(backend="cute", static_shapes=True)
def _aux_only_store_before_acc_store_with_rider(
    x: torch.Tensor,
    w: torch.Tensor,
    residual: torch.Tensor,
    part: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(1)
    copy_out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n], block_size=[128, 128]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        r = residual[tm, tn].to(torch.float32)
        copy_out[tm, tn] = r
        a = acc + r
        out[tm, tn] = a
        part[tm, tn.id] = torch.sum(torch.relu(a), 1)
    return copy_out, out


def test_multi_sink_dag_riding_rank3_row_sink_and_2d_tile_sink_codegen() -> None:
    with gb300_target(), forbid_cuda_work():
        # 1. Multi-sink DAG riding (ln_bwd: 2 axis=1 + 2 axis=0 sinks sharing
        # lw and xhat auxiliaries alongside an FP32 TMA output store). Verify
        # lw and xhat are deduplicated across the store and riders (loaded once
        # each, and priced once in pipeline_smem_facts.rows).
        dy = torch.empty((1024, 256), dtype=torch.bfloat16)
        w = torch.empty((256, 512), dtype=torch.bfloat16)
        lw = torch.empty((512,), dtype=torch.float32)
        xh = torch.empty((1024, 512), dtype=torch.float32)
        r1 = torch.empty((1024, 4), dtype=torch.float32)
        r2 = torch.empty((1024, 4), dtype=torch.float32)
        c1 = torch.empty((8, 512), dtype=torch.float32)
        c2 = torch.empty((8, 512), dtype=torch.float32)
        bound_ln = _ln_bwd_multi_dag._bind_isolated((dy, w, lw, xh, r1, r2, c1, c2))
        assert bound_ln.config_spec.tcgen05.search_enabled
        assert bound_ln.config_spec.tcgen05.has_col_reduction_sink
        ln_facts = bound_ln.config_spec.tcgen05.pipeline_smem_facts
        assert ln_facts is not None
        assert len(ln_facts.rows) == 1
        assert len(ln_facts.exact_aux_itemsizes) == 1
        assert bound_ln.config_spec.compiler_seed_configs
        simt_ln_seed = next(
            s
            for s in bound_ln.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_aux_load_mode", "simt") == "simt"
        )
        code_ln = bound_ln.to_code(simt_ln_seed)
        assert "tcgen05_tma_store" in code_ln
        assert code_ln.count("lw.iterator") == 1
        assert code_ln.count("cute.local_tile(xhat,") == 1
        for name in ("r1", "r2", "c1", "c2"):
            assert f"{name}.iterator" in code_ln

        # Under pre_acc_wait, lw's single deduplicated rowvec SMEM stage is
        # allocated once (not duplicated across store + r1 + r2).
        pre_wait_cfg = dict(simt_ln_seed.config)
        pre_wait_cfg["tcgen05_aux_load_placement"] = "pre_acc_wait"
        code_ln_pre = bound_ln.to_code(helion.Config.from_dict(pre_wait_cfg))
        assert "tcgen05_aux_rowvec_smem_ptr_0" in code_ln_pre
        assert "tcgen05_aux_rowvec_smem_ptr_1" not in code_ln_pre
        assert code_ln_pre.count("cute.local_tile(lw,") == 1
        assert code_ln_pre.count("cute.local_tile(xhat,") == 1

        # 2. Rank-3 batched axis=1 row sink with slice-tiled rank-3 exact aux.
        do = torch.empty((8, 256, 64), dtype=torch.bfloat16)
        vt = torch.empty((8, 64, 256), dtype=torch.bfloat16)
        keep = torch.empty((8, 256, 256), dtype=torch.bool)
        p = torch.empty((8, 256, 256), dtype=torch.bfloat16)
        prs = torch.empty((8, 256, 2), dtype=torch.float32)
        bound_bmm = _bmm_rank3_row_sink._bind_isolated((do, vt, keep, p, prs))
        assert bound_bmm.config_spec.tcgen05.search_enabled
        code_bmm = bound_bmm.to_code(bound_bmm.config_spec.default_config())
        assert "tcgen05_tma_store" in code_bmm
        assert "prs.iterator" in code_bmm

        # 3. 2-D tile-max ([0, 1]) riding sink lowers on 2-CTA 256x256 with
        # DSMEM exchange (zero atomics).
        x = torch.empty((2048, 512), dtype=torch.bfloat16)
        wt = torch.empty((512, 2048), dtype=torch.bfloat16)
        bound_2d = bounded_tile_amax._bind_isolated((x, wt, 256, 1))
        assert bound_2d.config_spec.tcgen05.search_enabled
        assert bound_2d.config_spec.tcgen05.has_col_reduction_sink
        cm2_seed = next(
            s
            for s in bound_2d.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_cluster_m") == 2
        )
        code_2d = bound_2d.to_code(cm2_seed)
        assert "_cute_cluster_load_remote_f32" in code_2d
        assert "pmax.iterator" in code_2d

        # 4. Standalone (no tile store) single-CTA 2-D sum ([0, 1]) lowers via
        # the standalone walk and 1-CTA _tile_reduce_and_store.
        xr = torch.empty((150, 64), dtype=torch.bfloat16)
        wtr = torch.empty((64, 140), dtype=torch.bfloat16)
        bound_standalone = bounded_tile_sum._bind_isolated((xr, wtr, 150, 1))
        assert bound_standalone.config_spec.tcgen05.has_col_reduction_sink
        code_standalone = bound_standalone.to_code(
            helion.Config(
                block_sizes=[128, 128, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
            )
        )
        assert "psum.iterator" in code_standalone
        assert "_cute_cluster_load_remote_f32" not in code_standalone

        # 5. Non-matmul 2-D reductions are never deferred and keep raising
        # BackendUnsupported rather than falling through.
        x32 = torch.empty((256, 128), dtype=torch.float32)
        with pytest.raises(helion.exc.BackendUnsupported):
            _non_matmul_2d_sum._bind_isolated((x32,))
        with pytest.raises(helion.exc.BackendUnsupported):
            _non_matmul_2d_amax._bind_isolated((x32,))

        # 6. Multi-store deterministic rider assignment: regardless of which
        # output store appears first in the graph, the rider attaches to the
        # DAG-sharing store (out1) and modeled rowvec stages match generated
        # pre_acc_wait SMEM rowvec allocations (2 stages, not 3).
        x2 = torch.empty((512, 256), dtype=torch.bfloat16)
        w2 = torch.empty((256, 512), dtype=torch.bfloat16)
        lw2 = torch.empty((512,), dtype=torch.float32)
        rw2 = torch.empty((512,), dtype=torch.float32)
        part2 = torch.empty((512, 4), dtype=torch.float32)
        for kern in (_two_store_dag_rider_a_first, _two_store_dag_rider_b_first):
            bound2 = kern._bind_isolated((x2, w2, lw2, rw2, part2))
            rowvec_facts = bound2.config_spec.tcgen05.rowvec_aux_facts
            assert rowvec_facts is not None
            assert len(rowvec_facts.rows) == 2
            cfg2 = helion.Config(
                block_sizes=[64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=2,
                tcgen05_c_stages=2,
                tcgen05_acc_stages=2,
                tcgen05_aux_load_placement="pre_acc_wait",
                tcgen05_persistence_model="static_persistent",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_layout_strategy="default",
            )
            code2 = bound2.to_code(cfg2)
            assert code2.count("tcgen05_aux_rowvec_smem_ptr_") == 4
            assert "tcgen05_aux_rowvec_smem_ptr_2" not in code2

        # 7. Adopted aux-only store preceding the accumulator store: the rider
        # must skip copy_out (which omits TMEM loads) and attach to out (which
        # loads the accumulator via tiled_copy_t2r).
        res = torch.empty((512, 512), dtype=torch.bfloat16)
        bound_aux_first = _aux_only_store_before_acc_store_with_rider._bind_isolated(
            (x2, w2, res, part2)
        )
        cfg_aux = helion.Config(
            block_sizes=[64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
        )
        code_aux_first = bound_aux_first.to_code(cfg_aux)
        t2r_pos = code_aux_first.find("cute.copy(tcgen05_tiled_copy_t2r")
        red_pos = code_aux_first.find("tcgen05_red_pw")
        if red_pos == -1:
            red_pos = code_aux_first.find("tcgen05_red_acc")
        assert t2r_pos != -1 and red_pos != -1 and t2r_pos < red_pos

        # 8. FP8 + bf16 additive bias gains pipeline_smem_facts and a
        # 2-warp-group seed for transcendental epilogues (e.g. scaled_mm + bias
        # + GELU).
        a8 = torch.empty((4096, 4096), dtype=torch.float8_e4m3fn)
        b8 = torch.empty((4096, 4096), dtype=torch.float8_e4m3fn).t()
        sa = torch.empty((4096, 1), dtype=torch.float32)
        sb = torch.empty((1, 4096), dtype=torch.float32)
        bias = torch.empty((4096,), dtype=torch.bfloat16)
        bound_smm = _fp8_slice_broadcast_gelu._bind_isolated((a8, b8, sa, sb, bias))
        smm_facts = bound_smm.config_spec.tcgen05.pipeline_smem_facts
        assert smm_facts is not None
        assert smm_facts.input_dtype_bytes == 1
        assert len(smm_facts.rows) == 1
        assert smm_facts.rows[0].itemsize == 2
        wg2_seeds = [
            s
            for s in bound_smm.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_epi_warp_groups") == 2
        ]
        assert wg2_seeds
        bound_smm.config_spec.normalize(dict(wg2_seeds[0].config), _fix_invalid=False)
        assert "tcgen05_tma_store" in bound_smm.to_code(wg2_seeds[0])

        # 9. ln_bwd rider exact aux (xhat) stages via epi_tma + subtile_n=32,
        # and bmm_softmax_bwd stages both bool keep (as cutlass.Uint8) and bf16 p
        # via epi_tma with rank-3 cross-tile lookahead and 128-bit S2R copies.
        assert bound_ln.config_spec.tcgen05.exact_shape_aux_kernel_detected
        epi_ln_seeds = [
            s
            for s in bound_ln.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_aux_load_mode") == "epi_tma"
        ]
        assert epi_ln_seeds
        for s in epi_ln_seeds:
            bound_ln.config_spec.normalize(dict(s.config), _fix_invalid=False)
        code_ln_epi = bound_ln.to_code(epi_ln_seeds[0])
        assert "tcgen05_aux_tma_atom_0" in code_ln_epi
        assert "num_bits_per_copy=128" in code_ln_epi

        do_mw = torch.empty((64, 512, 64), dtype=torch.bfloat16)
        vt_mw = torch.empty((64, 64, 256), dtype=torch.bfloat16)
        keep_mw = torch.empty((64, 512, 256), dtype=torch.bool)
        p_mw = torch.empty((64, 512, 256), dtype=torch.bfloat16)
        prs_mw = torch.empty((64, 512, 2), dtype=torch.float32)
        bound_bmm_mw = _bmm_rank3_row_sink._bind_isolated(
            (do_mw, vt_mw, keep_mw, p_mw, prs_mw)
        )
        bmm_epi_seeds = [
            s
            for s in bound_bmm_mw.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_aux_load_mode") == "epi_tma"
        ]
        assert bmm_epi_seeds
        for s in bmm_epi_seeds:
            bound_bmm_mw.config_spec.normalize(dict(s.config), _fix_invalid=False)
        code_bmm_epi = bound_bmm_mw.to_code(bmm_epi_seeds[0])
        assert "tcgen05_aux_tma_atom_0" in code_bmm_epi
        assert "tcgen05_aux_tma_atom_1" in code_bmm_epi
        assert "cutlass.Uint8" in code_bmm_epi
        assert "tcgen05_aux_next_valid" in code_bmm_epi
        assert code_bmm_epi.count("num_bits_per_copy=128") >= 1
        # Batched explicit epi_subtile_n is gated to epi_tma (not simt aux).
        simt_sub_cfg = dict(bmm_epi_seeds[0].config) | {
            "tcgen05_aux_load_mode": "simt",
            "tcgen05_aux_stages": 2,
            "tcgen05_epi_subtile_n": 32,
        }
        with pytest.raises(helion.exc.InvalidConfig, match="rank-2 matmul"):
            bound_bmm_mw.config_spec.normalize(simt_sub_cfg, _fix_invalid=False)

        # 10. Paired-pipeline SMEM model charges the enlarged col_exchange +
        # 2-CTA sync barriers so a BF16->FP32 [256, 256, 64] ab=6 c=2 col-sink
        # config exceeds GB200's 232,448-byte limit and is refused.
        assert ln_facts.has_col_exchange
        assert ln_facts.col_reduction_sink_count == 2
        ln_bytes_ab6 = pipeline_smem_bytes(
            ln_facts,
            bm=256,
            bn=256,
            bk=64,
            ab_stages=6,
            c_stages=2,
            acc_stages=2,
            plain_layout=True,
        )
        assert ln_bytes_ab6 > 232_448
        # Reduction-only (no tile store) kernels populate col-exchange facts too.
        standalone_facts = bound_standalone.config_spec.tcgen05.pipeline_smem_facts
        assert standalone_facts is not None
        assert standalone_facts.has_col_exchange


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _per_cta_128_col_sink_kernel(
    a: torch.Tensor, b: torch.Tensor, c1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    bm = hl.register_block_size(m)
    for tile_m, tile_n in hl.tile([m, n], block_size=[bm, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(a.dtype)
        n_ctas = tile_m.block_size // 128
        c1[tile_m.begin // 128 + hl.arange(0, n_ctas), tile_n] = torch.sum(
            acc.reshape(n_ctas, 128, tile_n), 1
        )
    return out, c1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mixed_per_cta_and_ordinary_col_sink_kernel(
    a: torch.Tensor, b: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    bm = hl.register_block_size(m)
    for tile_m, tile_n in hl.tile([m, n], block_size=[bm, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(a.dtype)
        n_ctas = tile_m.block_size // 128
        c1[tile_m.begin // 128 + hl.arange(0, n_ctas), tile_n] = torch.sum(
            acc.reshape(n_ctas, 128, tile_n), 1
        )
        c2[tile_m.id, tile_n] = torch.sum(acc, 0)
    return out, c1, c2


def test_per_cta_128_col_sink_2cta_codegen_and_mixed_refusal() -> None:
    """A 128-row per-CTA column sink writes row ``2 * m_tile_id + (rank & 1)``
    on a 2-CTA BM=256 tile without DSMEM cross-CTA combine. It requires one
    warp group and refuses mixing per-CTA and ordinary column sinks."""
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((4096, 256), dtype=torch.bfloat16)
        b = torch.empty((256, 4096), dtype=torch.bfloat16)
        c1 = torch.empty((32, 4096), dtype=torch.float32)
        bk = _per_cta_128_col_sink_kernel._bind_isolated((a, b, c1))
        cfg_2cta = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_c_stages=2,
        )
        code = bk.to_code(cfg_2cta)
        assert "tcgen05_col_exchange" in code
        assert (
            "cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) & cutlass.Int32(1)"
            in code
        )

        two_groups = dict(cfg_2cta.config, tcgen05_epi_warp_groups=2)
        spec = bk.config_spec
        with pytest.raises(exc.InvalidConfig, match="one group of four warps"):
            spec.normalize(dict(two_groups), _fix_invalid=False)
        spec.normalize(two_groups, _fix_invalid=True)
        assert two_groups["tcgen05_epi_warp_groups"] == 1
        assert bk.to_code(helion.Config.from_dict(two_groups)) == code

        c2 = torch.empty((16, 4096), dtype=torch.float32)
        bk_mix = _mixed_per_cta_and_ordinary_col_sink_kernel._bind_isolated(
            (a, b, c1, c2)
        )
        with pytest.raises((exc.BackendUnsupported, exc.InvalidConfig)):
            bk_mix.to_code(cfg_2cta)


@pytest.mark.parametrize(
    ("zero_on_true", "fp32_sum", "fill", "op"),
    [
        (True, False, 0.0, "true"),
        (False, False, 0.0, "false"),
        (True, True, 0.0, None),
        (True, False, -0.0, None),
        (True, False, 1.0, None),
    ],
)
def test_zero_mask_requires_rounded_readers_and_positive_zero(
    zero_on_true: bool, fp32_sum: bool, fill: float, op: str | None
) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((256, 128), dtype=torch.bfloat16)
        b = torch.empty((128, 128), dtype=torch.bfloat16)
        mask = torch.empty_like(a, dtype=torch.bool)
        bound = masked_gemm_columns._bind_isolated(
            (a, b, mask, zero_on_true, fp32_sum, hl.constexpr(fill))
        )
        seed = next(
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_aux_load_mode") == "epi_tma"
        )
        code = bound.to_code(seed)
        if op is not None:
            assert f"_cute_mask_bool_zero_{op}_u4_b16(" in code
        else:
            assert "_cute_mask_bool_zero_" not in code
            assert "cute.where(" in code


@pytest.mark.parametrize("bm,width,c_stages", [(128, 80, 4), (256, 160, 2)])
def test_aligned_n_prices_both_column_sums(bm: int, width: int, c_stages: int) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty(8192, 1024, dtype=torch.bfloat16)
        b = torch.empty(13440, 1024, dtype=a.dtype).T
        bound = _tunable_m_col_stats._bind_isolated((a, b))
        spec = bound.config_spec
        state = spec.tcgen05
        surface = (
            facts._one_cta_aligned_n_surface
            if bm == 128
            else facts._dense_aligned_n_surface
        )
        config = {
            **surface(state),
            "tcgen05_tile_n": width,
            "block_sizes": [bm, bm, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_c_stages": c_stages,
            "tcgen05_ab_stages": 7,
        }
        spec.normalize(dict(config), _fix_invalid=False)
        code = bound.to_code(helion.Config.from_dict(config))
        # Each warp stores both sums over the physical tile's columns.
        # Ignoring this allocation let an eighth stage through.
        assert f"alloc_smem(cutlass.Float32, {4 * width * 2})" in code
        assert "num_stages=7" in code
        with pytest.raises(exc.InvalidConfig, match="SMEM budget"):
            spec.normalize(dict(config, tcgen05_ab_stages=8), _fix_invalid=False)


@helion.kernel(backend="cute", static_shapes=True, ignore_warnings=[exc.FastMathUnused])
def _aux_col_sum(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    bm = hl.register_block_size(128, m)
    bn = hl.register_block_size(n)
    sums = torch.empty([helion.cdiv(m, 128), n], device=a.device, dtype=torch.float32)
    for tm, tn in hl.tile([m, n], block_size=[bm, bn]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
        t = c[tm, tn].float()
        t = torch.exp(t * -0.25) + torch.erf(t)
        y = (acc * t).to(a.dtype)
        out[tm, tn] = y
        parts = tm.block_size // 128
        sums[tm.begin // 128 + hl.arange(0, parts), tn] = torch.sum(
            y.float().view(parts, 128, tn), 1
        )
    return sums


@pytest.mark.parametrize("n", [4608, 576])
def test_aligned_n_narrow_store_col_sum(n: int) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty(8192, 1024, dtype=torch.bfloat16)
        b = torch.empty(1024, n, dtype=a.dtype)
        c = torch.empty(a.size(0), n, dtype=a.dtype)
        bound = _aux_col_sum._bind_isolated((a, b, c, torch.empty_like(c)))
        spec = bound.config_spec
        # N=576 has no 128- or 256-wide two-CTA seed. In particular
        # the 192-wide search candidate must not become the default.
        default = spec.default_config().config
        assert default.get("tcgen05_tile_n") != 192
        staged = next(
            seed
            for seed in spec.compiler_seed_configs
            if seed.get("tcgen05_tile_n") == 192
            and seed.get("tcgen05_aux_load_mode") == "epi_tma"
            and seed.get("tcgen05_epi_subtile_n") is None
        )
        assert staged["tcgen05_ab_stages"] == 5
        # Narrowing the store and auxiliary rings makes room for a sixth
        # A/B stage while the auxiliary math runs before consumer_wait().
        config = dict(
            staged.config,
            tcgen05_ab_stages=6,
            tcgen05_aux_load_placement="pre_acc_wait",
        )
        with pytest.raises(exc.InvalidConfig, match="SMEM budget"):
            spec.normalize(dict(config), _fix_invalid=False)
        config["tcgen05_epi_subtile_n"] = 32
        spec.normalize(dict(config), _fix_invalid=False)
        code = bound.to_code(helion.Config.from_dict(config))
        assert "_BLOCK_SIZE_1 = 192" in code
        assert "make_tma_umma_pipeline(num_stages=6" in code
        assert "tcgen05_col_exchange" in code
        assert code.index("_cute_exp_exact_f32x2(") < code.index(
            "tcgen05_acc_pipeline.consumer_wait("
        )
