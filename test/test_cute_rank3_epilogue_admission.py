"""CPU tests for rank-3 broadcast-aux, slice-tiled layout-store, and fixed-block tcgen05 admission."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.aux_tensor import analyze_tcgen05_matmul_store_chains
from helion._compiler.cute.tcgen05_config import facts
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bind_bmm
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_bmm_into
from helion._testing.cute_row_reduction import mm_rowsum
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _rounded_bmm_partials(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    batch, m, k = a.size()
    n = b.size(2)
    block_y = hl.register_block_size(m)
    block_x = hl.register_block_size(n)
    rows = torch.empty(
        [batch, m, helion.cdiv(n, block_x)], dtype=torch.float32, device=a.device
    )
    for z, y, x in hl.tile([batch, m, n], block_size=[1, block_y, block_x]):
        acc = hl.zeros([y, x], dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[z.begin, y, r], b[z.begin, r, x])
        rounded = acc.to(a.dtype).float()
        out[z.begin, y, x] = rounded
        rows[z.begin, y, x.id] = torch.sum(rounded, -1)
    return rows


def test_batched_float_store_rounds_before_row_partials() -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, 128, 64), dtype=torch.bfloat16)
        b = torch.empty((8, 64, 256), dtype=torch.bfloat16)
        out = torch.empty((8, 128, 256))
        bound = _rounded_bmm_partials._bind_isolated((a, b, out))
        code = bound.to_code(bound.config_spec.default_config())
        assert code.index(" = _cute_bf16_roundtrip_f32x2(") < code.index(
            ".store(tcgen05_acc_vec)"
        )


@helion.kernel(backend="cute", static_shapes=True)
def _scores_mask_kernel(
    q: torch.Tensor, kt: torch.Tensor, mask: torch.Tensor, scale: float
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        s = acc.to(q.dtype).to(torch.float32) * scale
        s = (
            s.to(q.dtype).to(torch.float32)
            + mask[tile_m, tile_n].to(torch.float32)[None, :, :]
        )
        out[tile_l, tile_m, tile_n] = s.to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _baddbmm_alibi_kernel(
    q: torch.Tensor, kt: torch.Tensor, alibi: torch.Tensor, scale: float
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        bias = alibi[tile_l, 0, tile_n].to(torch.float32)[:, None, :]
        out[tile_l, tile_m, tile_n] = (acc * scale + bias).to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _baddbmm_scaled_alibi_kernel(
    q: torch.Tensor, kt: torch.Tensor, alibi: torch.Tensor
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        bias = 0.5 * alibi[tile_l, 0, tile_n].to(torch.float32)[:, None, :]
        out[tile_l, tile_m, tile_n] = (acc + bias).to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bmm_store_nchw_kernel(
    xi: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    out_t: torch.Tensor,
    relu: hl.constexpr,
) -> torch.Tensor:
    batch, hw, k = xi.size()
    n = w.size(0)
    for tile_l, tile_m, tile_n in hl.tile([batch, hw, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, xi[tile_l.begin, tile_m, tile_k], w[tile_n, tile_k].T
            )
        y = (acc.to(xi.dtype).to(torch.float32) + b[tile_n].to(torch.float32)).to(
            xi.dtype
        )
        if relu:
            y = torch.relu(y)
        out_t[tile_l.begin, tile_m, tile_n] = y
    return out_t


@helion.kernel(backend="cute", static_shapes=True)
def _qkv_head_split_kernel(
    x: torch.Tensor,
    w3: torch.Tensor,
    b3: torch.Tensor,
    out3: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    m, k = x.size()
    h, d, _ = w3.size()
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, x[tile_m, tile_k], w3[tile_h.begin, tile_d, tile_k].T
            )
        y = (
            acc.to(x.dtype).to(torch.float32)
            + b3[tile_h.begin, tile_d].to(torch.float32)
        ).to(x.dtype)
        out3[tile_h.begin, tile_m, tile_d] = (y.to(torch.float32) * scale).to(x.dtype)
    return out3


@helion.kernel(backend="cute", static_shapes=True)
def _pv_head_merge_kernel(
    p: torch.Tensor, v: torch.Tensor, out3: torch.Tensor
) -> torch.Tensor:
    h, m, k = p.size()
    d = v.size(2)
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, 128, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, p[tile_h.begin, tile_m, tile_k], v[tile_h.begin, tile_k, tile_d]
            )
        out3[tile_h.begin, tile_m, tile_d] = acc.to(p.dtype)
    return out3


@helion.kernel(backend="cute", static_shapes=True)
def _wrong_axis_mask_kernel(
    q: torch.Tensor, kt: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        out[tile_l, tile_m, tile_n] = (
            acc + mask[tile_l, tile_m].to(torch.float32)[:, :, None]
        ).to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _wrong_leading_bias_kernel(
    x: torch.Tensor, w3: torch.Tensor, b3: torch.Tensor, out3: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    h, d, _ = w3.size()
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, x[tile_m, tile_k], w3[tile_h.begin, tile_d, tile_k].T
            )
        out3[tile_h.begin, tile_m, tile_d] = (acc + b3[0, tile_d].to(torch.float32)).to(
            x.dtype
        )
    return out3


def test_rank3_broadcast_aux_subscripts_admitted_and_rendered() -> None:
    with gb300_target(), forbid_cuda_work():
        q = torch.empty((16, 1024, 128), dtype=torch.bfloat16)
        kt = torch.empty((16, 1024, 128), dtype=torch.bfloat16).transpose(1, 2)
        mask = torch.empty((1024, 1024), dtype=torch.bfloat16)
        bk_scores = _scores_mask_kernel._bind_isolated((q, kt, mask, 0.125))
        tc_scores = bk_scores.config_spec._cute_tcgen05_config
        assert tc_scores.search_enabled
        assert len(bk_scores.config_spec.compiler_seed_configs) > 0
        code_scores = bk_scores.to_code(bk_scores.config_spec.compiler_seed_configs[0])
        assert "tcgen05_tma_store_atom" in code_scores

        alibi = torch.empty((16, 1, 1024), dtype=torch.bfloat16)
        for kernel, args in (
            (_baddbmm_alibi_kernel, (q, kt, alibi, 0.125)),
            (_baddbmm_scaled_alibi_kernel, (q, kt, alibi)),
        ):
            bk = kernel._bind_isolated(args)
            tc = bk.config_spec._cute_tcgen05_config
            assert tc.search_enabled
            assert tc.pipeline_smem_facts is not None
            assert len(bk.config_spec.compiler_seed_configs) > 0
            code = bk.to_code(bk.config_spec.compiler_seed_configs[0])
            assert "tcgen05_tma_store_atom" in code
            assert "cute.crd2idx(" in code
            assert "stride=(0, 1)" in code


def _mma_store_chains_admitted(bound: object) -> bool:
    hf = bound.host_function  # type: ignore[attr-defined]
    mma_nodes = [
        n
        for info in hf.device_ir.graphs
        for n in info.graph.nodes
        if n.op == "call_function"
        and n.target in (torch.ops.aten.addmm.default, torch.ops.aten.baddbmm.default)
    ]
    assert len(mma_nodes) == 1
    with hf, bound.env:  # type: ignore[attr-defined]
        return (
            analyze_tcgen05_matmul_store_chains(hf.device_ir.graphs, mma_nodes[0])
            is not None
        )


def test_rank3_broadcast_aux_negatives_rejected() -> None:
    with gb300_target(), forbid_cuda_work():
        # [:, :, None] broadcasts over N (column vector), never rowvec/exact.
        q = torch.empty((8, 512, 64), dtype=torch.bfloat16)
        kt = torch.empty((8, 512, 64), dtype=torch.bfloat16).transpose(1, 2)
        mask_lm = torch.empty((8, 512), dtype=torch.bfloat16)
        bk_col = _wrong_axis_mask_kernel._bind_isolated((q, kt, mask_lm))
        assert not _mma_store_chains_admitted(bk_col)

        # Non-unit dim 1 on (L, 2, N) or non-contiguous trailing stride != 1.
        alibi_bad_dim = torch.empty((8, 2, 512), dtype=torch.bfloat16)
        bk_bad_dim = _baddbmm_alibi_kernel._bind_isolated((q, kt, alibi_bad_dim, 0.125))
        assert not _mma_store_chains_admitted(bk_bad_dim)

        alibi_strided = torch.empty((8, 1, 1024), dtype=torch.bfloat16)[:, :, ::2]
        bk_strided = _baddbmm_alibi_kernel._bind_isolated((q, kt, alibi_strided, 0.125))
        assert not _mma_store_chains_admitted(bk_strided)

        # Static leading index b3[0, tile_d] does not match store's tile_h.begin.
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        w3 = torch.empty((8, 64, 256), dtype=torch.bfloat16)
        b3 = torch.empty((8, 64), dtype=torch.bfloat16)
        out3 = torch.empty((8, 512, 64), dtype=torch.bfloat16)
        bk_bad_b3 = _wrong_leading_bias_kernel._bind_isolated((x, w3, b3, out3))
        assert not _mma_store_chains_admitted(bk_bad_b3)


def test_slice_tiled_nchw_and_head_split_admitted_with_tma_and_seeds() -> None:
    with gb300_target(), forbid_cuda_work():
        # NCHW column-major layout store with ragged M=3136 (49 * 64) and K=64.
        xi = torch.empty((8, 3136, 64), dtype=torch.bfloat16)
        w = torch.empty((256, 64), dtype=torch.bfloat16)
        b = torch.empty((256,), dtype=torch.bfloat16)
        out_nchw = torch.empty((8, 256, 3136), dtype=torch.bfloat16)
        bk_nchw = _bmm_store_nchw_kernel._bind_isolated(
            (xi, w, b, out_nchw.transpose(1, 2), True)
        )
        tc_nchw = bk_nchw.config_spec._cute_tcgen05_config
        assert tc_nchw.search_enabled
        assert tc_nchw.matmul_leading_work_multiplier == 8
        assert tc_nchw.pipeline_smem_facts is not None
        assert tc_nchw.output_edge_persistent_admitted
        assert len(bk_nchw.config_spec.compiler_seed_configs) > 0
        code_nchw = bk_nchw.to_code(bk_nchw.config_spec.compiler_seed_configs[0])
        assert "tcgen05_tma_store_atom" in code_nchw

        # QKV head split (row-major) and kT (column-major) with 3-D .T weight
        # and per-batch 2-D rowvec bias b3[tile_h.begin, tile_d].
        x = torch.empty((4096, 4096), dtype=torch.bfloat16)
        w3 = torch.empty((32, 128, 4096), dtype=torch.bfloat16)
        b3 = torch.empty((32, 128), dtype=torch.bfloat16)
        for transposed in (False, True):
            out = (
                torch.empty((32, 128, 4096), dtype=torch.bfloat16).transpose(1, 2)
                if transposed
                else torch.empty((32, 4096, 128), dtype=torch.bfloat16)
            )
            bk = _qkv_head_split_kernel._bind_isolated((x, w3, b3, out, 0.125))
            tc = bk.config_spec._cute_tcgen05_config
            assert tc.search_enabled
            assert tc.matmul_leading_work_multiplier == 32
            assert tc.pipeline_smem_facts is not None
            assert len(bk.config_spec.compiler_seed_configs) >= 20
            code = bk.to_code(bk.config_spec.compiler_seed_configs[0])
            assert "'rhs_tma_order': (1, 2, 0)" in code
            assert "tcgen05_tma_store_atom" in code
            assert "cute.crd2idx(" in code


def test_fixed_block_size_head_merge_seeds_and_deep_ab_envelope() -> None:
    with gb300_target(), forbid_cuda_work():
        h, m, k, d = 32, 4096, 4096, 128
        p = torch.empty((h, m, k), dtype=torch.bfloat16)
        v = torch.empty((h, k, d), dtype=torch.bfloat16)
        o = torch.empty((m, h * d), dtype=torch.bfloat16)
        bk = _pv_head_merge_kernel._bind_isolated(
            (p, v, o.view(m, h, d).permute(1, 0, 2))
        )
        tc = bk.config_spec._cute_tcgen05_config
        assert tc.search_enabled
        assert tc.matmul_fixed_block_sizes == (128, None, None)
        assert tc.ab_stages_three_search_constraints is not None
        seeds = bk.config_spec.compiler_seed_configs
        assert len(seeds) >= 4
        for seed in seeds:
            cfg = dict(seed.config)
            assert len(cfg["block_sizes"]) == 2
            bk.config_spec.normalize(cfg, _fix_invalid=False)
            assert facts._matmul_config_view(tc, cfg, writable=True) is None
            view = facts._matmul_config_view(tc, cfg)
            assert view is not None
            assert view[0][view[1]] == 128
        # Deep one-CTA ab=6 config normalizes strictly and renders TMA store.
        cm1_cfg = dict(bk.config_spec.default_config().config) | {
            "block_sizes": [128, 64],
            "tcgen05_cluster_m": 1,
            "tcgen05_ab_stages": 6,
            "pid_type": "persistent_blocked",
            "tcgen05_persistence_model": "static_persistent",
        }
        bk.config_spec.normalize(cm1_cfg, _fix_invalid=False)
        code = bk.to_code(helion.Config(**cm1_cfg))
        assert "tcgen05_tma_store_atom" in code


@helion.kernel(backend="cute", static_shapes=True)
def _pinned_m_mm_kernel(
    a: torch.Tensor, b: torch.Tensor, bm: hl.constexpr
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[bm, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(a.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _pinned_m_residual_mm_kernel(
    a: torch.Tensor, b: torch.Tensor, r: torch.Tensor, bm: hl.constexpr
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[bm, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(a.dtype)
    return out


def test_pinned_matmul_axes_handle_aligned_n_epi_tma_default_and_seeds() -> None:
    with gb300_target(), forbid_cuda_work():
        # Rank-2 matmuls with a pinned axis keep _matmul_block_fragments as None
        # (so aligned-N and grouped GEMM guards stay unchanged).
        a1 = torch.empty((256, 256), dtype=torch.bfloat16)
        b1 = torch.empty((256, 192), dtype=torch.bfloat16)
        bk1 = _pinned_m_mm_kernel._bind_isolated((a1, b1, 128))
        assert (
            facts._matmul_block_fragments(bk1.config_spec._cute_tcgen05_config) is None
        )

        # 2-D residual add with pinned M=256 builds default_config() cleanly.
        a2 = torch.empty((8192, 1024), dtype=torch.bfloat16)
        b2 = torch.empty((1024, 4096), dtype=torch.bfloat16)
        r2 = torch.empty((8192, 4096), dtype=torch.bfloat16)
        bk2 = _pinned_m_residual_mm_kernel._bind_isolated((a2, b2, r2, 256))
        default2 = bk2.config_spec.default_config()
        assert len(default2.config["block_sizes"]) == 2
        bk2.config_spec.normalize(dict(default2.config), _fix_invalid=False)

        # Pinned M=64 plain matmul never emits None block_sizes or trips assertions.
        a3 = torch.empty((1500, 384), dtype=torch.bfloat16)
        b3 = torch.empty((384, 384), dtype=torch.bfloat16)
        bk3 = _pinned_m_mm_kernel._bind_isolated((a3, b3, 64))
        for seed in bk3.config_spec.compiler_seed_configs:
            assert isinstance(seed.config.get("block_sizes"), list)
            assert len(seed.config["block_sizes"]) == 2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_residual_epi_tma_cpu(
    a: torch.Tensor, b: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    batch, m, k = a.size()
    n = b.size(2)
    out = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_l, tile_m, tile_k], b[tile_l, tile_k, tile_n]
            )
        y = acc.to(a.dtype).to(torch.float32)
        out[tile_l, tile_m, tile_n] = (
            y + r[tile_l, tile_m, tile_n].to(torch.float32)
        ).to(a.dtype)
    return out


def test_batched_rank3_and_broadcast_mask_epi_tma_render_and_price_smem() -> None:
    """Batched rank-3 residuals and batch-broadcast 2-D masks both enter
    ``epi_tma`` with accurate SMEM ring pricing and 3-D vs 2-D TMA views,
    while producer-warp ``c_input_warps=1`` stays off rank-3 rings."""
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, 1024, 256), dtype=torch.bfloat16)
        b = torch.empty((8, 256, 1024), dtype=torch.bfloat16)
        r3 = torch.empty((8, 1024, 1024), dtype=torch.bfloat16)
        mask2 = torch.empty((1024, 1024), dtype=torch.bfloat16)

        epi_cfg = {
            "block_sizes": [1, 256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_ab_stages": 5,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_aux_load_mode": "epi_tma",
            "tcgen05_aux_stages": 2,
        }

        bk3 = _batched_residual_epi_tma_cpu._bind_isolated((a, b, r3))
        cfg3 = dict(bk3.config_spec.default_config().config) | epi_cfg
        bk3.config_spec.normalize(cfg3, _fix_invalid=False)
        code3 = bk3.to_code(helion.Config(**cfg3))
        assert "'kind': 'tcgen05_aux_tma'" in code3
        assert "'c_leading_passthrough': True" in code3
        assert "_3d = cute.local_tile(" in code3
        with pytest.raises(helion.exc.InvalidConfig, match="shared memory|SMEM"):
            bk3.config_spec.normalize(
                dict(cfg3, tcgen05_ab_stages=6), _fix_invalid=False
            )

        # Producer-warp c_input_warps=1 + simt renders cleanly with no aux ring.
        c_in_cfg = dict(bk3.config_spec.default_config().config) | {
            "block_sizes": [1, 128, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_warp_spec_c_input_warps": 1,
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
            "tcgen05_ab_stages": 4,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_aux_load_mode": "simt",
            "tcgen05_aux_stages": 2,
        }
        bk3.config_spec.normalize(c_in_cfg, _fix_invalid=False)
        code_c_in = bk3.to_code(helion.Config(**c_in_cfg))
        assert "tcgen05_aux_pipeline" not in code_c_in

        bk2 = _scores_mask_kernel._bind_isolated((a, b, mask2, 0.125))
        cfg2 = dict(bk2.config_spec.default_config().config) | epi_cfg
        bk2.config_spec.normalize(cfg2, _fix_invalid=False)
        code2 = bk2.to_code(helion.Config(**cfg2))
        assert "'kind': 'tcgen05_aux_tma'" in code2
        assert "'c_leading_passthrough': True" not in code2
        assert "_3d = cute.local_tile(" not in code2
        with pytest.raises(helion.exc.InvalidConfig, match="shared memory|SMEM"):
            bk2.config_spec.normalize(
                dict(cfg2, tcgen05_ab_stages=6), _fix_invalid=False
            )

        # Batch-broadcast rank-2 mask still prices and renders its producer ring
        # under c_input_warps=1 + simt at deeper AB stages (ab=4).
        c_in_cfg2 = dict(bk2.config_spec.default_config().config) | {
            "block_sizes": [1, 128, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_warp_spec_c_input_warps": 1,
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
            "tcgen05_ab_stages": 4,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_aux_load_mode": "simt",
            "tcgen05_aux_stages": 2,
        }
        bk2.config_spec.normalize(c_in_cfg2, _fix_invalid=False)
        code_c_in2 = bk2.to_code(helion.Config(**c_in_cfg2))
        assert "tcgen05_aux_pipeline" in code_c_in2


@helion.kernel(backend="cute", static_shapes=True)
def _batched_partials(
    a: torch.Tensor,
    b: torch.Tensor,
    columns: hl.constexpr,
    out: torch.Tensor | None,
    scale: torch.Tensor | None,
    n_first: hl.constexpr = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    batch, m, k = a.size()
    n = b.size(2)
    if n_first:
        block_x = hl.register_block_size(n)
        block_y = hl.register_block_size(m)
    else:
        block_y = hl.register_block_size(m)
        block_x = hl.register_block_size(n)
    rows = torch.empty(
        [batch, m, helion.cdiv(n, block_x)], dtype=torch.float32, device=a.device
    )
    if columns:
        cols = torch.empty(
            [batch, helion.cdiv(m, block_y), n], dtype=torch.float32, device=a.device
        )
    for z, y, x in hl.tile([batch, m, n], block_size=[1, block_y, block_x]):
        acc = hl.zeros([y, x], dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[z.begin, y, r], b[z.begin, r, x])
        if scale is not None:
            acc = acc * scale[z.begin, y, x].float()
        if out is not None:
            out[z.begin, y, x] = acc.to(out.dtype)
        rows[z.begin, y, x.id] = torch.sum(acc, -1)
        if columns:
            cols[z.begin, y.id, x] = torch.sum(acc, -2)
    if columns:
        return rows, cols
    return rows


@pytest.mark.parametrize(
    ("m", "n", "k", "bn"), [(1024, 512, 128, 256), (128, 256, 64, 64)]
)
@pytest.mark.parametrize("n_first", [False, True])
def test_batched_row_partials_reuse_wide_seed(
    m: int, n: int, k: int, bn: int, n_first: bool
) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, m, k), dtype=torch.bfloat16)
        b = torch.empty((8, k, n), dtype=torch.bfloat16)
        bound = _batched_partials._bind_isolated((a, b, False, None, None, n_first))
        config = bound.config_spec.default_config()
        assert config.block_sizes[0 if n_first else 1] == bn
        assert "tcgen05_acc_pipeline" in bound.to_code(config)


@pytest.mark.parametrize(("k", "bk"), [(80, 16), (96, 32), (128, 64)])
def test_batched_column_partials_with_matrix_store_keep_one_cta(
    k: int, bk: int
) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((512, 128, k), dtype=torch.bfloat16)
        b = torch.empty((512, k, 128), dtype=torch.bfloat16)
        out = torch.empty((512, 128, 128), dtype=torch.bfloat16)
        bound = _batched_partials._bind_isolated((a, b, True, out, None))
        spec = bound.config_spec
        assert spec.tcgen05.has_col_reduction_sink
        config = spec.default_config()
        assert config.block_sizes == [128, 128, bk]
        assert config.config["tcgen05_cluster_m"] == 1
        assert "tcgen05_acc_pipeline" in bound.to_code(config)


@pytest.mark.parametrize("columns", [False, True])
def test_short_k_batched_partials_keep_epilogue_tma(columns: bool) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((128, 128, 32), dtype=torch.bfloat16)
        b = torch.empty((128, 32, 128), dtype=torch.bfloat16)
        scale = torch.empty((128, 128, 128), dtype=torch.bfloat16)
        out = torch.empty_like(scale, dtype=torch.float32)
        bound = _batched_partials._bind_isolated((a, b, columns, out, scale))
        config = bound.config_spec.default_config()
        assert config.config["tcgen05_aux_load_mode"] == "epi_tma"
        assert config.config["tcgen05_epi_subtile_n"] == 32
        assert "tcgen05_aux_pipeline" in bound.to_code(config)


@pytest.mark.parametrize("columns", [False, True])
def test_batched_partials_at_both_matrix_edges(columns: bool) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, 272, 128), dtype=torch.float16)
        b = torch.empty((8, 128, 240), dtype=torch.float16)
        bound = _batched_partials._bind_isolated((a, b, columns, None, None))
        config = bound.config_spec.default_config()
        assert bound.config_spec.tcgen05.has_col_reduction_sink is columns
        assert config.block_sizes[0] == 128
        assert config.config["tcgen05_cluster_m"] == 1
        assert "tcgen05_acc_pipeline" in bound.to_code(config)


@pytest.mark.parametrize(
    ("shape", "b_k_major"),
    [((2, 1008, 528, 128), True), ((8, 272, 240, 128), False)],
)
def test_batched_plain_store_at_both_matrix_edges(
    shape: tuple[int, int, int, int], b_k_major: bool
) -> None:
    with gb300_target(), forbid_cuda_work():
        bound = bind_bmm(shape, torch.float16, b_k_major=b_k_major)
        config = bound.config_spec.default_config()
        assert not bound.config_spec.tcgen05.has_reduction_sink
        assert config.block_sizes[:2] == [1, 128]
        assert config.config["tcgen05_cluster_m"] == 1
        assert "tcgen05_acc_pipeline" in bound.to_code(config)


def test_batched_plain_store_keeps_a_full_64_row_tile() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = bind_bmm((4, 192, 224, 64), torch.bfloat16, b_k_major=True)
        config = bound.config_spec.default_config()
        assert config.block_sizes[:2] == [1, 64]
        assert "tcgen05_acc_pipeline" in bound.to_code(config)


def test_batched_edge_seeds_preserve_paired_tiles() -> None:
    with gb300_target(), forbid_cuda_work():
        pair = bind_bmm((8, 272, 256, 128), torch.float16)
        a = torch.empty((528, 64), dtype=torch.float16)
        b = torch.empty((64, 1024), dtype=torch.float16)
        rows = mm_rowsum._bind_isolated((a, b))
        # The batched store has a two-CTA tile. A sum without a batch
        # already has its own pairs, even when M is not a multiple of 128.
        for bound in (pair, rows):
            seeds = bound.config_spec.compiler_seed_configs
            assert seeds and all(s.config["tcgen05_cluster_m"] == 2 for s in seeds)


def test_batched_edge_seeds_require_an_exact_store() -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, 272, 128), dtype=torch.float16)
        b = torch.empty((8, 128, 240), dtype=torch.float16)
        out = torch.empty((8, 280, 240), dtype=torch.float16)
        bound = plain_bmm_into._bind_isolated((a, b, out))
        # out[:, 272:, :] lies outside the product.
        assert not bound.config_spec.compiler_seed_configs
