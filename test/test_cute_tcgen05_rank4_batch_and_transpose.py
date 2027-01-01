from __future__ import annotations

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True, backend="cute")
def _rank4_bshd_qk_fp32(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    out = torch.empty([b, h, sq, skv], dtype=torch.float32, device=q.device)
    for tile_b, tile_h, tile_m, tile_n in hl.tile(
        [b, h, sq, skv], block_size=[1, 1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(d):
            qt = q[tile_b.begin, tile_m, tile_h.begin, tile_k]
            kt = k[tile_b.begin, tile_n, tile_h.begin, tile_k]
            acc = torch.addmm(acc, qt, kt.T)
        out[tile_b.begin, tile_h.begin, tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank4_bshd_qk_swap_fp32(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    out = torch.empty([b, h, sq, skv], dtype=torch.float32, device=q.device)
    for tile_b, tile_h, tile_n, tile_m in hl.tile(
        [b, h, skv, sq], block_size=[1, 1, None, 16]
    ):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(d):
            kt = k[tile_b.begin, tile_n, tile_h.begin, tile_k]
            qt = q[tile_b.begin, tile_m, tile_h.begin, tile_k]
            acc = torch.addmm(acc, kt, qt.T)
        out[tile_b.begin, tile_h.begin, tile_m, tile_n] = acc.T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank4_pv_nmajor(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    bh, sq, skv = p.size()
    b, _, h, d = v.size()
    p4 = p.view(b, h, sq, skv)
    out = torch.empty([b, h, sq, d], dtype=p.dtype, device=p.device)
    for tile_b, tile_h, tile_m, tile_n in hl.tile(
        [b, h, sq, d], block_size=[1, 1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(skv):
            acc = torch.addmm(
                acc,
                p4[tile_b.begin, tile_h.begin, tile_m, tile_k],
                v[tile_b.begin, tile_k, tile_h.begin, tile_n],
            )
        out[tile_b.begin, tile_h.begin, tile_m, tile_n] = acc.to(out.dtype)
    return out.view(bh, sq, d)


@helion.kernel(static_shapes=True, backend="cute")
def _rank4_mismatched_operand_batch_order(
    q: torch.Tensor, k: torch.Tensor
) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    out = torch.empty([b, h, sq, skv], dtype=torch.float32, device=q.device)
    for tile_b, tile_h, tile_m, tile_n in hl.tile(
        [b, h, sq, skv], block_size=[1, 1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(d):
            qt = q[tile_b.begin, tile_m, tile_h.begin, tile_k]
            kt = k[tile_h.begin, tile_n, tile_b.begin, tile_k]
            acc = torch.addmm(acc, qt, kt.T)
        out[tile_b.begin, tile_h.begin, tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank4_mismatched_output_batch_order(
    q: torch.Tensor, k: torch.Tensor
) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    out = torch.empty([h, b, sq, skv], dtype=torch.float32, device=q.device)
    for tile_b, tile_h, tile_m, tile_n in hl.tile(
        [b, h, sq, skv], block_size=[1, 1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(d):
            qt = q[tile_b.begin, tile_m, tile_h.begin, tile_k]
            kt = k[tile_b.begin, tile_n, tile_h.begin, tile_k]
            acc = torch.addmm(acc, qt, kt.T)
        out[tile_h.begin, tile_b.begin, tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank4_swap_with_aux(
    q: torch.Tensor, k: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    out = torch.empty([b, h, sq, skv], dtype=torch.float32, device=q.device)
    for tile_b, tile_h, tile_n, tile_m in hl.tile(
        [b, h, skv, sq], block_size=[1, 1, None, 16]
    ):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(d):
            kt = k[tile_b.begin, tile_n, tile_h.begin, tile_k]
            qt = q[tile_b.begin, tile_m, tile_h.begin, tile_k]
            acc = torch.addmm(acc, kt, qt.T)
        out[tile_b.begin, tile_h.begin, tile_m, tile_n] = (
            acc + bias[tile_n][:, None]
        ).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank2_transposed_store_col_major(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device).T
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_n, tile_m] = acc.to(out.dtype).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank2_transposed_store_padded(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.zeros([n + 128, m], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_n, tile_m] = acc.to(out.dtype).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank2_transposed_store_relu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([n, m], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_n, tile_m] = torch.relu(acc).to(out.dtype).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank2_transposed_store_cast_only(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([n, m], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_n, tile_m] = acc.to(out.dtype).T
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank2_transposed_store_side_k_colvec(
    x: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        ss = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xt = x[tile_m, tile_k]
            ss = ss + torch.sum(xt.to(torch.float32) * xt.to(torch.float32), dim=-1)
            acc = torch.addmm(acc, xt, w[tile_k, tile_n])
        rstd = torch.rsqrt(ss / k + 1e-6)
        out[tile_n, tile_m] = (acc * rstd[:, None]).to(x.dtype).T
    return out


@helion.kernel(
    static_shapes=False,
    backend="cute",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _rank4_bshd_qk_dynamic_batch(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, sq, h, d = q.size()
    skv = k.size(1)
    sq = hl.specialize(sq)
    skv = hl.specialize(skv)
    d = hl.specialize(d)
    h = hl.specialize(h)
    # Reshape on the host after specializing Sq/Skv/H/D so Q/K have static
    # inner strides and reach tcgen05 while batch dim B stays symbolic.
    q2 = q.reshape(b, sq, h, d)
    k2 = k.reshape(b, skv, h, d)
    out = torch.empty([b, h, sq, skv], dtype=torch.float32, device=q.device)
    for tile_b, tile_h, tile_m, tile_n in hl.tile(
        [b, h, sq, skv], block_size=[1, 1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(d):
            acc = torch.addmm(
                acc,
                q2[tile_b.begin, tile_m, tile_h.begin, tile_k],
                k2[tile_b.begin, tile_n, tile_h.begin, tile_k].T,
            )
        out[tile_b.begin, tile_h.begin, tile_m, tile_n] = acc
    return out


@helion.kernel(
    static_shapes=False,
    backend="cute",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _rank2_transposed_store_padded_dynamic(
    a: torch.Tensor, b_nk: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b_nk.size(0)
    m = hl.specialize(m)
    n = hl.specialize(n)
    k = hl.specialize(k)
    # Reshape on the host after specializing M/N/K so A/B have static shapes
    # and reach tcgen05 while ``out`` keeps symbolic extents.
    a2 = a.reshape(m, k)
    b2 = b_nk.reshape(n, k)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a2[tile_m, tile_k], b2[tile_n, tile_k].T)
        out[tile_n, tile_m] = acc.to(a.dtype).T
    return out


@helion.kernel(
    static_shapes=False,
    backend="cute",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _rank2_store_padded_dynamic(
    a: torch.Tensor, b_nk: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b_nk.size(0)
    m = hl.specialize(m)
    n = hl.specialize(n)
    k = hl.specialize(k)
    # Reshape on the host after specializing M/N/K so A/B have static shapes
    # and reach tcgen05 while ``out`` keeps symbolic extents.
    a2 = a.reshape(m, k)
    b2 = b_nk.reshape(n, k)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a2[tile_m, tile_k], b2[tile_n, tile_k].T)
        out[tile_m, tile_n] = acc.to(a.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _skinny_swap_ab_col_major_into(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _rank3_begin_sliced_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    bsz, m, k = a.size()
    n = b.size(2)
    out = torch.empty([bsz, m, n], dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile([bsz, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[tile_b.begin, tile_m, tile_k], b[tile_b.begin, tile_k, tile_n]
            )
        out[tile_b.begin, tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_rank4_nested_batch_tma_and_clc_codegen() -> None:
    """Rank-4 nested [1, 1] batched matmuls lower to 4-D TMA tcgen05 (both
    static_persistent and clc_persistent) with exact B*H batch multiplicity."""
    with gb300_target(), forbid_cuda_work():
        q = torch.empty(1, 512, 32, 128, dtype=torch.bfloat16)
        k = torch.empty(1, 512, 32, 128, dtype=torch.bfloat16)
        bk = cpu_bind(_rank4_bshd_qk_fp32, (q, k))
        t5 = bk.config_spec.tcgen05
        assert t5.search_enabled
        # Batch multiplicity is B * H = 32, not B * Sq = 512.
        assert t5.matmul_leading_work_multiplier == 32
        dc_code = bk.to_code(bk.config_spec.default_config())
        assert "tcgen05_ab_tma" in dc_code
        assert "tcgen05_d_tma" in dc_code
        assert "'d_leading_passthrough_count': 2" in dc_code
        clc_seeds = [
            s
            for s in bk.config_spec.compiler_seed_configs
            if s.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert clc_seeds, "expected clc_persistent seed for rank-4 prefill"
        clc_code = bk.to_code(clc_seeds[0])
        assert "tcgen05_ab_tma" in clc_code
        assert "tcgen05_d_tma" in clc_code
        assert "clc_response" in clc_code

        # Decode M=1 with B=8, H=16: batch multiplicity is 128 (not 8 * 1),
        # unlocking a tcgen05 tile. One of 128 rows is persistent (GB300: 14.7
        # us, and 16.0 with a launch for each of 64 rows).
        qd = torch.empty(8, 1, 16, 256, dtype=torch.bfloat16)
        kd = torch.empty(8, 1024, 16, 256, dtype=torch.bfloat16)
        bk_d = cpu_bind(_rank4_bshd_qk_fp32, (qd, kd))
        assert bk_d.config_spec.tcgen05.search_enabled
        assert bk_d.config_spec.tcgen05.matmul_leading_work_multiplier == 128
        assert bk_d.config_spec.default_config().block_sizes == [128, 256, 128]
        assert "tcgen05_ab_tma" in bk_d.to_code(bk_d.config_spec.default_config())

        # N-major B rank-4 PV permute BMM.
        p = torch.empty(8, 512, 512, dtype=torch.bfloat16)
        v = torch.empty(1, 512, 8, 128, dtype=torch.bfloat16)
        bk_pv = cpu_bind(_rank4_pv_nmajor, (p, v))
        assert bk_pv.config_spec.tcgen05.search_enabled
        assert bk_pv.config_spec.tcgen05.matmul_leading_work_multiplier == 8
        pv_code = bk_pv.to_code(bk_pv.config_spec.default_config())
        assert "tcgen05_ab_tma" in pv_code
        assert "tcgen05_d_tma" in pv_code

        # A rank-3 batch sliced by ``tile_b.begin``: 32 rows fill half a tile, and
        # ragged M=136 preserves batched_pair128_matrix admission and 2-CTA seeds.
        a3 = torch.empty(256, 32, 64, dtype=torch.bfloat16)
        b3 = torch.empty(256, 64, 64, dtype=torch.bfloat16)
        bk3 = cpu_bind(_rank3_begin_sliced_bmm, (a3, b3))
        assert bk3.config_spec.tcgen05.search_enabled
        assert "tcgen05" in bk3.to_code(bk3.config_spec.default_config())

        a3p = torch.empty(40, 136, 128, dtype=torch.bfloat16)
        b3p = torch.empty(40, 128, 128, dtype=torch.bfloat16)
        bk3p = cpu_bind(_rank3_begin_sliced_bmm, (a3p, b3p))
        assert bk3p.config_spec.tcgen05.batched_pair128_matrix
        assert any(
            s.get("tcgen05_cluster_m") == 2
            for s in bk3p.config_spec.compiler_seed_configs
        )


def test_terminal_transpose_store_codegen_and_guards() -> None:
    """Terminal 2-D transpose output stores lower cleanly across exact row-major
    TMA, column-major SIMT, padded SIMT, and unary epilogues; mismatched batch
    orders, aux-fused transposed stores, and swap-AB double-transposes decline."""
    with gb300_target(), forbid_cuda_work():
        q = torch.empty(4, 16, 8, 128, dtype=torch.bfloat16)
        k = torch.empty(4, 512, 8, 128, dtype=torch.bfloat16)
        bk = cpu_bind(_rank4_bshd_qk_swap_fp32, (q, k))
        assert bk.config_spec.tcgen05.search_enabled
        assert bk.config_spec.tcgen05.matmul_leading_work_multiplier == 32
        code = bk.to_code(bk.config_spec.compiler_seed_configs[0])
        assert "tcgen05_ab_tma" in code
        assert "cute.select(out.layout, mode=[0, 1, 3, 2])" in code

        # Symbolic rank-4 batch dim B with specialized Sq/Skv/H/D must enable
        # tcgen05 search and keep leading_work_multiplier == 1 (never read
        # K=128 from 2-D rhs.shape[0]).
        q_pf = torch.empty(4, 256, 8, 128, dtype=torch.bfloat16)
        bk_dyn_b = cpu_bind(_rank4_bshd_qk_dynamic_batch, (q_pf, k))
        assert bk_dyn_b.config_spec.tcgen05.search_enabled
        assert bk_dyn_b.config_spec.tcgen05.matmul_leading_work_multiplier == 1

        # Column-major and padded rank-2 transposed destinations (non-square
        # M=256 != N=384) decline TMA store cleanly and render via SIMT.
        a2 = torch.empty(256, 128, dtype=torch.bfloat16)
        b2 = torch.empty(128, 384, dtype=torch.bfloat16)
        for fn in (_rank2_transposed_store_col_major, _rank2_transposed_store_padded):
            bk2 = cpu_bind(fn, (a2, b2))
            c2 = bk2.to_code(bk2.config_spec.default_config())
            assert "tcgen05_ab_tma" in c2
            assert "tcgen05_d_tma" not in c2

        # Symbolically padded transposed output argument (specialized M/N/K,
        # 16-byte-aligned A/B) reaches tcgen05 AB TMA, declines D TMA, and
        # bounds SIMT edge predicates by the GEMM's (512, 300) rather than
        # out.layout.shape[0].
        a_sym = torch.empty(512, 128, dtype=torch.bfloat16)
        b_sym = torch.empty(300, 128, dtype=torch.bfloat16)
        out_sym = torch.empty(428, 512, dtype=torch.bfloat16)
        bk_sym_pad = cpu_bind(
            _rank2_transposed_store_padded_dynamic, (a_sym, b_sym, out_sym)
        )
        assert bk_sym_pad.config_spec.tcgen05.search_enabled
        sym_cfg = dict(bk_sym_pad.config_spec.default_config().config) | {
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cta_group": "two",
            "tcgen05_cluster_m": 2,
        }
        bk_sym_pad.config_spec.normalize(sym_cfg, _fix_invalid=True)
        c_sym_pad = bk_sym_pad.to_code(helion.Config(**sym_cfg))
        assert "cute.nvgpu.tcgen05" in c_sym_pad
        assert "tcgen05_d_tma" not in c_sym_pad
        assert (
            "cutlass.select_(cutlass.Int32(out_size_0) < cutlass.Int32(300), "
            "cutlass.Int32(out_size_0), cutlass.Int32(300))"
        ) in c_sym_pad
        # Only the bounds are clamped. The coordinates run over the 512 x 300
        # product: with CuTe DSL 4.9.0, tiles past the end of a select_ of two
        # known extents get the coordinates of tile 0.
        assert "cute.make_identity_tensor((512, 300))" in c_sym_pad

        # Non-transposed symbolically padded output also declines D TMA and
        # clamps SIMT bounds to ``min(runtime_dim, loop_extent)``.
        out_nt_sym = torch.empty(640, 300, dtype=torch.bfloat16)
        bk_nt_pad = cpu_bind(_rank2_store_padded_dynamic, (a_sym, b_sym, out_nt_sym))
        assert bk_nt_pad.config_spec.tcgen05.search_enabled
        c_nt_pad = bk_nt_pad.to_code(bk_nt_pad.config_spec.default_config())
        assert "cute.nvgpu.tcgen05" in c_nt_pad
        assert "tcgen05_d_tma" not in c_nt_pad
        assert (
            "cutlass.select_(cutlass.Int32(out_size_0) < cutlass.Int32(512), "
            "cutlass.Int32(out_size_0), cutlass.Int32(512))"
        ) in c_nt_pad
        assert "cute.make_identity_tensor((512, 300))" in c_nt_pad

        # Exact row-major cast-only and unary-epilogue transposed stores
        # (non-square M=256 != N=384) take the transposed D TMA store.
        bk_cast = cpu_bind(_rank2_transposed_store_cast_only, (a2, b2))
        c_cast = bk_cast.to_code(bk_cast.config_spec.default_config())
        assert "tcgen05_ab_tma" in c_cast
        assert "tcgen05_d_tma" in c_cast

        bk_relu = cpu_bind(_rank2_transposed_store_relu, (a2, b2))
        c_relu = bk_relu.to_code(bk_relu.config_spec.default_config())
        assert "tcgen05_ab_tma" in c_relu
        assert "tcgen05_d_tma" in c_relu

        # Skinny swap-AB storing into a non-square column-major destination
        # ``out = empty(N, M).T`` uses the transposed static layout ``(N, M)``.
        a_sw = torch.empty(16, 128, dtype=torch.bfloat16)
        b_sw = torch.empty(128, 256, dtype=torch.bfloat16)
        out_sw = torch.empty(256, 16, dtype=torch.bfloat16).T
        bk_sw_cm = cpu_bind(_skinny_swap_ab_col_major_into, (a_sw, b_sw, out_sw))
        assert bk_sw_cm.config_spec.tcgen05.dense_swap_ab_eligible
        sw_cfg = dict(bk_sw_cm.config_spec.default_config().config) | {
            "block_sizes": [16, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_swap_ab": True,
        }
        bk_sw_cm.config_spec.normalize(sw_cfg, _fix_invalid=False)
        c_sw_cm = bk_sw_cm.to_code(helion.Config(**sw_cfg))
        assert "tcgen05_ab_tma" in c_sw_cm
        assert "cute.make_layout((256, 16), stride=(16, 1))" in c_sw_cm

        # Singleton-0 3-D column-major destination ``out[0, tile_m, tile_n]``
        # under skinny swap-AB must also keep un-double-swapped strides.
        @helion.kernel(static_shapes=True)
        def _skinny_swap_ab_singleton0_col_major(
            a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            m, k = a.size()
            n = b.size(1)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
                out[0, tm, tn] = acc.to(out.dtype)
            return out

        out_sw3 = torch.empty(1, 256, 16, dtype=torch.bfloat16).transpose(1, 2)
        bk_sw3 = cpu_bind(_skinny_swap_ab_singleton0_col_major, (a_sw, b_sw, out_sw3))
        sw3_cfg = dict(bk_sw3.config_spec.default_config().config) | {
            "block_sizes": [16, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_swap_ab": True,
        }
        bk_sw3.config_spec.normalize(sw3_cfg, _fix_invalid=False)
        c_sw3 = bk_sw3.to_code(helion.Config(**sw3_cfg))
        assert "tcgen05_ab_tma" in c_sw3
        assert "cute.make_layout((256, 16), stride=(16, 1))" in c_sw3

        # Transposed store with a non-unary K-loop reduction dependency declines
        # tcgen05 transposed-store lowering cleanly.
        bk_colvec = cpu_bind(_rank2_transposed_store_side_k_colvec, (a2, b2))
        assert "tcgen05_ab_tma" not in bk_colvec.to_code(
            bk_colvec.config_spec.default_config()
        )

        # Skinny-M (M=16) rank-2 transposed store must not admit swap-AB.
        a_skinny = torch.empty(16, 256, dtype=torch.bfloat16)
        b_skinny = torch.empty(256, 256, dtype=torch.bfloat16)
        bk_sk = cpu_bind(_rank2_transposed_store_relu, (a_skinny, b_skinny))
        assert not bk_sk.config_spec.tcgen05.dense_swap_ab_eligible
        assert not bk_sk.config_spec.tcgen05.swap_ab
        assert "tcgen05_ab_tma" in bk_sk.to_code(bk_sk.config_spec.default_config())

        # Negative guard 1: operands disagree on batch axis ordering.
        qm = torch.empty(4, 256, 4, 128, dtype=torch.bfloat16)
        km = torch.empty(4, 256, 4, 128, dtype=torch.bfloat16)
        bk_m = cpu_bind(_rank4_mismatched_operand_batch_order, (qm, km))
        assert not bk_m.config_spec.tcgen05.search_enabled

        # Negative guard 2: output disagrees with operands' batch axis ordering.
        bk_o = cpu_bind(_rank4_mismatched_output_batch_order, (qm, km))
        assert not bk_o.config_spec.tcgen05.search_enabled

        # Negative guard 3: transposed store with aux broadcast declines.
        bias = torch.empty(512, dtype=torch.float32)
        bk_aux = cpu_bind(_rank4_swap_with_aux, (q, k, bias))
        assert not bk_aux.config_spec.tcgen05.search_enabled


@helion.kernel(static_shapes=True, backend="cute")
def _rank4_gqa_pv_ragged(p: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    b, skv, hkv, d = v.size()
    m = p.size(0) // (b * hkv) * p.size(1)
    p_v = p.view(b, hkv, m, skv)
    out = torch.empty([b, hkv, m, d], dtype=p.dtype, device=p.device)
    for tile_b, tile_g, tile_m, tile_n in hl.tile(
        [b, hkv, m, d], block_size=[1, 1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(skv):
            acc = torch.addmm(
                acc,
                p_v[tile_b.begin, tile_g.begin, tile_m, tile_k],
                v[tile_b.begin, tile_k, tile_g.begin, tile_n],
            )
        out[tile_b.begin, tile_g.begin, tile_m, tile_n] = acc.to(out.dtype)
    return out.view(p.size(0), p.size(1), d)


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _one_x_for_all_heads(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    h, n, _ = w.size()
    out = torch.empty([h, m, n], dtype=x.dtype, device=x.device)
    for tile_h, tile_m, tile_n in hl.tile([h, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_h.begin, tile_n, tile_k].T)
        out[tile_h.begin, tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_one_x_of_a_batch_gets_one_config_by_rows_and_by_columns() -> None:
    # The threads used to copy an x by columns, for tiles of [64, 16, 16].
    x = torch.empty(512, 256, dtype=torch.bfloat16)
    w = torch.empty(8, 512, 256, dtype=x.dtype)
    by_columns = torch.empty(256, 512, dtype=x.dtype).T
    with gb300_target(), forbid_cuda_work():
        bound = _one_x_for_all_heads._bind_isolated((by_columns, w))
        rows = _one_x_for_all_heads._bind_isolated((x, w))
        default = bound.config_spec.default_config()
        assert default == rows.config_spec.default_config()
        assert "'a_k_major': False" in bound.to_code(default)


def test_ragged_batched_one_cta_persistent_seeds_and_codegen() -> None:
    """Ragged 16-bit batched GEMMs (whole N >= 64, M edge and/or K tail > 64,
    e.g. 8 x [8000, 1000] @ [1000, 64]) admit and seed 1-CTA role-local
    persistent schedules at bm=128 while flattening bm=64 persistent samples."""
    with gb300_target(), forbid_cuda_work():
        p = torch.empty(64, 1000, 1000, dtype=torch.bfloat16)
        v = torch.empty(1, 1000, 8, 64, dtype=torch.bfloat16)
        bk = cpu_bind(_rank4_gqa_pv_ragged, (p, v))
        state = bk.config_spec._cute_tcgen05_config
        assert state.batched_one_cta_ragged_persistent
        assert "persistent_blocked" in state.allowed_pid_types
        pers_seeds = [
            s
            for s in bk.config_spec.compiler_seed_configs
            if s.config.get("pid_type") == "persistent_blocked"
            and s.config.get("tcgen05_cluster_m") == 1
            and s.config.get("tcgen05_batch_raster") == "batch_slowest"
        ]
        assert len(pers_seeds) >= 2
        assert pers_seeds[0].config.get("tcgen05_ab_stages") == 8
        code = bk.to_code(pers_seeds[0])
        assert "tcgen05_ab_tma" in code
        assert "tcgen05_d_tma" in code
        assert "work_tile" in code

        # bm=64 persistent must flatten to flat during search repair.
        bad = {
            "block_sizes": [64, 64, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
        }
        bk.config_spec.normalize(bad, _fix_invalid=True)
        assert bad.get("pid_type") == "flat"


@helion.kernel(static_shapes=True, backend="cute")
def _batched_narrow_n128_hier_k_wgrad(
    o: torch.Tensor, dy: torch.Tensor
) -> torch.Tensor:
    b, h, s, d = o.size()
    n = dy.size(1)
    b = hl.specialize(b)
    dy3 = dy.view(b, s, n)
    dw = torch.empty([n, h, d], dtype=o.dtype, device=o.device)
    for tile_n, tile_h, tile_d in hl.tile([n, h, d], block_size=[None, 1, None]):
        acc = hl.zeros([tile_n, tile_d], dtype=torch.float32)
        for bi in hl.grid(b):
            for tile_s in hl.tile(s):
                acc = torch.addmm(
                    acc,
                    dy3[bi, tile_s, tile_n].T,
                    o[bi, tile_h.begin, tile_s, tile_d],
                )
        dw[tile_n, tile_h.begin, tile_d] = acc.to(dw.dtype)
    return dw.view(n, h * d)


def test_batched_narrow_n128_seeds_l2_grouped_batch_fastest() -> None:
    """Narrow-N (N=128) batched 2-CTA GEMMs with batch >= 8 and m // 256 >= 8
    (e.g. head-merge wgrad 32 x [4096, 16384] @ [16384, 128]) seed
    persistent_interleaved batch_fastest l2_groupings=[8] and [4] twins that
    survive ConfigGeneration normalization idempotently."""
    with gb300_target(), forbid_cuda_work():
        o = torch.empty(4, 32, 4096, 128, dtype=torch.bfloat16)
        dy = torch.empty(16384, 4096, dtype=torch.bfloat16)
        bk = cpu_bind(_batched_narrow_n128_hier_k_wgrad, (o, dy))
        gen = [c for _f, c in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()]
        l2_hits = {
            tuple(c.config["l2_groupings"]): c
            for c in gen
            if c.config.get("pid_type") == "persistent_interleaved"
            and c.config.get("tcgen05_batch_raster") == "batch_fastest"
            and c.config.get("l2_groupings") in ([4], [8])
        }
        assert set(l2_hits) == {(4,), (8,)}
        s8 = l2_hits[(8,)]
        assert s8.config.get("tcgen05_ab_stages") == 8
        norm = dict(s8.config)
        bk.config_spec.normalize(norm, _fix_invalid=True)
        assert norm == s8.config
        assert "tcgen05_ab_tma" in bk.to_code(s8)
