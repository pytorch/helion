from __future__ import annotations

import copy
import re

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.tcgen05_config import seeds as tcgen05_seeds
from helion._compiler.cute.tcgen05_config import surface as tc_surface
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import group_maximum
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("m,n", [(16, 512), (64, 384), (128, 512), (144, 384)])
def test_staged_search_on_partial_m_tiles(m: int, n: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((m, 256), dtype=torch.bfloat16)
        w = torch.empty((n, 256), dtype=x.dtype).mT
        stats = torch.empty((m, n // 128))
        bound = _lse_per_strip128_overalloc_cpu._bind_isolated(
            (x, w, stats, torch.empty_like(stats))
        )
        spec = bound.config_spec
        # N=512 admits widening across two 128-column strips. N=384
        # exercises the same epilogue without tile-factor widening.
        assert spec.tcgen05.staged_epilogue
        assert (spec.tcgen05.tile_factor is not None) == (n == 512)
        default = spec.default_config()
        if m <= 64:
            assert default.block_sizes[0] == 64
        assert "tcgen05_acc_pipeline" in bound.to_code(default)
        generation = spec.create_config_generation()
        # A saved seed without a persistence model is projected before
        # validation. Reject an empty tile without taking M % 0 or K % 0.
        for blocks in ([0, 64], [128, 0]):
            invalid = helion.Config(block_sizes=blocks, pid_type="persistent_blocked")
            assert generation.transfer_seed(invalid) is None
        _, seed = generation.seed_flat_config_pairs()[0]
        sample = helion.Config.from_dict(
            dict(
                seed.config,
                pid_type="persistent_blocked",
                tcgen05_persistence_model="static_persistent",
            )
        )
        pair = generation.transfer_seed(sample)
        assert pair is not None and pair[1] == seed
        assert bound.env.backend.autotune_config_is_viable(spec, seed)
        code = bound.to_code(seed)
        assert "tcgen05_acc_pipeline" in code
        assert "_helion_tcgen05_persistent_total_tiles" not in code
        if m == 128:
            assert seed.config["pid_type"] == "persistent_blocked"
        else:
            assert seed.config["pid_type"] == "flat"
            assert seed.config["tcgen05_persistence_model"] == "non_persistent"


@pytest.mark.parametrize("mode", ["per_strip_128", "head_pair"])
def test_warp_pair_must_not_combine_different_strips(mode: str) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        if mode == "per_strip_128":
            wt = torch.empty((256, 256), dtype=x.dtype)
            p = torch.empty((512, 2))
            bound = _lse_per_strip128_overalloc_cpu._bind_isolated(
                (x, wt, p, torch.empty_like(p))
            )
        else:
            w = torch.empty((8, 128, 256), dtype=x.dtype)
            nw = torch.empty(128, dtype=x.dtype)
            out = torch.empty((512, 8, 128), dtype=x.dtype)
            bound = _q_proj_qknorm_mhd_cpu._bind_isolated((x, w, nw, out, 1e-6))
        cfg = helion.Config(
            block_sizes=[128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_c_stages=2,
        )
        lanes = helion.Config(
            block_sizes=[64, 64], pid_type="flat", tcgen05_tile_factor=2
        )
        lane_code = bound.to_code(lanes)
        assert "for _st_strip in cutlass.range_constexpr(2)" in lane_code
        assert "shuffle_sync_bfly(" in lane_code
        assert "tcgen05_st_wp_bar" in bound.to_code(cfg)
        with pytest.raises(exc.BackendUnsupported, match="strip reductions"):
            bound.to_code(
                helion.Config.from_dict({**cfg.config, "tcgen05_tile_factor": 2})
            )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mxfp8_narrow_cpu(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    q = torch.empty([m, n], dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty([m, n // 32], dtype=torch.uint8, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 32]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = acc.to(torch.bfloat16).to(torch.float32) + b[tile_n].to(torch.float32)
        s = torch.amax(torch.abs(y), -1) / 448.0
        e = torch.clamp(torch.ceil(torch.log2(s)), -127.0, 127.0)
        e = torch.where(s == 0.0, torch.full_like(e, -127.0), e)
        q[tile_m, tile_n] = (y / torch.exp2(e)[:, None]).to(torch.float8_e4m3fn)
        sf[tile_m, tile_n.id] = (e + 127.0).to(torch.uint8)
    return q, sf


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _col_stats_pinned_m_cpu(
    x: torch.Tensor, wt: torch.Tensor, c1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    d = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[128, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        d[tile_m, tile_n] = acc.to(x.dtype)
        c1[tile_m.id, tile_n] = torch.sum(acc, 0)
    return d, c1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _attn_stats_strip_128_cpu(
    q: torch.Tensor, k: torch.Tensor, pmax: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    b, m, kk = q.size()
    n = k.size(2)
    out = torch.empty([b, m, n], dtype=torch.float32, device=q.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n], block_size=[1, None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = torch.addmm(
                acc, q[tile_b.begin, tile_m, tile_k], k[tile_b.begin, tile_k, tile_n]
            )
        out[tile_b.begin, tile_m, tile_n] = acc
        pmax[tile_b.begin, tile_m, tile_n.id] = torch.amax(acc, 1)
    return out, pmax


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _router_topk_fixed_n_cpu(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w.size(0)
    out_w = torch.empty([m, 4], dtype=torch.float32, device=x.device)
    out_i = torch.empty([m, 4], dtype=torch.int32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[:, tile_k].T)
        p = torch.softmax(acc, -1)
        v, i = torch.topk(p, 4, -1)
        v = v / torch.sum(v, -1, keepdim=True)
        out_w[tile_m, :] = v
        out_i[tile_m, :] = i.to(torch.int32)
    return out_w, out_i


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _q_proj_qknorm_rope_cpu(
    x: torch.Tensor,
    w4: torch.Tensor,
    nw2: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out4: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, k = x.size()
    h, j, _, _ = w4.size()
    for tile_h, tile_m in hl.tile([h, m], block_size=[1, None]):
        acc_e = hl.zeros([tile_m, j], dtype=torch.float32)
        acc_o = hl.zeros([tile_m, j], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w4[tile_h.begin, :, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w4[tile_h.begin, :, 1, tile_k].T)
        t_even = acc_e.to(x.dtype).to(torch.float32)
        t_odd = acc_o.to(x.dtype).to(torch.float32)
        ss = torch.sum(t_even * t_even, -1, keepdim=True) + torch.sum(
            t_odd * t_odd, -1, keepdim=True
        )
        rstd = torch.rsqrt(ss / (2 * j) + eps)
        x1 = t_even * rstd * nw2[None, :, 0].to(torch.float32)
        x2 = t_odd * rstd * nw2[None, :, 1].to(torch.float32)
        c = cos[tile_m, :].to(torch.float32)
        s = sin[tile_m, :].to(torch.float32)
        out4[tile_h.begin, tile_m, :, 0] = (x1 * c - x2 * s).to(x.dtype)
        out4[tile_h.begin, tile_m, :, 1] = (x2 * c + x1 * s).to(x.dtype)
    return out4


@pytest.mark.parametrize("width", [16, 32, 64, 128])
@pytest.mark.parametrize("n", [256, 248])
def test_group_maximum_store(width: int, n: int) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        wt = torch.empty((n, 256), dtype=x.dtype).mT
        # A destination of n // width columns has none for a short group.
        for cols in {helion.cdiv(n, width), n // width}:
            sf = torch.empty((512, cols))
            bound = group_maximum._bind_isolated((x, wt, sf, width))
            code = bound.to_code(bound.config_spec.default_config())
            (guard,) = re.findall(r"if (.*):\n +sf\[tcgen05_st_row,", code)
            short = f"// cutlass.Int32({width}) < cutlass.Int32({cols})" in guard
            assert short == (cols * width < n)
            if n % width:
                assert f"< cutlass.Int32({n}) else cutlass.Float32(float('-inf'))" in (
                    code
                )


def test_tile_factor_subgroup_mxfp8_cpu() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty(512, 256, dtype=torch.bfloat16)
        wt = torch.empty(256, 512, dtype=torch.bfloat16)
        b = torch.empty(512, dtype=torch.bfloat16)
        bk = _mxfp8_narrow_cpu._bind_isolated((x, wt, b))
        tf = bk.config_spec.tcgen05.tile_factor
        assert tf is not None
        assert tf.mode == "subgroup"
        assert tf.axis == "n"
        assert tf.logical_size == 32
        assert 4 in tf.allowed_factors
        seeds = tcgen05_seeds.autotune_seed_configs(bk.config_spec.tcgen05)
        assert any(s.config.get("tcgen05_tile_factor", 1) > 1 for s in seeds)
        cfg = helion.Config(
            block_sizes=[256, 64],
            tcgen05_tile_factor=4,
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_c_stages=2,
        )
        code = bk.to_code(cfg)
        assert "tcgen05_st_gred" in code
        assert "block_idx()[0] & cutlass.Int32(1)" in code


def test_tile_factor_col_stats_and_strip_128_cpu() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty(512, 256, dtype=torch.bfloat16)
        wt = torch.empty(256, 512, dtype=torch.bfloat16)
        c1 = torch.empty(4, 512, dtype=torch.float32)
        bk_c = _col_stats_pinned_m_cpu._bind_isolated((x, wt, c1))
        tf_c = bk_c.config_spec.tcgen05.tile_factor
        assert tf_c is not None
        assert tf_c.mode == "per_cta_128"
        assert tf_c.allowed_factors == (1, 2)
        # The sum over the fixed 128 rows has no block size to search.
        assert tf_c.block_id in bk_c.config_spec.cute_inactive_tile_block_ids
        code_c = bk_c.to_code(
            helion.Config(
                block_sizes=[128, 64],
                tcgen05_tile_factor=2,
                pid_type="persistent_blocked",
                tcgen05_persistence_model="static_persistent",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_layout_strategy="default",
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_c_stages=2,
            )
        )
        assert "tcgen05_col_exchange" in code_c

        q = torch.empty(2, 256, 64, dtype=torch.bfloat16)
        k = torch.empty(2, 64, 512, dtype=torch.bfloat16)
        pmax = torch.empty(2, 256, 4, dtype=torch.float32)
        bk_s = _attn_stats_strip_128_cpu._bind_isolated((q, k, pmax))
        tf_s = bk_s.config_spec.tcgen05.tile_factor
        assert tf_s is not None
        assert tf_s.mode == "per_strip_128"
        assert tf_s.allowed_factors == (1, 2)
        assert tf_s.block_id in bk_s.config_spec.cute_inactive_tile_block_ids
        code_s = bk_s.to_code(
            helion.Config(
                block_sizes=[128, 64],
                tcgen05_tile_factor=2,
                pid_type="persistent_blocked",
                tcgen05_persistence_model="static_persistent",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_layout_strategy="default",
                tcgen05_c_stages=2,
            )
        )
        assert "_cute_stg_v2_f32" in code_s


def test_fixed_n_router_topk_and_paired_qknorm_rope_cpu() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty(512, 256, dtype=torch.bfloat16)
        w = torch.empty(64, 256, dtype=torch.bfloat16)
        bk_rt = _router_topk_fixed_n_cpu._bind_isolated((x, w))
        code_rt = bk_rt.to_code(
            helion.Config(
                block_sizes=[128, 64],
                pid_type="persistent_blocked",
                tcgen05_persistence_model="static_persistent",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_layout_strategy="default",
            )
        )
        assert "tcgen05_st_tkv_" in code_rt
        assert "tcgen05_st_lse_nm" in code_rt
        assert "tcgen05_st_tk_rsum" in code_rt

        w4 = torch.empty(8, 64, 2, 256, dtype=torch.bfloat16)
        nw2 = torch.empty(64, 2, dtype=torch.bfloat16)
        cos = torch.empty(512, 64, dtype=torch.bfloat16)
        sin = torch.empty(512, 64, dtype=torch.bfloat16)
        out4 = torch.empty(8, 512, 64, 2, dtype=torch.bfloat16)
        bk_r = _q_proj_qknorm_rope_cpu._bind_isolated(
            (x, w4, nw2, cos, sin, out4, 1e-6)
        )
        # Both products of an interleaved pair need the same owner. A
        # 64-row load would split adjacent columns between two lanes.
        default = bk_r.config_spec.default_config()
        assert default.block_sizes[0] == 128
        assert "stride=(2,)" in bk_r.to_code(default)
        with pytest.raises(exc.BackendUnsupported, match="interleaved products"):
            bk_r.to_code(helion.Config(block_sizes=[64, 64], pid_type="flat"))
        code_r = bk_r.to_code(
            helion.Config(
                block_sizes=[128, 64],
                pid_type="persistent_blocked",
                tcgen05_persistence_model="static_persistent",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_layout_strategy="default",
                tcgen05_c_stages=2,
            )
        )
        assert "stride=(2,)" in code_r
        assert "cute.autovec_copy(" in code_r
        assert "'d_flat_view'" in code_r


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _q_proj_qknorm_case2a_cpu(
    x: torch.Tensor,
    w3: torch.Tensor,
    nw: torch.Tensor,
    out3: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, k = x.size()
    h, d, _ = w3.size()
    for tile_h, tile_m in hl.tile([h, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w3[tile_h.begin, :, tile_k].T)
        t = acc.to(x.dtype).to(torch.float32)
        rstd = torch.rsqrt(torch.sum(t * t, -1, keepdim=True) / d + eps)
        out3[tile_h.begin, tile_m, :] = (t * rstd * nw[None, :].to(torch.float32)).to(
            x.dtype
        )
    return out3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _q_proj_qknorm_mhd_cpu(
    x: torch.Tensor,
    w3: torch.Tensor,
    nw: torch.Tensor,
    out3: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, k = x.size()
    h, d, _ = w3.size()
    for tile_h, tile_m in hl.tile([h, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w3[tile_h.begin, :, tile_k].T)
        t = acc.to(x.dtype).to(torch.float32)
        rstd = torch.rsqrt(torch.sum(t * t, -1, keepdim=True) / d + eps)
        out3[tile_m, tile_h.begin, :] = (t * rstd * nw[None, :].to(torch.float32)).to(
            x.dtype
        )
    return out3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _headless_paired_rope_cpu(
    x: torch.Tensor,
    w3: torch.Tensor,
    nw2: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out3: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, k = x.size()
    j = w3.size(0)
    for tile_m in hl.tile(m):
        acc_e = hl.zeros([tile_m, j], dtype=torch.float32)
        acc_o = hl.zeros([tile_m, j], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w3[:, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w3[:, 1, tile_k].T)
        t_e = acc_e.to(x.dtype).to(torch.float32)
        t_o = acc_o.to(x.dtype).to(torch.float32)
        ss = torch.sum(t_e * t_e, -1, keepdim=True) + torch.sum(
            t_o * t_o, -1, keepdim=True
        )
        rstd = torch.rsqrt(ss / (2 * j) + eps)
        x1 = t_e * rstd * nw2[None, :, 0].to(torch.float32)
        x2 = t_o * rstd * nw2[None, :, 1].to(torch.float32)
        c = cos[tile_m, :].to(torch.float32)
        s = sin[tile_m, :].to(torch.float32)
        out3[tile_m, :, 0] = (x1 * c - x2 * s).to(x.dtype)
        out3[tile_m, :, 1] = (x2 * c + x1 * s).to(x.dtype)
    return out3


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bad_nonzero_partner_seed_rope_cpu(
    x: torch.Tensor,
    w4: torch.Tensor,
    nw2: torch.Tensor,
    out4: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, k = x.size()
    h, j, _, _ = w4.size()
    for tile_h, tile_m in hl.tile([h, m], block_size=[1, None]):
        acc_e = hl.zeros([tile_m, j], dtype=torch.float32)
        acc_o = hl.full([tile_m, j], 1.0, dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc_e = torch.addmm(acc_e, xa, w4[tile_h.begin, :, 0, tile_k].T)
            acc_o = torch.addmm(acc_o, xa, w4[tile_h.begin, :, 1, tile_k].T)
        ss = torch.sum(acc_e * acc_e, -1, keepdim=True) + torch.sum(
            acc_o * acc_o, -1, keepdim=True
        )
        rstd = torch.rsqrt(ss / (2 * j) + eps)
        out4[tile_h.begin, tile_m, :, 0] = (
            acc_e * rstd * nw2[None, :, 0].to(torch.float32)
        ).to(x.dtype)
        out4[tile_h.begin, tile_m, :, 1] = (
            acc_o * rstd * nw2[None, :, 1].to(torch.float32)
        ).to(x.dtype)
    return out4


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _ln_bwd_pinned_128x128_cpu(
    dy: torch.Tensor,
    w: torch.Tensor,
    lw: torch.Tensor,
    xhat: torch.Tensor,
    r1: torch.Tensor,
    c1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = dy.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.float32, device=dy.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[128, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, dy[tile_m, tile_k], w[tile_k, tile_n])
        g = acc.to(dy.dtype).to(torch.float32)
        xh = xhat[tile_m, tile_n]
        a = g * lw[tile_n][None, :]
        out[tile_m, tile_n] = a * n
        r1[tile_m, tile_n.id] = torch.sum(a, 1)
        c1[tile_m.id, tile_n] = torch.sum(g * xh, 0)
    return out, r1, c1


def test_fixed_n_layouts_guards_ln_bwd_and_tile_factor_fallback_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty(512, 256, dtype=torch.bfloat16)
        w3 = torch.empty(8, 128, 256, dtype=torch.bfloat16)
        nw = torch.empty(128, dtype=torch.bfloat16)
        cfg = helion.Config(
            block_sizes=[128, 64],
            pid_type="persistent_blocked",
            tcgen05_persistence_model="static_persistent",
            tcgen05_strategy="role_local_monolithic",
            tcgen05_layout_strategy="default",
            tcgen05_c_stages=2,
        )
        # Case 2a: single-dot per-head [H, M, D] and [M, H, D].
        out_hmd = torch.empty(8, 512, 128, dtype=torch.bfloat16)
        bk_hmd = _q_proj_qknorm_case2a_cpu._bind_isolated((x, w3, nw, out_hmd, 1e-6))
        code_hmd = bk_hmd.to_code(cfg)
        assert "'d_flat_view'" in code_hmd
        assert "'shape': [4096, 128]" in code_hmd

        out_mhd = torch.empty(512, 8, 128, dtype=torch.bfloat16)
        bk_mhd = _q_proj_qknorm_mhd_cpu._bind_isolated((x, w3, nw, out_mhd, 1e-6))
        code_mhd = bk_mhd.to_code(cfg)
        assert "'shape': [512, 1024]" in code_mhd

        # Head-major partial M (M % 128 != 0, both M=200 and M=320 where M%128==64)
        # is declined at analysis time so the kernel falls back cleanly to the
        # generic lowering on default_config().
        for m_bad in (200, 320):
            x_odd = torch.empty(m_bad, 256, dtype=torch.bfloat16)
            out_odd = torch.empty(8, m_bad, 128, dtype=torch.bfloat16)
            bk_odd = _q_proj_qknorm_case2a_cpu._bind_isolated(
                (x_odd, w3, nw, out_odd, 1e-6)
            )
            assert not bk_odd.config_spec.tcgen05.staged_epilogue
            assert bk_odd.to_code(bk_odd.config_spec.default_config())

        # Case 2b: headless rank-3 pair [M, J, 2] builds rank-3 d_flat_view [512, 128].
        w3p = torch.empty(64, 2, 256, dtype=torch.bfloat16)
        nw2 = torch.empty(64, 2, dtype=torch.bfloat16)
        cos = torch.empty(512, 64, dtype=torch.bfloat16)
        sin = torch.empty(512, 64, dtype=torch.bfloat16)
        out3p = torch.empty(512, 64, 2, dtype=torch.bfloat16)
        bk_p = _headless_paired_rope_cpu._bind_isolated(
            (x, w3p, nw2, cos, sin, out3p, 1e-6)
        )
        code_p = bk_p.to_code(cfg)
        assert "'d_flat_view'" in code_p
        assert "'shape': [512, 128]" in code_p

        # Non-zero partner accumulator seed must NOT fuse as a paired fixed-N tcgen05 kernel.
        w4 = torch.empty(8, 64, 2, 256, dtype=torch.bfloat16)
        out4 = torch.empty(8, 512, 64, 2, dtype=torch.bfloat16)
        bk_bad_seed = _bad_nonzero_partner_seed_rope_cpu._bind_isolated(
            (x, w4, nw2, out4, 1e-6)
        )
        assert not bk_bad_seed.config_spec.tcgen05.staged_epilogue

        # LayerNorm backward [128, 128] widens BOTH M=128 -> BM=256 (per_cta_128)
        # AND N=128 -> BN=256 (per_strip_128) simultaneously via per_cta_and_strip_128.
        x4k = torch.empty(4096, 256, dtype=torch.bfloat16)
        wt4k = torch.empty(256, 4096, dtype=torch.bfloat16)
        lw4k = torch.empty(4096, dtype=torch.float32)
        xh4k = torch.empty(4096, 4096, dtype=torch.float32)
        r1 = torch.empty(4096, 32, dtype=torch.float32)
        c1 = torch.empty(32, 4096, dtype=torch.float32)
        bk_ln = _ln_bwd_pinned_128x128_cpu._bind_isolated(
            (x4k, wt4k, lw4k, xh4k, r1, c1)
        )
        tf_ln = bk_ln.config_spec.tcgen05.tile_factor
        assert tf_ln is not None and tf_ln.mode == "per_cta_and_strip_128"
        assert tf_ln.secondary_block_id is not None
        assert 2 in (bk_ln.config_spec.tcgen05.cluster_m_search_choices or ())
        code_ln = bk_ln.to_code(
            helion.Config(
                block_sizes=[64],
                tcgen05_tile_factor=2,
                pid_type="persistent_blocked",
                tcgen05_persistence_model="static_persistent",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_layout_strategy="default",
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_c_stages=2,
            )
        )
        assert "tcgen05_col_exchange" in code_ln
        assert "tcgen05_red_hi" in code_ln
        assert "stg_v2_f32" in code_ln

        # Head-interleaved [M, H, 128] QK-Norm widens outer head tile_h=1 -> 2
        # heads per tile (head_pair, BN=256, epi_tile=(128, 64), 2 strips).
        assert bk_mhd.config_spec.tcgen05.tile_factor is not None
        assert bk_mhd.config_spec.tcgen05.tile_factor.mode == "head_pair"
        code_mh_pair = bk_mhd.to_code(
            helion.Config(
                block_sizes=[256, 64],
                tcgen05_tile_factor=2,
                pid_type="persistent_blocked",
                tcgen05_persistence_model="static_persistent",
                tcgen05_strategy="role_local_monolithic",
                tcgen05_layout_strategy="default",
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_c_stages=2,
            )
        )
        assert "for _st_strip in cutlass.range_constexpr(2):" in code_mh_pair
        assert "% cutlass.Int32(128)" in code_mh_pair
        assert "(128, 64)" in code_mh_pair

        # Padded case 1: D=8 (<= 8 -> physical bn=8) and D=24 (not mult of 16 -> bn=32, masked at 24).
        for d_pad, phys_bn in ((8, 8), (24, 32)):
            w_pad = torch.empty(d_pad, 256, dtype=torch.bfloat16)
            bk_pad = _router_topk_fixed_n_cpu._bind_isolated((x, w_pad))
            code_pad = bk_pad.to_code(
                helion.Config(
                    block_sizes=[128, 64],
                    pid_type="persistent_blocked",
                    tcgen05_persistence_model="static_persistent",
                    tcgen05_strategy="role_local_monolithic",
                    tcgen05_layout_strategy="default",
                )
            )
            assert f"cutlass.Int32({d_pad})" in code_pad
            assert f"(128, {phys_bn}, 64)" in code_pad

        # Head-major destination M larger than problem M is declined at analysis time
        # so the kernel falls back cleanly to the generic lowering on default_config().
        out_big_m = torch.empty(8, 1024, 128, dtype=torch.bfloat16)
        bk_big_m = _q_proj_qknorm_case2a_cpu._bind_isolated(
            (x, w3, nw, out_big_m, 1e-6)
        )
        assert not bk_big_m.config_spec.tcgen05.staged_epilogue
        assert bk_big_m.to_code(bk_big_m.config_spec.default_config())

        # Fallback path (HELION_CUTE_MMA_IMPL=universal) MUST refuse tcgen05_tile_factor > 1.
        wt512 = torch.empty(256, 512, dtype=torch.bfloat16)
        b512 = torch.empty(512, dtype=torch.bfloat16)
        bk_mx = _mxfp8_narrow_cpu._bind_isolated((x, wt512, b512))
        monkeypatch.setenv("HELION_CUTE_MMA_IMPL", "universal")
        with pytest.raises((exc.BackendUnsupported, exc.InvalidConfig)):
            bk_mx.to_code(
                helion.Config(
                    block_sizes=[128, 64],
                    tcgen05_tile_factor=4,
                    pid_type="flat",
                )
            )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pinned16_slot_swiglu_cpu(x: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n2 = w3.size(0)
    out = torch.empty([m, n2], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n2], block_size=[None, 16]):
        a0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        a1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            a0 = torch.addmm(a0, xa, w3[tile_n, 0, tile_k].T)
            a1 = torch.addmm(a1, xa, w3[tile_n, 1, tile_k].T)
        out[tile_m, tile_n] = (a0 * torch.sigmoid(a0) * a1).to(x.dtype)
    return out


@helion.kernel(
    backend="cute", static_shapes=True, fast_math=True, autotune_effort="none"
)
def _lse_per_strip128_overalloc_cpu(
    x: torch.Tensor, wt: torch.Tensor, pmax: torch.Tensor, psum: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    logits = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        logits[tile_m, tile_n] = acc.to(x.dtype)
        mx = torch.amax(acc, 1)
        pmax[tile_m, tile_n.id] = mx
        psum[tile_m, tile_n.id] = torch.sum(torch.exp(acc - mx[:, None]), 1)
    return logits, pmax, psum


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _paired_subgroup_store_kind_cpu(
    x: torch.Tensor, w3: torch.Tensor, use_nibble_pack: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n2 = w3.size(0)
    q = torch.empty(
        [m, n2 // 2 if use_nibble_pack else n2], dtype=torch.uint8, device=x.device
    )
    sf = torch.empty([m, n2 // 8], dtype=torch.float32, device=x.device)
    for tile_m, tile_n2 in hl.tile([m, n2], block_size=[None, 8]):
        ae = hl.zeros([tile_m, tile_n2], dtype=torch.float32)
        ao = hl.zeros([tile_m, tile_n2], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            ae = torch.addmm(ae, xa, w3[tile_n2, 0, tile_k].T)
            ao = torch.addmm(ao, xa, w3[tile_n2, 1, tile_k].T)
        amax = torch.maximum(torch.amax(torch.abs(ae), 1), torch.amax(torch.abs(ao), 1))
        sf[tile_m, tile_n2.id] = amax
        ce = (ae > 0.0).to(torch.int32)
        co = (ao > 0.0).to(torch.int32)
        if use_nibble_pack:
            shift = (hl.arange(0, 2) * 4).to(torch.int32)
            packed = (
                ce.reshape([tile_m, tile_n2.block_size // 2, 2]) << shift[None, None, :]
            ).sum(-1)
            q[
                tile_m,
                tile_n2.begin // 2 + hl.arange(0, tile_n2.block_size // 2),
            ] = packed.to(torch.uint8)
        else:
            q[tile_m, tile_n2] = (ce | (co << 4)).to(torch.uint8)
    return q, sf


def _e2m1_code_cpu(
    v: torch.Tensor, t0: hl.constexpr, cast_terms: hl.constexpr
) -> torch.Tensor:
    a = torch.abs(v)
    if cast_terms:
        c = (a > t0).to(torch.int32)
        c = c + (a >= 0.75).to(torch.int32)
        c = c + (a > 1.25).to(torch.int32)
        c = c + (a >= 1.75).to(torch.int32)
        c = c + (a > 2.5).to(torch.int32)
        c = c + (a >= 3.5).to(torch.int32)
        c = c + (a > 5.0).to(torch.int32)
    else:
        c = (
            (a > t0)
            + (a >= 0.75)
            + (a > 1.25)
            + (a >= 1.75)
            + (a > 2.5)
            + (a >= 3.5)
            + (a > 5.0)
        ).to(torch.int32)
    sign = ((v < 0.0) & (c > 0)).to(torch.int32) << 3
    return c | sign


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _paired_e2m1_peephole_cpu(
    x: torch.Tensor,
    w3: torch.Tensor,
    t0: hl.constexpr,
    cast_terms: hl.constexpr,
    use_where: hl.constexpr = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n2 = w3.size(0)
    q = torch.empty([m, n2], dtype=torch.uint8, device=x.device)
    sf = torch.empty([m, n2 // 8], dtype=torch.float32, device=x.device)
    for tile_m, tile_n2 in hl.tile([m, n2], block_size=[None, 8]):
        ae = hl.zeros([tile_m, tile_n2], dtype=torch.float32)
        ao = hl.zeros([tile_m, tile_n2], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            ae = torch.addmm(ae, xa, w3[tile_n2, 0, tile_k].T)
            ao = torch.addmm(ao, xa, w3[tile_n2, 1, tile_k].T)
        amax = torch.maximum(torch.amax(torch.abs(ae), 1), torch.amax(torch.abs(ao), 1))
        r = torch.where(amax > 0.0, 6.0 / amax, 0.0)
        sf[tile_m, tile_n2.id] = amax / 6.0
        if use_where:
            ve = torch.where((amax > 0.0)[:, None], ae * r[:, None], 0.0)
            vo = torch.where((amax > 0.0)[:, None], ao * r[:, None], 0.0)
        else:
            ve = ae * r[:, None]
            vo = ao * r[:, None]
        ce = _e2m1_code_cpu(ve, t0, cast_terms)
        co = _e2m1_code_cpu(vo, t0, cast_terms)
        q[tile_m, tile_n2] = (ce | (co << 4)).to(torch.uint8)
    return q, sf


def test_case2c_slot_fallback_per_strip_overalloc_nibble_refusal_and_2cta_normalize() -> (
    None
):
    """Verify (1) Case 2c falls back to slot-slice operand for non-subgroup
    pinned-16 kernels, (2) per_strip_128 derives strip_count strictly from
    tf.logical_size even with over-allocated partial buffers, (3) paired
    subgroup + nibble-pack is declined (while the same kernel with a plain
    half-width packed store is admitted), and (4) normalize(_fix_invalid=True)
    preserves 2-CTA BM=256xBN=256 seeds on widened per_strip_128 kernels."""
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        w3 = torch.empty((256, 2, 256), dtype=torch.bfloat16)

        # 1. Pinned-16 SwiGLU over interleaved [N, 2, K] has no subgroup staged
        #    epilogue: Case 2c must fall back to the slot-slice operand cleanly.
        bk_sw = _pinned16_slot_swiglu_cpu._bind_isolated((x, w3))
        assert bk_sw.config_spec.tcgen05.search_enabled
        assert bk_sw.config_spec.tcgen05.dual_b_count == 2

        # 2. Over-allocated [2048, 32] partials on N=2048 (logical 16 strips of
        #    128) at BN=256 (factor 2): must still use strip_count=2 (128-col
        #    strips), NOT 4 strips inferred from buffer width 32. Also verify
        #    normalize keeps the 2-CTA BM=256xBN=256 seed intact.
        x_big = torch.empty((2048, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 2048), dtype=torch.bfloat16)
        pmax_wide = torch.empty((2048, 32), dtype=torch.float32)
        psum_wide = torch.empty((2048, 32), dtype=torch.float32)
        bk_lse = _lse_per_strip128_overalloc_cpu._bind_isolated(
            (x_big, wt, pmax_wide, psum_wide)
        )
        tf_lse = bk_lse.config_spec.tcgen05.tile_factor
        assert tf_lse is not None and tf_lse.mode == "per_strip_128"
        seed0 = copy.deepcopy(dict(bk_lse.config_spec.compiler_seed_configs[0].config))
        bk_lse.config_spec.normalize(seed0, _fix_invalid=True)
        assert seed0["tcgen05_cta_group"] == "two"
        assert seed0["tcgen05_cluster_m"] == 2
        assert seed0["tcgen05_tile_factor"] == 2
        code_lse = bk_lse.to_code(bk_lse.config_spec.normalized_config(seed0))
        assert "for _st_strip in cutlass.range_constexpr(2):" in code_lse
        assert "// cutlass.Int32(128)" in code_lse
        assert "for _st_strip in cutlass.range_constexpr(4):" not in code_lse

        # 3. Paired even/odd subgroup with a half-width packed store is admitted,
        #    while adding a recognized left-shift nibble-pack store is declined
        #    by the paired-subgroup nibble-pack guard.
        bk_ok = _paired_subgroup_store_kind_cpu._bind_isolated((x, w3, False))
        assert bk_ok.config_spec.tcgen05.staged_epilogue
        bk_np = _paired_subgroup_store_kind_cpu._bind_isolated((x, w3, True))
        assert not bk_np.config_spec.tcgen05.staged_epilogue

        # 4. Non-widened staged epilogue with pinned N=128 (N=384, not a multiple
        #    of 256 so tile_factor is None) also enables paired-pipeline search
        #    and normalizes/compiles a 2-CTA BM=256xBN=128 seed cleanly.
        wt384 = torch.empty((256, 384), dtype=torch.bfloat16)
        pm3 = torch.empty((2048, 3), dtype=torch.float32)
        ps3 = torch.empty((2048, 3), dtype=torch.float32)
        bk_384 = _lse_per_strip128_overalloc_cpu._bind_isolated(
            (x_big, wt384, pm3, ps3)
        )
        assert bk_384.config_spec.tcgen05.tile_factor is None
        assert bk_384.config_spec.tcgen05.staged_epilogue
        assert tc_surface.paired_pipeline_search_enabled(bk_384.config_spec.tcgen05)
        s384 = copy.deepcopy(dict(bk_384.config_spec.compiler_seed_configs[0].config))
        bk_384.config_spec.normalize(s384, _fix_invalid=True)
        assert s384["tcgen05_cta_group"] == "two"
        assert s384["tcgen05_cluster_m"] == 2
        assert "block_idx_in_cluster" in bk_384.to_code(
            bk_384.config_spec.normalized_config(s384)
        )

        # 5. Exact IEEE-RNE FP4 E2M1 paired subgroup packing lowers to Blackwell
        #    native Float4E2M1FN + d_fp4_storage + vectorized r2s at (128, 64),
        #    while a perturbed threshold or uncast bool-sum falls back to uint8.
        bk_e2m1_ok = _paired_e2m1_peephole_cpu._bind_isolated((x, w3, 0.25, True))
        code_e2m1 = bk_e2m1_ok.to_code(bk_e2m1_ok.config_spec.compiler_seed_configs[0])
        assert "Float4E2M1FN" in code_e2m1
        assert "d_fp4_storage" in code_e2m1
        assert "tcgen05_st_r2s" in code_e2m1
        assert "(128, 64)" in code_e2m1

        for bad_t0, bad_cast, bad_where in (
            (0.26, True, False),
            (0.25, False, False),
            (0.25, True, True),
        ):
            bk_e2m1_bad = _paired_e2m1_peephole_cpu._bind_isolated(
                (x, w3, bad_t0, bad_cast, bad_where)
            )
            code_e2m1_fb = bk_e2m1_bad.to_code(
                bk_e2m1_bad.config_spec.compiler_seed_configs[0]
            )
            assert "Float4E2M1FN" not in code_e2m1_fb
            assert "d_fp4_storage" not in code_e2m1_fb


@helion.kernel(static_shapes=True, backend="cute", autotune_effort="none")
def _batched_per_strip_128_clc_cpu(
    q: torch.Tensor, k: torch.Tensor, pmax: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    b, m, kk = q.size()
    n = k.size(2)
    out = torch.empty([b, m, n], dtype=torch.float32, device=q.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n], block_size=[1, None, 128]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = torch.addmm(
                acc, q[tile_b.begin, tile_m, tile_k], k[tile_b.begin, tile_k, tile_n]
            )
        out[tile_b.begin, tile_m, tile_n] = acc
        pmax[tile_b.begin, tile_m, tile_n.id] = torch.amax(acc, 1)
    return out, pmax


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_widened_n_clc_groups_and_ring_depth(dtype: torch.dtype) -> None:
    with gb300_target(), forbid_cuda_work():
        d = 128
        for m, h, k, expand in (
            (8192, 32, 2048, True),
            (8192, 32, 384, True),
            (8192, 32, 320, False),
            (768, 160, 2048, True),
            (256, 160, 2048, True),
        ):
            x = torch.empty(m, k, dtype=dtype)
            w = torch.empty(h, d, k + 8, dtype=dtype)[..., :k]
            scale = torch.empty(d, dtype=dtype)
            out = torch.empty(m, h, d, dtype=dtype)
            bound = _q_proj_qknorm_mhd_cpu._bind_isolated((x, w, scale, out, 1e-6))
            gen = bound.config_spec.create_config_generation()
            options = {
                (tuple(c["block_sizes"]), c["l2_groupings"][0], c["tcgen05_ab_stages"])
                for _, seed in gen.seed_flat_config_pairs()
                if (c := seed.config).get("tcgen05_tile_factor") == 2
                and c["tcgen05_persistence_model"] == "clc_persistent"
                and c.get("tcgen05_fallback_cluster")
            }
            expected = {((256, 64), 1, 6)}
            if k % 128 == 0:
                expected.add(((256, 128), 1, 3))
            if expand:
                expected.add(((256, 64), 1, 5))
                if m > 256:
                    expected.add(((256, 64), 2, 5))
            assert options == expected


def test_batched_per_strip_128_clc_seed_and_repair_codegen() -> None:
    """Batched 32-bit per_strip_128 tile-factor kernels emit and preserve a
    clc_persistent + role_local_with_scheduler + epi_subtile_n=16 2-CTA seed
    through repair normalization and render CLC + 128-col partial stores."""
    with gb300_target(), forbid_cuda_work():
        q = torch.empty((32, 512, 128), dtype=torch.bfloat16)
        k = torch.empty((32, 128, 512), dtype=torch.bfloat16)
        pm = torch.empty((32, 512, 4), dtype=torch.float32)
        bk = _batched_per_strip_128_clc_cpu._bind_isolated((q, k, pm))
        clc_seeds = [
            s
            for s in bk.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert clc_seeds
        norm = dict(clc_seeds[0].config)
        bk.config_spec.normalize(norm, _fix_invalid=True)
        assert norm["tcgen05_tile_factor"] == 2
        assert norm["tcgen05_cluster_m"] == 2
        assert norm["pid_type"] == "persistent_interleaved"
        assert norm["tcgen05_persistence_model"] == "clc_persistent"
        assert norm["tcgen05_strategy"] == "role_local_with_scheduler"
        assert norm["tcgen05_epi_subtile_n"] == 16

        # Non-256x256 cta_group="auto" CLC sample must demote cluster_m -> 1.
        small = dict(clc_seeds[0].config)
        small["block_sizes"] = [128, 64]
        bk.config_spec.normalize(small, _fix_invalid=True)
        assert small["tcgen05_cluster_m"] == 1

        code = bk.to_code(bk.config_spec.normalized_config(norm))
        assert "clc_response" in code
        assert "tcgen05_red_hi" in code
        assert "stg_v2_f32" in code

        # 2-D subgroup tile_factor allows BN=64 (factor 2 for G=32) and emits
        # 2x2 cluster_n=2 acc_stages=2 clc_persistent seeds for 1-byte outputs.
        xm = torch.empty((4096, 1024), dtype=torch.bfloat16)
        wm = torch.empty((1024, 4096), dtype=torch.bfloat16)
        bm = torch.empty((4096,), dtype=torch.bfloat16)
        bk_mx = _mxfp8_narrow_cpu._bind_isolated((xm, wm, bm))
        tf_mx = bk_mx.config_spec.tcgen05.tile_factor
        assert tf_mx is not None and 2 in tf_mx.allowed_factors
        cn2_clc = [
            s
            for s in bk_mx.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_persistence_model") == "clc_persistent"
            and s.config.get("tcgen05_cluster_n") == 2
            and s.config.get("block_sizes") == [256, 128]
        ]
        assert cn2_clc
        norm_mx = dict(cn2_clc[0].config)
        bk_mx.config_spec.normalize(norm_mx, _fix_invalid=True)
        assert norm_mx["tcgen05_persistence_model"] == "clc_persistent"
        assert norm_mx["tcgen05_cluster_n"] == 2
        assert norm_mx["tcgen05_acc_stages"] == 2
        code_mx_clc = bk_mx.to_code(bk_mx.config_spec.normalized_config(norm_mx))
        assert "clc_response" in code_mx_clc
        assert "tcgen05_st_sf_ptr" in code_mx_clc

        # Verify BN=64 (tf=2) renders cleanly for small-M M=128 MXFP8 with
        # scalar sf stores (2 bytes/tile -> no Uint32 coalescing).
        xm128 = torch.empty((128, 1024), dtype=torch.bfloat16)
        bk_mx128 = _mxfp8_narrow_cpu._bind_isolated((xm128, wm, bm))
        bn64_seeds = [
            s
            for s in bk_mx128.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_tile_factor") == 2
        ]
        assert bn64_seeds
        code_bn64 = bk_mx128.to_code(bn64_seeds[0])
        assert "(128, 64)" in code_bn64
        assert "sf[tcgen05_st_row," in code_bn64
        assert "tcgen05_st_sf_ptr" not in code_bn64


@pytest.mark.parametrize("m", [768, 1024])
def test_grouped_cluster_with_n_first(m: int) -> None:
    with gb300_target(), forbid_cuda_work():
        h, d, k = 160, 128, 2048
        x = torch.empty(m, k, dtype=torch.bfloat16)
        w = torch.empty(h, d, k, dtype=x.dtype)
        nw = torch.empty(d, dtype=x.dtype)
        out = torch.empty(m, h, d, dtype=x.dtype)
        bound = _q_proj_qknorm_mhd_cpu._bind_isolated((x, w, nw, out, 1e-6))
        gen = bound.config_spec.create_config_generation()
        seed = next(
            c.config
            for _, c in gen.seed_flat_config_pairs()
            if c.config.get("tcgen05_fallback_cluster")
            and c.config.get("tcgen05_tile_factor") == 2
            and c.config.get("tcgen05_persistence_model") == "clc_persistent"
            and c.config["block_sizes"] == [256, 64]
        )
        grouped = {**seed, "l2_groupings": [2]}
        config = bound.config_spec.normalized_config(grouped)
        assert config.config["l2_groupings"] == [2]
        code = bound.to_code(config)
        assert "group_size_m = 2" in code
        if m == 768:
            assert "num_pid_in_group = 2 * num_pid_n" in code
            assert "cluster_box_pid" not in code
        else:
            assert "num_pid_in_group = 2 * num_cluster_box_n" in code

        # 162 strips make 81 N tiles. The scheduler itself needs
        # whole N pairs even when the grouped decode runs N first.
        w_odd = torch.empty(h + 2, d, k, dtype=x.dtype)
        out_odd = torch.empty(m, h + 2, d, dtype=x.dtype)
        odd = _q_proj_qknorm_mhd_cpu._bind_isolated((x, w_odd, nw, out_odd, 1e-6))
        with pytest.raises(exc.InvalidConfig, match="pairs N tiles"):
            odd.config_spec.normalized_config(grouped)
        repaired = helion.Config.from_dict(copy.deepcopy(grouped))
        odd.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired.config["tcgen05_cluster_n"] == 1
