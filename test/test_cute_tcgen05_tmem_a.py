"""CPU codegen, SMEM/seed/guard, and SM100 GPU parity tests for Blackwell
TMEM-A (``tcgen05_a_source='tmem'`` / TS MMA) on unified operand-A prologues
(``tcgen05/tmem_a_xform.py``)."""

from __future__ import annotations

import ast
import re
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.tcgen05_config import smem as tc_smem
from helion._compiler.cute.tcgen05_config import surface as tc_surface
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_operand_prologue_kernels import k_grp_kn_b
from helion._testing.cute_operand_prologue_kernels import k_grp_nk_b
from helion._testing.cute_operand_prologue_kernels import k_i4_custom_b
from helion._testing.cute_operand_prologue_kernels import k_i4sym_b
from helion._testing.cute_operand_prologue_kernels import k_i4zp_b
import helion.language as hl
from helion.runtime.cute.host_wrappers.tcgen05 import HostWrapperContext
from helion.runtime.cute.host_wrappers.tcgen05 import emit_ab_tma
from helion.runtime.cute.plan_facts import tcgen05_static_tensor_maps

pytestmark = pytest.mark.cpu_only

_EPS = 1e-5


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_swiglu_mm(
    a_gate: torch.Tensor, a_up: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = a_gate.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=a_gate.dtype, device=a_gate.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            g_f = a_gate[tm, tk].to(torch.float32)
            u_f = a_up[tm, tk].to(torch.float32)
            act = (g_f * torch.sigmoid(g_f) * u_f).to(a_gate.dtype)
            acc = torch.addmm(acc, act, wt[tk, tn])
        out[tm, tn] = acc.to(a_gate.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_mnvec_hoisted_mm(
    x: torch.Tensor, row_var: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        rstd = torch.rsqrt(row_var[tm] + 1e-5)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xf = x[tm, tk].to(torch.float32)
            xg = (xf * rstd[:, None] * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, xg, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_kvec_scale_mm(
    x: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            xf = x[tm, tk].to(torch.float32)
            xg = (xf * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, xg, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_residual_kvec_mm(
    x: torch.Tensor, res: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            h = x[tm, tk].to(torch.float32) + res[tm, tk].to(torch.float32)
            hg = (h * g[tk].to(torch.float32)[None, :]).to(x.dtype)
            acc = torch.addmm(acc, hg, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_b_prologue_mm(
    x: torch.Tensor, b_raw: torch.Tensor, b_scale: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = b_raw.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            bs = (b_raw[tk, tn].to(torch.float32) * b_scale[tn][None, :]).to(x.dtype)
            acc = torch.addmm(acc, x[tm, tk], bs)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_scaled_rows_plus_residual(
    x: torch.Tensor, s: torch.Tensor, wt: torch.Tensor, h: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=h.dtype, device=h.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            scaled = x[tm, tk].to(torch.float32) * s[tm].to(torch.float32)[:, None]
            acc = torch.addmm(acc, scaled.to(x.dtype), wt[tk, tn])
        out[tm, tn] = (acc + h[tm, tn]).to(h.dtype)
    return out


def test_tmem_a_ring_loads_the_residual_in_reading_order() -> None:
    # Two accumulators of 256 columns overlap beside A in TMEM, so the epilogue
    # reads the subtiles of every other tile backwards. The ring loaded h
    # forwards, and the kernel waited for a subtile that nobody had loaded.
    bf = torch.bfloat16
    args = (
        torch.empty(4096, 1024, dtype=bf),
        torch.empty(4096, dtype=bf),
        torch.empty(1024, 2048, dtype=bf),
        torch.empty(4096, 2048, dtype=bf),
    )
    with gb300_target():
        bound = cpu_bind(_tmem_scaled_rows_plus_residual, args)
        seeds = bound.config_spec.compiler_seed_configs
        seed = next(
            seed
            for seed in seeds
            if seed.config.get("tcgen05_a_source") == "tmem"
            and seed.config.get("tcgen05_aux_load_mode") == "epi_tma"
        )
        code = bound.to_code(seed)
    read = re.findall(r"_tcgen05_subtile = (.+)", code)
    more = re.findall(r"if (.+) < tcgen05_subtile_count:", code)
    loads = re.findall(r"tma_gmem_part_0\[None, (.+?)\], tcgen05_aux_tma_smem", code)
    assert len(read) == len(more) == 1
    first, refill, following = loads

    def value(source: str, tile: int, position: int) -> int:
        names = {
            "cutlass": SimpleNamespace(Int32=int),
            "min": min,
            "tcgen05_subtile_count": 8,
            "tcgen05_acc_consumer_state": SimpleNamespace(phase=tile % 2),
            "_tcgen05_ord": position,
            "_tcgen05_aux_prefetch": position,
        }
        return eval(source, names)

    issued = [(0, value(first, 0, position)) for position in range(2)]
    used = 0
    for tile in range(3):
        for position in range(8):
            # The load that this subtile waits for is on its way.
            subtile = value(read[0], tile, position)
            assert issued[used : used + 1] == [(tile, subtile)]
            used += 1
            if value(more[0], tile, position) < 8:
                issued.append((tile, value(refill, tile, position)))
            elif tile < 2:
                issued.append((tile + 1, value(following, tile, position)))
    assert len(issued) == used


def test_tmem_a_codegen_seeds_kvec_and_guards() -> None:
    """Verify TMEM-A CPU codegen (TS MMA, a_pipe/t_pipe, overlapping TMEM
    accumulators at bn=256, hardware cluster_n=2 multicast, TMA-staged bf16
    k_vec vs GMEM fp32 k_vec, warpgroup-uniform setmaxregister_decrease, seed
    placement/exclusion for B-prologues, and negative guards)."""
    bf = torch.bfloat16
    x = torch.empty(512, 512, dtype=bf)
    res = torch.empty(512, 512, dtype=bf)
    g_bf = torch.empty(512, dtype=bf)
    g_f32 = torch.empty(512, dtype=torch.float32)
    row_var = torch.empty(512, dtype=torch.float32)
    wt = torch.empty(512, 512, dtype=bf).T

    with gb300_target():
        # 1. K-vec scaled A-prologue with aligned bf16 k_vec -> a_prologue_k_vec_count == 1
        # and TMEM-A seeds appear right after top-2 SMEM seeds (default stays "smem").
        b_rms = cpu_bind(_tmem_kvec_scale_mm, (x, g_bf, wt))
        st = b_rms.config_spec.tcgen05
        assert st.a_prologue_k_vec_count == 1
        assert st.pipeline_smem_facts is not None
        assert st.pipeline_smem_facts.a_prologue_k_vec_count == 1
        seeds = b_rms.config_spec.compiler_seed_configs
        assert seeds[0].config.get("tcgen05_a_source", "smem") == "smem"
        tmem_seeds = [s for s in seeds if s.config.get("tcgen05_a_source") == "tmem"]
        assert tmem_seeds, "expected TMEM-A seeds for 512x512x512 bf16 K-vec A-prologue"
        # Every TMEM-A seed has power-of-two bn (never 192).
        for s in tmem_seeds:
            assert s.config["block_sizes"][1] in (64, 128, 256)
            assert s.config["tcgen05_prologue_xform_warps"] == 4

        # Render 256x256x64 TMEM-A (overlapping accumulators + TMA-staged k_vec +
        # cluster_n=2 multicast + warpgroup-uniform setmaxregister_decrease).
        tmem_cn2 = next(
            s
            for s in tmem_seeds
            if s.config["tcgen05_cluster_n"] == 2 and s.config["block_sizes"][1] == 256
        )
        src_cn2 = b_rms.to_code(tmem_cn2)
        assert "OperandSource.TMEM" in src_cn2
        assert "PipelineTmaAsync.create" in src_cn2
        assert "PipelineAsyncUmma.create" in src_cn2
        assert "'a_source_tmem': True" in src_cn2
        assert "mcast_mask=tcgen05_a_mcast_mask" in src_cn2
        assert "mcast_mode_mn=(0, 1)" in src_cn2
        assert "smem_a_kv_0" in src_cn2
        assert "'prologue_a_kvecs':" in src_cn2
        assert "_tcgen05_ord" in src_cn2
        assert "setmaxregister_decrease(" in src_cn2
        assert "shuffle_sync_bfly" not in src_cn2

        # 2. FP32 k_vec prices a_prologue_k_vec_count == 0 and uses GMEM fallback.
        b_f32 = cpu_bind(_tmem_kvec_scale_mm, (x, g_f32, wt))
        assert b_f32.config_spec.tcgen05.a_prologue_k_vec_count == 0
        assert b_f32.config_spec.tcgen05.pipeline_smem_facts is not None
        assert b_f32.config_spec.tcgen05.pipeline_smem_facts.a_prologue_k_vec_count == 0
        tmem_f32 = next(
            s
            for s in b_f32.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
        )
        src_f32 = b_f32.to_code(tmem_f32)
        assert "OperandSource.TMEM" in src_f32
        assert "smem_a_kv_0" not in src_f32
        assert "_ta_rKV1d0_g" in src_f32

        # 3. Pure SwiGLU + hoisted mn_vecs + 1-CTA (bm=128) TMEM-A codegen.
        b_mn = cpu_bind(_tmem_mnvec_hoisted_mm, (x, row_var, g_bf, wt))
        tmem_mn = next(
            s
            for s in b_mn.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
        )
        src_mn = b_mn.to_code(tmem_mn)
        assert "OperandSource.TMEM" in src_mn
        assert "_ta_mv0" in src_mn

        # 4. B-prologue must NEVER offer tcgen05_a_source or emit TMEM-A seeds.
        b_pro = cpu_bind(_tmem_b_prologue_mm, (x, wt, g_f32))
        assert all(
            s.config.get("tcgen05_a_source", "smem") != "tmem"
            for s in b_pro.config_spec.compiler_seed_configs
        )
        cfg_bad = dict(b_pro.config_spec.compiler_seed_configs[0].config)
        cfg_bad["tcgen05_a_source"] = "tmem"
        with pytest.raises(helion.exc.InvalidConfig):
            b_pro.config_spec.normalize(dict(cfg_bad), _fix_invalid=False)
        b_pro.config_spec.normalize(cfg_bad, _fix_invalid=True)
        assert cfg_bad["tcgen05_a_source"] == "smem"

        # 5. Residual shared side_2d + TMA k_vec under TMEM-A CLC persistent.
        b_res = cpu_bind(_tmem_residual_kvec_mm, (x, res, g_bf, wt))
        tmem_clc = next(
            s
            for s in b_res.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
            and s.config.get("tcgen05_persistence_model") == "clc_persistent"
        )
        src_clc = b_res.to_code(tmem_clc)
        assert "OperandSource.TMEM" in src_clc
        # Verify scheduler warp (warp 6) executes setmaxregister_decrease on
        # ALL CTAs of the 2-CTA cluster (outside the block_idx_in_cluster == 0 gate).
        clc_tree = ast.parse(src_clc)
        sched_if = next(
            node
            for node in ast.walk(clc_tree)
            if isinstance(node, ast.If)
            and ast.unparse(node.test)
            == "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(6)"
        )
        assert isinstance(sched_if.body[0], ast.Expr)
        assert "setmaxregister_decrease(" in ast.unparse(sched_if.body[0])
        assert any(
            isinstance(s, ast.If) and "block_idx_in_cluster()" in ast.unparse(s.test)
            for s in sched_if.body[1:]
        )

        # 6. Host wrapper & launch-time TensorMap validation for TMEM-A multicast + k_vecs.
        ab_plan = {
            "kind": "tcgen05_ab_tma",
            "bm": 256,
            "bn": 256,
            "bk": 64,
            "cluster_m": 2,
            "cluster_n": 2,
            "ab_stage_count": 5,
            "input_dtype": "cutlass.BFloat16",
            "acc_dtype": "cutlass.Float32",
            "m_size": 512,
            "n_size": 512,
            "k_total_size": 512,
            "kernel_args": [
                "tma_atom_a",
                "tma_tensor_a",
                "tma_atom_b",
                "tma_tensor_b",
                "tma_atom_a_kv_0",
                "tma_tensor_a_kv_0",
            ],
            "b_k_major": True,
            "prologue_side": "A",
            "prologue_raw_mode": "inplace",
            "prologue_raw_major": "k",
            "prologue_raw_dtype": "cutlass.BFloat16",
            "prologue_raw_tma_order": None,
            "prologue_is_packed_int4": False,
            "prologue_coop_n": 1,
            "a_source_tmem": True,
            "prologue_a_kvecs": [
                {
                    "atom_name": "tma_atom_a_kv_0",
                    "tensor_name": "tma_tensor_a_kv_0",
                    "arg_idx": 2,
                }
            ],
            "lhs_idx": 0,
            "rhs_idx": 1,
            "prologue_raw_arg_idx": 0,
        }
        ctx = HostWrapperContext(
            body=[],
            call_args=[],
            plan=ab_plan,
            num_sm=148,
            schema_key=None,
            device=None,
            descriptors=None,
        )
        emit_ab_tma(ctx, ab_plan)
        wrapper_src = "\n".join(ctx.body)
        assert "OperandSource.TMEM" in wrapper_src
        assert "CopyBulkTensorTileG2SMulticastOp" in wrapper_src
        assert "stride=(1, 64)" in wrapper_src
        tmaps = tcgen05_static_tensor_maps(ab_plan)
        assert any(m.index == 2 and m.rank == 1 and m.contiguous == 0 for m in tmaps)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_kvec_and_residual_sm100_parity() -> None:
    """Verify live SM100 GPU parity for TMEM-A K-vector and residual prologues:
    - overlapping TMEM accumulators (bn=256, acc_overlap=128) + TMA-staged bf16 k_vec
      at both cluster_n=1 and cluster_n=2 hardware TMA multicast
    - residual shared side_2d + TMA k_vec under CLC persistent
    - FP32 non-staged k_vec GMEM fallback
    - launch-time TensorMap refusal of strided/misaligned k_vec."""
    torch.manual_seed(0)
    bf = torch.bfloat16
    m, k, n = 512, 512, 512
    x = torch.randn(m, k, device=DEVICE, dtype=bf) * 0.25
    res = torch.randn(m, k, device=DEVICE, dtype=bf) * 0.25
    g_bf = torch.randn(k, device=DEVICE, dtype=bf) * 0.5 + 1.0
    g_f32 = g_bf.float().contiguous()
    wt = (torch.randn(n, k, device=DEVICE, dtype=bf) * 0.25).t()

    xf = x.float()
    ref_reord_bf = ((xf * g_bf.float()[None, :]).to(bf).float() @ wt.float()).to(bf)
    ref_reord_f32 = ((xf * g_f32[None, :]).to(bf).float() @ wt.float()).to(bf)

    # 1. K-vec A-prologue TMEM-A: bn=256 overlapping acc at cn=1 and cn=2
    b_rms = _tmem_kvec_scale_mm.bind((x, g_bf, wt))
    tmem_seeds = [
        s
        for s in b_rms.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
    ]
    cn1_seed = next(
        s
        for s in tmem_seeds
        if s.config["tcgen05_cluster_n"] == 1
        and s.config["tcgen05_persistence_model"] == "static_persistent"
    )
    cn2_seed = next(
        s
        for s in tmem_seeds
        if s.config["tcgen05_cluster_n"] == 2
        and s.config["tcgen05_persistence_model"] == "static_persistent"
    )
    fn_cn1 = b_rms.compile_config(cn1_seed)
    torch.testing.assert_close(fn_cn1(x, g_bf, wt), ref_reord_bf, atol=1e-1, rtol=2e-2)
    fn_cn2 = b_rms.compile_config(cn2_seed)
    torch.testing.assert_close(fn_cn2(x, g_bf, wt), ref_reord_bf, atol=1e-1, rtol=2e-2)

    # Launch-time TensorMap validation refuses a strided/misaligned k_vec.
    g_strided = torch.randn(k * 2, device=DEVICE, dtype=bf)[::2]
    g_unaligned = torch.randn(k + 1, device=DEVICE, dtype=bf)[1:]
    with pytest.raises((ValueError, RuntimeError, helion.exc.BackendUnsupported)):
        fn_cn1(x, g_strided, wt)
    with pytest.raises((ValueError, RuntimeError, helion.exc.BackendUnsupported)):
        fn_cn1(x, g_unaligned, wt)

    # 2. FP32 non-staged k_vec fallback on TMEM-A
    b_f32 = _tmem_kvec_scale_mm.bind((x, g_f32, wt))
    f32_seed = next(
        s
        for s in b_f32.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
    )
    torch.testing.assert_close(
        b_f32.compile_config(f32_seed)(x, g_f32, wt),
        ref_reord_f32,
        atol=1e-1,
        rtol=2e-2,
    )

    # 3. Residual shared side_2d + TMA k_vec under TMEM-A CLC persistent
    h = xf + res.float()
    ref_res_out = ((h * g_bf.float()[None, :]).to(bf).float() @ wt.float()).to(bf)
    b_res = _tmem_residual_kvec_mm.bind((x, res, g_bf, wt))
    clc_seed = next(
        s
        for s in b_res.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
        and s.config.get("tcgen05_persistence_model") == "clc_persistent"
    )
    out_res = b_res.compile_config(clc_seed)(x, res, g_bf, wt)
    torch.testing.assert_close(out_res, ref_res_out, atol=1e-1, rtol=2e-2)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize("shape", [(512, 64, 512), (8192, 64, 4096)])
def test_tmem_a_ring_sm100_parity(shape: tuple[int, int, int]) -> None:
    # One tile of 256 x 256 per pair of CTAs, and six or seven.
    m, k, n = shape
    bf = torch.bfloat16
    torch.manual_seed(0)
    x, s, wt = (
        torch.randint(-1, 2, size, device=DEVICE).to(bf)
        for size in ((m, k), (m,), (k, n))
    )
    h = torch.randint(-3, 4, (m, n), device=DEVICE).float()
    bound = _tmem_scaled_rows_plus_residual.bind((x, s, wt, h))
    seed = next(
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_a_source") == "tmem"
        and seed.config["block_sizes"] == [256, 256, 64]
    )
    ring = helion.Config(**{**seed.config, "tcgen05_aux_load_mode": "epi_tma"})
    out = bound.compile_config(ring)(x, s, wt, h)
    assert torch.equal(out, (x.float() * s.float()[:, None]) @ wt.float() + h)


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_prologue_and_1cta_sm100_parity() -> None:
    """Verify live SM100 GPU parity for pure operand-A TMEM-A prologues:
    - SwiGLU 2-CTA (bm=256, bn=128)
    - hoisted mn_vecs + TMA-staged k_vec on both 2-CTA (bm=256) and 1-CTA (bm=128)."""
    torch.manual_seed(2)
    bf = torch.bfloat16
    m, k, n = 512, 512, 512
    a_gate = torch.randn(m, k, device=DEVICE, dtype=bf) * 0.25
    a_up = torch.randn(m, k, device=DEVICE, dtype=bf) * 0.25
    row_var = torch.rand(m, device=DEVICE, dtype=torch.float32) + 0.5
    g = torch.randn(k, device=DEVICE, dtype=bf) * 0.5 + 1.0
    wt = (torch.randn(n, k, device=DEVICE, dtype=bf) * 0.25).t()

    # 1. Pure SwiGLU TMEM-A (bn=128, non-overlapping acc)
    ref_swi = ((F.silu(a_gate.float()) * a_up.float()).to(bf).float() @ wt.float()).to(
        bf
    )
    b_swi = _tmem_swiglu_mm.bind((a_gate, a_up, wt))
    swi_cfg = dict(
        next(
            s
            for s in b_swi.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
        ).config
    )
    swi_cfg["block_sizes"] = [256, 128, 64]
    swi_cfg["tcgen05_cluster_n"] = 1
    b_swi.config_spec.normalize(swi_cfg, _fix_invalid=True)
    assert swi_cfg["tcgen05_a_source"] == "tmem"
    torch.testing.assert_close(
        b_swi.compile_config(helion.Config(**swi_cfg))(a_gate, a_up, wt),
        ref_swi,
        atol=1e-1,
        rtol=2e-2,
    )

    # 2. Hoisted mn_vecs + TMA-staged k_vec on 2-CTA (bm=256) and 1-CTA (bm=128)
    ref_mn = (
        (a_gate.float() * torch.rsqrt(row_var + _EPS)[:, None] * g.float()[None, :])
        .to(bf)
        .float()
        @ wt.float()
    ).to(bf)
    b_mn = _tmem_mnvec_hoisted_mm.bind((a_gate, row_var, g, wt))
    tmem_2c = next(
        s
        for s in b_mn.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
    )
    torch.testing.assert_close(
        b_mn.compile_config(tmem_2c)(a_gate, row_var, g, wt),
        ref_mn,
        atol=1e-1,
        rtol=2e-2,
    )
    cfg_1c = dict(tmem_2c.config)
    cfg_1c["block_sizes"] = [128, 128, 64]
    cfg_1c["tcgen05_cluster_m"] = 1
    cfg_1c["tcgen05_cluster_n"] = 1
    cfg_1c["tcgen05_cta_group"] = "auto"
    cfg_1c["tcgen05_persistence_model"] = "static_persistent"
    cfg_1c["tcgen05_strategy"] = "role_local_monolithic"
    cfg_1c["tcgen05_warp_spec_scheduler_warps"] = 0
    b_mn.config_spec.normalize(cfg_1c, _fix_invalid=True)
    assert cfg_1c["tcgen05_a_source"] == "tmem"
    torch.testing.assert_close(
        b_mn.compile_config(helion.Config(**cfg_1c))(a_gate, row_var, g, wt),
        ref_mn,
        atol=1e-1,
        rtol=2e-2,
    )


@helion.kernel(static_shapes=True)
def _tmem_fp32_cast_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n, _ = w.size()
    out = torch.empty([m, n], dtype=w.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk].to(w.dtype), w[tn, tk].T)
        out[tm, tn] = acc.to(w.dtype)
    return out


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_fp32_tma_cast_gpu() -> None:
    """K-major fp32->bf16 cast prologue via TMA fp32 SMEM -> TMEM-A (including
    2x2 cluster A-multicast) matches eager reference."""
    torch.manual_seed(0)
    x = torch.randn((512, 512), device=DEVICE, dtype=torch.float32) * 0.25
    w = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * 0.25
    ref = x.to(torch.bfloat16) @ w.T
    bound = _tmem_fp32_cast_mm.bind((x, w))
    tmem_seeds = [
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
    ]
    assert tmem_seeds
    cn2_seed = next(
        (s for s in tmem_seeds if s.config.get("tcgen05_cluster_n") == 2),
        tmem_seeds[0],
    )
    torch.testing.assert_close(
        bound.compile_config(cn2_seed)(x, w), ref, atol=5e-2, rtol=2e-2
    )


@helion.kernel(static_shapes=True)
def _tmem_swapped_fp32_weight_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n, _ = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tn, tk].to(x.dtype).T)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True)
def _tmem_mn8_chan_kn(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        sc = s[tn].to(torch.float32)
        for tk in hl.tile(k):
            wt = (w[tk, tn].to(torch.float32) * sc[None, :]).to(x.dtype)
            acc = torch.addmm(acc, x[tm, tk], wt)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True)
def _tmem_k8_id_kn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=w.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk].to(w.dtype), w[tk, tn])
        out[tm, tn] = acc.to(w.dtype)
    return out


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_int8_compact_tma_and_swapped_splitk_gpu() -> None:
    """K-major int8 compact_tma -> TMEM-A (CLC persistent) and swapped fp32
    weight TMEM-A + 1-CTA cluster split-K (M=16 and M=128) match eager."""
    torch.manual_seed(0)
    # 1. int8 compact_tma -> TMEM-A (CLC persistent).
    x8 = torch.randint(-64, 64, (512, 512), device=DEVICE, dtype=torch.int8)
    w8 = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * 0.05
    ref8 = (x8.to(torch.bfloat16).float() @ w8.float()).to(torch.bfloat16)
    b8 = _tmem_k8_id_kn.bind((x8, w8))
    clc_tmem = next(
        s
        for s in b8.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
        and s.config.get("tcgen05_persistence_model") == "clc_persistent"
    )
    torch.testing.assert_close(
        b8.compile_config(clc_tmem)(x8, w8), ref8, atol=1e-1, rtol=2e-2
    )

    # 2. Swapped decode M=16 & B-side widening M=128 fp32 -> TMEM-A + cluster split-K.
    for m_val, n_val, k_val in ((16, 1024, 2048), (128, 1024, 2048)):
        xf = torch.randn((m_val, k_val), device=DEVICE, dtype=torch.bfloat16) * 0.125
        wf = torch.randn((n_val, k_val), device=DEVICE, dtype=torch.float32) * 0.125
        reff = (xf.float() @ wf.to(torch.bfloat16).float().t()).to(torch.bfloat16)
        bf = _tmem_swapped_fp32_weight_mm.bind((xf, wf))
        dc = bf.config_spec.default_config()
        assert dc.config.get("tcgen05_a_source") == "tmem"
        assert dc.config.get("tcgen05_split_k_cluster") is True
        torch.testing.assert_close(
            bf.compile_config(dc)(xf, wf), reff, atol=5e-2, rtol=2e-2
        )


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_2d_vec_orient_mm(
    x: torch.Tensor,
    k_col: torch.Tensor,
    m_row: torch.Tensor,
    wt: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        mv = m_row[:, tm].squeeze(0).to(torch.float32)
        for tk in hl.tile(k):
            kv = k_col[tk, :].squeeze(1).to(torch.float32)
            a = (x[tm, tk].to(torch.float32) * kv[None, :] + mv[:, None]).to(x.dtype)
            acc = torch.addmm(acc, a, wt[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_fp32_kvec_mm(
    x: torch.Tensor, g: torch.Tensor, wt: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=wt.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = (x[tm, tk].to(torch.float32) * g[tk].to(torch.float32)[None, :]).to(
                wt.dtype
            )
            acc = torch.addmm(acc, a, wt[tk, tn])
        out[tm, tn] = acc.to(wt.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_int8_strided_out(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk].to(w.dtype), w[tk, tn])
        out[tm, tn] = acc.to(w.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_plain_bf16_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(
    static_shapes=True,
    backend="cute",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _tmem_swapped_fp32_out(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n, _ = w.size()
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tn, tk].to(x.dtype).T)
        out[tm, tn] = acc.to(x.dtype)
    return out


def test_tmem_a_alignment_2d_vec_kvec_pricing_and_non_tma_store_cpu() -> None:
    """CPU regression coverage for:
    - strided fp32 ldg primary refuses TMEM-A (stays on LDG) while aligned fp32
      ldg TMEM-A registers raw TensorMap validation in tcgen05_static_tensor_maps
    - (K, 1) K-vector and (1, M) MN-vector index by row_major_2d in TMEM-A
    - fp32 ldg + bf16 k_vec keeps a_prologue_k_vec_count == 0 and emits no
      smem_a_kv_* ring (pricing matches codegen)
    - strided-output (non-TMA-store) int8 K-major prologue refuses TMEM-A on
      surface and in normalize()
    - plain bf16 GEMM without a prologue refuses explicit tcgen05_a_source='tmem'
    - swapped M=128 N=16384 K=4096 (sp=1) compiles cleanly with contiguous and
      strided output using the transposed TMA-store legality check."""
    bf = torch.bfloat16
    with gb300_target():
        # 1. Strided fp32 ldg weights (row stride 2049 * 4 = 8196B, not 16B aligned)
        # decline TMEM-A cleanly and stay on SMEM LDG.
        x_dec = torch.empty((16, 2048), dtype=bf)
        w_strided = torch.empty((1024, 2049), dtype=torch.float32)[:, :2048]
        b_strided = cpu_bind(_tmem_swapped_fp32_weight_mm, (x_dec, w_strided))
        assert not b_strided.config_spec.tcgen05.prologue_primary_tma_aligned
        assert "tcgen05_a_source" not in tc_surface.optional_fragments(
            b_strided.config_spec.tcgen05, for_search=True
        )
        dc_s = b_strided.config_spec.default_config()
        assert dc_s.config.get("tcgen05_a_source", "smem") == "smem"
        code_s = b_strided.to_code(dc_s)
        ast.parse(code_s)
        assert "OperandSource.TMEM" not in code_s

        # Aligned fp32 ldg TMEM-A registers raw operand in tcgen05_static_tensor_maps.
        ldg_tmem_plan = {
            "kind": "tcgen05_ab_tma",
            "lhs_idx": 0,
            "rhs_idx": 1,
            "prologue_side": "A",
            "prologue_raw_mode": "ldg",
            "prologue_raw_major": "k",
            "prologue_raw_arg_idx": 0,
            "prologue_is_packed_int4": False,
            "a_source_tmem": True,
        }
        maps = tcgen05_static_tensor_maps(ldg_tmem_plan)
        assert any(m.index == 0 and m.rank == 2 for m in maps)

        # 2. (K, 1) K-vector and (1, M) MN-vector index by row_major_2d.
        x5 = torch.empty((512, 512), dtype=bf)
        k_col = torch.empty((512, 1), dtype=bf)
        m_row = torch.empty((1, 512), dtype=torch.float32)
        wt5 = torch.empty((512, 512), dtype=bf).T
        b_2d = cpu_bind(_tmem_2d_vec_orient_mm, (x5, k_col, m_row, wt5))
        tmem_2d = next(
            s
            for s in b_2d.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
        )
        code_2d = b_2d.to_code(tmem_2d)
        ast.parse(code_2d)
        assert "OperandSource.TMEM" in code_2d
        assert "k_col[None, cutlass.Int32(0)]" in code_2d
        assert "m_row[cutlass.Int32(0), _ta_grow]" in code_2d

        # 3. fp32 ldg + bf16 k_vec: pricing (0) matches codegen (no smem_a_kv_*).
        xf = torch.empty((512, 512), dtype=torch.float32)
        g_bf = torch.empty((512,), dtype=bf)
        b_fkv = cpu_bind(_tmem_fp32_kvec_mm, (xf, g_bf, wt5))
        assert b_fkv.config_spec.tcgen05.a_prologue_k_vec_count == 0
        tmem_fkv = next(
            s
            for s in b_fkv.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
        )
        code_fkv = b_fkv.to_code(tmem_fkv)
        ast.parse(code_fkv)
        assert "OperandSource.TMEM" in code_fkv
        assert "smem_a_kv_" not in code_fkv

        # 4. Non-TMA-store (strided output) int8 K-major prologue refuses TMEM-A.
        x8 = torch.empty((512, 512), dtype=torch.int8)
        w8 = torch.empty((512, 512), dtype=bf)
        out_strided = torch.empty((512, 513), dtype=bf)[:, :512]
        b_sk = cpu_bind(_tmem_int8_strided_out, (x8, w8, out_strided))
        assert b_sk.config_spec.tcgen05.prologue_active
        assert b_sk.config_spec.tcgen05.prologue_raw_mode == "compact_tma"
        assert not b_sk.config_spec.tcgen05.prologue_tma_store_available
        assert "tcgen05_a_source" not in tc_surface.optional_fragments(
            b_sk.config_spec.tcgen05, for_search=True
        )
        bad_sk = dict(b_sk.config_spec.compiler_seed_configs[0].config)
        bad_sk["tcgen05_a_source"] = "tmem"
        with pytest.raises(helion.exc.InvalidConfig):
            b_sk.config_spec.normalize(dict(bad_sk), _fix_invalid=False)

        # 5. Plain bf16 GEMM without a prologue refuses tcgen05_a_source='tmem'.
        b_plain = cpu_bind(_tmem_plain_bf16_mm, (x5, wt5))
        assert not b_plain.config_spec.tcgen05.prologue_active
        bad_plain = dict(b_plain.config_spec.default_config().config)
        bad_plain["tcgen05_a_source"] = "tmem"
        with pytest.raises(helion.exc.InvalidConfig):
            b_plain.config_spec.normalize(dict(bad_plain), _fix_invalid=False)
        b_plain.config_spec.normalize(bad_plain, _fix_invalid=True)
        assert bad_plain["tcgen05_a_source"] == "smem"

        # 6. Swapped M=128, N=16384, K=4096 (sp=1): contiguous & strided output
        # both agree between repair and pipeline planning on transposed TMA store.
        x128 = torch.empty((128, 4096), dtype=bf)
        w16k = torch.empty((16384, 4096), dtype=torch.float32)
        out_ok = torch.empty((128, 16384), dtype=bf)
        b_sw_ok = cpu_bind(_tmem_swapped_fp32_out, (x128, w16k, out_ok))
        assert b_sw_ok.config_spec.tcgen05.swap_ab
        assert b_sw_ok.config_spec.tcgen05.prologue_tma_store_available
        dc_sw_ok = b_sw_ok.config_spec.default_config()
        assert dc_sw_ok.config.get("tcgen05_a_source") == "tmem"
        assert dc_sw_ok.config.get("tcgen05_split_k", 1) == 1
        ast.parse(b_sw_ok.to_code(dc_sw_ok))

        out_bad = torch.empty((128, 16385), dtype=bf)[:, :16384]
        b_sw_bad = cpu_bind(_tmem_swapped_fp32_out, (x128, w16k, out_bad))
        assert b_sw_bad.config_spec.tcgen05.swap_ab
        assert not b_sw_bad.config_spec.tcgen05.prologue_tma_store_available
        dc_sw_bad = b_sw_bad.config_spec.default_config()
        ast.parse(b_sw_bad.to_code(dc_sw_bad))

        # 7. Flat fallback inside _normalize_prologue_config resets
        # tcgen05_a_source='tmem' so fix-then-strict passes.
        b_fb = cpu_bind(_tmem_kvec_scale_mm, (x5, g_bf, wt5))
        assert b_fb.config_spec.tcgen05.prologue_active
        tmem_fb = next(
            s
            for s in b_fb.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_a_source") == "tmem"
        )
        cfg_fb = dict(tmem_fb.config)
        orig_pids = b_fb.config_spec.tcgen05.allowed_pid_types
        b_fb.config_spec.tcgen05.allowed_pid_types = (*orig_pids, "flat")
        try:
            with mock.patch.object(tc_smem, "max_ab_stages_that_fit", return_value=1):
                b_fb.config_spec.normalize(cfg_fb, _fix_invalid=True)
        finally:
            b_fb.config_spec.tcgen05.allowed_pid_types = orig_pids
        assert cfg_fb["pid_type"] == "flat"
        assert cfg_fb.get("tcgen05_a_source", "smem") == "smem"
        b_fb.config_spec.tcgen05.allowed_pid_types = (*orig_pids, "flat")
        try:
            b_fb.config_spec.normalize(dict(cfg_fb), _fix_invalid=False)
        finally:
            b_fb.config_spec.tcgen05.allowed_pid_types = orig_pids


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_2d_vec_and_fp32_tma_validation_gpu() -> None:
    """SM100 GPU parity for (K, 1) K-vector + (1, M) MN-vector TMEM-A and
    launch-time TensorMap refusal of strided fp32 input on fp32 TMEM-A."""
    torch.manual_seed(0)
    bf = torch.bfloat16
    m, k, n = 512, 512, 512
    x = torch.randn((m, k), device=DEVICE, dtype=bf) * 0.25
    k_col = torch.randn((k, 1), device=DEVICE, dtype=bf) * 0.5 + 1.0
    m_row = torch.randn((1, m), device=DEVICE, dtype=torch.float32) * 0.25
    wt = (torch.randn((n, k), device=DEVICE, dtype=bf) * 0.25).t()
    ref = ((x.float() * k_col.t().float() + m_row.t()).to(bf).float() @ wt.float()).to(
        bf
    )
    b_2d = _tmem_2d_vec_orient_mm.bind((x, k_col, m_row, wt))
    tmem_seed = next(
        s
        for s in b_2d.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
    )
    torch.testing.assert_close(
        b_2d.compile_config(tmem_seed)(x, k_col, m_row, wt), ref, atol=1e-1, rtol=2e-2
    )

    # Launch-time TensorMap validation refuses a strided fp32 tensor on fp32 TMEM-A.
    xf = torch.randn((m, k), device=DEVICE, dtype=torch.float32) * 0.25
    wf = torch.randn((k, n), device=DEVICE, dtype=bf) * 0.25
    bf_k = _tmem_fp32_cast_mm.bind((xf, wf))
    f_seed = next(
        s
        for s in bf_k.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
    )
    fn_f = bf_k.compile_config(f_seed)
    xf_strided = torch.randn((m, k + 1), device=DEVICE, dtype=torch.float32)[:, :k]
    with pytest.raises((ValueError, RuntimeError, helion.exc.BackendUnsupported)):
        fn_f(xf_strided, wf)


@helion.kernel(static_shapes=True)
def _tmem_mn8_id_kn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=w.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk].to(w.dtype), w[tk, tn])
        out[tm, tn] = acc.to(w.dtype)
    return out


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_mn_major_8bit_trans_gpu() -> None:
    """MN-major 8-bit SW128 TMA -> ldmatrix.m16n16.x2.trans.b8 -> tcgen05.st
    TMEM-A matches eager reference for both 1-CTA decode (M=1/16, bit-exact
    bf16 scale mul, cluster split-K) and 2-CTA 2x2 A-multicast prefill."""
    torch.manual_seed(0)
    # 1. Swapped M=1 decode with per-channel bf16 scale (int8 MN-major weight).
    x = torch.randn((1, 512), device=DEVICE, dtype=torch.bfloat16) * 0.25
    wq = torch.randint(-64, 64, (512, 512), device=DEVICE, dtype=torch.int8)
    sc = torch.randn((512,), device=DEVICE, dtype=torch.bfloat16) * 0.02
    ref_d = x @ (wq.float() * sc.float()[None, :]).to(torch.bfloat16)
    bd = _tmem_mn8_chan_kn.bind((x, wq, sc))
    tmem_d = next(
        s
        for s in bd.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
    )
    torch.testing.assert_close(
        bd.compile_config(tmem_d)(x, wq, sc), ref_d, atol=5e-2, rtol=2e-2
    )
    # 2. 2-CTA 2x2 cluster A-multicast MN-major int8 activation prefill.
    xm = (
        torch.randint(-32, 32, (512, 512), device=DEVICE, dtype=torch.int8)
        .t()
        .contiguous()
        .t()
    )
    wb = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16) * 0.05
    ref_p = xm.to(torch.bfloat16) @ wb
    bp = _tmem_mn8_id_kn.bind((xm, wb))
    tmem_p_seeds = [
        s
        for s in bp.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
    ]
    assert tmem_p_seeds
    cn2_p = next(
        (s for s in tmem_p_seeds if s.config.get("tcgen05_cluster_n") == 2),
        tmem_p_seeds[0],
    )
    torch.testing.assert_close(
        bp.compile_config(cn2_p)(xm, wb), ref_p, atol=5e-2, rtol=2e-2
    )


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_group_scale_rmem_preload_and_prefill_swap_gpu() -> None:
    """Group-scaled int8 (kn & nk, g=128) TMEM-A (MN-major rmem preload +
    shuffle_sync, K-major _cute_i8x16_to_bf16x16 with both L1-direct contiguous
    and rmem-preloaded strided scales), MN-major M=64 decode split-K, and 2-CTA
    swapped B-side widening prefill match eager."""
    torch.manual_seed(0)
    # 1. MN-major i8grp kn decode (M=64, cluster split-K + rmem preload + shuffle_sync)
    #    and 2-CTA swapped prefill (512x512x1024).
    for m_val, n_val, k_val, expect_cm in (
        (64, 1024, 2048, 1),
        (512, 512, 1024, 2),
    ):
        g = 128
        x = torch.randn((m_val, k_val), device=DEVICE, dtype=torch.bfloat16) * 0.25
        w = torch.randint(-64, 64, (k_val, n_val), device=DEVICE, dtype=torch.int8)
        s = torch.randn((k_val // g, n_val), device=DEVICE, dtype=torch.bfloat16) * 0.02
        ref = (
            x.float()
            @ (w.view(k_val // g, g, n_val).float() * s[:, None, :].float())
            .view(k_val, n_val)
            .to(torch.bfloat16)
            .float()
        ).to(torch.bfloat16)
        bk = k_grp_kn_b.bind((x, w, s))
        dc = bk.config_spec.default_config()
        assert dc.config.get("tcgen05_a_source") == "tmem"
        assert dc.config.get("tcgen05_cluster_m") == expect_cm
        torch.testing.assert_close(
            bk.compile_config(dc)(x, w, s), ref, atol=5e-2, rtol=2e-2
        )

    # 2. K-major i8grp nk decode (M=16, _cute_i8x16_to_bf16x16): both contiguous
    #    sk (L1 direct) and strided-group sk (rmem _ta_kgbuf_0 preload).
    m_k, n_k, k_k, g_k = 16, 1024, 2048, 128
    xk = torch.randn((m_k, k_k), device=DEVICE, dtype=torch.bfloat16) * 0.25
    wk = torch.randint(-64, 64, (n_k, k_k), device=DEVICE, dtype=torch.int8)
    sk = torch.randn((n_k, k_k // g_k), device=DEVICE, dtype=torch.bfloat16) * 0.02
    refk = (
        xk.float()
        @ (wk.view(n_k, k_k // g_k, g_k).float() * sk[:, :, None].float())
        .view(n_k, k_k)
        .to(torch.bfloat16)
        .float()
        .t()
    ).to(torch.bfloat16)
    for sk_arg in (sk, sk.t().contiguous().t()):
        bkk = k_grp_nk_b.bind((xk, wk, sk_arg))
        dck = bkk.config_spec.default_config()
        assert dck.config.get("tcgen05_a_source") == "tmem"
        assert dck.config.get("tcgen05_split_k_cluster") is True
        torch.testing.assert_close(
            bkk.compile_config(dck)(xk, wk, sk_arg), refk, atol=5e-2, rtol=2e-2
        )

    # 3. 2-CTA swapped fp32 weight_cast prefill (1024x4096x1024).
    xp = torch.randn((1024, 1024), device=DEVICE, dtype=torch.bfloat16) * 0.125
    wp = torch.randn((4096, 1024), device=DEVICE, dtype=torch.float32) * 0.125
    refp = (xp.float() @ wp.to(torch.bfloat16).float().t()).to(torch.bfloat16)
    bkp = _tmem_swapped_fp32_weight_mm.bind((xp, wp))
    dcp = bkp.config_spec.default_config()
    assert dcp.config.get("tcgen05_cluster_m") == 2
    assert dcp.config.get("tcgen05_a_source") == "tmem"
    torch.testing.assert_close(
        bkp.compile_config(dcp)(xp, wp), refp, atol=5e-2, rtol=2e-2
    )


@helion.kernel(static_shapes=True)
def _tmem_fp8_grp_sq_nk(
    x: torch.Tensor, w: torch.Tensor, s: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n, _ = w.size()
    g = k // s.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k, block_size=g):
            wf = w[tn, tk].to(torch.float32)
            sc = s[tn, tk.id].to(torch.float32)
            wt = (wf * wf * sc[:, None]).to(x.dtype)
            acc = torch.addmm(acc, x[tm, tk], wt.T)
        out[tm, tn] = acc.to(x.dtype)
    return out


def test_tmem_a_fp8_group_scale_and_unaligned_prefill_swap_cpu() -> None:
    """CPU regression coverage for:
    - K-major group-scaled FP8 TMEM-A converts raw e4m3 via _cute_e4m3x16_to_f32x16
      before evaluating FP32 prologue math (wf * wf * sc)
    - unaligned B-side ldg prefill weights (M=1024, N=K=4096) decline prefill
      swap_ab because swapped TMEM-A requires 16-byte primary alignment."""
    bf = torch.bfloat16
    with gb300_target():
        # 1. Group-scaled K-major FP8 -> _cute_e4m3x16_to_f32x16 emitted.
        x_fp8 = torch.empty((16, 2048), dtype=bf)
        w_fp8 = torch.empty((1024, 2048), dtype=torch.float8_e4m3fn)
        s_fp8 = torch.empty((1024, 16), dtype=torch.float32)
        b_fp8 = cpu_bind(_tmem_fp8_grp_sq_nk, (x_fp8, w_fp8, s_fp8))
        dc_fp8 = b_fp8.config_spec.default_config()
        assert dc_fp8.config.get("tcgen05_a_source") == "tmem"
        code_fp8 = b_fp8.to_code(dc_fp8)
        ast.parse(code_fp8)
        assert "_cute_e4m3x16_to_f32x16" in code_fp8

        # 2. Unaligned B-side ldg prefill weights stay unswapped.
        x_pf = torch.empty((1024, 4096), dtype=bf)
        w_unaligned = torch.empty(4096 * 4096 + 1, dtype=torch.float32)[1:].view(
            4096, 4096
        )
        b_un = cpu_bind(_tmem_swapped_fp32_weight_mm, (x_pf, w_unaligned))
        assert not b_un.config_spec.tcgen05.swap_ab


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_mn8_xw8_and_fp8_group_scale_gpu() -> None:
    """SM100 GPU parity for:
    - 8-transform-warp MN-major 8-bit TMEM-A (tcgen05_prologue_xform_warps=8)
    - K-major group-scaled FP8 TMEM-A with FP32 arithmetic (wf * wf * sc)."""
    torch.manual_seed(0)
    bf = torch.bfloat16
    # 1. MN-major 8-bit TMEM-A with 8 transform warps (xw=8).
    x_mn = torch.randn((16, 2048), device=DEVICE, dtype=bf) * 0.1
    w_mn = torch.randint(-64, 64, (2048, 1024), device=DEVICE, dtype=torch.int8)
    s_mn = torch.randn((1024,), device=DEVICE, dtype=bf) * 0.05
    ref_mn = (x_mn.float() @ (w_mn.float() * s_mn.float()[None, :]).to(bf).float()).to(
        bf
    )
    b_mn = _tmem_mn8_chan_kn.bind((x_mn, w_mn, s_mn))
    xw8_seed = next(
        s
        for s in b_mn.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
        and s.config.get("tcgen05_prologue_xform_warps") == 8
    )
    torch.testing.assert_close(
        b_mn.compile_config(xw8_seed)(x_mn, w_mn, s_mn), ref_mn, atol=5e-2, rtol=2e-2
    )

    # 2. Group-scaled K-major FP8 TMEM-A with wf * wf * sc (w=1.625 -> 2.640625).
    x_f = torch.randn((16, 2048), device=DEVICE, dtype=bf) * 0.05
    w_f = torch.full((1024, 2048), 1.625, device=DEVICE, dtype=torch.float8_e4m3fn)
    s_f = torch.ones((1024, 16), device=DEVICE, dtype=torch.float32)
    wf_ref = w_f.float()
    wt_ref = (wf_ref * wf_ref * s_f.repeat_interleave(128, dim=1)).to(bf)
    ref_f = (x_f.float() @ wt_ref.float().t()).to(bf)
    b_f = _tmem_fp8_grp_sq_nk.bind((x_f, w_f, s_f))
    dc_f = b_f.config_spec.default_config()
    assert dc_f.config.get("tcgen05_a_source") == "tmem"
    torch.testing.assert_close(
        b_f.compile_config(dc_f)(x_f, w_f, s_f), ref_f, atol=5e-2, rtol=2e-2
    )

    # 3. K-major FP8 + 1-D K-vector on TMEM-A (verifies nested fragment shape
    # preservation in _cute_e4m3x16_to_f32x16 beside kvec_r_vars).
    x_fkv = (torch.randn((512, 2048), device=DEVICE, dtype=torch.float32) * 0.25).to(
        torch.float8_e4m3fn
    )
    g_fkv = torch.randn((2048,), device=DEVICE, dtype=torch.float32) * 0.5 + 1.0
    wt_fkv = (torch.randn((512, 2048), device=DEVICE, dtype=bf) * 0.1).t()
    ref_fkv = ((x_fkv.float() * g_fkv[None, :]).to(bf).float() @ wt_fkv.float()).to(bf)
    b_fkv = _tmem_fp32_kvec_mm.bind((x_fkv, g_fkv, wt_fkv))
    tmem_fkv = next(
        s
        for s in b_fkv.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_a_source") == "tmem"
    )
    torch.testing.assert_close(
        b_fkv.compile_config(tmem_fkv)(x_fkv, g_fkv, wt_fkv),
        ref_fkv,
        atol=1e-1,
        rtol=2e-2,
    )


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_packed_int4_decode_gpu() -> None:
    """Packed int4 (i4sym, i4zp, and custom nibble DAG) K-major compact_tma
    TMEM-A decode (bk=128 for g=128, bk=64 for g=64, 8-warp ping-pong, s2f6x2
    zero-point) matches eager."""
    torch.manual_seed(0)
    # 1. i4sym decode (M=1 g=128 bk=128 cluster split-K, M=16 g=64 bk=64).
    for m_val, n_val, k_val, g in (
        (1, 1024, 2048, 128),
        (16, 1024, 2048, 64),
    ):
        x = torch.randn((m_val, k_val), device=DEVICE, dtype=torch.bfloat16) * 0.25
        wq = torch.randint(
            0, 256, (n_val, k_val // 2), device=DEVICE, dtype=torch.uint8
        )
        s = torch.randn((n_val, k_val // g), device=DEVICE, dtype=torch.bfloat16) * 0.02
        lo = (wq & 0xF).to(torch.int32) - 8
        hi = (wq >> 4).to(torch.int32) - 8
        w_unp = torch.stack([lo, hi], dim=-1).reshape(n_val, k_val // g, g).float()
        ref = (
            x.float()
            @ (w_unp * s[:, :, None].float())
            .reshape(n_val, k_val)
            .to(torch.bfloat16)
            .float()
            .t()
        ).to(torch.bfloat16)
        bk = k_i4sym_b.bind((x, wq.t(), s.t()))
        dc = bk.config_spec.default_config()
        assert dc.config.get("tcgen05_a_source") == "tmem"
        assert dc.config.get("tcgen05_cluster_m") == 1
        torch.testing.assert_close(
            bk.compile_config(dc)(x, wq.t(), s.t()), ref, atol=5e-2, rtol=2e-2
        )

    # 2. i4zp decode (M=16 g=128 bk=128 s2f6x2 + hoisted zp offset).
    m_val, n_val, k_val, g = 16, 1024, 2048, 128
    x = torch.randn((m_val, k_val), device=DEVICE, dtype=torch.bfloat16) * 0.25
    wq = torch.randint(0, 256, (n_val, k_val // 2), device=DEVICE, dtype=torch.uint8)
    s = torch.randn((n_val, k_val // g), device=DEVICE, dtype=torch.bfloat16) * 0.02
    z = torch.randint(4, 12, (n_val, k_val // g), device=DEVICE, dtype=torch.uint8)
    lo = (wq & 0xF).float()
    hi = (wq >> 4).float()
    w_unp = torch.stack([lo, hi], dim=-1).reshape(n_val, k_val // g, g)
    ref = (
        x.float()
        @ ((w_unp - z[:, :, None].float()) * s[:, :, None].float())
        .reshape(n_val, k_val)
        .to(torch.bfloat16)
        .float()
        .t()
    ).to(torch.bfloat16)
    bk = k_i4zp_b.bind((x, wq.t(), s.t(), z.t()))
    dc = bk.config_spec.default_config()
    assert dc.config.get("tcgen05_a_source") == "tmem"
    assert dc.config.get("tcgen05_cluster_m") == 1
    torch.testing.assert_close(
        bk.compile_config(dc)(x, wq.t(), s.t(), z.t()), ref, atol=5e-2, rtol=2e-2
    )

    # 3. Custom nibble DAG (k_i4_custom_b) decode on TMEM-A.
    mc, nc, kc, gc = 16, 1024, 2048, 128
    xc = torch.randn((mc, kc), device=DEVICE, dtype=torch.bfloat16) * 0.25
    wqc = torch.randint(0, 256, (nc, kc // 2), device=DEVICE, dtype=torch.uint8)
    sc = torch.randn((nc, kc // gc), device=DEVICE, dtype=torch.bfloat16) * 0.1
    loc = (wqc & 0xF).float()
    hic = (wqc >> 4).float()
    w_cust = torch.clamp(
        (torch.stack([loc, hic], dim=-1).reshape(nc, kc // gc, gc) - 7.5)
        * sc[:, :, None].float(),
        -4.0,
        4.0,
    ).reshape(nc, kc)
    refc = (xc.float() @ w_cust.to(torch.bfloat16).float().t()).to(torch.bfloat16)
    bkc = k_i4_custom_b.bind((xc, wqc.t(), sc.t()))
    dcc = bkc.config_spec.default_config()
    assert dcc.config.get("tcgen05_a_source") == "tmem"
    torch.testing.assert_close(
        bkc.compile_config(dcc)(xc, wqc.t(), sc.t()), refc, atol=5e-2, rtol=2e-2
    )


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_packed_int4_prefill_and_smem_fallback_gpu() -> None:
    """Packed int4 (i4sym & i4zp) 2-CTA swapped prefill on TMEM-A and custom
    nibble DAG SMEM-A bk=128 fallback match eager."""
    torch.manual_seed(0)
    m_val, n_val, k_val, g = 512, 512, 1024, 128
    x = torch.randn((m_val, k_val), device=DEVICE, dtype=torch.bfloat16) * 0.25
    wq = torch.randint(0, 256, (n_val, k_val // 2), device=DEVICE, dtype=torch.uint8)
    s = torch.randn((n_val, k_val // g), device=DEVICE, dtype=torch.bfloat16) * 0.02
    # 1. i4sym 2-CTA prefill.
    lo_s = (wq & 0xF).to(torch.int32) - 8
    hi_s = (wq >> 4).to(torch.int32) - 8
    w_s = torch.stack([lo_s, hi_s], dim=-1).reshape(n_val, k_val // g, g).float()
    ref_s = (
        x.float()
        @ (w_s * s[:, :, None].float())
        .reshape(n_val, k_val)
        .to(torch.bfloat16)
        .float()
        .t()
    ).to(torch.bfloat16)
    bk_s = k_i4sym_b.bind((x, wq.t(), s.t()))
    dc_s = bk_s.config_spec.default_config()
    assert dc_s.config.get("tcgen05_a_source") == "tmem"
    assert dc_s.config.get("tcgen05_cluster_m") == 2
    torch.testing.assert_close(
        bk_s.compile_config(dc_s)(x, wq.t(), s.t()), ref_s, atol=5e-2, rtol=2e-2
    )

    # 2. i4zp 2-CTA prefill.
    z = torch.randint(4, 12, (n_val, k_val // g), device=DEVICE, dtype=torch.uint8)
    lo_z = (wq & 0xF).float()
    hi_z = (wq >> 4).float()
    w_z = torch.stack([lo_z, hi_z], dim=-1).reshape(n_val, k_val // g, g)
    ref_z = (
        x.float()
        @ ((w_z - z[:, :, None].float()) * s[:, :, None].float())
        .reshape(n_val, k_val)
        .to(torch.bfloat16)
        .float()
        .t()
    ).to(torch.bfloat16)
    bk_z = k_i4zp_b.bind((x, wq.t(), s.t(), z.t()))
    dc_z = bk_z.config_spec.default_config()
    assert dc_z.config.get("tcgen05_a_source") == "tmem"
    assert dc_z.config.get("tcgen05_cluster_m") == 2
    torch.testing.assert_close(
        bk_z.compile_config(dc_z)(x, wq.t(), s.t(), z.t()), ref_z, atol=5e-2, rtol=2e-2
    )

    # 3. Custom nibble DAG SMEM-A bk=128 fallback.
    mc, nc, kc, gc = 16, 1024, 2048, 128
    xc = torch.randn((mc, kc), device=DEVICE, dtype=torch.bfloat16) * 0.25
    wqc = torch.randint(0, 256, (nc, kc // 2), device=DEVICE, dtype=torch.uint8)
    sc = torch.randn((nc, kc // gc), device=DEVICE, dtype=torch.bfloat16) * 0.1
    loc = (wqc & 0xF).float()
    hic = (wqc >> 4).float()
    w_cust = torch.clamp(
        (torch.stack([loc, hic], dim=-1).reshape(nc, kc // gc, gc) - 7.5)
        * sc[:, :, None].float(),
        -4.0,
        4.0,
    ).reshape(nc, kc)
    refc = (xc.float() @ w_cust.to(torch.bfloat16).float().t()).to(torch.bfloat16)
    bkc = k_i4_custom_b.bind((xc, wqc.t(), sc.t()))
    smem_i4 = next(
        cfg
        for cfg in bkc.config_spec.compiler_seed_configs
        if cfg.config.get("tcgen05_a_source") == "smem"
    )
    torch.testing.assert_close(
        bkc.compile_config(smem_i4)(xc, wqc.t(), sc.t()), refc, atol=5e-2, rtol=2e-2
    )


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_tmem_a_two_cta_per_sm_decode_gpu() -> None:
    """Multi-wave decode (N=28672 -> 224 tiles > SM count) runs 2 CTAs/SM
    TMEM-A (256 TMEM cols, 3 TMEM-A stages, no setmaxregister) accurately."""
    torch.manual_seed(0)
    m2, n2, k2, g2 = 1, 28672, 1024, 128
    x2 = torch.randn((m2, k2), device=DEVICE, dtype=torch.bfloat16) * 0.25
    wq2 = torch.randint(0, 256, (n2, k2 // 2), device=DEVICE, dtype=torch.uint8)
    s2 = torch.randn((n2, k2 // g2), device=DEVICE, dtype=torch.bfloat16) * 0.02
    lo2 = (wq2 & 0xF).to(torch.int32) - 8
    hi2 = (wq2 >> 4).to(torch.int32) - 8
    w2 = (
        torch.stack([lo2, hi2], dim=-1).reshape(n2, k2 // g2, g2).float()
        * s2[:, :, None].float()
    ).reshape(n2, k2)
    ref2 = (x2.float() @ w2.to(torch.bfloat16).float().t()).to(torch.bfloat16)
    bk2 = k_i4sym_b.bind((x2, wq2.t(), s2.t()))
    dc2 = bk2.config_spec.default_config()
    assert dc2.config.get("tcgen05_a_source") == "tmem"
    assert dc2.config.get("cute_min_blocks_per_mp") == 2
    torch.testing.assert_close(
        bk2.compile_config(dc2)(x2, wq2.t(), s2.t()), ref2, atol=5e-2, rtol=2e-2
    )
    bn8_seed = next(
        cfg
        for cfg in bk2.config_spec.compiler_seed_configs
        if cfg.config.get("cute_min_blocks_per_mp") == 2
        and cfg.config.get("block_sizes") == [8, 128]
    )
    torch.testing.assert_close(
        bk2.compile_config(bn8_seed)(x2, wq2.t(), s2.t()), ref2, atol=5e-2, rtol=2e-2
    )
