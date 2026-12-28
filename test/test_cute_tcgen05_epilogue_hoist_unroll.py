"""CPU tests for heavy tcgen05 epilogue rolled subtile loops (``unroll=1``) and
cooperative hoisting of pure 1D row-vector epilogue subexpressions."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute import pipeline_smem as tcgen05_pipeline_smem
import helion._compiler.cute.cute_epilogue as cute_epilogue
from helion._compiler.cute.tcgen05_config import smem as tcgen05_smem
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
import helion.language as hl

pytestmark = [
    skipUnlessBackends(["cute"]),
    pytest.mark.cpu_only,
]


@helion.kernel(backend="cute", static_shapes=True)
def _mm_bias_relu(x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        out[tm, tn] = torch.relu(acc + b[tn].to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_bias_silu(x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        v = acc + b[tn].to(torch.float32)
        out[tm, tn] = (v / (1.0 + torch.exp(-v))).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_bias_gelu(x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        out[tm, tn] = torch.nn.functional.gelu(acc + b[tn].to(torch.float32)).to(
            x.dtype
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_bias_gelu_tanh(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        out[tm, tn] = torch.nn.functional.gelu(
            acc + b[tn].to(torch.float32), approximate="tanh"
        ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_bias_multi_transc(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        v = torch.exp(acc + b[tn].to(torch.float32))
        out[tm, tn] = torch.tanh(v).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_bias_deep_fma(
    x: torch.Tensor, wt: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        v = acc + b[tn].to(torch.float32)
        for _i_step in hl.static_range(5):
            v = v * 1.0001 + 0.0001
        out[tm, tn] = v.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_live_bn_sqrt(
    x: torch.Tensor,
    w: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        invstd = torch.sqrt(var[tn].to(torch.float32) + eps)
        t = (acc - mean[tn].to(torch.float32)) * invstd * g[tn].to(torch.float32) + b[
            tn
        ].to(torch.float32)
        out[tm, tn] = torch.relu(t).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_two_leaf_rowvec(
    x: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        scale = a[tn].to(torch.float32) * b[tn].to(torch.float32)
        out[tm, tn] = (acc * scale).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_exact2d_sqrt(
    x: torch.Tensor, w: torch.Tensor, res: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        out[tm, tn] = (acc + torch.sqrt(res[tm, tn].to(torch.float32) + 1.0)).to(
            x.dtype
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_four_hoisted_sqrt(
    x: torch.Tensor,
    w: torch.Tensor,
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    v3: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        acc = acc * torch.sqrt(v0[tn].to(torch.float32) + 1.0)
        acc = acc * torch.sqrt(v1[tn].to(torch.float32) + 1.0)
        acc = acc * torch.sqrt(v2[tn].to(torch.float32) + 1.0)
        acc = acc * torch.sqrt(v3[tn].to(torch.float32) + 1.0)
        out[tm, tn] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_four_f32_rowvec_prod(
    x: torch.Tensor,
    w: torch.Tensor,
    v0: torch.Tensor,
    v1: torch.Tensor,
    v2: torch.Tensor,
    v3: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        scale = v0[tn] * v1[tn] * v2[tn] * v3[tn]
        out[tm, tn] = (acc * scale).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _mm_two_output_sqrt(
    x: torch.Tensor, w: torch.Tensor, var: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = w.size()
    out0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        scaled = acc * torch.sqrt(var[tn].to(torch.float32) + 1.0)
        out0[tm, tn] = scaled.to(x.dtype)
        out1[tm, tn] = torch.relu(scaled).to(x.dtype)
    return out0, out1


@helion.kernel(backend="cute", static_shapes=True)
def _mm_three_stores(
    x: torch.Tensor, wt: torch.Tensor, use_tanh: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    raw = torch.empty([m, n], dtype=x.dtype, device=x.device)
    first = torch.empty_like(raw)
    second = torch.empty_like(raw)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        raw[tm, tn] = acc.to(x.dtype)
        first[tm, tn] = torch.exp(acc).to(x.dtype)
        v = torch.tanh(acc) if use_tanh else torch.relu(acc)
        second[tm, tn] = v.to(x.dtype)
    return raw, first, second


def _cfg_256(placement: str = "pre_acc_wait") -> helion.Config:
    return helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=5,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
        tcgen05_aux_load_placement=placement,
    )


def test_heavy_epilogue_rolled_subtile_loop_gating() -> None:
    """Light epilogues keep ``unroll_full=True``; heavy chains use ``unroll=1``."""
    with forbid_cuda_work(), gb300_target(), patch_target_facts(num_sm=152):
        x = torch.empty((1024, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 256), dtype=torch.bfloat16)
        b = torch.empty((256,), dtype=torch.bfloat16)
        cfg = _cfg_256("post_acc_wait")

        for kern in (_mm_bias_relu, _mm_bias_silu):
            src = kern._bind_isolated((x, wt, b)).to_code(cfg)
            assert (
                "for _tcgen05_subtile in cutlass.range(tcgen05_subtile_count, unroll_full=True):"
                in src
            )
            assert (
                "for _tcgen05_subtile in cutlass.range(tcgen05_subtile_count, unroll=1):"
                not in src
            )

        for kern in (
            _mm_bias_gelu,
            _mm_bias_gelu_tanh,
            _mm_bias_multi_transc,
            _mm_bias_deep_fma,
        ):
            src = kern._bind_isolated((x, wt, b)).to_code(cfg)
            assert (
                "for _tcgen05_subtile in cutlass.range(tcgen05_subtile_count, unroll=1):"
                in src
            )

        # Under fast_math=True, gelu_tanh passes fastmath=True to cute.math.tanh
        # and stays rolled; exact mode emits no fastmath=True and also rolls.
        src_exact_gelu_tanh = _mm_bias_gelu_tanh._bind_isolated((x, wt, b)).to_code(cfg)
        assert "fastmath=True" not in src_exact_gelu_tanh
        fast_gelu_tanh = helion.kernel(
            _mm_bias_gelu_tanh.fn, backend="cute", static_shapes=True, fast_math=True
        )
        src_fast = fast_gelu_tanh._bind_isolated((x, wt, b)).to_code(cfg)
        assert (
            "_cute_gelu_tanh_exact_f32x2(" in src_fast and "fastmath=True" in src_fast
        )
        assert (
            "for _tcgen05_subtile in cutlass.range(tcgen05_subtile_count, unroll=1):"
            in src_fast
        )


@pytest.mark.parametrize(
    ("bm", "use_tanh", "unroll"),
    [
        (256, False, "unroll_full=True"),
        (256, True, "unroll=1"),
        (128, True, "unroll_full=True"),
    ],
)
def test_subtile_unroll_across_stores(bm: int, use_tanh: bool, unroll: str) -> None:
    # The exp and tanh run in separate loops. Together they should roll
    # all three loops, including the raw store, unless only two subtiles fit.
    with forbid_cuda_work(), gb300_target(), patch_target_facts(num_sm=152):
        x = torch.empty((1024, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 256), dtype=torch.bfloat16).T
        cfg = _cfg_256("post_acc_wait")
        cfg.config["block_sizes"] = [bm, 128, 64]
        cfg.config["tcgen05_cta_group"] = "auto"
        cfg.config["tcgen05_ab_stages"] = 3
        src = _mm_three_stores._bind_isolated((x, wt, use_tanh)).to_code(cfg)
    loops = [
        line
        for line in src.splitlines()
        if "for _tcgen05_subtile in cutlass.range(tcgen05_subtile_count" in line
    ]
    assert len(loops) == 3
    assert all(line.endswith(f", {unroll}):") for line in loops)


def test_hoisted_rowvec_subexpr_codegen_and_smem_accounting() -> None:
    """Pure 1D row-vector subexpressions evaluate once per column into SMEM."""
    with forbid_cuda_work(), gb300_target(), patch_target_facts(num_sm=152):
        x = torch.empty((1024, 256), dtype=torch.bfloat16)
        w = torch.empty((256, 256), dtype=torch.bfloat16)
        v = [torch.empty((256,), dtype=torch.bfloat16) for _ in range(4)]

        # 1. Live BN sqrt subexpression: hoisted once per column before subtile loop.
        bound = _mm_live_bn_sqrt._bind_isolated((x, w, *v, 1e-5))
        st = bound.config_spec._cute_tcgen05_config
        facts = st.rowvec_aux_facts
        assert facts is not None
        assert facts.hoisted_rowvec_expr_count == 1
        # Raw ``rows`` preserves all 4 N-broadcast leaves so unhoisted paths
        # and ``epilogue_subtile`` stay in lockstep with codegen; the remaining
        # rows subset excludes the hoisted-only ``var`` leaf (3 remaining).
        assert len(facts.rows) == 4
        assert len(facts.hoisted_rowvec_remaining_rows) == 3
        assert tcgen05_smem.epilogue_subtile(
            st, bm=256, bn=256, cluster_m=2, c_stages=2, stage_rows=True
        ) == (128, 32)

        src = bound.to_code(_cfg_256("pre_acc_wait"))
        assert "tcgen05_hoisted_rv_smem_0" in src
        # ``cute.math.sqrt`` appears only before ``for _tcgen05_subtile``, not inside.
        pre_loop, in_loop = src.split("for _tcgen05_subtile in cutlass.range(", 1)
        assert "cute.math.sqrt(" in pre_loop
        assert "cute.math.sqrt(" not in in_loop
        # Post-wait also hoists, and partial-N (N=192, bn=128) with row
        # lookahead must not register a prefetch for the suppressed ``var`` leaf.
        src_post = bound.to_code(_cfg_256("post_acc_wait"))
        assert "tcgen05_hoisted_rv_smem_0" in src_post
        w192 = torch.empty((256, 192), dtype=torch.bfloat16)
        v192 = [torch.empty((192,), dtype=torch.bfloat16) for _ in range(4)]
        b192 = _mm_live_bn_sqrt._bind_isolated((x, w192, *v192, 1e-5))
        src192 = b192.to_code(_cfg_256("post_acc_wait"))
        assert "tcgen05_hoisted_rv_smem_0" in src192
        assert "tcgen05_aux_rowvec_smem_1" not in src192

        # 2. bm=128 2-CTA (epi_tile_m=64 < 128) keeps barrier-free register path
        #    and incurs zero hoisted SMEM charge in both models.
        cfg_m128 = helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=5,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_aux_load_placement="pre_acc_wait",
        )
        src_m128 = bound.to_code(cfg_m128)
        assert "tcgen05_hoisted_rv_smem" not in src_m128

        # 3. SMEM models charge hoisted rowvec on epi_tile_m>=128, NOT bm=128 2-CTA.
        smem_256_with = tcgen05_smem.default_layout_smem_bytes(
            st,
            bm=256,
            bn=128,
            bk=64,
            cluster_m=2,
            ab_stages=5,
            c_stages=2,
            stage_rows=False,
        )
        smem_128_with = tcgen05_smem.default_layout_smem_bytes(
            st,
            bm=128,
            bn=128,
            bk=64,
            cluster_m=2,
            ab_stages=5,
            c_stages=2,
            stage_rows=False,
        )
        pfacts = st.pipeline_smem_facts
        assert pfacts is not None and pfacts.hoisted_rowvec_expr_count == 1
        pipe_256_with = tcgen05_pipeline_smem.pipeline_smem_bytes(
            pfacts,
            bm=256,
            bn=128,
            bk=64,
            ab_stages=5,
            c_stages=2,
            acc_stages=2,
            aux_load_placement="post_acc_wait",
        )
        pipe_128_with = tcgen05_pipeline_smem.pipeline_smem_bytes(
            pfacts,
            bm=128,
            bn=128,
            bk=64,
            ab_stages=5,
            c_stages=2,
            acc_stages=2,
            aux_load_placement="post_acc_wait",
        )
        one_cta_with = tcgen05_pipeline_smem.one_cta_pipeline_smem_bytes(
            pfacts, bm=128, bn=128, bk=64, ab_stages=5, c_stages=2, acc_stages=2
        )
        orig_facts = st.rowvec_aux_facts
        assert orig_facts is not None
        st.rowvec_aux_facts = orig_facts._replace(hoisted_rowvec_expr_count=0)
        try:
            smem_256_without = tcgen05_smem.default_layout_smem_bytes(
                st,
                bm=256,
                bn=128,
                bk=64,
                cluster_m=2,
                ab_stages=5,
                c_stages=2,
                stage_rows=False,
            )
            smem_128_without = tcgen05_smem.default_layout_smem_bytes(
                st,
                bm=128,
                bn=128,
                bk=64,
                cluster_m=2,
                ab_stages=5,
                c_stages=2,
                stage_rows=False,
            )
            assert smem_256_with is not None and smem_256_without is not None
            assert smem_256_with > smem_256_without
            assert smem_128_with == smem_128_without
        finally:
            st.rowvec_aux_facts = orig_facts
        pfacts_zero = pfacts._replace(hoisted_rowvec_expr_count=0)
        assert pipe_256_with > tcgen05_pipeline_smem.pipeline_smem_bytes(
            pfacts_zero,
            bm=256,
            bn=128,
            bk=64,
            ab_stages=5,
            c_stages=2,
            acc_stages=2,
            aux_load_placement="post_acc_wait",
        )
        assert pipe_128_with == tcgen05_pipeline_smem.pipeline_smem_bytes(
            pfacts_zero,
            bm=128,
            bn=128,
            bk=64,
            ab_stages=5,
            c_stages=2,
            acc_stages=2,
            aux_load_placement="post_acc_wait",
        )
        assert one_cta_with > tcgen05_pipeline_smem.one_cta_pipeline_smem_bytes(
            pfacts_zero, bm=128, bn=128, bk=64, ab_stages=5, c_stages=2, acc_stages=2
        )

        # 4. Paired-pipeline budget catches 4 hoisted FP32 rows overflowing
        #    [256, 256, 64] ab=6, c=2 on SM100 (232,448 B opt-in limit).
        b4 = _mm_four_hoisted_sqrt._bind_isolated((x, w, *v))
        p4 = b4.config_spec._cute_tcgen05_config.pipeline_smem_facts
        assert p4 is not None and p4.hoisted_rowvec_expr_count == 4
        assert (
            tcgen05_pipeline_smem.pipeline_smem_bytes(
                p4,
                bm=256,
                bn=256,
                bk=64,
                ab_stages=6,
                c_stages=2,
                acc_stages=2,
                aux_load_placement="post_acc_wait",
            )
            > p4.capacity_bytes
        )

        # 5. Non-normal epilogue layout (e.g. split_first_t2r) does NOT hoist,
        #    so both SMEM models keep raw row charges and reject over-capacity
        #    configs (4 FP32 rowvecs at [256, 128, 64] ab=8 c=4 pre_acc_wait).
        v_f32 = [torch.empty((256,), dtype=torch.float32) for _ in range(4)]
        b_prod = _mm_four_f32_rowvec_prod._bind_isolated((x, w, *v_f32))
        st_prod = b_prod.config_spec._cute_tcgen05_config
        p_prod = st_prod.pipeline_smem_facts
        assert p_prod is not None and p_prod.hoisted_rowvec_expr_count == 1
        assert (
            tcgen05_pipeline_smem.pipeline_smem_bytes(
                p_prod,
                bm=256,
                bn=128,
                bk=64,
                ab_stages=8,
                c_stages=4,
                acc_stages=2,
                aux_load_placement="pre_acc_wait",
                epilogue_layout="normal",
            )
            <= p_prod.capacity_bytes
        )
        assert (
            tcgen05_pipeline_smem.pipeline_smem_bytes(
                p_prod,
                bm=256,
                bn=128,
                bk=64,
                ab_stages=8,
                c_stages=4,
                acc_stages=2,
                aux_load_placement="pre_acc_wait",
                epilogue_layout="split_first_t2r",
            )
            > p_prod.capacity_bytes
        )
        smem_split = tcgen05_smem.default_layout_smem_bytes(
            st_prod,
            bm=256,
            bn=128,
            bk=64,
            cluster_m=2,
            ab_stages=8,
            c_stages=4,
            stage_rows=True,
            epilogue_layout="split_first_t2r",
        )
        smem_norm = tcgen05_smem.default_layout_smem_bytes(
            st_prod,
            bm=256,
            bn=128,
            bk=64,
            cluster_m=2,
            ab_stages=8,
            c_stages=4,
            stage_rows=True,
            epilogue_layout="normal",
        )
        assert smem_split is not None and smem_norm is not None
        assert smem_split > smem_norm
        cfg_split = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=8,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=4,
            tcgen05_num_epi_warps=4,
            tcgen05_aux_load_placement="pre_acc_wait",
            tcgen05_epilogue_layout="split_first_t2r",
        )
        with pytest.raises(
            helion.exc.InvalidConfig,
            match=r"exceed per-CTA shared memory \(maximum AB stages: 7\)",
        ):
            b_prod.to_code(cfg_split)

        # 6. Multi-output kernel with fanout="off" does NOT hoist.
        b_multi = _mm_two_output_sqrt._bind_isolated((x, w, v[0]))
        f_multi = b_multi.config_spec._cute_tcgen05_config.rowvec_aux_facts
        assert f_multi is not None and f_multi.hoisted_rowvec_expr_count == 0
        cfg_multi_1cta = helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_aux_load_placement="post_acc_wait",
        )
        src_multi = b_multi.to_code(cfg_multi_1cta)
        assert "tcgen05_hoisted_rv_smem" not in src_multi

        # 6. Multi-leaf pure-rowvec expression collapses both leaves into 1 SMEM row
        #    while raw ``rows`` still records both leaves for unhoisted paths.
        b2 = _mm_two_leaf_rowvec._bind_isolated((x, w, v[0], v[1]))
        f2 = b2.config_spec._cute_tcgen05_config.rowvec_aux_facts
        assert f2 is not None
        assert f2.hoisted_rowvec_expr_count == 1
        assert len(f2.rows) == 2
        assert len(f2.hoisted_rowvec_remaining_rows) == 0
        src2 = b2.to_code(_cfg_256("post_acc_wait"))
        assert "tcgen05_hoisted_rv_smem_0" in src2

        # 7. Exact-2D aux expression is NOT hoisted.
        res = torch.empty((1024, 256), dtype=torch.bfloat16)
        b_exact = _mm_exact2d_sqrt._bind_isolated((x, w, res))
        f_exact = b_exact.config_spec._cute_tcgen05_config.rowvec_aux_facts
        assert f_exact is not None
        assert f_exact.hoisted_rowvec_expr_count == 0
        src_exact = b_exact.to_code(_cfg_256("post_acc_wait"))
        assert "tcgen05_hoisted_rv_smem" not in src_exact


def test_rowvec_hoist_skips_bool_and_int_subexprs_and_handles_deep_dag() -> None:
    """Rowvec hoisting never stages boolean or integer subexpressions in FP32
    SMEM, and its traversal stays iterative on >1000-deep carrier chains."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _mm_bool_rowvec_cond(
        x: torch.Tensor, wt: torch.Tensor, a: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        _, n = wt.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
            out[tm, tn] = torch.where(a[tn] * b[tn] > 0.0, acc, 0.0).to(x.dtype)
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _mm_int_rowvec_xor(
        x: torch.Tensor, wt: torch.Tensor, a: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        _, n = wt.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
            r = a[tn].to(torch.int32) + b[tn].to(torch.int32)
            out[tm, tn] = (acc.to(torch.int32) ^ r).to(torch.float32).to(x.dtype)
        return out

    x = torch.empty((256, 64), dtype=torch.bfloat16)
    wt = torch.empty((64, 256), dtype=torch.bfloat16)
    v1 = torch.empty((256,), dtype=torch.float32)
    v2 = torch.empty((256,), dtype=torch.float32)
    with gb300_target():
        b_bool = _mm_bool_rowvec_cond._bind_isolated((x, wt, v1, v2))
        src_bool = b_bool.to_code(_cfg_256("post_acc_wait"))
        assert "> 0.0" in src_bool

        b_int = _mm_int_rowvec_xor._bind_isolated((x, wt, v1, v2))
        assert b_int.config_spec.tcgen05.pipeline_smem_facts is None or (
            b_int.config_spec.tcgen05.pipeline_smem_facts.hoisted_rowvec_expr_count == 0
        )
        src_int = b_int.to_code(_cfg_256("post_acc_wait"))
        assert "tcgen05_hoisted_rv_smem_" not in src_int

    # Build a synthetic 1,500-deep nested expression inside a single chain step
    # (exceeding Python's default recursion limit of 1,000) and verify both
    # hoistable_rowvec_subexprs and hoistable_rowvec_exclusive_leaves stay
    # iterative without raising RecursionError.
    deep_expr: cute_epilogue._TensorExpr = cute_epilogue._CurrentTensorExpr()
    neg_op = cute_epilogue._UnaryOp(op_name="neg", template="(-({inner}))")
    for _ in range(1500):
        deep_expr = cute_epilogue._UnaryTensorExpr(step=neg_op, operand=deep_expr)
    deep_chain = cute_epilogue.Tcgen05UnaryEpilogueChain(
        steps=(cute_epilogue._AuxiliaryTensorExprStep(expr=deep_expr),)
    )
    assert cute_epilogue.hoistable_rowvec_subexprs(deep_chain) == ()
    sentinel_hoisted = (cute_epilogue._RuntimeScalarExpr(source=1.0),)
    assert (
        cute_epilogue.hoistable_rowvec_exclusive_leaves(
            deep_chain, hoisted=sentinel_hoisted
        )
        == frozenset()
    )
