"""CPU codegen and SM100+ GPU runtime tests for ``cute_mma_dag_tcgen05_vertical``."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.cute_mma_dag import MMA_DAG_CHAIN_GROUPS_KEY
from helion._compiler.cute.cute_mma_dag import MMA_DAG_EPILOGUE_CHAIN
from helion._compiler.cute.cute_mma_dag import MMA_DAG_EPILOGUE_KEY
from helion._compiler.cute.cute_mma_dag import MMA_DAG_KEY
from helion._compiler.cute.cute_mma_dag import MMA_DAG_PERSISTENT_KEY
from helion._compiler.cute.cute_mma_dag import MMA_DAG_STAGES_KEY
from helion._compiler.cute.cute_mma_dag import MMA_DAG_TCGEN05
from helion._compiler.cute.cute_mma_dag import MMA_DAG_WARP
from helion._compiler.cute.cute_mma_dag import MMA_DAG_WARPS_KEY
from helion._compiler.cute.cute_mma_dag import mma_dag_repair
from helion._compiler.cute.cute_mma_dag_seeds import MmaDagSeedPlanner
from helion._testing import DEVICE
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_SM100_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="tcgen05 needs sm100 / sm103",
)


@helion.kernel(backend="cute", static_shapes=True)
def _mlp5_relu(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    w4: torch.Tensor,
) -> torch.Tensor:
    m, k0 = x.size()
    n_last = w4.size(0)
    y = torch.empty([m, n_last], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc0 = hl.zeros([tile_m, w0.size(0)], dtype=torch.float32)
        for tile_k in hl.tile(k0):
            acc0 = hl.dot(x[tile_m, tile_k], w0[:, tile_k].T, acc=acc0)
        t0 = torch.relu(acc0.to(x.dtype).to(torch.float32)).to(x.dtype)
        acc1 = hl.dot(t0, w1[:, :].T)
        t1 = torch.relu(acc1.to(x.dtype).to(torch.float32)).to(x.dtype)
        acc2 = hl.dot(t1, w2[:, :].T)
        t2 = torch.relu(acc2.to(x.dtype).to(torch.float32)).to(x.dtype)
        acc3 = hl.dot(t2, w3[:, :].T)
        t3 = torch.relu(acc3.to(x.dtype).to(torch.float32)).to(x.dtype)
        for tile_n in hl.tile(n_last):
            accl = hl.dot(t3, w4[tile_n, :].T)
            y[tile_m, tile_n] = accl.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True)
def _b2b_relu(x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    m, k0 = x.size()
    n_last = w1.size(0)
    y = torch.empty([m, n_last], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc0 = hl.zeros([tile_m, w0.size(0)], dtype=torch.float32)
        for tile_k in hl.tile(k0):
            acc0 = hl.dot(x[tile_m, tile_k], w0[:, tile_k].T, acc=acc0)
        t0 = torch.relu(acc0.to(x.dtype).to(torch.float32)).to(x.dtype)
        for tile_n in hl.tile(n_last):
            accl = hl.dot(t0, w1[tile_n, :].T)
            y[tile_m, tile_n] = accl.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True)
def _b2b_relu_behind_a_guard(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    enabled: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    m, k0 = x.size()
    n_last = w1.size(0)
    for tile_m in hl.tile(m):
        if enabled[0] != 0:
            acc0 = hl.zeros([tile_m, w0.size(0)], dtype=torch.float32)
            for tile_k in hl.tile(k0):
                acc0 = hl.dot(x[tile_m, tile_k], w0[:, tile_k].T, acc=acc0)
            t0 = torch.relu(acc0.to(x.dtype).to(torch.float32)).to(x.dtype)
            for tile_n in hl.tile(n_last):
                accl = hl.dot(t0, w1[tile_n, :].T)
                y[tile_m, tile_n] = accl.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True)
def _b2b_relu_mn_major(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> torch.Tensor:
    m, k0 = x.size()
    n_last = w1.size(1)
    y = torch.empty([m, n_last], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc0 = hl.zeros([tile_m, w0.size(1)], dtype=torch.float32)
        for tile_k in hl.tile(k0):
            acc0 = hl.dot(x[tile_m, tile_k], w0[tile_k, :], acc=acc0)
        t0 = torch.relu(acc0.to(x.dtype).to(torch.float32)).to(x.dtype)
        for tile_n in hl.tile(n_last):
            accl = hl.dot(t0, w1[:, tile_n])
            y[tile_m, tile_n] = accl.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True)
def _b2b_gelu_tanh(x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    m, k0 = x.size()
    n_last = w1.size(0)
    y = torch.empty([m, n_last], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc0 = hl.zeros([tile_m, w0.size(0)], dtype=torch.float32)
        for tile_k in hl.tile(k0):
            acc0 = hl.dot(x[tile_m, tile_k], w0[:, tile_k].T, acc=acc0)
        t0 = F.gelu(acc0.to(x.dtype).to(torch.float32), approximate="tanh").to(x.dtype)
        for tile_n in hl.tile(n_last):
            accl = hl.dot(t0, w1[tile_n, :].T)
            y[tile_m, tile_n] = accl.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True)
def _b2b_gelu_erf(x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    m, k0 = x.size()
    n_last = w1.size(0)
    y = torch.empty([m, n_last], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc0 = hl.zeros([tile_m, w0.size(0)], dtype=torch.float32)
        for tile_k in hl.tile(k0):
            acc0 = hl.dot(x[tile_m, tile_k], w0[:, tile_k].T, acc=acc0)
        t0 = F.gelu(acc0.to(x.dtype).to(torch.float32)).to(x.dtype)
        for tile_n in hl.tile(n_last):
            accl = hl.dot(t0, w1[tile_n, :].T)
            y[tile_m, tile_n] = accl.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True)
def _b2b_silu(x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
    m, k0 = x.size()
    n_last = w1.size(0)
    y = torch.empty([m, n_last], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc0 = hl.zeros([tile_m, w0.size(0)], dtype=torch.float32)
        for tile_k in hl.tile(k0):
            acc0 = hl.dot(x[tile_m, tile_k], w0[:, tile_k].T, acc=acc0)
        t0 = F.silu(acc0.to(x.dtype).to(torch.float32)).to(x.dtype)
        for tile_n in hl.tile(n_last):
            accl = hl.dot(t0, w1[tile_n, :].T)
            y[tile_m, tile_n] = accl.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True)
def _b2b_bias_side_load(
    x: torch.Tensor, w0: torch.Tensor, b0: torch.Tensor, w1: torch.Tensor
) -> torch.Tensor:
    m, k0 = x.size()
    n_last = w1.size(0)
    y = torch.empty([m, n_last], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc0 = hl.zeros([tile_m, w0.size(0)], dtype=torch.float32)
        for tile_k in hl.tile(k0):
            acc0 = hl.dot(x[tile_m, tile_k], w0[:, tile_k].T, acc=acc0)
        t0 = torch.relu(acc0 + b0[None, :]).to(x.dtype)
        for tile_n in hl.tile(n_last):
            accl = hl.dot(t0, w1[tile_n, :].T)
            y[tile_m, tile_n] = accl.to(x.dtype)
    return y


def test_vertical_chain_mlp5_constant_smem_and_pack_relu() -> None:
    """5-layer 256-wide MLP uses the shared weight ring + packed NaN-exact ReLU."""
    with gb300_target(), forbid_cuda_work():
        args = (
            torch.empty((65536, 64), dtype=torch.bfloat16),
            torch.empty((256, 64), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((64, 256), dtype=torch.bfloat16),
        )
        bk = _mlp5_relu._bind_isolated(args)
        chain_seeds = [
            s
            for s in bk.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        ]
        assert chain_seeds
        assert chain_seeds[0].config.get("cute_pdl") is True
        code = bk.to_code(chain_seeds[0])
        assert "block=(192, 1, 1)" in code
        assert "pack_relu_bf16x2" in code
        assert "tcgen05_mma" in code
        assert "cp_async_bulk_tensor_global_shared_cta" in code
        # Multi-wave (512 M-tiles > 152 SMs) K1=64 chain: epi_n steps down
        # 64 -> 32 to unlock s2=3, W0 is hoisted once before the persistent
        # loop, sT descriptors are pre-built once, and non-pow2 s2=3 uses
        # branch-wrap (idx, phase) without % 3.
        assert (
            "md_p2_full = cute.arch.alloc_smem(cutlass.Int64, 3, alignment=8)" in code
        )
        assert (
            "md_w_hoist_full = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)"
            in code
        )
        assert "md_db_h_0_0 = " in code
        assert "md_da_t_64_0 = " in code
        assert "mbarrier_arrive_expect_tx(md_p1_full + md_s1_idx, 16384)" in code
        assert "if md_s2_idx == cutlass.Int32(3):" in code
        assert "% cutlass.Int32(3)" not in code
        assert "// cutlass.Int32(3)" not in code
        assert "cute.arch.mbarrier_wait(" in code
        # Default config must repair cleanly to a valid chain config on L=5.
        default_cfg = bk.config_spec.default_config()
        assert default_cfg.config[MMA_DAG_EPILOGUE_KEY] == MMA_DAG_EPILOGUE_CHAIN


@helion.kernel(backend="cute", static_shapes=True)
def _b2b_multibranch_kwargs(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> torch.Tensor:
    m, k0 = x.size()
    n_last = w1.size(0)
    y = torch.empty([m, n_last], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc0 = hl.zeros([tile_m, w0.size(0)], dtype=torch.float32)
        for tile_k in hl.tile(k0):
            acc0 = hl.dot(x[tile_m, tile_k], w0[:, tile_k].T, acc=acc0)
        t0 = torch.add(acc0, torch.sigmoid(acc0), alpha=0.5).to(x.dtype)
        for tile_n in hl.tile(n_last):
            accl = hl.dot(t0, w1[tile_n, :].T)
            y[tile_m, tile_n] = accl.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True)
def _b2b_rounded_matmul_epilogue(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> torch.Tensor:
    m, k0 = x.size()
    n_last = w1.size(0)
    y = torch.empty([m, n_last], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc0 = hl.zeros([tile_m, w0.size(0)], dtype=torch.float32)
        for tile_k in hl.tile(k0):
            acc0 = hl.dot(x[tile_m, tile_k], w0[:, tile_k].T, acc=acc0)
        t0 = torch.relu(acc0).to(x.dtype)
        for tile_n in hl.tile(n_last):
            accl = torch.matmul(t0, w1[tile_n, :].T)
            y[tile_m, tile_n] = (accl.float() - 1.0).to(x.dtype)
    return y


def test_vertical_chain_pointwise_activations_and_fast_math() -> None:
    """gelu_tanh, gelu_erf, and multi-branch silu render cleanly in chain,
    region/warp, and fast_math=True modes with matching CuTe fast_math rules."""
    with gb300_target(), forbid_cuda_work():
        args = (
            torch.empty((1024, 256), dtype=torch.bfloat16),
            torch.empty((64, 256), dtype=torch.bfloat16),
            torch.empty((512, 64), dtype=torch.bfloat16),
        )
        for kern, marker in (
            (_b2b_gelu_tanh, "cute.math.tanh"),
            (_b2b_gelu_erf, "_cute_gelu_erf_exact_f32x2"),
            (_b2b_silu, "cute.math.exp"),
        ):
            bk = kern._bind_isolated(args)
            seeds = bk.config_spec.compiler_seed_configs
            chain_seeds = [
                s
                for s in seeds
                if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
            ]
            assert chain_seeds, f"missing chain seeds for {kern.fn.__name__}"
            # Small M=1024 (< 148 SMs) must seed n_groups > 1 work splitting.
            groups = {s.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1) for s in chain_seeds}
            assert groups >= {1, 2, 4}
            code = bk.to_code(chain_seeds[0])
            assert marker in code
            assert "fastmath=True" not in code

            # Also cover warp/region codegen for GELU and multi-branch SiLU.
            other_seed = next(
                s
                for s in seeds
                if s.config.get(MMA_DAG_KEY) == MMA_DAG_WARP
                or (
                    s.config.get(MMA_DAG_KEY) == MMA_DAG_TCGEN05
                    and s.config.get(MMA_DAG_EPILOGUE_KEY) != MMA_DAG_EPILOGUE_CHAIN
                )
            )
            other_code = bk.to_code(other_seed)
            assert marker in other_code
            assert "fastmath=True" not in other_code

            # Verify fast_math=True matches Helion's CuTe lowering contract:
            # gelu_tanh, gelu_erf, and silu all propagate fastmath=True.
            k_fm = helion.kernel(
                kern.fn, backend="cute", static_shapes=True, fast_math=True
            )
            bk_fm = k_fm._bind_isolated(args)
            fm_chain = next(
                s
                for s in bk_fm.config_spec.compiler_seed_configs
                if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
            )
            fm_code = bk_fm.to_code(fm_chain)
            assert "fastmath=True" in fm_code
            if kern is _b2b_gelu_tanh:
                assert "cute.math.tanh" in fm_code

        # Ordered-phase surface excludes epilogue='chain': neither seeds nor
        # repair may set epilogue='chain' when cute_mma_dag_chain_groups is None.
        # Use a 5-layer MLP so non-chain mma_dag_repair(..., tcgen05) returns
        # None and actually enters the vertical-chain fallback branch.
        mlp5_args = (
            torch.empty((200, 64), dtype=torch.bfloat16),
            torch.empty((128, 64), dtype=torch.bfloat16),
            torch.empty((128, 128), dtype=torch.bfloat16),
            torch.empty((128, 128), dtype=torch.bfloat16),
            torch.empty((128, 128), dtype=torch.bfloat16),
            torch.empty((64, 128), dtype=torch.bfloat16),
        )
        bk_mlp5 = _mlp5_relu._bind_isolated(mlp5_args)
        spec_no_chain = bk_mlp5.config_spec
        orig_cg = spec_no_chain.cute_mma_dag_chain_groups
        orig_ep = spec_no_chain.cute_mma_dag_epilogue
        try:
            spec_no_chain.cute_mma_dag_chain_groups = None
            spec_no_chain.cute_mma_dag_epilogue = EnumFragment(("row", "split"))
            facts = spec_no_chain.cute_mma_dag_facts
            assert facts is not None
            assert (
                facts.tcgen05 is not None and facts.tcgen05.vertical_chain is not None
            )
            planner = MmaDagSeedPlanner(
                facts, spec_no_chain, occupancy_key="cute_mma_dag_min_blocks"
            )
            no_chain_seeds = planner.configs(planner.ranked())
            assert all(
                s.config.get(MMA_DAG_EPILOGUE_KEY) != MMA_DAG_EPILOGUE_CHAIN
                for s in no_chain_seeds
            )
            bad_cfg = dict(spec_no_chain.default_config().config)
            bad_cfg[MMA_DAG_KEY] = MMA_DAG_TCGEN05
            bad_cfg[MMA_DAG_EPILOGUE_KEY] = "row"
            bad_cfg["cute_mma_dag_stages"] = 99
            assert mma_dag_repair(facts, {}, 4, 99, MMA_DAG_TCGEN05) is None, (
                "expected non-chain tcgen05 repair to fail on 5-layer MLP"
            )
            spec_no_chain.normalize(bad_cfg, _fix_invalid=True)
            assert bad_cfg.get(MMA_DAG_EPILOGUE_KEY) != MMA_DAG_EPILOGUE_CHAIN
        finally:
            spec_no_chain.cute_mma_dag_chain_groups = orig_cg
            spec_no_chain.cute_mma_dag_epilogue = orig_ep


def test_vertical_chain_kwargs_rounded_dot_and_pdl() -> None:
    """Multi-branch kwargs, 16-bit rounded dot root casts, and PDL launch_ctas."""
    with gb300_target(), forbid_cuda_work():
        args = (
            torch.empty((1024, 256), dtype=torch.bfloat16),
            torch.empty((64, 256), dtype=torch.bfloat16),
            torch.empty((512, 64), dtype=torch.bfloat16),
        )
        # Multi-branch operand with kwargs (alpha=0.5) must not crash _chain_key.
        bk_kw = _b2b_multibranch_kwargs._bind_isolated(args)
        assert any(
            n.target is torch.ops.aten.add.Tensor and n.kwargs.get("alpha") == 0.5
            for g in bk_kw.host_function.device_ir.graphs
            for n in g.graph.nodes
        )
        kw_chain = next(
            s
            for s in bk_kw.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        )
        assert "0.5" in bk_kw.to_code(kw_chain)

        # 16-bit rounded dot (torch.matmul) preserves bf16 rounding before DAG ops.
        bk_rnd = _b2b_rounded_matmul_epilogue._bind_isolated(args)
        rnd_chain = next(
            s
            for s in bk_rnd.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        )
        assert "cutlass.BFloat16(cutlass.Float32(_x))" in bk_rnd.to_code(rnd_chain)

        # Large-M persistent chain launches exactly sm_count CTAs (one wave),
        # so cute_pdl_release="last_wave" must emit an unconditional release
        # with no `pdl_cta` wave guard (without launch_ctas it counted 8192 M
        # tiles and emitted a guard against `8192 - capacity`).
        args_big = (
            torch.empty((1_048_576, 256), dtype=torch.bfloat16),
            torch.empty((64, 256), dtype=torch.bfloat16),
            torch.empty((512, 64), dtype=torch.bfloat16),
        )
        bk_big = _b2b_relu._bind_isolated(args_big)
        assert (bk_big.config_spec.num_sm or 0) > 1
        big_chain = next(
            s
            for s in bk_big.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        )
        big_cfg = helion.Config(
            **{
                **big_chain.config,
                "cute_pdl": True,
                "cute_pdl_release": "last_wave",
            }
        )
        big_code = bk_big.to_code(big_cfg)
        assert "griddepcontrol_launch_dependents" in big_code
        assert "pdl_cta" not in big_code


def test_vertical_chain_mn_major_and_fp16() -> None:
    """MN-major weights and fp16 inputs lower cleanly with pack_relu_f16x2."""
    with gb300_target(), forbid_cuda_work():
        args = (
            torch.empty((512, 128), dtype=torch.float16),
            torch.empty((128, 64), dtype=torch.float16),
            torch.empty((64, 256), dtype=torch.float16),
        )
        bk = _b2b_relu_mn_major._bind_isolated(args)
        chain_seeds = [
            s
            for s in bk.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        ]
        assert chain_seeds
        code = bk.to_code(chain_seeds[0])
        assert "pack_relu_f16x2" in code
        assert "b_major=1" in code

        # Skinny 16x16 weight tiles (< 1024B SMEM slot stride) must expect exact
        # TMA transfer bytes (512B for W, 4608B for X+W0), not 1024B-aligned slots.
        args_skinny = (
            torch.empty((128, 16), dtype=torch.bfloat16),
            torch.empty((16, 16), dtype=torch.bfloat16),
            torch.empty((16, 16), dtype=torch.bfloat16),
        )
        bk_skinny = _b2b_relu._bind_isolated(args_skinny)
        ch_skinny = [
            s
            for s in bk_skinny.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        ]
        assert ch_skinny
        code_skinny = bk_skinny.to_code(ch_skinny[0])
        assert "mbarrier_arrive_expect_tx(md_p1_full + md_s1_idx, 4608)" in code_skinny
        assert "mbarrier_arrive_expect_tx(md_p2_full + md_s2_idx, 512)" in code_skinny


def test_vertical_chain_fail_closed_guards() -> None:
    """Side-load activations and invalid chain configs fail closed."""
    with gb300_target(), forbid_cuda_work():
        # External bias load inside activation declines vertical_chain.
        args_bias = (
            torch.empty((512, 128), dtype=torch.bfloat16),
            torch.empty((64, 128), dtype=torch.bfloat16),
            torch.empty((64,), dtype=torch.float32),
            torch.empty((256, 64), dtype=torch.bfloat16),
        )
        bk_bias = _b2b_bias_side_load._bind_isolated(args_bias)
        facts_bias = bk_bias.config_spec.cute_mma_dag_facts
        assert (
            facts_bias is None
            or facts_bias.tcgen05 is None
            or facts_bias.tcgen05.vertical_chain is None
        )
        assert bk_bias.config_spec.cute_mma_dag_chain_groups is None

        # Explicit invalid configs (warps != 4, n_groups > n_tiles, persistent > 0) reject.
        args_ok = (
            torch.empty((512, 128), dtype=torch.bfloat16),
            torch.empty((64, 128), dtype=torch.bfloat16),
            torch.empty((128, 64), dtype=torch.bfloat16),
        )
        bk_ok = _b2b_relu._bind_isolated(args_ok)
        base = {
            "block_sizes": [128, 64, 128],
            MMA_DAG_KEY: MMA_DAG_TCGEN05,
            MMA_DAG_WARPS_KEY: 4,
            MMA_DAG_STAGES_KEY: 2,
            MMA_DAG_EPILOGUE_KEY: MMA_DAG_EPILOGUE_CHAIN,
            MMA_DAG_CHAIN_GROUPS_KEY: 1,
            "pid_type": "flat",
        }
        with pytest.raises(helion.exc.InvalidConfig):
            bk_ok.config_spec.normalize(
                {**base, MMA_DAG_WARPS_KEY: 8}, _fix_invalid=False
            )
        with pytest.raises(helion.exc.InvalidConfig):
            bk_ok.config_spec.normalize(
                {**base, MMA_DAG_CHAIN_GROUPS_KEY: 4}, _fix_invalid=False
            )
        with pytest.raises(helion.exc.InvalidConfig):
            bk_ok.config_spec.normalize(
                {**base, MMA_DAG_PERSISTENT_KEY: 1}, _fix_invalid=False
            )


def _ref_chain(
    x: torch.Tensor, ws: list[torch.Tensor], act: str, *, mn_major: bool = False
) -> torch.Tensor:
    h = x
    for idx, w in enumerate(ws):
        wt = w if mn_major else w.T
        acc = torch.matmul(h.float(), wt.float()).to(x.dtype)
        if idx < len(ws) - 1:
            hf = acc.float()
            if act == "relu":
                hf = F.relu(hf)
            elif act == "gelu_tanh":
                hf = F.gelu(hf, approximate="tanh")
            elif act == "gelu_erf":
                hf = F.gelu(hf)
            elif act == "silu":
                hf = F.silu(hf)
            h = hf.to(x.dtype)
        else:
            h = acc
    return h


def test_vertical_chain_is_not_taken_behind_a_root_guard() -> None:
    """The chain's kernel renders no root guard (``MmaDagProgram.guard``):
    a chain behind one keeps the owner's other modes and gets no chain
    plan and no chain seed, where its twin without the guard gets both."""
    with gb300_target(), forbid_cuda_work():
        args = (
            torch.empty((256, 32), dtype=torch.bfloat16),
            torch.empty((64, 32), dtype=torch.bfloat16),
            torch.empty((32, 64), dtype=torch.bfloat16),
        )
        guarded = (
            *args,
            torch.ones(1, dtype=torch.int32),
            torch.empty((256, 32), dtype=torch.bfloat16),
        )
        for kernel, kernel_args, chain in (
            (_b2b_relu, args, True),
            (_b2b_relu_behind_a_guard, guarded, False),
        ):
            spec = kernel._bind_isolated(kernel_args).config_spec
            facts = spec.cute_mma_dag_facts
            assert facts is not None and facts.tcgen05 is not None
            assert (facts.tcgen05.vertical_chain is not None) == chain
            seeds = [
                seed
                for seed in spec.compiler_seed_configs
                if seed.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
            ]
            assert bool(seeds) == chain


def test_vertical_chain_keeps_its_partial_k_tiles() -> None:
    # The chain zero-fills the last 16-deep tile of K = 24 with its own TMA
    # box, and so the last 32 columns of N = 40.  A warp seed runs the partial
    # trip of the same K loop under a bound, which must not take the loop from
    # the chain: every seed of the kernel renders.
    with gb300_target(), forbid_cuda_work():
        for k, n in ((24, 40), (40, 32)):
            args = (
                torch.empty((38913, k), dtype=torch.bfloat16),
                torch.empty((64, k), dtype=torch.bfloat16),
                torch.empty((n, 64), dtype=torch.bfloat16),
            )
            bk = _b2b_relu._bind_isolated(args)
            seeds = bk.config_spec.compiler_seed_configs
            assert any(
                seed.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
                for seed in seeds
            )
            for seed in seeds:
                bk.to_code(seed)


@_SM100_GPU
@pytest.mark.cuda
def test_vertical_chain_gpu_mlp5_and_nan_propagation() -> None:
    """5-layer 256-wide MLP matches eager and preserves NaN through max.NaN.bf16x2."""
    torch.manual_seed(0)
    ws = [
        torch.randn((256, 64), device=DEVICE, dtype=torch.bfloat16) * 0.125,
        torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
        torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
        torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
        torch.randn((64, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
    ]
    x = torch.randn((512, 64), device=DEVICE, dtype=torch.bfloat16) * 0.125
    bk = _mlp5_relu._bind_isolated((x, *ws))
    chain_seed = next(
        s
        for s in bk.config_spec.compiler_seed_configs
        if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
    )
    compiled = bk.compile_config(chain_seed)
    out = compiled(x, *ws)
    ref = _ref_chain(x, ws, "relu")
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=2e-2)
    # Verify NaN propagates through packed max.NaN.bf16x2 rather than turning into 0.
    x_nan = x.clone()
    x_nan[0, 0] = float("nan")
    out_nan = compiled(x_nan, *ws)
    assert torch.isnan(out_nan[0]).all()


@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("act", ["relu", "gelu_tanh", "gelu_erf", "silu"])
def test_vertical_chain_gpu_b2b_activations_and_groups(act: str) -> None:
    """b2b vertical chains with n_groups > 1 match eager across all activations."""
    torch.manual_seed(1)
    kern = {
        "relu": _b2b_relu,
        "gelu_tanh": _b2b_gelu_tanh,
        "gelu_erf": _b2b_gelu_erf,
        "silu": _b2b_silu,
    }[act]
    x = torch.randn((200, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625
    w0 = torch.randn((64, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625
    w1 = torch.randn((512, 64), device=DEVICE, dtype=torch.bfloat16) * 0.125
    bk = kern._bind_isolated((x, w0, w1))
    # Pick a seed with n_groups > 1 to exercise N-tile work splitting + partial M=200 tail.
    chain_seed = next(
        s
        for s in bk.config_spec.compiler_seed_configs
        if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        and s.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1) > 1
    )
    compiled = bk.compile_config(chain_seed)
    out = compiled(x, w0, w1)
    ref = _ref_chain(x, [w0, w1], act)
    torch.testing.assert_close(out, ref, atol=5e-2, rtol=2e-2)
    # Also verify numerical parity on the non-chain (warp/region-tcgen05) seed
    # admitted by allow_multi_branch=True and fused GELU in _is_pointwise
    # (using a whole-tile M=256 so warp/region-tcgen05 seeds are active).
    if act != "relu":
        x_w = torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625
        bk_w = kern._bind_isolated((x_w, w0, w1))
        other_seed = next(
            s
            for s in bk_w.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_KEY) == MMA_DAG_WARP
            or (
                s.config.get(MMA_DAG_KEY) == MMA_DAG_TCGEN05
                and s.config.get(MMA_DAG_EPILOGUE_KEY) != MMA_DAG_EPILOGUE_CHAIN
            )
        )
        out_other = bk_w.compile_config(other_seed)(x_w, w0, w1)
        torch.testing.assert_close(
            out_other, _ref_chain(x_w, [w0, w1], act), atol=5e-2, rtol=2e-2
        )


@_SM100_GPU
@pytest.mark.cuda
def test_vertical_chain_gpu_mn_major_fp16() -> None:
    """MN-major weights and fp16 operands match eager on SM100+."""
    torch.manual_seed(2)
    x = torch.randn((256, 128), device=DEVICE, dtype=torch.float16) * 0.08
    w0 = torch.randn((128, 64), device=DEVICE, dtype=torch.float16) * 0.08
    w1 = torch.randn((64, 256), device=DEVICE, dtype=torch.float16) * 0.12
    bk = _b2b_relu_mn_major._bind_isolated((x, w0, w1))
    chain_seed = next(
        s
        for s in bk.config_spec.compiler_seed_configs
        if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
    )
    compiled = bk.compile_config(chain_seed)
    out = compiled(x, w0, w1)
    ref = _ref_chain(x, [w0, w1], "relu", mn_major=True)
    torch.testing.assert_close(out, ref, atol=3e-2, rtol=2e-2)


@_SM100_GPU
@pytest.mark.cuda
def test_vertical_chain_gpu_persistent_multi_wave_tails_and_rounded_dot() -> None:
    """Persistent multi-unit loop (at least two units per CTA), M/K/N partial
    tails, and 16-bit rounded-dot epilogue preservation on SM100+."""
    torch.manual_seed(3)
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    # At least two units per CTA (CTA 0 runs three) exercises cross-unit mbarrier
    # phase carry-over and buffer reuse; K=24 (BK1=16) and N=40 (BN=32) exercise
    # TMA zero-fill K/N tails alongside the M tail.
    m = 2 * sm_count * 128 + 1
    x = torch.randn((m, 24), device=DEVICE, dtype=torch.bfloat16) * 0.25
    w0 = torch.randn((64, 24), device=DEVICE, dtype=torch.bfloat16) * 0.25
    w1 = torch.randn((40, 64), device=DEVICE, dtype=torch.bfloat16) * 0.125
    bk = _b2b_relu._bind_isolated((x, w0, w1))
    chain_seed = next(
        s
        for s in bk.config_spec.compiler_seed_configs
        if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        and s.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1) == 1
    )
    compiled = bk.compile_config(chain_seed)
    out = compiled(x, w0, w1)
    ref = _ref_chain(x, [w0, w1], "relu")
    torch.testing.assert_close(out, ref, atol=4e-2, rtol=2e-2)

    # 16-bit rounded dot (torch.matmul) rounds 1 + 2**-9 to 1.0 in bf16 before
    # subtracting 1.0, producing exact 0.0 (unrounded fp32 would leave 2**-9).
    xr = torch.zeros((128, 16), device=DEVICE, dtype=torch.bfloat16)
    xr[:, 0] = 1.0
    xr[:, 1] = 2.0**-9
    w0r = torch.zeros((16, 16), device=DEVICE, dtype=torch.bfloat16)
    w0r[0, 0] = 1.0
    w0r[1, 1] = 1.0
    w1r = torch.zeros((16, 16), device=DEVICE, dtype=torch.bfloat16)
    w1r[:, 0] = 1.0
    w1r[:, 1] = 1.0
    bk_r = _b2b_rounded_matmul_epilogue._bind_isolated((xr, w0r, w1r))
    seed_r = next(
        s
        for s in bk_r.config_spec.compiler_seed_configs
        if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
    )
    out_r = bk_r.compile_config(seed_r)(xr, w0r, w1r)
    assert torch.equal(out_r, torch.zeros_like(out_r))


def test_vertical_chain_hoist_w0_guards_and_pow2_ring_shift() -> None:
    """Single-wave and multi-K1 chains respect weight-hoisting guards, small
    multi-wave chains hoist all weights (num_s2 == 0) or slack layers (W0 + W4),
    and pow2 rings use bitmask/shift phase indexing."""
    with gb300_target(), forbid_cuda_work():
        # Single-wave (M=512 -> 4 M-tiles <= 152 SMs) must NOT hoist any weights.
        args_small_m = (
            torch.empty((512, 64), dtype=torch.bfloat16),
            torch.empty((256, 64), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((64, 256), dtype=torch.bfloat16),
        )
        bk_sm = _mlp5_relu._bind_isolated(args_small_m)
        s_sm = next(
            s
            for s in bk_sm.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
            and s.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1) == 1
        )
        code_sm = bk_sm.to_code(s_sm)
        assert "md_w_hoist_full" not in code_sm
        assert "md_db_h_0_0" not in code_sm
        # Pow2 py ring (depth=2) uses right-shift rather than signed floor-div.
        assert ">> cutlass.Int32(1)" in code_sm

        # Multi-K1 (K1=256 -> k1_tiles=4 > 1) must NOT hoist W0 (nor large W1..W4).
        args_multi_k = (
            torch.empty((65536, 256), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((64, 256), dtype=torch.bfloat16),
        )
        bk_mk = _mlp5_relu._bind_isolated(args_multi_k)
        s_mk = next(
            s
            for s in bk_mk.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
            and s.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1) == 1
        )
        assert "md_w_hoist_full" not in bk_mk.to_code(s_mk)

        # All-weights-resident fast path: 128-wide 5-layer MLP (W0..W4 = 128 KiB)
        # hoists every weight matrix once and eliminates the s2 ring (num_s2 == 0).
        args_all_hoist = (
            torch.empty((65536, 64), dtype=torch.bfloat16),
            torch.empty((128, 64), dtype=torch.bfloat16),
            torch.empty((128, 128), dtype=torch.bfloat16),
            torch.empty((128, 128), dtype=torch.bfloat16),
            torch.empty((128, 128), dtype=torch.bfloat16),
            torch.empty((64, 128), dtype=torch.bfloat16),
        )
        bk_ah = _mlp5_relu._bind_isolated(args_all_hoist)
        s_ah = next(
            s
            for s in bk_ah.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
            and s.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1) == 1
        )
        code_ah = bk_ah.to_code(s_ah)
        assert "md_w_hoist_full" in code_ah
        assert "md_p2_full" not in code_ah
        assert "md_db_h_0_0 = " in code_ah
        assert "md_db_h_4_1 = " in code_ah

        # Partial multi-layer hoist: narrow N=16 final layer (W4 = 8 KiB) packs
        # into leftover SMEM alongside W0 (32 KiB) and s2=3.
        args_slack_hoist = (
            torch.empty((65536, 64), dtype=torch.bfloat16),
            torch.empty((256, 64), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((256, 256), dtype=torch.bfloat16),
            torch.empty((16, 256), dtype=torch.bfloat16),
        )
        bk_sh = _mlp5_relu._bind_isolated(args_slack_hoist)
        s_sh = next(
            s
            for s in bk_sh.config_spec.compiler_seed_configs
            if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
            and s.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1) == 1
        )
        code_sh = bk_sh.to_code(s_sh)
        assert (
            "md_p2_full = cute.arch.alloc_smem(cutlass.Int64, 3, alignment=8)"
            in code_sh
        )
        assert "md_db_h_0_0 = " in code_sh
        assert "md_db_h_4_3 = " in code_sh


@_SM100_GPU
@pytest.mark.cuda
def test_vertical_chain_gpu_hoist_w0_and_non_pow2_s2_ring() -> None:
    """Multi-wave 5-layer MLPs exercising hoisted W0 + s2=3 non-pow2 ring,
    all-weights-resident (num_s2=0), partial slack hoist (W0+W4), M partial
    tails, and cute_pdl=True on SM100+."""
    torch.manual_seed(7)
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    m = 2 * sm_count * 128 + 13
    x = torch.randn((m, 64), device=DEVICE, dtype=torch.bfloat16) * 0.25
    ws = [
        torch.randn((256, 64), device=DEVICE, dtype=torch.bfloat16) * 0.125,
        torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
        torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
        torch.randn((256, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
        torch.randn((64, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
    ]
    bk = _mlp5_relu._bind_isolated((x, *ws))
    seed = next(
        s
        for s in bk.config_spec.compiler_seed_configs
        if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        and s.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1) == 1
    )
    code = bk.to_code(seed)
    assert "md_w_hoist_full" in code
    assert "if md_s2_idx == cutlass.Int32(3):" in code
    out = bk.compile_config(seed)(x, *ws)
    ref = _ref_chain(x, ws, "relu")
    torch.testing.assert_close(out, ref, atol=4e-2, rtol=2e-2)

    # All-weights-resident (128-wide, num_s2 == 0) + M partial tail.
    ws_all = [
        torch.randn((128, 64), device=DEVICE, dtype=torch.bfloat16) * 0.125,
        torch.randn((128, 128), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
        torch.randn((128, 128), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
        torch.randn((128, 128), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
        torch.randn((64, 128), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
    ]
    bk_all = _mlp5_relu._bind_isolated((x, *ws_all))
    seed_all = next(
        s
        for s in bk_all.config_spec.compiler_seed_configs
        if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        and s.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1) == 1
    )
    code_all = bk_all.to_code(seed_all)
    assert "md_p2_full" not in code_all
    assert "md_db_h_4_1 = " in code_all
    out_all = bk_all.compile_config(seed_all)(x, *ws_all)
    ref_all = _ref_chain(x, ws_all, "relu")
    torch.testing.assert_close(out_all, ref_all, atol=4e-2, rtol=2e-2)

    # Partial slack hoist (W0 + W4 hoisted alongside s2=3).
    ws_slack = [
        *ws[:-1],
        torch.randn((16, 256), device=DEVICE, dtype=torch.bfloat16) * 0.0625,
    ]
    bk_sl = _mlp5_relu._bind_isolated((x, *ws_slack))
    seed_sl = next(
        s
        for s in bk_sl.config_spec.compiler_seed_configs
        if s.config.get(MMA_DAG_EPILOGUE_KEY) == MMA_DAG_EPILOGUE_CHAIN
        and s.config.get(MMA_DAG_CHAIN_GROUPS_KEY, 1) == 1
    )
    code_sl = bk_sl.to_code(seed_sl)
    assert "md_db_h_0_0 = " in code_sl
    assert "md_db_h_4_3 = " in code_sl
    out_sl = bk_sl.compile_config(seed_sl)(x, *ws_slack)
    ref_sl = _ref_chain(x, ws_slack, "relu")
    torch.testing.assert_close(out_sl, ref_sl, atol=4e-2, rtol=2e-2)
