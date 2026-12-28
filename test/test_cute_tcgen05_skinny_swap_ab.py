"""CPU tests for dense ``tcgen05_swap_ab`` (N,M orientation on skinny-M matmuls)."""

from __future__ import annotations

import random

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import TCGEN05_SWAP_AB_CONFIG_KEY
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_row_reduction import mm_acc_stats
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _plain_mm(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bias_silu_mm(x: torch.Tensor, b: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = torch.nn.functional.silu(
            acc + bias[tile_n].to(torch.float32)
        ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _residual_mm(x: torch.Tensor, b: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + res[tile_m, tile_n].to(torch.float32)).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bmm_plain(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    batch, m, k = x.size()
    n = b.size(2)
    out = torch.empty([batch, m, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, x[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_mm(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_rowwise_mm(
    x: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    sa1 = sa.reshape(m)
    sb1 = sb.reshape(n)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = (acc * sa1[tile_m][:, None] * sb1[tile_n]).to(
            torch.bfloat16
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_transposed_b_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], w[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _fp8_tensorwise_bias_mm(
    x: torch.Tensor,
    b: torch.Tensor,
    sa: float,
    sb: float,
    bias: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        y = acc * sa * sb + bias[tile_n].to(torch.float32)
        out[tile_m, tile_n] = torch.nn.functional.gelu(y).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bf16_colvec_rowvec_mm(
    x: torch.Tensor, b: torch.Tensor, rs: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (
            acc * rs[tile_m][:, None] + bias[tile_n].to(torch.float32)
        ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bf16_hl_dot_mm(
    x: torch.Tensor, b: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = torch.nn.functional.silu(
            acc + bias[tile_n].to(torch.float32)
        ).to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bf16_hl_dot_no_acc(x: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + hl.dot(x[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _transposed_a_mm(xt: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    k, m = xt.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=xt.dtype, device=xt.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, xt[tile_k, tile_m].T, b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(xt.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _two_matmul_gated(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = w1.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc2 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc1 = torch.addmm(acc1, x[tile_m, tile_k], w1[tile_k, tile_n])
            acc2 = torch.addmm(acc2, x[tile_m, tile_k], w2[tile_k, tile_n])
        out[tile_m, tile_n] = (torch.nn.functional.silu(acc1) * acc2).to(x.dtype)
    return out


def _bind_plain(
    m: int,
    n: int,
    k: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    a_col_major: bool = False,
    b_col_major: bool = True,
) -> helion.runtime.kernel.BoundKernel:
    x = (
        torch.empty((k, m), dtype=dtype).T
        if a_col_major
        else torch.empty((m, k), dtype=dtype)
    )
    b = (
        torch.empty((n, k), dtype=dtype).T
        if b_col_major
        else torch.empty((k, n), dtype=dtype)
    )
    return _plain_mm._bind_isolated((x, b))


def test_dense_swap_ab_search_eligibility_and_seeds() -> None:
    with gb300_target(), forbid_cuda_work():
        for m in (1, 16, 63):
            bound = _bias_silu_mm._bind_isolated(
                (
                    torch.empty((m, 4096), dtype=torch.bfloat16),
                    torch.empty((4096, 4096), dtype=torch.bfloat16).T,
                    torch.empty((4096,), dtype=torch.bfloat16),
                )
            )
            state = bound.config_spec.tcgen05
            assert state.dense_swap_ab_eligible
            assert surface.dense_swap_ab_search_enabled(state)
            assert not state.output_edge_persistent_admitted
            assert TCGEN05_SWAP_AB_CONFIG_KEY in bound.config_spec._flat_fields()
            seeds = bound.config_spec.compiler_seed_configs
            swap_seeds = [s for s in seeds if s.config.get(TCGEN05_SWAP_AB_CONFIG_KEY)]
            assert swap_seeds
            assert any(
                s.config.get(TCGEN05_SWAP_AB_CONFIG_KEY) is True for s in seeds[:4]
            )
            for seed in swap_seeds:
                cfg = dict(bound.config_spec.default_config().config) | dict(
                    seed.config
                )
                bound.config_spec.normalize(cfg, _fix_invalid=False)

        # M=64 16-bit wide-N shapes (N >= 8192, both N % 128 == 0 and partial
        # 64-row N % 128 == 64 like 30528) admit swapped 2-CTA 128x64x{128,64}
        # seeds (surviving ConfigGeneration.seed_flat_config_pairs / repair)
        # while keeping default_config() plain (swap_ab=False, cluster_m=1);
        # narrower M=64 (N < 8192) stays completely ineligible (zero search
        # overhead), and M < 64 refuses cluster_m=2 while M=64 refuses cm=1.
        for n_wide, k_wide in ((28672, 4096), (30528, 768)):
            b64 = _bind_plain(m=64, n=n_wide, k=k_wide)
            assert surface.dense_swap_ab_search_enabled(b64.config_spec.tcgen05)
            dc64 = b64.config_spec.default_config()
            assert dc64.config.get(TCGEN05_SWAP_AB_CONFIG_KEY) is not True
            sw64 = [
                s
                for s in b64.config_spec.compiler_seed_configs
                if s.config.get(TCGEN05_SWAP_AB_CONFIG_KEY) is True
            ]
            assert sw64 and sw64[0].config["tcgen05_cluster_m"] == 2
            assert sw64[0].config["block_sizes"] == [64, 128, 128]
            assert sw64[0].config["tcgen05_ab_stages"] == 8
            for seed in sw64:
                cfg64 = dict(dc64.config) | dict(seed.config)
                b64.config_spec.normalize(dict(cfg64), _fix_invalid=False)
                b64.config_spec.normalize(cfg64, _fix_invalid=True)
                assert cfg64[TCGEN05_SWAP_AB_CONFIG_KEY] is True
                assert cfg64["tcgen05_cluster_m"] == 2
                assert cfg64["tcgen05_ab_stages"] == seed.config["tcgen05_ab_stages"]
            # Autotuner seed transfer preserves 2-CTA cluster_m=2 and ab=8.
            flat_pairs = ConfigGeneration(b64.config_spec).seed_flat_config_pairs()
            assert any(
                cfg.config.get(TCGEN05_SWAP_AB_CONFIG_KEY) is True
                and cfg.config.get("tcgen05_cluster_m") == 2
                and cfg.config.get("tcgen05_ab_stages") == 8
                and cfg.config["block_sizes"] == [64, 128, 128]
                for _flat, cfg in flat_pairs
            )
            # Generated code uses role-local CtaGroup.TWO (128, 64, 128) + TMA store.
            src64 = b64.to_code(sw64[0])
            assert "CtaGroup.TWO" in src64
            assert "tcgen05_role_local_0" in src64
            assert "make_smem_layout_a(tiled_mma, (128, 64, 128)" in src64
            assert "_helion_tcgen05_persistent_total_tiles" not in src64
            # Plain cm=2 repairs to cm=1; M=64 swapped cm=1 is strictly refused.
            plain_cm2 = dict(dc64.config) | {
                TCGEN05_SWAP_AB_CONFIG_KEY: False,
                "tcgen05_cluster_m": 2,
            }
            b64.config_spec.normalize(plain_cm2, _fix_invalid=True)
            assert plain_cm2["tcgen05_cluster_m"] == 1
            with pytest.raises(helion.exc.InvalidConfig, match="2-CTA"):
                b64.config_spec.normalize(
                    dict(dc64.config)
                    | {
                        "block_sizes": [64, 64, 128],
                        "pid_type": "persistent_interleaved",
                        "tcgen05_persistence_model": "static_persistent",
                        "tcgen05_cluster_m": 1,
                        TCGEN05_SWAP_AB_CONFIG_KEY: True,
                    },
                    _fix_invalid=False,
                )
        # Strict validator rejects 2-CTA swapped below M=64 (M=56 > 48 uses dense_swap_ab).
        b56 = _bind_plain(m=56, n=4096, k=4096)
        assert surface.dense_swap_ab_search_enabled(b56.config_spec.tcgen05)
        with pytest.raises(helion.exc.InvalidConfig, match="one-CTA"):
            b56.config_spec.normalize(
                dict(b56.config_spec.default_config().config)
                | {
                    "block_sizes": [64, 128, 128],
                    "pid_type": "persistent_interleaved",
                    "tcgen05_persistence_model": "static_persistent",
                    "tcgen05_cluster_m": 2,
                    "tcgen05_split_k": 1,
                    TCGEN05_SWAP_AB_CONFIG_KEY: True,
                },
                _fix_invalid=False,
            )

        # Ineligible cases: M > 64, narrower M=64 (N < 8192), M=64 FP8, N/K not
        # divisible by 64, fp32, column-major A, and batched rank-3.
        for kwargs in (
            {"m": 65, "n": 8192, "k": 4096},
            {"m": 64, "n": 4096, "k": 4096},
            {"m": 64, "n": 1024, "k": 1024},
            {"m": 128, "n": 4096, "k": 4096},
            {"m": 1, "n": 96, "k": 4096},
            {"m": 1, "n": 4096, "k": 96},
            {"m": 1, "n": 4096, "k": 4096, "dtype": torch.float32},
            {"m": 16, "n": 4096, "k": 4096, "a_col_major": True},
        ):
            bound = _bind_plain(**kwargs)
            assert not surface.dense_swap_ab_search_enabled(bound.config_spec.tcgen05)
            if kwargs["m"] == 64:
                assert (
                    TCGEN05_SWAP_AB_CONFIG_KEY not in bound.config_spec._flat_fields()
                )
        fp8_m64 = _fp8_mm._bind_isolated(
            (
                torch.empty((64, 4096), dtype=torch.float8_e4m3fn),
                torch.empty((8192, 4096), dtype=torch.float8_e4m3fn).T,
            )
        )
        assert not surface.dense_swap_ab_search_enabled(fp8_m64.config_spec.tcgen05)

        # Accumulating hl.dot(..., acc=acc) is eligible for both 16-bit and
        # K-major FP8 e4m3; non-accumulating hl.dot(a, b) is not.
        bf16_dot_bound = _bf16_hl_dot_mm._bind_isolated(
            (
                torch.empty((16, 4096), dtype=torch.bfloat16),
                torch.empty((4096, 4096), dtype=torch.bfloat16).T,
                torch.empty((4096,), dtype=torch.bfloat16),
            )
        )
        assert surface.dense_swap_ab_search_enabled(bf16_dot_bound.config_spec.tcgen05)
        no_acc_bound = _bf16_hl_dot_no_acc._bind_isolated(
            (
                torch.empty((16, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16).T,
            )
        )
        assert not surface.dense_swap_ab_search_enabled(
            no_acc_bound.config_spec.tcgen05
        )

        # FP8 e4m3 skinny-M with K-major A & B and K % 128 == 0 is eligible
        # (with bm >= 16, bk == 128); N-major B and K % 128 != 0 stay ineligible.
        for m_fp8 in (1, 16, 63):
            fp8_bound = _fp8_mm._bind_isolated(
                (
                    torch.empty((m_fp8, 4096), dtype=torch.float8_e4m3fn),
                    torch.empty((4096, 4096), dtype=torch.float8_e4m3fn).T,
                )
            )
            fp8_state = fp8_bound.config_spec.tcgen05
            assert fp8_state.dense_swap_ab_eligible
            assert surface.dense_swap_ab_search_enabled(fp8_state)
            assert TCGEN05_SWAP_AB_CONFIG_KEY in fp8_bound.config_spec._flat_fields()
            m_id = fp8_state.matmul_block_ids[0]
            assert (
                fp8_bound.config_spec.block_sizes.block_id_lookup(m_id).min_size == 16
            )
            fp8_swap_seeds = [
                s
                for s in fp8_bound.config_spec.compiler_seed_configs
                if s.config.get(TCGEN05_SWAP_AB_CONFIG_KEY)
            ]
            assert fp8_swap_seeds
            for seed in fp8_swap_seeds:
                assert seed.config["block_sizes"][0] >= 16
                assert seed.config["block_sizes"][2] == 128
                cfg = dict(fp8_bound.config_spec.default_config().config) | dict(
                    seed.config
                )
                fp8_bound.config_spec.normalize(cfg, _fix_invalid=False)

        # In-kernel .T on contiguous (N, K) FP8 weight is K-major logical B.
        fp8_tb_bound = _fp8_transposed_b_mm._bind_isolated(
            (
                torch.empty((16, 4096), dtype=torch.float8_e4m3fn),
                torch.empty((4096, 4096), dtype=torch.float8_e4m3fn),
            )
        )
        assert surface.dense_swap_ab_search_enabled(fp8_tb_bound.config_spec.tcgen05)

        # Ineligible FP8 cases: N-major contiguous (K, N) B and K % 128 != 0.
        fp8_nmajor_bound = _fp8_mm._bind_isolated(
            (
                torch.empty((16, 4096), dtype=torch.float8_e4m3fn),
                torch.empty((4096, 4096), dtype=torch.float8_e4m3fn),
            )
        )
        assert not surface.dense_swap_ab_search_enabled(
            fp8_nmajor_bound.config_spec.tcgen05
        )
        fp8_k64_bound = _fp8_mm._bind_isolated(
            (
                torch.empty((16, 192), dtype=torch.float8_e4m3fn),
                torch.empty((256, 192), dtype=torch.float8_e4m3fn).T,
            )
        )
        assert not surface.dense_swap_ab_search_enabled(
            fp8_k64_bound.config_spec.tcgen05
        )

        bmm_bound = _bmm_plain._bind_isolated(
            (
                torch.empty((4, 1, 256), dtype=torch.bfloat16),
                torch.empty((4, 256, 256), dtype=torch.bfloat16),
            )
        )
        assert not surface.dense_swap_ab_search_enabled(bmm_bound.config_spec.tcgen05)

        # In-kernel transpose of contiguous (K, M) makes logical A col-major
        # (strides (1, 16) at M=16), which is ineligible for dense swap-AB.
        trans_a_bound = _transposed_a_mm._bind_isolated(
            (
                torch.empty((256, 16), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16).T,
            )
        )
        assert not trans_a_bound.config_spec.tcgen05.dense_swap_ab_eligible
        assert not surface.dense_swap_ab_search_enabled(
            trans_a_bound.config_spec.tcgen05
        )

        # Multi-matmul (gated MLP) and row-reduction kernels must neither expose
        # the knob nor widen the M search floor below 64.
        gated_bound = _two_matmul_gated._bind_isolated(
            (
                torch.empty((16, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16).T,
                torch.empty((256, 256), dtype=torch.bfloat16).T,
            )
        )
        assert not gated_bound.config_spec.tcgen05.dense_swap_ab_eligible
        assert not surface.dense_swap_ab_search_enabled(gated_bound.config_spec.tcgen05)
        if gated_bound.config_spec.tcgen05.matmul_block_ids is not None:
            m_id = gated_bound.config_spec.tcgen05.matmul_block_ids[0]
            assert (
                gated_bound.config_spec.block_sizes.block_id_lookup(m_id).min_size >= 64
            )

        row_red_bound = mm_acc_stats._bind_isolated(
            (
                torch.empty((16, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16).T,
                torch.empty((16, 4), dtype=torch.float32),
                torch.empty((16, 4), dtype=torch.float32),
                torch.empty((16, 4), dtype=torch.float32),
            )
        )
        assert not row_red_bound.config_spec.tcgen05.dense_swap_ab_eligible
        assert not surface.dense_swap_ab_search_enabled(
            row_red_bound.config_spec.tcgen05
        )
        assert row_red_bound.config_spec.tcgen05.matmul_block_ids is not None
        rr_m_id = row_red_bound.config_spec.tcgen05.matmul_block_ids[0]
        assert (
            row_red_bound.config_spec.block_sizes.block_id_lookup(rr_m_id).min_size
            >= 64
        )
        rr_bad = dict(row_red_bound.config_spec.default_config().config) | {
            "block_sizes": [16, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_ab_stages": 4,
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
        with pytest.raises((exc.InvalidConfig, exc.BackendUnsupported)):
            row_red_bound.to_code(helion.Config(**rr_bad))


def test_dense_swap_ab_normalization_refusals_and_fuzz() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = _bind_plain(1, 192, 192)
        spec = bound.config_spec
        base = dict(spec.default_config().config)

        # Non-swapped tcgen05 clamps bm < 64 back to 64 in both strict and
        # fix_invalid=True normalization so existing provided configs still work.
        small_non_swap = dict(base)
        small_non_swap["block_sizes"] = [8, 64, 64]
        small_non_swap[TCGEN05_SWAP_AB_CONFIG_KEY] = False
        if "cute_matmul_family" in small_non_swap:
            small_non_swap["cute_matmul_family"] = "tcgen05"
        strict_non_swap = dict(small_non_swap)
        spec.normalize(strict_non_swap, _fix_invalid=False)
        assert strict_non_swap["block_sizes"][0] == 64
        repaired_non_swap = dict(small_non_swap)
        spec.normalize(repaired_non_swap, _fix_invalid=True)
        assert repaired_non_swap["block_sizes"][0] == 64

        # Non-swapped persistent one-CTA on partial M flattens to flat.
        pers_non_swap = dict(base)
        pers_non_swap["block_sizes"] = [64, 64, 64]
        pers_non_swap["pid_type"] = "persistent_interleaved"
        pers_non_swap["tcgen05_persistence_model"] = "static_persistent"
        pers_non_swap[TCGEN05_SWAP_AB_CONFIG_KEY] = False
        if "tcgen05_split_k" in pers_non_swap:
            pers_non_swap["tcgen05_split_k"] = 1
        spec.normalize(pers_non_swap, _fix_invalid=True)
        assert pers_non_swap["pid_type"] == "flat"

        # Invalid swap-AB combinations fail strict refusal: bn=128 / bk=128 not
        # dividing N=192 / K=192, cluster_m=2, split_k=2, dynamic_clc, and
        # explicit epi subtile.
        valid_swap = dict(base) | {
            "block_sizes": [8, 64, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_ab_stages": 4,
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
        if "tcgen05_split_k" in valid_swap:
            valid_swap["tcgen05_split_k"] = 1
        spec.normalize(dict(valid_swap), _fix_invalid=False)

        for override in (
            {"block_sizes": [8, 128, 64]},
            {"block_sizes": [8, 64, 128]},
            {"tcgen05_cluster_m": 2},
            {"tcgen05_split_k": 2},
            {"tcgen05_persistence_model": "dynamic_clc"},
            {"tcgen05_epi_subtile_n": 32},
        ):
            bad = dict(valid_swap) | override
            assert repair.dense_swap_ab_refusal(spec.tcgen05, bad) is not None
            with pytest.raises(exc.InvalidConfig):
                spec.normalize(bad, _fix_invalid=False)

        # With cute_flat_edge_tma=False, flat partial-M swap-AB is refused in
        # strict normalization, repaired to persistent under fix_invalid=True,
        # and refused at direct codegen.
        no_edge_tma_kernel = helion.kernel(
            _plain_mm.fn,
            backend="cute",
            static_shapes=True,
            cute_flat_edge_tma=False,
        )
        bound_no_fet = no_edge_tma_kernel._bind_isolated(
            (
                torch.empty((1, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16).T,
            )
        )
        flat_swap = dict(bound_no_fet.config_spec.default_config().config) | {
            "block_sizes": [8, 64, 64],
            "pid_type": "flat",
            "tcgen05_persistence_model": "non_persistent",
            "tcgen05_ab_stages": 4,
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
        if "tcgen05_split_k" in flat_swap:
            flat_swap["tcgen05_split_k"] = 1
        assert (
            repair.dense_swap_ab_refusal(bound_no_fet.config_spec.tcgen05, flat_swap)
            is not None
        )
        with pytest.raises(exc.InvalidConfig):
            bound_no_fet.config_spec.normalize(dict(flat_swap), _fix_invalid=False)
        repaired_flat = dict(flat_swap)
        bound_no_fet.config_spec.normalize(repaired_flat, _fix_invalid=True)
        assert repaired_flat["pid_type"] == "persistent_interleaved"
        assert repaired_flat["tcgen05_persistence_model"] == "static_persistent"
        bound_no_fet.config_spec.normalize(dict(repaired_flat), _fix_invalid=False)
        with pytest.raises((exc.InvalidConfig, exc.BackendUnsupported)):
            bound_no_fet.to_code(helion.Config(**flat_swap))

        # Randomized search-space repair is strict-valid and idempotent.
        rng = random.Random(7)
        for _ in range(150):
            cand = dict(base)
            cand["block_sizes"] = [
                rng.choice([8, 16, 32, 64, 128, 256]) for _ in range(3)
            ]
            cand[TCGEN05_SWAP_AB_CONFIG_KEY] = rng.choice([True, False])
            cand["pid_type"] = rng.choice(
                ["flat", "persistent_interleaved", "persistent_blocked"]
            )
            cand["tcgen05_ab_stages"] = rng.choice([2, 3, 6, 11, 12])
            if "tcgen05_split_k" in cand:
                cand["tcgen05_split_k"] = rng.choice([1, 2, 4])
            spec.normalize(cand, _fix_invalid=True)
            snapshot = dict(cand)
            spec.normalize(cand, _fix_invalid=False)
            assert cand == snapshot


def test_dense_swap_ab_codegen_structure() -> None:
    with gb300_target(), forbid_cuda_work():
        # M=1 bias + silu, transposed B (b_k_major=True -> physical a_k_major=True).
        x = torch.empty((1, 4096), dtype=torch.bfloat16)
        wt = torch.empty((4096, 4096), dtype=torch.bfloat16).T
        bias = torch.empty((4096,), dtype=torch.bfloat16)
        bound = _bias_silu_mm._bind_isolated((x, wt, bias))
        swap_seed = next(
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get(TCGEN05_SWAP_AB_CONFIG_KEY)
        )
        cfg = dict(bound.config_spec.default_config().config) | dict(swap_seed.config)
        bound.config_spec.normalize(cfg, _fix_invalid=False)
        code = bound.to_code(helion.Config(**cfg))
        assert "'kind': 'tcgen05_ab_tma'" in code
        assert "'kind': 'tcgen05_d_tma'" not in code
        assert "'m_size': 4096, 'n_size': 1" in code
        assert "'lhs_tma_order': (1, 0), 'rhs_tma_order': (0, 1)" in code
        assert "'lhs_idx': 0, 'rhs_idx': 1" in code
        assert "), b, x, out, bias, block=(32, 6, 1))" in code
        assert "block=(32, 6, 1)" in code
        assert "cute.select(out.layout, mode=[1, 0])" in code
        assert "stride=(1, 0)" in code
        assert "tile_offset_0 < cutlass.Int32(1)" in code
        assert "tile_offset_1 + cutlass.Int32(64) <= cutlass.Int32(4096)" in code

        # Contiguous B (b_k_major=False -> physical a_k_major=False).
        bound_c = _plain_mm._bind_isolated(
            (
                torch.empty((16, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16),
            )
        )
        cfg_c = dict(bound_c.config_spec.default_config().config) | {
            "block_sizes": [16, 64, 128],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_ab_stages": 4,
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
        if "tcgen05_split_k" in cfg_c:
            cfg_c["tcgen05_split_k"] = 1
        bound_c.config_spec.normalize(cfg_c, _fix_invalid=False)
        code_c = bound_c.to_code(helion.Config(**cfg_c))
        assert "'a_k_major': False" in code_c
        assert "'kind': 'tcgen05_d_tma'" not in code_c

        # 2-D residual add transposes the aux view strides.
        bound_res = _residual_mm._bind_isolated(
            (
                torch.empty((5, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16).T,
                torch.empty((5, 256), dtype=torch.bfloat16),
            )
        )
        cfg_res = dict(bound_res.config_spec.default_config().config) | {
            "block_sizes": [8, 64, 128],
            "pid_type": "flat",
            "tcgen05_ab_stages": 4,
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
        if "tcgen05_split_k" in cfg_res:
            cfg_res["tcgen05_split_k"] = 1
        bound_res.config_spec.normalize(cfg_res, _fix_invalid=False)
        code_res = bound_res.to_code(helion.Config(**cfg_res))
        assert "cute.make_layout((256, 5), stride=(1, 256))" in code_res
        assert "cute.select(out.layout, mode=[1, 0])" in code_res


def test_dense_swap_ab_direct_aux_wait_placement() -> None:
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((16, 256), dtype=torch.bfloat16)
        wt = torch.empty((256, 256), dtype=torch.bfloat16).T
        bound = _residual_mm._bind_isolated((x, wt, torch.empty_like(x)))
        spec = bound.config_spec
        seed = next(
            s for s in spec.compiler_seed_configs if s.config.get("tcgen05_swap_ab")
        )
        for placement in ("post_acc_wait", "pre_acc_wait"):
            cfg = (
                dict(spec.default_config().config)
                | dict(seed.config)
                | {
                    "tcgen05_c_store_mode": "direct",
                    "tcgen05_aux_load_placement": placement,
                }
            )
            spec.normalize(cfg, _fix_invalid=True)
            assert cfg["tcgen05_swap_ab"]
            assert cfg["tcgen05_aux_load_placement"] == placement
            spec.normalize(cfg, _fix_invalid=False)
            code = bound.to_code(helion.Config(**cfg))
            assert "cute.make_layout((256, 16), stride=(1, 256))" in code
            load = code.index("cute.autovec_copy(tcgen05_tTR_gAux_subtile_0")
            wait = code.index("tcgen05_acc_pipeline.consumer_wait(")
            copy = code.index("cute.copy(tcgen05_tiled_copy_t2r, tcgen05_tTR_tAcc_mn")
            if placement == "pre_acc_wait":
                assert load < wait < copy
            else:
                assert wait < copy < load


@pytest.mark.parametrize(
    ("m", "aux", "store"),
    [
        (5, True, "direct"),
        (16, False, "direct"),
        (16, True, "normal"),
        (64, True, "direct"),
    ],
)
def test_dense_swap_ab_pre_wait_refusal(m: int, aux: bool, store: str) -> None:
    with gb300_target(), forbid_cuda_work():
        n = 16384 if m == 64 else 256
        x = torch.empty((m, 256), dtype=torch.bfloat16)
        wt = torch.empty((n, 256), dtype=torch.bfloat16).T
        if aux:
            res = torch.empty((m, n), dtype=torch.bfloat16)
            bound = _residual_mm._bind_isolated((x, wt, res))
        else:
            bound = _plain_mm._bind_isolated((x, wt))
        spec = bound.config_spec
        seed = next(
            s for s in spec.compiler_seed_configs if s.config.get("tcgen05_swap_ab")
        )
        cfg = (
            dict(spec.default_config().config)
            | dict(seed.config)
            | {
                "tcgen05_c_store_mode": store,
                "tcgen05_aux_load_placement": "pre_acc_wait",
            }
        )
        with pytest.raises(exc.InvalidConfig, match="post_acc_wait"):
            spec.normalize(dict(cfg), _fix_invalid=False)
        spec.normalize(cfg, _fix_invalid=True)
        assert cfg["tcgen05_swap_ab"]
        assert cfg["tcgen05_aux_load_placement"] == "post_acc_wait"
        spec.normalize(cfg, _fix_invalid=False)


def test_dense_swap_ab_fp8_normalization_and_rowwise_codegen() -> None:
    with gb300_target(), forbid_cuda_work():
        # FP8 rowwise scaling (1 colvec + 1 rowvec) at bm=32 (where
        # prefer_simt_narrow_store is False) must stay on direct transposed
        # SIMT store instead of trying hoisted 1-rowvec TMA store, which would
        # reject the extra colvec operand.
        bound_m32 = _fp8_rowwise_mm._bind_isolated(
            (
                torch.empty((32, 4096), dtype=torch.float8_e4m3fn),
                torch.empty((14336, 4096), dtype=torch.float8_e4m3fn).T,
                torch.empty((32, 1), dtype=torch.float32),
                torch.empty((1, 14336), dtype=torch.float32),
            )
        )
        cfg_m32 = dict(bound_m32.config_spec.default_config().config) | {
            "block_sizes": [32, 128, 128],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_ab_stages": 8,
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
        if "tcgen05_split_k" in cfg_m32:
            cfg_m32["tcgen05_split_k"] = 1
        bound_m32.config_spec.normalize(dict(cfg_m32), _fix_invalid=False)
        code_m32 = bound_m32.to_code(helion.Config(**cfg_m32))
        assert "'kind': 'tcgen05_ab_tma'" in code_m32
        assert "'kind': 'tcgen05_d_tma'" not in code_m32
        assert "'m_size': 14336, 'n_size': 32" in code_m32
        assert "cute.select(out.layout, mode=[1, 0])" in code_m32

        # Positive TMA-store check: FP8 tensorwise scaling (runtime scalars +
        # single 1-D rowvec bias) at bm=32 takes the 1-CTA hoisted-bias
        # TMA-store path (at bm=16, prefer_simt_narrow_store keeps SIMT store).
        tw_bound = _fp8_tensorwise_bias_mm._bind_isolated(
            (
                torch.empty((32, 4096), dtype=torch.float8_e4m3fn),
                torch.empty((14336, 4096), dtype=torch.float8_e4m3fn).T,
                0.5,
                0.25,
                torch.empty((14336,), dtype=torch.bfloat16),
            )
        )
        tw_cfg = dict(tw_bound.config_spec.default_config().config) | {
            "block_sizes": [32, 128, 128],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_ab_stages": 8,
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
        if "tcgen05_split_k" in tw_cfg:
            tw_cfg["tcgen05_split_k"] = 1
        tw_bound.config_spec.normalize(dict(tw_cfg), _fix_invalid=False)
        tw_code = tw_bound.to_code(helion.Config(**tw_cfg))
        assert "'kind': 'tcgen05_d_tma'" in tw_code
        assert "'d_transposed': True" in tw_code

        # M=16 FP8 rowwise decode codegen & normalization checks.
        bound = _fp8_rowwise_mm._bind_isolated(
            (
                torch.empty((16, 4096), dtype=torch.float8_e4m3fn),
                torch.empty((14336, 4096), dtype=torch.float8_e4m3fn).T,
                torch.empty((16, 1), dtype=torch.float32),
                torch.empty((1, 14336), dtype=torch.float32),
            )
        )
        spec = bound.config_spec
        base = dict(spec.default_config().config)
        valid_fp8 = dict(base) | {
            "block_sizes": [16, 128, 128],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_ab_stages": 9,
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
        if "tcgen05_split_k" in valid_fp8:
            valid_fp8["tcgen05_split_k"] = 1
        spec.normalize(dict(valid_fp8), _fix_invalid=False)
        code = bound.to_code(helion.Config(**valid_fp8))
        assert "'kind': 'tcgen05_ab_tma'" in code
        assert "'kind': 'tcgen05_d_tma'" not in code
        assert "'m_size': 14336, 'n_size': 16" in code
        assert "cute.select(out.layout, mode=[1, 0])" in code

        # Regression guard for 16-bit mixed colvec + 1-rowvec epilogues at
        # swapped bm=128, logical bm=16: must also stay on direct transposed
        # SIMT store instead of failing in store_epilogue.py.
        bf16_mixed_bound = _bf16_colvec_rowvec_mm._bind_isolated(
            (
                torch.empty((16, 4096), dtype=torch.bfloat16),
                torch.empty((4096, 4096), dtype=torch.bfloat16).T,
                torch.empty((16,), dtype=torch.float32),
                torch.empty((4096,), dtype=torch.bfloat16),
            )
        )
        bf16_mixed_cfg = dict(bf16_mixed_bound.config_spec.default_config().config) | {
            "block_sizes": [16, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_ab_stages": 4,
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
        if "tcgen05_split_k" in bf16_mixed_cfg:
            bf16_mixed_cfg["tcgen05_split_k"] = 1
        bf16_mixed_bound.config_spec.normalize(dict(bf16_mixed_cfg), _fix_invalid=False)
        bf16_mixed_code = bf16_mixed_bound.to_code(helion.Config(**bf16_mixed_cfg))
        assert "'kind': 'tcgen05_d_tma'" not in bf16_mixed_code
        assert "cute.select(out.layout, mode=[1, 0])" in bf16_mixed_code

        # Accumulating 16-bit hl.dot(..., acc=acc) compiles cleanly on skinny swap-AB.
        bf16_dot_bound = _bf16_hl_dot_mm._bind_isolated(
            (
                torch.empty((16, 4096), dtype=torch.bfloat16),
                torch.empty((4096, 4096), dtype=torch.bfloat16).T,
                torch.empty((4096,), dtype=torch.bfloat16),
            )
        )
        bf16_dot_cfg = dict(bf16_dot_bound.config_spec.default_config().config) | {
            "block_sizes": [16, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_ab_stages": 4,
            TCGEN05_SWAP_AB_CONFIG_KEY: True,
        }
        if "tcgen05_split_k" in bf16_dot_cfg:
            bf16_dot_cfg["tcgen05_split_k"] = 1
        bf16_dot_bound.config_spec.normalize(dict(bf16_dot_cfg), _fix_invalid=False)
        bf16_dot_code = bf16_dot_bound.to_code(helion.Config(**bf16_dot_cfg))
        assert "'kind': 'tcgen05_d_tma'" in bf16_dot_code
        assert "'d_transposed': True" in bf16_dot_code

        # FP8 refuses bm=8 and bk=64 strictly and repairs them to bm=16, bk=128.
        for bad_blocks in ([8, 128, 128], [16, 128, 64]):
            bad = dict(valid_fp8) | {"block_sizes": bad_blocks}
            assert repair.dense_swap_ab_refusal(spec.tcgen05, bad) is not None
            with pytest.raises(exc.InvalidConfig):
                spec.normalize(dict(bad), _fix_invalid=False)
            repaired = dict(bad)
            spec.normalize(repaired, _fix_invalid=True)
            assert repaired["block_sizes"][0] == 16
            assert repaired["block_sizes"][2] == 128
            snapshot = dict(repaired)
            spec.normalize(repaired, _fix_invalid=False)
            assert repaired == snapshot

        # Randomized FP8 repair is strict-valid and idempotent.
        rng = random.Random(19)
        for _ in range(100):
            cand = dict(base)
            cand["block_sizes"] = [rng.choice([16, 32, 64, 128]) for _ in range(3)]
            cand[TCGEN05_SWAP_AB_CONFIG_KEY] = rng.choice([True, False])
            cand["pid_type"] = rng.choice(
                ["flat", "persistent_interleaved", "persistent_blocked"]
            )
            cand["tcgen05_ab_stages"] = rng.choice([2, 6, 11, 12])
            if "tcgen05_split_k" in cand:
                cand["tcgen05_split_k"] = rng.choice([1, 2, 4])
            spec.normalize(cand, _fix_invalid=True)
            snapshot = dict(cand)
            spec.normalize(cand, _fix_invalid=False)
            assert cand == snapshot


def test_dense_swap_ab_refuses_taller_destination_and_device_if() -> None:
    """Destinations larger than (M, N) and contractions under a device-dependent
    if stay off skinny one-CTA tcgen05_swap_ab."""

    @helion.kernel(backend="cute", static_shapes=True)
    def _taller_dest_mm(
        x: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        _, n = b.size()
        for tile_m, tile_n in hl.tile([m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = (acc + bias[tile_n].to(torch.float32)).to(x.dtype)
        return out

    @helion.kernel(backend="cute", static_shapes=True)
    def _device_if_mm(
        x: torch.Tensor, b: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        _, n = b.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile([m, n]):
            if tile_m.begin < rows[0]:
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], b[tile_k, tile_n])
                out[tile_m, tile_n] = acc.to(x.dtype)
        return out

    with gb300_target(), forbid_cuda_work():
        taller = _taller_dest_mm._bind_isolated(
            (
                torch.empty((13, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16).T,
                torch.empty((256,), dtype=torch.bfloat16),
                torch.empty((16, 256), dtype=torch.bfloat16),
            )
        )
        assert taller.config_spec.tcgen05.search_enabled
        assert not taller.config_spec.tcgen05.dense_swap_ab_eligible

        branched = _device_if_mm._bind_isolated(
            (
                torch.empty((1, 4096), dtype=torch.bfloat16),
                torch.empty((4096, 4096), dtype=torch.bfloat16).T,
                torch.empty((1,), dtype=torch.int32),
            )
        )
        assert branched.config_spec.tcgen05.search_enabled
        assert not branched.config_spec.tcgen05.dense_swap_ab_eligible
        assert not surface.dense_swap_ab_search_enabled(branched.config_spec.tcgen05)


def test_dense_swap_ab_caps_bm_when_m_fits_min_tile() -> None:
    """When M <= min swapped tile (8 for 16-bit, 16 for FP8), larger bm values
    only pad empty rows and are refused strictly / repaired to min tile."""
    with gb300_target(), forbid_cuda_work():
        for m_val in (1, 5):
            bound = _plain_mm._bind_isolated(
                (
                    torch.empty((m_val, 4096), dtype=torch.bfloat16),
                    torch.empty((6144, 4096), dtype=torch.bfloat16).T,
                )
            )
            seed = next(
                s
                for s in bound.config_spec.compiler_seed_configs
                if s.config.get(TCGEN05_SWAP_AB_CONFIG_KEY)
            )
            valid = dict(bound.config_spec.default_config().config) | dict(seed.config)
            bound.config_spec.normalize(valid, _fix_invalid=False)
            assert valid["block_sizes"][0] == 8
            bad = dict(valid) | {
                "block_sizes": [16, valid["block_sizes"][1], valid["block_sizes"][2]]
            }
            assert (
                repair.dense_swap_ab_refusal(bound.config_spec.tcgen05, bad) is not None
            )
            with pytest.raises(exc.InvalidConfig):
                bound.config_spec.normalize(dict(bad), _fix_invalid=False)
            repaired = dict(bad)
            bound.config_spec.normalize(repaired, _fix_invalid=True)
            assert repaired[TCGEN05_SWAP_AB_CONFIG_KEY] is True
            assert repaired["block_sizes"][0] == 8

        # M > 8 still admits bm=16.
        bound_m16 = _plain_mm._bind_isolated(
            (
                torch.empty((16, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16).T,
            )
        )
        seed_m16 = next(
            s
            for s in bound_m16.config_spec.compiler_seed_configs
            if s.config.get(TCGEN05_SWAP_AB_CONFIG_KEY)
        )
        ok_m16 = dict(bound_m16.config_spec.default_config().config) | dict(
            seed_m16.config
        )
        ok_m16["block_sizes"] = [16, ok_m16["block_sizes"][1], ok_m16["block_sizes"][2]]
        bound_m16.config_spec.normalize(ok_m16, _fix_invalid=False)
        assert ok_m16["block_sizes"][0] == 16

        # FP8 M=16 caps bm to 16 (refuses bm=32 strictly, repairs to 16).
        bound_fp8 = _fp8_rowwise_mm._bind_isolated(
            (
                torch.empty((16, 256), dtype=torch.float8_e4m3fn),
                torch.empty((256, 256), dtype=torch.float8_e4m3fn).T,
                torch.empty((16,), dtype=torch.float32),
                torch.empty((256,), dtype=torch.float32),
            )
        )
        seed_fp8 = next(
            s
            for s in bound_fp8.config_spec.compiler_seed_configs
            if s.config.get(TCGEN05_SWAP_AB_CONFIG_KEY)
        )
        valid_fp8 = dict(bound_fp8.config_spec.default_config().config) | dict(
            seed_fp8.config
        )
        bound_fp8.config_spec.normalize(valid_fp8, _fix_invalid=False)
        bad_fp8 = dict(valid_fp8) | {
            "block_sizes": [
                32,
                valid_fp8["block_sizes"][1],
                valid_fp8["block_sizes"][2],
            ]
        }
        assert (
            repair.dense_swap_ab_refusal(bound_fp8.config_spec.tcgen05, bad_fp8)
            is not None
        )
        with pytest.raises(exc.InvalidConfig):
            bound_fp8.config_spec.normalize(dict(bad_fp8), _fix_invalid=False)
        repaired_fp8 = dict(bad_fp8)
        bound_fp8.config_spec.normalize(repaired_fp8, _fix_invalid=True)
        assert repaired_fp8[TCGEN05_SWAP_AB_CONFIG_KEY] is True
        assert repaired_fp8["block_sizes"][0] == 16


def test_simt_gemv_admission_codegen_and_roundtrip() -> None:
    """Skinny M<=4 K-major 16-bit plain dense GEMMs admit cute_matmul_family='simt_gemv',
    round-trip through ConfigGeneration, emit L2::evict_first weight loads and warp
    reductions, and decline ineligible shapes (M>4, row-major B, small K, aux)."""
    bf = torch.bfloat16
    with gb300_target(), forbid_cuda_work():
        for m_val, k_val, want_bm, want_loop in (
            (1, 4096, 1, "cutlass.range_constexpr(16)"),
            (3, 4096, 4, "cutlass.range_constexpr(16)"),
            (4, 8192, 4, "unroll=4"),
        ):
            bound = _plain_mm._bind_isolated(
                (
                    torch.empty((m_val, k_val), dtype=bf),
                    torch.empty((6144, k_val), dtype=bf).T,
                )
            )
            assert bound.config_spec.tcgen05.simt_gemv_admitted
            gv_seeds = [
                s
                for s in bound.config_spec.compiler_seed_configs
                if s.config.get("cute_matmul_family") == "simt_gemv"
            ]
            assert len(gv_seeds) == 3
            assert gv_seeds[0].config["block_sizes"][:2] == [want_bm, 4]
            src = bound.to_code(gv_seeds[0])
            assert "_cute_simt_gemv_ld16_evict_first" in src
            assert "cute.arch.warp_reduction_sum" in src
            assert "block=(32, 4, 1)" in src
            assert "cute.arch.griddepcontrol_wait()" in src
            assert "_helion_cute_use_pdl = True" in src
            assert "_helion_cute_compiled_dtypes" in src
            assert "'held_strides':" in src
            assert "cutlass.Int64(" in src
            assert want_loop in src
            gen = ConfigGeneration(bound.config_spec)
            rt = gen.unflatten(gen.flatten(gv_seeds[0]))
            assert rt.config["cute_matmul_family"] == "simt_gemv"
            assert rt.config["block_sizes"] == gv_seeds[0].config["block_sizes"]

        # Strict normalize refuses invalid simt_gemv tile (bn=16) and repairs cleanly.
        b1 = _plain_mm._bind_isolated(
            (torch.empty((1, 4096), dtype=bf), torch.empty((6144, 4096), dtype=bf).T)
        )
        bad_gv = dict(b1.config_spec.default_config().config) | {
            "cute_matmul_family": "simt_gemv",
            "block_sizes": [1, 16, 128],
            "pid_type": "flat",
        }
        with pytest.raises(exc.InvalidConfig):
            b1.config_spec.normalize(dict(bad_gv), _fix_invalid=False)
        b1.config_spec.normalize(bad_gv, _fix_invalid=True)
        assert bad_gv["cute_matmul_family"] == "simt_gemv"
        assert bad_gv["block_sizes"][:2] == [1, 4]

        # Ineligible cases decline simt_gemv cleanly.
        assert not _plain_mm._bind_isolated(
            (torch.empty((8, 4096), dtype=bf), torch.empty((6144, 4096), dtype=bf).T)
        ).config_spec.tcgen05.simt_gemv_admitted
        assert not _plain_mm._bind_isolated(
            (torch.empty((1, 128), dtype=bf), torch.empty((6144, 128), dtype=bf).T)
        ).config_spec.tcgen05.simt_gemv_admitted
        assert not _plain_mm._bind_isolated(
            (torch.empty((1, 4096), dtype=bf), torch.empty((4096, 6144), dtype=bf))
        ).config_spec.tcgen05.simt_gemv_admitted
        b_aux = _bias_silu_mm._bind_isolated(
            (
                torch.empty((1, 4096), dtype=bf),
                torch.empty((6144, 4096), dtype=bf).T,
                torch.empty((6144,), dtype=bf),
            )
        )
        assert not b_aux.config_spec.tcgen05.simt_gemv_admitted
        # Declined aux kernel must keep untouched tcgen05 M/N floors (never
        # lowered to simt_gemv's 1 / 2).
        m_bid, n_bid, _k_bid = b_aux.config_spec.tcgen05.matmul_block_ids
        assert b_aux.config_spec.block_sizes.block_id_lookup(m_bid).min_size == 8
        assert (
            b_aux.config_spec.block_sizes.block_id_lookup(n_bid).min_size
            == b_aux.config_spec.tcgen05.tcgen05_min_search_n
        )
        assert b_aux.config_spec.block_sizes.block_id_lookup(n_bid).min_size >= 8
        aux_cfg = dict(b_aux.config_spec.default_config().config) | {
            "block_sizes": [1, 2, 64]
        }
        b_aux.config_spec.normalize(aux_cfg, _fix_invalid=True)
        assert aux_cfg["block_sizes"][0] >= 8
        assert (
            aux_cfg["block_sizes"][1] >= b_aux.config_spec.tcgen05.tcgen05_min_search_n
        )
