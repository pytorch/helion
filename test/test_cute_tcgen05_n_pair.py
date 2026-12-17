"""Tests for N-paired tcgen05 CTA-pair tiles (tcgen05_n_subtile_count == 2):
both explicit power-of-two ``block_n=512`` (2 x 256) and aligned-N N-paired
widths (``N_PAIRED_ALIGNED_N_CHOICES``, e.g. ``256 x 352 = 2 x 176``), plus
one-wave swapped N-paired seeding and last-tile staging."""

from __future__ import annotations

import copy

import pytest
import torch

import helion
from helion._compiler.cute.dense_aligned_n import N_PAIRED_ALIGNED_N_CHOICES
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import seeds
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl

pytestmark = pytest.mark.cpu_only

_N_PAIR: dict[str, object] = {
    "block_sizes": [256, 512, 64],
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 3,
    "tcgen05_c_stages": 2,
    "tcgen05_acc_stages": 2,
    "tcgen05_persistence_model": "static_persistent",
    "tcgen05_strategy": "role_local_monolithic",
    "tcgen05_warp_spec_scheduler_warps": 0,
    "pid_type": "persistent_interleaved",
}


def _not_sm10x() -> bool:
    return (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability(DEVICE)[0] != 10
    )


def _code(
    kernel: object,
    args: tuple[torch.Tensor, ...],
    *,
    num_sm: int = 152,
    **overrides: object,
) -> str:
    with gb300_target(), patch_target_facts(num_sm=num_sm), forbid_cuda_work():
        bound = kernel._bind_isolated(args)  # type: ignore[attr-defined]
        return bound.to_code(helion.Config(**{**_N_PAIR, **overrides}))


def test_explicit_512_n_pair_lowers_second_b_box_and_shared_a() -> None:
    code = _code(plain_mm_into, bf16_mm_args(1024, 1024, 1024))
    assert "tcgen05_nsub_smem_b = cute.arch.alloc_smem" in code
    assert "tcgen05_nsub_tma_gB_all" in code
    assert "tcgen05_nsub_tma_gB" in code
    assert "tcgen05_nsub_tma_sB" in code
    assert (
        "tcgen05_nsub_tCrB = tcgen05_msub_tiled_mma.make_fragment_B(tcgen05_nsub_sB)"
        in code
    )
    assert "cute.size_in_bytes(cutlass.BFloat16, sB_tma_layout) * 2" in code
    assert code.count("for _tcgen05_kblk_idx in range(") == 1
    assert "tcgen05_nsub_tCrB[None, None, cutlass.Int32(_tcgen05_kblk_idx)" in code
    assert "for _tcgen05_msub in cutlass.range(2, unroll_full=True):" in code


def test_swapped_one_wave_n_pair_seed_and_last_tile_staging() -> None:
    # Swapped 1000 x 6144 x 4096 -> (6144, 1000, 4096): 24 x 3 = 72 pairs on
    # 152 SMs (76 SM pairs) at 256 x 352 = 2 x 176, ab=5, plus its exit twin.
    a, b, out = bf16_mm_args(1000, 6144, 4096)
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated((a, b, out))
        state = bound.config_spec._cute_tcgen05_config
        assert facts._swapped_dense_aligned_n_n_paired_one_wave_widths(state) == (352,)
        sw_seeds = seeds.swapped_dense_aligned_n_seed_configs(state)
        np_seeds = [s for s in sw_seeds if s.config.get("tcgen05_tile_n") == 352]
        assert len(np_seeds) == 2
        auto_seed, exit_seed = np_seeds
        assert auto_seed.config["block_sizes"] == [512, 256, 64]
        assert auto_seed.config["tcgen05_swap_ab"] is True
        assert auto_seed.config["tcgen05_ab_stages"] == 5
        assert auto_seed.config["tcgen05_cluster_m"] == 2
        assert exit_seed.config.get("cute_pdl") is True
        assert exit_seed.config.get("cute_pdl_release") == "exit"

        # Validation round-trip and search-surface idempotence.
        for seed in np_seeds:
            d = copy.deepcopy(seed.config)
            bound.config_spec.normalize(d, _fix_invalid=True)
            assert bound.config_spec.normalized_config(helion.Config.from_dict(d)) == (
                helion.Config.from_dict(d)
            )

        code_auto = bound.to_code(auto_seed)
        code_exit = bound.to_code(exit_seed)

    assert "_BLOCK_SIZE_0 = 352" in code_auto
    assert "_BLOCK_SIZE_1 = 256" in code_auto
    assert "tcgen05_nsub_smem_b = cute.arch.alloc_smem" in code_auto
    assert "tcgen05_nsub_tma_gB_all" in code_auto
    assert "cute.prefetch(tma_atom_b, tcgen05_nsub_tma_gB" in code_auto
    assert code_auto.count("for _tcgen05_kblk_idx in range(") == 1
    assert "'tma_clipped_edges': True" in code_auto
    assert "smem_a if _tcgen05_msub == 0 else smem_b" in code_auto
    assert "alignment=1024" in code_auto
    assert "for _tcgen05_msub in cutlass.range(2, unroll_full=True):" in code_auto
    assert code_exit.count("griddepcontrol_launch_dependents()") == 1


def test_swapped_n_pair_respects_registered_m_bound() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def bounded_mm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
        m, k = a.shape
        n = b.shape[1]
        bm = hl.register_block_size(16, 256)
        for rows, cols in hl.tile((m, n), block_size=[bm, None]):
            acc = hl.zeros((rows, cols), dtype=torch.float32)
            for inner in hl.tile(k):
                acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
            out[rows, cols] = acc.to(out.dtype)

    a, b, out = bf16_mm_args(1000, 6144, 4096)
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        bound = bounded_mm._bind_isolated((a, b, out))
        state = bound.config_spec._cute_tcgen05_config
        m_block = bound.config_spec.block_sizes.block_id_lookup(
            state.swapped_dense_gemm_facts.block_ids[1]  # type: ignore[union-attr]
        )
        assert m_block.max_size == 256
        sw_seeds = seeds.swapped_dense_aligned_n_seed_configs(state)
        assert all(
            s.config.get("tcgen05_tile_n") not in N_PAIRED_ALIGNED_N_CHOICES
            for s in sw_seeds
        )


@pytest.mark.parametrize(
    ("shape", "overrides", "match"),
    [
        ((1024, 1024, 1024), {"tcgen05_cluster_n": 2}, "tcgen05_swap_ab|N-paired"),
        ((1024, 1024, 1024), {"tcgen05_acc_stages": 1}, "tcgen05_swap_ab|N-paired"),
        ((1024, 704, 1024), {}, "N-paired"),
        ((1024, 1024, 992), {}, "N-paired"),
        ((768, 1024, 1024), {"tcgen05_cluster_n": 2}, "N-paired"),
        ((768, 1024, 1024), {"tcgen05_acc_stages": 1}, "N-paired"),
    ],
)
def test_n_pair_refuses_unsupported_envelope(
    shape: tuple[int, int, int], overrides: dict[str, object], match: str
) -> None:
    with pytest.raises((BackendUnsupported, InvalidConfig), match=match):
        _code(plain_mm_into, bf16_mm_args(*shape), **overrides)


def test_n_pair_refuses_oob_second_subtile_and_aux_epilogue() -> None:
    # 800 % 352 = 96 <= 176: second subtile would start past swapped N' = 800.
    a, b, out = bf16_mm_args(800, 6144, 4096)
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated((a, b, out))
        state = bound.config_spec._cute_tcgen05_config
        assert facts._swapped_dense_aligned_n_n_paired_one_wave_widths(state) == ()
        with pytest.raises((BackendUnsupported, InvalidConfig)):
            bound.to_code(
                helion.Config(
                    block_sizes=[512, 256, 64],
                    tcgen05_swap_ab=True,
                    tcgen05_tile_n=352,
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=1,
                    tcgen05_ab_stages=5,
                    tcgen05_c_stages=2,
                    tcgen05_acc_stages=2,
                    tcgen05_persistence_model="static_persistent",
                    tcgen05_strategy="role_local_monolithic",
                    tcgen05_warp_spec_scheduler_warps=0,
                    pid_type="persistent_interleaved",
                )
            )

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def mm_bias_into(
        x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, y: torch.Tensor
    ) -> None:
        m, k = x.shape
        n = w.shape[1]
        for rows, cols in hl.tile((m, n)):
            acc = hl.zeros((rows, cols), dtype=torch.float32)
            for inner in hl.tile(k):
                acc = torch.addmm(acc, x[rows, inner], w[inner, cols])
            y[rows, cols] = (acc + bias[cols].to(torch.float32)).to(y.dtype)

    x = torch.randn(1024, 1024, dtype=torch.bfloat16)
    w = torch.randn(1024, 1024, dtype=torch.bfloat16).t().contiguous().t()
    bias = torch.randn(1024, dtype=torch.bfloat16)
    with pytest.raises((BackendUnsupported, InvalidConfig)):
        _code(mm_bias_into, (x, w, bias, torch.empty_like(x)))


def test_n_pair_refuses_row_reduction_epilogue() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def mm_rowsum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        m, k = a.shape
        n = b.shape[1]
        out = torch.empty((m,), dtype=torch.float32, device=a.device)
        for rows in hl.tile(m):
            total = hl.zeros((rows,), dtype=torch.float32)
            for cols in hl.tile(n):
                acc = hl.zeros((rows, cols), dtype=torch.float32)
                for inner in hl.tile(k):
                    acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
                total = total + torch.sum(acc, dim=-1)
            out[rows] = total
        return out

    a, b, _ = bf16_mm_args(1024, 1024, 1024)
    with pytest.raises((BackendUnsupported, InvalidConfig)):
        _code(mm_rowsum, (a, b), block_sizes=[256, 512, 64])


@pytest.mark.cuda
@pytest.mark.skipif(_not_sm10x(), reason="requires an SM10x GPU")
@pytest.mark.parametrize(
    ("shape", "config_kwargs"),
    [
        # Explicit power-of-two 256 x 512 N-paired.
        ((1024, 1024, 1024), _N_PAIR),
        # Swapped one-wave 256 x 352 (= 2 x 176) N-paired with N-edge clipping
        # and last-tile staging (both auto and exit PDL release).
        (
            (1000, 6144, 1024),
            {
                "block_sizes": [512, 256, 64],
                "tcgen05_swap_ab": True,
                "tcgen05_tile_n": 352,
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 5,
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_strategy": "role_local_monolithic",
                "tcgen05_warp_spec_scheduler_warps": 0,
                "pid_type": "persistent_interleaved",
                "cute_pdl": True,
                "cute_pdl_release": "exit",
            },
        ),
        # Multi-wave as-written 256 x 352 (6144 x 2000, 2000 = 5 * 352 + 240,
        # 24 * 6 = 144 pairs) exercising both the C-ring store loop and
        # last-tile staging.
        (
            (6144, 2000, 512),
            {
                "block_sizes": [256, 512, 64],
                "tcgen05_swap_ab": False,
                "tcgen05_tile_n": 352,
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 5,
                "tcgen05_c_stages": 2,
                "tcgen05_acc_stages": 2,
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_strategy": "role_local_monolithic",
                "tcgen05_warp_spec_scheduler_warps": 0,
                "pid_type": "persistent_interleaved",
            },
        ),
    ],
)
def test_n_paired_numerics_match_reference(
    shape: tuple[int, int, int], config_kwargs: dict[str, object]
) -> None:
    m, n, k = shape
    a, b, out = bf16_mm_args(m, n, k, device=DEVICE)
    fresh = helion.kernel(
        plain_mm_into.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = fresh.bind((a, b, out))
    bound.set_config(helion.Config(**config_kwargs))
    bound(a, b, out)
    ref = (a.float() @ b.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=0.125, rtol=0.02)
