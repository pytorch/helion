"""Two-pair B-multicast clusters (``tcgen05_cluster_m=4, tcgen05_cluster_n=1``).

A 4x1 CtaGroup.TWO cluster stacks two 2-CTA pairs along the MMA's physical M
axis so they share each K stage of B by TMA multicast while loading distinct
A tiles, with vertical rasterization (``raster_along_m=False``) keeping each
M-cluster's wide A rows resident in L2 across consecutive N tiles.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import surface
from helion._testing import DEVICE
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_mm_into(
    a: torch.Tensor, b: torch.Tensor, r: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = a.size()
    _, n = b.size()
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + r[rows, cols]).to(out.dtype)


def _cm4_config(
    *,
    block_sizes: list[int],
    ab_stages: int = 4,
    tile_n: int | None = None,
    swap_ab: bool = False,
) -> helion.Config:
    cfg: dict[str, object] = {
        "block_sizes": block_sizes,
        "tcgen05_ab_stages": ab_stages,
        "tcgen05_c_stages": 2,
        "tcgen05_acc_stages": 2,
        "tcgen05_cluster_m": 4,
        "tcgen05_cluster_n": 1,
        "tcgen05_cta_group": "two",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_warp_spec_scheduler_warps": 0,
        "pid_type": "persistent_interleaved",
        "l2_groupings": [1],
        "cute_pdl": True,
    }
    if tile_n is not None:
        cfg["tcgen05_tile_n"] = tile_n
    if swap_ab:
        cfg["tcgen05_swap_ab"] = True
    return helion.Config(**cfg)


def test_cluster_m4_unswapped_m_paired_aligned_n_codegen() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        w = torch.empty(5120, 2880, dtype=torch.bfloat16)
        a = torch.empty(1000, 2880, dtype=torch.bfloat16)
        out = torch.empty(1000, 5120, dtype=torch.bfloat16)
        bound = plain_mm_into._bind_isolated((w, a.t(), out.t()))
        code = bound.to_code(
            _cm4_config(block_sizes=[512, 256, 64], tile_n=144, ab_stages=5)
        )
    assert "cute.make_layout((4, 1, 1))" in code
    assert "_MAX_ACTIVE_CLUSTERS" in code
    assert "// 4)" not in code
    assert "_helion_cute_cluster_shape = (4, 1, 1)" in code
    assert "'use_2cta_instrs': True" in code
    assert "block_idx_in_cluster()) & cutlass.Int32(3)" in code
    assert (
        "mma_slice_tidx = _helion_tc_pro.mod_nonneg("
        "cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()), 2)" in code
    )
    assert (
        "tcgen05_ab_pipeline_consumer_group = cutlass.pipeline.CooperativeGroup("
        "cutlass.pipeline.Agent.Thread, cutlass.Int32(2))" in code
    )
    assert (
        "cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) "
        "% cutlass.Int32(2) == cutlass.Int32(0)" in code
    )
    assert (
        "PersistentTileSchedulerParams(((5120 + _BLOCK_SIZE_0 - 1) // _BLOCK_SIZE_0 "
        "* 2, (1000 + _BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1, 1), (4, 1, 1), "
        "raster_along_m=False)" in code
    )
    assert (
        "(4, 1, min(((5120 + _BLOCK_SIZE_0 - 1) // _BLOCK_SIZE_0 * 2 + 4 - 1)" in code
    )


def test_cluster_m4_swapped_m_paired_aligned_n_codegen() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        a = torch.empty(4096, 4096, dtype=torch.bfloat16)
        w = torch.empty(2048, 4096, dtype=torch.bfloat16)
        out = torch.empty(4096, 2048, dtype=torch.bfloat16)
        bound = plain_mm_into._bind_isolated((a, w.t(), out))
        code = bound.to_code(
            _cm4_config(
                block_sizes=[256, 512, 64], tile_n=224, ab_stages=4, swap_ab=True
            )
        )
    assert "cute.make_layout((4, 1, 1))" in code
    assert "'use_2cta_instrs': True" in code
    assert (
        "PersistentTileSchedulerParams(((2048 + _BLOCK_SIZE_1 - 1) // _BLOCK_SIZE_1 "
        "* 2, (4096 + _BLOCK_SIZE_0 - 1) // _BLOCK_SIZE_0, 1), (4, 1, 1), "
        "raster_along_m=False)" in code
    )
    assert (
        "virtual_pid = tcgen05_role_local_0_work_tile.tile_idx[1] + "
        "(tcgen05_role_local_0_work_tile.tile_idx[0] >> cutlass.Int32(1)) * "
        "((4096 + _BLOCK_SIZE_0 - 1) // _BLOCK_SIZE_0)" in code
    )


def test_cluster_m4_plain_power_of_two_codegen_and_search_surface_unchanged() -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        a = torch.empty(2048, 512, dtype=torch.bfloat16)
        b = torch.empty(512, 2048, dtype=torch.bfloat16)
        out = torch.empty(2048, 2048, dtype=torch.bfloat16)
        bound = plain_mm_into._bind_isolated((a, b, out))
        search_frag = surface.optional_fragments(
            bound.config_spec._cute_tcgen05_config, for_search=True
        )["tcgen05_cluster_m"]
        assert isinstance(search_frag, EnumFragment)
        assert 4 not in search_frag.choices
        code = bound.to_code(_cm4_config(block_sizes=[256, 256, 64], ab_stages=4))
    assert "cute.make_layout((4, 1, 1))" in code
    assert "raster_along_m=False" in code
    assert "'use_2cta_instrs': True" in code


# Each of the 9 cases targets a distinct cluster_m=4 refusal gate across
# dense_aligned_n_plan, strategy/repair normalization, epi_tma_refusal, and
# plan_tcgen05_pipeline so no unsupported knob silently compiles.
@pytest.mark.parametrize(
    ("case", "pattern"),
    [
        ("odd_m_tiles_aligned_n", "dense_aligned_n_plan"),
        ("odd_m_tiles_plain", "tcgen05_cluster_m=4 requires"),
        ("cluster_n2", "tcgen05_cluster_n=2|tcgen05_cluster_n > 1"),
        ("l2_groupings_2", "tcgen05_cluster_m=4 requires l2_groupings"),
        ("l2_swizzle_2", "tcgen05_cluster_m=4 requires tcgen05_l2_swizzle_size=1"),
        ("clc_persistent", "tcgen05_cluster_m=4|role_local_with_scheduler|cta_group"),
        ("bm_128", "tcgen05_cluster_m=4 requires|cta_group"),
        ("split_k_2", "tcgen05_cluster_m in \\(1, 2\\)|tcgen05_cluster_m=4"),
        ("epi_tma_aux", "tcgen05_cluster_m=4"),
    ],
)
def test_cluster_m4_refuses_unsupported_shapes_and_knobs(
    case: str, pattern: str
) -> None:
    with gb300_target(), patch_target_facts(num_sm=152), forbid_cuda_work():
        a = torch.empty(2048, 512, dtype=torch.bfloat16)
        b = torch.empty(512, 2048, dtype=torch.bfloat16)
        out = torch.empty(2048, 2048, dtype=torch.bfloat16)
        plain_cfg = _cm4_config(block_sizes=[256, 256, 64], ab_stages=4)
        if case == "odd_m_tiles_aligned_n":
            w_odd = torch.empty(2560, 2880, dtype=torch.bfloat16)
            a_odd = torch.empty(1000, 2880, dtype=torch.bfloat16)
            o_odd = torch.empty(1000, 2560, dtype=torch.bfloat16)
            bound = plain_mm_into._bind_isolated((w_odd, a_odd.t(), o_odd.t()))
            cfg = _cm4_config(block_sizes=[512, 256, 64], tile_n=144, ab_stages=5)
        elif case == "odd_m_tiles_plain":
            a_odd = torch.empty(768, 512, dtype=torch.bfloat16)
            o_odd = torch.empty(768, 2048, dtype=torch.bfloat16)
            bound = plain_mm_into._bind_isolated((a_odd, b, o_odd))
            cfg = plain_cfg
        elif case == "cluster_n2":
            bound = plain_mm_into._bind_isolated((a, b, out))
            cfg = helion.Config(**(dict(plain_cfg.config) | {"tcgen05_cluster_n": 2}))
        elif case == "l2_groupings_2":
            bound = plain_mm_into._bind_isolated((a, b, out))
            cfg = helion.Config(**(dict(plain_cfg.config) | {"l2_groupings": [2]}))
        elif case == "l2_swizzle_2":
            bound = plain_mm_into._bind_isolated((a, b, out))
            cfg = helion.Config(
                **(dict(plain_cfg.config) | {"tcgen05_l2_swizzle_size": 2})
            )
        elif case == "clc_persistent":
            bound = plain_mm_into._bind_isolated((a, b, out))
            cfg = helion.Config(
                **(
                    dict(plain_cfg.config)
                    | {
                        "tcgen05_persistence_model": "clc_persistent",
                        "tcgen05_strategy": "role_local_with_scheduler",
                        "tcgen05_warp_spec_scheduler_warps": 1,
                    }
                )
            )
        elif case == "bm_128":
            bound = plain_mm_into._bind_isolated((a, b, out))
            cfg = _cm4_config(block_sizes=[128, 128, 64], ab_stages=4)
        elif case == "split_k_2":
            bound = plain_mm_into._bind_isolated((a, b, out))
            cfg = helion.Config(**(dict(plain_cfg.config) | {"tcgen05_split_k": 2}))
        else:
            assert case == "epi_tma_aux"
            r = torch.empty(2048, 2048, dtype=torch.bfloat16)
            bound = _residual_mm_into._bind_isolated((a, b, r, out))
            cfg = helion.Config(
                **(
                    dict(plain_cfg.config)
                    | {
                        "tcgen05_aux_load_mode": "epi_tma",
                        "tcgen05_aux_stages": 2,
                    }
                )
            )
        with pytest.raises(
            (helion.exc.InvalidConfig, helion.exc.BackendUnsupported), match=pattern
        ):
            bound.to_code(cfg)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cluster_m4_unswapped_and_swapped_match_torch_mm() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires Blackwell tcgen05 (sm_10x)")
    torch.manual_seed(0)
    # 1) Unswapped 5120x1000x2880 M-paired 512x144 4x1 (35 clusters, col-major out)
    a1 = torch.randn(1000, 2880, dtype=torch.bfloat16, device=DEVICE) * 0.05
    w1 = torch.randn(5120, 2880, dtype=torch.bfloat16, device=DEVICE) * 0.05
    o1 = torch.empty(1000, 5120, dtype=torch.bfloat16, device=DEVICE)
    b1 = plain_mm_into._bind_isolated((w1, a1.t(), o1.t()))
    fn1 = b1.compile_config(
        _cm4_config(block_sizes=[512, 256, 64], tile_n=144, ab_stages=5)
    )
    fn1(w1, a1.t(), o1.t())
    torch.testing.assert_close(o1, torch.mm(a1, w1.t()), rtol=1e-2, atol=1e-2)

    # 2) Swapped 3000x2048x1024 M-paired 512x224 4x1 (row-major out; SM-agnostic)
    a2 = torch.randn(3000, 1024, dtype=torch.bfloat16, device=DEVICE) * 0.05
    w2 = torch.randn(2048, 1024, dtype=torch.bfloat16, device=DEVICE) * 0.05
    o2 = torch.empty(3000, 2048, dtype=torch.bfloat16, device=DEVICE)
    b2 = plain_mm_into._bind_isolated((a2, w2.t(), o2))
    fn2 = b2.compile_config(
        _cm4_config(block_sizes=[256, 512, 64], tile_n=224, ab_stages=4, swap_ab=True)
    )
    fn2(a2, w2.t(), o2)
    torch.testing.assert_close(o2, torch.mm(a2, w2.t()), rtol=1e-2, atol=1e-2)

    # 3) Multi-wave plain power-of-two 2048x2048x512 256x128 4x1 (64 clusters)
    a3 = torch.randn(2048, 512, dtype=torch.bfloat16, device=DEVICE) * 0.05
    b3_t = torch.randn(512, 2048, dtype=torch.bfloat16, device=DEVICE) * 0.05
    o3 = torch.empty(2048, 2048, dtype=torch.bfloat16, device=DEVICE)
    b3 = plain_mm_into._bind_isolated((a3, b3_t, o3))
    fn3 = b3.compile_config(_cm4_config(block_sizes=[256, 128, 64], ab_stages=4))
    fn3(a3, b3_t, o3)
    torch.testing.assert_close(o3, torch.mm(a3, b3_t), rtol=1e-2, atol=1e-2)
