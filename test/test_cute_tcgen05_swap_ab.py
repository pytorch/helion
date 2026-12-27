"""CPU checks of the swapped orientation for plain GEMMs and members loops
(``cute_mma.tcgen05_swap_ab_preferred``, ``CuteTcgen05Config.swap_ab``).

A decode-sized ``y = x @ w.T`` (a handful of tokens in ``x``) written as the
plain tile loop puts the tokens on the MMA's M side, which takes 64 rows or
more: most of each tile is zero fill. Decided at bind from the static M, the
GEMM runs swapped instead, ``y^T = w @ x^T``: the weights' rows on the MMA's
M side, the tokens on its N side, the accumulator stored through the
destination's transposed view. Forms the swapped view does not render keep
the plain lowering unchanged.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute import cute_mma
from helion._compiler.cute.tcgen05 import search_plan
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm_into
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def mm_dynamic(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_bias(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        y[tile_m, tile_n] = (acc + b[tile_n].to(torch.float32)).to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_kn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(1)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        y[tile_m, tile_n] = acc.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, w1[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_seeded(x: torch.Tensor, w: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = c[tile_m, tile_n].to(torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_kn(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(1)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_k, tile_n])
            acc1 = torch.addmm(acc1, xa, w1[tile_k, tile_n])
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_into(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    y0: torch.Tensor,
    y1: torch.Tensor,
) -> None:
    m, k = x.size()
    n = w0.size(0)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, w1[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_t(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    xt = x.t()
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y0t = y0.t()
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1t = y1.t()
    for tile_n, tile_m in hl.tile([n, m]):
        acc0 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        acc1 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xk = xt[tile_k, tile_m]
            acc0 = torch.addmm(acc0, w0[tile_n, tile_k], xk)
            acc1 = torch.addmm(acc1, w1[tile_n, tile_k], xk)
        y0t[tile_n, tile_m] = acc0.to(x.dtype)
        y1t[tile_n, tile_m] = acc1.to(x.dtype)
    return y0, y1


def _args(m: int, n: int, k: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(m, k, dtype=torch.bfloat16),
        torch.empty(n, k, dtype=torch.bfloat16),
    )


def test_few_rows_run_swapped() -> None:
    # 16 tokens: the weights' 4096 rows take the MMA's M side (block_n, the
    # program's N tile) and the tokens its N side (block_m); the epilogue
    # stores the accumulator through the destination's transposed view (the
    # TMA store's, and the SIMT edge store's below).
    with gb300_target(), forbid_cuda_work():
        bound = mm._bind_isolated(_args(16, 4096))
        state = bound.config_spec.tcgen05
        assert state.swap_ab
        n_id, m_id, k_id = state.matmul_block_ids
        assert (n_id, m_id) == (1, 0) and k_id == 2
        assert state.matmul_compile_time_static_extents == (4096, 16, 1024)
        code = bound.to_code(
            helion.Config(
                block_sizes=[16, 128, 64],
                pid_type="persistent_interleaved",
                tcgen05_ab_stages=4,
            )
        )
    assert "(128, 16), cute.nvgpu.tcgen05.OperandSource.SMEM)" in code
    # the TMA store's TensorMap over the destination's transposed view
    assert "'d_column_major': True, 'd_transposed': True" in code
    assert "block=(32, 6, 1)" in code


def test_swapped_edges_store_through_the_transposed_view() -> None:
    # 24 tokens on 16-token tiles: the token tile's edge takes the SIMT
    # store, which addresses the destination's transposed view too. 48
    # tokens, the most the switch takes, run swapped as well.
    with gb300_target(), forbid_cuda_work():
        bound = mm._bind_isolated(_args(24, 4096))
        assert bound.config_spec.tcgen05.swap_ab
        code = bound.to_code(bound.config_spec.default_config())
        assert mm._bind_isolated(_args(48, 4096)).config_spec.tcgen05.swap_ab
    assert "cute.select(y.layout, mode=[1, 0])" in code


def test_many_or_fewest_rows_and_a_dynamic_m_stay_plain() -> None:
    # 64 tokens fill a 64-row MMA tile: the plain orientation. Under 8 tokens
    # the swapped view's narrowest token tile would pad past the extent; one
    # row keeps the plain zero-filled tile. An M unknown at bind stays plain.
    with gb300_target(), forbid_cuda_work():
        for m in (64, 4, 1):
            bound = mm._bind_isolated(_args(m, 4096))
            assert not bound.config_spec.tcgen05.swap_ab
            assert bound.config_spec.tcgen05.matmul_block_ids == (0, 1, 2)
        bound = mm_dynamic._bind_isolated(_args(16, 4096))
        assert not bound.config_spec.tcgen05.swap_ab


@pytest.mark.parametrize(
    "kernel,args",
    [
        # an epilogue that reads another tensor (a bias over N)
        (mm_bias, (*_args(16, 4096), torch.empty(4096, dtype=torch.bfloat16))),
        # N-major weights: swapped, their K would run along the MMA's M
        (
            mm_kn,
            (
                torch.empty(16, 1024, dtype=torch.bfloat16),
                torch.empty(1024, 4096, dtype=torch.bfloat16),
            ),
        ),
        # fewer weight rows than one MMA M tile
        (mm, _args(16, 64)),
        # a members loop with argument outputs (cannot run member-major safely)
        (
            members2_into,
            (
                *_args(16, 4096),
                torch.empty(4096, 1024, dtype=torch.bfloat16),
                torch.empty(16, 4096, dtype=torch.bfloat16),
                torch.empty(16, 4096, dtype=torch.bfloat16),
            ),
        ),
        # a members loop with N-major weights (swapped A would be M-major)
        (
            members2_kn,
            (
                torch.empty(16, 1024, dtype=torch.bfloat16),
                torch.empty(1024, 4096, dtype=torch.bfloat16),
                torch.empty(1024, 4096, dtype=torch.bfloat16),
            ),
        ),
        # a members loop whose weights are narrower than one MMA M tile
        (members2, (*_args(16, 64), torch.empty(64, 1024, dtype=torch.bfloat16))),
        # an accumulator seeded from another tensor, in the program's frame
        (mm_seeded, (*_args(16, 4096), torch.empty(16, 4096, dtype=torch.bfloat16))),
    ],
)
def test_refused_forms_keep_the_plain_lowering(
    kernel: object, args: tuple[torch.Tensor, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    # (each form's default config, the same with the switch off)
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(args)
        assert not bound.config_spec.tcgen05.swap_ab
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
        monkeypatch.setattr(cute_mma, "TCGEN05_SWAP_AB_MAX_M", 0)
        plain = kernel._bind_isolated(args)
        assert plain.config_spec.default_config() == config
        assert plain.to_code(config) == code


def test_a_gemm_the_register_mma_family_takes_stays_plain() -> None:
    # Weights read along K without a permute (a K-contiguous [K, N] view):
    # the register-MMA family admits the plain GEMM, whose detector takes
    # the program's operands as written, so the GEMM keeps its orientation.
    weights = torch.empty(4096, 512, dtype=torch.bfloat16).T
    with gb300_target(), forbid_cuda_work():
        bound = mm_kn._bind_isolated(
            (torch.empty(16, 512, dtype=torch.bfloat16), weights)
        )
        state = bound.config_spec.tcgen05
        assert not state.swap_ab and state.warp_mma_admitted
        bound.to_code(
            helion.Config(
                block_sizes=[16, 8, 128],
                cute_matmul_family="warp_mma",
                cute_warp_mma_warps=1,
            )
        )


def test_swapped_gemms_run_no_operand_sharing_cluster() -> None:
    # The grid walks the MMA's (N, M): the scheduler's cluster M peers hold
    # different tokens' tiles and its N peers different weights' tiles, so a
    # swapped GEMM takes no N cluster and no CtaGroup.ONE M cluster; the CTA
    # pair (a 256-row MMA tile) runs.
    base = {
        "pid_type": "persistent_interleaved",
        "tcgen05_ab_stages": 4,
    }
    with gb300_target(), forbid_cuda_work():
        bound = mm._bind_isolated(_args(32, 4096))
        assert bound.config_spec.tcgen05.swap_ab
        for bad in (
            {"block_sizes": [16, 128, 64], "tcgen05_cluster_m": 2},
            {
                "block_sizes": [16, 256, 64],
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 2,
            },
        ):
            with pytest.raises(helion.exc.InvalidConfig, match="swapped GEMM"):
                bound.to_code(helion.Config(**base, **bad))
            config = {**base, **bad}
            bound.config_spec.normalize(config, _fix_invalid=True)
            assert config.get("tcgen05_cluster_n", 1) == 1
            # an M cluster stays only on the pair's 256-row MMA tile
            assert (
                config.get("tcgen05_cluster_m", 1) == 1
                or config["block_sizes"][1] == 256
            )
        code = bound.to_code(
            helion.Config(**base, block_sizes=[16, 256, 64], tcgen05_cluster_m=2)
        )
    assert "CtaGroup.TWO, (256, 16)" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_k16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    bk = hl.register_block_size(16, 16)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=bk):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_k16(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    bk = hl.register_block_size(16, 16)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=bk):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, w1[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
    return y0, y1


def _m_args(
    m: int, n: int, k: int = 1024
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(m, k, dtype=torch.bfloat16),
        torch.empty(n, k, dtype=torch.bfloat16),
        torch.empty(n, k, dtype=torch.bfloat16),
    )


def test_members_loop_over_few_rows_runs_swapped_member_major() -> None:
    # A shared-A members loop with disjoint fresh outputs over 8, 16 or 32
    # tokens swaps onto member-major tiles (each member's weights on MMA M
    # over the shared tokens on B), with the transposed output TensorMaps and
    # the bk=64/128 one-CTA seeds.
    with gb300_target(), forbid_cuda_work():
        bound = members2._bind_isolated(_m_args(16, 14336, 4096))
        state = bound.config_spec.tcgen05
        assert state.swap_ab and state.member_major and not state.member_major_offered
        assert state.matmul_block_ids == (1, 0, 2)
        seeds = bound.config_spec.autotune_seed_configs()
        assert [s.config["block_sizes"] for s in seeds] == [
            [16, 128, 64],
            [16, 128, 128],
        ]
        for seed in seeds:
            code = bound.to_code(seed)
            assert "tcgen05_member_idx" in code
            assert "'lhs_member_idxs'" in code
            assert "'d_column_major': True, 'd_transposed': True" in code
            assert "(128, 16), cute.nvgpu.tcgen05.OperandSource.SMEM)" in code

        # K-contiguous [K, N] weights swap too (lhs_tma_order=(1, 0))
        x = torch.empty(16, 512, dtype=torch.bfloat16)
        w0k = torch.empty(512, 512, dtype=torch.bfloat16).t()
        w1k = torch.empty(512, 512, dtype=torch.bfloat16).t()
        bkn = members2_kn._bind_isolated((x, w0k, w1k))
        assert bkn.config_spec.tcgen05.swap_ab
        code_kn = bkn.to_code(bkn.config_spec.autotune_seed_configs()[0])
        assert "'lhs_member_idxs'" in code_kn and "'lhs_tma_order': (1, 0)" in code_kn


def test_swapped_members_edges_and_small_k_handling() -> None:
    # 8 tokens narrow bn to 8 and keep bk >= 32 (64 B K-major B); a weight
    # edge (N=1000) moves the default and the seeds to the CTA pair, whose
    # MMA takes 16 columns at least; a 24-row members_t narrows bn to 8 for
    # whole one-CTA tiles and keeps bk >= 32.
    with gb300_target(), forbid_cuda_work():
        b8 = members2._bind_isolated(_m_args(8, 512, 512))
        default8 = b8.config_spec.default_config()
        assert default8.config["block_sizes"][0] == 8
        assert default8.config["block_sizes"][2] >= 32
        assert "tcgen05_member_idx" in b8.to_code(default8)

        bedge = members2._bind_isolated(_m_args(16, 1000, 512))
        seeds = bedge.config_spec.autotune_seed_configs()
        assert seeds
        for config in (bedge.config_spec.default_config(), *seeds):
            assert config.config["tcgen05_cluster_m"] == 2
            assert config.config["block_sizes"][0] == 16
            assert "CtaGroup.TWO" in bedge.to_code(config)

        bt24 = members2_t._bind_isolated(_m_args(24, 14336, 4096))
        assert not bt24.config_spec.tcgen05.swap_ab
        assert bt24.config_spec.default_config().config["block_sizes"][2] >= 32
        assert [
            s.config["block_sizes"] for s in bt24.config_spec.autotune_seed_configs()
        ] == [[128, 8, 64], [128, 8, 128]]


def test_non_single_tile_members_and_pinned_k16_stay_plain() -> None:
    # Non-power-of-two token counts (20, 24), counts above 32 (48, 64), 1
    # token, an already-transposed members_t, and kernels whose K tile is
    # pinned to 16 (unable to reach 64-byte K-major B for bn=8) stay plain
    # and render their default configs cleanly.
    with gb300_target(), forbid_cuda_work():
        for m in (1, 20, 24, 48, 64):
            assert not members2._bind_isolated(
                _m_args(m, 1024)
            ).config_spec.tcgen05.swap_ab
        assert not members2_t._bind_isolated(
            _m_args(16, 1024)
        ).config_spec.tcgen05.swap_ab

        for kern, args in (
            (mm_k16, _args(8, 512, 512)),
            (members2_k16, _m_args(8, 512, 512)),
            (members2_k16, _m_args(16, 512, 512)),
        ):
            bound = kern._bind_isolated(args)
            assert not bound.config_spec.tcgen05.swap_ab
            bound.to_code(bound.config_spec.default_config())


def test_swapped_gemm_direct_store_uses_transposed_static_extents() -> None:
    # A 16x4096 output under block_sizes=[16, 128, 64] has swapped MMA tile
    # (bm=128, bn=16) dividing swapped extents (4096, 16). With
    # tcgen05_c_store_mode="direct", static_m_size/static_n_size must be
    # transposed to match (bm, bn) so whole tiles take direct_full_tile_store
    # instead of falling back to the predicated simt_edge_only loop.
    with gb300_target(), forbid_cuda_work():
        x = torch.empty((16, 1024), dtype=torch.bfloat16)
        w = torch.empty((4096, 1024), dtype=torch.bfloat16)
        bound = mm._bind_isolated((x, w))
        code = bound.to_code(
            helion.Config(
                block_sizes=[16, 128, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=1,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=4,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
                tcgen05_c_store_mode="direct",
            )
        )
    assert "CopyR2GOp" in code
    # Full-tile direct store emits no per-element bounds predicate loop.
    assert "tcgen05_edge_" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_kn_fp32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(1)
    y = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        y[tile_m, tile_n] = acc
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_kn_k16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(1)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    bk = hl.register_block_size(16, 16)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=bk):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        y[tile_m, tile_n] = acc.to(x.dtype)
    return y


def test_tcgen05_swap_ab_knob_for_n_major_b_aligned_n() -> None:
    # A plain pair-tiled 16-bit GEMM with K-major A and N-major B ([K, N]
    # row-major) whose transposed wave model beats the as-written one offers
    # the per-config ``tcgen05_swap_ab=True`` aligned-N orientation while
    # keeping plain seeds (including cluster_n=2) intact. Swapping turns B'
    # K-major (128B atoms) and A' M-major (128-row CTA slabs = 128B atoms),
    # unlocking 256x224 and 256x144 plus the l2=[4] twin for tall swapped N.
    with gb300_target(), forbid_cuda_work():
        for m, n, k, expected_w in (
            (8192, 3072, 1024, 224),
            (8008, 2560, 4096, 224),
            (2048, 2560, 2560, 144),
        ):
            x = torch.empty(m, k, dtype=torch.bfloat16)
            w = torch.empty(k, n, dtype=torch.bfloat16)
            bound = mm_kn._bind_isolated((x, w))
            state = bound.config_spec.tcgen05
            assert not state.swap_ab
            assert state.swap_ab_option_node is not None
            swapped = state.swapped_dense_gemm_facts
            assert swapped is not None
            assert swapped.shape == (n, m, k)
            assert swapped.rhs_k_major and swapped.output_column_major
            seeds = bound.config_spec.compiler_seed_configs
            # Plain 2x2 multicast seeds stay intact alongside swapped seeds.
            assert any(s.config.get("tcgen05_cluster_n") == 2 for s in seeds)
            sw_seeds = [
                s
                for s in seeds
                if s.config.get("tcgen05_swap_ab") is True
                and s.config.get("tcgen05_tile_n") == expected_w
            ]
            assert sw_seeds
            for seed in sw_seeds:
                bound.config_spec.normalize(dict(seed.config), _fix_invalid=False)
            l2s = {tuple(s.config.get("l2_groupings") or ()) for s in sw_seeds}
            assert (1,) in l2s and (4,) in l2s
            code = bound.to_code(sw_seeds[0])
            assert (
                "OperandMajorMode.MN, cute.nvgpu.OperandMajorMode.K, "
                f"cutlass.Float32, cute.nvgpu.tcgen05.CtaGroup.TWO, (256, {expected_w})"
            ) in code
            assert "'d_column_major': True, 'd_transposed': True" in code
            assert "'lhs_tma_order': (1, 0)" in code
            assert "'rhs_tma_order': (0, 1)" in code

        # Explicit refusal & search repair for tcgen05_swap_ab knob:
        b2048 = mm_kn._bind_isolated(
            (
                torch.empty(2048, 2560, dtype=torch.bfloat16),
                torch.empty(2560, 2560, dtype=torch.bfloat16),
            )
        )
        sw_seed = next(
            s
            for s in b2048.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_swap_ab") is True
        )
        # tcgen05_swap_ab=True without tcgen05_tile_n is refused strictly, repaired off.
        no_tile = dict(sw_seed.config) | {"tcgen05_tile_n": 0}
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_swap_ab=True"):
            b2048.config_spec.normalize(dict(no_tile), _fix_invalid=False)
        b2048.config_spec.normalize(no_tile, _fix_invalid=True)
        assert no_tile["tcgen05_swap_ab"] is False
        # tcgen05_swap_ab=True with cluster_n=2 is refused strictly, repaired to 1.
        cn2 = dict(sw_seed.config) | {"tcgen05_cluster_n": 2}
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_cluster_n=1"):
            b2048.config_spec.normalize(dict(cn2), _fix_invalid=False)
        b2048.config_spec.normalize(cn2, _fix_invalid=True)
        assert cn2["tcgen05_cluster_n"] == 1
        b2048.config_spec.normalize(dict(cn2), _fix_invalid=False)
        # An odd-16 width (144) sampled with swap_ab=False flips to swap_ab=True
        # and reaches a fixed point of strict normalization.
        flipped = dict(sw_seed.config) | {"tcgen05_swap_ab": False}
        b2048.config_spec.normalize(flipped, _fix_invalid=True)
        assert flipped["tcgen05_swap_ab"] is True
        assert flipped["tcgen05_tile_n"] == 144
        b2048.config_spec.normalize(dict(flipped), _fix_invalid=False)
        # 128-row swapped pair (block_sizes=[256, 128, 64], tcgen05_tile_n=224)
        # renders cleanly on a 128-row CTA pair.
        b_sa62 = mm_kn._bind_isolated(
            (
                torch.empty(8192, 1024, dtype=torch.bfloat16),
                torch.empty(1024, 3072, dtype=torch.bfloat16),
            )
        )
        sw128 = helion.Config(
            block_sizes=[256, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_cta_group="two",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_swap_ab=True,
            tcgen05_tile_n=224,
            tcgen05_ab_stages=9,
            tcgen05_c_stages=2,
            tcgen05_acc_stages=2,
        )
        code128 = b_sa62.to_code(sw128)
        assert "CtaGroup.TWO, (128, 224)" in code128
        assert "'d_column_major': True, 'd_transposed': True" in code128
        # On 148-SM B200 (74 SM pairs), 2048x2560x1024 swapped picks 160
        # (130 tiles = 2 waves vs 144's 150 tiles = 3 waves), while explicit
        # 144 still renders cleanly.
        with patch.object(search_plan, "_cuda_num_sms_or_zero", return_value=148):
            b148 = mm_kn._bind_isolated(
                (
                    torch.empty(2048, 1024, dtype=torch.bfloat16),
                    torch.empty(1024, 2560, dtype=torch.bfloat16),
                )
            )
            sw148_widths = {
                s.config["tcgen05_tile_n"]
                for s in b148.config_spec.compiler_seed_configs
                if s.config.get("tcgen05_swap_ab") is True
            }
            assert sw148_widths == {160}
            explicit144 = helion.Config(
                block_sizes=[256, 256, 64],
                pid_type="persistent_interleaved",
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_swap_ab=True,
                tcgen05_tile_n=144,
                tcgen05_ab_stages=8,
                tcgen05_c_stages=2,
                tcgen05_acc_stages=2,
            )
            assert "CtaGroup.TWO, (256, 144)" in b148.to_code(explicit144)


def test_tcgen05_swap_ab_knob_refusals() -> None:
    # M-major A (swapped B would stay N-major), K-major B where as-written wins
    # (8192x3072x1024), N-major B shapes where the
    # wave model prefers as-written (8192x2304x768), unaligned output stride,
    # FP32 outputs, and kernels with K pinned below 64 do not offer
    # tcgen05_swap_ab and refuse explicit tcgen05_swap_ab=True.
    with gb300_target(), forbid_cuda_work():
        for kern, args in (
            (
                mm_kn,
                (
                    torch.empty(1024, 8192, dtype=torch.bfloat16).t(),
                    torch.empty(1024, 3072, dtype=torch.bfloat16),
                ),
            ),
            (
                mm_kn,
                (
                    torch.empty(8192, 1024, dtype=torch.bfloat16),
                    torch.empty(3072, 1024, dtype=torch.bfloat16).t(),
                ),
            ),
            (
                mm_kn,
                (
                    torch.empty(8192, 768, dtype=torch.bfloat16),
                    torch.empty(768, 2304, dtype=torch.bfloat16),
                ),
            ),
            (
                plain_mm_into,
                (
                    torch.empty(8192, 1024, dtype=torch.bfloat16),
                    torch.empty(1024, 3072, dtype=torch.bfloat16),
                    torch.empty(8192, 3074, dtype=torch.bfloat16)[:, :3072],
                ),
            ),
            (
                mm_kn_fp32,
                (
                    torch.empty(8192, 1024, dtype=torch.bfloat16),
                    torch.empty(1024, 3072, dtype=torch.bfloat16),
                ),
            ),
            (
                mm_kn_k16,
                (
                    torch.empty(8192, 1024, dtype=torch.bfloat16),
                    torch.empty(1024, 3072, dtype=torch.bfloat16),
                ),
            ),
        ):
            bound = kern._bind_isolated(args)
            assert bound.config_spec.tcgen05.swapped_dense_gemm_facts is None
            bad = dict(bound.config_spec.default_config().config) | {
                "tcgen05_swap_ab": True,
                "tcgen05_tile_n": 224,
            }
            with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_swap_ab=True"):
                bound.config_spec.normalize(bad, _fix_invalid=False)


def test_tcgen05_swap_ab_k_major_b_and_idle_sm_runner_up() -> None:
    # Tall K-major B GEMMs where transposed tiling beats as-written
    # (4096x2048x4096 -> swapped 2048x4096) register swapped_dense_gemm_facts
    # and seed both the top width (224, filling 152/152 pairs = 2.00 waves) and
    # the same-wave runner-up that leaves >= 4 pairs idle for PDL warm-up
    # (240, 144 pairs = 1.89 waves, 16 idle SMs), each with l2=[1] and [4].
    with gb300_target(), forbid_cuda_work():
        a = torch.empty(4096, 4096, dtype=torch.bfloat16)
        b = torch.empty(2048, 4096, dtype=torch.bfloat16).t()
        out = torch.empty(4096, 2048, dtype=torch.bfloat16)
        bound = plain_mm_into._bind_isolated((a, b, out))
        assert bound.config_spec.tcgen05.swapped_dense_gemm_facts is not None
        sw_seeds = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_swap_ab") is True
        ]
        widths = {
            (s.config.get("tcgen05_tile_n"), tuple(s.config.get("l2_groupings") or ()))
            for s in sw_seeds
        }
        assert (224, (1,)) in widths
        assert (224, (4,)) in widths
        assert (240, (1,)) in widths
        assert (240, (4,)) in widths
        mp_seeds = [s for s in sw_seeds if s.config["block_sizes"][1] == 512]
        assert len(mp_seeds) == 2
        assert {s.config.get("tcgen05_cluster_m") for s in mp_seeds} == {2, 4}
        assert all(s.config.get("tcgen05_tile_n") == 224 for s in mp_seeds)
        assert all(s.config.get("tcgen05_ab_stages") == 4 for s in mp_seeds)
        mp_code = bound.to_code(mp_seeds[0])
        assert "tcgen05_msub_tiled_mma" in mp_code
        assert "CtaGroup.TWO, (256, 224)" in mp_code
        assert "'d_transposed': True" in mp_code
        # Non-swapped search samples demote block_n=512 back to 256; strict
        # validation accepts explicit 256x512 N-paired tiles and refuses
        # non-swapped block_n=512 outside the N-paired envelope (e.g. 512x512).
        bad_non_sw = dict(bound.config_spec.default_config().config) | {
            "block_sizes": [256, 512, 64],
            "tcgen05_swap_ab": False,
        }
        repaired = dict(bad_non_sw)
        bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["block_sizes"][1] <= 256
        bad_non_sw_512m = dict(bad_non_sw) | {"block_sizes": [512, 512, 64]}
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_swap_ab=True"):
            bound.config_spec.normalize(bad_non_sw_512m, _fix_invalid=False)
        # Swapped M-paired demotes tcgen05_warp_spec_ab_load_warps > 1 back to 1.
        mp_load2 = dict(mp_seeds[0].config) | {"tcgen05_warp_spec_ab_load_warps": 2}
        bound.config_spec.normalize(mp_load2, _fix_invalid=True)
        assert mp_load2["tcgen05_warp_spec_ab_load_warps"] == 1
        code = bound.to_code(sw_seeds[0])
        assert "tma_atom_a" in code
        assert "'d_transposed': True" in code

        # Already-wide K-major B (2048x4096x4096) stays as-written.
        a_w = torch.empty(2048, 4096, dtype=torch.bfloat16)
        b_w = torch.empty(4096, 4096, dtype=torch.bfloat16).t()
        out_w = torch.empty(2048, 4096, dtype=torch.bfloat16)
        bound_w = plain_mm_into._bind_isolated((a_w, b_w, out_w))
        assert bound_w.config_spec.tcgen05.swapped_dense_gemm_facts is None

        # Small-grid tall GEMMs where cluster_m=2 search is off (1024x512 on
        # 152 SMs) must NOT widen block_n to 512.
        a_sm = torch.empty(1024, 4096, dtype=torch.bfloat16)
        b_sm = torch.empty(512, 4096, dtype=torch.bfloat16).t()
        out_sm = torch.empty(1024, 512, dtype=torch.bfloat16)
        bound_sm = plain_mm_into._bind_isolated((a_sm, b_sm, out_sm))
        assert bound_sm.config_spec.tcgen05.cluster_m2_search_constraints is None
        n_frag = bound_sm.config_spec.block_sizes[1]._fragment(bound_sm.config_spec)
        assert n_frag.high <= 256


def test_non_swapped_tall_gemm_keeps_n_search_ceiling_at_256() -> None:
    # A tall 16-bit GEMM with N % 512 == 0 whose K-major B is rejected for
    # swapped dense facts must not widen program N's search ceiling past 256.
    with gb300_target(), forbid_cuda_work():
        a = torch.empty(8192, 1024, dtype=torch.bfloat16)
        w = torch.empty(3072, 1024, dtype=torch.bfloat16)
        out = torch.empty(8192, 3072, dtype=torch.bfloat16)
        bound = plain_mm_into._bind_isolated((a, w.t(), out))
        state = bound.config_spec._cute_tcgen05_config
        assert state.swapped_dense_gemm_facts is None
        n_block = bound.config_spec.block_sizes[1]
        assert n_block.max_size == 256
