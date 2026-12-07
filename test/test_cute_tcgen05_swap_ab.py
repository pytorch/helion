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

import pytest
import torch

import helion
from helion._compiler.cute import cute_mma
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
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
    # edge (N=1000) promotes the default to the CTA pair and skips the
    # non-whole one-CTA seed; a 24-row members_t narrows bn to 8 for whole
    # one-CTA tiles and keeps bk >= 32.
    with gb300_target(), forbid_cuda_work():
        b8 = members2._bind_isolated(_m_args(8, 512, 512))
        default8 = b8.config_spec.default_config()
        assert default8.config["block_sizes"][0] == 8
        assert default8.config["block_sizes"][2] >= 32
        assert "tcgen05_member_idx" in b8.to_code(default8)

        bedge = members2._bind_isolated(_m_args(16, 1000, 512))
        assert bedge.config_spec.default_config().config["tcgen05_cluster_m"] == 2
        assert not bedge.config_spec.autotune_seed_configs()
        assert "CtaGroup.TWO" in bedge.to_code(bedge.config_spec.default_config())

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
