"""CPU checks of members loops on the tcgen05 pipeline (the member-interleaved
virtual concat, ``cute_mma._mma_member_chains``).

A members loop runs G GEMMs over one A tile in one K loop, the form
helion.inductor emits for horizontally fused matmuls that read a common input.
It lowers as one GEMM whose B stage stacks the G members' tiles: one MMA of
N = G * bn, one accumulator, each member's store draining its own columns.
Members past one MMA, and members over their own A operands under one shared
B (the swap-AB decode form), run member-major tiles: each tile is one
member's, named by the persistent scheduler's leading axis.
"""

from __future__ import annotations

import random
import re

import pytest
import torch

import helion
from helion._compiler.cute.tcgen05_config import smem
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl
from helion.runtime.cute.launch_descriptor import _compiled_dtypes

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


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
def members3(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y2 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc2 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, w1[tile_n, tile_k].T)
            acc2 = torch.addmm(acc2, xa, w2[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
        y2[tile_m, tile_n] = acc2.to(x.dtype)
    return y0, y1, y2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_relu(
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
        y1[tile_m, tile_n] = torch.relu(acc1).to(x.dtype)
    return y0, y1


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
def members5_kn(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    w4: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    m, k = x.size()
    n = w0.size(1)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y2 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y3 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y4 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc2 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc3 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc4 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_k, tile_n])
            acc1 = torch.addmm(acc1, xa, w1[tile_k, tile_n])
            acc2 = torch.addmm(acc2, xa, w2[tile_k, tile_n])
            acc3 = torch.addmm(acc3, xa, w3[tile_k, tile_n])
            acc4 = torch.addmm(acc4, xa, w4[tile_k, tile_n])
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
        y2[tile_m, tile_n] = acc2.to(x.dtype)
        y3[tile_m, tile_n] = acc3.to(x.dtype)
        y4[tile_m, tile_n] = acc4.to(x.dtype)
    return y0, y1, y2, y3, y4


def _kn_args(
    m: int = 8192, n: int = 1024, k: int = 4096, *, members: int = 2
) -> tuple[torch.Tensor, ...]:
    x = torch.empty(m, k, dtype=torch.bfloat16)
    return (x, *(torch.empty(k, n, dtype=torch.bfloat16) for _ in range(members)))


def _args(members: int, m: int = 8192, n: int = 1024, k: int = 4096):
    x = torch.empty(m, k, dtype=torch.bfloat16)
    return (x, *(torch.empty(n, k, dtype=torch.bfloat16) for _ in range(members)))


def _pair_config(bn: int, *, cluster_m: int = 2) -> helion.Config:
    return helion.Config(
        block_sizes=[256 if cluster_m == 2 else 128, bn, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=cluster_m,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=1,
        tcgen05_c_stages=2,
        l2_groupings=[1],
    )


def test_members_loop_searches_one_stacked_mma() -> None:
    # Two members cap the tile N at 128 (one 256-column MMA), three at 64.
    with gb300_target(), forbid_cuda_work():
        for kernel, members, cap in ((members2, 2, 128), (members3, 3, 64)):
            spec = kernel._bind_isolated(_args(members)).config_spec
            assert spec.tcgen05.search_enabled
            assert spec.block_sizes.block_id_lookup(1).max_size <= cap, members


def test_members_loop_renders_the_stacked_b_stage() -> None:
    # G = 2 on a CTA pair: one 256x256 MMA over the two members' 128-row
    # tiles, each CTA loading half of each member's rows into its view of
    # the stacked ring; each member's store drains its own columns of the
    # accumulator into its own output, the last one releasing the stage.
    with gb300_target(), forbid_cuda_work():
        bound = members2._bind_isolated(_args(2))
        code = bound.to_code(_pair_config(128))
    assert "CtaGroup.TWO, (256, 256)" in code
    assert (
        "tcgen05_member_sB_m1 = cute.make_tensor(cute.recast_ptr(smem_b + 1 * 64 * "
        "sB_layout.outer.stride[0][0]"
    ) in code
    assert code.count("cute.copy(tma_atom_b_m0, tma_gB_m0[") >= 2
    assert code.count("cute.copy(tma_atom_b_m1, tma_gB_m1[") >= 2
    assert "cute.copy(tma_atom_b, " not in code
    assert code.count("tcgen05_member_thr_mma.partition_C(") == 2
    assert code.count("tcgen05_acc_pipeline.consumer_release(") == 1
    assert "'rhs_member_idxs': [1, 2]" in code


def test_members_loop_renders_one_cta_and_three_members() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = members3._bind_isolated(_args(3))
        code = bound.to_code(_pair_config(64, cluster_m=1))
    assert "CtaGroup.ONE, (128, 192)" in code
    for g in range(3):
        assert f"cute.copy(tma_atom_b_m{g}, tma_gB_m{g}[" in code
    # one CTA: member g's subtiles follow member g - 1's
    assert "cutlass.Int32(2 * tcgen05_subtile_count_2 + _tcgen05_subtile)" in code


def test_members_loop_refuses_what_it_does_not_render() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def members2_cross_acc(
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
            y0[tile_m, tile_n] = (acc0 + acc1).to(x.dtype)
            y1[tile_m, tile_n] = acc1.to(x.dtype)
        return y0, y1

    with gb300_target(), forbid_cuda_work():
        # single-anchor unary epilogues now render on the stacked MMA
        bound_relu = members2_relu._bind_isolated(_args(2))
        assert bound_relu.config_spec.tcgen05.search_enabled
        assert bound_relu.config_spec.tcgen05.member_count == 2
        code_relu = bound_relu.to_code(_pair_config(128))
        assert "CtaGroup.TWO, (256, 256)" in code_relu
        # a cross-accumulator combine is not a per-member unary epilogue
        bound_cross = members2_cross_acc._bind_isolated(_args(2))
        assert not bound_cross.config_spec.tcgen05.search_enabled
        # a stacked N past one MMA
        bound = members2._bind_isolated(_args(2))
        with pytest.raises(helion.exc.InvalidConfig, match="differs in"):
            bound.to_code(_pair_config(256))


def test_n_major_members_stack_whole_swizzle_atoms() -> None:
    # N-major B: each CTA's share of a member is one 64-column SW128 atom,
    # the outermost mode of a stage, so its view only takes the stacked
    # stage stride.
    with gb300_target(), forbid_cuda_work():
        bound = members2_kn._bind_isolated(_kn_args())
        code = bound.to_code(_pair_config(128))
        assert (
            "cute.recast_ptr(smem_b + 1 * 4096, sB_layout.inner, "
            "dtype=cutlass.BFloat16), cute.make_layout("
            "tcgen05_member_sB_layout.outer.shape, stride=("
            "*tcgen05_member_sB_layout.outer.stride[:-1], "
            "sB_layout.outer.stride[-1])))"
        ) in code
        # a 32-column share would split a swizzle atom between members
        with pytest.raises(helion.exc.InvalidConfig, match="differs in"):
            bound.to_code(_pair_config(64))


def test_members_loop_search_stays_in_its_envelope() -> None:
    # Every seed and sampled config of a members loop renders the members
    # lowering: the stacked MMA, or member-major tiles where the
    # ``tcgen05_member_major`` knob asks for them (both forms are offered:
    # fresh outputs, a grid over (m, n)). The space keeps the TMA-store
    # epilogue and the persistent producer, and the repair caps the member
    # tile and the pair's rows.
    with gb300_target(), forbid_cuda_work():
        bound = members3._bind_isolated(_args(3))
        spec = bound.config_spec
        assert spec.tcgen05.member_major_offered
        seeds = spec.autotune_seed_configs()
        # (the stacked tiles fill the SMs: no member-major seed)
        assert [
            (seed.config["block_sizes"], seed.config["tcgen05_member_major"])
            for seed in seeds
        ] == [([256, 64, 64], False), ([128, 64, 64], False)]
        generation = ConfigGeneration(spec)
        state = random.getstate()
        random.seed(0)
        try:
            samples = [generation.unflatten(generation.random_flat()) for _ in range(6)]
        finally:
            random.setstate(state)
        for config in [*seeds, *samples]:
            code = bound.to_code(config)
            assert "tma_atom_b_m2" in code
            assert ("tcgen05_member_idx" in code) == (
                config.config.get("tcgen05_member_major") is True
            )


def test_narrow_members_seed_their_deepest_ring() -> None:
    # Two 32-row members stack a 64-column MMA: the one-CTA seed's ring is
    # as deep as the validation admits (past the six stages a wide tile
    # fits), where a narrow tile streams its K.
    with gb300_target(), forbid_cuda_work():
        bound = members2._bind_isolated(_args(2, n=32))
        seeds = bound.config_spec.autotune_seed_configs()
        stages = smem.max_ab_stages_that_fit(
            bound.config_spec.tcgen05, bm=128, bn=32, bk=64, cluster_m=1
        )
        assert stages > 6
        assert seeds[-1].config["block_sizes"] == [128, 32, 64]
        assert seeds[-1].config["tcgen05_ab_stages"] == stages
        for seed in seeds:
            assert "tma_atom_b_m1" in bound.to_code(seed)


def test_small_launches_seed_narrow_member_tiles() -> None:
    # A decode-sized M (the search's M bound is 64 rows) seeds a whole
    # 64-row one-CTA tile, or the pair where M is not a multiple of 64; a
    # launch whose widest tiles leave SMs idle seeds narrower member tiles,
    # down to 32 columns, and member-major tiles too where
    # the stacked tiles still leave SMs idle (counting a member-major
    # seed's tiles one member's each). Every seed renders its form.
    with gb300_target(), forbid_cuda_work():
        for (m, n), expected, member_major_too in (
            ((64, 1024), [([64, 32, 64], 1)], True),
            ((56, 14336), [([256, 128, 64], 2)], False),
            ((256, 1024), [([256, 32, 64], 2), ([128, 32, 64], 1)], True),
        ):
            bound = members2._bind_isolated(_args(2, m=m, n=n, k=1024))
            seeds = bound.config_spec.autotune_seed_configs()
            assert [
                (
                    seed.config["block_sizes"],
                    seed.config["tcgen05_cluster_m"],
                    seed.config["tcgen05_member_major"],
                )
                for seed in seeds
            ] == [
                (*tile, member_major)
                for member_major in ((False, True) if member_major_too else (False,))
                for tile in expected
            ]
            for seed in seeds:
                assert ("tcgen05_member_idx" in bound.to_code(seed)) == (
                    seed.config["tcgen05_member_major"]
                )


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


def test_register_stores_fit_each_members_share() -> None:
    # The 197-column rows preclude TMA stores. A pair divides 32
    # columns per product into 16 per CTA. The default accumulator
    # subtile of 32 columns would read two products in one store.
    with gb300_target(), forbid_cuda_work():
        for kernel, count in ((members2, 2), (members3, 3)):
            bound = kernel._bind_isolated(_args(count, m=2048, n=197, k=256))
            spec = bound.config_spec
            bound.to_code(spec.default_config())
            for seed in spec.autotune_seed_configs():
                bound.to_code(seed)
            code = bound.to_code(_pair_config(32))
            assert (
                "tcgen05_store_epi_tile = (cute.make_layout(128), cute.make_layout(16))"
                in code
            )


def test_interleaved_stores_use_each_members_tile_width() -> None:
    # Both outputs share an MMA, but neither has a unit stride. The SIMT
    # stores must advance one output tile per pid, even for separate views.
    with gb300_target(), forbid_cuda_work():
        out = torch.empty(512, 384, 2, dtype=torch.bfloat16)
        args = (*_args(2, m=384, n=512, k=256), out[..., 0].T, out[..., 1].T)
        bound = members2_into._bind_isolated(args)
        code = bound.to_code(_pair_config(32, cluster_m=1))
        for name in ("y0", "y1"):
            assert f"cute.local_tile({name}, (128, 32)," in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_reads_its_output(
    w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = w0.size()
    y0 = torch.ones([8192, k], dtype=w0.dtype, device=w0.device)
    y1 = torch.empty_like(y0)
    for tile_m, tile_n in hl.tile([8192, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = y0[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, w1[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc0.to(w0.dtype)
        y1[tile_m, tile_n] = acc1.to(w0.dtype)
    return y0, y1


def test_member_major_knob_picks_the_form_where_both_are_admissible() -> None:
    # Two members stack into one MMA, and their fresh outputs and (m, n)
    # grid admit member-major tiles too: ``tcgen05_member_major`` picks the
    # form. Outputs a caller passes in admit no member-major tiles (another
    # member's CTA could write them), nor an output the members read, so the
    # knob is not offered there and an explicit True is refused.
    config = _pair_config(32, cluster_m=1).config
    with gb300_target(), forbid_cuda_work():
        args = _args(2, m=128, n=1024, k=1024)
        bound = members2._bind_isolated(args)
        assert bound.config_spec.tcgen05.member_major_offered
        for member_major in (False, True):
            code = bound.to_code(
                helion.Config(**{**config, "tcgen05_member_major": member_major})
            )
            assert ("tcgen05_member_idx" in code) == member_major
        outputs = [torch.empty(128, 1024, dtype=torch.bfloat16) for _ in range(2)]
        into = members2_into._bind_isolated((*args, *outputs))
        assert not into.config_spec.tcgen05.member_major_offered
        assert "tma_atom_b_m1" in into.to_code(helion.Config(**config))
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_member_major"):
            into.to_code(helion.Config(**{**config, "tcgen05_member_major": True}))
        # An output read as the shared A: member 1's tile could read the rows
        # member 0's tile has stored. The stacked form reads both members' A
        # rows in the CTA that stores them.
        weights = [torch.empty(128, 128, dtype=torch.bfloat16) for _ in range(2)]
        aliased = members2_reads_its_output._bind_isolated(tuple(weights))
        assert not aliased.config_spec.tcgen05.member_major_offered
        assert "tma_atom_b_m1" in aliased.to_code(
            helion.Config(**_pair_config(128, cluster_m=1).config)
        )


def test_members_loop_output_edges_run_on_the_pair() -> None:
    # The one-CTA persistent launch runs whole tiles only; the pair's TMA
    # loads and stores clip an output edge, so the repair moves a members
    # loop with edges onto it.
    with gb300_target(), forbid_cuda_work():
        bound = members2._bind_isolated(_args(2, m=8000, n=1000))
        spec = bound.config_spec
        config = dict(_pair_config(128, cluster_m=1).config)
        spec.normalize(config, _fix_invalid=True)
        assert config["tcgen05_cluster_m"] == 2
        assert config["block_sizes"][0] == 256
        assert "tma_atom_b_m1" in bound.to_code(helion.Config(**config))
        # Member-major tiles (the ``tcgen05_member_major`` knob) are plain
        # GEMM tiles: they narrow to whole tiles instead, within the search's
        # bounds (128 rows here: an 8000-row loop's tiles would not).
        bound = members2._bind_isolated(_args(2, m=8064, n=1056))
        spec = bound.config_spec
        for member_major, expected in (
            (False, ([256, 128, 64], 2)),
            (True, ([128, 32, 64], 1)),
        ):
            config = {
                **_pair_config(128, cluster_m=1).config,
                "tcgen05_member_major": member_major,
            }
            spec.normalize(config, _fix_invalid=True)
            assert (config["block_sizes"], config["tcgen05_cluster_m"]) == expected
            code = bound.to_code(helion.Config(**config))
            assert ("tcgen05_member_idx" in code) == member_major
        # An 8000-row loop has no whole 128-row tile, and the M bound keeps
        # it off 64-row ones: its member-major tiles run on the pair too.
        bound = members2._bind_isolated(_args(2, m=8000, n=1056))
        config = {
            **_pair_config(128, cluster_m=1).config,
            "tcgen05_member_major": True,
        }
        bound.config_spec.normalize(config, _fix_invalid=True)
        assert (config["block_sizes"], config["tcgen05_cluster_m"]) == (
            [256, 128, 64],
            2,
        )
        assert "tcgen05_member_idx" in bound.to_code(helion.Config(**config))


def test_members_loop_config_without_pid_type_takes_the_default() -> None:
    # A config that omits pid_type takes the default allowed pid type, which is
    # persistent because both flat and xyz are disallowed for members loops.
    with gb300_target(), forbid_cuda_work():
        bound = members2._bind_isolated(_args(2))
        code = bound.to_code(
            helion.Config(block_sizes=[256, 128, 64], tcgen05_cluster_m=2)
        )
    assert "tma_atom_b_m1" in code


def test_members_loop_refuses_layout_overrides() -> None:
    # The member views and atoms take the default layouts: an override
    # would put the stacked ring and the member descriptors on different
    # swizzles.
    with gb300_target(), forbid_cuda_work():
        bound = members2._bind_isolated(_args(2))
        config = {
            **_pair_config(128).config,
            "tcgen05_layout_overrides_smem_swizzle_b": 0,
        }
        with pytest.raises(
            helion.exc.InvalidConfig, match="tcgen05_layout_overrides_smem_swizzle_b"
        ):
            bound.to_code(helion.Config(**config))


@helion.kernel(
    backend="cute", static_shapes=True, autotune_effort="none", dot_precision="ieee"
)
def members2_ieee(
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


def test_members_loop_without_tensor_maps_keeps_its_lowering() -> None:
    # Members load every operand through TMA. A member whose 8194-byte rows
    # no TensorMap addresses, and an fp32 loop that does not take tf32, keep
    # the lowering a members loop had before: one MMA per chain.
    with gb300_target(), forbid_cuda_work():
        x, w0, _ = _args(2)
        w1 = torch.empty(1024, 4097, dtype=torch.bfloat16)[:, :4096]
        bound = members2._bind_isolated((x, w0, w1))
        assert not bound.config_spec.tcgen05.search_enabled
        assert "tma_atom_b_m1" not in bound.to_code(bound.config_spec.default_config())
        args = (
            torch.empty(512, 256, dtype=torch.float32),
            *(torch.empty(256, 256, dtype=torch.float32) for _ in range(2)),
        )
        bound = members2_ieee._bind_isolated(args)
        assert "tma_atom_b_m1" not in bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_seeded(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.full([tile_m, tile_n], 1.0, dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, w1[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members3_kn(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(1)
    y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    y2 = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc2 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_k, tile_n])
            acc1 = torch.addmm(acc1, xa, w1[tile_k, tile_n])
            acc2 = torch.addmm(acc2, xa, w2[tile_k, tile_n])
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
        y2[tile_m, tile_n] = acc2.to(x.dtype)
    return y0, y1, y2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_mixed(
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
            acc1 = torch.addmm(acc1, xa, w1[tile_k, tile_n])
        y0[tile_m, tile_n] = acc0.to(x.dtype)
        y1[tile_m, tile_n] = acc1.to(x.dtype)
    return y0, y1


def test_members_loops_the_stacked_mma_does_not_render_keep_their_lowering() -> None:
    # A member with its own accumulator seed (the stacked MMA starts every
    # member's columns at zero), members whose B differ in majorness (not
    # one GEMM), and three N-major members over an output edge (their
    # 64-column tile runs on one CTA only, which runs whole tiles) are not
    # members loops; nor is a flat launch, the only pid type where K tails
    # keep the search off the persistent pipeline.
    with gb300_target(), forbid_cuda_work():
        bound = members2_mixed._bind_isolated(_args(2))
        assert not bound.config_spec.tcgen05.search_enabled
        assert "tma_atom_b_m1" not in bound.to_code(bound.config_spec.default_config())
        bound = members2_seeded._bind_isolated(_args(2))
        assert not bound.config_spec.tcgen05.search_enabled
        assert "tma_atom_b_m1" not in bound.to_code(bound.config_spec.default_config())
        x = torch.empty(500, 512, dtype=torch.bfloat16)
        ws = [torch.empty(512, 488, dtype=torch.bfloat16) for _ in range(3)]
        bound = members3_kn._bind_isolated((x, *ws))
        assert bound.config_spec.tcgen05.member_count <= 1
        assert "tma_atom_b_m1" not in bound.to_code(bound.config_spec.default_config())
        bound = members2._bind_isolated(_args(2))
        code = bound.to_code(helion.Config(block_sizes=[64, 64, 64], pid_type="flat"))
        assert "tma_atom_b_m1" not in code


def test_members_b_tensors_are_held_to_the_compiled_dtype() -> None:
    # The launcher compares every tensor a tcgen05 operand plan names with
    # the plan's element type, the members' B tensors included.
    plan = {
        "kind": "tcgen05_ab_tma",
        "input_dtype": "cutlass.BFloat16",
        "lhs_idx": 0,
        "rhs_idx": 1,
        "rhs_member_idxs": [1, 2],
    }
    assert dict(_compiled_dtypes([plan], None))[2] == ("cutlass.BFloat16",)


def test_members_past_one_mma_run_member_major_tiles() -> None:
    # Five N-major members take 5 x 64 = 320 columns at their narrowest, past
    # one MMA: each tile is one member's, the scheduler's leading axis
    # naming it, so the launch walks (member, m, n) as a bmm's (batch, m, n)
    # and the tile's member alone loads its B and stores its output.
    with gb300_target(), forbid_cuda_work():
        bound = members5_kn._bind_isolated(_kn_args(n=512, k=512, members=5))
        spec = bound.config_spec
        assert spec.tcgen05.member_major
        code = bound.to_code(_pair_config(256))
        assert "PersistentTileSchedulerParams((5 * 2, " in code
        assert "tcgen05_member_idx = virtual_pid % num_blocks_0" in code
        assert re.search(
            r"if tcgen05_member_idx == cutlass\.Int32\(4\):\n\s+"
            r"cute\.copy\(tma_atom_b_m4, ",
            code,
        )
        # the member's store waits for and releases the accumulator itself
        store = re.search(
            r"y4\[tile_m, tile_n\] = acc4\.to\(x\.dtype\)\n"
            r"(\s+)if tcgen05_member_idx == cutlass\.Int32\(4\):\n(.*?)\n\1\S",
            code,
            re.DOTALL,
        )
        assert store is not None
        assert "tcgen05_acc_pipeline.consumer_wait" in store.group(2)
        assert "tcgen05_acc_pipeline.consumer_release" in store.group(2)
        generation = ConfigGeneration(spec)
        state = random.getstate()
        random.seed(0)
        try:
            samples = [generation.unflatten(generation.random_flat()) for _ in range(4)]
        finally:
            random.setstate(state)
        for config in [*spec.autotune_seed_configs(), *samples]:
            assert "if tcgen05_member_idx == cutlass.Int32(1):" in bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_t_into(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    y0t: torch.Tensor,
    y1t: torch.Tensor,
) -> None:
    m, k = x.size()
    n = w0.size(0)
    for tile_n, tile_m in hl.tile([n, m]):
        acc0 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        acc1 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xt = x[tile_m, tile_k].T
            acc0 = torch.addmm(acc0, w0[tile_n, tile_k], xt)
            acc1 = torch.addmm(acc1, w1[tile_n, tile_k], xt)
        y0t[tile_n, tile_m] = acc0.to(x.dtype)
        y1t[tile_n, tile_m] = acc1.to(x.dtype)


def test_member_major_outputs_must_be_the_kernels_own() -> None:
    # Member-major tiles store each member from its own CTA: outputs a
    # caller passes in could overlap (the source orders the stores within a
    # tile), so such a loop keeps its lowering.
    with gb300_target(), forbid_cuda_work():
        x = torch.empty(32, 1024, dtype=torch.bfloat16)
        ws = [torch.empty(512, 1024, dtype=torch.bfloat16) for _ in range(2)]
        ys = [torch.empty(512, 32, dtype=torch.bfloat16) for _ in range(2)]
        bound = members2_t_into._bind_isolated((x, *ws, *ys))
        assert not bound.config_spec.tcgen05.member_major
        code = bound.to_code(bound.config_spec.default_config())
        assert "tcgen05_member_idx" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_t_into_views(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    m, k = x.size()
    n = w0.size(0)
    y0t = out0.view(n, m)
    y1t = out1.view(n, m)
    for tile_n, tile_m in hl.tile([n, m]):
        acc0 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        acc1 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xt = x[tile_m, tile_k].T
            acc0 = torch.addmm(acc0, w0[tile_n, tile_k], xt)
            acc1 = torch.addmm(acc1, w1[tile_n, tile_k], xt)
        y0t[tile_n, tile_m] = acc0.to(x.dtype)
        y1t[tile_n, tile_m] = acc1.to(x.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_t_mn(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0t = torch.empty([n, m], dtype=x.dtype, device=x.device)
    y1t = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc0 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        acc1 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xt = x[tile_m, tile_k].T
            acc0 = torch.addmm(acc0, w0[tile_n, tile_k], xt)
            acc1 = torch.addmm(acc1, w1[tile_n, tile_k], xt)
        y0t[tile_n, tile_m] = acc0.to(x.dtype)
        y1t[tile_n, tile_m] = acc1.to(x.dtype)


def test_member_major_needs_disjoint_outputs_and_an_mn_grid() -> None:
    # Views of the caller's tensors prove no disjointness (only recorded
    # factory allocations do), and a swap-AB loop whose grid walks (m, n) of
    # the output rather than the MMA's (m, n) gets no member axis: both keep
    # their lowering.
    with gb300_target(), forbid_cuda_work():
        x = torch.empty(32, 1024, dtype=torch.bfloat16)
        ws = [torch.empty(512, 1024, dtype=torch.bfloat16) for _ in range(2)]
        outs = [torch.empty(32, 512, dtype=torch.bfloat16) for _ in range(2)]
        for bound in (
            members2_t_into_views._bind_isolated((x, *ws, *outs)),
            members2_t_mn._bind_isolated((x, *ws)),
        ):
            assert not bound.config_spec.tcgen05.member_major
            code = bound.to_code(bound.config_spec.default_config())
            assert "tcgen05_member_idx" not in code


def test_member_a_tensors_are_held_to_the_compiled_dtype() -> None:
    plan = {
        "kind": "tcgen05_ab_tma",
        "input_dtype": "cutlass.BFloat16",
        "lhs_idx": 1,
        "rhs_idx": 0,
        "lhs_member_idxs": [1, 2],
    }
    assert dict(_compiled_dtypes([plan], None))[2] == ("cutlass.BFloat16",)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def members2_t(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n = w0.size(0)
    y0t = torch.empty([n, m], dtype=x.dtype, device=x.device)
    y1t = torch.empty([n, m], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc0 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        acc1 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xt = x[tile_m, tile_k].T
            acc0 = torch.addmm(acc0, w0[tile_n, tile_k], xt)
            acc1 = torch.addmm(acc1, w1[tile_n, tile_k], xt)
        y0t[tile_n, tile_m] = acc0.to(x.dtype)
        y1t[tile_n, tile_m] = acc1.to(x.dtype)
    return y0t, y1t


def test_the_member_axis_exists_only_where_member_major_tiles_run() -> None:
    # An unstaged member whose base is off 16 bytes (only the binding knows it)
    # keeps the loop's lowering, and its grid gets no member axis: the fallback
    # runs the root's own tiles, not G copies of them.
    unstaged_members2_t = helion.kernel(
        members2_t.fn,
        backend="cute",
        static_shapes=True,
        cute_stage_unaligned_operands=False,
    )
    with gb300_target(), forbid_cuda_work():
        x = torch.empty(32, 1024, dtype=torch.bfloat16)
        w0 = torch.empty(512, 1024, dtype=torch.bfloat16)
        shifted = torch.empty(512 * 1024 + 1, dtype=torch.bfloat16)[1:]
        bound = unstaged_members2_t._bind_isolated((x, w0, shifted.view(512, 1024)))
        code = bound.to_code(bound.config_spec.default_config())
        assert "tcgen05_member_idx" not in code
        bound = unstaged_members2_t._bind_isolated((x, w0, torch.empty_like(w0)))
        code = bound.to_code(bound.config_spec.default_config())
        assert "tcgen05_member_idx" in code


def test_members_loop_with_side_effect_declines_tcgen05() -> None:
    # A side effect beside the member stores (such as a relaxed atomic) would
    # run once per CTA under member-major tiles (G times per source tile), so
    # the loop is not admitted as a members loop.
    @helion.kernel
    def members2_atomic(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, counter: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = x.size()
        n = w0.size(0)
        y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
        y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc0 = hl.zeros([tm, tn], dtype=torch.float32)
            acc1 = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                a = x[tm, tk]
                acc0 = torch.addmm(acc0, a, w0[tn, tk].T)
                acc1 = torch.addmm(acc1, a, w1[tn, tk].T)
            hl.atomic_add(counter, [], 1, sem="relaxed")
            y0[tm, tn] = acc0.to(x.dtype)
            y1[tm, tn] = acc1.to(x.dtype)
        return y0, y1

    with gb300_target(), forbid_cuda_work():
        x, w0, w1 = _args(2, m=64, n=1024, k=512)
        counter = torch.empty((), dtype=torch.int32)
        bound = members2_atomic._bind_isolated((x, w0, w1, counter))
        code = bound.to_code(
            helion.Config(
                block_sizes=[64, 32, 64],
                pid_type="persistent_interleaved",
            )
        )
    assert bound.config_spec.tcgen05.member_count == 1
    assert "tma_atom_b_m1" not in code
    assert "tcgen05_member_idx" not in code


def test_members_loop_rank3_sliced_store_declines_tcgen05() -> None:
    # Storing into one plane of a rank-3 output (`out_g[0, tm, tn]`) does not
    # match the 2-D zero-offset output tile axes and must decline admission
    # rather than reaching store codegen and failing.
    @helion.kernel
    def members2_plane(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = x.size()
        n = w0.size(0)
        y0 = torch.empty([1, m, n], dtype=x.dtype, device=x.device)
        y1 = torch.empty([1, m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc0 = hl.zeros([tm, tn], dtype=torch.float32)
            acc1 = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                a = x[tm, tk]
                acc0 = torch.addmm(acc0, a, w0[tn, tk].T)
                acc1 = torch.addmm(acc1, a, w1[tn, tk].T)
            y0[0, tm, tn] = acc0.to(x.dtype)
            y1[0, tm, tn] = acc1.to(x.dtype)
        return y0, y1

    with gb300_target(), forbid_cuda_work():
        bound = members2_plane._bind_isolated(_args(2, m=512, n=512, k=512))
        code = bound.to_code(bound.config_spec.default_config())
    assert bound.config_spec.tcgen05.member_count == 1
    assert "tma_atom_b_m1" not in code


def test_small_members_loop_without_pid_type_disallows_xyz() -> None:
    # On a small grid (32 * 512 = 16384 < 65535), xyz would otherwise stay
    # allowed as allowed_pid_types[0] and fail strict normalization when a
    # config omits pid_type.
    with gb300_target(), forbid_cuda_work():
        x = torch.empty(32, 1024, dtype=torch.bfloat16)
        w0 = torch.empty(512, 1024, dtype=torch.bfloat16)
        w1 = torch.empty(512, 1024, dtype=torch.bfloat16)
        bound = members2_t._bind_isolated((x, w0, w1))
        assert "xyz" not in bound.config_spec.allowed_pid_types
        assert "flat" not in bound.config_spec.allowed_pid_types
        code = bound.to_code(helion.Config(block_sizes=[128, 32, 64]))
    assert "tma_atom_a_m1" in code


def test_members_loop_narrow_n_below_floor_keeps_valid_bounds() -> None:
    # Two K-major members with N=16 have max_search_n=16 < member_floor=32;
    # the search surface must skip the stacked tcgen05 candidate rather than
    # recording an inverted [32, 16] N range.
    with gb300_target(), forbid_cuda_work():
        bound = members2._bind_isolated(_args(2, m=512, n=16, k=512))
        spec = bound.config_spec
        assert all(bs.min_size <= bs.max_size for bs in spec.block_sizes)
        default_cfg = spec.default_config()
        spec.normalize(dict(default_cfg.config), _fix_invalid=False)
        for seed in spec.compiler_seed_configs:
            spec.normalize(dict(seed.config), _fix_invalid=False)


def test_members_loop_integer_output_declines_without_type_error() -> None:
    # Non-floating output dtypes decline admission cleanly instead of crashing
    # inside torch.finfo(dtype).
    @helion.kernel
    def members2_int32(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = x.size()
        n = w0.size(0)
        y0 = torch.empty([m, n], dtype=torch.int32, device=x.device)
        y1 = torch.empty([m, n], dtype=torch.int32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc0 = hl.zeros([tm, tn], dtype=torch.float32)
            acc1 = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                a = x[tm, tk]
                acc0 = torch.addmm(acc0, a, w0[tn, tk].T)
                acc1 = torch.addmm(acc1, a, w1[tn, tk].T)
            y0[tm, tn] = acc0.to(torch.int32)
            y1[tm, tn] = acc1.to(torch.int32)
        return y0, y1

    with gb300_target(), forbid_cuda_work():
        bound = members2_int32._bind_isolated(_args(2, m=512, n=512, k=512))
        assert bound.config_spec.tcgen05.member_count == 1
        code = bound.to_code(
            helion.Config(
                block_sizes=[128, 64, 64],
                pid_type="persistent_interleaved",
            )
        )
    assert "tma_atom_b_m1" not in code


def test_members_loop_extra_mask_store_declines_tcgen05() -> None:
    # A member store with extra_mask is not rendered by the member-interleaved
    # epilogue and must decline admission so it keeps the generic lowering.
    @helion.kernel
    def members2_masked(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = x.size()
        n = w0.size(0)
        y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
        y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc0 = hl.zeros([tm, tn], dtype=torch.float32)
            acc1 = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                a = x[tm, tk]
                acc0 = torch.addmm(acc0, a, w0[tn, tk].T)
                acc1 = torch.addmm(acc1, a, w1[tn, tk].T)
            hl.store(
                y0,
                [tm, tn],
                acc0.to(x.dtype),
                extra_mask=(tn.index < n - 8)[None, :],
            )
            y1[tm, tn] = acc1.to(x.dtype)
        return y0, y1

    with gb300_target(), forbid_cuda_work():
        bound = members2_masked._bind_isolated(_args(2, m=512, n=512, k=512))
        code = bound.to_code(bound.config_spec.default_config())
    assert bound.config_spec.tcgen05.member_count == 1
    assert "tma_atom_b_m1" not in code


def test_members_loop_prices_single_shared_c_ring() -> None:
    """A members loop's stores share one C ring in smem.default_layout_smem_bytes."""
    with gb300_target(), forbid_cuda_work():
        args2 = _args(2, m=512, n=512, k=512)
        bound2 = members2._bind_isolated(args2)
    st2 = bound2.config_spec._cute_tcgen05_config
    assert st2.member_count == 2
    smem_off = smem.default_layout_smem_bytes(
        st2,
        bm=256,
        bn=256,
        bk=64,
        cluster_m=2,
        ab_stages=5,
        c_stages=2,
        stage_rows=False,
        shared_fanout=False,
    )
    smem_shared = smem.default_layout_smem_bytes(
        st2,
        bm=256,
        bn=256,
        bk=64,
        cluster_m=2,
        ab_stages=5,
        c_stages=2,
        stage_rows=False,
        shared_fanout=True,
    )
    assert smem_off is not None and smem_shared is not None
    assert smem_off == smem_shared


def test_members_loop_epilogues_colvec_rowvec_residual_and_swap_ab() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def colvec_gemm2(
        h: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        rstd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, d = h.size()
        n = wg.size(0)
        og = torch.empty([m, n], dtype=h.dtype, device=h.device)
        ou = torch.empty([m, n], dtype=h.dtype, device=h.device)
        for tm, tn in hl.tile([m, n]):
            ag = hl.zeros([tm, tn], dtype=torch.float32)
            au = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(d):
                ha = h[tm, tk]
                ag = torch.addmm(ag, ha, wg[tn, tk].T)
                au = torch.addmm(au, ha, wu[tn, tk].T)
            r = rstd[tm][:, None]
            og[tm, tn] = torch.nn.functional.silu(r * ag).to(h.dtype)
            ou[tm, tn] = (r * au).to(h.dtype)
        return og, ou

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def qkv_bias_act(
        x: torch.Tensor,
        wq: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        bq: torch.Tensor,
        bk: torch.Tensor,
        bv: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m, k = x.size()
        n = wq.size(0)
        oq = torch.empty([m, n], dtype=x.dtype, device=x.device)
        ok = torch.empty([m, n], dtype=x.dtype, device=x.device)
        ov = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            aq = hl.zeros([tm, tn], dtype=torch.float32)
            ak = hl.zeros([tm, tn], dtype=torch.float32)
            av = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xa = x[tm, tk]
                aq = torch.addmm(aq, xa, wq[tn, tk].T)
                ak = torch.addmm(ak, xa, wk[tn, tk].T)
                av = torch.addmm(av, xa, wv[tn, tk].T)
            oq[tm, tn] = torch.nn.functional.silu(aq + bq[tn]).to(x.dtype)
            ok[tm, tn] = (ak + bk[tn]).to(x.dtype)
            ov[tm, tn] = torch.relu(av + bv[tn]).to(x.dtype)
        return oq, ok, ov

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def members2_res(
        x: torch.Tensor,
        w0: torch.Tensor,
        w1: torch.Tensor,
        r0: torch.Tensor,
        r1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = x.size()
        n = w0.size(0)
        y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
        y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            a0 = hl.zeros([tm, tn], dtype=torch.float32)
            a1 = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xa = x[tm, tk]
                a0 = torch.addmm(a0, xa, w0[tn, tk].T)
                a1 = torch.addmm(a1, xa, w1[tn, tk].T)
            y0[tm, tn] = (a0 + r0[tm, tn]).to(x.dtype)
            y1[tm, tn] = (a1 + r1[tm, tn]).to(x.dtype)
        return y0, y1

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def members2_alias_out(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = x.size()
        n = w0.size(0)
        y0 = torch.empty([m, n], dtype=x.dtype, device=x.device)
        y1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            a0 = hl.zeros([tm, tn], dtype=torch.float32)
            a1 = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                xa = x[tm, tk]
                a0 = torch.addmm(a0, xa, w0[tn, tk].T)
                a1 = torch.addmm(a1, xa, w1[tn, tk].T)
            y0[tm, tn] = a0.to(x.dtype)
            y1[tm, tn] = (a1 + y0[tm, tn]).to(x.dtype)
        return y0, y1

    with gb300_target(), forbid_cuda_work():
        # 1. Full-tile M=4096 colvec_gemm2: stacked 2-CTA & member-major
        h4 = torch.empty((4096, 4096), dtype=torch.bfloat16)
        wg = torch.empty((14336, 4096), dtype=torch.bfloat16)
        wu = torch.empty((14336, 4096), dtype=torch.bfloat16)
        ss4 = torch.empty((4096,), dtype=torch.float32)
        b4 = colvec_gemm2._bind_isolated((h4, wg, wu, ss4))
        assert b4.config_spec.tcgen05.member_count == 2
        assert b4.config_spec.tcgen05.member_major_offered
        assert not b4.config_spec.tcgen05.swap_ab
        code_stacked = b4.to_code(b4.config_spec.compiler_seed_configs[0])
        assert "tcgen05_aux" in code_stacked
        mm_cfg = dict(b4.config_spec.compiler_seed_configs[0].config)
        mm_cfg["tcgen05_member_major"] = True
        code_mm = b4.to_code(helion.Config(**mm_cfg))
        assert "tcgen05_member_idx" in code_mm and "tcgen05_aux" in code_mm

        # 2. Partial-M M=1000 colvec_gemm2: 2-CTA clipped seed only (no invalid 1-CTA seed)
        h1k = torch.empty((1000, 4096), dtype=torch.bfloat16)
        ss1k = torch.empty((1000,), dtype=torch.float32)
        b1k = colvec_gemm2._bind_isolated((h1k, wg, wu, ss1k))
        seeds1k = b1k.config_spec.compiler_seed_configs
        assert seeds1k and all(s.config["tcgen05_cluster_m"] == 2 for s in seeds1k)
        for seed in seeds1k:
            b1k.config_spec.normalize(dict(seed.config), _fix_invalid=False)
        code1k = b1k.to_code(seeds1k[0])
        assert "tcgen05_aux" in code1k

        # 3. Decode M=16 colvec_gemm2: swap_ab 1-CTA member-major with transposed colvec
        h16 = torch.empty((16, 4096), dtype=torch.bfloat16)
        ss16 = torch.empty((16,), dtype=torch.float32)
        b16 = colvec_gemm2._bind_isolated((h16, wg, wu, ss16))
        assert b16.config_spec.tcgen05.swap_ab
        assert b16.config_spec.tcgen05.member_count == 2
        code16 = b16.to_code(b16.config_spec.compiler_seed_configs[0])
        assert "stride=(0, 1)" in code16 and "tcgen05_aux" in code16

        # 3b. Small-grid partial-M M=300 N=512 colvec_gemm2: _member_seed_configs
        # must set static_persistent explicitly so 2-CTA seeds survive on high-SM GPUs.
        h300 = torch.empty((300, 512), dtype=torch.bfloat16)
        w512 = torch.empty((512, 512), dtype=torch.bfloat16)
        ss300 = torch.empty((300,), dtype=torch.float32)
        b300 = colvec_gemm2._bind_isolated((h300, w512, w512, ss300))
        seeds300 = b300.config_spec.compiler_seed_configs
        assert seeds300 and all(
            s.config["tcgen05_persistence_model"] == "static_persistent"
            for s in seeds300
        )

        # 3c. FP32-output swapped members with colvec must not use the single-row
        # scalar colvec fast-path (transposed colvecs vary across MMA N columns).
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def colvec_gemm2_fp32(
            h: torch.Tensor,
            wg: torch.Tensor,
            wu: torch.Tensor,
            rstd: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, d = h.size()
            n = wg.size(0)
            og = torch.empty([m, n], dtype=torch.float32, device=h.device)
            ou = torch.empty([m, n], dtype=torch.float32, device=h.device)
            for tm, tn in hl.tile([m, n]):
                ag = hl.zeros([tm, tn], dtype=torch.float32)
                au = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(d):
                    ha = h[tm, tk]
                    ag = torch.addmm(ag, ha, wg[tn, tk].T)
                    au = torch.addmm(au, ha, wu[tn, tk].T)
                r = rstd[tm][:, None]
                og[tm, tn] = r * ag
                ou[tm, tn] = r * au
            return og, ou

        x16 = torch.empty((16, 512), dtype=torch.bfloat16)
        b16_f32 = colvec_gemm2_fp32._bind_isolated((x16, w512, w512, ss16))
        assert b16_f32.config_spec.tcgen05.swap_ab
        code16_f32 = b16_f32.to_code(b16_f32.config_spec.compiler_seed_configs[0])
        assert "stride=(0, 1)" in code16_f32
        assert "[0, 0, 0, cutlass.Int32(_tcgen05_subtile)]" not in code16_f32

        # 4. 3-member QKV + per-member bias + mixed activations (prefill + decode swap_ab)
        b512 = torch.empty((512,), dtype=torch.bfloat16)
        bqkv = qkv_bias_act._bind_isolated((x16, w512, w512, w512, b512, b512, b512))
        assert bqkv.config_spec.tcgen05.swap_ab
        assert bqkv.config_spec.tcgen05.member_count == 3
        code_qkv = bqkv.to_code(bqkv.config_spec.compiler_seed_configs[0])
        assert "stride=(1, 0)" in code_qkv

        # 5. Exact 2-D residual: stacked admitted at M=512 (no aux-TMA search knob),
        # swap_ab declined at M=16
        r16 = torch.empty((16, 512), dtype=torch.bfloat16)
        bres16 = members2_res._bind_isolated((x16, w512, w512, r16, r16))
        assert not bres16.config_spec.tcgen05.swap_ab
        x512 = torch.empty((512, 512), dtype=torch.bfloat16)
        r512 = torch.empty((512, 512), dtype=torch.bfloat16)
        bres512 = members2_res._bind_isolated((x512, w512, w512, r512, r512))
        assert bres512.config_spec.tcgen05.member_count == 2
        assert (
            "tcgen05_aux_load_mode" not in bres512.config_spec.default_config().config
        )
        with pytest.raises(helion.exc.InvalidConfig):
            bres512.to_code(
                helion.Config(
                    **(
                        dict(bres512.config_spec.compiler_seed_configs[0].config)
                        | {"tcgen05_aux_load_mode": "epi_tma"}
                    )
                )
            )
        assert bres512.to_code(bres512.config_spec.compiler_seed_configs[0])

        # 6. Aliasing member output (fresh or argument) in another member's aux
        # declines the members loop altogether (stacked async TMA stores only
        # wait on SMEM reuse).
        balias = members2_alias_out._bind_isolated((x512, w512, w512))
        assert balias.config_spec.tcgen05.member_count == 1
        assert "tma_atom_b_m1" not in balias.to_code(
            balias.config_spec.default_config()
        )


def test_member_aux_uses_the_storage_guard_on_each_call() -> None:
    with gb300_target(), forbid_cuda_work():

        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def members2_arg_out_aux(
            x: torch.Tensor,
            w0: torch.Tensor,
            w1: torch.Tensor,
            y0: torch.Tensor,
            y1: torch.Tensor,
            r1: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = x.size()
            n = w0.size(0)
            for tm, tn in hl.tile([m, n]):
                a0 = hl.zeros([tm, tn], dtype=torch.float32)
                a1 = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    xa = x[tm, tk]
                    a0 = torch.addmm(a0, xa, w0[tn, tk].T)
                    a1 = torch.addmm(a1, xa, w1[tn, tk].T)
                y0[tm, tn] = a0.to(x.dtype)
                y1[tm, tn] = (a1 + r1[tm, tn]).to(x.dtype)
            return y0, y1

        x512 = torch.empty((512, 512), dtype=torch.bfloat16)
        w512 = torch.empty_like(x512)
        r512 = torch.empty_like(x512)
        y0_arg = torch.empty_like(x512)
        y1_arg = torch.empty_like(x512)
        args = (x512, w512, w512, y0_arg, y1_arg)
        barg = members2_arg_out_aux.bind((*args, r512))
        assert barg.config_spec.tcgen05.member_count == 2
        assert barg.config_spec.tcgen05.search_enabled
        assert "tma_atom_b_m1" in barg.to_code(barg.config_spec.default_config())

        # A fresh Tensor and Storage can still overlap y0_arg. Check
        # dispatch from both the kernel and the previously held bind.
        for alias in (y0_arg, torch.from_dlpack(y0_arg)):
            bad = members2_arg_out_aux.bind((*args, alias))
            assert bad is not barg
            assert barg._binding_of_call((*args, alias)) is bad
            assert bad.config_spec.tcgen05.member_count == 1
            assert not bad.config_spec.tcgen05.search_enabled
            assert "tma_atom_b_m1" not in bad.to_code(bad.config_spec.default_config())
        assert members2_arg_out_aux.bind((*args, torch.empty_like(r512))) is barg

        # A second root cannot share the persistent members grid. Without
        # this restriction binding raises InvalidConfig before codegen.
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def with_another_root(
            x: torch.Tensor,
            w0: torch.Tensor,
            w1: torch.Tensor,
            y0: torch.Tensor,
            y1: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            other = torch.empty(m, dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, w0.size(0)]):
                a0 = hl.zeros([tm, tn], dtype=torch.float32)
                a1 = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    xa = x[tm, tk]
                    a0 = torch.addmm(a0, xa, w0[tn, tk].T)
                    a1 = torch.addmm(a1, xa, w1[tn, tk].T)
                y0[tm, tn] = a0.to(x.dtype)
                y1[tm, tn] = a1.to(x.dtype)
            for tm in hl.tile(m):
                other[tm] = x[tm, 0]
            return other

        multi = with_another_root.bind(args)
        assert not multi.config_spec.tcgen05.search_enabled
        assert "tma_atom_b_m1" not in multi.to_code(multi.config_spec.default_config())


def test_the_default_of_a_members_loop_is_a_seed() -> None:
    # The base default streams K in blocks of 16 through a ring of two:
    # block_sizes=[64, 32, 16], tcgen05_ab_stages=2.
    with gb300_target(), forbid_cuda_work():
        for m, n, k in ((256, 256, 256), (512, 512, 512), (128, 64, 1008)):
            x = torch.empty((m, k), dtype=torch.bfloat16)
            w = torch.empty((n, k), dtype=torch.bfloat16)
            spec = (bound := members2._bind_isolated((x, w, w.clone()))).config_spec
            default = spec.default_config()
            seed = spec.compiler_seed_configs[0]
            assert default.config["block_sizes"] == seed.config["block_sizes"]
            assert default.config["block_sizes"][2] == 64
            assert default.config["pid_type"] == "persistent_interleaved"
            assert "tma_atom_b_m1" in bound.to_code(default)
        # A persistent grid runs no 64-deep tile over a K of 48.
        x = torch.empty((64, 48), dtype=torch.bfloat16)
        spec = members2._bind_isolated((x, x.clone(), x.clone())).config_spec
        assert spec.default_config().config["block_sizes"] == [64, 32, 32]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def biased_heads(
    x: torch.Tensor,
    w0: torch.Tensor,
    w1: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    y0: torch.Tensor,
    y1: torch.Tensor,
) -> None:
    m, k = x.size()
    for tile_m, tile_n in hl.tile([m, w0.size(0)]):
        acc0 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            acc0 = torch.addmm(acc0, xa, w0[tile_n, tile_k].T)
            acc1 = torch.addmm(acc1, xa, w1[tile_n, tile_k].T)
        y0[tile_m, tile_n] = (acc0 + b0[tile_n]).to(x.dtype)
        y1[tile_m, tile_n] = (acc1 + b1[tile_n]).to(x.dtype)


def test_a_warp_copies_only_its_members_columns_of_a_bias() -> None:
    # Each epilogue warp copies the FP32 bias of its tile to a row of its own
    # in shared memory. Two members of 64 columns share an MMA of 128 columns,
    # and the copy had as many:
    #
    #     copy = cute.make_tiled_copy_tv(
    #         <128-bit atom>, cute.make_layout(32), cute.make_layout(4)
    #     )
    #     src = cute.local_tile(b0, (64,), (tile_offset_1 // 64,))
    #     dst = smem[warp, None]  # 64 elements
    #
    # Lanes 16 to 31 then copied b0[64:128] over the row of the next warp:
    # y0[32, 0] was the sum for b0[64].
    x = torch.empty((1024, 256), dtype=torch.bfloat16)
    w = torch.empty((512, 256), dtype=x.dtype)
    b = torch.empty((512,))
    y = torch.empty((1024, 512), dtype=x.dtype)
    with gb300_target(), forbid_cuda_work():
        bound = biased_heads._bind_isolated(
            (x, w, w.clone(), b, b.clone(), y, torch.empty_like(y))
        )
        for cluster_m in (1, 2):
            copied = {}
            for bn in (64, 128):
                config = dict(_pair_config(bn, cluster_m=cluster_m).config)
                config["tcgen05_aux_load_placement"] = "pre_acc_wait"
                code = bound.to_code(helion.Config.from_dict(config))
                copied[bn] = [
                    int(lanes) * int(width)
                    for lanes, width in re.findall(
                        r"rowvec_tiled_copy_\d+ = .*make_layout\((\d+)\), "
                        r"cute\.make_layout\((\d+)\)\)",
                        code,
                    )
                ]
            assert copied == {64: [], 128: [128, 128]}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def gated_pair(x: torch.Tensor, g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = g.size(0)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        gate = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        up = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            xa = x[tile_m, tile_k]
            gate = torch.addmm(gate, xa, g[tile_n, tile_k].T)
            up = torch.addmm(up, xa, u[tile_n, tile_k].T)
        y[tile_m, tile_n] = (torch.nn.functional.silu(gate) * up).to(x.dtype)
    return y


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
def test_products_of_one_short_operand_use_register_mma(dtype: torch.dtype) -> None:
    # No tcgen05 tile has 16 rows, so the operand analyzer's candidates of
    # these loops enter no search. The biases are proved disjoint from y0
    # and y1 only after binding: before that the analyzer has no candidate
    # and the dag registers its knobs, and rendering with the recorded proof
    # must not take them back.
    x = torch.empty((16, 1008), dtype=dtype)
    w = torch.empty((64, 1008), dtype=dtype)
    b = torch.empty((64,), dtype=dtype)
    y = torch.empty((16, 64), dtype=dtype)
    with gb300_target(), forbid_cuda_work():
        heads = biased_heads.bind(
            (x, w, w.clone(), b, b.clone(), y, torch.empty_like(y))
        )
        gated = gated_pair.bind((x, w[:16], w[16:32]))
        for bound in (heads, gated):
            spec = bound.config_spec
            assert not spec.tcgen05.search_enabled
            assert spec.compiler_seed_configs[0].config["cute_mma_dag"] == "warp"
            configs = [
                spec.default_config(),
                *(
                    config
                    for _, config in ConfigGeneration(spec).seed_flat_config_pairs()
                ),
            ]
            for config in configs:
                code = bound.to_code(config)
                if config.config["cute_mma_dag"] == "warp":
                    assert code.count("_helion_mma_dag.mma_") >= 2
                    assert "cute.gemm(" not in code
            assert len(spec.cute_mma_dag_facts.dots) == 2


@pytest.mark.parametrize(
    "m,n,k,bias,on_tcgen05",
    (
        # Whole one-CTA tiles, on any grid.
        (256, 256, 256, True, True),
        (64, 64, 48, False, True),
        # CTA pairs clip the edges of M, N and K.
        (616, 768, 768, False, True),
        (616, 768, 768, True, True),
        (1000, 1024, 1024, True, True),
        (300, 1000, 1000, True, True),
        # Register MMA is faster on few outputs.
        (300, 256, 256, False, False),
        (300, 256, 256, True, False),
        (100, 256, 1008, False, False),
        # On more of them only until K outgrows the later start of a pair.
        (127, 1024, 256, True, False),
        (127, 1024, 1024, False, True),
        (127, 1024, 1024, True, True),
        # K = 48 gives the pair no whole K tile.
        (1000, 1024, 48, True, False),
    ),
)
def test_products_run_on_pairs_or_on_register_mma(
    m: int, n: int, k: int, bias: bool, on_tcgen05: bool
) -> None:
    # The search kept too few CTA pairs off the persistent grid, and a K tail
    # off any partial output tile. tcgen05 then had one flat candidate, whose
    # threads ran acc0 = acc0 + a * b for every output.
    x = torch.empty((m, k), dtype=torch.bfloat16)
    w = torch.empty((n, k), dtype=x.dtype)
    b = torch.empty((n,), dtype=x.dtype)
    y = torch.empty((m, n), dtype=x.dtype)
    with gb300_target(), forbid_cuda_work():
        if bias:
            bound = biased_heads.bind(
                (x, w, w.clone(), b, b.clone(), y, torch.empty_like(y))
            )
        else:
            bound = members2.bind((x, w, w.clone()))
        spec = bound.config_spec
        assert spec.tcgen05.search_enabled == on_tcgen05
        searched = [c for _, c in ConfigGeneration(spec).seed_flat_config_pairs()]
        for config in (spec.default_config(), *searched[:3]):
            code = bound.to_code(config)
            if on_tcgen05:
                assert "tma_atom_b_m1" in code
            else:
                assert "_helion_mma_dag" in code
        if on_tcgen05:
            # The search moved a pair to one CTA and back, and cut its ring
            # to the stages one CTA holds for 256 rows.
            seed = spec.compiler_seed_configs[0].config
            trips = -(-k // seed["block_sizes"][2])
            assert searched[0].config["tcgen05_ab_stages"] == min(
                seed["tcgen05_ab_stages"], trips
            )


def test_a_pair_loads_the_biases_of_members_while_k_runs() -> None:
    # The search applied a rule for the output edges of a single product to
    # the pair of a members loop. Its four C stages took the stores off TMA,
    # and each thread then loaded the bias of each output once K was done.
    x = torch.empty((616, 768), dtype=torch.bfloat16)
    w = torch.empty((768, 768), dtype=torch.bfloat16)
    b = torch.empty((768,), dtype=torch.bfloat16)
    y = torch.empty_like(x)
    with gb300_target(), forbid_cuda_work():
        bound = biased_heads.bind(
            (x, w, w.clone(), b, b.clone(), y, torch.empty_like(y))
        )
        spec = bound.config_spec
        searched = [c for _, c in ConfigGeneration(spec).seed_flat_config_pairs()]
        for config in (spec.default_config(), *searched):
            assert config.config["tcgen05_c_stages"] == 2
            code = bound.to_code(config)
            assert "tcgen05_tma_store_atom" in code
            # Both biases of a tile are on their way before the wait for K.
            copies = [f"cute.copy(tcgen05_aux_rowvec_smem_{i}_pf" for i in range(2)]
            assert max(map(code.index, copies)) < code.index(
                "tcgen05_acc_pipeline.consumer_wait("
            )
