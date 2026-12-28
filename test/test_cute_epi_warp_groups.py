"""Epilogue warp groups, the configured epilogue subtile and the auxiliary
prefetch ring of the tcgen05 role-local TMA-store epilogue (CPU, fake sm100).

``tcgen05_epi_warp_groups`` splits the subtile walk over G groups of four
epilogue warps (own named barrier, C stages and bulk-store groups each),
``tcgen05_epi_subtile_n`` pins the C subtile through the explicit-tile path
and ``tcgen05_aux_prefetch_subtiles`` reads the exact-shape auxiliary
fragment ``d`` subtiles ahead through a register ring. Every variant renders
the same per-element chain in the same K order (bitwise-equal outputs on the
GPU, checked at the end of the module); these tests pin the generated
structure, the admission rules, the SMEM pricing and the coverage group.
"""

from __future__ import annotations

import re
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch import Tensor
from torch._dynamo import device_interface

from test.test_cute_tcgen05_aux_fragment_hoist import HOIST
from test.test_cute_tcgen05_aux_fragment_hoist import ON
from test.test_cute_tcgen05_aux_fragment_hoist import PLACEMENT
from test.test_cute_tcgen05_aux_fragment_hoist import PRE
from test.test_cute_tcgen05_aux_fragment_hoist import SHARED
from test.test_cute_tcgen05_aux_fragment_hoist import _carriers
from test.test_cute_tcgen05_aux_fragment_hoist import _group
from test.test_cute_tcgen05_aux_fragment_hoist import _pair
from test.test_cute_tcgen05_aux_fragment_hoist import base_config
from test.test_cute_tcgen05_aux_fragment_hoist import bind
from test.test_cute_tcgen05_aux_fragment_hoist import cuda_trace  # noqa: F401
from test.test_cute_tcgen05_aux_fragment_hoist import gated_pair
from test.test_cute_tcgen05_aux_fragment_hoist import normalized
from test.test_cute_tcgen05_aux_fragment_hoist import pair_no_aux
from test.test_cute_tcgen05_aux_fragment_hoist import plain_single
from test.test_cute_tcgen05_aux_fragment_hoist import render
from test.test_cute_tcgen05_aux_fragment_hoist import residual_single
from test.test_cute_tcgen05_aux_fragment_hoist import state_of

import helion
from helion._compiler.cute.epilogue_fanout import FANOUT_CONFIG_KEY
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._compiler.cute.split_k_exchange import Tcgen05SplitKClusterNames
from helion._compiler.cute.split_k_exchange import render_split_k_cluster_exchange
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_EPI_GROUP_BARRIER_BASE_ID
from helion._compiler.cute.tcgen05_constants import TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_EPI_WARP_GROUP_CHOICES
from helion._compiler.cute.tcgen05_constants import TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import (
    tcgen05_aux_prefetch_bytes_per_thread,
)
from helion._compiler.cute.tcgen05_constants import tcgen05_role_launch_n_width
from helion._compiler.cute.tcgen05_epilogue_rounds import Tcgen05EpilogueRoundNames
from helion._compiler.cute.tcgen05_epilogue_rounds import Tcgen05LastTileStagingNames
from helion._compiler.cute.tcgen05_epilogue_rounds import render_last_tile_staging
from helion._compiler.cute.tcgen05_epilogue_rounds import render_round_subtile_loop
from helion._compiler.inductor_matmul import MatmulRates
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import epilogue_role as _epilogue_role
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

GROUPS = TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
SUBTILE = TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
PREFETCH = TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY
N32 = {SUBTILE: 32}
NARROW_TILE = "(cute.make_layout(128), cute.make_layout(32))"


def pair(*parts: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """The 256x256x64 CTA-pair fanout at the (128, 32) subtile."""
    config = _pair(256, 64, 5, N32, *parts)
    config.update(overrides)
    return config


def two_groups(*parts: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    """The 256x256x64 CTA-pair fanout with two epilogue warp groups."""
    return pair({GROUPS: 2}, *parts, **overrides)


def _bias_tanh(x: Tensor, w: Tensor, bias: Tensor) -> Tensor:
    m, k = x.shape
    n = w.size(0)
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    for i, j in hl.tile([m, n]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, x[i, r], w[j, r].T)
        z = acc.to(x.dtype).float() + bias[j].float()
        out[i, j] = torch.tanh(z).to(x.dtype)
    return out


@pytest.mark.parametrize(
    ("m", "k", "ratio", "expected"),
    [
        (4096, 128, 32, {4}),
        (4096, 256, 32, {3, 4}),
        (4096, 512, 32, {2, 3, 4}),
        (4096, 1024, 32, {2, 4}),
        (4096, 512, 8, {2, 4}),
        (512, 1024, 32, {2}),  # Only the narrow pair needs another wave.
        (4096, 512, None, set()),
        (128, 128, 32, set()),
    ],
)
def test_transcendental_seeds_follow_epilogue_pressure(
    m: int, k: int, ratio: int | None, expected: set[int]
) -> None:
    kernel = helion.kernel(
        _bias_tanh, backend="cute", static_shapes=True, autotune_effort="full"
    )
    rates = MatmulRates(scalar=1, bandwidth=1, mma=ratio) if ratio else None
    with patch.object(seeds, "matmul_rates", return_value=rates):
        bound = kernel._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((4096, k), dtype=torch.bfloat16),
                torch.empty(4096, dtype=torch.bfloat16),
            )
        )
        state = state_of(bound)
        with bound.env:
            generation = ConfigGeneration(bound.config_spec)
            candidates = seeds._paired_pipeline_seed_configs(state)
            assert candidates
            grouped = [s for s in candidates if s.config.get(GROUPS, 1) != 1]
            assert sorted(s.config[GROUPS] for s in grouped) == sorted(expected)
            for seed in grouped:
                _, canonical = generation.canonicalize_flat(generation.flatten(seed))
                config = canonical.config
                assert config[GROUPS] == seed.config[GROUPS]
                assert config[PLACEMENT] == "post_acc_wait"
                assert config["tcgen05_ab_stages"] == smem._paired_pipeline_stage_limit(
                    state, config
                )
                assert config["block_sizes"][1] // config[SUBTILE] >= config[GROUPS]
        if expected == {2, 4}:
            # With the dot on the critical path, a wider tile keeps
            # more multiply-adds in flight despite fewer A/B stages.
            for seed in grouped:
                assert seed.config["block_sizes"] == [256, 256, 64]
            assert [s.config["tcgen05_ab_stages"] for s in grouped] == [6, 5]
        if expected == {4}:
            (seed,) = grouped
            # The 128-column pair leaves room for six A/B stages.
            # The 256-column pair fits only five with four store rings.
            assert seed.config["block_sizes"] == [256, 128, 64]
            assert seed.config["tcgen05_ab_stages"] == 6
            code = bound.to_code(seed)
            assert "tcgen05_epi_group = tcgen05_warp_idx // cutlass.Int32(4)" in code
            assert "block=(32, 18, 1)" in code


@pytest.mark.cuda
def test_short_k_seed_matches_one_group_cuda() -> None:
    if not torch.cuda.is_available() or not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("requires SM100 tcgen05")
    device = torch.device("cuda", torch.cuda.current_device())
    if seeds.matmul_rates(torch.bfloat16, device) is None:
        pytest.skip("requires throughput estimates for the current device")
    kernel = helion.kernel(
        _bias_tanh, backend="cute", static_shapes=True, autotune_effort="full"
    )
    # Small dyadic products keep the reference dot exact regardless of
    # the order in which the different kernels accumulate its terms.
    x = torch.randint(-3, 4, (2048, 256), device=DEVICE).bfloat16() / 8
    w = torch.randint(-3, 4, (4096, 256), device=DEVICE).bfloat16() / 8
    bias = torch.randn(4096, device=DEVICE, dtype=torch.bfloat16)
    args = (x, w, bias)
    bound = kernel._bind_isolated(args)
    with bound.env:
        generation = ConfigGeneration(bound.config_spec)
        (seed,) = [
            config
            for _, config in generation.seed_flat_config_pairs()
            if config.config.get(GROUPS) == 4
        ]
    four = bound.compile_config(seed, allow_print=False)
    _, one = _compile(bound, **(seed.config | {GROUPS: 1}))
    expected = torch.tanh((x.float() @ w.float().T).bfloat16().float() + bias.float())
    result = four(*args)
    torch.testing.assert_close(result, expected.bfloat16())
    torch.testing.assert_close(result, one(*args), rtol=0, atol=0)
    torch.testing.assert_close(result, four(*args), rtol=0, atol=0)


def test_cpu_target_leaves_cuda_device_properties_alone() -> None:
    device = torch.device("cuda:0")
    before = dict(device_interface.caching_worker_device_properties)
    outside = seeds.matmul_rates
    with gb300_target():
        rates = seeds.matmul_rates(torch.bfloat16, device)
        assert rates is not None
        # 2500 TFLOPS of bf16 and 80 of fp32.
        assert rates.mma / rates.scalar == 2500 / 80
    assert seeds.matmul_rates is outside
    assert device_interface.caching_worker_device_properties == before


def test_plain_store_skips_grouped_epilogue_seeds() -> None:
    bound = bind(plain_single)
    with bound.env:
        candidates = seeds._paired_pipeline_seed_configs(state_of(bound))
    assert all(seed.config.get(GROUPS, 1) == 1 for seed in candidates)


def test_two_group_hoist_renders_the_grouped_epilogue() -> None:
    bound = bind(gated_pair)
    code = render(bound, two_groups(ON))
    # Roles: eight epilogue warps, the MMA and TMA warps after them, and the
    # per-warp group / leader predicates; warps w and w + 4 share TMEM lanes.
    assert "tcgen05_epi_active = tcgen05_warp_idx < cutlass.Int32(8)" in code
    assert "tcgen05_exec_active = tcgen05_warp_idx == cutlass.Int32(8)" in code
    assert "tcgen05_tma_warp = tcgen05_warp_idx == cutlass.Int32(9)" in code
    assert "tcgen05_epi_group = tcgen05_warp_idx // cutlass.Int32(4)" in code
    assert (
        "tcgen05_epi_leader = tcgen05_warp_idx % cutlass.Int32(4) == cutlass.Int32(0)"
        in code
    )
    assert (
        "tcgen05_epi_tidx = tcgen05_lane_idx + tcgen05_warp_idx % cutlass.Int32(4) "
        "* cutlass.Int32(32) if tcgen05_epi_active else cutlass.Int32(0)"
    ) in code
    # No setmaxnreg split; the launch pins one CTA per SM instead.
    assert "setmaxregister" not in code
    assert "_helion_cute_min_blocks_per_mp = 1" in code
    assert "block=(32, 10, 1)" in code
    # Barriers and pipelines count every group's warps.
    assert "NamedBarrier(barrier_id=1, num_threads=288)" in code
    assert "CooperativeGroup(cutlass.pipeline.Agent.Thread, cutlass.Int32(16))" in code
    assert (
        code.count(
            "NamedBarrier(barrier_id=cutlass.Int32(6) + tcgen05_epi_group, "
            "num_threads=cutlass.Int32(128))"
        )
        == 1
    )
    # One shared ring across both outputs: two stages per group, four in total;
    # each group's bulk-store accounting is two deep.
    assert code.count("'num_c_stage': cutlass.Int32(4)") == 2
    assert code.count("tcgen05_store_epi_tile, 4)") == 1
    assert code.count("tcgen05_store_epi_tile_1, 4)") == 0
    assert code.count("PipelineTmaStore.create(num_stages=2, ") == 1
    assert code.count("'c_stage_count': 4") == 2
    assert code.count("'epi_tile_m': 128, 'epi_tile_n': 32, 'd_store_box_n': 32") == 2
    assert code.count(NARROW_TILE) == 3
    role = _epilogue_role(code)
    # The group's whole fragment (four of the eight subtiles) is read ahead of
    # the accumulator wait, which precedes the loop; the loop walks every
    # second subtile and releases the accumulator once after it.
    ring = [
        role.index(
            f"cute.autovec_copy(tcgen05_tTR_gAux_grouped_0[None, None, None, "
            f"cutlass.Int32({2 * j}) + tcgen05_epi_group], tcgen05_aux_ring_0_{j})"
        )
        for j in range(4)
    ]
    wait = role.index("tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)")
    loop = role.index(
        "for _tcgen05_local in cutlass.range_constexpr(tcgen05_local_count):"
    )
    assert max(ring) < wait < loop
    assert "tcgen05_local_count = (tcgen05_subtile_count + 1) // 2" in role
    assert "assert cutlass.const_expr(tcgen05_subtile_count == 8)" in role
    assert (
        "_tcgen05_subtile = cutlass.Int32(2 * _tcgen05_local) + tcgen05_epi_group"
        in role
    )
    assert (
        "tcgen05_aux_loaded_0 = tcgen05_aux_ring_0[_tcgen05_local % 4].load()" in role
    )
    assert (
        role.count(
            "if tcgen05_epi_leader:\n                    tcgen05_c_pipeline.producer_acquire()"
        )
        == 2
    )
    assert (
        "tcgen05_c_buffer = tcgen05_epi_group * cutlass.Int32(2) + "
        "((tcgen05_tma_store_role_tile * cutlass.Int32(4) + "
        "cutlass.Int32(_tcgen05_local)) * cutlass.Int32(2) + cutlass.Int32(0)) "
        "% cutlass.Int32(2)"
    ) in role
    # Each output's acquire, each output's fence + TMA store + commit, and the
    # tail drain belong to each group's leader warp.
    assert code.count("if tcgen05_epi_leader:") == 5
    assert "tcgen05_warp_idx == cutlass.Int32(0)" not in role
    release = role.index("cute.arch.fence_view_async_tmem_load()")
    commit = role.index("tcgen05_c_pipeline.producer_commit()")
    assert commit < release
    assert (
        "            cute.arch.fence_view_async_tmem_load()\n"
        "            with cute.arch.elect_one():\n"
        "                tcgen05_acc_pipeline.consumer_release("
        "tcgen05_acc_consumer_state)\n"
        "            if tcgen05_epi_active:\n"
        "                tcgen05_acc_consumer_state.advance()"
    ) in role
    # The per-subtile read, the one-group hoist and the K loop's unroll are
    # untouched by the knobs.
    assert "tcgen05_aux_rmem_full_0" not in code
    assert "cute.autovec_copy(tcgen05_tTR_gAux_subtile_0" not in code
    assert "unroll=1" not in code
    # One stage per group: the single shared ring shrinks to two stages in total.
    one_stage = render(bound, two_groups(ON, tcgen05_c_stages=1))
    assert one_stage.count("'num_c_stage': cutlass.Int32(2)") == 2
    assert one_stage.count("PipelineTmaStore.create(num_stages=1, ") == 1
    assert (
        "tcgen05_c_buffer = tcgen05_epi_group * cutlass.Int32(1) + "
        "((tcgen05_tma_store_role_tile * cutlass.Int32(4) + "
        "cutlass.Int32(_tcgen05_local)) * cutlass.Int32(2) + cutlass.Int32(0)) "
        "% cutlass.Int32(1)"
    ) in one_stage


def test_defaults_render_byte_identical_to_the_knobless_config() -> None:
    bound = bind(gated_pair)
    for config in (_pair(256, 64, 5), base_config(PRE, SHARED, ON)):
        plain = render(bound, config)
        explicit = render(bound, config | {GROUPS: 1, SUBTILE: None, PREFETCH: 0})
        assert explicit == plain
        # The TMA role may emit ``cutlass.range_constexpr`` for its bulk L2
        # prefetch loop; check that the epilogue role itself stays un-unrolled.
        assert "range_constexpr" not in _epilogue_role(plain)
        assert "tcgen05_epi_group" not in plain
        assert "tcgen05_aux_ring" not in plain
        assert "_helion_cute_min_blocks_per_mp" not in plain


def test_prefetch_ring_renders_the_subtile_reads_ahead() -> None:
    bound = bind(gated_pair)
    code = render(bound, _pair(256, 64, 5, N32, {PREFETCH: 3}))
    role = _epilogue_role(code)
    # Four buffers; the first three fragments ahead of the accumulator wait,
    # which stays at subtile 0 inside the (trace-time) loop.
    for j in range(4):
        assert (
            f"tcgen05_aux_ring_0_{j} = cute.make_rmem_tensor("
            "cute.make_layout(tcgen05_tRS_rAcc_1.shape), cutlass.Float16)"
        ) in role
    for j in range(3):
        assert (
            f"cute.autovec_copy(tcgen05_tTR_gAux_grouped_0[None, None, None, "
            f"cutlass.Int32({j})], tcgen05_aux_ring_0_{j})"
        ) in role
    loop = role.index(
        "for _tcgen05_subtile in cutlass.range_constexpr(tcgen05_subtile_count):"
    )
    assert role.index("tcgen05_aux_ring_0_2)") < loop
    assert (
        "                if cutlass.const_expr(_tcgen05_subtile + 3 < 8):\n"
        "                    cute.autovec_copy(tcgen05_tTR_gAux_grouped_0"
        "[None, None, None, cutlass.Int32(_tcgen05_subtile + 3)], "
        "tcgen05_aux_ring_0[(_tcgen05_subtile + 3) % 4])\n"
        "                tcgen05_aux_loaded_0 = tcgen05_aux_ring_0"
        "[_tcgen05_subtile % 4].load()"
    ) in role
    assert "if cutlass.const_expr(_tcgen05_subtile == 0):" in role
    assert (
        "if tcgen05_warp_idx == cutlass.Int32(0):\n"
        "                    tcgen05_c_pipeline.producer_acquire()"
    ) in role
    assert (
        "if cutlass.const_expr(_tcgen05_subtile == tcgen05_subtile_count_1 - 1):"
        in role
    )
    # One group: four warps, two-stage rings, warp 0 issues the stores.
    assert "block=(32, 6, 1)" in code
    assert "tcgen05_epi_group" not in code
    assert code.count("'num_c_stage': cutlass.Int32(2)") == 2
    assert "setmaxregister_increase(256)" in code
    # A depth that reaches the whole tile is the hoist's job: refused.
    with pytest.raises(InvalidConfig, match="deepest fitting depth 3"):
        normalized(bound, _pair(256, 64, 5, N32, {PREFETCH: 4}))
    assert (
        normalized(bound, _pair(256, 64, 5, N32, {PREFETCH: 4}), fix_invalid=True)[
            PREFETCH
        ]
        == 3
    )


def test_ragged_group_split_guards_the_missing_subtile() -> None:
    bound = bind(gated_pair)
    code = render(
        bound,
        pair({GROUPS: 3, PREFETCH: 2}, tcgen05_c_stages=1),
    )
    role = _epilogue_role(code)
    assert "block=(32, 14, 1)" in code
    assert "NamedBarrier(barrier_id=1, num_threads=416)" in code
    assert "CooperativeGroup(cutlass.pipeline.Agent.Thread, cutlass.Int32(24))" in code
    assert "tcgen05_local_count = (tcgen05_subtile_count + 2) // 3" in role
    assert (
        "_tcgen05_subtile = cutlass.Int32(3 * _tcgen05_local) + tcgen05_epi_group"
        in role
    )
    # The ring index strides by the group's own subtile count per tile
    # (3, 3, 2 for eight subtiles over three groups), so consecutive commits
    # of a group cycle its stages and the bulk-store drain
    # (``wait_group.read(c_stages - 1)``) covers every stage's reuse.
    ragged_index = (
        "((tcgen05_tma_store_role_tile * ((cutlass.Int32(10) - tcgen05_epi_group) "
        "// cutlass.Int32(3)) + cutlass.Int32(_tcgen05_local)) * cutlass.Int32(2) "
        "+ cutlass.Int32(0)) % cutlass.Int32("
    )
    assert (
        f"tcgen05_c_buffer = tcgen05_epi_group * cutlass.Int32(1) + {ragged_index}1)"
        in role
    )
    two_stages = pair({GROUPS: 3, PREFETCH: 2}, tcgen05_c_stages=2, tcgen05_ab_stages=4)
    assert normalized(bound, two_stages).items() >= two_stages.items()
    two_stage_role = _epilogue_role(render(bound, two_stages))
    assert (
        f"tcgen05_c_buffer = tcgen05_epi_group * cutlass.Int32(2) + {ragged_index}2)"
        in two_stage_role
    )
    # The grouped hoist is priced at the long groups' three subtile
    # fragments (192 bytes per thread), like the lowering's ring budget.
    ragged_hoist = pair(
        {GROUPS: 3}, {HOIST: True}, tcgen05_c_stages=2, tcgen05_ab_stages=4
    )
    assert repair.aux_fragment_hoist_admissible(state_of(bound), ragged_hoist)
    assert normalized(bound, ragged_hoist).items() >= ragged_hoist.items()
    assert "tcgen05_aux_ring_0 = (tcgen05_aux_ring_0_0, tcgen05_aux_ring_0_1, " in (
        render(bound, ragged_hoist)
    )
    # Eight subtiles over three groups: the third local subtile exists for
    # groups 0 and 1 only, so the body and the ring's read of it are guarded.
    assert (
        "                if _tcgen05_subtile < cutlass.Int32(tcgen05_subtile_count):\n"
        "                    if cutlass.const_expr(_tcgen05_local + 2 < 3):\n"
        "                        if _tcgen05_subtile + cutlass.Int32(6) < "
        "cutlass.Int32(tcgen05_subtile_count_1):\n"
        "                            cute.autovec_copy(tcgen05_tTR_gAux_grouped_0"
        "[None, None, None, _tcgen05_subtile + cutlass.Int32(6)], "
        "tcgen05_aux_ring_0[(_tcgen05_local + 2) % 3])\n"
        "                    tcgen05_aux_loaded_0 = tcgen05_aux_ring_0"
        "[_tcgen05_local % 3].load()"
    ) in role
    # The two fragments read ahead of the wait (subtiles g and g + 3) exist
    # for every group: no guard.
    assert (
        "cute.autovec_copy(tcgen05_tTR_gAux_grouped_0[None, None, None, "
        "cutlass.Int32(3) + tcgen05_epi_group], tcgen05_aux_ring_0_1)"
    ) in role
    assert "cutlass.Int32(6) + tcgen05_epi_group" not in role
    # The accumulator release after the loop is unguarded: every group's
    # warps arrive.
    assert (
        "            cute.arch.fence_view_async_tmem_load()\n"
        "            with cute.arch.elect_one():\n"
    ) in role


def test_group_barrier_ids_skip_the_pipeline_init_barrier() -> None:
    # The one-CTA merged-init path declares the 96-thread pipeline-init
    # barrier (id 3), and the row-union / CLC kernels own ids 4 and 5; the
    # groups' 128-thread barriers take ids from 6 so no id carries two
    # differently-counted uses.
    assert TCGEN05_EPI_GROUP_BARRIER_BASE_ID == 6
    bound = bind(rows=1024, columns=1024)
    code = render(
        bound,
        normalized(
            bound,
            base_config(
                PRE,
                SHARED,
                {GROUPS: 2, HOIST: True},
                tcgen05_c_stages=1,
                tcgen05_ab_stages=4,
            ),
        ),
    )
    assert (
        "tcgen05_pipeline_init_barrier = cutlass.pipeline.NamedBarrier(barrier_id=3, num_threads=96)"
        in code
    )
    static_ids = {
        int(match) for match in re.findall(r"NamedBarrier\(barrier_id=(\d+),", code)
    }
    assert static_ids == {1, 3}
    group_ids = re.findall(
        r"NamedBarrier\(barrier_id=cutlass\.Int32\((\d+)\) \+ tcgen05_epi_group,", code
    )
    assert group_ids == ["6"]
    assert not static_ids & set(
        range(
            TCGEN05_EPI_GROUP_BARRIER_BASE_ID,
            TCGEN05_EPI_GROUP_BARRIER_BASE_ID + max(TCGEN05_EPI_WARP_GROUP_CHOICES),
        )
    )
    # The one-group render keeps its own id.
    one_group = render(
        bound,
        normalized(
            bound,
            base_config(PRE, SHARED, {HOIST: True}, tcgen05_ab_stages=4),
        ),
    )
    assert (
        "NamedBarrier(barrier_id=cutlass.Int32(2), num_threads=cutlass.Int32(128))"
        in one_group
    )


def test_groups_render_single_output_and_aux_free_epilogues() -> None:
    # A single-output aux epilogue needs no fanout: the wait precedes and the
    # release follows the one grouped loop, the ring prefetches the operand.
    bound = bind(residual_single)
    code = render(
        bound,
        base_config(
            PRE,
            N32,
            {GROUPS: 2, PREFETCH: 1},
            block_sizes=[256, 256, 64],
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=5,
            tcgen05_c_stages=2,
        ),
    )
    role = _epilogue_role(code)
    assert "block=(32, 10, 1)" in code
    assert role.index("tcgen05_acc_pipeline.consumer_wait(") < role.index(
        "for _tcgen05_local in cutlass.range_constexpr("
    )
    assert "tcgen05_aux_ring_0 = (tcgen05_aux_ring_0_0, tcgen05_aux_ring_0_1)" in role
    assert role.count("tcgen05_c_pipeline.producer_commit()") == 1
    # Two outputs without an auxiliary operand: the groups alone.
    no_aux = two_groups()
    no_aux.pop(PLACEMENT)
    no_aux.pop(HOIST)
    code = render(bind(pair_no_aux), no_aux)
    assert "tcgen05_aux_ring" not in code
    assert "tcgen05_epi_group = tcgen05_warp_idx // cutlass.Int32(4)" in code
    assert code.count("if tcgen05_epi_leader:") == 5
    # A plain store at its own narrow subtile takes the groups too.
    code = render(
        bind(plain_single),
        base_config(
            {GROUPS: 2},
            block_sizes=[256, 256, 64],
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=6,
            tcgen05_c_stages=2,
        ),
    )
    assert NARROW_TILE in code and "block=(32, 10, 1)" in code
    assert "tcgen05_local_count = (tcgen05_subtile_count + 1) // 2" in code


def test_subtile_knob_is_admitted_and_priced() -> None:
    bound = bind(gated_pair)
    state = state_of(bound)
    for width in (32, 64):
        strict = normalized(bound, _pair(256, 64, 5, {SUBTILE: width}))
        assert strict[SUBTILE] == width
    with pytest.raises(InvalidConfig, match="must be one of"):
        normalized(bound, _pair(256, 64, 5, {SUBTILE: 48}))
    with pytest.raises(InvalidConfig, match="needs 32-bit outputs"):
        normalized(bound, _pair(256, 64, 5, {SUBTILE: 16}))
    with pytest.raises(InvalidConfig, match="layout_strategy='default'"):
        normalized(
            bound,
            _pair(
                256,
                64,
                5,
                N32,
                {
                    "tcgen05_layout_strategy": "explicit_epi_tile",
                    "tcgen05_layout_overrides_epi_tile_m": 128,
                    "tcgen05_layout_overrides_epi_tile_n": 32,
                    "tcgen05_layout_overrides_d_store_box_n": 32,
                },
            ),
        )
    # The (128, 32) subtile halves each output's ring (32 -> 16 KiB at two
    # stages): six AB stages fit beside two rings at bk=64; two groups double
    # the stages back (five), one stage per group frees them again (six).
    kwargs: dict[str, Any] = {
        "bm": 256,
        "bn": 256,
        "bk": 64,
        "cluster_m": 2,
        "c_stages": 2,
        "stage_rows": False,
    }

    def deepest(**extra: Any) -> int:
        return max(
            ab
            for ab in range(1, 9)
            if smem.default_layout_smem_fits(state, **(kwargs | extra), ab_stages=ab)
        )

    assert deepest() == 5
    assert deepest(epi_subtile_n=32) == 6
    assert deepest(epi_subtile_n=32, epi_warp_groups=2) == 5
    assert deepest(epi_subtile_n=32, epi_warp_groups=2, c_stages=1) == 6
    assert deepest(epi_subtile_n=64, epi_warp_groups=2) == 3
    assert smem.default_layout_smem_bytes(
        state, **kwargs, ab_stages=1
    ) - smem.default_layout_smem_bytes(
        state, **kwargs, ab_stages=1, epi_subtile_n=32
    ) == (2 * 2 * 128 * 32 * 2)
    # The pair admission and the ring judge read the knobs: with the shared
    # single C ring, ab6 fits at both the narrow subtile and the plan's, and
    # with two epilogue warp groups too (overflowing at ab7); fanout off keeps
    # two separate rings and refuses ab6 at the plan's (128, 64) subtile.
    assert normalized(bound, _pair(256, 64, 6, N32))["tcgen05_ab_stages"] == 6
    assert normalized(bound, _pair(256, 64, 6))["tcgen05_ab_stages"] == 6
    with pytest.raises(InvalidConfig, match="SMEM budget"):
        normalized(
            bound,
            _pair(256, 64, 6) | {FANOUT_CONFIG_KEY: "off", PLACEMENT: "post_acc_wait"},
        )
    assert normalized(bound, two_groups(tcgen05_ab_stages=6))["tcgen05_ab_stages"] == 6
    with pytest.raises(InvalidConfig, match="SMEM budget"):
        normalized(bound, two_groups(tcgen05_ab_stages=7))
    assert (
        normalized(bound, two_groups(tcgen05_ab_stages=6, tcgen05_c_stages=1))[
            "tcgen05_ab_stages"
        ]
        == 6
    )
    assert (
        normalized(bound, two_groups(tcgen05_ab_stages=7), fix_invalid=True)[
            "tcgen05_ab_stages"
        ]
        == 6
    )
    # Rings that fit at no AB depth (four groups at the one-CTA 128x256 tile:
    # 128 KiB of two-stage shared ring + ab=4 192 KiB > 232 KiB) shed stages.
    wide = base_config(
        PRE,
        SHARED,
        {GROUPS: 3},
        block_sizes=[128, 256, 64],
        tcgen05_ab_stages=4,
        tcgen05_c_stages=2,
    )
    with pytest.raises(InvalidConfig, match="SMEM budget"):
        normalized(bound, wide)
    shed = normalized(bound, wide, fix_invalid=True)
    assert shed["tcgen05_ab_stages"] >= 1
    assert smem._config_arena_fits(
        state,
        shed,
        bm=128,
        bn=256,
        bk=64,
        cluster_m=1,
        ab_stages=shed["tcgen05_ab_stages"],
        c_stages=shed["tcgen05_c_stages"],
        epi_subtile_n=None,
    )
    # The repair pass keeps the subtile and the groups through the search's
    # geometry projections.
    repaired = normalized(bound, two_groups(ON), fix_invalid=True)
    assert repaired[SUBTILE] == 32 and repaired[GROUPS] == 2 and repaired[HOIST] is True
    assert repaired["block_sizes"] == [256, 256, 64]
    assert repaired[FANOUT_CONFIG_KEY] == "shared"


def test_groups_admission_is_strict_and_repaired() -> None:
    bound = bind(gated_pair)
    assert normalized(bound, two_groups())[GROUPS] == 2
    assert normalized(bound, two_groups(tcgen05_c_stages=1))["tcgen05_c_stages"] == 1
    # Several output stores need the shared fanout.
    no_fanout = two_groups()
    no_fanout.pop(FANOUT_CONFIG_KEY)
    no_fanout.pop(PLACEMENT)
    with pytest.raises(InvalidConfig, match="shared fanout"):
        normalized(bound, no_fanout)
    assert normalized(bound, no_fanout, fix_invalid=True)[GROUPS] == 1
    # One stage per group needs two or more groups.
    with pytest.raises(InvalidConfig, match="two or more epilogue warp groups"):
        normalized(bound, pair(tcgen05_c_stages=1))
    assert (
        normalized(bound, pair(tcgen05_c_stages=1), fix_invalid=True)[
            "tcgen05_c_stages"
        ]
        == 2
    )
    # The groups wait ahead of their own loop; the diagnostic placement and
    # the staged aux rings are refused.
    with pytest.raises(InvalidConfig, match="subtile_loop"):
        normalized(bound, two_groups(tcgen05_acc_wait_placement="before_subtile_loop"))
    with pytest.raises(InvalidConfig, match="simt"):
        normalized(bound, two_groups(tcgen05_aux_load_mode="epi_tma"))
    with pytest.raises(InvalidConfig, match="must be one of"):
        normalized(bound, two_groups(**{GROUPS: 5}))
    # The role launch's N width (16 rows for two groups) must divide the tile.
    assert tcgen05_role_launch_n_width(1) == 8
    assert tcgen05_role_launch_n_width(2) == 16
    assert tcgen05_role_launch_n_width(4) == 32
    # Admitted with the one-CTA tile and with the before_store acquire.
    one_cta = base_config(PRE, SHARED, {GROUPS: 2}, tcgen05_c_stages=2)
    assert normalized(bound, one_cta)[GROUPS] == 2
    assert (
        normalized(bound, two_groups(tcgen05_c_acquire_placement="before_store"))[
            GROUPS
        ]
        == 2
    )
    # Three and four groups are admitted (measured slower, unseeded).
    for groups in (3, 4):
        config = pair({GROUPS: groups}, tcgen05_c_stages=1)
        assert normalized(bound, config)[GROUPS] == groups


def test_prefetch_admission_follows_the_register_budget() -> None:
    bound = bind(gated_pair)
    state = state_of(bound)
    # 64 B per (128, 32) fp16 subtile: four fragments fit the 256 B budget.
    assert (
        tcgen05_aux_prefetch_bytes_per_thread(
            epi_tile_m=128, epi_tile_n=32, itemsize=2, depth=3
        )
        == TCGEN05_AUX_FRAGMENT_HOIST_MAX_BYTES_PER_THREAD
    )
    assert smem.aux_prefetch_depth_limit(state, _pair(256, 64, 5, N32)) == 3
    # At the plan's (128, 64) subtile two fragments fill the budget.
    assert smem.aux_prefetch_depth_limit(state, _pair(256, 64, 5)) == 1
    assert normalized(bound, _pair(256, 64, 5, {PREFETCH: 1}))[PREFETCH] == 1
    with pytest.raises(InvalidConfig, match="deepest fitting depth 1"):
        normalized(bound, _pair(256, 64, 5, {PREFETCH: 2}))
    assert (
        normalized(bound, _pair(256, 64, 5, {PREFETCH: 2}), fix_invalid=True)[PREFETCH]
        == 1
    )
    # Two groups walk four subtiles each: the ring stops one short of the
    # group's last subtile; the whole-group hoist takes over from there.
    assert smem.aux_prefetch_depth_limit(state, two_groups()) == 3
    assert (
        smem.aux_prefetch_depth_limit(state, _pair(256, 64, 5, N32, {GROUPS: 4})) == 1
    )
    # The hoist supersedes the ring: refused together, the hoist wins in search.
    with pytest.raises(InvalidConfig, match="superseded"):
        normalized(bound, two_groups(ON, **{PREFETCH: 2}))
    both = normalized(bound, two_groups(ON, **{PREFETCH: 2}), fix_invalid=True)
    assert both[HOIST] is True and both[PREFETCH] == 0
    # The one-group hoist of the 256-wide pair is over budget (512 B); the
    # per-group hoist of two groups fits (256 B).
    with pytest.raises(InvalidConfig, match="aux_fragment_hoist=True"):
        normalized(bound, _pair(256, 64, 5, N32, ON))
    assert normalized(bound, two_groups(ON))[HOIST] is True
    # In search the over-budget hoist falls back to the deepest ring.
    repaired = normalized(bound, pair(ON, **{PREFETCH: 4}), fix_invalid=True)
    assert repaired[HOIST] is False and repaired[PREFETCH] == 3
    # Without the pre-wait placement the ring has nothing to run ahead of.
    post = _pair(256, 64, 5, N32, {PREFETCH: 2})
    post[PLACEMENT] = "post_acc_wait"
    with pytest.raises(InvalidConfig, match="pre_acc_wait"):
        normalized(bound, post)
    assert normalized(bound, post, fix_invalid=True)[PREFETCH] == 0
    # Typed.
    with pytest.raises(InvalidConfig, match="must be"):
        normalized(bound, _pair(256, 64, 5, N32, {PREFETCH: -1}))


def test_epi_warp_groups_coverage_group() -> None:
    bound = bind(gated_pair)
    group = _group(bound, GROUPS)
    assert group is not None
    assert group.mechanism == "cute.epi_warp_groups"
    assert group.domain == (1, 2, 3, 4) and group.legacy == 1
    assert [(d.mechanism, d.key, d.value) for d in group.dependencies] == [
        ("cute.epilogue_fanout", FANOUT_CONFIG_KEY, "shared")
    ]
    assert [w.value for w in group.witnesses] == [1, 2, 1, 2]
    carriers = _carriers(group)
    # The widest CTA-pair geometry at the (128, 32) subtile with the deepest
    # ring both group counts admit, and the fanout group's one-CTA carrier.
    pair, one = carriers[0], carriers[2]
    assert carriers[1] == pair and carriers[3] == one
    assert pair["block_sizes"] == [256, 256, 64]
    assert pair["tcgen05_cluster_m"] == 2
    assert pair[SUBTILE] == 32 and pair[PREFETCH] == 3
    assert pair[FANOUT_CONFIG_KEY] == "shared"
    assert pair[PLACEMENT] == "pre_acc_wait" and pair[HOIST] is False
    assert pair["tcgen05_ab_stages"] == 6 and pair["tcgen05_c_stages"] == 2
    assert one["block_sizes"] == [128, 128, 64] and one["tcgen05_cluster_m"] == 1
    # The one-CTA 128x128 tile's (128, 32) subtiles: two per group, so the
    # ring both group counts admit is one deep.
    assert one.get(SUBTILE) is None and one[PREFETCH] == 1
    for witness in group.witnesses:
        config = dict(witness.carrier.config) | {GROUPS: witness.value}
        strict = normalized(bound, config)
        assert strict[GROUPS] == witness.value
        assert {k: v for k, v in strict.items() if k != GROUPS} == {
            k: v
            for k, v in normalized(bound, dict(witness.carrier.config)).items()
            if k != GROUPS
        }
    # The best measured recipe is one hoist flip from the two-group witness.
    best = normalized(bound, dict(pair) | {GROUPS: 2, HOIST: True}, fix_invalid=True)
    assert best[HOIST] is True and best[PREFETCH] == 0 and best[GROUPS] == 2
    # The hoist group's own carriers are unchanged by the new group.
    hoist = _group(bound, HOIST)
    assert hoist is not None
    assert [
        (tuple(c["block_sizes"]), c["tcgen05_cluster_m"]) for c in _carriers(hoist)
    ] == [((256, 128, 128), 2)] * 2 + [((128, 128, 64), 1)] * 2
    assert all(c.get(GROUPS, 1) == 1 for c in _carriers(hoist))
    # A plain store has no heavy epilogue: no group, the knob off the search.
    assert _group(bind(plain_single), GROUPS) is None
    assert not surface.epilogue_group_search_enabled(state_of(bind(plain_single)))


def test_tma_store_shared_fence_runs_only_in_leader_warp_after_barrier() -> None:
    """Standard, multi-group, wide-round, last-tile-staging, and cluster
    split-K tcgen05 TMA-store epilogues place ``fence_view_async_shared()``
    directly inside the TMA-store leader branch after
    ``epilog_sync_barrier.arrive_and_wait()`` so non-issuer warps skip
    ``MEMBAR.ALL.CTA``."""

    def _assert_leader_only_fence(
        src: str, *, barrier: str, leader: str, expected: int
    ) -> None:
        lines = [line.rstrip() for line in src.splitlines()]
        fence_indices = [
            idx
            for idx, line in enumerate(lines)
            if line.strip() == "cute.arch.fence_view_async_shared()"
        ]
        assert len(fence_indices) == expected, (fence_indices, src)
        for idx in fence_indices:
            assert idx >= 2, src
            fence_indent = len(lines[idx]) - len(lines[idx].lstrip())
            leader_line = lines[idx - 1]
            barrier_line = lines[idx - 2]
            leader_indent = len(leader_line) - len(leader_line.lstrip())
            barrier_indent = len(barrier_line) - len(barrier_line.lstrip())
            assert leader_line.strip() == f"if {leader}:", (leader_line, leader, src)
            assert barrier_line.strip() == f"{barrier}.arrive_and_wait()", (
                barrier_line,
                src,
            )
            assert fence_indent > leader_indent == barrier_indent, (
                barrier_line,
                leader_line,
                lines[idx],
            )

    bound = bind(gated_pair)
    for config, leader in (
        (_pair(256, 64, 5), "tcgen05_warp_idx == cutlass.Int32(0)"),
        (two_groups(ON), "tcgen05_epi_leader"),
    ):
        role = _epilogue_role(render(bound, config))
        _assert_leader_only_fence(
            role,
            barrier="tcgen05_epilog_sync_barrier",
            leader=leader,
            expected=2,
        )
    plain_role = _epilogue_role(
        render(
            bind(plain_single),
            base_config(block_sizes=[256, 256, 64], tcgen05_cluster_m=2),
        )
    )
    _assert_leader_only_fence(
        plain_role,
        barrier="tcgen05_epilog_sync_barrier",
        leader="tcgen05_warp_idx == cutlass.Int32(0)",
        expected=1,
    )

    round_names = Tcgen05EpilogueRoundNames(
        epi_active="epi_active",
        tile_counter="tile_cnt",
        c_pipeline="c_pipe",
        epilog_sync_barrier="epi_bar",
        epi_leader_predicate="warp_idx == cutlass.Int32(0)",
        acc_pipeline="acc_pipe",
        acc_consumer_state="acc_state",
        ttr_tacc="tTR_tAcc",
        ttr_tacc_mn="tTR_tAcc_mn",
        ttr_racc="tTR_rAcc",
        trs_racc="tRS_rAcc",
        ttr_rd="tTR_rD",
        trs_rd="tRS_rD",
        trs_sd="tRS_sD",
        bsg_sd="bSG_sD",
        bsg_gd="bSG_gD",
        c_buffer="c_buf",
        acc_vec="acc_vec",
        tiled_copy_t2r="t2r",
        tiled_copy_r2s="r2s",
        tma_store_atom="tma_d",
        tma_desc_arg="",
        target_dtype="cutlass.BFloat16",
    )
    rounds_src = render_round_subtile_loop(
        round_names,
        subtile_count=4,
        c_stage_count=2,
        round_subtiles=2,
        acc_rhs="tRS_rAcc.load().to(cutlass.BFloat16)",
        acc_wait=True,
        acc_release=True,
    )
    _assert_leader_only_fence(
        rounds_src,
        barrier="epi_bar",
        leader=round_names.epi_leader_predicate,
        expected=2,
    )

    last_tile_src = render_last_tile_staging(
        Tcgen05LastTileStagingNames(
            rounds=round_names,
            last_tile_next_work="next_work",
            staging_smem="sA_ptr",
            smem_layout="last_layout",
            smem="last_sD",
            trs_sd="last_tRS_sD",
            bsg_sd="last_bSG_sD",
            epi_tidx="epi_tidx",
            tcgc_epi="tCgC_epi",
            d_store_layout="d_layout",
            epi_tile="epi_tile",
            subtile_count="4",
        ),
        acc_rhs="tRS_rAcc.load().to(cutlass.BFloat16)",
        default_loop="pass\n",
    )
    _assert_leader_only_fence(
        last_tile_src,
        barrier="epi_bar",
        leader=round_names.epi_leader_predicate,
        expected=1,
    )

    split_k_src = render_split_k_cluster_exchange(
        Tcgen05SplitKClusterNames(
            rounds=round_names,
            epi_tidx="epi_tidx",
            split_idx="split_idx",
            recv="skc_recv",
            recv_bar="skc_bar",
            runtime="_helion_skc",
        ),
        acc_rhs="tRS_rAcc.load().to(cutlass.BFloat16)",
        acc_prelude="",
        subtile_count=4,
        device_subtile_count="4",
        c_stage_count=2,
        epi_threads=128,
    )
    _assert_leader_only_fence(
        split_k_src,
        barrier="epi_bar",
        leader=round_names.epi_leader_predicate,
        expected=2,
    )


# GPU numerics of the epilogue warp groups, the configured epilogue subtile
# and the auxiliary prefetch ring (``tcgen05_epi_warp_groups``,
# ``tcgen05_epi_subtile_n``, ``tcgen05_aux_prefetch_subtiles``).
#
# Every variant renders the same per-element chain in the same K order: the
# outputs are bitwise equal to the one-group, per-subtile-read render of the
# same tile, on the CTA pair and on the one-CTA tile, including a shape with
# several tiles per CTA (the groups' ring index walks the persistent tile
# counter) and a ragged three-group split at one and two C stages per group.


BASE = {
    "pid_type": "persistent_interleaved",
    "tcgen05_cta_group": "auto",
    "tcgen05_cluster_n": 1,
    "tcgen05_acc_stages": 2,
    "tcgen05_num_epi_warps": 4,
    "tcgen05_l2_swizzle_size": 1,
    "tcgen05_strategy": "role_local_monolithic",
    "tcgen05_layout_strategy": "default",
    "tcgen05_persistence_model": "static_persistent",
    FANOUT_CONFIG_KEY: "shared",
    PLACEMENT: "pre_acc_wait",
}


def gated_pair_device(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    """``se_block_fwd``: ``s = sigmoid(x @ w)`` and ``out = 2 * x * s``, the
    ``x`` tile read after the sigmoid (``gated_pair`` reads it ahead of it)."""
    m, n = x.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    s = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(n):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        sigmoid_result = torch.sigmoid(acc.to(x.dtype))
        s[tile_m, tile_n] = sigmoid_result
        x_tile = x[tile_m, tile_n].to(torch.float32)
        out[tile_m, tile_n] = (2.0 * x_tile * sigmoid_result).to(x.dtype)
    return out, s


def _inputs(m: int, n: int, seed: int = 20261025) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn((m, n), generator=generator, dtype=torch.float16) * 0.1
    w = torch.randn((n, n), generator=generator, dtype=torch.float16) * 0.1
    return x.to(DEVICE), w.to(DEVICE)


def _compile(bound: Any, **values: object) -> tuple[helion.Config, Any]:
    config = helion.Config(**values)
    bound.config_spec.normalize(config)
    return config, bound.compile_config(config, allow_print=False)


def _reference(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor]:
    s = torch.sigmoid((x.float() @ w.float()).to(torch.float16))
    return (2.0 * x.float() * s.float()).to(torch.float16), s


# (m, n), tile, ab stages, cluster_m, and the variants (groups, subtile,
# prefetch, hoist, c_stages) rendered beside the one-group per-subtile base.
PAIR_VARIANTS = (
    (2, 32, 0, True, 2),  # the measured recipe: per-group hoist
    (2, 32, 0, True, 1),  # one C stage per group
    (2, 32, 3, False, 2),  # two groups over the prefetch ring
    (1, 32, 3, False, 2),  # one group, prefetch ring
    (1, 32, 0, False, 2),  # the subtile alone
    (1, 64, 1, False, 2),  # the plan's subtile, a one-deep ring
    (2, 64, 0, True, 1),  # two groups at the (128, 64) subtile
    (3, 32, 2, False, 1),  # ragged: eight subtiles over three groups
    (4, 32, 1, False, 1),  # four groups, two subtiles each
)
# The one-CTA 128x128 tile's plan subtile is (128, 64): two subtiles, one per
# group; two groups keep one C stage each (two-stage rings of two outputs and
# four AB stages fill the arena otherwise).
ONE_CTA_VARIANTS = (
    (2, None, 0, True, 1),
    (2, None, 1, False, 1),
    (1, None, 1, False, 2),
    (2, 32, 0, True, 2),
)
# One C stage per group: the pair's four-stage AB ring leaves 32 KiB for the
# two outputs' rings (a third group's stage overflows the arena).
WINNER_VARIANTS = (
    (2, None, 0, True, 1),
    (1, None, 2, False, 2),
    (2, None, 1, False, 1),
)
# The ragged split with two C stages per group (three groups' rings at four
# AB stages): each group's ring index strides by its own subtile count per
# tile, so the stage a bulk store still reads is never the next r2s target.
RAGGED_VARIANTS = (
    (3, 32, 2, False, 2),
    (3, 32, 0, True, 2),
)
CASES = (
    # The CTA pair at one tile per CTA (the hillclimb cell) ...
    ((4096, 1024), [256, 256, 64], 5, 2, PAIR_VARIANTS),
    # ... and at several tiles per CTA (the ring index walks the tile counter).
    ((4096, 2048), [256, 256, 64], 5, 2, PAIR_VARIANTS[:4] + PAIR_VARIANTS[7:8]),
    ((4096, 2048), [256, 256, 64], 4, 2, RAGGED_VARIANTS),
    # The one-CTA 128x128 tile (its plan subtile is (128, 64)).
    ((1024, 1024), [128, 128, 64], 4, 1, ONE_CTA_VARIANTS),
    # The campaign winner's 256x128 pair tile at the plan's (128, 32) subtile
    # (four subtiles, two tiles per CTA): groups and the ring on the plan's
    # own subtile.
    ((4096, 1024), [256, 128, 128], 4, 2, WINNER_VARIANTS),
)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.cuda
@pytest.mark.parametrize(
    "shape,block_sizes,ab_stages,cluster_m,variants",
    CASES,
    ids=(
        "pair_one_tile",
        "pair_two_tiles",
        "pair_two_tiles_ragged",
        "one_cta",
        "winner_pair",
    ),
)
def test_grouped_epilogues_match_torch_and_the_one_group_render_bitwise(
    shape: tuple[int, int],
    block_sizes: list[int],
    ab_stages: int,
    cluster_m: int,
    variants: tuple[tuple[int, int | None, int, bool, int], ...],
) -> None:
    x, w = _inputs(*shape)
    ref_out, ref_s = _reference(x, w)
    kernel = helion.kernel(
        gated_pair_device, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel._bind_isolated((x, w))
    common: dict[str, object] = {
        **BASE,
        "block_sizes": block_sizes,
        "tcgen05_cluster_m": cluster_m,
        "tcgen05_ab_stages": ab_stages,
        "tcgen05_c_stages": 2,
        HOIST: False,
    }
    _config, base = _compile(bound, **common)
    base_out, base_s = base(x, w)
    torch.cuda.synchronize()
    torch.testing.assert_close(base_out, ref_out, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(base_s, ref_s, rtol=1e-2, atol=1e-2)
    for groups, subtile, prefetch, hoist, c_stages in variants:
        values = {
            **common,
            GROUPS: groups,
            SUBTILE: subtile,
            PREFETCH: prefetch,
            HOIST: hoist,
            "tcgen05_c_stages": c_stages,
        }
        config, fn = _compile(bound, **values)
        for key in (GROUPS, SUBTILE, PREFETCH, HOIST, "tcgen05_c_stages"):
            assert config.config[key] == values[key], (key, config.config[key])
        out, s = fn(x, w)
        torch.cuda.synchronize()
        assert torch.equal(out, base_out), (groups, subtile, prefetch, hoist)
        assert torch.equal(s, base_s), (groups, subtile, prefetch, hoist)
        # Launch again: the persistent tile counter and the ring stay in step.
        out2, s2 = fn(x, w)
        torch.cuda.synchronize()
        assert torch.equal(out2, base_out) and torch.equal(s2, base_s)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _raw_pre_gelu_device(
    x: Tensor, wt: Tensor, b: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    m, k = x.size()
    _, n = wt.size()
    raw = torch.empty([m, n], dtype=x.dtype, device=x.device)
    pre = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = acc.to(x.dtype)
        g = (y.to(torch.float32) + b[tile_n].to(torch.float32)).to(x.dtype)
        raw[tile_m, tile_n] = y
        pre[tile_m, tile_n] = g
        out[tile_m, tile_n] = torch.nn.functional.gelu(g.to(torch.float32)).to(x.dtype)
    return raw, pre, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bf16_bool_device(x: Tensor, wt: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    mask = torch.empty([m, n], dtype=torch.bool, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        r = torch.relu((acc + b[tile_n].to(torch.float32)).to(x.dtype))
        out[tile_m, tile_n] = r
        mask[tile_m, tile_n] = r.to(torch.bool)
    return out, mask


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bool_bf16_device(x: Tensor, wt: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    m, k = x.size()
    _, n = wt.size()
    mask = torch.empty([m, n], dtype=torch.bool, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        r = torch.relu((acc + b[tile_n].to(torch.float32)).to(x.dtype))
        mask[tile_m, tile_n] = r.to(torch.bool)
        out[tile_m, tile_n] = r
    return mask, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bool_only_device(x: Tensor, wt: Tensor) -> Tensor:
    m, k = x.size()
    _, n = wt.size()
    mask = torch.empty([m, n], dtype=torch.bool, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        mask[tile_m, tile_n] = torch.relu(acc).to(torch.bool)
    return mask


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_multi_output_shared_c_ring_and_bool_stores_match_torch_cuda() -> None:
    torch.manual_seed(0)
    x = torch.randn((512, 256), device=DEVICE, dtype=torch.bfloat16)
    wt = (torch.randn((512, 256), device=DEVICE, dtype=torch.bfloat16) / 16.0).t()
    b = torch.randn((512,), device=DEVICE, dtype=torch.bfloat16)
    ref_raw = (x.float() @ wt.float()).to(torch.bfloat16)
    ref_pre = (ref_raw.float() + b.float()).to(torch.bfloat16)
    ref_gelu = torch.nn.functional.gelu(ref_pre.float()).to(torch.bfloat16)
    ref_relu = torch.relu((x.float() @ wt.float() + b.float()).to(torch.bfloat16))
    ref_mask = ref_relu.to(torch.bool)

    pair_shared: dict[str, object] = {
        "block_sizes": [256, 256, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_layout_strategy": "default",
        "tcgen05_flat_role_coordinates": False,
        "tcgen05_layout_overrides_d_store_box_n": None,
        "tcgen05_layout_overrides_epi_tile_m": None,
        "tcgen05_layout_overrides_epi_tile_n": None,
        "tcgen05_layout_overrides_smem_swizzle_a": None,
        "tcgen05_layout_overrides_smem_swizzle_b": None,
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 2,
        "tcgen05_persistent_grid_cap": "resident_clusters",
        "tcgen05_ab_stages": 6,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_epi_subtile_n": 32,
        "tcgen05_epi_warp_groups": 2,
        "tcgen05_aux_load_placement": "post_acc_wait",
        FANOUT_CONFIG_KEY: "shared",
    }

    # 3-output (raw, pre, gelu) on one shared C ring (ab=6, c=2, ewg=2, 2x2).
    bk3 = _raw_pre_gelu_device._bind_isolated((x, wt, b))
    cfg3 = dict(bk3.config_spec.default_config().config) | pair_shared
    bk3.config_spec.normalize(cfg3, _fix_invalid=False)
    fn3 = bk3.compile_config(helion.Config(**cfg3), allow_print=False)
    for _ in range(2):
        raw, pre, out = fn3(x, wt, b)
        torch.cuda.synchronize()
        torch.testing.assert_close(raw, ref_raw, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(pre, ref_pre, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(out, ref_gelu, rtol=1e-2, atol=2e-2)

    # Mixed (bf16, bool) and reversed (bool, bf16) sharing one C ring.
    for kernel, bool_first in ((_bf16_bool_device, False), (_bool_bf16_device, True)):
        bk_b = kernel._bind_isolated((x, wt, b))
        cfg_b = dict(bk_b.config_spec.default_config().config) | pair_shared
        bk_b.config_spec.normalize(cfg_b, _fix_invalid=False)
        fn_b = bk_b.compile_config(helion.Config(**cfg_b), allow_print=False)
        a0, a1 = fn_b(x, wt, b)
        torch.cuda.synchronize()
        mask_out, relu_out = (a0, a1) if bool_first else (a1, a0)
        torch.testing.assert_close(relu_out, ref_relu, rtol=1e-2, atol=2e-2)
        assert torch.equal(mask_out, relu_out.to(torch.bool))
        assert torch.equal(mask_out, ref_mask)

    # Standalone bool TMA store (full tile) and SIMT edge store (100x100).
    bk_tma = _bool_only_device._bind_isolated((x, wt))
    cfg_tma = dict(bk_tma.config_spec.default_config().config) | {
        "block_sizes": [128, 128, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_layout_strategy": "default",
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 4,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
    }
    bk_tma.config_spec.normalize(cfg_tma, _fix_invalid=False)
    m_tma = bk_tma.compile_config(helion.Config(**cfg_tma), allow_print=False)(x, wt)
    torch.cuda.synchronize()
    assert torch.equal(m_tma, torch.relu(x @ wt).to(torch.bool))

    xe = torch.randn((100, 64), device=DEVICE, dtype=torch.bfloat16)
    we = (torch.randn((100, 64), device=DEVICE, dtype=torch.bfloat16) / 8.0).t()
    bk_edge = _bool_only_device._bind_isolated((xe, we))
    m_edge = bk_edge.compile_config(
        bk_edge.config_spec.default_config(), allow_print=False
    )(xe, we)
    torch.cuda.synchronize()
    assert torch.equal(m_edge, torch.relu(xe @ we).to(torch.bool))

    # persistent_blocked shared fanout on 3-output (raw, pre, gelu).
    cfg_pb = dict(bk3.config_spec.default_config().config) | {
        **cfg_tma,
        "pid_type": "persistent_blocked",
        FANOUT_CONFIG_KEY: "shared",
    }
    bk3.config_spec.normalize(cfg_pb, _fix_invalid=False)
    raw_pb, pre_pb, out_pb = bk3.compile_config(
        helion.Config(**cfg_pb), allow_print=False
    )(x, wt, b)
    torch.cuda.synchronize()
    torch.testing.assert_close(raw_pb, ref_raw, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(pre_pb, ref_pre, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(out_pb, ref_gelu, rtol=1e-2, atol=2e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bf16_fp32_device(x: Tensor, wt: Tensor) -> tuple[Tensor, Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out_bf16 = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    out_fp32 = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        out_bf16[tile_m, tile_n] = acc.to(torch.bfloat16)
        out_fp32[tile_m, tile_n] = acc
    return out_bf16, out_fp32


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fp16_bf16_device(x: Tensor, wt: Tensor) -> tuple[Tensor, Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out_fp16 = torch.empty([m, n], dtype=torch.float16, device=x.device)
    out_bf16 = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        out_fp16[tile_m, tile_n] = acc.to(torch.float16)
        out_bf16[tile_m, tile_n] = acc.to(torch.bfloat16)
    return out_fp16, out_bf16


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fp16_bool_underflow_device(x: Tensor, wt: Tensor) -> tuple[Tensor, Tensor]:
    m, k = x.size()
    _, n = wt.size()
    out_fp16 = torch.empty([m, n], dtype=torch.float16, device=x.device)
    out_bool = torch.empty([m, n], dtype=torch.bool, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        y = acc * (2.0**-40)
        out_fp16[tile_m, tile_n] = y.to(torch.float16)
        out_bool[tile_m, tile_n] = y.to(torch.bool)
    return out_fp16, out_bool


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_bools_device(x: Tensor, wt: Tensor) -> tuple[Tensor, Tensor]:
    m, k = x.size()
    _, n = wt.size()
    m0 = torch.empty([m, n], dtype=torch.bool, device=x.device)
    m1 = torch.empty([m, n], dtype=torch.bool, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        r = torch.relu(acc).to(torch.bool)
        m0[tile_m, tile_n] = r
        m1[tile_m, tile_n] = r
    return m0, m1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bf16_bf16_fp32_device(x: Tensor, wt: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    m, k = x.size()
    _, n = wt.size()
    a = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    b = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    c = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        a[tile_m, tile_n] = acc.to(torch.bfloat16)
        b[tile_m, tile_n] = acc.to(torch.bfloat16)
        c[tile_m, tile_n] = acc
    return a, b, c


@pytest.mark.cuda
@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_mixed_dtype_and_identical_bool_shared_fanout_cuda() -> None:
    one_cta_shared: dict[str, object] = {
        "block_sizes": [128, 128, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_layout_strategy": "default",
        "tcgen05_flat_role_coordinates": False,
        "tcgen05_layout_overrides_d_store_box_n": None,
        "tcgen05_layout_overrides_epi_tile_m": None,
        "tcgen05_layout_overrides_epi_tile_n": None,
        "tcgen05_layout_overrides_smem_swizzle_a": None,
        "tcgen05_layout_overrides_smem_swizzle_b": None,
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 4,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        FANOUT_CONFIG_KEY: "shared",
    }
    # (bf16, fp32) and 3-output (bf16, bf16, fp32): fp32 output must keep the
    # unrounded sum 64.0078125 (which bf16 rounds to 64.0), even when a copy
    # store precedes it.
    x_bf = torch.full((256, 64), 1.0, device=DEVICE, dtype=torch.bfloat16)
    wt_bf = torch.full((256, 64), 1.0, device=DEVICE, dtype=torch.bfloat16).t()
    x_bf[:, 0] = torch.tensor(1.0 + 1.0 / 128.0, dtype=torch.bfloat16)
    bk_bf32 = _bf16_fp32_device._bind_isolated((x_bf, wt_bf))
    cfg = dict(bk_bf32.config_spec.default_config().config) | one_cta_shared
    bk_bf32.config_spec.normalize(cfg, _fix_invalid=False)
    o_bf16, o_fp32 = bk_bf32.compile_config(helion.Config(**cfg), allow_print=False)(
        x_bf, wt_bf
    )
    torch.cuda.synchronize()
    ref_fp32 = x_bf.float() @ wt_bf.float()
    assert torch.equal(o_bf16, ref_fp32.to(torch.bfloat16))
    assert torch.equal(o_fp32, ref_fp32)
    assert not torch.equal(o_fp32, o_bf16.float())

    bk_bbf32 = _bf16_bf16_fp32_device._bind_isolated((x_bf, wt_bf))
    cfg = dict(bk_bbf32.config_spec.default_config().config) | one_cta_shared
    bk_bbf32.config_spec.normalize(cfg, _fix_invalid=False)
    o_a, o_b, o_c = bk_bbf32.compile_config(helion.Config(**cfg), allow_print=False)(
        x_bf, wt_bf
    )
    torch.cuda.synchronize()
    assert torch.equal(o_a, ref_fp32.to(torch.bfloat16))
    assert torch.equal(o_b, ref_fp32.to(torch.bfloat16))
    assert torch.equal(o_c, ref_fp32)
    assert not torch.equal(o_c, o_a.float())

    # (fp16, bf16): values > 65504 overflow fp16 to inf while bf16 stays finite.
    x_f16 = torch.full((256, 64), 32.0, device=DEVICE, dtype=torch.float16)
    wt_f16 = torch.full((256, 64), 40.0, device=DEVICE, dtype=torch.float16).t()
    bk_16bf = _fp16_bf16_device._bind_isolated((x_f16, wt_f16))
    cfg = dict(bk_16bf.config_spec.default_config().config) | one_cta_shared
    bk_16bf.config_spec.normalize(cfg, _fix_invalid=False)
    o_f16, o_bf = bk_16bf.compile_config(helion.Config(**cfg), allow_print=False)(
        x_f16, wt_f16
    )
    torch.cuda.synchronize()
    assert torch.isinf(o_f16).all()
    assert torch.equal(o_bf, (x_f16.float() @ wt_f16.float()).to(torch.bfloat16))

    # (fp16, bool) underflow: 64 * 2^-40 = 2^-34 underflows fp16 to 0, bool is True.
    x_ones = torch.ones((256, 64), device=DEVICE, dtype=torch.float16)
    wt_ones = torch.ones((256, 64), device=DEVICE, dtype=torch.float16).t()
    bk_16b = _fp16_bool_underflow_device._bind_isolated((x_ones, wt_ones))
    cfg = dict(bk_16b.config_spec.default_config().config) | one_cta_shared
    bk_16b.config_spec.normalize(cfg, _fix_invalid=False)
    o_f16u, o_bu = bk_16b.compile_config(helion.Config(**cfg), allow_print=False)(
        x_ones, wt_ones
    )
    torch.cuda.synchronize()
    assert (o_f16u == 0).all()
    assert o_bu.all()

    # Two identical bool outputs compile and match eager bit-for-bit.
    torch.manual_seed(1)
    xr = torch.randn((256, 64), device=DEVICE, dtype=torch.bfloat16)
    wr = torch.randn((256, 64), device=DEVICE, dtype=torch.bfloat16).t()
    bk_bb = _two_bools_device._bind_isolated((xr, wr))
    cfg = dict(bk_bb.config_spec.default_config().config) | one_cta_shared
    bk_bb.config_spec.normalize(cfg, _fix_invalid=False)
    m0, m1 = bk_bb.compile_config(helion.Config(**cfg), allow_print=False)(xr, wr)
    torch.cuda.synchronize()
    ref_bb = torch.relu(xr.float() @ wr.float()).to(torch.bool)
    assert torch.equal(m0, ref_bb) and torch.equal(m1, ref_bb)


@helion.kernel(backend="cute", static_shapes=True)
def _two_output_clc_gelu(
    x: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    _, n = wt.size()
    pre = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], wt[tile_k, tile_n])
        g = acc.to(x.dtype)
        pre[tile_m, tile_n] = g
        out[tile_m, tile_n] = torch.nn.functional.gelu(g.to(torch.float32)).to(x.dtype)
    return pre, out


@pytest.mark.cuda
def test_pair_fanout_clc_shared_ring_matches_torch_cuda() -> None:
    """Numeric SM100 check of the cute.epilogue_fanout_pair_clc 2x2 CLC witness."""
    if not torch.cuda.is_available() or not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("requires SM100 tcgen05")
    x = torch.randn((2048, 256), dtype=torch.bfloat16, device=DEVICE)
    wt = torch.randn((2048, 256), dtype=torch.bfloat16, device=DEVICE).t()
    bound = _two_output_clc_gelu._bind_isolated((x, wt))
    pair_groups = [
        g
        for g in bound.config_spec.compiler_coverage_groups
        if g.mechanism == "cute.epilogue_fanout_pair_clc"
    ]
    assert len(pair_groups) == 1
    witness = pair_groups[0].witnesses[0]
    cfg = helion.Config.from_dict(
        dict(witness.carrier.config) | {pair_groups[0].key: witness.value}
    )
    assert cfg.config.get("tcgen05_epilogue_fanout") == "shared"
    assert cfg.config.get("tcgen05_persistence_model") == "clc_persistent"
    pre, out = bound.compile_config(cfg, allow_print=False)(x, wt)
    torch.cuda.synchronize()
    ref_pre = (x.float() @ wt.float()).to(torch.bfloat16)
    ref_out = torch.nn.functional.gelu(ref_pre.float()).to(torch.bfloat16)
    torch.testing.assert_close(pre, ref_pre, atol=1e-1, rtol=1e-2)
    torch.testing.assert_close(out, ref_out, atol=1e-1, rtol=1e-2)
