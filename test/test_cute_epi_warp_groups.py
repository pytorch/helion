"""Epilogue warp groups, the configured epilogue subtile, the auxiliary
prefetch ring and the subtile loop form of the tcgen05 role-local TMA-store
epilogue (CPU, fake sm100).

``tcgen05_epi_warp_groups`` splits the subtile walk over G groups of four
epilogue warps (own named barrier, C stages and bulk-store groups each),
``tcgen05_epi_subtile_n`` pins the C subtile through the explicit-tile path
``tcgen05_aux_prefetch_subtiles`` reads the exact-shape auxiliary
fragment ``d`` subtiles ahead through a register ring and
``tcgen05_epi_subtile_loop`` compiles the per-subtile loop as one runtime
body instead of a copy per subtile. Every variant renders
the same per-element chain in the same K order (bitwise-equal outputs on the
GPU, checked at the end of the module); these tests pin the generated
structure, the admission rules, the SMEM pricing and the coverage group.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
import torch
from torch import Tensor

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
from helion._compiler.cute.tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY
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
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import epilogue_role as _epilogue_role
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_tmem_a_kernels import tmem_kvec_scale_mm
from helion.exc import InvalidConfig
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

GROUPS = TCGEN05_EPI_WARP_GROUPS_CONFIG_KEY
SUBTILE = TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
PREFETCH = TCGEN05_AUX_PREFETCH_SUBTILES_CONFIG_KEY
LOOP = TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY
ROLLED = {LOOP: "rolled"}
UNROLLED = {LOOP: "unrolled"}
UNROLLED_LOOP_HEADER = (
    "for _tcgen05_subtile in cutlass.range(tcgen05_subtile_count, unroll_full=True):"
)
ROLLED_LOOP_HEADER = (
    "for _tcgen05_subtile in cutlass.range(tcgen05_subtile_count, unroll=1):"
)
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
        explicit = render(
            bound,
            config | {GROUPS: 1, SUBTILE: None, PREFETCH: 0, LOOP: "auto"},
        )
        assert explicit == plain
        # The TMA role may emit ``cutlass.range_constexpr`` for its bulk L2
        # prefetch loop; check that the epilogue role itself stays un-unrolled.
        assert "range_constexpr" not in _epilogue_role(plain)
        assert "tcgen05_epi_group" not in plain
        assert "tcgen05_aux_ring" not in plain
        assert "_helion_cute_min_blocks_per_mp" not in plain


def test_rolled_subtile_loop_renders_one_runtime_body() -> None:
    """``tcgen05_epi_subtile_loop='rolled'`` changes the subtile loop's
    unroll request and nothing else: one output or the shared fanout's two,
    the one-CTA tile or the CTA pair, register reads or the staged ring.
    These chains are light (a residual add, a sigmoid, none): left to itself
    (``auto``, a config without the key) the store lowering unrolls them."""
    cases = (
        (gated_pair, _pair(256, 64, 5)),
        (gated_pair, base_config(PRE, SHARED)),
        (residual_single, base_config(tcgen05_c_stages=2)),
        (
            residual_single,
            base_config(tcgen05_c_stages=2, tcgen05_aux_load_mode="epi_tma"),
        ),
        (plain_single, base_config(tcgen05_c_stages=2)),
    )
    for fn, config in cases:
        bound = bind(fn)
        unrolled = render(bound, config | UNROLLED)
        rolled = render(bound, config | ROLLED)
        assert render(bound, config) == unrolled
        assert unrolled.count(UNROLLED_LOOP_HEADER) == 1
        assert ROLLED_LOOP_HEADER not in unrolled
        assert rolled.count(ROLLED_LOOP_HEADER) == 1
        assert rolled.replace(ROLLED_LOOP_HEADER, UNROLLED_LOOP_HEADER) == unrolled


def test_rolled_subtile_loop_admission_is_strict_and_repaired() -> None:
    bound = bind(gated_pair)
    assert normalized(bound, pair(ROLLED))[LOOP] == "rolled"
    # The groups and the prefetch ring walk their subtiles at trace time.
    with pytest.raises(InvalidConfig, match="one epilogue warp group"):
        normalized(bound, two_groups(ROLLED))
    repaired = normalized(bound, two_groups(ROLLED), fix_invalid=True)
    assert repaired[LOOP] == "unrolled" and repaired[GROUPS] == 2
    ring = pair(ROLLED, {PREFETCH: 2})
    with pytest.raises(InvalidConfig, match="no auxiliary prefetch ring"):
        normalized(bound, ring)
    repaired = normalized(bound, ring, fix_invalid=True)
    assert repaired[LOOP] == "unrolled" and repaired[PREFETCH] == 2
    # A store round spans several subtiles; a direct store has no such loop.
    assert "per-subtile store" in str(
        repair.epi_subtile_loop_refusal(ROLLED | {"tcgen05_epi_round_subtiles": 2})
    )
    assert "TMA store" in str(
        repair.epi_subtile_loop_refusal(ROLLED | {"tcgen05_c_store_mode": "direct"})
    )
    assert "normal epilogue layout" in str(
        repair.epi_subtile_loop_refusal(
            ROLLED | {"tcgen05_epilogue_layout": "split_first_t2r"}
        )
    )
    assert repair.epi_subtile_loop_refusal({LOOP: "unrolled", GROUPS: 2}) is None
    with pytest.raises(InvalidConfig, match="must be one of"):
        normalized(bound, pair({LOOP: "partial"}))


def test_rolled_subtile_loop_is_refused_beside_a_tmem_a_operand_ring() -> None:
    """A TMEM-A operand ring (``tcgen05_a_source='tmem'``) that overlaps the
    accumulator's columns walks the subtiles in an order it picks at run
    time, a loop the store lowering writes unrolled: the rolled loop is
    refused with the ring, a sample is repaired to the unrolled form, and
    that form is the kernel a config without the knob renders."""
    tmem = {"tcgen05_a_source": "tmem"}
    assert "ring in shared memory" in str(
        repair.epi_subtile_loop_refusal(ROLLED | tmem)
    )
    assert repair.epi_subtile_loop_refusal(UNROLLED | tmem) is None
    assert (
        repair.epi_subtile_loop_refusal(ROLLED | {"tcgen05_a_source": "smem"}) is None
    )
    bf16 = torch.bfloat16
    args = (
        torch.empty(512, 512, dtype=bf16),
        torch.empty(512, dtype=bf16),
        torch.empty(512, 512, dtype=bf16).T,
    )
    with gb300_target():
        bound = cpu_bind(tmem_kvec_scale_mm, args)
        seed = next(
            dict(seed.config)
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("tcgen05_a_source") == "tmem"
        )
        with pytest.raises(InvalidConfig, match="ring in shared memory"):
            bound.config_spec.normalize(seed | ROLLED)
        repaired = seed | ROLLED
        bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired[LOOP] == "unrolled" and repaired["tcgen05_a_source"] == "tmem"
        code = render(bound, seed | UNROLLED)
        assert code == render(bound, seed)
        assert "for _tcgen05_ord in cutlass.range(" in code


def gelu_single(x: Tensor, w: Tensor) -> Tensor:
    """One output behind a transcendental step (the exact erf)."""
    m, n = x.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(n):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = torch.nn.functional.gelu(acc).to(x.dtype)
    return out


def test_named_subtile_loop_forms_override_the_chains_own_choice() -> None:
    """A heavy chain (the exact erf) over the 128x128 tile's four subtiles
    is rolled by the store lowering's own rule, which ``auto`` (the default,
    a config without the key) keeps: ``unrolled`` takes the copy per subtile
    back, and ``rolled`` renders what the rule does."""
    bound = bind(gelu_single)
    config = base_config(tcgen05_c_stages=2)
    auto = render(bound, config)
    assert render(bound, config | {LOOP: "auto"}) == auto
    assert auto.count(ROLLED_LOOP_HEADER) == 1
    assert UNROLLED_LOOP_HEADER not in auto
    assert render(bound, config | ROLLED) == auto
    unrolled = render(bound, config | UNROLLED)
    assert unrolled.count(UNROLLED_LOOP_HEADER) == 1
    assert unrolled.replace(UNROLLED_LOOP_HEADER, ROLLED_LOOP_HEADER) == auto
    assert normalized(bound, config | {LOOP: "auto"})[LOOP] == "auto"


def sigmoid_single(x: Tensor, w: Tensor) -> Tensor:
    """One output behind one transcendental op (a sigmoid): a chain whose
    subtile loop the store lowering leaves unrolled."""
    m, n = x.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(n):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = torch.sigmoid(acc).to(x.dtype)
    return out


def test_rolled_subtile_loop_is_searched_and_seeded_on_a_math_bound_epilogue() -> None:
    """A transcendental chain puts the loop form on the search surface. The
    seeds of a chain that the store lowering leaves unrolled (one sigmoid)
    ask for the rolled loop where their schedule has one over more than two
    subtiles of a tile of 128 rows or more per CTA; those of a chain it
    rolls by itself (the erf) leave the loop to it; a plain or residual
    store keeps its surface and its seeds."""
    bound = bind(sigmoid_single)
    state = state_of(bound)
    assert not state.rowvec_aux_facts.chain_rolls_subtile_loop
    assert surface.epilogue_subtile_loop_search_enabled(state)
    # (the search draws the named forms; the default is still the store
    # lowering's own choice)
    fragment = surface.optional_fragments(state, for_search=True)[LOOP]
    assert fragment.default() == "auto"
    assert fragment.search_values() == ["unrolled", "rolled"]
    family = seeds.autotune_seed_configs(state)
    rolled = [seed.config for seed in family if seed.config.get(LOOP) == "rolled"]
    assert rolled
    for seed in family:
        requested = dict(seed.config) | ROLLED
        rows = repair.epi_subtile_loop_rows(state, dict(seed.config))
        assert rows is not None
        assert (seed.config.get(LOOP) == "rolled") == (
            repair.epi_subtile_loop_refusal(requested) is None
            and rows >= 128
            and repair.epi_subtile_loop_trips(state, dict(seed.config)) not in (1, 2)
        )
    # (the search repair keeps what the seeds ask for)
    assert normalized(bound, rolled[0], fix_invalid=True)[LOOP] == "rolled"
    # The erf: searched, and no seed names a form (``auto`` rolls the loop
    # over more than two subtiles and keeps a two-subtile one unrolled).
    heavy = state_of(bind(gelu_single))
    assert heavy.rowvec_aux_facts.chain_rolls_subtile_loop
    assert surface.epilogue_subtile_loop_search_enabled(heavy)
    assert LOOP in surface.optional_fragments(heavy, for_search=True)
    assert all(LOOP not in seed.config for seed in seeds.autotune_seed_configs(heavy))
    for fn in (plain_single, residual_single):
        other = state_of(bind(fn))
        assert not surface.epilogue_subtile_loop_search_enabled(other)
        assert LOOP not in surface.optional_fragments(other, for_search=True)
        assert LOOP in surface.optional_fragments(other)
        assert all(
            LOOP not in seed.config for seed in seeds.autotune_seed_configs(other)
        )
    # A transcendental chain outside the paired pipeline's facts (two
    # outputs: the store chains' facts name the sigmoid) is searched, and
    # its seeds are left as they are.
    fanout = state_of(bind(gated_pair))
    assert fanout.pipeline_smem_facts is None
    assert fanout.rowvec_aux_facts.transcendental_ops == 1
    assert surface.epilogue_subtile_loop_search_enabled(fanout)
    assert LOOP in surface.optional_fragments(fanout, for_search=True)
    assert all(LOOP not in seed.config for seed in seeds.autotune_seed_configs(fanout))


def test_a_seed_of_one_or_two_subtiles_keeps_the_unrolled_loop() -> None:
    """A seed of a math-bound kernel asks for the rolled loop only where one
    CTA walks more than two subtiles, the bound the store lowering has for
    the loop it rolls by itself. One runtime body for two subtiles read
    slower than the two copies (GB300, fp16 1024x1024x4096,
    ``sigmoid(acc + bias[n])`` on the 128x128 pair: 10.90 us against 10.56;
    bf16 1024^3 SiLU: 5.89 against 5.69; the 256x64 pair: 11.05 against
    10.82) and for one subtile the same. The 128-row pairs are what the
    small-grid default promotes, so that default renders the unrolled
    loop."""
    bound = bind(sigmoid_single, rows=1024)
    state = state_of(bound)
    admitted: dict[int | None, list[helion.Config]] = {}
    for seed in seeds.autotune_seed_configs(state):
        values = dict(seed.config)
        if repair.epi_subtile_loop_refusal(values | ROLLED) is not None:
            assert LOOP not in values
            continue
        trips = repair.epi_subtile_loop_trips(state, values)
        admitted.setdefault(trips, []).append(seed)
        rows = repair.epi_subtile_loop_rows(state, values)
        assert rows is not None
        # (and on a tile of 128 rows or more per CTA: the next test)
        assert (values.get(LOOP) == "rolled") == (rows >= 128 and trips not in (1, 2))
    assert {1, 2, 4, 8} <= set(admitted)

    def tiles(trips: int) -> set[tuple[int, int, int]]:
        return {
            (*seed.config["block_sizes"][:2], seed.config.get("tcgen05_cluster_m", 1))
            for seed in admitted[trips]
        }

    # (the CtaGroup.TWO pairs: a 64-row half walks (64, 64) subtiles, a
    # 128-row half (128, 32) ones)
    assert (128, 64, 2) in tiles(1)
    assert {(128, 128, 2), (256, 64, 2)} <= tiles(2)
    assert (128, 256, 2) in tiles(4)
    assert (256, 256, 2) in tiles(8)
    default = bound.config_spec.default_config()
    assert default.config["block_sizes"] == [128, 128, 64]
    assert default.config["tcgen05_cluster_m"] == 2
    assert repair.epi_subtile_loop_trips(state, dict(default.config)) == 2
    assert default.config.get(LOOP, "auto") == "auto"
    code = bound.to_code(default)
    assert UNROLLED_LOOP_HEADER in code and ROLLED_LOOP_HEADER not in code
    assert code == bound.to_code(helion.Config(**(dict(default.config) | UNROLLED)))
    # The count is the store lowering's own: under ``auto`` it rolls a heavy
    # chain's loop (the erf) exactly where it counts more than two subtiles.
    heavy = bind(gelu_single, rows=1024)
    heavy_state = state_of(heavy)
    seen: set[tuple[object, ...]] = set()
    for seed in seeds.autotune_seed_configs(heavy_state):
        values = dict(seed.config)
        trips = repair.epi_subtile_loop_trips(heavy_state, values)
        key = (
            *values["block_sizes"][:2],
            values.get("tcgen05_cluster_m", 1),
            values.get("tcgen05_cta_group"),
            trips,
        )
        if (
            key in seen
            or trips is None
            or repair.epi_subtile_loop_refusal(values | ROLLED) is not None
        ):
            continue
        code = heavy.to_code(seed)
        if ROLLED_LOOP_HEADER not in code and UNROLLED_LOOP_HEADER not in code:
            # (a store without the default per-subtile loop)
            continue
        seen.add(key)
        assert (ROLLED_LOOP_HEADER in code) == (trips > 2), key
        assert (UNROLLED_LOOP_HEADER in code) == (trips <= 2), key
    assert {1, 2, 4, 8} <= {key[-1] for key in seen}


def bias_sigmoid(a: Tensor, b: Tensor, g: Tensor) -> Tensor:
    """One output behind the sigmoid of the accumulator plus a row vector:
    every element computes the op, and the store loads the row vector as an
    auxiliary operand."""
    m, k = a.size()
    n = b.size(1)
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        c[tile_m, tile_n] = torch.sigmoid(acc + g[tile_n].to(torch.float32)).to(a.dtype)
    return c


# The loop's read of one subtile's slice of a row vector's pre-wait register
# copy (the store lowering's ``aux_rmem_full``).
REGISTER_FRAGMENT_SLICE = re.compile(
    r"tcgen05_aux_rmem_full_\d+\[[^\]]*cutlass\.Int32\(_tcgen05_subtile\)"
)


def test_a_seed_of_64_rows_per_cta_keeps_the_unrolled_loop() -> None:
    """A seed of a math-bound kernel asks for the rolled loop only on a tile
    of 128 rows or more per CTA. On the 128-row CtaGroup.TWO pair (64 rows
    per CTA) one runtime body read slower over four subtiles as over two
    (GB300, fp16 2048x1024x1024 on the 128x256 pair: ``sigmoid(acc)`` 7.56
    us against 7.43, ``sigmoid(acc + bias[n])`` 8.59 against 7.51). The row
    vector's ``pre_acc_wait`` copy lives in registers there and the loop
    reads its slice by the subtile's index, which one runtime body does at
    its counter (with ``post_acc_wait``: 8.63 against 8.55). A tanh or a
    SiLU without an operand beside it read faster rolled there (7.88
    against 8.46, 8.03 against 8.26), which the stamp, blind to the op,
    gives up. That pair is the small-grid default of the shape, so the
    default of either kernel renders the unrolled loop."""
    args = (
        torch.empty((2048, 1024), dtype=torch.float16),
        torch.empty((1024, 1024), dtype=torch.float16),
        torch.empty((1024,), dtype=torch.float16),
    )
    kernel = helion.kernel(
        bias_sigmoid, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel._bind_isolated(args)
    state = state_of(bound)
    assert repair.epi_subtile_loop_math_bound(state)
    # (the seeds of four subtiles, by the rows one CTA stores)
    four: dict[int, list[helion.Config]] = {}
    for seed in seeds.autotune_seed_configs(state):
        values = dict(seed.config)
        if repair.epi_subtile_loop_refusal(values | ROLLED) is not None:
            assert LOOP not in values
            continue
        rows = repair.epi_subtile_loop_rows(state, values)
        trips = repair.epi_subtile_loop_trips(state, values)
        assert rows is not None
        assert (values.get(LOOP) == "rolled") == (rows >= 128 and trips not in (1, 2))
        if trips == 4:
            four.setdefault(rows, []).append(seed)
    assert set(four) == {64, 128}
    # (the 128x256 pair with the pre-wait copy and without it, and the
    # one-CTA and paired tiles of 128 rows per CTA)
    assert {
        (*seed.config["block_sizes"][:2], seed.config.get(PLACEMENT))
        for seed in four[64]
    } >= {(128, 256, "pre_acc_wait"), (128, 256, "post_acc_wait")}
    assert all(LOOP not in seed.config for seed in four[64])
    assert {
        (*seed.config["block_sizes"][:2], seed.config.get("tcgen05_cluster_m", 1))
        for seed in four[128]
    } >= {(256, 128, 2), (256, 256, 2), (128, 128, 1)}
    default = bound.config_spec.default_config()
    assert default.config["block_sizes"] == [128, 256, 64]
    assert default.config["tcgen05_cluster_m"] == 2
    assert default.config[PLACEMENT] == "pre_acc_wait"
    assert repair.epi_subtile_loop_rows(state, dict(default.config)) == 64
    assert repair.epi_subtile_loop_trips(state, dict(default.config)) == 4
    assert default.config.get(LOOP, "auto") == "auto"
    code = bound.to_code(default)
    assert UNROLLED_LOOP_HEADER in code and ROLLED_LOOP_HEADER not in code
    assert code == bound.to_code(helion.Config(**(dict(default.config) | UNROLLED)))
    assert REGISTER_FRAGMENT_SLICE.search(code.split(UNROLLED_LOOP_HEADER, 1)[1])
    # The sigmoid alone on the same pair, which is one of its starting configs.
    plain = bind(sigmoid_single, rows=2048)
    spec = plain.config_spec
    seed = next(
        seed.config
        for seed in spec.compiler_seed_configs
        if seed.config["block_sizes"] == [128, 256, 64]
        and seed.config.get("tcgen05_cluster_m") == 2
    )
    config = helion.Config.from_dict(spec.autotune_reference_config().config | seed)
    assert repair.epi_subtile_loop_rows(state_of(plain), dict(config.config)) == 64
    assert config.config.get(LOOP, "auto") == "auto"
    code = plain.to_code(config)
    assert UNROLLED_LOOP_HEADER in code and ROLLED_LOOP_HEADER not in code


def test_a_ragged_shapes_pair_default_takes_the_rolled_loop_from_its_seed() -> None:
    """A default that promotes a seed takes what the seed asks for. A ragged
    shape of a kernel with one transcendental op that reads the accumulator
    gets the 256x256 pair as its default (128 rows per CTA, four subtiles
    beside a bias row): that default names the rolled loop and renders it,
    where a config without the key renders the unrolled one."""
    args = (
        torch.empty((5000, 1024), dtype=torch.float16),
        torch.empty((1024, 4096), dtype=torch.float16),
        torch.empty((4096,), dtype=torch.float16),
    )
    kernel = helion.kernel(
        bias_sigmoid, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated(args)
    state = state_of(bound)
    default = bound.config_spec.default_config()
    assert default.config["block_sizes"] == [256, 256, 64]
    assert default.config["tcgen05_cluster_m"] == 2
    assert repair.epi_subtile_loop_rows(state, dict(default.config)) == 128
    assert repair.epi_subtile_loop_trips(state, dict(default.config)) == 4
    assert default.config[LOOP] == "rolled"
    code = bound.to_code(default)
    assert code.count(ROLLED_LOOP_HEADER) == 1 and UNROLLED_LOOP_HEADER not in code
    keyless = {key: value for key, value in default.config.items() if key != LOOP}
    assert bound.to_code(helion.Config(**keyless)) == code.replace(
        ROLLED_LOOP_HEADER, UNROLLED_LOOP_HEADER
    )


def gate_sigmoid(a: Tensor, b: Tensor, g: Tensor) -> Tensor:
    """One output scaled by the sigmoid of a row vector: the op is a pure
    row-vector subexpression, which the store computes once per column of
    a tile, ahead of its subtile loop (``hoistable_rowvec_subexprs``)."""
    m, k = a.size()
    n = b.size(1)
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        gate = torch.sigmoid(g[tile_n].to(torch.float32))
        c[tile_m, tile_n] = (acc * gate).to(a.dtype)
    return c


def test_a_chain_of_row_vector_ops_alone_is_seeded_unrolled() -> None:
    """The loop form is searched for a kernel with a transcendental op, and
    seeded rolled where the subtile loop's body computes one that reads the
    accumulator. The sigmoid of a row vector is no such op: on a tile of
    128 rows or more per CTA the store lowering computes it once per column,
    outside the loop, and on a 128-row CTA pair (64 rows per CTA) or a
    64-row tile, where the loop computes it per element, the unrolled loop
    measured faster (fp16 1024x1024x4096 on GB300: 10.18 us against 10.71
    on the pair). No seed asks for the rolled loop, and the kernel keeps the
    knob on its surface. The sigmoid of the accumulator, which every
    element computes on every tile, has no hoisted op."""
    args = (
        torch.empty((4096, 1024), dtype=torch.float16),
        torch.empty((1024, 1024), dtype=torch.float16),
        torch.empty((1024,), dtype=torch.float16),
    )
    kernel = helion.kernel(
        gate_sigmoid, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel._bind_isolated(args)
    state = state_of(bound)
    facts = state.pipeline_smem_facts
    assert facts.epilogue_transcendental_ops == 1
    assert facts.hoisted_rowvec_expr_count == 1
    assert facts.hoisted_transcendental_ops == 1
    assert not facts.epilogue_loop_transcendental
    assert state.rowvec_aux_facts.transcendental_ops == 1
    assert state.rowvec_aux_facts.hoisted_transcendental_ops == 1
    assert surface.epilogue_subtile_loop_search_enabled(state)
    assert LOOP in surface.optional_fragments(state, for_search=True)
    family = seeds.autotune_seed_configs(state)

    def rows_per_cta(seed: helion.Config) -> int:
        bm = seed.config["block_sizes"][0]
        return bm // 2 if seed.config.get("tcgen05_cluster_m", 1) == 2 else bm

    # (the store lowering hoists on a tile of 128 rows or more per CTA)
    hoisting = [seed for seed in family if rows_per_cta(seed) >= 128]
    in_loop = [seed for seed in family if seed not in hoisting]
    assert hoisting and in_loop
    assert {rows_per_cta(seed) for seed in in_loop} == {64}
    assert all(LOOP not in seed.config for seed in family)
    assert not repair.epi_subtile_loop_math_bound(state)
    code = bound.to_code(hoisting[0])
    assert UNROLLED_LOOP_HEADER in code and ROLLED_LOOP_HEADER not in code
    # (the sigmoid sits ahead of the loop, not in its body)
    assert "exp2" not in code.split(UNROLLED_LOOP_HEADER, 1)[1].split("\n\n", 1)[0]
    # (a 64-row-per-CTA tile computes it in the loop, unrolled by default,
    # and rolled for a config that asks)
    rollable = next(
        seed
        for seed in in_loop
        if repair.epi_subtile_loop_refusal({**seed.config, **ROLLED}) is None
    )
    code = bound.to_code(rollable)
    assert UNROLLED_LOOP_HEADER in code and ROLLED_LOOP_HEADER not in code
    assert "exp2" in code.split(UNROLLED_LOOP_HEADER, 1)[1].split("\n\n", 1)[0]
    code = bound.to_code(helion.Config(**{**rollable.config, **ROLLED}))
    assert ROLLED_LOOP_HEADER in code and UNROLLED_LOOP_HEADER not in code
    control = state_of(bind(sigmoid_single))
    assert control.pipeline_smem_facts.hoisted_transcendental_ops == 0
    assert control.pipeline_smem_facts.epilogue_loop_transcendental
    assert control.rowvec_aux_facts.hoisted_transcendental_ops == 0
    assert repair.epi_subtile_loop_math_bound(control)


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


def _clc_pair_seed(bound: Any) -> dict[str, Any]:
    """The kernel's deep CLC seed on the 256x256x64 pair of the scheduler
    strategy."""
    return next(
        dict(seed.config)
        for seed in seeds.autotune_seed_configs(state_of(bound))
        if seed.config.get("tcgen05_persistence_model") == "clc_persistent"
        and seed.config["block_sizes"] == [256, 256, 64]
        and seed.config.get("tcgen05_cluster_n") is None
    )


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
# Every variant, and the rolled subtile loop of the base
# (``tcgen05_epi_subtile_loop``), renders the same per-element chain in the
# same K order: the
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
def test_clc_pair_rolled_loop_matches_the_unrolled_one_bitwise() -> None:
    """The deep CLC seed of a GELU GEMM (no auxiliary operand) leaves its
    subtile loop to the store lowering, which rolls it under the erf; the
    unrolled loop stores the same bits."""
    torch.manual_seed(20261205)
    m, n = 4096, 1024
    x = (torch.randn((m, n), dtype=torch.float16) * 0.1).to(DEVICE)
    w = (torch.randn((n, n), dtype=torch.float16) * 0.1).to(DEVICE)
    kernel = helion.kernel(
        gelu_single, backend="cute", static_shapes=True, autotune_effort="full"
    )
    bound = kernel._bind_isolated((x, w))
    seed = _clc_pair_seed(bound)
    assert LOOP not in seed
    base_config, base = _compile(bound, **seed)
    assert ROLLED_LOOP_HEADER in bound.to_code(base_config)
    base_out = base(x, w)
    torch.cuda.synchronize()
    reference = torch.nn.functional.gelu(x.float() @ w.float()).to(torch.float16)
    torch.testing.assert_close(base_out, reference, rtol=1e-2, atol=1e-2)
    config, fn = _compile(bound, **(seed | UNROLLED))
    assert config.config[LOOP] == "unrolled"
    assert UNROLLED_LOOP_HEADER in bound.to_code(config)
    for _launch in range(2):
        out = fn(x, w)
        torch.cuda.synchronize()
        assert torch.equal(out, base_out)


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
    # The rolled subtile loop runs the same chain from one runtime body.
    rolled_config, rolled = _compile(bound, **common, **ROLLED)
    assert rolled_config.config[LOOP] == "rolled"
    for _launch in range(2):
        out, s = rolled(x, w)
        torch.cuda.synchronize()
        assert torch.equal(out, base_out) and torch.equal(s, base_s)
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


def test_a_clc_launch_takes_one_group_of_warps() -> None:
    # Its scheduler warp comes behind the epilogue warps, where the second group would
    # be. The config was taken, and its launch then failed to compile: "needs the
    # standard role-local TMA-store epilogue (... no scheduler / C-input / store warps".
    x, w = (torch.empty(4096, 4096, dtype=torch.bfloat16) for _ in range(2))
    bound = _two_output_clc_gelu._bind_isolated((x, w))
    (group,) = (
        group
        for group in bound.config_spec.compiler_coverage_groups
        if group.mechanism == "cute.epilogue_fanout_pair_clc"
    )
    clc = dict(group.witnesses[0].carrier.config, tcgen05_ab_stages=2)
    assert clc["tcgen05_persistence_model"] == "clc_persistent"
    normalized(bound, clc)
    grouped = clc | {GROUPS: 2, SUBTILE: 64}
    with pytest.raises(InvalidConfig, match="scheduler warp of a CLC launch"):
        normalized(bound, clc | {GROUPS: 2})
    repaired = normalized(bound, grouped, fix_invalid=True)
    assert repaired[GROUPS] == 1
    assert render(bound, normalized(bound, repaired))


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
