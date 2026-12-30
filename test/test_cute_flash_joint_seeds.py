from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from .test_cute_flash_stateful_choice import _resolve
import helion
from helion._compiler.cute import cute_flash as flash
from helion._compiler.cute.autotune.flash_surface import _cute_flash_autotune_fragments
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import patch_cute_mma_support
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_flash import causal_stateful_spec as _spec
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _cpu_only() -> Iterator[None]:
    with cpu_render_target():
        yield


def _old_seeds(spec):
    with patch.object(flash, "_flash_stateful_joint_seed_configs", return_value=()):
        return spec.autotune_seed_configs()


@pytest.mark.parametrize("head_dim", (64, 128))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("heads", (1, 8, 64))
def test_complete_seed_prefix_and_joint_surface(head_dim, dtype, heads) -> None:
    spec = _spec(head_dim, 32, dtype)
    spec._cute_flash_num_bh = heads
    old = _old_seeds(spec)
    seeds = spec.autotune_seed_configs()
    assert seeds[: len(old)] == old
    parents = [
        c
        for c in old
        if c.config.get(flash.FLASH_SOFTMAX_LOWERING_KEY) == "resident_stateful"
        and c.config.get(flash.FLASH_ROWMAX_KEY) == "tmem"
    ]
    added = seeds[len(old) :]
    assert len(added) == 2 * len(parents)
    generation = ConfigGeneration(spec)
    normalized = [generation.canonicalize_flat(generation.flatten(c))[1] for c in added]
    assert len(normalized) == len(set(normalized))
    expected_depth = 4 if head_dim == 64 else 3
    assert {c.config[flash.FLASH_KV_STAGE_KEY] for c in added} == {expected_depth}
    # The upstream register domain now extends down to 152. Joint seeds keep
    # the parent's allocation and the lowest admitted allocation.
    assert {c.config[flash.FLASH_SOFTMAX_REGS_KEY] for c in added} == {200, 152}
    for parent in parents:
        expected = dict(spec.normalized_config(parent).config)
        # Flattening materializes this implicit default; legacy seeds stay sparse.
        expected["cute_compiler_pipeline"] = "default"
        for registers in (200, 152):
            candidate = helion.Config.from_dict(
                {
                    **expected,
                    flash.FLASH_KV_STAGE_KEY: expected_depth,
                    flash.FLASH_SOFTMAX_REGS_KEY: registers,
                }
            )
            assert candidate in normalized
    # Both schedules and every geometry-derived mapping retain both profiles.
    for key in (flash.FLASH_ROW_SUM_SCHEDULE_KEY, flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY):
        assert {c.config.get(key, "post_acquire") for c in added} == {
            c.config.get(key, "post_acquire") for c in parents
        }


@pytest.mark.parametrize(
    "head_dim,depths,registers,expected_depth,expected_registers",
    (
        (64, (2, 3), (200, 192), 3, {200, 192}),
        (128, (2, 3, 4), (200, 184), 3, {200, 184}),
        (128, (2, 4), (200, 176), None, set()),
        (64, (2,), (200, 176), None, set()),
        (64, (2, 3), (200,), 3, {200}),
    ),
)
def test_active_domains_and_parent_storage_cap(
    head_dim, depths, registers, expected_depth, expected_registers
) -> None:
    spec = _spec(head_dim, 32, torch.float16)
    old = _old_seeds(spec)
    fragments = _cute_flash_autotune_fragments(spec)
    fragments[flash.FLASH_KV_STAGE_KEY] = EnumFragment(depths, depths)
    fragments[flash.FLASH_SOFTMAX_REGS_KEY] = EnumFragment(registers, registers)
    added = flash._flash_stateful_joint_seed_configs(
        old,
        fragments,
        lambda values: _resolve(head_dim, 32, overrides=dict(values)),
    )
    assert {c.config[flash.FLASH_SOFTMAX_REGS_KEY] for c in added} == expected_registers
    assert {c.config[flash.FLASH_KV_STAGE_KEY] for c in added} == (
        set() if expected_depth is None else {expected_depth}
    )


def test_weighted_budget_rejection_and_canonical_duplicate_parents() -> None:
    spec = _spec(128, 32, torch.float16)
    old = _old_seeds(spec)
    parent = next(
        c
        for c in old
        if c.config.get(flash.FLASH_SOFTMAX_LOWERING_KEY) == "resident_stateful"
        and c.config.get(flash.FLASH_ROWMAX_KEY) == "tmem"
    )
    fragments = _cute_flash_autotune_fragments(spec)

    def supplement(parents):
        return flash._flash_stateful_joint_seed_configs(
            parents, fragments, lambda values: _resolve(128, 32, overrides=dict(values))
        )

    assert supplement([parent, spec.normalized_config(parent)]) == supplement([parent])
    overbudget = helion.Config.from_dict(
        {
            **parent.config,
            flash.FLASH_CORR_REGS_KEY: 88,
            flash.FLASH_OTHER_REGS_KEY: 80,
        }
    )
    # The expanded domain can fit the 152-register endpoint under this budget.
    assert {
        c.config[flash.FLASH_SOFTMAX_REGS_KEY] for c in supplement([overbudget])
    } == {152}
    fragments[flash.FLASH_SOFTMAX_REGS_KEY] = EnumFragment((176, 200), (176, 200))
    assert supplement([overbudget]) == ()


def test_cache_identity_changes_without_layout_or_default_changes() -> None:
    spec = _spec(128, 32, torch.bfloat16)
    default = spec.default_config()
    layout = spec.structural_fingerprint_hash()
    old = _old_seeds(spec)
    spec.compiler_seed_configs = old
    old_identity = spec.cache_fingerprint_hash()
    spec.compiler_seed_configs = spec.autotune_seed_configs()
    assert spec.compiler_seed_configs[: len(old)] == old
    assert spec.cache_fingerprint_hash() != old_identity
    assert spec.structural_fingerprint_hash() == layout
    assert spec.default_config() == default


def test_detector_proof_remains_required() -> None:
    spec = _spec(128, 32, torch.float16, proof=False)
    assert spec.autotune_seed_configs() == _old_seeds(spec)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("minor", [0, 7])
def test_sm107_flash_leads_survive_transfer(causal: bool, minor: int) -> None:
    attention = import_example("attention")
    kernel = attention.causal_attention_output if causal else attention.attention_output
    # Test the last complete query pair below the causal cutoff. For
    # dense attention keep a full-tile length other than the measured 4096.
    length = 4352 if causal else 6144
    args = tuple(
        torch.empty(4, 16, length, 128, dtype=torch.bfloat16) for _ in range(3)
    )
    with patch_cute_mma_support():
        spec = cpu_bind(
            kernel, args, capability=(10, minor), num_sm=212 if minor == 7 else 148
        ).config_spec
        assert spec.cute_flash_search_enabled
        assert spec.default_config().config[flash.FLASH_ROWMAX_KEY] == "software"
        if minor == 0:
            assert not spec.autotuner_lead_seeds
            return
        first, second = spec.autotuner_lead_seeds
        assert first.config["block_sizes"] is not second.config["block_sizes"]
        generation = spec.create_config_generation()
        seeds = generation.seed_flat_config_pairs()
        transferred = []
        for lead in (first, second):
            assert lead in spec.compiler_seed_configs
            pair = generation.transfer_seed(lead)
            assert pair is not None
            assert pair in seeds
            transferred.append(pair[1].config)
        values, sibling = transferred
        assert values[flash.FLASH_PERSISTENT_KEY] is causal
        if causal:
            assert values[flash.FLASH_PIPELINE_FAMILY_KEY] == "fa4"
            assert values[flash.FLASH_KV_STAGE_KEY] == 3
            assert values[flash.FLASH_ROWMAX_KEY] == "tmem"
            assert values[flash.FLASH_PERSISTENT_LOOP_KEY] == "clc"
            assert values[flash.FLASH_EXP2_PACKET_KEY] == (
                "causal_hd128_resident3_013_prefetch2_xu_early_acquire"
            )
            assert sibling[flash.FLASH_PIPELINE_FAMILY_KEY] == "fa4"
            assert not sibling[flash.FLASH_PERSISTENT_KEY]
            assert sibling[flash.FLASH_SOFTMAX_LOWERING_KEY] == "resident_stateful"
            assert sibling[flash.FLASH_ROWMAX_KEY] == "tmem"
            assert sibling[flash.FLASH_KV_STAGE_KEY] == 5
            assert sibling[flash.FLASH_O_OVER_Q_KEY] is True
            assert sibling[flash.FLASH_SOFTMAX_REGS_KEY] == 200
            assert sibling[flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY] == 16
            assert sibling[flash.FLASH_EARLY_PROLOGUE_LOADS_KEY]
            assert sibling[flash.FLASH_ROW_SUM_SCHEDULE_KEY] == "post_acquire"
            parent = _three_stage(sibling)
            assert any(config.config == parent for _, config in seeds)
            # The narrow schedule exists here, but CLC still has priority.
            narrow = _narrow_stateful(parent)
            assert any(config.config == narrow for _, config in seeds)
        else:
            assert values[flash.FLASH_PIPELINE_FAMILY_KEY] == "fa4_2cta"
            assert values[flash.FLASH_KV_STAGE_KEY] == 6
            assert values[flash.FLASH_ROWMAX_KEY] == "software"
            assert values[flash.FLASH_SOFTMAX_LOWERING_KEY] == "resident_value_graph"
            assert sibling == values | {flash.FLASH_PERSISTENT_KEY: True}


def test_sm107_causal_lead_omits_wide_order_for_few_heads() -> None:
    kernel = import_example("attention").causal_attention_output
    args = tuple(torch.empty(1, 8, 4096, 128, dtype=torch.bfloat16) for _ in range(3))
    with patch_cute_mma_support():
        spec = cpu_bind(kernel, args, capability=(10, 7)).config_spec
    (lead,) = spec.autotuner_lead_seeds
    assert lead.get(flash.FLASH_PERSISTENT_LOOP_KEY) == "clc"


def _three_stage(lead: dict[str, object]) -> dict[str, object]:
    return lead | {flash.FLASH_KV_STAGE_KEY: 3, flash.FLASH_O_OVER_Q_KEY: False}


def _narrow_stateful(wide: dict[str, object]) -> dict[str, object]:
    return wide | {
        flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY: 8,
        flash.FLASH_SOFTMAX_REGS_KEY: 152,
        flash.FLASH_EARLY_PROLOGUE_LOADS_KEY: False,
    }


@pytest.mark.parametrize(
    "batch,heads,length,wide_depth",
    [
        (1, 16, 4608, 3),
        (2, 12, 4608, 3),
        (2, 16, 4864, 5),
        (8, 16, 4608, 5),
        (4, 16, 5120, 5),
        (4, 16, 6144, 5),
        (4, 16, 8192, 5),
    ],
)
def test_sm107_long_causal_leads_compare_stateful_schedules(
    batch: int, heads: int, length: int, wide_depth: int
) -> None:
    kernel = import_example("attention").causal_attention_output
    args = tuple(
        torch.empty(batch, heads, length, 128, dtype=torch.bfloat16) for _ in range(3)
    )
    with patch_cute_mma_support():
        spec = cpu_bind(kernel, args, capability=(10, 7), num_sm=212).config_spec
        assert spec.default_config() == spec.autotune_reference_config()
        narrow, wide, clc = spec.autotuner_lead_seeds
        assert clc.get(flash.FLASH_PERSISTENT_LOOP_KEY) == "clc"
        generation = spec.create_config_generation()
        pairs = generation.seed_flat_config_pairs()
        actual = []
        for lead in (narrow, wide, clc):
            pair = generation.transfer_seed(lead)
            assert pair is not None and pair in pairs
            actual.append(pair[1].config)
        assert actual[2][flash.FLASH_PERSISTENT_LOOP_KEY] == "clc"
        assert actual[1][flash.FLASH_SOFTMAX_LOWERING_KEY] == "resident_stateful"
        assert actual[1][flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY] == 16
        assert actual[1][flash.FLASH_SOFTMAX_REGS_KEY] == 200
        assert actual[1][flash.FLASH_EARLY_PROLOGUE_LOADS_KEY]
        assert actual[1][flash.FLASH_KV_STAGE_KEY] == wide_depth
        assert actual[1][flash.FLASH_O_OVER_Q_KEY] is (wide_depth == 5)
        assert actual[0] == _narrow_stateful(actual[1]) | {
            flash.FLASH_KV_STAGE_KEY: 4,
            flash.FLASH_O_OVER_Q_KEY: True,
        }
        for lead in actual[:2]:
            assert any(config.config == _three_stage(lead) for _, config in pairs)


@pytest.mark.parametrize("length,depth", [(3840, 3), (4096, 5)])
def test_sm107_causal_wide_pipeline_depth(length: int, depth: int) -> None:
    kernel = import_example("attention").causal_attention_output
    args = tuple(
        torch.empty(4, 16, length, 128, dtype=torch.bfloat16) for _ in range(3)
    )
    with patch_cute_mma_support():
        spec = cpu_bind(kernel, args, capability=(10, 7), num_sm=212).config_spec
        clc, wide = spec.autotuner_lead_seeds
        assert clc.get(flash.FLASH_PERSISTENT_LOOP_KEY) == "clc"
        assert clc.get(flash.FLASH_KV_STAGE_KEY) == 3
        assert not clc.get(flash.FLASH_O_OVER_Q_KEY)
        assert wide.get(flash.FLASH_KV_STAGE_KEY) == depth
        assert wide.get(flash.FLASH_O_OVER_Q_KEY) is (depth == 5)
        assert spec.default_config() == spec.autotune_reference_config()


def test_sm107_causal_depth_falls_back_without_query_storage() -> None:
    kernel = import_example("attention").causal_attention_output
    args = tuple(torch.empty(4, 16, 6400, 128, dtype=torch.bfloat16) for _ in range(3))
    with (
        patch_cute_mma_support(),
        patch.object(flash, "_flash_o_over_q_supported", return_value=False),
    ):
        spec = cpu_bind(kernel, args, capability=(10, 7), num_sm=212).config_spec
        narrow, wide, clc = spec.autotuner_lead_seeds
        assert clc.get(flash.FLASH_PERSISTENT_LOOP_KEY) == "clc"
        for lead, width in ((narrow, 8), (wide, 16)):
            assert lead.get(flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY) == width
            assert lead.get(flash.FLASH_KV_STAGE_KEY) == 3
            assert not lead.get(flash.FLASH_O_OVER_Q_KEY)


@pytest.mark.parametrize("length,num_sm", [(6144, 148), (16384, 212)])
def test_sm107_causal_without_eight_head_seed_keeps_clc_first(
    length: int, num_sm: int
) -> None:
    # The wave and cache estimates both skip width eight on these grids.
    kernel = import_example("attention").causal_attention_output
    args = tuple(
        torch.empty(4, 16, length, 128, dtype=torch.bfloat16) for _ in range(3)
    )
    with patch_cute_mma_support():
        spec = cpu_bind(kernel, args, capability=(10, 7), num_sm=num_sm).config_spec
        clc, wide = spec.autotuner_lead_seeds
        generation = spec.create_config_generation()
        seeds = generation.seed_flat_config_pairs()
        first = generation.transfer_seed(clc)
        second = generation.transfer_seed(wide)
        assert first is not None and first in seeds
        assert second is not None and second in seeds
        assert first[1].get(flash.FLASH_PERSISTENT_LOOP_KEY) == "clc"
        assert second[1].get(flash.FLASH_CAUSAL_LPT_SWIZZLE_KEY) == 16
        narrow = _narrow_stateful(_three_stage(second[1].config))
        assert all(config.config != narrow for _, config in seeds)


@pytest.mark.parametrize("head_dim,dtype", [(64, torch.bfloat16), (128, torch.float16)])
def test_sm107_flash_lead_requires_bf16_head_dim_128(
    head_dim: int, dtype: torch.dtype
) -> None:
    kernel = import_example("attention").attention_output
    args = tuple(torch.empty(4, 16, 6144, head_dim, dtype=dtype) for _ in range(3))
    with patch_cute_mma_support():
        spec = cpu_bind(kernel, args, capability=(10, 7)).config_spec
        assert spec.cute_flash_search_enabled
        assert not spec.autotuner_lead_seeds
