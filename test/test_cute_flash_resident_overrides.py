from __future__ import annotations

import random

import pytest
import torch

from helion._compiler.cute import cute_flash as flash
from helion._testing.cute_flash import causal_stateful_spec as _causal_spec
from helion._testing.cute_flash import dense_resident_spec as _dense_spec
from helion._testing.cute_flash import memoized_flash_fragments
from helion._testing.cute_flash import shared_flash_generation
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig

pytestmark = pytest.mark.cpu_only


# The pinned-packet domains' two coverage designs take about a minute each:
# the design normalizes some 100k candidate configs (twice each under
# overrides) in ``ConfigGeneration._flash_deterministic_coverage_flats``.
# Pull requests skip them; the pinned-rep domains stay under 20 s.
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    ("causal", "key", "value"),
    (
        pytest.param(
            False,
            flash.FLASH_EXP2_PACKET_KEY,
            "deg2_16x6",
            marks=pytest.mark.slow,
        ),
        (False, flash.FLASH_P_STORE_REP_KEY, 32),
        (True, flash.FLASH_P_STORE_REP_KEY, 32),
    ),
)
def test_fixed_controls_remove_only_incompatible_resident_search_choices(
    causal: bool, key: str, value: object, dtype: torch.dtype
) -> None:
    head_dim = 64 if dtype is torch.float16 else 128
    # A pinned polynomial packet needs the fast_math surface, the only one
    # that offers it.
    fast_math = value in flash._FLASH_FAST_MATH_EXP2_PACKETS
    overrides = {key: value}
    if not causal and key == flash.FLASH_P_STORE_REP_KEY:
        # Rep32 P stores require Rep32 S loads and cannot use the upstream
        # per-chunk P16 release; pin both when asking for a complete design.
        # The stage-local softmax setup needs Rep16 P stores too: without
        # fast_math no polynomial-packet row forces them behind the pin.
        overrides[flash.FLASH_S_LOAD_REP_KEY] = 32
        overrides[flash.FLASH_P_CHUNK_ARRIVE_KEY] = False
        overrides[flash.FLASH_SOFTMAX_SETUP_KEY] = "shared"
    resident = "resident_stateful" if causal else "resident_value_graph"
    # The pinned generation and its explicit resident-free reference (the same
    # surface with the resident choice taken out of the search) are the shared
    # warmed instances: their coverage designs are built once per process.
    spec_args: tuple[object, ...] = (
        (head_dim, 32, dtype) if causal else (head_dim, 48, dtype)
    )
    spec_kwargs: dict[str, object] = {} if causal else {"fast_math": fast_math}
    build_spec = _causal_spec if causal else _dense_spec
    generation = shared_flash_generation(
        build_spec, *spec_args, overrides=overrides, **spec_kwargs
    )
    reference = shared_flash_generation(
        build_spec,
        *spec_args,
        overrides=overrides,
        excluded_search_choices={flash.FLASH_SOFTMAX_LOWERING_KEY: resident},
        **spec_kwargs,
    )
    # 100 rows: the complete coverage design plus a random tail, so both the
    # design's witnesses and the random fill are checked for the resident
    # choice (the fill is cheap; the design dominates and is already built).
    saved = random.getstate()
    try:
        random.seed(20261003)
        with memoized_flash_fragments():
            population = generation.random_population(100)
    finally:
        random.setstate(saved)
    assert len(population) == 100
    assert all(
        config.config[flash.FLASH_SOFTMAX_LOWERING_KEY] != resident
        for config in population
    )
    if key == flash.FLASH_EXP2_PACKET_KEY:
        assert all(config.config[key] == value for config in population)
        # Packet-owned parents already leave some ordinary child axes
        # unreachable. Preserve that telemetry against the resident-free domain.
        with memoized_flash_fragments():
            assert (
                generation.extension.flash_structural_coverage_uncovered_values()
                == reference.extension.flash_structural_coverage_uncovered_values()
            )
            assert (
                generation.extension.flash_structural_coverage_uncovered_interactions()
                == reference.extension.flash_structural_coverage_uncovered_interactions()
            )
    else:
        assert generation.extension.flash_structural_coverage_uncovered_values() == []
        assert (
            generation.extension.flash_structural_coverage_uncovered_interactions()
            == []
        )
        # Ordinary auto/standard paths already canonicalize some fixed controls.
        # The new mode must leave that entire pre-resident population unchanged.
        saved = random.getstate()
        try:
            random.seed(20261003)
            with memoized_flash_fragments():
                assert population == reference.random_population(100)
        finally:
            random.setstate(saved)
    fields = generation._flat_fields()
    fragment = fields[flash.FLASH_SOFTMAX_LOWERING_KEY]
    assert isinstance(fragment, EnumFragment)
    assert fragment._active_choices() == ("auto", "standard")
    # Accepted explicit values remain available to the resolver, which rejects
    # a contradictory user request instead of silently changing the request.
    assert resident in fragment.choices
    assert (flash.FLASH_SOFTMAX_LOWERING_KEY, resident) not in (
        generation.extension.flash_structural_coverage_active_values()
    )


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("causal", (False, True))
def test_compatible_fixed_controls_preserve_resident_search_domain(
    causal: bool, dtype: torch.dtype
) -> None:
    head_dim = 64 if dtype is torch.float16 else 128
    spec = (
        _causal_spec(head_dim, 32, dtype)
        if causal
        else _dense_spec(head_dim, 48, dtype)
    )
    ordinary = spec.create_config_generation()
    compatible = spec.create_config_generation(
        overrides={flash.FLASH_P_STORE_REP_KEY: 16}
    )
    assert (
        compatible._flat_fields()[flash.FLASH_SOFTMAX_LOWERING_KEY]
        == ordinary._flat_fields()[flash.FLASH_SOFTMAX_LOWERING_KEY]
    )


def test_direct_generation_preserves_its_subset_view_and_explicit_errors() -> None:
    spec = _dense_spec(128, 48, torch.bfloat16)
    fields = dict(spec._flat_fields())
    fields.pop(flash.FLASH_ROWMAX_KEY)
    generation = ConfigGeneration(
        spec,
        overrides={flash.FLASH_P_STORE_REP_KEY: 32},
        _field_view=fields,
    )
    assert set(generation._flat_fields()) == set(fields)
    assert generation._flat_fields() is not fields
    key = flash.FLASH_SOFTMAX_LOWERING_KEY
    original = fields[key]
    assert isinstance(original, EnumFragment)
    assert "resident_value_graph" in original._active_choices()
    indices, is_sequence = generation._key_to_flat_indices[key]
    assert not is_sequence and len(indices) == 1
    assert generation.flat_spec[indices[0]] == generation._flat_fields()[key]
    explicit = ConfigGeneration(
        spec,
        overrides={key: "resident_value_graph", flash.FLASH_P_STORE_REP_KEY: 32},
    )
    with pytest.raises(InvalidConfig, match="requires cute_flash_p_store_rep=16"):
        explicit.unflatten(explicit.default_flat())


# This builds a complete coverage design, including probes for unreachable
# override values; the FP16 hd64 domain's probes take about a minute (the
# design searches witnesses for the children the override pins away), so
# pull requests skip that case. Allow the same shared-CI headroom as the
# population test above.
@pytest.mark.timeout(240)
@pytest.mark.parametrize(
    "dtype",
    (
        pytest.param(torch.float16, marks=pytest.mark.slow),
        torch.bfloat16,
    ),
)
def test_unpaired_store_override_retains_unrelated_coverage_gap(
    dtype: torch.dtype,
) -> None:
    head_dim = 64 if dtype is torch.float16 else 128
    generation = shared_flash_generation(
        _dense_spec, head_dim, 48, dtype, overrides={flash.FLASH_P_STORE_REP_KEY: 32}
    )
    expected = [(flash.FLASH_S_LOAD_REP_KEY, 16)]
    if dtype is torch.float16:
        # The FP16 hd64 domain advertises the stage-local softmax setup, which
        # needs Rep16 P stores; without fast_math no polynomial-packet row
        # forces them behind this override. Keep that gap visible too.
        expected.append((flash.FLASH_SOFTMAX_SETUP_KEY, "stage_local"))
    # The dense domains advertise per-chunk P release, whose P16 layout
    # cannot survive this P32 override. Keep that gap visible too.
    expected.append((flash.FLASH_P_CHUNK_ARRIVE_KEY, True))
    with memoized_flash_fragments():
        assert (
            generation.extension.flash_structural_coverage_uncovered_values()
            == expected
        )
