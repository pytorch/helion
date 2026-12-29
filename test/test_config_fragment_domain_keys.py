from __future__ import annotations

import pytest
import torch

from helion._compiler.backend_registry import get_backend
from helion.autotuner import BooleanFragment
from helion.autotuner import ConfigSpec
from helion.autotuner import EnumFragment
from helion.autotuner import IntegerFragment
from helion.autotuner import PowerOfTwoFragment
from helion.autotuner.config_fragment import NumThreadsFragment
from helion.autotuner.config_fragment import _scalar_fragment_key
from helion.runtime.config import Config

pytestmark = pytest.mark.cpu_only


def test_non_nan_scalar_domain_keys_keep_their_legacy_encoding():
    for value in (0.0, -0.0, 1.5, -2.5, 1e308, 5e-324, float("inf"), -float("inf")):
        assert _scalar_fragment_key(value) == (float, value.hex())
    assert _scalar_fragment_key(1) == (int, 1)
    assert _scalar_fragment_key(True) == (bool, True)


@pytest.mark.parametrize(
    "fragment",
    [
        BooleanFragment(),
        EnumFragment((2, 16)),
        EnumFragment((2, 16, 32), search_choices=(2, 16), coverage_choices=(16,)),
    ],
)
def test_complete_structural_domains_keep_legacy_persistent_fingerprint(fragment):
    # These domains were already fully encoded by the old structural key.
    # Only incomplete integer/thread-count domains need the new cache salt.
    spec = ConfigSpec(
        backend=get_backend("triton"),
        user_defined_tunables={"factor": fragment},
        device=torch.device("cpu"),
    )
    legacy = spec.structural_fingerprint_hash()
    assert spec.cache_fingerprint_hash() == legacy
    assert spec.projected_cache_fingerprint_hash() == legacy


@pytest.mark.parametrize(
    "first,second",
    [
        (IntegerFragment(2, 16, 2), IntegerFragment(4, 8, 4)),
        (PowerOfTwoFragment(2, 16, 2), PowerOfTwoFragment(4, 8, 4)),
        (NumThreadsFragment(128), NumThreadsFragment(256)),
    ],
)
def test_declared_domains_change_only_persistent_identity(first, second):
    # Construct ConfigSpec directly: this cache contract precedes admission of
    # captured fragment objects by the compiler frontend.
    specs = [
        ConfigSpec(
            backend=get_backend("triton"),
            user_defined_tunables={"factor": fragment},
            device=torch.device("cpu"),
        )
        for fragment in (first, second)
    ]
    assert specs[0].structural_fingerprint() == specs[1].structural_fingerprint()
    assert specs[0].cache_fingerprint_hash() != specs[1].cache_fingerprint_hash()
    assert (
        specs[0].projected_cache_fingerprint_hash()
        != specs[1].projected_cache_fingerprint_hash()
    )


@pytest.mark.parametrize(
    "fragment,value,neighbors,code",
    [
        # (the surrogate reads 0 as one step below 1: its log2 has no value)
        (PowerOfTwoFragment(2, 16), 0, [2], -1.0),
        (PowerOfTwoFragment(2, 16), 2.5, [2, 4], None),
        (PowerOfTwoFragment(2, 16), 4.0, [2, 8], 2.0),
        pytest.param(
            PowerOfTwoFragment(2, 16), 1 << 1024, [16], 1024.0, id="no float holds it"
        ),
        (IntegerFragment(0, 3), 1.5, [1, 2], 1.5),
        (NumThreadsFragment(64), 0.5, [0, 1], 0.0),
        (BooleanFragment(), 0, [True], 0.0),
        (BooleanFragment(), 1, [False], 1.0),
    ],
)
def test_a_search_goes_on_from_a_number_that_a_fragment_does_not_draw(
    fragment, value, neighbors, code
):
    # What a seed or an override can hold: ``normalize`` does not compare a
    # tunable with its fragment.
    assert fragment.pattern_neighbors(value) == neighbors
    assert code is None or fragment.encode(value) == [code]
    drawn = [*neighbors, fragment.default()]
    assert fragment.differential_mutation(value, 1, 2) in drawn
    assert fragment.differential_mutation(value, 2, 1) in drawn


def test_a_population_holds_a_seed_at_0_beside_the_default_at_false():
    def flags(seeds: list[Config], **overrides: object) -> list[tuple[object, ...]]:
        spec = ConfigSpec(
            backend=get_backend("triton"),
            user_defined_tunables={
                "flag": BooleanFragment(),
                "other": IntegerFragment(1, 2),
            },
            device=torch.device("cpu"),
        )
        generation = spec.create_config_generation(overrides=overrides or None)
        rows = generation.random_population_flat(2, user_seed_configs=seeds)
        configs = [generation.unflatten(row) for row in rows]
        return [(repr(c["flag"]), c["other"]) for c in configs]

    assert flags([Config(flag=0)]) == [("False", 1), ("0", 1)]
    # Under an override the first seed is the default, which takes one place.
    seeds = [Config(other=1), Config(other=2)]
    for flag in (0, 1, True):
        assert flags(seeds, flag=flag) == [(repr(flag), 1), (repr(flag), 2)]
