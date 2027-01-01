from __future__ import annotations

import hashlib

import pytest

from helion.autotuner.accuracy import AccuracyCheck
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.effort_profile import FinalSelectionConfig
from helion.autotuner.local_cache import _search_policy_hash
from helion.autotuner.pattern_search import PatternSearch
from helion.runtime.settings import Settings

pytestmark = pytest.mark.cpu_only


def _search(
    check: AccuracyCheck | None,
    *,
    banks: int,
    enabled: bool = True,
    override_final_selection: bool = False,
) -> PatternSearch:
    search = object.__new__(PatternSearch)
    search.settings = Settings(
        autotune_benchmark_input_banks=banks,
        autotune_accuracy_check=enabled,
        autotune_baseline_accuracy_check_fn=check,
        autotune_fp8_accuracy="ulp",
    )
    search._benchmark_provider_cls = LocalBenchmarkProvider
    search.final_selection = search._final_selection_from_settings(search.settings)
    if override_final_selection:
        explicit = FinalSelectionConfig(rounds=6)
        assert explicit != search.final_selection
        search.final_selection = explicit
    return search


@pytest.mark.parametrize(
    "banks,search_mode,final_mode,override_final_selection",
    [
        (1, "replay", "replay", False),
        (3, "replay", "replay", False),
        (3, "off", "replay", False),
        (3, "replay", "off", False),
        (1, "replay", "replay", True),
        (3, "off", "off", True),
    ],
)
def test_accuracy_policy_composes_with_bank_and_finalist_keys(
    monkeypatch, banks, search_mode, final_mode, override_final_selection
):
    monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", search_mode)
    monkeypatch.setenv("HELION_AUTOTUNE_FINAL_L2_FLUSH", final_mode)
    monkeypatch.delenv("HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS", raising=False)

    def key(check, *, enabled=True, bank_count=banks):
        search = _search(
            check,
            banks=bank_count,
            enabled=enabled,
            override_final_selection=override_final_selection,
        )
        return _search_policy_hash(search, cute_flash_search_enabled=False)

    strict = AccuracyCheck(atol=0.01, rtol=0.0)
    loose = AccuracyCheck(atol=0.1, rtol=0.0)
    strict_key = key(strict)
    assert strict_key == key(AccuracyCheck(atol=0.01, rtol=0.0))
    assert strict_key != key(loose)
    assert strict_key != key(None)
    assert strict_key != key(strict, bank_count=3 if banks == 1 else 1)
    unchecked = key(None, enabled=False)
    assert unchecked != key(None)
    assert key(strict, enabled=False) == key(loose, enabled=False) == unchecked


@pytest.mark.parametrize("explicit_aot", [False, True])
def test_default_key_excludes_explicit_tolerances_and_custom_baselines(explicit_aot):
    """And identical bytes for fp8 outputs, which the default does not ask for. Zero
    tolerances ask for them too, and a check of one's own does not read the setting."""
    search = _search(None, banks=1)
    settings = search.settings

    def key(**overrides):
        search.settings = settings.copy(**overrides)
        return _search_policy_hash(
            search, cute_flash_search_enabled=False, explicit_aot=explicit_aot
        )

    default = key()
    custom = {
        "autotune_baseline_fn": lambda x: x,
        "autotune_baseline_accuracy_check_fn": lambda x, y: None,
    }
    keys = {default, key(**custom), *(key(**{k: v}) for k, v in custom.items())}
    assert len(keys) == 4
    legacy = hashlib.sha256(b"helion.input_clone.v6\0").hexdigest()
    disabled = key(autotune_accuracy_check=False)
    assert len({legacy, default, disabled}) == 3
    # Both policies can still reuse their own entries in later searches.
    for enabled, expected in ((False, disabled), (True, default)):
        fresh = _search(None, banks=1, enabled=enabled)
        assert (
            _search_policy_hash(
                fresh, cute_flash_search_enabled=False, explicit_aot=explicit_aot
            )
            == expected
        )
    assert (
        len(
            {
                default,
                key(autotune_baseline_atol=0.01),
                key(autotune_baseline_rtol=0.01),
                key(autotune_fp8_accuracy="bitwise"),
            }
        )
        == 4
    )
    zero = {"autotune_baseline_atol": 0.0, "autotune_baseline_rtol": 0.0}
    check = {"autotune_baseline_accuracy_check_fn": AccuracyCheck(atol=0.01, rtol=0.0)}
    for other in ({"autotune_accuracy_check": False}, zero, check):
        assert key(**other) == key(autotune_fp8_accuracy="bitwise", **other)


def test_a_filter_and_a_benchmark_function_have_keys_of_their_own(monkeypatch):
    """Another search's winner can be a config that the filter drops."""
    search = _search(None, banks=1)
    # A filter leaves a flash search without a policy.
    monkeypatch.setattr(search, "cache_policy", lambda: None)
    settings = search.settings
    filters = {"autotune_config_filter": lambda config: None}
    timers = {"autotune_benchmark_fn": lambda *args, **kwargs: [1.0]}

    def key(explicit_aot=False, flash=False, **overrides):
        search.settings = settings.copy(**overrides)
        return _search_policy_hash(
            search, cute_flash_search_enabled=flash, explicit_aot=explicit_aot
        )

    # An AOT identifier is that of a tuning result as well, a flash search's included.
    for kind in ((False, False), (True, False), (True, True)):
        given = ({}, filters, timers, {**filters, **timers})
        keys = [key(*kind, **callbacks) for callbacks in given]
        assert len(set(keys)) == 4
        # What it does is not in the key.
        assert key(*kind, autotune_config_filter=lambda config: config) == keys[1]


def test_an_artifact_of_an_unnamed_flash_policy_excludes_custom_checks(monkeypatch):
    # A config filter leaves a flash search without a policy to name its check.
    search = _search(None, banks=1)
    monkeypatch.setattr(search, "cache_policy", lambda: None)
    settings = search.settings
    keys = set()
    for overrides in (
        {},
        {"autotune_baseline_accuracy_check_fn": lambda x, y: None},
        {"autotune_baseline_fn": lambda x: x},
        {"autotune_baseline_atol": 0.001},
    ):
        search.settings = settings.copy(**overrides)
        keys.add(
            _search_policy_hash(
                search, cute_flash_search_enabled=True, explicit_aot=True
            )
        )
    assert len(keys) == 4


def test_accuracy_check_preserves_clone_and_timing_partitions(monkeypatch):
    monkeypatch.delenv("HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS", raising=False)
    check = AccuracyCheck(atol=0.01, rtol=0.0)
    search = _search(check, banks=3)
    keys = []
    for search_mode, final_mode in (
        ("replay", "replay"),
        ("off", "replay"),
        ("replay", "off"),
        ("off", "off"),
    ):
        monkeypatch.setenv("HELION_AUTOTUNE_L2_FLUSH", search_mode)
        monkeypatch.setenv("HELION_AUTOTUNE_FINAL_L2_FLUSH", final_mode)
        keys.append(_search_policy_hash(search, cute_flash_search_enabled=False))
    assert len(set(keys)) == 4
    search.final_selection = FinalSelectionConfig(rounds=6)
    assert _search_policy_hash(search, cute_flash_search_enabled=False) not in keys

    # The clone version protects one-bank searches even without AccuracyCheck.
    # Both policies must miss the old entry, which could be unchecked.
    baseline = _search(None, banks=1)
    legacy = hashlib.sha256(b"helion.input_clone.v6\0").hexdigest()

    def expected(policy):
        return hashlib.sha256(
            b"helion.input_clone.v6\0helion.accuracy."
            + policy
            + b".v1\0"
            + legacy.encode()
        ).hexdigest()

    assert _search_policy_hash(baseline, cute_flash_search_enabled=False) == expected(
        b"default"
    )
    baseline.settings = baseline.settings.copy(
        autotune_accuracy_check=False,
        autotune_baseline_accuracy_check_fn=check,
    )
    assert _search_policy_hash(baseline, cute_flash_search_enabled=False) == expected(
        b"disabled"
    )

    baseline.settings = baseline.settings.copy(
        autotune_accuracy_check=True,
        autotune_baseline_accuracy_check_fn=lambda actual, reference: None,
    )
    assert _search_policy_hash(baseline, cute_flash_search_enabled=False) != expected(
        b"default"
    )
