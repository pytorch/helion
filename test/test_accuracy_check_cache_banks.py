from __future__ import annotations

import functools
import hashlib
import sys

import pytest
import torch

from helion.autotuner.accuracy import AccuracyCheck
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.callbacks import callback_policy
from helion.autotuner.callbacks import copy_callback_state
from helion.autotuner.effort_profile import FinalSelectionConfig
from helion.autotuner.local_cache import _search_policy
from helion.autotuner.local_cache import _search_policy_hash
from helion.autotuner.pattern_search import PatternSearch
from helion.runtime.config import Config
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

    def keep(n):
        return lambda config: config if config["num_warps"] == n else None

    def timer(n):
        return lambda *args, scale=n: [float(scale)]

    def policy(kind, warps, scale):
        return key(
            *kind,
            autotune_config_filter=keep(warps),
            autotune_benchmark_fn=timer(scale),
        )

    # An AOT identifier is that of a tuning result as well, a flash search's included.
    for kind in ((False, False), (True, False), (True, True)):
        given = ({}, filters, timers, {**filters, **timers})
        keys = [key(*kind, **callbacks) for callbacks in given]
        assert len(set(keys)) == 4
        assert key(*kind, autotune_config_filter=lambda config: config) != keys[1]
        assert policy(kind, 2, 1) == policy(kind, 2, 1)
        assert len({policy(kind, n, s) for n in (2, 4) for s in (1, 2)}) == 4


def test_callback_keys_preserve_defaults_and_container_types():
    def choose(config, allowed):
        return config if config["num_warps"] in allowed else None

    def key(allowed):
        search = _search(None, banks=1)
        search.settings.autotune_config_filter = functools.partial(
            choose, allowed=allowed
        )
        return _search_policy_hash(search, cute_flash_search_enabled=False)

    assert key([2]) == key([2])
    assert len({key([2]), key((2,)), key([4])}) == 3
    shared = [2]
    assert key((shared, shared)) != key(([2], [2]))


def test_callback_can_read_a_config_and_construct_another():
    template = Config(num_warps=4, block_sizes=[16])

    def rewrite(c, best=template):
        return Config(num_warps=best["num_warps"], block_sizes=best.block_sizes)

    digest, snapshot = callback_policy(rewrite, capture=True)
    assert digest is not None and digest == callback_policy(snapshot)[0]
    template.block_sizes[0] = 32
    assert callback_policy(rewrite)[0] != digest
    assert snapshot(None) == Config(num_warps=4, block_sizes=[16])
    assert rewrite(None) == template


def test_callback_tracks_helper_metadata():
    def helper():
        pass

    def key(x):
        return helper.__annotations__["n"], helper.__doc__, helper.__module__

    helper.__annotations__ = {"n": 2}
    helper.__doc__ = "original"
    helper.__module__ = "renamed"
    digest, snapshot = callback_policy(key, capture=True)
    assert digest is not None and callback_policy(snapshot)[0] == digest
    helper.__annotations__["n"] = 3
    other = callback_policy(key)[0]
    helper.__doc__ = "edited"
    assert len({digest, other, callback_policy(key)[0]}) == 3
    assert copy_callback_state(snapshot)(None) == (2, "original", "renamed")
    assert key(None) == (3, "edited", "renamed")


@pytest.mark.skipif(sys.version_info < (3, 14), reason="needs lazy annotations")
def test_callback_fingerprinting_never_evaluates_lazy_annotations():
    calls = []

    def helper():
        pass

    def annotate(requested_format):
        calls.append(requested_format)
        return {"n": 2}

    helper.__annotate__ = annotate

    def key(x):
        return helper.__annotations__["n"]

    digest, original = callback_policy(key, capture=True)
    assert digest is None and original is key and not calls
    assert original(None) == 2 and calls


def test_opaque_callback_warns_once(caplog):
    opaque = object()

    def keep(c):
        return c if opaque else None

    for _ in range(3):
        assert callback_policy((keep, None))[0] is None
        assert callback_policy((lambda c: c, keep))[0] is None
    assert caplog.text.count("Cannot fingerprint autotune callback") == 1


_WARPS = 2


@pytest.mark.parametrize("nested", [False, True])
def test_callback_key_tracks_a_runtime_global(monkeypatch, nested):
    def keep(config):
        return config if config["num_warps"] == _WARPS else None

    def nested_only(config):
        return config if all(b <= _WARPS for b in config.block_sizes) else None

    def key(n):
        monkeypatch.setitem(globals(), "_WARPS", n)
        search = _search(None, banks=1)
        search.settings.autotune_config_filter = nested_only if nested else keep
        search.settings.autotune_benchmark_fn = lambda *args: [torch.pi]
        return _search_policy_hash(search, cute_flash_search_enabled=False)

    first = key(2)
    assert first != key(4)
    assert first == key(2)


def test_callback_aliases_span_both_functions():
    def pair(shared):
        accepted = []
        timed = accepted if shared else []

        def keep(config):
            accepted.append(config)
            return config

        return keep, lambda *args: [len(timed)]

    def digest(shared):
        search = _search(None, banks=1)
        (
            search.settings.autotune_config_filter,
            search.settings.autotune_benchmark_fn,
        ) = pair(shared)
        return _search_policy_hash(search, cute_flash_search_enabled=False)

    assert digest(True) == digest(True) != digest(False)
    for shared in (True, False):
        callbacks = pair(shared)
        digest_before, (keep, timer) = callback_policy(callbacks, capture=True)
        assert digest_before is not None
        assert digest_before == callback_policy((keep, timer))[0]
        another = copy_callback_state((keep, timer))
        keep(2)
        assert timer() == [int(shared)]
        assert another[1]() == [0]
        assert callbacks[1]() == [0]


def test_callback_state_tracks_source_and_supports_generated_functions(tmp_path):
    path = tmp_path / "filter.py"
    source = "def keep(c): return c if c in ALLOWED else None\n"
    namespace = {"ALLOWED": {2, 4}}
    exec(compile(source, str(path), "exec"), namespace)
    fn = namespace["keep"]
    generated, copy = callback_policy(fn, capture=True)
    assert generated is not None and generated == callback_policy(fn)[0]
    namespace["ALLOWED"].remove(2)
    assert fn(2) is None and copy(2) == 2
    namespace["ALLOWED"].add(2)
    path.write_text(source)
    saved = callback_policy(fn)[0]
    path.write_text(source + "# another edit\n")
    assert len({generated, saved, callback_policy(fn)[0]}) == 3


def test_partial_keyword_dict_stays_shared_with_a_filter():
    def times(*args, value):
        return [float(value)]

    timer = functools.partial(times, value=1)
    keywords = timer.keywords

    def keep(config):
        keywords["value"] = 2
        return config

    digest, (captured, copied) = callback_policy((keep, timer), capture=True)
    assert digest is not None
    captured(1)
    assert copied() == [2.0]
    assert timer() == [1.0]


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


def test_flash_measurement_keeps_bank_accuracy_and_known_filter_with_opaque_timer(
    monkeypatch,
):
    opaque = object()
    # Flash searches with a custom timer have no automatic policy.
    monkeypatch.setattr(PatternSearch, "cache_policy", lambda self: None)

    def policy(banks=1, *, enabled=True, warps=2, atol=0.01):
        search = _search(
            AccuracyCheck(atol=atol, rtol=0.0), banks=banks, enabled=enabled
        )
        search.settings.autotune_config_filter = lambda c: (
            c if c["num_warps"] == warps else None
        )
        search.settings.autotune_benchmark_fn = lambda *args: [1.0] if opaque else []
        return _search_policy(search, cute_flash_search_enabled=True, explicit_aot=True)

    first = policy()
    assert first.winner != policy().winner
    assert first.measurement == policy().measurement
    assert first.replay_filter
    assert (
        len(
            {
                first.measurement,
                policy(banks=3).measurement,
                policy(enabled=False).measurement,
                policy(warps=4).measurement,
                policy(atol=0.1).measurement,
            }
        )
        == 5
    )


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
