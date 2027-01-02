from __future__ import annotations

import functools
import gc
import logging
import math
import operator
import os
from types import SimpleNamespace
from typing import Callable
import unittest
from unittest.mock import Mock
from unittest.mock import call
from unittest.mock import patch
import weakref

import pytest
import torch

from test._autotuner_test_utils import AutotunerTestCase
from test._autotuner_test_utils import _cute_flash_test_config_spec
from test._autotuner_test_utils import clean_final_rebenchmark_env
from test._autotuner_test_utils import without_env_var

import helion
from helion import exc
from helion._process_state import temporary_cache_directory
from helion._process_state import variable_here
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion.autotuner import LFBOPatternSearch
from helion.autotuner import PatternSearch
from helion.autotuner import base_search as base_search_module
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.benchmark_provider import _SEARCHED_CASES
from helion.autotuner.benchmark_provider import _SEARCHING_CANDIDATES
from helion.autotuner.benchmark_provider import BenchmarkResult
from helion.autotuner.benchmark_provider import IsolatedBenchmarkFailure
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import MultiShapeBenchmarkProvider
from helion.autotuner.benchmark_provider import _FaultedKernels
from helion.autotuner.benchmark_provider import _MultiShapeAutotuneArgs
from helion.autotuner.benchmark_provider import _searching_candidates
from helion.autotuner.benchmark_provider import _searching_for
from helion.autotuner.benchmark_worker import BenchmarkTimeout
from helion.autotuner.benchmark_worker import BenchmarkWorkerUnkillable
from helion.autotuner.benchmarking import MirroredBenchmarkTrace
from helion.autotuner.benchmarking import _launches_several_kernels
from helion.autotuner.benchmarking import _mirrored_bench_call_layout
from helion.autotuner.effort_profile import AutotuneEffortProfile
from helion.autotuner.llm_seeded_lfbo import LLMSeededSearch
from helion.autotuner.local_cache import LocalAutotuneCache
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.precompile_future import PrecompileFuture
import helion.language as hl
from helion.runtime.settings import Settings


@pytest.fixture(autouse=True)
def _without_rebenchmark_env():
    """The caller's rebenchmark variables (HELION_CAP_REBENCHMARK_REPEAT caps
    every repeat count) are not the tests': a test that reads one sets it."""
    with clean_final_rebenchmark_env():
        yield


def _bare_search() -> PopulationBasedSearch:
    """A search made without ``__init__``, with what ``__init__`` sets that
    a rebenchmark reads: no autotune has started, so no autotune budget
    applies (``HELION_AUTOTUNE_BUDGET_SECONDS`` in the environment sets
    one)."""
    search = PopulationBasedSearch.__new__(PopulationBasedSearch)
    search._autotune_budget_start = None
    return search


def _retime_on_host(
    readings: list[float], *, custom: bool = True, group: str | None = None
) -> list[list[float]]:
    search = _bare_search()
    search.settings = Settings(autotune_log_level=logging.CRITICAL)
    search.args = ()
    search.log = AutotuningLogger(search.settings)
    search.best_perf_so_far = 2.0
    search.benchmark_provider = SimpleNamespace(mutated_arg_indices=[])
    search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=group))
    timer = Mock(side_effect=readings)
    search.config_spec = SimpleNamespace(
        backend=SimpleNamespace(get_do_bench=lambda: timer)
    )
    if custom:
        search.settings.autotune_benchmark_fn = Mock(return_value=readings)
    members = [
        PopulationMember(lambda: None, [2.0], (), helion.Config(block_sizes=[1 << n]))
        for n in range(len(readings))
    ]
    search.rebenchmark(
        members, use_isolated=False, use_interleaved=False, confirm_suspicious=False
    )
    assert search.best_perf_so_far == min(m.perf for m in members)
    return [m.perfs for m in members]


@pytest.mark.cpu_only
@pytest.mark.parametrize("custom", [False, True])
def test_invalid_retimings_preserve_earlier_readings_and_failures(custom: bool) -> None:
    """Only positive readings and the explicit failure marker update the ranking."""
    history = _retime_on_host([0.0, -1.0, math.nan, math.inf, 1.5], custom=custom)
    assert history == [[2.0], [2.0], [2.0], [2.0, math.inf], [2.0, 1.5]]


@pytest.mark.cpu_only
def test_the_applications_filter_and_timer_run_outside_of_the_search() -> None:
    """They can call other kernels, whose configs are then no candidates of this one.  What
    the filter compiles goes to the cache of the user.  The timer launches the candidates,
    which are in the temporary directory."""
    contexts, directories = [], []

    def seen(result):
        contexts.append((_SEARCHING_CANDIDATES.get(), _SEARCHED_CASES.get()))
        directories.append(variable_here("THE_CACHE_DIR_OF_A_BACKEND"))
        return result

    search = _bare_search()
    search.settings = Settings(
        autotune_log_level=logging.CRITICAL,
        autotune_config_filter=seen,
        autotune_benchmark_fn=lambda fns, **_: seen([1.0] * len(fns)),
    )
    search.args, search.best_perf_so_far, search._faulted = (), 2.0, None
    search.log = AutotuningLogger(search.settings)
    search.benchmark_provider = SimpleNamespace(mutated_arg_indices=[])
    search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
    search._backend_admits = lambda config: True
    provider = object.__new__(LocalBenchmarkProvider)
    provider.settings = search.settings
    provider.config_spec = Mock()
    config, searched = helion.Config(block_sizes=[1]), Mock(cache=None)
    other = helion.Config(block_sizes=[2])
    with (
        temporary_cache_directory(
            "THE_CACHE_DIR_OF_A_BACKEND", "helion_a_test_"
        ) as own,
        _searching_for(searched),
        _searching_candidates(),
    ):
        assert search._apply_config_filter([config]) == ([config], [0])
        assert provider._baseline_candidate(config) is config
        search.rebenchmark(
            [PopulationMember(lambda: None, [2.0], (), c) for c in (config, other)],
            use_isolated=False,
            use_interleaved=False,
            confirm_suspicious=False,
        )
        assert _SEARCHING_CANDIDATES.get() and _SEARCHED_CASES.get() is searched
    assert contexts == [(False, None)] * 3
    assert directories == [None, None, own]


@pytest.mark.cpu_only
def test_retiming_ranks_share_which_readings_to_apply() -> None:
    """Each rank must also skip the same invalid reading when the timers disagree."""
    broadcasts = []

    def broadcast(value, process_group_name):
        assert process_group_name == "ranks"
        broadcasts.append(value)
        return broadcasts[0]

    with patch("helion.autotuner.base_search.sync_object", side_effect=broadcast):
        primary = _retime_on_host([1.0, 0.0], group="ranks")
        peer = _retime_on_host([0.0, 1.5], group="ranks")
    assert primary == peer == [[2.0, 1.0], [2.0]]


@onlyBackends(["triton", "cute"])
class TestAutotunerRebenchmark(AutotunerTestCase):
    def test_autotune_benchmark_fn(self) -> None:
        """Test that custom benchmark function is used during rebenchmarking."""
        # Track benchmark function calls
        benchmark_calls: list[tuple[int, int]] = []  # (num_fns, repeat)

        def custom_benchmark_fn(
            fns: list[Callable[[], object]], *, repeat: int, desc: str | None = None
        ) -> list[float]:
            benchmark_calls.append((len(fns), repeat))
            # Return fake timings
            return [1.0] * len(fns)

        @helion.kernel(
            autotune_benchmark_fn=custom_benchmark_fn,
            autotune_log_level=0,
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([128], device=DEVICE),
            torch.randn([128], device=DEVICE),
        )

        bound_kernel = add.bind(args)
        # Use PatternSearch which has rebenchmark method
        search = PatternSearch(bound_kernel, args)

        # Compile two configs
        config1 = search.config_gen.random_config()
        config2 = search.config_gen.random_config()
        fn1 = bound_kernel.compile_config(config1)
        fn2 = bound_kernel.compile_config(config2)

        # Create population members (flat_values not used in rebenchmark)
        member1 = PopulationMember(fn1, [1.0], (), config1)
        member2 = PopulationMember(fn2, [1.1], (), config2)

        search._prepare()
        search.best_perf_so_far = 1.0

        # Call rebenchmark directly
        search.rebenchmark([member1, member2])

        # Verify custom benchmark function was called
        self.assertGreater(
            len(benchmark_calls), 0, "Custom benchmark function should be called"
        )
        # Should have been called with 2 functions
        self.assertEqual(benchmark_calls[0][0], 2)

    def test_rebenchmark_clears_jit_fast_path_caches(self) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.args = ()
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 100.0
        search.benchmark_provider = SimpleNamespace(mutated_arg_indices=[])
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        search.config_spec = SimpleNamespace(backend=None)
        events: list[str] = []

        class FakeJITFunction:
            def __init__(self, name: str) -> None:
                self.name = name

            def clear_fast_path_caches(self) -> None:
                events.append(f"clear {self.name}")

        def generated_kernel_a() -> None:
            events.append("run a")

        def generated_kernel_b() -> None:
            events.append("run b")

        globals_key_a = f"_helion_{generated_kernel_a.__name__}"
        globals_key_b = f"_helion_{generated_kernel_b.__name__}"
        generated_kernel_a.__globals__[globals_key_a] = FakeJITFunction("a")
        generated_kernel_b.__globals__[globals_key_b] = FakeJITFunction("b")

        def custom_benchmark_fn(
            fns: list[Callable[[], object]], *, repeat: int, desc: str | None = None
        ) -> list[float]:
            for _ in range(2):
                for fn in fns:
                    fn()
            return [100.0, 101.0]

        search.settings.autotune_benchmark_fn = custom_benchmark_fn
        member_a = PopulationMember(generated_kernel_a, [100.0], [], helion.Config())
        member_b = PopulationMember(generated_kernel_b, [101.0], [], helion.Config())
        try:
            search.rebenchmark([member_a, member_b])
        finally:
            del generated_kernel_a.__globals__[globals_key_a]
            del generated_kernel_b.__globals__[globals_key_b]

        self.assertEqual(
            events,
            [
                "run a",
                "clear a",
                "run b",
                "clear b",
                "run a",
                "clear a",
                "run b",
                "clear b",
                "clear a",
                "clear b",
            ],
        )

    @pytest.mark.cpu_only
    def test_rebenchmark_callables_keep_the_members_launch_counts(self) -> None:
        # The timers replay a call that launches several kernels as a CUDA
        # graph (``_launches_several_kernels`` reads the host function's
        # ``_helion_cute_launches``), so the re-timings' callables carry the
        # launch counts of the members they run, and nothing else. A member
        # callable from user code can have no ``__dict__`` (the external
        # autotuner's ``compile_fn`` may return a builtin such as
        # ``operator.add``) or one holding ``functools.wraps``' ``__wrapped__``.
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.args = (2, 3)
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 100.0
        search.benchmark_provider = SimpleNamespace(mutated_arg_indices=[])
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        search.config_spec = SimpleNamespace(backend=None)

        def two_launch_host(a: int, b: int) -> None:
            pass

        def one_launch_host(a: int, b: int) -> None:
            pass

        two_launch_host._helion_cute_launches = 2  # pyrefly: ignore [missing-attribute]
        one_launch_host._helion_cute_kernels = (object(),)  # pyrefly: ignore [missing-attribute]

        # takes the host's attributes, its launch count among them, and a
        # ``__wrapped__`` that leads ``inspect.signature`` to the host
        @functools.wraps(two_launch_host)
        def decorated_host(a: int, b: int) -> int:
            return a * b

        timed: list[Callable[[], object]] = []
        outputs: list[object] = []

        def custom_benchmark_fn(
            fns: list[Callable[[], object]], *, repeat: int, desc: str | None = None
        ) -> list[float]:
            timed.extend(fns)
            outputs.extend(fn() for fn in fns)
            return [100.0, 101.0, 102.0, 103.0]

        search.settings.autotune_benchmark_fn = custom_benchmark_fn
        search.rebenchmark(
            [
                PopulationMember(two_launch_host, [100.0], [], helion.Config()),
                PopulationMember(one_launch_host, [101.0], [], helion.Config()),
                PopulationMember(operator.add, [102.0], [], helion.Config()),
                PopulationMember(decorated_host, [103.0], [], helion.Config()),
            ]
        )
        self.assertEqual(outputs, [None, None, 5, 6])
        self.assertEqual(
            [_launches_several_kernels(fn) for fn in timed], [True, False, False, True]
        )
        # only the count is carried, not the decorated member's ``__wrapped__``
        self.assertIs(decorated_host.__wrapped__, two_launch_host)  # pyrefly: ignore [missing-attribute]
        self.assertFalse(any(hasattr(fn, "__wrapped__") for fn in timed))

    def test_rebenchmark_bounds_interleaved_wall_clock(self) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.args = ()
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 100.0
        search.benchmark_provider = SimpleNamespace(mutated_arg_indices=[])
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        bench_calls: list[dict[str, object]] = []

        def fake_interleaved_bench(
            fns: list[Callable[[], object]],
            *,
            repeat: int,
            desc: str | None = None,
            max_total_ms: float | None = None,
        ) -> list[float]:
            bench_calls.append({"repeat": repeat, "max_total_ms": max_total_ms})
            return [100.0] * len(fns)

        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(
                get_interleaved_bench=lambda: fake_interleaved_bench
            )
        )
        member_a = PopulationMember(lambda: None, [100.0], [], helion.Config())
        member_b = PopulationMember(lambda: None, [101.0], [], helion.Config())
        search.rebenchmark(
            [member_a, member_b],
            target_ms=5000.0,
            use_isolated=False,
            confirm_suspicious=False,
            use_interleaved=True,
        )

        self.assertEqual(len(bench_calls), 1)
        # The wall-clock budget preserves the sequential-window budget the
        # interleaved shootout replaced: target_ms per candidate.
        self.assertEqual(bench_calls[0]["max_total_ms"], 10000.0)

    def test_final_rebenchmark_can_restore_earlier_stable_best(self) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 9.0

        stable_config = helion.Config(num_warps=4)
        noisy_config = helion.Config(num_warps=8)
        stable = PopulationMember(lambda: None, [10.0], (), stable_config, status="ok")
        noisy = PopulationMember(lambda: None, [9.0], (), noisy_config, status="ok")
        search._benchmarked_members = {
            stable_config: stable,
            noisy_config: noisy,
        }
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.population = [noisy]

        def fake_rebenchmark(
            members: list[PopulationMember],
            *,
            desc: str = "Rebenchmarking",
            target_ms: float = 200.0,
            use_isolated: bool = True,
            confirm_suspicious: bool = True,
            use_interleaved: bool = True,
            candidate_private_args: bool = False,
        ) -> None:
            self.assertIn("Final verification", desc)
            self.assertEqual(target_ms, 5000.0)
            self.assertFalse(use_isolated)
            self.assertFalse(confirm_suspicious)
            self.assertTrue(use_interleaved)
            self.assertFalse(candidate_private_args)
            for member in members:
                member.perfs.append(10.0 if member is stable else 12.0)

        with (
            clean_final_rebenchmark_env(),
            patch.object(search, "rebenchmark", side_effect=fake_rebenchmark),
        ):
            self.assertIs(search.final_rebenchmark_best(noisy), stable)

    def test_finalize_keeps_measured_best_when_worker_is_unkillable(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        best = PopulationMember(
            lambda: None, [9.0], (), helion.Config(num_warps=4), status="ok"
        )
        other = PopulationMember(
            lambda: None, [11.0], (), helion.Config(num_warps=8), status="ok"
        )
        search.population = [other, best]
        search._fallback_excluded_configs = set()

        with patch.object(
            search,
            "final_rebenchmark_best",
            side_effect=BenchmarkWorkerUnkillable("worker remained alive"),
        ):
            self.assertEqual(search._finalize(), best.config)
        self.assertIs(search.best, best)

    def test_finalize_drops_the_candidate_whose_worker_could_not_be_reaped(
        self,
    ) -> None:
        """The config under verification when the worker hung may be the one
        that hung it: the fallback skips it, and raises when nothing is left."""
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        best = PopulationMember(
            lambda: None, [9.0], (), helion.Config(num_warps=4), status="ok"
        )
        other = PopulationMember(
            lambda: None, [11.0], (), helion.Config(num_warps=8), status="ok"
        )
        search.population = [other, best]
        search._fallback_excluded_configs = set()
        error = BenchmarkWorkerUnkillable("worker remained alive")
        error.fn_index = 1
        search._record_unkillable([other, best], error)
        self.assertEqual(search._fallback_excluded_configs, {best.config})

        with patch.object(search, "final_rebenchmark_best", side_effect=error):
            self.assertEqual(search._finalize(), other.config)
        self.assertIs(search.best, other)

        search._record_unkillable([other, best], BenchmarkWorkerUnkillable("x"))
        self.assertEqual(search._fallback_excluded_configs, {best.config})
        search._fallback_excluded_configs.add(other.config)
        with (
            patch.object(search, "final_rebenchmark_best", side_effect=error),
            self.assertRaises(BenchmarkWorkerUnkillable),
        ):
            search._finalize()

    def test_autotune_keeps_selected_config_when_worker_cleanup_is_unkillable(
        self,
    ) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.kernel = Mock()
        search.kernel.format_kernel_decorator.return_value = "@helion.kernel(...)"
        search.kernel.get_cached_path.return_value = None
        search.args = ()
        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(
                collapses_generated_source_aliases=lambda config_spec: False
            )
        )
        search._autotune_metrics = AutotuneMetrics()
        search._search_space_tracker = None
        search.benchmark_provider = Mock()
        search.benchmark_provider.cleanup.side_effect = BenchmarkWorkerUnkillable(
            "worker remained alive"
        )
        search._fallback_excluded_configs = set()
        selected = helion.Config(num_warps=4)

        with (
            patch.object(search, "_prepare"),
            patch.object(search, "_autotune", return_value=selected),
            patch.object(search, "_finalize_autotune_metrics"),
        ):
            self.assertEqual(search.autotune(), selected)
        search.benchmark_provider.cleanup.assert_called_once()

        # ... unless the selected config is the one whose worker hung
        search._fallback_excluded_configs = {selected}
        with (
            patch.object(search, "_prepare"),
            patch.object(search, "_autotune", return_value=selected),
            patch.object(search, "_finalize_autotune_metrics"),
            self.assertRaises(BenchmarkWorkerUnkillable),
        ):
            search.autotune()

    def test_final_rebenchmark_rejects_all_failed_finalists(self) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 9.0
        search.config_spec = SimpleNamespace(backend_name="cute")

        config_a = helion.Config(num_warps=4)
        config_b = helion.Config(num_warps=8)
        member_a = PopulationMember(lambda: None, [10.0], (), config_a, status="ok")
        member_b = PopulationMember(lambda: None, [9.0], (), config_b, status="ok")
        search._benchmarked_members = {
            config_a: member_a,
            config_b: member_b,
        }
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.population = [member_b]

        def fail_rebenchmark(members, **_kwargs):
            for member in members:
                member.perfs[:] = [float("inf")]
                member.status = "timeout"

        with (
            clean_final_rebenchmark_env(),
            patch.object(search, "rebenchmark", side_effect=fail_rebenchmark),
            self.assertRaises(exc.NoConfigFound),
        ):
            search.final_rebenchmark_best(member_b)

    def test_final_rebenchmark_replaces_invalid_best_with_only_live_candidate(
        self,
    ) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 10.0
        search.config_spec = SimpleNamespace(backend_name="cute")

        invalid_config = helion.Config(num_warps=8)
        live_config = helion.Config(num_warps=4)
        invalid = PopulationMember(
            lambda: None,
            [float("inf")],
            (),
            invalid_config,
            status="timeout",
        )
        live = PopulationMember(lambda: None, [10.0], (), live_config, status="ok")
        search._benchmarked_members = {live_config: live}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.population = [invalid]

        with (
            clean_final_rebenchmark_env(),
            patch.object(
                search,
                "_autotune_budget_exceeded_across_ranks",
                return_value=False,
            ) as budget_exceeded,
            patch.object(search, "rebenchmark") as rebenchmark,
        ):
            self.assertIs(search.final_rebenchmark_best(invalid), live)

        budget_exceeded.assert_called_once_with()
        rebenchmark.assert_not_called()

    def test_final_rebenchmark_target_ms_env_is_bounded(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)

        with clean_final_rebenchmark_env(
            HELION_AUTOTUNE_FINAL_REBENCHMARK_TARGET_MS="50"
        ):
            self.assertEqual(search._final_rebenchmark_target_ms(), 200.0)
        with clean_final_rebenchmark_env(
            HELION_AUTOTUNE_FINAL_REBENCHMARK_TARGET_MS="1500"
        ):
            self.assertEqual(search._final_rebenchmark_target_ms(), 1500.0)
        with clean_final_rebenchmark_env(
            HELION_AUTOTUNE_FINAL_REBENCHMARK_TARGET_MS="1e308"
        ):
            self.assertEqual(search._final_rebenchmark_target_ms(), 60000.0)
        with clean_final_rebenchmark_env(
            HELION_AUTOTUNE_FINAL_REBENCHMARK_TARGET_MS="inf"
        ):
            self.assertEqual(search._final_rebenchmark_target_ms(), 5000.0)
        with clean_final_rebenchmark_env(
            HELION_AUTOTUNE_FINAL_REBENCHMARK_TARGET_MS="nan"
        ):
            self.assertEqual(search._final_rebenchmark_target_ms(), 5000.0)

    def test_final_rebenchmark_pinned_tolerance_env(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)

        with clean_final_rebenchmark_env():
            self.assertEqual(search._final_rebenchmark_pinned_tolerance(), 0.0)
        with clean_final_rebenchmark_env(
            HELION_AUTOTUNE_FINAL_REBENCHMARK_PINNED_TOLERANCE="0.02"
        ):
            self.assertEqual(search._final_rebenchmark_pinned_tolerance(), 0.02)
        with clean_final_rebenchmark_env(
            HELION_AUTOTUNE_FINAL_REBENCHMARK_PINNED_TOLERANCE="-1"
        ):
            self.assertEqual(search._final_rebenchmark_pinned_tolerance(), 0.0)

    def test_final_rebenchmark_top_k_default_scoped_to_cute(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)

        with clean_final_rebenchmark_env():
            # The larger finalist set is scoped to cute; other backends use the
            # cheaper default so autotune wall-time is not inflated.
            search.config_spec = SimpleNamespace(backend_name="cute")
            self.assertEqual(search._final_rebenchmark_top_k(), 32)
            search.config_spec = SimpleNamespace(backend_name="triton")
            self.assertEqual(search._final_rebenchmark_top_k(), 8)
            search.config_spec = SimpleNamespace(backend_name="pallas")
            self.assertEqual(search._final_rebenchmark_top_k(), 8)

        # An explicit env override wins regardless of backend.
        with clean_final_rebenchmark_env(HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K="2"):
            search.config_spec = SimpleNamespace(backend_name="cute")
            self.assertEqual(search._final_rebenchmark_top_k(), 2)

    def test_final_rebenchmark_prefers_faster_generated_config_by_default(
        self,
    ) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 9.0

        pinned_config = helion.Config(num_warps=4)
        noisy_config = helion.Config(num_warps=8)
        pinned = PopulationMember(lambda: None, [10.0], (), pinned_config, status="ok")
        noisy = PopulationMember(lambda: None, [9.0], (), noisy_config, status="ok")
        search._benchmarked_members = {
            pinned_config: pinned,
            noisy_config: noisy,
        }
        search._pinned_finalist_configs = {pinned_config}
        search._pinned_finalist_members = {pinned_config: pinned}
        search.population = [noisy]

        def fake_rebenchmark(
            members: list[PopulationMember],
            *,
            desc: str = "Rebenchmarking",
            target_ms: float = 200.0,
            use_isolated: bool = True,
            confirm_suspicious: bool = True,
            use_interleaved: bool = True,
            candidate_private_args: bool = False,
        ) -> None:
            self.assertFalse(candidate_private_args)
            for member in members:
                member.perfs.append(10.04 if member is pinned else 10.0)

        with (
            clean_final_rebenchmark_env(),
            patch.object(search, "rebenchmark", side_effect=fake_rebenchmark),
        ):
            self.assertIs(search.final_rebenchmark_best(noisy), noisy)

    def test_final_rebenchmark_can_prefer_near_tied_pinned_config(self) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 9.0

        pinned_config = helion.Config(num_warps=4)
        noisy_config = helion.Config(num_warps=8)
        pinned = PopulationMember(lambda: None, [10.0], (), pinned_config, status="ok")
        noisy = PopulationMember(lambda: None, [9.0], (), noisy_config, status="ok")
        search._benchmarked_members = {
            pinned_config: pinned,
            noisy_config: noisy,
        }
        search._pinned_finalist_configs = {pinned_config}
        search._pinned_finalist_members = {pinned_config: pinned}
        search.population = [noisy]

        def fake_rebenchmark(
            members: list[PopulationMember],
            *,
            desc: str = "Rebenchmarking",
            target_ms: float = 200.0,
            use_isolated: bool = True,
            confirm_suspicious: bool = True,
            use_interleaved: bool = True,
            candidate_private_args: bool = False,
        ) -> None:
            self.assertFalse(candidate_private_args)
            for member in members:
                member.perfs.append(10.04 if member is pinned else 10.0)

        with (
            clean_final_rebenchmark_env(
                HELION_AUTOTUNE_FINAL_REBENCHMARK_PINNED_TOLERANCE="0.005"
            ),
            patch.object(search, "rebenchmark", side_effect=fake_rebenchmark),
        ):
            self.assertIs(search.final_rebenchmark_best(noisy), pinned)

    def test_final_rebenchmark_isolated_env(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)

        with clean_final_rebenchmark_env():
            self.assertFalse(search._final_rebenchmark_use_isolated())
        with clean_final_rebenchmark_env(
            HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED="1"
        ):
            self.assertTrue(search._final_rebenchmark_use_isolated())
        with clean_final_rebenchmark_env(
            HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED="maybe"
        ):
            self.assertFalse(search._final_rebenchmark_use_isolated())

    def test_final_rebenchmark_isolated_env_keeps_suspicious_confirmation(
        self,
    ) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 9.0

        config_a = helion.Config(num_warps=4)
        config_b = helion.Config(num_warps=8)
        member_a = PopulationMember(lambda: None, [10.0], (), config_a, status="ok")
        member_b = PopulationMember(lambda: None, [9.0], (), config_b, status="ok")
        search._benchmarked_members = {
            config_a: member_a,
            config_b: member_b,
        }
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.population = [member_b]

        def fake_rebenchmark(
            members: list[PopulationMember],
            *,
            desc: str = "Rebenchmarking",
            target_ms: float = 200.0,
            use_isolated: bool = True,
            confirm_suspicious: bool = True,
            use_interleaved: bool = True,
            candidate_private_args: bool = False,
        ) -> None:
            self.assertIn("Final verification", desc)
            self.assertEqual(target_ms, 5000.0)
            self.assertTrue(use_isolated)
            self.assertTrue(confirm_suspicious)
            self.assertFalse(use_interleaved)
            self.assertTrue(candidate_private_args)
            for member in members:
                member.perfs.append(9.5 if member is member_a else 10.0)

        with (
            clean_final_rebenchmark_env(HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED="1"),
            patch.object(search, "rebenchmark", side_effect=fake_rebenchmark),
        ):
            self.assertIs(search.final_rebenchmark_best(member_b), member_a)

    def _spread_search(
        self,
    ) -> tuple[PopulationBasedSearch, list[PopulationMember]]:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 1.0
        members = [
            PopulationMember(
                lambda: None, [perf], (), helion.Config(num_warps=warps), status="ok"
            )
            for perf, warps in ((1.0, 1), (1.2, 2), (2.0, 4), (5.0, 8))
        ]
        search._benchmarked_members = {member.config: member for member in members}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.population = [members[0]]
        return search, members

    def test_final_rebenchmark_shortlist_is_sized_to_the_search_spread(
        self,
    ) -> None:
        search, members = self._spread_search()
        best, near, far, farther = members
        seen: list[list[PopulationMember]] = []

        def fake_rebenchmark(
            finalists: list[PopulationMember], **_kwargs: object
        ) -> None:
            seen.append(list(finalists))
            for member in finalists:
                member.perfs.append(member.perfs[0])

        with (
            clean_final_rebenchmark_env(HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED="1"),
            patch.object(search, "rebenchmark", side_effect=fake_rebenchmark),
        ):
            # 1.5x of the best search reading keeps 1.0 and 1.2; 2.0 and 5.0
            # cannot overturn the ranking and are not re-timed.
            self.assertIs(search.final_rebenchmark_best(best), best)
            self.assertEqual(seen.pop(), [best, near])
            # inf keeps the whole top_k.
            with clean_final_rebenchmark_env(
                HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED="1",
                HELION_AUTOTUNE_FINAL_REBENCHMARK_MAX_SPREAD="inf",
            ):
                search.final_rebenchmark_best(best)
            self.assertEqual(seen.pop(), [best, near, far, farther])
            # A pinned seed defends its title whatever its search reading.
            search.pin_finalist_config(farther.config)
            search._pinned_finalist_members = {farther.config: farther}
            search.final_rebenchmark_best(best)
            self.assertEqual(seen.pop(), [farther, best, near])
            # The incumbent survives too.
            search._pinned_finalist_configs = set()
            search._pinned_finalist_members = {}
            search.final_rebenchmark_best(farther)
            self.assertEqual(seen.pop(), [best, near, farther])
            # Nothing within the spread of the incumbent: no re-timing at all.
            search._benchmarked_members = {best.config: best, farther.config: farther}
            self.assertIs(search.final_rebenchmark_best(best), best)
            self.assertEqual(seen, [])

    def test_final_rebenchmark_max_spread_env(self) -> None:
        search, _members = self._spread_search()
        with clean_final_rebenchmark_env():
            self.assertEqual(search._final_rebenchmark_max_spread(), 1.5)
        with clean_final_rebenchmark_env(
            HELION_AUTOTUNE_FINAL_REBENCHMARK_MAX_SPREAD="3"
        ):
            self.assertEqual(search._final_rebenchmark_max_spread(), 3.0)
        for invalid in ("0.5", "nan", "wide"):
            with clean_final_rebenchmark_env(
                HELION_AUTOTUNE_FINAL_REBENCHMARK_MAX_SPREAD=invalid
            ):
                self.assertEqual(search._final_rebenchmark_max_spread(), 1.5)
        # The full-effort final selection does not read it.
        self.assertIn(
            "HELION_AUTOTUNE_FINAL_REBENCHMARK_MAX_SPREAD",
            base_search_module._FINAL_SELECTION_IGNORED_ENVS,
        )

    def _isolation_search(
        self,
    ) -> tuple[PopulationBasedSearch, LocalBenchmarkProvider, list[dict[str, object]]]:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 0.05
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.mutated_arg_indices = []
        # The worker measurer names its L2 regime from the backend's timer
        # (``_subprocess_benchmark_uses_wall_clock``): no backend, event timer.
        provider.config_spec = SimpleNamespace(backend=None)
        calls: list[dict[str, object]] = []

        def benchmark_isolated(
            fns: list[Callable[[], object]], **kwargs: object
        ) -> list[float]:
            calls.append({"count": len(fns), **kwargs})
            return [0.04 for _ in fns]

        provider.benchmark_isolated = benchmark_isolated  # pyrefly: ignore[bad-assignment]
        provider.release_private_argument_copies = Mock()  # pyrefly: ignore[bad-assignment]
        search.benchmark_provider = provider
        return search, provider, calls

    def test_isolated_final_rebenchmark_times_finalists_in_one_worker(self) -> None:
        # Candidate-private isolation reads private argument copies in the
        # long-lived worker (one steady window per finalist, the regime of
        # the full-effort final selection) instead of spawning a process per
        # finalist; the copies are released once the batch is done.
        search, provider, calls = self._isolation_search()
        members = [
            PopulationMember(lambda: None, [0.05], (), helion.Config(num_warps=4)),
            PopulationMember(lambda: None, [0.06], (), helion.Config(num_warps=8)),
        ]
        with (
            patch.object(
                LocalBenchmarkProvider,
                "steady_window_benchmark_available",
                return_value=True,
            ),
            patch.object(
                LocalBenchmarkProvider,
                "private_argument_copies_affordable",
                return_value=True,
            ) as affordable,
        ):
            search.rebenchmark(
                members,
                desc="Final verification top 2 configs",
                target_ms=1000.0,
                use_isolated=True,
                confirm_suspicious=False,
                use_interleaved=False,
                candidate_private_args=True,
            )
        affordable.assert_called_once_with(2)
        self.assertEqual([call_["count"] for call_ in calls], [1, 1])
        self.assertEqual([call_["args_slots"] for call_ in calls], [[0], [1]])
        self.assertEqual([call_["rep"] for call_ in calls], [1000, 1000])
        self.assertEqual([call_["warmup"] for call_ in calls], [1, 1])
        self.assertTrue(all("fresh_process" not in call_ for call_ in calls))
        self.assertTrue(
            all(call_["desc"] == "Final verification top 2 configs" for call_ in calls)
        )
        self.assertTrue(all(call_["timeout"] >= 30.0 for call_ in calls))  # pyrefly: ignore[unsupported-operation]
        self.assertEqual([member.perf for member in members], [0.04, 0.04])
        provider.release_private_argument_copies.assert_called_once_with()  # pyrefly: ignore[missing-attribute]

    def test_isolated_final_rebenchmark_spawns_fresh_processes_when_copies_do_not_fit(
        self,
    ) -> None:
        search, provider, calls = self._isolation_search()
        members = [
            PopulationMember(lambda: None, [0.05], (), helion.Config(num_warps=4)),
            PopulationMember(lambda: None, [0.06], (), helion.Config(num_warps=8)),
        ]
        with (
            patch.object(
                LocalBenchmarkProvider,
                "steady_window_benchmark_available",
                return_value=True,
            ),
            patch.object(
                LocalBenchmarkProvider,
                "private_argument_copies_affordable",
                return_value=False,
            ),
        ):
            search.rebenchmark(
                members,
                target_ms=1000.0,
                use_isolated=True,
                confirm_suspicious=False,
                use_interleaved=False,
                candidate_private_args=True,
            )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["count"], 2)
        self.assertTrue(calls[0]["fresh_process"])
        self.assertNotIn("args_slots", calls[0])
        provider.release_private_argument_copies.assert_not_called()  # pyrefly: ignore[missing-attribute]

    def test_isolated_final_rebenchmark_falls_back_when_worker_becomes_unloadable(
        self,
    ) -> None:
        # A wrapper the worker cannot load disables it mid-batch: the batch
        # reports no isolated timings so every finalist is timed in-process.
        search, provider, calls = self._isolation_search()
        members = [
            PopulationMember(lambda: None, [0.05], (), helion.Config(num_warps=4)),
            PopulationMember(lambda: None, [0.06], (), helion.Config(num_warps=8)),
        ]
        with (
            patch.object(
                LocalBenchmarkProvider,
                "steady_window_benchmark_available",
                side_effect=[True, False],
            ),
            patch.object(
                LocalBenchmarkProvider,
                "private_argument_copies_affordable",
                return_value=True,
            ),
        ):
            self.assertIsNone(
                search._isolated_rebenchmark_results(
                    members, rep=1000, desc="d", candidate_private_args=True
                )
            )
        self.assertEqual(len(calls), 1)
        provider.release_private_argument_copies.assert_called_once_with()  # pyrefly: ignore[missing-attribute]

    def test_rebenchmark_repeat_for_target_ms(self) -> None:
        self.assertEqual(PopulationBasedSearch._repeat_for_target_ms(200.0, 100.0), 3)
        self.assertEqual(
            PopulationBasedSearch._repeat_for_target_ms(1000.0, 0.05), 20000
        )
        self.assertEqual(
            PopulationBasedSearch._repeat_for_target_ms(1e308, 1e-308), 20_000
        )

    def test_mirrored_rebenchmark_attests_batched_call_sizing(self) -> None:
        search = _bare_search()
        search.settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_progress_bar=False,
        )
        search.args = ()
        search.log = AutotuningLogger(search.settings)
        search.best_perf_so_far = 20.0
        search.benchmark_provider = SimpleNamespace(mutated_arg_indices=[])
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        search._apply_rebenchmark_timings = Mock()
        members = [
            PopulationMember(lambda: None, [40.0], (), helion.Config(block_sizes=[1])),
            PopulationMember(lambda: None, [20.0], (), helion.Config(block_sizes=[2])),
        ]
        repeats: list[int] = []

        def mirrored_bench(_fns, *, repeat, desc=None, after_call=None):
            repeats.append(repeat)
            self.assertIsNone(desc)
            self.assertIsNotNone(after_call)
            sweep_count, calls_per_sample, total_calls = _mirrored_bench_call_layout(
                repeat
            )
            return MirroredBenchmarkTrace(
                orders=[[0, 1], [1, 0]] * (sweep_count // 2),
                elapsed_ms=[[40.0, 20.0], [20.0, 40.0]] * (sweep_count // 2),
                medians_ms=[40.0, 20.0],
                sweep_count=sweep_count,
                calls_per_sample=calls_per_sample,
                total_calls=total_calls,
            )

        with (
            clean_final_rebenchmark_env(),
            patch(
                "helion.autotuner.base_search.mirrored_bench_generic",
                side_effect=mirrored_bench,
            ),
            patch(
                "helion.autotuner.base_search.sync_object",
                side_effect=lambda value, **_kwargs: value,
            ),
            patch("helion.autotuner.base_search.clear_jit_fast_path_caches"),
        ):
            trace = search.mirrored_rebenchmark(
                members,
                desc="Terminal coordinate refinement",
                target_ms=200.0,
            )
            confirmation_trace = search.mirrored_rebenchmark(
                members,
                desc="Terminal coordinate refinement: confirming",
                target_ms=5000.0,
            )

        self.assertEqual(repeats, [6, 126])
        self.assertEqual(trace.target_ms, 200.0)
        self.assertEqual(trace.repeat_reference_perf_ms, 40.0)
        self.assertEqual(trace.sweep_count, 6)
        self.assertEqual(trace.calls_per_sample, 1)
        self.assertEqual(trace.total_calls, 6)
        self.assertEqual(confirmation_trace.target_ms, 5000.0)
        self.assertEqual(confirmation_trace.repeat_reference_perf_ms, 40.0)
        self.assertEqual(confirmation_trace.sweep_count, 64)
        self.assertEqual(confirmation_trace.calls_per_sample, 2)
        self.assertEqual(confirmation_trace.total_calls, 128)
        self.assertEqual(
            search._apply_rebenchmark_timings.call_args_list,
            [call(members, [40.0, 20.0]), call(members, [40.0, 20.0])],
        )
        metric = LFBOPatternSearch._flash_terminal_trace_metric(
            ["config-a", "config-b"],
            trace,
        )
        self.assertEqual(metric["target_ms"], 200.0)
        self.assertEqual(metric["repeat_reference_perf_ms"], 40.0)
        self.assertEqual(metric["sweep_count"], 6)
        self.assertEqual(metric["calls_per_sample"], 1)
        self.assertEqual(metric["total_calls"], 6)
        self.assertEqual(len(metric["elapsed_ms"]), 6)
        self.assertNotIn("sweeps", metric)

    def test_isolated_rebenchmark_rep_ms_is_timeout_bounded(self) -> None:
        self.assertEqual(PopulationBasedSearch._isolated_rep_ms(1000.0, 30), 1000)
        self.assertEqual(PopulationBasedSearch._isolated_rep_ms(60000.0, 30), 15000)
        with patch.dict(os.environ, {"HELION_CAP_REBENCHMARK_REPEAT": "50"}):
            self.assertEqual(PopulationBasedSearch._isolated_rep_ms(1000.0, 30), 50)

    def test_steady_rebenchmark_rep_ms_honors_cap(self) -> None:
        self.assertEqual(PopulationBasedSearch._steady_rebenchmark_rep_ms(1000.0), 1000)
        with patch.dict(os.environ, {"HELION_CAP_REBENCHMARK_REPEAT": "50"}):
            self.assertEqual(
                PopulationBasedSearch._steady_rebenchmark_rep_ms(1000.0), 50
            )

    def test_rebenchmark_repeat_ignores_global_optimistic_outlier(self) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        repeats: list[int] = []

        def custom_benchmark_fn(
            fns: list[Callable[[], object]], *, repeat: int, desc: str | None = None
        ) -> list[float]:
            repeats.append(repeat)
            return [50.0 for _ in fns]

        search = _bare_search()
        search.settings = settings
        search.settings.autotune_benchmark_fn = custom_benchmark_fn
        search.args = ()
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 0.001
        search.benchmark_provider = SimpleNamespace(mutated_arg_indices=[])
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        search.config_spec = SimpleNamespace(backend=None)
        member_a = PopulationMember(lambda: None, [50.0], (), helion.Config())
        member_b = PopulationMember(lambda: None, [51.0], (), helion.Config())

        search.rebenchmark([member_a, member_b], target_ms=1000.0)

        self.assertEqual(repeats, [19])

    def test_final_rebenchmark_can_skip_suspicious_confirmation(self) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0.9,
        )
        search = _bare_search()
        search.settings = settings
        search.args = ()
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 100.0
        search.benchmark_provider = SimpleNamespace(
            mutated_arg_indices=[],
            benchmark_isolated=Mock(side_effect=AssertionError("unexpected isolated")),
        )
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        search.config_spec = SimpleNamespace(backend=None)

        def custom_benchmark_fn(
            fns: list[Callable[[], object]], *, repeat: int, desc: str | None = None
        ) -> list[float]:
            return [50.0 for _ in fns]

        search.settings.autotune_benchmark_fn = custom_benchmark_fn
        member_a = PopulationMember(lambda: None, [100.0], (), helion.Config())
        member_b = PopulationMember(lambda: None, [101.0], (), helion.Config())

        search.rebenchmark(
            [member_a, member_b],
            target_ms=1000.0,
            use_isolated=False,
            confirm_suspicious=False,
        )

        self.assertEqual(member_a.perfs, [100.0, 50.0])
        self.assertEqual(member_b.perfs, [101.0, 50.0])

    def test_rebenchmark_can_use_steady_backend_timer(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.args = ()
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 100.0
        search.benchmark_provider = SimpleNamespace(mutated_arg_indices=[])
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        calls: list[tuple[int, int, str]] = []

        def steady_bench(
            fn: Callable[[], object],
            *,
            warmup: int,
            rep: int,
            return_mode: str,
            process_group_name: str | None = None,
        ) -> float:
            fn()
            calls.append((warmup, rep, return_mode))
            return 50.0 + len(calls)

        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(get_do_bench=lambda: steady_bench)
        )
        member_a = PopulationMember(lambda: None, [100.0], (), helion.Config())
        member_b = PopulationMember(lambda: None, [101.0], (), helion.Config())

        with patch("helion.autotuner.base_search.clear_jit_fast_path_caches") as clear:
            search.rebenchmark(
                [member_a, member_b],
                target_ms=1500.0,
                use_isolated=False,
                confirm_suspicious=False,
                use_interleaved=False,
            )

        self.assertEqual(calls, [(1000, 1500, "median"), (1000, 1500, "median")])
        self.assertEqual(member_a.perfs, [100.0, 51.0])
        self.assertEqual(member_b.perfs, [101.0, 52.0])
        self.assertEqual(clear.call_count, 2)

    def test_rebenchmark_isolates_mutated_args_when_worker_unavailable(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        original = torch.zeros(1)
        search.args = (original,)
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 100.0
        benchmark_isolated = Mock(return_value=None)
        search.benchmark_provider = SimpleNamespace(
            mutated_arg_indices=[0],
            benchmark_isolated=benchmark_isolated,
        )
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        observed_pointers: dict[str, list[int]] = {"a": [], "b": []}

        def fn_a(value: torch.Tensor) -> None:
            observed_pointers["a"].append(value.data_ptr())
            value.add_(1)

        def fn_b(value: torch.Tensor) -> None:
            observed_pointers["b"].append(value.data_ptr())
            value.add_(1)

        def steady_bench(
            fn: Callable[[], object],
            *,
            warmup: int,
            rep: int,
            return_mode: str,
            process_group_name: str | None = None,
        ) -> float:
            fn()
            return 50.0

        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(get_do_bench=lambda: steady_bench)
        )
        member_a = PopulationMember(fn_a, [100.0], (), helion.Config(num_warps=4))
        member_b = PopulationMember(fn_b, [101.0], (), helion.Config(num_warps=8))

        with patch(
            "helion.autotuner.base_search._clone_args",
            side_effect=lambda args, process_group_name, idx_to_clone: tuple(
                value.clone()
                if idx_to_clone is None or index in idx_to_clone
                else value
                for index, value in enumerate(args)
            ),
        ) as clone_args:
            search.rebenchmark(
                [member_a, member_b],
                target_ms=1000.0,
                use_isolated=True,
                confirm_suspicious=False,
                use_interleaved=False,
                candidate_private_args=True,
            )

        benchmark_isolated.assert_called_once()
        self.assertTrue(benchmark_isolated.call_args.kwargs["fresh_process"])
        self.assertEqual(clone_args.call_count, 3)
        self.assertTrue(
            all(
                call.kwargs["idx_to_clone"] is None
                for call in clone_args.call_args_list
            )
        )
        self.assertNotEqual(observed_pointers["a"], observed_pointers["b"])
        self.assertNotEqual(observed_pointers["a"], [original.data_ptr()])
        self.assertNotEqual(observed_pointers["b"], [original.data_ptr()])
        self.assertTrue(torch.equal(original, torch.zeros_like(original)))

    def test_benchmark_isolated_names_the_candidate_whose_worker_hung(self) -> None:
        """A worker that cannot be reaped names the batch position of the
        candidate it ran, whether it refused to die under that candidate or at
        the fresh-process shutdown before the next one."""
        settings = Settings(autotune_log_level=logging.CRITICAL)
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = settings
        provider.log = Mock()
        provider.mutated_arg_indices = []
        provider._autotune_metrics = AutotuneMetrics()
        provider._subprocess_wrapper_unloadable = False
        provider._subprocess_benchmark_enabled = lambda: True
        provider._benchmark_worker = None
        runs: list[object] = []

        def hang_on_the_second(
            fn: object,
            *,
            warmup: int,
            rep: int,
            args_slot: int | None = None,
            timeout: float | None = None,
            l2_flush_mode: str | None = None,
        ) -> float:
            runs.append(fn)
            if len(runs) == 2:
                raise BenchmarkWorkerUnkillable("worker remained alive")
            return 1.0

        provider._run_subprocess_benchmark_job = hang_on_the_second
        fns = [object(), object(), object()]
        with self.assertRaises(BenchmarkWorkerUnkillable) as caught:
            provider.benchmark_isolated(fns, warmup=1, rep=1)
        self.assertEqual(caught.exception.fn_index, 1)
        self.assertEqual(runs, fns[:2])

        # fresh processes: the worker that ran candidate 0 refuses to die when
        # it is shut down ahead of candidate 1
        runs.clear()
        worker = Mock()
        worker.shutdown.side_effect = BenchmarkWorkerUnkillable("worker remained alive")

        def run_and_leave_a_worker(
            fn: object,
            *,
            warmup: int,
            rep: int,
            args_slot: int | None = None,
            timeout: float | None = None,
            l2_flush_mode: str | None = None,
        ) -> float:
            runs.append(fn)
            provider._benchmark_worker = worker
            return 1.0

        provider._run_subprocess_benchmark_job = run_and_leave_a_worker
        with self.assertRaises(BenchmarkWorkerUnkillable) as caught:
            provider.benchmark_isolated(fns, warmup=1, rep=1, fresh_process=True)
        self.assertEqual(caught.exception.fn_index, 0)
        self.assertEqual(runs, fns[:1])
        self.assertIsNone(provider._benchmark_worker)

    def test_rebenchmark_falls_back_when_isolated_wrapper_is_unloadable(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.settings = settings
        provider.log = Mock()
        provider.mutated_arg_indices = []
        provider._autotune_metrics = AutotuneMetrics()
        provider._subprocess_wrapper_unloadable = False
        provider._subprocess_benchmark_enabled = lambda: True
        isolated_calls = 0

        def unloadable_wrapper(
            _fn: object,
            *,
            warmup: int,
            rep: int,
            args_slot: int | None = None,
            timeout: float | None = None,
            l2_flush_mode: str | None = None,
        ) -> None:
            nonlocal isolated_calls
            isolated_calls += 1
            provider._subprocess_wrapper_unloadable = True
            return None

        provider._run_subprocess_benchmark_job = unloadable_wrapper

        search = _bare_search()
        search.settings = settings
        search.args = ()
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 100.0
        search.benchmark_provider = provider
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        in_process_calls = 0

        def steady_bench(
            fn: Callable[[], object],
            *,
            warmup: int,
            rep: int,
            return_mode: str,
            process_group_name: str | None = None,
        ) -> float:
            nonlocal in_process_calls
            fn()
            in_process_calls += 1
            return 50.0 + in_process_calls

        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(get_do_bench=lambda: steady_bench)
        )
        member_a = PopulationMember(lambda: None, [100.0], (), helion.Config())
        member_b = PopulationMember(lambda: None, [101.0], (), helion.Config())

        search.rebenchmark(
            [member_a, member_b],
            target_ms=1000.0,
            use_isolated=True,
            confirm_suspicious=False,
            use_interleaved=False,
        )

        self.assertEqual(isolated_calls, 1)
        self.assertEqual(in_process_calls, 2)
        self.assertEqual(member_a.perfs, [100.0, 51.0])
        self.assertEqual(member_b.perfs, [101.0, 52.0])

    def test_final_rebenchmark_respects_custom_benchmark_fn(
        self,
    ) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.args = ()
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 9.0
        search.benchmark_provider = SimpleNamespace(mutated_arg_indices=[])
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        calls: list[str] = []

        def fn_a() -> None:
            calls.append("a")

        def fn_b() -> None:
            calls.append("b")

        def steady_bench(
            fn: Callable[[], object],
            *,
            warmup: int,
            rep: int,
            return_mode: str,
            process_group_name: str | None = None,
        ) -> float:
            raise AssertionError("unexpected steady benchmark")

        def custom_benchmark_fn(
            fns: list[Callable[[], object]], *, repeat: int, desc: str | None = None
        ) -> list[float]:
            self.assertIn("Final verification", desc or "")
            self.assertEqual(repeat, 500)
            timings = []
            for fn in fns:
                fn()
                timings.append(9.5 if calls[-1] == "a" else 10.0)
            return timings

        settings.autotune_benchmark_fn = custom_benchmark_fn

        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(get_do_bench=lambda: steady_bench)
        )
        config_a = helion.Config(num_warps=4)
        config_b = helion.Config(num_warps=8)
        member_a = PopulationMember(fn_a, [10.0], (), config_a, status="ok")
        member_b = PopulationMember(fn_b, [9.0], (), config_b, status="ok")
        search._benchmarked_members = {
            config_a: member_a,
            config_b: member_b,
        }
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.population = [member_b]

        with (
            clean_final_rebenchmark_env(),
            without_env_var("HELION_CAP_REBENCHMARK_REPEAT"),
        ):
            self.assertIs(search.final_rebenchmark_best(member_b), member_a)

    def test_rebenchmark_uses_target_ms_for_isolated_benchmark(self) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 0.05
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        reps: list[int] = []

        def benchmark_isolated(
            fns: list[Callable[[], object]],
            *,
            warmup: int,
            rep: int,
            desc: str,
            fresh_process: bool = False,
        ) -> list[float]:
            reps.append(rep)
            return [0.05 for _ in fns]

        search.benchmark_provider = SimpleNamespace(
            benchmark_isolated=benchmark_isolated,
            mutated_arg_indices=[],
        )
        member_a = PopulationMember(lambda: None, [0.05], (), helion.Config())
        member_b = PopulationMember(lambda: None, [0.06], (), helion.Config())

        search.rebenchmark([member_a, member_b], target_ms=1000.0)

        self.assertEqual(reps, [1000])

    def test_benchmarked_member_history_is_bounded_and_deduped(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}

        config_a = helion.Config(num_warps=4)
        config_b = helion.Config(num_warps=8)
        config_c = helion.Config(num_warps=16)
        slow_a = PopulationMember(lambda: None, [10.0], (), config_a, status="ok")
        fast_a = PopulationMember(lambda: None, [8.0], (), config_a, status="ok")
        member_b = PopulationMember(lambda: None, [9.0], (), config_b, status="ok")
        member_c = PopulationMember(lambda: None, [7.0], (), config_c, status="ok")

        with clean_final_rebenchmark_env(HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K="2"):
            search._record_benchmarked_member(slow_a)
            search._record_benchmarked_member(fast_a)
            search._record_benchmarked_member(member_b)
            search._record_benchmarked_member(member_c)

        # A snapshot of the faster member for config_a is retained (deduped).
        self.assertEqual(search._benchmarked_members[config_a].perfs, fast_a.perfs)
        self.assertIsNot(search._benchmarked_members[config_a].perfs, fast_a.perfs)
        self.assertNotIn(config_b, search._benchmarked_members)
        self.assertEqual(set(search._benchmarked_members), {config_a, config_c})

    def test_cute_finalist_history_uses_latest_verified_perf(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.config_spec = SimpleNamespace(
            backend_name="cute", cute_flash_search_enabled=True
        )
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}

        initial_fast_final_slow = PopulationMember(
            lambda: None,
            [1.0, 10.0],
            [],
            helion.Config(num_warps=4),
            status="ok",
        )
        middle = PopulationMember(
            lambda: None,
            [2.0, 5.0],
            [],
            helion.Config(num_warps=8),
            status="ok",
        )
        initial_slow_final_fast = PopulationMember(
            lambda: None,
            [3.0, 0.5],
            [],
            helion.Config(num_warps=16),
            status="ok",
        )

        with clean_final_rebenchmark_env(HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K="2"):
            search._record_benchmarked_member(initial_fast_final_slow)
            search._record_benchmarked_member(middle)
            search._record_benchmarked_member(initial_slow_final_fast)

        self.assertEqual(
            set(search._benchmarked_members),
            {middle.config, initial_slow_final_fast.config},
        )

    def test_non_cute_finalist_history_keeps_low_water_perf(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.config_spec = SimpleNamespace(
            backend_name="triton", cute_flash_search_enabled=False
        )
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}

        initial_fast_final_slow = PopulationMember(
            lambda: None,
            [1.0, 10.0],
            [],
            helion.Config(num_warps=4),
            status="ok",
        )
        middle = PopulationMember(
            lambda: None,
            [2.0, 5.0],
            [],
            helion.Config(num_warps=8),
            status="ok",
        )
        initial_slow_final_fast = PopulationMember(
            lambda: None,
            [3.0, 0.5],
            [],
            helion.Config(num_warps=16),
            status="ok",
        )

        with clean_final_rebenchmark_env(HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K="2"):
            search._record_benchmarked_member(initial_fast_final_slow)
            search._record_benchmarked_member(middle)
            search._record_benchmarked_member(initial_slow_final_fast)

        self.assertEqual(
            set(search._benchmarked_members),
            {initial_fast_final_slow.config, initial_slow_final_fast.config},
        )

    def test_non_cute_rebenchmark_refreshes_retained_snapshot(self) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.config_spec = SimpleNamespace(
            backend_name="triton", cute_flash_search_enabled=False
        )
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.best_perf_so_far = 5.5
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))

        improves = PopulationMember(
            lambda: None,
            [6.0],
            [],
            helion.Config(num_warps=4),
            status="ok",
        )
        unchanged = PopulationMember(
            lambda: None,
            [5.5],
            [],
            helion.Config(num_warps=8),
            status="ok",
        )

        search.benchmark_provider = SimpleNamespace(
            benchmark_isolated=lambda fns, **kwargs: [5.0, 5.5],
            mutated_arg_indices=[],
        )

        with clean_final_rebenchmark_env(HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K="2"):
            search._record_benchmarked_member(improves)
            search._record_benchmarked_member(unchanged)
            search.rebenchmark([improves, unchanged], target_ms=200.0)

        snapshot = search._benchmarked_members[improves.config]
        self.assertEqual(snapshot.perfs, [6.0, 5.0])
        self.assertIsNot(snapshot.perfs, improves.perfs)

    def test_non_cute_history_keeps_finite_low_water_after_failed_rebenchmark(
        self,
    ) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.config_spec = SimpleNamespace(
            backend_name="triton", cute_flash_search_enabled=False
        )
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}

        member = PopulationMember(
            lambda: None,
            [5.0],
            [],
            helion.Config(num_warps=4),
            status="ok",
        )
        with clean_final_rebenchmark_env(HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K="2"):
            search._record_benchmarked_member(member)
            member.perfs.append(float("inf"))
            search._refresh_benchmarked_members_after_rebenchmark([member])

        self.assertEqual(
            search._benchmarked_members[member.config].perfs,
            [5.0, float("inf")],
        )

    def test_cute_rebenchmark_refresh_reinserts_pruned_finalist(self) -> None:
        settings = Settings(
            autotune_log_level=logging.CRITICAL,
            autotune_suspicious_rebenchmark_ratio=0,
        )
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.config_spec = SimpleNamespace(
            backend_name="cute", cute_flash_search_enabled=True
        )
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.best_perf_so_far = 1.0
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))

        initial_fast_final_slow = PopulationMember(
            lambda: None,
            [1.0],
            [],
            helion.Config(num_warps=4),
            status="ok",
        )
        middle = PopulationMember(
            lambda: None,
            [2.0],
            [],
            helion.Config(num_warps=8),
            status="ok",
        )
        initial_slow_final_fast = PopulationMember(
            lambda: None,
            [3.0],
            [],
            helion.Config(num_warps=16),
            status="ok",
        )
        members = [initial_fast_final_slow, middle, initial_slow_final_fast]

        def benchmark_isolated(
            fns: list[Callable[[], object]],
            *,
            warmup: int,
            rep: int,
            desc: str,
            fresh_process: bool = False,
        ) -> list[float]:
            self.assertEqual(len(fns), 3)
            return [10.0, 5.0, 0.5]

        search.benchmark_provider = SimpleNamespace(
            benchmark_isolated=benchmark_isolated,
            mutated_arg_indices=[],
        )

        with clean_final_rebenchmark_env(HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K="2"):
            for member in members:
                search._record_benchmarked_member(member)
            self.assertNotIn(
                initial_slow_final_fast.config, search._benchmarked_members
            )
            initial_snapshot = search._benchmarked_members[
                initial_fast_final_slow.config
            ]
            self.assertIsNot(initial_snapshot.perfs, initial_fast_final_slow.perfs)

            search.rebenchmark(members, target_ms=200.0)

        self.assertEqual(
            set(search._benchmarked_members),
            {middle.config, initial_slow_final_fast.config},
        )
        refreshed = search._benchmarked_members[initial_slow_final_fast.config]
        self.assertEqual(refreshed.perfs, [3.0, 0.5])
        self.assertIsNot(refreshed.perfs, initial_slow_final_fast.perfs)

    def test_pinned_finalist_survives_benchmarked_member_pruning(self) -> None:
        settings = Settings(autotune_log_level=logging.CRITICAL)
        search = _bare_search()
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}

        pinned_config = helion.Config(num_warps=4)
        fast_config = helion.Config(num_warps=8)
        faster_config = helion.Config(num_warps=16)
        slow_config = helion.Config(num_warps=32)
        pinned = PopulationMember(lambda: None, [10.0], (), pinned_config, status="ok")
        fast = PopulationMember(lambda: None, [8.0], (), fast_config, status="ok")
        faster = PopulationMember(lambda: None, [7.0], (), faster_config, status="ok")
        slow = PopulationMember(lambda: None, [9.0], (), slow_config, status="ok")
        search.pin_finalist_config(pinned_config)

        with clean_final_rebenchmark_env(HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K="2"):
            search._record_benchmarked_member(pinned)
            search._record_benchmarked_member(fast)
            search._record_benchmarked_member(faster)
            search._record_benchmarked_member(slow)

        # The pinned config survives pruning (kept as a snapshot in the map).
        self.assertIn(pinned_config, search._pinned_finalist_members)
        self.assertEqual(
            search._pinned_finalist_members[pinned_config].perfs, pinned.perfs
        )
        self.assertEqual(set(search._benchmarked_members), {fast_config, faster_config})

    def test_pinned_finalist_refresh_groups_equal_config_duplicates(self) -> None:
        for backend_name, cute_flash_search_enabled in (
            ("triton", False),
            ("cute", True),
        ):
            with self.subTest(backend=backend_name):
                settings = Settings(autotune_log_level=logging.CRITICAL)
                search = _bare_search()
                search.settings = settings
                search.log = AutotuningLogger(settings)
                search.config_spec = SimpleNamespace(
                    backend_name=backend_name,
                    cute_flash_search_enabled=cute_flash_search_enabled,
                )
                search._benchmarked_members = {}
                search._pinned_finalist_configs = set()
                search._pinned_finalist_members = {}

                config = helion.Config(num_warps=4)
                original = PopulationMember(
                    lambda: None, [10.0], (), config, status="ok"
                )
                better_duplicate = PopulationMember(
                    lambda: None,
                    [6.0],
                    (),
                    helion.Config(num_warps=4),
                    status="ok",
                )
                failed_duplicate = PopulationMember(
                    lambda: None,
                    [float("inf")],
                    (),
                    helion.Config(num_warps=4),
                    status="timeout",
                )
                worse_duplicate = PopulationMember(
                    lambda: None,
                    [9.0],
                    (),
                    helion.Config(num_warps=4),
                    status="ok",
                )
                search.pin_finalist_config(config)

                with clean_final_rebenchmark_env(
                    HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K="2"
                ):
                    search._record_benchmarked_member(original)
                    search._refresh_benchmarked_members_after_rebenchmark(
                        [better_duplicate, failed_duplicate, worse_duplicate]
                    )

                self.assertIn(config, search._pinned_finalist_members)
                self.assertEqual(
                    search._pinned_finalist_members[config].perfs,
                    better_duplicate.perfs,
                )

    def test_failed_duplicate_does_not_evict_pinned_finalist(self) -> None:
        for backend_name, cute_flash_search_enabled in (
            ("triton", False),
            ("cute", True),
        ):
            with self.subTest(backend=backend_name):
                settings = Settings(autotune_log_level=logging.CRITICAL)
                search = _bare_search()
                search.settings = settings
                search.log = AutotuningLogger(settings)
                search.config_spec = SimpleNamespace(
                    backend_name=backend_name,
                    cute_flash_search_enabled=cute_flash_search_enabled,
                )
                search._benchmarked_members = {}
                search._pinned_finalist_configs = set()
                search._pinned_finalist_members = {}

                config = helion.Config(num_warps=4)
                original = PopulationMember(
                    lambda: None, [10.0], (), config, status="ok"
                )
                failed_duplicate = PopulationMember(
                    lambda: None,
                    [float("inf")],
                    (),
                    helion.Config(num_warps=4),
                    status="timeout",
                )
                search.pin_finalist_config(config)

                with clean_final_rebenchmark_env(
                    HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K="2"
                ):
                    search._record_benchmarked_member(original)
                    search._refresh_benchmarked_members_after_rebenchmark(
                        [failed_duplicate]
                    )

                self.assertIn(config, search._pinned_finalist_members)
                self.assertEqual(
                    search._pinned_finalist_members[config].perfs, original.perfs
                )


# A re-timing batch that ends in a worker that survives its kill returns
# nothing. The provider hands what the batch read to the error
# (``BenchmarkWorkerUnkillable.batch_results``) and the search applies its
# failures (``PopulationBasedSearch._record_abandoned_batch``). The tests run
# on stand-ins for the worker's job: no kernel is compiled, no device is used.


def _batch_provider(job: Callable[..., float]) -> LocalBenchmarkProvider:
    """A provider whose isolated batches run ``job`` in place of the worker."""
    provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
    provider.settings = Settings(autotune_log_level=logging.CRITICAL)
    provider.log = Mock()
    provider.mutated_arg_indices = []
    provider._autotune_metrics = AutotuneMetrics()
    provider._subprocess_wrapper_unloadable = False
    provider._subprocess_benchmark_enabled = lambda: True
    provider._subprocess_benchmark_uses_wall_clock = lambda: False
    provider._benchmark_worker = None
    provider._isolated_candidate_configs = {}
    provider._run_subprocess_benchmark_job = job
    provider.invalidate_effective_source_hash = Mock()
    provider.release_private_argument_copies = Mock()
    return provider


@pytest.mark.cpu_only
def test_finishing_never_verifies_a_filtered_incumbent() -> None:
    search = _bare_search()
    current = PopulationMember(
        lambda: None, [math.inf], [2], helion.Config(block_sizes=[2]), status="filtered"
    )
    search.population = [current]
    search.args = ()
    search.log = Mock()
    search.config_spec = Mock()
    search.config_gen = SimpleNamespace(
        default_flat=lambda: [1], flatten=lambda cfg: [2]
    )
    search._budgeted_range = lambda *args: range(*args)
    search._rebenchmark_kernels = Mock()
    search.make_unbenchmarked = Mock(
        return_value=PopulationMember(
            lambda: None, [1.0], [1], helion.Config(block_sizes=[1]), status="ok"
        )
    )
    with patch.object(helion.Config, "minimize", lambda self, spec: self):
        assert search.run_finishing_phase(current, 1).perf == math.inf
    search._rebenchmark_kernels.assert_not_called()
    with pytest.raises(exc.NoConfigFound):
        search._finalize()


@pytest.mark.cpu_only
@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize("empty", [True, False])
def test_finishing_recovers_a_live_historical_finalist(
    pinned: bool, empty: bool
) -> None:
    search = _bare_search()
    retired = PopulationMember(
        lambda: None, [math.inf], [2], helion.Config(block_sizes=[2]), status="error"
    )
    healthy = PopulationMember(
        lambda: None, [1.0], [4], helion.Config(block_sizes=[4]), status="ok"
    )
    search.population = [] if empty else [retired]
    search._fallback_excluded_configs = set()
    search._benchmarked_members = {} if pinned else {healthy.config: healthy}
    search._pinned_finalist_members = {healthy.config: healthy} if pinned else {}
    search.final_selection = None
    search.finishing_rounds = 0
    search.final_rebenchmark_best = Mock(return_value=healthy)
    search._final_pick_supported = lambda: False
    assert search._finalize() == healthy.config
    search.final_rebenchmark_best.assert_called_once_with(healthy)


@pytest.mark.cpu_only
def test_missing_rebench_measurement_still_records_fault_alias() -> None:
    search = _bare_search()
    search._faulted = _FaultedKernels()
    search.config_spec = Mock()
    search.log = Mock()
    search.settings = Settings()
    search.best_perf_so_far = math.inf
    search._search_space_tracker = None
    search.benchmark_provider = Mock()
    alias = helion.Config(block_sizes=[64])
    fn = lambda: None  # noqa: E731
    search._faulted.remember(fn, search.config_spec.backend)
    search._apply_config_filter = Mock(return_value=([alias], [0]))
    search.benchmark_provider.benchmark.return_value = [
        BenchmarkResult(alias, fn, math.inf, "timeout", None)
    ]
    search.benchmark_batch([alias])
    assert alias in search._faulted.configs


@pytest.mark.cpu_only
def test_trial_faults_share_aliases_without_retaining_callables() -> None:
    shared = _FaultedKernels()
    backend = Mock()
    backend.generated_source_hash.return_value = None
    original = shared.next_stage()
    later = shared.next_stage()
    fn = lambda: None  # noqa: E731
    ref = weakref.ref(fn)
    original.remember(fn, backend)
    assert later.matches(helion.Config(block_sizes=[16]), fn, backend)
    # The provider and the trial die before the final round. A fresh
    # kernel of another config must not keep the first one alive.
    del backend, original, fn
    gc.collect()
    assert ref() is None


class _SlottedKernel:
    __slots__ = ("allocation",)

    def __init__(self) -> None:
        self.allocation = torch.empty(1, device=torch.device("cpu"))

    def __call__(self) -> helion.Config:
        return helion.Config(block_sizes=[32])


@pytest.mark.cpu_only
def test_slotted_fault_with_source_releases_the_kernel_between_trials() -> None:
    shared = _FaultedKernels()
    backend = SimpleNamespace(generated_source_hash=lambda fn: "shared")
    fn = _SlottedKernel()
    allocation = weakref.ref(fn.allocation)
    shared.next_stage().remember(fn, backend)
    del fn
    assert allocation() is None
    assert shared.next_stage().matches(helion.Config(), _SlottedKernel(), backend)


@pytest.mark.cpu_only
@pytest.mark.parametrize("run", ["hybrid", "best_of_k", "nested"])
@pytest.mark.parametrize("abort", [False, True])
def test_slotted_fault_is_shared_only_until_the_outer_search_exits(
    run: str, abort: bool
) -> None:
    settings = Settings(autotune_best_of_k=2, autotune_log_level=logging.CRITICAL)
    compiled = [_SlottedKernel()]
    allocation = weakref.ref(compiled[0].allocation)
    good = helion.Config(block_sizes=[512])
    seed, later, trial, rebench = [_bare_search() for _ in range(4)]
    hybrid = object.__new__(LLMSeededSearch)
    hybrid.hybrid_stage_breakdown = None
    for search in (seed, hybrid, trial, rebench):
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search.best_perf_so_far = 1.0

    def fault(**kwargs):
        def job(fn, **kwargs):
            raise _sticky_cuda_error()

        seed.benchmark_provider = _batch_provider(job)
        seed.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        seed.config_spec = SimpleNamespace(
            backend=SimpleNamespace(generated_source_hash=lambda fn: None)
        )
        fn = compiled[0]
        member = PopulationMember(fn, [0.5], (), fn())
        seed.rebenchmark([member], allow_single=True)
        assert member.status == "error"
        return good

    def check_alias(search, block):
        job = Mock(return_value=0.5)
        provider = _shape_provider(job)
        provider._faulted = search._faulted
        provider.config_spec.backend.generated_source_hash = lambda fn: None
        provider.kernel.compile_config = lambda config, allow_print: compiled[0]
        alias = helion.Config(block_sizes=[block])
        (result,) = provider.benchmark([alias])
        job.assert_not_called()
        assert result.status == "source_rejected"
        assert alias in search._faulted.configs
        assert not search._faulted.matches(
            good, _SlottedKernel(), provider.config_spec.backend
        )

    def finish():
        # Drop the compiler's reference. The shared record must still keep
        # the id from being reused until the outer run unwinds.
        compiled.clear()
        assert allocation() is not None
        if abort:
            raise RuntimeError("stopped")

    def stages(**kwargs):
        hybrid._share_stage_faults(seed)
        seed.autotune()
        hybrid._share_stage_faults(later)
        check_alias(later, 64)
        if run == "hybrid":
            finish()
        return good

    def next_trial(**kwargs):
        check_alias(trial, 128)
        return good

    def measure(configs, **kwargs):
        check_alias(rebench, 256)
        finish()
        return [BenchmarkResult(c, lambda: None, 1.0, "ok", None) for c in configs]

    seed._autotune_and_log = fault
    hybrid._autotune_and_log = stages
    trial._autotune_and_log = next_trial
    rebench._prepare = Mock()
    rebench.benchmark_provider = Mock()
    rebench.benchmark_batch = measure
    cache = LocalAutotuneCache.__new__(LocalAutotuneCache)
    cache.args = ()
    cache.autotuner = SimpleNamespace(settings=settings, log=Mock())
    cache._release_trial_state = Mock()
    cache._autotuner_factory = Mock(
        side_effect=[seed if run == "best_of_k" else hybrid, trial, rebench]
    )
    tune = hybrid.autotune if run == "hybrid" else cache._run_autotune_trials
    if abort:
        with pytest.raises(RuntimeError, match="stopped"):
            tune()
    else:
        assert tune() == good
    # Keep even the child searches alive. No fault record may own the kernel.
    gc.collect()
    assert allocation() is None


@pytest.mark.cpu_only
def test_best_of_k_excludes_faults_in_other_trials_and_rebench() -> None:
    bad, good, alias = [helion.Config(block_sizes=[n]) for n in (32, 64, 128)]
    settings = helion.Settings(
        autotune_best_of_k=2,
        autotune_random_seed=10,
        autotune_log_level=0,
        autotune_best_available_max_configs=0,
    )
    cache = LocalAutotuneCache.__new__(LocalAutotuneCache)
    cache.args = ()
    cache.autotuner = SimpleNamespace(settings=settings, log=Mock())
    cache._release_trial_state = Mock()
    first, second, rebench = [_bare_search() for _ in range(3)]
    for search in (first, second, rebench):
        search.settings = settings
        search.log = Mock()
        search.best_perf_so_far = 1.0
    backend = Mock()
    backend.generated_source_hash.return_value = "bad source"

    def trial_one(**kwargs):
        first._faulted.configs.add(alias)
        return bad

    def trial_two(**kwargs):
        assert alias in second._faulted.configs
        second._faulted.configs.add(bad)
        second._faulted.remember(lambda: None, backend)
        return good

    def measure(configs, **kwargs):
        assert configs == [good]
        assert bad in rebench._faulted.configs
        assert rebench._faulted.matches(
            helion.Config(block_sizes=[256]), lambda: None, backend
        )
        return [BenchmarkResult(good, lambda: None, 1.0, "ok", None)]

    first.autotune = trial_one
    second.autotune = trial_two
    rebench._prepare = Mock()
    rebench._restore_caller_random_state = Mock()
    rebench.benchmark_provider = Mock()
    rebench.benchmark_batch = measure
    cache._autotuner_factory = Mock(side_effect=[first, second, rebench])
    assert cache._run_autotune_trials() == good


@pytest.mark.cpu_only
def test_hybrid_drops_faulted_seed_rows_and_shares_faults() -> None:
    hybrid = object.__new__(LLMSeededSearch)
    hybrid.log = Mock()
    hybrid.config_spec = Mock()
    hybrid.config_spec.backend.generated_source_hash.side_effect = lambda fn: fn.source
    hybrid.args = ()
    hybrid._skip_cache = True
    hybrid.second_stage_algorithm = "lfbo"
    hybrid._second_stage_supports_best_available_handoff = True
    seed_stage = _bare_search()
    later = object.__new__(LFBOPatternSearch)
    later.seed_training_data = Mock()
    later.set_best_available_seed_configs = Mock()
    hybrid._make_second_stage_search = Mock(return_value=later)
    hybrid._share_stage_faults(seed_stage)
    bad, good, alias = [helion.Config(block_sizes=[n]) for n in (32, 64, 128)]
    seed_stage._faulted.configs.add(bad)
    seed_stage._faulted.sources.add("bad")
    seed_stage._all_benchmark_results = [
        BenchmarkResult(config, Mock(source=source), 1.0, "ok", None)
        for config, source in ((bad, "bad"), (good, "good"), (alias, "bad"))
    ]
    later.autotune = Mock(return_value=good)
    hybrid._run_second_stage(good, seed_stage)
    assert bad in later._faulted.configs and alias in later._faulted.configs
    later.seed_training_data.assert_called_once_with(
        [seed_stage._all_benchmark_results[1]]
    )
    # Stage two retires the previous winner. The current seed has a
    # faster historical sample than its latest entry in the prompt.
    seed_stage.config_spec = hybrid.config_spec
    seed_stage.config_spec.cute_flash_search_enabled = False
    seed_stage.best_perf_so_far = 0.1
    failed, live, _ = seed_stage._all_benchmark_results
    seed_stage.population = [PopulationMember(failed.fn, [0.1], [], bad, status="ok")]
    seed_stage._benchmarked_members = {
        good: PopulationMember(live.fn, [0.6, 1.0], [], good, status="ok")
    }
    hybrid._refresh_seed_readings(seed_stage)
    assert seed_stage.best_perf_so_far == 0.6


@pytest.mark.cpu_only
def test_finalization_rejects_a_faulted_finishing_winner() -> None:
    search = _bare_search()
    search.finishing_rounds = 1
    search.final_selection = None
    search.population = [PopulationMember(lambda: None, [1.0], (), helion.Config())]
    search.final_rebenchmark_best = lambda best: best
    search._final_pick_supported = lambda: False

    def fault(best: PopulationMember, rounds: int) -> PopulationMember:
        best.status = "error"
        best.perfs[:] = [math.inf]
        return best

    search.run_finishing_phase = fault
    with pytest.raises(exc.NoConfigFound):
        search._finalize()

    survivor = PopulationMember(lambda: None, [2.0], (), helion.Config(num_warps=4))
    search.population[0].perfs = [1.0]
    excluded = PopulationMember(lambda: None, [1.5], (), helion.Config(num_warps=2))
    search._fallback_excluded_configs = {excluded.config}
    search.population.extend([excluded, survivor])
    assert search._finalize() == survivor.config
    assert search._selected_member is survivor


@pytest.mark.cpu_only
def test_wrapper_failure_cannot_send_faulted_kernel_back_in_process() -> None:
    calls = []

    def job(fn: object, **kwargs: object) -> float | None:
        calls.append(fn)
        if len(calls) == 2:
            raise _sticky_cuda_error()
        if len(calls) == 3:
            provider._subprocess_wrapper_unloadable = True
            return None
        return 1.0

    provider = _batch_provider(job)
    fns = [lambda: None for _ in range(4)]
    assert provider.benchmark_isolated(fns, warmup=1, rep=1) == [
        None,
        IsolatedBenchmarkFailure("error"),
        None,
        None,
    ]
    assert calls == fns[:3]


@pytest.mark.cpu_only
@pytest.mark.parametrize("fresh_process", [False, True])
def test_benchmark_isolated_hands_its_results_to_the_worker_that_survives(
    fresh_process: bool,
) -> None:
    # The first candidate times out, the second hits a sticky CUDA error and
    # the third is timed. Then the batch ends: under the fourth candidate, or,
    # with a fresh process per candidate, at the shutdown of the worker that
    # timed the third.
    fns = [object(), object(), object(), object()]
    worker = Mock()
    worker.shutdown.side_effect = BenchmarkWorkerUnkillable("worker remained alive")

    def job(fn: object, **kwargs: object) -> float:
        index = fns.index(fn)
        if index == 0:
            raise BenchmarkTimeout("timed out")
        if index == 1:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        if index == 2:
            if fresh_process:
                provider._benchmark_worker = worker
            return 1.5
        raise BenchmarkWorkerUnkillable("worker remained alive")

    provider = _batch_provider(job)
    with pytest.raises(BenchmarkWorkerUnkillable) as caught:
        provider.benchmark_isolated(fns, warmup=1, rep=1, fresh_process=fresh_process)
    assert caught.value.fn_index == (2 if fresh_process else 3)
    assert caught.value.batch_results == (
        IsolatedBenchmarkFailure("timeout"),
        IsolatedBenchmarkFailure("error"),
        1.5,
    )
    # An error that no batch raised carries none.
    assert BenchmarkWorkerUnkillable("worker remained alive").batch_results == ()


def _abandoned_batch_search(
    route: str, flash: bool, *, hang: str = "member", drops_aliases: bool = False
) -> tuple[PopulationBasedSearch, list[PopulationMember], Callable[[], None]]:
    """A search whose re-timing along ``route`` ends in a worker that survives
    its kill, its members, and the call that runs the re-timing.

    The members, by their readings: ``errored`` (the best one) and
    ``timed_out`` fail in the batch; ``alias`` is another config of
    ``errored``'s generated code and is not in the batch; ``hung`` is under
    test when the worker survives its kill (``hang="member"``); ``safe``
    comes after it. With ``hang="release"`` every member of the batch is
    timed, and the worker survives its kill when the batch releases the
    members' private argument copies.

    The search keeps its source aliases: ``alias`` was compiled and timed as
    a candidate of its own. With ``drops_aliases`` it counts an alias as the
    kernel it repeats (``_collapses_source_aliases``): ``alias`` holds
    ``errored``'s compiled function and its reading, and a re-timing times
    ``errored`` for both.
    """
    errored, timed_out, alias, hung, safe = members = [
        PopulationMember(
            lambda: None, [perf], (), helion.Config(block_sizes=[block]), status="ok"
        )
        for block, perf in ((8, 0.4), (16, 0.5), (32, 0.6), (64, 1.0), (128, 2.0))
    ]
    if drops_aliases:
        alias.fn, alias.status, alias.perfs[:] = errored.fn, "deduplicated", [0.4]
    batch = [errored, timed_out, hung, safe]

    def job(fn: object, **kwargs: object) -> float:
        if fn is errored.fn:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        if fn is timed_out.fn:
            raise BenchmarkTimeout("timed out")
        if fn is hung.fn and hang == "member":
            raise BenchmarkWorkerUnkillable("worker remained alive")
        return 3.0

    provider = _batch_provider(job)
    if hang == "release":
        provider.release_private_argument_copies.side_effect = (
            BenchmarkWorkerUnkillable("worker remained alive")
        )
    provider.private_argument_copies_affordable = lambda count: True
    provider.settles_source_aliases = lambda: True
    settings = Settings(
        autotune_log_level=logging.CRITICAL,
        autotune_benchmark_input_banks=3 if route == "mirrored" else 1,
    )
    search = _bare_search()
    search.settings = settings
    search.log = AutotuningLogger(settings)
    search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
    search.config_spec = SimpleNamespace(
        cute_flash_search_enabled=flash,
        backend=SimpleNamespace(
            generated_source_hash=lambda fn: (
                "shared"
                if fn is errored.fn or (not drops_aliases and fn is alias.fn)
                else None
            ),
            collapses_generated_source_aliases=lambda config_spec: drops_aliases,
        ),
    )
    search.benchmark_provider = provider
    search._input_bank_count = settings.autotune_benchmark_input_banks
    search._kernels = {}
    search.population = list(members)
    search._fallback_excluded_configs = set()
    search.best_perf_so_far = 0.4
    search.finishing_rounds = 1

    def retime() -> None:
        if route == "batch":
            # one batch of the provider
            search.rebenchmark(batch)
        elif route == "private_copies":
            # one member per batch, each on its own copy of the arguments
            search.rebenchmark(batch, candidate_private_args=True)
        elif route == "confirmation":
            # the batch that confirms in-process timings far below the readings
            search._confirm_suspicious_rebenchmark_timings(
                batch, [member.perf / 10 for member in batch], desc="Rebenchmarking"
            )
        else:
            # the sweeps of a search that times bank cycles
            search.mirrored_rebenchmark(batch, desc="Rebenchmarking")

    return search, members, retime


# The four routes run more than one member in the worker through
# ``benchmark_isolated`` (a multi-shape search's re-timing, the fifth, is
# below). Flash also quarantines timeouts.
@pytest.mark.cpu_only
@pytest.mark.parametrize("flash", [False, True])
@pytest.mark.parametrize(
    "route", ["batch", "private_copies", "confirmation", "mirrored"]
)
def test_abandoned_retiming_keeps_its_failures_out_of_the_fallback(
    route: str, flash: bool
) -> None:
    search, members, retime = _abandoned_batch_search(route, flash)
    errored, timed_out, alias, hung, safe = members
    search._final_selection_enabled = lambda: True
    search.run_finishing_phase = lambda best, rounds: retime()

    # The search then keeps the best config it measured that did not fail.
    selected = search._finalize()

    assert search._fallback_excluded_configs == {
        errored.config,
        timed_out.config,
        hung.config,
    }
    invalidate = search.benchmark_provider.invalidate_effective_source_hash
    assert selected == safe.config
    assert [member.perfs for member in members] == [
        [math.inf],
        [math.inf] if flash else [0.5],
        [math.inf],
        [math.inf] if flash else [1.0],
        [2.0],
    ]
    assert [member.status for member in members] == [
        "error",
        "timeout" if flash else "ok",
        "error",
        "timeout" if flash else "ok",
        "ok",
    ]
    invalidate.assert_called_once_with("shared")


@pytest.mark.cpu_only
@pytest.mark.parametrize("kernel", ["errored", "hung"])
def test_abandoned_retiming_excludes_every_config_of_a_failed_kernel(
    kernel: str,
) -> None:
    # The search drops source aliases: the alias is a kernel of the batch
    # under another config, with that kernel's compiled function and its
    # reading, and the re-timing times the member that holds the kernel.
    search, members, _ = _abandoned_batch_search("batch", False, drops_aliases=True)
    errored, timed_out, alias, hung, safe = members
    if kernel == "hung":
        alias.fn, alias.perfs[:] = hung.fn, [1.0]
    search._final_selection_enabled = lambda: True
    search.run_finishing_phase = lambda best, rounds: search._rebenchmark_kernels(
        members
    )

    # The alias has the best reading left, of a kernel that failed or hung
    # the worker: it leaves the fallback with the member that was timed.
    assert search._finalize() == safe.config
    assert search._fallback_excluded_configs == {
        errored.config,
        timed_out.config,
        alias.config,
        hung.config,
    }
    assert [member.perfs for member in members] == [
        [math.inf],
        [0.5],
        [math.inf] if kernel == "errored" else [1.0],
        [1.0],
        [2.0],
    ]


@pytest.mark.cpu_only
@pytest.mark.parametrize("route", ["private_copies", "mirrored"])
def test_retiming_abandoned_at_the_release_of_private_copies_keeps_its_failures(
    route: str,
) -> None:
    # Every member was timed; no member was under test when the worker
    # survived its kill, so only the two that failed leave the fallback.
    search, members, retime = _abandoned_batch_search(route, False, hang="release")
    errored, timed_out, _, _, _ = members
    with pytest.raises(BenchmarkWorkerUnkillable) as caught:
        retime()
    assert caught.value.fn_index is None
    assert search._fallback_excluded_configs == {errored.config, timed_out.config}


@pytest.mark.cpu_only
def test_abandoned_retiming_promotes_no_evidence_of_one_rank() -> None:
    # Worker batches do not run where torch.distributed is initialized; an
    # abort there excludes the config under test, as the final selection's does.
    search, members, retime = _abandoned_batch_search("batch", True)
    hung = members[3]
    with (
        patch.object(base_search_module.dist, "is_initialized", return_value=True),
        pytest.raises(BenchmarkWorkerUnkillable),
    ):
        retime()
    assert search._fallback_excluded_configs == {hung.config}
    assert [member.perfs for member in members] == [[0.4], [0.5], [0.6], [1.0], [2.0]]


# The fifth route is the re-timing of a search over several argument sets,
# which runs every member through ``benchmark`` of each shape's provider. The
# providers and their batch loops are the real ones here, over stand-ins for
# the kernel's ``compile_config`` and the worker's job.


def _shape_provider(job: Callable[[int], float]) -> LocalBenchmarkProvider:
    """``_batch_provider`` with what ``benchmark`` reads besides, on a kernel
    whose configs compile to stand-ins; ``job`` times one by its block size."""
    provider = _batch_provider(lambda fn, **kwargs: job(fn().block_sizes[0]))
    provider.settings.autotune_precompile = None
    provider.settings.autotune_accuracy_check = False
    provider.settings.autotune_progress_bar = False
    provider.kernel = SimpleNamespace(
        compile_config=lambda config, allow_print: lambda: config,
        format_kernel_decorator=lambda config, settings: "decorator",
        maybe_log_repro=lambda *args: None,
        env=SimpleNamespace(process_group_name=None),
    )
    provider.config_spec = SimpleNamespace(
        compiler_seed_timeout_retry_repetitions=None,
        backend=SimpleNamespace(
            should_deduplicate_generated_sources=lambda config_spec: False,
        ),
    )
    provider.args = ()
    provider._effective_source_hashes = set()
    provider._effective_source_results = {}
    provider._invalid_effective_source_hashes = set()
    provider._accuracy_failure_config_ids = []
    provider._compile_failure_config_ids = []
    provider._worker_failure_config_ids = []
    return provider


@pytest.mark.cpu_only
@pytest.mark.parametrize("source", [None, "shared"])
def test_future_config_compiling_to_a_faulted_function_is_never_timed(
    source: str | None,
) -> None:
    job = Mock(return_value=0.7)
    provider = _shape_provider(job)
    provider.config_spec.backend.generated_source_hash = lambda fn: source
    provider.config_spec.backend.should_deduplicate_generated_sources = lambda spec: (
        source is not None
    )
    search = _bare_search()
    search.config_spec = provider.config_spec
    search.benchmark_provider = provider
    failed = PopulationMember(
        lambda: helion.Config(block_sizes=[8]),
        [0.5],
        (),
        helion.Config(block_sizes=[8]),
    )
    search._invalidate_rebenchmark_failures([failed], ["error"])
    provider.kernel.compile_config = lambda config, allow_print: failed.fn
    (result,) = provider.benchmark([helion.Config(block_sizes=[16])])
    assert result.status == "source_rejected"
    assert result.perf == math.inf
    row = provider.log.record_autotune_entry.call_args.args[0]
    assert row.source_hash == source
    assert row.compile_time is not None
    assert row.compile_time == result.compile_time
    job.assert_not_called()


def _sticky_cuda_error() -> RuntimeError:
    return RuntimeError("CUDA error: an illegal memory access was encountered")


@pytest.mark.cpu_only
def test_benchmark_hands_its_results_to_the_worker_that_survives() -> None:
    # The first config times out, the second hits a sticky CUDA error, the
    # third is timed and the fourth reads zero, which is no reading (as in a
    # joint result). The worker survives its kill under the fifth; the batch
    # knows nothing of that config and of the sixth, which it did not reach.
    def job(block: int) -> float:
        if block == 8:
            raise BenchmarkTimeout("timed out")
        if block == 16:
            raise _sticky_cuda_error()
        if block == 32:
            return 1.5
        if block == 64:
            return 0.0
        raise BenchmarkWorkerUnkillable("worker remained alive")

    provider = _shape_provider(job)
    blocks = (8, 16, 32, 64, 128, 256)
    with pytest.raises(BenchmarkWorkerUnkillable) as caught:
        provider.benchmark([helion.Config(block_sizes=[block]) for block in blocks])
    assert caught.value.fn_index == 4
    assert caught.value.batch_results == (
        IsolatedBenchmarkFailure("timeout"),
        IsolatedBenchmarkFailure("error"),
        1.5,
        IsolatedBenchmarkFailure("error"),
        None,
        None,
    )


def _pooled_shape_provider(
    job: Callable[[int], float],
    *,
    uncompilable: int | None = None,
    precompile_timeout: int | None = None,
    precompile_error: int | None = None,
) -> LocalBenchmarkProvider:
    """``_shape_provider`` with a precompile pool: a batch compiles and
    precompiles all its configs before it times the first. The arguments
    name configs by block size: ``uncompilable`` fails ``compile_config``,
    the precompile of ``precompile_timeout`` times out and that of
    ``precompile_error`` fails."""
    provider = _shape_provider(job)
    provider.settings.autotune_precompile = "fork"
    provider.config_spec.backend.supports_precompile = lambda: True
    provider.config_spec.backend.classify_autotune_exception = lambda error: "debug"
    provider._jobs = 1

    def compile_config(
        config: helion.Config, allow_print: bool
    ) -> Callable[[], helion.Config]:
        if config.block_sizes[0] == uncompilable:
            raise exc.InvalidConfig("does not compile")
        return lambda: config

    def precompile(config: helion.Config, fn: object) -> PrecompileFuture:
        block = config.block_sizes[0]
        future = PrecompileFuture.skip(
            provider._precompile_context(),
            config,
            block not in (precompile_timeout, precompile_error),
        )
        if block == precompile_timeout:
            future.failure_reason = "timeout"
        return future

    provider.kernel.compile_config = compile_config
    provider._create_precompile_future = precompile
    return provider


@pytest.mark.cpu_only
def test_benchmark_hands_on_the_failures_a_pool_knows_ahead() -> None:
    # The first config is timed and the worker survives its kill under the
    # second. By then the batch has compiled and precompiled the others: the
    # third did not compile, the precompile of the fourth timed out and that
    # of the fifth failed. It knows nothing of the sixth.
    def job(block: int) -> float:
        if block == 64:
            raise BenchmarkWorkerUnkillable("worker remained alive")
        return 1.5

    provider = _pooled_shape_provider(
        job, uncompilable=8, precompile_timeout=128, precompile_error=16
    )
    blocks = (4, 64, 8, 128, 16, 32)
    with pytest.raises(BenchmarkWorkerUnkillable) as caught:
        provider.benchmark([helion.Config(block_sizes=[block]) for block in blocks])
    assert caught.value.fn_index == 1
    assert caught.value.batch_results == (
        1.5,
        None,
        IsolatedBenchmarkFailure("error"),
        IsolatedBenchmarkFailure("timeout"),
        IsolatedBenchmarkFailure("error"),
        None,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("rejects", [False, True])
def test_benchmark_batch_numbers_an_abandoned_batch_by_its_configs(
    rejects: bool,
) -> None:
    # ``BaseSearch.benchmark_batch`` gives the provider the configs that pass
    # its filters: with ``rejects`` not the first, which the user's filter
    # drops, and not the fourth, which the backend rules out. The second is
    # timed, the worker survives its kill under the third, and the batch does
    # not reach the fifth.
    def job(block: int) -> float:
        if block == 32:
            raise BenchmarkWorkerUnkillable("worker remained alive")
        return 1.5

    search = _bare_search()
    search.settings = Settings(
        autotune_log_level=logging.CRITICAL,
        autotune_config_filter=(
            (lambda config: None if config.block_sizes[0] == 8 else config)
            if rejects
            else None
        ),
    )
    search.log = Mock(trace_enabled=False)
    search.config_spec = SimpleNamespace(
        backend=SimpleNamespace(
            autotune_config_is_viable=lambda config_spec, config: (
                not rejects or config.block_sizes[0] != 64
            )
        )
    )
    search._search_space_tracker = None
    search.benchmark_provider = _shape_provider(job)
    blocks = (8, 16, 32, 64, 128)
    with pytest.raises(BenchmarkWorkerUnkillable) as caught:
        search.benchmark_batch([helion.Config(block_sizes=[block]) for block in blocks])
    # The error numbers the configs the search gave, not the provider's batch
    # of three. A rejected config is a failure of the batch: one that
    # completes returns it without a reading.
    rejected = IsolatedBenchmarkFailure("error")
    assert caught.value.fn_index == 2
    assert caught.value.batch_results == (
        rejected if rejects else 1.5,
        1.5,
        None,
        rejected if rejects else None,
        None,
    )


def _abandoned_multi_shape_search(
    flash: bool,
) -> tuple[PopulationBasedSearch, list[PopulationMember]]:
    """A search over two shapes whose re-timing of its members ends in a
    worker that survives its kill, and the members.

    The members, by their readings: ``invalid`` (the best one) no longer
    materializes for the anchor shape, so no shape times it; ``errored`` hits
    a sticky CUDA error on the first shape; ``timed_out`` does so too and
    times out on the second, where ``hung`` is under test when the worker
    survives its kill; ``safe`` comes after it.
    """
    invalid, errored, timed_out, hung, safe = members = [
        PopulationMember(
            lambda: None, [perf], (), helion.Config(block_sizes=[block]), status="ok"
        )
        for block, perf in ((4, 0.3), (8, 0.4), (16, 0.5), (64, 1.0), (128, 2.0))
    ]

    def first_shape(block: int) -> float:
        if block in (8, 16):
            raise _sticky_cuda_error()
        return 3.0

    def second_shape(block: int) -> float:
        if block == 16:
            raise BenchmarkTimeout("timed out")
        if block == 64:
            raise BenchmarkWorkerUnkillable("worker remained alive")
        return 4.0

    def normalize(config: helion.Config) -> None:
        if config.block_sizes[0] == 4:
            raise exc.InvalidConfig("invalid for the anchor shape")

    children = [_shape_provider(first_shape), _shape_provider(second_shape)]
    provider = MultiShapeBenchmarkProvider.__new__(MultiShapeBenchmarkProvider)
    provider.config_spec = SimpleNamespace(normalize=normalize)
    provider.args = _MultiShapeAutotuneArgs(
        cases=tuple((child.kernel, ()) for child in children),
        aggregation="max",
        relative_to=None,
        cache_tag=None,
        workload_key=("workload",),
    )
    provider.log = Mock()
    provider.children = children
    provider._collect_effective_source_repairs = False
    settings = Settings(autotune_log_level=logging.CRITICAL)
    search = _bare_search()
    search.settings = settings
    search.log = AutotuningLogger(settings)
    search.config_spec = SimpleNamespace(
        cute_flash_search_enabled=flash,
        backend=SimpleNamespace(generated_source_hash=lambda fn: None),
    )
    search.benchmark_provider = provider
    search.population = list(members)
    search._fallback_excluded_configs = set()
    return search, members


@pytest.mark.cpu_only
def test_abandoned_multi_shape_retiming_names_the_joint_batch() -> None:
    search, members = _abandoned_multi_shape_search(False)
    with pytest.raises(BenchmarkWorkerUnkillable) as caught:
        search.rebenchmark(members)
    # The second shape's provider numbers the four configs it was given: the
    # joint batch has ``invalid`` before them, and the first shape's failures.
    assert caught.value.fn_index == 3
    assert caught.value.batch_results == (
        IsolatedBenchmarkFailure("error"),
        IsolatedBenchmarkFailure("error"),
        IsolatedBenchmarkFailure("timeout"),
        None,
        None,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize("flash", [False, True])
def test_abandoned_multi_shape_retiming_keeps_its_failures_out_of_the_fallback(
    flash: bool,
) -> None:
    search, members = _abandoned_multi_shape_search(flash)
    invalid, errored, timed_out, hung, safe = members
    # A multi-shape search has no final selection: its single-pass final
    # verification re-times the finalists.
    search.final_selection = None
    search.final_rebenchmark_best = lambda best: search.rebenchmark(members)

    assert search._finalize() == safe.config

    assert search._fallback_excluded_configs == {
        invalid.config,
        errored.config,
        timed_out.config,
        hung.config,
    }
    # A joint re-timing applies no alias policy, also in a flash search: the
    # members keep their readings.
    assert [member.perfs for member in members] == [[0.3], [0.4], [0.5], [1.0], [2.0]]
    assert {member.status for member in members} == {"ok"}


@pytest.mark.cpu_only
def test_abandoned_multi_shape_retiming_keeps_a_failure_known_ahead() -> None:
    # The first shape's provider compiles ahead. The worker survives its kill
    # under the first member, the best one; the second no longer compiles
    # for that shape, which the batch knew before it timed the first.
    search, members = _abandoned_multi_shape_search(False)
    _, uncompilable, _, hung, safe = members
    hung.perfs[:] = [0.1]

    def first_shape(block: int) -> float:
        if block == 64:
            raise BenchmarkWorkerUnkillable("worker remained alive")
        return 3.0

    search.benchmark_provider.children[0] = _pooled_shape_provider(
        first_shape, uncompilable=8
    )
    search.population = retimed = [hung, uncompilable, safe]
    search.final_selection = None
    search.final_rebenchmark_best = lambda best: search.rebenchmark(retimed)

    assert search._finalize() == safe.config
    assert search._fallback_excluded_configs == {hung.config, uncompilable.config}


@pytest.mark.cpu_only
def test_abandoned_multi_shape_retiming_drops_no_aliases() -> None:
    # A member's function is the anchor shape's. ``safe`` shares it with
    # ``hung``, whose kernel hung the worker on the second shape. Two configs
    # are one kernel only where every shape's source agrees, which the
    # provider of a multi-shape search does not report
    # (``settles_source_aliases``): the search drops no aliases, whatever
    # its backend asks for, and ``safe`` stays a candidate of its own.
    search, members = _abandoned_multi_shape_search(False)
    hung, safe = members[3:]
    safe.fn = hung.fn
    backend = search.config_spec.backend
    backend.collapses_generated_source_aliases = lambda config_spec: True
    search.final_selection = None
    search.final_rebenchmark_best = lambda best: search.rebenchmark(members)

    assert search._finalize() == safe.config
    assert safe.config not in search._fallback_excluded_configs


class TestAutotuneBestOfKSettings(TestCase):
    """Settings-only coverage for ``autotune_best_of_k`` (no GPU/backend
    dependency)."""

    def test_default_is_one(self) -> None:
        with without_env_var("HELION_AUTOTUNE_BEST_OF_K"):
            self.assertEqual(helion.Settings().autotune_best_of_k, 1)

    def test_env_var_override(self) -> None:
        with patch.dict(os.environ, {"HELION_AUTOTUNE_BEST_OF_K": "5"}, clear=False):
            self.assertEqual(helion.Settings().autotune_best_of_k, 5)

    def test_setting_override(self) -> None:
        self.assertEqual(helion.Settings(autotune_best_of_k=3).autotune_best_of_k, 3)

    def test_k_zero_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, r"autotune_best_of_k must be >= 1"):
            helion.Settings(autotune_best_of_k=0)

    def test_k_negative_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, r"autotune_best_of_k must be >= 1"):
            helion.Settings(autotune_best_of_k=-3)

    def test_effort_profile_preserves_positional_fields(self) -> None:
        profile = AutotuneEffortProfile(
            None,
            None,
            None,
            None,
            None,
            7,
            1.25,
        )

        self.assertEqual(profile.finishing_rounds, 7)
        self.assertEqual(profile.rebenchmark_threshold, 1.25)
        self.assertIsNone(profile.flash_structural_search)


@onlyBackends(["triton", "cute"])
class TestAutotuneBestOfK(RefEagerTestDisabled, TestCase):
    """Best-of-K multi-seed autotune selection — cache key + K-loop coverage.

    Covers:
      - K = 1 leaves the cache hash byte-identical with the pre-feature
        repr (no field appended to the dataclass repr).
      - K > 1 differentiates the cache hash structurally; the K value
        appears as a field on the key dataclass, not concatenated into
        ``extra_cache_key``.
      - K > 1 with no ``_autotuner_factory`` wired raises a clear error.
      - The K-loop runs K trials with deterministic per-trial seeds,
        and the winner is picked by the **final rebench** (not the
        per-trial ``best_perf_so_far`` low-water mark).
      - The autotuner reference on the cache is restored to the
        original after the loop.
    """

    def test_cache_key_byte_identical_when_k_is_one(self) -> None:
        """K=1 cache hash must match the bytes produced by the original
        ``LooseAutotuneCacheKey`` repr (before ``best_of_k`` was added)."""
        from helion.autotuner.base_cache import LooseAutotuneCacheKey

        # Build a key with K=1 and one with K=5; the K=1 repr must equal
        # the repr that omits ``best_of_k`` entirely.
        common_kwargs = {
            "specialization_key": (),
            "extra_results": (),
            "kernel_source_hash": "abc",
            "hardware": "B200",
            "runtime_name": "12.6",
            "backend": "triton",
            "config_spec_hash": "h1",
            "extra_cache_key": "",
        }
        k1 = LooseAutotuneCacheKey(**common_kwargs, best_of_k=1)
        k5 = LooseAutotuneCacheKey(**common_kwargs, best_of_k=5)
        # K=1 repr matches a manually-constructed repr without best_of_k.
        expected_k1_repr = (
            "LooseAutotuneCacheKey("
            "specialization_key=(), extra_results=(), "
            "kernel_source_hash='abc', hardware='B200', "
            "runtime_name='12.6', backend='triton', "
            "config_spec_hash='h1', extra_cache_key='')"
        )
        self.assertEqual(repr(k1), expected_k1_repr)
        # K=5 includes the field in the repr.
        self.assertIn("best_of_k=5", repr(k5))
        # Hashes differ structurally.
        self.assertNotEqual(k1.stable_hash(), k5.stable_hash())

    def test_cache_key_does_not_alias_extra_cache_key(self) -> None:
        """A K=1 key with ``extra_cache_key`` carrying a literal
        ``;best_of_k=5`` suffix must NOT collide with a K=5 key whose
        ``extra_cache_key`` is empty — i.e. the K must be a structural
        field, not folded into the string."""
        from helion.autotuner.base_cache import LooseAutotuneCacheKey

        k1_aliased = LooseAutotuneCacheKey(
            specialization_key=(),
            extra_results=(),
            kernel_source_hash="abc",
            hardware="B200",
            runtime_name="12.6",
            backend="triton",
            config_spec_hash="h1",
            extra_cache_key="foo;best_of_k=5",
            best_of_k=1,
        )
        k5 = LooseAutotuneCacheKey(
            specialization_key=(),
            extra_results=(),
            kernel_source_hash="abc",
            hardware="B200",
            runtime_name="12.6",
            backend="triton",
            config_spec_hash="h1",
            extra_cache_key="foo",
            best_of_k=5,
        )
        self.assertNotEqual(k1_aliased.stable_hash(), k5.stable_hash())

    def test_strict_cache_key_tracks_nondefault_best_of_k(self) -> None:
        from helion.autotuner.base_cache import StrictAutotuneCacheKey

        common_kwargs = {
            "specialization_key": (),
            "extra_results": (),
            "kernel_source_hash": "abc",
            "hardware": "B200",
            "runtime_name": "12.6",
            "backend": "triton",
            "config_spec_hash": "h1",
            "extra_cache_key": "",
            "helion_key": "helion",
            "torch_key": "torch",
            "triton_key": "triton",
        }
        k1 = StrictAutotuneCacheKey(**common_kwargs, best_of_k=1)
        k5 = StrictAutotuneCacheKey(**common_kwargs, best_of_k=5)
        expected_k1_repr = (
            "StrictAutotuneCacheKey("
            "specialization_key=(), extra_results=(), "
            "kernel_source_hash='abc', hardware='B200', "
            "runtime_name='12.6', backend='triton', "
            "config_spec_hash='h1', extra_cache_key='', "
            "helion_key='helion', torch_key='torch', triton_key='triton')"
        )

        self.assertEqual(repr(k1), expected_k1_repr)
        self.assertIn("best_of_k=5", repr(k5))
        self.assertNotEqual(k1.stable_hash(), k5.stable_hash())

    def test_best_of_k_gt_1_without_factory_raises(self) -> None:
        """The bare ``Cache(autotuner)`` constructor must reject K>1 at
        run time rather than silently fall back to single-trial."""
        from helion.autotuner.local_cache import LocalAutotuneCache

        @helion.kernel(autotune_best_of_k=3, autotune_log_level=0)
        def add(a, b):
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([8, 32], device=DEVICE),
            torch.randn([8, 32], device=DEVICE),
        )
        bound = add.bind(args)

        # Build a cache with NO autotuner_factory wired; this models the
        # external ``Cache(autotuner)`` constructor path.
        class _MinimalSearch:
            def __init__(self):
                self.kernel = bound
                self.settings = bound.settings
                self.args = args
                self.best_perf_so_far = math.inf
                self._skip_cache = False
                self._benchmark_provider_cls = LocalBenchmarkProvider
                self._benchmark_prelude = None

                class _Log:
                    def __call__(self, *a, **kw):
                        pass

                    def reset(self):
                        pass

                    def warning(self, *a, **kw):
                        pass

                self.log = _Log()

            def autotune(self, *, skip_cache: bool = False):
                return None  # never reached: K>1 must raise before this

        cache = LocalAutotuneCache(_MinimalSearch())  # no autotuner_factory
        with (
            patch("helion.autotuner.base_cache.should_skip_cache", return_value=True),
            self.assertRaisesRegex(
                RuntimeError,
                r"autotune_best_of_k > 1 requires a registered _autotuner_factory",
            ),
        ):
            cache.autotune()

    def test_single_trial_receives_effective_cache_bypass(self) -> None:
        from helion.autotuner.local_cache import LocalAutotuneCache

        config = helion.Config(block_sizes=[16])
        search = SimpleNamespace(
            settings=helion.Settings(autotune_best_of_k=1),
            autotune=Mock(return_value=config),
        )
        cache = object.__new__(LocalAutotuneCache)
        cache.autotuner = search

        self.assertEqual(cache._run_autotune_trials(skip_cache=True), config)
        search.autotune.assert_called_once_with(skip_cache=True)

    def test_k_loop_runs_k_trials_with_deterministic_seeds(self) -> None:
        """The K-loop runs K trials with seeds ``base + i``."""
        from helion.autotuner.local_cache import LocalAutotuneCache
        from helion.runtime.config import Config

        seeds_seen: list[int] = []
        skip_cache_seen: list[bool] = []
        # ``block_sizes`` must be powers of two; pick four distinct values.
        trial_configs = [Config(block_sizes=[16, 1 << (3 + i)]) for i in range(4)]
        # Low-water perfs (per-trial best_perf_so_far) and rebench perfs
        # disagree on the winner: low-water best is index 2, rebench
        # best is index 3.
        low_water_perfs = [3.0, 5.0, 1.0, 2.0]
        rebench_perfs = [3.0, 5.0, 8.0, 2.0]
        trial_idx = {"n": 0}

        class MockTrialSearch:
            def __init__(self, bound_kernel, args, **kwargs):
                self.kernel = bound_kernel
                self.settings = bound_kernel.settings
                self.args = args
                self.best_perf_so_far = math.inf
                self._skip_cache = False
                self._benchmark_provider_cls = LocalBenchmarkProvider
                self._benchmark_prelude = None

                class _Log:
                    def __call__(self, *a, **kw):
                        pass

                    def reset(self):
                        pass

                    def warning(self, *a, **kw):
                        pass

                self.log = _Log()

            def autotune(self, *, skip_cache: bool = False):
                i = trial_idx["n"]
                seeds_seen.append(self.settings.autotune_random_seed)
                skip_cache_seen.append(skip_cache)
                self.best_perf_so_far = low_water_perfs[i]
                cfg = trial_configs[i]
                trial_idx["n"] += 1
                return cfg

        def mock_autotuner_fn(bound_kernel, args, **kwargs):
            def factory():
                return MockTrialSearch(bound_kernel, args, **kwargs)

            return LocalAutotuneCache(factory(), autotuner_factory=factory)

        @helion.kernel(
            autotuner_fn=mock_autotuner_fn,
            autotune_best_of_k=4,
            autotune_random_seed=100,
            autotune_log_level=0,
        )
        def add(a, b):
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([8, 32], device=DEVICE),
            torch.randn([8, 32], device=DEVICE),
        )
        bound = add.bind(args)

        # Patch the final-rebench step so we can return the desired perfs
        # without needing a real benchmark_provider.
        with (
            patch("helion.autotuner.base_cache.should_skip_cache", return_value=True),
            patch.object(
                LocalAutotuneCache,
                "_rebench_trial_configs",
                lambda self, configs: rebench_perfs,
            ),
        ):
            picked = bound.autotune(args)

        # K trials ran.
        self.assertEqual(trial_idx["n"], 4)
        # Deterministic seeds: base + i.
        self.assertEqual(seeds_seen, [100, 101, 102, 103])
        self.assertEqual(skip_cache_seen, [True, True, True, True])
        # Winner is picked by REBENCH (index 3), not by low-water (index 2).
        rebench_winner = rebench_perfs.index(min(rebench_perfs))
        low_water_winner = low_water_perfs.index(min(low_water_perfs))
        self.assertNotEqual(rebench_winner, low_water_winner)
        self.assertEqual(picked, trial_configs[rebench_winner])

    def test_k_loop_rejects_all_failed_final_rebenchmarks(self) -> None:
        from helion.autotuner.local_cache import LocalAutotuneCache
        from helion.runtime.config import Config

        settings = helion.Settings(
            autotune_best_of_k=2,
            autotune_random_seed=10,
            autotune_log_level=0,
        )
        search = SimpleNamespace(
            settings=settings,
            log=Mock(),
            config_spec=_cute_flash_test_config_spec(),
        )
        cache = LocalAutotuneCache.__new__(LocalAutotuneCache)
        cache.autotuner = search
        cache.args = ()
        cache._autotuner_factory = Mock()
        configs = [Config(block_sizes=[16]), Config(block_sizes=[32])]

        with (
            patch.object(
                cache,
                "_run_one_trial",
                side_effect=[(configs[0], 1.0), (configs[1], 2.0)],
            ),
            patch.object(cache, "_release_trial_state"),
            patch.object(
                cache,
                "_rebench_trial_configs",
                return_value=[math.inf, math.inf],
            ) as rebench,
            self.assertRaises(exc.NoConfigFound),
        ):
            cache._run_autotune_trials()

        self.assertEqual(rebench.call_count, 2)

    def test_cute_k_loop_retries_partial_finalist_failure(self) -> None:
        from helion.autotuner.local_cache import LocalAutotuneCache
        from helion.runtime.config import Config

        settings = helion.Settings(
            autotune_best_of_k=2,
            autotune_random_seed=10,
            autotune_log_level=0,
        )
        search = SimpleNamespace(
            settings=settings,
            log=Mock(),
            config_spec=_cute_flash_test_config_spec(),
        )
        cache = LocalAutotuneCache.__new__(LocalAutotuneCache)
        cache.autotuner = search
        cache.args = ()
        cache._autotuner_factory = Mock()
        configs = [Config(block_sizes=[16]), Config(block_sizes=[32])]

        with (
            patch.object(
                cache,
                "_run_one_trial",
                side_effect=[(configs[0], 1.0), (configs[1], 2.0)],
            ),
            patch.object(cache, "_release_trial_state"),
            patch.object(
                cache,
                "_rebench_trial_configs",
                side_effect=([math.inf, 2.0], [1.0, math.inf]),
            ) as rebench,
        ):
            selected = cache._run_autotune_trials()

        self.assertEqual(selected, configs[0])
        self.assertEqual(rebench.call_count, 2)

    def test_cute_k_loop_skips_one_failed_trial(self) -> None:
        from helion.autotuner.local_cache import LocalAutotuneCache
        from helion.runtime.config import Config

        settings = helion.Settings(
            autotune_best_of_k=2,
            autotune_random_seed=10,
            autotune_log_level=0,
        )
        search = SimpleNamespace(
            settings=settings,
            log=Mock(),
            config_spec=_cute_flash_test_config_spec(),
        )
        cache = LocalAutotuneCache.__new__(LocalAutotuneCache)
        cache.autotuner = search
        cache.args = ()
        cache._autotuner_factory = Mock()
        winner = Config(block_sizes=[32])

        with (
            patch.object(
                cache,
                "_run_one_trial",
                side_effect=[exc.NoConfigFound(), (winner, 2.0)],
            ),
            patch.object(cache, "_release_trial_state"),
            patch.object(
                cache,
                "_rebench_trial_configs",
                return_value=[1.5],
            ) as rebench,
        ):
            selected = cache._run_autotune_trials()

        self.assertEqual(selected, winner)
        rebench.assert_called_once_with([winner])

    def test_non_cute_k_loop_preserves_transient_finalist_fallback(self) -> None:
        from helion.autotuner.local_cache import LocalAutotuneCache
        from helion.runtime.config import Config

        settings = helion.Settings(
            autotune_best_of_k=2,
            autotune_random_seed=10,
            autotune_log_level=0,
        )
        search = SimpleNamespace(
            settings=settings,
            log=Mock(),
            config_spec=SimpleNamespace(cute_flash_search_enabled=False),
        )
        cache = LocalAutotuneCache.__new__(LocalAutotuneCache)
        cache.autotuner = search
        cache.args = ()
        cache._autotuner_factory = Mock()
        configs = [Config(block_sizes=[16]), Config(block_sizes=[32])]

        with (
            patch.object(
                cache,
                "_run_one_trial",
                side_effect=[(configs[0], 1.0), (configs[1], 2.0)],
            ),
            patch.object(cache, "_release_trial_state"),
            patch.object(
                cache,
                "_rebench_trial_configs",
                return_value=[math.inf, math.inf],
            ) as rebench,
        ):
            selected = cache._run_autotune_trials()

        self.assertEqual(selected, configs[0])
        rebench.assert_called_once()

    def test_k_loop_restores_autotuner_and_settings(self) -> None:
        """After the K-loop, ``cache.autotuner`` must equal the original
        instance, and the mutated settings must be restored to base."""
        from helion.autotuner.local_cache import LocalAutotuneCache
        from helion.runtime.config import Config

        cfg = Config(block_sizes=[16, 32])

        class MockSearch:
            def __init__(self, bound_kernel, args, **kwargs):
                self.kernel = bound_kernel
                self.settings = bound_kernel.settings
                self.args = args
                self.best_perf_so_far = math.inf
                self._skip_cache = False
                self._benchmark_provider_cls = LocalBenchmarkProvider
                self._benchmark_prelude = None

                class _Log:
                    def __call__(self, *a, **kw):
                        pass

                    def reset(self):
                        pass

                    def warning(self, *a, **kw):
                        pass

                self.log = _Log()

            def autotune(self, *, skip_cache: bool = False):
                # Simulate the adaptive-timeout mutation that the real
                # BaseSearch does inside _prepare()/set_adaptive_compile_timeout.
                self.settings.autotune_compile_timeout = 5
                self.best_perf_so_far = 1.0
                return cfg

        original_autotuner_ref = {"r": None}

        def mock_autotuner_fn(bound_kernel, args, **kwargs):
            def factory():
                return MockSearch(bound_kernel, args, **kwargs)

            inner = factory()
            original_autotuner_ref["r"] = inner
            return LocalAutotuneCache(inner, autotuner_factory=factory)

        @helion.kernel(
            autotuner_fn=mock_autotuner_fn,
            autotune_best_of_k=3,
            autotune_random_seed=100,
            autotune_compile_timeout=60,
            autotune_log_level=0,
        )
        def add(a, b):
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([8, 32], device=DEVICE),
            torch.randn([8, 32], device=DEVICE),
        )
        bound = add.bind(args)

        with (
            patch("helion.autotuner.base_cache.should_skip_cache", return_value=True),
            patch.object(
                LocalAutotuneCache,
                "_rebench_trial_configs",
                lambda self, configs: [1.0] * len(configs),
            ),
        ):
            captured_cache = bound.settings.autotuner_fn(bound, args)
            self.assertIsNotNone(original_autotuner_ref["r"])
            self.assertIs(captured_cache.autotuner, original_autotuner_ref["r"])
            captured_cache.autotune()

        # After the K-loop, the cache's ``autotuner`` reference must be
        # restored to the original instance (no leaked trial swap).
        self.assertIs(captured_cache.autotuner, original_autotuner_ref["r"])
        # And the settings the autotuner mutated must be restored to base.
        self.assertEqual(bound.settings.autotune_compile_timeout, 60)
        self.assertEqual(bound.settings.autotune_random_seed, 100)

    def test_k_one_falls_through_to_single_trial(self) -> None:
        """With ``autotune_best_of_k=1`` the K-loop must not run; the
        cache calls the autotuner exactly once and returns its config.
        """
        from helion.autotuner.local_cache import LocalAutotuneCache
        from helion.runtime.config import Config

        call_count = {"n": 0}
        only_config = Config(block_sizes=[16, 32])

        class _Log:
            def __call__(self, *a, **kw):
                pass

            def reset(self):
                pass

            def warning(self, *a, **kw):
                pass

        class SingleTrialSearch:
            def __init__(self, bound_kernel, args, **kwargs):
                self.kernel = bound_kernel
                self.settings = bound_kernel.settings
                self.args = args
                self.best_perf_so_far = 1.0
                self._skip_cache = False
                self._benchmark_provider_cls = LocalBenchmarkProvider
                self._benchmark_prelude = None
                self.log = _Log()

            def autotune(self, *, skip_cache: bool = False):
                call_count["n"] += 1
                return only_config

        def mock_autotuner_fn(bound_kernel, args, **kwargs):
            def factory():
                return SingleTrialSearch(bound_kernel, args, **kwargs)

            return LocalAutotuneCache(factory(), autotuner_factory=factory)

        @helion.kernel(
            autotuner_fn=mock_autotuner_fn,
            autotune_best_of_k=1,
            autotune_log_level=0,
        )
        def add(a, b):
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([8, 32], device=DEVICE),
            torch.randn([8, 32], device=DEVICE),
        )
        bound = add.bind(args)
        with patch("helion.autotuner.base_cache.should_skip_cache", return_value=True):
            picked = bound.autotune(args)
        self.assertEqual(call_count["n"], 1)
        self.assertEqual(picked, only_config)


if __name__ == "__main__":
    unittest.main()
