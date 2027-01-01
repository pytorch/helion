from __future__ import annotations

import contextlib
import copy
import csv
import functools
import itertools
import json
import logging
import math
import operator
import os
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Callable
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import zlib

import pytest
import torch

from test._autotuner_test_utils import RecordingRandomSearch
from test._autotuner_test_utils import _cute_flash_test_config_spec
from test._autotuner_test_utils import without_env_var

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import matchesBackends
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing.search_harness import mock_kernel
from helion._testing.search_harness import mock_search
from helion._testing.search_harness import prepare_search
from helion._testing.search_harness import skip_accuracy_baseline
from helion.autotuner import DifferentialEvolutionSearch
from helion.autotuner import LFBOPatternSearch
from helion.autotuner import LFBOTreeSearch
from helion.autotuner import PatternSearch
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.base_search import population_statistics
from helion.autotuner.benchmark_provider import BenchmarkResult
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import MultiShapeBenchmarkProvider
from helion.autotuner.benchmark_provider import _ArgumentsLeftBinding
from helion.autotuner.benchmark_provider import _compile_config_failure_source_hash
from helion.autotuner.benchmark_provider import _MultiShapeAutotuneArgs
from helion.autotuner.benchmark_provider import _SearchedCases
from helion.autotuner.benchmark_provider import _searching_for
from helion.autotuner.finite_search import FiniteSearch
from helion.autotuner.heuristic_search import HeuristicSearch
from helion.autotuner.local_cache import LocalAutotuneCache
from helion.autotuner.local_cache import StrictLocalAutotuneCache
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.metrics import KernelMetadata
from helion.autotuner.pattern_search import InitialPopulationStrategy
from helion.autotuner.precompile_future import PrecompileFuture
from helion.autotuner.render_pool import RenderFuture
from helion.autotuner.search_space_logger import canonical_config_id
import helion.language as hl
from helion.runtime.config import _config_key
from helion.runtime.config_cache import ConfigSet
from helion.runtime.settings import Settings
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterator
    from collections.abc import Sequence


class TestWorkerStartTimeoutSetting(TestCase):
    def test_rejects_non_positive_timeout(self) -> None:
        for value in (0, -1):
            with self.assertRaisesRegex(
                ValueError, "autotune_worker_start_timeout must be a positive"
            ):
                Settings(autotune_worker_start_timeout=value)
        with (
            patch.dict(os.environ, {"HELION_AUTOTUNE_WORKER_START_TIMEOUT": "0"}),
            self.assertRaisesRegex(
                ValueError, "autotune_worker_start_timeout must be a positive"
            ),
        ):
            Settings()

    def test_accepts_positive_timeout_and_default(self) -> None:
        self.assertEqual(
            Settings(autotune_worker_start_timeout=7).autotune_worker_start_timeout, 7
        )
        with patch.dict(os.environ, {"HELION_AUTOTUNE_WORKER_START_TIMEOUT": "15"}):
            self.assertEqual(Settings().autotune_worker_start_timeout, 15)
        with without_env_var("HELION_AUTOTUNE_WORKER_START_TIMEOUT"):
            self.assertIsNone(Settings().autotune_worker_start_timeout)


class TestSplitKReductionSetting(TestCase):
    @pytest.mark.cpu_only
    def test_defaults_to_fp32_partials(self) -> None:
        # Helion's own default: split-K searched, its partials summed in fp32.
        with without_env_var("HELION_SPLIT_K_REDUCTION"):
            self.assertEqual(Settings().split_k_reduction, "accumulator")
        with patch.dict(os.environ, {"HELION_SPLIT_K_REDUCTION": "none"}):
            self.assertEqual(Settings().split_k_reduction, "none")
        with self.assertRaisesRegex(ValueError, "split_k_reduction must be one of"):
            Settings(split_k_reduction="fp32")


class TestAutotunePrecompileSetting(TestCase):
    @pytest.mark.cpu_only
    def test_defaults_to_fork(self) -> None:
        # The default mode, which starts CuTe's render workers and Triton's
        # precompile pool; the render pool's tests bind with it explicitly.
        with without_env_var("HELION_AUTOTUNE_PRECOMPILE"):
            self.assertEqual(Settings().autotune_precompile, "fork")
        with patch.dict(os.environ, {"HELION_AUTOTUNE_PRECOMPILE": "0"}):
            self.assertIsNone(Settings().autotune_precompile)


class _NarrowingSearch(BaseSearch):
    """A search that narrows the compile deadline, as
    ``set_adaptive_compile_timeout`` does, then picks the default config or,
    with ``finds_none``, finds no config."""

    finds_none = False

    def _autotune(self) -> helion.Config:
        self.settings.autotune_compile_timeout = 5
        if self.finds_none:
            raise exc.NoConfigFound
        return self.config_spec.default_config()


class TestAdaptiveCompileTimeout(TestCase):
    def test_a_search_restores_the_compile_timeout_it_narrowed(self) -> None:
        # The kernel's settings are shared by every shape the kernel is bound
        # to: the next shape's search inherited the deadline this one
        # narrowed, so its precompiles (and a precompiled accuracy baseline)
        # were killed sooner than configured.
        for finds_none in (False, True):
            with self.subTest(finds_none=finds_none):
                settings = Settings(
                    autotune_compile_timeout=60, autotune_log_level=logging.CRITICAL
                )
                search = _NarrowingSearch(
                    mock_kernel(settings, get_cached_path=lambda config: None), ()
                )
                search.finds_none = finds_none
                with skip_accuracy_baseline():
                    if finds_none:
                        with self.assertRaises(exc.NoConfigFound):
                            search.autotune()
                    else:
                        search.autotune()
                self.assertEqual(settings.autotune_compile_timeout, 60)


class _WorkerRenders:
    """A render pool (``RenderAhead``) whose workers rendered every config of
    a batch, from ``sources`` by ``block_sizes[0]`` (as a new string each,
    like a worker's result), in ``elapsed`` seconds by ``block_sizes[0]``:
    but a config the kernel holds (``held``: no worker, ``"cached"``) and
    one that ``statuses`` names. A worker's deadline is ``RenderAhead``'s:
    ``timeout``, or twice the longest render seen where that is later, from
    ``longest_render`` (``started_from``) on."""

    def __init__(
        self,
        kernel: object,
        configs: list[helion.Config],
        sources: dict[int, str],
        held: set[int],
        statuses: dict[int, str],
        elapsed: dict[int, float],
        *,
        timeout: float,
        longest_render: float,
    ) -> None:
        self.kernel = kernel
        self.unavailable = False
        self.started_from = longest_render
        self.longest_render = longest_render
        self.futures = []
        for config in configs:
            size = config.block_sizes[0]
            status = "cached" if size in held else statuses.get(size, "ok")
            ok = status == "ok"
            self.futures.append(
                RenderFuture(
                    config=config,
                    result_path="",
                    timeout=timeout,
                    status=status,  # type: ignore[arg-type]
                    code=sources[size].encode().decode() if ok else None,
                    elapsed=elapsed[size] if ok else None,
                    # (a worker started for every config but a "cached" one:
                    # one the kernel holds, or one given no worker)
                    start_time=None if status == "cached" else 0.0,
                )
            )

    def completion_order(
        self, stop: Callable[[], bool], last: Collection[int] = ()
    ) -> Iterator[int]:
        waiting = list(range(len(self.futures)))
        while waiting:
            wanted = [index for index in waiting if index in last]
            waiting.remove(index := wanted[0] if wanted and stop() else waiting[0])
            yield index

    def take(self, index: int) -> RenderFuture:
        future = self.futures[index]
        future.timeout = max(future.timeout, 2 * self.longest_render)
        if future.status == "ok":
            assert future.elapsed is not None
            self.longest_render = max(self.longest_render, future.elapsed)
        return future

    def note_render(self, seconds: float) -> None:
        self.longest_render = max(self.longest_render, seconds)

    def close(self) -> None:
        pass


@onlyBackends(["triton", "cute"])
class TestAutotuneBudget(TestCase):
    @staticmethod
    def _bound_stub(settings: Settings) -> SimpleNamespace:
        """What ``CuteBackend.autotune`` reads of a bound kernel: its
        settings, and the CuTe state of its environment, which holds what a
        search compiled and is cleared when the next one starts."""
        from helion._compiler.cute.backend import CuteBackend

        return SimpleNamespace(
            settings=settings,
            env=SimpleNamespace(backend_state=CuteBackend().new_env_state()),
        )

    def test_setting_default_is_none(self) -> None:
        with without_env_var("HELION_AUTOTUNE_BUDGET_SECONDS"):
            settings = Settings()
        self.assertIsNone(settings.autotune_budget_seconds)

    @pytest.mark.cpu_only
    def test_cute_backend_uses_default_autotune_budget_without_mutating(self) -> None:
        from helion._compiler.backend import Backend
        from helion._compiler.cute.backend import _CUTE_DEFAULT_AUTOTUNE_BUDGET_SECONDS
        from helion._compiler.cute.backend import CuteBackend

        settings = Settings(
            autotune_budget_seconds=None,
            autotune_effort="quick",
            autotune_log_level=logging.CRITICAL,
        )
        bound_kernel = self._bound_stub(settings)
        observed_budgets: list[int | None] = []

        def fake_autotune(self_, bound_kernel_, args, **kwargs):
            observed_budgets.append(bound_kernel_.settings.autotune_budget_seconds)
            return helion.Config()

        with patch.object(
            Backend, "autotune", autospec=True, side_effect=fake_autotune
        ):
            CuteBackend().autotune(bound_kernel, ())

        self.assertEqual(observed_budgets, [_CUTE_DEFAULT_AUTOTUNE_BUDGET_SECONDS])
        self.assertIsNone(bound_kernel.settings.autotune_budget_seconds)

    @pytest.mark.cpu_only
    def test_cute_backend_leaves_full_autotune_unbudgeted_by_default(self) -> None:
        from helion._compiler.backend import Backend
        from helion._compiler.cute.backend import CuteBackend

        settings = Settings(
            autotune_budget_seconds=None,
            autotune_effort="full",
            autotune_log_level=logging.CRITICAL,
        )
        bound_kernel = self._bound_stub(settings)
        observed_budgets: list[int | None] = []

        def fake_autotune(self_, bound_kernel_, args, **kwargs):
            observed_budgets.append(bound_kernel_.settings.autotune_budget_seconds)
            return helion.Config()

        with patch.object(
            Backend, "autotune", autospec=True, side_effect=fake_autotune
        ):
            CuteBackend().autotune(bound_kernel, ())

        self.assertEqual(observed_budgets, [None])
        self.assertIsNone(bound_kernel.settings.autotune_budget_seconds)

    @pytest.mark.cpu_only
    def test_cute_backend_restores_default_autotune_budget_on_error(self) -> None:
        from helion._compiler.backend import Backend
        from helion._compiler.cute.backend import CuteBackend

        settings = Settings(
            autotune_budget_seconds=None,
            autotune_effort="quick",
            autotune_log_level=logging.CRITICAL,
        )
        bound_kernel = self._bound_stub(settings)

        with (
            patch.object(
                Backend,
                "autotune",
                autospec=True,
                side_effect=RuntimeError("boom"),
            ),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            CuteBackend().autotune(bound_kernel, ())

        self.assertIsNone(bound_kernel.settings.autotune_budget_seconds)

    @pytest.mark.cpu_only
    def test_cute_backend_installs_no_budget_where_a_search_does_not_start(
        self,
    ) -> None:
        """The start of a search runs ahead of the default budget: one that
        raises leaves the settings as they are."""
        from helion._compiler.cute import runtime_hooks
        from helion._compiler.cute.backend import CuteBackend

        settings = Settings(
            autotune_budget_seconds=None,
            autotune_effort="quick",
            autotune_log_level=logging.CRITICAL,
        )
        bound_kernel = self._bound_stub(settings)

        with (
            patch.object(
                runtime_hooks, "begin_search", side_effect=RuntimeError("no start")
            ),
            self.assertRaisesRegex(RuntimeError, "no start"),
        ):
            CuteBackend().autotune(bound_kernel, ())

        self.assertIsNone(bound_kernel.settings.autotune_budget_seconds)

    @pytest.mark.cpu_only
    def test_cute_backend_preserves_explicit_autotune_budget(self) -> None:
        from helion._compiler.backend import Backend
        from helion._compiler.cute.backend import CuteBackend

        settings = Settings(
            autotune_budget_seconds=42,
            autotune_log_level=logging.CRITICAL,
        )
        bound_kernel = self._bound_stub(settings)
        observed_budgets: list[int | None] = []

        def fake_autotune(self_, bound_kernel_, args, **kwargs):
            observed_budgets.append(bound_kernel_.settings.autotune_budget_seconds)
            return helion.Config()

        with patch.object(
            Backend, "autotune", autospec=True, side_effect=fake_autotune
        ):
            CuteBackend().autotune(bound_kernel, ())

        self.assertEqual(observed_budgets, [42])
        self.assertEqual(bound_kernel.settings.autotune_budget_seconds, 42)

    def test_setting_from_env_var(self) -> None:
        with patch.dict(
            os.environ,
            {"HELION_AUTOTUNE_BUDGET_SECONDS": "300"},
            clear=False,
        ):
            settings = Settings()
        self.assertEqual(settings.autotune_budget_seconds, 300)

    def test_setting_from_kwarg(self) -> None:
        settings = Settings(autotune_budget_seconds=42)
        self.assertEqual(settings.autotune_budget_seconds, 42)

    def test_no_budget_yields_full_range(self) -> None:
        settings = Settings(
            autotune_budget_seconds=None,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)
        search._autotune_budget_start = time.perf_counter() - 1e9
        self.assertEqual(list(search._budgeted_range(1, 4)), [1, 2, 3])

    def test_budget_yields_while_time_remains(self) -> None:
        settings = Settings(
            autotune_budget_seconds=600,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)
        self.assertEqual(list(search._budgeted_range(1, 4)), [1, 2, 3])

    def test_budget_stops_range_when_elapsed_exceeds(self) -> None:
        settings = Settings(
            autotune_budget_seconds=1,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)
        search._autotune_budget_start = time.perf_counter() - 2.0
        search.log = Mock()
        self.assertEqual(list(search._budgeted_range(10)), [])
        search.log.assert_called_once()

    def test_budget_exhaustion_is_agreed_across_distributed_ranks(self) -> None:
        settings = Settings(
            autotune_budget_seconds=600,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)
        search.config_spec.cute_flash_search_enabled = True
        search.kernel.env.process_group_name = "autotune"

        with patch(
            "helion.autotuner.base_search.all_gather_object",
            return_value=[False, True],
        ) as gather:
            self.assertTrue(search._autotune_budget_exceeded_across_ranks())

        gather.assert_called_once_with(False, process_group_name="autotune")

    def test_non_flash_budget_exhaustion_does_not_add_collective(self) -> None:
        settings = Settings(
            autotune_budget_seconds=600,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)
        search.kernel.env.process_group_name = "autotune"

        with patch(
            "helion.autotuner.base_search.all_gather_object",
            side_effect=AssertionError("non-flash search must not add a collective"),
        ):
            self.assertFalse(search._autotune_budget_exceeded_across_ranks())

    def test_budget_unset_when_prepare_not_called(self) -> None:
        settings = Settings(
            autotune_budget_seconds=1,
            autotune_log_level=logging.CRITICAL,
        )
        search = BaseSearch.__new__(BaseSearch)
        search.settings = settings
        search._autotune_budget_start = None
        search.kernel = SimpleNamespace(env=SimpleNamespace(process_group_name=None))
        self.assertEqual(list(search._budgeted_range(3)), [0, 1, 2])

    def test_budget_resets_when_prepare_called_again(self) -> None:
        settings = Settings(
            autotune_budget_seconds=60,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)
        search._autotune_budget_start = time.perf_counter() - 100.0
        self.assertEqual(list(search._budgeted_range(1)), [])

        search._prepared = False
        prepare_search(search)
        self.assertEqual(list(search._budgeted_range(1)), [0])

    def test_budget_zero_immediately_exhausts(self) -> None:
        settings = Settings(
            autotune_budget_seconds=0,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)
        time.sleep(0.001)
        self.assertEqual(list(search._budgeted_range(10)), [])

    def test_setting_has_user_facing_description(self) -> None:
        self.assertIn("autotune_budget_seconds", Settings.__slots__)
        description = Settings.__slots__["autotune_budget_seconds"]
        self.assertIn("HELION_AUTOTUNE_BUDGET_SECONDS", description)
        self.assertIn("best", description.lower())

    def test_generation_loops_use_budgeted_range(self) -> None:
        import inspect

        from helion.autotuner.de_surrogate_hybrid import DESurrogateHybrid
        from helion.autotuner.differential_evolution import DifferentialEvolutionSearch
        from helion.autotuner.llm_search import LLMGuidedSearch
        from helion.autotuner.pattern_search import PatternSearch
        from helion.autotuner.surrogate_pattern_search import LFBOPatternSearch

        for cls in (
            DESurrogateHybrid,
            DifferentialEvolutionSearch,
            LLMGuidedSearch,
            PatternSearch,
            LFBOPatternSearch,
        ):
            source = inspect.getsource(cls)
            self.assertIn(
                "_budgeted_range",
                source,
                f"{cls.__name__} should use _budgeted_range for generation loops",
            )

    def test_finishing_phase_respects_budget(self) -> None:
        import inspect

        from helion.autotuner.base_search import PopulationBasedSearch

        source = inspect.getsource(PopulationBasedSearch.run_finishing_phase)
        self.assertIn(
            "_budgeted_range",
            source,
            "run_finishing_phase should stop when the autotune budget is exhausted",
        )

    def test_final_rebenchmark_respects_budget(self) -> None:
        settings = Settings(
            autotune_budget_seconds=1,
            autotune_log_level=logging.CRITICAL,
        )
        search = PopulationBasedSearch.__new__(PopulationBasedSearch)
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search._autotune_budget_start = time.perf_counter() - 2.0
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.population = []
        member = PopulationMember(lambda: None, [1.0], (), helion.Config())

        with patch.object(search, "rebenchmark") as rebenchmark:
            self.assertIs(search.final_rebenchmark_best(member), member)

        rebenchmark.assert_not_called()

    def test_final_rebenchmark_uses_distributed_flash_budget(self) -> None:
        settings = Settings(
            autotune_budget_seconds=600,
            autotune_log_level=logging.CRITICAL,
        )
        search = PopulationBasedSearch.__new__(PopulationBasedSearch)
        search.settings = settings
        search.log = AutotuningLogger(settings)
        search._autotune_budget_start = time.perf_counter()
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.population = []
        search.config_spec = SimpleNamespace(cute_flash_search_enabled=True)
        search.kernel = SimpleNamespace(
            env=SimpleNamespace(process_group_name="autotune")
        )
        member = PopulationMember(lambda: None, [1.0], (), helion.Config())

        with (
            patch(
                "helion.autotuner.base_search.all_gather_object",
                return_value=[False, True],
            ) as gather,
            patch.object(search, "rebenchmark") as rebenchmark,
        ):
            self.assertIs(search.final_rebenchmark_best(member), member)

        gather.assert_called_once_with(False, process_group_name="autotune")
        rebenchmark.assert_not_called()

    def test_prepare_wires_budget_hook_into_provider(self) -> None:
        """``BaseSearch._prepare`` should install the budget-check hook on
        the benchmark provider so the initial-population
        compile/benchmark phase can short-circuit once the wall-clock
        budget is exhausted.
        """
        settings = Settings(
            autotune_budget_seconds=1,
            autotune_log_level=logging.CRITICAL,
        )
        search = mock_search(settings)
        self.assertEqual(
            search.benchmark_provider.budget_exceeded_fn,
            search._autotune_budget_exceeded,
        )

    def test_prepare_registers_normalized_compiler_seeds(self) -> None:
        normalized = helion.Config(block_sizes=[64])

        class RecordingProvider(LocalBenchmarkProvider):
            def __init__(self, *, config_spec, args, **_kwargs) -> None:
                self.config_spec = config_spec
                self.args = args

        settings = Settings(autotune_log_level=logging.CRITICAL)
        config_gen = Mock()
        config_gen.seed_flat_config_pairs.return_value = [([64], normalized)]
        config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=3,
            create_config_generation=Mock(return_value=config_gen),
            backend=SimpleNamespace(supports_precompile=lambda: True),
        )
        kernel = SimpleNamespace(
            settings=settings,
            config_spec=config_spec,
            env=SimpleNamespace(process_group_name=None),
        )
        search = BaseSearch(kernel, (), RecordingProvider)

        search._prepare()
        normalized.config["block_sizes"][0] = 128

        self.assertEqual(
            search.benchmark_provider._compiler_seed_configs,
            {helion.Config(block_sizes=[64])},
        )
        search.config_spec.create_config_generation.assert_called_once_with(
            overrides=None,
            advanced_controls_files=None,
            process_group_name=None,
        )

    def _make_stub_provider(self):
        """Construct a minimal ``LocalBenchmarkProvider`` for budget-loop
        tests without standing up a real kernel/config_spec.
        """
        from helion.autotuner.benchmark_provider import LocalBenchmarkProvider

        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        provider.kernel = SimpleNamespace(
            compile_config=lambda config, allow_print: lambda *a, **kw: None,
            format_kernel_decorator=lambda config, s: "decorator",
            env=SimpleNamespace(process_group_name=None),
        )
        provider.settings = Settings(autotune_log_level=logging.CRITICAL)
        # Match the cute backend's path: CuteBackend.supports_precompile()
        # is False, which clears autotune_precompile in autotune setup.
        provider.settings.autotune_precompile = None
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=False,
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                classify_autotune_exception=lambda error: None,
                should_deduplicate_generated_sources=lambda config_spec: False,
            ),
        )
        provider.args = ()
        provider.log = AutotuningLogger(provider.settings)
        provider._autotune_metrics = SimpleNamespace(
            num_configs_tested=0,
            num_compile_failures=0,
            num_worker_failures=0,
            num_accuracy_failures=0,
            num_successful_candidate_measurements=0,
            num_unique_sources=0,
            num_source_deduplications=0,
            num_worker_job_exceptions=0,
            num_isolated_rebenchmark_exceptions=0,
            num_generations=0,
            kernel_source="",
        )
        provider.mutated_arg_indices = ()
        provider._benchmark_worker = None
        provider._precompile_args_path = None
        provider._precompile_tmpdir = None
        provider._effective_source_hashes = set()
        provider._effective_source_results = {}
        provider._invalid_effective_source_hashes = set()
        provider._pending_effective_source_failures = {}
        provider._effective_source_repairs = {}
        provider._accuracy_failure_config_ids = []
        provider._compile_failure_config_ids = []
        provider._worker_failure_config_ids = []
        provider._compiler_seed_configs = set()
        provider._compiler_seed_source_hashes = set()
        return provider

    def test_cute_flash_benchmark_deduplicates_effective_sources(self) -> None:
        provider = self._make_stub_provider()

        def generated_source_hash(fn):
            return fn.source_hash

        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=generated_source_hash,
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )

        def compile_config(config, allow_print):
            def fn():
                return None

            block_size = config.get("block_sizes")[0]
            fn.source_hash = "shared" if block_size in (1, 2, 4) else "unique"
            return fn

        provider.kernel.compile_config = compile_config
        configs = [
            helion.Config(block_sizes=[1]),
            helion.Config(block_sizes=[2]),
            helion.Config(block_sizes=[3]),
        ]
        repeated_config = helion.Config(block_sizes=[4])
        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            side_effect=(1.0, 2.0),
        ) as benchmark:
            results = provider.benchmark(configs)
            repeated_results = provider.benchmark([repeated_config])

        self.assertEqual(benchmark.call_count, 2)
        self.assertEqual([result.perf for result in results], [1.0, 1.0, 2.0])
        self.assertEqual(results[1].status, "deduplicated")
        self.assertIs(results[0].fn, results[1].fn)
        self.assertEqual(repeated_results[0].perf, 1.0)
        self.assertEqual(repeated_results[0].status, "deduplicated")
        self.assertIs(repeated_results[0].config, repeated_config)
        self.assertIs(repeated_results[0].fn, results[0].fn)
        self.assertIsNot(repeated_results[0], results[0])
        self.assertEqual(
            provider._autotune_metrics.num_successful_candidate_measurements, 2
        )
        self.assertEqual(provider._autotune_metrics.num_unique_sources, 2)
        self.assertEqual(provider._autotune_metrics.num_source_deduplications, 2)

    def _deduplicating_provider(self, timings, *, collapse=False):
        """A stub provider that deduplicates generated sources, on a kernel
        whose configs with an even ``block_sizes[0]`` are one source and
        whose timings come from ``timings`` in order."""
        provider = self._make_stub_provider()
        provider.config_spec.backend = SimpleNamespace(
            classify_autotune_exception=lambda error: None,
            generated_source_hash=lambda fn: fn.source_hash,
            should_deduplicate_generated_sources=lambda config_spec: True,
            collapses_generated_source_aliases=lambda config_spec: collapse,
        )

        def compile_config(config, allow_print):
            def fn():
                return None

            block_size = config.block_sizes[0]
            fn.source_hash = "even" if block_size % 2 == 0 else str(block_size)
            return fn

        provider.kernel.compile_config = compile_config
        provider._benchmark_function = Mock(side_effect=timings)
        return provider

    @pytest.mark.cpu_only
    def test_fresh_source_timings_time_a_source_the_provider_holds(self) -> None:
        """Without alias collapse, a fresh batch times each config and preserves
        the original reading for later exploration."""
        provider = self._deduplicating_provider([1.0, 3.0, 1.5, 1.6, 3.5])
        configs = [helion.Config(block_sizes=[size]) for size in (2, 3, 4)]

        first = provider.benchmark(configs)
        self.assertTrue(provider.settles_source_aliases())
        with provider.fresh_source_timings():
            self.assertFalse(provider.settles_source_aliases())
            again = provider.benchmark(configs)
        later = provider.benchmark([helion.Config(block_sizes=[6])])

        self.assertEqual(
            [(result.perf, result.status) for result in first],
            [(1.0, "ok"), (3.0, "ok"), (1.0, "deduplicated")],
        )
        # Each config is timed again, the two configs of one source included.
        self.assertEqual(
            [(result.perf, result.status) for result in again],
            [(1.5, "ok"), (1.6, "ok"), (3.5, "ok")],
        )
        self.assertEqual(provider._benchmark_function.call_count, 5)
        self.assertEqual((later[0].perf, later[0].status), (1.0, "deduplicated"))
        self.assertTrue(provider.settles_source_aliases())

    @pytest.mark.cpu_only
    def test_no_config_is_timed_whose_code_does_not_serve_the_arguments(self) -> None:
        configs = [helion.Config(block_sizes=[size]) for size in (2, 3)]
        provider = self._deduplicating_provider([1.0, 1.0])
        searched = Mock(spec=_SearchedCases, stay=lambda: False, cache=None)
        for its_own in (True, False):
            # (A search inside of another one goes on where that one's arguments move.)
            searched.tunes.return_value = its_own
            with (
                _searching_for(searched),
                self.assertRaises(_ArgumentsLeftBinding)
                if its_own
                else contextlib.nullcontext(),
            ):
                provider.benchmark(configs)
            timed = provider._benchmark_function.call_count
            self.assertEqual(timed, 0 if its_own else len(configs))

    @pytest.mark.cpu_only
    def test_a_source_of_a_worker_that_does_not_serve_is_not_loaded(self) -> None:
        """A render in this process publishes what the worker could not."""
        config = helion.Config(block_sizes=[3])
        for serves in (False, True):
            provider = self._deduplicating_provider([1.0])
            provider.kernel.prime_rendered_code = Mock()
            rendered = RenderFuture(
                config, "", 60, status="ok", code="code", elapsed=1.0, serves=serves
            )
            renders = Mock(
                kernel=provider.kernel, unavailable=False, futures=[rendered]
            )
            renders.take.return_value = rendered
            renders.completion_order.return_value = iter([0])
            renders.longest_render = 0.0
            with (
                self.subTest(serves=serves),
                patch.object(provider, "_render_ahead", return_value=renders),
            ):
                (result,) = provider.benchmark([config])
                self.assertEqual(result.status, "ok")
                primed = provider.kernel.prime_rendered_code
                self.assertEqual(primed.call_count, int(serves))

    @pytest.mark.cpu_only
    def test_nonpositive_times_cannot_win_or_supply_source_aliases(self) -> None:
        """Retry a source under a new config if its first timing was invalid."""
        provider = self._deduplicating_provider([0.0, -1.0, 1.5])
        configs = [helion.Config(block_sizes=[size]) for size in (2, 3, 4)]
        invalid = provider.benchmark(configs[:2])
        for result in invalid:
            self.assertEqual((result.status, result.perf), ("error", math.inf))
        self.assertEqual(
            provider._autotune_metrics.num_successful_candidate_measurements, 0
        )
        self.assertFalse(provider.has_measured_source_hash("even"))
        (retry,) = provider.benchmark(configs[2:])
        self.assertEqual((retry.status, retry.perf), ("ok", 1.5))
        self.assertEqual(provider._benchmark_function.call_count, 3)
        self.assertTrue(provider.has_measured_source_hash("even"))

    @pytest.mark.cpu_only
    def test_provider_reports_no_aliases_once_torch_distributed_is_up(self) -> None:
        """Every rank keeps the same benchmark loop, so a provider of a
        process with torch.distributed initialized deduplicates nothing and
        says so."""
        provider = self._deduplicating_provider([])

        self.assertTrue(provider.settles_source_aliases())
        with patch(
            "helion.autotuner.benchmark_provider.dist.is_initialized",
            return_value=True,
        ):
            self.assertFalse(provider._effective_source_dedup_enabled())
            self.assertFalse(provider.settles_source_aliases())

    def _multi_shape_provider(self, children):
        provider = MultiShapeBenchmarkProvider.__new__(MultiShapeBenchmarkProvider)
        provider.kernel = children[0].kernel
        provider.settings = children[0].settings
        provider.config_spec = SimpleNamespace(normalize=lambda config: None)
        provider.args = _MultiShapeAutotuneArgs(
            cases=tuple((child.kernel, ()) for child in children),
            aggregation="max",
            relative_to=None,
            cache_tag=None,
            workload_key=("workload",),
        )
        provider.log = children[0].log
        provider._autotune_metrics = AutotuneMetrics()
        provider.children = children
        provider._collect_effective_source_repairs = False
        provider._original_configs_by_materialized_key = {}
        provider._anchor_fns_by_materialized_key = {}
        return provider

    @pytest.mark.cpu_only
    def test_multi_shape_rebenchmark_shares_only_fresh_readings_per_shape(self) -> None:
        """Configs sharing one shape may differ on the next. Each round retimes both."""
        first = self._deduplicating_provider([1.0, 3.0, 5.0], collapse=True)
        second = self._deduplicating_provider(
            [2.0, 4.0, 6.0, 8.0, 10.0, 12.0], collapse=True
        )
        compile_config = second.kernel.compile_config

        def distinct(config, allow_print):
            fn = compile_config(config, allow_print)
            # The first config emits the same source on both inputs but
            # must get a separate timing on each.
            if config.block_sizes[0] == 4:
                fn.source_hash = "other"
            return fn

        second.kernel.compile_config = distinct
        provider = self._multi_shape_provider([first, second])
        configs = [helion.Config(block_sizes=[n]) for n in (2, 4)]
        initial = provider.benchmark(configs)
        self.assertEqual([r.per_shape for r in initial], [(1.0, 2.0), (1.0, 4.0)])
        provider.log = Mock(trace_enabled=True)
        for expected in ([6.0, 8.0], [10.0, 12.0]):
            self.assertEqual(
                provider.rebenchmark(configs, [2.0, 4.0], desc="confirm"), expected
            )
        # Reusing a reading on only one input still leaves a timed trial.
        self.assertEqual(
            [c.args[0].status for c in provider.log.record_trace_entry.call_args_list],
            ["ok"] * 4,
        )
        self.assertEqual(first._benchmark_function.call_count, 3)
        self.assertEqual(second._benchmark_function.call_count, 6)
        self.assertEqual(
            provider.args.measurements[_config_key(configs[1])],
            ((5.0, 12.0), 12.0, ("deduplicated", "ok")),
        )
        # Ordinary exploration still uses its original measurements.
        later = provider.benchmark(configs)
        self.assertEqual([r.per_shape for r in later], [(1.0, 2.0), (1.0, 4.0)])

    @pytest.mark.cpu_only
    def test_multi_shape_rebenchmark_keeps_failures_and_unknown_sources(self) -> None:
        """A failed job stays failed. Only later successful readings can be shared."""
        child = self._deduplicating_provider([math.inf, 1.0, 2.0, 4.0], collapse=True)
        child.config_spec.backend.generated_source_hash = lambda fn: (
            "same" if fn.source_hash == "even" else None
        )
        provider = self._multi_shape_provider([child])
        provider.log = Mock(trace_enabled=True)
        configs = [helion.Config(block_sizes=[n]) for n in (2, 4, 6, 1, 3)]
        times = provider.rebenchmark(configs, [0.5] * len(configs), desc="verify")
        self.assertEqual(times, [math.inf, 1.0, 1.0, 2.0, 4.0])
        self.assertEqual(
            [c.args[0].status for c in provider.log.record_trace_entry.call_args_list],
            ["error", "ok", "deduplicated", "ok", "ok"],
        )
        self.assertFalse(child._effective_source_results)
        self.assertFalse(child._pending_effective_source_failures)
        self.assertFalse(child.take_effective_source_repairs())

    @pytest.mark.cpu_only
    def test_multi_shape_rebenchmark_times_sources_its_children_hold(self) -> None:
        """Without alias collapse, verification times every config on every shape."""
        children = [
            self._deduplicating_provider([1.0, 3.0, 1.5, 3.5, 1.6]),
            self._deduplicating_provider([2.0, 6.0, 3.0, 7.0, 3.2]),
        ]
        provider = self._multi_shape_provider(children)
        configs = [helion.Config(block_sizes=[size]) for size in (2, 3, 4)]

        first = provider.benchmark(configs)
        again = provider.rebenchmark(
            configs, [result.perf for result in first], desc="verifying"
        )

        # The third config repeats the first one's source on both shapes:
        # no child timed it, and the joint result is an ordinary one.
        self.assertEqual([result.perf for result in first], [2.0, 6.0, 2.0])
        self.assertEqual([result.status for result in first], ["ok", "ok", "ok"])
        self.assertFalse(provider.settles_source_aliases())
        # The re-timing times all three configs on both shapes.
        self.assertEqual(again, [3.0, 7.0, 3.2])
        for child in children:
            self.assertEqual(child._benchmark_function.call_count, 5)

    def _rendering_provider(
        self,
        sources: dict[int, str],
        *,
        statuses: dict[int, str],
        clock: list[float],
        elapsed: dict[int, float],
        render_seconds: dict[int, float],
    ) -> tuple[LocalBenchmarkProvider, list[tuple[str, int]], list[_WorkerRenders]]:
        """``_deduplicating_provider`` over a kernel that renders
        ``block_sizes[0]`` to ``sources[block_sizes[0]]`` and keeps what a
        bound kernel keeps: the sources it was handed (``prime_rendered_code``)
        and what it compiled.  Each batch renders in a ``_WorkerRenders``
        pool (``statuses``, ``elapsed``), started as ``_render_ahead``
        starts a ``RenderAhead``: with ``autotune_compile_timeout`` and the
        provider's longest render.  A render here advances ``clock`` by
        ``render_seconds`` (7 s by default), a load by 0.5 s.  Returns the
        provider, whose ``_benchmark_function`` mock is left for the caller
        to fill, the kernel's log (``("render", size)`` for a render here,
        ``("load", size)`` for each module loaded) and the pools."""
        provider = self._deduplicating_provider([])
        events: list[tuple[str, int]] = []
        primed: dict[int, str] = {}
        compiled: dict[int, Callable[[], None]] = {}

        def prime_rendered_code(
            config: helion.Config, code: str, record: object = None
        ) -> None:
            primed[config.block_sizes[0]] = code

        def compile_config(config: helion.Config, allow_print: bool) -> object:
            size = config.block_sizes[0]
            if size in compiled:
                return compiled[size]
            code = primed.pop(size, None)
            if code is None:
                events.append(("render", size))
                code = sources[size]
                clock[0] += render_seconds.get(size, 7.0)
            events.append(("load", size))
            clock[0] += 0.5

            def fn() -> None:
                return None

            fn.source_hash = code  # type: ignore[attr-defined]
            compiled[size] = fn
            return fn

        provider.kernel.compile_config = compile_config
        provider.kernel.prime_rendered_code = prime_rendered_code
        pools: list[_WorkerRenders] = []

        def render_ahead(configs: list[helion.Config]) -> _WorkerRenders:
            pool = _WorkerRenders(
                provider.kernel,
                configs,
                sources,
                held={*primed, *compiled},
                statuses=statuses,
                elapsed=elapsed,
                timeout=provider.settings.autotune_compile_timeout,
                longest_render=provider._longest_render_seconds,
            )
            pools.append(pool)
            return pool

        provider._render_ahead = render_ahead  # type: ignore[method-assign]
        return provider, events, pools

    @pytest.mark.cpu_only
    def test_a_failure_that_comes_last_in_the_batch_and_first_in_time(self) -> None:
        """The configs start in the order in which their workers finish.  A failure
        of the batch's last config is no failure of the batch when others follow it,
        and the rows that a search must have are counted from the front."""
        provider, _events, _pools = self._rendering_provider(
            {1: "a", 2: "b", 3: "c"},
            statuses={},
            clock=[0.0],
            elapsed=dict.fromkeys((1, 2, 3), 1.0),
            render_seconds={},
        )
        compile_config = provider.kernel.compile_config

        def compile_all_but_the_last(
            config: helion.Config, allow_print: bool
        ) -> object:
            if config.block_sizes[0] == 3:
                raise exc.InvalidConfig("refused")
            return compile_config(config, allow_print)

        provider.kernel.compile_config = compile_all_but_the_last
        leading = []

        def time_candidate(*args: object, **kwargs: object) -> float:
            leading.append(provider.batch_leading_configs_started)
            return 1.0

        provider._benchmark_function.side_effect = time_candidate
        with patch.object(
            _WorkerRenders,
            "completion_order",
            lambda self, stop, last: iter(reversed(range(len(self.futures)))),
        ):
            results = provider.benchmark(
                [helion.Config(block_sizes=[size]) for size in (1, 2, 3)]
            )
        self.assertEqual([r.status for r in results], ["ok", "ok", "error"])
        self.assertIsNone(provider._no_viable_config_error)
        self.assertEqual(leading, [0, 3])

    @pytest.mark.cpu_only
    def test_a_spent_budget_leaves_one_attempt_at_the_untuned_config(self) -> None:
        sizes = [*range(1, 21), 17]
        for last_answer in (2, 3):
            with self.subTest(last_answer=last_answer):
                provider, events, _pools = self._rendering_provider(
                    {size: str(size) for size in sizes},
                    statuses={},
                    clock=[0.0],
                    elapsed=dict.fromkeys(sizes, 1.0),
                    render_seconds={},
                )
                provider._benchmark_function.side_effect = None
                provider._benchmark_function.return_value = 1.0
                answers = itertools.count()
                # The budget ends as a config is picked, or between that and its
                # compile (the hook is asked at both); the 17th is the untuned
                # kernel's, and is there twice.
                provider.set_budget_exceeded_fn(
                    lambda answers=answers, end=last_answer: next(answers) > end
                )
                provider.last_attempts = [helion.Config(block_sizes=[17])]
                results = provider.benchmark(
                    [helion.Config(block_sizes=[size]) for size in sizes]
                )
                timed = [r.config.block_sizes[0] for r in results if r.status == "ok"]
                self.assertEqual(timed[-1], 17)
                self.assertEqual(timed.count(17), 1)
                self.assertLessEqual(len(timed), 3)
                loaded = [size for kind, size in events if kind == "load"]
                self.assertEqual(sorted(loaded), timed)
                self.assertEqual(results[-1].status, "skipped")

    @pytest.mark.cpu_only
    def test_a_last_attempt_is_at_the_very_config(self) -> None:
        """Python takes 0.0 and -0.0 for equal; they can be two kernels."""
        provider, _events, _pools = self._rendering_provider(
            {17: "a"},
            statuses={},
            clock=[0.0],
            elapsed={17: 1.0},
            render_seconds={},
        )
        provider._benchmark_function.side_effect = None
        provider._benchmark_function.return_value = 1.0
        batch = [
            helion.Config(block_sizes=[17], selected=selected)
            for selected in (0.0, -0.0)
        ]
        provider.last_attempts = batch[1:]
        provider.set_budget_exceeded_fn(lambda: True)
        # (With nothing measured, a spent budget allows a few attempts by itself.)
        provider._autotune_metrics.num_successful_candidate_measurements = 1
        results = provider.benchmark(batch)
        self.assertEqual([r.status for r in results], ["skipped", "ok"])

    @pytest.mark.cpu_only
    def test_a_render_here_moves_the_deadline_that_picks_the_next_config(self) -> None:
        """A worker past the old deadline and not past the new one must not be
        picked: the consumer would wait for it by the new one."""
        provider, _events, _pools = self._rendering_provider(
            {1: "a", 2: "b"},
            statuses={1: "error"},
            clock=(clock := [0.0]),
            elapsed={2: 1.0},
            render_seconds={1: 10.0},
        )
        provider._benchmark_function.side_effect = None
        provider._benchmark_function.return_value = 1.0
        longest = []

        def completion_order(
            pool: _WorkerRenders, stop: Callable[[], bool], last: Collection[int]
        ) -> Iterator[int]:
            for index in range(len(pool.futures)):
                longest.append(pool.longest_render)
                yield index

        with (
            patch("time.perf_counter", lambda: clock[0]),
            patch.object(_WorkerRenders, "completion_order", completion_order),
        ):
            provider.benchmark([helion.Config(block_sizes=[size]) for size in (1, 2)])
        self.assertEqual(longest, [0.0, 10.5])

    @pytest.mark.cpu_only
    def test_renders_set_the_render_workers_deadline(self) -> None:
        """A render pool waits for a worker until twice the longest render
        of the kernel seen so far: a worker's, or one in this process (the
        accuracy baseline's, before the batches or while one streams; a
        config whose worker ran past its deadline, or that was given no
        worker and that the kernel does not hold, rendered here).  The
        provider hands it on to the next batch.  A worker's source loaded
        here is no render."""
        sources = dict(enumerate(["a", "b", "c", "a", "d", "e", "f", "g"]))
        clock = [0.0]
        provider, events, pools = self._rendering_provider(
            sources,
            statuses={1: "timeout", 2: "cached", 4: "timeout"},
            clock=clock,
            # The first batch's last worker renders in 12 s, the others in 9 s.
            elapsed={size: 12.0 if size == 3 else 9.0 for size in sources},
            render_seconds={2: 11.0, 7: 20.0},
        )
        timings = iter([1.0, 2.0, 3.0, 4.0, 5.0])

        def time_candidate(
            config: helion.Config, fn: object, **kwargs: object
        ) -> float:
            if config.block_sizes[0] == 5:
                # A shape-matched accuracy baseline, compiled while the
                # batch streams.
                provider._compile_baseline_config(helion.Config(block_sizes=[7]))
            return next(timings)

        provider._benchmark_function.side_effect = time_candidate
        provider.settings.autotune_compile_timeout = 4
        log = Mock(wraps=provider.log)
        self.assertFalse(provider._render_workers_started)
        with (
            patch("time.perf_counter", lambda: clock[0]),
            patch.object(provider, "log", log),
        ):
            provider._compile_baseline_config(helion.Config(block_sizes=[6]))
            first = provider.benchmark(
                [helion.Config(block_sizes=[size]) for size in range(4)]
            )
            second = provider.benchmark(
                [helion.Config(block_sizes=[size]) for size in (5, 4)]
            )
        self.assertEqual(
            [result.status for result in first], ["ok", "ok", "ok", "deduplicated"]
        )
        self.assertEqual([result.status for result in second], ["ok", "ok"])
        self.assertEqual(
            events,
            [
                # the baseline
                ("render", 6),
                ("load", 6),
                # the first batch
                ("load", 0),
                ("render", 1),
                ("load", 1),
                ("render", 2),
                ("load", 2),
                ("load", 3),
                # the second batch, with a baseline while it streams
                ("load", 5),
                ("render", 7),
                ("load", 7),
                ("render", 4),
                ("load", 4),
            ],
        )
        first_pool, second_pool = pools
        # The first batch starts from the baseline's 7.5 s render (with its
        # load); then the first worker's 9 s render counts, then the
        # parent's 11.5 s render of the config left without a worker.
        self.assertEqual(first_pool.started_from, 7.5)
        self.assertEqual(
            [future.timeout for future in first_pool.futures], [15.0, 18.0, 18.0, 23.0]
        )
        # The batch started render workers: the simplification of the
        # search's selection may start some too (``comparison_render_jobs``).
        self.assertTrue(provider._render_workers_started)
        # The next batch starts from the first batch's last worker's 12 s
        # render; the baseline's 20.5 s render in the middle of the batch
        # counts for the worker taken after it.
        self.assertEqual(second_pool.started_from, 12.0)
        self.assertEqual(
            [future.timeout for future in second_pool.futures], [24.0, 41.0]
        )
        self.assertEqual(provider._longest_render_seconds, 20.5)
        messages = "\n".join(str(call.args[0]) for call in log.call_args_list)
        for seconds in (18, 41):
            self.assertEqual(
                messages.count(
                    f"Render worker exceeded {seconds}s "
                    "(twice the longest render so far)"
                ),
                1,
            )

    def test_trial_timestamps_track_measurements_and_new_source_aliases(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec.backend = SimpleNamespace(
            generated_source_hash=lambda fn: fn.source_hash,
            should_deduplicate_generated_sources=lambda config_spec: True,
        )
        clock = [0.0]

        def compile_config(config, allow_print):
            def fn():
                return None

            index = config.block_sizes[0]
            fn.source_hash = "shared" if index in (1, 3) else str(index)
            return fn

        def benchmark(config, fn):
            clock[0] += 10.0
            return math.inf if config.block_sizes[0] == 2 else 1.0

        provider.kernel.compile_config = compile_config
        configs = [helion.Config(block_sizes=[index]) for index in range(1, 5)]
        with (
            patch("time.perf_counter", lambda: clock[0]),
            patch.object(provider, "_benchmark_function", side_effect=benchmark),
            patch.object(provider.log, "register_config", side_effect=repr),
            patch.object(provider.log, "record_autotune_entry") as record_entry,
        ):
            first = provider.benchmark(configs[:2])
            clock[0] = 100.0
            second = provider.benchmark(configs[2:])

        self.assertEqual([result.status for result in first], ["ok", "error"])
        self.assertEqual([result.completed_at for result in first], [10.0, 20.0])
        self.assertEqual([result.status for result in second], ["deduplicated", "ok"])
        self.assertEqual([result.completed_at for result in second], [100.0, 110.0])
        terminal_entries = {
            call.args[0].config: call.args[0]
            for call in record_entry.call_args_list
            if call.args[0].status != "started"
        }
        for result in [*first, *second]:
            self.assertEqual(
                terminal_entries[result.config].completed_at, result.completed_at
            )

    def test_compile_config_failure_has_unstarted_source_evidence(self) -> None:
        provider = self._make_stub_provider()
        provider.settings.autotune_progress_bar = False
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                classify_autotune_exception=lambda error: None,
                generated_source_hash=lambda fn: fn.source_hash,
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )

        def compile_config(config, allow_print):
            block_size = config.get("block_sizes")[0]
            if block_size == 2:
                raise RuntimeError("simulated compile_config failure")

            def fn():
                return None

            fn.source_hash = str(block_size) * 64
            return fn

        def benchmark(config, fn):
            provider._autotune_metrics.num_configs_tested += 1
            return 1.0

        provider.kernel.compile_config = compile_config
        configs = [
            helion.Config(block_sizes=[1]),
            helion.Config(block_sizes=[2]),
            helion.Config(block_sizes=[3]),
        ]
        failed_config = configs[1]
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        base_path = Path(tmpdir.name) / "autotune"
        metadata = KernelMetadata(kernel_source="source")

        with (
            provider.log.autotune_logging(
                str(base_path), metadata, collect_dataset=True
            ),
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function",
                side_effect=benchmark,
            ),
        ):
            results = provider.benchmark(configs)

        with base_path.with_suffix(".csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        with base_path.with_suffix(".sources.csv").open(newline="") as handle:
            source_rows = list(csv.DictReader(handle))
        metadata_record = json.loads(base_path.with_suffix(".meta.jsonl").read_text())
        failed_id = canonical_config_id(failed_config)

        self.assertEqual([result.status for result in results], ["ok", "error", "ok"])
        self.assertEqual(
            set(metadata_record["configs"]),
            set(map(canonical_config_id, configs)),
        )
        self.assertEqual(len(rows), len(source_rows))
        self.assertEqual(
            [row["status"] for row in rows if row["config_id"] == failed_id],
            ["error"],
        )
        failed_source_hash = next(
            row["source_hash"] for row in source_rows if row["config_id"] == failed_id
        )
        self.assertEqual(
            failed_source_hash, _compile_config_failure_source_hash(failed_config)
        )
        failed_member = PopulationMember(
            results[1].fn,
            [results[1].perf],
            [],
            failed_config,
            status=results[1].status,
        )
        search = LFBOPatternSearch.__new__(LFBOPatternSearch)
        search.config_spec = provider.config_spec
        self.assertEqual(
            search._flash_terminal_member_result(failed_member)["source_hash"],
            failed_source_hash,
        )
        self.assertEqual(
            sum(row["status"] == "started" for row in rows),
            provider._autotune_metrics.num_configs_tested,
        )
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 1)
        self.assertEqual(
            len({row["source_hash"] for row in source_rows}),
            provider._autotune_metrics.num_unique_sources,
        )

    def test_all_compile_failures_after_success_keep_prior_result(self) -> None:
        provider = self._make_stub_provider()
        provider.settings.autotune_progress_bar = False
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                classify_autotune_exception=lambda error: None,
                generated_source_hash=lambda fn: fn.source_hash,
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        fail_compilation = False

        def compile_config(config, allow_print):
            if fail_compilation:
                raise RuntimeError("simulated terminal compile failure")

            def fn():
                return None

            fn.source_hash = "a" * 64
            return fn

        provider.kernel.compile_config = compile_config
        initial_config = helion.Config(block_sizes=[1])
        failed_configs = [
            helion.Config(block_sizes=[2]),
            helion.Config(block_sizes=[3]),
        ]
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        base_path = Path(tmpdir.name) / "autotune"
        metadata = KernelMetadata(kernel_source="source")

        with (
            provider.log.autotune_logging(
                str(base_path), metadata, collect_dataset=True
            ),
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ),
        ):
            initial_result = provider.benchmark([initial_config])
            fail_compilation = True
            failed_results = provider.benchmark(failed_configs)

        with base_path.with_suffix(".csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        with base_path.with_suffix(".sources.csv").open(newline="") as handle:
            source_rows = list(csv.DictReader(handle))
        failed_ids = set(map(canonical_config_id, failed_configs))

        self.assertEqual([result.status for result in initial_result], ["ok"])
        self.assertEqual(
            [result.status for result in failed_results], ["error", "error"]
        )
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 2)
        self.assertEqual(
            {
                row["config_id"]
                for row in rows
                if row["status"] == "error" and row["config_id"] in failed_ids
            },
            failed_ids,
        )
        self.assertFalse(
            any(
                row["status"] == "started" and row["config_id"] in failed_ids
                for row in rows
            )
        )
        self.assertEqual(
            {
                row["source_hash"]
                for row in source_rows
                if row["config_id"] in failed_ids
            },
            {_compile_config_failure_source_hash(config) for config in failed_configs},
        )

    def test_initial_all_compile_failures_still_raise(self) -> None:
        provider = self._make_stub_provider()
        provider.settings.autotune_progress_bar = False
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                classify_autotune_exception=lambda error: None,
                generated_source_hash=lambda fn: fn.source_hash,
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )

        def compile_config(config, allow_print):
            raise RuntimeError("simulated initial compile failure")

        provider.kernel.compile_config = compile_config
        configs = [
            helion.Config(block_sizes=[1]),
            helion.Config(block_sizes=[2]),
        ]
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        base_path = Path(tmpdir.name) / "autotune"
        metadata = KernelMetadata(kernel_source="source")

        with (
            provider.log.autotune_logging(
                str(base_path), metadata, collect_dataset=True
            ),
            self.assertRaisesRegex(RuntimeError, "simulated initial compile failure"),
        ):
            provider.benchmark(configs)

        with base_path.with_suffix(".csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        failed_ids = set(map(canonical_config_id, configs))
        self.assertEqual(provider._autotune_metrics.num_compile_failures, 2)
        self.assertEqual(
            {row["config_id"] for row in rows if row["status"] == "error"},
            failed_ids,
        )

    def test_invalidated_effective_source_rejects_later_alias(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: fn.source_hash,
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )

        def compile_config(config, allow_print):
            def fn():
                return None

            fn.source_hash = "shared"
            return fn

        provider.kernel.compile_config = compile_config
        representative = helion.Config(block_sizes=[1])
        later_alias = helion.Config(block_sizes=[2])
        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            return_value=1.0,
        ) as benchmark:
            first = provider.benchmark([representative])
            provider.invalidate_effective_source_hash("shared")
            alias = provider.benchmark([later_alias])

        benchmark.assert_called_once()
        self.assertEqual(first[0].status, "ok")
        self.assertEqual(alias[0].status, "source_rejected")
        self.assertEqual(alias[0].perf, math.inf)
        self.assertFalse(provider.has_measured_source_hash("shared"))

    def test_same_batch_source_alias_is_not_logged_as_benchmarked(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "shared",
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        representative = helion.Config(block_sizes=[1])
        alias = helion.Config(block_sizes=[2])

        def benchmark(config, fn):
            provider._autotune_metrics.num_configs_tested += 1
            return 1.0

        with (
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function",
                side_effect=benchmark,
            ),
            patch.object(
                provider.log,
                "register_config",
                side_effect=lambda config: (
                    "representative" if config is representative else "alias"
                ),
            ),
            patch.object(provider.log, "record_autotune_entry") as record_entry,
        ):
            results = provider.benchmark([representative, alias])

        entries = [call.args[0] for call in record_entry.call_args_list]
        self.assertEqual([result.status for result in results], ["ok", "deduplicated"])
        self.assertEqual(
            [entry.status for entry in entries if entry.config is representative],
            ["started", "ok"],
        )
        self.assertEqual(
            [entry.status for entry in entries if entry.config is alias],
            ["deduplicated"],
        )
        self.assertEqual(provider._autotune_metrics.num_configs_tested, 1)
        self.assertEqual(provider._autotune_metrics.num_source_deduplications, 1)

    def test_compiler_seed_alias_marks_source_for_timeout_retry(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=3,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "shared",
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        representative = helion.Config(block_sizes=[1])
        compiler_seed_alias = helion.Config(block_sizes=[2])
        provider.set_compiler_seed_configs([compiler_seed_alias])

        # Without a precompile pool the representative is timed before the
        # alias is compiled, so its source is not yet known to be a compiler
        # seed's; the alias then reuses the representative's measurement.
        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            return_value=1.0,
        ) as benchmark:
            results = provider.benchmark([representative, compiler_seed_alias])

        self.assertEqual([result.perf for result in results], [1.0, 1.0])
        self.assertEqual([result.status for result in results], ["ok", "deduplicated"])
        benchmark.assert_called_once_with(representative, results[0].fn)

        # When the representative fails, the compiler seed alias is timed on
        # its own and marks the shared source for the timeout retry.
        provider._effective_source_hashes.clear()
        provider._effective_source_results.clear()
        provider._compiler_seed_source_hashes.clear()
        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            side_effect=[math.inf, 1.0],
        ) as benchmark:
            results = provider.benchmark([representative, compiler_seed_alias])

        self.assertEqual([result.perf for result in results], [1.0, 1.0])
        self.assertEqual(
            [call.kwargs for call in benchmark.call_args_list],
            [{}, {"effective_source_hash": "shared"}],
        )
        self.assertEqual(
            [call.args[0] for call in benchmark.call_args_list],
            [representative, compiler_seed_alias],
        )

    def test_compiler_seed_source_provenance_survives_batches(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=3,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "shared",
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        compiler_seed = helion.Config(block_sizes=[1])
        later_alias = helion.Config(block_sizes=[2])
        provider.set_compiler_seed_configs([compiler_seed])

        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            side_effect=(math.inf, 1.0),
        ) as benchmark:
            first = provider.benchmark([compiler_seed])
            second = provider.benchmark([later_alias])

        self.assertEqual(first[0].perf, math.inf)
        self.assertEqual(second[0].perf, 1.0)
        self.assertEqual(
            benchmark.call_args_list[1],
            unittest.mock.call(
                later_alias,
                second[0].fn,
                effective_source_hash="shared",
            ),
        )

    def test_disabled_compiler_seed_retry_does_not_register_seeds(self) -> None:
        provider = self._make_stub_provider()
        seed = helion.Config(block_sizes=[1])

        provider.set_compiler_seed_configs([seed])

        self.assertFalse(provider._is_compiler_seed_config(seed))
        self.assertEqual(provider._compiler_seed_configs, set())

    def test_effective_source_aliases_remain_positional_after_budget_expiry(
        self,
    ) -> None:
        provider = self._make_stub_provider()

        def generated_source_hash(fn):
            return fn.source_hash

        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=generated_source_hash,
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )

        def compile_config(config, allow_print):
            def fn():
                return None

            block_size = config.get("block_sizes")[0]
            fn.source_hash = "first" if block_size == 1 else "shared-tail"
            return fn

        provider.kernel.compile_config = compile_config
        benchmark_count = [0]
        provider.set_budget_exceeded_fn(lambda: benchmark_count[0] >= 1)

        def counting_benchmark(self_, config, fn):
            benchmark_count[0] += 1
            return 1.0

        configs = [
            helion.Config(block_sizes=[1]),
            helion.Config(block_sizes=[2]),
            helion.Config(block_sizes=[3]),
        ]
        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            new=counting_benchmark,
        ):
            results = provider.benchmark(configs)

        self.assertEqual([result.perf for result in results], [1.0, math.inf, math.inf])
        self.assertEqual(
            [result.status for result in results], ["ok", "skipped", "skipped"]
        )
        self.assertEqual([result.config for result in results], configs)
        self.assertEqual(provider._autotune_metrics.num_source_deduplications, 0)

    def test_backend_policy_can_disable_effective_source_dedup(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=False,
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "shared",
                should_deduplicate_generated_sources=lambda config_spec: False,
            ),
        )
        configs = [
            helion.Config(block_sizes=[1]),
            helion.Config(block_sizes=[2]),
        ]
        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            side_effect=(1.0, 2.0),
        ) as benchmark:
            results = provider.benchmark(configs)

        self.assertEqual(benchmark.call_count, 2)
        self.assertEqual([result.perf for result in results], [1.0, 2.0])
        self.assertEqual(provider._autotune_metrics.num_unique_sources, 0)
        self.assertEqual(provider._autotune_metrics.num_source_deduplications, 0)

    def test_failed_effective_source_is_retried(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "shared",
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        configs = [helion.Config(block_sizes=[1])]
        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            side_effect=(math.inf, 1.0),
        ) as benchmark:
            first = provider.benchmark(configs)
            second = provider.benchmark(configs)

        self.assertEqual(benchmark.call_count, 2)
        self.assertEqual(first[0].status, "error")
        self.assertEqual(second[0].status, "ok")

    def test_failed_effective_source_retries_alias_independently(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "shared",
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        representative = helion.Config(block_sizes=[1])
        alias = helion.Config(block_sizes=[2])

        def benchmark(config, fn):
            provider._autotune_metrics.num_configs_tested += 1
            if config is representative:
                provider._record_worker_failure(config, "timeout")
                return math.inf
            return 1.0

        with (
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function",
                side_effect=benchmark,
            ) as benchmark_mock,
            patch.object(
                provider.log,
                "register_config",
                side_effect=lambda config: (
                    "representative" if config is representative else "alias"
                ),
            ),
            patch.object(provider.log, "record_autotune_entry") as record_entry,
        ):
            results = provider.benchmark([representative, alias])

        entries = [call.args[0] for call in record_entry.call_args_list]
        self.assertEqual(benchmark_mock.call_count, 2)
        self.assertEqual([result.status for result in results], ["deduplicated", "ok"])
        self.assertEqual(
            [entry.status for entry in entries if entry.config == representative],
            ["started", "timeout", "deduplicated"],
        )
        self.assertEqual(
            [entry.status for entry in entries if entry.config is alias],
            ["started", "ok"],
        )
        self.assertEqual(
            [entry.perf_ms for entry in entries if entry.status == "deduplicated"],
            [1.0],
        )
        self.assertEqual(
            {entry.source_hash for entry in entries},
            {"shared"},
        )
        self.assertEqual(provider._autotune_metrics.num_configs_tested, 2)
        self.assertEqual(provider._autotune_metrics.num_worker_failures, 1)
        self.assertEqual(provider._autotune_metrics.num_source_deduplications, 1)

    def test_equal_failed_configs_each_receive_source_repair(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "shared",
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        configs = [helion.Config(block_sizes=[1]) for _ in range(3)]
        calls = 0

        def benchmark(config, fn):
            nonlocal calls
            calls += 1
            provider._autotune_metrics.num_configs_tested += 1
            if calls < 3:
                provider._record_worker_failure(config, "timeout")
                return math.inf
            return 1.0

        with (
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function",
                side_effect=benchmark,
            ),
            patch.object(
                provider.log,
                "register_config",
                side_effect=("first", "second", "third"),
            ),
            patch.object(provider.log, "record_autotune_entry") as record_entry,
        ):
            results = provider.benchmark(configs)

        self.assertEqual(
            [result.status for result in results],
            ["deduplicated", "deduplicated", "ok"],
        )
        self.assertEqual(provider._autotune_metrics.num_source_deduplications, 2)
        self.assertEqual(
            sum(
                call.args[0].status == "deduplicated"
                for call in record_entry.call_args_list
            ),
            2,
        )

    def test_later_batch_repairs_failed_effective_source(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "shared",
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        representative = helion.Config(block_sizes=[1])
        alias = helion.Config(block_sizes=[2])

        def benchmark(config, fn):
            provider._autotune_metrics.num_configs_tested += 1
            if config is representative:
                provider._record_worker_failure(config, "timeout")
                return math.inf
            return 1.0

        with (
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function",
                side_effect=benchmark,
            ),
            patch.object(
                provider.log,
                "register_config",
                side_effect=("representative", "alias"),
            ),
            patch.object(provider.log, "record_autotune_entry") as record_entry,
        ):
            provider._autotune_metrics.num_generations = 3
            failed = provider.benchmark([representative])
            provider._autotune_metrics.num_generations = 4
            succeeded = provider.benchmark([alias])

        repairs = provider.take_effective_source_repairs()
        representative_entries = [
            call.args[0]
            for call in record_entry.call_args_list
            if call.args[0].config == representative
        ]
        self.assertEqual(failed[0].status, "timeout")
        self.assertEqual(succeeded[0].status, "ok")
        self.assertEqual(repairs[representative].status, "deduplicated")
        self.assertEqual(repairs[representative].perf, 1.0)
        self.assertEqual(
            [entry.status for entry in representative_entries],
            ["started", "timeout", "deduplicated"],
        )
        self.assertEqual(
            [entry.generation for entry in representative_entries],
            [3, 3, 4],
        )
        alias_entries = [
            call.args[0]
            for call in record_entry.call_args_list
            if call.args[0].config == alias
        ]
        self.assertEqual(
            [(entry.status, entry.generation) for entry in alias_entries],
            [("started", 4), ("ok", 4)],
        )

    def test_lfbo_source_repair_updates_prior_surrogate_target(self) -> None:
        config = helion.Config(block_sizes=[1])
        member = PopulationMember(
            fn=lambda: None,
            perfs=[math.inf],
            flat_values=[],
            config=config,
            status="timeout",
        )
        replacement_fn = Mock()
        replacement_fn.source_hash = "shared"
        repair = SimpleNamespace(
            config=config,
            fn=replacement_fn,
            perf=1.0,
            status="deduplicated",
            compile_time=None,
        )
        search = LFBOPatternSearch.__new__(LFBOPatternSearch)
        search.population = [member]
        search._compiler_seed_members = []
        search._benchmarked_members = {}
        search._pinned_finalist_configs = set()
        search._pinned_finalist_members = {}
        search.config_spec = SimpleNamespace(
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: getattr(fn, "source_hash", None),
                # (a search that keeps its aliases records a repaired member)
                collapses_generated_source_aliases=lambda config_spec: False,
            )
        )
        search.train_configs = [copy.deepcopy(config)]
        search.train_source_hashes = [None]
        search.train_y = [math.inf]

        search._apply_effective_source_repairs({config: repair}, [])

        self.assertEqual(member.perfs, [1.0])
        self.assertIs(member.fn, replacement_fn)
        self.assertEqual(member.status, "deduplicated")
        self.assertEqual(search.train_y, [1.0])
        self.assertEqual(search.train_source_hashes, ["shared"])

    def test_completed_benchmark_is_logged_before_later_exception(self) -> None:
        provider = self._make_stub_provider()
        first = helion.Config(block_sizes=[1])
        second = helion.Config(block_sizes=[2])

        with (
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function",
                side_effect=(1.0, RuntimeError("boom")),
            ),
            patch.object(
                provider.log,
                "register_config",
                side_effect=("first", "second"),
            ),
            patch.object(provider.log, "record_autotune_entry") as record_entry,
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            provider.benchmark([first, second])

        first_entries = [
            call.args[0]
            for call in record_entry.call_args_list
            if call.args[0].config is first
        ]
        self.assertEqual([entry.status for entry in first_entries], ["started", "ok"])
        self.assertEqual(first_entries[-1].perf_ms, 1.0)

    def test_failed_benchmark_is_logged_before_later_exception(self) -> None:
        provider = self._make_stub_provider()
        first = helion.Config(block_sizes=[1])
        second = helion.Config(block_sizes=[2])

        def benchmark(config, fn):
            provider._autotune_metrics.num_configs_tested += 1
            if config is first:
                provider._record_worker_failure(config, "timeout")
                return math.inf
            raise RuntimeError("boom")

        with (
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function",
                side_effect=benchmark,
            ),
            patch.object(
                provider.log,
                "register_config",
                side_effect=("first", "second"),
            ),
            patch.object(provider.log, "record_autotune_entry") as record_entry,
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            provider.benchmark([first, second])

        first_entries = [
            call.args[0]
            for call in record_entry.call_args_list
            if call.args[0].config is first
        ]
        self.assertEqual(
            [entry.status for entry in first_entries], ["started", "timeout"]
        )

    def test_accuracy_failure_invalidates_effective_source_aliases(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "shared",
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        invalid = helion.Config(block_sizes=[1])
        alias = helion.Config(block_sizes=[2])

        def fail_accuracy(config, fn):
            provider._autotune_metrics.num_configs_tested += 1
            provider._record_accuracy_failure(config)
            return math.inf

        with (
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function",
                side_effect=fail_accuracy,
            ) as benchmark,
            patch.object(
                provider.log,
                "register_config",
                side_effect=lambda config: "invalid" if config is invalid else "alias",
            ),
            patch.object(provider.log, "record_autotune_entry") as record_entry,
        ):
            results = provider.benchmark([invalid, alias])

        entries = [call.args[0] for call in record_entry.call_args_list]
        benchmark.assert_called_once_with(invalid, results[0].fn)
        self.assertEqual(
            [result.status for result in results],
            ["accuracy_error", "source_rejected"],
        )
        self.assertEqual([result.perf for result in results], [math.inf, math.inf])
        self.assertEqual(
            [entry.status for entry in entries if entry.config is invalid],
            ["started", "accuracy_error"],
        )
        self.assertEqual(
            [entry.status for entry in entries if entry.config is alias],
            ["source_rejected"],
        )
        self.assertEqual(provider._autotune_metrics.num_configs_tested, 1)
        self.assertEqual(provider._autotune_metrics.num_accuracy_failures, 1)
        self.assertEqual(provider._autotune_metrics.num_source_deduplications, 1)
        self.assertEqual(provider._invalid_effective_source_hashes, {"shared"})

    def test_accuracy_status_remains_error_when_source_dedup_is_disabled(self) -> None:
        provider = self._make_stub_provider()
        config = helion.Config(block_sizes=[1])

        def fail_accuracy(config, fn):
            provider._autotune_metrics.num_configs_tested += 1
            provider._record_accuracy_failure(config)
            return math.inf

        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            side_effect=fail_accuracy,
        ):
            result = provider.benchmark([config])[0]

        self.assertEqual(result.status, "error")
        self.assertEqual(provider._autotune_metrics.num_accuracy_failures, 1)
        self.assertEqual(provider._invalid_effective_source_hashes, set())

    def test_prior_accuracy_failure_does_not_poison_later_source(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: fn.source_hash,
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        source_hashes = iter(("inaccurate", "timed-out"))

        def compile_config(config, allow_print):
            fn = Mock()
            fn.source_hash = next(source_hashes)
            return fn

        provider.kernel.compile_config = compile_config
        config = helion.Config(block_sizes=[1])
        calls = 0

        def fail_differently(config, fn):
            nonlocal calls
            calls += 1
            provider._autotune_metrics.num_configs_tested += 1
            if calls == 1:
                provider._record_accuracy_failure(config)
            else:
                provider._record_worker_failure(config, "timeout")
            return math.inf

        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            side_effect=fail_differently,
        ):
            first = provider.benchmark([config])[0]
            second = provider.benchmark([config])[0]

        self.assertEqual(first.status, "accuracy_error")
        self.assertEqual(second.status, "timeout")
        self.assertEqual(provider._invalid_effective_source_hashes, {"inaccurate"})

    def test_effective_source_dedup_is_disabled_for_distributed(self) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            backend=SimpleNamespace(
                should_deduplicate_generated_sources=lambda config_spec: True
            )
        )
        with patch(
            "helion.autotuner.benchmark_provider.dist.is_initialized",
            return_value=True,
        ):
            self.assertFalse(provider._effective_source_dedup_enabled())

    def test_cute_backend_reports_attached_generated_source_hash(self) -> None:
        from helion._compiler.cute.backend import CuteBackend

        backend = CuteBackend()
        compiled = SimpleNamespace(
            __name__="kernel",
            __globals__={
                "_helion_kernel": SimpleNamespace(_helion_cute_source_hash="source-abc")
            },
        )
        self.assertEqual(backend.generated_source_hash(compiled), "source-abc")
        self.assertIsNone(backend.generated_source_hash(SimpleNamespace()))
        self.assertTrue(
            backend.should_deduplicate_generated_sources(_cute_flash_test_config_spec())
        )
        # Every CuTe search times a generated source once, not only flash.
        self.assertTrue(
            backend.should_deduplicate_generated_sources(
                SimpleNamespace(cute_flash_search_enabled=False)
            )
        )

    def test_benchmark_provider_short_circuits_compile_loop(self) -> None:
        """``LocalBenchmarkProvider.benchmark`` must stop compiling
        configs once ``budget_exceeded_fn`` returns ``True`` from inside
        the compile loop, and still return one ``BenchmarkResult`` per
        input config so callers receive a positionally-aligned list.
        """
        from helion.autotuner.benchmark_provider import BenchmarkResult
        from helion.autotuner.benchmark_provider import LocalBenchmarkProvider

        provider = self._make_stub_provider()

        compiled_count = [0]
        budget_calls = [0]

        original_compile = provider.kernel.compile_config

        def counting_compile(config, allow_print):
            compiled_count[0] += 1
            return original_compile(config, allow_print)

        provider.kernel.compile_config = counting_compile

        def budget_check():
            budget_calls[0] += 1
            return compiled_count[0] >= 2

        provider.set_budget_exceeded_fn(budget_check)

        from helion.runtime.config import Config

        configs = [Config() for _ in range(5)]

        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            return_value=0.001,
        ):
            results = provider.benchmark(configs)

        self.assertEqual(len(results), len(configs))
        compiled_finite = sum(1 for r in results if math.isfinite(r.perf))
        self.assertLessEqual(compiled_count[0], 2)
        self.assertLessEqual(compiled_finite, compiled_count[0])
        for r in results[compiled_count[0] :]:
            self.assertEqual(r.status, "skipped")
            self.assertEqual(r.perf, float("inf"))
        for r in results:
            self.assertIsInstance(r, BenchmarkResult)
        # The hook must actually fire; without it the loop wouldn't break.
        self.assertGreater(budget_calls[0], 0)

    def test_benchmark_provider_short_circuits_benchmark_loop(self) -> None:
        """If the budget fires partway through the batch, the remaining
        configs must come back as ``perf=inf, status="skipped"`` slots while
        the earlier benchmarked configs keep their measured perf.
        """
        from helion.autotuner.benchmark_provider import BenchmarkResult
        from helion.autotuner.benchmark_provider import LocalBenchmarkProvider

        provider = self._make_stub_provider()

        # All compiles succeed; budget stays clear during compilation.
        benchmark_count = [0]

        def budget_check():
            # Trip the budget after 2 benchmark calls.
            return benchmark_count[0] >= 2

        provider.set_budget_exceeded_fn(budget_check)

        def counting_benchmark(self_, config, fn):
            benchmark_count[0] += 1
            return 0.001

        from helion.runtime.config import Config

        configs = [Config() for _ in range(5)]

        with patch.object(
            LocalBenchmarkProvider,
            "_benchmark_function",
            new=counting_benchmark,
        ):
            results = provider.benchmark(configs)

        self.assertEqual(len(results), len(configs))
        # At most 2 benchmarks ran (the loop checks before each call).
        self.assertLessEqual(benchmark_count[0], 2)
        # First few entries have finite measured perf.
        finite_count = sum(1 for r in results if math.isfinite(r.perf))
        self.assertEqual(finite_count, benchmark_count[0])
        # The tail entries were never attempted.
        for r in results[benchmark_count[0] :]:
            self.assertEqual(r.status, "skipped")
            self.assertEqual(r.perf, float("inf"))
        for r in results:
            self.assertIsInstance(r, BenchmarkResult)

    def test_benchmark_provider_default_hook_is_no_op(self) -> None:
        """A provider that never had its hook installed must read the
        class-level no-op default rather than raising ``AttributeError``
        on the first ``budget_exceeded_fn()`` call.
        """
        from helion.autotuner.benchmark_provider import BenchmarkProvider
        from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
        from helion.autotuner.benchmark_provider import _never_exceeded

        # Class-level default lives on the abstract base so any subclass
        # picks it up even if it forgets to call super().__init__.
        self.assertIs(BenchmarkProvider.budget_exceeded_fn, _never_exceeded)
        # Subclass instance with no __init__ work still resolves the
        # default via class-level descriptor.
        provider = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
        self.assertFalse(provider.budget_exceeded_fn())

    def test_cute_benchmark_uses_event_timed_subprocess_worker(self) -> None:
        # CuTe inherits the default (None) do_bench hooks: compiled launchers
        # run on the Torch current stream, so CUDA-event timing is accurate
        # and subprocess benchmark jobs must NOT switch to the wall-clock
        # path that charges per-launch host overhead to the kernel.
        from helion._compiler.cute.backend import CuteBackend

        backend = CuteBackend()
        self.assertIsNone(backend.get_do_bench())
        self.assertIsNone(backend.get_interleaved_bench())

        provider = self._make_stub_provider()
        provider.kernel.supports_subprocess_benchmark = lambda: True
        provider.config_spec = SimpleNamespace(backend=backend)

        self.assertTrue(provider._subprocess_benchmark_enabled())
        self.assertFalse(provider._subprocess_benchmark_uses_wall_clock())

    def test_non_cute_custom_benchmark_stays_in_process(self) -> None:
        from helion.autotuner.benchmarking import do_bench_generic

        class OtherBackend:
            @property
            def name(self) -> str:
                return "other"

            def get_do_bench(self):
                return do_bench_generic

            def prefers_wall_clock_bench(self) -> bool:
                return False

        provider = self._make_stub_provider()
        provider.kernel.supports_subprocess_benchmark = lambda: True
        provider.config_spec = SimpleNamespace(backend=OtherBackend())

        self.assertFalse(provider._subprocess_benchmark_enabled())
        self.assertFalse(provider._subprocess_benchmark_uses_wall_clock())

    def test_mtia_device_disables_subprocess_benchmark(self) -> None:
        # The MTIA runtime reserves the whole device for its first client,
        # so a spawned worker cannot open it while this process holds it.
        from helion._compiler.cute.backend import CuteBackend

        backend = CuteBackend()
        self.assertIsNone(backend.get_do_bench())

        provider = self._make_stub_provider()
        provider.kernel.supports_subprocess_benchmark = lambda: True
        provider.kernel.env = SimpleNamespace(
            process_group_name=None, device=SimpleNamespace(type="mtia")
        )
        provider.config_spec = SimpleNamespace(backend=backend)

        self.assertFalse(provider._subprocess_benchmark_enabled())

    def test_mutated_args_keep_subprocess_benchmark(self) -> None:
        # A kernel writing into an ``out`` argument (most examples) must still
        # compile and run in the killable worker: a stalled or crashing JIT of
        # one config otherwise takes down the whole autotune.
        from helion._compiler.cute.backend import CuteBackend

        provider = self._make_stub_provider()
        provider.kernel.supports_subprocess_benchmark = lambda: True
        provider.config_spec = SimpleNamespace(backend=CuteBackend())
        provider.mutated_arg_indices = [3]

        self.assertTrue(provider._subprocess_benchmark_enabled())
        self.assertTrue(provider._subprocess_accuracy_check_enabled())

    def test_missing_device_env_does_not_break_subprocess_check(self) -> None:
        # Stub kernels mock env without a device; the MTIA carve-out must
        # tolerate that instead of raising AttributeError.
        from helion._compiler.cute.backend import CuteBackend

        provider = self._make_stub_provider()
        provider.kernel.supports_subprocess_benchmark = lambda: True
        provider.config_spec = SimpleNamespace(backend=CuteBackend())

        self.assertTrue(provider._subprocess_benchmark_enabled())

    def test_exemption_is_bounded_when_nothing_compiles(self) -> None:
        """Past the budget at most three more candidates are attempted while
        nothing has been measured, and a cut batch still surfaces its first
        compile error."""
        for raise_if_no_viable_config in (False, True):
            with self.subTest(raise_if_no_viable_config=raise_if_no_viable_config):
                provider = self._make_stub_provider()
                compiles: list[helion.Config] = []

                def compile_config(config, allow_print, compiles=compiles):
                    compiles.append(config)
                    raise RuntimeError(f"nope {len(compiles)}")

                provider.kernel.compile_config = compile_config
                provider.set_budget_exceeded_fn(lambda: True)
                configs = [helion.Config(block_sizes=[i]) for i in range(1, 9)]
                if raise_if_no_viable_config:
                    with self.assertRaisesRegex(RuntimeError, "nope 1"):
                        provider.benchmark(configs, raise_if_no_viable_config=True)
                else:
                    results = provider.benchmark(
                        configs, raise_if_no_viable_config=False
                    )
                    self.assertEqual(
                        [r.status for r in results], ["error"] * 3 + ["skipped"] * 5
                    )
                    error = provider.take_no_viable_config_error()
                    self.assertIsInstance(error, RuntimeError)
                    self.assertEqual(str(error), "nope 1")
                    self.assertIs(provider.batch_first_compile_error, error)
                self.assertEqual(len(compiles), 3)

    @pytest.mark.cpu_only
    def test_a_compile_error_does_not_hide_a_reading_that_the_prelude_took(
        self,
    ) -> None:
        """A config of an earlier batch had no reading because of the benchmark
        prelude. Alone it may run, so the search ends without a config, which its
        caller repeats alone, and not with the compile error of this batch."""

        def compile_config(config, allow_print):
            raise RuntimeError("nope")

        provider = self._make_stub_provider()
        provider.kernel.compile_config = compile_config
        provider._prelude_failures = 1
        with self.assertRaises(exc.NoConfigFound) as raised:
            provider.benchmark([helion.Config(block_sizes=[1])])
        self.assertEqual(str(raised.exception.__cause__), "nope")

    @pytest.mark.cpu_only
    def test_a_batch_names_the_configs_the_backend_declined(self) -> None:
        """A config the backend declines when it generates its code is an
        error like any other compile failure, and the batch names it: nothing
        was compiled for it. Not a config that fails another way, not a
        config of the batch before, and none in a process group, whose ranks
        need not decline alike."""
        raised = {
            2: exc.InvalidConfig("an invalid config"),
            3: RuntimeError("a bug"),
            4: exc.BackendUnsupported("cute", "this structure"),
        }

        def compile_config(config, allow_print):
            error = raised.get(config.block_sizes[0])
            if error is not None:
                raise error
            return lambda *args, **kwargs: None

        def bench(self_, config, fn, **kwargs):
            self_._autotune_metrics.num_configs_tested += 1
            return 1.0

        configs = [helion.Config(block_sizes=[i]) for i in range(1, 6)]
        for group, declined in ((None, [configs[1], configs[3]]), ("ranks", [])):
            with self.subTest(process_group_name=group):
                provider = self._make_stub_provider()
                provider.kernel.compile_config = compile_config
                provider.kernel.env.process_group_name = group
                self.assertEqual(list(provider.batch_declined_configs), [])
                with patch.object(
                    LocalBenchmarkProvider, "_benchmark_function", new=bench
                ):
                    results = provider.benchmark(
                        configs, raise_if_no_viable_config=False
                    )
                    self.assertEqual(
                        [r.status for r in results],
                        ["ok", "error", "error", "error", "ok"],
                    )
                    self.assertEqual(list(provider.batch_declined_configs), declined)
                    provider.benchmark(configs[:1], raise_if_no_viable_config=False)
                self.assertEqual(list(provider.batch_declined_configs), [])

    def test_exemption_counts_runtime_failures(self) -> None:
        provider = self._make_stub_provider()
        provider.set_budget_exceeded_fn(lambda: True)
        perfs = iter([math.inf, 1.0, 1.0, 1.0])

        def bench(self_, config, fn, **kwargs):
            self_._autotune_metrics.num_configs_tested += 1
            return next(perfs)

        configs = [helion.Config(block_sizes=[i]) for i in range(1, 5)]
        with patch.object(LocalBenchmarkProvider, "_benchmark_function", new=bench):
            results = provider.benchmark(configs, raise_if_no_viable_config=False)
        # The first attempt fails at runtime and uses one exemption; the
        # second succeeds; nothing more is attempted.
        self.assertEqual(
            [r.status for r in results], ["error", "ok", "skipped", "skipped"]
        )

    def _rank_batch(
        self,
        pool,
        peer,
        compile_config=None,
        budget_exceeded=None,
        sizes=(1, 2),
        measured=0,
        **kwargs,
    ):
        """One rank's batch of a config per block size of a kernel in the
        process group "ranks", where ``peer(position, obj)`` is what the
        other rank gathers at this rank's collective number ``position``, of
        ``obj``. The rank's search has ``measured`` successful measurements
        before the batch, and a config that reaches the timing reads 1.0 ms.
        Returns the provider, the statuses the batch returned or the error
        it raised, and what this rank gathered."""
        provider = self._make_stub_provider()
        provider.kernel.env = SimpleNamespace(process_group_name="ranks")
        provider._autotune_metrics.num_successful_candidate_measurements = measured
        if compile_config is not None:
            provider.kernel.compile_config = compile_config
        if budget_exceeded is not None:
            provider.set_budget_exceeded_fn(budget_exceeded)
        gathered: list[object] = []

        def all_gather_object(obj, process_group_name):
            self.assertEqual(process_group_name, "ranks")
            gathered.append(copy.deepcopy(obj))
            return [obj, peer(len(gathered) - 1, obj)]

        def timed(self_, config, fn, **kwargs):
            self_._autotune_metrics.num_configs_tested += 1
            return 1.0

        with contextlib.ExitStack() as stack:
            if pool:
                stack.enter_context(_enable_pool_path(provider))
            stack.enter_context(
                patch(
                    "helion.autotuner.benchmark_provider.all_gather_object",
                    side_effect=all_gather_object,
                )
            )
            stack.enter_context(
                patch.object(LocalBenchmarkProvider, "_benchmark_function", new=timed)
            )
            try:
                results = provider.benchmark(
                    [helion.Config(block_sizes=[size]) for size in sizes], **kwargs
                )
            except RuntimeError as error:
                return provider, error, gathered
        return provider, [result.status for result in results], gathered

    @staticmethod
    def _no_code(config, allow_print):
        raise RuntimeError(f"no code for {config.block_sizes[0]}")

    @staticmethod
    def _peer_that_compiled_everything(position, obj):
        """What a rank gathers on which every config compiled: no failed
        config, no error to share, and this rank's budget and timing answers
        (the budget is not exceeded where this peer is used)."""
        if isinstance(obj, list):
            return []
        return None if isinstance(obj, str) else obj

    @pytest.mark.cpu_only
    def test_a_rank_that_compiled_nothing_raises_past_the_batch_collectives(
        self,
    ) -> None:
        """A rank of a process group on which no config of the batch compiled
        raises that error when the batch ends, past the collectives a rank
        joins that keeps the error (``raise_if_no_viable_config=False``). It
        used to raise at the last config, ahead of the gather of the configs
        whose code generation failed (and, with a pool, of the one past the
        timing loop), where a peer that compiled the config waited for it."""
        for pool in (False, True):
            with self.subTest(pool=pool):
                keeps, kept, joined = self._rank_batch(
                    pool,
                    self._peer_that_compiled_everything,
                    self._no_code,
                    raise_if_no_viable_config=False,
                )
                self.assertEqual(kept, ["error", "error"])
                self.assertEqual(
                    str(keeps.take_no_viable_config_error()), "no code for 2"
                )
                # The budget is asked before each compile: within it, exempt
                # while nothing is measured, and with a pool whether this
                # rank compiled the config before, which it never did. A
                # streamed config is a unit of its own, and a pool's batch
                # is one unit, with a gather of its own past the timing
                # loop. The batch ends with the error this rank shares.
                step = (False, True, False if pool else None)
                self.assertEqual(
                    joined,
                    [
                        *([step, step, [0, 1], {}] if pool else [step, [0], step, [1]]),
                        "RuntimeError: no code for 2",
                    ],
                )

                raises, raised, gathered = self._rank_batch(
                    pool, self._peer_that_compiled_everything, self._no_code
                )
                # The error of the last config, as before, and not kept too.
                self.assertIsInstance(raised, RuntimeError)
                self.assertEqual(str(raised), "no code for 2")
                self.assertIsNone(raises.take_no_viable_config_error())
                self.assertEqual(gathered, joined)

    @pytest.mark.cpu_only
    def test_the_ranks_share_the_no_viable_config_error(self) -> None:
        """A rank whose configs all compiled, in a batch whose configs all
        failed on a peer, raises (or keeps) an ``AutotuneError`` naming the
        peer's error, where it used to return the batch and go on with a
        search the peer had left, into collectives the peer never joined.
        A batch in which a config compiled on every rank shares no error."""
        message = (
            "No config compiled on every rank of the process group; on a peer "
            "rank: RuntimeError: no code for 2"
        )

        def kind(obj):
            return "error" if obj is None or isinstance(obj, str) else type(obj)

        for pool in (False, True):
            with self.subTest(pool=pool):
                _, _, failing = self._rank_batch(
                    pool, self._peer_that_compiled_everything, self._no_code
                )

                def peer_that_compiled_nothing(position, obj, failing=failing):
                    # An IndexError here is a collective that rank never
                    # joins: the wait of a peer in a real process group.
                    self.assertEqual(kind(obj), kind(failing[position]))
                    return failing[position]

                raises, raised, gathered = self._rank_batch(
                    pool, peer_that_compiled_nothing
                )
                self.assertIsInstance(raised, exc.AutotuneError)
                self.assertEqual(str(raised), message)
                # After NoConfigFound a caller may go on (a best-of-K trial,
                # a stage of the LLM-seeded hybrid), which the peer's compile
                # error does not let its rank do.
                self.assertNotIsInstance(raised, exc.NoConfigFound)
                self.assertIsNone(raises.take_no_viable_config_error())
                # Each collective of this rank pairs with one of that rank's,
                # and its last one holds no error of its own.
                self.assertEqual(len(gathered), len(failing))
                self.assertIsNone(gathered[-1])

                keeps, kept, _ = self._rank_batch(
                    pool, peer_that_compiled_nothing, raise_if_no_viable_config=False
                )
                self.assertEqual(kept, ["peer_compilation_fail"] * 2)
                error = keeps.take_no_viable_config_error()
                self.assertIsInstance(error, exc.AutotuneError)
                self.assertEqual(str(error), message)

                # Both configs compile on both ranks and are timed.
                _, timed, gathered = self._rank_batch(pool, lambda position, obj: obj)
                self.assertEqual(timed, ["ok", "ok"])
                self.assertEqual([obj for obj in gathered if kind(obj) == "error"], [])

    @pytest.mark.cpu_only
    def test_a_compile_error_that_cannot_be_formatted_is_shared(self) -> None:
        """The error a rank shares is read as the compile-failure report
        reads it: an error whose ``__str__`` raises is raised as it is, past
        the gather, where formatting it would have raised ahead of it."""

        class Unprintable(RuntimeError):
            def __str__(self) -> str:
                raise ValueError("no message")

        error = Unprintable("no code")

        def compile_config(config, allow_print):
            raise error

        _, raised, gathered = self._rank_batch(
            False, self._peer_that_compiled_everything, compile_config
        )
        self.assertIs(raised, error)
        self.assertEqual(gathered[-1], "Unprintable: no code")

    @pytest.mark.cpu_only
    def test_the_ranks_agree_on_a_step_past_the_budget(self) -> None:
        """Past the budget a few more configs compile while nothing is
        measured, with a pool only while the batch has compiled nothing. A
        rank read that from its own compiled configs. One that had compiled
        a config stopped where a peer on which that config failed went on,
        and then met, among the peer's failed configs, one it had never
        attempted (``KeyError``). And where each rank had compiled a config
        the other had not, both stopped ahead of a config that compiles on
        both, with nothing left to time. The step is exempt on every rank
        while no config has compiled on every rank, and while a rank has
        nothing measured."""
        attempted: list[int] = []

        def peer(compiled_last, failed):
            """A peer that, at the budget step of this rank's compile number
            ``k``, has compiled the config before it or not
            (``compiled_last[k]``), and whose code generation failed for the
            batch indices ``failed``."""
            steps = iter(compiled_last)

            def answer(position, obj):
                if isinstance(obj, tuple):
                    return (*obj[:2], None if obj[2] is None else next(steps))
                return failed if isinstance(obj, list) else obj

            return answer

        def compiles(failing=()):
            def compile_config(config, allow_print):
                attempted.append(config.block_sizes[0])
                if config.block_sizes[0] in failing:
                    raise RuntimeError(f"no code for {config.block_sizes[0]}")
                return lambda *args, **kwargs: None

            return compile_config

        # Both configs compile here and fail on the peer; the budget runs
        # out after the first compile.
        _, statuses, gathered = self._rank_batch(
            True,
            peer([False, False], failed=[0, 1]),
            compiles(),
            budget_exceeded=lambda: bool(attempted),
            raise_if_no_viable_config=False,
        )
        self.assertEqual(gathered[:2], [(False, True, False), (True, True, True)])
        self.assertEqual(attempted, [1, 2])
        self.assertEqual(statuses, ["peer_compilation_fail"] * 2)

        # [1] compiles here only, [2] on the peer only, [4] on both; the
        # budget runs out after the second compile.
        attempted.clear()
        _, statuses, gathered = self._rank_batch(
            True,
            peer([False, False, True], failed=[0]),
            compiles(failing=[2]),
            budget_exceeded=lambda: len(attempted) >= 2,
            sizes=(1, 2, 4),
        )
        self.assertEqual(gathered[2], (True, True, False))
        self.assertEqual(attempted, [1, 2, 4])
        self.assertEqual(statuses, ["peer_compilation_fail", "error", "ok"])

        # [1] compiles on both ranks and [2] fails here; the budget runs
        # out after the second compile. [1] is what the batch has to time:
        # no further compile is exempt, whatever became of [2].
        attempted.clear()
        _, statuses, gathered = self._rank_batch(
            True,
            peer([False, True, True], failed=[]),
            compiles(failing=[2]),
            budget_exceeded=lambda: len(attempted) >= 2,
            sizes=(1, 2, 4),
        )
        self.assertEqual(gathered[2], (True, True, False))
        self.assertEqual(attempted, [1, 2])
        self.assertEqual(statuses, ["ok", "error", "skipped"])

        # This rank has a measurement and the peer has none (a timing that
        # failed there only); the budget is spent.
        def peer_with_nothing_measured(position, obj):
            return (obj[0], True, obj[2]) if isinstance(obj, tuple) else obj

        attempted.clear()
        _, statuses, gathered = self._rank_batch(
            False,
            peer_with_nothing_measured,
            compiles(),
            budget_exceeded=lambda: True,
            measured=1,
        )
        self.assertEqual(gathered[0], (True, False, None))
        self.assertEqual(attempted, [1, 2])
        self.assertEqual(statuses, ["ok", "ok"])

    def test_pool_timing_exemption_is_bounded(self) -> None:
        provider = self._make_stub_provider()
        compiles: list[helion.Config] = []
        original_compile = provider.kernel.compile_config

        def counting_compile(config, allow_print):
            compiles.append(config)
            return original_compile(config, allow_print)

        provider.kernel.compile_config = counting_compile
        provider.set_budget_exceeded_fn(lambda: len(compiles) >= 4)
        timed: list[helion.Config] = []

        def bench(self_, config, fn, **kwargs):
            self_._autotune_metrics.num_configs_tested += 1
            timed.append(config)
            return math.inf

        configs = [helion.Config(block_sizes=[i]) for i in range(1, 7)]
        with (
            _enable_pool_path(provider),
            patch.object(LocalBenchmarkProvider, "_benchmark_function", new=bench),
        ):
            results = provider.benchmark(configs, raise_if_no_viable_config=False)
        # Four compiled before the budget ran out (the pool compiles nothing
        # more once the batch has compiled configs); three of them are still
        # timed while nothing succeeds, the rest is skipped.
        self.assertEqual(compiles, configs[:4])
        self.assertEqual(timed, configs[:3])
        self.assertEqual([r.status for r in results], ["error"] * 3 + ["skipped"] * 3)

    def test_pool_leaves_untimed_aliases_positional_after_budget_expiry(
        self,
    ) -> None:
        provider = self._make_stub_provider()

        def generated_source_hash(fn):
            return fn.source_hash

        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=None,
            backend=SimpleNamespace(
                generated_source_hash=generated_source_hash,
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )

        def compile_config(config, allow_print):
            def fn():
                return None

            block_size = config.get("block_sizes")[0]
            fn.source_hash = "first" if block_size == 1 else "shared-tail"
            return fn

        provider.kernel.compile_config = compile_config
        benchmark_count = [0]
        provider.set_budget_exceeded_fn(lambda: benchmark_count[0] >= 1)

        def counting_benchmark(self_, config, fn, **kwargs):
            self_._autotune_metrics.num_configs_tested += 1
            benchmark_count[0] += 1
            return 1.0

        configs = [
            helion.Config(block_sizes=[1]),
            helion.Config(block_sizes=[2]),
            helion.Config(block_sizes=[3]),
        ]
        with (
            _enable_pool_path(provider),
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", new=counting_benchmark
            ),
        ):
            results = provider.benchmark(configs)
        # All three compiled; the two aliases of one source were never timed
        # and stay positional, neither deduplicated against the other.
        self.assertEqual([result.perf for result in results], [1.0, math.inf, math.inf])
        self.assertEqual(
            [result.status for result in results], ["ok", "skipped", "skipped"]
        )
        self.assertEqual([result.config for result in results], configs)
        self.assertEqual(provider._autotune_metrics.num_source_deduplications, 0)

    def test_pool_compiler_seed_alias_marks_source_before_the_representative(
        self,
    ) -> None:
        provider = self._make_stub_provider()
        provider.config_spec = SimpleNamespace(
            cute_flash_search_enabled=True,
            compiler_seed_timeout_retry_repetitions=3,
            backend=SimpleNamespace(
                generated_source_hash=lambda fn: "shared",
                should_deduplicate_generated_sources=lambda config_spec: True,
            ),
        )
        representative = helion.Config(block_sizes=[1])
        compiler_seed_alias = helion.Config(block_sizes=[2])
        provider.set_compiler_seed_configs([compiler_seed_alias])
        # With a pool the whole batch compiles first, so the alias marks the
        # shared source as a compiler seed's before the representative is
        # timed and the representative gets the seed's timeout retry.
        with (
            _enable_pool_path(provider),
            patch.object(
                LocalBenchmarkProvider, "_benchmark_function", return_value=1.0
            ) as benchmark,
        ):
            results = provider.benchmark([representative, compiler_seed_alias])
        self.assertEqual([result.perf for result in results], [1.0, 1.0])
        self.assertEqual([result.status for result in results], ["ok", "deduplicated"])
        benchmark.assert_called_once_with(
            representative, results[0].fn, effective_source_hash="shared"
        )

    def test_population_statistics_counts_skipped_separately(self) -> None:
        members = [
            PopulationMember(
                lambda: None, [1.0], (), helion.Config(block_sizes=[1]), status="ok"
            ),
            PopulationMember(
                lambda: None,
                [math.inf],
                (),
                helion.Config(block_sizes=[2]),
                status="skipped",
            ),
            PopulationMember(
                lambda: None,
                [math.inf],
                (),
                helion.Config(block_sizes=[4]),
                status="error",
            ),
        ]
        self.assertIn("error=1 skipped=1 ok=1", population_statistics(members))


@onlyBackends(["triton", "cute"])
class TestAutotuneRandomSeed(RefEagerTestDisabled, TestCase):
    def _autotune_and_record(self, **settings: object) -> float:
        search_capture: dict[str, RecordingRandomSearch] = {}

        def autotuner_factory(bound_kernel, args, **kwargs):
            search = RecordingRandomSearch(bound_kernel, args, count=2, **kwargs)
            search_capture["search"] = search
            return search

        kernel_settings = {
            "autotuner_fn": autotuner_factory,
        }
        kernel_settings.update(settings)

        @helion.kernel(**kernel_settings)
        def add(a, b):
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([8, 32], device=DEVICE),
            torch.randn([8, 32], device=DEVICE),
        )
        bound_kernel = add.bind(args)
        bound_kernel.autotune(args)
        torch.testing.assert_close(bound_kernel(*args), sum(args), rtol=1e-2, atol=1e-1)

        search = search_capture["search"]
        assert search.samples, (
            "expected RecordingRandomSearch to record a random sample"
        )
        return search.samples[0]

    def test_autotune_random_seed_from_env_var(self) -> None:
        # same env var value -> same random sample
        with patch.dict(
            os.environ, {"HELION_AUTOTUNE_RANDOM_SEED": "4242"}, clear=False
        ):
            first = self._autotune_and_record()
        with patch.dict(
            os.environ, {"HELION_AUTOTUNE_RANDOM_SEED": "4242"}, clear=False
        ):
            second = self._autotune_and_record()
        self.assertEqual(first, second)

        # different env var values -> different random samples
        with patch.dict(
            os.environ, {"HELION_AUTOTUNE_RANDOM_SEED": "101"}, clear=False
        ):
            first = self._autotune_and_record()
        with patch.dict(
            os.environ, {"HELION_AUTOTUNE_RANDOM_SEED": "102"}, clear=False
        ):
            second = self._autotune_and_record()
        self.assertNotEqual(first, second)

    def test_autotune_random_seed_from_settings(self) -> None:
        # same autotune_random_seed setting -> same random sample
        first = self._autotune_and_record(autotune_random_seed=4242)
        second = self._autotune_and_record(autotune_random_seed=4242)
        self.assertEqual(first, second)

        # different autotune_random_seed settings -> different random samples
        first = self._autotune_and_record(autotune_random_seed=101)
        second = self._autotune_and_record(autotune_random_seed=102)
        self.assertNotEqual(first, second)


@onlyBackends(["triton", "cute"])
class TestAutotuneSeedConfigs(TestCase):
    """Tests for seeding initial autotune populations with user configs."""

    def _seed_config(self) -> helion.Config:
        if _get_backend() == "cute":
            return helion.Config(num_threads=[32])
        return helion.Config(num_warps=8)

    def _has_seed_config(self, configs: list[helion.Config]) -> bool:
        if _get_backend() == "cute":
            return any(config.num_threads == [32] for config in configs)
        return any(config.num_warps == 8 for config in configs)

    def _make_kernel_and_args(self, **kernel_kwargs):
        @helion.kernel(autotune_log_level=0, **kernel_kwargs)
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([128], device=DEVICE),
            torch.randn([128], device=DEVICE),
        )
        return add, args

    def _population_configs(self, search: PatternSearch) -> list[helion.Config]:
        return [
            search.config_gen.unflatten(flat)
            for flat in search._generate_initial_population_flat()
        ]

    def test_decorator_accepts_single_seed_config(self) -> None:
        seed_config = self._seed_config()
        add, _args = self._make_kernel_and_args(autotune_seed_configs=seed_config)

        self.assertEqual(add.settings.autotune_seed_configs, seed_config)
        self.assertEqual(add.configs, [])

    def test_random_initial_population_includes_seed_configs(self) -> None:
        seed_config = self._seed_config()
        add, args = self._make_kernel_and_args(autotune_seed_configs=[seed_config])
        bound = add.bind(args)
        search = PatternSearch(bound, args, initial_population=3)

        configs = self._population_configs(search)

        self.assertGreaterEqual(len(configs), 3)
        self.assertTrue(self._has_seed_config(configs))

    def test_best_available_initial_population_includes_seed_configs(self) -> None:
        seed_config = self._seed_config()
        add, args = self._make_kernel_and_args(autotune_seed_configs=[seed_config])
        bound = add.bind(args)
        search = PatternSearch(
            bound,
            args,
            initial_population_strategy=InitialPopulationStrategy.FROM_BEST_AVAILABLE,
        )

        with patch.object(BaseSearch, "_find_similar_cached_configs", return_value=[]):
            configs = self._population_configs(search)

        self.assertGreaterEqual(len(configs), 2)
        self.assertTrue(self._has_seed_config(configs))

    def test_random_initial_population_logs_invalid_seed_configs(self) -> None:
        seed_config = helion.Config.from_dict({"block_sizes": ["bad"]})
        add, args = self._make_kernel_and_args(autotune_seed_configs=[seed_config])
        bound = add.bind(args)
        search = PatternSearch(bound, args, initial_population=3)
        search.log = Mock()

        configs = self._population_configs(search)

        self.assertGreaterEqual(len(configs), 3)
        search.log.assert_called_once()
        self.assertIn(
            "Failed to transfer autotune seed config 1", search.log.call_args[0][0]
        )


@skipIfRefEager("Autotuning requires compilation, not supported in ref eager mode")
@onlyBackends(["triton", "cute"])
class TestConfigFilter(TestCase):
    """Tests for the autotune_config_filter setting."""

    def _make_kernel_and_args(self, **kernel_kwargs):
        @helion.kernel(autotune_log_level=0, **kernel_kwargs)
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([128], device=DEVICE),
            torch.randn([128], device=DEVICE),
        )
        return add, args

    def test_finite_search_accepts_benchmark_provider_factory(self) -> None:
        class CustomBenchmarkProvider(LocalBenchmarkProvider):
            def __init__(
                self, *args: object, context: object, **kwargs: object
            ) -> None:
                self.context = context
                super().__init__(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]

        configs = [
            helion.Config(block_sizes=[16], num_warps=4),
            helion.Config(block_sizes=[32], num_warps=4),
        ]
        add, args = self._make_kernel_and_args()
        context = object()
        provider_factory = functools.partial(
            CustomBenchmarkProvider,
            context=context,
        )
        search = FiniteSearch(
            add.bind(args),
            args,
            configs=configs,
            benchmark_provider_cls=provider_factory,
        )
        search._prepare()

        self.assertIsInstance(search.benchmark_provider, CustomBenchmarkProvider)
        self.assertIs(search.benchmark_provider.context, context)

    def test_autotune_config_filter_skips_filtered_configs(self) -> None:
        """Filtered configs produce status='filtered' and perf=inf."""
        cfg1 = helion.Config(block_sizes=[16], num_warps=4)
        cfg2 = helion.Config(block_sizes=[32], num_warps=4)
        cfg3 = helion.Config(block_sizes=[64], num_warps=4)

        filtered_out: list[helion.Config] = []

        def my_filter(config: helion.Config) -> helion.Config | None:
            if config.get("block_sizes") == [32]:
                filtered_out.append(config)
                return None
            return config

        add, args = self._make_kernel_and_args(
            autotune_config_filter=my_filter, autotune_precompile=None
        )
        bound = add.bind(args)
        search = FiniteSearch(bound, args, configs=[cfg1, cfg2, cfg3])
        search._prepare()
        results = search.benchmark_batch([cfg1, cfg2, cfg3])

        # cfg2 should be filtered
        self.assertEqual(len(filtered_out), 1)
        self.assertEqual(filtered_out[0].get("block_sizes"), [32])

        statuses = {tuple(r.config.get("block_sizes", [])): r.status for r in results}
        self.assertEqual(statuses[(16,)], "ok")
        self.assertEqual(statuses[(32,)], "filtered")
        self.assertEqual(statuses[(64,)], "ok")

        perfs = {tuple(r.config.get("block_sizes", [])): r.perf for r in results}
        self.assertEqual(perfs[(32,)], float("inf"))

    def test_autotune_config_filter_affects_autotune_winner(self) -> None:
        """The autotuner never picks a filtered config as the winner."""
        # cfg_fast would normally win (smallest block = least work per kernel launch
        # in this trivial test), but we filter it out.
        cfg_fast = helion.Config(block_sizes=[16], num_warps=4)
        cfg_slow = helion.Config(block_sizes=[128], num_warps=4)

        def reject_small_blocks(config: helion.Config) -> helion.Config | None:
            return config if (config.get("block_sizes") or [0])[0] >= 64 else None

        add, args = self._make_kernel_and_args(
            autotune_config_filter=reject_small_blocks,
            # Filtering happens before compile/benchmark; skip the benchmark
            # worker subprocess (seconds of startup overhead).
            autotune_benchmark_subprocess=False,
        )
        bound = add.bind(args)
        search = FiniteSearch(bound, args, configs=[cfg_fast, cfg_slow])
        winner = search.autotune()
        # cfg_fast is filtered out, so cfg_slow must win
        self.assertEqual(winner.get("block_sizes"), [128])

    def test_autotune_config_filter_none_is_noop(self) -> None:
        """When autotune_config_filter=None (default), all configs are benchmarked normally."""
        cfg1 = helion.Config(block_sizes=[16], num_warps=4)
        cfg2 = helion.Config(block_sizes=[32], num_warps=4)

        add, args = self._make_kernel_and_args(
            autotune_precompile=None
        )  # no autotune_config_filter
        bound = add.bind(args)
        search = FiniteSearch(bound, args, configs=[cfg1, cfg2])
        search._prepare()
        results = search.benchmark_batch([cfg1, cfg2])

        for result in results:
            self.assertNotEqual(result.status, "filtered")
            self.assertFalse(math.isinf(result.perf))

    def test_autotune_config_filter_can_override_config(self) -> None:
        """autotune_config_filter can return a modified Config to override values before benchmarking."""
        cfg1 = helion.Config(block_sizes=[16], num_warps=4)
        cfg2 = helion.Config(block_sizes=[32], num_warps=4)

        def override_num_warps(config: helion.Config) -> helion.Config | None:
            # Override num_warps to 2 for all configs
            return helion.Config.from_dict({**config.config, "num_warps": 2})

        add, args = self._make_kernel_and_args(
            autotune_config_filter=override_num_warps, autotune_precompile=None
        )
        bound = add.bind(args)
        search = FiniteSearch(bound, args, configs=[cfg1, cfg2])
        search._prepare()
        results = search.benchmark_batch([cfg1, cfg2])

        # All configs should run successfully (none filtered)
        for result in results:
            self.assertNotEqual(result.status, "filtered")
            self.assertFalse(math.isinf(result.perf))
        # The result configs should reflect the overridden values
        self.assertEqual(results[0].config.get("num_warps"), 2)
        self.assertEqual(results[1].config.get("num_warps"), 2)


class TestForcedAutotuneSeedCachePolicy(unittest.TestCase):
    @staticmethod
    def _search(*, cute_flash: bool) -> BaseSearch:
        search = BaseSearch.__new__(BaseSearch)
        # Model an external autotunable kernel, without a bound Helion environment.
        search.kernel = Mock(spec=[])
        search.args = ()
        search._skip_cache = True
        search.config_spec = SimpleNamespace(
            cute_flash_search_enabled=cute_flash,
            cache_fingerprint_hash=Mock(return_value="spec"),
        )
        search.settings = SimpleNamespace(
            autotune_search_acf=None,
            autotune_best_available_max_cache_scan=16,
        )
        search.log = Mock()
        search._get_current_hardware_and_specialization = Mock(
            return_value=("gpu", "specialization")
        )
        return search

    def test_force_bypasses_warm_start_only_for_cute_flash(self) -> None:
        with (
            patch("helion.autotuner.base_cache.should_skip_cache", return_value=False),
            patch(
                "helion.autotuner.local_cache.get_helion_cache_dir",
                return_value=Path("/cache"),
            ),
            patch(
                "helion.autotuner.local_cache.iter_cache_entries",
                return_value=iter(()),
            ) as scan,
            patch(
                "helion.autotuner.remote_cache._load_remote_backend_if_configured",
                return_value=None,
            ),
        ):
            self.assertEqual(
                self._search(cute_flash=False)._find_similar_cached_configs(4), []
            )
            scan.assert_called_once_with(Path("/cache"), max_scan=16)

            scan.reset_mock()
            self.assertEqual(
                self._search(cute_flash=True)._find_similar_cached_configs(4), []
            )
            scan.assert_not_called()


@onlyBackends(["triton", "cute"])
class TestAutotuneCacheSelection(TestCase):
    """Selection of the autotune cache via HELION_AUTOTUNE_CACHE."""

    def _make_bound(self):
        @helion.kernel(autotune_baseline_fn=operator.add, autotune_log_level=0)
        def add(a: torch.Tensor, b: torch.Tensor):
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([8], device=DEVICE),
            torch.randn([8], device=DEVICE),
        )
        return add.bind(args), args

    def test_autotune_cache_default_is_local(self):
        """Default (no env var set) -> LocalAutotuneCache."""
        with without_env_var("HELION_AUTOTUNE_CACHE"):
            bound, args = self._make_bound()
            with patch("torch.accelerator.synchronize", autospec=True) as sync:
                sync.return_value = None
                autotuner = bound.settings.autotuner_fn(bound, args)
            self.assertIsInstance(autotuner, LocalAutotuneCache)
            self.assertNotIsInstance(autotuner, StrictLocalAutotuneCache)

    def test_autotune_cache_strict_selected_by_env(self):
        """HELION_AUTOTUNE_CACHE=StrictLocalAutotuneCache -> StrictLocalAutotuneCache."""
        with patch.dict(
            os.environ,
            {"HELION_AUTOTUNE_CACHE": "StrictLocalAutotuneCache"},
            clear=False,
        ):
            bound, args = self._make_bound()
            with patch("torch.accelerator.synchronize", autospec=True) as sync:
                sync.return_value = None
                autotuner = bound.settings.autotuner_fn(bound, args)
            self.assertIsInstance(autotuner, StrictLocalAutotuneCache)

    def test_autotune_cache_invalid_raises(self):
        """Invalid HELION_AUTOTUNE_CACHE value should raise a ValueError."""
        with patch.dict(
            os.environ, {"HELION_AUTOTUNE_CACHE": "InvalidCacheName"}, clear=False
        ):
            bound, args = self._make_bound()
            with patch("torch.accelerator.synchronize", autospec=True) as sync:
                sync.return_value = None
                with self.assertRaisesRegex(
                    ValueError, "Unknown HELION_AUTOTUNE_CACHE"
                ):
                    bound.settings.autotuner_fn(bound, args)


def _enable_pool_path(
    provider: LocalBenchmarkProvider,
) -> contextlib.AbstractContextManager[object]:
    """Put a stub provider on the precompile-pool path with no-op futures."""
    provider.settings.autotune_precompile = "fork"
    provider.config_spec.backend.supports_precompile = lambda: True
    provider._jobs = 1
    return patch.object(
        provider,
        "_create_precompile_future",
        side_effect=lambda config, fn: PrecompileFuture.skip(
            provider._precompile_context(), config, True
        ),
    )


_REAL_PERF_COUNTER = time.perf_counter


class _StubClock:
    """``time.perf_counter`` stand-in: the seconds the stubs charge.

    The compile and benchmark stubs below return at once, so each adds the
    cost it stands in for to ``offset``; the budget checks read that sum
    from the real time the clock was made at, plus a microsecond for every
    reading (the clock never stands still between two of them).  The real
    time a search takes is not in it: beside other processes a search of
    stubs takes seconds, and the tests count configs against budgets of
    charged seconds.
    """

    def __init__(self) -> None:
        self.offset = 0.0
        self._made_at = _REAL_PERF_COUNTER()
        self._readings = 0

    def now(self) -> float:
        self._readings += 1
        return self._made_at + self.offset + 1e-6 * self._readings


@skipIfRefEager("Autotuning requires compilation, not supported in ref eager mode")
@onlyBackends(["triton", "cute"])
class TestBudgetedInitialPopulation(TestCase):
    """The autotune budget expiring inside the initial population.

    Compiles and timings are stubbed and charged to a stub clock, so a "10 s"
    compile returns at once and every search here runs in well under a
    second.  Each config's timing is a deterministic function of the config,
    so two searches with one seed walk the same trajectory; the rebenchmark
    passes and the backend's finalist preference are disabled so the stubbed
    timings are the ones the search ranks.
    """

    COMPILE_SECONDS = 10.0
    BENCHMARK_SECONDS = 2.0
    PER_CONFIG_SECONDS = COMPILE_SECONDS + BENCHMARK_SECONDS

    def _make_bound(
        self, **settings: object
    ) -> tuple[object, tuple[torch.Tensor, torch.Tensor]]:
        # CuTe's heuristics append coverage witnesses (``cute_pair_lane_math``)
        # to this add's populations, which these tests count from the random
        # draws alone.
        @helion.kernel(
            autotune_log_level=logging.CRITICAL,
            autotune_precompile=None,
            autotune_benchmark_subprocess=False,
            autotune_baseline_fn=operator.add,
            autotune_random_seed=1234,
            disable_autotuner_heuristics=matchesBackends(["cute"]),
            **settings,
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([1024], device=DEVICE),
            torch.randn([1024], device=DEVICE),
        )
        return add.bind(args), args

    @staticmethod
    def _perf(config: helion.Config) -> float:
        return 1.0 + (zlib.crc32(repr(config).encode()) % 1000) / 1000

    def _run(
        self,
        search: PopulationBasedSearch,
        bound: object,
        clock: _StubClock,
        *,
        compile_fails: Callable[[helion.Config], bool] | None = None,
        worker_start_seconds: float = 0.0,
        preparation_seconds: float = 0.0,
    ) -> SimpleNamespace:
        compiled: list[helion.Config] = []
        benchmarked: list[helion.Config] = []
        batches: list[tuple[list[helion.Config], list[BenchmarkResult]]] = []

        def compile_config(
            config: helion.Config, *, allow_print: bool = True
        ) -> Callable[..., object]:
            clock.offset += self.COMPILE_SECONDS
            compiled.append(config)
            if compile_fails is not None and compile_fails(config):
                raise exc.BackendUnsupported("test", "config unsupported")
            return lambda *args, **kwargs: None

        def benchmark_function(
            config: helion.Config, fn: object, **kwargs: object
        ) -> float:
            # The real one counts every attempt first.
            search._autotune_metrics.num_configs_tested += 1
            if not benchmarked:
                clock.offset += worker_start_seconds
            clock.offset += self.BENCHMARK_SECONDS
            benchmarked.append(config)
            return self._perf(config)

        real_benchmark_batch = search.benchmark_batch
        real_setup = LocalBenchmarkProvider.setup

        def setup(provider: LocalBenchmarkProvider) -> None:
            clock.offset += preparation_seconds
            real_setup(provider)

        def benchmark_batch(
            configs: list[helion.Config], **kwargs: object
        ) -> list[BenchmarkResult]:
            results = real_benchmark_batch(configs, **kwargs)
            batches.append((list(configs), list(results)))
            return results

        # No final selection: the search phase owns the whole budget.
        search.final_selection = None
        log = Mock(wraps=search.log)
        with (
            patch("time.perf_counter", clock.now),
            patch.object(bound, "compile_config", side_effect=compile_config),
            patch.object(
                LocalBenchmarkProvider,
                "_benchmark_function",
                side_effect=benchmark_function,
            ),
            patch.object(search, "benchmark_batch", benchmark_batch),
            patch.object(LocalBenchmarkProvider, "setup", setup),
            patch.object(search, "rebenchmark", lambda *args, **kwargs: None),
            # The stubbed timings land a few tenths of a percent apart as
            # often as not, and the backend's preference among finalists it
            # cannot tell apart (CuTe: the kernel that releases its
            # programmatic dependents, within 0.5%) would then pick by knob
            # rather than by the stubbed timing these tests rank by.
            patch.object(
                search,
                "_prefer_backend_preference_within_tolerance",
                lambda after, live, **kwargs: after,
            ),
            patch.object(search, "log", log),
        ):
            best = search.autotune()
        return SimpleNamespace(
            best=best,
            compiled=compiled,
            benchmarked=benchmarked,
            batches=batches,
            messages=[str(call.args[0]) for call in log.call_args_list],
        )

    def _searches(
        self,
        bound: object,
        args: tuple[torch.Tensor, torch.Tensor],
        *,
        initial_population: int,
        max_generations: int = 1,
    ) -> list[PopulationBasedSearch]:
        kwargs = {
            "initial_population": initial_population,
            "copies": 1,
            "max_generations": max_generations,
        }
        return [
            PatternSearch(bound, args, **kwargs),
            LFBOTreeSearch(bound, args, **kwargs),
        ]

    def test_budget_expiring_inside_the_initial_population_keeps_measured(
        self,
    ) -> None:
        budget = 100
        bound, args = self._make_bound(autotune_budget_seconds=budget)
        for search in self._searches(bound, args, initial_population=12):
            with self.subTest(search=type(search).__name__):
                run = self._run(search, bound, _StubClock())
                initial_configs, initial_results = run.batches[0]
                self.assertEqual(len(initial_configs), 12)
                measured = [r for r in initial_results if math.isfinite(r.perf)]
                skipped = [r for r in initial_results if r.status == "skipped"]
                # Half of what the first config leaves pays for 3 more of 12 s; the
                # rest of the population is never compiled.
                self.assertEqual(len(measured), 4)
                self.assertEqual(len(measured) + len(skipped), 12)
                self.assertEqual(initial_results[:4], measured)
                # The search went on past the initial population and returned
                # the best config it measured.
                self.assertGreater(len(run.benchmarked), 4)
                self.assertEqual(run.best, min(run.benchmarked, key=self._perf))
                self.assertLessEqual(
                    len(run.compiled) * self.PER_CONFIG_SECONDS,
                    budget + self.PER_CONFIG_SECONDS,
                )
                cut = [
                    m for m in run.messages if m.startswith("Initial population cut")
                ]
                self.assertEqual(len(cut), 1)
                self.assertIn("4 of 12", cut[0])
                self.assertIn(
                    f"configs: {self.PER_CONFIG_SECONDS:.1f}s per config", cut[0]
                )
                summary = [
                    m for m in run.messages if m.startswith("Initial population:")
                ]
                self.assertEqual(len(summary), 1)
                self.assertIn("4 of 4 configs measured", summary[0])
                self.assertIn("8 not attempted", summary[0])
                exceeded = [
                    m for m in run.messages if "budget" in m and "exceeded" in m
                ]
                # Checked before every compile once the budget is out, logged once.
                self.assertEqual(len(exceeded), 1)
                self.assertIn("returning best-so-far", exceeded[0])

    def test_the_configs_of_an_untuned_kernel_are_the_last_attempts(self) -> None:
        bound, args = self._make_bound(autotune_budget_seconds=100)
        search = PatternSearch(bound, args, initial_population=2)
        search._prepare()
        provider = search.benchmark_provider
        search._autotune_budget_start = time.perf_counter()
        default = search.config_gen.unflatten(search.config_gen.default_flat())
        size = default.config["block_sizes"][0]
        promoted = helion.Config(**{**default.config, "block_sizes": [size // 2]})
        with (
            patch.object(search.config_spec, "default_config", return_value=promoted),
            search._initial_population_budget([Mock()] * 12),
        ):
            self.assertEqual(
                [config.config["block_sizes"] for config in provider.last_attempts],
                [[size], [size // 2]],
            )
        self.assertEqual(provider.last_attempts, ())
        provider.cleanup()

    def test_initial_population_is_sized_to_the_measured_per_config_cost(
        self,
    ) -> None:
        for budget, population in ((400, 100), (1000, 100), (1000, 30)):
            bound, args = self._make_bound(autotune_budget_seconds=budget)
            # The first config, and half of what it leaves.
            left = budget - self.PER_CONFIG_SECONDS
            affordable = 1 + int(0.5 * left // self.PER_CONFIG_SECONDS)
            expected = min(population, affordable)
            for search in self._searches(bound, args, initial_population=population):
                with self.subTest(
                    search=type(search).__name__, budget=budget, population=population
                ):
                    run = self._run(search, bound, _StubClock())
                    _initial_configs, initial_results = run.batches[0]
                    measured = [r for r in initial_results if math.isfinite(r.perf)]
                    self.assertEqual(len(measured), expected)
                    cut = [
                        m
                        for m in run.messages
                        if m.startswith("Initial population cut")
                    ]
                    self.assertEqual(len(cut), int(expected < population))

    def test_the_start_of_the_worker_is_no_cost_of_a_config(self) -> None:
        bound, args = self._make_bound(autotune_budget_seconds=200)
        for search in self._searches(bound, args, initial_population=12):
            with self.subTest(search=type(search).__name__):
                run = self._run(search, bound, _StubClock(), worker_start_seconds=50)
                measured = [r for r in run.batches[0][1] if math.isfinite(r.perf)]
                # The first is done after 62 s, and 69 s are half of the rest.  (37 s
                # per config, the average of the first two, would end it there.)
                self.assertEqual(len(measured), 1 + 69 // 12)
        # What came before the population leaves it half of the rest as well.
        for search in self._searches(bound, args, initial_population=12):
            with self.subTest(search=type(search).__name__, prepared=True):
                run = self._run(search, bound, _StubClock(), preparation_seconds=100)
                measured = [r for r in run.batches[0][1] if math.isfinite(r.perf)]
                self.assertEqual(len(measured), 1 + 44 // 12)

    @staticmethod
    def _drawn(
        search: PopulationBasedSearch, count: int, but: Sequence[helion.Config]
    ) -> list[helion.Config]:
        """``count`` random configs of ``search`` that are not among ``but``."""
        random.seed(3)
        drawn = ConfigSet()
        for _ in range(100 * count):
            config = search.config_gen.random_config()
            if config not in but:
                drawn.add(config)
            if len(drawn) == count:
                return list(drawn)
        found = f"{len(drawn)} of {count} configs in {100 * count} draws"
        raise AssertionError(f"found {found}")

    @staticmethod
    def _attempts(run: SimpleNamespace) -> list[int]:
        """How many configs of each batch were attempted."""
        return [
            sum(result.status != "skipped" for result in results)
            for _configs, results in run.batches
        ]

    def test_earlier_winners_leave_the_first_batch_its_time(self) -> None:
        """They are timed behind it, the newest alone and the others in a share of
        what is left.  No floor of the surface holds for them."""
        population = {"initial_population": 12, "copies": 1, "max_generations": 1}
        for cls, limits, budget, floor, attempts in (
            (PatternSearch, population, 100, 0, [4, 1, 2]),
            (PatternSearch, population, 400, 0, [12, 1, 7]),
            (PatternSearch, population, 200, 7, [8, 1, 4]),
            (LFBOTreeSearch, population, 200, 7, [8, 1, 4]),
            (DifferentialEvolutionSearch, {"population_size": 6}, 100, 0, [4, 1, 2]),
            (HeuristicSearch, {"max_trials": 12}, 100, 0, [None, 1, None]),
        ):
            bound, args = self._make_bound(autotune_budget_seconds=budget)
            with (
                self.subTest(search=cls.__name__, budget=budget, floor=floor),
                patch.object(cls, "_initial_population_floor", return_value=floor),
            ):
                alone = self._run(cls(bound, args, **limits), bound, _StubClock())
                first = alone.batches[0][0]
                search = cls(bound, args, **limits)
                winners = self._drawn(search, 8, but=first)
                search._earlier_winners = winners
                timed = search._time_earlier_winners
                given: list[PopulationMember] = []

                def time_winners(*args, timed=timed, given=given):
                    result = timed(*args)
                    given.extend(member for group in result for member, _asked in group)
                    return result

                with patch.object(search, "_time_earlier_winners", time_winners):
                    beside = self._run(search, bound, _StubClock())
                self.assertEqual(
                    [configs for configs, _results in beside.batches[:3]],
                    [first, winners[:1], winners[1:]],
                )
                self.assertEqual(self._attempts(beside)[0], self._attempts(alone)[0])
                for count, expected in zip(
                    self._attempts(beside), attempts, strict=False
                ):
                    self.assertIn(expected, (None, count))
                # One that was never attempted is no failure of the search.
                self.assertTrue(given)
                self.assertFalse([m for m in given if m.status == "skipped"])

    def test_a_spent_budget_leaves_an_attempt_at_the_newest_winner(self) -> None:
        """It takes none of the attempts that a search has while nothing is measured,
        and is what the search returns where none of these runs."""
        bound, args = self._make_bound(autotune_budget_seconds=50)

        def run(
            winners: list[helion.Config], runs: helion.Config | None = None
        ) -> SimpleNamespace:
            search = PatternSearch(
                bound, args, initial_population=12, copies=1, max_generations=1
            )
            search._earlier_winners = winners
            return self._run(
                search,
                bound,
                _StubClock(),
                preparation_seconds=60,
                compile_fails=lambda config: runs is not None and config != runs,
            )

        alone = run([])
        first = alone.batches[0][0]
        winners = self._drawn(PatternSearch(bound, args), 3, but=first)
        self.assertEqual(self._attempts(alone), [1])
        self.assertEqual(self._attempts(run(winners)), [1, 1])
        for runs in (first[2], winners[0]):
            beside = run(winners, runs)
            self.assertEqual(self._attempts(beside), [3, 1])
            self.assertEqual(beside.best, runs)
        with self.assertRaisesRegex(exc.BackendUnsupported, "config unsupported"):
            run(winners, winners[1])

    def test_an_ample_budget_keeps_the_search_trajectory(self) -> None:
        for budget in (None, 10**6):
            bound, args = self._make_bound(autotune_budget_seconds=budget)
            for search in self._searches(
                bound, args, initial_population=10, max_generations=3
            ):
                run = self._run(search, bound, _StubClock())
                name = type(search).__name__
                with self.subTest(search=name, budget=budget):
                    _initial_configs, initial_results = run.batches[0]
                    self.assertEqual(len(initial_results), 10)
                    self.assertFalse(
                        [r for r in initial_results if r.status == "skipped"]
                    )
                    self.assertFalse(
                        [
                            m
                            for m in run.messages
                            if "exceeded" in m or m.startswith("Initial population cut")
                        ]
                    )
                trajectory = (run.compiled, run.benchmarked, run.best)
                if budget is None:
                    unbudgeted = getattr(self, "_unbudgeted", {})
                    unbudgeted[name] = trajectory
                    self._unbudgeted = unbudgeted
                else:
                    with self.subTest(search=name, budget=budget):
                        self.assertEqual(trajectory, self._unbudgeted[name])

    def test_compile_failures_are_summarized_even_when_errors_are_ignored(
        self,
    ) -> None:
        bound, args = self._make_bound(
            autotune_budget_seconds=1000, autotune_ignore_errors=True
        )
        (search,) = self._searches(bound, args, initial_population=10)[:1]
        seen: dict[helion.Config, int] = {}

        def every_other_compile_fails(config: helion.Config) -> bool:
            return seen.setdefault(config, len(seen)) % 2 == 1

        run = self._run(
            search, bound, _StubClock(), compile_fails=every_other_compile_fails
        )
        summary = [m for m in run.messages if m.startswith("Initial population:")]
        self.assertEqual(len(summary), 1)
        self.assertIn("5 of 10 configs measured", summary[0])
        self.assertIn("5 failed to compile or run", summary[0])
        # Five configs cost a compile only, five a compile and a benchmark.
        per_config = (5 * self.COMPILE_SECONDS + 5 * self.PER_CONFIG_SECONDS) / 10
        self.assertIn(f"{per_config:.1f}s per config", summary[0])
        self.assertIn("0 not attempted", summary[0])

    def _seed_configs(self, search: PopulationBasedSearch) -> set[helion.Config]:
        return {
            search.config_gen.canonicalize_flat(flat)[1]
            for flat in search._generate_initial_population_flat()
        }

    def test_differential_evolution_quick_population_keeps_its_fallback(
        self,
    ) -> None:
        # The quick profile's seed-only population: every seed fails to
        # compile under a budget, so the random fallback has to survive the
        # batch, get its own share of the budget, and lead the search.
        bound, args = self._make_bound(autotune_budget_seconds=220)
        search = DifferentialEvolutionSearch(
            bound,
            args,
            population_size=6,
            max_generations=1,
            initial_population_strategy=InitialPopulationStrategy.FROM_BEST_AVAILABLE,
            best_available_pad_random=False,
        )
        with patch.object(BaseSearch, "_find_similar_cached_configs", return_value=[]):
            seeds = self._seed_configs(search)
            run = self._run(
                search,
                bound,
                _StubClock(),
                compile_fails=lambda config: config in seeds,
            )
        self.assertNotIn(run.best, seeds)
        self.assertEqual(run.best, min(run.benchmarked, key=self._perf))
        self.assertFalse([m for m in search.population if m.status == "skipped"])
        self.assertEqual(sum(math.isfinite(m.perf) for m in search.population), 6)
        population_statistics(search.population)
        summaries = [
            m
            for m in run.messages
            if m.startswith(("Initial population:", "Random fallback population:"))
        ]
        self.assertEqual(len(summaries), 2)
        self.assertIn(
            f"{len(seeds)} failed to compile or run (first: BackendUnsupported: "
            "Backend 'test' does not support: config unsupported)",
            summaries[0],
        )
        # The seeds' compiles take 10 s each, and half of what the first config behind
        # them leaves of the budget pays for more of 12 s.
        first = self.COMPILE_SECONDS * len(seeds) + self.PER_CONFIG_SECONDS
        count = 1 + int(0.5 * (220 - first) // self.PER_CONFIG_SECONDS)
        self.assertIn(
            f"Random fallback population: {count} of {count} configs measured",
            summaries[1],
        )

    def test_a_batch_behind_a_measured_config_starts_its_own_count(self) -> None:
        bound, args = self._make_bound(autotune_budget_seconds=200)
        (search, *_rest) = self._searches(bound, args, initial_population=12)
        search.final_selection = None
        provider = Mock(spec=LocalBenchmarkProvider, compiles_ahead=False)
        provider.budget_exceeded_fn = None
        search.benchmark_provider = provider
        search._autotune_metrics = AutotuneMetrics(
            num_successful_candidate_measurements=1
        )
        clock = _StubClock()
        with patch("time.perf_counter", clock.now):
            search._autotune_budget_start = clock.now()
            clock.offset += 60
            with search._initial_population_budget([Mock()] * 12):
                exceeded = provider.set_budget_exceeded_fn.call_args.args[0]
                attempted = 0
                while True:
                    provider.batch_configs_started = attempted
                    provider.batch_leading_configs_started = attempted
                    if exceeded():
                        break
                    # The first waits 20 s for a worker, which is no config's cost.
                    clock.offset += 12 if attempted else 32
                    attempted += 1
        self.assertEqual(attempted, 1 + int(0.5 * (200 - 92) // 12))

    def test_differential_evolution_random_population_is_cut(self) -> None:
        # Behind the first config, half of 95 s pays for three of 12 s and not four.
        bound, args = self._make_bound(autotune_budget_seconds=107)
        search = DifferentialEvolutionSearch(
            bound,
            args,
            population_size=12,
            max_generations=1,
            initial_population_strategy=InitialPopulationStrategy.FROM_RANDOM,
        )
        run = self._run(search, bound, _StubClock())
        initial_configs, initial_results = run.batches[0]
        self.assertEqual(len(initial_configs), 24)
        self.assertEqual(sum(1 for r in initial_results if math.isfinite(r.perf)), 4)
        cut = [m for m in run.messages if m.startswith("Initial population cut")]
        self.assertEqual(len(cut), 1)
        self.assertIn("4 of 24", cut[0])
        # The never-attempted configs are dropped rather than kept as failures.
        self.assertEqual(len(search.population), 4)
        self.assertFalse([m for m in search.population if m.status == "skipped"])
        self.assertEqual(run.best, min(run.benchmarked, key=self._perf))

    def test_cut_respects_the_initial_population_floor(self) -> None:
        bound, args = self._make_bound(autotune_budget_seconds=100)
        search = PatternSearch(
            bound, args, initial_population=12, copies=1, max_generations=1
        )
        # Half the budget pays for four configs, but the surface needs seven.
        with patch.object(search, "_initial_population_floor", return_value=7):
            run = self._run(search, bound, _StubClock())
        cut = [m for m in run.messages if m.startswith("Initial population cut")]
        self.assertEqual(len(cut), 1)
        self.assertIn("7 of 12", cut[0])
        _initial_configs, initial_results = run.batches[0]
        self.assertEqual(sum(1 for r in initial_results if math.isfinite(r.perf)), 7)

    def test_initial_population_floor_follows_the_flash_qualification_prefix(
        self,
    ) -> None:
        bound, args = self._make_bound()
        search = PatternSearch(bound, args, initial_population=12)
        self.assertEqual(search._initial_population_floor(12), 0)
        flash = SimpleNamespace(
            config_spec=SimpleNamespace(cute_flash_search_enabled=True),
            config_gen=SimpleNamespace(
                extension=SimpleNamespace(
                    structural_qualification_prefix_count=lambda: 9,
                ),
            ),
        )
        floor = PopulationBasedSearch._initial_population_floor
        self.assertEqual(floor(flash, 12), 9)  # pyrefly: ignore[bad-argument-type]
        self.assertEqual(floor(flash, 5), 5)  # pyrefly: ignore[bad-argument-type]
        self.assertEqual(floor(flash, 0), 0)  # pyrefly: ignore[bad-argument-type]

    def test_cut_batch_keeps_the_first_compile_error(self) -> None:
        # Compiles that fail after 30 s each under a 100 s budget: the batch
        # stops long before its last config, where the error used to surface,
        # yet the real compile error is what the search raises.
        bound, args = self._make_bound(autotune_budget_seconds=100)
        search = PatternSearch(
            bound, args, initial_population=12, copies=1, max_generations=1
        )
        with (
            patch.object(self, "COMPILE_SECONDS", 30.0),
            self.assertRaisesRegex(
                exc.BackendUnsupported, "does not support: config unsupported"
            ),
        ):
            self._run(search, bound, _StubClock(), compile_fails=lambda config: True)


@skipIfRefEager("Autotuning requires compilation, not supported in ref eager mode")
@onlyBackends(["triton", "cute"])
class TestBudgetStopsBatches(TestCase):
    """``LocalBenchmarkProvider.benchmark`` around an exhausted budget.

    Compiles and timings are stubbed; ``events`` records the order in which
    the provider compiles and times configs.
    """

    def _prepare(
        self, **settings: object
    ) -> tuple[
        PatternSearch, object, list[tuple[str, helion.Config]], list[helion.Config]
    ]:
        @helion.kernel(
            autotune_log_level=logging.CRITICAL,
            autotune_benchmark_subprocess=False,
            autotune_baseline_fn=operator.add,
            autotune_random_seed=1234,
            autotune_progress_bar=False,
            **settings,
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (
            torch.randn([1024], device=DEVICE),
            torch.randn([1024], device=DEVICE),
        )
        bound = add.bind(args)
        search = PatternSearch(
            bound, args, initial_population=6, copies=1, max_generations=1
        )
        search._prepare()
        configs = [
            search.config_gen.unflatten(flat)
            for flat in search._pad_initial_population_with_unique_random([], 6)
        ]
        return search, bound, [], configs

    @contextlib.contextmanager
    def _stubbed(
        self,
        search: PatternSearch,
        bound: object,
        events: list[tuple[str, helion.Config]],
        *,
        perf: Callable[[helion.Config], float],
    ) -> Iterator[None]:
        def compile_config(
            config: helion.Config, *, allow_print: bool = True
        ) -> Callable[..., object]:
            events.append(("compile", config))
            return lambda *args, **kwargs: None

        def benchmark_function(
            config: helion.Config, fn: object, **kwargs: object
        ) -> float:
            # The real one counts every attempt first.
            search._autotune_metrics.num_configs_tested += 1
            events.append(("bench", config))
            return perf(config)

        with (
            patch.object(bound, "compile_config", side_effect=compile_config),
            patch.object(
                search.benchmark_provider,
                "_benchmark_function",
                side_effect=benchmark_function,
            ),
        ):
            yield

    def test_without_a_pool_each_config_is_timed_right_after_its_compile(
        self,
    ) -> None:
        search, bound, events, configs = self._prepare(autotune_precompile=None)
        with self._stubbed(search, bound, events, perf=lambda config: 1.0):
            results = search.benchmark_provider.benchmark(configs)
        self.assertEqual(
            events, [(kind, c) for c in configs for kind in ("compile", "bench")]
        )
        self.assertEqual([r.status for r in results], ["ok"] * len(configs))
        # Streaming records the inline compile wall time.
        self.assertTrue(all(r.compile_time is not None for r in results))
        self.assertEqual(search.benchmark_provider.batch_configs_started, 6)

    def test_an_exhausted_budget_still_measures_the_first_config(self) -> None:
        search, bound, events, configs = self._prepare(
            autotune_precompile=None, autotune_budget_seconds=1
        )
        search._autotune_budget_start = time.perf_counter() - 10.0
        log = Mock(wraps=search.log)
        with (
            patch.object(search, "log", log),
            self._stubbed(search, bound, events, perf=lambda config: 1.0),
        ):
            results = search.benchmark_provider.benchmark(configs)
        self.assertEqual(events, [("compile", configs[0]), ("bench", configs[0])])
        self.assertEqual(results[0].status, "ok")
        self.assertEqual([r.status for r in results[1:]], ["skipped"] * 5)
        self.assertTrue(all(math.isinf(r.perf) for r in results[1:]))
        self.assertEqual(search.benchmark_provider.batch_configs_started, 1)
        # The cutoff is logged, and its promise holds: a config was measured.
        exceeded = [
            str(call.args[0])
            for call in log.call_args_list
            if "exceeded" in str(call.args[0])
        ]
        self.assertEqual(len(exceeded), 1)
        self.assertIn("returning best-so-far", exceeded[0])
        # With a measurement in hand, a later batch is skipped outright.
        events.clear()
        with self._stubbed(search, bound, events, perf=lambda config: 1.0):
            later = search.benchmark_provider.benchmark(configs[:2])
        self.assertEqual(events, [])
        self.assertEqual([r.status for r in later], ["skipped", "skipped"])

    def test_with_a_pool_compiled_configs_are_timed_until_one_succeeds(
        self,
    ) -> None:
        search, bound, events, configs = self._prepare(autotune_precompile="fork")
        provider = search.benchmark_provider
        if not provider.compiles_ahead:
            self.skipTest("the backend has no precompile pool")
        # The budget runs out after four compiles; the first compiled config
        # then fails at runtime and the second works.
        provider.set_budget_exceeded_fn(
            lambda: sum(1 for kind, _ in events if kind == "compile") >= 4
        )
        perfs = {configs[0]: math.inf, configs[1]: 1.0}
        with (
            patch.object(
                provider,
                "_create_precompile_future",
                side_effect=lambda config, fn: PrecompileFuture.skip(
                    provider._precompile_context(), config, True
                ),
            ),
            self._stubbed(
                search, bound, events, perf=lambda config: perfs.get(config, 2.0)
            ),
        ):
            results = provider.benchmark(configs)
        self.assertEqual([c for kind, c in events if kind == "compile"], configs[:4])
        self.assertEqual([c for kind, c in events if kind == "bench"], configs[:2])
        self.assertEqual(
            [r.status for r in results],
            ["error", "ok", "skipped", "skipped", "skipped", "skipped"],
        )


if __name__ == "__main__":
    unittest.main()
