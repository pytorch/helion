from __future__ import annotations

import json
import math
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from test._autotuner_test_utils import AutotunerTestCase

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import import_path
from helion._testing import onlyBackends
from helion._testing import skipIfPallasTpu
from helion._testing import skipIfRefEager
from helion._testing.cute_codegen import cpu_bind
from helion._testing.search_harness import LogLines
from helion._testing.search_harness import llm_reply_configs
from helion._testing.search_harness import scripted_llm_search
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import _MultiShapeAutotuneArgs
from helion.autotuner.config_fragment import IntegerFragment
from helion.autotuner.config_fragment import ListOf
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.llm.prompting import build_author_seed_section
from helion.autotuner.llm.prompting import build_compiler_analysis_section
from helion.autotuner.llm.workload import compute_workload_hints
from helion.autotuner.llm_search import LLMGuidedSearch
from helion.autotuner.llm_seeded_lfbo import LLMSeededSearch
from helion.autotuner.logger import AutotuneLogEntry
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.metrics import AutotuneMetrics
import helion.language as hl
from helion.runtime.config import _config_key
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

examples_dir = Path(__file__).parent.parent / "examples"

# A test that patches os.environ crashed the TPU job (pallas-tpu): on its
# exit, patch.dict restores the environment by clearing it and setting every
# variable again (mock._unpatch_dict, os.environ.update), hundreds of unsetenv
# and putenv calls, while libtpu's threads call getenv, and the process
# segfaulted there (test_profile_kwargs_and_env_overrides, on main and on
# every pull request). These tests wire the LLM autotuner, the same code under
# every backend; the TPU job skips them.
skipIfEnvironPatchOnTpu = skipIfPallasTpu(
    "patch.dict(os.environ) restores the environment by unsetenv and putenv, "
    "which races libtpu's getenv threads: segfault"
)


def _get_examples_matmul():
    """Lazy accessor to avoid CUDA init during pytest-xdist collection."""
    return import_path(examples_dir / "matmul.py").matmul


class TestLLMGuidedSearch(TestCase):
    """Tests for LLMGuidedSearch config parsing and utility methods."""

    @classmethod
    def _make_mock_search(cls, **overrides):
        """Create a minimal LLMGuidedSearch-like object for testing internal methods."""
        search = LLMGuidedSearch.__new__(LLMGuidedSearch)
        search.settings = Settings()
        search.log = AutotuningLogger(search.settings)
        search._messages = []
        search._all_benchmark_results = []
        search._latest_results_by_config_key = {}
        search.configs_per_round = 15
        search._llm_call_times = []
        search._benchmark_times = []
        search._dropped_under_overrides = []
        search.model = "gpt-5.5"
        search.api_base = None
        search.api_key = None
        search.request_timeout_s = 120.0
        search.effort_level = None
        search.fast_mode = False
        # A generation without overrides: it returns a config as it is.
        search.config_gen = SimpleNamespace(layer_overrides=lambda config: config)

        # Mock config_spec with a normalize that accepts anything.
        search.config_spec = SimpleNamespace(
            backend_name="triton",
            normalize=lambda raw, _fix_invalid=False: None,
            default_config=lambda: helion.Config(block_sizes=[64]),
            _flat_fields=dict,
            # The hook's default: a proposal is admitted as it is.
            search_proposal=lambda config, overrides: (config, ()),
        )
        search._default_config_dict = dict(search.config_spec.default_config())
        for name, value in overrides.items():
            setattr(search, name, value)
        return search

    def test_trace_records_exact_async_llm_exchange_and_seed_measurements(self):
        import tempfile

        search = self._make_mock_search(
            provider="openai_responses",
            _llm_executor=None,
            api_key="test-credential-not-for-trace",
            api_base="https://test.invalid/?token=test-url-secret",
        )
        messages = [
            {"role": "system", "content": "Return config proposals"},
            {"role": "user", "content": 'Compiler seed: {"block_sizes":[64]}'},
        ]
        response = '{\n  "configs": [{"block_sizes": [64]}]\n}'
        request_started = threading.Event()
        seed_measured = threading.Event()

        def provider(*args, **kwargs):
            request_started.set()
            self.assertTrue(seed_measured.wait(timeout=5))
            return response

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.trace.jsonl"
            search.log = AutotuningLogger(
                Settings(
                    autotune_log=str(Path(directory) / "run"), autotune_log_details=True
                )
            )
            with (
                search.log.autotune_tracing("LLMGuidedSearch"),
                patch(
                    "helion.autotuner.llm_search._call_provider", side_effect=provider
                ),
            ):
                try:
                    future = search._call_llm_async(messages)
                    self.assertTrue(request_started.wait(timeout=5))
                    # The complete request is on disk while the call is in flight.
                    request = json.loads(path.read_text().splitlines()[-1])
                    self.assertEqual(request["event"], "llm_request")
                    self.assertEqual(request["messages"], messages)
                    config = helion.Config(block_sizes=[64])
                    config_id = search.log.register_config(config)
                    self.assertIsNotNone(config_id)
                    search.log.record_autotune_entry(
                        AutotuneLogEntry(0, "ok", 1.25, None, config_id, config)
                    )
                    seed_measured.set()
                    self.assertEqual(future.result(timeout=5), response)
                finally:
                    seed_measured.set()
                    search._llm_executor.shutdown(wait=True)
            text = path.read_text()
            rows = [json.loads(line) for line in text.splitlines()]
        exchange = [row for row in rows if row["event"].startswith("llm_")]
        self.assertEqual(len(exchange), 2)
        self.assertEqual(exchange[0]["request_id"], exchange[1]["request_id"])
        self.assertEqual(exchange[1]["response"], response)
        self.assertEqual(exchange[1]["status"], "ok")
        self.assertEqual(exchange[0]["round"], 0)
        self.assertEqual(len({row["run_id"] for row in rows}), 1)
        elapsed = [row["elapsed_s"] for row in rows]
        self.assertEqual(elapsed, sorted(elapsed))
        self.assertNotIn("test-credential-not-for-trace", text)
        self.assertNotIn("test-url-secret", text)

    def test_trace_records_llm_failure_without_provider_error_body(self):
        import tempfile

        search = self._make_mock_search(provider="openai_responses")
        error = RuntimeError("provider diagnostic with test-secret")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.trace.jsonl"
            search.log = AutotuningLogger(
                Settings(
                    autotune_log=str(Path(directory) / "run"), autotune_log_details=True
                )
            )
            with (
                self.assertRaises(RuntimeError) as raised,
                search.log.autotune_tracing("LLMGuidedSearch"),
                patch("helion.autotuner.llm_search._call_provider", side_effect=error),
            ):
                search._call_llm([{"role": "user", "content": "Suggest configs"}])
            text = path.read_text()
            rows = [json.loads(line) for line in text.splitlines()]
        self.assertIs(raised.exception, error)
        response = next(row for row in rows if row["event"] == "llm_response")
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["error_type"], "RuntimeError")
        self.assertNotIn("test-secret", text)
        self.assertNotIn("response", response)
        self.assertEqual(rows[-1]["status"], "error")
        self.assertEqual(len(search._llm_call_times), 1)

    def test_parse_configs_accepts_common_llm_outputs(self):
        """LLM config parsing accepts the response shapes we expect to see in practice."""
        import json

        cases = [
            (
                "structured",
                json.dumps(
                    {"configs": [{"block_sizes": [64]}, {"block_sizes": [128]}]}
                ),
                2,
            ),
            (
                "python-literals",
                '{"configs": [{"block_sizes": [64], "maxnreg": None, "flag": True}]}',
                1,
            ),
            (
                "deduplicates",
                json.dumps({"configs": [{"block_sizes": [64]}, {"block_sizes": [64]}]}),
                1,
            ),
            ("malformed", "not json at all", 0),
        ]

        for name, response, expected in cases:
            with self.subTest(name=name):
                search = self._make_mock_search()
                configs = LLMGuidedSearch._parse_configs(search, response)
                self.assertEqual(len(configs), expected)

    def test_parse_configs_rejects_shape_guesses(self):
        """LLM config parsing rejects guessed scalar/list shapes instead of repairing them."""
        search = self._make_mock_search(
            config_spec=SimpleNamespace(
                normalize=lambda raw, _fix_invalid=False: None,
                default_config=lambda: helion.Config(block_sizes=[64, 64], num_warps=4),
                _flat_fields=lambda: {
                    "block_sizes": ListOf(IntegerFragment(1, 256, 64), length=2),
                    "num_stages": IntegerFragment(1, 8, 2),
                    "num_warps": PowerOfTwoFragment(1, 32, 4),
                },
                search_proposal=lambda config, overrides: (config, ()),
            ),
        )
        search._default_config_dict = dict(search.config_spec.default_config())

        cases = [
            ("non-power-of-two num_warps", '{"configs": [{"num_warps": 6}]}', 0),
            ("scalar block_sizes", '{"configs": [{"block_sizes": 64}]}', 0),
            ("list scalar field", '{"configs": [{"num_stages": [2]}]}', 0),
            (
                "well-shaped config",
                '{"configs": [{"block_sizes": [64, 128], "num_warps": 8, "num_stages": 2}]}',
                1,
            ),
        ]

        for name, response, expected in cases:
            with self.subTest(name=name):
                configs = LLMGuidedSearch._parse_configs(search, response)
                self.assertEqual(len(configs), expected)

    @pytest.mark.cpu_only
    def test_parse_configs_holds_each_proposal_to_the_search(self):
        """Each config of a reply passes through the backend's hook, with the
        search's overrides: one it leaves alone is benchmarked as parsed, one
        it changes as changed, and one that is not legal that way is dropped;
        the log says which."""

        asked: list[object] = []

        def search_proposal(config, overrides):
            asked.append(overrides)
            if config.block_sizes == [32]:
                raise helion.exc.InvalidConfig("block_sizes=[32] needs kept_out")
            if config.block_sizes == [16]:
                return helion.Config(block_sizes=[8]), ("kept_out",)
            return config, ()

        search = self._make_mock_search()
        search.settings.autotune_config_overrides = {"num_warps": 4}
        search.config_spec.search_proposal = search_proposal
        messages: list[str] = []
        search.log = messages.append
        response = json.dumps(
            {"configs": [{"block_sizes": [size]} for size in (64, 32, 16)]}
        )
        configs = LLMGuidedSearch._parse_configs(search, response)
        self.assertEqual([config.block_sizes for config in configs], [[64], [8]])
        self.assertEqual(asked, [{"num_warps": 4}] * 3)
        dropped = (
            "Dropped an LLM proposal that is not legal with its options as "
            "this search has them: block_sizes=[32] needs kept_out"
        )
        changed = (
            "An LLM proposal states options as this search does not propose "
            "them (kept_out); benchmarking it as the search has them"
        )
        self.assertEqual(
            messages, ["Parsed 3 valid configs from LLM response", dropped, changed]
        )

    def test_context_window_keeps_prefix_and_recent_history(self):
        """Prompt context always keeps the fixed prefix and trims only old round history."""
        from helion.autotuner.llm_search import _MAX_CONTEXT_ROUNDS

        for short_history in (False, True):
            with self.subTest(short_history=short_history):
                search = self._make_mock_search()
                search._messages = [
                    {"role": "system", "content": "system"},
                    {"role": "user", "content": "initial"},
                ]
                if short_history:
                    search._messages.append(
                        {"role": "assistant", "content": "response"}
                    )
                    expected_len = 3
                else:
                    for i in range(10):
                        search._messages.append(
                            {"role": "user", "content": f"round {i}"}
                        )
                        search._messages.append(
                            {"role": "assistant", "content": f"resp {i}"}
                        )
                    expected_len = 2 + _MAX_CONTEXT_ROUNDS * 2

                context = LLMGuidedSearch._get_context_messages(search)
                self.assertEqual(context[0]["content"], "system")
                self.assertEqual(context[1]["content"], "initial")
                self.assertEqual(len(context), expected_len)

    def test_benchmark_batch_repairs_prior_source_aliases_before_ingest(self):
        from helion.autotuner.base_search import PopulationMember
        from helion.autotuner.benchmark_provider import BenchmarkResult

        search = self._make_mock_search()
        failed_config = helion.Config(block_sizes=[64])
        alias_config = helion.Config(block_sizes=[128])
        failed_result = BenchmarkResult(
            config=failed_config,
            fn=lambda: None,
            perf=float("inf"),
            status="error",
            compile_time=0.1,
        )
        repair_result = BenchmarkResult(
            config=failed_config,
            fn=lambda: None,
            perf=1.25,
            status="deduplicated",
            compile_time=None,
        )
        alias_result = BenchmarkResult(
            config=alias_config,
            fn=lambda: None,
            perf=1.25,
            status="ok",
            compile_time=0.2,
        )
        failed_member = PopulationMember(
            fn=failed_result.fn,
            perfs=[failed_result.perf],
            flat_values=(),
            config=failed_config,
            status=failed_result.status,
            compile_time=failed_result.compile_time,
        )
        search.population = [failed_member]
        search._compiler_seed_members = []
        search._benchmarked_members = {}
        search._pinned_finalist_members = {}
        # (a search that keeps its aliases records a repaired member)
        search.config_spec.backend = SimpleNamespace(
            collapses_generated_source_aliases=lambda config_spec: False
        )
        search._latest_results_by_config_key = {
            search._config_key(failed_config): failed_result
        }
        search._all_benchmark_results = [failed_result]
        search.config_gen = SimpleNamespace(flatten=lambda _config: ())
        search.set_generation = lambda _generation: None
        search.benchmark_batch = lambda _configs, *, desc, raise_if_no_viable_config: [
            alias_result
        ]
        search.benchmark_provider = SimpleNamespace(
            take_effective_source_repairs=lambda: {
                failed_config: repair_result,
            }
        )
        search._record_benchmarked_member = lambda _member: None

        search._benchmark_and_ingest([alias_config], generation=2, desc="source alias")

        self.assertEqual(failed_member.perf, 1.25)
        self.assertEqual(failed_member.status, "deduplicated")
        self.assertIs(
            search._latest_results_by_config_key[search._config_key(failed_config)],
            repair_result,
        )
        self.assertIs(
            search._latest_results_by_config_key[search._config_key(alias_config)],
            alias_result,
        )

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("Autotuning requires compilation, not supported in ref eager mode")
    def test_autotune_runs_full_llm_guided_loop_with_mocked_provider(self):
        """LLM-guided search runs the public round loop with mocked LLM and benchmark backends."""

        class FakeBenchmarkProvider:
            def __init__(
                self,
                *,
                kernel,
                settings,
                config_spec,
                args,
                log,
                autotune_metrics,
            ) -> None:
                self.mutated_arg_indices: list[int] = []
                self.setup_called = False
                self.cleanup_called = False

            def setup(self) -> None:
                self.setup_called = True

            def cleanup(self) -> None:
                self.cleanup_called = True

            def set_budget_exceeded_fn(self, fn) -> None:
                pass

            def take_effective_source_repairs(self):
                return {}

            def take_no_viable_config_error(self) -> None:
                # (read after the seed batch of a search under overrides,
                # which this kernel's is; the seeds compile here)
                return None

            def settles_source_aliases(self) -> bool:
                return False

            def set_config_roles(self, roles) -> None:
                pass

            def unmeasured_config_values(self) -> list:
                return []

        args = (
            torch.randn([128, 128], device=DEVICE, dtype=torch.float16),
            torch.randn([128, 128], device=DEVICE, dtype=torch.float16),
        )
        bound = _get_examples_matmul().bind(args)
        # test/conftest.py keeps the suite on the single-pass verification;
        # this mocked run asserts the full-effort final selection, which the
        # search resolves from the environment when it is constructed.
        rounds_env = patch.dict(
            os.environ, {"HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS": "4"}
        )
        rounds_env.start()
        self.addCleanup(rounds_env.stop)
        search = LLMGuidedSearch(
            bound,
            args,
            configs_per_round=2,
            max_rounds=3,
            initial_random_configs=0,
        )
        search._benchmark_provider_cls = FakeBenchmarkProvider
        search._default_config_dict = dict(
            bound.config_spec.autotune_reference_config()
        )
        # ``examples/matmul.py`` fixes its range options with
        # ``autotune_config_overrides``: the default config, which seeds
        # round 0, is the reference config under them.
        (default_config,) = search._build_seed_configs()
        self.assertEqual(
            dict(default_config),
            {
                **dict(bound.config_spec.autotune_reference_config()),
                **bound.settings.autotune_config_overrides,
            },
        )
        # A bound below which a search that reads an initial population
        # chooses the timer of its candidates (CuTe names one, Triton none).
        search.short_kernel_below_us = 64.0

        def sparse_config(cfg: helion.Config) -> dict[str, object]:
            return {
                key: value
                for key, value in dict(cfg).items()
                if key not in default_config or value != default_config[key]
            }

        def collect_candidate_configs(count: int) -> list[helion.Config]:
            candidates: list[helion.Config] = []
            seen = {repr(default_config)}
            raw_candidates = [
                {"num_warps": 8},
                {"num_stages": 2},
                {"pid_type": "xyz"},
                {"num_warps": 8, "num_stages": 2},
                {"num_warps": 8, "pid_type": "xyz"},
            ]
            for raw in raw_candidates:
                parsed = search._parse_configs(json.dumps({"configs": [raw]}))
                if not parsed:
                    continue
                candidate = parsed[0]
                key = repr(candidate)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(candidate)
                if len(candidates) == count:
                    return candidates
            raise AssertionError(
                f"Could not find {count} valid non-default configs for matmul"
            )

        round0_cfg, round1_cfg = collect_candidate_configs(2)
        default_key = repr(default_config)
        round0_key = repr(round0_cfg)
        round1_key = repr(round1_cfg)
        round0_sparse = sparse_config(round0_cfg)
        round1_sparse = sparse_config(round1_cfg)

        replies = [
            [{}, round0_sparse],
            [round0_sparse, round1_sparse],
            [round1_sparse],
        ]
        perf_by_key = {
            default_key: 10.0,
            round0_key: 5.0,
            round1_key: 3.0,
        }
        rebench_perf_by_key = {
            default_key: 9.5,
            round0_key: 4.5,
            round1_key: 2.5,
        }

        class FakeFinalSelectionMeasurer:
            """Stands in for the steady-window timer of the full-effort final
            selection, which replaces the legacy final verification pass."""

            def __init__(self) -> None:
                self.finalists = []
                self.windows: list[tuple[str, int, int]] = []

            def __call__(self, finalists, policy):
                self.finalists = list(finalists)
                return self

            def __enter__(self):
                return self

            def __exit__(self, *exc_info) -> None:
                pass

            def warm(self, index: int, duration_ms: int) -> float:
                self.windows.append(("warm", index, duration_ms))
                return rebench_perf_by_key[repr(self.finalists[index].config)]

            def measure(
                self,
                index: int,
                warmup_ms: int,
                rep_ms: int,
                l2_flush_mode: str | None = None,
            ) -> float:
                self.windows.append(("measure", index, rep_ms))
                return rebench_perf_by_key[repr(self.finalists[index].config)]

        final_selection = FakeFinalSelectionMeasurer()

        log_lines = LogLines()
        search.log.add_handler(log_lines)

        with (
            # The suite caps the final verification at two finalists
            # (test/conftest.py); this mocked run asserts the code default.
            patch.dict(
                os.environ,
                {"HELION_AUTOTUNE_FINAL_REBENCHMARK_TOP_K": "8"},
                clear=False,
            ),
            # The fixture defines timings for the three LLM proposals.
            # Model unsupported compiler variants as compile failures and
            # verify that refinement preserves those measured fallbacks.
            scripted_llm_search(
                replies,
                lambda config: perf_by_key[repr(config)],
                reread=lambda config: rebench_perf_by_key[repr(config)],
                failing=("Compiler-option refinement",),
            ) as run,
            patch.object(search, "_final_selection_measurer", new=final_selection),
        ):
            best = search.autotune(skip_cache=True)

        # What the scripted search did, under the names it is checked by.
        llm_requests = run.requests
        async_request_count = run.async_requests
        sync_request_count = run.sync_requests
        benchmark_batches = [
            (desc, [sparse_config(config) for config in configs])
            for desc, configs in run.batches
        ]
        refinement_configs = run.failed
        rebenchmark_descs = run.rebenchmarks

        self.assertEqual(dict(best), dict(round1_cfg))
        self.assertTrue(search.benchmark_provider.setup_called)
        self.assertTrue(search.benchmark_provider.cleanup_called)
        self.assertEqual(len(llm_requests), 3)
        self.assertEqual(async_request_count, 1)
        self.assertEqual(sync_request_count, 2)
        self.assertEqual([len(messages) for messages in llm_requests], [2, 4, 6])
        self.assertIn("4.5000 ms", llm_requests[1][-1]["content"])
        self.assertIn("2.5000 ms", llm_requests[2][-1]["content"])
        self.assertEqual(
            [desc for desc, _ in benchmark_batches],
            ["Round 0 seed", "Round 0 LLM", "Round 1"],
        )
        self.assertEqual(benchmark_batches[0][1], [sparse_config(default_config)])
        self.assertEqual(benchmark_batches[1][1], [round0_sparse])
        self.assertEqual(benchmark_batches[2][1], [round1_sparse])
        # At full effort the harness-grade final selection replaces the legacy
        # "Final verification" rebenchmark pass: the three shortlisted configs
        # run the steady-window rounds and the median picks the result.
        self.assertEqual(
            rebenchmark_descs,
            ["Round 0: verifying top configs", "Round 1: verifying top configs"],
        )
        self.assertEqual(len(final_selection.finalists), 3)
        rounds = [w for w in final_selection.windows if w[0] == "measure"]
        self.assertEqual(len(rounds), 3 * 4)
        self.assertTrue(
            any(
                line.startswith(
                    "Final selection: 3 shortlisted, 3 finalists x 4 rounds"
                )
                for line in log_lines.messages
            ),
            log_lines.messages,
        )
        final_metrics = search._autotune_metrics.final_selection
        assert final_metrics is not None
        self.assertEqual(final_metrics["finalists"], 3)
        self.assertEqual(
            search._autotune_metrics.num_configs_tested, 3 + len(refinement_configs)
        )
        self.assertEqual(
            search._autotune_metrics.num_compile_failures, len(refinement_configs)
        )
        if search.config_spec.backend_name == "cute":
            self.assertTrue(refinement_configs)
            refinement = search._autotune_metrics.compiler_refinement
            assert refinement is not None
            self.assertTrue(refinement["completed"])
            self.assertEqual(refinement["new_trials"], len(refinement_configs))
        self.assertEqual(len(search._all_benchmark_results), 3)
        self.assertEqual(len(search.population), 3)
        self.assertEqual(len(search._benchmarked_members), 3)
        self.assertEqual(search.best.perf, 2.5)
        self.assertEqual(dict(best), dict(round1_cfg))
        self.assertEqual(dict(search.best.config), dict(round1_cfg))
        # Every round's batch is timed as it comes: the loop reads no
        # initial population, so it never reaches the timer choice
        # (``_settle_candidate_timer``) and its readings stay on one timer.
        self.assertFalse(search._candidate_timer_settled)
        self.assertFalse(search.traces_candidates)

    def test_initial_llm_response_propagates_failure(self):
        """Round 0 LLM future failures are not silently swallowed."""
        import concurrent.futures

        search = self._make_mock_search()
        future: concurrent.futures.Future[str] = concurrent.futures.Future()
        future.set_exception(RuntimeError("simulated provider 401"))
        with self.assertRaisesRegex(RuntimeError, "simulated provider 401"):
            search._wait_for_initial_llm_response(future)

    @pytest.mark.cpu_only
    def test_parse_configs_takes_each_proposal_under_the_overrides(self):
        """Each config of a reply is taken as the search's generation layers
        its overrides over it: as parsed where there are none, and one the
        overrides are not legal on is dropped and logged, and the search
        keeps why."""

        def layer_overrides(config):
            if config.block_sizes == [32]:
                raise helion.exc.InvalidConfig("num_warps=8 needs block_sizes above 32")
            return helion.Config(**{**config.config, "num_warps": 8})

        search = self._make_mock_search()
        messages: list[str] = []
        search.log = messages.append
        response = json.dumps({"configs": [{"block_sizes": [32]}, {"num_warps": 4}]})
        parsed = [
            helion.Config(block_sizes=[32]),
            helion.Config(block_sizes=[64], num_warps=4),
        ]
        self.assertEqual(LLMGuidedSearch._parse_configs(search, response), parsed)
        search.config_gen = SimpleNamespace(layer_overrides=layer_overrides)
        self.assertEqual(
            LLMGuidedSearch._parse_configs(search, response),
            [helion.Config(block_sizes=[64], num_warps=8)],
        )
        dropped = (
            "Dropped a config that is not legal under "
            "autotune_config_overrides: num_warps=8 needs block_sizes above 32"
        )
        self.assertEqual(
            messages, ["Parsed 2 valid configs from LLM response"] * 2 + [dropped]
        )
        self.assertEqual(
            search._dropped_under_overrides, ["num_warps=8 needs block_sizes above 32"]
        )


class TestAuthorSeedConfigPrompt(TestCase):
    """Author-provided autotune_seed_configs surface in the initial prompt."""

    def test_renders_all_seed_config_values(self):
        kernel = SimpleNamespace(
            settings=Settings(
                autotune_seed_configs=[
                    helion.Config(block_sizes=[1, 1]),
                    helion.Config(block_sizes=[16, 16], num_warps=8),
                ]
            )
        )
        section = build_author_seed_section(kernel)
        self.assertIn("Author Seed Configs", section)
        self.assertIn('"block_sizes":[1,1]', section)
        self.assertIn('"block_sizes":[16,16]', section)
        self.assertIn('"num_warps":8', section)

    def test_empty_when_no_author_seeds(self):
        kernel = SimpleNamespace(settings=Settings())
        self.assertEqual(build_author_seed_section(kernel), "")


class TestCompilerAnalysisPrompt(TestCase):
    """Compiler-fired heuristics + analytical seed configs surface in the prompt."""

    def test_renders_heuristic_name_purpose_and_seed(self):
        config_spec = SimpleNamespace(
            autotuner_heuristics=["triton_skinny_gemm"],
            compiler_seed_configs=[helion.Config(block_sizes=[64, 64, 256])],
        )
        section = build_compiler_analysis_section(config_spec)
        self.assertIn("Compiler Analysis", section)
        self.assertIn("triton_skinny_gemm", section)
        self.assertIn("skinny GEMM", section)
        self.assertIn('"block_sizes":[64,64,256]', section)
        self.assertIn("structural prior", section.lower())

    def test_empty_when_nothing_fired(self):
        config_spec = SimpleNamespace(autotuner_heuristics=[], compiler_seed_configs=[])
        self.assertEqual(build_compiler_analysis_section(config_spec), "")


def _meta_tensor(shape: list[int]) -> torch.Tensor:
    """Shape/dtype-only tensor for workload-hint tests (no real device needed)."""
    return torch.randn(shape, device="meta", dtype=torch.float16)  # @ignore-device-lint


class TestReductionWorkloadHints(TestCase):
    """Pure (non-attention, non-matmul) reductions get cache-eviction guidance."""

    def test_reduction_gets_eviction_hint_family_general(self):
        args = (_meta_tensor([1024, 1024]),)
        hints = compute_workload_hints(
            args,
            flat_fields={},
            backend="triton",
            workload_traits=frozenset({"reduction"}),
        )
        self.assertIn("load_eviction_policies", hints)
        self.assertIn("last", hints.lower())
        # Family-general: no specific kernel name or shape.
        self.assertNotIn("softmax", hints.lower())
        self.assertNotIn("1024", hints)

    def test_not_emitted_for_matmul_attention_or_non_reduction(self):
        sentence = "memory-bound reduction/normalization that streams"
        for traits in (
            frozenset({"matmul", "reduction"}),
            frozenset({"matmul", "reduction", "attention_reduction"}),
            frozenset(),
        ):
            with self.subTest(traits=sorted(traits)):
                args = (
                    _meta_tensor([1024, 1024]),
                    _meta_tensor([1024, 1024]),
                )
                hints = compute_workload_hints(
                    args,
                    flat_fields={},
                    backend="triton",
                    workload_traits=traits,
                )
                self.assertNotIn(sentence, hints)


class TestLargeMatmulWorkloadHints(TestCase):
    """Large standalone 2D GEMMs get coherent flat + small-K guidance.

    The default matmul guidance is counterproductive for a large GEMM (it pushes
    persistent and caps K-tile at 64); the large branch suppresses it and
    recommends flat pid + K-tile 32. Double-gated to a rank-2 pure-matmul
    workload so it cannot leak to fused or batched (SSM-style) kernels.
    """

    _PERSISTENT_PUSH = "try pid_type='persistent_blocked' with l2_groupings"
    _DEFAULT_START_TILE = "as starting point"

    @staticmethod
    def _hints(shapes, traits=frozenset({"matmul"})):
        args = tuple(_meta_tensor(s) for s in shapes)
        return compute_workload_hints(
            args,
            flat_fields={},
            backend="triton",
            workload_traits=frozenset(traits),
        )

    def test_large_2d_gemm_gets_flat_k32_and_suppresses_default(self):
        hints = self._hints([[4096, 4096], [4096, 4096]])
        self.assertIn("large compute-bound GEMM", hints)
        self.assertIn("K-tile 32", hints)
        self.assertIn("pid_type='flat'", hints)
        self.assertNotIn(self._PERSISTENT_PUSH, hints)
        self.assertNotIn(self._DEFAULT_START_TILE, hints)

    def test_medium_gemm_keeps_default_guidance(self):
        hints = self._hints([[2048, 2048], [2048, 2048]])
        self.assertNotIn("large compute-bound GEMM", hints)
        self.assertIn(self._DEFAULT_START_TILE, hints)

    def test_does_not_leak_to_fused_batched_or_non_matmul(self):
        # Fused matmul+reduction, batched (rank-3) operands, and non-matmul
        # workloads must never get the standalone large-GEMM hint.
        cases = (
            ([[4096, 4096], [4096, 4096]], frozenset({"matmul", "reduction"})),
            ([[8, 4096, 4096], [8, 4096, 4096]], frozenset({"matmul"})),
            ([[4096, 4096]], frozenset()),
        )
        for shapes, traits in cases:
            with self.subTest(traits=sorted(traits), rank=len(shapes[0])):
                self.assertNotIn(
                    "large compute-bound GEMM", self._hints(shapes, traits)
                )


class TestLLMTransport(TestCase):
    """Tests for provider selection and HTTP payload translation."""

    @staticmethod
    def _response_payload(
        provider: str, text: str = '{"configs": []}'
    ) -> dict[str, object]:
        if provider == "openai_responses":
            return {"output": [{"content": [{"type": "text", "text": text}]}]}
        return {"content": [{"type": "text", "text": text}]}

    @skipIfEnvironPatchOnTpu
    def test_vertex_provider_request_shape(self):
        """The vertex provider posts a model-less Anthropic body to the Vertex
        publisher rawPredict URL, and extra headers parse from JSON / lines."""
        from helion.autotuner.llm.transport import _extra_headers
        from helion.autotuner.llm.transport import call_provider
        from helion.autotuner.llm.transport import infer_provider
        from helion.autotuner.llm.transport import normalize_provider

        self.assertEqual(normalize_provider("vertex"), "vertex")
        self.assertEqual(infer_provider("vertex/claude-sonnet-4-5"), "vertex")

        captured = {}

        def fake_post_json(url, payload, headers, *, request_timeout_s):
            captured.update(url=url, payload=payload, headers=headers)
            return self._response_payload("anthropic")

        env = {
            "HELION_LLM_VERTEX_PROJECT": "proj-123",
            "HELION_LLM_VERTEX_LOCATION": "us-east5",
            "HELION_LLM_EXTRA_HEADERS": '{"X-Gateway": "abc"}',
        }
        with patch.dict(os.environ, env, clear=False):
            with patch(
                "helion.autotuner.llm.transport._post_json",
                side_effect=fake_post_json,
            ):
                text = call_provider(
                    "vertex",
                    model="vertex/claude-sonnet-4-5",
                    api_base="https://gw.example/v1",
                    api_key="tok",
                    messages=[{"role": "user", "content": "suggest configs"}],
                    max_output_tokens=256,
                    request_timeout_s=60.0,
                )
            self.assertEqual(text, '{"configs": []}')
            self.assertEqual(
                captured["url"],
                "https://gw.example/v1/projects/proj-123/locations/us-east5"
                "/publishers/anthropic/models/claude-sonnet-4-5:rawPredict",
            )
            self.assertNotIn("model", captured["payload"])
            self.assertEqual(
                captured["payload"]["anthropic_version"], "vertex-2023-10-16"
            )
            self.assertEqual(captured["headers"]["Authorization"], "Bearer tok")
            self.assertEqual(_extra_headers(), {"X-Gateway": "abc"})

        with patch.dict(
            os.environ,
            {"HELION_LLM_EXTRA_HEADERS": "X-One: 1\nX-Two: two"},
            clear=False,
        ):
            self.assertEqual(_extra_headers(), {"X-One": "1", "X-Two": "two"})

    @skipIfEnvironPatchOnTpu
    def test_vertex_provider_standard_env_fallback(self):
        """With the helion-specific knobs unset, the vertex provider resolves the
        endpoint/project/location from the standard Anthropic-on-Vertex SDK env
        vars (so a pre-configured environment needs no extra setup)."""
        from helion.autotuner.llm.transport import call_provider

        captured = {}

        def fake_post_json(url, payload, headers, *, request_timeout_s):
            captured.update(url=url, payload=payload, headers=headers)
            return self._response_payload("anthropic")

        env = {
            "ANTHROPIC_VERTEX_BASE_URL": "https://std.example/v1",
            "ANTHROPIC_VERTEX_PROJECT_ID": "std-proj",
            "CLOUD_ML_REGION": "global",
        }
        with patch.dict(os.environ, env, clear=False):
            for stale in (
                "HELION_LLM_API_BASE",
                "HELION_LLM_VERTEX_PROJECT",
                "HELION_LLM_VERTEX_LOCATION",
            ):
                os.environ.pop(stale, None)
            with patch(
                "helion.autotuner.llm.transport._post_json",
                side_effect=fake_post_json,
            ):
                call_provider(
                    "vertex",
                    model="vertex/claude-sonnet-4-5",
                    api_base=None,
                    api_key=None,
                    messages=[{"role": "user", "content": "suggest configs"}],
                    max_output_tokens=256,
                    request_timeout_s=60.0,
                )
            self.assertEqual(
                captured["url"],
                "https://std.example/v1/projects/std-proj/locations/global"
                "/publishers/anthropic/models/claude-sonnet-4-5:rawPredict",
            )

    @skipIfEnvironPatchOnTpu
    def test_transport_helpers_and_http_request_shapes(self):
        """Provider helpers build the expected request/response shapes for each backend."""
        from helion.autotuner.llm.transport import _resolve_api_base
        from helion.autotuner.llm.transport import _resolve_api_key
        from helion.autotuner.llm.transport import _resolve_v1_endpoint
        from helion.autotuner.llm.transport import call_provider
        from helion.autotuner.llm.transport import extract_anthropic_text
        from helion.autotuner.llm.transport import extract_openai_response_text
        from helion.autotuner.llm.transport import infer_provider
        from helion.autotuner.llm.transport import normalize_effort_level
        from helion.autotuner.llm.transport import responses_input_from_messages
        from helion.autotuner.llm.transport import split_system_messages

        self.assertEqual(infer_provider("claude-opus-4-7"), "anthropic")
        self.assertEqual(infer_provider("gpt-5.5"), "openai_responses")
        self.assertEqual(infer_provider("custom/model"), "unsupported")
        self.assertEqual(infer_provider("custom/model", "anthropic"), "anthropic")
        self.assertEqual(infer_provider("custom/model", "openai"), "openai_responses")
        self.assertEqual(normalize_effort_level("MAX"), "max")
        self.assertEqual(normalize_effort_level("off"), "none")
        with self.assertRaisesRegex(ValueError, "Unsupported LLM provider"):
            infer_provider("gpt-5.5", "bogus")
        with self.assertRaisesRegex(ValueError, "Unsupported LLM effort level"):
            normalize_effort_level("bogus")

        self.assertEqual(
            _resolve_v1_endpoint("https://api.openai.com", "responses"),
            "https://api.openai.com/v1/responses",
        )
        self.assertEqual(
            _resolve_v1_endpoint("https://api.openai.com/v1", "responses"),
            "https://api.openai.com/v1/responses",
        )
        self.assertEqual(
            _resolve_v1_endpoint("https://proxy.example/v1/messages", "messages"),
            "https://proxy.example/v1/messages",
        )
        self.assertEqual(
            _resolve_api_base("openai_responses", "https://explicit.example/v1"),
            "https://explicit.example/v1",
        )
        self.assertEqual(
            _resolve_api_key("openai_responses", "explicit-key"), "explicit-key"
        )

        system, history = split_system_messages(
            [
                {"role": "system", "content": "tune kernels"},
                {"role": "user", "content": "suggest configs"},
                {"role": "assistant", "content": '{"configs": []}'},
            ]
        )
        self.assertEqual(system, "tune kernels")
        self.assertEqual(
            [message["role"] for message in history], ["user", "assistant"]
        )

        payload = responses_input_from_messages(
            [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world"},
            ]
        )
        self.assertEqual(
            payload[0]["content"], [{"type": "input_text", "text": "hello"}]
        )
        self.assertEqual(
            payload[1]["content"], [{"type": "output_text", "text": "world"}]
        )
        self.assertEqual(
            extract_openai_response_text(
                {
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "text", "text": '{"configs": []}'}],
                        }
                    ]
                }
            ),
            '{"configs": []}',
        )
        self.assertEqual(
            extract_anthropic_text(
                {
                    "content": [
                        {"type": "text", "text": '{"configs": [{"num_warps": 4}]}'}
                    ]
                }
            ),
            '{"configs": [{"num_warps": 4}]}',
        )

        captured = {}
        messages = [
            {"role": "system", "content": "tune kernels"},
            {"role": "user", "content": "suggest configs"},
            {"role": "assistant", "content": '{"configs": []}'},
        ]

        def fake_post_json(url, payload, headers, *, request_timeout_s):
            captured["url"] = url
            captured["payload"] = payload
            captured["headers"] = headers
            captured["request_timeout_s"] = request_timeout_s

        cases = [
            {
                "name": "openai",
                "provider": "openai_responses",
                "response_payload": self._response_payload("openai_responses"),
                "expected_text": '{"configs": []}',
                "model": "gpt-5.5",
                "api_base": "https://api.openai.com",
                "expected_url": "https://api.openai.com/v1/responses",
                "api_key": "openai-test-key",
                "request_assertions": lambda captured: (
                    self.assertEqual(
                        captured["headers"]["Authorization"],
                        "Bearer openai-test-key",
                    ),
                    self.assertEqual(
                        captured["payload"]["instructions"], "tune kernels"
                    ),
                    self.assertEqual(captured["payload"]["input"][0]["role"], "user"),
                ),
            },
            {
                "name": "anthropic",
                "provider": "anthropic",
                "response_payload": self._response_payload(
                    "anthropic", '{"configs": [{"num_warps": 4}]}'
                ),
                "expected_text": '{"configs": [{"num_warps": 4}]}',
                "model": "claude-opus-4-7",
                "api_base": "https://api.anthropic.com",
                "expected_url": "https://api.anthropic.com/v1/messages",
                "api_key": "anthropic-test-key",
                "request_assertions": lambda captured: (
                    self.assertEqual(
                        captured["headers"]["x-api-key"],
                        "anthropic-test-key",
                    ),
                    self.assertEqual(captured["payload"]["system"], "tune kernels"),
                    self.assertEqual(
                        captured["payload"]["messages"][0]["role"], "user"
                    ),
                ),
            },
        ]

        for case in cases:
            with self.subTest(name=case["name"]):
                captured.clear()

                def fake_post_json_with_response(
                    url,
                    payload,
                    headers,
                    *,
                    request_timeout_s,
                    response_payload=case["response_payload"],
                ):
                    fake_post_json(
                        url,
                        payload,
                        headers,
                        request_timeout_s=request_timeout_s,
                    )
                    return response_payload

                with (
                    patch.dict(os.environ, {}, clear=True),
                    patch(
                        "helion.autotuner.llm.transport._post_json",
                        side_effect=fake_post_json_with_response,
                    ),
                ):
                    response = call_provider(
                        case["provider"],
                        model=case["model"],
                        api_base=case["api_base"],
                        api_key=case["api_key"],
                        messages=messages,
                        max_output_tokens=512,
                        request_timeout_s=120.0,
                    )
                self.assertEqual(response, case["expected_text"])
                self.assertEqual(captured["url"], case["expected_url"])
                self.assertEqual(captured["request_timeout_s"], 120.0)
                case["request_assertions"](captured)

    def test_supports_anthropic_adaptive_version_matrix(self):
        """Adaptive-thinking detection follows per-family minimum versions."""
        from helion.autotuner.llm.transport import _supports_anthropic_adaptive

        cases = {
            # Opus 4.5+ supports adaptive; 4.4 / 4.1 / 4 (no minor) do not.
            "claude-opus-4-5": True,
            "claude-opus-4-6": True,
            "claude-opus-4-7": True,
            "claude-opus-4-4": False,
            "claude-opus-4-1": False,
            "claude-opus-4": False,
            # Sonnet only crosses the threshold at 4.6.
            "claude-sonnet-4-6": True,
            "claude-sonnet-4-5": False,
            # Variants and date suffixes still match the family/version prefix.
            "claude-opus-4-7[1m]": True,
            "claude-opus-4-7-20260201": True,
            # A bare date suffix (no minor) must not be parsed as minor=20250514.
            "claude-opus-4-20250514": False,
            # Future major / minor releases auto-recognized.
            "claude-opus-5-0": True,
            "claude-opus-4-99": True,
            "claude-sonnet-5-0": True,
            # Families without an adaptive entry stay on the legacy path.
            "claude-haiku-4-5": False,
            # Old-naming models (version before family) never match.
            "claude-3-5-sonnet-20241022": False,
            "claude-3-7-sonnet-20250219": False,
            # Non-Anthropic / unknown model strings fall through.
            "gpt-5.5": False,
            "custom-model": False,
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                self.assertEqual(_supports_anthropic_adaptive(model), expected)

    def test_transport_effort_level_payloads(self):
        """Reasoning effort maps to provider-specific request payload fields."""
        from helion.autotuner.llm.transport import call_provider

        captured = {}
        messages = [{"role": "user", "content": "suggest configs"}]

        def fake_post_json(url, payload, headers, *, request_timeout_s):
            captured["payload"] = payload
            if "input" in payload:
                return self._response_payload("openai_responses")
            return self._response_payload("anthropic")

        # gpt-5.5 supports the xhigh effort level, so the provider-neutral "max"
        # maps directly to xhigh on the OpenAI side.
        with patch(
            "helion.autotuner.llm.transport._post_json",
            side_effect=fake_post_json,
        ):
            call_provider(
                "openai_responses",
                model="gpt-5.5",
                api_base="https://api.openai.com",
                api_key="openai-test-key",
                messages=messages,
                max_output_tokens=512,
                request_timeout_s=120.0,
                effort_level="max",
            )
        self.assertEqual(captured["payload"]["reasoning"], {"effort": "xhigh"})
        # Responses counts reasoning against max_output_tokens, so the request
        # reserves the xhigh reasoning budget (65536) + visible output (512).
        self.assertEqual(captured["payload"]["max_output_tokens"], 66048)

        # Older OpenAI models without xhigh support fall back to "high" for the
        # provider-neutral "max" knob.
        captured.clear()
        with patch(
            "helion.autotuner.llm.transport._post_json",
            side_effect=fake_post_json,
        ):
            call_provider(
                "openai_responses",
                model="gpt-5-2",
                api_base="https://api.openai.com",
                api_key="openai-test-key",
                messages=messages,
                max_output_tokens=512,
                request_timeout_s=120.0,
                effort_level="max",
            )
        self.assertEqual(captured["payload"]["reasoning"], {"effort": "high"})
        self.assertEqual(captured["payload"]["max_output_tokens"], 33280)

        # Modern Claude models (Opus 4.5+, Sonnet 4.6+) use adaptive thinking;
        # the model self-picks its budget so no budget_tokens is sent. Required on
        # Opus 4.7 where manual budget_tokens returns HTTP 400.
        captured.clear()
        with patch(
            "helion.autotuner.llm.transport._post_json",
            side_effect=fake_post_json,
        ):
            call_provider(
                "anthropic",
                model="claude-opus-4-7",
                api_base="https://api.anthropic.com",
                api_key="anthropic-test-key",
                messages=messages,
                max_output_tokens=512,
                request_timeout_s=120.0,
                effort_level="max",
            )
        self.assertEqual(captured["payload"]["thinking"], {"type": "adaptive"})
        self.assertEqual(captured["payload"]["output_config"], {"effort": "max"})
        # max_tokens reserves the adaptive thinking budget (24000) + visible output (512).
        self.assertEqual(captured["payload"]["max_tokens"], 24512)
        self.assertNotIn("temperature", captured["payload"])

        # Legacy Claude models (Opus 4 / Sonnet 4.5 and earlier) still go through
        # the manual budget_tokens path with the same low/medium/high/max table.
        captured.clear()
        with patch(
            "helion.autotuner.llm.transport._post_json",
            side_effect=fake_post_json,
        ):
            call_provider(
                "anthropic",
                model="claude-opus-4",
                api_base="https://api.anthropic.com",
                api_key="anthropic-test-key",
                messages=messages,
                max_output_tokens=512,
                request_timeout_s=120.0,
                effort_level="high",
            )
        self.assertEqual(
            captured["payload"]["thinking"],
            {"type": "enabled", "budget_tokens": 8192},
        )
        self.assertEqual(captured["payload"]["max_tokens"], 8704)
        self.assertNotIn("output_config", captured["payload"])

    def test_incomplete_openai_response_raises(self):
        """A Responses payload cut off at max_output_tokens raises instead of
        returning text that cannot parse."""
        from helion.autotuner.llm.transport import call_provider
        from helion.autotuner.llm.transport import extract_openai_response_text

        response = {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [{"content": [{"type": "text", "text": '{"configs": [{'}]}],
        }
        with (
            patch("helion.autotuner.llm.transport._post_json", return_value=response),
            self.assertRaisesRegex(
                RuntimeError, "Incomplete.*max_output_tokens.*HELION_LLM_EFFORT_LEVEL"
            ),
        ):
            call_provider(
                "openai_responses",
                model="gpt-5.5",
                api_base="https://api.openai.com",
                api_key="openai-test-key",
                messages=[{"role": "user", "content": "suggest configs"}],
                max_output_tokens=512,
                request_timeout_s=120.0,
                effort_level="high",
            )
        # Other reasons get no token-budget hint.
        filtered = {**response, "incomplete_details": {"reason": "content_filter"}}
        with self.assertRaises(RuntimeError) as raised:
            extract_openai_response_text(filtered)
        self.assertIn("content_filter", str(raised.exception))
        self.assertNotIn("HELION_LLM_EFFORT_LEVEL", str(raised.exception))

    def test_transport_fast_mode_payload_and_headers(self):
        """Fast mode sets the Anthropic beta header + speed body field, and is
        orthogonal to effort_level — both can be sent on the same request."""
        from helion.autotuner.llm.transport import call_provider

        captured = {}
        messages = [{"role": "user", "content": "suggest configs"}]

        def fake_post_json(url, payload, headers, *, request_timeout_s):
            captured["payload"] = payload
            captured["headers"] = headers
            if "input" in payload:
                return self._response_payload("openai_responses")
            return self._response_payload("anthropic")

        # fast_mode alone on Opus 4.7: only `speed: "fast"` + beta header, no thinking.
        with patch(
            "helion.autotuner.llm.transport._post_json",
            side_effect=fake_post_json,
        ):
            call_provider(
                "anthropic",
                model="claude-opus-4-7",
                api_base="https://api.anthropic.com",
                api_key="anthropic-test-key",
                messages=messages,
                max_output_tokens=512,
                request_timeout_s=120.0,
                fast_mode=True,
            )
        self.assertEqual(captured["headers"]["anthropic-beta"], "fast-mode-2026-02-01")
        self.assertEqual(captured["payload"]["speed"], "fast")
        self.assertNotIn("thinking", captured["payload"])
        self.assertNotIn("temperature", captured["payload"])
        self.assertEqual(captured["payload"]["max_tokens"], 512)

        # fast_mode + effort_level=max on Opus 4.7: both speed and adaptive thinking
        # are forwarded (the Anthropic API accepts the combination).
        captured.clear()
        with patch(
            "helion.autotuner.llm.transport._post_json",
            side_effect=fake_post_json,
        ):
            call_provider(
                "anthropic",
                model="claude-opus-4-7",
                api_base="https://api.anthropic.com",
                api_key="anthropic-test-key",
                messages=messages,
                max_output_tokens=512,
                request_timeout_s=120.0,
                effort_level="max",
                fast_mode=True,
            )
        self.assertEqual(captured["headers"]["anthropic-beta"], "fast-mode-2026-02-01")
        self.assertEqual(captured["payload"]["speed"], "fast")
        self.assertEqual(captured["payload"]["thinking"], {"type": "adaptive"})
        self.assertEqual(captured["payload"]["output_config"], {"effort": "max"})
        self.assertNotIn("temperature", captured["payload"])

        # OpenAI: fast_mode is accepted but is a no-op (no beta header, no speed field).
        captured.clear()
        with patch(
            "helion.autotuner.llm.transport._post_json",
            side_effect=fake_post_json,
        ):
            call_provider(
                "openai_responses",
                model="gpt-5.5",
                api_base="https://api.openai.com",
                api_key="openai-test-key",
                messages=messages,
                max_output_tokens=512,
                request_timeout_s=120.0,
                fast_mode=True,
            )
        self.assertNotIn("anthropic-beta", captured["headers"])
        self.assertNotIn("speed", captured["payload"])


class TestBedrockTransport(TestCase):
    """Tests for the AWS Bedrock provider (boto3/SigV4, no API key)."""

    def test_infer_provider_requires_explicit_bedrock_prefix(self):
        """Bedrock must be opted into with an explicit `bedrock/` prefix (or the
        HELION_LLM_PROVIDER override). Bare region-prefixed Bedrock model IDs are
        NOT auto-routed, since the same string can be served by the direct API."""
        from helion.autotuner.llm.transport import infer_provider

        cases = {
            # Explicit bedrock/ prefix -> bedrock.
            "bedrock/us.anthropic.claude-sonnet-4-6": "bedrock",
            "bedrock/us.anthropic.claude-opus-4-8": "bedrock",
            # Bare region-prefixed Bedrock IDs are NOT auto-detected.
            "us.anthropic.claude-sonnet-4-6": "unsupported",
            "apac.anthropic.claude-3-5-haiku-20241022-v1:0": "unsupported",
            # Bare Anthropic / OpenAI IDs keep their existing providers.
            "claude-opus-4-7": "anthropic",
            "anthropic/claude-3-5-sonnet": "anthropic",
            "gpt-5.5": "openai_responses",
            "custom/model": "unsupported",
            # Explicit provider override still routes a bare id to bedrock.
            ("us.anthropic.claude-sonnet-4-6", "bedrock"): "bedrock",
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                if isinstance(model, tuple):
                    self.assertEqual(infer_provider(model[0], model[1]), expected)
                else:
                    self.assertEqual(infer_provider(model), expected)

    def test_normalize_provider_aliases_and_error(self):
        """Bedrock provider aliases canonicalize; bedrock joins the error message."""
        from helion.autotuner.llm.transport import normalize_provider

        for alias in ("bedrock", "aws_bedrock", "aws-bedrock"):
            with self.subTest(alias=alias):
                self.assertEqual(normalize_provider(alias), "bedrock")
        with self.assertRaisesRegex(ValueError, "bedrock"):
            normalize_provider("bogus")

    def test_strip_provider_prefix_drops_bedrock(self):
        """The bedrock/ prefix is stripped like anthropic/ and openai/."""
        from helion.autotuner.llm.transport import strip_provider_prefix

        self.assertEqual(
            strip_provider_prefix("bedrock/us.anthropic.claude-opus-4-8"),
            "us.anthropic.claude-opus-4-8",
        )
        self.assertEqual(
            strip_provider_prefix("us.anthropic.claude-opus-4-8"),
            "us.anthropic.claude-opus-4-8",
        )

    def test_temperature_deprecated_version_matrix(self):
        """`temperature` deprecation follows per-family minimum versions and
        tolerates Bedrock-prefixed IDs."""
        from helion.autotuner.llm.transport import _temperature_deprecated

        cases = {
            # Opus 4.7+ rejects temperature (both bare and Bedrock-prefixed forms).
            "claude-opus-4-7": True,
            "claude-opus-4-8": True,
            "us.anthropic.claude-opus-4-7": True,
            "us.anthropic.claude-opus-4-8": True,
            "us.anthropic.claude-opus-5-0": True,
            # Opus 4.6 and earlier still accept temperature.
            "claude-opus-4-6": False,
            "us.anthropic.claude-opus-4-6-v1": False,
            "us.anthropic.claude-opus-4-5-20251101-v1:0": False,
            # Sonnet has no temperature-deprecation entry -> always accepts it.
            "claude-sonnet-4-6": False,
            "us.anthropic.claude-sonnet-4-6": False,
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0": False,
            # Non-Anthropic / unknown strings fall through.
            "gpt-5.5": False,
            "custom-model": False,
        }
        for model, expected in cases.items():
            with self.subTest(model=model):
                self.assertEqual(_temperature_deprecated(model), expected)

    @skipIfEnvironPatchOnTpu
    def test_resolve_bedrock_region_precedence(self):
        """Region comes from api_base override first, then AWS_REGION,
        then AWS_DEFAULT_REGION."""
        from helion.autotuner.llm.transport import _resolve_bedrock_region

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_resolve_bedrock_region("us-west-2"), "us-west-2")
            self.assertIsNone(_resolve_bedrock_region(None))
        with patch.dict(os.environ, {"AWS_REGION": "us-east-1"}, clear=True):
            self.assertEqual(_resolve_bedrock_region(None), "us-east-1")
            # Explicit api_base still wins over the env var.
            self.assertEqual(_resolve_bedrock_region("eu-west-1"), "eu-west-1")
        with patch.dict(os.environ, {"AWS_DEFAULT_REGION": "ap-south-1"}, clear=True):
            self.assertEqual(_resolve_bedrock_region(None), "ap-south-1")

    @skipIfEnvironPatchOnTpu
    def test_call_provider_bedrock_invokes_boto3_and_extracts_text(self):
        """call_provider('bedrock', ...) builds the Anthropic body, moves the
        model to modelId, adds anthropic_version, and parses the response."""
        import json

        from helion.autotuner.llm.transport import call_provider

        captured = {}

        class FakeBody:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self) -> bytes:
                return self._payload

        class FakeBedrockClient:
            def invoke_model(self, *, modelId, body):
                captured["modelId"] = modelId
                captured["body"] = json.loads(body)
                resp = {"content": [{"type": "text", "text": '{"configs": []}'}]}
                return {"body": FakeBody(json.dumps(resp).encode("utf-8"))}

        def fake_boto3_client(service, *, region_name=None, config=None):
            captured["service"] = service
            captured["region_name"] = region_name
            return FakeBedrockClient()

        fake_boto3 = SimpleNamespace(client=fake_boto3_client)
        fake_botocore_config = SimpleNamespace(
            config=SimpleNamespace(Config=lambda **kw: ("config", kw))
        )
        messages = [
            {"role": "system", "content": "tune kernels"},
            {"role": "user", "content": "suggest configs"},
        ]
        with (
            patch.dict(os.environ, {"AWS_REGION": "us-east-2"}, clear=True),
            patch.dict(
                "sys.modules",
                {
                    "boto3": fake_boto3,
                    "botocore": SimpleNamespace(config=fake_botocore_config.config),
                    "botocore.config": fake_botocore_config.config,
                },
            ),
        ):
            response = call_provider(
                "bedrock",
                model="us.anthropic.claude-sonnet-4-6",
                api_base=None,
                api_key=None,
                messages=messages,
                max_output_tokens=512,
                request_timeout_s=120.0,
            )

        self.assertEqual(response, '{"configs": []}')
        self.assertEqual(captured["service"], "bedrock-runtime")
        self.assertEqual(captured["region_name"], "us-east-2")
        # The model is named via modelId, not in the request body.
        self.assertEqual(captured["modelId"], "us.anthropic.claude-sonnet-4-6")
        self.assertNotIn("model", captured["body"])
        # Bedrock requires the version string and the standard Anthropic fields.
        self.assertEqual(captured["body"]["anthropic_version"], "bedrock-2023-05-31")
        self.assertEqual(captured["body"]["system"], "tune kernels")
        self.assertEqual(captured["body"]["messages"][0]["role"], "user")

    def test_call_provider_bedrock_missing_boto3_raises_clear_error(self):
        """A helpful error is raised when boto3 is not installed."""
        import builtins

        from helion.autotuner.llm.transport import call_provider

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "boto3" or name.startswith("botocore"):
                raise ImportError(f"No module named {name!r}")
            return real_import(name, *args, **kwargs)

        with (
            patch.object(builtins, "__import__", side_effect=fake_import),
            self.assertRaisesRegex(RuntimeError, "boto3 is not installed"),
        ):
            call_provider(
                "bedrock",
                model="us.anthropic.claude-sonnet-4-6",
                api_base=None,
                api_key=None,
                messages=[{"role": "user", "content": "hi"}],
                max_output_tokens=64,
                request_timeout_s=120.0,
            )


class TestLLMSeededLFBOTreeSearch(TestCase):
    """Tests for the two-stage LLM-seeded hybrid autotuner."""

    @skipIfEnvironPatchOnTpu
    def test_profile_kwargs_and_env_overrides(self):
        """Hybrid profile wiring forwards shared LLM settings and hybrid env overrides."""
        from helion.autotuner import LLMSeededLFBOTreeSearch
        from helion.autotuner import LLMSeededSearch

        kwargs = LLMSeededLFBOTreeSearch.get_kwargs_from_profile(
            get_effort_profile("full"), Settings()
        )
        self.assertEqual(kwargs["llm_model"], "gpt-5-2")
        self.assertEqual(kwargs["llm_configs_per_round"], 15)
        self.assertEqual(kwargs["llm_max_rounds"], 1)
        self.assertEqual(kwargs["llm_initial_random_configs"], 10)
        self.assertEqual(kwargs["llm_compile_timeout_s"], 15)
        self.assertFalse(kwargs["best_available_pad_random"])

        with patch.dict(
            os.environ,
            {"HELION_HYBRID_SECOND_STAGE_ALGORITHM": "PatternSearch"},
            clear=False,
        ):
            generic_kwargs = LLMSeededSearch.get_kwargs_from_profile(
                get_effort_profile("full"), Settings()
            )
        self.assertEqual(generic_kwargs["second_stage_algorithm"], "PatternSearch")
        self.assertIn("max_generations", generic_kwargs["second_stage_kwargs"])

        kernel = SimpleNamespace(
            settings=Settings(),
            config_spec=SimpleNamespace(
                backend=SimpleNamespace(supports_precompile=lambda: True)
            ),
        )
        with patch.dict(
            os.environ,
            {
                "HELION_HYBRID_LLM_MAX_ROUNDS": "2",
                "HELION_LLM_PROVIDER": "openai",
                "HELION_LLM_EFFORT_LEVEL": "max",
                "HELION_LLM_FAST_MODE": "1",
            },
            clear=False,
        ):
            kwargs = LLMSeededLFBOTreeSearch.get_kwargs_from_profile(
                get_effort_profile("full"), Settings()
            )
        self.assertEqual(kwargs["llm_max_rounds"], 2)
        self.assertEqual(kwargs["llm_provider"], "openai")
        self.assertEqual(kwargs["llm_effort_level"], "max")
        self.assertTrue(kwargs["llm_fast_mode"])

        search = LLMSeededLFBOTreeSearch(kernel, (), **kwargs)
        self.assertEqual(search.llm_provider, "openai")
        self.assertEqual(search.llm_effort_level, "max")
        self.assertTrue(search.llm_fast_mode)

    @skipIfEnvironPatchOnTpu
    def test_selected_by_env(self):
        """HELION_AUTOTUNER selects the hybrid autotuner and applies profile defaults."""
        from helion.autotuner import LLMSeededLFBOTreeSearch

        args = (
            torch.randn([8, 32], device=DEVICE),
            torch.randn([8, 32], device=DEVICE),
        )

        with patch.dict(os.environ, {"HELION_AUTOTUNER": "LLMSeededLFBOTreeSearch"}):

            @helion.kernel(autotune_effort="full")
            def add(a, b):
                out = torch.empty_like(a)
                for tile in hl.tile(out.size()):
                    out[tile] = a[tile] + b[tile]
                return out

            bound = add.bind(args)
            autotuner = bound.settings.autotuner_fn(bound, args)
            self.assertIsInstance(autotuner.autotuner, LLMSeededLFBOTreeSearch)
            self.assertEqual(autotuner.autotuner.llm_max_rounds, 1)
            self.assertFalse(autotuner.autotuner.best_available_pad_random)

    def test_handoff_runs_llm_then_lfbo(self):
        """The hybrid flow runs LLM seeding first, then injects that seed into LFBO."""
        from helion.autotuner import InitialPopulationStrategy
        from helion.autotuner import LLMSeededLFBOTreeSearch
        from helion.runtime.config import Config

        llm_instances = []
        lfbo_instances = []

        class FakeBenchmarkProvider:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

            def set_compiler_seed_configs(self, configs) -> None:
                pass

            def set_config_roles(self, roles) -> None:
                pass

            def unmeasured_config_values(self) -> list:
                return []

            def set_budget_exceeded_fn(self, fn) -> None:
                pass

        class FakeLLMSearch:
            # (the config a stage's kernel was measured under, when it returns
            # a simpler one)
            _selected_config_measured_as: Config | None = None

            def __init__(self, kernel, args, **kwargs) -> None:
                self.kernel = kernel
                self.args = args
                self.kwargs = kwargs
                self.best_perf_so_far = 0.9
                self._autotune_metrics = AutotuneMetrics(
                    num_configs_tested=7,
                    num_compile_failures=1,
                    num_worker_failures=2,
                    num_isolated_rebenchmark_timeouts=3,
                    num_accuracy_failures=2,
                    num_successful_candidate_measurements=5,
                    num_unique_sources=3,
                    num_source_deduplications=4,
                    num_generations=3,
                )
                llm_instances.append(self)

            def autotune(self, *, skip_cache=False):
                self.skip_cache = skip_cache
                return Config(num_warps=4)

        class FakeLFBOSearch:
            # (the config a stage's kernel was measured under, when it returns
            # a simpler one)
            _selected_config_measured_as: Config | None = None

            def __init__(
                self,
                kernel,
                args,
                *,
                initial_population_strategy=None,
                best_available_pad_random=True,
                **kwargs,
            ) -> None:
                self.kernel = kernel
                self.args = args
                self.kwargs = {
                    **kwargs,
                    "initial_population_strategy": initial_population_strategy,
                    "best_available_pad_random": best_available_pad_random,
                }
                self.best_perf_so_far = 0.5
                self._autotune_metrics = AutotuneMetrics(
                    num_configs_tested=11,
                    num_compile_failures=3,
                    num_worker_failures=4,
                    num_isolated_rebenchmark_timeouts=5,
                    num_accuracy_failures=5,
                    num_successful_candidate_measurements=8,
                    num_unique_sources=5,
                    num_source_deduplications=6,
                    num_generations=6,
                )
                self.seed_configs = None
                # (the stage takes every seed)
                self.untimed_best_available_seeds: list[Config] = []
                lfbo_instances.append(self)

            def set_best_available_seed_configs(self, configs):
                self.seed_configs = list(configs)

            def autotune(self, *, skip_cache=False):
                self.skip_cache = skip_cache
                return Config(num_warps=8)

        kernel = SimpleNamespace(
            settings=Settings(),
            config_spec=SimpleNamespace(
                compiler_seed_timeout_retry_repetitions=None,
                backend=SimpleNamespace(supports_precompile=lambda: True),
            ),
            env=SimpleNamespace(device=DEVICE, process_group_name=None),
        )
        args = (torch.randn([8], device=DEVICE),)
        with (
            patch("helion.autotuner.llm_seeded_lfbo.LLMGuidedSearch", FakeLLMSearch),
            patch(
                "helion.autotuner.llm_seeded_lfbo._resolve_second_stage_algorithm",
                return_value=FakeLFBOSearch,
            ),
            patch(
                "helion.autotuner.llm_seeded_lfbo._supports_best_available_handoff",
                return_value=True,
            ),
        ):
            search = LLMSeededLFBOTreeSearch(
                kernel,
                args,
                llm_max_rounds=2,
                best_available_pad_random=True,
            )
            search._benchmark_provider_cls = FakeBenchmarkProvider
            search._prepare()
            self.assertIsInstance(search.benchmark_provider, FakeBenchmarkProvider)
            # (stage 2 returns a simpler config of the kernel it measured)
            measured = Config(num_warps=8, num_stages=2)
            FakeLFBOSearch._selected_config_measured_as = measured
            best = search._autotune()

        self.assertEqual(best["num_warps"], 8)
        # The hybrid's own "selected" record names the config stage 2 timed.
        self.assertIs(search._selected_config_measured_as, measured)
        # The LLM stage's config only seeds stage 2: it is not simplified.
        self.assertIs(llm_instances[0]._simplifies_selected_config, False)
        self.assertEqual(llm_instances[0].kwargs["max_rounds"], 2)
        self.assertTrue(llm_instances[0].skip_cache)
        self.assertEqual(
            lfbo_instances[0].kwargs["initial_population_strategy"],
            InitialPopulationStrategy.FROM_BEST_AVAILABLE,
        )
        self.assertTrue(lfbo_instances[0].kwargs["best_available_pad_random"])
        self.assertEqual(lfbo_instances[0].seed_configs, [Config(num_warps=4)])
        self.assertFalse(lfbo_instances[0].skip_cache)
        self.assertEqual(search._autotune_metrics.num_configs_tested, 18)
        self.assertEqual(search._autotune_metrics.num_compile_failures, 4)
        self.assertEqual(search._autotune_metrics.num_worker_failures, 6)
        self.assertEqual(search._autotune_metrics.num_isolated_rebenchmark_timeouts, 8)
        self.assertEqual(search._autotune_metrics.num_accuracy_failures, 7)
        self.assertEqual(
            search._autotune_metrics.num_successful_candidate_measurements, 13
        )
        self.assertEqual(search._autotune_metrics.num_unique_sources, 8)
        self.assertEqual(search._autotune_metrics.num_source_deduplications, 10)
        self.assertEqual(search._autotune_metrics.num_generations, 9)
        self.assertEqual(search.hybrid_stage_breakdown["llm_seed_configs_tested"], 7)
        self.assertEqual(
            search.hybrid_stage_breakdown["second_stage_configs_tested"], 11
        )

    @pytest.mark.cpu_only
    def test_hybrid_best_is_the_second_stages_once_it_reads_the_trace(self):
        """The LLM stage reads with CUDA events, and a second stage that
        moved to the CUDA activity trace, or in its own process to batched
        graph replays, reads every config (the seed again) without what an
        event pair adds to a launch.  The hybrid's best is then the second
        stage's, not the lower of two numbers on different scales, and the
        stage summary says which timer the second stage's objective is on.
        With both stages on the events the lower reading is the best, as
        before."""
        for traced, replayed, best in (
            (True, False, 0.0080),
            (False, True, 0.0080),
            (False, False, 0.0076),
        ):
            with self.subTest(traced=traced, replayed=replayed):
                llm_stage = SimpleNamespace(
                    best_perf_so_far=0.0076, _autotune_metrics=AutotuneMetrics()
                )
                second_stage = PopulationBasedSearch.__new__(PopulationBasedSearch)
                second_stage.best_perf_so_far = 0.0080
                second_stage._autotune_metrics = AutotuneMetrics()
                second_stage.traces_candidates = traced
                second_stage.replays_candidates = replayed
                hybrid = LLMSeededSearch.__new__(LLMSeededSearch)
                hybrid._autotune_metrics = AutotuneMetrics()
                hybrid.second_stage_algorithm = "LFBOTreeSearch"
                hybrid._finalize_stage_metrics(
                    llm_stage, helion.Config(num_warps=4), 1.0, second_stage, 2.0
                )
                self.assertEqual(hybrid.best_perf_so_far, best)
                breakdown = hybrid.hybrid_stage_breakdown
                self.assertIs(breakdown["second_stage_traced"], traced)
                self.assertIs(breakdown["second_stage_replayed"], replayed)
                self.assertEqual(breakdown["llm_seed_objective"], 0.0076)
                # A seed retired during stage two cannot contribute a
                # low-water timing to a best-of-K trial's summary.
                hybrid._finalize_stage_metrics(llm_stage, None, 1.0, second_stage, 2.0)
                self.assertEqual(hybrid.best_perf_so_far, 0.0080)
                self.assertIsNone(hybrid.hybrid_stage_breakdown["llm_seed_objective"])
                self.assertEqual(breakdown["second_stage_objective"], 0.0080)

    @onlyBackends(["triton", "cute"])
    def test_autotune_runs_full_hybrid_loop_with_mocked_stages(self):
        """The public hybrid autotune entrypoint runs both stages and returns stage-2 best."""
        from helion.autotuner import InitialPopulationStrategy
        from helion.autotuner import LLMSeededLFBOTreeSearch
        from helion.runtime.config import Config

        llm_instances = []
        lfbo_instances = []
        stage_order: list[str] = []

        class FakeBenchmarkProvider:
            def __init__(
                self,
                *,
                kernel,
                settings,
                config_spec,
                args,
                log,
                autotune_metrics,
            ) -> None:
                self.mutated_arg_indices: list[int] = []
                self.setup_called = False
                self.cleanup_called = False

            def setup(self) -> None:
                self.setup_called = True

            def cleanup(self) -> None:
                self.cleanup_called = True

            def set_budget_exceeded_fn(self, fn) -> None:
                pass

            def set_config_roles(self, roles) -> None:
                pass

            def unmeasured_config_values(self) -> list:
                return []

        class FakeLLMSearch:
            # (the config a stage's kernel was measured under, when it returns
            # a simpler one)
            _selected_config_measured_as: Config | None = None

            def __init__(self, kernel, args, **kwargs) -> None:
                self.kernel = kernel
                self.args = args
                self.kwargs = kwargs
                self.best_perf_so_far = 0.9
                self._autotune_metrics = AutotuneMetrics(
                    num_configs_tested=4,
                    num_compile_failures=1,
                    num_worker_failures=1,
                    num_isolated_rebenchmark_timeouts=1,
                    num_accuracy_failures=0,
                    num_generations=2,
                )
                llm_instances.append(self)

            def autotune(self, *, skip_cache=False):
                self.skip_cache = skip_cache
                stage_order.append("llm")
                return Config(num_warps=4)

        class FakeLFBOSearch:
            # (the config a stage's kernel was measured under, when it returns
            # a simpler one)
            _selected_config_measured_as: Config | None = None

            def __init__(
                self,
                kernel,
                args,
                *,
                initial_population_strategy=None,
                best_available_pad_random=True,
                **kwargs,
            ) -> None:
                self.kernel = kernel
                self.args = args
                self.kwargs = {
                    **kwargs,
                    "initial_population_strategy": initial_population_strategy,
                    "best_available_pad_random": best_available_pad_random,
                }
                self.best_perf_so_far = 0.5
                self._autotune_metrics = AutotuneMetrics(
                    num_configs_tested=6,
                    num_compile_failures=2,
                    num_worker_failures=2,
                    num_isolated_rebenchmark_timeouts=2,
                    num_accuracy_failures=1,
                    num_generations=5,
                )
                self.seed_configs = None
                # (the stage takes every seed)
                self.untimed_best_available_seeds: list[Config] = []
                lfbo_instances.append(self)

            def set_best_available_seed_configs(self, configs):
                self.seed_configs = list(configs)

            def autotune(self, *, skip_cache=False):
                self.skip_cache = skip_cache
                stage_order.append("lfbo")
                return Config(num_warps=8)

        args = (
            torch.randn([128, 128], device=DEVICE, dtype=torch.float16),
            torch.randn([128, 128], device=DEVICE, dtype=torch.float16),
        )
        bound = _get_examples_matmul().bind(args)
        with (
            patch("helion.autotuner.llm_seeded_lfbo.LLMGuidedSearch", FakeLLMSearch),
            patch(
                "helion.autotuner.llm_seeded_lfbo._resolve_second_stage_algorithm",
                return_value=FakeLFBOSearch,
            ),
            patch(
                "helion.autotuner.llm_seeded_lfbo._supports_best_available_handoff",
                return_value=True,
            ),
        ):
            search = LLMSeededLFBOTreeSearch(bound, args, llm_max_rounds=2)
            search._benchmark_provider_cls = FakeBenchmarkProvider
            best = search.autotune(skip_cache=True)

        self.assertEqual(stage_order, ["llm", "lfbo"])
        self.assertEqual(dict(best), {"num_warps": 8})
        self.assertTrue(search.benchmark_provider.setup_called)
        self.assertTrue(search.benchmark_provider.cleanup_called)
        self.assertEqual(llm_instances[0].kwargs["max_rounds"], 2)
        self.assertTrue(llm_instances[0].skip_cache)
        self.assertEqual(
            lfbo_instances[0].kwargs["initial_population_strategy"],
            InitialPopulationStrategy.FROM_BEST_AVAILABLE,
        )
        self.assertEqual(lfbo_instances[0].seed_configs, [Config(num_warps=4)])
        self.assertTrue(lfbo_instances[0].skip_cache)
        self.assertTrue(search.hybrid_stage_breakdown["used_llm_seed"])
        self.assertEqual(search.hybrid_stage_breakdown["llm_seed_configs_tested"], 4)
        self.assertEqual(
            search.hybrid_stage_breakdown["second_stage_configs_tested"], 6
        )
        self.assertEqual(search._autotune_metrics.num_configs_tested, 10)
        self.assertEqual(search._autotune_metrics.num_compile_failures, 3)
        self.assertEqual(search._autotune_metrics.num_worker_failures, 3)
        self.assertEqual(search._autotune_metrics.num_isolated_rebenchmark_timeouts, 3)
        self.assertEqual(search._autotune_metrics.num_accuracy_failures, 1)
        self.assertEqual(search._autotune_metrics.num_generations, 7)

    # Under Triton and CuTe alone, like the other test of the class that
    # runs a whole search over stand-ins: with this test in the class, the
    # TPU job (pallas-tpu) crashed in a native thread in 3 of 10 runs, while
    # the class's next test that changes os.environ ran. No run without it
    # did, and pallas-interpret does not reproduce it. The selection is the
    # same code under every backend.
    @onlyBackends(["triton", "cute"])
    @pytest.mark.cpu_only
    def test_a_seed_stage_two_does_not_time_is_timed_against_its_best(self):
        """A stage 2 that cannot transfer the LLM stage's config as it is
        starts without it, or from another config, and never times it. The
        hybrid then times the two stages' configs itself, in one batch on
        its own benchmark provider, returns the faster with its reading
        there and says that the seed was not used. A seed stage 2 timed is
        stage 2's to judge, as before. The ranks of a process group select
        alike, and a config that comes back on its stage's reading keeps
        that stage's measurement of it over several shapes."""
        from helion.autotuner import LLMSeededLFBOTreeSearch
        from helion.autotuner.benchmark_provider import BenchmarkResult
        from helion.autotuner.benchmark_provider import MultiShapeBenchmarkProvider
        from helion.runtime.config import Config

        llm_config = Config(num_warps=4)
        stage_config = Config(num_warps=8)

        # (stand-in stages and a stand-in provider: the test needs no device)
        args = (torch.empty(8),)
        kernel = SimpleNamespace(
            settings=Settings(),
            config_spec=SimpleNamespace(
                compiler_seed_timeout_retry_repetitions=None,
                backend=SimpleNamespace(
                    supports_precompile=lambda: True,
                    autotune_config_is_viable=lambda spec, config: True,
                ),
                normalize=lambda config: None,
            ),
            env=SimpleNamespace(device=args[0].device, process_group_name=None),
        )
        # What the last run's stages and batch left as measurements over
        # several shapes.
        measurements: dict[object, tuple] = {}

        def run(
            llm_perf: float,
            stage_perf: float,
            *,
            timed: bool,
            traced: bool = False,
            found: bool = True,
            batch: tuple[tuple, tuple] | None = None,
            peer: tuple[bool, bool] | None = None,
            shapes: bool = False,
        ) -> tuple[Config, float, object]:
            """The hybrid's config, reading and ``used_llm_seed`` for stages
            that read ``llm_perf`` and ``stage_perf``, a stage 2 that
            ``timed`` the seed and ``found`` a config, and a ``batch`` of
            the hybrid's own provider: the reading and status of the LLM
            stage's config and of stage 2's, and behind them the statuses
            of its shapes where the test gives them (no batch expected
            without one). ``peer``: another rank of the process group, by
            whether its batch rejected the LLM stage's config and stage 2's.
            ``shapes``: a multi-shape search, whose stages and provider
            write what they measure into the measurements they share."""
            batches = []
            scripted = [] if batch is None else [list(batch)]
            search_args = (
                _MultiShapeAutotuneArgs(
                    cases=((kernel, args),),  # type: ignore[arg-type]
                    aggregation="max",
                    relative_to=None,
                    cache_tag=None,
                    workload_key=("stand-in",),
                )
                if shapes
                else args
            )

            def measured(
                config: Config, perf: float, status: str, *by_shape: str
            ) -> None:
                """As a multi-shape provider records a config it has run."""
                if shapes:
                    statuses = by_shape or (status,)
                    search_args.measurements[_config_key(config)] = (  # type: ignore[union-attr]
                        (perf,) * len(statuses),
                        perf,
                        statuses,
                    )

            class FakeBenchmarkProvider(MultiShapeBenchmarkProvider):
                def __init__(self, **kwargs) -> None:
                    self.kwargs = kwargs
                    self.args = kwargs["args"]
                    self.config_spec = kwargs["config_spec"]

                def set_compiler_seed_configs(self, configs) -> None:
                    pass

                def set_config_roles(self, roles) -> None:
                    pass

                def unmeasured_config_values(self) -> list:
                    return []

                def set_budget_exceeded_fn(self, fn) -> None:
                    pass

                def benchmark(self, configs, *, desc, raise_if_no_viable_config):
                    assert len(batches) < len(scripted), "one batch too many"
                    assert not raise_if_no_viable_config
                    results = scripted[len(batches)]
                    batches.append(list(configs))
                    for config, (perf, status, *by_shape) in zip(
                        configs, results, strict=True
                    ):
                        # (a config the budget skips is returned ahead of
                        # any measurement)
                        if status != "skipped":
                            measured(config, perf, status, *by_shape)
                    return [
                        BenchmarkResult(
                            config=config,
                            fn=lambda *args: None,
                            perf=perf,
                            status=status,  # type: ignore[arg-type]
                            compile_time=None,
                            per_shape_statuses=tuple(by_shape),
                        )
                        for config, (perf, status, *by_shape) in zip(
                            configs, results, strict=True
                        )
                    ]

            class FakeLLMSearch:
                _selected_config_measured_as: Config | None = None

                def __init__(self, kernel, args, **kwargs) -> None:
                    self.best_perf_so_far = llm_perf
                    self._autotune_metrics = AutotuneMetrics(num_configs_tested=2)

                def autotune(self, *, skip_cache=False):
                    measured(llm_config, llm_perf, "ok")
                    return llm_config

            class FakeStage(PopulationBasedSearch):
                _selected_config_measured_as: Config | None = None

                def __init__(self, kernel, args, **kwargs) -> None:
                    self.best_perf_so_far = stage_perf
                    self._autotune_metrics = AutotuneMetrics(num_configs_tested=3)
                    self.traces_candidates = traced
                    self.untimed_best_available_seeds = []

                def autotune(self, *, skip_cache=False):
                    # (as the stage's initial population leaves it)
                    if not timed:
                        self.untimed_best_available_seeds = list(
                            self._best_available_seed_configs
                        )
                    if not found:
                        raise helion.exc.NoConfigFound
                    measured(stage_config, stage_perf, "ok")
                    return stage_config

            def gather(view, process_group_name=None):
                assert process_group_name is kernel.env.process_group_name
                return [view] if peer is None else [view, peer]

            with (
                patch(
                    "helion.autotuner.llm_seeded_lfbo.LLMGuidedSearch", FakeLLMSearch
                ),
                patch(
                    "helion.autotuner.llm_seeded_lfbo._resolve_second_stage_algorithm",
                    return_value=FakeStage,
                ),
                patch(
                    "helion.autotuner.llm_seeded_lfbo._supports_best_available_handoff",
                    return_value=True,
                ),
                patch(
                    "helion.autotuner.llm_seeded_lfbo.all_gather_object",
                    side_effect=gather,
                ),
                # (the provider a search makes for several shapes)
                patch(
                    "helion.autotuner.base_search.MultiShapeBenchmarkProvider",
                    FakeBenchmarkProvider,
                ),
            ):
                search = LLMSeededLFBOTreeSearch(
                    kernel,
                    search_args,  # type: ignore[arg-type]
                    llm_max_rounds=1,
                )
                search._benchmark_provider_cls = FakeBenchmarkProvider
                search._prepare()
                best = search._autotune()
            # One batch of the two configs, the LLM stage's first, where
            # the test scripts one.
            assert batches == [[llm_config, stage_config]][: len(scripted)]
            assert search.hybrid_stage_breakdown is not None
            measurements.clear()
            if shapes:
                # What the search's caller asks of the config a multi-shape
                # search returns, ahead of everything else it does with it
                # (``BaseSearch._autotune_and_log``).
                assert isinstance(search.benchmark_provider, FakeBenchmarkProvider)
                assert search.benchmark_provider.has_valid_measurement(best)
                measurements.update(search_args.measurements)  # type: ignore[union-attr]
            return (
                best,
                search.best_perf_so_far,
                search.hybrid_stage_breakdown["used_llm_seed"],
            )

        inf = math.inf
        ok = "ok"
        # Not timed: the faster config of the hybrid's own batch, with its
        # reading there. The stages' readings do not decide: stage 2 read
        # 0.5 from the trace, without the launch latency that both configs
        # carry in the batch, and its config is the slower one.
        self.assertEqual(
            run(0.7, 0.5, timed=False, traced=True, batch=((0.7, ok), (0.9, ok))),
            (llm_config, 0.7, False),
        )
        self.assertEqual(
            run(0.3, 0.5, timed=False, batch=((0.9, ok), (0.6, ok))),
            (stage_config, 0.6, False),
        )
        # A config the batch does not read loses to one it reads ...
        self.assertEqual(
            run(0.9, 0.5, timed=False, batch=((0.7, ok), (inf, "timeout"))),
            (llm_config, 0.7, False),
        )
        self.assertEqual(
            run(0.3, 0.5, timed=False, batch=((inf, "error"), (0.6, ok))),
            (stage_config, 0.6, False),
        )
        # ... and where it reads neither, stage 2's config stays with stage
        # 2's reading, whether the batch never tried them or neither
        # finished ...
        for status in ("skipped", "timeout"):
            self.assertEqual(
                run(0.3, 0.5, timed=False, batch=((inf, status), (inf, status))),
                (stage_config, 0.5, False),
            )
        # ... and so where it rejected the LLM stage's config alone ...
        self.assertEqual(
            run(0.3, 0.5, timed=False, batch=((inf, "error"), (inf, "timeout"))),
            (stage_config, 0.5, False),
        )
        # ... unless the batch rejected stage 2's config: for what it
        # computes or generates, or with the "error" that a failed accuracy
        # check is where the provider does not deduplicate sources
        # (test_accuracy_status_remains_error_when_source_dedup_is_disabled)
        # or joins shapes. Not the LLM stage's as well: that one comes back,
        # with the LLM stage's reading.
        rejections = ("accuracy_error", "source_rejected", "error")
        for rejection in rejections:
            self.assertEqual(
                run(
                    0.9,
                    0.5,
                    timed=False,
                    batch=((inf, "timeout"), (inf, rejection)),
                ),
                (llm_config, 0.9, False),
            )
        # Both: the search has found no config, and times nothing more.
        for both in (
            ((inf, "source_rejected"), (inf, "accuracy_error")),
            ((inf, "error"), (inf, "error")),
            ((inf, "accuracy_error"), (inf, "error")),
        ):
            with self.assertRaises(helion.exc.NoConfigFound):
                run(0.3, 0.5, timed=False, batch=both)
        # Two ranks of a process group select alike. A config whose code
        # one rank could not generate is an "error" on that rank and a
        # "peer_compilation_fail" on the other: rejected on both ...
        failed = "peer_compilation_fail"
        for both, peer in (
            (((inf, "error"), (inf, "error")), (False, False)),
            (((inf, failed), (inf, failed)), (True, True)),
        ):
            with self.assertRaises(helion.exc.NoConfigFound):
                run(0.3, 0.5, timed=False, batch=both, peer=peer)
        # ... stage 2's alone ...
        for neither, peer in (
            (((inf, failed), (inf, "error")), (False, False)),
            (((inf, failed), (inf, failed)), (False, True)),
        ):
            self.assertEqual(
                run(0.9, 0.5, timed=False, batch=neither, peer=peer),
                (llm_config, 0.9, False),
            )
        # ... and a compile that timed out on one rank is a rejection on
        # neither.
        for neither in (
            ((inf, "timeout"), (inf, "timeout")),
            ((inf, failed), (inf, failed)),
        ):
            self.assertEqual(
                run(0.3, 0.5, timed=False, batch=neither, peer=(False, False)),
                (stage_config, 0.5, False),
            )
        # Several shapes: the batch writes what it reads, and what it does
        # not, over the stages' measurements. A config that comes back on
        # its stage's reading has that stage's measurement again, which the
        # search's caller asks for ...
        timeouts = ((inf, "timeout"), (inf, "timeout"))
        self.assertEqual(
            run(0.3, 0.5, timed=False, batch=timeouts, shapes=True),
            (stage_config, 0.5, False),
        )
        self.assertEqual(measurements[_config_key(stage_config)], ((0.5,), 0.5, (ok,)))
        self.assertEqual(
            run(
                0.9,
                0.5,
                timed=False,
                batch=((inf, "timeout"), (inf, "error")),
                shapes=True,
            ),
            (llm_config, 0.9, False),
        )
        self.assertEqual(measurements[_config_key(llm_config)], ((0.9,), 0.9, (ok,)))
        # ... the other config's stays the batch's, and a config that comes
        # back on the batch's reading has the batch's.
        self.assertEqual(
            measurements[_config_key(stage_config)], ((inf,), inf, ("error",))
        )
        self.assertEqual(
            run(
                0.7,
                0.5,
                timed=False,
                traced=True,
                batch=((0.7, ok), (0.9, ok)),
                shapes=True,
            ),
            (llm_config, 0.7, False),
        )
        self.assertEqual(measurements[_config_key(llm_config)], ((0.7,), 0.7, (ok,)))
        # Over two shapes the provider says "timeout" for a config that
        # timed out on one, whatever the other found. A config that a shape
        # rejected is rejected: stage 2's alone, and the LLM stage's comes
        # back with its stage's measurement ...
        timed_out = (inf, "timeout", "timeout", "timeout")
        self.assertEqual(
            run(
                0.9,
                0.5,
                timed=False,
                batch=(timed_out, (inf, "timeout", "accuracy_error", "timeout")),
                shapes=True,
            ),
            (llm_config, 0.9, False),
        )
        self.assertEqual(measurements[_config_key(llm_config)], ((0.9,), 0.9, (ok,)))
        # ... or both, and the search has found no config.
        with self.assertRaises(helion.exc.NoConfigFound):
            run(
                0.3,
                0.5,
                timed=False,
                batch=(
                    (inf, "timeout", "timeout", "error"),
                    (inf, "timeout", "accuracy_error", "timeout"),
                ),
                shapes=True,
            )
        # Not timed, and stage 2 found no config, whatever reading it was
        # left with: the LLM stage's, with that stage's reading.
        self.assertEqual(
            run(0.9, inf, timed=False, found=False), (llm_config, 0.9, False)
        )
        self.assertEqual(
            run(0.9, 0.5, timed=False, found=False), (llm_config, 0.9, False)
        )
        # Timed: stage 2 selects, on its own readings, and the hybrid times
        # nothing.
        self.assertEqual(run(0.3, 0.5, timed=True), (stage_config, 0.3, True))
        self.assertEqual(
            run(0.3, 0.5, timed=True, traced=True), (stage_config, 0.5, True)
        )
        # ... and a stage 2 that timed the seed and found no config ends the
        # search, as before.
        with self.assertRaises(helion.exc.NoConfigFound):
            run(0.9, inf, timed=True, found=False)

    def test_zero_llm_rounds_falls_back_to_lfbo_strategy(self):
        """Disabling LLM rounds skips stage 1 and leaves the second-stage strategy unchanged."""
        from helion.autotuner import InitialPopulationStrategy
        from helion.autotuner import LLMSeededLFBOTreeSearch
        from helion.runtime.config import Config

        lfbo_instances = []

        class FakeBenchmarkProvider:
            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

            def set_compiler_seed_configs(self, configs) -> None:
                pass

            def set_config_roles(self, roles) -> None:
                pass

            def unmeasured_config_values(self) -> list:
                return []

            def set_budget_exceeded_fn(self, fn) -> None:
                pass

        class FailIfLLMConstructed:
            def __init__(self, *args, **kwargs) -> None:
                raise AssertionError("LLM seed stage should be skipped")

        class FakeLFBOSearch:
            # (the config a stage's kernel was measured under, when it returns
            # a simpler one)
            _selected_config_measured_as: Config | None = None

            def __init__(self, kernel, args, **kwargs) -> None:
                self.kwargs = kwargs
                self.best_perf_so_far = 0.4
                self._autotune_metrics = AutotuneMetrics(num_configs_tested=3)
                lfbo_instances.append(self)

            def autotune(self, *, skip_cache=False):
                self.skip_cache = skip_cache
                return Config(num_warps=16)

        kernel = SimpleNamespace(
            settings=Settings(),
            config_spec=SimpleNamespace(
                compiler_seed_timeout_retry_repetitions=None,
                backend=SimpleNamespace(supports_precompile=lambda: True),
            ),
            env=SimpleNamespace(device=DEVICE, process_group_name=None),
        )
        args = (torch.randn([8], device=DEVICE),)
        with (
            patch(
                "helion.autotuner.llm_seeded_lfbo.LLMGuidedSearch",
                FailIfLLMConstructed,
            ),
            patch(
                "helion.autotuner.llm_seeded_lfbo._resolve_second_stage_algorithm",
                return_value=FakeLFBOSearch,
            ),
        ):
            search = LLMSeededLFBOTreeSearch(
                kernel,
                args,
                llm_max_rounds=0,
                second_stage_kwargs={
                    "initial_population_strategy": InitialPopulationStrategy.FROM_RANDOM
                },
            )
            search._benchmark_provider_cls = FakeBenchmarkProvider
            search._prepare()
            best = search._autotune()

        self.assertEqual(best["num_warps"], 16)
        self.assertEqual(
            lfbo_instances[0].kwargs["initial_population_strategy"],
            InitialPopulationStrategy.FROM_RANDOM,
        )
        self.assertFalse(lfbo_instances[0].skip_cache)
        self.assertFalse(search.hybrid_stage_breakdown["used_llm_seed"])


@onlyBackends(["triton", "cute"])
@skipIfRefEager("Autotuning requires compilation, not supported in ref eager mode")
@pytest.mark.cpu_only
class TestLLMSearchUnderConfigOverrides(TestCase):
    """``autotune_config_overrides`` reach the configs an LLM-guided search
    builds outside its flat fields, the reference config that seeds round 0
    and the configs of the LLM's replies, as they reach every config a search
    decodes. A config they are not legal on is dropped, and a search they
    leave no config to benchmark raises ``NoConfigFound``. Seeds that all
    fail to compile under them leave round 0 the LLM's proposals."""

    # What a search raises when its overrides leave round 0 no config.
    _NO_CONFIG = (
        "No working config found from autotuning: autotune_config_overrides "
        "left the LLM-guided search no config to benchmark. Not legal under "
        "them: "
    )

    @staticmethod
    def _replies(key: str, value: int, other: int) -> list[list[dict[str, object]]]:
        """Two rounds of replies that name the overridden option ``key`` at
        the override's ``value`` or at ``other``."""
        return [
            [
                # (the reference config but for the overridden option)
                {key: other},
                {key: other, "block_sizes": [16, 16]},
                {key: value, "block_sizes": [8, 8]},
            ],
            [{key: other, "block_sizes": [64, 16]}],
        ]

    @staticmethod
    def _perf_of(config: helion.Config) -> float:
        """A config's reading, by its block sizes: the fastest of
        ``_replies`` is one that names another value than the override's."""
        readings = {(16, 16): 1.0, (8, 8): 5.0, (64, 16): 3.0}
        return readings.get(tuple(config.block_sizes), 10.0)

    @staticmethod
    def _bind_add(
        overrides: dict[str, object],
    ) -> tuple[BoundKernel, tuple[torch.Tensor, torch.Tensor]]:
        """An add kernel whose settings hold ``overrides`` (and a fixed seed
        for the random configs of its searches), bound on the CPU, and the
        arguments it is bound for."""

        @helion.kernel(autotune_config_overrides=overrides, autotune_random_seed=0)
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(out.size()):
                out[tile] = a[tile] + b[tile]
            return out

        args = (torch.empty(64, 64), torch.empty(64, 64))
        return cpu_bind(add, args), args

    @staticmethod
    def _seeds_fail_with(error: Exception):
        """The provider's side of a seed batch that fails to compile with
        nothing measured before it, in a search that allowed for the failure
        (``scripted_llm_search(..., failing=("Round 0 seed",))`` stands in
        for the batch): the provider keeps the batch's compile ``error`` for
        the search to take."""
        return patch.object(
            LocalBenchmarkProvider,
            "take_no_viable_config_error",
            autospec=True,
            return_value=error,
        )

    def test_overrides_reach_every_config_of_an_llm_stage_and_its_seed(self):
        """Under an override, the LLM stage of an LLM-seeded search benchmarks
        its default seed and the proposals of every round with the override's
        value, whatever a reply names (replies that differ in the overridden
        option alone are one config), and what it hands the second stage has
        that value too: the config it returns, which seeds the stage, and
        the results the stage's surrogate is trained on."""
        key, value, other = AutotunerTestCase._scalar_override()
        bound, args = self._bind_add({key: value})
        hybrid = LLMSeededSearch(
            bound,
            args,
            llm_configs_per_round=3,
            llm_max_rounds=2,
            llm_initial_random_configs=0,
        )
        with scripted_llm_search(
            self._replies(key, value, other), self._perf_of
        ) as run:
            llm_search, seed, _wall_time = hybrid._run_llm_seed_stage()

        self.assertEqual(
            [
                (desc, [(config.block_sizes, config.config[key]) for config in configs])
                for desc, configs in run.batches
            ],
            [
                ("Round 0 seed", [([32, 32], value)]),
                ("Round 0 LLM", [([16, 16], value), ([8, 8], value)]),
                ("Round 1", [([64, 16], value)]),
            ],
        )
        assert llm_search is not None and seed is not None
        # The reply behind the fastest config named another value.
        self.assertEqual((seed.block_sizes, seed.config[key]), ([16, 16], value))
        self.assertEqual(
            [result.config.config[key] for result in llm_search._all_benchmark_results],
            [value] * 4,
        )

    def test_overrides_change_a_proposal_in_the_overridden_option_alone(self):
        """A proposal that names the override's value is the config its reply
        parses to, and one that names another value differs from that config
        in the overridden option alone. Without overrides nothing is
        layered: the proposals are the parsed configs and the default seed
        is the reference config."""
        key, value, other = AutotunerTestCase._scalar_override()
        reply = json.dumps(
            {
                "configs": [
                    {key: value, "block_sizes": [8, 8]},
                    {key: other, "block_sizes": [16, 16]},
                ]
            }
        )
        for overrides in ({}, {key: value}):
            with self.subTest(overrides=overrides):
                bound, args = self._bind_add(overrides)
                search = LLMGuidedSearch(bound, args, initial_random_configs=0)
                reference = search.config_spec.autotune_reference_config()
                search._default_config_dict = dict(reference)
                agrees, contradicts = llm_reply_configs(search.config_spec, reply)
                proposals = search._parse_configs(reply)
                (seed,) = search._build_seed_configs()
                if not overrides:
                    self.assertEqual(proposals, [agrees, contradicts])
                    self.assertEqual(seed, reference)
                    self.assertIs(search.config_gen.layer_overrides(agrees), agrees)
                    continue
                self.assertEqual(
                    [dict(proposal) for proposal in proposals],
                    [dict(agrees), {**dict(contradicts), key: value}],
                )
                self.assertEqual(dict(seed), {**dict(reference), key: value})
                # The proposals are copies: the parsed configs keep what the
                # reply names.
                self.assertEqual(contradicts.config[key], other)

    def test_overrides_legal_on_no_config_end_the_search_in_no_config_found(self):
        """Overrides that no config is legal under leave round 0 nothing to
        benchmark: the default seed and every proposal are dropped, and no
        random seed decodes. The search raises ``NoConfigFound``, which names
        the overrides and why the configs were dropped, and its log counts
        the seeds it has: none."""
        replies = self._replies(*AutotunerTestCase._scalar_override())
        for random_configs in (0, 3):
            with self.subTest(random_configs=random_configs):
                bound, args = self._bind_add({"no_such_option": 1})
                search = LLMGuidedSearch(
                    bound,
                    args,
                    configs_per_round=3,
                    max_rounds=2,
                    initial_random_configs=random_configs,
                )
                log_lines = LogLines()
                search.log.add_handler(log_lines)
                with (
                    scripted_llm_search(replies, self._perf_of) as run,
                    self.assertRaises(helion.exc.NoConfigFound) as raised,
                ):
                    search.autotune(skip_cache=True)
                # The seed and the three proposals were dropped for one
                # reason, which the message gives once.
                self.assertTrue(
                    str(raised.exception).startswith(
                        self._NO_CONFIG + "Invalid config keys ['no_such_option']"
                    ),
                    str(raised.exception),
                )
                self.assertEqual(str(raised.exception).count("no_such_option"), 1)
                self.assertEqual(run.batches, [])
                self.assertEqual((run.async_requests, run.sync_requests), (1, 0))
                self.assertIn(
                    "Round 0: starting initial LLM call while benchmarking "
                    "0 seed configs (0 default + 0 random)",
                    log_lines.messages,
                )

    def test_an_llm_seeded_search_handles_that_no_config_found_as_any_other(self):
        """The LLM stage of an LLM-seeded search ends in that
        ``NoConfigFound`` too, and the search does with it what it does
        whenever its LLM stage finds no config: a search of one shape raises
        it, ahead of its second stage, and a multi-shape search has no seed
        for its second stage, which then runs unseeded
        (``test_multi_shape_autotune.py``)."""
        replies = self._replies(*AutotunerTestCase._scalar_override())
        for multi_shape in (False, True):
            with self.subTest(multi_shape=multi_shape):
                bound, args = self._bind_add({"no_such_option": 1})
                shapes = _MultiShapeAutotuneArgs(
                    cases=((bound, args),),
                    aggregation="max",
                    relative_to=None,
                    cache_tag=None,
                    workload_key=("add",),
                )
                hybrid = LLMSeededSearch(
                    bound,
                    shapes if multi_shape else args,
                    llm_configs_per_round=3,
                    llm_max_rounds=2,
                )
                with scripted_llm_search(replies, self._perf_of) as run:
                    if multi_shape:
                        _llm_search, seed, _wall_time = hybrid._run_llm_seed_stage()
                        self.assertIsNone(seed)
                    else:
                        with self.assertRaises(helion.exc.NoConfigFound) as raised:
                            hybrid._run_llm_seed_stage()
                        self.assertTrue(
                            str(raised.exception).startswith(self._NO_CONFIG),
                            str(raised.exception),
                        )
                self.assertEqual(run.batches, [])

    def test_a_search_goes_on_without_a_default_seed_its_overrides_drop(self):
        """Overrides that are not legal on the reference config drop the
        default seed and leave the search its other configs: it benchmarks
        the random seeds and the proposals the overrides are legal on,
        returns the best of them, and its log counts no default seed."""
        key, value, other = AutotunerTestCase._scalar_override()
        layer_overrides = ConfigGeneration.layer_overrides

        def narrow(
            generation: ConfigGeneration, config: helion.Config
        ) -> helion.Config:
            """The override as one that is not legal on the reference
            config's block sizes."""
            if config.block_sizes == [32, 32]:
                raise helion.exc.InvalidConfig(f"{key}={value} needs smaller blocks")
            return layer_overrides(generation, config)

        for random_configs in (0, 3):
            with self.subTest(random_configs=random_configs):
                bound, args = self._bind_add({key: value})
                search = LLMGuidedSearch(
                    bound,
                    args,
                    configs_per_round=3,
                    max_rounds=2,
                    initial_random_configs=random_configs,
                )
                log_lines = LogLines()
                search.log.add_handler(log_lines)
                with (
                    patch.object(
                        ConfigGeneration,
                        "layer_overrides",
                        autospec=True,
                        side_effect=narrow,
                    ),
                    scripted_llm_search(
                        self._replies(key, value, other), self._perf_of
                    ) as run,
                ):
                    best = search.autotune(skip_cache=True)
                # The random seeds are decoded under the override, which
                # ``narrow`` does not see.
                seeds = dict(run.batches).get("Round 0 seed", [])
                self.assertEqual(bool(seeds), bool(random_configs))
                self.assertIn(
                    "Round 0: starting initial LLM call while benchmarking "
                    f"{len(seeds)} seed configs (0 default + {len(seeds)} random)",
                    log_lines.messages,
                )
                # The reply that names the reference config's block sizes is
                # dropped as the default seed is.
                self.assertEqual(
                    [
                        (desc, [config.block_sizes for config in configs])
                        for desc, configs in run.batches
                        if desc != "Round 0 seed"
                    ][:2],
                    [("Round 0 LLM", [[16, 16], [8, 8]]), ("Round 1", [[64, 16]])],
                )
                for _desc, configs in run.batches:
                    self.assertEqual(
                        [config.config[key] for config in configs],
                        [value] * len(configs),
                    )
                self.assertEqual(
                    (best.block_sizes, best.config[key]), ([16, 16], value)
                )

    def test_seeds_that_fail_to_compile_under_overrides_leave_the_proposals(self):
        """Under overrides every seed has the overridden values, the default
        too, so seeds that all fail to compile do not end round 0 in their
        compile error: the search allows for the failure, logs it, benchmarks
        the reply's proposals and returns the best of them. Without overrides
        a search allows for no failure of its seed batch, as before."""
        key, value, other = AutotunerTestCase._scalar_override()
        replies = self._replies(key, value, other)
        compile_error = RuntimeError(f"{key}={value} does not compile")
        for random_configs in (0, 3):
            with self.subTest(random_configs=random_configs):
                bound, args = self._bind_add({key: value})
                search = LLMGuidedSearch(
                    bound,
                    args,
                    configs_per_round=3,
                    max_rounds=2,
                    initial_random_configs=random_configs,
                )
                log_lines = LogLines()
                search.log.add_handler(log_lines)
                with (
                    self._seeds_fail_with(compile_error),
                    scripted_llm_search(
                        replies, self._perf_of, failing=("Round 0 seed",)
                    ) as run,
                ):
                    best = search.autotune(skip_cache=True)
                # The default leads the seeds, and every one of them failed.
                self.assertEqual(run.failed[0].block_sizes, [32, 32])
                self.assertEqual(len(run.failed) > 1, bool(random_configs))
                self.assertIn("Round 0 seed", run.may_fail)
                self.assertIn(
                    f"Round 0: none of the {len(run.failed)} seed configs "
                    "compiled under autotune_config_overrides; going on with "
                    "the configs the LLM proposes",
                    log_lines.messages,
                )
                self.assertEqual(
                    [
                        (desc, [config.block_sizes for config in configs])
                        for desc, configs in run.batches
                    ][:2],
                    [("Round 0 LLM", [[16, 16], [8, 8]]), ("Round 1", [[64, 16]])],
                )
                self.assertEqual(
                    (best.block_sizes, best.config[key]), ([16, 16], value)
                )
        bound, args = self._bind_add({})
        search = LLMGuidedSearch(
            bound, args, configs_per_round=3, max_rounds=2, initial_random_configs=0
        )
        with scripted_llm_search(replies, self._perf_of) as run:
            search.autotune(skip_cache=True)
        self.assertEqual(run.batches[0][0], "Round 0 seed")
        self.assertNotIn("Round 0 seed", run.may_fail)

    def test_a_reply_with_nothing_new_ends_that_round_0_in_the_compile_error(self):
        """Where no seed compiled under the overrides and the reply proposes
        nothing new, round 0 has nothing left to benchmark: the search raises
        the compile error it kept, the one a search without overrides raises
        from its seed batch."""
        key, value, other = AutotunerTestCase._scalar_override()
        compile_error = RuntimeError(f"{key}={value} does not compile")
        bound, args = self._bind_add({key: value})
        search = LLMGuidedSearch(
            bound, args, configs_per_round=3, max_rounds=2, initial_random_configs=0
        )
        with (
            self._seeds_fail_with(compile_error),
            # (under the override the reply's one config is the default seed)
            scripted_llm_search(
                [[{key: other}]], self._perf_of, failing=("Round 0 seed",)
            ) as run,
            self.assertRaises(RuntimeError) as raised,
        ):
            search.autotune(skip_cache=True)
        self.assertIs(raised.exception, compile_error)
        self.assertEqual(len(run.failed), 1)
        self.assertEqual(run.batches, [])
        self.assertEqual((run.async_requests, run.sync_requests), (1, 0))

    def test_an_error_of_the_seed_generation_is_not_caught(self):
        """Random seeds the generation cannot build under the overrides end
        the search in the generation's own error, ahead of round 0's request
        and of the ``NoConfigFound`` above: a generation that designs its
        initial population raises where no config of the design is legal
        under them."""
        design_error = helion.exc.AutotuneError("incomplete coverage design")
        bound, args = self._bind_add({"no_such_option": 1})
        search = LLMGuidedSearch(bound, args, initial_random_configs=3)
        with (
            patch.object(
                ConfigGeneration,
                "random_population_flat",
                autospec=True,
                side_effect=design_error,
            ),
            scripted_llm_search([], self._perf_of) as run,
            self.assertRaises(helion.exc.AutotuneError) as raised,
        ):
            search.autotune(skip_cache=True)
        self.assertIs(raised.exception, design_error)
        self.assertEqual((run.requests, run.batches), ([], []))
