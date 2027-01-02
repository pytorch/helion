from __future__ import annotations

import contextlib
import functools
import math
import os
from pathlib import Path
import struct
import tempfile
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
import unittest
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.triton.backend import TritonBackend
from helion._process_state import temporary_cache_directory
from helion._process_state import variable_here
from helion._testing import DEVICE
from helion._testing import _get_backend
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import onlyOn
from helion._testing import skipIfRefEager
from helion._testing.held_overrides import hold_block_sizes
from helion.autotuner import PatternSearch
from helion.autotuner import benchmark_provider as benchmark_provider_module
from helion.autotuner import benchmarking
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.base_search import PopulationMember
from helion.autotuner.benchmark_provider import _INSTALLING_SHARED_WINNER
from helion.autotuner.benchmark_provider import _SEARCHED_CASES
from helion.autotuner.benchmark_provider import _SEARCHING_CANDIDATES
from helion.autotuner.benchmark_provider import BenchmarkResult
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import MultiShapeAggregation
from helion.autotuner.benchmark_provider import MultiShapeBenchmarkProvider
from helion.autotuner.benchmark_provider import MultiShapeReference
from helion.autotuner.benchmark_provider import _aggregate_multi_shape_timings
from helion.autotuner.benchmark_provider import _ArgumentsLeftBinding
from helion.autotuner.benchmark_provider import _format_selected_multi_shape_measurement
from helion.autotuner.benchmark_provider import _materialize_multi_shape_config
from helion.autotuner.benchmark_provider import _MultiShapeAutotuneArgs
from helion.autotuner.benchmark_provider import _SearchedCases
from helion.autotuner.benchmark_provider import _searching_candidates
from helion.autotuner.benchmark_provider import _searching_for
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.config_spec import LoopOrderSpec
from helion.autotuner.finite_search import FiniteSearch
from helion.autotuner.llm_seeded_lfbo import LLMSeededSearch
from helion.autotuner.local_cache import LocalAutotuneCache
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.search_surface import BackendSearchSurface
import helion.language as hl
from helion.runtime.config import Config
from helion.runtime.config import _config_key
from helion.runtime.kernel import BoundKernel
from helion.runtime.kernel import Kernel
from helion.runtime.settings import Settings
from helion.runtime.settings import default_autotuner_fn

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence


pytestmark = pytest.mark.cpu_only


class TestMultiShapeTimingAggregation(unittest.TestCase):
    def test_raw_geometric_mean_and_max(self) -> None:
        self.assertAlmostEqual(
            _aggregate_multi_shape_timings(
                [1.0, 4.0], aggregation="geomean", references=None
            ),
            2.0,
        )
        self.assertEqual(
            _aggregate_multi_shape_timings(
                [1.0, 4.0], aggregation="max", references=None
            ),
            4.0,
        )

    def test_reference_max_returns_ratio(self) -> None:
        self.assertEqual(
            _aggregate_multi_shape_timings(
                [4.0, 8.0], aggregation="max", references=[2.0, 8.0]
            ),
            2.0,
        )
        self.assertAlmostEqual(
            _aggregate_multi_shape_timings(
                [4.0, 8.0], aggregation="geomean", references=[2.0, 8.0]
            ),
            math.sqrt(2.0),
        )

    def test_invalid_values_and_references_return_infinity(self) -> None:
        for timings in ([], [0.0], [-1.0], [math.inf], [math.nan]):
            with self.subTest(timings=timings):
                self.assertEqual(
                    _aggregate_multi_shape_timings(
                        timings, aggregation="geomean", references=None
                    ),
                    math.inf,
                )
        for references in ([1.0], [1.0, 0.0], [1.0, math.inf]):
            with self.subTest(references=references):
                self.assertEqual(
                    _aggregate_multi_shape_timings(
                        [2.0, 8.0], aggregation="max", references=references
                    ),
                    math.inf,
                )


def _make_config_spec() -> ConfigSpec:
    spec = ConfigSpec(backend=TritonBackend())
    spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
    spec.loop_orders.append(LoopOrderSpec([0]))
    return spec


def _make_carrier(
    cases: Sequence[tuple[object, tuple[object, ...]]],
    *,
    aggregation: MultiShapeAggregation = "geomean",
    relative_to: MultiShapeReference = None,
    cache_tag: str | None = None,
    workload_key: tuple[object, ...] = ("workload",),
    reference_latencies: tuple[float, ...] | None = None,
) -> _MultiShapeAutotuneArgs:
    return _MultiShapeAutotuneArgs(
        cases=tuple(cases),  # type: ignore[arg-type]
        aggregation=aggregation,
        relative_to=relative_to,
        cache_tag=cache_tag,
        workload_key=workload_key,
        reference_latencies=reference_latencies,
    )


@helion.kernel(static_shapes=True)
def _registered_add_one(
    x: torch.Tensor, low: hl.constexpr, high: hl.constexpr
) -> torch.Tensor:
    out = torch.empty_like(x)
    block = hl.register_block_size(low, high)
    for t in hl.tile(x.size(0), block_size=block):
        out[t] = x[t] + 1
    return out


@onlyBackends(["pallas"])
@skipIfRefEager("requires a compiler binding")
def test_joint_block_ranges_include_each_bindings_alignment_floor() -> None:
    with cpu_render_target():
        for high in (8, 256):
            specs = [
                _registered_add_one.bind((torch.empty(n), 1, high)).config_spec
                for n in (4096, 8)
            ]
            assert [spec.block_sizes[0].min_size for spec in specs] == [128, 8]
            for order in (specs, specs[::-1]):
                if high == 8:
                    with pytest.raises(
                        exc.InvalidAPIUsage, match="no common registered range"
                    ):
                        benchmark_provider_module._joint_block_bounds(order)
                else:
                    assert benchmark_provider_module._joint_block_bounds(order) == (
                        (0, 128, 256),
                    )


@onlyBackends(["triton", "cute", "pallas"])
@skipIfRefEager("requires a compiler binding")
def test_joint_block_ranges_constrain_measurement_and_installation() -> None:
    x = torch.empty(4096)
    # Pallas raises the minimum of an fp32 vector to 128.
    scale = 128 if _get_backend() == "pallas" else 1
    low, high, large = 4 * scale, 8 * scale, 64 * scale
    wide = (x, 1, large)
    narrow = (x, low, high)
    kernel = _registered_add_one
    runs = []

    def sample(bound, args, **kwargs):
        assert args.block_bounds == ((0, low, high),)
        assert args.workload_key[-1] == ("registered_blocks", args.block_bounds)
        for size, expected in [(large, high), (low, low), (1, low)]:
            sparse = Config(block_sizes=[size])
            actual = _materialize_multi_shape_config(bound.config_spec, sparse, args)
            assert actual.block_sizes == [expected]
            assert sparse.block_sizes == [size]
        if _get_backend() == "cute":
            threaded = _materialize_multi_shape_config(
                bound.config_spec, Config(block_sizes=[64], num_threads=[32]), args
            )
            assert threaded.block_sizes == [8]
            assert 0 < threaded.num_threads[0] <= 8
            assert 8 % threaded.num_threads[0] == 0
            with patch.object(args, "forced_fields", frozenset({"num_threads"})):
                forced = _materialize_multi_shape_config(
                    bound.config_spec, Config(block_sizes=[64], num_threads=[8]), args
                )
                assert forced.num_threads == [8]
                # The backend decides divisibility after flattening.
                wider = _materialize_multi_shape_config(
                    bound.config_spec, Config(block_sizes=[64], num_threads=[32]), args
                )
                assert wider.num_threads == [32]
        runs.append(args)
        return Config(block_sizes=[large])

    with (
        cpu_render_target(),
        patch(
            "helion.runtime.kernel._canonicalize_multi_shape_device",
            return_value=torch.device("cuda", 0),
        ),
        patch("helion.runtime.kernel._current_device_index", return_value=0),
        patch.object(BoundKernel, "compile_config", return_value=lambda *args: None),
    ):
        backend = type(kernel.bind(wide).env.backend)
        if _get_backend() == "pallas":
            # Even the wider of these registrations is below the TPU
            # alignment floor. Their effective ranges meet at that floor.
            specs = [kernel.bind((x, 1, n)).config_spec for n in (8, 64)]
            assert benchmark_provider_module._joint_block_bounds(specs) == (
                (0, 128, 128),
            )
        with (
            patch.object(backend, "autotune", side_effect=sample),
            patch.object(backend, "make_ephemeral_cache", return_value=None),
            patch.object(backend, "finalize_ephemeral_cache"),
        ):
            for name, value in (("block_size", large), ("block_sizes", [large])):
                with (
                    patch.object(
                        kernel.settings, "autotune_config_overrides", {name: value}
                    ),
                    pytest.raises(
                        helion.exc.InvalidAPIUsage, match="outside the common range"
                    ),
                ):
                    kernel.autotune_multi((wide, narrow))
            for order in ((wide, narrow), (narrow, wide)):
                winner = kernel.autotune_multi(order)
                assert winner.block_sizes == [high]
                for case in order:
                    installed = kernel.bind(case)._config
                    assert installed is not None and installed.block_sizes == [high]
            with pytest.raises(
                helion.exc.InvalidAPIUsage, match="no common registered range"
            ):
                kernel.autotune_multi((narrow, (x, 16 * scale, large)))
        assert len(runs) == 2
        # An ordinary render retains the original, wider registration.
        single = kernel.bind(wide).config_spec.normalized_config(
            Config(block_sizes=[large])
        )
        assert single.block_sizes == [large]


class TestMultiShapeConfigMaterialization(unittest.TestCase):
    def test_alias_overlay_is_detached(self) -> None:
        spec = _make_config_spec()
        default = spec.default_config()
        sparse = Config(block_size=64)

        result = _materialize_multi_shape_config(spec, sparse)

        self.assertEqual(result.block_sizes, [64])
        self.assertEqual(result.num_warps, default.num_warps)
        self.assertNotIn("block_size", result.config)
        self.assertEqual(sparse.config, {"block_size": 64})
        result.block_sizes[0] = 128
        result.loop_orders[0][0] = 1
        self.assertEqual(default.block_sizes, [32])
        self.assertEqual(default.loop_orders, [[0]])

    def test_singular_plural_collision_is_invalid(self) -> None:
        with self.assertRaises(helion.exc.InvalidConfig):
            _materialize_multi_shape_config(
                _make_config_spec(), Config(block_size=32, block_sizes=[64])
            )

    def test_explicit_reset_removes_compiler_default(self) -> None:
        spec = Mock()
        spec.default_config.return_value = Config(block_sizes=[32], num_threads=[8])

        def normalize(config: Config) -> None:
            if "block_size" in config.config:
                config.config["block_sizes"] = [config.config.pop("block_size")]
            if config.config.get("num_threads") == [0]:
                config.config.pop("num_threads")

        spec.normalize.side_effect = normalize

        result = _materialize_multi_shape_config(
            spec, Config(block_size=64, num_threads=[0])
        )

        self.assertEqual(result.block_sizes, [64])
        self.assertNotIn("num_threads", result.config)

    def test_missing_optional_reset_does_not_restore_compiler_default(self) -> None:
        spec = Mock()
        spec.default_config.return_value = Config.from_dict(
            {"block_sizes": [32], "epilogue_subtile": 2}
        )

        def normalize(config: Config) -> None:
            config.config.setdefault("block_sizes", [32])
            config.config.setdefault("num_warps", 4)

        spec.normalize.side_effect = normalize

        result = _materialize_multi_shape_config(
            spec,
            Config.from_dict({"block_sizes": [64]}),
        )

        self.assertEqual(result.block_sizes, [64])
        self.assertEqual(result.num_warps, 4)
        self.assertNotIn("epilogue_subtile", result.config)
        spec.default_config.assert_not_called()


class TestMultiShapeAutotuneArgs(unittest.TestCase):
    def test_sequence_operations_use_anchor_args(self) -> None:
        anchor_args = ("first", 2, [3])
        carrier = _make_carrier(((object(), anchor_args), (object(), ("secondary",))))

        self.assertEqual(len(carrier), 3)
        self.assertEqual(carrier[0], "first")
        self.assertIs(carrier[-1], anchor_args[-1])
        self.assertEqual(list(cast("Iterable[object]", carrier)), list(anchor_args))


def _cache_kernel_source(value: object) -> object:
    return value


class _RuntimeConfigSpec:
    block_sizes = ()
    search_surface = BackendSearchSurface()

    def structural_fingerprint(
        self, *, advanced_controls_files: list[str] | None
    ) -> tuple[tuple[str, int]]:
        return (("block_sizes", 1),)

    def structural_fingerprint_hash(
        self, *, advanced_controls_files: list[str] | None
    ) -> str:
        return "fake-config-spec"

    def cache_fingerprint_hash(
        self, *, advanced_controls_files: list[str] | None
    ) -> str:
        return "fake-config-spec"

    def normalize(self, config: Config) -> None:
        config.config.setdefault("num_warps", 4)


class _RuntimeBackend:
    name = "triton"

    def __init__(self) -> None:
        self.autotune_calls: list[tuple[object, object]] = []
        self.finalized: list[object] = []
        self.finalized_configs: list[Config] = []

    def make_ephemeral_cache(self) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    def autotune(
        self, bound_kernel: object, args: object, *, force: bool, **options: object
    ) -> Config:
        self.autotune_calls.append((bound_kernel, args))
        return Config(block_sizes=[64])

    def finalize_ephemeral_cache(self, bound_kernel: object, config: Config) -> None:
        self.finalized.append(bound_kernel)
        self.finalized_configs.append(config)


class _RuntimeBoundKernel:
    def __init__(self, backend: _RuntimeBackend, settings: SimpleNamespace) -> None:
        self.kernel = SimpleNamespace(
            fn=_cache_kernel_source,
            settings=settings,
            _base_specialization_key=Mock(
                side_effect=AssertionError("single-shape cache key recomputed")
            ),
            _create_bound_kernel_cache_key=Mock(
                side_effect=AssertionError("single-shape cache key recomputed")
            ),
        )
        self.settings = settings
        self.config_spec = _RuntimeConfigSpec()
        self._cache_managed = True
        self.env = SimpleNamespace(
            backend=backend,
            device=torch.device("cuda", 0),
            process_group_name=None,
            requires_fresh_binding=False,
        )
        self.compile_config = Mock()
        self._install_config = Mock()
        self._forget_unrendered_configs = Mock()
        # A backend that holds no unsearched config to an override: the
        # default of ``BoundKernel._unsearched_config``.
        self._unsearched_config = Mock(side_effect=lambda config, report=False: config)
        # One that refuses none: ``BoundKernel._with_fallback`` gives the config back.
        self._with_fallback = lambda config, generate, force: (config, generate(config))
        self.extra_cache_key = Mock(return_value="")


def _runtime_settings(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "backend": "triton",
        "autotuner_fn": default_autotuner_fn,
        "autotune_cache": "LocalAutotuneCache",
        "autotune_baseline_fn": None,
        "autotune_baseline_accuracy_check_fn": None,
        "autotune_benchmark_fn": None,
        "autotune_benchmark_subprocess": True,
        "autotune_handoff": False,
        "autotune_effort": "full",
        "force_autotune": False,
        "autotune_budget_seconds": None,
        "autotune_benchmark_input_banks": 1,
        "autotune_l2_flush_sweep": False,
        "autotune_config_filter": None,
        "autotune_config_overrides": {},
        "autotune_search_acf": [],
        "autotune_accuracy_check": True,
        "autotune_baseline_atol": None,
        "autotune_baseline_rtol": None,
        "autotune_fp8_accuracy": "ulp",
        "autotune_best_of_k": 1,
        "static_shapes": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class TestMultiShapeRuntime(unittest.TestCase):
    @patch("helion.autotuner.local_cache.torch.version.cuda", "13.0")
    @patch("helion.autotuner.local_cache.torch.cuda.is_available", return_value=True)
    @patch("helion.autotuner.local_cache.get_device_name", return_value="Fake GPU")
    def test_local_cache_uses_joint_workload_key(
        self, device_name: object, cuda_available: object
    ) -> None:
        settings = _runtime_settings()
        bound = _RuntimeBoundKernel(_RuntimeBackend(), settings)
        bound.config_spec.cache_fingerprint_hash = Mock(  # pyrefly: ignore[bad-assignment]
            return_value="cache-policy-fingerprint"
        )
        bound.config_spec.structural_fingerprint_hash = Mock(  # pyrefly: ignore[bad-assignment]
            side_effect=AssertionError("structural-only cache key used")
        )
        workload_key = (
            "multi_shape:v1",
            "max",
            "default",
            "workload-v2",
            (("shape-a",), ("shape-b",)),
        )
        cache = object.__new__(LocalAutotuneCache)
        cache.kernel = bound  # pyrefly: ignore [bad-assignment]
        cache.args = _make_carrier(  # pyrefly: ignore [bad-assignment]
            ((bound, ("anchor", 8)), (bound, ("secondary", 16))),
            workload_key=workload_key,
        )
        cache.autotuner = SimpleNamespace(  # pyrefly: ignore [bad-assignment]
            settings=settings,
            _benchmark_provider_cls=LocalBenchmarkProvider,
            _benchmark_prelude=None,
        )

        key = cache._generate_key()

        self.assertEqual(key.specialization_key, workload_key)
        self.assertEqual(key.extra_results, ())
        self.assertEqual(key.config_spec_hash, "cache-policy-fingerprint")
        bound.config_spec.cache_fingerprint_hash.assert_called_once_with(  # pyrefly: ignore[missing-attribute]
            advanced_controls_files=None
        )
        bound.config_spec.structural_fingerprint_hash.assert_not_called()  # pyrefly: ignore[missing-attribute]
        bound.kernel._base_specialization_key.assert_not_called()
        bound.kernel._create_bound_kernel_cache_key.assert_not_called()

    def test_option_validation_precedes_normalization_and_binding(self) -> None:
        invalid_options = (
            ({"aggregation": "median"}, "aggregation"),
            ({"relative_to": "fastest"}, "relative_to"),
            ({"cache_tag": ""}, "non-empty string"),
            ({"cache_tag": 1}, "non-empty string"),
        )
        for kwargs, message in invalid_options:
            kernel = object.__new__(Kernel)
            kernel.normalize_args = Mock()
            kernel.bind = Mock()

            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(exc.InvalidAPIUsage, message),
            ):
                kernel.autotune_multi([("real-argument",)], **kwargs)  # type: ignore[arg-type]

            kernel.normalize_args.assert_not_called()
            kernel.bind.assert_not_called()

    @patch("helion.runtime.kernel.dist.is_initialized", return_value=False)
    def test_unsupported_settings_fail_before_binding(
        self, distributed: object
    ) -> None:
        cases = (
            (
                "custom accuracy callback without cache tag",
                _runtime_settings(autotune_baseline_accuracy_check_fn=Mock()),
                {},
                "requires cache_tag",
            ),
            (
                "custom benchmark callback",
                _runtime_settings(autotune_benchmark_fn=Mock()),
                {"cache_tag": "callback-v1"},
                "does not support",
            ),
            (
                "rotating benchmark input banks",
                _runtime_settings(autotune_benchmark_input_banks=3),
                {},
                "does not support rotating benchmark input banks",
            ),
            (
                "dynamic shapes without cache tag",
                _runtime_settings(static_shapes=False),
                {},
                "static_shapes=False",
            ),
        )
        for name, settings, kwargs, message in cases:
            kernel = object.__new__(Kernel)
            kernel.settings = settings  # pyrefly: ignore [bad-assignment]
            kernel.normalize_args = Mock()
            kernel.bind = Mock()

            with (
                self.subTest(case=name),
                self.assertRaisesRegex(exc.InvalidAPIUsage, message),
            ):
                kernel.autotune_multi([("real-argument",)], **kwargs)

            kernel.normalize_args.assert_not_called()
            kernel.bind.assert_not_called()

    @patch("helion.runtime.kernel.dist.is_initialized", return_value=False)
    def test_runtime_numeric_values_require_cache_tag(
        self, distributed: object
    ) -> None:
        kernel = object.__new__(Kernel)
        kernel.settings = _runtime_settings()  # pyrefly: ignore [bad-assignment]
        kernel._annotations = [object]
        kernel.normalize_args = Mock(side_effect=lambda *args: tuple(args))
        kernel.bind = Mock()

        with self.assertRaisesRegex(exc.InvalidAPIUsage, "runtime numeric value"):
            kernel.autotune_multi([([1, 2],)])

        kernel.bind.assert_not_called()

    @patch("helion.runtime.kernel.dist.is_initialized", return_value=False)
    def test_argument_that_holds_itself_is_refused(self, distributed: object) -> None:
        """The check for runtime numeric values walks the arguments ahead of
        their bind.  A list that holds itself, and no number that would end
        the walk, is refused there, where the walk ended in
        ``RecursionError``."""
        kernel = object.__new__(Kernel)
        kernel.settings = _runtime_settings()  # pyrefly: ignore [bad-assignment]
        kernel._annotations = [object]
        kernel.name = "stub"
        kernel.normalize_args = Mock(side_effect=lambda *args: tuple(args))
        kernel.bind = Mock()
        items: list[object] = []
        items.append(items)

        with self.assertRaisesRegex(
            TypeError,
            "unsupported arguments of kernel 'stub': one of them holds itself "
            "or holds a value that does, or is nested too deep to read",
        ) as raised:
            kernel.autotune_multi([(items,)])

        self.assertIsInstance(raised.exception.__cause__, RecursionError)
        kernel.bind.assert_not_called()

    @patch("helion.runtime.kernel.target_device_capability", return_value=(9, 0))
    @patch("helion.runtime.kernel._current_device_index", return_value=0)
    @patch("helion.runtime.kernel.dist.is_initialized", return_value=False)
    def test_builds_workload_key_and_installs_one_winner(
        self,
        distributed: object,
        current: object,
        capability: object,
    ) -> None:
        backend = _RuntimeBackend()
        settings = _runtime_settings()
        bounds = [
            _RuntimeBoundKernel(backend, settings),
            _RuntimeBoundKernel(backend, settings),
        ]
        case_keys = [
            SimpleNamespace(
                specialization_key=("shape", 8),
                extra_results=(),
                compiler_seed_results=(),
            ),
            SimpleNamespace(
                specialization_key=("shape", 16),
                extra_results=(),
                compiler_seed_results=(),
            ),
        ]
        kernel = object.__new__(Kernel)
        kernel.settings = settings  # pyrefly: ignore [bad-assignment]
        kernel.configs = []
        kernel._annotations = [object, object]
        kernel._constexpr_params = frozenset()
        kernel._cute_structural_policy = None
        kernel._specialization_generation = 0
        kernel._bind_lock = threading.RLock()
        kernel._bound_kernels = {}
        kernel.normalize_args = Mock(side_effect=lambda *args: tuple(args))
        kernel.bind = Mock(side_effect=bounds)
        kernel._base_specialization_key = Mock(
            side_effect=[("shape", 8), ("shape", 16)]
        )
        kernel._get_bound_kernel_cache_key = Mock(side_effect=case_keys)

        winner = kernel.autotune_multi(
            [("case-a", 8), ("case-b", 16)], cache_tag="numeric-shapes-v1"
        )

        self.assertEqual(winner.config, {"block_sizes": [64], "num_warps": 4})
        self.assertEqual(len(backend.autotune_calls), 1)
        carrier = backend.autotune_calls[0][1]
        self.assertIsInstance(carrier, _MultiShapeAutotuneArgs)
        self.assertEqual(
            carrier.workload_key,
            (
                "multi_shape:v1",
                "geomean",
                None,
                "numeric-shapes-v1",
                ((("shape", 8), (), ()), (("shape", 16), (), ())),
            ),
        )
        self.assertEqual(backend.finalized, bounds)
        for bound, finalized in zip(bounds, backend.finalized_configs, strict=True):
            # With the default hooks every binding gets the winner itself.
            # The anchor, whose config the call returns, is the one asked
            # to say where the overrides change it.
            bound._unsearched_config.assert_called_once_with(
                winner, report=bound is bounds[0]
            )
            self.assertIs(finalized, winner)
            bound.compile_config.assert_called_once_with(winner)
            self.assertIs(bound.compile_config.call_args.args[0], winner)
            bound._install_config.assert_called_once_with(winner, was_set=False)
            self.assertIs(bound._install_config.call_args.args[0], winner)

        # A callback-normalized search that can change timers must not load a
        # winner from an event-only search with otherwise identical inputs.
        kernel.settings.autotune_baseline_fn = lambda *args: None
        for batched, key in (
            (True, "multi_shape:resident_baseline_v2"),
            (False, "multi_shape:v1"),
        ):
            kernel.bind.side_effect = bounds
            kernel._base_specialization_key.side_effect = [("shape", 8), ("shape", 16)]
            kernel._get_bound_kernel_cache_key.side_effect = case_keys
            with patch.object(
                benchmark_provider_module,
                "_resident_baseline_graphs",
                return_value=batched,
            ):
                kernel.autotune_multi(
                    [("case-a", 8), ("case-b", 16)],
                    relative_to="baseline",
                    cache_tag="numeric-shapes-v1",
                )
            self.assertEqual(backend.autotune_calls[-1][1].workload_key[0], key)

        # Automatic handoff opens its context after building the cache key.
        kernel.settings.autotune_handoff = True
        kernel.settings.autotune_benchmark_subprocess = False
        kernel.bind.side_effect = bounds
        kernel._base_specialization_key.side_effect = [("shape", 8), ("shape", 16)]
        kernel._get_bound_kernel_cache_key.side_effect = case_keys
        with patch.dict(os.environ, {"HELION_AUTOTUNE_L2_FLUSH": "off"}):
            os.environ.pop("HELION_BENCHMARK_CUDAGRAPH", None)
            kernel.autotune_multi(
                [("case-a", 8), ("case-b", 16)],
                relative_to="baseline",
                cache_tag="numeric-shapes-v1",
            )
        self.assertEqual(
            backend.autotune_calls[-1][1].workload_key[0], "multi_shape:v1"
        )

    def _structurally_mismatched_kernel(
        self, settings: SimpleNamespace
    ) -> tuple[Kernel[object], _RuntimeBackend]:
        backend = _RuntimeBackend()
        bounds = [
            _RuntimeBoundKernel(backend, settings),
            _RuntimeBoundKernel(backend, settings),
        ]
        bounds[0].config_spec.structural_fingerprint = Mock(  # pyrefly: ignore[bad-assignment]
            return_value=(
                ("block_sizes", 2),
                ("indexing", 5),
                ("atomic_indexing", 1),
                ("load_eviction_policies", 2),
            )
        )
        bounds[1].config_spec.structural_fingerprint = Mock(  # pyrefly: ignore[bad-assignment]
            return_value=(
                ("block_sizes", 2),
                ("indexing", 14),
                ("atomic_indexing", 4),
                ("load_eviction_policies", 8),
            )
        )
        kernel = object.__new__(Kernel)
        kernel.settings = settings  # pyrefly: ignore [bad-assignment]
        kernel.configs = []
        kernel._annotations = [object]
        kernel._constexpr_params = frozenset()
        kernel._cute_structural_policy = None
        kernel._specialization_generation = 0
        kernel._bind_lock = threading.RLock()
        kernel._bound_kernels = {}
        kernel.normalize_args = Mock(side_effect=lambda *args: tuple(args))
        kernel.bind = Mock(side_effect=bounds)
        kernel._base_specialization_key = Mock(
            side_effect=[("groups", 1), ("groups", 4)]
        )
        kernel._get_bound_kernel_cache_key = Mock(
            side_effect=[
                SimpleNamespace(
                    specialization_key=("groups", 1),
                    extra_results=(),
                    compiler_seed_results=(),
                ),
                SimpleNamespace(
                    specialization_key=("groups", 4),
                    extra_results=(),
                    compiler_seed_results=(),
                ),
            ]
        )
        return kernel, backend

    @patch("helion.runtime.kernel.target_device_capability", return_value=(9, 0))
    @patch("helion.runtime.kernel._current_device_index", return_value=0)
    @patch("helion.runtime.kernel.dist.is_initialized", return_value=False)
    def test_pinned_fields_may_have_different_structures(
        self,
        distributed: object,
        current: object,
        capability: object,
    ) -> None:
        settings = _runtime_settings(
            autotune_config_overrides={
                "indexing": "pointer",
                "atomic_indexing": "pointer",
                "load_eviction_policies": "",
            }
        )
        kernel, backend = self._structurally_mismatched_kernel(settings)

        winner = kernel.autotune_multi(
            [("one-group",), ("four-groups",)], cache_tag="varying-groups-v1"
        )

        self.assertEqual(winner.config, {"block_sizes": [64], "num_warps": 4})
        self.assertEqual(len(backend.autotune_calls), 1)

    @patch("helion.runtime.kernel.target_device_capability", return_value=(9, 0))
    @patch("helion.runtime.kernel._current_device_index", return_value=0)
    @patch("helion.runtime.kernel.dist.is_initialized", return_value=False)
    def test_non_scalar_overrides_do_not_hide_structural_mismatches(
        self,
        distributed: object,
        current: object,
        capability: object,
    ) -> None:
        for name, overrides in (
            ("unpinned", {}),
            (
                "sequence",
                {
                    "indexing": ["pointer"],
                    "atomic_indexing": "pointer",
                    "load_eviction_policies": "",
                },
            ),
        ):
            with self.subTest(name=name):
                kernel, backend = self._structurally_mismatched_kernel(
                    _runtime_settings(autotune_config_overrides=overrides)
                )
                with self.assertRaisesRegex(exc.InvalidAPIUsage, r"arg_sets\[1\]"):
                    kernel.autotune_multi(
                        [("one-group",), ("four-groups",)],
                        cache_tag="varying-groups-v1",
                    )
                self.assertEqual(backend.autotune_calls, [])


@helion.kernel()
def _held_binding_pointwise(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] + 1
    return out


_HELD_ARG_SETS = [(torch.empty(64),), (torch.empty(128),)]


@contextlib.contextmanager
def _held_bindings_on_cpu(
    arg_sets: Sequence[tuple[torch.Tensor]] = _HELD_ARG_SETS,
    *,
    block_size: int = 32,
    **given: object,
) -> Iterator[
    tuple[
        Kernel[object],
        list[BoundKernel[object]],
        list[tuple[object, list[int]]],
        Mock,
    ]
]:
    """The bindings of ``_held_binding_pointwise`` for ``arg_sets`` under a
    ``block_sizes`` override of ``block_size``, for ``autotune_multi``
    without a GPU; ``given`` are other settings of the kernel, such as its
    ``config=`` or ``configs=``. Yields the kernel, its bindings, the
    ``(binding, block_sizes)`` of each config a binding compiles, which is
    recorded and not compiled, and the mock in the place of the backend's
    ``finalize_ephemeral_cache``."""
    compiled: list[tuple[object, list[int]]] = []

    def compile_config(
        bound: BoundKernel[object], config: Config, *, allow_print: bool = True
    ) -> Callable[..., object]:
        compiled.append((bound, config.block_sizes))
        return lambda *args: None

    with (
        cpu_render_target(),
        patch.object(BoundKernel, "compile_config", compile_config),
        patch(
            "helion.runtime.kernel._canonicalize_multi_shape_device",
            return_value=torch.device("cuda", 0),
        ),
        patch("helion.runtime.kernel._current_device_index", return_value=0),
    ):
        kernel = helion.kernel(
            _held_binding_pointwise.fn,
            autotune_config_overrides={"block_sizes": [block_size]},
            **given,
        )
        bounds = [kernel.bind(args) for args in arg_sets]
        backend = type(bounds[0].env.backend)
        with (
            patch.object(
                backend, "make_ephemeral_cache", return_value=contextlib.nullcontext()
            ),
            patch.object(backend, "finalize_ephemeral_cache") as finalize,
        ):
            yield kernel, bounds, compiled, finalize


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_cached_winner_that_a_binding_refuses_is_tuned_again() -> None:
    # A stored winner that a binding's code generation refuses
    # (``BackendUnsupported``) is a hit on every unforced call, which failed
    # each time. It is a miss, as for ``BoundKernel.autotune``: one search
    # that reads no cache, whose winner every binding installs. The answer
    # is remembered: a later refused hit raises and starts no other search.
    stored = Config(block_sizes=[8])
    searches: list[bool] = []

    def trials(self: LocalAutotuneCache, *, skip_cache: bool = False) -> Config:
        searches.append(skip_cache)
        return Config(block_sizes=[64])

    def compile_config(
        bound: BoundKernel[object], config: Config, *, allow_print: bool = True
    ) -> Callable[..., object]:
        if config.block_sizes == [8]:
            raise exc.BackendUnsupported(bound.env.backend.name, "a block of 8 (test)")
        return lambda *args: None

    with (
        _held_bindings_on_cpu() as (kernel, bounds, _compiled, _finalize),
        patch.object(BoundKernel, "compile_config", compile_config),
        patch.object(LocalAutotuneCache, "_generate_key", return_value=None),
        patch.object(LocalAutotuneCache, "_get_cache_info_message", return_value=""),
        patch.object(LocalAutotuneCache, "get", return_value=stored),
        patch.object(LocalAutotuneCache, "put") as put,
        patch.object(LocalAutotuneCache, "_run_autotune_trials", trials),
    ):
        # The anchor's own entry, which is another one, is refused and
        # answered first: that answer is not the workload's.
        bounds[0].autotune(_HELD_ARG_SETS[0], force=False)
        assert searches == [True]
        put.reset_mock()
        winner = kernel.autotune_multi(_HELD_ARG_SETS, cache_tag="refused", force=False)
        assert searches == [True, True]
        assert winner.block_sizes == [64]
        assert [bound._config.block_sizes for bound in bounds] == [[64], [64]]
        assert [call.args[0].block_sizes for call in put.call_args_list] == [[64]]
        # The store did not take the winner (``get`` is stubbed).
        with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
            kernel.autotune_multi(_HELD_ARG_SETS, cache_tag="refused", force=False)
        assert searches == [True, True]
        assert [bound._config.block_sizes for bound in bounds] == [[64], [64]]
        # Another workload of the same anchor has its own entry and answer.
        winner = kernel.autotune_multi(_HELD_ARG_SETS, cache_tag="other", force=False)
        assert searches == [True, True, True]
        assert winner.block_sizes == [64]
    # Where the application asserts cache hits the refusal is raised.
    searches.clear()
    with (
        _held_bindings_on_cpu() as (kernel, bounds, _compiled, _finalize),
        patch.object(BoundKernel, "compile_config", compile_config),
        patch.object(LocalAutotuneCache, "_generate_key", return_value=None),
        patch.object(LocalAutotuneCache, "_get_cache_info_message", return_value=""),
        patch.object(LocalAutotuneCache, "get", return_value=stored),
        patch.object(LocalAutotuneCache, "_run_autotune_trials", trials),
        patch.dict(os.environ, {"HELION_ASSERT_CACHE_HIT": "1"}),
        pytest.raises(exc.BackendUnsupported, match="a block of 8"),
    ):
        kernel.autotune_multi(_HELD_ARG_SETS, cache_tag="refused", force=False)
    assert searches == []


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_each_binding_compiles_the_winner_as_its_own_spec_holds_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The backend's autotune selects one config for every binding, and a
    # backend's hook for unsearched configs may decide by the binding
    # (``BackendSearchSurface.overrides_without_search``), so
    # ``autotune_multi`` asks it for each of them. Stubbed here as a backend
    # that holds such configs to ``block_sizes`` on the second binding only:
    # that binding finalizes, compiles and installs the config as the
    # override holds it, the anchor the config selected.
    with _held_bindings_on_cpu() as (kernel, bounds, compiled, finalize):
        anchor, held_bound = bounds
        with (
            hold_block_sizes(
                type(anchor.config_spec.search_surface),
                ineligible={id(anchor.config_spec)},
            ),
            # What the backend's autotune selected.
            patch.object(
                type(anchor.env.backend),
                "autotune",
                return_value=Config(block_sizes=[64]),
            ),
        ):
            winner = kernel.autotune_multi(_HELD_ARG_SETS, cache_tag="held-binding")

    assert winner.block_sizes == [64]
    assert anchor._config == winner
    assert held_bound._config is not None
    assert held_bound._config.block_sizes == [32]
    # Everything else of the winner stands.
    assert {**held_bound._config.config, "block_sizes": [64]} == winner.config
    assert compiled == [(anchor, [64]), (held_bound, [32])] * 2
    assert [
        (call.args[0], call.args[1].block_sizes) for call in finalize.call_args_list
    ] == [(anchor, [64]), (held_bound, [32])]
    # The call returns the anchor's selection; the binding that compiles
    # another config says so.
    assert capsys.readouterr().err.count("autotune_config_overrides change") == 1


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_every_binding_installs_the_winner_of_a_backend_that_replaces_autotune(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A backend may replace ``Backend.autotune`` and select in its own way,
    # here a config where ``autotune_effort="none"`` has ``Backend.autotune``
    # take the default. ``autotune_multi`` does not work the selection out
    # from the settings: every binding installs what the backend's autotune
    # returned.
    with _held_bindings_on_cpu(autotune_effort="none") as (
        kernel,
        bounds,
        compiled,
        finalize,
    ):
        assert bounds[0].config_spec.default_config().block_sizes != [16]
        with patch.object(
            type(bounds[0].env.backend),
            "autotune",
            return_value=Config(block_sizes=[16]),
        ):
            winner = kernel.autotune_multi(_HELD_ARG_SETS, cache_tag="replaced")

    assert winner.block_sizes == [16]
    assert [bound._config for bound in bounds] == [winner, winner]
    assert compiled == [(bound, [16]) for bound in bounds] * 2
    assert [call.args for call in finalize.call_args_list] == [
        (bound, winner) for bound in bounds
    ]
    assert "autotune_config_overrides change" not in capsys.readouterr().err


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
@pytest.mark.parametrize("anchor_is_held", [True, False])
@pytest.mark.parametrize("selection", ["default", "cache_hit", "autotuner"])
def test_each_binding_is_asked_with_the_selection_as_made(
    selection: str, anchor_is_held: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    # For ``autotune_multi`` the backend's autotune (the real one here)
    # returns its selection as made, without the hook for unsearched
    # configs, which ``autotune_multi`` asks for each binding: the default
    # of a kernel that does not autotune; a hit of the local cache, whose
    # ``get`` is stubbed; what the kernel's autotuner returns (stubbed in
    # the place of the cache's ``autotune``: ``autotune_multi`` takes the
    # registered autotuner only). Stubbed as a backend that holds such
    # configs to ``block_sizes`` on one binding only, that binding compiles
    # the held config and the other one the selection as made, whichever of
    # the two is the anchor. The call returns what the anchor installs.
    arg_sets = _HELD_ARG_SETS if anchor_is_held else _HELD_ARG_SETS[::-1]
    settings = {"autotune_effort": "none"} if selection == "default" else {}
    stored = Config(block_sizes=[8])
    with (
        _held_bindings_on_cpu(arg_sets, block_size=16, **settings) as (
            kernel,
            bounds,
            compiled,
            finalize,
        ),
        contextlib.ExitStack() as stack,
    ):
        anchor = bounds[0]
        held_bound, other = bounds if anchor_is_held else bounds[::-1]
        stack.enter_context(
            hold_block_sizes(
                type(anchor.config_spec.search_surface),
                ineligible={id(other.config_spec)},
            )
        )
        if selection == "default":
            made = anchor.config_spec.default_config()
        else:
            made = stored
            # The cache's key and its location name the hardware, which a
            # CPU binding has none of.
            stubs: dict[str, object] = {"_generate_key": None}
            if selection == "cache_hit":
                stubs.update(get=stored, _get_cache_info_message="")
            else:
                stubs.update(autotune=stored)
            for method, value in stubs.items():
                stack.enter_context(
                    patch.object(LocalAutotuneCache, method, return_value=value)
                )
        winner = kernel.autotune_multi(arg_sets, cache_tag="as-made", force=False)

    assert held_bound._config is not None
    assert other._config is not None
    assert held_bound._config.block_sizes == [16]
    # The selection as made, which is not what the override holds.
    assert other._config.block_sizes == made.block_sizes != [16]
    # Everything else of the selection stands.
    assert {
        **held_bound._config.config,
        "block_sizes": made.block_sizes,
    } == other._config.config
    assert winner == anchor._config
    installed = [(bound, bound._config.block_sizes) for bound in bounds]
    assert compiled == installed * 2
    assert [
        (call.args[0], call.args[1].block_sizes) for call in finalize.call_args_list
    ] == installed
    err = capsys.readouterr().err
    # The anchor says where the overrides change the selection, with the
    # config it installs; a cache hit is reported as stored before that.
    assert err.count("change the config the autotuner returned") == int(anchor_is_held)
    assert ("Using cached config:\n" in err) == (selection == "cache_hit")
    # The binding that installs another config than the one returned says so.
    assert err.count("than the one returned") == 1


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_single_binding_reports_a_default_the_overrides_change(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # ``BoundKernel.autotune`` of a kernel that does not autotune installs
    # the default as the binding's spec holds it. Where the overrides change
    # it (stubbed as a backend that holds unsearched configs to
    # ``block_sizes`` on the first binding only), the binding says so with
    # the config it installs, as the anchor of ``autotune_multi`` does for
    # the same selection. A default left alone is installed without a word.
    with _held_bindings_on_cpu(block_size=16, autotune_effort="none") as (
        _kernel,
        bounds,
        compiled,
        _finalize,
    ):
        held_bound, other = bounds
        default = other.config_spec.default_config()
        assert default.block_sizes != [16]
        with hold_block_sizes(
            type(held_bound.config_spec.search_surface),
            ineligible={id(other.config_spec)},
        ):
            assert held_bound.autotune(_HELD_ARG_SETS[0]).block_sizes == [16]
            err = capsys.readouterr().err
            assert err.count("change the config the autotuner returned") == 1
            assert "block_sizes=[16]" in err
            assert other.autotune(_HELD_ARG_SETS[1]) == default
            assert capsys.readouterr().err == ""
    assert compiled == [(held_bound, [16]), (other, default.block_sizes)]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
@pytest.mark.parametrize("given", ["config", "configs"])
def test_every_binding_installs_a_config_the_application_passed_as_written(
    given: str, capsys: pytest.CaptureFixture[str]
) -> None:
    # ``config=`` and the fastest of ``configs=[...]`` are the application's
    # own, and under ``force=False`` the backend's autotune returns them as
    # written. No binding then passes the config through the hook for
    # unsearched configs, stubbed here as a backend that holds such configs
    # to ``block_sizes`` on every binding. Forced, by the argument or by
    # ``force_autotune``, the kernel sets its configs aside, and what the
    # backend's autotune selects instead (stubbed) meets the hook.
    written = Config(block_sizes=[64])
    passed = (
        {"config": written}
        if given == "config"
        else {"configs": [Config(block_sizes=[16]), written]}
    )
    with _held_bindings_on_cpu(**passed) as (kernel, bounds, compiled, finalize):
        backend = type(bounds[0].env.backend)
        # Whether each install runs as the search's shared winner, which
        # silences the warnings of strict normalization: never for the
        # application's own config.
        shared: list[bool] = []
        finalize.side_effect = lambda *args: shared.append(
            _INSTALLING_SHARED_WINNER.get()
        )
        with (
            hold_block_sizes(type(bounds[0].config_spec.search_surface)),
            # The fastest of ``configs=[...]``, without timing them.
            patch("helion.autotuner.FiniteSearch") as finite,
        ):
            finite.return_value.autotune.return_value = written
            winner = kernel.autotune_multi(
                _HELD_ARG_SETS, cache_tag="written", force=False
            )
            assert finite.called == (given == "configs")
            assert winner.block_sizes == [64]
            assert [bound._config for bound in bounds] == [winner, winner]
            assert compiled == [(bound, [64]) for bound in bounds] * 2
            assert [call.args for call in finalize.call_args_list] == [
                (bound, winner) for bound in bounds
            ]
            assert "autotune_config_overrides change" not in capsys.readouterr().err
            assert shared == [False, False]

            compiled.clear()
            shared.clear()
            with patch.object(
                backend, "autotune", return_value=Config(block_sizes=[64])
            ):
                # ``force`` defaults to True.
                kernel.autotune_multi(_HELD_ARG_SETS, cache_tag="written")
                kernel.settings.force_autotune = True
                kernel.autotune_multi(_HELD_ARG_SETS, cache_tag="written", force=False)
            assert compiled == [(bound, [32]) for bound in bounds] * 4
            assert [bound._config.block_sizes for bound in bounds] == [[32], [32]]
            assert shared == [True] * 4
            # Each call says once that the overrides change what was
            # selected, for the anchor: every binding installs that config.
            err = capsys.readouterr().err
            assert err.count("autotune_config_overrides change") == 2
            assert err.count("change the config the autotuner returned") == 2


class _Log:
    trace_enabled = False

    def __init__(self) -> None:
        self.debug_messages: list[object] = []

    def debug(self, message: object) -> None:
        self.debug_messages.append(message)

    __call__ = debug

    def register_config(self, config: Config) -> None:
        return None

    def record_autotune_entry(self, entry: object) -> None:
        pass


class _FakeBoundKernel:
    def __init__(
        self,
        config_spec: ConfigSpec,
        timings: list[float],
        statuses: list[str] | None = None,
        compile_times: list[float | None] | None = None,
        *,
        error: Exception | None = None,
        accuracy_failure_indices: list[int] | None = None,
        compile_failure_indices: list[int] | None = None,
        worker_failure_indices: list[int] | None = None,
        unique_sources: int = 0,
        source_deduplications: int = 0,
        worker_job_exceptions: int = 0,
        isolated_rebenchmark_exceptions: int = 0,
    ) -> None:
        self.config_spec = config_spec
        self.settings = SimpleNamespace(
            autotune_baseline_fn=None,
            autotune_benchmark_subprocess=True,
            autotune_handoff=False,
            autotune_l2_flush_sweep=False,
            autotune_ignore_errors=False,
        )
        self.env = SimpleNamespace(process_group_name=None, device=torch.device("cpu"))
        self.timings = timings
        self.statuses = statuses or ["ok"] * len(timings)
        self.compile_times = compile_times or [None] * len(timings)
        self.error = error
        self.accuracy_failure_indices = accuracy_failure_indices or []
        self.compile_failure_indices = compile_failure_indices or []
        self.worker_failure_indices = worker_failure_indices or []
        self.accuracy_failures = len(self.accuracy_failure_indices)
        self.compile_failures = len(self.compile_failure_indices)
        self.worker_failures = len(self.worker_failure_indices)
        self.unique_sources = unique_sources
        self.source_deduplications = source_deduplications
        self.worker_job_exceptions = worker_job_exceptions
        self.isolated_rebenchmark_exceptions = isolated_rebenchmark_exceptions


class _FakeLocalBenchmarkProvider:
    mutated_arg_indices: tuple[int, ...] = ()
    resident_baseline: bool = False
    fresh_benchmark_args = LocalBenchmarkProvider.fresh_benchmark_args
    resident_batch_latency = LocalBenchmarkProvider.resident_batch_latency

    def _probe_long_kernel(self) -> bool:
        return False

    def __init__(
        self,
        kernel: _FakeBoundKernel,
        settings: object,
        config_spec: ConfigSpec,
        args: tuple[object, ...],
        log: object,
        autotune_metrics: AutotuneMetrics,
    ) -> None:
        self.kernel = kernel
        self.settings = settings
        self.config_spec = config_spec
        self.args = args
        self._autotune_metrics = autotune_metrics
        self._accuracy_failure_config_ids: list[int] = []
        self._compile_failure_config_ids: list[int] = []
        self._worker_failure_config_ids: list[int] = []
        self.benchmark_calls: list[tuple[list[Config], str]] = []
        self.compiler_seed_config_calls: list[list[Config]] = []
        self.setup_count = 0
        self.cleanup_count = 0
        self.budget_exceeded_fn: Callable[[], bool] = lambda: False
        self.fns = [lambda: None for _ in kernel.timings]
        self.effective_source_repairs: dict[Config, BenchmarkResult] = {}
        self.fresh_source_timing_calls: list[bool] = []
        self._fresh = False

    @contextlib.contextmanager
    def fresh_source_timings(self) -> Iterator[None]:
        self._fresh = True
        try:
            yield
        finally:
            self._fresh = False

    def set_budget_exceeded_fn(self, fn: Callable[[], bool]) -> None:
        self.budget_exceeded_fn = fn

    def set_compiler_seed_configs(self, configs: Sequence[Config]) -> None:
        self.compiler_seed_config_calls.append(list(configs))

    def setup(self) -> None:
        self.setup_count += 1

    def cleanup(self) -> None:
        self.cleanup_count += 1

    def take_effective_source_repairs(self) -> dict[Config, BenchmarkResult]:
        repairs = self.effective_source_repairs
        self.effective_source_repairs = {}
        return repairs

    def benchmark(
        self,
        configs: list[Config],
        *,
        desc: str = "Benchmarking",
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        self.benchmark_calls.append((configs, desc))
        self.fresh_source_timing_calls.append(self._fresh)
        if self.kernel.error is not None:
            raise self.kernel.error
        self._autotune_metrics.num_accuracy_failures += self.kernel.accuracy_failures
        self._autotune_metrics.num_compile_failures += self.kernel.compile_failures
        self._autotune_metrics.num_worker_failures += self.kernel.worker_failures
        self._autotune_metrics.num_unique_sources += self.kernel.unique_sources
        self._autotune_metrics.num_source_deduplications += (
            self.kernel.source_deduplications
        )
        self._autotune_metrics.num_worker_job_exceptions += (
            self.kernel.worker_job_exceptions
        )
        self._autotune_metrics.num_isolated_rebenchmark_exceptions += (
            self.kernel.isolated_rebenchmark_exceptions
        )
        self._accuracy_failure_config_ids.extend(
            id(config)
            for index, config in enumerate(configs)
            if index in self.kernel.accuracy_failure_indices
        )
        self._compile_failure_config_ids.extend(
            id(config)
            for index, config in enumerate(configs)
            if index in self.kernel.compile_failure_indices
        )
        self._worker_failure_config_ids.extend(
            id(config)
            for index, config in enumerate(configs)
            if index in self.kernel.worker_failure_indices
        )
        if len(configs) > len(self.kernel.timings):
            raise AssertionError("fake child received too many configs")
        return [
            BenchmarkResult(
                config,
                self.fns[index],
                self.kernel.timings[index],
                self.kernel.statuses[index],  # type: ignore[arg-type]
                self.kernel.compile_times[index],
            )
            for index, config in enumerate(configs)
        ]


class TestMultiShapeBenchmarkProvider(unittest.TestCase):
    def _make_provider(
        self,
        cases: list[_FakeBoundKernel],
        *,
        aggregation: MultiShapeAggregation = "geomean",
        relative_to: MultiShapeReference = None,
        references: tuple[float, ...] | None = None,
        carrier: _MultiShapeAutotuneArgs | None = None,
    ) -> tuple[MultiShapeBenchmarkProvider, AutotuneMetrics]:
        if carrier is None:
            carrier = _make_carrier(
                tuple((case, (index,)) for index, case in enumerate(cases)),
                aggregation=aggregation,
                relative_to=relative_to,
                reference_latencies=references,
            )
        metrics = AutotuneMetrics()
        with patch.object(
            benchmark_provider_module,
            "LocalBenchmarkProvider",
            _FakeLocalBenchmarkProvider,
        ):
            provider = MultiShapeBenchmarkProvider(
                kernel=cases[0],  # type: ignore[arg-type]
                settings=cases[0].settings,  # type: ignore[arg-type]
                config_spec=cases[0].config_spec,
                args=cast("Sequence[object]", carrier),
                log=_Log(),  # type: ignore[arg-type]
                autotune_metrics=metrics,
            )
        return provider, metrics

    def test_rectangular_aggregation_preserves_original_config_identity(self) -> None:
        spec = _make_config_spec()
        provider, metrics = self._make_provider(
            [
                _FakeBoundKernel(spec, [1.0, 8.0], compile_times=[0.1, None]),
                _FakeBoundKernel(spec, [4.0, 2.0], compile_times=[0.2, 0.4]),
            ]
        )
        configs = [Config(block_size=64), Config(block_sizes=[128])]

        results = provider.benchmark(configs, desc="joint")

        self.assertEqual([result.perf for result in results], [2.0, 4.0])
        self.assertEqual([result.compile_time for result in results], [0.2, 0.4])
        self.assertIs(results[0].config, configs[0])
        self.assertIs(results[1].config, configs[1])
        self.assertEqual(metrics.num_configs_tested, 2)
        self.assertEqual(metrics.num_successful_candidate_measurements, 2)
        self.assertTrue(provider.args.found_valid_config)
        children = cast("list[_FakeLocalBenchmarkProvider]", provider.children)
        self.assertTrue(
            all(child._autotune_metrics is not metrics for child in children)
        )
        debug_message = cast("_Log", provider.log).debug_messages[0]
        assert callable(debug_message)
        self.assertIn(
            "objective: geomean(latencies)=2.000000 ms",
            debug_message(),
        )
        for index, child in enumerate(children):
            received, desc = child.benchmark_calls[0]
            self.assertEqual(desc, f"joint shape {index + 1}")
            self.assertEqual(received[0].block_sizes, [64])
            self.assertIsNot(received[0], configs[0])

    def test_every_child_benchmarks_the_shared_registered_block(self) -> None:
        cases = [_FakeBoundKernel(_make_config_spec(), [1.0]) for _ in range(2)]
        provider, _ = self._make_provider(cases)
        provider.args.block_bounds = ((0, 1, 8),)
        proposal = Config(block_size=64)
        (result,) = provider.benchmark([proposal], desc="joint")
        self.assertEqual(result.perf, 1.0)
        self.assertEqual(result.config.block_sizes, [8])
        self.assertTrue(provider.has_valid_measurement(proposal))
        self.assertTrue(provider.has_valid_measurement(Config(block_sizes=[8])))
        self.assertEqual(proposal.config, {"block_size": 64})
        for child in cast("list[_FakeLocalBenchmarkProvider]", provider.children):
            received, _ = child.benchmark_calls[0]
            self.assertEqual(received[0].block_sizes, [8])

    def test_joint_config_filter_and_roles_see_fitted_blocks(self) -> None:
        cases = [_FakeBoundKernel(_make_config_spec(), [1.0]) for _ in range(2)]
        provider, _ = self._make_provider(cases)
        provider.args.block_bounds = ((0, 1, 8),)
        big = Config(block_sizes=[64])
        small = Config(block_sizes=[8])
        for child in provider.children:
            child.set_config_roles = Mock()
            child.set_compiler_seed_configs = Mock()
        invalid = Config(block_size=4, block_sizes=[16])
        provider.set_config_roles(
            {big: "default config", small: "compiler seed", invalid: "compiler seed"}
        )
        provider.set_compiler_seed_configs([invalid, big])
        normalized = provider.config_spec.normalized_config(small)
        for child in provider.children:
            child.set_compiler_seed_configs.assert_called_once_with([normalized])
            (roles,) = child.set_config_roles.call_args.args
            self.assertEqual(roles[normalized], "default config")
        calls = []

        def screen(config):
            calls.append(config.block_sizes)
            return config if config.block_sizes[0] >= 16 else None

        search = object.__new__(BaseSearch)
        search.args = provider.args
        search.config_spec = provider.config_spec
        search.settings = Settings(autotune_config_filter=screen)
        self.assertEqual(
            search._apply_config_filter([big], record_trace=False), ([], [])
        )
        self.assertEqual(calls, [[8]])
        search.settings.autotune_config_filter = lambda _: big
        self.assertEqual(
            search._apply_config_filter([small], record_trace=False), ([], [])
        )

    def test_a_matmul_does_not_remove_another_bindings_pointwise_limit(self) -> None:
        first, second = _make_config_spec(), _make_config_spec()
        first.block_sizes[0].registered_bounds = (1, 64)
        second.block_sizes[0].registered_bounds = (1, 8)
        dot = SimpleNamespace(m_block_id=0, n_block_id=1, k_block_id=2)
        with patch.object(first, "matmul_facts", [dot]):
            for high in (64, 8):
                first.block_sizes[0].registered_bounds = (1, high)
                first.block_sizes[0].allow_overshoot(64)
                for specs in ((first, second), (second, first)):
                    self.assertEqual(
                        benchmark_provider_module._joint_block_bounds(specs),
                        ((0, 1, 8),),
                    )

    def test_measurements_distinguish_nan_payloads(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [_FakeBoundKernel(spec, [1.0, 3.0])], aggregation="max"
        )
        configs = [
            Config.from_dict({"value": struct.unpack(">d", bytes.fromhex(bits))[0]})
            for bits in ("7ff8000000000001", "7ff8000000000002")
        ]
        self.assertEqual(repr(configs[0]), repr(configs[1]))
        with patch.object(spec, "normalize", return_value=None):
            provider.benchmark(configs, desc="joint")
            self.assertEqual([provider.raw_latency(c) for c in configs], [1.0, 3.0])

    def test_deduplicated_child_result_is_successful(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [
                _FakeBoundKernel(spec, [1.0], statuses=["deduplicated"]),
                _FakeBoundKernel(spec, [4.0]),
            ],
            relative_to="default",
            references=(0.5, 2.0),
        )
        config = Config(block_sizes=[64])

        result = provider.benchmark([config])[0]

        self.assertEqual(result.perf, 2.0)
        self.assertEqual(result.status, "ok")
        summary = _format_selected_multi_shape_measurement(
            provider.args, _materialize_multi_shape_config(spec, config)
        )
        assert summary is not None
        self.assertIn("latency=1.000000 ms, status=deduplicated", summary)
        self.assertIn("ratio=2.000000x", summary)

    def test_later_child_source_repair_updates_aggregate_measurement(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [
                _FakeBoundKernel(spec, [math.inf], statuses=["timeout"]),
                _FakeBoundKernel(spec, [math.inf], statuses=["error"]),
            ]
        )
        provider._collect_effective_source_repairs = True
        failed = Config(block_sizes=[64])
        first = provider.benchmark([failed])[0]
        materialized = _materialize_multi_shape_config(spec, failed)
        children = cast("list[_FakeLocalBenchmarkProvider]", provider.children)
        replacement_fn = Mock()
        children[0].effective_source_repairs[materialized] = BenchmarkResult(
            materialized,
            replacement_fn,
            1.0,
            "deduplicated",
            None,
        )
        children[1].effective_source_repairs[materialized] = BenchmarkResult(
            materialized,
            Mock(),
            2.0,
            "deduplicated",
            None,
        )

        provider.benchmark([Config(block_sizes=[128])])
        repairs = provider.take_effective_source_repairs()

        self.assertEqual(first.status, "timeout")
        repaired = repairs[failed]
        self.assertEqual(repaired.status, "deduplicated")
        self.assertAlmostEqual(repaired.perf, math.sqrt(2.0))
        self.assertIs(repaired.fn, replacement_fn)
        timings, objective, statuses = provider.args.measurements[
            _config_key(materialized)
        ]
        self.assertEqual(timings, (1.0, 2.0))
        self.assertAlmostEqual(objective, math.sqrt(2.0))
        self.assertEqual(
            statuses,
            ("deduplicated", "deduplicated"),
        )

    def test_same_config_retry_does_not_hide_prior_aggregate_repair(self) -> None:
        spec = _make_config_spec()
        cases = [
            _FakeBoundKernel(spec, [math.inf], statuses=["timeout"]),
            _FakeBoundKernel(spec, [math.inf], statuses=["error"]),
        ]
        provider, _ = self._make_provider(cases)
        provider._collect_effective_source_repairs = True
        failed = Config(block_sizes=[64])
        provider.benchmark([failed])
        materialized = _materialize_multi_shape_config(spec, failed)
        children = cast("list[_FakeLocalBenchmarkProvider]", provider.children)
        for child, perf in zip(children, (1.0, 2.0), strict=True):
            child.effective_source_repairs[materialized] = BenchmarkResult(
                materialized,
                child.fns[0],
                perf,
                "deduplicated",
                None,
            )
        cases[0].timings = [1.0]
        cases[0].statuses = ["ok"]
        cases[1].timings = [2.0]
        cases[1].statuses = ["ok"]

        retried = provider.benchmark([failed])[0]
        repairs = provider.take_effective_source_repairs()

        self.assertAlmostEqual(retried.perf, math.sqrt(2.0))
        self.assertAlmostEqual(repairs[failed].perf, math.sqrt(2.0))
        self.assertFalse(provider._original_configs_by_materialized_key)
        self.assertFalse(provider._anchor_fns_by_materialized_key)

    def test_repair_covers_distinct_configs_with_same_materialized_key(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [
                _FakeBoundKernel(
                    spec, [math.inf, math.inf], statuses=["error", "error"]
                ),
                _FakeBoundKernel(
                    spec, [math.inf, math.inf], statuses=["timeout", "timeout"]
                ),
            ]
        )
        provider._collect_effective_source_repairs = True
        first = Config(block_size=64)
        second = Config(block_sizes=[64])
        self.assertNotEqual(first, second)
        provider.benchmark([first, second])
        materialized = _materialize_multi_shape_config(spec, first)
        children = cast("list[_FakeLocalBenchmarkProvider]", provider.children)
        for child, perf in zip(children, (1.0, 2.0), strict=True):
            child.effective_source_repairs[materialized] = BenchmarkResult(
                materialized,
                child.fns[0],
                perf,
                "deduplicated",
                None,
            )

        provider._collect_child_effective_source_repairs()
        repairs = provider.take_effective_source_repairs()

        self.assertAlmostEqual(repairs[first].perf, math.sqrt(2.0))
        self.assertAlmostEqual(repairs[second].perf, math.sqrt(2.0))
        self.assertFalse(provider._original_configs_by_materialized_key)

    def test_deduplicated_default_reference_is_successful(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [
                _FakeBoundKernel(spec, [1.0], statuses=["deduplicated"]),
                _FakeBoundKernel(spec, [4.0]),
            ],
            relative_to="default",
        )

        provider.setup()

        self.assertEqual(provider.args.reference_latencies, (1.0, 4.0))

    def test_compiler_seed_configs_are_forwarded_to_children(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [_FakeBoundKernel(spec, [1.0]), _FakeBoundKernel(spec, [2.0])]
        )
        configs = [Config(block_sizes=[64]), Config(block_sizes=[128])]

        provider.set_compiler_seed_configs(configs)

        children = cast("list[_FakeLocalBenchmarkProvider]", provider.children)
        self.assertEqual(
            [child.compiler_seed_config_calls for child in children],
            [[configs], [configs]],
        )

    def test_compiler_seed_retry_claims_are_independent_per_child(
        self,
    ) -> None:
        children = []
        for _ in range(2):
            child = LocalBenchmarkProvider.__new__(LocalBenchmarkProvider)
            child.config_spec = SimpleNamespace(
                compiler_seed_timeout_retry_repetitions=3
            )
            children.append(child)
        provider = MultiShapeBenchmarkProvider.__new__(MultiShapeBenchmarkProvider)
        provider.children = children
        provider.args = _make_carrier(())

        provider.set_compiler_seed_configs(
            [Config(block_sizes=[64]), Config(block_sizes=[128])]
        )

        self.assertEqual(
            [child._compiler_seed_timeout_retry_claims for child in children],
            [set(), set()],
        )

    def test_raw_and_relative_max_choose_different_configs(self) -> None:
        spec = _make_config_spec()
        configs = [Config(block_sizes=[64]), Config(block_sizes=[128])]

        def select(references: tuple[float, ...] | None) -> Config:
            provider, _ = self._make_provider(
                [
                    _FakeBoundKernel(spec, [1.0, 4.0]),
                    _FakeBoundKernel(spec, [100.0, 6.0]),
                ],
                aggregation="max",
                references=references,
            )
            search = SimpleNamespace(
                configs=configs,
                benchmark_batch=lambda candidates, *, desc: provider.benchmark(
                    candidates, desc=desc
                ),
            )
            return FiniteSearch._autotune(cast("object", search))  # type: ignore[arg-type]

        self.assertIs(select(None), configs[1])
        self.assertIs(select((1.0, 100.0)), configs[0])

    def test_relative_logging_reports_shape_rows_and_keeps_perf_ms_raw(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [_FakeBoundKernel(spec, [4.0]), _FakeBoundKernel(spec, [8.0])],
            aggregation="max",
            relative_to="default",
            references=(2.0, 8.0),
        )
        provider.log = Mock()
        provider.log.register_config.return_value = "config-id"
        config = Config(block_sizes=[64])

        result = provider.benchmark([config])[0]

        self.assertEqual(result.perf, 2.0)
        entry = provider.log.record_autotune_entry.call_args.args[0]
        self.assertEqual(entry.perf_ms, 8.0)
        self.assertIsNot(entry.config, config)
        self.assertEqual(entry.config.num_warps, 4)
        debug_message = provider.log.debug.call_args.args[0]()
        self.assertIn("arg_sets[0]: latency=4.000000 ms", debug_message)
        self.assertIn("default reference=2.000000 ms", debug_message)
        self.assertIn("arg_sets[1]: latency=8.000000 ms", debug_message)
        self.assertIn(
            "objective: max(latency ratios vs default)=2.000000x", debug_message
        )

        materialized = _materialize_multi_shape_config(spec, config)
        self.assertEqual(provider.raw_latency(config), 8.0)
        summary = _format_selected_multi_shape_measurement(provider.args, materialized)
        assert summary is not None
        self.assertIn("Selected multi-shape config", summary)
        self.assertIn("ratio=2.000000x", summary)
        self.assertIn("ratio=1.000000x", summary)

    def test_relative_metrics_keep_millisecond_contract(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [_FakeBoundKernel(spec, [4.0]), _FakeBoundKernel(spec, [8.0])],
            aggregation="max",
            relative_to="default",
            references=(2.0, 8.0),
        )
        config = Config(block_sizes=[64])
        result = provider.benchmark([config])[0]
        search = object.__new__(FiniteSearch)
        search.args = provider.args
        search.benchmark_provider = provider
        search.best_perf_so_far = result.perf
        search._autotune_metrics = AutotuneMetrics()

        search._finalize_autotune_metrics(config)
        self.assertEqual(search._autotune_metrics.best_perf_ms, 8.0)

        search._autotune_metrics = AutotuneMetrics()
        search._finalize_autotune_metrics(None)
        self.assertEqual(search._autotune_metrics.best_perf_ms, 0.0)

    def test_any_invalid_shape_discards_config_and_timeout_wins_status(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [
                _FakeBoundKernel(
                    spec,
                    [1.0, math.inf],
                    statuses=["ok", "timeout"],
                    compile_times=[0.1, 0.3],
                ),
                _FakeBoundKernel(
                    spec,
                    [math.inf, math.inf],
                    statuses=["error", "error"],
                    compile_times=[0.2, 0.4],
                ),
            ]
        )

        results = provider.benchmark(
            [Config(block_sizes=[64]), Config(block_sizes=[128])]
        )

        self.assertEqual([result.perf for result in results], [math.inf, math.inf])
        self.assertEqual([result.status for result in results], ["error", "timeout"])
        self.assertFalse(provider.args.found_valid_config)
        summary = _format_selected_multi_shape_measurement(
            provider.args,
            _materialize_multi_shape_config(spec, Config(block_sizes=[64])),
        )
        assert summary is not None
        self.assertIn("objective: rejected", summary)

    def test_failure_metrics_count_config_union_once(self) -> None:
        spec = _make_config_spec()
        provider, metrics = self._make_provider(
            [
                _FakeBoundKernel(
                    spec,
                    [math.inf, math.inf, 3.0],
                    accuracy_failure_indices=[0, 1],
                    compile_failure_indices=[0],
                    worker_failure_indices=[0, 1],
                ),
                _FakeBoundKernel(
                    spec,
                    [math.inf, 2.0, math.inf],
                    accuracy_failure_indices=[0, 2],
                    compile_failure_indices=[0, 1],
                    worker_failure_indices=[0, 2],
                ),
            ]
        )

        provider.benchmark(
            [
                Config(block_sizes=[64]),
                Config(block_sizes=[128]),
                Config(block_sizes=[256]),
            ]
        )

        self.assertEqual(metrics.num_accuracy_failures, 3)
        self.assertEqual(metrics.num_compile_failures, 2)
        self.assertEqual(metrics.num_worker_failures, 3)
        self.assertEqual(metrics.num_successful_candidate_measurements, 0)

    def test_source_metrics_sum_child_deltas(self) -> None:
        spec = _make_config_spec()
        provider, metrics = self._make_provider(
            [
                _FakeBoundKernel(
                    spec, [1.0], unique_sources=2, source_deduplications=1
                ),
                _FakeBoundKernel(
                    spec, [2.0], unique_sources=3, source_deduplications=4
                ),
            ]
        )

        provider.benchmark([Config(block_sizes=[64])])

        self.assertEqual(metrics.num_unique_sources, 5)
        self.assertEqual(metrics.num_source_deduplications, 5)

    def test_worker_job_exception_counts_sum_child_deltas(self) -> None:
        """Each shape's provider warns about its benchmark jobs that raised
        and counts them in metrics of its own: the search's metrics take
        what each batch added, for a first timing and for a re-timing,
        which records no config."""
        spec = _make_config_spec()
        first = _FakeBoundKernel(
            spec, [1.0], worker_job_exceptions=2, isolated_rebenchmark_exceptions=1
        )
        second = _FakeBoundKernel(spec, [2.0], worker_job_exceptions=3)
        provider, metrics = self._make_provider([first, second])
        configs = [Config(block_sizes=[64])]

        initial = provider.benchmark(configs)

        self.assertEqual(metrics.num_worker_job_exceptions, 5)
        self.assertEqual(metrics.num_isolated_rebenchmark_exceptions, 1)

        first.worker_job_exceptions = first.isolated_rebenchmark_exceptions = 0
        second.worker_job_exceptions = 4
        provider.rebenchmark(
            configs, [result.perf for result in initial], desc="confirm"
        )

        self.assertEqual(metrics.num_worker_job_exceptions, 9)
        self.assertEqual(metrics.num_isolated_rebenchmark_exceptions, 1)
        self.assertEqual(metrics.num_configs_tested, 1)

    def test_search_summary_names_the_jobs_that_raised_for_its_shapes(self) -> None:
        """The end-of-search line about benchmark jobs that raised reads the
        search's metrics: a multi-shape search prints it for the jobs its
        shapes' providers warned about."""
        spec = _make_config_spec()
        provider, metrics = self._make_provider(
            [
                _FakeBoundKernel(spec, [1.0], worker_job_exceptions=2),
                _FakeBoundKernel(spec, [2.0], worker_job_exceptions=1),
            ]
        )
        config = Config(block_sizes=[64])
        search = TestMultiShapeSearchOrchestration._make_base_search(provider.args)
        search.benchmark_provider = provider
        search._autotune_metrics = metrics
        provider.log = search.log

        def timed_once() -> Config:
            provider.benchmark([config])
            return config

        search._autotune = timed_once  # type: ignore[method-assign]

        with self.assertLogs(search.log._logger, level="WARNING") as captured:
            self.assertIs(BaseSearch.autotune(search), config)

        self.assertIn(
            "3 benchmark jobs raised an exception past their candidate's "
            "compile and first call. The warnings above quote",
            "\n".join(captured.output),
        )

    def test_invalid_anchor_materialization_discards_only_one_config(self) -> None:
        spec = _make_config_spec()
        provider, metrics = self._make_provider(
            [_FakeBoundKernel(spec, [2.0]), _FakeBoundKernel(spec, [8.0])]
        )

        results = provider.benchmark(
            [
                Config(block_size=32, block_sizes=[64]),
                Config(block_sizes=[128]),
            ]
        )

        self.assertEqual([result.perf for result in results], [math.inf, 4.0])
        self.assertEqual(metrics.num_configs_tested, 2)
        self.assertEqual(metrics.num_successful_candidate_measurements, 1)
        for child in provider.children:
            self.assertEqual(len(child.benchmark_calls[0][0]), 1)

    def test_skippable_batch_failure_becomes_infinite_rows(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [
                _FakeBoundKernel(spec, [1.0, 2.0]),
                _FakeBoundKernel(spec, [1.0, 2.0], error=RuntimeError("compile")),
            ]
        )
        with patch.object(provider, "_is_skippable_child_failure", return_value=True):
            results = provider.benchmark(
                [Config(block_sizes=[64]), Config(block_sizes=[128])]
            )
        self.assertEqual([result.perf for result in results], [math.inf, math.inf])

    def test_fatal_batch_failure_propagates(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [
                _FakeBoundKernel(spec, [1.0]),
                _FakeBoundKernel(spec, [1.0], error=RuntimeError("fatal")),
            ]
        )
        with (
            patch.object(provider, "_is_skippable_child_failure", return_value=False),
            self.assertRaisesRegex(RuntimeError, "fatal"),
        ):
            provider.benchmark([Config(block_sizes=[64])])

    def test_warn_classified_batch_failure_is_not_hidden(self) -> None:
        child = SimpleNamespace(
            config_spec=SimpleNamespace(
                backend=SimpleNamespace(
                    classify_autotune_exception=lambda error: "warn"
                )
            ),
            settings=SimpleNamespace(autotune_ignore_errors=False),
        )

        self.assertFalse(
            MultiShapeBenchmarkProvider._is_skippable_child_failure(
                cast("object", child), RuntimeError("compiler bug")
            )
        )

    def test_reference_timings_are_reused_across_search_providers(self) -> None:
        spec = _make_config_spec()
        cases = [_FakeBoundKernel(spec, [2.0]), _FakeBoundKernel(spec, [8.0])]
        provider, _ = self._make_provider(
            cases,
            relative_to="default",
        )

        provider.setup()
        later_provider, _ = self._make_provider(cases, carrier=provider.args)
        later_provider.setup()

        self.assertEqual(provider.args.reference_latencies, (2.0, 8.0))
        first_children = cast("list[_FakeLocalBenchmarkProvider]", provider.children)
        later_children = cast(
            "list[_FakeLocalBenchmarkProvider]", later_provider.children
        )
        self.assertEqual([child.setup_count for child in later_children], [1, 1])
        self.assertEqual(
            [len(child.benchmark_calls) for child in first_children], [1, 1]
        )
        self.assertTrue(all(not child.benchmark_calls for child in later_children))

    def test_baseline_reference_is_timed_in_the_candidates_window(self) -> None:
        # The baseline's reading divides every candidate's, so it is taken in
        # the candidates' window, as the default's is (``child.benchmark``).
        spec = _make_config_spec()
        case = _FakeBoundKernel(spec, [2.0])
        case.settings.autotune_baseline_fn = lambda *args: None
        provider, _ = self._make_provider([case], relative_to="baseline")
        windows: list[tuple[int, int]] = []
        variable = "THE_CACHE_DIR_OF_A_BACKEND"

        def do_bench(fn: object, *, warmup: int, rep: int, **kwargs: object) -> float:
            windows.append((warmup, rep))
            # What the function compiles goes to the cache of the user.
            self.assertIsNone(variable_here(variable))
            return 3.0

        with (
            patch.object(benchmark_provider_module, "do_bench", do_bench),
            patch.object(benchmark_provider_module, "CANDIDATE_WINDOW_MS", 37),
            temporary_cache_directory(variable, "helion_a_test_"),
        ):
            provider.setup()

        self.assertEqual(windows, [(1, 37)])
        self.assertEqual(provider.args.reference_latencies, (3.0,))

    def test_functions_of_the_application_run_outside_of_the_search(self) -> None:
        # They can call other kernels, whose configs are then no candidates.
        contexts: list[tuple[str, bool, bool]] = []

        def seen(what: str) -> None:
            contexts.append(
                (what, _SEARCHING_CANDIDATES.get(), _SEARCHED_CASES.get() is None)
            )

        spec = _make_config_spec()
        case = _FakeBoundKernel(spec, [2.0])
        case.settings.autotune_baseline_fn = lambda *args: seen("baseline")
        provider, _ = self._make_provider([case], relative_to="baseline")
        provider.args.allow_resident_timing = True

        def do_bench(fn: Callable[[], object], **kwargs: object) -> float:
            fn()
            return 1e-6

        checked = object.__new__(LocalBenchmarkProvider)
        checked.settings = Settings(
            autotune_baseline_accuracy_check_fn=lambda actual, expected: seen("check")
        )
        checked._output_shape_block_indices = ()
        checked._baseline_output = checked._baseline_post_args = None
        searched = Mock(spec=_SearchedCases, cache=None)
        with (
            patch.object(LocalBenchmarkProvider, "_compared_arg_indices", (0,)),
            patch.object(benchmark_provider_module, "do_bench", do_bench),
            _searching_for(searched),
            _searching_candidates(),
        ):
            provider.setup()
            assert checked._validate_against_baseline(Config(), None, ())
            assert _SEARCHING_CANDIDATES.get() and _SEARCHED_CASES.get() is searched
        assert (
            contexts == [("baseline", False, True)] * 2 + [("check", False, True)] * 2
        )

    def test_explicit_graph_opt_out_keeps_the_short_baseline_timer(self) -> None:
        settings = Settings(
            autotune_benchmark_subprocess=False,
            autotune_effort="full",
            autotune_budget_seconds=None,
            autotune_l2_flush_sweep=False,
            autotune_handoff=False,
        )
        with (
            patch.dict(os.environ, {"HELION_AUTOTUNE_L2_FLUSH": "off"}),
            patch.object(
                benchmark_provider_module,
                "_cudagraph_unavailable_reason",
                return_value=None,
            ),
            # (an NVIDIA build, whatever the host's)
            patch.object(torch.version, "hip", None),
        ):
            os.environ.pop("HELION_BENCHMARK_CUDAGRAPH", None)
            self.assertTrue(
                benchmark_provider_module._resident_baseline_graphs(
                    settings, torch.device("cuda"), None
                )
            )
            # ROCm captures graphs too, but keeps the ordinary timers here
            with patch.object(torch.version, "hip", "7.0"):
                self.assertFalse(
                    benchmark_provider_module._resident_baseline_graphs(
                        settings, torch.device("cuda"), None
                    )
                )
            for value in ("0", "1", ""):
                with self.subTest(value=value):
                    os.environ["HELION_BENCHMARK_CUDAGRAPH"] = value
                    self.assertFalse(
                        benchmark_provider_module._resident_baseline_graphs(
                            settings, torch.device("cuda"), None
                        )
                    )

    def test_resident_baseline_and_candidates_keep_the_same_timer(self) -> None:
        spec = _make_config_spec()
        cases = [_FakeBoundKernel(spec, [1.0]) for _ in range(3)]
        for case in cases:
            case.env.device = torch.device("cuda")
            case.settings.autotune_baseline_fn = lambda *args: None
            case.settings.autotune_benchmark_subprocess = False
        provider, _ = self._make_provider(cases, relative_to="baseline")
        provider.args.allow_resident_timing = True
        # A capturable short baseline, one without a batched reading, and a
        # long baseline. Reusing the references must restore the per-case
        # timer as well, without measuring any of them again.
        bench = Mock(side_effect=[0.02, 0.002, 0.03, math.inf, 2.0])
        with (
            patch.dict(
                os.environ,
                {"HELION_AUTOTUNE_L2_FLUSH": "off"},
            ),
            patch.object(
                benchmark_provider_module,
                "_cudagraph_unavailable_reason",
                return_value=None,
            ),
            patch.object(benchmark_provider_module, "do_bench", bench),
        ):
            os.environ.pop("HELION_BENCHMARK_CUDAGRAPH", None)
            provider.setup()
            later, _ = self._make_provider(
                cases, relative_to="baseline", carrier=provider.args
            )
            later.setup()
        self.assertEqual(provider.args.reference_latencies, (0.002, 0.03, 2.0))
        for p in (provider, later):
            self.assertEqual(
                [child.resident_baseline for child in p.children],
                [True, False, False],
            )
        self.assertEqual(
            [
                call.kwargs.get("replay_batch_only", False)
                for call in bench.call_args_list
            ],
            [False, True, False, True, False],
        )

    def test_reference_failure_names_shape_and_cleans_up(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [
                _FakeBoundKernel(spec, [2.0]),
                _FakeBoundKernel(spec, [math.inf], statuses=["error"]),
            ],
            relative_to="default",
        )

        with self.assertRaisesRegex(
            helion.exc.AutotuneError, r"reference benchmark failed for arg_sets\[1\]"
        ):
            provider.setup()

        children = cast("list[_FakeLocalBenchmarkProvider]", provider.children)
        self.assertEqual([child.cleanup_count for child in children], [1, 1])

    def test_a_search_that_leaves_its_bindings_cleans_up(self) -> None:
        """What a child raises for it is no failure of its shape."""
        spec = _make_config_spec()
        cases = [_FakeBoundKernel(spec, [2.0]) for _ in range(2)]
        provider, _ = self._make_provider(cases, relative_to="default")
        cases[1].error = _ArgumentsLeftBinding(None)  # type: ignore[assignment]
        with self.assertRaises(_ArgumentsLeftBinding):
            provider.setup()
        children = cast("list[_FakeLocalBenchmarkProvider]", provider.children)
        self.assertEqual([child.cleanup_count for child in children], [1, 1])

        made: list[_FakeLocalBenchmarkProvider] = []
        make = _FakeLocalBenchmarkProvider.__init__

        def leave(child: _FakeLocalBenchmarkProvider, **kwargs: object) -> None:
            if made:
                raise _ArgumentsLeftBinding(None)
            make(child, **kwargs)  # type: ignore[arg-type]
            made.append(child)

        with (
            patch.object(_FakeLocalBenchmarkProvider, "__init__", leave),
            self.assertRaises(_ArgumentsLeftBinding),
        ):
            self._make_provider(cases)
        self.assertEqual([child.cleanup_count for child in made], [1])

    def test_rebenchmark_reruns_joint_pipeline_and_records_latest_failure(self) -> None:
        spec = _make_config_spec()
        first = _FakeBoundKernel(spec, [1.0, 4.0])
        second = _FakeBoundKernel(spec, [9.0, 1.0])
        provider, metrics = self._make_provider([first, second])
        configs = [Config(block_sizes=[64]), Config(block_sizes=[128])]
        initial = provider.benchmark(configs)
        tested = metrics.num_configs_tested
        second.timings = [16.0, math.inf]
        second.statuses = ["ok", "error"]

        timings = provider.rebenchmark(
            configs,
            [result.perf for result in initial],
            desc="confirm",
        )

        self.assertEqual(timings, [4.0, math.inf])
        self.assertEqual(metrics.num_configs_tested, tested)
        first_summary = _format_selected_multi_shape_measurement(
            provider.args,
            _materialize_multi_shape_config(spec, configs[0]),
        )
        second_summary = _format_selected_multi_shape_measurement(
            provider.args,
            _materialize_multi_shape_config(spec, configs[1]),
        )
        assert first_summary is not None
        assert second_summary is not None
        self.assertIn("latency=16.000000 ms", first_summary)
        self.assertIn("objective: rejected", second_summary)
        self.assertTrue(provider.has_valid_measurement(configs[0]))
        self.assertFalse(provider.has_valid_measurement(configs[1]))
        for child in provider.children:
            self.assertEqual(len(child.benchmark_calls), 2)
            # The first batch may be settled from a child's source records;
            # the re-timing asks every child for timings.
            self.assertEqual(child.fresh_source_timing_calls, [False, True])

    def test_rebenchmark_preserves_previous_values_after_budget(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [_FakeBoundKernel(spec, [1.0, 2.0]), _FakeBoundKernel(spec, [3.0, 4.0])]
        )
        provider.set_budget_exceeded_fn(lambda: True)
        previous = [1.5, 2.5]

        self.assertEqual(
            provider.rebenchmark(
                [Config(block_sizes=[64]), Config(block_sizes=[128])],
                previous,
                desc="confirm",
            ),
            previous,
        )
        self.assertTrue(all(not child.benchmark_calls for child in provider.children))

    def test_completed_rebenchmark_failure_wins_over_crossed_budget(self) -> None:
        spec = _make_config_spec()
        provider, _ = self._make_provider(
            [
                _FakeBoundKernel(spec, [math.inf], statuses=["error"]),
                _FakeBoundKernel(spec, [1.0]),
            ]
        )
        budget_exceeded = Mock(side_effect=(False, True))
        provider.set_budget_exceeded_fn(budget_exceeded)

        timings = provider.rebenchmark(
            [Config(block_sizes=[64])],
            [2.0],
            desc="confirm",
        )

        self.assertEqual(timings, [math.inf])
        budget_exceeded.assert_called_once_with()

    def test_population_search_uses_provider_rebenchmark_hook(self) -> None:
        provider = object.__new__(MultiShapeBenchmarkProvider)
        provider.rebenchmark = Mock()  # type: ignore[method-assign]
        provider.rebenchmark.return_value = [3.0, 1.0]
        configs = [Config(block_sizes=[64]), Config(block_sizes=[128])]
        members = [
            PopulationMember(lambda: None, [2.0], [], config) for config in configs
        ]
        search = object.__new__(PatternSearch)
        search.benchmark_provider = provider
        search.best_perf_so_far = 2.0

        search.rebenchmark(members, desc="again")

        self.assertEqual([member.perfs for member in members], [[2.0, 3.0], [2.0, 1.0]])
        self.assertEqual(search.best_perf_so_far, 1.0)
        provider.rebenchmark.assert_called_once_with(configs, [2.0, 2.0], desc="again")

    def test_local_provider_rejects_carrier_directly(self) -> None:
        carrier = _make_carrier(((object(), (object(),)),))
        with self.assertRaisesRegex(TypeError, "cannot benchmark multi-shape"):
            LocalBenchmarkProvider(
                kernel=cast("object", object()),
                settings=cast("object", object()),
                config_spec=cast("object", object()),
                args=cast("Sequence[object]", carrier),
                log=cast("object", object()),
                autotune_metrics=AutotuneMetrics(),
            )


class TestMultiShapeSearchOrchestration(unittest.TestCase):
    @staticmethod
    def _make_base_search(args: object) -> BaseSearch:
        search = BaseSearch.__new__(BaseSearch)
        search.args = args  # pyrefly: ignore [bad-assignment]
        search.settings = Settings(autotune_log=False, autotune_log_details=False)
        search.log = AutotuningLogger(search.settings)
        search.best_perf_so_far = math.inf
        search._autotune_metrics = AutotuneMetrics()
        search.config_spec = Mock()
        search.config_spec.default_config.return_value = Config(num_warps=4)
        search.kernel = Mock()
        search.kernel.format_kernel_decorator.return_value = "@helion.kernel(...)"
        search.kernel.get_cached_path.return_value = None
        search.benchmark_provider = SimpleNamespace(  # pyrefly: ignore [bad-assignment]
            setup=Mock(),
            cleanup=Mock(),
            # ``NoConfigFound`` asks the provider whether the worker's compile
            # deadline dropped every candidate, or a benchmark prelude took
            # readings (``BenchmarkProvider`` defaults).
            compile_deadline_cascade=Mock(return_value=None),
            prelude_failure_cascade=Mock(return_value=None),
        )
        search._prepare = Mock()  # type: ignore[method-assign]
        search._autotune = Mock(  # type: ignore[method-assign]
            side_effect=exc.NoConfigFound
        )
        search._finalize_autotune_metrics = Mock()  # type: ignore[method-assign]
        return search

    def test_finite_search_rejects_all_nonfinite_configs(self) -> None:
        # None of the given configs has a timing: a failure reads inf or NaN,
        # and -inf is no timing either, although the comparison alone would
        # take it for the fastest.
        configs = [Config(num_warps=2), Config(num_warps=4), Config(num_warps=8)]
        results = [
            BenchmarkResult(config, lambda: None, perf, "error", None)
            for config, perf in zip(
                configs, (math.inf, math.nan, -math.inf), strict=True
            )
        ]
        for name, args in (
            ("multi-shape", _make_carrier(((object(), ()),))),
            ("one shape", (object(),)),
        ):
            with self.subTest(args=name):
                search = SimpleNamespace(
                    args=args,
                    configs=configs,
                    benchmark_batch=lambda configs, *, desc: results,
                )
                with self.assertRaises(exc.NoConfigFound):
                    FiniteSearch._autotune(cast("object", search))  # type: ignore[arg-type]

    def test_finite_search_returns_the_fastest_finite_reading(self) -> None:
        configs = [
            Config(num_warps=1),
            Config(num_warps=2),
            Config(num_warps=4),
            Config(num_warps=8),
        ]
        results = [
            BenchmarkResult(config, lambda: None, perf, "ok", None)
            for config, perf in zip(
                configs, (-math.inf, 2.0, math.nan, 1.0), strict=True
            )
        ]
        search = SimpleNamespace(
            args=(object(),),
            configs=configs,
            benchmark_batch=lambda configs, *, desc: results,
        )

        best = FiniteSearch._autotune(cast("object", search))  # type: ignore[arg-type]

        self.assertEqual(best, configs[3])

    def test_base_search_propagates_no_config_and_cleans_up(self) -> None:
        search = self._make_base_search(_make_carrier(((object(), ()),)))

        with self.assertRaises(exc.NoConfigFound):
            BaseSearch.autotune(search)

        search.benchmark_provider.cleanup.assert_called_once_with()

    def test_final_pick_resolution_handles_partial_and_multi_shape_searches(
        self,
    ) -> None:
        partial_search = object.__new__(PopulationBasedSearch)
        self.assertIsNone(partial_search._resolve_device_micros_paired_bench())

        search = object.__new__(PopulationBasedSearch)
        search.benchmark_provider = object.__new__(MultiShapeBenchmarkProvider)
        search.settings = SimpleNamespace(static_shapes=True)
        search.config_spec = SimpleNamespace(backend=Mock())

        self.assertIsNone(search._resolve_device_micros_paired_bench())
        search.config_spec.backend.get_paired_device_micros_bench.assert_not_called()


class TestMultiShapeCacheBoundary(unittest.TestCase):
    @staticmethod
    def _make_cache(carrier: _MultiShapeAutotuneArgs) -> LocalAutotuneCache:
        cache = object.__new__(LocalAutotuneCache)
        cache.args = carrier  # pyrefly: ignore [bad-assignment]
        cache.autotuner = SimpleNamespace(  # pyrefly: ignore [bad-assignment]
            log=Mock(),
            config_spec=_make_config_spec(),
            settings=SimpleNamespace(autotune_log=None),
        )
        cache._run_autotune_trials = Mock(  # type: ignore[method-assign]
            return_value=Config(block_size=64)
        )
        cache.put = Mock()  # type: ignore[method-assign]
        return cache

    @patch("helion.autotuner.base_cache.should_skip_cache", return_value=False)
    def test_backfill_preserves_measured_block_sizes(self, skip_cache: object) -> None:
        carrier = _make_carrier(((object(), ()), (object(), ())))
        carrier.block_bounds = ((0, 4, 8),)
        cache = self._make_cache(carrier)
        cache.autotuner.config_spec.block_sizes[0].min_size = 4
        # A split can release a constraint of the old workload. A hit on
        # its key would shrink 64 to 8. Normalizing on its anchor would
        # already have raised 2 to an unmeasured block of 4 when saving.
        cache._save_for_left_search(Config(block_size=64))
        cache._save_for_left_search(Config(block_sizes=[2]))
        cache.put.assert_not_called()
        cache._save_for_left_search(Config(block_size=4))
        cache.put.assert_called_once()
        self.assertEqual(cache.put.call_args.args[0].block_sizes, [4])

    def test_all_invalid_run_raises_before_cache_put(self) -> None:
        carrier = _make_carrier(((object(), ()),))
        carrier.search_started = True
        cache = self._make_cache(carrier)

        with self.assertRaises(exc.NoConfigFound):
            cache.autotune(skip_cache=True)

        cache.put.assert_not_called()

    @patch("helion.autotuner.base_cache.should_skip_cache", return_value=False)
    def test_valid_run_materializes_winner_before_cache_put(
        self, skip_cache: object
    ) -> None:
        carrier = _make_carrier(((object(), ()),))
        carrier.search_started = True
        carrier.found_valid_config = True
        cache = self._make_cache(carrier)
        materialized = _materialize_multi_shape_config(
            cache.autotuner.config_spec,
            Config(block_size=64),
        )
        carrier.measurements[_config_key(materialized)] = ((1.0,), 1.0, ("ok",))

        result = cache.autotune(skip_cache=True)

        self.assertEqual(result.block_sizes, [64])
        self.assertNotIn("block_size", result.config)
        cache.put.assert_called_once_with(result)


class _TrialLog:
    def __call__(self, message: str, *args: object, **kwargs: object) -> None:
        pass


class TestMultiShapeBestOfK(unittest.TestCase):
    @staticmethod
    def _make_cache(
        outcomes: list[tuple[Config, float] | type[exc.NoConfigFound]],
    ) -> LocalAutotuneCache:
        settings = SimpleNamespace(
            autotune_best_of_k=len(outcomes),
            autotune_random_seed=20,
            autotune_compile_timeout=60,
        )
        outcome_iter = iter(outcomes)

        class _Search:
            def __init__(self) -> None:
                self.settings = settings
                self.log = _TrialLog()
                self.best_perf_so_far = math.inf

            def autotune(self, *, skip_cache: bool = False) -> Config:
                outcome = next(outcome_iter)
                if outcome is exc.NoConfigFound:
                    raise exc.NoConfigFound
                config, perf = outcome
                self.best_perf_so_far = perf
                return config

        cache = object.__new__(LocalAutotuneCache)
        cache.args = _make_carrier(  # pyrefly: ignore [bad-assignment]
            ((object(), ()),)
        )
        cache.autotuner = _Search()  # pyrefly: ignore [bad-assignment]
        cache._autotuner_factory = _Search
        cache._release_trial_state = Mock()  # type: ignore[method-assign]
        return cache

    def test_failed_trials_are_skipped(self) -> None:
        invalid = Config(num_warps=2)
        winner = Config(num_warps=4)
        cache = self._make_cache(
            [exc.NoConfigFound, (invalid, math.inf), (winner, 1.0)]
        )
        cache._rebench_trial_configs = Mock(  # type: ignore[method-assign]
            return_value=[0.8]
        )

        self.assertEqual(cache._run_autotune_trials(), winner)
        cache._rebench_trial_configs.assert_called_once_with([winner])

    def test_all_failed_trials_raise_before_rebenchmark(self) -> None:
        cache = self._make_cache([exc.NoConfigFound, exc.NoConfigFound])
        cache._rebench_trial_configs = Mock()  # type: ignore[method-assign]

        with self.assertRaises(exc.NoConfigFound):
            cache._run_autotune_trials()
        cache._rebench_trial_configs.assert_not_called()

    def test_all_failed_final_rebenchmarks_raise(self) -> None:
        cache = self._make_cache(
            [(Config(num_warps=2), 1.0), (Config(num_warps=4), 2.0)]
        )
        cache._rebench_trial_configs = Mock(  # type: ignore[method-assign]
            return_value=[math.inf, math.inf]
        )

        with self.assertRaises(exc.NoConfigFound):
            cache._run_autotune_trials()


class _StageSearch:
    # (the config a stage's kernel was measured under, when it returns
    # a simpler one)
    _selected_config_measured_as: Config | None = None

    def __init__(self, config: Config | None, perf: float, tested: int) -> None:
        self.config = config
        self.best_perf_so_far = perf
        self._autotune_metrics = AutotuneMetrics(num_configs_tested=tested)

    def autotune(self, *, skip_cache: bool = False) -> Config:
        if self.config is None:
            raise exc.NoConfigFound
        return self.config


class TestMultiShapeLLMSeeded(unittest.TestCase):
    @staticmethod
    def _make_search(
        llm_stage: _StageSearch, second_stage: _StageSearch
    ) -> tuple[LLMSeededSearch, list[bool]]:
        kernel = SimpleNamespace(
            settings=Settings(),
            config_spec=SimpleNamespace(
                backend=SimpleNamespace(supports_precompile=lambda: True)
            ),
        )
        search = LLMSeededSearch(
            kernel,
            _make_carrier(((object(), ()),)),
            llm_max_rounds=1,
            second_stage_algorithm="FiniteSearch",
        )
        search._autotune_metrics = AutotuneMetrics()
        search._make_llm_search = lambda: llm_stage  # type: ignore[method-assign,return-value]
        seeded_values: list[bool] = []

        def make_second_stage(*, seeded: bool) -> _StageSearch:
            seeded_values.append(seeded)
            return second_stage

        search._make_second_stage_search = make_second_stage  # type: ignore[method-assign,return-value]
        return search, seeded_values

    def test_failed_llm_stage_runs_second_stage_unseeded(self) -> None:
        winner = Config(num_warps=4)
        search, seeded = self._make_search(
            _StageSearch(None, math.inf, 2),
            _StageSearch(winner, 0.7, 3),
        )

        self.assertEqual(search._autotune(), winner)
        self.assertEqual(seeded, [False])
        self.assertFalse(search.hybrid_stage_breakdown["used_llm_seed"])

    def test_invalid_second_stage_returns_valid_llm_seed(self) -> None:
        winner = Config(num_warps=4)
        invalid_second_stages = (
            _StageSearch(None, math.inf, 3),
            _StageSearch(Config(num_warps=8), math.inf, 3),
        )

        for second_stage in invalid_second_stages:
            with self.subTest(has_config=second_stage.config is not None):
                search, seeded = self._make_search(
                    _StageSearch(winner, 0.6, 2), second_stage
                )

                self.assertEqual(search._autotune(), winner)
                self.assertEqual(seeded, [True])
                self.assertEqual(search.best_perf_so_far, 0.6)

    def test_both_failed_stages_raise_after_metrics(self) -> None:
        search, seeded = self._make_search(
            _StageSearch(None, math.inf, 2),
            _StageSearch(None, math.inf, 3),
        )

        with self.assertRaises(exc.NoConfigFound):
            search._autotune()
        self.assertEqual(seeded, [False])
        self.assertEqual(search._autotune_metrics.num_configs_tested, 5)


@pytest.mark.slow
@pytest.mark.cuda
@onlyOn(["cuda", "rocm", "xpu"])
@skipIfRefEager("Autotuning requires compilation, not supported in ref eager mode")
class TestMultiShapeAutotuneIntegration(unittest.TestCase):
    @staticmethod
    def _make_add_case(
        *, best_of_k: int | None = None, log_path: str | None = None
    ) -> tuple[Kernel, list[tuple[torch.Tensor, torch.Tensor]]]:
        settings: dict[str, object] = {}
        if best_of_k is not None:
            settings["autotune_best_of_k"] = best_of_k
        if log_path is not None:
            settings["autotune_log"] = log_path

        @helion.kernel(
            configs=[
                helion.Config(block_sizes=[64], num_warps=4),
                helion.Config(block_sizes=[128], num_warps=4),
            ],
            autotune_benchmark_subprocess=False,
            autotune_precompile=None,
            **settings,
        )
        def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(a)
            for tile in hl.tile(a.size()):
                out[tile] = a[tile] + b[tile]
            return out

        arg_sets = [
            (torch.randn(256, device=DEVICE), torch.randn(256, device=DEVICE)),
            (torch.randn(2048, device=DEVICE), torch.randn(2048, device=DEVICE)),
        ]
        return add, arg_sets

    def test_finite_search_installs_one_config_for_two_shapes(self) -> None:
        add, arg_sets = self._make_add_case()

        winner = add.autotune_multi(
            arg_sets,
            aggregation="max",
            relative_to="default",
            force=False,
        )

        self.assertIn(winner.block_sizes[0], (64, 128))
        for args in arg_sets:
            torch.testing.assert_close(add(*args), args[0] + args[1])

    @onlyOn(["cuda"])
    def test_a_candidate_that_cannot_batch_restarts_on_one_clock(self) -> None:
        configured, arg_sets = self._make_add_case()
        configs = configured.configs
        # Explicit decorator configs take the uncached finite-search path.
        # Select the registered FiniteSearch through the normal cache.
        add = Kernel(configured.fn, settings=configured.settings)
        add.settings.autotune_baseline_fn = torch.add
        add.settings.autotune_effort = "full"
        add.settings.autotune_budget_seconds = None
        rejected = set()
        attempts = []
        misses = []
        compile_fn = BoundKernel.bench_compile_config
        build_batch = benchmarking._build_batched_replays
        setup = MultiShapeBenchmarkProvider.setup

        def remember_candidate(bound, config, *args, **kwargs):
            fn = compile_fn(bound, config, *args, **kwargs)
            if config.block_sizes == [128]:
                rejected.add(fn)
            return fn

        def build(fns, *args, **kwargs):
            call = fns[0]
            if isinstance(call, functools.partial) and call.func in rejected:
                # This simulates a capture error without stalling the host or
                # slowing the same candidate's ordinary event timing.
                misses.append(call.func)
                raise benchmarking.BatchedReplayUnavailable
            return build_batch(fns, *args, **kwargs)

        def observe(provider):
            setup(provider)
            attempts.append(provider.args)

        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch.dict(
                os.environ,
                {
                    "HELION_AUTOTUNE_L2_FLUSH": "off",
                    "HELION_SKIP_CACHE": "0",
                    "HELION_CACHE_DIR": cache_dir,
                    "HELION_AUTOTUNER": "FiniteSearch",
                },
            ),
            patch.object(BoundKernel, "bench_compile_config", remember_candidate),
            patch.object(benchmarking, "_build_batched_replays", build),
            patch.object(MultiShapeBenchmarkProvider, "setup", observe),
        ):
            os.environ.pop("HELION_BENCHMARK_CUDAGRAPH", None)
            winner = add.autotune_multi(
                arg_sets,
                relative_to="baseline",
                force=False,
                cache_tag="one-clock",
                configs=configs,
            )
            # A fresh kernel with the same inputs must hit the completed
            # search directly, even when the caller requires a cache hit.
            fresh = Kernel(add.fn, configs=add.configs, settings=add.settings)
            with (
                patch.dict(os.environ, {"HELION_ASSERT_CACHE_HIT": "1"}),
                patch.object(
                    MultiShapeBenchmarkProvider,
                    "setup",
                    side_effect=AssertionError("cached search was run again"),
                ),
            ):
                cached = fresh.autotune_multi(
                    arg_sets,
                    relative_to="baseline",
                    force=False,
                    cache_tag="one-clock",
                    configs=configs,
                )
            self.assertEqual(cached, winner)
        self.assertTrue(misses)
        self.assertTrue(attempts[0].batched_reference_cases)
        completed = attempts[-1]
        self.assertFalse(completed.allow_resident_timing)
        self.assertEqual(completed.batched_reference_cases, ())
        self.assertEqual(completed.workload_key, attempts[0].workload_key)
        self.assertEqual(completed.workload_key[0], "multi_shape:resident_baseline_v2")
        self.assertEqual(len(completed.measurements), 2)
        objectives = {}
        for config, (timings, objective, _) in completed.measurements.items():
            self.assertAlmostEqual(
                objective,
                math.sqrt(
                    (timings[0] / completed.reference_latencies[0])
                    * (timings[1] / completed.reference_latencies[1])
                ),
            )
            objectives[config] = objective
        materialized = _materialize_multi_shape_config(
            add.bind(arg_sets[0]).config_spec, winner
        )
        self.assertEqual(
            objectives[_config_key(materialized)], min(objectives.values())
        )
        for args in arg_sets:
            torch.testing.assert_close(add(*args), args[0] + args[1])

    def test_cache_best_of_k_persists_selected_breakdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "multi_shape"
            add, arg_sets = self._make_add_case(
                best_of_k=2,
                log_path=str(log_path),
            )
            with patch.dict(
                os.environ,
                {
                    "HELION_AUTOTUNER": "FiniteSearch",
                    "HELION_SKIP_CACHE": "1",
                },
            ):
                add.autotune_multi(
                    arg_sets,
                    aggregation="max",
                    relative_to="default",
                )

            log_text = log_path.with_suffix(".log").read_text()
            self.assertIn("Selected multi-shape config", log_text)
            self.assertIn("arg_sets[0]", log_text)
            self.assertIn("arg_sets[1]", log_text)
            self.assertIn("objective: max(latency ratios vs default)=", log_text)


if __name__ == "__main__":
    unittest.main()
