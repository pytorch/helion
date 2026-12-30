from __future__ import annotations

import hashlib
import json
import math
import operator
import os
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.triton.backend import TileIRBackend
from helion._compiler.triton.backend import TritonBackend
from helion._testing import DEVICE
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion.autotuner import base_search
from helion.autotuner import benchmark_provider
from helion.autotuner.base_cache import LooseAutotuneCacheKey
from helion.autotuner.base_search import BenchmarkResult
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.base_search import _code_digest
from helion.autotuner.base_search import _code_text
from helion.autotuner.base_search import _normalize_spec_key_str
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import Category
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import IntegerFragment
from helion.autotuner.config_fragment import ListOf
from helion.autotuner.config_fragment import NumThreadsFragment
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.config_spec import FlattenLoopSpec
from helion.autotuner.config_spec import L2GroupingSpec
from helion.autotuner.config_spec import LoopOrderSpec
from helion.autotuner.config_spec import NumThreadsSpec
from helion.autotuner.config_spec import RangeUnrollFactorSpec
from helion.autotuner.config_spec import ReductionLoopSpec
from helion.autotuner.external import UserConfigSpec
from helion.autotuner.external import autotune
from helion.autotuner.external import create_user_config_spec
from helion.autotuner.llm_search import LLMGuidedSearch
from helion.autotuner.local_cache import LocalAutotuneCache
from helion.autotuner.local_cache import SavedBestConfig
from helion.autotuner.local_cache import iter_cache_entries
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.pattern_search import InitialPopulationStrategy
from helion.autotuner.pattern_search import PatternSearch
from helion.autotuner.surrogate_pattern_search import LFBOTreeSearch
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.config import Config
from helion.runtime.config_cache import ConfigSet
from helion.runtime.kernel import _persistent_key_text
from helion.runtime.settings import Settings
from helion.runtime.settings import _get_initial_population_strategy


class TestBestAvailable(unittest.TestCase):
    """Tests for the from_best_available autotuner feature."""

    def test_initial_population_strategy_enum(self):
        """Test that FROM_BEST_AVAILABLE is a valid strategy."""
        self.assertEqual(
            InitialPopulationStrategy.FROM_BEST_AVAILABLE.value, "from_best_available"
        )

    def test_get_initial_population_strategy_best_available(self):
        """Test that HELION_AUTOTUNER_INITIAL_POPULATION=from_best_available works."""
        with patch.dict(
            os.environ, {"HELION_AUTOTUNER_INITIAL_POPULATION": "from_best_available"}
        ):
            strategy = _get_initial_population_strategy("from_random")
            self.assertEqual(strategy, InitialPopulationStrategy.FROM_BEST_AVAILABLE)

    def test_get_initial_population_strategy_invalid(self):
        """Test that invalid values raise ValueError."""
        with patch.dict(
            os.environ, {"HELION_AUTOTUNER_INITIAL_POPULATION": "invalid_value"}
        ):
            with self.assertRaises(ValueError) as cm:
                _get_initial_population_strategy("from_random")
            self.assertIn("from_best_available", str(cm.exception))

    def test_best_available_max_configs_default(self):
        """Test that autotune_best_available_max_configs default is 20."""
        settings = Settings()
        self.assertEqual(settings.autotune_best_available_max_configs, 20)

    def test_best_available_max_cache_scan_default(self):
        """Test that autotune_best_available_max_cache_scan default is 500."""
        settings = Settings()
        self.assertEqual(settings.autotune_best_available_max_cache_scan, 500)

    def test_cache_entry_to_mutable_flat_config(self):
        """Test SavedBestConfig.to_mutable_flat_config returns a mutable list."""
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=1, size_hint=128, min_size=16, max_size=256)
        )

        config_gen = ConfigGeneration(config_spec)
        cached_config = Config(block_sizes=[32, 64], num_warps=8, num_stages=3)
        stored_flat = tuple(config_gen.flatten(cached_config))
        entry = SavedBestConfig(
            hardware="test",
            specialization_key="test",
            config=cached_config,
            config_spec_hash="",
            flat_config=stored_flat,
        )

        flat = entry.to_mutable_flat_config()

        self.assertEqual(flat, list(stored_flat))
        self.assertEqual(flat[0], 32)
        self.assertEqual(flat[1], 64)

        num_warps_idx = config_gen._key_to_flat_indices["num_warps"][0][0]
        self.assertEqual(flat[num_warps_idx], 8)

        num_stages_idx = config_gen._key_to_flat_indices["num_stages"][0][0]
        self.assertEqual(flat[num_stages_idx], 3)

    def test_key_to_flat_indices_mapping(self):
        """Test that _key_to_flat_indices mapping is built correctly."""
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=1, size_hint=128, min_size=16, max_size=256)
        )
        config_spec.flatten_loops.append(FlattenLoopSpec([0]))
        config_spec.flatten_loops.append(FlattenLoopSpec([1]))

        config_gen = ConfigGeneration(config_spec)

        mapping = config_gen._key_to_flat_indices
        self.assertIn("block_sizes", mapping)
        self.assertIn("num_warps", mapping)
        self.assertIn("num_stages", mapping)
        self.assertIn("flatten_loops", mapping)

        # block_sizes should have 2 indices, num_warps should have 1
        self.assertEqual(len(mapping["block_sizes"][0]), 2)
        self.assertEqual(len(mapping["num_warps"][0]), 1)
        self.assertEqual(len(mapping["flatten_loops"][0]), 2)

        # is_sequence should be True for BlockIdSequence fields, False for scalars
        self.assertTrue(mapping["block_sizes"][1])
        self.assertTrue(mapping["flatten_loops"][1])
        self.assertFalse(mapping["num_warps"][1])
        self.assertFalse(mapping["num_stages"][1])

        for key, (indices, _is_sequence) in mapping.items():
            for idx in indices:
                self.assertGreaterEqual(idx, 0, f"Key {key} has negative index")
                self.assertLess(
                    idx, len(config_gen.flat_spec), f"Key {key} index out of bounds"
                )

        first_block_size_idx = next(
            i
            for i, spec in enumerate(config_gen.flat_spec)
            if spec.category() == Category.BLOCK_SIZE
        )
        self.assertEqual(mapping["block_sizes"][0][0], first_block_size_idx)

        num_warps_indices = [
            i
            for i, spec in enumerate(config_gen.flat_spec)
            if spec.category() == Category.NUM_WARPS
        ]
        self.assertEqual(mapping["num_warps"][0][0], num_warps_indices[-1])

    def test_flatten_unflatten_roundtrip(self):
        """Test that flatten(unflatten(flat)) == flat for default config."""
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=1, size_hint=128, min_size=16, max_size=256)
        )
        config_spec.loop_orders.append(LoopOrderSpec([0, 1]))
        config_spec.flatten_loops.append(FlattenLoopSpec([0]))

        config_gen = ConfigGeneration(config_spec)
        default_flat = config_gen.default_flat()
        config = config_gen.unflatten(default_flat)
        roundtripped = config_gen.flatten(config)

        self.assertEqual(
            roundtripped,
            default_flat,
            "flatten(unflatten(default_flat)) != default_flat",
        )

    def test_flatten_with_dropped_keys(self):
        """Regression: normalize() drops num_sm_multiplier for non-persistent pid_types.

        flat_spec still has an entry for it (flat_config calls fn() before
        normalize drops the key).  flatten() must not shift later indices
        when a key is present in flat_spec but absent from config.config.
        """
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )

        config_gen = ConfigGeneration(config_spec)

        # Build a config with pid_type="flat" — normalize drops num_sm_multiplier
        config = Config(
            block_sizes=[64],
            num_warps=4,
            num_stages=2,
            pid_type="flat",
        )
        config_spec.normalize(config.config)

        # num_sm_multiplier should NOT be in the config after normalize
        self.assertNotIn("num_sm_multiplier", config.config)

        # flatten must not crash or mis-align indices
        flat = config_gen.flatten(config)
        self.assertEqual(len(flat), len(config_gen.flat_spec))

        # Roundtrip: unflatten should produce a valid config
        restored = config_gen.unflatten(flat)
        self.assertIn("block_sizes", restored.config)
        self.assertEqual(restored.config["block_sizes"], [64])

    def test_flatten_with_empty_list_keys(self):
        """Regression: normalize() can re-add empty-list keys.

        config_spec.normalize() unconditionally writes back
        ``config["range_warp_specializes"] = range_warp_specializes``
        (see config_spec.py normalize(), near the end of the method)
        even when the value is ``[]``.  Because the BlockIdSequence for
        range_warp_specialize may be empty, flat_key_layout() won't
        include it, yet config.config will contain the key.
        flatten() must skip such keys without crashing.
        """
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )

        config_gen = ConfigGeneration(config_spec)
        default_config = config_spec.default_config()

        # Manually add a spurious empty-list key (simulates normalize re-adding it)
        default_config.config["range_warp_specializes"] = []

        flat = config_gen.flatten(default_config)
        self.assertEqual(len(flat), len(config_gen.flat_spec))

    @patch("helion.autotuner.config_spec.supports_maxnreg", return_value=False)
    def test_flatten_unflatten_with_tileir_no_duplicate_keys(self, _mock_maxnreg):
        """TileIR replaces the standard num_warps/num_stages fragments.

        flat_key_layout must contain each key exactly once, and
        flatten/unflatten must roundtrip correctly.
        """
        config_spec = ConfigSpec(backend=TileIRBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )

        config_gen = ConfigGeneration(config_spec)

        # flat_key_layout should contain num_warps and num_stages exactly once
        layout_keys = [key for key, *_ in config_spec.flat_key_layout()]
        self.assertEqual(layout_keys.count("num_warps"), 1)
        self.assertEqual(layout_keys.count("num_stages"), 1)

        # Roundtrip: default_flat -> unflatten -> flatten should be stable
        default_flat = config_gen.default_flat()
        config = config_gen.unflatten(default_flat)
        roundtripped = config_gen.flatten(config)
        self.assertEqual(len(roundtripped), len(default_flat))

        # The tileir-specific keys should be present in the config
        self.assertIn("num_ctas", config.config)
        self.assertIn("occupancy", config.config)

    def test_flatten_multiple_reduction_loops(self):
        """Test that flatten/unflatten handles multiple reduction loops correctly.

        ReductionLoopSpec overrides _flat_config() with custom logic, so this
        verifies each element lands at its own flat index and round-trips cleanly.
        """
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )
        config_spec.reduction_loops.append(ReductionLoopSpec(block_id=1, size_hint=128))
        config_spec.reduction_loops.append(ReductionLoopSpec(block_id=2, size_hint=64))

        config_gen = ConfigGeneration(config_spec)

        # Build a config with explicit non-None reduction_loops values
        config = config_spec.default_config()
        config.config["reduction_loops"] = [32, 16]
        config_spec.normalize(config.config)

        flat = config_gen.flatten(config)
        self.assertEqual(len(flat), len(config_gen.flat_spec))

        # Verify the reduction_loops values land at their respective flat indices
        rl_indices, rl_is_seq = config_gen._key_to_flat_indices["reduction_loops"]
        self.assertTrue(rl_is_seq)
        self.assertEqual(len(rl_indices), 2)
        self.assertEqual(flat[rl_indices[0]], 32)
        self.assertEqual(flat[rl_indices[1]], 16)

        # Roundtrip through unflatten should reproduce the same flat config
        restored = config_gen.unflatten(flat)
        re_flat = config_gen.flatten(restored)
        self.assertEqual(re_flat, flat)

    def test_flatten_persistent_reduction_loop_roundtrip(self):
        """Persistent reductions normalize to None but must round-trip to the flat sentinel."""
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )
        config_spec.reduction_loops.append(ReductionLoopSpec(block_id=1, size_hint=128))

        config_gen = ConfigGeneration(config_spec)
        default_flat = config_gen.default_flat()
        rl_indices, rl_is_seq = config_gen._key_to_flat_indices["reduction_loops"]
        self.assertTrue(rl_is_seq)
        self.assertEqual(len(rl_indices), 1)
        self.assertEqual(default_flat[rl_indices[0]], 128)

        config = config_gen.unflatten(default_flat)
        self.assertEqual(config.config["reduction_loops"], [None])

        roundtripped = config_gen.flatten(config)
        self.assertEqual(roundtripped, default_flat)

    def test_flatten_persistent_reduction_loop_roundtrip_large_rnumel(self):
        """Persistent (None) must round-trip through flatten/unflatten for rnumel>4096.

        Regression guard: the encode sentinel must be the fragment max
        (``.high`` == next_power_of_2(size_hint)) so it decodes back to None for every
        size_hint. The fragment default is capped at max_reduction_loop (4096), which is
        < size_hint when rnumel>4096 and would degrade [None] to a looped chunk. The
        <=4096 cases guard that the fix keeps the already-working path.
        """
        # rnumel>4096: the broken cases (encode default capped at 4096 < hint).
        for size_hint in (8192, 65536, 262144):
            config_spec = ConfigSpec(backend=TritonBackend())
            config_spec.block_sizes.append(
                BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
            )
            config_spec.reduction_loops.append(
                ReductionLoopSpec(block_id=1, size_hint=size_hint)
            )
            config_gen = ConfigGeneration(config_spec)

            config = config_spec.default_config()
            config.config["reduction_loops"] = [None]  # persistent
            config_spec.normalize(config.config)

            flat = config_gen.flatten(config)
            restored = config_gen.unflatten(flat)
            self.assertEqual(
                restored.config["reduction_loops"],
                [None],
                f"persistent must round-trip for rnumel={size_hint} "
                f"(got {restored.config['reduction_loops']})",
            )
            # flatten/unflatten is idempotent at the flat level too.
            self.assertEqual(config_gen.flatten(restored), flat)

        # rnumel<=4096: guard that the fix keeps the already-working path.
        for size_hint in (256, 4096):
            config_spec = ConfigSpec(backend=TritonBackend())
            config_spec.block_sizes.append(
                BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
            )
            config_spec.reduction_loops.append(
                ReductionLoopSpec(block_id=1, size_hint=size_hint)
            )
            config_gen = ConfigGeneration(config_spec)

            config = config_spec.default_config()
            config.config["reduction_loops"] = [None]
            config_spec.normalize(config.config)

            restored = config_gen.unflatten(config_gen.flatten(config))
            self.assertEqual(
                restored.config["reduction_loops"],
                [None],
                f"persistent must still round-trip for rnumel={size_hint}",
            )

    def test_non_power_of_two_reduction_loop_is_cute_only(self):
        triton_spec = ReductionLoopSpec(block_id=1, size_hint=3584)
        with self.assertRaises(InvalidConfig):
            triton_spec._normalize("reduction_loops", 3584)

        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )
        config_spec.reduction_loops.append(
            ReductionLoopSpec(
                block_id=1,
                size_hint=3584,
                allow_non_power_of_two=True,
            )
        )
        config_gen = ConfigGeneration(config_spec)
        config = config_spec.default_config()
        config.config["reduction_loops"] = [3584]
        config_spec.normalize(config.config)

        restored = config_gen.unflatten(config_gen.flatten(config))

        self.assertEqual(restored.config["reduction_loops"], [3584])

    def test_non_power_of_two_cute_num_threads_seed(self):
        spec = NumThreadsSpec(block_id=0, size_hint=7168)
        self.assertEqual(spec._normalize("num_threads", 224), 224)
        fragment = NumThreadsFragment(1024)
        self.assertEqual(fragment.pattern_neighbors(224), [0, 128, 256])
        self.assertEqual(fragment.encode(224), [math.log2(224.0) + 1.0])


class TestCacheMatching(unittest.TestCase):
    """Tests for cache file matching in warm start."""

    def _write_best_config(
        self,
        cache_dir: str,
        filename: str,
        hardware: str,
        spec_key: str,
        source_hash: str,
        config_dict: dict,
        mtime_offset: float = 0,
        config_spec_hash: str = "",
        flat_config: list[object] | None = None,
    ) -> None:
        """Helper to write a fake .best_config file."""
        data: dict[str, object] = {
            "key": {
                "fields": {
                    "hardware": hardware,
                    "specialization_key": spec_key,
                    "kernel_source_hash": source_hash,
                    "config_spec_hash": config_spec_hash,
                }
            },
            "config": json.dumps(config_dict),
        }
        if flat_config is not None:
            data["flat_config"] = json.dumps(flat_config)
        filepath = os.path.join(cache_dir, filename)
        with open(filepath, "w") as f:
            json.dump(data, f)
        if mtime_offset != 0:
            current_time = time.time()
            os.utime(
                filepath, (current_time + mtime_offset, current_time + mtime_offset)
            )

    def test_find_similar_cached_configs_end_to_end(self):
        """End-to-end test for _find_similar_cached_configs."""
        fingerprint = (("block_sizes", 2, 1, 1),)
        fp_hash = hashlib.sha256(repr(fingerprint).encode("utf-8")).hexdigest()

        with tempfile.TemporaryDirectory() as cache_dir:
            self._write_best_config(
                cache_dir,
                "match1.best_config",
                hardware="NVIDIA GeForce RTX 4090",
                spec_key="('tensor_spec',)",
                source_hash="hash1",
                config_dict={"block_sizes": [64, 128], "num_warps": 4},
                mtime_offset=-10,
                config_spec_hash=fp_hash,
                flat_config=[64, 128, 4],
            )

            self._write_best_config(
                cache_dir,
                "match2.best_config",
                hardware="NVIDIA GeForce RTX 4090",
                spec_key="('tensor_spec',)",
                source_hash="hash2",
                config_dict={"block_sizes": [32, 64], "num_warps": 8},
                mtime_offset=0,
                config_spec_hash=fp_hash,
                flat_config=[32, 64, 8],
            )

            self._write_best_config(
                cache_dir,
                "diff_hw.best_config",
                hardware="NVIDIA A100",
                spec_key="('tensor_spec',)",
                source_hash="hash3",
                config_dict={"block_sizes": [128, 256], "num_warps": 4},
                config_spec_hash=fp_hash,
                flat_config=[128, 256, 4],
            )

            self._write_best_config(
                cache_dir,
                "diff_spec.best_config",
                hardware="NVIDIA GeForce RTX 4090",
                spec_key="('different_spec',)",
                source_hash="hash4",
                config_dict={"block_sizes": [16, 32], "num_warps": 2},
                config_spec_hash=fp_hash,
                flat_config=[16, 32, 2],
            )

            mock_search = MagicMock()
            mock_search._skip_cache = False
            mock_search.settings = MagicMock()
            mock_search.settings.autotune_best_available_max_cache_scan = 500
            mock_search._get_current_hardware_and_specialization = MagicMock(
                return_value=("NVIDIA GeForce RTX 4090", "('tensor_spec',)")
            )
            mock_search.config_spec = MagicMock()
            mock_search.config_spec.cache_fingerprint_hash = MagicMock(
                return_value=fp_hash
            )

            with patch(
                "helion.autotuner.local_cache.get_helion_cache_dir",
                return_value=Path(cache_dir),
            ):
                entries = PopulationBasedSearch._find_similar_cached_configs(
                    mock_search, max_configs=10
                )

            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0].config.config["block_sizes"], [32, 64])
            self.assertEqual(entries[1].config.config["block_sizes"], [64, 128])

    def test_find_similar_rejects_old_compiler_seed_policy(self):
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )
        historical_hash = config_spec.structural_fingerprint_hash()
        config_spec.compiler_seed_configs = [Config(block_sizes=[64], num_warps=4)]
        current_hash = config_spec.cache_fingerprint_hash()
        self.assertNotEqual(current_hash, historical_hash)

        with tempfile.TemporaryDirectory() as cache_dir:
            self._write_best_config(
                cache_dir,
                "old-policy.best_config",
                hardware="NVIDIA GeForce RTX 4090",
                spec_key="('tensor_spec',)",
                source_hash="old",
                config_dict={"block_sizes": [32], "num_warps": 8},
                config_spec_hash=historical_hash,
                flat_config=[32, 8],
            )
            self._write_best_config(
                cache_dir,
                "current-policy.best_config",
                hardware="NVIDIA GeForce RTX 4090",
                spec_key="('tensor_spec',)",
                source_hash="current",
                config_dict={"block_sizes": [64], "num_warps": 4},
                config_spec_hash=current_hash,
                flat_config=[64, 4],
            )

            mock_search = MagicMock()
            mock_search._skip_cache = False
            mock_search.settings = MagicMock()
            mock_search.settings.autotune_best_available_max_cache_scan = 500
            mock_search.settings.autotune_search_acf = None
            mock_search._get_current_hardware_and_specialization = MagicMock(
                return_value=("NVIDIA GeForce RTX 4090", "('tensor_spec',)")
            )
            mock_search.config_spec = config_spec

            with patch(
                "helion.autotuner.local_cache.get_helion_cache_dir",
                return_value=Path(cache_dir),
            ):
                entries = PopulationBasedSearch._find_similar_cached_configs(
                    mock_search, max_configs=10
                )

            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].config.config["block_sizes"], [64])

    def test_find_similar_cached_configs_respects_max_configs(self):
        """Test that _find_similar_cached_configs respects max_configs limit."""
        fingerprint = (("block_sizes", 1, 1),)
        fp_hash = hashlib.sha256(repr(fingerprint).encode("utf-8")).hexdigest()

        with tempfile.TemporaryDirectory() as cache_dir:
            for i in range(5):
                self._write_best_config(
                    cache_dir,
                    f"match{i}.best_config",
                    hardware="NVIDIA GeForce RTX 4090",
                    spec_key="('tensor_spec',)",
                    source_hash=f"hash{i}",
                    config_dict={"block_sizes": [32 * (i + 1)], "num_warps": 4},
                    mtime_offset=-i,
                    config_spec_hash=fp_hash,
                    flat_config=[32 * (i + 1), 4],
                )

            mock_search = MagicMock()
            mock_search._skip_cache = False
            mock_search.settings = MagicMock()
            mock_search.settings.autotune_best_available_max_cache_scan = 500
            mock_search._get_current_hardware_and_specialization = MagicMock(
                return_value=("NVIDIA GeForce RTX 4090", "('tensor_spec',)")
            )
            mock_search.config_spec = MagicMock()
            mock_search.config_spec.cache_fingerprint_hash = MagicMock(
                return_value=fp_hash
            )

            with patch(
                "helion.autotuner.local_cache.get_helion_cache_dir",
                return_value=Path(cache_dir),
            ):
                entries = PopulationBasedSearch._find_similar_cached_configs(
                    mock_search, max_configs=2
                )

            self.assertEqual(len(entries), 2)

    def test_cache_matching_with_code_object_in_spec_key(self):
        """End-to-end: cached entry with raw code object repr matches current
        key that has a different memory address for the same function.

        This simulates the matmul-with-activation-lambda scenario where
        put() stores the raw str() of specialization_key (containing
        <code object ...at 0xADDR>) and _find_similar_cached_configs
        must normalize both sides to find the match.
        """
        fingerprint = (("block_sizes", 2, 1, 1),)
        fp_hash = hashlib.sha256(repr(fingerprint).encode("utf-8")).hexdigest()

        # What put() stored: raw str() with a specific memory address
        stored_spec_key = (
            "((torch.float16, 'cuda', (2, 2), False, frozenset()), "
            "(torch.float16, 'cuda', (2, 2), False, frozenset()), "
            "(<code object addmm_epilogue at 0x7e56e22f1a70, "
            'file "/home/user/matmul.py", line 244>, '
            "<class 'float'>, <class 'float'>, "
            "(torch.float16, 'cuda', (2, 2), False, frozenset())))"
        )

        # What the current process computes: same function, different address
        current_raw_spec_key = (
            "((torch.float16, 'cuda', (2, 2), False, frozenset()), "
            "(torch.float16, 'cuda', (2, 2), False, frozenset()), "
            "(<code object addmm_epilogue at 0x7fff98761234, "
            'file "/home/user/matmul.py", line 244>, '
            "<class 'float'>, <class 'float'>, "
            "(torch.float16, 'cuda', (2, 2), False, frozenset())))"
        )
        # _get_current_hardware_and_specialization applies normalization
        current_normalized = _normalize_spec_key_str(current_raw_spec_key)

        with tempfile.TemporaryDirectory() as cache_dir:
            self._write_best_config(
                cache_dir,
                "matmul_activation.best_config",
                hardware="NVIDIA GeForce RTX 5090",
                spec_key=stored_spec_key,
                source_hash="hash1",
                config_dict={"block_sizes": [64, 128], "num_warps": 4},
                config_spec_hash=fp_hash,
                flat_config=[64, 128, 4],
            )

            # Also write a cache entry with different closure values —
            # should NOT match even after stripping the code object
            stored_different_closure = (
                "((torch.float32, 'cuda', (4, 4), False, frozenset()), "
                "(torch.float32, 'cuda', (4, 4), False, frozenset()), "
                "(<code object addmm_epilogue at 0x7e56e22f1a70, "
                'file "/home/user/matmul.py", line 244>, '
                "<class 'int'>, <class 'int'>, "
                "(torch.float32, 'cuda', (4, 4), False, frozenset())))"
            )
            self._write_best_config(
                cache_dir,
                "matmul_different_closure.best_config",
                hardware="NVIDIA GeForce RTX 5090",
                spec_key=stored_different_closure,
                source_hash="hash2",
                config_dict={"block_sizes": [32, 64], "num_warps": 8},
                config_spec_hash=fp_hash,
                flat_config=[32, 64, 8],
            )

            mock_search = MagicMock()
            mock_search._skip_cache = False
            mock_search.settings = MagicMock()
            mock_search.settings.autotune_best_available_max_cache_scan = 500
            mock_search._get_current_hardware_and_specialization = MagicMock(
                return_value=("NVIDIA GeForce RTX 5090", current_normalized)
            )
            mock_search.config_spec = MagicMock()
            mock_search.config_spec.cache_fingerprint_hash = MagicMock(
                return_value=fp_hash
            )

            with patch(
                "helion.autotuner.local_cache.get_helion_cache_dir",
                return_value=Path(cache_dir),
            ):
                entries = PopulationBasedSearch._find_similar_cached_configs(
                    mock_search, max_configs=10
                )

            # Only the matching closure entry should be returned
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].config.config["block_sizes"], [64, 128])

    def test_find_similar_matches_with_specialize_extras(self):
        """FROM_BEST_AVAILABLE matches cache entries when hl.specialize() adds
        extras to the full specialization key.

        The cache stores _base_specialization_key (no extras) but the kernel's
        specialization_key() appends hl.specialize() discoveries.  The lookup
        must use the base key so it matches the stored format.
        """
        fingerprint = (("block_sizes", 2, 1, 1),)
        fp_hash = hashlib.sha256(repr(fingerprint).encode("utf-8")).hexdigest()

        base_spec_key = ("tensor_spec",)
        # Full key has an extra element from hl.specialize(x.size(1))
        full_spec_key = ("tensor_spec", 256)

        with tempfile.TemporaryDirectory() as cache_dir:
            # Cache entry stored with base key (as local_cache.py does)
            self._write_best_config(
                cache_dir,
                "specialize.best_config",
                hardware="NVIDIA GeForce RTX 4090",
                spec_key=str(base_spec_key),
                source_hash="hash1",
                config_dict={"block_sizes": [64, 128], "num_warps": 4},
                config_spec_hash=fp_hash,
                flat_config=[64, 128, 4],
            )

            mock_search = MagicMock()
            mock_search._skip_cache = False
            mock_search.settings = MagicMock()
            mock_search.settings.autotune_best_available_max_cache_scan = 500
            mock_search.args = [torch.tensor([1.0], device=DEVICE)]
            mock_search.config_spec = MagicMock()
            mock_search.config_spec.cache_fingerprint_hash = MagicMock(
                return_value=fp_hash
            )

            # Set up kernel with base key != full key (simulates hl.specialize())
            mock_kernel = MagicMock()
            mock_kernel._base_specialization_key = MagicMock(return_value=base_spec_key)
            mock_kernel.specialization_key = MagicMock(return_value=full_spec_key)
            mock_search.kernel.kernel = mock_kernel

            # Use the REAL _get_current_hardware_and_specialization
            mock_search._get_current_hardware_and_specialization = lambda: (
                PopulationBasedSearch._get_current_hardware_and_specialization(
                    mock_search
                )
            )

            with (
                patch(
                    "helion.autotuner.local_cache.get_helion_cache_dir",
                    return_value=Path(cache_dir),
                ),
                patch(
                    "helion.autotuner.base_search.get_device_name",
                    return_value="NVIDIA GeForce RTX 4090",
                ),
            ):
                entries = PopulationBasedSearch._find_similar_cached_configs(
                    mock_search, max_configs=10
                )

            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].config.config["block_sizes"], [64, 128])

    def test_find_similar_matches_torch_size_in_spec_key(self):
        """FROM_BEST_AVAILABLE matches an entry whose spec key holds a torch.Size.

        put() stores ``str()`` of the raw key, and static-shape tensor args put
        ``torch.Size([...])`` in it.  The lookup must serialize the live key the
        same way: normalizing it as an object tree turned ``torch.Size`` into a
        plain tuple, so no tensor kernel ever matched its own cache entries.
        """
        fingerprint = (("block_sizes", 2, 1, 1),)
        fp_hash = hashlib.sha256(repr(fingerprint).encode("utf-8")).hexdigest()

        # Same shape as _concrete_tensor_key for a static-shape torch.Tensor arg
        base_spec_key = (
            (torch.float16, torch.Size([2, 32, 64]), (2048, 64, 1), frozenset()),
            "cuda",
            False,
        )
        self.assertIn("torch.Size(", str(base_spec_key))

        with tempfile.TemporaryDirectory() as cache_dir:
            self._write_best_config(
                cache_dir,
                "torch_size.best_config",
                hardware="NVIDIA GeForce RTX 4090",
                spec_key=str(base_spec_key),
                source_hash="hash1",
                config_dict={"block_sizes": [64, 128], "num_warps": 4},
                config_spec_hash=fp_hash,
                flat_config=[64, 128, 4],
            )

            mock_search = MagicMock()
            mock_search._skip_cache = False
            mock_search.settings = MagicMock()
            mock_search.settings.autotune_best_available_max_cache_scan = 500
            mock_search.args = [torch.tensor([1.0], device=DEVICE)]
            mock_search.config_spec = MagicMock()
            mock_search.config_spec.cache_fingerprint_hash = MagicMock(
                return_value=fp_hash
            )
            mock_kernel = MagicMock()
            mock_kernel._base_specialization_key = MagicMock(return_value=base_spec_key)
            mock_search.kernel.kernel = mock_kernel

            # Use the REAL _get_current_hardware_and_specialization
            mock_search._get_current_hardware_and_specialization = lambda: (
                PopulationBasedSearch._get_current_hardware_and_specialization(
                    mock_search
                )
            )

            with (
                patch(
                    "helion.autotuner.local_cache.get_helion_cache_dir",
                    return_value=Path(cache_dir),
                ),
                patch(
                    "helion.autotuner.base_search.get_device_name",
                    return_value="NVIDIA GeForce RTX 4090",
                ),
            ):
                entries = PopulationBasedSearch._find_similar_cached_configs(
                    mock_search, max_configs=10
                )

            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].config.config["block_sizes"], [64, 128])

    def test_current_spec_key_is_normalized_str_of_live_key(self):
        """The live key is compared in exactly the form put() stores it: its
        str as it outlives the process (``CacheKeyBase.field_text``)."""

        def epilogue():
            pass

        base_spec_key = (
            (torch.float32, torch.Size([16]), (1,), frozenset()),
            epilogue.__code__,
        )
        mock_search = MagicMock()
        mock_search.args = [torch.tensor([1.0], device=DEVICE)]
        mock_search.kernel.kernel._base_specialization_key = MagicMock(
            return_value=base_spec_key
        )

        with patch("helion.autotuner.base_search.get_device_name", return_value="hw"):
            hardware, current = (
                PopulationBasedSearch._get_current_hardware_and_specialization(
                    mock_search
                )
            )

        self.assertEqual(hardware, "hw")
        self.assertEqual(
            current,
            _normalize_spec_key_str(
                _persistent_key_text(str(base_spec_key), base_spec_key)
            ),
        )
        self.assertEqual(current, _normalize_spec_key_str(str(base_spec_key)))
        self.assertIn("torch.Size([16])", current)
        self.assertIn("<code>", current)
        self.assertNotIn("<code object", current)


def _make_entry_json(
    hardware: str,
    spec_key: str,
    config_dict: dict[str, object],
    config_spec_hash: str,
    flat_config: list[object],
) -> str:
    """Build a .best_config JSON string matching the on-disk format."""
    return json.dumps(
        {
            "key": {
                "fields": {
                    "hardware": hardware,
                    "specialization_key": spec_key,
                    "config_spec_hash": config_spec_hash,
                }
            },
            "config": json.dumps(config_dict),
            "flat_config": json.dumps(flat_config),
        }
    )


class TestRemoteCacheMerging(unittest.TestCase):
    """Tests for _find_similar_cached_configs merging remote entries via RemoteCacheBackend.list()."""

    def _make_mock_search(self, hardware: str, spec_key: str, fp_hash: str):
        mock_search = MagicMock()
        mock_search._skip_cache = False
        mock_search.settings = MagicMock()
        mock_search.settings.autotune_best_available_max_cache_scan = 500
        mock_search.settings.autotune_search_acf = None
        mock_search._get_current_hardware_and_specialization = MagicMock(
            return_value=(hardware, spec_key)
        )
        mock_search.config_spec = MagicMock()
        mock_search.config_spec.cache_fingerprint_hash = MagicMock(return_value=fp_hash)
        return mock_search

    def test_remote_entries_returned_when_local_empty(self):
        """When local has no matches, remote entries seed warm-start."""
        from helion.autotuner.remote_cache import RemoteCacheBackend

        fp_hash = "abc123"
        hardware = "NVIDIA GeForce RTX 4090"
        spec_key = "('tensor_spec',)"

        class StubBackend(RemoteCacheBackend):
            def get(self, key):
                return None

            def put(self, key, data):
                pass

            def list(self, max_results=None):
                return [
                    _make_entry_json(
                        hardware, spec_key, {"block_sizes": [64]}, fp_hash, [64]
                    )
                ]

        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch(
                "helion.autotuner.local_cache.get_helion_cache_dir",
                return_value=Path(cache_dir),
            ),
            patch(
                "helion.autotuner.remote_cache._load_remote_backend_if_configured",
                return_value=StubBackend(),
            ),
        ):
            entries = PopulationBasedSearch._find_similar_cached_configs(
                self._make_mock_search(hardware, spec_key, fp_hash), max_configs=10
            )

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].config.config["block_sizes"], [64])

    def test_remote_dedups_against_local(self):
        """Remote entries duplicating a local match (including nested lists in flat_config) are dropped."""
        from helion.autotuner.remote_cache import RemoteCacheBackend

        fp_hash = "abc123"
        hardware = "NVIDIA GeForce RTX 4090"
        spec_key = "('tensor_spec',)"

        # Nested list inside flat_config — common shape for block_sizes etc.
        # The dedup machinery must not crash with "unhashable type: 'list'".
        flat_a = [[16, 32], 4]
        flat_b = [[64, 128], 8]

        class StubBackend(RemoteCacheBackend):
            def get(self, key):
                return None

            def put(self, key, data):
                pass

            def list(self, max_results=None):
                return [
                    _make_entry_json(
                        hardware, spec_key, {"block_sizes": [16, 32]}, fp_hash, flat_a
                    ),
                    _make_entry_json(
                        hardware, spec_key, {"block_sizes": [64, 128]}, fp_hash, flat_b
                    ),
                ]

        with tempfile.TemporaryDirectory() as cache_dir:
            # Local entry matches flat_a — remote duplicate must be skipped.
            data = {
                "key": {
                    "fields": {
                        "hardware": hardware,
                        "specialization_key": spec_key,
                        "config_spec_hash": fp_hash,
                    }
                },
                "config": json.dumps({"block_sizes": [16, 32]}),
                "flat_config": json.dumps(flat_a),
            }
            with open(os.path.join(cache_dir, "local.best_config"), "w") as f:
                json.dump(data, f)

            with (
                patch(
                    "helion.autotuner.local_cache.get_helion_cache_dir",
                    return_value=Path(cache_dir),
                ),
                patch(
                    "helion.autotuner.remote_cache._load_remote_backend_if_configured",
                    return_value=StubBackend(),
                ),
            ):
                entries = PopulationBasedSearch._find_similar_cached_configs(
                    self._make_mock_search(hardware, spec_key, fp_hash),
                    max_configs=10,
                )

        flats = [e.flat_config for e in entries]
        # Local entry (a) appears first; remote (a) is deduped; remote (b) is kept.
        self.assertEqual(flats, [([16, 32], 4), ([64, 128], 8)])

    def test_remote_entries_filtered_by_hardware(self):
        """Remote entries with non-matching hardware are skipped."""
        from helion.autotuner.remote_cache import RemoteCacheBackend

        fp_hash = "abc123"

        class StubBackend(RemoteCacheBackend):
            def get(self, key):
                return None

            def put(self, key, data):
                pass

            def list(self, max_results=None):
                return [
                    _make_entry_json(
                        "NVIDIA A100", "('s',)", {"block_sizes": [128]}, fp_hash, [128]
                    ),
                ]

        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch(
                "helion.autotuner.local_cache.get_helion_cache_dir",
                return_value=Path(cache_dir),
            ),
            patch(
                "helion.autotuner.remote_cache._load_remote_backend_if_configured",
                return_value=StubBackend(),
            ),
        ):
            entries = PopulationBasedSearch._find_similar_cached_configs(
                self._make_mock_search("NVIDIA GeForce RTX 4090", "('s',)", fp_hash),
                max_configs=10,
            )

        self.assertEqual(entries, [])

    def test_remote_malformed_entries_skipped(self):
        """Malformed remote entries are silently skipped, valid ones still returned."""
        from helion.autotuner.remote_cache import RemoteCacheBackend

        fp_hash = "abc123"
        hardware = "NVIDIA GeForce RTX 4090"
        spec_key = "('s',)"

        class StubBackend(RemoteCacheBackend):
            def get(self, key):
                return None

            def put(self, key, data):
                pass

            def list(self, max_results=None):
                return [
                    "not valid json",
                    json.dumps({"config": "minimal payload, missing key.fields"}),
                    _make_entry_json(
                        hardware, spec_key, {"block_sizes": [16]}, fp_hash, [16]
                    ),
                ]

        with (
            tempfile.TemporaryDirectory() as cache_dir,
            patch(
                "helion.autotuner.local_cache.get_helion_cache_dir",
                return_value=Path(cache_dir),
            ),
            patch(
                "helion.autotuner.remote_cache._load_remote_backend_if_configured",
                return_value=StubBackend(),
            ),
        ):
            entries = PopulationBasedSearch._find_similar_cached_configs(
                self._make_mock_search(hardware, spec_key, fp_hash), max_configs=10
            )

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].config.config["block_sizes"], [16])

    def test_default_list_returns_empty(self):
        """Backends that don't override list() use the empty default — no errors, no entries."""
        from helion.autotuner.remote_cache import RemoteCacheBackend

        class MinimalBackend(RemoteCacheBackend):
            def get(self, key):
                return None

            def put(self, key, data):
                pass

        # The default impl returns an empty tuple; just verify the contract holds.
        self.assertEqual(list(MinimalBackend().list()), [])


class TestIterCacheEntries(unittest.TestCase):
    """Tests for the iter_cache_entries() module-level API in local_cache."""

    def _write_cache_file(
        self,
        cache_dir: str,
        filename: str,
        hardware: str,
        spec_key: str,
        config_dict: dict,
        mtime_offset: float = 0,
    ) -> None:
        data = {
            "key": {
                "fields": {
                    "hardware": hardware,
                    "specialization_key": spec_key,
                }
            },
            "config": json.dumps(config_dict),
        }
        filepath = os.path.join(cache_dir, filename)
        with open(filepath, "w") as f:
            json.dump(data, f)
        if mtime_offset != 0:
            current_time = time.time()
            os.utime(
                filepath, (current_time + mtime_offset, current_time + mtime_offset)
            )

    def test_newest_first_ordering(self):
        """Test that entries are yielded newest first."""
        with tempfile.TemporaryDirectory() as cache_dir:
            self._write_cache_file(
                cache_dir,
                "old.best_config",
                "HW",
                "spec",
                {"block_sizes": [32], "num_warps": 4},
                mtime_offset=-10,
            )
            self._write_cache_file(
                cache_dir,
                "new.best_config",
                "HW",
                "spec",
                {"block_sizes": [64], "num_warps": 4},
                mtime_offset=0,
            )

            entries = list(iter_cache_entries(Path(cache_dir)))
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0].config.config["block_sizes"], [64])
            self.assertEqual(entries[1].config.config["block_sizes"], [32])

    def test_corrupt_json_skipped(self):
        """Test that corrupt files are silently skipped."""
        with tempfile.TemporaryDirectory() as cache_dir:
            # Write a valid file
            self._write_cache_file(
                cache_dir,
                "valid.best_config",
                "HW",
                "spec",
                {"block_sizes": [64], "num_warps": 4},
            )
            # Write a corrupt file
            corrupt_path = os.path.join(cache_dir, "corrupt.best_config")
            Path(corrupt_path).write_text("not valid json {{{")

            entries = list(iter_cache_entries(Path(cache_dir)))
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].hardware, "HW")

    def test_max_scan_limits_results(self):
        """Test that max_scan limits how many files are parsed."""
        with tempfile.TemporaryDirectory() as cache_dir:
            for i in range(5):
                self._write_cache_file(
                    cache_dir,
                    f"entry{i}.best_config",
                    "HW",
                    "spec",
                    {"block_sizes": [32 * (i + 1)], "num_warps": 4},
                    mtime_offset=-i,
                )

            entries = list(iter_cache_entries(Path(cache_dir), max_scan=2))
            self.assertEqual(len(entries), 2)

    def test_holding_parses_only_the_files_with_the_text(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            for size in (32, 64):
                self._write_cache_file(
                    cache_dir,
                    f"{size}.best_config",
                    "HW",
                    f"spec of {size}",
                    {"block_sizes": [size]},
                )
            Path(cache_dir, "corrupt.best_config").write_text("not valid json {{{")
            with self.assertNoLogs("helion.autotuner.local_cache"):
                (entry,) = iter_cache_entries(Path(cache_dir), holding="spec of 64")
            self.assertEqual(entry.config.config["block_sizes"], [64])

    def test_nonexistent_directory(self):
        """Test that a nonexistent directory yields nothing."""
        entries = list(iter_cache_entries(Path("/nonexistent/path")))
        self.assertEqual(len(entries), 0)

    def test_fields_parsed_correctly(self):
        """Test that hardware, specialization_key, and config are correctly parsed."""
        with tempfile.TemporaryDirectory() as cache_dir:
            self._write_cache_file(
                cache_dir,
                "entry.best_config",
                hardware="NVIDIA RTX 5090",
                spec_key="('my_spec',)",
                config_dict={"block_sizes": [128], "num_warps": 8},
            )

            entries = list(iter_cache_entries(Path(cache_dir)))
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].hardware, "NVIDIA RTX 5090")
            self.assertEqual(entries[0].specialization_key, "('my_spec',)")
            self.assertEqual(entries[0].config.config["block_sizes"], [128])
            self.assertEqual(entries[0].config.config["num_warps"], 8)


class TestSpecKeyNormalization(unittest.TestCase):
    """Tests for specialization key normalization via _normalize_spec_key_str()."""

    def test_code_object_repr_stripped(self):
        """Test that code object reprs are stripped from strings."""
        raw = "(<code object <lambda> at 0x7cdd123, file \"foo.py\", line 322>, (torch.float16, 'cuda'))"
        result = _normalize_spec_key_str(raw)

        self.assertNotIn("<code object", result)
        self.assertIn("torch.float16", result)
        self.assertIn("'cuda'", result)

    def test_nested_code_objects_stripped(self):
        """Test that nested code objects in tuples are stripped."""
        raw = "((<code object helper at 0xabc, file \"x.py\", line 10>, 'inner'), 'outer')"
        result = _normalize_spec_key_str(raw)

        self.assertNotIn("<code object", result)
        self.assertIn("'inner'", result)
        self.assertIn("'outer'", result)

    def test_tensor_closure_info_preserved(self):
        """Test that tensor/closure information is preserved."""
        raw = "((torch.float16, 'cuda', (1024,), (1,), frozenset()),)"
        result = _normalize_spec_key_str(raw)

        self.assertEqual(result, raw)

    def test_code_text_is_stripped(self):
        """A code object as a key that outlives the process prints it
        normalizes as its raw repr does."""

        def helper(value):
            return value * 2

        code = helper.__code__
        stored = f"(({_code_text(code)}, ()), 'outer')"
        live = f"(({code!r}, ()), 'outer')"
        self.assertEqual(_normalize_spec_key_str(stored), "((<code>, ()), 'outer')")
        self.assertEqual(_normalize_spec_key_str(stored), _normalize_spec_key_str(live))

    def test_code_digest_reads_contents_not_place(self):
        """The digest of a code object is the same for the same function
        compiled at another line of another file, and differs where the
        function computes something else: a keyword argument binds by its
        parameter's name, which the bytecode does not show."""
        source = "def f(x, a=1, b=2):\n    return x * a + b\n"
        swapped = "def f(x, b=1, a=2):\n    return x * b + a\n"

        def code_of(text: str, filename: str) -> types.CodeType:
            namespace: dict[str, object] = {}
            exec(compile(text, filename, "exec"), namespace)
            function = namespace["f"]
            assert isinstance(function, types.FunctionType)
            return function.__code__

        here = code_of(source, "here.py")
        there = code_of("\n\n" + source, "there.py")
        self.assertNotEqual(here, there)
        self.assertEqual(_code_digest(here), _code_digest(there))
        self.assertEqual(_code_digest(here), _code_digest(here.replace()))
        other = code_of(swapped, "here.py")
        self.assertEqual(other.co_code, here.co_code)
        self.assertNotEqual(_code_digest(other), _code_digest(here))
        constant = code_of(source.replace("a + b", "a + b + 3"), "here.py")
        self.assertNotEqual(_code_digest(constant), _code_digest(here))

    def test_end_to_end_matching(self):
        """Test that a stored cache entry with raw code object repr matches
        a current key computed with a different address."""
        # Simulated stored cache entry (raw str() with address)
        stored = "(<code object <lambda> at 0x7cdd1234abcd, file \"matmul.py\", line 42>, (torch.float16, 'cuda', (1024,), (1,), frozenset()))"
        # Simulated current key (different address)
        current = "(<code object <lambda> at 0x7fff9876fedc, file \"matmul.py\", line 42>, (torch.float16, 'cuda', (1024,), (1,), frozenset()))"

        self.assertEqual(
            _normalize_spec_key_str(stored),
            _normalize_spec_key_str(current),
        )

    def test_put_stores_spec_key_without_addresses(self):
        """put() stores each key field's text as it outlives the process
        (``CacheKeyBase.field_text``): a code object by its name and contents,
        where its repr has its address. A warm start reads it as it reads the
        raw repr of an entry that an earlier version stored."""

        def dummy_fn():
            pass

        code_obj = dummy_fn.__code__

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "test.best_config"

            key = LooseAutotuneCacheKey(
                specialization_key=(code_obj, "tensor_spec"),
                extra_results=(),
                kernel_source_hash="abc123",
                hardware="test_hw",
                runtime_name="1.0",
                backend="triton",
            )

            mock_cache = MagicMock()
            mock_cache.key = key
            mock_cache._get_local_cache_path.return_value = cache_path
            mock_cache.kernel.backend_cache_key.return_value = None
            mock_cache.autotuner.settings = Settings()
            # Make flatten() return a JSON-serializable list
            mock_cache.kernel.config_spec.create_config_generation.return_value.flatten.return_value = [
                64,
                4,
            ]

            LocalAutotuneCache.put(mock_cache, Config(block_sizes=[64], num_warps=4))

            data = json.loads(cache_path.read_text())
            spec_key_str = data["key"]["fields"]["specialization_key"]

            self.assertEqual(spec_key_str, key.field_text("specialization_key"))
            self.assertIn(f"{_code_text(code_obj)}, 'tensor_spec'", spec_key_str)
            self.assertNotIn(" at 0x", spec_key_str)
            self.assertEqual(
                _normalize_spec_key_str(spec_key_str),
                _normalize_spec_key_str(str(key.specialization_key)),
            )

    def test_put_stores_acf_aware_flat_config(self):
        """ACF cache keys and stored flat configs use the same flat layout."""
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )
        acf_files = ["/tmp/helion-test.acf"]
        config = Config(
            block_sizes=[64],
            num_warps=4,
            num_stages=3,
            advanced_controls_file="/tmp/helion-test.acf",
        )
        acf_config_gen = config_spec.create_config_generation(
            advanced_controls_files=acf_files
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "acf.best_config"
            key = LooseAutotuneCacheKey(
                specialization_key=("tensor_spec",),
                extra_results=(),
                kernel_source_hash="abc123",
                hardware="test_hw",
                runtime_name="1.0",
                backend="triton",
                config_spec_hash=config_spec.cache_fingerprint_hash(
                    advanced_controls_files=acf_files
                ),
            )

            mock_cache = MagicMock()
            mock_cache.key = key
            mock_cache._get_local_cache_path.return_value = cache_path
            mock_cache.kernel.config_spec = config_spec
            mock_cache.kernel.backend_cache_key.return_value = None
            mock_cache.autotuner.settings = Settings(autotune_search_acf=acf_files)

            LocalAutotuneCache.put(mock_cache, config)

            data = json.loads(cache_path.read_text())
            stored_flat = json.loads(data["flat_config"])
            expected_flat = acf_config_gen.flatten(config)
            self.assertEqual(stored_flat, expected_flat)
            self.assertEqual(len(stored_flat), len(acf_config_gen.flat_spec))
            entries = list(iter_cache_entries(Path(tmpdir)))
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0].to_mutable_flat_config(), expected_flat)

            roundtripped = acf_config_gen.unflatten(entries[0].to_mutable_flat_config())
            self.assertEqual(
                roundtripped.config["advanced_controls_file"],
                "/tmp/helion-test.acf",
            )
            self.assertEqual(
                data["key"]["fields"]["config_spec_hash"],
                key.config_spec_hash,
            )


class TestStructuralFingerprint(unittest.TestCase):
    """Tests for ConfigSpec.structural_fingerprint()."""

    def test_different_block_sizes_count(self):
        """ConfigSpecs with different block_sizes counts have different fingerprints."""
        spec_2 = ConfigSpec(backend=TritonBackend())
        spec_2.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
        spec_2.block_sizes.append(BlockSizeSpec(block_id=1, size_hint=128))

        spec_3 = ConfigSpec(backend=TritonBackend())
        spec_3.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
        spec_3.block_sizes.append(BlockSizeSpec(block_id=1, size_hint=128))
        spec_3.block_sizes.append(BlockSizeSpec(block_id=2, size_hint=256))

        self.assertNotEqual(
            spec_2.structural_fingerprint(), spec_3.structural_fingerprint()
        )

    def test_same_structure_same_fingerprint(self):
        """ConfigSpecs with same structure have the same fingerprint."""
        spec_a = ConfigSpec(backend=TritonBackend())
        spec_a.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
        spec_a.block_sizes.append(BlockSizeSpec(block_id=1, size_hint=128))

        spec_b = ConfigSpec(backend=TritonBackend())
        spec_b.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=32, min_size=8, max_size=512)
        )
        spec_b.block_sizes.append(
            BlockSizeSpec(block_id=1, size_hint=256, min_size=16, max_size=1024)
        )

        self.assertEqual(
            spec_a.structural_fingerprint(), spec_b.structural_fingerprint()
        )

    def test_cache_fingerprint_tracks_ordered_compiler_configs(self):
        def make_spec() -> ConfigSpec:
            spec = ConfigSpec(backend=TritonBackend())
            spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
            return spec

        seed_a = Config(block_sizes=[64], num_warps=4)
        seed_b = Config(block_sizes=[128], num_warps=8)

        baseline = make_spec()
        baseline.compiler_seed_configs = [seed_a, seed_b]

        changed_value = make_spec()
        changed_value.compiler_seed_configs = [
            Config(block_sizes=[64], num_warps=2),
            seed_b,
        ]

        changed_order = make_spec()
        changed_order.compiler_seed_configs = [seed_b, seed_a]

        changed_default = make_spec()
        changed_default.compiler_seed_configs = [seed_a, seed_b]
        changed_default.compiler_default_config = seed_a

        changed_default_value = make_spec()
        changed_default_value.compiler_seed_configs = [seed_a, seed_b]
        changed_default_value.compiler_default_config = seed_b

        equivalent_key_order = make_spec()
        equivalent_key_order.compiler_seed_configs = [
            Config.from_dict({"num_warps": 4, "block_sizes": [64]}),
            seed_b,
        ]

        specs = (
            changed_value,
            changed_order,
            changed_default,
            changed_default_value,
            equivalent_key_order,
        )
        for spec in specs:
            self.assertEqual(
                baseline.structural_fingerprint(), spec.structural_fingerprint()
            )

        baseline_hash = baseline.cache_fingerprint_hash()
        self.assertNotEqual(baseline_hash, changed_value.cache_fingerprint_hash())
        self.assertNotEqual(baseline_hash, changed_order.cache_fingerprint_hash())
        self.assertNotEqual(baseline_hash, changed_default.cache_fingerprint_hash())
        self.assertNotEqual(
            changed_default.cache_fingerprint_hash(),
            changed_default_value.cache_fingerprint_hash(),
        )
        self.assertEqual(baseline_hash, equivalent_key_order.cache_fingerprint_hash())

        default_only_a = make_spec()
        default_only_a.compiler_default_config = seed_a
        default_only_b = make_spec()
        default_only_b.compiler_default_config = seed_b
        self.assertNotEqual(
            default_only_a.cache_fingerprint_hash(),
            default_only_b.cache_fingerprint_hash(),
        )

    @pytest.mark.cpu_only
    def test_cache_fingerprint_tracks_ordered_lead_seeds(self):
        """The seeds the compiler ranks first are part of its seed policy:
        a winner found under one ranking is not reused under another."""

        def make_spec(*lead: Config) -> ConfigSpec:
            spec = ConfigSpec(backend=TritonBackend())
            spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
            spec.compiler_seed_configs = [seed_a, seed_b]
            spec.autotuner_lead_seeds = list(lead)
            return spec

        seed_a = Config(block_sizes=[64], num_warps=4)
        seed_b = Config(block_sizes=[128], num_warps=8)
        unranked = make_spec()
        hashes = {
            make_spec(*lead).cache_fingerprint_hash()
            for lead in ((), (seed_a,), (seed_b,), (seed_a, seed_b), (seed_b, seed_a))
        }
        self.assertEqual(len(hashes), 5)
        self.assertEqual(
            make_spec(seed_a).cache_fingerprint_hash(),
            make_spec(
                Config.from_dict({"num_warps": 4, "block_sizes": [64]})
            ).cache_fingerprint_hash(),
        )
        # A spec without lead seeds keeps its key, and the old layout's
        # identity (warm-base decoding) does not name them.
        self.assertEqual(
            unranked.cache_fingerprint_hash(),
            unranked._cache_fingerprint_from_structural_hash(
                unranked.structural_fingerprint_hash()
            ),
        )
        self.assertEqual(
            make_spec(seed_b).projected_cache_fingerprint_hash(),
            unranked.projected_cache_fingerprint_hash(),
        )

    def test_cache_fingerprint_without_compiler_configs_is_byte_compatible(self):
        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
        historical_hash = hashlib.sha256(
            repr(spec.structural_fingerprint()).encode("utf-8")
        ).hexdigest()

        self.assertEqual(spec.structural_fingerprint_hash(), historical_hash)
        self.assertEqual(spec.cache_fingerprint_hash(), historical_hash)

        key_kwargs = {
            "specialization_key": ("tensor_spec",),
            "extra_results": (),
            "kernel_source_hash": "source",
            "hardware": "hardware",
            "runtime_name": "runtime",
            "backend": "triton",
        }
        historical_key = LooseAutotuneCacheKey(
            **key_kwargs,
            config_spec_hash=historical_hash,
        )
        current_key = LooseAutotuneCacheKey(
            **key_kwargs,
            config_spec_hash=spec.cache_fingerprint_hash(),
        )
        self.assertEqual(repr(current_key), repr(historical_key))
        self.assertEqual(current_key.stable_hash(), historical_key.stable_hash())

    def test_enum_choices_change_fingerprint(self):
        """Enum search-space changes should invalidate exact-cache entries."""
        spec_a = ConfigSpec(backend=TritonBackend())
        spec_a.user_defined_tunables["mode"] = EnumFragment(("a", "b"))
        spec_a.user_defined_tunables["indexed_mode"] = ListOf(
            EnumFragment((1, 2)), length=2
        )

        spec_b = ConfigSpec(backend=TritonBackend())
        spec_b.user_defined_tunables["mode"] = EnumFragment(("a", "b", "c"))
        spec_b.user_defined_tunables["indexed_mode"] = ListOf(
            EnumFragment((1, 2)), length=2
        )

        spec_c = ConfigSpec(backend=TritonBackend())
        spec_c.user_defined_tunables["mode"] = EnumFragment(("a", "b"))
        spec_c.user_defined_tunables["indexed_mode"] = ListOf(
            EnumFragment((1, 2, 3)), length=2
        )

        self.assertNotEqual(
            spec_a.structural_fingerprint(), spec_b.structural_fingerprint()
        )
        self.assertNotEqual(
            spec_a.structural_fingerprint(), spec_c.structural_fingerprint()
        )

    def test_different_range_fields_count(self):
        """ConfigSpecs with different range field counts have different fingerprints."""
        spec_a = ConfigSpec(backend=TritonBackend())
        spec_a.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
        spec_a.range_unroll_factors.append(RangeUnrollFactorSpec([0]))

        spec_b = ConfigSpec(backend=TritonBackend())
        spec_b.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
        spec_b.range_unroll_factors.append(RangeUnrollFactorSpec([0]))
        spec_b.range_unroll_factors.append(RangeUnrollFactorSpec([1]))

        self.assertNotEqual(
            spec_a.structural_fingerprint(), spec_b.structural_fingerprint()
        )

    def test_loop_orders_block_ids_length(self):
        """Loop orders with different block_ids lengths produce different fingerprints."""
        spec_a = ConfigSpec(backend=TritonBackend())
        spec_a.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
        spec_a.loop_orders.append(LoopOrderSpec([0, 1]))

        spec_b = ConfigSpec(backend=TritonBackend())
        spec_b.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=64))
        spec_b.loop_orders.append(LoopOrderSpec([0, 1, 2]))

        self.assertNotEqual(
            spec_a.structural_fingerprint(), spec_b.structural_fingerprint()
        )


class TestHardwareDetection(unittest.TestCase):
    """Tests for hardware detection from kernel arguments."""

    def test_hardware_detection_direct_tensor(self):
        """Test hardware detection with a direct tensor argument."""
        tensor = torch.zeros(10, device=DEVICE)
        mock_search = MagicMock()
        mock_search.args = [tensor]
        mock_search.kernel = MagicMock()
        mock_search.kernel.kernel = MagicMock()
        mock_search.kernel.kernel.specialization_key = MagicMock(return_value=("spec",))

        hardware, _ = PopulationBasedSearch._get_current_hardware_and_specialization(
            mock_search
        )

        self.assertIsNotNone(hardware)
        self.assertIsInstance(hardware, str)
        self.assertGreater(len(hardware), 0)

    def test_hardware_detection_list_of_tensors(self):
        """Test hardware detection with list[0] tensor (matches cache behavior)."""
        tensor = torch.zeros(10, device=DEVICE)
        mock_search = MagicMock()
        mock_search.args = [[tensor, "other_data"], "scalar_arg"]
        mock_search.kernel = MagicMock()
        mock_search.kernel.kernel = MagicMock()
        mock_search.kernel.kernel.specialization_key = MagicMock(return_value=("spec",))

        hardware, _ = PopulationBasedSearch._get_current_hardware_and_specialization(
            mock_search
        )

        self.assertIsNotNone(hardware)
        self.assertIsInstance(hardware, str)
        self.assertGreater(len(hardware), 0)

    def test_hardware_detection_generic_adapter_no_inner_kernel(self):
        """Test that generic adapters without a .kernel attribute return None spec_key."""
        mock_search = MagicMock()
        mock_search.args = [1, 2, "string"]
        mock_search.kernel = MagicMock(spec=[])  # no .kernel attribute

        hardware, spec_key = (
            PopulationBasedSearch._get_current_hardware_and_specialization(mock_search)
        )

        self.assertIsNone(spec_key)


class TestGenerateBestAvailablePopulation(unittest.TestCase):
    """Tests for _generate_best_available_population_flat orchestration."""

    def _make_config_gen(self):
        """Create a ConfigGeneration with a simple 2-block spec."""
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=1, size_hint=128, min_size=16, max_size=256)
        )
        return ConfigGeneration(config_spec)

    def _make_mock_search(self, config_gen, cached_configs):
        """Create a mock PopulationBasedSearch with the given cached configs.

        cached_configs can be a list of Config objects (auto-wrapped in SavedBestConfig)
        or a list of SavedBestConfig objects.
        """
        entries = []
        for cfg in cached_configs:
            if isinstance(cfg, SavedBestConfig):
                entries.append(cfg)
            else:
                entries.append(
                    SavedBestConfig(
                        hardware="test",
                        specialization_key="test",
                        config=cfg,
                        config_spec_hash="",
                        flat_config=tuple(config_gen.flatten(cfg)),
                    )
                )
        mock_search = MagicMock()
        mock_search.config_gen = config_gen
        mock_search.settings = Settings()
        mock_search.log = MagicMock()
        mock_search.log.debug = MagicMock()
        mock_search.args = ()
        mock_search.kernel = None
        mock_search._autotune_seed_configs = MagicMock(return_value=[])
        mock_search._find_similar_cached_configs = MagicMock(return_value=entries)
        return mock_search

    def test_unique_random_padding_retries_invalid_and_duplicate_configs(self):
        config_gen = self._make_config_gen()
        default_flat = config_gen.default_flat()
        first_flat = config_gen.flatten(
            Config(block_sizes=[32, 64], num_warps=8, num_stages=2)
        )
        second_flat = config_gen.flatten(
            Config(block_sizes=[128, 256], num_warps=2, num_stages=4)
        )
        invalid_flat = [object()]
        original_canonicalize = config_gen.canonicalize_flat

        def canonicalize(flat):
            if flat is invalid_flat:
                raise InvalidConfig("synthetic invalid config")
            return original_canonicalize(flat)

        mock_search = self._make_mock_search(config_gen, cached_configs=[])
        with (
            patch.object(config_gen, "canonicalize_flat", side_effect=canonicalize),
            patch.object(
                config_gen,
                "random_flat",
                side_effect=(
                    default_flat,
                    invalid_flat,
                    first_flat,
                    first_flat,
                    second_flat,
                ),
            ) as random_flat,
        ):
            population = (
                PopulationBasedSearch._pad_initial_population_with_unique_random(
                    mock_search, [default_flat], 3
                )
            )

        configs = [config_gen.unflatten(flat) for flat in population]
        self.assertEqual(len(configs), 3)
        self.assertEqual(len(set(configs)), 3)
        self.assertEqual(random_flat.call_count, 5)
        mock_search.log.assert_called_once_with(
            "Initial population after unique random padding: 3 total"
        )

    def test_unique_random_padding_stops_when_space_is_exhausted(self):
        config_gen = self._make_config_gen()
        default_flat = config_gen.default_flat()
        mock_search = self._make_mock_search(config_gen, cached_configs=[])
        with patch.object(
            config_gen, "random_flat", return_value=default_flat
        ) as random_flat:
            population = (
                PopulationBasedSearch._pad_initial_population_with_unique_random(
                    mock_search, [default_flat], 3
                )
            )

        self.assertEqual(population, [default_flat])
        self.assertEqual(random_flat.call_count, 128)
        self.assertEqual(
            [call.args[0] for call in mock_search.log.call_args_list],
            [
                (
                    "Generated only 1/3 unique valid initial population configs "
                    "after 128 random attempts (0 invalid, 128 duplicate)."
                ),
                "Initial population after unique random padding: 1 total",
            ],
        )

    def test_non_flash_best_available_padding_preserves_raw_random_behavior(self):
        config_gen = self._make_config_gen()
        default_flat = config_gen.default_flat()
        search = PatternSearch.__new__(PatternSearch)
        search.config_gen = config_gen
        search.initial_population_strategy = (
            InitialPopulationStrategy.FROM_BEST_AVAILABLE
        )
        search.best_available_pad_random = True
        search.initial_population = 3
        search._generate_best_available_population_flat = MagicMock(
            return_value=[default_flat]
        )

        with patch.object(
            config_gen, "random_flat", return_value=default_flat
        ) as random_flat:
            population = search._generate_initial_population_flat()

        self.assertEqual(population, [default_flat, default_flat, default_flat])
        self.assertEqual(random_flat.call_count, 2)

    @pytest.mark.cpu_only
    def test_random_pads_leave_out_the_draws_a_backend_declines(self):
        """Every pad of an iterative search's starting points asks
        ``ConfigGenerationExtension.admits_random_initial_flat``; a declined
        draw is not replaced."""
        config_gen = self._make_config_gen()
        default_flat = config_gen.default_flat()
        kept = config_gen.flatten(
            Config(block_sizes=[32, 64], num_warps=8, num_stages=2)
        )
        declined = config_gen.flatten(
            Config(block_sizes=[128, 256], num_warps=2, num_stages=4)
        )
        draws = (declined, kept, declined, declined)
        mock_search = self._make_mock_search(config_gen, cached_configs=[])

        def padded(target, **kwargs):
            with (
                patch.object(
                    config_gen.extension,
                    "admits_random_initial_flat",
                    side_effect=lambda flat: flat is not declined,
                ),
                patch.object(config_gen, "random_flat", side_effect=draws) as draw,
            ):
                population = (
                    PopulationBasedSearch._pad_initial_population_with_unique_random(
                        mock_search, [default_flat], target, **kwargs
                    )
                )
            return [config_gen.unflatten(flat) for flat in population], draw

        # Four slots to fill: the three declined draws leave theirs empty.
        population, draw = padded(5)
        self.assertEqual(
            population, [config_gen.unflatten(flat) for flat in (default_flat, kept)]
        )
        self.assertEqual(draw.call_count, 4)
        self.assertIn(
            "Left 3 initial population slots empty: the backend declines those "
            "random draws.",
            [call.args[0] for call in mock_search.log.call_args_list],
        )
        # The fallback for a population whose seeds all failed keeps them.
        population, draw = padded(3, keep_every_draw=True)
        self.assertEqual(
            population,
            [config_gen.unflatten(flat) for flat in (default_flat, declined, kept)],
        )
        # The best-available pads of pattern search and differential evolution.
        with (
            patch.object(
                config_gen.extension,
                "admits_random_initial_flat",
                side_effect=lambda flat: flat is not declined,
            ),
            patch.object(config_gen, "random_flat", side_effect=draws),
        ):
            self.assertEqual(config_gen.random_initial_flats(4), [kept])

    def test_default_only_when_no_cached(self):
        """Population contains only default config when no cached configs found."""
        config_gen = self._make_config_gen()
        mock_search = self._make_mock_search(config_gen, cached_configs=[])

        result = PopulationBasedSearch._generate_best_available_population_flat(
            mock_search
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0], config_gen.default_flat())

    def test_cached_configs_added(self):
        """Cached configs are added after seed/default configs."""
        config_gen = self._make_config_gen()
        cached = [
            Config(block_sizes=[32, 64], num_warps=8, num_stages=2),
            Config(block_sizes=[128, 256], num_warps=2, num_stages=4),
        ]
        mock_search = self._make_mock_search(config_gen, cached)

        result = PopulationBasedSearch._generate_best_available_population_flat(
            mock_search
        )

        self.assertEqual(len(result), 3)  # 1 default + 2 cached
        self.assertEqual(result[0], config_gen.default_flat())
        # Verify cached values appear in the flat configs
        num_warps_idx = config_gen._key_to_flat_indices["num_warps"][0][0]
        self.assertEqual(result[1][num_warps_idx], 8)
        self.assertEqual(result[2][num_warps_idx], 2)

    def test_compiler_seed_precedes_default(self):
        """Compiler seeds are benchmarked before the raw fragment default.

        This keeps FROM_BEST_AVAILABLE from spending a long time on a slow raw
        default when a backend heuristic has supplied a known fast seed but the
        seed was not promoted to compiler_default_config.
        """
        config_gen = self._make_config_gen()
        seed = Config(block_sizes=[32, 64], num_warps=8, num_stages=2)
        config_gen.config_spec.compiler_seed_configs = [seed]
        mock_search = self._make_mock_search(config_gen, cached_configs=[])

        result = PopulationBasedSearch._generate_best_available_population_flat(
            mock_search
        )

        self.assertEqual(len(result), 2)
        normalized_seed = config_gen.unflatten(config_gen.flatten(seed))
        self.assertEqual(config_gen.unflatten(result[0]), normalized_seed)
        self.assertEqual(result[1], config_gen.default_flat())

    def test_best_available_seed_precedes_default(self):
        """Caller-provided best-available seeds also precede the raw default."""
        config_gen = self._make_config_gen()
        seed = Config(block_sizes=[32, 64], num_warps=8, num_stages=2)
        mock_search = self._make_mock_search(config_gen, cached_configs=[])
        mock_search._best_available_seed_configs = [seed]

        result = PopulationBasedSearch._generate_best_available_population_flat(
            mock_search
        )

        self.assertEqual(len(result), 2)
        normalized_seed = config_gen.unflatten(config_gen.flatten(seed))
        self.assertEqual(config_gen.unflatten(result[0]), normalized_seed)
        self.assertEqual(result[1], config_gen.default_flat())

    def test_best_available_seed_that_does_not_transfer_is_skipped(self):
        """A caller-provided seed whose transfer raises InvalidConfig is
        logged and skipped, as a compiler or user seed is; the seed beside
        it and the default stay."""
        config_gen = self._make_config_gen()
        rejected = Config(block_sizes=[16, 32], num_warps=4, num_stages=3)
        seed = Config(block_sizes=[32, 64], num_warps=8, num_stages=2)
        mock_search = self._make_mock_search(config_gen, cached_configs=[])
        mock_search._best_available_seed_configs = [rejected, seed]
        mock_search.untimed_best_available_seeds = []
        # The seed flattens; it is the flat config's way back that raises.
        rejected_flat = config_gen.flatten(rejected)
        unflatten = config_gen.unflatten

        def unflatten_or_reject(flat: list[object]) -> Config:
            if flat == rejected_flat:
                raise InvalidConfig("num_stages must be in [1, 2], got 3")
            return unflatten(flat)

        with patch.object(config_gen, "unflatten", side_effect=unflatten_or_reject):
            result = PopulationBasedSearch._generate_best_available_population_flat(
                mock_search
            )

        self.assertEqual(len(result), 2)
        self.assertEqual(
            config_gen.unflatten(result[0]),
            config_gen.unflatten(config_gen.flatten(seed)),
        )
        self.assertEqual(result[1], config_gen.default_flat())
        # The search says which seed it did not time: the one it started
        # without, and not the one that transferred as it is.
        self.assertEqual(len(mock_search.untimed_best_available_seeds), 1)
        self.assertIs(mock_search.untimed_best_available_seeds[0], rejected)
        mock_search.log.assert_any_call(
            "Failed to transfer explicit seed config: "
            "num_stages must be in [1, 2], got 3"
        )

    def test_best_available_seed_that_transfers_changed_is_recorded(self):
        """A seed counts as timed only where the transferred config has every
        option the seed names, with the same value by the identity configs
        are told apart by: a bool is no int, the sign of a zero counts, and
        an option named as None is not an option left out."""
        config_gen = self._make_config_gen()
        base: dict[str, object] = {
            "block_sizes": [32, 64],
            "num_warps": 8,
            "num_stages": 2,
        }
        cases: list[tuple[dict[str, object], dict[str, object], bool]] = [
            ({"flag": True}, {"flag": True}, False),
            ({"flag": True}, {"flag": 1}, True),
            ({"scale": -0.0}, {"scale": 0.0}, True),
            ({"choice": None}, {}, True),
        ]
        seeds = [Config(**base, **named) for named, _, _ in cases]
        transferred = [Config(**base, **back) for _, back, _ in cases]
        mock_search = self._make_mock_search(config_gen, cached_configs=[])
        mock_search._best_available_seed_configs = seeds
        mock_search.untimed_best_available_seeds = []
        flatten = config_gen.flatten
        unflatten = config_gen.unflatten

        def flatten_seed(config: Config) -> list[object]:
            for index, seed in enumerate(seeds):
                if config is seed:
                    return [f"seed {index}"]
            return flatten(config)

        def unflatten_seed(flat: list[object]) -> Config:
            if len(flat) == 1 and isinstance(flat[0], str):
                return transferred[int(flat[0].removeprefix("seed "))]
            return unflatten(flat)

        with (
            patch.object(config_gen, "flatten", side_effect=flatten_seed),
            patch.object(config_gen, "unflatten", side_effect=unflatten_seed),
        ):
            PopulationBasedSearch._generate_best_available_population_flat(mock_search)

        untimed = mock_search.untimed_best_available_seeds
        self.assertEqual(
            [any(config is seed for config in untimed) for seed in seeds],
            [recorded for _, _, recorded in cases],
        )

    @pytest.mark.cpu_only
    def test_a_seed_is_read_under_the_overrides(self):
        spec = self._make_config_gen().config_spec
        spec.grid_block_ids = [0]
        spec.range_unroll_factors.append(RangeUnrollFactorSpec([0]))
        spec.l2_groupings.append(L2GroupingSpec([0]))
        spec.l2_groupings.append(L2GroupingSpec([1]))
        spec.enable_cross_loop_pipeline()
        blocks = {"block_sizes": [32, 64]}
        persistent = {**blocks, "pid_type": "persistent_blocked"}
        static = {"cross_loop_schedule": "static_pipeline"}
        for overrides, seed, row in (
            # ``normalize`` refuses a seed without block sizes.
            (blocks, {"l2_grouping": 4}, {"l2_groupings": [4, 1]}),
            (blocks, {"l2_groupings": [4]}, {"l2_groupings": [4, 1]}),
            (blocks, static, {"cross_loop_pipeline": "static"}),
            # A flat launch has no such options.
            (persistent, {"num_sm_multiplier": 4}, {"num_sm_multiplier": 4}),
            (
                persistent,
                {**blocks, "range_unroll_factors": [2], "num_sm_multiplier": None},
                {"range_unroll_factors": [2]},
            ),
            # The override decides, by whichever name either of them uses.
            (
                {**blocks, "l2_groupings": [2, 1]},
                {"l2_grouping": 4, **static},
                {"l2_groupings": [2, 1], "cross_loop_pipeline": "static"},
            ),
            (
                {**blocks, "l2_grouping": 2},
                {"l2_groupings": [4, 1], **static},
                {"l2_groupings": [2, 1], "cross_loop_pipeline": "static"},
            ),
            ({**blocks, **static}, {}, {"cross_loop_pipeline": "static"}),
        ):
            with self.subTest(overrides=overrides, seed=seed):
                config_gen = ConfigGeneration(spec, overrides=overrides)
                pair = config_gen.transfer_seed(Config.from_dict(seed))
                assert pair is not None
                for key, value in {"block_sizes": [32, 64], **row}.items():
                    self.assertEqual(pair[1][key], value)
                self.assertEqual(config_gen.unflatten(pair[0]), pair[1])

    @pytest.mark.cpu_only
    def test_a_search_goes_on_under_an_override_that_no_slot_holds(self):
        # A search draws chunks from 8 up.
        spec = self._make_config_gen().config_spec
        spec.reduction_loops.append(ReductionLoopSpec(block_id=2, size_hint=1024))
        config_gen = ConfigGeneration(spec, overrides={"reduction_loops": [4]})
        pair = config_gen.transfer_seed(Config(block_sizes=[32, 64], num_warps=8))
        assert pair is not None
        row, config = pair
        self.assertEqual((config.reduction_loops, config.num_warps), ([4], 8))
        self.assertEqual(config_gen.unflatten(row), config)
        # The cache saves the winner's row without the overrides.
        self.assertEqual(
            config_gen.unflatten(ConfigGeneration(spec).flatten(config)), config
        )
        moves = config_gen.coordinate_neighbor_projections(row)
        self.assertIn("candidate", [move.outcome for move in moves])
        for move in moves:
            if move.config is not None:
                self.assertEqual(move.config.reduction_loops, [4])

    @pytest.mark.cpu_only
    def test_a_seed_can_have_fewer_loads_than_the_kernel(self):
        spec = self._make_config_gen().config_spec
        spec.epilogue_subtile_candidate_enabled = True
        spec.store_indices = [1]
        spec.indexing = ListOf(spec.indexing.inner, length=2)
        subtile = {"epilogue_subtile": 2}
        short = {"indexing": ["pointer"]}
        config_gen = ConfigGeneration(spec, overrides=subtile)
        pair = config_gen.transfer_seed(Config(block_sizes=[32, 64], **short))
        assert pair is not None
        self.assertEqual(pair[1].indexing, ["pointer", "tensor_descriptor"])
        # An override is taken as it is.
        config_gen = ConfigGeneration(spec, overrides={**subtile, **short})
        with pytest.raises(InvalidConfig, match="no entry for some"):
            config_gen.unflatten(config_gen.default_flat())

    @pytest.mark.cpu_only
    def test_an_external_tunable_only_has_its_name_in_common(self):
        spec = create_user_config_spec(
            {
                "block_size": EnumFragment((16, 32)),
                "block_sizes": EnumFragment((64, 128)),
                "reduction_loops": EnumFragment(((8,), (None,))),
            }
        )
        overrides = {"block_sizes": 128, "reduction_loops": (None,)}
        config_gen = ConfigGeneration(spec, overrides=overrides)
        pair = config_gen.transfer_seed(Config.from_dict({"block_size": 32}))
        assert pair is not None
        self.assertEqual(pair[1].config, {"block_size": 32, **overrides})

    def test_duplicate_configs_deduplicated(self):
        """Duplicate cached configs are discarded."""
        config_gen = self._make_config_gen()
        same_config = Config(block_sizes=[32, 64], num_warps=8, num_stages=2)
        cached = [same_config, Config(block_sizes=[32, 64], num_warps=8, num_stages=2)]
        mock_search = self._make_mock_search(config_gen, cached)

        result = PopulationBasedSearch._generate_best_available_population_flat(
            mock_search
        )

        self.assertEqual(len(result), 2)  # 1 default + 1 unique cached

    def test_default_duplicate_in_cache_deduplicated(self):
        """A cached config identical to default is deduplicated."""
        config_gen = self._make_config_gen()
        default_config = config_gen.config_spec.default_config()
        cached = [default_config]
        mock_search = self._make_mock_search(config_gen, cached)

        result = PopulationBasedSearch._generate_best_available_population_flat(
            mock_search
        )

        self.assertEqual(len(result), 1)  # only default

    def test_failed_transfer_skipped(self):
        """Entries with a corrupt flat_config are skipped without crashing."""
        config_gen = self._make_config_gen()
        good_config = Config(block_sizes=[32, 64], num_warps=8, num_stages=2)

        # Simulate a corrupt flat_config with wrong length (causes unflatten to fail)
        bad_entry = SavedBestConfig(
            hardware="test",
            specialization_key="test",
            config=Config(block_sizes=[32, 64, 128], num_warps=4),
            config_spec_hash="",
            flat_config=(1, 2, 3),  # wrong length
        )
        good_entry = SavedBestConfig(
            hardware="test",
            specialization_key="test",
            config=good_config,
            config_spec_hash="",
            flat_config=tuple(config_gen.flatten(good_config)),
        )

        mock_search = self._make_mock_search(config_gen, [bad_entry, good_entry])

        result = PopulationBasedSearch._generate_best_available_population_flat(
            mock_search
        )

        self.assertEqual(len(result), 2)  # 1 default + 1 good cached


class TestDefaultTheOverridesRuleOut(unittest.TestCase):
    """``autotune_config_overrides`` are written into every config a
    generation decodes, the fragment default included, and the fields around
    them stay as they are: an override can name a value the default's other
    fields do not go with. The default is then no candidate, and a search
    starts from the seeds and samples the spec accepts."""

    REFUSAL = "rows=True needs pool='pooled'"

    def _make_config_gen(self, *, override: bool = True) -> ConfigGeneration:
        """A generation under an override of ``rows`` over a spec that
        accepts it only beside ``pool="pooled"``, as a backend refuses a
        knob without the one it needs. The fragment default has
        ``pool="plain"``; the compiler's seed has the pool. Without the
        override (``override=False``) the default leaves ``rows`` off and is
        valid."""
        config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.block_sizes.append(
            BlockSizeSpec(block_id=0, size_hint=64, min_size=16, max_size=256)
        )
        config_spec.user_defined_tunables["rows"] = EnumFragment((False, True))
        config_spec.user_defined_tunables["pool"] = EnumFragment(("plain", "pooled"))
        config_spec.compiler_seed_configs = [Config(block_sizes=[32], pool="pooled")]
        normalize = config_spec.normalize

        def checked(config, **kwargs):
            normalize(config, **kwargs)
            values = config if isinstance(config, dict) else config.config
            if values.get("rows") and values.get("pool") != "pooled":
                raise InvalidConfig(self.REFUSAL)

        patcher = patch.object(config_spec, "normalize", side_effect=checked)
        patcher.start()
        self.addCleanup(patcher.stop)
        return ConfigGeneration(
            config_spec, overrides={"rows": True} if override else None
        )

    def _start_with_handed_seeds(
        self, config_gen: ConfigGeneration, handed: list[Config], *, multi_shape: bool
    ) -> MagicMock:
        """A search at its best-available start that its caller handed
        ``handed``, as the hybrid hands its second stage the first stage's
        config: over one shape, or with the carrier of a multi-shape
        search for its arguments."""
        search = MagicMock()
        search.config_gen = config_gen
        search.settings = Settings()
        search.args = (
            benchmark_provider._MultiShapeAutotuneArgs(
                cases=((MagicMock(), ()),),
                aggregation="geomean",
                relative_to=None,
                cache_tag=None,
                workload_key=(),
            )
            if multi_shape
            else ()
        )
        search._autotune_seed_configs = MagicMock(return_value=[])
        search._best_available_seed_configs = handed
        search._find_similar_cached_configs = MagicMock(return_value=[])
        search._pinned_finalist_configs = ConfigSet()
        return search

    @pytest.mark.cpu_only
    def test_the_generation_has_no_default_pair(self):
        config_gen = self._make_config_gen()
        with self.assertRaisesRegex(InvalidConfig, self.REFUSAL):
            config_gen.unflatten(config_gen.default_flat())
        lines: list[str] = []

        self.assertIsNone(config_gen.default_flat_config_pair(lines.append))

        self.assertEqual(
            lines,
            [f"Leaving out the default config, which is not valid: {self.REFUSAL}"],
        )
        # without the override the default is the first candidate, as before
        plain = ConfigGeneration(config_gen.config_spec)
        pair = plain.default_flat_config_pair(lines.append)
        assert pair is not None
        self.assertEqual(pair[0], plain.default_flat())
        self.assertEqual(pair[1], plain.unflatten(plain.default_flat()))
        self.assertEqual(len(lines), 1)

    @pytest.mark.cpu_only
    def test_best_available_population_starts_from_the_seeds(self):
        config_gen = self._make_config_gen()
        search = MagicMock()
        search.config_gen = config_gen
        search.settings = Settings()
        search._autotune_seed_configs = MagicMock(return_value=[])
        search._best_available_seed_configs = []
        search._find_similar_cached_configs = MagicMock(return_value=[])
        search._pinned_finalist_configs = ConfigSet()
        search._explicit_finalist_configs = ConfigSet()

        population = PopulationBasedSearch._generate_best_available_population_flat(
            search
        )

        (seed,) = [config for _flat, config in config_gen.seed_flat_config_pairs()]
        self.assertEqual((seed["rows"], seed["pool"]), (True, "pooled"))
        self.assertEqual([config_gen.unflatten(flat) for flat in population], [seed])
        self.assertEqual(list(search._pinned_finalist_configs), [seed])
        self.assertEqual(list(search._explicit_finalist_configs), [])
        self.assertEqual(
            [call.args[0] for call in search.log.call_args_list],
            [
                f"Leaving out the default config, which is not valid: {self.REFUSAL}",
                "Starting with seed/default configs",
                "Seed/default/cache population: 1 total",
            ],
        )

    @pytest.mark.cpu_only
    def test_a_start_with_handed_seeds_leaves_a_refused_default_out(self):
        # A start that its caller handed seeds (the second stage of the
        # LLM-seeded hybrid, handed the first stage's config) skips a handed
        # seed that does not transfer and leaves a refused default out behind
        # the seeds, over one shape as over several.
        for multi_shape in (False, True):
            with self.subTest(multi_shape=multi_shape):
                config_gen = self._make_config_gen()
                (seed,) = [
                    config for _flat, config in config_gen.seed_flat_config_pairs()
                ]
                refused = Config(block_sizes=[64], pool="plain")
                valid = Config(block_sizes=[128], pool="pooled")
                search = self._start_with_handed_seeds(
                    config_gen, [refused, valid], multi_shape=multi_shape
                )

                population = (
                    PopulationBasedSearch._generate_best_available_population_flat(
                        search
                    )
                )

                handed = config_gen.unflatten(config_gen.flatten(valid))
                self.assertEqual((handed["rows"], handed["pool"]), (True, "pooled"))
                self.assertEqual(
                    [config_gen.unflatten(flat) for flat in population],
                    [seed, handed],
                )
                self.assertEqual(list(search._pinned_finalist_configs), [seed, handed])
                self.assertEqual(
                    [call.args[0] for call in search.log.call_args_list],
                    [
                        f"Failed to transfer explicit seed config: {self.REFUSAL}",
                        (
                            "Leaving out the default config, which is not valid: "
                            f"{self.REFUSAL}"
                        ),
                        "Starting with seed/default configs",
                        "Seed/default/cache population: 2 total",
                    ],
                )

    @pytest.mark.cpu_only
    def test_llm_first_round_past_a_refused_default(self):
        # The LLM search's first round is the spec's reference config under
        # the overrides and ``initial_random_configs`` configs of the
        # generation's population, whose leading default gives way to the
        # reference config. A default the spec refuses has no place in that
        # population: the round asks for its own configs alone then, and
        # keeps every one it gets.
        config_gen = self._make_config_gen()
        search = LLMGuidedSearch.__new__(LLMGuidedSearch)
        search.config_spec = config_gen.config_spec
        search.initial_random_configs = 3
        search.log = MagicMock()
        search._dropped_under_overrides = []
        reference = config_gen.config_spec.autotune_reference_config()

        def first_round(
            generation: ConfigGeneration, leading: list, asked: int
        ) -> list[Config]:
            """The round over a population of ``asked`` rows: ``leading``,
            then four configs."""
            configs = [
                Config(block_sizes=[size], rows=True, pool="pooled")
                for size in (32, 16, 128, 256)
            ]
            flats = [*leading, *(generation.flatten(config) for config in configs)]
            search.config_gen = generation
            with patch.object(
                generation, "random_population_flat", return_value=flats[:asked]
            ) as population:
                seeds = search._build_seed_configs()
            population.assert_called_once_with(asked)
            return seeds

        # The overrides are not legal on the reference config either, so it
        # is dropped, and the round is the three configs it asks for.
        self.assertEqual(
            [seed["block_sizes"] for seed in first_round(config_gen, [], 3)],
            [[32], [16], [128]],
        )
        # an override the default goes with: the reference config leads the
        # round under it, and the population leads with the default, which
        # gives way, as before
        accepted = ConfigGeneration(
            config_gen.config_spec, overrides={"pool": "pooled"}
        )
        round_configs = first_round(accepted, [accepted.default_flat()], 4)
        self.assertEqual(round_configs[0], accepted.layer_overrides(reference))
        self.assertEqual(
            [seed["block_sizes"] for seed in round_configs[1:]],
            [[32], [16], [128]],
        )
        # A population that the backend designs (a flash search's) never led
        # with the default: it loses its first row, as before, whether or not
        # the spec refuses the default.
        with patch.object(config_gen.config_spec, "cute_flash_search_enabled", True):
            self.assertEqual(
                [seed["block_sizes"] for seed in first_round(config_gen, [], 4)],
                [[16], [128], [256]],
            )
        # The round's own population (not patched, here) leaves the refused
        # default out without counting it among the configs the search
        # explored: the reference config stood in its place, as before.
        search.config_gen = config_gen
        counted = config_gen.invalid_config_count
        (seed,) = [config for _flat, config in config_gen.seed_flat_config_pairs()]
        self.assertEqual(search._build_seed_configs()[0], seed)
        self.assertEqual(config_gen.invalid_config_count, counted)
        # A backend may decline the draws that pad the seeds, and a declined
        # draw is not replaced: a round of one config is then the seed, as
        # it was when the population led with the default and lost that row
        # alone. (A round that asked for one row more and dropped the last
        # one lost the seed.)
        search.initial_random_configs = 1
        with patch.object(
            config_gen.extension, "admits_random_initial_flat", return_value=False
        ):
            self.assertEqual(search._build_seed_configs(), [seed])
            search.initial_random_configs = 3
            self.assertEqual(search._build_seed_configs(), [seed])
        self.assertEqual(config_gen.invalid_config_count, counted)

    @pytest.mark.cpu_only
    def test_pattern_search_population_starts_from_the_seeds(self):
        config_gen = self._make_config_gen()
        search = PatternSearch.__new__(PatternSearch)
        search.config_gen = config_gen
        search.config_spec = config_gen.config_spec
        search.settings = Settings()
        search.initial_population_strategy = InitialPopulationStrategy.FROM_RANDOM
        search.best_available_pad_random = False
        search.initial_population = 4
        search.log = MagicMock()
        search._pinned_finalist_configs = ConfigSet()
        search._explicit_finalist_configs = ConfigSet()

        population = search._generate_initial_population_flat()

        # the refused default takes none of the population's places: the
        # seed leads it (a sample may still repeat the default's raw values,
        # and is dropped where its member is made)
        self.assertEqual(len(population), 4)
        (seed_flat,) = [flat for flat, _config in config_gen.seed_flat_config_pairs()]
        self.assertEqual(population[0], seed_flat)
        members = [search.make_unbenchmarked(flat) for flat in population]
        configs = [member.config for member in members if member is not None]
        self.assertTrue(configs)
        self.assertTrue(
            all(
                (config["rows"], config["pool"]) == (True, "pooled")
                for config in configs
            )
        )
        (seed,) = [config for _flat, config in config_gen.seed_flat_config_pairs()]
        self.assertIn(seed, configs)
        self.assertEqual(list(search._pinned_finalist_configs), [seed])
        self.assertEqual(list(search._explicit_finalist_configs), [])
        self.assertEqual(
            [call.args[0] for call in search.log.call_args_list],
            [f"Leaving out the default config, which is not valid: {self.REFUSAL}"],
        )
        self.assertEqual(search._search_config_roles(), {seed: "compiler seed"})
        # a population of one is the seed, where the default took the one
        # place and left the search without a member
        self.assertEqual(config_gen.random_population_flat(1), [seed_flat])
        plain = ConfigGeneration(config_gen.config_spec)
        self.assertEqual(plain.random_population_flat(1), [plain.default_flat()])

    @pytest.mark.cpu_only
    def test_a_refused_default_is_counted_once_as_explored(self):
        # The search-space report counts the configs a generation refused
        # (``invalid_config_count``, reported as explored and invalid). The
        # default that a random population leaves out is one of them,
        # counted where the population is built, as it was counted when the
        # population held it and the config or member made of it was
        # dropped. Asking for the default alone (its role, its pin, the
        # best available start) counts nothing.
        config_gen = self._make_config_gen()
        (seed_flat,) = [flat for flat, _config in config_gen.seed_flat_config_pairs()]
        with patch.object(config_gen, "random_flat", return_value=seed_flat):
            self.assertEqual(config_gen.random_population_flat(3), [seed_flat] * 3)
            self.assertEqual(config_gen.invalid_config_count, 1)
            self.assertIsNone(config_gen.default_flat_config_pair())
            self.assertEqual(config_gen.invalid_config_count, 1)
            # (the random search's population of configs)
            self.assertEqual(len(config_gen.random_population(3)), 3)
            self.assertEqual(config_gen.invalid_config_count, 2)
        plain = ConfigGeneration(config_gen.config_spec)
        plain.random_population_flat(3)
        self.assertEqual(plain.invalid_config_count, 0)
        # A population of no size is the default alone, and nothing where
        # the spec refuses it: the search hears why, as for any other size.
        lines: list[str] = []
        self.assertEqual(
            config_gen.random_population_flat(0, log_func=lines.append), []
        )
        self.assertEqual(
            lines,
            [f"Leaving out the default config, which is not valid: {self.REFUSAL}"],
        )
        self.assertEqual(config_gen.invalid_config_count, 3)
        self.assertEqual(plain.random_population_flat(0), [plain.default_flat()])

    @pytest.mark.cpu_only
    def test_a_search_past_such_a_default_returns_a_config_the_spec_accepts(self):
        """The whole search from either start, here the external autotuner's
        pattern search over a callable with its timers patched: it leaves
        the default out with one line of its log and returns a config the
        spec accepts, where it ended in ``InvalidConfig`` before its first
        candidate."""

        def refuse(spec, config, **kwargs):
            values = config if isinstance(config, dict) else config.config
            if values.get("rows") and values.get("pool") != "pooled":
                raise InvalidConfig(self.REFUSAL)

        a = torch.zeros(4)
        # (the best available configs with and without the random padding of
        # the default effort: without it the start is empty here, as the
        # callable has no seed and no cached config, and the search goes on
        # from its random fallback)
        starts = [
            (InitialPopulationStrategy.FROM_RANDOM, True),
            (InitialPopulationStrategy.FROM_BEST_AVAILABLE, True),
            (InitialPopulationStrategy.FROM_BEST_AVAILABLE, False),
        ]
        self.assertEqual(
            {strategy for strategy, _pad in starts}, set(InitialPopulationStrategy)
        )
        for strategy, pad_random in starts:
            with self.subTest(strategy=strategy.name, pad_random=pad_random):
                with (
                    tempfile.TemporaryDirectory() as tmp,
                    patch.object(UserConfigSpec, "normalize", refuse),
                    patch.object(benchmark_provider, "synchronize_device"),
                    patch.object(benchmark_provider, "poison_cached_device_memory"),
                    patch.object(benchmark_provider, "do_bench", return_value=1.25),
                    patch.object(
                        base_search,
                        "interleaved_bench",
                        side_effect=lambda fns, **kwargs: [1.25] * len(fns),
                    ),
                ):
                    best = autotune(
                        tunables={
                            "rows": EnumFragment((False, True)),
                            "pool": EnumFragment(("plain", "pooled")),
                            "unroll": IntegerFragment(1, 4, 1),
                        },
                        compile_fn=lambda config: operator.add,
                        baseline_fn=operator.add,
                        args=(a, a),
                        algorithm="PatternSearch",
                        initial_population_strategy=strategy,
                        best_available_pad_random=pad_random,
                        max_generations=2,
                        # (a sample is refused one time in two; the seed
                        # fixes which of the nine are)
                        initial_population=9,
                        autotune_random_seed=20261128,
                        device=torch.device("cpu"),
                        autotune_config_overrides={"rows": True},
                        autotune_log=os.path.join(tmp, "search"),
                        autotune_progress_bar=False,
                    )
                    log = Path(tmp, "search.log").read_text()
                self.assertEqual((best["rows"], best["pool"]), (True, "pooled"))
                self.assertEqual(
                    log.count(
                        "Leaving out the default config, which is not valid: "
                        f"{self.REFUSAL}"
                    ),
                    1,
                )
                # an empty start says so, where it claimed that none of its 0
                # configs had compiled or run
                self.assertEqual(
                    "The start holds no seed, default or cached config" in log,
                    strategy is InitialPopulationStrategy.FROM_BEST_AVAILABLE
                    and not pad_random,
                )
                self.assertNotIn("None of the 0 seed/default/cache configs", log)


def _scaled(x: torch.Tensor) -> torch.Tensor:
    factor = hl.register_tunable("chosen", PowerOfTwoFragment(1, 4))
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] * factor
    return out


def _shifted(x: torch.Tensor) -> torch.Tensor:
    offset = hl.register_tunable("chosen", IntegerFragment(0, 3))
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + offset
    return out


def _doubled_or_not(x: torch.Tensor) -> torch.Tensor:
    double = hl.register_tunable("chosen", BooleanFragment())
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        if double:
            out[tile] = x[tile] * 2
        else:
            out[tile] = x[tile]
    return out


@pytest.mark.cpu_only
@skipUnlessBackends(["triton", "cute"])
@skipIfRefEagerMark("ref mode compiles no search space")
@pytest.mark.parametrize("search_type", [LFBOTreeSearch, PatternSearch])
@pytest.mark.parametrize(
    "fn,value", [(_scaled, 0), (_scaled, 0.5), (_shifted, 0.5), (_doubled_or_not, 1)]
)
def test_a_search_goes_on_from_a_seed_that_it_would_not_draw(search_type, fn, value):
    timed: list[Config] = []

    def is_the_seed(config: Config) -> bool:
        return repr(config["chosen"]) == repr(value)

    def benchmark_batch(configs: list[Config], **_: object) -> list[BenchmarkResult]:
        # The seed is the fastest, so the search tries its neighbors.
        timed.extend(configs)
        return [
            BenchmarkResult(
                config=config,
                fn=len,
                perf=1.0 if is_the_seed(config) else 2.0,
                status="ok",
                compile_time=0.1,
            )
            for config in configs
        ]

    seed = Config.from_dict({"block_sizes": [32, 32], "chosen": value})
    kernel = helion.kernel(fn, static_shapes=True, autotune_seed_configs=[seed])
    args = (torch.empty(512, 512),)
    with cpu_target():
        search = search_type(
            cpu_bind(kernel, args),
            args,
            initial_population=3,
            copies=1,
            max_generations=1,
        )
        search._autotune_metrics = AutotuneMetrics()
        search.benchmark_provider = MagicMock(batch_first_compile_error=None)
        search.benchmark_provider.take_effective_source_repairs.return_value = None
        with (
            patch.object(search, "benchmark_batch", benchmark_batch),
            patch.object(search, "rebenchmark_population"),
            patch.object(search, "_finalize", lambda: search.best.config),
        ):
            assert is_the_seed(search._autotune())
    assert not all(map(is_the_seed, timed))


if __name__ == "__main__":
    unittest.main()
