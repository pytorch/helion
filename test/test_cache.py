from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from typing import TYPE_CHECKING
from typing import ClassVar
import unittest
from unittest.mock import patch

import pytest
import torch
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.testing._internal.common_utils import parametrize

import helion
from helion import exc
from helion._testing import DEVICE
from helion._testing import EXAMPLES_DIR
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import import_path
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._utils import counters
from helion.autotuner import LocalAutotuneCache
from helion.autotuner import StrictLocalAutotuneCache
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.autotuner.base_cache import AutotuneCacheBase
from helion.autotuner.base_cache import CacheKeyBase
from helion.autotuner.base_cache import LooseAutotuneCacheKey
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.remote_cache import RemoteCacheBackend
import helion.language as hl
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

    from helion._compiler.backend import Backend
    from helion.runtime.kernel import Kernel

_REPO_ROOT = Path(helion.__file__).resolve().parent.parent


def _is_cute() -> bool:
    return _get_backend() == "cute"


def _backend_cache_dir_env() -> str:
    """Env var the active backend uses for its on-disk compile cache."""
    return "CUTE_DSL_CACHE_DIR" if _is_cute() else "TRITON_CACHE_DIR"


def _backend_cache_subdir() -> str:
    """Per-device cache subdirectory the active backend uses under the
    Helion cache root."""
    return "cute" if _is_cute() else "triton"


def _backend_cache_artifact(cache_root: Path, key: str) -> Path:
    """Path of the on-disk artifact named by ``key``.

    Triton stores a directory per key; CuTe stores a ``cute_dsl_<key>.mlir``
    bytecode file (plus a JSON sidecar).
    """
    if _is_cute():
        return cache_root / f"cute_dsl_{key}.mlir"
    return cache_root / key


def _backend_keep_cache_env() -> str:
    """Backend-agnostic env var that disables the ephemeral autotune cache."""
    return "HELION_KEEP_CACHE"


class BasicSearch(BaseSearch):
    def autotune(self, *, skip_cache: bool = False):
        return self.config_spec.default_config()


class MultiConfigSearch(BaseSearch):
    """Compiles two configs (default + random) and returns the default."""

    def autotune(self, *, skip_cache: bool = False):
        default = self.config_spec.default_config()
        config_gen = self.config_spec.create_config_generation()
        other = config_gen.random_config()
        for cfg in (default, other):
            fn = self.kernel.compile_config(cfg, allow_print=False)
            fn(*self.args)
        return default


class MinimizingBasicSearch(BaseSearch):
    """Like BasicSearch but returns a minimized config, simulating the
    finishing phase in PopulationBasedSearch.run_finishing_phase."""

    def autotune(self, *, skip_cache: bool = False):
        config = self.config_spec.default_config()
        # Compile and run the kernel so device_caches is populated
        fn = self.kernel.compile_config(config, allow_print=False)
        fn(*self.args)
        # Return a minimized config (only block_sizes), like run_finishing_phase does
        return config.minimize(self.config_spec)


class CapturingSearch(BaseSearch):
    """Search that captures os.environ during autotuning.

    Overrides _autotune() (not autotune()) so that BaseSearch.autotune()
    runs its full setup including the environment variables that it sets.
    """

    captured_env: ClassVar[dict[str, str | None]] = {}

    def _autotune(self):
        CapturingSearch.captured_env = {
            "TRITON_STORE_BINARY_ONLY": os.environ.get("TRITON_STORE_BINARY_ONLY"),
        }
        return self.config_spec.default_config()


def get_add_kernel():
    kernel = import_path(EXAMPLES_DIR / "add.py").add
    a = torch.randn(16, device=DEVICE, dtype=torch.bfloat16)
    args_a = (a, a)
    b = torch.randn(16, device=DEVICE, dtype=torch.float16)
    args_b = (b, b)
    return kernel, args_a, a + a, args_b, b + b


def get_matmul_kernel():
    kernel = import_path(EXAMPLES_DIR / "matmul.py").matmul
    a = torch.randn(16, 16, device=DEVICE, dtype=torch.bfloat16)
    args_a = (a, a, lambda acc, tile: torch.relu(acc))
    args_b = (a, a, lambda acc, tile: torch.sigmoid(acc))
    return kernel, args_a, torch.relu(a @ a), args_b, torch.sigmoid(a @ a)


def get_welford_kernel():
    kernel = import_path(EXAMPLES_DIR / "welford.py").welford
    eager = import_path(EXAMPLES_DIR / "welford.py").eager_layer_norm

    s, d = 2**10, 2**4
    weight = torch.rand((d,), device=DEVICE, dtype=torch.float32)
    bias = torch.rand((d,), device=DEVICE, dtype=torch.float32)
    x = torch.rand((s, d), device=DEVICE, dtype=torch.float32)
    args_a = (weight, bias, x)
    result_a = eager(*args_a)

    s, d = 2**10, 2**6
    weight = torch.rand((d,), device=DEVICE, dtype=torch.float32)
    bias = torch.rand((d,), device=DEVICE, dtype=torch.float32)
    x = torch.rand((s, d), device=DEVICE, dtype=torch.float32)
    args_b = (weight, bias, x)
    result_b = eager(*args_b)

    return kernel, args_a, result_a, args_b, result_b


def get_list_tensor_kernel():
    """Kernel that takes a list of tensors as input to test list caching.

    This tests that the cache correctly handles list arguments where tensors
    may have different shapes - the cache key should capture all tensor shapes.
    """

    @helion.kernel()
    def list_sum_2(tensors: list[torch.Tensor]) -> torch.Tensor:
        """Sum the first two tensors in the list element-wise."""
        n = tensors[0].size(0)
        out = torch.empty_like(tensors[0])
        for tile in hl.tile(n):
            out[tile] = tensors[0][tile] + tensors[1][tile]
        return out

    # Same shapes - should cache hit
    a1 = torch.randn(16, device=DEVICE, dtype=torch.float32)
    a2 = torch.randn(16, device=DEVICE, dtype=torch.float32)
    args_a = ([a1, a2],)
    result_a = a1 + a2

    # Different shapes - should cache miss
    b1 = torch.randn(32, device=DEVICE, dtype=torch.float32)
    b2 = torch.randn(32, device=DEVICE, dtype=torch.float32)
    args_b = ([b1, b2],)
    result_b = b1 + b2

    return list_sum_2, args_a, result_a, args_b, result_b


def get_list_tensor_different_shapes_kernel():
    """Kernel with list of 2D tensors that have different shapes within the list.

    This tests that the cache key correctly captures all tensor shapes in the list,
    not just the first one.
    """

    @helion.kernel()
    def list_gather_sum_2(
        tensors: list[torch.Tensor], indices: torch.Tensor
    ) -> torch.Tensor:
        """Gather from the first two tensors and sum the results.

        Each tensor in the list must have the same second dimension (D).
        """
        n = indices.size(0)
        d = tensors[0].size(1)
        out = tensors[0].new_zeros([n, d])
        for tile_n in hl.tile(n):
            idx = indices[tile_n]
            out[tile_n, :] = tensors[0][idx, :] + tensors[1][idx, :]
        return out

    # Tensors with same D but different N (number of rows)
    t1 = torch.randn(100, 16, device=DEVICE, dtype=torch.float32)
    t2 = torch.randn(200, 16, device=DEVICE, dtype=torch.float32)
    indices = torch.randint(0, 100, (8,), device=DEVICE)
    args_a = ([t1, t2], indices)
    result_a = t1[indices] + t2[indices]

    # Different table sizes - should cache miss due to different shapes
    t3 = torch.randn(150, 16, device=DEVICE, dtype=torch.float32)
    t4 = torch.randn(250, 16, device=DEVICE, dtype=torch.float32)
    indices_b = torch.randint(0, 150, (16,), device=DEVICE)
    args_b = ([t3, t4], indices_b)
    result_b = t3[indices_b] + t4[indices_b]

    return list_gather_sum_2, args_a, result_a, args_b, result_b


KERNELS = {
    "add": get_add_kernel,
    "matmul": get_matmul_kernel,
    "welford": get_welford_kernel,
    "list_tensor": get_list_tensor_kernel,
    "list_tensor_different_shapes": get_list_tensor_different_shapes_kernel,
}


@onlyBackends(["triton", "cute"])
class TestCache(RefEagerTestDisabled, TestCase):
    def setUp(self) -> None:
        super().setUp()
        cache_dir = self._test_stack.enter_context(tempfile.TemporaryDirectory())
        self._test_stack.enter_context(
            patch.dict(os.environ, {"HELION_CACHE_DIR": cache_dir}, clear=False)
        )
        os.environ.pop(_backend_cache_dir_env(), None)

    def test_warm_start_finds_entry_written_by_put(self):
        """A .best_config written by put() is found by _find_similar_cached_configs.

        Static-shape tensor args put ``torch.Size`` into the specialization key;
        the FROM_BEST_AVAILABLE lookup must serialize the live key the same way
        put() did, or the warm start silently never matches.
        """
        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()

        kernel.reset()
        kernel.settings.autotuner_fn = LocalAutotuneCache[BasicSearch]
        kernel(*args_a)
        self.assertEqual(counters["autotune"]["cache_put"], 1)

        bound = kernel.bind(args_a)
        entries = BasicSearch(bound, args_a)._find_similar_cached_configs(
            max_configs=10
        )

        self.assertEqual(len(entries), 1)
        self.assertIn("torch.Size(", entries[0].specialization_key)
        self.assertEqual(entries[0].config, bound.config_spec.default_config())

    @parametrize(
        "name",
        ("add", "matmul", "welford", "list_tensor", "list_tensor_different_shapes"),
    )
    def test_kernel(self, name):
        kernel, args_a, result_a, args_b, result_b = KERNELS[name]()

        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]
        kernel.settings.autotune_effort = "full"

        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)

        self.assertEqual(counters["autotune"]["cache_miss"], 1)
        self.assertEqual(counters["autotune"]["cache_hit"], 0)
        self.assertEqual(counters["autotune"]["cache_put"], 1)

        kernel.reset()

        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)

        self.assertEqual(counters["autotune"]["cache_miss"], 1)
        self.assertEqual(counters["autotune"]["cache_hit"], 1)
        self.assertEqual(counters["autotune"]["cache_put"], 1)

        kernel.reset()

        result = kernel(*args_b)
        torch.testing.assert_close(result, result_b, rtol=1e-2, atol=5e-2)

        self.assertEqual(counters["autotune"]["cache_miss"], 2)
        self.assertEqual(counters["autotune"]["cache_hit"], 1)
        self.assertEqual(counters["autotune"]["cache_put"], 2)

    def test_key_affects_cache_specialization(self):
        counters["autotune"].clear()
        self.addCleanup(counters["autotune"].clear)

        def shape_key(x: torch.Tensor) -> tuple[int, ...]:
            return tuple(x.size())

        @helion.kernel(
            autotuner_fn=StrictLocalAutotuneCache[BasicSearch],
            key=shape_key,
        )
        def add_one(x: torch.Tensor):
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + 1
            return out

        a = torch.randn(16, device=DEVICE, dtype=torch.float32)
        b = torch.randn(32, device=DEVICE, dtype=torch.float32)

        result_a = add_one(a)
        torch.testing.assert_close(result_a, a + 1)

        self.assertEqual(counters["autotune"]["cache_miss"], 1)
        self.assertEqual(counters["autotune"]["cache_hit"], 0)
        self.assertEqual(counters["autotune"]["cache_put"], 1)

        add_one.reset()

        result_a_again = add_one(a)
        torch.testing.assert_close(result_a_again, a + 1)

        self.assertEqual(counters["autotune"]["cache_miss"], 1)
        self.assertEqual(counters["autotune"]["cache_hit"], 1)
        self.assertEqual(counters["autotune"]["cache_put"], 1)

        add_one.reset()

        result_b = add_one(b)
        torch.testing.assert_close(result_b, b + 1)

        self.assertEqual(counters["autotune"]["cache_miss"], 2)
        self.assertEqual(counters["autotune"]["cache_hit"], 1)
        self.assertEqual(counters["autotune"]["cache_put"], 2)

    def test_assert_cache_hit(self):
        counters["autotune"].clear()
        self.addCleanup(counters["autotune"].clear)

        kernel, args_a, result_a, args_b, result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]
        kernel.settings.autotune_effort = "full"

        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a)
        self.assertEqual(counters["autotune"]["cache_miss"], 1)
        self.assertEqual(counters["autotune"]["cache_hit"], 0)

        kernel.reset()
        with patch.dict(os.environ, {"HELION_ASSERT_CACHE_HIT": "1"}):
            result = kernel(*args_a)
            torch.testing.assert_close(result, result_a)
            self.assertEqual(counters["autotune"]["cache_miss"], 1)
            self.assertEqual(counters["autotune"]["cache_hit"], 1)

        kernel.reset()
        with patch.dict(os.environ, {"HELION_ASSERT_CACHE_HIT": "1"}):
            with self.assertRaises(exc.CacheAssertionError) as cm:
                kernel(*args_b)

            self.assertIn("add", str(cm.exception))
            # cache_miss incremented before error, but cache_put not (autotuning prevented)
            self.assertEqual(counters["autotune"]["cache_miss"], 2)
            self.assertEqual(counters["autotune"]["cache_put"], 1)

    def test_overrides_act_on_a_search_only(self):
        """``autotune_config_overrides`` are not part of the cache identity,
        and a kernel compiles a config read back from the cache as stored."""
        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = LocalAutotuneCache[BasicSearch]
        kernel.settings.autotune_effort = "full"
        self.addCleanup(
            setattr,
            kernel.settings,
            "autotune_config_overrides",
            kernel.settings.autotune_config_overrides,
        )
        bound = kernel.bind(args_a)
        cache = LocalAutotuneCache(BasicSearch(bound, args_a))
        cached = bound.config_spec.default_config()
        cache.put(cached)
        entry = cache._get_local_cache_path().read_text()

        kernel.settings.autotune_config_overrides = {"block_sizes": [1]}
        again = LocalAutotuneCache(BasicSearch(bound, args_a))
        self.assertEqual(again.key, cache.key)
        self.assertEqual(again.get(), cached)
        # What the kernel's autotuner hands back is the object the cache read.
        with patch.object(LocalAutotuneCache, "get", return_value=cached):
            selected = bound.env.backend.autotune(bound, args_a, force=False)
        self.assertIs(selected, cached)
        self.assertEqual(cache._get_local_cache_path().read_text(), entry)

    def test_an_autotuner_may_return_a_plain_dict_under_overrides(self):
        """``set_config`` reads a plain dict of options, so a custom autotuner
        may return one, with ``autotune_config_overrides`` as without."""

        class DictSearch(BaseSearch):
            def autotune(self, *, skip_cache: bool = False):
                return dict(self.config_spec.default_config().config)

        kernel, args_a, result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.settings.autotuner_fn = DictSearch
        kernel.settings.autotune_effort = "full"
        self.addCleanup(
            setattr,
            kernel.settings,
            "autotune_config_overrides",
            kernel.settings.autotune_config_overrides,
        )
        for overrides in ({}, {"block_sizes": [1]}):
            kernel.reset()
            kernel.settings.autotune_config_overrides = overrides
            bound = kernel.bind(args_a)
            selected = bound.autotune(args_a, force=False)
            self.assertIsInstance(selected, dict)
            self.assertEqual(bound._config, bound.config_spec.default_config())
            torch.testing.assert_close(bound(*args_a), result_a, rtol=1e-2, atol=5e-2)

    def test_force_autotune_skips_read_but_writes(self):
        """HELION_FORCE_AUTOTUNE=1 skips the cache read but writes back the result."""
        counters["autotune"].clear()
        self.addCleanup(counters["autotune"].clear)

        kernel, args_a, result_a, args_b, result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]
        kernel.settings.autotune_effort = "full"

        # First call: populates the cache
        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)
        self.assertEqual(counters["autotune"]["cache_miss"], 1)
        self.assertEqual(counters["autotune"]["cache_put"], 1)

        kernel.reset()

        # Second call with force_autotune: should skip the cached entry
        # but still write the new result back
        kernel.settings.force_autotune = True
        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)

        self.assertEqual(counters["autotune"]["cache_hit"], 0)
        self.assertEqual(counters["autotune"]["cache_miss"], 2)
        self.assertEqual(counters["autotune"]["cache_put"], 2)

        kernel.reset()

        # Third call without force_autotune: should hit the cache
        kernel.settings.force_autotune = False
        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)
        self.assertEqual(counters["autotune"]["cache_hit"], 1)
        self.assertEqual(counters["autotune"]["cache_put"], 2)

    def test_skip_cache_skips_read_and_write(self):
        """HELION_SKIP_CACHE=1 skips both reading and writing the cache."""
        counters["autotune"].clear()
        self.addCleanup(counters["autotune"].clear)

        kernel, args_a, result_a, args_b, result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]
        kernel.settings.autotune_effort = "full"

        # First call with SKIP_CACHE: should not write to the cache
        with patch.dict(os.environ, {"HELION_SKIP_CACHE": "1"}):
            result = kernel(*args_a)
            torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)

        self.assertEqual(counters["autotune"]["cache_miss"], 1)
        self.assertEqual(counters["autotune"]["cache_put"], 0)

        kernel.reset()

        # Second call without SKIP_CACHE: should miss (nothing was written)
        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)
        self.assertEqual(counters["autotune"]["cache_miss"], 2)
        self.assertEqual(counters["autotune"]["cache_hit"], 0)
        self.assertEqual(counters["autotune"]["cache_put"], 1)

    def test_backend_cache_key_before_compilation(self):
        """backend_cache_key returns None before the kernel is compiled."""
        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]
        bound = kernel.bind(args_a)
        config = bound.config_spec.default_config()
        self.assertIsNone(bound.backend_cache_key(config))

    def test_backend_cache_key_after_compilation(self):
        """backend_cache_key returns a base32 string after compilation."""
        import re

        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]
        kernel(*args_a)

        bound = kernel.bind(args_a)
        key = bound.backend_cache_key()
        self.assertIsNotNone(key)
        self.assertIsInstance(key, str)
        self.assertGreater(len(key), 0)
        self.assertRegex(key, re.compile(r"^[A-Z2-7]+$"))

    def test_backend_cache_key_stable(self):
        """backend_cache_key returns the same value on repeated calls."""
        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]
        kernel(*args_a)

        bound = kernel.bind(args_a)
        key1 = bound.backend_cache_key()
        key2 = bound.backend_cache_key()
        self.assertIsNotNone(key1)
        self.assertEqual(key1, key2)

    def test_backend_cache_key_explicit_config(self):
        """backend_cache_key returns the same key with implicit, Config, and dict configs."""

        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]
        kernel(*args_a)

        bound = kernel.bind(args_a)
        key_implicit = bound.backend_cache_key()
        config = bound._require_implicit_config()
        key_config = bound.backend_cache_key(config)
        key_dict = bound.backend_cache_key(dict(config))
        self.assertIsNotNone(key_implicit)
        self.assertEqual(key_implicit, key_config)
        self.assertEqual(key_implicit, key_dict)

    def test_backend_cache_key_matches_cache_directory(self):
        """backend_cache_key corresponds to an actual on-disk cache artifact.

        Triton stores a directory per key under ``TRITON_CACHE_DIR``; CuTe
        stores a ``cute_dsl_<key>.mlir`` bytecode file under
        ``CUTE_DSL_CACHE_DIR``.
        """
        import pathlib

        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]
        kernel(*args_a)

        bound = kernel.bind(args_a)
        key = bound.backend_cache_key()
        self.assertIsNotNone(key)

        cache_root = pathlib.Path(os.environ[_backend_cache_dir_env()])
        artifact = _backend_cache_artifact(cache_root, key)
        if _is_cute():
            self.assertTrue(
                artifact.is_file(), f"Expected cache artifact {artifact} to exist"
            )
        else:
            self.assertTrue(
                artifact.is_dir(), f"Expected cache directory {artifact} to exist"
            )

    def test_backend_cache_key_written_to_cache_file(self):
        """backend_cache_key is persisted in the .best_config JSON file.

        Uses MinimizingBasicSearch to simulate the finishing phase that
        returns a minimized config (default values stripped), which is
        what real autotuners do via run_finishing_phase + Config.minimize.
        """
        import json
        import pathlib

        from helion.autotuner.local_cache import get_helion_cache_dir

        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[MinimizingBasicSearch]
        kernel(*args_a)

        # Find the .best_config file written by put()
        cache_root = get_helion_cache_dir()
        best_config_files = list(pathlib.Path(cache_root).glob("*.best_config"))
        self.assertGreater(len(best_config_files), 0, "No .best_config file found")

        data = json.loads(best_config_files[0].read_text())
        self.assertIn("backend_cache_key", data)
        self.assertIsInstance(data["backend_cache_key"], str)
        self.assertGreater(len(data["backend_cache_key"]), 0)

    def test_backend_cache_dir_set_under_helion_cache(self):
        """The backend cache dir env is set under the Helion cache root.

        Triton uses ``TRITON_CACHE_DIR`` (under ``<root>/triton``); CuTe uses
        ``CUTE_DSL_CACHE_DIR`` (under ``<root>/cute``).
        """
        import pathlib

        from helion.autotuner.local_cache import get_helion_cache_dir

        env_name = _backend_cache_dir_env()
        subdir = _backend_cache_subdir()

        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop(env_name, None)
            kernel(*args_a)

            self.assertIn(env_name, os.environ)
            cache_dir = pathlib.Path(os.environ[env_name])
            helion_root = get_helion_cache_dir()
            self.assertTrue(
                cache_dir.is_relative_to(helion_root / subdir),
                f"Expected {cache_dir} to be under {helion_root / subdir}",
            )

    def test_backend_cache_dir_respects_user_override(self):
        """A user-set backend cache dir env is not overwritten by Helion."""
        env_name = _backend_cache_dir_env()

        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]

        with (
            tempfile.TemporaryDirectory() as user_dir,
            patch.dict(os.environ, {env_name: user_dir}),
        ):
            kernel(*args_a)
            self.assertEqual(os.environ[env_name], user_dir)

    def test_cache_key_includes_backend(self):
        """Different backends produce different cache key hashes."""
        from helion.autotuner.base_cache import LooseAutotuneCacheKey

        base_fields = {
            "specialization_key": ("test",),
            "extra_results": (),
            "kernel_source_hash": "abc123",
            "hardware": "NVIDIA B200",
            "runtime_name": "13.0",
        }
        key_triton = LooseAutotuneCacheKey(**base_fields, backend="triton")
        key_tileir = LooseAutotuneCacheKey(**base_fields, backend="tileir")
        key_triton2 = LooseAutotuneCacheKey(**base_fields, backend="triton")

        self.assertNotEqual(key_triton.stable_hash(), key_tileir.stable_hash())
        self.assertEqual(key_triton.stable_hash(), key_triton2.stable_hash())

    def test_store_binary_only_set_during_autotuning(self):
        """TRITON_STORE_BINARY_ONLY is set to '1' during autotuning by default."""
        CapturingSearch.captured_env.clear()
        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[CapturingSearch]

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TRITON_STORE_BINARY_ONLY", None)
            kernel(*args_a)

        self.assertEqual(
            CapturingSearch.captured_env.get("TRITON_STORE_BINARY_ONLY"), "1"
        )

    def test_store_binary_only_respects_user_override(self):
        """User-set TRITON_STORE_BINARY_ONLY is not overwritten during autotuning."""
        CapturingSearch.captured_env.clear()
        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[CapturingSearch]

        with patch.dict(os.environ, {"TRITON_STORE_BINARY_ONLY": "0"}):
            kernel(*args_a)

        self.assertEqual(
            CapturingSearch.captured_env.get("TRITON_STORE_BINARY_ONLY"), "0"
        )

    def test_ephemeral_backend_cache(self):
        """Autotuning with multiple candidates keeps only the winner.

        The candidate compilations write to an ephemeral cache dir that is
        discarded; only the winning config's artifact lands in the real cache.
        Works for both the Triton (TRITON_CACHE_DIR, dir-per-key) and CuTe
        (CUTE_DSL_CACHE_DIR, ``cute_dsl_<key>.mlir`` + sidecar) caches.
        """
        env_name = _backend_cache_dir_env()
        subdir = _backend_cache_subdir()

        kernel, args_a, result_a, _args_b, _result_b = KERNELS["add"]()

        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[BasicSearch]
        with (
            tempfile.TemporaryDirectory() as baseline_tmp,
            patch.dict(os.environ, {"HELION_CACHE_DIR": baseline_tmp}),
        ):
            os.environ.pop(env_name, None)
            kernel(*args_a)
            baseline_cache = Path(baseline_tmp) / subdir / "0"
            baseline_count = len(list(baseline_cache.iterdir()))

        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[MultiConfigSearch]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"HELION_CACHE_DIR": tmp}),
        ):
            os.environ.pop(env_name, None)
            result = kernel(*args_a)
            torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)

            backend_cache = Path(tmp) / subdir / "0"
            self.assertTrue(backend_cache.exists())
            entries = [p for p in backend_cache.iterdir() if not p.name.startswith(".")]
            self.assertEqual(len(entries), baseline_count)

            bound = kernel.bind(args_a)
            cache_key = bound.backend_cache_key()
            self.assertIsNotNone(cache_key)
            self.assertTrue(_backend_cache_artifact(backend_cache, cache_key).exists())

            kernel.reset()
            result2 = kernel(*args_a)
            torch.testing.assert_close(result2, result_a, rtol=1e-2, atol=5e-2)

    def test_keep_backend_cache_disables_ephemeral(self):
        """The keep-cache env (HELION_KEEP_{TRITON,CUTE}_CACHE=1) writes all
        candidates to the real cache instead of an ephemeral one."""
        env_name = _backend_cache_dir_env()
        subdir = _backend_cache_subdir()
        keep_env = _backend_keep_cache_env()

        kernel, args_a, result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[MultiConfigSearch]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {"HELION_CACHE_DIR": tmp, keep_env: "1"},
            ),
        ):
            os.environ.pop(env_name, None)
            result = kernel(*args_a)
            torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)

            backend_cache = Path(tmp) / subdir / "0"
            self.assertEqual(os.environ.get(env_name), str(backend_cache))
            self.assertTrue(backend_cache.exists())
            entries = [p for p in backend_cache.iterdir() if not p.name.startswith(".")]
            self.assertGreaterEqual(len(entries), 2)

    def test_ephemeral_backend_cache_minimized_config(self):
        """Ephemeral cache works when the autotuner returns a minimized config."""
        env_name = _backend_cache_dir_env()
        subdir = _backend_cache_subdir()

        kernel, args_a, result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[MinimizingBasicSearch]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"HELION_CACHE_DIR": tmp}),
        ):
            os.environ.pop(env_name, None)
            result = kernel(*args_a)
            torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)

            backend_cache = Path(tmp) / subdir / "0"
            self.assertTrue(backend_cache.exists())
            entries = [p for p in backend_cache.iterdir() if not p.name.startswith(".")]
            self.assertGreaterEqual(len(entries), 1)

            bound = kernel.bind(args_a)
            cache_key = bound.backend_cache_key()
            self.assertIsNotNone(cache_key)
            self.assertTrue(_backend_cache_artifact(backend_cache, cache_key).exists())

    def test_ephemeral_cache_winner_persisted_at_finalize(self):
        """CuTe finalize re-persists the winner from memory: the artifact lands
        in the real cache dir at autotune time (before any post-autotune
        launch) and the first launch does not recompile."""
        if not _is_cute():
            self.skipTest("cute-only: finalize persists from memory")

        env_name = _backend_cache_dir_env()
        subdir = _backend_cache_subdir()

        kernel, args_a, result_a, _args_b, _result_b = KERNELS["add"]()
        kernel.reset()
        kernel.settings.autotuner_fn = StrictLocalAutotuneCache[MultiConfigSearch]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"HELION_CACHE_DIR": tmp}),
        ):
            os.environ.pop(env_name, None)
            bound = kernel.bind(args_a)
            bound.autotune(args_a)

            cache_key = bound.backend_cache_key()
            self.assertIsNotNone(cache_key)
            backend_cache = Path(tmp) / subdir / "0"
            artifact = _backend_cache_artifact(backend_cache, cache_key)
            self.assertTrue(artifact.is_file())
            sidecar = backend_cache / f"cute_dsl_{cache_key}.json"
            self.assertTrue(sidecar.is_file())
            # Only the winner's artifact pair was persisted.
            entries = [p for p in backend_cache.iterdir() if not p.name.startswith(".")]
            self.assertEqual(len(entries), 2)

            import cutlass.cute as cute

            with patch.object(
                cute,
                "compile",
                side_effect=AssertionError("winner should not recompile"),
            ):
                result = kernel(*args_a)
            torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)

            # Force the disk-reload path: with the in-memory launchers cleared,
            # a successful launch must come from the persisted artifact.
            config = bound._require_implicit_config()
            compiled_fn = bound._compile_cache[config]
            cute_kernel = compiled_fn.__globals__[f"_helion_{bound.kernel.name}"]
            cute_kernel._helion_cute_compiled_launchers.clear()
            with patch.object(
                cute,
                "compile",
                side_effect=AssertionError("reload should hit the persisted artifact"),
            ):
                result = kernel(*args_a)
            torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)


instantiate_parametrized_tests(TestCache)


@contextlib.contextmanager
def _modelled_hardware() -> Iterator[None]:
    """A CUDA device as the autotune cache's key reads it, for a binding on
    CPU under ``cpu_render_target``, whose guard still forbids CUDA work."""
    with (
        patch(
            "helion.autotuner.local_cache.extract_device",
            return_value=torch.device("cuda:0"),
        ),
        patch(
            "helion.autotuner.local_cache.get_device_name",
            return_value="cpu-test-target",
        ),
        patch("torch.cuda.is_available", return_value=True),
    ):
        yield


def _cpu_cache_keys(
    kernel: Kernel, args: tuple[object, ...]
) -> tuple[LooseAutotuneCacheKey, LooseAutotuneCacheKey]:
    """The keys of ``kernel``'s local and strict autotune caches for ``args``,
    bound on CPU."""
    with cpu_render_target():
        bound = kernel.bind(args)
        with _modelled_hardware():
            search = BaseSearch(bound, args)
            return (
                LocalAutotuneCache(search).key,
                StrictLocalAutotuneCache(search).key,
            )


def _matmul_epilogue_entries() -> dict[str, dict[str, object]]:
    """Of the matmul example bound on CPU with its default epilogue, a
    lambda, and with another lambda: the hashes of its local and strict
    autotune cache keys, the text of its specialization key that the entry
    stores, and whether the local cache held an entry for it, which is
    written where it did not. ``test_function_argument_key_outlives_the_process``
    runs this in fresh interpreters."""
    matmul = import_path(EXAMPLES_DIR / "matmul.py").matmul
    x = torch.empty(64, 64)
    epilogues: dict[str, Callable[..., torch.Tensor]] = {
        "default": matmul.normalize_args(x, x)[2],
        "relu": lambda acc, tile: torch.relu(acc),
    }
    entries: dict[str, dict[str, object]] = {}
    for name, epilogue in epilogues.items():
        args = (x, x, epilogue)
        with cpu_render_target():
            bound = matmul.bind(args)
            with _modelled_hardware():
                search = BaseSearch(bound, args)
                local = LocalAutotuneCache(search)
                strict = StrictLocalAutotuneCache(search)
                hit = local.get() is not None
                if not hit:
                    local.put(bound.config_spec.default_config())
        entries[name] = {
            "loose": local.key.stable_hash(),
            "strict": strict.key.stable_hash(),
            "text": local.key.field_text("specialization_key"),
            "hit": hit,
        }
    return entries


@pytest.mark.slow  # starts two fresh interpreters
@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
@skipIfRefEager("builds the autotune cache key of a compiled binding")
def test_function_argument_key_outlives_the_process(tmp_path: Path) -> None:
    """The matmul example with its default epilogue, a lambda, keys its
    autotune cache entries alike in two processes: the local and the strict
    key hash the same in both runs, and the second run reads the entry that
    the first one wrote. Another epilogue keys apart. A function argument
    keys by its code object, whose repr has its address, so every process
    hashed another file name and tuned again."""
    program = (
        "import json\n"
        "from test.test_cache import _matmul_epilogue_entries\n"
        "print(json.dumps(_matmul_epilogue_entries()))\n"
    )
    environment = {**os.environ, "HELION_CACHE_DIR": str(tmp_path)}
    runs = []
    for _ in range(2):
        result = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            text=True,
            cwd=_REPO_ROOT,
            env=environment,
        )
        assert result.returncode == 0, result.stderr
        runs.append(json.loads(result.stdout.splitlines()[-1]))
    first, second = runs
    for name in ("default", "relu"):
        assert first[name]["loose"] == second[name]["loose"], name
        assert first[name]["strict"] == second[name]["strict"], name
        assert first[name]["text"] == second[name]["text"], name
        assert "<code object <lambda>, sha256 " in first[name]["text"], name
        assert " at 0x" not in first[name]["text"], name
        assert (first[name]["hit"], second[name]["hit"]) == (False, True), name
    assert first["default"]["loose"] != first["relu"]["loose"]
    assert first["default"]["strict"] != first["relu"]["strict"]


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
@skipIfRefEager("builds the autotune cache key of a compiled binding")
def test_function_argument_key_is_its_code_contents() -> None:
    """A function argument keys by its code object, which the cache keys
    compare by contents and which prints its address: the hash of a key
    (``stable_hash``) and the text that its entry stores (``field_text``)
    print the code by its name and contents instead. A copy of the matmul
    example's default epilogue at another address keys alike; an epilogue
    with other code, another constant, a cell of another type or another
    default keys apart. A key without such an object hashes its repr, as
    before."""
    matmul = helion.kernel(
        import_path(EXAMPLES_DIR / "matmul.py").matmul.fn,
        static_shapes=True,
        autotune_effort="none",
    )
    x = torch.empty(64, 64)
    default = matmul.normalize_args(x, x)[2]
    copy = types.FunctionType(default.__code__.replace(), default.__globals__)
    assert copy.__code__ is not default.__code__

    def scaled_by(scale: float) -> Callable[..., torch.Tensor]:
        return lambda acc, tile: acc * scale

    epilogues: dict[str, Callable[..., torch.Tensor]] = {
        "default": default,
        "a copy of its code": copy,
        "other code": lambda acc, tile: torch.relu(acc),
        "a constant 2": lambda acc, tile: acc * 2.0,
        "a constant 3": lambda acc, tile: acc * 3.0,
        "a float cell": scaled_by(2.0),
        "an int cell": scaled_by(2),
        "a default 2": lambda acc, tile, scale=2.0: acc * scale,
        "a default 3": lambda acc, tile, scale=3.0: acc * scale,
    }
    keys = {
        name: _cpu_cache_keys(matmul, (x, x, epilogue))
        for name, epilogue in epilogues.items()
    }
    default_keys, copy_keys = keys["default"], keys["a copy of its code"]
    for key, copied in zip(default_keys, copy_keys, strict=True):
        assert repr(key) != repr(copied)
        assert key.stable_hash() == copied.stable_hash()
        text = key.field_text("specialization_key")
        assert text == copied.field_text("specialization_key")
        assert "<code object <lambda>, sha256 " in text
        assert " at 0x" not in text
    for which in range(2):
        hashes = {
            name: pair[which].stable_hash()
            for name, pair in keys.items()
            if name != "a copy of its code"
        }
        assert len(set(hashes.values())) == len(hashes), hashes
    plain = LooseAutotuneCacheKey(
        specialization_key=(torch.float32, torch.Size([4]), ("a", 1.5)),
        extra_results=(),
        kernel_source_hash="abc123",
        hardware="NVIDIA B200",
        runtime_name="13.0",
        backend="triton",
    )
    assert plain.stable_hash() == hashlib.sha256(repr(plain).encode()).hexdigest()


class _HeldEntryCache(AutotuneCacheBase):
    """An autotune cache of one entry, held on the class: a kernel builds a
    cache object for every ``autotune``."""

    entry: ClassVar[helion.Config | None]
    writes: ClassVar[list[helion.Config]]

    def get(self) -> helion.Config | None:
        return self.entry

    def put(self, config: helion.Config) -> None:
        type(self).entry = config
        self.writes.append(config)

    def _get_cache_key(self) -> CacheKeyBase:
        return CacheKeyBase()

    def _list_cache_entries(self) -> list[tuple[str, CacheKeyBase]]:
        return []


@contextlib.contextmanager
def _add_behind_a_cache(
    cached_block_size: int | None,
    refusal: Callable[[], Exception] | None,
    *,
    searched_block_size: int = 16,
    refused_block_sizes: tuple[int, ...] = (8,),
    config_block_size: int | None = None,
    hits_are_search_results: bool = True,
    search_returns: Callable[[helion.Config], object] = lambda config: config,
) -> Iterator[types.SimpleNamespace]:
    """The add example bound on CPU as a kernel that autotunes behind a cache
    whose entry is its default config at ``cached_block_size`` (None: no
    entry) and whose search selects that config at ``searched_block_size``,
    or raises the next of ``ends`` while that list holds one; the search
    hands its config back as ``search_returns`` of it.
    Code generation raises ``refusal()`` for the ``refused_block_sizes``.
    ``config_block_size`` gives the kernel that config as ``config=``."""
    searches: list[bool] = []
    ends: list[BaseException] = []

    class Search(BaseSearch):
        def autotune(self, *, skip_cache: bool = False) -> helion.Config:
            searches.append(skip_cache)
            if ends:
                raise ends.pop(0)
            # pyrefly: ignore[bad-return]
            return search_returns(at(searched_block_size))

    class Cache(_HeldEntryCache):
        entry: ClassVar[helion.Config | None] = None
        writes: ClassVar[list[helion.Config]] = []
        _hits_are_search_results = hits_are_search_results

    kernel = helion.kernel(
        import_path(EXAMPLES_DIR / "add.py").add.fn,
        static_shapes=True,
        autotune_effort="full",
        autotuner_fn=Cache[Search],
    )
    x = torch.empty(64)
    with cpu_render_target():
        bound = kernel.bind((x, x))
        default = bound.config_spec.default_config()

        def at(block_size: int) -> helion.Config:
            return helion.Config(**{**default.config, "block_sizes": [block_size]})

        if cached_block_size is not None:
            Cache.entry = at(cached_block_size)
        if config_block_size is not None:
            kernel.configs = [at(config_block_size)]
        backend = type(bound.env.backend)
        before_codegen = backend.before_codegen

        def refuse(self: Backend, bound_kernel: object, config: helion.Config) -> None:
            if refusal is not None and config.block_sizes[0] in refused_block_sizes:
                raise refusal()
            before_codegen(self, bound_kernel, config)

        with patch.object(backend, "before_codegen", refuse):
            yield types.SimpleNamespace(
                bound=bound,
                args=(x, x),
                cache=Cache,
                searches=searches,
                ends=ends,
                at=at,
            )


def _unsupported() -> Exception:
    return exc.BackendUnsupported(_get_backend(), "a block of 8 (test)")


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
@skipIfRefEager("compiles the config that an autotune cache holds")
def test_a_cached_winner_that_code_generation_refuses_is_tuned_again() -> None:
    """A cached winner that the kernel's code generation refuses
    (``BackendUnsupported``: one that an earlier version stored and this one
    no longer generates) is a hit on every call, and ``BoundKernel.autotune``
    compiled it outside any handler: the kernel raised on every call and was
    never tuned again.  It is a miss: one search, which reads no cache, and
    its winner stored over the entry, which the later calls hit."""
    with _add_behind_a_cache(8, _unsupported) as case:
        for _ in range(3):
            assert case.bound.autotune(case.args, force=False) == case.at(16)
            assert case.bound._config == case.at(16)
        assert case.searches == [True]
        assert case.cache.writes == [case.at(16)]
        assert case.cache.entry == case.at(16)


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
@skipIfRefEager("compiles the config that an autotune cache holds")
def test_a_refusal_that_a_search_answered_starts_no_second_search() -> None:
    """The entry that code generation refuses can still be the cache's
    after the search that it started: the search found no config, its
    winner is refused as well, or the store did not take the winner.  The
    binding remembers how that search ended, so the next calls start no
    other: they raise the refusal, as every call did, or compile the
    winner that the binding compiled from it.  A search that was
    interrupted is no answer."""
    # No config: the search's error, then the refusal.
    with _add_behind_a_cache(8, _unsupported) as case:
        case.ends.append(exc.NoConfigFound())
        with pytest.raises(exc.NoConfigFound):
            case.bound.autotune(case.args, force=False)
        for _ in range(2):
            with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
                case.bound.autotune(case.args, force=False)
        assert case.searches == [True]
        assert case.cache.writes == []
        assert case.cache.entry == case.at(8)
    # A winner that code generation refuses as well: its refusal each time.
    with _add_behind_a_cache(8, _unsupported, searched_block_size=8) as case:
        for _ in range(3):
            with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
                case.bound.autotune(case.args, force=False)
        assert case.searches == [True]
        assert case.cache.writes == [case.at(8)]
    # A winner that is another refused config: the entry is that one now,
    # and its refusal starts no search either.
    with _add_behind_a_cache(8, _unsupported, refused_block_sizes=(8, 16)) as case:
        for _ in range(3):
            with pytest.raises(exc.BackendUnsupported):
                case.bound.autotune(case.args, force=False)
        assert case.searches == [True]
        assert case.cache.writes == [case.at(16)]
        assert case.cache.entry == case.at(16)
    # A store that does not take the winner: the binding compiles it again.
    with _add_behind_a_cache(8, _unsupported) as case:

        def keep(self: _HeldEntryCache, config: helion.Config) -> None:
            self.writes.append(config)

        with patch.object(case.cache, "put", keep):
            for _ in range(3):
                assert case.bound.autotune(case.args, force=False) == case.at(16)
                assert case.bound._config == case.at(16)
        assert case.searches == [True]
        assert case.cache.writes == [case.at(16)]
        assert case.cache.entry == case.at(8)
    # The same where the search hands its winner back as a dict, which the
    # binding compiles as a config of its own.
    with _add_behind_a_cache(
        8, _unsupported, search_returns=lambda config: dict(config.config)
    ) as case:
        with patch.object(case.cache, "put", lambda self, config: None):
            for _ in range(3):
                case.bound.autotune(case.args, force=False)
                assert case.bound._config == case.at(16)
        assert case.searches == [True]
        assert case.cache.entry == case.at(8)
    # An interrupted search: the next call tunes again.
    with _add_behind_a_cache(8, _unsupported) as case:
        case.ends.append(KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            case.bound.autotune(case.args, force=False)
        assert case.bound.autotune(case.args, force=False) == case.at(16)
        assert case.searches == [True, True]
        assert case.cache.entry == case.at(16)


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
@skipIfRefEager("compiles the config that an autotune cache holds")
def test_a_cached_winner_that_compiles_is_used_as_stored() -> None:
    with _add_behind_a_cache(32, _unsupported) as case:
        for _ in range(2):
            assert case.bound.autotune(case.args, force=False) == case.at(32)
        assert case.bound._config == case.at(32)
        assert case.searches == []
        assert case.cache.writes == []


@pytest.mark.cpu_only
@onlyBackends(["triton", "cute"])
@skipIfRefEager("compiles the config that an autotune cache holds")
def test_only_a_cached_winner_that_code_generation_refuses_is_tuned_again() -> None:
    """What ``BoundKernel.autotune`` raised before it still raises, with no
    search behind it: an error of a cached winner's code generation that is
    no ``BackendUnsupported`` (an ``InvalidConfig`` is the backend's to make
    a miss, ``Backend.refuses_cached_config``; another error is a bug), the
    refusal of a config that a search selected or that the application
    wrote, the refusal of a cached winner where the application asserts
    cache hits, and the refusal of what an AOT cache selects, which is no
    search's stored winner."""

    def invalid() -> Exception:
        return exc.InvalidConfig("a block of 8 (test)")

    def bug() -> Exception:
        return RuntimeError("a block of 8 (test)")

    for refusal, raised in (
        (invalid, exc.InvalidConfig),
        (bug, RuntimeError),
    ):
        with _add_behind_a_cache(8, refusal) as case:
            for _ in range(2):
                with pytest.raises(raised, match="a block of 8"):
                    case.bound.autotune(case.args, force=False)
            assert case.searches == []
            assert case.cache.entry == case.at(8)
    # The winner of a search: tuned once, not again.
    with _add_behind_a_cache(None, _unsupported, searched_block_size=8) as case:
        with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
            case.bound.autotune(case.args, force=False)
        assert case.searches == [False]
    # The application's config, beside an entry that compiles.
    with _add_behind_a_cache(32, _unsupported, config_block_size=8) as case:
        with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
            case.bound.autotune(case.args, force=False)
        assert case.searches == []
    with (
        _add_behind_a_cache(8, _unsupported) as case,
        patch.dict(os.environ, {"HELION_ASSERT_CACHE_HIT": "1"}),
    ):
        with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
            case.bound.autotune(case.args, force=False)
        assert case.searches == []
        assert case.cache.entry == case.at(8)
    # A distributed kernel: its ranks would have to agree on the search.
    with _add_behind_a_cache(8, _unsupported) as case:
        with (
            patch.object(case.bound.env, "process_group_name", "ranks"),
            pytest.raises(exc.BackendUnsupported, match="a block of 8"),
        ):
            case.bound.autotune(case.args, force=False)
        assert case.searches == []
        assert case.cache.entry == case.at(8)
    # An autotuner that reads the entry and hands back a config of its own.
    with _add_behind_a_cache(8, _unsupported) as case:
        read = case.cache.autotune

        def own(self: _HeldEntryCache, *, skip_cache: bool = False) -> helion.Config:
            return helion.Config(**read(self, skip_cache=skip_cache).config)

        with (
            patch.object(case.cache, "autotune", own),
            pytest.raises(exc.BackendUnsupported, match="a block of 8"),
        ):
            case.bound.autotune(case.args, force=False)
        assert case.searches == []
    # An autotuner that reads its cache where the call says to skip it: the
    # refusal of what it hands the search's call, and no call behind that.
    with _add_behind_a_cache(8, _unsupported) as case:
        read = case.cache.autotune
        reads: list[bool] = []

        def unskipped(
            self: _HeldEntryCache, *, skip_cache: bool = False
        ) -> helion.Config:
            reads.append(skip_cache)
            return read(self, skip_cache=False)

        with patch.object(case.cache, "autotune", unskipped):
            for _ in range(2):
                with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
                    case.bound.autotune(case.args, force=False)
        assert reads == [False, True, False]
        assert case.searches == []
    # The same under the setting that forces every call: one read.
    with _add_behind_a_cache(8, _unsupported) as case:
        read = case.cache.autotune
        reads = []
        with (
            patch.object(case.cache, "autotune", unskipped),
            patch.object(case.bound.settings, "force_autotune", True),
            pytest.raises(exc.BackendUnsupported, match="a block of 8"),
        ):
            case.bound.autotune(case.args, force=False)
        assert reads == [True]
        assert case.searches == []
    assert not AOTAutotuneCache._hits_are_search_results
    with _add_behind_a_cache(8, _unsupported, hits_are_search_results=False) as case:
        with pytest.raises(exc.BackendUnsupported, match="a block of 8"):
            case.bound.autotune(case.args, force=False)
        assert case.searches == []


class InMemoryBackend(RemoteCacheBackend):
    """Trivial in-memory RemoteCacheBackend for testing."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def put(self, key: str, data: str) -> None:
        self.store[key] = data


class FailingBackend(RemoteCacheBackend):
    """Backend that raises on every operation."""

    def get(self, key: str) -> str | None:
        raise ConnectionError("simulated failure")

    def put(self, key: str, data: str) -> None:
        raise ConnectionError("simulated failure")


@onlyBackends(["triton", "cute"])
class TestRemoteCache(RefEagerTestDisabled, TestCase):
    def setUp(self) -> None:
        super().setUp()
        cache_dir = self._test_stack.enter_context(tempfile.TemporaryDirectory())
        self._test_stack.enter_context(
            patch.dict(os.environ, {"HELION_CACHE_DIR": cache_dir}, clear=False)
        )
        os.environ.pop(_backend_cache_dir_env(), None)

    def _make_remote_cache_fn(self, backend):
        from helion.autotuner.remote_cache import RemoteAutotuneCache

        def autotuner_fn(bound_kernel, args, **kwargs):
            search = BasicSearch(bound_kernel, args)
            with patch(
                "helion.autotuner.remote_cache._load_remote_backend",
                return_value=backend,
            ):
                return RemoteAutotuneCache(search)

        return autotuner_fn

    def test_remote_write_through_and_read_through(self):
        """Remote backend receives put on miss, and get returns hit on second run."""
        backend = InMemoryBackend()
        kernel, args_a, result_a, _args_b, _result_b = KERNELS["add"]()

        kernel.reset()
        kernel.settings.autotuner_fn = self._make_remote_cache_fn(backend)

        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)
        self.assertEqual(len(backend.store), 1)
        self.assertEqual(counters["autotune"]["cache_miss"], 1)
        self.assertEqual(counters["autotune"]["cache_put"], 1)

        kernel.reset()

        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)
        self.assertEqual(counters["autotune"]["cache_hit"], 1)

    def test_remote_failure_falls_back_to_local(self):
        """When remote backend fails, local cache is used as fallback."""
        backend = FailingBackend()
        kernel, args_a, result_a, _args_b, _result_b = KERNELS["add"]()

        kernel.reset()
        kernel.settings.autotuner_fn = self._make_remote_cache_fn(backend)

        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)
        self.assertEqual(counters["autotune"]["cache_miss"], 1)
        self.assertEqual(counters["autotune"]["cache_put"], 1)

        kernel.reset()

        result = kernel(*args_a)
        torch.testing.assert_close(result, result_a, rtol=1e-2, atol=5e-2)
        self.assertEqual(counters["autotune"]["cache_hit"], 1)

    def test_load_remote_backend_from_env(self):
        """HELION_REMOTE_CACHE_BACKEND loads the backend class via import path."""
        from helion.autotuner.remote_cache import _load_remote_backend

        with patch.dict(
            os.environ,
            {"HELION_REMOTE_CACHE_BACKEND": "test.test_cache.InMemoryBackend"},
        ):
            backend = _load_remote_backend()
            self.assertIsInstance(backend, InMemoryBackend)

    def test_remote_hit_materializes_locally(self):
        """A remote cache hit writes through to the local disk cache."""
        backend = InMemoryBackend()
        kernel, args_a, result_a, _args_b, _result_b = KERNELS["add"]()

        kernel.reset()
        kernel.settings.autotuner_fn = self._make_remote_cache_fn(backend)

        kernel(*args_a)
        self.assertEqual(counters["autotune"]["cache_miss"], 1)

        kernel.reset()

        kernel(*args_a)
        self.assertEqual(counters["autotune"]["cache_hit"], 1)

        kernel.reset()
        kernel.settings.autotuner_fn = LocalAutotuneCache[BasicSearch]

        kernel(*args_a)
        self.assertEqual(counters["autotune"]["cache_hit"], 2)

    def test_remote_put_payload_is_parseable(self):
        """Bytes RemoteAutotuneCache.put sends are parseable by parse_cache_entry.

        Guards against drift between LocalAutotuneCache.put's on-disk shape and
        the format that warm-start consumers (_find_similar_cached_configs) expect.
        """
        from helion.autotuner.local_cache import parse_cache_entry

        backend = InMemoryBackend()
        kernel, args_a, _result_a, _args_b, _result_b = KERNELS["add"]()

        kernel.reset()
        kernel.settings.autotuner_fn = self._make_remote_cache_fn(backend)
        kernel(*args_a)

        self.assertEqual(len(backend.store), 1)
        (raw,) = backend.store.values()
        entry = parse_cache_entry(raw)
        self.assertNotEqual(entry.hardware, "")
        self.assertNotEqual(entry.specialization_key, "")
        self.assertNotEqual(entry.config_spec_hash, "")
        self.assertIsNotNone(entry.flat_config)


if __name__ == "__main__":
    unittest.main()
