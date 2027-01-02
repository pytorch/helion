"""
Tests for AOT Autotuning Framework
==================================

Tests for the collect/measure/evaluate workflow.
"""

from __future__ import annotations

import ast
import builtins
from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import csv
from dataclasses import dataclass
import enum
from functools import partial
import importlib.util
import inspect
import json
import os
from pathlib import Path
import py_compile
import runpy
import stat
import struct
import subprocess
import sys
import threading
import time
from types import ModuleType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import NamedTuple
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import helion
from helion import exc
from helion._compat import supports_torch_compile_fusion
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler._dynamo.config_digest import CONFIGS_AND_SETTINGS
from helion._compiler._dynamo.config_digest import captured_selection
from helion._compiler._dynamo.config_digest import configs_and_settings
from helion._compiler._dynamo.config_digest import is_for_one_compile
from helion._compiler._dynamo.variables import infer_output_spec
from helion._compiler.autotuner_heuristics.common import matches_hardware
from helion._compiler.backend_registry import get_backend
from helion._compiler.cute.autotune.config_keys import GRID_INIT_KEY
from helion._compiler.cute.target_facts import SM12X_MAX_SMEM_PER_BLOCK
from helion._hardware import HardwareInfo
from helion._hardware import get_hardware_info
from helion._process_state import own_settings
from helion._process_state import temporary_cache_directory
from helion._process_state import variable_here
from helion._testing import PRETUNED_KERNELS_DIR
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import import_path
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
from helion._testing import patch_target_facts
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.aot_export_scenarios import HELD_A
from helion._testing.aot_export_scenarios import HELD_B
from helion._testing.aot_export_scenarios import INELIGIBLE
from helion._testing.aot_export_scenarios import KERNEL
from helion._testing.aot_export_scenarios import OTHER_DIR
from helion._testing.aot_export_scenarios import OTHER_SOURCE
from helion._testing.aot_export_scenarios import PLAIN
from helion._testing.aot_export_scenarios import SHAPES
from helion._testing.aot_export_scenarios import TWIN
from helion._testing.aot_export_scenarios import import_after_rewrite
from helion._testing.aot_export_scenarios import run_export_scenario
from helion._testing.aot_export_scenarios import scenario_names
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_flash import memoized_flash_fragments
from helion._testing.held_overrides import hold_block_sizes
from helion._testing.triton_codegen import interpret_triton_kernel
from helion._testing.triton_codegen import use_triton_cpu_interpreter
from helion.autotuner import BooleanFragment
from helion.autotuner import EnumFragment
import helion.autotuner.aot_cache as aot_cache_module
from helion.autotuner.aot_cache import AOTAutotuneCache
from helion.autotuner.aot_cache import ShapeKey
from helion.autotuner.aot_cache import _deserialize_tuple
from helion.autotuner.aot_cache import _deserialize_value
from helion.autotuner.aot_cache import _serialize_tuple
from helion.autotuner.aot_cache import _serialize_value
from helion.autotuner.aot_cache import get_aot_mode
from helion.autotuner.aot_compile import _standalone_call_key
from helion.autotuner.aot_compile import generate_standalone_file
from helion.autotuner.aot_kernel import HeuristicKeyFunction
from helion.autotuner.aot_kernel import aot_key
from helion.autotuner.aot_kernel import extract_shape_features
from helion.autotuner.aot_structural_policy import attach_model_policy
from helion.autotuner.aot_structural_policy import policy_path
from helion.autotuner.base_cache import AutotuneCacheBase
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.benchmark_provider import _SEARCHED_CASES
from helion.autotuner.benchmark_provider import BenchmarkResult
from helion.autotuner.benchmark_provider import LocalBenchmarkProvider
from helion.autotuner.benchmark_provider import _ArgumentsLeftBinding
from helion.autotuner.benchmark_provider import _require_arguments_stay
from helion.autotuner.benchmark_provider import _SearchedCases
from helion.autotuner.benchmark_provider import _searching_for
from helion.autotuner.finite_search import FiniteSearch
from helion.autotuner.heuristic_generator import PerformanceTarget
from helion.autotuner.heuristic_generator import ShapeConfigData
from helion.autotuner.heuristic_generator import compute_validity_partitions
from helion.autotuner.heuristic_generator import select_config_subset
from helion.autotuner.llm_seeded_lfbo import LLMSeededSearch
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.surrogate_pattern_search import LFBOTreeSearch
import helion.language as hl
from helion.runtime.config import Config
from helion.runtime.cute.structural_policy import CuteStructuralPolicy
from helion.runtime.kernel import _constexpr_key
from helion.runtime.settings import Settings
from helion.runtime.settings import default_autotuner_fn
from helion.runtime.structural_policy import StructuralPolicyError

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

_STANDALONE_KEY_LIMIT = 3


@onlyBackends(["cute"])
def test_aot_config_that_the_binding_refuses_falls_back() -> None:
    """A heuristic file of an older capability, which the lookup reaches on
    a GPU without one of its own, can hold knobs that GPU refuses: an SM120
    GPU reads projection_rotary's SM100 file, whose config sets tcgen05
    knobs.  The evaluate mode takes the backend's fallback config instead of
    one that would raise when the kernel compiles; an SM100 binding keeps the
    file's config."""
    entry = import_path(
        PRETUNED_KERNELS_DIR / "projection_rotary" / "projection_rotary.py"
    )
    heuristic = import_path(
        PRETUNED_KERNELS_DIR
        / "projection_rotary"
        / "_helion_aot_projection_rotary_cuda_sm100.py"
    )
    m, k, heads, head_dim = entry.SHAPES[0]
    args = (
        torch.empty(m, k, dtype=torch.bfloat16),
        torch.empty(heads, k, head_dim, dtype=torch.bfloat16),
        torch.empty(m, head_dim, dtype=torch.bfloat16),
        torch.empty(heads, head_dim, dtype=torch.bfloat16),
    )
    tuned = heuristic.autotune_projection_rotary(*args)
    # The modelled B200 with its tcgen05 MMAs (a CPU process detects none), and
    # an RTX 5090, which has none.
    targets = {
        "sm100": ({}, patch_cute_mma_support),
        "sm120": (
            {
                "capability": (12, 0),
                "num_sm": 170,
                "smem_budget_bytes": SM12X_MAX_SMEM_PER_BLOCK,
                "is_hip": False,
            },
            contextlib.nullcontext,
        ),
    }
    for compute, (target, mma_support) in targets.items():
        hardware = HardwareInfo(
            device_kind="cuda",
            hardware_name="CPU proof",
            runtime_version="13.0",
            compute_capability=compute,
        )
        with (
            cpu_render_target(**target),
            mma_support(),
            patch(
                "helion.autotuner.aot_cache.get_hardware_info", return_value=hardware
            ),
            patch.dict(os.environ, {"HELION_AOT_MODE": "evaluate"}),
        ):
            bound = entry.projection_rotary._bind_isolated(args)
            # The file's config, and the same with the in-kernel grid
            # initialization spelled off, as configs of a search spell it.
            for stored in (Config(**tuned), Config(**tuned, **{GRID_INIT_KEY: False})):
                cache = AOTAutotuneCache(BaseSearch(bound, args))
                with patch.object(cache, "_get_heuristic_config", return_value=stored):
                    selected = cache.get()
                if compute == "sm100":
                    assert selected is stored
                else:
                    with pytest.raises(exc.InvalidConfig, match="tcgen05"):
                        bound.config_spec.normalized_config(stored)
                    assert selected == bound.config_spec.default_config()


def _target_kernel(tmp_path: Path) -> helion.Kernel:
    source = tmp_path / "source.py"
    source.write_text(
        "import torch\n"
        "import helion.language as hl\n"
        "def demo(x: torch.Tensor) -> torch.Tensor:\n"
        "    out = torch.empty_like(x)\n"
        "    for tile in hl.tile(x.size(0)):\n"
        "        out[tile] = x[tile] + 1\n"
        "    return out\n"
    )
    with patch.dict(sys.modules):
        return helion.aot_kernel(load_generated_module(source).demo, backend="triton")


@onlyBackends(["triton", "cute"])
def test_aot_key_falls_back_without_device_properties(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HELION_HEURISTIC_DIR", raising=False)
    with cpu_render_target():
        kernel = _target_kernel(tmp_path)
        with FakeTensorMode():
            x = torch.empty(64, device=torch.device("cuda:0"))
        # A previous CPU render may have cached simulated CUDA properties.
        get_hardware_info.cache_clear()
        try:
            assert kernel._key_fn(x) == aot_key(x)
        finally:
            get_hardware_info.cache_clear()

        # A render without a GPU cannot pin a model for a later launch.
        (tmp_path / "heuristic_demo.py").write_text(
            "def key_demo(*args): return 7\n"
            "def autotune_demo(*args): return {'block_sizes': [16]}\n"
        )
        hardware = HardwareInfo("cuda", "B200", "13.0", "sm100")
        with patch.object(aot_cache_module, "get_hardware_info", return_value=hardware):
            assert kernel._key_fn(x) == 7


@pytest.mark.parametrize("mode", ["collect", "measure"])
@onlyBackends(["triton", "cute"])
def test_aot_training_rejects_mixed_hardware_including_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.setenv("HELION_AOT_MODE", mode)
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    primary = HardwareInfo("cuda", "B200", "13.0", "sm100")
    other = HardwareInfo("cuda", "B100", "13.0", "sm100")
    monkeypatch.setattr(
        aot_cache_module,
        "get_hardware_info",
        lambda device=None: other if device == torch.device("cuda:1") else primary,
    )
    with (
        cpu_render_target(),
        patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)),
    ):
        kernel = _target_kernel(tmp_path)
        with FakeTensorMode():
            x = torch.empty(64, device=torch.device("cuda:0"))
            y = torch.empty(64, device=torch.device("cuda:1"))
        bound = kernel.bind((x,))
        with pytest.raises(exc.InvalidAPIUsage, match="first visible GPU"):
            AOTAutotuneCache(BaseSearch(bound, (y,)))
        cache = AOTAutotuneCache(BaseSearch(bound, (x,)))
        if mode == "collect":
            cache._collect_fn = lambda: iter([(y,)])
            with pytest.raises(exc.InvalidAPIUsage, match="first visible GPU"):
                cache._maybe_run_input_fn_workflows()
            assert not kernel._aot_workflow_done
            cache._collect_fn = lambda: iter([])

        # A failure after the first timing must not leave a partial CSV
        # that a retry will skip (measure) or append to (one-shot).
        cache._measure_fn = lambda: iter([(x,), (y,)])
        with (
            patch.object(
                cache,
                "_get_all_configs_for_kernel",
                return_value=[Config(block_sizes=[16])],
            ),
            patch.object(
                type(bound), "compile_config", return_value=lambda *args: None
            ),
            patch("triton.testing.do_bench", return_value=1.25) as timer,
        ):
            with pytest.raises(exc.InvalidAPIUsage, match="first visible GPU"):
                cache._maybe_run_input_fn_workflows()
            assert timer.call_count == 1
            assert not kernel._aot_workflow_done
            assert not cache._measurements_file.exists()
            assert not cache._configs_file.exists()
            cache._measure_fn = lambda: iter([(x,)])
            cache._maybe_run_input_fn_workflows()
            with cache._measurements_file.open() as rows:
                assert len(list(csv.DictReader(rows))) == 1

        # A warm binding alone cannot validate the next call. The
        # two targets have the same compute capability.
        with patch.object(type(bound), "__call__", return_value=x):
            kernel(x)
            with pytest.raises(exc.InvalidAPIUsage, match="first visible GPU"):
                kernel(y)


@pytest.mark.parametrize("order", [(0, 1, 0), (1, 0, 1)])
@onlyBackends(["triton", "cute"])
def test_aot_key_and_config_follow_the_argument_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[int, ...]
) -> None:
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HELION_HEURISTIC_DIR", raising=False)
    devices = (torch.device("cuda:0"), torch.device("cuda:1"))
    targets = {
        devices[0]: HardwareInfo("cuda", "H100", "13.0", "sm90"),
        devices[1]: HardwareInfo("cuda", "B200", "13.0", "sm100"),
    }
    monkeypatch.setattr(
        aot_cache_module,
        "get_hardware_info",
        lambda device=None: targets[device or devices[0]],
    )
    kernel = _target_kernel(tmp_path)
    for index, device in enumerate(devices):
        path = (
            tmp_path
            / f"_helion_aot_source_cuda_{targets[device].compute_capability}.py"
        )
        path.write_text(
            f"def key_demo(*args): return {index}\n"
            f"def autotune_demo(*args): return {{'block_sizes': [{16 << index}]}}\n"
        )

    with (
        patch.dict(aot_cache_module._heuristic_file_cache, clear=True),
        patch.dict(HeuristicKeyFunction._key_fn_cache, clear=True),
        patch.dict(AOTAutotuneCache._heuristic_modules, clear=True),
        cpu_render_target(),
    ):
        with FakeTensorMode():
            inputs = [torch.empty(64, device=device) for device in devices]
        caches = []
        for index in order:
            x = inputs[index]
            cap = (9 + index, 0)
            with (
                patch.object(torch.cuda, "get_device_capability", return_value=cap),
                patch_target_facts(capability=cap),
            ):
                bound = kernel.bind((x,))
                cache = AOTAutotuneCache(BaseSearch(bound, (x,)))
            assert kernel._key_fn(x) == index
            assert kernel._key_fn({"device": devices[index]}) == index
            assert cache.hardware_id == targets[devices[index]].hardware_id
            caches.append(cache)
        # Select after all bindings exist, so a single last-loaded path
        # cannot accidentally pair a key with the other model.
        for cache, index in zip(caches, order, strict=True):
            selected = cache._get_heuristic_config()
            assert selected is not None and selected.block_sizes == [16 << index]


@pytest.mark.parametrize("same_hardware", [True, False])
@onlyBackends(["triton", "cute"])
def test_aot_same_capability_preserves_model_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, same_hardware: bool
) -> None:
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.delenv("HELION_HEURISTIC_DIR", raising=False)
    devices = (torch.device("cuda:0"), torch.device("cuda:1"))
    first = HardwareInfo("cuda", "B200", "13.0", "sm100")
    other = HardwareInfo("cuda", "B100", "13.0", "sm100")
    targets = {devices[0]: first, devices[1]: first if same_hardware else other}
    monkeypatch.setattr(
        aot_cache_module,
        "get_hardware_info",
        lambda device=None: targets[device or devices[0]],
    )
    with (
        patch.dict(aot_cache_module._heuristic_file_cache, clear=True),
        patch.dict(HeuristicKeyFunction._key_fn_cache, clear=True),
        patch.dict(AOTAutotuneCache._heuristic_modules, clear=True),
        cpu_render_target(),
        patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)),
    ):
        kernel = _target_kernel(tmp_path)
        with FakeTensorMode():
            inputs = [torch.empty(64, device=device) for device in devices]
        bound = []
        for i, x in enumerate(inputs):
            data = tmp_path / str(i)
            data.mkdir()
            monkeypatch.setenv("HELION_AOT_DATA_DIR", str(data))
            (data / "heuristic_demo.py").write_text(
                "def key_demo(*args): return 0\n"
                f"def autotune_demo(*args): return {{'block_sizes': [{16 << i}]}}\n"
            )
            binding = kernel.bind((x,))
            bound.append(binding)
            cache = AOTAutotuneCache(BaseSearch(binding, (x,)))
            selected = cache._get_heuristic_config()
            assert selected is not None
            assert selected.block_sizes == ([16] if same_hardware or i == 0 else [32])
        assert (bound[0] is bound[1]) == same_hardware


def test_future_cuda_arch_does_not_load_sm103_aot_fallback(tmp_path: Path) -> None:
    source_path = tmp_path / "demo.py"
    source_path.touch()
    (tmp_path / "_helion_aot_demo_cuda_sm103.py").touch()
    sm100_heuristic = tmp_path / "_helion_aot_demo_cuda_sm100.py"
    sm100_heuristic.touch()
    future_hardware = HardwareInfo(
        device_kind="cuda",
        hardware_name="NVIDIA future GPU",
        runtime_version="14.0",
        compute_capability="sm120",
    )

    aot_cache_module.clear_heuristic_cache()
    try:
        with patch.object(
            aot_cache_module,
            "get_hardware_info",
            return_value=future_hardware,
        ):
            assert aot_cache_module.find_heuristic_file(source_path) == sm100_heuristic
    finally:
        aot_cache_module.clear_heuristic_cache()


def test_rocm_hardware_info_uses_the_base_arch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", "7.2.0")

    def rocm_hardware(name: str) -> HardwareInfo:
        # ROCm reports the arch with its target features.
        props = SimpleNamespace(gcnArchName=name)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: props)
        get_hardware_info.cache_clear()
        return get_hardware_info()

    source_path = tmp_path / "demo.py"
    source_path.touch()
    (tmp_path / "_helion_aot_demo_rocm_gfx950.py").touch()
    aot_cache_module.clear_heuristic_cache()
    try:
        mi300x = rocm_hardware("gfx942:sramecc+:xnack-")
        assert mi300x.compute_capability == "gfx942"
        # The full name, with features, still separates cache entries.
        assert mi300x.hardware_name == "gfx942:sramecc+:xnack-"
        # The fallback runs to older arches only, never to gfx950.
        compute_ids = mi300x.get_compatible_compute_ids()
        assert compute_ids[:3] == ["gfx942", "gfx942:sramecc+:xnack-", "gfx941"]
        assert "gfx950" not in compute_ids
        # A heuristic saved under the full arch name, as older versions named
        # them, still loads...
        saved = tmp_path / "_helion_aot_demo_rocm_gfx942:sramecc+:xnack-.py"
        saved.touch()
        assert aot_cache_module.find_heuristic_file(source_path) == saved
        # ...until one is regenerated under the base arch.
        gfx942_heuristic = tmp_path / "_helion_aot_demo_rocm_gfx942.py"
        gfx942_heuristic.touch()
        aot_cache_module.clear_heuristic_cache()
        assert aot_cache_module.find_heuristic_file(source_path) == gfx942_heuristic

        # Heuristic hardware targets name the base arch and match the report.
        env = SimpleNamespace(device=torch.device("cuda", 0))
        gfx950_only = (("rocm", "gfx950"),)
        rocm_hardware("gfx950:sramecc+:xnack-")
        assert matches_hardware(env, gfx950_only)  # pyrefly: ignore [bad-argument-type]
        rocm_hardware("gfx942:sramecc+:xnack-")
        assert not matches_hardware(env, gfx950_only)  # pyrefly: ignore [bad-argument-type]
    finally:
        get_hardware_info.cache_clear()
        aot_cache_module.clear_heuristic_cache()


@onlyBackends(["triton", "cute"])
class TestShapeKey:
    """Tests for ShapeKey class."""

    def test_to_dict_and_back(self) -> None:
        hardware = HardwareInfo(
            device_kind="cuda",
            hardware_name="RTX4090",
            runtime_version="12.4",
            compute_capability="sm89",
        )
        key = ShapeKey(
            kernel_name="test_kernel",
            specialization_key=(1024, 2048, "float32"),
            hardware_id=hardware.hardware_id,
        )
        d = key.to_dict()
        restored = ShapeKey.from_dict(d)
        assert restored.kernel_name == key.kernel_name
        assert restored.hardware_id == key.hardware_id

    def test_stable_hash(self) -> None:
        key1 = ShapeKey("k", (1, 2, 3), "hw")
        key2 = ShapeKey("k", (1, 2, 3), "hw")
        assert key1.stable_hash() == key2.stable_hash()

        key3 = ShapeKey("k", (1, 2, 4), "hw")
        assert key1.stable_hash() != key3.stable_hash()

    @pytest.mark.parametrize("kind", ["float", "fragment", "fragment_set"])
    def test_typed_constexpr_shape_key_round_trip(self, kind) -> None:
        @helion.kernel()
        def kernel(x, value: hl.constexpr):
            out = torch.empty_like(x)
            for tile in hl.tile(x.numel()):
                out[tile] = x[tile] + 1
            return out

        tensor = torch.empty(3)
        payloads = (
            "0000000000000000",
            "8000000000000000",
            "7ff8000000000001",
            "fff8000000000002",
        )
        hashes = []
        for index, payload in enumerate(payloads):
            scalar = struct.unpack("!d", bytes.fromhex(payload))[0]
            value = scalar if kind == "float" else EnumFragment((scalar,))
            if kind == "fragment_set":
                # Equal declarations are distinct set members under their
                # public identity equality; serialization must keep the count.
                value = frozenset(BooleanFragment() for _ in range(index + 1))
            args = (tensor, value)
            with cpu_render_target():
                if kind != "fragment_set":
                    kernel.bind(args)
                # Frozensets have specialization keys even though they are
                # not accepted frontend arguments; cover that key codec too.
                key = ShapeKey("typed", kernel.specialization_key(args), "cpu")
            original_hash = key.stable_hash()
            restored = ShapeKey.from_dict(json.loads(json.dumps(key.to_dict())))
            assert restored.specialization_key == key.specialization_key
            assert restored.stable_hash() == original_hash
            assert ShapeKey.from_dict(restored.to_dict()).stable_hash() == original_hash
            hashes.append(original_hash)
        assert len(set(hashes)) == len(payloads)

    def test_boolean_constexpr_shape_keys_remain_distinct_after_json(self) -> None:
        hashes = []
        for value in (True, 1, False, 0):
            # Exercise the same recursive key used by real constexpr bindings,
            # including frozensets (keyable but not frontend arguments).
            signature = (_constexpr_key(((value,), frozenset((value,)))),)
            key = ShapeKey("boolean", signature, "cpu")
            restored = ShapeKey.from_dict(json.loads(json.dumps(key.to_dict())))
            assert restored.specialization_key == signature
            assert restored.stable_hash() == key.stable_hash()
            hashes.append(restored.stable_hash())
        assert len(set(hashes)) == 4

    def test_nested_finite_float_shape_keys_remain_distinct_after_json(self) -> None:
        hashes = []
        keys = []
        for value in (1, 1.0, -2, -2.0):
            signature = (_constexpr_key(((value,), frozenset((value,)))),)
            key = ShapeKey("nested-finite", signature, "cpu")
            restored = ShapeKey.from_dict(json.loads(json.dumps(key.to_dict())))
            assert restored.specialization_key == signature
            assert restored.stable_hash() == key.stable_hash()
            hashes.append(restored.stable_hash())
            keys.append(restored.specialization_key)
        assert len(set(hashes)) == 4
        assert len(set(keys)) == 4

    def test_search_policy_is_structural_and_legacy_serialization_is_unchanged(
        self,
    ) -> None:
        legacy = ShapeKey("k", (1, 2, 3), "hw")
        policy = ShapeKey("k", (1, 2, 3), "hw", search_policy_hash="full-v1")

        assert "search_policy_hash" not in legacy.to_dict()
        assert legacy.stable_hash() == "7736dd40a5cb84bd"
        assert policy.to_dict()["search_policy_hash"] == "full-v1"
        assert legacy.stable_hash() != policy.stable_hash()
        assert ShapeKey.from_dict(legacy.to_dict()).search_policy_hash == ""

    def test_aot_shape_key_includes_cute_flash_search_policy(self) -> None:
        cache = object.__new__(AOTAutotuneCache)
        cache.autotuner = SimpleNamespace()
        cache.args = ()
        cache.hardware_id = "hw"
        specialization_key = Mock(return_value=("shape",))
        cache.kernel = SimpleNamespace(
            config_spec=SimpleNamespace(cute_flash_search_enabled=True),
            kernel=SimpleNamespace(
                name="kernel",
                specialization_key=specialization_key,
            ),
        )

        with patch(
            "helion.autotuner.local_cache._search_policy",
            return_value=SimpleNamespace(winner="full-v1", measurement="ordinary"),
        ) as policy_hash:
            key = cache._create_shape_key()

        assert key.search_policy_hash == "full-v1"
        cache.shape_key = key
        assert cache._measurement_key.search_policy_hash == "ordinary"
        specialization_key.assert_called_once_with(())
        policy_hash.assert_called_once_with(
            cache.autotuner,
            cute_flash_search_enabled=True,
            explicit_aot=True,
            freeze_measurement_callbacks=cache._freeze_measurement_callbacks,
        )

    def test_uncacheable_policy_still_uses_aot_evaluate_selection(self) -> None:
        selected = Config(block_sizes=[8])
        cache = object.__new__(AOTAutotuneCache)
        cache.mode = "evaluate"
        cache._verbose = False
        cache.autotuner = SimpleNamespace(
            _search_policy_cacheable=False,
            log=Mock(),
            config_spec=SimpleNamespace(
                unsearched_config=lambda config, overrides: config
            ),
            settings=SimpleNamespace(autotune_config_overrides={}),
        )
        cache.args = ()
        cache.get = Mock(return_value=selected)  # type: ignore[method-assign]
        cache._maybe_run_input_fn_workflows = Mock()  # type: ignore[method-assign]
        cache._run_autotune_trials = Mock()  # type: ignore[method-assign]

        result = cache.autotune()

        assert result == selected
        cache.get.assert_called_once_with()
        cache._run_autotune_trials.assert_not_called()

    def test_uncacheable_policy_still_persists_aot_collection(self) -> None:
        selected = Config(block_sizes=[8])
        cache = object.__new__(AOTAutotuneCache)
        cache.mode = "collect"
        cache.autotuner = SimpleNamespace(
            _search_policy_cacheable=False,
            log=Mock(),
        )
        cache.args = ()
        cache.kernel = SimpleNamespace()
        cache.get = Mock(return_value=None)  # type: ignore[method-assign]
        cache.put = Mock()  # type: ignore[method-assign]
        cache._maybe_run_input_fn_workflows = Mock()  # type: ignore[method-assign]
        cache._run_autotune_trials = Mock(  # type: ignore[method-assign]
            return_value=selected
        )

        result = cache.autotune()

        assert result == selected
        cache.get.assert_called_once_with()
        cache.put.assert_called_once_with(selected)


@onlyBackends(["triton", "cute"])
class TestCodeSerialization:
    """Tests for specialization keys containing function code objects (e.g. callable kernel args)."""

    def test_code_round_trips_through_serialize_value(self) -> None:
        def fn(v):
            return v * 2

        serialized = _serialize_value(fn.__code__)
        deserialized = _deserialize_value(serialized)
        assert deserialized == (
            fn.__code__.co_code,
            fn.__code__.co_consts,
            fn.__code__.co_names,
        )

    def test_stable_hash_same_for_rename(self) -> None:
        def double(v):
            return v * 2

        def double_renamed(v):
            return v * 2

        h1 = ShapeKey("k", (double.__code__,), "hw").stable_hash()
        h2 = ShapeKey("k", (double_renamed.__code__,), "hw").stable_hash()
        assert h1 == h2

    def test_stable_hash_differs_for_behavior_change(self) -> None:
        def double(v):
            return v * 2

        def triple(v):
            return v * 3

        h1 = ShapeKey("k", (double.__code__,), "hw").stable_hash()
        h2 = ShapeKey("k", (triple.__code__,), "hw").stable_hash()
        assert h1 != h2

    def test_stable_hash_differs_for_nested_lambda_behavior_change(self) -> None:
        def with_nested_lambda_2():
            return lambda v: v * 2

        def with_nested_lambda_3():
            return lambda v: v * 3

        h1 = ShapeKey("k", (with_nested_lambda_2.__code__,), "hw").stable_hash()
        h2 = ShapeKey("k", (with_nested_lambda_3.__code__,), "hw").stable_hash()
        assert h1 != h2

    def test_stable_hash_for_conames(self) -> None:
        def with_sin(v):
            return v.sin()

        def with_cos(v):
            return v.cos()

        h1 = ShapeKey("k", (with_sin.__code__,), "hw").stable_hash()
        h2 = ShapeKey("k", (with_cos.__code__,), "hw").stable_hash()
        assert h1 != h2

    def test_code_serializes_complex_and_ellipsis_consts(self) -> None:
        def with_complex(v):
            return v * 1j

        def with_ellipsis(v):  # noqa: FURB118
            return v[...]

        for fn in (with_complex, with_ellipsis):
            serialized = _serialize_value(fn.__code__)
            json.dumps(serialized)  # must not raise
            assert _deserialize_value(serialized) == (
                fn.__code__.co_code,
                fn.__code__.co_consts,
                fn.__code__.co_names,
            )

    def test_stable_hash_survives_save_load_round_trip(self) -> None:
        def fn(v):
            return v * 2

        key = ShapeKey("k", (fn.__code__,), "hw")
        original_hash = key.stable_hash()

        # Simulate a JSON save/load cycle
        reloaded = ShapeKey.from_dict(json.loads(json.dumps(key.to_dict())))
        assert reloaded.stable_hash() == original_hash
        reloaded_again = ShapeKey.from_dict(json.loads(json.dumps(reloaded.to_dict())))
        assert reloaded_again.stable_hash() == original_hash


@onlyBackends(["triton", "cute"])
class TestSerializeTuple:
    """Tests for tuple serialization."""

    def test_simple_tuple(self) -> None:
        t = (1, 2, 3)
        serialized = _serialize_tuple(t)
        deserialized = _deserialize_tuple(serialized)
        assert deserialized == t

    def test_nested_tuple(self) -> None:
        t = (1, (2, 3), 4)
        serialized = _serialize_tuple(t)
        deserialized = _deserialize_tuple(serialized)
        assert deserialized == t


@onlyBackends(["triton", "cute"])
class TestConfigSubsetSelection:
    """Tests for config subset selection algorithm."""

    def test_single_config_optimal(self) -> None:
        # Create data where one config is optimal for all shapes
        data = ShapeConfigData(
            kernel_name="test",
            shape_features=[{"dim": 1024}, {"dim": 2048}],
            timings=np.array(
                [
                    [1.0, 2.0],  # Config 0 is best for shape 0
                    [1.0, 2.0],  # Config 0 is best for shape 1
                ]
            ),
            configs=[Config(block_sizes=[64]), Config(block_sizes=[128])],
            shape_hashes=["s1", "s2"],
            config_hashes=["c1", "c2"],
        )

        target = PerformanceTarget(goal_type="max_slowdown", threshold=1.1)
        selected, stats = select_config_subset(data, target)

        assert len(selected) == 1
        assert selected[0] == 0  # Config 0 should be selected

    def test_multiple_configs_needed(self) -> None:
        # Create data where different configs are optimal for different shapes
        data = ShapeConfigData(
            kernel_name="test",
            shape_features=[{"dim": 1024}, {"dim": 2048}],
            timings=np.array(
                [
                    [1.0, 10.0],  # Config 0 is best for shape 0
                    [10.0, 1.0],  # Config 1 is best for shape 1
                ]
            ),
            configs=[Config(block_sizes=[64]), Config(block_sizes=[128])],
            shape_hashes=["s1", "s2"],
            config_hashes=["c1", "c2"],
        )

        target = PerformanceTarget(goal_type="max_slowdown", threshold=1.1)
        selected, stats = select_config_subset(data, target)

        # Both configs needed to meet performance goal
        assert len(selected) == 2


@onlyBackends(["triton", "cute"])
class TestGetAOTMode:
    """Tests for get_aot_mode."""

    def test_default_mode(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            if "HELION_AOT_MODE" in os.environ:
                del os.environ["HELION_AOT_MODE"]
            # Default mode is "evaluate" to enable heuristic-based config selection
            assert get_aot_mode() == "evaluate"

    def test_collect_mode(self) -> None:
        with patch.dict(os.environ, {"HELION_AOT_MODE": "collect"}):
            assert get_aot_mode() == "collect"

    def test_invalid_mode(self) -> None:
        with (
            patch.dict(os.environ, {"HELION_AOT_MODE": "invalid"}),
            pytest.raises(ValueError),
        ):
            get_aot_mode()


@onlyBackends(["triton", "cute"])
class TestBatchedParameter:
    """Tests for the batched parameter in aot_kernel."""

    def test_extract_features_without_batched(self) -> None:
        """Test that extract_shape_features includes all dimensions without batched."""
        x = torch.randn(32, 128)
        features = extract_shape_features([x])

        assert "arg0_ndim" in features
        assert "arg0_dim0" in features
        assert "arg0_dim1" in features
        assert "arg0_numel" in features
        assert features["arg0_dim0"] == 32
        assert features["arg0_dim1"] == 128

    def test_extract_features_with_batched(self) -> None:
        """Test that extract_shape_features excludes batched dimensions."""
        x = torch.randn(32, 128)
        # First dimension is batched
        features = extract_shape_features([x], batched=[[0, None]])

        assert "arg0_ndim" in features
        assert "arg0_dim0" not in features  # Batched dim excluded
        assert "arg0_dim1" in features  # Non-batched dim included
        assert "arg0_numel" not in features  # numel excluded when has batched dims
        assert features["arg0_dim1"] == 128

    def test_extract_features_multiple_args(self) -> None:
        """Test batched with multiple arguments (like rms_norm)."""
        weight = torch.randn(128)
        input_tensor = torch.randn(32, 128)
        eps = 1e-5

        # weight: not batched, input: first dim batched, eps: scalar
        batched = [[None], [0, None], None]
        features = extract_shape_features([weight, input_tensor, eps], batched=batched)

        # Weight features (not batched)
        assert "arg0_dim0" in features
        assert "arg0_numel" in features
        assert features["arg0_dim0"] == 128

        # Input features (first dim batched)
        assert "arg1_dim0" not in features  # Batched
        assert "arg1_dim1" in features  # Not batched
        assert "arg1_numel" not in features  # Excluded due to batched dim
        assert features["arg1_dim1"] == 128

        # Scalar feature
        assert "arg2_scalar" in features
        assert features["arg2_scalar"] == eps

    def test_aot_key_same_for_different_batch_sizes(self) -> None:
        """Test that different batch sizes produce the same key when batched is specified."""
        x1 = torch.randn(32, 128)
        x2 = torch.randn(64, 128)  # Different batch size, same hidden dim

        key1 = aot_key(x1, batched=[[0, None]])
        key2 = aot_key(x2, batched=[[0, None]])

        assert key1 == key2

    def test_aot_key_different_for_different_non_batch_dims(self) -> None:
        """Test that different non-batch dimensions produce different keys."""
        x1 = torch.randn(32, 128)
        x2 = torch.randn(32, 256)  # Same batch size, different hidden dim

        key1 = aot_key(x1, batched=[[0, None]])
        key2 = aot_key(x2, batched=[[0, None]])

        assert key1 != key2

    def test_aot_key_rms_norm_scenario(self) -> None:
        """Test the rms_norm scenario with weight, input, eps."""
        weight = torch.randn(128)
        input1 = torch.randn(32, 128)
        input2 = torch.randn(64, 128)  # Different batch size
        eps = 1e-5

        batched = [[None], [0, None], None]

        key1 = aot_key(weight, input1, eps, batched=batched)
        key2 = aot_key(weight, input2, eps, batched=batched)

        # Keys should be the same despite different batch sizes
        assert key1 == key2

    def test_batched_with_no_batched_dims(self) -> None:
        """Test that specifying all None in batched is equivalent to no batched."""
        x = torch.randn(32, 128)

        # All dimensions marked as not batched
        features_with_batched = extract_shape_features([x], batched=[[None, None]])
        features_without_batched = extract_shape_features([x])

        assert features_with_batched == features_without_batched


@onlyBackends(["triton", "cute"])
class TestConfigValidityPartitioning:
    """Tests for config validity partitioning in select_config_subset."""

    def test_single_config_with_validity_partitioning(self) -> None:
        """With max_configs=1, partitioning selects one config per partition."""
        # Two independent groups of shapes with disjoint valid configs
        data = ShapeConfigData(
            kernel_name="test",
            shape_features=[{"dim": i} for i in range(4)],
            timings=np.array(
                [
                    [1.0, 2.0, np.inf, np.inf],  # Partition 1
                    [2.0, 1.0, np.inf, np.inf],  # Partition 1
                    [np.inf, np.inf, 1.0, 2.0],  # Partition 2
                    [np.inf, np.inf, 2.0, 1.0],  # Partition 2
                ]
            ),
            configs=[Config(block_sizes=[i]) for i in [64, 128, 256, 512]],
            shape_hashes=["s0", "s1", "s2", "s3"],
            config_hashes=["c0", "c1", "c2", "c3"],
        )

        target = PerformanceTarget(
            goal_type="max_slowdown", threshold=1.1, max_configs=1, verbose=False
        )
        selected, stats = select_config_subset(data, target)

        # Should select configs from both partitions despite max_configs=1
        assert len(selected) >= 2
        # All shapes should have a valid selected config
        for i in range(4):
            assert any(np.isfinite(data.timings[i, j]) for j in selected)
        assert stats["num_partitions"] == 2

    def test_partitioning_independent_optimization(self) -> None:
        """Each partition selects its own optimal config independently."""
        data = ShapeConfigData(
            kernel_name="test",
            shape_features=[{"dim": i} for i in range(4)],
            timings=np.array(
                [
                    [1.0, 5.0, np.inf, np.inf],  # Partition 1: config 0 best
                    [1.5, 5.0, np.inf, np.inf],
                    [np.inf, np.inf, 1.0, 5.0],  # Partition 2: config 2 best
                    [np.inf, np.inf, 1.5, 5.0],
                ]
            ),
            configs=[Config(block_sizes=[i]) for i in [64, 128, 256, 512]],
            shape_hashes=["s0", "s1", "s2", "s3"],
            config_hashes=["c0", "c1", "c2", "c3"],
        )

        target = PerformanceTarget(
            goal_type="max_slowdown", threshold=1.1, max_configs=1, verbose=False
        )
        selected, stats = select_config_subset(data, target)

        # Config 0 for partition 1, config 2 for partition 2
        assert 0 in selected  # Best for partition 1
        assert 2 in selected  # Best for partition 2
        assert stats["num_partitions"] == 2

    def test_all_configs_valid_no_partitioning(self) -> None:
        """Single partition when all configs are valid for all shapes."""
        data = ShapeConfigData(
            kernel_name="test",
            shape_features=[{"dim": 1024}, {"dim": 2048}],
            timings=np.array(
                [
                    [1.0, 2.0],
                    [1.0, 2.0],
                ]
            ),
            configs=[Config(block_sizes=[64]), Config(block_sizes=[128])],
            shape_hashes=["s1", "s2"],
            config_hashes=["c1", "c2"],
        )

        target = PerformanceTarget(
            goal_type="max_slowdown", threshold=1.1, verbose=False
        )
        selected, stats = select_config_subset(data, target)

        assert stats["num_partitions"] == 1
        assert len(selected) == 1
        assert selected[0] == 0  # Config 0 is best

    def test_uncoverable_shapes_skipped(self) -> None:
        """Shapes with no valid config are handled gracefully."""
        data = ShapeConfigData(
            kernel_name="test",
            shape_features=[{"dim": i} for i in range(3)],
            timings=np.array(
                [
                    [1.0, 2.0],
                    [2.0, 1.0],
                    [np.inf, np.inf],  # No valid config
                ]
            ),
            configs=[Config(block_sizes=[64]), Config(block_sizes=[128])],
            shape_hashes=["s0", "s1", "s2"],
            config_hashes=["c0", "c1"],
        )

        target = PerformanceTarget(
            goal_type="max_slowdown", threshold=1.1, verbose=False
        )
        selected, stats = select_config_subset(data, target)

        # Stats should not be inf or nan
        assert np.isfinite(stats["max_slowdown"])
        assert np.isfinite(stats["geomean_slowdown"])
        assert np.isfinite(stats["avg_slowdown"])
        # Coverable shapes should be covered
        assert len(selected) >= 1

    def test_compute_validity_partitions_basic(self) -> None:
        """Test union-find partitioning directly."""
        timings = np.array(
            [
                [1.0, np.inf],
                [2.0, np.inf],
                [np.inf, 1.0],
                [np.inf, 2.0],
            ]
        )
        partitions, uncoverable = compute_validity_partitions(timings)

        assert len(partitions) == 2
        assert len(uncoverable) == 0

        # Check that shapes are correctly grouped
        partition_sets = [set(p) for p in partitions]
        assert {0, 1} in partition_sets
        assert {2, 3} in partition_sets

    def test_compute_validity_partitions_shared_config(self) -> None:
        """Shapes sharing a valid config are in the same partition."""
        timings = np.array(
            [
                [1.0, np.inf, 2.0],  # Configs 0,2 valid
                [np.inf, 1.0, 3.0],  # Configs 1,2 valid — connected via config 2
                [np.inf, 2.0, np.inf],  # Config 1 valid — connected via config 1
            ]
        )
        partitions, uncoverable = compute_validity_partitions(timings)

        # All connected through shared configs → single partition
        assert len(partitions) == 1
        assert set(partitions[0]) == {0, 1, 2}
        assert len(uncoverable) == 0

    def test_compute_validity_partitions_uncoverable(self) -> None:
        """Shapes with all-inf timings are uncoverable."""
        timings = np.array(
            [
                [1.0, 2.0],
                [np.inf, np.inf],  # Uncoverable
            ]
        )
        partitions, uncoverable = compute_validity_partitions(timings)

        assert len(partitions) == 1
        assert partitions[0] == [0]
        assert uncoverable == [1]

    def test_mixed_dimensionality_end_to_end(self) -> None:
        """Partitioning + decision tree correctly routes 2D vs 3D inputs."""
        from helion.autotuner.decision_tree_backend import DecisionTreeBackend

        # 2D shapes: no arg0_dim2 in feature dict
        # 3D shapes: arg0_dim2 present
        shape_features = [
            {"arg0_ndim": 2, "arg0_dim0": 1024, "arg0_dim1": 512},
            {"arg0_ndim": 2, "arg0_dim0": 2048, "arg0_dim1": 256},
            {"arg0_ndim": 3, "arg0_dim0": 32, "arg0_dim1": 1024, "arg0_dim2": 512},
            {"arg0_ndim": 3, "arg0_dim0": 64, "arg0_dim1": 512, "arg0_dim2": 256},
        ]

        # Configs 0,1 only valid for 2D; configs 2,3 only valid for 3D
        timings = np.array(
            [
                [1.0, 5.0, np.inf, np.inf],
                [1.5, 5.0, np.inf, np.inf],
                [np.inf, np.inf, 1.0, 5.0],
                [np.inf, np.inf, 1.5, 5.0],
            ]
        )

        data = ShapeConfigData(
            kernel_name="test_mixed",
            shape_features=shape_features,
            timings=timings,
            configs=[
                Config(block_sizes=[64]),
                Config(block_sizes=[128]),
                Config(block_sizes=[256]),
                Config(block_sizes=[512]),
            ],
            shape_hashes=["s0", "s1", "s2", "s3"],
            config_hashes=["c0", "c1", "c2", "c3"],
        )

        # Step 1: Config selection — partitioning should pick one config per partition
        target = PerformanceTarget(
            goal_type="max_slowdown", threshold=1.5, max_configs=1, verbose=False
        )
        selected_indices, stats = select_config_subset(data, target)

        assert stats["num_partitions"] == 2
        assert 0 in selected_indices  # Best for 2D partition
        assert 2 in selected_indices  # Best for 3D partition

        # Step 2: Train decision tree on the partitioned selection
        data.selected_config_indices = selected_indices
        selected_configs = [data.configs[i] for i in selected_indices]

        # Gather all feature names across shapes (2D shapes lack arg0_dim2)
        feature_names = sorted(
            {
                k
                for f in shape_features
                for k, v in f.items()
                if isinstance(v, (int, float))
            }
        )

        backend = DecisionTreeBackend()
        result = backend.generate_heuristic(
            kernel_name="test_mixed",
            data=data,
            selected_configs=selected_configs,
            feature_names=feature_names,
        )

        # Tree should perfectly separate 2D from 3D shapes
        assert result.model_accuracy == 1.0

        # Step 3: Execute generated code and verify runtime predictions
        exec_globals: dict[str, object] = {"torch": torch}
        exec(result.generated_code, exec_globals)

        key_fn = exec_globals["key_test_mixed"]
        autotune_fn = exec_globals["autotune_test_mixed"]

        # 2D tensor → config index 0 (the 2D partition's config)
        assert key_fn(torch.randn(100, 200)) == 0
        # 3D tensor → config index 1 (the 3D partition's config)
        assert key_fn(torch.randn(10, 100, 200)) == 1

        # autotune returns the actual config dicts
        assert autotune_fn(torch.randn(100, 200)) == dict(selected_configs[0])
        assert autotune_fn(torch.randn(10, 100, 200)) == dict(selected_configs[1])


def _load_generated(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _BoundKernelStub(SimpleNamespace):
    """A stand-in for a bound kernel that supports weak references, like the
    bound kernel the cache keeps for an ordinary dynamic export."""


def _stub_export_cache(
    source_dir: Path | None,
    *,
    data_dir: Path | None = None,
    static: bool = False,
    heuristic: str = "CONFIGS = [{'block_sizes': [16]}]\n",
    source: str = "def demo(x):\n    return x\n",
) -> AOTAutotuneCache:
    """A compile-mode ``AOTAutotuneCache`` over a stub binding of the kernel
    ``demo`` whose ``source`` is ``source_dir / "source.py"``, so that it is
    exported to ``source_dir / "source_demo_standalone.py"``; without a
    ``source_dir`` the kernel has no source file and is exported to
    ``data_dir``. Its tuning data, the ``heuristic`` text, is in
    ``data_dir`` (``source_dir`` by default), where
    ``cache._find_heuristic_file()`` finds it. The kernel's backend holds no
    override. A test sets ``to_triton_code`` on ``cache.kernel``, replaces
    what else it varies and binds other arguments than a tensor of two
    elements with ``_bind_static_export_inputs``."""
    filename = "<stdin>"
    if source_dir is not None:
        source_dir.mkdir(parents=True, exist_ok=True)
        (source_dir / "source.py").write_text(source)
        filename = str(source_dir / "source.py")
    if data_dir is None:
        assert source_dir is not None
        data_dir = source_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    namespace: dict[str, Any] = {}
    exec(compile(source, filename, "exec"), namespace)
    heuristic_path = data_dir / "_helion_aot_demo_cuda_sm100.py"
    heuristic_path.write_text(heuristic)
    cache = _standalone_cache()
    cache.data_dir = data_dir
    cache.hardware_id = "test-hardware"
    cache._get_heuristic_config = lambda _args, snapshot=None: Config(block_sizes=[16])
    cache._find_heuristic_file = lambda: heuristic_path
    cache.kernel = _BoundKernelStub(
        settings=SimpleNamespace(
            static_shapes=static, index_dtype=None, backend="triton"
        ),
        host_function=SimpleNamespace(constexpr_args={}),
        env=SimpleNamespace(
            index_dtype=torch.int32,
            wide_empty_grid=False,
            backend=get_backend("triton"),
            specialized_vars=set(),
            input_zero_checks={},
            without_storage_facts=contextlib.nullcontext,
            without_per_call_facts=lambda *, static_aot=False: contextlib.nullcontext(),
        ),
        kernel=helion.kernel(namespace["demo"], static_shapes=static),
        _normalized_config_copy=lambda config: config,
        _unsearched_config=lambda config, report=False: config,
        _unsearched_overrides_identity=lambda: None,
    )
    _bind_static_export_inputs(cache, torch.empty(2))
    return cache


def _stub_code(value: object) -> str:
    """The code a stub kernel generates: ``demo`` returns ``value``."""
    return f"from __future__ import annotations\n\ndef demo(x):\n    return {value}\n"


def _call_exported(path: Path, size: int) -> int:
    """Call the ``demo`` of the standalone file at ``path``, executed from
    its text: the file as it is on disk."""
    return runpy.run_path(str(path))["demo"](torch.empty(size))


def _export_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    """What the AOT cache logged, of what ``caplog`` holds."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "helion.autotuner.aot_cache"
    ]


def _rewrite_under_bytecode(path: Path, content: bytes) -> None:
    """Replace the heuristic at ``path`` by ``content``, of the same size,
    within the second of the file replaced: Python's import of the path
    would then run the bytecode of that file, which is written here."""
    written = path.stat()
    py_compile.compile(
        str(path),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
    )
    path.write_bytes(content)
    os.utime(path, ns=(written.st_atime_ns, written.st_mtime_ns))
    assert path.stat().st_size == written.st_size


def test_static_standalone_call_key_covers_runtime_specialization() -> None:
    class Point(NamedTuple):
        x: int
        y: int

    tensor = torch.empty_strided((2, 3), (4, 1))
    base = _standalone_call_key((tensor, (1, 2), torch.float16, torch.device("cpu")))

    assert base != _standalone_call_key(
        (
            torch.empty_strided((3, 2), (2, 1)),
            (1, 2),
            torch.float16,
            torch.device("cpu"),
        )
    )
    assert base != _standalone_call_key(
        (tensor.as_strided((2, 3), (3, 1)), (1, 2), torch.float16, torch.device("cpu"))
    )
    assert base != _standalone_call_key(
        (tensor.to(torch.float64), (1, 2), torch.float16, torch.device("cpu"))
    )
    assert base != _standalone_call_key(
        (tensor, (1, 3), torch.float16, torch.device("cpu"))
    )
    assert _standalone_call_key(({"a": 1, "b": 2},)) == _standalone_call_key(
        ({"b": 2, "a": 1},)
    )
    with pytest.raises(TypeError, match="does not support object"):
        _standalone_call_key((object(),))
    with pytest.raises(TypeError, match="Point"):
        _standalone_call_key((Point(1, 2),))


def test_static_standalone_call_key_covers_descriptor_predicates() -> None:
    backing = torch.empty(32, dtype=torch.float32)
    aligned = backing.as_strided((2, 3), (4, 1), storage_offset=0)
    unaligned = backing.as_strided((2, 3), (4, 1), storage_offset=1)
    aligned_offset = backing.as_strided((2, 3), (4, 1), storage_offset=4)
    other_aligned = torch.empty_strided((2, 3), (4, 1))

    assert aligned.data_ptr() % 16 == 0
    assert unaligned.data_ptr() % 16 != 0
    assert aligned_offset.data_ptr() % 16 == 0
    assert aligned_offset.storage_offset() != 0
    assert _standalone_call_key((aligned,)) == _standalone_call_key((unaligned,))

    def descriptor_key(tensor: torch.Tensor) -> tuple[object, ...]:
        return _standalone_call_key((tensor,), tensor_descriptor_guards=True)

    assert descriptor_key(aligned) == descriptor_key(other_aligned)
    assert descriptor_key(aligned) != descriptor_key(unaligned)
    assert descriptor_key(aligned) != descriptor_key(aligned_offset)


def test_aot_cache_canonicalizes_defaults_for_compile_get(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tensor = torch.empty(2)
    signature = inspect.signature(lambda x, metadata=(1, 2): x)

    def normalize_args(*args: object) -> tuple[object, ...]:
        bound = signature.bind(*args)
        bound.apply_defaults()
        return tuple(bound.args)

    kernel_api = SimpleNamespace(
        name="demo",
        _key_fn=None,
        normalize_args=normalize_args,
        specialization_key=lambda args: tuple(args),
    )
    bound_kernel = SimpleNamespace(
        kernel=kernel_api,
        _captured_heuristic=None,
        # Static shapes, whatever HELION_STATIC_SHAPES says: the cache then
        # reads no guard fact of the compile environment, and this stub's
        # holds the one switch that the cache sets for every binding.
        settings=Settings(static_shapes=True),
        env=SimpleNamespace(
            per_call_facts_released=False,
            backend=SimpleNamespace(reads_aot_export_facts=False),
        ),
        host_function=SimpleNamespace(
            device_ir=SimpleNamespace(rows_beside_wider_ones=set())
        ),
        # The spec of a binding whose kernel has the AOT cache by default.
        config_spec=SimpleNamespace(
            cute_flash_search_enabled=False,
            unversioned_aot_code=True,
            # A backend that leaves no config to the caller.
            backend=SimpleNamespace(
                config_is_left_to_the_caller=lambda spec, config: False
            ),
        ),
        is_cacheable=lambda: True,
    )
    autotuner = SimpleNamespace(
        kernel=bound_kernel,
        config_spec=bound_kernel.config_spec,
        settings=bound_kernel.settings,
        args=(tensor,),
        _benchmark_provider_cls=LocalBenchmarkProvider,
        _benchmark_prelude=None,
    )
    monkeypatch.setenv("HELION_AOT_MODE", "compile")
    monkeypatch.setattr(aot_cache_module, "get_aot_data_dir", lambda: tmp_path)
    monkeypatch.setattr(
        aot_cache_module,
        "get_hardware_info",
        lambda: SimpleNamespace(hardware_id="test-hardware"),
    )

    cache = AOTAutotuneCache(autotuner)
    assert cache.args == (tensor, (1, 2))
    assert bound_kernel.env.per_call_facts_released
    compiled: list[bool] = []
    selected_args: list[tuple[object, ...]] = []
    config = Config(block_sizes=[16])
    cache._validate_bundle = Mock()
    cache._can_reuse = Mock(return_value=True)
    model = tmp_path / "model.py"
    model.write_bytes(b"# model")
    cache._find_heuristic_file = lambda: model

    def compile_snapshot(
        *, snapshot: tuple[Path, bytes], selected_config: Config
    ) -> None:
        assert snapshot == (model, b"# model")
        assert selected_config is config
        compiled.append(True)

    cache._maybe_run_compile = compile_snapshot

    def get_config(args: tuple[object, ...], *, snapshot: tuple[Path, bytes]) -> Config:
        assert snapshot == (model, b"# model")
        selected_args.append(args)
        return config

    cache._get_heuristic_config = get_config
    assert cache.get() is config
    assert compiled == [True]
    assert selected_args == [(tensor, (1, 2))]


@pytest.mark.parametrize("reads", [False, True])
@pytest.mark.parametrize("dtypes_enforced", [False, True])
@pytest.mark.parametrize("rows", [set(), {1}])
def test_an_aot_hold_drops_compiled_code_only_where_code_generation_reads_it(
    reads: bool, dtypes_enforced: bool, rows: set[int]
) -> None:
    """An AOT cache holds a binding to the code that an export launches.
    What the binding compiled before is dropped where code generation reads
    the hold, and stays where it does not: there the same code would only be
    compiled again.  The backend says whether it reads the residue, the
    guard-fact and the per-call-fact switches; host code generation, which
    every backend shares, reads the dtype switch, so the hold that first
    takes the dtypes drops the code of any backend.  So does a kernel with
    ``rows`` that roll beside a wider one: an export refuses their loop."""
    bound = SimpleNamespace(
        config_spec=SimpleNamespace(
            unversioned_aot_code=False,
            unversioned_aot_owner=False,
            seeds_rest_on_addresses=False,
        ),
        settings=SimpleNamespace(static_shapes=False),
        env=SimpleNamespace(
            guard_facts_enforced=True,
            input_dtypes_enforced=dtypes_enforced,
            per_call_facts_released=False,
            backend=SimpleNamespace(reads_aot_export_facts=reads),
        ),
        host_function=SimpleNamespace(
            device_ir=SimpleNamespace(rows_beside_wider_ones=rows)
        ),
        _forget_compiled_configs=Mock(),
    )
    cache = object.__new__(AOTAutotuneCache)
    cache.kernel = bound
    cache._hold_to_exported_code(bound)
    assert bound.config_spec.unversioned_aot_owner
    assert not bound.env.guard_facts_enforced
    assert not bound.env.input_dtypes_enforced
    assert bound.env.per_call_facts_released
    dropped = reads or dtypes_enforced or bool(rows)
    assert bound._forget_compiled_configs.call_count == int(dropped)
    # The Triton backend generates the same device code either way, but for those rows.
    assert not get_backend("triton").reads_aot_export_facts


def test_standalone_helper_name_in_literal_is_not_a_dependency(tmp_path: Path) -> None:
    source = 'def label(x):\n    return "helion_triton_helpers.device_error"\n'
    path = generate_standalone_file("label", [source], "", tmp_path)
    module = runpy.run_path(str(path))
    assert module["label"](None) == "helion_triton_helpers.device_error"
    assert "helion_triton_helpers" not in module


def test_standalone_class_local_helper_name_is_not_a_dependency(tmp_path: Path) -> None:
    source = (
        "class Label:\n"
        "    hint: helion_triton_helpers\n"
        "    helion_triton_helpers = 'local'\n"
        "    value = helion_triton_helpers.upper()\n"
        "def label(x):\n"
        "    return Label.value\n"
    )
    path = generate_standalone_file("label", [source], "", tmp_path)
    module = runpy.run_path(str(path))
    assert module["label"](None) == "LOCAL"
    assert "helion_triton_helpers" not in module


@onlyBackends(["triton"])
def test_standalone_resolves_device_helpers_in_their_own_scope(tmp_path: Path) -> None:
    pytest.importorskip("triton")
    source = (
        "def length(helion_triton_helpers):\n"
        "    return helion_triton_helpers.size(0)\n"
        "def nested(helion_triton_helpers):\n"
        "    return lambda: helion_triton_helpers.size(0)\n"
        "def check():\n"
        "    return helion_triton_helpers.device_error('overflow')\n"
        "alias = helion_triton_helpers\n"
    )
    path = generate_standalone_file("length", [source], "", tmp_path)
    module = runpy.run_path(str(path))
    x = torch.empty(7)
    assert module["length"](x) == module["nested"](x)() == 7
    assert isinstance(module["helion_triton_helpers"], ModuleType)
    assert (
        module["alias"].max_propagate_nan
        is module["helion_triton_helpers"].max_propagate_nan
    )
    with pytest.raises(ValueError, match="unsupported standalone Triton helpers.*size"):
        generate_standalone_file(
            "length", [source.replace(".device_error(", ".size(")], "", tmp_path
        )


def test_standalone_preserves_cute_launcher_import(tmp_path: Path) -> None:
    output = generate_standalone_file(
        "demo",
        [
            (
                "from __future__ import annotations\n"
                "from helion.runtime import default_cute_launcher as "
                "_default_cute_launcher\n\n"
                "def demo(x, *, _launcher=_default_cute_launcher):\n"
                "    return x\n"
            )
        ],
        "",
        tmp_path,
    )

    source = output.read_text()
    assert (
        "from helion.runtime import default_cute_launcher as _default_cute_launcher"
        in source
    )


def _standalone_cache() -> AOTAutotuneCache:
    cache = object.__new__(AOTAutotuneCache)
    cache._model_device = None
    # These legacy fixtures use a mocked code generator with no backend restrictions.
    cache._validate_bundle = Mock()
    cache._left_to_the_tuner = lambda config: config
    return cache


@pytest.mark.parametrize(
    "descriptor_config",
    [
        {"block_sizes": [16], "indexing": "tensor_descriptor"},
        {"block_sizes": [16], "atomic_indexing": ["tensor_descriptor"]},
    ],
)
def test_dynamic_standalone_rejects_tensor_descriptors_before_codegen(
    tmp_path: Path,
    descriptor_config: dict[str, object],
) -> None:
    source_path = tmp_path / "source.py"
    source_path.write_text("def demo(x):\n    return x\n")
    namespace: dict[str, object] = {}
    exec(compile(source_path.read_text(), str(source_path), "exec"), namespace)
    kernel_function = namespace["demo"]
    heuristic_path = tmp_path / "_helion_aot_demo_cuda_sm100.py"
    heuristic_path.write_text(f"CONFIGS = [{descriptor_config!r}]\n")
    normalized: list[Config] = []
    codegen_calls: list[Config] = []

    def normalize(config: Config) -> Config:
        normalized.append(config)
        return config

    cache = _standalone_cache()
    cache.data_dir = tmp_path
    cache.hardware_id = "test-hardware"
    cache.kernel = SimpleNamespace(
        settings=SimpleNamespace(static_shapes=False),
        kernel=SimpleNamespace(name="demo", __code__=kernel_function.__code__),
        _normalized_config_copy=normalize,
        _unsearched_config=lambda config, report=False: config,
        _unsearched_overrides_identity=lambda: None,
        to_triton_code=lambda config: codegen_calls.append(config),
    )
    cache._find_heuristic_file = lambda: heuristic_path

    AOTAutotuneCache.clear_caches()
    with pytest.raises(exc.InvalidAPIUsage, match="dynamic standalone AOT"):
        cache._maybe_run_compile()
    assert len(normalized) == 1
    assert codegen_calls == []
    assert not AOTAutotuneCache._compiled_kernels
    assert not (tmp_path / "source_demo_standalone.py").exists()
    AOTAutotuneCache.clear_caches()


_HELD_DESCRIPTORS = '{"indexing": "tensor_descriptor"}'


def test_dynamic_standalone_descriptor_check_reads_the_config_the_kernel_compiles(
    tmp_path: Path,
) -> None:
    # The tuning data stores a pointer config, and the backend holds the
    # kernel's unsearched configs to an override that selects descriptor
    # indexing (stubbed). The export compiles the changed config, so the
    # descriptor check reads that one: the dynamic export is rejected before
    # code generation.
    changed = Config(block_sizes=[16], indexing="tensor_descriptor")
    compiled: list[Config] = []
    cache = _stub_export_cache(
        tmp_path,
        heuristic="CONFIGS = [{'block_sizes': [16], 'indexing': 'pointer'}]\n",
    )
    cache.kernel.to_triton_code = compiled.append
    cache.kernel._unsearched_config = lambda config, report=False: changed
    cache.kernel._unsearched_overrides_identity = lambda: _HELD_DESCRIPTORS

    AOTAutotuneCache.clear_caches()
    try:
        with pytest.raises(exc.InvalidAPIUsage, match="dynamic standalone AOT"):
            cache._maybe_run_compile()
        assert compiled == []
        assert not (tmp_path / "source_demo_standalone.py").exists()
    finally:
        AOTAutotuneCache.clear_caches()


def test_a_static_export_under_held_overrides_keeps_its_calls_in_one_entry(
    tmp_path: Path,
) -> None:
    # The tuning data stores a pointer config, and the backend's hook, which
    # answers by the binding, selects descriptor indexing for one call of
    # the kernel and leaves the config alone for another (stubbed: by the
    # size of the argument). Under held overrides every call still needs
    # guards, and both calls must remain in the same file.
    output_path = tmp_path / "source_demo_standalone.py"
    held: list[str | None] = [None]
    cache = _stub_export_cache(
        tmp_path,
        static=True,
        heuristic="CONFIGS = [{'block_sizes': [16], 'indexing': 'pointer'}]\n",
    )
    cache.kernel.to_triton_code = lambda config: _stub_code(
        1000 * (config.indexing == "tensor_descriptor") + cache.args[0].size(0)
    )
    cache.kernel._unsearched_config = lambda config, report=False: (
        Config(block_sizes=[16], indexing="tensor_descriptor")
        if held[0] is not None and cache.args[0].size(0) == 3
        else config
    )
    cache.kernel._unsearched_overrides_identity = lambda: held[0]

    def exported(size: int) -> int:
        _bind_static_export_inputs(cache, torch.empty(size))
        cache._maybe_run_compile()
        return _call_exported(output_path, size)

    def entries() -> list[tuple[str | bool, str | bool, int]]:
        # Of each entry: its descriptor guards, what its kernel holds, and
        # the number of its variants.
        return [
            (
                all(v.tensor_descriptor_guards for v in variants.values()),
                key[-1],
                len(variants),
            )
            for key, variants in AOTAutotuneCache._compiled_kernel_variants.items()
        ]

    AOTAutotuneCache.clear_caches()
    try:
        # Without held overrides neither pointer variant needs a guard.
        assert [exported(2), exported(3)] == [2, 3]
        assert entries() == [(False, "", 2)]
        held[0] = _HELD_DESCRIPTORS
        assert [exported(2), exported(3)] == [2, 1003]
        assert entries()[1:] == [(True, _HELD_DESCRIPTORS, 2)]
        # The call the hook left alone is still dispatched to its variant,
        # and a tensor the descriptor predicates set apart has none.
        assert _call_exported(output_path, 2) == 2
        module = runpy.run_path(str(output_path))
        with pytest.raises(ValueError, match="No standalone variant"):
            module["demo"](torch.empty(4)[1:])
    finally:
        AOTAutotuneCache.clear_caches()


@skipIfRefEager("generates code, which ref mode does not build")
@onlyBackends(["triton"])
@pytest.mark.parametrize(
    "source_kind",
    [
        "tensor-size",
        "aliased-tensor-size",
        "integer",
        "tuple-item",
        "attribute",
        "constexpr",
    ],
)
def test_dynamic_standalone_checks_baked_inputs(
    tmp_path: Path, source_kind: str
) -> None:
    class Pair(NamedTuple):
        first: int
        second: int

    scalar = source_kind not in ("tensor-size", "aliased-tensor-size")
    aliased = source_kind == "aliased-tensor-size"
    source = tmp_path / "source.py"
    expression = {
        "integer": "hl.specialize(x)",
        "tuple-item": "hl.specialize(x[0])",
        "attribute": "hl.specialize(x.first)",
        "constexpr": "x",
    }.get(source_kind, "hl.specialize(x.size(0))")
    source.write_text(
        "import helion.language as hl\n"
        f"def fixed(owner, x{': hl.constexpr' if source_kind == 'constexpr' else ''}, out):\n"
        f"    n = {expression}\n"
        "    for _ in hl.grid(1):\n"
        "        out[0] = n\n"
    )
    kernel = helion.kernel(load_generated_module(source).fixed, static_shapes=False)
    n = 7 if scalar or aliased else 2**31 + 7
    out = torch.full((1,), -1, dtype=torch.int64)

    def input_value(n):
        if source_kind == "tuple-item":
            return (n, 2)
        if source_kind == "attribute":
            return Pair(n, 2)
        return n if scalar else torch.empty(n, 0)

    value = input_value(n)
    owner = value if aliased else torch.empty(3)
    args = (owner, value, out)
    model = tmp_path / "model.py"
    model.write_text("CONFIGS = [{}]\n")
    with (
        cpu_render_target(),
        patch(
            "helion.autotuner.aot_cache.get_hardware_info",
            return_value=HardwareInfo(
                device_kind="cuda",
                hardware_name="CPU proof",
                runtime_version="13.0",
                compute_capability="sm100",
            ),
        ),
    ):
        cache = AOTAutotuneCache(BaseSearch(cpu_bind(kernel, args), args))
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            cache._maybe_run_compile()
    run = load_generated_module(tmp_path / "source_fixed_standalone.py").fixed
    run(*args, _launcher=interpret_triton_kernel)
    assert out.item() == n
    if aliased:
        # The two positions may separate when the substituted dimension still agrees.
        run(owner, torch.empty(n, 0), out, _launcher=interpret_triton_kernel)
        assert out.item() == n
    hold = Mock()
    mismatches = (
        (input_value(15), input_value(7.0))
        if scalar
        else (torch.empty(15 if aliased else 7, 0),)
    )
    for mismatch in mismatches:
        with pytest.raises(ValueError, match="specialized input value"):
            run(owner=owner, x=mismatch, out=out, _launcher=hold)
    hold.assert_not_called()


@skipIfRefEager("executes a generated standalone module")
@onlyBackends(["triton"])
def test_dynamic_standalone_checks_zero_predicates(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    source.write_text(
        "import helion.language as hl\n"
        "def metadata(view, x, out):\n"
        "    at_start = bool(x.storage_offset() == 0)\n"
        "    for i in hl.grid(out.size(0)):\n"
        "        out[i] = max(x.size(0), 1) + max(x.stride(0), 1) + at_start\n"
    )
    kernel = helion.kernel(load_generated_module(source).metadata, static_shapes=False)
    out = torch.empty(1, dtype=torch.int32)
    # Converting the view first memoizes x as view._base. The guard
    # belongs to x even when a later call passes independent tensors.
    base = torch.empty(4)
    args = (base[:0], base, out)
    model = tmp_path / "model.py"
    model.write_text("CONFIGS = [{}]\n")
    with (
        cpu_render_target(),
        patch(
            "helion.autotuner.aot_cache.get_hardware_info",
            return_value=HardwareInfo("cuda", "CPU proof", "13.0", "sm100"),
        ),
    ):
        cache = AOTAutotuneCache(BaseSearch(cpu_bind(kernel, args), args))
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            cache._maybe_run_compile()
    run = load_generated_module(tmp_path / "source_metadata_standalone.py").metadata
    view = torch.empty(0)
    for n in (1, 5):
        run(
            view,
            torch.empty_strided((n,), (2,)),
            out,
            _launcher=interpret_triton_kernel,
        )
        assert out.item() == n + 3
    hold = Mock()
    for other in (torch.empty(0), torch.empty(1).expand(4), torch.empty(5)[1:]):
        with pytest.raises(ValueError, match="specialized input value"):
            run(view=view, x=other, out=out, _launcher=hold)
    hold.assert_not_called()


@skipIfRefEager("generates code, which ref mode does not build")
@onlyBackends(["triton"])
@pytest.mark.parametrize(
    ("value", "different"),
    [
        (None, 17),
        (7, 17),
        (0.0, -0.0),
        tuple(
            struct.unpack("!d", bytes.fromhex(payload))[0]
            for payload in ("7ff8000000000001", "7ff8000000000002")
        ),
        (torch.Size((4, 8)), torch.Size((4, 9))),
        pytest.param(range(3), None, id="unsupported-range"),
    ],
)
def test_standalone_constexpr_observes_the_bound_literal(
    tmp_path: Path, value, different
):
    source = tmp_path / "source.py"
    source.write_text(
        "import helion.language as hl\n"
        "def fixed(out, value: hl.constexpr):\n"
        "    for i in hl.grid(1):\n"
        "        out[i] = 23\n"
    )
    kernel = helion.kernel(load_generated_module(source).fixed, static_shapes=False)
    out = torch.zeros(1, dtype=torch.int64)
    args = (out, hl.constexpr(value))
    model = tmp_path / "model.py"
    model.write_text("CONFIGS = [{}]\n")
    with (
        cpu_render_target(),
        patch(
            "helion.autotuner.aot_cache.get_hardware_info",
            return_value=HardwareInfo("cuda", "CPU proof", "13.0", "sm100"),
        ),
    ):
        bound = cpu_bind(kernel, args)
        cache = AOTAutotuneCache(BaseSearch(bound, args))
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            if isinstance(value, range):
                artifact = tmp_path / "source_fixed_standalone.py"
                artifact.write_text("# previous export\n")
                with pytest.raises(
                    exc.InvalidAPIUsage, match="constexpr argument 'value'"
                ):
                    cache._maybe_run_compile()
                assert artifact.read_text() == "# previous export\n"
                return
            cache._maybe_run_compile()
    assert _constexpr_key(value) != _constexpr_key(different)
    run = load_generated_module(tmp_path / "source_fixed_standalone.py").fixed
    for equal in (value, hl.constexpr(value)):
        out.fill_(-1)
        run(out, equal, _launcher=interpret_triton_kernel)
        assert out.item() == 23
    hold = Mock()
    for other in (different, hl.constexpr(different)):
        with pytest.raises(ValueError, match="specialized input value"):
            run(out, other, _launcher=hold)
    hold.assert_not_called()


@skipIfRefEager("generates code, which ref mode does not build")
@onlyBackends(["triton"])
def test_kernel_names_do_not_capture_device_or_dispatcher_globals(
    tmp_path: Path,
) -> None:
    def tl_math(x):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = torch.sin(x[tile])
        return out

    def getattr(x):  # noqa: A001 - shadow a builtin read by a user snippet
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            value = x[tile]
            out[tile] = hl.inline_triton(
                "{0}.to(getattr({0}, 'dtype'))", [value], value
            )
        return out

    def tuple(x):  # noqa: A001 - shadow the dispatcher's builtin
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] + 1
        return out

    def tensor_descriptor(x):
        out = torch.empty_like(x)
        for tile in hl.tile(x.size(0)):
            out[tile] = x[tile] - 1
        return out

    x = torch.linspace(-1, 1, 64)
    for fn, expected in (
        (tl_math, x.sin()),
        (getattr, x),
        (tuple, x + 1),
        (tensor_descriptor, x - 1),
    ):
        name = fn.__name__
        with cpu_render_target():
            bound = cpu_bind(helion.kernel(fn, static_shapes=True), (x,))
            config = bound.config_spec.default_config()
            ordinary = bound.to_code(config)
            if fn is tl_math:
                assert "tl_math.sin(" in ordinary
                other = bound.to_code(Config(block_sizes=[32]))
                dynamic = generate_standalone_file(
                    name, [ordinary, other], "def key_tl_math(x): return 1\n", tmp_path
                )
                dispatch = load_generated_module(dynamic).tl_math
                torch.testing.assert_close(
                    dispatch(x=x, _launcher=interpret_triton_kernel), expected
                )
            standalone = bound.to_code(
                config, options=helion.OutputCodeOptions(allow_helion_deps=False)
            )
        aot = generate_standalone_file(
            name, [ordinary], "", tmp_path, dispatch_keys=[_standalone_call_key((x,))]
        )
        for kind, source in (
            ("ordinary", ordinary),
            ("standalone", standalone),
            ("aot", aot.read_text()),
        ):
            path = tmp_path / f"{name}_{kind}.py"
            path.write_text(source)
            module = load_generated_module(path)
            entry = vars(module)[name]
            assert entry.__name__ == name
            if kind != "aot":
                device = vars(module)[f"_helion_{name}"]
                assert device is entry.__globals__[f"_helion_{name}"]
                assert "x" in inspect.signature(entry).parameters
            actual = entry(x=x, _launcher=interpret_triton_kernel)
            torch.testing.assert_close(actual, expected)


@skipIfRefEager("generates code, which ref mode does not build")
@onlyBackends(["triton"])
def test_standalone_shifted_tile_inlines_its_host_grid_length(tmp_path: Path) -> None:
    @helion.kernel(backend="triton", static_shapes=False)
    def max(x, out):  # noqa: A001 - test the exported name
        for t in hl.tile(1, x.size(0)):
            out[t] = x[t]

    x = torch.arange(7)
    out = torch.full_like(x, -1)
    config = Config(block_sizes=[4])
    with cpu_render_target():
        bound = cpu_bind(max, (x, out))
        direct = bound.to_code(
            config, options=helion.OutputCodeOptions(allow_helion_deps=False)
        )
        ordinary = bound.to_code(config)
    assert "helion.runtime._grid_range_length(" in ordinary
    direct_path = tmp_path / "direct.py"
    direct_path.write_text(direct)
    aot = generate_standalone_file("max", [ordinary], "", tmp_path)
    for path in (direct_path, aot):
        assert not any(
            isinstance(node, ast.Import)
            and any(alias.name.split(".")[0] == "helion" for alias in node.names)
            or isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] == "helion"
            for node in ast.walk(ast.parse(path.read_text()))
        )
        out.fill_(-1)
        load_generated_module(path).max(x, out, _launcher=interpret_triton_kernel)
        torch.testing.assert_close(out, torch.tensor([-1, 1, 2, 3, 4, 5, 6]))


@skipIfRefEager("generates code, which ref mode does not build")
@onlyBackends(["triton"])
def test_standalone_loaded_range_links_its_device_overflow_check(
    tmp_path: Path,
) -> None:
    @helion.kernel(backend="triton", static_shapes=False)
    def write(lo, hi, out):
        for i in hl.grid(lo, hi):
            out[i] = i + 1

    lo, hi = torch.tensor(1), torch.tensor(4)
    out = torch.zeros(5, dtype=torch.int64)
    config = Config(block_sizes=[], pid_type="persistent_blocked")
    with cpu_render_target():
        bound = cpu_bind(write, (lo, hi, out))
        direct = bound.to_code(
            config, options=helion.OutputCodeOptions(allow_helion_deps=False)
        )
        ordinary = bound.to_code(config)
    assert "helion_triton_helpers.device_error(" in ordinary
    direct_path = tmp_path / "direct.py"
    direct_path.write_text(direct)
    aot = generate_standalone_file("write", [ordinary], "", tmp_path)
    for path in (direct_path, aot):
        mod = load_generated_module(path)
        from triton.language.core import is_builtin

        # Triton permits module globals in JIT code; SimpleNamespace works
        # in the interpreter but is refused by the native compiler.
        assert isinstance(mod.helion_triton_helpers, ModuleType)
        assert is_builtin(mod.helion_triton_helpers.device_error)
        out.zero_()
        with patch.object(mod.helion.runtime, "get_num_sm", return_value=1):
            mod.write(lo, hi, out, _launcher=interpret_triton_kernel)
        torch.testing.assert_close(out, torch.tensor([0, 2, 3, 4, 0]))


@pytest.mark.parametrize("expected_width", [0, None])
def test_dynamic_width_guard_preserves_keyword_heuristics(
    tmp_path: Path, expected_width: int | None
) -> None:
    # A public name must not shadow the builtins used by the linked width guard.
    path = generate_standalone_file(
        "max",
        [
            "def max(*args, **kwargs):\n    raise RuntimeError('failed config')\n",
            "def max(x):\n    return 1\n",
            "def max(x):\n    return 2\n",
        ],
        "def key_max(x):\n    return 1 + int(x.size(0) > 8)\n",
        tmp_path,
        expected_width=expected_width,
    )
    pick = runpy.run_path(str(path))["max"]
    for size, expected in ((7, 1), (15, 2)):
        x = torch.empty(size, 0)
        assert pick(x) == pick(x=x) == expected


@pytest.mark.parametrize("name", ["sum", "zip", "getattr", "type", "dataclasses"])
def test_dynamic_width_guard_checks_strided_views(tmp_path: Path, name: str) -> None:
    @dataclass
    class Payload:
        tensors: list[torch.Tensor]

    # The kernel's name can shadow a builtin or module used by the guard.
    path = generate_standalone_file(
        name, [f"def {name}(x): return 1\n"], "", tmp_path, expected_width=0
    )
    pick = runpy.run_path(str(path))[name]
    meta = torch.device("meta")
    near = torch.empty_strided((2, 2), (2**31 - 2, 1), device=meta)
    far = torch.empty_strided((2, 2), (2**31 - 1, 1), device=meta)
    assert pick(near) == pick(Payload([near])) == 1
    with pytest.raises(ValueError, match="requested index width"):
        pick(far)
    with pytest.raises(ValueError, match="requested index width"):
        pick(Payload([far]))


@skipIfRefEager("checks the compiled index type")
def test_dynamic_width_guard_on_contiguous_launch_inputs(tmp_path: Path) -> None:
    @helion.kernel(
        backend="pallas",
        pallas_interpret=True,
        debug_dtype_asserts=False,
        index_dtype=None,
        static_shapes=False,
    )
    def copy_view(x, out):
        for row in hl.tile(x.size(0)):
            out[row] = x[row]

    meta = torch.device("meta")
    far = torch.empty_strided((257,), (2**24,), device=meta)
    dense = torch.empty(far.shape, device=meta)
    bound = cpu_bind(copy_view, (far, dense))
    assert bound.env.index_dtype == torch.int32
    assert copy_view._specialization_key(far) == copy_view._specialization_key(dense)
    path = generate_standalone_file(
        "copy_view",
        ["def copy_view(x, out): return 1\n"],
        "",
        tmp_path,
        expected_width=0,
        use_strides=bound.env.backend.indexes_strided_inputs,
    )
    pick = runpy.run_path(str(path))["copy_view"]
    assert pick(far, dense) == 1
    with pytest.raises(ValueError, match="requested index width"):
        pick(torch.empty(2**31, device=meta), dense)


def test_ordinary_selector_keeps_its_imports_and_builtins(tmp_path: Path) -> None:
    # Neither child imports torch, and the public name shadows the model's int.
    path = generate_standalone_file(
        "int",
        ["def int(x):\n    return 16\n", "def int(x):\n    return 32\n"],
        "import torch\nfrom helion import Config\n"
        "def key_int(x):\n    return int(isinstance(x, torch.Tensor) and x.numel() > 4)\n",
        tmp_path,
    )
    original_import = __import__

    def forbid_helion(name, *args, **kwargs):
        if name.split(".")[0] == "helion":
            raise AssertionError("standalone selector imported Helion")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=forbid_helion):
        module = runpy.run_path(str(path))
        select = module["int"]
        assert select(torch.empty(3)) == 16
        assert select(x=torch.empty(8)) == 32
    assert "key_int" not in module and "torch" not in module


def test_standalone_uses_shipped_fp8_selector_helpers(tmp_path: Path) -> None:
    name = "dynamic_per_token_scaled_fp8_quant"
    model = (
        Path(__file__).resolve().parents[1]
        / "pretuned_kernels"
        / name
        / f"_helion_aot_{name}_cuda_sm100.py"
    )
    original = runpy.run_path(str(model))
    children = [
        f"def {name}(scale, x): return {i}" for i in range(len(original["_KEYS"]))
    ]
    path = generate_standalone_file(name, children, model.read_text(), tmp_path)
    module = runpy.run_path(str(path))
    for shape, expected in (((16, 4096), 13), ((3, 2100), 6)):
        x = torch.empty(1).expand(shape)
        assert module[name](None, x) == original[f"key_{name}"](None, x) == expected
    assert "_pick_index" not in module


def test_standalone_runs_shipped_scaled_mm_model_initialization(tmp_path: Path) -> None:
    model = (
        Path(__file__).resolve().parents[1]
        / "pretuned_kernels/scaled_mm/_helion_aot_scaled_mm_cuda_sm90.py"
    )
    original = runpy.run_path(str(model))
    children = [
        f"def scaled_mm(c, a, b): return {i}" for i in range(len(original["_KEYS"]))
    ]
    path = generate_standalone_file("scaled_mm", children, model.read_text(), tmp_path)
    select = runpy.run_path(str(path))["scaled_mm"]
    x = torch.empty(1)
    args = (None, x.expand(3, 2048), x.expand(2048, 4096))
    # The two initialization loops populate a sorted table. M=3 picks M=4.
    assert (
        select(*args)
        == original["key_scaled_mm"](*args)
        == original["_KEYS"].index((2048, 4096, 4))
    )


def test_standalone_uses_assigned_selector_and_table_writes(tmp_path: Path) -> None:
    model = (
        "import functools\nTABLE = {}\nTABLE[7] = 1\n"
        "def pick(x): return TABLE.get(x.numel(), 0)\n"
        "key_demo = functools.cache(pick)\n"
    )
    children = ["def demo(x): return 16", "def demo(x): return 32"]
    path = generate_standalone_file("demo", children, model, tmp_path)
    select = runpy.run_path(str(path))["demo"]
    assert select(torch.empty(6)) == 16
    assert select(torch.empty(7)) == 32
    # Namespace inspection could observe a seemingly unused Helion import.
    original = path.read_bytes()
    with pytest.raises(ValueError, match="requires a Helion import"):
        generate_standalone_file(
            "demo",
            children,
            "from helion import Config\n" + model + "vars()\n",
            tmp_path,
        )
    assert path.read_bytes() == original


def test_standalone_registers_private_selector_by_export_path(tmp_path: Path) -> None:
    # Dataclasses resolves annotations through sys.modules[cls.__module__].
    model = (
        "from __future__ import annotations\nfrom dataclasses import dataclass\n"
        "@dataclass\nclass Bucket:\n    n: int\n"
        "def key_demo(x): return int(x.numel() == Bucket(7).n)\n"
    )
    children = ["def demo(x): return 16", "def demo(x): return 32"]
    selectors = []
    for directory in (tmp_path / "a", tmp_path / "b"):
        path = generate_standalone_file("demo", children, model, directory)
        exported = runpy.run_path(str(path))
        assert exported["demo"](torch.empty(7)) == 32
        selectors.append(exported["_helion_aot_select"])
    assert selectors[0].__module__ != selectors[1].__module__
    for selector in selectors:
        assert sys.modules[selector.__module__].key_demo is selector


@skipIfRefEager("generates code, which ref mode does not build")
@onlyBackends(["triton"])
def test_compile_saved_model_with_training_only_helion_import(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "source.py"
    source.write_text(
        "import helion.language as hl\n"
        "def demo(x):\n"
        "    for t in hl.tile(x.size(0)):\n"
        "        x[t] = x[t] + 1\n"
    )
    kernel = helion.kernel(load_generated_module(source).demo, static_shapes=False)
    model = tmp_path / "model.py"
    model_source = (
        "from __future__ import annotations\nfrom dataclasses import dataclass\n"
        "MODEL_FILE = __file__\n"
        "CONFIGS = [{'block_sizes': [16]}, {'block_sizes': [32]}]\n"
        "@dataclass\nclass Bucket:\n    n: int\n"
        "def key_demo(x): return int(Bucket(7).n == x.numel())\n"
        "def autotune_demo(x):\n    from helion import Config\n    return Config(**CONFIGS[key_demo(x)])\n"
    )
    model.write_text(model_source)
    args = (torch.arange(7),)
    with (
        cpu_render_target(),
        patch(
            "helion.autotuner.aot_cache.get_hardware_info",
            return_value=HardwareInfo("cuda", "CPU proof", "13.0", "sm100"),
        ),
    ):
        cache = AOTAutotuneCache(BaseSearch(cpu_bind(kernel, args), args))
        path = tmp_path / "source_demo_standalone.py"
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            cache.mode = "compile"
            selected = cache.get()
            assert selected is not None and selected.block_sizes == [32]
            with (
                patch.object(cache, "_find_heuristic_file", return_value=None),
                patch.object(
                    AOTAutotuneCache, "_no_heuristic_warned", {(str(source), "demo")}
                ),
            ):
                cache.get()
                assert (
                    "No heuristic for 'demo', skipping standalone compile"
                    in caplog.text
                )
            saved = AOTAutotuneCache._heuristic_modules[model]
            assert sys.modules[saved.Bucket.__module__] is saved
            assert Path(saved.MODEL_FILE) == model
            deployed = load_generated_module(path)
            selector = deployed._helion_aot_select
            assert Path(sys.modules[selector.__module__].MODEL_FILE) == path
            assert selector(*args) == 1 and selector(torch.empty(8)) == 0
            deployed.demo(*args, _launcher=interpret_triton_kernel)
            torch.testing.assert_close(args[0], torch.arange(1, 8))
            original = path.read_bytes()
            for nonportable in (
                model_source
                + "import importlib\nruntime = importlib.import_module('helion')\n",
                model_source.replace(
                    "return int(Bucket(7).n == x.numel())", "return autotune_demo(x)"
                ),
            ):
                AOTAutotuneCache.clear_caches()
                model.write_text(nonportable)
                with pytest.raises(ValueError, match="requires a Helion import"):
                    cache._maybe_run_compile()
                assert path.read_bytes() == original


def test_dynamic_standalone_selects_on_portable_user_key(tmp_path: Path) -> None:
    def size_key(x: torch.Tensor) -> tuple[int, torch.dtype]:
        return x.numel(), x.dtype

    children = ["def choose(x):\n    return 16", "def choose(x):\n    return 32"]
    selector = "def key_choose(n, width):\n    return int(n > 3 and width == 2)"
    path = generate_standalone_file(
        "choose", children, selector, tmp_path, user_key=size_key
    )
    choose = runpy.run_path(str(path))["choose"]
    assert choose(x=torch.empty(8, dtype=torch.int16)) == 32
    assert choose(torch.empty(3, dtype=torch.int16)) == 16
    assert choose(torch.empty(8, dtype=torch.int32)) == 16

    original = path.read_bytes()
    with pytest.raises(StructuralPolicyError, match="named function"):
        generate_standalone_file(
            "choose", children, selector, tmp_path, user_key=lambda x: x.numel()
        )
    assert path.read_bytes() == original


def test_standalone_key_captures_nested_globals_without_helion(tmp_path: Path) -> None:
    def count_large_dims(x):
        return sum(d > _STANDALONE_KEY_LIMIT for d in x.shape)

    def needs_helion(x):
        return helion.cdiv(x.numel(), 8)

    def runtime_import(x):
        return importlib.import_module("helion").cdiv(x.numel(), 8)

    def indirect(x):
        return x.numel() + globals().get("_STANDALONE_KEY_LIMIT", 0)

    def qualified(x):
        return x.numel() + builtins.globals().get("_STANDALONE_KEY_LIMIT", 0)

    def imported(x):
        from builtins import globals as namespace

        return x.numel() + namespace().get("_STANDALONE_KEY_LIMIT", 0)

    def typed_key(x):
        if TYPE_CHECKING:
            from helion import Config

            assert Config is not None
        return builtins.len(x)

    children = ["def choose(x): return 16", "def choose(x): return 32"]
    selector = "def key_choose(count): return int(count > 1)"
    path = generate_standalone_file(
        "choose", children, selector, tmp_path, user_key=count_large_dims
    )
    choose = runpy.run_path(str(path))["choose"]
    assert choose(torch.empty(8, 4)) == 32
    assert choose(torch.empty(8, 3)) == 16
    path = generate_standalone_file(
        "choose", children, selector, tmp_path, user_key=typed_key
    )
    assert runpy.run_path(str(path))["choose"](torch.empty(4)) == 32
    original = path.read_bytes()
    for key, reason in (
        (needs_helion, "requires a Helion import"),
        (runtime_import, "requires a Helion import"),
        (indirect, "inspects its namespace"),
        (qualified, "inspects its namespace"),
        (imported, "inspects its namespace"),
    ):
        with pytest.raises(StructuralPolicyError, match=reason):
            generate_standalone_file(
                "choose", children, selector, tmp_path, user_key=key
            )
        assert path.read_bytes() == original


def test_dynamic_standalone_still_accepts_pointer_config(tmp_path: Path) -> None:
    source_path = tmp_path / "source.py"
    source_path.write_text("def demo(x):\n    return x\n")
    namespace: dict[str, object] = {}
    exec(compile(source_path.read_text(), str(source_path), "exec"), namespace)
    kernel_function = namespace["demo"]
    heuristic_path = tmp_path / "_helion_aot_demo_cuda_sm100.py"
    heuristic_path.write_text(
        "import functools\n"
        "@functools.cache\n"
        "def autotune_demo(x):\n"
        "    _C = [{'block_sizes': [16], 'indexing': 'pointer'}]\n"
        "    return _C[0]\n"
    )
    codegen_calls: list[Config] = []

    def to_triton_code(config: Config) -> str:
        codegen_calls.append(config)
        return "from __future__ import annotations\n\ndef demo(x):\n    return x\n"

    class BoundKernelStub(SimpleNamespace):
        """Support weak references like the bound kernel the cache stores."""

    cache = _standalone_cache()
    cache.data_dir = tmp_path
    cache.hardware_id = "test-hardware"
    cache.kernel = BoundKernelStub(
        settings=SimpleNamespace(
            static_shapes=False, index_dtype=None, backend="triton"
        ),
        host_function=SimpleNamespace(constexpr_args={}),
        env=SimpleNamespace(
            index_dtype=torch.int32,
            wide_empty_grid=False,
            backend=get_backend("triton"),
            specialized_vars=set(),
            input_zero_checks={},
            without_storage_facts=contextlib.nullcontext,
            without_per_call_facts=lambda *, static_aot=False: contextlib.nullcontext(),
        ),
        kernel=SimpleNamespace(
            name="demo",
            __code__=kernel_function.__code__,
            normalize_args=lambda *args: args,
        ),
        _normalized_config_copy=lambda config: config,
        _unsearched_config=lambda config, report=False: config,
        _unsearched_overrides_identity=lambda: None,
        to_triton_code=to_triton_code,
    )
    cache._find_heuristic_file = lambda: heuristic_path

    AOTAutotuneCache.clear_caches()
    cache.args = (torch.empty(7, 0),)
    with (
        patch.object(
            cache.kernel, "to_triton_code", side_effect=RuntimeError("bad config")
        ),
        pytest.raises(RuntimeError, match="bad config"),
    ):
        cache._maybe_run_compile()
    assert not AOTAutotuneCache._compiled_kernels
    assert not (tmp_path / "source_demo_standalone.py").exists()
    cache._maybe_run_compile()
    assert len(codegen_calls) == 1
    path = tmp_path / "source_demo_standalone.py"
    demo = runpy.run_path(str(path))["demo"]
    assert demo(x=cache.args[0]) is cache.args[0]
    with pytest.raises(ValueError, match="No standalone variant"):
        demo(x=torch.empty(2**31 + 7, 0))
    # A partially compiled file may already serve a successful child, but
    # requesting the export again must still retry its previously failed child.
    AOTAutotuneCache.clear_caches()
    heuristic_path.write_text(
        "CONFIGS = [{'block_sizes': [16]}, {'block_sizes': [32]}]\n"
        "def key_demo(x): return int(x.shape[0] > 7)\n"
    )

    def first_attempt(config):
        if config.block_sizes[0] == 32:
            raise RuntimeError("transient compile failure")
        return to_triton_code(config)

    with patch.object(cache.kernel, "to_triton_code", side_effect=first_attempt):
        cache._maybe_run_compile()
    partial = runpy.run_path(str(path))["demo"]
    assert partial(cache.args[0]) is cache.args[0]
    other = torch.empty(8, 0)
    with pytest.raises(RuntimeError, match="failed to compile"):
        partial(other)

    def second_attempt(config):
        if config.block_sizes[0] == 16:
            raise RuntimeError("previously compiled child is temporarily unavailable")
        return to_triton_code(config)

    with patch.object(cache.kernel, "to_triton_code", side_effect=second_attempt):
        cache._maybe_run_compile()
    recovered = runpy.run_path(str(path))["demo"]
    assert recovered(other) is other and recovered(cache.args[0]) is cache.args[0]

    def bind_mode(static: bool) -> None:
        cache.kernel.settings.static_shapes = static
        cache.kernel.kernel = helion.kernel(kernel_function, static_shapes=static)
        if static:
            _bind_static_export_inputs(cache, *cache.args)

    # Alternate full publications at the same path, including hits on both
    # in-memory caches. The file must always dispatch the last requested mode.
    with patch.object(cache, "_get_heuristic_config", return_value=Config()):
        for static in (True, False, True, False):
            bind_mode(static)
            if static:
                cache._maybe_run_compile()
            else:
                with patch.object(
                    cache.kernel, "to_triton_code", side_effect=second_attempt
                ):
                    cache._maybe_run_compile()
            exported = runpy.run_path(str(path))["demo"]
            if static:
                with pytest.raises(ValueError, match="No standalone variant"):
                    exported(other)
            else:
                assert (
                    exported(other) is other
                    and exported(cache.args[0]) is cache.args[0]
                )

    # An incomplete dispatcher displaced by a static one is no longer active.
    # A different dynamic binding may publish its own partial, without serving
    # the first binding's output or inheriting its working children.
    AOTAutotuneCache.clear_caches()
    with patch.object(cache.kernel, "to_triton_code", side_effect=first_attempt):
        cache._maybe_run_compile()
    bind_mode(True)
    with patch.object(cache, "_get_heuristic_config", return_value=Config()):
        cache._maybe_run_compile()
    bind_mode(False)
    cache.kernel = BoundKernelStub(**vars(cache.kernel))
    with patch.object(cache.kernel, "to_triton_code", side_effect=second_attempt):
        cache._maybe_run_compile()
    displaced = runpy.run_path(str(path))["demo"]
    assert displaced(other) is other
    with pytest.raises(RuntimeError, match="failed to compile"):
        displaced(cache.args[0])
    cache._maybe_run_compile()

    # A completed previous file cannot admit an unrelated binding's cache hit.
    cache.kernel = BoundKernelStub(**vars(cache.kernel))
    replacement = "def demo(x): return 123"
    with patch.object(cache.kernel, "to_triton_code", return_value=replacement):
        cache._maybe_run_compile()
    assert runpy.run_path(str(path))["demo"](other) == 123

    def alternative_key(x):
        return x.numel()

    previous = path.read_bytes()
    with (
        patch.object(
            cache.kernel.kernel, "_aot_user_key", alternative_key, create=True
        ),
        pytest.raises(StructuralPolicyError, match="same custom key"),
    ):
        cache._maybe_run_compile()
    assert path.read_bytes() == previous
    cache.kernel.settings.index_dtype = torch.int32
    with pytest.raises(StructuralPolicyError, match="same index dtype"):
        cache._maybe_run_compile()
    AOTAutotuneCache.clear_caches()
    cache.kernel.settings.index_dtype = None
    cache.kernel.env.index_dtype = torch.int64
    cache.args = (torch.empty(2**31 + 7, 0),)
    cache._maybe_run_compile()
    small = torch.empty(7, 0)
    assert runpy.run_path(str(path))["demo"](small) is small
    AOTAutotuneCache.clear_caches()


def _bind_static_export_inputs(cache: AOTAutotuneCache, *args: object) -> None:
    # Only the generated child is stubbed; use the kernel's real binding signature.
    cache.args = args
    if not hasattr(cache.kernel, "env"):
        cache.kernel.env = SimpleNamespace(
            specialized_vars=set(),
            input_zero_checks={},
            without_storage_facts=contextlib.nullcontext,
            without_per_call_facts=lambda *, static_aot=False: contextlib.nullcontext(),
        )
        cache.kernel.host_function = None
    kernel = cache.kernel.kernel
    cache.kernel._base_spec_key = kernel._base_specialization_key(
        kernel.normalize_args(*args)
    )


def test_static_export_rejects_a_layout_changed_by_the_dispatcher_key(
    tmp_path: Path,
) -> None:
    class ResizeOnShape(torch.Tensor):
        @property
        def shape(self):
            # The signature reads size(). The standalone key reads shape.
            self.resize_(32)
            return super().shape

    cache = _stub_export_cache(tmp_path, static=True)
    cache.kernel.to_triton_code = lambda config: _stub_code(16)
    x = torch.empty(16).as_subclass(ResizeOnShape)
    _bind_static_export_inputs(cache, x)
    with pytest.raises(exc.InvalidAPIUsage, match="input tensor layout changed"):
        cache._compile_current_static_shape(
            cache._find_heuristic_file(), "demo", configs=[]
        )
    assert x.size() == (16,)  # Only the export's shallow copy was resized.
    assert not (tmp_path / "source_demo_standalone.py").exists()


def test_static_aot_compile_accumulates_observed_shapes(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "source.py"
    source_path.write_text("def demo(x, metadata=(1, 2)):\n    return x\n")
    namespace: dict[str, object] = {}
    exec(compile(source_path.read_text(), str(source_path), "exec"), namespace)
    kernel_function = namespace["demo"]
    heuristic_path = tmp_path / "_helion_aot_demo_cuda_sm100.py"
    heuristic_path.write_text("def autotune_demo(*args):\n    return {}\n")
    output_path = tmp_path / "source_demo_standalone.py"
    config = Config(block_sizes=[16])

    cache = _standalone_cache()
    cache.data_dir = tmp_path
    cache.hardware_id = "test-hardware"

    def get_heuristic_config(args: tuple[object, ...]) -> Config:
        assert args[1] == (1, 2)
        return config

    cache._get_heuristic_config = get_heuristic_config

    def to_triton_code(_config: Config) -> str:
        size = cache.args[0].size(0)
        return (
            "from __future__ import annotations\n\n"
            "def demo(x, metadata=(1, 2)):\n"
            f"    return {size}\n"
        )

    cache.kernel = SimpleNamespace(
        kernel=helion.kernel(kernel_function, static_shapes=True),
        _unsearched_config=lambda config, report=False: config,
        _unsearched_overrides_identity=lambda: None,
        to_triton_code=to_triton_code,
    )

    def compile_shapes(sizes: tuple[int, ...]) -> str:
        AOTAutotuneCache.clear_caches()
        for size in sizes:
            _bind_static_export_inputs(cache, torch.empty(size))
            cache._compile_current_static_shape(heuristic_path, "demo")
            assert output_path.exists()
        return output_path.read_text()

    forward_source = compile_shapes((2, 3))
    reverse_source = compile_shapes((3, 2))
    assert forward_source == reverse_source
    module = _load_generated(output_path, "test_static_aot_compile")
    assert module.demo(torch.empty(2)) == 2
    assert module.demo(x=torch.empty(2)) == 2
    assert module.demo(torch.empty(3)) == 3
    with pytest.raises(ValueError, match="No standalone variant"):
        module.demo(torch.empty(4))

    cache.kernel.to_triton_code = lambda _config: (
        "from __future__ import annotations\n\ndef demo(x):\n    return 99\n"
    )
    with pytest.raises(RuntimeError, match="value-derived compile-time metadata"):
        cache._compile_current_static_shape(heuristic_path, "demo")

    prior_source = output_path.read_text()
    _bind_static_export_inputs(cache, torch.empty(4))

    def fail_compile(_config: Config) -> str:
        raise ValueError("compile failed")

    cache.kernel.to_triton_code = fail_compile
    with pytest.raises(RuntimeError, match="variant failed to compile"):
        cache._compile_current_static_shape(heuristic_path, "demo")
    assert output_path.read_text() == prior_source
    AOTAutotuneCache.clear_caches()


def test_a_second_plain_dynamic_call_does_not_publish_the_export_again(
    tmp_path: Path,
) -> None:
    # The plain dynamic export holds every config. A call that arrives while
    # another call of its binding is still generating the export generates
    # the code as well and publishes the file; the first call, which then
    # finds the file written from what it generated, writes nothing, and
    # neither does a call once the file is written.
    exported = tmp_path / "source_demo_standalone.py"
    generating = threading.Event()
    release = threading.Event()
    codegen_calls: list[Config] = []

    def to_triton_code(config: Config) -> str:
        codegen_calls.append(config)
        if len(codegen_calls) == 1:
            # The first call's code generation, which the second call meets.
            generating.set()
            assert release.wait(60)
        return _stub_code("x")

    cache = _stub_export_cache(tmp_path)
    cache.kernel.to_triton_code = to_triton_code

    AOTAutotuneCache.clear_caches()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(cache._maybe_run_compile)
            try:
                assert generating.wait(60)
                cache._maybe_run_compile()
                assert len(codegen_calls) == 2
                written = exported.stat().st_mtime_ns
            finally:
                release.set()
            first.result(timeout=60)
        assert exported.stat().st_mtime_ns == written
        cache._maybe_run_compile()
        assert len(codegen_calls) == 2
        assert exported.stat().st_mtime_ns == written
    finally:
        AOTAutotuneCache.clear_caches()


def test_a_failed_plain_dynamic_export_is_made_again(tmp_path: Path) -> None:
    # An export that ends without its file leaves nothing behind that would
    # skip the next call.
    exported = tmp_path / "source_demo_standalone.py"
    codegen_calls: list[Config] = []

    def to_triton_code(config: Config) -> str:
        codegen_calls.append(config)
        return _stub_code("x")

    cache = _stub_export_cache(tmp_path)
    cache.kernel.to_triton_code = to_triton_code

    AOTAutotuneCache.clear_caches()
    try:
        with (
            patch(
                "helion.autotuner.aot_compile.generate_standalone_file",
                side_effect=OSError("disk full"),
            ),
            pytest.raises(OSError, match="disk full"),
        ):
            cache._maybe_run_compile()
        assert not exported.exists()
        # Nor an owner: a file has one once it is written.
        assert not AOTAutotuneCache._standalone_export_owners
        cache._maybe_run_compile()
        assert len(codegen_calls) == 2
        assert exported.exists()
        assert len(AOTAutotuneCache._standalone_export_owners) == 1
    finally:
        AOTAutotuneCache.clear_caches()


def test_standalone_export_is_written_from_the_entry_of_its_held_overrides(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # A backend may hold the configs a kernel selects without a search to
    # some of its ``autotune_config_overrides``
    # (``BackendSearchSurface.overrides_without_search``). The same call then
    # exports other code once those overrides change: another kernel over
    # the same function, or the same one after ``Kernel.reset()``. What a
    # kernel holds is part of the entry its variants are kept in, and the
    # file is written from the entry of the kernel that exports: the
    # variants of other overrides neither collide with it nor show in it,
    # and they are written again when their overrides export next.
    output_path = tmp_path / "source_demo_standalone.py"
    held: list[str | None] = [None]
    codegen_calls: list[Config] = []
    cache = _stub_export_cache(tmp_path, static=True)

    def to_triton_code(config: Config) -> str:
        codegen_calls.append(config)
        return _stub_code(100 * config.block_sizes[0] + cache.args[0].size(0))

    cache.kernel.to_triton_code = to_triton_code
    # The stored config as the kernel compiles it under the held overrides.
    cache.kernel._unsearched_config = lambda config, report=False: (
        config if held[0] is None else Config(block_sizes=[32])
    )
    cache.kernel._unsearched_overrides_identity = lambda: held[0]

    def exported(size: int) -> int:
        _bind_static_export_inputs(cache, torch.empty(size))
        cache._maybe_run_compile()
        return _call_exported(output_path, size)

    caplog.set_level("WARNING", logger="helion.autotuner.aot_cache")
    AOTAutotuneCache.clear_caches()
    # Static shapes: one variant per observed call.
    assert [exported(2), exported(3)] == [1602, 1603]
    held[0] = '{"opt_out": true}'
    assert exported(2) == 3202
    with pytest.raises(ValueError, match="No standalone variant"):
        _call_exported(output_path, 3)
    # Under one set of overrides the calls accumulate, a repeated call is
    # not exported again, and other code for a known call still collides.
    assert [exported(3), exported(2)] == [3203, 3202]
    assert len(codegen_calls) == 5
    written = output_path.read_text()
    assert exported(3) == 3203 and output_path.read_text() == written
    cache.kernel._unsearched_config = lambda config, report=False: Config(
        block_sizes=[64]
    )
    with pytest.raises(RuntimeError, match="call-key collision"):
        exported(3)
    # The overrides the export began under write the file from their own
    # entry again, which kept both of its calls: the file on disk was
    # generated under the others. Two kernels that hold different overrides
    # and export in turn therefore each find a file without the other's
    # variants.
    held[0] = None
    cache.kernel._unsearched_config = lambda config, report=False: config
    assert exported(3) == 1603
    assert _call_exported(output_path, 2) == 1602

    # Dynamic shapes: every heuristic config, compiled once while the
    # binding and what it holds stay the same. One table is kept per file,
    # so the return to the first overrides generates theirs again.
    AOTAutotuneCache.clear_caches()
    cache.kernel.settings.static_shapes = False
    codegen_calls.clear()
    assert exported(2) == 1602 and exported(2) == 1602
    assert len(codegen_calls) == 1
    for identity, value in (('{"opt_out": true}', 3202), (None, 1602)):
        held[0] = identity
        cache.kernel._unsearched_config = (
            lambda config, report=False, identity=identity: (
                config if identity is None else Config(block_sizes=[32])
            )
        )
        assert exported(2) == value and exported(2) == value
    assert len(codegen_calls) == 3
    # No export warns: each writes every variant of its own entry.
    assert not _export_warnings(caplog)
    AOTAutotuneCache.clear_caches()


@pytest.mark.parametrize("static", [False, True])
def test_exports_racing_under_other_overrides_leave_the_last_publishers_file(
    static: bool, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Two kernels over one function hold different overrides and export from
    # two threads. The first is still generating its code when the second
    # writes the file. Code is generated outside the lock and a variant is
    # published into the entry of the overrides its kernel holds, so the
    # first then writes the file from its own entry, as it would had its
    # turn come later: the file holds its variant alone, and the second
    # kernel's call does not count as exported.
    output_path = tmp_path / "source_demo_standalone.py"
    first_generating = threading.Event()
    second_published = threading.Event()

    def make_cache(held: str | None, value: int) -> AOTAutotuneCache:
        def to_triton_code(_config: Config) -> str:
            if held is None and not second_published.is_set():
                first_generating.set()
                assert second_published.wait(timeout=30)
            return _stub_code(value)

        cache = _stub_export_cache(tmp_path, static=static)
        cache.kernel.to_triton_code = to_triton_code
        cache.kernel._unsearched_overrides_identity = lambda: held
        return cache

    def published() -> int:
        return _call_exported(output_path, 2)

    first = make_cache(None, 1)
    second = make_cache('{"opt_out": true}', 2)

    def export_second() -> None:
        assert first_generating.wait(timeout=30)
        try:
            second._maybe_run_compile()
        finally:
            second_published.set()

    caplog.set_level("WARNING", logger="helion.autotuner.aot_cache")
    AOTAutotuneCache.clear_caches()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(first._maybe_run_compile),
            pool.submit(export_second),
        ]
        for future in futures:
            future.result()
    assert published() == 1
    # The first kernel's call is exported, so it is not written again ...
    written = output_path.read_text()
    first._maybe_run_compile()
    assert output_path.read_text() == written
    # ... and the second kernel's next call writes the file from its own
    # entry, as it does when the two take turns.
    second._maybe_run_compile()
    assert published() == 2
    # No export warns: no variant is dropped on the way.
    assert not _export_warnings(caplog)
    AOTAutotuneCache.clear_caches()


class _StubExports:
    """Standalone exports of stub kernels through the static or the plain
    dynamic path, for ``helion._testing.aot_export_scenarios``. The stub
    backend holds a kernel's unsearched configs to ``block_sizes``."""

    kernels = frozenset({KERNEL, TWIN, OTHER_DIR, OTHER_SOURCE})
    # A file is written from the entry of the kernel that exports.
    owned = False
    # The block size the stored config is compiled with under what a kernel
    # holds; the generated code returns it.
    _BLOCK: ClassVar[dict[str | None, int]] = {PLAIN: 16, HELD_A: 32, HELD_B: 64}

    def __init__(self, tmp_path: Path, *, static: bool) -> None:
        self.static = static
        # A static export raises the error a scenario expects of failing
        # code generation; the plain dynamic path raises the compiler's own
        # where its every config fails.
        self.codegen_failure_raises = static
        self._root = tmp_path
        # Every kernel's tuning data holds the same heuristic.
        self._caches = {
            name: _stub_export_cache(
                self._source(name).parent,
                data_dir=tmp_path / ("other_aot" if name == OTHER_DIR else "aot"),
                static=static,
            )
            for name in sorted(self.kernels)
        }

    def _source(self, kernel: str) -> Path:
        directory = "other_source" if kernel == OTHER_SOURCE else "source"
        return self._root / directory / "source.py"

    def export(
        self,
        kernel: str,
        held: str | None,
        shape: int,
        *,
        during_codegen: Callable[[], None] | None = None,
        fail: bool = False,
    ) -> None:
        cache = self._caches[kernel]
        _bind_static_export_inputs(cache, torch.empty(shape))
        # A static export compiles the config of the call at hand, which the
        # hook leaves alone for ``INELIGIBLE``; a dynamic export is generated
        # once, for every call.
        applies = held is not PLAIN and not (self.static and shape == INELIGIBLE)
        block = self._BLOCK[held if applies else PLAIN]

        def to_triton_code(config: Config) -> str:
            if fail:
                raise ValueError("stub code generation failed")
            value = 1000 * config.block_sizes[0] + (shape if self.static else 0)
            if during_codegen is not None:
                during_codegen()
            return _stub_code(value)

        cache.kernel._unsearched_config = lambda config, report=False: (
            Config(block_sizes=[block]) if applies else config
        )
        cache.kernel._unsearched_overrides_identity = lambda: (
            None if held is PLAIN else json.dumps({"held": held})
        )
        cache.kernel.to_triton_code = to_triton_code
        cache._maybe_run_compile()

    def file(self, kernel: str) -> Path:
        return self._source(kernel).with_name("source_demo_standalone.py")

    def files(self) -> set[Path]:
        return set(self._root.rglob("*_standalone*.py"))

    def dispatched(self, path: Path) -> dict[int, str | None]:
        # Executed from its text: the file as it is on disk.
        module = runpy.run_path(str(path))
        held = {block: name for name, block in self._BLOCK.items()}
        variants: dict[int, str | None] = {}
        for shape in SHAPES:
            try:
                value = module["demo"](torch.empty(shape))
            except ValueError as error:
                assert "No standalone variant" in str(error)
                continue
            block, call = divmod(value, 1000)
            assert call == (shape if self.static else 0)
            variants[shape] = held[block]
        return variants


# Each scenario is another sequence of exports, and the static and the
# dynamic path keep their entries apart, so every scenario runs on both. A
# scenario with failing code generation runs on the static path, which
# raises the error it expects.
@pytest.mark.parametrize(
    ("scenario", "static"),
    [
        (scenario, static)
        for static in (False, True)
        for scenario in scenario_names(_StubExports.kernels, failures=static)
    ],
)
def test_standalone_export_scenarios(
    scenario: str, static: bool, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # What every standalone file holds after each export of kernels whose
    # held overrides change, differ or agree: see the scenario table.
    AOTAutotuneCache.clear_caches()
    try:
        run_export_scenario(scenario, _StubExports(tmp_path, static=static), caplog)
    finally:
        AOTAutotuneCache.clear_caches()


def test_a_static_call_is_exported_again_once_another_entry_wrote_its_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # One file, two entries: the calls of one kernel on two hardware ids.
    # Each export writes the file from its own entry, so a call whose entry
    # did not write the file last is on disk no longer, whatever its entry
    # remembers. It is written again, with every variant of its entry.
    AOTAutotuneCache.clear_caches()
    caplog.set_level("WARNING", logger="helion.autotuner.aot_cache")
    driver = _StubExports(tmp_path, static=True)
    cache = driver._caches[KERNEL]
    small, large = SHAPES[:2]

    def export(hardware: str, shape: int) -> dict[int, str | None]:
        cache.hardware_id = hardware
        driver.export(KERNEL, PLAIN, shape)
        return driver.dispatched(driver.file(KERNEL))

    try:
        assert export("first", small) == {small: PLAIN}
        assert export("second", large) == {large: PLAIN}
        # Not skipped as exported: the other entry wrote the file last.
        assert export("first", small) == {small: PLAIN}
        assert export("first", large) == {small: PLAIN, large: PLAIN}
        assert export("second", large) == {large: PLAIN}
        # The file is its entry's: a repeated call writes nothing.
        written = driver.file(KERNEL).stat().st_mtime_ns
        assert export("second", large) == {large: PLAIN}
        assert driver.file(KERNEL).stat().st_mtime_ns == written
        # A switch back to an entry that holds two variants writes both, not
        # the call at hand alone.
        assert export("first", small) == {small: PLAIN, large: PLAIN}
        assert not _export_warnings(caplog)
    finally:
        AOTAutotuneCache.clear_caches()


def test_a_plain_dynamic_call_is_exported_again_once_a_static_kernel_wrote_its_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Two kernel objects over one function, one of them with static shapes,
    # write the same file. The dynamic kernel's export dispatches every
    # shape; the static kernel then writes the file from its own entry,
    # which holds the one shape it was called with. The dynamic kernel's
    # next call is not skipped as exported: the file is written from its
    # table again.
    AOTAutotuneCache.clear_caches()
    caplog.set_level("WARNING", logger="helion.autotuner.aot_cache")
    dynamic = _StubExports(tmp_path, static=False)
    static = _StubExports(tmp_path, static=True)
    path = dynamic.file(KERNEL)
    assert static.file(KERNEL) == path
    small, large = SHAPES[:2]
    every_shape = dict.fromkeys(SHAPES, PLAIN)
    try:
        dynamic.export(KERNEL, PLAIN, small)
        assert dynamic.dispatched(path) == every_shape
        static.export(KERNEL, PLAIN, large)
        assert static.dispatched(path) == {large: PLAIN}
        dynamic.export(KERNEL, PLAIN, small)
        assert dynamic.dispatched(path) == every_shape
        # The file is its entry's: a repeated call writes nothing.
        written = path.stat().st_mtime_ns
        dynamic.export(KERNEL, PLAIN, large)
        assert path.stat().st_mtime_ns == written
        # The static kernel's turn again: its entry kept its variant.
        static.export(KERNEL, PLAIN, small)
        assert static.dispatched(path) == {small: PLAIN, large: PLAIN}
        assert not _export_warnings(caplog)
    finally:
        AOTAutotuneCache.clear_caches()


def test_a_plain_dynamic_call_is_exported_again_once_other_tuning_data_wrote_its_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Two kernels over one function, with tuning data in two directories,
    # write the same file, each from the configs of its own data: the plain
    # dynamic path knows an export by its binding, the hardware id and the
    # bytes of the heuristic and the source. A call does not count as
    # exported on what another kernel of its name wrote.
    caplog.set_level("WARNING", logger="helion.autotuner.aot_cache")
    path = tmp_path / "source_demo_standalone.py"
    generated: list[int] = []
    during: list[int] = []

    def to_triton_code(config: Config) -> str:
        (block,) = config.block_sizes
        if block == 16 and not generated:
            # The other kernel's call arrives while this one's code is
            # being generated.
            during.append(exported(64))
        generated.append(block)
        return _stub_code(block)

    caches = {
        block: _stub_export_cache(
            tmp_path,
            data_dir=tmp_path / f"aot_{block}",
            heuristic=f"CONFIGS = [{{'block_sizes': [{block}]}}]\n",
        )
        for block in (16, 64)
    }
    for cache in caches.values():
        cache.kernel.to_triton_code = to_triton_code

    def exported(block: int) -> int:
        caches[block]._maybe_run_compile()
        return _call_exported(path, 2)

    AOTAutotuneCache.clear_caches()
    try:
        # The call of another kernel that arrives while this one's code is
        # generated writes the file, which this kernel's export then
        # replaces.
        assert exported(16) == 16
        assert (during, generated) == ([64], [64, 16])
        assert [exported(64), exported(16)] == [64, 16]
        # The file is its kernel's: a repeated call generates nothing.
        assert exported(16) == 16
        assert generated == [64, 16, 64, 16]
        # The same data on another hardware id is exported again.
        caches[16].hardware_id = "other-hardware"
        assert exported(16) == 16
        assert generated == [64, 16, 64, 16, 16]
        assert not _export_warnings(caplog)
    finally:
        AOTAutotuneCache.clear_caches()


def test_static_aot_selects_by_stride_for_equal_shapes(tmp_path: Path) -> None:
    cache = _stub_export_cache(
        tmp_path,
        static=True,
        heuristic=(
            "CONFIGS = [{'block_sizes': [16]}, {'block_sizes': [32]}]\n"
            "calls = []\n"
            "def key_demo(x):\n    return int(x.stride(0) == 2)\n"
            "def autotune_demo(x):\n"
            "    calls.append(x.stride(0))\n"
            "    return CONFIGS[key_demo(x)]\n"
        ),
    )
    del cache._get_heuristic_config
    cache.mode = "compile"
    cache._can_reuse = lambda config: True
    cache.kernel.to_triton_code = lambda config: _stub_code(config.block_sizes[0])
    tensors = (torch.arange(7), torch.arange(14)[::2])
    AOTAutotuneCache.clear_caches()
    try:
        selected = []
        for x in tensors:
            _bind_static_export_inputs(cache, x)
            selected.append(cache.get().block_sizes)
        assert selected == [[16], [32]]
        path = tmp_path / "source_demo_standalone.py"
        demo = runpy.run_path(str(path))["demo"]
        assert [demo(x) for x in tensors] == [16, 32]
        # Export and dispatch use the same selection for a given call.
        module = AOTAutotuneCache._heuristic_modules[cache._find_heuristic_file()]
        assert module.calls == [1, 2]
        # Changing a returned config cannot change the loaded model's table.
        _bind_static_export_inputs(cache, tensors[0])
        cache.get().block_sizes[0] = 64
        assert cache.get().block_sizes == [16]
        assert module.CONFIGS[0] == {"block_sizes": [16]}
        cache.mode = "evaluate"
        cache._binds_here = lambda config: True
        for tensor, block in zip(tensors, [16, 32], strict=True):
            _bind_static_export_inputs(cache, tensor)
            assert cache.get().block_sizes == [block]
    finally:
        AOTAutotuneCache.clear_caches()


def test_a_static_export_selects_from_its_own_heuristic_file(tmp_path: Path) -> None:
    # Two static kernels over one function, each handed the heuristic file
    # of its own tuning data, write the same file from two entries. The
    # variant of each entry is generated from the config its own heuristic
    # selects, through the selector itself (``_get_heuristic_config``). The
    # selections used to be kept by source file, kernel name and shape, so
    # the second kernel selected what the first one's heuristic had
    # selected.
    #
    # An export reads its heuristic file anew, for the selection, the
    # entry and the embedded text alike: a file rewritten to the bytes of
    # the other kernel's shares the entry of those bytes.
    path = tmp_path / "source_demo_standalone.py"
    caches = {
        block: _stub_export_cache(
            tmp_path,
            data_dir=tmp_path / f"aot_{block}",
            static=True,
            heuristic=(
                f"CONFIGS = [{{'block_sizes': [{block}]}}]\n"
                "def autotune_demo(*args):\n    return CONFIGS[0]\n"
            ),
        )
        for block in (16, 64)
    }
    for cache in caches.values():
        # The stub of the selector goes; the class's own selects.
        del cache._get_heuristic_config
        cache.kernel.to_triton_code = lambda config: _stub_code(config.block_sizes[0])

    def exported(block: int) -> tuple[list[int], int]:
        cache = caches[block]
        config = cache._get_heuristic_config(cache.args)
        assert config is not None
        cache._maybe_run_compile()
        return config.block_sizes, _call_exported(path, 2)

    AOTAutotuneCache.clear_caches()
    try:
        # Each export asks the selector again, for the selection of its own
        # heuristic file.
        assert [exported(16), exported(64)] == [([16], 16), ([64], 64)]
        files = {block: cache._find_heuristic_file() for block, cache in caches.items()}
        _rewrite_under_bytecode(files[16], files[64].read_bytes())
        assert [exported(16)[1], exported(64)[1]] == [64, 64]
        # Once the caches are cleared, as in a new process, the module the
        # selector keeps for the path is executed from the file's bytes,
        # not from the bytecode of the file replaced: both kernels select
        # alike.
        AOTAutotuneCache.clear_caches()
        assert [exported(16), exported(64)] == [([64], 64), ([64], 64)]
    finally:
        AOTAutotuneCache.clear_caches()


def test_a_heuristic_is_executed_as_an_import_executes_its_file(tmp_path: Path) -> None:
    # The module of a heuristic is executed from the file's bytes, and
    # names its file as Python's import of the file does: the module names
    # its file, its functions name the path they were compiled under, and
    # the bytes are compiled without the future statements of the module
    # that executes them, under which an annotation is kept as text.
    path = tmp_path / "heuristic_demo.py"
    path.write_text("def autotune_demo(*args) -> dict:\n    return {}\n")
    try:
        module = AOTAutotuneCache._load_heuristic_module(path, None)
        function = module.autotune_demo
        assert (module.__file__, function.__code__.co_filename) == (str(path),) * 2
        assert function.__annotations__ == {"return": dict}
        assert inspect.getsource(function) == path.read_text()
    finally:
        AOTAutotuneCache.clear_caches()


def test_a_dynamic_standalone_selector_executes_its_heuristic_as_the_cache_does(
    tmp_path: Path,
) -> None:
    # The selector of a dynamic standalone file executes the heuristic's
    # text, in a file that begins with the ``annotations`` future import.
    # The text is compiled without that import, as the cache compiles the
    # heuristic (above): a key that reads one of the heuristic's annotations
    # selects in the file what it selects for the cache. Compiled under the
    # file's future statements, the annotation was text and the call failed.
    model = (
        "def index_type() -> int:\n    return 0\n"
        "def key_demo(x):\n"
        "    return index_type.__annotations__['return'](x.numel() > 4)\n"
    )
    heuristic = tmp_path / "heuristic_demo.py"
    heuristic.write_text(model)
    children = ["def demo(x): return 16", "def demo(x): return 32"]
    path = generate_standalone_file("demo", children, model, tmp_path)
    try:
        key = AOTAutotuneCache._load_heuristic_module(heuristic, None).key_demo
        select = runpy.run_path(str(path))["demo"]
        for size in (3, 8):
            x = torch.empty(size)
            assert select(x) == (16, 32)[key(x)]
    finally:
        AOTAutotuneCache.clear_caches()


def test_a_plain_heuristic_is_executed_once_for_two_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two threads that ask for a plain heuristic's module at once get one
    # module, executed once, whatever the file holds when the second thread
    # gets its turn.
    path = tmp_path / "heuristic_demo.py"
    path.write_text("VALUE = 16\n")
    executed: list[bytes] = []
    execute = aot_cache_module.load_policy_module

    def slow_execute(path: Path, source: bytes) -> Any:
        executed.append(source)
        time.sleep(0.05)
        return execute(path, source)

    monkeypatch.setattr(aot_cache_module, "load_policy_module", slow_execute)
    AOTAutotuneCache.clear_caches()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(AOTAutotuneCache._load_heuristic_module, path, None)
                for _ in range(2)
            ]
            modules = [future.result() for future in futures]
        assert modules[0] is modules[1]
        assert executed == [b"VALUE = 16\n"]
    finally:
        AOTAutotuneCache.clear_caches()


def test_the_key_function_of_an_aot_kernel_executes_the_bytes_of_its_heuristic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The key function of an ``aot_kernel`` executes the heuristic for
    # itself, beside the module the cache selects from. Both execute the
    # file's bytes. Python's import would run the bytecode of the file
    # replaced, and the kernel's key would be the old heuristic's beside a
    # config of the new one.
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    heuristic = tmp_path / "_helion_aot_source_cuda_sm100.py"
    heuristic.write_text("def key_demo(*args):\n    return 16\n")
    _rewrite_under_bytecode(heuristic, b"def key_demo(*args):\n    return 64\n")
    HeuristicKeyFunction.clear_cache()
    aot_cache_module.clear_heuristic_cache()
    try:
        key = HeuristicKeyFunction(str(tmp_path / "source.py"), "demo")
        assert key(torch.empty(2)) == 64
    finally:
        HeuristicKeyFunction.clear_cache()
        aot_cache_module.clear_heuristic_cache()


def _lookup_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hardware of ``find_heuristic_file``, which a process without a
    GPU has none of, and no ``HELION_HEURISTIC_DIR``."""
    monkeypatch.delenv("HELION_HEURISTIC_DIR", raising=False)
    monkeypatch.setattr(
        aot_cache_module,
        "get_hardware_info",
        lambda: HardwareInfo(
            device_kind="cuda",
            hardware_name="stub",
            runtime_version="13.0",
            compute_capability="sm100",
        ),
    )


def _add_tunable(x: torch.Tensor) -> torch.Tensor:
    f = hl.register_tunable("f", EnumFragment((2, 3)))
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] + f
    return out


def _compiled_aot_result():
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.aot_autograd import make_boxed_func
    from torch._inductor.codecache import PyCodeCache
    from torch._inductor.codecache import compiled_fx_graph_hash
    from torch.utils._python_dispatch import _disable_current_modes

    from helion._compiler._inductor.template_buffer import _bind_kernel_for_lowering
    from helion._compiler._inductor.template_buffer import render_inductor_ast
    from helion._compiler._inductor.template_buffer import unparse
    from helion.autotuner.callbacks import callback_policy
    from helion.autotuner.local_cache import _search_policy_hash

    keys = []

    def compile_graph(gm, inputs):
        # Inductor's CPU scheduler accepts C++ templates only. Hash the
        # real FX graph, then run its Helion template via the interpreter.
        keys.append(compiled_fx_graph_hash(gm, inputs, {}, [])[0])
        (spec,) = [
            n.kwargs["output_spec"] for n in gm.graph.nodes if "output_spec" in n.kwargs
        ]
        with _disable_current_modes():
            bound = _bind_kernel_for_lowering(kernel, (x,), output_spec=spec)
            config = bound.env.backend.autotune(bound, (x,), force=False)
            root = render_inductor_ast(bound, config, symbolic_input_layouts=False)
            module = PyCodeCache.load(unparse(root, output_origin_lines=False))
        return make_boxed_func(lambda arg: (module._add_tunable(arg),))

    with pytest.MonkeyPatch.context() as monkeypatch, cpu_render_target():
        _lookup_hardware(monkeypatch)
        use_triton_cpu_interpreter(monkeypatch)
        kernel = helion.aot_kernel(
            _add_tunable,
            static_shapes=True,
            autotune_effort="quick",
            force_autotune=False,
        )
        x = torch.arange(16.0)
        run = torch.compile(
            lambda x: kernel(x),
            backend=aot_autograd(fw_compiler=compile_graph),
            fullgraph=True,
            dynamic=False,
        )
        result = run(x).tolist()
        for n in (2, 4):
            search = BaseSearch(kernel.bind((x,)), (x,))
            search.settings.autotune_config_filter = lambda c, n=n: (
                c if c["num_warps"] == n else None
            )
            keys.append(_search_policy_hash(search, cute_flash_search_enabled=False))

        class Mode(enum.Enum):
            POINTER = "pointer"
            DESCRIPTOR = "tensor_descriptor"
            BLOCK = "block_pointer"

        for kind in (set, frozenset):
            names = kind(mode.value for mode in Mode)
            modes = kind(Mode)

            def keep(config, names=names, modes=modes):
                return (
                    config
                    if config["mode"] in names or config["mode"] in modes
                    else None
                )

            policy, snapshot = callback_policy(keep, capture=True)
            assert policy is not None and policy == callback_policy(snapshot)[0]
            keys.append(policy)
        return result, keys


@onlyBackends(["triton"])
@skipIfRefEager("requires a compiler binding")
@pytest.mark.skipif(
    not supports_torch_compile_fusion(), reason="requires Helion kernel capture"
)
@pytest.mark.slow  # compare Inductor graph keys and interpreted outputs in fresh processes
def test_edited_aot_model_in_a_new_process(tmp_path: Path):
    env = {
        **os.environ,
        "HELION_AOT_MODE": "evaluate",
        "HELION_AOT_DATA_DIR": str(tmp_path),
        "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "inductor"),
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    }
    program = "import json\nfrom test.test_aot_autotuning import _compiled_aot_result\nprint(json.dumps(_compiled_aot_result()))"
    runs = []
    for i, f in enumerate((2, 2, 3)):
        # The same deployment can move between installations. A change
        # in the selected bytes, even at one path, must invalidate it.
        directory = tmp_path if i == 0 else tmp_path / "relocated"
        directory.mkdir(exist_ok=True)
        env["PYTHONHASHSEED"] = str((1, 7, 13)[i])
        env["HELION_AOT_DATA_DIR"] = str(directory)
        model = directory / "heuristic__add_tunable.py"
        model.write_text(
            f"def autotune__add_tunable(x): return {{'block_sizes': [16], 'f': {f}}}\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", program],
            env=env,
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        values, keys = json.loads(result.stdout.splitlines()[-1])
        assert values == (torch.arange(16.0) + f).tolist()
        runs.append(keys)
    assert runs[0] == runs[1]
    (old, two, four, *sets), (new, again_two, again_four, *again_sets) = runs[1:]
    assert old != new
    assert two != four
    assert (two, four) == (again_two, again_four)
    assert sets == again_sets and sets[0] != sets[1]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("requires a compiler binding")
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(), reason="needs template lowering"
)
@pytest.mark.parametrize(
    "construction",
    [
        "decorator",
        "setting",
        "indexed",
        pytest.param("structural", marks=skipUnlessBackends(["cute"])),
    ],
)
def test_graph_lowers_the_captured_heuristic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, construction: str
) -> None:
    from helion._compiler._inductor.template_buffer import _bind_kernel_for_lowering

    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HELION_SKIP_CACHE", raising=False)
    args = (torch.arange(16.0),)
    policy = CuteStructuralPolicy() if construction == "structural" else None
    path = policy_path(tmp_path / "heuristic__add_tunable.py", policy)

    def make_kernel():
        options = {
            "autotune_effort": "quick",
            "force_autotune": False,
            "static_shapes": True,
        }
        if construction == "indexed":
            return helion.kernel(
                _add_tunable, autotuner_fn=AOTAutotuneCache[LFBOTreeSearch], **options
            )
        if construction == "setting":
            return helion.kernel(
                _add_tunable, autotune_cache="AOTAutotuneCache", **options
            )
        if policy is not None:
            options["backend"] = "cute"
        return helion.aot_kernel(_add_tunable, cute_structural_policy=policy, **options)

    def model(f):
        config = Config(f=f, block_sizes=[16])
        code = (
            "def key__add_tunable(*args): return 0\n"
            f"def autotune__add_tunable(*args): return {dict(config)!r}\n"
        )
        return attach_model_policy(code, {"_add_tunable": [config]}, policy).encode()

    def selected(kernel, spec):
        bound = _bind_kernel_for_lowering(kernel, args, output_spec=spec)
        assert not bound._cache_managed
        return bound.env.backend.autotune(bound, args, force=False)["f"]

    with (
        cpu_render_target(),
        patch.dict(aot_cache_module._heuristic_file_cache, clear=True),
    ):
        path.write_bytes(model(2))
        kernel = make_kernel()
        if construction == "indexed":
            # Keep an eager selection on this very binding while the
            # compiled calls see different revisions of the file.
            warm = kernel.bind(args)
            old = AOTAutotuneCache(BaseSearch(warm, args)).get()
            assert old is not None and old["f"] == 2
            warm._config_in_place = old, False
        first = infer_output_spec(kernel, args)
        assert not is_for_one_compile(first)
        assert first == infer_output_spec(make_kernel(), args)
        _rewrite_under_bytecode(path, model(3))
        other = kernel if construction == "indexed" else make_kernel()
        second = infer_output_spec(other, args)
        assert second[CONFIGS_AND_SETTINGS] != first[CONFIGS_AND_SETTINGS]
        if construction == "setting":
            eager = AOTAutotuneCache(BaseSearch(other.bind(args), args))
            assert eager.autotune()["f"] == 3
        if construction == "decorator":
            # Standalone compile mode re-reads the original path even
            # when an earlier evaluate call pinned the key and bytes.
            with patch.dict(os.environ, {"HELION_AOT_MODE": "compile"}):
                export = infer_output_spec(kernel, args)
        # Lower in the opposite order, with no file left to read. An
        # edited heuristic must never answer under the previous digest.
        path.unlink()
        assert selected(other, second) == 3
        assert selected(kernel, first) == 2
        if construction == "indexed":
            assert warm._config is old
        if construction == "setting":
            # A late lowering cannot roll back the model cached by path.
            assert eager.autotune()["f"] == 3
        if construction == "decorator":
            with patch.object(AOTAutotuneCache, "_maybe_run_compile") as publish:
                assert selected(kernel, export) == 3
                assert publish.call_args.kwargs["snapshot"] == (path, model(3))
            # The plain eager key and its selector stay paired too.
            for current, expected in ((other, 3), (kernel, 2)):
                cache = AOTAutotuneCache(BaseSearch(current.bind(args), args))
                assert cache.autotune()["f"] == expected


@onlyBackends(["triton", "cute"])
@skipIfRefEager("requires a compiler binding")
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(), reason="needs template lowering"
)
def test_graph_distinguishes_pinned_directory_and_user_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from helion._compiler._inductor.template_buffer import _bind_kernel_for_lowering

    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    args = (torch.arange(16.0),)

    def make_kernel(offset):
        return helion.aot_kernel(
            _add_tunable,
            key=lambda x: offset,
            autotune_effort="quick",
            force_autotune=False,
        )

    def directory(f):
        directory = tmp_path / str(f)
        directory.mkdir()
        monkeypatch.setenv("HELION_AOT_DATA_DIR", str(directory))
        (directory / "heuristic__add_tunable.py").write_text(
            "def key__add_tunable(n): return n\n"
            f"def autotune__add_tunable(n): return {{'block_sizes': [16], 'f': {f} - n}}\n"
        )

    def capture(kernel):
        spec = infer_output_spec(kernel, args)
        assert not is_for_one_compile(spec)
        bound = _bind_kernel_for_lowering(kernel, args, output_spec=spec)
        config = AOTAutotuneCache(BaseSearch(bound, args)).get()
        assert config is not None
        return spec[CONFIGS_AND_SETTINGS], config["f"]

    with cpu_render_target():
        directory(2)
        warm = make_kernel(0)
        eager = warm.bind(args)
        old = AOTAutotuneCache(BaseSearch(eager, args)).get()
        assert old is not None and old["f"] == 2
        eager._config_in_place = old, False
        directory(3)
        first, second, third = (
            capture(warm),
            capture(make_kernel(0)),
            capture(make_kernel(1)),
        )
        assert (first[1], second[1], third[1]) == (2, 3, 2)
        assert len({first[0], second[0], third[0]}) == 3


@onlyBackends(["triton", "cute"])
def test_evaluate_graph_tracks_model_location_only_when_observable(
    tmp_path, monkeypatch
):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.delenv("HELION_SKIP_CACHE", raising=False)

    def digest(folder, selector):
        directory = tmp_path / folder
        directory.mkdir()
        if selector is not None:
            (directory / "heuristic__add_tunable.py").write_text(
                f"def autotune__add_tunable(x): return {{'f': {selector}}}\n"
            )
        monkeypatch.setenv("HELION_HEURISTIC_DIR", str(directory))
        monkeypatch.setenv("HELION_AOT_DATA_DIR", str(directory))
        kernel = helion.kernel(
            _add_tunable,
            autotune_cache="AOTAutotuneCache",
            autotune_effort="quick",
            force_autotune=False,
        )
        return configs_and_settings(kernel)

    missing = digest("empty", None)
    assert missing == digest("also-empty", None)
    generated = digest("one", "3")
    assert generated == digest("two", "3") != missing
    path_dependent = "2 if '/old/' in __file__ else 3"
    assert digest("old", path_dependent) != digest("new", path_dependent)


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("variable", ["HELION_AOT_DATA_DIR", "HELION_HEURISTIC_DIR"])
def test_evaluate_graph_tracks_environment_reads_by_key_and_selector(
    tmp_path, monkeypatch, variable
):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.delenv("HELION_SKIP_CACHE", raising=False)

    def read_directory():
        return int(os.environ[variable][-1])

    def digest(n, *, user_key, selector):
        directory = tmp_path / str(n)
        directory.mkdir(exist_ok=True)
        monkeypatch.setenv(variable, str(directory))
        (directory / "heuristic__add_tunable.py").write_text(
            ("import os\n" if "os." in selector else "")
            + f"def autotune__add_tunable(n): return {{'f': {selector}}}\n"
        )
        kernel = helion.aot_kernel(
            _add_tunable, key=user_key, autotune_effort="quick", force_autotune=False
        )
        digest = configs_and_settings(kernel)
        assert not is_for_one_compile({CONFIGS_AND_SETTINGS: digest})
        return digest

    if variable == "HELION_HEURISTIC_DIR":
        monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))

    def key(x):
        return read_directory()

    assert digest(2, user_key=key, selector="n") != digest(
        3, user_key=key, selector="n"
    )

    def indirect_key(x):
        return int(aot_cache_module.get_aot_data_dir().name)

    assert digest(2, user_key=indirect_key, selector="n") != digest(
        3, user_key=indirect_key, selector="n"
    )
    for selector in (
        "int(__import__('helion.autotuner.aot_cache', fromlist=['']).get_aot_data_dir().name)",
        f"int(os.getenv('{variable}')[-1])",
        f"int(os.environ['{variable}'][-1])",
    ):
        assert digest(2, user_key=None, selector=selector) != digest(
            3, user_key=None, selector=selector
        )
    assert digest(2, user_key=None, selector="3") == digest(
        3, user_key=None, selector="3"
    )


_KEY_OFFSET = 0


@onlyBackends(["triton", "cute"])
@skipIfRefEager("requires a compiler binding")
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(), reason="needs template lowering"
)
def test_delayed_lowering_uses_the_captured_key_and_model(tmp_path, monkeypatch):
    from helion._compiler._inductor.template_buffer import _bind_kernel_for_lowering

    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.delenv("HELION_AOT_DATA_DIR", raising=False)
    monkeypatch.delenv("HELION_HEURISTIC_DIR", raising=False)
    args = (torch.arange(16.0),)
    offset = [0]

    def key(x):
        def nested():
            return _KEY_OFFSET + offset[0]

        return nested()

    class Opaque:
        def __call__(self, x):
            return 0

    def kernel(fn):
        return helion.aot_kernel(
            _add_tunable, key=fn, autotune_effort="quick", force_autotune=False
        )

    def select(kernel, spec):
        bound = _bind_kernel_for_lowering(kernel, args, output_spec=spec)
        cache = AOTAutotuneCache(BaseSearch(bound, args))
        return bound._base_spec_key[-1], cache.get()["f"]

    with cpu_render_target():
        for i in range(2):
            cwd = tmp_path / str(i)
            directory = cwd / ".helion_aot"
            directory.mkdir(parents=True)
            monkeypatch.chdir(cwd)
            path = directory / "heuristic__add_tunable.py"
            path.write_text(
                "def key__add_tunable(n): return n\n"
                "def autotune__add_tunable(n): return {'block_sizes': [16], 'f': 3 - n}\n"
            )
            current = kernel(key)
            spec = infer_output_spec(current, args)
            assert not is_for_one_compile(spec)
            if i == 0:
                warm = spec
                monkeypatch.setenv("HELION_DISALLOW_AUTOTUNING", "1")
            else:
                assert spec == warm
        monkeypatch.delenv("HELION_DISALLOW_AUTOTUNING")
        # The key can also change *after* the isolated bind. The template
        # must have a private owner to refresh just before code generation.
        bound = _bind_kernel_for_lowering(current, args, output_spec=spec)
        selection = captured_selection(current, spec)
        assert selection is not None and bound.kernel is not current
        offset[0] = 1
        selection.refresh_callbacks(bound.kernel)
        assert AOTAutotuneCache(BaseSearch(bound, args)).get()["f"] == 3
        assert current._aot_user_key(*args) == 1
        offset[0] = 0
        opaque = kernel(Opaque())
        once = infer_output_spec(opaque, args)
        assert is_for_one_compile(once)
        monkeypatch.setitem(globals(), "_KEY_OFFSET", 1)
        later = infer_output_spec(current, args)
        assert spec[CONFIGS_AND_SETTINGS] != later[CONFIGS_AND_SETTINGS]
        offset[0] = 10
        path.unlink()
        assert select(current, spec) == (0, 3)
        assert select(current, later) == (1, 2)
        assert select(opaque, once) == (0, 3)


@onlyBackends(["triton", "cute"])
@skipIfRefEager("requires a compiler binding")
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(), reason="needs template lowering"
)
def test_graph_selection_is_independent_of_a_warm_filtered_binding():
    from helion._compiler._inductor.template_buffer import _bind_kernel_for_lowering

    args = (torch.arange(16.0),)
    choice = [2]
    configs = [Config(f=f, block_sizes=[16]) for f in (2, 3)]
    kernel = helion.kernel(
        _add_tunable,
        static_shapes=True,
        configs=configs,
        autotune_effort="quick",
        force_autotune=False,
        autotune_config_filter=lambda c: c if c["f"] == choice[0] else None,
        autotune_benchmark_fn=lambda *args: [float(choice[0])],
    )
    with cpu_render_target():
        eager = kernel.bind(args)
        with patch.object(eager, "compile_config", return_value=lambda x: x + 2):
            eager._install_config(configs[0])
        original = eager._config
        assert original is not None and original["f"] == 2
        choice[0] = 3
        spec = infer_output_spec(kernel, args)
        assert not is_for_one_compile(spec)
        choice[0] = 2
        assert infer_output_spec(kernel, args) != spec
        bound = _bind_kernel_for_lowering(kernel, args, output_spec=spec)
        assert not bound._cache_managed and bound._config is None
        assert bound._fresh_selection_key is None
        search = FiniteSearch(bound, args, configs)
        with patch.object(search, "_backend_admits", return_value=True):
            assert search._apply_config_filter(configs)[0] == [configs[1]]
        assert bound.settings.autotune_benchmark_fn([]) == [3.0]
        assert kernel.settings.autotune_benchmark_fn([]) == [2.0]
        assert eager._config is original
        kernel.settings.autotune_config_filter = None
        kernel.settings.autotune_benchmark_fn = None
        neither = infer_output_spec(kernel, args)
        assert neither != spec
        fresh = _bind_kernel_for_lowering(kernel, args, output_spec=neither)
        assert fresh._config is None and not fresh._cache_managed
        kernel.settings.autotune_config_filter = lambda c: None
        delayed = _bind_kernel_for_lowering(kernel, args, output_spec=neither)
        assert delayed.settings.autotune_config_filter is None
        assert eager._config is original


@onlyBackends(["triton", "cute"])
@skipIfRefEager("requires a compiler binding")
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(), reason="needs template lowering"
)
def test_lowering_runs_unchanged_callbacks_on_application_state(
    tmp_path, monkeypatch, caplog
):
    from helion._compiler._inductor.template_buffer import _bind_kernel_for_lowering

    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HELION_SKIP_CACHE", raising=False)
    args = (torch.arange(16.0),)
    calls = []
    readings = {}
    count = 0

    def admit(c):
        nonlocal count
        count += 1
        calls.append(c["f"])
        return c

    def timer(fns):
        readings[count] = list(calls)
        return [1.0] * len(fns)

    def key(x):
        calls.append("key")
        return 2

    opaque = object()

    def unused(c):
        return c if opaque else None

    with cpu_render_target():
        configs = [Config(f=f, block_sizes=[16]) for f in (2, 3)]
        kernel = helion.kernel(
            _add_tunable,
            configs=configs,
            autotune_config_filter=admit,
            autotune_benchmark_fn=timer,
            autotune_effort="quick",
            force_autotune=False,
        )
        spec = infer_output_spec(kernel, args)
        assert not is_for_one_compile(spec)
        bound = _bind_kernel_for_lowering(kernel, args, output_spec=spec)
        assert (
            FiniteSearch(bound, args, configs)._apply_config_filter(configs)[0]
            == configs
        )
        assert bound.settings.autotune_benchmark_fn([]) == []
        assert count == 2 and calls == [2, 3] and readings == {2: [2, 3]}
        # A second template can already be bound when the first one
        # runs its filter. Recheck the inputs at code generation.
        selection = captured_selection(kernel, spec)
        assert selection is not None
        selection.refresh_callbacks(bound.kernel)
        bound.settings.autotune_config_filter(configs[1])
        assert count == 2 and calls == [2, 3]
        # The second lowering of the old graph still gets the original
        # state, so its writes cannot overwrite the application's.
        delayed = _bind_kernel_for_lowering(kernel, args, output_spec=spec)
        delayed.settings.autotune_config_filter(configs[0])
        assert count == 2 and calls == [2, 3]

        (tmp_path / "heuristic__add_tunable.py").write_text(
            "def key__add_tunable(n): return n\n"
            "def autotune__add_tunable(n): return {'f': n, 'block_sizes': [16]}\n"
        )
        aot = helion.aot_kernel(
            _add_tunable,
            key=key,
            autotune_config_filter=unused,
            autotune_effort="quick",
            force_autotune=False,
        )
        spec = infer_output_spec(aot, args)
        assert not is_for_one_compile(spec)
        before = len(calls)
        bound = _bind_kernel_for_lowering(aot, args, output_spec=spec)
        assert len(calls) > before
        before = len(calls)
        with patch.object(
            AOTAutotuneCache, "_create_shape_key", side_effect=AssertionError
        ):
            cache = AOTAutotuneCache(BaseSearch(bound, args))
            assert cache.get()["f"] == 2
        assert calls[before:] == ["key"]
        assert "Cannot fingerprint" not in caplog.text


@onlyBackends(["triton", "cute"])
@skipIfRefEager("requires a compiler binding")
def test_pinned_eager_key_does_not_replace_the_module_cached_by_path(
    tmp_path, monkeypatch
):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    args = (torch.arange(16.0),)
    model = tmp_path / "heuristic__add_tunable.py"

    def write(f):
        model.write_text(
            "def key__add_tunable(x): return 0\n"
            f"def autotune__add_tunable(x): return {{'block_sizes': [16], 'f': {f}}}\n"
        )

    with (
        cpu_render_target(),
        patch.dict(AOTAutotuneCache._heuristic_modules, clear=True),
    ):
        write(2)
        pinned = helion.aot_kernel(_add_tunable).bind(args)
        write(3)
        plain = helion.kernel(_add_tunable, autotune_cache="AOTAutotuneCache")

        def by_path():
            return AOTAutotuneCache(BaseSearch(plain.bind(args), args)).get()["f"]

        assert by_path() == 3
        assert AOTAutotuneCache(BaseSearch(pinned, args)).get()["f"] == 2
        assert by_path() == 3


@pytest.mark.parametrize("apart", ["data directory", "working directory", "kernel"])
@pytest.mark.parametrize("order", [(16, 64, 16), (64, 16, 64)])
def test_a_cache_selects_from_the_heuristic_of_its_kernel_and_data_directory(
    apart: str, order: tuple[int, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two caches over one source file, as above, but each finds its
    # heuristic, a ``heuristic_<kernel>.py``, through the lookup itself
    # (``find_heuristic_file``): one function with tuning data in two
    # directories, or two kernels with tuning data in one. The two
    # directories are named apart, or by one relative
    # ``HELION_AOT_DATA_DIR`` under two working directories. The lookup
    # keeps its answer by the kernel and the data directory, resolved, and
    # uses the file in that directory to cache the module. It used to
    # keep the lookup by the source file alone, so the
    # second cache got the first one's heuristic, and selected from it or,
    # for another kernel, found no ``autotune_<kernel>`` in it.
    _lookup_hardware(monkeypatch)
    caches = {}
    files = {}
    working = {}
    for block in (16, 64):
        name = "other" if apart == "kernel" and block == 64 else "demo"
        working[block] = tmp_path
        data_dir = tmp_path / ("aot" if apart == "kernel" else f"aot_{block}")
        if apart == "working directory":
            working[block] = tmp_path / f"cwd_{block}"
            data_dir = working[block] / "aot"
        cache = _stub_export_cache(
            tmp_path,
            data_dir=data_dir,
            heuristic=(
                f"def autotune_{name}(*args):\n"
                f"    return {{'block_sizes': [{block}]}}\n"
            ),
        )
        cache.kernel.kernel.name = name
        # The heuristic goes where the lookup searches for the tuning data
        # of a kernel, and the stubs of the lookup and of the selector go.
        files[block] = data_dir / f"heuristic_{name}.py"
        cache._find_heuristic_file().rename(files[block])
        del cache._find_heuristic_file
        del cache._get_heuristic_config
        if apart == "working directory":
            # The data directory as the cache takes it from the variable.
            monkeypatch.setenv("HELION_AOT_DATA_DIR", "aot")
            cache.data_dir = aot_cache_module.get_aot_data_dir()
            assert not cache.data_dir.is_absolute()
        caches[block] = cache

    def selected(block: int) -> tuple[Path | None, list[int] | None]:
        cache = caches[block]
        monkeypatch.chdir(working[block])
        config = cache._get_heuristic_config(cache.args)
        return cache._find_heuristic_file(), config and config.block_sizes

    AOTAutotuneCache.clear_caches()
    try:
        assert [selected(block) for block in order] == [
            (files[block], [block]) for block in order
        ]
    finally:
        AOTAutotuneCache.clear_caches()


def test_a_lookup_is_answered_from_its_own_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A lookup is answered from the candidates it names, whatever the
    # kernel's other lookups found: one with a data directory finds that
    # directory's ``heuristic_<kernel>.py``, one without searches no data
    # directory. A lookup without a data directory, which the key function
    # of an ``aot_kernel`` used to make, took the first answer its kernel
    # got and then answered for all the kernel's lookups: made first, it
    # left the kernel without the heuristic of every data directory.
    _lookup_hardware(monkeypatch)
    find = aot_cache_module.find_heuristic_file
    source = tmp_path / "source.py"
    data = {name: tmp_path / name for name in ("first", "second")}
    for directory in data.values():
        directory.mkdir()
        for kernel in ("demo", "other"):
            (directory / f"heuristic_{kernel}.py").touch()
    first = data["first"] / "heuristic_demo.py"
    second = data["second"] / "heuristic_demo.py"

    aot_cache_module.clear_heuristic_cache()
    try:
        assert find(source, "demo", data["first"]) == first
        assert find(source, "demo") is None
        assert find(source, "demo", data["second"]) == second
        # The same again, the lookup without a data directory first.
        aot_cache_module.clear_heuristic_cache()
        assert find(source, "demo") is None
        assert find(source, "demo", data["first"]) == first
        assert find(source, "demo", data["second"]) == second
        # Another kernel of the source file finds its own.
        assert find(source, "other", data["second"]) == (
            data["second"] / "heuristic_other.py"
        )
        # Two lookups without a data directory and a
        # ``heuristic_<kernel>.py`` for each in ``HELION_HEURISTIC_DIR``, a
        # relative one here: the answer is the file found, in its resolved
        # directory.
        aot_cache_module.clear_heuristic_cache()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("HELION_HEURISTIC_DIR", "first")
        assert find(source, "demo") == first
        assert find(source, "other") == data["first"] / "heuristic_other.py"
    finally:
        aot_cache_module.clear_heuristic_cache()


@pytest.mark.parametrize("named", ["default", "HELION_AOT_DATA_DIR"])
def test_an_aot_kernel_keys_and_selects_from_the_heuristic_of_its_data_directory(
    named: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # In evaluate mode the key function of an ``aot_kernel`` looks up as the
    # kernel's cache does, with the AOT data directory: the default one,
    # ``.helion_aot`` under the working directory, or the one
    # ``HELION_AOT_DATA_DIR`` names. A kernel whose only heuristic is the
    # ``heuristic_<kernel>.py`` of that directory specializes by its key and
    # runs its config. The key function used to look up without the
    # directory, and before the cache, whose lookup got its answer: the
    # kernel keyed by all shape features and ran the default config.
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.chdir(tmp_path)
    if named == "default":
        monkeypatch.delenv("HELION_AOT_DATA_DIR", raising=False)
        data_dir = tmp_path / ".helion_aot"
    else:
        data_dir = tmp_path / "run"
        monkeypatch.setenv("HELION_AOT_DATA_DIR", str(data_dir))
    cache = _stub_export_cache(
        tmp_path,
        data_dir=data_dir,
        heuristic=(
            "def key_demo(*args):\n    return 64\n"
            "def autotune_demo(*args):\n    return {'block_sizes': [64]}\n"
        ),
    )
    # The heuristic goes where the lookup searches for the tuning data of a
    # kernel, the stubs of the lookup and of the selector go, and the cache
    # takes its data directory as its constructor does.
    file = data_dir / "heuristic_demo.py"
    cache._find_heuristic_file().rename(file)
    del cache._find_heuristic_file
    del cache._get_heuristic_config
    cache.data_dir = aot_cache_module.get_aot_data_dir()
    source = str(tmp_path / "source.py")
    args = (torch.empty(2),)

    HeuristicKeyFunction.clear_cache()
    AOTAutotuneCache.clear_caches()
    try:
        # The key function first, as a call makes it before it binds.
        key = HeuristicKeyFunction(source, "demo")
        assert key(*args) == 64
        assert key._key_fn is not None
        assert key._key_fn.__code__.co_filename == str(file)
        assert cache._find_heuristic_file() == file
        assert cache._get_heuristic_config(cache.args).block_sizes == [64]
        # A kernel with a ``config=`` never asks its cache, and reads the
        # key of that file all the same.
        fixed = helion.aot_kernel(
            cache.kernel.kernel.fn, config=Config(block_sizes=[16])
        )
        assert fixed.specialization_key(args)[-1] == 64
        # The data directory stays the last place searched: a heuristic
        # next to the kernel's source goes first.
        (tmp_path / "_helion_aot_source_cuda_sm100.py").write_text(
            "def key_demo(*args):\n    return 16\n"
        )
        HeuristicKeyFunction.clear_cache()
        AOTAutotuneCache.clear_caches()
        assert HeuristicKeyFunction(source, "demo")(*args) == 16
    finally:
        HeuristicKeyFunction.clear_cache()
        AOTAutotuneCache.clear_caches()


@pytest.mark.parametrize("mode", ["evaluate", "compile"])
@pytest.mark.parametrize("missing", ["file", "selector"])
def test_a_heuristic_can_decline_an_unmeasured_shape(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    mode: str,
    missing: str,
) -> None:
    cache = _stub_export_cache(
        tmp_path,
        static=True,
        heuristic=(
            "def autotune_demo(x):\n"
            "    if x.numel() == 16:\n"
            "        return {'block_sizes': [16]}\n"
            "    return None\n"
        ),
    )
    cache.mode = mode
    del cache._get_heuristic_config
    default = Config(block_sizes=[32])
    cache.autotuner = SimpleNamespace(
        config_spec=SimpleNamespace(default_config=lambda: default),
        settings=SimpleNamespace(ignore_warnings=()),
    )
    with patch.object(AOTAutotuneCache, "_no_heuristic_warned", set()):
        assert cache.get() == default
        assert "No heuristic found" not in capsys.readouterr().err
        assert not any("Failed to load" in msg for msg in _export_warnings(caplog))
        assert not (tmp_path / "source_demo_standalone.py").exists()
        assert cache._get_heuristic_config((torch.empty(16),)) == Config(
            block_sizes=[16]
        )
        model = None
        if missing == "selector":
            model = tmp_path / "other.py"
            model.write_text("def autotune_other(x): return {}\n")
        with patch.object(cache, "_find_heuristic_file", return_value=model):
            assert cache.get() == default
            assert "No heuristic found for 'demo'" in capsys.readouterr().err
            assert cache.get() == default
            assert "No heuristic found" not in capsys.readouterr().err


def _export_static_table(
    tmp_path: Path,
    kernel: helion.Kernel,
    table: str,
    inputs: tuple[torch.Tensor, ...],
    *,
    miss: bool = False,
) -> None:
    path = tmp_path / "table.py"
    path.write_text(table)
    with (
        cpu_render_target(),
        patch(
            "helion.autotuner.aot_cache.get_hardware_info",
            return_value=HardwareInfo("cuda", "CPU proof", "13.0", "sm100"),
        ),
    ):
        for value in inputs:
            args = (value,)
            bound = cpu_bind(kernel, args)
            cache = AOTAutotuneCache(BaseSearch(bound, args))
            cache.mode = "compile"
            with patch.object(cache, "_find_heuristic_file", return_value=path):
                selected = cache.get()
                if miss:
                    assert selected == bound.config_spec.default_config()
                    cache._maybe_run_compile()


@skipIfRefEager("generates code, which ref mode does not build")
@onlyBackends(["triton"])
def test_static_miss_does_not_normalize_other_shapes(tmp_path: Path) -> None:
    _export_static_table(
        tmp_path,
        helion.kernel(_target_kernel(tmp_path).fn, static_shapes=True),
        "CONFIGS = [{'block_sizes': [8, 8]}]\n"
        "def autotune_demo(x): return CONFIGS[0] if x.ndim == 2 else None\n",
        (torch.empty(16),),
        miss=True,
    )
    assert not (tmp_path / "source_demo_standalone.py").exists()


@skipIfRefEager("generates code, which ref mode does not build")
@onlyBackends(["triton"])
def test_static_export_of_a_binding_from_another_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its key holds the default dtype, and the key of a call that may export does not.
    path = tmp_path / "table.py"
    path.write_text("def autotune_demo(x): return {'block_sizes': [16]}\n")
    kernel = helion.kernel(
        _target_kernel(tmp_path).fn,
        static_shapes=True,
        autotune_cache="AOTAutotuneCache",
        autotune_effort="quick",
    )
    args = (torch.empty(64, dtype=torch.float32),)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with (
            cpu_render_target(),
            patch(
                "helion.autotuner.aot_cache.get_hardware_info",
                return_value=HardwareInfo("cuda", "CPU proof", "13.0", "sm100"),
            ),
        ):
            bound = cpu_bind(kernel, args)
            monkeypatch.setenv("HELION_AOT_MODE", "compile")
            cache = AOTAutotuneCache(BaseSearch(bound, args))
            with patch.object(cache, "_find_heuristic_file", return_value=path):
                assert cache.get() == Config(block_sizes=[16])
    finally:
        torch.set_default_dtype(default_dtype)
    assert (tmp_path / "source_demo_standalone.py").exists()


@skipIfRefEager("generates code, which ref mode does not build")
@onlyBackends(["triton"])
def test_static_export_drops_unused_descriptor_guards(tmp_path: Path) -> None:
    # The TileIR lane also selects Triton tests. Only Triton accepts the
    # prefetch_indexing option whose normalization we are testing here.
    _export_static_table(
        tmp_path,
        helion.kernel(
            _target_kernel(tmp_path).fn, backend="triton", static_shapes=True
        ),
        "CONFIGS = [{'block_sizes': [16], 'prefetch_indexing': 'tensor_descriptor'}]\n"
        "def autotune_demo(x): return CONFIGS[0]\n",
        (torch.arange(64, dtype=torch.float32),),
    )
    run = load_generated_module(tmp_path / "source_demo_standalone.py").demo
    view = torch.arange(68, dtype=torch.float32)[4:]
    torch.testing.assert_close(run(view, _launcher=interpret_triton_kernel), view + 1)


@skipIfRefEager("generates code, which ref mode does not build")
@onlyBackends(["triton"])
@pytest.mark.parametrize("reduction", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_static_table_can_select_configs_for_different_ranks(
    tmp_path: Path, reduction: bool, reverse: bool
) -> None:
    # The two bindings either tile different ranks or only the second has
    # a reduction slot. Neither uses the vector entry's prefetch option.
    if reduction:
        body = (
            "    out = x.new_empty((x.size(0),))\n"
            "    for i in hl.tile(x.size(0)):\n"
            "        if x.ndim == 1:\n"
            "            out[i] = x[i] + 1\n"
            "        else:\n"
            "            out[i] = x[i, :].sum(1)\n"
        )
        matrix = {"block_sizes": [16], "reduction_loops": [32]}
    else:
        body = (
            "    out = torch.empty_like(x)\n"
            "    for tile in hl.tile(x.size()):\n"
            "        out[tile] = x[tile] + 1\n"
        )
        matrix = {"block_sizes": [8, 8]}
    source = tmp_path / "source.py"
    source.write_text(
        "import torch\nimport helion.language as hl\ndef demo(x):\n"
        + body
        + "    return out\n"
    )
    vector = {"block_sizes": [16], "prefetch_indexing": "tensor_descriptor"}
    x = torch.arange(64, dtype=torch.float32)
    inputs = (x, x.view(2, 32))
    _export_static_table(
        tmp_path,
        helion.kernel(
            load_generated_module(source).demo, backend="triton", static_shapes=True
        ),
        f"CONFIGS = {[vector, matrix]!r}\n"
        "def autotune_demo(x): return CONFIGS[x.ndim - 1]\n",
        inputs[::-1] if reverse else inputs,
    )
    run = load_generated_module(tmp_path / "source_demo_standalone.py").demo
    for value in inputs:
        expected = value.sum(1) if reduction and value.ndim == 2 else value + 1
        torch.testing.assert_close(
            run(value, _launcher=interpret_triton_kernel), expected
        )
    offset = torch.arange(68, dtype=torch.float32)[4:]
    # Only the row sum's binding can normalize both entries. It drops
    # the unused prefetch option and admits views of the same layout.
    if reduction:
        matrix_view = offset.view(2, 32)
        torch.testing.assert_close(
            run(matrix_view, _launcher=interpret_triton_kernel), matrix_view.sum(1)
        )
    with pytest.raises(ValueError, match="No standalone variant"):
        run(offset, _launcher=interpret_triton_kernel)


def _mixed_descriptor_cache(tmp_path: Path, selector: str) -> AOTAutotuneCache:
    # Return each variant's block size to identify the child that ran.
    cache = _stub_export_cache(
        tmp_path,
        static=True,
        heuristic=(
            "CONFIGS = [{'block_sizes': [16], 'indexing': 'tensor_descriptor'}, "
            "{'block_sizes': [32]}, {'block_sizes': [64]}]\n"
            f"def autotune_demo(x): return CONFIGS[{selector}]\n"
        ),
    )
    del cache._get_heuristic_config
    cache.kernel.to_triton_code = lambda config: _stub_code(config.block_sizes[0])
    return cache


@pytest.mark.parametrize("reverse", [False, True])
def test_static_mixed_table_guards_pointer_variants(
    tmp_path: Path, reverse: bool
) -> None:
    # Native packed MXFP8 loads can require an aligned base even for pointer
    # indexing. Refuse a one-byte offset before calling the generated child.
    cache = _mixed_descriptor_cache(tmp_path, "x.numel() - 2")
    for size in (3, 2) if reverse else (2, 3):
        _bind_static_export_inputs(cache, torch.empty(size, dtype=torch.uint8))
        cache._maybe_run_compile()
    run = runpy.run_path(str(tmp_path / "source_demo_standalone.py"))["demo"]
    for size, block in ((2, 16), (3, 32)):
        assert run(torch.empty(size, dtype=torch.uint8)) == block
        with pytest.raises(ValueError, match="No standalone variant"):
            run(torch.empty(size + 1, dtype=torch.uint8)[1:])


def test_static_mixed_table_distinguishes_pointer_alignments(tmp_path: Path) -> None:
    cache = _mixed_descriptor_cache(tmp_path, "{0: 0, 1: 1, 4: 2}[x.storage_offset()]")
    x = torch.empty(68, dtype=torch.float32)
    views = [x[offset : offset + 64] for offset in (0, 1, 4)]
    for view in views:
        _bind_static_export_inputs(cache, view)
        cache._maybe_run_compile()
    run = runpy.run_path(str(tmp_path / "source_demo_standalone.py"))["demo"]
    assert [run(view) for view in views] == [16, 32, 64]


def test_static_mixed_table_rejects_indistinguishable_alignments(
    tmp_path: Path,
) -> None:
    cache = _mixed_descriptor_cache(tmp_path, "int(x.storage_offset() == 8)")
    x = torch.empty(72, dtype=torch.float32)
    # Both views have an aligned base and a nonzero offset.
    _bind_static_export_inputs(cache, x[4:68])
    cache._maybe_run_compile()
    _bind_static_export_inputs(cache, x[8:])
    with pytest.raises(RuntimeError, match="static standalone call-key collision"):
        cache._maybe_run_compile()


def test_missing_heuristic_warning_is_per_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = _stub_export_cache(tmp_path / "first")
    second = _stub_export_cache(tmp_path / "second")
    for cache in (first, second):
        cache.autotuner = SimpleNamespace(settings=SimpleNamespace(ignore_warnings=()))
    with patch.object(AOTAutotuneCache, "_no_heuristic_warned", set()):
        with patch.object(
            first.autotuner.settings, "ignore_warnings", (exc.NoAOTHeuristicWarning,)
        ):
            first._warn_missing_heuristic()
            assert not capsys.readouterr().err
        for cache in (first, second):
            cache._warn_missing_heuristic()
            assert "No heuristic found for 'demo'" in capsys.readouterr().err
            cache._warn_missing_heuristic()
            assert not capsys.readouterr().err


def test_a_heuristic_that_defines_a_dataclass_keys_and_selects_in_evaluate_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A dataclass resolves its annotations through ``sys.modules`` when the
    # class is created. The module of a heuristic is listed there while it
    # is executed (``load_policy_module``), for the cache's selection and
    # for the key function of an ``aot_kernel``. In evaluate mode both used
    # to execute the file unlisted: the class raised, the kernel keyed by
    # every shape feature and the cache ran the default config.
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.chdir(tmp_path)
    data_dir = tmp_path / "run"
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(data_dir))
    cache = _stub_export_cache(
        tmp_path,
        data_dir=data_dir,
        heuristic=(
            "from __future__ import annotations\n"
            "from dataclasses import dataclass\n"
            "@dataclass\nclass Bucket:\n    n: int\n"
            "def key_demo(x):\n    return int(x.numel() == Bucket(7).n)\n"
            "def autotune_demo(x):\n"
            "    return {'block_sizes': [(16, 32)[key_demo(x)]]}\n"
        ),
    )
    # As above: the heuristic where the lookup finds it, and the lookup and
    # the selector of the cache itself.
    cache._find_heuristic_file().rename(data_dir / "heuristic_demo.py")
    del cache._find_heuristic_file
    del cache._get_heuristic_config
    cache.data_dir = aot_cache_module.get_aot_data_dir()

    HeuristicKeyFunction.clear_cache()
    AOTAutotuneCache.clear_caches()
    try:
        key = HeuristicKeyFunction(str(tmp_path / "source.py"), "demo")
        assert [key(torch.empty(size)) for size in (7, 8)] == [1, 0]
        for size, block in ((7, 32), (8, 16)):
            selected = cache._get_heuristic_config((torch.empty(size),))
            assert selected.block_sizes == [block]
    finally:
        HeuristicKeyFunction.clear_cache()
        AOTAutotuneCache.clear_caches()


@pytest.mark.parametrize("named", ["HELION_AOT_DATA_DIR", "working directory"])
def test_two_aot_kernels_over_one_function_key_by_their_own_heuristic(
    named: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A kernel object loads its key function at its first call and keeps
    # it, with the file it read it from: the caches of its bindings select
    # from that file. The loaded functions are shared by the file found. So
    # of two kernel objects over one function, first called under two data
    # directories, each keys by its own directory's heuristic and runs that
    # heuristic's configs, also in a binding it makes once the process has
    # gone on to the other directory: by another ``HELION_AOT_DATA_DIR``,
    # or, for the default directory, by another working directory. Shared
    # by the source file and the name alone, the second object's key would
    # be the first one's beside its own file's config; with a lookup for
    # every binding, the first object would run the second directory's
    # configs for the calls its own heuristic's key groups.
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
    monkeypatch.delenv("HELION_AOT_DATA_DIR", raising=False)
    files = {}
    for name, value in (("first", 16), ("second", 64)):
        data_dir = tmp_path / name
        if named == "working directory":
            data_dir = data_dir / ".helion_aot"
        data_dir.mkdir(parents=True)
        files[name] = data_dir / "heuristic_demo.py"
        files[name].write_text(
            f"def key_demo(*args):\n    return {value}\n"
            f"def autotune_demo(*args):\n    return {{'block_sizes': [{value}]}}\n"
        )

    def go_to(name: str) -> None:
        if named == "working directory":
            monkeypatch.chdir(tmp_path / name)
        else:
            monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path / name))

    # One cache stands for the cache of every binding: of the kernel object
    # it is given, with the data directory its constructor would take then.
    # Its own heuristic file is none the lookup searches for, and the stubs
    # of the lookup and of the selector go.
    cache = _stub_export_cache(tmp_path / "source")
    cache._find_heuristic_file().unlink()
    del cache._find_heuristic_file
    del cache._get_heuristic_config
    fn = cache.kernel.kernel.fn
    args = (torch.empty(2),)

    def selected(kernel: Any) -> tuple[object, Path | None, list[int] | None]:
        """The key ``kernel`` gives a call, and the file and the config that
        the cache of a binding it makes now selects from."""
        key = kernel.specialization_key(args)[-1]
        cache.kernel.kernel = kernel
        cache.data_dir = aot_cache_module.get_aot_data_dir()
        config = cache._get_heuristic_config(cache.args)
        return key, cache._find_heuristic_file(), config and config.block_sizes

    HeuristicKeyFunction.clear_cache()
    AOTAutotuneCache.clear_caches()
    try:
        go_to("first")
        one = helion.aot_kernel(fn)
        assert selected(one) == (16, files["first"], [16])
        go_to("second")
        two = helion.aot_kernel(fn)
        assert selected(two) == (64, files["second"], [64])
        # The first object keeps the key it loaded, and the file: a binding
        # it makes under the second directory selects from the first one's.
        assert selected(one) == (16, files["first"], [16])
        # A kernel without such a key function has no file to keep: its
        # cache looks up under the data directory of each binding.
        plain = helion.kernel(fn)
        cache.kernel.kernel = plain
        cache.data_dir = aot_cache_module.get_aot_data_dir()
        assert cache._find_heuristic_file() == files["second"]
        go_to("first")
        cache.data_dir = aot_cache_module.get_aot_data_dir()
        assert cache._find_heuristic_file() == files["first"]
        # A third object that finds the first one's file shares its key.
        three = helion.aot_kernel(fn)
        assert selected(three) == (16, files["first"], [16])
        assert three._key_fn._key_fn is one._key_fn._key_fn
        # The second object stays with its own under the first directory.
        assert selected(two) == (64, files["second"], [64])
    finally:
        HeuristicKeyFunction.clear_cache()
        AOTAutotuneCache.clear_caches()


@pytest.mark.parametrize(
    "modes",
    [("collect", "evaluate"), ("evaluate", "collect")],
    ids=["collect-first", "evaluate-first"],
)
def test_the_key_function_of_an_aot_kernel_follows_the_mode_of_its_own_first_call(
    modes: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Two kernel objects over one function with a heuristic next to its
    # source, first called in two modes: each keys by the mode of its own
    # first call, the heuristic's key in evaluate mode and all shape
    # features in every other. The second object used to get the first
    # one's answer, which was kept by the source file and the name: after a
    # collect-mode object, all features beside the heuristic's config in
    # evaluate mode; after an evaluate-mode object, the heuristic's key in
    # collect mode, which is to tune every shape.
    _lookup_hardware(monkeypatch)
    monkeypatch.delenv("HELION_AOT_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "_helion_aot_source_cuda_sm100.py").write_text(
        "def key_demo(*args):\n    return 64\n"
    )
    args = (torch.empty(2),)
    expected = {"evaluate": 64, "collect": aot_key(*args)}

    HeuristicKeyFunction.clear_cache()
    aot_cache_module.clear_heuristic_cache()
    try:
        keys = []
        for mode in modes:
            monkeypatch.setenv("HELION_AOT_MODE", mode)
            keys.append(HeuristicKeyFunction(str(tmp_path / "source.py"), "demo"))
            assert keys[-1](*args) == expected[mode]
        # Each object keeps what it loaded once the mode changed.
        assert [key(*args) for key in keys] == [expected[mode] for mode in modes]
    finally:
        HeuristicKeyFunction.clear_cache()
        aot_cache_module.clear_heuristic_cache()


@pytest.mark.parametrize(
    "policy", [None, CuteStructuralPolicy()], ids=["plain", "policy"]
)
def test_a_lookup_names_a_linked_heuristic_by_its_link(
    policy: CuteStructuralPolicy | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The answer is the file's name in its resolved directory, here a data
    # directory named by itself and by a link to it. The name is not
    # resolved: a heuristic that is a link is read through the link, so a
    # link that is swapped is followed as a file rewritten in place is, by
    # the next export and, under a structural policy, the next selection.
    # Resolved, the answer named the link's first target until the lookups
    # were cleared.
    _lookup_hardware(monkeypatch)
    data = tmp_path / "aot"
    data.mkdir()
    (data / "tuned.py").touch()
    link = policy_path(data / "heuristic_demo.py", policy)
    link.symlink_to("tuned.py")
    (tmp_path / "linked").symlink_to(data)
    aot_cache_module.clear_heuristic_cache()
    try:
        for directory in (data, tmp_path / "linked"):
            found = aot_cache_module.find_heuristic_file(
                tmp_path / "source.py", "demo", directory, policy=policy
            )
            assert found == link
    finally:
        aot_cache_module.clear_heuristic_cache()


@pytest.mark.parametrize("named", ["relative", "linked"])
@pytest.mark.parametrize("directory", ["source", "HELION_HEURISTIC_DIR", "data"])
def test_a_lookup_under_a_policy_follows_its_directories(
    directory: str, named: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Under a structural policy a model is read at each selection, and the
    # key of the lookup holds every directory a candidate is searched in,
    # resolved as the answer's is: the source file's,
    # ``HELION_HEURISTIC_DIR`` and the data directory. A relative one under
    # another working directory, or a link to a directory that is
    # retargeted, is another directory, whose model the lookup finds. With
    # one of them kept as it is spelled, the key answered with the model of
    # the first directory, which the answer names now that it holds a
    # resolved directory.
    _lookup_hardware(monkeypatch)
    policy = CuteStructuralPolicy()
    link = tmp_path / "current"
    file = "heuristic_demo.py"
    if directory == "source":
        file = "_helion_aot_source_cuda_sm100.py"
    for name in ("first", "second"):
        model = policy_path(tmp_path / name / "models" / file, policy)
        model.parent.mkdir(parents=True)
        model.write_text(name)

    def found(name: str) -> str:
        if named == "relative":
            monkeypatch.chdir(tmp_path / name)
            models = "models"
        else:
            link.unlink(missing_ok=True)
            link.symlink_to(tmp_path / name / "models")
            models = str(link)
        source = str(tmp_path / "source.py")
        data_dir = None
        if directory == "source":
            # The name the kernel's code has for its file.
            source = f"{models}/source.py"
        elif directory == "data":
            monkeypatch.setenv("HELION_AOT_DATA_DIR", models)
            data_dir = aot_cache_module.get_aot_data_dir()
        else:
            monkeypatch.setenv("HELION_HEURISTIC_DIR", models)
        model = aot_cache_module.find_heuristic_file(
            source, "demo", data_dir, policy=policy
        )
        assert model is not None
        return model.read_text()

    order = ["first", "second", "first"]
    aot_cache_module.clear_heuristic_cache()
    try:
        assert [found(name) for name in order] == order
    finally:
        aot_cache_module.clear_heuristic_cache()


def test_a_rewritten_standalone_file_is_imported_as_written(tmp_path: Path) -> None:
    # One kernel on two hardware ids, whose exports have the same size. The
    # second export replaces a file
    # that has been imported, within the second it was written in. The
    # writer removes the bytecode of the file it replaces, so the import
    # that follows runs the file as written.
    output_path = tmp_path / "source_demo_standalone.py"
    cache = _stub_export_cache(tmp_path)

    def export(hardware: str, value: int) -> None:
        cache.hardware_id = hardware
        cache.kernel.to_triton_code = lambda _config: _stub_code(value)
        cache._maybe_run_compile()

    AOTAutotuneCache.clear_caches()
    try:
        export("first", 16)
        before, after = import_after_rewrite(output_path, lambda: export("second", 32))
        assert (before.demo(torch.empty(2)), after.demo(torch.empty(2))) == (16, 32)
    finally:
        AOTAutotuneCache.clear_caches()


def test_an_export_goes_on_where_bytecode_cannot_be_removed(tmp_path: Path) -> None:
    # The removal of the bytecode is best effort. Here the bytecode of the
    # file is in a read-only directory, from which this process cannot
    # remove it, as it cannot from one that another account wrote. The
    # export on another hardware id replaces the file all the same, and the
    # first one's next call writes the file again.
    output_path = tmp_path / "source_demo_standalone.py"
    bytecode = importlib.util.cache_from_source(output_path)
    cache = _stub_export_cache(tmp_path)

    def exported(hardware: str, value: int) -> int:
        cache.hardware_id = hardware
        cache.kernel.to_triton_code = lambda _config: _stub_code(value)
        cache._maybe_run_compile()
        return _call_exported(output_path, 2)

    AOTAutotuneCache.clear_caches()
    try:
        assert exported("first", 16) == 16
        py_compile.compile(str(output_path), bytecode, doraise=True)
        directory = os.path.dirname(bytecode)
        mode = stat.S_IMODE(os.stat(directory).st_mode)
        os.chmod(directory, 0o500)
        try:
            if os.access(directory, os.W_OK):
                pytest.skip("this process can remove files from a read-only directory")
            assert exported("second", 32) == 32
        finally:
            os.chmod(directory, mode)
        assert os.path.exists(bytecode)
        assert exported("first", 16) == 16
    finally:
        AOTAutotuneCache.clear_caches()


def _indexed_heuristic(blocks: tuple[int, ...], selected: int, style: str) -> str:
    """A heuristic for the stub kernel ``demo`` with a config per block size
    of ``blocks``, which selects the one at index ``selected``. ``style`` is
    where it keeps the configs: in a module-level ``CONFIGS``, or in the
    ``_C`` of ``autotune_demo`` as the generated heuristics do."""
    configs = [f"{{'block_sizes': [{block}]}}" for block in blocks]
    key = f"def key_demo(*args):\n    return {selected}\n"
    if style == "CONFIGS":
        return f"CONFIGS = [{', '.join(configs)}]\n{key}"
    listed = "".join(f"        {config},\n" for config in configs)
    return (
        f"{key}\n\ndef autotune_demo(*args):\n    _C = [\n{listed}    ]\n"
        "    return _C[key_demo(*args)]\n"
    )


@pytest.mark.parametrize("style", ["CONFIGS", "_C"])
def test_a_plain_dynamic_export_is_of_one_reading_of_its_heuristic(
    tmp_path: Path, style: str
) -> None:
    # A plain dynamic export embeds the heuristic, which selects among the
    # exported configs by index, so the configs and the embedded text are of
    # one reading of the file: also when the file is rewritten between two
    # exports of a process, which the bytes of the heuristic turn into a
    # new export, or while an export generates its code.
    path = tmp_path / "source_demo_standalone.py"
    generated: list[int] = []
    rewrites: list[str] = []

    def to_triton_code(config: Config) -> str:
        (block,) = config.block_sizes
        if rewrites:
            heuristic_path.write_text(rewrites.pop())
        generated.append(block)
        return _stub_code(block)

    cache = _stub_export_cache(
        tmp_path, heuristic=_indexed_heuristic((16, 32), 1, style)
    )
    cache.kernel.to_triton_code = to_triton_code
    heuristic_path = cache._find_heuristic_file()
    assert heuristic_path is not None

    def exported() -> int:
        cache._maybe_run_compile()
        return _call_exported(path, 2)

    AOTAutotuneCache.clear_caches()
    try:
        assert exported() == 32
        heuristic_path.write_text(_indexed_heuristic((64, 128, 256), 2, style))
        assert exported() == 256
        assert generated == [16, 32, 64, 128, 256]
        # The file is of these bytes: a repeated call generates nothing.
        assert exported() == 256
        assert generated == [16, 32, 64, 128, 256]
        # Rewritten again, and once more while that export generates its
        # code: the export is of the bytes it read, and the next call
        # exports the bytes the file holds then.
        heuristic_path.write_text(_indexed_heuristic((1, 2, 3, 4), 3, style))
        rewrites.append(_indexed_heuristic((16, 32), 1, style))
        assert exported() == 4
        assert exported() == 32
        assert generated == [16, 32, 64, 128, 256, 1, 2, 3, 4, 16, 32]
    finally:
        AOTAutotuneCache.clear_caches()


_C_FUNCTION = (
    "def autotune_demo(*args):\n"
    "    _C = [\n"
    "        {'block_sizes': [16]},\n"
    "        {'block_sizes': [64]},\n"
    "    ]\n"
    "    return _C[1]\n"
)


@pytest.mark.parametrize("held", [None, "held"])
def test_a_plain_dynamic_export_reads_the_configs_of_an_imported_function(
    held: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A heuristic written by hand may import ``autotune_<kernel>``: the
    # ``_C`` list is then in the file of the function, not in the bytes of
    # the heuristic the export read, where the function's first line is
    # some other text. Both configs are exported: sought in the heuristic's
    # own lines, the list was not found and the export was skipped.
    #
    # No digest an export is known by covers that file. A call that reads
    # other configs from it is skipped while its binding wrote the export
    # last, as any call of an unchanged entry is, also for a kernel that
    # holds overrides: the rejection of a binding the hook answers
    # otherwise for compares what the hook made of the same configs.
    module = "helion_test_imported_autotune"
    imported = tmp_path / f"{module}.py"
    imported.write_text("# The configs of demo.\n\n" + _C_FUNCTION)
    monkeypatch.syspath_prepend(tmp_path)
    path = tmp_path / "source_demo_standalone.py"
    generated: list[int] = []

    def to_triton_code(config: Config) -> str:
        generated.append(config.block_sizes[0])
        return _stub_code(config.block_sizes[0])

    cache = _stub_export_cache(
        tmp_path,
        heuristic=(
            f"from {module} import autotune_demo\n\n"
            "def key_demo(*args):\n    return 1\n"
        ),
    )
    cache.kernel.to_triton_code = to_triton_code
    cache.kernel._unsearched_overrides_identity = lambda: held
    AOTAutotuneCache.clear_caches()
    try:
        cache._maybe_run_compile()
        assert generated == [16, 64]
        assert _call_exported(path, 2) == 64
        imported.write_text(
            "# The configs of demo, edited.\n\n" + _C_FUNCTION.replace("[64]", "[128]")
        )
        cache._maybe_run_compile()
        assert generated == [16, 64]
        assert _call_exported(path, 2) == 64
    finally:
        AOTAutotuneCache.clear_caches()
        sys.modules.pop(module, None)


def test_a_static_export_reads_the_configs_of_the_bytes_it_selects_from(
    tmp_path: Path,
) -> None:
    # Replace a decision tree at the same path. The second export must
    # select and guard its variant from the new snapshot.
    descriptor = _C_FUNCTION.replace("[64]}", "[64], 'indexing': 'tensor_descriptor'}")
    cache = _stub_export_cache(tmp_path, static=True, heuristic=descriptor)
    del cache._get_heuristic_config
    cache.kernel.to_triton_code = lambda config: _stub_code(
        config.indexing == "tensor_descriptor"
    )
    output_path = tmp_path / "source_demo_standalone.py"
    view = torch.empty(3)[1:]
    AOTAutotuneCache.clear_caches()
    try:
        cache._maybe_run_compile()
        assert _call_exported(output_path, 2) is True
        with pytest.raises(ValueError, match="No standalone variant"):
            runpy.run_path(str(output_path))["demo"](view)
        cache._find_heuristic_file().write_text(_C_FUNCTION)
        cache._maybe_run_compile()
        assert runpy.run_path(str(output_path))["demo"](view) is False
    finally:
        AOTAutotuneCache.clear_caches()


_C_CONFIGS = [{"block_sizes": [16]}, {"block_sizes": [64]}]


@pytest.mark.parametrize(
    ("heuristic", "configs"),
    [
        ("import functools\n\n@functools.lru_cache\n" + _C_FUNCTION, _C_CONFIGS),
        (
            "import functools\n\n"
            "def logged(fn):\n"
            "    @functools.wraps(fn)\n"
            "    def wrapper(*args):\n"
            "        return fn(*args)\n"
            "    return wrapper\n\n"
            "@logged\n" + _C_FUNCTION,
            _C_CONFIGS,
        ),
        (
            _C_FUNCTION.replace("autotune_demo", "configs")
            + "\nimport functools\n\nautotune_demo = functools.partial(configs)\n",
            None,
        ),
    ],
    ids=["lru_cache", "wraps", "partial"],
)
def test_the_configs_of_a_wrapped_function_are_read_from_the_bytes(
    tmp_path: Path, heuristic: str, configs: list[dict[str, object]] | None
) -> None:
    # What ``autotune_<kernel>`` names may be a wrapper, one without code of
    # its own (``functools.lru_cache``) or with code that is not the
    # function's. The ``_C`` list is that of the function under the
    # decorators, as ``inspect.getsource`` reads it, and of the bytes the
    # module was executed from: the file holds another list by now. A
    # callable ``inspect.getsource`` has no text for (a ``functools.partial``)
    # has no list to read, which is no error.
    path = tmp_path / "heuristic_demo.py"
    source = heuristic.encode()
    module = AOTAutotuneCache._load_heuristic_module(path, None, source)
    path.write_text(heuristic.replace("16", "128"))
    try:
        assert (
            AOTAutotuneCache._parse_configs_from_autotune(module, "demo", path, source)
            == configs
        )
    finally:
        AOTAutotuneCache.clear_caches()


_KEY_FUNCTION = "def key_demo(*args):\n    return 1\n\n"


@pytest.mark.parametrize(
    "heuristic",
    [
        "import functools\n\n" + _KEY_FUNCTION + "@functools.lru_cache\n" + _C_FUNCTION,
        "import functools\n\n"
        + _KEY_FUNCTION
        + "@functools.lru_cache(\n    maxsize=None,\n)\n"
        + _C_FUNCTION,
        # A decorator of the heuristic's own, above ``key_<kernel>``.
        "import functools\n\n"
        "def logged(fn):\n"
        "    @functools.wraps(fn)\n"
        "    def wrapper(*args):\n"
        "        return fn(*args)\n"
        "    return wrapper\n\n"
        "@logged\n" + _C_FUNCTION + "\n" + _KEY_FUNCTION,
    ],
    ids=["lru_cache", "several_lines", "wraps_before_key"],
)
def test_a_plain_dynamic_export_of_a_decorated_autotune_selects_by_its_key(
    tmp_path: Path, heuristic: str
) -> None:
    # The configs of a decorated ``autotune_<kernel>`` are read from under
    # its decorators, whose lines begin the function's text, and the
    # exported file, which selects by ``key_<kernel>``, is executed with
    # what the decorators name: both configs are exported and the file
    # selects the second.
    path = tmp_path / "source_demo_standalone.py"
    generated: list[int] = []

    def to_triton_code(config: Config) -> str:
        generated.append(config.block_sizes[0])
        return _stub_code(config.block_sizes[0])

    cache = _stub_export_cache(tmp_path, heuristic=heuristic)
    cache.kernel.to_triton_code = to_triton_code
    AOTAutotuneCache.clear_caches()
    try:
        cache._maybe_run_compile()
        assert generated == [16, 64]
        assert _call_exported(path, 2) == 64
    finally:
        AOTAutotuneCache.clear_caches()


def test_static_aot_compile_dispatches_descriptor_alignment(tmp_path: Path) -> None:
    source_path = tmp_path / "source.py"
    source_path.write_text("def demo(x):\n    return x\n")
    namespace: dict[str, object] = {}
    exec(compile(source_path.read_text(), str(source_path), "exec"), namespace)
    kernel_function = namespace["demo"]
    heuristic_path = tmp_path / "_helion_aot_demo_cuda_sm100.py"
    heuristic_path.write_text("def autotune_demo(*args):\n    return {}\n")
    config = Config(block_sizes=[16])

    backing = torch.empty(32, dtype=torch.float32)
    aligned = backing.as_strided((2, 3), (4, 1), storage_offset=0)
    unaligned = backing.as_strided((2, 3), (4, 1), storage_offset=1)
    aligned_offset = backing.as_strided((2, 3), (4, 1), storage_offset=4)

    cache = _standalone_cache()
    cache.data_dir = tmp_path
    cache.hardware_id = "test-hardware"
    cache._get_heuristic_config = lambda _args: config
    result = 0

    def to_triton_code(_config: Config) -> str:
        return (
            f"from __future__ import annotations\n\ndef demo(x):\n    return {result}\n"
        )

    cache.kernel = SimpleNamespace(
        kernel=helion.kernel(kernel_function, static_shapes=True),
        _unsearched_config=lambda config, report=False: config,
        _unsearched_overrides_identity=lambda: None,
        to_triton_code=to_triton_code,
    )

    AOTAutotuneCache.clear_caches()
    for tensor, expected in ((aligned, 1), (unaligned, 2)):
        _bind_static_export_inputs(cache, tensor)
        result = expected
        cache._compile_current_static_shape(heuristic_path, "demo")

    output_path = tmp_path / "source_demo_standalone.py"
    module = _load_generated(output_path, "test_static_aot_descriptor_alignment")
    assert module.demo(torch.empty_strided((2, 3), (4, 1))) == 1
    assert module.demo(unaligned) == 2
    with pytest.raises(ValueError, match="No standalone variant"):
        module.demo(aligned_offset)
    AOTAutotuneCache.clear_caches()


def test_static_aot_compile_supports_non_file_kernel_source(tmp_path: Path) -> None:
    namespace: dict[str, object] = {}
    exec(compile("def demo(x):\n    return x\n", "<stdin>", "exec"), namespace)
    kernel_function = namespace["demo"]
    heuristic_path = tmp_path / "_helion_aot_demo_cuda_sm100.py"
    heuristic_path.write_text("def autotune_demo(*args):\n    return {}\n")
    config = Config(block_sizes=[16])

    cache = _standalone_cache()
    cache.data_dir = tmp_path
    cache.hardware_id = "test-hardware"
    cache._get_heuristic_config = lambda _args: config
    cache.kernel = SimpleNamespace(
        kernel=helion.kernel(kernel_function, static_shapes=True),
        _unsearched_config=lambda config, report=False: config,
        _unsearched_overrides_identity=lambda: None,
        to_triton_code=lambda _config: (
            "from __future__ import annotations\n\ndef demo(x):\n    return 2\n"
        ),
    )

    _bind_static_export_inputs(cache, torch.empty(2))
    AOTAutotuneCache.clear_caches()
    cache._compile_current_static_shape(heuristic_path, "demo")
    output_path = tmp_path / "demo_standalone.py"
    assert output_path.exists()
    module = _load_generated(output_path, "test_static_aot_non_file")
    assert module.demo(torch.empty(2)) == 2

    other_dir = tmp_path / "other"
    cache.data_dir = other_dir
    cache._compile_current_static_shape(heuristic_path, "demo")
    other_output = other_dir / "demo_standalone.py"
    assert other_output.exists()
    AOTAutotuneCache.clear_caches()


def test_static_aot_compile_serializes_concurrent_variants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "source.py"
    source_path.write_text("def demo(x):\n    return x\n")
    namespace: dict[str, object] = {}
    exec(compile(source_path.read_text(), str(source_path), "exec"), namespace)
    kernel_function = namespace["demo"]
    heuristic_path = tmp_path / "_helion_aot_demo_cuda_sm100.py"
    heuristic_path.write_text("def autotune_demo(*args):\n    return {}\n")
    config = Config(block_sizes=[16])
    codegen_barrier = threading.Barrier(2)

    def make_cache(size: int) -> AOTAutotuneCache:
        cache = _standalone_cache()
        cache.data_dir = tmp_path
        cache.hardware_id = "test-hardware"
        cache._get_heuristic_config = lambda _args: config

        def to_triton_code(_config: Config) -> str:
            codegen_barrier.wait(timeout=5)
            return (
                "from __future__ import annotations\n\n"
                f"def demo(x):\n    return {size}\n"
            )

        cache.kernel = SimpleNamespace(
            kernel=helion.kernel(kernel_function, static_shapes=True),
            _unsearched_config=lambda config, report=False: config,
            _unsearched_overrides_identity=lambda: None,
            to_triton_code=to_triton_code,
        )
        _bind_static_export_inputs(cache, torch.empty(size))
        return cache

    import helion.autotuner.aot_compile as aot_compile

    original_generate = aot_compile.generate_standalone_file
    active_writers = 0
    max_active_writers = 0
    writers_lock = threading.Lock()

    def tracked_generate(
        kernel_name: str,
        triton_codes: list[str],
        heuristic_code: str,
        output_dir: Path,
        kernel_source_file: str | None = None,
        dispatch_keys: list[tuple[object, ...]] | None = None,
        tensor_descriptor_guards: bool = False,
    ) -> Path:
        nonlocal active_writers, max_active_writers
        with writers_lock:
            active_writers += 1
            max_active_writers = max(max_active_writers, active_writers)
        try:
            time.sleep(0.05)
            return original_generate(
                kernel_name,
                triton_codes,
                heuristic_code,
                output_dir,
                kernel_source_file,
                dispatch_keys,
                tensor_descriptor_guards,
            )
        finally:
            with writers_lock:
                active_writers -= 1

    monkeypatch.setattr(aot_compile, "generate_standalone_file", tracked_generate)
    AOTAutotuneCache.clear_caches()
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(
                make_cache(size)._compile_current_static_shape,
                heuristic_path,
                "demo",
            )
            for size in (2, 3)
        ]
        for future in futures:
            future.result()

    assert max_active_writers == 1
    module = _load_generated(
        tmp_path / "source_demo_standalone.py",
        "test_static_aot_concurrent",
    )
    assert module.demo(torch.empty(2)) == 2
    assert module.demo(torch.empty(3)) == 3
    AOTAutotuneCache.clear_caches()


@helion.aot_kernel()
def _explicit_aot_pointwise(x):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        out[tile] = x[tile] + 1
    return out


class _ExplicitAOTProvider(LocalBenchmarkProvider):
    pass


@onlyBackends(["triton", "cute"])
def test_collected_winners_are_private_to_the_filter_and_timer(monkeypatch, tmp_path):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", "collect")
    args = (torch.arange(16.0),)

    def cache(block, scale):
        kernel = helion.aot_kernel(
            _explicit_aot_pointwise.fn,
            autotune_config_filter=lambda c: c if c.block_sizes == [block] else None,
            autotune_benchmark_fn=lambda *args: [scale],
        )
        return AOTAutotuneCache(BaseSearch(cpu_bind(kernel, args), args))

    with cpu_render_target():
        for block, scale in ((8, 1), (16, 1), (8, 2)):
            entry = cache(block, scale)
            assert entry.get() is None
            entry._add_tuned_config(
                entry.kernel.kernel.name, Config(block_sizes=[block]), entry.shape_key
            )
            entry._save_tuned_configs()
        for block, scale in ((8, 2), (8, 1), (16, 1)):
            assert cache(block, scale).get() == Config(block_sizes=[block])


def _aot_timings(configs, **kwargs):
    return [BenchmarkResult(c, lambda: None, 1.0, "ok", 0.0) for c in configs]


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("force", [False, True])
def test_measurement_shares_proposals_after_callback_side_effects(
    monkeypatch, tmp_path, force
):
    _check_measurement_after_callback_side_effects(
        monkeypatch, tmp_path, cpu_bind, force
    )


@onlyBackends(["triton", "cute"])
@skipIfRefEager("requires a compiler binding")
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(), reason="needs template lowering"
)
def test_lowered_measurement_shares_proposals_after_callback_side_effects(
    monkeypatch, tmp_path
):
    from helion._compiler._inductor.template_buffer import _bind_kernel_for_lowering

    def lower(kernel, args):
        spec = infer_output_spec(kernel, args)
        return _bind_kernel_for_lowering(kernel, args, output_spec=spec)

    _check_measurement_after_callback_side_effects(monkeypatch, tmp_path, lower, False)


def _check_measurement_after_callback_side_effects(monkeypatch, tmp_path, bind, force):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    choices = [Config(block_sizes=[n]) for n in (8, 16)]
    shapes = [(torch.arange(n),) for n in (32, 64)]

    def make_kernel(calls=0, readings=()):
        readings = list(readings)

        def admit(c):
            nonlocal calls
            calls += 1
            return c

        def timer(fns, **kwargs):
            readings.append(len(fns))
            return [1.0] * len(fns)

        return helion.aot_kernel(
            _explicit_aot_pointwise.fn,
            static_shapes=True,
            autotune_effort="quick",
            autotune_config_filter=admit,
            autotune_benchmark_fn=timer,
        )

    def cache(kernel, args):
        return AOTAutotuneCache(FiniteSearch(bind(kernel, args), args, choices))

    with cpu_render_target():
        monkeypatch.setenv("HELION_AOT_MODE", "collect")
        kernel = make_kernel()
        for args, choice in zip(shapes, choices, strict=True):
            entry = cache(kernel, args)
            (winner,), _indices = entry.autotuner._apply_config_filter([choice])
            entry.autotuner.settings.autotune_benchmark_fn([lambda: None], repeat=1)
            entry._add_tuned_config(kernel.name, winner, entry.shape_key)
            entry._save_tuned_configs()
        # Winner reuse still requires the exact state before search.
        assert cache(kernel, shapes[0]).get() is None
        assert cache(make_kernel(), shapes[0]).get() == choices[0]
        # An independent sweep can start at the state the measure process
        # will be in after its first two calls. Keep its proposals separate.
        other = cache(make_kernel(calls=2), shapes[0])
        other._add_tuned_config(kernel.name, Config(block_sizes=[4]), other.shape_key)
        other._save_tuned_configs()

        # The exact state before the second search may also be the start
        # of another sweep. Both a hit and a forced search there must keep
        # the proposals available to both sweeps.
        overlap = cache(make_kernel(1, [1]), shapes[1])
        if force:
            overlap._add_tuned_config(kernel.name, choices[1], overlap.shape_key)
            overlap._save_tuned_configs()
        else:
            assert overlap._get_usable_config() == choices[1]
        reloaded = cache(make_kernel(1, [1]), shapes[1])
        assert reloaded._get_all_configs_for_kernel(kernel.name) == [choices[1]]

        # Start with fresh callbacks as in a separate measure process.
        # Measuring the first shape also changes the filter's counter.
        monkeypatch.setenv("HELION_AOT_MODE", "measure")
        kernel = make_kernel()
        for args in shapes:
            entry = cache(kernel, args)
            entry.autotuner.benchmark_provider = Mock(benchmark=_aot_timings)
            with patch.object(entry.autotuner, "_prepare"):
                assert entry.measure_all_configs() == [(c, 1.0) for c in choices]


@onlyBackends(["triton", "cute"])
@skipIfRefEager("requires a compiler binding")
@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(), reason="needs template lowering"
)
def test_delayed_lowering_keeps_its_measurement_sweep(monkeypatch, tmp_path):
    from helion._compiler._inductor.template_buffer import _bind_kernel_for_lowering

    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "collect")
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    args = (torch.arange(32),)

    def timer(readings):
        def record(fns, **kwargs):
            readings.append(len(fns))
            return [1.0] * len(fns)

        return record

    kernel = helion.aot_kernel(
        _explicit_aot_pointwise.fn,
        static_shapes=True,
        autotune_effort="quick",
        autotune_benchmark_fn=timer([]),
    )

    def policy(spec, *, refresh=False):
        bound = _bind_kernel_for_lowering(kernel, args, output_spec=spec)
        if refresh:
            # Another template ran between binding and code generation.
            kernel.settings.autotune_benchmark_fn([])
            selection = captured_selection(kernel, spec)
            assert selection is not None
            selection.refresh_callbacks(bound.kernel)
        return AOTAutotuneCache(BaseSearch(bound, args))._policy

    with cpu_render_target():
        first = policy(infer_output_spec(kernel, args))
        kernel.settings.autotune_benchmark_fn([])
        pending = infer_output_spec(kernel, args)
        refreshed = policy(pending, refresh=True)
        kernel.settings.autotune_benchmark_fn = timer([2])
        other = policy(infer_output_spec(kernel, args))
        delayed = policy(pending)
        assert refreshed == delayed
        assert delayed.winner != first.winner
        assert delayed.measurement == first.measurement != other.measurement
        # Executing the old graph must leave the new sweep intact.
        kernel.settings.autotune_benchmark_fn([])
        eager = AOTAutotuneCache(BaseSearch(cpu_bind(kernel, args), args))
        assert eager._policy.measurement == other.measurement

        # A fresh callback can reproduce a graph digest from mid-sweep.
        readings = [0]
        kernel.settings.autotune_benchmark_fn = timer(readings)
        again = infer_output_spec(kernel, args)
        assert again == pending
        # The first lowering can be on a copy of the graph.
        initial = policy(copy.deepcopy(again))
        assert initial.measurement == delayed.winner
        assert policy(pending) == delayed

        # Capture two equal graphs before lowering either. Replacing the
        # timer or switching the tuning file starts a new sweep.
        for change in ("timer", "file"):
            kernel.settings.autotune_benchmark_fn([lambda: None])
            queued = infer_output_spec(kernel, args)
            if change == "timer":
                readings = readings.copy()
                kernel.settings.autotune_benchmark_fn = timer(readings)
            else:
                with monkeypatch.context() as other_dir:
                    other_dir.setenv("HELION_AOT_DATA_DIR", str(tmp_path / "other"))
                    policy(infer_output_spec(kernel, args))
            fresh = infer_output_spec(kernel, args)
            assert queued == fresh
            old = _bind_kernel_for_lowering(kernel, args, output_spec=queued)
            entry = AOTAutotuneCache(BaseSearch(old, args))
            assert entry._policy.measurement == initial.measurement
            before = readings.copy()
            old.settings.autotune_benchmark_fn([])
            assert readings == before
            initial = policy(fresh)
            assert initial.measurement == entry._policy.winner


@onlyBackends(["triton", "cute"])
def test_hybrid_records_proposals_before_the_filter_rewrites_them(
    monkeypatch, tmp_path
):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    args = (torch.arange(32.0),)

    def admit(c):
        if c.block_sizes[0] in (8, 16):
            c.block_sizes[0] = 32
            return c
        return None

    def cache():
        kernel = helion.aot_kernel(
            _explicit_aot_pointwise.fn, autotune_config_filter=admit
        )
        search = LLMSeededSearch(
            cpu_bind(kernel, args),
            args,
            llm_max_rounds=0,
            second_stage_algorithm="FiniteSearch",
            second_stage_kwargs={
                "configs": [Config(block_sizes=[n]) for n in (8, 16)],
                "benchmark_provider_cls": Mock(
                    return_value=Mock(benchmark=_aot_timings)
                ),
            },
        )
        return AOTAutotuneCache(search)

    with cpu_render_target():
        monkeypatch.setenv("HELION_AOT_MODE", "collect")
        entry = cache()
        entry.autotuner._autotune_metrics = AutotuneMetrics()
        winner = entry.autotuner._autotune()
        assert winner.block_sizes == [32]
        with patch.object(entry.kernel, "compile_config", return_value=lambda x: x + 1):
            entry.put(winner)
        monkeypatch.setenv("HELION_AOT_MODE", "measure")
        measured = cache()
        proposals = measured._get_all_configs_for_kernel(measured.kernel.kernel.name)
        assert [c.block_sizes for c in proposals] == [[8], [16]]
        measured.autotuner.benchmark_provider = Mock(benchmark=_aot_timings)
        with patch.object(measured.autotuner, "_prepare"):
            assert measured.measure_all_configs() == [(winner, 1.0)]


@onlyBackends(["triton"])
def test_backfill_replays_only_original_proposals(monkeypatch, tmp_path):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "collect")
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("HELION_SKIP_CACHE", raising=False)

    def make(factor):
        def multiply(config):
            config.block_sizes[0] *= factor
            return config

        return helion.aot_kernel(
            _explicit_aot_pointwise.fn,
            static_shapes=True,
            autotune_config_filter=multiply,
        )

    kernel = make(2)

    def cache(n, owner=kernel):
        args = (torch.arange(n),)
        return AOTAutotuneCache(BaseSearch(cpu_bind(owner, args), args))

    def collect(entry, size):
        (winner,), _ = entry.autotuner._apply_config_filter(
            [Config(block_sizes=[size])]
        )
        with patch.object(entry.kernel, "compile_config", return_value=lambda x: x + 1):
            entry.put(winner)
        return winner

    with cpu_render_target():
        # The same winner in another sweep provides no input for this one.
        left = cache(32)
        other = collect(cache(64, make(4)), 4)
        left._save_for_left_search(other)
        assert cache(32).get() is None

        winner = collect(cache(64), 8)
        assert winner == other
        left._save_for_left_search(winner)
        saved = cache(32).get()
        assert saved is not None and saved.block_sizes == [16]
        monkeypatch.setenv("HELION_AOT_MODE", "measure")
        measured = cache(32)
        proposals = measured._get_all_configs_for_kernel(kernel.name)
        assert [c.block_sizes for c in proposals] == [[8]]
        measured.autotuner.benchmark_provider = Mock(benchmark=_aot_timings)
        with patch.object(measured.autotuner, "_prepare"):
            assert measured.measure_all_configs() == [(winner, 1.0)]


@onlyBackends(["triton"])
def test_measurement_filter_runs_outside_the_search(monkeypatch, tmp_path):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_MODE", "measure")
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    args = (torch.arange(32),)
    kernel = helion.aot_kernel(
        _explicit_aot_pointwise.fn,
        autotune_config_filter=lambda c: c,
        measure_fn=lambda: iter([args]),
    )
    seen = []

    def observe(config):
        seen.append(
            (
                measured.kernel.settings,
                _SEARCHED_CASES.get(),
                variable_here("TRITON_CACHE_DIR"),
            )
        )
        return config

    with cpu_render_target():
        measured = AOTAutotuneCache(BaseSearch(cpu_bind(kernel, args), args))
        proposal = Config(block_sizes=[8])
        measured._add_tuned_config(kernel.name, proposal, measured.shape_key)
        measured.autotuner.benchmark_provider = Mock(benchmark=_aot_timings)
        outer = Mock(spec=_SearchedCases)
        with (
            patch.object(kernel.settings, "autotune_config_filter", observe),
            patch.object(measured.autotuner, "_prepare"),
            patch.object(
                type(measured.kernel), "compile_config", return_value=lambda x: x + 1
            ),
            patch("triton.testing.do_bench", return_value=1.0),
            own_settings(kernel.settings),
            temporary_cache_directory("TRITON_CACHE_DIR", "helion_aot_") as directory,
            _searching_for(outer),
        ):
            assert measured.measure_all_configs() == [(proposal, 1.0)]
            measured._run_measure_fn_workflow()
            assert _SEARCHED_CASES.get() is outer
            assert measured.kernel.settings is not kernel.settings
            assert variable_here("TRITON_CACHE_DIR") == directory
        assert len(seen) == 2
        for settings, search, cache_directory in seen:
            assert settings is kernel.settings
            assert search is cache_directory is None


@onlyBackends(["triton", "cute"])
def test_collected_filter_inputs_preserve_nan_payloads(monkeypatch, tmp_path):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    args = (torch.arange(32.0),)
    payloads = ["7ff8000000000001", "7ff8000000000002"]
    # A user dictionary that looks like the float encoding is still a dictionary.
    tag = {"float64 bits": "user"}
    proposals = [
        Config.from_dict({"value": (struct.unpack(">d", bytes.fromhex(bits))[0], tag)})
        for bits in payloads
    ]
    kernel = helion.aot_kernel(
        _explicit_aot_pointwise.fn,
        autotune_config_filter=lambda c: Config(block_sizes=[8]),
    )
    with cpu_render_target():
        monkeypatch.setenv("HELION_AOT_MODE", "collect")
        bound = cpu_bind(kernel, args)
        entry = AOTAutotuneCache(FiniteSearch(bound, args, proposals))
        accepted, _indices = entry.autotuner._apply_config_filter(proposals)
        assert accepted == [Config(block_sizes=[8])] * 2
        entry._add_tuned_config(kernel.name, accepted[0], entry.shape_key)
        entry._save_tuned_configs()
        monkeypatch.setenv("HELION_AOT_MODE", "measure")
        measured = AOTAutotuneCache(FiniteSearch(bound, args, proposals))
        restored = measured._get_all_configs_for_kernel(kernel.name)
        assert [struct.pack(">d", c["value"][0]).hex() for c in restored] == payloads
        assert all(
            isinstance(c["value"], tuple) and c["value"][1] == tag for c in restored
        )


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("opaque", [False, True])
def test_measurement_checks_policy_and_filters_both_workflows(
    monkeypatch, tmp_path, opaque
):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    args = (torch.arange(16.0),)

    def cache(scale, state):
        # A rejected config, an in-place rewrite and a non-idempotent
        # filter. The CSV has to say what was measured.
        def admit(c):
            if state and c.block_sizes[0] in map(
                int, os.environ["HELION_TEST_BLOCK"].split(",")
            ):
                c.block_sizes[0] = 32
                return c
            return None

        kernel = helion.aot_kernel(
            _explicit_aot_pointwise.fn,
            autotune_config_filter=admit,
            autotune_benchmark_fn=lambda *args: [scale],
            measure_fn=lambda: iter([args]),
        )
        configs = [Config(block_sizes=[size]) for size in (8, 16)]
        return AOTAutotuneCache(FiniteSearch(cpu_bind(kernel, args), args, configs))

    def add(entry, size):
        entry._add_tuned_config(
            entry.kernel.kernel.name, Config(block_sizes=[size]), entry.shape_key
        )
        entry._save_tuned_configs()

    timed = []

    def benchmark(configs, **kwargs):
        timed.extend(configs)
        return _aot_timings(configs)

    with cpu_render_target():
        monkeypatch.setenv("HELION_AOT_MODE", "collect")
        monkeypatch.setenv("HELION_TEST_BLOCK", "16")
        add(cache(2, True), 64)
        add(cache(1, False), 128)
        if opaque:
            # Even an opaque filter must not erase the timer partition.
            add(cache(2, object()), 256)
            # An unknown filter accepted this config. Ours must screen it.
            add(cache(1, object()), 8)
        entry = cache(1, object() if opaque else True)
        # Run the real search and collection handoff. Collection stores
        # [32], which the filter would drop if it saw that as a proposal.
        entry.autotuner.benchmark_provider = Mock(benchmark=benchmark)
        expected = Config(block_sizes=[32])
        with patch.object(entry.kernel, "compile_config", return_value=lambda x: x + 1):
            winner = entry.autotuner._autotune()
            # A later proposal produces the same winner, but the
            # measurement filter can still reject that proposal.
            monkeypatch.setenv("HELION_TEST_BLOCK", "16,8")
            entry.autotuner._apply_config_filter([Config(block_sizes=[8])])
            entry.put(winner)
        assert timed == [expected]
        timed.clear()
        assert entry._tuned_configs[entry.kernel.kernel.name][-1].config == expected
        if opaque:
            assert cache(1, object()).get() is None
        else:
            assert cache(1, True).get() == expected
        monkeypatch.setenv("HELION_AOT_MODE", "measure")
        measured = cache(1, object() if opaque else True)
        name = measured.kernel.kernel.name
        proposals = [[8], [16]] if opaque else [[16], [8]]
        assert [
            c.block_sizes for c in measured._get_all_configs_for_kernel(name)
        ] == proposals
        search = measured.autotuner
        search.benchmark_provider = Mock()
        search.benchmark_provider.benchmark = benchmark
        with (
            patch.object(search, "_prepare"),
            patch.object(search, "_backend_admits", return_value=True),
        ):
            monkeypatch.setenv("HELION_TEST_BLOCK", "64")
            assert measured.measure_all_configs() == []
            assert timed == []
            monkeypatch.setenv("HELION_TEST_BLOCK", "16")
            assert measured.measure_all_configs() == [(expected, 1.0)]
        assert timed == [expected]
        # Both accepted during the second workflow. Time the one result once.
        monkeypatch.setenv("HELION_TEST_BLOCK", "16,8")
        with (
            patch.object(
                type(measured.kernel), "compile_config", return_value=lambda *args: None
            ) as compile_config,
            patch("triton.testing.do_bench", return_value=1.25),
        ):
            measured._run_measure_fn_workflow()
        compile_config.assert_called_once_with(expected)
        with measured._measurements_file.open() as rows:
            assert [json.loads(row["config"]) for row in csv.DictReader(rows)] == [
                dict(expected)
            ] * 2
        assert [
            c.block_sizes for c in measured._get_all_configs_for_kernel(name)
        ] == proposals


@onlyBackends(["cute"])
def test_flash_measurement_shares_proposals_across_different_compiler_seeds(
    monkeypatch, tmp_path
):
    _lookup_hardware(monkeypatch)
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", "collect")
    shapes = [
        tuple(torch.empty(1, 2, n, 128, dtype=torch.bfloat16) for _ in range(3))
        for n in (128, 4096)
    ]
    choices = [Config(block_sizes=[1, size, 128]) for size in (64, 128)]
    with cpu_target(), memoized_flash_fragments():
        kernel = helion.aot_kernel(
            import_example("attention").attention_output.fn,
            static_shapes=True,
            fast_math=True,
            measure_fn=lambda: iter(shapes),
        )
        entries = []
        for args, choice in zip(shapes, choices, strict=True):
            bound = cpu_bind(kernel, args)
            assert bound.config_spec.cute_flash_search_enabled
            entry = AOTAutotuneCache(FiniteSearch(bound, args, choices))
            entry._add_tuned_config(kernel.name, choice, entry.shape_key)
            entry._save_tuned_configs()
            entries.append(entry)
        a, b = entries
        assert (
            a.kernel.config_spec.compiler_seed_configs
            != b.kernel.config_spec.compiler_seed_configs
        )
        assert a.shape_key.search_policy_hash != b.shape_key.search_policy_hash
        for entry in entries:
            entry._tuned_configs = entry._load_tuned_configs()
            assert entry._get_all_configs_for_kernel(kernel.name) == choices
            search = entry.autotuner
            search.benchmark_provider = Mock()
            with (
                patch.object(search, "_prepare"),
                patch.object(
                    search, "benchmark", return_value=SimpleNamespace(perf=1.0)
                ),
            ):
                assert entry.measure_all_configs() == [(c, 1.0) for c in choices]
        with (
            patch.object(
                type(a.kernel), "compile_config", return_value=lambda *args: None
            ) as compile_config,
            patch("triton.testing.do_bench", return_value=1.25),
        ):
            a._run_measure_fn_workflow()
        assert [call.args[0] for call in compile_config.call_args_list] == choices * 2
        with a._measurements_file.open() as rows:
            hashes = [row["shape_hash"] for row in csv.DictReader(rows)]
        assert len(set(hashes)) == 2
        assert hashes[:4] == hashes[4:]


@onlyBackends(["triton", "cute"])
def test_custom_provider_aot_artifacts_are_deterministic(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", "collect")
    monkeypatch.delenv("HELION_SKIP_CACHE", raising=False)
    monkeypatch.delenv("HELION_ASSERT_CACHE_HIT", raising=False)
    args = (torch.arange(8, dtype=torch.float32),)
    with (
        cpu_render_target(),
        patch.object(
            aot_cache_module,
            "get_hardware_info",
            return_value=HardwareInfo(
                device_kind="cuda",
                hardware_name="CPU bookkeeping proof",
                runtime_version="0",
                compute_capability="sm100",
            ),
        ),
    ):
        bound = cpu_bind(_explicit_aot_pointwise, args)
        config = bound.config_spec.default_config()

        def make_cache():
            search = FiniteSearch(
                bound,
                args,
                [config, Config(block_sizes=[16])],
                benchmark_provider_cls=partial(_ExplicitAOTProvider),
            )
            return AOTAutotuneCache(search)

        first = make_cache()
        # Real collection bookkeeping, with the device launch replaced by the
        # equivalent CPU result. No benchmark provider or timer executes.
        with (
            patch.object(first, "_run_autotune_trials", return_value=config) as tune,
            patch.object(bound, "compile_config", return_value=lambda x: x + 1),
        ):
            assert first.autotune() == config
        tune.assert_called_once()
        second = make_cache()
        assert first.shape_key == second.shape_key
        # Explicit collection owns this artifact even though automatic winner
        # caching is disabled for its custom benchmark provider.
        monkeypatch.setenv("HELION_ASSERT_CACHE_HIT", "1")
        with patch.object(second, "_run_autotune_trials") as tune:
            assert second.autotune() == config
        tune.assert_not_called()
        assert len(second._tuned_configs[bound.kernel.name]) == 1
        for cache in (first, second):
            cache._save_measurement(bound.kernel.name, cache.shape_key, config, 1.0, {})
        rows = list(csv.DictReader(first._measurements_file.open()))
        assert rows[0]["shape_hash"] == rows[1]["shape_hash"]
        monkeypatch.setenv("HELION_AOT_MODE", "evaluate")
        assert make_cache().shape_key == first.shape_key
        assert "cache reuse is disabled" not in caplog.text


@helion.aot_kernel()
def _explicit_aot_sum(x, total):
    for tile in hl.tile(x.numel()):
        hl.atomic_add(total, [tile], x[tile])


@onlyBackends(["triton", "cute"])
def test_collection_leaves_the_arguments_as_they_were(monkeypatch, tmp_path):
    """The run that the hashes are of is not the caller's. The call that tunes the
    kernel runs it afterwards, and would count twice. Host code that asks whether x
    requires a gradient gets the caller's answer: the hashes are those of that call."""
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", "collect")
    hardware = HardwareInfo("cuda", "CPU bookkeeping proof", "0", "sm100")
    x, total = torch.ones(8, requires_grad=True), torch.zeros(8)
    with (
        cpu_render_target(),
        patch.object(aot_cache_module, "get_hardware_info", return_value=hardware),
    ):
        bound = cpu_bind(_explicit_aot_sum, (x, total))
        config = bound.config_spec.default_config()
        configs = [config, Config(block_sizes=[16])]
        cache = AOTAutotuneCache(FiniteSearch(bound, (x, total), configs))
        runs = []

        def run(x, total):
            total.add_(x if x.requires_grad else torch.zeros_like(x))
            runs.append(True)

        with patch.object(bound, "compile_config", return_value=run):
            cache.put(config)
    assert runs == [True]
    assert (total.tolist(), total.grad_fn) == ([0.0] * 8, None)
    (tuned,) = cache._tuned_configs[bound.kernel.name]
    ones, zeros = map(aot_cache_module.compute_tensor_hash, (x, torch.zeros(8)))
    assert tuned.tensor_hashes == [[ones, zeros], [ones, ones], []]


@onlyBackends(["triton", "cute"])
def test_a_search_behind_failed_measurements_has_a_provider_of_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The first one was cleaned up: it restores the caller's arguments no more. And the
    second one gets these, not the tensors of the first one's candidates."""
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", "measure")
    hardware = HardwareInfo("cuda", "CPU bookkeeping proof", "0", "sm100")
    args = (torch.arange(8.0),)

    class OnOtherTensors(LocalBenchmarkProvider):
        def __init__(self, *, args: tuple[torch.Tensor], **kwargs: object) -> None:
            self.given, self.args = args, (args[0].data,)
            self.setup, self.cleanup = Mock(), Mock()

    with (
        cpu_render_target(),
        patch.object(aot_cache_module, "get_hardware_info", return_value=hardware),
    ):
        bound = cpu_bind(_explicit_aot_pointwise, args)
        config = bound.config_spec.default_config()
        search = FiniteSearch(
            bound,
            args,
            [config, Config(block_sizes=[16])],
            benchmark_provider_cls=OnOtherTensors,
        )
        cache = AOTAutotuneCache(search)
        cache._add_tuned_config(bound.kernel.name, config, cache.shape_key)
        with patch.object(search, "benchmark", side_effect=RuntimeError("failed")):
            assert cache.measure_all_configs() == []
        first = search.benchmark_provider
        first.cleanup.assert_called_once_with()
        search._prepare()
        second = search.benchmark_provider
        assert second is not first and second.given[0] is first.given[0] is args[0]


@onlyBackends(["triton", "cute"])
def test_overrides_a_backend_does_not_hold_leave_an_unsearched_config_alone() -> None:
    # A standalone export is identified by what its kernel's backend holds
    # unsearched configs to (``ConfigSpec.unsearched_overrides_identity``):
    # a kernel that identity names nothing for shares the export of a kernel
    # without overrides, so it has to compile what that one compiles.
    # ``ConfigSpec.unsearched_config`` does not ask the backend's hook then,
    # whatever the hook would return.
    with cpu_render_target():
        bound = cpu_bind(_explicit_aot_pointwise, (torch.arange(8.0),))
    spec = bound.config_spec
    config = spec.default_config()
    overrides = {"block_sizes": [64]}
    surface = type(spec.search_surface)

    def applied(
        self: object, spec: object, config: dict[str, object], overrides: dict[str, Any]
    ) -> dict[str, object]:
        return {**config, **overrides}

    def nothing(self: object, overrides: dict[str, object]) -> dict[str, object]:
        return {}

    def everything(self: object, overrides: dict[str, object]) -> dict[str, object]:
        return dict(overrides)

    with patch.object(surface, "overrides_without_search", applied):
        with patch.object(surface, "overrides_held_without_search", nothing):
            assert spec.unsearched_overrides_identity(overrides) is None
            assert spec.unsearched_config(config, overrides) is config
        with patch.object(surface, "overrides_held_without_search", everything):
            assert spec.unsearched_overrides_identity(overrides) == json.dumps(
                overrides
            )
            selected = spec.unsearched_config(config, overrides)
            assert selected is not config and selected.block_sizes == [64]
            # This hook answers for its own result with a copy, where its
            # contract says ``None``. Nothing changes, so the config itself
            # comes back, in each form an autotuner hands one over in.
            assert spec.unsearched_config(selected, overrides) is selected
            options = dict(selected)
            assert spec.unsearched_config(options, overrides) is options


@onlyBackends(["triton", "cute"])
def test_measure_mode_times_a_stored_config_as_the_kernel_compiles_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Measure mode times the configs of the tuning data, which no search
    # under the kernel's overrides need have written. A backend that holds
    # such configs to an override (stubbed as ``block_sizes``) compiles
    # another config for them, and that is the one timed: on the shape at
    # hand and on each shape of ``measure_fn``, whose own binding the hook
    # is asked for. Every timing is saved under the stored config, which a
    # heuristic selects by.
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", "measure")
    args = (torch.arange(8, dtype=torch.float32),)
    inputs = [(torch.empty(size),) for size in (16, 24)]
    stored = [Config(block_sizes=[16]), Config(block_sizes=[32])]
    timed: list[Config] = []
    compiled: list[Config] = []

    def benchmark(config: Config) -> SimpleNamespace:
        timed.append(config)
        return SimpleNamespace(perf=float(len(timed)))

    def compile_config(
        bound: object, config: Config, *, allow_print: bool = True
    ) -> Callable[..., None]:
        compiled.append(config)
        return lambda *args: None

    def measured() -> list[dict[str, list[int]]]:
        with cache._measurements_file.open() as rows:
            return [json.loads(row["config"]) for row in csv.DictReader(rows)]

    with (
        cpu_render_target(),
        patch.object(
            aot_cache_module,
            "get_hardware_info",
            return_value=HardwareInfo(
                device_kind="cuda",
                hardware_name="CPU bookkeeping proof",
                runtime_version="0",
                compute_capability="sm100",
            ),
        ),
    ):
        kernel = helion.aot_kernel(
            _explicit_aot_pointwise.fn,
            autotune_config_overrides={"block_sizes": [64]},
            measure_fn=lambda: iter(inputs),
        )
        bound = cpu_bind(kernel, args)
        surface = type(bound.config_spec.search_surface)
        search = LFBOTreeSearch(bound, args)
        search.benchmark_provider = Mock()
        cache = AOTAutotuneCache(search)
        for config in stored:
            cache._add_tuned_config(kernel.name, config, cache.shape_key)
        with (
            hold_block_sizes(surface),
            patch.object(search, "_prepare"),
            patch.object(search, "benchmark", benchmark),
        ):
            assert cache.measure_all_configs() == [(stored[0], 1.0), (stored[1], 2.0)]
        assert [config.block_sizes for config in timed] == [[64], [64]]
        assert measured() == [{"block_sizes": [16]}, {"block_sizes": [32]}]

        with (
            # The hook leaves the cache's own binding alone here: a workflow
            # that asked it for the shapes of ``measure_fn`` would time the
            # stored configs.
            hold_block_sizes(surface, ineligible={id(bound.config_spec)}),
            patch("helion.runtime.kernel.BoundKernel.compile_config", compile_config),
            patch("triton.testing.do_bench", return_value=1.25),
        ):
            cache._run_measure_fn_workflow()
        assert [config.block_sizes for config in compiled] == [[64]] * 4
        assert measured()[2:] == [{"block_sizes": [16]}, {"block_sizes": [32]}] * 2


@onlyBackends(["triton", "cute"])
def test_measure_mode_times_each_config_on_one_binding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A search goes on at another binding once a config sets its arguments apart from
    the first one.  A measurement does not: with half of the configs under one key, a
    heuristic would take the others for ones that this shape cannot run."""
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", "measure")
    args = (torch.arange(8, dtype=torch.float32),)
    hardware = HardwareInfo("cuda", "CPU bookkeeping proof", "0", "sm100")

    def benchmark(config: Config) -> SimpleNamespace:
        _require_arguments_stay(bound)
        return SimpleNamespace(perf=1.0)

    with (
        cpu_render_target(),
        patch.object(aot_cache_module, "get_hardware_info", return_value=hardware),
    ):
        bound = cpu_bind(_explicit_aot_pointwise, args)
        search = LFBOTreeSearch(bound, args)
        search.benchmark_provider = Mock()
        cache = AOTAutotuneCache(search)
        for size in (16, 32):
            config = Config(block_sizes=[size])
            cache._add_tuned_config(bound.kernel.name, config, cache.shape_key)
        with (
            _searching_for(
                Mock(
                    spec=_SearchedCases,
                    stay=lambda: False,
                    tunes=lambda kernel: kernel is bound,
                    cache=None,
                )
            ),
            patch.object(search, "_prepare"),
            patch.object(search, "benchmark", benchmark),
        ):
            assert len(cache.measure_all_configs()) == 2


@onlyBackends(["triton"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_search_without_a_config_to_measure_can_leave_its_binding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The measurement finds no config.  The search that follows is one like any other: it
    leaves with the first code that does not serve its arguments, and launches none."""
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", "measure")
    for name in ("SKIP_CACHE", "FORCE_AUTOTUNE", "ASSERT_CACHE_HIT"):
        monkeypatch.delenv(f"HELION_{name}", raising=False)
    args = (torch.arange(8, dtype=torch.float32),)
    hardware = HardwareInfo("cuda", "CPU bookkeeping proof", "0", "sm100")
    launched: list[object] = []

    def baseline(provider: LocalBenchmarkProvider) -> tuple[object, set[int], None]:
        config = Config(block_sizes=[16])
        launched.append(provider._compile_baseline_config(config))
        return None, set(), None

    with (
        cpu_render_target(),
        patch.object(aot_cache_module, "get_hardware_info", return_value=hardware),
        patch.object(LocalBenchmarkProvider, "_compute_baseline", baseline),
    ):
        bound = cpu_bind(_explicit_aot_pointwise, args)
        monkeypatch.setattr(bound.settings, "autotune_best_of_k", 1)
        cache = AOTAutotuneCache(LFBOTreeSearch(bound, args))
        searched = Mock(
            spec=_SearchedCases,
            stay=lambda: False,
            cache=cache,
            asked_by=lambda _: contextlib.nullcontext(),
        )
        with _searching_for(searched), pytest.raises(_ArgumentsLeftBinding):
            cache.autotune()
    assert not launched


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_a_plain_dynamic_export_rejects_a_binding_the_hook_answers_otherwise_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The export of a kernel without static shapes holds the code of one
    # binding, the one that exported last, and serves every call. A
    # backend's hook answers for a binding (stubbed: it holds unsearched
    # configs to ``block_sizes`` except on chosen bindings), so two bindings
    # of one kernel under the same overrides can compile a stored config
    # differently, and the file has no variant per binding. The export of
    # such a binding would replace the other binding's config for its calls
    # without a word. It is rejected, before any code is generated for it.
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", "compile")
    heuristic = tmp_path / "heuristic.py"
    heuristic.write_text("CONFIGS = [{'block_sizes': [16]}]\n")
    generated: list[int] = []
    exported: list[list[str]] = []

    def export(**written: Any) -> Path:
        exported.append(written["triton_codes"])
        return tmp_path / "exported.py"

    def to_triton_code(config: Config) -> str:
        generated.append(config.block_sizes[0])
        return _stub_code(config.block_sizes[0])

    def cache_of(dtype: torch.dtype) -> AOTAutotuneCache:
        args = (torch.zeros(8, dtype=dtype),)
        bound = cpu_bind(kernel, args)
        monkeypatch.setattr(bound, "to_triton_code", to_triton_code)
        cache = AOTAutotuneCache(BaseSearch(bound, args))
        monkeypatch.setattr(cache, "_find_heuristic_file", lambda: heuristic)
        return cache

    def rejected(cache: AOTAutotuneCache) -> None:
        with pytest.raises(exc.InvalidAPIUsage, match="one binding"):
            cache._maybe_run_compile()

    def left_alone(*caches: AOTAutotuneCache) -> set[int]:
        return {id(cache.kernel.config_spec) for cache in caches}

    AOTAutotuneCache.clear_caches()
    try:
        with (
            cpu_render_target(),
            patch.object(
                aot_cache_module,
                "get_hardware_info",
                return_value=HardwareInfo(
                    device_kind="cuda",
                    hardware_name="CPU bookkeeping proof",
                    runtime_version="0",
                    compute_capability="sm100",
                ),
            ),
            patch("helion.autotuner.aot_compile.generate_standalone_file", export),
        ):
            kernel = helion.aot_kernel(
                _explicit_aot_pointwise.fn,
                static_shapes=False,
                autotune_config_overrides={"block_sizes": [64]},
            )
            first, alike, other = map(
                cache_of, (torch.float32, torch.float64, torch.int32)
            )
            surface = type(first.kernel.config_spec.search_surface)
            with hold_block_sizes(surface, left_alone(first, alike)):
                first._maybe_run_compile()
                assert exported == [[_stub_code(16)]]
                # A binding the hook answers alike for exports its own
                # code, as every other binding does.
                alike._maybe_run_compile()
                rejected(other)
                # The file stays the export of a binding answered alike.
                first._maybe_run_compile()
                assert generated == [16] * 3
                assert exported == [[_stub_code(16)]] * 3
            # The other way around: the held binding begins the export.
            AOTAutotuneCache.clear_caches()
            with hold_block_sizes(surface, left_alone(first)):
                other._maybe_run_compile()
                assert exported[3:] == [[_stub_code(64)]]
                alike._maybe_run_compile()
                rejected(first)
                assert generated[3:] == [64] * 2
                assert exported[3:] == [[_stub_code(64)]] * 2
            # A binding that exports while another generates its code is
            # answered by what is published. The binding answered otherwise
            # that arrives after one answered alike has published is
            # rejected before its code is generated ...
            AOTAutotuneCache.clear_caches()
            arrived: list[str] = []

            def meanwhile(config: Config) -> str:
                alike._maybe_run_compile()
                rejected(other)
                arrived.append("exported, rejected")
                return to_triton_code(config)

            monkeypatch.setattr(first.kernel, "to_triton_code", meanwhile)
            with hold_block_sizes(surface, left_alone(first, alike)):
                first._maybe_run_compile()
            assert arrived == ["exported, rejected"]
            assert generated[5:] == [16] * 2
            assert exported[5:] == [[_stub_code(16)]] * 2
            # ... and where it published first, the binding still generating
            # is rejected when its own turn to publish comes: the file
            # stays the other binding's.
            AOTAutotuneCache.clear_caches()

            def overtaken(config: Config) -> str:
                other._maybe_run_compile()
                return to_triton_code(config)

            monkeypatch.setattr(first.kernel, "to_triton_code", overtaken)
            with hold_block_sizes(surface, left_alone(first, alike)):
                rejected(first)
            assert generated[7:] == [64, 16]
            assert exported[7:] == [[_stub_code(64)]]
    finally:
        AOTAutotuneCache.clear_caches()


_AOT_ANCHOR = (2, 3)


def _aot_anchor():
    return _AOT_ANCHOR


@helion.aot_kernel()
def _fresh_aot_binding(x, value: hl.constexpr):
    out = torch.empty_like(x)
    for tile in hl.tile(x.numel()):
        offset = 2 if value is _aot_anchor() else 5
        out[tile] = x[tile] + offset
    return out


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("mode", ["evaluate", "compile"])
@pytest.mark.parametrize("construction", ["default", "indexed", "direct"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_fresh_aot_binding_preserves_explicit_selection_mode(
    monkeypatch, tmp_path, mode, construction
):
    monkeypatch.setenv("HELION_AOT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HELION_AOT_MODE", mode)
    args = (torch.arange(8, dtype=torch.float32), _AOT_ANCHOR)
    with (
        cpu_render_target(),
        patch.object(
            aot_cache_module,
            "get_hardware_info",
            return_value=HardwareInfo(
                device_kind="cuda",
                hardware_name="CPU bookkeeping proof",
                runtime_version="0",
                compute_capability="sm100",
            ),
        ),
    ):
        bound = _fresh_aot_binding.bind(args)
        assert bound.env.requires_fresh_binding
        if construction == "direct":
            cache = AOTAutotuneCache(LFBOTreeSearch(bound, args))
        else:
            factory = (
                AOTAutotuneCache[LFBOTreeSearch]
                if construction == "indexed"
                else default_autotuner_fn
            )
            cache = factory(bound, args)
        assert isinstance(cache, AOTAutotuneCache)
        assert cache.mode == mode
        selected = bound.config_spec.default_config()
        model = tmp_path / "model.py"
        model.write_text(
            f"def autotune_{bound.kernel.name}(*args): return {dict(selected)!r}\n"
        )
        with (
            patch.object(cache, "_find_heuristic_file", return_value=model),
            patch.object(cache, "_maybe_run_compile") as compile_entry,
            patch.object(
                AutotuneCacheBase,
                "_run_autotune_trials",
                side_effect=AssertionError("AOT started tuning"),
            ),
        ):
            assert cache.autotune() == selected
        assert compile_entry.call_count == int(mode == "compile")


@pytest.mark.parametrize("static", [False, True])
def test_a_standalone_module_is_generated_without_per_call_facts(
    tmp_path: Path, static: bool
) -> None:
    # The standalone module selects a config, or under static shapes a
    # variant, by the arguments' metadata and holds no cache key: its code is
    # generated inside the binding's ``without_per_call_facts()``, as the
    # code of a dependency-free export is.
    inside: list[int] = []
    depth = [0]

    @contextlib.contextmanager
    def without_per_call_facts(*, static_aot: bool = False) -> Iterator[None]:
        assert static_aot is static
        depth[0] += 1
        try:
            yield
        finally:
            depth[0] -= 1

    def to_triton_code(config: Config) -> str:
        inside.append(depth[0])
        return _stub_code("x")

    cache = _stub_export_cache(tmp_path, static=static)
    cache.kernel.env.without_per_call_facts = without_per_call_facts
    cache.kernel.to_triton_code = to_triton_code
    AOTAutotuneCache.clear_caches()
    try:
        cache._maybe_run_compile()
        assert inside == [1]
        assert depth[0] == 0
    finally:
        AOTAutotuneCache.clear_caches()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
