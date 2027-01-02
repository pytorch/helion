"""
AOT (Ahead-of-Time) Autotuning Cache Implementation
====================================================

This module provides a cache implementation for AOT autotuning workflows that:
1. Collects tuned configs for each shape during benchmark runs
2. Measures all configs across all shapes
3. Generates heuristics using decision trees to select optimal configs
4. Supports multiple hardware architectures

The workflow is:
1. collect_tuned_configs: Tune each shape, record (kernel, shape, config) triples
2. measure_configs: Measure each shape with all observed configs
3. Generate heuristics to select configs based on performance goals
4. evaluate: Validate performance goals are achieved
"""

from __future__ import annotations

import contextlib
import copy
import csv
from dataclasses import dataclass
from dataclasses import replace
from functools import cached_property
import hashlib
import importlib
import inspect
import json
import logging
import operator
import os
from pathlib import Path
import sys
import threading
import traceback
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import cast
import weakref

import torch

from .. import exc
from .._hardware import get_hardware_info
from .._process_state import outside_of_searches
from .._process_state import own_settings
from .._utils import indexing_uses_tensor_descriptor
from ..runtime.config import Config
from ..runtime.config import _config_key
from ..runtime.config import _copy_config_structure
from ..runtime.config import _from_float_bits
from ..runtime.config import _with_float_bits
from ..runtime.config_cache import ConfigCache
from ..runtime.config_cache import ConfigSet
from ..runtime.cute.structural_config import config_artifact_json
from ..runtime.cute.structural_config import decode_structural_policy
from ..runtime.kernel import _BoolValueKey
from ..runtime.kernel import _DefaultNode
from ..runtime.kernel import _EqualityKey
from ..runtime.kernel import _FloatValueKey
from ..runtime.kernel import _FragmentSetValueKey
from ..runtime.kernel import _FragmentValueKey
from ..runtime.kernel import _resolve_index_widths
from ..runtime.kernel import _TensorKeyReads
from ..runtime.kernel import _without_default_dtype
from ..runtime.structural_policy import StructuralConfig
from ..runtime.structural_policy import StructuralPolicyError
from ..runtime.structural_policy import bound_structural_policy
from ..runtime.structural_policy import require_same_structural_policy
from .aot_kernel import HeuristicKeyFunction
from .aot_kernel import _aot_device
from .aot_kernel import _flatten_key_value
from .aot_kernel import extract_key_features
from .aot_kernel import extract_shape_features
from .aot_structural_policy import load_policy_module
from .aot_structural_policy import measurement_config_hash
from .aot_structural_policy import measurement_metadata
from .aot_structural_policy import model_configs
from .aot_structural_policy import policy_path
from .base_cache import AutotuneCacheBase
from .base_cache import BoundKernelInMemoryCacheKey
from .base_cache import LooseAutotuneCacheKey
from .base_cache import _requires_uncached_tuning
from .base_cache import is_search_off
from .base_search import _code_digest
from .benchmark_provider import _MultiShapeAutotuneArgs
from .benchmark_provider import _outside_of_the_search
from .benchmark_provider import _searching_candidates
from .benchmark_provider import _searching_for
from .benchmarking import l2_flush_sweep
from .callbacks import search_callbacks
from .kernel_args import ArgsSnapshot

if TYPE_CHECKING:
    from collections.abc import Hashable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    from typing import Callable

    from .._hardware import HardwareInfo
    from ..runtime.kernel import BoundKernel
    from ..runtime.kernel import Kernel
    from ..runtime.structural_policy import StructuralPolicy
    from .aot_structural_export import GuardedCallKey
    from .base_search import BaseSearch
    from .callbacks import SearchCallbacks
    from .config_fragment import ConfigSpecFragment
    from .local_cache import _SearchPolicy

log: logging.Logger = logging.getLogger(__name__)

# Environment variable to control AOT mode
AOT_MODE_ENV = "HELION_AOT_MODE"
AOT_DATA_DIR_ENV = "HELION_AOT_DATA_DIR"
# Environment variable to override heuristic search path (for comparing heuristics)
HEURISTIC_DIR_ENV = "HELION_HEURISTIC_DIR"
# Environment variable to enable verbose output in quiet AOT modes.
AOT_VERBOSE_ENV = "HELION_AOT_VERBOSE"

AOTMode = Literal["collect", "measure", "evaluate", "compile", "disabled"]


def _config_uses_tensor_descriptor(config: Config) -> bool:
    # A prefetch's box form reads a tensor map, which needs an aligned base too.
    return any(
        map(
            indexing_uses_tensor_descriptor,
            (config.indexing, config.atomic_indexing, config.prefetch_indexing),
        )
    )


def get_aot_mode() -> AOTMode:
    """Get the current AOT mode from environment."""
    mode = os.environ.get(AOT_MODE_ENV, "evaluate").lower()
    if mode in ("collect", "measure", "evaluate", "compile", "disabled"):
        return mode  # type: ignore[return-value]
    raise ValueError(
        f"Invalid {AOT_MODE_ENV} value: {mode}. "
        "Must be one of: collect, measure, evaluate, compile, disabled"
    )


def is_aot_verbose() -> bool:
    """Check if verbose output is enabled for AOT mode.

    In evaluate and compile mode, output is quiet by default.
    Set HELION_AOT_VERBOSE=1 to enable verbose output.
    """
    return os.environ.get(AOT_VERBOSE_ENV, "").lower() in ("1", "true", "yes")


def get_aot_data_dir() -> Path:
    """Get the AOT data directory from environment or default."""
    if (path := os.environ.get(AOT_DATA_DIR_ENV)) is not None:
        return Path(path)
    return Path.cwd() / ".helion_aot"


# Cache for heuristic file lookups
_heuristic_file_cache: dict[tuple[str, ...], Path | None] = {}


def _hardware_for(device: torch.device | None) -> HardwareInfo:
    return get_hardware_info() if device is None else get_hardware_info(device)


def _check_training_target(device: torch.device | None) -> None:
    # Collection, measurement, model generation and the runner use one
    # hardware ID. Never write a partial run for another type of GPU.
    if device is not None and _hardware_for(device) != get_hardware_info():
        raise exc.InvalidAPIUsage(
            "AOT collection and measurement require the same hardware as "
            "the first visible GPU. Run the AOT runner separately for each "
            "hardware type with the intended device visible first."
        )


def find_heuristic_file(
    kernel_source_file: str | Path,
    kernel_name: str | None = None,
    data_dir: Path | None = None,
    *,
    policy: StructuralPolicy | None = None,
    device: torch.device | None = None,
) -> Path | None:
    """
    Find the heuristic file for a kernel.

    This is the single source of truth for heuristic file discovery, used by both
    AOTKeyFunction and AOTAutotuneCache.

    Search order:
    1. HELION_HEURISTIC_DIR env var (if set) - for comparing different heuristics
    2. Next to kernel source file: _<filename>_<device>_<compute>.py
    3. Fallback to older compute capabilities within the same device family
    4. AOT data directory: heuristic_<kernel_name>.py (fallback)

    The answer is kept until ``clear_heuristic_cache()``. Without a
    structural policy it is kept by the kernel, which is its source file
    and its name, the target hardware and the data directory. Kernels
    sharing one source file can have distinct models on each target.
    Both callers name the data directory, the key function of an
    ``aot_kernel`` as its cache does, so a kernel's key and its config are
    one file's. They stay so once the data directory changes: the caches of
    an ``aot_kernel`` whose key function was read from a file select from
    that file and do not look up (``AOTAutotuneCache._find_heuristic_file``).
    A lookup without a data directory searches none and is kept apart from
    those that name one.

    The data directory is resolved, for the search and for the key, and the
    answer is the name of the file found in its resolved directory: a
    relative ``HELION_AOT_DATA_DIR`` is another directory once the working
    directory changes. Callers cache the loaded module by its file. A
    heuristic that is a link is read through the link, as a file rewritten
    in place is read anew. Under a structural policy, whose model is read
    at each selection, the key holds the other two directories a candidate
    is searched in resolved as well, the source file's and
    ``HELION_HEURISTIC_DIR``: one that is relative, or a link, is looked up
    again once it names another directory. Without a policy the key holds
    the source file as the kernel's code names it and omits that
    variable. Like the files on disk, these are as the
    first lookup of a key found them: the answer stays the file in the
    directory they named then.

    Args:
        kernel_source_file: Path to the kernel's source file
        kernel_name: Optional kernel name for fallback lookup
        data_dir: Optional AOT data directory for fallback lookup
        device: Accelerator of the call, if known

    Returns:
        Path to heuristic file, in its resolved directory, if found, None
        otherwise
    """
    if data_dir is not None:
        data_dir = data_dir.resolve()
    heuristic_dir = os.environ.get(HEURISTIC_DIR_ENV)
    hw = _hardware_for(device)
    cache_key: tuple[str, ...] = (
        str(kernel_source_file),
        kernel_name or "",
        str(data_dir),
    )
    if policy is not None:
        # With the three directories of the candidates, each resolved as
        # the answer's is.
        cache_key = (
            str(kernel_source_file),
            kernel_name or "",
            str(Path(kernel_source_file).parent.resolve()),
            str(data_dir),
            "" if heuristic_dir is None else str(Path(heuristic_dir).resolve()),
            policy.identity(),
        )
    cache_key = (*cache_key, hw.hardware_id, hw.compute_capability)
    if cache_key in _heuristic_file_cache:
        return _heuristic_file_cache[cache_key]

    source_path = Path(kernel_source_file)
    base_name = source_path.stem
    compatible_computes = hw.get_compatible_compute_ids()

    candidates: list[Path] = []

    # 1. Check HELION_HEURISTIC_DIR override
    if heuristic_dir is not None:
        heuristic_dir_path = Path(heuristic_dir)
        for compat_compute in compatible_computes:
            candidates.append(
                heuristic_dir_path
                / f"_helion_aot_{base_name}_{hw.device_kind}_{compat_compute}.py"
            )
        if kernel_name:
            candidates.append(heuristic_dir_path / f"heuristic_{kernel_name}.py")

    # 2. Check next to kernel source file with compute capability fallback
    for compat_compute in compatible_computes:
        heuristic_name = f"_helion_aot_{base_name}_{hw.device_kind}_{compat_compute}.py"
        candidates.append(source_path.parent / heuristic_name)

    # 3. Check AOT data directory (fallback)
    if data_dir is not None and kernel_name is not None:
        candidates.append(data_dir / f"heuristic_{kernel_name}.py")

    # Find first existing file
    result: Path | None = None
    for candidate in candidates:
        candidate = policy_path(candidate, policy)
        if candidate.exists():
            log.debug(f"Found heuristic file: {candidate}")
            result = candidate.parent.resolve() / candidate.name
            break

    _heuristic_file_cache[cache_key] = result
    return result


def clear_heuristic_cache() -> None:
    """Clear the heuristic file cache (useful for testing)."""
    _heuristic_file_cache.clear()


@dataclass(frozen=True)
class _CapturedHeuristic:
    """The model an Inductor lowering will select from. A missing file
    is a selection too, even if one appears by the time the graph runs."""

    mode: AOTMode
    data_dir: Path
    model: tuple[Path, bytes] | None

    @classmethod
    def capture(
        cls, kernel: Kernel, args: Sequence[object]
    ) -> _CapturedHeuristic | None:
        mode = get_aot_mode()
        if mode in ("collect", "measure"):
            return None
        directory = get_aot_data_dir().resolve()
        device = _aot_device(args)
        key = kernel._key_fn
        policy = kernel.cute_structural_policy
        if policy is None and isinstance(key, HeuristicKeyFunction):
            # The isolated capture bind has already evaluated the key.
            # An earlier eager call can have pinned another directory.
            if (model := key._snapshot_for(device)) is not None:
                if mode == "compile":
                    # Standalone export reads the file anew even if the
                    # first call was in evaluate mode (_compile_snapshot).
                    model = model[0], model[0].read_bytes()
                return cls(mode, directory, model)
        path = find_heuristic_file(
            kernel.__code__.co_filename,
            kernel.name,
            directory,
            policy=policy,
            device=device,
        )
        return cls(mode, directory, None if path is None else (path, path.read_bytes()))


def load_kernel_source_files(
    data_dir: Path,
    hardware_id: str,
    *,
    policy: StructuralPolicy | None = None,
) -> dict[str, str]:
    """
    Load kernel source file mappings from tuned configs JSON.

    This is a standalone function for use by aot_runner.py during heuristic generation.

    Args:
        data_dir: Directory containing the tuned configs file
        hardware_id: Hardware ID used in the filename

    Returns:
        Dict mapping kernel_name -> source_file_path
    """
    configs_file = data_dir / f"tuned_configs_{hardware_id}.json"
    if not configs_file.exists():
        return {}

    try:
        data = json.loads(configs_file.read_text())
        result: dict[str, str] = {}
        for kernel_name, configs in data.items():
            for cfg in configs:
                if policy is not None and (
                    "cute_structural_policy" not in cfg
                    or decode_structural_policy(cfg["cute_structural_policy"]) != policy
                ):
                    continue
                if cfg.get("kernel_source_file"):
                    result[kernel_name] = cfg["kernel_source_file"]
                    break
        return result
    except StructuralPolicyError:
        raise
    except Exception as e:
        log.warning(f"Failed to load kernel source files: {e}")
        return {}


@dataclass
class ShapeKey:
    """Represents a unique shape/dtype combination for a kernel."""

    kernel_name: str
    specialization_key: tuple[Any, ...]
    hardware_id: str
    search_policy_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict."""
        result = {
            "kernel_name": self.kernel_name,
            "specialization_key": _serialize_tuple(self.specialization_key),
            "hardware_id": self.hardware_id,
        }
        if self.search_policy_hash:
            result["search_policy_hash"] = self.search_policy_hash
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ShapeKey:
        """Create from a dict."""
        return cls(
            kernel_name=data["kernel_name"],
            specialization_key=_deserialize_tuple(data["specialization_key"]),
            hardware_id=data["hardware_id"],
            search_policy_hash=data.get("search_policy_hash", ""),
        )

    def stable_hash(self) -> str:
        """Get a stable hash for this shape key."""
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True).encode()
        ).hexdigest()[:16]


def compute_tensor_hash(tensor: torch.Tensor) -> str:
    """Compute SHA256 hash (first 8 chars) of tensor bytes."""
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if tensor.device.type != "cpu":
        tensor = tensor.cpu()
    if tensor.requires_grad:
        tensor = tensor.detach()
    # Convert dtypes not supported by numpy (e.g., bfloat16)
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.to(torch.float32)
    # fp8 (and other sub-byte-named) dtypes have no numpy equivalent; hash the
    # raw bytes by viewing as uint8 (fp8_e4m3fn / fp8_e5m2 are 1 byte each).
    elif tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        tensor = tensor.view(torch.uint8)
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()[:8]


@dataclass
class TunedConfig:
    """A tuned configuration with its benchmark results."""

    config: Config
    shape_key: ShapeKey
    timing_ms: float | None = None
    kernel_source_file: str | None = None
    shape_features: dict[str, Any] | None = None
    # SHA256 hashes (first 8 chars) for correctness verification:
    # [0] = input tensor hashes before kernel runs
    # [1] = input tensor hashes after kernel runs (to detect in-place modifications)
    # [2] = output tensor hashes
    tensor_hashes: list[list[str]] | None = None
    cute_structural_policy: StructuralPolicy | None = None
    # Optional measurement metadata. Neither field changes the identity
    # of a collected winner or a deployed model.
    measurement_policy: str | None = None
    filter_inputs: tuple[Config, ...] = ()


def _configs_text(configs: Sequence[Mapping[str, object]]) -> str:
    """``configs`` as one string, equal for equal options."""
    return json.dumps(
        [dict(config) for config in configs], sort_keys=True, default=repr
    )


@dataclass(eq=False)
class _MeasurementSweep:
    """Share the first partition across eager bindings and private lowerings.

    Graph selections can retain this without retaining the live callbacks.
    """

    data_dir: Path
    _initial: tuple[Path, str] | None = None

    def freeze(self, path: Path, partition: str) -> str:
        if self._initial is None or self._initial[0] != path:
            self._initial = path, partition
        return self._initial[1]


@dataclass(frozen=True)
class _MeasurementCallbacks:
    callbacks: SearchCallbacks
    sweep: _MeasurementSweep

    @classmethod
    def sweep_for(
        cls, kernel: Kernel, callbacks: SearchCallbacks
    ) -> _MeasurementSweep | None:
        if callbacks[0] is None and callbacks[1] is None:
            kernel._aot_measurement_callbacks = None
            return None
        # A pending graph may still need the first partition in the old
        # directory. Start a new sweep before a different file can reset it.
        data_dir = get_aot_data_dir().resolve()
        held = kernel._aot_measurement_callbacks
        if (
            held is None
            or held.callbacks[0] is not callbacks[0]
            or held.callbacks[1] is not callbacks[1]
            or held.sweep.data_dir != data_dir
        ):
            held = cls(callbacks, _MeasurementSweep(data_dir))
            kernel._aot_measurement_callbacks = held
        return held.sweep


@dataclass(frozen=True)
class _StaticVariant:
    config_fingerprint: str
    code: str
    tensor_descriptor_guards: bool


class AOTAutotuneCache(AutotuneCacheBase):
    """
    Cache implementation for AOT autotuning workflows.

    Behavior depends on the HELION_AOT_MODE environment variable:
    - collect: Tune each shape individually, record results
    - measure: Measure each shape with all observed configs
    - evaluate (default): Use a stored heuristic or the binding's default config
    - compile: Export a standalone program for the stored heuristic
    - disabled: Do not write AOT data; ordinary lookup uses the heuristic or default

    When collect_fn/measure_fn are set on the kernel:
    - collect_fn: In collect mode, only these inputs are autotuned
    - measure_fn: In measure mode, only these inputs are measured
    - One-shot: If both set in collect mode, runs both phases in one invocation
    """

    # Preserve explicit evaluate/compile dispatch for fresh bindings. This does
    # not make their collect-mode search results reusable: that read is guarded
    # separately by _search_policy_allows_cache_io.
    _supports_fresh_bindings = True
    # A hit is tuning data, a heuristic's choice or a default, which a search
    # does not replace (the collect mode adds its result beside the entry),
    # and the evaluate and compile modes select without tuning wherever the
    # cache is read: a kernel reports a selection that its code generation
    # refuses.
    _hits_are_search_results = False
    _captured_heuristic: _CapturedHeuristic | None = None

    # Tracks which AOT modes have been announced to avoid repeated stderr messages.
    # Class-level so announcements happen only once per mode across all instances.
    _mode_announced: ClassVar[set[str]] = set()

    # Class-level caches for heuristic lookup (shared across instances)
    # Maps heuristic file path -> loaded module
    _heuristic_modules: ClassVar[dict[Path | tuple[Path, str], Any]] = {}
    # Held while the module of a heuristic is executed
    _heuristic_import_lock: ClassVar[Any] = threading.RLock()
    # Tracks which kernels have shown the "no heuristic" warning (to avoid spam)
    _no_heuristic_warned: ClassVar[set[tuple[str, str]]] = set()
    # Tracks which kernels have already been compiled in compile mode
    _compiled_kernels: ClassVar[set[str | tuple[str, ...]]] = set()
    # Static-shape compile mode accumulates one source variant per normalized
    # call signature and rewrites the dispatcher whenever a shape is observed.
    _compiled_kernel_variants: ClassVar[
        dict[
            tuple[str | bool, ...],
            dict[tuple[object, ...], _StaticVariant],
        ]
    ] = {}
    _compiled_kernel_variants_lock: ClassVar[Any] = threading.RLock()
    # Keep the last ordinary dynamic table, even while a static file is
    # published at its path. Do not keep the actual bound kernel alive.
    _ordinary_dynamic_children: ClassVar[
        dict[
            Path,
            tuple[
                weakref.ReferenceType[BoundKernel], tuple[object, ...], dict[int, str]
            ],
        ]
    ] = {}
    _policy_dynamic_variants: ClassVar[
        dict[tuple[str | bool, ...], dict[tuple[object, ...], tuple[str, ...]]]
    ] = {}
    # Under held overrides (``BoundKernel._unsearched_overrides_identity``):
    # what the ordinary dynamic table last published at a path was generated
    # from besides its binding, the stored configs, and those configs as the
    # backend's hook left them for that binding
    # (``_check_ordinary_dynamic_answer``).
    _ordinary_dynamic_answers: ClassVar[
        dict[Path, tuple[tuple[object, ...], str, str]]
    ] = {}
    _standalone_export_owners: ClassVar[dict[Path, tuple[str | bool, ...]]] = {}
    _dynamic_export_contracts: ClassVar[
        dict[Path, tuple[int | None, tuple[str, str] | None]]
    ] = {}

    @classmethod
    def clear_caches(cls) -> None:
        """Clear the loaded heuristics and standalone export state."""
        with cls._heuristic_import_lock:
            cls._heuristic_modules.clear()
        cls._no_heuristic_warned.clear()
        cls._compiled_kernels.clear()
        with cls._compiled_kernel_variants_lock:
            cls._compiled_kernel_variants.clear()
            cls._ordinary_dynamic_children.clear()
            cls._ordinary_dynamic_answers.clear()
            cls._policy_dynamic_variants.clear()
            cls._standalone_export_owners.clear()
            cls._dynamic_export_contracts.clear()
        clear_heuristic_cache()  # Clear module-level cache
        cls._mode_announced.clear()
        log.debug("Cleared AOTAutotuneCache caches")

    def __init__(
        self,
        autotuner: BaseSearch,
        *,
        autotuner_factory: Callable[[], BaseSearch] | None = None,
    ) -> None:
        super().__init__(autotuner, autotuner_factory=autotuner_factory)
        if not isinstance(self.args, _MultiShapeAutotuneArgs):
            self.args = self.kernel.kernel.normalize_args(*self.args)
        captured = self.kernel._captured_heuristic
        self.mode = get_aot_mode() if captured is None else captured.mode
        anchor = (
            self.args.cases[0][1]
            if isinstance(self.args, _MultiShapeAutotuneArgs)
            else self.args
        )
        self._hold_to_exported_code(self.kernel, anchor)
        # Pin indexless arguments to the device current at construction,
        # keeping file selection consistent with the tuning data's name.
        self._model_device = _aot_device(anchor)
        if self.mode in ("collect", "measure"):
            _check_training_target(self._model_device)
            if isinstance(self.args, _MultiShapeAutotuneArgs):
                for _, case in self.args.cases[1:]:
                    _check_training_target(_aot_device(case))
        self.hardware_id = _hardware_for(self._model_device).hardware_id
        self.data_dir = get_aot_data_dir() if captured is None else captured.data_dir
        self._captured_heuristic = captured
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._tuned_configs: dict[str, list[TunedConfig]] = self._load_tuned_configs()
        filter_inputs: ConfigCache[ConfigSet] | None = None
        if self.mode in ("collect", "measure"):
            # Freeze the policy and specialization before a search changes
            # callback state. Evaluation never uses the search callbacks.
            self.shape_key = self._create_shape_key()
            if self.mode == "collect" and self._policy.replay_filter:
                filter_inputs = ConfigCache()
        self._filter_inputs = filter_inputs
        unversioned = bound_structural_policy(self.kernel) is None
        if unversioned or filter_inputs is not None:
            # The cache may be supplied independently of Settings. All
            # best-of-K trials share the same collection bookkeeping.
            def prepare_search(search: BaseSearch) -> BaseSearch:
                search._requires_unversioned_aot_export = unversioned
                search._aot_filter_inputs = filter_inputs
                return search

            prepare_search(autotuner)
            if autotuner_factory is not None:
                self._autotuner_factory = lambda: prepare_search(autotuner_factory())
        self._verbose = is_aot_verbose()

        # Look up optional collect_fn/measure_fn from the Kernel object
        # These are set by @aot_kernel() decorator
        self._collect_fn = getattr(self.kernel.kernel, "_aot_collect_fn", None)
        self._measure_fn = getattr(self.kernel.kernel, "_aot_measure_fn", None)

        # Announce mode once per mode type (quiet in evaluate/compile unless verbose)
        should_announce = (
            self.mode != "disabled"
            and self.mode not in AOTAutotuneCache._mode_announced
            and (self.mode not in ("evaluate", "compile") or self._verbose)
        )
        if should_announce:
            print(
                f"[AOT] Mode: {self.mode}, Data dir: {self.data_dir}, "
                f"Hardware: {self.hardware_id}",
                file=sys.stderr,
            )
            num_configs = sum(len(v) for v in self._tuned_configs.values())
            if num_configs > 0:
                print(f"[AOT] Loaded {num_configs} existing configs", file=sys.stderr)
            AOTAutotuneCache._mode_announced.add(self.mode)

    def _should_report_cache_hit(self) -> bool:
        return self.mode not in ("evaluate", "compile") or self._verbose

    @cached_property
    def shape_key(self) -> ShapeKey:
        return self._create_shape_key()

    @cached_property
    def _policy(self) -> _SearchPolicy:
        from .local_cache import _search_policy

        return _search_policy(
            self.autotuner,
            cute_flash_search_enabled=self.kernel.config_spec.cute_flash_search_enabled,
            explicit_aot=True,
            freeze_measurement_callbacks=self._freeze_measurement_callbacks,
        )

    def _freeze_measurement_callbacks(self, partition: str) -> str:
        """Group proposals by the callbacks as the sweep first saw them.

        Each shape constructs its own cache. A filter counting calls or a
        timer recording readings changes the next shape's winner key, but
        the measure process starts with the original callbacks. It applies
        the live filter to every proposal before timing it.
        """
        if self.mode not in ("collect", "measure"):
            return partition
        sweep = _MeasurementCallbacks.sweep_for(
            self.kernel.kernel, search_callbacks(self.autotuner.settings)
        )
        if sweep is None:
            return partition
        return sweep.freeze(self._configs_file.resolve(), partition)

    @cached_property
    def _measurement_key(self) -> ShapeKey:
        return replace(self.shape_key, search_policy_hash=self._policy.measurement)

    def _measurement_policy_for(self, key: ShapeKey) -> str | None:
        if (
            key.search_policy_hash == self._policy.winner
            and self._policy.measurement != self._policy.winner
        ):
            return self._policy.measurement
        return None

    def _search_policy_allows_cache_io(self) -> bool:
        # Evaluate/compile/disabled select an AOT heuristic or default config;
        # they are not search-result cache reads and must never start tuning.
        if self.mode in ("disabled", "evaluate", "compile"):
            return True
        if self.mode == "collect":
            # Explicit collection owns its artifacts even for custom providers.
            # A fresh binding still has no reusable automatic selection key.
            return not _requires_uncached_tuning(self.kernel, self.args)
        return super()._search_policy_allows_cache_io()

    def _search_policy_allows_cache_write(self) -> bool:
        # Collect must record a newly tuned config even when its custom search
        # policy is intentionally ineligible for later cache reuse.
        if self.mode == "collect":
            return True
        return super()._search_policy_allows_cache_write()

    @property
    def _configs_file(self) -> Path:
        """Path to the tuned configs JSON file."""
        return self.data_dir / f"tuned_configs_{self.hardware_id}.json"

    @property
    def _measurements_file(self) -> Path:
        """Path to the measurements CSV file."""
        return policy_path(
            self.data_dir / f"measurements_{self.hardware_id}.csv",
            bound_structural_policy(self.kernel),
        )

    def _load_tuned_configs(self) -> dict[str, list[TunedConfig]]:
        """Load tuned configs from disk."""
        if not self._configs_file.exists():
            return {}
        try:
            data = json.loads(self._configs_file.read_text())
            result: dict[str, list[TunedConfig]] = {}
            for kernel_name, configs in data.items():
                result[kernel_name] = []
                for cfg in configs:
                    policy = (
                        decode_structural_policy(cfg["cute_structural_policy"])
                        if "cute_structural_policy" in cfg
                        else None
                    )
                    result[kernel_name].append(
                        TunedConfig(
                            config=(
                                Config.from_dict(cfg["config"])
                                if policy is not None
                                else Config(**cfg["config"])
                            ),
                            shape_key=ShapeKey.from_dict(cfg["shape_key"]),
                            timing_ms=cfg.get("timing_ms"),
                            kernel_source_file=cfg.get("kernel_source_file"),
                            shape_features=cfg.get("shape_features"),
                            tensor_hashes=cfg.get("tensor_hashes"),
                            cute_structural_policy=policy,
                            measurement_policy=cfg.get("measurement_policy"),
                            filter_inputs=tuple(
                                Config.from_dict(
                                    {
                                        k: _deserialize_value(_from_float_bits(v))
                                        for k, v in proposal.items()
                                    }
                                )
                                for proposal in cfg.get("filter_inputs", ())
                            ),
                        )
                    )
            return result
        except StructuralPolicyError:
            raise
        except Exception as e:
            log.warning(f"Failed to load tuned configs: {e}")
            return {}

    def _save_tuned_configs(self) -> None:
        """Save tuned configs to disk."""
        data: dict[str, list[dict[str, Any]]] = {}
        for kernel_name, config_list in self._tuned_configs.items():
            data[kernel_name] = [
                {
                    "config": dict(cfg.config),
                    "shape_key": cfg.shape_key.to_dict(),
                    "timing_ms": cfg.timing_ms,
                    "kernel_source_file": cfg.kernel_source_file,
                    "shape_features": cfg.shape_features,
                    "tensor_hashes": cfg.tensor_hashes,
                    **(
                        {"measurement_policy": cfg.measurement_policy}
                        if cfg.measurement_policy is not None
                        else {}
                    ),
                    **(
                        {
                            # JSON's NaN token would collapse distinct proposals.
                            # Keep the tuple and type tags inside the float codec.
                            "filter_inputs": [
                                {
                                    k: _with_float_bits(_serialize_value(v))
                                    for k, v in proposal.items()
                                }
                                for proposal in cfg.filter_inputs
                            ]
                        }
                        if cfg.filter_inputs
                        else {}
                    ),
                    **(
                        {"cute_structural_policy": cfg.cute_structural_policy.to_dict()}
                        if cfg.cute_structural_policy is not None
                        else {}
                    ),
                }
                for cfg in config_list
            ]
        self._configs_file.write_text(json.dumps(data, indent=2))

    def _add_tuned_config(
        self,
        kernel_name: str,
        config: Config,
        shape_key: ShapeKey,
        timing_ms: float | None = None,
        kernel_source_file: str | None = None,
        shape_features: dict[str, Any] | None = None,
        tensor_hashes: list[list[str]] | None = None,
    ) -> None:
        """Add a tuned config for a kernel/shape combination."""
        if kernel_name not in self._tuned_configs:
            self._tuned_configs[kernel_name] = []

        shape_hash = shape_key.stable_hash()
        config_dict = dict(config)
        policy = bound_structural_policy(self.kernel)
        measurement = self._measurement_policy_for(shape_key)
        filter_inputs = (
            tuple(self._filter_inputs.get(config, ()))
            if self._filter_inputs is not None
            else ()
        )

        # A winner can belong to several sweeps. Merge proposals only
        # within the sweep that produced them.
        for existing in self._tuned_configs[kernel_name]:
            if (
                existing.shape_key.stable_hash() == shape_hash
                and dict(existing.config) == config_dict
                and existing.cute_structural_policy == policy
                and existing.measurement_policy == measurement
            ):
                # Update if we have better timing
                if timing_ms is not None:
                    if existing.timing_ms is None or timing_ms < existing.timing_ms:
                        existing.timing_ms = timing_ms
                if kernel_source_file is not None:
                    existing.kernel_source_file = kernel_source_file
                if shape_features is not None:
                    existing.shape_features = shape_features
                if tensor_hashes is not None:
                    existing.tensor_hashes = tensor_hashes
                if filter_inputs:
                    existing.filter_inputs = tuple(
                        ConfigSet((*existing.filter_inputs, *filter_inputs))
                    )
                return

        self._tuned_configs[kernel_name].append(
            TunedConfig(
                config=copy.deepcopy(config) if policy is not None else config,
                shape_key=shape_key,
                timing_ms=timing_ms,
                kernel_source_file=kernel_source_file,
                shape_features=shape_features,
                tensor_hashes=tensor_hashes,
                cute_structural_policy=policy,
                measurement_policy=measurement,
                filter_inputs=filter_inputs,
            )
        )

    def _measurement_rows(self, kernel_name: str) -> Iterator[TunedConfig]:
        """Winners that share this measurement sweep and structural policy."""
        if kernel_name not in self._tuned_configs:
            return
        policy = bound_structural_policy(self.kernel)
        measurement = self._policy.measurement
        legacy = {measurement}
        if not self._policy.has_callbacks:
            # A legacy flash record lacks the projection. Its full policy
            # is sufficient only without callbacks. A counter advancing
            # during measurement can match another sweep's initial state.
            legacy.add(self._policy.winner)
        for tc in self._tuned_configs[kernel_name]:
            if tc.measurement_policy is not None:
                if tc.measurement_policy != measurement:
                    continue
            elif tc.shape_key.search_policy_hash not in legacy:
                continue
            if tc.cute_structural_policy == policy:
                yield tc

    def _get_all_configs_for_kernel(self, kernel_name: str) -> list[Config]:
        """Get the unique configs collected under this measurement policy."""
        proposals = ConfigSet()
        for tc in self._measurement_rows(kernel_name):
            if (
                tc.cute_structural_policy is None
                and not self._legacy_slot_is_exportable(tc.config)
            ):
                continue
            if self._policy.replay_filter and tc.filter_inputs:
                proposals.update(tc.filter_inputs)
            else:
                proposals.add(tc.config)
        return list(proposals)

    def _save_measurement(
        self,
        kernel_name: str,
        shape_key: ShapeKey,
        config: Config,
        timing_ms: float,
        shape_features: dict[str, Any],
        *,
        pending: list[dict[str, Any]] | None = None,
    ) -> None:
        """Serialize a measurement without retaining the input tensors."""
        policy = bound_structural_policy(self.kernel)
        config_hash = measurement_config_hash(config, policy)
        row = {
            "kernel_name": kernel_name,
            "shape_hash": shape_key.stable_hash(),
            "config_hash": config_hash,
            "config": json.dumps(dict(config)),
            "shape_features": json.dumps(shape_features),
            "timing_ms": timing_ms,
            **measurement_metadata(policy),
        }
        if pending is not None:
            pending.append(row)
        else:
            self._append_measurements([row])

    def _append_measurements(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        file_exists = self._measurements_file.exists()
        with open(self._measurements_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            if not file_exists:
                writer.writeheader()
            writer.writerows(rows)

    def _create_shape_key(self) -> ShapeKey:
        """Create a shape key for the current kernel invocation."""
        search_policy_hash = self._policy.winner
        return ShapeKey(
            kernel_name=self.kernel.kernel.name,
            specialization_key=self.kernel.kernel.specialization_key(self.args),
            hardware_id=self.hardware_id,
            search_policy_hash=search_policy_hash,
        )

    def _extract_shape_features(
        self, args: Sequence[object] | None = None
    ) -> dict[str, Any]:
        """Extract numeric features from the shape for ML model.

        If a user key function is provided, extracts features from the
        flattened key output instead of raw args.
        """
        if args is None:
            args = self.args

        # Check if user provided a key function
        user_key = getattr(self.kernel.kernel, "_aot_user_key", None)
        if user_key is not None:
            # Extract features from flattened key output
            key_value = user_key(*args)
            return extract_key_features(key_value)

        # Use single source of truth from aot_kernel module
        return extract_shape_features(args)

    def _collected_for_shape(self) -> Iterator[TunedConfig]:
        shape_hash = self.shape_key.stable_hash()
        policy = bound_structural_policy(self.kernel)
        for tc in self._tuned_configs.get(self.kernel.kernel.name, []):
            if (
                tc.cute_structural_policy == policy
                and tc.shape_key.stable_hash() == shape_hash
            ):
                yield tc

    def _record_measurement_hit(self, config: Config) -> None:
        # Two sweeps can reach the same callback state after starting
        # at different ones. Reuse the exact winner and its proposals
        # without taking them away from the other sweep.
        measurement = self._measurement_policy_for(self.shape_key)
        key = _config_key(config)
        hit = None
        for tc in self._collected_for_shape():
            if _config_key(tc.config) != key:
                continue
            if tc.measurement_policy == measurement:
                return
            if hit is None:
                hit = tc
        if hit is not None:
            self._tuned_configs[self.kernel.kernel.name].append(
                replace(hit, measurement_policy=measurement)
            )
            self._save_tuned_configs()

    def _get_usable_config(self) -> Config | None:
        # In evaluate/compile mode get() selects a heuristic or a default.
        # A missing compiler capability must never turn that into search.
        config = self.get()
        if self.mode == "collect" and config is not None and self._policy.has_callbacks:
            self._record_measurement_hit(config)
        return config

    def get(self) -> Config | None:
        """Get a cached config based on current mode."""
        if self.mode == "collect":
            kernel_name = self.kernel.kernel.name
            for tc in self._collected_for_shape():
                if (
                    self._can_reuse(tc.config)
                    # Not a config that only the caller may name here, nor
                    # one that an earlier version tuned and the backend
                    # refuses now (``_refused``): the shape is tuned instead.
                    and self._tuner_may_apply(tc.config)
                    and not self._refused(tc.config)
                ):
                    log.info(f"AOT collect: Using existing config for {kernel_name}")
                    return (
                        copy.deepcopy(tc.config)
                        if tc.cute_structural_policy is not None
                        else tc.config
                    )
            return None  # Need to tune

        if self.mode == "measure":
            # In measure mode, we don't use cache - we measure all configs
            return None

        captured = self._captured_heuristic
        if self.mode == "compile":
            snapshot = self._compile_snapshot() if captured is None else captured.model
            config = None
            if snapshot is not None:
                config = self._get_heuristic_config(self.args, snapshot=snapshot)
                if config is not None:
                    config = self._bundle_config(config)
                self._maybe_run_compile(snapshot=snapshot, selected_config=config)
            else:
                self._warn_missing_heuristic()
        else:
            config = self._get_heuristic_config(self.args)
        if config is not None:
            return self._usable_or_default(config)
        return self.autotuner.config_spec.default_config()

    def _warn_missing_heuristic(self) -> None:
        if exc.NoAOTHeuristicWarning in self.autotuner.settings.ignore_warnings:
            return
        kernel = self.kernel.kernel
        key = (kernel.__code__.co_filename, kernel.name)
        if key in self._no_heuristic_warned:
            return
        self._no_heuristic_warned.add(key)
        print(
            f"[AOT] Warning: No heuristic found for '{kernel.name}'. "
            f"Using default config. "
            f"Use `python -m helion.autotuner.aot_runner` to generate tuned configs.",
            file=sys.stderr,
        )

    def _usable_or_default(self, config: Config) -> Config:
        # The compile mode keeps a slot's config whether or not it binds: an
        # export holds each slot to its config.  No mode applies a config
        # that the backend leaves to the caller on this binding
        # (``_tuner_may_apply``); an export replaces it likewise
        # (``_left_to_the_tuner``).
        applied = self._left_to_the_tuner(config)
        if applied is not config:
            return applied
        if self._can_reuse(config) and (
            self.mode == "compile" or self._binds_here(config)
        ):
            return config
        log.warning("AOT heuristic unavailable on this host; using a compatible config")
        spec = self.autotuner.config_spec
        return spec.backend.aot_fallback_config(spec, config)

    def _tuner_may_apply(self, config: Config) -> bool:
        """Whether a config that tuning collected may be applied to this
        binding without the caller naming it
        (``Backend.config_is_left_to_the_caller``): a config that normalizes
        here can still select a lowering that holds on this binding only
        under a precondition on the caller's data, which no search offers
        here.  Tuning data collected on one shape of a kernel is measured
        and reused on its other shapes, so the screen stands in front of
        both."""
        spec = self.autotuner.config_spec
        return not spec.backend.config_is_left_to_the_caller(spec, config)

    def _left_to_the_tuner(self, config: Config) -> Config:
        """``config`` of the tuning data as a tuner may apply it to this
        binding: itself, or the backend's fallback for it where the backend
        leaves what it selects to the caller (``_tuner_may_apply``).  ``get``
        and the exports of the compile mode replace such a config alike, so
        an export holds the program that the kernel runs."""
        if self._tuner_may_apply(config):
            return config
        spec = self.autotuner.config_spec
        fallback = spec.backend.aot_fallback_config(spec, config)
        if not self._tuner_may_apply(fallback):
            fallback = spec.default_config()
        return fallback

    def _binds_here(self, config: Config) -> bool:
        """Whether this binding takes the heuristic's ``config``:
        ``BoundKernel.compile_config`` normalizes it as strictly, so a config
        refused here would raise there.  A heuristic file of an older compute
        capability, which the lookup reaches on a GPU without one of its own,
        can hold knobs that this GPU's config spec refuses: an SM120 GPU reads
        SM100 files, whose CuTe configs can set tcgen05 knobs."""
        try:
            self.autotuner.config_spec.normalized_config(config)
        except exc.InvalidConfig:
            return False
        return True

    def _legacy_slot_is_exportable(self, config: Config) -> bool:
        try:
            self._validate_bundle(config)
        except exc.InvalidConfig:
            return False
        return True

    def _hold_to_exported_code(
        self, bound: BoundKernel, args: Sequence[object] = ()
    ) -> None:
        """Hold ``bound``, the binding of ``args``, to the code that an export of
        this cache launches: for the cache's own binding and for those that it
        binds to measure other inputs.

        Without a structural policy the bundle is unversioned: it launches a
        binding's code for inputs at any base residue, so from here on the
        binding generates no code that rests on a residue where the configs
        loaded at any address before (``ConfigSpec.unversioned_aot_code``).
        Where a heuristic planted seeds that it keeps out of such a bundle
        (``ConfigSpec.seeds_rest_on_addresses``), the binding ranks its seeds
        again, as one that knew its cache would have.

        The dispatcher of a dynamic-shape export keys no guard fact of the
        binding, so a dynamic-shape binding generates its code without them
        from here on (``CompileEnvironment.guard_facts_enforced``).

        Without a structural policy that dispatcher checks no dtype
        either, so a dynamic-shape binding's host code computes what its
        input dtypes fix instead of naming it
        (``CompileEnvironment.input_dtypes_enforced``).  The switch is off
        for every dynamic-shape binding the cache holds, also under a
        structural policy, whose dispatcher keys the dtype: one rule for
        the dynamic export.  A static-shape export keys its variants by
        dtype, shape and stride, and its binding keeps naming the dtype.

        The export has no binding dispatch. From here on the cache renders its
        measured candidates and its exports without unverified per-call facts
        (``CompileEnvironment.per_call_facts_released``). A static tensor-only
        worklist that exhausts its ordinary render can compile a previously
        refused option, such as an eight-stage ring, with an explicit check in
        the host entry that both paths call. A dynamic export and an export
        without that host entry cannot use the checked variant.

        The hold does not depend on the mode.  One set of timings ranks the
        configs for every use of the heuristic: the collect and measure
        modes time the code, the compile mode exports it, and the evaluate
        mode runs in process what the heuristic selects.  A binding that
        generated other code in one of them would be ranked by the timings
        of code that it does not run.

        What the binding compiled before is not what the export holds.  It
        is dropped where the backend's code generation reads the bundle's
        flag, the guard facts or the per-call facts
        (``Backend.reads_aot_export_facts``), and for every backend when the
        hold first takes the dtypes: host code generation, which reads that
        switch, is shared.  Also for a kernel with a row that rolls beside a
        wider one: an export refuses that loop.  A config is then compiled
        again as it is exported.  A callable that the binding already runs (``set_config``
        before the cache was made) stays installed.
        """
        spec = bound.config_spec
        changed = False
        dtypes_released = False
        if (
            bound_structural_policy(self.kernel) is None
            and not spec.unversioned_aot_code
        ):
            spec.unversioned_aot_owner = True
            if spec.seeds_rest_on_addresses:
                bound._rank_compiler_seeds_again(args)
            changed = True
        if not bound.settings.static_shapes:
            if bound.env.guard_facts_enforced:
                bound.env.guard_facts_enforced = False
                changed = True
            if bound.env.input_dtypes_enforced:
                bound.env.input_dtypes_enforced = False
                dtypes_released = True
        if not bound.env.per_call_facts_released:
            bound.env.per_call_facts_released = True
            changed = True
        # (None in reference mode, which compiles nothing.)
        host = bound.host_function
        reads_facts = bound.env.backend.reads_aot_export_facts or bool(
            host is not None and host.device_ir.rows_beside_wider_ones
        )
        if dtypes_released or (changed and reads_facts):
            bound._forget_compiled_configs()

    def _can_reuse(self, config: Config) -> bool:
        return (
            bound_structural_policy(self.kernel) is not None
            or self._legacy_slot_is_exportable(config)
        ) and super()._can_reuse(config)

    def _validate_bundle(self, config: Mapping[str, object]) -> None:
        self.autotuner.config_spec.backend.validate_aot_bundle_config(config)

    def _bundle_config(self, config: Config) -> Config:
        """Versioned bundles retain the original selector and a complete program per slot."""
        if bound_structural_policy(self.kernel) is None:
            self._validate_bundle(config)
            return config
        spec = self.autotuner.config_spec
        # A bundle identifies each slot by its original model config. Never
        # publish a different default program for an invalid slot. If the
        # normalized stored carrier has no join here, it needs no grid reset.
        return spec.backend.standalone_config(spec, config, stored=True)

    def _compute_tensor_hashes(
        self, tensors: Sequence[object] | None = None
    ) -> list[str]:
        """Compute hashes for tensors. Non-tensors get "n/a"."""
        if tensors is None:
            tensors = self.args
        return [
            compute_tensor_hash(arg) if isinstance(arg, torch.Tensor) else "n/a"
            for arg in tensors
        ]

    def put(self, config: Config, timing_ms: float | None = None) -> None:
        """Store a tuned config based on current mode."""
        if self.mode == "disabled":
            return

        if self.mode == "collect":
            if bound_structural_policy(self.kernel) is None:
                self._validate_bundle(config)
            kernel_name = self.kernel.kernel.name
            kernel_source_file = self.kernel.kernel.__code__.co_filename
            shape_features = self._extract_shape_features()

            # Hash inputs, run kernel, hash inputs again and outputs. This run is not
            # the caller's: what it writes is put back.
            snapshot = ArgsSnapshot(
                self.args, self.kernel.possibly_written_arg_indices(self.args)
            )
            try:
                input_hashes = self._compute_tensor_hashes()
                fn = self.kernel.compile_config(config)
                outputs = fn(*snapshot.args)
                input_after_hashes = self._compute_tensor_hashes(snapshot.args)
                if outputs is None:
                    outputs = ()
                elif not isinstance(outputs, (tuple, list)):
                    outputs = (outputs,)
                output_hashes = self._compute_tensor_hashes(outputs)
            finally:
                snapshot.restore()

            tensor_hashes = [input_hashes, input_after_hashes, output_hashes]

            self._add_tuned_config(
                kernel_name=kernel_name,
                config=config,
                shape_key=self.shape_key,
                timing_ms=timing_ms,
                kernel_source_file=kernel_source_file,
                shape_features=shape_features,
                tensor_hashes=tensor_hashes,
            )
            self._save_tuned_configs()

            print(
                f"[AOT collect] Saved config for kernel={kernel_name} "
                f"shape_hash={self.shape_key.stable_hash()[:8]} "
                f"hashes={tensor_hashes} "
                f"to {self._configs_file}",
                file=sys.stderr,
            )
            log.info(
                f"AOT collect: Saved config for {kernel_name} "
                f"shape={self.shape_key.stable_hash()}"
            )

    def _put_unlaunched(self, config: Config, *, original: Config) -> None:
        if self.mode != "collect":
            return
        # (The cache of another binding has written the file since.)
        self._tuned_configs = self._load_tuned_configs()
        if self._filter_inputs is not None:
            # The following binding filtered the winner. This binding can
            # have left during its baseline, before it saw any proposals.
            # An alias without inputs would replay the filter on its output.
            # Match the original (possibly sparse) winner. Normalizing other
            # shapes here could merge distinct filter outputs.
            inputs = ConfigSet(self._filter_inputs.get(original, ()))
            key = _config_key(original)
            for row in self._measurement_rows(self.kernel.kernel.name):
                if row.filter_inputs and _config_key(row.config) == key:
                    inputs.update(row.filter_inputs)
            if not inputs:
                # There is no proposal in this sweep to back the alias.
                return
            self._filter_inputs[config] = inputs
        self._add_tuned_config(
            kernel_name=self.kernel.kernel.name,
            config=config,
            shape_key=self.shape_key,
            kernel_source_file=self.kernel.kernel.__code__.co_filename,
            shape_features=self._extract_shape_features(),
        )
        self._save_tuned_configs()

    def measure_all_configs(self) -> list[tuple[Config, float]]:
        """
        Measure all known configs for the current shape.
        Returns list of (config, timing_ms) pairs.
        """
        # (with the search's L2 flush sweep, ``autotune_l2_flush_sweep``, and to the end:
        # half of the configs under a key are no measurement of its shape)
        with (
            l2_flush_sweep(self.autotuner.settings.autotune_l2_flush_sweep),
            _searching_for(None),
        ):
            try:
                with own_settings(self.autotuner.settings):
                    return self._measure_all_configs()
            finally:
                # (``_prepare`` seeded the global RNG: the caller's stream
                # goes on as after a search)
                self.autotuner._restore_caller_random_state()

    def _measurement_candidate(
        self, bound: BoundKernel, config: Config
    ) -> Config | None:
        """The config a selector could return on this binding.

        Collection stores the result of the filter, which may reject
        its own output. Even a known filter can read external inputs.
        Reapply it to a fresh copy of the proposal for each measurement.
        """
        spec = bound.config_spec
        if spec.backend.config_is_left_to_the_caller(spec, config):
            return None
        admit = bound.settings.autotune_config_filter
        if not self._policy.replay_filter or admit is None:
            return config
        with outside_of_searches(), _outside_of_the_search():
            candidate = admit(copy.deepcopy(config))
        if (
            candidate is None
            or spec.backend.config_is_left_to_the_caller(spec, candidate)
            or (
                bound_structural_policy(bound) is None
                and not self._legacy_slot_is_exportable(candidate)
            )
        ):
            return None
        return candidate

    def _measure_all_configs(self) -> list[tuple[Config, float]]:
        args = self.autotuner.args
        kernel_name = self.kernel.kernel.name
        all_configs = self._get_all_configs_for_kernel(kernel_name)

        if not all_configs:
            # (The search that follows computes its baseline itself: it can leave its
            # binding there.)
            log.warning(f"No configs found for kernel {kernel_name}")
            return []

        self.autotuner._prepare()
        print(
            f"[AOT measure] Testing {len(all_configs)} configs for {kernel_name} "
            f"shape_hash={self.shape_key.stable_hash()[:8]}",
            file=sys.stderr,
        )

        results: list[tuple[Config, float]] = []
        shape_features = self._extract_shape_features()

        # Temporarily disable subprocess precompile for direct benchmark calls
        old_precompile = self.autotuner.settings.autotune_precompile
        self.autotuner.settings.autotune_precompile = None

        # Set up provider resources if needed (normally done inside autotune())
        benchmark_provider = self.autotuner.benchmark_provider
        try:
            benchmark_provider.setup()
            measured = ConfigSet()
            for i, stored in enumerate(all_configs):
                try:
                    config = self._measurement_candidate(self.kernel, stored)
                    if config is None or config in measured:
                        continue
                    measured.add(config)
                    compiled = self.kernel._unsearched_config(config)
                    if self.autotuner.settings.autotune_config_filter is None:
                        result = self.autotuner.benchmark(compiled)
                    else:
                        result = self.autotuner._benchmark_batch(
                            [compiled],
                            desc="Benchmarking",
                            raise_if_no_viable_config=True,
                            apply_user_filter=False,
                        )[0]
                    timing = result.perf
                    if timing < float("inf"):
                        results.append((config, timing))

                        # Save measurement
                        self._save_measurement(
                            kernel_name=kernel_name,
                            shape_key=self._measurement_key,
                            config=config,
                            timing_ms=timing,
                            shape_features=shape_features,
                        )
                        print(
                            f"[AOT measure] Config {i + 1}/{len(all_configs)}: {timing:.4f}ms",
                            file=sys.stderr,
                        )
                    else:
                        print(
                            f"[AOT measure] Config {i + 1}/{len(all_configs)}: invalid (inf timing)",
                            file=sys.stderr,
                        )
                except Exception as e:
                    error_msg = str(e) or type(e).__name__
                    tb = traceback.format_exc()
                    print(
                        f"[AOT measure] Config {i + 1}/{len(all_configs)}: failed - {error_msg}",
                        file=sys.stderr,
                    )
                    # Print last few lines of traceback for debugging
                    tb_lines = tb.strip().split("\n")
                    if len(tb_lines) > 4:
                        print(f"  Traceback: ...{tb_lines[-3]}", file=sys.stderr)
                        print(f"             {tb_lines[-2]}", file=sys.stderr)
                    log.debug(f"Failed to benchmark config {stored}: {e}\n{tb}")
        finally:
            # Restore settings
            self.autotuner.settings.autotune_precompile = old_precompile
            # (A search that follows, without a config that ran, starts from the caller's
            # tensors and takes another provider: this one has no copy of them any more.)
            self.autotuner.args = args
            self.autotuner._prepared = False
            benchmark_provider.cleanup()

        print(
            f"[AOT measure] Completed: {len(results)}/{len(all_configs)} configs succeeded",
            file=sys.stderr,
        )
        return results

    def _find_heuristic_file(self) -> Path | None:
        """Find the heuristic file for this kernel using shared lookup.

        An ``aot_kernel`` whose key function was read from a plain heuristic
        file selects from that file, without a lookup. The key function is
        kept for the kernel object, while every binding's cache takes the
        data directory anew: once the directory changed, a lookup here would
        answer with another directory's ``heuristic_<kernel>.py``, and the
        kernel would run the configs of one heuristic for the calls that the
        key of another one groups."""
        kernel = self.kernel.kernel
        policy = bound_structural_policy(self.kernel)
        key_fn = kernel._key_fn
        device = self._model_device
        if policy is None and isinstance(key_fn, HeuristicKeyFunction):
            if (model := key_fn._snapshot_for(device)) is not None:
                return model[0]
        return find_heuristic_file(
            kernel.__code__.co_filename,
            kernel_name=kernel.name,
            data_dir=self.data_dir,
            policy=policy,
            device=device,
        )

    def _get_heuristic_config(
        self,
        args: Sequence[object] | None = None,
        *,
        snapshot: tuple[Path, bytes] | None = None,
    ) -> Config | None:
        """
        Use the heuristic to select a config.

        Looks for autotune_<kernel>(*args) in the heuristic file. A selector
        without a structural policy may return None to decline this input.

        Args:
            args: Optional arguments to use. If None, uses self.args.
            snapshot: The heuristic file and its bytes as the caller read
                them. A graph capture or a plain heuristic key can supply
                these as well. Otherwise a structural model is read here
                and a plain model uses the module kept for the path.

        For CUDA/ROCm, if heuristics for the current compute capability aren't found,
        we try older compatible architectures (e.g., sm80 heuristics on sm90 hardware).
        """
        keep_for_path = self._captured_heuristic is None
        if snapshot is None:
            if self._captured_heuristic is not None:
                snapshot = self._captured_heuristic.model
                if snapshot is None:
                    self._warn_missing_heuristic()
                    return None
            else:
                # A plain eager key stays paired with its own source too,
                # even after a new kernel has loaded another version.
                key = self.kernel.kernel._key_fn
                if isinstance(key, HeuristicKeyFunction):
                    snapshot = key._snapshot_for(self._model_device)
                    keep_for_path = snapshot is None
        heuristic_file = (
            self._find_heuristic_file() if snapshot is None else snapshot[0]
        )
        if heuristic_file is None:
            self._warn_missing_heuristic()
            return None

        if args is None:
            args = self.args

        kernel_name = self.kernel.kernel.name
        # Training features need not distinguish every input the model
        # distinguishes (e.g. strides). Reuse the loaded module and ask
        # its selector about this call, including any user-defined key.
        policy = bound_structural_policy(self.kernel)
        source = snapshot[1] if snapshot is not None else None
        if source is None and policy is not None:
            source = heuristic_file.read_bytes()
        try:
            module = self._load_heuristic_module(
                heuristic_file,
                policy,
                source,
                keep_for_path=keep_for_path,
            )
            model_configs(module, kernel_name, policy, required=False)

            # Call autotune_<kernel>(*args) to get the config
            # If there's a user key, we need to pass flattened key values, not raw args
            config: Config | None = None
            autotune_fn = getattr(module, f"autotune_{kernel_name}", None)
            if autotune_fn is not None:
                user_key = getattr(self.kernel.kernel, "_aot_user_key", None)
                if user_key is not None:
                    # User key: pass flattened key values to heuristic
                    key_value = user_key(*args)
                    flat_key = _flatten_key_value(key_value)
                    config_dict = autotune_fn(*flat_key)
                else:
                    # No user key: pass raw args to heuristic
                    config_dict = autotune_fn(*args)
                if isinstance(config_dict, StructuralConfig):
                    require_same_structural_policy(
                        config_dict.policy, policy, context="AOT heuristic"
                    )
                    config = config_dict.config
                else:
                    require_same_structural_policy(
                        None, policy, context="Unversioned AOT heuristic"
                    )
                    # An exact-match table can decline a shape it hasn't tuned.
                    if config_dict is None:
                        return None
                    # The selector can return the very dict in CONFIGS.
                    # A caller mutating block_sizes must not edit the model.
                    config = Config(**_copy_config_structure(dict(config_dict)))
            else:
                self._warn_missing_heuristic()

            return config
        except StructuralPolicyError:
            raise
        except Exception as e:
            log.warning(f"Failed to load heuristic from {heuristic_file}: {e}")

        return None

    @classmethod
    def _load_heuristic_module(
        cls,
        path: Path,
        policy: StructuralPolicy | None,
        source: bytes | None = None,
        *,
        keep_for_path: bool = True,
    ) -> types.ModuleType:
        """The module of the heuristic file ``path``, executed from bytes
        read from the file (``load_policy_module``), never from the bytecode
        Python keeps for the path.

        A caller that passes ``source``, the bytes it read from the file,
        gets the module executed from those bytes and kept by their digest,
        and so does a policy-bearing heuristic, whose file is read here. A
        plain heuristic without ``source`` is the module kept for its path:
        the last one executed with ``keep_for_path``, or one executed here,
        once, from the bytes the file then holds. ``clear_caches`` drops both
        kinds of module."""
        key: Path | tuple[Path, str] = path
        if source is not None or policy is not None:
            if source is None:
                source = path.read_bytes()
            key = (path, hashlib.sha256(source).hexdigest())
        # Execute a model once, also where two threads get here at once.
        with cls._heuristic_import_lock:
            if key not in cls._heuristic_modules:
                module = load_policy_module(
                    path, path.read_bytes() if source is None else source
                )
                cls._heuristic_modules[key] = module
                # A delayed lowering may execute an older snapshot. It
                # must not change what eager calls find by path alone.
                if keep_for_path:
                    cls._heuristic_modules[path] = module
            return cls._heuristic_modules[key]

    def _compile_snapshot(self) -> tuple[Path, bytes] | None:
        path = self._find_heuristic_file()
        if path is None:
            log.warning(
                "No heuristic for '%s', skipping standalone compile",
                self.kernel.kernel.name,
            )
            return None
        return path, path.read_bytes()

    def _maybe_run_compile(
        self,
        *,
        snapshot: tuple[Path, bytes] | None = None,
        selected_config: Config | types.EllipsisType | None = ...,
    ) -> None:
        """
        In compile mode, generate code for all heuristic-selected configs and
        write a standalone ``.py`` file. Backends with a dependency-free
        launcher need no Helion runtime; CuTe currently retains its launcher
        import.

        Dynamic-shape kernels compile every heuristic config once. Static-shape
        kernels compile the selected config for each observed BoundKernel and
        dispatch by a normalized call signature.
        """
        kernel_name = self.kernel.kernel.name
        # Use one model snapshot for the return value, children, owner and
        # selector even if the file is replaced during compilation.
        # get() has already selected and validated this call's bundle.
        # A direct export does its own selection below.
        if snapshot is None:
            snapshot = self._compile_snapshot()
            if snapshot is None:
                return
        heuristic_file, model_source = snapshot
        policy = bound_structural_policy(self.kernel)
        module = self._load_heuristic_module(
            heuristic_file,
            policy,
            model_source,
            keep_for_path=self._captured_heuristic is None,
        )
        records = model_configs(module, kernel_name, policy)

        # -- extract selected configs ---------------------------------------
        # nearest_neighbor backend: module-level CONFIGS
        # decision_tree backend: _C = [...] inside autotune_<kernel>
        configs_list: list[dict[str, object]] | None = (
            [dict(record.config) for record in records]
            if records is not None
            else getattr(module, "CONFIGS", None)
        )
        if configs_list is None and policy is None:
            configs_list = self._parse_configs_from_autotune(
                module, kernel_name, heuristic_file, model_source
            )

        # A saved slot must be exportable before the legacy bundle cache
        # can skip a binding or a failed compilation can become a stub.
        if policy is None and configs_list is not None:
            for config_dict in configs_list:
                self._validate_bundle(config_dict)

        # What the backend holds this kernel's unsearched configs to: the
        # same call exports other code once it changes, so it is part of
        # every key an export is known by. No call counts as exported on
        # what other held overrides generated.
        held = self.kernel._unsearched_overrides_identity()

        if self.kernel.settings.static_shapes:
            self._compile_current_static_shape(
                heuristic_file,
                kernel_name,
                configs=configs_list,
                model_source=model_source,
                selected_config=selected_config,
            )
            return

        if configs_list is None:
            log.warning("Cannot extract configs from heuristic for '%s'", kernel_name)
            return

        # The stored configs as the kernel selects them for this call's
        # binding, and as its export compiles them.
        selected = [
            self._selected_config(config_dict, policy) for config_dict in configs_list
        ]
        configs = [self._exported_config(config, policy) for config in selected]
        if policy is None and any(map(_config_uses_tensor_descriptor, configs)):
            raise exc.InvalidAPIUsage(
                "dynamic standalone AOT does not support tensor-descriptor "
                "indexing; use pointer or block-pointer indexing"
            )

        args = tuple(self.args)
        env = self.kernel.env
        dtype = self.kernel.settings.index_dtype
        index_limit = None if dtype is None else torch.iinfo(dtype).max
        expected_width = (
            int(env.index_dtype is torch.int64)
            if dtype is None
            else int(env.wide_empty_grid)
        )
        if _resolve_index_widths(self.kernel.settings, args) != (
            env.index_dtype,
            env.wide_empty_grid,
        ):
            raise exc.InvalidAPIUsage(
                "Dynamic standalone inputs no longer match the index width of the bound kernel"
            )
        source = Path(self.kernel.kernel.__code__.co_filename)
        if policy is not None:
            source = source.resolve()
        output_path = policy_path(
            source.with_name(f"{source.stem}_{kernel_name}_standalone.py")
            if source.is_file() or policy is None
            else self.data_dir / f"{kernel_name}_standalone.py",
            policy,
        )
        # Atomic publication replaces this directory entry, not its symlink target.
        output_path = output_path.parent.resolve() / output_path.name
        compile_key: str | tuple[str, ...] = (str(output_path), kernel_name)
        key_source = None
        user_key = getattr(self.kernel.kernel, "_aot_user_key", None)
        if user_key is not None and (policy is not None or len(configs) > 1):
            from .aot_structural_export import _user_key_source

            key_source = _user_key_source(user_key)
        call_keys = None
        source_digest = None
        if policy is not None:
            from .aot_structural_export import _export_call_key
            from .aot_structural_export import export_runtime_guards

            source_digest = (
                hashlib.sha256(source.read_bytes()).hexdigest()
                if source.is_file()
                else _code_digest(self.kernel.kernel.__code__)
            )
            guards, guard_key = export_runtime_guards(self.kernel, args)
            observed_widths: list[int] = []
            call_keys = (
                _export_call_key(args),
                _export_call_key(
                    args, dynamic=True, index_limit=index_limit, widths=observed_widths
                ),
            )
            if max(observed_widths, default=0) != expected_width:
                raise exc.InvalidAPIUsage(
                    "Standalone signature index width disagrees with the bound kernel"
                )
            compile_key = (
                self.kernel.kernel.__code__.co_filename,
                kernel_name,
                str(output_path),
                self.hardware_id,
                policy.identity(),
                held or "",
                source_digest,
                hashlib.sha256(model_source).hexdigest(),
                self.kernel.config_spec.cache_fingerprint_hash(),
                str(self.kernel.settings.index_dtype),
                repr(call_keys[0]),
                repr((guards, guard_key)),
            )
        ordinary_identity: tuple[object, ...] = ()
        answer: tuple[tuple[object, ...], str, str] | None = None
        saved_codes: dict[int, str] = {}
        initial_facts = ()
        with self._compiled_kernel_variants_lock:
            self._check_dynamic_export_contract(output_path, index_limit, key_source)
            if policy is not None:
                if compile_key in self._compiled_kernels:
                    return
            else:
                from .aot_structural_export import export_specialized_input_facts

                initial_facts = export_specialized_input_facts(self.kernel, args)
                ordinary_identity = (
                    hashlib.sha256(model_source).digest(),
                    hashlib.sha256(source.read_bytes()).digest()
                    if source.is_file()
                    else None,
                    self.hardware_id,
                    index_limit,
                    expected_width,
                    key_source,
                    held,
                    initial_facts,
                )
                if held is not None:
                    # The table is generated from this call's binding and
                    # serves every call, and the backend's hook answers for
                    # a binding: the stored configs, and what the hook made
                    # of them for this one (``_selected_config``).
                    answer = (
                        (*ordinary_identity[:3], held),
                        _configs_text(configs_list),
                        _configs_text(selected),
                    )
                    self._check_ordinary_dynamic_answer(
                        output_path, kernel_name, answer
                    )
                old = self._ordinary_dynamic_children.get(output_path)
                if (
                    old is not None
                    and old[0]() is self.kernel
                    and old[1] == ordinary_identity
                ):
                    saved_codes = old[2]
                    if (
                        len(saved_codes) == len(configs)
                        and self._standalone_export_owners.get(output_path)
                        == compile_key
                    ):
                        return

        # -- generate Triton code for each config --------------------------
        if not configs:
            raise exc.InvalidAPIUsage(
                "Dynamic standalone model has no configs to compile"
            )
        triton_codes: list[str] = []
        compiled_any = False
        failed: set[int] = set()
        for i, config in enumerate(configs):
            if i in saved_codes:
                triton_codes.append(saved_codes[i])
                compiled_any = True
                continue
            try:
                # Without a structural policy the standalone module selects a
                # config by its heuristic and asks no call which of its
                # tensors share memory; under a policy it exports the guard
                # of those facts (``export_runtime_guards``).
                # It holds no cache key either, and is generated without the facts
                # of one (``without_per_call_facts``).
                with (
                    self.kernel.env.without_storage_facts()
                    if policy is None
                    else contextlib.nullcontext(),
                    self.kernel.env.without_per_call_facts(),
                ):
                    triton_codes.append(self.kernel.to_triton_code(config))
                compiled_any = True
            except Exception:
                failed.add(i)
                if policy is not None or (not compiled_any and i == len(configs) - 1):
                    raise
                log.warning(
                    "Config %d failed to compile for '%s'",
                    i,
                    kernel_name,
                    exc_info=True,
                )
                triton_codes.append(
                    f"def {kernel_name}(*args, **kwargs):\n"
                    f"    raise RuntimeError('Config {i} failed to compile')\n"
                )

        if self.kernel.settings.index_dtype != dtype:
            raise exc.InvalidAPIUsage(
                "Standalone index dtype changed during code generation"
            )
        # -- emit standalone file -------------------------------------------
        from .aot_compile import generate_standalone_file

        if policy is not None:
            assert call_keys is not None and source_digest is not None
            self._compile_policy_dynamic(
                model_source,
                source_digest,
                triton_codes,
                policy,
                call_keys,
                output_path,
                index_limit,
                key_source,
                held,
            )
            AOTAutotuneCache._compiled_kernels.add(compile_key)
            return
        from .aot_structural_export import export_specialized_input_facts

        specialized_input_facts = export_specialized_input_facts(self.kernel, args)
        if saved_codes and specialized_input_facts != initial_facts:
            raise exc.InvalidAPIUsage(
                "Standalone specialization changed during compilation"
            )
        ordinary_identity = (*ordinary_identity[:-1], specialized_input_facts)
        with self._compiled_kernel_variants_lock:
            self._check_dynamic_export_contract(output_path, index_limit, key_source)
            previous = self._ordinary_dynamic_children.get(output_path)
            active = self._standalone_export_owners.get(output_path) == compile_key
            if previous is not None:
                binding_ref, old_identity, old_codes = previous
                if binding_ref() is self.kernel and old_identity == ordinary_identity:
                    if active and len(old_codes) == len(configs):
                        return
                    for index in failed.intersection(old_codes):
                        triton_codes[index] = old_codes[index]
                        failed.remove(index)
                elif active and failed:
                    raise exc.InvalidAPIUsage(
                        "Cannot replace an active standalone file with an incompatible partial binding or model"
                    )
            if answer is not None:
                # Another binding may have published while this one
                # generated its code.
                self._check_ordinary_dynamic_answer(output_path, kernel_name, answer)
            out_path = generate_standalone_file(
                kernel_name=kernel_name,
                index_limit=index_limit,
                expected_width=expected_width,
                use_strides=env.backend.indexes_strided_inputs,
                specialized_input_facts=specialized_input_facts,
                triton_codes=triton_codes,
                _key_source=key_source,
                heuristic_code=model_source.decode(),
                output_dir=self.data_dir,
                kernel_source_file=self.kernel.kernel.__code__.co_filename,
            )
            self._standalone_export_owners[output_path] = (
                str(output_path),
                kernel_name,
            )
            self._dynamic_export_contracts[output_path] = (index_limit, key_source)
            self._ordinary_dynamic_children[output_path] = (
                weakref.ref(self.kernel),
                ordinary_identity,
                {i: code for i, code in enumerate(triton_codes) if i not in failed},
            )
            if answer is None:
                self._ordinary_dynamic_answers.pop(output_path, None)
            else:
                self._ordinary_dynamic_answers[output_path] = answer
            if not failed:
                AOTAutotuneCache._compiled_kernels.add(compile_key)
        print(f"[AOT] Standalone: {out_path}", file=sys.stderr)

    def _selected_config(
        self, config_dict: dict[str, object], policy: StructuralPolicy | None
    ) -> Config:
        """A config of the heuristic's tuning data as this kernel selects
        it in compile mode. ``get`` returns the bundle's program for the
        slot (``_bundle_config``: under a structural policy the backend's
        portable form; a plain slot was checked as it was read), and no
        search under the kernel's overrides produced that, so the backend's
        hook answers for the kernel's binding
        (``BoundKernel._unsearched_config``), as it does for what ``get``
        returned (``AutotuneCacheBase.autotune``). The export and the
        kernel's own selection are one sequence: the bundle step, then the
        hook. (The hook's answer is not checked against the bundle again,
        here or there: a hook holds a config to overrides the kernel's
        search would have applied.)"""
        config = (
            self._bundle_config(Config.from_dict(config_dict))
            if policy is not None
            else Config(**config_dict)  # pyrefly: ignore [bad-argument-type]
        )
        return self.kernel._unsearched_config(self._left_to_the_tuner(config))

    def _exported_config(
        self, config: Config, policy: StructuralPolicy | None
    ) -> Config:
        """``config``, of the tuning data as this kernel selects it
        (``_selected_config``), as the kernel's dynamic export compiles it: a
        plain export normalizes it, so the descriptor check of
        ``_maybe_run_compile`` reads the config that is compiled, not the
        stored one."""
        if policy is not None:
            return config
        return self.kernel._normalized_config_copy(config)

    @classmethod
    def _check_ordinary_dynamic_answer(
        cls,
        path: Path,
        kernel_name: str,
        answer: tuple[tuple[object, ...], str, str],
    ) -> None:
        """Reject an ordinary dynamic export under held overrides whose
        binding the backend's hook answers otherwise for than for the
        binding of the table ``path`` holds.

        Such a table holds the code of one binding for every call, while
        the hook answers for a binding. ``answer`` is what the table is
        generated from besides its binding (the heuristic's and the source's
        bytes, the hardware and the held overrides), the stored configs and
        those configs as the hook left them for the calling binding
        (``_maybe_run_compile``). Where the table last published at
        ``path`` was generated from the same and the hook made something
        else of the same configs, this call would replace that binding's
        code for its calls too, without a variant per binding to tell them
        apart. Without held overrides the hook is not asked and no call is
        rejected. Called with ``_compiled_kernel_variants_lock`` held."""
        exported = cls._ordinary_dynamic_answers.get(path)
        if (
            exported is not None
            and exported[:2] == answer[:2]
            and exported[2] != answer[2]
        ):
            raise exc.InvalidAPIUsage(
                "dynamic standalone AOT holds the code of one binding "
                f"of '{kernel_name}' for every call, and the kernel's "
                f"autotune_config_overrides ({answer[0][-1]}) change the tuning "
                "data's configs for this call's binding otherwise than "
                "for the binding its export is generated from; export "
                "the kernel with static_shapes=True, which keeps a "
                "variant per call"
            )

    @classmethod
    def _check_dynamic_export_contract(
        cls, path: Path, index_limit: int | None, key_source: tuple[str, str] | None
    ) -> None:
        previous = cls._dynamic_export_contracts.get(path)
        if previous is None:
            return
        if previous[0] != index_limit:
            raise StructuralPolicyError(
                "Dynamic standalone variants must use the same index dtype"
            )
        if previous[1] != key_source:
            raise StructuralPolicyError(
                "Dynamic standalone variants must use the same custom key"
            )

    @classmethod
    def _may_publish_structural_variant(
        cls,
        path: Path,
        key: tuple[str | bool, ...],
        unchanged: Callable[[tuple[str | bool, ...]], bool],
    ) -> bool:
        owner = cls._standalone_export_owners.get(path)
        if owner is None or owner == key:
            return True
        # A source-only revision can recompile and verify an existing
        # signature. It cannot install a new table over another binding.
        if owner[:-1] == key[:-1] and unchanged(owner):
            return False
        raise StructuralPolicyError(
            "A different heuristic model, kernel source, hardware, export mode, or "
            "set of held autotune_config_overrides already owns this standalone file"
        )

    def _compile_policy_dynamic(
        self,
        model_source: bytes,
        source_digest: str,
        codes: list[str],
        policy: StructuralPolicy,
        call_keys: tuple[tuple[object, ...], tuple[object, ...]],
        output_path: Path,
        index_limit: int | None,
        key_source: tuple[str, str] | None,
        held: str | None,
    ) -> None:
        from ..language.constexpr import ConstExpr
        from .aot_compile import generate_standalone_file
        from .aot_structural_export import _export_call_key
        from .aot_structural_export import export_runtime_guards

        code_object = self.kernel.kernel.__code__
        source_path = Path(code_object.co_filename).resolve()
        source_file = str(source_path) if source_path.is_file() else None
        if source_digest != (
            hashlib.sha256(source_path.read_bytes()).hexdigest()
            if source_file
            else _code_digest(code_object)
        ):
            raise StructuralPolicyError(
                "Kernel source changed during standalone compilation"
            )
        guards, guard_key = export_runtime_guards(self.kernel, tuple(self.args))
        if _export_call_key(tuple(self.args)) != call_keys[0]:
            raise exc.InvalidAPIUsage(
                "Dynamic standalone inputs changed during code generation"
            )
        model_digest = hashlib.sha256(model_source).hexdigest()
        key = (
            "dynamic",
            str(source_path),
            self.kernel.kernel.name,
            str(output_path),
            self.hardware_id,
            policy.identity(),
            # The held overrides ``codes`` were generated under, as the
            # caller read them (``_maybe_run_compile``).
            held or "",
            model_digest,
            source_digest,
        )
        # Structural rewrites can specialize dimensions even with static_shapes
        # disabled (e.g. operand materialization's hl.specialize(shape)). These
        # facts normally live in BoundKernel, not the generated host wrapper.
        env = self.kernel.env
        requires_bound = bool(
            env.specialized_vars
            or env.specialized_strides
            or env.tensor_descriptor_layout_guards
            or ConstExpr in self.kernel.kernel._annotations
            or any(
                fact.fact == "input_tensor_metadata"
                for fact in self.kernel._compiler_seed_specialization_extractors
            )
        )
        group = (
            ("exact", (guards, call_keys[0], guard_key))
            if requires_bound
            else (
                "dynamic",
                (
                    guards,
                    call_keys[1],
                    guard_key,
                ),
            )
        )
        with self._compiled_kernel_variants_lock:
            self._check_dynamic_export_contract(output_path, index_limit, key_source)
            if not self._may_publish_structural_variant(
                output_path,
                key,
                lambda owner: (
                    self._policy_dynamic_variants[owner].get(group) == tuple(codes)
                ),
            ):
                return
            variants = self._policy_dynamic_variants.get(key, {})
            if group in variants:
                if variants[group] != tuple(codes):
                    raise StructuralPolicyError(
                        "Dynamic standalone binding collision: specialize the "
                        "metadata that changes generated code before exporting"
                    )
                return
            updated = variants | {group: tuple(codes)}
            flattened: list[str] = []
            groups: list[tuple[tuple[object, ...], list[int]]] = []
            for signature, group_codes in sorted(
                updated.items(), key=lambda item: repr(item[0])
            ):
                start = len(flattened)
                flattened.extend(group_codes)
                groups.append((signature, list(range(start, len(flattened)))))
            out_path = generate_standalone_file(
                kernel_name=self.kernel.kernel.name,
                triton_codes=flattened,
                heuristic_code=model_source.decode(),
                output_dir=self.data_dir,
                kernel_source_file=source_file,
                structural_policy=policy,
                dynamic_groups=groups,
                index_limit=index_limit,
                runtime_guard_plans=tuple(
                    cast("GuardedCallKey", signature[1])[0] for signature in updated
                ),
                _key_source=key_source,
            )
            self._policy_dynamic_variants[key] = updated
            self._standalone_export_owners[output_path] = key
            self._dynamic_export_contracts[output_path] = (index_limit, key_source)
        print(f"[AOT] Standalone: {out_path}", file=sys.stderr)

    def _static_descriptor_guards(
        self, configs: Sequence[dict[str, object]] | None
    ) -> bool:
        # Keep the alignment predicates for every entry of a mixed table.
        # Even pointer indexing can lower to TMA. A binding can drop an
        # unused prefetch option, or lack a slot that another rank needs.
        if configs is None:
            return True
        for entry in configs:
            try:
                config = self.kernel._normalized_config_copy(Config.from_dict(entry))
            except exc.InvalidConfig:
                # This binding used to fail export. Require its observed
                # alignment when we cannot prove the whole table is plain.
                return True
            if _config_uses_tensor_descriptor(config):
                return True
        return False

    def _compile_current_static_shape(
        self,
        heuristic_file: Path,
        kernel_name: str,
        *,
        configs: Sequence[dict[str, object]] | None = None,
        model_source: bytes | None = None,
        selected_config: Config | types.EllipsisType | None = ...,
    ) -> None:
        """Compile one observed static call and update its exact dispatcher."""
        normalized_args = self.kernel.kernel.normalize_args(*self.args)
        if isinstance(selected_config, types.EllipsisType):
            if model_source is None:
                selected_config = self._get_heuristic_config(normalized_args)
                model_source = heuristic_file.read_bytes()
            else:
                selected_config = self._get_heuristic_config(
                    normalized_args, snapshot=(heuristic_file, model_source)
                )
            if selected_config is not None:
                selected_config = self._bundle_config(selected_config)
        if selected_config is None:
            log.warning(
                "No heuristic config for static kernel '%s', skipping standalone compile",
                kernel_name,
            )
            return
        assert model_source is not None
        # Apply the same backend overrides as for the config get() returns.
        config = self._left_to_the_tuner(selected_config)
        config = self.kernel._unsearched_config(config)
        held = self.kernel._unsearched_overrides_identity() or ""

        from .aot_compile import _standalone_call_key
        from .aot_compile import generate_standalone_file

        policy = bound_structural_policy(self.kernel)
        code_object = self.kernel.kernel.__code__
        source_path = Path(code_object.co_filename).resolve()
        if source_path.is_file():
            source_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
            kernel_source_file: str | None = str(source_path)
            output_identity = str(
                policy_path(
                    source_path.parent
                    / f"{source_path.stem}_{kernel_name}_standalone.py",
                    policy,
                )
            )
        else:
            source_digest = _code_digest(code_object)
            kernel_source_file = None
            output_identity = str(
                policy_path(
                    self.data_dir.resolve() / f"{kernel_name}_standalone.py", policy
                )
            )
        variants_key = (
            output_identity,
            kernel_name,
            self.hardware_id,
            hashlib.sha256(model_source).hexdigest(),
            source_digest,
            held,
        )
        if policy is not None:
            variants_key = (
                "static",
                output_identity,
                kernel_name,
                self.hardware_id,
                policy.identity(),
                held,
                hashlib.sha256(model_source).hexdigest(),
                source_digest,
            )
        config_fingerprint = (
            config_artifact_json(config, policy)
            if policy is not None
            else json.dumps(dict(config), sort_keys=True, default=repr)
        )
        try:
            # Without a structural policy the standalone module selects a
            # variant by the call's key and asks no call which of its
            # tensors share memory; under a policy it exports the guard of
            # those facts (``export_runtime_guards``).
            # It holds no cache key either, and is generated without the facts
            # of one (``without_per_call_facts``).
            with (
                self.kernel.env.without_storage_facts()
                if policy is None
                else contextlib.nullcontext(),
                self.kernel.env.without_per_call_facts(static_aot=True),
            ):
                code = self.kernel.to_triton_code(config)
        except Exception as error:
            raise RuntimeError(
                f"static standalone variant failed to compile for {kernel_name}"
            ) from error
        if code is None:
            raise RuntimeError(
                f"static standalone variant emitted no code for {kernel_name}"
            )
        # Use independent tensor metadata for both the binding check and the
        # dispatcher key. A resize during a classifier must not change the key
        # after validation. A shallow copy shares storage; memoization preserves
        # repeated arguments and their descriptor alignment.
        views: dict[int, torch.Tensor] = {}

        def snapshot(tensor: torch.Tensor) -> torch.Tensor:
            if id(tensor) not in views:
                views[id(tensor)] = copy.copy(tensor)
            return views[id(tensor)]

        normalized_args = torch.utils._pytree.tree_map_only(
            torch.Tensor, snapshot, normalized_args
        )
        # Reuse the recorded custom key without re-running user code. The default
        # dtype is no metadata of the inputs, and the key of a binding from another
        # mode holds it (``Kernel._default_dtype_key``).
        saved = self.kernel._base_spec_key
        reads = _TensorKeyReads()
        present = self.kernel.kernel._base_specialization_key(
            normalized_args, custom_key=saved[-1], _reads=reads
        )
        if _without_default_dtype(present) != _without_default_dtype(saved):
            raise exc.InvalidAPIUsage(
                "Standalone inputs no longer match the static bound input metadata"
            )
        reads.require_stable_layouts(normalized_args)
        export_options: dict[str, Any] = {}
        tensor_descriptor_guards = False
        if policy is not None:
            from .aot_structural_export import _export_call_key
            from .aot_structural_export import export_runtime_guards

            exact_key = _export_call_key(normalized_args)
            guards, guard_key = export_runtime_guards(self.kernel, normalized_args)
            call_key = (guards, exact_key, guard_key)
            export_options = {"structural_policy": policy}
        else:
            from .aot_structural_export import export_specialized_input_facts

            export_specialized_input_facts(self.kernel, normalized_args)
            # Held overrides can introduce descriptors on any binding.
            tensor_descriptor_guards = bool(held) or self._static_descriptor_guards(
                configs
            )
            call_key = _standalone_call_key(
                normalized_args, tensor_descriptor_guards=tensor_descriptor_guards
            )
        reads.require_stable_layouts(normalized_args)
        variant = _StaticVariant(config_fingerprint, code, tensor_descriptor_guards)

        # The compile workflow runs in one process. Serialize concurrent calls
        # in that process so two newly observed signatures cannot each rewrite
        # an incomplete dispatcher. ``generate_standalone_file`` replaces the
        # output atomically, so readers never observe a partial module.
        with AOTAutotuneCache._compiled_kernel_variants_lock:
            if policy is not None and not self._may_publish_structural_variant(
                Path(output_identity),
                variants_key,
                lambda owner: (
                    self._compiled_kernel_variants[owner].get(call_key) == variant
                ),
            ):
                return
            variants = AOTAutotuneCache._compiled_kernel_variants.setdefault(
                variants_key, {}
            )
            existing = variants.get(call_key)
            if existing is not None:
                if existing != variant:
                    raise RuntimeError(
                        f"static standalone call-key collision for {kernel_name}: "
                        "the normalized arguments do not distinguish all generated "
                        "specializations; expose value-derived compile-time metadata "
                        "as scalar or container kernel arguments"
                    )
                if (
                    self._standalone_export_owners.get(Path(output_identity))
                    == variants_key
                ):
                    return

            updated = {**variants, call_key: variant}
            ordered = sorted(updated.items(), key=lambda item: repr(item[0]))
            if policy is not None:
                export_options["runtime_guard_plans"] = tuple(
                    cast("GuardedCallKey", key)[0] for key in updated
                )
            out_path = generate_standalone_file(
                kernel_name=kernel_name,
                triton_codes=[child.code for _, child in ordered],
                heuristic_code=model_source.decode(),
                output_dir=self.data_dir,
                kernel_source_file=kernel_source_file,
                dispatch_keys=[key for key, _ in ordered],
                tensor_descriptor_guards=any(
                    child.tensor_descriptor_guards for child in updated.values()
                ),
                **export_options,
            )
            variants[call_key] = variant
            self._standalone_export_owners[Path(output_identity)] = variants_key
            if policy is None:
                # The static table just replaced this ordinary dynamic file.
                self._compiled_kernels.discard((output_identity, kernel_name))
        print(f"[AOT] Standalone: {out_path}", file=sys.stderr)

    @staticmethod
    def _parse_configs_from_autotune(
        module: object, kernel_name: str, path: Path, source: bytes
    ) -> list[dict[str, object]] | None:
        """Extract the ``_C`` config list from ``autotune_<kernel>``. Its
        text is read from ``source``, the bytes ``module`` was executed from
        as the file ``path``, where they define the function, and as
        ``inspect.getsource`` reads it otherwise: from the file of a
        function the heuristic imports. ``None`` where there is no such text
        or no list in it."""
        autotune_fn = getattr(module, f"autotune_{kernel_name}", None)
        if autotune_fn is None:
            return None
        # The function ``inspect.getsource`` reads: the one under decorators.
        defined = inspect.unwrap(autotune_fn)
        if inspect.isfunction(defined) and defined.__code__.co_filename == str(path):
            # The module and the selector being published came from these bytes.
            # inspect.getsource() would reopen the model and could see a replacement.
            lines = source.decode().splitlines(keepends=True)
            src = "".join(
                inspect.getblock(lines[defined.__code__.co_firstlineno - 1 :])
            )
        else:
            try:
                src = inspect.getsource(autotune_fn)
            except (OSError, TypeError):
                # A function of no file, or a callable that is no function.
                return None
        start = src.find("_C = [")
        if start < 0:
            return None
        start += len("_C = ")
        depth = 0
        end = start
        for i in range(start, len(src)):
            if src[i] == "[":
                depth += 1
            elif src[i] == "]":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        try:
            return eval(src[start:end])  # list of config dicts
        except Exception:
            return None

    def _get_cache_key(self) -> BoundKernelInMemoryCacheKey:
        """Return a cache key for compatibility."""
        with self.kernel._persistent_cache_key(self.args) as key:
            return key

    def _list_cache_entries(self) -> Sequence[tuple[str, LooseAutotuneCacheKey]]:
        """List cache entries for compatibility.

        Returns empty list because AOTAutotuneCache uses heuristics rather than
        a traditional cache. The tuned configs are stored in JSON files per
        hardware ID, not in a queryable cache structure.
        """
        return []

    def _run_collect_fn_workflow(self) -> None:
        """Run autotuning on all inputs from collect_fn."""
        assert self._collect_fn is not None
        kernel_name = self.kernel.kernel.name

        print(
            f"[AOT collect_fn] Starting autotuning for {kernel_name}",
            file=sys.stderr,
        )

        count = 0
        for i, input_args in enumerate(self._collect_fn()):
            _check_training_target(_aot_device(input_args))
            print(
                f"[AOT collect_fn] Tuning shape {i + 1}...",
                file=sys.stderr,
            )
            self.kernel.kernel(*input_args)
            count = i + 1

        # Reload configs from disk since collect saved new configs
        self._tuned_configs = self._load_tuned_configs()
        print(
            f"[AOT collect_fn] Completed {count} shapes for {kernel_name}",
            file=sys.stderr,
        )

    def _run_measure_fn_workflow(self) -> None:
        """Run measurement on all inputs from measure_fn."""
        assert self._measure_fn is not None
        kernel_name = self.kernel.kernel.name
        all_configs = self._get_all_configs_for_kernel(kernel_name)

        if not all_configs:
            print(
                f"[AOT measure_fn] Warning: No configs found for {kernel_name}",
                file=sys.stderr,
            )
            return

        print(
            f"[AOT measure_fn] Starting measurement of {len(all_configs)} configs "
            f"for {kernel_name}",
            file=sys.stderr,
        )

        # A CSV's existence suppresses later measurement passes. Publish
        # only after all inputs have passed the target check, including
        # when a streaming callback fails after yielding valid inputs.
        pending: list[dict[str, Any]] = []
        count = 0
        for i, input_args in enumerate(self._measure_fn()):
            _check_training_target(_aot_device(input_args))
            print(
                f"[AOT measure_fn] Measuring shape {i + 1}...",
                file=sys.stderr,
            )
            count = i + 1
            spec_key = self.kernel.kernel.specialization_key(input_args)
            shape_key = replace(self._measurement_key, specialization_key=spec_key)
            shape_features = self._extract_shape_features(input_args)

            measured = ConfigSet()
            for stored in all_configs:
                try:
                    bound = self.kernel.kernel.bind(input_args)
                    config = self._measurement_candidate(bound, stored)
                    if config is None or config in measured:
                        continue
                    measured.add(config)
                    self._hold_to_exported_code(bound, input_args)
                    compiled = bound._unsearched_config(config)
                    with _searching_candidates():
                        fn = bound.compile_config(compiled)

                    from triton.testing import do_bench

                    timing = do_bench(lambda fn=fn, args=input_args: fn(*args))
                    assert isinstance(timing, float)

                    self._save_measurement(
                        kernel_name=kernel_name,
                        shape_key=shape_key,
                        config=config,
                        timing_ms=timing,
                        shape_features=shape_features,
                        pending=pending,
                    )
                except Exception as e:
                    log.debug(f"Failed to measure config {stored}: {e}")

        self._append_measurements(pending)
        print(
            f"[AOT measure_fn] Completed {count} shapes! "
            f"Results saved to {self._measurements_file}",
            file=sys.stderr,
        )

    def _maybe_run_input_fn_workflows(self) -> None:
        """Run collect_fn/measure_fn workflows if applicable."""
        # Check if input_fn workflow should run (only once per kernel)
        if getattr(self.kernel.kernel, "_aot_workflow_done", False):
            return
        # Mark done FIRST to prevent recursive calls when we invoke the kernel
        self.kernel.kernel._aot_workflow_done = True  # type: ignore[attr-defined]

        try:
            if self.mode == "collect" and self._collect_fn is not None:
                with outside_of_searches():
                    self._run_collect_fn_workflow()
                if self._measure_fn is not None:
                    # One-shot: run measure immediately after collect
                    self._run_measure_fn_workflow()

            elif self.mode == "measure" and self._measure_fn is not None:
                # Only run if measurements don't already exist (avoids duplicate work
                # when runner calls measure phase after one-shot collect already ran it)
                if not self._measurements_file.exists():
                    self._run_measure_fn_workflow()
        except BaseException:
            self.kernel.kernel._aot_workflow_done = False  # type: ignore[attr-defined]
            raise

    def autotune(self, *, skip_cache: bool = False) -> Config:
        """Perform autotuning based on current mode."""
        if is_search_off.get():
            # The workflows and the measure mode launch the kernel.
            return super().autotune(skip_cache=skip_cache)
        self._maybe_run_input_fn_workflows()

        if self.mode == "collect":
            # Collect mode: autotune this shape and save + return the config
            return super().autotune(skip_cache=skip_cache)

        if self.mode == "measure":
            # Measure mode: benchmark all known configs for this shape and return the best config
            results = self.measure_all_configs()
            if results:
                best_config, best_timing = min(results, key=operator.itemgetter(1))
                log.info(
                    f"AOT measure: Best config for {self.kernel.kernel.name} "
                    f"shape={self.shape_key.stable_hash()} timing={best_timing:.4f}ms"
                )
                # Collected tuning data: no search under the kernel's
                # overrides need have written it.
                return self.kernel._unsearched_config(best_config, report=True)
            # Fall through to regular autotuning if no configs available
            log.warning("No configs to measure, falling through to autotuner")

        # Use parent implementation for other modes
        # Note: super().autotune() internally calls self.put() before returning
        return super().autotune(skip_cache=skip_cache)


def _code_identity(
    code: types.CodeType,
) -> tuple[bytes, tuple[Any, ...], tuple[str, ...]]:
    """Semantic identity of a code object: bytecode + constants + referenced names."""
    return (code.co_code, code.co_consts, code.co_names)


def _serialize_value(val: object) -> object:
    """Serialize a single value to JSON-compatible format.

    Supports: None, bool, int, float, str, type, tuple, frozenset, set,
    torch.dtype, torch.device, list, dict, code, bytes, ellipsis, complex,
    the runtime's typed boolean, float and fragment specialization keys, and
    the key of a function argument's default that keys by its equality
    (``_EqualityKey``), as the type and the value.

    Of a default that holds something (``_DefaultNode``) the own key alone
    is written, which is what was written before: the nodes beside it
    follow the order in which the process reads a set, and this form
    outlives the process.
    """
    if val is None:
        return None
    if isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, _BoolValueKey):
        return {"__bool_value_key__": val.value}
    if isinstance(val, _FloatValueKey):
        return {"__float_value_key__": val.bits.hex()}
    if isinstance(val, _FragmentValueKey):
        return {
            "__fragment_value_key__": [
                _serialize_value(val.fragment_type),
                _serialize_value(val.fields),
            ]
        }
    if isinstance(val, _FragmentSetValueKey):
        return {"__fragment_set_value_key__": _serialize_value(val.entries)}
    if isinstance(val, _DefaultNode):
        # The default's own key, without the nodes of what it holds.
        return _serialize_value(val[0])
    if isinstance(val, _EqualityKey):
        # The pair of the type and the value that this key stands for, as
        # the key of such a default was written before.
        return _serialize_value((type(val.value), val.value))
    if isinstance(val, type):
        return {"__type__": f"{val.__module__}.{val.__qualname__}"}
    if isinstance(val, tuple):
        return {"__tuple__": [_serialize_value(v) for v in val]}
    if isinstance(val, frozenset):
        return {"__frozenset__": [_serialize_value(v) for v in sorted(val, key=str)]}
    if isinstance(val, set):
        return {"__set__": [_serialize_value(v) for v in sorted(val, key=str)]}
    if isinstance(val, torch.dtype):
        return {"__dtype__": str(val)}
    if isinstance(val, torch.device):
        return {"__device__": str(val)}
    if isinstance(val, list):
        return [_serialize_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _serialize_value(v) for k, v in val.items()}
    if isinstance(val, types.CodeType):
        return _serialize_value(_code_identity(val))
    if isinstance(val, bytes):
        return {"__bytes__": val.hex()}
    if isinstance(val, types.EllipsisType):
        return {"__ellipsis__": True}
    if isinstance(val, complex):
        return {"__complex__": [val.real, val.imag]}
    raise TypeError(f"Cannot serialize type: {type(val).__name__}")


def _deserialize_value(val: object) -> object:
    """Deserialize a JSON value back to Python object.

    Handles tagged dicts: __tuple__, __frozenset__, __set__, __dtype__, __device__,
    __type__, __bytes__, __ellipsis__, __complex__, and typed runtime keys.

    Note: __code__ is not turned back into a code object. This is fine because the AOT
    cache only compares specialization keys, it never calls the original function.
    """
    if isinstance(val, dict):
        if "__bool_value_key__" in val:
            return _BoolValueKey(val["__bool_value_key__"])
        if "__float_value_key__" in val:
            return _FloatValueKey(bytes.fromhex(val["__float_value_key__"]))
        if "__fragment_value_key__" in val:
            fragment_type, fields = val["__fragment_value_key__"]
            return _FragmentValueKey(
                cast("type[ConfigSpecFragment]", _deserialize_value(fragment_type)),
                cast("Hashable", _deserialize_value(fields)),
            )
        if "__fragment_set_value_key__" in val:
            return _FragmentSetValueKey(
                cast(
                    "frozenset[tuple[Hashable, int]]",
                    _deserialize_value(val["__fragment_set_value_key__"]),
                )
            )
        if "__tuple__" in val:
            return tuple(_deserialize_value(v) for v in val["__tuple__"])
        if "__frozenset__" in val:
            return frozenset(_deserialize_value(v) for v in val["__frozenset__"])
        if "__set__" in val:
            return {_deserialize_value(v) for v in val["__set__"]}
        if "__dtype__" in val:
            dtype_name = val["__dtype__"].replace("torch.", "")
            return getattr(torch, dtype_name)
        if "__device__" in val:
            return torch.device(val["__device__"])
        if "__type__" in val:
            return _import_type(val["__type__"])
        if "__bytes__" in val:
            return bytes.fromhex(val["__bytes__"])
        if "__ellipsis__" in val:
            return ...
        if "__complex__" in val:
            real, imag = _deserialize_tuple(val["__complex__"])
            return complex(real, imag)
        return {k: _deserialize_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_deserialize_value(v) for v in val]
    return val


def _import_type(type_name: str) -> type:
    """Import a type from its fully qualified name."""
    if type_name == "builtins.NoneType":
        # NoneType's qualified name has no matching builtins attribute. Do
        # not fall back to the unrelated torch.NoneType IR class.
        return type(None)
    parts = type_name.rsplit(".", 1)
    if len(parts) == 2:
        module_name, class_name = parts
        try:
            module = importlib.import_module(module_name)
            return getattr(module, class_name)
        except (ImportError, AttributeError):
            pass

    # Fallback: try common modules
    for module_name in ["builtins", "torch", "helion"]:
        try:
            module = importlib.import_module(module_name)
            if hasattr(module, type_name.split(".")[-1]):
                return getattr(module, type_name.split(".")[-1])
        except (ImportError, AttributeError):
            pass

    raise ValueError(f"Cannot import type: {type_name}")


def _serialize_tuple(t: tuple[Any, ...]) -> list[Any]:
    """Serialize a tuple to JSON-compatible list."""
    return [_serialize_value(item) for item in t]


def _deserialize_tuple(data: list[Any]) -> tuple[Any, ...]:
    """Deserialize a list back to tuple."""
    return tuple(_deserialize_value(item) for item in data)
