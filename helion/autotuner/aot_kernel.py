"""
AOT Kernel Decorator
====================

Provides a simplified decorator for creating kernels with AOT (Ahead-of-Time)
autotuning support. This decorator automatically configures the kernel for
heuristic-based config selection.

Usage:
    @helion.aot_kernel()
    def my_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ...

The key function is loaded from the generated heuristic file:
- key_<kernel>(*args): Generated key function using only features that matter
- Falls back to all shape features if no heuristic is available
"""

from __future__ import annotations

from collections.abc import Iterable
import functools
import hashlib
import os
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import ClassVar
from typing import Hashable
from typing import Literal
from typing import NamedTuple
from typing import Sequence
from typing import TypeVar
from typing import cast
from typing import overload

import torch

from .._argument_device import _canonicalize_argument_device
from ..runtime.kernel import _resolved_argument_device
from ..runtime.structural_policy import StructuralPolicyError
from .aot_structural_policy import load_policy_module
from .aot_structural_policy import model_configs

if TYPE_CHECKING:
    from pathlib import Path

    from ..runtime.cute.structural_policy import CuteStructuralPolicy
    from ..runtime.kernel import ConfigLike
    from ..runtime.kernel import Kernel
    from ..runtime.structural_policy import StructuralPolicy


_R = TypeVar("_R")

# Type alias for key functions
KeyFunction = Callable[..., Hashable]

# Type alias for input generator functions (collect_fn/measure_fn)
# Returns an iterable of argument tuples for the kernel
InputFn = Callable[[], Iterable[tuple[Any, ...]]]


def _get_dtype_category(dtype: torch.dtype) -> int:
    """Get numeric category for dtype."""
    if dtype == torch.bool:
        return 0
    if dtype in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    ):
        return 1
    if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return 2
    if dtype in (torch.complex64, torch.complex128):
        return 3
    return 4


def _flatten_key_value(value: object) -> list[int | float | str]:
    """
    Recursively flatten a key value into a list of primitives.

    Handles nested tuples, lists, and converts dtypes to their element size.
    """
    result: list[int | float | str] = []

    if isinstance(value, (tuple, list)):
        for item in value:
            result.extend(_flatten_key_value(item))
    elif isinstance(value, torch.dtype):
        # Convert dtype to element size (numeric)
        result.append(torch.tensor([], dtype=value).element_size())
    elif isinstance(value, (int, float, str)):
        result.append(value)
    elif value is None:
        pass  # Skip None values
    else:
        # Try to convert to string as fallback
        result.append(str(value))

    return result


def extract_key_features(key_value: object) -> dict[str, Any]:
    """
    Extract features from a user key function's output.

    Pytree flattens the key value and creates features named key_0, key_1, etc.

    Args:
        key_value: The output of a user's key function

    Returns:
        Dictionary of features: {key_0: val0, key_1: val1, ...}
    """
    flat = _flatten_key_value(key_value)
    return {f"key_{i}": v for i, v in enumerate(flat)}


# Type alias for batched specification
# List with one entry per argument:
# - For tensors: list with one entry per dimension (None=not batched, int=batch index)
# - For non-tensors: None
BatchedSpec = Sequence[Sequence[int | None] | None] | None


def extract_shape_features(
    args: Sequence[object],
    batched: BatchedSpec = None,
) -> dict[str, Any]:
    """
    Extract numeric shape features from kernel arguments.

    This is the single source of truth for feature extraction, used by both:
    - AOT heuristic training (in aot_cache.py)
    - Specialization key generation (here)

    Features extracted:
    - arg{i}_ndim: number of dimensions
    - arg{i}_dim{j}: size of each dimension (skipped for batched dimensions)
    - arg{i}_numel: total number of elements
    - arg{i}_dtype: dtype string
    - arg{i}_dtype_size: element size in bytes
    - arg{i}_dtype_cat: dtype category (int/float/etc)
    - arg{i}_scalar: scalar value for numeric args

    Args:
        args: Kernel arguments
        batched: Optional batch dimension specification. List with one entry per
            argument. For tensor args, a list with one entry per dimension where
            None means not batched and an integer means batched. For non-tensor
            args, None. Example for rms_norm(weight, input, eps):
            [[None], [0, None], None] means input's first dim is batched.
    """
    features: dict[str, Any] = {}

    for i, arg in enumerate(args):
        if isinstance(arg, torch.Tensor):
            features[f"arg{i}_ndim"] = arg.ndim

            # Get batch info for this argument
            arg_batched = batched[i] if batched and i < len(batched) else None

            # Check if any dimension is batched
            has_batched_dim = arg_batched is not None and any(
                b is not None for b in arg_batched
            )

            for j, size in enumerate(arg.shape):
                # Skip batched dimensions
                is_batched = (
                    arg_batched is not None
                    and j < len(arg_batched)
                    and arg_batched[j] is not None
                )
                if not is_batched:
                    features[f"arg{i}_dim{j}"] = int(size)

            # Skip numel if tensor has any batched dimensions (numel includes batch)
            if not has_batched_dim:
                features[f"arg{i}_numel"] = int(arg.numel())
            features[f"arg{i}_dtype"] = str(arg.dtype)
            features[f"arg{i}_dtype_size"] = arg.element_size()
            features[f"arg{i}_dtype_cat"] = _get_dtype_category(arg.dtype)
        elif isinstance(arg, (int, float)):
            features[f"arg{i}_scalar"] = arg

    return features


# Simple fallback key function using all shape features
def aot_key(*args: object, batched: BatchedSpec = None) -> Hashable:
    """
    Simple AOT key function that uses all shape features.

    This is a fallback when no heuristic is available.

    Args:
        *args: Kernel arguments
        batched: Optional batch dimension specification (see extract_shape_features)
    """
    features = extract_shape_features(args, batched=batched)
    return tuple(sorted(features.items()))


def _aot_device(args: Sequence[object]) -> torch.device | None:
    """Resolve accelerator ordinals as binding does. CPU renderers and
    TPU discovery use the hardware provider's default target."""
    if args and isinstance(args[0], torch.Tensor):
        device = args[0].device
        if device.index is not None:
            return device
        device = _canonicalize_argument_device(device)
    else:
        device = _resolved_argument_device(args)
    return device if device is not None and device.type in ("cuda", "xpu") else None


class _KeyModel(NamedTuple):
    key: KeyFunction | None = None
    snapshot: tuple[Path, bytes] | None = None
    target: tuple[str, str] | None = None

    @property
    def path(self) -> Path | None:
        return self.snapshot[0] if self.snapshot is not None else None


class HeuristicKeyFunction:
    """
    Key function that loads key_<kernel> from the heuristic file.

    In evaluate mode, loads the generated key function from the heuristic file.
    In other modes, falls back to using all shape features.

    Each target loads its key function on first use, in the mode of the
    kernel's first call, from the file its ``AOTAutotuneCache`` selects from:
    the lookup names the AOT data directory, as the cache's does. It is kept
    for this kernel and hardware even when the data directory or mode
    changes. Without a structural policy the object keeps the file as
    well, and its caches select from that device's file instead of
    looking up again (``AOTAutotuneCache._find_heuristic_file``): each
    binding's cache has the data directory of its own time, and a lookup
    under another directory would hand the kernel the configs of one
    heuristic beside the key of another.

    When a user_key is provided, the heuristic is trained on the flattened
    key output values, and this class composes the user key with the heuristic.
    """

    # Class-level cache: (kernel_source_file, kernel_name, heuristic file and digest)
    # -> key_fn or None
    _key_fn_cache: ClassVar[dict[tuple[str, ...], KeyFunction | None]] = {}

    def __init__(
        self,
        kernel_source_file: str,
        kernel_name: str,
        batched: BatchedSpec = None,
        user_key: KeyFunction | None = None,
    ) -> None:
        self.kernel_source_file = kernel_source_file
        self.kernel_name = kernel_name
        self.batched = batched
        self.user_key = user_key
        self.structural_policy: StructuralPolicy | None = None
        self._models: dict[torch.device | None, _KeyModel] = {}
        self._targets: dict[tuple[str, str], _KeyModel] = {}
        self._mode: str | None = None

    @property
    def heuristic_file(self) -> Path | None:
        """The first call's plain heuristic, for single-device inspection."""
        return next(iter(self._models.values()), _KeyModel()).path

    @property
    def _key_fn(self) -> KeyFunction | None:
        return next(iter(self._models.values()), _KeyModel()).key

    def _snapshot_for(self, device: torch.device | None) -> tuple[Path, bytes] | None:
        model = self._models.get(device)
        return model.snapshot if model is not None else None

    def _binding_target(self, args: Sequence[object]) -> tuple[str, str] | None:
        """The hardware of the key already evaluated for this binding."""
        if not self._models:
            return None
        model = self._models.get(_aot_device(args))
        return model.target if model is not None else None

    def _target_model(self, device: torch.device | None) -> _KeyModel:
        if device is None:
            return self._load_model(device)
        from .aot_cache import _hardware_for

        try:
            hardware = _hardware_for(device)
        except (RuntimeError, AssertionError):
            # Plain discovery can fall back to shape features, e.g. a
            # CUDA FakeTensor rendered on a host without that device.
            # A structural policy still requires its validated selector.
            if self.structural_policy is not None:
                raise
            return _KeyModel()
        target = (hardware.hardware_id, hardware.compute_capability)
        # Two ordinals of the same hardware can share a bound kernel.
        # Pin the same model even if the lookup directories changed.
        if target not in self._targets:
            model = self._load_model(device)._replace(target=target)
            self._targets.setdefault(target, model)
        return self._targets[target]

    def _load_model(self, device: torch.device | None) -> _KeyModel:
        if self.structural_policy is not None:
            return _KeyModel(self._load_policy_key_function(device))

        # Use shared heuristic file discovery
        try:
            from .aot_cache import find_heuristic_file
            from .aot_cache import get_aot_data_dir

            # With the data directory, as the kernel's cache looks up
            # (``AOTAutotuneCache._find_heuristic_file``): the key and the
            # config of a kernel are one file's.
            heuristic_path = find_heuristic_file(
                self.kernel_source_file,
                kernel_name=self.kernel_name,
                data_dir=get_aot_data_dir(),
                device=device,
            )

            if heuristic_path is not None:
                # A new kernel can see an edit at the same path. Keep the
                # bytes with the key so delayed selection sees its model.
                source = heuristic_path.read_bytes()
                cache_key = (
                    self.kernel_source_file,
                    self.kernel_name,
                    str(heuristic_path),
                    hashlib.sha256(source).hexdigest(),
                )
                if cache_key not in HeuristicKeyFunction._key_fn_cache:
                    # Executed from the file's bytes, as the cache executes
                    # the heuristic it selects from
                    # (``AOTAutotuneCache._load_heuristic_module``): bytecode
                    # Python keeps for the path may be of a file replaced,
                    # and the key would then be the old heuristic's beside a
                    # config of the new one.
                    module = load_policy_module(heuristic_path, source)
                    model_configs(module, self.kernel_name, None)

                    # Load the key_<kernel> function
                    HeuristicKeyFunction._key_fn_cache[cache_key] = getattr(
                        module, f"key_{self.kernel_name}", None
                    )
                return _KeyModel(
                    self._key_fn_cache[cache_key], (heuristic_path, source)
                )
        except StructuralPolicyError:
            raise
        except Exception:
            pass  # Silently fall back to full features

        return _KeyModel()

    def _load_policy_key_function(
        self, device: torch.device | None
    ) -> KeyFunction | None:
        """Validate a fixed-policy model before its key can influence binding."""
        from .aot_cache import find_heuristic_file
        from .aot_cache import get_aot_data_dir

        policy = self.structural_policy
        assert policy is not None
        path = find_heuristic_file(
            self.kernel_source_file,
            self.kernel_name,
            get_aot_data_dir(),
            policy=policy,
            device=device,
        )
        if path is None:
            return None
        source = path.read_bytes()
        cache_key = (
            self.kernel_source_file,
            self.kernel_name,
            policy.identity(),
            str(path.resolve()),
            hashlib.sha256(source).hexdigest(),
        )
        if cache_key not in self._key_fn_cache:
            module = load_policy_module(path, source)
            model_configs(module, self.kernel_name, policy)
            key_fn = vars(module).get(f"key_{self.kernel_name}")
            if not callable(key_fn):
                raise StructuralPolicyError("AOT model has no indexed key selector")
            self._key_fn_cache[cache_key] = key_fn
        return self._key_fn_cache[cache_key]

    def __call__(self, *args: object) -> Hashable:
        """Generate specialization key from arguments."""
        if self._mode is None:
            self._mode = os.environ.get("HELION_AOT_MODE", "evaluate").lower()
        heuristic_key_fn = None
        if self._mode in ("collect", "measure"):
            from .aot_cache import _check_training_target

            # Equal capabilities can reuse a binding without constructing
            # another cache. Check the target before the lookup as well.
            _check_training_target(_aot_device(args))
        elif self._mode == "evaluate":
            device = _aot_device(args)
            model = self._models.get(device)
            if model is None:
                # Publish the key and its source together. A cache selecting
                # for an earlier binding must still see that binding's file.
                model = self._target_model(device)
                # An unavailable device has no model identity to pin yet.
                if device is None or model.target is not None:
                    model = self._models.setdefault(device, model)
            heuristic_key_fn = model.key

        if self.user_key is not None:
            # User provided a key function
            user_key_value = self.user_key(*args)

            if heuristic_key_fn is not None:
                # Heuristic loaded - flatten user key and pass to heuristic
                flat_key = _flatten_key_value(user_key_value)
                return heuristic_key_fn(*flat_key)

            # No heuristic - use user key value directly as cache key
            return user_key_value

        if heuristic_key_fn is not None:
            # Use the heuristic's key function directly on args
            return heuristic_key_fn(*args)

        # Fallback: use all features
        return aot_key(*args, batched=self.batched)

    @classmethod
    def clear_cache(cls) -> None:
        """Clear the key function cache (useful for testing)."""
        cls._key_fn_cache.clear()


def make_aot_key(
    kernel_source_file: str,
    kernel_name: str,
    batched: BatchedSpec = None,
    user_key: KeyFunction | None = None,
) -> HeuristicKeyFunction:
    """
    Create an AOT key function for a specific kernel.

    Args:
        kernel_source_file: Path to the kernel's source file
        kernel_name: Name of the kernel function
        batched: Optional batch dimension specification (see extract_shape_features)
        user_key: Optional user-provided key function. If provided, the heuristic
            will be trained on the flattened output of this function.

    Returns:
        A callable that generates specialization keys from kernel arguments
    """
    return HeuristicKeyFunction(
        kernel_source_file, kernel_name, batched=batched, user_key=user_key
    )


class _AOTKernelDecorator:
    """Protocol for the aot_kernel decorator when called without arguments."""

    def __call__(self, fn: Callable[..., _R]) -> Kernel[_R]: ...


@overload
def aot_kernel(
    fn: Callable[..., _R],
    *,
    config: ConfigLike | None = None,
    configs: list[ConfigLike] | None = None,
    batched: BatchedSpec = None,
    collect_fn: InputFn | None = None,
    measure_fn: InputFn | None = None,
    cute_structural_policy: CuteStructuralPolicy | Literal["auto"] | None = None,
    **settings: object,
) -> Kernel[_R]: ...


@overload
def aot_kernel(
    fn: None = None,
    *,
    config: ConfigLike | None = None,
    configs: list[ConfigLike] | None = None,
    batched: BatchedSpec = None,
    collect_fn: InputFn | None = None,
    measure_fn: InputFn | None = None,
    cute_structural_policy: CuteStructuralPolicy | Literal["auto"] | None = None,
    **settings: object,
) -> _AOTKernelDecorator: ...


def aot_kernel(
    fn: Callable[..., _R] | None = None,
    *,
    config: ConfigLike | None = None,
    configs: list[ConfigLike] | None = None,
    batched: BatchedSpec = None,
    collect_fn: InputFn | None = None,
    measure_fn: InputFn | None = None,
    cute_structural_policy: CuteStructuralPolicy | Literal["auto"] | None = None,
    **settings: object,
) -> Kernel[_R] | _AOTKernelDecorator:
    """
    Decorator to create a Kernel with AOT (Ahead-of-Time) autotuning support.

    This decorator configures the kernel for heuristic-based config selection,
    allowing per-shape configs to be selected at runtime using pre-generated
    decision trees.

    Key features:
    - Automatically uses AOTAutotuneCache for heuristic support
    - Dynamic specialization key that adapts to available heuristics
    - In evaluate mode: uses only features the heuristic needs (minimal keys)
    - In collect/measure modes: uses all features (full coverage)
    - Optional collect_fn/measure_fn to specify inputs for collect/measure phases

    The AOT workflow is:
    1. Run benchmarks with HELION_AOT_MODE=collect to tune each shape
    2. Run with HELION_AOT_MODE=measure to measure all configs across shapes
    3. Generate heuristics: python -m helion.autotuner.aot_runner --generate
    4. Deploy with HELION_AOT_MODE=evaluate (default) to use heuristics

    Using collect_fn and measure_fn:
    - If collect_fn is set: in collect mode, only collect_fn() inputs are autotuned
    - If measure_fn is set: in measure mode, only measure_fn() inputs are measured
    - If both are set in collect mode (one-shot): autotune collect_fn inputs,
      then measure all discovered configs across measure_fn inputs

    Args:
        fn: The function to be wrapped by the Kernel. If None, a decorator is returned.
        config: A single configuration to use for the kernel (optional).
        configs: A list of configurations to use for the kernel (optional).
        batched: Optional batch dimension specification. A list with one entry per
            argument. For tensor args, a list with one entry per dimension where
            None means not batched and an integer means batched. For non-tensor
            args, None. Example for rms_norm(weight, input, eps):
            [[None], [0, None], None] means input's first dim is batched.
            Batched dimensions are excluded from the heuristic key.
        collect_fn: Optional function that returns input tuples for autotuning.
            Each tuple contains arguments for one kernel invocation.
            Used to define which shapes to autotune during the collect phase.
        measure_fn: Optional function that returns input tuples for measurement.
            If set, only these inputs are used for the measure phase.
        cute_structural_policy: None (the default) preserves the legacy AOT
            workflow. "auto" selects a fresh policy-partitioned workflow while
            honoring explicit settings and recorded configs. Pass the same
            request and settings through collection, measurement, training,
            evaluation, and export.
        **settings: Additional settings for the Kernel.

    Returns:
        Kernel: A Kernel object configured for AOT autotuning.

    Example:
        @helion.aot_kernel()
        def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.shape
            _, n = b.shape
            out = torch.empty((m, n), dtype=a.dtype, device=a.device)
            for tile in hl.tile(m, n):
                acc = hl.zeros([tile[0], tile[1]], dtype=torch.float32)
                for k_tile in hl.tile(k):
                    acc += a[tile[0], k_tile].to(torch.float32) @ b[k_tile, tile[1]].to(torch.float32)
                out[tile] = acc.to(out.dtype)
            return out

        # The kernel will automatically use heuristics when available
        result = matmul(x, y)

        # Example with batched dimension:
        @helion.aot_kernel(batched=[[0, None], None])
        def rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
            # x has shape (batch, hidden), first dim is batched
            ...

        # Example with collect_fn and measure_fn:
        def my_collect_inputs():
            return [(torch.randn(1024, size, device="cuda"), 1e-5)
                    for size in [512, 1024, 2048, 4096]]

        def my_measure_inputs():
            return [(torch.randn(1024, size, device="cuda"), 1e-5)
                    for size in range(128, 4096, 128)]

        @helion.aot_kernel(
            batched=[[0, None], None],
            collect_fn=my_collect_inputs,
            measure_fn=my_measure_inputs,
        )
        def my_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
            ...

        # Example with custom key function - see examples/aot_example.py for
        # matmul_custom_key which demonstrates using key= to control which
        # features the heuristic uses. Key output is pytree-flattened:
        # (1024, 512, 256, 2) -> {key_0: 1024, key_1: 512, key_2: 256, key_3: 2}
    """
    from ..runtime.kernel import kernel

    # Set AOT-specific defaults
    settings.setdefault("autotune_cache", "AOTAutotuneCache")
    settings.setdefault("static_shapes", False)

    # Check if user provided their own key
    user_key: KeyFunction | None = cast("KeyFunction | None", settings.pop("key", None))

    if fn is None:
        # Called as @aot_kernel() - return a decorator
        return cast(
            "_AOTKernelDecorator",
            functools.partial(
                aot_kernel,
                config=config,
                configs=configs,
                batched=batched,
                collect_fn=collect_fn,
                measure_fn=measure_fn,
                cute_structural_policy=cute_structural_policy,
                key=user_key,
                **settings,
            ),
        )

    # Get kernel source file and name for heuristic-aware key
    kernel_source_file = fn.__code__.co_filename
    kernel_name = fn.__name__

    # Create the key function
    key_fn = make_aot_key(
        kernel_source_file, kernel_name, batched=batched, user_key=user_key
    )

    k = kernel(
        fn,
        config=config,
        configs=configs,
        key=key_fn,
        cute_structural_policy=cute_structural_policy,
        **settings,
    )

    # Kernel construction has resolved origins, config envelopes and seeds once.
    # Its key must use that same policy before the first specialization/binding.
    key_fn.structural_policy = k.cute_structural_policy

    # Store collect_fn/measure_fn on the Kernel object for AOTAutotuneCache to access
    # This avoids global state and keeps the functions scoped to this specific kernel
    k._aot_collect_fn = collect_fn  # type: ignore[attr-defined]
    k._aot_measure_fn = measure_fn  # type: ignore[attr-defined]

    # Store user key function for AOTAutotuneCache to extract features from
    k._aot_user_key = user_key  # type: ignore[attr-defined]

    return k
