"""Explicitly selected, immutable Triton programs exported from native bindings.

Artifacts contain trusted executable Python. Their digest detects corruption,
not an untrusted author's intent. Loading never consults the original kernel.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version
import inspect
import json
import math
from pathlib import Path
import platform
import sys
import tempfile
import threading
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._inductor.codecache import PyCodeCache
from torch.overrides import _get_current_function_mode_stack
from torch.utils._device import DeviceContext
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

from .._compat import device_num_sm
from .._compat import get_device_name
from .._compat import target_device_capability
from .._utils import indexing_uses_tensor_descriptor
from ..autotuner.aot_compile import generate_standalone_file
from ..runtime.kernel import Kernel
from ._artifact_source import close_artifact_source

if TYPE_CHECKING:
    from collections.abc import Sequence
    import os
    from types import ModuleType

    from ..runtime.kernel import ConfigLike

_FORMAT = "helion.explicit-triton-program"
_VERSION = 3
_HEADER = "# Helion artifact: "


@dataclasses.dataclass(frozen=True)
class ArtifactCase:
    """One explicit input signature and configuration to compile into an artifact."""

    args: tuple[object, ...]
    config: ConfigLike
    kwargs: dict[str, object] = dataclasses.field(default_factory=dict)


def _check_execution_context() -> None:
    if (
        (
            torch._C._is_torch_function_mode_enabled()
            and any(
                type(mode) is not DeviceContext
                for mode in _get_current_function_mode_stack()
            )
        )
        or _get_current_dispatch_mode_stack()
        or torch.is_autocast_enabled("cpu")
        or torch.is_autocast_enabled("cuda")
    ):
        raise ValueError("Artifacts do not support custom Torch modes or autocast")


def _runtime_identity() -> dict[str, object]:
    try:
        triton_version = importlib.import_module("triton").__version__
    except ModuleNotFoundError as error:
        if error.name != "triton":
            raise
        triton_version = None
    else:
        if not isinstance(triton_version, str) or not triton_version:
            raise ValueError("Could not determine the Triton runtime version")
    return {
        "python": list(sys.version_info[:3]),
        "torch": torch.__version__,
        "triton": triton_version,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "system": platform.system(),
        "machine": platform.machine(),
        "default_dtype": str(torch.get_default_dtype()),
        "default_device": str(torch.get_default_device()),
    }


def _target_identity(device: torch.device) -> dict[str, object]:
    if device.type == "cpu":
        return {"device": str(device), "name": platform.machine()}
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Artifact target requires an available CUDA/ROCm device")
    capability = target_device_capability(device)
    return {
        "device": str(device),
        "name": get_device_name(device),
        "capability": None if capability is None else list(capability),
        "multiprocessors": device_num_sm(device),
    }


class _InputKey:
    """Collect tensor alias relationships in order of first occurrence."""

    def __init__(self) -> None:
        self.tensors: list[torch.Tensor] = []
        self.objects: dict[int, int] = {}
        self.storages: dict[int, int] = {}

    def value(
        self,
        value: object,
        *,
        allow_tensor: bool = True,
        seen: frozenset[int] = frozenset(),
    ) -> tuple[object, ...]:
        kind = type(value)
        if kind is torch.Tensor or kind is torch.nn.Parameter:
            if not allow_tensor:
                raise ValueError(
                    "Artifact defaults and dictionary keys cannot contain tensors"
                )
            tensor = cast("torch.Tensor", value)
            if (
                tensor.layout != torch.strided
                or tensor.is_quantized
                or tensor.requires_grad
                or tensor.is_conj()
                or tensor.is_neg()
            ):
                raise ValueError(
                    "Artifacts require strided inference tensors without conjugate or negative views"
                )
            storage = tensor.untyped_storage()
            index = len(self.tensors)
            self.tensors.append(tensor)
            return (
                "tensor",
                "parameter" if kind is torch.nn.Parameter else "tensor",
                str(tensor.dtype),
                str(tensor.device),
                tuple(tensor.shape),
                tensor.stride(),
                tensor.storage_offset(),
                storage.nbytes(),
                self.objects.setdefault(id(tensor), index),
                self.storages.setdefault(storage._cdata, index),
            )
        if value is None:
            return ("none",)
        if kind in (bool, int, str):
            return kind.__name__, value
        if kind is float:
            number = cast("float", value)
            if math.isnan(number):
                raise ValueError("Artifacts do not support NaN scalar values")
            return "float", number.hex()
        if isinstance(value, torch.dtype):
            return "dtype", str(value)
        if isinstance(value, torch.device):
            return "device", str(value)
        if kind in (tuple, list, dict):
            if id(value) in seen:
                raise ValueError("Artifact inputs cannot contain cyclic containers")
            seen = seen | {id(value)}
            if isinstance(value, dict):
                return "dict", tuple(
                    (
                        self.value(key, allow_tensor=False, seen=seen),
                        self.value(item, allow_tensor=allow_tensor, seen=seen),
                    )
                    for key, item in value.items()
                )
            return kind.__name__, tuple(
                self.value(item, allow_tensor=allow_tensor, seen=seen)
                for item in cast("Sequence[object]", value)
            )
        if isinstance(value, torch.Tensor):
            raise ValueError("Artifacts require ordinary Tensor or Parameter inputs")
        raise ValueError(f"Unsupported artifact input type {kind.__name__}")


def _legacy_input_key(spec: dict[str, object]) -> tuple[object, ...]:
    kind = spec["type"]
    if kind == "tensor":
        return (
            kind,
            spec["tensor_type"],
            spec["dtype"],
            spec["device"],
            tuple(cast("list[int]", spec["shape"])),
            tuple(cast("list[int]", spec["stride"])),
            spec["offset"],
            spec["storage_bytes"],
            spec["object_alias"],
            spec["storage_alias"],
        )
    if kind in ("tuple", "list"):
        return kind, tuple(
            _legacy_input_key(item)
            for item in cast("list[dict[str, object]]", spec["items"])
        )
    if kind == "dict":
        return kind, tuple(
            (_legacy_input_key(key), _legacy_input_key(value))
            for key, value in cast("list[list[dict[str, object]]]", spec["items"])
        )
    return (kind,) if kind == "none" else (kind, spec["value"])


def _freeze_json_lists(value: object) -> object:
    if isinstance(value, list):
        return tuple(_freeze_json_lists(item) for item in value)
    return value


def _literal_from_spec(spec: object) -> object:
    if not isinstance(spec, tuple) or not spec:
        raise ValueError("Invalid artifact default value")
    kind, *items = spec
    value = items[0] if len(items) == 1 else None
    if kind == "none":
        return None
    if kind in ("bool", "int", "str") and type(value).__name__ == kind:
        return value
    if kind == "float" and isinstance(value, str):
        number = float.fromhex(value)
        if math.isnan(number):
            raise ValueError("Artifacts do not support NaN scalar values")
        return number
    if kind == "device" and isinstance(value, str):
        return torch.device(value)
    if kind == "dtype" and isinstance(value, str) and value.startswith("torch."):
        dtype = vars(torch).get(value.removeprefix("torch."))
        if isinstance(dtype, torch.dtype):
            return dtype
    if kind in ("tuple", "list") and isinstance(value, tuple):
        values = [_literal_from_spec(item) for item in value]
        return tuple(values) if kind == "tuple" else values
    if kind == "dict" and isinstance(value, tuple):
        return {
            _literal_from_spec(key): _literal_from_spec(item) for key, item in value
        }
    raise ValueError("Invalid artifact default value")


def _signature_spec(signature: inspect.Signature) -> list[dict[str, object]]:
    result = []
    for parameter in signature.parameters.values():
        if parameter.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            raise ValueError("Artifacts require a fixed positional parameter signature")
        item: dict[str, object] = {"name": parameter.name, "kind": parameter.kind.name}
        if parameter.default is not inspect.Parameter.empty:
            item["default"] = _InputKey().value(parameter.default, allow_tensor=False)
        result.append(item)
    return result


def _signature_from_spec(spec: object, *, legacy: bool) -> inspect.Signature:
    if not isinstance(spec, list):
        raise ValueError("Invalid artifact signature")
    kinds = {
        "POSITIONAL_ONLY": inspect.Parameter.POSITIONAL_ONLY,
        "POSITIONAL_OR_KEYWORD": inspect.Parameter.POSITIONAL_OR_KEYWORD,
    }
    parameters = []
    for item in spec:
        if not isinstance(item, dict) or item.get("kind") not in kinds:
            raise ValueError("Invalid artifact parameter")
        default = inspect.Parameter.empty
        if "default" in item:
            encoded = item["default"]
            default = _literal_from_spec(
                _legacy_input_key(encoded) if legacy else _freeze_json_lists(encoded)
            )
        parameters.append(
            inspect.Parameter(item["name"], kinds[item["kind"]], default=default)
        )
    return inspect.Signature(parameters)


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def export_artifact(
    kernel: Kernel,
    cases: Sequence[ArtifactCase],
    path: str | os.PathLike[str],
) -> Path:
    """Compile explicit static cases and atomically write one trusted Python file.

    CPU examples support code generation and contract inspection. Triton
    artifacts require accelerator tensors for execution. Autotuning is never run.
    """
    _check_execution_context()
    if not isinstance(kernel, Kernel) or kernel.settings.backend != "triton":
        raise ValueError("Explicit artifacts currently support Triton kernels")
    if kernel.settings.distributed or kernel._declares_process_group:
        raise ValueError("Distributed kernels cannot be exported as artifacts")
    if not cases:
        raise ValueError("Artifact export requires at least one explicit case")
    destination = Path(path)
    if destination.suffix != ".py":
        raise ValueError("Artifact path must end in .py")
    signature = _signature_spec(kernel.signature)
    codes: list[str] = []
    input_keys: set[tuple[object, ...]] = set()
    contracts: list[dict[str, object]] = []
    for case in cases:
        if not isinstance(case, ArtifactCase) or case.config is None:
            raise ValueError("Every artifact case requires an explicit configuration")
        try:
            args = kernel.normalize_args(*case.args, **case.kwargs)
        except TypeError as error:
            raise ValueError(str(error)) from error
        key_builder = _InputKey()
        inputs = key_builder.value(args)
        tensors = key_builder.tensors
        if not tensors or len({tensor.device for tensor in tensors}) != 1:
            raise ValueError("Each artifact case requires tensors on one device")
        target = _target_identity(tensors[0].device)
        if inputs in input_keys:
            raise ValueError("Artifact cases have duplicate input contracts")
        native = Kernel(
            kernel.fn,
            configs=[case.config],
            settings=kernel.settings.copy(static_shapes=True, force_autotune=False),
        )
        bound = native.bind(args)
        config = bound._normalized_config_copy(case.config)
        if bound.env._is_distributed or bound.env.runtime_input_specializations:
            raise ValueError(
                "Artifact input semantics require unsupported runtime specialization"
            )
        if any(
            indexing_uses_tensor_descriptor(value)
            for value in (
                config.indexing,
                config.atomic_indexing,
                config.prefetch_indexing,
            )
        ):
            raise ValueError(
                "Tensor-descriptor indexing and prefetch are not supported by artifacts"
            )
        source = bound.to_code(config)
        if bound.env.runtime_input_specializations:
            raise ValueError(
                "Code generation introduced unsupported runtime specialization"
            )
        if _InputKey().value(args) != inputs:
            raise ValueError("Artifact inputs changed during export")
        codes.append(source)
        input_keys.add(inputs)
        contracts.append(
            {"inputs": inputs, "target": target, "config": json.loads(config.to_json())}
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".helion-artifact-", dir=destination.parent
    ) as temporary:
        temporary_dir = Path(temporary)
        standalone = generate_standalone_file(
            kernel.name, codes, "", temporary_dir, _variants_only=True
        )
        source = close_artifact_source(standalone.read_text(encoding="utf-8"))
        try:
            helion_version = version("helion")
        except PackageNotFoundError:
            helion_version = None
        manifest = _canonical_json(
            {
                "format": _FORMAT,
                "version": _VERSION,
                "helion_version": helion_version,
                "entrypoint": kernel.name,
                "signature": signature,
                "runtime": _runtime_identity(),
                "cases": contracts,
            }
        )
        content = f"{manifest}\n{source}"
        digest = hashlib.sha256(content.encode()).hexdigest()
        staged = temporary_dir / "artifact.py"
        with staged.open("x", encoding="utf-8") as output:
            output.write(f"{_HEADER}{digest} {content}")
        staged.replace(destination)
    return destination


class FrozenKernel:
    """An explicitly loaded program with an exact, inference-only input contract."""

    def __init__(
        self,
        source: str,
        signature: inspect.Signature,
        variants: dict[tuple[object, ...], tuple[str, bool]],
        runtime: dict[str, object],
    ) -> None:
        self.__signature__ = signature
        self._arity = len(signature.parameters)
        self._defaults = tuple(
            parameter.default
            for parameter in signature.parameters.values()
            if parameter.default is not inspect.Parameter.empty
        )
        self._required_arity = self._arity - len(self._defaults)
        self._variants = variants
        self._default_dtype = runtime["default_dtype"]
        self._default_device = runtime["default_device"]
        self._source = source
        self._module: ModuleType | None = None
        self._load_lock = threading.Lock()

    def __call__(self, *args: object, **kwargs: object) -> object:
        _check_execution_context()
        if self._default_dtype != str(torch.get_default_dtype()) or (
            self._default_device != str(torch.get_default_device())
        ):
            raise ValueError("Artifact tensor-factory defaults have changed")
        if kwargs or not self._required_arity <= len(args) <= self._arity:
            try:
                bound = self.__signature__.bind(*args, **kwargs)
            except TypeError as error:
                raise ValueError(str(error)) from error
            bound.apply_defaults()
            args = tuple(bound.arguments.values())
        elif len(args) < self._arity:
            args += self._defaults[len(args) - self._required_arity :]
        inputs = _InputKey().value(args)
        match = self._variants.get(inputs)
        if match is None:
            raise ValueError(
                "No artifact case matches the input metadata, values and alias relationships"
            )
        variant, cpu = match
        if cpu:
            raise ValueError(
                "Triton artifacts require accelerator tensors for execution"
            )
        module = self._module
        if module is None:
            with self._load_lock:
                if self._module is None:
                    self._module = PyCodeCache.load(self._source)
                module = self._module
        return getattr(module, variant)(*args)


def load_artifact(path: str | os.PathLike[str]) -> FrozenKernel:
    """Validate a trusted Python artifact before executing its generated code."""
    _check_execution_context()
    try:
        text = Path(path).read_text(encoding="utf-8")
        if not text.startswith(_HEADER):
            raise ValueError("Invalid artifact header")
        digest, separator, content = text.removeprefix(_HEADER).partition(" ")
        if not separator or digest != hashlib.sha256(content.encode()).hexdigest():
            raise ValueError("Artifact integrity check failed")
        manifest, _, source = content.partition("\n")
        payload = json.loads(manifest)
        if not isinstance(payload, dict):
            raise ValueError("Invalid artifact manifest")
        artifact_version = payload["version"]
        if (
            payload["format"] != _FORMAT
            or type(artifact_version) is not int
            or artifact_version not in (2, _VERSION)
        ):
            raise ValueError(
                f"Unsupported artifact format or version {artifact_version!r}; re-export the artifact"
            )
        legacy = artifact_version == 2
        producer = payload.get("helion_version")
        if producer is not None and (not isinstance(producer, str) or not producer):
            raise ValueError("Invalid artifact producer version")
        runtime = payload["runtime"]
        if runtime != _runtime_identity():
            raise ValueError(
                f"Artifact runtime identity is incompatible (producer Helion: {producer or 'unknown'})"
            )
        entrypoint = payload["entrypoint"]
        if (
            not source
            or not isinstance(entrypoint, str)
            or not entrypoint.isidentifier()
        ):
            raise ValueError("Invalid artifact program")
        signature = _signature_from_spec(payload["signature"], legacy=legacy)
        cases = payload["cases"]
        if not isinstance(cases, list) or not cases:
            raise ValueError("Invalid artifact input cases")
        variants: dict[tuple[object, ...], tuple[str, bool]] = {}
        for index, case in enumerate(cases):
            key = (
                _legacy_input_key(case["inputs"])
                if legacy
                else _freeze_json_lists(case["inputs"])
            )
            if not isinstance(key, tuple) or len(key) != 2 or key[0] != "tuple":
                raise ValueError("Invalid artifact input contract")
            if key in variants:
                raise ValueError("Duplicate artifact input contract")
            target = case["target"]
            device = torch.device(target["device"])
            if target != _target_identity(device):
                raise ValueError("Artifact target device is incompatible")
            variant = entrypoint if legacy else f"_{entrypoint}_c{index}"
            variants[key] = variant, device.type == "cpu"
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError("Invalid artifact file") from error
    return FrozenKernel(source, signature, variants, runtime)
