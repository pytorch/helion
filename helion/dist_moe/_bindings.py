"""The stored bindings of Dist-MoE's Helion kernels, and what an entry does
with them.

A binding is one autotune problem of a kernel of
``helion.dist_moe.kernels``: the kernel, the settings it was compiled
with, and the layout of every argument (``signature``).  ``bindings/<module>.json``
holds the layouts captured from Dist-MoE's benchmark cells on a GB300 and
the current preset for each binding. A table records the following fields.

- ``kernel`` names an entry in the table's ``kernels`` object. ``settings``
  and ``config`` are indices into the corresponding lists.
- ``storages``: the bytes of every argument storage and its address modulo a
  page; ``tensors``: dtype, shape, strides, storage offset and storage of every
  tensor argument, and the values of the small integer tensors a kernel reads
  its layout from (``values``; a slot that held a device address is zero and
  listed under ``pointers``);
- ``args``: the arguments in order: a tensor by index, a scalar by value, a
  device address by the bytes of the allocation behind it;
- ``cell`` and ``regime`` identify the original benchmark cell and its cache
  regime. A later preset update retains both.

``signature`` reads the same facts from the arguments of a call, so a lookup
finds the binding of a call without its contents (``Table.find``).
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeVar

import torch

import helion
from helion._compiler.tensor_utils import exact_tensor
from helion._hardware import get_hardware_info
from helion.autotuner.aot_structural_policy import load_policy_module
from helion.language.constexpr import ConstExpr
from helion.runtime.kernel import Kernel
from helion.runtime.ref_mode import RefMode
from helion.runtime.ref_mode import is_ref_mode_enabled

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from types import ModuleType

# The wheel installs these assets next to this module.
TABLES = Path(__file__).with_name("bindings")
if not TABLES.is_dir():
    # In a checkout the same files live beside the pretuned benchmark entry.
    TABLES = (
        Path(__file__).resolve().parents[2]
        / "pretuned_kernels"
        / "dist_moe"
        / "bindings"
    )
    if not TABLES.is_dir():
        raise FileNotFoundError(f"Missing Dist-MoE preset tables: {TABLES}")
MODULES = tuple(sorted(path.stem for path in TABLES.glob("helion_*.json")))
# An integer argument at or beyond this is a device address: a binding keeps
# its residue, not its value.
_WIDE_INT = 1 << 32
# The residue of an address that a binding depends on.
_RESIDUE = 256


@dataclasses.dataclass(frozen=True, eq=False)
class Binding:
    """One stored binding (a row of ``bindings/<module>.json``)."""

    module: str
    kernel: str
    binding: str
    cell: str
    regime: str
    settings: dict[str, Any]
    config: dict[str, Any]
    source_sha256: str
    storages: tuple[dict[str, int], ...]
    tensors: tuple[dict[str, Any] | None, ...]
    args: tuple[dict[str, Any], ...]

    @property
    def name(self) -> str:
        """Qualified kernel name used by preset lookup."""
        return f"{self.module}.{self.kernel}"

    @property
    def nbytes(self) -> int:
        """Bytes needed to reconstruct the captured arguments."""
        return sum(row["nbytes"] for row in self.storages) + sum(
            node["nbytes"] for node in self.args if node["t"] == "address"
        )

    @property
    def has_pointers(self) -> bool:
        """Whether any captured integer tensor contains device-address slots."""
        return any(row is not None and "pointers" in row for row in self.tensors)

    @functools.cached_property
    def signature(self) -> tuple[object, ...]:
        """Argument signature reconstructed from the stored layout."""
        seen: list[tuple[object, int, int]] = []
        return tuple(self._row(node, seen) for node in self.args)

    def _row(
        self, node: dict[str, Any], seen: list[tuple[object, int, int]]
    ) -> tuple[object, ...]:
        kind = node["t"]
        if kind == "constexpr":
            return self._row(node["v"], seen)
        if kind == "tensor":
            row = self.tensors[node["id"]]
            assert row is not None
            dtype = getattr(torch, row["dtype"])
            start = self.storages[row["storage"]]["residue"] + (
                row["offset"] * dtype.itemsize
            )
            return _tensor_row(
                seen,
                dtype,
                tuple(row["shape"]),
                tuple(row["strides"]),
                start,
                row["storage"],
                row["offset"] == 0,
            )
        if kind == "address":
            return ("address", (node["residue"] + node["offset"]) % _RESIDUE)
        if kind == "none":
            return ("none",)
        if kind == "float":
            return ("float", node["v"])
        assert kind in ("bool", "int"), kind
        return (kind, node["v"])


def _tensor_row(
    seen: list[tuple[object, int, int]],
    dtype: torch.dtype,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    start: int,
    storage: object,
    starts_storage: bool,
) -> tuple[object, ...]:
    """A tensor argument's row of a signature.  ``seen`` holds the storage and
    the byte window of every earlier tensor of the call."""
    extent = 0
    if all(shape):
        reach = sum((n - 1) * s for n, s in zip(shape, strides, strict=True))
        extent = dtype.itemsize * (1 + reach)
    if not extent:
        storage = None
    shared = [
        i for i, row in enumerate(seen) if storage is not None and row[0] == storage
    ]
    overlaps = tuple(
        i for i in shared if seen[i][1] < start + extent and start < seen[i][2]
    )
    seen.append((storage, start, start + extent))
    return (
        "tensor",
        str(dtype),
        shape,
        strides,
        start % _RESIDUE,
        starts_storage,
        shared[0] if shared else None,
        overlaps,
    )


def signature(args: Sequence[object]) -> tuple[object, ...] | None:
    """What a binding depends on in the arguments of a call: per tensor its
    dtype, shape, strides, address modulo 256, whether it starts its storage,
    and the earlier tensors that share its storage or overlap it; a scalar by
    value; an integer of 2**32 or more (a device address) by its residue
    modulo 256. Unsupported arguments and mixed-device calls return None."""
    seen: list[tuple[object, int, int]] = []
    rows: list[tuple[object, ...]] = []
    storage_spans: list[tuple[int, int]] = []
    device = None
    for value in args:
        if isinstance(value, ConstExpr):
            value = value.value
            if isinstance(value, torch.Tensor):
                return None
        if isinstance(value, torch.Tensor):
            if (
                not exact_tensor(value)
                or value.layout != torch.strided
                or value.is_nested
                or value.device.type == "meta"
                or value.is_neg()
                or value.is_conj()
                or (device is not None and device != value.device)
            ):
                return None
            device = value.device
            try:
                storage = value.untyped_storage()
                # Reading a mutable pointer would materialize a copy-on-write input.
                if torch._C._is_cow_tensor(value):
                    return None
                base = storage.data_ptr()
                end = base + storage.nbytes()
                address = value.data_ptr()
            except RuntimeError:
                # Transforms such as vmap can wrap a Tensor without storage.
                return None
            if end > base:
                # The table records distinct storage allocations as disjoint.
                # CuTe checks their entire backing spans, including unused bytes.
                if any(
                    other != base and other < end and base < stop
                    for other, stop in storage_spans
                ):
                    return None
                storage_spans.append((base, end))
            rows.append(
                _tensor_row(
                    seen,
                    value.dtype,
                    tuple(value.shape),
                    tuple(value.stride()),
                    address,
                    base,
                    bool(value.storage_offset() == 0),
                )
            )
        elif value is None:
            rows.append(("none",))
        elif type(value) is bool:
            rows.append(("bool", value))
        elif type(value) is int:
            if -_WIDE_INT < value < _WIDE_INT:
                rows.append(("int", value))
            else:
                rows.append(("address", value % _RESIDUE))
        elif type(value) is float:
            rows.append(("float", value.hex()))
        else:
            return None
    return tuple(rows)


@functools.cache
def load(module: str) -> tuple[Binding, ...]:
    """The stored bindings of one kernel module."""
    table = json.loads((TABLES / f"{module}.json").read_text())
    return tuple(
        Binding(
            module=module,
            kernel=row["kernel"],
            binding=row["binding"],
            cell=row["cell"],
            regime=row["regime"],
            settings=table["settings"][row["settings"]],
            config=table["configs"][row["config"]],
            source_sha256=table["kernels"][row["kernel"]],
            storages=tuple(row["storages"]),
            tensors=tuple(row["tensors"]),
            args=tuple(row["args"]),
        )
        for row in table["bindings"]
    )


def bindings() -> Iterator[Binding]:
    """Every stored binding, by module and kernel."""
    for module in MODULES:
        yield from load(module)


class Table:
    """The stored bindings behind one heuristic file."""

    def __init__(self) -> None:
        self.rows = tuple(bindings())
        self._by_call = {(row.name, row.signature): row for row in self.rows}
        assert len(self._by_call) == len(self.rows)

    def find(self, kernel: str, *args: object) -> Binding | None:
        """The stored binding of a call of ``kernel`` (``<module>.<kernel>``)
        with the complete positional arguments ``args``, or None."""
        layout = signature(args)
        return None if layout is None else self._by_call.get((kernel, layout))

    def config(self, kernel: str, *args: object) -> dict[str, object] | None:
        """The stored config of a call of ``kernel``, or None."""
        binding = self.find(kernel, *args)
        return None if binding is None else copy.deepcopy(binding.config)


def function(module: str, kernel: str) -> Callable[..., object]:
    """The kernel's function in ``helion.dist_moe.kernels``."""
    attr = getattr(importlib.import_module(f".kernels.{module}", __package__), kernel)
    return attr.fn if isinstance(attr, Kernel) else attr


@functools.cache
def _kernel(
    module: str, kernel: str, source_sha256: str, settings: str, config: str
) -> Kernel:
    fn = function(module, kernel)
    source = textwrap.dedent(inspect.getsource(fn))
    if hashlib.sha256(source.encode()).hexdigest() != source_sha256:
        raise RuntimeError(
            f"{module}.{kernel} is not the function its stored configs were selected "
            "for; the Dist-MoE binding tables need new searches"
        )
    values = json.loads(settings)
    values["ref_mode"] = RefMode(values["ref_mode"])
    return helion.kernel(fn, config=helion.Config(**json.loads(config)), **values)


def kernel_of(binding: Binding) -> Kernel:
    """Return the kernel configured with this binding's measured settings and preset."""
    return _kernel(
        binding.module,
        binding.kernel,
        binding.source_sha256,
        json.dumps(binding.settings, sort_keys=True),
        json.dumps(binding.config, sort_keys=True),
    )


@functools.cache
def sm103_table() -> Table:
    """Load the shared GB300 preset index on first use."""
    return Table()


@functools.cache
def _load_heuristic(path: Path) -> ModuleType:
    return load_policy_module(path, path.read_bytes())


def heuristic(device: torch.device, directory: Path) -> ModuleType | None:
    """Load this device's exact architecture entry from the preset directory."""
    if device.type != "cuda":
        return None
    hw = get_hardware_info(device)
    path = (
        directory / f"_helion_aot_dist_moe_{hw.device_kind}_{hw.compute_capability}.py"
    )
    return _load_heuristic(path) if path.is_file() else None


def find_pretuned_kernel(
    name: str, args: Sequence[object], directory: Path
) -> Kernel | None:
    """Select a configured kernel using the architecture entry next to its tables."""
    tensor = next((arg for arg in args if isinstance(arg, torch.Tensor)), None)
    if tensor is None or not exact_tensor(tensor):
        return None
    module = heuristic(tensor.device, directory)
    if module is None:
        return None
    binding = module.binding_dist_moe(name, *args)
    return None if binding is None else kernel_of(binding)


_Result = TypeVar("_Result")


def run_kernel(kernel: Kernel[_Result], *args: object, **kwargs: object) -> _Result:
    """Launch a Dist-MoE kernel with a matching preset or its usual configuration.

    Presets match the device, tensor layouts, alignment, aliasing and scalar
    arguments. A match uses both the saved compiler settings and config.
    """
    if is_ref_mode_enabled(kernel.settings):
        return kernel(*args, **kwargs)
    fn = kernel.fn
    values = kernel.normalize_args(*args, **kwargs)
    name = f"{fn.__module__.rsplit('.', 1)[-1]}.{fn.__name__}"
    selected = find_pretuned_kernel(name, values, TABLES.parent)
    if selected is not None and selected.fn is fn:
        return selected(*values)
    return kernel(*values)
