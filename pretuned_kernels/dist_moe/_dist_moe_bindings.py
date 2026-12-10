"""The stored bindings of Dist-MoE's Helion kernels, and what an entry does
with them.

A binding is one autotune problem of a kernel of
``benchmarks/cute/dist_moe/kernels``: the kernel, the settings it was compiled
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
finds the binding of a call without its contents (``Table.find``);
``Arguments`` makes arguments with a binding's layout on a device, zero but
for the stored integers.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import hashlib
import importlib
import inspect
from itertools import starmap
import json
import mmap
from pathlib import Path
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

import numpy
import torch

import helion
from helion.language.constexpr import ConstExpr
from helion.runtime.kernel import Kernel
from helion.runtime.ref_mode import RefMode

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

PACKAGE = "benchmarks.cute.dist_moe.kernels"
TABLES = Path(__file__).with_name("bindings")
MODULES = tuple(sorted(path.stem for path in TABLES.glob("helion_*.json")))
PAGE = 4096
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
        """``<module>.<kernel>``, the name references are registered under."""
        return f"{self.module}.{self.kernel}"

    @property
    def nbytes(self) -> int:
        """The bytes ``Arguments`` allocates for the arguments."""
        return sum(row["nbytes"] for row in self.storages) + sum(
            node["nbytes"] for node in self.args if node["t"] == "address"
        )

    @property
    def has_pointers(self) -> bool:
        """Whether an integer tensor of the binding held device addresses:
        ``Arguments`` leaves those slots zero, and a kernel must not be launched
        before they point at memory."""
        return any(row is not None and "pointers" in row for row in self.tensors)

    @functools.cached_property
    def signature(self) -> tuple[object, ...]:
        """``signature`` of what ``Arguments`` makes, from the table."""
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


def signature(args: Sequence[object]) -> tuple[object, ...]:
    """What a binding depends on in the arguments of a call: per tensor its
    dtype, shape, strides, address modulo 256, whether it starts its storage,
    and the earlier tensors that share its storage or overlap it; a scalar by
    value; an integer of 2**32 or more (a device address) by its residue
    modulo 256.  Not the contents of a tensor, nor the device."""
    seen: list[tuple[object, int, int]] = []
    rows: list[tuple[object, ...]] = []
    for value in args:
        if isinstance(value, ConstExpr):
            value = value.value
        if isinstance(value, torch.Tensor):
            rows.append(
                _tensor_row(
                    seen,
                    value.dtype,
                    tuple(value.shape),
                    tuple(value.stride()),
                    value.data_ptr(),
                    value.untyped_storage().data_ptr() if value.numel() else None,
                    value.storage_offset() == 0,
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
            raise TypeError(
                f"no binding for an argument of type {type(value).__name__}"
            )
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
        return self._by_call.get((kernel, signature(args)))

    def config(self, kernel: str, *args: object) -> dict[str, object] | None:
        """The stored config of a call of ``kernel``, or None."""
        binding = self.find(kernel, *args)
        return None if binding is None else copy.deepcopy(binding.config)


def function(module: str, kernel: str) -> Callable[..., object]:
    """The kernel's function in ``benchmarks/cute/dist_moe/kernels``."""
    attr = getattr(importlib.import_module(f"{PACKAGE}.{module}"), kernel)
    return attr.fn if isinstance(attr, Kernel) else attr


@functools.cache
def _kernel(module: str, kernel: str, settings: str, config: str) -> Kernel:
    fn = function(module, kernel)
    values = json.loads(settings)
    values["ref_mode"] = RefMode(values["ref_mode"])
    return helion.kernel(fn, config=helion.Config(**json.loads(config)), **values)


def kernel_of(binding: Binding) -> Kernel:
    """The binding's kernel: its function compiled with the binding's settings
    and stored config.  The function's text is part of the binding: a config
    was selected for one program, and an edited function is another."""
    source = textwrap.dedent(
        inspect.getsource(function(binding.module, binding.kernel))
    )
    if hashlib.sha256(source.encode()).hexdigest() != binding.source_sha256:
        raise RuntimeError(
            f"{binding.name} is not the function its stored configs were selected "
            "for; the tables under pretuned_kernels/dist_moe/bindings need new "
            "searches"
        )
    return _kernel(
        binding.module,
        binding.kernel,
        json.dumps(binding.settings, sort_keys=True),
        json.dumps(binding.config, sort_keys=True),
    )


class _Bytes:
    """Device memory at an address, for ``torch.as_tensor``: a storage that
    does not start where the allocator's block does."""

    def __init__(self, owner: torch.Tensor, start: int, nbytes: int) -> None:
        self.owner = owner
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (owner.data_ptr() + start, False),
            "version": 2,
        }


def _room(nbytes: int, residue: int, device: torch.device) -> torch.Tensor:
    """``nbytes`` zero bytes on ``device`` in a storage of their own that
    starts at an address of the residue: modulo a page on the CPU (untouched
    pages stay unallocated), modulo 256 on a GPU (the allocator's blocks start
    on multiples of 512, so a page residue is not to be had there)."""
    if device.type == "cpu":
        # An anonymous mapping, not the heap: the heap of a Python that is no
        # position-independent executable lies below 2**32, where an address
        # argument would read as a plain integer.
        room = numpy.frombuffer(mmap.mmap(-1, nbytes + PAGE), dtype=numpy.uint8)
        start = (residue - room.ctypes.data) % PAGE
        return torch.from_numpy(room[start : start + nbytes])
    block = torch.zeros(nbytes + _RESIDUE, dtype=torch.uint8, device=device)
    start = (residue - block.data_ptr()) % _RESIDUE
    # Never a slice of the block: its storage would be the block's, 256 bytes
    # longer than the binding's.
    room = torch.as_tensor(_Bytes(block, start, nbytes), device=device)
    assert room.data_ptr() == block.data_ptr() + start
    return room


class Arguments:
    """The arguments of one binding on a device.

    ``values`` are the positional arguments, ``names`` the kernel's parameter
    names, and ``arguments[name]`` one of them.  ``storages`` are the bytes of
    the tensor storages, and ``regions[name]`` the bytes behind the address
    argument ``name``.  ``extra`` is for what a reference's ``fill`` allocates
    besides (the memory a pointer table names): it keeps the tensors alive and
    the check compares them.
    """

    def __init__(self, binding: Binding, device: torch.device | str) -> None:
        device = torch.device(device)
        self.binding = binding
        self.device = device
        self.storages = [
            _room(row["nbytes"], row["residue"], device) for row in binding.storages
        ]
        for room, row in zip(self.storages, binding.storages, strict=True):
            assert room.untyped_storage().nbytes() == row["nbytes"], binding.name
        self.tensors: list[torch.Tensor | None] = []
        for row in binding.tensors:
            if row is None:
                self.tensors.append(None)
                continue
            dtype = getattr(torch, row["dtype"])
            tensor = torch.empty(0, dtype=dtype, device=device).set_(
                self.storages[row["storage"]].untyped_storage(),
                row["offset"],
                row["shape"],
                row["strides"],
            )
            if "values" in row:
                tensor.copy_(
                    torch.tensor(row["values"], dtype=dtype).reshape(row["shape"])
                )
            self.tensors.append(tensor)
        fn = function(binding.module, binding.kernel)
        self.names = tuple(inspect.signature(fn).parameters)[: len(binding.args)]
        self.regions: dict[str, torch.Tensor] = {}
        self.extra: dict[str, torch.Tensor] = {}
        self.values = tuple(
            starmap(self._value, zip(self.names, binding.args, strict=True))
        )
        assert signature(self.values) == binding.signature, binding.name

    def _value(self, name: str, node: dict[str, Any]) -> object:
        kind = node["t"]
        if kind == "tensor":
            return self.tensors[node["id"]]
        if kind == "none":
            return None
        if kind in ("bool", "int"):
            return node["v"]
        if kind == "float":
            return float.fromhex(node["v"])
        if kind == "constexpr":
            return ConstExpr(self._value(name, node["v"]))
        assert kind == "address", kind
        region = _room(node["nbytes"], node["residue"], self.device)
        self.regions[name] = region
        return region.data_ptr() + node["offset"]

    def __getitem__(self, name: str) -> Any:  # noqa: ANN401
        return self.values[self.names.index(name)]

    def holds_pointers(self, name: str) -> bool:
        """Whether the argument ``name`` is a tensor of device addresses (it
        differs between two builds of one binding)."""
        node = self.binding.args[self.names.index(name)]
        while node["t"] == "constexpr":
            node = node["v"]
        if node["t"] != "tensor":
            return False
        row = self.binding.tensors[node["id"]]
        return row is not None and "pointers" in row


class Reference:
    """One kernel's inputs and its eager PyTorch program.

    ``Arguments`` makes a binding's arguments zero but for the stored integers
    (row offsets, counts, capacities).  ``fill`` writes the rest, in place and
    as a function of ``seed`` alone: operands, and every index, route or
    pointer the kernel reads, valid for the binding's shapes and its stored
    integers (a kernel does not check them: an index out of range is a read
    or a write out of bounds on the device).  ``eager`` returns the eager
    PyTorch program as a call without arguments that does to the arguments
    what the kernel does (the same tensors written in place, the same result
    returned); what it reads on the host, it reads before it returns the
    call, so that the call can be captured in a CUDA graph.

    ``tolerance`` names the float tensors (an argument's name, an ``extra``
    tensor's, a view's, or ``"result"``) that are compared with ``(rtol,
    atol)``; everything else the kernel and the program leave must be equal
    bit for bit.  The bytes behind an address or a pointer have no dtype:
    a reference names such memory in ``viewed`` and returns the typed fields
    the kernel reads and writes there from ``views``.  The fields are
    compared as tensors, and the bytes outside them bit for bit.
    """

    #: ``<module>.<kernel>``
    kernel: str
    tolerance: ClassVar[dict[str, tuple[float, float]]] = {}
    #: Whether ``fill`` writes the binding's pointer slots.
    writes_pointers = False
    #: Regions and ``extra`` tensors compared through ``views`` only.
    viewed: ClassVar[tuple[str, ...]] = ()

    def fill(self, arguments: Arguments, seed: int) -> None:
        raise NotImplementedError

    def eager(self, arguments: Arguments) -> Callable[[], object]:
        raise NotImplementedError

    def tolerances(self, arguments: Arguments) -> dict[str, tuple[float, float]]:
        """``tolerance`` for one binding's arguments: a reference whose kernel
        is exact for some constants and not for others says so here."""
        return self.tolerance

    def views(self, arguments: Arguments) -> dict[str, torch.Tensor]:
        """Typed fields of the memory named in ``viewed``, by name."""
        return {}

    def written(self, arguments: Arguments, result: object) -> object:
        """What of a call's result the kernel defines: the result itself, or
        the part a kernel writes of an output it allocates uninitialized (the
        rows of the live runs).  Called for the kernel's result and for the
        eager program's."""
        return result


REFERENCES: dict[str, Reference] = {}


def register(reference: type[Reference]) -> type[Reference]:
    """Class decorator: the reference of ``reference.kernel``."""
    module, kernel = reference.kernel.rsplit(".", 1)
    function(module, kernel)
    assert reference.kernel not in REFERENCES, reference.kernel
    REFERENCES[reference.kernel] = reference()
    return reference
