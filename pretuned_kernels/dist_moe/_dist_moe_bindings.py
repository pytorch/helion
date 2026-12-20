"""Rebuild captured Dist-MoE arguments and run their eager references."""

from __future__ import annotations

import inspect
from itertools import starmap
import mmap
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

import numpy
import torch

from helion.dist_moe._bindings import _RESIDUE
from helion.dist_moe._bindings import Binding as Binding
from helion.dist_moe._bindings import function
from helion.dist_moe._bindings import signature
from helion.language.constexpr import ConstExpr

if TYPE_CHECKING:
    from collections.abc import Callable

PAGE = 4096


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
        reference = REFERENCES.get(self.binding.name)
        if reference is not None and name in reference.pointer_fields:
            return True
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
    #: Large pointer tables absent from the capture and their expert offsets.
    pointer_fields: ClassVar[dict[str, str]] = {}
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

    def timing_binding(self, binding: Binding) -> Binding | None:
        """The captured workload to time, or None to check the original binding only."""
        return binding

    def written_rows(self, arguments: Arguments) -> dict[str, torch.Tensor]:
        """Boolean row masks for partially written tensors. Keys are argument
        names or result components such as ``result0``. Rows outside a mask
        keep their original bits."""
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
