"""Compile a kernel's launches in a process that must not call the CUDA driver.

A process forked from one that uses CUDA keeps the tensors' types, layouts and
addresses, and has no driver.  That is all the CuTe DSL's compile of a launch reads,
so an autotune worker that rendered a candidate (``autotuner.render_pool``) can also
compile it, into the disk cache (``CompiledCuteLauncher.compile_to_disk``) where the
process that times the candidate finds it.

``compile_launches`` runs the kernel's host code with a launcher that compiles only
(``launcher.compile_only_launcher``).  The host code may make tensors, an output for
one: inside ``_StandInTensors`` an op on the device allocates and computes nothing, and
its result is a tensor over an address that nothing is mapped at (``_stand_in``).
Three kinds of host code stop here with an error, and their launches are compiled where
they run: code that reads a value of the device, code that writes a CPU tensor it did
not make (the caller's, whose memory a fork can share), and a launch that asks the
driver for a fact (``driver_access``), as one with a workspace does.
"""

from __future__ import annotations

import ctypes
import importlib
import itertools
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_map

from .driver_access import refuse_driver_queries

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence


class _DLTensor(ctypes.Structure):
    """``DLManagedTensor`` of ``dlpack.h``, its members in line."""

    _fields_ = (
        ("data", ctypes.c_void_p),
        ("device_type", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("code", ctypes.c_uint8),
        ("bits", ctypes.c_uint8),
        ("lanes", ctypes.c_uint16),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
        ("manager_ctx", ctypes.c_void_p),
        ("deleter", ctypes.c_void_p),
    )


_DL_CUDA, _DL_UINT = 2, 1
# What the stand-ins point at: addresses above any that a device or the host maps,
# each aligned to more than the 16 bytes that a compile reads of an address
# (``arg_signature.pointer_alignment``), as an allocator's are.
_ADDRESSES = itertools.count(1 << 54, 1 << 40)
# The C structures of the stand-ins, which PyTorch reads until the process ends.
_ALIVE: list[object] = []


def _stand_in(meta: torch.Tensor, device: torch.device) -> torch.Tensor:
    """A tensor on ``device`` with the type and layout of ``meta``, over an address
    of its own that holds no memory."""
    nbytes = meta.untyped_storage().nbytes()
    shape, strides = (ctypes.c_int64 * 1)(nbytes), (ctypes.c_int64 * 1)(1)
    managed = _DLTensor(
        data=next(_ADDRESSES),
        device_type=_DL_CUDA,
        device_id=device.index or 0,
        ndim=1,
        code=_DL_UINT,
        bits=8,
        lanes=1,
        shape=shape,
        strides=strides,
    )
    _ALIVE.extend((managed, shape, strides))
    new = ctypes.pythonapi.PyCapsule_New
    new.restype = ctypes.py_object
    new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    capsule = new(ctypes.addressof(managed), b"dltensor", None)
    raw = cast("Any", torch._C)._from_dlpack(capsule)
    return raw.view(meta.dtype).as_strided(
        meta.shape, meta.stride(), meta.storage_offset()
    )


def _tensors(tree: object) -> list[torch.Tensor]:
    leaves = torch.utils._pytree.tree_leaves(tree)
    return [leaf for leaf in leaves if isinstance(leaf, torch.Tensor)]


def _written(
    func: Any,  # noqa: ANN401
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
) -> list[torch.Tensor]:
    """The arguments that ``func`` writes, in the order in which it returns them."""
    values = [
        kwargs.get(argument.name)
        if argument.kwarg_only or position >= len(args)
        else args[position]
        for position, argument in enumerate(func._schema.arguments)
        if argument.alias_info is not None and argument.alias_info.is_write
    ]
    return _tensors(values)


class _StandInTensors(TorchDispatchMode):
    """Device ops give tensors with the right type and layout and no memory."""

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device
        # The storages of the CPU tensors made in here, which host code may write.
        self.made: dict[int, torch.UntypedStorage] = {}

    def __torch_dispatch__(
        self,
        func: Any,  # noqa: ANN401
        types: object,
        args: tuple[object, ...] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        if func._can_decompose():
            # (Under ``torch.inference_mode`` ``x.cpu()`` comes whole, as an op that
            # may return a view of its operand.)
            with self:
                return func.decompose(*args, **kwargs)
        if func.is_view:
            return func(*args, **kwargs)
        tensors = _tensors((args, kwargs))
        written = _written(func, args, kwargs)
        reads_device = any(tensor.device.type == "cuda" for tensor in tensors)
        target = kwargs.get("device")
        made_on = None if target is None else torch.device(cast("Any", target)).type
        if reads_device and (
            made_on == "cpu" or any(tensor.device.type == "cpu" for tensor in written)
        ):
            raise RuntimeError(f"{func} reads a value of the device")
        if made_on != "cuda" and (made_on is not None or not reads_device):
            return self._on_host(func, args, kwargs, tensors, written)
        if written:
            # (``x.fill_(0)``, ``x.copy_(y)``: what is written is the result.)
            returns = len(func._schema.returns)
            return (
                None if returns == 0 else written[0] if returns == 1 else tuple(written)
            )

        def to_meta(value: object) -> object:
            if isinstance(value, torch.Tensor):
                return torch.empty_strided(
                    value.shape, value.stride(), dtype=value.dtype, device="meta"
                )
            if isinstance(value, torch.device):
                return torch.device("meta")
            return value

        out = func(*tree_map(to_meta, args), **tree_map(to_meta, dict(kwargs)))
        return tree_map(
            lambda value: (
                _stand_in(value, self.device)
                if isinstance(value, torch.Tensor)
                else value
            ),
            out,
        )

    def _on_host(
        self,
        func: Any,  # noqa: ANN401
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
        tensors: list[torch.Tensor],
        written: list[torch.Tensor],
    ) -> object:
        """``func`` run as it is, unless it writes a tensor from outside."""
        if any(tensor.untyped_storage()._cdata not in self.made for tensor in written):
            raise RuntimeError(f"{func} writes a tensor of the caller")
        out = func(*args, **kwargs)
        if not written:
            given = {tensor.untyped_storage()._cdata for tensor in tensors}
            for tensor in _tensors(out):
                storage = tensor.untyped_storage()
                if storage._cdata not in given:
                    self.made[storage._cdata] = storage
        return out


def compile_launches(kernel: Callable[..., object], args: Sequence[object]) -> None:
    """Compile the launches of ``kernel(*args)`` into the disk cache.

    For a forked process that ends with this: from here on PyTorch's check that CUDA
    is not used after a fork is off, and Helion's own queries of the driver are refused
    (``driver_access``).
    """
    from .launcher import compile_only_launcher

    stream = importlib.import_module("cuda.bindings.driver").CUstream()
    device = next(
        leaf.device
        for leaf in torch.utils._pytree.tree_leaves(args)
        if isinstance(leaf, torch.Tensor) and leaf.device.type == "cuda"
    )
    torch.cuda._lazy_init = lambda: None  # pyrefly: ignore[bad-assignment]
    refuse_driver_queries()
    with torch.no_grad(), _StandInTensors(device):
        kernel(*args, _launcher=compile_only_launcher(stream))
