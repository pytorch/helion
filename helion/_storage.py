"""Identify storage wrappers that cover the same physical bytes."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import FakeTensor

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator


# Older versions have neither strict C++ fakes nor the unchecked
# accessor for storage presence.
_has_data = getattr(torch._C, "_has_storage_data", None)
_is_cpp_fake = getattr(torch._C, "_is_fake_tensor", None)


def has_storage_bytes(tensor: torch.Tensor) -> bool:
    """Whether a storage pointer may be read, including for subclasses."""
    if _has_data is not None:
        return _has_data(tensor) and not is_fake(tensor)
    if is_fake(tensor) or tensor.is_meta or tensor._is_zerotensor():
        return False
    if torch._C._dispatch_keys(tensor).has(torch._C.DispatchKey.Python):
        # _make_subclass can own real bytes. _make_wrapper_subclass can
        # report the same device and size with no address behind them.
        try:
            return bool(
                torch._C.TensorBase.__dict__["untyped_storage"](tensor).data_ptr()
            )
        except RuntimeError:
            return False
    return True


def is_fake(tensor: torch.Tensor) -> bool:
    return isinstance(tensor, FakeTensor) or (
        _is_cpp_fake is not None and _is_cpp_fake(tensor)
    )


def overlapping_storages(
    storages: Iterable[torch.UntypedStorage],
) -> Iterator[list[tuple[int, torch.UntypedStorage]]]:
    """Connected groups of distinct storages with intersecting byte ranges.

    Each group is ordered by address. Its offsets are relative to its
    first storage. Empty and meta storages have no bytes to share.
    """
    by_device: dict[torch.device, list[tuple[int, torch.UntypedStorage]]] = {}
    for storage in dict.fromkeys(storages):
        device = storage.device
        if device.type == "meta" or not storage.nbytes():
            continue
        address = storage.data_ptr()
        if address:
            by_device.setdefault(device, []).append((address, storage))

    for device, spans in by_device.items():
        if len(spans) < 2:
            continue
        start = end = 0
        group: list[tuple[int, torch.UntypedStorage]] = []
        for address, storage in sorted(spans, key=operator.itemgetter(0)):
            # On MPS the pointer names an opaque Metal buffer. Only
            # equal handles indicate shared storage.
            if address >= end:
                if len(group) > 1:
                    yield group
                group = []
                start = address
            group.append((address - start, storage))
            end = max(end, address + (1 if device.type == "mps" else storage.nbytes()))
        if len(group) > 1:
            yield group
