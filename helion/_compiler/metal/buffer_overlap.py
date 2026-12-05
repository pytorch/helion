"""Conservative byte overlap for Metal lane schedules."""

from __future__ import annotations

import itertools
from typing import NamedTuple

import torch
from torch._subclasses import FakeTensor


class _Span(NamedTuple):
    device: torch.device
    storage: int | None
    first: int
    end: int
    owned: bool


def _span(tensor: torch.Tensor) -> _Span:
    device = tensor.device
    if isinstance(tensor, FakeTensor) or tensor.layout != torch.strided:
        return _Span(device, None, 0, 0, False)
    storage = tensor.untyped_storage()
    ptr = storage.data_ptr()
    if not ptr:
        return _Span(device, None, 0, 0, False)
    item = tensor.element_size()
    first = int(tensor.storage_offset()) * item
    width = item * (
        1
        + sum(
            (int(n) - 1) * int(s)
            for n, s in zip(tensor.shape, tensor.stride(), strict=True)
        )
    )
    if device.type == "cpu":
        # Distinct frombuffer StorageImpls can address the same host allocation.
        return _Span(device, ptr, ptr + first, ptr + first + width, True)
    if device.type == "mps":
        # MPS DataPtr is an id<MTLBuffer>, not a linear address. PyTorch's
        # allocator places live buffers in distinct heap regions. Its host
        # alias API verifies this handle belongs to that allocator; DLPack
        # may instead introduce an external MTLBuffer we cannot prove apart.
        # Optional on supported older Torch (e.g. 2.9). Without an
        # ownership check we cannot assume different handles are disjoint.
        host_alias = getattr(torch._C, "_mps_host_alias_storage", None)
        if host_alias is not None:
            try:
                host_alias(storage)
            except RuntimeError:
                pass  # Foreign or non-shared backing: no ownership proof.
            else:
                return _Span(device, ptr, first, first + width, True)
        return _Span(device, ptr, first, first + width, False)
    return _Span(device, None, 0, 0, False)


def _relation(left: _Span, right: _Span) -> bool | None:
    """True when the spans' bytes intersect, False when they are proven
    apart, None when neither can be shown: a span without a storage address
    (a fake or non-strided tensor), or distinct MPS handles one of which the
    allocator's ownership check does not vouch for."""
    if left.device != right.device:
        return False
    if left.storage is None or right.storage is None:
        return None
    if left.device.type == "cpu" or left.storage == right.storage:
        return left.first < right.end and right.first < left.end
    return False if left.owned and right.owned else None


def lane_arg_relations(
    args: tuple[object, ...],
) -> tuple[tuple[int, int, bool], ...]:
    """The nonempty tensor pairs, in argument order, that may overlap, each
    with whether the overlap is proven (their byte ranges intersect) rather
    than only not ruled out (:func:`_relation`)."""
    spans = [
        (i, _span(arg))
        for i, arg in enumerate(args)
        if isinstance(arg, torch.Tensor) and arg.numel() > 0
    ]
    pairs = []
    for (i, a), (j, b) in itertools.combinations(spans, 2):
        relation = _relation(a, b)
        if relation is not False:
            pairs.append((i, j, relation is True))
    return tuple(pairs)
