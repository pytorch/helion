"""Conservative byte overlap for Metal lane schedules."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import torch
from torch._subclasses import FakeTensor

from ..runtime_tensor_guards import mps_allocator_owns
from ..tensor_utils import exact_tensor

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence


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
    first, end = _byte_bounds(tensor)
    if device.type == "cpu":
        # Distinct frombuffer StorageImpls can address the same host allocation.
        return _Span(device, ptr, ptr + first, ptr + end, True)
    if device.type == "mps":
        # MPS DataPtr is an id<MTLBuffer>, not a linear address. PyTorch's
        # allocator places live buffers in distinct heap regions. Its host
        # alias API verifies this handle belongs to that allocator; DLPack
        # may instead introduce an external MTLBuffer we cannot prove apart.
        # Optional on supported older Torch (e.g. 2.9). Without an
        # ownership check we cannot assume different handles are disjoint.
        owned = mps_allocator_owns(storage)
        return _Span(device, ptr, first, end, owned)
    return _Span(device, None, 0, 0, False)


def _byte_bounds(tensor: torch.Tensor) -> tuple[int, int]:
    """The ``[first, end)`` bytes, from its storage's start, that a strided
    tensor's elements can occupy: of a contiguous plain tensor, its own
    bytes (a subclass answers ``is_contiguous`` as it likes)."""
    item = tensor.element_size()
    first = int(tensor.storage_offset()) * item
    if exact_tensor(tensor) and tensor.is_contiguous():
        return first, first + int(tensor.numel()) * item
    width = item * (
        1
        + sum(
            (int(n) - 1) * int(s)
            for n, s in zip(tensor.shape, tensor.stride(), strict=True)
        )
    )
    return first, first + width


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
    groups = _owned_buffer_groups(args)
    if groups is None:
        return _span_relations(args)
    return owned_group_relations(args, groups)


def owned_group_relations(
    args: Sequence[object], groups: Iterable[Sequence[int]]
) -> tuple[tuple[int, int, bool], ...]:
    """:func:`lane_arg_relations` of tensors on owned MPS buffers, given the
    positions of those that share a buffer (``groups``, each ascending).
    Two owned, distinct buffers are apart (``_relation``): only the views of
    one buffer need their bytes compared, and their buffer's owner is
    already proven, so an intersection is a proven overlap."""
    pairs = []
    for group in groups:
        bounds = {i: _byte_bounds(cast("torch.Tensor", args[i])) for i in group}
        pairs.extend(
            (i, j, True)
            for i, j in itertools.combinations(group, 2)
            if bounds[i][0] < bounds[j][1] and bounds[j][0] < bounds[i][1]
        )
    return tuple(sorted(pairs))


def _owned_buffer_groups(
    args: tuple[object, ...],
) -> list[list[int]] | None:
    """When every nonempty tensor argument is a strided MPS tensor on a buffer
    of PyTorch's allocator, the positions of the arguments that share a
    buffer, in groups of two or more; else None.  It reads only a buffer's
    handle per tensor and its owner once per buffer, not ``_span``'s dozen
    properties.  A launch keys such calls from ``metal_jit._launch_facts``,
    which derives the same relations in its pass over the arguments."""
    by_buffer: dict[int, list[int]] = {}
    for i, arg in enumerate(args):
        if not isinstance(arg, torch.Tensor) or arg.numel() == 0:
            continue  # as ``_span_relations`` skips them
        if isinstance(arg, FakeTensor) or not arg.is_mps or arg.layout != torch.strided:
            return None
        storage = arg.untyped_storage()
        ptr = storage.data_ptr()
        if ptr in by_buffer:
            by_buffer[ptr].append(i)
        elif not ptr or not mps_allocator_owns(storage):
            return None
        else:
            by_buffer[ptr] = [i]
    return [group for group in by_buffer.values() if len(group) > 1]


def _span_relations(
    args: tuple[object, ...],
) -> tuple[tuple[int, int, bool], ...]:
    """``lane_arg_relations`` from every tensor's span."""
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
