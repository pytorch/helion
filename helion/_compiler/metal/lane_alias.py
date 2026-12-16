"""Byte-span specialization for Metal lane schedules over direct arguments."""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._dynamo.source import LocalSource
from torch._subclasses import FakeTensor

from ...language.memory_ops import store
from ..compile_environment import CompileEnvironment
from ..compile_environment import RuntimeInputSpecialization
from ..host_function import HostFunction
from ..runtime_tensor_guards import _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
from ..runtime_tensor_guards import mps_allocator_owns
from .buffer_overlap import _relation
from .buffer_overlap import _Span
from .buffer_overlap import _span
from .buffer_overlap import lane_arg_relations
from .buffer_overlap import owned_group_relations

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Hashable
    from collections.abc import Sequence

    from ..device_ir import DeviceIR


_KEY = "metal_lane_argument_overlap_v3"


def _classify(values: Sequence[object]) -> tuple[tuple[int, int, bool], ...] | None:
    if not all(
        isinstance(v, torch.Tensor) and not isinstance(v, FakeTensor) for v in values
    ):
        return None
    return lane_arg_relations(tuple(values))


def _prepared_guard(
    source_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
    expected: Hashable,
) -> Callable[[Sequence[object]], bool]:
    """A prepared call's check that :func:`_classify` would classify its
    arguments as ``expected`` again.  The prepared argument guard pins each
    argument's type, shape and device, which the classifier's checks of the
    tensors re-read; this reads what those pins leave open, in one pass: each
    nonempty tensor's layout, its buffer and that buffer's owner, and then the
    bytes of the views that share a buffer.  Where a tensor is not a strided
    tensor on an MPS buffer the allocator owns, it takes the classifier."""
    # A source the pins do not cover raises: the classifier keys it instead.
    indices = _arg_indices(source_extractors)
    strided = torch.strided

    def guard(args: Sequence[object]) -> bool:
        values = cast("tuple[torch.Tensor, ...]", tuple(args[i] for i in indices))
        # The position of the first tensor on each buffer, and the positions
        # of the tensors on a buffer an earlier one is on, by that first one.
        first: dict[int, int] = {}
        shared: dict[int, list[int]] | None = None
        for position, value in enumerate(values):
            if value.numel() == 0:
                continue
            if not value.is_mps or value.layout != strided:
                return _classify(values) == expected
            storage = value.untyped_storage()
            ptr = storage.data_ptr()
            j = first.get(ptr)
            if j is not None:
                if shared is None:
                    shared = {}
                shared.setdefault(j, [j]).append(position)
            elif not ptr or not mps_allocator_owns(storage):
                return _classify(values) == expected
            else:
                first[ptr] = position
        if shared is None:
            return expected == ()
        return owned_group_relations(values, shared.values()) == expected

    return guard


def _guard_given_disjoint_storage(
    source_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
    expected: Hashable,
    disjoint_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
    disjoint: Hashable,
) -> Callable[[Sequence[object]], bool]:
    """:func:`_prepared_guard` where the prepared call also checks that its
    tensors' storages are pairwise disjoint as ``disjoint`` says
    (``runtime_tensor_guards._tensor_storage_disjoint_prepared_guard``, over
    sources that include these).  Two tensors whose storages that check
    keeps disjoint are apart here too: a nonempty MPS storage is disjoint
    from another only when the allocator owns both buffers and they are not
    one, a CPU one only when their bytes are apart.  So the guard reads only
    the pairs it leaves open, whose relation it compares with ``expected``'s
    (:func:`~.buffer_overlap._relation`), reading each tensor's span once;
    an empty tensor relates to nothing.  Where more pairs are open than
    there are tensors, it raises: the one-pass guard reads less."""
    positions = _arg_indices(source_extractors)
    disjoint_indices = [
        getattr(extract, "_helion_arg_index", None) for extract in disjoint_extractors
    ]
    slot = {index: k for k, index in enumerate(disjoint_indices) if type(index) is int}
    if any(index not in slot for index in positions):
        raise ValueError("a lane overlap source is not among the disjoint ones")
    apart = dict(
        zip(
            itertools.combinations(range(len(disjoint_indices)), 2),
            cast("tuple[bool, ...]", disjoint),
            strict=True,
        )
    )
    relations = {
        (i, j): proven
        for i, j, proven in cast("tuple[tuple[int, int, bool], ...]", expected)
    }
    open_pairs = []
    for i, j in itertools.combinations(range(len(positions)), 2):
        if not apart[
            min(slot[positions[i]], slot[positions[j]]),
            max(slot[positions[i]], slot[positions[j]]),
        ]:
            open_pairs.append((positions[i], positions[j], relations.get((i, j))))
        elif (i, j) in relations:
            raise ValueError("a pair the storages keep apart overlaps")
    if len(open_pairs) > len(positions):
        # Many views of one buffer (or of buffers the allocator does not
        # own): the one-pass guard reads each tensor once.
        raise ValueError("more pairs left open than tensors")

    def guard(args: Sequence[object]) -> bool:
        spans: dict[int, _Span] = {}
        for left, right, relation in open_pairs:
            a = cast("torch.Tensor", args[left])
            b = cast("torch.Tensor", args[right])
            if not a.numel() or not b.numel():
                if relation is not None:
                    return False
                continue
            if (left_span := spans.get(left)) is None:
                left_span = spans[left] = _span(a)
            if (right_span := spans.get(right)) is None:
                right_span = spans[right] = _span(b)
            found = _relation(left_span, right_span)
            if (None if found is False else found is True) != relation:
                return False
        return True

    return guard


def _arg_indices(
    source_extractors: Sequence[Callable[[Sequence[object]], Hashable]],
) -> tuple[int, ...]:
    """The argument each source reads, which the prepared argument guard's
    pins cover; ValueError for a source that is not a direct argument."""
    indices = tuple(
        getattr(extract, "_helion_arg_index", None) for extract in source_extractors
    )
    if not all(type(index) is int for index in indices):
        raise ValueError("a lane overlap source is not a direct argument")
    return cast("tuple[int, ...]", indices)


def register_lane_argument_overlap(device_ir: DeviceIR) -> None:
    """Key only kernels that might lane-split a store to a caller's buffer.

    This is a selection fact, not a proof that allows codegen to omit the
    launch guard. Use the launch's bounding-byte relation, not the dispatch
    partition used by barrier walks (which can distinguish interleaved views).
    """
    env = CompileEnvironment.current()
    # Symbolic exports and host-derived views are outside this rollout.
    if not env.settings.static_shapes:
        return
    from ..inductor_lowering import ReductionLowering

    nodes = [node for graph in device_ir.graphs for node in graph.graph.nodes]
    if not any(
        isinstance(node.meta.get("lowering"), ReductionLowering) for node in nodes
    ):
        return
    params = HostFunction.current().params.arguments
    tensors = {v for v in params.values() if isinstance(v, torch.Tensor)}
    if len(tensors) < 2 or not any(
        node.target is store
        and isinstance(target := node.args[0], torch.fx.Node)
        and isinstance(value := target.meta.get("val"), torch.Tensor)
        and value in tensors
        for node in nodes
    ):
        return
    sources = tuple(
        LocalSource(name, is_input=True)
        for name, value in params.items()
        if isinstance(value, torch.Tensor)
    )
    env.register_runtime_input_specialization(
        _KEY,
        RuntimeInputSpecialization(
            sources=sources,
            classifier_identity=(_KEY, tuple(map(repr, sources))),
            classifier=_classify,
            reusable_tensor_properties=frozenset(("storage_span",)),
            prepared_guard_factory=_prepared_guard,
            prepared_guard_given=(
                _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY,
                _guard_given_disjoint_storage,
            ),
        ),
    )


def lane_argument_pair_overlaps(left: torch.Tensor, right: torch.Tensor) -> bool | None:
    """True for a bound pair whose bytes overlap, False for one proven apart;
    None when the binding cannot tell: it has no classification, or a
    tensor's MPS storage is one the allocator's ownership check does not
    vouch for (``buffer_overlap.lane_arg_relations``)."""
    env = CompileEnvironment.current()
    specialization = env.runtime_input_specializations.get(_KEY)
    overlaps = env.bound_runtime_input_specialization_results.get(_KEY)
    if specialization is None or not isinstance(overlaps, tuple):
        return None
    args = HostFunction.current().params.arguments
    positions = []
    for tensor in (left, right):
        if not env.tensor_storage_provenance(tensor):
            return None
        source = env.tensor_input_source(tensor)
        if (
            not isinstance(source, LocalSource)
            or args.get(source.local_name) is not tensor
        ):
            return None
        if source not in specialization.sources:
            return None
        positions.append(specialization.sources.index(source))
    pair = tuple(sorted(positions))
    for i, j, proven in overlaps:
        if (i, j) == pair:
            return True if proven else None
    return False
