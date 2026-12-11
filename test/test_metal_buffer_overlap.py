"""The overlap relation a Metal launch keys its lane schedules on, for
arguments outside PyTorch's MPS allocator.  Its per-call path over that
allocator's buffers runs natively in ``test_metal.py``
(``TestMetalStorageIdentity``)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from helion._compiler.metal import lane_alias
from helion._compiler.metal.buffer_overlap import _byte_bounds
from helion._compiler.metal.buffer_overlap import _owned_buffer_groups
from helion._compiler.metal.buffer_overlap import _span_relations
from helion._compiler.metal.buffer_overlap import lane_arg_relations
from helion._compiler.runtime_tensor_guards import (
    _tensor_storage_disjoint_matrix_signature,
)
from helion._testing import skipUnlessBackends
from helion._testing.metal import direct_argument

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def test_cpu_arguments_take_the_span_walk() -> None:
    x = torch.empty(64)
    args = (x[:32], x[16:48], torch.empty(8), 3)
    assert _owned_buffer_groups(args) is None
    assert lane_arg_relations(args) == _span_relations(args) == ((0, 1, True),)


def test_byte_bounds_of_a_contiguous_view_are_its_own_bytes() -> None:
    """A contiguous view's bounds come from its element count; those of
    every view match the strided formula."""
    base = torch.empty(256, dtype=torch.float16)
    views = (
        base[8:72].view(8, 8),
        base[5],
        # Contiguous, with an odd stride on its size-1 dim.
        base.as_strided((1, 4), (99, 1), 3),
        base[:64].view(8, 8).t(),
        base[7:8].expand(4),
    )
    # A subclass's own answer is not taken.
    unanswered = base[8:72].as_subclass(_NoContiguity)
    for view in (*views, unanswered):
        first = view.storage_offset() * 2
        steps = sum((n - 1) * s for n, s in zip(view.shape, view.stride(), strict=True))
        assert _byte_bounds(view) == (first, first + 2 * (1 + steps))
    assert _byte_bounds(views[0]) == (16, 144)


class _NoContiguity(torch.Tensor):
    def is_contiguous(self, *args: object, **kwargs: object) -> bool:
        raise NotImplementedError


def test_lane_guard_given_disjoint_storage_reads_only_open_pairs() -> None:
    """Given the storage-disjoint matrix, the lane overlap guard reads only
    the pairs that matrix leaves open: here the two views of one buffer."""
    base = torch.empty(64)
    build = (base[:8], base[4:12], torch.empty(8), torch.empty(8))
    sources = tuple(direct_argument(i) for i in range(4))
    relations = lane_alias._classify(build)
    matrix = _tensor_storage_disjoint_matrix_signature(build)
    assert relations == ((0, 1, True),)
    guard = lane_alias._guard_given_disjoint_storage(
        sources, relations, sources, matrix
    )
    spans = []
    span = lane_alias._span

    def counted(tensor: torch.Tensor) -> object:
        spans.append(tensor)
        return span(tensor)

    with patch.object(lane_alias, "_span", counted):
        assert guard(build)
        # The views no longer overlap: the open pair's relation changed.
        assert not guard((base[:8], base[8:16], torch.empty(8), torch.empty(8)))
    # Two tensors a call: the views of the buffer, none of the others.
    assert len(spans) == 4
    assert all(t.untyped_storage() is base.untyped_storage() for t in spans)
    # A pair the matrix keeps apart cannot overlap.
    with pytest.raises(ValueError, match="keep apart overlaps"):
        lane_alias._guard_given_disjoint_storage(
            sources, ((2, 3, True),), sources, matrix
        )
    # Four views of one buffer leave six pairs open: the one-pass guard.
    views = tuple(base[i : i + 8] for i in (0, 8, 16, 24))
    with pytest.raises(ValueError, match="more pairs left open"):
        lane_alias._guard_given_disjoint_storage(
            sources,
            lane_alias._classify(views),
            sources,
            _tensor_storage_disjoint_matrix_signature(views),
        )
