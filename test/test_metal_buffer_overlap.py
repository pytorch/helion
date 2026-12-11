"""The overlap relation a Metal launch keys its lane schedules on, for
arguments outside PyTorch's MPS allocator.  Its per-call path over that
allocator's buffers runs natively in ``test_metal.py``
(``TestMetalStorageIdentity``)."""

from __future__ import annotations

import pytest
import torch

from helion._compiler.metal.buffer_overlap import _byte_bounds
from helion._compiler.metal.buffer_overlap import _owned_buffer_groups
from helion._compiler.metal.buffer_overlap import _span_relations
from helion._compiler.metal.buffer_overlap import lane_arg_relations
from helion._testing import skipUnlessBackends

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
