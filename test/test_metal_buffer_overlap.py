"""The overlap relation a Metal launch keys its lane schedules on, for
arguments outside PyTorch's MPS allocator.  Its per-call path over that
allocator's buffers runs natively in ``test_metal.py``
(``TestMetalStorageIdentity``)."""

from __future__ import annotations

import pytest
import torch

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
