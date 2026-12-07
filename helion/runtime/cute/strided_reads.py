"""Prove contiguous coverage of strided, read-only view elements."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


def read_prefix(
    axes: Iterable[tuple[int, int]],
) -> tuple[int, list[tuple[int, int]]]:
    """Split concrete (stride, extent) pairs at the first unreachable element.

    Read-only broadcast axes add no new elements. This is a *coverage* proof:
    the intervals can overlap, unlike the disjointness required for a write.
    The remaining axes address repeated copies of the contiguous inner span.
    """
    span = 1
    tail = []
    for step, size in sorted(axes):
        if size <= 1 or step == 0:
            continue
        if not tail and step <= span:
            span += (size - 1) * step
        else:
            tail.append((step, size))
    return span, tail
