"""Map a reduced axis through views that keep the other axes in order."""

from __future__ import annotations

import torch


def reduction_source(
    value: torch.fx.Node, axis: int
) -> tuple[torch.fx.Node, int] | None:
    """Return the unpermuted input and axis for a single-axis reduction.

    Reducing x.permute(2, 0, 1) over axis 0 gives the same rows as
    reducing x over 2. Reducing x.permute(2, 1, 0) over 0 reverses the
    two surviving axes, even when their sizes happen to be equal.
    """
    rank = value.meta["val"].ndim
    if not rank or not -rank <= axis < rank:
        return None
    axis %= rank
    order = list(range(rank))
    while value.target == torch.ops.aten.permute.default:
        source, dims = value.args
        if (
            not isinstance(source, torch.fx.Node)
            or not isinstance(dims, (list, tuple))
            or not all(isinstance(d, int) for d in dims)
        ):
            return None
        order = [dims[i] % rank for i in order]
        value = source
    reduced = order.pop(axis)
    return (value, reduced) if order == sorted(order) else None
