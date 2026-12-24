"""The shift law shared by row partials and the single-pass TMEM reduction."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.fx import Node

if TYPE_CHECKING:
    from collections.abc import Callable


def shifted_exponential(
    term: Node,
    *,
    unwrap_views: Callable[[Node], Node] | None = None,
) -> tuple[Node, Node, bool] | None:
    """Find x, h and the base for a sum rescalable from shift h to H.

    Only exp(x - h) * exp(h - H) == exp(x - H) and its base-2
    counterpart are available. In particular, no cast or other
    arithmetic can intervene between subtraction, exp and summation.
    ATen nodes carry dtypes. A LoopBody's ops methods do not, so their
    caller must establish FP32 operands and reduction.
    """
    if unwrap_views is not None:
        term = unwrap_views(term)
        exp, exp2, sub = (
            torch.ops.aten.exp.default,
            torch.ops.aten.exp2.default,
            torch.ops.aten.sub.Tensor,
        )
        kind, skip = "call_function", 0
    else:
        exp, exp2, sub = "exp", "exp2", "sub"
        kind, skip = "call_method", 1  # skip the ops receiver
    if (
        term.op != kind
        or term.target not in (exp, exp2)
        or term.kwargs
        or len(term.args) != skip + 1
        or not isinstance(delta := term.args[skip], Node)
    ):
        return None
    if unwrap_views is not None:
        delta = unwrap_views(delta)
    if (
        delta.op != kind
        or delta.target != sub
        or delta.kwargs
        or len(delta.args) != skip + 2
        or not isinstance(x := delta.args[skip], Node)
        or not isinstance(h := delta.args[skip + 1], Node)
    ):
        return None
    if unwrap_views is not None:
        # exp(v - v.amax(1)[:, None]).sum(1, dtype=torch.float32)
        # with BF16 v must still round the subtraction and exponential.
        if any(
            getattr(op.meta.get("val"), "dtype", None) != torch.float32
            for op in (delta, term)
        ):
            return None
        x, h = unwrap_views(x), unwrap_views(h)
    return x, h, term.target == exp2
