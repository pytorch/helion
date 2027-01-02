"""Decode Inductor's positional FlexAttention HOP arguments in one place."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch._inductor.ir import TensorBox


@dataclass(frozen=True)
class FlexCall:
    q: TensorBox
    k: TensorBox
    v: TensorBox
    score: torch.fx.GraphModule
    mask: torch.fx.GraphModule
    tables: tuple[TensorBox | None, ...]
    block_m: int
    block_n: int
    scale: float
    kernel_options: dict[str, object]
    dtype: torch.dtype
    backward: bool
    out: TensorBox | None = None
    lse: TensorBox | None = None
    do: TensorBox | None = None
    dlse: TensorBox | None = None
    joint: torch.fx.GraphModule | None = None


def unpack(
    op: torch._ops.HigherOrderOperator,
    args: tuple,
    kwargs: dict[str, object],
) -> FlexCall | None:
    """Reject unfamiliar ABI shapes rather than interpreting a different tuple."""
    backward = op is torch.ops.higher_order.flex_attention_backward
    dtype_kw = "grad_dtype" if backward else "out_dtype"
    if len(args) != (14 if backward else 9) or kwargs.keys() - {dtype_kw}:
        return None
    out = lse = do = dlse = joint = None
    if backward:
        q, k, v, out, lse, do, dlse, score, joint, blocks, scale, opts, sc, mc = args
    else:
        q, k, v, score, blocks, scale, opts, sc, mc = args
    if len(blocks) != 17 or opts.get("BACKEND", "AUTO") not in ("AUTO", "HELION"):
        return None
    if sc or mc or not isinstance(scale, (float, int)):
        return None
    # The forward walks KV blocks per Q block, backward the reverse. Each
    # group contains counts and indices for partial, then full blocks.
    tables = blocks[6:10] if backward else blocks[2:6]
    m, n, mask = blocks[-3:]
    dtype = kwargs.get(dtype_kw) or q.get_dtype()
    if not isinstance(dtype, torch.dtype):
        return None
    return FlexCall(
        q,
        k,
        v,
        score.graph_module,
        mask.graph_module,
        tuple(tables),
        m,
        n,
        scale,
        opts,
        dtype,
        backward,
        out,
        lse,
        do,
        dlse,
        joint.graph_module if joint is not None else None,
    )
