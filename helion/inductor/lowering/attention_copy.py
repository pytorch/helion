"""Store once the copy that attention ops read in slices.

For self-attention F.multi_head_attention_forward() computes Q, K and V as
one product, and copies it before it takes the slices:

    y = F.linear(x, w, b).unflatten(-1, (3, 512))    # x [77, 1, 512]
    q, k, v = y.unsqueeze(0).transpose(0, -2).squeeze(-2).contiguous()

An attention op needs its operands in memory. The copy reads one buffer, too
little for Inductor to store it for its three readers, so each operand gets a
kernel of its own:

    # in0 is y[:, :512], y[:, 512:1024] and y[:, 1024:] of three launches
    for tile_y, tile_x in hl.tile([77, 512]):
        tmp0 = in0[tile_y, tile_x].to(torch.float32)
        out0[tile_y, tile_x] = tmp0.to(torch.bfloat16)

A stored copy has the rows of the product. The matmul writes it, and the
operands are views of it:

    for tile_y, tile_x in hl.tile([77, 1536]):
        ...
        out0[tile_y, tile_x] = tmp3.to(torch.bfloat16)
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch._inductor import config as inductor_config
from torch._inductor import lowering as inductor_lowering
from torch._inductor.virtualized import V
from torch.fx.passes.reinplace import _is_view_op

if TYPE_CHECKING:
    from collections.abc import Callable

CLONE = torch.ops.aten.clone.default


def _attention_operands(copy: torch.fx.Node) -> set[torch.fx.Node]:
    """The views of ``copy`` that attention ops read."""
    operands = set()
    pending = [copy]
    while pending:
        node = pending.pop()
        for user in node.users:
            # q, k, v = y takes the items of aten.unbind.
            if _is_view_op(user.target) or user.target is operator.getitem:
                pending.append(user)
            elif (
                inductor_lowering.maybe_layout_constraints(
                    cast("Callable[..., Any]", user.target)
                )
                is inductor_lowering.sdpa_constraint
            ):
                operands.add(node)
    return operands


def lowering_of_attention_copy(
    replaced: Callable[..., Any] | None,
) -> Callable[..., Any]:
    def lowering(x: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        result = None if replaced is None else replaced(x, *args, **kwargs)
        node = V.graph.current_node
        if (
            result is not None
            or node is None
            or inductor_config.cuda_backend != "helion"
            or x.get_device().type != "cuda"
            or len(_attention_operands(node)) < 2
        ):
            return result
        result = inductor_lowering.lowerings[CLONE](x, *args, **kwargs)
        result.realize()
        return result

    return lowering
