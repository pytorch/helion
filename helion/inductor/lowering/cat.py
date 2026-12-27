"""Keep shared pointwise expressions in the producers of a concatenation."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor.utils import convert_shape_to_inductor
from torch._inductor.utils import is_pointwise_use
from torch._inductor.virtualized import V

from .. import config as helion_config
from ..choices import HelionChoices
from ..fx_passes.cat_reductions import pointwise
from ..support import unrounded_product

if TYPE_CHECKING:
    from collections.abc import Callable

CAT = torch.ops.aten.cat.default


def has_side_output(origins: set[torch.fx.Node], part: ir.TensorBox) -> bool:
    # The side output must have a loop that can also write the slices.
    # For (h + 1).sum(0), h + 1 has the right shape, but it gets inlined
    # into the reduction. Follow the pointwise chain to an actual output.
    pending = [user for op in origins if pointwise(op) for user in op.users]
    seen = origins.copy()
    while pending:
        user = pending.pop()
        if user in seen:
            continue
        seen.add(user)
        if (
            pointwise(user)
            and isinstance(value := user.meta.get("val"), torch.Tensor)
            and V.graph.sizevars.statically_known_list_equals(
                convert_shape_to_inductor(value.size()), part.get_size()
            )
        ):
            if any(reader.op == "output" for reader in user.users):
                return True
            pending.extend(user.users)
    return False


def lowering_of_cat(replaced: Callable[..., Any] | None) -> Callable[..., Any]:
    """Give a shared cat's pointwise producers the slices of its output.

    Inductor prefers ConcatKernel when the parts read a reduction. With an
    addmm they read the pointwise buffer that rounds the dot and bias together.
    Inlining the parts into a sum over the cat can then repeat a computation
    shared with another output, e.g. the sigmoid in

        p, q = torch.addmm(b, x, w).chunk(2, 1)
        h, t = p.sigmoid(), q.tanh()
        y = torch.cat((h * t, h + t), 1)
        return h - t, y, y.sum(0)

    Realizing the parts gives them flexible layouts. Inductor can write them
    directly into y and fuse them with h - t in the scheduler.
    """

    def lower(tensors: list[ir.TensorBox], *args: object, **kwargs: object) -> object:
        if replaced is not None:
            result = replaced(tensors, *args, **kwargs)
            if result is not None:
                return result
        # CuTe can write the slices directly from the same pointwise
        # tile as the side output. With a sole reduction reader, forcing
        # the slices would introduce a new store and reload of the cat.
        if not (
            isinstance(V.choices, HelionChoices)
            and inductor_config.cuda_backend == "helion"
            and helion_config.backend == "cute"
            and not inductor_config.force_pointwise_cat
            and len(tensors) > 1
            and tensors[0].get_device_or_error().type == "cuda"
            and (node := V.graph.current_node) is not None
            and len(node.users) > 1
            and not all(is_pointwise_use(user) for user in node.users)
        ):
            return None
        # Equal iteration spaces let a single loop write every slice.
        reads = None
        origins: set[torch.fx.Node] = set()
        for part in tensors:
            if not (
                isinstance(part.data, ir.StorageBox)
                and isinstance(pw := part.data.data, ir.Pointwise)
                and part.get_dtype() == tensors[0].get_dtype()
                and part.get_size() == tensors[0].get_size()
            ):
                return None
            names = pw.get_read_names()
            reads = names if reads is None else reads & names
            if not reads:
                return None
            origins.update(pw.origins)
        # Without a matching output, keep the fused cat and sum.
        assert reads is not None
        if any(
            unrounded_product(V.graph.try_get_buffer(name)) is not None
            for name in reads
        ) and has_side_output(origins, tensors[0]):
            for part in tensors:
                part.realize()
        return None

    return lower
