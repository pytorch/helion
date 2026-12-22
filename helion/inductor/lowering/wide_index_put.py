"""Accumulate contributions to an indexed sum in a wider dtype."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import torch
from torch._inductor import config
from torch._inductor import ir
from torch._inductor import lowering
from torch._inductor import utils
from torch._inductor.virtualized import V

from ..support import numerics_modes

if TYPE_CHECKING:
    from collections.abc import Callable

INDEX_PUT = (torch.ops.aten.index_put.default, torch.ops.aten.index_put_.default)


def _can_copy_back() -> bool:
    # A contiguous temporary could split one storage location across rows
    # for an overlapping destination.
    node = V.graph.current_node
    if node is None or not isinstance(node.args[0], torch.fx.Node):
        return False
    target = node.args[0].meta.get("val")
    return (
        isinstance(target, torch.Tensor)
        and torch._debug_has_internal_overlap(target) == 0
    )


def lowering_of_index_put(
    op: torch._ops.OpOverload, replaced: Callable[..., Any] | None
) -> Callable[..., Any]:
    """Keep Inductor's indexing, bounds checks and scatter lowering. For
    x.index_put((i,), v, accumulate=True), two updates at the same index
    arrive in either order. With a bf16 target, even the same kernel can
    disagree with itself across autotuning runs. In place of

        hl.atomic_add(out0, [i, tile_x], value)   # out0: bf16

    accumulate into a wider buffer initialized from x, then round once
    before any consumer. Preserve the rounding of the inputs even if the
    producer of v or x fuses into this operation.
    """

    inplace = op is torch.ops.aten.index_put_.default

    def lower(
        x: ir.TensorBox,
        indices: list[ir.TensorBox | None],
        values: ir.TensorBox,
        accumulate: bool = False,
    ) -> object:
        if not (
            config.cuda_backend == "helion"
            and accumulate
            and isinstance(x, ir.TensorBox)
            and isinstance(values, ir.TensorBox)
            and x.get_dtype() in (torch.bfloat16, torch.float16)
            and x.get_dtype() == values.get_dtype()
            and (device := x.get_device()) is not None
            and device.type == "cuda"
            and values.get_device() == device
            # Honor the opt-out for wider scatter partials on versions of
            # Inductor that provide partitioned scatter.
            and getattr(config, "partitioned_scatter_fp32_accumulation", True)
            and not config.emulate_precision_casts
            and not numerics_modes()
            and not torch.are_deterministic_algorithms_enabled()
            and not utils.needs_fallback_due_to_atomic_add_limitations(x.get_dtype())
            and all(
                i is None
                or (
                    i.get_dtype() in (torch.int32, torch.int64)
                    and i.get_device() == device
                )
                for i in indices
            )
            and all(
                isinstance(size, int) or size.is_Integer
                for t in (x, values, *indices)
                if t is not None
                for size in t.get_size()
            )
            and any(i is not None and int(i.get_numel()) > 1 for i in indices)
            # Keep a few updates of a large table on the original path.
            # Even a functional index_put would allocate a table up to
            # four times the size of its result.
            and int(x.get_numel()) <= int(values.get_numel())
            and (not inplace or _can_copy_back())
        ):
            if replaced is not None:
                return replaced(x, indices, values, accumulate)
            return None

        dtype = x.get_dtype()
        # CUDA global atom.add.f32 flushes subnormals. Two bf16 updates
        # of 2**-128 would give zero instead of 2**-127. The smallest fp16
        # value is normal in fp32. For bf16 we need fp64 for that property.
        accumulator = torch.float64 if dtype == torch.bfloat16 else torch.float32

        def widen(t: ir.TensorBox) -> ir.TensorBox:
            # The producer might still be in its compute dtype. The atomic
            # used to round its argument to the destination dtype. Keep
            # that boundary even for a fused add, e.g. (a + b).index_put(
            # (i,), v + w, accumulate=True).
            wide = lowering.to_dtype(t, torch.float32)
            rounded = lowering.to_dtype(wide, dtype, use_compute_types=False)
            return lowering.to_dtype(rounded, accumulator)

        result = lowering.index_put_(widen(x), indices, widen(values), True)
        rounded = lowering.to_dtype(result, dtype, use_compute_types=False)
        return lowering.mutate_to(x, rounded) if inplace else rounded

    return lower
