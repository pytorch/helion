"""A copy into x of a view of a value that is computed from x.

    x[1:].copy_((x * 2)[:-1])

A value that reads x gets a buffer before a kernel stores to x
(GraphLowering.mark_buffer_mutated()). But mutate_to() takes the loader of a view
before that, and so one kernel loads the rows of x and stores to the next ones:

    for tile_x in hl.tile(4192256):
        tmp0 = in0[tile_x]     # in0 = x[:-1]
        tmp1 = 2.0
        tmp2 = tmp0 * tmp1
        out0[tile_x] = tmp2    # out0 = x[1:]

Its CTAs load elements that others have stored. HelionScheduling.can_fuse() keeps
the kernel of any other value, as of x[:-1] * 2, apart from the copy."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import torch
from torch._inductor import config
from torch._inductor.ir import BaseView
from torch._inductor.ir import TensorBox
from torch._inductor.lowering import lowerings

if TYPE_CHECKING:
    from collections.abc import Callable

COPY = torch.ops.aten.copy_.default


def lowering_of_copies(replaced: Callable[..., Any] | None) -> Callable[..., Any]:
    """copy_, of a buffer that holds `value` where that is a view that reads `x`."""

    def lowering(
        x: TensorBox, value: object, *args: object, **kwargs: object
    ) -> object:
        if not (
            config.cuda_backend == "helion"
            and isinstance(value, TensorBox)
            and isinstance(value.data, BaseView)
            and (device := x.get_device()) is not None
            and device.type != "cpu"
            # (None for a view of a value that has no buffer yet, as
            # torch.diagonal_scatter() writes to)
            and x.maybe_get_name() in value.get_read_names()
        ):
            return None if replaced is None else replaced(x, value, *args, **kwargs)
        value = lowerings[torch.ops.aten.clone.default](value)
        value.realize()
        copied = None if replaced is None else replaced(x, value, *args, **kwargs)
        if copied is None:
            # (Inductor would copy the view if this returned None.)
            copied = lowerings[COPY](x, value, *args, **kwargs)
        return copied

    return lowering
