"""Views of a graph input that leave it.

x.as_strided((3,), (2,)) of a two-element x reads x[0], x[2] and x[4], which is
right as long as the storage holds them. Inductor passes its kernel the pointer of
x. A Helion kernel takes a tensor, and of x alone it reads the wrong elements:

    for tile_x in hl.tile(3):
        tmp0 = in0[2*tile_x.index]   # in0 = x

The CuTe backend masks in0[2] and in0[4], past its two elements, and an x of one
element broadcasts x[0] to all lanes on every backend. The views' own bounds tell
how much of the storage the kernel may take:

        tmp0 = in0[tile_x]           # in0 = reinterpret_tensor(x, (3,), (2,), 0)
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import sympy
import torch
from torch._inductor import config
from torch._inductor.ir import BaseView
from torch._inductor.ir import InputBuffer
from torch._inductor.ir import StorageBox
from torch._inductor.lowering import lowerings
from torch._inductor.virtualized import V
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

from ..support import VIEWED_RANGES
from ..support import storage_range

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._inductor.ir import TensorBox

AS_STRIDED = (
    torch.ops.aten.as_strided.default,
    torch.ops.aten.as_strided_copy.default,
)


def _graph_input(x: TensorBox) -> InputBuffer | None:
    """The argument of the graph that `x` is, or is a view of. A constant is an
    InputBuffer, too, but an offset into it counts from its storage's start."""
    node = x.data
    while isinstance(node, (BaseView, StorageBox)):
        node = node.data
    if isinstance(node, InputBuffer) and node.get_name() in V.graph.graph_inputs:
        return node
    return None


def lowering_of_as_strided(replaced: Callable[..., Any] | None) -> Callable[..., Any]:
    """Note the bounds of a view of a graph input (storage_range()) and lower it
    as before. A computed buffer holds its own elements only: Inductor refuses a
    view that leaves it."""

    def lowering(x: TensorBox, *args: object, **kwargs: object) -> object:
        source = _graph_input(x) if config.cuda_backend == "helion" else None
        if source is not None:
            layout = lowerings[AS_STRIDED[0]](x, *args, **kwargs).get_layout()
            known = V.graph.sizevars.statically_known_geq
            bounds = V.graph.sizevars.shape_env.bound_sympy
            own = start, end = storage_range(source)
            # Every flat read of x counts from `start`, which has to be a
            # number: in0[7 - tile_x.index - min(0, s0 - 6)] is no Helion
            # index. For a view of x = data[6:] at s0 - 6 take -6, where the
            # storage starts, or its least offset if that is dynamic, too.
            first = layout.offset
            if not known(first, start):
                if first.free_symbols:
                    offset = V.graph.graph_input_storage_offsets[source.get_name()]
                    first = -bounds(sympy.sympify(offset)).lower
                if first.is_Integer:
                    start = sympy.Min(start, first)
            # x.as_strided((3,), (1,)) of an x of s0 elements ends at 3 or s0,
            # whichever is more: at max(3, s0) if that is not known. Kernels
            # that read x may run before an unbacked u0 exists: a view up to
            # u0 + 16 has 16 elements at least.
            stop = sympy.sympify(layout.storage_size())  # (0 is an int)
            if free_unbacked_symbols(stop):
                stop = bounds(stop).lower
            if (stop.is_Integer or stop.free_symbols) and not known(end, stop):
                end = sympy.Max(end, stop)
            if (start, end) != own:
                ranges = VIEWED_RANGES.setdefault(V.graph, {})
                ranges[source.get_name()] = (start, end)
        return replaced(x, *args, **kwargs) if replaced is not None else None

    return lowering
