"""Search in a kernel, or with ATen where that is faster or where no kernel can
load the inputs."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import sympy
import torch
from torch._inductor import config
from torch._inductor.ir import BaseView
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import FlexibleLayout
from torch._inductor.ir import InputBuffer
from torch._inductor.ir import Pointwise
from torch._inductor.ir import ReinterpretView
from torch._inductor.ir import StorageBox
from torch._inductor.ir import as_storage_and_layout
from torch._inductor.ir import is_storage_and_layout
from torch._inductor.lowering import fallback_handler
from torch._inductor.lowering import get_promoted_dtype
from torch._inductor.lowering import lowerings
from torch._inductor.utils import is_dynamic
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND
from torch.utils._pytree import tree_leaves

from .. import config as helion_config
from ..codegen.bucketize import probes_wait
from ..codegen.bucketize import search_lookahead
from ..fx_passes.explicit_casts import round_to
from .mm import computed_in_kernel
from .mm import rounded_to_dtype

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from torch._inductor.ir import IRNode
    from torch._inductor.ir import TensorBox
    from torch._ops import OpOverload


SEARCH = torch.ops.aten.searchsorted.Tensor
BUCKETIZE = torch.ops.aten.bucketize.Tensor
# How Inductor's lowering of bucketize promotes both inputs.
PROMOTION = ELEMENTWISE_TYPE_PROMOTION_KIND.NO_OPMATH
HALF = (torch.bfloat16, torch.float16)


def _given(x: IRNode) -> bool:
    """Whether `x` is a graph input or a constant, or a view of one."""
    if not is_storage_and_layout(x):
        return False
    storage, _ = as_storage_and_layout(x, freeze=False)
    return isinstance(storage.data, InputBuffer)


class _DenseLayout(FlexibleLayout):
    """A layout with any order of the dims, but no padded rows."""

    def should_pad_strides(self) -> bool:
        return False


def _dense(result: TensorBox) -> TensorBox:
    """Store the indices as ATen returns them, in dense rows.

    Inductor would store [45, 96100] indices with rows 96,112 apart. A search
    stored for a later sum then loops over [45, 96100] instead of 4,324,500,
    and the partial sums of 9,610 over [45, 10] instead of 450. Untuned on a
    B200 their mean took 1,667 us, 98 with ATen's search and 87 with dense
    rows."""
    buffer = result.data.data  # pyrefly: ignore [missing-attribute]
    if (
        isinstance(buffer, ComputedBuffer)
        and type(layout := buffer.layout) is FlexibleLayout
    ):
        buffer.layout = _DenseLayout(
            layout.device, layout.dtype, layout.size, is_pinned=layout.is_pinned
        )
    return result


def _symbolic_offset(t: TensorBox) -> bool:
    """Whether the indices of a tile are not enough to address `t`.

    is_dynamic() reads sizes and strides only. Two of a dynamic number of
    edges, edges[-2:], start at s0 - 2, the offset of their own layout. A view
    of a computed tensor has none: (edges + 1)[n:][:2] starts at index0 + s1 of
    the sum, whose layout, if it is stored already, starts at 0."""
    node = t.data
    loops = [sympy.Symbol(f"index{n}") for n in range(len(t.get_size()))]
    index: Sequence[sympy.Expr] = loops
    while isinstance(node, BaseView) and not isinstance(node, ReinterpretView):
        index = node.make_reindexer()(index)
        node = node.data
    layout = node.maybe_get_layout()
    offset = sympy.S.Zero if layout is None else layout.offset
    return bool(sympy.Tuple(*index, offset).free_symbols.difference(loops))


def _bitcast(t: TensorBox) -> bool:
    """Whether `t` views a buffer of another dtype.

    ops.bucketize passes the edges' buffer by name: binary_search(x, b, ...)
    of b.view(torch.int32) would compare against b's floats instead of their
    integer bits. Queries load through ops.to_dtype_bitcast, which a kernel
    does not have ("Unsupported: to_dtype_bitcast")."""
    view = t.data
    return (
        isinstance(view, BaseView) and view.unwrap_view().get_dtype() != t.get_dtype()
    )


def _loadable(*tensors: TensorBox) -> bool:
    """Whether a kernel can read `tensors`: static sizes and offsets, and no
    bitcast ("Unsupported: dynamic_shape", "dynamic_index", "to_dtype_bitcast")."""
    return not is_dynamic(*tensors) and not any(
        _symbolic_offset(t) or _bitcast(t) for t in tensors
    )


def _outruns_untuned_kernel(edges: TensorBox, values: TensorBox) -> bool:
    """Whether ATen's search beats a kernel that searches without tuning.

    On Triton the kernel has the tile of a pointwise loop, which is sized by its
    traffic, while a thread waits for one probe after the other: 16,777,216 queries
    over 255 edges take 270 us on a GB300 instead of 117.

    On CuTe it has a tile of its own behind a chain of loads
    (unsearched_gather_default()), and that of a pointwise loop where no probe waits
    for another, a warp for each block of 32 queries: 4,194,304 queries over one edge
    take 67 us on a GB300 instead of 13.
    """
    device = values.get_device()
    if helion_config.autotune_effort != "none" or device is None:
        return False
    if helion_config.backend != "cute":
        return True
    queries = math.prod(map(int, values.get_size()))
    ahead = search_lookahead(device, queries)
    return not probes_wait(int(edges.get_size()[-1]), ahead)


def _searched_in_kernel(
    op: OpOverload, a: TensorBox, b: TensorBox, kwargs: dict[str, object]
) -> bool:
    """Whether a kernel searches at least as fast as ATen, and can address the
    edges."""
    if kwargs.get("sorter") is not None:
        return False
    edges, values = (a, b) if op is SEARCH else (b, a)
    # ATen raises for side="middle", which Inductor's lowering takes for "left",
    # and where a position may not fit in int32. Behind 2**31 edges a kernel
    # would return -2**31.
    if kwargs.get("side") not in (None, "left", "right") or (
        kwargs.get("out_int32")
        and V.graph.sizevars.statically_known_geq(edges.get_size()[-1], 2**31 - 1)
    ):
        return False
    if _outruns_untuned_kernel(edges, values):
        return False
    # For b = data[2:], b.as_strided((3,), (1,), 0) starts before b.
    # binary_search(x, b, 3, 1, -2, ...) would probe b[-2] through
    # b[0] on a flat argument of length one, broadcasting b[0].
    layout = edges.maybe_get_layout()
    if layout is not None and not V.graph.sizevars.statically_known_geq(
        layout.offset, 0
    ):
        return False
    # _bucketize_indices uses the output dtype: with a stride
    # of 2**31, (2147483648*tile_y.index).to(torch.int32)
    # already wrapped before the helper sees the base.
    if (
        kwargs.get("out_int32")
        and len(edges.get_size()) > 1
        and (
            layout is None
            or not V.graph.sizevars.statically_known_lt(layout.storage_size(), 2**31)
        )
    ):
        return False
    # Only the bucketize lowering promotes both inputs.
    return op is not SEARCH or a.get_dtype() == b.get_dtype()


def _is_position(index: torch.fx.Node) -> bool:
    """Whether `index` is what bucketize or searchsorted finds, or a view of it."""
    while getattr(index.target, "is_view", False):
        index = index.all_input_nodes[0]
    return index.target in (SEARCH, BUCKETIZE)


def _has_other_indices(graph: torch.fx.Graph) -> bool:
    """Whether `graph` loads or stores through an index that no search finds."""
    for node in graph.nodes:
        if not isinstance(node.target, torch._ops.OpOverload):
            continue
        names = [argument.name for argument in node.target._schema.arguments]
        arguments = {**dict(zip(names, node.args, strict=False)), **node.kwargs}
        for index in tree_leaves([arguments.get("index"), arguments.get("indices")]):
            if isinstance(index, torch.fx.Node) and not _is_position(index):
                return True
    return False


def _computed_from_a_reduction(values: TensorBox) -> bool:
    """Whether `values` are not stored, and as many as the rows or the elements of a
    reduction or a matrix product that they read, whose kernel may then compute them.
    (With q = x.sum(-1) it does so for q.sqrt(), but not for q.flip(0).)"""
    node = values.data
    while isinstance(node, BaseView):
        node = node.data
    if not (isinstance(node, StorageBox) and isinstance(op := node.data, Pointwise)):
        return False
    numel = sympy_product(cast("Sequence[sympy.Expr]", op.get_size()))
    buffers = (V.graph.name_to_buffer.get(dep.name) for dep in op.get_reads())
    return any(
        isinstance(buffer, ComputedBuffer)
        and buffer.get_reduction_type()
        and numel
        in (
            sympy_product(rows := buffer.get_size()),
            sympy_product([*rows, *buffer.get_reduction_size()]),
        )
        for buffer in buffers
    )


def lowering_of_bucketize(
    op: OpOverload, replaced: Callable[..., Any] | None
) -> Callable[..., Any]:
    """Specialize Inductor's per-device BUCKETIZE feature per call.

    A lowering that this one replaced comes first. Keep ATen for mixed
    searchsorted, sorters, sides and counts of edges that it rejects, dynamic
    shapes or offsets, bitcasts, computed 16-bit edges and boundary views the
    kernel cannot address (negative offsets, wide int32 bases).
    """
    fallback = fallback_handler(op, add_to_fallback_set=False)
    names = [argument.name for argument in op._schema.arguments[:2]]

    def lowering(*args: Any, **kwargs: Any) -> object:  # noqa: ANN401
        if replaced is not None and (result := replaced(*args, **kwargs)) is not None:
            return result
        # Inductor takes bucketize(x, boundaries=edges), too.
        a, b = (*args, *(kwargs.pop(name) for name in names[len(args) :]))
        if (
            config.cuda_backend != "helion"
            or (device := a.get_device()) is None
            or device.type != "cuda"
        ):
            return None
        edges = a if op is SEARCH else b
        in_kernel = (
            _loadable(a, b)
            and _searched_in_kernel(op, a, b, kwargs)
            # With i = torch.arange(4096).unsqueeze(0) the check of x[i] passes only in
            # a kernel that computes i, whose range is known there. For
            #     return i, torch.bucketize(i, edges), x[i].sum(-1)
            # the kernel of the search would compute and store i, and that of the sum
            # load it: "Unsupported: check_bounds". Beside ATen's search i is computed
            # with the sum.
            and not (
                config.assert_indirect_indexing
                and _has_other_indices(V.current_node.graph)
            )
            # Edges that the graph computes in 16 bits are rounded where they are
            # stored, but not a value that a kernel computes beside them: with fp16
            # y = [1, 2] + 2**-12 searchsorted(y, y.flip(0)) would be [2, 1], and
            # searchsorted(y.flip(0).sort().values, y) [1, 2]. ATen reads both from
            # memory and finds [1, 0] and [0, 1].
            and (edges.get_dtype() not in HALF or _given(edges))
        )
        if op is BUCKETIZE:
            # Round here what bucketize converts to 16 bits. For int64 queries and
            # fp16 edges Inductor would hold 2049 in fp32, after an edge at 2048.
            # In fp16 both are 2048. The kernel that computes x.sigmoid() can also
            # store the fp64 that fp64 edges need, which ATen would convert x to in
            # a kernel of its own.
            dtype = get_promoted_dtype(a, b, type_promotion_kind=PROMOTION)
            a, b = (
                round_to(t, dtype) if t.get_dtype() != dtype and _loadable(t) else t
                for t in (a, b)
            )
        if in_kernel:
            values = b if op is SEARCH else a
            if _computed_from_a_reduction(values):
                # Store what is searched for, as for ATen's search, so that the
                # kernel of the reduction computes it. Else the last step of
                # F.group_norm(x, 2) would be a part of the search, which has a kernel
                # of its own (search_apart()): 66 us on a GB300 instead of 5.
                # As for ATen it is stored in the dtype that bucketize compares in. In
                # fp16, a y of 1 + 2**-12 would be 1, but not in the edges of
                # bucketize(y, y.float()).
                values.realize()
            if (
                config.emulate_precision_casts
                and values.get_dtype() in HALF
                and computed_in_kernel(values)
            ):
                # Inductor leaves torch.add(x, y, alpha=2**-12) unrounded in this
                # mode too, in which a reader takes every value as stored.
                values = rounded_to_dtype(values)
                a, b = (a, values) if op is SEARCH else (values, b)
            return _dense(lowerings[op](a, b, **kwargs))
        return fallback(a, b, **kwargs)

    return lowering
