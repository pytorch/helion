"""Pre-blocked weight scales of the SM120 block-scaled plans: weight-side scale layout done once, not per call.

The SM120 GEMM (``sm120_block_scaled_runtime``) reads each operand's block scales in the 32x4x4 blocked layout of
the MMA's scale-factor atoms (``mxfp8_prepare.blocked_scale_position``), so a plan's host entry copies the
row-major scales into that layout on every call.  A weight's scales are constant: a caller can lay them out once,
at export or load (``helion.experimental.sm120_prepared.blocked_scales``), and pass the blocked bytes to the kernel,
which reads its logical [rows, groups] scales from them with an in-kernel gather,

    r, g = tile.index[:, None], hl.arange(groups)[None, :]
    scale = hl.load(blocked, [blocked_position(r, g, blocked_extents(1, groups)[1])])

(``helion.experimental.sm120_prepared.weight_scales``; ``gate_up_row(r, half)`` in place of ``r`` for a half of a fused
gate|up weight, whose halves interleave in one blocked tensor).  A plan proves such a gather (``blocked_scale_load``
and ``proves_blocked_gather``) by evaluating its index over every (row, group) of the weight: the index subgraph may
only compute integers from the column tile's ``tile.index`` and ``hl.arange``, and must equal ``blocked_position``
of the expected blocked row at each of them, in a tensor of exactly the extents the plan's GEMM reads (the plan's
own workspace-shape helper gives them).  The GEMM then reads the caller's tensor as its blocked scales and the
per-call preparation touches the activation scales only.

What the evaluation does not cover is the layout's padding (rows past the weight's, groups past ``groups`` in the
last atom).  Padding rows only reach output columns the GEMM does not store; padding groups would reach stored
outputs, so the proof takes a blocked weight scale only where the layout has none.

The index's subgraph must keep its rows independent (``_evaluate``): the proof evaluates it over chunks of rows, and
a form whose value at a row depends on the tile's row count (a reshape of the tile index) could match there and
read other rows' scales at the kernel's block size.
"""

from __future__ import annotations

import itertools
from typing import NamedTuple
from typing import TypeVar

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ..compile_environment import CompileEnvironment
from ..indexing_strategy import subscript_tile_info
from ..mxfp8 import unmask_zero_operand
from .block_scaled_config import SM120_EPI_TILE
from .block_scaled_config import SM120_TILE
from .block_scaled_config import block_scaled_workspace_shape

_Index = TypeVar("_Index", int, torch.Tensor)


# The integer arithmetic an index subgraph may apply elementwise (the ``blocked_position`` expression).
_ELEMENTWISE_OPS = frozenset(
    {
        torch.ops.aten.add.Tensor,
        torch.ops.aten.div.Tensor_mode,
        torch.ops.aten.floor_divide.default,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.remainder.Scalar,
        torch.ops.aten.remainder.Tensor,
        torch.ops.aten.sub.Tensor,
    }
)
# Index elements (rows x groups) ``proves_blocked_gather`` evaluates at once: its memory stays bounded whatever K is.
_CHUNK_ELEMENTS = 1 << 22


def blocked_extents(rows: int, groups: int) -> tuple[int, int]:
    """(padded rows, padded groups) of the blocked layout of ``rows`` x ``groups`` block scales: the extents of the
    blocked scales in an SM120 plan's workspace, ``block_scaled_workspace_shape`` of the SM120 CTA tile for ``rows``
    rows and a K of ``32 * groups`` (every SM120 format counts its scales as the 32-element groups of its workspace
    K: ``sm120_nvfp4_workspace_shape``, ``w4a8_workspace_shape``)."""
    _, padded_rows, padded_k = block_scaled_workspace_shape(
        1, rows, 32 * groups, SM120_TILE[1], SM120_TILE[2]
    )
    return padded_rows, padded_k // 32


def blocked_position(row: _Index, group: _Index, padded_groups: int) -> _Index:
    """The byte of scale (``row``, ``group``) in the blocked layout of ``padded_groups`` groups per row (ints or
    integer tensors): the expression ``mxfp8_prepare.blocked_scale_position`` renders for the preparations
    (``test_cute_sm120_prepared`` pins the two equal)."""
    return (
        (row // 128 * (padded_groups // 4) + group // 4) * 512
        + (row % 32) * 16
        + (row % 128) // 32 * 4
        + group % 4
    )


def gate_up_row(row: _Index, half: int) -> _Index:
    """The blocked row of weight row ``row`` of a gate|up half (0: gate, 1: up): the halves interleave by the
    epilogue's column block (``SM120_EPI_TILE[1]`` gate rows, then as many up rows, ...), as the ``nvfp4`` plan's
    gate_up GEMM reads them."""
    width = SM120_EPI_TILE[1]
    return row // width * (2 * width) + half * width + row % width


class BlockedScale(NamedTuple):
    """An in-kernel gather of block scales: the 1-D blocked tensor and the load's index node."""

    tensor: torch.Tensor
    index: torch.fx.Node


def blocked_scale_load(node: object) -> BlockedScale | None:
    """``hl.load(blocked, [index])`` of a contiguous 1-D host tensor with one computed integer index and no extra
    mask (a dot's scale operand), else None.  ``proves_blocked_gather`` proves the index."""
    node = unmask_zero_operand(node)
    if (
        not isinstance(node, torch.fx.Node)
        or node.target is not memory_ops.load
        or len(node.args) != 4
        or node.args[2] is not None
        or node.args[3] is not None
        or node.kwargs
        or not isinstance(node.args[1], (list, tuple))
        or len(node.args[1]) != 1
    ):
        return None
    source, index = node.args[0], node.args[1][0]
    if (
        not isinstance(source, torch.fx.Node)
        or source.target is not _tracing_ops._host_tensor
        or not isinstance(index, torch.fx.Node)
    ):
        return None
    tensor = source.meta.get("val")
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 1:
        return None
    return BlockedScale(tensor, index)


def _ancestors(index: torch.fx.Node) -> list[torch.fx.Node] | None:
    """The index subgraph in graph order, down to its ``tile.index`` calls (which it does not enter)."""
    seen: set[torch.fx.Node] = set()
    pending = [index]
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op != "call_function":
            return None
        if node.target is not tile_ops.tile_index:
            pending.extend(node.all_input_nodes)
    return [node for node in index.graph.nodes if node in seen]


def _evaluate(
    nodes: list[torch.fx.Node], block_id: int, rows: torch.Tensor
) -> torch.Tensor | None:
    """The index (the last node) with the column tile's ``tile.index`` bound to ``rows``, in the kernel's integer
    dtypes on the CPU; None when the subgraph does anything but the row-independent integer forms below.

    Every value keeps its rows independent, so evaluating it over any set of rows (the proof's chunks) gives what
    every tile computes for those rows, whatever its block size: the tile's ``tile.index`` (1-D rows) and its full
    slice, ``hl.arange(groups)`` (1-D groups), ``unsqueeze`` of the rows to a column [rows, 1] or of the groups to
    a row [1, groups], and elementwise integer arithmetic of values of one kind (1-D rows, 1-D groups or 2-D) and
    Python ints.  A reshape, expand or partial slice (whose result can depend on the tile's row count), or a 1-D
    rows / groups mix (broadcast across axes), is refused."""
    env = CompileEnvironment.current()
    values: dict[torch.fx.Node, torch.Tensor] = {}
    kinds: dict[torch.fx.Node, str] = {}

    def tensor(arg: object) -> tuple[torch.Tensor, str] | None:
        # ``nodes`` is in graph order, so a node argument was evaluated already (or the walk returned None).
        if not isinstance(arg, torch.fx.Node):
            return None
        return values[arg], kinds[arg]

    def operand(arg: object) -> tuple[torch.Tensor | int, str | None] | None:
        if type(arg) is int:
            return arg, None
        return tensor(arg)

    # A value is dropped once its last user in the subgraph has been evaluated.
    last_use = {
        source: position
        for position, node in enumerate(nodes)
        for source in node.all_input_nodes
    }
    for position, node in enumerate(nodes):
        target, args, kwargs = node.target, node.args, node.kwargs
        if target is tile_ops.tile_index:
            val = node.meta.get("val")
            symbol = args[0] if len(args) == 1 else None
            size = symbol.meta.get("val") if isinstance(symbol, torch.fx.Node) else None
            tile_block = (
                env.get_block_id(size) if isinstance(size, torch.SymInt) else None
            )
            if (
                not isinstance(val, torch.Tensor)
                or tile_block is None
                or env.canonical_block_id(tile_block) != block_id
            ):
                return None
            values[node], kinds[node] = rows.to(val.dtype), "rows"
        elif target is _tracing_ops._mask_to:
            masked = tensor(args[0])
            if masked is None:
                return None
            values[node], kinds[node] = masked
        elif target is torch.ops.prims.iota.default:
            length, dtype = args[0] if len(args) == 1 else None, kwargs.get("dtype")
            if (
                type(length) is not int
                or not isinstance(dtype, torch.dtype)
                or kwargs.get("start") != 0
                or kwargs.get("step") != 1
            ):
                return None
            values[node] = torch.arange(length, dtype=dtype, device="cpu")
            kinds[node] = "groups"
        elif target is torch.ops.aten.slice.Tensor:
            # Only the full slice of the rows (``tile.index[:, None]`` traces one): an identity.
            sliced = tensor(args[0])
            if sliced is None:
                return None
            source, kind = sliced
            given = tuple(args[1:])
            dim, start, end, step = given + (0, None, None, 1)[len(given) :]
            if (
                kind != "rows"
                or kwargs
                or dim not in (0, -1)
                or start not in (0, None)
                or (end is not None and (type(end) is not int or end < 2**62))
                or step != 1
            ):
                return None
            values[node], kinds[node] = source, "rows"
        elif target is torch.ops.aten.unsqueeze.default:
            unsqueezed = tensor(args[0])
            if unsqueezed is None:
                return None
            source, kind = unsqueezed
            dim = args[1] if len(args) == 2 else None
            if type(dim) is not int or (kind, dim) not in (
                ("rows", 1),
                ("rows", -1),
                ("groups", 0),
                ("groups", -2),
            ):
                return None
            values[node], kinds[node] = source.unsqueeze(dim), "2d"
        elif target in _ELEMENTWISE_OPS:
            maybe = [operand(a) for a in args]
            operands = [o for o in maybe if o is not None]
            if len(operands) != len(maybe):
                return None
            tensor_kinds = {kind for _, kind in operands if kind is not None}
            if len(tensor_kinds) != 1 or any(
                not isinstance(v, (int, str, type(None))) for v in kwargs.values()
            ):
                return None
            if not _broadcastable(
                [v.shape for v, _ in operands if isinstance(v, torch.Tensor)]
            ):
                # Operands of one kind whose extents do not broadcast: not a row-independent form.
                return None
            # ``target`` is one of the ATen overloads of ``_ELEMENTWISE_OPS``.  Any error of the op itself (an integer
            # division by zero, say) propagates.
            assert callable(target)
            result = target(*(v for v, _ in operands), **kwargs)
            if not isinstance(result, torch.Tensor) or result.is_floating_point():
                return None
            values[node] = result
            kinds[node] = tensor_kinds.pop()
        else:
            return None
        for source in node.all_input_nodes:
            if last_use[source] == position and source is not nodes[-1]:
                values.pop(source, None)
    return values[nodes[-1]] if kinds[nodes[-1]] == "2d" else None


def _broadcastable(shapes: list[torch.Size]) -> bool:
    """The shapes broadcast together, by the rule ``torch.broadcast_shapes`` applies: aligned from the right,
    each dimension's sizes other than 1 are one size."""
    return all(
        len({size for size in sizes if size != 1}) <= 1
        for sizes in itertools.zip_longest(*(reversed(s) for s in shapes), fillvalue=1)
    )


def proves_blocked_gather(
    gather: BlockedScale,
    col: object,
    rows: int,
    groups: int,
    extents: tuple[int, int],
    gate_up_half: int | None = None,
) -> bool:
    """Whether ``gather`` reads, for every weight row ``r < rows`` of the column tile ``col`` and group
    ``g < groups``, the byte ``blocked_position(r', g, padded_groups)`` (its index a [rows, groups] tensor) of a
    contiguous 1-D tensor of exactly ``extents`` = (padded rows, padded groups), the blocked scales the plan's GEMM
    reads (its workspace-shape helper's extents): ``r'`` is ``r`` itself, or ``gate_up_row(r, gate_up_half)`` for a
    half of a gate|up weight.  The layout must have no padding group (``padded_groups == groups``): the GEMM would
    read one into stored outputs, and the proof does not cover it."""

    def row_map(row: torch.Tensor) -> torch.Tensor:
        return row if gate_up_half is None else gate_up_row(row, gate_up_half)

    env = CompileEnvironment.current()
    tile = subscript_tile_info(env, col)
    nodes = _ancestors(gather.index)
    padded_rows, padded_groups = extents
    if (
        tile is None
        or nodes is None
        or rows <= 0
        or groups <= 0
        or padded_groups != groups
    ):
        return False
    block_id = env.canonical_block_id(tile.block_id)
    tensor = gather.tensor
    # Concrete metadata only: a prepared kernel is bound with ``static_shapes=True`` (``sm120_prepared``).  The GEMM
    # reads the blocked tensor from its own data pointer (a view at an offset too; the launcher stages an under-aligned
    # base, ``aligned_inputs``), so only its extent and unit stride matter.
    numel, stride = tensor.numel(), tensor.stride()
    if (
        not isinstance(numel, int)
        or numel != padded_rows * padded_groups
        or tuple(stride) != (1,)
        # every blocked row inside the extents (a gate|up weight's span both halves: the up half's last is last)
        or (rows if gate_up_half is None else gate_up_row(rows - 1, 1) + 1)
        > padded_rows
    ):
        return False
    # The proof computes on real CPU integer tensors, outside the binding's fake-tensor mode and default device.
    cpu = torch.device("cpu")
    with unset_fake_temporarily():
        group = torch.arange(groups, device=cpu)[None, :]
        chunk = max(1, _CHUNK_ELEMENTS // groups)
        for start in range(0, rows, chunk):
            row = torch.arange(start, min(start + chunk, rows), device=cpu)
            index = _evaluate(nodes, block_id, row)
            if index is None:
                return False
            expected = blocked_position(row_map(row)[:, None], group, padded_groups)
            if tuple(index.shape) != tuple(expected.shape) or not torch.equal(
                index.to(torch.int64), expected
            ):
                return False
    return True
