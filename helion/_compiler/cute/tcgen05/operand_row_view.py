"""Rows of a grouped tcgen05 operand that are a permuted view of stored rows.

A grouped contraction reads its weight as ``weight[group, tile_n, tile_k]``:
row ``n`` of the operand is row ``n`` of the stored tensor.  A program whose
tile needs rows together that the tensor stores apart (a gate's rows beside
the rows it multiplies, which a layer keeps half a tensor away) can name
them:

    unit = tile_n.index
    stored = (unit // 8 % 2) * half + unit // 16 * 8 + unit % 8
    acc = torch.addmm(acc, x, weight[group, stored, tile_k].T)

Row ``n`` of the operand is then the stored row ``stored(n)``, with torch's
meaning of an index tensor.  Where that map is a mixed-radix form of ``n``
(the digits of ``n`` over fixed extents, each times a fixed step) the operand
is a permuted view of the stored tensor, and a TensorMap describes it without
a copy in the operand's order: every digit is a dimension of the descriptor,
its step the dimension's stride, and a tile that covers whole inner digits is
one box of it.

The strides of such a descriptor are multiples of 16 bytes that do not nest:
a slower digit's stride is not a multiple of a faster one's.  The driver's
header documents a stride as a multiple of 16 bytes below 2**40 and gives
the nested strides of a dense tensor as its formula; it does not promise
other strides.  That the device loads the rows such a descriptor names is
established by launches on it, each against a copy of the weight in the
view's order (the device tests of ``test_cute_worklist_program.py``): the
paired rows above under a descriptor per group and under one for every
group, in both orientations, and three other views under a descriptor per
group (``VIEW_ROWS`` of ``helion._testing.cute_worklist_program``: two
strands of alternating rows, the paired rows' order in blocks of four, and
three digits in the reverse of the stored order, every stride smaller than
the one before).  The forms taken here are of that kind: at most three
digits, on weights whose stored rows are a multiple of 16 bytes apart.

``operand_row_view`` does not match a spelling.  It evaluates the index at
every row of the axis and fits the digits to the values, so any index
arithmetic that the store proof's evaluator runs and that is such a form is
one, and anything else is not.  The evaluator runs additions, subtractions,
multiplications, remainders and floor divisions of the kernel's integers,
and reshapes (``radix_store._IndexEvaluator``); an index spelled with
another operation (``unit & 7`` for ``unit % 8``, ``unit >> 3`` for
``unit // 8``) is no view, and its kernel keeps the generic lowering.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.fx.node import Node
from torch.utils._python_dispatch import _disable_current_modes

from ....language import tile_index
from ...compile_environment import CompileEnvironment
from ..radix_store import _IndexEvaluator
from ..radix_store import _Unsupported

if TYPE_CHECKING:
    from collections.abc import Sequence

# Capability marker: kernels outside this repository read it by module and
# name before they write a device-offset worklist whose weight rows are index
# arithmetic of the tile's index, and keep a copy of the weight in the
# operand's order when it is missing or not 1.
GROUPED_OPERAND_ROW_VIEW = 1

# A TensorMap has at most five dimensions: the reduction axis, the group
# axis of a descriptor that spans every group, and the view's digits.  A box
# is at most 256 elements along each.
MAX_ROW_MODES = 3
MAX_BOX_EXTENT = 256
# Every load a worklist issues over the weights' rows is a multiple of this
# many rows: its tiles are 64, 128, 192, 224 or 256 rows, and each CTA of a
# pair loads half of one.  A view is taken only where the rows of its inner
# digits divide it, so every load of every tile is whole groups of them:
# ``tile_decline`` refuses no tile a worklist names, the default config's
# among them.
LOAD_ROWS = 16
# The axis is evaluated row by row: beyond this many rows an index tensor is
# not looked at (a weight has thousands of rows).
MAX_VIEW_ROWS = 1 << 20


@dataclasses.dataclass(frozen=True)
class OperandRowView:
    """The rows of an operand as digits of the row index.

    Row ``n`` of the operand is the stored row ``sum(digit_i(n) * step_i)``
    for the mixed-radix digits of ``n`` over the extents of ``modes``, fastest
    digit first.  ``block_id`` is the tile whose index the program computed
    the rows from, ``root`` the index tensor the load names and ``nodes``
    the arithmetic behind it (``root`` among them), which the contraction
    owns: its descriptor reads the rows, no statement of the kernel does.
    """

    block_id: int
    modes: tuple[tuple[int, int], ...]
    root: Node
    nodes: tuple[Node, ...]

    @property
    def stored_order(self) -> bool:
        """Whether the view is the stored rows in their own order: the
        operand of ``weight[group, tile_n, tile_k]`` spelled with an index."""
        return len(self.modes) == 1 and self.modes[0][1] == 1

    @property
    def inner_rows(self) -> int:
        """The rows of one value of the slowest digit."""
        return math.prod(extent for extent, _step in self.modes[:-1])

    def tile_decline(self, tile_rows: int) -> str | None:
        """Why a tile of ``tile_rows`` rows is not read in boxes, or None.

        A tile starts at a multiple of its size, and each CTA of a pair
        loads one half of it.  A load is a box when it covers every inner
        digit whole and a run of the slowest one; a partial last tile runs
        past that digit's extent, which the descriptor fills with zeros as
        it fills rows past the axis.  Both halves of every tile a worklist
        names today are whole groups of ``LOAD_ROWS`` rows, so no config is
        declined here: the check keeps a tile of another size from reading
        other rows.
        """
        if tile_rows % (2 * self.inner_rows):
            return (
                f"a tile of {tile_rows} rows whose halves are not whole groups "
                f"of {self.inner_rows} rows of the operand's row view"
            )
        if tile_rows // self.inner_rows > MAX_BOX_EXTENT:
            return (
                f"a tile of {tile_rows} rows spans more than {MAX_BOX_EXTENT} "
                "values of the row view's slowest digit"
            )
        return None

    def shape_expr(self, rows: str, integer: str) -> str:
        """The extents of the row modes for an axis of ``rows`` rows, as an
        expression of the kernel in its ``integer`` type."""
        extents = [str(extent) for extent, _step in self.modes[:-1]]
        outer = f"{integer}({rows}) // {integer}({self.inner_rows})"
        return f"({', '.join([*extents, outer])},)"

    def stride_expr(self, row_stride: str, integer: str) -> str:
        """The strides of the row modes for stored rows ``row_stride``
        elements apart."""
        strides = [
            f"{integer}({step}) * {integer}({row_stride})"
            for _extent, step in self.modes
        ]
        return f"({', '.join(strides)},)"


def fit_row_modes(
    rows: Sequence[int] | torch.Tensor,
) -> tuple[tuple[int, int], ...] | None:
    """The mixed-radix form of ``rows[n]``, or None when it has none.

    The result is ``(extent, step)`` per digit, fastest first, with
    ``rows[n] == sum(digit_i(n) * step_i)`` for every ``n``: the first row is
    stored row 0 and every step is positive (a descriptor's strides are
    unsigned).  Two digits that continue one run are one digit here.
    """
    with unset_fake_temporarily(), _disable_current_modes():
        values = torch.as_tensor(rows, dtype=torch.int64, device="cpu")
        count = values.numel()
        if values.ndim != 1 or count == 0 or int(values[0]) != 0:
            return None
        modes: list[tuple[int, int]] = []
        period = 1
        while period < count:
            step = int(values[period])
            if step <= 0:
                return None
            # The digit runs while every ``period`` rows are ``step`` apart.
            strides = values[period::period] - values[:-period:period]
            breaks = (strides != step).nonzero()
            extent = int(breaks[0]) + 1 if breaks.numel() else count // period
            if count % (period * extent):
                return None
            modes.append((extent, step))
            period *= extent
        if not modes:
            modes.append((1, 1))
        index = torch.arange(count, dtype=torch.int64, device="cpu")
        value = torch.zeros(count, dtype=torch.int64, device="cpu")
        for extent, step in modes:
            value += index % extent * step
            index = index // extent
        if not torch.equal(value, values):
            return None
    return tuple(modes)


def _index_tile(index: Node) -> tuple[int, tuple[Node, ...]] | None:
    """The block of the one tile whose index ``index`` is computed from and
    the nodes of that arithmetic (``index`` and what it is computed from, down
    to the tile's index), or None: rows computed from no tile, or from two,
    are not rows of one axis."""
    env = CompileEnvironment.current()
    blocks: set[int] = set()
    seen: dict[Node, None] = {}
    pending = [index]
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen[node] = None
        if node.op == "call_function" and node.target is tile_index:
            size = node.args[0] if node.args else None
            value = size.meta.get("val") if isinstance(size, Node) else size
            if not isinstance(value, (int, torch.SymInt)):
                return None
            block_id = env.get_block_id(value)
            if block_id is None:
                return None
            blocks.add(block_id)
            continue
        pending.extend(arg for arg in node.args if isinstance(arg, Node))
    if len(blocks) != 1:
        return None
    return blocks.pop(), tuple(seen)


def _view_modes(
    index: Node, nodes: Sequence[Node], tile: int, rows: int
) -> tuple[tuple[int, int], ...] | None:
    """The digits of the view ``index`` makes of ``rows`` stored rows as the
    index of the tile ``tile`` (see ``operand_row_view``), or None.
    ``nodes`` are ``index`` and the arithmetic behind it."""
    # The evaluation puts the whole axis in the place of the tile's index.
    # Every node of a view is a value along that axis; the index broadcast
    # against itself (``unit.reshape(-1, 1) + unit.reshape(1, -1)``) would be
    # the axis squared before any later node refused it, so a node of more
    # than one dimension is refused first.
    for node in nodes:
        traced = node.meta.get("val")
        if isinstance(traced, torch.Tensor) and traced.ndim > 1:
            return None
    # The store proof's evaluator (``radix_store``): torch's own integer
    # arithmetic on real CPU tensors, every intermediate and every scalar
    # inside the integer type the kernel computes the node in (the kernel
    # wraps and narrows there; the evaluation in int64 would not, except
    # where the kernel's type is int64 itself, which wraps as it does), and
    # no operand it does not take as torch does (a scaled ``alpha``).
    with unset_fake_temporarily(), _disable_current_modes():
        evaluator = _IndexEvaluator(
            (tile,), (torch.arange(rows, dtype=torch.int64, device="cpu"),)
        )
        try:
            value = evaluator.evaluate(index)
        except _Unsupported:
            return None
        if value.shape != (rows,):
            return None
        value = value.to(torch.int64)
        # Every stored row once.
        if not torch.equal(torch.sort(value).values, evaluator.coords[0]):
            return None
    modes = fit_row_modes(value)
    if modes is None or len(modes) > MAX_ROW_MODES:
        return None
    if LOAD_ROWS % math.prod(extent for extent, _step in modes[:-1]):
        return None
    return modes


# The memo of ``operand_row_view`` on the index node: ``((tile, rows),
# modes or None)``.  Plain data: a copy of the graph carries it to nodes of
# its own, whose arithmetic is the same.
_MODES_KEY = "helion_operand_row_view_modes"


def operand_row_view(index: Node, *, stored_rows: int) -> OperandRowView | None:
    """The view ``index`` makes of a tensor's ``stored_rows`` rows, or None.

    ``index`` is the row subscript of an operand's load.  It is a view when it
    is integer arithmetic of one tile's index, every node of it a value
    along that tile's axis (of at most one dimension), no intermediate and
    no scalar of which leaves the integer type the kernel computes it in
    when that type is narrower than int64 (an int64 index wraps in the
    evaluation as it does in the kernel), whose value at row ``n`` of that
    tile's axis is a mixed-radix form of ``n`` that names every stored row
    once, in at most ``MAX_ROW_MODES`` digits whose inner rows divide
    ``LOAD_ROWS``.  The stored order spelled with the index (the tile's
    index itself, named outside the graph of the load, or arithmetic that
    leaves it as it is) is returned too, as one digit of step 1
    (``stored_order``): the plain operand, as ``weight[group, tile, ...]``
    is.

    The values are those of a tile whose index starts at zero.  The tile is
    an axis of the root a grouped schedule replaces, and a root that starts
    elsewhere is no grouped contraction (``_grouped_root_starts_at_zero``
    in ``cute_mma``), so no schedule reads a view of another tile.

    The answer is kept on ``index`` (the evaluation walks every row of the
    axis, and every analysis of the contraction asks again).
    """
    env = CompileEnvironment.current()
    walk = _index_tile(index)
    if walk is None:
        return None
    tile, nodes = walk
    block_id = env.canonical_block_id(tile)
    extent = env.block_sizes[block_id].size
    if type(extent) is not int or not 0 < extent <= MAX_VIEW_ROWS:
        return None
    if extent != stored_rows:
        return None
    key = (tile, stored_rows)
    cached = index.meta.get(_MODES_KEY)
    if cached is not None and cached[0] == key:
        modes = cached[1]
    else:
        modes = _view_modes(index, nodes, tile, stored_rows)
        index.meta[_MODES_KEY] = (key, modes)
    if modes is None:
        return None
    return OperandRowView(block_id=block_id, modes=modes, root=index, nodes=nodes)
