"""Fold the extremum of a slice shifted by a bound of its own extremum.

The statistics of a softmax with one more column than its rows hold (a sink
logit Inductor concatenates to every row) reach the device IR as::

    peak = maximum(amax(x, dims), sink)
    top = maximum(amax(x - peak[..., None], dims), sink - peak)

Every reduction node is a sweep of the slice with its own cross-thread
exchange, and the second ``amax`` is one the first already took: for a
``c`` that is constant along ``dims``, ``amax(x - c, dims)`` is
``amax(x, dims) - c``.  This pass rewrites it so (and ``amin`` the same
way), which leaves the sweep out.

Bit for bit what the traced reductions give when each of their operations
rounds once, as eager PyTorch computes them (a NaN's payload and sign
aside: ``NaN - c`` and the maximum of NaNs each return some NaN), for
these reasons:

- Rounding is monotonic: ``x1 <= x2`` gives ``fl(x1 - c) <= fl(x2 - c)``, so
  the largest difference is the difference of the largest element, and where
  several elements are largest they give one difference.  A zero result has
  the same sign either way: the maximum orders ``-0.0`` below ``+0.0`` and
  ``x - c`` is ``-0.0`` only for ``x = -0.0`` and ``c = +0.0``.
- ``amax`` propagates NaN, and so does the difference: an element that is
  NaN makes ``amax(x)`` NaN, a NaN ``c`` makes every difference NaN.
- That leaves the differences of two infinities of one sign, which are NaN.
  With ``c = +inf`` an element is ``+inf`` exactly when ``amax(x)`` is.  With
  ``c = -inf`` an element ``-inf`` gives NaN even where ``amax(x)`` is
  larger and ``amax(x) - c`` is ``+inf``.  So the pass requires what the
  kernel above has: ``c`` is ``amax(x, dims)`` itself or its NaN-propagating
  ``maximum`` with anything, hence no less than it, and ``c = -inf`` then
  means every element is ``-inf`` and both forms are NaN.  (For ``amin``:
  ``amin`` or its ``minimum`` with anything.)

A kernel that computes the shifted reduction itself can differ from that
in one case: where the slice is a product the sweep recomputes (``a * b``),
the device compiler may contract it into the subtraction, an FMA whose
difference was never rounded as a product.  The fold returns the eager
result there too.

Both reductions read the same slice, which their lowering pads under the
same tile masks (a canonicalized ``hl.reduce`` carries that padding
already).  Matching fails closed: only ``aten.sub.Tensor`` of the reduced
operand itself, and a ``c`` of the first reduction's result shape
(broadcast back by a ``[..., None]`` view, or kept by ``keepdim=True`` on
both reductions).

The argument takes a slice with an element.  ``torch.amax`` of an empty
slice is an error in eager PyTorch, so a reduction the kernel spells that
way has none to keep.  A canonicalized ``hl.reduce`` has one: its ``other``,
the padding (``-inf`` for a maximum), where the fold would give ``-inf -
-inf``.  Such a reduction folds only over dims that hold an element
whenever it runs (``_holds_an_element``): a tile's, or one whose extent is
a number above zero.  And no reduction folds over the dim of an
``hl.jagged_tile``, however it is spelled: its loop runs to the longest
row's end, so a trip past a shorter row's end holds none of that row's
elements, only padding, and the row's reduction is the padding there.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language import view_ops
from ...language._tracing_ops import _mask_to
from ..compile_environment import CompileEnvironment
from ..utils import is_full_slice
from .analysis.match_common import is_call
from .analysis.match_common import node_tensor

if TYPE_CHECKING:
    from ..device_ir import DeviceIR

_SUB = torch.ops.aten.sub.Tensor
# reduction -> (the pointwise extremum that bounds it, its padding value)
_EXTREMA = {
    torch.ops.aten.amax.default: (torch.ops.aten.maximum.default, -math.inf),
    torch.ops.aten.amin.default: (torch.ops.aten.minimum.default, math.inf),
}


def _reduction(
    node: object,
) -> tuple[torch.fx.Node, frozenset[int], bool] | None:
    """``(operand, dims, keepdim)`` of an ``amax`` / ``amin`` of ``operand``,
    read directly (the reduction's lowering pads it) or through the identity
    padding a canonicalized ``hl.reduce`` carries, the latter only over dims
    that hold an element (module docstring)."""
    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return None
    extremum = _EXTREMA.get(node.target)  # pyrefly: ignore [bad-argument-type]
    if extremum is None or node.kwargs or len(node.args) not in (2, 3):
        return None
    operand, dims = node.args[:2]
    keepdim = node.args[2] if len(node.args) == 3 else False
    padded = is_call(operand, _mask_to)
    if padded:
        assert isinstance(operand, torch.fx.Node)
        if not (
            len(operand.args) == 2
            and not operand.kwargs
            and isinstance(operand.args[1], float)
            and operand.args[1] == extremum[1]
        ):
            return None
        operand = operand.args[0]
    if not (
        isinstance(keepdim, bool)
        and isinstance(operand, torch.fx.Node)
        and (value := node_tensor(operand)) is not None
        and isinstance(dims, (list, tuple))
        and dims
        and all(type(dim) is int for dim in dims)
        # (a scalar's dim 0 is no axis: nothing to normalize it by)
        and value.ndim
    ):
        return None
    normalized = frozenset(cast("int", dim) % value.ndim for dim in dims)
    if len(normalized) != len(dims):
        return None
    sizes = [value.shape[dim] for dim in normalized]
    if any(map(_is_jagged, sizes)) or (
        padded and not all(map(_holds_an_element, sizes))
    ):
        return None
    return operand, normalized, keepdim


def _is_jagged(size: object) -> bool:
    """Whether ``size`` is the extent of an ``hl.jagged_tile``'s dim, where a
    row of a trip may hold padding alone (module docstring)."""
    if not isinstance(size, torch.SymInt):
        return False
    env = CompileEnvironment.current()
    block_id = env.get_block_id(size)
    return block_id is not None and env.is_jagged_tile(block_id)


def _holds_an_element(size: object) -> bool:
    """Whether a reduction over a dim of extent ``size`` reduces an element
    whenever it runs: the extent is a number above zero, or the dim is a
    tile's, whose loop runs no trip without one (the caller leaves out an
    ``hl.jagged_tile``'s, ``_is_jagged``), or a reduction block's of such an
    extent."""
    if type(size) is int:
        return size > 0
    env = CompileEnvironment.current()
    block_id = env.get_block_id(size) if isinstance(size, torch.SymInt) else None
    if block_id is None:
        return False
    info = env.block_sizes[block_id]
    return info.is_tile or (type(info.size) is int and info.size > 0)


def _same_shape(left: torch.Tensor, right: torch.Tensor) -> bool:
    # Symbolic sizes compare by the symbol they print, without a guard.
    return [str(size) for size in left.shape] == [str(size) for size in right.shape]


def _bound_source(
    shift: torch.fx.Node, *, rank: int, dims: frozenset[int], keepdim: bool
) -> torch.fx.Node | None:
    """The value ``shift`` broadcasts along ``dims`` and nothing else: with
    ``keepdim`` ``shift`` itself, otherwise the operand of its ``[..., None]``
    view with ``None`` at exactly the reduced dims."""
    if keepdim:
        return shift
    if not (
        is_call(shift, view_ops.subscript) and len(shift.args) == 2 and not shift.kwargs
    ):
        return None
    source, indices = shift.args
    if not (
        isinstance(source, torch.fx.Node)
        and isinstance(indices, (list, tuple))
        and len(indices) == rank
        and all(
            index is None if dim in dims else is_full_slice(index)
            for dim, index in enumerate(indices)
        )
    ):
        return None
    return source


def _fold(node: torch.fx.Node) -> tuple[torch.fx.Node, torch.fx.Node] | None:
    """``(extremum, bound)`` when ``node`` is the reduction of ``x - bound``
    that ``extremum - bound`` replaces (module docstring)."""
    outer = _reduction(node)
    if outer is None:
        return None
    shifted, dims, keepdim = outer
    if not (is_call(shifted, _SUB) and len(shifted.args) == 2 and not shifted.kwargs):
        return None
    operand, shift = shifted.args
    if not (isinstance(operand, torch.fx.Node) and isinstance(shift, torch.fx.Node)):
        return None
    value, shifted_value = node_tensor(operand), node_tensor(shifted)
    result = node_tensor(node)
    if (
        value is None
        or shifted_value is None
        or result is None
        or value.dtype != shifted_value.dtype
        or not value.dtype.is_floating_point
        or not _same_shape(value, shifted_value)
    ):
        return None
    bound = _bound_source(shift, rank=value.ndim, dims=dims, keepdim=keepdim)
    bound_value = node_tensor(bound)
    if (
        bound is None
        or bound_value is None
        or bound_value.dtype != value.dtype
        or not _same_shape(bound_value, result)
    ):
        return None
    pointwise = _EXTREMA[node.target][0]  # pyrefly: ignore [bad-index]
    candidates = [bound]
    if is_call(bound, pointwise) and len(bound.args) == 2 and not bound.kwargs:
        candidates = [arg for arg in bound.args if isinstance(arg, torch.fx.Node)]
    for extremum in candidates:
        if (
            extremum is not node
            and extremum.target is node.target
            and _reduction(extremum) == (operand, dims, keepdim)
        ):
            return extremum, bound
    return None


def fold_shifted_extrema(ir: DeviceIR) -> dict[torch.fx.Node, torch.fx.Node]:
    """Rewrite each qualifying ``amax(x - c, dims)`` of ``ir`` as
    ``amax(x, dims) - c`` (and ``amin`` alike); returns each reduction it
    replaced with the difference that replaces it."""
    replaced: dict[torch.fx.Node, torch.fx.Node] = {}
    for info in ir.graphs:
        graph = info.graph
        folded = False
        for node in list(graph.nodes):
            match = _fold(node)
            if match is None:
                continue
            extremum, bound = match
            with graph.inserting_before(node):
                replacement = graph.call_function(_SUB, (extremum, bound))
            replacement.meta = dict(node.meta)
            replacement.meta["orig_node"] = replacement
            replacement.meta["original_aten"] = _SUB
            node.replace_all_uses_with(replacement)
            replaced[node] = replacement
            # The reduction and what only it read: its padding, the shifted
            # slice and the broadcast view of the bound.
            chain = [node]
            source = node.args[0]
            if is_call(source, _mask_to):
                assert isinstance(source, torch.fx.Node)
                chain.append(source)
                source = source.args[0]
            assert isinstance(source, torch.fx.Node)
            chain.append(source)
            shift = source.args[1]
            assert isinstance(shift, torch.fx.Node)
            chain.append(shift)
            for dead in chain:
                if dead.users or dead is bound:
                    break
                graph.erase_node(dead)
            folded = True
        if folded:
            graph.lint()
    return replaced
