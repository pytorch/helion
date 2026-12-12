"""Trace an integer clamp by a written integer bound as eager applies it.

Since PyTorch 2.15 (#193169) ``torch.clamp`` / ``clamp_min`` / ``clamp_max``
of an integer tensor with a Python integer compare the elements with that
integer, not with its conversion to the tensor's dtype: a lower bound below
the dtype's range, or an upper bound above it, leaves every element as it
is.  The lowering converts the bound first, as eager does for every other
op (``x_uint8 % -7`` divides by 249), so ``-5`` clamped a uint8 tensor from
below at 251 and ``300`` from above at 44.  The opposite cases, a lower
bound above the range or an upper bound below it, would give every element
a value the dtype cannot hold; eager raises there, and so does the trace
when it runs the op on fake tensors.

A scalar ``clamp_min`` / ``clamp_max`` node whose bound the dtype cannot
hold and that changes nothing becomes a copy, as in eager, under three
conditions.  Every other clamp keeps the stock lowering with its conversion
(``KNOWN_GAPS.md``, ``clamp-bound-not-a-python-integer``).

1. The clamp call in the kernel's source writes the bound as an integer:
   ``torch.clamp_min(x[tile], -5)``, ``v.clamp(-200, 2**40)``,
   ``F.hardtanh(v, -5, 100)``.  Written means an integer literal, or ``-``,
   ``+``, ``*``, ``**`` and ``<<`` of written integers, as a positional or
   a keyword argument of a call of ``clamp``, ``clip``, ``clamp_min``,
   ``clamp_max`` or ``hardtanh`` (torch's function, the tensor's method, the
   in-place forms).  Device tracing marks the nodes of such a call
   (``mark_written_bounds``).  The source is the kernel's body and the
   functions defined in it; a function from outside is run and not walked,
   and so are the combine functions of ``hl.reduce`` and
   ``hl.associative_scan``.  A bound that is not written is a symbolic
   scalar, whose range is not known here, or a Python integer that reaches
   the call through a name, an attribute, a subscript, a call, a size under
   static shapes or anything else the trace computed.  Such an integer
   cannot be told from one that tracing evaluated at a symbol's hint
   (``min(block_size - 3, 3) * 128 - 128`` in a host statement is 256 at
   the block size's hint of 32; ``KNOWN_GAPS.md``,
   ``python-number-taken-at-a-hint``), and for a number taken at a hint the
   conversion can be the bound's value where the kernel runs: 256 is 0 in
   eight bits, the bound at a block size of 4.  The text of the call is the
   one provenance that no evaluation can change.
2. Every scalar clamp of an integer tensor in the kernel has a written
   bound: one whose bound is not written keeps the lowering of every clamp
   of its kernel.  (A float tensor's clamp converts no bound to an integer
   dtype and does not count.)  A bound that is not written is converted,
   and a converted bound beside a dropped one gives other elements than
   the two conversions gave.  ``torch.clamp(x, low, 300)`` of uint8
   elements with ``low = -5`` is 44 everywhere with both conversions,
   which is eager's result for an input of 44s, and ``max(e, 251)`` with
   one.  The two clamps need not be one call: the value can pass other
   ops, a loop, a branch or a tensor that the kernel stores and loads
   again, which the pass does not follow.  In a kernel whose bounds are all
   written, no bound that the dtype cannot hold is converted once the pass
   has run.
3. The kernel registers no tunable.  A config can give a tunable a value
   of another Python type than the one it was traced with, and
   ``selected_tunable_types`` then types the graph again: the dtype that
   decided the bound here is not the dtype of that config.

A tensor bound is another overload, whose operands eager promotes to one
dtype.  Where eager converts the bound, as before PyTorch 2.15 (a negative
bound of an unsigned tensor wraps, any other one outside the dtype raises),
so does the traced op: nothing is rewritten.
"""

from __future__ import annotations

import ast
import functools
import operator
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import _disable_current_modes

from .compile_environment import CompileEnvironment

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable

# The clamp callables, by name, with the keyword of the lower and of the
# upper bound and its position among the arguments behind the tensor.  The
# in-place forms carry the same names with an underscore.
_BOUNDS: dict[str, tuple[tuple[str, int] | None, tuple[str, int] | None]] = {
    "clamp": (("min", 0), ("max", 1)),
    "clip": (("min", 0), ("max", 1)),
    "clamp_min": (("min", 0), None),
    "clamp_max": (None, ("max", 0)),
    "hardtanh": (("min_val", 0), ("max_val", 1)),
}
_UNARY: dict[type[ast.unaryop], Callable[[int], int]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_BINARY: dict[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
}
# The scalar clamp nodes of a traced graph: whether the bound is a lower one.
_LOWER: dict[object, bool] = {
    torch.ops.aten.clamp_min.default: True,
    torch.ops.aten.clamp_max.default: False,
}
# The node of a bound that its call writes (``mark_written_bounds``).
_WRITTEN = "clamp_bound_written"


@functools.cache
def eager_compares_python_integers() -> bool:
    """Whether eager's clamp of an integer tensor compares the elements with
    a Python integer bound as it is.  Asked of eager and not of its version:
    the first nightlies of 2.15 convert the bound."""
    with _disable_current_modes():
        zeros = torch.zeros(1, dtype=torch.uint8, device="cpu")
        return torch.clamp_min(zeros, -1).item() == 0


def _written_integer(node: ast.expr) -> int | None:
    """The value of ``node`` when the source writes an integer there: a
    literal, or ``-``, ``+``, ``*``, ``**`` and ``<<`` of written integers
    (``-5``, ``2**40 - 1``).  None for a name, a call and everything else."""
    # isinstance and no lookup by type: the nodes of a kernel's source are
    # subclasses of the ast classes (ExtendedAST).
    if isinstance(node, ast.Constant):
        return node.value if type(node.value) is int else None
    if isinstance(node, ast.UnaryOp):
        operand = _written_integer(node.operand)
        for kind, apply in _UNARY.items():
            if operand is not None and isinstance(node.op, kind):
                return apply(operand)
        return None
    if isinstance(node, ast.BinOp):
        left = _written_integer(node.left)
        right = _written_integer(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, (ast.Pow, ast.LShift)) and not 0 <= right <= 128:
            return None
        for kind, combine in _BINARY.items():
            if isinstance(node.op, kind):
                return combine(left, right)
    return None


def written_clamp_bounds(func: object, node: ast.Call) -> tuple[int | None, int | None]:
    """The bounds that the call ``node`` of ``func`` writes as integers, the
    lower and the upper one.  (None, None) when ``func`` is no clamp of
    torch, or when the call spreads its arguments."""
    name = getattr(func, "__name__", "")
    if (
        not isinstance(name, str)
        or (sides := _BOUNDS.get(name.removesuffix("_"))) is None
    ):
        return None, None
    method = isinstance(getattr(func, "__self__", None), torch.Tensor)
    if not method and not any(
        func is getattr(owner, name, None) for owner in (torch, torch.Tensor, F)
    ):
        return None, None
    if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
        keyword.arg is None for keyword in node.keywords
    ):
        return None, None
    first = 0 if method else 1
    written: list[int | None] = []
    for side in sides:
        value = None
        if side is not None:
            keyword_name, position = side
            for keyword in node.keywords:
                if keyword.arg == keyword_name:
                    value = _written_integer(keyword.value)
            if first + position < len(node.args):
                value = _written_integer(node.args[first + position])
        written.append(value)
    return written[0], written[1]


def mark_written_bounds(
    written: tuple[int | None, int | None], nodes: Iterable[torch.fx.Node]
) -> None:
    """Mark, among ``nodes`` (the nodes that tracing one clamp call added to
    its graph), the scalar clamp nodes whose bound is the one that the call
    writes on that side (``written``, from ``written_clamp_bounds``)."""
    for node in nodes:
        lower = _LOWER.get(node.target)
        if lower is None or len(node.args) != 2:
            continue
        bound = node.args[1]
        if type(bound) is int and bound == written[0 if lower else 1]:
            node.meta[_WRITTEN] = True


def _clamped_dtype(node: torch.fx.Node) -> torch.dtype | None:
    """The dtype of the tensor that the clamp ``node`` clamps, if known."""
    value = node.args[0] if node.args else None
    tensor = value.meta.get("val") if isinstance(value, torch.fx.Node) else None
    return tensor.dtype if isinstance(tensor, torch.Tensor) else None


def _changes_nothing(node: torch.fx.Node) -> bool:
    """Whether the written bound of the scalar clamp ``node`` lies outside
    its integer tensor's dtype on the side where eager changes no element.
    (The other side is the one eager rejects.)"""
    dtype = _clamped_dtype(node)
    bound = node.args[1]
    if dtype is None or type(bound) is not int:
        return False
    if dtype.is_floating_point or dtype.is_complex or dtype == torch.bool:
        return False
    info = torch.iinfo(dtype)
    return bound < info.min if _LOWER[node.target] else bound > info.max


def drop_written_bounds(graphs: Iterable[torch.fx.Graph]) -> None:
    """Turn into a copy every written bound of the kernel's traced device
    ``graphs`` that changes nothing, when the kernel meets the conditions
    of the module."""
    if (
        not eager_compares_python_integers()
        or CompileEnvironment.current().tunable_values
    ):
        return
    # The scalar clamps of the kernel: ``torch.clamp``, ``clip`` and
    # ``hardtanh`` are traced as these two ops, in a combine function too.
    clamps = [node for graph in graphs for node in graph.nodes if node.target in _LOWER]
    for node in clamps:
        dtype = _clamped_dtype(node)
        # A float tensor's clamp converts no bound to an integer dtype.
        if not node.meta.get(_WRITTEN) and not (dtype and dtype.is_floating_point):
            return
    for node in clamps:
        if node.meta.get(_WRITTEN) and _changes_nothing(node):
            # In place: the graph of an inner loop or of a branch that takes
            # the value in holds this node itself
            # (``NodeArgsGraphInfo.node_args``).
            node.target = torch.ops.aten.clone.default
            node.args = (node.args[0],)
            del node.meta[_WRITTEN]
