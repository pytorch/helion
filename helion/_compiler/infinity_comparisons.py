"""Drop the arm of a ``where`` for an infinity that a clamp rules out.

``torch.nan_to_num(x.clamp(-1000.1, 1000.1).half())`` asks of every element
whether it is ``-inf`` and whether it is ``inf``. The generated CuTe code has a
comparison and a selection for each, and its compiler keeps them::

    v_4 = cute.math.min(cutlass.Float32(v_2), cutlass.Float32(v_3), ...)  # 1000.1
    v_5 = cutlass.Float16(v_4)
    where = cutlass.Float16(scalar_tensor) if v_6 else cutlass.Float16(v_5)
    v_9 = operator.eq(cutlass.Float32(v_5), float("-inf"))  # never
    where_1 = cutlass.Float16(-65504.0) if v_9 else cutlass.Float16(where)
    v_12 = operator.eq(cutlass.Float32(v_5), float("inf"))  # never
    where_2 = cutlass.Float16(65504.0) if v_12 else cutlass.Float16(where_1)

LLVM drops them for Triton where the clamped value itself is compared, and keeps
them behind the conversion to fp16.

The pass follows the range of a value through numbers, maxima, minima, clamps and
conversions between floating-point types. Every other value has no bound. The range
is that of the elements that are not NaN: a NaN equals no infinity either.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch.utils._python_dispatch import _disable_current_modes

from ..language.atomic_ops import ATOMIC_OPS
from ..language.creation_ops import full
from .compile_environment import CompileEnvironment
from .fx_side_effects import is_impure_node

if TYPE_CHECKING:
    from .device_ir import DeviceIR

_aten = torch.ops.aten
_CONVERT = torch.ops.prims.convert_element_type.default
_LARGER = (_aten.maximum.default, _aten.clamp_min.default)
_SMALLER = (_aten.minimum.default, _aten.clamp_max.default)
# Which argument of a factory is the number.
_NUMBERS: dict[object, int] = {full: 1, _aten.scalar_tensor.default: 0}
_TYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_UNBOUNDED = (-math.inf, math.inf)


def _rounded(bound: float, dtype: torch.dtype) -> tuple[float, float]:
    """The least and the greatest value of ``bound`` in ``dtype``: 70000 is ``inf`` in
    fp16, and so is 65504 that was in bf16 before, where it is 65536.

    Triton takes a bf16 number from fp32, where 65407.999 is 65408. In bf16 that is
    65536, and the number itself is 65280."""
    with _disable_current_modes():
        value = torch.tensor(bound, dtype=torch.float64, device="cpu")
        once, twice = value.to(dtype).item(), value.float().to(dtype).item()
    return min(once, twice), max(once, twice)


def _is_number(node: torch.fx.Node) -> bool:
    """Whether ``node`` is a written number, not the tensor ``y[0]`` of
    ``hl.full([i], y[0])``."""
    position = _NUMBERS.get(node.target)
    return position is not None and isinstance(node.args[position], (int, float))


def _range(
    node: torch.fx.Node, ranges: dict[torch.fx.Node, tuple[float, float]]
) -> tuple[float, float]:
    """The least and the greatest value that an element of ``node`` can have."""
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor) or value.dtype not in _TYPES:
        return _UNBOUNDED

    def of(operand: object) -> tuple[float, float]:
        if isinstance(operand, torch.fx.Node):
            lower, upper = ranges[operand]
        elif isinstance(operand, (int, float)) and not math.isnan(operand):
            lower = upper = operand
        else:
            return _UNBOUNDED
        return _rounded(lower, value.dtype)[0], _rounded(upper, value.dtype)[1]

    if node.target in _NUMBERS:
        return of(node.args[_NUMBERS[node.target]])
    if node.target is _CONVERT:
        return of(node.args[0])
    if node.target in _LARGER or node.target in _SMALLER:
        pick = max if node.target in _LARGER else min
        (low, high), (other_low, other_high) = map(of, node.args)
        return pick(low, other_low), pick(high, other_high)
    return _UNBOUNDED


def _is_computed_from(node: torch.fx.Node, source: torch.fx.Node) -> bool:
    seen, pending = {node}, [node]
    while pending:
        current = pending.pop()
        if current is source:
            return True
        operands = [n for n in current.all_input_nodes if n not in seen]
        seen.update(operands)
        pending.extend(operands)
    return False


def _asks_for_an_infinity(node: torch.fx.Node) -> bool:
    """Whether ``node`` is ``where(value == inf, number, other)``."""
    if node.target is not _aten.where.self:
        return False
    condition, arm, _ = node.args
    assert isinstance(condition, torch.fx.Node)
    if condition.target is not _aten.eq.Scalar:
        return False
    assert isinstance(arm, torch.fx.Node)
    if not _is_number(arm):
        return False
    number = condition.args[1]
    return isinstance(number, float) and math.isinf(number)


def _only_chooses(
    node: torch.fx.Node, ranges: dict[torch.fx.Node, tuple[float, float]]
) -> bool:
    """Whether the generated code has the same value for an arm of the ``where`` at
    ``node`` without it.

    On CuTe the ``where`` also converts its arms, and keeps a product apart from an
    addition that the compiler could fuse with it::

        v_7 = v_3 * v_6
        where = cutlass.Float32(scalar_tensor) if v_5 else cutlass.Float32(v_7)

    And Triton has another type than PyTorch for a selection between two types, uint8 for
    int8 and uint8 (``KNOWN_GAPS.md``,
    ``where-arms-of-two-dtypes-selected-in-the-device-languages-promotion``).

    So an arm has to be a number, a maximum or minimum that bounds its value, or another
    selection between such arms, each of operands in its own type."""
    seen: set[torch.fx.Node] = set()
    pending = [node]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.target is _CONVERT and current.meta["val"].dtype in _TYPES:
            source = current.args[0]
            assert isinstance(source, torch.fx.Node)
            pending.append(source)
            continue
        if current.target is _aten.where.self:
            operands = current.args[1:]
            for arm in operands:
                assert isinstance(arm, torch.fx.Node)
                if not _is_number(arm):
                    pending.append(arm)
        elif current.target in (*_LARGER, *_SMALLER) and ranges[current] != _UNBOUNDED:
            operands = current.args
        else:
            return False
        dtype = current.meta["val"].dtype
        if any(
            # (A scalar argument is no tensor.)
            not isinstance(value := operand.meta["val"], torch.Tensor)
            or value.dtype != dtype
            for operand in operands
            if isinstance(operand, torch.fx.Node)
        ):
            return False
    return True


def _arm_of_every_element(
    node: torch.fx.Node, ranges: dict[torch.fx.Node, tuple[float, float]]
) -> torch.fx.Node | None:
    """``other`` of ``where(value == inf, number, other)``, if no element of ``value``
    is that infinity and ``other`` can take the place of the result."""
    condition, _, other = node.args
    assert isinstance(condition, torch.fx.Node)
    value, number = condition.args
    assert isinstance(value, torch.fx.Node)
    if number in ranges[value] or not _only_chooses(node, ranges):
        return None
    assert isinstance(other, torch.fx.Node)
    # Another selection has to be left, as the one for NaN of ``torch.nan_to_num``.  The
    # sum of a selection over 24 columns masks the 8 lanes behind them::
    #
    #     _mask_to = tl.where(mask_1[None, :], where, 0)
    #     sum_1 = tl.sum(_mask_to, 1)
    #
    # The sum of a clamped load does not, since a load gives 0 there.  Through a tensor
    # descriptor it gives the next columns of the tensor.  And CuTe computes with numbers
    # alone in Python (``KNOWN_GAPS.md``, ``cute-operations-of-numbers-alone-are-pythons``).
    if other.target is not _aten.where.self:
        return None
    # Of what only the comparison reads, a number and a conversion may go.  With a load
    # its place in a saved config would go, ``indexing=["pointer"] * 3`` here, and with a
    # clamp the options that a maximum has::
    #
    #     kept = torch.nan_to_num(y[i].clamp(-5, 5))
    #     out[i] = torch.where(x[i].clamp(-5, 5) == math.inf, 1.0, kept)
    source = value
    while source.target is _CONVERT:
        converted = source.args[0]
        assert isinstance(converted, torch.fx.Node)
        source = converted
    result, kept = node.meta["val"], other.meta["val"]
    same = CompileEnvironment.current().known_equal
    if (
        kept.ndim != result.ndim
        or not all(map(same, kept.shape, result.shape))
        or not (_is_number(source) or _is_computed_from(other, source))
    ):
        return None
    return other


def drop_ruled_out_infinities(device_ir: DeviceIR) -> None:
    """Replace each ``where`` of the traced kernel that asks for an infinity its value
    cannot be with the arm that every element takes."""
    if (
        # A config can change the type of a value (``selected_tunable_types``).
        CompileEnvironment.current().tunable_values
        # On CuTe ``hl.atomic_add`` can change the elements of an ``hl.zeros([17])``.
        or any(
            node.target in ATOMIC_OPS
            for info in device_ir.graphs
            for node in info.graph.nodes
        )
        # A name that a loop or a branch binds again keeps its variable, and the
        # result would share the one of the arm::
        #
        #     u = torch.where(v != v, 0.0, v)
        #     w = torch.where(v == math.inf, 1.0, u)
        #     for _ in hl.grid(3):
        #         w = w + 1
        #     out[i] = w + u  # u + 3 twice
        or len(device_ir.graphs) > len(device_ir.root_ids)
    ):
        return
    for graph in (info.graph for info in device_ir.graphs):
        asking = {node for node in graph.nodes if _asks_for_an_infinity(node)}
        if not asking:
            continue
        ranges: dict[torch.fx.Node, tuple[float, float]] = {}
        changed = False
        for node in list(graph.nodes):
            ranges[node] = _range(node, ranges)
            if node in asking:
                other = _arm_of_every_element(node, ranges)
                if other is not None:
                    node.replace_all_uses_with(other)
                    changed = True
        if changed:
            graph.eliminate_dead_code(is_impure_node=is_impure_node)
