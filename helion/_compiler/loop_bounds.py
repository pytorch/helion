"""Divisibility of device-loop bounds, read off the FX graph that computes them.

A device loop ``hl.tile(begin, end, block_size=B)`` steps ``offset`` from
``begin`` by ``B`` while ``offset < end``, and masks the lanes of each tile
past ``end``.  When ``end - begin`` is a multiple of ``B`` every tile is
whole: no lane is past ``end`` and the mask is all true.  A static extent
proves that directly (``BlockSizeInfo.known_multiple``); bounds that a kernel
computes from tensor values, such as a block-sparse walk's
``start = indices[i] * BLOCK`` and ``end = minimum(start + BLOCK, N)``, carry
no static extent, but the arithmetic that computes them still proves it.

``known_power_of_two_divisor`` follows that arithmetic.  It tracks powers of
two only: a power of two up to the width of an integer type divides a value
in that type exactly when it divides the value before the type wraps it, so
the fact survives overflow and truncating casts, while a sum, a difference, a
product, a minimum or a maximum of multiples of ``2**k`` is one too.  The
loop runs over its bounds cast to the index type while its mask compares the
lanes with ``end`` as computed, so the proof is taken only for bounds whose
values the index type, a signed one, holds (``_fits_index_type``).
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import sympy
import torch

from ..language import _tracing_ops
from ..language import creation_ops
from ..language import memory_ops

if TYPE_CHECKING:
    from collections.abc import Sequence

# Larger divisors add nothing a block size could use.  (The cap is not needed
# for soundness: a multiple of 2**k with k at or past a type's width wraps to
# 0, which every power of two divides.)
_MAX_DIVISOR = 1 << 30
# The chains a kernel writes for its bounds are a few ops deep.
_MAX_DEPTH = 16

_PRODUCTS = (operator.mul, torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar)
_SUMS = (
    operator.add,
    operator.sub,
    torch.ops.aten.add.Tensor,
    torch.ops.aten.add.Scalar,
    torch.ops.aten.sub.Tensor,
    torch.ops.aten.sub.Scalar,
    torch.ops.aten.minimum.default,
    torch.ops.aten.maximum.default,
)
# A clamp's result is its input or one of its bounds (``None``: no bound).
_CLAMPS = (
    torch.ops.aten.clamp.default,
    torch.ops.aten.clamp_min.default,
    torch.ops.aten.clamp_max.default,
)
_SAME_VALUE = (operator.neg, torch.ops.aten.neg.default, _tracing_ops._new_var)
_CASTS = (torch.ops.prims.convert_element_type.default, torch.ops.aten._to_copy.default)


def _lowest_bit(value: int) -> int:
    if value == 0:
        return _MAX_DIVISOR
    return min(value & -value, _MAX_DIVISOR)


def _is_integer_dtype(dtype: torch.dtype) -> bool:
    return not (dtype.is_floating_point or dtype.is_complex or dtype == torch.bool)


def _sympy_divisor(expr: sympy.Basic) -> int:
    if isinstance(expr, sympy.Integer):
        return _lowest_bit(int(expr))
    if isinstance(expr, (sympy.Mul, sympy.Add)) and not all(
        # A factor such as ``1/s`` divides nothing.
        arg.is_integer is True  # pyrefly: ignore[missing-attribute]
        for arg in expr.args
    ):
        return 1
    if isinstance(expr, sympy.Mul):
        divisor = 1
        for arg in expr.args:
            divisor = min(divisor * _sympy_divisor(arg), _MAX_DIVISOR)
        return divisor
    if isinstance(expr, sympy.Add):
        return min(_sympy_divisor(arg) for arg in expr.args)
    return 1


def known_power_of_two_divisor(value: object, depth: int = 0) -> int:
    """The largest power of two known to divide the integer ``value`` (an
    int, a SymInt, or an FX node computing a scalar integer), capped at
    ``2**30``; 1 when nothing is known.  Zero is divisible by the cap."""
    if isinstance(value, bool):
        return 1
    if isinstance(value, int):
        return _lowest_bit(value)
    if isinstance(value, torch.SymInt):
        return _sympy_divisor(value.node.expr)
    if not isinstance(value, torch.fx.Node) or depth > _MAX_DEPTH:
        return 1
    val = value.meta.get("val")
    if isinstance(val, torch.SymInt):
        # A host scalar or a tile's coordinate: its symbol says what it is.
        return _sympy_divisor(val.node.expr)
    if not (
        isinstance(val, torch.Tensor) and val.ndim == 0 and _is_integer_dtype(val.dtype)
    ):
        return 1
    if value.op != "call_function":
        return 1
    target = value.target
    args = value.args
    depth += 1
    if target in _PRODUCTS and len(args) == 2:
        divisor = known_power_of_two_divisor(
            args[0], depth
        ) * known_power_of_two_divisor(args[1], depth)
        return min(divisor, _MAX_DIVISOR)
    if target in _SUMS and len(args) == 2:
        alpha = value.kwargs.get("alpha", 1)
        if not isinstance(alpha, int) or isinstance(alpha, bool):
            return 1
        return min(
            known_power_of_two_divisor(args[0], depth),
            known_power_of_two_divisor(args[1], depth) * _lowest_bit(alpha),
            _MAX_DIVISOR,
        )
    if target in _CLAMPS and not value.kwargs:
        return min(
            known_power_of_two_divisor(arg, depth) for arg in args if arg is not None
        )
    if target in _SAME_VALUE and len(args) == 1:
        return known_power_of_two_divisor(args[0], depth)
    if target in _CASTS and args:
        source = args[0]
        source_val = (
            source.meta.get("val") if isinstance(source, torch.fx.Node) else None
        )
        if isinstance(source_val, torch.Tensor) and _is_integer_dtype(source_val.dtype):
            return known_power_of_two_divisor(source, depth)
        return 1
    fill: object = None
    if target is torch.ops.aten.full.default and len(args) == 2:
        fill = args[1]
    elif target is torch.ops.aten.scalar_tensor.default and len(args) == 1:
        fill = args[0]
    elif target is creation_ops.full and len(args) >= 2:
        fill = args[1]
    if isinstance(fill, (int, torch.SymInt)):
        return known_power_of_two_divisor(fill, depth)
    return 1


def whole_tile_loops(
    for_loop: torch.fx.Node | None,
    block_sizes: Sequence[object],
    index_dtype: torch.dtype,
) -> list[bool]:
    """Per dim of the device loop ``for_loop`` (its ``_for_loop`` node), whether
    its extent is a multiple of that dim's block size in ``block_sizes``
    (``loop_extent_known_multiple``); all False for another node or none."""
    if for_loop is None or for_loop.target not in (
        _tracing_ops._for_loop,
        _tracing_ops._for_loop_step,
    ):
        return [False] * len(block_sizes)
    begins, ends = for_loop.args[1], for_loop.args[2]
    assert isinstance(begins, (list, tuple))
    assert isinstance(ends, (list, tuple))
    return [
        loop_extent_known_multiple(begin, end, block_size, index_dtype)
        for begin, end, block_size in zip(begins, ends, block_sizes, strict=True)
    ]


def _fits_index_type(bound: object, index_dtype: torch.dtype) -> bool:
    """Whether every value ``bound`` can take is one of ``index_dtype``, a
    signed integer type.

    The loop runs over its bounds cast to the index type, while its mask
    compares the lanes with ``end`` as computed.  A bound the cast can change
    (a wider integer, a host scalar of unknown range) can run tiles that the
    mask keeps from storing (``KNOWN_GAPS.md``,
    ``triton-native-nested-range-width``), so a whole-tile proof is no
    reason to drop that mask.  So can an unsigned index type: Triton builds
    the loop as an ``scf.for`` without its signedness
    (``CodeGenerator.visit_For``), which compares the counter with ``end``
    signed, so for 32-bit bounds a ``begin`` at or past ``2**31`` and a
    smaller ``end`` run tiles that the unsigned mask turns off."""
    if not index_dtype.is_signed:
        return False
    info = torch.iinfo(index_dtype)
    if isinstance(bound, bool):
        return False
    if isinstance(bound, int):
        return info.min <= bound <= info.max
    if isinstance(bound, torch.fx.Node) and _computed_in_traced_dtype(bound):
        bound_info = torch.iinfo(bound.meta["val"].dtype)
        return info.min <= bound_info.min and bound_info.max <= info.max
    return False


# Ops whose result has its own traced dtype whatever its operands are: a load
# and a fill (of an explicit dtype).
_OWN_DTYPE = (
    torch.ops.aten.full.default,
    torch.ops.aten.scalar_tensor.default,
    creation_ops.full,
    memory_ops.load,
)


def _computed_in_traced_dtype(value: torch.fx.Node) -> bool:
    """Whether the device code computes the scalar integer ``value`` in the
    dtype the trace gives it.

    Not every lowering casts its result to the traced dtype: a host scalar (a
    SymInt) lowers to an int64 input (``convert_arg``), so a product with
    one computes in int64 (``clamp_max(x[0] * 4 * s, 0)`` with an int32
    ``x`` traces as int32 but takes values that int32 does not hold); a
    ``torch.where`` takes the wider of its branches where PyTorch's result
    type gives a dimensioned branch's narrower one; a conversion to the
    dtype its input already has emits no cast and passes on whatever that
    input computed.  So only the forms whose width is known are taken: loads
    and fills (``_OWN_DTYPE``); conversions from another dtype, which emit
    the cast; and sums, differences, products, minimums, maximums, clamps
    and negations whose operands are integer literals or such values of the
    same dtype, which compute in it.  Anything else (another op, a host
    scalar, a value from outside the graph) refuses."""
    pending = [value]
    seen: set[torch.fx.Node] = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        val = node.meta.get("val")
        if (
            len(seen) > 4 * _MAX_DEPTH
            or node.op != "call_function"
            or not isinstance(val, torch.Tensor)
            or val.ndim != 0
            or not _is_integer_dtype(val.dtype)
        ):
            return False
        target = node.target
        if target in _OWN_DTYPE:
            continue
        if target in _CASTS:
            source = node.args[0] if node.args else None
            if not isinstance(source, torch.fx.Node):
                return False
            source_val = source.meta.get("val")
            if not isinstance(source_val, torch.Tensor):
                return False
            if source_val.dtype != val.dtype:
                continue
            pending.append(source)
            continue
        if not (
            target in _PRODUCTS
            or target in _SUMS
            or target in _CLAMPS
            or target in _SAME_VALUE
        ):
            return False
        for operand in [*node.args, *node.kwargs.values()]:
            if isinstance(operand, torch.fx.Node):
                operand_val = operand.meta.get("val")
                if not (
                    isinstance(operand_val, torch.Tensor)
                    and operand_val.dtype == val.dtype
                ):
                    return False
                pending.append(operand)
            elif operand is not None and (
                isinstance(operand, bool) or not isinstance(operand, int)
            ):
                return False
    return True


def loop_extent_known_multiple(
    begin: object, end: object, block_size: object, index_dtype: torch.dtype
) -> bool:
    """Whether ``end - begin`` is a multiple of ``block_size`` for every value
    the bounds can take (see the module docstring), with both bounds values of
    the loop's index type ``index_dtype``; ``begin`` and ``end`` are the
    loop's bounds as its ``_for_loop`` node holds them."""
    if not isinstance(block_size, int) or block_size <= 0:
        return False
    if block_size & (block_size - 1):
        return False
    if not (
        _fits_index_type(begin, index_dtype) and _fits_index_type(end, index_dtype)
    ):
        return False
    divisor = min(known_power_of_two_divisor(begin), known_power_of_two_divisor(end))
    return divisor % block_size == 0
