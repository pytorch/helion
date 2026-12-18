"""Prove the pairing, rounding, activation and half-width stores of a GLU epilogue."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from .block_scaled_config import valid_gate_clamp
from .block_scaled_provenance import subscript_tile

if TYPE_CHECKING:
    from ..compile_environment import CompileEnvironment

# One entry per bit pattern of a rounded BF16 panel element.
BF16_TABLE_SIZE = 1 << 16

# Capability markers: see the note in block_scaled_row_prefix.
BLOCK_SCALED_PAIRED_COLUMNS_ABI = 1
BLOCK_SCALED_CLAMPED_PAIRED_COLUMNS_ABI = 1
BLOCK_SCALED_DENSE_BF16_LOOKUP_ABI = 1


@dataclass(frozen=True)
class GatedColumns:
    group: int
    rounded: Node
    column_tile: Node
    clamp: tuple[float, float] | None
    # What the store receives: the gate rounded to BF16, or its FP32 product
    # (a consumer that quantizes the gate again needs the unrounded value).
    dtype: torch.dtype = torch.bfloat16
    table: torch.Tensor | None = None
    clamp_propagates_nan: bool = False


class _Mismatch(Exception):
    pass


def _op(value: object, target: object, count: int) -> tuple:
    if (
        not isinstance(value, Node)
        or value.target is not target
        or len(value.args) != count
        or value.kwargs
    ):
        raise _Mismatch
    return value.args


def _same(ok: object) -> None:
    if not ok:
        raise _Mismatch


def _bound(value: object, *, upper: bool, propagate_nan: bool) -> tuple[Node, float]:
    """Require the same NaN behavior on every bound of the pair."""
    aten = torch.ops.aten
    if propagate_nan:
        target = aten.clamp_max.default if upper else aten.clamp_min.default
        x, bound = _op(value, target, 2)
        _same(isinstance(x, Node) and type(bound) is float)
        return x, bound
    # where(x op bound, x, bound) selects the numeric bound on unordered input.
    compare = aten.lt.Scalar if upper else aten.gt.Scalar
    cond, x, other = _op(value, torch.ops.aten.where.self, 3)
    operand, bound = _op(cond, compare, 2)
    _same(isinstance(x, Node) and operand is x and type(bound) is float)
    _same(
        isinstance(other, Node)
        and other.target is torch.ops.aten.scalar_tensor.default
        and len(other.args) == 1
        and type(other.args[0]) is float
        and other.args[0] == bound
        and set(other.kwargs) == {"dtype", "layout", "device"}
        and other.kwargs["dtype"] == torch.float32
        and other.kwargs["layout"] == torch.strided
        and isinstance(other.kwargs["device"], torch.device)
    )
    return x, bound


def match_bf16_panel_load(
    value: object, env: CompileEnvironment
) -> tuple[torch.Tensor, Node] | None:
    """An unmasked FP32 table read at the unsigned BF16 encoding of a panel."""
    aten = torch.ops.aten
    try:
        source, indices, mask, eviction = _op(value, memory_ops.load, 4)
        _same(
            isinstance(source, Node)
            and source.target is _tracing_ops._host_tensor
            and isinstance(indices, (tuple, list))
            and len(indices) == 1
            and mask is None
            and eviction is None
        )
        table = source.meta.get("val")
        _same(
            isinstance(table, torch.Tensor)
            and table.ndim == 1
            and table.dtype == torch.float32
            and env.keyed_hint(table.shape[0]) == BF16_TABLE_SIZE
            and env.keyed_hint(table.stride(0)) == 1
            and env.tensor_input_source(table) is not None
        )
        widened, mask_bits = _op(indices[0], aten.bitwise_and.Scalar, 2)
        _same(type(mask_bits) is int and mask_bits == BF16_TABLE_SIZE - 1)
        bits, to = _op(widened, torch.ops.prims.convert_element_type.default, 2)
        _same(to == torch.int32)
        if isinstance(bits, Node) and bits.target is aten.alias.default:
            (bits,) = _op(bits, aten.alias.default, 1)
        view, to = _op(bits, aten.view.dtype, 2)
        _same(to == torch.int16 and isinstance(view, Node))
        assert isinstance(table, torch.Tensor) and isinstance(view, Node)
        return table, view
    except _Mismatch:
        return None


def _clamped_up(value: object) -> tuple[Node, float, bool]:
    aten = torch.ops.aten
    bounded, bias = _op(value, aten.add.Tensor, 2)
    _same(type(bias) is float and bias == 1.0)
    propagate = isinstance(bounded, Node) and bounded.target is aten.clamp_max.default
    lower, hi = _bound(bounded, upper=True, propagate_nan=propagate)
    up, lo = _bound(lower, upper=False, propagate_nan=propagate)
    _same(lo == -hi)
    return up, hi, propagate


def _direct_gate_panels(
    gate: object, y: object
) -> tuple[object, object, tuple[float, float] | None, bool]:
    aten = torch.ops.aten
    x, sig = _op(gate, aten.mul.Tensor, 2)
    rec, one = _op(sig, aten.mul.Tensor, 2)
    _same(type(one) is float and one == 1.0)
    (den,) = _op(rec, aten.reciprocal.default, 1)
    exponent, one = _op(den, aten.add.Tensor, 2)
    _same(type(one) is float and one == 1.0)
    (neg,) = _op(exponent, aten.exp.default, 1)
    (same_x,) = _op(neg, aten.neg.default, 1)
    clamp = None
    propagate = False
    if isinstance(x, Node) and x.target in (aten.where.self, aten.clamp_max.default):
        if same_x is x:
            alpha = 1.0
        else:
            selected_x, alpha = _op(same_x, aten.mul.Tensor, 2)
            _same(selected_x is x and type(alpha) is float)
        y, hi, propagate = _clamped_up(y)
        x, limit = _bound(x, upper=True, propagate_nan=propagate)
        _same(hi == limit and valid_gate_clamp((alpha, limit)))
        clamp = (alpha, limit)
    else:
        _same(same_x is x)
    x, dtype = _op(x, torch.ops.prims.convert_element_type.default, 2)
    _same(dtype == torch.float32)
    return x, y, clamp, propagate


def match_gated_columns(store: Node, env: CompileEnvironment) -> GatedColumns | None:
    """Require two adjacent equal panels and the actual output column coordinates."""
    args = store.args
    if (
        len(args) != 4
        or store.kwargs
        or not isinstance(args[1], (list, tuple))
        or len(args[1]) != 3
    ):
        return None
    _, row, col = args[1]
    # A store at ``[e, m.index, col]`` writes the rows of the tile ``m``.
    row = subscript_tile(row)
    aten = torch.ops.aten
    convert = torch.ops.prims.convert_element_type.default
    try:
        fused, dtype = args[2], torch.float32
        if isinstance(fused, Node) and fused.target is convert:
            fused, dtype = _op(fused, convert, 2)
            _same(dtype == torch.bfloat16)
        value = fused.meta.get("val") if isinstance(fused, Node) else None
        _same(isinstance(value, torch.Tensor) and value.dtype == torch.float32)
        gate, y = _op(fused, aten.mul.Tensor, 2)
        table = None
        if isinstance(gate, Node) and gate.target is memory_ops.load:
            lookup = match_bf16_panel_load(gate, env)
            _same(lookup is not None)
            assert lookup is not None
            table, x = lookup
            clamp = None
            propagate = False
            if isinstance(y, Node) and y.target is aten.add.Tensor:
                y, limit, propagate = _clamped_up(y)
                # The lookup supplies the complete gate factor. Only the
                # up panel's limit is consumed by this form of the pair.
                clamp = (1.0, limit)
                _same(valid_gate_clamp(clamp))
        else:
            x, y, clamp, propagate = _direct_gate_panels(gate, y)
        y, y_dtype = _op(y, convert, 2)
        _same(y_dtype == torch.float32)
        panels = match_paired_panels(x, y, row, col)
        _same(panels is not None)
        assert panels is not None
        return dataclasses.replace(
            panels,
            clamp=clamp,
            dtype=dtype,
            table=table,
            clamp_propagates_nan=propagate,
        )
    except _Mismatch:
        return None


def match_paired_panels(
    x: object, y: object, row: object, col: object
) -> GatedColumns | None:
    """``x`` and ``y`` as the BF16 views of the two panels of every rounded
    pair of a row tile, ``[rows, tile // 2]`` each, and ``col`` as the output
    columns of their gate. The result has no clamp and the FP32 dtype: its
    caller knows the gate."""
    aten = torch.ops.aten
    convert = torch.ops.prims.convert_element_type.default
    try:
        branches = []
        for i, view in enumerate((x, y)):
            side, shape = _op(view, aten.view.default, 2)
            _same(
                isinstance(shape, (tuple, list)) and len(shape) == 2 and shape[0] is row
            )
            pair, select = _op(side, operator.getitem, 2)
            _same(type(select) is int and select == i)
            branches.append((pair, shape[1]))
        (pair, size), other = branches
        _same(other == (pair, size))
        (panels,) = _op(pair, view_ops.split, 1)
        view, order = _op(panels, aten.permute.default, 2)
        _same(order == [0, 1, 3, 2])
        rounded, shape = _op(view, aten.view.default, 2)
        _same(
            isinstance(shape, (list, tuple))
            and len(shape) == 4
            and shape[0] is row
            and shape[2] == 2
        )
        _, dt = _op(rounded, convert, 2)
        _same(dt == torch.bfloat16)
        group = shape[3]
        _same(type(group) is int and group in (1, 2, 4, 8, 16))
        tile, step = _op(shape[1], operator.floordiv, 2)
        _same(type(step) is int and step == 2 * group)
        tile2, half = _op(size, operator.floordiv, 2)
        _same(tile is tile2 and type(half) is int and half == 2)
        iota, base = _op(col, aten.add.Tensor, 2)
        begin, half = _op(base, operator.floordiv, 2)
        (axis,) = _op(begin, tile_ops.tile_begin, 1)
        _same(axis is tile and type(half) is int and half == 2)
        _same(
            isinstance(iota, Node)
            and iota.target is torch.ops.prims.iota.default
            and iota.args == (size,)
        )
        kw = iota.kwargs
        _same(
            set(kw) == {"start", "step", "dtype", "device", "requires_grad"}
            and type(kw["start"]) is int
            and kw["start"] == 0
            and type(kw["step"]) is int
            and kw["step"] == 1
            and kw["dtype"] == torch.int32
            and kw["requires_grad"] is False
        )
        _same(isinstance(rounded, Node) and isinstance(tile, Node))
        return GatedColumns(group, rounded, tile, None, torch.float32)
    except _Mismatch:
        return None
