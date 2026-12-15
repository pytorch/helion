"""Window programs: a gated epilogue that quantizes its result again.

A batched block-scaled contraction with paired columns may gate its rounded
pairs and encode the gated values before it stores them: the kernel computes
one value from the two panels of every pair, views each row of these values
as windows of ``W``, reduces every window to one value (its peak), derives a
code and a factor from it, and stores the scaled values in a one-byte format
together with one code per window. MXFP8 block quantization of a GLU is the
instance this serves (32 values, an E8M0 code, E4M3 bytes): what the next
block-scaled contraction reads, with no kernel in between.

Neither the gate nor the quantization is matched as one fixed formula. Every
operator between the two panels and the two stores is admitted on its own
and recorded as one entry of ``WindowProgram.ops``, literals the wrapper
plan carries and the device template replays on the registers of the lane
that owns a window (``block_scaled_window_runtime``), each as the operation
the generic lowering emits for it. A value is one number per gated element
or one per window; ``amax`` over the window leads from the first kind to the
second, and a window value broadcasts back over its elements.
"""

from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import TYPE_CHECKING

import torch
from torch.fx import Node

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ...language.inline_asm_ops import inline_asm_elementwise
from ..inline_asm_constraints import input_constraint_codes
from ..inline_asm_constraints import output_constraint_codes
from .block_scaled_gated_columns import GatedColumns
from .block_scaled_gated_columns import match_paired_panels
from .block_scaled_provenance import IntegerRecipe
from .block_scaled_provenance import integer_recipe
from .block_scaled_provenance import subscript_tile

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..compile_environment import CompileEnvironment

# Capability markers: see the note in block_scaled_row_prefix. The second
# says the program holds the gate itself, whatever admitted operators it is.
BLOCK_SCALED_WINDOW_PROGRAM_ABI = 1
BLOCK_SCALED_WINDOW_GATE_ABI = 1
BLOCK_SCALED_WINDOW_BF16_LOOKUP_ABI = 1

# The coordinate a window takes in the recipe of a code's address.
WINDOW_AXIS = -1
# Gated values per window: what a lane's registers hold of its row, half the
# columns of an epilogue chunk (``cute_scaled_epilogue_n`` of 32 or 64).
WINDOWS = (16, 32)
MAX_OPS = 256
# One entry for every bit pattern of a rounded BF16 panel element.
BF16_TABLE_SIZE = 1 << 16

_DTYPES = {
    torch.float32: "float32",
    torch.int32: "int32",
    torch.uint8: "uint8",
    torch.bool: "bool",
    torch.float8_e4m3fn: "float8_e4m3fn",
}
# What the two stores hold: one byte per gated value and one per window.
PAYLOAD_DTYPE = "float8_e4m3fn"
CODE_DTYPE = "uint8"
_ASM_CODES = {"float32": "f", "int32": "r"}


@dataclass(frozen=True)
class WindowProgram:
    """A gate, the quantization of its windows and where its results go.

    ``ops`` entries are ``(operation, dtype, *operands)``; an operand is the
    index of an earlier entry, except the literal of ``const`` (an int, or
    the ``float.hex`` of a float), the shift of ``lshift`` and the text,
    constraints and operand indices of ``asm``. A ``lookup_bf16`` entry
    names a rounded panel and a slot in the read-only tensor arguments.
    Entries 0 and 1 are the two
    panels of a rounded pair, ``("in", "float32")`` each (``gated`` is their
    proof); ``payload`` and ``code`` index the two results.
    """

    window: int
    ops: tuple[tuple[object, ...], ...]
    payload: int
    code: int
    gated: GatedColumns
    payload_store: Node
    code_store: Node
    codes: torch.Tensor
    address: IntegerRecipe
    tables: tuple[torch.Tensor, ...]

    @property
    def literals(self) -> tuple[object, ...]:
        """What the wrapper plan carries: ``valid_window_program`` proves it."""
        return (self.window, self.ops, self.payload, self.code)


def _index(value: object, bound: int) -> bool:
    return type(value) is int and 0 <= value < bound


def _float_literal(value: object) -> bool:
    if type(value) is not str:
        return False
    try:
        float.fromhex(value)
    except (ValueError, OverflowError):
        return False
    return True


def window_op_rates(ops: Sequence[object], table_count: int = 0) -> list[bool] | None:
    """Whether each entry holds one value per element (True) or per window;
    None where an entry is not one the template replays."""
    names: list[str] = []
    dtypes: list[str] = []
    element: list[bool] = []
    table_slots: set[int] = set()
    for position, op in enumerate(ops):
        if (
            not isinstance(op, tuple)
            or len(op) < 2
            or type(op[0]) is not str
            or op[1] not in _DTYPES.values()
        ):
            return None
        name, dtype, *rest = op
        operands: tuple[int, ...] = ()
        if name == "in":
            if position > 1 or dtype != "float32" or rest:
                return None
        elif position < 2:
            return None
        elif name == "lookup_bf16":
            if (
                dtype != "float32"
                or len(rest) != 2
                or not _index(rest[0], 2)
                or not _index(rest[1], table_count)
            ):
                return None
            operands = (rest[0],)
            table_slots.add(rest[1])
        elif name == "const":
            if len(rest) != 1 or not (
                (dtype == "int32" and type(rest[0]) is int and abs(rest[0]) < 1 << 31)
                or (dtype == "float32" and _float_literal(rest[0]))
            ):
                return None
        elif name == "asm":
            if len(rest) != 3:
                return None
            text, constraints, given = rest
            if (
                type(text) is not str
                or type(constraints) is not str
                or not isinstance(given, tuple)
                or not 0 < len(given) <= 4
                or dtype not in _ASM_CODES
                or not all(_index(i, position) for i in given)
                or any(dtypes[i] not in _ASM_CODES for i in given)
                or "+" in constraints
                or output_constraint_codes(constraints) != [_ASM_CODES[dtype]]
                or input_constraint_codes(constraints)
                != [_ASM_CODES[dtypes[i]] for i in given]
            ):
                return None
            operands = given
        elif name == "lshift":
            if (
                len(rest) != 2
                or not _index(rest[0], position)
                or not _index(rest[1], 32)
                or dtype != "int32"
                or dtypes[rest[0]] != "int32"
            ):
                return None
            operands = (rest[0],)
        else:
            if not all(_index(i, position) for i in rest):
                return None
            operands = tuple(rest)
            given = [dtypes[i] for i in operands]
            unary = dtype == "float32" and given == ["float32"]
            # The generic lowering contracts a product into the sum or the
            # difference that reads it (``fuse_fma``), a replay does not:
            # FP32 values add where neither is a product, and ``fma`` is
            # the contraction the source asks for (``torch.addcmul``).
            summed = given == [dtype, dtype] and (
                dtype == "int32"
                or (dtype == "float32" and all(names[i] != "mul" for i in operands))
            )
            if not {
                "isnan": dtype == "bool" and given == ["float32"],
                "abs": unary,
                "neg": unary,
                "exp": unary,
                "tanh": unary,
                "reciprocal": unary,
                "amax": unary and element[operands[0]],
                "where": dtype in ("float32", "int32")
                and given == ["bool", dtype, dtype],
                "mul": dtype in ("float32", "int32") and given == [dtype, dtype],
                "div": dtype == "float32" and given == ["float32", "float32"],
                "fma": dtype == "float32" and given == ["float32"] * 3,
                "add": summed,
                "sub": summed,
                "eq": dtype == "bool" and given == ["int32", "int32"],
                "lt": dtype == "bool" and given == ["float32", "float32"],
                "gt": dtype == "bool" and given == ["float32", "float32"],
                "clamp_min": dtype == "float32" and given == ["float32", "float32"],
                "clamp_max": dtype == "float32" and given == ["float32", "float32"],
                "cast": (given, dtype)
                in ((["int32"], CODE_DTYPE), (["float32"], PAYLOAD_DTYPE)),
            }.get(name, False):
                return None
        names.append(name)
        dtypes.append(dtype)
        element.append(
            name == "in" or (name != "amax" and any(element[i] for i in operands))
        )
    return element if len(table_slots) == table_count else None


def valid_window_program(literals: object, table_count: int = 0) -> bool:
    """The wrapper's proof of ``WindowProgram.literals``: a straight-line
    program of typed entries on the two panels of a pair whose payload is
    one E4M3 byte per element and whose code is one byte per window."""
    if not isinstance(literals, tuple) or len(literals) != 4:
        return False
    window, ops, payload, code = literals
    if (
        window not in WINDOWS
        or not isinstance(ops, tuple)
        or not 2 < len(ops) <= MAX_OPS
        or ops[1] != ("in", "float32")
        or not _index(payload, len(ops))
        or not _index(code, len(ops))
    ):
        return False
    element = window_op_rates(ops, table_count)
    return (
        element is not None
        and ops[payload][:2] == ("cast", PAYLOAD_DTYPE)
        and element[payload]
        and ops[code][1] == CODE_DTYPE
        and not element[code]
    )


class _Mismatch(Exception):
    pass


def _same(ok: object) -> None:
    if not ok:
        raise _Mismatch


def _op(value: object, target: object, count: int) -> tuple:
    _same(
        isinstance(value, Node)
        and value.target is target
        and len(value.args) == count
        and not value.kwargs
    )
    assert isinstance(value, Node)
    return value.args


# The shape of a value: (rows, tile // 2), one per element of the gate
# before its rows are viewed as windows; (R, W), one per element; (R,) or
# (R, 1), one per window; a scalar constant. R is the rows times the windows
# of a row.
_PANEL, _ELEMENT, _FLAT, _COLUMN = "panel", "element", "flat", "column"
_SCALAR = "scalar"
_UNARY = {
    torch.ops.aten.isnan.default: "isnan",
    torch.ops.aten.abs.default: "abs",
    torch.ops.aten.neg.default: "neg",
    torch.ops.aten.exp.default: "exp",
    torch.ops.aten.tanh.default: "tanh",
    torch.ops.aten.reciprocal.default: "reciprocal",
}
_BINARY: dict[object, str] = {
    torch.ops.aten.mul.Tensor: "mul",
    torch.ops.aten.add.Tensor: "add",
    torch.ops.aten.sub.Tensor: "sub",
}
# ``x op literal``, by the dtype of the literal.
_COMPARE = {
    torch.ops.aten.eq.Scalar: ("eq", "int32"),
    torch.ops.aten.lt.Scalar: ("lt", "float32"),
    torch.ops.aten.gt.Scalar: ("gt", "float32"),
}


def _broadcast(*forms: str) -> str:
    """The form of an elementwise result, as torch broadcasts these shapes."""
    given = {form for form in forms if form != _SCALAR}
    _same(given in ({_PANEL}, {_ELEMENT}, {_FLAT}, {_COLUMN}, {_ELEMENT, _COLUMN}))
    return _ELEMENT if _ELEMENT in given else given.pop()


class _Pending(Exception):
    """An operand of the node in translation has no entry yet."""

    def __init__(self, node: Node) -> None:
        self.node = node


class _Builder:
    """Translate the nodes between the two panels and the two stores into
    entries; a node is an entry's index and the form it has there."""

    def __init__(
        self, rows: Node, tile: Node, window: int, env: CompileEnvironment
    ) -> None:
        self.rows, self.tile, self.window = rows, tile, window
        self.env = env
        self.ops: list[tuple[object, ...]] = [("in", "float32")] * 2
        self.memo: dict[Node, tuple[int, str]] = {}
        # The node each panel enters as: ``match_paired_panels`` proves them.
        self.sides: dict[int, Node] = {}
        self.tables: dict[torch.Tensor, int] = {}

    def panel(self, view: Node) -> int:
        half, _shape = _op(view, torch.ops.aten.view.default, 2)
        _pair, side = _op(half, operator.getitem, 2)
        _same(type(side) is int and side in (0, 1))
        _same(self.sides.setdefault(side, view) is view)
        return side

    def lookup(self, node: Node) -> tuple[int, str]:
        """An unmasked table read at the unsigned BF16 encoding of a panel."""
        aten = torch.ops.aten
        source, indices, mask, eviction = _op(node, memory_ops.load, 4)
        _same(
            isinstance(source, Node)
            and source.target is _tracing_ops._host_tensor
            and isinstance(indices, (tuple, list))
            and len(indices) == 1
            and mask is None
            and eviction is None
        )
        assert isinstance(source, Node)
        table = source.meta.get("val")
        _same(
            isinstance(table, torch.Tensor)
            and table.ndim == 1
            and table.dtype == torch.float32
            and self.env.keyed_hint(table.shape[0]) == BF16_TABLE_SIZE
            and self.env.keyed_hint(table.stride(0)) == 1
            and self.env.tensor_input_source(table) is not None
        )
        widened, mask_bits = _op(indices[0], aten.bitwise_and.Scalar, 2)
        _same(type(mask_bits) is int and mask_bits == BF16_TABLE_SIZE - 1)
        bits, to = _op(widened, torch.ops.prims.convert_element_type.default, 2)
        _same(to == torch.int32)
        if isinstance(bits, Node) and bits.target is aten.alias.default:
            (bits,) = _op(bits, aten.alias.default, 1)
        view, to = _op(bits, aten.view.dtype, 2)
        _same(to == torch.int16)
        assert isinstance(table, torch.Tensor)
        side = self.panel(view)
        slot = self.tables.setdefault(table, len(self.tables))
        return self.emit("lookup_bf16", "float32", side, slot), _PANEL

    def emit(self, *entry: object) -> int:
        _same(len(self.ops) < MAX_OPS)
        self.ops.append(entry)
        return len(self.ops) - 1

    def constant(self, value: object, dtype: str) -> tuple[int, str]:
        if dtype == "float32":
            _same(type(value) in (int, float))
            assert isinstance(value, (int, float))
            return self.emit("const", dtype, float(value).hex()), _SCALAR
        _same(dtype == "int32" and type(value) is int)
        return self.emit("const", dtype, value), _SCALAR

    def operand(self, value: object, dtype: str) -> tuple[int, str]:
        if isinstance(value, Node):
            return self.value(value)
        return self.constant(value, dtype)

    def value(self, node: object) -> tuple[int, str]:
        """The entry of ``node``. Inside ``translate`` an operand that has
        no entry yet is handed back to ``build``, which translates it first:
        the depth of a program is no depth of this interpreter's stack."""
        _same(isinstance(node, Node) and node.op == "call_function")
        assert isinstance(node, Node)
        if node not in self.memo:
            raise _Pending(node)
        return self.memo[node]

    def build(self, node: object) -> tuple[int, str]:
        """``value`` of a node whose operands may have no entries yet."""
        pending = [node]
        while pending:
            top = pending[-1]
            _same(isinstance(top, Node) and top.op == "call_function")
            assert isinstance(top, Node)
            if top in self.memo:
                pending.pop()
                continue
            # More operations than a program holds wait for an operand.
            _same(len(pending) <= 2 * MAX_OPS)
            mark = len(self.ops)
            try:
                self.memo[top] = self.translate(top)
            except _Pending as wait:
                # Entries of this attempt: it runs again behind its operand.
                del self.ops[mark:]
                pending.append(wait.node)
        assert isinstance(node, Node)
        return self.memo[node]

    def translate(self, node: Node) -> tuple[int, str]:
        aten = torch.ops.aten
        target = node.target
        result = node.meta.get("val")
        _same(isinstance(result, torch.Tensor) and result.dtype in _DTYPES)
        assert isinstance(result, torch.Tensor)
        dtype = _DTYPES[result.dtype]
        if target is memory_ops.load:
            return self.lookup(node)
        if target is aten.view.default:
            # The gate, one window per row of the view: W values of one
            # output row, in column order.
            source, shape = _op(node, aten.view.default, 2)
            _same(isinstance(shape, (list, tuple)) and len(shape) == 2)
            count, width = shape
            _same(type(width) is int and width == self.window)
            rows, windows = _op(count, operator.mul, 2)
            tile, step = _op(windows, operator.floordiv, 2)
            _same(
                rows is self.rows
                and tile is self.tile
                and type(step) is int
                and step == 2 * self.window
                and dtype == "float32"
            )
            index, form = self.value(source)
            _same(form == _PANEL)
            return index, _ELEMENT
        if target is aten.full.default:
            # A constant in the shape of a panel.
            _same(len(node.args) == 2)
            shape, literal = node.args
            _same(
                isinstance(shape, (list, tuple))
                and len(shape) == 2
                and shape[0] is self.rows
                and _op(shape[1], operator.floordiv, 2) == (self.tile, 2)
                and set(node.kwargs) == {"dtype", "layout", "device", "pin_memory"}
                and node.kwargs["dtype"] == torch.float32
                and node.kwargs["layout"] == torch.strided
                and type(literal) is float
            )
            return self.constant(literal, dtype)
        if target is _tracing_ops._mask_to:
            # The planner admits whole windows of live rows only, so the
            # fill of a partial tile reaches no stored result.
            value, _fill = _op(node, _tracing_ops._mask_to, 2)
            return self.value(value)
        if target is aten.slice.Tensor:
            value, dim, start, stop = _op(node, aten.slice.Tensor, 4)
            _same(dim == 0 and start == 0 and type(stop) is int and stop >= 1 << 62)
            index, form = self.value(value)
            _same(form == _FLAT)
            return index, form
        if target is aten.unsqueeze.default:
            # One value per window meets the window's elements.
            value, dim = _op(node, aten.unsqueeze.default, 2)
            index, form = self.value(value)
            _same(dim == 1 and form == _FLAT)
            return index, _COLUMN
        if target is aten.scalar_tensor.default:
            _same(
                len(node.args) == 1
                and set(node.kwargs) == {"dtype", "layout", "device"}
                and node.kwargs["dtype"] == result.dtype
                and node.kwargs["layout"] == torch.strided
                and result.ndim == 0
            )
            return self.constant(node.args[0], dtype)
        if target is aten.amax.default:
            value, dims = _op(node, aten.amax.default, 2)
            index, form = self.value(value)
            _same(dims == [1] and form == _ELEMENT)
            return self.emit("amax", dtype, index), _FLAT
        if target in _UNARY:
            (value,) = _op(node, target, 1)
            index, form = self.value(value)
            return self.emit(_UNARY[target], dtype, index), form
        if target is aten.where.self:
            (cond, cf), (a, af), (b, bf) = (
                self.value(arg) for arg in _op(node, aten.where.self, 3)
            )
            return self.emit("where", dtype, cond, a, b), _broadcast(cf, af, bf)
        binary = _BINARY.get(target)
        if binary is not None:
            (a, af), (b, bf) = (
                self.operand(arg, dtype) for arg in _op(node, target, 2)
            )
            return self.emit(binary, dtype, a, b), _broadcast(af, bf)
        if target is aten.div.Tensor:
            # A quotient of two values: a literal divisor multiplies by its
            # reciprocal in the generic lowering.
            (a, af), (b, bf) = (self.value(arg) for arg in _op(node, target, 2))
            return self.emit("div", dtype, a, b), _broadcast(af, bf)
        if target is aten.addcmul.default:
            # ``c + a * b`` rounded once.
            (c, cf), (a, af), (b, bf) = (
                self.value(arg) for arg in _op(node, target, 3)
            )
            return self.emit("fma", dtype, a, b, c), _broadcast(af, bf, cf)
        if target is aten.__lshift__.Scalar:
            value, shift = _op(node, aten.__lshift__.Scalar, 2)
            index, form = self.value(value)
            return self.emit("lshift", dtype, index, shift), form
        if target in _COMPARE:
            value, other = _op(node, target, 2)
            index, form = self.value(value)
            name, literal = _COMPARE[target]
            bound, _ = self.constant(other, literal)
            return self.emit(name, dtype, index, bound), form
        if target in (aten.clamp_min.default, aten.clamp_max.default):
            value, limit = _op(node, target, 2)
            index, form = self.value(value)
            bound, _ = self.constant(limit, "float32")
            name = "clamp_min" if target is aten.clamp_min.default else "clamp_max"
            return self.emit(name, dtype, index, bound), form
        if target is torch.ops.prims.convert_element_type.default:
            value, to = _op(node, torch.ops.prims.convert_element_type.default, 2)
            _same(to == result.dtype)
            if to == torch.float32:
                # One panel of the rounded pairs, as its FP32 values.
                return self.panel(value), _PANEL
            index, form = self.value(value)
            return self.emit("cast", dtype, index), form
        if target is inline_asm_elementwise:
            asm, constraints, args, to, pure, pack = _op(
                node, inline_asm_elementwise, 6
            )
            _same(
                isinstance(args, (list, tuple))
                and to == result.dtype
                and pure is True
                and pack == 1
            )
            values = [self.value(arg) for arg in args]
            operands = tuple(index for index, _ in values)
            form = _broadcast(*(form for _, form in values))
            return self.emit("asm", dtype, asm, constraints, operands), form
        raise _Mismatch


def _window_coordinate(node: Node, tile: Node, window: int) -> bool:
    """``tile.begin // (2 W) + arange(tile.block_size // (2 W))``: the
    windows of this column tile, counted over the whole row."""
    aten = torch.ops.aten
    try:
        iota, base = _op(node, aten.add.Tensor, 2)
        begin, step = _op(base, operator.floordiv, 2)
        (axis,) = _op(begin, tile_ops.tile_begin, 1)
        _same(axis is tile and type(step) is int and step == 2 * window)
        _same(
            isinstance(iota, Node)
            and iota.target is torch.ops.prims.iota.default
            and len(iota.args) == 1
        )
        assert isinstance(iota, Node)
        count, step = _op(iota.args[0], operator.floordiv, 2)
        _same(count is tile and type(step) is int and step == 2 * window)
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
    except _Mismatch:
        return False
    return True


_ROW, _WINDOW = "row", "window"


def _address_dims(
    address: object, rows: Node, window: Node
) -> tuple[str | None, ...] | None:
    """Which coordinate each dim of a code's address varies along: the row
    of the tile ``rows``, the ``window`` coordinate, or neither. None for an
    address this cannot follow, or one dim of which varies along both.

    The recipe of an address forgets its subscripts: ``row[:, None]`` and
    ``row[None, :]`` are the same coordinate. The consumer stores the code
    of row ``r`` and window ``w`` at the address of ``(r, w)``, which is the
    source's store only where the address tile has its rows along the first
    dim and its windows along the second, like the codes it is stored with.
    """
    memo: dict[Node, tuple[str | None, ...] | None] = {}

    def dims(value: object) -> tuple[str | None, ...] | None:
        if type(value) is int:
            return ()
        if not isinstance(value, Node):
            return None
        if value not in memo:
            memo[value] = None
            memo[value] = follow(value)
        return memo[value]

    def follow(node: Node) -> tuple[str | None, ...] | None:
        if node is window:
            return (_WINDOW,)
        if node.target is tile_ops.tile_index:
            return (_ROW,) if node.args == (rows,) else None
        if node.target in (memory_ops.load, view_ops.subscript):
            # A subscript of ``None`` and ``:`` alone, as the recipe admits.
            inner, indices = dims(node.args[0]), node.args[1]
            if inner is None or not isinstance(indices, (list, tuple)):
                return None
            out: list[str | None] = []
            taken = 0
            for item in indices:
                if item is None:
                    out.append(None)
                elif item == slice(None) and taken < len(inner):
                    out.append(inner[taken])
                    taken += 1
                else:
                    return None
            return (*out, *inner[taken:])
        if node.target is torch.ops.prims.convert_element_type.default:
            return dims(node.args[0])
        if node.target in (_tracing_ops._get_symnode, torch.ops.aten.sym_size.int):
            return ()
        if len(node.args) != 2:
            return None
        # An operation of two operands, broadcast from the last dim.
        left, right = dims(node.args[0]), dims(node.args[1])
        if left is None or right is None:
            return None
        out = []
        for back in range(1, max(len(left), len(right)) + 1):
            one = left[-back] if back <= len(left) else None
            other = right[-back] if back <= len(right) else None
            if one is not None and other is not None and one != other:
                return None
            out.append(other if one is None else one)
        return tuple(reversed(out))

    return dims(address)


def match_window_program(
    stores: Sequence[Node], env: CompileEnvironment
) -> WindowProgram | None:
    """Two stores of one gate of paired columns, quantized, under one batch
    and one row mask: its bytes at the gate's own output columns, and one
    code per window."""
    aten = torch.ops.aten

    def indexed(store: Node) -> Sequence[object] | None:
        index = store.args[1] if len(store.args) == 4 and not store.kwargs else None
        return index if isinstance(index, (list, tuple)) else None

    indices = [(store, indexed(store)) for store in stores]
    wide = [(s, i) for s, i in indices if i is not None and len(i) == 3]
    narrow = [(s, i) for s, i in indices if i is not None and len(i) == 2]
    if len(stores) != 2 or len(wide) != 1 or len(narrow) != 1:
        return None
    (payload_store, (batch, rows, col)), (code_store, (code_batch, address)) = (
        wide[0],
        narrow[0],
    )
    # A payload stored at ``[e, m.index, col]`` writes the rows of the tile
    # ``m``.
    rows = subscript_tile(rows)
    target = code_store.args[0]
    codes = target.meta.get("val") if isinstance(target, Node) else None
    try:
        _same(
            isinstance(rows, Node)
            and isinstance(batch, Node)
            and code_batch is batch
            and code_store.args[3] is payload_store.args[3]
            and target is not payload_store.args[0]
            and isinstance(codes, torch.Tensor)
            and codes.ndim == 2
            and _DTYPES.get(codes.dtype) == CODE_DTYPE
        )
        assert isinstance(rows, Node) and isinstance(codes, torch.Tensor)
        # ``payload.view(rows, tile // 2)`` and ``code.view(rows, tile // 2W)``.
        payload, shape = _op(payload_store.args[2], aten.view.default, 2)
        _same(isinstance(shape, (list, tuple)) and len(shape) == 2)
        _same(shape[0] is rows)
        tile, half = _op(shape[1], operator.floordiv, 2)
        _same(isinstance(tile, Node) and type(half) is int and half == 2)
        assert isinstance(tile, Node)
        code, shape = _op(code_store.args[2], aten.view.default, 2)
        _same(isinstance(shape, (list, tuple)) and len(shape) == 2)
        _same(shape[0] is rows)
        count_tile, step = _op(shape[1], operator.floordiv, 2)
        _same(count_tile is tile and type(step) is int and step % 2 == 0)
        window = step // 2
        _same(window in WINDOWS)
        builder = _Builder(rows, tile, window, env)
        payload_index, payload_form = builder.build(payload)
        code_index, code_form = builder.build(code)
        _same(payload_form == _ELEMENT and code_form in (_FLAT, _COLUMN))
        gated = match_paired_panels(
            builder.sides.get(0), builder.sides.get(1), rows, col
        )
        _same(gated is not None)
        assert gated is not None
        # The gate's columns are the tile the payload and its windows are
        # viewed by: the consumer numbers windows from that tile's origin.
        _same(gated.column_tile is tile)
        ops = tuple(builder.ops)
        _same(
            valid_window_program(
                (window, ops, payload_index, code_index), len(builder.tables)
            )
        )
        # The address of a code: a recipe of its row and its window.
        leaves: dict[Node, IntegerRecipe] = {}
        pending: list[object] = [address]
        seen: set[Node] = set()
        while pending:
            node = pending.pop()
            if not isinstance(node, Node) or node in seen:
                continue
            seen.add(node)
            _same(len(seen) <= MAX_OPS)
            if _window_coordinate(node, tile, window):
                leaves[node] = IntegerRecipe("coordinate", value=WINDOW_AXIS, bits=32)
            else:
                pending.extend(node.all_input_nodes)
        _same(len(leaves) == 1)
        recipe = integer_recipe(address, env, subscript=True, leaves=leaves)
        _same(recipe is not None)
        assert recipe is not None
        # The recipe says what the address is made of, not which way its
        # tile lies: rows along the first dim, windows along the second.
        (leaf,) = leaves
        _same(_address_dims(address, rows, leaf) == (_ROW, _WINDOW))
    except _Mismatch:
        return None
    return WindowProgram(
        window,
        ops,
        payload_index,
        code_index,
        gated,
        payload_store,
        code_store,
        codes,
        recipe,
        tuple(builder.tables),
    )
