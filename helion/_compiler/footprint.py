"""Symbolic footprints of memory accesses.

A footprint gives, per dimension of the tensor view an access indexes, the
indices one task may touch: a ``Range`` whose bounds are expressions in the
task's coordinates (``coordinate_axis_symbol``) and the kernel's sizes.  It is
evaluated once per access and domain from the memory op's own FX index graph,
the graph codegen lowers, so every reader of an access's place agrees with the
code.  A range is ``exact`` (the values ``lo + step * k < hi``), ``bounded`` (a
superset of the values in ``[lo, hi)``) or ``data`` (a loaded index: the whole
dimension).  ``Footprint.must`` holds when the touched set equals the box of
the ranges for every task: no explicit mask, every range exact, no two
dimensions varying along one lane axis (a diagonal).

Integer division is ``FloorDiv`` / ``PythonMod`` only, built structurally; no
decision depends on SymPy simplifying a quotient.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import operator
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast

import sympy
import torch
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import PythonMod

from . import tile_dependency
from .compile_environment import CompileEnvironment
from .host_function import HostFunction
from .tile_dependency import _is_provably_nonnegative
from .tile_dependency import coordinate_axis_symbol
from .variable_origin import BlockSizeOrigin
from .variable_origin import GridOrigin
from .variable_origin import TileCountOrigin
from .variable_origin import TileEndOrigin
from .variable_origin import TileExtentOrigin
from .variable_origin import TileIdOrigin

if TYPE_CHECKING:
    from collections.abc import Callable

    from .tile_dependency import CoordinateDomain
    from .tile_dependency import CoordinateRelation
    from .tile_dependency import Incidence
    from .tile_dependency import TileAccess

Kind = Literal["exact", "bounded", "data"]
_ATEN = torch.ops.aten
_ARITHMETIC = {
    _ATEN.add.Tensor: "add",
    _ATEN.add.Scalar: "add",
    _ATEN.sub.Tensor: "sub",
    _ATEN.sub.Scalar: "sub",
    _ATEN.mul.Tensor: "mul",
    _ATEN.mul.Scalar: "mul",
    _ATEN.floor_divide.default: "floordiv",
    _ATEN.floor_divide.Scalar: "floordiv",
    _ATEN.remainder.Scalar: "mod",
    _ATEN.remainder.Tensor: "mod",
    _ATEN.minimum.default: "min",
    _ATEN.maximum.default: "max",
    operator.add: "add",
    operator.sub: "sub",
    operator.mul: "mul",
    operator.floordiv: "floordiv",
    operator.mod: "mod",
}
_VIEWS = (
    _ATEN.view.default,
    _ATEN.reshape.default,
    _ATEN._unsafe_view.default,
    _ATEN.squeeze.dim,
    _ATEN.squeeze.default,
    _ATEN.permute.default,
)
_PASS_THROUGH = ("clone", "alias", "detach", "_new_var", "lift_fresh_copy")
_CASTS = ("convert_element_type", "_to_copy")
# Values computed from tensor data: an index they feed is data-dependent.
_DATA = ("_reduce", "reduce", "amin", "amax", "sum", "getitem", "argmax", "argmin")


class Unsupported(Exception):
    """An index the footprint rules do not model (the reason is the message)."""


@dataclasses.dataclass(frozen=True)
class Range:
    """Index values along one dimension, also below ``cap`` when it is set (a
    tile clipped at its loop's end keeps its unclipped ``hi``, so its width
    stays a number).  ``axes``: the axes of the index tensor (counted from
    the right, -1 last) the values vary along; ranges varying along disjoint
    axes add as an outer sum."""

    lo: sympy.Expr
    hi: sympy.Expr
    step: int = 1
    kind: Kind = "exact"
    axes: frozenset[int] = frozenset()
    cap: sympy.Expr | None = None

    @property
    def point(self) -> bool:
        """One value per task."""
        return self.kind == "exact" and not self.axes

    @property
    def end(self) -> sympy.Expr:
        """The values' exclusive bound, clip included."""
        return self.hi if self.cap is None else sympy.Min(self.hi, self.cap)

    def folded(self) -> Range:
        """The same values with the clip in ``hi``."""
        return dataclasses.replace(self, hi=self.end, cap=None)

    @staticmethod
    def at(value: sympy.Expr | int) -> Range:
        value = sympy.sympify(value)
        return Range(value, value + 1)


@dataclasses.dataclass(frozen=True)
class Footprint:
    """Per dimension of the access's view, the indices a task may touch;
    ``must``: the box of the ranges is exactly what every task touches."""

    dims: tuple[Range, ...]
    must: bool


def _join(*kinds: Kind) -> Kind:
    if "data" in kinds:
        return "data"
    return "bounded" if "bounded" in kinds else "exact"


def _hull(first: Range, second: Range) -> Range:
    return Range(
        sympy.Min(first.lo, second.lo),
        sympy.Max(first.end, second.end),
        1,
        _join("bounded", first.kind, second.kind),
        first.axes | second.axes,
    )


def _nonnegative(expression: sympy.Expr | int) -> bool:
    return _is_provably_nonnegative(sympy.sympify(expression), None)


def _holds(expression: sympy.Expr | int, domain: CoordinateDomain | None) -> bool:
    """``expression >= 0`` for every task of ``domain`` (its coordinates
    bounded by their counts)."""
    from .tile_dependency import _full_bounds
    from .tile_dependency import _logical_expression_bounds

    expression = sympy.sympify(expression)
    if _nonnegative(expression):
        return True
    if domain is None or expression.has(PythonMod):
        return False
    bounds = _logical_expression_bounds(expression, domain, _full_bounds(domain))
    return bounds is not None and _nonnegative(bounds[0])


def _terms(expression: sympy.Expr) -> tuple[sympy.Expr, ...]:
    """The summands of ``expression`` expanded."""
    return cast("tuple[sympy.Expr, ...]", sympy.Add.make_args(sympy.expand(expression)))


def _split_multiples(
    expression: sympy.Expr, unit: int
) -> tuple[sympy.Expr, sympy.Expr, int, int] | None:
    """``expression = unit * outer + g * rest + remainder``: ``g`` the largest
    divisor of ``unit`` dividing every coefficient of ``rest``, ``0 <= rest's
    constant < unit / g`` and ``0 <= remainder < g`` (``rest`` is 0 for a
    constant); None for a non-integer coefficient."""
    outer: list[sympy.Expr] = []
    rest: list[tuple[int, sympy.Expr]] = []
    constant = 0
    for term in _terms(expression):
        coefficient, factor = term.as_coeff_Mul()
        if not coefficient.is_Integer:
            return None
        c = int(coefficient)
        if factor == 1:
            constant += c
        elif c % unit == 0:
            # pyrefly: ignore [unsupported-operation]
            outer.append((c // unit) * factor)
        else:
            rest.append((c, factor))
    quotient, constant = divmod(constant, unit)
    outer.append(sympy.Integer(quotient))
    if not rest:
        return sympy.Add(*outer), sympy.Integer(0), unit, constant
    g = math.gcd(unit, *(c for c, _factor in rest))
    shift, remainder = divmod(constant, g)
    return (
        sympy.Add(*outer),
        # pyrefly: ignore [unsupported-operation]
        sympy.Add(*((c // g) * factor for c, factor in rest)) + shift,
        g,
        remainder,
    )


def _floordiv(expression: sympy.Expr, unit: int) -> sympy.Expr:
    """``expression // unit`` in a normal form, built from integer identities
    only: terms that are multiples of ``unit`` leave the quotient, and a
    common factor ``g`` of the rest that divides ``unit`` cancels
    (``(g c + r) // (g m) = c // m`` for ``0 <= r < g``)."""
    split = _split_multiples(expression, unit) if unit > 1 else None
    if split is None:
        return (
            sympy.expand(expression)
            if unit == 1
            else cast("sympy.Expr", FloorDiv(expression, unit))
        )
    outer, rest, g, _remainder = split
    if rest == 0:
        return outer
    quotient, shift = sympy.Integer(0), sympy.Integer(0)
    if g == 1:
        for term in sympy.Add.make_args(rest):
            if term.is_Integer:
                shift = term
            elif term.func is FloorDiv and term.args[1].is_Integer and quotient == 0:
                quotient = term
            else:
                quotient = None
                break
    if quotient:
        # (y // a + c) // m = (y + a c) // (a m)
        numerator, divisor = cast("tuple[sympy.Expr, sympy.Integer]", quotient.args)
        # pyrefly: ignore [unsupported-operation]
        return outer + _floordiv(numerator + divisor * shift, int(divisor) * unit)
    # pyrefly: ignore [unsupported-operation]
    return outer + FloorDiv(rest, unit // g)


def _mod(expression: sympy.Expr, unit: int) -> sympy.Expr:
    """``expression % unit`` in the normal form of ``_floordiv``:
    ``(g c + r) % (g m) = g (c % m) + r``; a remainder by a multiple of ``m``
    inside ``c`` is its dividend (``(k (x % (j m))) % m = (k x) % m``)."""
    split = _split_multiples(expression, unit) if unit > 1 else None
    if split is None:
        return (
            sympy.Integer(0)
            if unit == 1
            else cast("sympy.Expr", PythonMod(expression, unit))
        )
    _outer, rest, g, remainder = split
    if rest == 0:
        return sympy.Integer(remainder)
    m = unit // g
    rest = sympy.expand(
        rest.replace(
            lambda node: (
                node.func is PythonMod
                and node.args[1].is_Integer
                and int(node.args[1]) % m == 0
            ),
            lambda node: node.args[0],
        )
    )
    # pyrefly: ignore [unsupported-operation]
    return g * cast("sympy.Expr", PythonMod(rest, m)) + remainder


def _coefficient_multiple(expression: sympy.Expr, unit: int) -> bool:
    """Every term of ``expression`` (expanded) is an integer multiple of
    ``unit``: a structural proof that ``expression % unit == 0``."""
    for term in _terms(expression):
        coefficient, _rest = term.as_coeff_Mul()
        if not coefficient.is_Integer or int(coefficient) % unit:
            return False
    return True


def _width(item: Range) -> sympy.Expr | None:
    """``hi - lo`` (the clip aside) when it is a number."""
    # pyrefly: ignore [unsupported-operation]
    width = sympy.expand(item.hi - item.lo)
    return width if width.is_Integer else None


def _arithmetic(operation: str, first: Range, second: Range) -> Range:
    """The values of ``first <operation> second`` element-wise."""
    if not (second.point and operation in ("add", "sub", "mul", "floordiv")):
        first = first.folded()
    if not (first.point and operation in ("add", "mul")):
        second = second.folded()
    kind = _join(first.kind, second.kind)
    axes = first.axes | second.axes
    if kind == "data":
        return Range(sympy.Integer(0), sympy.Integer(0), 1, "data", axes)
    if operation in ("min", "max"):
        if first.point and second.point:
            function = sympy.Min if operation == "min" else sympy.Max
            return Range.at(function(first.lo, second.lo))
        return _hull(first, second)
    if operation == "sub":
        if not second.point:
            return Range(
                # pyrefly: ignore [unsupported-operation]
                first.lo - second.hi + 1,
                # pyrefly: ignore [unsupported-operation]
                first.hi - second.lo,
                1,
                "bounded",
                axes,
            )
        second = Range.at(-second.lo)
        operation = "add"
    if operation == "add":
        if first.point or second.point:
            point, other = (first, second) if first.point else (second, first)
            return Range(
                # pyrefly: ignore [unsupported-operation]
                other.lo + point.lo,
                # pyrefly: ignore [unsupported-operation]
                other.hi + point.lo,
                other.step,
                other.kind,
                other.axes,
                # pyrefly: ignore [unsupported-operation]
                None if other.cap is None else other.cap + point.lo,
            )
        exact = False
        if kind == "exact" and not first.axes & second.axes:
            # An outer sum: dense when one run is dense and at least as wide
            # as the other's step.
            for dense, other in ((first, second), (second, first)):
                width = _width(dense)
                if dense.step == 1 and (
                    # pyrefly: ignore [unsupported-operation]
                    other.step == 1 or (width is not None and width >= other.step)
                ):
                    exact = True
        return Range(
            # pyrefly: ignore [unsupported-operation]
            first.lo + second.lo,
            # pyrefly: ignore [unsupported-operation]
            first.hi + second.hi - 1,
            1,
            "exact" if exact else "bounded",
            axes,
        )
    if operation == "mul":
        if first.point and second.point:
            # pyrefly: ignore [unsupported-operation]
            return Range.at(first.lo * second.lo)
        if first.point:
            first, second = second, first
        if not second.point:
            raise Unsupported("a product of two varying indices")
        factor = second.lo
        if factor.is_Integer and int(factor) >= 1:
            k = int(factor)
            return Range(
                # pyrefly: ignore [unsupported-operation]
                first.lo * k,
                # pyrefly: ignore [unsupported-operation]
                (first.hi - 1) * k + 1,
                first.step * k,
                first.kind,
                axes,
                # pyrefly: ignore [unsupported-operation]
                None if first.cap is None else (first.cap - 1) * k + 1,
            )
        first = first.folded()
        if _nonnegative(factor) and _nonnegative(first.lo):
            return Range(
                # pyrefly: ignore [unsupported-operation]
                first.lo * factor,
                # pyrefly: ignore [unsupported-operation]
                (first.hi - 1) * factor + 1,
                1,
                _join("bounded", first.kind),
                axes,
            )
        raise Unsupported("a product by a factor of unknown sign")
    assert operation in ("floordiv", "mod")
    if not (second.point and second.lo.is_Integer and int(second.lo) >= 1):
        raise Unsupported(f"{operation} by a non-constant")
    k = int(second.lo)
    if first.point:
        function = _floordiv if operation == "floordiv" else _mod
        return Range.at(function(first.lo, k))
    if operation == "floordiv":
        if first.kind == "exact" and first.step % k == 0:
            step, kind = first.step // k, first.kind
        else:
            step, kind = 1, first.kind if first.step == 1 else "bounded"
        return Range(
            _floordiv(first.lo, k),
            # pyrefly: ignore [unsupported-operation]
            _floordiv(first.hi - 1, k) + 1,
            step,
            kind,
            axes,
            # pyrefly: ignore [unsupported-operation]
            None if first.cap is None else _floordiv(first.cap - 1, k) + 1,
        )
    first = first.folded()
    width = _width(first)
    if first.step == 1 and width is not None and int(width) >= k:
        return Range(sympy.Integer(0), sympy.Integer(k), 1, first.kind, axes)
    if (
        first.step == 1
        and width is not None
        and k % int(width) == 0
        and _coefficient_multiple(first.lo, int(width))
    ):
        # A run of w values starting at a multiple of w (w dividing k) does not
        # wrap: its remainders are one run.
        base = _mod(first.lo, k)
        # pyrefly: ignore [unsupported-operation]
        return Range(base, base + width, 1, first.kind, axes)
    return Range(sympy.Integer(0), sympy.Integer(k), 1, "bounded", axes)


class _Evaluator:
    """The ranges of one index graph's values over the tasks of a domain."""

    def __init__(self, domain: CoordinateDomain) -> None:
        self.domain = domain
        self.host = HostFunction.current()
        self.env = CompileEnvironment.current()
        self.counts = domain.axis_count_expressions
        self.blocks = domain.block_sizes
        self.cache: dict[torch.fx.Node, Range] = {}
        self.graph_info = {info.graph: info for info in self.host.device_ir.graphs}

    def block(self, block_id: int) -> sympy.Expr:
        if block_id in self.blocks:
            return sympy.Integer(self.blocks[block_id])
        raise Unsupported(f"block {block_id} has no size in the task domain")

    def extent(self, block_id: int) -> sympy.Expr:
        size = self.env.block_sizes[block_id].size
        if isinstance(size, int):
            return sympy.Integer(size)
        if isinstance(size, torch.SymInt):
            return sympy.sympify(size._sympy_())
        raise Unsupported(f"block {block_id} has no extent")

    def coordinate(self, block_id: int) -> sympy.Expr | None:
        """The task coordinate of a domain axis (None: no domain axis)."""
        if block_id in self.host.device_ir.noncanonical_task_origin_block_ids:
            raise Unsupported("a loop that does not start at 0 or steps")
        if block_id not in self.counts:
            return None
        if sympy.sympify(self.counts[block_id]) == 1:
            return sympy.Integer(0)
        return coordinate_axis_symbol(block_id)

    def tile_begin(self, block_id: int) -> Range:
        coordinate = self.coordinate(block_id)
        if coordinate is None:
            # Every tile of a loop the task runs whole.
            return Range(
                sympy.Integer(0), self.extent(block_id), 1, "bounded", frozenset({-1})
            )
        # pyrefly: ignore [unsupported-operation]
        return Range.at(coordinate * self.block(block_id))

    def tile_index(self, block_id: int) -> Range:
        extent = self.extent(block_id)
        coordinate = self.coordinate(block_id)
        if coordinate is None:
            # The union of a whole loop's tiles.
            return Range(sympy.Integer(0), extent, 1, "exact", frozenset({-1}))
        block = self.block(block_id)
        # pyrefly: ignore [unsupported-operation]
        begin = coordinate * block
        whole = extent.is_Integer and int(extent) % int(block) == 0
        return Range(
            begin, begin + block, 1, "exact", frozenset({-1}), None if whole else extent
        )

    def scalar(self, value: object) -> Range:
        """A SymInt with no FX producer: its expression over origins."""
        if isinstance(value, int):
            return Range.at(value)
        if not isinstance(value, torch.SymInt):
            raise Unsupported(f"a constant {type(value).__name__}")
        expression = sympy.sympify(value._sympy_())
        replacements: dict[sympy.Symbol, sympy.Expr] = {}
        varying: list[Range] = []
        for symbol in expression.free_symbols:
            info = self.host.expr_to_origin.get(symbol)
            origin = None if info is None else info.origin
            if isinstance(origin, (TileEndOrigin, TileCountOrigin, TileExtentOrigin)):
                raise Unsupported(f"a scalar of {type(origin).__name__}")
            if isinstance(origin, TileIdOrigin):
                coordinate = self.coordinate(origin.block_id)
                if coordinate is None:
                    raise Unsupported("a tile id outside the task domain")
                replacements[symbol] = coordinate
            elif isinstance(origin, GridOrigin):  # (a grid index, a tile begin)
                begin = self.tile_begin(origin.block_id)
                if not begin.point:
                    varying.append(begin)
                    continue
                replacements[symbol] = begin.lo
            elif isinstance(origin, BlockSizeOrigin):
                replacements[symbol] = self.block(origin.block_id)
            elif (block_id := self.env.get_block_id(symbol)) is not None:
                replacements[symbol] = self.block(block_id)
        if varying:
            if expression.is_Symbol:
                return varying[0]
            raise Unsupported("an expression of a loop the task runs whole")
        return Range.at(expression.xreplace(replacements))

    def value(self, item: object) -> Range:
        if isinstance(item, torch.fx.Node):
            if item not in self.cache:
                self.cache[item] = self.node(item)
            return self.cache[item]
        if isinstance(item, (int, torch.SymInt)) and not isinstance(item, bool):
            return self.scalar(item)
        raise Unsupported(f"a constant {type(item).__name__}")

    def node(self, node: torch.fx.Node) -> Range:
        from ..language import memory_ops
        from ..language import tile_ops
        from ..language._tracing_ops import _host_tensor

        target = node.target
        name = getattr(target, "__name__", str(target))
        base_name = name.split(".")[0]
        val = node.meta.get("val")
        if node.op == "placeholder":
            info = self.graph_info.get(node.graph)
            if info is None or not hasattr(info, "placeholder_to_outer_arg"):
                if isinstance(val, (int, torch.SymInt)):
                    return self.scalar(val)
                raise Unsupported("a placeholder without an outer argument")
            return self.value(info.placeholder_to_outer_arg(node))
        if target is memory_ops.load:
            source = node.args[0]
            if isinstance(source, torch.fx.Node) and not (
                source.op == "call_function" and source.target is _host_tensor
            ):
                # A device value's subscript (``tile.index[:, None]``) is a view.
                return self.subscript(source, cast("list[object]", node.args[1]))
            return Range(sympy.Integer(0), sympy.Integer(0), 1, "data")
        if base_name in _DATA:
            return Range(sympy.Integer(0), sympy.Integer(0), 1, "data")
        if name == "_get_symnode":
            return self.scalar(val)
        if target in (
            tile_ops.tile_begin,
            tile_ops.tile_index,
            tile_ops.tile_end,
            tile_ops.tile_id,
            tile_ops.tile_block_size,
        ):
            block_id = self.env.resolve_block_id(
                cast("torch.fx.Node", node.args[0]).meta.get("val")
            )
            if block_id is None:
                raise Unsupported(f"no block for {node.name}")
            if target is tile_ops.tile_index:
                return self.tile_index(block_id)
            if target is tile_ops.tile_block_size:
                return Range.at(self.block(block_id))
            begin = self.tile_begin(block_id)
            if target is tile_ops.tile_begin:
                return begin
            if not begin.point:
                raise Unsupported("a tile id or end of a loop the task runs whole")
            if target is tile_ops.tile_id:
                return Range.at(_floordiv(begin.lo, int(self.block(block_id))))
            return Range.at(
                # pyrefly: ignore [unsupported-operation]
                sympy.Min(begin.lo + self.block(block_id), self.extent(block_id))
            )
        if isinstance(val, (int, torch.SymInt)) and not isinstance(val, bool):
            if target in _ARITHMETIC and len(node.args) == 2:
                return _arithmetic(_ARITHMETIC[target], *map(self.value, node.args))
            if name in ("sym_min", "sym_max"):
                return _arithmetic(name[4:], *map(self.value, node.args))
            if name == "_new_var":
                return self.value(node.args[0])
            return self.scalar(val)
        if not isinstance(val, torch.Tensor):
            raise Unsupported(f"a non-tensor node {name}")
        if val.dtype.is_floating_point or val.dtype.is_complex:
            raise Unsupported(f"an index of dtype {val.dtype}")
        if target in _ARITHMETIC:
            if node.kwargs.get("alpha", 1) != 1:
                raise Unsupported("alpha")
            return _arithmetic(_ARITHMETIC[target], *map(self.value, node.args[:2]))
        if (
            target is _ATEN.div.Tensor_mode
            and node.kwargs.get("rounding_mode") == "floor"
        ):
            return _arithmetic("floordiv", *map(self.value, node.args[:2]))
        if base_name in ("bitwise_and", "bitwise_right_shift", "__rshift__"):
            # Two's complement: x & (2^k - 1) = x mod 2^k, x >> k = x // 2^k.
            operand, constant = map(self.value, node.args[:2])
            value = (
                int(constant.lo) if constant.point and constant.lo.is_Integer else -1
            )
            if base_name == "bitwise_and" and value >= 0 and value & (value + 1) == 0:
                return _arithmetic("mod", operand, Range.at(value + 1))
            if base_name != "bitwise_and" and 0 <= value < 63:
                return _arithmetic("floordiv", operand, Range.at(1 << value))
            raise Unsupported(f"op {name} by a non-mask")
        if target is _ATEN.neg.default:
            operand = self.value(node.args[0]).folded()
            return Range(
                # pyrefly: ignore [unsupported-operation]
                -(operand.hi - 1),
                # pyrefly: ignore [unsupported-operation]
                -operand.lo + 1,
                operand.step,
                operand.kind,
                operand.axes,
            )
        if target is torch.ops.prims.iota.default:
            length = node.args[0]
            count = sympy.sympify(
                length if isinstance(length, int) else self.value(length).lo
            )
            start = node.kwargs.get("start", 0)
            step = node.kwargs.get("step", 1)
            if not (isinstance(start, int) and isinstance(step, int) and step >= 1):
                raise Unsupported("an iota of symbolic start or step")
            return Range(
                sympy.Integer(start),
                start + (count - 1) * step + 1,
                step,
                "exact",
                frozenset({-1}),
            )
        if target is _ATEN.unsqueeze.default:
            operand = self.value(node.args[0])
            rank = val.ndim - 1
            dim = cast("int", node.args[1])
            dim += rank + 1 if dim < 0 else 0
            return _moved(operand, rank, rank + 1, lambda axis: axis + (axis >= dim))
        if target is _ATEN.expand.default:
            return self.value(node.args[0])
        if target in _VIEWS:
            operand = self.value(node.args[0])
            source = cast("torch.fx.Node", node.args[0]).meta.get("val")
            if target is _ATEN.permute.default and isinstance(source, torch.Tensor):
                order = [dim % source.ndim for dim in cast("list[int]", node.args[1])]
                return _moved(operand, source.ndim, source.ndim, order.index)
            if not operand.axes:
                return operand
            # A reshape keeps a value's lanes only along unchanged axes; else
            # every axis may vary.
            return dataclasses.replace(
                operand, axes=frozenset(range(-val.ndim, 0)) | operand.axes
            )
        if base_name in _CASTS:
            dtype = node.kwargs.get(
                "dtype", node.args[1] if len(node.args) > 1 else None
            )
            operand = self.value(node.args[0])
            if dtype is not None and dtype != torch.bool and operand.kind != "data":
                info = torch.iinfo(cast("torch.dtype", dtype))
                if not (
                    # pyrefly: ignore [unsupported-operation]
                    _holds(operand.lo - info.min, self.domain)
                    # pyrefly: ignore [unsupported-operation]
                    and _holds(info.max + 1 - operand.end, self.domain)
                ):
                    raise Unsupported(f"a cast that may wrap to {dtype}")
            return operand
        if base_name in _PASS_THROUGH or base_name == "scalar_tensor":
            return self.value(node.args[0])
        if target in (
            _ATEN.where.self,
            _ATEN.where.ScalarSelf,
            _ATEN.where.ScalarOther,
        ):
            return _hull(self.value(node.args[1]), self.value(node.args[2]))
        if target in (
            _ATEN.clamp.default,
            _ATEN.clamp_min.default,
            _ATEN.clamp_max.default,
        ):
            operand = self.value(node.args[0])
            low = node.args[1] if len(node.args) > 1 else node.kwargs.get("min")
            high = node.args[2] if len(node.args) > 2 else node.kwargs.get("max")
            if target is _ATEN.clamp_max.default:
                low, high = None, node.args[1]
            lo, hi = operand.lo, operand.end
            if low is not None:
                bound = self.value(low)
                if not bound.point:
                    raise Unsupported("a clamp to a varying bound")
                # pyrefly: ignore [unsupported-operation]
                lo, hi = sympy.Max(lo, bound.lo), sympy.Max(hi, bound.lo + 1)
            if high is not None:
                bound = self.value(high)
                if not bound.point:
                    raise Unsupported("a clamp to a varying bound")
                # pyrefly: ignore [unsupported-operation]
                lo, hi = sympy.Min(lo, bound.lo), sympy.Min(hi, bound.lo + 1)
            return Range(lo, hi, 1, _join("bounded", operand.kind), operand.axes)
        if name == "subscript":
            base, entries = node.args[:2]
            return self.subscript(base, cast("list[object]", entries))
        if base_name == "full":
            return self.value(node.args[1])
        raise Unsupported(f"op {name}")

    def subscript(self, base: object, entries: list[object]) -> Range:
        if not all(e is None or e == slice(None) for e in entries):
            raise Unsupported("a subscript of a device value with indices")
        operand = self.value(base)
        if not operand.axes:
            return operand
        source = base.meta.get("val") if isinstance(base, torch.fx.Node) else None
        if not isinstance(source, torch.Tensor):
            raise Unsupported("a subscript without a shape")
        # New axes (None) shift the axes after them.
        slices = [i for i, e in enumerate(entries) if e is not None]
        positions = slices + list(
            range(len(entries), len(entries) + source.ndim - len(slices))
        )
        return _moved(
            operand,
            source.ndim,
            len(entries) + source.ndim - len(slices),
            positions.__getitem__,
        )


def _moved(
    operand: Range, rank: int, new_rank: int, where: Callable[[int], int]
) -> Range:
    """``operand`` (of a rank-``rank`` value) as a rank-``new_rank`` value
    whose axis ``where(i)`` (from the left) is its axis ``i``."""
    if not operand.axes:
        return operand
    return dataclasses.replace(
        operand,
        axes=frozenset(where(axis + rank) - new_rank for axis in operand.axes),
    )


def _access_node(access: TileAccess) -> torch.fx.Node:
    graph = HostFunction.current().device_ir.graphs[access.graph_id].graph
    return list(graph.nodes)[access.graph_node_index]


def _dimension(evaluator: _Evaluator, entry: object, size: sympy.Expr) -> Range:
    """The indices one subscript entry takes along a dimension of ``size``."""
    if isinstance(entry, slice):
        if entry.step not in (None, 1):
            raise Unsupported("a strided slice")

        def bound(item: object, default: sympy.Expr) -> sympy.Expr:
            if item is None:
                return default
            value = evaluator.value(item)
            if not value.point:
                raise Unsupported("a slice of varying bounds")
            if value.lo.is_Integer and int(value.lo) < 0:
                # pyrefly: ignore [unsupported-operation]
                return sympy.Max(size + value.lo, 0)
            if not _holds(value.lo, evaluator.domain):
                raise Unsupported("a slice bound of unknown sign")
            return sympy.Min(value.lo, size)

        lo = bound(entry.start, sympy.Integer(0))
        return Range(
            lo, sympy.Max(bound(entry.stop, size), lo), 1, "exact", frozenset({-1})
        )
    value = entry.meta.get("val") if isinstance(entry, torch.fx.Node) else entry
    if isinstance(value, int) and value < 0:
        # pyrefly: ignore [unsupported-operation]
        return Range.at(size + value)
    if isinstance(value, torch.SymInt):
        block_id = evaluator.env.get_block_id(value)
        if (
            block_id is not None
            and evaluator.env.block_sizes[block_id].var._sympy_() == value._sympy_()
        ):
            # A tile used as an index is its lanes, not its begin.
            return evaluator.tile_index(block_id)
    result = evaluator.value(entry)
    if result.kind == "data":
        return Range(sympy.Integer(0), size, 1, "data", result.axes)
    return result


def footprint(access: TileAccess, domain: CoordinateDomain) -> Footprint:
    """Per dimension of ``access``'s view, the indices one task of ``domain``
    may touch (raises ``Unsupported``).  Indexing in bounds is the language's
    contract, so each range is clipped to its dimension.  Only loads, stores
    and atomics index their tensor; a packed load reads anywhere in it (its
    offsets count 16-value groups of all of it)."""
    from ..language import memory_ops
    from ..language.atomic_ops import ATOMIC_OPS
    from .loop_dependency_checker import flat_offset_loads

    node = _access_node(access)
    if node.target in flat_offset_loads():
        return Footprint(
            tuple(
                Range(sympy.Integer(0), sympy.sympify(size), 1, "bounded")
                for size in access.tensor_shape
            ),
            False,
        )
    if node.target not in (memory_ops.load, memory_ops.store, *ATOMIC_OPS):
        raise Unsupported(f"{node.target} indexes no dimension")
    index = node.args[1] if len(node.args) > 1 else None
    if isinstance(index, torch.fx.Node):
        index = [index]
    if not isinstance(index, (list, tuple)):
        raise Unsupported("an index that is no list")
    if any(entry is Ellipsis for entry in index):
        raise Unsupported("an ellipsis in an index")
    # A new axis (None) adds a result dim and indexes none of the tensor's.
    index = [entry for entry in index if entry is not None]
    shape = [sympy.sympify(size) for size in access.tensor_shape]
    if len(index) > len(shape):
        raise Unsupported("more indices than dimensions")
    evaluator = _Evaluator(domain)
    dims = []
    for position, size in enumerate(shape):
        entry = index[position] if position < len(index) else slice(None)
        item = _dimension(evaluator, entry, size)
        if not _holds(item.lo, domain):
            item = dataclasses.replace(item.folded(), lo=sympy.Max(item.lo, 0))
        # pyrefly: ignore [unsupported-operation]
        if item.cap is not None and _holds(item.cap - item.hi, domain):
            item = dataclasses.replace(item, cap=None)
        if not _holds(size - item.end, domain):
            item = dataclasses.replace(
                item, cap=size if item.cap is None else sympy.Min(item.cap, size)
            )
        if item.lo == 0 and item.step == 1 and _holds(item.end - size, domain):
            # One tile overshooting the whole dimension: its mask keeps it in.
            item = Range(sympy.Integer(0), size, 1, item.kind, item.axes)
        if access.rank_invariant and not _rank_free(evaluator, item, size):
            item = Range(sympy.Integer(0), size, 1, "bounded")
        dims.append(item)
    # Tensor indices of more than one dim broadcast as a group: dims whose
    # indices vary along one of its axes are coupled (a diagonal).
    fakes = [e.meta.get("val") if isinstance(e, torch.fx.Node) else e for e in index]
    group = evaluator.env.tensor_indexer_broadcast_group(fakes)
    grouped = (
        []
        if group is None or all(t.ndim == 1 for t in group[1])
        else [dims[p] for p in range(group[0], group[0] + len(group[1]))]
    )
    coupled = any(
        first.axes & second.axes
        for i, first in enumerate(grouped)
        for second in grouped[i + 1 :]
    )
    must = (
        not access.has_explicit_mask
        and not coupled
        and all(item.kind == "exact" for item in dims)
    )
    return Footprint(tuple(dims), must)


def _rank_free(evaluator: _Evaluator, item: Range, size: sympy.Expr) -> bool:
    """Whether no rank constant can move ``item`` within its dimension: the
    whole dimension, or one tile of an axis whose tiles span it (a rank's
    offset would take it out of bounds)."""
    domain = evaluator.domain
    # pyrefly: ignore [unsupported-operation]
    if _holds(-item.lo, domain) and _holds(item.end - size, domain):
        return True
    if item.step != 1:
        return False
    return any(
        (coordinate := evaluator.coordinate(block_id)) is not None
        # pyrefly: ignore [unsupported-operation]
        and _same(item.lo, coordinate * evaluator.block(block_id))
        # pyrefly: ignore [unsupported-operation]
        and _same(item.hi - item.lo, evaluator.block(block_id))
        and _same(evaluator.extent(block_id), size)
        for block_id in evaluator.counts
    )


# ---------------------------------------------------------------------------
# Incidence: which producer tasks each consumer task depends on.
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _View:
    """An access's view of its allocation in bytes (dims of one element
    dropped) with its footprint's ranges on those dims."""

    sizes: tuple[sympy.Expr, ...]
    strides: tuple[sympy.Expr, ...]
    offset: sympy.Expr
    itemsize: int
    ranges: tuple[Range, ...]
    must: bool
    domain: CoordinateDomain


def _view(access: TileAccess, domain: CoordinateDomain) -> _View:
    if not access.layout_is_injective:
        raise Unsupported("a tensor's strides are not provably injective")
    itemsize = tile_dependency._element_size(access)
    if itemsize is None:
        raise Unsupported("an access of unknown element size")
    found = footprint(access, domain)
    kept = [
        (sympy.sympify(size), sympy.expand(sympy.sympify(stride) * itemsize), item)
        for size, stride, item in zip(
            access.tensor_shape, access.tensor_strides, found.dims, strict=True
        )
        if sympy.sympify(size) != 1
    ]
    return _View(
        tuple(size for size, _stride, _item in kept),
        tuple(stride for _size, stride, _item in kept),
        sympy.expand(sympy.sympify(access.storage_offset) * itemsize),
        itemsize,
        tuple(item for _size, _stride, item in kept),
        found.must,
        domain,
    )


def _same(first: sympy.Expr, second: sympy.Expr | int) -> bool:
    # pyrefly: ignore [unsupported-operation]
    return sympy.expand(first - second) == 0


def _uncapped(
    item: Range, size: sympy.Expr, harmless: bool, domain: CoordinateDomain
) -> Range:
    """``item`` without its clip: exact when the clip is the dimension's own
    end and the values past it name no coordinate another task touches
    (``harmless``), else a superset."""
    if item.cap is None:
        return item
    kind: Kind = (
        # pyrefly: ignore [unsupported-operation]
        item.kind if harmless and _holds(item.cap - size, domain) else "bounded"
    )
    return dataclasses.replace(item, cap=None, kind=_join(kind, item.kind))


def _common_coordinates(
    producer: _View, consumer: _View
) -> tuple[tuple[sympy.Expr, ...], tuple[Range, ...], tuple[Range, ...]]:
    """Both views on common allocation coordinates: per axis its count and
    each view's range (unclipped).  One view of the allocation (equal sizes,
    strides, offset and element size) keeps its dims; other views meet on
    their byte lattice."""
    if (
        producer.itemsize == consumer.itemsize
        and len(producer.sizes) == len(consumer.sizes)
        and all(
            map(
                _same,
                (*producer.sizes, *producer.strides, producer.offset),
                (*consumer.sizes, *consumer.strides, consumer.offset),
            )
        )
    ):
        producer_ranges, consumer_ranges = (
            tuple(
                _uncapped(item, size, True, view.domain)
                for item, size in zip(view.ranges, view.sizes, strict=True)
            )
            for view in (producer, consumer)
        )
        return producer.sizes, producer_ranges, consumer_ranges
    return _lattice(producer, consumer)


def _lattice(
    *views: _View,
) -> tuple[tuple[sympy.Expr, ...], tuple[Range, ...], tuple[Range, ...]]:
    """Views of one storage on their common byte lattice: the cuts are every
    byte stride and element size of either view (a divisibility chain); a
    view's dim ranges refine onto the cuts they span (``_refine``) and its
    offset adds digits, exact unless a range carries past its axis's radix."""
    # Offsets may share a symbolic part (views of one arena slice): the lattice
    # needs their differences only.
    # pyrefly: ignore [unsupported-operation]
    offsets = [sympy.expand(view.offset - views[0].offset) for view in views]
    if not all(
        value.is_Integer
        for view, offset in zip(views, offsets, strict=True)
        for value in (*view.sizes, *view.strides, offset)
    ):
        raise Unsupported("views of different symbolic layouts")
    cuts = sorted(
        {int(s) for view in views for s in view.strides}
        | {view.itemsize for view in views},
        reverse=True,
    )
    if any(outer % inner for outer, inner in itertools.pairwise(cuts)):
        raise Unsupported("the views' byte lattice is no divisibility chain")
    base = min(int(offset) for offset in offsets)
    top = max(
        int(offset)
        - base
        + view.itemsize
        + sum(
            (int(n) - 1) * int(s) for n, s in zip(view.sizes, view.strides, strict=True)
        )
        for view, offset in zip(views, offsets, strict=True)
    )
    radix = [-(-top // cuts[0])] + [o // i for o, i in itertools.pairwise(cuts)]
    result = []
    for view, offset in zip(views, offsets, strict=True):
        owned: dict[int, Range] = {}
        for size, stride, item in zip(
            view.sizes, view.strides, view.ranges, strict=True
        ):
            # Values past the dim land past its digits when the dim ends at a
            # cut: no coordinate another task touches.
            # pyrefly: ignore [unsupported-operation]
            item = _uncapped(item, size, int(stride * size) in cuts, view.domain)
            # pyrefly: ignore [unsupported-operation]
            mine = [i for i, cut in enumerate(cuts) if stride <= cut < stride * size]
            digits = _refine(item, [cuts[i] // int(stride) for i in mine], view.domain)
            owned.update(zip(mine, digits, strict=True))
        relative = int(offset) - base
        coordinates = []
        for i, cut in enumerate(cuts):
            digit = (relative // cut) % radix[i] if i else relative // cut
            item = owned.get(i)
            if cut < view.itemsize:
                # The bytes inside each element.
                item = Range(
                    sympy.Integer(0),
                    sympy.Integer(radix[i]),
                    1,
                    "exact",
                    frozenset({-1}),
                )
            elif item is None:
                item = Range.at(digit)
            elif digit:
                # pyrefly: ignore [unsupported-operation]
                if i and not _holds(radix[i] - digit - item.hi, view.domain):
                    raise Unsupported(
                        "an offset view's range carries past its byte lattice axis"
                    )
                # pyrefly: ignore [unsupported-operation]
                item = dataclasses.replace(item, lo=item.lo + digit, hi=item.hi + digit)
            coordinates.append(item)
        result.append(tuple(coordinates))
    return tuple(sympy.Integer(r) for r in radix), result[0], result[1]


def _refine(item: Range, units: list[int], domain: CoordinateDomain) -> list[Range]:
    """``item`` (indices of a dim) as digits of the mixed radix ``units``
    (descending, the last 1): per unit, the range of ``index // unit`` within
    the next coarser unit.  A digit is one value when the range stays inside
    one block of its unit (by its terms, or aligned to its width), a run of
    whole blocks when both bounds are multiples, else a hull with the finer
    digits whole."""
    result: list[Range] = []
    lo, hi, step, kind = item.lo, item.hi, item.step, item.kind
    for unit in units:
        if unit == 1:
            result.append(Range(lo, hi, step, kind, item.axes))
            break
        # pyrefly: ignore [unsupported-operation]
        width = sympy.expand(hi - lo)
        split = _split_radix(lo, width, unit, domain) if width.is_Integer else None
        if (
            split is None
            and width.is_Integer
            and unit % int(width) == 0
            and _coefficient_multiple(lo, int(width))
        ):
            split = _floordiv(lo, unit), _mod(lo, unit)
        if split is not None:
            outer, inner = split
            result.append(Range.at(outer))
            lo, hi = inner, inner + width
            continue
        whole = step == 1 and all(_coefficient_multiple(b, unit) for b in (lo, hi))
        result.append(
            Range(
                _floordiv(lo, unit),
                # pyrefly: ignore [unsupported-operation]
                _floordiv(hi - 1, unit) + 1,
                1,
                kind if whole else "bounded",
                item.axes,
            )
        )
        lo, hi, step = sympy.Integer(0), sympy.Integer(unit), 1
        kind = kind if whole else "bounded"
    return result


def _split_radix(
    lo: sympy.Expr, width: sympy.Expr, unit: int, domain: CoordinateDomain
) -> tuple[sympy.Expr, sympy.Expr] | None:
    """``lo = unit * outer + inner`` with ``0 <= inner`` and ``inner + width
    <= unit`` for every task, from the terms of ``lo``: coefficients that are
    multiples of ``unit`` go outer, the others stay inside one block."""
    outer, inner = sympy.Integer(0), sympy.Integer(0)
    for term in _terms(lo):
        coefficient, rest = term.as_coeff_Mul()
        if not coefficient.is_Integer:
            return None
        c = int(coefficient)
        if c % unit == 0:
            # pyrefly: ignore [unsupported-operation]
            outer += (c // unit) * rest
        elif rest == 1:
            # pyrefly: ignore [unsupported-operation]
            outer += c // unit
            # pyrefly: ignore [unsupported-operation]
            inner += c % unit
        else:
            # pyrefly: ignore [unsupported-operation]
            inner += term
    # pyrefly: ignore [unsupported-operation]
    if not (_holds(inner, domain) and _holds(unit - width - inner, domain)):
        return None
    return outer, inner


def _digits(
    places: tuple[int, ...], digits: tuple[sympy.Symbol, ...], low: int, high: int
) -> sympy.Expr:
    """The digits from place ``places[low]`` below ``places[high]``, in units of
    ``places[low]``."""
    # pyrefly: ignore [bad-return, unsupported-operation]
    return sympy.Add(*(places[i] // places[low] * digits[i] for i in range(low, high)))


@dataclasses.dataclass(frozen=True)
class _Unknowns:
    """A domain's coordinates as the unknowns of a solve: one indexed through
    ``// d`` and ``% d`` of divisors ``d_1 | d_2 | ... | d_k`` is a mixed radix
    of digits (``x = d_k q + ... + d_1 r_1 + r_0``, ``r_i = x % d_(i+1) // d_i``).
    ``ranges``: the footprint's ranges in the unknowns."""

    domain: CoordinateDomain
    counts: dict[sympy.Symbol, sympy.Expr]
    # x -> (place values, digits), least significant first: x = sum(v * u).
    splits: dict[sympy.Symbol, tuple[tuple[int, ...], tuple[sympy.Symbol, ...]]]
    ranges: tuple[Range, ...]

    @staticmethod
    def of(domain: CoordinateDomain, ranges: tuple[Range, ...]) -> _Unknowns:
        coordinates = {
            coordinate_axis_symbol(axis): sympy.sympify(count)
            for axis, count in domain.axis_counts_items
        }
        divisors: dict[sympy.Symbol, set[int]] = {}
        for item in ranges:
            for bound in (item.lo, item.hi):
                for node in sympy.preorder_traversal(bound):
                    if (
                        node.func in (FloorDiv, PythonMod)
                        and node.args[0] in coordinates
                        and node.args[1].is_Integer
                        and node.args[1] > 1
                    ):
                        divisors.setdefault(node.args[0], set()).add(int(node.args[1]))
        counts: dict[sympy.Symbol, sympy.Expr] = {}
        splits: dict[
            sympy.Symbol, tuple[tuple[int, ...], tuple[sympy.Symbol, ...]]
        ] = {}
        replacements: dict[sympy.Expr, sympy.Expr] = {}
        for x, count in coordinates.items():
            chain = sorted(divisors.get(x, ()))
            if not chain or any(b % a for a, b in itertools.pairwise(chain)):
                counts[x] = count
                continue
            places = (1, *chain)
            digits = tuple(
                sympy.Symbol(f"{x.name}_{i}", integer=True, nonnegative=True)
                for i in range(len(places))
            )
            for i, digit in enumerate(digits):
                counts[digit] = (
                    _floordiv(count + chain[-1] - 1, chain[-1])
                    if i == len(chain)
                    else sympy.Integer(places[i + 1] // places[i])
                )
            splits[x] = (places, digits)

            for j, d in enumerate(chain, start=1):
                # pyrefly: ignore [unsupported-operation]
                replacements[FloorDiv(x, d)] = _digits(places, digits, j, len(places))
                # pyrefly: ignore [unsupported-operation]
                replacements[PythonMod(x, d)] = _digits(places, digits, 0, j)
                for i, e in enumerate(chain[: j - 1], start=1):
                    # pyrefly: ignore [unsupported-operation]
                    replacements[FloorDiv(PythonMod(x, d), e)] = _digits(
                        places, digits, i, j
                    )
                    # pyrefly: ignore [unsupported-operation]
                    replacements[PythonMod(PythonMod(x, d), e)] = _digits(
                        places, digits, 0, i
                    )

        def rewrite(bound: sympy.Expr) -> sympy.Expr:
            bound = bound.xreplace(replacements).xreplace(
                {
                    # pyrefly: ignore [unsupported-operation]
                    x: sympy.Add(*(v * u for v, u in zip(places, digits, strict=True)))
                    for x, (places, digits) in splits.items()
                }
            )
            return _renormalized(bound) if splits else bound

        return _Unknowns(
            domain,
            counts,
            splits,
            tuple(
                dataclasses.replace(item, lo=rewrite(item.lo), hi=rewrite(item.hi))
                for item in ranges
            ),
        )

    def moving(self, item: Range) -> list[sympy.Symbol]:
        symbols = item.lo.free_symbols | item.hi.free_symbols
        return [u for u in self.counts if u in symbols]

    def boxes(
        self, bounds: dict[sympy.Symbol, list[tuple[sympy.Expr, sympy.Expr]]]
    ) -> tuple[tuple[tuple[int, sympy.Expr, sympy.Expr, int], ...], bool]:
        """Per domain axis, the box of the coordinates whose unknowns meet
        every bound, and whether the box is exactly that set: exact when the
        digits above the lowest bounded one are fixed and those below it whole."""
        exact = True
        result = []
        for axis, count in self.domain.axis_counts_items:
            x = coordinate_axis_symbol(axis)
            count = sympy.sympify(count)
            if x not in self.splits:
                found = bounds.get(x, [])
                result.append(
                    (
                        axis,
                        sympy.Max(0, *(lo for lo, _hi in found)),
                        sympy.Min(count, *(hi for _lo, hi in found)),
                        1,
                    )
                )
                continue
            places, digits = self.splits[x]
            spans = [
                (
                    sympy.Max(0, *(lo for lo, _hi in bounds.get(u, []))),
                    sympy.Min(self.counts[u], *(hi for _lo, hi in bounds.get(u, []))),
                )
                for u in digits
            ]
            bounded = [i for i, u in enumerate(digits) if bounds.get(u)]
            lowest = bounded[0] if bounded else len(digits) - 1
            if not all(
                # pyrefly: ignore [unsupported-operation]
                _same(spans[i][1] - spans[i][0], 1)
                for i in range(lowest + 1, len(digits))
            ):
                exact = False
            lo = sympy.Add(
                # pyrefly: ignore [unsupported-operation]
                *(v * span[0] for v, span in zip(places, spans, strict=True))
            )
            hi = (
                # pyrefly: ignore [unsupported-operation]
                sympy.Add(
                    # pyrefly: ignore [unsupported-operation]
                    *(v * (span[1] - 1) for v, span in zip(places, spans, strict=True))
                )
                + 1
            )
            result.append((axis, sympy.Max(0, lo), sympy.Min(count, hi), 1))
        return tuple(result), exact


def _renormalized(expression: sympy.Expr) -> sympy.Expr:
    """Quotients and remainders by constants in ``_floordiv`` normal form."""
    return expression.replace(  # pyrefly: ignore [bad-return]
        lambda node: node.func in (FloorDiv, PythonMod) and node.args[1].is_Integer,
        lambda node: (_floordiv if node.func is FloorDiv else _mod)(
            node.args[0], int(node.args[1])
        ),
    )


def _solve(
    target: Range, source: Range, unknowns: _Unknowns
) -> tuple[list[tuple[sympy.Symbol, sympy.Expr, sympy.Expr]], bool] | None:
    """The unknowns' bounds under which ``target`` (affine in them) meets
    ``source``, and whether exactly; None: no supported form.  Several
    unknowns must form a mixed radix (``a_(i+1) = a_i n_i``): one virtual
    unknown ``y = sum a_i x_i / a_1``, solved as one, then decomposed (each
    digit of a single ``y``; else the outermost's hull, the others whole)."""
    lo = sympy.expand(target.lo)
    # pyrefly: ignore [unsupported-operation]
    width = sympy.expand(target.hi - target.lo)
    if not (width.is_Integer and int(width) > 0):
        return None
    moving = unknowns.moving(target)
    coefficients: dict[sympy.Symbol, int] = {}
    base = lo
    for u in moving:
        a = lo.coeff(u)
        if not (a.is_Integer and int(a) > 0):
            return None
        coefficients[u] = int(a)
        base -= a * u
    base = sympy.expand(base)
    if base.free_symbols & set(moving):
        return None
    order = sorted(moving, key=coefficients.__getitem__)
    first = coefficients[order[0]]
    # pyrefly: ignore [unsupported-operation]
    lower = _floordiv(source.lo - base - width, first) + 1
    # pyrefly: ignore [unsupported-operation]
    upper = _floordiv(source.hi - base - 1, first) + 1
    if len(order) == 1:
        return [(order[0], lower, upper)], True
    for inner, outer in itertools.pairwise(order):
        count = unknowns.counts[inner]
        if not (
            count.is_Integer and coefficients[outer] == coefficients[inner] * int(count)
        ):
            return None
    radix = {u: coefficients[u] // first for u in order}
    if _same(upper - lower, 1):
        constraints = []
        for u in order:
            value = _floordiv(lower, radix[u])
            if u is not order[-1]:
                value = _mod(value, int(unknowns.counts[u]))
            # pyrefly: ignore [unsupported-operation]
            constraints.append((u, value, value + 1))
        return constraints, True
    outer = order[-1]
    exact = all(_coefficient_multiple(b, radix[outer]) for b in (lower, upper))
    return [
        # pyrefly: ignore [unsupported-operation]
        (outer, _floordiv(lower, radix[outer]), _floordiv(upper - 1, radix[outer]) + 1)
    ], exact


def _whole(item: Range, count: sympy.Expr) -> bool:
    return (
        item.kind == "exact"
        and item.step == 1
        and item.lo == 0
        and _same(item.hi, count)
    )


def _relation(
    counts: tuple[sympy.Expr, ...],
    target_ranges: tuple[Range, ...],
    target_domain: CoordinateDomain,
    source_ranges: tuple[Range, ...],
    source_domain: CoordinateDomain,
) -> tuple[CoordinateRelation, bool] | str:
    """For each source task, the box of target tasks whose ranges meet its own
    on every common coordinate, and whether the box is exactly those tasks
    (given ranges that are exactly what each task touches).  A coordinate
    the target does not move restricts the source tasks instead."""
    from .tile_dependency import CoordinateRelation
    from .tile_dependency import _CoordinateRelationPiece

    if set(target_domain.axis_order) & set(source_domain.axis_order):
        return "the two task domains share an axis"
    target = _Unknowns.of(target_domain, target_ranges)
    source = _Unknowns.of(source_domain, source_ranges)
    target_bounds: dict[sympy.Symbol, list[tuple[sympy.Expr, sympy.Expr]]] = {}
    source_bounds: dict[sympy.Symbol, list[tuple[sympy.Expr, sympy.Expr]]] = {}
    exact = True
    for count, t, s, t_own, s_own in zip(
        counts, target.ranges, source.ranges, target_ranges, source_ranges, strict=True
    ):
        if not (t.kind == s.kind == "exact" and t.step == s.step == 1):
            exact = False
        if "data" in (t.kind, s.kind) or _whole(t_own, count) or _whole(s_own, count):
            # A whole axis meets every range on it.
            continue
        if target.moving(t):
            solved, bounds = _solve(t, s_own, target), target_bounds
        elif source.moving(s):
            solved, bounds = _solve(s, t_own, source), source_bounds
        else:
            # pyrefly: ignore [unsupported-operation]
            if _holds(t.lo - s.hi, None) or _holds(s.lo - t.hi, None):
                return CoordinateRelation(source_domain, target_domain, ()), exact
            # pyrefly: ignore [unsupported-operation]
            if not (_holds(s.hi - t.lo - 1, None) and _holds(t.hi - s.lo - 1, None)):
                exact = False
            continue
        if solved is None:
            exact = False
            continue
        constraints, solved_exact = solved
        exact = exact and solved_exact
        for u, lower, upper in constraints:
            if _nested_remainder(lower) or _nested_remainder(upper):
                # No spelling the relation algebra keeps exact: no bound.
                exact = False
                continue
            bounds.setdefault(u, []).append((lower, upper))
    target_box, target_exact = target.boxes(target_bounds)
    source_box, source_exact = source.boxes(source_bounds)
    if any(
        # pyrefly: ignore [unsupported-operation]
        _holds(begin - end, None)
        for _axis, begin, end, _step in (*source_box, *target_box)
    ):
        return CoordinateRelation(source_domain, target_domain, ()), exact
    piece = _CoordinateRelationPiece(
        tuple(
            (axis, _relation_expression(begin), _relation_expression(end), step)
            for axis, begin, end, step in source_box
        ),
        tuple(
            (axis, _relation_expression(begin), _relation_expression(end), step)
            for axis, begin, end, step in target_box
        ),
    )
    return (
        CoordinateRelation(source_domain, target_domain, (piece,)),
        exact and target_exact and source_exact,
    )


def _nested_remainder(expression: sympy.Expr) -> bool:
    """A remainder of an expression with a remainder: ``sympy.Mod`` would
    rewrite it, not always soundly."""
    return any(
        node.func is PythonMod and node.args[0].has(PythonMod)
        for node in sympy.preorder_traversal(expression)
    )


def _relation_expression(expression: sympy.Expr) -> sympy.Expr:
    """A bound in the relation algebra's spelling (``sympy.Mod`` for a
    remainder)."""
    expression = sympy.sympify(expression)
    if not expression.has(PythonMod):
        return expression
    return expression.replace(PythonMod, lambda a, b: sympy.Mod(a, b))


def incidence(
    producer: TileAccess,
    producer_domain: CoordinateDomain,
    consumer: TileAccess,
    consumer_domain: CoordinateDomain,
    prove_nonnegative: Callable[[sympy.Expr], bool] | None = None,
) -> Incidence | str:
    """Which producer tasks each consumer task depends on (their footprints
    meet on common allocation coordinates), or why that has no form.  The
    keys are the items' converse, or solved the other way round when both
    are exact (two supersets solved apart need not pair)."""
    from .tile_dependency import Incidence

    for side, access in (("producer", producer), ("consumer", consumer)):
        if not access.layout_is_symbolically_exact:
            return f"the {side}'s tensor has a data-dependent shape, stride or offset"
    if producer.allocation_id != consumer.allocation_id:
        return "the accesses are of different allocations"
    try:
        producer_view = _view(producer, producer_domain)
        consumer_view = _view(consumer, consumer_domain)
        counts, producer_ranges, consumer_ranges = _common_coordinates(
            producer_view, consumer_view
        )
    except Unsupported as error:
        return str(error)
    items = _relation(
        counts, producer_ranges, producer_domain, consumer_ranges, consumer_domain
    )
    if isinstance(items, str):
        return items
    relation, exact = items
    exact = exact and producer_view.must and consumer_view.must
    keys = relation.converse()
    if keys is None and exact:
        reverse = _relation(
            counts, consumer_ranges, consumer_domain, producer_ranges, producer_domain
        )
        if not isinstance(reverse, str) and reverse[1]:
            keys = reverse[0]
    return Incidence.from_fibers(
        relation, keys_by_item=keys, prove_nonnegative=prove_nonnegative
    )
